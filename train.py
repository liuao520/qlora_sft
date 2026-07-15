#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train.py — Gemma 4 E4B + Unsloth QLoRA SFT"""
import json, os, shutil, subprocess, time, importlib.util, re

spec = importlib.util.spec_from_file_location("lora_config", "lora_config.py")
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg  = mod.config

for k, v in cfg.items():
    if "file" not in k and "dir" not in k:
        print(f"  {k}: {v}")

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
import torch

# ── 1. 加载模型 ───────────────────────────────────────────────────────────────
print("[1/5] 加载模型:", cfg["model_name"])
model, tokenizer = FastModel.from_pretrained(
    model_name      = cfg["model_name"],
    dtype           = None,
    max_seq_length  = cfg["max_seq_length"],
    load_in_4bit    = cfg["load_in_4bit"],
    full_finetuning = False,
    attn_implementation = cfg.get("attn_implementation", "sdpa"),
)
tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])

# ── 2. 挂载 LoRA ──────────────────────────────────────────────────────────────
print("[2/5] 挂载 LoRA")
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = cfg["finetune_vision_layers"],
    finetune_language_layers   = cfg["finetune_language_layers"],
    finetune_attention_modules = cfg["finetune_attention_modules"],
    finetune_mlp_modules       = cfg["finetune_mlp_modules"],
    r             = cfg["r"],
    lora_alpha    = cfg["lora_alpha"],
    lora_dropout  = cfg["lora_dropout"],
    bias          = cfg["bias"],
    random_state  = 42,
)

# ── 3. 加载数据 ───────────────────────────────────────────────────────────────
print("[3/5] 加载数据")

import random
LABEL_RE = re.compile(r'"emotion"\s*:\s*"(正面|负面|中性)"')

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

train_data = load_jsonl(cfg["train_file"])
val_data   = load_jsonl(cfg["val_file"])
print(f"  原始: Train={len(train_data)} | Val={len(val_data)}")

# ── 负面样本过采样（内存内复制，不改动原始文件）────────────────────────────
# 目标：负面占比从 1.4% 提升到 ~9%
# 策略：每个负面样本复制 7 份（原始 1 份 + 6 份副本）
NEG_COPY = 7

def extract_label(item):
    """从 messages 中提取情感标签"""
    msgs = item.get("messages", [])
    if len(msgs) < 2:
        return None
    content = msgs[-1].get("content", "")
    m = LABEL_RE.search(content)
    return m.group(1) if m else None

neg_samples = [item for item in train_data if extract_label(item) == "负面"]
original_neg = len(neg_samples)
oversampled = neg_samples * (NEG_COPY - 1)
train_data = train_data + oversampled
random.seed(42)
random.shuffle(train_data)

new_neg = original_neg * NEG_COPY
new_total = len(train_data)
print(f"  过采样: 负面 {original_neg} → {new_neg} (×{NEG_COPY}), 总数 {new_total} ({new_neg/new_total*100:.1f}%)")

def format_messages(examples):
    texts = []
    for msgs in examples["messages"]:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        ).removeprefix("<bos>")
        texts.append(text)
    return {"text": texts}

train_ds = Dataset.from_list(train_data).map(format_messages, batched=True, remove_columns=["messages"])
val_ds   = Dataset.from_list(val_data).map(format_messages, batched=True, remove_columns=["messages"])

# ── 4. 配置训练 ───────────────────────────────────────────────────────────────
print("[4/5] 配置 SFTTrainer")
os.makedirs(cfg["output_dir"], exist_ok=True)

trainer = SFTTrainer(
    model        = model,
    tokenizer    = tokenizer,
    train_dataset = train_ds,
    eval_dataset  = val_ds,
    args = SFTConfig(
        output_dir                  = cfg["output_dir"],
        num_train_epochs            = cfg["num_train_epochs"],
        per_device_train_batch_size = cfg["per_device_train_batch_size"],
        gradient_accumulation_steps = cfg["gradient_accumulation_steps"],
        warmup_ratio                = cfg["warmup_ratio"],
        learning_rate               = cfg["learning_rate"],
        weight_decay                = cfg["weight_decay"],
        lr_scheduler_type           = cfg["lr_scheduler_type"],
        max_grad_norm               = cfg["max_grad_norm"],
        optim                       = cfg["optim"],
        logging_steps               = cfg["logging_steps"],
        save_strategy               = cfg["save_strategy"],
        eval_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        dataset_text_field = "text",
        max_seq_length     = cfg["max_seq_length"],
        packing            = False,
        report_to          = "none",
        seed               = 42,
        gradient_checkpointing = "unsloth",
        dataloader_num_workers = cfg.get("dataloader_num_workers", 4),
        dataloader_pin_memory  = cfg.get("dataloader_pin_memory", True),
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|turn>user\n",
    response_part    = "<|turn>model\n",
)

# ── 5. 训练 ───────────────────────────────────────────────────────────────────
print("[5/5] 开始训练")
t0           = time.time()
train_result = trainer.train()
elapsed      = time.time() - t0

trainer.save_model(cfg["output_dir"])
tokenizer.save_pretrained(cfg["output_dir"])

metrics = {
    "train_loss":    round(train_result.training_loss, 6),
    "train_runtime": round(elapsed, 1),
    "r": cfg["r"], "lora_alpha": cfg["lora_alpha"],
    "finetune_mlp_modules": cfg["finetune_mlp_modules"],
    "learning_rate": cfg["learning_rate"],
    "lr_scheduler_type": cfg["lr_scheduler_type"],
    "num_train_epochs": cfg["num_train_epochs"],
}
with open(os.path.join(cfg["output_dir"], "train_metrics.json"), "w") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print(f"\n训练完成! Loss={metrics['train_loss']}  耗时={elapsed:.0f}s")

# ── 6. 评估最终模型 + 保存 ─────────────────────────────────────────────────────
print("\n[6/6] 评估最终模型并保存")

NEG_RECALL_THRESHOLD = 0.80
output_dir = cfg["output_dir"]

# 删除 checkpoint-* 目录
for cp_name in [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]:
    shutil.rmtree(os.path.join(output_dir, cp_name), ignore_errors=True)

# 调用 evaluate.py 评估一次最终模型
print("  评估 output_dir ...")
env = os.environ.copy()
env["UNSLOTH_USE_MODELSCOPE"] = "1"
subprocess.run(
    ["python", "evaluate.py", "--split", "val"],
    env=env, capture_output=True, text=True, timeout=600
)
eval_file = os.path.join(output_dir, "eval_val_metrics.json")
if os.path.exists(eval_file):
    with open(eval_file, "r", encoding="utf-8") as f:
        ev = json.load(f)
    best_acc = ev.get("accuracy", -1)
    best_neg_r = ev.get("neg_recall", -1)
    tag = "✅ 达标" if best_neg_r >= NEG_RECALL_THRESHOLD else "❌ neg_recall不足"
    print(f"  准确率={best_acc:.4f}  负面召回率={best_neg_r:.4f}  {tag}")

    # 更新 train_metrics.json
    metrics["accuracy"] = best_acc
    metrics["neg_recall"] = best_neg_r
    with open(os.path.join(output_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
else:
    print("  ⚠️  评估失败，跳过指标记录")
    best_acc = -1
    best_neg_r = -1

# 复制到独立目录 checkpoints/R{N}/ 防覆盖
round_num = int(os.environ.get("TRAIN_ROUND", "0"))
round_dir = f"/emtion_unsloth/checkpoints/R{round_num:02d}"
os.makedirs(round_dir, exist_ok=True)
for item in os.listdir(output_dir):
    src = os.path.join(output_dir, item)
    dst = os.path.join(round_dir, item)
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
print(f"  已保存到独立目录: {round_dir}")

# 如果超越历史最佳，更新 bestmodel/
bestmodel_dir = "/emtion_unsloth/checkpoints/bestmodel"
bestmodel_metrics = os.path.join(bestmodel_dir, "train_metrics.json")
is_new_best = False
if best_acc > 0:
    if os.path.exists(bestmodel_metrics):
        with open(bestmodel_metrics) as f:
            bm = json.load(f)
        bm_qualified = bm.get("neg_recall", 0) >= NEG_RECALL_THRESHOLD
        curr_qualified = best_neg_r >= NEG_RECALL_THRESHOLD
        if curr_qualified and (not bm_qualified or best_acc > bm.get("accuracy", 0)):
            is_new_best = True
        elif curr_qualified and bm_qualified and best_acc == bm.get("accuracy", 0) and best_neg_r > bm.get("neg_recall", 0):
            is_new_best = True
        elif not bm_qualified and best_neg_r > bm.get("neg_recall", 0):
            is_new_best = True
    else:
        is_new_best = True

    if is_new_best:
        os.makedirs(bestmodel_dir, exist_ok=True)
        for item in os.listdir(output_dir):
            src = os.path.join(output_dir, item)
            dst = os.path.join(bestmodel_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        print(f"  🎉 新最佳模型 → 已更新 {bestmodel_dir}/")
    else:
        bm_acc = 0
        bm_neg = 0
        if os.path.exists(bestmodel_metrics):
            with open(bestmodel_metrics) as f:
                bm = json.load(f)
            bm_acc = bm.get("accuracy", 0)
            bm_neg = bm.get("neg_recall", 0)
        print(f"  未超越历史最佳 (bestmodel: acc={bm_acc:.4f}, neg_r={bm_neg:.4f})")
