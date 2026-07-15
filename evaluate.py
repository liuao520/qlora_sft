#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""evaluate.py — 批量推理评估
用法: python evaluate.py --split val
      python evaluate.py --split val --checkpoint <path>
      python evaluate.py --split test --max-samples 100
"""
import argparse, json, os, re, importlib.util
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--split",      default="val", choices=["val","test"])
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--max-samples", type=int, default=None)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("lora_config", "lora_config.py")
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg  = mod.config

CHECKPOINT = args.checkpoint or cfg["output_dir"]
DATA_FILE  = cfg["val_file"] if args.split == "val" else cfg["test_file"]
LABELS     = ["正面", "负面", "中性"]

print(f"评估 split={args.split} | checkpoint={CHECKPOINT}")

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch

model, tokenizer = FastModel.from_pretrained(
    model_name     = CHECKPOINT,
    max_seq_length = cfg["max_seq_length"],
    load_in_4bit   = cfg["load_in_4bit"],
    dtype          = None,
    attn_implementation = cfg.get("attn_implementation", "sdpa"),
)
tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])
tk = getattr(tokenizer, "tokenizer", tokenizer)

LABEL_RE = re.compile(r'"emotion"\s*:\s*"(正面|负面|中性)"')

def predict_batch(user_contents: list[str], batch_size: int = 16) -> list[str]:
    results = []
    for i in range(0, len(user_contents), batch_size):
        batch = user_contents[i:i + batch_size]
        prompts = [
            tk.apply_chat_template(
                [{"role": "user", "content": c}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for c in batch
        ]
        tk.padding_side = "left"
        inputs = tk(prompts, return_tensors="pt", padding=True).to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=32, use_cache=True,
                temperature=1.0, top_p=0.95, top_k=64, do_sample=True,
                pad_token_id=tk.eos_token_id,
            )
        for seq in output_ids:
            raw = tk.decode(seq[input_len:], skip_special_tokens=True)
            m = LABEL_RE.search(raw)
            results.append(m.group(1) if m else next(
                (l for l in LABELS if l in raw), "中性"))
    return results

# ── 加载数据 ──────────────────────────────────────────────────────────────────
with open(DATA_FILE, "r", encoding="utf-8") as f:
    lines = [l.strip() for l in f if l.strip()]
if args.max_samples:
    lines = lines[:args.max_samples]

user_contents, gold_labels = [], []
for line in lines:
    item = json.loads(line)
    msgs = item["messages"]
    user_contents.append(msgs[0]["content"])
    m = LABEL_RE.search(msgs[1]["content"])
    gold_labels.append(m.group(1) if m else "中性")

print(f"  有效样本: {len(user_contents)}")
print(f"  批量推理 (batch=16) ...")
preds = predict_batch(user_contents, batch_size=16)

# ── 计算指标 ──────────────────────────────────────────────────────────────────
from sklearn.metrics import accuracy_score, f1_score

y_true, y_pred = gold_labels, preds
accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
neg_recall = sum(t=="负面" and p=="负面" for t,p in zip(y_true,y_pred)) / max(sum(t=="负面" for t in y_true), 1)
composite = round(macro_f1 * 0.7 + neg_recall * 0.3, 4)

print(f"\n  准确率: {accuracy:.4f}")
print(f"  负面召回率: {neg_recall:.4f}")
print(f"  综合评分: {composite}")

metrics = {
    "split": args.split,
    "total": len(y_true),
    "accuracy": round(accuracy, 4),
    "macro_f1": round(macro_f1, 4),
    "neg_recall": round(neg_recall, 4),
    "composite_score": composite,
    "checkpoint": CHECKPOINT,
}

out_path = os.path.join(CHECKPOINT, f"eval_{args.split}_metrics.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print(f"  指标已保存: {out_path}")
