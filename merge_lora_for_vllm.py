#!/usr/bin/env python3
"""
merge_lora_for_vllm.py — 合并 LoRA 权重到基座模型，输出 vLLM 可用的完整模型

用法:
    python merge_lora_for_vllm.py
    python merge_lora_for_vllm.py --checkpoint /emtion_unsloth/checkpoints/bestmodel
    python merge_lora_for_vllm.py --checkpoint /emtion_unsloth/checkpoints/bestmodel --output /emtion_unsloth/vllm_model
"""
import argparse
import importlib.util
import os
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="LoRA checkpoint 路径，默认读 lora_config.py 的 output_dir")
parser.add_argument("--output", default=None, help="合并后模型输出路径，默认 /emtion_unsloth/vllm_model")
args = parser.parse_args()

# 读配置
spec = importlib.util.spec_from_file_location("lora_config", "lora_config.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cfg = mod.config

CHECKPOINT = args.checkpoint or cfg["output_dir"]
OUTPUT_DIR = args.output or "/emtion_unsloth/vllm_model"

print(f"基座模型: {cfg['model_name']}")
print(f"LoRA 权重: {CHECKPOINT}")
print(f"输出目录: {OUTPUT_DIR}")

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(f"Checkpoint 不存在: {CHECKPOINT}")

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template

# 加载基座 + LoRA
model, tokenizer = FastModel.from_pretrained(
    model_name=CHECKPOINT,
    max_seq_length=cfg["max_seq_length"],
    load_in_4bit=cfg["load_in_4bit"],
    dtype=None,
    attn_implementation=cfg.get("attn_implementation", "sdpa"),
)
tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])

# 合并 LoRA 到基座权重
model = model.merge_and_unload()

# 保存完整模型 (bf16, vLLM 可直接加载)
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained_merged(OUTPUT_DIR, tokenizer, save_method="merged_16bit")
print(f"\n合并完成! 模型已保存到: {OUTPUT_DIR}")
print(f"可用 vLLM 启动:")
print(f"  python -m vllm.entrypoints.openai.api_server \\")
print(f"    --model {OUTPUT_DIR} \\")
print(f"    --dtype bfloat16 --max-model-len 1024 --port 8000")
