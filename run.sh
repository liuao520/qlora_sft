#!/bin/bash
# ── 依赖安装（首次运行） ─────────────────────────────
# Windows PowerShell: irm https://unsloth.ai/install.ps1 | iex
# Linux/WSL:          curl -fsSL https://unsloth.ai/install.sh | sh
# pip install trl transformers datasets scikit-learn gitpython openai

# ── API Key ──────────────────────────────────────────
export OPENAI_API_KEY="sk-YOUR-KEY-HERE"
# Claude: export OPENAI_BASE_URL="https://api.anthropic.com/v1"
# Ollama: export OPENAI_BASE_URL="http://localhost:11434/v1"
#         export AR_LLM_MODEL="qwen2.5:7b"

# ── 启动 AutoResearch ─────────────────────────────────
# E4B QLoRA 每轮约 20-30 分钟，建议 time-budget-min=30
python autoresearch.py --max-rounds 30 --time-budget-min 30

# ── 单步调试 ──────────────────────────────────────────
# python train.py
# python evaluate.py --split val
# python evaluate.py --split test
