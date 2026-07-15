# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## Project Overview

QLoRA SFT (Supervised Fine-Tuning) pipeline for **sentiment classification** (正面/负面/中性) of automotive industry articles, using **Gemma 4 E4B** via the **Unsloth** framework. Target GPU: NVIDIA A800 80GB.

Optimization goals: **accuracy** (higher is better) and **neg_recall** (negative recall, must be >= 0.80).

## Key Files

| File | Purpose |
|------|---------|
| [lora_config.py](lora_config.py) | Single config dict controlling model path, LoRA params, training hyperparams, data paths. **Only this file should be modified during hyperparameter search.** |
| [train.py](train.py) | 5-step pipeline: load model -> attach LoRA -> load & oversample negative data -> configure SFTTrainer -> train -> evaluate & save |
| [evaluate.py](evaluate.py) | Batch inference + metrics calculation (accuracy, macro_f1, neg_recall). Outputs `eval_{split}_metrics.json`. |
| [program.md](program.md) | Hyperparameter search strategy document. Defines 5-phase search (A-E), parameter ranges, constraints, and experiment management workflow. |
| [FULL_WORKFLOW_PROMPT.md](FULL_WORKFLOW_PROMPT.md) | Full operational guide (Phase 0-3) with exact commands for environment check, link verification, AutoResearch search, and model export. |
| [run.sh](run.sh) | Entrypoint shell script with API key setup and AutoResearch launcher. |

## Dataset Structure

- `gemma_dataset/datas/` contains `train_all.jsonl`, `val_all.jsonl`, `test_all.jsonl`
- Each line is a JSONL record with a `messages` field (system + user + assistant turns)
- Labels are embedded in assistant messages as `"emotion": "正面|负面|中性"`
- `04_长安/` contains raw daily JSONL data files (source data, not directly used in training)

## Essential Commands

```bash
# Single training run (reads config from lora_config.py)
python train.py

# Evaluate on validation set
python evaluate.py --split val

# Evaluate on test set (only once!)
python evaluate.py --split test

# Quick test with limited samples
python evaluate.py --split val --max-samples 100
```

## Configuration Rules

**Modifiable during search** (in `lora_config.py`):
- `learning_rate` (search: 3e-5 to 5e-4)
- `r` / `lora_alpha` (must be equal, search: 16/32/64)
- `num_train_epochs` (search: 1-5)
- `lr_scheduler_type` (linear/cosine)
- `warmup_ratio` (0.03/0.05/0.1)
- `finetune_mlp_modules` (True/False)
- `lora_dropout` (0/0.05)
- `per_device_train_batch_size` + `gradient_accumulation_steps`

**Fixed — do NOT change:**
- `model_name` → `/emtion_unsloth/gemma-4-E4B-it`
- `load_in_4bit` → `False` (bf16 mode)
- `max_seq_length` → `1024`
- `attn_implementation` → `sdpa` (FA2 incompatible with E4B head_dim > 256)
- `chat_template` → `gemma-4`
- Data paths and `output_dir`
- `optim` → `adamw_8bit`
- `use_gradient_checkpointing` → `True`
- `bf16` / `tf32` → `True`

## Important Notes

- **Negative oversampling**: `train.py` automatically copies negative samples 7x in memory during training to address class imbalance (~1.4% → ~9.0%). This does not modify source files.
- **Best model tracking**: Training saves to `/emtion_unsloth/checkpoints/R{N}/` and `/emtion_unsloth/checkpoints/bestmodel/` automatically.
- **Checkpoint paths are Linux-style** (`/emtion_unsloth/...`) — the code runs on a Linux server, not Windows. Windows paths are only for local development/editing.
- **`lora_alpha` must always equal `r`** when modifying LoRA rank.
