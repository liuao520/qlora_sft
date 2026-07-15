# lora_config.py  (Gemma 4 E4B 专用版 —— A800 80GB + sdpa 优化)
# ⚠️  AutoResearch Agent 唯一可修改的文件
# VRAM 预估: bf16 LoRA ~17GB 基础
# 本配置实际占用 ~25-35GB (大batch+长seq+梯度检查点)

config = {
    # ── 模型 (固定，Agent 不可修改) ─────────────────────────────
    "model_name": "/emtion_unsloth/gemma-4-E4B-it",
    "load_in_4bit": False,         # A800 80GB 无需量化，bf16 精度更高
    "max_seq_length": 1024,        # 长文本分类，1024 足够且训练快
    "chat_template": "gemma-4",

    # ── Attention 实现 ──────────────────────────────────────────
    "attn_implementation": "sdpa",  # FA2 不支持 E4B 的 head_dim > 256

    # ── LoRA 核心参数 ────────────────────────────────────────────
    "r": 64,                      # LoRA rank, baseline
    "lora_alpha": 64,             # 必须等于 r
    "lora_dropout": 0,             # Gemma4 官方推荐
    "bias": "none",

    # LoRA 层级选择
    "finetune_vision_layers":     False,  # 纯文本任务，永远 False
    "finetune_language_layers":   True,   # 必须开启
    "finetune_attention_modules": True,   # 必须开启
    "finetune_mlp_modules":       True,   # MLP 覆盖提升质量约 5-10%

    # ── 训练超参 ─────────────────────────────────────────────────
    "learning_rate": 1e-4,         # R08: Phase C epochs=4 (best lr+r)
    "r": 32,
    "lora_alpha": 32,

    "num_train_epochs": 3,         # Phase D: best epochs

    "per_device_train_batch_size": 16,
    "gradient_accumulation_steps": 1,     # 有效 batch = 16

    "warmup_ratio": 0.05,
    "weight_decay": 0.01,

    "lr_scheduler_type": "cosine",  # Phase D: best scheduler
    "max_grad_norm": 1.0,
    "optim": "adamw_8bit",

    # ── A800 专属优化 ─────────────────────────────────────────────
    "bf16": True,
    "tf32": True,
    "dataloader_num_workers": 4,
    "dataloader_pin_memory": True,
    "use_gradient_checkpointing": True,  # ✅ 开启，以 ~15% 速度换取 ~40% 显存节省

    # ── 数据路径 (固定，Agent 不可修改) ─────────────────────────
    "train_file": "/emtion_unsloth/gemma_dataset/datas/train_all.jsonl",
    "val_file":   "/emtion_unsloth/gemma_dataset/datas/val_all.jsonl",
    "test_file":  "/emtion_unsloth/gemma_dataset/datas/test_all.jsonl",
    "output_dir": "/emtion_unsloth/checkpoints/run_current",  # R08
    "logging_steps": 10,
    "save_strategy": "epoch",
}
