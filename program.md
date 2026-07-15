# Gemma 4 E4B 情感分类微调 — 超参搜索全流程
> 适用：Claude Code 驱动迭代
> 项目路径: /emtion_unsloth
> 数据目录: /emtion_unsloth/gemma_dataset/datas/
> 模型文件: /emtion_unsloth/gemma-4-E4B-it
> 加速: BF16 + TF32 + sdpa attention + Gradient Checkpointing

---

## 任务
对长安车企舆情文章进行三分类：**正面 / 负面 / 中性**

## 优化目标
**核心指标（只关心这两个）：**
- **准确率（accuracy）**：越高越好
- **负面召回率（neg_recall）**：底线 ≥ 0.80，这是硬门槛

**筛选逻辑：先看 neg_recall ≥ 0.80 是否达标，达标的前提下选 accuracy 最高的。**

## 数据概况

- 训练集: train_all.jsonl（正面 37.2% / 中性 61.4% / 负面 1.4%）
- 验证集: val_all.jsonl | 测试集: test_all.jsonl
- **严重类别不平衡**：负面样本仅 259 条（1.4%），中/负面比 44:1
- **已启用过采样**：train.py 加载时负面 ×7 内存复制，负面占比 1.4%→9.0%，训练时间 +~8%
- 硬件：A800 80GB + sdpa + bf16 + TF32
- 每轮训练约 65-100 分钟（过采样后 ~20,128 条，3 epochs）

### 期望输出

- A800 80GB + BF16 ✅
- 3 个 jsonl 文件全部存在
- 样本包含 `messages` 字段
- `lora_config.py` 指向全量集

---

## 阶段总览

```
Phase 0  环境检查     确认 GPU / 依赖 / 数据文件 OK
    ↓
Phase 1  超参搜索     按五阶段策略迭代调参 → 实验记录 → 对比决策
    ↓                目标：找到 neg_recall≥0.80 且 accuracy 最高的配置
Phase 2  最终评估     test_all 评估一次（只做一次！）
    ↓
Phase 3  模型导出     合并权重为 16bit，用于部署
```

---

## Phase 0：环境检查

### 执行要求

逐一执行以下命令，全部 ✅ 才进入 Phase 1。

```bash
cd /emtion_unsloth

# 0-1 GPU 确认
python -c "
import torch
print('CUDA:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')
print('VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), 'GB')
print('BF16:', torch.cuda.is_bf16_supported())
"

# 0-2 依赖检查
python -c "
import unsloth; print('unsloth:', unsloth.__version__)
import trl;     print('trl:', trl.__version__)
import transformers; print('transformers:', transformers.__version__)
from sklearn.metrics import f1_score; print('sklearn: OK')
"

# 0-3 数据文件确认
python -c "
from pathlib import Path
for f in [
    'gemma_dataset/datas/train_all.jsonl',
    'gemma_dataset/datas/val_all.jsonl',
    'gemma_dataset/datas/test_all.jsonl',
]:
    p = Path(f)
    lines = p.read_text().splitlines() if p.exists() else []
    status = 'OK' if lines else 'MISSING'
    print(f'{status}  {f}  ({len(lines)} 条)')
"

# 0-4 抽查样本格式（必须有 messages 字段）
python -c "
import json
with open('gemma_dataset/datas/train_all.jsonl') as f:
    item = json.loads(f.readline())
print('字段:', list(item.keys()))
for msg in item['messages']:
    print(f'  role={msg[\"role\"]}  content_preview={msg[\"content\"][:80]}...')
"

# 0-5 确认 lora_config.py 指向全量集
python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('lora_config', 'lora_config.py')
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg  = mod.config
assert 'train_all' in cfg['train_file'], '应指向全量集!'
print('train_file:', cfg['train_file'])
print('output_dir:', cfg['output_dir'])
"
```

**期望**：A800 80GB + BF16 ✅ | 3 个 jsonl 文件 OK | 样本格式正确 | 指向全量集

---

## Phase 1：超参搜索（主战场）

### 搜索策略概览

```
阶段 A: lr 扫描    （2e-4→1e-4→3e-4→5e-5→5e-4，固定 r=64, epochs=3）
阶段 B: Rank 调优  （64→32→16，固定最佳 lr, epochs=3）
阶段 C: Epochs     （3→4→2→5→1，固定最佳 lr+r）
阶段 D: 细节微调   （scheduler/warmup/mlm/dropout）
阶段 E: Batch 探索 （可选，保持有效 batch 16~64）
```

### 搜索范围

#### 高优先级（优先调整，影响最大）

| 参数 | 搜索空间 | 约束 |
|------|---------|------|
| `learning_rate` | 3e-5 / 5e-5 / 1e-4 / 2e-4 / 3e-4 / 5e-4 | 无 |
| `r` | 16 / 32 / 64 | **必须同步设置 `lora_alpha = r`** |
| `num_train_epochs` | 1 / 2 / 3 / 4 / 5 | 1 易欠拟合，>5 易过拟合 |

#### 中优先级（高优参数稳定后调整）

| 参数 | 搜索空间 | 说明 |
|------|---------|------|
| `lr_scheduler_type` | `linear` / `cosine` | 多 epoch 时 cosine 通常更好 |
| `warmup_ratio` | 0.03 / 0.05 / 0.1 | — |
| `finetune_mlp_modules` | `True` / `False` | True 更全面，耗时 +~20% |
| `lora_dropout` | 0 / 0.05 | 仅 train_loss↓ 而 eval_loss↑ 时试 0.05 |

#### 低优先级（前两级稳定后探索）

| 参数 | 搜索空间 | 约束 |
|------|---------|------|
| `per_device_train_batch_size` | 8 / 16 / 32 | 联动 grad_accum，保持有效 batch 16~64 |
| `gradient_accumulation_steps` | 1 / 2 / 4 | 有效 batch = batch_size × grad_accum |

### 固定参数（绝对不可修改）
- `model_name` → `/emtion_unsloth/gemma-4-E4B-it`
- `load_in_4bit` → `False`（bf16 模式）
- `max_seq_length` → `1024`
- `chat_template` → `gemma-4`
- `attn_implementation` → `sdpa`（FA2 不兼容 E4B head_dim > 256）
- `use_gradient_checkpointing` → `True`
- `finetune_vision_layers` → `False`
- `finetune_language_layers` → `True`
- `finetune_attention_modules` → `True`
- 数据路径（train/val/test_file）和 `output_dir`
- `optim` → `adamw_8bit`
- `weight_decay` → `0.01`
- `max_grad_norm` → `1.0`
- `bias` → `none`
- `bf16` / `tf32` → `True`
- `dataloader_num_workers` → `4`
- `dataloader_pin_memory` → `True`

### 每轮操作流程（Claude Code 每轮执行）

```
1. 读 program.md 确定下一组要测的参数
2. 改 lora_config.py（只改允许的参数，lora_alpha 必须随 r 联动）
3. python train.py
   → 训练完成自动执行 [6/6]：
     a. 删除所有 checkpoint-*，评估最终模型（output_dir）
     b. 更新 train_metrics.json（含 accuracy + neg_recall）
     c. 保存到 checkpoints/R{N}/ 防覆盖
     d. 如果超越历史最佳，更新 checkpoints/bestmodel/
4. 读取 output_dir/eval_val_metrics.json 获取最终指标
5. python experiment.py log <accuracy> <neg_recall> "<params>" "<note>"
6. 与历史最优对比 → 决定是否 git commit
7. git checkout HEAD -- lora_config.py 回滚到基线，准备下一轮
```

### train.py 内置 [6/6] 简化评估流程

1. 训练完成 → 删除所有 checkpoint-*
2. 直接评估最终模型（output_dir），不逐个 epoch 推理
3. 更新 train_metrics.json
4. 保存到独立目录 checkpoints/R{N}/ 防覆盖
5. 如果超越历史最佳（neg_recall≥0.80 前提下 accuracy 更高），更新 checkpoints/bestmodel/

### 实验管理命令

```bash
python experiment.py status    # 查看最近 5 轮
python experiment.py best      # 查看最佳结果
python experiment.py history   # 查看完整历史
```

### 每轮结束后输出比较表

```
══════════════════════════════════════════════════
Round 07 | lr=1e-4, r=64, epochs=3, cosine
══════════════════════════════════════════════════
指标          当前值   历史最优    变化
accuracy       0.8910   0.8830   +0.0080 ✅
neg_recall     0.9000   0.9200   -0.0200
──────────────────────────────────────────────────
决策: ✅ 保留 → git commit "R07: accuracy +0.0080, neg_recall=0.90"
══════════════════════════════════════════════════
```

### git commit 规范
- 保留时：`git commit -m "R{round}: {score:.4f} | {change_desc}"`
- 初始化：`git commit -m "init: pre-autoresearch baseline"`

### neg_recall 专项策略

#### neg_recall 持续 < 0.80（优先处理）

1. 降低 `learning_rate`（→ `5e-5` 或 `3e-5`），防止少数类被平均梯度淹没
2. 增大 `r`（→ `64`），提升模型对少数类特征的表达能力
3. 增加 `num_train_epochs`（→ `4` 或 `5`），给模型更多学习机会
4. 开启 `finetune_mlp_modules=True`，覆盖更多参数
5. 切换 `lr_scheduler_type=cosine`，后期 lr 衰减更温和

#### neg_recall ≥ 0.85 但 accuracy 偏低（模型偏向预测负面）

1. 适当提高 `learning_rate`（→ `3e-4`），减少对少数类的过拟合
2. 试小 `r`（`16` 或 `8`），限制模型自由度
3. 减少 `num_train_epochs`（→ `2`），防止对少数类过度训练

### 终止条件（满足任意一条进入 Phase 2）

1. `accuracy ≥ 0.90 且 neg_recall ≥ 0.85`
2. 15 轮实验跑完
3. 连续 6 轮无提升
4. 阶段 A+B 完成且稳定达到 `neg_recall ≥ 0.80`，可提前进入

---

## Phase 2：最终测试评估（只做一次！）

```bash
python evaluate.py --split test 2>&1 | tee logs/eval_final_test.log

python -c "
import json
m = json.load(open('checkpoints/bestmodel/eval_test_metrics.json'))
print('=== 最终测试集结果 ===')
print(f'Accuracy     : {m[\"accuracy\"]}')
print(f'Macro-F1     : {m[\"macro_f1\"]}')
print(f'负面召回率   : {m[\"neg_recall\"]}')
print(f'综合评分     : {m[\"composite_score\"]}')
"
```

### 手动评估（备用）

如果 bestmodel 目录下没有 eval_test_metrics.json，手动评估：

```bash
python evaluate.py --split test --checkpoint checkpoints/bestmodel
```

---

## Phase 3：模型导出（合并权重）

```bash
python -c "
from unsloth import FastModel
import importlib.util

spec = importlib.util.spec_from_file_location('lora_config', 'lora_config.py')
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg  = mod.config

model, tokenizer = FastModel.from_pretrained(
    'checkpoints/bestmodel',
    max_seq_length=cfg['max_seq_length'],
    load_in_4bit=cfg['load_in_4bit'],
    dtype=None,
)
model.save_pretrained_merged(
    'checkpoints/gemma4_sentiment_merged',
    tokenizer,
    save_method='merged_16bit',
)
print('合并完成: checkpoints/gemma4_sentiment_merged')
"
```

---

## 快速问题排查

| 现象 | 可能原因 | 解决 |
| --- | --- | --- |
| `CUDA out of memory` | VRAM 不足 | `per_device_train_batch_size` 减半 |
| loss 停在 13-15 不降 | E4B 多模态特性，正常 | 等第一个 epoch 结束看 eval_loss |
| evaluate 全输出"中性" | 模型未学到 | 检查 `train_on_responses_only` 的 instruction_part / response_part |
| JSON 解析失败率 >20% | Prompt 输出格式不稳定 | 检查 evaluate.py 正则匹配 |
| neg_recall 持续 < 0.80 | 类别不平衡 | 参考 neg_recall 专项策略 |

---

## 变更日志

### v3.0 — 2026-04-17 | 统一文档，删除均衡集链路验证

| 模块 | 改动 | 目的 |
|------|------|------|
| 文档结构 | 合并 FULL_WORKFLOW_PROMPT.md + program.md | 消除重叠，单文件驱动 |
| Phase 1 | 删除均衡集相关步骤 | 只用全量集 |
| 优化目标 | 只保留 accuracy + neg_recall | 去掉 composite_score |
| Phase 2/3 | test 评估 + merged_16bit 导出 | 精简部署流程 |

### v2.2 — 2026-04-15 | 简化评估流程 + 模型持久化

- train.py [6/6] 去掉 per-epoch 评估，只评估最终模型
- 每轮模型保存到 checkpoints/R{N}/ + checkpoints/bestmodel/

### v2.1 — 2026-04-14 | 优化目标改为 accuracy + neg_recall + 负样本过采样

- 优化目标：composite_score → accuracy + neg_recall
- 新增负样本过采样策略（负面 1.4%→9.0%）
- experiment.py 记录管理

### v1.1 — 2026-04-13 | A800 优化 + 双轨追踪机制

- load_in_4bit: True→False（bf16 精度更高）
- batch_size: 1→16, grad_accum: 4→1
- r: 16→64, max_seq_length: 1024
- 新增双轨追踪 + 五阶段搜索策略

### v1.0 — 2026-04-11 | 初始版本

- 基础搜索空间 + QLoRA 4bit + batch=1 + r=16
