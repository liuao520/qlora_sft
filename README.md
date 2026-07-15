# Gemma QLoRA SFT — 情感分类微调全流程

基于 Unsloth + QLoRA 对 Gemma 4 E4B 进行监督微调（SFT），实现汽车行业舆情文章的三分类（正面/负面/中性）。

## 特性

- **全流程自动化**：环境检查 → 超参搜索 → 最终评估 → 模型导出
- **Unsloth 加速**：BF16 + TF32 + SDPA Attention + Gradient Checkpointing
- **类别不平衡处理**：训练时自动过采样负样本（1.4% → 9.0%）
- **AI 驱动超参搜索**：通过 `program.md` 定义搜索策略，由 Claude Code Agent 自动迭代
- **Prompt Optimizer 子项目**：基于 DSPy 的 Prompt 自动优化工具

## 目录结构

```
├── train.py                  # 训练主流程（5步：加载→LoRA→数据→训练→评估）
├── evaluate.py               # 批量推理 + 指标计算
├── lora_config.py            # 单一配置文件（超参搜索唯一修改入口）
├── merge_lora_for_vllm.py    # 合并 LoRA 权重用于 vLLM 部署
├── vllm_infer_client.py      # vLLM 推理客户端
├── build_gemma_dataset_with_report.py  # 数据集构建 + 分析报告
├── program.md                # 超参搜索策略文档（给 AI Agent 看的）
├── CLAUDE.md                 # Claude Code 协作指引
├── run.sh                    # 一键启动脚本
├── gemma4_dataset/           # 训练/验证/测试数据集
├── prompt_optimizer/         # DSPy Prompt 优化工具（子项目）
├── openseek_prompt/          # OpenSeek Prompt 优化实验
└── qwen35_dataset/           # Qwen 3.5 数据集（备用）
```

## 快速开始

### 环境要求

- NVIDIA GPU（推荐 A800 80GB，支持 BF16）
- Python 3.10+
- CUDA 12.x

### 安装

```bash
pip install unsloth torch transformers trl datasets
```

### 训练

```bash
# 1. 修改 lora_config.py 中的模型路径和数据路径
# 2. 运行训练
python train.py

# 3. 评估验证集
python evaluate.py --split val

# 4. 评估测试集（只做一次！）
python evaluate.py --split test
```

### 超参搜索（AI Agent 模式）

```bash
# 通过 Claude Code 启动自动搜索
# Agent 会读取 program.md 中的搜索策略，自动修改 lora_config.py 并运行训练
claude "按照 program.md 开始超参搜索"
```

## 评估指标

- **Accuracy**：总体准确率
- **Macro F1**：宏平均 F1
- **neg_recall**：负面召回率（硬门槛 ≥ 0.80）

## License

MIT
