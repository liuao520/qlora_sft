
## 5. 全流程深度剖析

### 5.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      Streamlit Web (app.py)                      │
│                                                                   │
│  用户点击 [Quick] / [Full] / [Custom]                             │
│       │                                                           │
│       ▼                                                           │
│  start_pipeline() ──→ 启动后台 Thread ──→ _run_pipeline_thread() │
│       │                                      │                   │
│       │                              ┌───────▼────────┐          │
│       │                              │ PipelineState   │          │
│       │                              │ (线程安全中间对象)│          │
│       │                              │ .phase          │          │
│  st_autorefresh                     │ .progress       │          │
│  每3秒刷新页面  ←── 读取状态 ←────── │ .msg            │          │
│                                       │ .log[]          │          │
│                                       │ .result         │          │
│                                       └─────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                    │
                    ▼ 后台线程内部
┌─────────────────────────────────────────────────────────────────┐
│                  optimizer.py: run_full_pipeline()                │
│                                                                   │
│  Step 0: 初始化 ─ LLM连接 + 数据加载+采样                        │
│  Step 1: Phase 0 ─ 零样本基线 (手工Prompt直接推理)               │
│  Step 2: Phase 1 ─ BootstrapFewShot (自动选few-shot demo)        │
│  Step 3: Phase 2 ─ MIPROv2核心优化 (生成指令+Bayesian搜索)       │
│  Step 4: Phase 3 ─ 测试集验证 (从未参与优化的数据)               │
│  Step 5: 保存结果 (指标JSON + 模型JSON)                          │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Step 0: 数据流 (`data_loader.py`)

```
原始数据 (gemma4_dataset/train_all.jsonl, ~8万条)
    │
    │  原始格式: {"messages": [
    │    {"role": "system",    "content": "..."},
    │    {"role": "user",      "content": "文章内容..."},
    │    {"role": "assistant", "content": "{\"data\":{\"emotion\":\"正面\"}}"}
    │  ]}
    │
    ▼  _parse_record(): 从 messages 提取 user.content + assistant.label
{"text": "文章内容...", "label": "正面"}
    │
    ▼  stratified_sample(): 按标签分层，每类取 N 条 (seed=42 保证可复现)
    │   正面: 8万中取100  负面: 8万中取100  中性: 8万中取100
    │
    ▼  存入 data/train_sampled.jsonl (缓存加速下次加载)
[
  {"text": "...", "label": "正面"},
  {"text": "...", "label": "负面"},
  ...
]
```

三种数据加载路径:

| 场景 | 调用方式 | 说明 | 耗时 |
|------|---------|------|------|
| Quick/Custom | `prepare_datasets(use_cached=True)` → `stratified_sample` 下采样 | 读缓存文件再按用户设定裁剪 | <1s |
| Full | `prepare_datasets(use_full=True)` | 从原始8万条JSONL重新分层采样 | ~2min |
| 首次/重建 | `prepare_datasets(use_cached=False)` | 读原始 → 采样 → 写缓存 | ~2min |

### 5.3 Step 0.5: 格式转换 (`examples_to_dspy`)

```
{"text": "文章...", "label": "正面"}
        │
        ▼
dspy.Example(article="文章...", sentiment="正面").with_inputs("article")
        │
        │  article = 输入字段 (with_inputs 标记为模型输入)
        │  sentiment = 输出字段 (模型需要预测的目标)
        ▼
```

### 5.4 Step 1: Phase 0 — 零样本基线

```python
zero_shot = SentimentClassifier(use_cot=True)
# 内部: self.predictor = dspy.ChainOfThought(SentimentSignature)
```

**ChainOfThought 做了什么？** 把 Signature 拆成多步推理:

```
输入: article="深蓝S05空间够用..."
    │
    ▼  发给 LLM 的完整 prompt:
┌─────────────────────────────────────────────┐
│ 你是一个专业的舆情监测分析助手...            │  ← Signature.docstring 作为指令
│                                              │
│ 按以下步骤思考：                             │
│ 1. 提取关键词和情感词                        │
│ 2. 判断关联程度                              │
│ 3. 推断情感倾向                              │
│ 4. 给出最终分类                              │
│                                              │
│ Article: 深蓝S05空间够用...                  │  ← InputField
│ Reasoning: Let's think step by step...       │  ← OutputField (CoT自动生成)
│ Sentiment: 正面                              │  ← OutputField
└─────────────────────────────────────────────┘
    │
    ▼  LLM 返回
reasoning="1.关键词:深蓝S05,空间,够用..."
sentiment="正面"
```

**evaluate() 过程**:
- 对 val_ds 每条样本调 `model(article=ex.article)` → 逐条调 API 推理
- 对比 `pred.sentiment == ex.sentiment`
- `compute_metrics()` → sklearn 算 accuracy, macro_f1, per-class recall

### 5.5 Step 2: Phase 1 — BootstrapFewShot

```
BootstrapFewShot 的 compile() 过程:

train_ds = [ex1(正面), ex2(负面), ex3(中性), ...]  (60条)
    │
    ▼  对每条训练数据:
    │   1. 用当前模型推理: pred = classifier(article=ex.article)
    │   2. 用 metric 评估: score = sentiment_metric(ex, pred)
    │      - 预测正确 + 是负面 → 2.0分 (最高优先!)
    │      - 预测正确 + 非负面 → 1.0分
    │      - 预测错误 → 0.0分 (不选为demo)
    │   3. score > 0 的样本 → 作为 few-shot demo
    │
    ▼  最多选 4 条 demo (max_bootstrapped_demos=4)
    │   存入模型: model.predictor.demos = [demo1, demo2, demo3, demo4]
    │
    ▼  之后的推理, prompt 自动带上 demo:
┌─────────────────────────────────────────────┐
│ 指令...                                      │
│                                              │
│ --- Example 1 ---                            │  ← 自动注入的 few-shot
│ Article: [demo1的文章]                       │
│ Reasoning: [demo1的推理过程]                  │
│ Sentiment: 正面                              │
│                                              │
│ --- Example 2 ---                            │
│ ...                                          │
│                                              │
│ Article: [当前要分类的文章]                   │
│ Reasoning:                                   │
│ Sentiment:                                   │
└─────────────────────────────────────────────┘
```

**关键**: BootstrapFewShot **只选 demo，不改指令**。Phase 1 的指令还是手工写的那个。

### 5.6 Step 3: Phase 2 — MIPROv2 核心（最重要）

```
MIPROv2 的 compile() 分3个子步骤:

═══════════════════════════════════════════════════
子步骤A: Bootstrap 候选 demo 集
═══════════════════════════════════════════════════

  多次随机子集训练 → 得到 6 组不同的 few-shot 候选集

  candidates_demos = [
    [demo_A1, demo_A2, demo_A3, demo_A4],  ← 候选集1
    [demo_B1, demo_B2],                     ← 候选集2
    [demo_C1, demo_C2, demo_C3],           ← 候选集3
    ...                                      ← 共6组
  ]

═══════════════════════════════════════════════════
子步骤B: 自动生成候选指令
═══════════════════════════════════════════════════

  用 LLM 分析训练数据特征, 自动写3条新指令:

  Prompt to LLM:
    "分析这批数据的特点，写出3条不同的分类指令..."
    + 训练数据的摘要统计
    + DSPy 内置的 prompting tips

  生成的指令示例:
  instruction_1: "你是长安汽车舆情分析专员, 严格按标准分类..."
  instruction_2: "作为情感分析专家, 关注关键词的褒贬义..."
  instruction_3: "请基于以下判定标准对文章分类..."

  candidates_instructions = [instruction_1, instruction_2, instruction_3]

═══════════════════════════════════════════════════
子步骤C: Bayesian 搜索最优组合
═══════════════════════════════════════════════════

  搜索空间: instruction_i ∈ {1,2,3} × demo_set_j ∈ {1..6}
  共 3×6 = 18 种组合

  用 optuna (TPE采样器) 搜索:
  for trial in range(10):  # auto='light' 默认10次
    │
    ├→ optuna 建议一组 (i, j)
    ├→ 构造模型: instruction=candidates_instructions[i], demos=candidates_demos[j]
    ├→ 在 val_ds 上评估: weighted_score = Σ sentiment_metric(ex, pred)
    │     负面正确: 每条2分, 其他正确: 每条1分, 错误: 0分
    │     → 优化器天然偏向提高负面召回率!
    ├→ 反馈分数给 optuna
    └→ optuna 更新概率模型, 选下一组更有希望的组合

  最终返回: 分数最高的 (指令+demo) 组合
```

**这就是优化后 Prompt 发生质变的原因**:

```
原始手工指令 (68字):
  "你是一个专业的舆情监测分析助手。按4步思考..."
  → 没有定义"正面/负面/中性"各自的标准
  → LLM 对中性类判断模糊 → neu_recall = 0.533

MIPROv2 自动生成的指令 (538字):
  "你是长安汽车实时舆情监测团队的资深分析专员...
   严格遵循以下标准:
   - 负面: 产品缺陷、业绩下滑、售后故障...
   - 正面: 功能赞扬、推广内容、用户好评...
   - 中性: 客观报道、平衡评价、二手车交易..."
  → 每个类别有了明确判定标准
  → LLM 对中性类不再模糊 → neu_recall = 0.867 (+62.5%)
```

### 5.7 Step 4: Phase 3 — 测试集验证

```
best_model = miprov2_result["model"]

evaluate(best_model, test_ds)
  │
  ├→ test_ds: 从未参与训练和优化的数据
  ├→ 逐条推理, 计算指标
  └→ 检查 neg_recall >= 0.80 是否达标
```

**val vs test 的区别**:
- **val_ds**: 参与了 MIPROv2 的搜索过程（每个 trial 在 val 上打分）→ 可能过拟合
- **test_ds**: 从未暴露给优化器 → 是真正的泛化指标

### 5.8 Step 5: 保存结果

两个文件:

```
run_{timestamp}.json — 全部指标:
{
  "timestamp": "20260506_150827",
  "results": [
    {"phase": "zero_shot",           "accuracy": 0.756, "neg_recall": 0.800, ...},
    {"phase": "baseline_bootstrap",  "accuracy": 0.756, "neg_recall": 0.800, ...},
    {"phase": "miprov2_optimized",   "accuracy": 0.822, "neg_recall": 0.800, ...},
    {"phase": "test_final",          "accuracy": 0.778, "neg_recall": 0.867, ...}
  ],
  "target_met": true
}

model_{timestamp}.json — 优化后的模型 (指令+few-shot):
{
  "predictor.predict": {
    "signature": {
      "instructions": "你是长安汽车实时舆情监测团队的资深分析专员...",
    },
    "demos": [
      {"article": "...", "reasoning": "...", "sentiment": "正面"},
      {"article": "...", "reasoning": "...", "sentiment": "正面"},
      {"article": "...", "reasoning": "...", "sentiment": "正面"},
      {"article": "...", "reasoning": "...", "sentiment": "负面"}
    ]
  }
}
```

`report.py` 的 `extract_optimized_prompt()` 读 model JSON，取出 `instructions` 和 `demos`。

---

##  Web 实时刷新机制

```
用户点 [Quick]
    │
    ├→ start_pipeline("quick")
    │     │
    │     ├→ PipelineState.reset()    ← 清空旧状态
    │     ├→ PipelineState.running=True
    │     └→ threading.Thread(target=_run_pipeline_thread)
    │           │
    │           │  后台线程:
    │           ├→ run_full_pipeline(quick_config={20,15,15}, on_progress=state.on_progress)
    │           │     │
    │           │     ├→ [init]    on_progress("init",    "Setting up LLM...", 0.0)
    │           │     ├→ [phase0]  on_progress("phase0",  "Zero-shot...", 0.15)
    │           │     ├→ [evaluate] 每条: on_progress("evaluate", "[1/45] OK...", 0.02)
    │           │     ├→ [phase1]  on_progress("phase1",  "BootstrapFewShot...", 0.30)
    │           │     ├→ [phase2]  on_progress("phase2",  "MIPROv2...", 0.40)  ← 最耗时
    │           │     ├→ [phase3]  on_progress("phase3",  "Test...", 0.85)
    │           │     └→ state.finish(result=all_metrics)
    │           │          → state.running=False, state.result={...}, state.phase="done"
    │           └─ 线程结束
    │
    ├→ st.rerun()  ← 立即刷新一次
    │
    └→ st_autorefresh(interval=3000)  ← 每3秒自动刷新页面

每次刷新:
  main() 重新执行
    │
    ├→ ps = get_pipeline_state()  ← 读取后台线程的最新状态
    │
    ├→ if ps.running:
    │     render_flow_diagram(ps.phase)   ← 显示当前阶段
    │     st.progress(ps.progress)        ← 进度条
    │     st_autorefresh(3000)            ← 继续刷新
    │
    ├→ if ps.result:
    │     render_metrics_table()          ← 指标表格
    │     render_before_after()           ← Prompt前后对比
    │     st.line_chart()                 ← 趋势图
    │
    └→ if not ps.running and not ps.result:
          显示 "Previous Results" (历史数据)
```

**为什么用 `PipelineState` + `@st.cache_resource` 而不是 `st.session_state`？**

| | `st.session_state` | `PipelineState` |
|---|---|---|
| 主线程读写 | 可以 | 可以 |
| 后台线程读写 | **KeyError** | **可以** |
| rerun 后保留 | 保留 | 保留 |

同理，DSPy 的 `dspy.configure()` 只能主线程调用，后台线程改用 `dspy.context(lm=...)` 绑定 LM。

---

## 技术架构

```
prompt_optimizer/
├── config.py          # 单一配置 (API, 采样, 优化参数)
├── data_loader.py     # JSONL 加载 + 均衡采样 + 缓存
├── dspy_module.py     # DSPy Signature + CoT Module + 加权指标
├── optimizer.py       # MIPROv2 + BootstrapFewShot 优化器
├── optimize.py        # CLI 入口 (--quick / --phase)
├── report.py          # 优化报告 (前后对比 + 指标)
├── app.py             # Streamlit Web 界面 (实时流程 + 手动配置)
└── results/           # 优化结果 + 模型 + 报告
```

---
 