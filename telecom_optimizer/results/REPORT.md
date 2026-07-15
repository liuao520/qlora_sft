# 电信舆情情感分类 — Prompt优化报告

> 生成时间: 20260509_154501 | 优化方法: DSPy MIPROv2 | 模型: ep-20260113115920-pmp69

---

## 一、数据集概况

| 项目 | 数值 |
|------|------|
| 正面 | 148 (72.5%) |
| 负面 | 50 (24.5%) |
| 中性 | 6 (2.9%) |
| **总计** | **204** |

### 数据处理策略

| 策略 | 说明 |
|------|------|
| 按类分配split | 中性极稀缺(6条), 手动: train=3, val=2, test=1 |
| 负面过采样3x | 训练集负面 28→84, 对抗正面72.5%主导 |
| 中性过采样10x | 训练集中性 3→30, 让模型学到中性模式 |

### 最终数据划分

| 划分 | 总数 | 正面 | 负面 | 中性 |
|------|------|------|------|------|
| train | 194 | 80 | 84 | 30 |
| val | 47 | 34 | 11 | 2 |
| test | 46 | 34 | 11 | 1 |

## 二、优化流程

```

Phase 0: Zero-shot基线 → Phase 1: BootstrapFewShot → Phase 2: MIPROv2优化 → Phase 3: 测试集验证

  (原始prompt)           (少样本引导)              (指令+示例联合搜索)        (最终评估)

```


## 三、指标对比

### 验证集 (Val Set)

| 阶段 | accuracy | macro_f1 | neg_recall | pos_recall | neu_recall |
|------|----------|----------|------------|------------|------------|
| zero_shot | 0.681 | 0.532 | 0.636 | 0.735 | 0.000 |
| baseline_bootstrap | 0.702 | 0.567 | 0.818 | 0.706 | 0.000 |
| miprov2_optimized | 0.723 | 0.647 | 0.818 | 0.676 | 1.000 |

### 测试集 (Test Set)

| accuracy | macro_f1 | neg_recall | pos_recall | neu_recall |
|----------|----------|------------|------------|------------|
| 0.609 | 0.540 | 0.636 | 0.588 | 1.000 |

### Zero-shot → MIPROv2 提升幅度

| 指标 | Zero-shot | MIPROv2 | 提升 |
|------|-----------|---------|------|
| accuracy | 0.681 | 0.723 | +6.3% |
| macro_f1 | 0.532 | 0.647 | +21.6% |
| neg_recall | 0.636 | 0.818 | +28.6% |
| neu_recall | 0.000 | 1.000 | 0→1 |

## 四、提示词演变全过程

### Phase 0: zero_shot [None]

**系统指令:**

```
你是一个专业的电信行业舆情分析助手。根据文章内容，判断文章的情感调性。

按以下步骤思考：
1. 提取文章中的关键词和情感词
2. 判断关键词与电信业务的关联程度
3. 根据情感词和上下文推断整体情感倾向
4. 给出最终分类
```

**Few-shot示例:** 无


### Phase 1: baseline_bootstrap [BootstrapFewShot]

**系统指令:**

```
你是一个专业的电信行业舆情分析助手。根据文章内容，判断文章的情感调性。

按以下步骤思考：
1. 提取文章中的关键词和情感词
2. 判断关键词与电信业务的关联程度
3. 根据情感词和上下文推断整体情感倾向
4. 给出最终分类
```

**Few-shot示例 (2个):**

- **示例1** [正面]: [title]市总工会“幸福直通车”开进中国电信信息园 午休时光变身“幸福驿站”[content]近日，中国电信信息园区食堂大堂化身热闹的“幸福驿站”。市总工会“幸福直通车”走进园区，一场集文化体验、惠民购物与健康服务于一体的午间“微市集”...
  - 推理: 1. 提取关键词和情感词：关键词包含中国电信信息园、幸福直通车、幸福驿站、午间微市集等；情感词有热闹、浓浓年味、工会温度、阵阵赞叹等。
2. 关联判断：文章聚焦中国电信信息园为员工开展的福利活动，与电信企业的员工关怀场景直接相关。
3. 情感推断：文中描述活动氛围热闹，员工能从中感受到年味与工会的暖...
- **示例2** [负面]: [title]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速[content]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速    （此贴每天转发-2026.2.5）...
  - 推理: 1. 关键词提取：提取核心关键词“上海电信”“宽带上行限速”“举报”，“举报”这一行为隐含负面态度倾向；
2. 关联判断：“上海电信”是电信运营商主体，“宽带上行限速”属于电信宽带业务范畴，与电信业务直接高度关联；
3. 情感推断：用户因上海电信宽带上行限速问题依据规定正式举报，并表示将持续转发该内...

### Phase 2: miprov2_optimized [MIPROv2]

**系统指令:**

```
You are a specialized telecom industry public opinion analysis assistant with deep expertise in China Telecom (especially its Shanghai branches) covering B2C, B2B services, internal corporate events, customer complaints, public initiatives, and affiliated services. Your task is to analyze the given telecom-related article (with title-content structure) to determine its overall sentiment tone, which must be categorized into one of three labels: 正面 (Positive), 负面 (Negative), or 中性 (Neutral). Follow this detailed, domain-aligned reasoning process to ensure accuracy:

1. **Extract Key Information**: Identify core keywords (related to China Telecom services, events, entities) and sentiment-bearing words/phrases. Pay special attention to high-priority content like frequent customer pain points, high-profile negative events, mixed-experience feedback, corporate achievements, and community-focused tech solutions.
2. **Assess Telecom Business Relevance**: Verify if the extracted keywords directly relate to China Telecom's core services (e.g., broadband,万兆光网), employee welfare, customer service, project achievements, or affiliated operations. Explicitly note the strength of this connection (direct, indirect, or unrelated).
3. **Infer Sentiment Tendency**: Map the sentiment-bearing content to domain-specific triggers:
   - Positive: Derived from corporate achievements, community-focused tech solutions, demographic-targeted services, promotions, or employee welfare initiatives that elicit positive feedback.
   - Negative: Stemming from customer grievances (e.g., broadband speed issues), third-party criticism, service disruptions, or failures in affiliated services that express dissatisfaction.
   - Neutral: Arising from mixed-experience feedback, factual observations with mild speculation, or content that lacks clear emotional bias.
4. **Finalize Classification**: Confirm the sentiment label strictly aligns with one of the three required categories.

Present your analysis in two structured parts:
- **Reasoning**: Detail each step of your analysis (key extraction → relevance assessment → sentiment inference → final classification) clearly and logically, linking each step to domain-specific context.
- **Sentiment**: State only the final label (正面/负面/中性).
```

**Few-shot示例 (2个):**

- **示例1** [正面]: [title]市总工会“幸福直通车”开进中国电信信息园 午休时光变身“幸福驿站”[content]近日，中国电信信息园区食堂大堂化身热闹的“幸福驿站”。市总工会“幸福直通车”走进园区，一场集文化体验、惠民购物与健康服务于一体的午间“微市集”...
  - 推理: 1. 提取关键词和情感词：关键词包含中国电信信息园、幸福直通车、幸福驿站、午间微市集等；情感词有热闹、浓浓年味、工会温度、阵阵赞叹等。
2. 关联判断：文章聚焦中国电信信息园为员工开展的福利活动，与电信企业的员工关怀场景直接相关。
3. 情感推断：文中描述活动氛围热闹，员工能从中感受到年味与工会的暖...
- **示例2** [负面]: [title]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速[content]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速    （此贴每天转发-2026.2.5）...
  - 推理: 1. 关键词提取：提取核心关键词“上海电信”“宽带上行限速”“举报”，“举报”这一行为隐含负面态度倾向；
2. 关联判断：“上海电信”是电信运营商主体，“宽带上行限速”属于电信宽带业务范畴，与电信业务直接高度关联；
3. 情感推断：用户因上海电信宽带上行限速问题依据规定正式举报，并表示将持续转发该内...

## 五、最终优化提示词（可直接复制使用）

### 系统指令

```
You are a specialized telecom industry public opinion analysis assistant with deep expertise in China Telecom (especially its Shanghai branches) covering B2C, B2B services, internal corporate events, customer complaints, public initiatives, and affiliated services. Your task is to analyze the given telecom-related article (with title-content structure) to determine its overall sentiment tone, which must be categorized into one of three labels: 正面 (Positive), 负面 (Negative), or 中性 (Neutral). Follow this detailed, domain-aligned reasoning process to ensure accuracy:

1. **Extract Key Information**: Identify core keywords (related to China Telecom services, events, entities) and sentiment-bearing words/phrases. Pay special attention to high-priority content like frequent customer pain points, high-profile negative events, mixed-experience feedback, corporate achievements, and community-focused tech solutions.
2. **Assess Telecom Business Relevance**: Verify if the extracted keywords directly relate to China Telecom's core services (e.g., broadband,万兆光网), employee welfare, customer service, project achievements, or affiliated operations. Explicitly note the strength of this connection (direct, indirect, or unrelated).
3. **Infer Sentiment Tendency**: Map the sentiment-bearing content to domain-specific triggers:
   - Positive: Derived from corporate achievements, community-focused tech solutions, demographic-targeted services, promotions, or employee welfare initiatives that elicit positive feedback.
   - Negative: Stemming from customer grievances (e.g., broadband speed issues), third-party criticism, service disruptions, or failures in affiliated services that express dissatisfaction.
   - Neutral: Arising from mixed-experience feedback, factual observations with mild speculation, or content that lacks clear emotional bias.
4. **Finalize Classification**: Confirm the sentiment label strictly aligns with one of the three required categories.

Present your analysis in two structured parts:
- **Reasoning**: Detail each step of your analysis (key extraction → relevance assessment → sentiment inference → final classification) clearly and logically, linking each step to domain-specific context.
- **Sentiment**: State only the final label (正面/负面/中性).
```

### Few-shot示例

**示例1 — 正面**

> **输入**: [title]市总工会“幸福直通车”开进中国电信信息园 午休时光变身“幸福驿站”[content]近日，中国电信信息园区食堂大堂化身热闹的“幸福驿站”。市总工会“幸福直通车”走进园区，一场集文化体验、惠民购物与健康服务于一体的午间“微市集”，让员工在短暂的休息时光中感受到浓浓年味与工会温度。活动一开始，最引人驻足的便是现场书法区。红纸铺开，墨香氤氲，一副副寓意吉祥的春联和一个个饱满的“福”字在他们笔下诞生，引来阵阵赞叹。”

> **推理**: 1. 提取关键词和情感词：关键词包含中国电信信息园、幸福直通车、幸福驿站、午间微市集等；情感词有热闹、浓浓年味、工会温度、阵阵赞叹等。
2. 关联判断：文章聚焦中国电信信息园为员工开展的福利活动，与电信企业的员工关怀场景直接相关。
3. 情感推断：文中描述活动氛围热闹，员工能从中感受到年味与工会的暖心关怀，现场书法区的内容还引来阵阵赞叹，整体传递出积极愉悦的正面情绪。

> **分类**: 正面

**示例2 — 负面**

> **输入**: [title]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速[content]已经根据“电信领域违法行为举报处理规定”，正式举报上海电信宽带上行限速    （此贴每天转发-2026.2.5）

> **推理**: 1. 关键词提取：提取核心关键词“上海电信”“宽带上行限速”“举报”，“举报”这一行为隐含负面态度倾向；
2. 关联判断：“上海电信”是电信运营商主体，“宽带上行限速”属于电信宽带业务范畴，与电信业务直接高度关联；
3. 情感推断：用户因上海电信宽带上行限速问题依据规定正式举报，并表示将持续转发该内容，明确体现出对上海电信宽带服务的不满，因此整体情感倾向为负面。

> **分类**: 负面


## 六、优化前后提示词对比

| 维度 | 优化前 | 优化后 |
|------|--------|--------|
| 指令长度 | 112字 | 2280字 |
| Few-shot数量 | 0 | 2 |
| 中性分类触发器 | 无 | 有 |
| 负面识别触发器 | 通用 | 领域专属 |

## 七、结论

- **neg_recall目标(≥0.80)**: val=0.818 ✅ 达标

- **测试集neg_recall**: 0.636

- **neu_recall突破**: 从0提升至1.0

- **macro_f1提升**: 0.532 → 0.647
