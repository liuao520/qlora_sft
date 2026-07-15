#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemma 数据集构建 v2 — 全量数据 + 分层均衡 + 分析报告
策略: 负面全保留 + 正面/中性按比例下采样(负面×3倍)
      同时输出 全量集(all_) + 均衡集(balanced_) 两套数据
"""

import pandas as pd
import numpy as np
import json
import os
import random
import warnings
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── 中文字体 ──────────────────────────────────────
def apply_chinese_style():
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "PingFang SC",
        "WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

apply_chinese_style()

# ── 配置 ──────────────────────────────────────────
EXCEL_PATH = r"F:\liuhao\qlora_sft\gemma_dataset\数据应用部长安数据集.xlsx"
OUTPUT_DIR = r"F:\liuhao\qlora_sft\gemma_dataset"
REPORT_DIR = r"F:\liuhao\qlora_sft\gemma_dataset\report"
DATA_DIR   = r"F:\liuhao\qlora_sft\gemma_dataset\datas"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

VALID_LABELS = {"正面", "负面", "中性"}

# 均衡策略: 负面全保留, 正面/中性采样到负面 × FACTOR
NEG_FACTOR = 3  # 正面/中性 = 负面 × 3

FIELDS = {
    "car_company": "车企",
    "brand":       "品牌",
    "model":       "车型",
    "platform":    "网络来源",
    "pub_type":    "发布者属性",
    "title":       "标题",
    "content":     "内容",
    "label":       "调性",
}

COLORS = {"正面": "#4CAF50", "负面": "#F44336", "中性": "#FFC107"}

def save_fig(name, dpi=150):
    path = os.path.join(REPORT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  [CHART] {path}")
    return path

saved_figs = []

# ══════════════════════════════════════════════════
# Step 1: 读取
# ══════════════════════════════════════════════════
print("=" * 60)
print("Step 1: 读取 Excel")
print("=" * 60)

df = pd.read_excel(EXCEL_PATH, dtype=str)
print(f"原始: {len(df)} 行, {len(df.columns)} 列")

col_rename = {v: k for k, v in FIELDS.items()}
existing_rename = {k: v for k, v in col_rename.items() if k in df.columns}
df = df.rename(columns=existing_rename)

# ══════════════════════════════════════════════════
# Step 2: 处理前分析
# ══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 2: 处理前数据分析")
print("=" * 60)

df_valid = df[df["label"].isin(VALID_LABELS)].copy()
invalid_count = len(df) - len(df_valid)

print(f"有效标签: {len(df_valid)} / {len(df)}  (无效/未知: {invalid_count})")

label_before = df_valid["label"].value_counts()
for lbl in ["正面", "负面", "中性"]:
    if lbl in label_before.index:
        print(f"  {lbl}: {label_before[lbl]}")

# ── 图1: 处理前调性分布 ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
labels = [l for l in ["正面", "负面", "中性"] if l in label_before.index]
counts = [label_before[l] for l in labels]
bars = ax.bar(labels, counts, color=[COLORS[l] for l in labels],
              width=0.5, edgecolor="white", linewidth=1.2)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
            f"{cnt}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("处理前 — 调性分布", fontsize=14, fontweight="bold")
ax.set_ylabel("样本数")
ax.set_ylim(0, max(counts) * 1.15)

ax2 = axes[1]
ax2.pie(counts, labels=labels, colors=[COLORS[l] for l in labels],
        autopct="%1.1f%%", startangle=90, textprops={"fontsize": 11})
ax2.set_title("处理前 — 占比", fontsize=14, fontweight="bold")
save_fig("01_before_sentiment.png")
saved_figs.append("01_before_sentiment.png")

# ── 图2: 平台分布 Top10 ──────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
platform_counts = df_valid["platform"].value_counts().head(10)
bars = ax.barh(range(len(platform_counts)), platform_counts.values,
               color="#2196F3", edgecolor="white")
ax.set_yticks(range(len(platform_counts)))
ax.set_yticklabels(platform_counts.index)
ax.invert_yaxis()
for i, v in enumerate(platform_counts.values):
    ax.text(v + max(platform_counts)*0.01, i, str(v), va="center", fontsize=10)
ax.set_title("处理前 — 平台分布 Top 10", fontsize=14, fontweight="bold")
ax.set_xlabel("样本数")
save_fig("02_platform_dist.png")
saved_figs.append("02_platform_dist.png")

# ── 图3: 车型分布 Top15 ──────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
model_counts = df_valid["model"].value_counts().head(15)
bars = ax.barh(range(len(model_counts)), model_counts.values,
               color="#FF9800", edgecolor="white")
ax.set_yticks(range(len(model_counts)))
ax.set_yticklabels(model_counts.index)
ax.invert_yaxis()
for i, v in enumerate(model_counts.values):
    ax.text(v + max(model_counts)*0.01, i, str(v), va="center", fontsize=10)
ax.set_title("处理前 — 车型分布 Top 15", fontsize=14, fontweight="bold")
ax.set_xlabel("样本数")
save_fig("03_model_dist.png")
saved_figs.append("03_model_dist.png")

# ── 图4: 内容长度分布 ────────────────────────────
df_valid["content_len"] = df_valid["content"].fillna("").str.len()
df_valid["title_len"] = df_valid["title"].fillna("").str.len()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax_idx, (col, title) in enumerate([("content_len", "内容长度"), ("title_len", "标题长度")]):
    ax = axes[ax_idx]
    vals = df_valid[col]
    ax.hist(vals, bins=50, color="#9C27B0", alpha=0.7, edgecolor="white")
    ax.axvline(vals.median(), color="red", linestyle="--", linewidth=2,
               label=f"中位数 {vals.median():.0f}")
    ax.axvline(vals.mean(), color="orange", linestyle="--", linewidth=2,
               label=f"均值 {vals.mean():.0f}")
    ax.set_title(f"处理前 — {title}分布", fontsize=14, fontweight="bold")
    ax.set_xlabel("字符数")
    ax.set_ylabel("频数")
    ax.legend(fontsize=10)
save_fig("04_text_length.png")
saved_figs.append("04_text_length.png")

# ── 图5: 空值率 ──────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
null_rates = {}
for col in FIELDS.keys():
    if col in df_valid.columns:
        null_cnt = df_valid[col].isna().sum() + (df_valid[col] == "").sum()
        null_rates[col] = null_cnt / len(df_valid) * 100

sorted_null = dict(sorted(null_rates.items(), key=lambda x: x[1], reverse=True))
colors_null = ["#F44336" if v > 50 else "#FF9800" if v > 10 else "#4CAF50"
               for v in sorted_null.values()]
bars = ax.bar(range(len(sorted_null)), sorted_null.values(),
              color=colors_null, edgecolor="white")
ax.set_xticks(range(len(sorted_null)))
ax.set_xticklabels(list(sorted_null.keys()), rotation=45, ha="right")
for bar, v in zip(bars, sorted_null.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_title("处理前 — 字段空值率", fontsize=14, fontweight="bold")
ax.set_ylabel("空值比例 (%)")
ax.set_ylim(0, 105)
save_fig("05_null_rate.png")
saved_figs.append("05_null_rate.png")

# ── 图6: 平台 × 调性 热力 ────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
top_platforms = df_valid["platform"].value_counts().head(5).index
cross = df_valid[df_valid["platform"].isin(top_platforms)].groupby(
    ["platform", "label"]
).size().unstack(fill_value=0)
for lbl in ["正面", "负面", "中性"]:
    if lbl not in cross.columns:
        cross[lbl] = 0
cross = cross[["正面", "负面", "中性"]]

im = ax.imshow(cross.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(3))
ax.set_xticklabels(["正面", "负面", "中性"], fontsize=12)
ax.set_yticks(range(len(cross.index)))
ax.set_yticklabels(cross.index, fontsize=11)
for i in range(len(cross.index)):
    for j in range(3):
        ax.text(j, i, str(int(cross.values[i, j])),
                ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if cross.values[i, j] > cross.values.max() * 0.6
                else "black")
ax.set_title("处理前 — 平台 × 调性交叉", fontsize=14, fontweight="bold")
plt.colorbar(im, ax=ax, shrink=0.8)
save_fig("06_platform_sentiment.png")
saved_figs.append("06_platform_sentiment.png")

# ══════════════════════════════════════════════════
# Step 3: 均衡策略 — 分层下采样 + 全量保留
# ══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 3: 数据均衡策略")
print("=" * 60)

neg_df = df_valid[df_valid["label"] == "负面"].copy()
pos_df = df_valid[df_valid["label"] == "正面"].copy()
neu_df = df_valid[df_valid["label"] == "中性"].copy()

n_neg = len(neg_df)
# 正面/中性采样到负面 × NEG_FACTOR (默认3倍)
n_pos_sample = min(len(pos_df), n_neg * NEG_FACTOR)
n_neu_sample = min(len(neu_df), n_neg * NEG_FACTOR)

pos_sampled = pos_df.sample(n=n_pos_sample, random_state=SEED)
neu_sampled = neu_df.sample(n=n_neu_sample, random_state=SEED)

df_balanced = pd.concat([neg_df, pos_sampled, neu_sampled], ignore_index=True)
df_balanced = df_balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"  策略: 负面全保留 + 正面/中性各采样到负面×{NEG_FACTOR}倍")
print(f"  负面: {n_neg} -> {n_neg} (全部保留)")
print(f"  正面: {len(pos_df)} -> {n_pos_sample} (采样 {n_pos_sample/len(pos_df)*100:.1f}%)")
print(f"  中性: {len(neu_df)} -> {n_neu_sample} (采样 {n_neu_sample/len(neu_df)*100:.1f}%)")
print(f"  均衡集总计: {len(df_balanced)}")

# 同时生成全量集 (用于有 class_weight 的训练)
df_all = df_valid.copy()
df_all = df_all.sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"  全量集总计: {len(df_all)} (负面保留率 {n_neg/len(neg_df)*100:.0f}%)")

# ── 图7: 处理前后对比 ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

label_balanced = df_balanced["label"].value_counts()
label_all = df_all["label"].value_counts()

# 处理前
ax = axes[0]
labels_b = [l for l in ["正面", "负面", "中性"] if l in label_before.index]
counts_b = [label_before[l] for l in labels_b]
ax.bar(labels_b, counts_b, color=[COLORS[l] for l in labels_b],
       width=0.5, edgecolor="white")
for lbl, cnt in zip(labels_b, counts_b):
    ax.text(labels_b.index(lbl), cnt + max(counts_b)*0.01,
            str(cnt), ha="center", fontweight="bold")
ax.set_title("处理前 (23,218条)", fontsize=14, fontweight="bold")
ax.set_ylabel("样本数")
ymax = max(max(counts_b), n_neg * NEG_FACTOR, len(pos_df)) * 1.15
ax.set_ylim(0, ymax)

# 均衡集
ax2 = axes[1]
labels_a = ["正面", "负面", "中性"]
counts_a = [label_balanced.get(l, 0) for l in labels_a]
ax2.bar(labels_a, counts_a, color=[COLORS[l] for l in labels_a],
        width=0.5, edgecolor="white")
for lbl, cnt in zip(labels_a, counts_a):
    ax2.text(labels_a.index(lbl), cnt + max(counts_a)*0.02,
             str(cnt), ha="center", fontweight="bold")
ax2.set_title(f"均衡集 ({len(df_balanced)}条)", fontsize=14, fontweight="bold")
ax2.set_ylim(0, ymax)

# 全量集
ax3 = axes[2]
counts_all = [label_all.get(l, 0) for l in labels_a]
ax3.bar(labels_a, counts_all, color=[COLORS[l] for l in labels_a],
        width=0.5, edgecolor="white")
for lbl, cnt in zip(labels_a, counts_all):
    ax3.text(labels_a.index(lbl), cnt + max(counts_all)*0.005,
             str(cnt), ha="center", fontweight="bold", fontsize=11)
ax3.set_title(f"全量集 ({len(df_all)}条)", fontsize=14, fontweight="bold")
ax3.set_ylim(0, ymax)

save_fig("07_before_after_comparison.png")
saved_figs.append("07_before_after_comparison.png")

# ══════════════════════════════════════════════════
# Step 4: 文本处理 + Prompt 构建
# ══════════════════════════════════════════════════
def clean_text(text, max_len=500):
    if pd.isna(text) or str(text).strip() in ("", "nan", "None"):
        return ""
    text = str(text).strip()
    return text[:max_len]

def smart_truncate(text, max_chars=400):
    """按句子截断, 避免语义断裂"""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    if not text or len(text) <= max_chars:
        return text
    sentences = re.split(r'([。！？])', text)
    result = ""
    for i in range(0, len(sentences) - 1, 2):
        sent = sentences[i] + (sentences[i+1] if i+1 < len(sentences) else "")
        if len(result) + len(sent) > max_chars:
            break
        result += sent
    return result.strip() or text[:max_chars]

def build_user_prompt(row):
    parts = []
    for key, label in [("car_company","车企"), ("brand","品牌"), ("model","车型")]:
        v = clean_text(row.get(key, ""))
        if v and v not in ("nan", "-", ""):
            parts.append(f"{label}：{v}")
    monitor = "，".join(parts) if parts else "长安"

    src_parts = []
    for key, label in [("platform","平台"), ("pub_type","发布者")]:
        v = clean_text(row.get(key, ""))
        if v:
            src_parts.append(f"{label}：{v}")
    source = "，".join(src_parts)

    prompt = (
        "你是一个专业的舆情监测分析助手。请根据提供的文章信息，"
        "以监测对象为判断主体，判断文章的情感调性。\n\n"
        f"【监测对象】{monitor}\n"
    )
    if source:
        prompt += f"【来源】{source}\n"
    t = clean_text(row.get("title", ""), 200)
    if t:
        prompt += f"【标题】{t}\n"
    c_raw = row.get("content", "")
    c = smart_truncate(c_raw if not pd.isna(c_raw) else "", max_chars=400)
    if c:
        prompt += f"【内容】{c}\n"
    prompt += (
        "\n请严格按以下 JSON 格式输出，不要输出其他内容。\n"
        '{"data": {"emotion": "正面/负面/中性(答案唯一)"}}'
    )
    return prompt.strip()

# ══════════════════════════════════════════════════
# Step 5: 转换为 Messages 格式
# ══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 5: 转换 Messages 格式")
print("=" * 60)

def convert_to_records(df_src):
    records = []
    for _, row in df_src.iterrows():
        label = str(row.get("label", "")).strip()
        if label not in VALID_LABELS:
            continue
        records.append({
            "messages": [
                {"role": "user", "content": build_user_prompt(row)},
                {"role": "assistant",
                 "content": json.dumps({"data": {"emotion": label}},
                                       ensure_ascii=False)},
            ],
            "label": label,
        })
    return records

records_balanced = convert_to_records(df_balanced)
records_all = convert_to_records(df_all)

print(f"  均衡集: {len(records_balanced)} 条")
print(f"  全量集: {len(records_all)} 条")

# ── 分层切分 (保持每类在train/val/test中的比例) ──
def stratified_split(records, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    by_label = {}
    for r in records:
        lbl = r["label"]
        by_label.setdefault(lbl, []).append(r)

    train, val, test = [], [], []
    for lbl, recs in by_label.items():
        random.shuffle(recs)
        n = len(recs)
        n_train = max(int(n * train_ratio), 1)
        n_val = max(int(n * val_ratio), 1)
        train.extend(recs[:n_train])
        val.extend(recs[n_train:n_train + n_val])
        test.extend(recs[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test

train_b, val_b, test_b = stratified_split(records_balanced)
train_a, val_a, test_a = stratified_split(records_all)

# 计算类别权重 (供训练时 loss_weight 使用)
label_counts = {}
for r in records_all:
    label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1

total_samples = len(records_all)
class_weights = {
    lbl: round(total_samples / (len(label_counts) * cnt), 2)
    for lbl, cnt in label_counts.items()
}

print(f"\n  均衡集切分: Train {len(train_b)} / Val {len(val_b)} / Test {len(test_b)}")
print(f"  全量集切分: Train {len(train_a)} / Val {len(val_a)} / Test {len(test_a)}")
print(f"\n  类别权重 (用于训练 loss): {class_weights}")

# ── 图8: 数据集划分对比 ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax_idx, (title, tr, va, te, total) in enumerate([
    ("均衡集", train_b, val_b, test_b, len(records_balanced)),
    ("全量集", train_a, val_a, test_a, len(records_all))
]):
    ax = axes[ax_idx]
    splits = ["Train", "Val", "Test"]
    counts = [len(tr), len(va), len(te)]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    bars = ax.bar(splits, counts, color=colors, width=0.5, edgecolor="white")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total*0.005,
                f"{cnt}\n({cnt/total*100:.1f}%)", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title(f"{title}划分 (总计 {total} 条)", fontsize=14, fontweight="bold")
    ax.set_ylabel("样本数")
    ax.set_ylim(0, total * 1.15)

save_fig("08_train_val_test.png")
saved_figs.append("08_train_val_test.png")

# ── 图9: 均衡集各类别划分 ────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
by_label_balanced = {}
for r in records_balanced:
    by_label_balanced.setdefault(r["label"], []).append(r)

x = np.arange(3)
width = 0.25
label_list = ["正面", "负面", "中性"]

train_counts = []
val_counts = []
test_counts = []
for lbl in label_list:
    recs = by_label_balanced.get(lbl, [])
    n = len(recs)
    n_t = max(int(n * 0.8), 1)
    n_v = max(int(n * 0.1), 1)
    train_counts.append(n_t)
    val_counts.append(n_v)
    test_counts.append(n - n_t - n_v)

ax.bar(x - width, train_counts, width, label="Train", color="#2196F3")
ax.bar(x, val_counts, width, label="Val", color="#4CAF50")
ax.bar(x + width, test_counts, width, label="Test", color="#FF9800")
ax.set_xticks(x)
ax.set_xticklabels(label_list)
ax.set_ylabel("样本数")
ax.set_title("均衡集 -- 按类别分层划分", fontsize=14, fontweight="bold")
ax.legend()
for i, lbl in enumerate(label_list):
    total_c = train_counts[i] + val_counts[i] + test_counts[i]
    ax.text(i, max(train_counts[i], val_counts[i], test_counts[i]) + 5,
            f"共{total_c}", ha="center", fontsize=9)
save_fig("09_stratified_split.png")
saved_figs.append("09_stratified_split.png")

# ══════════════════════════════════════════════════
# Step 6: 保存数据集
# ══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Step 6: 保存数据集")
print("=" * 60)

def save_jsonl(data, path):
    clean = [{k: v for k, v in r.items() if k != "label"} for r in data]
    with open(path, "w", encoding="utf-8") as f:
        for item in clean:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  [DATA] {path} ({len(data)} 条)")

# 均衡集 — 存到 datas/ 子目录
save_jsonl(train_b, os.path.join(DATA_DIR, "train_balanced.jsonl"))
save_jsonl(val_b, os.path.join(DATA_DIR, "val_balanced.jsonl"))
save_jsonl(test_b, os.path.join(DATA_DIR, "test_balanced.jsonl"))

# 全量集 — 存到 datas/ 子目录
save_jsonl(train_a, os.path.join(DATA_DIR, "train_all.jsonl"))
save_jsonl(val_a, os.path.join(DATA_DIR, "val_all.jsonl"))
save_jsonl(test_a, os.path.join(DATA_DIR, "test_all.jsonl"))

# 保存类别权重 (供训练脚本读取)
weight_path = os.path.join(DATA_DIR, "class_weights.json")
with open(weight_path, "w", encoding="utf-8") as f:
    json.dump(class_weights, f, ensure_ascii=False, indent=2)
print(f"  [DATA] {weight_path}")

df_balanced.to_csv(os.path.join(DATA_DIR, "balanced_dataset.csv"),
                   index=False, encoding="utf-8-sig")
df_all.to_csv(os.path.join(DATA_DIR, "all_dataset.csv"),
              index=False, encoding="utf-8-sig")
print(f"  [DATA] balanced_dataset.csv ({len(df_balanced)} 条)")
print(f"  [DATA] all_dataset.csv ({len(df_all)} 条)")

# ══════════════════════════════════════════════════
# Step 7: 生成 HTML 报告
# ══════════════════════════════════════════════════
report_path = os.path.join(REPORT_DIR, "report.html")

weight_rows = ""
for lbl in ["正面", "负面", "中性"]:
    bg_cls = "bg" if lbl == "正面" else "br" if lbl == "负面" else "by"
    weight_rows += f'<tr><td><span class="badge {bg_cls}">{lbl}</span></td>'
    weight_rows += f'<td>{label_counts.get(lbl, 0)}</td>'
    weight_rows += f'<td>{class_weights.get(lbl, 0)}</td></tr>\n'

strategy_rows = ""
for lbl, before_cnt in [("正面", label_before.get("正面", 0)),
                         ("负面", label_before.get("负面", 0)),
                         ("中性", label_before.get("中性", 0))]:
    bal_cnt = label_balanced.get(lbl, 0)
    all_cnt = label_all.get(lbl, 0)
    diff_b = bal_cnt - before_cnt
    diff_a = all_cnt - before_cnt
    strategy_rows += f'<tr><td>{lbl}</td><td>{before_cnt}</td>'
    strategy_rows += f'<td>{bal_cnt} ({diff_b:+d})</td>'
    strategy_rows += f'<td>{all_cnt} ({diff_a:+d})</td></tr>\n'

file_rows = ""
for fname, cnt, desc in [
    ("train_balanced.jsonl", len(train_b), "均衡集训练 (快速验证)"),
    ("val_balanced.jsonl", len(val_b), "均衡集验证"),
    ("test_balanced.jsonl", len(test_b), "均衡集测试"),
    ("train_all.jsonl", len(train_a), "全量集训练 (推荐)"),
    ("val_all.jsonl", len(val_a), "全量集验证"),
    ("test_all.jsonl", len(test_a), "全量集测试"),
    ("class_weights.json", "-", "类别权重 (loss加权)"),
    ("balanced_dataset.csv", len(df_balanced), "均衡集审查"),
    ("all_dataset.csv", len(df_all), "全量集审查"),
]:
    file_rows += f'<tr><td>{fname}</td><td>{cnt}</td><td>{desc}</td></tr>\n'

with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Gemma 数据集分析报告 v2</title>
<style>
body {{ font-family: "Microsoft YaHei", sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
h1 {{ color: #1565C0; border-bottom: 3px solid #1565C0; padding-bottom: 10px; }}
h2 {{ color: #333; margin-top: 30px; border-left: 4px solid #1565C0; padding-left: 12px; }}
h3 {{ color: #555; }}
.card {{ background: white; border-radius: 8px; padding: 20px; margin: 15px 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
.card img {{ max-width: 100%; border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 10px; text-align: center; }}
th {{ background: #1565C0; color: white; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; color: white; font-size: 13px; }}
.bg {{ background: #4CAF50; }} .br {{ background: #F44336; }} .by {{ background: #FFC107; }}
.summary {{ display: flex; gap: 15px; flex-wrap: wrap; }}
.summary .item {{ flex: 1; min-width: 140px; padding: 20px; border-radius: 8px; text-align: center; color: white; }}
.summary .item .num {{ font-size: 32px; font-weight: bold; }}
.summary .item .label {{ font-size: 14px; opacity: 0.9; }}
.s1 {{ background: linear-gradient(135deg, #1565C0, #42A5F5); }}
.s2 {{ background: linear-gradient(135deg, #2E7D32, #66BB6A); }}
.s3 {{ background: linear-gradient(135deg, #E65100, #FF9800); }}
.s4 {{ background: linear-gradient(135deg, #6A1B9A, #AB47BC); }}
.code {{ background: #263238; color: #A5D6A7; padding: 15px; border-radius: 6px; font-family: monospace; font-size: 13px; overflow-x: auto; white-space: pre; }}
.highlight {{ background: #FFF3E0; border-left: 4px solid #FF9800; padding: 12px; margin: 10px 0; border-radius: 0 4px 4px 0; }}
</style>
</head>
<body>
<h1>Gemma QLoRA SFT 数据集 -- 分析报告 v2</h1>

<div class="summary">
  <div class="item s1"><div class="num">{len(df)}</div><div class="label">原始样本</div></div>
  <div class="item s2"><div class="num">{len(df_valid)}</div><div class="label">有效样本</div></div>
  <div class="item s3"><div class="num">{len(df_balanced)}</div><div class="label">均衡集</div></div>
  <div class="item s4"><div class="num">{len(df_all)}</div><div class="label">全量集</div></div>
</div>

<h2>1. 核心问题: 严重类别不平衡</h2>
<div class="card">
  <table>
    <tr><th>调性</th><th>数量</th><th>占比</th><th>问题</th></tr>
    <tr><td><span class="badge bg">正面</span></td><td>{label_before.get("正面",0)}</td><td>{label_before.get("正面",0)/len(df_valid)*100:.1f}%</td><td>-</td></tr>
    <tr><td><span class="badge br">负面</span></td><td>{label_before.get("负面",0)}</td><td>{label_before.get("负面",0)/len(df_valid)*100:.1f}%</td><td>仅1.4%，模型易忽略</td></tr>
    <tr><td><span class="badge by">中性</span></td><td>{label_before.get("中性",0)}</td><td>{label_before.get("中性",0)/len(df_valid)*100:.1f}%</td><td>61.4%，模型倾向预测</td></tr>
  </table>
</div>

<h2>2. 解决方案: 双数据集策略</h2>
<div class="highlight">
  <b>策略A -- 均衡集 (balanced_*)</b>: 负面全保留(324) + 正面/中性各采样至负面x3倍。<br>
  三类均衡(各972/324/972)，总计 <b>{len(df_balanced)}</b> 条。<br>
  用途: 快速实验、调参、Prompt 迭代验证。训练速度快。<br><br>
  <b>策略B -- 全量集 + class_weights (all_* + class_weights.json) -- 推荐</b><br>
  保留全部 23,218 条数据，不丢弃任何样本。通过 class_weights 补偿类别不平衡。<br>
  训练时对负面样本的 loss 放大 23.89 倍，强制模型学习负面特征。<br>
  用途: 最终生产模型。泛化能力最强，推荐用于正式训练。<br><br>
  <b>推荐方案</b>: 先用均衡集快速调参验证，确定超参后切全量集正式训练。
  <table>
    <tr><th>类别</th><th>处理前</th><th>均衡集</th><th>全量集</th></tr>
    {strategy_rows}
  </table>
</div>

<h2>3. 数据可视化</h2>
<div class="card"><h3>3.1 调性分布</h3><img src="01_before_sentiment.png"></div>
<div class="card"><h3>3.2 平台分布 Top 10</h3><img src="02_platform_dist.png"></div>
<div class="card"><h3>3.3 车型分布 Top 15</h3><img src="03_model_dist.png"></div>
<div class="card"><h3>3.4 文本长度分布</h3><img src="04_text_length.png"></div>
<div class="card"><h3>3.5 字段空值率</h3><img src="05_null_rate.png"></div>
<div class="card"><h3>3.6 平台 x 调性交叉</h3><img src="06_platform_sentiment.png"></div>
<div class="card"><h3>3.7 处理前后对比(三栏)</h3><img src="07_before_after_comparison.png"></div>
<div class="card"><h3>3.8 数据集划分</h3><img src="08_train_val_test.png"></div>
<div class="card"><h3>3.9 均衡集分层切分</h3><img src="09_stratified_split.png"></div>

<h2>4. 类别权重 (训练时 loss 加权)</h2>
<div class="card">
  <div class="code">{json.dumps(class_weights, ensure_ascii=False, indent=2)}</div>
  <table>
    <tr><th>类别</th><th>样本数</th><th>权重</th></tr>
    {weight_rows}
  </table>
  <p><b>用法</b>: 训练时设置 loss_weights = class_weights，模型对负面的预测错误会放大惩罚。</p>
</div>

<h2>5. Prompt 模板 (v2 改进)</h2>
<div class="card">
  <div class="code">你是一个专业的舆情监测分析助手。请根据提供的文章信息，以监测对象为判断主体，判断文章的情感调性。

【监测对象】车企：XX，品牌：XX，车型：XX
【来源】平台：XX，发布者：XX
【标题】XXXXX
【内容】XXXXX

请严格按以下 JSON 格式输出，不要输出其他内容。
{{"data": {{"emotion": "正面/负面/中性(答案唯一)"}}}}</div>
  <p><b>改进点</b>:</p>
  <ul>
    <li>增加系统角色设定，提升模型专注度</li>
    <li>JSON 格式改为单行模板+枚举，更简洁明确</li>
    <li>内容按句子智能截断(非硬截断)，避免语义断裂</li>
  </ul>
</div>

<h2>6. 输出文件清单</h2>
<div class="card">
  <table>
    <tr><th>文件</th><th>条数</th><th>用途</th></tr>
    {file_rows}
  </table>
</div>

<p style="text-align:center;color:#999;margin-top:30px;">
  报告生成: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")} | 数据源: 数据应用部长安数据集.xlsx
</p>
</body>
</html>""")

print(f"\n  [REPORT] {report_path}")

print("\n" + "=" * 60)
print("数据集构建 v2 完成!")
print("=" * 60)
