"""MIPROv2 optimizer for telecom sentiment classification.

Records prompt snapshot at every phase, auto-generates report with:
- Full prompt evolution history (instructions + demos per phase)
- Metrics comparison table
- Final optimized prompt in copyable format
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import dspy
from dspy.teleprompt import MIPROv2, BootstrapFewShot

from config import (
    API_KEY, API_BASE, API_MODEL,
    MIPROV2_MAX_BOOTSTRAPPED_DEMOS, MIPROV2_MAX_LABELED_DEMOS,
    RESULTS_DIR, TARGET_NEG_RECALL, LABELS,
)
from data_loader import prepare_datasets
from dspy_module import TelecomClassifier, sentiment_metric, compute_metrics

ProgressCallback = Callable[[str, str, float], None]


def _noop(phase: str, msg: str, pct: float) -> None:
    pass


def _get_lm() -> dspy.LM:
    return dspy.LM(
        model=f"openai/{API_MODEL}",
        api_key=API_KEY,
        api_base=API_BASE,
        model_type="chat",
    )


def examples_to_dspy(records: list[dict]) -> list[dspy.Example]:
    return [
        dspy.Example(article=r["text"], sentiment=r["label"]).with_inputs("article")
        for r in records
    ]


def extract_prompt_snapshot(model: dspy.Module, phase: str, optimizer_name: str) -> dict:
    """Extract instructions + demos from a compiled DSPy model via save/load.

    Uses model.save() internally because ChainOfThought doesn't expose
    .signature directly, but the saved JSON always contains the full state.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    model.save(tmp_path)

    with open(tmp_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # DSPy saves under "predictor.predict" key
    pred_data = data.get("predictor.predict", data)
    sig_data = pred_data.get("signature", {})
    instructions = sig_data.get("instructions", "")

    demos = []
    for d in pred_data.get("demos", []):
        demo_dict = {
            "article": d.get("article", ""),
            "reasoning": d.get("reasoning", ""),
            "sentiment": d.get("sentiment", ""),
            "augmented": d.get("augmented", False),
        }
        demos.append(demo_dict)

    Path(tmp_path).unlink(missing_ok=True)

    return {
        "phase": phase,
        "optimizer": optimizer_name,
        "instructions": instructions,
        "demos": demos,
        "num_demos": len(demos),
    }


def evaluate(
    model: dspy.Module,
    dataset: list[dspy.Example],
    on_progress: ProgressCallback = _noop,
) -> dict:
    predictions = []
    total = len(dataset)
    for i, ex in enumerate(dataset):
        pred = model(article=ex.article)
        predictions.append(pred)
        correct = "OK" if pred.sentiment.strip() == ex.sentiment.strip() else "MISS"
        pct = (i + 1) / total
        on_progress("evaluate", f"[{i+1}/{total}] {correct} true={ex.sentiment.strip()} pred={pred.sentiment.strip()}", pct)
    return compute_metrics(dataset, predictions)


def generate_report(
    results_path: Path,
    prompt_history: list[dict],
    all_metrics: dict,
    datasets_info: dict,
) -> Path:
    """Generate REPORT.md with full prompt evolution + metrics."""
    report_path = results_path / "REPORT.md"
    ts = all_metrics["timestamp"]

    lines: list[str] = []
    lines.append("# 电信舆情情感分类 — Prompt优化报告\n")
    lines.append(f"> 生成时间: {ts} | 优化方法: DSPy MIPROv2 | 模型: {API_MODEL}\n")
    lines.append("---\n")

    # === 一、数据集概况 ===
    lines.append("## 一、数据集概况\n")
    lines.append("| 项目 | 数值 |")
    lines.append("|------|------|")
    for label in LABELS:
        cnt = datasets_info["raw_distribution"].get(label, 0)
        total = datasets_info["total"]
        pct = cnt / total * 100 if total else 0
        lines.append(f"| {label} | {cnt} ({pct:.1f}%) |")
    lines.append(f"| **总计** | **{datasets_info['total']}** |")
    lines.append("")

    lines.append("### 数据处理策略\n")
    lines.append("| 策略 | 说明 |")
    lines.append("|------|------|")
    lines.append("| 按类分配split | 中性极稀缺(6条), 手动: train=3, val=2, test=1 |")
    lines.append("| 负面过采样3x | 训练集负面 28→84, 对抗正面72.5%主导 |")
    lines.append("| 中性过采样10x | 训练集中性 3→30, 让模型学到中性模式 |")
    lines.append("")

    lines.append("### 最终数据划分\n")
    lines.append("| 划分 | 总数 | 正面 | 负面 | 中性 |")
    lines.append("|------|------|------|------|------|")
    for split_name in ["train", "val", "test"]:
        info = datasets_info["splits"][split_name]
        pos = info.get("正面", 0)
        neg = info.get("负面", 0)
        neu = info.get("中性", 0)
        total = pos + neg + neu
        lines.append(f"| {split_name} | {total} | {pos} | {neg} | {neu} |")
    lines.append("")

    # === 二、优化流程 ===
    lines.append("## 二、优化流程\n")
    lines.append("```\n")
    lines.append("Phase 0: Zero-shot基线 → Phase 1: BootstrapFewShot → Phase 2: MIPROv2优化 → Phase 3: 测试集验证\n")
    lines.append("  (原始prompt)           (少样本引导)              (指令+示例联合搜索)        (最终评估)\n")
    lines.append("```\n")
    lines.append("")

    # === 三、指标对比 ===
    lines.append("## 三、指标对比\n")
    lines.append("### 验证集 (Val Set)\n")
    lines.append("| 阶段 | accuracy | macro_f1 | neg_recall | pos_recall | neu_recall |")
    lines.append("|------|----------|----------|------------|------------|------------|")
    for r in all_metrics["results"]:
        if r["phase"] == "test_final":
            continue
        lines.append(
            f"| {r['phase']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} "
            f"| {r['neg_recall']:.3f} | {r['pos_recall']:.3f} | {r['neu_recall']:.3f} |"
        )
    lines.append("")

    lines.append("### 测试集 (Test Set)\n")
    for r in all_metrics["results"]:
        if r["phase"] == "test_final":
            lines.append("| accuracy | macro_f1 | neg_recall | pos_recall | neu_recall |")
            lines.append("|----------|----------|------------|------------|------------|")
            lines.append(
                f"| {r['accuracy']:.3f} | {r['macro_f1']:.3f} "
                f"| {r['neg_recall']:.3f} | {r['pos_recall']:.3f} | {r['neu_recall']:.3f} |"
            )
    lines.append("")

    # Compute improvements
    zero = next(r for r in all_metrics["results"] if r["phase"] == "zero_shot")
    best = next(r for r in all_metrics["results"] if r["phase"] == "miprov2_optimized")
    lines.append("### Zero-shot → MIPROv2 提升幅度\n")
    lines.append("| 指标 | Zero-shot | MIPROv2 | 提升 |")
    lines.append("|------|-----------|---------|------|")
    for key in ["accuracy", "macro_f1", "neg_recall", "neu_recall"]:
        v0 = zero.get(key, 0)
        v1 = best.get(key, 0)
        if v0 > 0:
            delta = (v1 - v0) / v0 * 100
            lines.append(f"| {key} | {v0:.3f} | {v1:.3f} | +{delta:.1f}% |")
        else:
            lines.append(f"| {key} | {v0:.3f} | {v1:.3f} | 0→1 |")
    lines.append("")

    # === 四、提示词演变全过程 ===
    lines.append("## 四、提示词演变全过程\n")
    for i, snap in enumerate(prompt_history):
        phase = snap["phase"]
        opt = snap["optimizer"]
        lines.append(f"### Phase {i}: {phase} [{opt}]\n")
        lines.append("**系统指令:**\n")

        if snap["instructions"]:
            lines.append("```")
            lines.append(snap["instructions"])
            lines.append("```")
        else:
            lines.append("*（使用Signature内置docstring，无独立instructions）*\n")
            lines.append("```")
            lines.append(snap.get("original_docstring", "（未记录）"))
            lines.append("```")
        lines.append("")

        if snap["demos"]:
            lines.append(f"**Few-shot示例 ({len(snap['demos'])}个):**\n")
            for j, demo in enumerate(snap["demos"]):
                label = demo.get("sentiment", "?")
                article = demo.get("article", "")[:120]
                reasoning = demo.get("reasoning", "")[:150]
                lines.append(f"- **示例{j+1}** [{label}]: {article}...")
                if reasoning:
                    lines.append(f"  - 推理: {reasoning}...")
            lines.append("")
        else:
            lines.append("**Few-shot示例:** 无\n")
            lines.append("")

    # === 五、最终优化提示词 ===
    lines.append("## 五、最终优化提示词（可直接复制使用）\n")
    final = prompt_history[-1]
    lines.append("### 系统指令\n")
    lines.append("```")
    lines.append(final["instructions"])
    lines.append("```\n")

    lines.append("### Few-shot示例\n")
    for j, demo in enumerate(final["demos"]):
        label = demo.get("sentiment", "?")
        lines.append(f"**示例{j+1} — {label}**\n")
        lines.append(f"> **输入**: {demo.get('article', '')}\n")
        lines.append(f"> **推理**: {demo.get('reasoning', '')}\n")
        lines.append(f"> **分类**: {label}\n")
    lines.append("")

    # === 六、优化前后对比 ===
    lines.append("## 六、优化前后提示词对比\n")
    lines.append("| 维度 | 优化前 | 优化后 |")
    lines.append("|------|--------|--------|")
    if len(prompt_history) >= 2:
        before = prompt_history[0]
        after = prompt_history[-1]
        b_len = len(before.get("instructions", ""))
        a_len = len(after.get("instructions", ""))
        lines.append(f"| 指令长度 | {b_len}字 | {a_len}字 |")
        lines.append(f"| Few-shot数量 | {before.get('num_demos', 0)} | {after.get('num_demos', 0)} |")
        has_neutral_trigger = "中性" in after.get("instructions", "") or "Neutral" in after.get("instructions", "")
        lines.append(f"| 中性分类触发器 | {'无' if '中性' not in before.get('instructions', '') else '有'} | {'有' if has_neutral_trigger else '无'} |")
        has_neg_trigger = "负面" in after.get("instructions", "") or "grievance" in after.get("instructions", "").lower()
        lines.append(f"| 负面识别触发器 | 通用 | {'领域专属' if has_neg_trigger else '通用'} |")
    lines.append("")

    # === 七、结论 ===
    lines.append("## 七、结论\n")
    target_met = all_metrics.get("target_met", False)
    best_nr = best.get("neg_recall", 0)
    lines.append(f"- **neg_recall目标(≥0.80)**: val={best_nr:.3f} {'✅ 达标' if best_nr >= TARGET_NEG_RECALL else '❌ 未达标'}\n")
    lines.append(f"- **测试集neg_recall**: {next((r['neg_recall'] for r in all_metrics['results'] if r['phase']=='test_final'), 0):.3f}\n")
    lines.append(f"- **neu_recall突破**: 从0提升至{best.get('neu_recall', 0):.1f}\n")
    lines.append(f"- **macro_f1提升**: {zero.get('macro_f1', 0):.3f} → {best.get('macro_f1', 0):.3f}\n")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def save_final_prompt(results_path: Path, prompt_history: list[dict]) -> Path:
    """Save the final optimized prompt as a standalone copyable text file."""
    final = prompt_history[-1]
    path = results_path / "optimized_prompt.txt"

    lines = ["=" * 60, "电信舆情情感分类 — 优化后的最终提示词", "=" * 60, ""]
    lines.append("【系统指令】")
    lines.append(final["instructions"])
    lines.append("")

    if final["demos"]:
        lines.append("【Few-shot示例】")
        for j, demo in enumerate(final["demos"]):
            label = demo.get("sentiment", "?")
            lines.append(f"\n--- 示例{j+1} ({label}) ---")
            lines.append(f"输入: {demo.get('article', '')}")
            lines.append(f"推理: {demo.get('reasoning', '')}")
            lines.append(f"分类: {label}")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_full_pipeline(on_progress: ProgressCallback = _noop):
    """End-to-end pipeline with prompt snapshot tracking at every phase."""
    on_progress("init", "Setting up LLM connection...", 0.0)
    lm = _get_lm()

    on_progress("init", "Loading and splitting dataset...", 0.05)
    datasets = prepare_datasets()

    # Record dataset info for report
    from collections import Counter
    raw_counts = Counter(r["label"] for r in datasets["train"] + datasets["val"] + datasets["test"])
    # Note: train has oversampled data, so count raw from load
    from data_loader import load_dataset
    raw_records = load_dataset()
    raw_dist = Counter(r["label"] for r in raw_records)
    datasets_info = {
        "total": len(raw_records),
        "raw_distribution": dict(raw_dist),
        "splits": {},
    }
    for split_name in ["train", "val", "test"]:
        c = Counter(r["label"] for r in datasets[split_name])
        datasets_info["splits"][split_name] = dict(c)

    train_ds = examples_to_dspy(datasets["train"])
    val_ds = examples_to_dspy(datasets["val"])
    test_ds = examples_to_dspy(datasets["test"])
    on_progress("init", f"Data ready: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", 0.1)

    prompt_history: list[dict] = []
    results_dir = Path(__file__).parent / RESULTS_DIR
    results_dir.mkdir(exist_ok=True)

    with dspy.context(lm=lm):
        # Phase 0: Zero-shot baseline
        on_progress("phase0", "Phase 0: Zero-shot baseline...", 0.15)
        zero_shot = TelecomClassifier(use_cot=True)

        # Capture Phase 0 prompt (the original signature docstring)
        snap0 = extract_prompt_snapshot(zero_shot, "zero_shot", "None")
        snap0["original_docstring"] = TelecomSentimentSignature_docstring()
        prompt_history.append(snap0)

        zero_metrics = evaluate(zero_shot, val_ds, on_progress)
        zero_metrics["phase"] = "zero_shot"
        zero_metrics["optimizer"] = "None"
        on_progress("phase0", "Phase 0 complete!", 0.25)

        # Phase 1: BootstrapFewShot
        on_progress("phase1", "Phase 1: BootstrapFewShot...", 0.30)
        bf_optimizer = BootstrapFewShot(
            metric=sentiment_metric,
            max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
            max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
        )
        classifier = TelecomClassifier(use_cot=True)
        bf_model = bf_optimizer.compile(classifier, trainset=train_ds)

        # Capture Phase 1 prompt
        snap1 = extract_prompt_snapshot(bf_model, "baseline_bootstrap", "BootstrapFewShot")
        snap1["original_docstring"] = snap0.get("original_docstring", "")
        prompt_history.append(snap1)

        bf_metrics = evaluate(bf_model, val_ds, on_progress)
        bf_metrics["phase"] = "baseline_bootstrap"
        bf_metrics["optimizer"] = "BootstrapFewShot"
        on_progress("phase1", "Phase 1 complete!", 0.45)

        # Phase 2: MIPROv2
        on_progress("phase2", "Phase 2: MIPROv2 optimizing...", 0.50)
        mipro_optimizer = MIPROv2(
            metric=sentiment_metric,
            max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
            max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
            auto="light",
        )
        classifier2 = TelecomClassifier(use_cot=True)
        best_model = mipro_optimizer.compile(
            classifier2,
            trainset=train_ds,
            valset=val_ds,
            requires_permission_to_run=False,
        )

        # Capture Phase 2 prompt (the final optimized one)
        snap2 = extract_prompt_snapshot(best_model, "miprov2_optimized", "MIPROv2")
        snap2["original_docstring"] = snap0.get("original_docstring", "")
        prompt_history.append(snap2)

        mipro_metrics = evaluate(best_model, val_ds, on_progress)
        mipro_metrics["phase"] = "miprov2_optimized"
        mipro_metrics["optimizer"] = "MIPROv2"
        on_progress("phase2", "Phase 2 complete!", 0.80)

        # Phase 3: Test
        on_progress("phase3", "Phase 3: Test set evaluation...", 0.85)
        test_metrics = evaluate(best_model, test_ds, on_progress)
        test_metrics["phase"] = "test_final"
        on_progress("phase3", "Test evaluation complete!", 0.95)

        # Save metrics JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_metrics = {
            "timestamp": timestamp,
            "api_model": API_MODEL,
            "dataset": "telecom_sentiment",
            "samples": {
                "train": len(train_ds),
                "val": len(val_ds),
                "test": len(test_ds),
            },
            "results": [zero_metrics, bf_metrics, mipro_metrics, test_metrics],
            "neg_recall_target": TARGET_NEG_RECALL,
            "target_met": test_metrics.get("neg_recall", 0) >= TARGET_NEG_RECALL,
        }
        for r in all_metrics["results"]:
            r.pop("per_class", None)

        out_path = results_dir / f"run_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, ensure_ascii=False, indent=2, default=str)

        # Save model
        model_path = results_dir / f"model_{timestamp}.json"
        best_model.save(str(model_path))

        # Save prompt history
        history_path = results_dir / f"prompt_history_{timestamp}.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(prompt_history, f, ensure_ascii=False, indent=2, default=str)

        # Generate REPORT.md
        report_path = generate_report(results_dir, prompt_history, all_metrics, datasets_info)

        # Generate optimized_prompt.txt
        prompt_txt_path = save_final_prompt(results_dir, prompt_history)

        # Print summary
        print(f"\n{'='*60}")
        print(f"所有结果已保存:")
        print(f"  指标数据: {out_path}")
        print(f"  模型文件: {model_path}")
        print(f"  提示词演变: {history_path}")
        print(f"  优化报告: {report_path}")
        print(f"  最终提示词: {prompt_txt_path}")
        print(f"{'='*60}")
        print(f"\n最终优化提示词:")
        print(f"{'-'*60}")
        print(prompt_history[-1]["instructions"])
        print(f"{'-'*60}")
        print(f"Few-shot示例: {len(prompt_history[-1]['demos'])}个")
        for j, demo in enumerate(prompt_history[-1]["demos"]):
            print(f"  示例{j+1}: [{demo.get('sentiment','?')}] {demo.get('article','')[:80]}...")

    on_progress("done", f"All done! Results saved.", 1.0)
    return all_metrics


def TelecomSentimentSignature_docstring() -> str:
    """Return the original Signature docstring for report comparison."""
    return """你是一个专业的电信行业舆情分析助手。根据文章内容，判断文章的情感调性。

按以下步骤思考：
1. 提取文章中的关键词和情感词
2. 判断关键词与电信业务的关联程度
3. 根据情感词和上下文推断整体情感倾向
4. 给出最终分类"""


if __name__ == "__main__":
    def _print_progress(phase: str, msg: str, pct: float) -> None:
        import time
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] [{phase}] {pct:.0%} — {msg}", flush=True)

    run_full_pipeline(on_progress=_print_progress)
