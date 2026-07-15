"""MIPROv2 optimizer for Jeopardy answer generation.

Full pipeline: Zero-shot → BootstrapFewShot → MIPROv2 → Test evaluation
Records prompt snapshot at every phase, auto-generates report.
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
    RESULTS_DIR, TARGET_ACCURACY,
    EVAL_VAL_SAMPLES, EVAL_TEST_SAMPLES, EVAL_HELD_OUT_SAMPLES,
    TRAIN_SUBSET,
)
from data_loader import prepare_datasets
from dspy_module import JeopardyClassifier, answer_metric, compute_metrics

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
        dspy.Example(
            clue=f"Category: {r['category']}\nClue: {r['clue']}",
            answer=r["answer"],
        ).with_inputs("clue")
        for r in records
    ]


def extract_prompt_snapshot(model: dspy.Module, phase: str, optimizer_name: str) -> dict:
    """Extract instructions + demos from a compiled DSPy model via save/load."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    model.save(tmp_path)

    with open(tmp_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pred_data = data.get("predictor.predict", data)
    sig_data = pred_data.get("signature", {})
    instructions = sig_data.get("instructions", "")

    demos = []
    for d in pred_data.get("demos", []):
        demo_dict = {
            "clue": d.get("clue", ""),
            "reasoning": d.get("reasoning", ""),
            "answer": d.get("answer", ""),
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
        pred = model(clue=ex.clue)
        predictions.append(pred)
        score = answer_metric(ex, pred)
        tag = "OK" if score >= 1.0 else ("PART" if score > 0 else "MISS")
        pct = (i + 1) / total
        on_progress("evaluate", f"[{i+1}/{total}] {tag} true={ex.answer[:30]} pred={pred.answer[:30]}", pct)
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
    lines.append("# Jeopardy Answer Generation — Prompt Optimization Report\n")
    lines.append(f"> Generated: {ts} | Method: DSPy MIPROv2 | Model: {API_MODEL}\n")
    lines.append("---\n")

    # === 1. Dataset Overview ===
    lines.append("## 1. Dataset Overview\n")
    lines.append("| Item | Value |")
    lines.append("|------|-------|")
    lines.append(f"| Task | Jeopardy Answer Generation |")
    lines.append(f"| Total examples | {datasets_info['total']} |")
    lines.append(f"| Unique answers | {datasets_info['unique_answers']} |")
    lines.append(f"| Held-out test | {datasets_info['held_out_test']} |")
    lines.append(f"| Task definition | {datasets_info['definition'][:80]}... |")
    lines.append("")

    lines.append("### Data Splits\n")
    lines.append("| Split | Count |")
    lines.append("|-------|-------|")
    for split_name in ["train", "val", "test", "held_out_test"]:
        cnt = datasets_info["splits"].get(split_name, 0)
        lines.append(f"| {split_name} | {cnt} |")
    lines.append("")

    # === 2. Optimization Pipeline ===
    lines.append("## 2. Optimization Pipeline\n")
    lines.append("```\n")
    lines.append("Phase 0: Zero-shot baseline → Phase 1: BootstrapFewShot → Phase 2: MIPROv2 → Phase 3: Test evaluation\n")
    lines.append("  (original prompt)            (few-shot bootstrapping)       (instruction+demo search)   (final evaluation)\n")
    lines.append("```\n")
    lines.append("")

    # === 3. Metrics ===
    lines.append("## 3. Metrics Comparison\n")
    lines.append("### Validation Set\n")
    lines.append("| Phase | accuracy | partial_match | effective_score |")
    lines.append("|-------|----------|---------------|-----------------|")
    for r in all_metrics["results"]:
        if r["phase"] == "held_out_test":
            continue
        lines.append(
            f"| {r['phase']} | {r['accuracy']:.3f} | {r['partial_match_rate']:.3f} | {r['effective_score']:.3f} |"
        )
    lines.append("")

    lines.append("### Held-out Test Set\n")
    for r in all_metrics["results"]:
        if r["phase"] == "held_out_test":
            lines.append("| accuracy | partial_match | effective_score |")
            lines.append("|----------|---------------|-----------------|")
            lines.append(
                f"| {r['accuracy']:.3f} | {r['partial_match_rate']:.3f} | {r['effective_score']:.3f} |"
            )
    lines.append("")

    # Improvement
    zero = next(r for r in all_metrics["results"] if r["phase"] == "zero_shot")
    best = next(r for r in all_metrics["results"] if r["phase"] == "miprov2_optimized")
    lines.append("### Zero-shot → MIPROv2 Improvement\n")
    lines.append("| Metric | Zero-shot | MIPROv2 | Delta |")
    lines.append("|--------|-----------|---------|-------|")
    for key in ["accuracy", "partial_match_rate", "effective_score"]:
        v0 = zero.get(key, 0)
        v1 = best.get(key, 0)
        delta = v1 - v0
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {key} | {v0:.3f} | {v1:.3f} | {sign}{delta:.3f} |")
    lines.append("")

    # === 4. Prompt Evolution ===
    lines.append("## 4. Prompt Evolution\n")
    for i, snap in enumerate(prompt_history):
        phase = snap["phase"]
        opt = snap["optimizer"]
        lines.append(f"### Phase {i}: {phase} [{opt}]\n")
        lines.append("**System Instructions:**\n")

        if snap["instructions"]:
            lines.append("```")
            lines.append(snap["instructions"])
            lines.append("```")
        else:
            lines.append("*(Using Signature docstring, no separate instructions)*\n")
            lines.append("```")
            lines.append(snap.get("original_docstring", "(not recorded)"))
            lines.append("```")
        lines.append("")

        if snap["demos"]:
            lines.append(f"**Few-shot examples ({len(snap['demos'])}):**\n")
            for j, demo in enumerate(snap["demos"]):
                clue = demo.get("clue", "")[:120]
                answer = demo.get("answer", "")
                lines.append(f"- **Example {j+1}** [{answer}]: {clue}...")
            lines.append("")
        else:
            lines.append("**Few-shot examples:** None\n")
            lines.append("")

    # === 5. Final Optimized Prompt ===
    lines.append("## 5. Final Optimized Prompt (Copyable)\n")
    final = prompt_history[-1]
    lines.append("### System Instructions\n")
    lines.append("```")
    lines.append(final["instructions"])
    lines.append("```\n")

    lines.append("### Few-shot Examples\n")
    for j, demo in enumerate(final["demos"]):
        answer = demo.get("answer", "?")
        lines.append(f"**Example {j+1} — {answer}**\n")
        lines.append(f"> **Input**: {demo.get('clue', '')}\n")
        lines.append(f"> **Reasoning**: {demo.get('reasoning', '')}\n")
        lines.append(f"> **Answer**: {answer}\n")
    lines.append("")

    # === 6. Before/After Comparison ===
    lines.append("## 6. Before/After Prompt Comparison\n")
    lines.append("| Dimension | Before | After |")
    lines.append("|-----------|--------|-------|")
    if len(prompt_history) >= 2:
        before = prompt_history[0]
        after = prompt_history[-1]
        b_len = len(before.get("instructions", ""))
        a_len = len(after.get("instructions", ""))
        lines.append(f"| Instruction length | {b_len} chars | {a_len} chars |")
        lines.append(f"| Few-shot count | {before.get('num_demos', 0)} | {after.get('num_demos', 0)} |")
    lines.append("")

    # === 7. Conclusion ===
    lines.append("## 7. Conclusion\n")
    best_acc = best.get("accuracy", 0)
    held_out = next((r for r in all_metrics["results"] if r["phase"] == "held_out_test"), {})
    held_acc = held_out.get("accuracy", 0)
    lines.append(f"- **Val accuracy**: {best_acc:.3f} {'✅' if best_acc >= TARGET_ACCURACY else '❌'} (target: {TARGET_ACCURACY})\n")
    lines.append(f"- **Held-out test accuracy**: {held_acc:.3f}\n")
    lines.append(f"- **Val effective score**: {best.get('effective_score', 0):.3f}\n")
    lines.append(f"- **Held-out effective score**: {held_out.get('effective_score', 0):.3f}\n")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def save_final_prompt(results_path: Path, prompt_history: list[dict]) -> Path:
    """Save the final optimized prompt as a standalone text file."""
    final = prompt_history[-1]
    path = results_path / "optimized_prompt.txt"

    lines = ["=" * 60, "Jeopardy Answer Generation — Optimized Prompt", "=" * 60, ""]
    lines.append("[System Instructions]")
    lines.append(final["instructions"])
    lines.append("")

    if final["demos"]:
        lines.append("[Few-shot Examples]")
        for j, demo in enumerate(final["demos"]):
            answer = demo.get("answer", "?")
            lines.append(f"\n--- Example {j+1} ({answer}) ---")
            lines.append(f"Input: {demo.get('clue', '')}")
            lines.append(f"Reasoning: {demo.get('reasoning', '')}")
            lines.append(f"Answer: {answer}")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_full_pipeline(on_progress: ProgressCallback = _noop):
    """End-to-end pipeline with prompt snapshot tracking at every phase."""
    on_progress("init", "Setting up LLM connection...", 0.0)
    lm = _get_lm()

    on_progress("init", "Loading and splitting dataset...", 0.05)
    datasets = prepare_datasets()
    definition = datasets.pop("_definition", "")

    # Record dataset info for report
    from data_loader import load_dataset
    raw_examples, raw_test, raw_def = load_dataset()
    unique_answers = len(set(r["answer"] for r in raw_examples))
    datasets_info = {
        "total": len(raw_examples),
        "unique_answers": unique_answers,
        "held_out_test": len(raw_test),
        "definition": raw_def,
        "splits": {},
    }
    for split_name in ["train", "val", "test", "held_out_test"]:
        datasets_info["splits"][split_name] = len(datasets.get(split_name, []))

    train_ds = examples_to_dspy(datasets["train"][:TRAIN_SUBSET])
    val_ds = examples_to_dspy(datasets["val"][:EVAL_VAL_SAMPLES])
    test_ds = examples_to_dspy(datasets["test"][:EVAL_TEST_SAMPLES])
    held_out_ds = examples_to_dspy(datasets["held_out_test"][:EVAL_HELD_OUT_SAMPLES])
    on_progress("init", f"Data ready: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, held_out={len(held_out_ds)}", 0.1)

    prompt_history: list[dict] = []
    results_dir = Path(__file__).parent / RESULTS_DIR
    results_dir.mkdir(exist_ok=True)

    with dspy.context(lm=lm):
        # Phase 0: Zero-shot baseline
        on_progress("phase0", "Phase 0: Zero-shot baseline...", 0.15)
        zero_shot = JeopardyClassifier(use_cot=True)

        snap0 = extract_prompt_snapshot(zero_shot, "zero_shot", "None")
        snap0["original_docstring"] = JeopardyAnswerSignature_docstring()
        prompt_history.append(snap0)

        zero_metrics = evaluate(zero_shot, val_ds, on_progress)
        zero_metrics["phase"] = "zero_shot"
        zero_metrics["optimizer"] = "None"
        on_progress("phase0", "Phase 0 complete!", 0.25)

        # Phase 1: BootstrapFewShot
        on_progress("phase1", "Phase 1: BootstrapFewShot...", 0.30)
        bf_optimizer = BootstrapFewShot(
            metric=answer_metric,
            max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
            max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
        )
        classifier = JeopardyClassifier(use_cot=True)
        bf_model = bf_optimizer.compile(classifier, trainset=train_ds)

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
            metric=answer_metric,
            max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
            max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
            auto="light",
        )
        classifier2 = JeopardyClassifier(use_cot=True)
        best_model = mipro_optimizer.compile(
            classifier2,
            trainset=train_ds,
            valset=val_ds,
            requires_permission_to_run=False,
        )

        snap2 = extract_prompt_snapshot(best_model, "miprov2_optimized", "MIPROv2")
        snap2["original_docstring"] = snap0.get("original_docstring", "")
        prompt_history.append(snap2)

        mipro_metrics = evaluate(best_model, val_ds, on_progress)
        mipro_metrics["phase"] = "miprov2_optimized"
        mipro_metrics["optimizer"] = "MIPROv2"
        on_progress("phase2", "Phase 2 complete!", 0.80)

        # Phase 3: Test evaluation
        on_progress("phase3", "Phase 3: Held-out test evaluation...", 0.85)
        test_metrics = evaluate(best_model, held_out_ds, on_progress)
        test_metrics["phase"] = "held_out_test"
        on_progress("phase3", "Test evaluation complete!", 0.95)

        # Save all metrics
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_metrics = {
            "timestamp": timestamp,
            "api_model": API_MODEL,
            "dataset": "openseek-7_jeopardy_answer_generation",
            "samples": {
                "train": len(train_ds),
                "val": len(val_ds),
                "test": len(test_ds),
                "held_out_test": len(held_out_ds),
            },
            "results": [zero_metrics, bf_metrics, mipro_metrics, test_metrics],
            "target_accuracy": TARGET_ACCURACY,
            "target_met": test_metrics.get("accuracy", 0) >= TARGET_ACCURACY,
        }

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
        prompt_txt_path = save_final_prompt(results_path=results_dir, prompt_history=prompt_history)

        # Print summary
        print(f"\n{'='*60}")
        print(f"All results saved:")
        print(f"  Metrics: {out_path}")
        print(f"  Model: {model_path}")
        print(f"  Prompt history: {history_path}")
        print(f"  Report: {report_path}")
        print(f"  Final prompt: {prompt_txt_path}")
        print(f"{'='*60}")
        print(f"\nFinal optimized prompt:")
        print(f"{'-'*60}")
        print(prompt_history[-1]["instructions"])
        print(f"{'-'*60}")
        print(f"Few-shot examples: {len(prompt_history[-1]['demos'])}")
        for j, demo in enumerate(prompt_history[-1]["demos"]):
            print(f"  Example {j+1}: [{demo.get('answer','?')}] {demo.get('clue','')[:80]}...")

    on_progress("done", "All done! Results saved.", 1.0)
    return all_metrics


def JeopardyAnswerSignature_docstring() -> str:
    """Return the original Signature docstring for report comparison."""
    return """You are a Jeopardy! trivia expert. Given a category and a clue,
provide the best answer that fits the category and is described by the clue.

Think step by step:
1. Identify the key information and constraints in the clue
2. Consider what category the answer belongs to
3. Recall the specific person, place, thing, or concept that matches
4. Give your answer in all lowercase letters"""


if __name__ == "__main__":
    import os
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    def _print_progress(phase: str, msg: str, pct: float) -> None:
        import time
        ts = time.strftime("%H:%M:%S")
        safe_msg = msg.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        print(f"[{ts}] [{phase}] {pct:.0%} - {safe_msg}", flush=True)

    run_full_pipeline(on_progress=_print_progress)
