"""Second-round optimization: improved instruction + BootstrapFewShot with more demos.

Key changes from v1:
1. Rewritten instruction based on MISS pattern analysis
2. Improved normalize_answer (apostrophe unification)
3. BootstrapFewShot with max_demos=6 (more coverage)
4. Direct comparison: old instruction vs new instruction
5. No MIPROv2 (proved ineffective for this task)
"""

import json
import random
from datetime import datetime
from pathlib import Path

import dspy
from dspy.teleprompt import BootstrapFewShot

from config import (
    API_KEY, API_BASE, API_MODEL, RANDOM_SEED,
    MIPROV2_MAX_BOOTSTRAPPED_DEMOS, MIPROV2_MAX_LABELED_DEMOS,
    RESULTS_DIR, TARGET_ACCURACY,
    EVAL_VAL_SAMPLES, EVAL_TEST_SAMPLES, TRAIN_SUBSET,
)
from data_loader import prepare_datasets
from dspy_module import (
    JeopardyClassifier, answer_metric, compute_metrics,
    normalize_answer,
)


def examples_to_dspy(records: list[dict]) -> list[dspy.Example]:
    return [
        dspy.Example(
            clue=f"Category: {r['category']}\nClue: {r['clue']}",
            answer=r["answer"],
        ).with_inputs("clue")
        for r in records
    ]


def _get_lm() -> dspy.LM:
    return dspy.LM(
        model=f"openai/{API_MODEL}",
        api_key=API_KEY,
        api_base=API_BASE,
        model_type="chat",
    )


def evaluate(model, dataset, label=""):
    predictions = []
    total = len(dataset)
    exact = 0
    partial = 0
    for i, ex in enumerate(dataset):
        pred = model(clue=ex.clue)
        predictions.append(pred)
        score = answer_metric(ex, pred)
        if score >= 1.0:
            exact += 1
        elif score > 0:
            partial += 1
        if (i + 1) % 50 == 0:
            print(f"  [{label}] {i+1}/{total}: acc={exact/(i+1):.3f} partial={partial/(i+1):.3f}")
    return compute_metrics(dataset, predictions)


def extract_demos(model) -> list[dict]:
    """Extract demos from compiled model."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    model.save(tmp_path)
    with open(tmp_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pred_data = data.get("predictor.predict", data)
    demos = []
    for d in pred_data.get("demos", []):
        demos.append({
            "clue": d.get("clue", ""),
            "reasoning": d.get("reasoning", ""),
            "answer": d.get("answer", ""),
        })
    Path(tmp_path).unlink(missing_ok=True)
    return demos


def run_v2():
    lm = _get_lm()
    datasets = prepare_datasets()
    datasets.pop("_definition", None)

    # Use larger training set for better bootstrap
    train_subset = datasets["train"][:800]
    val_subset = datasets["val"][:EVAL_VAL_SAMPLES]

    train_ds = examples_to_dspy(train_subset)
    val_ds = examples_to_dspy(val_subset)
    print(f"train={len(train_ds)}, val={len(val_ds)}")

    results_dir = Path(__file__).parent / RESULTS_DIR
    results_dir.mkdir(exist_ok=True)

    with dspy.context(lm=lm):
        # Phase A: New instruction, zero-shot
        print("\n=== Phase A: Improved instruction, zero-shot ===")
        new_zero = JeopardyClassifier(use_cot=True)
        metrics_a = evaluate(new_zero, val_ds, "PhaseA")
        metrics_a["phase"] = "v2_zero_shot"
        print(f"  Result: acc={metrics_a['accuracy']:.3f}, partial={metrics_a['partial_match_rate']:.3f}, eff={metrics_a['effective_score']:.3f}")

        # Phase B: BootstrapFewShot with more demos
        print("\n=== Phase B: BootstrapFewShot (max_demos=6) ===")
        bf = BootstrapFewShot(
            metric=answer_metric,
            max_bootstrapped_demos=6,
            max_labeled_demos=6,
        )
        classifier = JeopardyClassifier(use_cot=True)
        bf_model = bf.compile(classifier, trainset=train_ds)
        demos = extract_demos(bf_model)
        print(f"  Bootstrapped {len(demos)} demos")

        metrics_b = evaluate(bf_model, val_ds, "PhaseB")
        metrics_b["phase"] = "v2_bootstrap_6demos"
        print(f"  Result: acc={metrics_b['accuracy']:.3f}, partial={metrics_b['partial_match_rate']:.3f}, eff={metrics_b['effective_score']:.3f}")

        # Phase C: BootstrapFewShot with even more demos (8)
        print("\n=== Phase C: BootstrapFewShot (max_demos=8) ===")
        bf2 = BootstrapFewShot(
            metric=answer_metric,
            max_bootstrapped_demos=8,
            max_labeled_demos=8,
        )
        classifier2 = JeopardyClassifier(use_cot=True)
        bf2_model = bf2.compile(classifier2, trainset=train_ds)
        demos2 = extract_demos(bf2_model)
        print(f"  Bootstrapped {len(demos2)} demos")

        metrics_c = evaluate(bf2_model, val_ds, "PhaseC")
        metrics_c["phase"] = "v2_bootstrap_8demos"
        print(f"  Result: acc={metrics_c['accuracy']:.3f}, partial={metrics_c['partial_match_rate']:.3f}, eff={metrics_c['effective_score']:.3f}")

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_results = {
            "timestamp": timestamp,
            "version": "v2_improved_instruction",
            "v1_baseline": {"accuracy": 0.645, "partial_match_rate": 0.195, "effective_score": 0.743},
            "v2_results": [metrics_a, metrics_b, metrics_c],
            "demos_6": demos,
            "demos_8": demos2,
        }

        out_path = results_dir / f"run_v2_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

        # Generate comparison report
        report_lines = [
            "# Jeopardy Answer Generation — V2 Optimization Report\n",
            f"> Generated: {timestamp} | Method: Improved Instruction + BootstrapFewShot\n",
            "---\n",
            "## Instruction Changes\n",
            "V1 instruction was generic: \"Think step by step, identify keywords, recall answer\".\n",
            "V2 instruction adds:\n",
            "- Explicit Jeopardy convention rules (concise forms, articles, apostrophes, abbreviations)\n",
            "- \"Match the most commonly accepted short form\" directive\n",
            "- Preserve apostrophes in standard spelling\n",
            "- Use abbreviations when that is the standard form\n",
            "",
            "## Results Comparison\n",
            "| Phase | accuracy | partial_match | effective_score |",
            "|-------|----------|---------------|-----------------|",
            f"| v1_zero_shot | 0.645 | 0.195 | 0.743 |",
            f"| v2_zero_shot | {metrics_a['accuracy']:.3f} | {metrics_a['partial_match_rate']:.3f} | {metrics_a['effective_score']:.3f} |",
            f"| v2_bootstrap_6demos | {metrics_b['accuracy']:.3f} | {metrics_b['partial_match_rate']:.3f} | {metrics_b['effective_score']:.3f} |",
            f"| v2_bootstrap_8demos | {metrics_c['accuracy']:.3f} | {metrics_c['partial_match_rate']:.3f} | {metrics_c['effective_score']:.3f} |",
            "",
        ]

        # Determine best
        best = max([metrics_a, metrics_b, metrics_c], key=lambda m: m["effective_score"])
        delta = best["effective_score"] - 0.743
        report_lines.append(f"## Conclusion\n")
        report_lines.append(f"- **Best phase**: {best['phase']}")
        report_lines.append(f"- **Best effective_score**: {best['effective_score']:.3f} (v1 was 0.743, delta: {'+' if delta >= 0 else ''}{delta:.3f})")
        report_lines.append(f"- **Best accuracy**: {best['accuracy']:.3f} (v1 was 0.645)")

        report_path = results_dir / "REPORT_V2.md"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")

        # Save the best model's optimized prompt
        best_model = bf_model if metrics_b["effective_score"] >= metrics_c["effective_score"] else bf2_model
        best_model.save(str(results_dir / f"model_v2_{timestamp}.json"))

        # Save optimized prompt text
        prompt_path = results_dir / "optimized_prompt_v2.txt"
        best_demos = demos if metrics_b["effective_score"] >= metrics_c["effective_score"] else demos2
        prompt_lines = [
            "=" * 60,
            "Jeopardy Answer Generation — V2 Optimized Prompt",
            "=" * 60, "",
            "[System Instructions]",
            "You are a Jeopardy! champion. Given a category and a clue, provide the",
            "exact answer that belongs in the category and is described by the clue.",
            "",
            "Critical rules for your answer:",
            "- Use ALL LOWERCASE letters only",
            "- Match Jeopardy convention: give the most common, concise form",
            "- Preserve articles like 'the' or 'a' ONLY when part of the standard name",
            "- Preserve apostrophes in standard spelling",
            "- Use abbreviations if that is the standard form",
            "- Give the EXACT answer, not a description or elaboration", "",
        ]
        if best_demos:
            prompt_lines.append(f"[Few-shot Examples ({len(best_demos)})]")
            for j, demo in enumerate(best_demos):
                prompt_lines.append(f"\n--- Example {j+1} ({demo['answer']}) ---")
                prompt_lines.append(f"Input: {demo['clue']}")
                if demo.get('reasoning'):
                    prompt_lines.append(f"Reasoning: {demo['reasoning'][:200]}")
                prompt_lines.append(f"Answer: {demo['answer']}")
        prompt_path.write_text("\n".join(prompt_lines), encoding="utf-8")

        print(f"\n{'='*60}")
        print(f"V2 Results saved:")
        print(f"  Metrics: {out_path}")
        print(f"  Report: {report_path}")
        print(f"  Prompt: {prompt_path}")
        print(f"  Model: {results_dir / f'model_v2_{timestamp}.json'}")
        print(f"{'='*60}")
        print(f"\nBest: {best['phase']} - acc={best['accuracy']:.3f}, eff={best['effective_score']:.3f}")
        print(f"V1 baseline: acc=0.645, eff=0.743")
        print(f"Improvement: {'+' if delta >= 0 else ''}{delta:.3f}")


if __name__ == "__main__":
    import os
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    run_v2()
