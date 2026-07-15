"""MIPROv2 optimizer + BootstrapFewShot baseline optimizer."""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import dspy
from dspy.teleprompt import MIPROv2, BootstrapFewShot

from config import (
    API_KEY, API_BASE, API_MODEL,
    MIPROV2_NUM_TRIALS, MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
    MIPROV2_MAX_LABELED_DEMOS, RESULTS_DIR, TARGET_NEG_RECALL, LABELS,
)
from data_loader import prepare_datasets, stratified_sample
from dspy_module import SentimentClassifier, sentiment_metric, compute_metrics

# Progress callback type: (phase_name, message, progress_pct)
ProgressCallback = Callable[[str, str, float], None]


def _noop(phase: str, msg: str, pct: float) -> None:
    pass


def setup_lm() -> dspy.LM:
    """Configure DSPy to use Volcano Engine API via OpenAI-compatible interface.

    Must be called from the main thread (dspy.configure restriction).
    Background threads should use dspy.context(lm=...) instead.
    """
    lm = dspy.LM(
        model=f"openai/{API_MODEL}",
        api_key=API_KEY,
        api_base=API_BASE,
        model_type="chat",
    )
    dspy.configure(lm=lm)
    return lm


def _get_lm() -> dspy.LM:
    """Get a fresh LM instance for use in dspy.context()."""
    return dspy.LM(
        model=f"openai/{API_MODEL}",
        api_key=API_KEY,
        api_base=API_BASE,
        model_type="chat",
    )


def examples_to_dspy(records: list[dict]) -> list[dspy.Example]:
    """Convert {text, label} dicts to DSPy Examples."""
    return [
        dspy.Example(article=r["text"], sentiment=r["label"]).with_inputs("article")
        for r in records
    ]


def evaluate(model: dspy.Module, dataset: list[dspy.Example], on_progress: ProgressCallback = _noop) -> dict:
    """Evaluate model on dataset, return metrics dict."""
    predictions = []
    total = len(dataset)
    for i, ex in enumerate(dataset):
        pred = model(article=ex.article)
        predictions.append(pred)
        correct = "OK" if pred.sentiment.strip() == ex.sentiment.strip() else "MISS"
        pct = (i + 1) / total
        on_progress("evaluate", f"[{i+1}/{total}] {correct} true={ex.sentiment.strip()} pred={pred.sentiment.strip()}", pct)

    return compute_metrics(dataset, predictions)


def run_baseline(train_ds: list[dspy.Example], val_ds: list[dspy.Example], on_progress: ProgressCallback = _noop) -> dict:
    """Run BootstrapFewShot as a lightweight baseline optimizer."""
    on_progress("phase1", "BootstrapFewShot: compiling...", 0.0)
    optimizer = BootstrapFewShot(
        metric=sentiment_metric,
        max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
        max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
    )

    classifier = SentimentClassifier(use_cot=True)
    on_progress("phase1", "BootstrapFewShot: training model...", 0.3)
    optimized = optimizer.compile(classifier, trainset=train_ds)
    on_progress("phase1", "BootstrapFewShot: evaluating on val set...", 0.7)

    metrics = evaluate(optimized, val_ds, on_progress)
    metrics["phase"] = "baseline_bootstrap"
    metrics["optimizer"] = "BootstrapFewShot"
    on_progress("phase1", "Phase 1 complete!", 1.0)
    return {"model": optimized, "metrics": metrics}


def run_miprov2(train_ds: list[dspy.Example], val_ds: list[dspy.Example], auto: str = "light", on_progress: ProgressCallback = _noop) -> dict:
    """Run MIPROv2 optimizer — the core of the prompt optimization engine."""
    on_progress("phase2", f"MIPROv2 (auto={auto}): Step 1/3 — Bootstrapping few-shot candidates...", 0.0)

    optimizer = MIPROv2(
        metric=sentiment_metric,
        max_bootstrapped_demos=MIPROV2_MAX_BOOTSTRAPPED_DEMOS,
        max_labeled_demos=MIPROV2_MAX_LABELED_DEMOS,
        auto=auto,
    )

    classifier = SentimentClassifier(use_cot=True)
    on_progress("phase2", "MIPROv2: Step 2/3 — Generating candidate instructions...", 0.2)
    on_progress("phase2", "MIPROv2: Step 3/3 — Bayesian search (optuna, finding optimal combo)...", 0.4)
    optimized = optimizer.compile(
        classifier,
        trainset=train_ds,
        valset=val_ds,
        requires_permission_to_run=False,
    )

    on_progress("phase2", "MIPROv2: Evaluating optimized model...", 0.8)
    metrics = evaluate(optimized, val_ds, on_progress)
    metrics["phase"] = "miprov2_optimized"
    metrics["optimizer"] = "MIPROv2"
    on_progress("phase2", "Phase 2 complete!", 1.0)
    return {"model": optimized, "metrics": metrics}


def run_full_pipeline(quick_config: dict | None = None, on_progress: ProgressCallback = _noop):
    """End-to-end: load data -> baseline -> MIPROv2 -> evaluate -> save.

    quick_config=None: full mode, loads 100/50/50 per class from full JSONL.
    quick_config={...}: demo mode, further subsamples from cached data.

    Uses dspy.context() for thread safety — works in background threads.
    """
    on_progress("init", "Setting up LLM connection...", 0.0)
    lm = _get_lm()

    on_progress("init", "Loading and sampling dataset...", 0.05)
    if quick_config:
        datasets = prepare_datasets(use_cached=True)
        datasets = {
            "train": stratified_sample(datasets["train"], quick_config["train"]),
            "val": stratified_sample(datasets["val"], quick_config["val"]),
            "test": stratified_sample(datasets["test"], quick_config["test"]),
        }
    else:
        datasets = prepare_datasets(use_full=True)

    train_ds = examples_to_dspy(datasets["train"])
    val_ds = examples_to_dspy(datasets["val"])
    test_ds = examples_to_dspy(datasets["test"])
    on_progress("init", f"Data ready: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", 0.1)

    # Run entire pipeline inside dspy.context for thread safety
    with dspy.context(lm=lm):
        # Phase 0: Zero-shot baseline
        on_progress("phase0", "Phase 0: Zero-shot baseline (no optimization)...", 0.15)
        zero_shot = SentimentClassifier(use_cot=True)
        zero_metrics = evaluate(zero_shot, val_ds, on_progress)
        zero_metrics["phase"] = "zero_shot"
        zero_metrics["optimizer"] = "None"
        on_progress("phase0", "Phase 0 complete!", 0.25)

        # Phase 1: BootstrapFewShot
        baseline_result = run_baseline(train_ds, val_ds, on_progress)

        # Phase 2: MIPROv2
        miprov2_result = run_miprov2(train_ds, val_ds, on_progress=on_progress)

        # Final test evaluation
        on_progress("phase3", "Final: Test set evaluation...", 0.85)
        best_model = miprov2_result["model"]
        test_metrics = evaluate(best_model, test_ds, on_progress)
        test_metrics["phase"] = "test_final"
        on_progress("phase3", "Test evaluation complete!", 0.95)

        # Save all results
        results_dir = Path(__file__).parent / RESULTS_DIR
        results_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        all_metrics = {
            "timestamp": timestamp,
            "api_model": API_MODEL,
            "samples_per_class": {
                "train": len(train_ds),
                "val": len(val_ds),
                "test": len(test_ds),
            },
            "results": [
                zero_metrics,
                baseline_result["metrics"],
                miprov2_result["metrics"],
                test_metrics,
            ],
            "neg_recall_target": TARGET_NEG_RECALL,
            "target_met": test_metrics.get("neg_recall", 0) >= TARGET_NEG_RECALL,
        }

        for r in all_metrics["results"]:
            r.pop("per_class", None)

        out_path = results_dir / f"run_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, ensure_ascii=False, indent=2, default=str)

        model_path = results_dir / f"model_{timestamp}.json"
        best_model.save(str(model_path))

    on_progress("done", f"All done! Results saved to {out_path.name}", 1.0)
    return all_metrics


if __name__ == "__main__":
    run_full_pipeline()
