"""CLI entry point: python optimize.py [--phase 0|1|2|all] [--quick]"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from optimizer import run_full_pipeline, setup_lm, evaluate
from data_loader import prepare_datasets, stratified_sample
from dspy_module import SentimentClassifier
from optimizer import examples_to_dspy, run_baseline, run_miprov2
from config import RESULTS_DIR

import json
from datetime import datetime


def _subsample(datasets: dict, train_per_class: int, val_per_class: int, test_per_class: int) -> dict:
    """Sub-sample from cached datasets for quick mode."""
    return {
        "train": stratified_sample(datasets["train"], train_per_class),
        "val": stratified_sample(datasets["val"], val_per_class),
        "test": stratified_sample(datasets["test"], test_per_class),
    }


def main():
    parser = argparse.ArgumentParser(description="Prompt Optimization Engine")
    parser.add_argument("--phase", choices=["0", "1", "2", "all"], default="all",
                        help="0=zero-shot only, 1=+BootstrapFewShot, 2=+MIPROv2, all=full pipeline")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer samples and fewer trials")
    parser.add_argument("--evaluate-only", type=str, default=None,
                        help="Path to saved model JSON, evaluate on test set only")
    args = parser.parse_args()

    quick_config = None
    if args.quick:
        import config
        quick_config = {
            "train": config.QUICK_SAMPLES_PER_CLASS,
            "val": config.QUICK_VAL_PER_CLASS,
            "test": config.QUICK_TEST_PER_CLASS,
        }
        config.MIPROV2_NUM_TRIALS = 10

    if args.evaluate_only:
        setup_lm()
        datasets = prepare_datasets()
        if quick_config:
            datasets = _subsample(datasets, **quick_config)
        test_ds = examples_to_dspy(datasets["test"])
        model = SentimentClassifier(use_cot=True)
        model.load(args.evaluate_only)
        metrics = evaluate(model, test_ds)
        print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
        return

    if args.phase == "all":
        results = run_full_pipeline(quick_config=quick_config)
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for r in results["results"]:
            print(f"  {r.get('phase', '?'):25s} | "
                  f"acc={r.get('accuracy', 0):.3f} | "
                  f"macro_f1={r.get('macro_f1', 0):.3f} | "
                  f"neg_recall={r.get('neg_recall', 0):.3f}")
        print(f"\nTarget neg_recall >= 0.80: {'MET' if results['target_met'] else 'NOT MET'}")
        return

    # Partial pipeline
    setup_lm(cache=False)
    datasets = prepare_datasets()
    if quick_config:
        datasets = _subsample(datasets, **quick_config)
    train_ds = examples_to_dspy(datasets["train"])
    val_ds = examples_to_dspy(datasets["val"])

    results_list = []

    if args.phase in ("0", "1", "2"):
        print("Running zero-shot baseline...")
        zero_shot = SentimentClassifier(use_cot=True)
        metrics = evaluate(zero_shot, val_ds)
        metrics["phase"] = "zero_shot"
        results_list.append(metrics)
        print(f"Zero-shot: {metrics}")

    if args.phase in ("1", "2"):
        result = run_baseline(train_ds, val_ds)
        results_list.append(result["metrics"])

    if args.phase == "2":
        result = run_miprov2(train_ds, val_ds)
        results_list.append(result["metrics"])

    # Save
    results_dir = Path(__file__).parent / RESULTS_DIR
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"run_{timestamp}.json"
    for r in results_list:
        r.pop("per_class", None)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "results": results_list}, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
