"""Load and stratified-sample from gemma4_dataset JSONL files.

Three modes:
1. Cached: load pre-sampled data/{split}_sampled.jsonl (fast, default)
2. Full: load full JSONL + sample with config defaults (slow, for "full" mode)
3. Force-resample: reload full JSONL + resample + re-cache
"""

import json
import random
from pathlib import Path
from collections import defaultdict

from config import (
    TRAIN_JSONL, VAL_JSONL, TEST_JSONL,
    SAMPLES_PER_CLASS, VAL_SAMPLES_PER_CLASS, TEST_SAMPLES_PER_CLASS,
    RANDOM_SEED,
)


def _parse_record(line: str) -> dict | None:
    """Extract (text, label) from a single JSONL line."""
    record = json.loads(line)
    user_content = ""
    label = ""
    for msg in record["messages"]:
        if msg["role"] == "user":
            user_content = msg["content"]
        elif msg["role"] == "assistant":
            try:
                label = json.loads(msg["content"])["data"]["emotion"]
            except (json.JSONDecodeError, KeyError):
                return None
    if not user_content or not label:
        return None
    return {"text": user_content, "label": label}


def load_jsonl(path: str) -> list[dict]:
    """Load all records from a JSONL file."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_record(line)
            if parsed:
                records.append(parsed)
    return records


def load_sampled_jsonl(path: str) -> list[dict]:
    """Load pre-sampled {text, label} records (fast)."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def stratified_sample(
    records: list[dict],
    samples_per_class: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Stratified sampling: equal count per class from records."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for r in records:
        by_class[r["label"]].append(r)

    sampled = []
    for label, items in by_class.items():
        if len(items) <= samples_per_class:
            sampled.extend(items)
        else:
            sampled.extend(rng.sample(items, samples_per_class))
    rng.shuffle(sampled)
    return sampled


def _load_from_full(base: Path) -> dict:
    """Load from full JSONL files + sample with config defaults (100/50/50 per class)."""
    train_path = base / TRAIN_JSONL
    val_path = base / VAL_JSONL
    test_path = base / TEST_JSONL

    print("Loading full train data...")
    train_all = load_jsonl(str(train_path))
    print(f"  Total: {len(train_all)}")

    print("Loading full val data...")
    val_all = load_jsonl(str(val_path))
    print(f"  Total: {len(val_all)}")

    print("Loading full test data...")
    test_all = load_jsonl(str(test_path))
    print(f"  Total: {len(test_all)}")

    print(f"\nStratified sampling: train={SAMPLES_PER_CLASS}/class, "
          f"val={VAL_SAMPLES_PER_CLASS}/class, test={TEST_SAMPLES_PER_CLASS}/class")

    train = stratified_sample(train_all, SAMPLES_PER_CLASS)
    val = stratified_sample(val_all, VAL_SAMPLES_PER_CLASS)
    test = stratified_sample(test_all, TEST_SAMPLES_PER_CLASS)

    for name, data in [("Train", train), ("Val", val), ("Test", test)]:
        counts = defaultdict(int)
        for r in data:
            counts[r["label"]] += 1
        print(f"  {name}: {len(data)} samples — {dict(counts)}")

    return {"train": train, "val": val, "test": test}


def _load_from_cached(base: Path) -> dict | None:
    """Load from pre-sampled cached files. Returns None if not found."""
    data_dir = base / "data"
    cached_files = {
        "train": data_dir / "train_sampled.jsonl",
        "val": data_dir / "val_sampled.jsonl",
        "test": data_dir / "test_sampled.jsonl",
    }
    if not all(p.exists() for p in cached_files.values()):
        return None

    print("Loading cached sampled data...")
    result = {}
    for split, path in cached_files.items():
        result[split] = load_sampled_jsonl(str(path))
        counts = defaultdict(int)
        for r in result[split]:
            counts[r["label"]] += 1
        print(f"  {split}: {len(result[split])} samples — {dict(counts)}")
    return result


def prepare_datasets(base_dir: str | None = None, use_cached: bool = True, use_full: bool = False) -> dict:
    """Build DSPy train/val/test datasets with balanced sampling.

    use_full=True: load from full JSONL + sample 100/50/50 per class (production mode).
    use_cached=True (default): load from cached data/{split}_sampled.jsonl (fast).
    use_cached=False: reload full JSONL + resample + re-cache.
    """
    base = Path(base_dir) if base_dir else Path(__file__).parent

    if use_full:
        return _load_from_full(base)

    if use_cached:
        cached = _load_from_cached(base)
        if cached is not None:
            return cached

    # Slow path: load full + sample + save cache
    result = _load_from_full(base)

    data_dir = base / "data"
    data_dir.mkdir(exist_ok=True)
    for split, records in result.items():
        out_path = data_dir / f"{split}_sampled.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Auto-saved {split} -> {out_path}")

    return result


if __name__ == "__main__":
    datasets = prepare_datasets(use_cached=False)
