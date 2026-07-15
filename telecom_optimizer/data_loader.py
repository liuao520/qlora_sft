"""Load and split dataset.jsonl for telecom sentiment classification.

Key differences from prompt_optimizer version:
- Per-class split counts (中性极稀缺, 需手动分配 val/test)
- Training oversampling for 负面 and 中性 to counter 72.5% positive dominance
"""

import json
import random
from pathlib import Path
from collections import defaultdict

from config import (
    DATASET_JSONL, TRAIN_PER_CLASS, VAL_PER_CLASS, TEST_PER_CLASS,
    NEG_OVERSAMPLE, NEU_OVERSAMPLE, RANDOM_SEED, LABELS,
)


def load_dataset(path: str | None = None) -> list[dict]:
    """Load dataset.jsonl — each line has {input, output, input_columns}."""
    p = path or str(Path(__file__).parent / DATASET_JSONL)
    records = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            records.append({"text": r["input"], "label": r["output"]})
    return records


def stratified_split(
    records: list[dict],
    train_per_class: dict[str, int],
    val_per_class: dict[str, int],
    test_per_class: dict[str, int],
    seed: int = RANDOM_SEED,
) -> dict:
    """Split records into train/val/test with per-class counts.

    For classes with fewer samples than requested, use all available
    and distribute proportionally.
    """
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for r in records:
        by_class[r["label"]].append(r)

    splits = {"train": [], "val": [], "test": []}
    for label in LABELS:
        items = list(by_class.get(label, []))
        rng.shuffle(items)

        want_train = min(train_per_class.get(label, 0), len(items))
        want_val = min(val_per_class.get(label, 0), len(items) - want_train)
        want_test = min(test_per_class.get(label, 0), len(items) - want_train - want_val)

        splits["train"].extend(items[:want_train])
        splits["val"].extend(items[want_train:want_train + want_val])
        splits["test"].extend(items[want_train + want_val:want_train + want_val + want_test])

    for name in splits:
        rng.shuffle(splits[name])

    return splits


def oversample_training(train: list[dict], seed: int = RANDOM_SEED) -> list[dict]:
    """Oversample negative and neutral in training set to counter imbalance.

    Original: 正面~72%, 负面~27%, 中性~1%
    After:    正面~40%, 负面~40%, 中性~14%
    """
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for r in train:
        by_class[r["label"]].append(r)

    result = list(train)  # keep all originals

    # Oversample negative
    neg_items = by_class["负面"]
    for _ in range(NEG_OVERSAMPLE - 1):
        result.extend(rng.choices(neg_items, k=len(neg_items)))

    # Oversample neutral
    neu_items = by_class["中性"]
    if neu_items:
        for _ in range(NEU_OVERSAMPLE - 1):
            result.extend(rng.choices(neu_items, k=len(neu_items)))

    rng.shuffle(result)
    return result


def prepare_datasets() -> dict:
    """Load, split, and oversample the telecom dataset."""
    records = load_dataset()

    counts = defaultdict(int)
    for r in records:
        counts[r["label"]] += 1
    print(f"Dataset loaded: {len(records)} records — {dict(counts)}")

    splits = stratified_split(records, TRAIN_PER_CLASS, VAL_PER_CLASS, TEST_PER_CLASS)

    # Oversample training set only
    splits["train"] = oversample_training(splits["train"])

    for name, data in splits.items():
        c = defaultdict(int)
        for r in data:
            c[r["label"]] += 1
        print(f"  {name}: {len(data)} — {dict(c)}")

    return splits
