"""Load and split Jeopardy answer generation dataset.

Data format (from openseek JSON):
- Definition: task description string
- examples: [{id, input: "Category: X\nClue: Y", output: ["answer"]}]
- test_samples: same format, 500 samples for final evaluation

Output format (internal):
- records: [{"category": "X", "clue": "Y", "answer": "answer_str"}]
"""

import json
import random
from pathlib import Path
from collections import defaultdict

from config import (
    DATASET_JSON, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED,
)


def load_dataset(path: str | None = None) -> tuple[list[dict], list[dict], str]:
    """Load Jeopardy JSON and return (examples, test_samples, definition)."""
    p = path or str(Path(__file__).parent / DATASET_JSON)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    definition = data["Definition"][0] if data.get("Definition") else ""

    examples = []
    for ex in data["examples"]:
        inp = ex["input"]
        category = ""
        clue = inp
        if inp.startswith("Category: "):
            parts = inp.split("\nClue: ", 1)
            if len(parts) == 2:
                category = parts[0].replace("Category: ", "")
                clue = parts[1]
            else:
                clue = inp.replace("Category: ", "", 1)

        answer = ex["output"][0] if ex["output"] else ""
        examples.append({
            "id": ex.get("id", ""),
            "category": category,
            "clue": clue,
            "answer": answer,
        })

    test_samples = []
    for ex in data.get("test_samples", []):
        inp = ex["input"]
        category = ""
        clue = inp
        if inp.startswith("Category: "):
            parts = inp.split("\nClue: ", 1)
            if len(parts) == 2:
                category = parts[0].replace("Category: ", "")
                clue = parts[1]
            else:
                clue = inp.replace("Category: ", "", 1)

        answer = ex.get("output", [""])[0] if ex.get("output") else ""
        test_samples.append({
            "id": ex.get("id", ""),
            "category": category,
            "clue": clue,
            "answer": answer,
        })

    return examples, test_samples, definition


def stratified_split(
    records: list[dict],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> dict:
    """Split records into train/val/test by ratio, stratified by first answer word.

    Since Jeopardy has 4768+ unique answers, stratification by exact answer
    would create too many tiny groups. Instead, we split randomly but
    deterministically with a fixed seed.
    """
    rng = random.Random(seed)
    items = list(records)
    rng.shuffle(items)

    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }

    for name in splits:
        rng.shuffle(splits[name])

    return splits


def prepare_datasets() -> dict:
    """Load, split, and return the Jeopardy dataset."""
    examples, test_samples, definition = load_dataset()

    print(f"Dataset loaded: {len(examples)} examples, {len(test_samples)} test_samples")
    print(f"Task definition: {definition[:100]}...")

    splits = stratified_split(examples)

    for name, data in splits.items():
        print(f"  {name}: {len(data)}")

    # Add dedicated test_samples as "held_out_test"
    splits["held_out_test"] = test_samples
    print(f"  held_out_test: {len(test_samples)}")

    splits["_definition"] = definition
    return splits
