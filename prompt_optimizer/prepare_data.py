"""Generate stratified sampled datasets and verify them."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_loader import prepare_datasets


def main():
    datasets = prepare_datasets()

    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)

    for split, records in datasets.items():
        out_path = out_dir / f"{split}_sampled.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {split} → {out_path} ({len(records)} records)")

    # Verification
    print("\n--- Verification ---")
    for split in ["train", "val", "test"]:
        path = out_dir / f"{split}_sampled.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        from collections import Counter
        labels = []
        for line in lines:
            r = json.loads(line)
            labels.append(r["label"])
        c = Counter(labels)
        print(f"{split}: {len(lines)} samples, distribution: {dict(c)}")


if __name__ == "__main__":
    main()
