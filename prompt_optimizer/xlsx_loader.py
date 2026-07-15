"""Load and process xlsx raw data as an alternative/secondary data source.

Supports the '数据应用部长安数据集.xlsx' format with columns:
  - 标题, 内容, 调性 (正面/负面/中性)
  - 车企, 品牌, 车型
  - 一级标签, 二级标签, 风险等级, etc.

Can convert to the same {text, label} format used by data_loader.py,
enabling the same DSPy pipeline to run on this data source.
"""

import random
from pathlib import Path
from collections import defaultdict

import pandas as pd

from config import XLSX_DATA, RANDOM_SEED, LABELS


def load_xlsx(path: str | None = None) -> list[dict]:
    """Load xlsx and convert to {text, label, metadata} records.

    Constructs the 'article' text from 标题 + 内容 + 监测对象 context,
    matching the format used in gemma4_dataset for cross-dataset compatibility.
    """
    xlsx_path = path or XLSX_DATA
    base = Path(__file__).parent
    full_path = base / xlsx_path

    df = pd.read_excel(str(full_path))
    records = []
    for _, row in df.iterrows():
        label = str(row.get("调性", "")).strip()
        if label not in LABELS:
            continue

        title = str(row.get("标题", "")).strip()
        content = str(row.get("内容", "")).strip()
        car_company = str(row.get("车企", "")).strip()
        brand = str(row.get("品牌", "")).strip()
        car_model = str(row.get("车型", "")).strip()

        # Build article text similar to gemma4_dataset format
        monitor_obj = f"车企：{car_company}，品牌：{brand}，车型：{car_model}"
        article = f"【监测对象】{monitor_obj}\n【标题】{title}\n【内容】{content}"

        record = {
            "text": article,
            "label": label,
            "metadata": {
                "source": "xlsx",
                "一级标签": str(row.get("一级标签", "")),
                "二级标签": str(row.get("二级标签", "")),
                "风险等级": str(row.get("风险等级", "")),
                "网络来源": str(row.get("网络来源", "")),
            },
        }
        records.append(record)

    return records


def stratified_sample_xlsx(
    records: list[dict],
    samples_per_class: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Stratified sampling from xlsx records."""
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


def prepare_xlsx_datasets(
    samples_per_class: int = 100,
    val_per_class: int = 50,
    test_per_class: int = 50,
) -> dict:
    """Build train/val/test from xlsx data with balanced sampling.

    Since xlsx has only ~324 negative samples, we cap at available data.
    """
    records = load_xlsx()

    counts = defaultdict(int)
    for r in records:
        counts[r["label"]] += 1
    print(f"XLSX total: {len(records)}, distribution: {dict(counts)}")

    # Split into train/val/test pools
    rng = random.Random(RANDOM_SEED)
    by_class = defaultdict(list)
    for r in records:
        by_class[r["label"]].append(r)

    train, val, test = [], [], []
    for label in LABELS:
        items = by_class[label]
        rng.shuffle(items)

        # Allocate: 60% train, 20% val, 20% test
        n = len(items)
        t1 = int(n * 0.6)
        t2 = int(n * 0.8)

        train_raw = items[:t1]
        val_raw = items[t1:t2]
        test_raw = items[t2:]

        # Cap at requested samples
        train.extend(train_raw[:samples_per_class])
        val.extend(val_raw[:val_per_class])
        test.extend(test_raw[:test_per_class])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    for name, data in [("Train", train), ("Val", val), ("Test", test)]:
        counts = defaultdict(int)
        for r in data:
            counts[r["label"]] += 1
        print(f"  {name}: {len(data)} samples — {dict(counts)}")

    return {"train": train, "val": val, "test": test}


if __name__ == "__main__":
    datasets = prepare_xlsx_datasets(samples_per_class=100, val_per_class=50, test_per_class=50)
