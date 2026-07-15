"""Single config file - all knobs here."""

API_KEY = "168811de-b1ca-463e-9ed6-cd2b86259777"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3/"
API_MODEL = "ep-20260113115920-pmp69"

# Data paths (relative to project root)
TRAIN_JSONL = "../gemma4_dataset/train_all.jsonl"
VAL_JSONL = "../gemma4_dataset/val_all.jsonl"
TEST_JSONL = "../gemma4_dataset/test_all.jsonl"
XLSX_DATA = "../数据应用部长安数据集.xlsx"

# Sampling config
SAMPLES_PER_CLASS = 100  # 3 classes × 100 = 300 total for DSPy train
VAL_SAMPLES_PER_CLASS = 50   # 150 for validation
TEST_SAMPLES_PER_CLASS = 50  # 150 for test
QUICK_SAMPLES_PER_CLASS = 20  # quick mode
QUICK_VAL_PER_CLASS = 15
QUICK_TEST_PER_CLASS = 15
RANDOM_SEED = 42

# DSPy optimization
MIPROV2_NUM_TRIALS = 30
MIPROV2_MAX_BOOTSTRAPPED_DEMOS = 4
MIPROV2_MAX_LABELED_DEMOS = 4

# Evaluation metrics
TARGET_NEG_RECALL = 0.80
LABELS = ["正面", "负面", "中性"]

# Results
RESULTS_DIR = "results"
