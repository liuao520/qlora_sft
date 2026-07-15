"""Single config file for telecom sentiment optimization."""

API_KEY = "168811de-b1ca-463e-9ed6-cd2b86259777"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3/"
API_MODEL = "ep-20260113115920-pmp69"

# Data
DATASET_JSONL = "../dataset.jsonl"
RANDOM_SEED = 42

# Dataset: 204 records — 正面=148, 负面=50, 中性=6
# 中性极稀缺(6条), 必须保证val/test各含中性样本
# 采用 2:1:1 分配: 中性 train=3, val=2, test=1
# 正面/负面按比例分配
TRAIN_PER_CLASS = {"正面": 80, "负面": 28, "中性": 3}
VAL_PER_CLASS = {"正面": 34, "负面": 11, "中性": 2}
TEST_PER_CLASS = {"正面": 34, "负面": 11, "中性": 1}

# 负样本和中性样本过采样倍数(仅训练集)
NEG_OVERSAMPLE = 3    # 负面 28 -> 84
NEU_OVERSAMPLE = 10   # 中性 3 -> 30

# DSPy optimization — 中性train仅3条, demos需 <= 最小类样本数
MIPROV2_MAX_BOOTSTRAPPED_DEMOS = 2
MIPROV2_MAX_LABELED_DEMOS = 2

# Evaluation
TARGET_NEG_RECALL = 0.80
LABELS = ["正面", "负面", "中性"]

RESULTS_DIR = "results"
