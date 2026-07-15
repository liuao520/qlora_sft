"""Single config file for Jeopardy answer generation prompt optimization."""

API_KEY = "168811de-b1ca-463e-9ed6-cd2b86259777"
API_BASE = "https://ark.cn-beijing.volces.com/api/v3/"
API_MODEL = "ep-20260113115920-pmp69"

# Data
DATASET_JSON = "openseek-7_jeopardy_answer_generation_all.json"
RANDOM_SEED = 42

# Dataset: 5499 examples + 500 test_samples
# Split: 70% train (3849), 15% val (825), 15% test (825) from examples
# Plus 500 dedicated test_samples for final evaluation
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# DSPy optimization — Jeopardy has diverse categories, 4 demos is reasonable
MIPROV2_MAX_BOOTSTRAPPED_DEMOS = 4
MIPROV2_MAX_LABELED_DEMOS = 4

# Evaluation sampling (full dataset is too large for per-sample API calls)
EVAL_VAL_SAMPLES = 200
EVAL_TEST_SAMPLES = 200
EVAL_HELD_OUT_SAMPLES = 200
TRAIN_SUBSET = 500  # subset of training data for bootstrapping (faster)

# Evaluation
TARGET_ACCURACY = 0.50
RESULTS_DIR = "results"
