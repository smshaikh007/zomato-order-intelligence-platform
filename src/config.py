"""Single source of truth for paths, seeds and business constants.

Every script imports from here so a value is never hard-coded twice.
All paths are relative to the repository root (scripts are run from there).
"""
from pathlib import Path

SEED = 42

# ---- directories ----
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
EXPERIMENTS_DIR = Path("experiments")
PROMPTS_DIR = Path("prompts")
DOCS_DIR = Path("docs")
LOGS_DIR = Path("logs")
CHROMA_DIR = Path("chroma_store")

# ---- raw data ----
RAW_ORDERS = DATA_DIR / "orders.csv"
RESTAURANTS = DATA_DIR / "restaurants.csv"
CUSTOMERS = DATA_DIR / "customers.csv"
INTERACTIONS = DATA_DIR / "interactions.csv"
TICKETS = DATA_DIR / "tickets.csv"
ANOMALY_TRUTH = DATA_DIR / "anomaly_truth.csv"
HELP_CENTER = DATA_DIR / "help_center.json"
GOLDEN_SET = DATA_DIR / "golden_set.json"
OOS_QUESTIONS = DATA_DIR / "oos_questions.json"

# ---- Part A outputs ----
TRAIN = DATA_DIR / "train.csv"
TEST = DATA_DIR / "test.csv"
TRAIN_IMPUTED = DATA_DIR / "train_imputed.csv"
TEST_IMPUTED = DATA_DIR / "test_imputed.csv"

# ---- Part B artefacts ----
ETA_PIPELINE = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_PIPELINE = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD = MODELS_DIR / "cancel_threshold.json"
CANCEL_MLP = MODELS_DIR / "cancel_mlp.pt"
CANCEL_MLP_META = MODELS_DIR / "cancel_mlp_meta.json"
EXPERIMENT_LOG = EXPERIMENTS_DIR / "experiment_log.csv"

# ---- domain constants ----
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
PAYMENT_MODES = ["upi", "card", "cod", "wallet"]
TS_MIN = "2026-01-01 00:00"
TS_MAX = "2026-04-30 23:59"
PEAK_HOURS = (19, 21)  # inclusive

ETA_TARGET = "delivery_time_min"
CANCEL_TARGET = "cancelled"

# ---- business costs for cancellation risk (INR) ----
COST_FN = 120.0  # missed cancellation -> wasted rider dispatch
COST_FP = 15.0   # unnecessary proactive confirmation call
COST_HUMAN_CALL = 60.0  # assumed cost of a human support call (Part E oversight band)

# ---- support assistant ----
REFUSAL_TEXT = "I don't have information about that. Please contact support."
TICKET_LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# ---- model versions (reported by the API) ----
ETA_MODEL_VERSION = "eta-1.0.0"
CANCEL_MODEL_VERSION = "cancel-1.0.0"
ASSISTANT_VERSION = "assistant-1.0.0"
