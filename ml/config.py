from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "kc_house_data.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "ml" / "results"

# Dataset configuration
RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

GROUP_COLUMN = "id"
TARGET = "price"

# Model input features
NUMERICAL_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "yr_built"
]

CATEGORICAL_FEATURES = [
    "zipcode"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Model configurations
MODEL_CONFIGS = {
    "ridge_a": {"alpha": 1.0},
    "ridge_b": {"alpha": 10.0}
}

MODEL_VERSION = "1.0.0"