from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature columns
FEATURE_COLUMNS = [
    "burden_m",
    "spacing_m",
    "hole_depth_m",
    "hole_diameter_mm",
    "num_holes",
    "max_charge_per_delay_kg",
    "total_charge_kg",
    "specific_charge_kg_m3",
    "slope_angle_deg",
    "blast_type",
    "rock_ucs_mpa",
    "rock_rqd_percent"
]

TARGET_COLUMN = "slope_failure"
VIBRATION_TARGET = "vibration_risk"

# PPV threshold (mm/s)
PPV_THRESHOLD = 50.0

# Model evaluation metrics
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# Fbeta score beta value (higher beta emphasizes recall)
FBETA_BETA = 2.0
