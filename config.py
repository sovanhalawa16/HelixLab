"""
Konfigurasi global proyek.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_DIR = BASE_DIR / "database"
RUNS_DIR = MODELS_DIR / "runs"

for _d in (DATA_DIR, MODELS_DIR, DB_DIR, RUNS_DIR):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------
DATASET_PATH       = DATA_DIR / "splice.data"
DATASET_META_PATH  = DATA_DIR / "dataset_meta.json"

PIPELINE_PATH      = MODELS_DIR / "pipeline.pkl"       # legacy / active copy
METRICS_PATH       = MODELS_DIR / "metrics.json"        # legacy / active copy
CONFIG_PATH        = MODELS_DIR / "config.json"         # legacy / active copy
CV_RESULTS_PATH    = MODELS_DIR / "cv_results.json"     # legacy / active copy

DB_PATH            = DB_DIR / "predictions.db"

# ---------------------------------------------------------------------------
# Domain
# ---------------------------------------------------------------------------
SEQ_LENGTH   = 60
CLASS_LABELS = ["EI", "IE", "N"]

# Timezone
TIMEZONE_LABEL = "WIB"
TIMEZONE_OFFSET_HOURS = 7

# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------
DEFAULT_RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}

RF_PARAM_HELP = {
    "n_estimators":      "Jumlah pohon keputusan. Lebih banyak = lebih stabil, tapi lebih lambat.",
    "max_depth":         "Kedalaman maksimum tiap pohon. None = dibiarkan tumbuh optimal.",
    "min_samples_split": "Minimal sampel agar sebuah node boleh dipecah.",
    "min_samples_leaf":  "Minimal sampel yang harus ada di daun (leaf).",
    "max_features":      "Jumlah fitur yang dipertimbangkan saat split ('sqrt' = akar jumlah fitur).",
    "class_weight":      "Bobot kelas. 'balanced' menangani ketidakseimbangan kelas.",
}