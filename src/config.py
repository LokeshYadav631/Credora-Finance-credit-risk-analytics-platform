"""Central configuration: paths, seeds and business thresholds (no absolute paths)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
SQL_DIR = ROOT / "sql"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
SQL_OUT_DIR = OUT_DIR / "sql_results"
DASH_DIR = OUT_DIR / "dashboard_data"
REPORT_DIR = OUT_DIR / "reports"
DB_PATH = OUT_DIR / "credora_risk.db"  # SQLite copy of the schema (PostgreSQL DDL lives in sql/)

for _d in (MODEL_DIR, OUT_DIR, FIG_DIR, SQL_OUT_DIR, DASH_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_RECALL = 0.70  # PRD success metric: recall on defaulters >= 0.70
TARGET_AUC = 0.80  # PRD success metric (reported honestly against what is achieved)
PRD_BANDS = (33, 66)  # PRD default score bands: 0-33 Low, 34-66 Medium, 67-100 High

# Responsible-lending decision (Phase 5): age is a protected characteristic in many lending regimes and the
# fairness audit showed younger applicants were flagged High Risk more often at near-identical default rates.
# Removing it costs ~0.002 CV ROC-AUC (outputs/reports/age_ablation.csv), so v2 excludes it from model inputs.
EXCLUDE_AGE_FROM_MODEL = True

# Optional experiment tracking: runs are logged to ./mlruns when mlflow is installed (pip install mlflow).
MLFLOW_EXPERIMENT = "credora-credit-risk"
POWERBI_DIR = OUT_DIR / "powerbi"
POWERBI_DIR.mkdir(parents=True, exist_ok=True)
