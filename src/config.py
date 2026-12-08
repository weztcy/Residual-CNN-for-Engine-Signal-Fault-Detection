"""Shared configuration, paths, constants, and reproducibility settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
VISUALIZATIONS_DIR = PROJECT_ROOT / "figures"
SCREENSHOTS_DIR = PROJECT_ROOT / "streamlit" / "screenshots"

TRAIN_FILENAME = "FordA_TRAIN.ts.txt"
TEST_FILENAME = "FordA_TEST.ts.txt"

EXPECTED_SHA256 = {
    TRAIN_FILENAME: "f7693d8982d4088613d053e9205121867cb380ad2d0684100c06fad9b6459f5c",
    TEST_FILENAME: "7b63a092ed190cb9a056941377d315cc7c806aad585426a0c04dacec01ecfc71",
}

SERIES_LENGTH = 500
VAL_FRACTION = 0.15
SPLIT_SEED = 42
EXPERIMENT_SEEDS = [42, 101, 2026]
STRESS_TEST_SEED = 2026
JITTER_SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

RAW_LABEL_TO_ID = {-1: 0, 1: 1}
ID_TO_RAW_LABEL = {0: -1, 1: 1}

CLASS_NAMES = {
    0: "No Symptom (-1)",
    1: "Symptom Detected (1)",
}

CLASS_SHORT_NAMES = {
    0: "Class -1 (Normal)",
    1: "Class 1 (Fault)",
}

PROJECT_TITLE = "Residual CNN for Engine Signal Fault Detection"
