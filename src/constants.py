"""Project-wide constants: canonical channel order, modalities, activities, paths.

Every module imports these definitions instead of re-declaring them, so the channel
order and the label mapping are defined in exactly one place.

Preliminary-submission protocol: SMARTWATCH ONLY (accelerometer + gyroscope = 6 channels),
7 activities (walking, jogging, stairs, sitting, standing, kicking, dribbling).
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
AUDIT_DIR = ARTIFACTS_DIR / "audit"
RUNS_DIR = ARTIFACTS_DIR / "runs"
PLUGINS_DIR = PROJECT_ROOT / "src" / "models" / "plugins"

# ---------------------------------------------------------------- dataset source
HF_REPO_ID = "neuromorphic-polito/siddha"
HF_REVISION = "e8e878958c377ce916342fdd8d5c0c1b53cadd35"  # pinned official release commit
HF_FILE = "datasets/data.parquet"
HF_SHA256 = "f1397d22697ea8cb04933040bbad758ffb6f75eab2c0e512d5eb3c248c2f8e37"
DATASET_DOI = "10.57967/hf/7708"
RAW_PARQUET = RAW_DIR / "data.parquet"

# ---------------------------------------------------------------- signal layout
SAMPLING_HZ = 20
SAMPLE_PERIOD_S = 1.0 / SAMPLING_HZ
WINDOW_SECONDS = 5
WINDOW_LEN = WINDOW_SECONDS * SAMPLING_HZ  # 100 timesteps

DEVICE = "watch"  # the only device used
CHANNELS: list[str] = [
    "watch_acc_x", "watch_acc_y", "watch_acc_z",
    "watch_gyro_x", "watch_gyro_y", "watch_gyro_z",
]
NUM_CHANNELS = len(CHANNELS)

# logical modality -> channel indices (into CHANNELS)
MODALITIES: dict[str, list[int]] = {
    "watch_acc": [0, 1, 2],
    "watch_gyro": [3, 4, 5],
}
MODALITY_NAMES: dict[str, str] = {
    "watch_acc": "Watch Accelerometer",
    "watch_gyro": "Watch Gyroscope",
}

# ---------------------------------------------------------------- activities
# All 18 SIDDHA/WISDM activity codes (there is no code "N"), kept for the audit report.
ALL_ACTIVITY_NAMES: dict[str, str] = {
    "A": "Walking", "B": "Jogging", "C": "Stairs", "D": "Sitting", "E": "Standing",
    "F": "Typing", "G": "Brushing Teeth", "H": "Eating Soup", "I": "Eating Chips",
    "J": "Eating Pasta", "K": "Drinking from Cup", "L": "Eating Sandwich",
    "M": "Kicking (Soccer)", "O": "Playing Catch (Tennis)", "P": "Dribbling (Basketball)",
    "Q": "Writing", "R": "Clapping", "S": "Folding Clothes",
}
# The 7 activities used in this protocol, in label order 0-6.
ACTIVITY_NAMES: dict[str, str] = {c: ALL_ACTIVITY_NAMES[c] for c in ("A", "B", "C", "D", "E", "M", "P")}
ACTIVITY_CODES: list[str] = sorted(ACTIVITY_NAMES)
ACTIVITY_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ACTIVITY_CODES)}
IDX_TO_NAME: list[str] = [ACTIVITY_NAMES[c] for c in ACTIVITY_CODES]
NUM_CLASSES = len(ACTIVITY_CODES)

# ---------------------------------------------------------------- split targets
N_TRAIN_SUBJECTS = 35
N_VAL_SUBJECTS = 8
N_TEST_SUBJECTS = 8
SPLIT_SEED = 42
CLIENT_COUNTS = [5, 10, 20, 35]

# Architecture slots the team expects (shown on the plug-in status page even if absent).
EXPECTED_MODEL_SLOTS: dict[str, str] = {
    "cnn_lstm": "CNN-LSTM",
    "cnn1d": "1D CNN",
    "tcn": "TCN",
    "snn": "Spiking Neural Network",
}
