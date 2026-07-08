"""Paths, seeds, and hyperparameters for the particle detection pipeline."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"

# UCI HIGGS (headerless CSV).
DATA_PATH = DATA_DIR / "HIGGS.csv"

_env_data = __import__("os").environ.get("PARTICLE_DATA_PATH")
if _env_data:
    DATA_PATH = Path(_env_data)


def resolve_data_path() -> Path:
    """Return readable HIGGS CSV (`data/HIGGS.csv` or PARTICLE_DATA_PATH)."""
    if DATA_PATH.is_file():
        return DATA_PATH
    return DATA_PATH


RESULTS_JSON = ARTIFACT_DIR / "section2_results.json"
RESULTS_JSON_QUICK = ARTIFACT_DIR / "section2_results_quick.json"
HYPERPARAM_CSV = ARTIFACT_DIR / "section3_hyperparameter_table.csv"
HYPERPARAM_CSV_QUICK = ARTIFACT_DIR / "section3_hyperparameter_table_quick.csv"

RANDOM_SEED = 42
N_FEATURES = 28

# UCI HIGGS: 11,000,000 data rows (headerless).
N_ROWS = 11_000_000
N_TRAIN_POOL = 2_000_000
N_TEST = 20_000
N_VAL = 80_000
N_TRAIN_FIT = N_TRAIN_POOL - N_VAL

BATCH_SIZE = 8192
MAX_EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 5
EARLY_STOP_MIN_DELTA = 1e-4

# Dropout on deeper runs reduces overfitting without changing the ladder narrative.
DROPOUT = 0.1
USE_DROPOUT_FROM_DEPTH = 2  # S3+ hidden layers and activation ablations

LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 2

# Shallow ladder members plateau early; cap epochs to avoid wasted passes.
MAX_EPOCHS_BY_RUN: dict[str, int] = {
    "S1_1x32": 30,
    "S2_1x64": 30,
}

SIZE_LADDER: list[tuple[str, list[int]]] = [
    ("S1_1x32", [32]),
    ("S2_1x64", [64]),
    ("S3_2x128_64", [128, 64]),
    ("S4_3x256_128_64", [256, 128, 64]),
    ("S5_4x512_256_128_64", [512, 256, 128, 64]),
]

MODERATE_HIDDEN = [128, 64]
ACTIVATION_ABLATION: list[tuple[str, str]] = [
    ("Act_ReLU", "ReLU"),
    ("Act_Tanh", "Tanh"),
    ("Act_GELU", "GELU"),
]

# Quick smoke overrides (subsample + fewer models/epochs).
QUICK_SETTINGS = {
    "N_ROWS": 200_000,
    "N_TRAIN_POOL": 20_000,
    "N_TEST": 4_000,
    "N_VAL": 4_000,
    "BATCH_SIZE": 2048,
    "MAX_EPOCHS": 5,
    "EARLY_STOP_PATIENCE": 2,
}


def apply_quick_mode() -> None:
    """Shrink splits and training budget for CI / local smoke tests."""
    import particle.config as cfg

    for key, val in QUICK_SETTINGS.items():
        setattr(cfg, key, val)
    cfg.N_TRAIN_FIT = cfg.N_TRAIN_POOL - cfg.N_VAL
    cfg.SIZE_LADDER = [("S1_1x32", [32])]
    cfg.ACTIVATION_ABLATION = [("Act_GELU", "GELU")]
    cfg.MAX_EPOCHS_BY_RUN = {}


def max_epochs_for_run(name: str) -> int:
    return MAX_EPOCHS_BY_RUN.get(name, MAX_EPOCHS)


def dropout_for_run(name: str, hidden: list[int]) -> float:
    if len(hidden) >= USE_DROPOUT_FROM_DEPTH or name.startswith("Act_"):
        return DROPOUT
    return 0.0


def ensure_dirs() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
