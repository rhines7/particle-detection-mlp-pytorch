"""Paths, seeds, and hyperparameters for the particle detection pipeline."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"

DATA_PATH = DATA_DIR / "all_train.csv"
# Allow local override when data lives outside the repo (e.g. course folder copy).
_env_data = __import__("os").environ.get("PARTICLE_DATA_PATH")
if _env_data:
    DATA_PATH = Path(_env_data)


def resolve_data_path() -> Path:
    """Return readable training CSV path (repo data/ or PARTICLE_DATA_PATH)."""
    if DATA_PATH.exists():
        return DATA_PATH
    sibling = PROJECT_ROOT.parent / "Case Study 6" / "all_train.csv"
    if sibling.is_file():
        return sibling
    return DATA_PATH
RESULTS_JSON = ARTIFACT_DIR / "section2_results.json"
RESULTS_JSON_QUICK = ARTIFACT_DIR / "section2_results_quick.json"
HYPERPARAM_CSV = ARTIFACT_DIR / "section3_hyperparameter_table.csv"
HYPERPARAM_CSV_QUICK = ARTIFACT_DIR / "section3_hyperparameter_table_quick.csv"

RANDOM_SEED = 42
N_FEATURES = 28

# Full protocol (matches completed Case Study 6 runs).
N_ROWS = 7_000_000
N_TRAIN_POOL = 800_000
N_TEST = 20_000
N_VAL = 80_000
N_TRAIN_FIT = N_TRAIN_POOL - N_VAL

BATCH_SIZE = 4096
MAX_EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 5
EARLY_STOP_MIN_DELTA = 1e-4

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


def ensure_dirs() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
