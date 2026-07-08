"""
Binary particle detection from tabular features using PyTorch MLPs.

Entry point: python particle_detector.py
Implementation: particle/ package (io, preprocess, model, viz, pipeline).
"""

from particle.config import (
    ARTIFACT_DIR,
    DATA_DIR,
    DATA_PATH,
    FIGURES_DIR,
    N_TEST,
    N_TRAIN_POOL,
    N_VAL,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_JSON,
    apply_quick_mode,
    ensure_dirs,
    resolve_data_path,
)
from particle.io import collect_stratified_row_indices, print_data_summary, summarize_labels
from particle.model import ACTIVATION_BY_NAME, MLP, EarlyStopping, get_device, train_one_run
from particle.pipeline import main
from particle.preprocess import build_train_test_indices, stratified_train_val_split, zscore_fit, zscore_apply
from particle.viz import export_figures_from_results, plot_confusion_matrix

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "DATA_PATH",
    "FIGURES_DIR",
    "ARTIFACT_DIR",
    "RESULTS_JSON",
    "N_TRAIN_POOL",
    "N_TEST",
    "N_VAL",
    "RANDOM_SEED",
    "apply_quick_mode",
    "ensure_dirs",
    "resolve_data_path",
    "collect_stratified_row_indices",
    "print_data_summary",
    "summarize_labels",
    "MLP",
    "EarlyStopping",
    "ACTIVATION_BY_NAME",
    "get_device",
    "train_one_run",
    "build_train_test_indices",
    "stratified_train_val_split",
    "zscore_fit",
    "zscore_apply",
    "export_figures_from_results",
    "plot_confusion_matrix",
    "main",
]

if __name__ == "__main__":
    main()
