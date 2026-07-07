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
    PROJECT_ROOT,
    RANDOM_SEED,
    apply_quick_mode,
    ensure_dirs,
)
from particle.io import print_data_summary, summarize_labels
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
    "RANDOM_SEED",
    "apply_quick_mode",
    "ensure_dirs",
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
