"""Figure export (PNG only, no colorbar on confusion matrices)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from particle.config import FIGURES_DIR


def plot_confusion_matrix(cm: np.ndarray, title: str, out_file: Path) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def save_confusion_matrices(
    y_true: np.ndarray, y_pred: np.ndarray, label: str, model_name: str
) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fname = f"confusion_matrix_{label}.png"
    out = FIGURES_DIR / fname
    plot_confusion_matrix(cm, f"{label}: {model_name} (test)", out)
    return out


def export_figures_from_results(results_path: Path) -> list[Path]:
    with results_path.open(encoding="utf-8") as f:
        rows = json.load(f)

    names = [r["name"] for r in rows]
    test_acc = np.array([r["test_acc"] for r in rows], dtype=float)
    train_sec = np.array([r["train_seconds"] for r in rows], dtype=float)
    n_params = np.array([r["trainable_params"] for r in rows], dtype=float)
    saved: list[Path] = []

    colors = plt.cm.tab10(np.linspace(0, 1, len(names), endpoint=False))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(train_sec, test_acc, s=70, c=colors, edgecolors="black", linewidths=0.5)
    for i, nm in enumerate(names):
        ax.annotate(nm, (train_sec[i], test_acc[i]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Wall-clock training time (s)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs training time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = FIGURES_DIR / "accuracy_vs_training_time.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    size_rows = [r for r in rows if r["tag"] == "size_ladder"]
    if size_rows:
        labels_s = [r["name"] for r in size_rows]
        acc_s = [r["test_acc"] for r in size_rows]
        t_s = [r["train_seconds"] for r in size_rows]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        x = np.arange(len(labels_s))
        ax1.bar(x, acc_s, color="steelblue", edgecolor="black", linewidth=0.5)
        ax1.set_ylabel("Test accuracy")
        ax1.set_title("Size ladder: accuracy")
        ax1.grid(True, axis="y", alpha=0.3)
        ax2.bar(x, t_s, color="darkorange", edgecolor="black", linewidth=0.5)
        ax2.set_ylabel("Training time (s)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels_s, rotation=20, ha="right")
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        p2 = FIGURES_DIR / "size_ladder_accuracy_time.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    act_rows = [r for r in rows if r["tag"] == "activation"]
    if act_rows:
        labels_a = [r["activation"] for r in act_rows]
        acc_a = [r["test_acc"] for r in act_rows]
        t_a = [r["train_seconds"] for r in act_rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
        x = np.arange(len(labels_a))
        ax1.bar(x, acc_a, color="seagreen", edgecolor="black", linewidth=0.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_a)
        ax1.set_ylabel("Test accuracy")
        ax1.set_title("Activation ablation")
        ax1.grid(True, axis="y", alpha=0.3)
        ax2.bar(x, t_a, color="mediumpurple", edgecolor="black", linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels_a)
        ax2.set_ylabel("Training time (s)")
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        p3 = FIGURES_DIR / "activation_study.png"
        fig.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(n_params, test_acc, s=70, alpha=0.85, edgecolors="black", linewidths=0.5)
    for i, nm in enumerate(names):
        ax.annotate(nm, (n_params[i], test_acc[i]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Test accuracy")
    ax.set_xscale("log")
    ax.set_title("Accuracy vs model size")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p4 = FIGURES_DIR / "accuracy_vs_parameters.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def export_static_confusion_matrices() -> list[Path]:
    """Confusion matrices from the Section 3 retrain (report Table 2)."""
    # Rows = true class, columns = predicted; support 10k per class.
    cm_best = np.array([[8604, 1396], [952, 9048]], dtype=int)
    cm_worst = np.array([[8407, 1593], [1001, 8999]], dtype=int)
    saved: list[Path] = []
    for label, cm, name in [
        ("best", cm_best, "Act_GELU"),
        ("worst", cm_worst, "S1_1x32"),
    ]:
        out = FIGURES_DIR / f"confusion_matrix_{label}.png"
        plot_confusion_matrix(cm, f"{label}: {name} (test)", out)
        saved.append(out)
    return saved
