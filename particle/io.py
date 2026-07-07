"""Streaming CSV I/O and exploratory summaries (no full-file load)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from particle.config import N_FEATURES


def parse_header_line(raw: str) -> list[str]:
    s = raw.lstrip("#").lstrip()
    return next(csv.reader([s]))


def collect_stratified_row_indices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One pass: global row indices per class label."""
    idx0: list[int] = []
    idx1: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        _header = f.readline()
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row:
                continue
            y = int(float(row[0]))
            if y == 0:
                idx0.append(i)
            elif y == 1:
                idx1.append(i)
            else:
                raise ValueError(f"Unexpected label at row {i}: {row[0]}")
    return np.asarray(idx0, dtype=np.int64), np.asarray(idx1, dtype=np.int64)


def load_feature_blocks_for_indices(
    path: Path,
    indices: np.ndarray,
    n_features: int = N_FEATURES,
) -> np.ndarray:
    order = np.argsort(indices)
    idx_sorted = indices[order]
    X = np.empty((len(indices), n_features), dtype=np.float64)
    k = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        _header = f.readline()
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if k < len(idx_sorted) and i == int(idx_sorted[k]):
                feats = np.asarray(
                    [float(x) for x in row[1 : 1 + n_features]], dtype=np.float64
                )
                X[order[k]] = feats
                k += 1
                if k == len(idx_sorted):
                    break
    if k != len(indices):
        raise RuntimeError("File ended before all feature rows were found.")
    return X


def summarize_labels(path: Path, max_rows: int | None = None) -> dict[int, int]:
    counts: dict[int, int] = {0: 0, 1: 0}
    processed = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        _header = f.readline()
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            y = int(float(row[0]))
            counts[y] = counts.get(y, 0) + 1
            processed += 1
            if max_rows is not None and processed >= max_rows:
                break
    return counts


def print_data_summary(path: Path, sample_cap: int = 100_000) -> None:
    print("--- Data summary ---")
    print("Path:", path)
    counts = summarize_labels(path, max_rows=sample_cap)
    total = sum(counts.values())
    print("Rows sampled:", total)
    for k in sorted(counts):
        print(f"  class {k}: {counts[k]} ({counts[k] / total:.4%})")
