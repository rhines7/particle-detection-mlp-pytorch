"""Streaming CSV I/O and exploratory summaries (no full-file load)."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from particle.config import N_FEATURES


def parse_header_line(raw: str) -> list[str]:
    s = raw.lstrip("#").lstrip()
    return next(csv.reader([s]))


def _first_line_is_header(first_line: str) -> bool:
    """UCI HIGGS is headerless (label 0/1 in column 0); legacy CSVs may use # header."""
    stripped = first_line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    label_token = stripped.split(",")[0].strip()
    try:
        return int(float(label_token)) not in (0, 1)
    except ValueError:
        return True


def iter_data_rows(path: Path) -> Iterator[list[str]]:
    """Yield CSV data rows; skip a header line only when present."""
    with path.open("r", encoding="utf-8", newline="") as f:
        first = f.readline()
        if first and not _first_line_is_header(first):
            row = next(csv.reader([first.rstrip("\r\n")]))
            if row:
                yield row
        yield from csv.reader(f)


def collect_stratified_row_indices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One pass: global row indices per class label (0-based on data rows)."""
    idx0: list[int] = []
    idx1: list[int] = []
    for i, row in enumerate(iter_data_rows(path)):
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
    """Load one index set with a single sorted pass through the CSV."""
    return load_feature_splits_single_pass(path, indices, n_features=n_features)[0]


def load_feature_splits_single_pass(
    path: Path,
    *index_arrays: np.ndarray,
    n_features: int = N_FEATURES,
) -> list[np.ndarray]:
    """Load multiple index sets in one sorted scan (avoids repeated full-file reads)."""
    if not index_arrays:
        raise ValueError("At least one index array is required.")
    sizes = [len(a) for a in index_arrays]
    combined = np.concatenate(index_arrays)
    split_ids = np.concatenate(
        [np.full(s, i, dtype=np.int64) for i, s in enumerate(sizes)]
    )
    sort_order = np.argsort(combined)
    idx_sorted = combined[sort_order]

    X_buf = np.empty((len(combined), n_features), dtype=np.float64)
    k = 0
    for i, row in enumerate(iter_data_rows(path)):
        if k < len(idx_sorted) and i == int(idx_sorted[k]):
            X_buf[k] = np.asarray(
                [float(x) for x in row[1 : 1 + n_features]], dtype=np.float64
            )
            k += 1
            if k == len(idx_sorted):
                break
    if k != len(combined):
        raise RuntimeError("File ended before all feature rows were found.")

    # Map sorted file reads back to each split's original index order so X aligns with y.
    inv_sort = np.empty(len(combined), dtype=np.int64)
    inv_sort[sort_order] = np.arange(len(combined))
    outputs = [np.empty((s, n_features), dtype=np.float64) for s in sizes]
    for sid in range(len(sizes)):
        orig_positions = np.where(split_ids == sid)[0]
        for local_i, orig_pos in enumerate(orig_positions):
            outputs[sid][local_i] = X_buf[inv_sort[orig_pos]]
    return outputs


def load_or_cache_class_indices(
    path: Path, cache_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse cached per-class row indices when present to skip an 11M-row scan."""
    idx0_path = cache_dir / "class0_indices.npy"
    idx1_path = cache_dir / "class1_indices.npy"
    if idx0_path.is_file() and idx1_path.is_file():
        return np.load(idx0_path), np.load(idx1_path)
    idx0, idx1 = collect_stratified_row_indices(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(idx0_path, idx0)
    np.save(idx1_path, idx1)
    return idx0, idx1


def summarize_labels(path: Path, max_rows: int | None = None) -> dict[int, int]:
    counts: dict[int, int] = {0: 0, 1: 0}
    processed = 0
    for row in iter_data_rows(path):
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
