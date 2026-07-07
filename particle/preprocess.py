"""Stratified splits and z-score normalization."""

from __future__ import annotations

import numpy as np

from particle import config


def build_train_test_indices(
    idx0: np.ndarray,
    idx1: np.ndarray,
    n_train: int,
    n_test: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g = np.random.default_rng(seed)
    idx0 = idx0.copy()
    idx1 = idx1.copy()
    g.shuffle(idx0)
    g.shuffle(idx1)

    half_train = n_train // 2
    half_test = n_test // 2
    if half_train * 2 != n_train or half_test * 2 != n_test:
        raise ValueError("n_train and n_test must be even for exact stratification.")

    train_idx = np.concatenate([idx0[:half_train], idx1[:half_train]])
    y_train = np.concatenate(
        [np.zeros(half_train, dtype=np.int64), np.ones(half_train, dtype=np.int64)]
    )
    test_idx = np.concatenate(
        [
            idx0[half_train : half_train + half_test],
            idx1[half_train : half_train + half_test],
        ]
    )
    y_test = np.concatenate(
        [np.zeros(half_test, dtype=np.int64), np.ones(half_test, dtype=np.int64)]
    )
    p = g.permutation(len(train_idx))
    train_idx, y_train = train_idx[p], y_train[p]
    p2 = g.permutation(len(test_idx))
    test_idx, y_test = test_idx[p2], y_test[p2]
    return train_idx, test_idx, y_train, y_test


def stratified_train_val_split(
    train_pool_idx: np.ndarray,
    y_pool: np.ndarray,
    n_val: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_val % 2 != 0:
        raise ValueError("n_val must be even for exact stratification.")
    half_val = n_val // 2
    g = np.random.default_rng(seed)
    idx0 = train_pool_idx[y_pool == 0]
    idx1 = train_pool_idx[y_pool == 1]
    g.shuffle(idx0)
    g.shuffle(idx1)

    val_idx = np.concatenate([idx0[:half_val], idx1[:half_val]])
    y_val = np.concatenate([np.zeros(half_val, dtype=np.int64), np.ones(half_val, dtype=np.int64)])
    p = g.permutation(len(val_idx))
    val_idx, y_val = val_idx[p], y_val[p]

    fit_idx = np.concatenate([idx0[half_val:], idx1[half_val:]])
    n0_fit = len(idx0) - half_val
    n1_fit = len(idx1) - half_val
    y_fit = np.concatenate([np.zeros(n0_fit, dtype=np.int64), np.ones(n1_fit, dtype=np.int64)])
    p2 = g.permutation(len(fit_idx))
    fit_idx, y_fit = fit_idx[p2], y_fit[p2]
    return fit_idx, val_idx, y_fit, y_val


def zscore_fit(X: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64, ddof=0)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def zscore_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float64) - mean) / std).astype(np.float32)
