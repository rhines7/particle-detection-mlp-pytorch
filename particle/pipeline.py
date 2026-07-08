"""End-to-end orchestration: prep, train, evaluate, export figures."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report

from particle import config
from particle.io import (
    load_feature_splits_single_pass,
    load_or_cache_class_indices,
    print_data_summary,
)
from particle.model import (
    checkpoint_path,
    get_device,
    load_model_from_checkpoint,
    make_loaders,
    make_test_loader,
    test_predictions,
    train_one_run,
)
from particle.preprocess import (
    build_train_test_indices,
    stratified_train_val_split,
    zscore_apply,
    zscore_fit,
)
from particle.viz import (
    export_figures_from_results,
    save_confusion_matrices,
)


def prepare_arrays(data_path: Path) -> None:
    print("--- Prepare data ---")
    idx0, idx1 = load_or_cache_class_indices(data_path, config.ARTIFACT_DIR)
    print("Class 0 rows:", len(idx0), "| Class 1 rows:", len(idx1))
    total = len(idx0) + len(idx1)
    if total < config.N_ROWS - 1000:
        raise ValueError(
            f"CSV has {total} rows; expected at least {config.N_ROWS - 1000} "
            f"(UCI HIGGS has 11,000,000). See data/README.md."
        )

    train_pool_idx, test_idx, y_train_pool, y_test = build_train_test_indices(
        idx0, idx1, config.N_TRAIN_POOL, config.N_TEST, seed=config.RANDOM_SEED
    )
    fit_idx, val_idx, y_train_fit, y_val = stratified_train_val_split(
        train_pool_idx, y_train_pool, config.N_VAL, seed=config.RANDOM_SEED + 1
    )

    X_train_fit, X_val, X_test = load_feature_splits_single_pass(
        data_path, fit_idx, val_idx, test_idx
    )

    assert np.isfinite(X_train_fit).all()
    mean, std = zscore_fit(X_train_fit)
    X_train_fit_z = zscore_apply(X_train_fit, mean, std)
    X_val_z = zscore_apply(X_val, mean, std)
    X_test_z = zscore_apply(X_test, mean, std)

    config.ensure_dirs()
    np.save(config.ARTIFACT_DIR / "scaler_mean.npy", mean)
    np.save(config.ARTIFACT_DIR / "scaler_std.npy", std)
    np.save(config.ARTIFACT_DIR / "X_train_fit.npy", X_train_fit_z)
    np.save(config.ARTIFACT_DIR / "y_train_fit.npy", y_train_fit.astype(np.int64))
    np.save(config.ARTIFACT_DIR / "X_val.npy", X_val_z)
    np.save(config.ARTIFACT_DIR / "y_val.npy", y_val.astype(np.int64))
    np.save(config.ARTIFACT_DIR / "X_test.npy", X_test_z)
    np.save(config.ARTIFACT_DIR / "y_test.npy", y_test.astype(np.int64))
    print("Saved arrays to", config.ARTIFACT_DIR)
    print("Shapes:", X_train_fit_z.shape, X_val_z.shape, X_test_z.shape)


def load_prepared_arrays() -> tuple[np.ndarray, ...]:
    d = config.ARTIFACT_DIR
    return (
        np.load(d / "X_train_fit.npy"),
        np.load(d / "y_train_fit.npy"),
        np.load(d / "X_val.npy"),
        np.load(d / "y_val.npy"),
        np.load(d / "X_test.npy"),
        np.load(d / "y_test.npy"),
    )


def train_all_models(*, quick: bool = False) -> list[dict]:
    print("--- Train models ---")
    X_train, y_train, X_val, y_val, X_test, y_test = load_prepared_arrays()
    device = get_device()
    print("Device:", device)

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)

    train_loader, val_loader, test_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, device=device
    )
    in_dim = X_train.shape[1]
    rows: list[dict] = []

    for run_name, hidden in config.SIZE_LADDER:
        print("===", run_name, hidden, "===")
        row = train_one_run(
            run_name, hidden, "ReLU", "size_ladder",
            train_loader, val_loader, test_loader, device, in_dim,
            save_checkpoint_file=True,
        )
        rows.append(row)
        print(f"epochs={row['epochs_trained']} time={row['train_seconds']:.1f}s test_acc={row['test_acc']:.4f}")

    for run_name, act_name in config.ACTIVATION_ABLATION:
        print("===", run_name, config.MODERATE_HIDDEN, act_name, "===")
        row = train_one_run(
            run_name, config.MODERATE_HIDDEN, act_name, "activation",
            train_loader, val_loader, test_loader, device, in_dim,
            save_checkpoint_file=True,
        )
        rows.append(row)
        print(f"epochs={row['epochs_trained']} time={row['train_seconds']:.1f}s test_acc={row['test_acc']:.4f}")

    results_path = config.RESULTS_JSON_QUICK if quick else config.RESULTS_JSON
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Wrote", results_path)
    return rows


def write_hyperparameter_table(rows: list[dict], quick: bool = False) -> None:
    out = config.HYPERPARAM_CSV_QUICK if quick else config.HYPERPARAM_CSV
    headers = [
        "name", "tag", "hidden_layers", "activation", "dropout", "trainable_params",
        "batch_size", "lr", "weight_decay", "early_stopping_patience",
        "max_epochs_cap", "epochs_trained", "train_seconds",
        "best_val_loss", "best_val_acc", "train_acc_final", "val_acc_final",
        "test_acc", "test_loss",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow([r.get(h, "") for h in headers])
    print("Wrote", out)


def evaluate_best_worst(rows: list[dict]) -> None:
    print("--- Best / worst confusion matrices ---")
    best = max(rows, key=lambda r: r["test_acc"])
    worst = min(rows, key=lambda r: r["test_acc"])
    _, _, _, _, X_test, y_test = load_prepared_arrays()
    device = get_device()
    test_loader = make_test_loader(X_test, y_test, device=device)

    for label, spec in [("best", best), ("worst", worst)]:
        print(f"\n{'=' * 60}\n{label.upper()}: {spec['name']}\n{'=' * 60}")
        ckpt = checkpoint_path(spec["name"])
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint {ckpt}; run training with checkpoint saving enabled."
            )
        model = load_model_from_checkpoint(ckpt, device)
        y_true, y_pred = test_predictions(model, test_loader, device)
        print(classification_report(y_true, y_pred, digits=4))
        out = save_confusion_matrices(y_true, y_pred, label, spec["name"])
        print("Saved", out)


def export_figures() -> None:
    if not config.RESULTS_JSON.is_file():
        raise FileNotFoundError(f"Missing {config.RESULTS_JSON}; run training first.")
    paths = export_figures_from_results(config.RESULTS_JSON)
    for p in paths:
        print("Saved", p)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Binary particle detection MLP pipeline")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: smaller splits, one size + one activation run, few epochs",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from artifacts/section2_results.json (no training)",
    )
    parser.add_argument(
        "--skip-prep",
        action="store_true",
        help="Skip CSV prep; use existing artifacts/*.npy",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training; use existing section2_results.json",
    )
    args = parser.parse_args(argv)

    config.ensure_dirs()

    if args.figures_only:
        export_figures()
        return

    if args.quick:
        config.apply_quick_mode()
        print("Quick mode: reduced splits and model ladder")

    data_path = config.resolve_data_path()
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. See data/README.md for setup."
        )

    print_data_summary(data_path, sample_cap=50_000 if args.quick else 100_000)

    if not args.skip_prep:
        prepare_arrays(data_path)

    rows: list[dict]
    if args.skip_train and config.RESULTS_JSON.is_file():
        with config.RESULTS_JSON.open(encoding="utf-8") as f:
            rows = json.load(f)
        print("Loaded existing results from", config.RESULTS_JSON)
    else:
        rows = train_all_models(quick=args.quick)

    write_hyperparameter_table(rows, quick=args.quick)
    if not args.quick:
        evaluate_best_worst(rows)
        export_figures()
    else:
        print("Quick run complete; committed figures/metrics unchanged.")
    print("--- Done ---")


if __name__ == "__main__":
    main()
