"""PyTorch MLP training with validation early stopping."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from particle import config

ACTIVATION_BY_NAME: dict[str, type[nn.Module]] = {
    "ReLU": nn.ReLU,
    "Tanh": nn.Tanh,
    "GELU": nn.GELU,
}


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: list[int],
        hidden_act: type[nn.Module],
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(hidden_act())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_acc = -1.0
        self.bad_epochs = 0
        self.best_state: dict | None = None

    def step(self, val_loss: float, val_acc: float, model: nn.Module) -> bool:
        improved = val_loss + self.min_delta < self.best_loss
        if improved:
            self.best_loss = val_loss
            self.best_acc = val_acc
            self.bad_epochs = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        if abs(val_loss - self.best_loss) <= self.min_delta and val_acc > self.best_acc:
            # Flat val loss but better accuracy: prefer the sharper decision boundary.
            self.best_acc = val_acc
            self.best_state = copy.deepcopy(model.state_dict())
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def load_best(self, model: nn.Module) -> None:
        if self.best_state is None:
            raise RuntimeError("No best state stored.")
        model.load_state_dict(self.best_state)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return device


def _to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(arr)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def make_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    device = device or get_device()
    pin = device.type == "cuda"
    if pin:
        X_train_t = _to_tensor(X_train, device)
        y_train_t = _to_tensor(y_train, device).float()
        X_val_t = _to_tensor(X_val, device)
        y_val_t = _to_tensor(y_val, device).float()
        X_test_t = _to_tensor(X_test, device)
        y_test_t = _to_tensor(y_test, device).float()
    else:
        X_train_t = torch.from_numpy(X_train)
        y_train_t = torch.from_numpy(y_train).float()
        X_val_t = torch.from_numpy(X_val)
        y_val_t = torch.from_numpy(y_val).float()
        X_test_t = torch.from_numpy(X_test)
        y_test_t = torch.from_numpy(y_test).float()

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader


def make_test_loader(
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device | None = None,
) -> DataLoader:
    device = device or get_device()
    if device.type == "cuda":
        X_test_t = _to_tensor(X_test, device)
        y_test_t = _to_tensor(y_test, device).float()
    else:
        X_test_t = torch.from_numpy(X_test)
        y_test_t = torch.from_numpy(y_test).float()
    return DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )


@torch.no_grad()
def split_loss_acc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    correct = 0
    for xb, yb in loader:
        if xb.device != device:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(xb)
        preds = (torch.sigmoid(logits.float()) >= 0.5).float()
        correct += int((preds == yb).sum().item())
        total_n += len(xb)
    return total_loss / max(total_n, 1), correct / max(total_n, 1)


def checkpoint_path(name: str) -> Path:
    safe = name.replace("/", "_")
    return config.CHECKPOINT_DIR / f"{safe}.pt"


def save_checkpoint(
    name: str,
    model: nn.Module,
    hidden: list[int],
    activation_name: str,
    dropout: float,
    in_dim: int,
) -> Path:
    path = checkpoint_path(name)
    torch.save(
        {
            "name": name,
            "hidden_layers": hidden,
            "activation": activation_name,
            "dropout": dropout,
            "in_dim": in_dim,
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def load_model_from_checkpoint(path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location=device, weights_only=False)
    hidden_act = ACTIVATION_BY_NAME[payload["activation"]]
    model = MLP(
        payload["in_dim"],
        payload["hidden_layers"],
        hidden_act,
        dropout=payload.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def train_one_run(
    name: str,
    hidden: list[int],
    activation_name: str,
    tag: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    in_dim: int,
    return_model: bool = False,
    max_epochs: int | None = None,
    dropout: float | None = None,
    compute_train_metrics: bool = False,
    save_checkpoint_file: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], nn.Module]:
    hidden_act = ACTIVATION_BY_NAME[activation_name]
    drop = config.dropout_for_run(name, hidden) if dropout is None else dropout
    epoch_cap = max_epochs if max_epochs is not None else config.max_epochs_for_run(name)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    model = MLP(in_dim, hidden, hidden_act, dropout=drop).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
    )
    crit = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(config.EARLY_STOP_PATIENCE, config.EARLY_STOP_MIN_DELTA)
    last_epoch = 0

    for epoch in range(1, epoch_cap + 1):
        last_epoch = epoch
        model.train()
        for xb, yb in train_loader:
            if xb.device != device:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        val_loss, val_acc = split_loss_acc(model, val_loader, crit, device, use_amp=use_amp)
        scheduler.step(val_loss)
        if stopper.step(val_loss, val_acc, model):
            break

    stopper.load_best(model)
    if compute_train_metrics:
        train_loss, train_acc = split_loss_acc(model, train_loader, crit, device, use_amp=use_amp)
    else:
        train_loss, train_acc = float("nan"), float("nan")
    val_loss, val_acc = split_loss_acc(model, val_loader, crit, device, use_amp=use_amp)
    test_loss, test_acc = split_loss_acc(model, test_loader, crit, device, use_amp=use_amp)
    elapsed = time.perf_counter() - t0

    if save_checkpoint_file:
        save_checkpoint(name, model, hidden, activation_name, drop, in_dim)

    row: dict[str, Any] = {
        "name": name,
        "tag": tag,
        "hidden_layers": hidden,
        "activation": activation_name,
        "dropout": drop,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "epochs_trained": last_epoch,
        "early_stopping_patience": config.EARLY_STOP_PATIENCE,
        "batch_size": config.BATCH_SIZE,
        "lr": config.LR,
        "weight_decay": config.WEIGHT_DECAY,
        "max_epochs_cap": epoch_cap,
        "best_val_loss": float(stopper.best_loss),
        "best_val_acc": float(stopper.best_acc),
        "train_loss_final": None if train_loss != train_loss else float(train_loss),
        "train_acc_final": None if train_acc != train_acc else float(train_acc),
        "val_loss_final": float(val_loss),
        "val_acc_final": float(val_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "train_seconds": float(elapsed),
    }
    if return_model:
        return row, model
    return row


@torch.no_grad()
def test_predictions(model: nn.Module, test_loader: DataLoader, device: torch.device):
    model.eval()
    use_amp = device.type == "cuda"
    y_true, y_pred = [], []
    for xb, yb in test_loader:
        if xb.device != device:
            xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
        pred = (torch.sigmoid(logits.float()) >= 0.5).long().cpu().numpy()
        y_true.append(yb.cpu().numpy().astype(np.int64))
        y_pred.append(pred)
    return np.concatenate(y_true), np.concatenate(y_pred)
