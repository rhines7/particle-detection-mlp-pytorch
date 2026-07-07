"""PyTorch MLP training with validation early stopping."""

from __future__ import annotations

import copy
import time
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
    def __init__(self, in_dim: int, hidden: list[int], hidden_act: type[nn.Module]):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(hidden_act())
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
        self.bad_epochs = 0
        self.best_state: dict | None = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss + self.min_delta < self.best_loss:
            self.best_loss = val_loss
            self.bad_epochs = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def load_best(self, model: nn.Module) -> None:
        if self.best_state is None:
            raise RuntimeError("No best state stored.")
        model.load_state_dict(self.best_state)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).float()),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).float()),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).float()),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def split_loss_acc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    correct = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * len(xb)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += int((preds == yb).sum().item())
        total_n += len(xb)
    return total_loss / max(total_n, 1), correct / max(total_n, 1)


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
) -> dict[str, Any] | tuple[dict[str, Any], nn.Module]:
    hidden_act = ACTIVATION_BY_NAME[activation_name]
    t0 = time.perf_counter()
    model = MLP(in_dim, hidden, hidden_act).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    crit = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(config.EARLY_STOP_PATIENCE, config.EARLY_STOP_MIN_DELTA)
    last_epoch = 0

    for epoch in range(1, config.MAX_EPOCHS + 1):
        last_epoch = epoch
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        val_loss, _ = split_loss_acc(model, val_loader, crit, device)
        if stopper.step(val_loss, model):
            break

    stopper.load_best(model)
    train_loss, train_acc = split_loss_acc(model, train_loader, crit, device)
    val_loss, val_acc = split_loss_acc(model, val_loader, crit, device)
    test_loss, test_acc = split_loss_acc(model, test_loader, crit, device)
    elapsed = time.perf_counter() - t0

    row: dict[str, Any] = {
        "name": name,
        "tag": tag,
        "hidden_layers": hidden,
        "activation": activation_name,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "epochs_trained": last_epoch,
        "early_stopping_patience": config.EARLY_STOP_PATIENCE,
        "batch_size": config.BATCH_SIZE,
        "lr": config.LR,
        "weight_decay": config.WEIGHT_DECAY,
        "max_epochs_cap": config.MAX_EPOCHS,
        "best_val_loss": float(stopper.best_loss),
        "train_loss_final": float(train_loss),
        "train_acc_final": float(train_acc),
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
    y_true, y_pred = [], []
    for xb, yb in test_loader:
        xb = xb.to(device)
        logits = model(xb)
        pred = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
        y_true.append(yb.numpy().astype(np.int64))
        y_pred.append(pred)
    return np.concatenate(y_true), np.concatenate(y_pred)
