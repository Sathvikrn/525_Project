"""Shared, model-agnostic training primitives used by centralized training AND FL clients."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch

from src.data.dataset import make_loader
from src.data.missing import random_modality_dropout
from src.evaluation.metrics import compute_metrics, predict_logits
from src.models.base import HARModelPlugin


@dataclass
class TrainConfig:
    optimizer: str = "adam"         # adam | adamw | sgd
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 50            # centralized only
    patience: int = 8               # early stopping on validation Macro-F1 (centralized)
    class_weighted: bool = False    # training-set-derived class weights in CrossEntropy
    modality_dropout: float = 0.0   # robust-variant augmentation; 0 = fair baseline
    grad_clip: float | None = 5.0
    eval_batch_size: int = 512

    def to_dict(self) -> dict:
        return asdict(self)


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def class_weights_from(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_one_epoch(model: HARModelPlugin, loader, optimizer, device, cfg: TrainConfig,
                    class_weights: torch.Tensor | None = None,
                    extra_loss: Callable[[HARModelPlugin], torch.Tensor] | None = None,
                    generator: torch.Generator | None = None) -> dict:
    """One pass over ``loader``. ``extra_loss`` (e.g. FedProx proximal term) is added to the
    model's own ``compute_loss``."""
    model.train()
    tot, tot_extra, n = 0.0, 0.0, 0
    cw = class_weights.to(device) if class_weights is not None else None
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if cfg.modality_dropout > 0:
            xb = random_modality_dropout(xb, cfg.modality_dropout, generator)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = model.compute_loss(logits, yb, xb, cw)
        if extra_loss is not None:
            e = extra_loss(model)
            tot_extra += float(e.detach()) * len(yb)
            loss = loss + e
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        tot += float(loss.detach()) * len(yb)
        n += len(yb)
    return {"loss": tot / max(n, 1), "extra_loss": tot_extra / max(n, 1), "n": n}


def evaluate_arrays(model, x: np.ndarray, y: np.ndarray, device, batch_size: int = 512,
                    detailed: bool = False) -> dict:
    logits = predict_logits(model, x, batch_size, device)
    loss = float(torch.nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y)).item()) if len(y) else float("nan")
    m = compute_metrics(y, logits.argmax(1), detailed=detailed)
    m["loss"] = loss
    return m


@dataclass
class FitResult:
    best_state: dict
    best_epoch: int
    history: list[dict] = field(default_factory=list)
    train_seconds: float = 0.0


def fit_centralized(model: HARModelPlugin, train_x: np.ndarray, train_y: np.ndarray,
                    val_x: np.ndarray, val_y: np.ndarray, cfg: TrainConfig, device, seed: int,
                    log: Callable[[str], None] = print) -> FitResult:
    model.to(device)
    opt = make_optimizer(model, cfg)
    loader = make_loader(train_x, train_y, cfg.batch_size, shuffle=True, seed=seed)
    gen = torch.Generator().manual_seed(seed + 7)
    cw = class_weights_from(train_y, model.num_classes) if cfg.class_weighted else None
    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        te = time.perf_counter()
        tr = train_one_epoch(model, loader, opt, device, cfg, cw, generator=gen)
        va = evaluate_arrays(model, val_x, val_y, device, cfg.eval_batch_size)
        row = {"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"], "val_accuracy": va["accuracy"],
               "val_macro_f1": va["macro_f1"], "epoch_seconds": time.perf_counter() - te}
        history.append(row)
        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad = va["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        log(f"epoch {epoch:3d} loss {tr['loss']:.4f} val_loss {va['loss']:.4f} val_acc {va['accuracy']:.4f} "
            f"val_f1 {va['macro_f1']:.4f}{' *' if improved else ''} ({row['epoch_seconds']:.1f}s)")
        if bad >= cfg.patience:
            log(f"early stopping at epoch {epoch} (best epoch {best_epoch}, val_f1 {best_f1:.4f})")
            break
    model.load_state_dict(best_state)
    return FitResult(best_state=best_state, best_epoch=best_epoch, history=history,
                     train_seconds=time.perf_counter() - t0)
