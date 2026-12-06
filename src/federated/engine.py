"""Generic federated-learning engine (FedAvg / FedProx). One subject = one client.

Works with any registered HARModelPlugin: the engine only uses ``state_dict``,
``compute_loss`` (through the shared ``train_one_epoch``) and ``forward``.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch

from src.data.dataset import make_loader
from src.federated.aggregation import fedavg_aggregate, proximal_term, snapshot_params, state_nbytes
from src.models.base import HARModelPlugin
from src.training.trainer import TrainConfig, class_weights_from, evaluate_arrays, make_optimizer, train_one_epoch


@dataclass
class FLConfig:
    method: str = "fedavg"          # fedavg | fedprox
    rounds: int = 100
    local_epochs: int = 2
    mu: float = 0.0                 # FedProx proximal coefficient (ignored by FedAvg)
    client_fraction: float = 1.0    # fraction of clients sampled per round
    patience_rounds: int = 20       # 0 = run all rounds

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClientData:
    client_id: int
    x: np.ndarray                   # normalised and masked with the client's persistent condition
    y: np.ndarray
    condition: str = "full"

    @property
    def n(self) -> int:
        return len(self.y)


@dataclass
class FLResult:
    best_state: dict
    best_round: int
    history: list[dict] = field(default_factory=list)
    train_seconds: float = 0.0
    bytes_per_model: int = 0


def run_federated(global_model: HARModelPlugin, clients: list[ClientData], val_x: np.ndarray, val_y: np.ndarray,
                  fl: FLConfig, tcfg: TrainConfig, device, seed: int,
                  log: Callable[[str], None] = print) -> FLResult:
    if fl.method not in ("fedavg", "fedprox"):
        raise ValueError(f"unknown FL method {fl.method}")
    if fl.method == "fedprox" and fl.mu <= 0:
        raise ValueError("FedProx requires mu > 0")
    global_model.to(device)
    worker = copy.deepcopy(global_model).to(device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 7)
    loaders = {c.client_id: make_loader(c.x, c.y, tcfg.batch_size, shuffle=True, seed=seed + int(c.client_id))
               for c in clients}
    cws = {c.client_id: class_weights_from(c.y, global_model.num_classes) for c in clients} if tcfg.class_weighted else {}
    n_bytes = state_nbytes(global_model.state_dict())
    history, best_f1, best_round, best_state, bad = [], -1.0, 0, None, 0
    t0 = time.perf_counter()
    for rnd in range(1, fl.rounds + 1):
        tr0 = time.perf_counter()
        k = max(1, int(round(fl.client_fraction * len(clients))))
        selected = sorted(rng.choice(len(clients), size=k, replace=False).tolist()) if k < len(clients) else list(range(len(clients)))
        global_state = copy.deepcopy(global_model.state_dict())
        states, weights, losses, prox_vals = [], [], [], []
        for ci in selected:
            c = clients[ci]
            worker.load_state_dict(global_state)
            opt = make_optimizer(worker, tcfg)
            extra = None
            if fl.method == "fedprox":
                ref = snapshot_params(worker)  # fixed global reference for this client & round
                extra = lambda m, ref=ref: proximal_term(m, ref, fl.mu)  # noqa: E731
            for _ in range(fl.local_epochs):
                r = train_one_epoch(worker, loaders[c.client_id], opt, device, tcfg, cws.get(c.client_id),
                                    extra_loss=extra, generator=gen)
            losses.append(r["loss"])
            prox_vals.append(r["extra_loss"])
            states.append({kk: v.detach().cpu().clone() for kk, v in worker.state_dict().items()})
            weights.append(c.n)
        global_model.load_state_dict(fedavg_aggregate(states, weights))
        va = evaluate_arrays(global_model, val_x, val_y, device, tcfg.eval_batch_size)
        row = {"round": rnd, "n_selected": len(selected),
               "selected_clients": ";".join(str(clients[i].client_id) for i in selected),
               "local_examples": int(sum(weights)), "train_loss": float(np.average(losses, weights=weights)),
               "prox_term": float(np.average(prox_vals, weights=weights)),
               "val_loss": va["loss"], "val_accuracy": va["accuracy"], "val_macro_f1": va["macro_f1"],
               "round_seconds": time.perf_counter() - tr0,
               "comm_bytes": int(2 * n_bytes * len(selected))}
        history.append(row)
        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, best_round, bad = va["macro_f1"], rnd, 0
            best_state = copy.deepcopy(global_model.state_dict())
        else:
            bad += 1
        log(f"round {rnd:3d} clients {len(selected):2d} loss {row['train_loss']:.4f} val_acc {va['accuracy']:.4f} "
            f"val_f1 {va['macro_f1']:.4f}{' *' if improved else ''} ({row['round_seconds']:.1f}s)")
        if fl.patience_rounds and bad >= fl.patience_rounds:
            log(f"stopping early at round {rnd} (best round {best_round})")
            break
    global_model.load_state_dict(best_state)
    return FLResult(best_state=best_state, best_round=best_round, history=history,
                    train_seconds=time.perf_counter() - t0, bytes_per_model=n_bytes)
