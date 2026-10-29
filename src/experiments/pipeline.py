"""End-to-end run orchestration shared by every CLI: data -> train (centralized or FL) ->
checkpoint -> evaluation -> robustness -> profile. Architecture choice only changes the model."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from src.constants import NUM_CHANNELS, RUNS_DIR, WINDOW_LEN
from src.data.dataset import WindowStore
from src.data.missing import SCENARIOS, scenario_mask
from src.data.split import client_conditions, load_client_order, select_clients
from src.evaluation.metrics import compute_metrics, per_group_f1, predict_logits
from src.experiments.runs import RunSpec, run_dir
from src.federated.engine import ClientData, FLConfig, run_federated
from src.models.base import count_parameters
from src.models.registry import build_model, get_plugin
from src.training.trainer import TrainConfig, fit_centralized
from src.utils import get_device, load_json, save_json, set_seed


def variant_name(tcfg: TrainConfig) -> str:
    parts = []
    if tcfg.class_weighted:
        parts.append("cw")
    if tcfg.modality_dropout > 0:
        parts.append(f"moddrop{tcfg.modality_dropout:g}")
    return "-".join(parts) or "standard"


def _hash_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def build_client_data(store: WindowStore, clients: list[int], conditions: dict[int, str]) -> list[ClientData]:
    out = []
    for c in clients:
        idx = store.indices([c], roles=("train",))
        b = store.get(idx, scenario=conditions[c])
        out.append(ClientData(client_id=int(c), x=b.x, y=b.y, condition=conditions[c]))
    return out


def execute_run(spec: RunSpec, tcfg: TrainConfig, fl: FLConfig | None = None, hparams: dict | None = None,
                store: WindowStore | None = None, client_order: dict | None = None,
                runs_dir: Path = RUNS_DIR, device: str = "auto", smoke: bool = False,
                log: Callable[[str], None] = print) -> Path:
    dev = get_device(device)
    store = store or WindowStore()
    client_order = client_order or load_client_order()
    set_seed(spec.seed)
    plugin = get_plugin(spec.model)
    hp = {**plugin.DEFAULT_HPARAMS, **(hparams or {})}
    model = build_model(spec.model, hp)

    clients = select_clients(spec.clients, client_order)
    conditions = client_conditions(clients, spec.missingness, client_order)
    cdata = build_client_data(store, clients, conditions)
    val = store.get(store.split_indices("val"), "full")
    out = run_dir(spec, runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    log(f"[run] {spec.run_id}: {count_parameters(model):,} params, {sum(c.n for c in cdata):,} train windows "
        f"from {len(cdata)} subjects, device={dev}")

    if spec.method == "centralized":
        x = np.concatenate([c.x for c in cdata])
        y = np.concatenate([c.y for c in cdata])
        res = fit_centralized(model, x, y, val.x, val.y, tcfg, dev, spec.seed, log)
        best = {"best_epoch": res.best_epoch}
        extra = {}
    else:
        fl = fl or FLConfig(method=spec.method)
        if fl.method != spec.method:
            raise ValueError("FLConfig.method must match spec.method")
        res = run_federated(model, cdata, val.x, val.y, fl, tcfg, dev, spec.seed, log)
        best = {"best_round": res.best_round}
        extra = {"bytes_per_model": res.bytes_per_model,
                 "total_comm_bytes": int(sum(h["comm_bytes"] for h in res.history))}

    torch.save({"model_id": spec.model, "hparams": hp, "state_dict": res.best_state, "run_id": spec.run_id, **best},
               out / "checkpoint.pt")
    pd.DataFrame(res.history).to_csv(out / "training_history.csv", index=False)
    save_json({"clients": clients, "client_order_seed": client_order.get("seed"),
               "conditions": {str(c): conditions[c] for c in clients},
               "train_windows": {str(c.client_id): c.n for c in cdata},
               "missingness": spec.missingness}, out / "client_assignment.json")
    config = {
        "spec": spec.to_dict(), "run_id": spec.run_id, "smoke": smoke,
        "model": {"model_id": spec.model, "display_name": plugin.DISPLAY_NAME, "hparams": hp},
        "training": tcfg.to_dict(), "federated": fl.to_dict() if spec.method != "centralized" else None,
        "data": {"window_len": WINDOW_LEN, "channels": NUM_CHANNELS, "split": store.split,
                 "split_hash": _hash_json({k: store.split[k] for k in ("train", "val", "test")}),
                 "normalization_hash": _hash_json(store.norm), "processed_dir": str(store.dir),
                 "model_selection": "best validation Macro-F1 (full sensors); test never used for selection"},
        "result": {**best, "train_seconds": res.train_seconds, **extra},
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "device": str(dev),
                        "threads": torch.get_num_threads()},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(config, out / "config.json")
    evaluate_run(out, store, device=device, log=log)
    return out


def load_checkpoint(path: Path, device="cpu"):
    ck = torch.load(Path(path) / "checkpoint.pt", map_location=device, weights_only=False)
    model = build_model(ck["model_id"], ck["hparams"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def _latency(model, device, reps: int = 30) -> dict:
    x1 = torch.zeros(1, WINDOW_LEN, NUM_CHANNELS, device=device)
    xb = torch.zeros(256, WINDOW_LEN, NUM_CHANNELS, device=device)
    with torch.no_grad():
        for _ in range(3):
            model(x1)
        t = []
        for _ in range(reps):
            s = time.perf_counter()
            model(x1)
            t.append(time.perf_counter() - s)
        s = time.perf_counter()
        for _ in range(3):
            model(xb)
        tb = (time.perf_counter() - s) / 3
    return {"latency_ms_batch1_median": 1000 * float(np.median(t)), "throughput_windows_per_s_batch256": 256 / tb}


def evaluate_run(path: Path, store: WindowStore | None = None, device: str = "auto",
                 log: Callable[[str], None] = print) -> dict:
    """(Re)compute metrics.json, robustness.json and profile.json for a trained run."""
    path = Path(path)
    dev = get_device(device)
    store = store or WindowStore()
    cfg = load_json(path / "config.json")
    model, ck = load_checkpoint(path, dev)

    rob: dict[str, dict] = {}
    metrics: dict = {"run_id": cfg["run_id"], **{k: v for k, v in ck.items() if k.startswith("best_")}}
    for part in ("val", "test"):
        idx = store.split_indices(part)
        base = store.get(idx, scenario=None)
        subj = base.meta.subject_id.to_numpy()
        rob[part] = {}
        for sc in SCENARIOS:
            x = base.x * scenario_mask(sc)
            pred = predict_logits(model, x, 512, dev).argmax(1)
            m = compute_metrics(base.y, pred, detailed=True)
            m["per_subject_f1"] = per_group_f1(base.y, pred, subj)
            rob[part][sc] = m
            if sc == "full":
                metrics[part] = m
        f_full = rob[part]["full"]["macro_f1"]
        for sc, m in rob[part].items():
            m["f1_drop"] = f_full - m["macro_f1"]
            m["retention"] = m["macro_f1"] / f_full if f_full > 0 else float("nan")

    # per-client local holdout (participating clients, each under its own persistent condition)
    assign = load_json(path / "client_assignment.json")
    hold = {}
    for c in assign["clients"]:
        idx = store.indices([c], roles=("local_holdout",))
        if len(idx) == 0:
            continue
        b = store.get(idx, scenario=assign["conditions"][str(c)])
        pred = predict_logits(model, b.x, 512, dev).argmax(1)
        hold[c] = compute_metrics(b.y, pred, detailed=False)["macro_f1"]
    if hold:
        arr = np.array(list(hold.values()))
        metrics["client_local_holdout_f1"] = {"per_client": {str(k): v for k, v in hold.items()},
                                              "mean": float(arr.mean()), "std": float(arr.std()),
                                              "worst": float(arr.min()),
                                              "worst_client": int(min(hold, key=hold.get))}

    save_json(metrics, path / "metrics.json")
    save_json({"scenarios": list(SCENARIOS), **rob}, path / "robustness.json")
    profile = {"n_parameters": count_parameters(model),
               "checkpoint_bytes": (path / "checkpoint.pt").stat().st_size,
               "train_seconds": cfg["result"]["train_seconds"], **_latency(model, dev)}
    save_json(profile, path / "profile.json")
    t = rob["test"]
    log(f"[eval] {cfg['run_id']}: test acc {t['full']['accuracy']:.4f} F1 {t['full']['macro_f1']:.4f} | "
        + " ".join(f"{k}={v['macro_f1']:.3f}" for k, v in t.items() if k != "full"))
    return metrics
