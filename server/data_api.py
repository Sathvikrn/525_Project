"""Read-only data endpoints for the Comparison / What-if / Advanced sections.

Everything is read from the cached artifacts produced by the offline CLIs (artifacts/runs/...),
exactly as the legacy Streamlit dashboard did. Nothing here trains a model.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.constants import (CHANNELS, CLIENT_COUNTS, EXPECTED_MODEL_SLOTS, IDX_TO_NAME, MODALITIES, MODALITY_NAMES,
                           RUNS_DIR, SAMPLING_HZ, WINDOW_LEN)
from src.data.missing import SCENARIO_LABELS, SCENARIOS, channel_mask
from src.data.normalization import normalize
from src.evaluation.results import active_train_seconds, aggregate_seeds, collect_results
from src.experiments.runs import METHODS, RunSpec, list_runs
from src.models.registry import discover, plugin_status
from src.utils import load_json
from src.visualization.theme import model_color

router = APIRouter(prefix="/api")
_lock = threading.Lock()

# Naming convention for FL robustness experiments the What-if pages switch to automatically once trained
# (variant tag of the run id, see CONTENT_GUIDE.md):  "dropout<pct>" (e.g. dropout30) and "badclients<k>".
FL_WHATIF_PREFIXES = {"client_dropout": "dropout", "bad_clients": "badclients"}


def runs_dir() -> Path:
    return Path(os.environ.get("HAR_RUNS_DIR", RUNS_DIR))


def _clean(v: Any) -> Any:
    """JSON-safe conversion of numpy / pandas values (NaN -> None)."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if np.isnan(f) or np.isinf(f) else f
    if isinstance(v, np.bool_):
        return bool(v)
    return v


# ---------------------------------------------------------------- cached loaders
@lru_cache(maxsize=1)
def store():
    from src.data.dataset import WindowStore
    try:
        return WindowStore()
    except FileNotFoundError:
        return None


@lru_cache(maxsize=24)
def _model(run_path: str, mtime: float):
    from src.experiments.pipeline import load_checkpoint
    torch.set_num_threads(2)
    model, _ = load_checkpoint(Path(run_path), "cpu")
    model.eval()
    return model


def _run_path(run_id: str) -> Path:
    if "/" in run_id or "\\" in run_id or ".." in run_id:
        raise HTTPException(400, "invalid run id")
    p = runs_dir() / run_id
    if not (p / "config.json").exists():
        raise HTTPException(404, f"run '{run_id}' not found")
    return p


def _model_names() -> dict[str, str]:
    names = dict(EXPECTED_MODEL_SLOTS)
    names.update({m: i.display_name for m, i in discover().items()})
    return names


# ---------------------------------------------------------------- endpoints
@router.get("/constants")
def constants() -> dict:
    return {"channels": CHANNELS, "modalities": {k: {"label": MODALITY_NAMES[k], "channels": v}
                                                for k, v in MODALITIES.items()},
            "activities": IDX_TO_NAME, "client_counts": CLIENT_COUNTS, "sampling_hz": SAMPLING_HZ,
            "window_len": WINDOW_LEN, "scenarios": [{"id": s, "label": SCENARIO_LABELS[s]} for s in SCENARIOS],
            "methods": list(METHODS)}


@router.get("/models")
def models() -> list[dict]:
    out = []
    for i, p in enumerate(plugin_status()):
        cls = p.cls
        out.append({"id": p.model_id, "name": p.display_name, "status": p.status, "error": p.error,
                    "folder": Path(p.folder).name, "n_parameters": p.n_parameters, "extras": p.extras,
                    "color": model_color(p.model_id, i),
                    "description": getattr(cls, "DESCRIPTION", "") if cls else "",
                    "author": getattr(cls, "AUTHOR", "") if cls else "",
                    "hparams": _clean(dict(cls.DEFAULT_HPARAMS)) if cls else {},
                    "training": _clean(dict(cls.DEFAULT_TRAINING)) if cls else {}})
    return out


def _profile(run_path: Path) -> dict | None:
    """profile.json with training time recomputed without pauses (laptop sleep inflates the wall-clock total)."""
    f = run_path / "profile.json"
    if not f.exists():
        return None
    prof = load_json(f)
    if prof.get("train_seconds") is not None:
        prof["train_seconds"] = active_train_seconds(run_path, prof["train_seconds"])
    return prof


@router.get("/runs")
def runs() -> list[dict]:
    df = list_runs(runs_dir())
    out = []
    for r in df.itertuples():
        out.append(_clean({"run_id": r.run_id, "model": r.model, "method": r.method, "clients": r.clients,
                           "missingness": r.missingness, "seed": r.seed, "variant": r.variant,
                           "has_robustness": r.has_robustness, "has_embeddings": r.has_embeddings,
                           "profile": _profile(Path(r.path))}))
    return out


def _runs_key() -> tuple:
    """Fingerprint of every evaluated run (name + results-file time), so caches refresh when a run lands."""
    out = []
    for d in sorted(runs_dir().iterdir()) if runs_dir().exists() else []:
        f = d / "robustness.json"
        out.append((d.name, f.stat().st_mtime_ns if f.exists() else 0))
    return tuple(out)


_RESULTS: dict = {"key": None, "val": None}


@router.get("/results")
def results() -> dict:
    """Seed-aggregated test metrics for every (configuration, sensor scenario). Cached until a run changes."""
    key = _runs_key()
    if _RESULTS["key"] != key:
        _RESULTS["val"] = _results()
        _RESULTS["key"] = key
    return _RESULTS["val"]


def _results() -> dict:
    df = collect_results(runs_dir(), "test")
    if df.empty:
        return {"rows": [], "split_hash": None}
    split = df.split_hash.mode().iloc[0]
    df = df[df.split_hash == split]
    agg = aggregate_seeds(df)
    prof = df.groupby(["model", "method", "clients", "missingness", "variant"]).agg(
        n_parameters=("n_parameters", "first"), train_seconds=("train_seconds", "mean")).reset_index()
    agg = agg.merge(prof, on=["model", "method", "clients", "missingness", "variant"], how="left")
    return {"rows": _clean(agg.drop(columns=["split_hash"]).to_dict("records")), "split_hash": split}


@router.get("/runs/{run_id}/history")
def history(run_id: str) -> dict:
    p = _run_path(run_id) / "training_history.csv"
    if not p.exists():
        raise HTTPException(404, "no training history")
    df = pd.read_csv(p)
    return {"columns": list(df.columns), "rows": _clean(df.to_dict("records"))}


@router.get("/runs/{run_id}/metrics")
def metrics(run_id: str) -> dict:
    p = _run_path(run_id)
    m = load_json(p / "metrics.json")
    rob = load_json(p / "robustness.json") if (p / "robustness.json").exists() else None
    prof = _profile(p)
    t = m["test"]
    return _clean({"test": {k: t[k] for k in ("accuracy", "macro_f1", "per_class", "confusion_matrix")},
                   "robustness": {s: {k: v[k] for k in ("accuracy", "macro_f1", "retention")}
                                  for s, v in rob["test"].items()} if rob else None,
                   "profile": prof})


@router.get("/windows")
def windows() -> dict:
    """Index of validation/test windows (never seen in training): subject -> activity -> [window index]."""
    s = store()
    if s is None:
        raise HTTPException(503, "processed windows not found; run scripts/preprocess.py --download")
    meta = s.meta
    out = []
    for part in ("val", "test"):
        for subj in sorted(s.split[part]):
            rows = meta[meta.subject_id == subj]
            acts = {IDX_TO_NAME[int(a)]: rows.index[rows.activity_idx == a].tolist()
                    for a in sorted(rows.activity_idx.unique())}
            out.append({"subject": int(subj), "split": part, "activities": acts})
    return _clean({"subjects": out})


@router.get("/windows/{idx}")
def window(idx: int) -> dict:
    s = store()
    if s is None:
        raise HTTPException(503, "processed windows not found")
    if not 0 <= idx < len(s.meta):
        raise HTTPException(404, "window index out of range")
    raw = s.raw([idx])[0]
    m = s.meta.iloc[idx]
    return _clean({"idx": idx, "subject": int(m.subject_id), "activity": m.activity_name,
                   "activity_idx": int(m.activity_idx), "raw": raw.T, "normalized": normalize(raw, s.norm).T,
                   "channels": CHANNELS})


class InferRequest(BaseModel):
    run_id: str
    idx: int
    available: list[str] = Field(default_factory=lambda: list(MODALITIES))
    payload: bool = False


@router.post("/infer")
def infer(req: InferRequest) -> dict:
    s = store()
    if s is None:
        raise HTTPException(503, "processed windows not found")
    p = _run_path(req.run_id)
    try:
        channel_mask(req.available)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not 0 <= req.idx < len(s.meta):
        raise HTTPException(404, "window index out of range")
    # Same request again (e.g. toggling a sensor back on) is answered from memory.
    return _infer_cached(str(p), (p / "checkpoint.pt").stat().st_mtime, req.idx, tuple(sorted(req.available)), req.payload)


@lru_cache(maxsize=512)
def _infer_cached(run_path: str, mtime: float, idx: int, available: tuple, payload: bool) -> dict:
    s = store()
    mask = channel_mask(available)
    raw = s.raw([idx])
    x = torch.from_numpy(normalize(raw, s.norm) * mask).float()
    with _lock:
        model = _model(run_path, mtime)
        with torch.no_grad():
            probs = model.predict_proba(x)[0].numpy()
        pl = model.visualization_payload(x) if payload else None
    return _clean({"probs": probs, "pred": int(probs.argmax()), "true": int(s.y[idx]),
                   "activities": IDX_TO_NAME, "payload": pl})


def warm_up() -> None:
    """Load the data and the seed-42 model of every architecture before the first visitor needs them."""
    s = store()
    if s is None:
        return
    for r in list_runs(runs_dir()).itertuples():
        if r.seed == 42 and r.variant == "standard" and r.missingness == "full":
            try:
                _infer_cached(str(r.path), (Path(r.path) / "checkpoint.pt").stat().st_mtime, 2983,
                              ("watch_acc", "watch_gyro"), False)
            except Exception:  # noqa: BLE001 - warm-up is best effort
                pass


@router.get("/runs/{run_id}/embeddings")
def embeddings(run_id: str, max_points: int = 1500) -> dict:
    p = _run_path(run_id) / "embeddings.parquet"
    if not p.exists():
        raise HTTPException(404, f"no embeddings; run: python scripts/compute_embeddings.py --run-id {run_id}")
    df = pd.read_parquet(p)
    keep = [c for c in ("pca_1", "pca_2", "umap_1", "umap_2", "activity", "subject_id", "scenario_label", "correct")
            if c in df]
    df = df[keep]
    if len(df) > max_points:
        df = df.sample(max_points, random_state=0)
    return {"columns": keep, "rows": _clean(df.to_dict("records"))}


@router.get("/fl-whatif")
def fl_whatif() -> dict:
    """Real FL robustness runs for the What-if pages, found by variant naming convention."""
    df = list_runs(runs_dir())
    out: dict[str, list] = {k: [] for k in FL_WHATIF_PREFIXES}
    for k, prefix in FL_WHATIF_PREFIXES.items():
        sel = df[df.method.isin(["fedavg", "fedprox"]) & df.variant.str.startswith(prefix)]
        for r in sel.itertuples():
            h = Path(r.path) / "training_history.csv"
            out[k].append(_clean({"run_id": r.run_id, "model": r.model, "method": r.method, "variant": r.variant,
                                  "level": r.variant.removeprefix(prefix),
                                  "history": pd.read_csv(h).to_dict("records") if h.exists() else []}))
    return out


# ---------------------------------------------------------------- Advanced: command builder
class CommandRequest(BaseModel):
    model: str
    method: str = "centralized"
    clients: int = 35
    missingness: str = "full"
    seed: int = 42
    hparams: dict[str, Any] = Field(default_factory=dict)
    lr: float | None = None
    batch_size: int | None = None
    optimizer: str | None = None
    weight_decay: float | None = None
    epochs: int | None = None
    patience: int | None = None
    rounds: int | None = None
    local_epochs: int | None = None
    mu: float | None = None
    client_fraction: float | None = None
    modality_dropout: float | None = None


@router.get("/training-defaults/{model_id}")
def training_defaults(model_id: str) -> dict:
    """Effective defaults: configs/default.yaml < plug-in DEFAULT_TRAINING (same precedence as the CLI)."""
    import yaml
    from src.constants import CONFIG_DIR
    with open(CONFIG_DIR / "default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    reg = discover()
    plugin_t = dict(reg[model_id].cls.DEFAULT_TRAINING) if model_id in reg else {}
    return {"training": {**cfg["training"], **plugin_t}, "federated": dict(cfg["federated"])}


def _hp_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_hp_value(x) for x in v) + "]"
    return str(v)


@router.post("/command")
def command(req: CommandRequest) -> dict:
    try:
        RunSpec(model=req.model, method=req.method, clients=req.clients, missingness=req.missingness, seed=req.seed)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    reg = discover()
    defaults = dict(reg[req.model].cls.DEFAULT_HPARAMS) if req.model in reg else {}
    unknown = set(req.hparams) - set(defaults) if defaults else set()
    if unknown:
        raise HTTPException(400, f"unknown hyper-parameters {sorted(unknown)}")
    changed = {k: v for k, v in req.hparams.items() if defaults.get(k) != v}
    script = "train_centralized.py" if req.method == "centralized" else "train_federated.py"
    parts = ["python", script, "--model", req.model]
    if req.method != "centralized":
        parts += ["--method", req.method]
    parts += ["--clients", str(req.clients), "--client-missingness", req.missingness, "--seed", str(req.seed)]
    flags = [("--lr", req.lr), ("--batch-size", req.batch_size), ("--optimizer", req.optimizer),
             ("--weight-decay", req.weight_decay), ("--modality-dropout", req.modality_dropout)]
    if req.method == "centralized":
        flags += [("--epochs", req.epochs), ("--patience", req.patience)]
    else:
        flags += [("--rounds", req.rounds), ("--local-epochs", req.local_epochs),
                  ("--client-fraction", req.client_fraction)]
        if req.method == "fedprox":
            flags += [("--mu", req.mu if req.mu is not None else 0.01)]
    d = training_defaults(req.model)
    default_of = {"--lr": d["training"]["lr"], "--batch-size": d["training"]["batch_size"],
                  "--optimizer": d["training"]["optimizer"], "--weight-decay": d["training"]["weight_decay"],
                  "--modality-dropout": d["training"]["modality_dropout"], "--epochs": d["training"]["max_epochs"],
                  "--patience": d["training"]["patience"], "--rounds": d["federated"]["rounds"],
                  "--local-epochs": d["federated"]["local_epochs"],
                  "--client-fraction": d["federated"]["client_fraction"], "--mu": d["federated"]["mu"]}
    used = [(flag, val) for flag, val in flags
            if val is not None and val != "" and (flag == "--mu" or val != default_of.get(flag))]
    for flag, val in used:
        parts += [flag, str(val)]
    # Mirror src/experiments/launch.py so the predicted run id is exact. Training-setting overrides do not
    # change the auto-derived variant, so they get an explicit --variant tag to avoid colliding with (and
    # being skipped as) the standard run.
    variant = "standard"
    if req.modality_dropout:
        variant = f"moddrop{req.modality_dropout:g}"
    overrides = {f: v for f, v in used if f != "--modality-dropout"
                 and not (f == "--mu" and (req.mu is None or req.mu == default_of["--mu"]))}
    explicit_variant = None
    if overrides:
        explicit_variant = "custom" + hashlib.sha1(json.dumps(overrides, sort_keys=True).encode()).hexdigest()[:6]
        if changed:
            explicit_variant += "-hp" + hashlib.sha1(json.dumps(changed, sort_keys=True).encode()).hexdigest()[:6]
        variant = explicit_variant
        parts += ["--variant", explicit_variant]
    elif changed:
        tag = "hp" + hashlib.sha1(json.dumps(changed, sort_keys=True).encode()).hexdigest()[:6]
        variant = tag if variant == "standard" else f"{variant}-{tag}"
    if changed:
        parts += ["--hp", *[f"{k}={_hp_value(v)}" for k, v in changed.items()]]
    run_id = RunSpec(model=req.model, method=req.method, clients=req.clients, missingness=req.missingness,
                     seed=req.seed, variant=variant).run_id
    cmd = " ".join(shlex.quote(p) for p in parts)
    return {"command": cmd, "run_id": run_id, "variant": variant,
            "evaluate": f"python evaluate_robustness.py --run-id {run_id}",
            "changed_hparams": changed, "already_trained": (runs_dir() / run_id / "checkpoint.pt").exists()}
