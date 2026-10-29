"""Shared dashboard state: cached loaders and the exact-run selector."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.constants import AUDIT_DIR, CLIENT_COUNTS, EXPECTED_MODEL_SLOTS, RUNS_DIR
from src.data.dataset import WindowStore
from src.experiments.pipeline import load_checkpoint
from src.experiments.runs import RunSpec, list_runs, resolve_run, training_command
from src.models.registry import discover
from src.utils import load_json

# The dashboard reads scientific runs from artifacts/runs; HAR_RUNS_DIR lets tests point it elsewhere.
def dash_runs_dir() -> Path:
    return Path(os.environ.get("HAR_RUNS_DIR", RUNS_DIR))

METHOD_LABELS = {"centralized": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx"}
MISSINGNESS_LABELS = {"full": "FULL - every client has all sensors",
                      "mixed": "MIXED - clients persistently lack different sensors"}


@st.cache_resource(show_spinner="Loading SIDDHA windows ...")
def get_store() -> WindowStore | None:
    try:
        return WindowStore()
    except FileNotFoundError:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _runs(runs_dir: str) -> pd.DataFrame:
    return list_runs(Path(runs_dir))


def get_runs() -> pd.DataFrame:
    return _runs(str(dash_runs_dir()))


@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float):
    return load_json(path)


def run_json(run_path: Path, name: str):
    p = Path(run_path) / name
    return read_json(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading checkpoint ...")
def get_model(run_path: str, mtime: float):
    torch.set_num_threads(2)
    model, ck = load_checkpoint(Path(run_path), "cpu")
    return model


def model_display_names() -> dict[str, str]:
    reg = discover()
    names = dict(EXPECTED_MODEL_SLOTS)
    names.update({m: i.display_name for m, i in reg.items()})
    return names


def audit_summary() -> dict | None:
    p = AUDIT_DIR / "data_audit.json"
    return load_json(p) if p.exists() else None


def run_selector(key: str, methods: tuple[str, ...] = ("centralized", "fedavg", "fedprox"),
                 default_method: str | None = None) -> tuple[RunSpec, Path | None]:
    """Widgets for an exact configuration. Every option set is the space of *possible*
    configurations; the result is either the exact matching run or None (never a fallback)."""
    runs = get_runs()
    names = model_display_names()
    installed = set(discover())
    model_opts = sorted(installed | set(runs.model.unique()))
    if not model_opts:
        model_opts = ["cnn_lstm"]
    c = st.columns([1.2, 1, 1, 1.6, 0.8, 1.1])
    model = c[0].selectbox("Model", model_opts, format_func=lambda m: names.get(m, m), key=f"{key}_model")
    mi = methods.index(default_method) if default_method in methods else 0
    method = c[1].selectbox("Training method", methods, index=mi, format_func=METHOD_LABELS.get, key=f"{key}_method")
    clients = c[2].selectbox("Clients / subjects", CLIENT_COUNTS, index=len(CLIENT_COUNTS) - 1,
                             key=f"{key}_clients",
                             help="Number of training subjects. In FL each subject is one client.")
    miss = c[3].selectbox("FL-training sensor setup", ["full", "mixed"], format_func=MISSINGNESS_LABELS.get,
                          key=f"{key}_miss",
                          help="Which sensors each training client had DURING TRAINING (persistent per client).")
    seeds = sorted(set(runs.seed.astype(int).tolist()) | {42})
    seed = c[4].selectbox("Seed", seeds, key=f"{key}_seed")
    variants = ["standard"] + sorted(v for v in runs.variant.unique() if v != "standard")
    variant = c[5].selectbox("Variant", variants, key=f"{key}_variant",
                             format_func=lambda v: "standard (fair baseline)" if v == "standard" else v,
                             help="Non-standard variants (e.g. modality dropout) are extensions, "
                                  "excluded from the fair architecture comparison.")
    spec = RunSpec(model=model, method=method, clients=int(clients), missingness=miss, seed=int(seed), variant=variant)
    return spec, resolve_run(spec, dash_runs_dir())


def missing_run_notice(spec: RunSpec) -> None:
    st.warning(f"**This exact configuration has not been trained:** `{spec.run_id}`  \n"
               "No other run is substituted. Train it offline with:")
    st.code(training_command(spec, rounds=30, local_epochs=2), language="bash")
    runs = get_runs()
    same = runs[(runs.model == spec.model) & (runs.method == spec.method)]
    if len(same):
        st.caption("Available configurations for this model and method: "
                   + ", ".join(f"{r.clients} clients / {r.missingness} / seed {r.seed}"
                               + ("" if r.variant == "standard" else f" / {r.variant}")
                               for r in same.sort_values(["clients", "missingness", "seed"]).itertuples()))


def no_data_notice() -> None:
    st.error("Processed SIDDHA windows not found. Run `python scripts/preprocess.py --download` first.")


def pct(x: float | None) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"
