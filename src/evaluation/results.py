"""Collect cached run artifacts into tidy tables for the dashboard and reports."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import RUNS_DIR
from src.data.missing import SCENARIO_GROUP, SCENARIO_LABELS
from src.experiments.runs import list_runs
from src.utils import load_json

SPEC_COLS = ["model", "method", "clients", "missingness", "variant"]


def active_train_seconds(run_path: Path, wall_seconds: float | None) -> float | None:
    """Training time without pauses: per-round/epoch times from the history, each capped at 5x the median.

    The wall-clock total counts hours a laptop spent asleep (or suspended) mid-run; those show up as one huge step.
    """
    hist = run_path / "training_history.csv"
    if not hist.exists():
        return wall_seconds
    h = pd.read_csv(hist)
    col = next((c for c in ("round_seconds", "epoch_seconds") if c in h.columns), None)
    if col is None or h[col].dropna().empty:
        return wall_seconds
    s = h[col].dropna().to_numpy(dtype=float)
    return float(np.minimum(s, 5 * np.median(s)).sum())


def collect_results(runs_dir: Path = RUNS_DIR, part: str = "test") -> pd.DataFrame:
    """One row per (run, scenario) with accuracy / macro metrics / drop / retention."""
    runs = list_runs(runs_dir)
    rows = []
    for r in runs.itertuples():
        p = Path(r.path)
        if not (p / "robustness.json").exists():
            continue
        rob = load_json(p / "robustness.json")[part]
        prof = load_json(p / "profile.json") if (p / "profile.json").exists() else {}
        met = load_json(p / "metrics.json")
        secs = active_train_seconds(p, prof.get("train_seconds"))
        for sc, m in rob.items():
            rows.append({"run_id": r.run_id, "model": r.model, "method": r.method, "clients": r.clients,
                         "missingness": r.missingness, "seed": r.seed, "variant": r.variant,
                         "split_hash": r.split_hash, "scenario": sc, "scenario_label": SCENARIO_LABELS[sc],
                         "scenario_group": SCENARIO_GROUP[sc], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                         "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                         "f1_drop": m["f1_drop"], "retention": m["retention"],
                         "subject_f1_mean": m["per_subject_f1"]["mean"], "subject_f1_worst": m["per_subject_f1"]["worst"],
                         "client_holdout_f1_mean": met.get("client_local_holdout_f1", {}).get("mean"),
                         "n_parameters": prof.get("n_parameters"), "train_seconds": secs})
    return pd.DataFrame(rows)


def aggregate_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over seeds for identical configurations (same split, spec except seed, scenario)."""
    if df.empty:
        return df
    keys = ["split_hash", *SPEC_COLS, "scenario", "scenario_label", "scenario_group"]
    g = df.groupby(keys, dropna=False)
    out = g.agg(n_seeds=("seed", "nunique"), seeds=("seed", lambda s: ",".join(map(str, sorted(s)))),
                accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                macro_precision=("macro_precision", "mean"), macro_recall=("macro_recall", "mean"),
                f1_drop=("f1_drop", "mean"), retention=("retention", "mean"), retention_std=("retention", "std"),
                subject_f1_worst=("subject_f1_worst", "mean"),
                client_holdout_f1_mean=("client_holdout_f1_mean", "mean")).reset_index()
    for c in ("accuracy_std", "macro_f1_std", "retention_std"):
        out[c] = out[c].fillna(0.0)
    return out


def fmt_pm(mean: float, std: float, n: int, digits: int = 3) -> str:
    if n is None or n <= 1 or np.isnan(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
