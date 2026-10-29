"""REAL-DATA end-to-end smoke test on a subset of SIDDHA subjects.

raw parquet (subset) -> audit -> alignment -> windowing -> subject split -> train-only
normalisation -> CNN-LSTM centralized (1 epoch) -> FedAvg (2 rounds) -> FedProx (2 rounds,
MIXED clients) -> robustness evaluation -> embeddings -> dashboard artifact loading.

Everything is written under artifacts/smoke/ and never mixed with scientific runs.

    python scripts/smoke_test.py [--model cnn_lstm]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.constants import ARTIFACTS_DIR, NUM_CHANNELS, RAW_PARQUET
from src.data.audit import run_audit
from src.data.dataset import WindowStore, assign_roles
from src.data.missing import SCENARIOS
from src.data.normalization import fit_normalization, save_normalization
from src.data.preprocess import align_and_window
from src.data.raw import download_siddha, read_raw
from src.data.split import make_client_order, make_split
from src.evaluation.results import collect_results
from src.experiments.pipeline import evaluate_run, execute_run
from src.experiments.runs import RunSpec, list_runs, resolve_run
from src.federated.engine import FLConfig
from src.training.trainer import TrainConfig
from src.utils import load_json, save_json

SMOKE = ARTIFACTS_DIR / "smoke"
SUBJECTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]


def check(cond: bool, msg: str, log: list) -> None:
    log.append(("PASS" if cond else "FAIL") + " - " + msg)
    print(log[-1])
    if not cond:
        raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_lstm")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    log: list[str] = []
    if not RAW_PARQUET.exists():
        download_siddha()
    df = read_raw(RAW_PARQUET, SUBJECTS)
    check(sorted(df.subject.unique().tolist()) == SUBJECTS, f"loaded real SIDDHA rows for {len(SUBJECTS)} subjects ({len(df):,} rows)", log)

    s = run_audit(df, SMOKE / "audit")
    check(s["n_subjects"] == len(SUBJECTS) and s["n_activities"] == 18, "audit: subjects and 18 activities", log)
    check(abs(s["effective_sampling_hz"] - 20) < 1e-6, f"audit: effective sampling {s['effective_sampling_hz']:.3f} Hz", log)

    rep = align_and_window(df, SMOKE / "processed", SMOKE / "audit")
    check(rep["array_shape"][1:] == [100, NUM_CHANNELS], f"windows shape {rep['array_shape']}", log)

    meta = pd.read_parquet(SMOKE / "processed" / "windows_meta.parquet")
    split = make_split(meta, n_val=2, n_test=2, expected_train=None)
    order = make_client_order(split)
    save_json(split, SMOKE / "subject_split.json")
    save_json(order, SMOKE / "client_order.json")
    check(not (set(split["train"]) & set(split["val"]) | set(split["train"]) & set(split["test"]) | set(split["val"]) & set(split["test"])),
          f"split without leakage: train={split['train']} val={split['val']} test={split['test']}", log)

    roles = assign_roles(meta, split)
    X = np.load(SMOKE / "processed" / "windows_X.npy", mmap_mode="r")
    norm = fit_normalization(X, meta.subject_id.to_numpy(), split["train"], window_mask=(roles == "train"))
    save_normalization(norm, SMOKE / "normalization.json")
    check(set(norm["fitted_subjects"]) <= set(split["train"]), "normalisation fitted on training subjects only", log)

    store = WindowStore(SMOKE / "processed", SMOKE / "subject_split.json", SMOKE / "normalization.json")
    runs_dir = SMOKE / "runs"
    tcfg = TrainConfig(max_epochs=1, patience=1)
    n_cl = min(4, len(split["train"]))
    specs = [
        (RunSpec(args.model, "centralized", len(split["train"]), "full", 42), None),
        (RunSpec(args.model, "fedavg", n_cl, "full", 42), FLConfig("fedavg", rounds=2, local_epochs=1)),
        (RunSpec(args.model, "fedprox", n_cl, "mixed", 42), FLConfig("fedprox", rounds=2, local_epochs=1, mu=0.01)),
    ]
    for spec, fl in specs:
        path = execute_run(spec, tcfg, fl, store=store, client_order=order, runs_dir=runs_dir, smoke=True)
        check(resolve_run(spec, runs_dir) == path, f"{spec.method}: trained + exact run resolves ({spec.run_id})", log)
        rob = load_json(path / "robustness.json")
        check(len(rob["test"]) == len(SCENARIOS), f"{spec.method}: robustness for {len(SCENARIOS)} scenarios, test F1(full)={rob['test']['full']['macro_f1']:.3f}", log)
    # re-evaluation from disk (checkpoint load path)
    evaluate_run(runs_dir / specs[0][0].run_id, store)
    assign = load_json(runs_dir / specs[2][0].run_id / "client_assignment.json")
    check(assign["conditions"] == {str(c): order["mixed_assignment"][str(c)] for c in order["order"][:n_cl]},
          "MIXED client conditions persisted and match the frozen assignment", log)
    other = RunSpec(args.model, "fedavg", n_cl + 1, "full", 42)
    check(resolve_run(other, runs_dir) is None, "different client count does not resolve to another run", log)

    from scripts.compute_embeddings import compute
    emb = compute(runs_dir / specs[0][0].run_id, store, use_umap=False)
    if emb is not None:
        emb.to_parquet(runs_dir / specs[0][0].run_id / "embeddings.parquet", index=False)
    check(emb is None or len(emb) > 0, "embedding extraction", log)

    runs = list_runs(runs_dir)
    res = collect_results(runs_dir)
    check(len(runs) == 3 and len(res) == 3 * len(SCENARIOS), f"dashboard loaders: {len(runs)} runs, {len(res)} result rows", log)

    save_json({"subjects": SUBJECTS, "split": {k: split[k] for k in ("train", "val", "test")}, "checks": log,
               "seconds": time.perf_counter() - t0,
               "note": "Smoke runs (1 epoch / 2 rounds on a subject subset) verify the software path only; "
                       "they are NOT scientific results."}, SMOKE / "smoke_report.json")
    print(f"SMOKE TEST PASSED in {time.perf_counter() - t0:.0f}s -> {SMOKE / 'smoke_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
