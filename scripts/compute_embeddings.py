"""Extract learned representations (classifier input) for locomotion windows of the TEST
subjects under several sensor conditions and project them with PCA and UMAP.

    python scripts/compute_embeddings.py --run-id cnn_lstm__centralized__clients_35__full__seed_42

Writes artifacts/runs/<run_id>/embeddings.parquet. These are learned motion signatures, not
clinical gait measurements.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.constants import ACTIVITY_TO_IDX, RUNS_DIR
from src.data.dataset import WindowStore
from src.data.missing import SCENARIO_LABELS
from src.experiments.pipeline import load_checkpoint

DEFAULT_ACTIVITIES = ["A", "B", "C"]  # walking, jogging, stairs
DEFAULT_SCENARIOS = ["full", "watch_acc_missing", "watch_gyro_missing"]


def compute(run_path: Path, store: WindowStore, activities=DEFAULT_ACTIVITIES, scenarios=DEFAULT_SCENARIOS,
            use_umap: bool = True) -> pd.DataFrame | None:
    model, _ = load_checkpoint(run_path, "cpu")
    idx = store.indices(store.split["test"])
    idx = idx[np.isin(store.y[idx], [ACTIVITY_TO_IDX[a] for a in activities])]
    frames, embs = [], []
    for sc in scenarios:
        b = store.get(idx, sc)
        with torch.no_grad():
            e = model.extract_embedding(torch.from_numpy(b.x))
            if e is None:
                return None
            pred = model(torch.from_numpy(b.x)).argmax(1).numpy()
        embs.append(e.numpy())
        frames.append(pd.DataFrame({"window_id": b.meta.window_id.to_numpy(), "subject_id": b.meta.subject_id.to_numpy(),
                                    "activity": b.meta.activity_name.to_numpy(), "scenario": sc,
                                    "scenario_label": SCENARIO_LABELS[sc], "predicted_idx": pred,
                                    "correct": pred == b.y}))
    E = np.concatenate(embs)
    df = pd.concat(frames, ignore_index=True)
    pca = PCA(n_components=2, random_state=0).fit(E[: len(idx)])  # fit on full-sensor embeddings
    P = pca.transform(E)
    df["pca_1"], df["pca_2"] = P[:, 0], P[:, 1]
    df.attrs["pca_explained"] = pca.explained_variance_ratio_.tolist()
    if use_umap:
        import umap
        U = umap.UMAP(n_components=2, random_state=0, n_neighbors=30, min_dist=0.2).fit_transform(E)
        df["umap_1"], df["umap_2"] = U[:, 0], U[:, 1]
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", nargs="+", required=True)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--no-umap", action="store_true")
    args = ap.parse_args()
    store = WindowStore()
    for rid in args.run_id:
        p = args.runs_dir / rid
        df = compute(p, store, use_umap=not args.no_umap)
        if df is None:
            print(f"[skip] {rid}: model plug-in does not implement extract_embedding")
            continue
        df.to_parquet(p / "embeddings.parquet", index=False)
        print(f"[ok] {rid}: {len(df)} embeddings -> {p / 'embeddings.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
