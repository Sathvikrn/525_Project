"""Optional watch + phone data (12 channels) for experiments that go beyond the watch-only protocol.

This is a PARALLEL data set: the shared watch-only pipeline, artifacts/runs and the dashboard pages are
untouched. Differences from ``preprocess.py``:

* both devices are used; a sample is kept only when watch AND phone have a sample at the same 20 Hz tick
  (inner join on ``round(t / 0.05)``, no interpolation), so pairs without both devices give fewer/no windows;
* otherwise the same rules: duplicate ticks keep the first, windows never cross a tick gap, non-overlapping
  100-sample windows, trailing remainder dropped;
* the subject split (configs/subject_split.json) and the activity labels are the same as the watch-only protocol;
* normalisation is fitted on the training subjects' windows only (artifacts/normalization_watch_phone.json).

Channel order: watch_acc_xyz, watch_gyro_xyz, phone_acc_xyz, phone_gyro_xyz.
Storage: data/processed_watch_phone/{windows_X.npy [N,100,12], windows_y.npy, windows_meta.parquet}.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (ACTIVITY_CODES, ACTIVITY_NAMES, ACTIVITY_TO_IDX, ARTIFACTS_DIR, DATA_DIR,
                           SAMPLE_PERIOD_S, WINDOW_LEN)
from src.data.dataset import assign_roles
from src.data.normalization import fit_normalization, normalize
from src.data.split import SPLIT_PATH, load_split
from src.utils import load_json, save_json

WP_DIR = DATA_DIR / "processed_watch_phone"
WP_NORM_PATH = ARTIFACTS_DIR / "normalization_watch_phone.json"
WP_RUNS_DIR = ARTIFACTS_DIR / "runs_watch_phone"

DEVICES = ("watch", "phone")
DEVICE_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
WP_CHANNELS = [f"{d}_{c}" for d in DEVICES for c in DEVICE_COLS]
WP_MODALITIES: dict[str, list[int]] = {
    "watch_acc": [0, 1, 2], "watch_gyro": [3, 4, 5], "phone_acc": [6, 7, 8], "phone_gyro": [9, 10, 11],
}
# scenario -> available modalities
WP_SCENARIOS: dict[str, list[str]] = {
    "full": list(WP_MODALITIES),
    "phone_missing": ["watch_acc", "watch_gyro"],
    "watch_missing": ["phone_acc", "phone_gyro"],
    "watch_acc_missing": ["watch_gyro", "phone_acc", "phone_gyro"],
    "watch_gyro_missing": ["watch_acc", "phone_acc", "phone_gyro"],
    "phone_acc_missing": ["watch_acc", "watch_gyro", "phone_gyro"],
    "phone_gyro_missing": ["watch_acc", "watch_gyro", "phone_acc"],
}


def wp_mask(scenario: str) -> np.ndarray:
    m = np.zeros(len(WP_CHANNELS), np.float32)
    for mod in WP_SCENARIOS[scenario]:
        m[WP_MODALITIES[mod]] = 1.0
    return m


def _ticks_values(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ticks = np.round(g["timestamp"].to_numpy() / SAMPLE_PERIOD_S).astype(np.int64)
    order = np.argsort(ticks, kind="stable")
    ticks, vals = ticks[order], g[DEVICE_COLS].to_numpy(np.float32)[order]
    keep = np.ones(len(ticks), bool)
    keep[1:] = ticks[1:] != ticks[:-1]
    return ticks[keep], vals[keep]


def build_windows(df: pd.DataFrame, out_dir: Path = WP_DIR, window_len: int = WINDOW_LEN) -> dict:
    df = df[df["activity"].astype(str).isin(ACTIVITY_CODES)]
    windows, meta = [], []
    pairs_missing_device = 0
    for (subj, act), g in df.groupby(["subject", "activity"], observed=True, sort=True):
        per_dev = {d: _ticks_values(g[g["device"].astype(str) == d]) for d in DEVICES}
        if any(len(per_dev[d][0]) == 0 for d in DEVICES):
            pairs_missing_device += 1
            continue
        common = np.intersect1d(per_dev["watch"][0], per_dev["phone"][0])
        parts = [v[np.searchsorted(t, common)] for t, v in (per_dev[d] for d in DEVICES)]
        t, x = common, np.concatenate(parts, axis=1)
        breaks = np.where(np.diff(t) != 1)[0] + 1
        n_win = 0
        for seg, (s, e) in enumerate(zip(np.r_[0, breaks], np.r_[breaks, len(t)])):
            for k in range((e - s) // window_len):
                a, b = s + k * window_len, s + (k + 1) * window_len
                windows.append(x[a:b])
                meta.append({"window_id": len(meta), "subject_id": int(subj), "activity": str(act),
                             "activity_idx": ACTIVITY_TO_IDX[str(act)], "activity_name": ACTIVITY_NAMES[str(act)],
                             "segment": seg, "window_in_recording": n_win,
                             "start_tick": int(t[a]), "end_tick": int(t[b - 1])})
                n_win += 1
    X = np.stack(windows).astype(np.float32)
    meta_df = pd.DataFrame(meta)
    meta_df["n_windows_in_recording"] = meta_df.groupby(["subject_id", "activity"]).window_id.transform("count")
    assert np.isfinite(X).all() and X.shape[1:] == (window_len, len(WP_CHANNELS))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "windows_X.npy", X)
    np.save(out_dir / "windows_y.npy", meta_df["activity_idx"].to_numpy(np.int64))
    meta_df.to_parquet(out_dir / "windows_meta.parquet", index=False)

    split = load_split(SPLIT_PATH)
    stats = fit_normalization(X, meta_df.subject_id.to_numpy(), split["train"])
    stats["channels"] = WP_CHANNELS
    save_json(stats, WP_NORM_PATH)
    roles = pd.Series(assign_roles(meta_df, split))
    summary = {"n_windows": int(len(X)), "shape": list(X.shape), "channels": WP_CHANNELS,
               "pairs_without_both_devices": pairs_missing_device,
               "roles": {k: int(v) for k, v in roles.value_counts().items()},
               "windows_per_activity": {ACTIVITY_NAMES[a]: int(n) for a, n in
                                        meta_df.activity.value_counts().reindex(ACTIVITY_CODES).fillna(0).items()}}
    save_json(summary, out_dir / "processed_summary.json")
    return summary


class WatchPhoneStore:
    """Mirror of ``WindowStore`` for the 12-channel data (normalised, optionally masked)."""

    def __init__(self, processed_dir: Path = WP_DIR):
        d = Path(processed_dir)
        if not (d / "windows_X.npy").exists():
            raise FileNotFoundError(f"{d} not found; run: python scripts/preprocess_watch_phone.py")
        self.X = np.load(d / "windows_X.npy", mmap_mode="r")
        self.y = np.load(d / "windows_y.npy")
        self.meta = pd.read_parquet(d / "windows_meta.parquet")
        self.norm = load_json(WP_NORM_PATH)
        self.split = load_split(SPLIT_PATH)
        self.meta["role"] = assign_roles(self.meta, self.split)

    def indices(self, role: str) -> np.ndarray:
        return np.where(self.meta.role.to_numpy() == role)[0]

    def get(self, idx: np.ndarray, scenario: str | None = "full") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = normalize(self.X[idx], self.norm)
        if scenario:
            x = x * wp_mask(scenario)
        return x, self.y[idx], self.meta.subject_id.to_numpy()[idx]
