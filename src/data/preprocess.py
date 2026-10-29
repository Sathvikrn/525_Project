"""Watch-only windowing for the 7-activity protocol.

Filtering rules (all counted in ``artifacts/audit/alignment_report.json``):

R1  Only the smartwatch recording is used (accelerometer + gyroscope, 6 channels) and only the
    7 protocol activities. Timestamps are mapped to integer ticks ``round(t / 0.05)``; the audit
    verifies every timestamp lies on that 20 Hz grid, so nothing is re-interpolated.
R2  Duplicate ticks inside one (subject, activity) recording keep the first sample.
R3  The recording is split into contiguous segments wherever consecutive ticks differ by more
    than one (a discontinuity); windows never cross a segment boundary.
R4  Each segment is cut into non-overlapping 100-sample (5 s) windows from its start; the
    trailing remainder (< 100 samples) is dropped (a ~180 s recording gives 35-36 windows).
R5  Subject-activity pairs without watch data produce no windows.

Storage: ``data/processed/windows_X.npy`` is a float32 array [N, 100, 6] in the canonical
channel order (raw units, *not* normalised), opened with ``np.load(mmap_mode='r')``.
``windows_meta.parquet`` holds per-window metadata.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (ACTIVITY_CODES, ACTIVITY_NAMES, ACTIVITY_TO_IDX, AUDIT_DIR, CHANNELS, DEVICE,
                           PROCESSED_DIR, SAMPLE_PERIOD_S, WINDOW_LEN)
from src.utils import save_json

DEVICE_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]  # -> watch_acc_xyz, watch_gyro_xyz


def _device_frame(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    ticks = np.round(g["timestamp"].to_numpy() / SAMPLE_PERIOD_S).astype(np.int64)
    order = np.argsort(ticks, kind="stable")
    ticks = ticks[order]
    vals = g[DEVICE_COLS].to_numpy(np.float32)[order]
    keep = np.ones(len(ticks), bool)
    keep[1:] = ticks[1:] != ticks[:-1]  # R2
    return ticks[keep], vals[keep], int((~keep).sum())


def align_and_window(df: pd.DataFrame, out_dir: Path = PROCESSED_DIR, report_dir: Path = AUDIT_DIR,
                     window_len: int = WINDOW_LEN) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(report_dir).mkdir(parents=True, exist_ok=True)

    df = df[(df["device"].astype(str) == DEVICE) & df["activity"].astype(str).isin(ACTIVITY_CODES)]  # R1
    windows, meta, rec_rows = [], [], []
    counters = dict(duplicate_ticks_dropped=0, segment_breaks=0, tail_samples_dropped=0,
                    pairs_without_watch_data=0)
    wid = 0
    present = {(int(s), str(a)) for s, a in df[["subject", "activity"]].drop_duplicates().itertuples(index=False)}
    for subj in sorted(int(s) for s in df["subject"].unique()):
        for act in ACTIVITY_CODES:
            if (subj, act) not in present:
                counters["pairs_without_watch_data"] += 1  # R5
                rec_rows.append({"subject": subj, "activity": act, "samples": 0, "n_windows": 0, "status": "no_watch_data"})
    for (subj, act), g in df.groupby(["subject", "activity"], observed=True, sort=True):
        subj, act = int(subj), str(act)
        t, x, dups = _device_frame(g)
        counters["duplicate_ticks_dropped"] += dups
        breaks = np.where(np.diff(t) != 1)[0] + 1  # R3
        counters["segment_breaks"] += len(breaks)
        n_win = 0
        for seg_idx, (s, e) in enumerate(zip(np.r_[0, breaks], np.r_[breaks, len(t)])):
            n_w = (e - s) // window_len  # R4
            counters["tail_samples_dropped"] += (e - s) - n_w * window_len
            for k in range(n_w):
                a, b = s + k * window_len, s + (k + 1) * window_len
                windows.append(x[a:b])
                meta.append({"window_id": wid, "subject_id": subj, "activity": act,
                             "activity_idx": ACTIVITY_TO_IDX[act], "activity_name": ACTIVITY_NAMES[act],
                             "segment": seg_idx, "window_in_recording": n_win,
                             "start_tick": int(t[a]), "end_tick": int(t[b - 1]),
                             "start_timestamp": float(t[a] * SAMPLE_PERIOD_S),
                             "end_timestamp": float(t[b - 1] * SAMPLE_PERIOD_S)})
                wid += 1
                n_win += 1
        rec_rows.append({"subject": subj, "activity": act, "samples": len(t), "segments": len(breaks) + 1,
                         "n_windows": n_win, "start_s": t[0] * SAMPLE_PERIOD_S, "end_s": t[-1] * SAMPLE_PERIOD_S,
                         "status": "ok"})

    X = np.stack(windows).astype(np.float32)
    meta_df = pd.DataFrame(meta)
    meta_df["n_windows_in_recording"] = meta_df.groupby(["subject_id", "activity"]).window_id.transform("count")
    np.save(out_dir / "windows_X.npy", X)
    np.save(out_dir / "windows_y.npy", meta_df["activity_idx"].to_numpy(np.int64))
    meta_df.to_parquet(out_dir / "windows_meta.parquet", index=False)

    # ---- validation of the produced windows ----
    assert X.shape[1:] == (window_len, len(CHANNELS))
    assert np.isfinite(X).all(), "non-finite values in windows"
    spans = (meta_df.end_tick - meta_df.start_tick + 1).unique().tolist()
    assert spans == [window_len], f"window tick spans not contiguous: {spans}"

    recs = pd.DataFrame(rec_rows).sort_values(["subject", "activity"])
    recs.to_csv(Path(report_dir) / "recordings.csv", index=False)
    ok = recs[recs.status == "ok"]
    report = {
        "protocol": {"device": DEVICE, "channels": CHANNELS, "activities": ACTIVITY_NAMES},
        "rules": [l.strip() for l in __doc__.split("Storage:")[0].splitlines() if l.strip().startswith("R")],
        "method": "watch recording only; ticks = round(t/0.05); no interpolation; non-overlapping 100-sample windows",
        **counters,
        "recordings_used": int(len(ok)),
        "samples_per_recording": {"min": int(ok.samples.min()), "max": int(ok.samples.max())},
        "windows_per_recording": {int(k): int(v) for k, v in ok.n_windows.value_counts().sort_index().items()},
        "n_windows": int(len(X)),
        "array_shape": list(X.shape),
        "array_dtype": str(X.dtype),
        "array_bytes": int(X.nbytes),
        "windows_per_activity": {ACTIVITY_NAMES[a]: int(n) for a, n in meta_df.activity.value_counts().reindex(ACTIVITY_CODES).fillna(0).items()},
        "windows_per_subject": {int(k): int(v) for k, v in meta_df.subject_id.value_counts().sort_index().items()},
        "storage": {"X": "data/processed/windows_X.npy (float32, np.load mmap_mode='r')",
                    "y": "data/processed/windows_y.npy (int64)",
                    "meta": "data/processed/windows_meta.parquet"},
    }
    save_json(report, Path(report_dir) / "alignment_report.json")
    return report
