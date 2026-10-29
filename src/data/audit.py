"""Dataset audit: structure, coverage, sampling and quality checks on the raw SIDDHA data.

Nothing is filtered here; the audit only reports. Filtering rules are applied (and
documented) in ``src.data.preprocess``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import ACTIVITY_CODES as PROTOCOL_CODES
from src.constants import ALL_ACTIVITY_NAMES as ACTIVITY_NAMES
from src.constants import AUDIT_DIR, DEVICE, SAMPLE_PERIOD_S, WINDOW_LEN

ACTIVITY_CODES = sorted(ACTIVITY_NAMES)  # the audit always covers the whole dataset
from src.data.raw import RAW_SENSOR_COLS
from src.utils import save_json

GAP_TOLERANCE_S = SAMPLE_PERIOD_S * 1.5  # a step larger than this is a discontinuity


def _group_stats(g: pd.DataFrame) -> dict:
    ts = g["timestamp"].to_numpy()
    order_ok = bool(np.all(np.diff(ts) > 0)) if len(ts) > 1 else True
    ts_sorted = np.sort(ts)
    d = np.diff(ts_sorted)
    ticks = np.round(ts_sorted / SAMPLE_PERIOD_S)
    return {
        "n_samples": len(ts),
        "t_min_s": float(ts_sorted[0]),
        "t_max_s": float(ts_sorted[-1]),
        "duration_s": float(ts_sorted[-1] - ts_sorted[0] + SAMPLE_PERIOD_S),
        "median_dt_s": float(np.median(d)) if len(d) else np.nan,
        "min_dt_s": float(d.min()) if len(d) else np.nan,
        "max_dt_s": float(d.max()) if len(d) else np.nan,
        "n_duplicate_timestamps": int(len(ts) - len(np.unique(ts))),
        "n_discontinuities": int((d > GAP_TOLERANCE_S).sum()),
        "max_grid_deviation_s": float(np.abs(ts_sorted - ticks * SAMPLE_PERIOD_S).max()),
        "monotonic_in_file_order": order_ok,
        "n_nan": int(g[RAW_SENSOR_COLS].isna().to_numpy().sum()),
    }


def run_audit(df: pd.DataFrame, out_dir: Path = AUDIT_DIR) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    tick_sets: dict[tuple[int, str, str], np.ndarray] = {}
    for (subj, act, dev), g in df.groupby(["subject", "activity", "device"], observed=True, sort=True):
        rows.append({"subject": int(subj), "activity": str(act), "device": str(dev), **_group_stats(g)})
        tick_sets[(int(subj), str(act), str(dev))] = np.unique(
            np.round(g["timestamp"].to_numpy() / SAMPLE_PERIOD_S).astype(np.int64))
    audit = pd.DataFrame(rows)
    audit["activity_name"] = audit["activity"].map(ACTIVITY_NAMES)
    audit.to_csv(out_dir / "data_audit.csv", index=False)

    subjects = sorted(int(s) for s in df["subject"].unique())
    activities = sorted(str(a) for a in df["activity"].unique())
    devices = sorted(str(d) for d in df["device"].unique())

    # ---- subject x activity coverage, paired durations (tick-grid overlap) ----
    n_by_key = {(r.subject, r.activity, r.device): r.n_samples for r in audit.itertuples()}
    cov_rows = []
    for subj in subjects:
        for act in ACTIVITY_CODES:
            rec = {"subject": subj, "activity": act, "activity_name": ACTIVITY_NAMES[act]}
            for dev in ("phone", "watch"):
                t = tick_sets.get((subj, act, dev))
                rec[f"{dev}_samples"] = 0 if t is None else int(n_by_key[(subj, act, dev)])
            if rec["phone_samples"] and rec["watch_samples"]:
                paired = len(np.intersect1d(tick_sets[(subj, act, "phone")], tick_sets[(subj, act, "watch")]))
            else:
                paired = 0
            rec["paired_samples"] = paired
            rec["paired_duration_s"] = paired * SAMPLE_PERIOD_S
            rec["max_possible_windows"] = paired // WINDOW_LEN
            rec["status"] = ("paired" if paired else
                             "phone_only" if rec["phone_samples"] else
                             "watch_only" if rec["watch_samples"] else "missing")
            cov_rows.append(rec)
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(out_dir / "subject_activity_coverage.csv", index=False)

    # ---- activity counts / imbalance ----
    act_counts = (audit.pivot_table(index="activity", columns="device", values="n_samples", aggfunc="sum")
                  .reindex(ACTIVITY_CODES).fillna(0).astype(int))
    act_counts["activity_name"] = [ACTIVITY_NAMES[a] for a in act_counts.index]
    act_counts["n_subjects_paired"] = cov[cov.status == "paired"].groupby("activity").size().reindex(ACTIVITY_CODES).fillna(0).astype(int)
    act_counts["paired_samples"] = cov.groupby("activity").paired_samples.sum().reindex(ACTIVITY_CODES)
    act_counts["max_windows"] = cov.groupby("activity").max_possible_windows.sum().reindex(ACTIVITY_CODES)
    act_counts.reset_index().to_csv(out_dir / "activity_counts.csv", index=False)

    samples_by_subject = audit.pivot_table(index="subject", columns="device", values="n_samples", aggfunc="sum").fillna(0).astype(int)
    samples_by_subject.reset_index().to_csv(out_dir / "samples_by_subject.csv", index=False)

    channel_stats = {}
    for dev, g in df.groupby("device", observed=True):
        channel_stats[str(dev)] = {c: {"mean": float(g[c].mean()), "std": float(g[c].std()),
                                       "min": float(g[c].min()), "max": float(g[c].max())}
                                   for c in RAW_SENSOR_COLS}

    non_paired = cov[cov.status != "paired"][["subject", "activity", "activity_name", "status"]]
    mw = act_counts["max_windows"]
    summary = {
        "source_rows": int(len(df)),
        "columns": list(df.columns),
        "devices": devices,
        "n_subjects": len(subjects),
        "subject_ids": subjects,
        "n_activities": len(activities),
        "activities": {a: ACTIVITY_NAMES.get(a, "UNKNOWN") for a in activities},
        "unknown_activity_codes": [a for a in activities if a not in ACTIVITY_NAMES],
        "n_recordings_subject_activity_device": int(len(audit)),
        "rows_by_device": {k: int(v) for k, v in df.device.value_counts().items()},
        "phone_coverage_subject_activity_pairs": int((cov.phone_samples > 0).sum()),
        "watch_coverage_subject_activity_pairs": int((cov.watch_samples > 0).sum()),
        "paired_subject_activity_pairs": int((cov.status == "paired").sum()),
        "possible_subject_activity_pairs": len(subjects) * len(ACTIVITY_CODES),
        "non_paired_subject_activity_pairs": non_paired.to_dict(orient="records"),
        "subjects_with_full_paired_coverage": sorted(
            int(s) for s, g in cov.groupby("subject") if (g.status == "paired").all()),
        "timestamp_range_s": [float(audit.t_min_s.min()), float(audit.t_max_s.max())],
        "recording_duration_s": {"min": float(audit.duration_s.min()), "median": float(audit.duration_s.median()),
                                 "max": float(audit.duration_s.max())},
        "effective_sampling_interval_s": {"median": float(audit.median_dt_s.median()),
                                          "min": float(audit.min_dt_s.min()), "max": float(audit.max_dt_s.max())},
        "effective_sampling_hz": float(1.0 / audit.median_dt_s.median()),
        "max_deviation_from_20hz_grid_s": float(audit.max_grid_deviation_s.max()),
        "total_duplicate_timestamps": int(audit.n_duplicate_timestamps.sum()),
        "total_discontinuities": int(audit.n_discontinuities.sum()),
        "recordings_not_monotonic_in_file_order": int((~audit.monotonic_in_file_order).sum()),
        "total_nan_values": int(audit.n_nan.sum()),
        "paired_duration_s": {"total": float(cov.paired_duration_s.sum()),
                              "median_per_pair": float(cov.loc[cov.paired_samples > 0, "paired_duration_s"].median())},
        "class_imbalance": {"max_windows_per_class_max": int(mw.max()), "max_windows_per_class_min": int(mw.min()),
                            "ratio_max_over_min": float(mw.max() / max(mw.min(), 1))},
        "channel_stats_raw_units": channel_stats,
        "protocol": {"device": DEVICE, "activities": {c: ACTIVITY_NAMES[c] for c in PROTOCOL_CODES},
                     "subject_activity_pairs_with_device": int(((cov[f"{DEVICE}_samples"] > 0)
                                                                & cov.activity.isin(PROTOCOL_CODES)).sum()),
                     "possible_pairs": len(subjects) * len(PROTOCOL_CODES),
                     "missing_pairs": cov[(cov[f"{DEVICE}_samples"] == 0) & cov.activity.isin(PROTOCOL_CODES)]
                     [["subject", "activity", "activity_name"]].to_dict(orient="records")},
    }
    save_json(summary, out_dir / "data_audit.json")
    # copies at the paths named in the project brief
    for name in ("data_audit.csv", "activity_counts.csv", "subject_activity_coverage.csv", "data_audit.json"):
        (out_dir.parent / name).write_bytes((out_dir / name).read_bytes())
    _write_markdown(summary, act_counts, non_paired, out_dir / "data_audit.md")
    return summary


def _write_markdown(s: dict, act_counts: pd.DataFrame, non_paired: pd.DataFrame, path: Path) -> None:
    lines = [
        "# SIDDHA dataset audit", "",
        f"* Source rows: **{s['source_rows']:,}** ({s['rows_by_device']})",
        f"* Subjects: **{s['n_subjects']}** (IDs {s['subject_ids'][0]}-{s['subject_ids'][-1]})",
        f"* Activities: **{s['n_activities']}**; unknown codes: {s['unknown_activity_codes'] or 'none'}",
        f"* Effective sampling: median dt = {s['effective_sampling_interval_s']['median']:.4f} s "
        f"(**{s['effective_sampling_hz']:.2f} Hz**), dt range [{s['effective_sampling_interval_s']['min']:.4f}, "
        f"{s['effective_sampling_interval_s']['max']:.4f}] s",
        f"* Max deviation of any timestamp from the 0.05 s grid: {s['max_deviation_from_20hz_grid_s']:.2e} s",
        f"* Duplicate timestamps: {s['total_duplicate_timestamps']}; discontinuities (>1.5 dt): {s['total_discontinuities']}; NaNs: {s['total_nan_values']}",
        f"* Recording durations: min {s['recording_duration_s']['min']:.2f} s, median {s['recording_duration_s']['median']:.2f} s, max {s['recording_duration_s']['max']:.2f} s",
        f"* Subject-activity pairs with both phone and watch: **{s['paired_subject_activity_pairs']} / {s['possible_subject_activity_pairs']}**",
        f"* Subjects with all 18 activities paired: {len(s['subjects_with_full_paired_coverage'])}",
        "", "## Subject-activity pairs without paired phone+watch data", "",
        non_paired.to_markdown(index=False) if len(non_paired) else "None.",
        "", "## Per-activity counts", "",
        act_counts.reset_index().to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
