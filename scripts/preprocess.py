"""Audit -> watch-only windows (7 activities) -> freeze split -> fit train-only normalisation.

    python scripts/preprocess.py                 # full dataset
    python scripts/preprocess.py --subjects 0 1 2 ... --out-dir <dir>  # subset (smoke tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.constants import AUDIT_DIR, NUM_CLASSES, PROCESSED_DIR, RAW_PARQUET
from src.data.audit import run_audit
from src.data.dataset import LOCAL_HOLDOUT_FRAC, LOCAL_HOLDOUT_GAP, assign_roles
from src.data.normalization import NORM_PATH, fit_normalization, save_normalization
from src.data.preprocess import align_and_window
from src.data.raw import download_siddha, read_raw
from src.data.split import SPLIT_PATH, load_split, make_client_order, make_split, save_split_files
from src.utils import save_json, timer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_PARQUET)
    ap.add_argument("--download", action="store_true", help="download the official parquet if missing")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--subjects", type=int, nargs="*", default=None, help="restrict to subjects (testing only)")
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--audit-dir", type=Path, default=AUDIT_DIR)
    ap.add_argument("--new-split", action="store_true", help="re-derive the subject split instead of reusing it")
    ap.add_argument("--no-freeze", action="store_true",
                    help="do not write configs/subject_split.json / normalization (subset runs)")
    args = ap.parse_args()

    if args.download or not args.raw.exists():
        download_siddha(args.raw)
    with timer() as t:
        df = read_raw(args.raw, args.subjects)
    print(f"[read] {len(df):,} rows in {t['elapsed']:.1f}s, {df.memory_usage(deep=True).sum() / 1e6:.0f} MB")

    if not args.skip_audit:
        s = run_audit(df, args.audit_dir)
        print(f"[audit] subjects={s['n_subjects']} activities={s['n_activities']} "
              f"paired pairs={s['paired_subject_activity_pairs']}/{s['possible_subject_activity_pairs']} "
              f"fs={s['effective_sampling_hz']:.2f}Hz dup={s['total_duplicate_timestamps']} gaps={s['total_discontinuities']}")

    rep = align_and_window(df, args.out_dir, args.audit_dir)
    del df
    print(f"[windows] {rep['array_shape']} ({rep['array_bytes'] / 1e6:.0f} MB); "
          f"windows per recording {rep['windows_per_recording']}")

    if args.no_freeze:
        return
    meta = pd.read_parquet(args.out_dir / "windows_meta.parquet")
    split = None
    if SPLIT_PATH.exists() and not args.new_split:
        old = load_split()
        parts_ok = all(meta[meta.subject_id.isin(old[p])].activity.nunique() == NUM_CLASSES for p in ("train", "val", "test"))
        if parts_ok and sorted(old["train"] + old["val"] + old["test"]) == sorted(meta.subject_id.unique().tolist()):
            split = old  # keep the frozen subject IDs
            print("[split] reusing frozen configs/subject_split.json")
    if split is None:
        split = make_split(meta)
    split["windows"] = {p: int(meta.subject_id.isin(split[p]).sum()) for p in ("train", "val", "test")}
    split["activities_covered"] = {p: int(meta[meta.subject_id.isin(split[p])].activity.nunique()) for p in ("train", "val", "test")}
    client_order = make_client_order(split)
    save_split_files(split, client_order)
    print(f"[split] train={len(split['train'])} val={split['val']} test={split['test']}")

    roles = assign_roles(meta, split)
    X = np.load(args.out_dir / "windows_X.npy", mmap_mode="r")
    stats = fit_normalization(X, meta.subject_id.to_numpy(), split["train"], window_mask=(roles == "train"))
    stats["local_holdout"] = {"frac": LOCAL_HOLDOUT_FRAC, "gap_windows": LOCAL_HOLDOUT_GAP,
                              "excluded_from_fit": True}
    save_normalization(stats, NORM_PATH)
    roles_count = pd.Series(roles).value_counts().to_dict()
    save_json({"roles": roles_count, "n_windows": int(len(meta)), "shape": list(X.shape)},
              args.out_dir / "processed_summary.json")
    print(f"[norm] fitted on {stats['n_windows']} train windows; roles={roles_count}")


if __name__ == "__main__":
    main()
