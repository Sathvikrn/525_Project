"""Preliminary-submission protocol for ONE model: centralized training with seeds 42, 43, 44,
evaluation under all sensor scenarios, and a results table (mean ± std over seeds).

    python scripts/run_prelim.py --model tcn
    python scripts/run_prelim.py --model snn --lr 0.0005        # extra flags go to train_centralized.py

Finished seeds are skipped, so it is safe to re-run. Results land in artifacts/runs/<model>__centralized__...
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.constants import IDX_TO_NAME, RUNS_DIR  # noqa: E402
from src.data.missing import SCENARIO_LABELS  # noqa: E402
from src.experiments.runs import RunSpec, resolve_run  # noqa: E402
from src.models.registry import available_models  # noqa: E402
from src.utils import load_json  # noqa: E402

SEEDS = [42, 43, 44]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args, extra = ap.parse_known_args()
    if args.model not in available_models():
        print(f"'{args.model}' is not installed. Installed: {available_models()}. Run python scripts/check_plugins.py")
        return 1
    for seed in args.seeds:
        spec = RunSpec(args.model, "centralized", 35, "full", seed)
        if resolve_run(spec, RUNS_DIR) and "--overwrite" not in extra:
            print(f"[skip] seed {seed}: already trained ({spec.run_id})")
            continue
        print(f"[train] seed {seed} ...", flush=True)
        rc = subprocess.call([sys.executable, "train_centralized.py", "--model", args.model, "--seed", str(seed), *extra],
                             cwd=ROOT)
        if rc:
            print(f"training failed for seed {seed}")
            return rc

    rob = []
    for seed in args.seeds:
        path = resolve_run(RunSpec(args.model, "centralized", 35, "full", seed), RUNS_DIR)
        rob.append(load_json(path / "robustness.json")["test"])
    print(f"\n{args.model}: test set (8 unseen subjects), mean +/- std over seeds {args.seeds}")
    print(f"{'Sensors at test time':40s} {'Accuracy':>16s} {'Macro-F1':>16s}")
    for sc in rob[0]:
        acc = np.array([r[sc]["accuracy"] for r in rob])
        f1 = np.array([r[sc]["macro_f1"] for r in rob])
        print(f"{SCENARIO_LABELS[sc]:40s} {acc.mean():9.3f} +/- {acc.std(ddof=1) if len(acc) > 1 else 0:.3f}"
              f" {f1.mean():9.3f} +/- {f1.std(ddof=1) if len(f1) > 1 else 0:.3f}")
    per_class = np.mean([[c["f1"] for c in r["full"]["per_class"]] for r in rob], axis=0)
    print("\nPer-activity F1 (both sensors): " + ", ".join(f"{n} {v:.2f}" for n, v in zip(IDX_TO_NAME, per_class)))
    print("\nNext: python scripts/summarize_results.py  and  streamlit run app.py (Model Comparison page)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
