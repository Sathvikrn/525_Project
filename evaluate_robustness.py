"""Re-evaluate trained runs under all missing-sensor scenarios (val + test).

    python evaluate_robustness.py --run-id cnn_lstm__fedprox__clients_10__mixed__seed_42
    python evaluate_robustness.py --all
"""
import argparse
import sys
from pathlib import Path

from src.constants import RUNS_DIR
from src.data.dataset import WindowStore
from src.experiments.pipeline import evaluate_run
from src.experiments.runs import list_runs


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id", nargs="+")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    ids = list_runs(args.runs_dir).run_id.tolist() if args.all else args.run_id
    store = WindowStore()
    for rid in ids:
        path = args.runs_dir / rid
        if not (path / "checkpoint.pt").exists():
            print(f"[missing] {rid}: no checkpoint at {path}")
            continue
        evaluate_run(path, store, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
