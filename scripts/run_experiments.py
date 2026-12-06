"""Full experiment runner: every centralized / FedAvg / FedProx x client-count x FULL/MIXED
configuration for one model, over several seeds, executed as parallel CPU worker processes.
Existing complete runs are skipped, so the script can be stopped and resumed at any time.

    python scripts/run_experiments.py --model cnn_lstm --seeds 42 43 44 --workers 3 --threads 4
    python scripts/run_experiments.py --model cnn_lstm --seeds 42 --dry-run       # list commands
    python scripts/run_experiments.py --model cnn_lstm --seeds 42 --robust 0.3   # + modality-dropout variant
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import CLIENT_COUNTS, RUNS_DIR  # noqa: E402
from src.experiments.runs import RunSpec, resolve_run  # noqa: E402


def plan(model: str, seeds: list[int], clients: list[int], rounds: int, local_epochs: int, mu: float,
         robust: float | None, methods: list[str]) -> list[tuple[RunSpec, list[str]]]:
    jobs = []
    for seed in seeds:
        for miss in ("full", "mixed"):
            if "centralized" in methods:
                s = RunSpec(model, "centralized", 35, miss, seed)
                jobs.append((s, ["train_centralized.py", "--model", model, "--clients", "35",
                                 "--client-missingness", miss, "--seed", str(seed)]))
            for method in ("fedavg", "fedprox"):
                if method not in methods:
                    continue
                for n in sorted(clients, reverse=True):  # largest first: better load balancing
                    s = RunSpec(model, method, n, miss, seed)
                    cmd = ["train_federated.py", "--model", model, "--method", method, "--clients", str(n),
                           "--client-missingness", miss, "--seed", str(seed), "--rounds", str(rounds),
                           "--local-epochs", str(local_epochs)]
                    if method == "fedprox":
                        cmd += ["--mu", str(mu)]
                    jobs.append((s, cmd))
        if robust:
            var = f"moddrop{robust:g}"
            for miss in ("full", "mixed"):
                jobs.append((RunSpec(model, "centralized", 35, miss, seed, var),
                             ["train_centralized.py", "--model", model, "--clients", "35", "--client-missingness", miss,
                              "--seed", str(seed), "--modality-dropout", str(robust)]))
                for method in [m for m in ("fedavg", "fedprox") if m in methods]:
                    cmd = ["train_federated.py", "--model", model, "--method", method, "--clients", "35",
                           "--client-missingness", miss, "--seed", str(seed), "--rounds", str(rounds),
                           "--local-epochs", str(local_epochs), "--modality-dropout", str(robust)]
                    if method == "fedprox":
                        cmd += ["--mu", str(mu)]
                    jobs.append((RunSpec(model, method, 35, miss, seed, var), cmd))
    # weight: work ~ number of training subjects x rounds; sort heavy first
    return sorted(jobs, key=lambda j: -(j[0].clients * (1 if j[0].method == "centralized" else 1.5)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="cnn_lstm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--clients", type=int, nargs="+", default=CLIENT_COUNTS)
    ap.add_argument("--methods", nargs="+", default=["centralized", "fedavg", "fedprox"])
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--robust", type=float, default=None, help="also train modality-dropout variants with this p")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = plan(args.model, args.seeds, args.clients, args.rounds, args.local_epochs, args.mu, args.robust, args.methods)
    todo = [(s, c) for s, c in jobs if resolve_run(s, RUNS_DIR) is None]
    print(f"{len(jobs)} configurations, {len(jobs) - len(todo)} already complete, {len(todo)} to run")
    if args.dry_run:
        for s, c in todo:
            print("python " + " ".join(c))
        return 0
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    def run(spec: RunSpec, cmd: list[str]) -> tuple[str, int, float]:
        t = time.perf_counter()
        with open(log_dir / f"{spec.run_id}.log", "w", encoding="utf-8") as f:
            rc = subprocess.call([sys.executable, *cmd, "--threads", str(args.threads)], cwd=ROOT, stdout=f,
                                 stderr=subprocess.STDOUT, env=env)
        return spec.run_id, rc, time.perf_counter() - t

    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, s, c) for s, c in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            rid, rc, sec = fut.result()
            print(f"[{i}/{len(todo)}] {'OK  ' if rc == 0 else 'FAIL'} {rid} ({sec / 60:.1f} min)", flush=True)
            if rc:
                failed.append(rid)
    if failed:
        print("failed:", *failed, sep="\n  ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
