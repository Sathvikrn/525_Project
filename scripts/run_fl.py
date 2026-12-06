# Runs FedAvg + FedProx (35 clients, full sensors, seeds 42-44, rounds and patience from configs/default.yaml)
# for every model, 4 jobs at a time:  python scripts/run_fl.py
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "artifacts" / "fl_logs"   # one log per run (not in git)
LOG.mkdir(parents=True, exist_ok=True)
jobs = []
for model in ["cnn1d", "tcn", "cnn_lstm", "snn"]:
    for seed in (42, 43, 44):
        for method in ("fedavg", "fedprox"):
            cmd = [sys.executable, "train_federated.py", "--model", model, "--method", method, "--clients", "35",
                   "--client-missingness", "full", "--seed", str(seed), "--threads", "4", "--device", "cpu"]
            # Safe to rerun after an interruption: finished runs are skipped here, so their logs are never overwritten.
            if (ROOT / "artifacts" / "runs" / f"{model}__{method}__clients_35__full__seed_{seed}" / "metrics.json").exists():
                continue
            jobs.append((f"{model}_{method}_{seed}", cmd))
print(f"{len(jobs)} runs to train: {', '.join(j[0] for j in jobs)}", flush=True)
def run(job):
    name, cmd = job
    t = time.time()
    with open(LOG / f"{name}.log", "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"{time.strftime('%H:%M:%S')} {name} rc={rc} {time.time()-t:.0f}s", flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(run, jobs))
print("ALL DONE", flush=True)
