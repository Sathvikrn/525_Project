"""End-to-end latency of the learning site, measured the way a visitor experiences it: an HTTP request to the
running server, through FastAPI, the data store and the model, back to JSON.

    python run_site.py --port 8011 --no-browser          # in another terminal
    python scripts/measure_site_latency.py --url http://127.0.0.1:8011 --n 100

For every model (seed 42, centralized) it sends N requests for DIFFERENT test windows (so nothing is served from
the cache), alternating full sensors / gyroscope missing, then repeats one request to show the cached path.
Also times the page-level endpoints. Prints median and p95 in milliseconds and writes a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import httpx


def pct(v: list[float], q: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def timed(fn, reps: int = 1) -> list[float]:
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("artifacts/site_latency.json"))
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url, timeout=60)
    runs = [r for r in c.get("/api/runs").json()
            if r["method"] == "centralized" and r["seed"] == 42 and r["variant"] == "standard"]
    wins = [i for s in c.get("/api/windows").json()["subjects"] if s["split"] == "test"
            for ids in s["activities"].values() for i in ids]
    random.seed(0)
    report: dict = {"n": a.n, "models": {}, "endpoints": {}}
    print(f"{'model':<10} {'median ms':>10} {'p95 ms':>8} {'cached ms':>10} {'+internals ms':>14}")
    for r in sorted(runs, key=lambda r: r["model"]):
        sample = random.sample(wins, a.n)
        lat = []
        for k, idx in enumerate(sample):
            avail = ["watch_acc", "watch_gyro"] if k % 2 == 0 else ["watch_acc"]
            lat += timed(lambda: c.post("/api/infer", json={"run_id": r["run_id"], "idx": idx, "available": avail}).raise_for_status())
        body = {"run_id": r["run_id"], "idx": sample[0], "available": ["watch_acc", "watch_gyro"]}
        cached = timed(lambda: c.post("/api/infer", json=body).raise_for_status(), 20)
        internals = timed(lambda: c.post("/api/infer", json={**body, "idx": sample[1], "payload": True}).raise_for_status())
        row = {"median_ms": statistics.median(lat), "p95_ms": pct(lat, .95), "cached_median_ms": statistics.median(cached),
               "with_internals_ms": internals[0]}
        report["models"][r["model"]] = row
        print(f"{r['model']:<10} {row['median_ms']:>10.1f} {row['p95_ms']:>8.1f} {row['cached_median_ms']:>10.1f} {row['with_internals_ms']:>14.1f}")
    print()
    for ep in ["/api/journey", "/api/pages/compare-models", "/api/results", "/api/runs", "/api/windows",
               "/api/runs/cnn_lstm__centralized__clients_35__full__seed_42/embeddings"]:
        t = timed(lambda: c.get(ep).raise_for_status(), 20)
        report["endpoints"][ep] = {"median_ms": statistics.median(t), "p95_ms": pct(t, .95)}
        print(f"{ep:<72} median {statistics.median(t):6.1f} ms  p95 {pct(t, .95):6.1f} ms")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
