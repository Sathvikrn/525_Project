"""Export everything the website needs as plain files, so it can be hosted without a Python server.

    python scripts/export_static.py            # writes web/static-data/ (about 5 min on a laptop CPU)
    python scripts/export_static.py --skip-predictions      # only lessons, results and source code
    cd web && npm run build:static             # builds the hostable site into site_static/

Every prediction the website can ask for is computed here with the trained checkpoints, through the same
normalisation, sensor mask and predict_proba as server/data_api.py. web/src/staticApi.ts reads these files.
scripts/check_static.mjs compares them with the live server code.

Layout of web/static-data/data/:
    *.json, pages/, runs/, training-defaults/, source/   the JSON answers of the matching /api endpoints
    manifest.json                                        how the binary files below are laid out
    signals/<subject>.f32                                raw windows [window, 100, 6]
    preds/<subject>_<method>.f32                         probabilities [run, sensor setting, window, 7]
    internals/<run_id>/<window>_<sensors>.json           "Look inside the model" data for a selection of windows
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from server import data_api  # noqa: E402
from server.content import load_content  # noqa: E402
from server.main import app  # noqa: E402
from src.data.missing import channel_mask  # noqa: E402
from src.data.normalization import normalize  # noqa: E402

OUT = ROOT / "web" / "static-data"
DATA = OUT / "data"
SENSORS = [[], ["watch_acc"], ["watch_gyro"], ["watch_acc", "watch_gyro"]]
INTERNALS_WINDOW = 3            # 0-based position in each person's list for an activity (the picker's default)
INTERNALS_METHOD, INTERNALS_SEED = "centralized", 42
BATCH = 256


def sensor_key(available: list[str]) -> str:
    return "+".join(sorted(available)) or "none"


def source_key(path: str, symbol: str | None) -> str:
    """File name of a code view. Must match sourceKey() in web/src/staticApi.ts."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{path}--{symbol}" if symbol else path) + ".json"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# ---------------------------------------------------------------- JSON endpoints
def code_refs() -> set[tuple[str, str | None]]:
    """Every (file, symbol) the Code buttons can open: lesson pages plus refs written in the frontend."""
    refs: set[tuple[str, str | None]] = set()

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("path"), str):
                refs.add((o["path"], o.get("symbol")))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for p in load_content().pages:
        walk(p.data)
    for f in (ROOT / "web" / "src").rglob("*.ts*"):
        text = "\n".join(l for l in f.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("//"))
        for path, sym in re.findall(r'path:\s*"([^"]+)"(?:,\s*symbol:\s*"([^"]+)")?', text):
            if "." in path:
                refs.add((path, sym or None))
        refs |= {(p, None) for p in re.findall(r'source:\s*"(web/src/[^"]+)"', text)}
    return refs


def export_json(client: TestClient) -> None:
    def grab(url: str, dest: str, **params) -> object:
        r = client.get(url, params=params)
        if r.status_code != 200:
            raise SystemExit(f"{url} {params}: {r.status_code} {r.text[:200]}")
        write_json(DATA / dest, r.json())
        return r.json()

    for name in ("site", "journey", "constants", "models", "runs", "results", "windows", "fl-whatif"):
        grab(f"/api/{name}", f"{name}.json")
    for p in load_content().pages:
        grab(f"/api/pages/{p.id}", f"pages/{p.id}.json")
    for m in client.get("/api/models").json():
        grab(f"/api/training-defaults/{m['id']}", f"training-defaults/{m['id']}.json")
    for r in client.get("/api/runs").json():
        rid = r["run_id"]
        grab(f"/api/runs/{rid}/history", f"runs/{rid}/history.json")
        grab(f"/api/runs/{rid}/metrics", f"runs/{rid}/metrics.json")
        if r["has_embeddings"]:
            grab(f"/api/runs/{rid}/embeddings", f"runs/{rid}/embeddings.json", max_points=900)
    refs = code_refs()
    keys = {source_key(*r) for r in refs}
    assert len(keys) == len(refs), "two code views share a file name"
    for path, sym in sorted(refs, key=str):
        grab("/api/source", f"source/{source_key(path, sym)}", path=path, **({"symbol": sym} if sym else {}))
    print(f"JSON: {len(load_content().pages)} pages, {len(refs)} code views")


# ---------------------------------------------------------------- predictions
def match_server_batches(model) -> None:
    """The SNN draws its input spikes from a fixed seed, so the spikes depend on the batch shape. The server
    always predicts one window at a time; encode one window at a time here too, so the answers are the same."""
    if hasattr(model, "encode"):
        encode = model.encode
        model.encode = lambda x: torch.cat([encode(x[i:i + 1]) for i in range(len(x))], dim=1)


def pack(item: dict) -> dict:
    """Shrink one 'Look inside' panel. Heatmaps become 8-bit steps and spikes single bits (unpack() in staticApi.ts)."""
    out = {k: v for k, v in item.items() if k not in ("z", "spikes", "y", "values")}
    if item.get("z") is not None:
        z = np.asarray(item["z"], np.float64)
        scale = float(np.abs(z).max()) or 1.0
        out["z8"] = {"rows": z.shape[0], "cols": z.shape[1], "scale": float(f"{scale:.6g}"),
                     "b64": base64.b64encode(np.round(z / scale * 127).astype(np.int8).tobytes()).decode()}
    if item.get("spikes") is not None:
        s = np.asarray(item["spikes"]) != 0
        out["bits"] = {"rows": s.shape[0], "cols": s.shape[1], "b64": base64.b64encode(np.packbits(s).tobytes()).decode()}
    if item.get("y") is not None:
        out["y"] = [[float(f"{v:.4g}") for v in row] for row in np.asarray(item["y"], np.float64)]
    if item.get("values") is not None:
        out["values"] = [float(f"{v:.4g}") for v in item["values"]]
    return out


def export_predictions(client: TestClient) -> None:
    s = data_api.store()
    if s is None:
        raise SystemExit("processed windows not found; run scripts/preprocess.py --download")
    subjects = client.get("/api/windows").json()["subjects"]
    ids = {x["subject"]: sorted(i for a in x["activities"].values() for i in a) for x in subjects}
    inside = sorted({a[min(INTERNALS_WINDOW, len(a) - 1)] for x in subjects for a in x["activities"].values()})
    runs = [r for r in client.get("/api/runs").json() if r["variant"] == "standard"]
    methods: dict[str, list[str]] = {}
    for r in runs:
        methods.setdefault(r["method"], []).append(r["run_id"])
    has_internals = [r["run_id"] for r in runs if r["method"] == INTERNALS_METHOD and r["seed"] == INTERNALS_SEED]

    (DATA / "signals").mkdir(parents=True, exist_ok=True)
    (DATA / "preds").mkdir(parents=True, exist_ok=True)
    for subj, idx in ids.items():
        s.raw(idx).astype("<f4").tofile(DATA / "signals" / f"{subj}.f32")

    order = [i for idx in ids.values() for i in idx]
    x_norm = normalize(s.raw(order), s.norm)
    probs: dict[str, np.ndarray] = {}
    for n, r in enumerate(runs, 1):
        t = time.time()
        path = data_api._run_path(r["run_id"])
        model = data_api._model(str(path), (path / "checkpoint.pt").stat().st_mtime)
        torch.set_num_threads(6)
        if r["run_id"] in has_internals:          # before patching encode: exactly the server's code path
            for i in inside:
                for av in SENSORS:
                    x = torch.from_numpy(normalize(s.raw([i]), s.norm) * channel_mask(av)).float()
                    pl = data_api._clean(model.visualization_payload(x))
                    write_json(DATA / "internals" / r["run_id"] / f"{i}_{sensor_key(av)}.json",
                               {k: pack(v) for k, v in pl.items()})
        match_server_batches(model)
        out = np.empty((len(SENSORS), len(order), int(len(s.meta.activity_idx.unique()))), np.float32)
        for k, av in enumerate(SENSORS):
            x = torch.from_numpy(x_norm * channel_mask(av)).float()
            out[k] = torch.cat([model.predict_proba(x[j:j + BATCH]) for j in range(0, len(x), BATCH)]).numpy()
        probs[r["run_id"]] = out
        print(f"[{n}/{len(runs)}] {r['run_id']}  {time.time() - t:.0f}s", flush=True)
    data_api._model.cache_clear()                 # drop the patched models

    start = 0
    for subj, idx in ids.items():
        for method, rids in methods.items():
            np.stack([probs[rid][:, start:start + len(idx)] for rid in rids]).astype("<f4").tofile(
                DATA / "preds" / f"{subj}_{method}.f32")
        start += len(idx)
    write_json(DATA / "manifest.json", {
        "windows": {str(k): v for k, v in ids.items()}, "runs": methods, "sensors": [sensor_key(a) for a in SENSORS],
        "norm": {"mean": s.norm["mean"], "std": s.norm["std"]},
        "internals": {"runs": has_internals, "windows": inside, "position": INTERNALS_WINDOW,
                      "method": INTERNALS_METHOD, "seed": INTERNALS_SEED}})
    print(f"predictions: {len(order) * len(SENSORS) * len(runs):,} for {len(order):,} windows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-predictions", action="store_true", help="keep the predictions from an earlier export")
    args = ap.parse_args()
    keep = {"signals", "preds", "internals", "manifest.json"} if args.skip_predictions else set()
    for p in list(DATA.glob("*")) if DATA.exists() else []:
        if p.name not in keep:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    client = TestClient(app)          # no "with": skips the server's background warm-up
    export_json(client)
    if not args.skip_predictions:
        export_predictions(client)
    (OUT / ".nojekyll").write_text("", encoding="utf-8")      # GitHub Pages: serve the files as they are
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {OUT.relative_to(ROOT)} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
