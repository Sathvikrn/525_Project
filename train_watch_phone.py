"""Centralized training on watch / phone / watch+phone windows (optional, beyond the watch-only protocol).

Uses the shared trainer and metrics with the 12-channel windows from scripts/preprocess_watch_phone.py.
--sensors selects columns of the SAME windows, so watch, phone and watch_phone runs are directly comparable.
Runs go to artifacts/runs_watch_phone/ (never to artifacts/runs/, which the dashboard pages read).

  python scripts/preprocess_watch_phone.py
  python train_watch_phone.py --model snn --sensors watch_phone --device cuda --batch-size 256
"""
from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from src.constants import NUM_CLASSES, WINDOW_LEN
from src.data.watch_phone import WP_RUNS_DIR, WP_SCENARIOS, WatchPhoneStore, wp_mask
from src.evaluation.metrics import compute_metrics, per_group_f1, predict_logits
from src.models.base import count_parameters
from src.models.registry import get_plugin
from src.training.trainer import TrainConfig, fit_centralized
from src.utils import get_device, save_json, set_seed

SENSOR_COLUMNS = {"watch": slice(0, 6), "phone": slice(6, 12), "watch_phone": slice(0, 12)}


def parse_hp(items: list[str] | None) -> dict:
    import ast
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="snn")
    ap.add_argument("--sensors", choices=list(SENSOR_COLUMNS), default="watch_phone")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hp", nargs="*")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", default=str(WP_RUNS_DIR))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cols = SENSOR_COLUMNS[a.sensors]
    n_ch = cols.stop - cols.start
    run_id = f"{a.model}__centralized__{a.sensors}__seed_{a.seed}"
    out = Path(a.runs_dir) / run_id
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; use --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    dev = get_device(a.device)
    set_seed(a.seed)
    store = WatchPhoneStore()
    plugin = get_plugin(a.model)
    hp = {**plugin.DEFAULT_HPARAMS, **parse_hp(a.hp)}
    model = plugin(in_channels=n_ch, **hp)
    tcfg = TrainConfig(batch_size=a.batch_size, max_epochs=a.epochs, patience=a.patience,
                       optimizer=a.optimizer, weight_decay=a.weight_decay,
                       **({"lr": a.lr} if a.lr else plugin.DEFAULT_TRAINING))

    def get(role, scenario="full"):
        x, y, s = store.get(store.indices(role), None)
        return (x * wp_mask(scenario))[..., cols], y, s

    xtr, ytr, _ = get("train")
    xva, yva, _ = get("val")
    print(f"[run] {run_id}: {count_parameters(model):,} params, {len(xtr):,} train windows, "
          f"{n_ch} channels, device={dev}")
    res = fit_centralized(model, xtr, ytr, xva, yva, tcfg, dev, a.seed)

    full_mask = wp_mask("full")[cols]
    rob = {}
    for part in ("val", "test"):
        rob[part] = {}
        for sc in WP_SCENARIOS:
            m = wp_mask(sc)[cols]
            if sc != "full" and (np.array_equal(m, full_mask) or not m.any()):
                continue  # scenario removes nothing / everything for this sensor selection
            x, y, subj = get(part, sc)
            pred = predict_logits(model, x, 512, dev).argmax(1)
            r = compute_metrics(y, pred, detailed=True)
            r["per_subject_f1"] = per_group_f1(y, pred, subj)
            rob[part][sc] = r
        for sc, r in rob[part].items():
            r["f1_drop"] = rob[part]["full"]["macro_f1"] - r["macro_f1"]

    torch.save({"model_id": a.model, "hparams": hp, "in_channels": n_ch, "sensors": a.sensors,
                "state_dict": res.best_state, "run_id": run_id, "best_epoch": res.best_epoch}, out / "checkpoint.pt")
    pd.DataFrame(res.history).to_csv(out / "training_history.csv", index=False)
    save_json(rob, out / "robustness.json")
    save_json({"run_id": run_id, "val": rob["val"]["full"], "test": rob["test"]["full"],
               "best_epoch": res.best_epoch}, out / "metrics.json")
    save_json({"run_id": run_id, "model": a.model, "sensors": a.sensors, "channels": n_ch, "hparams": hp,
               "training": tcfg.to_dict(), "seed": a.seed, "window_len": WINDOW_LEN, "n_classes": NUM_CLASSES,
               "train_seconds": res.train_seconds, "device": str(dev),
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "note": "watch+phone experiment; not comparable to artifacts/runs unless --sensors watch"},
              out / "config.json")
    t = rob["test"]
    print(f"[eval] {run_id}: test acc {t['full']['accuracy']:.4f} F1 {t['full']['macro_f1']:.4f} | "
          + " ".join(f"{k}={v['macro_f1']:.3f}" for k, v in t.items() if k != "full"))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
