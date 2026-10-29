"""Shared argument parsing for train_centralized.py / train_federated.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.constants import CONFIG_DIR, RUNS_DIR
from src.federated.engine import FLConfig
from src.models.registry import available_models, get_plugin
from src.training.trainer import TrainConfig


def _parse_hp(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--hp expects key=value, got '{it}'")
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def build_parser(federated: bool) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"plug-in MODEL_ID; installed: {', '.join(available_models())}")
    ap.add_argument("--clients", type=int, default=35,
                    help="number of training subjects (FL clients); nested subsets of configs/client_order.json")
    ap.add_argument("--client-missingness", choices=["full", "mixed"], default="full",
                    help="persistent per-subject training sensor setup")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "default.yaml")
    ap.add_argument("--hp", nargs="*", default=[], help="model hyper-parameters, e.g. --hp lstm_hidden=64")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--optimizer", choices=["adam", "adamw", "sgd"])
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--class-weighted", action="store_true")
    ap.add_argument("--modality-dropout", type=float, help="robust-variant augmentation probability")
    ap.add_argument("--variant", default=None, help="override the auto-derived variant tag")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--overwrite", action="store_true", help="retrain even if the exact run already exists")
    if federated:
        ap.add_argument("--method", choices=["fedavg", "fedprox"], required=True)
        ap.add_argument("--rounds", type=int)
        ap.add_argument("--local-epochs", type=int)
        ap.add_argument("--mu", type=float)
        ap.add_argument("--client-fraction", type=float)
        ap.add_argument("--patience-rounds", type=int)
    else:
        ap.add_argument("--epochs", type=int, help="max epochs")
        ap.add_argument("--patience", type=int)
    return ap


def resolve_configs(args, federated: bool) -> tuple[TrainConfig, FLConfig | None, dict, dict]:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    plugin = get_plugin(args.model)
    t = {**cfg["training"], **plugin.DEFAULT_TRAINING}
    for k_cli, k in (("lr", "lr"), ("batch_size", "batch_size"), ("optimizer", "optimizer"),
                     ("weight_decay", "weight_decay"), ("modality_dropout", "modality_dropout")):
        if getattr(args, k_cli, None) is not None:
            t[k] = getattr(args, k_cli)
    if args.class_weighted:
        t["class_weighted"] = True
    if not federated:
        if args.epochs is not None:
            t["max_epochs"] = args.epochs
        if args.patience is not None:
            t["patience"] = args.patience
    tcfg = TrainConfig(**t)
    fl = None
    if federated:
        f = dict(cfg["federated"])
        for k in ("rounds", "local_epochs", "mu", "client_fraction", "patience_rounds"):
            if getattr(args, k, None) is not None:
                f[k] = getattr(args, k)
        if args.method == "fedavg":
            f["mu"] = 0.0
        fl = FLConfig(method=args.method, **f)
    general = {"seed": args.seed if args.seed is not None else cfg["seed"],
               "device": args.device or cfg["device"], "threads": args.threads if args.threads is not None else cfg["threads"]}
    return tcfg, fl, _parse_hp(args.hp), general
