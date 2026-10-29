"""Deterministic, coverage-aware subject split and FL client ordering.

Split rule: subjects whose activities are all present as windows are eligible
for validation/test. Eligible subjects are shuffled with ``SPLIT_SEED``; the first 8 go to
validation, the next 8 to test, and every remaining subject (including all subjects with
incomplete coverage) goes to training. The split is frozen in ``configs/subject_split.json``.

Client order: the 35 training subjects are permuted once with ``SPLIT_SEED``; an FL run with
N clients uses the first N (so 5 ⊂ 10 ⊂ 20 ⊂ 35). For MIXED client missingness, client at
position i gets ``MIXED_CONDITION_POOL[i % len(pool)]``, so each subject's sensor condition is the same
in every run and every architecture. Frozen in ``configs/client_order.json``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (ACTIVITY_CODES, CONFIG_DIR, N_TEST_SUBJECTS, N_TRAIN_SUBJECTS,
                           N_VAL_SUBJECTS, SPLIT_SEED)
from src.utils import load_json, save_json

SPLIT_PATH = CONFIG_DIR / "subject_split.json"
CLIENT_ORDER_PATH = CONFIG_DIR / "client_order.json"

MIXED_CONDITION_POOL = [
    "full",
    "watch_gyro_missing",
    "watch_acc_missing",
]


def make_split(meta: pd.DataFrame, seed: int = SPLIT_SEED, n_val: int = N_VAL_SUBJECTS,
               n_test: int = N_TEST_SUBJECTS, expected_train: int | None = N_TRAIN_SUBJECTS) -> dict:
    subjects = sorted(int(s) for s in meta.subject_id.unique())
    cov = meta.groupby("subject_id").activity.nunique()
    eligible = sorted(int(s) for s in cov[cov == len(ACTIVITY_CODES)].index)
    if len(eligible) < n_val + n_test:
        raise RuntimeError(f"only {len(eligible)} subjects have full coverage")
    rng = np.random.default_rng(seed)
    perm = [int(s) for s in rng.permutation(eligible)]
    val = sorted(perm[:n_val])
    test = sorted(perm[n_val:n_val + n_test])
    train = sorted(set(subjects) - set(val) - set(test))
    if expected_train is not None and len(train) != expected_train:
        raise RuntimeError(f"expected {expected_train} train subjects, got {len(train)}")
    coverage = {name: sorted(meta[meta.subject_id.isin(ids)].activity.unique().tolist())
                for name, ids in (("train", train), ("val", val), ("test", test))}
    return {
        "seed": seed,
        "rule": __doc__.split("Client order:")[0].strip(),
        "train": train, "val": val, "test": test,
        "incomplete_coverage_subjects": sorted(set(subjects) - set(eligible)),
        "activities_covered": {k: len(v) for k, v in coverage.items()},
        "windows": {name: int(meta.subject_id.isin(ids).sum())
                    for name, ids in (("train", train), ("val", val), ("test", test))},
    }


def make_client_order(split: dict, seed: int = SPLIT_SEED) -> dict:
    rng = np.random.default_rng(seed + 1)
    order = [int(s) for s in rng.permutation(split["train"])]
    return {
        "seed": seed,
        "rule": "Clients=N uses the first N subjects of `order` (nested subsets).",
        "order": order,
        "mixed_condition_pool": MIXED_CONDITION_POOL,
        "mixed_assignment": {str(s): MIXED_CONDITION_POOL[i % len(MIXED_CONDITION_POOL)] for i, s in enumerate(order)},
    }


def load_split(path: Path = SPLIT_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/preprocess.py` first")
    return load_json(path)


def load_client_order(path: Path = CLIENT_ORDER_PATH) -> dict:
    return load_json(path)


def select_clients(n_clients: int, client_order: dict | None = None) -> list[int]:
    order = (client_order or load_client_order())["order"]
    if not 1 <= n_clients <= len(order):
        raise ValueError(f"n_clients must be in [1, {len(order)}]")
    return list(order[:n_clients])


def client_conditions(clients: list[int], missingness: str, client_order: dict | None = None) -> dict[int, str]:
    """Persistent per-client sensor condition for FL training (FULL or MIXED)."""
    if missingness == "full":
        return {c: "full" for c in clients}
    if missingness == "mixed":
        assign = (client_order or load_client_order())["mixed_assignment"]
        return {c: assign[str(c)] for c in clients}
    raise ValueError(f"unknown client missingness '{missingness}' (expected full|mixed)")


def save_split_files(split: dict, client_order: dict) -> None:
    save_json(split, SPLIT_PATH)
    save_json(client_order, CLIENT_ORDER_PATH)
