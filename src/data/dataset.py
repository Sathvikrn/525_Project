"""Shared data interface used by every trainer, the FL engine, evaluation and the dashboard.

``WindowStore`` wraps the memory-mapped window array and its metadata, applies the frozen
train-only normalisation and the shared missing-sensor masks, and hands out tensors in the
canonical [B, 100, 12] layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.constants import PROCESSED_DIR
from src.data.missing import scenario_mask
from src.data.normalization import NORM_PATH, load_normalization, normalize
from src.data.split import SPLIT_PATH, load_split

# Optional within-client time-wise holdout for the training subjects (frozen data policy):
# in every (subject, activity, segment) recording the last ceil(10%) windows are the client's
# local holdout, and the window just before them is a discarded gap so train/holdout are never
# adjacent. Global validation/test are always the separate unseen subjects.
LOCAL_HOLDOUT_FRAC = 0.1
LOCAL_HOLDOUT_GAP = 1


def assign_roles(meta: pd.DataFrame, split: dict, frac: float = LOCAL_HOLDOUT_FRAC,
                 gap: int = LOCAL_HOLDOUT_GAP) -> np.ndarray:
    """Return per-window role: train | local_holdout | gap | val | test."""
    roles = np.full(len(meta), "", dtype=object)
    subj = meta.subject_id.to_numpy()
    roles[np.isin(subj, split["val"])] = "val"
    roles[np.isin(subj, split["test"])] = "test"
    tr = np.isin(subj, split["train"])
    roles[tr] = "train"
    if frac > 0:
        m = meta[tr]
        n = m.groupby(["subject_id", "activity", "segment"]).window_id.transform("count").to_numpy()
        pos = m.groupby(["subject_id", "activity", "segment"]).cumcount().to_numpy()
        n_hold = np.ceil(n * frac).astype(int)
        n_hold = np.where(n >= 2 * (gap + 1), n_hold, 0)  # tiny recordings: keep all for training
        r = np.where(pos >= n - n_hold, "local_holdout", np.where(pos >= n - n_hold - gap, "gap", "train"))
        r = np.where(n_hold == 0, "train", r)
        roles[np.where(tr)[0]] = r
    assert (roles != "").all()
    return roles


@dataclass
class Batch:
    x: np.ndarray  # normalised (and masked) [N, 100, 12]
    y: np.ndarray  # [N]
    meta: pd.DataFrame


class WindowStore:
    def __init__(self, processed_dir: Path = PROCESSED_DIR, split_path: Path = SPLIT_PATH,
                 norm_path: Path = NORM_PATH, load_norm: bool = True):
        self.dir = Path(processed_dir)
        self.X = np.load(self.dir / "windows_X.npy", mmap_mode="r")
        self.y = np.load(self.dir / "windows_y.npy")
        self.meta = pd.read_parquet(self.dir / "windows_meta.parquet")
        self.split = load_split(split_path)
        self.norm = load_normalization(norm_path) if load_norm else None
        self.meta["role"] = assign_roles(self.meta, self.split)

    @cached_property
    def subject_ids(self) -> np.ndarray:
        return self.meta.subject_id.to_numpy()

    def indices(self, subjects: list[int] | None = None, roles: tuple[str, ...] | None = None) -> np.ndarray:
        sel = np.ones(len(self.meta), bool)
        if subjects is not None:
            sel &= np.isin(self.subject_ids, list(subjects))
        if roles is not None:
            sel &= self.meta.role.isin(roles).to_numpy()
        return np.where(sel)[0]

    def get(self, idx: np.ndarray, scenario: str | None = "full", mask: np.ndarray | None = None) -> Batch:
        idx = np.asarray(idx)
        x = normalize(self.X[idx], self.norm)
        m = mask if mask is not None else (scenario_mask(scenario) if scenario else None)
        if m is not None:
            x = x * m.astype(np.float32)
        return Batch(x=x, y=self.y[idx], meta=self.meta.iloc[idx])

    def raw(self, idx) -> np.ndarray:
        return np.asarray(self.X[idx], np.float32)

    def split_indices(self, part: str) -> np.ndarray:
        if part == "train":
            return self.indices(self.split["train"], roles=("train",))
        if part == "local_holdout":
            return self.indices(self.split["train"], roles=("local_holdout",))
        if part in ("val", "test"):
            return self.indices(self.split[part])
        raise ValueError(part)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.asarray(y, np.int64)))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None, drop_last=False)
