"""Per-channel z-score normalisation fitted on training-subject windows only.

Statistics are computed from per-subject sufficient statistics (count, sum, sum of squares),
which is exactly what a federated statistics round would aggregate - so the same values can be
obtained without pooling raw windows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.constants import ARTIFACTS_DIR, CHANNELS
from src.utils import load_json, save_json

NORM_PATH = ARTIFACTS_DIR / "normalization.json"


def fit_normalization(X: np.ndarray, subject_ids: np.ndarray, train_subjects: list[int],
                      window_mask: np.ndarray | None = None) -> dict:
    """X: [N, T, C] raw windows (may be a memmap); subject_ids: [N]."""
    sel = np.isin(subject_ids, train_subjects)
    if window_mask is not None:
        sel &= window_mask
    n = 0
    s = np.zeros(X.shape[-1], np.float64)
    ss = np.zeros(X.shape[-1], np.float64)
    used_subjects = []
    for subj in sorted(set(int(v) for v in subject_ids[sel])):
        idx = np.where(sel & (subject_ids == subj))[0]
        xs = np.asarray(X[idx], dtype=np.float64).reshape(-1, X.shape[-1])
        n += xs.shape[0]
        s += xs.sum(0)
        ss += (xs ** 2).sum(0)
        used_subjects.append(subj)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    std = np.where(std < 1e-8, 1.0, std)
    return {
        "channels": CHANNELS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "fitted_on": "train",
        "fitted_subjects": used_subjects,
        "n_samples": int(n),
        "n_windows": int(sel.sum()),
    }


def save_normalization(stats: dict, path: Path = NORM_PATH) -> None:
    save_json(stats, path)


def load_normalization(path: Path = NORM_PATH) -> dict:
    return load_json(path)


def normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    return ((np.asarray(x, np.float32) - mean) / std).astype(np.float32)
