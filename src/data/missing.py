"""The single, shared missing-sensor engine.

Fair-baseline policy (identical for every architecture): normalise first, then set the
channels of unavailable modalities to exactly zero. Input shape stays [B, 100, 6].
Models never implement their own sensor removal.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

from src.constants import MODALITIES, NUM_CHANNELS

ALL_MODALITIES = list(MODALITIES)

# scenario -> modalities that are AVAILABLE (watch-only protocol: 2 modalities)
SCENARIOS: dict[str, list[str]] = {
    "full": ["watch_acc", "watch_gyro"],
    "watch_acc_missing": ["watch_gyro"],
    "watch_gyro_missing": ["watch_acc"],
}
SCENARIO_LABELS: dict[str, str] = {
    "full": "Full (accelerometer + gyroscope)",
    "watch_acc_missing": "Accelerometer missing (gyro only)",
    "watch_gyro_missing": "Gyroscope missing (accel only)",
}
SCENARIO_GROUP: dict[str, str] = {
    "full": "full",
    "watch_acc_missing": "single modality missing",
    "watch_gyro_missing": "single modality missing",
}


def channel_mask(available: Iterable[str]) -> np.ndarray:
    """Float mask of shape [C]: 1 for channels of available modalities, 0 otherwise."""
    available = list(available)
    unknown = set(available) - set(MODALITIES)
    if unknown:
        raise ValueError(f"unknown modalities: {sorted(unknown)}")
    m = np.zeros(NUM_CHANNELS, np.float32)
    for mod in available:
        m[MODALITIES[mod]] = 1.0
    return m


def scenario_mask(scenario: str) -> np.ndarray:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}'; options: {list(SCENARIOS)}")
    return channel_mask(SCENARIOS[scenario])


def modality_availability(scenario: str) -> np.ndarray:
    """Four-element availability vector in MODALITIES order."""
    return np.array([m in SCENARIOS[scenario] for m in ALL_MODALITIES], np.float32)


def apply_mask(x, mask):
    """Zero unavailable channels of normalised input x [..., C]. Works for numpy and torch."""
    if isinstance(x, torch.Tensor):
        m = torch.as_tensor(mask, dtype=x.dtype, device=x.device)
        return x * m
    return x * np.asarray(mask, dtype=x.dtype)


def apply_scenario(x, scenario: str):
    return apply_mask(x, scenario_mask(scenario))


def random_modality_dropout(x: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-time augmentation (robust-variant only): drop each modality independently with
    probability p per sample, never dropping all of them."""
    b = x.shape[0]
    keep = (torch.rand(b, len(ALL_MODALITIES), generator=generator) >= p).float()
    none_left = keep.sum(1) == 0
    if none_left.any():
        idx = torch.randint(0, len(ALL_MODALITIES), (int(none_left.sum()),), generator=generator)
        keep[none_left, idx] = 1.0
    ch = torch.zeros(b, NUM_CHANNELS)
    for j, mod in enumerate(ALL_MODALITIES):
        ch[:, MODALITIES[mod]] = keep[:, j:j + 1]
    return x * ch.to(x.device, x.dtype).unsqueeze(1)
