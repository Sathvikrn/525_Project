"""The shared model contract every architecture plug-in implements.

External contract (enforced by the registry's self-check):
    input  x : float tensor [B, 100, 6] (watch acc + gyro), normalised, canonical channel order, missing
               modalities already zeroed by the shared missing-sensor engine
    output   : raw logits [B, 7]

Everything else - training, FedAvg/FedProx, metrics, robustness, dashboard - only talks to
this interface, never to a concrete architecture.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import NUM_CHANNELS, NUM_CLASSES, WINDOW_LEN


class HARModelPlugin(nn.Module):
    # ---- required class attributes (set in each plug-in) ----
    MODEL_ID: str = ""          # e.g. "tcn" - used in run IDs and CLI flags
    DISPLAY_NAME: str = ""      # e.g. "Temporal Convolutional Network"
    DESCRIPTION: str = ""
    AUTHOR: str = ""
    # default hyper-parameters; CLI `--hp key=value` overrides these
    DEFAULT_HPARAMS: dict[str, Any] = {}
    # optional per-model optimiser defaults (model-specific optimisation may differ when justified)
    DEFAULT_TRAINING: dict[str, Any] = {}

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = NUM_CHANNELS,
                 seq_len: int = WINDOW_LEN, **hparams: Any):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.seq_len = seq_len
        unknown = set(hparams) - set(self.DEFAULT_HPARAMS)
        if unknown:
            raise ValueError(f"{self.MODEL_ID}: unknown hyper-parameters {sorted(unknown)}; "
                             f"valid: {sorted(self.DEFAULT_HPARAMS)}")
        self.hparams: dict[str, Any] = {**self.DEFAULT_HPARAMS, **hparams}

    # ---- required ----
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B,100,6] -> [B,7]
        raise NotImplementedError

    # ---- shared conveniences (normally not overridden) ----
    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        was_training = self.training
        self.eval()
        x = torch.as_tensor(x, dtype=torch.float32, device=self._device())
        p = F.softmax(self(x), dim=-1)
        self.train(was_training)
        return p

    @torch.no_grad()
    def predict(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self.predict_proba(x).argmax(-1)

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor, inputs: torch.Tensor | None = None,
                     class_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Training loss. Override for e.g. SNN spike-rate regularisation. FedProx adds its
        proximal term on top of whatever this returns."""
        return F.cross_entropy(logits, targets, weight=class_weights)

    # ---- optional extensions ----
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor | None:
        """Return the representation fed to the classifier [B, D], or None if unsupported."""
        return None

    def visualization_payload(self, x: torch.Tensor) -> dict[str, dict]:
        """Optional model-specific visualisations for ONE input window ``x`` [1,100,6].

        Return ``{title: item}`` where item is one of
            {"kind": "heatmap", "z": 2-D array, "x_label": str, "y_label": str}
            {"kind": "lines",   "y": 2-D array [series, time], "series": [names], "x_label": str}
            {"kind": "raster",  "spikes": 2-D 0/1 array [neurons, time]}
            {"kind": "bar",     "labels": [...], "values": [...]}
            {"kind": "text",    "text": str}
        The dashboard renders these generically; no dashboard edits are needed.
        """
        return {}

    def metadata(self) -> dict[str, Any]:
        return {"model_id": self.MODEL_ID, "display_name": self.DISPLAY_NAME, "description": self.DESCRIPTION,
                "author": self.AUTHOR, "hparams": dict(self.hparams), "n_parameters": count_parameters(self)}

    def _device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only))
