"""TEAMMATE PLUG-IN TEMPLATE  (this folder is ignored because its name starts with "_")

How to add your model - no other file in the project needs to change:

  1. Copy this folder:      src/models/plugins/_template  ->  src/models/plugins/<your_id>
                            (use the reserved slot names: cnn1d, tcn, snn)
  2. Rename the class and set MODEL_ID to the same id as the folder (e.g. "tcn").
  3. Implement __init__ (build layers from self.hparams) and forward().
  4. Contract:  forward(x) takes x of shape [B, 100, 6]: 100 time steps (5 s at 20 Hz) x 6 channels
                (watch_acc_x, watch_acc_y, watch_acc_z, watch_gyro_x, watch_gyro_y, watch_gyro_z),
                already normalised, with any missing sensor already ZEROED by the shared engine.
                It returns RAW LOGITS of shape [B, 7] (7 activities). Do not apply softmax.
                Do not remove/mask sensors or normalise yourself.
  5. Optional:  extract_embedding(x) -> [B, D]    (enables the Representations page)
                compute_loss(logits, targets, inputs, class_weights)  (e.g. SNN regularisers)
                visualization_payload(x) -> dict  (extra plots on the Inference page)
                DEFAULT_TRAINING = {"lr": ..., "batch_size": ...}  (model-specific optimiser defaults)
  6. Check:     python scripts/check_plugins.py          -> your id must say "ok"
                python -m pytest -q                      -> also trains every installed plug-in for one step
  7. Train:     python scripts/run_prelim.py --model <your_id>   (3 seeds + results table, the prelim protocol)
  8. Restart:   streamlit run app.py   -> your model appears on every page.

Full walkthrough with git commands: TEAMMATES.md in the project root.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class MyModel(HARModelPlugin):
    MODEL_ID = ""                       # <-- REQUIRED: e.g. "tcn". Empty = not registered.
    DISPLAY_NAME = "My Model"           # <-- shown in the dashboard
    DESCRIPTION = "One sentence describing the architecture."
    AUTHOR = "Your name"
    DEFAULT_HPARAMS = {                 # every constructor hyper-parameter, with defaults
        "hidden": 64,
        "dropout": 0.2,
    }
    DEFAULT_TRAINING = {}               # e.g. {"lr": 1e-3}; leave empty for project defaults

    def __init__(self, **kw):
        super().__init__(**kw)          # sets self.hparams, self.num_classes, self.in_channels, self.seq_len
        h = self.hparams
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.seq_len * self.in_channels, h["hidden"]),
            nn.ReLU(),
            nn.Dropout(h["dropout"]),
        )
        self.classifier = nn.Linear(h["hidden"], self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # [B,100,6] -> [B,7]
        return self.classifier(self.net(x))

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:  # optional
        return self.net(x)

    # SNN example (optional):
    # def compute_loss(self, logits, targets, inputs=None, class_weights=None):
    #     ce = super().compute_loss(logits, targets, inputs, class_weights)
    #     return ce + 1e-3 * self._last_spike_rate
    #
    # def visualization_payload(self, x):
    #     return {"Spike raster": {"kind": "raster", "spikes": spikes_np},
    #             "Membrane potential": {"kind": "lines", "y": v_np, "series": names, "x_label": "time step"}}
