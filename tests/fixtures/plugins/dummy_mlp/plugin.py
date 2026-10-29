"""A stand-in teammate plug-in used by the tests to prove drop-in support. It imports only
the shared base class - exactly what a teammate's TCN/1D-CNN/SNN would do."""
import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class DummyMLP(HARModelPlugin):
    MODEL_ID = "dummy_mlp"
    DISPLAY_NAME = "Dummy MLP (test plug-in)"
    DEFAULT_HPARAMS = {"hidden": 16}

    def __init__(self, **kw):
        super().__init__(**kw)
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(self.seq_len * self.in_channels, self.hparams["hidden"]),
                                  nn.BatchNorm1d(self.hparams["hidden"]), nn.ReLU())
        self.head = nn.Linear(self.hparams["hidden"], self.num_classes)

    def forward(self, x):
        return self.head(self.body(x))

    def compute_loss(self, logits, targets, inputs=None, class_weights=None):
        # custom loss hook (as an SNN would use): CE + tiny logit penalty
        return super().compute_loss(logits, targets, inputs, class_weights) + 1e-4 * logits.pow(2).mean()
