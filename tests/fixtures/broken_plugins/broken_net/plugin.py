import torch.nn as nn

from src.models.base import HARModelPlugin


class BrokenNet(HARModelPlugin):
    MODEL_ID = "broken_net"
    DISPLAY_NAME = "Wrong output shape"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.lin = nn.Linear(6, 5)

    def forward(self, x):
        return self.lin(x[:, -1])  # [B,5] - violates the [B,7] contract
