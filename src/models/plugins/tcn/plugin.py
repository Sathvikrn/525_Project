"""Anthony Wilson's notebook TCN, adapted to the shared interface."""

import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class CausalConv1d(nn.Module):
    """Left padding preserves length without using future samples."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x):
        x = nn.functional.pad(x, (self.left_padding, 0))
        return self.conv(x)


class TemporalBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels,
        kernel_size, dilation, dropout
    ):
        super().__init__()

        self.network = nn.Sequential(
            CausalConv1d(
                in_channels, out_channels, kernel_size, dilation
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(
                out_channels, out_channels, kernel_size, dilation
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.network(x) + self.residual(x))


class ActivityTCN(HARModelPlugin):
    MODEL_ID = "tcn"
    DISPLAY_NAME = "TCN"
    DESCRIPTION = (
        "Residual causal temporal convolutions with increasing dilation, "
        "global average pooling, and a linear classifier."
    )
    AUTHOR = "Anthony Wilson"

    DEFAULT_HPARAMS = {
        "hidden_channels": 16,
        "kernel_size": 3,
        "dilations": [1, 2, 4, 8, 16],
        "dropout": 0.2,
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        h = self.hparams

        if h["hidden_channels"] < 1 or h["kernel_size"] < 1:
            raise ValueError("Channel count and kernel size must be positive.")
        if not h["dilations"] or any(d < 1 for d in h["dilations"]):
            raise ValueError("Provide at least one positive dilation.")

        blocks = []
        current_channels = self.in_channels

        for dilation in h["dilations"]:
            blocks.append(
                TemporalBlock(
                    current_channels,
                    h["hidden_channels"],
                    h["kernel_size"],
                    dilation,
                    h["dropout"],
                )
            )
            current_channels = h["hidden_channels"]

        self.features = nn.Sequential(*blocks)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(h["hidden_channels"], self.num_classes),
        )

        # Receptive field of a final temporal feature, before pooling.
        self.receptive_field = (
            1
            + 2 * (h["kernel_size"] - 1) * sum(h["dilations"])
        )

    def forward(self, x):
        # Shared input [batch, time, channels] -> Conv1d layout.
        x = x.transpose(1, 2)
        return self.classifier(self.features(x))

    @torch.no_grad()
    def extract_embedding(self, x):
        features = self.features(x.transpose(1, 2))
        return self.classifier[0](features).flatten(1)

    @torch.no_grad()
    def visualization_payload(self, x):
        was_training = self.training
        self.eval()
        try:
            embedding = self.extract_embedding(x[:1])[0].cpu().tolist()
        finally:
            self.train(was_training)

        return {
            "TCN pooled features": {
                "kind": "bar",
                "labels": list(range(len(embedding))),
                "values": embedding,
            }
        }
