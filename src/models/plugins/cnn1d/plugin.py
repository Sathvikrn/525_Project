"""Anthony Wilson's notebook 1D-CNN, adapted to the shared interface."""

import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class ActivityCNN(HARModelPlugin):
    MODEL_ID = "cnn1d"
    DISPLAY_NAME = "1D CNN"
    DESCRIPTION = (
        "Two temporal convolutions with max pooling and global average "
        "pooling, followed by dropout and a linear classifier."
    )
    AUTHOR = "Anthony Wilson"

    DEFAULT_HPARAMS = {
        "conv_channels": [32, 64],
        "kernel_size": 5,
        "pool_size": 2,
        "dropout": 0.2,
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        h = self.hparams

        channels = h["conv_channels"]
        kernel = h["kernel_size"]

        if len(channels) != 2:
            raise ValueError("conv_channels must contain exactly two sizes.")
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        self.features = nn.Sequential(
            nn.Conv1d(
                self.in_channels,
                channels[0],
                kernel_size=kernel,
                padding=kernel // 2,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=h["pool_size"]),
            nn.Conv1d(
                channels[0],
                channels[1],
                kernel_size=kernel,
                padding=kernel // 2,
            ),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(h["dropout"]),
            nn.Linear(channels[1], self.num_classes),
        )

    def forward(self, x):
        # Shared input: [batch, time, channels].
        # Conv1d input: [batch, channels, time].
        x = x.transpose(1, 2)
        return self.classifier(self.features(x))

    @torch.no_grad()
    def extract_embedding(self, x):
        # Representation before classifier dropout and the final linear layer.
        return self.features(x.transpose(1, 2)).flatten(1)

    @torch.no_grad()
    def visualization_payload(self, x):
        embedding = self.extract_embedding(x[:1])[0].cpu().tolist()
        return {
            "CNN pooled features": {
                "kind": "bar",
                "labels": list(range(len(embedding))),
                "values": embedding,
            }
        }
