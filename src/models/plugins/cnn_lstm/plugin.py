"""CNN-LSTM for wearable HAR.

[B,100,6] -> transpose -> Conv1d blocks (Conv-BN-ReLU) -> Dropout -> transpose -> LSTM
-> final hidden state (embedding) -> Dropout -> Linear -> logits [B,7]
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class CNNLSTM(HARModelPlugin):
    MODEL_ID = "cnn_lstm"
    DISPLAY_NAME = "CNN-LSTM"
    DESCRIPTION = "Two Conv1D-BN-ReLU blocks extract local motion features; an LSTM models their temporal evolution."
    AUTHOR = "Sathvik Nookala"
    DEFAULT_HPARAMS = {
        "conv_channels": [64, 128],
        "kernel_size": 5,
        "conv_dropout": 0.3,
        "lstm_hidden": 128,
        "lstm_layers": 1,
        "bidirectional": False,
        "head_dropout": 0.3,
    }

    def __init__(self, **kw):
        super().__init__(**kw)
        h = self.hparams
        layers, c_in = [], self.in_channels
        for c_out in h["conv_channels"]:
            layers += [nn.Conv1d(c_in, c_out, h["kernel_size"], padding=h["kernel_size"] // 2),
                       nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        self.cnn = nn.Sequential(*layers)
        self.conv_dropout = nn.Dropout(h["conv_dropout"])
        self.lstm = nn.LSTM(c_in, h["lstm_hidden"], num_layers=h["lstm_layers"], batch_first=True,
                            bidirectional=h["bidirectional"],
                            dropout=h["conv_dropout"] if h["lstm_layers"] > 1 else 0.0)
        self.embed_dim = h["lstm_hidden"] * (2 if h["bidirectional"] else 1)
        self.head_dropout = nn.Dropout(h["head_dropout"])
        self.classifier = nn.Linear(self.embed_dim, self.num_classes)

    def _features(self, x: torch.Tensor):
        f = self.cnn(x.transpose(1, 2))                      # [B, C, T]
        seq, (h_n, _) = self.lstm(self.conv_dropout(f).transpose(1, 2))  # [B, T, H]
        if self.hparams["bidirectional"]:
            emb = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            emb = h_n[-1]                                    # final hidden state of top layer
        return f, seq, emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, emb = self._features(x)
        return self.classifier(self.head_dropout(emb))

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(x)[2]

    @torch.no_grad()
    def visualization_payload(self, x: torch.Tensor) -> dict[str, dict]:
        was = self.training
        self.eval()
        f, seq, emb = self._features(x[:1])
        self.train(was)
        f = f[0].cpu().numpy()
        top = f.var(axis=1).argsort()[::-1][:32]
        return {
            "CNN feature maps (32 most variable of %d filters)" % f.shape[0]: {
                "kind": "heatmap", "z": f[top], "x_label": "time step", "y_label": "filter"},
            "LSTM hidden state over time": {
                "kind": "heatmap", "z": seq[0].cpu().numpy().T, "x_label": "time step", "y_label": "hidden unit"},
            "Final embedding (classifier input)": {
                "kind": "bar", "labels": list(range(emb.shape[1])), "values": emb[0].cpu().numpy().tolist()},
        }
