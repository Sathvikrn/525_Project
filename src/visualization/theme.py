"""Chart colours and Plotly helpers. Colours follow the entity (a model always has the same
hue), assigned in a fixed categorical order."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = {"cnn_lstm": CATEGORICAL[0], "cnn1d": CATEGORICAL[1], "tcn": CATEGORICAL[2], "snn": CATEGORICAL[6]}
METHOD_COLORS = {"centralized": CATEGORICAL[0], "fedavg": CATEGORICAL[1], "fedprox": CATEGORICAL[2]}
MODALITY_COLORS = {"watch_acc": CATEGORICAL[0],
                   "watch_gyro": CATEGORICAL[1]}
SCENARIO_GROUP_COLORS = {"full": "#2a78d6", "single modality missing": "#8fb8ea",
                         "whole device missing": "#eb6834", "sensor type only": "#b3b2ad"}
NEUTRAL = "#8a8984"


def model_color(model_id: str, i: int = 0) -> str:
    return MODEL_COLORS.get(model_id, CATEGORICAL[(4 + i) % len(CATEGORICAL)])


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      showlegend=legend, legend=dict(orientation="h", yanchor="top", y=-0.28, x=0),
                      hoverlabel=dict(font_size=12), font=dict(size=13))
    fig.update_xaxes(showgrid=False, linecolor="#d4d3cf")
    fig.update_yaxes(gridcolor="#ecebe8", zeroline=False)
    return fig


def heatmap(z: np.ndarray, x_label: str = "", y_label: str = "", colorscale: str = "Blues",
            x=None, y=None, zmin=None, zmax=None, text_fmt: str | None = None) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               texttemplate=text_fmt, hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>"))
    fig.update_layout(xaxis_title=x_label, yaxis_title=y_label)
    return style(fig, legend=False)
