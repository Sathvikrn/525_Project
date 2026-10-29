from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.common import get_store, no_data_notice
from src.constants import CHANNELS, IDX_TO_NAME, MODALITIES, MODALITY_NAMES
from src.data.missing import channel_mask
from src.data.normalization import normalize
from src.visualization.theme import MODALITY_COLORS, style

DASHES = {"x": "solid", "y": "dash", "z": "dot"}


def modality_toggles(key: str) -> list[str]:
    st.markdown("**Sensors available to the model**")
    cols = st.columns(len(MODALITIES))
    return [m for i, m in enumerate(MODALITIES) if cols[i].toggle(MODALITY_NAMES[m], value=True, key=f"{key}_{m}")]


def window_picker(store, key: str, subjects=None) -> int:
    meta = store.meta
    subj_opts = sorted(meta.subject_id.unique()) if subjects is None else sorted(subjects)
    split_of = {s: p for p in ("train", "val", "test") for s in store.split[p]}
    c = st.columns([1, 1.4, 1])
    subj = c[0].selectbox("Subject", subj_opts, key=f"{key}_subj",
                          format_func=lambda s: f"{s} ({split_of.get(int(s), '?')})")
    acts = meta[meta.subject_id == subj].activity_idx.unique()
    act = c[1].selectbox("Activity", sorted(acts), format_func=lambda i: IDX_TO_NAME[i], key=f"{key}_act")
    rows = meta[(meta.subject_id == subj) & (meta.activity_idx == act)]
    w = c[2].number_input(f"Window (1-{len(rows)})", 1, len(rows), 1, key=f"{key}_win")
    return int(rows.index[int(w) - 1])


def trace_figure(x: np.ndarray, channels: list[int], title: str, y_title: str,
                 missing: set[str] = frozenset()) -> go.Figure:
    """One panel per modality (shared time axis); x/y/z distinguished by dash style."""
    t = np.arange(x.shape[0]) / 20.0
    mods = [m for m in MODALITIES if any(ci in MODALITIES[m] for ci in channels)]
    titles = [MODALITY_NAMES[m] + ("  -  MISSING (zeroed)" if m in missing else "") for m in mods]
    fig = make_subplots(rows=len(mods), cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=titles)
    for r, mod in enumerate(mods, 1):
        for ci in [c for c in channels if c in MODALITIES[mod]]:
            name = CHANNELS[ci]
            fig.add_trace(go.Scatter(x=t, y=x[:, ci], name=name, mode="lines",
                                     line=dict(color=MODALITY_COLORS[mod], width=2, dash=DASHES[name[-1]]),
                                     hovertemplate=f"{name}<br>t=%{{x:.2f}} s<br>%{{y:.3f}}<extra></extra>"),
                          row=r, col=1)
        fig.update_yaxes(title_text=y_title, row=r, col=1)
    fig.update_xaxes(title_text="time in window (s)", row=len(mods), col=1)
    fig.update_layout(title=title)
    style(fig, height=150 + 170 * len(mods))
    fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, x=1.01))
    return fig


def render() -> None:
    st.title("Sensor Explorer")
    store = get_store()
    if store is None:
        return no_data_notice()
    idx = window_picker(store, "sx")
    available = modality_toggles("sx")
    mode = st.radio("View", ["Original sensor signal", "Model input after sensor masking"], horizontal=True,
                    help="Original: raw measurements. Model input: train-fitted z-score, then unavailable "
                         "modalities set to zero - exactly the tensor a model receives.")
    ch_sel = st.multiselect("Channels to plot", CHANNELS, default=CHANNELS, key="sx_ch")
    channels = [CHANNELS.index(c) for c in ch_sel]

    raw = store.raw([idx])[0]
    mask = channel_mask(available)
    model_in = normalize(raw, store.norm) * mask
    m = store.meta.loc[idx]
    missing = [MODALITY_NAMES[k] for k in MODALITIES if k not in available]

    info = st.columns(5)
    info[0].metric("Subject", int(m.subject_id))
    info[1].metric("Activity", m.activity_name)
    info[2].metric("Window time", f"{m.start_timestamp:.2f}-{m.end_timestamp:.2f} s")
    info[3].metric("Window shape", f"[100, {len(CHANNELS)}]")
    info[4].metric("Active sensors", f"{len(available)}/{len(MODALITIES)}")
    st.caption("Missing modalities: " + (", ".join(missing) if missing else "none"))

    if not channels:
        st.info("Select at least one channel to plot.")
        return
    if mode.startswith("Original"):
        st.plotly_chart(trace_figure(raw, channels, "Original measurements (all sensors as recorded)", "raw units"),
                        use_container_width=True)
        if missing:
            st.caption("Sensor toggles do not change the original signal; switch to *Model input after sensor "
                       "masking* to see what the model receives.")
    else:
        st.plotly_chart(trace_figure(model_in, channels, "Model input: normalised, unavailable modalities zeroed",
                                     "z-score", missing={k for k in MODALITIES if k not in available}),
                        use_container_width=True)
        zeroed = [CHANNELS[i] for i in range(len(CHANNELS)) if mask[i] == 0]
        if zeroed:
            st.caption("Zeroed channels: " + ", ".join(f"`{c}`" for c in zeroed))
