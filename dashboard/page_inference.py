from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from dashboard.common import get_model, get_store, missing_run_notice, no_data_notice, run_json, run_selector
from dashboard.page_sensors import modality_toggles, window_picker
from src.constants import IDX_TO_NAME, MODALITY_NAMES, NUM_CLASSES
from src.data.missing import channel_mask
from src.visualization.theme import CATEGORICAL, NEUTRAL, heatmap, style


def render_payload(payload: dict) -> None:
    """Generic renderer for optional plug-in visualisations (see HARModelPlugin.visualization_payload)."""
    for title, item in payload.items():
        kind = item.get("kind")
        if kind == "heatmap":
            fig = heatmap(np.asarray(item["z"]), item.get("x_label", ""), item.get("y_label", ""), colorscale="RdBu_r")
        elif kind == "lines":
            y = np.asarray(item["y"])
            fig = go.Figure([go.Scatter(y=row, mode="lines", name=str(n), line=dict(width=2))
                             for row, n in zip(y, item.get("series", range(len(y))))])
            fig.update_layout(xaxis_title=item.get("x_label", ""))
            fig = style(fig)
        elif kind == "raster":
            s = np.asarray(item["spikes"])
            n, t = np.nonzero(s)
            fig = style(go.Figure(go.Scattergl(x=t, y=n, mode="markers", marker=dict(size=4, color=CATEGORICAL[0]))),
                        legend=False)
            fig.update_layout(xaxis_title="time step", yaxis_title="neuron")
        elif kind == "bar":
            fig = style(go.Figure(go.Bar(x=item["labels"], y=item["values"], marker_color=CATEGORICAL[0])), legend=False)
        elif kind == "text":
            st.markdown(f"**{title}**  \n{item['text']}")
            continue
        else:
            continue
        fig.update_layout(title=title)
        st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title("Inference")
    store = get_store()
    if store is None:
        return no_data_notice()
    st.markdown("**1 · Trained model** - the checkpoint must match every field exactly.")
    spec, path = run_selector("inf")
    if path is None:
        return missing_run_notice(spec)
    cfg = run_json(path, "config.json")
    st.caption(f"Loaded `{spec.run_id}` · trained with FL-training sensor setup **{spec.missingness.upper()}** · "
               f"best {'epoch ' + str(cfg['result'].get('best_epoch')) if spec.method == 'centralized' else 'round ' + str(cfg['result'].get('best_round'))}")
    model = get_model(str(path), (Path(path) / "checkpoint.pt").stat().st_mtime)

    st.markdown("**2 · Input window** (validation/test subjects only - never seen in training)")
    idx = window_picker(store, "inf", subjects=store.split["test"] + store.split["val"])
    st.markdown("**3 · Inference-time sensor availability** (independent of the training setup above)")
    available = modality_toggles("inf")
    if not available:
        st.warning("All sensors are off - the model input is all zeros.")

    full = store.get([idx], "full")
    masked_x = full.x * channel_mask(available)
    with torch.no_grad():
        p_full = model.predict_proba(torch.from_numpy(full.x))[0].numpy()
        p_mask = model.predict_proba(torch.from_numpy(masked_x))[0].numpy()
    ref = int(full.y[0])

    c = st.columns(3)
    c[0].metric("Reference activity", IDX_TO_NAME[ref])
    pf, pm = int(p_full.argmax()), int(p_mask.argmax())
    c[1].metric("Prediction · all sensors", IDX_TO_NAME[pf])
    c[1].caption(f"confidence {100 * p_full[pf]:.1f}%")
    c[2].metric("Prediction · selected sensors", IDX_TO_NAME[pm])
    c[2].caption(f"confidence {100 * p_mask[pm]:.1f}%")
    ok = lambda p: "correct" if p == ref else "wrong"  # noqa: E731
    missing = [MODALITY_NAMES[m] for m in MODALITY_NAMES if m not in available]
    st.caption(f"All sensors: {ok(pf)} · Selected sensors ({'missing: ' + ', '.join(missing) if missing else 'none missing'}): {ok(pm)}")

    k = st.slider("Top-k classes", 3, NUM_CLASSES, 5)
    top = np.argsort(-np.maximum(p_full, p_mask))[:k][::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[IDX_TO_NAME[i] for i in top], x=p_full[top], orientation="h", name="All sensors",
                         marker_color=NEUTRAL, hovertemplate="%{y}: %{x:.3f}<extra>all sensors</extra>"))
    fig.add_trace(go.Bar(y=[IDX_TO_NAME[i] for i in top], x=p_mask[top], orientation="h", name="Selected sensors",
                         marker_color=CATEGORICAL[0], hovertemplate="%{y}: %{x:.3f}<extra>selected sensors</extra>"))
    fig.update_layout(barmode="group", xaxis_title="class probability", xaxis_range=[0, 1], bargap=0.25)
    st.plotly_chart(style(fig, height=120 + 38 * k), use_container_width=True)

    with st.expander("Model internals for this window (plug-in visualisations)"):
        payload = model.visualization_payload(torch.from_numpy(masked_x))
        if payload:
            st.caption("Computed on the masked input (selected sensors).")
            render_payload(payload)
        else:
            st.info("This model plug-in does not provide extra visualisations.")
