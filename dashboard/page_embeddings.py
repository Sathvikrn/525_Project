from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import missing_run_notice, run_selector
from src.visualization.theme import CATEGORICAL, style


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def render() -> None:
    st.title("Movement Representations")
    st.markdown("Learned representations (the vector fed to the classifier) for **walking, jogging and stairs** "
                "windows of the unseen test subjects, under different inference-time sensor conditions. These are "
                "learned *motion signatures*; SIDDHA has no gait ground truth (stride length, pathology), so no "
                "clinical interpretation is made.")
    spec, path = run_selector("emb")
    if path is None:
        return missing_run_notice(spec)
    p = Path(path) / "embeddings.parquet"
    if not p.exists():
        st.info("Embeddings have not been computed for this run:")
        st.code(f"python scripts/compute_embeddings.py --run-id {spec.run_id}", language="bash")
        return
    df = _load(str(p), p.stat().st_mtime)
    c = st.columns(4)
    proj = c[0].radio("Projection", [x for x in ("PCA", "UMAP") if f"{x.lower()}_1" in df], horizontal=True)
    color = c[1].selectbox("Colour by", ["activity", "subject_id", "scenario_label", "correct"],
                           format_func=lambda s: {"activity": "Activity", "subject_id": "Subject",
                                                  "scenario_label": "Sensor condition", "correct": "Prediction correct"}[s])
    acts = c[2].multiselect("Activities", sorted(df.activity.unique()), default=sorted(df.activity.unique()))
    scs = c[3].multiselect("Sensor conditions", list(dict.fromkeys(df.scenario_label)), default=[df.scenario_label.iloc[0]])
    subjects = st.multiselect("Subjects", sorted(df.subject_id.unique()), default=sorted(df.subject_id.unique()))
    d = df[df.activity.isin(acts) & df.scenario_label.isin(scs) & df.subject_id.isin(subjects)].copy()
    if d.empty:
        st.info("Nothing selected.")
        return
    d["subject_id"] = d.subject_id.astype(str)
    k = proj.lower()
    fig = px.scatter(d, x=f"{k}_1", y=f"{k}_2", color=color, symbol="scenario_label" if len(scs) > 1 else None,
                     color_discrete_sequence=CATEGORICAL + px.colors.qualitative.Safe,
                     hover_data={"subject_id": True, "activity": True, "scenario_label": True, "correct": True,
                                 f"{k}_1": False, f"{k}_2": False})
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white"), opacity=0.85))
    fig.update_layout(xaxis_title=f"{proj} 1", yaxis_title=f"{proj} 2")
    st.plotly_chart(style(fig, height=560), use_container_width=True)
    if proj == "PCA":
        st.caption("PCA is fitted on full-sensor embeddings and applied to all conditions, so shifts under "
                   "missing sensors are directly visible.")
