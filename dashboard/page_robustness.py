from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import missing_run_notice, run_json, run_selector
from src.constants import IDX_TO_NAME
from src.data.missing import SCENARIO_GROUP, SCENARIO_LABELS
from src.visualization.theme import SCENARIO_GROUP_COLORS, heatmap, style


def render() -> None:
    st.title("Missing-Sensor Robustness")
    st.markdown("Each trained model is evaluated on the unseen subjects with **inference-time** sensor loss: "
                "the listed modalities are zeroed after normalisation. F1 drop = F1(full) - F1(scenario); "
                "retention = F1(scenario) / F1(full).")
    spec, path = run_selector("rob")
    if path is None:
        return missing_run_notice(spec)
    rob = run_json(path, "robustness.json")
    if rob is None:
        st.warning("No robustness results for this run yet:")
        st.code(f"python evaluate_robustness.py --run-id {spec.run_id}", language="bash")
        return
    part = st.radio("Evaluation subjects", ["test", "val"], horizontal=True,
                    format_func=lambda p: {"test": "Test (8 subjects)", "val": "Validation (8 subjects)"}[p])
    r = rob[part]
    df = pd.DataFrame([{"Scenario": SCENARIO_LABELS[s], "Group": SCENARIO_GROUP[s], "Accuracy": m["accuracy"],
                        "Macro-F1": m["macro_f1"], "F1 drop": m["f1_drop"], "Retention": m["retention"],
                        "Worst-subject F1": m["per_subject_f1"]["worst"]} for s, m in r.items()])
    st.dataframe(df.style.format({"Accuracy": "{:.3f}", "Macro-F1": "{:.3f}", "F1 drop": "{:+.3f}",
                                  "Retention": "{:.1%}", "Worst-subject F1": "{:.3f}"}),
                 hide_index=True, use_container_width=True)

    fig = go.Figure()
    for g, color in SCENARIO_GROUP_COLORS.items():
        sub = df[df.Group == g]
        fig.add_trace(go.Bar(x=sub.Scenario, y=sub["Macro-F1"], name=g, marker_color=color,
                             text=[f"{v:.2f}" for v in sub["Macro-F1"]], textposition="outside",
                             customdata=np.c_[sub.Retention],
                             hovertemplate="%{x}<br>Macro-F1 %{y:.3f}<br>retention %{customdata[0]:.1%}<extra></extra>"))
    fig.update_layout(title=f"Macro-F1 by inference-time sensor scenario ({part})", yaxis_title="Macro-F1",
                      yaxis_range=[0, 1.08], bargap=0.3)
    st.plotly_chart(style(fig, height=420), use_container_width=True)

    with st.expander("Per-class F1 across scenarios"):
        z = np.array([[c["f1"] for c in m["per_class"]] for m in r.values()])
        st.plotly_chart(heatmap(z.T, x=[SCENARIO_LABELS[s] for s in r], y=IDX_TO_NAME, zmin=0, zmax=1,
                                colorscale="Blues", text_fmt="%{z:.2f}").update_layout(height=640),
                        use_container_width=True)
