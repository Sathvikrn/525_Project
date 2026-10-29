from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import dash_runs_dir, METHOD_LABELS, model_display_names
from src.constants import CLIENT_COUNTS
from src.data.missing import SCENARIO_LABELS, SCENARIOS
from src.evaluation.results import aggregate_seeds, collect_results, fmt_pm
from src.visualization.theme import CATEGORICAL, model_color, style


@st.cache_data(ttl=30, show_spinner="Collecting results ...")
def _collect(runs_dir: str) -> pd.DataFrame:
    return collect_results(Path(runs_dir), "test")


def _results() -> pd.DataFrame:
    return _collect(str(dash_runs_dir()))


def _common_seed_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only seeds that every model in ``df`` has, so seed sets are identical."""
    sets = df.groupby("model").seed.apply(set)
    common = set.intersection(*sets) if len(sets) else set()
    return df[df.seed.isin(common)]


def render() -> None:
    st.title("Model Comparison")
    df = _results()
    if df.empty:
        st.info("No evaluated runs yet. Train models with `train_centralized.py` / `train_federated.py`.")
        return
    names = model_display_names()
    split = df.split_hash.mode().iloc[0]
    other_split = df[df.split_hash != split].run_id.nunique()
    df = df[df.split_hash == split]
    st.caption(f"Only runs on the frozen subject split `{split}` are compared"
               + (f" ({other_split} runs on other splits hidden)." if other_split else "."))

    fair = df[df.variant == "standard"]
    st.subheader("Fair comparison (standard variants only)")
    c = st.columns(5)
    method = c[0].selectbox("Training method", ["centralized", "fedavg", "fedprox"], format_func=METHOD_LABELS.get,
                            index=1 if "fedavg" in set(fair.method) else 0)
    clients = c[1].selectbox("Clients", CLIENT_COUNTS, index=len(CLIENT_COUNTS) - 1)
    miss = c[2].selectbox("FL-training sensor setup", ["full", "mixed"], format_func=str.upper)
    scen = c[3].selectbox("Test sensor scenario", list(SCENARIOS), format_func=SCENARIO_LABELS.get)
    seed_mode = c[4].selectbox("Seeds", ["common to all models", "all available"],
                               help="'common' keeps only seeds every model has, so seed sets match exactly.")

    sel = fair[(fair.method == method) & (fair.clients == clients) & (fair.missingness == miss)]
    if seed_mode.startswith("common"):
        sel = _common_seed_filter(sel)
    agg = aggregate_seeds(sel)
    row_sc = agg[agg.scenario == scen]
    if row_sc.empty:
        st.warning("No trained models match this exact configuration. Nothing is compared across mismatched "
                   "settings.")
    else:
        full = agg[agg.scenario == "full"].set_index("model")
        table = pd.DataFrame([{
            "Model": names.get(r.model, r.model), "Method": METHOD_LABELS[r.method], "Clients": r.clients,
            "FL sensor setup": r.missingness.upper(), "Test scenario": SCENARIO_LABELS[r.scenario],
            "Seeds": r.seeds, "Accuracy": fmt_pm(r.accuracy, r.accuracy_std, r.n_seeds),
            "Macro-F1": fmt_pm(r.macro_f1, r.macro_f1_std, r.n_seeds),
            "F1 (full sensors)": f"{full.loc[r.model, 'macro_f1']:.3f}" if r.model in full.index else "-",
            "Retention": f"{r.retention:.1%}"} for r in row_sc.sort_values("macro_f1", ascending=False).itertuples()])
        st.dataframe(table, hide_index=True, use_container_width=True)
        if row_sc.seeds.nunique() > 1:
            st.warning("Models have different seed sets in this view; switch *Seeds* to 'common to all models' "
                       "for a strictly matched comparison.")

        prof = agg[agg.scenario.isin(SCENARIOS)]
        fig = go.Figure()
        for i, (m, g) in enumerate(prof.groupby("model")):
            g = g.set_index("scenario").reindex(list(SCENARIOS))
            fig.add_trace(go.Scatter(x=[SCENARIO_LABELS[s] for s in SCENARIOS], y=g.macro_f1, name=names.get(m, m),
                                     mode="lines+markers", line=dict(color=model_color(m, i), width=2),
                                     marker=dict(size=8),
                                     error_y=dict(type="data", array=g.macro_f1_std, visible=True, thickness=1)))
        fig.update_layout(title="Test Macro-F1 across sensor scenarios (mean ± std over seeds)",
                          yaxis_title="Macro-F1", yaxis_range=[0, 1])
        st.plotly_chart(style(fig, height=400), use_container_width=True)

    if method != "centralized":
        st.subheader("Effect of the number of FL clients")
        cc = fair[(fair.method == method) & (fair.missingness == miss) & (fair.scenario == scen)]
        a = aggregate_seeds(cc)
        if a.empty:
            st.info("No runs for this method / setup.")
        else:
            fig = go.Figure()
            for i, (m, g) in enumerate(a.groupby("model")):
                g = g.sort_values("clients")
                fig.add_trace(go.Scatter(x=g.clients, y=g.macro_f1, name=names.get(m, m), mode="lines+markers",
                                         line=dict(color=model_color(m, i), width=2), marker=dict(size=8),
                                         error_y=dict(type="data", array=g.macro_f1_std, visible=True, thickness=1),
                                         customdata=g.seeds, hovertemplate="%{x} clients: %{y:.3f}<br>seeds %{customdata}<extra></extra>"))
            fig.update_layout(title=f"{METHOD_LABELS[method]} · {miss.upper()} · {SCENARIO_LABELS[scen]}",
                              xaxis_title="number of clients", yaxis_title="test Macro-F1", yaxis_range=[0, 1])
            fig.update_xaxes(tickvals=CLIENT_COUNTS)
            st.plotly_chart(style(fig, height=360), use_container_width=True)
            st.caption("Each point is its own trained configuration; seeds may differ between points (see hover).")

    st.subheader("Training method comparison (same model, clients, setup)")
    mm = fair[(fair.clients == clients) & (fair.missingness == miss) & (fair.scenario == scen)]
    a = aggregate_seeds(mm)
    if a.empty:
        st.info("No runs for this client count / setup.")
    else:
        fig = go.Figure()
        for i, meth in enumerate(["centralized", "fedavg", "fedprox"]):
            g = a[a.method == meth]
            fig.add_trace(go.Bar(x=[names.get(m, m) for m in g.model], y=g.macro_f1, name=METHOD_LABELS[meth],
                                 marker_color=CATEGORICAL[i],
                                 error_y=dict(type="data", array=g.macro_f1_std, visible=True, thickness=1),
                                 customdata=g.seeds, hovertemplate="%{x}: %{y:.3f}<br>seeds %{customdata}<extra></extra>"))
        fig.update_layout(barmode="group", yaxis_title="test Macro-F1", yaxis_range=[0, 1], bargap=0.3,
                          title=f"{clients} subjects · {miss.upper()} · {SCENARIO_LABELS[scen]}")
        st.plotly_chart(style(fig, height=360), use_container_width=True)

    ext = df[df.variant != "standard"]
    st.subheader("Model-specific extensions (not part of the fair comparison)")
    if ext.empty:
        st.caption("No extension runs.")
        return
    rows = []
    for (m, meth, cl, mi, var), g in ext.groupby(["model", "method", "clients", "missingness", "variant"]):
        base = df[(df.model == m) & (df.method == meth) & (df.clients == cl) & (df.missingness == mi)
                  & (df.variant == "standard") & df.seed.isin(g.seed.unique())]
        if base.empty:
            continue
        for sc in SCENARIOS:
            e, b = g[g.scenario == sc], base[base.scenario == sc]
            rows.append({"Model": names.get(m, m), "Method": METHOD_LABELS[meth], "Clients": cl,
                         "Setup": mi.upper(), "Variant": var, "Scenario": SCENARIO_LABELS[sc],
                         "Seeds": ",".join(map(str, sorted(set(e.seed) & set(b.seed)))),
                         "Standard F1": b.macro_f1.mean(), "Extension F1": e.macro_f1.mean(),
                         "Δ F1": e.macro_f1.mean() - b.macro_f1.mean()})
    if rows:
        st.dataframe(pd.DataFrame(rows).style.format({"Standard F1": "{:.3f}", "Extension F1": "{:.3f}",
                                                      "Δ F1": "{:+.3f}"}), hide_index=True, use_container_width=True)
        st.caption("Extensions such as modality dropout change training for one architecture only, so they are "
                   "reported against the same model's standard run, never against other architectures.")
