from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import (dash_runs_dir, METHOD_LABELS, missing_run_notice, pct, read_csv, run_json,
                              run_selector)
from src.experiments.runs import RunSpec, resolve_run
from src.visualization.theme import METHOD_COLORS, style


def _history(path):
    p = path / "training_history.csv"
    return read_csv(str(p), p.stat().st_mtime)


def render() -> None:
    st.title("Federated Learning Results")
    spec, path = run_selector("fl", methods=("fedavg", "fedprox", "centralized"))
    if path is None:
        return missing_run_notice(spec)
    cfg = run_json(path, "config.json")
    met = run_json(path, "metrics.json")
    assign = run_json(path, "client_assignment.json")
    fl = cfg.get("federated") or {}
    tr = cfg["training"]

    st.subheader("Configuration")
    c = st.columns(6)
    c[0].metric("Method", METHOD_LABELS[spec.method])
    c[1].metric("Clients", spec.clients)
    c[2].metric("Sensor setup", spec.missingness.upper())
    if spec.method == "centralized":
        c[3].metric("Max epochs", tr["max_epochs"])
        c[4].metric("Best epoch", cfg["result"].get("best_epoch"))
        c[5].metric("Patience", tr["patience"])
    else:
        c[3].metric("Rounds", fl["rounds"])
        c[4].metric("Local epochs", fl["local_epochs"])
        c[5].metric("mu (FedProx)", fl["mu"] if spec.method == "fedprox" else "n/a")

    hist = _history(path)
    xcol = "round" if "round" in hist else "epoch"
    other = None
    if spec.method in ("fedavg", "fedprox"):
        twin = RunSpec(**{**spec.to_dict(), "method": "fedprox" if spec.method == "fedavg" else "fedavg"})
        tp = resolve_run(twin, dash_runs_dir())
        overlay = st.toggle(f"Overlay {METHOD_LABELS[twin.method]} with the same clients / setup / seed",
                            value=tp is not None, disabled=tp is None,
                            help=None if tp else f"{twin.run_id} has not been trained")
        other = (twin, _history(tp)) if (tp is not None and overlay) else None

    cols = st.columns(2)
    for col, metric, label in ((cols[0], "val_accuracy", "Validation accuracy"),
                               (cols[1], "val_macro_f1", "Validation Macro-F1")):
        fig = go.Figure()
        for s, h in [(spec, hist)] + ([other] if other else []):
            fig.add_trace(go.Scatter(x=h[xcol], y=h[metric], mode="lines+markers", name=METHOD_LABELS[s.method],
                                     line=dict(color=METHOD_COLORS[s.method], width=2), marker=dict(size=6)))
        fig.update_layout(title=f"{label} by {xcol}", xaxis_title=xcol, yaxis_title=label)
        col.plotly_chart(style(fig, height=340, legend=other is not None), use_container_width=True)
    st.caption("Validation = 8 unseen subjects with all sensors. The checkpoint with the best validation "
               "Macro-F1 is kept; the test subjects are never used for selection.")

    st.subheader("Final test results (8 unseen subjects, all sensors)")
    t = met["test"]
    c = st.columns(4)
    c[0].metric("Accuracy", pct(t["accuracy"]))
    c[1].metric("Macro-F1", pct(t["macro_f1"]))
    c[2].metric("Macro precision", pct(t["macro_precision"]))
    c[3].metric("Macro recall", pct(t["macro_recall"]))
    ps = t["per_subject_f1"]
    hc = met.get("client_local_holdout_f1")
    c = st.columns(4)
    c[0].metric("Mean test-subject F1", pct(ps["mean"]))
    c[1].metric(f"Worst test subject F1 (subject {ps['worst_group']})", pct(ps["worst"]))
    if hc:
        c[2].metric(f"Mean ± std client F1 (local holdout)", f"{pct(hc['mean'])} ± {100 * hc['std']:.1f}")
        c[3].metric(f"Worst client F1 (client {hc['worst_client']})", pct(hc["worst"]))
    st.caption("Client F1 = each participating training client's own time-held-out windows, evaluated with "
               "the final global model under that client's persistent sensor condition.")

    with st.expander("Clients and their persistent sensor condition"):
        rows = [{"client (subject)": int(cid), "training sensor condition": cond,
                 "train windows": assign["train_windows"][cid],
                 "local-holdout F1": (hc or {}).get("per_client", {}).get(cid)}
                for cid, cond in assign["conditions"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if spec.method != "centralized":
        res = cfg["result"]
        st.caption(f"Model size {res['bytes_per_model'] / 1024:.0f} KiB · total communication "
                   f"{res['total_comm_bytes'] / 1e6:.1f} MB (down + up) · training time "
                   f"{res['train_seconds'] / 60:.1f} min")
