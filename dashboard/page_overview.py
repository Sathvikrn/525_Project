from __future__ import annotations

import streamlit as st

from dashboard.common import audit_summary, get_runs, get_store, model_display_names
from src.constants import ACTIVITY_NAMES, MODALITY_NAMES, NUM_CHANNELS, NUM_CLASSES


def render() -> None:
    st.title("Federated Wearable Activity Recognition under Missing Sensors")
    st.markdown(
        "**Research question:** how well do different deep-learning architectures recognise 7 daily "
        "activities from a smartwatch alone, and how much do they lose when the watch accelerometer or "
        "gyroscope is missing?")

    s = audit_summary()
    store = get_store()
    runs = get_runs()
    c = st.columns(5)
    c[0].metric("Subjects", s["n_subjects"] if s else "-")
    c[1].metric("Activities used", NUM_CLASSES)
    c[2].metric("Sampling rate", f"{s['effective_sampling_hz']:.0f} Hz" if s else "-")
    c[3].metric("5-s windows", f"{len(store.meta):,}" if store else "-")
    c[4].metric("Trained runs", len(runs[runs.smoke == False]) if len(runs) else 0)  # noqa: E712

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Dataset: SIDDHA")
        st.markdown(
            "SIDDHA (*Smart Inertial Device Data from Human Activities*, DOI 10.57967/hf/7708) is the "
            "reconstructed, uniformly resampled release of the WISDM smartphone + smartwatch dataset. "
            "This preliminary protocol uses **only the smartwatch** (worn on the dominant wrist): a 3-axis "
            "accelerometer and gyroscope at 20 Hz. Each activity was recorded for about 3 minutes "
            "(3 min × 60 s × 20 Hz ≈ 3,600 samples).")
        st.markdown(f"**{len(MODALITY_NAMES)} sensors -> {NUM_CHANNELS} channels, canonical order:**")
        st.markdown("\n".join(f"{i + 1}. {n} (`{k}_x/y/z`)" for i, (k, n) in enumerate(MODALITY_NAMES.items())))
        st.markdown(f"Each model sees a normalised window of shape **[100 timesteps x {NUM_CHANNELS} channels]** "
                    f"(5 s, non-overlapping, 35-36 per recording) and outputs {NUM_CLASSES} class scores.")
        with st.expander(f"The {NUM_CLASSES} activities"):
            st.markdown(" · ".join(ACTIVITY_NAMES.values()))
    with right:
        st.subheader("System flow")
        st.graphviz_chart("""
digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#f4f3f0", color="#c9c8c3", fontname="Helvetica", fontsize=11];
 raw [label="SIDDHA parquet (official release)"]; audit [label="Audit (20 Hz grid, gaps, duplicates)"];
 win [label="Watch only, 7 activities\n5-s windows [100 x 6]"]; split [label="Subject split 35 / 8 / 8"];
 norm [label="Train-only z-score"]; mask [label="Shared missing-sensor engine\\n(zero unavailable modalities)"];
 plug [label="Model plug-in\\nCNN-LSTM | 1D CNN | TCN | SNN", fillcolor="#dce8f8"];
 cen [label="Centralized trainer"]; fl [label="FL engine\\nFedAvg | FedProx\\n1 subject = 1 client"];
 ev [label="Evaluation: 3 sensor scenarios\\nMacro-F1, drop, retention"]; dash [label="This dashboard (cached results)"];
 raw->audit->win->split->norm->mask->plug; plug->cen; plug->fl; cen->ev; fl->ev; ev->dash; }
""", use_container_width=True)

    st.subheader("Concepts")
    a, b, c2 = st.columns(3)
    a.markdown("**Centralized vs federated.** Centralized training pools all training subjects' windows. "
               "In federated learning (FL) each training subject is a client that trains locally; only "
               "model parameters are sent to the server. FL *reduces the need to centralise raw wearable "
               "data*; it is not by itself a privacy guarantee (no differential privacy or secure "
               "aggregation is implemented here).")
    b.markdown("**FedAvg vs FedProx.** FedAvg averages client models weighted by their number of windows. "
               "FedProx adds a proximal term (mu/2)·||w - w_global||² to each client's loss, which limits "
               "client drift when clients differ - e.g. when they lack different sensors.")
    c2.markdown("**Two kinds of missing sensors.** *FL-training setup* (FULL or MIXED) fixes which sensors "
                "each client had while training. *Inference-time sensor loss* is chosen separately when "
                "evaluating: the watch accelerometer or gyroscope can be switched off and the model input is zeroed "
                "for that modality.")
    names = model_display_names()
    st.caption("Architectures in the comparison: " + ", ".join(names.values())
               + ". All share the same windows, split, normalisation, sensor scenarios, FL clients and metrics.")
