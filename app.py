"""ECE 425/525 Deep Learning Interactive Toolkit - Streamlit dashboard.

    streamlit run app.py

Loads cached checkpoints and results only; all training happens offline via the CLIs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from dashboard import (page_compare, page_embeddings, page_fl, page_inference, page_overview, page_plugins,
                       page_robustness, page_sensors)

st.set_page_config(page_title="Federated HAR · Missing Sensors", page_icon="⌚", layout="wide")

pages = [
    st.Page(page_overview.render, title="Overview", url_path="overview", default=True),
    st.Page(page_sensors.render, title="Sensor Explorer", url_path="sensors"),
    st.Page(page_inference.render, title="Inference", url_path="inference"),
    st.Page(page_fl.render, title="Federated Learning Results", url_path="federated"),
    st.Page(page_robustness.render, title="Missing-Sensor Robustness", url_path="robustness"),
    st.Page(page_compare.render, title="Model Comparison", url_path="comparison"),
    st.Page(page_embeddings.render, title="Movement Representations", url_path="representations"),
    st.Page(page_plugins.render, title="Plug-in Status", url_path="plugins"),
]
st.navigation(pages).run()
