from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.common import get_runs
from src.models.registry import plugin_status

STATUS_LABEL = {"ok": "Installed", "not_installed": "Not installed", "import_error": "Broken (import error)",
                "contract_error": "Broken (contract check failed)"}


def render() -> None:
    st.title("Plug-in Status / Team Integration")
    runs = get_runs()
    rows, errors = [], []
    for p in plugin_status():
        r = runs[runs.model == p.model_id]
        rows.append({"Model ID": p.model_id, "Display name": p.display_name, "Status": STATUS_LABEL[p.status],
                     "Parameters": f"{p.n_parameters:,}" if p.n_parameters else "-",
                     "Checkpoints": int(len(r)), "With robustness results": int(r.has_robustness.sum()) if len(r) else 0,
                     "Embedding": "yes" if p.extras.get("embedding") else "-",
                     "Extra visualisations": "yes" if p.extras.get("visualization") else "-",
                     "Custom loss": "yes" if p.extras.get("custom_loss") else "-"})
        if p.error:
            errors.append((p.model_id, p.error))
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for mid, err in errors:
        st.error(f"`{mid}`: {err.strip().splitlines()[-1]}")

    st.subheader("Adding your model (teammates)")
    st.markdown("""
1. Copy `src/models/plugins/_template/` to `src/models/plugins/<id>/` - use `cnn1d`, `tcn` or `snn`.
2. In `plugin.py` set `MODEL_ID = "<id>"`, `DISPLAY_NAME`, and your hyper-parameters in `DEFAULT_HPARAMS`.
3. Implement `__init__` and `forward(x)`: input **[B, 100, 6]** (watch accelerometer + gyroscope, normalised, missing sensors already zeroed), output **raw logits [B, 7]**.
4. Optional: `extract_embedding`, `compute_loss` (e.g. SNN regularisers), `visualization_payload` (spike rasters, membrane potentials).
5. Verify: `python scripts/check_plugins.py` and `python -m pytest tests -q`.
6. Train with the shared CLIs, e.g. `python train_federated.py --model <id> --method fedavg --clients 10`.
7. Restart `streamlit run app.py` - the model appears on every page automatically.

Do **not** edit the dashboard, data pipeline, FL engine, metrics or missing-sensor engine. If your model
cannot be expressed through the plug-in contract, raise it with the team so the shared contract is extended for everyone.
""")
    st.caption("Spiking models keep spike encoding inside their plug-in and still accept the shared continuous "
               "[B,100,6] window, so every architecture sees identical source data.")
