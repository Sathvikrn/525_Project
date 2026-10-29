"""Dashboard pages execute without exceptions (Streamlit AppTest). Uses the real-data smoke
runs in artifacts/smoke/runs (created by scripts/smoke_test.py)."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, requires_real

SMOKE_RUNS = ROOT / "artifacts" / "smoke" / "runs"
PAGES = ["page_overview", "page_sensors", "page_inference", "page_fl", "page_robustness", "page_compare",
         "page_embeddings", "page_plugins"]


def _app(page: str) -> AppTest:
    code = f"import sys\nsys.path.insert(0, r'{ROOT}')\nfrom dashboard import {page}\n{page}.render()\n"
    return AppTest.from_string(code, default_timeout=120)


def test_app_imports():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception


@requires_real
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    monkeypatch.setenv("HAR_RUNS_DIR", str(SMOKE_RUNS))
    at = _app(page).run()
    assert not at.exception, at.exception
    text = " ".join(str(m.value) for m in at.markdown)
    assert "DeltaGenerator" not in text


@requires_real
@pytest.mark.skipif(not SMOKE_RUNS.exists(), reason="run scripts/smoke_test.py first")
def test_selector_resolves_exact_run_and_toggles_change_prediction_input(monkeypatch):
    monkeypatch.setenv("HAR_RUNS_DIR", str(SMOKE_RUNS))
    at = _app("page_inference").run()
    assert any("has not been trained" in w.value for w in at.warning)  # 35 clients: no smoke run
    at.selectbox(key="inf_model").set_value("cnn_lstm").run()
    at.selectbox(key="inf_clients").set_value(10).run()
    assert not at.exception
    assert not any("has not been trained" in w.value for w in at.warning)
    assert any("cnn_lstm__centralized__clients_10__full__seed_42" in c.value for c in at.caption)
    full_caption = [c.value for c in at.caption if c.value.startswith("All sensors:")][0]
    assert "none missing" in full_caption
    at.toggle(key="inf_watch_acc").set_value(False).run()
    at.toggle(key="inf_watch_gyro").set_value(False).run()
    cap = [c.value for c in at.caption if c.value.startswith("All sensors:")][0]
    assert "Watch Accelerometer" in cap and "Watch Gyroscope" in cap


@requires_real
def test_sensor_explorer_masking_view(monkeypatch):
    at = _app("page_sensors").run()
    at.radio[0].set_value("Model input after sensor masking").run()
    at.toggle(key="sx_watch_acc").set_value(False).run()
    assert not at.exception
    assert any("watch_acc_x" in c.value and "Zeroed" in c.value for c in at.caption)
