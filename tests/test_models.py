import numpy as np
import pytest
import torch

from conftest import FIXTURES
from src.federated.engine import ClientData, FLConfig, run_federated
from src.models import registry
from src.models.base import HARModelPlugin
from src.training.trainer import TrainConfig, fit_centralized


def test_cnn_lstm_shapes_and_embedding():
    m = registry.build_model("cnn_lstm")
    x = torch.randn(4, 100, 6)
    assert m(x).shape == (4, 7)
    assert m.extract_embedding(x).shape == (4, 128)
    p = m.predict_proba(x)
    assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)
    assert m.predict(x).shape == (4,)


def test_cnn_lstm_is_configurable():
    m = registry.build_model("cnn_lstm", {"lstm_hidden": 32, "lstm_layers": 2, "bidirectional": True,
                                          "conv_channels": [16, 32]})
    assert m(torch.randn(2, 100, 6)).shape == (2, 7)
    assert m.extract_embedding(torch.randn(2, 100, 6)).shape == (2, 64)


def test_unknown_hparam_rejected():
    import pytest
    with pytest.raises(ValueError):
        registry.build_model("cnn_lstm", {"not_a_param": 1})


def test_plugin_discovery_and_missing_slots_do_not_crash():
    reg = registry.discover(force=True)
    assert "cnn_lstm" in reg
    status = {p.model_id: p.status for p in registry.plugin_status()}
    for slot in ("cnn1d", "tcn", "snn"):
        assert slot in status  # shown even when absent
        if slot not in reg:
            assert status[slot] == "not_installed"
    assert "_template" not in reg  # template folder ignored


def test_broken_plugin_is_reported_not_raised(monkeypatch):
    monkeypatch.setenv("HAR_EXTRA_PLUGIN_DIRS", str(FIXTURES / "broken_plugins"))
    reg = registry.discover(force=True)
    assert "broken_net" not in reg and "cnn_lstm" in reg
    st = {p.model_id: p for p in registry.plugin_status()}
    assert st["broken_net"].status == "contract_error" and "(2, 5)" in st["broken_net"].error
    monkeypatch.delenv("HAR_EXTRA_PLUGIN_DIRS")
    registry.discover(force=True)


def test_dropin_plugin_works_through_shared_trainers(extra_plugins):
    """A teammate model dropped into a plug-in folder trains centrally and federatedly with no
    changes to any shared code."""
    assert "dummy_mlp" in extra_plugins.available_models()
    info = extra_plugins.discover()["dummy_mlp"]
    assert info.extras["custom_loss"]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(90, 100, 6)).astype(np.float32)
    y = rng.integers(0, 7, 90)
    torch.manual_seed(0)
    m = extra_plugins.build_model("dummy_mlp")
    res = fit_centralized(m, x[:60], y[:60], x[60:], y[60:], TrainConfig(max_epochs=1, batch_size=16), "cpu", 0,
                          log=lambda s: None)
    assert res.best_epoch == 1
    clients = [ClientData(i, x[i * 30:(i + 1) * 30], y[i * 30:(i + 1) * 30]) for i in range(3)]
    fl = run_federated(extra_plugins.build_model("dummy_mlp"), clients, x[:10], y[:10],
                       FLConfig("fedprox", rounds=1, local_epochs=1, mu=0.01), TrainConfig(batch_size=16), "cpu", 0,
                       log=lambda s: None)
    assert len(fl.history) == 1


def test_no_broken_plugins_in_src():
    """A teammate's plug-in that fails to import or breaks the contract fails this test with its error."""
    registry.discover(force=True)
    broken = [p for p in registry.plugin_status() if p.status in ("import_error", "contract_error")]
    assert not broken, "\n".join(f"{p.model_id}: {p.error.strip().splitlines()[-1]}" for p in broken)


@pytest.mark.parametrize("model_id", registry.available_models())
def test_every_installed_plugin_trains_and_predicts(model_id):
    """Runs automatically for cnn_lstm and every teammate plug-in (cnn1d, tcn, snn) once installed."""
    from src.constants import NUM_CHANNELS, NUM_CLASSES, WINDOW_LEN
    torch.manual_seed(0)
    m = registry.build_model(model_id)
    x = torch.randn(8, WINDOW_LEN, NUM_CHANNELS)
    y = torch.randint(0, NUM_CLASSES, (8,))
    m.train()
    logits = m(x)
    assert logits.shape == (8, NUM_CLASSES), f"forward must return [B, {NUM_CLASSES}] raw logits"
    loss = m.compute_loss(logits, y, x)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()), "no gradients flow"
    p = m.predict_proba(x)
    assert torch.allclose(p.sum(1), torch.ones(8), atol=1e-4)
    x0 = x.clone()
    x0[:, :, 3:6] = 0  # gyroscope missing must still work
    assert torch.isfinite(m.predict_proba(x0)).all()
    emb = m.extract_embedding(x)
    assert emb is None or (emb.ndim == 2 and emb.shape[0] == 8)


def test_template_is_a_valid_plugin_once_given_an_id():
    import importlib.util
    from src.constants import PLUGINS_DIR
    spec = importlib.util.spec_from_file_location("tmpl", PLUGINS_DIR / "_template" / "plugin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = type("TmplModel", (mod.MyModel,), {"MODEL_ID": "tmpl"})
    ok, err, n = registry.self_check(cls)
    assert ok, err
    assert issubclass(cls, HARModelPlugin)
