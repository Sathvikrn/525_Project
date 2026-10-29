import pytest
import torch

from src.experiments.runs import RunSpec, list_runs, resolve_run, training_command
from src.utils import save_json


def _fake_run(root, spec):
    d = root / spec.run_id
    d.mkdir(parents=True)
    save_json({"spec": spec.to_dict()}, d / "config.json")
    save_json({}, d / "metrics.json")
    torch.save({"x": 1}, d / "checkpoint.pt")
    return d


def test_run_id_encodes_configuration():
    s = RunSpec("cnn_lstm", "fedprox", 20, "mixed", 42)
    assert s.run_id == "cnn_lstm__fedprox__clients_20__mixed__seed_42"
    assert RunSpec("cnn_lstm", "fedavg", 10, "full", 1, "moddrop0.3").run_id.endswith("__moddrop0.3")


def test_exact_resolution_and_no_fallback(tmp_path):
    s10 = RunSpec("cnn_lstm", "fedavg", 10, "full", 42)
    d = _fake_run(tmp_path, s10)
    assert resolve_run(s10, tmp_path) == d
    for other in (RunSpec("cnn_lstm", "fedavg", 20, "full", 42), RunSpec("cnn_lstm", "fedavg", 5, "full", 42),
                  RunSpec("cnn_lstm", "fedprox", 10, "full", 42), RunSpec("cnn_lstm", "fedavg", 10, "mixed", 42),
                  RunSpec("cnn_lstm", "fedavg", 10, "full", 43), RunSpec("tcn", "fedavg", 10, "full", 42)):
        assert resolve_run(other, tmp_path) is None


def test_incomplete_or_mislabelled_run_is_not_available(tmp_path):
    s = RunSpec("cnn_lstm", "fedavg", 10, "full", 42)
    d = _fake_run(tmp_path, s)
    (d / "checkpoint.pt").unlink()
    assert resolve_run(s, tmp_path) is None
    # a directory whose stored config disagrees with its name is rejected
    s2 = RunSpec("cnn_lstm", "fedavg", 5, "full", 42)
    d2 = _fake_run(tmp_path, s2)
    save_json({"spec": RunSpec("cnn_lstm", "fedavg", 35, "full", 42).to_dict()}, d2 / "config.json")
    assert resolve_run(s2, tmp_path) is None
    assert list_runs(tmp_path / "does_not_exist").empty


def test_training_command_reproduces_spec():
    cmd = training_command(RunSpec("cnn_lstm", "fedprox", 10, "mixed", 7, "moddrop0.3"), 30, 2, 0.01)
    for part in ("train_federated.py", "--method fedprox", "--clients 10", "--client-missingness mixed",
                 "--seed 7", "--mu 0.01", "--modality-dropout 0.3"):
        assert part in cmd
    assert "train_centralized.py" in training_command(RunSpec("cnn_lstm", "centralized", 35, "full"))


def test_invalid_spec_rejected():
    with pytest.raises(ValueError):
        RunSpec("cnn_lstm", "fedsgd", 10, "full")
    with pytest.raises(ValueError):
        RunSpec("cnn_lstm", "fedavg", 10, "partial")
