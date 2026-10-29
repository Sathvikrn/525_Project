import copy

import numpy as np
import torch
import torch.nn as nn

from src.data.split import MIXED_CONDITION_POOL, client_conditions, make_client_order, select_clients
from src.federated.aggregation import fedavg_aggregate, proximal_term, snapshot_params
from src.federated.engine import ClientData, FLConfig, run_federated
from src.models.registry import build_model
from src.training.trainer import TrainConfig


def test_fedavg_is_sample_weighted_and_keeps_int_buffers():
    a = {"w": torch.tensor([0.0, 0.0]), "bn.num_batches_tracked": torch.tensor(3)}
    b = {"w": torch.tensor([3.0, 6.0]), "bn.num_batches_tracked": torch.tensor(7)}
    out = fedavg_aggregate([a, b], [100, 200])
    torch.testing.assert_close(out["w"], torch.tensor([2.0, 4.0]))
    assert out["bn.num_batches_tracked"].dtype == torch.int64 and int(out["bn.num_batches_tracked"]) == 7


def test_fedavg_on_real_model_states():
    m1, m2 = build_model("cnn_lstm"), build_model("cnn_lstm")
    s1, s2 = m1.state_dict(), m2.state_dict()
    out = fedavg_aggregate([s1, s2], [1, 3])
    for k, v in out.items():
        if torch.is_floating_point(v):
            torch.testing.assert_close(v, 0.25 * s1[k] + 0.75 * s2[k])
    m1.load_state_dict(out)  # loadable


def test_fedprox_penalty_zero_at_global_and_positive_elsewhere():
    m = nn.Linear(4, 3)
    ref = snapshot_params(m)
    assert float(proximal_term(m, ref, 0.01).detach()) == 0.0
    with torch.no_grad():
        m.weight.add_(1.0)
    pen = proximal_term(m, ref, 0.01)
    assert abs(float(pen) - 0.5 * 0.01 * 12) < 1e-6
    pen.backward()
    torch.testing.assert_close(m.weight.grad, torch.full_like(m.weight, 0.01))  # mu * (w - w_g)
    torch.testing.assert_close(ref["weight"], m.weight.detach() - 1.0)  # reference stayed fixed


def _clients(n=3, per=24, seed=0):
    rng = np.random.default_rng(seed)
    return [ClientData(100 + i, rng.normal(size=(per + 8 * i, 100, 6)).astype(np.float32),
                       rng.integers(0, 7, per + 8 * i)) for i in range(n)]


def test_tiny_fl_round_completes_and_preserves_client_ids():
    cl = _clients()
    for method, mu in (("fedavg", 0.0), ("fedprox", 0.01)):
        torch.manual_seed(0)
        model = build_model("cnn_lstm", {"conv_channels": [8, 8], "lstm_hidden": 8})
        before = copy.deepcopy(model.state_dict())
        res = run_federated(model, cl, cl[0].x[:8], cl[0].y[:8], FLConfig(method, rounds=2, local_epochs=1, mu=mu),
                            TrainConfig(batch_size=16), "cpu", 0, log=lambda s: None)
        assert [h["round"] for h in res.history] == [1, 2]
        assert res.history[0]["selected_clients"] == "100;101;102"
        assert res.history[0]["local_examples"] == sum(c.n for c in cl)
        assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        if method == "fedprox":
            assert res.history[0]["prox_term"] > 0


def test_client_sampling_fraction():
    res = run_federated(build_model("cnn_lstm", {"conv_channels": [8, 8], "lstm_hidden": 8}), _clients(4),
                        _clients(1)[0].x[:4], _clients(1)[0].y[:4], FLConfig("fedavg", rounds=2, client_fraction=0.5,
                                                                             local_epochs=1),
                        TrainConfig(batch_size=16), "cpu", 0, log=lambda s: None)
    assert all(h["n_selected"] == 2 for h in res.history)


def test_nested_clients_and_persistent_mixed_assignment():
    split = {"train": list(range(100, 135)), "val": [], "test": []}
    o1, o2 = make_client_order(split), make_client_order(split)
    assert o1 == o2  # reproducible
    c5, c10, c20, c35 = (select_clients(n, o1) for n in (5, 10, 20, 35))
    assert c5 == c10[:5] and c10 == c20[:10] and c20 == c35[:20] and sorted(c35) == split["train"]
    m10, m35 = client_conditions(c10, "mixed", o1), client_conditions(c35, "mixed", o1)
    assert all(m10[c] == m35[c] for c in c10)  # a client's condition never depends on N
    assert set(m35.values()) == set(MIXED_CONDITION_POOL)
    assert set(client_conditions(c10, "full", o1).values()) == {"full"}
