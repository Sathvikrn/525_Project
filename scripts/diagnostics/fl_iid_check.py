"""Diagnostic: is the FedAvg gap an engine bug or subject heterogeneity?

Runs the SAME FL engine on the SAME 10 training subjects' windows twice:
  (a) natural non-IID clients (1 subject = 1 client), (b) the pooled windows shuffled into 10 IID shards.
If IID-FedAvg approaches centralized training, the engine is correct and the gap comes from per-subject heterogeneity.
Validation subjects only; writes artifacts/fl_diagnostics/iid_check.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.constants import ARTIFACTS_DIR
from src.data.dataset import WindowStore
from src.data.split import select_clients
from src.federated.engine import ClientData, FLConfig, run_federated
from src.models.registry import build_model
from src.training.trainer import TrainConfig
from src.utils import save_json, set_seed

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
store = WindowStore()
clients = select_clients(10)
val = store.get(store.split_indices("val"), "full")
natural = [ClientData(c, *(lambda b: (b.x, b.y))(store.get(store.indices([c], roles=("train",)), "full"))) for c in clients]
X = np.concatenate([c.x for c in natural]); Y = np.concatenate([c.y for c in natural])
perm = np.random.default_rng(0).permutation(len(Y))
iid = [ClientData(i, X[s], Y[s]) for i, s in enumerate(np.array_split(perm, 10))]
out = {}
for name, cl in (("iid_shards", iid), ("one_subject_per_client", natural)):
    set_seed(42)
    res = run_federated(build_model("cnn_lstm"), cl, val.x, val.y, FLConfig("fedavg", rounds=20, local_epochs=2),
                        TrainConfig(), "cpu", 42, log=lambda s: None)
    out[name] = {"val_macro_f1_by_round": [h["val_macro_f1"] for h in res.history],
                 "best_val_macro_f1": max(h["val_macro_f1"] for h in res.history)}
    print(name, f"best val F1 {out[name]['best_val_macro_f1']:.4f}", flush=True)
save_json(out, ARTIFACTS_DIR / "fl_diagnostics" / "iid_check.json")
