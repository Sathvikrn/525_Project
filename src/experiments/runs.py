"""Run identity, artifact layout and EXACT run resolution (never falls back to another run).

artifacts/runs/<run_id>/
    config.json            full configuration (spec + model hparams + training + FL settings)
    checkpoint.pt          best checkpoint (selected on validation Macro-F1)
    training_history.csv   per-epoch (centralized) or per-round (FL) curves
    metrics.json           validation + test metrics (full sensors), per-class, confusion, per-subject
    robustness.json        test (and val) metrics for every missing-sensor scenario, drop, retention
    client_assignment.json clients used and their persistent sensor condition
    profile.json           parameter count, checkpoint size, latency, training time
    embeddings.parquet     (optional) learned representations for the Representations page
"""
from __future__ import annotations

import shlex
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.constants import RUNS_DIR
from src.utils import load_json

METHODS = ("centralized", "fedavg", "fedprox")
MISSINGNESS = ("full", "mixed")


@dataclass(frozen=True)
class RunSpec:
    model: str
    method: str                 # centralized | fedavg | fedprox
    clients: int                # number of training subjects/clients used
    missingness: str            # full | mixed (client/subject-level training sensor setup)
    seed: int = 42
    variant: str = "standard"   # standard = fair baseline; anything else is an extension

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.missingness not in MISSINGNESS:
            raise ValueError(f"missingness must be one of {MISSINGNESS}")
        if "__" in self.model or "__" in self.variant:
            raise ValueError("'__' is reserved as the run-id separator")

    @property
    def run_id(self) -> str:
        rid = f"{self.model}__{self.method}__clients_{self.clients}__{self.missingness}__seed_{self.seed}"
        return rid if self.variant == "standard" else f"{rid}__{self.variant}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunSpec":
        return cls(**{k: d[k] for k in ("model", "method", "clients", "missingness", "seed", "variant") if k in d})


def run_dir(spec: RunSpec, runs_dir: Path = RUNS_DIR) -> Path:
    return Path(runs_dir) / spec.run_id


def is_complete(path: Path) -> bool:
    return all((path / f).exists() for f in ("config.json", "checkpoint.pt", "metrics.json"))


def resolve_run(spec: RunSpec, runs_dir: Path = RUNS_DIR) -> Path | None:
    """Return the directory of exactly this configuration, or None. The stored config must
    match the requested spec field-by-field; there is no nearest-match fallback."""
    path = run_dir(spec, runs_dir)
    if not is_complete(path):
        return None
    stored = RunSpec.from_dict(load_json(path / "config.json")["spec"])
    return path if stored == spec else None


def list_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(runs_dir).glob("*")) if Path(runs_dir).exists() else []:
        if not p.is_dir() or not is_complete(p):
            continue
        cfg = load_json(p / "config.json")
        spec = cfg["spec"]
        rows.append({**spec, "run_id": p.name, "path": str(p),
                     "has_robustness": (p / "robustness.json").exists(),
                     "has_embeddings": (p / "embeddings.parquet").exists(),
                     "smoke": bool(cfg.get("smoke", False)),
                     "split_hash": cfg.get("data", {}).get("split_hash")})
    cols = ["model", "method", "clients", "missingness", "seed", "variant", "run_id", "path",
            "has_robustness", "has_embeddings", "smoke", "split_hash"]
    return pd.DataFrame(rows, columns=cols)


def training_command(spec: RunSpec, rounds: int | None = None, local_epochs: int | None = None,
                     mu: float | None = None) -> str:
    """The exact CLI command that produces ``spec`` (shown when a configuration is missing)."""
    if spec.method == "centralized":
        parts = ["python", "train_centralized.py", "--model", spec.model, "--clients", str(spec.clients),
                 "--client-missingness", spec.missingness, "--seed", str(spec.seed)]
    else:
        parts = ["python", "train_federated.py", "--model", spec.model, "--method", spec.method,
                 "--clients", str(spec.clients), "--client-missingness", spec.missingness, "--seed", str(spec.seed)]
        if rounds:
            parts += ["--rounds", str(rounds)]
        if local_epochs:
            parts += ["--local-epochs", str(local_epochs)]
        if spec.method == "fedprox":
            parts += ["--mu", str(mu if mu is not None else 0.01)]
    for token in ([] if spec.variant == "standard" else spec.variant.split("-")):
        if token == "cw":
            parts += ["--class-weighted"]
        elif token.startswith("moddrop"):
            parts += ["--modality-dropout", token.removeprefix("moddrop")]
    return " ".join(shlex.quote(p) for p in parts)
