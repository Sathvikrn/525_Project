"""FedAvg aggregation and the FedProx proximal term (native PyTorch, model-agnostic)."""
from __future__ import annotations

from collections import OrderedDict

import torch


def fedavg_aggregate(states: list[dict[str, torch.Tensor]], weights: list[float]) -> OrderedDict:
    """Sample-count weighted average of client state_dicts.

    Floating-point tensors (weights, biases, BatchNorm running mean/var) are averaged with
    weights n_k / sum(n). Non-floating tensors (e.g. BatchNorm ``num_batches_tracked``
    counters) are NOT averaged: they take the maximum across clients, which keeps them
    integral and monotone.
    """
    if not states:
        raise ValueError("no client states to aggregate")
    if len(states) != len(weights):
        raise ValueError("states and weights differ in length")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("sum of client weights must be positive")
    coeffs = [w / total for w in weights]
    out = OrderedDict()
    for k, ref in states[0].items():
        if torch.is_floating_point(ref):
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for c, s in zip(coeffs, states):
                acc += c * s[k].to(torch.float64)
            out[k] = acc.to(ref.dtype)
        else:
            out[k] = torch.stack([s[k] for s in states]).max(0).values.clone()
    return out


def proximal_term(model: torch.nn.Module, global_params: dict[str, torch.Tensor], mu: float) -> torch.Tensor:
    """(mu/2) * ||w - w_global||^2 over trainable parameters. ``global_params`` must be a
    detached snapshot taken at the start of the client's local training and kept fixed."""
    dev = next(model.parameters()).device
    sq = torch.zeros((), device=dev)
    for name, p in model.named_parameters():
        if p.requires_grad:
            sq = sq + (p - global_params[name]).pow(2).sum()
    return 0.5 * mu * sq


def snapshot_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def state_nbytes(state: dict[str, torch.Tensor]) -> int:
    return int(sum(t.numel() * t.element_size() for t in state.values()))
