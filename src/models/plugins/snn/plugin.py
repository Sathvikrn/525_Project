"""Spiking neural network (leaky integrate-and-fire) for wearable HAR.

The shared input is the continuous, normalised window [B,100,6] (missing sensors already zeroed).
Spike encoding happens INSIDE this plug-in, so the data pipeline is identical to every other model:

  [B,100,C] -> rate coding (Bernoulli spikes, see below)
            -> spike train [100 * steps_per_sample, B, C or 2C]
            -> Linear + Leaky LIF layers
            -> output spike count per class, divided by steps_per_sample = logits [B,7]

Rate coding (hyper-parameters):
  signed=True (default)  every channel becomes two input neurons: "+" fires with p = clip(x, 0, c) / c and "-" with
                         p = clip(-x, 0, c) / c. Sign is kept without squashing, and a zeroed (missing) sensor
                         means silence (p = 0) instead of "average signal".
  signed=False           one neuron per channel, p = (clip(x, -c, c) + c) / (2c); zero maps to p = 0.5.
  steps_per_sample = K   each of the 100 samples is presented for K independent Bernoulli sub-steps, so a value is
                         estimated from K draws instead of one (noise ~ 1/sqrt(K)). The membrane decay is applied
                         per sub-step as beta ** (1 / K), so the memory in units of samples does not depend on K.
In eval mode the Bernoulli draws use a fixed seed, so predictions are reproducible.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.base import HARModelPlugin


class _FastSigmoidSpike(torch.autograd.Function):
    """Heaviside spike in the forward pass, fast-sigmoid surrogate gradient (slope 25) in the backward pass."""
    slope = 25.0

    @staticmethod
    def forward(ctx, mem_minus_thr):
        ctx.save_for_backward(mem_minus_thr)
        return (mem_minus_thr > 0).to(mem_minus_thr.dtype)

    @staticmethod
    def backward(ctx, grad):
        (u,) = ctx.saved_tensors
        return grad / (_FastSigmoidSpike.slope * u.abs() + 1.0) ** 2


class SNN(HARModelPlugin):
    MODEL_ID = "snn"
    DISPLAY_NAME = "Spiking Neural Network"
    DESCRIPTION = ("Rate-coded input spikes drive stacked leaky integrate-and-fire layers; "
                   "the class with the most output spikes over the 5-s window wins.")
    AUTHOR = "Colin Benites"
    DEFAULT_HPARAMS = {
        "hidden_sizes": [512, 256, 128],
        "beta": 0.95,        # membrane decay per sample (applied as beta ** (1 / steps_per_sample) per sub-step)
        "clip": 3.0,         # normalised values are clipped to [-clip, clip] before rate coding
        "steps_per_sample": 1,   # Bernoulli sub-steps per input sample (1 = one draw per sample; 4 trained worse)
        "signed": True,      # separate +/- input neurons per channel
        "logit_scale": 0.2,  # logits = output spike count per sample period * logit_scale (smaller = gentler softmax)
        "init_gain": 3.0,    # multiplier on the default Linear weight init; >1 keeps spikes alive through the layers
        "eval_seed": 0,      # fixed seed for the Bernoulli spike draws in eval mode
    }
    DEFAULT_TRAINING = {"lr": 1e-3}   # 3e-3 collapsed (dead outputs) on some seeds

    def __init__(self, **kw):
        super().__init__(**kw)
        h = self.hparams
        n_in = self.in_channels * (2 if h["signed"] else 1)
        sizes = [n_in, *h["hidden_sizes"], self.num_classes]
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        with torch.no_grad():
            for fc in self.fcs:
                fc.weight.mul_(float(h["init_gain"]))

    # ---------------------------------------------------------------- encoding
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B,T,C] normalised -> spikes [T*K,B,C or 2C] (rate coding, K Bernoulli draws per sample)."""
        h = self.hparams
        c, k = float(h["clip"]), int(h["steps_per_sample"])
        if h["signed"]:
            prob = torch.cat([x.clamp(0, c), (-x).clamp(0, c)], dim=-1) / c
        else:
            prob = (x.clamp(-c, c) + c) / (2 * c)
        prob = prob.transpose(0, 1).repeat_interleave(k, dim=0)       # [T*K,B,*] in [0,1]
        gen = None
        if not self.training:
            gen = torch.Generator(device=prob.device).manual_seed(int(h["eval_seed"]))
        return torch.bernoulli(prob, generator=gen)

    # ---------------------------------------------------------------- dynamics
    def _run(self, x: torch.Tensor):
        """Returns (input spikes, [spike record per layer], output membrane), all time-major."""
        # Layer by layer: the layers have no feedback between them, so each Linear is applied to the whole
        # [T,B,*] sequence at once and only the LIF membrane update loops over time. Mathematically identical
        # to stepping every layer per time step, but far fewer (tiny) kernel launches, which matters on GPU.
        spikes_in = self.encode(x)
        spk_seq, records, mem_out = spikes_in, [], None
        beta = float(self.hparams["beta"]) ** (1.0 / int(self.hparams["steps_per_sample"]))
        for fc in self.fcs:
            cur = fc(spk_seq)                                         # [T,B,out]
            mem = torch.zeros_like(cur[0])
            spk = torch.zeros_like(cur[0])
            spk_t, mem_t = [], []
            for cur_t in cur.unbind(0):       # unbind (not cur[t]): backward stays linear in the number of steps
                # leaky integrate-and-fire, threshold 1, reset by subtraction (same as snntorch.Leaky defaults)
                mem = beta * mem + cur_t - spk.detach()
                spk = _FastSigmoidSpike.apply(mem - 1.0)
                spk_t.append(spk)
                mem_t.append(mem)
            spk_seq = torch.stack(spk_t)
            records.append(spk_seq)
            mem_out = torch.stack(mem_t)
        return spikes_in, records, mem_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:              # [B,100,6] -> [B,7]
        _, records, _ = self._run(x)
        counts = records[-1].sum(0) / int(self.hparams["steps_per_sample"])   # output spikes per sample period
        return counts * float(self.hparams["logit_scale"])

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Firing rate of the last hidden layer over the window [B,D]."""
        was = self.training
        self.eval()
        _, records, _ = self._run(x)
        self.train(was)
        return records[-2].mean(0) if len(records) > 1 else records[-1].mean(0)

    @torch.no_grad()
    def visualization_payload(self, x: torch.Tensor) -> dict[str, dict]:
        was = self.training
        self.eval()
        spikes_in, records, mem_out = self._run(x[:1])
        self.train(was)
        out = {
            f"Input spike raster (rate-coded, {self.fcs[0].in_features} input neurons)": {
                "kind": "raster", "spikes": spikes_in[:, 0, :].T.cpu().numpy()},
        }
        for i, r in enumerate(records[:-1]):
            rec = r[:, 0, :].T.cpu().numpy()
            show = rec[:64]                                           # first 64 neurons keep the plot readable
            out[f"Hidden layer {i + 1} spike raster (first {len(show)} of {rec.shape[0]} neurons)"] = {
                "kind": "raster", "spikes": show}
        out["Output spike raster (one row per activity)"] = {
            "kind": "raster", "spikes": records[-1][:, 0, :].T.cpu().numpy()}
        out["Output membrane potential"] = {
            "kind": "lines", "y": mem_out[:, 0, :].T.cpu().numpy(),
            "series": [f"class {k}" for k in range(self.num_classes)], "x_label": "sub-step"}
        rates = [float(r.mean()) for r in records]
        out["Mean firing rate per layer"] = {
            "kind": "bar", "labels": [f"layer {i + 1}" for i in range(len(rates))], "values": rates}
        return out
