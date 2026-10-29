# Slot: `snn` — SNN (Spiking Neural Network) (Teammate B)

This folder is a reserved plug-in slot. It is shown as **Not installed** until it contains a
`plugin.py` defining a `HARModelPlugin` subclass with `MODEL_ID = "snn"`.

Start from `src/models/plugins/_template/plugin.py` (copy it here and follow the numbered
comments). Contract: `forward(x[B,100,6]) -> logits[B,7]`. Restart the app afterwards.

SNN notes: keep spike encoding *inside* the plug-in (the shared input is the same normalised,
masked continuous window as every other model). Override `compute_loss` for spike-rate
regularisers and `visualization_payload` for spike rasters / membrane potentials. If you use
SIDDHA's pre-generated spike datasets instead, document it: that changes preprocessing and
makes the architecture comparison less controlled.

**Step-by-step guide (setup, git, testing, training, uploading): [TEAMMATES.md](../../../../TEAMMATES.md).**
Train the prelim protocol with `python scripts/run_prelim.py --model snn`.
