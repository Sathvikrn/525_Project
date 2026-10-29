# Slot: `tcn` — TCN (Temporal Convolutional Network) (Teammate A)

This folder is a reserved plug-in slot. It is shown as **Not installed** until it contains a
`plugin.py` defining a `HARModelPlugin` subclass with `MODEL_ID = "tcn"`.

Start from `src/models/plugins/_template/plugin.py` (copy it here and follow the numbered
comments). Contract: `forward(x[B,100,6]) -> logits[B,7]`. Restart the app afterwards.

**Step-by-step guide (setup, git, testing, training, uploading): [TEAMMATES.md](../../../../TEAMMATES.md).**
Train the prelim protocol with `python scripts/run_prelim.py --model tcn`.
