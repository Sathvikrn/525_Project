# Slot: `snn` — Spiking Neural Network (installed)

`plugin.py` defines `SNN` (`MODEL_ID = "snn"`): Linear + snnTorch `Leaky` LIF layers, hidden sizes
`[512, 256, 128]`, logits = output spike counts over the 100-step window.

**Data flow:** the plug-in receives the same normalised, sensor-masked continuous window `[B,100,6]` as every other
model and rate-codes it internally (per-step Bernoulli, `p = clip((x + clip) / (2*clip), 0, 1)`, `clip = 3`). SIDDHA's
pre-generated `spike_pr` files are not used. In eval mode the Bernoulli draws use a fixed seed.

Extras: `extract_embedding` (last hidden layer firing rate), `visualization_payload` (input/hidden/output spike rasters,
output membrane potential, firing rate per layer). Default lr 3e-3.

Train: `python scripts/run_prelim.py --model snn` (3 seeds; ~45 s/epoch on CPU, so this is slow).

## Optional: watch + phone input (12 channels)

Separate from the watch-only protocol (nothing in `artifacts/runs/` or the dashboard changes):

```
python scripts/preprocess_watch_phone.py        # data/processed_watch_phone/ (12,255 windows [100 x 12]) + normalisation
python train_watch_phone.py --model snn --sensors watch_phone --device cuda --batch-size 128 --optimizer adamw --weight-decay 0.05
```

`--sensors watch | phone | watch_phone` slices columns of the same windows, so the three are directly comparable.
Same subject split and train-only normalisation as the watch-only protocol; a sample is kept only when watch and phone
both have it at the same 20 Hz tick. Results go to `artifacts/runs_watch_phone/<run_id>/` (robustness covers the watch,
phone and each accelerometer/gyroscope missing scenario).
