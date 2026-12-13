# SensorDrop: smartwatch activity recognition when a sensor switches off

**Live website: https://sathvikrn.github.io/525_Project/** (nothing to install)

**Demo video:** [Watch on Google Drive](https://drive.google.com/file/d/1ZvuAQaK7yDZ4QB8Hm9fstaQKP7VHwznx/view?usp=sharing)

**Team:** Colin Benites, Sathvik Nookala, and Anthony Wilson (University of Arizona)

![SensorDrop home page: switching off the gyroscope changes the prediction from Jogging to Walking](docs/screenshots/sensordrop/home_demo.gif)

*Switch off the gyroscope and the CNN-LSTM mistakes jogging for walking.*

| SNN lesson | Centralized vs federated training |
|---|---|
| ![SNN lesson comparing a biological neuron with a spiking neuron](docs/screenshots/sensordrop/snn_lesson.png) | ![Test Macro-F1 for all four models with the accelerometer missing](docs/screenshots/sensordrop/federated_comparison.png) |

ECE 425/525 Deep Learning Interactive Toolkit. A shared, model-agnostic pipeline that compares
deep-learning architectures (CNN-LSTM, 1D CNN, TCN, SNN) for human activity recognition on the
**real SIDDHA** dataset under **identical** data, subject split, normalisation, missing-sensor definitions
and metrics, plus an interactive **learning-journey website** (Beginner → Intermediate → Advanced) and the original
Streamlit dashboard. Models are trained offline; both local apps run them live for inference and read
saved results elsewhere. The hosted website shows predictions computed ahead of time with the same models.

**Protocol: smartwatch only (accelerometer + gyroscope, 6 channels),
7 activities.** All four models are trained centralized and federated (FedAvg and FedProx, 35 clients = 35 training
people, up to 100 rounds × 2 local epochs, seeds 42/43/44), on the same data, split and metrics.

> Results: [RESULTS.md](RESULTS.md), generated from the actual runs in `artifacts/runs/`.

## Quick start: run it on your computer

Only needed to retrain a model, change settings or add your own; otherwise use the live website.
You need Python 3.12. The trained models are in this repository, so nothing has to be retrained. The dataset is not in
git: the `preprocess.py` step downloads it from Hugging Face (about 330 MB) and rebuilds the windows.

Windows PowerShell:

```powershell
git clone https://github.com/Sathvikrn/525_Project.git
cd 525_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/preprocess.py --download
python run_site.py
```

Linux / macOS:

```bash
git clone https://github.com/Sathvikrn/525_Project.git
cd 525_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/preprocess.py --download
python run_site.py
```

The site opens at http://localhost:8000. Good first stop: switch the gyroscope off on the home page and watch the
prediction change. On Windows, clone to a short path (see the note in section 7). The original Streamlit dashboard
still works: `streamlit run app.py`.

> **Teammates adding 1D CNN, TCN or SNN: follow [TEAMMATES.md](TEAMMATES.md).**

---

## 1. Purpose

How well do different architectures recognise 7 everyday activities from a wrist-worn smartwatch alone,
and how much do they lose when the watch accelerometer or gyroscope is unavailable?

## 2. Architecture

```
data/raw/data.parquet ──► audit ──► watch only, 7 activities ──► 5-s windows [N,100,6] (memmap .npy)
                                                                │
                configs/subject_split.json (35/8/8 subjects) ◄──┤
                artifacts/normalization.json (train-only) ◄─────┘
                                                                │
          src/data/missing.py  (shared missing-sensor engine: normalise, then zero a sensor's channels)
                                                                │
          src/models/registry.py ── auto-discovers src/models/plugins/<id>/plugin.py
                                                                │
   src/training/trainer.py (centralized)     src/federated/engine.py (FedAvg / FedProx, 1 subject = 1 client)
                                                                │
          src/experiments/pipeline.py ─► artifacts/runs/<run_id>/ (checkpoint, history, metrics, robustness, ...)
                                                                │
              run_site.py  →  server/ (FastAPI) + web/dist (React): learning-journey website (read-only)
                                   app.py (legacy Streamlit dashboard, read-only)
```

| Folder | Content |
|---|---|
| `src/constants.py` | **the protocol**: device, 6-channel order, 2 sensors, 7 activity labels, paths, pinned dataset revision |
| `src/data/` | `raw.py` download/read · `audit.py` · `preprocess.py` windowing · `split.py` subject split · `normalization.py` · `missing.py` sensor scenarios · `dataset.py` `WindowStore` (shared data interface) |
| `src/models/` | `base.py` `HARModelPlugin` contract · `registry.py` discovery + self-check · `plugins/cnn_lstm`, `cnn1d`, `tcn`, `snn` · `plugins/_template` for new models |
| `src/training/trainer.py` | shared epoch loop, early stopping |
| `src/federated/` | FedAvg + FedProx (1 training subject = 1 client) |
| `src/evaluation/` | metrics (Macro-F1 primary), result collection / seed aggregation |
| `src/experiments/` | `RunSpec` + exact run resolution, CLI parsing, end-to-end run pipeline |
| `server/` | FastAPI backend of the website: lesson loader/validator (`content.py`), live source viewer (`source.py`), data API (`data_api.py`) |
| `web/` | React + TypeScript frontend (`src/`), committed production build (`dist/`), visual registry `src/visuals/registry.ts` |
| `content/` | lesson pages (YAML) for Beginner / Intermediate / Advanced; model lessons live in `src/models/plugins/<id>/lesson.yaml` |
| `site.yaml` | website title, creators, intro text |
| `dashboard/` | legacy Streamlit dashboard (one module per page) |
| `scripts/` | preprocessing, smoke test, experiment suite, embeddings, summaries, screenshots, plug-in check |
| `tests/` | pytest suite (unit + real-data + dashboard) |

## 3. Dataset and protocol

**SIDDHA - Smart Inertial Device Data from Human Activities**, Hugging Face `neuromorphic-polito/siddha`,
DOI [10.57967/hf/7708](https://doi.org/10.57967/hf/7708), MIT licence; the reconstructed release of WISDM.
We use the official `datasets/data.parquet` pinned to revision `e8e8789`, verified by SHA-256 (`f1397d22…f8e37`).

**Protocol:** only the **smartwatch** (dominant wrist) and **7 activities**:
Walking, Jogging, Stairs, Sitting, Standing, Kicking (Soccer), Dribbling (Basketball).
Channel order: `watch_acc_x, watch_acc_y, watch_acc_z, watch_gyro_x, watch_gyro_y, watch_gyro_z`.
Each activity was recorded for about 3 minutes: 3 min × 60 s × 20 Hz ≈ 3,600 samples.

### Audit findings (`artifacts/audit/`, covers the whole dataset)
* 6,523,260 rows, 51 subjects (IDs 0-50), 18 activities, phone + watch.
* Exactly 20 Hz: every interval is 0.05 s; max deviation from the grid 2.8e-14 s; 0 duplicates, 0 gaps, 0 NaNs.
* For the protocol, 351 of 357 subject × activity pairs have watch data. Missing: subject 16 Jogging,
  37 Stairs, 40 Stairs, 40 Standing, 42 Stairs, 49 Kicking.

### Windowing rules (`src/data/preprocess.py`, report in `artifacts/audit/alignment_report.json`)
R1 only the watch recording and the 7 activities; timestamps → ticks `round(t/0.05)`, no interpolation ·
R2 duplicate ticks keep the first sample (none occurred) · R3 windows never cross a time gap (none occurred) ·
R4 non-overlapping 100-sample (5 s) windows; the trailing partial window (< 5 s) is dropped · R5 pairs without
watch data give no windows.

Recordings have 3,591-3,601 samples (not exactly 3,600), so **342 recordings give 35 windows and 9 give 36**:
**12,294 windows of [100 × 6]** (float32, `data/processed/windows_X.npy`, memory-mapped). Each activity has
1,680-1,788 windows, so classes are balanced and plain cross-entropy is used.

### Subject split (`configs/subject_split.json`, frozen)
Deterministic and coverage-aware (seed 42); all 7 activities occur in every part; a test fails on any overlap.
The IDs were kept from the project's first frozen split (they satisfy the 7-activity coverage rule).

* **Train (35):** 0 1 2 3 6 7 9 10 11 13 14 15 16 17 18 19 21 23 24 25 29 34 35 36 37 38 39 40 41 42 43 44 45 48 49
* **Validation (8):** 4 5 8 26 28 31 33 50
* **Test (8):** 12 20 22 27 30 32 46 47

Windows: training subjects 8,372 (7,177 train + 956 local holdout + 239 gap), validation 1,962, test 1,960.
The local holdout (last 10% of each training recording, after a 1-window gap) is only used for per-client F1 in
FL; centralized training uses the 7,177 train windows.

### Normalisation (`artifacts/normalization.json`)
Per-channel mean/std from the training windows of the 35 training subjects only, applied to every split.

## 4. Missing sensors

Shared policy for every architecture (`src/data/missing.py`): **normalise first, then set the channels of an
unavailable sensor to zero**; the input stays `[B,100,6]`. Test scenarios:
`full` (acc + gyro), `watch_acc_missing` (gyro only), `watch_gyro_missing` (acc only).
`F1 drop = F1_full - F1_scenario`, `retention = F1_scenario / F1_full`.

## 5. Models and plug-ins

Contract (`src/models/base.py`): `forward(x[B,100,6]) -> logits[B,7]`; shared `predict`, `predict_proba`;
optional `extract_embedding`, `compute_loss`, `visualization_payload`, `metadata`. The registry imports every
`src/models/plugins/<id>/plugin.py`, registers each `HARModelPlugin` subclass with a `MODEL_ID`, and runs a
`[2,100,6] -> [2,7]` self-check. Broken plug-ins are reported and never crash the app; empty slots show **Not installed**.

**CNN-LSTM** (`src/models/plugins/cnn_lstm/plugin.py`, **176,455 parameters**): `[B,100,6]` -> transpose ->
Conv1d 6->64 k5 + BN + ReLU -> Conv1d 64->128 k5 + BN + ReLU -> Dropout 0.3 -> LSTM (128 hidden, 1 layer)
-> final hidden state (embedding) -> Dropout 0.3 -> Linear 128->7. All sizes configurable via `--hp`.

**1D CNN** (`plugins/cnn1d`, 11,751 parameters): two temporal convolutions with max pooling and global average pooling.
**TCN** (`plugins/tcn`, 7,591 parameters): residual causal convolutions with dilations 1, 2, 4, 8, 16.
**SNN** (`plugins/snn`, 171,783 parameters): rate-coded input spikes into stacked leaky integrate-and-fire layers.

## 6. Training

* Adam, lr 1e-3, batch 64, gradient clipping 5, CrossEntropy (unweighted).
* Centralized: max 50 epochs, early stopping on validation Macro-F1 (patience 8), best checkpoint only.
  Seeds 42/43/44 stopped at epochs 26/28/35 (best 18/20/27). The test set is never used for selection.
* Hyper-parameters are the planned defaults. (A small validation-only check on the earlier 18-activity setup
  found lr 1e-3, lr 3e-3 and dropout 0.5 within 0.005 Macro-F1 of each other; archived.)
* FL: one subject = one client, up to 100 rounds × 2 local epochs, early stop after 20 rounds without improvement; FedAvg sample-weighted averaging (integer BatchNorm
  counters take the max); FedProx adds (mu/2)·||w - w_global||² with a fixed per-round global reference.
  FL reduces the need to centralise raw data; it is not a privacy guarantee.
  A first batch capped at 30 rounds was still improving when it stopped (about 4-7 Macro-F1 points lower), so all
  federated runs were redone with up to 100 rounds; only the 100-round runs are kept in `artifacts/runs/`.

## 7. Setup

Python 3.12. Windows PowerShell:

```powershell
cd 525_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt
```

Linux / macOS:

```bash
cd 525_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> Windows note: keep the project at a short path (e.g. `C:\Users\<you>\525_Project`) or enable
> long paths - run directories plus file names exceed 260 characters under deeply nested folders.

## 8. Commands (all verified)

```bash
# download (pinned official revision, hash-checked) + audit + windows + split + normalisation (~15 s)
python scripts/preprocess.py --download

# real-data end-to-end smoke test (subset of 14 subjects; writes artifacts/smoke/, ~15 s)
python scripts/smoke_test.py

# centralized, 3 seeds, for any model (finished seeds are skipped; CNN-LSTM takes ~5 min per seed on a laptop CPU)
python scripts/run_prelim.py --model cnn_lstm

# (re)evaluate the missing-sensor scenarios, embeddings, result tables
python evaluate_robustness.py --all
python scripts/compute_embeddings.py --run-id cnn_lstm__centralized__clients_35__full__seed_42
python scripts/summarize_results.py

# learning-journey website (http://localhost:8000)
python run_site.py
python scripts/check_content.py      # validate lesson pages

# legacy dashboard
streamlit run app.py

# tests
python -m pytest -q
python scripts/check_plugins.py

# federated learning (rounds, local epochs, mu and patience come from configs/default.yaml)
python train_federated.py --model cnn_lstm --method fedavg --clients 35 --client-missingness full --seed 42
python train_federated.py --model cnn_lstm --method fedprox --clients 35 --client-missingness full --seed 42
python scripts/run_fl.py      # all 24 federated runs (4 models x 2 methods x 3 seeds), 4 at a time; skips finished runs
python scripts/run_experiments.py --model cnn_lstm --seeds 42 43 44 --workers 4 --threads 3
```

Useful flags: `--threads N`, `--device cpu|cuda`, `--hp key=value` (architecture; auto-tags the run variant),
`--lr`, `--batch-size`, `--class-weighted`, `--epochs`, `--patience`, `--modality-dropout`, `--overwrite`.
Defaults live in `configs/default.yaml` (precedence: YAML < plug-in `DEFAULT_TRAINING` < CLI).

## 9. Artifacts

Run ID: `<model>__<method>__clients_<N>__<full|mixed>__seed_<S>[__<variant>]`,
e.g. `cnn_lstm__centralized__clients_35__full__seed_42`.

```
artifacts/runs/<run_id>/
  config.json            spec, model hparams, training settings, split + normalisation hashes, timing
  checkpoint.pt          best checkpoint (validation Macro-F1)
  training_history.csv   per epoch / per round: loss, val accuracy, val Macro-F1
  metrics.json           val + test metrics, per-class P/R/F1, confusion matrix, per-subject F1
  robustness.json        val + test metrics for all sensor scenarios, F1 drop, retention
  client_assignment.json training subjects and their sensor condition
  profile.json           parameter count, checkpoint size, CPU latency / throughput, training time
  embeddings.parquet     (optional) PCA/UMAP of learned representations
artifacts/audit/          dataset audit + windowing reports (csv/json/md)
artifacts/results/        results_by_run.csv, results_by_config.csv, results_summary.md
artifacts/smoke/          smoke-test data and runs (NOT scientific results)
artifacts/archive_18class_12ch/  earlier 18-activity, phone+watch results (not used by the current code)
```

The dashboard discovers runs by scanning `artifacts/runs/`. A configuration is shown only if a run whose stored
`config.json` matches **every** field exists; otherwise the page says so and prints the exact training command.

## 10. Website and dashboard

**Learning-journey website (SensorDrop)** (`python run_site.py`): a one-screen home page with a live demo (a real
checkpoint flips Jogging → Walking when the gyroscope is switched off), an optional six-question placement check that
sets the starting level, and a journey map. Each stop is a short deck of steps (Back/Next or arrow keys) that is
scaled to fit the screen, so pages do not scroll. *Beginner*: one animated page per subject (ML, CNN, SNN, CNN-LSTM,
TCN, federated learning on our 35 training people). *Intermediate*: interactive formulas (Maths of the Models) and
real trained-model comparisons (data, live inference, metrics, curves, confusion matrices, embeddings, missing
sensors, centralized vs FedAvg vs FedProx). *Advanced*: code map and an experiment builder that generates exact
training commands. Every visual has an **Explain** button (guided tour) and a **Code** button that opens the live source code with a
line-by-line explanation beside it. Two earlier simulated federated what-if pages are kept in `content_archive/`.
Adding or editing pages and visuals: **[CONTENT_GUIDE.md](CONTENT_GUIDE.md)**. Frontend development needs Node.js 20+
(`cd web && npm install && npm run dev`); everyone else uses the committed build.

**Hosted version (no server).** The public site is plain files: every prediction it can show (3,922 windows x 36 runs x
4 sensor settings) is computed ahead of time with the trained checkpoints. Training and new models need a local copy.

```bash
python scripts/export_static.py                       # predictions, results, lessons -> web/static-data/ (needs the data step)
cd web && npm install && npm run build:static && cd ..        # -> site_static/, upload this folder to any static host
python run_site.py --port 8011 --no-browser           # in another terminal, then compare the two versions:
node scripts/check_static.mjs http://127.0.0.1:8011
```

**Legacy Streamlit dashboard** (`streamlit run app.py`):

Overview · Sensor Explorer (original signal vs model input after masking) · Inference (exact checkpoint, sensor
toggles, full-sensor vs masked prediction, top-k probabilities, plug-in visualisations) · Federated Learning Results ·
Missing-Sensor Robustness · Model Comparison (matched runs only) · Movement Representations (PCA/UMAP of
walking/jogging/stairs embeddings) · Plug-in Status.

## 11. Teammate plug-in guide (1D CNN, TCN, SNN)

Full walkthrough with git commands: [TEAMMATES.md](TEAMMATES.md). Short version:


1. `cp -r src/models/plugins/_template src/models/plugins/tcn` (or `cnn1d`, `snn`).
2. In `plugin.py`: set `MODEL_ID = "tcn"`, `DISPLAY_NAME`, `DEFAULT_HPARAMS`; build layers in `__init__` from `self.hparams`.
3. `forward(x)`: `x` is `[B,100,6]` (watch acc xyz + gyro xyz), normalised, missing sensors zeroed; return raw logits `[B,7]`.
4. Optional: `extract_embedding(x) -> [B,D]`; `compute_loss(...)`; `visualization_payload(x)`; `DEFAULT_TRAINING = {"lr": ...}`.
5. `python scripts/check_plugins.py` and `python -m pytest -q`.
6. Train the prelim protocol (3 seeds + results table): `python scripts/run_prelim.py --model tcn`.
7. Add `lesson.yaml` next to `plugin.py` (copy `_template/lesson.yaml`) for the model's Beginner and Maths pages; check with `python scripts/check_content.py` ([CONTENT_GUIDE.md](CONTENT_GUIDE.md)).
8. Refresh `python run_site.py` (or restart `streamlit run app.py` for the legacy dashboard).

No edits to the dashboard, data pipeline, training/FL engine, metrics, missing-sensor engine or result storage are
needed (the test `test_dropin_plugin_works_through_shared_trainers` proves this with a dummy plug-in loaded from outside `src/`).

**SNN:** keep spike encoding inside the plug-in, starting from the same continuous normalised window; override
`compute_loss` for spike regularisers and return `raster`/`lines` items from `visualization_payload`. Using SIDDHA's
pre-generated spike datasets instead would change preprocessing and make the comparison less controlled.

## 12. Testing

`python -m pytest -q` (62 tests with all four models installed) - data (channel order, 6 channels, 7 classes, 100 samples/window, no leakage,
windows never cross gaps, phone and non-protocol data excluded, train-only normalisation, masking of exactly the
intended channels, holdout separation), models (shapes, configurability, discovery, missing/broken plug-ins, drop-in
dummy plug-in, template validity), federated (weighted FedAvg incl. integer buffers, FedProx penalty and gradient,
tiny FL rounds, client identities and sampling, persistent MIXED assignment), artifacts (exact resolution, no
fallback), dashboard (every page renders; selector resolves the exact run; toggles change the input).
`scripts/smoke_test.py` is the real-data integration test.

## 13. Known limitations

* Only 8 test subjects: per-subject variance is large (worst test subject F1 ≈ 0.65-0.70); report seed means ± std.
* The SNN was trained with its own settings (AdamW, weight decay 0.05, batch 256, up to 60 epochs, patience 15); the
  other three use the shared defaults. Its spike draws depend on the device, so re-scoring on CPU differs from the
  saved GPU numbers by up to 0.008 Macro-F1.
* Zero-filling a missing sensor is the shared fair baseline, not the best imputation strategy.
* Model selection uses full-sensor validation F1.
* SIDDHA timestamps are per-recording relative times from the authors' reconstruction.
* CPU-only environment; hyper-parameters were not extensively tuned.
* FL gives no privacy guarantee by itself (no differential
  privacy or secure aggregation).

## 14. Smoke results vs scientific results

`artifacts/smoke/` contains 1-epoch / 2-round runs on a subject subset that only verify the software path; their
numbers are meaningless as results. Scientific results are only the runs in `artifacts/runs/`, summarised in `RESULTS.md`.

## 15. Acknowledgments

* **Dataset:** [SIDDHA](https://doi.org/10.57967/hf/7708) (MIT licence), the reconstructed release of WISDM.
* **Models:** all four models were trained for this project; no third-party pretrained models are used. The SNN draws on
  the [snnTorch](https://snntorch.readthedocs.io/en/latest/) documentation and tutorial.
* **Open-source libraries:** PyTorch, NumPy, pandas, PyArrow, scikit-learn, umap-learn, Plotly, Streamlit, FastAPI,
  Uvicorn, Hugging Face Hub, React, React Router, Framer Motion, KaTeX, highlight.js, Marked, TypeScript and Vite.
