# Adding your model (1D CNN, TCN, SNN) — step by step

You only write **one folder**: `src/models/plugins/<your_id>/` with `plugin.py` (the model) and `lesson.yaml` (its
pages on the learning website). Everything else — data, windows, split, normalisation, missing-sensor rules, training
loop, metrics, result files and the website — is shared and already works. Your model shows up everywhere automatically.

> The `cnn1d/` and `tcn/` folders already contain a finished `lesson.yaml`: you only add `plugin.py` (and update the
> lesson text if your architecture differs). Rules for lesson files: [CONTENT_GUIDE.md](CONTENT_GUIDE.md).

| Teammate | Model | Folder / `MODEL_ID` |
|---|---|---|
| A | 1D CNN | `cnn1d` |
| A | TCN | `tcn` |
| B | SNN | `snn` |

## The contract (the only thing your model must respect)

```
input  x : float tensor [B, 100, 6]
           B   = batch size
           100 = time steps (5 seconds at 20 Hz)
           6   = watch_acc_x, watch_acc_y, watch_acc_z, watch_gyro_x, watch_gyro_y, watch_gyro_z
           already normalised; a missing sensor is already set to 0
output   : raw logits [B, 7]   (no softmax)
           0 Walking, 1 Jogging, 2 Stairs, 3 Sitting, 4 Standing, 5 Kicking (Soccer), 6 Dribbling (Basketball)
```

Don't normalise, split, window or remove sensors yourself. The shared code already does it the same way for everyone.

---

## 1. One-time setup (≈ 10 minutes)

1. Accept the GitHub invitation to **`Sathvikrn/525_Project`** (check your email).
2. Clone it **to a short path**. On Windows, long paths (over 260 characters) break saving results.
   ```bash
   git clone https://github.com/Sathvikrn/525_Project.git
   cd 525_Project
   ```
3. Create a Python 3.12 environment and install the requirements.
   Windows PowerShell:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cpu    # or a CUDA build if you have a GPU
   pip install -r requirements.txt
   ```
   macOS / Linux:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Download the data and build the windows. The data is **not** in git (330 MB), but this command rebuilds
   exactly the same windows, split and normalisation for everyone:
   ```bash
   python scripts/preprocess.py --download
   ```
5. Check that everything works before you change anything:
   ```bash
   python -m pytest -q
   python scripts/check_plugins.py
   streamlit run app.py
   ```
   All tests should pass, `cnn_lstm` should say `ok`, and your slot should say `not_installed`.

## 2. Make your own branch

```bash
git checkout -b tcn        # use your model id: cnn1d, tcn or snn
```

## 3. Create your plug-in

1. Copy the template folder into your slot (your slot folder already exists with a README).
   PowerShell:
   ```powershell
   Copy-Item src\models\plugins\_template\plugin.py src\models\plugins\tcn\plugin.py
   ```
   macOS / Linux:
   ```bash
   cp src/models/plugins/_template/plugin.py src/models/plugins/tcn/plugin.py
   ```
2. Open `src/models/plugins/tcn/plugin.py` and change:
   * the class name (e.g. `class TCN(HARModelPlugin):`)
   * `MODEL_ID = "tcn"` — **must match the folder name**; empty means "not registered"
   * `DISPLAY_NAME`, `DESCRIPTION`, `AUTHOR`
   * `DEFAULT_HPARAMS` — every size your constructor uses (channels, kernel size, dropout, ...)
   * `__init__`: build your layers from `self.hparams` (useful: `self.in_channels` = 6,
     `self.num_classes` = 7, `self.seq_len` = 100)
   * `forward(x)`: `[B,100,6]` → `[B,7]`. For Conv1d layers, transpose first: `x.transpose(1, 2)` gives `[B,6,100]`.
3. Optional extras:
   * `extract_embedding(x)` → `[B, D]`, the vector before your last layer (enables the Movement Representations page)
   * `compute_loss(logits, targets, inputs, class_weights)` — e.g. an SNN spike-rate penalty added to cross-entropy
   * `visualization_payload(x)` — extra plots on the Inference page (`heatmap`, `lines`, `raster`, `bar`, `text`)
   * `DEFAULT_TRAINING = {"lr": 5e-4}` if your model needs a different learning rate or batch size

A minimal working example of the shape handling (a tiny 1D CNN, **for illustration only**):

```python
import torch
import torch.nn as nn
from src.models.base import HARModelPlugin


class TinyCNN(HARModelPlugin):
    MODEL_ID = "cnn1d"
    DISPLAY_NAME = "1D CNN"
    DEFAULT_HPARAMS = {"channels": 64, "kernel_size": 5, "dropout": 0.3}

    def __init__(self, **kw):
        super().__init__(**kw)
        h = self.hparams
        self.features = nn.Sequential(
            nn.Conv1d(self.in_channels, h["channels"], h["kernel_size"], padding=h["kernel_size"] // 2),
            nn.BatchNorm1d(h["channels"]), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),           # [B, channels]
        )
        self.dropout = nn.Dropout(h["dropout"])
        self.classifier = nn.Linear(h["channels"], self.num_classes)

    def forward(self, x):                                    # x: [B, 100, 6]
        z = self.features(x.transpose(1, 2))                 # Conv1d wants [B, 6, 100]
        return self.classifier(self.dropout(z))              # [B, 7]

    @torch.no_grad()
    def extract_embedding(self, x):
        return self.features(x.transpose(1, 2))
```

## 4. Check it

```bash
python scripts/check_plugins.py
python scripts/check_content.py      # your lesson.yaml pages
python -m pytest -q
```
* `check_content.py` must end with `OK`; it names the file, field and reason for any problem.
* `check_plugins.py` must show your id as **`ok`**. If it says `contract_error` or `import_error`, the last line
  tells you why (e.g. `forward returned (2, 10), expected (2, 7)`).
* `pytest` automatically runs `test_every_installed_plugin_trains_and_predicts[<your_id>]`, which checks the
  output shape, that the loss is finite, that gradients flow, and that a missing gyroscope doesn't crash it.

## 5. Train it (the prelim protocol)

```bash
python scripts/run_prelim.py --model tcn
```
This trains **centralized, seeds 42, 43 and 44** (up to 50 epochs, early stopping on validation Macro-F1), tests
on the 8 unseen people with both sensors, accelerometer missing and gyroscope missing, and prints a results table.
Finished seeds are skipped, so you can re-run it safely. Extra flags are passed through, e.g.
`python scripts/run_prelim.py --model snn --lr 0.0005`.

For reference, the CNN-LSTM takes ~5 minutes per seed on a laptop CPU and gets 0.873 ± 0.010 Macro-F1.

## 6. Look at it on the website

```bash
python run_site.py          # learning-journey website, http://localhost:8000
```
Your lesson pages appear in the Beginner (Models) and Intermediate (Maths of the Models) stages, and your trained
runs appear in every Comparison visual, the live-inference page (including your `visualization_payload` in
"Look inside the model") and the Advanced experiment builder. Results are read on every request: just refresh.
The legacy dashboard (`streamlit run app.py`) still works too.

## 7. Upload your work

Commit **only** your plug-in folder and your own run folders:

```bash
git add src/models/plugins/tcn/
git add artifacts/runs/tcn__*
git commit -m "Add TCN plug-in and prelim runs (seeds 42-44)"
git push -u origin tcn
```
Then open a **Pull Request** on GitHub from your branch into `main`.

Do **not** commit `data/` (too big, rebuilt by `preprocess.py`) or changes to shared files. `.gitignore` already
excludes the data, logs and generated tables.

## Rules (so the comparison stays fair)

* Don't edit anything outside your plug-in folder: not `src/data/`, `src/training/`, `src/evaluation/`,
  `dashboard/`, `configs/` or `app.py`.
* Use the same 3 seeds (42, 43, 44) and `run_prelim.py`, so every model has the same protocol.
* Model-specific settings (size, learning rate) are fine; changing data, split or metrics is not.
* If the contract doesn't let you do something, ask, and we change the shared code for everyone.

## SNN notes

* Start from the same `[B,100,6]` window and do the spike encoding **inside** `forward` (e.g. rate or delta coding).
* Put spike-rate regularisers in `compute_loss` (call `super().compute_loss(...)` and add your term).
* Return spike rasters (`{"kind": "raster", "spikes": 0/1 array [neurons, time]}`) or membrane potentials
  (`{"kind": "lines", ...}`) from `visualization_payload`; the website draws them.
* Don't use SIDDHA's pre-made spike files: they come from different preprocessing and would make the comparison unfair.

## Troubleshooting

| Problem | Fix |
|---|---|
| Your id says `not_installed` | The file must be exactly `src/models/plugins/<id>/plugin.py` and `MODEL_ID` must not be empty |
| `forward returned (B, X)` error | The last layer must output 7 (`self.num_classes`) values; don't softmax |
| Conv1d shape error | Transpose: `x.transpose(1, 2)` turns `[B,100,6]` into `[B,6,100]` |
| `windows_X.npy not found` | Run `python scripts/preprocess.py --download` |
| `FileNotFoundError` / path errors on Windows | Clone into a short path such as `C:\Users\<you>\525_Project` |
| Model missing from the website | Refresh the browser (website) or restart `streamlit run app.py` (legacy dashboard) |
| Your lesson page is missing | Run `python scripts/check_content.py`: pages with errors are hidden until fixed |
| Results don't change after editing your model | Re-run with `--overwrite`: `python scripts/run_prelim.py --model tcn --overwrite` |
