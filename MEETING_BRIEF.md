# Team meeting brief: preliminary submission (watch only, 7 activities)

## 1. One-sentence summary
I built the shared pipeline for the whole team and trained my CNN-LSTM on it: real SIDDHA data → audit →
watch-only, 7-activity, 5-second windows → 35/8/8 split by person → train-only normalisation → shared
missing-sensor rules → plug-in model system → training → evaluation → Streamlit dashboard.

## 2. Data: what we used and how
* **Dataset:** SIDDHA (cleaned/reconstructed WISDM), Hugging Face `neuromorphic-polito/siddha`, DOI 10.57967/hf/7708.
  Official parquet, pinned version, file hash verified.
* **Protocol (from the whiteboard):** **smartwatch only** (dominant wrist), **accelerometer + gyroscope = 6 channels**,
  **7 activities**: Walking, Jogging, Stairs, Sitting, Standing, Kicking (soccer), Dribbling (basketball).
  The phone and the other 11 activities are not used.
* **Audit (checked, not assumed):** exactly **20 Hz**, no duplicate timestamps, no gaps, no NaNs. Each activity ≈ 3 min
  (3 × 60 s × 20 Hz ≈ 3,600 samples). 351 of the 357 person/activity recordings exist in the watch data
  (missing: subject 16 jogging, 37 stairs, 40 stairs, 40 standing, 42 stairs, 49 kicking).
* **Windows:** **5 s = 100 samples, no overlap**. Recordings are 3,591–3,601 samples (not exactly 3,600), so
  342 recordings give **35** windows and 9 give 36; the partial last window is dropped.
  Total **12,294 windows of [100 × 6]**. Each activity has 1,680–1,788 windows (balanced).
* **Split by person (70/15/15):** 35 train / 8 validation / 8 test, all 7 activities in every part.
  * Validation subjects: 4, 5, 8, 26, 28, 31, 33, 50 (1,962 windows)
  * Test subjects: 12, 20, 22, 27, 30, 32, 46, 47 (1,960 windows)
  * Training: 7,177 windows used for training
* **Normalisation ("STD for norm"):** per-channel mean/std from the **training people only**, applied to val/test.
* **Missing sensors (same for every model):** normalise, then set the missing sensor's 3 channels to **zero**.
  3 test situations: both sensors, accelerometer missing, gyroscope missing.

## 3. My model: CNN-LSTM
```
Input [B,100,6] → Conv1D 6→64 (k=5) + BatchNorm + ReLU
               → Conv1D 64→128 (k=5) + BatchNorm + ReLU → Dropout 0.3
               → LSTM (128 hidden, 1 layer) → last hidden state (embedding)
               → Dropout 0.3 → Linear 128→7 (logits)
```
* **176,455 parameters**, 0.7 MB checkpoint, ~1.6 ms per window on a laptop CPU.
* **Training:** centralized, Adam lr 0.001, batch 64, cross-entropy, max 50 epochs, early stopping on
  **validation Macro-F1** (patience 8), keep the best checkpoint. The test set is never used to choose anything.
* **Seeds 42, 43, 44:** stopped at epochs 26 / 28 / 35, best epochs 18 / 20 / 27, ~5 min each.
* **In plain words:** the convolutions turn each moment into 128 numbers describing the local motion (~0.45 s);
  the LSTM reads the 100 steps in order and keeps a 128-number memory; its final memory summarises the window;
  the last layer turns that into 7 scores and the highest one is the prediction.

## 4. Results (REAL, test set = 8 unseen people, mean ± std over 3 seeds)
| Sensors at test time | Macro-F1 | Kept |
|---|---|---|
| Accelerometer + gyroscope | **0.873 ± 0.010** (accuracy also 0.873) | 100% |
| Accelerometer missing (gyro only) | 0.588 ± 0.064 | 67% |
| Gyroscope missing (accel only) | 0.374 ± 0.050 | 43% |

Per activity (both sensors): Jogging 0.96 · Standing 0.90 · Dribbling 0.89 · Sitting 0.87 · Walking 0.86 ·
Kicking 0.85 · Stairs 0.78. Accuracy 0.873 means about 1,711 of the 1,960 test windows were correct.

**Talking points:**
1. **A watch alone works well**: 0.87 Macro-F1 on people the model never saw, stable across seeds (± 0.01).
2. **The gyroscope matters more than the accelerometer** for this model: without it F1 drops to 0.37,
   without the accelerometer to 0.59. (Zeroing a sensor in a model trained with both; expected to hurt.)
3. **Stairs is hardest**, mostly confused with walking; sitting vs standing is the next confusion.
4. **Subject 20** is the hardest test person in every seed (F1 0.65–0.70), so person-to-person variation is real.

## 5. What teammates need to do (1D CNN, TCN, SNN)
1. Copy `src/models/plugins/_template/` to `src/models/plugins/cnn1d` (or `tcn`, `snn`).
2. Set `MODEL_ID`, write `__init__` + `forward`: input **`[B,100,6]`** → output logits **`[B,7]`**.
3. Run `python scripts/check_plugins.py` and `python -m pytest -q`.
4. Train 3 seeds: `python train_centralized.py --model tcn --seed 42` (then 43, 44).
5. Restart the dashboard; the model appears automatically, including on Model Comparison.
* SNN: do spike encoding *inside* the plug-in, from the same windows (keeps the comparison fair).
* Don't change data, split, normalisation, sensor rules, metrics or the dashboard.

## 6. Status
* **Done and tested:** watch-only pipeline, CNN-LSTM (3 seeds), 8-page dashboard, 41 automated tests, real-data smoke test.
* **Next:** teammates' plug-ins (3 seeds each), then compare on the Model Comparison page.
* **Later (not in the prelim):** federated learning (FedAvg / FedProx) is built and tested and can run on the same data.
* Wording: FL *reduces the need to centralise raw data*; it does not guarantee privacy.
