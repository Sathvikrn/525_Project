# Results: smartwatch only, 7 activities

All numbers are read from `artifacts/runs/*` (test set = 8 unseen subjects: 12, 20, 22, 27, 30, 32, 46, 47;
1,960 windows). Model selection used only the 8 validation subjects.

## All four models (test Macro-F1, mean ± std over seeds 42, 43, 44)

| Model | Parameters | Both sensors | Accelerometer missing | Gyroscope missing |
|---|---:|---:|---:|---:|
| **CNN-LSTM** | 176,455 | **0.873 ± 0.010** | 0.588 ± 0.064 | 0.374 ± 0.050 |
| TCN | 7,591 | 0.835 ± 0.015 | 0.536 ± 0.036 | 0.255 ± 0.065 |
| 1D CNN | 11,751 | 0.827 ± 0.032 | 0.493 ± 0.014 | 0.383 ± 0.015 |
| SNN | 171,783 | 0.695 ± 0.028 | 0.127 ± 0.003 | 0.202 ± 0.021 |

All four use the same split, windows and normalisation. The SNN used its own training settings (see README section 13).

## Federated training (test Macro-F1, mean ± std over seeds 42, 43, 44)

35 clients, one per training person, up to 100 rounds × 2 local epochs. FedProx uses μ = 0.01.

| Model | Training | Both sensors | Accelerometer missing | Gyroscope missing |
|---|---|---:|---:|---:|
| CNN-LSTM | Centralized | 0.873 ± 0.010 | 0.588 ± 0.064 | 0.374 ± 0.050 |
| CNN-LSTM | FedAvg | 0.807 ± 0.005 | 0.409 ± 0.012 | 0.364 ± 0.015 |
| CNN-LSTM | FedProx | 0.804 ± 0.018 | 0.417 ± 0.052 | 0.366 ± 0.008 |
| TCN | Centralized | 0.835 ± 0.015 | 0.536 ± 0.036 | 0.255 ± 0.065 |
| TCN | FedAvg | 0.677 ± 0.019 | 0.303 ± 0.032 | 0.396 ± 0.079 |
| TCN | FedProx | 0.675 ± 0.019 | 0.303 ± 0.032 | 0.395 ± 0.082 |
| 1D CNN | Centralized | 0.827 ± 0.032 | 0.493 ± 0.014 | 0.383 ± 0.015 |
| 1D CNN | FedAvg | 0.761 ± 0.022 | 0.312 ± 0.060 | 0.357 ± 0.007 |
| 1D CNN | FedProx | 0.764 ± 0.015 | 0.312 ± 0.065 | 0.358 ± 0.012 |
| SNN | Centralized | 0.695 ± 0.028 | 0.127 ± 0.003 | 0.202 ± 0.021 |
| SNN | FedAvg | 0.712 ± 0.008 | 0.134 ± 0.020 | 0.317 ± 0.042 |
| SNN | FedProx | 0.712 ± 0.010 | 0.134 ± 0.018 | 0.324 ± 0.041 |

The rest of this file details the centralized CNN-LSTM.

## Setup

| Item | Value |
|---|---|
| Data | SIDDHA (official HF release, hash-verified), **smartwatch only**: accelerometer + gyroscope = 6 channels |
| Activities (7) | Walking, Jogging, Stairs, Sitting, Standing, Kicking (Soccer), Dribbling (Basketball) |
| Windows | 5 s = 100 samples at 20 Hz, non-overlapping; 35 per recording (36 for 9 recordings); **12,294** total |
| Split (by person) | 35 train / 8 validation / 8 test subjects (≈70/15/15) |
| Normalisation | per-channel z-score, training subjects only |
| Model | CNN-LSTM, 176,455 parameters (Conv1D 6→64→128, k=5, BN, ReLU, dropout 0.3, LSTM 128, Linear 128→7) |
| Training | centralized, Adam lr 1e-3, batch 64, max 50 epochs, early stop on val Macro-F1 (patience 8) |
| Seeds | 42, 43, 44 (best epochs 18, 20, 27) |

## Test results (mean ± std over 3 seeds)

| Sensors at test time | Accuracy | Macro-F1 | Retention |
|---|---|---|---|
| Accelerometer + gyroscope | 0.873 ± 0.010 | **0.873 ± 0.010** | 100% |
| Accelerometer missing (gyro only) | | 0.588 ± 0.064 | 67% |
| Gyroscope missing (accel only) | | 0.374 ± 0.050 | 43% |

Validation Macro-F1: 0.856 / 0.850 / 0.861. Worst test subject: subject 20 in every seed (F1 0.65–0.70).

## Per-activity F1 (all sensors, mean of 3 seeds)

| Activity | F1 |
|---|---|
| Jogging | 0.962 |
| Standing | 0.900 |
| Dribbling (Basketball) | 0.891 |
| Sitting | 0.869 |
| Walking | 0.863 |
| Kicking (Soccer) | 0.849 |
| Stairs | 0.779 |

Most frequent confusions (summed over seeds): Stairs → Walking (103), Stairs → Kicking (82),
Sitting → Standing (64), Standing → Kicking (58).

## Observations

1. With the watch alone, 7 activities are recognised well (0.87 Macro-F1 on unseen people).
2. The gyroscope carries more information than the accelerometer for this model: without it F1 drops to 0.37,
   without the accelerometer to 0.59. (This is with zero-filling a model trained on both sensors.)
3. Stairs is the hardest class, mostly confused with walking.

## Earlier setup

The earlier 18-activity / 12-channel (phone + watch) results are not part of this protocol and are not in this repository.
