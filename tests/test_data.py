import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import ROOT, requires_real
from src.constants import CHANNELS, IDX_TO_NAME, MODALITIES, NUM_CHANNELS, NUM_CLASSES, WINDOW_LEN
from src.data.dataset import assign_roles
from src.data.missing import SCENARIOS, apply_mask, apply_scenario, channel_mask, random_modality_dropout, scenario_mask
from src.data.normalization import fit_normalization, normalize
from src.data.preprocess import align_and_window


def test_canonical_channel_order():
    assert CHANNELS == ["watch_acc_x", "watch_acc_y", "watch_acc_z", "watch_gyro_x", "watch_gyro_y", "watch_gyro_z"]
    assert len(CHANNELS) == 6 and set(MODALITIES) == {"watch_acc", "watch_gyro"}
    for mod, idx in MODALITIES.items():
        assert [CHANNELS[i] for i in idx] == [f"{mod}_{a}" for a in "xyz"]


def test_activity_mapping_has_7_protocol_classes():
    assert NUM_CLASSES == 7
    assert IDX_TO_NAME == ["Walking", "Jogging", "Stairs", "Sitting", "Standing", "Kicking (Soccer)",
                           "Dribbling (Basketball)"]


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_masking_modifies_exactly_intended_channels(scenario):
    x = np.random.default_rng(0).normal(size=(3, WINDOW_LEN, NUM_CHANNELS)).astype(np.float32) + 5.0
    out = apply_scenario(x, scenario)
    removed = [i for m in MODALITIES if m not in SCENARIOS[scenario] for i in MODALITIES[m]]
    kept = [i for i in range(NUM_CHANNELS) if i not in removed]
    assert np.all(out[..., removed] == 0)
    np.testing.assert_array_equal(out[..., kept], x[..., kept])
    # torch path identical
    np.testing.assert_array_equal(apply_mask(torch.from_numpy(x), scenario_mask(scenario)).numpy(), out)


def test_channel_mask_rejects_unknown():
    with pytest.raises(ValueError):
        channel_mask(["phone_acc"])


def test_modality_dropout_never_drops_everything():
    x = torch.ones(500, WINDOW_LEN, NUM_CHANNELS)
    out = random_modality_dropout(x, 0.9, torch.Generator().manual_seed(0))
    assert (out.abs().sum(dim=(1, 2)) > 0).all()
    per_mod = torch.stack([out[:, :, MODALITIES[m]].abs().sum(dim=(1, 2)) for m in MODALITIES], 1)
    assert set(torch.unique(per_mod).tolist()) <= {0.0, float(WINDOW_LEN * 3)}  # whole modalities only


def _synthetic_raw():
    rows = []
    rng = np.random.default_rng(1)
    for subj in (0, 1):
        for act in ("A", "B", "C", "F"):  # F (typing) is not a protocol activity
            for dev in ("phone", "watch"):
                n = 250 if dev == "phone" else 260
                ts = np.arange(n) * 0.05
                if subj == 1 and act == "B" and dev == "watch":
                    ts = np.r_[ts[:120], ts[150:] + 0.0]  # 1.5 s gap -> discontinuity
                if subj == 1 and act == "C" and dev == "watch":
                    continue  # phone only: must produce no windows
                for t in ts:
                    rows.append({"subject": subj, "activity": act, "device": dev, "timestamp": t,
                                 **{c: rng.normal() for c in ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")}})
    df = pd.DataFrame(rows)
    df["device"] = df.device.astype("category")
    df["activity"] = df.activity.astype("category")
    return df


def test_windows_never_cross_boundaries(tmp_path):
    df = _synthetic_raw()
    rep = align_and_window(df, tmp_path / "p", tmp_path / "a")
    assert rep["protocol"]["device"] == "watch"
    X = np.load(tmp_path / "p" / "windows_X.npy")
    meta = pd.read_parquet(tmp_path / "p" / "windows_meta.parquet")
    assert X.shape[1:] == (100, 6)
    assert "F" not in set(meta.activity)  # non-protocol activity dropped
    assert not ((meta.subject_id == 1) & (meta.activity == "C")).any()  # phone-only recording gives no windows
    assert (meta.end_tick - meta.start_tick == 99).all()  # contiguous: never crosses a gap
    # the discontinuous recording: segment 0 has ticks 0..119 -> 1 window; segment 1 ticks 150..259 -> 1 window
    m = meta[(meta.subject_id == 1) & (meta.activity == "B")]
    assert sorted(m.start_tick) == [0, 150] and rep["segment_breaks"] == 1
    # exact channel placement: channels 0-2 = watch acc, 3-5 = watch gyro (never phone data)
    raw = df[(df.subject == 0) & (df.activity == "A") & (df.device == "watch")].sort_values("timestamp")
    np.testing.assert_allclose(X[0, :, 0], raw.acc_x.to_numpy()[:100], rtol=1e-6)
    np.testing.assert_allclose(X[0, :, 3], raw.gyro_x.to_numpy()[:100], rtol=1e-6)


def test_normalization_uses_train_subjects_only():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (20, 100, 6)), rng.normal(100, 50, (20, 100, 6))]).astype(np.float32)
    subj = np.r_[np.zeros(20, int), np.ones(20, int)]
    st = fit_normalization(X, subj, train_subjects=[0])
    assert st["fitted_subjects"] == [0]
    np.testing.assert_allclose(st["mean"], X[:20].reshape(-1, 6).mean(0), atol=1e-4)
    np.testing.assert_allclose(st["std"], X[:20].reshape(-1, 6).std(0), atol=1e-4)
    z = normalize(X[20:], st)  # val/test transformed with the TRAIN statistics
    assert z.mean() > 50


@requires_real
def test_real_split_has_no_leakage_and_full_coverage():
    split = json.loads((ROOT / "configs" / "subject_split.json").read_text())
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert (len(tr), len(va), len(te)) == (35, 8, 8)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(51))
    meta = pd.read_parquet(ROOT / "data" / "processed" / "windows_meta.parquet")
    for part in (tr, va, te):
        assert meta[meta.subject_id.isin(part)].activity.nunique() == NUM_CLASSES


@requires_real
def test_real_windows_and_saved_normalization():
    X = np.load(ROOT / "data" / "processed" / "windows_X.npy", mmap_mode="r")
    meta = pd.read_parquet(ROOT / "data" / "processed" / "windows_meta.parquet")
    assert X.shape[1:] == (100, 6) and len(meta) == X.shape[0]
    assert (meta.end_tick - meta.start_tick == 99).all()
    # windows of one recording never overlap
    for _, g in meta.groupby(["subject_id", "activity"]):
        s = g.start_tick.sort_values().to_numpy()
        assert np.all(np.diff(s) >= 100)
    split = json.loads((ROOT / "configs" / "subject_split.json").read_text())
    norm = json.loads((ROOT / "artifacts" / "normalization.json").read_text())
    assert sorted(norm["fitted_subjects"]) == sorted(split["train"])
    roles = assign_roles(meta, split)
    ref = fit_normalization(X, meta.subject_id.to_numpy(), split["train"], window_mask=roles == "train")
    np.testing.assert_allclose(norm["mean"], ref["mean"], rtol=1e-9)
    leaky = fit_normalization(X, meta.subject_id.to_numpy(), split["train"] + split["val"] + split["test"])
    assert not np.allclose(norm["mean"], leaky["mean"])


@requires_real
def test_local_holdout_is_timewise_and_separated():
    split = json.loads((ROOT / "configs" / "subject_split.json").read_text())
    meta = pd.read_parquet(ROOT / "data" / "processed" / "windows_meta.parquet")
    meta["role"] = assign_roles(meta, split)
    assert set(meta[meta.subject_id.isin(split["val"] + split["test"])].role) <= {"val", "test"}
    for _, g in meta[meta.subject_id.isin(split["train"])].groupby(["subject_id", "activity", "segment"]):
        r = g.sort_values("start_tick").role.tolist()
        if "local_holdout" in r:
            first_hold = r.index("local_holdout")
            assert r[first_hold - 1] == "gap" and set(r[:first_hold - 1]) == {"train"}
            assert set(r[first_hold:]) == {"local_holdout"}
