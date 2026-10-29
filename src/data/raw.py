"""Download and read the official SIDDHA multidevice parquet."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.constants import HF_FILE, HF_REPO_ID, HF_REVISION, HF_SHA256, RAW_PARQUET

RAW_SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
EXPECTED_COLUMNS = {"device", "activity", "id", "timestamp", *RAW_SENSOR_COLS}


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download_siddha(dest: Path = RAW_PARQUET, force: bool = False) -> Path:
    """Fetch datasets/data.parquet from the pinned official HF revision and verify its hash."""
    dest = Path(dest)
    if dest.exists() and not force:
        if sha256_of(dest) == HF_SHA256:
            return dest
        print(f"[download] hash mismatch for existing {dest}; re-downloading")
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(HF_REPO_ID, HF_FILE, repo_type="dataset", revision=HF_REVISION)
    shutil.copyfile(cached, dest)
    digest = sha256_of(dest)
    if digest != HF_SHA256:
        raise RuntimeError(f"SHA-256 mismatch: got {digest}, expected {HF_SHA256}")
    return dest


def read_raw(path: Path = RAW_PARQUET, subjects: list[int] | None = None) -> pd.DataFrame:
    """Read the parquet with compact dtypes (~0.35 GB instead of ~0.6 GB for the full file).

    Strings are dictionary-encoded into categoricals, sensor values are float32, and the
    subject id is converted to int16. Optionally restrict to a subset of subjects.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/download_data.py` first")
    schema_cols = set(pq.read_schema(path).names)
    missing = EXPECTED_COLUMNS - schema_cols
    if missing:
        raise ValueError(f"SIDDHA parquet is missing expected columns: {sorted(missing)}")
    filters = [("id", "in", [str(s) for s in subjects])] if subjects is not None else None
    table = pq.read_table(path, columns=sorted(EXPECTED_COLUMNS), filters=filters,
                          read_dictionary=["device", "activity", "id"])
    df = table.to_pandas()
    df["subject"] = df.pop("id").astype(str).astype(np.int16)
    for c in RAW_SENSOR_COLS:
        df[c] = df[c].astype(np.float32)
    df["device"] = df["device"].astype(str).astype("category")
    df["activity"] = df["activity"].astype(str).astype("category")
    return df
