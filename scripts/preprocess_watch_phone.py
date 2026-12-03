"""Build the optional 12-channel watch+phone windows from the already downloaded raw parquet.

Usage:  python scripts/preprocess_watch_phone.py
Writes data/processed_watch_phone/ and artifacts/normalization_watch_phone.json (watch-only files are untouched).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.raw import read_raw
from src.data.watch_phone import build_windows

if __name__ == "__main__":
    summary = build_windows(read_raw())
    for k, v in summary.items():
        print(f"{k}: {v}")
