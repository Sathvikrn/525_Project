"""Discover model plug-ins and run the [B,100,6] -> [B,7] contract self-check.

    python scripts/check_plugins.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.registry import plugin_status

if __name__ == "__main__":
    bad = 0
    for p in plugin_status():
        extras = ", ".join(k for k, v in p.extras.items() if v) or "-"
        params = f"{p.n_parameters:,}" if p.n_parameters else "-"
        print(f"{p.model_id:10s} {p.status:15s} params={params:>10s} extras={extras}")
        if p.error:
            print("    " + p.error.strip().splitlines()[-1])
            bad += p.status != "not_installed"
    sys.exit(1 if bad else 0)
