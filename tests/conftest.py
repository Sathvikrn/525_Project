import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def extra_plugins(monkeypatch):
    """Register tests/fixtures/plugins (dummy teammate model) without touching src/."""
    from src.models import registry
    monkeypatch.setenv("HAR_EXTRA_PLUGIN_DIRS", str(FIXTURES / "plugins"))
    registry.discover(force=True)
    yield registry
    monkeypatch.delenv("HAR_EXTRA_PLUGIN_DIRS")
    registry.discover(force=True)


def real_data_available() -> bool:
    return (ROOT / "data" / "processed" / "windows_X.npy").exists() and (ROOT / "configs" / "subject_split.json").exists()


requires_real = pytest.mark.skipif(not real_data_available(), reason="run scripts/preprocess.py first")
