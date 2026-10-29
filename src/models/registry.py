"""Automatic plug-in discovery.

Any folder ``src/models/plugins/<name>/plugin.py`` that defines a subclass of
``HARModelPlugin`` with a non-empty ``MODEL_ID`` is registered at import time. Folders whose
name starts with ``_`` (e.g. ``_template``) are ignored. A plug-in that fails to import or
fails the [B,100,12] -> [B,18] self-check is reported as broken; it never crashes the app.

Extra plug-in directories can be added with the environment variable
``HAR_EXTRA_PLUGIN_DIRS`` (os.pathsep-separated), which the tests use to prove drop-in support.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.constants import EXPECTED_MODEL_SLOTS, NUM_CHANNELS, NUM_CLASSES, PLUGINS_DIR, WINDOW_LEN
from src.models.base import HARModelPlugin, count_parameters


@dataclass
class PluginInfo:
    model_id: str
    display_name: str
    folder: str
    cls: type[HARModelPlugin] | None = None
    status: str = "ok"            # ok | import_error | contract_error | not_installed
    error: str = ""
    n_parameters: int | None = None
    extras: dict[str, bool] = field(default_factory=dict)


_REGISTRY: dict[str, PluginInfo] | None = None
_BROKEN: list[PluginInfo] = []


def _plugin_dirs() -> list[Path]:
    dirs = [PLUGINS_DIR]
    extra = os.environ.get("HAR_EXTRA_PLUGIN_DIRS", "")
    dirs += [Path(p) for p in extra.split(os.pathsep) if p.strip()]
    return dirs


def _load_module(path: Path):
    mod_name = f"har_plugins.{path.parent.parent.name}.{path.parent.name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def self_check(cls: type[HARModelPlugin]) -> tuple[bool, str, int | None]:
    try:
        model = cls()
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(2, WINDOW_LEN, NUM_CHANNELS))
        if tuple(out.shape) != (2, NUM_CLASSES):
            return False, f"forward returned {tuple(out.shape)}, expected (2, {NUM_CLASSES})", None
        if not torch.isfinite(out).all():
            return False, "forward returned non-finite values", None
        return True, "", count_parameters(model)
    except Exception as e:  # noqa: BLE001 - report any plug-in failure
        return False, f"{type(e).__name__}: {e}", None


def discover(force: bool = False) -> dict[str, PluginInfo]:
    global _REGISTRY, _BROKEN
    if _REGISTRY is not None and not force:
        return _REGISTRY
    registry: dict[str, PluginInfo] = {}
    broken: list[PluginInfo] = []
    for root in _plugin_dirs():
        if not root.exists():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            plugin_file = folder / "plugin.py"
            if not plugin_file.exists():
                continue
            try:
                module = _load_module(plugin_file)
            except Exception:  # noqa: BLE001
                broken.append(PluginInfo(folder.name, folder.name, str(folder), status="import_error",
                                         error=traceback.format_exc(limit=3)))
                continue
            classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
                       if issubclass(c, HARModelPlugin) and c is not HARModelPlugin
                       and c.__module__ == module.__name__ and c.MODEL_ID]
            if not classes:
                broken.append(PluginInfo(folder.name, folder.name, str(folder), status="import_error",
                                         error="plugin.py defines no HARModelPlugin subclass with MODEL_ID"))
                continue
            for cls in classes:
                ok, err, n = self_check(cls)
                info = PluginInfo(cls.MODEL_ID, cls.DISPLAY_NAME or cls.MODEL_ID, str(folder), cls=cls,
                                  status="ok" if ok else "contract_error", error=err, n_parameters=n,
                                  extras={"embedding": cls.extract_embedding is not HARModelPlugin.extract_embedding,
                                          "visualization": cls.visualization_payload is not HARModelPlugin.visualization_payload,
                                          "custom_loss": cls.compute_loss is not HARModelPlugin.compute_loss})
                if cls.MODEL_ID in registry:
                    info.status, info.error = "contract_error", f"duplicate MODEL_ID also defined in {registry[cls.MODEL_ID].folder}"
                    broken.append(info)
                elif ok:
                    registry[cls.MODEL_ID] = info
                else:
                    broken.append(info)
    _REGISTRY, _BROKEN = registry, broken
    return registry


def available_models() -> list[str]:
    return sorted(discover())


def get_plugin(model_id: str) -> type[HARModelPlugin]:
    reg = discover()
    if model_id not in reg:
        raise KeyError(f"model '{model_id}' is not installed; available: {sorted(reg)}")
    return reg[model_id].cls


def build_model(model_id: str, hparams: dict[str, Any] | None = None) -> HARModelPlugin:
    return get_plugin(model_id)(**(hparams or {}))


def plugin_status() -> list[PluginInfo]:
    """All expected slots plus any extra discovered/broken plug-ins, for the status page."""
    reg = discover()
    rows: list[PluginInfo] = []
    seen = set()
    for mid, name in EXPECTED_MODEL_SLOTS.items():
        if mid in reg:
            rows.append(reg[mid])
        else:
            b = next((x for x in _BROKEN if x.model_id == mid), None)
            rows.append(b or PluginInfo(mid, name, str(PLUGINS_DIR / mid), status="not_installed"))
        seen.add(mid)
    rows += [i for m, i in sorted(reg.items()) if m not in seen]
    rows += [b for b in _BROKEN if b.model_id not in seen and b.model_id not in reg]
    return rows
