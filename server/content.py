"""Lesson content: discovery, validation and the ordered learning journey.

Pages come from two places and use the SAME format (see CONTENT_GUIDE.md):

  content/<section>/<anything>.yaml          one page per file (general topics, comparison, what-ifs, ...)
  src/models/plugins/<model_id>/lesson.yaml  ``pages:`` list - the learning content that ships with a model

A page is a dict with ``id``, ``section``, ``group``, ``order``, ``title`` and either the ``topic`` layout
(the Beginner outline: pros/cons, description, visual, details, visual description) or a ``blocks`` list.
Visuals are referenced by name from the frontend registry (web/src/visuals/registry.ts) and code
references point at real files/symbols in the repository, so both are checked here.

Invalid pages never crash the site: they are left out of the journey and reported by
``scripts/check_content.py``, the tests and ``/api/journey``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from server.source import SourceError, extract_source

ROOT = Path(__file__).resolve().parents[1]
SITE_FILE = ROOT / "site.yaml"
CONTENT_DIR = ROOT / "content"
PLUGINS_DIR = ROOT / "src" / "models" / "plugins"
VISUAL_REGISTRY = ROOT / "web" / "src" / "visuals" / "registry.ts"

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
BLOCK_TYPES = {"text", "visual", "formula", "callout", "pros_cons"}
VARIABLE_KINDS = {"input", "learned", "hyperparameter", "computed", "constant", "output"}
CALLOUT_TONES = {"info", "tip", "warning", "simulated"}


@dataclass
class Page:
    id: str
    section: str
    group: str
    order: float
    title: str
    source: str                       # file the page was loaded from (repo-relative)
    model: str | None = None          # set for pages that ship inside a model plug-in
    data: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict:
        return {"id": self.id, "section": self.section, "group": self.group, "title": self.title,
                "order": self.order, "model": self.model}

    def full(self) -> dict:
        return {**self.data, **self.summary(), "source": self.source}


@dataclass
class ContentReport:
    pages: list[Page]
    errors: list[dict]                # {"source", "page", "error"} - page left out of the journey
    warnings: list[dict] = field(default_factory=list)   # page still shown, but something is off


def load_site() -> dict:
    with open(SITE_FILE, encoding="utf-8") as f:
        site = yaml.safe_load(f) or {}
    site.setdefault("sections", [{"id": "beginner", "label": "Beginner"},
                                 {"id": "intermediate", "label": "Intermediate"},
                                 {"id": "advanced", "label": "Advanced"}])
    return site


def visual_names() -> set[str]:
    """Names registered in the frontend visual registry (one ``"name": {`` entry per line)."""
    if not VISUAL_REGISTRY.exists():
        return set()
    text = VISUAL_REGISTRY.read_text(encoding="utf-8")
    return set(re.findall(r'^\s*"([a-z0-9-]+)":\s*\{', text, flags=re.M))


SHARED_VISUAL_FILES = ("kit.tsx", "WindowPicker.tsx")   # helpers that also render data-tour targets


def visual_targets() -> dict[str, set[str]]:
    """visual name -> the data-tour="..." targets its component (and the shared helpers) render."""
    if not VISUAL_REGISTRY.exists():
        return {}
    vdir = VISUAL_REGISTRY.parent

    def targets(path: Path) -> set[str]:
        if not path.exists():
            return set()
        text = path.read_text(encoding="utf-8")
        found = set(re.findall(r'data-tour="([\w-]+)"', text))
        for expr in re.findall(r"data-tour=\{([^}]*)\}", text):      # data-tour={cond ? "a" : "b"}
            found |= set(re.findall(r'"([\w-]+)"', expr))
        return found

    shared = set().union(*(targets(vdir / f) for f in SHARED_VISUAL_FILES))
    out = {}
    for name, src in re.findall(r'^\s*"([a-z0-9-]+)":\s*\{[^\n]*source:\s*"([^"]+)"', VISUAL_REGISTRY.read_text(encoding="utf-8"), flags=re.M):
        out[name] = targets(ROOT / src) | shared
    return out


def tour_warnings(d: dict, targets: dict[str, set[str]]) -> list[str]:
    """Tour steps pointing at a target the visual doesn't render (the step still shows, just without a spotlight)."""
    specs = []
    if isinstance(d.get("visual"), dict):
        specs.append(("visual", d["visual"]))
    for i, b in enumerate(d.get("blocks") or []):
        if isinstance(b, dict) and b.get("type") == "visual":
            specs.append((f"blocks[{i}]", b))
        if isinstance(b, dict) and b.get("type") == "formula" and isinstance(b.get("visual"), dict):
            specs.append((f"blocks[{i}].visual", b["visual"]))
    out = []
    for where, v in specs:
        known = targets.get(v.get("name"), set())
        for j, s in enumerate(v.get("tour") or []):
            t = s.get("target") if isinstance(s, dict) else None
            if t and known and t not in known:
                out.append(f"{where}.tour[{j}]: visual '{v['name']}' has no data-tour=\"{t}\" (has: {', '.join(sorted(known))})")
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:  # e.g. a plug-in folder added via HAR_EXTRA_PLUGIN_DIRS
        return p.resolve().as_posix()


# ---------------------------------------------------------------- validation
TOUR_KEYS = {"target", "title", "text"}
VARIABLE_KEYS = {"symbol", "id", "meaning", "kind", "range", "notes"}
CODE_KEYS = {"label", "path", "symbol"}


def _check_keys(d: dict, allowed: set[str], where: str, errs: list[str]) -> None:
    """Unknown keys almost always mean an unquoted comma or colon inside a YAML { ... } mapping, which
    silently cuts a sentence in half, so they are reported instead of ignored."""
    extra = [k for k in d if k not in allowed]
    if extra:
        errs.append(f"{where}: unexpected key(s) {extra} - put text containing ',' or ': ' in quotes")


def _check_code_refs(refs: Any, where: str, errs: list[str]) -> None:
    if refs is None:
        return
    if not isinstance(refs, list):
        errs.append(f"{where}.code must be a list of {{label, path, symbol?}}")
        return
    for i, r in enumerate(refs):
        if not isinstance(r, dict) or "path" not in r:
            errs.append(f"{where}.code[{i}] needs at least 'path'")
            continue
        _check_keys(r, CODE_KEYS, f"{where}.code[{i}]", errs)
        try:
            extract_source(r["path"], r.get("symbol"))
        except SourceError as e:
            errs.append(f"{where}.code[{i}]: {e}")


def _check_visual(v: Any, where: str, visuals: set[str], errs: list[str]) -> None:
    if not isinstance(v, dict) or "name" not in v:
        errs.append(f"{where} must be a mapping with a 'name'")
        return
    if visuals and v["name"] not in visuals:
        errs.append(f"{where}: unknown visual '{v['name']}' (registered: {', '.join(sorted(visuals))})")
    tour = v.get("tour", [])
    if not isinstance(tour, list) or any(not isinstance(s, dict) or "text" not in s for s in tour):
        errs.append(f"{where}.tour must be a list of {{target?, title?, text}}")
    else:
        for j, s in enumerate(tour):
            _check_keys(s, TOUR_KEYS, f"{where}.tour[{j}]", errs)
    _check_code_refs(v.get("code"), where, errs)


def _check_formula(b: dict, where: str, visuals: set[str], errs: list[str]) -> None:
    if not b.get("tex"):
        errs.append(f"{where}: formula needs 'tex'")
    for j, var in enumerate(b.get("variables", []) or []):
        if not isinstance(var, dict) or not {"symbol", "meaning"} <= set(var):
            errs.append(f"{where}.variables[{j}] needs 'symbol' and 'meaning'")
        else:
            _check_keys(var, VARIABLE_KEYS, f"{where}.variables[{j}]", errs)
            if var.get("kind") and var["kind"] not in VARIABLE_KINDS:
                errs.append(f"{where}.variables[{j}].kind must be one of {sorted(VARIABLE_KINDS)}")
    _check_code_refs(b.get("code"), where, errs)
    if b.get("visual"):
        _check_visual(b["visual"], f"{where}.visual", visuals, errs)


TEXT_FIELDS = {"md", "description", "details", "visual_description", "text", "meaning", "caption", "title",
               "subtitle", "range", "notes", "label", "tex", "symbol", "group"}


def _check_text_types(x: Any, where: str, errs: list[str]) -> None:
    """Text must be text. An unquoted ': ' in a YAML list item or value turns the sentence into a mapping."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("pros", "cons") and isinstance(v, list):
                for i, it in enumerate(v):
                    if not isinstance(it, str):
                        errs.append(f"{where}{k}[{i}] is not plain text - put the item in quotes (it contains ': ')")
            elif k in TEXT_FIELDS and v is not None and not isinstance(v, (str, int, float)):
                errs.append(f"{where}{k} is not plain text - put it in quotes (it probably contains ': ')")
            elif k != "props":
                _check_text_types(v, f"{where}{k}.", errs)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _check_text_types(v, f"{where[:-1]}[{i}].", errs)


def validate_page(d: dict, sections: set[str], visuals: set[str]) -> list[str]:
    errs: list[str] = []
    _check_text_types(d, "", errs)
    for k in ("id", "section", "group", "order", "title"):
        if k not in d:
            errs.append(f"missing required field '{k}'")
    if errs:
        return errs
    if not ID_RE.match(str(d["id"])):
        errs.append(f"id '{d['id']}' must be lowercase letters, digits, '-' or '_'")
    if d["section"] not in sections:
        errs.append(f"section '{d['section']}' must be one of {sorted(sections)}")
    if not isinstance(d["order"], (int, float)):
        errs.append("order must be a number")
    layout = d.get("layout", "blocks")
    if layout == "topic":
        for k in ("description", "visual"):
            if k not in d:
                errs.append(f"topic layout requires '{k}'")
        for k in ("pros", "cons"):
            if not isinstance(d.get(k, []), list):
                errs.append(f"'{k}' must be a list")
        if "visual" in d:
            _check_visual(d["visual"], "visual", visuals, errs)
    elif layout == "blocks":
        blocks = d.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            errs.append("blocks layout requires a non-empty 'blocks' list")
            return errs
        for i, b in enumerate(blocks):
            where = f"blocks[{i}]"
            if not isinstance(b, dict) or b.get("type") not in BLOCK_TYPES:
                errs.append(f"{where}.type must be one of {sorted(BLOCK_TYPES)}")
                continue
            t = b["type"]
            if t in ("text", "callout") and not b.get("md"):
                errs.append(f"{where}: {t} needs 'md'")
            if t == "callout" and b.get("tone", "info") not in CALLOUT_TONES:
                errs.append(f"{where}.tone must be one of {sorted(CALLOUT_TONES)}")
            if t == "visual":
                _check_visual(b, where, visuals, errs)
            if t == "formula":
                _check_formula(b, where, visuals, errs)
            if t == "pros_cons" and not (isinstance(b.get("pros", []), list) and isinstance(b.get("cons", []), list)):
                errs.append(f"{where}: pros/cons must be lists")
    else:
        errs.append("layout must be 'topic' or 'blocks'")
    return errs


# ---------------------------------------------------------------- discovery
def _read_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _plugin_dirs() -> list[Path]:
    from src.models.registry import _plugin_dirs as registry_dirs  # same search path as the model plug-ins
    return registry_dirs()


def _raw_pages() -> tuple[list[tuple[dict, str, str | None]], list[dict]]:
    found, errors = [], []
    if CONTENT_DIR.exists():
        for path in sorted(CONTENT_DIR.rglob("*.yaml")):
            if path.name.startswith("_"):
                continue
            try:
                d = _read_yaml(path)
            except yaml.YAMLError as e:
                errors.append({"source": _rel(path), "page": None, "error": f"YAML error: {e}"})
                continue
            if not isinstance(d, dict):
                errors.append({"source": _rel(path), "page": None, "error": "file must contain one page mapping"})
                continue
            found.append((d, _rel(path), None))
    for root in _plugin_dirs():
        if not root.exists():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lf = folder / "lesson.yaml"
            if not lf.exists():
                continue
            try:
                d = _read_yaml(lf)
            except yaml.YAMLError as e:
                errors.append({"source": _rel(lf), "page": None, "error": f"YAML error: {e}"})
                continue
            pages = (d or {}).get("pages")
            if not isinstance(pages, list):
                errors.append({"source": _rel(lf), "page": None, "error": "lesson.yaml needs a top-level 'pages:' list"})
                continue
            for p in pages:
                if isinstance(p, dict):
                    p = dict(p)
                    p.setdefault("id", f"{folder.name}-{p.get('section', 'page')}")
                found.append((p, _rel(lf), folder.name))
    return found, errors


_CACHE: dict = {"key": None, "rep": None}


def _fingerprint() -> tuple:
    """Modification times of everything a page depends on. Cheap to compute (a few ms), so editing any YAML,
    plug-in or visual and refreshing the browser still shows the change immediately."""
    roots = [(CONTENT_DIR, "*.yaml"), (ROOT / "src", "*.py"), (ROOT / "src", "*.yaml"), (ROOT / "web" / "src" / "visuals", "*.ts*")]
    roots += [(d, "*.yaml") for d in _plugin_dirs()] + [(d, "*.py") for d in _plugin_dirs()]  # incl. extra plug-in dirs
    files = [ROOT / "site.yaml"] + [f for r, pat in roots if r.exists() for f in r.rglob(pat)]
    return tuple(sorted({(str(f), f.stat().st_mtime_ns) for f in files if f.exists()}))


def load_content() -> ContentReport:
    key = _fingerprint()
    if _CACHE["key"] != key:
        _CACHE["rep"] = _load_content()
        _CACHE["key"] = key
    return _CACHE["rep"]


def _load_content() -> ContentReport:
    site = load_site()
    sections = [s["id"] for s in site["sections"]]
    visuals = visual_names()
    targets = visual_targets()
    raw, errors = _raw_pages()
    warnings: list[dict] = []
    pages: list[Page] = []
    seen: dict[str, str] = {}
    for d, src, model in raw:
        if not isinstance(d, dict):
            errors.append({"source": src, "page": None, "error": "each page must be a mapping"})
            continue
        errs = validate_page(d, set(sections), visuals)
        pid = d.get("id")
        if pid in seen:
            errs.append(f"duplicate page id '{pid}' (also in {seen[pid]})")
        if errs:
            errors += [{"source": src, "page": pid, "error": e} for e in errs]
            continue
        seen[pid] = src
        warnings += [{"source": src, "page": pid, "error": w} for w in tour_warnings(d, targets)]
        pages.append(Page(id=pid, section=d["section"], group=d["group"], order=float(d["order"]),
                          title=d["title"], source=src, model=model, data=d))
    rank = {s: i for i, s in enumerate(sections)}
    pages.sort(key=lambda p: (rank[p.section], p.order, p.id))
    return ContentReport(pages=pages, errors=errors, warnings=warnings)


def journey() -> dict:
    site = load_site()
    rep = load_content()
    out = []
    for s in site["sections"]:
        out.append({"id": s["id"], "label": s["label"],
                    "pages": [p.summary() for p in rep.pages if p.section == s["id"]]})
    return {"sections": out, "errors": rep.errors}
