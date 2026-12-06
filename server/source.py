"""Live source extraction for the "<->" code buttons.

``extract_source("src/models/plugins/snn/plugin.py", "SNN._run")`` returns the exact current code of
that symbol, so code shown on the site can never drift from the code that trained the models.

Symbols:
  Python      ``func``, ``Class`` or ``Class.method`` (found with the ``ast`` module)
  TS / TSX    ``name`` of a ``// #region name`` ... ``// #endregion`` block, or omitted for the whole file
  other text  omitted (whole file)

Only text files inside the repository with an allowed extension can be read.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_EXT = {".py", ".ts", ".tsx", ".css", ".yaml", ".yml", ".md", ".json"}
BLOCKED_PARTS = {"node_modules", ".git", "dist", "__pycache__"}   # anywhere in the path
BLOCKED_TOP = {"data", "artifacts"}                                 # top-level dataset / results folders
LANG = {".py": "python", ".ts": "typescript", ".tsx": "typescript", ".css": "css", ".yaml": "yaml",
        ".yml": "yaml", ".md": "markdown", ".json": "json"}


class SourceError(ValueError):
    pass


def _resolve(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    try:
        rp = p.relative_to(ROOT)
    except ValueError:
        raise SourceError(f"'{rel}' is outside the repository") from None
    if p.suffix not in ALLOWED_EXT:
        raise SourceError(f"'{rel}': only {sorted(ALLOWED_EXT)} files can be shown")
    if BLOCKED_PARTS & set(rp.parts) or (rp.parts and rp.parts[0] in BLOCKED_TOP):
        raise SourceError(f"'{rel}' is in a folder that cannot be shown")
    if not p.is_file():
        raise SourceError(f"file '{rel}' does not exist")
    return p


def _python_symbol(text: str, symbol: str) -> tuple[int, int]:
    tree = ast.parse(text)
    nodes: list[ast.AST] = list(tree.body)
    node = None
    for part in symbol.split("."):
        node = next((n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == part), None)
        if node is None:
            raise SourceError(f"symbol '{symbol}' not found")
        nodes = list(getattr(node, "body", []))
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return start, node.end_lineno


def _region(text: str, name: str) -> tuple[int, int]:
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(rf"\s*//\s*#region\s+{re.escape(name)}\s*$", l)), None)
    if start is None:
        raise SourceError(f"region '{name}' not found (add '// #region {name}' ... '// #endregion')")
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"\s*//\s*#endregion", lines[i])), len(lines))
    return start + 2, end  # 1-based, excluding the marker lines


def extract_source(rel: str, symbol: str | None = None) -> dict:
    p = _resolve(rel)
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not symbol:
        start, end = 1, len(lines)
    elif p.suffix == ".py":
        start, end = _python_symbol(text, symbol)
    elif p.suffix in (".ts", ".tsx"):
        start, end = _region(text, symbol)
    else:
        raise SourceError(f"symbols are not supported for {p.suffix} files")
    return {"path": p.relative_to(ROOT).as_posix(), "symbol": symbol, "language": LANG[p.suffix],
            "start_line": start, "end_line": end, "code": "\n".join(lines[start - 1:end])}


# ---------------------------------------------------------------- explanations for the split code view
NOTES_FILE = ROOT / "content" / "_code_notes.yaml"


def _load_notes() -> dict:
    import yaml
    try:
        return yaml.safe_load(NOTES_FILE.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}


def _auto_explain(code: str, language: str, start: int) -> dict:
    """Fallback when there is no curated entry: docstring as the summary, comment blocks as walkthrough steps."""
    lines = code.splitlines()
    summary = ""
    if language == "python":
        m = re.search(r'"""(.*?)(?:"""|$)', code, re.S)
        if m:
            summary = " ".join(m.group(1).strip().split("\n\n")[0].split())
    cmt = "#" if language in ("python", "yaml") else "//"
    notes, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith(cmt) and not s.startswith(cmt + " #region") and not s.startswith(cmt + " ----"):
            j, text = i, []
            while j < len(lines) and lines[j].strip().startswith(cmt):
                text.append(lines[j].strip()[len(cmt):].strip())
                j += 1
            notes.append({"start": start + i, "text": " ".join(t for t in text if t)})
            i = j
            continue
        if cmt in lines[i] and not s.startswith(cmt) and len(lines[i].split(cmt, 1)[1].strip()) > 12 and '"' not in lines[i].split(cmt, 1)[1]:
            notes.append({"start": start + i, "text": lines[i].split(cmt, 1)[1].strip(), "end": start + i})
        i += 1
    key = []
    first = next((l.strip() for l in lines if l.strip().startswith(("def ", "class ", "async def ", "export function", "export default function", "function "))), None)
    if first:
        key.append(first.rstrip(":{ ")[:110])
    for shape in dict.fromkeys(re.findall(r"\[B,\s*[^\]]{1,24}\]", code)):
        key.append(f"shape {shape}")
    return {"summary": summary, "key": key[:5], "notes": notes, "curated": False}


def explain(path: str, symbol: str | None, code: str, language: str, start: int, end: int) -> dict:
    entry = _load_notes().get(f"{path}::{symbol}" if symbol else path)
    if not entry:
        out = _auto_explain(code, language, start)
    else:
        lines = code.splitlines()
        notes, last = [], -1
        for n in entry.get("notes") or []:
            want = str(n.get("match") or "\0")
            # Search after the previous step first, so repeated text (e.g. "else:") lands in order.
            order = list(range(last + 1, len(lines))) + list(range(0, last + 1))
            hit = next((k for k in order if want in lines[k] and all(start + k != x["start"] for x in notes)), None)
            if hit is not None:
                notes.append({"start": start + hit, "text": n.get("text", "")})
                last = hit
        out = {"summary": entry.get("summary", ""), "key": list(entry.get("key") or []), "notes": notes, "curated": True}
    # Each step runs until the line before the next one (explicit "end" wins).
    out["notes"].sort(key=lambda n: n["start"])
    for k, n in enumerate(out["notes"]):
        nxt = out["notes"][k + 1]["start"] - 1 if k + 1 < len(out["notes"]) else end
        n.setdefault("end", max(n["start"], nxt))
    return out
