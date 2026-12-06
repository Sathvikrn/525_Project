"""FastAPI backend for the learning-journey website.

    python run_site.py            # serves the built site (web/dist) + API on http://localhost:8000

Content endpoints read site.yaml, content/ and plug-in lesson.yaml files on every request, so edits
appear on refresh without restarting. Data endpoints live in server/data_api.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from server import data_api  # noqa: E402
from server.content import journey, load_content, load_site  # noqa: E402
from server.source import SourceError, explain, extract_source  # noqa: E402

DIST = ROOT / "web" / "dist"

app = FastAPI(title="HAR Learning Journey", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=2048)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(data_api.router)


@app.on_event("startup")
def _warm() -> None:
    # Load data, content and one model per architecture in the background, so the first click is fast.
    import threading

    def run() -> None:
        load_content()
        data_api.warm_up()
    threading.Thread(target=run, daemon=True).start()


@app.get("/api/site")
def site() -> dict:
    return load_site()


@app.get("/api/journey")
def get_journey() -> dict:
    return journey()


@app.get("/api/pages/{page_id}")
def page(page_id: str) -> dict:
    rep = load_content()
    for p in rep.pages:
        if p.id == page_id:
            return p.full()
    raise HTTPException(404, f"page '{page_id}' not found")


@app.get("/api/source")
def source(path: str, symbol: str | None = None) -> dict:
    try:
        out = extract_source(path, symbol)
    except SourceError as e:
        raise HTTPException(404, str(e)) from None
    repo = (load_site().get("repo_url") or "").rstrip("/")
    out["url"] = f"{repo}/{out['path']}#L{out['start_line']}-L{out['end_line']}" if repo else None
    out["explain"] = explain(out["path"], symbol, out["code"], out["language"], out["start_line"], out["end_line"])
    return out


# ---------------------------------------------------------------- built frontend (single-page app)
if (DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404)
    f = (DIST / full_path).resolve()
    if full_path and f.is_file() and DIST.resolve() in f.parents:
        return FileResponse(f)
    index = DIST / "index.html"
    if not index.exists():
        raise HTTPException(503, "Frontend not built. Run: cd web && npm install && npm run build")
    return FileResponse(index)
