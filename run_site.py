"""Start the learning-journey website.

    python run_site.py                 # http://localhost:8000  (uses the committed build in web/dist)
    python run_site.py --port 8080
    python run_site.py --reload        # restart the API automatically when Python files change

Frontend development (only needed when editing web/src): run this script, then in another terminal
`cd web && npm run dev` and open http://localhost:5173 (it proxies /api to port 8000).
The legacy Streamlit dashboard still works: `streamlit run app.py`.
"""
import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    import uvicorn
    if not (ROOT / "web" / "dist" / "index.html").exists():
        print("NOTE: web/dist is missing - build the frontend with: cd web && npm install && npm run build")
    if not args.no_browser:
        webbrowser.open(f"http://{args.host}:{args.port}")
    uvicorn.run("server.main:app", host=args.host, port=args.port, reload=args.reload,
                reload_dirs=[str(ROOT / "server"), str(ROOT / "src")] if args.reload else None)


if __name__ == "__main__":
    main()
