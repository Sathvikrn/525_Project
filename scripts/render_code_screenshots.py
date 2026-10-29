"""Render real source files and real command output as editor/terminal-style PNGs for slides.

    python scripts/render_code_screenshots.py
Reads src/models/plugins/*/plugin.py and runs pytest + check_plugins; writes docs/screenshots/12-14_*.png.
"""
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, TextLexer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PROMPT = "PS " + str(ROOT) + "> "

CSS_EXTRA = """
body{margin:0;background:#1e1e1e;font-family:Consolas,'Cascadia Mono',monospace}
.bar{background:#2d2d2d;color:#cccccc;font:14px 'Segoe UI',sans-serif;padding:8px 16px}
.highlight pre{margin:0;padding:18px 22px;font-size:19px;line-height:1.5;background:#1e1e1e;color:#e6e6e6}
.linenos{color:#6e7681}
"""


def run(cmd: list[str]) -> str:
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def lines(path: str, start_marker: str, n: int) -> tuple[str, int]:
    src = (ROOT / path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(src) if l.startswith(start_marker))
    return "\n".join(src[i:i + n]), i + 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = run(["-m", "pytest", "-q", "-p", "no:warnings"]).splitlines()
    term = "\n".join([PROMPT + "python -m pytest -q", *tests[-2:], "",
                      PROMPT + "python scripts/check_plugins.py", run(["scripts/check_plugins.py"])])
    items = [
        ("12_code_cnn_lstm", "src/models/plugins/cnn_lstm/plugin.py",
         *lines("src/models/plugins/cnn_lstm/plugin.py", "    def __init__", 30), PythonLexer()),
        ("13_code_template", "src/models/plugins/_template/plugin.py",
         *lines("src/models/plugins/_template/plugin.py", "class MyModel", 30), PythonLexer()),
        ("14_terminal_tests", "Windows PowerShell", term, 1, TextLexer()),
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1120, "height": 300}, device_scale_factor=1.5)
        for name, title, code, first_line, lexer in items:
            fmt = HtmlFormatter(style="monokai", linenos="inline" if isinstance(lexer, PythonLexer) else False,
                                linenostart=first_line)
            html = (f"<!doctype html><html><head><meta charset=utf-8><style>{fmt.get_style_defs('.highlight')}"
                    f"{CSS_EXTRA}</style></head><body><div class=bar>{title}</div>{highlight(code, lexer, fmt)}</body></html>")
            page.set_content(html)
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            print("saved", name)
        browser.close()


if __name__ == "__main__":
    main()
