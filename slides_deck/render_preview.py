"""Local approximation of the deck: renders each slide file at 1920x1080 with the local
screenshot files substituted for the uploaded assets, then builds contact sheets."""
import json
import re
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SHOTS = HERE.parent / "docs" / "screenshots"
OUT = HERE / "_preview"
BLOBS = {
    "eae95f3ceaf01456a4e0f8dab6de4bd9": "slides/c_overview_top.png",
    "069e1662762918c58032de99d2e7f67a": "slides/c_sens_orig.png",
    "047ce1aac696e2bb626cc86f63461830": "slides/c_sens_mask.png",
    "95d08a3945e13b8e34ed064dc55155af": "slides/c_inf_all.png",
    "0cfb53122093db52f58c0e06869e0bfc": "slides/c_inf_off.png",
    "abe30380b2cd92838f0990288fb7a506": "slides/c_rob.png",
    "c65c9e84055c0e7a181f186badfb3736": "slides/c_cmp.png",
    "c5929176db3647ce5738a3ee3c5356ae": "slides/c_rep.png",
    "7899919bcecda28480f1ca404a0e3beb": "slides/c_plug.png",
    "75bf71ffa62d94a8b538cac62873f465": "slides/c_miss.png",
    "07f6bd23eb87ef76d0500a88cb45cb79": "12_code_cnn_lstm.png",
    "690c47553678f3e3b8faecfe3be256a3": "13_code_template.png",
    "09328056c69d07f0f1d00456b260dcbc": "14_terminal_tests.png",
}
BASE_CSS = """
*{box-sizing:border-box} body{margin:0;width:1920px;height:1080px;overflow:hidden}
section{width:1920px;height:1080px;position:relative;overflow:hidden}
h1,h2,h3,p,ul,ol{margin:0} ul,ol{padding-left:1.2em}
table{border-collapse:collapse;width:100%} th,td{border-bottom:1px solid #d8d8d4;padding:0.35em 0.6em;text-align:left;vertical-align:top}
th{font-weight:600} aside{display:none}
"""


def main() -> None:
    deck = json.loads((HERE / "project" / "deck.json").read_text(encoding="utf-8"))
    faces = {f["href"] for f in deck["faces"].values() if "href" in f}
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1:]
    paths = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        page = b.new_page(viewport={"width": 1920, "height": 1080})
        for i, sid in enumerate(deck["order"], 1):
            if only and sid not in only:
                continue
            html = (HERE / "project" / "slides" / f"{sid}.html").read_text(encoding="utf-8")
            html = re.sub(r'/_blob/([0-9a-f]{32})', lambda m: (SHOTS / BLOBS[m.group(1)]).as_uri(), html)
            html = re.sub(r'data-crop="[\d.]+ ([\d.]+%) ([\d.]+%)"(.*?)style="', r'\3style="object-position:\1 \2;', html)
            links = "".join(f'<link rel="stylesheet" href="{h}">' for h in faces)
            doc = OUT / f"_{sid}.html"
            doc.write_text(f"<!doctype html><html><head><meta charset=utf-8>{links}<style>{BASE_CSS}</style></head>"
                           f"<body>{html}</body></html>", encoding="utf-8")
            page.goto(doc.as_uri(), wait_until="networkidle")
            page.wait_for_timeout(300)
            path = OUT / f"{i:02d}_{sid}.png"
            page.screenshot(path=str(path))
            paths.append(path)
        b.close()
    for k in range(0, len(paths), 4):
        sheet = Image.new("RGB", (1920, 1080), "white")
        for j, pth in enumerate(paths[k:k + 4]):
            im = Image.open(pth).resize((960, 540))
            sheet.paste(im, ((j % 2) * 960, (j // 2) * 540))
        sheet.save(OUT / f"sheet_{k // 4 + 1}.png")
    print(f"rendered {len(paths)} slides")


if __name__ == "__main__":
    main()
