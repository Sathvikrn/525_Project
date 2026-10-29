"""Capture screenshots of the running dashboard (for slides / the report).

    streamlit run app.py --server.port 8765        # in another terminal
    python scripts/take_screenshots.py --url http://localhost:8765

Uses Playwright with the locally installed Microsoft Edge (no browser download).
Writes PNGs to docs/screenshots/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
HIDE_CHROME = "[data-testid='stHeader'], [data-testid='stToolbar'], [data-testid='stDecoration'] {display:none !important}"


def settle(page: Page, extra_ms: int = 2500) -> None:
    page.wait_for_selector("[data-testid='stAppViewContainer']", timeout=60000)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"] [data-testid=\"stStatusWidgetRunningIcon\"]')",
                           timeout=60000)
    page.wait_for_timeout(extra_ms)


def open_page(page: Page, url: str, height: int) -> None:
    page.set_viewport_size({"width": 1600, "height": height})
    page.goto(url)
    page.add_style_tag(content=HIDE_CHROME)
    settle(page, 4000)


def shot(page: Page, name: str) -> None:
    page.add_style_tag(content=HIDE_CHROME)
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / f"{name}.png"))
    print("saved", name)


def toggle(page: Page, label: str) -> None:
    page.locator("[data-testid='stCheckbox'], [data-testid='stToggle'], label").filter(has_text=label).first.click()
    settle(page)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    u = args.url.rstrip("/")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(device_scale_factor=1.25)

        open_page(page, f"{u}/", 1300)
        shot(page, "01_overview")

        open_page(page, f"{u}/sensors", 1500)
        shot(page, "02_sensors_original")
        page.get_by_text("Model input after sensor masking").click()
        settle(page)
        toggle(page, "Watch Gyroscope")
        shot(page, "03_sensors_masked")

        open_page(page, f"{u}/inference", 1350)
        win = page.locator("[data-testid='stNumberInput'] input").first
        win.fill("2")
        win.press("Enter")
        settle(page)
        shot(page, "04_inference_all_sensors")
        toggle(page, "Watch Gyroscope")
        shot(page, "05_inference_gyro_off")

        open_page(page, f"{u}/robustness", 1550)
        shot(page, "07_robustness")

        open_page(page, f"{u}/comparison", 1500)
        shot(page, "08_comparison")

        open_page(page, f"{u}/representations", 1250)
        shot(page, "09_representations")

        open_page(page, f"{u}/plugins", 1000)
        shot(page, "10_plugins")

        # an untrained configuration: the page refuses to substitute another run
        open_page(page, f"{u}/federated", 800)
        page.locator("[data-testid='stSelectbox']").nth(2).click()
        page.get_by_role("option", name="10", exact=True).click()
        settle(page)
        shot(page, "11_missing_configuration")
        browser.close()


if __name__ == "__main__":
    main()
