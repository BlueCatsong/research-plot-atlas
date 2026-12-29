"""Exercise the two offline pages from file URLs. Playwright and a browser required."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "Research_Plot_Atlas_v4"


def run(executable: str | None, snapshots: Path | None) -> None:
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(headless=True, executable_path=executable)
        context = browser.new_context(accept_downloads=True, offline=True,
                                      viewport={"width": 1440, "height": 980})
        page = context.new_page()
        page.set_default_timeout(15000)
        errors, external = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: external.append(r.url) if r.url.startswith(("http:", "https:")) else None)

        def wait_until(expression: str) -> None:
            end = time.monotonic() + 15
            while time.monotonic() < end:
                if page.evaluate(expression):
                    return
                page.wait_for_timeout(75)
            raise AssertionError((expression, errors))

        def capture(name: str) -> None:
            if snapshots:
                snapshots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=snapshots / f"{name}.png")

        def download(selector: str) -> Path:
            with page.expect_download() as event:
                page.locator(selector).click()
            target = Path(tmp) / event.value.suggested_filename
            event.value.save_as(target)
            return target

        page.goto((ATLAS / "打开图册.html").as_uri())
        wait_until("document.querySelector('#cards img')?.naturalWidth > 0")
        assert page.locator("#cards article").count() == 18
        totals = page.evaluate("() => [charts.length, charts.reduce((s,c)=>s+c.count,0)]")
        assert totals == [268, 1041]
        capture("home")
        page.locator("#search").fill("A07")
        wait_until("document.querySelectorAll('#cards article').length===1")
        page.locator('[data-key="dumbbell"] .cardImg').click()
        wait_until("document.querySelector('#preview img')?.naturalWidth > 0")
        assert "dumbbell_04.png" in page.locator("#imgSave").get_attribute("href")
        assert page.locator("#releaseDownload").get_attribute("href").endswith("/releases/tag/v4.0.0")
        page.locator("#sourceOpen").click()
        page.locator("#codeDialog[open]").wait_for(state="visible")
        assert "function f = atlas_dumbbell(" in page.locator("#sourceBox").inner_text()
        page.locator("#codeClose").click()
        matlab = download("#scriptSave")
        assert "scenario=4; end" in matlab.read_text(encoding="utf8")
        data = download("#csvSave")
        assert data.read_text(encoding="utf-8-sig") == (ATLAS / "data/dumbbell/04.csv").read_text(encoding="utf-8-sig")
        page.locator("#detailClose").click()
        page.locator('#lang [data-lang="python"]').click()
        page.locator("#search").fill("D12")
        page.locator('[data-key="radar"] .cardImg').click()
        wait_until("document.querySelector('#preview img')?.naturalWidth > 0")
        assert "python/radar_06.png" in page.locator("#imgSave").get_attribute("href")
        script = download("#scriptSave")
        raw = script.read_text(encoding="utf8")
        assert "DEFAULT_CASE = 6" in raw
        compile(raw, script.name, "exec")
        capture("detail")
        page.locator("#detailClose").click()
        page.locator("#colorsBtn").click()
        page.locator("#colorCards").wait_for(state="visible")
        page.locator("#colorsClose").click()
        page.locator("#studioBtn").click()
        page.locator("#canvasView svg").first.wait_for(state="visible")
        local = ATLAS / "data/zoom_dual/02.csv"
        page.locator("#csvImport").set_input_files(local)
        wait_until("typeof customData !== 'undefined' && customData?.filename === '02.csv'")
        with local.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        assert page.evaluate("customData.data.length") == len(rows) - 1
        page.locator("#autoPeaks").click()
        assert "<svg" in page.evaluate("exportedSVG()")
        capture("studio")

        page.goto((ROOT / "论文绘图助手.html").as_uri())
        catalog = json.loads(page.locator("#catalog").text_content())
        assert len(catalog["charts"]) == 268
        assert sum(chart["direct"] for chart in catalog["charts"]) == 120
        page.locator("#browse").click()
        page.locator("#search").fill("D12")
        page.locator('#browserGrid [data-id="D12"]').click()
        page.locator("#scenario").select_option("6")
        page.locator("#file").fill("data/scores.csv")
        page.locator("#details").fill("比较 3 个模型的 6 个同向评分")
        wait_until("document.querySelector('#preview').naturalWidth > 0")
        request = page.locator("#prompt").input_value()
        assert all(term in request for term in ("D12", "data/scores.csv", "同向评分"))
        capture("assistant")
        browser.close()
        assert not errors, errors
        assert not external, external
        print("PASS  two offline pages, previews, downloads, CSV import, SVG, prompt and no HTTP requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", help="Installed Edge or Chrome executable. Defaults to Playwright Chromium.")
    parser.add_argument("--snapshots", type=Path, help="Optional screenshot output folder")
    args = parser.parse_args()
    run(args.executable, args.snapshots)
