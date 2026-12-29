"""Exercise the two offline pages from file URLs. Playwright and a browser required."""
from __future__ import annotations

import argparse
import csv
import json
import sys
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
        sys.path.insert(0, str(ROOT / "paper-plot/scripts"))
        from paper_plot import Library
        from recommend import recommend
        library = Library()
        catalog = json.loads(page.locator("#catalog").text_content())
        assert len(catalog["charts"]) == 268
        assert sum(chart["direct"] for chart in catalog["charts"]) == 120
        # Match real goals locally before binding a file or asking the assistant to draw.
        assert page.locator("#ideas .suggestion").count() == 3
        assert "只推荐" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("四路信号，保留总览并放大两处峰值")
        assert page.locator("#ideas button").first.get_attribute("data-id") == "I01"
        assert "I01/2" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("Zoom into 33–49 ms and 101–119 ms across four signals")
        assert "I01/2" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("三个模型六项同向得分，雷达图配读数")
        assert "D12/4" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("compare 8 models across 6 normalized metrics")
        assert "A20/4" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("D12/99")
        assert page.locator("#ideas .suggestion").count() == 0
        page.locator("#intent").fill("A07/4 和 D12/6")
        assert "A07/4、D12/6" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("A07/4 和 D12 第 2 例")
        assert page.locator("#ideas .suggestion").count() == 0
        page.locator("#intent").fill("Compare accuracy before and after calibration. Do not create files.")
        assert "A07/4" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("检测有无缺测，参考载荷及三路测点，放大 33–49 ms 和 101–119 ms")
        assert "I01/2" in page.locator("#prompt").input_value()
        page.locator("#intent").fill("十二个通道分面显示")
        assert page.locator("#ideas button").first.get_attribute("data-id") == "I15"
        page.locator("#intent").fill("未归一的雷达图，时延越小越好")
        assert page.locator("#ideas .suggestion").count() == 0
        page.locator("#intent").fill("展示每组分布并保留每个样本")
        assert page.locator("#ideas button").first.get_attribute("data-id") == "C06"
        page.locator("#examples button").nth(1).click()
        page.locator("#file").fill("data/演示前后对比.csv")
        page.locator("#x").fill("校准前、校准后两行")
        page.locator("#y").fill("八个模型的识别率 (%)")
        page.locator("#y").blur()
        wait_until("Array.from(document.querySelectorAll('#ideas img')).every(i => i.naturalWidth > 0)")
        request = page.locator("#prompt").input_value()
        assert all(word in request for word in ("$plot-atlas", "只推荐", "A07/4", "校准前", "识别率"))
        capture("recommendations")
        # Exercise the copy button without touching the user's clipboard.
        page.evaluate("""Object.defineProperty(navigator, 'clipboard', {
            configurable: true, value: {writeText: async value => { window.copied = value; }}
        });""")
        page.locator("#copy").click()
        assert page.evaluate("window.copied") == request
        assert page.locator("#copyStatus").text_content() == "已复制"
        # The text on a candidate card is a suggestion, not a fixed choice.
        response = recommend(library, request)
        assert response["matched_by"] == "intent"
        assert [item["template"] for item in response["recommendations"]] == ["A07", "A15", "A13"]
        page.locator("#ideas [data-id='A07']").click()
        assert page.locator("#scenario").input_value() == "4"
        page.locator("#purpose [data-task='draw']").click()
        page.locator("#engine [data-lang='python']").click()
        page.locator("#figure").fill("Fig08")
        request = page.locator("#prompt").input_value()
        assert "只推荐" not in request and "可编辑 FIG" not in request
        assert all(word in request for word in ("A07", "Fig08", "Python", "回读原表", "署名"))
        page.locator("#copy").click()
        assert page.evaluate("window.copied") == request
        selected = recommend(library, request)["recommendations"]
        assert [(item["template"], item["case"]) for item in selected] == [("A07", 4)]
        page.locator("#back").click()
        assert page.locator("#file").input_value() == "data/演示前后对比.csv"
        page.locator("#reset").click()
        assert page.locator("#file").input_value() == "" and "只推荐" in page.locator("#prompt").input_value()
        for width in (320, 390, 900, 1440):
            page.set_viewport_size({"width": width, "height": 980})
            assert page.evaluate("document.documentElement.scrollWidth") == width
        page.locator("#purpose [data-task='draw']").click()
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
        page.locator("#file").fill("data/H03.xlsx")
        page.locator("#y").fill("A01、B02、C03")
        picked = recommend(library, page.locator("#prompt").input_value())["recommendations"]
        assert [(item["template"], item["case"]) for item in picked] == [("D12", 6)]
        browser.close()
        assert not errors, errors
        assert not external, external
        print("PASS  offline atlas, recommendations, prompt modes, previews, downloads, CSV, SVG, no HTTP requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", help="Installed Edge or Chrome executable. Defaults to Playwright Chromium.")
    parser.add_argument("--snapshots", type=Path, help="Optional screenshot output folder")
    args = parser.parse_args()
    run(args.executable, args.snapshots)
