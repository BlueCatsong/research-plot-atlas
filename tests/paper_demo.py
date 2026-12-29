"""Exercise the end-to-end paper-plot CLI in a separate project, using only demo data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PP = ROOT / "paper-plot" / "scripts" / "paper_plot.py"


def cli(project: Path, *args: str, expect_error: bool = False) -> str:
    cmd = [sys.executable, "-X", "utf8", str(PP), *args]
    run = subprocess.run(cmd, cwd=project, capture_output=True, encoding="utf-8", timeout=360)
    if bool(run.returncode) != expect_error:
        raise RuntimeError(f"{args} returned {run.returncode}\n{run.stdout}\n{run.stderr}")
    return run.stderr if expect_error else run.stdout


def run(project: Path, number: int, engine: str) -> None:
    request = f"图{number}.json"
    cfg = json.loads((ROOT / "论文绘图示例" / request).read_text(encoding="utf-8"))
    assert cfg["demo"] is True
    cfg["engine"] = engine
    (project / request).write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    data = project / cfg["source"]
    before = hashlib.sha256(data.read_bytes()).hexdigest()
    planned = json.loads(cli(project, "plan", request))
    assert planned["input"]["source_sha256"] == before
    assert "[DEMO]" in planned["settings"]["title"]
    folder = project / "figures" / cfg["figure"] / "v001"
    assert not folder.exists()
    cli(project, "draw", request)
    result = json.loads(cli(project, "check", str(folder), "--live"))
    assert result["rechecked_live_source"] and result["verified_files"] > 4
    with data.open(encoding="utf-8-sig", newline="") as stream:
        raw = [[float(r[name]) for name in cfg["columns"]] for r in csv.DictReader(stream)]
    frozen = np.loadtxt(folder / "data.csv", skiprows=1, ndmin=2, delimiter=",")
    np.testing.assert_array_equal(frozen, raw)
    assert hashlib.sha256(data.read_bytes()).hexdigest() == before
    for lang in (["python", "matlab"] if engine == "both" else [engine]):
        pdf = PdfReader(folder / lang / "figure_print.pdf")
        assert len(pdf.pages) == 1
        actual = float(pdf.pages[0].mediabox.width) * 25.4 / 72
        assert abs(actual - cfg["width_mm"]) < 0.05
        if lang == "matlab":
            assert (folder / lang / "figure.fig").stat().st_size > 1024
    # Modify only the disposable demo project. Live input validation must notice the new digest.
    data.write_bytes(data.read_bytes() + b"\n")
    assert "输入文件版本已变化" in cli(project, "check", str(folder), "--live", expect_error=True)
    print(f"PASS  {cfg['template']}  {engine}  {frozen.size} values  {actual:.1f} mm  live-source check")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("python", "matlab", "both"), default="python")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "Demo Project"
        shutil.copytree(ROOT / "论文绘图示例" / "data", project / "data")
        for number in (6, 7):
            run(project, number, args.engine)


if __name__ == "__main__":
    main()
