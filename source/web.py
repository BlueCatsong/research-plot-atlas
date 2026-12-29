"""Build the offline browser from the checked-in UI, scripts and synthetic CSVs."""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

from .catalog import CATEGORIES, PALETTES
from .v4.edition import CHARTS, OUT, SOURCES

UI = Path(__file__).resolve().parent / "ui"


def js(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def metadata() -> dict[str, Any]:
    examples = json.loads((OUT / "data_dictionary.json").read_text(encoding="utf-8"))
    charts = []
    for key, chart in CHARTS.items():
        cases = []
        if len(examples[key]) != chart["count"]:
            raise ValueError(f"Missing samples for {key}")
        for row in examples[key]:
            fields = {k: row[k] for k in ("name", "x", "y", "rows", "cols", "palette", "note")}
            fields["h"] = row["h"] if len(row["h"]) <= 15 else row["h"][:6] + ["…"]
            cases.append(fields)
        charts.append({**chart, "cases": cases})
    return {
        "charts": charts,
        "cats": CATEGORIES,
        "palettes": PALETTES,
        "sources": {source["url"]: source["source"] for source in SOURCES.values()},
    }


def bundle(key: str, count: int) -> str:
    def read(path: str) -> str:
        return (OUT / path).read_text(encoding="utf-8")

    data = {
        "matlab": read(f"matlab/atlas_{key}.m"),
        "python": read(f"python/atlas_{key}.py"),
        "csv": [read(f"data/{key}/{n:02}.csv") for n in range(1, count + 1)],
    }
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    packed = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")
    return f'<script type="application/octet-stream" id="file_{key}">{packed}</script>'


def render() -> str:
    def read(*files: str) -> str:
        return "\n".join((UI / file).read_text(encoding="utf-8") for file in files)

    html = read("index.html")
    blocks = {
        "CSS": read("app.css", "colors.css"),
        "JS": read("app.js"),
        "STUDIO": read("studio.js", "studio-tail.js", "project.js"),
        "STUDIOCSS": read("studio.css"),
        "LABPY": js(read("export.pyt")),
        "LABMAT": js(read("export.mt")),
        "INDEX": js(metadata()),
        "PAYLOAD": "\n".join(bundle(key, item["count"]) for key, item in CHARTS.items()),
    }
    for name, value in blocks.items():
        token = "{{" + name + "}}"
        if html.count(token) != 1:
            raise ValueError(f"Missing or duplicate UI slot: {name}")
        html = html.replace(token, value)
    return html.rstrip() + "\n"


if __name__ == "__main__":
    target = OUT / "打开图册.html"
    target.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Updated {target.name} ({target.stat().st_size:,} bytes)")
