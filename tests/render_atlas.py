"""Run real headless renders against the checked-in MATLAB/Python case index."""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
ATLAS = Path(__file__).resolve().parents[1] / "Research_Plot_Atlas_v4"
SMOKE = {"A07:4", "D12:6", "I01:2", "I05:4", "C06:1", "K23:1"}


def render(row: dict[str, str]) -> tuple[str, str]:
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    key = row["index"] + ":" + row["scenario"]
    source = ATLAS / row["data"] if key in SMOKE else None
    try:
        spec = importlib.util.spec_from_file_location("plot_example", ATLAS / row["standalone_code"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        figure = module.render(int(row["scenario"]), source=source)
        try:
            figure.canvas.draw()
            if not figure.axes or not any(ax.has_data() or ax.texts for ax in figure.axes):
                raise ValueError("Empty chart")
            for ax in figure.axes:
                if not ax.axison:
                    continue
                for label in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(),
                              *ax.get_yticklabels()]:
                    if label.get_visible() and label.get_text() and any(colors.to_rgb(label.get_color())):
                        raise ValueError("Non-black title, axis or tick label")
                if ax.name == "rectilinear" and ax.get_frame_on():
                    for edge in ax.spines.values():
                        if edge.get_visible() and any(colors.to_rgb(edge.get_edgecolor())):
                            raise ValueError("Non-black frame")
        finally:
            plt.close(figure)
    except Exception as exc:
        return key, f"{type(exc).__name__}: {exc}"
    gc.collect()
    return key, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "types", "full"], default="quick")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with (ATLAS / "Scientific_Plot_Examples_v4.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.mode == "quick":
        rows = [row for row in rows if row["index"] + ":" + row["scenario"] in SMOKE]
    elif args.mode == "types":
        rows = [row for row in rows if row["scenario"] == "1"]
    expected = {"quick": len(SMOKE), "types": 268, "full": 1041}
    if len(rows) != expected[args.mode]:
        raise ValueError("Case count mismatch")
    started, errors = time.monotonic(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (key, error) in enumerate(pool.map(render, rows), 1):
            if error:
                print("FAIL", key, error, flush=True)
                errors += 1
            if i % 50 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}, {errors} errors, {time.monotonic()-started:.1f} s", flush=True)
    if not errors:
        print(f"PASS  Python  {len(rows)}/{len(rows)}")
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
