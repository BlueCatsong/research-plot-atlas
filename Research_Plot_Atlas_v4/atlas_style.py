"""Apply the atlas frame and optional trace styles to an existing 2D Matplotlib axes.

    from atlas_style import atlas_style, atlas_palette
    curves = ax.plot(x, Y)
    atlas_style(ax, curves, "duo")
    ax.legend()    # Create the legend after styling, so it uses the final markers.

Use atlas_style(ax) for the frame alone. Only the supplied Line2D objects are recolored.
This function does not save files, call show(), change data or alter rcParams.
"""
import csv
from pathlib import Path
from numbers import Integral

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle


def atlas_palette(name="balance", order="raw"):
    """Return a list of HEX colors in screenshot order ('raw') or trace order ('lines')."""
    if order not in ("raw", "lines"):
        raise ValueError("order must be 'raw' or 'lines'")
    with Path(__file__).with_name("palettes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {p["id"]: p for p in csv.DictReader(f)}
    name = name.lower()
    if name not in rows:
        raise ValueError("Use one of: " + ", ".join(rows))
    row = rows[name]
    indices = range(1, 1 + int(row["count"]))
    if order == "lines":
        indices = map(int, row["series_order"].split())
    return [row[f"color_{i:02}"] for i in indices]


def atlas_style(ax, lines=(), palette="duo", *, ordered=False, keep_style=False,
                marks=10, width=1.75, size=5.4, fill=False, font=None,
                styles=("-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", "-.", ":"),
                markers="os^Dv<>phX*+"):
    """Use a closed black frame and style the selected lines in the given order.

    keep_style=True changes only the trace colors. Pass marks=0 to omit markers.
    Call for each axes separately. For a twinx pair call on both axes.
    """
    if getattr(ax, "name", "") != "rectilinear":
        raise ValueError("Use one 2D Cartesian axes")
    lines = [lines] if isinstance(lines, Line2D) else list(lines)
    if any(not isinstance(obj, Line2D) or obj.axes is not ax for obj in lines):
        raise ValueError("Choose Line2D objects from the supplied axes")
    if not isinstance(marks, Integral) or marks < 0:
        raise ValueError("marks must be a nonnegative integer")
    if not (0 < width < np.inf and 0 < size < np.inf) or not styles or not markers:
        raise ValueError("Set a positive width and size and nonempty styles and markers")
    if any(st not in ("-", "--", "-.", ":") for st in styles):
        raise ValueError("Unknown line style")
    for marker in markers:
        MarkerStyle(marker)
    colors = atlas_palette(palette, "raw" if ordered else "lines") if lines else []
    applied = [colors[i % len(colors)] for i in range(len(lines))]
    ax.set_axis_on()
    ax.set_frame_on(True)
    ax.set_facecolor("white")
    for side in ("left", "bottom", "right", "top"):
        edge = ax.spines[side]
        # Passing None to set_bounds() preserves an existing clipped limit.
        # Restore automatic bounds so the spine also follows future zooms.
        if edge.get_bounds() is not None:
            edge._bounds = None
        if edge.get_position() != ("outward", 0):
            edge.set_position(("outward", 0))
        edge.set(visible=True, edgecolor="black", linewidth=.95, zorder=11)
    ax.tick_params(which="both", colors="black", direction="in")
    labels = [ax.title, ax._left_title, ax._right_title]
    for axis in (ax.xaxis, ax.yaxis):
        labels.extend([axis.label, axis.get_offset_text(), *axis.get_ticklabels(which="both")])
    if ax.get_legend():
        labels.extend([ax.get_legend().get_title(), *ax.get_legend().get_texts()])
    for text in labels:
        text.set_color("black")
        if font:
            text.set_fontfamily(font)
    for j, (line, color) in enumerate(zip(lines, applied)):
        line.set_color(color)
        if keep_style:
            continue
        line.set(linewidth=width, linestyle=styles[j % len(styles)], marker="None")
        valid = np.flatnonzero(np.isfinite(line.get_xydata()).all(axis=1))
        if not marks or not len(valid):
            continue
        step = max(1, int(np.floor(len(valid) / marks + .5)))
        first = min(len(valid) - 1, int(step * ((j * .381966) % 1)))
        marker = markers[j % len(markers)]
        line.set(marker=marker, markersize=size, markevery=valid[first::step].tolist(),
                 markeredgecolor=color, markeredgewidth=1.1,
                 markerfacecolor=color if fill or marker in ("x", "+", "*") else "white")
    return applied
