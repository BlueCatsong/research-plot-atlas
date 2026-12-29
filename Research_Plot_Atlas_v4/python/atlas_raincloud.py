"""雨云图  /  Raincloud plot   ·   raincloud
密度、分位数和原始点
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_raincloud.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/RainCloudPlots/RainCloudPlots  ·  https://python-graph-gallery.com/all-charts/
"""

from pathlib import Path
import csv, io, argparse
import numpy as np
from scipy import stats, signal, cluster, ndimage
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Ellipse, Wedge, ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb, Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter

# 改动下列参数即可定制线型、点标记和输出。不依赖图库目录。
DEFAULT_CASE = 1
DEFAULT_PALETTE = "auto"
# PRESETS contains exact swatches in screenshot order. CHANNELS stores line order and colour ramps.
PRESETS = {
    "tide": [
        "#A50026",
        "#D73027",
        "#F46D43",
        "#FDAE61",
        "#FEE090",
        "#E0F3F8",
        "#ABD9E9",
        "#74ADD1",
        "#4575B4",
        "#313695",
    ],
    "prism": [
        "#0ADFFF",
        "#1A9CFC",
        "#8488FD",
        "#2F3DFA",
        "#FF5359",
        "#FD7E21",
        "#FFBB1A",
        "#FFFF03",
    ],
    "coral": [
        "#D73221",
        "#E35235",
        "#E48070",
        "#FCB777",
        "#FDE699",
        "#FEF4AE",
        "#4573B4",
        "#6491C1",
        "#D2EDF2",
    ],
    "mist": ["#D7312D", "#F2724D", "#FEE395", "#FEF9B7", "#ACD2E5", "#6090C1"],
    "wash": [
        "#D43325",
        "#E45238",
        "#EF764F",
        "#FBB475",
        "#FFF2AD",
        "#F4FAD4",
        "#4476B3",
        "#7DACD1",
        "#B8D7E9",
    ],
    "ember": ["#AB2428", "#FB8275", "#F79015", "#DAA81C", "#115FA4", "#82C9FF"],
    "balance": [
        "#B2182B",
        "#D6604D",
        "#F4A582",
        "#FDDBC7",
        "#D1E5F0",
        "#92C5DE",
        "#4393C3",
        "#2166AC",
    ],
    "petal": ["#E6DDEC", "#D9E2F2", "#D8EBE7", "#FFF9E7", "#FBE7DA", "#F8E2E3"],
    "pastel": ["#BEA5CC", "#9BB2DE", "#99CBC1", "#FFF0C1", "#F4C09E", "#EDB4B5"],
    "bloom": ["#9E78B3", "#6589CC", "#6CB4A6", "#EFD37C", "#EB945B", "#DE7476"],
    "fusion": ["#795190", "#3961AD", "#499082", "#DBB336", "#D06925", "#CD3134"],
    "mineral": ["#543863", "#274377", "#326359", "#987C24", "#894920", "#8D2224"],
    "spectrum": [
        "#3288BD",
        "#66C2A5",
        "#ABDDA4",
        "#E6F598",
        "#FEE08B",
        "#FDAE61",
        "#F46D43",
        "#D53E4F",
    ],
    "thermal": [
        "#B2182B",
        "#E34A33",
        "#FDAE61",
        "#FEE391",
        "#F0F2F5",
        "#ABD9E9",
        "#4393C3",
        "#2166AC",
    ],
    "duo": [
        "#795190",
        "#3961AD",
        "#499082",
        "#DBB336",
        "#D06925",
        "#CD3134",
        "#9E78B3",
        "#6589CC",
        "#6CB4A6",
        "#EFD37C",
        "#EB945B",
        "#DE7476",
    ],
}
CHANNELS = {
    "tide": (
        [10, 1, 3, 9, 4, 8, 2, 7, 5, 6],
        ["#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4", "#313695"],
        [
            "#A50026",
            "#D73027",
            "#F46D43",
            "#FDAE61",
            "#FEE090",
            "#E0F3F8",
            "#ABD9E9",
            "#74ADD1",
            "#4575B4",
            "#313695",
        ],
    ),
    "prism": (
        [4, 5, 2, 6, 3, 7, 1, 8],
        ["#0ADFFF", "#1A9CFC", "#2F3DFA"],
        ["#2F3DFA", "#1A9CFC", "#0ADFFF", "#FFFF03", "#FFBB1A", "#FD7E21", "#FF5359"],
    ),
    "coral": (
        [7, 1, 8, 3, 2, 4, 5, 9, 6],
        ["#D2EDF2", "#6491C1", "#4573B4"],
        [
            "#D73221",
            "#E35235",
            "#E48070",
            "#FCB777",
            "#FDE699",
            "#FEF4AE",
            "#D2EDF2",
            "#6491C1",
            "#4573B4",
        ],
    ),
    "mist": (
        [1, 6, 2, 5, 3, 4],
        ["#FEF9B7", "#ACD2E5", "#6090C1"],
        ["#D7312D", "#F2724D", "#FEE395", "#FEF9B7", "#ACD2E5", "#6090C1"],
    ),
    "wash": (
        [1, 7, 3, 8, 4, 2, 9, 5, 6],
        ["#B8D7E9", "#7DACD1", "#4476B3"],
        [
            "#D43325",
            "#E45238",
            "#EF764F",
            "#FBB475",
            "#FFF2AD",
            "#F4FAD4",
            "#B8D7E9",
            "#7DACD1",
            "#4476B3",
        ],
    ),
    "ember": (
        [5, 1, 3, 6, 2, 4],
        ["#82C9FF", "#115FA4"],
        ["#AB2428", "#FB8275", "#F79015", "#DAA81C", "#82C9FF", "#115FA4"],
    ),
    "balance": (
        [1, 8, 2, 7, 3, 6, 4, 5],
        ["#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"],
        ["#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"],
    ),
    "petal": (
        [1, 2, 3, 4, 5, 6],
        ["#FFF9E7", "#FBE7DA", "#F8E2E3"],
        ["#F8E2E3", "#FBE7DA", "#FFF9E7", "#D8EBE7", "#D9E2F2", "#E6DDEC"],
    ),
    "pastel": (
        [1, 2, 3, 4, 5, 6],
        ["#FFF0C1", "#F4C09E", "#EDB4B5"],
        ["#EDB4B5", "#F4C09E", "#FFF0C1", "#99CBC1", "#9BB2DE", "#BEA5CC"],
    ),
    "bloom": (
        [2, 6, 3, 1, 5, 4],
        ["#EFD37C", "#6CB4A6", "#6589CC"],
        ["#DE7476", "#EB945B", "#EFD37C", "#6CB4A6", "#6589CC", "#9E78B3"],
    ),
    "fusion": (
        [2, 6, 3, 5, 1, 4],
        ["#DBB336", "#499082", "#3961AD"],
        ["#CD3134", "#D06925", "#DBB336", "#499082", "#3961AD", "#795190"],
    ),
    "mineral": (
        [2, 6, 3, 4, 1, 5],
        ["#987C24", "#326359", "#274377"],
        ["#8D2224", "#894920", "#987C24", "#326359", "#274377", "#543863"],
    ),
    "spectrum": (
        [1, 8, 2, 7, 6, 3, 5, 4],
        ["#E6F598", "#ABDDA4", "#66C2A5", "#3288BD"],
        ["#3288BD", "#66C2A5", "#ABDDA4", "#E6F598", "#FEE08B", "#FDAE61", "#F46D43", "#D53E4F"],
    ),
    "thermal": (
        [8, 1, 3, 7, 2, 6, 4, 5],
        ["#F0F2F5", "#ABD9E9", "#4393C3", "#2166AC"],
        ["#B2182B", "#E34A33", "#FDAE61", "#FEE391", "#F0F2F5", "#ABD9E9", "#4393C3", "#2166AC"],
    ),
    "duo": (
        [2, 6, 3, 5, 1, 4, 9, 12, 8, 7, 11, 10],
        ["#6589CC", "#3961AD"],
        ["#CD3134", "#D06925", "#EFD37C", "#6CB4A6", "#6589CC", "#3961AD"],
    ),
}
CASES = [
    {
        "name": "近正态组",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "bloom",
        "rows": 32,
        "cols": 4,
        "seed": 2145934771,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 41,
        "cols": 4,
        "seed": 1726024713,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 48,
        "cols": 4,
        "seed": 300301471,
    },
]
KEY = "raincloud"
OPTIONS = dict(
    width=1.75,
    size=5.4,
    marks=10,
    markers="os^Dv<>phX*+",
    styles=["-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", "-.", ":"],
    fill=False,
    font="Arial",
    fontsize=11,
    ordered=False,
    zoom=None,
    zoom2=None,
    focus=1,
    threshold=None,
    grid=False,
    figsize=(8.45, 5.85),
    dpi=450,
)


def render(scenario=None, palette=None, source=None, **options):
    """Return an editable Figure. For CSV use numeric columns and a header."""
    s = DEFAULT_CASE if scenario is None else scenario
    if not 1 <= s <= len(CASES):
        raise ValueError("Unknown case")
    meta = CASES[s - 1]
    o = {**OPTIONS, **options}
    if set(options) - set(OPTIONS):
        raise TypeError("Unknown options: " + str(set(options) - set(OPTIONS)))
    palette = palette if palette is not None else DEFAULT_PALETTE
    if isinstance(palette, str):
        if palette == "auto":
            palette = meta["palette"]
        if palette not in PRESETS:
            raise ValueError("Choose from " + ", ".join(PRESETS))
        raw = PRESETS[palette]
        order, seq, ramp = CHANNELS[palette]
        colors = raw if o["ordered"] else [raw[i - 1] for i in order]
    else:
        raw = colors = list(palette)
        if not colors:
            raise ValueError("Palette is empty")
        seq = ["#ffffff", *colors]
        ramp = [colors[0], "#ffffff", colors[-1]] if len(colors) < 3 else colors
    P = np.array([to_rgb(colors[i % len(colors)]) for i in range(64)])
    rawRGB = np.array([to_rgb(c) for c in raw])
    cm = LinearSegmentedColormap.from_list("atlas", seq)
    div = LinearSegmentedColormap.from_list("balance", ramp)
    if source is None or isinstance(source, (str, Path)):
        content = (
            SAMPLES[s - 1] if source is None else Path(source).read_text(encoding="utf-8-sig")
        )
        h = next(csv.reader([content.splitlines()[0]]))
        D = np.genfromtxt(io.StringIO(content), delimiter=",", skip_header=1, dtype=float, ndmin=2)
    else:
        D = np.asarray(source, dtype=float)
        h = meta["h"]
    if D.ndim != 2 or D.shape[1] != len(h) or not D.size:
        raise ValueError("The data shape does not match the header.")
    if not np.isfinite(D).all() and KEY not in ("async_lines", "line_gaps", "ribbon_forecast"):
        raise ValueError("Non-finite data")
    if np.isinf(D).any():
        raise ValueError("Infinite data")
    if o["marks"] < 0 or o["width"] <= 0 or o["size"] <= 0 or not o["styles"]:
        raise ValueError("Invalid style")
    xl, yl = meta["x"], meta["y"]
    ink = "#000000"
    grey = "#777777"
    grid = "#DCDCDC"
    r = np.random.default_rng(731 + s)
    rc = {
        "font.family": font_family(o["font"]),
        "font.size": o["fontsize"],
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": ink,
        "axes.linewidth": 0.95,
        "axes.titlecolor": ink,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.width": 0.7,
        "ytick.minor.width": 0.7,
        "axes.labelpad": 6,
        "axes.grid": o["grid"],
        "axes.axisbelow": True,
        "axes.titlesize": o["fontsize"],
        "axes.titleweight": "bold",
        "grid.color": grid,
        "grid.linewidth": 0.65,
        "grid.alpha": 0.72,
        "legend.fontsize": o["fontsize"] * 0.88,
        "legend.frameon": False,
        "xtick.labelsize": o["fontsize"] * 0.89,
        "ytick.labelsize": o["fontsize"] * 0.89,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.unicode_minus": False,
        "figure.constrained_layout.use": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
    with mpl.rc_context(rc):
        f = plt.figure(figsize=o["figsize"], facecolor="white", dpi=110)
        f.subplots_adjust(
            left=0.125, right=0.947, bottom=0.153, top=0.86, wspace=0.38, hspace=0.53
        )

        def trace(ax, x, y, i=0, label=None, mark=True, **kw):
            style = dict(
                color=P[i % len(P)],
                ls=o["styles"][i % len(o["styles"])],
                lw=o["width"],
                label=label,
            )
            if mark and o["marks"] and o["markers"]:
                marker = o["markers"][i % len(o["markers"])]
                step = max(1, int(round(len(x) / o["marks"])))
                start = int(step * (i * 0.381966 % 1))
                style.update(
                    marker=marker,
                    ms=o["size"],
                    markevery=(start, step),
                    mfc=P[i % len(P)] if o["fill"] or marker in "x+*" else "white",
                    mew=1.1,
                )
            style.update(kw)
            return ax.plot(x, y, **style)[0]

        a = f.add_subplot(111)
        horizontal = KEY == "violin_horizontal"
        split = KEY == "split_cloud"
        m = D.shape[1] // (2 if split else 1)
        for i, z in enumerate(D.T):
            pos = (i // 2 if split else i) + 1
            if split:
                side = 2 * (i % 2) - 1
                c = P[i % 2]
                kdeShape(a, pos, z, c, side, 0.33)
                a.scatter(
                    pos + side * r.uniform(0.08, 0.275, len(z)),
                    z,
                    fc=[c],
                    ec="white",
                    lw=0.35,
                    s=11,
                    alpha=0.74,
                    zorder=3,
                )
                a.plot([pos, pos + side * 0.19], [np.median(z)] * 2, c=ink, lw=1.9, zorder=4)
            elif KEY == "raincloud":
                kdeShape(a, pos + 0.055, z, P[i], 1, 0.315)
                boxGlyph(a, pos - 0.04, z, P[i], 0.112, False, False)
                a.scatter(
                    pos + r.uniform(-0.345, -0.145, len(z)),
                    z,
                    s=18,
                    ec="white",
                    fc=[P[i]],
                    lw=0.32,
                    alpha=0.8,
                )
            else:
                side = 1 if KEY == "half_violin" else 0
                kdeShape(a, pos, z, P[i], side, 0.35, horizontal)
                q = np.percentile(z, [25, 50, 75])
                loc = pos + 0.042 * side
                u, v = ([loc] * 3, q) if not horizontal else (q, [loc] * 3)
                a.plot(u, v, c=tint(P[i], -0.37), lw=3.4, solid_capstyle="round")
                a.scatter(u[1], v[1], s=30, ec=ink, fc="white", lw=0.85, zorder=4)
        labs = [v.rsplit("_", 1)[0] for v in h[::2]] if split else h
        if split:
            for i in range(2):
                a.plot(
                    [], [], c=P[i], marker="s", ls="none", ms=8, label="Condition " + str(i + 1)
                )
            legend(a, 2)
        tickText(a, labs, horizontal)
        if horizontal:
            a.set_ylim(m + 0.55, 0.45)
            axes_label(a, yl, xl)
        else:
            a.set_xlim(0.45, m + 0.55)
            axes_label(a, xl, yl)
        a.grid(False, axis="y" if horizontal else "x")
        black_frame(f)
        return f


def font_family(name):
    from matplotlib import font_manager

    if not isinstance(name, str):
        return name
    available = {v.name for v in font_manager.fontManager.ttflist}
    fallback = "DejaVu Serif" if name == "Times New Roman" else "DejaVu Sans"
    return [
        f
        for f in dict.fromkeys([name, "Microsoft YaHei", "Noto Sans CJK SC", fallback])
        if f in available
    ]


def black_frame(fig):
    """Use black text and a closed frame on main axes, panels, detail axes and colorbars."""
    for ax in fig.axes:
        for t in [ax.title, ax._left_title, ax._right_title]:
            t.set_color("black")
        for ruler in [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else []):
            ruler.label.set_color("black")
            ruler.get_offset_text().set_color("black")
        if ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar"):
            ax.tick_params(which="both", colors="black", direction="in")
            if "outline" in ax.spines:
                ax.spines["outline"].set(color="black", linewidth=0.95, visible=True)
            continue
        if ax.name == "polar":
            ax.tick_params(colors="black")
            ax.spines["polar"].set(color="black", linewidth=1)
            # Polar labels sit outside the circle. Include them in a thin rectangular frame.
            margin = (
                (0.28, 0.205)
                if KEY == "radar"
                else (0.245, 0.195) if KEY == "error_rose" else (0.17, 0.15)
            )
            dx, dy = margin
            border = Rectangle(
                (-dx, -dy),
                1 + 2 * dx,
                1 + 2 * dy,
                fill=False,
                ec="black",
                lw=0.90,
                transform=ax.transAxes,
                clip_on=False,
            )
            border.set_gid("atlas-polar-frame")
            ax.add_patch(border)
            continue
        if ax.name == "3d":
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            from itertools import product

            bounds = [ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()]
            segments = []
            for origin in product([0, 1], repeat=3):
                for j in range(3):
                    if origin[j]:
                        continue
                    start = [bounds[i][side] for i, side in enumerate(origin)]
                    final = start.copy()
                    final[j] = bounds[j][1]
                    segments.append([start, final])
            frame = Line3DCollection(segments, colors="black", linewidths=0.83)
            frame.set_gid("atlas-box3d")
            ax.add_collection3d(frame, autolim=False)
            for ruler in (ax.xaxis, ax.yaxis, ax.zaxis):
                ruler.line.set_color("black")
                ruler.line.set_linewidth(0.95)
                ruler.set_tick_params(which="both", colors="black")
                ruler.pane.set_edgecolor("black")
                ruler.pane.set_alpha(1)
                ruler.pane.fill = False
            continue
        if not ax.axison:
            ax.set_axis_on()
            # Hiding labels on a marginal must not remove ticks on its shared main axis.
            ax.tick_params(
                which="both",
                bottom=False,
                top=False,
                left=False,
                right=False,
                labelbottom=False,
                labeltop=False,
                labelleft=False,
                labelright=False,
            )
            ax.grid(False)
        ax.set_frame_on(True)
        ax.tick_params(which="both", colors="black", direction="in")
        for side in ("left", "right", "top", "bottom"):
            ax.spines[side].set(visible=True, color="black", linewidth=0.95, zorder=11)
        if ax.get_legend():
            ax.get_legend().get_title().set_color("black")
            for t in ax.get_legend().get_texts():
                t.set_color("black")
    for legend0 in fig.legends:
        legend0.get_title().set_color("black")
        for t in legend0.get_texts():
            t.set_color("black")


def tint(c, a=0.6):
    return np.clip(np.array(to_rgb(c)) * (1 - abs(a)) + max(0, a), 0, 1)


def axes_label(ax, x=None, y=None, title=None):
    if x:
        ax.set_xlabel(x)
    if y:
        ax.set_ylabel(y)
    if title:
        ax.set_title(title, loc="left", pad=8)


def legend(ax, n=4, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    style = dict(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=min(n, len(labels)),
        handlelength=2.6,
        columnspacing=1.35,
        handletextpad=0.52,
        borderaxespad=0,
    )
    style.update(kw)
    return ax.legend(**style)


def panel(f, n, m, **kwargs):
    f.clear()
    return f.subplots(n, m, squeeze=False, **kwargs).ravel()


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def boxGlyph(a, x, y, c, w=0.48, horizontal=False, outliers=True):
    v = np.ravel(y)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    gap = 1.5 * (q3 - q1)
    lo = v[v >= q1 - gap].min()
    hi = v[v <= q3 + gap].max()

    def line(u, z, **kw):
        a.plot(*((z, u) if horizontal else (u, z)), **kw)

    line([x, x], [lo, hi], c=c, lw=1.15)
    for end in [lo, hi]:
        line([x - w * 0.22, x + w * 0.22], [end, end], c=c, lw=1.15)
    rect = (
        Rectangle((q1, x - w / 2), q3 - q1, w)
        if horizontal
        else Rectangle((x - w / 2, q1), w, q3 - q1)
    )
    rect.set(edgecolor=c, facecolor=tint(c, 0.69), linewidth=1.35, zorder=3)
    a.add_patch(rect)
    line([x - w / 2, x + w / 2], [med, med], c=tint(c, -0.4), lw=1.95, zorder=4)
    if outliers:
        out = v[(v < lo) | (v > hi)]
        line(np.full(len(out), x), out, ls="none", marker="o", mfc="white", mec=c, ms=3.8)


def kdeShape(a, i, z, c, sign=0, w=0.38, horiz=False):
    grid = np.linspace(z.min() - 0.19 * z.std(), z.max() + 0.19 * z.std(), 160)
    density = sampleKde(z, grid)
    delta = w * density / max(density.max(), 1e-12)
    u = i - delta if sign <= 0 else np.full_like(grid, i)
    v = i + delta if sign >= 0 else np.full_like(grid, i)
    (a.fill_between if horiz else a.fill_betweenx)(grid, u, v, fc=tint(c, 0.52), ec=c, lw=1.15)


def sampleKde(x, q):
    x = np.asarray(x).ravel()
    width = max(np.std(x, ddof=1) * len(x) ** (-0.2), 1.0e-10)
    return np.mean(np.exp(-0.5 * ((q[:, None] - x[None, :]) / width) ** 2), axis=1) / (
        np.sqrt(2 * np.pi) * width
    )


def save(fig, output, dpi=None):
    """PDF/SVG retain editable text. Images use the chosen dpi."""
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig.savefig(
            target,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.15,
            dpi=dpi or OPTIONS["dpi"],
        )
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, dest="scenario", default=DEFAULT_CASE)
    parser.add_argument("--palette", default=DEFAULT_PALETTE, choices=["auto", *PRESETS])
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Use original swatch order instead of alternating series hues",
    )
    parser.add_argument(
        "--font", default=OPTIONS["font"], help="Example: Times New Roman or Arial"
    )
    parser.add_argument("--grid", action="store_true", help="Show light grid on standard axes")
    parser.add_argument("--data", help="Numeric CSV file with header")
    parser.add_argument("--output", "-o", help="PDF, SVG or PNG")
    parser.add_argument("--dpi", type=int, default=OPTIONS["dpi"])
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    fig = render(
        args.scenario,
        args.palette,
        args.data,
        ordered=args.ordered,
        font=args.font,
        grid=args.grid,
    )
    name = args.output or f"{KEY}_{args.scenario:02d}.png"
    print(save(fig, name, args.dpi))
    if args.show:
        plt.show()
    plt.close(fig)


# 每段含 CSV 表头和数据，也可用 --data 替换为自己的 CSV
SAMPLES = ["""A,B,C,D
4.00504568,4.85479208,6.39138507,5.54278145
4.16858014,4.16528278,4.40545163,5.69073572
5.19468195,4.39570389,5.56423755,5.04839571
4.55671408,4.45871118,4.6114118,6.35491955
3.55945356,5.19059219,5.59822699,6.26866628
3.64676675,3.6078372,5.18098299,6.84399289
4.08488158,4.0916934,4.66381202,6.0950336
3.69610634,4.25222507,5.17656082,5.40188084
3.72489321,3.95979442,4.2245769,6.29973511
4.6353609,3.91261994,5.43692717,6.63354658
4.57142338,5.23406556,6.01861753,5.04365861
5.0664327,4.09342114,4.43840882,5.77951708
3.04588815,4.09936307,4.3949495,5.82033615
4.76480495,5.43415525,6.49584609,6.85812256
2.89075093,4.44483559,4.30367952,5.13882999
4.22669495,3.47972835,4.74813537,5.20277586
4.45881258,3.85665933,5.30634039,5.45744976
4.1411255,4.45867513,5.13828167,5.70635216
4.05912788,3.73991183,4.34226273,5.77752521
3.76668197,4.83002935,5.61424089,6.72502125
3.34208918,5.11284243,5.28733933,5.72508939
3.6179972,4.29905692,6.14291833,5.22577055
4.64860574,4.5206646,6.87144572,5.52858263
4.09100844,3.99368135,5.93666389,5.94890699
3.13868605,4.16288252,4.42490022,5.49675426
3.83506914,4.40066113,5.72231475,5.72253007
3.1198087,4.72599817,5.05674904,5.35604894
4.17530923,4.91578702,5.37780146,5.49868726
3.95891626,4.19949061,5.00169375,6.50029039
4.03450705,4.7965699,5.77943064,6.31355246
3.87958384,4.21134643,4.14091745,5.97934038
3.58885942,3.63577399,5.87804363,5.41134957
""",
"""A,B,C,D
3.30472357,4.44317754,4.18702138,3.27663599
3.61839415,5.66989608,4.61629882,4.88471401
3.82445801,3.42687913,3.46041651,3.98367139
2.96530289,3.92034294,4.9621015,6.2296244
4.65325448,3.30102025,4.62904156,5.04248631
3.04002139,3.56786823,4.13992272,4.29576026
4.0559498,4.73130253,3.83279114,4.69176091
3.53906738,5.02126736,4.48859578,3.82170231
3.3408514,4.41973702,5.01516352,4.08670218
3.95050735,4.37014224,3.92549872,4.53204383
3.4136505,2.77867602,5.8642447,4.47664801
4.12063322,4.58009685,4.63895376,4.65681133
4.29856544,3.62927121,4.48377112,6.33629449
3.9257101,6.42405843,4.66818047,4.26813575
3.87123164,5.34979895,3.70129181,5.47654084
4.23035164,4.47229999,3.15190349,3.3027087
3.89159045,5.7503528,4.83597954,3.37100875
4.59361225,4.20382533,3.79006441,4.74636509
3.7009137,5.84560488,4.03940412,4.07730176
3.69642167,4.18372649,4.80813918,5.33154391
3.00947481,4.24309636,4.01835607,4.11255394
3.25437339,4.01154791,4.73484497,5.38000336
4.45703726,6.72920111,4.3082247,4.3908046
4.04273547,2.6818778,3.78712042,6.4968319
3.31370858,4.32426444,4.71118894,5.7502308
3.89437429,4.02755687,4.09626325,3.52488059
3.36416317,4.34841369,5.04684296,3.69231543
4.416675,4.35659991,3.67884205,6.62371937
4.72627687,5.17974887,6.51389851,4.13005495
2.9960539,4.05952038,5.86087079,2.97560657
3.62464192,3.90030729,4.41192987,5.1554511
3.5315497,4.46110822,4.1821338,3.89490647
4.57589277,5.33289167,4.18440458,4.11872241
3.92236543,4.63513901,4.59167631,4.71324127
4.2218654,4.82047224,5.17640617,5.57169321
3.94860664,7.9081146,3.50713159,4.76979644
3.40763294,4.66268947,4.57111518,4.22176749
3.18777341,3.51867213,3.76883054,3.98648906
4.8354226,4.50599053,3.64301809,3.45499908
3.35770156,5.44862052,4.27827885,3.75011238
4.04638036,3.9813829,5.45884812,4.09824412
""",
"""A,B,C,D
3.85021916,4.53099148,4.35834893,6.25614109
4.16777725,6.08611183,5.06067875,5.3337671
4.57808188,6.22260556,5.85276499,6.60614321
4.21324591,5.42913348,4.87537309,6.17836485
4.13799553,4.38583952,6.69162108,6.26032609
4.00868037,5.15656188,5.17515991,6.6259177
4.3570751,4.30453618,5.05002251,4.97053901
4.39064066,4.98931752,4.81656869,5.31713771
4.4154811,5.47259986,4.14781426,6.80949153
4.50828996,4.52301323,6.56999835,4.88993607
4.63527559,3.8886963,4.91738798,6.28557664
4.29921748,6.49393117,4.6598006,5.38944288
4.07660839,6.50397299,6.09570293,6.61482972
4.20570742,4.27368506,4.38425966,7.06300432
4.09694058,4.93359779,5.35623052,6.34134138
4.03391269,6.41659873,5.5054417,6.2379691
4.55254741,4.34646822,4.99559019,6.44045206
4.35132112,5.02722852,4.98057912,6.36760753
4.09582644,5.33860988,4.7059602,6.08691111
5.68718457,4.64340016,6.14239465,5.97277912
4.24541782,5.57269407,5.25490445,5.05257579
4.24378643,4.76701833,4.06989572,6.06078002
5.37962409,5.74864285,4.76003953,6.81797492
3.66002346,4.72940642,5.68250057,6.75403642
4.73596263,4.18884067,4.1030782,6.85075184
4.59221418,4.8002306,4.49321411,5.75941635
4.04645554,5.08294971,6.13499291,6.56440532
4.24488393,5.49807469,4.58755106,4.98864755
5.83201246,6.16502445,4.69780907,6.73680384
4.68192828,3.89213164,5.57177921,4.5024398
4.29339565,4.18841055,3.96240009,6.54241229
4.27458757,4.80854862,4.62965907,6.74191327
4.61020471,4.1178987,3.96522008,6.32059099
5.8780905,6.32848385,4.07812221,6.39666083
4.49444638,4.45742499,6.26455954,6.69277676
5.85928762,4.5684403,4.57334648,6.74452512
4.31396521,5.80815015,4.56057464,5.45405376
4.73960298,4.48472814,4.92493616,6.77439584
4.40285158,5.99551292,3.84860796,6.8434443
4.03500064,4.66549268,4.5748333,6.42737722
4.27843789,4.09544884,5.73163971,5.13773749
5.53355007,4.31191379,6.19113356,6.65144362
6.29073745,6.03787324,5.66560807,6.32837462
3.94522156,6.3702776,4.44387765,6.40759786
4.33573123,3.95863672,6.2377112,6.11023131
3.70100699,3.94271979,4.22721473,5.50328576
4.10168922,5.26701566,6.51779646,4.94988987
3.99233037,6.76983428,6.77899938,6.40366445
"""]
if __name__ == "__main__":
    main()
