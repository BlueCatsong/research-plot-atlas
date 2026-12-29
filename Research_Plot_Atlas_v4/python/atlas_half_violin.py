"""半小提琴图  /  Half violin plot   ·   half_violin
紧凑分布比较
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_half_violin.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/RainCloudPlots/RainCloudPlots  ·  https://seaborn.pydata.org/examples/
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
        "palette": "coral",
        "rows": 48,
        "cols": 4,
        "seed": 972916343,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "wash",
        "rows": 64,
        "cols": 4,
        "seed": 552916941,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 80,
        "cols": 4,
        "seed": 1475602267,
    },
]
KEY = "half_violin"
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
    figsize=(7.35, 4.64),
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
4.27672763,3.95201524,5.90703023,5.13797466
3.87301007,3.48366712,5.22655838,5.42116038
4.70329187,4.77520165,5.32281028,5.29285712
3.80987101,4.40909426,5.36211069,4.88789254
5.04446646,4.10704774,6.25470989,5.34913697
3.49683267,5.31582406,5.1721276,5.78600624
3.63523875,4.9364561,5.66875443,6.67869893
3.97458055,4.58326802,5.32572997,5.45696471
4.54764234,4.30785439,4.99320463,6.05578472
4.22476947,4.41010627,5.71183404,5.54448664
4.64208499,4.46902296,4.8106471,5.5223986
4.86840084,4.07005486,4.86339923,5.93795187
3.83268955,4.2200904,5.67953505,5.66198397
3.83897266,4.56387567,6.7923514,6.18251591
3.88288643,3.55863934,4.89030699,5.59923504
4.43599716,3.92680917,4.80055017,5.73050048
4.72784519,3.97087525,4.11444719,4.25416893
4.10274992,3.71073159,6.13822148,5.51372475
3.0465805,4.15712176,5.78642599,5.86016263
4.15561005,5.20454633,5.4359865,5.06470097
4.72590496,4.34656123,6.37064477,6.13226966
3.5431424,4.18717318,4.33627917,5.45207024
3.20799409,4.92737056,7.05008861,5.65807597
2.85456729,4.50217616,5.66396962,5.8952154
3.47665869,4.68448769,4.64219733,5.87043903
3.72480024,5.1021839,6.09378715,5.03626805
4.54193592,4.73059359,6.75262719,5.03742703
5.17652236,3.61636568,4.04733643,6.36258785
3.80034668,3.8328518,4.33923956,5.66879151
4.56410997,4.88430299,4.11699598,6.76800629
4.36603382,4.74434484,4.57151438,6.15354579
3.42208437,5.00426216,4.88527949,5.2313169
4.26099962,3.43919676,6.39009039,5.685184
3.90919622,4.26809859,6.12848239,4.93188505
4.21689691,4.71354496,5.37798652,5.56851545
3.21756282,4.47170572,5.71384854,5.34673013
3.16394108,4.29756958,4.82078293,5.99160407
4.79530703,3.95306795,6.01766107,5.59122683
3.1851561,4.60819192,4.27095074,5.95195172
3.48170419,5.33713433,4.34995399,5.73743472
3.9389643,4.39801531,5.22219818,6.18787377
4.1623862,4.64614924,4.43262893,7.19914757
3.72926001,4.77446946,5.51843408,5.76998959
3.98533368,4.84333541,6.2633938,6.51337503
4.51620672,4.52884768,4.79411828,5.54147009
3.78904175,4.8836196,5.42476574,5.47976047
4.38369374,4.49899796,4.55739042,4.96617455
3.67153583,5.11484986,5.82057526,5.90719095
""",
"""A,B,C,D
3.04519543,3.74265052,4.80654861,4.96571282
3.07867495,5.38124723,4.68693409,3.2927649
3.5686046,3.98423079,5.02015464,3.90554435
3.38532931,4.16237741,4.22733178,4.46655739
3.49773842,3.75197876,4.00668909,4.34908513
4.7454614,3.11848154,3.91176371,5.64098548
3.71490706,4.84131549,4.63719329,3.71168111
4.48758447,3.7741036,4.8068684,3.59840571
3.38644785,3.64871292,4.19919436,4.61636743
3.03309037,5.17136243,3.58588961,3.58938976
4.52923116,5.01354827,4.20932517,6.11093077
3.99105492,3.73028094,4.77698366,3.74019613
3.26166435,4.1088201,6.33697752,3.81816883
3.43801921,4.9778677,5.7093101,2.9290216
3.56323381,6.01394566,4.53632886,3.22676414
4.26411837,4.10804408,4.20176247,4.48972221
4.15436835,3.59763089,4.52214821,4.0855352
3.88315809,3.24393701,4.546192,4.69204546
4.97382573,3.53898874,3.87973185,3.62725604
3.51650835,5.34757141,6.32640758,4.23480506
5.03607924,5.54794137,3.51559197,4.19886325
4.4607015,4.55338072,6.31464935,5.20421099
3.89998164,3.42962409,4.90851527,3.94143187
3.62968856,4.05407374,4.37310529,5.40535055
3.32518865,3.70873971,4.76925865,5.85894179
4.03715414,6.48711561,4.70741389,5.40921776
3.16511236,3.99061281,3.98084032,4.4989284
3.95950402,3.2659224,3.68154815,4.73182443
5.34516917,5.45007316,4.6485627,4.14040526
4.18319131,4.65901223,4.14333006,4.79782952
3.49093667,4.9693838,5.4074446,6.43705978
4.36780757,3.77149784,6.08073755,4.84623555
4.04326036,4.8678085,4.50938532,5.22000053
3.6499443,5.79596309,4.16015168,4.4066976
3.57809066,4.13044927,4.54410392,3.62468858
4.44595368,4.73737214,3.64254607,6.33372246
4.74094167,4.45124554,4.47617431,4.6564857
3.48741426,4.32210822,4.24337171,5.60709904
3.67884205,2.60535264,4.41190463,4.11472903
4.3260546,4.13478392,5.10389888,5.34705028
4.55836442,3.93461805,4.19317375,4.43589772
3.30504353,3.91413425,3.90099764,5.67820237
3.4943824,3.83456958,5.07767989,4.39034906
3.01647925,3.50426451,4.12058989,4.38206885
3.27645788,4.73866889,4.70878026,5.58732876
3.18628144,4.24071523,4.61634436,5.38714991
3.96891397,5.21063815,4.7987278,3.52310524
3.51650553,3.88305021,4.60203276,5.08648074
4.00251967,3.83670964,4.72909117,7.06784416
4.31292374,3.87877746,5.71720669,3.18252164
3.28762288,5.84546536,4.61354423,5.74646187
3.77370028,3.49338888,4.37725186,4.57457204
3.54149709,5.67436249,4.46614102,6.62637579
3.85134109,2.85097761,4.706255,3.92760154
4.35587389,4.65785601,3.71768958,4.13688628
3.5794472,3.98860741,4.55159242,6.16941816
4.11240304,4.29711096,4.5419615,4.76615948
4.27610608,5.88730238,4.40397502,5.3712265
3.98540443,5.83233782,4.4037537,4.025437
3.79732692,4.02667822,4.36618922,3.9824243
3.41783108,5.45768752,6.02605631,4.33602311
3.54370034,3.33382388,5.28616951,3.14018529
3.92885532,4.91762314,3.49728271,7.7891552
3.36419854,3.69254481,4.42945913,6.57016395
""",
"""A,B,C,D
4.0243883,5.54129454,4.5427917,6.85841099
3.93494915,4.70931194,3.86386375,6.61647163
4.22467527,5.75898738,4.16341026,6.38030826
4.73263518,6.4962963,4.33262762,5.19382009
4.08816404,3.89132693,4.76652734,6.27301017
3.82947901,4.24248854,5.3657744,5.23562633
4.34472104,6.38640121,5.55002398,6.03834134
4.23787366,4.84663529,5.53889447,5.13872697
5.62268778,5.94948809,4.46168881,4.84703384
4.71703723,6.33061336,4.13740277,6.63734364
4.28208576,6.16557515,5.12149014,6.56240372
4.26261936,5.99787926,5.07746839,6.416121
4.46219738,4.22053586,5.21624846,4.99369249
4.40582116,4.52735307,5.00463654,5.39701625
5.63666759,4.60778072,4.55805711,4.8516725
4.54770781,4.35385403,4.92864198,6.518816
4.09908085,4.74108917,4.08256309,6.81541623
4.14028878,4.52698491,4.9018918,7.1137215
4.37401027,6.35025536,5.94797712,6.64956084
4.27408612,5.98143097,4.5770627,6.31741765
4.26376434,5.43567089,4.70421762,6.60265729
4.19845206,6.20869147,4.54509616,6.51879044
4.5567028,6.40898449,5.20224552,6.79900261
4.46036861,4.78005991,4.44897889,6.63035526
4.26433994,5.74525949,3.69853142,6.31864036
3.96228101,4.66048716,6.74842717,6.30679574
4.13157022,5.97930314,7.23850958,6.26223761
4.51083241,6.21657477,5.30330675,4.90862448
6.0807381,4.68356921,5.19951372,6.55593656
3.98084135,4.82890861,5.06859053,4.90449445
4.16546971,4.22041929,4.56409719,4.70046424
4.48063592,3.30583307,4.18325464,5.06940537
4.5131357,5.06249037,4.16876104,5.07255325
4.38354619,4.93462351,4.38790247,6.73018945
6.17484697,5.47919662,5.3123491,4.67462008
4.24709319,4.89558053,4.68565785,6.4597695
4.33504881,4.85620033,5.02341626,6.11981179
4.51022966,6.12782201,4.68450546,7.00319891
5.65734188,5.06371614,3.99689644,6.56086902
4.2500706,6.27862487,5.05854977,4.76848826
4.07328522,4.2820987,5.5419507,6.33909104
4.66566737,5.71267876,4.2284886,6.91259722
4.23108102,6.06455147,5.21785169,6.56136511
4.6835505,6.43888184,5.02645931,5.11510238
4.27137998,4.34362579,6.23747002,6.50885523
5.65814429,5.72355711,4.94099354,6.27011193
4.50891431,6.51238726,5.14524845,5.30337732
3.9483418,4.85129492,5.69425976,7.11220101
4.6606561,6.44069845,5.3964136,6.91093773
4.44277392,4.12110632,5.18837006,5.38603988
4.13017172,5.26945381,4.7605173,7.0844449
4.14571626,5.02734566,4.82301198,6.33588162
5.74144974,4.78084399,5.89796488,6.52056788
4.5445317,4.55135485,4.62182193,6.438867
4.73755489,6.03626473,5.10448188,6.73253507
4.41461702,4.8241568,4.64462758,5.00353383
4.29026087,6.77822986,5.04820686,6.29911818
4.33371999,4.98073452,5.13699046,6.34509617
4.58154304,5.09346021,6.37083077,6.12102686
4.30970202,4.0768873,7.30851894,6.21075416
4.43850101,6.27449291,4.66413692,4.99900766
5.93222935,4.81563224,3.82982282,5.13716622
3.78556564,4.54940298,4.81789362,4.78035139
4.41045175,4.62367606,5.64605673,5.00941253
4.39115149,6.61352178,6.71339775,6.63915767
6.09747086,6.3364088,6.3128733,5.99341221
4.16601167,4.31941748,4.89616168,7.12189668
4.47378816,6.0969942,6.21699048,4.34544854
4.46289436,4.68801456,4.29890459,5.27620558
4.15981074,5.78909542,6.72148409,4.89462679
4.12288028,5.17166126,7.00743491,6.36728643
4.04823962,6.48357983,4.41915204,6.24846651
5.79112274,6.21703121,5.39126588,4.41986616
4.23474676,6.32681275,6.18163915,6.31586755
4.37102347,4.81894405,5.39481065,5.22184478
4.72792589,5.97773791,5.97732973,6.78816094
4.40473622,5.7332798,6.36847552,6.20792518
3.8555366,6.49198557,6.39466565,5.21021518
4.61243117,4.35265225,4.62465016,6.52211843
4.14350315,5.92035692,4.93164764,4.91828978
"""]
if __name__ == "__main__":
    main()
