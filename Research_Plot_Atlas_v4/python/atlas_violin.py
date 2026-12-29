"""小提琴图  /  Violin plot   ·   violin
展示概率密度
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_violin.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   pastel   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/bastibe/Violinplot-Matlab  ·  https://seaborn.pydata.org/examples/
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
        "palette": "pastel",
        "rows": 48,
        "cols": 4,
        "seed": 1055702849,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "bloom",
        "rows": 64,
        "cols": 4,
        "seed": 669380347,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 80,
        "cols": 4,
        "seed": 1357045357,
    },
]
KEY = "violin"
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
3.29432728,4.62981026,5.53208325,6.10530125
4.16028769,3.96199321,5.92235234,5.39880891
3.67673661,4.33152195,5.14841945,6.00698572
3.66647932,4.65694222,5.36542793,6.03461936
4.60508896,4.00777457,6.75115571,5.46988802
4.33214127,5.07933541,5.04900584,4.81048072
4.09686992,4.60287846,6.18329615,5.11966286
3.57778037,4.44348163,5.46824344,5.40665786
4.7296158,4.32491156,5.58688318,5.73516256
3.62905984,4.47057599,4.07363523,5.69165037
3.8323144,4.70736775,4.8873012,5.12041365
3.92939096,5.20215652,6.00718273,6.34430562
5.35230651,3.93579473,4.75193863,5.67177525
3.62387599,3.93479263,5.67748423,5.82164116
3.56431045,4.33252689,5.15968556,5.84409861
3.94635561,5.42208731,6.43096143,5.36312595
3.9828532,4.23691099,4.91630216,5.80169869
3.04115007,4.83043455,5.05368469,6.07703826
3.33867088,5.1876927,6.31131288,5.22008115
3.78278893,5.05755858,4.08838666,5.02810065
4.60177991,4.87308434,5.82863701,4.89364578
5.2925104,5.00558345,6.01204155,5.19526351
3.4881046,4.05387052,4.51919471,4.95558296
3.28379324,3.9235769,5.34093686,5.53139432
3.85587678,4.96923229,5.76075584,5.21554304
4.88894094,4.58718788,4.00915496,5.69297142
3.41930578,4.49380605,5.9086053,7.17399306
3.84644565,4.36637671,6.779778,4.51337124
4.28342216,5.20035683,4.88370294,5.75325094
3.38756546,4.46658398,4.35141251,5.85970384
3.79705938,4.3220709,4.64729089,6.02175594
4.87070384,4.1657999,4.33493092,6.1875516
3.69225273,4.65663608,4.8445054,6.00339546
3.66175796,4.27404283,5.64868772,5.86485894
3.39032523,5.15492207,4.11531936,5.80121335
4.25774126,4.52369726,3.74130266,5.79647704
5.08583241,4.61823136,5.02820848,5.43276179
4.80662183,4.35566859,5.86745922,5.97603732
3.9518282,4.08149103,5.71996799,5.03328213
4.0822571,4.90584101,4.73830555,6.01761223
3.52261791,4.67160633,6.27691534,5.26943973
4.34503481,3.63360355,5.78799832,5.25141616
4.60884214,5.46050312,5.21419183,5.55997562
4.28109863,3.67558071,6.83132304,6.33219105
3.79863067,4.65692822,4.2703783,6.07051547
3.5536818,3.85093456,5.04545539,5.48817856
4.2058728,5.55923286,5.52318284,5.06513398
3.35810259,4.65351296,4.93215772,5.69507125
""",
"""A,B,C,D
3.99552795,5.0437889,3.91256676,4.24298563
4.04102829,3.89681019,4.19897297,4.16243788
3.49699921,3.30286623,3.81514422,4.34457485
3.62237273,3.71825797,4.76929557,4.60945662
3.41880741,6.2525872,5.03959584,5.57521625
3.76663758,5.20288248,4.4759238,3.24275459
3.59498845,3.89938349,4.47096551,4.09464696
4.60246004,6.65168722,4.28948385,4.09065546
4.25217115,3.87893404,3.56146605,3.71713657
4.01436057,6.18041872,3.83614203,3.94546868
3.48770734,3.56434316,4.17512612,3.4640284
3.46200966,4.400133,4.26634937,4.21591732
3.79346054,4.01384228,4.17364952,3.98046567
3.66105589,3.22348691,3.84963271,5.81390618
3.79674013,3.51787256,5.14738219,4.26852808
3.44201696,4.16737289,3.76294251,4.01646544
3.64192619,4.49287311,4.77794338,5.5259211
3.71336601,3.83738652,5.47861969,3.91108694
2.90101468,3.45962305,4.72182072,3.37415754
3.60714823,6.17787063,4.55190559,4.93786156
3.83163356,4.02306262,3.95979536,3.40651735
3.74680375,4.25420706,5.14005464,5.20310027
4.80521982,5.84615555,4.3661583,3.75577985
3.25295584,3.74542671,3.42007945,4.3542408
3.48008342,5.01264458,4.05296384,5.65376423
4.80824902,5.85954492,4.51054407,4.66069881
3.92188373,4.23840593,4.14023824,4.8400263
3.20146445,4.90673303,5.11809126,4.07011834
4.37680945,5.92203895,3.86193366,4.17643787
3.40463158,5.43600006,4.50971319,4.08824691
3.72396622,2.66718599,4.66754609,4.55071627
3.50598911,3.74400651,5.54253177,4.55075136
3.72823096,5.81757838,4.77951241,3.59226381
3.90414191,7.06359106,3.81003812,4.74109004
3.89235516,4.70804764,3.68287532,3.91630027
3.68254439,3.09278883,3.72796804,4.59939132
3.12240913,5.24358829,4.30624237,4.66514647
3.92313099,5.31802013,4.46353011,4.31941006
3.48558193,4.93260398,4.80032176,3.88988477
3.25362419,4.98979007,4.58402827,3.85104633
3.95939554,3.50443136,3.78153393,4.20118329
3.96332126,4.82277484,4.82860389,3.49252388
3.83946071,4.30842989,3.55671749,3.80436902
3.10239496,4.1553446,4.54408908,4.72485726
3.85525341,3.5388489,3.79185744,4.65750162
3.6056309,3.21580841,5.63881007,4.05664217
3.7346276,7.06252688,4.82545,4.12115616
4.10454821,3.70087232,4.40462955,3.92108656
3.93669171,3.70580369,4.05335695,5.56962171
3.99225609,4.19427303,5.91629609,4.50123761
4.54968502,4.72693519,4.45698474,4.13384735
3.56521951,4.35788817,3.75653611,3.27462411
4.82066667,3.65835043,4.53954277,4.40849684
3.33670103,3.95551263,4.73660686,4.44233752
4.11185255,4.19141278,4.63694138,3.81647436
4.22344283,6.54864494,3.33437729,5.70240845
4.39698866,3.69946602,4.47951182,4.18703828
3.78794633,4.31041119,4.15838292,3.67923982
4.83514057,3.87026022,5.80477276,3.58638314
5.33346223,4.23589272,4.92204322,4.87035911
3.8190464,4.02125317,3.98334609,5.56442811
3.82563891,3.86051471,5.44140344,3.29834375
3.67088479,3.1850874,4.37582926,4.59711613
4.06313944,4.61874223,4.0698253,6.1277413
""",
"""A,B,C,D
4.17676549,4.20438694,5.37930023,5.28065345
4.56487432,4.20352153,4.65947823,4.91702913
4.23195872,5.60480126,4.81917366,5.20263501
4.32911533,6.72854092,4.61673002,6.44584371
4.19408588,7.0514548,4.43857534,6.96614957
4.1812163,4.52004751,3.97978833,6.43779651
5.7473293,4.64043614,4.9059971,6.80759121
4.5374241,6.46324003,5.33227377,6.46701534
4.21536511,4.4552815,5.75777009,4.86391543
4.48101084,5.78950329,4.57085814,5.17923759
6.04681045,4.79758309,4.1952865,6.1728758
5.46552063,4.63449107,4.28353869,4.87026621
4.48629618,6.51827178,4.203819,4.89412447
4.43984297,6.11282125,6.894502,6.84715701
4.14397094,4.83055306,5.9985111,4.78837835
4.28927648,3.75321647,6.36424271,5.97105614
4.32719873,4.98804139,4.84294617,5.15041362
3.74291021,5.03485126,4.39981325,5.0737551
4.37083974,6.40967779,6.29945651,6.26179765
4.01660751,4.81775756,4.97654587,4.81177678
4.31031181,4.30797102,4.1688979,6.40004383
4.04409639,5.52803479,6.48734674,6.01562123
4.54031617,6.14930386,6.49520216,6.59798448
4.18641837,4.39410085,3.92827868,5.03286983
5.97803149,5.99778364,3.687006,6.31879877
4.42781186,5.31853002,4.70187524,6.07479141
4.27689955,4.69421629,6.17176387,4.7287173
4.1051306,6.68309982,6.74282397,5.24480651
4.50068635,4.91790833,7.03860572,4.45611463
5.71175825,4.72518743,4.92552852,4.67658088
4.29926166,5.2799194,5.40104918,6.62274024
4.43058582,4.68180979,5.15660098,6.91486456
4.04697865,4.9412163,6.38226888,6.72733948
5.94982331,4.23416904,4.50780983,6.52171139
4.2589223,5.8799721,6.09626983,5.02828138
6.32438475,5.29562864,5.12749337,5.07732001
5.7772582,4.24277742,4.60552674,4.77632117
5.84618109,6.21070613,6.09915865,4.70193057
4.33363395,5.54211933,4.37678785,4.54972485
4.59531247,5.63590944,5.12265693,6.24753656
4.74126995,4.55990503,3.57677405,4.5825446
4.42109593,4.35174995,5.00524442,5.0721804
4.39766967,4.56591439,5.8746496,6.46184066
3.80449684,6.68137182,5.13692711,4.89478092
4.48568273,4.42972182,4.16220909,6.52830949
4.64668819,6.03012551,6.80019951,6.04284241
4.42417789,4.89054176,6.87234418,6.53616063
4.0106585,6.84232257,4.52678908,6.37804262
5.63824262,4.86098104,4.5628251,5.14590474
3.99138217,6.66952513,4.92578495,6.63491053
4.94090106,6.61863628,4.95154329,6.39524084
4.24307051,4.46219731,4.40088063,6.25667725
4.22895925,4.29641496,7.74814241,4.9580312
4.54062203,6.27628422,5.88584438,5.36057807
5.26072963,6.10075009,4.68645097,4.95882706
4.08688779,5.88427504,4.38624607,5.28480035
4.57722594,5.21705198,4.73693952,6.50063937
4.3223833,5.78265967,5.27263665,6.16063087
3.96266048,5.52845569,5.30552888,4.79097705
4.66542574,5.46662384,5.19530636,6.96348159
5.864178,6.14854801,3.86796328,5.12756097
3.87872428,5.88461758,4.93677577,6.00303687
5.71057241,4.49502934,4.91653692,6.87333797
4.39528909,6.47049968,5.20077582,6.75527111
4.40114783,4.9357883,6.42402792,6.93326447
4.17118645,4.11006735,3.7532309,6.28657577
4.89869746,4.16829198,4.59297133,6.27821284
4.20844138,5.93862344,6.95750464,5.15559919
4.66715631,4.47152537,4.84167368,6.61131151
6.26008361,5.84812159,4.35074381,7.10621779
4.04486592,5.09279548,4.82608258,6.31751065
4.62640554,5.26272877,5.13209318,5.22874396
3.74067987,5.30803737,4.12402184,5.16802541
5.71708382,6.14103145,5.71645599,4.761465
4.22645824,4.87875743,5.93629182,5.24087772
4.57839881,6.15401515,4.74222113,6.52218579
4.00244195,6.1380328,4.23538084,7.10852785
4.11298693,3.80661514,4.5709852,4.99526858
4.43995156,4.36524956,4.055192,6.65628953
4.51626103,6.06029203,4.53644321,6.6550295
"""]
if __name__ == "__main__":
    main()
