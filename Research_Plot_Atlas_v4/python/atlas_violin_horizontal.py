"""横向小提琴与区间  /  Horizontal violins   ·   violin_horizontal
横向并置核密度、四分位数及中位数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_violin_horizontal.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html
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
        "palette": "balance",
        "rows": 48,
        "cols": 4,
        "seed": 1792576382,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "tide",
        "rows": 64,
        "cols": 4,
        "seed": 1943132868,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "spectrum",
        "rows": 80,
        "cols": 4,
        "seed": 81193554,
    },
]
KEY = "violin_horizontal"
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
4.05813753,4.63265381,5.17699209,5.54456496
3.68215288,4.79384537,3.85069526,5.45572494
3.76709795,4.26795038,5.53500132,5.55489277
3.34634455,4.68770703,5.62766004,5.38586984
3.17792429,3.85794281,4.00156969,4.56187646
3.7491439,5.18204908,3.85457714,6.22413743
4.39498753,5.28419841,5.89046575,5.39840772
3.87714318,5.80555341,5.66506737,6.23777857
3.59940564,4.08086816,4.99944363,5.35976114
3.11041014,4.22298319,6.78914863,5.81191275
3.84835024,5.01733083,5.84043965,5.35476767
3.72337598,4.32973655,5.10386395,5.55441724
3.68618045,5.19215164,5.97718039,5.03817677
4.46593819,4.29997016,4.92633039,6.11415921
4.26389815,4.16502068,4.89880856,5.15879094
3.57133337,4.12920014,4.26059197,6.13755072
3.5859692,5.38715895,4.7726907,4.50413734
4.01837054,3.9669794,5.25559817,5.38292983
4.40307353,4.65029114,4.8420156,4.73284093
3.90927035,3.88162353,4.11088696,5.61152808
3.59337102,4.76157148,4.45950922,5.55358844
4.37719032,4.38795276,4.81714488,5.66408435
4.32507537,5.17939776,3.89979078,5.60366339
3.57447282,4.54635036,5.82560931,6.02088187
3.95781294,4.33232166,5.2370887,5.65758039
4.69671807,4.5165877,5.13854788,5.74370676
4.21356587,4.05171217,4.8581501,6.22604766
3.4654595,3.69390129,5.62534361,5.23376003
4.41916886,5.27341756,5.69278339,5.63594119
3.8624933,5.12864833,5.13107493,4.78194773
3.79585947,4.727195,4.86983457,6.31287318
4.36690243,4.53675292,4.21478743,5.10450571
4.36662787,4.24195684,5.00033893,5.78778708
4.04175641,5.14581631,4.12913067,5.35797911
3.73449271,3.99295101,4.93693236,4.83078597
3.95975904,4.95888038,6.48310597,4.18819351
3.47217698,4.3036611,4.88170211,5.638293
3.56469263,4.44607199,4.80342521,5.06523459
4.37848627,4.8342775,4.69590403,6.03363887
4.31824543,4.87219619,5.09795722,6.37396895
4.11878143,4.64480241,4.85951172,5.04985358
4.43363958,5.5418899,5.62303961,5.31691184
4.73621675,4.36699701,5.12593313,5.76281499
3.54369581,4.23493762,5.77507485,5.6014149
3.6524643,4.45708258,5.6893531,5.17752277
4.20916996,4.34549243,6.04629121,5.38517009
3.87972762,4.40396113,5.86697997,5.30415845
2.81594678,4.39039212,6.49349021,5.31370998
""",
"""A,B,C,D
3.99213657,3.3117004,5.38073512,4.21402662
3.81489914,8.32334165,3.96684434,3.94313386
4.79457162,3.32963333,4.67825401,3.39094671
3.18975289,4.6583413,4.96658532,5.18453644
4.50842324,3.39296784,3.95351611,3.73273655
3.64125989,4.66881112,4.11966177,5.08348526
4.51652839,3.39378727,4.40660924,4.88298446
5.10966296,3.90850609,4.56771383,4.63564157
4.80218343,5.05778128,5.19138864,3.8961812
4.34137462,5.24938688,4.15676228,3.88400956
3.18230569,4.94297751,4.73851064,3.41769372
3.80336414,5.61118974,4.25448006,3.47610296
3.58811136,3.31021315,4.12732884,6.48981248
3.97226763,4.59036546,4.44342138,4.18176043
5.07539329,2.97779959,4.04445892,4.89840109
3.24128952,4.84588621,4.08391376,3.86891151
4.19111055,4.13244544,4.60755866,4.2154822
4.04110411,3.00572997,4.25716258,3.59474307
4.2816169,3.62826162,4.19327451,4.97355157
3.20452495,6.42893834,4.10318067,3.30167958
5.08520777,4.29095174,4.74083881,4.6915301
3.68294265,3.61317684,4.31679992,5.94566037
3.20113492,5.22438746,4.00388982,4.11712156
3.45110943,3.95783052,4.79024078,5.48804174
3.71028388,3.53949261,5.12853703,4.49868998
3.98276375,4.32840199,4.37377139,4.98651371
3.15331527,8.15448257,4.45739942,5.66739031
3.4156236,3.86401098,4.45542396,5.07240695
4.66353317,5.85568098,5.16441939,5.8994314
4.26021198,6.56832581,4.38575274,4.89312182
5.2683504,4.95767747,3.65345728,3.71296496
4.8753089,3.71422559,3.58352844,5.11726823
4.6327829,4.58086488,4.03385631,4.3418468
4.99635857,5.00064295,4.50365056,5.48399135
3.24969714,4.22322412,3.64276818,5.61792982
4.55015399,5.96954234,4.23856474,4.65505324
3.91508265,3.14637508,3.66899745,6.31217536
4.79212567,3.57280722,3.51540409,4.32488453
3.26972395,3.59340927,4.4989867,5.66978155
4.13873892,3.37318864,4.1621895,5.52550909
3.98279466,3.95946758,4.85364496,6.07105508
3.50988433,4.26896507,4.2177768,5.20890721
4.06153638,3.68921062,5.79003784,4.02592567
4.69924592,5.3077814,3.70964501,4.53078848
4.1681314,4.87011872,4.47423179,4.13187793
5.06661646,4.31357354,4.60436971,4.06152837
3.67747083,4.98639987,4.05204253,4.42850741
3.91195384,3.22198365,4.12722965,4.45975249
3.87573118,5.19064543,5.16016169,4.4770317
4.60297931,4.63554768,4.81380008,4.53841718
3.93495588,3.76480194,4.11915774,4.08920723
3.77979714,3.96716758,4.47312767,4.31276247
3.6184782,4.55350778,4.31368276,3.91303804
4.09676291,4.59697595,4.72772836,5.00346919
3.53807402,4.29890509,4.69197379,4.11308495
4.07770642,3.24351592,3.47262772,3.68917712
3.87278075,4.36568255,4.19958907,5.11167553
4.35407677,9.49546072,4.73728255,4.21332387
3.71055754,3.46138848,3.24756644,4.93530479
3.8139894,4.42375243,3.9637602,5.16998691
3.35583764,4.58362449,4.15266802,4.99095904
4.1685459,5.37617786,3.84201053,4.13858289
4.04001266,4.50025296,3.73401078,4.80840497
4.4518203,3.61673938,4.64947218,5.02653744
""",
"""A,B,C,D
4.36190146,5.80298542,5.66870629,6.55868337
5.8203378,6.22579098,5.14818956,6.51439397
4.51865867,3.75320855,4.18979558,6.24917101
4.64194868,6.03178493,5.51014032,6.49690575
4.04550775,4.6243262,6.38976071,7.22212722
4.28547132,4.88641534,4.62250325,6.51653925
5.7030182,5.73288694,5.51780983,6.55458665
3.93376876,5.87900156,4.94957215,6.68322993
4.71253702,6.75002697,5.99639299,6.90287166
4.32201679,4.11652668,4.41155013,6.47053597
4.10122414,4.45479408,4.73029611,6.60451378
5.99190733,4.20342985,3.9509744,5.09457547
4.1345822,5.72954949,4.85558223,6.49115394
5.77760756,4.90896413,4.734907,5.25690504
4.10854862,3.77073432,5.41169686,5.12087477
3.92215096,5.77509461,6.95794049,6.73834131
4.14920808,4.98487124,4.95139405,6.73833337
4.35307558,5.67852681,4.17848364,5.07708572
6.30497639,6.51855374,4.94262347,5.00585419
4.18603529,5.94124403,6.1333435,6.16835884
4.26086593,3.71024458,3.86874731,5.00605349
4.62927331,5.1176406,6.72874716,6.90206101
4.54812978,4.78780021,4.99630377,6.67442046
6.06786594,4.94119842,5.11243858,6.41534252
4.53361526,5.29833154,4.15517689,4.76797129
4.4240968,5.6166334,4.69537469,6.56124495
4.07550097,4.90433859,5.97893559,4.97205333
5.73675636,4.7539993,4.24590269,6.78333191
4.10580175,4.13787596,4.67918966,6.5426772
4.58311872,4.30395094,5.27133169,6.43020518
4.41070731,6.05327584,4.66514747,6.48109977
5.90638758,4.68283675,6.60255191,6.59952788
5.60206517,6.18147193,3.6310531,6.52059289
4.27417262,4.34352934,4.89647933,6.57771749
5.95008915,4.30523453,4.07835957,4.823243
4.08854116,4.84906077,6.35330596,4.6839614
4.5623103,4.83560321,6.23835325,4.68315505
4.71353776,4.69988325,6.3043828,6.51597281
5.74423557,4.65747478,5.16918157,4.91859695
4.35084894,5.32801917,4.74583064,4.7733834
4.48753971,5.7106191,3.90431389,5.37817995
4.17674882,6.18909991,6.80779475,4.84570925
4.29347583,5.26612724,4.31736174,4.87352976
4.2645308,6.12870412,6.46307907,4.95784572
5.78430094,4.52819455,6.52631327,6.09485553
4.43193333,4.83867658,4.81443583,4.34919308
4.18556823,6.64825632,4.12799878,6.97833112
4.86519737,5.99530545,4.43829648,5.40104261
4.24837244,4.64957316,4.43592696,6.84913608
4.60943986,5.87298188,5.98038955,6.61594273
3.99394564,4.12775905,4.60531907,6.33115069
3.93235951,4.69471289,4.76551926,6.47585289
4.46456298,4.05097824,4.64305977,6.53523174
4.01384232,5.07642345,5.14429059,6.23723274
4.39511884,4.8882219,5.67270571,6.61279384
4.37565732,4.87514753,5.25013624,5.05550636
4.22242288,4.24758913,7.46748675,6.38784851
4.6048795,6.47565674,5.21328158,4.84547913
4.75172006,6.11262936,4.95862833,6.71470664
4.11288206,4.46524272,5.37124092,4.72931251
3.95891209,4.54303471,3.98784147,6.88906063
3.84587626,4.52990335,4.73381306,6.59736872
4.78847345,4.88994789,4.41464666,6.55406732
4.82930225,6.00045071,4.15324257,4.70788203
4.02064714,5.31658809,7.08162703,6.86791899
4.73253587,5.07188034,4.9344873,6.43047436
4.44761841,3.78111358,6.62436449,6.32456736
4.65854435,4.76148252,6.42792502,5.37391962
4.48757997,4.36158805,4.97329907,5.06808231
4.46661688,6.28521309,6.2811642,6.38436721
5.3540647,5.03593027,5.98362172,4.8690254
5.77029793,5.07911537,4.4990778,6.60110845
4.76814391,6.07852174,6.12935912,4.8908623
4.29044372,4.77846569,4.57013823,5.12917968
6.09074687,6.30920312,4.67653343,4.68351174
4.35777646,4.82987166,4.87522104,6.84859253
4.50145106,4.76799283,6.23236493,6.9782054
3.87320484,5.17992715,5.61411224,6.68143846
4.36472458,4.23844848,6.16003293,6.31116271
4.27014002,4.13886933,4.04685447,5.08928048
"""]
if __name__ == "__main__":
    main()
