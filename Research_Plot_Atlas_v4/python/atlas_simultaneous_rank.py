"""自助法排名与均值分布  /  Bootstrap ranks and mean distributions   ·   simultaneous_rank
各组重抽样均值分布与名次频率联合查看
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_simultaneous_rank.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
  02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
  03  双峰混合   /   mist   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
参考入口  https://github.com/jokergoo/ComplexHeatmap  ·  https://github.com/mjskay/ggdist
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
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "coral",
        "rows": 48,
        "cols": 4,
        "seed": 1653422913,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "thermal",
        "rows": 64,
        "cols": 4,
        "seed": 2072275707,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "mist",
        "rows": 80,
        "cols": 4,
        "seed": 209934957,
    },
]
KEY = "simultaneous_rank"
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
    names=None,
    groups=None,
    reference=None,
    grid=False,
    figsize=(9.25, 4.55),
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
        n, m = D.shape
        B = 3000
        samples = np.column_stack([v[r.integers(n, size=(B, n))].mean(1) for v in D.T])
        ranks = np.argsort(np.argsort(samples, axis=1, kind="stable"), axis=1, kind="stable")
        M = np.column_stack([(ranks == k).mean(0) for k in range(m)])
        b = rowPair(f, a, m, 0.073, 0.465, 0.054)
        a.set_xlim(spanPad(samples, 0.05))
        rowFrame(a, h, m)
        for i, v in enumerate(samples.T):
            bins, edges = np.histogram(v, bins=32)
            x = (edges[:-1] + edges[1:]) / 2
            a.fill_between(
                x,
                i + 1 + 0.31,
                i + 1 + 0.31 - 0.665 * bins / max(bins),
                color=tint(P[i], 0.47),
                edgecolor=P[i],
                lw=1,
            )
            xx = D[:, i].mean()
            a.plot([xx, xx], [i + 1 - 0.334, i + 1 + 0.31], color=tint(P[i], -0.25), lw=1.7)
        chipTable(
            b,
            M,
            np.tile(P[0], (m, 1)),
            [""] * m,
            [str(k + 1) for k in range(m)],
            "%.2f",
            False,
            True,
        )
        panelName(a, "Bootstrap means and observed means")
        panelName(b, "Rank frequencies")
        a.set_xlabel(yl)
        b.set_xlabel("Rank   /   1 = lowest mean")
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def rowPair(f, a, n, left=0.115, width=0.535, space=0.043):
    if n <= 5:
        h = f.get_figheight() * (0.78 if n >= 4 else 0.69)
        f.set_figheight(h)
    base = 0.189 if n <= 5 else 0.148
    top = 0.85 if n <= 5 else 0.885
    a.set_position([left, base, width, top - base])
    cut = left + width + space
    return f.add_axes([cut, base, 0.968 - cut, top - base])


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


def chipTable(ax, values, colors, rows, cols, fmt="%.2f", signed=False, leaders=False, fs=9.65):
    V = np.asarray(values)
    nr, nc = V.shape
    ax.set(
        xlim=(0.5, nc + 0.5),
        ylim=(nr + 0.5, 0.5),
        yticks=np.arange(1, nr + 1),
        yticklabels=rows,
        xticks=np.arange(1, nc + 1),
        xticklabels=cols,
    )
    ax.grid(False)
    ax.tick_params(axis="both", length=0, pad=6)
    for i in range(nr):
        for j in range(nc):
            v = V[i, j]
            bold = leaders and v == V[i].max()
            c = colors[int(v < 0)] if signed else colors[j]
            col = tint(c, 0.96 - 0.54 * min(1, abs(v)))
            ax.add_patch(Rectangle((j + 0.515, i + 0.515), 0.97, 0.97, fc=col, ec="white", lw=0.7))
            if bold:
                ax.add_patch(
                    Rectangle(
                        (j + 0.544, i + 0.544), 0.912, 0.912, fc="none", ec=tint(c, -0.32), lw=1.25
                    )
                )
            centerLabel(ax, j + 1, i + 1, fmt % v, fs, "center", bold)


def centerLabel(ax, x, y, text, sz=9.4, ha="center", bold=False):
    return ax.text(
        x,
        y,
        text,
        va="center",
        ha=ha,
        color="k",
        fontsize=sz,
        fontweight="bold" if bold else "normal",
        zorder=9,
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
4.09989691,4.37229565,4.90812593,4.42210692
3.41226739,4.45916899,5.354469,5.30974621
4.53406957,4.74510277,4.32457721,4.54913357
3.26468614,4.00633538,4.94024725,6.05208124
3.96495354,4.61282232,5.8169051,6.25030608
4.26531557,4.20434561,6.56219206,5.94254083
3.77391686,4.45698022,5.41956958,5.02324998
3.89919329,4.3563118,4.8493711,6.15855635
4.73495837,4.219028,4.03290884,4.82892702
3.75587489,4.26606396,6.647259,5.30576084
3.89974004,4.54130654,5.53143901,4.92740023
3.51088064,4.4613431,6.15987844,5.8629565
3.45209074,4.07377261,5.09017224,5.36985686
4.39881072,4.13092367,5.30787852,5.05516146
3.63271177,4.70130995,5.65247517,5.05957216
3.36123519,4.1255379,4.80533878,5.51916926
4.63206869,4.71250346,4.50866068,5.72201414
3.91324894,4.46280946,5.55312276,5.40629981
3.14994458,5.58556183,4.87455518,4.86974909
3.51962707,4.49342941,6.51285784,5.11098812
3.41303887,4.25254015,5.09091225,5.63318654
3.89865882,4.19104305,5.78410621,6.03966617
4.7276424,5.27174453,4.48971794,5.28935388
3.78542288,4.75494676,4.35096475,5.33764267
4.55025395,4.70772838,5.37273357,5.8165174
4.62537061,4.28998871,3.47526548,5.99852387
4.16809098,4.17051306,4.11265391,5.89261516
4.94977312,4.33437152,5.14350515,6.02385684
3.94785959,4.67394567,4.9608786,5.33257933
3.96359877,4.83941904,5.53986433,6.55725905
4.4600412,5.20061101,4.48625919,6.05214464
3.6745272,4.63404973,4.77439095,5.73133379
2.89342825,5.30185825,5.52269506,6.2602698
4.02255101,3.98042304,4.25028585,5.77049243
3.78163865,4.70338249,4.88098751,5.83034671
4.59288066,4.12098179,4.41963883,5.56886942
4.48947169,4.37996069,6.25119037,6.68828361
3.9860648,3.96156123,5.53448005,5.02232316
4.22073817,5.11586959,4.76248426,6.30738555
2.75358798,3.99697467,5.13177522,5.87643625
3.53760571,4.49895122,4.65388895,6.06441266
3.42903578,4.79491062,6.04312104,5.80727477
3.66018478,4.14171032,4.03210066,6.21029845
3.27407634,4.42326258,4.90864344,4.78406944
3.5890767,4.04944341,4.14434894,5.71727216
3.70001177,4.81592483,5.32610715,5.98754929
4.95967389,4.92123489,4.17191489,6.05971213
4.20400719,5.59216907,3.9961826,6.12209204
""",
"""A,B,C,D
3.81630299,5.496663,4.44592921,4.16929666
3.78052281,4.93743858,3.94874304,3.53421757
4.08460617,3.84404222,4.41722474,4.49764938
4.69994479,4.36945189,4.18465259,4.96392179
4.05151101,3.81319532,3.49682076,3.81433304
3.86225239,3.57902222,4.78274972,5.15306578
4.19431066,3.23078843,3.71136643,3.66694405
3.61773025,5.52781488,4.82754616,4.34677857
3.92239224,4.02052349,4.22864125,4.38201632
4.56202455,2.90464046,3.6469072,4.59360021
3.82609312,4.24669697,3.83061733,4.06337544
4.41476835,5.10266676,4.63697055,4.50735531
3.66050182,3.97038779,5.05852893,4.22912621
3.53276564,4.20235364,4.87872693,4.10634049
3.50007499,3.43379423,4.14632621,6.34973729
3.80322507,3.89897096,4.24948413,4.17536246
3.55842018,4.90756526,4.85422872,3.8673335
3.65297177,2.97132727,4.12434696,3.32541839
4.66087802,4.62798776,4.16734408,4.15412771
3.0835484,3.57692253,5.20602456,4.44441594
4.2800586,3.06768062,4.3514152,4.55714808
3.93347824,4.64920093,4.90220122,4.09688565
3.84959086,4.46225977,3.81432772,4.42774445
3.79704253,3.30840503,4.41172489,5.16858634
4.09955807,3.78656461,4.46412506,4.31939874
3.44653199,4.05285179,4.63260141,5.65409337
3.31561809,4.27178627,4.62902567,5.77181387
3.75702677,4.22067396,4.86221512,6.01432287
4.47453416,4.20744534,4.54188057,3.18860386
4.02345659,3.42354897,4.67380521,7.1730228
3.58317386,3.59541864,4.57515,3.9917856
3.6266169,4.66302335,4.27202609,4.3279131
3.39745474,4.76269715,5.29592043,4.23381961
4.47260247,3.84177338,4.96884369,4.31970485
4.13643153,5.48650789,5.55861579,5.55993626
3.43350573,3.19144676,3.84974685,5.42592746
3.96923159,4.69327666,4.77218436,3.38238111
3.80070368,6.01717747,5.14853781,5.17452668
4.47918112,4.56768211,5.19444748,5.16829948
3.5216647,2.65969139,4.09600571,3.73150869
4.3856183,3.2961275,4.28963316,3.49508434
3.47211099,3.64895203,3.94108683,5.27133652
3.3218829,3.34208982,3.6554484,4.83782148
4.14856215,4.31240935,4.93809465,4.41765146
3.62986683,5.01033421,4.10584157,5.33296374
4.52333523,4.46041706,5.22731605,4.73995713
3.50789527,4.61385922,4.51233204,2.90119752
3.79777583,4.01325833,3.70176536,3.0120063
3.84026827,3.29818078,4.27105997,4.87598788
4.4340067,6.00502316,4.73535173,4.54292773
4.26412014,4.83967867,3.78390311,3.60704845
4.68364217,3.47833533,5.97751497,5.17885804
3.89760657,4.29646032,4.35050146,5.1073014
3.20155757,3.95366617,4.71933538,6.24354976
3.4756678,4.68472212,4.87229861,4.9284195
3.90516214,4.30960853,4.27461175,4.69672402
4.47000598,8.26162012,4.5428138,5.18959759
4.15802249,3.40697092,4.962814,2.94318936
4.45909918,4.30526612,4.44871627,4.06325351
4.11636923,5.063271,3.71871254,4.67583407
3.70952068,4.49526501,3.95071612,3.91104567
3.91428964,3.86918563,4.13125267,5.2225334
3.5109078,3.14733009,3.76952516,3.387125
3.86189375,4.82241679,3.90801711,4.83793743
""",
"""A,B,C,D
3.96474452,5.43994079,4.15121832,6.35911283
4.34900722,5.33777089,4.92807298,6.61236416
4.61839384,4.17342526,4.29487871,5.27720513
5.81856793,6.64288834,4.56899605,4.70220673
5.86849041,4.37986575,5.23350676,5.24807665
5.67445364,6.19585022,4.24469116,6.47240199
4.00522025,4.84153769,3.86352325,5.0764167
4.17537824,6.69698937,4.24815927,5.37976001
6.08098888,4.99926923,4.93342006,5.01878311
4.15436426,4.16209804,3.76362023,5.91424833
4.49970843,4.55600804,5.10487593,6.44486568
3.79777773,4.6649489,4.84978819,6.53319603
6.0477738,4.65950689,5.97334487,5.01697685
3.79487054,5.78004134,5.49239344,4.80565463
6.03639803,4.74202047,4.75783931,5.95807599
4.38471605,5.90341931,5.20190401,5.21078626
5.82448806,4.91032256,4.93044312,6.58561289
5.67995503,4.85821444,3.73727361,5.09501418
4.63134903,4.71750869,5.57916186,6.60943323
3.76919459,4.47115127,4.70285677,5.14898548
5.54026482,3.83750557,6.17473507,6.36472491
4.10215316,4.67042423,4.14851282,6.64166642
3.88876658,4.61070092,5.17882436,6.45531634
4.35136006,6.51050161,4.1955914,5.26098995
4.53551646,4.70068044,6.4871651,6.56091062
4.85209237,5.77682692,4.69000158,5.50770413
4.22625936,5.19444145,5.9530947,6.63193783
4.23099668,4.81480197,4.71213145,6.38320601
4.51063347,6.48557191,4.68736754,5.04818775
4.29754178,4.62397959,5.46409807,5.25488622
6.07721052,4.47824588,4.44262495,4.65688489
6.10304889,4.54962244,4.12105344,6.36492499
4.73289678,4.205252,3.53853,6.45282887
6.37414754,4.80859414,3.99639429,6.49539756
6.07154303,4.92840802,4.21253483,5.15693782
4.12336734,6.18497609,6.02441227,6.25097555
4.1722847,3.7117581,4.80032052,6.65765155
4.09594853,5.13148211,5.39415855,6.88436588
4.28479547,4.5611021,4.82431112,4.81136042
4.20065811,4.43948889,6.26954907,5.15351386
4.70921391,4.04532508,4.99611703,5.09849344
4.67050073,6.46683618,3.88874091,5.00185347
4.16130617,4.48561194,4.77469375,6.28419387
6.01529178,4.85257783,4.01722891,6.15206874
4.49861622,6.5665838,5.82650931,6.21376268
4.54570276,5.22798813,4.38406736,6.67345432
4.05117933,5.9795522,4.25633761,6.84269139
4.53016323,5.88877229,5.29596445,6.53312603
4.44039372,4.98283827,3.93492728,6.16504332
4.32496003,4.63118912,6.50273037,6.43115212
5.79405813,5.98630098,4.93272644,6.91632369
5.71496021,3.89578641,5.07347827,7.27549613
4.572334,4.41259889,5.49596695,4.62736059
4.16005827,4.31428594,6.3059007,6.46273784
4.93549327,6.51605535,4.16619625,6.62815939
4.24547256,6.17425883,4.14956753,6.41125884
5.50038107,4.08979257,4.76212673,6.42817883
4.5256063,4.46227857,5.79471236,6.17617845
4.37332444,4.28783815,4.12935739,4.73090292
3.76631354,5.75825101,4.38468727,6.10348862
4.06749725,4.4472892,5.95395892,6.51103983
5.90846177,3.60977622,5.90492422,6.80549534
5.99375811,6.20910108,4.91180089,6.37438734
4.6517066,5.919246,4.6057234,6.80817077
3.79160247,4.77826655,5.55635095,6.39792606
4.2805892,5.65848563,5.46325737,5.17136153
3.70074793,4.79152259,4.44648357,5.2537604
4.84675808,4.62705878,6.4310756,4.79126808
4.22300449,5.24648811,6.22665374,7.19451583
4.07686121,6.26021219,4.11964907,5.11275772
3.83678877,4.54148612,5.81264092,5.56021107
4.01441355,3.94283294,6.94555143,6.84887144
4.34056592,4.02168264,5.43177597,5.42892135
4.06230633,5.03090193,5.93852142,6.03500672
4.44592311,5.90317163,4.59490752,6.26661023
4.3986736,5.80518266,4.5037876,4.91373589
4.0344775,6.18601397,6.02798408,5.13122016
5.74590713,4.90209449,4.13264693,6.81063009
4.51597919,6.01943225,5.14345408,6.53863074
4.4364571,5.93257821,6.62964417,6.49670388
"""]
if __name__ == "__main__":
    main()
