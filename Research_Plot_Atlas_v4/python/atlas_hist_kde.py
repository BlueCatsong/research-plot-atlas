"""直方图与密度曲线  /  Histogram + KDE   ·   hist_kde
密度形状与样本分布
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_hist_kde.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/examples/  ·  https://python-graph-gallery.com/all-charts/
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
        "seed": 1267118363,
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
        "seed": 1385160865,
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
        "seed": 629723191,
    },
]
KEY = "hist_kde"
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
        q = np.linspace(D.min() - 0.45, D.max() + 0.45, 240)
        if KEY == "histogram":
            histSeries(a, D[:, 0], 14, P[0])
            axes_label(a, yl, "Count")
        elif KEY == "mirrored_hist":
            cuts = np.linspace(D.min(), D.max(), 16)
            for i, z in enumerate(D.T):
                counts = np.histogram(z, bins=cuts)[0]
                a.bar(
                    (cuts[1:] + cuts[:-1]) / 2,
                    counts * (1 - 2 * i),
                    width=np.diff(cuts),
                    color=P[i],
                    ec="white",
                    label=h[i],
                )
            a.axhline(0, c=ink, lw=1)
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{abs(v):g}"))
            legend(a)
            axes_label(a, yl, "Count per bin")
        elif KEY in ("ridgeline", "ridgeline_cdf"):
            if KEY == "ridgeline_cdf":
                a, b = panel(f, 1, 2)
                f.subplots_adjust(wspace=0.32, top=0.86, left=0.078)
            for i, z in enumerate(D.T):
                y = sampleKde(z, q)
                y /= y.max()
                band(a, q, np.full(len(q), i + 1), i + 1 + y * 0.86, P[i], 0.47)
                a.plot(q, i + 1 + y * 0.86, c=P[i], lw=1.5)
                if KEY == "ridgeline_cdf":
                    xx, v = ecdfPoints(z)
                    trace(b, xx, v, i, h[i], False)
            tickText(a, h, True)
            a.grid(False, axis="y")
            axes_label(
                a,
                yl,
                None,
                "a)  Scaled density" if KEY == "ridgeline_cdf" else "Scaled density by group",
            )
            if KEY == "ridgeline_cdf":
                axes_label(b, yl, "Cumulative probability", "b)  Empirical CDF")
        else:
            cuts = np.linspace(D.min(), D.max(), 15)
            for i, z in enumerate(D.T if KEY == "kde" else D.T[:2]):
                if KEY == "hist_kde":
                    histSeries(a, z, cuts, P[i], True, 0.26)
                trace(a, q, sampleKde(z, q), i, h[i], False, lw=1.95)
                if KEY == "rug":
                    a.plot(
                        z,
                        np.full(len(z), -0.034 - i * 0.065),
                        ls="none",
                        marker="|",
                        ms=7,
                        color=P[i],
                        alpha=0.75,
                    )
            legend(a)
            axes_label(a, yl, "Probability density")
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


def sampleKde(x, q):
    x = np.asarray(x).ravel()
    width = max(np.std(x, ddof=1) * len(x) ** (-0.2), 1.0e-10)
    return np.mean(np.exp(-0.5 * ((q[:, None] - x[None, :]) / width) ** 2), axis=1) / (
        np.sqrt(2 * np.pi) * width
    )


def band(ax, x, lo, hi, c, alpha=0.2):
    return ax.fill_between(x, lo, hi, color=c, alpha=alpha, linewidth=0, label="_nolegend_")


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def ecdfPoints(y):
    val, count = np.unique(y, return_counts=True)
    p = np.r_[0, np.cumsum(count) / len(y)]
    return np.repeat(val, 2), np.repeat(p, 2)[1:-1]


def histSeries(ax, y, bins, c, density=False, alpha=0.78, horizontal=False):
    counts, edges = np.histogram(y, bins=bins, density=density)
    q = (edges[1:] + edges[:-1]) * 0.5
    w = np.diff(edges)
    return (ax.barh if horizontal else ax.bar)(
        q, counts, w, color=c, alpha=alpha, edgecolor="white", lw=0.65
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
3.78100484,4.27117514,4.74792011,5.42323581
4.69006936,4.70076489,5.40949649,5.36046172
4.28982636,4.0762125,5.28301114,5.35144135
5.06065741,5.19415653,5.03776838,5.44697468
3.72273193,5.24390793,4.60339616,5.19830924
3.94689284,5.29717993,5.14368188,6.15801605
4.02409446,4.40582075,4.87881305,5.72108397
3.46180997,4.80891577,6.13854178,7.14785859
3.51472445,4.28639494,6.82970374,6.20909971
4.35394847,3.80513957,7.32272958,5.61470397
3.19915964,3.67287887,5.86092487,5.54752373
3.77691298,4.40400878,5.00080194,5.09585946
4.54061163,4.64934059,5.20740251,5.32576368
4.2234963,4.32434419,5.06278097,5.19893796
4.32571456,4.44213257,3.8815121,6.15703497
3.87701732,4.11950496,5.19106016,5.13757087
4.03839857,4.47788001,5.27321399,6.20024378
3.63418229,4.68869062,4.96618446,5.93009922
4.16015274,4.41480298,4.85252299,6.0258793
3.35519663,4.26608437,4.50967539,6.27723137
3.52216525,3.91805844,5.20586021,4.34061858
4.10665077,4.39029668,5.22149004,5.83008187
2.97376618,4.33879155,6.08322569,5.42623712
4.89208089,4.12534549,4.64735751,6.2268863
3.03189702,4.31029308,3.17745159,5.85199841
4.16242458,4.3881492,4.33895739,5.20088982
4.21803677,3.94970519,6.26933152,5.07035607
3.72128965,4.78152677,6.2913316,5.53757302
3.72373967,4.35953914,5.41867663,6.24126062
3.37339625,5.12432985,4.54244742,5.33219278
3.04823508,5.17201243,3.92362256,5.25675254
4.7316736,4.6246915,4.92210158,5.08467009
3.63700136,4.33410124,6.13988662,4.95949022
4.61832638,4.10392273,4.30901257,5.32976509
4.78699707,4.50033308,4.84831194,6.25880581
4.02974504,3.78337347,4.05751998,5.0834522
4.21794514,3.58727383,5.1970582,5.35391364
2.85594418,4.64480251,6.42002974,5.73739231
3.84757187,4.43144298,5.62868701,5.19326065
4.34660229,4.75005643,6.2199031,6.0788399
4.33324971,4.33788866,5.56561512,5.49255444
3.75386568,4.51808145,4.92877984,6.070502
4.72920622,4.53549808,4.20310606,5.15721669
4.08108069,4.86948757,4.84851805,5.96023111
3.39006374,3.98914101,6.12526074,5.19782681
2.31930183,3.81952761,6.7760981,6.71211586
4.1161238,4.87096134,4.80668306,4.48927458
3.8415644,4.08060661,4.38710663,5.94711612
""",
"""A,B,C,D
4.52626217,5.04876641,5.55073745,3.57658095
3.84803577,3.41270821,4.40204368,5.84338056
3.68106869,2.89387003,5.07750246,5.19186093
3.6222082,3.8437639,4.69100493,4.23938311
3.09025149,5.26972857,3.85964566,6.48658227
3.76615528,4.24277267,4.87304265,5.02845053
3.49993417,3.11511621,3.26094201,3.59912166
3.74037973,3.40816696,4.21888045,3.69157918
4.23442428,3.22698164,4.6789336,5.78480199
5.1221146,6.31427053,4.72497461,4.0668609
4.09484127,4.63826432,5.36086561,3.86676173
4.30423521,3.95396139,4.46592313,6.40230416
3.27462955,3.97307636,4.38866641,4.19832389
4.08081451,4.53980297,4.12136168,4.89634546
5.54404806,4.91917186,4.14046199,5.12873947
3.74204161,4.41239728,4.06368504,3.47383968
3.92895013,2.94674473,4.14865976,4.51783022
3.93051318,3.22541499,3.8204739,5.07274249
4.02026506,4.32734265,4.83808402,4.39395924
3.29439764,4.50490792,4.12609635,3.87945853
3.83617312,4.58191954,4.22449771,4.55517686
3.24754991,3.75532319,3.85488641,4.0555895
4.23210914,4.91482478,3.96224852,3.53338196
3.53114948,3.24566842,3.36716588,4.39438126
3.8354053,2.92075605,3.89034746,3.70642478
3.58377125,3.67642128,5.32171749,3.88954556
3.90189018,3.47368302,4.42185078,3.74704244
4.06964103,3.97623851,5.25154118,6.76146567
3.99726386,3.20532378,4.63683708,4.55421831
4.41278792,2.97706997,4.18033085,3.69086787
3.62414913,4.04971242,4.58168352,4.16248307
3.56022656,3.82513228,4.87634457,5.85114822
2.88174445,5.06135883,4.07449688,3.48295868
2.90207098,3.67688686,4.07249991,4.34555148
3.77069588,5.90538395,3.80597814,5.27177313
3.27213461,2.51158242,4.09888084,5.37199427
2.96556697,3.53439691,4.22579152,6.20526377
3.28907247,3.01791607,4.28335315,5.48943948
4.02494,5.35214849,5.36802576,4.04254054
3.25276382,4.51118059,4.22195546,4.47321998
4.03721785,5.28186521,4.71525008,4.89552252
3.54311112,4.49747467,6.09038278,5.03151638
4.38598281,6.31975421,4.73182641,4.73545506
4.02920026,5.17979165,4.00338429,4.48410303
3.80538713,4.27059083,5.46469692,4.47354304
3.57828592,4.66258585,3.68662446,3.62794095
3.2818953,4.94944448,4.84694624,3.44949771
3.49400291,4.07377389,4.01905959,4.01990708
4.5539387,5.55012206,3.61779724,4.06424365
4.7847621,3.85411013,4.51552339,3.95055263
3.60974566,3.64067848,3.97923837,3.94606843
3.58677736,8.40453673,3.78003814,5.24984258
3.43776319,3.25324253,5.20573463,3.9429641
3.43499478,5.49676737,4.04474804,4.8491992
3.56061592,5.68075416,4.20736593,5.89443121
4.3333564,5.59589924,4.22949643,3.99335205
4.59109902,5.42737369,4.75855152,5.75023342
5.42985678,4.44881933,3.59315697,4.83635748
3.83739767,3.93807698,4.16564613,4.47038903
3.4701062,4.70417176,3.62688437,4.19280647
4.40237461,2.71649294,4.78599412,5.09997083
3.33755024,5.02080374,5.17596722,5.64543564
3.70695332,4.33033576,4.84227726,5.5622386
4.14794452,3.59762959,3.20162103,5.40078097
""",
"""A,B,C,D
5.59607581,4.56871119,6.21605662,6.55755019
4.43860786,5.54586486,4.82771466,6.6151106
4.35010968,6.29982796,5.41929581,5.09769983
4.59864763,4.84441379,4.44777117,6.34083411
4.27408396,4.13256128,4.59719207,6.62362294
6.36245263,4.50268924,7.14844155,6.45045881
4.08657932,4.79392992,5.04454598,6.70913016
4.07410692,4.97227082,4.13716662,6.69393865
4.38169433,4.27540812,7.0971875,4.90263078
4.25959796,6.52880638,5.59616997,5.01982125
3.84082266,4.67939246,5.71766833,6.62570988
4.43965038,5.99429653,4.92375939,6.47897468
4.67223518,5.43139342,5.97318101,6.76981798
4.46044771,5.05065488,6.50941158,6.68613628
3.89573104,4.34914992,6.22760564,4.71210928
3.98422521,3.88133858,5.48232139,5.1753556
4.29134823,4.82640311,4.58571731,6.69540855
4.22065866,5.61072484,5.66066995,5.15180152
4.97813125,5.29712709,4.84659919,4.40448373
3.64892779,5.79523168,4.42128923,6.42864576
4.77323912,5.29533895,4.29822242,5.11014341
4.03531437,6.12373,4.16222146,5.08469253
4.13682414,4.03038533,5.66703645,6.32681353
6.06911988,4.56988048,6.27009532,6.46185234
6.17172848,6.59346856,5.3092782,6.77286029
4.20655657,4.54408885,6.01104263,6.72781045
4.24765958,4.84435655,5.66284026,6.83575033
5.55963468,5.83152013,5.11069737,6.52377348
5.87740664,5.73467085,7.23633557,6.52726235
5.92026195,5.06577252,6.56261828,4.81963096
4.52001565,4.55700017,6.42613555,6.45951675
4.32350037,4.7624514,4.37010764,4.57141896
4.5202822,4.29480475,5.8084763,6.73503458
4.37037512,4.4980737,5.11135543,6.25431352
3.99671305,4.51506558,6.20027291,6.81941826
5.92617351,3.99262698,5.23372273,5.74212084
5.84086364,6.56128811,5.61004885,6.55240721
4.20897809,4.99090139,4.37368366,6.48984539
4.14558343,6.29333186,5.78186869,5.0715929
5.51564119,6.40814508,4.80172676,6.89368108
4.3740314,4.65866903,5.36430854,6.41958202
3.76717845,5.15445866,5.75046899,4.83357202
4.11685697,4.71770832,4.85389913,6.40526148
4.28119985,5.72522462,5.44886407,6.36812059
4.40014171,4.74063687,6.05308191,5.05116006
3.54065556,3.98249635,4.33817791,5.15831974
4.28408458,4.2475788,5.42582734,6.39248116
4.30059763,4.7536179,4.03293836,6.55296931
5.84838001,4.35167048,4.75706341,6.72815173
4.51999344,4.78021332,5.91809342,6.36437642
4.04583195,5.29588831,7.05646778,6.83973679
5.663656,4.41100734,6.51279617,5.11618698
4.00923913,4.77465731,4.83096162,6.73276346
4.43465393,5.85338915,4.34320595,6.27537099
4.095752,5.31932982,5.04147447,6.66229598
3.8630526,4.2886622,4.6371477,6.68538732
5.75774067,5.87680826,4.30551602,6.74937061
3.83994525,5.54803271,4.2217498,6.80699645
4.33979076,5.96285214,4.6361888,4.85775166
4.55406297,4.56757457,6.09025305,4.96448083
3.86490109,5.49703818,4.24607011,6.84495008
4.28976637,4.17607325,6.8430717,6.42014254
3.92899833,4.22518124,6.35789688,4.80050699
5.62556347,4.12011779,6.23397942,5.17648983
5.86645114,5.64295455,6.20058455,6.47869916
4.43752659,4.13760737,4.84220115,6.6538363
4.49180037,5.65241714,4.85379049,5.04835021
4.38177906,3.83505143,4.76030153,6.55492219
4.2829877,5.98700614,6.01558824,5.24019713
3.91739507,6.11524124,4.87728562,4.67702711
3.82252574,5.98579122,4.2760986,6.58718465
4.31386776,4.59979922,4.92295326,6.39699647
4.61701644,4.41997874,4.73831515,6.36189824
4.29622103,4.15916585,5.02294434,7.01796676
4.08013362,5.61881398,4.48801391,5.28408757
4.48945817,6.15613947,4.51615481,6.65703013
4.55246896,6.05595061,5.54211301,6.52517691
4.15988012,6.53710719,5.73158666,5.47724791
4.22714276,6.35556882,4.46233544,6.38791586
4.32758503,4.23023898,4.99193666,6.58443109
"""]
if __name__ == "__main__":
    main()
