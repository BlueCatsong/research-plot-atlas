"""山脊图  /  Ridgeline plot   ·   ridgeline
多工况分布变化
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_ridgeline.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
        "palette": "balance",
        "rows": 48,
        "cols": 4,
        "seed": 1752537864,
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
        "seed": 1904003762,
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
        "seed": 108788260,
    },
]
KEY = "ridgeline"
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
4.246729,4.60358024,4.59723772,5.37017381
3.83901812,3.73353435,4.82848228,6.04940561
3.28381175,3.61559673,5.04294886,5.35354461
4.12673588,4.32497099,6.0859747,4.82273165
2.95620847,3.59440514,5.71489052,4.54775713
3.71224925,4.99434893,5.13641645,5.20808006
2.29872752,5.17710125,4.19738095,5.67299938
4.38583973,5.03775297,5.83736989,6.06198027
4.34465633,4.46459243,4.18551734,5.4608014
3.79185239,4.73863347,5.58575128,6.76315383
3.63095868,5.34058913,5.16764485,6.31962381
4.66398907,4.48451047,5.71342531,5.66131086
4.29055304,5.11818382,6.09864537,5.93727435
4.77853855,5.31821733,5.89709213,5.13230562
3.70271498,4.80398757,4.7401363,4.83146191
4.58294095,3.45222809,5.89895357,5.22155776
4.42733828,4.8317899,5.54686251,5.35248499
2.77596759,4.06306849,5.03781671,5.6667541
3.80846574,4.61498399,4.9240793,5.20531551
3.05898765,5.17597139,5.39046017,5.48281332
3.83479959,4.69140903,5.37370838,5.26558735
2.85451446,5.00557138,4.32598123,5.88470239
3.69317204,5.12543739,5.26962054,6.06343974
4.79670443,3.52246353,4.93236551,5.68323393
4.00919129,4.92336591,4.63223071,5.15258046
3.77001197,4.55332542,6.53100199,5.48729021
4.85082351,4.46231839,5.57481737,6.6316468
4.04424879,4.7518433,4.80991195,6.19386164
4.01242684,5.03154465,5.07210895,5.07072769
4.20462111,4.44120104,4.97182387,5.18879352
4.11114961,4.68500901,4.41843213,5.63284755
3.56607851,5.29013039,4.50963733,5.80197685
4.63285769,4.58459714,5.35034846,5.79724332
3.34013378,3.66667857,5.7116855,5.66536677
4.24687566,4.54679269,4.47425919,5.29494926
3.85059818,4.41452607,5.69809684,6.45788595
4.72754911,5.43392034,5.57438563,5.19039569
3.66289652,4.8299103,5.56342815,5.74941728
3.88572663,4.21006975,5.43677812,6.01633106
3.67747356,4.0996457,6.64686983,5.26795915
3.82320207,4.50482758,4.44180917,4.48982882
2.99617829,4.32841991,6.03253122,5.6533113
4.12330698,4.2632456,5.09250273,5.44008269
2.6766211,4.64826561,5.11722592,5.45953399
4.01577412,4.65636124,3.80952868,6.23817981
3.57511948,4.93867006,4.60860805,5.24688875
4.35739485,4.0122451,3.71783895,6.20148967
4.16570031,4.20283095,5.99217648,5.18235596
""",
"""A,B,C,D
4.47582801,4.61127996,5.40181063,4.22515561
4.55164384,5.871998,3.9479926,4.37738276
3.51183015,4.16306054,3.90951461,3.66638656
4.56125556,5.74594249,5.00424343,4.79442485
5.34785874,2.95160645,3.52036676,6.57360531
3.54530591,4.1333473,3.65523354,3.04875329
4.12768002,3.99246851,4.19236986,3.98606206
3.95137704,2.95095076,4.58351785,4.82765702
4.48419829,3.97133734,4.49901098,4.03552142
3.96036272,4.42747037,4.81806277,5.43837147
5.35930988,4.01916905,4.23191462,3.75281744
5.18825058,3.56055523,4.36023927,4.55022372
3.2081873,2.95686773,3.64985136,5.03987131
4.03225555,3.15396074,3.62058242,6.79397091
3.74907079,3.55992164,3.93487638,5.72346437
3.97459722,4.24308607,4.64841964,5.47312753
3.30876552,4.89283838,4.57316963,3.92356495
3.72128015,3.53181087,4.24716676,4.43100287
4.24398967,3.97380861,4.3773129,2.99097336
4.58995867,3.95634714,4.67589292,3.92954769
4.1164178,4.52100675,4.71768948,4.0760992
3.14651361,3.91471775,5.35566738,3.65174938
4.14699609,4.64307292,4.92266283,3.75045404
3.75893247,5.09325069,4.7963636,4.73404435
3.68473585,4.62680144,3.37350475,3.54998612
3.90208722,3.95017276,3.95553522,5.65886864
4.12525314,5.33482302,3.2569685,4.38215753
3.72565952,5.75059858,4.65065336,3.46759145
4.09207149,4.28923574,4.8786226,4.66357626
4.73968257,3.69558349,4.54516674,3.15243542
3.24563843,3.26351303,4.09130545,4.23478727
4.13671874,3.75136471,4.12896103,5.78322917
3.58908288,4.10587954,4.90274194,4.81405994
4.96686207,5.04064356,3.67068165,4.9557088
5.28154944,3.82448244,4.46436343,4.70652736
4.27859717,4.42692625,4.86449354,3.57319582
2.88802561,3.24034147,5.36675476,3.16773848
3.86668447,4.10356756,3.99377322,5.61134827
4.09514286,3.62123058,4.4087332,3.90527286
4.34395014,3.38829131,4.1322286,3.74193508
4.20442409,4.94237112,4.62696438,4.81667722
3.93452037,3.21689143,5.84725021,3.94201444
4.15131258,4.40954371,4.45343125,5.48577752
3.69978319,3.70127534,5.06605058,4.6514213
4.17923377,3.28812845,5.05705033,3.59815842
4.96182572,4.42505987,5.65652116,3.15374813
4.55162996,4.98433806,3.60702946,7.13180723
4.10262767,4.20256239,4.53158631,3.87194719
3.38630278,5.1921725,4.61617935,3.9692091
3.30898983,3.7602264,4.99210754,4.70389432
5.11250229,4.62132696,4.76667883,3.59557359
3.15588844,4.0227685,4.69211393,5.14224583
4.3995575,3.39077614,3.57891448,3.74650474
3.75826984,3.17292461,3.85624937,4.27872692
3.09979374,6.34622587,3.80388102,5.63058982
3.67965696,5.91419107,3.80343589,3.30024615
4.09167063,3.86488115,3.77218469,3.85449931
4.91637535,6.22291744,4.46603618,4.65087298
4.3232022,4.13284121,5.83808981,4.52755413
3.69134817,4.80661038,4.79258492,5.38478743
3.49089631,5.26389724,4.48663657,4.42597485
4.64738078,5.20709365,3.91616969,4.97060503
4.12315593,4.98857467,3.97816777,4.82861043
3.64816878,2.94812063,4.93187077,5.01849601
""",
"""A,B,C,D
4.54925049,6.55590546,6.34383228,4.82324125
4.30325976,5.96711336,4.54668226,5.14639316
4.64668749,4.91084461,6.58157096,6.86856773
5.16007105,6.07628427,4.51005878,4.91178498
5.94197692,3.91980059,5.24551781,4.88933821
4.49500723,5.82746946,5.03458963,5.11197325
5.50047856,6.12131658,7.2257998,6.34293685
4.14282321,6.22952202,4.98845388,6.69142798
4.41545638,4.81595484,4.93578981,4.72488847
4.49908672,4.86567519,4.12289866,5.46814077
5.79266282,4.47580325,4.40948009,6.55776119
3.88854779,5.71778462,3.77396638,6.74304701
4.88696257,6.75712045,4.46230968,4.76151012
4.33157531,5.8543632,4.8317738,6.42532574
4.59749495,5.93644326,5.39933519,6.31877248
4.25033455,6.21122367,6.07373099,6.086687
5.68916152,4.46984426,4.9316841,6.72659861
4.31780288,6.51572406,5.22742,4.96313514
5.95373405,6.82677822,5.87202321,4.83788074
4.1364099,4.58608528,5.16306556,6.45346004
3.85786633,5.89843602,3.64288031,5.39028784
4.72391926,6.14026041,5.9937628,4.98081241
5.53441149,4.01108276,5.17675275,6.52864305
4.97737285,4.44724474,5.37034184,6.53738945
5.67626698,5.82817014,5.89370455,5.12991267
4.031677,6.40522231,5.89805134,4.74563562
5.65203442,4.48742454,3.74241961,4.85297718
5.92490097,6.70509406,6.07685893,5.24440594
3.96936939,5.44447335,4.62354641,5.56145177
5.64235143,4.51667112,5.38484456,5.33858003
4.08912926,4.95113978,4.81625068,6.52354962
4.95072038,4.42309216,6.62460896,6.12417759
4.13363962,6.85782816,3.99696564,6.83795426
4.50386608,5.77100015,4.70914846,5.11834723
4.44168673,6.19332727,4.61927085,6.16995744
4.34736449,5.12201484,4.86518384,4.61051305
4.67973868,6.05276716,5.6289458,5.85938055
5.98900504,5.87736077,4.64496063,6.43384595
4.31644995,4.43144432,5.48235948,6.27022115
4.03071777,6.25392091,4.73827408,4.94831928
4.12407941,5.24656517,6.32272883,4.42486362
4.58100591,4.0644782,5.68856308,4.99895729
4.093682,4.79538481,4.15060257,6.34174062
5.38354863,6.51014712,6.49262515,6.21462323
4.20585881,3.61501838,4.33088877,6.59341186
5.84429156,3.98149777,4.44355326,6.03726462
3.7973398,5.81511058,6.23041531,6.12242194
4.9284208,5.44999186,5.55307225,6.73031409
4.19085592,5.97042612,5.87929492,6.48803773
4.37306808,4.00283123,4.68169874,6.54194685
5.51538708,4.7780805,6.35353994,5.26887267
4.49766957,4.24643146,4.88257724,4.35008246
4.27691922,4.62757052,4.95208189,5.06604454
3.67278172,4.61533027,4.90645767,6.69884697
5.44358549,4.5542423,4.97084002,5.1152972
5.41408036,6.89692247,6.53015825,4.91713221
3.98891333,5.61491582,5.21919646,5.31594162
4.72651184,4.30079285,3.92102885,5.24396713
4.45924804,4.81984756,5.45017049,4.76339281
5.3191521,4.59205524,5.41048349,4.60838801
6.05826174,4.30722731,6.46175674,6.50892921
4.24530693,4.21028976,4.6296583,6.34946101
3.73524571,6.48097437,4.84525437,5.26116988
5.73743971,4.36746763,6.97514399,5.27292556
4.39604367,4.43122582,4.07326289,7.04354324
6.18201876,5.89857452,6.866305,6.15730624
4.27128736,4.06841616,4.65692928,5.10900637
3.98013664,5.64995816,3.8288697,6.59831927
4.48968266,5.87585985,4.78993326,5.29519934
4.17799407,5.76902974,5.54506309,4.96474617
3.72419703,6.219601,5.60950783,6.951009
4.13717328,5.02198672,4.92162772,4.72984354
4.61506107,4.11753347,5.44760423,5.35947296
4.62727163,5.66899447,5.22285857,6.52403196
4.41879021,6.30693233,5.86455414,6.38635963
4.51803704,4.29253685,5.46879388,6.21395907
4.24971816,5.92367551,5.10202431,4.6479277
3.94334761,4.12652237,4.34363306,6.26483007
4.61052828,5.94483638,4.76841285,6.55616633
4.43324551,5.71098307,6.08626064,6.38321978
"""]
if __name__ == "__main__":
    main()
