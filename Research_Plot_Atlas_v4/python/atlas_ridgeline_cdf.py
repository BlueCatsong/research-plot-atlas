"""概率密度与分布函数联图  /  Density and cumulative panels   ·   ridgeline_cdf
对照密度与经验累积概率，区分高峰和长尾
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_ridgeline_cdf.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
        "palette": "thermal",
        "rows": 48,
        "cols": 4,
        "seed": 453130720,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 64,
        "cols": 4,
        "seed": 34302042,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "bloom",
        "rows": 80,
        "cols": 4,
        "seed": 1963743436,
    },
]
KEY = "ridgeline_cdf"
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
4.16720574,4.37937871,5.08395412,5.3700536
3.43075159,4.18022637,7.12634328,5.69856186
3.75056585,4.47093682,5.95694449,4.79870737
3.84774326,4.07300062,4.67892294,5.48213509
3.35909047,3.67306939,3.77576154,6.28074069
3.7541784,4.60280013,5.33997141,6.43402136
4.18110441,4.82190448,4.65783819,4.86926832
3.2361936,4.82545351,5.73382655,4.78525133
4.12968904,3.49514163,4.68939371,4.49602068
3.33043981,4.354994,5.15922156,5.75571445
3.98151387,4.29998666,7.00063704,6.13699539
3.57729247,4.33213178,4.93706151,4.83345911
3.6458393,5.13570734,5.44231905,5.3355161
5.29806736,4.53625416,4.9333185,5.26812112
3.75559238,4.69950325,5.80432727,5.5805515
4.28312268,3.72459295,5.34416875,5.63438553
3.80856792,3.95409475,3.70205435,6.07255619
2.95928314,4.94220496,4.82042018,5.90393366
3.0693378,4.01462432,4.92618108,5.54463845
3.52862674,5.10932495,5.72645728,6.08114149
4.66939298,4.23575927,4.5210822,5.97421505
3.62829733,3.99483164,5.67333722,4.96602217
4.17978789,3.7925333,6.4398127,5.73752262
4.50753614,5.50648224,5.88989036,6.17116619
3.44885868,4.68347859,5.59879692,4.65862355
3.71725463,4.32391506,5.66046283,5.32462837
3.592885,4.05985217,2.88153699,5.22686033
3.34789875,4.17796968,4.53375842,4.78643713
2.91662668,4.75064526,5.13721192,5.81343746
4.12688648,4.54900654,5.31212354,5.25844769
3.27325908,4.26364861,5.53785414,4.45330651
4.62435733,4.17099324,6.95716445,5.52914989
3.46357148,4.54872455,5.7523992,4.97912746
5.00591289,4.7440839,3.10561714,7.35011085
3.5916445,4.50254225,4.78779752,6.34676669
3.35890115,4.33150641,5.38851926,5.59597072
4.38367504,4.51544172,5.03057157,5.92341687
4.97057704,4.018007,5.06029625,6.016311
3.9685042,4.30833013,5.64696326,5.47981587
3.38557976,4.15806671,5.46320852,6.522852
3.51378382,4.41697781,5.336718,6.04127989
4.76174861,4.20917504,3.93060762,5.59915008
3.88744665,4.28638948,4.7128337,5.97565003
5.34226009,4.01805053,6.37678132,5.63545813
3.81054373,4.40884264,4.63291721,4.80097041
3.41455351,4.16678484,5.37223777,6.24324983
3.42271531,4.62455352,5.56972996,4.44000352
3.07638341,4.22084474,6.27525003,5.52178514
""",
"""A,B,C,D
3.4915801,4.05636288,4.81949208,3.83192944
3.44810044,4.95949245,4.34337849,3.48538714
4.04814025,3.53964349,3.88216192,3.82181618
4.40268595,3.42292823,4.82469914,3.77818805
3.67960187,3.24050569,3.90026182,4.88575324
3.32061046,5.17045191,4.02324922,4.65899475
3.24421195,3.92873469,4.69997392,4.92081657
3.53180726,3.92305279,4.28957623,3.97220371
3.54001645,3.82294754,3.71344459,5.06393786
3.53095667,4.20935927,4.50670293,4.63992475
2.98070303,6.12401402,4.90271573,3.83570798
4.30494013,2.88060113,5.26181594,4.6533973
5.27073484,3.33078691,5.17095342,4.37020285
4.27960566,3.93380913,5.55542846,7.74562322
3.86905125,4.07945323,4.62997049,3.90545927
3.14705939,2.68152327,4.49984426,4.52000071
3.37868326,4.57019833,5.46250522,3.68899687
4.12914328,4.15332909,4.6369097,4.1377
3.56295288,4.05849408,5.04399327,5.39957183
3.80437391,4.31348254,4.15032249,4.42278596
3.56451787,6.47506875,3.65973321,4.17099775
4.96673924,5.71045366,3.53938867,3.39846674
3.32407671,4.69204962,4.04632228,3.6722594
3.42823396,3.99544066,4.97949175,4.63510726
3.17082265,3.98291303,4.09020902,3.63435728
4.11452157,3.61074757,5.23786411,3.986687
3.55388671,3.83282387,4.37871995,4.4277176
4.55415333,7.15045109,3.83670117,4.35718318
3.65074468,3.11069756,5.73772759,4.43960388
4.76248627,3.6075334,5.27722988,4.75594182
3.962608,4.11967022,4.33379333,4.64386088
3.96017715,5.24323836,4.84101287,4.47903002
4.48271107,3.66732393,4.94686714,3.64877766
3.23415238,3.01204834,4.76919136,5.74357982
4.15942272,3.80351163,4.34319324,4.46702371
3.88808206,4.43595072,4.52862353,4.06375862
3.86181671,4.36031937,4.50604579,3.95058266
3.92960205,5.08952866,3.67977911,5.04728252
4.3432067,3.89153071,4.35202317,4.83960867
3.47924273,3.68249899,4.12873962,3.78753472
4.1267901,4.11758834,4.19881162,5.8653627
4.27011256,4.11509925,4.93136645,5.07364745
4.25055572,4.07655398,4.34625899,3.60404241
3.87965329,4.84015107,4.04954676,3.80970001
2.97991047,3.93756087,4.68992189,7.18673338
3.94569301,4.50037165,3.91225805,6.68767258
3.40456008,3.90918406,4.07480966,4.86943881
3.79863269,3.45748147,4.0543121,5.14119339
3.43458391,3.52157201,4.1831857,4.94168513
4.10215423,3.4329014,4.66398859,5.52166909
4.02128126,4.4162304,4.35766313,3.37788483
4.84345089,5.45844998,3.48101667,4.68416308
3.98497728,4.33895692,3.86842004,4.89142828
3.64603989,2.98235533,4.04227894,4.93920363
4.22357354,4.27080064,5.04193223,4.72219798
4.09005922,3.90368253,4.36300293,5.50202499
4.63244168,4.21272738,4.12421856,5.19819984
3.91565316,4.69826576,4.38307706,4.43220117
4.38755699,4.62921897,4.83125358,6.66712649
3.04453922,4.11410157,4.52066207,3.55612125
3.71934741,3.36075354,5.13705608,3.80427788
3.78495944,6.33975581,4.11858686,4.81609405
4.60733352,3.76811001,4.05578612,4.65782411
3.62244402,3.21371346,4.60404653,3.78781887
""",
"""A,B,C,D
5.7311641,6.40702541,6.19262624,4.61766834
4.20863374,5.55606501,4.05852254,4.89985668
3.88852027,4.45955348,6.47232613,4.5455856
5.58945267,4.23466797,5.89995999,5.24937507
4.60118241,6.28900246,5.80003764,6.50449332
4.09093091,3.82323385,5.04390057,6.33767299
4.40060685,5.95924498,6.41994279,6.34982399
3.90497373,4.55782689,4.83861411,5.04200492
3.69147092,5.83588593,4.3815052,6.64806725
3.71761867,4.95482533,6.74683238,4.52901932
4.07510404,4.9702311,4.20634491,6.78101356
4.18827454,3.83200987,4.49458046,7.0289739
4.24041108,4.2699341,4.34397552,6.73589014
4.36620519,4.79412336,4.61770619,6.22321753
4.69686309,5.86917852,4.94771503,5.39098631
4.6652745,6.33348735,3.92667668,6.22202325
4.02492334,4.39818731,6.00965952,5.9406597
4.54090025,4.18440262,4.60571887,6.75699847
4.47201267,5.08415252,4.94043129,4.70500934
4.47302859,4.52718146,4.58719166,6.44922039
3.88567915,4.55086912,5.09936739,6.50272119
4.28483391,4.81448205,6.55926603,6.38621762
4.168595,4.41418424,3.63534593,6.21963462
6.00977765,4.63991888,4.68300421,6.47957696
5.80371226,4.82200052,5.6678986,6.6582241
3.93867593,4.20010988,6.85862945,6.74266387
6.09739503,6.97641333,6.64530234,4.974496
4.61913496,3.5144113,3.57096359,6.21396498
4.22145284,4.63231386,6.65266558,6.35428753
4.70089061,4.41960037,4.59018985,6.38437357
4.29224379,4.72196812,6.11429055,5.33829054
4.30101565,3.6966314,6.2246704,5.93910612
4.16208665,5.59805165,6.10208961,6.4512971
6.25862999,4.36963566,5.85035482,6.63170125
5.06013056,4.7751037,3.83789315,6.95125365
3.95235498,4.5056619,6.38090634,6.47117664
4.37238769,4.98552913,5.5362277,6.61597623
4.0574399,4.76107222,4.59565828,6.60589627
4.80023275,5.65126491,6.67306347,4.71209534
4.33086919,5.35176618,6.19462251,6.8195175
4.41527854,4.5977778,5.45590861,5.20744745
3.97287501,5.65894965,4.47818017,4.71599313
4.64819189,4.42659341,6.52758578,5.29913343
4.7440959,6.38987298,4.49357416,4.95485868
4.00216654,4.76311906,3.20624941,6.9123616
4.00451611,6.23404989,5.68800135,6.34290213
5.0037202,4.11733221,4.52928797,6.34367477
4.12491282,5.60691028,5.36854915,6.02152762
5.71967618,6.3971385,7.16415008,6.69381949
4.36065566,6.33543212,5.30761389,5.10304056
4.06600989,4.1849998,5.61897356,6.22404526
4.50920304,5.74244494,4.22496704,5.8161944
4.32807017,4.43712033,7.04208402,6.69934524
5.53963127,5.86129231,4.97038793,6.30259707
4.11249734,6.20074075,5.23442063,5.017558
4.65566205,5.69036759,5.0538261,6.53826694
4.28681014,4.2363009,4.98649625,6.34986401
5.73727925,4.12100696,6.17501392,6.62562804
5.83250851,4.5504405,6.51455592,6.68310237
4.56662545,4.19129732,4.48488981,5.12837677
4.20971413,5.97571958,6.59640516,6.76970927
4.70593725,4.33700692,6.75204213,6.53280554
5.89892986,6.61295532,6.23565135,5.09372715
5.46004805,6.01102955,5.37222699,6.54179562
3.96063393,5.84139264,6.61868475,4.5945154
5.4776481,6.56520512,5.02216072,6.36537854
4.08958998,4.65349293,4.86437118,6.49875797
4.44184724,6.23619446,4.09877228,6.45127444
4.41050393,6.20117959,6.41595678,5.90285153
6.19600243,6.08121737,4.82367649,6.22772051
3.98535805,4.35277069,4.56203415,6.46877314
4.2248898,4.68371555,4.42253252,6.44231092
4.4109784,4.61322224,4.6590721,4.80844821
3.75044435,4.92970707,4.78421506,6.65299289
4.95516073,6.47680437,6.95268604,6.32614541
4.18781313,5.13370058,4.07059227,5.18054132
5.23958042,4.21392788,4.22042783,6.11308681
6.34855123,4.00014345,4.59422163,6.44127035
4.88051063,4.62207352,4.44680692,5.0254673
4.33893254,6.27458533,5.23835816,4.82439892
"""]
if __name__ == "__main__":
    main()
