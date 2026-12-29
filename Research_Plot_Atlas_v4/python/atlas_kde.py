"""核密度图  /  Kernel density plot   ·   kde
连续分布估计
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_kde.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/examples/  ·  https://matplotlib.org/stable/gallery/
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
        "seed": 1371784791,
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
        "seed": 1221236717,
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
        "seed": 1070442363,
    },
]
KEY = "kde"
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
3.50583595,5.31970787,6.23510441,4.7415243
3.74535216,3.96803137,4.47291734,5.41184096
3.8396478,4.51112025,5.97118538,5.53561847
3.89650765,4.01137366,5.9277876,5.07908761
3.71471705,3.81271625,5.79393666,6.53878248
3.76457812,4.71227569,6.09080199,5.22439746
3.42912012,4.5957659,4.56574845,5.50031799
3.72091404,4.81648829,6.12690574,5.79111705
3.46105957,5.36727576,4.87453098,6.11048831
3.804089,4.42361173,4.6378044,6.22855214
4.92102623,4.78147821,4.60700474,5.8149527
3.51025588,4.42632337,5.32333373,5.79565754
3.78821084,4.35565277,5.78514433,5.01193767
4.19963843,4.14853822,5.21234242,4.89104646
4.19993167,4.49297745,5.13786139,4.92625434
3.34099997,4.56949068,4.04675691,5.72386088
4.45690178,5.00169967,5.81624959,6.40499536
4.31616098,4.64733399,5.83976813,6.14358123
3.44339147,4.02431757,5.73178794,5.80635282
3.45898671,3.69618679,4.93776227,6.05461976
3.67092843,4.28581063,5.70695401,5.55516909
3.62103412,3.8928174,4.18636106,5.25098139
3.88277341,3.79934441,5.90521193,5.00280373
4.29217374,5.18874083,5.41541456,4.61273187
3.77659976,4.53693831,4.40631542,5.82778984
3.55689176,4.67512397,4.92257646,5.23701577
3.50906214,4.58020037,4.43935671,5.1666071
4.01820658,4.73068801,5.96135515,5.93442255
3.36638119,4.89224447,5.96481082,5.24859242
3.67680415,4.88423372,5.72266888,5.70765913
4.94344068,3.80813233,4.48491555,5.69427767
3.35544794,4.31956584,5.26255335,5.20840293
3.05446485,5.15750082,5.3001451,5.4120019
3.65812263,4.63357205,5.02494443,5.52342457
3.04269341,5.0527575,6.10747919,5.14068426
3.79281782,5.63468173,5.58619276,6.4396259
4.3864296,4.96414741,5.14117732,6.1234165
3.36791221,4.73940997,5.47535585,5.03770298
3.23723122,4.10239342,3.85353698,4.42925748
4.83896332,4.42297024,5.63180001,5.1691622
3.37515308,4.04383876,5.08458661,6.39235859
3.87737025,4.98181437,3.68928727,5.0835404
3.41855185,4.77202669,6.06544346,5.70431094
4.61589607,4.94685746,5.90881969,5.76092859
3.61523784,4.24178286,5.0278251,5.31995718
3.93654738,4.55254272,5.32792059,6.00564018
4.99971943,4.14620401,5.13058296,5.68645283
3.43170253,4.31554069,4.29114263,5.42839506
""",
"""A,B,C,D
4.0660758,4.19462936,4.69668015,4.3675751
3.82778791,4.3651161,5.16876597,4.35017902
4.32734322,4.61357797,4.01165187,5.04428983
3.79273877,4.87711582,4.46878149,5.40930332
4.14581218,2.91163816,5.14579111,3.3144662
4.82508756,3.27733671,4.02838985,3.30875079
3.2929484,4.9545333,5.03256925,5.97576511
4.31212721,3.84936585,3.96437022,4.60202799
4.11018139,3.62646729,4.75688673,4.42442619
4.13282763,5.78716014,4.56901508,3.48519177
3.26904251,5.58029646,3.91140742,3.34754452
4.66099849,4.3037034,4.57261518,5.02334622
4.26901484,5.10208374,5.07256718,5.13961372
4.29150475,4.00906525,5.04272831,3.41846425
3.18262947,3.55619299,4.50204298,4.21575035
4.07501578,4.71118742,5.08159641,4.01938797
5.31891022,4.00757874,4.52898254,5.90288681
4.51308843,3.67385068,4.68502011,6.0596809
4.06185393,4.24671177,4.57952006,5.49151823
3.6894922,4.48977633,5.57920524,4.1649579
3.50833884,3.66057929,4.3129974,5.57993709
3.67861283,4.65917272,3.36680584,5.06429042
4.3879931,5.58228236,3.45719296,6.4734619
4.57678932,3.59309633,4.09347967,3.97005961
3.79564069,3.88617312,4.45606962,3.2619736
4.12213541,4.17069318,3.7435638,4.16487344
3.78764396,3.31898824,4.89535508,4.13860077
3.71490344,5.78239031,4.8862206,5.19832009
4.86219669,4.42715698,4.97175937,4.28737222
4.13209424,4.29144956,4.39720232,3.99824667
4.03168915,4.41111359,4.46472601,4.17324168
3.57928428,3.59427681,4.12107237,3.95369029
4.02726228,4.59412198,4.56748642,5.42717806
3.64947501,4.2664411,3.83547774,5.199929
3.50081561,5.0027948,4.16336683,3.73947497
3.38250239,3.76455212,3.77474339,6.17926571
4.38890396,5.02702436,3.82556313,4.24787798
3.65498116,3.71650462,4.44892499,4.4744995
3.81753706,5.17223761,5.51488755,5.69540825
4.07205642,5.03965388,3.64264816,4.92536773
3.82105275,3.63841099,4.23823718,4.75399368
3.90391446,4.90168229,5.38631105,4.46118305
3.85202497,2.91712051,4.03387382,3.69507222
3.11836959,3.71801886,4.61873979,5.26558931
3.96805634,3.58881775,5.01925039,5.00233168
4.3281831,4.9540705,4.73887762,5.06114029
3.44645048,5.51468349,4.67183529,4.33175193
4.37983103,4.80510156,4.07583421,5.1442915
3.54833359,3.6106102,3.25089471,4.62496086
4.5029185,3.63431025,4.82631231,5.00560679
3.48062868,3.42425102,5.45360558,3.70490801
3.2474704,6.25984359,4.19059529,4.02777536
4.40229455,6.20028602,5.22306014,6.64597394
3.67594574,4.10163111,4.62706247,4.79157405
3.5254284,5.4389503,3.88325243,4.33993022
3.32410226,3.94358757,4.45703809,3.65442591
3.85050651,3.49784416,3.91627835,4.91069806
3.11989424,4.08257575,3.63444957,5.0276309
4.12497677,2.99690937,3.68461246,5.29390772
4.47067853,5.8342583,4.0870615,3.86525288
3.56458497,3.95690296,5.9868192,4.20703941
4.01037359,6.41176177,4.32167127,4.36342096
3.99392083,4.39491453,4.13069023,3.59618763
3.106969,3.42036289,4.3965538,4.9724237
""",
"""A,B,C,D
4.2938289,6.01542413,5.35470585,6.83454096
3.86972437,4.04076414,4.0713859,5.25651288
4.27165867,5.88165013,6.94097205,4.96592291
4.1736441,5.78607936,5.09788224,4.94983737
3.99740623,6.16444418,5.684077,4.94213728
3.93772337,6.29480594,4.74795741,6.3281158
4.36968728,5.98379391,4.1593497,6.85010526
4.13407507,4.23354587,6.26925822,6.39200833
4.6426335,4.78388949,3.95663814,6.64509906
3.39954494,4.68885319,6.07828627,6.56542218
4.4689369,5.81030124,5.04460614,6.11608653
5.62019737,6.30495214,7.09633199,4.73077177
4.00968505,5.03160421,4.95632225,4.86577476
4.10346277,4.08893642,4.69019653,6.05305412
4.31676493,3.7783965,4.69830498,4.82469991
6.01454157,6.52428426,4.09764365,5.50476918
4.88816251,5.82961507,5.97383717,6.26298705
4.34867436,5.44570081,6.8196538,4.63430568
6.01161311,4.94238709,6.111614,6.42536704
4.41303537,5.87047779,4.42279445,6.80315521
3.75772959,4.37505348,4.46674139,5.29029819
5.74197206,6.19584067,4.48273456,5.38859702
6.0638311,4.09121483,4.16055216,5.26829051
4.3789477,4.63744737,4.51143369,5.32766347
5.51135642,6.27217198,4.5399821,5.39510303
4.41588132,4.24330047,4.79907884,6.71050234
4.36506205,6.25634106,4.51337079,6.39092232
4.49124571,4.39538691,3.92836329,4.8905695
3.97423844,6.77933847,6.43943959,6.50020373
5.44875234,5.54242154,5.15230912,6.59679711
4.34338516,6.02272742,6.26190569,6.45936014
6.03805826,5.87022395,4.4733306,4.97486331
3.73867288,5.11392877,4.24126492,6.41541968
5.63577568,6.52720376,6.92588248,6.5895962
4.48562253,4.33541068,6.09585218,4.96551081
6.33403239,6.04704009,4.88383771,6.47343695
4.36701584,4.24973337,6.28190681,6.313264
5.66445213,5.59487808,6.67738303,4.96240331
3.97214296,5.00178494,5.09384136,5.42220873
4.27474994,5.08290918,4.6547603,4.48160924
4.48003029,4.50035849,5.05616006,5.28061237
5.2916154,5.74751886,4.33772802,6.66149811
4.33600278,5.04879188,4.72941951,6.89969412
4.21890891,5.82530217,5.99947165,6.78718257
4.58849831,4.47036697,6.53200171,6.46803681
4.51011318,4.55079352,6.61610373,6.58091318
4.14634558,5.61470186,6.84775598,5.04088869
4.32145021,4.52590653,4.07410505,6.25310765
4.13681822,6.56174392,5.28699655,6.41788877
3.9836283,5.13500977,4.23134478,6.66695422
5.71754671,4.80671355,5.97803515,5.38392185
4.4645979,6.71284924,5.03873536,6.57472498
5.90644392,5.51845354,6.12889596,5.09185108
4.30775197,6.37930367,4.17287546,6.66319385
4.08442468,4.41750263,4.17378253,7.12358091
5.52775992,6.22753609,6.39896153,5.96886495
6.41873121,6.10334175,6.14081403,6.48705035
4.52567851,6.6492482,4.31370566,5.26183912
5.42520966,6.13397386,5.20358715,6.32849692
4.69751276,6.13051286,6.31448078,6.53013328
5.93597717,5.73766125,4.71681301,6.36064334
4.31258586,3.72861143,4.21336049,6.25259214
4.61016074,6.36817229,5.04088601,6.28610982
4.5746637,4.06471298,5.3275689,6.49226822
6.01675411,6.15300859,5.18623013,6.70436069
4.01530192,4.66711242,5.23978484,6.53039051
5.75739129,5.96140547,5.39151561,4.72049715
4.28658496,4.39569124,4.46282542,6.36652322
4.16490805,5.24780496,3.97105934,6.39543052
4.0968638,6.97665487,5.99316595,5.45392181
5.64637207,6.26750226,6.68690611,6.57798423
5.42465391,4.74994565,4.88107525,6.08091806
4.53431888,5.1441232,4.12741284,6.70746301
4.39871104,4.33049647,5.87837852,4.94667703
4.69501921,6.49883063,6.0279046,6.94027303
5.58605012,5.95016793,5.96521215,4.95377356
4.12385858,4.35017954,5.08311935,6.49210046
4.29498235,5.09417239,5.07257349,5.06065795
4.57857209,4.66934802,6.05669117,5.43149936
4.59299612,4.67785681,6.20543188,5.28415623
"""]
if __name__ == "__main__":
    main()
