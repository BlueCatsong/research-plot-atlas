"""组均值区间与试验分布  /  Means with confidence limits and raw trials   ·   mean_ci_raw
并排展示各组实测值、分布与样本均值的双侧 95% t 置信区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_mean_ci_raw.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/RainCloudPlots/RainCloudPlots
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
        "palette": "prism",
        "rows": 48,
        "cols": 4,
        "seed": 1176871673,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "ember",
        "rows": 64,
        "cols": 4,
        "seed": 1596781379,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "mineral",
        "rows": 80,
        "cols": 4,
        "seed": 673956821,
    },
]
KEY = "mean_ci_raw"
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
    figsize=(8.95, 4.8),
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
        ci = KEY == "mean_ci_raw"
        if n < 2:
            raise ValueError("At least two trials per group")
        mu = D.mean(0)
        e = intervalWidth(D) if ci else D.std(0, ddof=1)
        a.set_position([0.102, 0.158, 0.432, 0.71])
        b = f.add_axes([0.632, 0.158, 0.333, 0.71])
        a.set(
            xlim=(0.45, m + 0.55),
            ylim=spanPad(D, 0.092),
            xticks=np.arange(1, m + 1),
            xticklabels=h,
        )
        if m > 6 or max(map(len, h)) > 5:
            a.tick_params(axis="x", rotation=30)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#d7dfe7", lw=0.62)
        b.set_xlim(spanPad(np.r_[mu - e, mu + e], 0.18))
        rowFrame(b, h, m)
        for j, v in enumerate(D.T):
            i = j + 1
            c = P[j]
            edge = tint(c, -0.2)
            if np.ptp(v) > 0:
                q = np.linspace(v.min(), v.max(), 185)
                den = sampleKde(v, q)
                bound = i + 0.085 + 0.32 * den / max(den)
                a.fill_betweenx(q, i + 0.085, bound, fc=tint(c, 0.63), lw=0)
                a.plot(bound, q, color=edge, lw=1.17)
            a.scatter(
                i - 0.153 + swarm(v, 0.167), v, s=15, fc=tint(c, 0.36), ec=edge, lw=0.46, zorder=3
            )
            a.plot([i - 0.34, i + 0.17], [mu[j]] * 2, c=edge, lw=1.66, zorder=4)
            b.errorbar(
                mu[j],
                i + 0.074,
                xerr=e[j],
                fmt="D",
                mfc=c,
                mec=edge,
                ecolor=edge,
                lw=1.94,
                ms=6.5,
                capsize=5,
            )
            if m <= 6:
                label = (
                    f"{mu[j]:.2f}   [{mu[j]-e[j]:.2f}, {mu[j]+e[j]:.2f}]"
                    if ci
                    else f"{mu[j]:.2f} ± {e[j]:.2f}"
                )
                centerLabel(b, np.mean(b.get_xlim()), i - 0.237, label, 9.25)
        panelName(a, f"All observations   /   n = {n} per group")
        panelName(b, "Mean and 95% CI" if ci else "Mean ± 1 SD")
        axes_label(a, xl, yl)
        b.set_xlabel(yl)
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


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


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


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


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


def intervalWidth(D):
    n = D.shape[0]
    if n < 2:
        raise ValueError("At least two independent observations per group.")
    return tcrit(n) * D.std(axis=0, ddof=1) / np.sqrt(n)


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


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
4.06458649,4.70359501,4.79982279,5.63628449
3.22053775,4.2482913,4.79859853,5.89573742
4.12174026,4.83590052,5.87144805,6.4763957
4.22025124,3.05519267,5.60778981,6.11270399
3.44892939,4.33139312,5.58669591,6.15638017
3.88042765,3.90377994,5.06157454,5.45401827
4.53543044,4.35451314,5.98233272,5.60153441
4.75723265,4.13550465,5.70067597,5.87068532
3.24912024,4.19289012,4.89611363,5.32934063
4.03327427,4.81746135,5.3159398,5.5605319
3.44611351,4.38338438,5.33657893,5.77344656
3.51034543,4.53972956,5.09730731,5.5768309
3.05679234,4.66208359,4.96741833,4.97017521
3.7886308,4.54071107,4.99644727,4.85580998
3.59005898,4.54668019,5.92270053,5.13850586
3.82370177,4.16912455,3.93204412,5.84935447
3.38491644,4.54035765,6.23078693,5.22406517
4.23359292,4.53673778,5.12430169,5.22561335
3.25744104,3.97556461,5.99491128,5.29969632
4.41852664,3.53117529,3.85300283,5.21619206
3.87313817,4.1732895,6.74700478,5.97021268
3.81983597,4.50786948,4.17012575,5.40174787
4.57807976,3.80970615,6.44857052,5.18298034
3.37527643,4.16414611,7.14241508,5.19753871
3.52341867,4.02273072,5.55480806,5.71347367
4.4805951,5.23740961,3.67883636,5.8373976
3.98571831,4.16723568,5.80339044,5.21988557
3.62368876,4.96082621,6.4272938,6.18503902
4.23679443,4.82545951,5.27493674,6.40286183
4.36295501,4.53920252,3.99855777,5.50191004
3.81210557,4.4645218,4.24496845,5.78061263
4.16606722,4.24167348,5.31510189,5.97969671
3.86996532,4.61252809,5.1461976,5.89547387
3.9286178,4.62757573,4.82520852,6.11082768
3.18059295,4.29953735,4.23009628,6.11942491
3.50900168,4.38297749,6.01393931,5.52536955
3.1539401,3.95174887,5.86499809,5.48890402
4.10257892,3.2529677,5.21917871,4.97041964
5.16837486,4.43200505,4.16618557,4.76860602
3.87592892,4.71045163,6.19220269,6.77362393
3.76204976,3.89417891,6.05653474,5.61887923
4.53358892,4.41680233,6.4671133,6.15765686
4.92596051,4.47551257,5.03265678,5.34268351
4.64777799,4.75961542,4.61382949,6.01271577
3.74766913,5.29422167,4.6035204,5.83650428
4.27814403,4.74087502,5.29092521,5.91560984
3.4317358,4.74111428,4.14316651,5.39607955
4.61509731,3.80109257,4.87647417,5.15487592
""",
"""A,B,C,D
3.74767297,3.39277179,4.49392832,3.60626838
3.29556692,6.30754087,4.55457368,4.53544194
4.22765177,3.64718567,3.56640529,4.31297116
3.97155253,4.2506044,4.68228155,3.60383176
3.28277743,4.18087237,4.61120486,4.36810732
4.8061032,4.05205841,5.66187219,4.03767941
3.15260574,5.64107863,5.33981301,3.70860777
3.84495535,5.82230282,4.40061049,4.93174515
3.96965197,3.65293677,4.61084709,4.32554398
3.33393072,4.20547141,4.80308389,3.99577656
3.89596802,2.91272278,3.71585678,5.9296759
3.64191393,6.06748126,4.69768953,4.9685812
4.74923362,5.37244924,3.78204566,4.57513022
3.46727456,4.94169049,4.33424318,3.20382373
4.10322498,4.40118104,4.50185883,5.81716195
4.26500138,3.30860313,3.85344279,4.45919745
4.02066548,3.73266958,4.62048598,3.55296984
3.43877107,4.95115323,3.88963768,4.31614272
4.96179711,5.09280095,5.52676738,4.21889688
4.43114036,4.28089203,4.63947053,4.47245003
4.05862792,3.39901439,4.99639013,4.28331975
3.02970267,3.5650007,3.81466101,4.3881167
4.03382873,3.87148629,4.71506461,6.56514654
4.55052995,3.27092667,4.4241051,5.00358542
4.6885741,3.75546942,3.99527004,4.48558688
4.31999353,3.50303703,3.7840553,5.49604732
4.52113067,3.97097494,4.67890116,4.31046932
4.31660352,4.03225148,5.13491321,3.15090221
3.76815039,3.5307455,3.41825683,5.30939472
3.85432491,5.6591632,3.70910846,5.1209442
3.763568,6.06752248,4.00883217,3.98125246
3.28952364,4.82837884,5.66422554,4.11494973
3.2357806,4.07697594,5.14784802,3.59797079
3.6563066,3.46882903,4.10270445,4.09987964
3.67646941,4.66033179,4.29084851,4.27347714
4.27640525,3.79360771,4.43444536,4.7891348
4.1436573,3.53121727,4.02483134,4.93312543
3.45250316,4.35543986,4.73161825,4.50955055
3.4676556,4.76529129,4.43960565,5.71593174
4.1143055,4.23266791,4.09146674,4.00082394
3.70541965,3.66690226,4.30154896,3.76470208
3.26215961,4.09544284,3.68110676,3.47560854
3.36157109,3.99490375,3.70248867,6.36825883
4.20137983,5.25537224,4.25255567,4.23154969
3.50370656,3.91759086,4.16025094,4.06409654
4.34120642,3.6815442,3.91309288,4.40821233
3.86182887,4.57063897,4.7970939,3.47884782
3.0161811,3.74308975,4.61133046,3.78427684
3.17570655,5.37979794,3.97329954,5.78265543
3.50429748,4.71371064,4.68374452,5.46865238
3.89087952,3.8280529,4.358274,4.76814427
4.2611948,4.06541872,3.93442433,4.81126159
3.24234674,3.45898312,4.41293599,2.91575095
3.28531304,5.24349134,4.02150092,5.34671227
3.50689169,4.67290269,3.27363932,3.89901848
3.81808215,4.87138461,4.31778366,4.20860707
4.37821106,5.47104776,3.4636811,4.49156519
4.25321724,5.65677551,3.58308771,4.4076545
3.11515503,4.92374343,4.94802409,4.87368975
4.12184035,3.26016097,4.11126675,5.22252586
3.54058901,5.17692193,3.96251451,4.60623937
2.98276246,4.33533054,4.69912188,3.75601329
4.43708657,4.32983265,4.71039325,4.58583061
4.13562321,3.27549434,4.32759013,6.67810971
""",
"""A,B,C,D
5.2745485,3.9394069,4.69643836,5.20180706
3.76502845,4.06660398,5.16216833,6.09220546
5.45213919,6.94517028,5.34815665,5.41645288
4.46668182,4.799331,3.56669109,6.36757586
3.97968849,4.27225847,5.27749003,6.86757678
4.15222325,5.47288125,4.91628598,6.18368247
4.01087574,4.31725441,4.6897339,6.32939821
5.06911333,5.3953694,4.923178,6.11715014
3.99338882,4.64428604,6.13215425,6.30606383
5.90435868,6.04455122,5.70692788,6.85267674
4.41836388,5.06647639,3.47020654,6.63283988
4.01386567,4.79586997,4.91286027,6.80938088
4.61183881,5.64047101,4.92026125,6.54093419
4.40273491,5.85660742,5.10652647,6.85627851
5.69821963,5.81338107,5.37888359,6.11699927
3.99180347,4.97950192,6.12445647,6.39981015
4.42809705,3.86445459,4.79483888,6.7326558
4.83127515,6.20357214,6.73583616,6.90489086
4.06363081,6.17296538,4.37545709,6.69885842
4.01904152,5.77210804,4.94548856,5.14558796
4.0014573,5.96706401,6.27324342,4.77858389
4.60141596,4.93725455,4.87888681,6.73732559
4.25863778,6.83137192,4.88770164,6.38108502
3.9767037,4.59231946,4.30218629,6.56245614
4.46077727,5.67338951,6.48293567,6.57590349
4.33196532,4.21712684,5.01790322,6.35794846
4.47239258,4.59985417,5.37008395,6.43768931
4.64749184,5.22832324,4.03567987,6.56862985
4.52240064,4.87496535,4.55973328,6.13846748
4.0965807,3.54686194,5.41046248,4.85638392
4.17802045,4.54730715,4.46429524,6.09374027
4.29459883,6.6294303,4.989254,4.8063372
3.80630101,6.95967017,5.31971071,5.10172568
4.23862204,6.52803523,4.75164446,4.76511259
4.23337387,4.86250533,5.84572437,6.29041052
4.05338953,3.90026891,5.28833065,6.42704195
5.60703294,5.73891957,4.71838146,5.10096259
4.58851601,4.84461847,5.57913189,5.88777899
4.46331023,5.57988363,5.38020632,7.26808803
4.3903943,4.81608881,5.02095138,5.52317294
4.61462115,5.26918355,4.89039134,6.73258964
4.12733485,5.28586969,5.26172466,5.07007831
4.29496753,5.31913947,5.22048265,6.8513663
4.61231463,4.59641562,6.31484882,6.26357315
3.93983244,6.0064679,6.37632612,5.20281405
3.77143878,4.53792189,4.64371288,6.64963945
4.28656813,5.6826578,4.87725438,4.96448179
5.5844982,5.68732939,4.5033522,4.79002599
4.60610462,6.06169927,4.12973149,7.08380281
6.13359897,5.38822255,5.62429498,6.43414973
4.46704417,5.29277208,4.74085502,6.40702742
4.32830055,6.04191993,6.62548533,6.45754463
4.12670572,3.53728681,4.08290617,6.20613251
4.27458906,6.21762397,6.36583422,5.20661757
6.29553778,4.58303781,5.80339041,6.19113784
5.99537316,7.11323554,4.96539276,4.91613226
6.14068626,6.08870139,4.42784342,6.22295684
5.08898631,4.27400297,6.62974302,6.86416925
4.18879746,5.90848144,4.04054665,6.05234812
4.31828552,5.94904275,5.12636583,5.18209838
4.50042942,6.67959991,4.63906007,6.43046356
4.31494476,6.57026991,5.13271137,6.60492341
4.35459624,3.90007867,5.82592345,6.82570812
4.51930947,6.15361802,5.99965595,4.7060749
4.47655171,6.10179085,6.52847955,6.63192006
4.61172677,4.17716664,4.69313825,5.57438165
4.29003951,5.88844503,4.49785497,4.98272786
4.87263808,5.76792929,4.59893178,4.93844858
4.49369844,6.53741138,4.791492,6.37115012
4.66032755,4.05549282,5.04105307,5.91953493
4.1177418,5.62582289,5.0907943,5.11420624
4.27426675,4.48473089,7.36891684,6.8523
5.76493647,3.95804415,4.19788362,6.69169659
4.11364428,6.0010602,4.57956191,6.44585833
4.62532815,5.7335616,4.37999159,6.43855491
5.74065748,3.95854756,5.30508961,4.56949417
4.52669107,5.07664541,4.55612402,6.217306
4.22290546,6.43400391,6.07572781,4.52025264
4.08084296,5.4965327,5.56853653,4.90871481
4.46350971,4.26235793,4.99720205,6.39278454
"""]
if __name__ == "__main__":
    main()
