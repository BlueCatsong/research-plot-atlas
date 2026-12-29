"""标准差与组内波动  /  Means and sample variation   ·   mean_sd
均值 ± 1 个样本标准差，原始点与组内波动并列，保留数值读数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_mean_sd.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
        "palette": "mineral",
        "rows": 48,
        "cols": 4,
        "seed": 1114177057,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "thermal",
        "rows": 64,
        "cols": 4,
        "seed": 1533128603,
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
        "seed": 744922893,
    },
]
KEY = "mean_sd"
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
    figsize=(9.0, 4.85),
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
3.43499977,4.92712852,6.07758086,6.03113585
3.43068973,4.71531521,4.34274799,5.80411441
3.20760465,4.82414813,3.7593455,5.63815719
4.36920026,4.8976112,5.90187031,5.76913346
4.54606788,4.29846498,5.4226645,6.64484572
4.15649342,4.80523742,6.01422679,5.20969071
5.07384351,4.56898929,4.52468101,4.05723705
4.02744563,4.47704379,4.7561667,4.76196201
4.54200518,4.51016663,4.44366689,5.66542798
4.4846968,4.0948525,5.31736782,5.8707831
4.56918145,4.06841748,4.61703607,5.21503793
3.59112785,4.67807512,6.46634079,4.849939
4.7045737,4.71370322,6.36880726,5.36303571
3.81253468,5.24680749,6.06241068,6.73165695
4.36499648,4.83687285,5.29245693,5.49569675
3.84343972,4.79553948,5.21463717,5.4842402
3.40217637,4.06842662,4.08258403,5.47109806
4.281032,4.14384334,6.44979194,5.46428249
4.83972111,5.08213404,5.90035639,6.74647897
3.85547182,5.08188257,5.45036118,5.46257805
3.44552257,4.39668309,5.17170161,5.07480325
4.58416175,4.92283794,5.67872133,5.17781216
4.30643425,4.18916331,4.70141802,6.16460481
3.14772426,4.41005216,5.32534949,6.05291035
4.58002911,5.14397038,5.16768717,5.54757677
3.39038694,3.96877685,5.84534686,4.85007715
3.33949314,5.30705272,3.78272417,5.06674413
3.88598297,3.9921843,4.8022605,5.36540313
4.72288368,4.09453465,6.74592552,5.30156499
3.7060486,4.32021702,5.97967267,5.59838489
4.51876517,4.85050656,5.03880763,4.27495313
3.22527317,4.2798509,5.15232244,5.81324437
2.91796594,4.90068482,4.73668633,6.10018929
3.20979551,4.03595599,5.66759371,5.46106247
4.05195658,4.1254312,4.75081141,5.26586984
4.26257054,5.06828505,5.07735388,5.11329515
5.14512655,4.3632722,5.21132848,5.65618923
3.89769065,4.42522567,4.44833891,4.27859264
4.82926237,3.73831212,7.4953895,4.90934111
3.41621839,4.76693301,3.6389876,5.65299487
4.75043196,4.24860365,4.8974067,5.27531653
4.27453502,5.25994422,5.91666777,4.93322618
5.24433687,4.94042592,5.23897248,5.97251904
3.77369832,4.61142735,5.41225389,5.81616096
4.12755082,4.03827626,5.05362955,6.15813313
3.20077155,4.54772442,6.01926957,5.56234011
3.15365157,4.56972172,6.07271016,6.08527311
3.62000507,4.40139854,5.2631953,5.47366412
""",
"""A,B,C,D
4.14313569,5.47355469,4.07296995,7.0140682
3.6133277,3.74663773,5.09754372,5.34363052
3.57459063,5.00388439,4.60123445,5.69666426
3.59352027,4.26770758,5.1960245,4.94098638
3.23760553,3.83033693,4.31243772,3.76363015
4.28028288,4.72956183,3.93157949,4.68352109
3.92947323,4.65376967,4.6087944,5.64603552
4.98728336,5.34710794,4.30785361,5.36315963
3.31868088,3.29955895,4.86379333,3.66359634
4.03233251,4.57564273,4.27979026,5.59995893
4.52167679,3.75800708,4.37290749,4.28901858
3.16504401,4.78953692,3.52434992,5.20716872
4.60072026,3.48030025,5.31840797,4.07059376
4.62281104,3.94026221,4.00905296,3.89367163
3.65125654,4.24381632,3.83312347,6.39459306
4.80254362,3.8412201,4.16469941,6.11050147
4.00670607,3.48780906,4.61218164,4.58662191
3.94016532,5.50063357,4.6969266,5.96422419
3.85578846,4.24259139,4.33581884,5.94847375
3.86920281,2.94982817,3.88509111,4.63529168
4.12052598,4.00476811,4.26205068,4.40302692
4.05947623,3.50580833,3.87490363,4.97192265
3.56071001,4.34952951,3.57885431,3.65223648
3.38658362,3.14236793,3.68590961,3.80975381
4.72236471,3.54301085,3.76711515,4.69392098
3.49254864,3.91645698,4.35734034,4.67907201
3.1699618,3.21865628,4.52540064,4.92537186
4.40470417,3.91303971,4.82112993,4.00316398
4.8312791,4.14259469,4.24338975,5.88649979
3.48811154,3.08706337,4.03312741,3.57782828
3.60073216,3.83366768,4.49074925,4.30372634
4.22515399,4.04500656,4.42728778,3.91996555
4.36550768,5.05658978,4.97231526,5.37263257
3.96086295,2.98930666,4.9708237,4.42863132
3.24273948,2.7616018,3.91516762,5.20190886
3.93584244,8.24409611,4.24544141,4.83372493
2.87678018,3.56417303,4.7899766,3.47693153
3.3359171,3.76090505,5.85797165,4.3202194
2.99286685,3.66465712,4.51706262,4.76715121
3.36077371,4.92458093,4.19911993,5.60916598
4.0497109,5.42079396,4.08395785,4.57559095
4.56171478,3.51589133,4.63688404,4.12192382
3.98104233,6.1362184,4.08473827,4.360516
4.34978277,5.36466489,4.20301797,3.96357516
3.94228246,4.67106749,4.32087749,6.65992689
3.92106941,3.62954641,4.34236346,6.94464413
3.6312145,7.32750264,3.75812767,3.38518466
3.66045344,3.91087132,4.75707916,4.20809792
4.47483742,4.34198043,4.22881571,3.86470921
4.13344004,3.79836721,4.81096541,5.07227277
4.95745666,3.23993384,4.22895698,3.81960462
4.08676875,2.5714256,3.31463128,4.88761144
4.30215726,4.32501496,4.37558392,3.95552872
4.1737926,4.73905796,4.32203855,5.60712927
3.17853908,4.27659002,3.86589731,4.77081214
4.14911556,4.25388514,5.05840933,4.99102089
4.39559921,3.71211305,3.33109778,4.59275107
3.42931539,3.02928514,3.91712973,3.90528046
3.74872472,3.60849512,4.37372668,4.30503447
4.15683564,3.94963578,3.67895281,3.54210225
3.47449585,4.168007,3.90681091,4.73085683
3.5452703,4.77044527,4.40367137,4.37801568
3.97818434,3.11231492,5.21801395,4.59251982
3.69033558,3.87531017,4.36363067,3.01694659
""",
"""A,B,C,D
5.81842159,4.51301014,5.94530948,6.29571662
4.47217362,5.53310625,5.10063939,4.92373901
4.48029884,4.09140493,5.28751506,6.49093942
4.3672314,4.44912669,4.54769681,6.55929453
6.07547343,4.64201598,6.66304906,4.83853337
4.19274674,4.54760645,6.021982,4.75432293
4.63300047,5.97503238,6.48329973,4.76877251
5.87947048,4.81975038,5.05455484,4.84185987
5.29595137,4.81108019,4.41269166,6.9849586
5.61706848,6.13085708,6.28777318,6.79351362
4.35048926,4.72794874,4.88495547,4.82547639
5.61670888,4.0351396,5.12593416,6.81505808
4.36581136,4.71373634,6.39799633,6.19704177
4.82699922,6.08542634,4.64277464,5.0550794
5.43448204,4.92326153,4.09769888,6.88038737
4.52197106,6.4954536,5.70197374,4.99327056
5.34057038,5.52247748,5.40777996,6.69580683
3.73680559,5.69408587,5.45198488,6.27616192
4.76976374,4.91167203,6.23946221,6.46637555
4.30635823,5.05426063,4.36575459,6.59182338
4.23617461,6.5204098,5.07836542,4.96617189
3.8551312,6.62429751,4.76020559,6.30360008
5.83206166,4.58076719,4.41872802,4.8344544
4.17547153,5.05470461,6.10277361,5.04149847
4.38393561,4.8163284,4.62407307,6.64077589
4.08558407,4.27527419,5.26643414,6.52046039
5.97994028,4.22980187,7.0766358,6.74504516
4.23980317,4.6250948,3.69575795,4.83132278
4.30114299,5.55020588,5.37575852,6.55524859
4.67091744,5.91395431,6.67527056,6.81364979
5.8220253,5.71669801,4.31362426,6.75226322
4.19980221,6.20881452,4.36705931,6.41165454
4.42345136,6.26491328,5.30026784,6.53188958
5.48854396,4.06407296,4.79923632,4.80865296
4.56149287,4.11299538,4.18650825,6.52512452
4.03904799,4.79571487,3.49896359,5.9625057
4.47530057,4.52052241,4.08078052,5.38831607
4.98384387,6.4252141,4.72657607,6.32688597
4.23925473,6.79145263,6.84387535,6.45453109
4.15843251,4.55221377,6.19477025,5.06833771
4.58146358,4.44226631,5.13675045,6.20368362
5.60562483,4.75321267,5.42949607,5.21994632
4.16795772,4.70562064,5.5007982,6.73056371
4.03336986,6.60882759,5.6579162,5.14388027
5.671429,4.62244662,4.98225964,5.11132217
4.41992156,4.64768238,5.85145599,5.15578592
3.86199244,4.15122165,5.98762916,5.05899253
5.29448306,4.62364533,4.5711552,6.35417537
4.19817209,6.09083647,4.57967906,6.33384699
5.02216874,5.75452031,4.61979248,6.29158015
4.17437536,5.8654763,4.84430285,5.03770736
3.75060065,6.23146422,4.59983593,6.40217383
4.72983244,6.15114165,4.06631523,5.05935848
4.11967285,5.58896442,6.68824313,6.87028428
4.32241036,4.29691288,5.01563839,5.01407073
5.68535631,6.72412055,5.23329702,4.65190734
4.89774458,5.76642608,4.88982192,4.73048049
4.47314131,4.86458141,6.32523204,5.4938665
3.83933419,4.83719773,4.31433703,6.78219045
4.3883846,5.87995134,6.96610537,7.01214148
4.43759774,6.26190087,3.40474361,6.02927856
5.29430078,6.09079735,5.00088221,5.43814101
4.61175876,5.93595839,5.24543528,5.36575397
4.29846918,6.68966282,6.67781114,6.55695967
6.05924956,4.34270268,5.34114651,6.36884237
4.42829254,3.99757925,5.8953334,6.64852608
4.39321429,6.19790206,4.61111601,6.59418893
4.59068525,6.77690615,6.53966826,4.80402515
4.12604206,3.84404466,3.88245784,4.92801144
4.39721406,6.19451793,4.69844035,6.67022096
4.01517888,4.06636699,6.23168787,6.42027553
4.00590093,4.82162321,6.26003683,4.85744153
4.38098348,4.26418116,6.09391077,5.06383258
5.98074168,6.02296536,5.2881148,6.45658324
4.20537382,5.56277867,4.82594959,6.12971102
4.12233089,4.97645476,5.17002141,6.18321402
4.77764427,4.96335917,6.29100685,6.60907183
6.18282595,4.8900036,4.86226943,5.42721996
5.85108303,6.28341932,5.1610045,6.59069089
4.26849996,4.03247873,5.99764907,6.37958226
"""]
if __name__ == "__main__":
    main()
