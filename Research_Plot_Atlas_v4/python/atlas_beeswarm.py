"""蜂群点与中位分布  /  Beeswarm with marginal density   ·   beeswarm
各组观测点沿值轴排开，叠加中位数及四分位范围，配半密度轮廓
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_beeswarm.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/generated/seaborn.swarmplot.html  ·  https://github.com/RainCloudPlots/RainCloudPlots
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
        "rows": 32,
        "cols": 4,
        "seed": 533533413,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "thermal",
        "rows": 41,
        "cols": 4,
        "seed": 113525599,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 48,
        "cols": 4,
        "seed": 1908634569,
    },
]
KEY = "beeswarm"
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
    figsize=(8.45, 4.75),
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
        bee = KEY == "beeswarm"
        if n < 2:
            raise ValueError("Use two or more independent observations per group")
        a.set_position([0.09, 0.156, 0.515, 0.717])
        b = f.add_axes([0.645, 0.156, 0.32, 0.717])
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, m)
        a.set_xlim(spanPad(D, 0.073))
        rowFrame(a, h, m, False)
        for j, v in enumerate(D.T, 1):
            v = np.sort(v)
            c = P[j - 1]
            edge = tint(c, -0.23)
            low, median, high = sampleQuant(v[:, None], [0.25, 0.5, 0.75]).ravel()
            base = j + 0.002 if bee else j + 0.16
            if np.ptp(v) > 0:
                q = np.linspace(v.min(), v.max(), 185)
                val = sampleKde(v, q)
                z = base - (0.36 if bee else 0.535) * val / max(val)
                a.fill_between(q, z, base, color=tint(c, 0.66), lw=0, zorder=1)
                a.plot(q, z, color=edge, lw=1.23, zorder=2)
            a.plot([v.min(), v.max()], [base, base], lw=0.72, c=tint(c, 0.18), zorder=2)
            a.plot([low, high], [base, base], c=edge, lw=3.05, solid_capstyle="butt", zorder=3)
            a.plot(median, base, "D", mfc="white", mec=edge, mew=1.42, ms=5, zorder=5)
            if bee:
                # Place targets in local slots. Horizontal coordinates are the observed values.
                ux = np.zeros(n)
                step = max(np.ptp(D) * 0.017, 1e-10)
                for i, value in enumerate(v):
                    clash = ux[:i][v[:i] > value - step]
                    slots = np.arange(len(clash) + 1)
                    ux[i] = np.setdiff1d(slots, clash)[0]
                ux *= min(0.087, 0.272 / max(1, ux.max()))
                a.scatter(v, j + 0.123 + ux, s=20, fc=tint(c, 0.2), ec=edge, lw=0.5, zorder=4)
            else:
                a.vlines(v, base + 0.075, base + 0.235, lw=0.87, colors=edge)
            for k, value in enumerate((low, median, high)):
                centerLabel(b, 0.165 + k * 0.335, j, f"{value:.2f}", 9.85, "center", k == 1)
        a.set_xlabel(yl)
        panelName(a, ("Beeswarm" if bee else "Rug") + f" and density   /   n = {n} per group")
        panelName(b, "Q1         Median         Q3")
        b.set_xlabel("Middle 50% by group", fontsize=9.8)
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


def sampleQuant(data, p):
    return np.quantile(data, p, axis=0)


def sampleKde(x, q):
    x = np.asarray(x).ravel()
    width = max(np.std(x, ddof=1) * len(x) ** (-0.2), 1.0e-10)
    return np.mean(np.exp(-0.5 * ((q[:, None] - x[None, :]) / width) ** 2), axis=1) / (
        np.sqrt(2 * np.pi) * width
    )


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
4.11251189,4.23408866,5.84352012,4.75927733
5.06231233,4.5888793,4.91198424,5.84883904
3.55195456,4.3459213,6.36585174,6.54179309
3.95943712,4.63580146,4.46385899,4.85093222
3.99563811,3.85535997,4.65853398,6.18114957
3.60240999,5.26335107,5.33718529,5.63880321
4.15192102,5.0966356,4.4810375,6.06517184
3.64110133,4.75042198,4.26324056,6.1187856
3.8854349,3.69723043,5.20596224,5.63230807
4.93709408,4.2197075,4.11823293,6.03403789
3.56778637,5.06334551,6.50550154,5.76034686
4.05000046,3.46650748,5.86517412,5.98287975
4.45615956,5.45860915,4.65079843,5.84491627
4.06331435,4.19215948,4.56889872,5.17573223
5.34776469,3.83462392,4.97466899,4.95004664
4.42569496,4.00049163,5.56770567,5.37377366
3.66433613,4.38714431,5.30281877,5.85277627
3.61604261,4.8319199,3.99089149,5.72074215
4.13766354,4.64893698,3.23390926,4.87782479
4.330635,3.84081783,4.59991322,5.90420648
3.61523776,5.07064475,5.6617239,6.29018267
4.18499746,4.79448283,5.41978199,5.61941456
3.54748897,4.04234041,4.94723113,5.53676385
3.90813953,4.86492931,4.59717554,5.31729733
4.12980154,4.86767434,4.94812719,6.33208047
3.46010164,5.87365054,5.52710137,5.8850118
3.55528228,4.65409278,4.92249298,5.15264622
4.16018026,4.55753074,5.93987485,5.97453071
3.55729402,3.98254612,6.43999559,5.82620674
3.61029432,4.32887582,5.33594289,5.27071072
3.81510499,4.91262672,6.07552807,4.96736311
4.71720067,4.87193685,5.48881619,5.63807287
""",
"""A,B,C,D
3.97965218,3.5683727,3.16997667,4.96307397
5.30167312,3.32965215,4.84345079,5.65331331
4.1880423,3.93760502,3.93748765,4.33758243
3.59518931,4.34045539,3.89835812,3.90285421
4.24530757,5.26424481,4.7655425,4.880263
3.91776003,3.04128788,4.30743147,5.06040012
4.05491755,3.51106,4.67339538,3.60885338
3.39147997,5.05808798,4.8356434,6.71396613
3.8717408,3.91276959,3.92220862,4.13522744
3.43670714,4.79157139,4.59395076,4.764008
3.99399782,3.61639573,3.99073879,4.43958781
4.69021776,4.61104292,4.75261231,4.50159763
4.01895889,3.44662167,4.35564669,4.12040565
3.32084296,6.13662702,3.98635709,3.89451164
4.66077886,3.83376526,4.42099784,3.95086264
4.41273845,5.10145724,3.58074789,5.58983648
4.22054001,3.26005182,3.99684522,3.76046273
3.2597503,4.27435387,4.52273414,4.72119128
4.46548646,3.38112427,3.82341266,6.08972274
3.46974838,3.21490764,3.64467182,3.5412593
3.39926782,3.97437553,3.75989316,4.85217339
3.50760426,3.17884659,4.5040361,3.76717805
3.63843136,3.18184845,3.62951938,3.11602431
3.70174012,6.35211898,3.82855202,3.53640008
4.69320667,3.34604086,4.77863739,4.72999903
3.70634419,4.99175795,4.28179012,5.48303465
4.79821011,4.10811422,5.13962373,4.04274152
3.68604232,3.98856322,4.69011334,3.51177483
4.84569405,2.93909238,4.77329898,3.82258628
4.36890219,4.22600997,4.66119362,3.47799737
4.63225699,3.13147813,4.64775216,3.95195277
5.68815528,4.15550773,4.71311895,5.61028541
4.58842201,6.80825563,4.48325726,7.30463325
3.90354146,4.18384442,4.42356283,4.92045089
3.17516297,4.25753865,4.32547612,3.63270076
3.46253616,4.40879364,4.70456676,4.05423553
3.11942288,5.74714571,4.7542945,4.67851237
4.78101737,4.33924951,4.28160588,4.18512968
2.98331779,3.61529743,4.17624968,4.65553149
4.01064802,5.57442332,4.28507048,3.4653355
4.68208476,5.40435064,4.05740413,3.95227346
""",
"""A,B,C,D
4.3148097,5.47821304,6.48588786,4.84641777
4.74780519,4.20071344,4.43190957,6.6419815
4.31321749,5.09669833,4.27970152,4.99788816
6.52419812,6.08188876,4.69747556,4.75276757
5.80549013,6.34836744,4.06718076,4.90338893
4.67650621,6.3374705,7.90746523,6.19151412
4.44320078,5.16466016,4.6212477,5.29176541
5.98754331,6.49312514,3.69567138,6.72645549
5.55450322,3.9886664,4.1360184,5.63492148
3.9082562,4.16697769,5.66837166,6.88266932
5.54596298,6.43408391,5.34857804,5.17614825
4.31643304,4.47756204,3.58245842,6.39019441
4.31959246,4.92770476,5.39339578,6.32563247
4.22021323,6.04592135,6.51399436,6.33976467
4.04029683,5.21520771,4.43745762,4.50926839
4.76799808,5.7178002,6.34620009,4.94455925
4.49308751,6.26242083,6.73460827,6.45959828
4.01858316,4.19326689,4.8872414,5.20265881
4.35763264,4.49216034,3.97240648,6.49854702
4.1978352,4.09919109,4.29687929,5.07189119
4.79196035,6.29169024,4.21651923,6.89196867
4.36015346,4.8256997,4.53006311,6.28571813
4.18270088,4.74800359,4.31813742,4.35518207
5.99502021,4.66750634,4.51896883,4.6875833
4.15712788,6.28564494,4.3815531,5.19977444
4.58398405,5.98578139,6.27477248,6.49302626
4.48591745,4.74624949,5.72059692,6.14563412
5.93756026,4.5233352,5.97374795,7.18409146
5.61774767,6.17262068,4.52089743,6.38448269
4.58570937,5.56622858,4.67972597,6.69085457
3.8175159,3.56565903,5.92908637,4.89634453
4.18697669,6.53856973,4.75080382,5.44196234
4.16585189,4.15030549,5.49060429,6.63515117
4.00793346,4.18650117,4.92066074,4.44055246
4.53164431,6.00659851,5.44531567,6.75947556
4.23154726,5.81758214,4.24293714,5.45984874
3.81278289,5.65202702,5.0537967,7.09544244
4.69246888,3.85547489,5.42058194,5.05270725
4.5087718,4.6615211,6.5682187,4.85197503
3.85611474,4.68700217,6.24728637,6.34742596
5.54142454,3.86028826,4.76734718,5.16007043
5.99920946,5.75268149,4.92782322,6.38861825
6.07489934,5.17489304,5.625883,6.48528568
4.52210804,4.62344163,4.97827511,5.14016416
4.17227466,4.52011037,6.24215031,6.44186375
4.37909753,4.56091317,5.21629884,6.38825233
4.59124519,5.77358027,5.27769834,6.95921236
4.16424962,4.51452131,5.89729683,6.61017874
"""]
if __name__ == "__main__":
    main()
