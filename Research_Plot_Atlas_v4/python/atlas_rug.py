"""地毯图与分组密度  /  Rug plots by group   ·   rug
对齐各组原始测量刻线和核密度轮廓，直接读出中位数位置
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_rug.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/generated/seaborn.rugplot.html  ·  https://github.com/mjskay/ggdist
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
        "palette": "ember",
        "rows": 48,
        "cols": 4,
        "seed": 1460852528,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "mineral",
        "rows": 64,
        "cols": 4,
        "seed": 1310426762,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "thermal",
        "rows": 80,
        "cols": 4,
        "seed": 958182940,
    },
]
KEY = "rug"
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
    figsize=(8.6, 4.75),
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
3.88073308,5.38470056,5.66562193,6.28982697
4.05349255,4.25785048,4.73599165,4.7315523
3.75220018,4.46986293,5.49548665,5.70594549
3.73452614,4.47241759,4.88341746,5.95705438
4.43013093,4.01184336,5.96570629,4.88555587
2.63560919,4.37239771,5.51374559,5.06776669
4.16446163,4.93324755,4.94221266,5.68781621
4.3553591,4.44240745,4.86436407,6.30904302
5.00447298,4.32227137,5.1365514,5.90931723
3.22212747,4.30778842,4.99670772,5.37681664
4.96640341,4.14011388,5.53164705,6.13215112
3.85612281,4.80877947,4.96629742,6.31783658
4.30774834,5.05127442,5.63649515,5.30025503
3.58486849,4.12436591,4.20770935,6.37926348
3.52338113,4.74548672,4.14523374,4.78425784
3.88841345,4.4441991,4.54500898,5.07849994
4.02853428,4.68491458,5.17187059,5.54564126
4.40573479,4.81238,5.26770432,4.83759082
3.76891797,5.2269524,5.99092673,5.1793064
3.87766205,4.82423825,5.20580132,4.98304077
4.17207265,4.4382869,4.17363073,5.72159612
3.86928581,5.38718839,3.58418769,6.39187858
4.64014176,4.17312308,4.5214059,5.33157624
3.98737445,4.20341927,5.06091065,6.0177932
4.49081768,4.38892854,4.60375978,5.60543436
4.00669502,3.19414068,5.85085809,5.09209925
2.8922451,4.85680564,6.25599395,4.86404157
4.41734257,4.53978091,4.78375731,5.60038974
3.94982289,5.2951834,5.70125628,5.53938605
3.74281857,4.58084849,5.61812345,6.28294862
3.74587286,4.77299123,6.40005712,5.18673071
3.89835599,4.39146324,6.44434125,5.33813489
4.24760898,4.55390207,5.87419077,5.52176599
2.81803576,4.57847813,4.98508,5.93087648
3.95350958,4.45303386,5.15796265,5.7218905
3.82294415,4.40385367,4.80301214,6.30448339
4.84986414,4.13621353,6.08655063,6.55534271
3.97946306,4.6577259,4.28703523,5.9711029
4.596844,4.55572972,3.66095419,5.17135371
4.23587521,4.95797075,4.89479705,5.20311216
3.62244163,4.57004824,5.83381868,5.35998338
4.59158159,4.7024904,6.17052058,5.58989126
5.77196782,4.90608004,5.71074282,4.98746231
4.32681227,5.41309069,5.75123767,5.47495632
4.31822474,3.71682673,4.54956808,6.27535857
3.80106992,3.81142436,5.79838848,6.0498712
5.05273421,4.53753582,4.52701405,5.49382752
3.4269797,4.48622471,5.86614752,4.81246567
""",
"""A,B,C,D
3.69756886,4.19420448,4.69771128,6.01898995
3.76474101,4.88145604,3.79628621,5.03719861
4.39424759,4.49257428,3.7149544,4.21609123
3.64914514,5.10307517,4.47352459,5.83166301
3.84168297,4.4332556,4.72975406,4.43101202
3.69803559,3.38135248,3.62173082,4.81206991
3.65875457,4.22838144,3.36107662,4.4233682
4.39049619,4.08479851,3.48548874,7.42461128
4.39084846,4.14260777,4.95567097,4.84168191
2.95360909,3.54408466,3.96566937,4.05781332
3.4695057,4.26530822,3.56410399,8.92536597
4.17976096,3.83793024,4.6568025,3.59698307
4.39521171,6.11195107,5.11761303,5.60389387
4.22333589,4.52592111,5.52240301,4.70345598
4.39331068,3.63860079,3.5295968,5.5316531
3.56870678,3.49232455,3.65106471,4.61345218
4.39102892,3.00409702,3.86490601,3.05000437
4.23590651,4.30494924,5.60124301,3.35870601
4.0260246,4.36457014,3.23865004,4.40834136
4.02318494,5.74294197,3.86659121,3.87522583
3.7157332,4.80895093,4.52237274,4.05717591
4.08128494,4.85062822,4.12858137,3.52280127
3.55619358,3.16799517,4.50817349,6.04956757
3.92175698,4.78717463,5.67447364,3.86963673
3.18324243,5.92469192,3.53401511,3.43195575
5.09368036,4.72600639,3.5555851,4.4366263
3.42885283,4.88997429,5.14267904,5.9275653
3.65619196,2.90415848,3.82840994,3.83147881
3.5376964,4.6244921,3.9767315,4.36354583
3.62743895,4.08491874,3.53374995,4.19217173
3.71777595,4.8345486,4.77153351,4.20736981
4.19663609,3.35934211,4.61694602,6.4916975
4.4030103,3.60137597,4.41162388,4.7455116
3.77613849,3.95785086,4.35699971,4.02752022
3.96838994,4.5002899,5.33172862,4.00960377
3.40922428,3.45175138,4.64794009,3.1736787
4.42285001,3.94540537,4.32592499,3.40320594
3.06411616,3.94825974,4.40499648,4.62325231
3.16989918,5.48587318,4.72164763,3.67517835
3.55436376,3.19520376,3.63411672,3.85643611
3.61628013,3.12205031,3.57747641,4.36999686
3.38794831,3.64793946,5.43461065,5.11999091
3.87654849,4.21517911,4.55600979,5.46952421
3.72577103,4.89987112,4.33660003,4.00208692
4.02322414,5.22037646,4.14965325,4.64614554
3.21002698,5.42574879,5.22726397,4.38893279
4.64823397,3.96921403,4.12188607,4.88189955
4.15692963,4.68627992,4.06207217,4.80949322
3.52717911,3.52484407,5.10167656,5.63386671
3.97443625,3.81721956,4.3862061,3.54781504
3.46546463,5.07329872,4.68797396,5.06159604
3.49702573,3.63520179,4.10350732,5.22408161
5.32486496,5.17091477,3.83445526,4.89651901
4.22056297,4.11185892,4.60627939,4.69545371
4.18546626,2.93945096,4.27464894,4.49901148
3.58459503,3.91310688,3.49606997,4.63758475
3.56967773,5.0083043,4.23961193,5.18957819
4.29075596,4.10661689,4.18320751,4.01327938
3.97779591,3.53992523,4.68099392,3.50801086
3.32635764,4.78216855,4.03031263,4.76281971
3.04214447,3.5570227,4.30455708,3.28931413
3.11089748,3.55071388,4.0350088,3.9627634
3.88827582,3.35897658,4.58377981,3.29737203
4.12125565,3.29499347,4.43532759,4.70063471
""",
"""A,B,C,D
5.57802761,6.31703182,4.77459186,4.73869631
5.81314813,6.15505849,5.20974842,6.52221912
4.93009925,6.13374146,6.40370527,4.89298457
5.622571,4.83759975,5.08242737,6.27397662
4.40146197,6.45753926,4.07511271,4.81922331
5.54398205,5.96406198,6.6801449,4.78638241
4.46053221,5.43297902,4.14091108,6.60263482
5.88657582,6.4856999,4.47391579,6.42258535
4.45173786,5.3271914,5.69919765,5.50261075
5.0505364,6.34334097,6.69584184,6.44934086
4.53693479,6.10548424,6.60176488,6.41996679
4.08293156,5.45877576,4.78800643,5.03681936
4.62242816,5.34300221,4.60463834,4.90869097
4.42089151,4.8217354,4.88526869,6.51843525
4.9561588,4.8292856,5.61499742,6.74493311
4.43431116,4.51052505,5.1217237,6.49165419
3.70979347,4.93163246,6.21222354,6.28308026
4.05790669,4.67101326,3.85394753,6.1601316
3.99725764,6.42876991,5.84862716,6.72678165
3.98685293,6.10498302,4.60849738,6.70909136
4.60884324,4.90464026,6.09428937,6.31977243
4.57898903,6.28875636,4.70662093,6.53896954
4.08278989,4.75590122,5.15797619,6.45139213
4.35566839,6.28383048,6.38482178,5.34455317
6.08019925,4.47757005,5.84927797,5.26100826
5.57679809,6.36910207,6.50741669,4.99215434
4.15396382,5.61132103,3.90208694,6.56724873
4.57359697,4.93221344,4.91748039,5.27018567
4.2865955,4.10577564,5.5140711,4.7389069
5.73987259,4.32273495,4.20316224,6.91095562
3.9619798,4.65034194,4.44530779,6.57317777
3.70334744,4.77561023,5.68033702,4.5980995
4.01384012,4.91508138,5.65198293,6.59175684
4.10902907,4.25354152,3.66457952,5.07309139
4.73018038,5.91453815,5.76127801,5.66498707
4.50043388,4.09563594,6.69794111,6.42992303
6.64227557,4.35962903,5.50741833,6.43737389
6.28381147,4.26211382,6.08396638,5.00811613
4.0964743,4.59340485,4.9184928,6.17336065
5.96658224,4.70105406,4.52930096,5.23285621
3.9885715,5.77937876,5.00275487,4.92595309
4.5198068,4.3656243,5.06162537,5.02214943
6.14321165,6.05653902,6.59312147,6.40515472
6.00680353,5.67117885,5.45068228,6.58758036
4.08230057,4.52398117,4.5809257,7.05106328
3.98932941,4.26270992,5.07727653,6.79353312
5.82969506,3.64596576,4.88271574,5.98367281
3.69037684,6.51543213,6.31978242,6.39525986
5.92270293,4.39503947,4.61126711,5.21009564
3.91599593,6.09642826,4.46033716,6.43709828
4.50145501,5.65361428,5.78751155,6.39705843
4.27401213,6.48837752,4.75466553,6.26821842
5.77960756,4.9441301,4.42812542,6.53534522
4.64015846,4.43450699,4.64318294,6.37851534
5.54446833,5.30223336,6.62666409,5.12278519
3.78220344,5.06404121,4.10067541,6.54675683
4.03999488,4.78520133,4.25917615,6.51893626
4.16170726,6.29580291,3.946965,6.74597968
4.11172348,4.17517861,4.74731156,5.1049126
4.54580503,4.43399602,4.71001147,6.52464217
4.1680159,4.94705115,6.68549512,6.36777098
5.89866754,3.98914115,5.12051272,4.97955756
4.22299109,4.36604761,5.97653399,6.83607474
5.4616037,6.06424898,4.24144002,5.12007958
4.14644901,4.75959218,4.08553407,5.084205
4.25464871,6.93130465,4.16464529,5.11178157
3.67252643,6.14971957,6.12381664,5.91037021
4.14507046,6.09713551,6.58309852,6.26410993
4.415283,5.68260871,5.33908817,5.04966677
5.58323741,6.47724607,5.11239754,6.132259
4.01749305,5.97152327,5.2573738,6.78124958
4.58563495,5.5744735,5.5777435,5.30724435
5.70950262,6.10489871,3.62701792,6.09296304
4.1669643,5.37981136,5.30188831,6.61551138
4.2251041,6.5791193,4.69788001,6.92612781
6.38459813,3.88821119,5.37299154,4.84498441
3.91645585,4.82142789,6.02474156,4.74900847
5.86857053,4.69642844,6.38617464,4.93498385
4.33748874,5.17128411,5.2933552,6.88369927
6.30607846,6.08280515,4.14688682,5.3743939
"""]
if __name__ == "__main__":
    main()
