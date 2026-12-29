"""独立组差异森林图  /  Welch forest and raw distributions   ·   forest
独立样本相对首组的均值差及 95% Welch 区间，配原始分布
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_forest.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/LSYS/forestplot  ·  https://github.com/mjskay/ggdist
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
        "palette": "spectrum",
        "rows": 48,
        "cols": 4,
        "seed": 1036671289,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "prism",
        "rows": 64,
        "cols": 4,
        "seed": 616761475,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "ember",
        "rows": 80,
        "cols": 4,
        "seed": 1405368341,
    },
]
KEY = "forest"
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
    figsize=(9.55, 4.05),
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
        n = len(h)
        a.set_position([0.066, 0.196, 0.346, 0.655])
        b = f.add_axes([0.526, 0.196, 0.435, 0.655])
        a.set_xlim(spanPad(D))
        rowFrame(a, h, n)
        for i, z in enumerate(D.T):
            a.scatter(
                z, i + 1 + swarm(z, 0.25), fc=tint(P[i], 0.55), ec=tint(P[i], -0.09), lw=0.49, s=13
            )
            a.plot(z.mean(), i + 1, "D", mfc="white", mec="#131e2c", ms=6.9, mew=1.4, zorder=3)
        ee = [welchCI(D[:, 0], z)[:2] for z in D.T[1:]]
        b.set_xlim(spanPad(np.r_[0, [d + w for d, w in ee], [d - w for d, w in ee]], 0.091))
        rowFrame(b, [k + " vs " + h[0] for k in h[1:]], n - 1)
        b.axvline(0, ls="--", lw=1, c="#556574")
        for i, (d, w) in enumerate(ee, 1):
            horizontalCI(b, i - 0.112, d - w, d, d + w, P[i], "s", 6.65)
            centerLabel(
                b, np.mean(b.get_xlim()), i + 0.216, f"{d:+.2f}    [{d-w:+.2f},  {d+w:+.2f}]", 9.25
            )
        panelName(a, "Samples and group means")
        panelName(b, "Mean differences and 95% Welch CI")
        a.set_xlabel(yl)
        b.set_xlabel(deltaUnit(yl))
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


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


def welchCI(z1, z2):
    v1 = z1.var(ddof=1) / len(z1)
    v2 = z2.var(ddof=1) / len(z2)
    se = np.sqrt(v1 + v2)
    diff = np.mean(z2) - np.mean(z1)
    df = (v1 + v2) ** 2 / (v1 * v1 / (len(z1) - 1) + v2 * v2 / (len(z2) - 1))
    return diff, se * stats.t.ppf(0.975, df), 2 * stats.t.sf(abs(diff) / se, df)


def horizontalCI(ax, y, lo, mid, hi, c, marker="o", ms=6):
    ax.plot([lo, hi], [y, y], c=c, lw=1.6)
    ax.plot([lo, hi], [y, y], c=c, marker="|", ms=7, ls="none", mew=1.25)
    return ax.plot(mid, y, marker=marker, c=c, ms=ms, lw=0)[0]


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


def deltaUnit(yl):
    return "Difference (percentage points)" if "%" in yl else "Difference in " + yl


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
4.35157644,4.07121358,4.77637995,5.15382506
4.57238062,4.73914951,5.21738542,5.69511804
3.66733241,4.14450392,5.85058104,4.68673463
3.38505021,4.01523784,4.81643779,6.18411873
3.94296207,3.75945422,5.91604887,6.27051247
3.50754638,3.68856887,6.34900572,5.27395786
3.60547688,3.90641638,4.73083831,6.1030116
4.06699242,4.59328674,3.75330917,5.25344212
3.82766627,3.59729634,5.40248729,5.90948323
4.88753951,4.98357146,5.89053009,5.34904239
3.85652372,5.82032108,5.4889937,4.96487984
4.76102698,4.50456426,4.6568365,6.31450798
4.57893902,4.91657861,6.32109056,5.550923
4.72429656,4.17153462,5.35551507,5.72818411
3.51235638,4.18486506,5.17426831,5.90807622
4.04237145,3.8631186,5.83740941,5.37147878
4.33741037,4.79111133,4.03737698,5.94776717
4.04206661,4.36724419,5.57025611,5.79747671
4.22071525,4.05172475,5.4242764,4.75827443
4.53769015,4.60781518,6.13404656,6.00727365
3.19270483,5.06102674,4.48332725,5.75972202
3.70029998,5.18155332,3.93742007,4.09401073
4.2445924,4.9927892,5.39604223,6.65848715
4.20292301,4.02336145,5.29594399,5.7512056
4.110851,4.10440701,4.44183061,5.58987682
3.70589184,4.88981451,5.64377476,5.79032877
4.76724546,4.30898879,4.65273191,6.30329966
4.05640573,4.16592318,5.98947777,4.85151962
4.13898049,4.71141164,4.70498732,4.55424788
4.0128018,4.99133024,5.86996649,5.38623232
3.49930518,4.30961562,5.6629919,5.81134612
4.61045114,4.802088,2.66226478,5.38865437
3.98913456,4.27788241,5.90631681,5.87679763
4.43584623,4.69236965,4.70571581,5.89457153
4.18225257,3.4772907,5.85057002,5.84677962
4.55327781,4.48596644,4.90967209,6.83375653
2.19438877,4.90686754,5.07788599,4.9303381
3.61625032,4.32196863,6.11732014,5.88274322
5.08279793,4.89258339,3.84831131,4.26838965
4.73127297,4.35291933,4.61234444,5.18245123
3.99692252,4.13577259,4.69994987,5.78941618
3.8985732,4.04667163,6.45397739,6.08478241
4.86751078,4.81609085,5.95529585,5.71697045
3.03333502,4.02327099,4.80423419,5.25057815
4.36966611,4.73163021,5.10864405,6.4260041
3.5131762,4.32184907,5.97432573,5.35125105
3.70581511,4.7407749,3.8818652,6.44160844
3.76191653,4.69809456,4.18712742,6.44603533
""",
"""A,B,C,D
4.14043697,3.54253195,4.15320219,3.65362814
3.25636189,4.03394744,4.85577267,4.91892948
3.4660929,3.8204611,3.76259701,4.57868553
3.42600412,4.17368718,3.92137632,5.26864172
3.54931572,4.4383524,4.46258419,4.42621157
3.73356079,3.7144111,4.70394749,3.81115562
4.30947015,5.12118239,4.17826143,5.60425741
4.14517388,4.94132938,5.09935803,7.39237008
3.47876495,4.47478902,4.58780332,3.93783874
3.86673796,3.13742487,3.91517151,4.66150222
4.06179206,4.63105375,3.4177221,4.69439504
3.56188531,4.60324229,5.59760775,6.7731451
4.0280264,5.56500301,4.31139506,3.42933759
4.29594115,3.1222571,4.19153884,6.05251296
4.26396665,3.49890365,3.44684236,6.26627186
4.80414269,3.7919709,4.7294748,3.59573697
3.85795674,4.00857381,3.89068084,7.57092034
3.17586577,4.01298606,4.81772735,3.97770903
4.30502517,3.46191081,5.12170286,4.43309866
3.59448376,4.41964565,4.81182192,5.82111649
3.92378503,3.57292094,4.780213,3.32834912
4.08596538,4.00755344,4.14158078,4.88772264
3.84577707,4.40670153,4.97380212,6.02153665
4.53089391,4.38181706,3.77937542,5.2019915
3.78920872,3.74420092,4.46247314,4.36222173
3.30597719,3.1473857,3.81154087,2.92853742
4.08690972,3.29950966,3.59744782,6.84471942
3.49652821,5.56413678,5.03640245,5.37354208
4.29373105,5.31728308,4.37016952,4.4622119
3.96925819,4.955481,4.32359239,4.33846966
3.52668603,4.4493851,4.61256887,4.80124627
4.30326898,5.04648671,3.87517484,3.87752115
3.9737437,4.64852957,4.8200876,4.4404446
4.086755,2.89368567,3.89128138,3.67664373
3.29828054,3.81943301,3.54508448,4.98987057
3.3065681,3.86697077,4.31854785,5.18530206
3.70416795,4.95145389,4.12218128,5.63504121
5.42044107,3.40724653,3.64069127,4.64752561
4.09072837,3.90500964,4.38304816,4.45124036
3.93648887,4.77255779,3.66024907,3.29609351
3.7457194,3.14272563,3.57399201,4.02786383
3.73722747,3.55793521,4.4416043,4.74123661
3.72227868,5.43139282,4.39254763,5.13940166
3.40340665,3.99332897,3.62782494,4.07509536
3.90809731,2.7979168,4.23543559,4.28936993
4.28481878,4.9537598,4.15443242,4.25214303
3.09852412,4.46225764,3.20993197,5.78806077
3.86124005,4.63774248,4.15453832,3.67758974
4.28372058,3.67510624,4.20263887,3.36283274
3.6614594,3.47459588,4.32961519,4.19278172
3.13268398,4.6243596,4.61239896,3.85056383
3.27629443,3.49422303,4.64356546,5.20079491
4.84315861,3.84334773,3.66879641,3.14643577
3.62698033,4.23820172,3.99519696,4.51740248
3.2912044,4.45391795,3.76059478,6.19410504
3.60138173,3.33304602,4.75705636,4.63015019
3.58416369,4.07433971,3.99961275,5.20781147
3.60592865,5.81764441,3.46325302,4.61823967
3.853355,4.5306725,3.5103525,4.55612152
3.50436245,4.55907726,4.1104688,4.36885744
3.87737207,2.77717694,5.17782128,3.98409786
2.90925699,4.10455225,4.61522264,4.88318912
4.20866914,3.37026198,3.55760117,5.67581202
4.13559627,7.89913784,3.63677644,4.58110337
""",
"""A,B,C,D
3.94886696,6.27916888,5.0736295,5.08961024
3.83873424,6.06900931,4.52196583,6.73462071
3.76757845,6.13707344,7.118553,5.98395107
4.19709889,5.94410083,5.41564193,5.36438686
4.73374641,4.25610025,6.03759063,5.99807885
4.68709814,5.90993589,4.19472107,7.08611857
4.45744727,6.47394608,6.43025832,6.31148119
4.12774514,7.14743063,4.97585461,6.29072755
3.75522738,4.27235955,5.99348766,5.00173499
4.73531801,4.25164824,5.93656371,6.42088539
3.91122013,4.81846633,4.6455778,6.29695391
4.08290989,5.92587397,4.18585251,5.21170383
3.51561711,6.57628474,4.37206124,6.53548193
4.60143487,4.86351776,4.12840061,5.25122386
4.15962775,6.18595109,5.54259387,6.90695345
4.29130069,4.49646341,4.51283353,6.61498888
4.10927935,5.77280189,6.92272568,6.43140501
4.47888302,4.25733432,4.86218025,6.58460939
4.06553487,4.17099614,4.41911125,5.15691245
3.85963586,4.94200145,4.31887744,6.63457272
4.12267273,4.41122096,6.36810651,4.97313301
4.15621737,4.34383425,4.27364551,4.64019623
4.37118642,4.11319006,6.14401286,6.51980758
6.1283697,4.06680636,5.98042477,5.38243824
4.68086925,4.61138695,6.73197338,5.2919138
6.34480107,4.67028396,4.29944916,5.07678741
4.36363887,6.04793516,4.86221593,4.97344293
4.13262734,5.04814129,5.12215978,6.7670125
4.11173387,3.42802967,4.81819238,6.59874876
3.74432466,5.00566708,6.60353348,4.91142427
4.07465664,4.38708002,5.07329765,6.79510538
3.74037992,6.48437091,4.69433426,6.92892233
5.45857156,4.97903189,5.26934547,6.65766698
4.0345437,5.82437079,4.11700064,6.68198405
5.99925678,4.59151091,5.63272561,6.24139414
4.31152525,5.76110835,5.7294096,4.88390587
3.79226345,4.51164987,4.05466121,4.8827626
4.12318174,6.76194261,5.68645811,6.62884193
3.96336212,4.8646206,6.24031432,5.27606859
4.74338185,6.18887611,5.02632823,6.78035687
4.17904408,4.64264438,5.85778146,6.85665234
4.3680832,4.45356776,6.20108605,4.40196644
5.94504579,5.64403511,5.0870746,6.60049128
4.13483971,4.35430139,5.22145747,5.19774261
4.01954355,4.41501219,4.81267133,4.90887569
4.35070076,6.06385253,4.13825864,6.7585888
3.81204185,5.87638023,5.34796623,5.19830173
5.34778684,6.4126873,5.78601942,5.10896985
6.0268155,3.81296701,4.20092934,5.35978866
5.45818826,4.78539684,4.5550368,6.27743041
4.38072526,4.26810766,5.91037737,6.55613164
3.95369865,3.92935553,5.98453092,6.52313983
4.71930751,6.06731904,5.01122951,5.4082015
4.08664662,5.93982742,5.42129442,4.9573369
3.85199746,5.82345344,4.54870235,5.11229022
4.39591696,4.04248163,5.36733484,6.85239471
4.24336142,4.36967619,4.42355489,6.42548016
4.0483544,6.17561543,4.23918461,6.49465192
4.3624242,4.43248541,4.96545775,6.54853868
5.27086651,6.09229819,4.32050109,6.55051602
5.54068256,5.10914019,4.56730135,4.96600475
4.98646591,4.77342122,4.23513285,6.46110895
6.16978161,4.79102356,7.12345084,4.8056704
4.532597,6.57705198,4.14112626,6.48001085
4.47770191,4.36808286,5.29142613,6.30294389
5.91354355,5.43630987,6.89668554,6.11952444
4.41816798,4.70298179,5.98485789,5.86039844
4.62292903,3.90808049,6.1524891,6.44185664
4.69417869,5.99232978,4.38353454,4.92946066
4.39634382,5.30877622,4.76539853,4.51959644
4.1948067,5.82816606,5.21781931,5.09105397
4.49530064,4.2047944,4.59699966,5.80632004
4.35623992,4.62753363,3.87344817,5.0236704
4.08585168,4.40191649,4.96528083,6.91856053
5.82906239,5.10914641,6.46655799,6.0660397
4.27753177,6.37822964,6.76369202,4.90834825
4.01553043,6.44538767,6.04445364,6.47828988
4.29333184,5.33760479,6.46290702,5.24679275
4.8153156,6.15925374,5.04362823,6.59126487
4.19793386,6.05876266,5.03669371,7.01554618
"""]
if __name__ == "__main__":
    main()
