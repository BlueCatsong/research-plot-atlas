"""极差柱与分布区间  /  Range and interquartile bars   ·   range_bar
原始点、极差、四分位距、中位数和均值分层显示
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_range_bar.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   spectrum   ·   每列为一种方法，每行是一次独立试验。
  02  工艺良品率   /   prism   ·   每列为一种方法，每行是一次独立试验。
  03  任务完成率   /   ember   ·   每列为一种方法，每行是一次独立试验。
  04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
  05  多站点检出率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
  06  抗扰任务完成率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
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
        "name": "准确率评测",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["CNN", "SVM", "LSTM", "Fusion"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "spectrum",
        "rows": 12,
        "cols": 4,
        "seed": 1522053331,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "prism",
        "rows": 18,
        "cols": 4,
        "seed": 1135731049,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "ember",
        "rows": 24,
        "cols": 4,
        "seed": 884396543,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "fusion",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 651803,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "mineral",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 651804,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "spectrum",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 651805,
    },
]
KEY = "range_bar"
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
    figsize=(8.65, 4.8),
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
        idx = np.argsort(-np.median(D, axis=0), kind="stable")
        b = rowPair(f, a, n, 0.11, 0.527, 0.045)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        a.set_xlim(spanPad(D, 0.065))
        rowFrame(a, [h[i] for i in idx], n, False)
        for x0 in [0.304, 0.693]:
            b.axvline(x0, color="#c9d1dc", lw=0.65)
        for j, k in enumerate(idx, 1):
            c = P[k]
            v = D[:, k]
            lo, lq, med, uq, hi = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
            centerLabel(b, 0.15, j, f"{lq:.2f}", 9.45)
            centerLabel(b, 0.50, j, f"{med:.2f}", 9.75, "center", True)
            centerLabel(b, 0.845, j, f"{uq:.2f}", 9.45)
            a.plot([lo, hi], [j, j], color=tint(c, -0.21), lw=1.45)
            a.plot([lo, hi], [j, j], ls="none", marker="|", color=tint(c, -0.18), mew=1.25, ms=9)
            a.barh(j, uq - lq, left=lq, height=0.33, ec=tint(c, -0.15), fc=tint(c, 0.43), lw=0.95)
            a.plot([med, med], [j - 0.165, j + 0.165], lw=1.8, color="#152535")
            a.scatter(
                v,
                j + 0.275 + swarm(v, 0.095),
                s=17,
                fc=tint(c, 0.52),
                ec=tint(c, -0.2),
                lw=0.6,
                zorder=3,
            )
            a.plot(v.mean(), j, "D", mfc="white", ms=6.25, mec="#1a2837", mew=1.08, zorder=4)
        a.set_xlabel(yl)
        panelName(a, "Range, middle 50% and raw trials")
        panelName(b, "Q1        Median         Q3")
        b.set_xlabel("Diamond = mean", fontsize=10)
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
SAMPLES = ["""CNN,SVM,LSTM,Fusion
76.4688192,84.6178794,87.3032123,92.4360626
75.2441309,81.5785341,85.6510247,92.9230573
75.192322,82.6280241,85.9215665,92.7954583
75.4357905,85.5161997,85.7070825,91.4024202
78.3875898,81.8304991,88.3821534,90.0949537
77.6252703,84.6725669,86.8988389,89.7423016
79.4228019,85.2592912,89.0589373,91.6686454
79.5136036,80.958207,86.62932,94.2855631
76.0938009,82.4679231,88.0132937,93.029692
76.444528,80.4847521,88.5503543,92.7195029
76.1155222,86.3615897,88.424632,95.4257153
75.8130405,86.6077388,86.3608145,91.2589458
""",
"""Line1,Line2,Line3,Line4
86.4203039,86.304771,93.4701445,88.1627616
93.5131402,84.6651776,89.4995036,84.5236307
90.7972206,82.5046243,93.9363923,83.180154
88.96253,84.9634418,92.6934959,83.8876507
91.7564663,84.7377598,94.3486258,83.6637047
93.8651738,84.6345637,94.3257947,85.4586394
93.4620676,84.8620542,93.0279682,84.2413996
88.3154959,86.6522843,92.957789,84.1238404
90.5159897,87.876676,92.2678827,87.3734403
90.0777437,85.1730212,93.8433894,85.8696822
86.2413175,82.1392445,94.0516493,84.7950322
93.2748868,83.2752208,90.5035093,82.2744659
89.5150703,86.2243588,92.9989411,83.0357138
90.2463132,82.7145103,93.4062195,83.3298485
92.7022227,85.6453303,94.4077307,84.1052539
88.8779918,84.6237587,91.9197651,84.0859233
94.1294014,85.2178936,94.720636,84.9509707
89.9941293,85.1005786,93.5983975,85.8593662
""",
"""Arm1,Arm2,Arm3,Arm4
72.0778186,82.1802407,94.5106577,86.2258275
73.874451,83.3382469,92.7988018,89.7481021
71.0913567,86.6009785,94.126995,86.4230561
67.8125782,85.6354577,91.4680553,89.462822
68.3136301,83.1137985,92.4030036,88.0069389
69.859945,80.0576035,91.9629125,88.7591923
73.3394885,82.4384077,94.2674936,88.9817832
67.7297556,86.6736565,92.1991539,87.4253452
68.1403596,81.5090239,92.8599537,90.3310695
72.1229899,82.2382727,93.2075364,86.0654889
71.7240274,82.1297804,93.705026,89.1495381
68.6242548,85.0876546,93.6759552,89.3325186
70.890339,82.3107269,96.0689422,87.1748082
69.0754804,81.1027552,94.5548684,88.9709298
70.6893125,79.8329005,91.4666118,88.0360585
68.8019288,80.8069339,92.3326869,89.0068583
70.769119,78.7982282,91.2692401,87.4045331
71.9447456,81.8611162,93.5624824,87.3461884
70.9559466,82.4523954,94.4756565,87.7171216
72.1487662,80.5285504,93.1555339,88.8018307
70.526319,83.4661918,93.8595652,90.1576041
70.3784166,81.3915278,92.0549204,91.9879767
71.3179188,83.0598532,97.3052019,88.7205832
70.3334135,81.1755082,92.96153,85.9506838
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
78.908073,90.3897736,72.7550897,85.6142902,86.2955338,79.2330791,89.3428826,93.4977397
77.9589417,85.5910359,78.8603875,86.2687869,87.2344062,83.4077752,87.0345563,91.187258
75.2245283,85.1547102,69.3766114,85.8950194,87.4271552,83.9529982,88.6171071,93.5583322
84.6183767,84.4639191,70.7467962,84.7945645,89.4788221,80.8957977,90.2012229,92.9742086
78.8005514,83.0278633,73.7007524,88.6155872,93.8329012,84.8866813,89.0688902,96.1115558
75.5835477,83.5348395,72.0021898,88.2977759,91.9015597,85.5133553,91.4046129,95.4589969
77.2410198,83.8420169,67.2932096,85.2235057,84.7100868,83.1775914,90.5599728,93.9977148
76.2969139,86.7352666,77.4107812,88.1770796,91.6367015,83.2863269,93.1545319,92.8672899
76.6479147,81.5883972,73.8073915,88.2131868,92.221572,81.0497039,86.6164191,94.2081764
72.6839548,91.8166406,74.7038486,86.0008846,85.5259661,80.9539922,91.4575634,95.9540226
78.9358063,85.9576803,77.4629717,85.957995,90.8491263,83.047985,89.9766865,95.4386494
82.8170444,82.5556523,77.4232553,85.5878013,91.0743509,79.303721,89.5066158,95.5909219
74.950957,84.5009267,73.8205711,87.973478,88.7487569,83.7210979,88.8035662,95.9669579
79.6851451,84.1442378,66.6547746,87.5262595,82.4948854,83.8415491,90.9638603,97.2311713
74.6576126,85.1142455,76.4400057,86.2130226,87.6611499,83.7156188,89.5012645,93.003073
75.5992067,87.1938958,72.324143,85.00012,88.8971421,84.1958147,89.7762623,95.4705409
78.3723885,85.3039809,77.8550826,86.0559312,90.2850136,81.0115356,87.4951782,91.7086396
75.1216845,88.4906907,72.8639667,89.8578901,88.1007405,84.300273,90.4782552,96.5338247
74.2251258,85.0511599,77.4826623,87.0174855,92.3503853,84.5281958,90.4560971,95.8711949
76.5389962,88.4949378,67.2293736,86.7008567,89.3550906,76.6257401,91.4117094,94.0377818
78.6399253,84.4963525,70.3151537,86.1808204,90.4685671,85.2799431,91.0113358,94.7504358
81.3810695,85.9725042,74.8316048,86.5523922,92.0761788,85.4568555,90.8810039,96.2945456
""",
"""North,West,South,East,Coast,Hills,Lake,City
84.2123968,84.7214198,67.7318983,84.8264684,85.3115206,87.3125297,88.2283358,91.0953224
75.764595,83.2215959,73.8062975,83.29838,87.7502157,77.3623825,87.8690548,90.9916818
79.9432971,84.2849426,77.1550491,87.635564,90.7684162,78.2424361,91.4900118,92.6596078
79.4849229,83.134429,70.7982904,79.7320323,84.5552475,82.7794296,89.0739907,89.2953658
80.759718,82.155686,69.07862,83.5140166,84.1079819,81.4898651,89.9978328,91.7643787
76.2746876,81.578977,69.5574647,86.0025605,89.3883102,87.2514924,88.2600128,90.2684731
81.8231324,83.5144126,69.8123397,83.6994318,91.5224319,82.0041204,86.8070894,90.8927797
76.8554785,82.1435845,76.7793556,82.3713058,88.7332096,74.015953,88.9723927,92.6515359
82.577579,84.5462045,66.1499385,85.0405065,84.3953408,85.365354,87.9625156,96.2869721
82.1890413,86.3386576,68.6153884,84.2326326,86.7459383,84.033983,88.8454202,89.2411803
83.2711419,80.7730439,71.342885,83.1762302,83.521416,71.7131989,89.0553672,90.3671659
83.9647087,83.9559933,68.6822057,85.1126634,90.8784178,80.3083317,88.2048953,94.1761875
78.4555789,84.3762335,72.2696988,84.7433187,89.0402618,76.901423,89.979707,92.6555728
80.7806305,84.1537715,70.0497508,85.8600688,87.5170612,84.3915239,87.4639385,89.5626966
79.5141657,82.5114967,69.5662765,89.794946,88.0257011,78.8558002,89.02894,91.598563
83.0161373,87.8746273,72.7917041,84.7496074,96.4304886,77.7647257,87.1886156,93.9574304
79.5897066,85.3192365,77.45405,83.1202567,86.5654074,75.3529443,88.9451307,91.0904309
82.3828658,83.3045832,70.7927636,83.9589162,88.1634724,79.9273281,87.8701664,91.6066433
79.0984807,83.1674495,66.1839222,82.1914213,86.7004574,78.3537109,89.4154781,90.8552312
81.4124303,82.495117,69.4098715,86.1703982,89.9920488,80.6288808,89.9931207,92.7815305
86.7303377,83.9026236,71.0907874,85.7131849,88.9022543,78.2459473,86.6939713,95.7043882
80.6700957,79.8844285,78.8013362,87.4449988,86.7237509,82.7415152,90.1680931,92.1445715
79.6880739,82.2032233,67.9104232,81.4900883,90.4034456,76.8411575,88.6822422,92.3283148
76.7418737,85.965341,72.4781883,88.2279663,88.2221033,82.3334998,90.994369,97.3404592
79.9823337,86.8377796,71.2983562,83.3247646,81.5577071,80.1912852,89.1683242,90.2825787
80.7103227,82.0661716,73.3447484,84.7348827,89.8180366,79.3457883,87.984301,90.219745
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
82.8641249,89.2672346,74.4699076,84.0614464,90.2550778,83.0744428,89.177875,93.2408199
77.497413,83.8213786,77.9163834,84.7601217,92.0380477,79.9797227,88.5486658,95.9448722
80.6182479,80.8675462,82.6312633,86.6783129,87.7918608,83.2933544,90.6536822,93.1198299
76.3195561,84.657431,71.5161824,85.835383,84.8761133,79.6903483,91.6256937,93.9083078
80.3839088,83.1794333,74.3087757,82.9532876,86.9483464,86.7218991,91.4712948,96.5174638
79.0076534,85.399037,66.2858386,83.3437003,84.618354,81.4482496,91.3150733,91.6511685
80.2388723,84.3442107,79.9503187,86.6524543,91.1184506,82.7113821,92.2779508,96.1106726
76.7564821,84.3013662,70.1069414,83.8937574,88.2581803,83.099042,91.7282532,93.5992411
79.0971244,81.3529096,73.6195204,84.4874649,90.5747829,85.9489087,89.2850682,94.898179
76.8717252,86.5162845,78.8622618,85.8410064,84.6618625,76.3443916,90.2024604,94.6688968
85.2669976,83.1725882,68.769511,88.1566406,89.9775617,85.8977877,90.6686749,95.1995113
76.4634402,82.2785533,76.6845014,87.9750392,89.5420879,82.5981979,89.8390568,93.672229
80.7369649,82.5611766,77.4983999,86.4941798,88.945403,81.4505205,90.213096,91.7534003
75.6828582,88.9616229,75.7750953,87.0714564,86.9015889,86.2349317,90.4415066,93.5542758
81.043484,83.3780964,68.5344527,90.5491027,88.0381831,82.4607618,92.6163333,92.766362
78.7028683,84.372845,71.4704026,88.604435,85.0795669,80.1962565,91.0852565,96.6393195
79.1479658,84.9589743,79.1244864,85.7073694,79.9001935,81.0340884,90.5849328,92.1760747
80.5098909,80.7718336,66.207506,89.3032665,86.2146904,79.8146653,91.3584236,91.5858733
85.1134935,80.9318066,70.4073518,83.9733779,84.5098215,78.5276695,89.2699339,98.6652407
79.4106458,85.009456,76.8043015,85.1053284,86.2768159,83.9050886,89.5374341,92.6926018
80.6414172,83.8962549,69.4478087,84.3439379,84.0622294,82.8278456,90.9746267,92.2146353
75.7112259,80.3999968,77.9236504,86.6749051,85.8431993,88.1170025,87.7436772,92.7349299
77.6913717,81.4586382,80.2355927,85.8929176,94.0801231,77.5706653,92.1094634,97.8900741
80.2335309,84.407351,75.0248971,83.6988158,86.3499919,84.4199356,90.0114309,89.543369
78.0021246,80.7037882,77.3360867,88.6501215,83.7741302,79.4058485,87.2527633,91.2252341
76.9000006,83.0812926,84.585231,85.0313405,91.7351296,78.5167681,90.1235406,91.1039189
75.96716,79.9706569,77.6878575,88.2457064,85.6441534,85.5246884,89.2786248,95.1934912
78.2385494,80.4942748,75.7414492,86.1063105,87.4421113,75.7051181,88.6520829,93.7518502
80.6410614,87.6341076,72.5474441,86.4245389,85.3435033,81.0795619,90.2649355,92.6434293
77.2666095,88.0962824,68.2756041,83.1279854,86.9002862,81.3025626,91.3017446,94.4105338
"""]
if __name__ == "__main__":
    main()
