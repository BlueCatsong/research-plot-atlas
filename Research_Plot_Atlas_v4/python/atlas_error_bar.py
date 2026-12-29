"""误差棒柱与均值区间  /  Bar chart with confidence intervals   ·   error_bar
均值和 95% t 区间，配区间细节与原始观测
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_error_bar.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   coral   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  02  工艺良品率   /   wash   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  03  任务完成率   /   balance   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  04  多模型识别率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  05  多站点检出率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  06  抗扰任务完成率   /   mineral   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
参考入口  https://github.com/mjskay/ggdist  ·  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html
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
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "coral",
        "rows": 12,
        "cols": 4,
        "seed": 713315296,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "wash",
        "rows": 18,
        "cols": 4,
        "seed": 864879194,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "balance",
        "rows": 24,
        "cols": 4,
        "seed": 1149907660,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "bloom",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650503,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "fusion",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650504,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "mineral",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650505,
    },
]
KEY = "error_bar"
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
    figsize=(8.9, 4.65),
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
        mu = D.mean(0)
        ci = KEY == "error_bar"
        err = intervalWidth(D) if ci else np.zeros(n)
        lim = spanPad(np.r_[D.ravel(), mu - err, mu + err], 0.11)
        a.set_position([0.084, 0.171, 0.385, 0.689])
        b = f.add_axes([0.57, 0.171, 0.397, 0.689])
        lo, hi = spanPad(np.r_[mu - err, mu + err, 0], 0.137)
        a.set(ylim=(min(lo, 0) if np.min(mu - err) < 0 else 0, max(hi, 0)), xlim=(0.45, n + 0.55))
        b.set(ylim=lim, xlim=(0.45, n + 0.55))
        for ax in (a, b):
            ax.set_xticks(
                np.arange(1, n + 1),
                h,
                rotation=35 if n > 5 else 0,
                ha="right" if n > 5 else "center",
                fontsize=9,
            )
            ax.grid(axis="y", lw=0.55, alpha=0.85)
            if n > 5:
                ax.tick_params(axis="x", pad=8.4)
            ax.set_ylabel(yl, fontsize=10)
        a.axhline(0, lw=0.8, color="k")
        for j, v in enumerate(mu, 1):
            c = P[0] if ci else P[j - 1]
            edge = tint(c, -0.25)
            a.bar(j, v, width=0.66, fc=tint(c, 0.34), ec=edge, lw=0.9, zorder=2)
            if ci:
                a.errorbar(
                    j, v, yerr=err[j - 1], fmt="none", capsize=3.7, lw=1.3, color=edge, zorder=4
                )
            centerLabel(
                a,
                j,
                v + err[j - 1] + 0.048 * (hi - lo),
                f"{v:.1f}",
                8.35 if n > 5 else 9.4,
                "center",
                True,
            )
            vals = D[:, j - 1]
            b.scatter(
                j + swarm(vals, 0.234),
                vals,
                s=14,
                fc=tint(c, 0.72),
                ec=tint(c, 0.065),
                lw=0.65,
                zorder=2,
            )
            if ci:
                b.errorbar(
                    j,
                    v,
                    yerr=err[j - 1],
                    fmt="s",
                    ms=5.4,
                    capsize=4,
                    mfc=c,
                    mec=edge,
                    mew=1.3,
                    color=edge,
                    lw=1.7,
                    zorder=4,
                )
            else:
                b.plot([j - 0.32, j + 0.32], [v, v], color=edge, lw=2.15, zorder=4)
        panelName(a, "Means and 95% CI" if ci else "Mean by method")
        panelName(b, "Trials and 95% CI" if ci else "Trials and group means")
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
SAMPLES = ["""CNN,SVM,LSTM,Fusion
74.9216114,81.5095172,85.6689331,93.2199468
78.334275,81.64763,86.7504685,95.7244914
75.1602888,82.5464326,85.2511215,91.3273326
77.2881672,85.3853148,86.6937447,93.0496587
79.5670439,86.1665145,87.1774483,92.9829225
74.64841,82.8310842,88.9932448,93.2887224
79.3062809,82.6104406,84.8029098,91.7897472
82.6159035,82.4825634,84.3760759,90.6683835
83.9009911,81.5967094,86.3607933,92.7104965
78.632756,86.2129896,87.2819207,92.478603
80.2424522,84.6317408,87.0619699,92.5445828
80.9953342,85.2120954,85.2204068,91.6809565
""",
"""Line1,Line2,Line3,Line4
95.5234389,85.2217016,93.4336809,83.6303625
91.1042081,84.5412727,91.7817683,85.0140293
93.3122411,86.3007333,92.1358283,85.6281868
88.1219805,85.3354519,91.0638879,82.7600195
91.5633034,86.651735,92.3653494,85.0406557
92.141716,84.2538824,92.5121665,86.3322321
92.7845464,84.4280313,92.0507717,84.2476752
90.6838615,86.9296829,93.5647806,83.7062563
94.048972,84.9910225,92.512808,83.5802962
93.0042118,85.7886689,93.2984237,83.5760713
97.2962091,84.8881465,92.1849505,84.1126224
91.0949667,81.157065,94.9932187,85.6336155
88.802735,84.5413186,91.626757,85.1266657
91.8411318,89.0241868,92.3967931,85.9405539
89.333396,86.1595646,93.2887991,84.8863416
92.5414329,84.5945432,94.5978262,87.6484642
93.6676763,85.6908027,91.8735698,83.3903931
92.0228129,83.7132505,93.5178255,84.1772642
""",
"""Arm1,Arm2,Arm3,Arm4
70.9488088,83.3094741,91.7204609,88.4123811
76.0728166,79.527811,93.8052934,85.1471415
70.3078267,80.3177505,92.1700687,84.6146894
71.3516082,82.9265943,91.4218943,89.973486
69.5991832,79.2246309,92.8690047,86.2462818
66.186505,84.6507309,92.1381324,90.774748
69.9781023,82.661479,92.6422837,88.7955245
67.7350989,83.4548177,94.2375066,91.1171702
70.1225556,83.4338896,93.1777664,89.0566486
69.5155543,80.2125685,89.9124418,90.8039013
68.2265584,82.0969436,90.7315482,89.048942
69.1333331,82.0110126,93.7187165,86.5270507
72.7212894,81.6265376,91.4785209,90.8155956
69.5467734,82.7813725,92.949088,89.5987504
70.745638,81.0201787,93.2736563,85.6537364
71.0472978,81.9198465,93.4564761,89.4740284
73.6505144,84.480363,93.3982499,89.555034
65.539248,79.4206181,93.3223745,91.4486372
66.102847,82.16321,89.1173853,89.2737381
71.4380486,81.4615306,95.8742633,86.2555529
72.9931965,82.5332383,94.117872,85.6856549
68.5259459,80.7344988,95.5760809,89.6448298
70.7524198,84.0146244,95.4368709,86.7167681
67.407751,80.6638661,91.0625121,88.2398506
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
73.2500915,86.2693681,73.7235164,81.5972637,85.8033423,82.9605785,89.0446532,92.5604556
75.9572877,85.3419308,76.5223584,83.9405238,87.7655027,78.125625,90.410025,94.2850485
75.6263435,83.8608386,73.2032791,83.5904333,82.3849516,84.7787302,90.053524,89.3228883
81.2964764,86.5139265,69.7566256,85.6361722,84.733075,85.7633602,89.7431547,95.5476837
73.3227302,88.8378766,69.8763736,85.1937199,88.2528273,75.8864619,88.2746097,93.6352908
79.6284876,88.9001976,74.225723,87.4744781,88.2790682,79.0329301,89.2886324,91.0534198
75.0641668,84.7303093,70.4400985,86.1951417,86.5448735,84.7087652,89.4294487,92.8654832
77.2516141,86.7120201,79.2185745,84.7153522,87.5536445,83.2095552,91.4978379,93.0426712
84.7265136,87.247325,72.615132,86.2719548,88.9964593,83.3889035,89.685627,92.9329753
76.3717936,85.8783549,75.9356774,86.1850599,83.2020594,84.3804254,87.8820223,95.390128
74.7908808,82.3356499,71.5124456,84.5958053,91.225902,81.9897921,89.3784908,89.3234037
72.4471411,79.3577494,76.8999501,80.1726195,88.2137504,84.8845183,92.7170041,96.9312813
74.0262272,81.5575646,70.6233395,84.7080412,92.2740135,82.9775642,86.7241276,93.7787256
83.7867417,84.717729,79.9353307,85.3562465,92.4154598,83.5089945,88.7718871,95.3665471
80.6721338,82.0767235,75.6554251,84.098587,89.727686,84.1915436,89.6071419,93.1763907
74.8108521,82.2190045,77.492936,89.3901598,90.248102,79.9968924,88.8060228,93.7594003
75.4448021,83.027917,73.5821275,84.2285461,88.0385925,80.3390086,89.1437351,92.2539209
79.6753532,85.9050749,75.4526533,84.8419609,90.6739331,85.7514531,87.1364234,93.8303945
76.4059259,85.3416084,71.3793859,85.1229013,87.1432804,82.6906805,88.9671226,89.9089472
79.9902417,80.7364828,73.5941001,85.529489,83.9408348,83.9254092,90.0756227,88.4837593
70.764113,86.7470065,80.2860552,83.7994946,90.9144335,76.8847248,90.2894169,93.9340475
76.2722693,84.6136766,75.8384457,87.9702943,84.373827,81.0996741,89.967087,95.0103889
""",
"""North,West,South,East,Coast,Hills,Lake,City
76.3129946,88.2873171,87.2708785,86.1596332,85.7147392,80.7249267,90.0203113,93.5053381
78.3449778,87.7086219,72.76486,86.5845614,88.438247,76.7112039,90.7113946,91.3543351
77.32965,85.0206392,69.2834316,87.4024358,92.2137188,85.1156665,88.7868841,95.4054905
80.2239162,89.4780397,75.1264692,91.0865686,86.1819403,79.0938987,92.1283478,92.7919266
74.8368684,93.3136194,73.5848975,87.1401548,86.8902003,82.4587496,90.801565,92.736654
79.862489,89.152912,67.338358,86.134918,86.6873456,79.3875715,90.0454525,89.9525696
75.3853063,88.7293907,77.2783186,84.7056303,91.0532557,76.5966672,90.4092403,89.2807646
76.0213151,86.7465995,78.3084753,85.3316939,90.7183272,80.255272,92.957181,94.1406723
79.9985839,83.3942632,76.9736518,86.5633655,90.5044655,84.8317008,90.8234136,89.7749763
78.3738247,91.631848,73.4476541,82.8852408,88.8815793,78.2631301,92.1936225,94.1828484
75.7884939,88.3645715,63.5919642,86.7011005,94.0012015,84.4522597,91.6363757,88.909962
82.3090399,84.8977578,68.9714465,86.9951843,85.9744927,80.7570018,91.3433715,92.4681765
75.7635617,83.9316193,68.2667178,88.780632,94.8011543,84.2836846,90.3434967,89.9488377
83.4864615,84.8849113,69.5590083,86.8492158,94.7835214,82.5019189,92.2348579,93.9700136
72.5449138,86.1252803,61.610176,87.2314523,87.5775766,83.6769553,90.2783059,92.2993093
75.0727774,85.7502415,79.3905853,84.1936132,88.5557219,77.8699005,92.2807968,91.8023846
73.7584188,77.4094856,69.2520922,86.49124,85.9103147,84.3441139,89.7727806,91.1055023
82.8138736,89.9754169,66.3958851,85.8642521,89.891537,79.6788375,93.9377375,94.5944924
82.7262328,82.5647225,81.2795991,91.1637952,89.1927626,85.2034871,90.9848605,94.2175884
76.6245756,87.7025935,72.8323382,89.5737302,90.4941842,78.3498033,90.0464759,92.6977414
81.1826575,86.016167,73.9383091,86.4627092,90.4526827,78.7438781,91.6753557,92.6964297
75.3754945,88.0470761,76.1750752,87.2923747,86.9245212,76.799872,88.8162046,94.2060333
76.5879647,83.6762312,69.5641566,88.9403413,87.6959257,79.5315307,93.1205067,94.023641
75.5257754,84.7797295,77.1079391,89.7812375,87.4457504,74.2548529,88.9991341,89.7221652
75.5796311,83.0247549,76.0132867,87.4002486,89.4460784,82.1110426,90.9145584,92.5701796
83.7254612,87.3873668,72.0096923,86.5119235,86.4441223,80.3242835,91.6161944,93.203481
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
77.8099534,82.0156097,72.027001,87.2551137,88.6286282,81.8749552,91.0329825,92.0661275
83.805473,79.6879333,77.3593857,85.8773546,84.9177562,77.6631948,90.9785271,91.424503
76.1722977,83.615398,73.4489919,88.8169834,87.4921539,80.3903116,88.4701877,93.3795314
77.0747575,82.4584808,73.1075364,86.3595327,91.2859974,79.0522046,90.0719458,93.1971568
78.9159252,79.7917674,68.6520631,89.0084263,91.4548742,75.5228179,92.6321791,90.3305265
78.2625699,80.9767146,73.9148814,87.8466278,91.5328585,77.3102075,87.646902,89.4582548
81.4497909,82.0955358,77.4984646,87.0418766,84.8553106,79.6296503,90.0675506,92.1187392
79.1279927,83.9994776,82.5352206,88.0524034,81.6695307,78.2375798,89.1300353,94.2728769
77.6394249,82.8951263,78.2331371,83.464783,86.7660269,73.9410515,91.4628208,92.0538022
77.5191511,81.738166,74.6644328,88.5303724,86.2123837,75.0636047,92.0081115,91.8724768
83.2832704,84.0797953,78.1890546,88.9877521,89.9135565,71.9771322,87.6430991,95.0277305
75.3290583,85.6222845,73.9938262,85.6536605,89.3561709,79.8908556,91.945824,90.8928956
72.5306992,82.7965195,73.4213465,89.8119026,90.4091949,81.3547865,93.0881603,95.3454218
76.0137289,80.7692192,74.8068275,85.0751756,87.5529911,77.9991418,91.6078844,91.5500869
75.7526782,81.8327338,75.2739301,88.6991805,85.0768143,78.0552065,92.0970866,92.3920494
85.3317177,82.1344192,78.1633177,87.1626631,84.5175148,78.6519075,91.2585762,92.0592219
85.8658954,84.4614403,72.6904055,84.7182513,86.7933186,80.8532863,92.0884877,94.8934971
85.0290811,85.6104452,80.5587176,90.4000887,92.266578,74.3862745,89.8019961,91.4358502
74.6279209,81.3013247,74.9808467,86.576564,89.1709087,83.1263028,91.4773994,87.7625173
78.8138558,84.6289705,73.3585591,86.7809669,89.1821186,74.6385977,90.8907764,94.6274261
75.9668025,81.5621653,73.9001111,85.8053223,83.3996999,77.2623162,90.1149833,91.1990687
81.1081277,81.7277745,72.6190904,86.5326266,87.9913096,80.4896492,93.6446512,92.7622831
74.5293302,82.2354287,81.3148544,88.0575225,87.2251008,76.5865055,90.0570972,88.5735136
81.0765756,81.9615212,73.1019844,86.4004081,86.7006789,75.4980375,89.3465278,89.9046624
81.3259724,82.5946911,74.4155448,86.3818097,85.9374702,76.0699933,91.6145841,93.8909523
82.5636611,82.6792327,80.5564514,84.0665804,88.7251569,81.2531706,90.6319792,94.494178
71.6837423,82.7957594,78.872969,84.5609145,87.7153488,81.9160049,91.1157467,91.5121814
73.2112782,83.3396387,74.1295604,89.5651192,94.1793185,73.3544622,91.6350967,92.2248498
73.2137269,81.0358062,72.7307152,85.6844517,88.8853802,75.7048854,90.8271765,91.0242793
81.4245569,80.1438441,77.4856225,90.5944026,85.2110147,82.0917067,90.7617741,91.2222101
"""]
if __name__ == "__main__":
    main()
