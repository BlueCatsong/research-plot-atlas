"""均值柱与试验点  /  Means and individual observations   ·   bar
零起点柱图与试验分布并排，保留均值与所有观测
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_bar.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   fusion   ·   每列为一种方法，每行是一次独立试验。
  02  工艺良品率   /   bloom   ·   每列为一种方法，每行是一次独立试验。
  03  任务完成率   /   coral   ·   每列为一种方法，每行是一次独立试验。
  04  多模型识别率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
  05  多站点检出率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
  06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html  ·  https://github.com/RainCloudPlots/RainCloudPlots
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
        "palette": "fusion",
        "rows": 12,
        "cols": 4,
        "seed": 1919214049,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "bloom",
        "rows": 18,
        "cols": 4,
        "seed": 1802350683,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "coral",
        "rows": 24,
        "cols": 4,
        "seed": 476741837,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "mineral",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650103,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "spectrum",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650104,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "fusion",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650105,
    },
]
KEY = "bar"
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
    figsize=(8.4, 4.7),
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
76.8668667,82.7129892,86.6762303,96.4279443
76.6545132,83.8376358,87.3377281,98.3828005
79.8388123,83.4558073,88.8507405,91.9979038
77.5109474,81.841761,88.752233,94.5172974
82.4362767,86.9742012,85.7110508,92.847939
77.5227236,83.8984329,87.855421,93.4479219
76.0133525,83.0234323,88.2093382,95.4405525
79.0492438,84.4785791,86.8114517,96.1356782
76.6216535,85.0589592,84.6622454,94.0518839
79.4886549,86.4175258,86.6691568,94.4632644
76.4558632,84.8792454,83.6313212,94.7949123
74.0151991,84.8860305,89.2301724,94.0855065
""",
"""Line1,Line2,Line3,Line4
92.7120658,83.4776849,94.9905665,82.7110542
90.9007207,85.4997339,92.6882715,81.8517569
92.8506767,84.7693387,95.2372527,83.6968766
87.3570409,80.4407189,92.9136938,82.0374419
92.547487,87.4211495,94.6390715,85.8245644
94.8097269,85.4255219,93.6941254,82.0940261
92.9162277,83.5999504,93.9788225,83.4670012
90.0344404,88.2295171,92.4729405,85.350835
95.0105033,85.076868,92.5754026,81.6157906
93.4386699,86.3528254,92.815935,86.6055114
91.9442279,87.5974896,92.3543872,84.6330138
91.2741093,85.3866588,92.6334599,87.3975889
94.8055332,84.5000216,94.6916407,83.3891894
90.3602775,85.8503555,91.4844759,84.1755141
90.8265415,88.2218192,94.2640787,83.7723287
91.7154286,89.870099,94.2887128,87.5019701
87.0545233,87.0446202,91.6510803,80.426197
89.8027933,88.3776546,93.6996589,84.4056886
""",
"""Arm1,Arm2,Arm3,Arm4
72.3259223,83.058548,91.9902926,85.6020349
68.1222568,84.6805565,93.8831491,86.4886832
68.5538283,80.0679783,94.1916781,87.1208318
71.3930472,81.3334094,92.8943595,89.0835218
70.4059686,81.4733084,94.2636875,87.8494884
71.0794393,81.4096178,92.0918566,89.4418974
65.2543886,83.1179183,89.6465045,86.1113778
71.1218073,82.8401002,93.856071,86.8415901
68.9692989,83.1718663,92.0186353,88.542976
64.5623738,83.2151012,91.5928875,85.9979786
65.3712052,80.9435475,93.4211546,87.8226768
69.2362031,80.7358394,94.5046204,86.7184959
66.9051364,81.9999679,92.2969543,85.2528797
70.4033498,81.8435502,92.5533868,87.4089176
71.3337495,82.7136768,91.5543275,88.1571031
71.6017925,79.4737602,92.7127215,86.8673321
70.8192368,79.2043018,92.6155887,86.8858729
67.4643278,80.0055448,92.8966509,88.1845027
66.7682357,79.118512,95.2214849,87.4454382
69.9636073,79.4675083,94.0284031,93.7440616
68.1362134,81.8821017,94.0365793,88.9822061
66.0689222,83.864994,91.7479231,88.4089106
66.8543668,83.7962195,93.4711858,88.8477023
69.0883938,82.7758496,93.6985608,86.899562
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
79.27012,85.3267497,71.3691792,82.3661408,88.2258828,81.895769,94.2193465,92.5258514
80.372338,90.0173246,74.1822287,81.4806292,85.8490617,78.960046,92.1078579,93.6460776
77.9904375,82.6608728,82.1496156,84.8998644,90.5423574,84.9162295,91.988902,92.145572
77.8114892,86.3331111,75.5456957,85.1265526,88.8279881,83.4438855,90.4590611,92.4570028
79.5997853,86.5666388,73.2217284,87.4827378,84.9686871,83.2769362,93.9771768,91.2855671
76.6619145,87.7653217,74.7003052,85.2414706,89.819288,81.8087714,91.5194486,95.6399447
73.0202728,87.2464578,71.457174,80.5854953,96.5575742,83.4088553,90.531113,90.8763913
84.9699494,89.3819171,73.4114036,85.8848926,87.4366013,80.0055734,90.757701,91.5691861
76.8142736,90.3104239,72.4716007,85.8097243,88.3269836,80.6768213,92.7015707,93.9647434
81.953518,87.035382,68.5939267,82.7515191,91.2546763,86.0379171,91.2235398,91.1190344
79.6692563,83.5653166,79.7156473,86.1437916,85.0037666,83.8348675,93.5225346,91.5033759
81.0849565,81.4260593,77.4157264,81.7081308,88.9222406,87.5301707,90.2788259,91.4018555
80.8984436,89.7563517,74.1296831,85.4431219,84.6467831,78.9183663,90.7262999,90.7907913
75.2222904,87.5069112,74.0441573,84.0445013,92.302215,82.8774155,88.775961,90.3380658
75.1901087,81.2716549,79.8636298,82.8805624,89.3495149,80.7507554,91.9588682,90.4438714
75.3489305,82.3701303,84.4953872,86.1669042,90.639034,82.7729226,88.4869553,91.5160475
79.6620672,89.2228884,74.9022807,88.654703,86.003502,76.4171501,91.3968031,94.1645434
74.7968568,82.520631,72.8434112,85.816573,89.7921599,83.28664,88.3083378,91.1635898
81.2042241,83.981447,69.8274813,86.6671357,88.2625279,83.9745793,93.2512584,92.4836673
81.5650563,85.9274179,78.7134662,82.2294247,85.5806782,84.3190729,91.4223843,92.5653297
74.7584241,86.8170869,75.7117271,82.4674904,85.215194,82.3388794,91.7032838,92.1178604
79.4594659,87.733494,75.5550949,84.6661896,84.654123,83.2056272,92.4893239,93.8378557
""",
"""North,West,South,East,Coast,Hills,Lake,City
77.5227726,85.2210884,63.1590282,84.6130583,88.4508757,80.8523306,88.4318136,91.2462463
73.9848805,80.912906,66.1533021,87.9996081,83.4034587,80.5502241,88.1052275,92.4867849
75.7309044,83.3520771,72.4925479,83.9238907,86.2844614,81.7287124,90.7636963,92.9241962
77.0797267,85.0094175,74.6400564,85.5067009,81.3021601,80.0287038,86.2355462,89.5901959
81.8457733,83.1148919,72.1870526,86.1670494,85.872395,79.9039589,88.1117736,92.3859467
75.7379721,84.4748634,70.0215259,83.6216265,88.069529,81.1382473,89.021766,91.7928532
70.1484523,79.6136951,73.856285,86.5698438,87.8044084,86.0419597,89.5047999,93.2737834
76.027739,83.100588,78.1049146,85.2642819,82.5365312,82.5436107,90.0302803,93.9720631
76.5641715,88.0280938,73.7365768,86.5405832,88.6752029,81.0504184,89.7456069,94.4124889
80.1129483,86.5770855,80.1425256,86.3335874,86.63276,83.7091709,87.0800113,93.5555287
81.8518576,90.092401,71.6598359,88.4792128,91.0377317,75.3388805,87.658441,93.029477
78.1906467,84.8818574,78.0790142,87.6421562,85.9362959,82.5966578,87.5743084,93.6418889
79.7365437,87.1724702,75.8233667,84.0858885,84.1884962,84.1967671,86.2645486,93.1880155
73.8673566,88.9626519,72.2623245,84.4789728,85.5594754,78.5269435,88.4764148,96.7371027
77.7577668,87.4665033,76.7578805,85.9764325,82.3819797,80.7173297,88.4417773,92.2602455
79.1259421,78.1922708,74.990797,83.3111371,82.7362845,84.3907831,89.042549,91.6140956
76.9061251,86.5997926,75.9444144,87.5839943,87.9605401,82.7641483,85.9835044,89.9440409
79.6320953,84.8180283,76.1411274,85.7795673,83.1863986,77.8403718,87.9996418,92.7682931
81.3585239,82.053674,73.2072766,83.7562705,87.1997623,85.7146185,89.2558907,93.5659514
77.1507674,87.1454262,67.1715036,86.6368149,79.685525,84.307508,89.4199826,92.5869919
78.6205051,86.0491356,75.0193947,87.1129368,84.9561163,83.001591,86.8759812,95.818971
83.222498,87.0029922,76.783292,85.0899112,90.9761267,83.9287569,90.2988308,92.5478077
77.5978494,84.2820112,72.7471848,84.563135,89.0951903,78.4019102,90.3954104,94.4535596
80.8849973,84.3158161,77.2984974,83.5170128,87.5316831,75.8657429,91.6758052,92.3267299
75.776985,84.1348675,70.9004209,85.0272868,85.1787311,83.1737252,88.0194136,91.5856846
78.3775175,84.2059053,76.6401194,87.5022034,85.030309,82.3582417,88.265279,94.2830343
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
83.9464498,84.2052864,69.7168535,88.2756659,89.9677203,82.2316995,92.9050663,90.5312298
72.3068268,88.0467997,68.1797852,84.38143,89.9743696,82.8555023,86.4748313,94.3238091
77.0753915,85.3156769,78.1555567,85.5407767,90.5771158,80.3574319,93.0894274,91.5594264
76.8820325,80.1488198,76.7442716,88.4603615,93.2286046,86.7731467,90.5872132,90.8445685
78.8250973,85.7501594,62.3002867,84.5273782,83.9145764,79.344873,91.0238193,90.825339
70.3962093,87.4534682,78.7502292,87.4808655,85.6891243,78.976421,90.2541956,95.0121084
74.8689489,83.6893415,72.9072504,86.8336969,87.3780551,82.8713481,88.8906164,93.2891378
79.7164749,87.2756617,81.9342326,88.8067419,92.2492622,87.9208746,89.6527583,93.0952109
76.0534473,83.6844477,78.429957,87.0096419,91.8348189,77.9356975,89.4501563,93.6831083
76.2691272,84.6064277,71.9289293,89.1109906,87.1216672,84.5629388,90.8292091,91.8248589
74.3177497,89.918536,78.4146967,90.204689,92.0601635,85.9276052,88.8661793,93.5415535
76.5647242,86.2500598,66.5884927,86.2527102,90.6231728,82.9329108,90.2023139,88.375011
77.3101257,87.2630317,71.4722829,89.5438284,86.5561742,80.8501604,90.2789906,91.6802647
79.7736844,88.6933854,74.0521524,85.2239374,86.2360814,84.0450338,89.7326887,91.2162072
72.1369189,82.5192438,71.8794494,88.282648,91.2652853,79.1641967,88.9575368,94.0385826
72.494947,80.9899729,71.3050549,89.1761739,88.9698904,84.3930194,92.8019774,90.8032074
79.5247114,78.0592018,73.2051288,86.4871295,89.7803301,73.6257231,89.3828574,92.4307242
72.7264939,82.0698805,68.5316362,86.0395176,87.276599,79.9671449,89.9835371,93.4233718
77.6773796,84.936657,75.4436435,89.8145182,90.418891,79.5858289,91.8389903,91.515389
78.7305567,82.9821967,71.8035252,85.3077653,86.0841444,82.4621525,89.8258457,92.1176389
74.6626718,83.0234281,78.8067863,86.6207348,89.1686016,80.9255799,93.0392251,93.9223347
80.2272442,84.2252119,78.4066836,87.988099,92.3718529,83.2210552,90.9106959,91.5247384
83.4983883,85.9753981,68.6946777,84.4037554,88.1168004,84.2129218,88.7748632,89.3111747
78.3586476,81.9987053,76.0411792,85.1519022,88.5083954,77.8545137,90.487897,92.0478495
83.4130398,84.4366442,82.7365102,87.998504,91.3018023,81.4338488,91.7083772,90.9567413
75.9894026,84.5153295,72.2349805,83.3239862,88.9128835,78.4534179,92.1602453,92.4262414
76.7187189,85.1238883,72.8109712,87.1248712,87.5443959,82.7202429,89.6565889,91.7724807
81.5380885,82.6846822,69.1306168,86.2224761,91.3643241,83.1656818,90.0936737,90.1655432
79.4605321,84.9680489,72.7338368,84.2756391,89.5830142,80.2723421,89.8940179,88.2288758
76.4718481,88.082447,69.0916382,85.0839523,87.844379,77.2362861,89.1154155,90.8582015
"""]
if __name__ == "__main__":
    main()
