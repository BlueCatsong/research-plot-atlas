"""两两胜率与平均胜率  /  Pairwise win fractions   ·   win_matrix
同任务逐对比较，平局计半，主对角线留空
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_win_matrix.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  跨域识别   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
  02  多工况合格率   /   ember   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
  03  导航任务成功率   /   bloom   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
  04  多模型识别率   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
  05  多站点检出率   /   mineral   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
  06  抗扰任务完成率   /   spectrum   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
参考入口  https://github.com/jokergoo/ComplexHeatmap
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
        "name": "跨域识别",
        "x": "Task",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "fusion",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652400,
    },
    {
        "name": "多工况合格率",
        "x": "Task",
        "y": "Yield (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "ember",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652401,
    },
    {
        "name": "导航任务成功率",
        "x": "Task",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "bloom",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652402,
    },
    {
        "name": "多模型识别率",
        "x": "Task",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "fusion",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652403,
    },
    {
        "name": "多站点检出率",
        "x": "Task",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "mineral",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652404,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Task",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "spectrum",
        "rows": 32,
        "cols": 8,
        "note": "每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。",
        "seed": 652405,
    },
]
KEY = "win_matrix"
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
    figsize=(8.7, 5.3),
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
        nt = len(D)
        if n < 2:
            raise ValueError("At least two methods required")
        W = np.zeros((n, n))
        for i in range(n):
            W[i] = np.mean((D[:, [i]] > D) + 0.5 * (D[:, [i]] == D), axis=0)
        mean = (W.sum(1) - 0.5) / (n - 1)
        idx = np.argsort(-mean, kind="stable")
        b = rowPair(f, a, n, 0.101, 0.567, 0.052)
        labs = [h[j] for j in idx]
        a.set(
            xlim=(0.5, n + 0.5),
            ylim=(n + 0.5, 0.5),
            xticks=range(1, n + 1),
            xticklabels=labs,
            yticks=range(1, n + 1),
            yticklabels=labs,
        )
        a.tick_params(length=0, pad=6, labelsize=9.45)
        a.grid(False)
        b.set_xlim(0, 1.35)
        b.set_xticks([0, 0.5, 1])
        rowFrame(b, None, n, False)
        b.axvline(0.5, ls="--", color="#4c5966", lw=0.95, zorder=2)
        for i, j in enumerate(idx, 1):
            for k, l in enumerate(idx, 1):
                if j == l:
                    continue
                v = W[j, l]
                col = tint(P[int(v < 0.5)], 0.96 - 1.17 * abs(v - 0.5))
                a.add_patch(
                    Rectangle((k - 0.49, i - 0.49), 0.98, 0.98, ec="white", fc=col, lw=0.9)
                )
                centerLabel(a, k, i, f"{v*100:.0f}", 9.6)
            c = P[int(mean[j] < 0.5)]
            b.barh(i, mean[j], height=0.57, ec=c, fc=tint(c, 0.23), lw=0.8)
            centerLabel(b, 1.17, i, f"{mean[j]:.1%}", 9.15, "center", True)
        panelName(a, "Row wins against column (%)")
        panelName(b, "Mean win rate")
        a.set_xlabel(f"{nt} tasks   /   each tie counts as half a win", fontsize=10)
        b.set_xlabel("Win fraction", fontsize=10)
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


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
SAMPLES = ["""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
79.1,81,74,86.9,81.6,70.9,86.6,87.5
81.9,79.2,87.9,88.6,87.5,85,80.5,86.9
80.4,78,74.6,92.2,78.9,79.3,79.8,80.6
86.9,88.8,80.3,90.1,88.1,76.6,80.9,97
87.4,85,79.2,94.6,93.5,79.6,83.9,91.6
76.2,84.2,78.8,81,91.7,83,84.2,78.4
79.3,84.6,83.5,83.4,88.1,74.1,83.4,89.6
78.5,81.1,72.6,97,87.1,78.7,86.1,93.6
74.3,82.3,75.8,87,86.5,86.9,90,91
86.7,79.1,79.7,87.7,84.7,80,83.9,98.8
82.6,78.6,83.4,79.5,87.7,75.5,81.6,83.8
85.7,86.8,87.5,93.7,84,81.2,79.5,79.2
81.7,75.2,82.1,83,86.9,82.8,75.9,91.8
74.1,82,79.8,87,84.1,88.4,83.5,98
78.3,84.3,73.9,90.2,80.6,81.1,83.3,93.9
79.3,79.7,81.4,95.7,80,74,89.6,88.9
76.8,86.5,83.2,84.6,89.4,74.4,82,82.1
90.3,84.4,72.8,81,79.3,87.1,81,93.4
87,80.6,78,79.8,89.8,85,81.3,93.9
80.7,92.5,80.3,82.2,76.3,84.9,76.8,86.5
82.8,82.9,81.1,87.2,90.4,79.4,87.8,89.4
70.4,85.5,77.4,94.2,91,84.3,75.5,88.1
85.5,81,75.2,80.4,84.5,74.8,88,91.8
79,80.9,75.3,91.9,85.3,74.7,84.9,89.4
85.2,88.1,81.7,85.1,81.9,74.3,88.4,81.4
91.1,86.1,74.4,86.7,85.1,75.8,84.6,86
91.4,72.9,82,85.9,82.1,84.2,75,83.7
78.3,76.3,79.5,84,91.2,80.2,83.6,77.9
79.4,84.7,75.5,85.5,93.2,80.6,76.6,84.7
78.9,87.2,79.7,82.1,81.7,76.9,82.1,87.8
87.7,76.6,77.2,89.6,81.6,75.3,81.1,90.7
71.4,86.8,76,93.6,77.2,71.9,84.2,82.2
""",
"""North,West,South,East,Coast,Hills,Lake,City
70,80,76,83.1,78.8,90,78.1,91.1
75.7,73.1,88,83.4,95.2,86.3,86.5,98.9
88.5,78.1,84.7,84.6,85.1,85.1,85.1,83.3
82.2,83.8,81.2,86.9,84.1,79.2,83.1,85.7
80.2,82.2,82.2,87.1,90.9,73.3,83.2,87.8
78.2,80,78.4,81.7,83.4,84.9,81.7,97.7
87,82.3,80,83.8,84.9,79.1,86.4,81.9
88.9,80.2,82.3,78.1,94.9,83.1,84.4,90.9
76.9,74.5,77.2,91.6,86.9,93.4,73.6,79.1
83.8,84.4,78.9,78.7,78,74.2,76.8,88.9
79.4,71.5,83.6,85.9,86.9,80.5,84,84.8
81.6,80,86.9,88.4,84.4,69.2,72.1,82
77.7,77.5,78.2,89,82.9,76.4,72.1,92.7
82.2,77.2,77,88.5,93.2,69.1,88.6,86.5
79.5,81.9,78.6,85.5,83.4,75.7,75.3,84.8
77.7,78.7,78.3,82.4,80,81,80.3,99
82.5,81,81.6,90.2,87.3,81.1,86.4,83.5
80.6,81.8,82.2,83.8,84.1,79.2,80.2,88.2
81.6,77.4,77.9,80,82.6,80.9,85.8,95.7
79.5,76.9,83.6,85.6,88.5,77,82.2,86.5
93.4,84.3,86.6,91.5,83,83.7,89.5,92.4
76.1,73.9,78.7,84,85.5,75,89.4,84.7
82.3,71.3,73.8,72.4,85.7,79.5,85.2,81.5
83.3,87.2,76.6,83,92.9,78.5,85.8,75.1
87.2,85.8,67.9,82,92,87.3,77.3,81.4
76.3,76.4,79.5,80.7,81.8,77.8,72.2,91.5
85.2,85.9,75.5,82.9,80.3,74.7,75.9,96.3
79.7,87.3,80.6,83.9,81.6,76.1,78,87.4
85.3,86.5,75.1,82.8,76.2,85.5,85.8,93.1
84.1,97,75.6,89.1,75.3,92.3,83.2,86
90.2,79.9,82.6,89.6,91.6,75.7,79.8,88.6
74.4,87.1,82.4,90.4,89.6,75.6,73.1,84.1
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
89.4,78.6,80.3,92.4,75.5,89.8,83.6,86.6
79.4,82.4,78.6,86.2,99,79.6,86.8,87.2
83.5,86,69.9,84.1,92.8,75.7,85.3,83.7
75.9,90.2,79.9,82,83.5,80.7,83.5,92.7
82,73.1,78.5,86.9,85.2,71.3,75.9,98.5
76.2,81.2,84.3,88.2,87.3,76.8,72.4,83
96.7,81.2,76.9,86.4,88.7,75.5,84.5,93.9
72.7,86.9,95.1,75.9,90.6,75.2,76,91.6
88.3,84.4,86.3,81,82.9,82.1,87.2,92.3
87.4,85.6,82.3,89.2,82.6,88.3,82.4,80.8
85.1,91.9,79,80.1,78.8,80,82.8,86.5
79.7,91,84.2,87.5,92.1,85.1,80.7,89
82.3,81,83,91.6,82.2,68.2,82.8,87.5
79.5,83.2,77.4,86.1,82.1,76.5,85.4,90.5
83.2,78.8,83.9,83.2,81,85.3,83.8,87
85.8,88.5,82.2,84.7,86.5,87.1,75.9,87.8
80.6,81.6,85,85.7,87.9,77.6,87.7,86.1
82.4,71.7,71.3,82.6,93.1,80.3,78.9,85.6
85.6,85.4,76,79.7,80,87.6,89,96.1
75.6,82.1,84.6,84.8,83.1,80.1,88.3,87.7
82.1,86,66.3,83.1,82.8,75.2,87,84.8
83.7,87.3,78,87.1,87,78.7,77.3,79
77.5,88.6,83.5,80.8,85.5,80.4,86,89.9
84.4,75.6,65.3,79.3,81,77.3,79.4,90.8
84,82,73.3,87.9,82,90.3,82.6,92.5
75.7,84.8,74.5,80.5,86.2,88.4,79.1,88.3
79.5,87.7,81.5,91.6,79.5,81.5,84.7,94.6
81.5,88.1,74.7,83.8,75.4,80.3,88.5,91.2
76.5,90.9,81.4,88.3,93.9,75.8,92.7,89.3
74.5,77.4,84.2,88.6,79.1,89,89.2,92.9
77.7,76.4,75.3,90.4,89.6,80.3,90.9,94.9
79.2,84.5,78.5,81.1,80.3,83.3,83.2,99
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
78.7,78.2,83.6,89,88.2,79.8,82.4,88.9
79.9,77,81.7,84.2,87.5,77.4,78.8,80.1
79.6,86,84.1,81.1,78.2,74.5,77.5,81
75.6,80.9,78.8,89.8,76.2,82.9,84.7,98.2
74.5,90.3,83.1,89.4,78.9,82.6,75.2,92.8
86.5,76,85.6,83.6,76,77.8,84.1,88.3
75.9,85.9,80.6,87,88.9,91.3,91.8,79.8
75.4,85.1,66.2,85.7,72.6,80.4,87.1,86.4
78.2,84.5,74.7,90.1,85.3,75.8,78.9,87.3
78.2,80.3,78,92,79.4,81.9,73.8,99
88.3,83.6,77.3,99,80.3,86.6,71.9,91.4
76.6,81.4,68.4,78.9,80.1,79.4,82.4,96.2
82,76.1,84.1,84,80.2,73.4,92.8,93.6
77.2,82.2,83.3,87.1,92.9,83.1,81.9,84.2
87.7,88.9,78.8,82.6,92,74.8,81.1,89.5
75.6,79,79.9,92.3,85.8,86.4,92.9,83.9
81.5,82.6,80.3,90.4,77.8,72.6,79.8,87.2
79.2,84.2,81.5,91.5,82.7,77,69.9,85.3
80.7,82.8,82.2,85.8,92.3,82.8,79.7,89.4
93.6,82.8,82.5,90.8,88.8,78.7,84.1,85.7
76.1,81.8,75.2,87.9,81.3,83.8,77.6,86.6
81.8,80,80.8,91.1,79.8,82.6,80.4,85.5
81.5,79.6,83.4,83.9,81.3,80.5,75.6,93.8
88.8,89.7,83.7,83.4,83.5,79.7,87.7,82.3
90,84.2,76.1,88.3,86.7,71.9,84.6,79.2
84.2,88.9,78.1,85.6,82.8,78.1,81.2,83.9
79.1,86.9,73.9,77.8,86.6,81.5,86.2,96.2
80.1,68.1,74.9,85.6,86.7,78.4,76.6,91.4
81.8,81.6,87.4,80.6,83.3,79.5,79.6,86.3
82,79.9,79.7,87.4,92.8,77.6,80.1,86.4
78.1,77.5,88.6,76,86.7,86.8,77.5,93.6
79.6,79.8,82.7,77.7,85,87,80.9,90.2
""",
"""North,West,South,East,Coast,Hills,Lake,City
82.8,82.4,79.8,85.6,86.7,86,94.3,88.3
81.7,81.7,83.7,83,84,73.9,80.1,95.6
78.6,83.7,80.3,89.9,89.6,79.6,81,91.7
78.4,74.2,79.7,97,85.8,80.9,88.8,89.9
82.8,78.6,75.4,93.5,79.1,86,82.3,86.5
79.9,93,71.4,88.9,87.3,77.1,74.9,89.3
81.3,92.1,74.9,85.1,83.9,82.9,90.1,87.6
79.5,79.3,76.9,81.7,85,84.1,86.8,75.8
87,81.5,72.7,85.2,83,78.2,73.7,89.4
87.3,92.2,75.8,87.2,78.7,81,83.3,94.6
79.3,76.7,82.2,90.8,82.4,81.3,88.2,88
79,84,72.4,84.3,85.2,78.8,91.5,87.9
77.7,80.7,72.8,84,86.3,80.9,84.9,84.7
82.7,78.7,82.2,90.6,80.4,69.1,85.8,83.1
77.6,73.4,80.4,86.9,81.2,86.4,84.4,91.9
90.1,82.9,78.8,82.5,86.4,84.4,84.5,91
75.8,86.9,73,89.3,80.5,75.9,78.7,86.8
76.3,82.4,82,86.2,79.5,79.3,88.3,84.6
88.2,94,83.6,84.8,80.8,85.8,83,83.3
77,80.8,83,90.2,88.1,87,84.9,81.4
83,87.1,79.3,81.8,83.7,73.1,75.1,82.9
75.7,80.2,86.6,95.8,91.6,83,79.4,83.2
69.3,83.1,73.7,91.5,83.5,75.6,82.4,85.9
82.3,81.9,73.8,85.4,91.1,85.1,80.7,80.4
80.1,91.9,83.5,88.9,88,77.6,76.7,85.5
88,74.1,74.1,84.7,83.6,82.8,86.1,92.3
81.5,98,76.7,81.1,87.8,83.3,84.6,83
74.4,81.5,80.1,87.5,86.2,80.3,91.2,89.3
85.6,80.9,82.5,85.2,79.3,83,78.6,88.4
82.6,87.2,80.2,76.3,91.4,78.6,86,95.7
92.9,82.4,76.3,80.7,78.6,78,84.1,87.7
81.3,77.8,80.6,91.8,98.3,83.4,71.9,74.4
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
75.3,76.7,81.8,85.4,94.2,88.6,88.8,95.4
85.9,91.5,91.7,83.8,81.4,76.3,70.1,81
80,81,78.8,90.7,85.5,86,90.9,86.8
77.6,86.3,79,80.6,89,69.8,85.2,93.1
80.1,79.4,79.1,99,91.2,94.1,84.6,85.8
76.9,84.8,85.8,86.9,80.5,79.1,87.1,87.7
87.3,81.7,77,97.2,85.9,77.8,84,83.7
74.7,78,74,83.4,83.1,72.8,86.4,79.6
80.6,85.6,69.8,85.9,86.4,72.4,85.4,84.5
90.9,80.9,87.2,90.4,87.3,82.6,90.2,93.8
76.6,79.3,85.9,84.7,79.4,82.9,83.3,76.2
85.9,77.8,81.1,83.8,83.5,79.7,82.8,82.5
74.6,81.3,77.5,82.4,94.1,85.3,82,90.2
90.8,89.5,81.9,93.1,81.2,79.4,81.6,81.4
74.5,82.6,84.3,88.5,86.3,77.7,79,91.9
91.4,87.8,72.6,87.9,90,77.9,83.5,82.8
73.2,88,74.1,86.3,75,88.3,79.7,85.8
83.2,87,76.7,79.2,87.8,74.9,78.3,87.5
76.2,73.8,75.9,85.1,88.8,82.4,83.7,93.7
83.3,84.7,83.7,85.7,81.1,75.4,76.8,83.3
86.7,88.8,75.7,85.1,81.8,85.7,88.2,85.5
84.7,80,79.6,79.8,73.4,81.3,79.6,84.7
83.2,73.5,75.2,87.9,85.4,83.6,84,88
79.5,81.4,80.1,82.9,79,77,85.7,78.4
85,80.4,86.2,84.9,86,72.8,76.9,83.6
74.6,79.8,80.8,88.9,77.4,90.1,79.1,88.6
83.7,83,78.9,85.6,82.6,70.3,81.4,81.3
88.7,82.6,88.1,85.1,80.9,77.5,74.6,89.9
79.2,90.3,86.1,90.2,85.6,80.3,79.4,95.5
85.6,81.5,77.5,88.5,78.4,67.8,76.6,93.5
88.6,85.7,76.2,84.8,80,71.1,73.6,87.2
81,89.2,84.7,83.5,88.6,78,81.8,86.9
"""]
if __name__ == "__main__":
    main()
