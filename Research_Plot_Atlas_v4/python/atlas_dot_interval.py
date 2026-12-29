"""点区间与森林读数表  /  Dot intervals with estimates   ·   dot_interval
独立重复观测、均值和 95% t 区间，逐行对齐读数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_dot_interval.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   thermal   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  02  工艺良品率   /   fusion   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  03  任务完成率   /   bloom   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  04  多模型识别率   /   ember   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  05  多站点检出率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
  06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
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
        "name": "准确率评测",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["CNN", "SVM", "LSTM", "Fusion"],
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "thermal",
        "rows": 12,
        "cols": 4,
        "seed": 1343067042,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "fusion",
        "rows": 18,
        "cols": 4,
        "seed": 1225048600,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "bloom",
        "rows": 24,
        "cols": 4,
        "seed": 1040446094,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "ember",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 651003,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "bloom",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 651004,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "fusion",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 651005,
    },
]
KEY = "dot_interval"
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
    figsize=(8.95, 4.65),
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
        mu = D.mean(0)
        n = len(h)
        err = intervalWidth(D)
        idx = np.argsort(-mu, kind="stable")
        b = rowPair(f, a, n, 0.109, 0.504, 0.042)
        a.set_xlim(spanPad(np.r_[D.ravel(), mu - err, mu + err], 0.084))
        rowFrame(a, [h[j] for j in idx], n)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        for i, j in enumerate(idx, 1):
            c = P[0]
            v = mu[j]
            a.scatter(
                D[:, j],
                i + swarm(D[:, j], 0.255),
                s=15,
                lw=0.6,
                ec=tint(c, 0.31),
                fc=tint(c, 0.77),
                zorder=2,
            )
            a.errorbar(
                v,
                i,
                xerr=err[j],
                fmt="s",
                color=tint(c, -0.21),
                ms=6.2,
                mfc=c,
                mew=1.35,
                capsize=4,
                lw=2,
                zorder=4,
            )
            centerLabel(b, 0.155, i, f"{v:.2f}", 10, "center", True)
            centerLabel(b, 0.595, i, f"[{v-err[j]:.2f},  {v+err[j]:.2f}]", 9.65)
            centerLabel(b, 0.922, i, str(len(D)), 9.65)
        for x0 in [0.305, 0.847]:
            b.axvline(x0, lw=0.65, color="#b9c4ce")
        panelName(a, "Individual trials and mean estimates")
        panelName(b, "Mean            95% CI             n")
        a.set_xlabel(yl)
        b.set_xlabel("Two-sided t intervals", fontsize=10)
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
73.5955919,83.6557603,88.8715579,93.9738958
81.9146169,86.0492491,86.743759,92.2078199
79.2460232,87.3941539,83.58224,89.5227232
79.7697585,83.0184508,87.2961509,96.5674972
76.2291501,82.5990224,87.6928516,92.6467437
77.8618221,83.7292011,86.5967297,90.8876822
80.4105274,85.6023421,86.8779833,91.474217
79.4186207,83.5020748,87.1713615,92.3502624
79.8331177,81.6114058,89.8844041,95.1945508
77.6811524,84.8662524,86.4991693,94.2732109
79.5525225,84.6251278,88.2650607,94.2016523
78.5286726,86.8399999,87.6028294,92.2969093
""",
"""Line1,Line2,Line3,Line4
90.0456634,84.9197892,93.3775819,83.0998732
90.2488961,87.4663057,92.9658377,85.0583772
86.491601,86.4813708,91.4494735,83.9720624
90.4668922,86.439836,91.7507102,81.503561
90.3954637,89.6519921,94.1297829,82.0423786
93.1086429,86.8199254,93.1808086,81.6335484
90.6507801,82.1761111,92.8782831,86.0957568
94.3348706,85.9242948,93.5904826,83.397291
93.7043865,83.2739468,94.3945657,83.7796411
89.5139289,85.4161321,91.8828611,85.484906
89.9694393,82.7652057,92.096491,81.4976992
92.4117943,84.4810265,91.1444911,84.2053911
88.3346653,84.4208034,91.2648243,86.0133635
94.2421177,84.3271649,93.6934596,82.879916
90.620856,86.0018996,93.2457572,85.65927
90.3329106,85.3992599,93.4327949,83.4871679
90.971592,83.8476882,92.9847171,80.738477
92.4061279,84.7296852,94.1664175,85.8023579
""",
"""Arm1,Arm2,Arm3,Arm4
71.4471216,80.0234999,92.6926258,89.7678375
70.5062815,78.7886822,94.7824335,84.9113096
67.1615196,81.7920452,90.5364823,84.0592129
68.8859375,83.1918264,90.6223407,87.4943419
70.5040049,81.8325352,94.1034913,90.5280049
70.3682474,80.4019936,92.5040547,87.7597093
75.1804618,82.1725819,92.6380863,89.7012437
68.2852246,80.6265313,94.002518,87.0385254
67.7334895,81.0516932,92.7046961,87.1562363
70.9335898,81.7409702,91.3634858,93.8117418
69.9336977,82.0842711,91.3150432,89.1313005
73.9176166,79.0586845,92.9542971,86.053297
70.0622331,79.7421777,94.5016596,88.1419517
66.5228269,84.0709701,94.1897934,88.5122169
71.1816784,78.4125974,92.4359055,89.7792406
72.3078182,80.0821227,90.7151945,89.2864508
70.0946888,81.7067347,92.6859024,86.8545462
68.9758583,81.1661711,92.4007635,88.7027162
70.7375946,81.587106,93.6293501,84.8197323
70.774712,81.0887496,91.4298371,90.3752397
67.9133346,82.8496042,94.5981142,85.6015738
71.0586481,82.3460926,90.9477794,91.7926244
70.8150379,86.8712949,93.4157221,88.862084
71.3248726,80.9546439,93.2070959,84.5120553
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
76.5463218,81.9039856,78.4882001,84.3620525,88.1619061,76.5341124,91.0813498,90.9619212
77.5982695,84.6213439,69.5640166,86.0280922,91.7708517,84.9610563,90.4572281,90.4531721
78.5519188,85.0963988,67.2416693,84.4058291,86.8100342,81.1239918,89.6355447,90.4728273
76.9189475,86.1728049,76.3348233,84.6511307,92.4106593,82.5408796,87.1514324,94.6444304
81.266265,80.4956307,71.1427949,83.7146392,86.8094944,77.9478546,90.5131702,90.463601
77.8926002,81.284558,74.2350995,83.8989407,92.669481,79.9017915,88.8310464,93.6108609
74.9326758,81.2874685,75.2602861,86.1159043,89.1324137,89.6901681,89.9235743,91.5270784
79.8653121,83.4314787,72.3459478,90.5724922,92.7066087,86.2110079,89.4290167,90.4522656
77.8320721,83.6286604,71.0403794,82.9741813,87.4719424,78.8242827,87.2610125,94.018309
81.5841131,87.5547199,72.5750656,86.7719276,88.7942662,82.0502135,88.5757937,92.8705333
77.2080486,84.79193,69.0416287,85.368483,87.18919,81.1055421,92.4806347,90.5038915
79.4685413,80.0029151,66.1503556,86.5964281,88.331004,83.2232068,90.323047,91.6453422
81.6687063,86.2169257,78.1169535,85.9784776,95.387639,82.7044554,88.7133394,92.8075434
80.0058042,82.5764197,76.7269935,86.058402,89.0550277,81.6910198,90.9536158,92.6465847
72.3791753,81.7965347,68.7106758,82.8081516,97.5310287,84.646435,90.9157209,94.359987
80.8809434,84.4428785,74.2170374,88.7430142,86.9109538,87.6180184,88.4483941,94.0818665
77.4356857,81.3920674,72.7145402,85.1514288,88.1174936,84.099049,89.444933,96.3369357
76.6915116,83.6642461,74.2061771,87.6526643,87.8715348,76.8859592,87.9116257,91.5489275
77.9380345,85.1147999,69.5816667,86.3187489,88.7544907,80.3913808,88.9432109,93.3678763
77.1561322,84.0680179,71.9085245,83.9613729,86.4881474,81.9660112,89.8138553,92.6278868
79.9230319,88.3824375,73.7410576,85.9672755,84.9440015,87.6861495,92.1575016,91.7452524
80.5340063,82.6036388,73.6312661,83.5489233,89.4013238,86.9502145,92.4173547,92.0076924
""",
"""North,West,South,East,Coast,Hills,Lake,City
72.2386966,84.2989128,72.1428597,82.2329779,90.1852609,80.9808157,88.8140555,92.2290434
80.107529,87.5328713,74.5681218,86.5356947,87.5252398,82.025811,90.5510433,91.2415745
77.4717749,80.5380391,80.0643945,85.355021,86.4886368,79.979729,92.7684619,94.0024649
73.6812892,83.3653338,76.9626882,86.0478764,88.2022818,83.2908651,92.2180316,90.8164902
74.1673197,83.5345465,78.0624853,87.5372149,88.4798526,85.2182376,87.7247667,93.4346516
78.66123,83.3536706,72.6469631,85.4571084,87.1093302,84.0638626,92.9145211,94.2397277
79.9056296,82.0742239,68.0723587,87.01882,84.2976096,79.5181438,89.510643,90.5218197
78.9065055,80.7698147,68.5483582,83.528001,91.7476869,83.3337426,90.024019,91.502349
78.0157918,85.6994444,76.0987442,83.6348924,88.9704989,85.7238414,90.8784602,93.3538384
76.9213258,82.2706741,77.3911476,83.4319644,86.0006136,87.3937425,92.5495528,91.0720986
77.3926101,84.6061568,69.9299464,83.8069051,88.3161789,84.0620935,91.8822515,90.4487344
78.7184865,81.899547,78.8084538,82.8890048,87.7543204,83.8543899,88.6101107,93.7185761
77.7670477,80.6947509,73.4188856,83.7188045,87.0274192,83.697048,88.6642228,90.6455266
74.499834,83.3472204,74.7796915,86.035321,85.8460831,91.7217883,90.8469224,92.9905744
80.258597,90.8040883,77.4999464,84.1971577,86.6483091,83.7635729,90.9844204,91.9245252
83.5429941,82.841186,76.5331888,83.9526823,89.7388708,82.9871343,90.6929577,93.6523948
76.9464037,86.6008833,81.8025643,86.615122,87.5956854,77.4907842,89.5833226,86.6207545
76.18623,83.254641,82.650817,81.6907784,87.1899979,84.8147493,91.0101589,91.5970361
78.4292345,89.181074,71.4708377,86.2397903,87.5057775,79.8049394,91.2961004,90.7805952
69.6730931,88.4612574,75.0274504,88.2912986,90.3956401,81.8611678,88.0144208,91.8218401
74.9899212,85.0330959,71.1500082,85.7161628,86.7434872,85.6796454,92.8599755,93.1467383
79.309507,77.6329983,64.6295432,83.1858398,86.1998388,85.6466467,90.5570738,93.8540321
81.473871,88.6420653,70.7138119,85.4697369,90.0750789,81.4033324,91.0237912,93.1335241
67.5546609,80.1072459,77.8888127,84.8302909,89.97813,80.5251677,90.8937005,94.585528
83.0512772,77.5478313,71.0705142,88.3856031,83.6558233,77.6289444,88.569544,91.2946011
74.7205708,82.8062617,77.4463855,84.9072979,89.7417557,81.9432458,90.7331153,91.764981
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
75.6903669,84.8830873,72.5134901,84.9192031,83.9023504,79.7508941,90.3402949,91.0351696
76.7341028,84.3454047,77.8667278,85.8250956,83.5417906,78.6702086,93.275905,92.8781974
75.4453002,85.640258,73.72315,86.8338786,82.206763,84.9706476,86.6610863,93.5146279
67.9454074,85.698488,70.7295958,81.5149107,84.3031793,83.4155963,89.9766932,94.8845101
76.7341861,83.944337,74.7641601,84.523761,86.2148578,84.8810765,89.8158655,92.2651849
80.0517894,83.6279521,82.455705,85.5967759,89.7272603,75.9928638,87.9009851,92.3464977
79.4479574,85.0178276,81.8348126,88.2137379,89.2518803,79.4991038,91.4050427,93.0697099
77.2922865,83.4032185,72.8088732,88.4486767,86.7908748,83.7376704,91.868933,93.0702543
77.963943,88.7082945,72.1933799,84.6649143,87.0331854,77.2571342,90.6141306,94.6522196
75.8464563,82.2040584,73.763181,83.8161192,90.3502732,83.9817762,90.623808,97.0446365
68.9975007,81.9599766,71.5490628,85.7440963,81.8648552,85.6063655,90.2746558,92.6637221
74.7627373,84.1863852,73.7562705,83.4271992,83.834998,86.8596875,91.6847105,94.9656756
73.5522688,84.1066933,75.5801964,81.5358922,92.4033862,82.5985061,88.4021326,94.2934059
74.2019146,80.1583327,78.6476664,88.0777315,90.1360591,80.4104185,88.3282263,93.8401282
80.5797338,81.092264,79.4775671,86.6862054,90.1125209,78.8080729,89.5988669,93.5063471
77.2556215,83.3476014,78.1877207,84.189803,85.9714829,81.6364714,91.9625759,89.8940919
71.1516487,84.4754848,77.5871867,83.4969639,90.8630853,76.0824951,89.343045,94.6864132
75.2307317,84.7028558,70.9611603,82.7255344,89.901983,79.7809555,90.0164566,89.3773874
69.825468,87.9233264,81.9015333,86.9799096,92.303791,82.7141901,89.1485857,89.60001
81.0241963,87.8911934,76.0091203,85.7592631,90.9147455,82.5546352,88.1493248,93.4452188
78.7187674,82.3040978,68.3667025,85.7389756,86.8463871,82.9092229,90.3520564,95.1851541
80.1092885,88.7278901,74.0325762,84.8703533,82.0337582,73.352964,90.9769366,93.0457847
78.1785094,84.4367765,69.4987328,88.8691833,88.9046755,80.1666475,90.5294389,90.8806232
70.5866843,87.8674989,82.9195562,83.964877,88.0073462,80.1967416,88.060626,92.6660837
78.8753661,85.5106967,75.1415089,85.4620132,83.4349786,87.9370223,89.4197186,92.7799701
74.8750156,81.9900344,76.9298675,83.9401504,85.9570023,82.3509538,89.7601259,94.5487264
75.3775086,81.0373769,70.9724116,84.7331419,90.9326151,76.2192256,89.8893811,94.1654425
70.8186908,83.1711235,70.0692835,82.9216183,86.3518073,81.2907718,89.9217915,92.8711802
75.7784691,81.9716622,67.8111783,85.038728,85.975523,79.5753013,89.3218028,95.3699117
80.4234708,81.1685156,73.6436336,85.2434305,94.7954471,79.4422394,89.820064,93.5738456
"""]
if __name__ == "__main__":
    main()
