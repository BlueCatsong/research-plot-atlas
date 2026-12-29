"""排序棒棒糖与重复观测  /  Ranked lollipops with replicates   ·   lollipop
以全体均值为参照，对齐每组样本、均值和离散程度
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_lollipop.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   ember   ·   每列为一种方法，每行是一次独立试验。
  02  工艺良品率   /   mineral   ·   每列为一种方法，每行是一次独立试验。
  03  任务完成率   /   thermal   ·   每列为一种方法，每行是一次独立试验。
  04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
  05  多站点检出率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
  06  抗扰任务完成率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
参考入口  https://www.data-to-viz.com/graph/lollipop.html  ·  https://github.com/mjskay/ggdist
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
        "palette": "ember",
        "rows": 12,
        "cols": 4,
        "seed": 1210203516,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "mineral",
        "rows": 18,
        "cols": 4,
        "seed": 1361800390,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "thermal",
        "rows": 24,
        "cols": 4,
        "seed": 640441424,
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
        "seed": 650603,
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
        "seed": 650604,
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
        "seed": 650605,
    },
]
KEY = "lollipop"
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
    figsize=(8.85, 4.65),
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
        sd = D.std(0, ddof=1)
        n = len(mu)
        ref = mu.mean()
        idx = np.argsort(-mu, kind="stable")
        b = rowPair(f, a, n, 0.111, 0.543, 0.05)
        a.set_xlim(spanPad(D, 0.125))
        rowFrame(a, [h[j] for j in idx], n)
        a.axvline(ref, color="#434d57", lw=1.1, ls=(0, (4, 2)))
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        scale = max(0.00001, max(sd))
        for i, j in enumerate(idx, 1):
            c = P[int(mu[j] < ref)]
            a.plot(
                [ref, mu[j]],
                [i - 0.11] * 2,
                "-",
                color=tint(c, 0.13),
                lw=2.8,
                solid_capstyle="round",
            )
            a.plot(mu[j], i - 0.11, "o", ms=9, mfc=c, mec="white", mew=0.95, zorder=5)
            a.scatter(
                D[:, j],
                i + 0.19 + swarm(D[:, j], 0.108),
                s=12,
                fc=tint(c, 0.57),
                ec=tint(c, -0.06),
                lw=0.45,
                zorder=4,
            )
            centerLabel(b, 0.155, i, f"{mu[j]:.2f}", 9.7, "center", True)
            b.barh(
                i,
                0.38 * sd[j] / scale,
                left=0.345,
                height=0.35,
                ec=tint(c, 0.13),
                fc=tint(c, 0.52),
                lw=0.75,
                zorder=3,
            )
            centerLabel(b, 0.87, i, f"{sd[j]:.2f}", 9.45)
        b.axvline(0.295, lw=0.65, color="#b9c4ce")
        panelName(a, f"Means and trials   /   overall mean {ref:.2f}")
        panelName(b, "Mean                 SD")
        a.set_xlabel(yl)
        b.set_xlabel(f"{len(D)} trials per method")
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
77.6516179,83.3125245,86.463411,93.7154349
78.8633515,85.9345077,87.0216954,92.9264547
80.1804003,86.4830417,85.1409208,92.392498
78.344553,84.6104586,86.3866642,92.3684874
79.7381861,80.225548,85.7194058,89.4005185
77.3485764,80.302045,88.1498522,95.2851964
80.0137388,84.0763972,86.7223702,91.3976698
75.0242475,86.170081,86.5103555,93.4028526
80.6209168,83.005233,87.3446175,92.5525768
81.7398103,86.4276072,88.6768409,91.2986431
76.0383766,83.8384895,88.2843866,93.7688837
80.6065577,82.0089321,89.3251871,92.2710982
""",
"""Line1,Line2,Line3,Line4
85.6371442,85.3642016,93.7581551,84.6048505
90.5277027,82.7261384,94.1920221,84.8942476
90.1253058,81.8144423,94.833572,86.5417532
92.6750122,82.5027212,95.8318775,83.0337747
94.2557029,86.842831,93.7430106,84.0006743
93.2885972,85.6156465,94.8603787,84.1577601
89.883265,83.0068326,95.514076,84.7253153
89.477561,84.0768297,91.1403913,83.6927605
86.2825818,84.2988501,91.6246018,80.0445827
92.8176005,87.014764,91.5136277,84.6224714
93.2763851,82.5600785,93.5368513,86.7827953
91.2771267,87.1542398,92.4862074,81.361795
93.3458367,86.0370646,92.8896616,85.0216782
91.8304049,86.5678606,93.6527531,87.047272
93.5274764,90.0201042,92.0748303,83.4800971
91.3213036,85.9281436,92.1490308,83.7318812
89.4539046,84.6811679,93.9417041,83.3064921
88.2277344,82.4392088,93.0404575,84.1344167
""",
"""Arm1,Arm2,Arm3,Arm4
70.1202685,82.3452928,93.5764893,85.5992844
69.193131,81.2904059,94.0063399,88.611771
71.3699395,84.1245775,93.4214497,87.3238994
69.6902245,83.077048,93.4849682,89.5765169
72.3645965,80.8914768,93.8719881,88.0631578
69.1021405,80.7315,93.6338869,83.4777584
68.4479738,81.1488739,93.5183991,90.43013
70.304653,81.8643501,92.7031248,86.896125
70.1904807,83.9019687,91.2713089,85.2260436
66.3108794,82.2937711,95.1145464,87.1226638
73.8855169,84.291168,93.020261,88.4512478
70.0179233,80.1730078,92.6876829,87.512086
70.6964801,82.2591786,93.4100922,87.0025703
73.2679717,83.3135194,94.5896879,88.7456504
74.3393137,80.3002008,93.1540164,89.5456297
71.0432041,82.3444567,90.1271915,86.3888419
67.7462365,82.0451764,93.8009748,87.4436374
70.6291728,81.0734163,91.1058286,84.4053423
72.8997176,78.3310791,94.9592423,86.8950195
73.4197395,82.5241047,92.9402501,85.9904074
73.411216,81.1754713,92.1402051,86.7599722
69.7711023,82.4559943,93.5276541,85.451851
70.730043,82.4919716,94.5345656,88.3305106
65.5934835,81.1528741,92.5730298,87.9206841
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
74.3598462,82.4142337,72.0790243,83.5090241,87.3654735,80.3190779,92.751785,88.8295268
78.4000917,86.9910845,73.8145959,86.8452084,94.3639314,80.8511314,92.6712085,91.609469
81.059387,79.9767285,72.0148781,88.3836331,89.8049448,88.0226144,91.6889594,88.6012065
79.2946337,87.1590567,73.9709257,88.1813491,89.4901121,80.4275635,90.7587279,93.0535299
76.3365022,84.073115,76.9861905,88.4882983,89.0808236,81.0407126,90.914989,92.1418189
78.8341087,86.4560773,78.7922351,87.7364144,87.804811,85.8698916,91.8067843,92.4873283
76.5292078,84.7253868,67.6968724,85.5620276,93.9283772,81.3663198,87.8544476,94.6135198
77.2443427,81.1705437,72.0717081,85.7652952,90.9099766,80.4170907,91.0852282,92.2791586
82.9498379,86.0439894,69.7690374,88.1192119,91.5419002,82.1013349,91.0615784,93.6148022
82.0410875,84.2571392,73.1939326,84.4421813,86.1505602,85.1412739,89.3128826,94.8526581
80.1089825,85.8823077,78.5891412,87.2225603,91.1433478,82.8676714,90.4639387,90.4414845
81.4462585,84.912659,75.2979895,85.8822882,88.6480835,79.9632872,91.4064544,93.3327091
83.8218109,80.4723296,76.801054,87.7047404,91.4684493,79.4942345,90.2264831,90.9836104
83.6303713,88.2117119,79.1281238,85.0250183,88.2224683,86.9910625,89.7517068,90.9781229
84.550218,85.5571101,70.6681937,86.2848421,89.4760088,82.5090261,89.7838965,92.8188447
77.0114263,85.9210822,73.8942878,87.0839255,87.0386736,82.9884168,90.3011169,88.4970133
86.436665,86.25102,70.4601246,86.3088955,87.7722504,85.6675396,90.2406064,93.600858
79.4542306,79.5834129,76.4619936,86.4171131,89.0562965,82.4926379,91.6145658,91.0563908
73.9710282,81.2387005,69.8254995,86.6076606,87.1919477,84.0050988,90.7153675,90.822771
78.5304577,80.1774902,66.070409,89.1235845,94.3054534,78.8554825,89.3543468,90.0932705
78.7576322,84.2142446,71.6023193,87.7042741,92.7681397,80.0347271,92.1420461,94.483605
81.8171737,85.2072634,69.0600047,88.1103392,92.169051,83.2173224,92.5881946,89.8123305
""",
"""North,West,South,East,Coast,Hills,Lake,City
84.0504012,84.1077988,73.6462866,88.3691267,88.5939019,77.3495424,89.8228084,89.8309834
78.6553917,84.3398405,70.44011,85.7859921,90.338143,82.3381013,90.5775754,91.9395811
80.4349156,76.9813544,65.4901066,87.0872784,86.4437331,86.0174722,88.0638472,96.3875052
74.2291714,91.5502469,70.4271107,86.3762465,94.5106477,82.7345588,90.2151531,93.9774869
80.4343644,84.6677006,72.2545605,88.323933,89.9122154,85.2365232,89.2066361,95.4125467
77.6100384,81.1122432,64.0556545,85.4918884,84.4051399,78.259479,88.8532786,93.4504806
77.3005322,83.6686915,69.4508301,88.17218,85.1381783,82.1715206,88.6241167,95.2563787
79.2099192,82.5751638,79.096565,84.6688097,94.0289192,73.5763012,88.2301774,95.7056004
78.5257886,78.5477659,72.2206413,84.7123291,81.9619525,79.0179735,89.2420221,95.9804244
87.3972248,88.8178498,70.6991974,88.565094,89.5449761,78.3572468,89.6643696,94.9480747
82.6773824,79.0098287,69.251932,87.1730225,90.951191,82.9642628,87.3958447,94.5221884
78.4767557,85.1662076,73.8352456,86.766669,88.1540943,81.1780526,91.0596691,94.6327352
78.8493699,87.9178016,69.2720618,84.8482908,93.0362638,83.3328159,88.4610237,95.6287479
76.2976055,84.8135175,76.4982785,85.735687,88.4018474,82.2748292,88.5825536,94.1076767
78.8399787,83.2332636,67.5720948,85.1626348,89.4236462,80.8644527,88.0575947,94.2180531
74.6434013,85.4493663,68.9294176,82.9338747,92.167627,85.2884302,89.9223723,94.419947
76.6566991,80.5578524,72.4599743,84.7384832,88.3046254,81.7467931,89.970781,92.2619409
80.3768032,83.3322931,64.3006436,85.6504957,80.6848703,81.7873269,88.4459474,94.2764321
84.7974559,88.2383158,62.2381312,87.2533228,90.5731053,85.052818,92.1545903,98.6773526
76.3878472,83.0545938,71.2350079,84.7116339,91.0460114,81.3169175,88.4771212,94.822427
78.9662814,84.3770984,72.2973442,87.0197724,89.9191155,80.5829513,90.141646,97.2777535
75.6469029,84.3819868,70.5007762,82.5104816,92.6808567,86.0906355,88.8791146,93.6365994
80.7491253,87.0592584,68.264617,86.665818,86.5932,79.9576023,88.4043297,95.8600944
76.1505708,85.2213322,68.4633077,86.0032436,89.1046912,79.6753151,91.0556558,89.5175436
77.8001712,89.3919843,69.631413,86.1956357,89.5833482,75.9595462,89.2733484,90.9074662
78.9289745,80.9813673,64.6212872,87.237171,85.9238709,77.0658329,88.0415504,95.6793863
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
71.812175,79.8484466,75.1978368,81.3755256,86.2134462,81.9415511,88.7288092,90.1946994
78.8308658,84.6449909,70.3474938,87.3054881,82.9609574,79.9120085,89.4308573,93.0205417
76.8465813,78.9810662,80.9902341,85.3480423,84.0809723,74.0118107,88.5691999,92.2753758
83.0526403,78.9524222,79.6651278,86.7597911,89.5011671,73.1202148,88.7679061,92.1049533
81.2107632,76.4582241,71.7016765,83.3748534,83.6577764,75.0622442,89.237195,94.3182536
75.0757486,81.6578189,76.5796069,89.013135,86.452686,79.2992015,86.812834,94.4506662
76.7774204,81.9562041,72.6546474,85.6513532,87.8675306,80.7235733,88.4711306,91.8303641
77.4464325,82.3825304,69.2561221,85.7838109,81.7278726,81.9370411,90.2532495,92.3400736
81.5748188,80.9931262,75.8758482,85.6072277,87.9890654,81.1745566,90.6293789,91.1821629
79.4879865,80.6533546,79.5881239,87.9459821,90.866115,78.410691,89.0633109,95.287614
78.9887563,82.8358976,71.9399025,84.6826482,87.939751,75.1985212,88.3076143,91.5999863
85.3289054,81.7922074,85.0368415,85.0821918,85.7258237,79.7480648,90.1527753,95.2383563
83.9239478,84.2976561,73.9850357,87.3245212,90.8631736,78.5047531,90.7457912,94.4857543
77.3158966,79.1247828,75.393412,85.386105,87.8035106,79.7474329,89.1236171,94.4466394
81.2274187,84.2705754,71.3647064,83.5898764,88.8591059,81.0940255,89.2446711,93.3879086
78.5678936,82.3082597,82.3840401,87.0714728,88.7573152,82.1793587,89.2563696,95.4849116
81.1938683,79.6369302,70.9438641,86.8130372,90.7502715,77.5420281,87.4181424,95.1415072
82.6857247,83.3141361,68.831343,84.4933664,92.7011422,77.7386839,90.3585186,93.3702524
77.7914637,82.845062,71.6845766,83.5477433,83.5136654,82.5532225,87.9614823,91.3101057
80.936628,80.9174924,71.9566102,84.8133556,91.5226142,79.4861137,88.6229446,91.8671636
72.5598398,79.1822414,74.8454579,84.6809054,85.5222572,73.3597991,90.2870247,94.6275493
79.4998413,83.4699783,79.9189795,82.4520732,82.1810284,74.9752191,89.7844008,92.2573567
80.0576656,86.590428,70.629135,86.9138608,89.7424292,80.439427,90.6139317,94.7833045
79.8059883,80.8139119,72.125435,88.0499757,91.6607087,83.1005,88.6109659,94.2506679
78.9205099,86.9979107,70.559708,84.6691976,87.0978528,77.2087929,91.0987099,91.689367
78.8124101,82.3784326,74.1118775,84.0125883,81.2058355,75.832022,91.0539112,96.2031851
79.0745943,86.8994502,71.1872841,86.4791823,83.3289767,83.4240242,91.7707372,94.4565866
74.8115526,77.0465501,68.5482347,89.1184057,85.994522,80.3438935,88.904494,95.3547621
71.7791952,83.7276234,72.2082057,86.6829255,88.2206116,78.5935475,88.2034835,92.5814727
74.7640881,85.8038855,69.8085918,86.6516474,85.946663,78.0848264,88.5973232,93.9389574
"""]
if __name__ == "__main__":
    main()
