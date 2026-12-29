"""目标子弹图与分位带  /  Bullet plot and quantiles   ·   bullet
以观测范围、四分位距和均值核对目标值
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_bullet.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   tide   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
  02  工艺良品率   /   spectrum   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
  03  任务完成率   /   prism   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
  04  多模型识别率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
  05  多站点检出率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
  06  抗扰任务完成率   /   mineral   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
参考入口  https://github.com/mjskay/ggdist  ·  https://www.data-to-viz.com/graph/lollipop.html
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
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "palette": "tide",
        "rows": 12,
        "cols": 4,
        "seed": 999333274,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "palette": "spectrum",
        "rows": 18,
        "cols": 4,
        "seed": 580504608,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "palette": "prism",
        "rows": 24,
        "cols": 4,
        "seed": 1436482742,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "bloom",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "seed": 651103,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "fusion",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "seed": 651104,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "mineral",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。",
        "seed": 651105,
    },
]
KEY = "bullet"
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
    figsize=(8.5, 4.65),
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
        ref = o["reference"]
        if ref is None:
            if source is not None:
                raise ValueError("Set reference in the same units as the measurements")
            ref = 85.0
        mu = D.mean(0)
        n = len(h)
        idx = np.argsort(-mu, kind="stable")
        b = rowPair(f, a, n, 0.112, 0.531, 0.043)
        a.set_xlim(spanPad(np.r_[D.ravel(), ref], 0.074))
        rowFrame(a, [h[i] for i in idx], n, False)
        for j, k in enumerate(idx, 1):
            lo, lq, uq, hi = np.quantile(D[:, k], [0, 0.25, 0.75, 1])
            c = P[0]
            for x0, x1, ht, ff in [(lo, hi, 0.56, 0.85), (lq, uq, 0.56, 0.49)]:
                a.barh(j, x1 - x0, height=ht, left=x0, fc=tint(c, ff), ec="none", zorder=1)
            a.barh(j, mu[k] - ref, left=ref, height=0.16, fc=tint(c, -0.18), ec="none", zorder=4)
            a.plot(mu[k], j, "o", ms=5.35, mfc=tint(c, -0.18), mec="white", mew=0.85, zorder=5)
            a.plot([ref, ref], [j - 0.342, j + 0.342], color=P[1], lw=2.45, zorder=6)
        signedBars(b, mu[idx] - ref, P)
        panelName(a, "Range, middle 50% and mean")
        panelName(b, f"Mean minus target {ref:g}")
        a.set_xlabel(yl)
        b.set_xlabel(deltaUnit(yl), fontsize=10)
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


def signedBars(ax, d, P, fmt="%+.1f"):
    d = np.asarray(d).reshape(-1)
    lim = max(np.max(np.abs(d)), 1e-9)
    ax.set_xlim(-lim * 1.59, lim * 1.59)
    ax.set_xticks(np.array([-1, 0, 1]) * lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
    rowFrame(ax, None, len(d))
    ax.axvline(0, color="#37414a", lw=0.85, zorder=3)
    for i, v in enumerate(d, 1):
        rgb = P[int(v < 0)]
        ax.barh(i, v, height=0.49, color=tint(rgb, 0.15), ec=tint(rgb, -0.15), lw=0.75, zorder=2)
        centerLabel(
            ax,
            v + (0.075 if v >= 0 else -0.075) * lim,
            i,
            fmt % v,
            9,
            "left" if v >= 0 else "right",
            True,
        )


def deltaUnit(yl):
    return "Difference (percentage points)" if "%" in yl else "Difference in " + yl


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
81.3316642,86.2392639,86.632316,94.2676196
76.8950353,81.9098967,86.9571614,95.1991346
75.755127,82.8177894,86.4212371,92.7267505
77.9746199,85.2246207,87.338866,89.9906311
79.9831162,84.6786353,86.7458981,94.87853
75.7875469,80.567768,87.3681497,94.65777
77.8297914,85.3819763,87.5796444,92.8765722
76.7998343,84.0624449,87.0899637,96.1557071
79.1951046,85.2674326,86.8137255,93.0023993
68.9823283,82.9306257,86.4800726,93.5925135
76.5763282,85.8820212,87.1864291,94.2939095
76.8435737,83.1508522,85.1218016,93.2615297
""",
"""Line1,Line2,Line3,Line4
93.3517421,82.9861248,93.8036037,81.029112
87.137075,83.7613293,93.0877145,85.478799
89.3286772,87.7865728,94.5107682,85.9294621
92.2745528,81.5668385,92.965261,84.1320909
88.0166292,83.1021277,91.7753323,84.6449362
91.3452295,84.4389095,91.6918898,83.722871
92.1229807,84.8487727,91.8710345,84.3832069
94.0186673,84.3223641,91.6684567,84.1630824
87.6966983,85.8506214,95.1505397,84.0860182
91.9349257,87.4271315,95.398802,83.9414248
87.972953,83.1984212,96.5012049,81.2600157
88.9038534,85.2682194,92.8137715,83.6815632
89.923708,84.6505487,91.4284768,82.9608148
92.6697467,84.6992595,93.6506494,83.9568002
89.7312866,84.0975741,93.3371629,83.9822914
93.3744377,86.4645142,91.5232002,84.7419164
90.3680695,83.7298356,94.3112385,81.9254608
89.9622952,85.3077452,94.2908316,85.0855211
""",
"""Arm1,Arm2,Arm3,Arm4
69.2227743,83.4353573,92.989244,89.0108413
71.1765152,83.3970167,94.214322,89.1316421
70.8517988,81.9049995,90.4933169,89.411223
70.3498318,82.072814,93.3726416,88.5231032
75.0561163,82.4454809,93.692448,85.1628809
68.4968417,82.3938531,91.8830412,89.0967097
68.8623624,81.1235547,92.9164497,86.3059408
73.0373318,80.045938,94.9400552,88.3891306
69.635039,83.5794381,93.6137612,87.0810748
67.1337067,77.1744798,93.7100309,91.5294693
70.9874664,82.3301035,92.2272346,88.8809741
67.1692181,83.3712728,91.4792291,88.9159145
69.1711938,82.9759667,94.4855254,87.831623
71.5656274,83.1083037,94.7212323,87.4424283
72.3871062,82.5521118,92.4759376,87.8060045
71.7505119,84.2202123,93.3839918,88.2068967
72.1047931,79.4621413,93.4364517,84.8423764
71.9320439,81.4644929,92.2607818,88.6748272
68.691157,78.8952902,94.3173256,87.9857448
75.5606513,80.0649947,91.2759285,86.776224
65.6463215,83.0547214,91.5230278,90.420013
72.2059164,76.4822985,92.0001318,87.6413281
67.1661489,83.0931346,94.1608187,90.6197066
71.85035,81.3032921,95.0725002,88.5888473
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
73.6562195,85.4163612,73.193799,83.3308735,87.9171789,84.6646555,89.132046,92.8234362
76.926529,87.6035466,73.0855637,90.1498468,85.9943998,79.8314788,88.5906197,92.3940936
77.6688602,87.2029258,75.2418846,86.5062147,88.4505908,85.9756547,88.5856846,89.2655192
80.864362,81.8329051,74.4629915,85.2252933,87.9374041,85.0818746,90.6948179,90.3957259
77.7143852,81.2506024,68.555499,85.7220516,88.9926032,77.7262182,88.6514284,92.9657902
75.5207827,82.6515509,73.1454191,85.1129782,89.8048296,84.6774354,89.1871584,91.703557
82.0946448,85.8426514,72.7494897,83.6742677,90.6671874,82.4169541,89.9292851,94.5355122
82.391366,82.4859772,75.7351401,86.2374714,88.7744404,86.0434674,88.3964747,90.8250844
81.3502546,87.5849179,72.6059911,88.135356,85.1539485,84.9020335,88.6994149,94.7119493
81.8103737,83.2304915,73.902001,82.5453776,83.3785816,77.9073552,89.7948828,89.4835334
84.8155534,83.5525119,67.6749104,83.9016118,85.8212079,84.0831902,88.7074897,91.1809992
83.9608825,87.3903996,79.7801024,85.6741139,83.9475507,78.6270728,85.6394487,93.7148145
75.8042978,87.8799415,69.9381587,84.5656764,87.7662292,88.0307762,88.6051817,94.5062303
76.1744429,89.7155685,67.5668128,85.0566848,91.61991,71.5324235,89.1906736,90.0500939
78.3101499,86.2605281,75.6592677,86.0520686,89.8075903,82.5182108,87.3968552,93.902833
76.1517688,83.8960129,63.2563093,88.6235869,87.5825262,84.3002272,88.8246651,94.8071499
83.5457162,83.1280016,71.4236371,88.0917529,94.6220529,84.9564099,91.0159884,89.7610815
80.3206148,83.2417752,76.7399459,83.7918482,86.8915901,82.0660506,88.1375275,92.1190284
77.842214,88.3498607,65.6650312,81.9125647,87.3048587,83.2569358,86.2764617,93.8250078
79.6494346,80.5502431,70.0596618,84.8408132,89.429851,82.6807957,89.9363946,90.8601544
87.553826,84.2819217,71.5776851,83.6232491,89.3577478,76.9053551,90.2821487,92.7896781
84.3362586,82.0949551,75.5829797,85.9857555,85.217273,77.7976172,89.8363097,94.2789694
""",
"""North,West,South,East,Coast,Hills,Lake,City
83.8122142,79.9916922,71.6315372,78.7743651,88.5052094,83.9463492,88.9920289,88.3806259
74.1896656,84.8463373,72.4737861,83.4296689,84.8617396,77.3606605,87.9367093,94.3024132
76.1544689,86.1544613,75.6580864,81.7005004,93.5750907,85.2098592,89.6711009,89.5173058
75.0459664,83.365605,68.5693075,80.6436135,88.6145757,80.3418613,88.8344584,93.5992906
83.9818239,85.2612958,72.8781856,87.2674715,83.402605,84.7139718,88.5724346,92.4272026
79.171558,84.763969,76.8892471,81.1243593,89.196403,79.76126,90.3171882,93.7425838
77.3649354,88.9899711,75.1464699,82.4232847,86.3864127,82.6435449,88.659781,93.2454932
83.5331264,81.1865816,74.6816253,83.3259244,87.7177772,79.5316101,90.0797079,92.7937411
84.0513776,82.608073,70.6956874,84.090421,87.8784223,83.3268961,89.1157716,92.0016319
79.4828929,85.0021726,71.5482708,80.6504053,88.6262385,81.7396903,88.6518438,91.9852206
82.891622,84.4082674,75.2072398,82.1834526,91.4801044,81.5064857,88.4037851,92.9881157
75.8348768,82.3721094,69.7172866,80.9557921,89.8602657,80.42994,88.6349791,92.7185188
79.4646188,82.1848967,67.3314658,87.4076033,87.6200052,84.7660757,89.1363052,93.3457893
76.7768455,84.1547949,68.1154348,83.4943615,87.7045418,82.447232,87.0893924,95.5406674
81.2136665,83.3131521,73.9480041,86.3115868,90.484876,79.9979125,87.1504431,89.9077215
78.7991138,84.3913583,68.302865,82.8004029,88.1461882,84.0093558,90.4483862,95.1425135
81.9606468,85.3851241,84.7098042,80.5585624,87.1620937,76.6350967,90.4539542,88.847237
75.8300777,87.4544827,67.5090104,80.5363947,84.2943212,78.7609527,86.5540466,94.0376737
74.5184707,88.8390986,67.0512525,85.6779604,87.5473213,83.025686,87.3367262,90.9553349
77.6989297,84.5977298,74.212098,82.1637387,87.6782535,79.3699922,87.3878132,90.3131676
79.6179746,79.5467813,75.0903167,80.5717237,92.0851507,84.2746095,87.9784463,88.8108738
81.5069772,85.7879501,71.754651,83.7108233,88.3037815,79.3908864,87.7106022,91.3932917
74.9161206,84.6536439,75.7150166,85.2150807,92.9544342,79.9395702,89.2981793,89.7862536
77.7555463,82.0022176,66.0312255,83.9335148,90.6718051,81.7575568,88.2896675,91.7043741
79.7329683,83.356729,73.9019239,86.2430474,90.3444847,79.5672774,91.2324728,91.1172854
82.0464342,85.9673814,70.9356689,85.7703769,83.9631118,75.5242515,90.9657655,94.2618006
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
78.2521178,78.942562,70.2063643,86.3742901,89.3254662,80.5789307,88.6753068,89.4826496
74.8563854,83.9906672,68.0015799,84.6931092,88.8833557,83.2138211,89.3390291,93.76833
76.8722169,87.3675903,64.4228258,85.1020778,89.733413,82.7523248,89.5944707,94.5051278
77.7787081,86.7056051,67.1405351,82.9174226,85.1082421,77.7189357,91.6289115,92.6908988
75.4782282,83.5432899,71.1360653,84.514014,90.6910017,79.7984059,89.8160102,96.3444115
74.1632903,85.858793,75.1363917,83.9272331,88.3332018,77.4634,89.2458762,90.9885983
76.5425703,82.8350122,79.7272728,82.4552291,90.4639771,78.7864398,91.3894894,92.0119003
75.9704728,87.5826289,78.2433201,84.6361086,85.8749189,79.1238223,89.5996059,93.2157567
76.1373316,78.7922452,75.3403087,85.398457,92.9988203,76.6082523,89.2639829,93.4208214
77.6879335,82.7568083,65.0923819,85.4496277,90.8098363,83.0531345,93.0479334,93.0063044
79.3573225,85.174883,74.9433421,82.7510481,88.8025453,77.6208771,93.7044964,92.5173148
76.4988821,84.2731945,77.2120261,86.3880499,88.3047073,78.2653295,91.1621187,92.4889184
81.2142196,82.8219321,70.0592276,85.8444636,93.7771032,78.1612607,91.6203885,94.1631449
76.5660551,82.799378,78.311131,87.0777176,94.1080145,81.8840416,92.3704834,90.9395901
77.4460478,81.5568814,66.6617209,83.6240315,92.2058689,82.4657009,91.5390751,96.3909162
77.3635019,84.2968137,77.9396054,85.813019,90.4381145,78.796509,90.619756,91.5328589
80.1920735,80.1372319,70.6508366,86.3986411,90.8683683,77.041938,90.1114449,93.8503846
80.5491703,83.8315346,72.5742175,86.6845482,91.6172327,83.8722483,91.5446244,93.7026739
82.9775866,85.6776483,74.0832883,88.7668092,89.3206905,78.5897915,89.9975455,92.7391367
78.6025342,83.7935742,78.3895076,85.4371928,95.7538232,73.9042054,90.1460156,89.4493092
74.0086566,81.6307253,75.5631653,86.796702,90.0628869,87.0069827,93.5743663,91.1084533
76.2811493,81.6381489,74.9323615,86.247423,88.9867481,75.9957296,92.0516105,91.6488968
74.8345594,78.4881962,74.7992821,87.0050206,88.5354714,76.6822367,92.298909,92.536977
78.7218864,87.7680367,77.2296524,82.2529353,89.9428052,79.3412362,92.0981038,92.807778
81.0767805,80.8068859,70.891727,83.8423446,88.8426829,79.9719174,91.568944,93.2486088
70.3586582,85.2353489,74.965761,86.5345528,90.1563353,80.3140841,89.9706305,92.9309763
78.4013411,79.3741114,73.852961,84.6807352,84.0147298,76.517668,91.2688298,94.1045059
72.7467541,85.9812131,69.85921,84.0917552,89.083322,79.0657742,90.1559962,93.005029
76.4758954,89.2522736,63.4475946,83.6975543,86.4108838,77.9238881,91.2303461,92.5156449
76.3299877,81.7423283,69.6689085,85.8192869,91.637411,80.7962928,91.474341,93.5214247
"""]
if __name__ == "__main__":
    main()
