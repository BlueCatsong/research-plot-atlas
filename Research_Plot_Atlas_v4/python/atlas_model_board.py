"""分类性能四联图  /  Classification dashboard   ·   model_board
同一份标签及概率下的 ROC、PR、校准和混淆矩阵
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_model_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   coral   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   wash   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   balance   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
参考入口  https://scikit-learn.org/stable/modules/model_evaluation.html  ·  https://www.mathworks.com/help/matlab/ref/tiledlayout.html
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
        "name": "均衡类别",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "coral",
        "rows": 620,
        "cols": 4,
        "seed": 495647829,
    },
    {
        "name": "正例约两成",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "wash",
        "rows": 900,
        "cols": 4,
        "seed": 75738607,
    },
    {
        "name": "稀有正例",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "balance",
        "rows": 1080,
        "cols": 4,
        "seed": 1938070905,
    },
]
KEY = "model_board"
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
    grid=False,
    figsize=(9.05, 6.3),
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
        if KEY == "confusion":
            M = classTable(D[:, 0], D[:, -1] >= 0.5, 2)
            displayHeat(f, a, M, cm, "Count", [0, M.max()], "%.0f")
            tickText(a, ["Negative", "Positive"])
            tickText(a, ["Negative", "Positive"], True)
            axes_label(a, "Predicted", "Actual")
        elif KEY == "confusion_pair":
            aa = panel(f, 1, 3)
            f.subplots_adjust(wspace=0.33, top=0.80, left=0.075, right=0.975, bottom=0.215)
            T = []
            for j in [1, 2]:
                M = classTable(D[:, 0] - 1, D[:, j] - 1, 4)
                T.append(100 * M / np.maximum(M.sum(1, keepdims=True), 1))
            T.append(T[1] - T[0])
            mx = max(1, np.max(abs(T[2])))
            for j, (ax, z) in enumerate(zip(aa, T)):
                displayHeat(
                    f,
                    ax,
                    z,
                    cm if j < 2 else div,
                    "",
                    [0, 100] if j < 2 else [-mx, mx],
                    "%.0f" if j < 2 else "%+.1f",
                    False,
                )
                ax.set_xticks(range(1, 5))
                ax.set_yticks(range(1, 5))
                axes_label(
                    ax,
                    "Predicted",
                    "Actual" if j == 0 else None,
                    ["a)  A  /  row %", "b)  B  /  row %", "c)  B - A  /  pp"][j],
                )
        else:
            a, b, c, d = panel(f, 2, 2)
            f.subplots_adjust(top=0.846, hspace=0.72, wspace=0.36, bottom=0.095, left=0.108)
            y = D[:, 0]
            for i, sc in enumerate(D[:, 1:].T):
                fp, tp, pr, auc, ap = rates(y, sc)
                trace(a, fp, tp, i, h[i + 1], False)
                trace(b, tp, pr, i, None, False, drawstyle="steps-pre")
                u, v, cnt = reliability(y, sc)
                trace(c, u, v, i, None, True, markevery=1, ms=4.4)
            for ax in [a, b, c]:
                ax.set(xlim=(-0.02, 1.02), ylim=(-0.04, 1.04))
            for ax in (a, c):
                ax.plot([0, 1], [0, 1], ls="--", lw=0.8, c=grey)
            b.axhline(y.mean(), ls="--", lw=0.9, c=grey)
            axes_label(a, "FPR", "TPR", "a)  ROC")
            axes_label(b, "Recall", "Precision", "b)  Precision-recall")
            axes_label(c, "Predicted probability", "Observed rate", "c)  Calibration")
            M = classTable(y, D[:, -1] >= 0.5, 2)
            displayHeat(f, d, M, cm, "", [0, M.max()], "%.0f", False)
            tickText(d, ["0", "1"])
            tickText(d, ["0", "1"], True)
            axes_label(d, "Predicted", "Actual", "d)  " + h[-1] + "  /  threshold 0.50")
            f.legend(
                *a.get_legend_handles_labels(),
                loc="upper center",
                ncol=3,
                bbox_to_anchor=(0.5, 0.992),
            )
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


def displayHeat(f, a, M, cm, label, lim=None, fmt=None, bar=True, reverse=True):
    bounds = lim if lim is not None else [np.nanmin(M), np.nanmax(M)]
    im = a.imshow(
        M,
        origin="upper" if reverse else "lower",
        cmap=cm,
        aspect="auto",
        interpolation="nearest",
        vmin=bounds[0],
        vmax=bounds[1],
        extent=(
            (0.5, M.shape[1] + 0.5, M.shape[0] + 0.5, 0.5)
            if reverse
            else (0.5, M.shape[1] + 0.5, 0.5, M.shape[0] + 0.5)
        ),
    )
    a.grid(False)
    if bar:
        f.colorbar(im, ax=a, pad=0.028, shrink=0.89, label=label)
    if fmt is not None:
        for i, j in np.ndindex(M.shape):
            v = M[i, j]
            if np.isfinite(v):
                rgb = im.cmap(im.norm(v))
                clr = "#162837" if np.dot(rgb[:3], [0.299, 0.587, 0.114]) > 0.56 else "white"
                a.text(j + 1, i + 1, fmt % v, color=clr, ha="center", va="center", fontsize=9.3)
    return im


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def rates(y, score):
    y = y.astype(int)
    ix = np.argsort(-score, kind="stable")
    if not 0 < y.sum() < len(y):
        raise ValueError("Both classes required")
    npos = y.sum()
    nneg = len(y) - npos
    end = np.r_[np.nonzero(np.diff(score[ix]))[0], len(ix) - 1]
    tp = np.cumsum(y[ix])[end]
    fp = end + 1 - tp
    fpr = np.r_[0, fp / nneg]
    tpr = np.r_[0, tp / npos]
    prec = np.r_[1, tp / (tp + fp)]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)
    ap = np.dot(np.diff(tpr), prec[1:])
    return fpr, tpr, prec, auc, ap


def reliability(y, score):
    cuts = np.linspace(0, 1, 11)
    g = np.clip(np.searchsorted(cuts, score, side="right") - 1, 0, 9)
    count = np.bincount(g, minlength=10)
    p = np.bincount(g, weights=score, minlength=10)
    rate = np.bincount(g, weights=y, minlength=10)
    use = count > 0
    return p[use] / count[use], rate[use] / count[use], count


def classTable(y, pred, classes):
    table = np.zeros((classes, classes), dtype=int)
    np.add.at(table, (y.astype(int), pred.astype(int)), 1)
    return table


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
SAMPLES = ["""Truth,Linear,Forest,Fusion
0,0.183705575,0.111729266,0.212276205
1,0.638530105,0.441251891,0.907536068
1,0.870024214,0.568697114,0.736666525
1,0.454295964,0.597160402,0.998689733
0,0.320493234,0.0633754774,0.150669314
0,0.0384554312,0.197295447,0.00519069588
1,0.183625797,0.793678553,0.957797091
1,0.68660927,0.967105839,0.997750223
0,0.578846112,0.0974026387,0.0123265074
1,0.584476847,0.939140248,0.402561055
1,0.552344338,0.825261354,0.813246688
1,0.2321501,0.980738465,0.999898374
0,0.368484816,0.921940527,0.107037711
1,0.372602105,0.406271566,0.940228864
1,0.183738916,0.645811871,0.951418127
1,0.769212152,0.954031334,0.995752415
0,0.966905638,0.310170516,0.0397954627
1,0.690403788,0.958434353,0.997535898
1,0.85336931,0.678708047,0.96722632
0,0.424371875,0.00869186974,0.017263101
0,0.537526291,0.100218413,0.335480503
0,0.252596686,0.263987896,0.0118293942
1,0.450328792,0.605366041,0.966867351
1,0.300227607,0.798821729,0.527037603
0,0.459276274,0.543913671,0.0388996305
1,0.391384789,0.23128224,0.279647789
0,0.205037306,0.0505327983,0.0387965351
1,0.104501011,0.943407392,0.929787358
1,0.510258787,0.976158403,0.171728439
1,0.642662654,0.378707288,0.996077776
0,0.0793144316,0.609213105,0.0124072909
0,0.14343835,0.199016137,0.109170627
1,0.983379734,0.919321335,0.564222835
0,0.609626934,0.060911607,0.00553372609
0,0.132361916,0.00124964867,0.0711170502
0,0.213250836,0.436688672,0.000494966468
0,0.279254163,0.211590983,0.0672993989
0,0.100868884,0.00164123728,0.547556263
0,0.106821593,0.362387704,0.0125143971
1,0.483483226,0.968639188,0.387105835
1,0.129085382,0.983557782,0.994083902
1,0.593421683,0.626360396,0.642401626
1,0.653630282,0.879118025,0.992202761
0,0.444617026,0.0037041599,0.00745753242
0,0.234030451,0.095222155,0.00640790469
0,0.560384915,0.104511356,0.00510333207
0,0.631387074,0.413433518,0.150363778
1,0.596533299,0.586802734,0.982977184
1,0.708699008,0.887656223,0.923933655
0,0.228927413,0.0962431782,0.647841465
0,0.401440757,0.0513729093,0.057486565
0,0.345057794,0.0758373051,0.311837748
0,0.697296924,0.298252974,0.0161885675
0,0.464527212,0.763722144,0.0868644388
1,0.65779162,0.980206249,0.290442774
0,0.421603032,0.661464762,0.0149069723
0,0.531162321,0.251289225,0.0480707805
0,0.712450782,0.0312701802,0.0557891321
1,0.843439236,0.984880807,0.9930242
1,0.616604918,0.867870863,0.999444779
1,0.728055707,0.891027129,0.673136807
1,0.413105961,0.887286422,0.632084661
0,0.168624391,0.38996731,0.0268344144
1,0.322391767,0.735642552,0.970785639
0,0.0367732595,0.307045724,0.0927331932
1,0.514302788,0.665758722,0.93257408
0,0.31409402,0.126990438,0.223799855
1,0.882104742,0.802619455,0.950426208
1,0.969771457,0.633346587,0.978459143
1,0.170629642,0.95239492,0.577015986
0,0.809399087,0.850354123,0.63933023
1,0.941871358,0.137412833,0.999408187
0,0.245651981,0.178430293,0.140454394
1,0.672465105,0.986069041,0.726664679
0,0.128403065,0.859594214,0.954475379
0,0.178255744,0.0375034811,0.0160630725
0,0.628307733,0.117524167,0.0349486254
1,0.384291768,0.593686938,0.978466968
1,0.852666662,0.993651242,0.883687752
0,0.156808446,0.00458728631,0.0277720066
1,0.661680599,0.877094884,0.801388159
1,0.382792684,0.964401632,0.684870769
1,0.297362463,0.248359337,0.663404187
0,0.00590179235,0.0663011236,0.000565092996
0,0.718951798,0.247800154,0.0194517514
1,0.76579398,0.757376272,0.980328477
1,0.962629054,0.606719478,0.997280462
0,0.0630789302,0.485882638,0.0235742944
1,0.746193674,0.760494365,0.966277414
0,0.116094295,0.619928655,0.128909877
1,0.542778047,0.696074976,0.997854803
0,0.222455404,0.0262559771,0.0200836749
0,0.0788906565,0.383563871,0.0152343444
1,0.637914715,0.987883594,0.697740059
0,0.403928411,0.478428445,0.0717205022
0,0.759469733,0.109339733,0.0248189683
1,0.333097348,0.878048042,0.77466871
0,0.384245287,0.487678988,0.00475734638
1,0.469786084,0.982991182,0.967620798
0,0.153185835,0.122133294,0.0507475339
1,0.707555603,0.932870086,0.995319887
0,0.546069903,0.890193896,0.0188692951
0,0.722082721,0.677962302,0.0301262739
1,0.261736598,0.991410885,0.934324462
0,0.938925804,0.218464449,0.111742066
1,0.313459538,0.707596764,0.99797129
1,0.312853032,0.432236852,0.289086549
0,0.180121191,0.495497418,0.0560832626
0,0.693981253,0.21666941,0.116430348
1,0.646758425,0.548963852,0.997425224
0,0.324444785,0.317241915,0.113185935
1,0.862952562,0.457941484,0.646109445
0,0.544893057,0.232852511,0.0233298601
0,0.893804175,0.276288546,0.34986004
1,0.973808697,0.733108256,0.961388778
1,0.907625031,0.977259426,0.999377455
1,0.691744584,0.569339932,0.982309452
1,0.798618649,0.816512025,0.219324244
1,0.637060034,0.299283078,0.916787813
1,0.830437212,0.707680338,0.967025875
1,0.861180126,0.979700156,0.545217016
1,0.688334426,0.972648674,0.897183265
0,0.473413685,0.0104087186,0.0023794136
1,0.690032189,0.944577637,0.817856649
0,0.446943383,0.803793539,0.027232602
0,0.734480957,0.799171951,0.00428253672
1,0.850463277,0.384417416,0.997422153
0,0.519903378,0.265540701,0.172449164
1,0.82680215,0.641662084,0.97717873
0,0.884981982,0.137723173,0.00259058182
1,0.502913871,0.418846132,0.439929298
1,0.533038416,0.422148008,0.985867884
0,0.0417062097,0.112768999,0.18480349
0,0.23321612,0.0111327046,0.015220808
1,0.825483683,0.984123166,0.689836657
0,0.720935189,0.147322184,0.0434806228
1,0.668788663,0.628376787,0.999808304
1,0.256654562,0.96388255,0.952563823
1,0.875348145,0.827604745,0.659535278
0,0.0690868819,0.029115675,0.0606599779
0,0.173930352,0.630260236,0.256441025
1,0.830500867,0.229763172,0.848593975
1,0.944227082,0.668416563,0.550073194
0,0.738917192,0.173990826,0.0297270847
0,0.100069724,0.269634853,0.0276472152
0,0.167044446,0.196132137,0.237615144
1,0.169450722,0.989745089,0.983554109
0,0.334799152,0.786891988,0.158925385
1,0.101453743,0.901551386,0.964558825
0,0.455523728,0.259943327,0.781895087
1,0.568647505,0.354883792,0.997391751
1,0.253717695,0.907204616,0.487834531
1,0.775203518,0.926730717,0.949194753
0,0.842535085,0.0200013601,0.0167346924
1,0.942374111,0.544324631,0.911267817
1,0.395012362,0.379660468,0.976445731
1,0.469335696,0.979033393,0.985921434
1,0.575104319,0.972947317,0.400869059
1,0.788512971,0.104932067,0.996987985
1,0.551241702,0.637177356,0.964776644
0,0.312805702,0.678578247,0.0412990251
1,0.795245717,0.342573063,0.996258829
1,0.0994106617,0.388395612,0.989877668
0,0.807511475,0.641547501,0.504488503
1,0.811871314,0.789360735,0.925266866
1,0.237394722,0.826449092,0.857502344
0,0.300228595,0.143866323,0.00417320938
1,0.796250733,0.874858117,0.933590372
1,0.29314584,0.391053593,0.9896228
1,0.419427605,0.699541934,0.916081224
1,0.461994792,0.964244424,0.980285897
1,0.461043708,0.32482481,0.832190248
1,0.419954995,0.941848747,0.62057002
1,0.945543091,0.844426494,0.981140295
0,0.355495323,0.742798943,0.00925888411
0,0.363512243,0.734982495,0.0512311698
0,0.65984382,0.713032218,0.0062817139
0,0.24705852,0.0611723953,0.0058882957
1,0.578392684,0.941765279,0.992892571
0,0.745532329,0.28109203,0.2243931
1,0.831405303,0.726255722,0.980919618
0,0.432535408,0.615630828,0.0407042844
1,0.613876665,0.958490786,0.99662491
0,0.233540384,0.0174896151,0.0212602631
1,0.383897298,0.93497385,0.904630058
0,0.565875656,0.150207876,0.611728252
1,0.535081794,0.212600679,0.972248229
0,0.49246387,0.0773831056,0.020187052
1,0.532405954,0.442833439,0.995586259
0,0.174510775,0.0715409504,0.00284176298
1,0.845468036,0.96312227,0.437738089
1,0.628966894,0.835839214,0.993013543
1,0.545605187,0.853378532,0.988483581
0,0.0750867733,0.0187262641,0.0206073283
0,0.241500246,0.180587113,0.00199212287
1,0.300778078,0.850932946,0.975482012
0,0.14883903,0.931549406,0.00175360408
1,0.265070232,0.89059885,0.988793426
1,0.808280745,0.82472274,0.999504587
0,0.676704146,0.145719118,0.00103075129
1,0.0794482075,0.656537694,0.934664995
0,0.372941731,0.0773123102,0.129613679
0,0.0161514539,0.255475301,0.0249913477
0,0.128284154,0.124993416,0.0189278629
0,0.393219371,0.109852362,0.0220773267
1,0.747907332,0.715680919,0.93807047
0,0.494991943,0.290496086,0.000145438895
0,0.250228794,0.237392551,0.182918683
0,0.530129738,0.505703509,0.00694633355
0,0.770667471,0.0422656278,0.153551769
0,0.188942812,0.0039542442,0.147315091
0,0.218220066,0.0926521028,0.765528035
0,0.292713973,0.112075885,0.780754527
0,0.463000174,0.0442827824,0.184620234
0,0.60092126,0.348766753,0.0626457013
0,0.562912909,0.0166215052,0.00320230823
1,0.756688012,0.939323174,0.993047348
0,0.287262961,0.826462968,0.112941413
1,0.296613018,0.884456879,0.943082094
0,0.557238309,0.00942170533,0.00730295982
1,0.16904953,0.402448267,0.995527161
0,0.208433162,0.172560452,0.0105892209
0,0.520341818,0.0348509948,0.0883545235
0,0.40601909,0.240367008,0.681013072
1,0.764536087,0.849012163,0.544997655
1,0.0460145497,0.575992779,0.955933486
1,0.286178564,0.937689875,0.986701236
0,0.486993417,0.0799809531,0.0898429796
0,0.358572074,0.511762535,0.01575278
1,0.909529217,0.765819231,0.929220068
0,0.299602186,0.908800989,0.0712342364
1,0.344834542,0.569739041,0.994631766
0,0.208790135,0.297378396,0.0512535965
1,0.748007927,0.94283356,0.986854293
0,0.235708679,0.183542052,0.141793781
0,0.0458242603,0.0611262366,0.00373432998
1,0.325530808,0.81662846,0.0410741738
1,0.662202683,0.862663312,0.905930841
1,0.673759002,0.733441894,0.852627297
1,0.511633533,0.963192027,0.969416758
0,0.0994520676,0.0261669752,0.0943685203
0,0.105854426,0.260250293,0.0189116316
0,0.398998828,0.0231030823,0.00119089476
0,0.0172797727,0.638433515,0.00667874974
1,0.444946981,0.840046047,0.532550124
0,0.336754541,0.501086389,0.179229026
1,0.436578916,0.990418413,0.9434918
1,0.723936045,0.993695901,0.854423111
1,0.81431477,0.995080648,0.997991109
0,0.672424041,0.653982827,0.0264124757
0,0.0343744463,0.197569999,0.473493125
1,0.230102005,0.846230807,0.97592329
0,0.845442503,0.462066182,0.129637612
1,0.954852872,0.680764182,0.511871395
1,0.990999062,0.803257066,0.818633638
0,0.641523549,0.0136515041,0.0774569859
1,0.154717511,0.822242307,0.136196349
0,0.0888831084,0.139459395,0.51488167
1,0.74525749,0.480048838,0.990966926
0,0.0652402629,0.586740639,0.0224291273
0,0.460211078,0.50108195,0.00825221038
0,0.155802448,0.102624967,0.598486805
0,0.331429923,0.524991013,0.240098238
1,0.226824174,0.971237487,0.997769577
1,0.634474481,0.929099897,0.765679621
1,0.259196254,0.616156178,0.847054384
1,0.489436089,0.399271948,0.984648754
1,0.745794556,0.472294739,0.258066982
1,0.761828529,0.370028791,0.967801633
1,0.138185925,0.884124506,0.980060966
1,0.352048168,0.937206358,0.999281131
0,0.260800476,0.752496117,0.00167902289
1,0.760454439,0.771333385,0.757632309
0,0.329885198,0.0888276159,0.291374793
0,0.112629939,0.911623752,0.0120247549
1,0.343838538,0.119252921,0.991821373
0,0.513070179,0.162860409,0.00675330237
1,0.369217608,0.974198238,0.992044234
1,0.336346519,0.996775398,0.993066554
0,0.148075055,0.383692887,0.000658220444
0,0.600178962,0.612409169,0.243262411
0,0.55369746,0.00376093325,0.815694409
0,0.508064256,0.0169983966,0.00183216449
1,0.858745016,0.920563184,0.542531765
0,0.677881447,0.104280176,0.0248207379
0,0.570207177,0.0154051924,0.00278316043
1,0.37754127,0.302133917,0.926170971
0,0.0606206104,0.58795289,0.16483104
1,0.470108812,0.977273707,0.566101856
0,0.542385904,0.0257748984,0.275169118
1,0.683631429,0.765331876,0.576194481
1,0.386558646,0.857621495,0.941244137
0,0.321446725,0.0696207679,0.00247214092
1,0.870935733,0.507250993,0.770695417
1,0.676725065,0.814198627,0.957915897
1,0.742251684,0.914900768,0.838314203
1,0.590521867,0.841420504,0.998576125
1,0.807168429,0.683912268,0.985343237
0,0.0918757154,0.444187613,0.215130189
1,0.746218614,0.995092289,0.966278334
1,0.829364547,0.737254162,0.890553955
0,0.0683556481,0.136300231,0.00718597373
0,0.592168636,0.0642444868,0.000444482493
1,0.871592111,0.689075428,0.996912615
1,0.873615063,0.908992398,0.993853756
1,0.900498389,0.689529141,0.991448234
1,0.296609246,0.80112567,0.700485597
0,0.401290629,0.419253281,0.321476993
0,0.544881551,0.809137255,0.00481984793
0,0.510272522,0.0555227668,0.0459091843
1,0.826418973,0.941647648,0.969234543
0,0.718403425,0.218794897,0.00400183029
1,0.492066031,0.426593748,0.966167516
0,0.0766259393,0.0171356765,0.15019351
1,0.931491074,0.935209385,0.996323828
1,0.163729256,0.934050085,0.959986279
1,0.958808174,0.553410004,0.798921745
0,0.784999025,0.699498097,0.155133741
1,0.177101792,0.944507489,0.999350303
1,0.838523892,0.48272465,0.99491467
0,0.328927213,0.309930233,0.0793718869
1,0.779397841,0.794370838,0.368250469
1,0.873715976,0.821598531,0.94792833
0,0.412974221,0.285418762,0.192851401
0,0.132954657,0.020920438,0.45657145
1,0.711725345,0.970318699,0.960940368
0,0.204479888,0.490661623,0.0308128991
1,0.435987325,0.990898973,0.997683815
0,0.0539906951,0.0771587811,0.0177933398
0,0.0345526151,0.0335076668,0.000930514499
1,0.961696822,0.673647487,0.968682965
0,0.322451314,0.0260767467,0.644494282
1,0.343530932,0.803668213,0.542396081
0,0.45681017,0.353444716,0.00836564657
0,0.242989445,0.285613174,0.00104377383
1,0.769176124,0.398144382,0.999883265
0,0.598344702,0.112898101,0.0465738311
0,0.475904978,0.107186372,0.0457627782
1,0.505619529,0.852385874,0.839995457
1,0.353271133,0.962985681,0.991472168
1,0.972190702,0.952396785,0.927024123
1,0.159318744,0.90633022,0.984013579
0,0.201697485,0.164334764,0.000248962375
0,0.436183303,0.372328501,0.00386200529
1,0.548837464,0.76490273,0.903311923
0,0.56014171,0.320785719,0.00486103977
1,0.550028811,0.296859495,0.758928687
1,0.439824464,0.738092653,0.978582903
0,0.0533163179,0.413723804,0.015797748
1,0.82350764,0.954377712,0.688224583
1,0.283372916,0.26917208,0.994687878
0,0.299439429,0.0440208373,0.0102657191
0,0.634917308,0.401611562,0.00738884384
0,0.358415211,0.0189972766,0.0226288415
1,0.826178237,0.532721243,0.762329344
0,0.0326300309,0.0786642349,0.0361718367
0,0.0733619108,0.522789965,0.573662007
1,0.326136148,0.851333881,0.947255885
1,0.825873224,0.977794672,0.804709852
1,0.907038993,0.992096162,0.919162411
1,0.890231642,0.849170295,0.983475525
1,0.21966502,0.398852748,0.901983076
0,0.382980796,0.0263817883,0.468495228
1,0.464318432,0.553586896,0.806643188
0,0.423508751,0.340218367,0.0012709247
0,0.778049365,0.171439094,0.0862073039
1,0.919483785,0.574427033,0.904006834
0,0.154807448,0.0253424869,0.0648745596
1,0.417145,0.491959931,0.900412014
1,0.341479171,0.977485437,0.989523839
1,0.247012539,0.959081473,0.973846929
1,0.740983174,0.812431728,0.997764184
1,0.813549265,0.67354956,0.828816664
1,0.520115361,0.780108382,0.999195344
0,0.581116094,0.188439748,0.0670354256
0,0.429511406,0.182773641,0.000134148019
1,0.528675371,0.994093713,0.979600739
1,0.893722213,0.767762486,0.81101005
0,0.462216202,0.0265448621,0.00100239602
1,0.457010355,0.965261412,0.999572237
0,0.352745053,0.368120006,0.00674151643
1,0.617661808,0.946282321,0.998340865
1,0.385445308,0.773600179,0.291779364
1,0.884828732,0.143241888,0.912376634
0,0.140151461,0.455996885,0.352455167
1,0.73565277,0.622756939,0.305805473
1,0.252171079,0.877569839,0.858974618
1,0.37621255,0.991873874,0.979009164
1,0.13929554,0.799439963,0.88478113
1,0.11225555,0.777360127,0.995084364
1,0.32434817,0.228761489,0.767483697
1,0.494306908,0.0740497698,0.997429606
0,0.485861722,0.0795898162,0.0913406677
0,0.130526717,0.963708525,0.00591899114
0,0.202204298,0.00471579497,0.0471920938
1,0.743083792,0.936575783,0.343717888
1,0.876297599,0.356125813,0.989030769
1,0.505178936,0.967905144,0.859776836
0,0.608346587,0.0597840559,0.0047306267
0,0.414475035,0.747888944,0.117698785
0,0.0729565979,0.112086366,0.0164491366
1,0.686165455,0.802868379,0.999989441
0,0.130316171,0.102807415,0.00244396872
0,0.554213549,0.485340215,0.0842118588
1,0.296051128,0.466238809,0.999136638
0,0.596255347,0.0504152896,0.0904208496
0,0.0864617548,0.0781144529,0.207939257
0,0.0992680105,0.422574752,0.752933441
0,0.718409885,0.275345156,0.00115854794
1,0.477170442,0.992610084,0.265504113
0,0.516697534,0.197685805,0.221114993
1,0.420311546,0.49033258,0.571071698
0,0.119607771,0.0839811469,0.00342098641
1,0.855008244,0.864633057,0.997035278
0,0.652069132,0.289884834,0.00333702731
1,0.867799722,0.905075121,0.997787604
0,0.327402135,0.0846712765,0.173617179
0,0.381822872,0.665258714,0.166267891
0,0.557717363,0.0182988373,0.0243771524
1,0.687965786,0.956029468,0.991046989
0,0.103417064,0.0244870534,0.135587904
0,0.746339246,0.0592556405,0.00288758739
0,0.381277112,0.0097551493,0.0062573756
0,0.607595846,0.0120291055,0.0225201331
1,0.41930166,0.976882171,0.994316066
1,0.743872267,0.70575904,0.99240411
0,0.703253312,0.228346798,0.0102000615
1,0.725322356,0.771372159,0.205013516
1,0.757025253,0.659586048,0.997625661
1,0.601687939,0.97154244,0.994148056
1,0.470748896,0.831120512,0.997684046
1,0.58830747,0.927185388,0.937259932
1,0.696703006,0.911064896,0.931523169
0,0.558124983,0.385708104,0.0643477054
1,0.713069225,0.99583957,0.996498711
0,0.584775561,0.259585553,0.0321540218
0,0.214445754,0.443306655,0.00394682414
0,0.0902200518,0.582662707,0.0165693325
1,0.896539252,0.947296692,0.730853067
0,0.703515672,0.587077966,0.230609948
0,0.286925367,0.526762267,0.0274820761
1,0.518780978,0.92393699,0.844471407
1,0.792799527,0.719184016,0.987988266
0,0.846862716,0.654789252,0.0125464426
0,0.27717124,0.0292812896,0.00203117034
1,0.864754774,0.995897364,0.677846686
1,0.664477286,0.104222176,0.497269408
0,0.0529613876,0.0285754162,0.00640610023
1,0.400315788,0.937182482,0.954635035
0,0.805293461,0.207985074,0.00159491623
1,0.927242522,0.329325515,0.991624721
1,0.773232777,0.867935889,0.448889208
0,0.12895032,0.0914421476,0.0111763203
1,0.864193915,0.244827322,0.846567235
1,0.337992277,0.887315397,0.891764692
0,0.311528611,0.0694952832,0.0240249789
0,0.221033243,0.0515279457,0.685672168
0,0.16007065,0.13983239,0.747721595
0,0.292374781,0.012042413,0.36166748
0,0.283226834,0.966942128,0.0847819198
1,0.138155592,0.976299844,0.973723791
1,0.206279971,0.713290639,0.131304377
1,0.0833522986,0.589014964,0.993411534
1,0.902836138,0.913231173,0.940043915
0,0.0884848387,0.0794703432,0.160445741
1,0.816989628,0.970569945,0.898515161
0,0.0839455797,0.219983838,0.00794008598
0,0.474012549,0.291861995,0.0809016208
1,0.445613439,0.0917068412,0.985218349
1,0.766975343,0.904910298,0.998222941
1,0.341353101,0.678850439,0.990419492
0,0.55435853,0.0319721962,0.00664422507
0,0.529221074,0.0360640319,0.279025576
0,0.167226021,0.101626189,0.025907746
1,0.792819113,0.76949405,0.0873468329
0,0.538172174,0.0705179897,0.483078583
1,0.489023405,0.506563078,0.959896032
1,0.18566731,0.995056783,0.999650931
0,0.257806997,0.496434896,0.106430794
0,0.842254315,0.500208813,0.675572439
0,0.412331771,0.0041472065,0.660667049
0,0.65555911,0.878968843,0.236547657
1,0.610143629,0.330100957,0.849643892
0,0.570029415,0.162529194,0.0171024246
1,0.764300633,0.972045812,0.984313113
0,0.567096569,0.00668031115,0.196118006
0,0.423454657,0.706841679,0.000786880915
0,0.464840876,0.0444770773,0.0316061079
1,0.911814498,0.997740766,0.704634581
0,0.199773835,0.415022748,0.0245707198
1,0.705303458,0.745494592,0.460977733
0,0.545731656,0.345743912,0.0052517504
1,0.365128211,0.903821417,0.712460643
0,0.028532234,0.498125422,0.000769306818
1,0.655912901,0.475081609,0.978539686
1,0.934997783,0.988211249,0.998813013
0,0.581922554,0.0319719879,0.0048660612
0,0.788546287,0.264074217,0.0186731152
1,0.948224071,0.659759834,0.996873547
1,0.229508245,0.902646349,0.994816839
1,0.952447853,0.155278287,0.729250719
0,0.127831438,0.100662606,0.10266212
0,0.488037562,0.0310297076,0.0399725172
1,0.311468368,0.757771117,0.973572674
0,0.229305251,0.310722692,0.197614113
0,0.252276731,0.0402170157,0.891595198
1,0.650186657,0.350556797,0.841926078
0,0.551027899,0.423181475,0.241142571
1,0.236900835,0.911057894,0.993655125
0,0.774645032,0.617819425,0.0877826415
0,0.82146327,0.366571432,0.0190031497
0,0.125727352,0.155174709,0.0121647664
1,0.198659352,0.897583141,0.980463217
1,0.157021249,0.202919373,0.870292777
1,0.926541006,0.85066678,0.991230698
0,0.733725577,0.14999051,0.526658876
1,0.723841071,0.649379752,0.63289476
1,0.768391456,0.87697094,0.620136235
0,0.43679232,0.160901641,0.260327096
0,0.67983381,0.0932624055,0.00229229496
1,0.858625063,0.270168338,0.806389967
1,0.729214207,0.685639546,0.808155677
1,0.663678616,0.976305085,0.789732468
0,0.388355397,0.021938478,0.0508702689
1,0.638322615,0.693468065,0.99262827
1,0.232855502,0.913078387,0.980514657
1,0.566434255,0.901348727,0.994496948
1,0.855935924,0.847858792,0.977448677
1,0.744209826,0.563399876,0.96107866
0,0.320702164,0.297925759,0.144986001
0,0.533227528,0.317795968,0.132387837
1,0.494075051,0.331341597,0.987305208
0,0.280921058,0.0142480219,0.057669681
1,0.395107899,0.442373799,0.9898093
0,0.856060885,0.0506939827,0.00420511416
1,0.814454317,0.229604475,0.996946146
1,0.740988529,0.989019539,0.99310807
1,0.809781598,0.81618668,0.992462185
1,0.927829923,0.850607174,0.500566593
1,0.463824688,0.615187007,0.464641547
1,0.777634656,0.882689602,0.998720466
1,0.489380779,0.83460631,0.411148557
1,0.848198685,0.758976251,0.553938677
0,0.266165975,0.114403942,0.00194947738
0,0.250873314,0.0925806331,0.0353113802
1,0.867925668,0.982614854,0.974853423
0,0.18751678,0.00780504549,0.0506342343
0,0.233845695,0.171644622,0.0343983018
1,0.34367199,0.944128861,0.979545676
1,0.473240951,0.689856264,0.125243907
0,0.371355745,0.699360924,0.128883277
1,0.650424725,0.836763454,0.831098743
0,0.310604151,0.510636878,0.00327731526
1,0.800865347,0.598551647,0.970557078
1,0.807649801,0.784806987,0.968352377
0,0.826134134,0.127003018,0.016170781
1,0.793220858,0.964399846,0.710524761
1,0.786089658,0.821648508,0.958541625
0,0.773062501,0.52277009,0.00490593498
0,0.72875117,0.350906431,0.0123337976
0,0.220927793,0.470618466,0.0491005248
1,0.945457968,0.990227092,0.948618588
1,0.445761554,0.918273117,0.964047667
0,0.711882981,0.0833360431,0.0048496517
0,0.167594353,0.166392211,0.07389667
0,0.201917799,0.0417363354,0.0829901663
1,0.933350305,0.917716556,0.997911752
1,0.521823293,0.293383279,0.564598468
1,0.717205065,0.813857684,0.976148738
0,0.471305965,0.551159702,0.0299743131
1,0.937307553,0.853450734,0.978964458
0,0.228455904,0.416869639,0.000219252401
1,0.732866829,0.638019415,0.97396282
1,0.482269259,0.870979818,0.998972834
0,0.307097554,0.0716583651,0.00941110591
1,0.677447446,0.932060514,0.948341125
1,0.128781825,0.860386919,0.996320515
1,0.67234212,0.96504674,0.953832115
0,0.761741173,0.103972188,0.00481155485
0,0.130284849,0.0731354092,0.000253870656
1,0.825559484,0.636949822,0.493825147
0,0.154060682,0.505161368,0.0690417831
0,0.511061908,0.17621985,0.0581505116
1,0.660454894,0.776721022,0.998606475
1,0.389243562,0.259205398,0.987858204
0,0.61892822,0.137757975,0.484343635
0,0.752128425,0.0943696434,0.114551148
1,0.364778651,0.902287299,0.998522621
0,0.141039378,0.468761812,0.0114760692
1,0.883615111,0.619145159,0.99946071
0,0.575428286,0.727464414,0.00844618909
0,0.325356826,0.484606271,0.0115238085
0,0.957661485,0.0921656761,0.0471828314
1,0.682875728,0.979299401,0.985751258
1,0.661657385,0.410465855,0.982178758
0,0.584454207,0.298729918,0.0166588607
1,0.976541717,0.534088621,0.857289768
0,0.550540444,0.116951179,0.0202142811
0,0.399575158,0.0502610946,0.0076457475
1,0.236159408,0.970045041,0.932376602
0,0.348664249,0.221963662,0.151552909
0,0.159333895,0.0655581365,0.00528284024
1,0.7518554,0.68315431,0.987959643
1,0.790884071,0.294487671,0.990868737
0,0.282821915,0.169142868,0.0803606932
0,0.120468538,0.00371374323,0.000977817651
1,0.279824712,0.638029461,0.481750421
0,0.610924993,0.601960313,0.127363113
0,0.199024691,0.966556317,0.123609613
0,0.474935541,0.361663405,0.0204392739
1,0.747833342,0.500888525,0.962114484
1,0.847916729,0.657433763,0.960187225
1,0.91078573,0.914459238,0.985698365
1,0.690076378,0.0750536228,0.989280127
0,0.60582439,0.189460282,0.853859941
0,0.33354139,0.0363420293,0.0538389657
1,0.725430024,0.80496529,0.939898564
0,0.624441873,0.519850957,0.00215544809
1,0.803850044,0.967649772,0.967125409
1,0.757400748,0.965705911,0.995567246
""",
"""Truth,Linear,Forest,Fusion
0,0.848783992,0.227037617,0.000795769231
1,0.709706799,0.911255499,0.9850319
0,0.119113106,0.0804179844,0.392822003
0,0.0468570671,0.871535451,0.0299963626
0,0.298977351,0.00185435973,0.00257301548
0,0.0463626181,0.653400038,0.031543668
0,0.137257707,0.00643814297,0.409686411
0,0.0650684729,0.00917143406,0.00376987904
0,0.0937521101,0.0339133527,0.0523101437
0,0.393215772,0.0768678084,0.00404058461
0,0.325542023,0.00639364375,0.000674008886
0,0.663276289,0.784231984,0.00427432962
0,0.680093833,0.0116563613,0.00599868782
0,0.226648148,0.0340172862,0.826035643
1,0.655246141,0.0930152595,0.979178536
0,0.704182114,0.174810791,0.151335412
0,0.597340071,0.00589623699,0.00206283929
0,0.169111609,0.169687428,0.0371539319
0,0.288856627,0.29426916,0.0166974559
0,0.00920675732,0.523242999,0.0313605918
0,0.768955903,0.374147902,0.17323981
0,0.492164476,0.0560795033,0.455325718
0,0.0314691926,0.647770043,0.0389524528
0,0.525326935,0.322534211,0.000728424426
0,0.101966295,0.344003664,0.600422304
0,0.0868124023,0.0193382549,0.048538524
0,0.224714417,0.110157039,0.00190799836
0,0.036135778,0.955607629,0.00649567154
1,0.972276982,0.554208459,0.796977473
0,0.228880577,0.410222283,0.00335176821
0,0.598722327,0.149526773,0.0293796902
0,0.237090349,0.0113176304,0.32453404
0,0.293218155,0.012663307,0.0871218554
0,0.0496674587,0.356991091,0.0115116121
0,0.210042357,0.257159806,0.178711175
0,0.135260612,0.292070992,0.42756967
1,0.696793903,0.928795168,0.935872923
0,0.0293280315,0.0308182083,0.270101201
0,0.0168712846,0.258984,0.489210448
1,0.733225407,0.136748797,0.996617625
0,0.510880502,0.0965015847,0.00845320975
1,0.226939917,0.449705458,0.994944639
0,0.797890632,0.0101319055,0.285318633
0,0.816299425,0.830493496,0.00810533612
0,0.301793332,0.0871570494,0.00222893605
0,0.0658607537,0.00774976176,0.0437074676
0,0.159373516,0.127449776,0.000548423526
0,0.454596428,0.329015089,0.00592125036
0,0.188836698,0.0127940753,0.000402465307
0,0.191396046,0.269153141,0.166730173
0,0.381593761,0.166947939,0.169047702
0,0.268709674,0.651324621,0.0102619184
0,0.611502227,0.447330106,0.641287063
0,0.136327307,0.324082394,0.000677126267
0,0.829997921,0.108854285,0.00106221302
0,0.0321367103,0.03164161,0.706400727
1,0.052054476,0.563006883,0.437416247
1,0.355722468,0.959554908,0.990391588
1,0.454938411,0.371876405,0.732988676
0,0.135824893,0.026296247,0.00379018036
0,0.0578097028,0.67341058,0.0949936481
0,0.57153875,0.369827302,0.00637506295
1,0.792082898,0.233738946,0.785607463
0,0.285091571,0.00457298162,0.0319375838
0,0.190922377,0.306550569,0.0172108735
0,0.468022675,0.0216161104,0.0915309888
0,0.138892669,0.0223056669,0.00642891544
0,0.56089913,0.00231953273,0.00254116262
1,0.839965428,0.582918721,0.990637602
0,0.153411058,0.0390954087,0.0615749465
1,0.38423235,0.26091008,0.620206084
1,0.692496227,0.0872012267,0.734989667
0,0.875682951,0.00449978965,0.00472154356
0,0.639540654,0.963330967,0.00400877639
0,0.524870487,0.0515418941,0.170683796
0,0.0523396857,0.0465009596,0.00154533773
0,0.129748279,0.417829868,0.265862771
0,0.921712826,0.0540480391,0.0246458242
1,0.333916507,0.89956589,0.910053719
0,0.121473368,0.0150340121,0.0409674266
0,0.106415,0.262066271,0.00483073281
0,0.54664705,0.545056518,0.0844961239
0,0.0789070309,0.0304744516,0.439952742
0,0.0998585844,0.398008492,0.104099378
0,0.102926895,0.236488983,0.0105175681
1,0.216681701,0.835171238,0.866723899
0,0.159545592,0.241790511,0.00256182199
0,0.0574519535,0.0824140053,0.0195430568
0,0.136077223,0.0195467825,0.0557511765
1,0.293045941,0.930615671,0.906743093
0,0.113230382,0.000604769024,0.112434321
1,0.776279829,0.989983829,0.956372346
0,0.0192286983,0.30031787,0.0574597713
0,0.145541624,0.00472615848,0.157301815
0,0.2620389,0.00232306592,0.00110235908
0,0.0905008056,0.072320769,0.170539192
0,0.0153384918,0.125688107,0.0119647052
0,0.37489177,0.14107616,0.00103919551
0,0.0995728762,0.0289113941,0.43744779
0,0.293008528,0.012255013,0.0152968637
0,0.788834579,0.0718777526,0.0760545159
0,0.0188207634,0.170159028,0.0220885715
0,0.0561967407,0.0717300451,0.00456292115
0,0.419541423,0.137388969,0.00679534054
0,0.0678305527,0.220471255,0.00450566592
0,0.359248818,0.10130429,0.272981228
1,0.530211239,0.568851574,0.656135935
0,0.668970129,0.945283495,0.0461856767
0,0.870398689,0.181574762,0.000687206835
1,0.174577527,0.856711625,0.990443699
0,0.0838236136,0.143171913,0.158495695
0,0.661522864,0.15208661,0.40652164
0,0.109218193,0.242621584,0.00979944685
1,0.807240977,0.218299718,0.637099908
0,0.348278059,0.119855856,0.157492771
0,0.0109186306,0.0469675301,3.8952361e-05
0,0.141167376,0.746738194,0.154430445
0,0.120230013,0.805766043,0.00174979697
0,0.0510635392,0.0298895887,0.445512407
0,0.208330731,0.096225212,0.00107683044
0,0.41071521,0.00885413322,0.000735891197
0,0.0755782736,0.189465147,0.0111625171
0,0.197801888,0.0716804894,0.00673364977
1,0.233624811,0.541669298,0.991911069
0,0.334253742,0.0418798722,0.0133473715
1,0.538429534,0.979894171,0.055349085
0,0.352238305,0.0143675625,0.00519881206
0,0.130916053,0.181170888,0.00333402906
0,0.330772259,0.00603655028,0.0326956582
1,0.415955189,0.995741336,0.940001679
1,0.179795817,0.597466959,0.898399913
0,0.732446339,0.736814902,0.000604897799
0,0.256611447,0.0256524634,0.00140831004
0,0.230764969,0.123837418,0.0990541289
0,0.181742294,0.0364103823,0.0138181594
0,0.191158912,0.561404632,0.00507350899
0,0.00684845879,0.0316405079,0.0454515747
0,0.0488814232,0.0159999434,0.0023633253
0,0.0230859909,0.0347379353,0.186741785
0,0.406571022,0.0176645499,0.37844343
0,0.595660786,0.00393427744,0.00016423155
0,0.0823334877,0.239391876,0.000294415803
0,0.0450373454,0.0223832613,0.00155391819
0,0.0660424301,0.0987554805,0.248123484
1,0.644724336,0.0947166945,0.705649877
0,0.131006779,0.0919210468,0.0685619432
0,0.510168693,0.074721605,0.704780929
0,0.051950106,0.273440549,0.102526357
0,0.210171328,0.00179135356,0.00119991154
0,0.412492318,0.946855734,0.0530418501
0,0.0264238663,0.0120030302,0.180926893
0,0.3046555,0.0036129384,0.369401003
0,0.196764672,0.00783579456,0.0165008662
1,0.0756939407,0.542122721,0.994886354
1,0.626848977,0.352447866,0.906941421
0,0.121689434,0.00546586424,0.0270385512
0,0.214535025,0.187659928,0.0462642394
0,0.722862656,0.339202349,0.271029593
0,0.256397064,0.0619088683,0.0905202777
0,0.343001007,0.905992015,0.00166039263
0,0.530576559,0.187877548,0.0467885708
0,0.407810571,0.773050074,0.000272277283
0,0.264665523,0.0109876317,0.0291251348
0,0.250439929,0.383270765,0.0763110358
0,0.207323573,0.713218444,0.721909341
0,0.195022158,0.0309513049,0.0673769182
0,0.393867057,0.0221419417,0.0321620145
0,0.317742477,0.00202036065,9.70710271e-05
1,0.330293894,0.707019602,0.962764216
1,0.0671153952,0.45728016,0.983386795
0,0.27142047,0.241971605,0.202066131
0,0.0961067674,0.124130381,0.189141125
1,0.0811712784,0.889196668,0.699205415
0,0.0429075638,0.012021143,0.0107785391
0,0.00804191729,0.356752718,0.00831738838
0,0.114216706,0.56288912,0.000639149586
0,0.491368969,0.0164087801,0.0074983245
0,0.524999009,0.0211308878,0.0595617132
0,0.187223463,0.000135720787,0.125699361
0,0.0212301039,0.164164946,0.0813739188
0,0.0421956243,0.723676963,0.00119654974
1,0.412941574,0.865097725,0.997878343
0,0.0215478268,0.022157963,0.0672985972
0,0.042451012,0.0757332657,0.460319653
1,0.238410123,0.261702373,0.754965037
0,0.571427236,0.144772785,0.00693327064
0,0.0107012634,0.0184976786,0.0392256769
0,0.606378615,0.0131504849,0.151991164
0,0.0618906381,0.014225933,0.0248763133
0,0.0588227254,0.021922076,0.46478479
0,0.673228978,0.354011934,0.00451616186
0,0.189736017,0.270100034,0.234589139
0,0.123281244,0.222080787,0.0367179035
0,0.232081518,0.231850227,0.0518636198
0,0.19009977,0.0969466291,0.773214468
0,0.391807161,0.0860410893,2.95897649e-05
0,0.72453807,0.0306117971,0.0337700097
0,0.537455893,0.114080466,0.188784157
0,0.783585402,0.00842367043,0.00876856298
0,0.825158565,0.452929492,0.00070093561
1,0.550001137,0.751050863,0.983818902
1,0.0818237229,0.761263686,0.994661592
0,0.440139301,0.0294709632,0.0113993859
1,0.336155677,0.989196399,0.805449472
1,0.174133341,0.984420873,0.300403283
0,0.302493597,0.827764723,0.0381612554
0,0.254107448,0.0534674891,0.0254524015
0,0.074110991,0.0647201544,0.00169904483
0,0.633632414,0.0204401121,0.0104478666
1,0.631718425,0.917478558,0.755782297
0,0.284661701,0.631199876,0.000308076777
0,0.0448775916,0.0754114586,0.000538834399
0,0.0936721969,0.0320080311,0.0081073125
0,0.0275104982,0.00739312975,0.0033056753
0,0.0277988366,0.359330395,0.212360766
0,0.0575479691,0.00400746867,0.0868355206
0,0.348692128,0.513389866,0.0134454012
0,0.289452036,0.276292777,0.078918316
0,0.0653599693,0.00971650787,0.0028423733
0,0.181927599,0.0801862088,0.0331506637
0,0.756648602,0.40255349,0.00377574722
1,0.483754743,0.798506901,0.99665362
0,0.205412812,0.289395769,0.275436183
0,0.391891838,0.651333359,0.0271861732
1,0.465157915,0.496543115,0.975572379
0,0.0308794139,0.0369028756,0.00593406563
0,0.39806831,0.468087773,0.00371605732
0,0.732544462,0.177652307,0.0108874192
0,0.161880601,0.137544694,0.329297176
0,0.262548864,0.249921532,0.0172301371
0,0.426040554,0.0599687312,0.00595094884
0,0.264971473,0.0626787768,0.00424078057
0,0.0241665329,0.135426923,0.0065625872
0,0.449735164,0.0226912335,0.741209916
1,0.233357987,0.312163388,0.817069002
0,0.254246047,0.378513863,0.000482796273
0,0.0393647095,0.0215120969,0.00204096303
0,0.559820204,0.452114847,0.0120486721
0,0.419366038,0.195689391,0.00320407405
0,0.102964824,0.25283395,0.199828038
1,0.272531166,0.902317431,0.902186405
1,0.585486529,0.990700229,0.945302427
1,0.410559054,0.176007971,0.936687342
1,0.698636826,0.43766222,0.0709804074
0,0.0876870772,0.433761743,0.0337461814
0,0.0941115893,0.107550047,0.000639470037
1,0.327149032,0.974370638,0.614452643
0,0.0949381628,0.65734723,0.436765877
0,0.00464959657,0.121347047,0.00514913282
1,0.919865341,0.11277655,0.980396806
0,0.406528584,0.197543024,0.190531692
0,0.164261786,0.20052896,0.0599193391
1,0.301101658,0.932586684,0.782577301
0,0.0502566237,0.00742965941,0.0227120599
0,0.0627994904,0.441878837,0.0483955499
0,0.175247711,0.0141687381,0.11404197
0,0.294606354,0.0149365727,0.111533093
1,0.408853341,0.870800216,0.991991853
0,0.047714253,0.0073308291,0.0865721798
0,0.0493054576,0.81784249,0.0577492595
0,0.310452899,0.320817471,0.000187286902
0,0.132133031,0.072977443,0.00521689977
1,0.314091934,0.0327205323,0.874211647
0,0.178645471,0.258982031,0.000374268147
0,0.125789046,0.137374773,0.313059665
1,0.905967994,0.979094757,0.91916514
1,0.511264179,0.902551313,0.884913235
0,0.309685283,0.306679217,0.0217748918
0,0.150884878,0.740628052,0.625399755
0,0.124202569,0.00101578786,0.00718591466
0,0.0693097043,0.176003362,0.0141858082
0,0.426997214,0.00821579081,0.00587022632
1,0.834926394,0.817577947,0.98419335
1,0.976535855,0.746106212,0.90165462
0,0.0820362995,0.0400067702,0.00266987222
0,0.850390078,0.335599709,0.000875154412
0,0.0429423043,0.0480234423,0.00238118528
0,0.143897599,0.0353241743,0.0308496072
0,0.0839431198,0.0998091944,0.00151105799
1,0.622820729,0.130109208,0.994450788
0,0.384274254,0.0184087746,0.0118085411
0,0.107125303,0.549730908,0.00602471965
0,0.104599965,0.491736845,0.0242859614
1,0.136460334,0.173225458,0.898225686
0,0.0681036646,0.225350408,0.0727480438
0,0.501287462,0.161129195,0.770383642
0,0.42040828,0.0325226199,0.202390943
0,0.161276124,0.0571430953,0.958056666
0,0.625783305,0.0085151375,0.215051201
1,0.686994686,0.955224421,0.992131199
0,0.332467324,0.0704253849,0.0015630526
0,0.442658365,0.0828464356,0.0851529529
0,0.191107272,0.0527009384,0.0268605242
0,0.301448042,0.182646099,0.00777964471
0,0.0553257566,0.285482336,0.00122842611
0,0.305737665,0.0180077906,0.0278099686
0,0.466650303,0.0725767714,0.0577688521
0,0.0904892932,0.608745784,0.00132204059
0,0.155367798,0.495253555,0.000554204275
0,0.422306724,0.217210884,0.0138483385
1,0.128409679,0.520787816,0.932659024
1,0.639283989,0.840247517,0.237600005
0,0.055454572,0.0198249104,0.000274533089
0,0.125188615,0.806428064,0.00828612161
0,0.266874414,0.00977086299,0.0051319656
0,0.23964946,0.021961368,0.00221407605
0,0.420081001,0.0216533407,0.000546315715
0,0.47471286,0.0225069756,0.0746929891
0,0.773538984,0.214681446,0.3341885
0,0.024109605,0.0180581082,0.000719114207
0,0.0242029524,0.17865777,0.0763701861
0,0.563711939,0.426351339,0.383915306
0,0.0422645954,0.0801890202,0.0241221339
0,0.74726,0.154352926,0.0552997695
0,0.0192246529,0.429692764,0.0192583933
0,0.0799873632,0.731838119,0.113025218
0,0.462114261,0.386445182,0.013954533
0,0.197190023,0.00785162321,0.0235009266
0,0.3444464,0.214916637,0.00576820274
0,0.351159332,0.736930773,0.00775169278
1,0.889899134,0.708048004,0.892205895
0,0.217259802,0.418168688,0.00777978216
0,0.137909541,0.00290280371,0.0466926302
0,0.318358528,0.0596384834,0.0836822889
0,0.0789598941,0.0778640249,0.00619681852
0,0.030139408,0.0027962142,0.000733981262
0,0.157358399,0.421206876,7.79326665e-05
0,0.0407816653,0.869389138,0.0102586767
0,0.0355124963,0.115925124,0.0078740364
0,0.241538949,0.845322132,0.0585353784
0,0.0750936647,0.897710939,0.00117960868
0,0.552056887,0.0304391403,0.0903427148
0,0.313521185,0.273767371,0.137240084
1,0.206367423,0.210724226,0.966147039
0,0.331161488,0.0318731404,0.309468326
0,0.0494836022,0.097556904,0.0723626999
1,0.0710853533,0.345644077,0.349820712
1,0.410293447,0.231524319,0.998063781
0,0.453738089,0.126556535,0.0223990126
0,0.245450428,0.00120172324,0.0415217437
0,0.170645172,0.00502090452,0.242858454
0,0.495405306,0.0116917566,0.00510661592
0,0.127202742,0.136599403,0.022511515
0,0.0850947356,0.0796702968,0.495724958
0,0.887827917,0.883717937,5.84248104e-05
0,0.176269724,0.0273866834,0.0034484956
0,0.0460525815,0.00178009069,0.00972595667
0,0.215677293,0.00468544315,0.0103710681
0,0.202037531,0.39564009,0.239175461
0,0.0963317669,0.175742595,0.00840689073
0,0.516029745,0.474002867,0.00348192417
1,0.743414475,0.925581176,0.972732016
0,0.319930205,0.00723236944,0.0206982579
0,0.738985227,0.013214032,0.0582289424
1,0.244927896,0.72222074,0.551180723
0,0.181572071,0.0247383226,0.0994897725
0,0.129789289,0.508124484,0.000390323174
0,0.162032779,0.0473726766,0.0725085976
0,0.269574368,0.0713197145,0.00344173427
1,0.343846229,0.703006275,0.918119722
1,0.224740993,0.599360109,0.979428106
0,0.23791774,0.53730331,0.0212502999
0,0.0517518358,0.666594131,0.0478332866
0,0.525748365,0.848362274,0.0125864746
0,0.610939945,0.0604451869,0.0017760844
0,0.0347599039,0.00583299545,0.00708910503
0,0.200358337,0.440052773,0.0195904101
0,0.125551484,0.690271709,0.000959093864
0,0.594516944,0.103384523,0.000456178137
0,0.828746171,0.0118196413,0.00212451948
0,0.0941716811,0.115274721,0.00162645006
0,0.2923082,0.0552600246,0.0169518198
0,0.0647884924,0.0525807762,0.00857686324
0,0.107530202,0.0416631622,0.00158455121
0,0.261321467,0.407669686,0.0234531757
0,0.465104544,0.0629743767,0.146687775
0,0.306307218,0.0078896924,0.281833829
0,0.187540454,0.00104074432,0.00215538704
0,0.0507662004,0.234026578,0.00608777245
0,0.399473717,0.0875787307,0.135151468
0,0.130076911,0.0840561795,0.0820820292
0,0.6814474,0.228641587,0.566707033
0,0.350459054,0.0954011293,0.0548160052
0,0.109163883,0.183524246,0.241291528
0,0.281643625,0.351640157,0.00907404371
0,0.618237595,0.0299366446,0.00463097311
0,0.261648163,0.000569559612,0.00331827747
0,0.0455378981,0.0485262567,0.244575019
1,0.668943297,0.481635999,0.523584703
0,0.135035891,0.329187503,0.00331681961
0,0.106316271,0.589778548,0.0506430065
0,0.102023147,0.0105383937,0.30997484
0,0.803759613,0.124428834,0.000800835749
0,0.389864998,0.00195734833,0.00127236139
0,0.186704058,0.403146558,0.00760777487
1,0.0935925911,0.475072876,0.999815023
0,0.216372771,0.0217037536,0.26568085
0,0.0866387906,0.00342142818,0.060347959
1,0.584865156,0.108563192,0.951056824
0,0.199470198,0.0733051313,0.135968987
0,0.247284873,0.107401217,0.0184525408
1,0.22719964,0.927234296,0.913688761
1,0.0606921607,0.89130381,0.963147988
0,0.170746149,0.0849883214,0.0743002047
0,0.23950663,0.0148158755,0.84392502
0,0.154834238,0.0258625136,0.00139256185
0,0.153906337,0.154561898,0.000520910076
0,0.0370805427,0.0337134626,0.0178882112
1,0.252558092,0.0627289144,0.489895861
1,0.302199369,0.894648001,0.815917326
0,0.0496036555,0.0138181987,0.347746779
0,0.0302576464,0.56043156,0.0154849302
0,0.21194167,0.000398901941,0.272527298
0,0.757658745,0.0221498602,0.000124870054
0,0.041467093,0.830220166,0.0591684389
1,0.355618825,0.86701096,0.84780735
0,0.0988854311,0.037831468,0.00263979971
0,0.114495014,0.0150527494,0.0327799188
0,0.330573902,0.0266026283,0.00221034745
0,0.0245762745,0.116487912,0.00487814495
0,0.21689298,0.0147975355,0.00803699226
1,0.113737875,0.184607159,0.827541978
0,0.459919714,0.176869989,0.00257542101
0,0.139911481,0.0292477134,0.00400291615
1,0.903338869,0.408663298,0.985408515
0,0.159364416,0.0294971843,0.0569090651
0,0.327270523,0.0345124639,0.00625815551
1,0.233060877,0.960672452,0.429830863
0,0.413270193,0.009468232,0.00597551897
0,0.616757416,0.244594522,0.321544035
0,0.616681264,0.0670229783,0.00350591884
0,0.396463705,0.198641522,0.0239604549
0,0.338671755,0.11924265,0.869408732
1,0.445546135,0.98489991,0.905336877
0,0.0493610064,0.0151238945,0.00133183975
1,0.709472447,0.745612673,0.889748743
0,0.40854358,0.226406628,0.239619222
0,0.170664496,0.656095765,0.0121742495
0,0.308889651,0.0452304894,0.0195767112
0,0.378899378,0.703708791,0.00117597784
0,0.103125459,0.0444908958,0.0263785225
0,0.423329905,0.267611639,0.38780652
0,0.212449493,0.116796182,0.0027691206
0,0.0130118217,0.0801765808,0.0375067912
0,0.075461505,0.0865213343,0.049199043
0,0.834159335,0.0166097065,0.0188991471
0,0.0149986852,0.120872368,0.110443312
0,0.0475438868,0.0365667318,0.374137294
0,0.221115077,0.0102620996,0.0344512159
0,0.244799845,0.132996787,0.00068100033
1,0.455490346,0.960325745,0.626694301
0,0.582565545,0.0928645366,0.0588908307
0,0.0343704049,0.0147847471,0.0178800229
0,0.575461262,0.146689616,0.0729972387
0,0.180673094,0.00574319494,0.967734507
0,0.586208066,0.0938110116,0.181737695
1,0.30623635,0.880852125,0.972779227
0,0.588310145,0.0858242926,0.0316611899
0,0.222582067,0.0376183967,0.589923481
0,0.126840777,0.0882237494,0.00896819308
0,0.237527369,0.380864139,0.444276828
0,0.24820623,0.728097567,0.0805830891
1,0.682417279,0.547017925,0.352518555
0,0.214846458,0.906370351,0.000918372327
0,0.120340273,0.00643339227,0.00026281263
0,0.348732064,0.316100312,0.00589921275
0,0.0915400731,0.0620370288,0.00335132766
1,0.259754333,0.63931703,0.806932331
1,0.735486191,0.622138359,0.714827745
0,0.0584115947,0.173241544,0.0190878138
1,0.295609775,0.949393508,0.946359936
0,0.114315973,0.000843510023,0.0118522489
0,0.42563821,0.467454518,0.0137438337
0,0.773336771,0.0158196861,0.0185320283
0,0.0726659465,0.0127955435,0.00205176714
1,0.539562858,0.56739607,0.997239108
0,0.326144199,0.650533483,0.0542863938
1,0.65193285,0.974349253,0.840382999
0,0.298591103,0.0992719014,0.0315291214
0,0.361327174,0.340505829,0.0597897441
1,0.597106193,0.318584093,0.992725474
0,0.218435582,0.00230717838,0.00218247503
0,0.0257136396,0.00405456041,0.403217972
0,0.307700947,0.0108541003,0.0150973163
0,0.119205806,0.0769864413,0.131986938
0,0.800024472,0.0417455538,0.0730202801
1,0.362172521,0.646182837,0.801035804
0,0.0463469564,0.376666172,0.533419815
1,0.574138994,0.378419031,0.724239583
0,0.132017791,0.537443227,0.321344929
0,0.0395514507,0.113708939,0.0392928866
1,0.946807073,0.703568383,0.357539004
0,0.0547420681,0.376065997,0.000422392218
0,0.121060292,0.0409946883,0.00794567825
0,0.0453784045,0.0259687898,0.000805433669
0,0.688450441,0.013160973,0.00324910837
0,0.0627241972,0.039813549,0.0365702578
0,0.0312786307,0.104627954,0.666806431
0,0.197188633,0.0365785819,0.0866051226
0,0.244257238,0.0155868046,2.48972342e-05
0,0.0594647717,0.403463668,0.605307859
0,0.222195048,0.378328741,0.00305971202
0,0.168757038,0.113995725,0.00752891888
0,0.421405295,0.0452783796,0.00290413025
1,0.78991735,0.91101137,0.878482265
0,0.0855499433,0.381258523,0.00873175814
1,0.197864156,0.14938652,0.97242711
0,0.166307062,0.308179201,0.00638947687
0,0.378201057,0.322680971,0.0082035775
1,0.0988523977,0.880523105,0.998460978
0,0.0744119822,0.0220002813,0.00186868637
0,0.136972997,0.227687968,0.00826391723
0,0.226651837,0.309073002,0.00286428121
0,0.0462038758,0.911213278,0.102740927
1,0.500579827,0.798809453,0.98704825
1,0.106108925,0.835173578,0.939763795
0,0.0590345045,0.112401734,0.00676013762
0,0.0516877114,0.0221474424,0.818593
1,0.205631627,0.953386641,0.758385959
0,0.941404397,0.811027095,0.0379920876
0,0.10557429,0.0210578056,0.0078438133
0,0.331433618,0.0711247268,0.0503345032
0,0.607722571,0.066649896,0.00539696837
1,0.863843301,0.888351165,0.952663633
0,0.594122557,0.251754512,0.00592236549
1,0.107952694,0.147870961,0.905963528
0,0.272283572,0.26994638,0.0177987743
0,0.121027712,0.00212411248,0.387951098
0,0.0596681882,0.0354242674,0.00621111206
0,0.494201526,0.0774542335,0.0449505081
0,0.0494262945,0.385197783,0.000607748535
0,0.142572513,0.162053186,0.0697168208
0,0.165491839,0.00741693286,0.240479795
0,0.382560861,0.117647804,0.00213919186
0,0.207961431,0.351388499,0.00250026664
0,0.315231359,0.542863908,0.000657172364
0,0.517500233,0.0597718946,0.00826281749
0,0.181238289,0.0457985922,0.0014598489
0,0.267874473,0.194818179,0.349781217
1,0.217773885,0.522256552,0.558452362
0,0.126713143,0.103554681,0.0110842066
0,0.0220044026,0.14495272,0.00570456667
0,0.131398355,0.498284084,0.0591937239
0,0.76727189,0.00538071995,0.000550083867
0,0.459097403,0.0123211321,0.42964131
0,0.0588833555,0.724445714,0.789906724
0,0.50039059,0.181939725,0.00400276441
0,0.383190584,0.0136461291,0.00100186335
0,0.655963136,0.0219546224,0.0646568675
0,0.510127911,0.0504087497,0.207892692
0,0.0184204252,0.00332158286,0.00579922432
0,0.00165161702,0.124310779,0.0299828803
0,0.0665611662,0.00961514102,0.0779217654
1,0.0281276525,0.984111132,0.711954134
0,0.0200558888,0.679658577,0.002522375
1,0.851737719,0.248560686,0.967567294
0,0.425052123,0.31202436,0.0535540426
0,0.23388077,0.0623593411,0.311264762
0,0.0572744882,0.0561351405,0.00898093144
0,0.621227217,0.339182273,0.00154418922
1,0.0133154639,0.620763372,0.925438919
1,0.656860806,0.755102367,0.737929752
0,0.125185579,0.262165623,0.0128711675
0,0.675271499,0.0983056804,0.0776823377
0,0.671392956,0.00953290261,0.483588707
0,0.0460620133,0.706753767,0.00717746588
0,0.390064839,0.222806318,0.00594130424
0,0.174182091,0.0951010303,0.00301952403
0,0.355126186,0.127222425,0.000152823415
0,0.175495059,0.0704820337,0.00595501057
0,0.596496067,0.0131591255,0.0486102925
0,0.0505568128,0.00370038186,0.0452384472
0,0.726642683,0.385498124,0.00296678458
0,0.147815271,0.0344001184,0.0256906608
1,0.426195302,0.173217159,0.696844811
0,0.375142976,0.114832117,0.0776425606
0,0.0349432924,0.315079704,0.404845139
0,0.119615894,0.0155925053,0.0108820263
0,0.665738191,0.107953665,0.0106691336
0,0.201198134,0.136789385,0.0663735012
0,0.285576933,0.0370856846,0.593820325
0,0.538543908,0.152759388,0.00592990272
0,0.0302667775,0.00812907693,0.024272268
0,0.0604675876,0.00294470983,0.00531126495
1,0.827475849,0.699739743,0.997599486
0,0.15968989,0.0023653403,0.329311452
0,0.238277554,0.0187463296,0.0463371148
0,0.063017536,0.071601068,0.0650616928
1,0.535214625,0.26396166,0.976941537
1,0.507678558,0.619318279,0.742298896
0,0.31498233,0.0465707104,0.0899668212
0,0.344171001,0.0118110688,0.0016445453
0,0.222680951,0.032361166,7.1499273e-05
1,0.233092475,0.741883618,0.00451244105
0,0.228831925,0.0572850033,0.0260343484
0,0.0548702433,0.13367976,0.28041296
0,0.636060592,0.25086794,0.0118216814
0,0.180701645,0.171977438,0.000282206101
0,0.25704674,0.0727860965,0.739495601
1,0.337660377,0.979678883,0.986256588
0,0.538897671,0.233628171,0.0789476001
0,0.00910977029,0.132734452,0.0818603937
0,0.466321446,0.0541739292,0.00479486977
0,0.0829356495,0.0671672366,0.00245704881
0,0.423055459,0.14758579,0.00381100592
0,0.153418298,0.0021907139,0.307471822
0,0.272146098,0.00438192508,0.00536665389
0,0.196126117,0.175981072,0.00969184693
0,0.345588646,0.18422563,0.193101886
0,0.397906223,0.0174135617,0.0190082626
0,0.130878167,0.161543199,0.00132909641
0,0.282674963,0.175774257,0.0429131004
0,0.0495038019,0.130097266,0.0282606464
0,0.514498439,0.0574595819,0.283383886
1,0.0735847624,0.908938575,0.29749276
0,0.151831714,0.00801082721,0.0189672943
0,0.554738612,0.0153942748,0.633481694
0,0.423248324,0.185763187,0.0027977855
0,0.491613657,0.0905640931,0.691202623
0,0.448171113,0.150435224,0.21638364
1,0.821072304,0.837783865,0.982397224
0,0.0873456711,0.0586866882,0.146629142
0,0.16910546,0.00317080708,0.492880952
0,0.00871108857,0.188031098,0.0148699271
0,0.426348653,0.0838458002,0.00508319391
0,0.199688902,0.606518028,0.0736967434
1,0.335223725,0.472845806,0.477584459
0,0.037061003,0.466817146,0.239015656
0,0.119346621,0.151744451,0.0913364992
0,0.0870588359,0.229927303,0.0308791307
0,0.24775164,0.0812851974,0.00067547887
0,0.0558084286,0.194549499,0.00348842624
1,0.654639989,0.954781416,0.730384248
0,0.429631729,0.209600041,0.00461263289
0,0.418043581,0.16722001,0.00752866436
1,0.307774721,0.785596213,0.430881547
0,0.922022662,0.00770950119,0.288460474
1,0.34560535,0.311470395,0.997367785
1,0.0309935296,0.782197437,0.971090153
0,0.212941734,0.17694128,0.0051940457
0,0.61951101,0.344609908,0.00814674066
0,0.0984825351,0.00705528653,0.0173365237
0,0.145316123,0.0455920033,0.00875455589
0,0.283646106,0.212909958,0.0012598988
0,0.108861703,0.00663357377,0.00156441827
0,0.749373582,0.00875897727,0.000319587661
0,0.909361297,0.969441851,0.006002602
0,0.256843982,0.0357475684,0.04159782
0,0.201128939,0.0271047496,0.0735143274
0,0.496563399,0.0596965344,0.00049079056
1,0.717561681,0.786641315,0.759048916
0,0.101440737,0.128614919,0.186679305
1,0.397544653,0.483715856,0.230098654
1,0.597901629,0.41367228,0.151807102
0,0.0777250253,0.00712249368,0.125488031
0,0.0671928339,0.0139004949,0.0240774071
0,0.078136499,0.00312745694,0.0635024432
0,0.258356876,0.00622057765,0.0253767521
0,0.344837409,0.00723700145,0.00153617357
0,0.117440863,0.0624532199,0.13383542
0,0.0265939582,0.021520024,0.00645436498
1,0.681282963,0.917943989,0.992999868
0,0.708125976,0.510226476,0.80463291
0,0.044893211,0.30442246,0.00714062076
0,0.331220029,0.0191717577,0.012529337
1,0.498037282,0.807203584,0.998028536
0,0.119868929,0.138149841,0.0165607476
0,0.818469406,0.0363726418,0.0894958573
0,0.412244727,0.0671151809,0.00103454552
0,0.746181935,0.234496697,0.00128961961
0,0.0565286435,0.0326401904,0.00449564705
0,0.276763077,0.0374294987,0.000370842131
1,0.24355437,0.573039321,0.997098972
0,0.0940428368,0.0245033102,0.408151601
0,0.231787541,0.0896089099,0.00113990597
0,0.0295652571,0.772536326,0.0578155407
0,0.356497326,0.197377129,0.0521402585
1,0.537424505,0.645785703,0.704261389
0,0.305891524,0.0238888522,0.000988842833
0,0.455968389,0.101391628,0.00972165151
0,0.269082333,0.00159235257,0.000146582005
1,0.294832762,0.305154512,0.940531469
0,0.305549932,0.00606617937,0.00782144363
0,0.561266087,0.643203358,0.944139888
0,0.607040161,0.00183889045,0.0593430805
0,0.184470965,0.0358658173,0.103753835
0,0.0639523058,0.0373258354,0.0632121667
0,0.221158094,0.023609627,0.0553847378
0,0.0194430779,0.0225337676,0.0134497451
0,0.146550798,0.111562611,0.0210909084
0,0.404104216,0.119585104,0.792367852
0,0.133697293,0.00522663119,0.143118952
0,0.304559685,0.082704787,0.798141152
0,0.0112153996,0.129946989,0.000191307207
0,0.604639657,0.00788603226,0.0136690644
0,0.319541219,0.00112617014,0.188674108
0,0.144300078,0.101694948,0.663045198
0,0.663694027,0.0585542341,0.000232749903
0,0.170833211,0.0550750951,5.206755e-05
0,0.0274969429,0.638407567,0.0314181751
0,0.378587009,0.535191677,0.0138454108
0,0.287511533,0.196489647,0.0784884148
0,0.0189145342,0.105508464,0.023500269
0,0.289432378,0.0124951216,0.0401457773
1,0.43961399,0.997494583,0.974901096
0,0.305926931,0.58712524,0.029199947
0,0.246928282,0.0625984818,0.00147505663
1,0.512572669,0.973125806,0.479406391
1,0.591658782,0.179782484,0.999787552
1,0.0428885821,0.944205202,0.97164718
0,0.258821361,0.00857216195,0.00174259506
0,0.168553865,0.159253225,0.00655112375
0,0.0486039345,0.0222867881,0.451088562
0,0.250230746,0.628102674,0.856665872
0,0.0834300486,0.0965401734,0.00822146784
0,0.470352008,0.0403961515,0.00436399885
0,0.748930859,0.0197993397,0.0460014115
0,0.256539561,0.178239749,0.000280571381
0,0.186056976,0.174219965,0.0268609822
0,0.141040528,0.0162656505,0.0421736318
0,0.078204361,0.0445412062,0.0207900756
0,0.115751881,0.0975646408,0.0032795621
1,0.0676880994,0.969956783,0.879393842
0,0.127989597,0.00253168958,0.021309228
1,0.802275112,0.269844162,0.97869071
0,0.178631675,0.390763729,0.161312892
0,0.133149513,0.108119863,0.0146387778
0,0.637594021,0.00911964288,0.111233252
0,0.478718603,0.173385711,0.000707132399
0,0.0212239977,0.22197331,0.31082276
1,0.275638422,0.795915227,0.870608929
1,0.0227950992,0.519916832,0.76952358
0,0.817209444,0.295947063,0.323574511
0,0.142312593,0.0574858803,0.0178078719
0,0.441951139,0.0362415948,0.0352310427
0,0.401183547,0.0065227178,0.0156740645
0,0.488061539,0.00652737878,0.0329329567
0,0.302189482,0.0536568437,0.0139344339
0,0.260457111,0.0647300891,0.349802172
1,0.675042999,0.951476513,0.957935349
0,0.253686284,0.357422185,0.00232168946
0,0.111425709,0.00115599136,0.130381275
0,0.171679043,0.371558937,0.0114728944
0,0.126048022,0.010205824,0.00334493533
0,0.116665703,0.395110841,0.0157861216
1,0.727651118,0.0431448399,0.877941084
0,0.341409263,0.231888139,0.0729443745
0,0.276038063,0.037627536,0.0215010581
0,0.694015242,0.454332048,0.126262484
0,0.158250678,0.0913637386,0.000436854293
0,0.170663944,0.0496088908,0.478983368
0,0.458134939,0.0503423665,0.578739508
1,0.630435345,0.699728681,0.27340322
1,0.228928871,0.993236059,0.965671529
1,0.433586118,0.0255194595,0.818897397
0,0.701991274,0.100746605,0.00140300052
0,0.140430563,0.205276975,0.403510522
1,0.921830743,0.880405691,0.989957303
0,0.0969731381,0.0465720386,0.0380711266
0,0.645116241,0.08379511,0.0833753278
0,0.0444768942,0.0451986671,0.00386065392
0,0.0157707973,0.854498043,0.00756852593
0,0.32231215,0.00842586131,0.00120590741
0,0.328223116,0.0894065752,0.00104802276
0,0.727307764,0.161700001,0.0196139679
0,0.0188475973,0.819056245,0.0545104553
0,0.0666408446,0.0688790346,0.0102793992
0,0.318087894,0.0150475829,0.000522185852
0,0.105060501,0.0383036467,0.00132623492
0,0.0397100526,0.0532532639,0.887914268
0,0.0934954586,0.132462605,0.00429796533
0,0.0619390663,0.515683042,0.0416224486
0,0.0281790596,0.244716645,0.547182217
0,0.187627595,0.0224126566,0.0050946445
0,0.130931598,0.165894009,0.014207186
0,0.141310548,0.0958929328,0.240567938
0,0.157436036,0.0107000826,0.00124333496
0,0.87132771,0.261996933,0.0191438299
0,0.174769612,0.501145358,0.0122645703
0,0.0512134182,0.22133146,0.267432003
0,0.468325612,0.0383418159,0.207448515
0,0.290091874,0.14228221,0.0139996885
0,0.405339628,0.0278947844,0.00198235744
1,0.82072116,0.881346067,0.96589462
0,0.326769839,0.326746287,0.0038066597
0,0.445702349,0.491260177,0.0134789226
0,0.0935634592,0.0344797005,0.485175462
0,0.732618739,0.496068031,0.0276978839
1,0.899568383,0.370171123,0.997473755
0,0.0331728104,0.551974707,0.00470834241
0,0.123004675,0.00309721588,0.148109438
0,0.00887757587,0.0271463165,0.150825723
0,0.31970054,0.366686671,0.000486398944
0,0.0796731467,0.0187188853,0.00628191342
0,0.700215992,0.0543883064,0.174654589
0,0.400772824,0.0948370766,0.00594799886
0,0.0172980332,0.275935311,0.0541626737
0,0.635816334,0.00759966775,0.00201632991
1,0.727731554,0.324793579,0.204676895
1,0.144558595,0.803253862,0.996932769
0,0.367741825,0.0755433065,0.055863309
0,0.188222628,0.00866476417,0.51894769
0,0.35008028,0.0956814609,0.00737919083
0,0.404267796,0.0947681359,0.00300124069
0,0.0958270069,0.00313001202,0.00704902224
0,0.227288049,0.0754737263,0.00559427521
0,0.113659017,0.202935092,0.00270572166
0,0.386795094,0.182247391,0.115847111
1,0.192177414,0.408720228,0.992099288
1,0.146123491,0.436718314,0.983834967
0,0.358625289,0.0111291229,0.00595304296
0,0.0366482437,0.0517403491,0.00494632039
0,0.818625267,0.00261324174,0.00310439812
0,0.275414359,0.0564236836,0.0156489886
0,0.057852367,0.0686211373,0.0549400271
0,0.0552566091,0.345527474,0.00534544222
0,0.383946545,0.132384996,0.0395298172
0,0.0689313339,0.665907229,0.030869204
1,0.644794644,0.614240991,0.97896141
1,0.374440196,0.958458874,0.16264271
0,0.298469508,0.0241672521,0.444586507
0,0.103527784,0.195704905,0.0109106747
0,0.448661724,0.0222152602,0.00166886919
0,0.301810359,0.747694553,0.0416984863
0,0.5142461,0.36423487,0.182046645
0,0.0123511562,0.0641473705,0.0187008392
1,0.0170483731,0.159959254,0.982006915
0,0.12738662,0.181312828,0.064232604
0,0.424318521,0.0987981182,0.0139444233
0,0.241161352,0.450382022,0.00966072967
0,0.196543873,0.531219658,0.00361984576
0,0.244375594,0.0233276709,0.000481683496
1,0.196338453,0.967006979,0.0571988354
0,0.273749966,0.45383514,0.000185023784
1,0.433026508,0.171234626,0.699693951
0,0.028569023,0.601977937,0.00164671029
0,0.0830695148,0.0119320251,0.00881762054
1,0.83066536,0.0864896115,0.449727029
0,0.26279433,0.495561395,0.13445308
0,0.115528611,0.0269951469,0.0118143162
1,0.198962061,0.964907466,0.679230825
0,0.100773773,0.396292601,0.0745110416
0,0.0845119179,0.273568969,0.184744316
0,0.67270155,0.298073916,0.0230444766
0,0.143867023,0.0188402355,0.00598724733
0,0.0523352284,0.0170500727,0.041388005
1,0.0469125062,0.438153805,0.969964133
0,0.865467968,0.0207887054,0.0357234683
0,0.425360353,0.0245129286,0.000560016375
0,0.147463047,0.0512878485,0.2643614
0,0.0374166423,0.28704603,0.0290151229
0,0.343986312,0.0615890583,0.0597662295
0,0.356893493,0.234658991,0.145509046
0,0.525316667,0.119597953,0.331811733
0,0.18081905,0.0292654542,0.00219432081
1,0.712547931,0.481499531,0.80555873
0,0.0517412499,0.0260696576,0.0681201672
0,0.458445089,0.660886776,0.508906502
0,0.730660753,0.303988004,0.533485306
0,0.182573464,0.0617916059,0.126244715
0,0.450940821,0.0327395724,0.00677634107
0,0.329842172,0.339249833,0.0221711234
1,0.464346868,0.590180656,0.161731384
0,0.0424373808,0.022931276,1.35508138e-05
1,0.640425836,0.874787948,0.799002954
1,0.144290469,0.507968547,0.340091744
0,0.120327735,0.0545590092,0.000820968519
0,0.143286185,0.236640663,0.468960709
1,0.479327204,0.896516892,0.912226568
0,0.0318487118,0.0327886643,0.029746154
0,0.113719054,0.739090648,0.0498388288
0,0.078151104,0.341474002,0.762097247
0,0.062254048,0.20041741,0.0703009764
1,0.714347703,0.976413174,0.997495501
0,0.545152076,0.0029531333,0.00330894068
0,0.285424274,0.121460756,0.0194307574
1,0.343107957,0.862757325,0.932529197
0,0.532120149,0.018665573,0.00160025907
0,0.0707279939,0.0863439507,4.41271334e-05
0,0.224497464,0.0300859064,0.000185003842
0,0.581460655,0.139715116,0.00106135133
0,0.0201596025,0.0528789722,0.000177923872
0,0.0908586133,0.0338197786,0.29708847
0,0.579912882,0.208834104,0.102253557
0,0.196285151,0.139371767,0.000696336826
0,0.412062614,0.0525181704,0.1470617
0,0.0138420144,0.0158520042,0.00109983615
0,0.463661843,0.61673436,0.00199495305
0,0.265809629,0.116202921,0.00245935232
0,0.201096078,0.0203232982,0.0157555028
0,0.188429415,0.27046615,0.04579251
0,0.19046051,0.0449280839,0.0936179362
1,0.032201023,0.978286141,0.994792113
1,0.053387731,0.6608785,0.571362005
0,0.787194499,0.000870808359,0.00647495616
0,0.220149648,0.402678096,0.120440122
0,0.0231596635,0.079783267,0.00130518269
1,0.914047196,0.760127639,0.972349322
1,0.759558246,0.185692628,0.21620608
0,0.0563956924,0.14333496,0.23299682
""",
"""Truth,Linear,Forest,Fusion
0,0.2637706,0.11391466,0.000191731599
0,0.00717794196,0.00120680867,0.202121704
0,0.0474022918,0.00334122911,0.0212110379
0,0.104353016,0.0191680997,0.0324307885
0,0.194821766,0.00638358789,0.00442766009
0,0.0431365697,0.135988474,0.0333057053
1,0.272669516,0.107479656,0.845568941
0,0.126040119,0.0163206356,0.00551743636
0,0.218532848,0.00111722208,1.75352816e-05
0,0.000551383343,0.0657051606,0.613547787
0,0.0350867107,0.0043574957,0.0335356696
0,0.366290799,0.16530067,0.0807508864
0,0.184296099,0.0302240484,0.00215839804
0,0.00851367273,0.00619791002,0.000249854403
0,0.0197199754,0.766478962,0.855653463
0,0.864337703,0.0595843959,0.00755394007
0,0.319407685,0.0567411973,0.000637030678
0,0.0744738019,0.00369319213,0.0156430445
0,0.0819300269,0.000166374804,0.157168761
0,0.140194457,0.039885641,0.0273368029
0,0.0444786466,0.0960656049,0.00248083917
0,0.00490103271,0.0674624332,0.0101111809
0,0.0849392341,0.052121777,0.0445230672
1,0.943391353,0.00461360228,0.16401841
0,0.0325969638,0.0120069915,0.0123146029
0,0.0557860449,0.116696976,0.01843962
0,0.144300911,0.0285896036,0.0226324162
0,0.0591384675,0.0574798252,0.0092035772
0,0.118480928,0.10727857,0.0266139609
0,0.0592166293,0.00451737492,0.000378080779
0,0.0404217352,0.814024315,0.187730974
0,0.0731026805,0.0224436915,0.00467286502
0,0.0297834607,0.0242419762,1.8311408e-05
1,0.156516793,0.236287835,0.760510124
0,0.0303290119,0.0031285238,0.0426877033
0,0.42713296,0.00853511212,0.034199383
0,0.115208261,0.253915561,0.0124126646
0,0.581429968,0.0248641757,0.00553448775
0,0.00578883645,0.104571375,0.0162126516
0,0.101067763,0.064234399,0.000480252769
0,0.0351054545,0.0713104496,0.00313057966
0,0.0111903732,0.248089393,0.421674144
1,0.0559907541,0.943935836,0.994083387
0,0.602865015,0.0119147173,0.0662556281
0,0.0457352078,0.312616932,0.000504104725
0,0.0292783964,0.0422805654,0.177481675
0,0.092282081,0.232646414,0.0302592268
0,0.0333500587,0.140743876,2.11034216e-05
0,0.0673297392,0.0203672455,0.00308867991
0,0.0628117645,0.0190420429,3.99253046e-05
0,0.0313951494,0.0609835952,0.00323282906
0,0.236608729,0.169288401,0.00161035539
0,0.0912985491,0.111883235,0.000948201429
0,0.027596855,0.0586785742,0.00568502781
0,0.00750174237,0.0589143342,0.0180947377
0,0.294085028,0.00850522275,0.00106799258
1,0.425172218,0.704130719,0.363391238
0,0.243739908,0.000168701279,0.155058029
0,0.0101270374,0.0430646102,0.0305720574
0,0.0659658254,0.0147084045,0.0178649836
0,0.00800390785,0.0270204336,5.04487244e-05
0,0.0598227297,0.182535185,0.0577401634
0,0.119352015,0.0407178433,1.69317255e-05
0,0.0753540318,0.050830723,5.5546259e-05
0,0.0644290106,0.000438223048,0.0500917123
0,0.103706474,0.00473228308,0.0104996022
0,0.0610727017,0.00324012509,0.000599378676
0,0.0248454523,0.364473643,0.00284425867
0,0.0215742454,0.138432208,0.23587861
0,0.0912091805,0.0101295453,0.688049037
0,0.0253393128,0.609701822,0.0760273267
0,0.0855798823,0.0438485756,1.44644602e-05
1,0.328438499,0.977212028,0.626631893
0,0.496169847,0.000770590772,0.00633114564
0,0.209878631,0.0622760671,0.0332100591
0,0.0276022247,0.000323751128,0.0240126749
0,0.0273785138,0.1396213,0.130388043
0,0.157329132,0.682341528,0.000286481701
0,0.0259299634,0.0252305711,0.188108137
0,0.504555388,0.00205848494,0.0824068711
0,0.24621147,0.0631002982,0.0532998459
0,0.0205016579,0.0172933206,0.000739012198
0,0.437185318,0.488016707,0.020537724
0,0.160625663,0.0142902633,0.00371779855
0,0.180958743,0.169082566,0.00417226868
0,0.413385109,0.382856219,0.002521035
0,0.111649902,0.0702657674,0.00603114064
0,0.0508292454,0.0917369269,0.000704134686
0,0.576609214,0.031748541,7.04334464e-05
0,0.0228375492,0.161093387,0.27190501
0,0.117082526,0.000386739157,0.016787802
0,0.105798151,0.283487569,0.00156570358
0,0.460148083,0.000519099422,0.00705162996
0,0.125071551,0.065179845,0.000429611839
0,0.0391455206,0.0224541286,0.0610236466
0,0.197656232,0.13110439,0.004733265
0,0.0133877169,0.0496110053,0.00384776466
0,0.027412136,0.0864610195,0.00903200837
0,0.221842417,0.382220448,0.000440208835
1,0.0790104311,0.0121308792,0.536056355
0,0.0398406717,0.0105283789,0.082468685
0,0.00982239468,0.00745125047,0.00157710829
0,0.228927268,0.001210946,0.805974637
0,0.441953951,0.0383665423,0.00423129588
0,0.437082117,0.442180315,0.0860318242
1,0.0289645309,0.111859561,0.114534437
0,0.00292418915,0.000567222082,0.000620315727
0,0.00794014681,0.0449310924,0.308601166
0,0.268520619,0.00814853925,0.233093373
0,0.0680525208,0.238001134,0.0212196195
0,0.055611992,0.0908280121,0.842452884
0,0.0583795996,0.0413711114,0.00104209
0,0.00977447164,0.00930022064,0.0149747646
0,0.119837795,0.00176111352,8.22951654e-05
0,0.00541198672,5.64271468e-05,0.0849015688
1,0.62672848,0.935390902,0.544031655
0,0.146305691,0.104822024,0.00162668737
0,0.0343138209,0.00431713381,0.0474787196
0,0.163905167,0.0207422056,0.0181541207
0,0.0856233587,0.000947347679,0.00761584412
0,0.0131748079,0.0241315998,0.001485149
1,0.709999473,0.0481362919,0.0394074315
0,0.442880379,0.0190763691,0.365895728
0,0.0711740965,0.0181961918,0.769357422
0,0.0177519902,0.00333000779,0.000342784553
0,0.0634697608,0.00134770896,0.000534265584
0,0.00937494895,0.305395244,0.0011266035
1,0.13822161,0.920373648,0.192465362
0,0.0485286487,0.000655392957,0.204692355
0,0.0601887805,0.0232764321,0.000603651974
0,0.740392649,0.00632866717,0.0840955881
0,0.0205775733,0.222219792,0.000373411755
0,0.0189948987,0.166055217,0.00970267171
0,0.0553399253,0.00968693666,0.0672974493
0,0.0405637327,0.345955747,0.000103349474
0,0.0232556959,0.12774881,0.00996973073
0,0.330539834,0.146549303,0.00267026033
0,0.0066677367,0.0361148517,0.0080258337
1,0.0588022858,0.174951141,0.479871456
0,0.169995072,0.0328499647,0.0129555618
0,0.0124068776,0.0447739846,0.00145614122
0,0.0603438374,0.0814880788,0.00155256587
0,0.0827114826,0.385530251,0.00381986609
0,0.00585161352,0.0951134419,0.00381812336
0,0.0899818167,0.137669039,0.197107101
0,0.780011253,0.00139001125,0.00871012917
0,0.0750304077,0.312873316,0.0106258086
0,0.00678092641,0.000961623889,0.00362601574
0,0.671447525,0.0438702998,0.000198352294
0,0.137743597,0.000512045029,0.0305448168
0,0.0154369399,0.00499799339,0.00952664639
0,0.07333611,0.0240945465,0.000190463213
0,0.274925496,0.00868021371,0.232054784
1,0.281565939,0.332413433,0.198595522
0,0.158419929,0.0122129785,0.0040957426
0,0.0283869021,0.0111863454,0.0530879419
0,0.192033335,0.00909994354,0.00131249103
0,0.060287167,0.0348785316,0.011410997
1,0.715666997,0.163840379,0.947949985
0,0.0924320005,0.0622860464,0.0261582646
0,0.0858666363,0.765686584,0.00382267212
0,0.0819891332,0.00094500213,0.115984278
0,0.0343866796,0.00164467835,0.00744601902
0,0.0134191596,0.00592753215,0.0229618887
1,0.506208201,0.535935107,0.900694723
0,0.298996344,0.0618167808,0.386763801
0,0.102202314,0.014219263,0.000208544645
0,0.00569065384,0.0167126581,0.000332366551
0,0.602138741,0.00435204461,0.00210063002
1,0.782024507,0.138174342,0.784645953
0,0.0191736402,0.062900758,0.000521612114
0,0.207019958,0.0199276821,0.00187506462
0,0.0922793978,0.0310160825,0.00626926187
0,0.0324193511,0.126617777,0.00185554885
0,0.151627505,0.303003732,0.00499358868
0,0.0732479438,0.00414605089,0.00392607972
0,0.163417115,0.00364008097,0.00287099882
0,0.102447237,0.0409877502,0.0153250977
0,0.0466102207,0.0540411119,0.206983622
0,0.0540000272,0.000259236399,0.00652696885
0,0.0183938328,0.185792332,0.00240366214
0,0.349542533,0.000733211109,0.00494509999
0,0.668471559,0.00525613498,0.0234200776
0,0.0423584095,0.0542395935,0.00834898458
1,0.257750516,0.149710948,0.999599248
1,0.712701143,0.138022918,0.945545659
0,0.317946285,0.00190434482,0.000639036605
0,0.042793306,0.079125544,0.0012120806
0,0.0131641783,0.11872538,0.000659984815
0,0.0202252649,0.0033000754,0.0109235927
0,0.321482869,0.0535296287,0.729299248
0,0.0695836579,0.00314172371,0.0048419062
0,0.041679589,0.0958977507,0.0153546306
0,0.203812986,0.242394143,5.48652179e-05
0,0.084512146,0.160975916,0.000737102954
0,0.0625871064,0.0358610876,0.0802590812
0,0.450639986,0.0733458615,0.121898404
0,0.413786855,0.0325404495,0.406610607
0,0.232035192,0.00590207428,0.0445108157
0,0.3612741,0.159149928,0.00514900297
0,0.0485922832,0.00190483123,0.199727436
0,0.0133105418,0.0190436843,0.000415104317
1,0.161514426,0.0649567561,0.984841347
0,0.0861736753,0.000790961342,0.00476231179
0,0.150157114,0.00481507776,0.00153841166
0,0.327746093,0.00942357062,0.00376424923
0,0.0353466801,0.019507082,6.40559236e-05
0,0.0837731958,0.534527898,0.0046247945
0,0.274235873,0.885864282,0.422640842
0,0.0802775084,0.00362304982,0.160730068
0,0.303151943,0.0946604056,0.0803101133
1,0.431982295,0.497200754,0.85611055
0,0.29642032,0.0124245292,7.1625995e-05
1,0.159341839,0.063765583,0.542101834
0,0.0301478326,0.914745312,0.0122618716
0,0.0899089607,0.0733113084,4.53837612e-05
0,0.0628501745,0.00513738734,8.08123082e-05
0,0.203767317,0.0361943919,0.00129437911
0,0.13842658,0.00305919685,1.70615096e-05
0,0.228950157,0.0640205774,0.125793237
0,0.0101215401,0.408630883,0.000122695347
0,0.0779726207,0.0258334119,0.00313473535
0,0.165010753,0.0120865781,0.00108300377
0,0.0277951005,0.00133394768,0.000256863385
0,0.364529225,0.00139136245,0.00405661472
0,0.122115098,0.00418751078,0.00129532945
0,0.0861229267,0.0330698164,0.0014390601
0,0.0109236463,0.413053651,0.000105939483
0,0.00782699126,0.459550967,0.0550038799
0,0.294110345,0.01093336,0.00575384425
1,0.598559799,0.0434479661,0.192312941
0,0.536770941,0.00325822914,0.0774221392
0,0.183407548,0.0253802466,0.0035664537
0,0.0546991656,0.000489449659,0.0109322377
0,0.226988985,0.00588871486,0.000112287462
0,0.302307175,0.0126230639,2.54757612e-05
0,0.87611926,0.235995547,0.00922469173
0,0.0356547052,0.138069026,0.00042415414
0,0.363870919,0.0747147924,0.00470851873
1,0.261379687,0.211892212,0.628536489
0,0.0409950664,0.0231740995,0.0263461964
0,0.0570933767,0.00288011219,0.224797586
0,0.00555026451,0.0142653416,0.184458602
0,0.345478022,0.0248169265,0.0013007249
0,0.0375258244,0.00354933502,0.813569461
0,0.0207272191,0.207906464,0.000605771955
0,0.0553138462,0.0285694461,0.0355540358
0,0.0435658611,0.00673750063,0.00125443081
0,0.020693693,0.0282275608,0.000475775449
0,0.018013576,0.0411657607,0.062867065
0,0.148155423,0.199616313,0.0291565723
0,0.128934394,0.0214183053,0.000235633481
0,0.173302083,0.00115040818,0.000137463796
0,0.0199543981,0.0409518701,0.000307805252
0,0.0206778484,0.00735131698,0.00632879035
0,0.152648516,0.115923386,0.000760715855
0,0.00720666875,0.103482231,0.0168051481
0,0.136790154,0.18888502,0.00161004945
0,0.113837143,0.00957496457,0.0163163573
0,0.308367823,0.0569658071,0.795667548
0,0.018692096,0.0105791826,0.00117121001
0,0.0276902148,0.000870878192,0.0346432347
1,0.0153622666,0.56403082,0.726790667
0,0.438692988,0.0158249229,0.154822026
0,0.0801014795,0.0488592873,4.26214737e-05
0,0.00698730458,0.244747155,0.00414982946
0,0.230947955,0.00597211493,0.000115634739
0,0.742806453,0.00100053863,0.00119037407
0,0.0675523495,0.012078422,0.192568801
0,0.0483039742,0.0122585905,3.42888784e-05
1,0.304556293,0.0249646709,0.174559653
0,0.218006579,0.0354095092,0.011434587
1,0.062487231,0.231980106,0.981101057
0,0.00295103229,0.0851095647,3.81424922e-05
0,0.0682330281,0.209109341,0.000163392329
0,0.0925252103,0.0037390264,0.0434756897
0,0.121137285,0.181859169,0.108069662
0,0.0542168789,0.00662426513,0.00266024695
0,0.48332474,0.527057039,0.753348262
0,0.0719667771,0.0168798128,0.00155406408
0,0.0687451525,0.121667611,0.00706494216
0,0.184927677,0.00222217003,0.00157364095
0,0.282558064,0.201369194,0.0877605019
0,0.311817684,0.195096297,0.00886257349
0,0.0263291788,0.0965901812,0.00203723518
0,0.0106562308,0.122580706,0.139527483
0,0.0725481616,0.108311,0.00496164339
0,0.0931607985,0.0059925714,0.681110274
0,0.411336502,0.00987856826,0.0367471105
0,0.24506637,0.0881885526,5.35202719e-05
0,0.276598278,0.14534903,0.0041938865
0,0.322919237,0.288627589,0.278919177
0,0.0127746247,0.0251962983,0.453216007
0,0.0187275941,0.00649183706,0.170147447
0,0.0626490161,0.0018963078,0.0257318173
0,0.213628806,0.024647044,0.0366473416
0,0.0688490966,0.0293853103,0.216834173
0,0.0400079675,0.0110193879,0.128846367
0,0.349382845,0.067619006,0.000915510416
0,0.257795202,0.0210763557,0.177953627
0,0.00252629525,0.184751825,0.000297552844
0,0.0291264863,0.0186911339,0.0435070048
0,0.0295968266,0.00889657129,0.000395055329
0,0.0702209479,0.00743382673,0.000201625182
0,0.155118579,0.0739800156,0.0210945974
0,0.0617098235,0.189351816,0.0176571251
0,0.20567775,0.242837131,0.0856662287
0,0.0830442679,0.0116072172,8.29404253e-05
0,0.188062867,0.00250972203,0.00866183084
0,0.0814023021,0.289789214,0.000424309356
0,0.660283877,0.0178908985,0.0101543739
0,0.052087983,0.304300209,0.211858396
0,0.324528983,0.0569218003,0.0905391647
0,0.142224554,0.00551768644,0.135800024
0,0.0704449915,0.056755505,0.0155219023
0,0.0209911977,0.0654007266,0.135938676
0,0.00419497625,0.0115534723,0.0077170718
0,0.0746791138,0.00667986051,0.0304085212
1,0.8401187,0.180298231,0.828646596
0,0.0163693155,0.015692935,0.540178794
0,0.0230424208,0.039158238,0.000511365367
0,0.00446543153,0.138175399,0.946783268
0,0.0630842892,0.0384741219,0.000573014105
0,0.0579543023,0.013994769,0.469944824
0,0.0126801831,0.0877352261,0.0049720015
0,0.0245359348,0.0183051078,0.247959491
1,0.0303238052,0.975312457,0.184373819
1,0.5364801,0.299841423,0.0646952737
1,0.467354196,0.516364314,0.0132129925
0,0.0216392719,0.00594109347,0.0013700723
0,0.0923527887,0.108322124,0.00188609235
0,0.121463532,0.053467569,0.396168488
0,0.240165819,0.019203688,0.0630738778
0,0.00818526618,0.0604693279,0.934233804
0,0.0637068515,0.0850860255,0.0130047165
0,0.0816076124,0.0300677031,0.000566700068
1,0.168300051,0.287962386,0.904852522
0,0.0427157955,0.00935854824,0.000401615822
0,0.00311648944,0.0157731815,7.17091411e-05
0,0.0317864305,0.00758024463,0.00131395975
0,0.181960766,0.231267969,0.837399656
0,0.103116781,0.126042577,0.00510505017
1,0.515356952,0.205374587,0.955653783
0,0.00412345148,0.0143172357,0.026023179
0,0.396099478,0.00253610229,0.00355247141
0,0.030031344,0.00221925616,0.0742977088
0,0.0561384571,0.00606446184,0.0133845301
0,0.376591536,0.00123557606,0.0118674875
0,0.0346603379,0.00516276781,0.194508731
0,0.0657641378,0.120185565,0.00905259947
0,0.00329312533,0.0189450963,0.00882212791
0,0.0172772004,0.372384528,0.0412092268
0,0.052432215,0.0515541604,0.0802986649
0,0.0196720586,0.0426222305,0.0144510125
0,0.0127894253,8.08249287e-05,0.00873082412
0,0.0148320643,0.00149542009,0.0222353373
1,0.413610117,0.220968429,0.996888687
0,0.0378511234,0.112239488,0.00441364444
0,0.096957218,0.384269137,0.0181127838
0,0.129238677,0.00250746336,0.000919034917
1,0.156064662,0.948461778,0.553960987
1,0.608111411,0.266122348,0.897914143
0,0.06067987,0.0143916171,0.00552878676
0,0.0385198433,0.0724805758,0.982425488
0,0.659259068,0.000477148786,0.00327214028
0,0.00203660456,0.00936090192,0.0111250586
1,0.00284484152,0.146531295,0.83370736
0,0.0134244218,0.0106556733,0.000292764355
0,0.357393733,0.0625493947,0.00188551885
0,0.0174223311,0.00173128975,0.0102070801
0,0.211000576,0.0163952449,0.0057515066
0,0.0375647081,0.0257208664,0.0209467056
0,0.0149965559,0.0658461447,0.0159874257
0,0.0461495522,0.0277226916,0.011823154
0,0.427827368,0.0588392466,0.00865376927
0,0.0216412104,0.327825386,0.0155055458
0,0.185071886,0.0044896994,0.0080877152
0,0.3189873,0.0628781215,0.0832118265
0,0.370773372,0.338036659,0.291389338
0,0.0603362157,0.439872536,0.0224051774
1,0.118247443,0.211623688,0.438198401
0,0.195240142,0.0476587333,0.00719708533
0,0.468865745,0.0124263997,0.00103064458
0,0.0277936059,0.291420933,0.0010985718
0,0.0675855739,0.00133348038,0.0826556996
0,0.655434409,0.195163089,0.0916835276
0,0.0724588724,0.478462764,0.000273336784
0,0.297000009,0.00424256354,0.000130225759
0,0.102350103,0.000353788906,0.000363354858
0,0.0340861375,0.00463670752,0.000887027464
0,0.397805101,0.0562855504,0.0588755887
0,0.269427424,0.0464817178,0.428495397
0,0.0440921092,0.0527525626,0.00421600684
1,0.0639137086,0.811702584,0.891200434
0,0.0496908894,0.106366537,0.000442999521
0,0.0915847424,0.00132748794,0.00146070418
0,0.0494122018,0.0296134971,0.0040350277
0,0.127766502,0.00027210203,0.00188790164
0,0.0687996401,0.0198786831,5.31184746e-05
0,0.0318097499,0.0922864419,0.00950764605
0,0.117271644,0.022059928,0.0067446271
0,0.0981874407,0.335472144,0.126915601
0,0.0719756753,0.017045972,0.0348046803
0,0.0357991163,0.00302892099,0.0755955992
0,0.786290976,0.00284061876,0.288964792
0,0.311761045,0.110146199,0.000982544465
0,0.0303423871,0.00478800557,0.757802496
0,0.248268729,0.397334803,0.0142561669
0,0.103462758,0.0155251497,0.34527834
0,0.158564883,0.0405002958,0.00083925711
0,0.0219453879,0.00820603538,0.000629493629
0,0.0962761926,0.351525718,0.000685990532
0,0.0606902562,0.00105748348,0.0018429358
0,0.783876451,0.0829271984,0.0511047556
0,0.19006645,0.000255712946,0.0349731163
0,0.114049112,0.0217379009,0.00277472707
0,0.00969602985,0.0278340336,0.0206018135
0,0.15573029,0.000217106304,0.0151330419
0,0.263464533,0.0446517091,0.00259655569
0,0.401636968,0.0279667443,0.000140844208
0,0.00487900081,0.000742251191,0.279627804
0,0.501436261,0.0289180338,0.012826912
0,0.0247847296,0.353718278,4.37894862e-05
0,0.0288641472,0.00546568118,0.00434777457
0,0.151807225,0.0431687367,0.0684385491
0,0.075269126,0.00398545988,0.000371726689
0,0.0468217945,0.0440742409,0.0183596284
0,0.282346673,0.188232626,0.00663974883
0,0.0940324149,0.00495909941,0.000488202043
0,0.00813274834,0.830445629,0.00169536432
0,0.0430947525,0.00999933265,9.6381197e-05
0,0.111271428,0.0228566051,0.0058502367
0,0.366510685,0.0148017047,0.00980352566
0,0.0440756043,0.00477263865,0.121504264
0,0.0314165187,0.0301564726,0.00859660191
0,0.727842673,0.0467799369,0.000612226649
0,0.0595882351,0.0144505356,0.00728040854
0,0.17144616,0.108881508,0.000307059591
0,0.233228067,0.0434470163,0.00415020571
0,0.0036924534,0.0383250583,0.122543628
0,0.264537413,0.0563938675,7.95203798e-05
0,0.0158566393,0.138535897,0.00192771925
0,0.0589077452,0.0163284559,0.000737385144
0,0.0124861778,0.110985311,0.000979357555
0,0.533764232,0.113999134,0.207922015
0,0.00255067327,0.0562029497,0.00083813393
0,0.15041705,0.0639701371,0.000308336097
0,0.159253011,0.0063559024,0.147822563
0,0.173779304,0.0309216098,0.0387378869
1,0.393382291,0.940698778,0.0396768683
0,0.536225012,0.0481146839,0.000530354282
0,0.0340475833,0.0264141402,0.593931842
1,0.889733137,0.275085,0.622838138
0,0.0611358267,0.00408193516,0.0245137423
0,0.008750826,0.00153338725,0.0251206505
0,0.0841125373,0.0130308991,0.00293385339
0,0.0557357391,0.00129078065,0.00344525074
1,0.168574249,0.444364547,0.706467207
0,0.0627665558,0.0170770971,0.000287458179
0,0.00496838684,0.0259523181,0.0763663217
0,0.0727917337,0.00951829749,0.00025944475
0,0.00541414699,0.0146317302,0.000830927553
0,0.0621403099,0.00199703243,0.0053236199
0,0.154030196,0.000993409227,0.0012087343
0,0.0214488039,0.0252804745,0.000399831673
0,0.0152306633,0.00673182167,0.0122734594
0,0.0809303273,0.108897431,0.000194486088
0,0.218952328,0.0178519735,0.00022162414
0,0.00273580233,0.00720994323,0.0027274304
0,0.090996178,0.0180759871,0.00549899131
0,0.104254441,0.00901436312,3.02190747e-05
0,0.374544261,0.00257726915,0.000428070298
0,0.182487621,0.0581337985,0.00506781579
0,0.00892110434,0.536054765,0.644896248
0,0.0200595817,0.000908767047,0.0365991777
0,0.00751485902,0.0299246543,0.00489405452
0,0.122152383,0.0143640982,0.000467226385
0,0.608869165,0.00298443975,5.12096778e-05
1,0.369096351,0.85043047,0.960637914
0,0.00838871663,0.280784009,0.00307434236
0,0.0905292691,0.151359076,0.00476886156
0,0.181542143,0.129392661,0.00637178535
0,0.0538320576,0.033738801,0.0062034227
1,0.824592553,0.374917406,0.694309882
1,0.514056332,0.936691039,0.993622271
0,0.084986149,0.00102742551,0.00466899072
0,0.0419873068,0.805557218,0.0381744973
0,0.36291639,0.087456835,7.85585173e-05
1,0.114658569,0.254360356,0.483681562
0,0.380866745,0.0071574695,0.00439265743
0,0.10178714,0.00122302764,0.00950164978
0,0.222411751,0.0810108284,0.000453445464
0,0.00471975151,0.0170705007,0.00298788445
0,0.0114588623,0.00134448983,0.0126587137
0,0.3603537,0.0463204451,0.156571197
0,0.0937853203,0.0305714782,0.516398644
0,0.407311398,0.450023874,0.000470078889
0,0.0445672767,0.0183590114,0.0294501164
0,0.0665076962,0.115931876,0.0140232668
0,0.30346759,0.031002239,0.00130794983
1,0.450701231,0.50419857,0.102738823
0,0.107104444,0.00884768588,0.000551442866
0,0.190524525,0.00789077639,0.120430698
0,0.0147542484,0.00241984649,0.516345875
1,0.0131928816,0.756158278,0.133303464
0,0.972037237,0.00565278921,0.00874440499
0,0.213655335,0.0150750161,0.000591280524
0,0.00981355346,0.0328946458,0.257952878
0,0.0425491739,0.00150824394,0.00413260739
0,0.730585254,0.0258841834,0.00986107571
0,0.0129749721,0.631441256,0.218568786
0,0.107738911,0.0133468649,0.00181390875
0,0.00408278159,0.0812671419,0.0317053087
0,0.567902959,0.0107200096,0.850851535
0,0.0275046417,0.137613741,0.00058487647
0,0.0745804734,0.151964689,0.00183800487
0,0.0542538365,0.00116947599,0.0034526842
0,0.894776989,0.0818723994,0.00369822002
1,0.078274183,0.855099908,0.61971674
0,0.268428474,0.125434362,0.131226773
0,0.0555797896,0.160598842,0.0175562553
0,0.113248286,0.00567874294,0.0068839033
1,0.11970802,0.288345557,0.0349334684
0,0.115652604,0.00148554609,0.00735766275
0,0.00703530465,0.154291176,0.403190284
0,0.0635617461,0.0717388547,0.0042917071
0,0.203408866,0.0438325323,0.0828677076
1,0.0216846887,0.0386246964,0.988026394
0,0.00886418499,0.159275136,0.337808598
0,0.185674983,0.00218074314,0.026563917
0,0.235294702,0.000531314103,0.00258668702
1,0.576450715,0.0518426328,0.776681298
1,0.807835331,0.608587647,0.434063184
0,0.0225716575,0.0870665962,4.84989788e-05
0,0.0157784556,0.0127699631,0.0307245835
0,0.0378397255,0.00315038699,0.0246268751
1,0.697430363,0.336094208,0.559491684
1,0.44694972,0.395476024,0.00155617425
0,0.00340619792,0.0637336108,0.00156242662
0,0.45338268,0.000142957493,0.342977263
0,0.1231421,0.0182806589,0.0106152615
0,0.0585389025,0.0067765525,0.00108609707
0,0.395624965,0.134700065,0.00140162778
0,0.120406671,0.436103094,0.00244974508
0,0.0900709563,0.25577996,0.00324982975
0,0.0223524315,0.037682057,6.30579242e-05
0,0.186169389,0.119772374,0.00156015592
0,0.0116610798,0.00127419182,0.000795065963
0,0.37312664,0.136687298,0.453465409
0,0.0113953253,0.0665641665,0.0492010597
0,0.00726244385,0.0375726426,0.0652672824
0,0.00305463504,0.0468904599,0.0173969758
0,0.165559186,0.00433829265,4.22000129e-05
0,0.580921054,0.426346328,0.000133830252
0,0.067623277,0.020018807,0.564440475
0,0.0261371633,0.0313449014,0.00119055759
0,0.0059020615,0.31384285,0.22297692
0,0.100434008,0.0052043897,0.164829709
0,0.229423868,0.0106492509,0.0305592289
0,0.0275996459,0.0286524779,0.00606244545
0,0.0315500453,0.0013120255,0.000422263807
0,0.288529796,0.0246753168,0.00263674282
0,0.345666076,0.0680527346,0.000820413342
0,0.111791422,0.000718456401,0.00348064292
1,0.103256335,0.475754872,0.98883007
0,0.0619176219,0.00240846402,0.0107345653
1,0.257859057,0.183981421,0.876762348
0,0.554241466,0.0515575717,0.0182170285
0,0.186573691,0.124252816,0.000885927194
0,0.208403167,0.0732391304,0.00135345266
0,0.124326089,0.0226885776,0.837537786
0,0.199042083,0.00226835019,0.00425191039
0,0.0535192508,0.0412576805,0.00222439014
0,0.368092915,0.00597962979,0.00827670078
0,0.0256936036,0.0517031072,0.00144303569
0,0.198438564,0.00548480887,0.00189990497
0,0.0107718419,0.552460757,0.00381592297
0,0.00296886646,0.0154393917,0.974944475
0,0.140001859,0.00831462405,0.00150439052
0,0.0253798728,0.00205226957,0.750830535
0,0.00503458532,0.026885042,0.00082173565
0,0.0757998634,0.00103394486,0.216565593
0,0.259693951,0.00495284083,5.68404113e-05
0,0.0314413164,0.0747296325,0.211314721
0,0.159333498,0.0146833138,0.00765542238
0,0.196631321,0.145747809,0.926472541
0,0.172017599,0.00198699599,0.00274208936
0,0.0184624473,0.00178832074,0.00807850972
0,0.0810735193,0.0510410829,0.0286617062
0,0.0810014217,0.0188626212,0.00256020087
0,0.0734580833,0.00671810643,0.00343245206
0,0.0511150386,0.527102458,0.0774063098
1,0.431267487,0.649673448,0.115784606
0,0.250599388,0.0140560722,0.00434278532
0,0.0392607305,0.035722211,0.158928498
0,0.0443989411,0.16193223,0.0489706216
0,0.153247642,0.471085471,0.0335995309
0,0.0232619599,0.00367964163,0.00478639318
0,0.104364546,0.0145926114,0.00364571809
0,0.080808729,0.00430072412,0.0466847984
0,0.279060084,0.596187407,0.256246778
1,0.0125060576,0.945762062,0.99973208
0,0.441242535,0.0187465455,0.158739776
0,0.00410021906,0.0174063858,0.00160671882
0,0.0901213125,0.00378463851,0.235761317
0,0.0351252515,0.0033191684,0.00257441626
0,0.0137249281,0.00921346342,0.0020549007
0,0.251157748,0.0084556891,0.0220715453
0,0.00407460247,0.0557541997,0.0111728266
0,0.0938662854,0.00490846898,0.149702404
0,0.132602747,0.037914968,0.0104476303
1,0.496171533,0.15561017,0.585873134
1,0.159924947,0.728539974,0.322906444
1,0.134497529,0.266752157,0.261059655
0,0.0572506247,0.00786661314,0.0159161082
1,0.289518152,0.0526639656,0.0172833171
0,0.0709570301,0.0026515429,0.029139003
0,0.0692453284,0.0344462929,0.000844136659
0,0.306392856,0.03780463,0.00210365695
0,0.0882087994,0.0241961327,0.00316379208
0,0.116731352,0.0315026702,0.0068931032
0,0.111092167,0.00129375469,0.000924730103
0,0.282253281,0.207287672,0.00137644611
0,0.659323704,0.0422269244,0.0191953422
0,0.0253463195,0.0695504474,0.0618717043
0,0.0305974539,0.00725204074,0.335958938
0,0.00584480314,0.00458003343,0.705451587
0,0.103099601,0.000621818414,0.0494401326
0,0.0195965503,0.174161675,3.14652851e-05
0,0.0467316942,0.00642888363,0.0958340769
0,0.0828489339,0.342427748,0.00163156289
0,0.197283597,0.0641234854,0.0135613547
0,0.0436090075,0.0234889198,0.000622519618
0,0.081951591,0.0121397114,0.00137222512
0,0.0066563688,0.430773083,0.00274119555
0,0.0305551384,0.0209810507,0.000238756632
0,0.0458963487,0.00899525006,0.00593219496
0,0.223951381,0.00377104811,0.361569257
0,0.258940566,0.0205289156,0.0142474999
0,0.0218001431,0.0175708945,0.000238826627
0,0.0188500352,0.012156368,0.00698507195
0,0.387354348,0.0566192191,0.217519416
1,0.878582683,0.777553919,0.816778107
0,0.237684138,0.112340225,0.0755414342
0,0.143810272,0.00112979152,0.0135519266
0,0.0661313834,0.00244323839,0.0423209843
0,0.220285779,0.00857645163,0.0435116416
0,0.155832813,0.0219236233,0.00725988013
0,0.0727492468,0.357621372,3.95335442e-06
0,0.0184217308,0.00767680549,0.00460699737
0,0.00209482656,0.0960246718,0.277271079
0,0.107372715,0.0290719364,2.806051e-06
0,0.0269022708,0.00303162233,0.0373565418
0,0.460494938,0.000561220866,0.000640720067
0,0.202208469,0.0363553416,0.00405796975
0,0.302411761,0.0213237679,0.000901684219
0,0.206295445,0.00502331142,0.00190899378
0,0.458188312,0.083656698,0.00733432621
0,0.0366398672,0.362838677,0.201397924
0,0.040858108,0.318176283,0.877766057
0,0.065533001,0.765491826,0.000281791501
0,0.0523226934,0.00293351834,8.07900272e-05
0,0.20832032,0.0432512862,0.0290145398
0,0.023663013,0.0233031761,0.00391394836
0,0.274159471,0.0141355198,0.0265450981
0,0.0696765761,0.517603579,0.0328645911
0,0.0426141586,0.0332412486,0.00609757136
0,0.0615126698,0.233776248,0.608602398
0,0.00292964609,0.226997173,0.0012820589
0,0.146177036,0.0778354148,0.0228994078
0,0.210387175,0.0177084542,0.000166570784
0,0.102525772,0.19774312,0.00740435651
0,0.272877195,0.266660194,0.000645799153
0,0.0922116665,0.0939706267,0.0388148584
0,0.0471920378,0.017367935,0.0474172543
0,0.0112937973,0.00510679171,0.00328364846
0,0.0273543326,0.0352494471,0.000167286254
0,0.0111634691,0.0759180056,0.00679220195
0,0.323583713,0.0225229725,0.0119378728
0,0.0895019189,0.00323416443,0.152484958
0,0.0233444744,0.0113280941,0.000393788173
0,0.042315634,0.00119036445,0.00599802666
0,0.299969516,0.292996307,0.0135933935
0,0.0673767791,0.0041103787,0.0162204725
0,0.0207796367,0.0100300759,0.00818022415
0,0.113717864,0.00355108302,0.03688208
0,0.0606396095,0.0289187984,0.00154893772
0,0.228016817,0.0463649868,0.000249860362
0,0.0104372727,0.516984421,0.00118765974
0,0.0939589249,0.0107456079,0.00173502253
0,0.106677001,0.00802410647,0.0239079487
0,0.0487916853,0.0129403816,0.170068028
0,0.0213691714,0.535645373,0.0110609363
0,0.0268109096,0.0113713943,0.570212962
0,0.0539221451,0.00892414108,0.000588106815
0,0.196558324,0.0626125915,0.000623333662
0,0.0800226301,0.61170952,0.00142721213
1,0.063591121,0.923587415,0.999275533
0,0.0260278686,0.00746189426,0.0405811656
0,0.0357106237,0.190186666,0.0048130935
0,0.184407157,0.28115048,0.00206549207
0,0.01794193,0.149523295,0.0124005307
0,0.0267623994,0.749399157,0.0696456494
0,0.0729956819,0.00496198128,0.0178890966
1,0.753185062,0.915762167,0.133659307
0,0.423369643,6.87452e-05,0.095197921
0,0.101144093,0.0270665107,0.0033396218
0,0.170479659,0.00603873395,0.00066270664
0,0.275743785,0.16712675,0.0630467594
0,0.0706099165,0.0565760769,0.0339123929
0,0.49853947,0.109520832,0.0296245911
0,0.0374945417,0.00692403147,0.00045365852
0,0.0716695999,0.281836094,0.0718552375
0,0.0194871392,0.153253212,0.00689858968
0,0.0799446139,0.000620124907,0.00124495436
0,0.0900074699,0.0380090955,0.0297485825
0,0.0166891376,0.0854718054,0.258308459
0,0.261802876,0.00268388221,0.011041798
0,0.0384871109,0.00454746323,0.0143813647
0,0.00611951403,0.00505634237,0.0137971537
0,0.0866753134,0.00173134797,0.00846379619
0,0.140099254,0.105374005,0.000126528033
0,0.0297609372,0.0321426031,0.103724237
0,0.174511146,0.0157131,0.0317401121
0,0.0378551192,0.00330976387,0.108657672
1,0.509075949,0.771542432,0.984137767
0,0.00237199681,0.00837879277,0.294220142
1,0.1692856,0.743020008,0.62921123
0,0.0337591286,0.0228991018,0.372115518
0,0.0853030519,0.420723577,0.0360646723
0,0.125918142,0.0888416645,0.000450197009
1,0.0871348759,0.383669849,0.715176155
0,0.237399884,0.0128708086,0.0206484963
0,0.361089014,0.628836291,0.084670293
0,0.00227301505,0.0581609057,0.00531811466
0,0.337431983,0.0978658039,0.0652882334
0,0.0915622646,0.580609803,0.0048456508
1,0.16934435,0.800705056,0.998095434
0,0.0132744173,0.197347761,0.000108008939
0,0.00462686627,0.0273003982,0.0151285861
1,0.293103545,0.434784561,0.34566627
0,0.0424927774,0.0115206528,0.120815975
0,0.264830574,0.0441101348,0.00361165471
1,0.470859386,0.267563108,0.178827287
0,0.195894223,0.0266543595,0.000623905424
0,0.211529112,0.054120141,0.0951846853
0,0.103455232,0.000543869671,0.000926300755
0,0.181609941,0.00475498617,0.184889149
0,0.125904282,0.0733665881,0.76550839
0,0.377246204,0.255003975,0.0284248279
0,0.0182134146,0.316131507,0.000157756499
0,0.0239289495,0.0473718699,0.00158076901
0,0.0562198013,0.0138413253,0.00542002615
0,0.149610159,0.0449989919,0.000174995176
0,0.06756834,0.0101599024,0.00211757457
1,0.545151742,0.457072543,0.589421004
0,0.101757823,0.00637613551,0.00012955334
0,0.26366734,0.00497023544,0.00607924149
0,0.198225135,0.000151923268,0.000164569181
0,0.448559505,0.0350323558,0.000450569407
0,0.00571947877,0.00991457896,0.00168868566
0,0.329865403,0.188663883,0.160011389
0,0.061894601,0.674094838,0.00130432965
0,0.0196460163,0.00654903901,0.000660576622
0,0.029515765,0.148239882,0.0205060751
0,0.217370464,0.020703641,0.294312935
1,0.0311157061,0.882040699,0.839566636
0,0.0299791306,0.00452671705,0.0062397461
0,0.0448407961,0.0849589854,0.0446388139
0,0.027231271,0.543131956,0.0113206294
0,0.00861638039,0.0606160142,0.00527186279
0,0.0104459924,0.493754464,0.000329505606
0,0.0408185757,0.0647715096,0.0562259694
0,0.00523505117,0.00675124808,0.00323195558
0,0.316059272,0.0632161757,0.390702323
0,0.121136042,0.0204916734,0.00848959512
0,0.596568994,0.000329323454,0.0308932111
0,0.0765513446,0.648312043,0.000668962765
0,0.455728161,0.0959175624,0.00567211121
0,0.0383067309,0.0447838167,0.0010367865
1,0.0400047526,0.914189738,0.824759595
0,0.0494050382,0.0469835539,0.0201582033
1,0.110701166,0.818860448,0.920975786
0,0.018360453,0.00741977496,0.000399851925
0,0.0945639997,0.69745609,0.00239408242
0,0.0462441419,0.00207938887,0.00891891071
0,0.0524048843,0.0677999858,0.00626487298
0,0.0302431667,0.0315434604,0.00589974612
0,0.17621674,0.0342497392,0.0697878726
0,0.0429497451,8.91550978e-05,0.000100050461
0,0.0871656354,0.0175207944,0.0498958065
0,0.0223762554,0.0263158802,0.000921035629
0,0.586005398,0.105437934,0.00482335664
0,0.368804444,0.00287626711,0.000443686662
0,0.048078706,0.0726085086,0.123843507
0,0.0107184276,0.136937711,0.0168604511
0,0.495236089,0.120820609,0.0284126063
0,0.00236304952,0.0622967897,0.000135610708
0,0.09158421,0.00844817715,0.242484877
0,0.0761465038,0.00524899806,0.052498586
0,0.00916304567,0.000207654195,0.0720797609
0,0.597873305,0.153245687,0.0145630331
0,0.0402066251,0.0133187436,0.0971276399
0,0.00982384509,0.0588352927,0.00263645745
0,0.82660347,0.0703029431,0.0592613531
0,0.0336336832,0.00814367543,0.000202559909
0,0.0823472292,0.00158206907,0.0358969383
0,0.0035970436,0.0230353039,0.653386341
0,0.0523124289,0.290537833,0.0152904833
0,0.125719192,0.0842911781,0.298641867
0,0.195261778,0.010469812,0.0192826942
0,0.328343642,0.0132416685,0.0130704724
1,0.0552180226,0.679389912,0.8325945
1,0.212869351,0.311565186,0.0262229745
1,0.155566766,0.829016251,0.33344804
0,0.269950258,0.253766647,0.00123091952
0,0.215295688,0.422489767,3.1841556e-05
0,0.0727622651,0.000452184364,0.0364584797
0,0.468662641,0.0471486579,0.0046305526
1,0.350515922,0.581348676,0.967774449
0,0.31956597,0.00182778871,0.000284884134
0,0.0678533996,0.00544842474,0.000815717201
0,0.351051929,0.0231788379,0.00291628604
0,0.644265827,0.144029906,0.0258440494
0,0.0486266236,0.174051462,0.0057814692
1,0.769517194,0.197111027,0.11885384
0,0.0967767883,0.00746966127,0.0148711957
0,0.0202636386,0.118280575,0.00813043882
0,0.342688732,0.00415170931,0.414692072
0,0.0378440227,0.0315333567,0.000515431797
0,0.0229621199,0.0183675139,0.0133147484
0,0.0345210462,0.16805181,0.000996682975
0,0.03360411,0.018382717,0.000200549735
0,0.0833664051,0.00774531728,0.287133142
0,0.172530214,0.0503603165,0.00517860696
0,0.0251290803,0.00648772007,0.00783805605
0,0.101871917,0.0832858706,0.000631526193
0,0.100698857,0.305903908,0.000148077984
0,0.114649058,0.00106711457,0.00339633422
0,0.0672937752,0.0112329151,0.0194557134
0,0.197106134,0.00267270183,0.00197630828
0,0.674268513,0.00742044094,0.00169436699
0,0.00681462064,0.00396394912,0.000819775833
0,0.0562959728,0.408008805,0.00107799369
0,0.165974736,0.229932767,0.00630732319
0,0.591579476,0.0275457827,0.0236061835
0,0.038837821,0.00246401135,3.20416109e-05
0,0.154084692,0.00285302199,0.00665532405
0,0.175861517,0.0344630206,0.146756036
0,0.04889219,0.000858304862,0.0161328545
1,0.0452640112,0.0577156572,0.837578946
0,0.161900523,0.00138815417,0.0380114289
0,0.0301068264,0.00250372266,0.000617277686
0,0.0418847245,0.426875437,0.0692224195
0,0.387994697,0.0207256954,0.000416194687
0,0.270490639,0.0215939943,0.0022799064
0,0.215539115,0.0446535,0.0130056518
0,0.0657851688,0.777651685,0.11637316
0,0.542683739,0.00210796573,0.0264485517
0,0.0386143908,0.108973671,0.318100468
0,0.144895187,0.0186935201,0.024319464
0,0.161703667,0.192121483,0.0764982017
0,0.100455675,0.0573989511,0.0253083709
1,0.564505152,0.0168991829,0.842136006
0,0.100628174,0.360639545,0.000424074309
1,0.281650508,0.640113814,0.974495707
0,0.0176534298,0.00257284947,0.0176395354
0,0.0156504799,0.00270407433,3.89192762e-05
0,0.0729620864,0.00770993012,0.00368754181
0,0.0477006399,0.0808113354,0.000249337125
0,0.0805498325,0.147528544,0.0034631651
0,0.0320286091,0.0272488682,0.000683164389
0,0.0740212409,0.287957007,0.0303898595
0,0.18602306,0.0173492938,0.104552138
0,0.117532656,0.0276607381,0.161159131
0,0.0441799385,0.0672557245,0.00600654015
0,0.111079292,0.0123571805,0.00702465782
0,0.0554665285,0.0791445202,0.00255628881
0,0.0703821684,0.168868957,0.506170281
0,0.00284283819,0.00875942354,0.00641505213
0,0.264123071,0.00481634458,0.00123984953
0,0.0691061563,0.183426432,0.0029073405
0,0.00822693341,0.0195443498,0.00293427521
1,0.279685495,0.500005866,0.850345222
0,0.14710151,0.0111221116,0.00847185995
0,0.55107514,0.162723809,0.0269064766
0,0.0121671282,0.0169506917,0.0075760348
0,0.248947034,0.0012635594,0.00220880297
0,0.0193393109,0.000146139002,0.340785628
0,0.225858777,0.62218876,0.000896452246
0,0.0634789578,0.0404965038,0.019494954
0,0.00308964938,0.32717008,0.000833476239
0,0.519375401,0.0101734233,0.46916334
0,0.0393385529,0.0207818415,0.00235030011
0,0.0785882568,0.0658967836,0.0427376876
0,0.0122992511,0.113649195,0.562718167
0,0.00125213232,0.129607649,0.119953848
1,0.210725066,0.301773527,0.294096069
0,0.159025515,0.000235038011,0.0216079559
0,0.0760862213,0.0345807225,0.000331108436
1,0.282212969,0.952308275,0.0237677076
0,0.814749339,0.00421140279,0.0187992995
0,0.125712441,0.000510000811,0.000284472884
0,0.021841233,0.00019118486,0.0150781817
0,0.068461272,0.00837896798,0.0942332574
0,0.0485613642,0.588118358,0.0232755316
0,0.179769961,0.0544800116,0.0276546147
0,0.0311500207,5.89439724e-05,0.34485978
0,0.0409046091,0.0179724052,0.633846765
0,0.0773430279,0.0280087494,4.60880276e-06
0,0.267144151,0.0490741125,0.063244745
0,0.0811960258,0.0270945952,0.00590026316
0,0.0343321971,0.00132274194,0.006165451
0,0.0312415662,0.158884806,0.117678774
0,0.0725380132,0.604131893,0.132310614
1,0.840969256,0.967094064,0.964595368
0,0.22337244,0.00859145251,0.0203036493
0,0.437846766,0.159336571,0.00495669147
0,0.0967389126,0.00832627895,0.00418216429
0,0.0027746374,0.947909671,0.46179676
0,0.148531111,0.00132276803,0.0811080024
0,0.0203940245,0.0667106967,0.0208491914
0,0.357118889,0.200780495,0.00179457518
1,0.249316591,0.0951813236,0.507002097
0,0.3831722,0.0078591079,0.000422226725
0,0.015644799,0.00393104307,0.0105758067
0,0.0547755978,0.00640943515,0.000337761871
0,0.129214638,0.693802547,0.00789402384
0,0.119239582,0.0112494051,0.291737664
0,0.0882324705,0.00297865438,0.047202092
0,0.194133331,0.0273773789,0.0323820808
1,0.699412,0.0419486683,0.899767512
0,0.00948724576,0.361555809,0.0393809413
0,0.0512899494,0.0230138405,0.0253213591
0,0.0386294083,0.00780319853,0.000907366805
0,0.0564669344,0.0262910594,0.63407843
0,0.214589143,0.11518109,0.000224245673
0,0.00838327313,0.00532576456,0.43481525
0,0.182091381,0.000283047257,0.000670781473
0,0.0210600843,0.00466879198,0.0059545469
0,0.162443133,0.0155088288,0.000171501521
0,0.0941407497,0.00185132339,0.00258312428
0,0.0126941573,0.106263204,0.00102403283
0,0.0367232492,0.0198599351,0.00111584146
0,0.16828107,0.064130494,0.0398626037
0,0.0805941627,0.0155423936,0.00119581676
0,0.20843693,0.117185158,0.000124780469
0,0.382148541,0.077558631,6.56631537e-05
1,0.601109164,0.979679793,0.946843804
0,0.554458463,0.0400963154,0.00601416612
0,0.0384770763,0.00392385615,0.427518835
0,0.108521206,0.0165214141,0.00360351422
0,0.10119572,0.000149803819,0.0193241267
1,0.00676260539,0.0680671953,0.98722583
0,0.470283158,0.270473941,0.0419577625
0,0.0368676483,0.00527066542,0.00689608019
0,0.00584755097,0.0593454954,0.000634596741
0,0.171157241,0.116070871,0.17579988
0,0.147422679,0.180456705,0.0965657248
0,0.00926022117,0.242738689,0.0035244373
0,0.170019988,0.0883836563,0.00165924485
0,0.00336455481,0.709857448,0.0397111385
0,0.164219043,0.0371711327,0.0112292226
0,0.13278143,0.00508654639,0.0242311963
0,0.0195718824,0.154869567,0.0225657578
0,0.103066346,0.0106913315,0.00115253946
0,0.0286434206,0.0323687519,0.00673593471
0,0.131351815,0.888540331,0.0438012855
0,0.0257994111,0.0255233116,0.0473797565
0,0.357832955,0.199332658,0.00957761296
0,0.591997052,0.0130428931,0.0804424301
0,0.303818981,0.0258545344,0.00109652752
0,0.0992324185,0.00117413539,0.247376475
1,0.267619584,0.435252398,0.978697435
0,0.0226990787,0.00443824874,0.00623683536
1,0.175288873,0.000680020743,0.994758082
0,0.0544128045,0.0244167897,0.0064852303
0,0.0506299117,0.0080784652,0.00157067852
0,0.0419534993,0.0499875176,9.41318339e-05
0,0.0353892601,0.0157244127,0.063145512
0,0.105318468,0.142649798,0.00195374179
0,0.0151843832,0.132235385,0.0205438899
0,0.0542217379,0.00369461339,0.0137195606
1,0.638573471,0.335670997,0.178035244
0,0.126329551,0.0123687192,0.000838845679
0,0.00672152773,0.0500349614,0.269754091
0,0.125697373,0.0112392544,0.0123091098
0,0.021046708,0.626702733,0.0363208428
0,0.00724834377,0.135994052,0.00052957446
0,0.11976201,0.0068426614,0.000306823306
0,0.188283454,0.00122713755,0.0499368337
0,0.0199846518,0.232668948,0.0644588808
0,0.082485353,0.000556677157,0.472586302
0,0.263162929,0.00445021785,0.000372850815
0,0.250405441,0.609518433,0.0573112072
0,0.202574241,0.743149515,0.000359031698
0,0.0984566821,0.0609005226,0.0236180149
0,0.0666802808,0.0277462029,0.00507301657
0,0.0658512489,0.093073042,0.179580365
1,0.033423339,0.875495233,0.905379299
0,0.00637050294,0.00414683219,0.00160010072
0,0.0144947905,0.29131367,0.101113868
0,0.0475509291,0.00294048435,0.00416629539
0,0.102925555,0.00301172055,0.0343058654
1,0.106333812,0.233222783,0.966573859
0,0.00594888501,0.248568981,0.114619221
0,0.040257041,0.0843139335,0.162009046
0,0.0210560693,0.0560455875,0.67644732
0,0.041439136,0.0204280894,0.601175537
0,0.0104913899,0.0342194371,0.0299371659
0,0.03188485,0.0362875202,0.00690950303
0,0.0173508999,0.0275076288,0.100145552
0,0.148079722,0.012216522,0.0247952198
0,0.228308821,0.0264801616,7.1204527e-05
0,0.00726883807,0.0645165744,0.0357463172
0,0.321862445,0.0152597819,0.000450674972
0,0.0607477967,0.0782418349,0.000839253771
1,0.002122535,0.267818541,0.897194938
0,0.65362053,0.00635464901,0.00831871304
0,0.00696368892,0.811622018,0.000965404284
0,0.822967542,0.00574099475,0.0891766234
0,0.0711752123,0.0106983824,0.0265417787
0,0.0947988442,0.000168725383,0.00921776033
0,0.0437400223,0.00399915672,0.0394332622
1,0.771191945,0.962284849,0.128560349
0,0.0407817596,0.0338965126,0.102320108
0,0.115007928,0.0184785632,8.89934315e-05
0,0.0664108214,0.0556522083,0.00811883042
0,0.525096767,0.000122450493,0.000160409535
0,0.018354268,0.00282548854,0.0316607835
0,0.0328800076,0.141857279,0.185313133
0,0.317528253,0.124228685,0.0512086285
0,0.0846188622,0.233892398,0.00257605522
0,0.127449418,0.0089800495,0.00014575332
0,0.00412044591,0.697730195,0.532576365
0,0.00140276798,0.00211822626,0.00750682967
0,0.0181681809,0.00139262615,0.0156045932
0,0.0146054489,0.00659798191,0.000246012492
0,0.0599310464,0.0826403302,0.3881417
0,0.00371598537,0.178417362,0.0031357594
0,0.0494902981,0.0570462319,0.0294776251
0,0.357135358,0.0533170234,0.0467592387
1,0.125244173,0.835723852,0.676857515
0,0.210480186,0.0586879288,0.00174230358
0,0.121202887,0.0377786023,0.218137378
0,0.106367195,0.0106020139,0.000840616322
0,0.0435493547,0.0127696835,0.0268454005
0,0.181698668,0.129638387,0.000282104009
0,0.129945781,0.000559311656,0.00126996342
0,0.068587793,0.026163166,0.103682394
0,0.793649366,0.473098449,0.00520013004
0,0.0535181302,0.00272133776,0.113794609
1,0.220819456,0.570815939,0.93881489
0,0.118453011,0.812229391,0.0016858304
0,0.0546746717,0.000490819038,0.00394636988
0,0.00896692373,0.0116335273,3.18126469e-05
0,0.0856229905,0.134147972,0.00108298239
0,0.0127183747,0.816630682,0.00173109997
0,0.0195106729,0.00456519067,0.000355267604
0,0.0908545439,0.454286464,0.00243964583
0,0.180358941,0.0648711155,0.00452796486
0,0.23504183,0.0656651508,0.0159022701
0,0.874419933,0.124355572,0.0885215147
0,0.334741085,0.00199339928,0.670394969
0,0.042813296,0.0509707684,0.00769560618
0,0.195388921,0.000367459977,0.0937028827
0,0.0335168611,0.0300294659,0.0659677503
0,0.280839733,0.000884980124,0.00620156659
0,0.0598369353,0.717369722,0.0160151679
0,0.393484802,0.00493175019,0.00384914221
0,0.0611866304,0.0329108242,0.0169962657
0,0.1082435,0.0125777897,0.000123392514
0,0.0960396958,0.0316513728,0.781049067
0,0.106280107,0.0104159912,0.421901474
0,0.0506367476,0.830845384,0.00538413396
0,0.0602740407,0.0579528426,0.000131611137
0,0.804841529,0.0152559231,0.00307455758
0,0.0149532807,0.610532979,0.545734065
0,0.292110311,0.0165991488,0.363240298
0,0.106335839,0.0159764659,0.00350358092
"""]
if __name__ == "__main__":
    main()
