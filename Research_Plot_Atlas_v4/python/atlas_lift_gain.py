"""提升与累计增益曲线  /  Lift and cumulative gain   ·   lift_gain
按预测分数排序，评估优先检查样本的收益
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_lift_gain.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   wash   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   balance   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   tide   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
参考入口  https://scikit-learn.org/stable/modules/model_evaluation.html  ·  https://scikit-learn.org/stable/auto_examples/index.html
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
        "palette": "wash",
        "rows": 620,
        "cols": 4,
        "seed": 252837069,
    },
    {
        "name": "正例约两成",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "balance",
        "rows": 900,
        "cols": 4,
        "seed": 370716023,
    },
    {
        "name": "稀有正例",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "tide",
        "rows": 1080,
        "cols": 4,
        "seed": 1629461985,
    },
]
KEY = "lift_gain"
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
    figsize=(7.35, 4.64),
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
        y = D[:, 0]
        scores = D[:, 1:]
        if KEY == "roc_zoom":
            # 使用独立放大窗，横坐标只显示低误报段。
            region = o["zoom"] if o["zoom"] is not None else [0, 0.12, 0.22, 1]
            a.set_position([0.099, 0.161, 0.474, 0.652])
            b = f.add_axes([0.69, 0.209, 0.273, 0.52])
            b.set(xlim=region[:2], ylim=region[2:])
            b.set_title("Low FPR")
            b.xaxis.set_major_locator(MaxNLocator(3))
            b.yaxis.tick_right()
            a.add_patch(
                Rectangle(
                    (region[0], region[2]),
                    region[1] - region[0],
                    region[3] - region[2],
                    edgecolor=P[0],
                    fc=(*P[0], 0.055),
                    ls="--",
                    lw=1.25,
                )
            )
            for j, v in enumerate(region[2:]):
                f.add_artist(
                    ConnectionPatch(
                        (region[1], v),
                        (0, j),
                        "data",
                        "axes fraction",
                        axesA=a,
                        axesB=b,
                        color=grey,
                        lw=0.75,
                        ls="--",
                        alpha=0.68,
                    )
                )
            for sp in b.spines.values():
                sp.set_visible(True)
        if KEY == "lift_gain":
            a, b = panel(f, 1, 2)
            f.subplots_adjust(left=0.087, top=0.8, wspace=0.35, right=0.971)
            a.plot([0, 1], [0, 1], ls="--", color=grey, lw=1.1)
            b.axhline(1, lw=1.1, c=grey, ls="--")
            axes_label(a, "Fraction reviewed", "Fraction captured", "a)  Cumulative gain")
            axes_label(b, "Fraction reviewed", "Lift", "b)  Lift")
        if KEY == "threshold_sweep":
            q = np.linspace(0.01, 0.99, 121)
            pred = scores[:, [-1]] >= q
            tp = (pred * y[:, None]).sum(0)
            precision = tp / np.maximum(pred.sum(0), 1)
            recall = tp / y.sum()
            F = 2 * tp / (pred.sum(0) + y.sum())
            for i, (z, lab) in enumerate(
                zip([precision, recall, F], ["Precision", "Recall", "F1"])
            ):
                trace(a, q, z, i, lab, False)
            j = F.argmax()
            a.scatter(q[j], F[j], s=52, c=[P[2]], ec="white", zorder=4)
            a.axvline(q[j], ls=":", c=grey, lw=1.3, label=f"Best at {q[j]:.2f}")
            axes_label(a, "Threshold", "Score")
        elif KEY in ("calibration", "reliability_hist"):
            if KEY == "reliability_hist":
                a, b = panel(f, 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
                f.subplots_adjust(hspace=0.18, top=0.855, bottom=0.165)
            a.plot([0, 1], [0, 1], c=grey, lw=1.2, ls="--")
            for i, sc in enumerate(scores.T):
                u, v, cnt = reliability(y, sc)
                trace(a, u, v, i, h[i + 1], True, markevery=1)
                if KEY == "reliability_hist":
                    b.bar(np.arange(0.05, 1, 0.1) + (i - 1) * 0.027, cnt, width=0.026, color=P[i])
            if KEY == "reliability_hist":
                axes_label(b, xl, "Count")
                axes_label(a, None, yl)
            else:
                axes_label(a, xl, yl)
        else:
            if KEY in ("roc", "roc_zoom"):
                a.plot([0, 1], [0, 1], c=grey, ls=":", lw=1.13)
            if KEY in ("pr", "pr_iso"):
                a.axhline(np.mean(y), c=grey, ls=":", lw=1.13)
            if KEY == "pr_iso":
                for level in [0.25, 0.50, 0.75]:
                    u = np.linspace(level / (2 - level), 1, 150)
                    v = level * u / (2 * u - level)
                    a.plot(u, v, c=tint(grey, 0.38), lw=1, ls="--")
                    a.text(
                        0.985,
                        v[-1] + 0.014,
                        f"F1 {level:.2f}",
                        color=grey,
                        ha="right",
                        fontsize=8.6,
                    )
            for i, sc in enumerate(scores.T):
                fp, tp, pr, auc, ap = rates(y, sc)
                label = h[i + 1]
                if KEY in ("roc", "roc_zoom"):
                    trace(a, fp, tp, i, f"{label}  {auc:.3f}", False)
                    if KEY == "roc_zoom":
                        trace(b, fp, tp, i, None, False, lw=1.25)
                    axes_label(a, "False positive rate", "True positive rate")
                elif KEY in ("pr", "pr_iso"):
                    trace(a, tp, pr, i, f"{label}  {ap:.3f}", False, drawstyle="steps-pre")
                    if KEY == "pr_iso":
                        j = np.argmax(2 * tp * pr / np.maximum(tp + pr, 1e-9))
                        a.scatter(tp[j], pr[j], s=55, ec="white", fc=[P[i]], zorder=5)
                    axes_label(a, "Recall", "Precision")
                elif KEY == "det":
                    trace(a, fp, 1 - tp, i, label, False)
                    axes_label(a, "False positive rate", "False negative rate")
                elif KEY == "lift_gain":
                    frac = np.arange(1, len(sc) + 1) / len(sc)
                    gain = np.cumsum(y[np.argsort(-sc)]) / y.sum()
                    trace(a, frac, gain, i, label, False)
                    trace(b, frac, gain / frac, i, None, False)
        if KEY != "lift_gain":
            a.set(xlim=(-0.01, 1.01), ylim=(-0.015, 1.04))
        if KEY == "roc_zoom":
            legend(a, 3, loc="lower left", bbox_to_anchor=(-0.1, 1.05), title="Area under ROC")
        elif KEY in ("roc", "pr", "pr_iso"):
            legend(a, 3, title="AUC" if KEY == "roc" else "Average precision")
        elif KEY == "lift_gain":
            f.legend(
                *a.get_legend_handles_labels(),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.986),
                ncol=3,
            )
        else:
            legend(a)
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
1,0.94373831,0.961003809,0.91456254
0,0.773691988,0.134742794,0.00556096658
1,0.529505253,0.784203751,0.989397968
1,0.409752601,0.943839754,0.867303037
0,0.0864294527,0.67755888,0.00271387091
0,0.190928177,0.475958506,0.0345996842
1,0.838382246,0.818182257,0.998034959
1,0.478199825,0.51021141,0.998614005
1,0.317758331,0.863994221,0.999545153
1,0.441155575,0.980838367,0.844574308
0,0.544535078,0.164029878,0.00997191472
1,0.707752271,0.796053916,0.997192096
0,0.95194707,0.807632168,0.00344898571
0,0.17044985,0.104556828,0.00162318447
0,0.767041132,0.324959444,0.476852007
1,0.117132627,0.961227066,0.227094177
1,0.910081171,0.30079051,0.587402412
1,0.684995538,0.501998481,0.911688515
1,0.688052017,0.74140609,0.991797216
1,0.88035486,0.56618849,0.986658802
0,0.299357509,0.132411781,0.317298969
1,0.887015503,0.382077205,0.994525024
0,0.1008098,0.156379715,0.0064052684
0,0.696687367,0.113235978,0.00431234465
0,0.0665970228,0.00282369402,0.000323751119
0,0.502347671,0.157578796,0.286004173
1,0.441069441,0.970039955,0.953929151
0,0.109403391,0.043498222,0.0513345918
0,0.419488191,0.102985573,0.00561788831
0,0.0470452045,0.0398322374,0.00465588965
0,0.384428033,0.285843297,0.0036314086
1,0.365657047,0.739840847,0.945065919
0,0.557772793,0.603051994,0.00742236121
0,0.665207438,0.1466842,0.190336136
0,0.698460067,0.0134025091,0.718077736
0,0.188020114,0.162069268,0.0447886092
0,0.487250627,0.466411617,0.0512546299
0,0.385029709,0.351316258,0.0238489
1,0.28981446,0.957987513,0.808404952
1,0.922262579,0.407732861,0.888231658
1,0.68055454,0.554867716,0.752482597
0,0.482874112,0.412547954,0.556735865
0,0.211650555,0.0636490998,0.0300287498
1,0.776221485,0.658989845,0.124172263
0,0.229965303,0.36972835,0.00679114501
1,0.350244214,0.967895266,0.941712056
0,0.480468365,0.193433631,0.0013688786
0,0.593316476,0.354640053,0.000683260035
1,0.563828235,0.415585886,0.999968999
0,0.118980021,0.046067118,0.00031991183
1,0.0902480695,0.45237436,0.929102007
1,0.796938924,0.930397033,0.999598818
0,0.501240283,0.224818438,0.358763
1,0.404755327,0.891942397,0.958776728
1,0.647050506,0.953065882,0.976043904
1,0.569279292,0.92227304,0.384333807
0,0.0672802392,0.0739220794,0.0292135652
1,0.701960232,0.984213875,0.979970866
0,0.49828679,0.333292009,0.140227358
0,0.0391562308,0.0310098968,0.0584276923
0,0.485745267,0.823145556,0.064082145
0,0.139315369,0.111649919,0.0541235425
0,0.45736857,0.683319397,0.00530651588
1,0.417372314,0.971692749,0.481994282
0,0.834321609,0.0673535969,0.0127167111
0,0.0769636781,0.643530068,0.0103974751
0,0.723723425,0.573753324,0.0041490686
1,0.728652497,0.90419586,0.979619623
0,0.399585708,0.381923977,0.454852189
1,0.1515157,0.899411317,0.929630472
0,0.39915436,0.388639596,0.0233855328
0,0.342437908,0.337715353,0.0525730792
0,0.461282484,0.101677725,0.000753707412
0,0.121100603,0.16007444,0.0967282606
1,0.346406566,0.755519782,0.932729566
1,0.825098666,0.949266586,0.983174272
0,0.781129286,0.553765754,0.0719067463
1,0.192733667,0.861789058,0.604201823
0,0.85837735,0.281782466,0.00321766045
0,0.742562138,0.151228718,0.0781924543
0,0.572057989,0.813632693,0.0459254385
1,0.170261047,0.275895247,0.528266612
1,0.915840992,0.965637938,0.995772385
1,0.50783933,0.946740444,0.998201905
0,0.453867401,0.0397885394,0.00716667338
1,0.342467345,0.981077165,0.440635481
1,0.791852824,0.892142718,0.582815582
0,0.690510019,0.222404555,0.276806522
0,0.75106036,0.0888058542,0.0394995506
0,0.279838115,0.102381704,0.0244611761
1,0.882702256,0.63514787,0.978629465
1,0.685689409,0.964446512,0.999108594
1,0.867259821,0.905721077,0.998394871
1,0.562787158,0.85710211,0.670772154
0,0.380189886,0.837987382,0.081570088
1,0.429039799,0.753665534,0.743809545
1,0.658569932,0.969538252,0.968828095
1,0.897609738,0.924817008,0.795552599
1,0.63695243,0.911846443,0.953763029
1,0.488630093,0.82276161,0.935493763
0,0.219725419,0.407625114,0.0976980299
0,0.59340225,0.0833375609,0.549530517
1,0.425026934,0.766763091,0.930387858
1,0.746490647,0.857513395,0.98217838
1,0.772034707,0.791981955,0.830940215
1,0.247379613,0.438308344,0.850565535
0,0.266283397,0.0453913535,0.54156291
0,0.504690218,0.0760601166,0.00264984813
1,0.744638646,0.809448824,0.518629636
1,0.975534006,0.571429058,0.984336589
0,0.425673632,0.14202097,0.0487621869
0,0.109459822,0.110563005,0.075513437
0,0.193066726,0.132368012,0.000238929711
0,0.712670002,0.00802534247,0.130944073
1,0.412152314,0.812534177,0.997482936
0,0.441229525,0.0682598163,0.0368692063
0,0.0360763379,0.0363791541,0.0199146733
1,0.971814727,0.559466029,0.913797656
0,0.410920879,0.335641492,0.00270102078
1,0.621305391,0.631956654,0.951771054
0,0.258188986,0.0256553874,0.243812219
1,0.680812629,0.932596674,0.99869477
1,0.952618172,0.620911053,0.763791867
0,0.421794731,0.0151508571,0.00124563318
1,0.684957481,0.557092939,0.983853156
1,0.398615492,0.827843346,0.994461691
1,0.666934052,0.623336985,0.461973457
0,0.124913734,0.42900384,0.0926138112
0,0.466244243,0.0363973256,0.51199006
0,0.0503513041,0.17435616,0.0111702113
1,0.382008012,0.926243675,0.998468922
0,0.12813094,0.0191745714,0.0615558927
0,0.11991018,0.603795908,0.00207376215
0,0.68413422,0.200966654,0.00766131324
1,0.758667472,0.783758315,0.963288453
1,0.838636734,0.87269476,0.891926796
0,0.191763863,0.211099149,0.0620116635
0,0.0782934508,0.328300915,0.00227719184
1,0.838853994,0.835112759,0.997966176
0,0.438916483,0.0275813697,0.409927426
0,0.630456037,0.231736316,0.190175321
0,0.821299041,0.0636979628,0.0561843846
1,0.395434525,0.990569032,0.899086127
0,0.11638312,0.130853444,0.110360418
0,0.530424555,0.0535031757,0.0292357586
0,0.493101367,0.394410604,0.171379162
0,0.283015982,0.0322141425,0.215174599
0,0.0610963891,0.0813247181,0.282560855
1,0.826296403,0.874832841,0.976543101
0,0.178651733,0.339612724,0.0895354496
0,0.628202022,0.0168804032,0.0901450505
0,0.0839437108,0.913359865,0.00151208896
0,0.345735811,0.855471855,0.041015773
1,0.905364562,0.785457279,0.954949126
1,0.508214802,0.794120931,0.998938538
0,0.41604456,0.122679807,0.100719691
1,0.339281192,0.730431911,0.832414853
0,0.146790295,0.0429807698,0.075409416
1,0.752726715,0.404340489,0.994980602
1,0.514775373,0.254218726,0.995827658
0,0.370804641,0.241050591,0.116557899
1,0.912257759,0.691723597,0.906392571
1,0.795352638,0.993649683,0.988426432
1,0.481607204,0.501313853,0.994295217
1,0.872961498,0.728651687,0.783232517
0,0.171230557,0.804646438,0.633603038
1,0.699400981,0.684251954,0.933803027
0,0.213272958,0.0885207511,0.0472215618
1,0.291211596,0.916582413,0.936795139
1,0.222883613,0.968053541,0.995324767
1,0.241275428,0.995910731,0.783569098
0,0.263758744,0.831214558,0.00333246165
1,0.605407004,0.1324407,0.998937364
1,0.821398461,0.916831417,0.990002163
1,0.863087837,0.988528769,0.931009173
1,0.614593758,0.716489377,0.0471945472
1,0.227108244,0.0975898502,0.593667253
1,0.786839789,0.895029286,0.826703156
1,0.788544128,0.570905682,0.994506127
1,0.984843418,0.95331593,0.848211039
1,0.301544275,0.555359761,0.758423531
0,0.638699994,0.105134709,0.678415255
0,0.43319801,0.0547719306,0.00155219662
1,0.97620141,0.782203877,0.684710455
1,0.344892367,0.898401662,0.960109304
1,0.667819874,0.115114264,0.975439006
1,0.865944096,0.527122474,0.749569824
1,0.201150617,0.316464321,0.995773711
1,0.546228916,0.921900604,0.90085638
1,0.691160025,0.525399861,0.944541122
1,0.171485647,0.659560562,0.762694719
0,0.246683114,0.333154281,0.0464317516
1,0.878322739,0.959721252,0.999649718
1,0.337465571,0.276168655,0.854138108
0,0.0634535545,0.735942453,0.0598145308
1,0.954385955,0.520988845,0.994971437
1,0.681820898,0.941386667,0.994668564
0,0.640955519,0.688526088,0.00277466856
1,0.156179487,0.874791529,0.958655565
0,0.370036863,0.4680663,0.146830936
1,0.116599465,0.714725595,0.994471345
0,0.134207156,0.0737001292,0.121727738
1,0.741471618,0.880839937,0.977412072
0,0.511116522,0.150085438,0.205756325
0,0.371836547,0.240741341,0.202349242
0,0.309376011,0.459643515,0.426278036
0,0.309882775,0.155695277,0.258155861
1,0.257344254,0.990917074,0.843024928
1,0.48352018,0.9319669,0.461574416
1,0.858710125,0.618498479,0.979787559
0,0.374593162,0.165250966,0.0145029489
1,0.92827458,0.955782118,0.88587558
0,0.719814815,0.0501601457,0.0300947891
0,0.110305716,0.0405785109,0.239244354
1,0.805704537,0.120252283,0.856562231
1,0.572276723,0.854126903,0.992165544
0,0.583203865,0.183299394,0.330076537
1,0.670368891,0.988610432,0.998384147
0,0.411118541,0.00564822389,0.0157268732
0,0.20416467,0.721027119,0.0678383269
0,0.294885784,0.132704791,0.660198777
1,0.923434471,0.885804748,0.586047515
0,0.27525209,0.102123471,0.0484804472
0,0.706289902,0.0564185967,0.025210142
0,0.728139692,0.579584503,0.78687489
1,0.954406606,0.884017115,0.959863765
1,0.336205045,0.925228808,0.939060069
1,0.164890427,0.430520858,0.996210104
0,0.0470372472,0.193702759,0.016096733
0,0.361604004,0.131531088,0.0441876625
1,0.367665078,0.93737414,0.971009811
0,0.387956709,0.0837732414,0.0102205824
1,0.423457777,0.249798603,0.998957298
0,0.365863266,0.566005692,0.0572606672
1,0.114094359,0.894762749,0.885973643
0,0.538121675,0.442181636,0.270587383
1,0.578734177,0.737345934,0.202908451
1,0.285139647,0.586399435,0.803863946
1,0.555175936,0.784265754,0.601453972
0,0.590877318,0.145298064,0.199470929
1,0.400909958,0.167525334,0.814541853
1,0.461377595,0.825816697,0.937298683
0,0.329183583,0.201698366,0.157633875
1,0.223144502,0.0782904206,0.999594601
1,0.768140708,0.992543308,0.619538481
0,0.878016867,0.19264621,0.00549534179
1,0.794549871,0.643587551,0.898743589
1,0.663441378,0.438658853,0.929743061
1,0.525963197,0.888703666,0.929600356
1,0.558485419,0.683042188,0.995614817
1,0.499542947,0.291404409,0.945359324
1,0.868149749,0.888538991,0.999589475
1,0.801583811,0.966686363,0.754567903
0,0.24350639,0.0307418022,0.0184132668
1,0.805800172,0.341738963,0.997013358
1,0.739376045,0.678437577,0.991494516
1,0.5765702,0.340888364,0.99890998
0,0.0376030787,0.0512054806,0.114202513
0,0.386692622,0.266572023,0.00428885917
1,0.740567951,0.678010887,0.87668175
0,0.78053895,0.106258127,0.150166227
0,0.446217591,0.646100838,0.301259692
0,0.244585005,0.263714994,0.941814229
1,0.445154184,0.761995777,0.996590691
0,0.571303088,0.149070633,0.0028651905
1,0.274597741,0.796162927,0.94901379
0,0.586180365,0.00891809009,0.02260054
0,0.379173289,0.129900294,0.0448555408
1,0.185437553,0.943221444,0.669345418
0,0.100596286,0.24371736,0.0169821532
1,0.488404769,0.992604479,0.98528411
1,0.520558882,0.649988337,0.796705471
1,0.637543634,0.423435244,0.942459262
1,0.858015948,0.797434716,0.710285172
1,0.480839187,0.971959196,0.953201967
1,0.314009905,0.606761459,0.998138485
0,0.675746826,0.316529602,0.116427245
1,0.917244594,0.988625624,0.999433418
0,0.298400427,0.799433033,0.0855449973
0,0.669697612,0.490604129,0.708497928
1,0.734549359,0.57015685,0.847845237
1,0.297464169,0.660272434,0.932138421
1,0.607404344,0.91553106,0.741103899
1,0.544537439,0.841035923,0.860051078
0,0.0959299247,0.123276827,0.0231863794
0,0.134423585,0.0401650899,0.0403380357
0,0.138668904,0.382987084,0.00398388844
0,0.729461605,0.0501627508,0.0196937695
1,0.962333582,0.925333064,0.596817398
0,0.0438967626,0.00477457815,0.264035248
1,0.748035703,0.790413078,0.852513344
0,0.0495029927,0.0691768212,0.00178231168
0,0.52876679,0.536891195,0.0158404864
1,0.566665816,0.855658948,0.928074276
0,0.448648595,0.104226577,0.00409826656
0,0.593147507,0.0177217257,0.24941079
1,0.181923508,0.947932185,0.997358175
1,0.630767978,0.903580677,0.751536124
0,0.45104943,0.870306437,0.0141031929
0,0.324411852,0.212215252,0.0289343306
0,0.300366406,0.0251252369,0.00113695002
0,0.07697406,0.655126365,0.566819656
0,0.729111798,0.574937018,0.0313493068
1,0.347757819,0.967566379,0.994823196
1,0.760523729,0.718476953,0.965937298
0,0.382217117,0.0298443405,0.0138833473
1,0.731738463,0.877642063,0.754396075
0,0.334212044,0.20868414,0.0197013712
1,0.216410065,0.952056061,0.963495375
1,0.528348994,0.911650243,0.904347003
0,0.370478203,0.434941504,0.843087006
1,0.680459543,0.701012829,0.648928021
0,0.326863282,0.0358771761,0.0223392797
1,0.719009198,0.874184951,0.973479733
1,0.894547329,0.351535381,0.99670682
0,0.349792829,0.34636362,0.108413996
1,0.870676587,0.565355588,0.991440466
0,0.351717853,0.469937397,0.00148460201
0,0.0559727837,0.0230741435,0.139747979
0,0.120433818,0.126284386,0.143883514
1,0.55604954,0.632605179,0.521883142
0,0.1739978,0.493548121,0.0243737045
0,0.327941431,0.00205123199,0.279420312
1,0.560747016,0.59539183,0.995924943
0,0.302719697,0.0295572595,0.638452826
0,0.188170028,0.509514431,0.0487117387
0,0.0226937241,0.802483211,0.0294760608
0,0.515868054,0.472966602,0.00424872979
1,0.0665584956,0.902453053,0.890350198
0,0.211925531,0.497415979,0.0773482557
1,0.391538264,0.880305378,0.962973024
0,0.472152209,0.376578046,0.214355899
1,0.645081887,0.938527261,0.995556019
0,0.458584247,0.358848138,0.000430359254
0,0.129070097,0.222316519,0.00143840688
0,0.670326114,0.12154127,0.0397006229
0,0.268075865,0.898159725,0.0125136746
0,0.277356184,0.148897574,0.761220987
0,0.389107614,0.0100236966,0.0130980796
1,0.351389532,0.965092657,0.95296767
1,0.550017578,0.724887585,0.74286354
0,0.466721248,0.00286801627,0.000199555153
0,0.744846364,0.0526186325,0.0242420039
1,0.404944492,0.927355064,0.979264865
0,0.0340591534,0.150176249,0.0149393636
1,0.242582627,0.895874097,0.790732066
1,0.266132853,0.93318598,0.96994392
0,0.150880828,0.250026009,0.00438674952
0,0.503270433,0.00748733463,0.0760297536
1,0.596677002,0.993236614,0.903922043
1,0.186088044,0.492153563,0.91418541
0,0.0651766218,0.0743781319,0.716026365
1,0.560831825,0.909404546,0.416677781
1,0.0886188593,0.928415773,0.97343585
0,0.697407786,0.799044196,0.696466402
0,0.125659953,0.472252906,0.00451334048
1,0.528351645,0.705829153,0.964870753
1,0.652225214,0.959953036,0.759730911
0,0.426408698,0.0361080219,0.00719895064
1,0.556192692,0.611347824,0.456621512
0,0.0725637802,0.0534873115,0.070657148
1,0.897954601,0.718167036,0.0796070897
0,0.256133158,0.0868661272,0.00528691286
1,0.817597316,0.867068522,0.252433983
0,0.466638547,0.242592008,0.437829359
0,0.0326298439,0.0929656605,0.0544354509
1,0.925315216,0.49385164,0.996354944
1,0.575575298,0.286219554,0.991603942
1,0.671619069,0.700938352,0.437106634
1,0.75371825,0.346205065,0.822644954
1,0.803871791,0.62541417,0.915913516
0,0.598793098,0.0492254462,0.680141584
0,0.511470479,0.317475508,0.348192286
1,0.832603898,0.426555807,0.969807552
1,0.765566298,0.624931162,0.84017102
0,0.0359292586,0.680071528,0.25902848
1,0.977301736,0.478435238,0.944501846
1,0.879120643,0.855178526,0.927168336
1,0.392952998,0.306624114,0.899815887
1,0.928075081,0.972247486,0.409132406
0,0.197516427,0.0917584697,0.0155145648
0,0.314140515,0.049817129,0.262553213
0,0.720159022,0.0620823861,0.00182826745
1,0.582925881,0.477455458,0.0956331363
1,0.296779628,0.973252164,0.927453067
0,0.124517403,0.152604918,0.0083839901
1,0.481608789,0.186324853,0.937088073
0,0.448385721,0.353161302,0.163046539
1,0.727917332,0.881065468,0.999688856
0,0.277021132,0.226430921,0.00873771194
1,0.649709318,0.579639823,0.991908325
0,0.0616853416,0.107313922,0.0108120357
0,0.668118923,0.0963301521,0.0827981884
0,0.279359261,0.0448786497,0.00257893088
1,0.507381672,0.630970779,0.973273628
0,0.0903511535,0.160487934,0.00642256536
0,0.0549294532,0.373029652,0.109371533
0,0.394440561,0.0521766633,0.000292427472
1,0.561905439,0.775444479,0.98861526
0,0.335167795,0.28719721,0.0230793831
0,0.0971088959,0.183311024,0.0395550365
0,0.208617002,0.31430206,0.0803438183
0,0.532464269,0.0980777867,0.00835885926
0,0.522857788,0.215341132,0.317803454
0,0.0355987162,0.51901274,0.0630915343
0,0.75896398,0.11011556,0.0268605756
1,0.243743876,0.981616723,0.994815125
0,0.511864788,0.532911614,0.045201924
0,0.31466555,0.0538166102,0.0033349812
0,0.198597959,0.169302727,0.0705911978
1,0.572265391,0.916198622,0.306733947
1,0.730422163,0.977757921,0.935458102
0,0.231205931,0.109364907,0.497087162
0,0.195720157,0.0917178343,0.0065595702
0,0.148302897,0.674136012,0.00634247004
1,0.853772385,0.768997096,0.420637777
1,0.737641651,0.984798544,0.985635182
1,0.691221409,0.915291832,0.994531917
1,0.737960252,0.636245459,0.987530669
0,0.0879419896,0.350193721,0.175204796
1,0.538687216,0.554461545,0.813131633
1,0.808448302,0.972225646,0.999196644
1,0.934643368,0.978303865,0.370763418
1,0.706210991,0.959839782,0.526237101
1,0.77546138,0.644917775,0.965693356
0,0.768466741,0.200746205,0.00220842706
0,0.809823509,0.563487882,0.40756248
1,0.435830357,0.428835444,0.821404792
0,0.773172194,0.0846997762,0.343516279
0,0.318524061,0.0145317639,0.40362865
0,0.120528014,0.00514532551,0.96891588
0,0.60696074,0.080474739,0.63339922
0,0.202102472,0.0246226706,0.528739175
1,0.186844106,0.97732794,0.998699786
0,0.223960274,0.0170237864,0.161440443
1,0.661361874,0.712329141,0.568239377
1,0.74294654,0.896704614,0.733713239
0,0.33490874,0.200045349,0.0430165667
0,0.309359626,0.00507207474,0.0995596552
1,0.878077207,0.659576831,0.587937376
0,0.585982681,0.539109279,0.0219652667
1,0.841062511,0.774544976,0.936315916
1,0.326291002,0.284734922,0.590432378
1,0.667901967,0.963906312,0.683034035
1,0.717873415,0.502771806,0.86894264
0,0.627435613,0.722514158,0.0296794576
1,0.403117109,0.80023759,0.908315054
1,0.530540058,0.719024206,0.998059084
0,0.586832754,0.00481934638,0.0273405918
1,0.586770172,0.892525333,0.367981244
0,0.746645751,0.0251230883,0.0971193079
1,0.801833548,0.0930051686,0.563460485
1,0.745102428,0.578180553,0.587161685
0,0.660938499,0.0700865975,0.588477381
1,0.763851955,0.31049662,0.515792251
1,0.594598699,0.549382133,0.0896881381
1,0.25951376,0.792519522,0.982026782
1,0.119090521,0.498691522,0.991840355
1,0.466875345,0.902100184,0.258595368
1,0.246790358,0.237811699,0.168559045
0,0.16289629,0.00939688535,0.0455460082
0,0.0831955113,0.102018033,0.524224584
1,0.791994949,0.887818639,0.976308721
0,0.442966315,0.370674364,0.0210489063
0,0.95886861,0.457178071,0.442358314
1,0.796001125,0.717773338,0.264344634
1,0.299745823,0.929889408,0.999190085
1,0.867676033,0.572306406,0.395602564
0,0.584182092,0.0426670153,0.110812861
1,0.39943484,0.222510154,0.896583554
1,0.398662273,0.830375786,0.960428297
0,0.453841712,0.859421443,0.000151575073
1,0.801424749,0.781786612,0.985003566
0,0.881061919,0.132504912,0.018014282
0,0.0479078264,0.0897620256,0.00775836215
0,0.177686541,0.250439557,0.232315962
1,0.909389579,0.976255336,0.629905774
0,0.351762155,0.0238573056,0.00117901032
0,0.164036819,0.0285543312,0.68743206
1,0.785993304,0.954581726,0.984451491
1,0.590222647,0.963160866,0.900841862
1,0.68763509,0.683018554,0.988010394
1,0.533475256,0.877604271,0.75392537
1,0.929519142,0.912968181,0.843884176
1,0.602418328,0.0986245837,0.993422964
1,0.834571437,0.983181892,0.916228977
1,0.84650892,0.951305389,0.949295623
0,0.119564619,0.399140981,0.00221160486
1,0.157754189,0.799506321,0.969170138
0,0.513318823,0.0576527468,0.00833178886
0,0.769753592,0.967533213,0.0306925841
0,0.47285623,0.0669586736,0.1767729
0,0.407412364,0.141415472,0.94647099
1,0.645415484,0.991799042,0.996422267
1,0.627723033,0.853326783,0.994632368
0,0.186370381,0.221058044,0.00717307936
0,0.326022792,0.298354198,0.25523335
0,0.328527332,0.0145678213,0.00911105155
1,0.771164659,0.920717233,0.997515395
0,0.437130333,0.358171229,0.678216978
1,0.105775831,0.79692068,0.811852695
1,0.767948357,0.615518229,0.995647583
0,0.225735635,0.377499472,0.0470460857
0,0.0494151137,0.0350332667,0.0396968403
0,0.583473273,0.26745478,0.226690076
1,0.896772364,0.891667674,0.87034801
1,0.798271491,0.980424167,0.950177581
1,0.883325935,0.850730394,0.996972096
0,0.631679079,0.0100018958,0.126310915
0,0.679108868,0.462342923,0.0405701093
1,0.905836709,0.716802797,0.923883989
0,0.116353239,0.313529829,0.0639768785
0,0.161824086,0.0731264783,0.0157721003
0,0.0449458653,0.0311654718,0.205913793
0,0.392172109,0.0043590564,0.039473521
0,0.0734036369,0.179859403,0.0367251499
0,0.337083229,0.179447055,0.0246549222
1,0.549344131,0.405015884,0.992812983
1,0.575931918,0.842599539,0.989684148
0,0.168126354,0.0684936381,0.105967772
0,0.0937615679,0.352211594,0.272622044
0,0.600980872,0.429713179,0.297977321
0,0.915359271,0.0637417403,0.0907980867
1,0.751080325,0.971850336,0.945179151
1,0.72496175,0.593249347,0.716463697
0,0.782026844,0.00809871287,0.434975381
0,0.386574001,0.109901698,0.000476753999
1,0.950272914,0.957168632,0.998712782
0,0.135002413,0.909387818,0.206245236
1,0.857987268,0.976208119,0.980394939
1,0.523657215,0.383531524,0.970671277
1,0.641107756,0.972369789,0.98815031
0,0.959423722,0.736432715,0.0118341789
0,0.545714076,0.00160277127,0.028746771
1,0.896525626,0.589836261,0.999760623
1,0.719021662,0.989882872,0.952410345
1,0.718192605,0.989795545,0.487038002
0,0.290328302,0.746176483,0.102759021
0,0.0999443083,0.54288524,0.00564583622
1,0.645249826,0.997196581,0.246286605
1,0.804073926,0.896821044,0.955043097
0,0.682296458,0.220910298,0.131822244
0,0.211444827,0.0181663896,0.0144500573
0,0.198886384,0.291634235,0.0152982274
1,0.571843576,0.937465881,0.928850342
0,0.299517124,0.00846948694,0.0625330702
1,0.495457032,0.496712421,0.806110542
1,0.217842545,0.814476143,0.98958296
1,0.55412169,0.0779739098,0.706346646
1,0.948486541,0.958289155,0.999363391
0,0.71404874,0.161716616,0.539277146
1,0.719432837,0.607417506,0.891547069
1,0.487334321,0.566117451,0.906291421
0,0.0839043713,0.572444941,0.0192374465
0,0.219191302,0.182431169,0.0784184768
1,0.549459166,0.828007375,0.965280666
0,0.275215275,0.0181353867,0.0227436168
0,0.184963987,0.572740479,0.199189282
0,0.32628429,0.0811186972,0.083236846
1,0.885614625,0.786725093,0.97723202
0,0.16756518,0.0533804241,0.0107700966
0,0.380057939,0.147225769,0.150191818
1,0.324744479,0.52834803,0.890783634
0,0.447691424,0.210954958,0.00672999792
0,0.33561057,0.170724783,0.0812621275
1,0.59988613,0.920371382,0.982657168
1,0.0333855067,0.927191005,0.971724468
1,0.685266706,0.990583615,0.95842588
0,0.579658142,0.0344637106,0.00829698232
1,0.188366781,0.0798987086,0.541559229
0,0.581535996,0.0536712373,0.0682255129
1,0.746353954,0.428805311,0.913232552
1,0.981374257,0.948403964,0.378370121
1,0.922195846,0.295292563,0.963993327
1,0.667052087,0.423941252,0.675543838
1,0.255336432,0.825112534,0.449782544
0,0.196979196,0.0569492456,0.0321987323
0,0.214885686,0.0325624802,0.0251767335
1,0.479023462,0.918281418,0.827081847
0,0.0480222165,0.18777116,0.0231850259
1,0.820503435,0.923546056,0.981389344
0,0.401223602,0.00656052565,0.0109164432
0,0.740894728,0.514164449,0.204894567
1,0.974181189,0.250469875,0.997076823
1,0.875434439,0.854160961,0.409033425
1,0.818014636,0.857663615,0.982322496
1,0.325580615,0.934932455,0.990980191
1,0.434334839,0.953262471,0.685598127
0,0.232210693,0.237709032,0.0161789749
0,0.406387733,0.680510917,0.0139455273
0,0.605924216,0.228089569,0.17265719
0,0.092005875,0.273552569,0.00624854809
1,0.326249125,0.768743181,0.946962052
1,0.757668654,0.959824147,0.968669806
1,0.780042169,0.954374057,0.999410778
1,0.949536819,0.963411622,0.383058936
0,0.646136907,0.15174375,0.0158930254
1,0.856129921,0.988617119,0.888886441
1,0.356311327,0.761119193,0.747682792
1,0.362095921,0.429886991,0.9439894
1,0.892582291,0.516106984,0.651729299
0,0.0406179775,0.0153677661,0.492700261
1,0.400293537,0.960996634,0.994156618
1,0.800087265,0.79199282,0.980491994
1,0.447559792,0.968149151,0.931114608
1,0.340802352,0.64027607,0.0940826087
0,0.156954249,0.652796669,0.215490712
1,0.500358673,0.753842942,0.986708112
0,0.0287362556,0.0407003416,0.045998804
0,0.303249273,0.518325226,0.398101402
1,0.696090179,0.839422268,0.953877766
0,0.389884225,0.110097578,0.0203101086
0,0.341650713,0.915553731,0.0346627565
1,0.197530206,0.868462592,0.999708619
1,0.901620627,0.944717506,0.984587931
1,0.643618545,0.958878605,0.679911768
1,0.240288238,0.921731987,0.974964656
1,0.547164337,0.885672118,0.935060109
0,0.398194305,0.415505364,0.00721919447
1,0.936747071,0.751587825,0.765488803
""",
"""Truth,Linear,Forest,Fusion
0,0.166816024,0.281094971,0.195549344
0,0.312121975,0.0622151659,0.423050381
0,0.774336474,0.00355138281,0.0721084063
0,0.580820869,0.0380778473,0.000489410795
0,0.486930645,0.0706485369,0.00423254198
0,0.418352161,0.104039954,0.0381572556
0,0.314815633,0.0884606212,0.00422260303
1,0.422756593,0.340267707,0.988926207
1,0.462720006,0.909845954,0.860246316
0,0.121842178,0.0544281381,0.516700089
0,0.0461107671,0.022310943,0.0021164628
0,0.0413446267,0.441838959,0.0507903113
0,0.0790049817,0.0239751757,0.0080774837
0,0.0604260786,0.0736844966,0.32289872
0,0.55841785,0.0177539521,0.00798879321
0,0.114133182,0.098133366,0.0084657016
0,0.512872178,0.0208015975,0.00113883311
0,0.463681047,0.000630943899,0.335261016
1,0.175315953,0.268519916,0.672486332
1,0.852613565,0.819786523,0.904854607
0,0.272273545,0.201171572,0.0713889618
0,0.13896219,0.0265310412,0.00161471646
0,0.00612778952,0.0863752699,0.000642157243
0,0.54220147,0.254229358,0.00190542477
0,0.734850982,0.459502267,0.190135467
1,0.134794857,0.913214449,0.998770698
0,0.168745334,0.531271205,0.0266401677
0,0.250317274,0.512351011,0.0446322893
0,0.462227239,0.0826311712,0.0712277641
0,0.785394684,0.047439404,0.00189549256
0,0.0704003012,0.987305325,0.00617214065
0,0.623951524,0.153099067,0.0240946362
1,0.063106564,0.677954566,0.998959319
1,0.235614936,0.176377724,0.856311145
0,0.519522794,0.107954283,0.0100716164
0,0.111055797,0.2417474,0.230477991
0,0.29529247,0.331457424,0.101846319
0,0.273904671,0.00340626187,0.00959045398
0,0.507998997,0.498491024,0.00516588094
0,0.68976316,0.0398849467,0.0126227433
0,0.154296945,0.174131719,0.0121676542
0,0.197122649,0.00428579087,0.00395356324
0,0.0061428438,0.335823948,0.0178556701
0,0.0786207114,0.0421974865,0.00568732321
0,0.843362739,0.0257604559,0.4939991
0,0.262663711,0.0391552291,0.210963124
1,0.760919645,0.507748693,0.947748767
0,0.146557985,0.00274815801,0.14798651
0,0.134474596,0.0314914016,0.00025487852
0,0.0497567218,0.189977181,0.00492715753
0,0.228557647,0.0708858309,0.185308151
1,0.461201352,0.741138159,0.134770667
0,0.201015,0.209568969,0.861282886
0,0.478965821,0.282660348,0.0138818064
0,0.251566191,0.0147222437,0.00772784665
0,0.0488242081,0.063629651,0.0565052219
0,0.539755421,0.0987586444,0.000106956509
0,0.18511002,0.018229974,0.0209850495
0,0.196063268,0.890021485,0.0300052276
0,0.0352090698,0.0698053106,0.0206477685
0,0.100991197,0.0479032636,0.0122944386
0,0.56087243,0.190640987,0.00255871083
0,0.042709067,0.0990506227,0.0108571059
1,0.233779121,0.882214987,0.989300835
0,0.492219612,0.546865985,0.00347099697
1,0.788073993,0.624785974,0.973772235
0,0.379985773,0.00168066631,0.00185325725
1,0.0125603073,0.976580409,0.832793634
0,0.216268427,0.00727543038,0.011419872
0,0.549880581,0.0189186643,0.0119692762
1,0.812581253,0.325145009,0.896577331
0,0.637221975,0.0421406995,0.295742576
0,0.469839045,0.0879313193,0.00328588835
0,0.196433352,0.00763371897,0.0344069666
0,0.196444817,0.162078936,0.0225690069
0,0.202482811,0.423236002,0.0034262665
0,0.291736108,0.167146203,0.0454921695
1,0.476856163,0.461189431,0.706283495
0,0.165125427,0.224258233,0.0330797573
0,0.177911103,0.52231039,0.0175134732
1,0.818660628,0.881392252,0.937445031
0,0.446686933,0.46004163,0.158391614
0,0.0148060356,0.201400734,0.00221173817
0,0.102718346,0.315627382,0.0130789555
0,0.39095847,0.00652284066,0.0178132813
1,0.578327585,0.615563124,0.294426996
0,0.148052646,0.674402619,0.000147237304
0,0.316122056,0.00449391537,0.0524654011
0,0.27541359,0.0512222756,0.0115543033
0,0.823819933,0.113907938,0.000718383041
0,0.211179121,0.372188341,0.00543427792
0,0.0895131433,0.463089116,0.0636075344
0,0.563705429,0.592272726,0.0335343569
0,0.05471026,0.0155624687,0.00139526564
0,0.275750576,0.303278004,0.0134196451
1,0.725703731,0.893579832,0.931971178
0,0.116977981,0.247393883,0.0434538425
0,0.194967469,0.0535115403,0.750656299
1,0.695882038,0.159757948,0.988507476
0,0.755195737,0.321555121,0.000585238402
0,0.132949503,0.121043621,0.061056754
0,0.272247262,0.0753306312,0.00482471426
0,0.0145944992,0.0517574204,0.00349137884
1,0.214634845,0.783390221,0.998363636
0,0.0930184749,0.00229197274,0.0136160329
0,0.917146092,0.22058705,0.00379263817
0,0.0252254487,0.060150339,0.0412868616
1,0.159103313,0.498189434,0.35662019
0,0.138570709,0.251863294,0.306362559
0,0.512100049,0.299310671,0.105166635
0,0.459784876,0.0136962766,0.0885348714
1,0.485784708,0.510252563,0.577219815
0,0.026886347,0.0230983999,0.00636584274
0,0.120447681,0.157331491,0.000401142205
1,0.79264427,0.994671544,0.807547401
0,0.230824332,0.0345865954,0.014879878
1,0.879362628,0.812663509,0.984676195
1,0.659163793,0.126007768,0.998238393
0,0.320937746,0.141725202,0.0542506903
0,0.0392821636,0.475018463,0.266802613
0,0.909412414,0.362198151,0.0193746884
0,0.214861875,0.0193775636,0.0165214638
0,0.359049095,0.523009234,0.029274952
0,0.0115024722,0.271835935,0.000981070036
0,0.86865454,0.585673331,0.00902447586
0,0.315373851,0.067275663,0.0382917472
0,0.480882239,0.0352540289,0.201094725
0,0.106543545,0.011182344,0.0312918043
0,0.256194976,0.00663224455,0.00208937519
0,0.0575697612,0.0710119631,0.138996998
0,0.626945355,0.0339173272,0.00354116848
0,0.560146785,0.0312854249,0.00249529425
0,0.054423933,0.0698812999,0.00410249469
0,0.0985637917,0.0880168557,0.00865201205
1,0.715664195,0.845506941,0.998513925
1,0.268452828,0.737698542,0.994104543
0,0.14867581,0.289441636,0.0759122673
1,0.514898921,0.466478863,0.898915958
0,0.276594018,0.0767240954,0.0162897182
0,0.475974097,0.102168764,0.00201750735
1,0.255201911,0.754167113,0.570969989
0,0.13981969,0.523328584,0.550347284
1,0.537053108,0.363379172,0.864242993
1,0.58271716,0.885836171,0.955363935
0,0.0259057412,0.0753474678,0.000939842379
1,0.0144844887,0.863495721,0.939982003
0,0.0274323942,0.119412231,0.00451372104
1,0.491625871,0.925193456,0.905757951
0,0.0854526806,0.0109211601,0.00411956527
0,0.757323177,0.0129039813,0.200264701
1,0.670510464,0.463693872,0.886451608
0,0.455098927,0.0386915328,0.157733838
1,0.871185495,0.0680388093,0.992886165
0,0.0369106729,0.109746666,0.255332712
0,0.545820019,0.143849082,0.00742293697
0,0.682952448,0.555583316,0.390595559
0,0.044297933,0.0190467669,0.0597379192
0,0.235636794,0.071011729,0.0313143135
0,0.046204147,0.864700159,0.0504416381
0,0.0576198031,0.0512269226,0.00107446053
1,0.271027543,0.996498183,0.908558108
0,0.0963940076,0.0427991346,0.0575359458
0,0.561054279,0.0537477236,1.3575594e-05
0,0.825237685,0.299683429,0.162917302
0,0.416413706,0.0452535156,0.00100374419
0,0.0211330097,0.100964872,0.00261924506
0,0.0366877179,0.217870943,0.00055517866
0,0.09970781,0.17101106,0.0787328086
0,0.130739569,0.0219765118,0.00734631355
0,0.448056719,0.1022459,0.00149942537
0,0.391858486,0.0327324493,0.105581894
0,0.527947912,0.0638320015,0.375272949
0,0.00432550023,0.0177772863,0.000529054919
1,0.159186585,0.695517613,0.998950752
1,0.281839197,0.981960302,0.899403289
0,0.0433634056,0.445926301,0.0528290078
0,0.0104169157,0.158678443,0.038309468
1,0.0260908143,0.798347841,0.999397296
1,0.565902533,0.58157677,0.937078781
0,0.473147594,0.0221774632,0.0259769839
0,0.671867276,0.157685985,0.0248217121
0,0.0808019021,0.0104936016,0.0237368702
1,0.560883709,0.974182112,0.699760032
1,0.633572361,0.955256654,0.0738602666
0,0.313111935,0.226912014,0.346248366
0,0.189855089,0.0105197384,0.0110723201
0,0.471041109,0.0608925181,0.883849727
1,0.126485925,0.317400945,0.930826309
0,0.360809846,0.0123428447,0.00788050892
1,0.856768835,0.625038393,0.928210448
0,0.738851414,0.123918002,0.0734940174
0,0.347261014,0.0439159849,0.442855256
0,0.478341892,0.151708067,0.0449929794
0,0.0714449169,0.0274615421,0.108918
0,0.423179156,0.25933348,0.000686681268
1,0.243412063,0.770291259,0.869914206
0,0.318003226,0.0446206756,2.8003668e-05
0,0.162775522,0.00111444343,0.186567347
0,0.345793111,0.395126643,0.0443569855
0,0.526756945,0.0312679883,0.000450903648
0,0.208344474,0.199113992,0.245374445
0,0.26467622,0.00952032494,2.25254523e-05
1,0.219631452,0.355489869,0.990027077
0,0.186721561,0.105668488,0.00104892261
0,0.602449205,0.0271580615,0.00299196743
0,0.054041471,0.0527587941,0.000558645746
0,0.575728249,0.118761948,0.0200085863
0,0.212583915,0.232003218,0.0385611897
0,0.247845668,0.0149795154,0.0019325567
0,0.771891604,0.206482378,0.00751618655
0,0.520874664,0.0098015098,0.0281244265
0,0.648981687,0.094132404,0.136276425
0,0.197770014,0.0481889162,0.134730121
0,0.313186826,0.000754656207,0.00567255741
1,0.101662347,0.954165239,0.884171687
0,0.246691745,0.0147745392,0.0197389454
0,0.041504916,0.236106517,0.200795961
0,0.290487776,0.067478058,0.021436602
0,0.156960264,0.109098276,0.423336791
1,0.71994067,0.772988146,0.746595541
0,0.135909732,0.0303029887,0.00541928969
0,0.127869612,0.126469158,0.0542686513
1,0.486578604,0.904017093,0.993091552
0,0.192358124,0.0996808782,0.683879062
0,0.688382658,0.142646229,0.274406275
0,0.230121923,0.00323542739,0.00154750211
1,0.843124853,0.505825354,0.973243888
0,0.0629762097,0.191380322,5.17117076e-05
1,0.0670061987,0.280672431,0.9550488
0,0.506557525,0.784249058,0.345126139
0,0.213422026,0.012323855,0.00357512491
0,0.484742281,0.133733372,0.0154732643
1,0.265292406,0.874563806,0.89162012
1,0.580223415,0.500521765,0.990037227
0,0.201040581,0.0963833227,0.0355863571
0,0.203855247,0.0472274494,0.0237886904
0,0.698960336,0.0438605527,0.127694128
1,0.421267687,0.312782707,0.0305886603
0,0.050865613,0.385079413,0.0303625073
0,0.0944696668,0.0248203245,0.0787496919
0,0.128941883,0.00358774507,0.0159069197
0,0.389529205,0.0727631125,0.596647803
0,0.137513976,0.266342136,0.0795868133
0,0.0392893299,0.00903424715,0.00841697644
0,0.025687828,0.0232829467,0.0195256653
0,0.011046693,0.0502530141,0.0239274989
1,0.755917349,0.97269167,0.878704045
0,0.508122192,0.0930841671,0.0125946964
0,0.0240998212,0.0042864499,0.00255920158
0,0.392102186,0.0105487509,0.0070704288
0,0.0761203112,0.0504121923,0.321699771
0,0.0908573485,0.793943608,0.00125372363
0,0.0235697052,0.243263294,0.0018176266
0,0.293351195,0.0420432743,0.0200398588
0,0.263582038,0.519229519,0.0857241369
1,0.271514021,0.756785427,0.996045461
0,0.105573646,0.316163044,0.639673053
0,0.182379561,0.559574349,0.213187037
0,0.599968182,0.555001173,0.124286733
0,0.126602186,0.00295685243,0.18549739
0,0.645134411,0.0406127004,0.0766279759
0,0.303008103,0.456933752,0.00306910031
0,0.671037312,0.012194214,0.00929911237
0,0.109525595,0.113210582,0.034872268
0,0.150365323,0.00137245689,0.0111723183
0,0.406700188,0.00740222276,0.00378508282
0,0.0244380656,0.389184511,0.226888482
0,0.166867981,0.00192984793,0.0458913973
0,0.0746658256,0.0204483453,0.0118775321
0,0.870979531,0.0646314616,0.457630839
0,0.0928374275,0.00176286229,0.0804563147
0,0.099980004,0.00312216835,0.06042448
0,0.122657748,0.449341167,0.00349086525
0,0.219033152,0.0739007024,0.0780626244
0,0.15341336,0.0345647288,0.0242088939
1,0.188412097,0.878105419,0.900367768
0,0.0348625451,0.114153154,3.17242507e-05
0,0.512225053,0.0269363776,9.89318865e-05
0,0.0200488012,0.0229726915,0.863757327
0,0.343130777,0.0296189382,0.000591422428
0,0.229154956,0.348450218,0.00738538345
0,0.0360411829,0.0170846465,0.1320901
0,0.112529589,0.00933586569,0.13169117
1,0.291321825,0.559764988,0.235846966
0,0.844180387,0.045791138,0.0170800114
0,0.12459968,0.180704699,0.0734673429
1,0.67582242,0.756073411,0.989377727
0,0.18488985,0.137241931,0.627806866
1,0.104391406,0.99442221,0.842450804
0,0.13450393,0.0881335307,0.031824238
0,0.245546272,0.226765066,0.113894138
1,0.0889504283,0.175801978,0.962406131
0,0.184278202,0.263689753,0.0117124086
0,0.287691536,0.0178159744,0.0841988159
0,0.185859028,0.112263716,0.201206806
0,0.00775423806,0.00403666234,0.137092797
1,0.123247463,0.564099049,0.848269564
1,0.231748113,0.965947158,0.961640283
1,0.124697946,0.652338421,0.501191081
1,0.212801901,0.474836994,0.54333946
0,0.26632623,0.0348774785,0.321291255
1,0.598775168,0.331966034,0.727108018
0,0.552421435,0.0658004968,0.14144764
0,0.445093459,0.820082874,0.00549220846
0,0.664793751,0.0825433998,0.00837970411
0,0.297722376,0.695895902,0.0129953253
0,0.307753075,0.0831564988,0.0120993514
0,0.032937366,0.638338843,0.000457950012
0,0.0405258647,0.0260631371,0.0733988919
0,0.0218398183,0.135900547,0.143558737
0,0.20830814,0.0650568767,0.0131174088
1,0.747559065,0.843078965,0.995400988
0,0.160264469,0.847569219,0.00617598031
0,0.26868895,0.041692744,0.032480775
0,0.382608615,0.182739162,0.020079029
0,0.112949519,0.793055712,0.00253728103
0,0.00538352349,0.0367793783,0.0281275738
0,0.0225551285,0.0189456124,0.00318000298
0,0.074336553,0.418152013,0.180254977
1,0.357762665,0.123817627,0.989852508
1,0.410083349,0.998516919,0.542948404
0,0.0532637323,0.188661177,0.191280813
0,0.580165849,0.15264395,0.10625293
0,0.0467059948,0.522244085,0.186711997
0,0.0704900069,0.0871960591,0.0205990553
0,0.0274242826,0.0290683375,0.773249866
0,0.0344206861,0.00473869356,0.00260799709
0,0.0952601563,0.449723536,0.0055278718
0,0.0618127614,0.283002875,0.399095474
0,0.024116097,0.66338794,0.536325675
0,0.076896387,0.0227005707,0.0246632232
0,0.112502835,0.0252354292,0.000942868777
0,0.156619067,0.00652138008,0.0136505741
0,0.152821356,0.0071183303,0.0156391716
0,0.0632312746,0.485746352,0.00976713231
1,0.332548843,0.934722041,0.977436269
0,0.232767268,0.0762608034,0.00461368068
0,0.120461897,0.00143820078,0.000265797033
0,0.00846059992,0.00704748004,0.00729783053
1,0.734401374,0.946048431,0.821017621
0,0.0706637637,0.385689072,0.142152315
0,0.843967739,0.022209553,0.000201122407
0,0.219469529,0.065151165,0.108428219
0,0.797491499,0.0062491397,0.0025830987
1,0.0822025123,0.884336402,0.985886284
0,0.0547030781,0.0323817289,0.00224779904
0,0.577896994,0.00902102781,0.469376723
0,0.332636291,0.0754853406,0.0113886925
0,0.020489892,0.0444199668,0.297752767
1,0.497863371,0.981860023,0.950480813
0,0.587963966,0.53050798,0.0351723095
0,0.104038296,0.495151829,0.0179590932
0,0.93033722,0.0386173638,0.00403493053
0,0.124126808,0.0810456139,0.0716848277
1,0.169207494,0.954725063,0.732693199
0,0.0160110642,0.0560261134,0.136222633
1,0.372152334,0.169218245,0.998005302
0,0.571175792,0.470534756,0.020343137
0,0.0441407358,0.616067791,0.149890755
0,0.0598757737,0.156929666,0.636957759
1,0.335652513,0.864897779,0.160788556
0,0.239169612,0.0473036711,0.00633856477
0,0.338570996,0.00556070824,0.00329114002
0,0.122653251,0.101480097,0.00370936056
0,0.0519086033,0.00651363301,0.003777911
1,0.810294172,0.689288654,0.840501475
0,0.253476126,0.00297605389,0.000136848115
0,0.117342841,0.0255904999,0.152087881
0,0.431949272,0.0123223359,0.101749212
1,0.961758304,0.75323445,0.986320756
0,0.138628724,0.00994496589,0.190337708
0,0.224839378,0.210189502,0.0164255882
1,0.750453183,0.258235883,0.941116816
0,0.132646917,0.0726356622,0.282394314
0,0.855204056,0.787481459,0.142259249
0,0.701605208,0.426383504,0.0933916224
1,0.815335439,0.948016497,0.632239265
0,0.113013011,0.0860581776,0.0178981516
0,0.261500897,0.0116407836,0.171042126
0,0.383801954,0.0138747828,0.00767970856
0,0.0155002883,0.0181365305,0.00635406974
0,0.0141225796,0.0219187181,0.00106037353
0,0.0603871508,0.141868322,0.000936006914
0,0.0925651771,0.811988918,0.000152210507
0,0.170560547,0.0171175528,0.01964647
0,0.12194639,0.0827534169,0.116826497
0,0.5940069,0.390714743,0.103646873
0,0.414963852,0.337658558,0.0130775496
0,0.619928815,0.109982588,0.936232031
0,0.3534276,0.620401343,0.0747685908
0,0.146402872,0.0668906341,0.00298541163
1,0.208079278,0.156546314,0.44285723
0,0.526502385,0.302057792,0.122510887
0,0.351378907,0.0139537161,0.388667823
0,0.351368407,0.308843949,0.0323936297
0,0.330443202,0.179261748,0.0259330804
0,0.582378366,0.00213429706,0.292397317
0,0.743296058,0.5030135,0.948492669
0,0.112176209,0.0574631582,0.00119341728
1,0.916280769,0.195068406,0.562330339
0,0.107512653,0.0254502903,0.236629984
0,0.112215869,0.618656816,0.145749251
0,0.367697325,0.2258506,0.0492454659
0,0.237760984,0.0143123497,0.183372133
0,0.12531193,0.0194379373,0.00935827122
0,0.327210133,0.0298084203,0.000408365719
0,0.661712974,0.0749174092,0.0612771388
0,0.137334083,0.0173491432,0.00782508115
0,0.149632706,0.00954104789,0.0003049527
0,0.316454983,0.789795401,0.00190911983
0,0.0426931818,0.00405952651,0.332481906
0,0.0715058111,0.085569522,0.00507980051
0,0.0977963097,0.0404377594,0.0144114379
0,0.651508152,0.687715617,0.432447682
0,0.0439654018,0.276713906,0.00820155963
1,0.451893447,0.997889961,0.94766507
0,0.0960637594,0.0184429486,0.123654151
1,0.391524041,0.093138612,0.943615824
0,0.515513485,0.185694746,0.000219769997
0,0.839472857,0.30750608,0.0162064994
0,0.310038576,0.0223519536,0.00186635551
0,0.493302319,0.0352292959,0.00388845968
0,0.0192599101,0.0162581372,0.0294429883
0,0.168994773,0.097372887,0.490429739
0,0.376966493,0.00315727758,0.0214367097
1,0.250311277,0.952085669,0.648021842
0,0.585998386,0.287375739,0.00346612217
0,0.779756656,0.0692971685,0.927938098
1,0.661282887,0.489385425,0.976147791
0,0.0191484595,0.0194723013,0.781001125
0,0.54528314,0.0975411103,0.0256115335
0,0.10306194,0.019904064,0.15364538
0,0.0603534094,0.0859004132,0.000770897042
0,0.454002091,0.0370303211,0.583015239
0,0.037828781,0.410440483,0.113873441
0,0.160342116,0.031075172,0.000330934106
0,0.057165761,0.0735723205,0.0072944842
0,0.308938772,0.299501278,0.018708979
0,0.187560516,0.0409727645,0.0615357605
0,0.609909829,0.00906030972,0.469914385
0,0.0913251508,0.00606376182,0.00737874681
1,0.141246549,0.98177391,0.222558791
0,0.0465589883,0.742967082,0.00498783254
0,0.0398736941,0.0384875735,0.0133731932
0,0.0602106477,0.269794895,0.0024340228
0,0.477666097,0.263331012,0.00322502904
0,0.322568298,0.0732192871,0.0247225179
0,0.0662387367,0.268850022,0.00802629915
1,0.507122835,0.948940105,0.391606954
0,0.290906762,0.255133136,0.0641876693
1,0.245549551,0.257583039,0.839834721
0,0.473202485,0.0401739209,0.00141335152
0,0.207226232,0.453575813,0.0336082636
0,0.460630653,0.00150305087,0.657212887
0,0.0572690436,0.161031417,0.0415258498
0,0.0952385533,0.0360628928,0.0674114459
0,0.47579008,0.0574911198,0.897600667
0,0.0477224651,0.208575003,0.0172384676
0,0.233807686,0.0334716416,0.136974065
0,0.46621875,0.13316159,0.0939418465
0,0.731900757,0.235291297,0.000714311824
0,0.42702301,0.392035576,0.0320856574
0,0.0465478952,0.543668993,0.00312986055
0,0.724053241,0.0417162476,0.0100028839
0,0.0664909066,0.0220900548,0.13797413
0,0.0488459887,0.416087093,0.000181356234
0,0.260852643,0.0790996115,0.0312195854
0,0.639545992,0.0604269574,0.00232338988
0,0.379696055,0.0146294501,0.00793717545
1,0.816666378,0.50447894,0.874373141
1,0.772844634,0.0912041899,0.972862817
0,0.0371468515,0.00951516283,0.0826528578
0,0.759371205,0.361690764,0.167219897
0,0.0389964049,0.274605201,0.393920295
0,0.0263811939,0.216858673,0.11037915
0,0.465186316,0.0245748086,0.00826737272
1,0.459821476,0.803424581,0.831970656
0,0.131907057,0.0330188398,0.000228486624
1,0.658142003,0.954085398,0.295785677
1,0.67860065,0.990110515,0.491320294
0,0.0468633774,0.194339383,0.0866076697
0,0.0736111638,0.244592788,0.000597282499
1,0.644996359,0.977612604,0.597642521
0,0.271606538,0.058683317,0.0498097924
0,0.0638506695,0.597551045,0.0229021342
1,0.463406392,0.670482002,0.901738863
0,0.741986792,0.0964001292,0.000699472055
0,0.536171024,0.0014659602,0.00955642406
1,0.0233307844,0.256154923,0.575643691
0,0.241387546,0.821621509,0.00218336484
1,0.72974383,0.835940331,0.353380853
0,0.102571461,0.0981344851,2.2817815e-05
0,0.114350694,0.0677819554,0.0110472907
0,0.341830798,0.779720712,0.0016496686
0,0.170613007,0.0620754474,0.0114240154
1,0.84316489,0.95540673,0.935935118
0,0.208215575,0.959300747,0.00998661621
0,0.623076587,0.0636936603,0.321872255
1,0.171981828,0.551250586,0.27774844
0,0.417501434,0.0193960959,0.440388421
0,0.114714063,0.0333686898,0.722308626
0,0.224668711,0.0204046072,0.0395203138
0,0.581649843,0.00439178389,0.0393025141
0,0.0404660604,0.00510789359,0.0256261408
1,0.42033242,0.0345208987,0.935265719
0,0.526527921,0.0429833261,0.00484553645
0,0.322866141,0.310480946,0.0142339258
1,0.729317235,0.694751858,0.858795462
0,0.251850912,0.0222744041,0.000911485117
0,0.213881571,0.597548883,0.0436614719
0,0.0274434673,0.0842543381,0.00222345258
0,0.195019603,0.364913028,0.00101450311
0,0.316216617,0.0113969044,0.00046438687
1,0.174246899,0.993564878,0.601170727
0,0.166722467,0.147169691,0.0540967337
0,0.265239098,0.245722338,0.239915083
0,0.102836224,0.220572312,0.0300829651
0,0.179062427,0.0256918913,0.705421708
0,0.0754974101,0.388605302,0.382750324
0,0.0379945291,0.161572763,0.068388607
0,0.548948568,0.0614898799,0.00411143969
0,0.229337682,0.0266168399,0.00165620502
0,0.10862385,0.132319834,0.254501071
0,0.0291015313,0.000661790995,0.426884365
0,0.052050919,0.338270952,0.0953086727
0,0.0596291133,0.752053148,0.00965348504
0,0.345993113,0.409430273,0.00852610449
0,0.0688983162,0.942935278,0.0403176393
1,0.713028469,0.903341608,0.515895482
0,0.0558586337,0.0520808259,0.0966923495
0,0.153632929,0.455905932,0.0341067166
0,0.0750407128,0.0590689187,0.00248941035
0,0.238013016,0.0443365957,0.00317282704
1,0.787120163,0.213531008,0.990271092
0,0.175056891,0.00833217381,0.0547669369
0,0.174535215,0.136844001,0.00602051273
0,0.711138713,0.0641393341,0.139240542
1,0.0963196524,0.924928074,0.869237507
0,0.632376018,0.0791719537,0.826068595
1,0.753446736,0.0771744426,0.861303452
1,0.909413046,0.958876457,0.974059332
0,0.294343023,0.288739739,0.0241467921
0,0.820608253,0.235846199,0.0613259697
0,0.837883054,0.112367524,0.0487684512
0,0.479103186,0.0914952436,0.0257507002
0,0.163584162,0.0830424178,0.000313689654
0,0.496985026,0.125730311,0.0775030459
0,0.242353092,0.0820955044,0.013867789
0,0.0958302175,0.172392654,0.0137291945
0,0.201332211,0.109557859,0.0132173594
1,0.458138377,0.233570569,0.898996003
0,0.607487949,0.379360001,0.766838981
1,0.380702868,0.602152422,0.998954857
0,0.136716503,0.180054183,0.000878464943
0,0.400524727,0.0945760538,0.270212832
1,0.605363668,0.930555449,0.966647448
1,0.215953172,0.784521543,0.983182857
0,0.258785979,0.0409131979,0.131283729
0,0.145436347,0.139935947,0.00177760485
0,0.165383748,0.654615583,0.00206570174
0,0.449064635,0.0182528522,0.0327710121
0,0.0304781015,0.425450816,0.00222903995
0,0.229478368,0.00822076839,0.00155793141
1,0.781523939,0.866171197,0.962131924
0,0.907387643,0.0608887072,0.00677987959
0,0.11090851,0.0021641111,0.0336716502
0,0.0714401934,0.0190996643,0.63242492
0,0.655691866,0.00113515599,0.00201442542
0,0.77768812,0.82220786,0.0078576588
1,0.906670081,0.517661662,0.997985734
0,0.182168481,0.090530747,0.272398837
0,0.693842577,0.00826134044,0.0196245863
0,0.0179079417,0.00462021223,0.0802253599
0,0.565055202,0.038437528,0.0181335808
0,0.243602691,0.221094168,0.00551378281
0,0.634960321,0.532628952,0.0291913796
0,0.318256495,0.629998299,0.00451993732
1,0.362959171,0.707987605,0.0651211991
0,0.0978404051,0.937794187,0.0194506371
1,0.481391847,0.552414828,0.842060239
0,0.0657887414,0.0028518175,0.0168688802
1,0.59081671,0.72674423,0.214828953
0,0.0767785066,0.0079580291,0.0723027996
0,0.409020929,0.108964835,0.000381250805
1,0.921228288,0.758830501,0.860222227
0,0.154731953,0.0452214723,0.0228194016
0,0.250897427,0.413240851,0.265521454
0,0.483729071,0.0162139767,0.0410423102
0,0.213841271,0.0108698916,0.0463085416
1,0.248401996,0.86172582,0.993811902
0,0.212489746,0.0327436068,0.00176052264
0,0.137575315,0.593306579,0.0097979369
0,0.051985019,0.18686083,0.0037444144
0,0.459060794,0.265077009,0.00382554177
0,0.287908371,0.0321588437,0.00393745654
0,0.0765828524,0.0982698692,0.000464929049
0,0.0355073982,0.603618903,0.00457251363
0,0.0054296617,0.30871002,0.440309688
0,0.31044658,0.0080456322,0.0039121209
0,0.129460768,0.663160135,0.0030163722
0,0.197748341,0.00964872069,0.0176768874
0,0.16136329,0.08886685,0.00124130807
1,0.336763335,0.795009163,0.90519438
0,0.182192441,0.255389973,0.00229016634
0,0.286556389,0.0319981998,0.0416745161
1,0.541468139,0.96761654,0.950422615
0,0.248663249,0.396870599,0.00100577325
0,0.0822745794,0.0836911395,0.920386233
0,0.671388154,0.857999893,0.12260632
1,0.146576181,0.430799286,0.161504139
0,0.264888414,0.0533154653,0.137400816
0,0.0874471518,0.042604735,0.0331121188
0,0.125242247,0.211051498,0.0226810773
0,0.0226144029,0.423864818,0.0179800704
0,0.370262902,0.0253896456,0.0968065146
0,0.125738172,0.799813576,0.419503362
0,0.145284653,0.0102771463,0.000852393005
0,0.428448719,0.134940256,0.800340173
1,0.34754244,0.481553644,0.878100792
0,0.363585273,0.0723612088,0.780926773
1,0.565178572,0.842256419,0.925774371
0,0.190370477,0.192253721,0.199864551
1,0.121894497,0.9880163,0.816624014
0,0.914321167,0.22772731,0.035597665
1,0.0948518798,0.852339285,0.999198129
0,0.451005972,0.393828654,0.254756236
0,0.272928464,0.415116564,0.0105799458
1,0.667306858,0.941264047,0.598977632
0,0.124950794,0.182467964,0.131158306
0,0.0245997006,0.371227055,0.0010414031
1,0.852532688,0.162420442,0.417503944
1,0.430884198,0.147387814,0.856780578
1,0.101748042,0.539980921,0.769975209
0,0.13933891,0.0080484828,0.00067177707
0,0.621218354,0.0284399115,0.0923914737
0,0.0750426592,0.142199284,0.00140583426
0,0.078694817,0.244895865,0.00451167419
0,0.151483679,0.298965185,0.163040056
1,0.560296106,0.939645931,0.823652338
0,0.203415828,0.00993160768,0.711245375
0,0.327551392,0.030775477,0.0222233696
0,0.357967292,0.0145992141,0.32628014
0,0.071726621,0.0313542663,0.0331324162
0,0.390372672,0.0589558135,0.0079819802
1,0.748436156,0.912487979,0.954403995
0,0.18930667,0.694661088,0.0431996004
0,0.105676642,0.385682852,0.464573299
0,0.775808526,0.0394542974,0.0255866939
0,0.178655814,0.0187248475,0.301768453
0,0.177859883,0.0389890638,0.699153751
0,0.439679852,0.663039251,0.149516963
0,0.854649692,0.822612103,0.160349864
1,0.162264259,0.218799134,0.605065
1,0.122355352,0.122932666,0.834811471
0,0.593285894,0.172232096,0.0316498739
0,0.273105639,0.012285834,0.0650216476
0,0.426209763,0.158569118,0.014719217
0,0.140565019,0.012097717,0.0779310826
0,0.0528338757,0.0159830761,0.337684868
0,0.302837275,0.0712261504,0.0384791404
0,0.078928526,0.196936858,0.000677895936
1,0.19017338,0.337400139,0.995281598
0,0.0301091025,0.121372825,0.00027645277
1,0.231893529,0.994280378,0.997858202
1,0.0820589103,0.941713413,0.950396528
0,0.0331416257,0.0214679241,0.000328653702
0,0.749132467,0.0503900779,0.000128548014
0,0.0649472544,0.101452333,0.0249038263
0,0.147221785,0.598208948,0.0670852956
0,0.252938125,0.0264132175,0.0483766196
0,0.105671703,0.0413210535,0.0811768338
0,0.204433988,0.210910683,0.000268325037
0,0.533527175,0.00847005474,0.0453863236
0,0.588087774,0.00661267704,0.187920282
0,0.468695416,0.0100562708,0.612318434
0,0.550876841,0.251019508,0.0919675163
0,0.00421492324,0.180953651,2.69465176e-05
0,0.0226018488,0.348425092,0.00795261253
1,0.312142892,0.560991005,0.571198445
0,0.409066182,0.0385917387,0.00313541296
0,0.557111281,0.600794369,0.00128482812
0,0.110752147,0.0751130983,0.000257614168
0,0.131946218,0.0314667947,0.116063988
0,0.043137209,0.107797094,0.0044088292
0,0.20166248,0.117107612,0.0163828857
0,0.305210142,0.920225492,0.00269974623
1,0.803132502,0.749939811,0.903951097
1,0.510073351,0.17564588,0.991534865
0,0.243216125,0.037941899,0.00119827648
0,0.340948698,0.02510278,0.0506639996
1,0.231523375,0.335498109,0.430601072
0,0.134310624,0.212890829,0.176420175
0,0.890285416,0.0573916346,0.0196949564
1,0.375066131,0.906163543,0.89601833
1,0.551264743,0.565559577,0.340076243
0,0.62921484,0.0104070602,0.0038389905
0,0.0738721945,0.168444371,0.00524051302
0,0.595305406,0.00204153415,0.00166171138
0,0.0198004916,0.056115682,0.0382739917
0,0.343599418,0.0940565452,0.641553636
0,0.0395280093,0.0104733775,0.695329171
0,0.0796173179,0.0991874371,0.00317083505
0,0.89702645,0.078682429,0.00247590362
0,0.323557638,0.00917488015,0.00213308752
1,0.15883246,0.951542891,0.997400437
1,0.628604494,0.942426082,0.999300878
0,0.322396462,0.0389026889,0.00108110521
0,0.216216658,0.374478094,0.168012302
0,0.234924513,0.0157884187,0.0308838421
0,0.0421363929,0.0384568119,0.00104995346
0,0.254213939,0.00384857917,0.286911105
1,0.153808237,0.974132957,0.967514345
0,0.18050714,0.0396009753,0.000676540398
0,0.00733937983,0.0993648724,0.0152755688
1,0.338066163,0.108791315,0.964783157
0,0.26875547,0.591756312,0.0182944265
0,0.450425953,0.0317324349,0.11205301
0,0.15466272,0.0671977326,0.530097091
0,0.071092219,0.102257846,0.0512799165
0,0.719882486,0.0212397495,0.00157297699
0,0.39470353,0.0903114892,0.135518247
0,0.219936318,0.250644702,0.303025157
1,0.764872861,0.789967564,0.87218717
0,0.589183633,0.00910934425,0.210235504
0,0.0218380851,0.0749042647,0.0189101652
0,0.346649549,0.0164548071,0.450556545
0,0.734819814,0.0259841117,0.000494204841
0,0.205159125,0.166300844,0.0156288327
0,0.664835919,0.268105062,0.248803639
0,0.130735809,0.0145385944,0.00494313335
0,0.69330796,0.0573818405,0.0137561896
0,0.30883478,0.00597777239,0.00508440525
0,0.171394811,0.0162021972,0.00814622181
0,0.0487544391,0.0524267559,0.00746730911
1,0.175329103,0.838420592,0.863342137
1,0.350550492,0.742509125,0.995934605
1,0.518632393,0.891536594,0.911353716
1,0.922946164,0.763796257,0.899876826
0,0.317146069,0.131607153,0.00129055774
0,0.0713815456,0.277478865,0.00090625697
0,0.231095858,0.089808258,0.218863575
0,0.0432749987,0.474308791,0.0483722905
0,0.197141939,0.110457504,0.0271360924
0,0.0733699136,0.00270117859,0.0684788765
0,0.44743007,0.0145236776,0.0164048333
0,0.365930246,0.414330072,0.0614563768
0,0.443776982,0.724897531,0.00279357016
0,0.243441062,0.405100017,0.00259150252
0,0.0382851857,0.211596545,0.0191446319
0,0.0110820198,0.03014703,0.0297469539
0,0.433384442,0.00959897367,0.0191749166
0,0.105948036,0.00238574256,0.0174486026
0,0.364681832,0.00466854855,0.111079398
0,0.26741189,0.277145426,0.245449966
0,0.0486814464,0.371659977,0.934792803
0,0.954152647,0.00495138367,0.0255353095
0,0.0432974005,0.0696108289,0.218418534
0,0.59062871,0.818157705,0.144211915
0,0.178287864,0.00208348984,0.0877987114
0,0.303645516,0.213906315,0.0111208556
0,0.712380995,0.0113810354,0.00710438879
0,0.390620988,0.53101019,0.00442300347
0,0.0343368057,0.0274573567,0.155415988
0,0.612793513,0.00330486573,0.0984645361
0,0.170741457,0.0315766229,0.00144698159
0,0.787826679,0.0196151869,0.00302131678
1,0.390787806,0.855828058,0.866886793
0,0.0823389871,0.00496146454,0.438392242
0,0.16996272,0.091938188,0.00228855745
0,0.0246828774,0.125261732,0.0535320784
1,0.764708646,0.882873824,0.967411516
0,0.155838666,0.00999975216,0.0168996739
0,0.162677193,0.00116689535,0.130432146
0,0.268751764,0.140907597,0.0809654674
1,0.844715076,0.981241142,0.936265506
0,0.672919999,0.00121023964,0.000167881047
0,0.7059841,0.0033580757,0.0828672365
1,0.569259905,0.994625089,0.941854069
0,0.0938624859,0.0104805907,0.00341041525
0,0.00905363285,0.0064297339,0.0360875144
0,0.0271680479,0.0245619979,0.162789445
0,0.805440402,0.0389387109,0.0743306989
0,0.126152713,0.0069599697,0.0234973486
1,0.59164791,0.871762502,0.815961685
0,0.528172728,0.121396031,0.810645979
0,0.334781765,0.0263712376,0.390344466
0,0.0436261909,0.740694754,0.00317379167
0,0.150155866,0.104839546,0.170046623
1,0.193383837,0.845756983,0.428007136
0,0.17384222,0.0959274038,0.00516843928
1,0.601258985,0.892147678,0.946153369
0,0.043998183,0.275254373,0.0613834947
1,0.910718606,0.595738888,0.781857518
0,0.01801142,0.113040301,0.0225483944
0,0.100280351,0.140799239,0.132079691
0,0.0573467242,0.017336907,0.000587109813
0,0.662541079,0.0436286429,0.0852096616
0,0.121838447,0.0163859635,0.0497268574
0,0.220414317,0.350203679,0.0363958871
0,0.1658262,0.724009648,0.0341889314
0,0.183492084,0.00119278122,0.00669485829
0,0.159483971,0.42381199,0.0959417193
0,0.176348864,0.210140951,0.0065962046
1,0.242318835,0.745172944,0.928118537
0,0.153806256,0.00550053047,0.0137005155
0,0.406291592,0.0189085002,0.144455225
1,0.0601270599,0.128664651,0.955649671
0,0.146345043,0.0616110773,0.0182961737
0,0.00278736417,0.281711777,0.126375282
0,0.44802271,0.282128711,0.552955596
0,0.126437579,0.00708111465,0.00140461333
0,0.0510330103,0.163929017,0.000539235265
0,0.52285674,0.0177231184,0.0139261383
0,0.0703733366,0.807254147,0.0060238498
0,0.0240810393,0.438535472,0.0156473049
0,0.29324088,0.0108809323,0.000473372431
1,0.761470666,0.256955238,0.90641203
0,0.115818351,0.0102536683,0.00305904216
0,0.380427109,0.115151421,0.289410438
0,0.267407131,0.00166847165,0.0169990855
0,0.363929462,0.278974025,0.00811446882
0,0.139231996,0.817052886,0.00152653671
0,0.907703528,0.0692549976,0.000135603206
0,0.533579705,0.387879027,0.217469539
1,0.39095502,0.999449695,0.931039503
0,0.0617210269,0.160510858,0.0184506486
0,0.609604722,0.0735563394,0.0423698159
0,0.140400499,0.325801047,0.143741621
0,0.434234335,0.0317988241,0.00545518822
0,0.11289573,0.143805628,0.000297431448
0,0.612622139,0.0134760524,0.00226240914
0,0.371867226,0.369730237,0.791556596
0,0.879679726,0.0811094574,0.0366454879
0,0.0892642562,0.806002277,0.183574617
0,0.513549411,0.025860108,0.914839034
0,0.147215336,0.0447499951,0.000747588805
0,0.00915611798,0.00372206582,0.204060331
0,0.252819266,0.00229930459,0.000500148292
0,0.156373895,0.0208398163,0.0154200505
0,0.123319528,0.0154346486,0.300945187
1,0.83833987,0.148365439,0.967913617
0,0.189042664,0.48372262,0.0302751006
0,0.20773396,0.214752552,0.767788022
1,0.346657534,0.925938743,0.975650733
0,0.0981766937,0.0581915736,0.00221359469
0,0.0613917973,0.0488380142,0.0319408608
0,0.426112998,0.271400697,0.00280339832
1,0.194410311,0.941206802,0.732987145
0,0.069603793,0.0872927279,0.000706264077
0,0.121124568,0.0728468495,0.00403627114
1,0.503646818,0.857785188,0.819404486
0,0.324575311,0.116292138,0.0136105558
0,0.0890137471,0.0111529645,0.0212595198
0,0.122998775,0.00758785835,0.0551363786
0,0.0734109584,0.00842883567,0.0024138359
0,0.309705659,0.00635512924,0.085859146
0,0.350854269,0.047906887,0.00945940271
0,0.171015238,0.113573317,0.00450912294
0,0.106829805,0.0464306244,0.000152495647
0,0.0222026447,0.0520106233,0.451016035
0,0.476345762,0.00394524891,0.465963145
1,0.77728228,0.630436726,0.990901266
0,0.147532538,0.0483287738,0.0187181994
1,0.276393624,0.627455187,0.982940485
0,0.250930739,0.0366619109,0.000854063338
0,0.0239236949,0.0121156833,0.000828988154
0,0.186844983,0.0667453488,0.033612241
0,0.321080637,0.173475057,0.0190890474
0,0.278993226,0.00993058728,0.000172805197
0,0.676690878,0.268883142,0.00819553641
0,0.429407797,0.447581419,0.000791317832
1,0.225473012,0.155719401,0.849636014
0,0.0894978285,0.0324105384,0.0132338394
0,0.0555414266,0.0559915761,0.342623436
1,0.570587434,0.914579658,0.995840126
0,0.0318666529,0.00803731765,0.684104349
0,0.211314522,0.083334834,0.0116085464
0,0.428434184,0.382450646,0.000607149348
0,0.132388548,0.0804276829,0.0040265179
0,0.897583813,0.425314237,0.00112151846
0,0.537537718,0.266964641,0.756691941
0,0.392294056,0.0988367822,0.000772105614
0,0.507708591,0.279545716,0.143564002
0,0.128227557,0.401089649,0.000466166254
0,0.23702121,0.792579335,0.82874192
1,0.309954665,0.900085331,0.996937956
0,0.195901649,0.00918084772,0.0151049015
0,0.243697712,0.0233769483,0.0133320888
0,0.687095019,0.256515323,0.000383116897
1,0.218601697,0.812472947,0.782918278
1,0.098290393,0.78075421,0.487744865
1,0.688210687,0.144389721,0.625501801
1,0.63685999,0.570927895,0.992664279
0,0.599386165,0.339270042,0.00657206723
0,0.549107343,0.166390637,0.0537132539
0,0.232393743,0.0189235186,0.0246326496
1,0.0540962712,0.150640185,0.995513902
0,0.367451333,0.0664585387,0.141028014
0,0.0709018236,0.0329663525,0.10320779
0,0.0779295534,0.501080279,0.0175210816
""",
"""Truth,Linear,Forest,Fusion
0,0.199425599,0.141595984,0.000161413759
0,0.694009591,0.0161827082,0.00636499146
0,0.0393606448,0.788802819,1.00364198e-05
0,0.201000316,0.347499275,0.037744109
0,0.6709985,0.0109976236,0.000322192399
0,0.375749144,0.00219358123,0.00113539984
0,0.107141495,0.0689015757,0.000139610844
0,0.0198545616,0.0338399914,0.0164015564
0,0.0630571212,0.0160474911,0.259221417
0,0.0132976915,0.00576454471,0.000302926539
0,0.519453569,0.00336250045,0.597684002
0,0.256880353,0.0237546026,0.000507087304
0,0.306254669,0.0817858695,0.259482096
1,0.246616418,0.194315659,0.783061526
0,0.225046962,0.551208293,5.91551867e-05
0,0.856457949,0.2706395,0.000858662438
0,0.542531678,0.00567929441,0.0532220372
0,0.00229459582,0.136635504,0.00145491837
0,0.112546492,0.049323627,0.645039555
0,0.892499074,0.0672033286,0.000590317508
1,0.249802439,0.626737116,0.925404865
0,0.18222204,0.667947567,0.00746903854
0,0.123281269,0.204579145,0.00317464242
0,0.0239484736,0.0920489589,0.00061523212
0,0.0142990198,0.0374644669,0.780490776
0,0.114694721,0.0172720072,0.028655125
0,0.00601300751,0.0502336023,0.0184114176
0,0.377053104,0.60401256,0.00404926555
0,0.0211849664,0.0150886916,0.00245573735
0,0.0744814153,0.188662726,0.0292025856
0,0.134702091,0.0307081822,0.00922003216
0,0.241645972,0.0259595768,0.00425348107
0,0.0296358932,0.0670427127,0.0277236601
0,0.0178030691,0.00304765125,0.125045749
0,0.540208459,0.0402077326,0.000107895031
0,0.00478770525,0.0360626607,0.0607126083
0,0.10851028,0.0324757716,0.0343030911
0,0.0790491969,0.183106783,0.00128551794
0,0.137214008,0.041499551,8.36285784e-05
0,0.214074193,0.0046999481,0.00208140491
0,0.2402053,0.0146631628,0.114720518
0,0.0310770188,0.0155937002,0.281924032
0,0.0173085956,0.00175723503,0.00326396591
0,0.0927118203,0.0100797011,0.00454213408
0,0.103245425,0.307019652,0.0187693883
0,0.0185562167,0.155546377,0.00513557803
0,0.221348595,0.875590133,0.0912700102
0,0.00967566579,0.0444966694,0.00144537699
0,0.118562534,0.0227726817,0.00193173982
0,0.0552222756,0.0880808317,0.060115373
0,0.199388566,0.319672763,0.352798474
1,0.047153825,0.796090532,0.984015379
0,0.022218557,0.00139908617,0.000887839854
0,0.0116299973,0.025431719,0.0036133517
0,0.309244385,0.000571064424,0.0576673263
0,0.0875546856,0.446888064,0.00305816299
0,0.119491699,0.191720436,0.0121806171
0,0.203404497,0.190776695,0.0140363558
0,0.026339182,0.0669628477,0.199748925
0,0.0995758735,0.0319661857,0.00957705532
0,0.0191044016,0.0048721962,0.0212841168
0,0.0308072695,0.0110504658,0.00177742674
0,0.256147894,0.028997966,0.242703621
0,0.0218608248,0.114883457,0.0380632423
0,0.00755933561,0.000746458382,0.00108687471
0,0.0136727332,0.0021332481,0.00177677926
0,0.0602729025,0.00526856439,0.35251084
0,0.210799332,0.0271626864,0.117766488
0,0.0275075634,0.00336224057,6.7054072e-06
0,0.0023647508,0.0248664696,0.0128564152
0,0.0582366081,0.0330754619,0.00211811726
0,0.208855984,0.00107695085,0.0423618452
0,0.242585187,0.920899445,1.35647071e-05
1,0.584391196,0.154413637,0.94997483
0,0.241179677,0.374474932,0.00382549493
0,0.0346631963,0.264125002,1.3417064e-05
0,0.123619719,0.00734116185,0.0111728262
0,0.107089801,0.206172914,0.000405145812
0,0.0222414975,0.0401912359,0.000211754717
0,0.0770111319,0.00429814294,0.00369501542
0,0.0103917459,0.00841872893,0.595952662
0,0.289007136,0.15282197,0.0214377457
0,0.199097461,0.074684419,0.000194331356
0,0.14117875,0.128438196,0.00238326854
1,0.180126009,0.398502565,0.885642453
0,0.111510376,0.0122115866,0.233647872
0,0.0295422098,0.442190047,0.00283568082
0,0.0978147326,0.0129985001,0.0242007087
1,0.157388831,0.0254556146,0.631318419
0,0.132964225,0.285798305,0.000208263702
1,0.342334074,0.0233906474,0.95101344
0,0.0269862585,0.0110680924,0.00307087499
0,0.0218922897,0.00332805531,0.0110503315
0,0.109175311,0.0292795106,0.0489108475
0,0.0682907818,0.337600001,0.00303803298
0,0.0583652337,0.586973956,0.000131835101
0,0.641638629,0.0409712474,0.0486555468
1,0.272437814,0.53119181,0.643126154
0,0.0215812985,0.00222966957,0.0681929451
0,0.400174556,0.0819663355,0.336771458
0,0.278278925,0.0027646518,0.0221745888
0,0.815183897,0.0393700136,0.103763163
0,0.0663639304,0.000578744804,0.00100062998
0,0.263339561,0.0038482791,0.00654514202
0,0.0917153592,0.000997183063,0.0295602753
0,0.0386119325,0.0182452716,0.150361975
0,0.0097726363,0.0895350487,0.429591966
0,0.166280889,0.0546555995,0.0316176567
0,0.0402291789,0.308537858,0.0239263715
0,0.110956545,0.0282365717,0.000220138278
0,0.145802208,0.261358941,0.00631179074
1,0.624365916,0.0986116433,0.06156692
0,0.447653471,0.567316968,0.0484741353
0,0.188262818,0.00455885532,0.00562856649
1,0.444694877,0.727783282,0.996050985
0,0.226147359,0.00109794238,0.0135175128
0,0.127719552,0.0610086839,0.00031167755
0,0.0135223193,0.00159819697,0.00148049184
0,0.238631417,0.914520952,0.000215609432
0,0.230062115,0.00498291428,9.39401447e-05
0,0.292321027,0.00359875939,0.047539329
0,0.0321844787,0.00562682416,0.00413683328
0,0.26594356,0.258420586,0.16457482
0,0.0221222537,0.311445588,0.0539815997
0,0.00698636157,0.0628356788,0.00946541942
0,0.0436623634,0.00277521742,0.034512624
1,0.243491021,0.216515981,0.098947888
0,0.100455538,0.00356279469,0.00242082205
0,0.0270914177,0.0419351425,0.0369334606
0,0.2395238,9.47031057e-05,0.0169930891
0,0.0152579363,0.00179085816,0.0137116738
0,0.0315375372,0.0929189176,0.0185279237
0,0.0317220098,0.0194808307,0.160581065
0,0.0483958427,0.0105057472,0.00521421423
0,0.151569502,0.00638453899,0.00785171891
0,0.00424266371,0.489755303,0.00715248695
0,0.00244933853,0.00127581814,0.000203523337
0,0.695128717,0.003902328,0.0140822602
0,0.220094996,0.00300966865,0.283922567
0,0.0685926021,0.0129178513,0.00146187839
0,0.574210144,0.0411018436,0.00108498087
0,0.694912109,0.306138986,0.0104305717
0,0.122261512,0.0118328704,0.00479254157
0,0.0607443076,0.412077257,0.000503776635
0,0.078417771,0.00413318908,0.0001471109
0,0.170308457,0.411395446,0.0434936055
0,0.0870344881,0.405088599,0.00505427844
0,0.412673619,0.0272122966,0.0345312777
1,0.141526472,0.942567822,0.922897807
1,0.437880934,0.543037727,0.884277352
1,0.226834375,0.470708189,0.195814476
0,0.048241222,0.098194199,0.00317250926
0,0.0738606374,0.00748508103,0.0772139484
0,0.0864452047,0.00102760509,0.000390621308
0,0.364733932,0.0686543066,0.00357937945
0,0.0364375899,0.0139452992,0.000862421032
0,0.0168892903,0.0028596065,0.00471551447
0,0.193426364,0.0690448646,0.141036623
0,0.410838341,0.00236923992,0.145362601
0,0.400586361,0.00270783865,0.00639740165
0,0.194785915,0.0564163324,0.00266369648
0,0.0593363167,0.0144060429,0.004692847
0,0.0135174123,0.442615329,0.000900526999
0,0.15923385,0.631642851,0.000325848523
0,0.125678627,0.00433149125,0.0588354998
1,0.509710296,0.0746559285,0.94053501
0,0.0113074411,0.0016574315,3.6956096e-05
0,0.288935661,0.0412195855,0.00436828842
0,0.147698011,0.0206031323,0.000690921433
0,0.0906244455,0.000286482292,0.18147774
0,0.371597123,0.444473071,0.00379364353
0,0.253018353,0.102541567,1.89984745e-05
0,0.164003183,0.802721324,0.785292586
0,0.0489893709,0.0906634887,0.000137016328
0,0.0670447101,0.138489562,0.000739877935
0,0.278815414,0.154693324,0.0288983042
0,0.00493976731,0.0028123685,0.000528550949
0,0.0561637084,0.0331022676,0.388746862
0,0.438998969,0.0020543827,0.016824089
0,0.0250466766,0.00498427741,0.0100594628
0,0.0706561396,0.440188082,0.00648648979
0,0.47919081,0.0413242921,0.00262629744
0,0.16369802,0.029477146,0.0499051986
0,0.00271245447,0.0134843953,0.0407017569
0,0.00315211905,0.138842429,0.00147282038
0,0.0452020079,0.130171038,0.391734065
0,0.0235080361,0.331656952,0.00412400903
0,0.507478324,0.00409999756,0.802656613
0,0.0113175203,0.0222455649,0.0185084502
0,0.0656673415,0.0198899324,0.000600382616
0,0.00538216393,0.311806571,0.0197460559
0,0.108017528,0.0197937844,0.000164851878
0,0.098071271,0.0283595248,0.0262865334
0,0.651992214,0.00993628753,0.167148526
1,0.138216962,0.456886308,0.977113272
0,0.168010097,0.469533545,0.00532862143
0,0.0137490688,0.13132056,0.00538403414
0,0.0250524866,0.744976067,0.00406402812
0,0.0472934233,0.463550448,0.37012561
0,0.535688534,0.0874820031,0.0197807817
0,0.0282344968,0.0151712685,0.00718621964
0,0.299380027,0.0648285856,0.334630893
0,0.00592029507,0.00200570247,0.000138713335
0,0.0498120719,0.043877463,0.151550669
0,0.0909205184,0.0781296326,0.00975443123
0,0.105898348,0.108162308,0.047955526
0,0.0210605207,0.657318271,0.00289149005
1,0.701012995,0.715070772,0.245520579
0,0.280449927,0.0894925534,0.0959576985
0,0.056795898,0.00417714353,0.000329901632
0,0.171315971,0.0231097147,0.857635229
0,0.0550377817,0.00809517321,0.00614549956
1,0.691512872,0.704816602,0.00874943477
0,0.0226586057,0.00480135329,0.7713578
0,0.9241234,0.00888470181,0.0180557947
0,0.0040785397,0.041575139,0.000762889289
0,0.0746063185,0.00639140029,1.10723077e-05
0,0.00702679411,0.0228744363,0.170847752
0,0.035718013,0.0658387503,0.0116472303
0,0.181543343,0.0319576351,0.000105871991
0,0.266313346,0.376836957,0.00276189519
0,0.193843704,0.0342442354,0.147808098
0,0.142740531,0.410860044,6.78269143e-05
1,0.099485445,0.00259394488,0.859520144
0,0.137468151,0.973880426,0.00319306061
0,0.332771848,0.0970477939,0.0313442801
0,0.247122394,0.00557556946,0.000698765875
0,0.0173639036,0.0278211495,0.180579388
0,0.277300077,0.678487204,3.36978615e-05
0,0.0563467792,0.0384270434,0.000121318252
0,0.00224931417,0.144262393,0.0281104962
0,0.541316428,0.00895198794,1.43237084e-05
0,0.127033103,0.00772063527,0.103522415
0,0.113032301,0.133169554,0.00105795544
1,0.0261888293,0.281367494,0.832851013
0,0.477342678,0.0731521477,0.00088192959
0,0.0501049147,0.0709982629,0.000535165668
0,0.0300338306,0.00432283458,0.0160341844
1,0.673062438,0.446583711,0.916894022
0,0.0332313586,0.318849499,0.0245565261
0,0.533349101,0.520125898,0.000332972512
0,0.055497022,0.0735197399,0.00583220791
0,0.20477714,0.0527556216,0.000142147104
0,0.072781478,0.0668848382,0.0123224005
0,0.0239030338,0.0636842469,0.0256740811
0,0.24117537,0.00628541054,0.0140722331
0,0.0139346639,0.00157224193,0.0691716173
0,0.0197943511,0.0527662356,0.00145501629
0,0.151739455,0.0167674391,0.00525959603
0,0.013686055,0.0224824683,0.00538489423
0,0.0103162135,0.00186196067,0.0192080948
0,0.0197356423,0.832476934,0.000446633784
0,0.0392558491,0.189808234,0.00230278363
1,0.13136061,0.117533636,0.897025967
0,0.127226719,0.0013644537,0.135293188
0,0.284671569,0.00553797908,0.0419656443
0,0.00939012437,0.0100874818,0.00466832064
0,0.0219565461,0.0100530502,0.00449370916
0,0.135833617,0.00370093743,0.00672461028
0,0.151858986,0.00331310228,0.0431070618
0,0.0531805079,0.00376665816,0.0711329896
1,0.145452402,0.843767215,0.0594283331
0,0.0783895072,0.371594996,0.950819395
0,0.0470764605,0.0125422611,0.0131226643
0,0.0505757278,0.0756523938,0.0064214644
0,0.0112291629,0.0139708389,0.0148226068
0,0.127570996,0.493396243,0.216021316
0,0.0672351742,0.0154541761,0.00242182543
0,0.0213887786,0.000114204066,0.00230331332
0,0.669170969,0.000466864951,0.00147035052
0,0.0128256929,0.00813305423,0.0033232519
1,0.215095331,0.631736021,0.814408801
0,0.0102688626,0.0235569843,0.0188998252
0,0.610718078,0.00196966435,0.011105362
1,0.0861066584,0.0339394966,0.0993536617
0,0.440580213,0.077839575,0.00787480433
0,0.0419996947,0.00335358675,0.0130185428
0,0.101930532,0.00667166718,0.00165462546
0,0.641878105,0.0134362307,0.0741268254
0,0.00907646612,0.0351937147,0.00263662934
1,0.240366384,0.851156753,0.981010219
0,0.30005349,0.015489251,0.0569021999
0,0.0188521482,0.0263778224,0.000858463835
0,0.135015845,0.197153185,0.00402897474
0,0.069573806,0.0171768314,0.0102240218
1,0.0348293639,0.580557718,0.978489053
0,0.0421766225,0.0112623162,0.01148016
0,0.0799720087,0.345895426,0.85325305
0,0.01040121,0.00517894071,0.0028852373
0,0.300490705,0.0686118861,0.00933346128
0,0.0663568106,0.00238869007,0.000560308664
0,0.162491606,0.0105055518,0.259506475
1,0.088773395,0.71209669,0.665952079
1,0.0916627115,0.950529903,0.769460381
0,0.0524093905,0.00159728513,0.299835063
0,0.155854046,0.00925240448,0.0896880367
0,0.253398086,0.0431086442,0.0620217162
0,0.0430813771,0.406000854,0.00196465075
0,0.212595411,0.0398758078,0.0765819174
0,0.16546684,0.127612989,0.00033871717
0,0.25995297,0.108614135,0.00151597934
0,0.0252100977,0.130622631,0.162897724
0,0.0441552339,0.38261355,0.129684945
0,0.818369286,0.820226869,9.56267649e-05
0,0.03886362,0.088538356,0.0291583183
0,0.0944852258,0.00961993671,0.00681809572
0,0.05320497,0.148894993,0.0362126168
0,0.0569098324,0.167778423,0.986896285
0,0.122650892,0.00867398111,0.0286909965
0,0.00630241388,0.0073776989,0.0528134177
0,0.00792608587,0.0199460164,0.00303426443
0,0.114238944,0.00274117832,7.82560823e-05
1,0.724919359,0.419108302,0.768952012
0,0.201676154,0.0768513306,0.000168244754
0,0.0143136869,0.00457653507,0.000329785919
0,0.133244049,0.0129635714,0.028089051
0,0.371124682,0.241625849,0.0266718934
0,0.106162166,0.00939281719,0.00988801306
0,0.0243565701,0.00125268846,0.00374887367
0,0.0920344092,0.136612826,0.0297913996
0,0.277858281,0.0016207992,0.00409978089
0,0.0857805963,0.194198297,0.00109503227
0,0.025913462,0.0322256561,0.952656327
0,0.0442335871,0.555514312,0.0215152937
0,0.198386211,0.0381730992,0.0730264605
0,0.0942621569,0.131768002,0.0788811199
0,0.291466239,0.271602793,0.119911375
0,0.435978288,0.396994143,0.0178686733
0,0.225909937,0.234535501,0.245011907
0,0.414314793,0.0357991673,0.0173712676
0,0.136885659,0.0277869031,0.00430779182
0,0.0016493029,0.041741235,0.00202719846
0,0.0186069063,7.48957943e-05,0.0302937806
0,0.0198701257,0.00530797725,0.00688669848
0,0.342036849,0.124687065,0.0344588099
0,0.108850411,0.067643318,6.16962959e-05
0,0.16008882,0.00300528938,0.000983696342
0,0.105874549,0.000309835325,9.20464511e-05
0,0.0148450526,0.0824052129,0.00265896556
0,0.0970194434,0.10690479,0.132157831
0,0.0610187287,0.00618160264,0.014617022
0,0.0115585128,0.0264806699,0.131652105
0,0.414683651,0.0275628257,0.0721823125
0,0.0427831365,0.00462668004,0.020099672
0,0.138785177,0.011747673,0.00548581781
0,0.0144303651,0.0386536874,0.252391287
1,0.434891508,0.817391465,0.050356055
0,0.0147738777,0.0188734197,0.00424666753
0,0.498760028,0.00317549945,0.00148834268
1,0.00489735886,0.0457603212,0.613963771
0,0.0513963249,0.956775191,0.0220762762
0,0.210942414,0.00625647456,0.00201986726
0,0.265557809,0.0580300889,0.027877114
0,0.0175955552,9.84413446e-05,0.000742068791
0,0.272333542,0.130430491,0.0288654175
0,0.874364267,0.00306214389,0.00058765971
0,0.0138061963,0.0163262382,0.00520856784
0,0.205037575,0.0230241303,0.000114648766
0,0.05605766,0.0154399455,0.00543937983
0,0.128908556,0.000632519481,0.0431789639
0,0.101661893,0.0025990972,0.16849148
0,0.222255732,0.0949445998,0.0533441698
0,0.123422929,0.00640403887,0.000453550357
0,0.183852702,0.0527613304,0.00535848552
0,0.44101905,0.163273775,0.138279682
0,0.111890524,0.0661897622,7.3810482e-05
0,0.0319385374,0.0373869118,2.33309109e-05
0,0.0213822218,0.124041876,0.0159140733
0,0.0221141548,0.000735063822,0.000816102487
0,0.108743082,0.0624490754,0.0124390874
0,0.0528528041,0.0138391975,0.000373214109
1,0.126064766,0.991407738,0.0446680497
0,0.41475173,0.0367109594,0.00989206977
0,0.0304330751,0.00626051779,0.0016747409
0,0.258887011,0.00211472289,0.0894408353
0,0.0135078925,0.342074269,0.00367829883
0,0.249229687,0.0226603823,0.000251448898
0,0.128891652,0.030048191,0.0278209407
1,0.457246867,0.745128933,0.306113904
0,0.232307093,0.271913081,0.000107113782
0,0.0407621195,0.00359993027,0.762652692
0,0.141758682,0.0380405966,0.10754211
0,0.0956512257,0.00139650137,0.0342984718
1,0.0939530639,0.88529543,0.161410754
0,0.0498297529,0.0243657536,0.0504039442
0,0.0458494296,0.576234887,0.0284882144
0,0.184715102,0.0668292733,0.0277308798
0,0.0117142865,0.036896623,0.019156944
0,0.0911533759,0.00552520792,0.000133248102
0,0.1569525,0.00472211759,0.00495538188
0,0.0989101364,0.017727192,0.00155920296
0,0.0253419894,0.00527397961,0.532106491
0,0.0166290139,0.0417457782,0.00950036945
0,0.102048447,0.130949958,0.00201593641
0,0.0538475286,0.0315422163,0.00855655541
0,0.139527446,0.0253496139,0.00105071725
0,0.0374689123,0.00291757997,0.0130235483
0,0.108975368,0.0104114963,0.000774893308
0,0.0622941156,0.162726666,0.00626532281
0,0.172681431,0.00494707492,0.656926379
0,0.0788079973,0.123171724,0.00133681586
0,0.0351484066,0.000267113186,0.0289647203
0,0.305383891,0.283907831,0.0100894189
0,0.34079055,0.165450334,0.0583300669
0,0.0474077705,0.00969457042,0.000666966481
0,0.0961037418,0.0530696883,0.00208302059
0,0.0676983459,0.144962561,0.00184432631
0,0.157598989,0.0447096372,0.023686032
0,0.115285432,0.0590532494,0.00136088843
0,0.0592477039,0.754833675,7.44935656e-05
1,0.0559524734,0.111472351,0.505708559
0,0.315789379,0.00148700283,0.046668019
0,0.0360561061,0.0905446468,0.00176688982
0,0.125069129,0.055546888,0.0214002023
0,0.0790312848,0.00636601539,0.00631492861
0,0.129026828,0.00787139494,0.0174802065
0,0.0978830144,0.0262555346,0.0153223263
0,0.0103591986,0.00143298365,0.0701432364
1,0.0290977935,0.73321543,0.00665962423
0,0.355532886,0.00034992984,0.000245411932
0,0.0121724559,0.0404143252,0.00634384819
0,0.0701848256,0.0162139186,0.103033844
0,0.0221542743,0.270939896,0.907709704
0,0.158603701,0.0147167851,0.000724153423
0,0.177309662,0.232954835,0.241719372
0,0.0541889867,0.00142924493,6.12822256e-05
0,0.0260240318,0.0286440584,0.00911812927
0,0.00948042992,0.273662694,0.0123219736
0,0.724812852,0.00246586259,0.00119850682
0,0.142821311,0.229156983,0.0472741715
0,0.127983386,0.0723144261,6.72240602e-05
0,0.0964239754,0.00481840239,5.26611853e-05
1,0.0383413117,0.903875274,0.476824081
0,0.277685079,0.0274504054,0.000603999385
0,0.104005961,0.00133371539,0.0191765009
0,0.112637818,0.0583475476,0.0144338932
1,0.728304313,0.726421969,0.781694796
0,0.159794626,0.470786674,0.662078609
0,0.113009019,0.731520646,0.0120459778
0,0.654946064,0.165687342,8.80379746e-05
0,0.0640270717,0.0673801033,0.116109218
0,0.129155698,0.0026481431,0.000726428986
1,0.019924669,0.899333366,0.577982219
0,0.140615484,0.00196546696,0.00556451603
0,0.157098574,0.0778106069,0.0171595709
0,0.0370370497,0.000691863479,0.0103263413
0,0.0353055451,0.0519390937,0.000184454509
0,0.0440492825,0.0254889409,0.00794601054
0,0.00360674172,0.070467481,0.0595219727
0,0.0346886631,0.00112603768,0.0418441744
0,0.238373299,0.00629138726,0.000109118821
0,0.0997132271,0.112857721,9.84088356e-06
0,0.030759399,0.0624972909,8.60401855e-06
0,0.0807494037,0.24274352,0.0308089728
1,0.450284299,0.580777458,0.332034908
0,0.165785826,0.00988964631,0.000797610032
0,0.00228646781,0.249742658,0.00021318866
0,0.00517087171,0.0800188313,4.06512939e-05
0,0.0713103705,0.00106765839,0.000501709728
1,0.051495638,0.661530908,0.946217392
0,0.00616782376,0.0114721621,0.000561380983
0,0.0595188613,0.00358585416,0.000956052944
0,0.33760034,0.0202260937,0.00689016526
0,0.0430017076,0.363212319,0.0246195804
0,0.0264826981,0.290853231,0.00440595473
0,0.22183956,0.0537940554,0.0372249229
0,0.0133799274,0.011340753,0.000176605557
0,0.488423346,0.0421567676,0.00029374778
0,0.127151668,0.000368997728,0.00751432781
0,0.587325785,0.395989839,0.0110957342
0,0.0111296325,0.0114405824,0.00244988331
0,0.297966214,0.0979069194,0.0833308042
0,0.523389978,0.0863450582,4.82928339e-05
0,0.266396785,0.681730548,0.409012559
0,0.0348288097,0.0366170691,0.000651787086
0,0.616181011,0.0364825582,0.0433666161
0,0.0958625851,0.049622773,0.00354113017
0,0.127212634,0.560966696,0.000248407684
0,0.0119418015,0.173867589,0.00668225219
0,0.0613302131,0.000577621344,0.000846131247
0,0.225815019,0.00512877886,0.104386317
0,0.16041044,0.614953989,0.0620014852
0,0.0258332222,0.141819856,0.00278054534
1,0.868546681,0.346501678,0.689426403
0,0.431828798,0.0539086951,0.18167644
0,0.107260323,0.0504319115,0.046333398
0,0.039743464,0.132395561,0.00570970574
0,0.0137158335,0.0646509134,0.0200973554
0,0.0903303989,0.0486020284,0.113014315
0,0.02948316,0.0678184999,0.00826965105
0,0.218999505,0.000366015095,0.0191814036
0,0.161425641,0.0496526674,0.0858524184
0,0.0169679916,0.098404337,0.0182377637
0,0.196828408,0.00260137253,0.0794977239
0,0.313697485,0.00184044079,0.616780411
0,0.135914989,0.0395605924,0.0210082392
0,0.040601741,0.0389287206,0.0299686374
1,0.717398636,0.634817696,0.83853905
0,0.157621138,0.00452538991,0.000841916345
0,0.237572739,0.0166982611,0.00156306939
0,0.264712481,0.0212329481,0.0223477555
0,0.0635792531,0.0224923626,0.000250716413
0,0.0191726688,0.00854296041,0.00328572589
0,0.325592412,0.047158016,0.007062095
1,0.143740729,0.569477091,0.306141501
0,0.0224671476,0.0105867223,0.0381911468
0,0.0869423158,0.100134866,0.714456043
0,0.138769509,0.621558068,0.14123847
0,0.108771813,0.0217989079,0.0201351876
0,0.141050291,0.0179381771,0.0175562465
0,0.117196992,0.0326535501,0.00467944856
0,0.0692433877,0.0418225772,0.17432165
0,0.00262513399,0.157874595,0.01099791
0,0.0639913873,0.307742117,0.0511804974
0,0.0363192033,0.00109043579,0.00036173072
0,0.0105844469,0.000960439988,0.0018835502
0,0.439141819,0.0100309497,0.0405845489
0,0.414609854,0.612134228,0.0002354583
0,0.0788781583,0.11560419,0.0862034814
0,0.00923771384,0.0112508419,0.00697967536
0,0.0809701178,0.437329221,0.00151667501
0,0.248491455,0.0303094292,0.00436178778
0,0.226085368,0.132572669,2.13096573e-05
0,0.00956063754,0.0230115526,0.00101123419
0,0.164851185,0.0174942924,0.0681799667
0,0.0487776605,0.00387414426,0.00362008772
0,0.027687875,8.87515215e-05,5.84430565e-05
0,0.0477952621,0.00260124657,0.00381201346
0,0.0597331179,0.180890232,0.0138206388
0,0.0527573925,0.0449177806,0.252542477
1,0.10763015,0.828886982,0.0355911048
0,0.0670472635,0.0123598903,0.0365748918
0,0.315961891,0.0105103687,0.0377058434
0,0.0491412876,0.345263976,0.000484574721
0,0.220010925,0.240760441,0.0391465697
0,0.0567389274,0.00376901903,0.226528578
0,0.341595301,0.0041321752,0.554021236
0,0.0377446684,0.0797763968,0.00668944201
1,0.418024027,0.943174037,0.359949935
0,0.224378494,0.0126851703,0.000135099639
0,0.250528095,0.00109588189,0.0278427824
0,0.177644891,0.0006784998,0.000934838672
0,0.0749971812,0.0960614444,0.16273216
0,0.138272063,0.113571386,0.00764669152
0,0.754411422,0.733652268,0.176069814
0,0.187894771,0.73627421,0.00016378501
0,0.144563398,0.0356785756,0.0157695832
0,0.126209032,0.000878180857,0.00101262752
0,0.0769269784,0.189971775,0.0148101537
0,0.002989051,0.0653728332,0.00443149855
0,0.218420137,0.00756267597,0.00106602761
0,0.103839172,0.0278739186,0.00242720335
0,0.163943284,0.0169905014,0.000654702022
0,0.103369645,0.00945558374,0.197257723
0,0.379894042,0.341490896,0.0775319826
0,0.00682223638,0.256552602,0.00347156442
0,0.460379627,0.0455740949,0.000141396883
0,0.133871736,0.0056891404,0.000205147731
0,0.0902092717,0.0218533665,5.1022206e-06
0,0.130922942,0.0274624278,0.000906972357
0,0.704558138,0.000603109814,0.000107339973
1,0.104233169,0.851021951,0.881583499
0,0.422937399,0.000400257564,0.00157967016
0,0.0478955528,0.0424870777,0.0427179142
0,0.126858243,0.0406748814,0.00648639143
0,0.23392492,0.00341497647,0.0186196784
0,0.0553311792,0.160416795,0.000207095198
0,0.0433970951,0.0699157476,0.0167394905
0,0.00237961761,0.28694591,0.118161563
0,0.0852665289,0.0227086236,0.00155598219
0,0.130357468,0.00585147142,4.51607341e-05
0,0.0165034024,0.102910499,0.104824308
0,0.00342095593,0.0164325198,0.00388016113
0,0.0158125431,0.0228141244,0.0170937826
0,0.0283938948,0.0799722978,0.000464991465
0,0.174534392,0.0161957332,0.180941541
0,0.175476976,0.000167883303,0.258212356
0,0.0416744858,0.0123496715,0.0428161521
0,0.0108393381,0.00214187588,1.9503917e-05
0,0.024875319,0.0190207018,9.42054226e-05
0,0.0220618193,0.00180154297,0.0614840146
0,0.262309639,0.0106284446,0.0367354675
0,0.107657509,0.0701076704,3.82815443e-05
0,0.175426053,0.0984095656,0.0122545489
0,0.140403196,0.00700933222,0.208838298
0,0.336787779,0.0996673966,0.00108249069
0,0.257354589,0.00445147261,0.000777300795
0,0.03539939,0.091599903,0.00425363676
0,0.065691776,0.00661476252,0.00497609812
1,0.473966674,0.958033379,0.891431103
0,0.654929917,0.0701981613,0.000315957189
0,0.0369107472,0.0742564901,0.0023018021
0,0.046409049,0.00300501367,0.00391940757
0,0.119410285,0.0131554165,0.0557771657
0,0.00701510559,0.0522950814,0.0279848305
0,0.121519897,0.0478306844,0.00188991599
0,0.0728560355,0.935453228,0.000168159311
0,0.50843828,0.000551769401,0.00202495181
0,0.0364106662,0.000499995339,0.00224976578
0,0.0360355509,0.0203334459,0.00191841567
0,0.269843385,0.0396054215,0.00477870854
1,0.416504972,0.697392391,0.417744369
0,0.0268021065,0.0134065928,0.0206321734
0,0.114490761,0.124695805,0.00532189517
1,0.16153228,0.934040434,0.751158692
0,0.0261205754,0.0078342145,0.000214857674
0,0.00981819868,0.0438388601,0.250925542
0,0.209360169,0.00865431464,0.0254013422
0,0.378662148,0.0863423869,0.0048659459
0,0.617215099,0.083058931,0.000137843486
0,0.0228131366,0.0459655305,6.4190655e-05
0,0.0114166431,0.481018984,0.270022323
0,0.0860744053,2.24197267e-05,5.16318237e-05
0,0.197727469,0.00994892506,0.0276664472
0,0.0716779871,0.101225593,0.00352309024
0,0.0648824026,0.0112230296,0.0530895299
0,0.210256949,0.0905365893,0.00270721997
0,0.184888366,0.0032789872,0.0130770704
0,0.0704191885,0.0454404275,0.00365721672
0,0.269488731,0.0216463055,0.151061195
0,0.0304150243,0.359893891,0.0690156278
0,0.0495468407,0.120431468,0.088754496
0,0.326275368,0.187273101,0.0155511987
0,0.0161128338,0.607489554,0.0286301228
0,0.177844106,0.411438108,0.00139285379
0,0.409366582,0.000506985848,0.191707482
0,0.185320619,0.0394849513,0.00662780957
0,0.0261705307,0.210617973,0.00648262721
0,0.00220959873,0.000916317087,0.00109656157
0,0.417505148,0.00798064794,0.00524209931
0,0.0293616714,0.023782662,0.0915376228
0,0.180699398,0.00648717278,0.00449714185
0,0.0599373509,0.240890527,0.00243017568
0,0.619945686,0.228050755,0.308872753
0,0.0132212558,0.0729575581,0.0625948381
0,0.202984475,0.0076486092,0.0132561379
0,0.140559454,0.157794179,0.0104264413
0,0.0865833586,0.406252312,0.00701029772
0,0.00585431796,0.00984779488,0.00185615327
0,0.00543178195,0.0259992729,3.60042979e-05
0,0.0132927635,0.112895692,0.0123665155
0,0.0760384223,0.00749753261,0.0323441286
0,0.0381541065,0.00328279498,0.533354922
0,0.124772749,0.0820693024,0.000789266289
0,0.0657426751,0.0130797501,0.0158535452
0,0.0752624483,0.00312143557,0.0176483464
1,0.18506547,0.0340731048,0.998357529
0,0.00980339836,0.0301925038,0.000181106305
0,0.15467296,0.000169136103,0.00156673767
0,0.0153624863,0.00102341174,0.0924435403
0,0.440854595,0.0995352394,9.23228925e-05
0,0.0186013095,0.011037394,0.841756704
0,0.00967679802,0.122942649,0.000440587329
0,0.270442707,0.551202087,0.00721439172
0,0.0920593772,0.455520715,0.0667005022
0,0.18106464,0.0337102273,0.000179259663
0,0.133335598,0.0588069949,0.00245765749
0,0.731986003,0.0197836549,0.0120945167
0,0.0273972823,0.877962371,0.864923652
0,0.0742904103,0.724356152,0.00205726267
0,0.283409964,0.0406971067,0.00468632279
1,0.0438349099,0.102922085,0.0357402689
1,0.130542631,0.997927086,0.633235418
0,0.116295257,0.298086589,0.000457040399
0,0.0207277275,0.0384468079,0.221963883
0,0.00946053062,0.170119545,0.0109801325
0,0.023560794,0.000914485197,0.0671187667
0,0.0642074503,0.00269851364,0.0789185593
0,0.0875663049,0.125708951,0.175551418
1,0.0057608017,0.01879657,0.58400358
1,0.315837387,0.0669770131,0.82292114
0,0.109902375,0.00296385976,0.00440251987
0,0.816626777,0.0350142698,0.0334539547
0,0.431460598,0.0181695061,0.214276253
0,0.193192034,0.00104781589,0.00717112947
0,0.0265588416,0.0486231279,0.0123567879
0,0.628077342,0.250281477,0.00145365839
0,0.0322758638,0.136167582,0.00131778019
0,0.0152247752,0.0132149801,0.00107149635
1,0.0354179415,0.484980174,0.856323589
0,0.0570122664,0.000648768516,0.0145221381
1,0.229509329,0.890870897,0.154334509
0,0.168866959,0.00683710221,0.249484731
0,0.0628560185,0.00163517735,0.000599575666
0,0.215600394,0.0156112679,0.00126599116
0,0.0303179704,0.219144787,0.00565722533
0,0.0270453663,0.0316433413,0.00108848266
0,0.152397398,0.00410052963,0.00485227778
0,0.0394406823,0.0066743197,0.000275685912
0,0.192305288,0.522365609,0.00344656281
0,0.592950207,0.75619417,0.00768747577
0,0.0571157933,0.0379308154,0.000752913013
0,0.18871608,0.129418124,0.00017086833
0,0.0164056195,0.0616513027,0.0039121893
0,0.349151649,0.00187487126,0.250015873
0,0.0413118455,0.00341097909,0.0326815746
0,0.0679048755,0.0185099043,0.00545095187
0,0.103823577,0.0123055495,0.015100815
0,0.109066369,0.217137491,0.000990463401
0,0.342889195,0.029546969,0.72985308
0,0.107164964,0.00754767294,0.00449531622
0,0.136841091,0.00509747155,0.629664557
0,0.320571277,0.0223121889,0.0331418412
0,0.0912292548,0.0213239642,0.00198534757
0,0.0504601019,0.0198568905,0.466369278
0,0.048419345,0.0245876073,0.0395290739
0,0.0239839766,0.199027567,0.000992701001
0,0.0062526014,0.761823132,0.0127489949
0,0.38295047,0.0368558752,0.00012973695
0,0.031010956,0.111546403,0.00167274348
0,0.0221489996,0.00817514782,3.79417663e-05
0,0.474083816,0.00496717291,0.000681097411
0,0.0452673459,0.168786837,0.00441121384
0,0.176719787,0.0855737213,0.000402823645
0,0.040793036,0.753098324,0.00102076632
0,0.0593157815,0.00290104201,0.00138887304
0,0.101832065,0.00743300738,0.00323226687
0,0.133549094,0.000160207239,0.000207903145
0,0.0411992852,0.171921037,0.327199746
0,0.131958159,0.0302186783,0.031977779
0,0.040753597,0.037309433,0.00629894303
0,0.0943315201,0.0579847361,0.013596203
0,0.151669511,0.081044106,0.000761709807
0,0.0263099096,0.657678602,0.000111868793
1,0.0740245703,0.981050341,0.903196512
0,0.204892681,0.0196937428,0.11878869
0,0.778847309,0.0151347003,0.145787379
0,0.307488508,0.625470062,0.0402613855
0,0.0214762645,0.00434091494,0.277387009
0,0.758432657,0.0375368476,0.068721784
1,0.583846285,0.994565327,0.99868414
0,0.108820401,0.0295291308,0.14441427
0,0.0345798654,0.000713626366,0.00632313704
0,0.167018472,0.0268423016,0.29115971
0,0.444199217,0.0186360563,0.166041265
0,0.109473656,0.00855128838,0.319610382
0,0.0125606367,0.00309154568,0.00583510457
0,0.421509039,0.238328428,0.0529395227
0,0.375322339,0.128429559,0.145268195
0,0.0633832449,0.00474494628,0.00213563205
0,0.288077836,0.00666369235,3.95569517e-06
0,0.018204812,0.00543958185,0.291062222
0,0.017693016,0.000480987889,0.0224100227
0,0.0138547515,0.0544861314,0.0026356623
0,0.391507425,0.0622220221,0.0024133197
0,0.0186828145,0.136343637,0.00410604166
0,0.0751250794,0.00679434569,0.00278132982
0,0.0440284879,0.00711126476,0.136942302
1,0.107513528,0.0561395189,0.779704462
0,0.129648358,0.0106653948,0.0262986668
0,0.00918983708,0.114868841,0.00163957717
0,0.476058003,0.051547284,0.120896678
0,0.051997207,0.268582534,0.0653474145
0,0.0445111058,0.0618465763,0.000356452163
0,0.00320171284,0.108810895,0.000914859417
0,0.0157631722,0.00717534133,0.005048994
0,0.0466382056,5.87179151e-05,0.00690826545
0,0.00517788338,0.00323861183,0.0513488769
0,0.0398041026,0.0903399258,0.0254620141
0,0.0103454616,0.00524971335,0.0330539001
0,0.0251862015,0.0371895551,0.626345252
0,0.0212699024,0.133849075,0.00107136689
0,0.29251176,0.0143403163,0.156639337
0,0.00645815565,0.0458708557,0.00274277025
0,0.0181020236,0.313391609,3.58591623e-05
0,0.00663498164,0.121774391,0.082160781
0,0.00446393432,0.00692919724,0.011360024
0,0.175223688,0.00356585492,0.001529794
0,0.00772788139,0.00343478782,0.0256677408
0,0.113577109,0.0688408906,0.000163379057
0,0.0399487889,0.00283893306,0.296283014
0,0.0530859758,0.254310587,0.0519782226
0,0.0839160977,0.0517773555,0.569410797
0,0.0599238093,0.029846876,0.143029129
0,0.187123995,0.120816513,0.000961022107
0,0.0831334118,0.0223013747,0.0429818709
0,0.0500370831,0.180691773,0.010018425
0,0.0571391981,0.0301461796,0.002389254
0,0.111495811,0.0294252677,0.0104518958
0,0.0798834921,0.285193155,0.00346675045
0,0.00428479694,0.0135458546,0.0308827267
0,0.177898823,0.00396887278,0.0081448048
0,0.115691145,0.00623739857,0.00903948789
0,0.158606414,0.0614324307,0.0121393044
0,0.1810135,0.0161834678,0.000850185875
0,0.208322812,0.0266531219,0.0112284745
0,0.018218886,0.00362445448,0.0553175451
0,0.160501167,0.0151134941,0.612523943
0,0.0592079758,0.0263726751,0.000278058606
1,0.724901155,0.107468796,0.125447354
0,0.00340473295,0.0236331963,4.47138032e-05
0,0.23837152,0.0423365016,0.0012777887
0,0.181018421,0.00207007712,0.0955720353
0,0.0607703821,0.0255561148,0.185107156
0,0.102514988,0.0365644251,0.0855427214
0,0.0704542654,0.0973076752,0.0182881463
0,0.402209236,0.000380129376,7.38666646e-05
0,0.209008709,0.227467242,0.0379988514
0,0.00832874724,0.035774151,0.00757346769
0,0.0634573708,0.255934612,0.00299164757
0,0.00886538047,0.740007429,0.122556089
0,0.0946021993,0.243778155,0.000266567586
0,0.0153353472,0.0579378162,0.000977364684
0,0.954146512,0.0086523601,0.618014689
0,0.107803602,0.3242219,0.198896194
0,0.196012713,0.315295043,0.301654164
0,0.0103079608,0.389483903,0.00112459514
0,0.0803649001,0.0790822105,0.0130055873
0,0.0630153689,0.0579847749,0.0173304118
0,0.592572593,0.0533904108,0.00208305462
0,0.0758064706,0.0332439861,0.000637610988
0,0.0020981771,0.029831393,0.0337329432
0,0.138041553,0.00932687302,0.000444857773
0,0.348432868,0.0204017199,0.195485393
0,0.00575264861,0.0431390649,0.00063790719
0,0.0226437529,0.0506261309,0.000852089484
0,0.0215824758,0.0612700809,0.000868770315
0,0.0168751552,0.000597519698,0.161603532
0,0.161288275,0.00792208918,0.136950346
0,0.127616314,0.0454750358,0.0381824747
0,0.0120085162,0.167249859,0.00232618429
1,0.381569413,0.290710495,0.171767306
0,0.0263558877,0.0954565385,0.338256261
0,0.0242546144,0.106940259,0.200293
0,0.0871738489,0.29350582,0.0592403169
0,0.0043709301,0.00878607324,0.108891323
0,0.478270731,0.00243638561,0.0125632639
0,0.00410780464,6.46183682e-05,0.0118749028
0,0.061959512,0.019418054,0.00733674745
0,0.0147442924,0.01735923,0.0071883899
0,0.0431142455,0.104996468,0.0370231438
0,0.415869571,0.00361639069,0.00675271634
0,0.063305685,0.0163986205,0.167589537
0,0.100370955,0.00107231219,0.0901040842
0,0.152387045,0.000805250418,0.0123083996
0,0.42550432,0.0326950059,0.0115866086
0,0.0160837085,0.396356809,0.000612194374
0,0.243815887,0.0519896406,0.0152539662
0,0.198153769,0.463632128,2.21287247e-05
0,0.0455798759,0.165381237,0.000406564099
0,0.0591607599,0.0830321866,0.851457398
0,0.13916267,0.123522186,0.00109774016
0,0.303906902,0.000770916504,0.579493327
0,0.0160653881,0.109280401,0.0248230814
0,0.00736058444,0.140352373,0.000350903294
0,0.382076475,0.000200535935,0.00303528844
1,0.169160095,0.479749736,0.978065822
0,0.670832366,0.0030323493,0.260727105
0,0.0397899737,0.531400276,0.00106301195
0,0.0395180582,0.00988580702,0.00232582355
0,0.0675786632,0.00133039813,0.00587946327
0,0.0203045086,0.0612467082,0.0197708654
0,0.0440396711,0.0251563282,0.000323259763
0,0.151539445,0.01700525,0.0846238514
0,0.583379738,0.000956334727,0.000510171009
0,0.153711542,0.0503754652,0.0124238518
0,0.0178299454,0.0050487571,0.0776744571
0,0.0498283992,0.00492280521,0.0346415151
1,0.0498334476,0.808766238,0.169721143
0,0.0138118888,0.00541076911,0.541723019
0,0.0234265574,0.0926677474,0.475542873
0,0.241456872,0.0198140186,0.00525929257
0,0.0096957189,0.0620055136,0.00499128516
0,0.488642733,0.240484231,0.120882384
0,0.118435348,0.0110377679,0.0277949605
0,0.152027069,0.128655774,0.000915163774
0,0.0167602049,0.000662872953,0.00205414022
0,0.149568009,0.00472749444,0.0625603873
0,0.133506934,0.00136230816,0.00390693727
0,0.084065142,0.0122850858,0.0151140042
0,0.200437168,0.00125647766,0.0895945987
0,0.0402201672,0.000448380908,0.0591604456
0,0.361469794,0.713232029,0.0566579293
0,0.0113210341,0.140933303,0.000121805071
0,0.0423824546,0.00147427707,0.0689434596
0,0.342603303,0.214981607,0.144934284
0,0.114815176,0.0108143633,0.159880357
0,0.0850219109,0.101755016,0.190203937
0,0.136021003,0.0109406492,0.0206727983
0,0.134072378,0.00286047545,0.0542471389
0,0.0765105058,0.0233446914,0.00438122742
0,0.160108244,0.784367936,0.00587878528
1,0.614608619,0.470514907,0.913047268
1,0.456579427,0.33683574,0.03963121
0,0.174966518,0.0107078374,1.47970835e-05
0,0.0173124799,0.365134096,0.0155053115
0,0.01581315,0.34801666,0.0886656694
0,0.064168344,0.887572399,0.00832085727
0,0.733876187,0.0128931386,0.0308633106
0,0.0322671836,0.109568357,0.000266352613
0,0.0636908425,0.0232124063,0.0455163777
0,0.0357358873,0.0418913486,0.0175007507
0,0.0336532302,0.902713325,0.47525344
0,0.794674877,0.000961214202,0.00397762715
0,0.0151616636,0.0775262274,0.00257904612
1,0.544470647,0.469870789,0.807280021
0,0.342358487,0.000831640985,0.993102816
0,0.0233954451,0.257264035,0.000290187834
0,0.0632110823,0.00142166254,0.00469093549
0,0.281605464,0.0432028105,0.130181991
0,0.0224167571,0.0130040646,0.00498623475
0,0.0772387265,0.015158626,0.0930574663
0,0.0162456549,0.111057082,0.135727487
0,0.602179827,0.0495641397,0.000736675858
0,0.0791418207,0.358788407,5.38802591e-05
0,0.398582405,0.174071161,0.0324035229
0,0.0551159638,0.038970347,0.0254045295
0,0.30396032,0.179319067,0.112424873
0,0.650953217,0.0304346995,0.0897036433
0,0.137125991,0.00246299554,0.00294842008
0,0.0863610872,0.00650650213,0.00571439356
0,0.182715257,0.137697801,0.377477731
0,0.0229650393,0.0383288808,0.00129668695
0,0.0446713185,0.058279072,0.382210047
1,0.13494534,0.496737133,0.084470138
0,0.204735187,0.0193911393,0.0408352871
0,0.0537373102,0.0140476682,0.00071185609
0,0.0037581819,0.0101505423,0.036041453
0,0.0239735186,0.0521974281,0.0497187324
0,0.0868488366,0.00539720011,0.0295950822
0,0.0157973956,0.00244049403,0.0249094694
0,0.0365923886,0.591250833,0.230472699
0,0.438876315,0.00116520477,0.0372679658
0,0.0175908932,0.0181412047,0.0239485944
0,0.153756477,0.0121853326,0.0157229288
0,0.00774988763,0.0428946747,0.0381917003
1,0.0943805642,0.450719995,0.0576881406
0,0.368271128,0.332834886,0.257275455
0,0.776055768,0.161335801,0.5223531
0,0.527745925,0.0306398986,0.0336357456
0,0.318794387,0.00149571383,0.000242608308
0,0.024511258,0.00220460811,0.00349227596
0,0.182262864,0.503687547,0.634658185
1,0.115365475,0.917166653,0.0281619749
0,0.661289847,0.0104328765,0.0270993008
0,0.180124445,0.00406497951,0.196876307
0,0.0134805237,0.0144936247,0.00940110183
0,0.112542272,0.00554761216,0.0226901701
0,0.1626491,0.0251670457,0.222949445
0,0.041967449,0.00880596559,0.00585806044
0,0.0165926299,0.0424873966,0.0277436649
0,0.0117159245,0.0223422747,0.00476631196
0,0.149334623,0.0162087718,0.00325598934
0,0.381937252,0.0262250567,0.0174386435
0,0.248125999,0.0700225467,0.042172121
0,0.190180561,0.119606438,0.000446852455
0,0.20699055,0.00280442738,4.71593386e-05
0,0.230673845,0.00189270299,0.0693591299
0,0.239940059,0.105911864,0.000385957487
0,0.10453401,0.00591315434,0.00471432345
0,0.20945822,0.0752168526,0.00235709991
0,0.0064833929,0.01992976,0.00146337321
0,0.120883941,0.0537799004,0.000876587071
0,0.0444569486,0.0988015845,0.0196431269
0,0.510183759,0.0019725574,0.000683501012
0,0.0142144677,0.00791331097,0.00896329356
0,0.252157044,0.0061279724,6.38103033e-05
0,0.0363267662,0.0933538295,0.0007153389
0,0.103202091,0.0418909055,0.00790279249
0,0.187683434,0.0388032636,0.00105743664
0,0.0215014915,0.0039334653,0.00438608507
0,0.0199322848,0.0294232236,0.000804920708
0,0.257717588,0.4128094,0.558945987
0,0.626130384,0.0296357421,0.00866212691
0,0.0213539069,0.488500096,0.000819992938
0,0.355053174,0.0206173005,0.0018568349
0,0.0252376282,0.0733027203,4.91084165e-05
0,0.0574848696,0.00315973922,0.009386768
0,0.16018298,0.0539329982,0.000262463822
0,0.133348835,0.00880791948,0.086811931
0,0.0938520857,0.000224565064,0.000392900225
0,0.0841725103,0.0266523334,0.00339444697
0,0.0226299599,0.402285827,0.000135340808
1,0.25781892,0.0597664036,0.968019245
0,0.0527946995,0.0140584308,0.00228320607
1,0.0690943379,0.654549834,0.263858178
0,0.377750814,0.00182815622,0.00447947261
0,0.0618952848,0.30774483,0.0212873038
0,0.010700704,0.000391892258,0.00713264541
0,0.0869258911,0.0655455552,0.000234278895
1,0.0707870003,0.858254659,0.0580450088
0,0.165735086,0.0287160743,0.000637265709
0,0.113431797,0.933579898,0.00247966918
0,0.0365377097,0.0732029128,0.0183447516
0,0.024236178,0.00638490588,0.00243628412
0,0.00805175061,0.0636663922,0.0022570664
0,0.131346037,0.139683301,0.0028203404
0,0.127853069,0.00602804935,0.00345913484
1,0.0239195537,0.921484053,0.658193884
0,0.123971674,0.0586162149,0.00580843494
0,0.103521636,0.293170736,0.00202254055
0,0.012815704,0.0217574276,0.00115520193
0,0.145233923,0.308215123,0.00154053421
0,0.138644558,0.000324613592,0.482501387
0,0.0176314615,0.0210400315,4.0130566e-05
0,0.125530166,0.00109653573,0.000490241155
0,0.0769323783,0.00883719393,0.708368755
0,0.00888720093,0.101455899,0.732278101
0,0.0894184905,0.122977637,0.128604707
0,0.0394368642,0.00770584167,0.00201121463
0,0.869519075,0.0363763811,0.00716557749
0,0.41252059,0.00225987086,0.0100686225
0,0.11051282,0.810478822,0.00162202758
0,0.0620198153,0.0826466276,0.0788178779
0,0.0222650538,0.00356033756,0.0437862772
0,0.31672898,0.0479653862,0.0194990216
0,0.269752681,0.246423825,0.179511789
0,0.0621732508,0.00168395976,0.0922191617
0,0.0205570589,0.0106246563,0.000167894019
0,0.13200323,0.0146874831,0.00918811514
0,0.0415473021,0.403306203,0.000154946013
0,0.0825519002,0.006134361,0.040700042
0,0.205733606,0.0968314185,0.522523236
0,0.0156954997,0.50690007,0.000253449236
0,0.0180564045,0.0189067601,0.000434783806
0,0.0391873568,0.16425028,0.0220283088
0,0.112643423,0.0109310637,0.0388920322
0,0.112073993,0.0148894471,0.00500690636
0,0.55809636,0.0329742716,0.0393971552
0,0.0581738338,0.20167621,0.00377560109
0,0.312264093,0.0997925572,0.0162201523
0,0.0230843782,0.0556625481,0.0059573481
1,0.103926006,0.974976087,0.986755561
0,0.439100597,0.144509995,0.00140636842
0,0.17658406,0.0270118634,0.00182118128
0,0.218961828,0.0333539896,0.00512503108
0,0.0860239162,0.0918192593,0.0132038956
0,0.0882842952,0.0574210286,0.0164944776
0,0.0385686048,0.0550750671,0.187950228
1,0.592108011,0.929979733,0.991223403
0,0.360219676,0.00594698008,0.000121688098
0,0.101431347,0.0007799464,0.257985033
0,0.0466184614,0.198558182,0.202879086
0,0.00298703946,0.0196710165,0.00657940812
0,0.0675331891,0.765381663,0.0013297282
0,0.813827217,0.00205752905,0.00104090147
0,0.174859424,0.310080498,0.000682725228
0,0.608659409,0.0554174596,0.399111254
0,0.0134597489,0.10580932,0.00144417499
0,0.0327183943,0.352822592,0.00265790142
0,0.548168251,0.0270548602,0.00801919514
0,0.282504937,0.338473747,0.0846540569
0,0.109817734,0.00226067634,0.00540106561
0,0.0888952659,0.059581956,0.502896587
0,0.0901483939,0.0182103713,0.306731668
0,0.0398269985,0.0478923867,0.0108389482
0,0.137467102,0.0365175663,0.00025830102
0,0.0427729582,0.0651213989,0.00427931544
0,0.0225627924,0.174595155,0.000421137475
1,0.381503588,0.147434064,0.375598049
0,0.0632488228,0.0220531829,0.28786203
0,0.0360414699,0.0437254205,0.0271694669
0,0.280531208,0.00672198078,0.00028909081
1,0.11544856,0.14967417,0.705319375
0,0.424099622,0.00351076446,0.000422978148
0,0.147037618,0.0572531306,0.0135608379
0,0.20405338,0.0248340631,4.52960889e-05
0,0.185873264,0.00420833741,0.45270294
1,0.0176450081,0.377699144,0.314741775
0,0.058923304,0.00555864531,0.515299245
0,0.0713111329,0.221036735,0.00702063078
0,0.136392378,0.255835548,0.0090266656
0,0.0594659578,0.0740716573,0.00435775088
0,0.0436652867,0.208600294,0.00496973895
0,0.119037487,0.0451075582,0.156391711
0,0.0144999982,0.00419255678,0.0214442227
0,0.017637459,0.211966892,0.00782576592
0,0.255402708,0.00823736947,0.000469905187
0,0.424835006,0.00443188834,0.0983264373
0,0.0527966016,0.172270354,0.0109205536
1,0.0421410121,0.961271186,0.872697787
0,0.473540293,0.16553865,0.0015527413
0,0.0424292731,0.0157834376,0.00461232382
0,0.360098009,0.0271903772,0.00128676646
0,0.128343465,0.0961577895,0.00921037682
0,0.78264783,0.00492721994,0.0666490278
0,0.0427649002,0.0560367085,0.145009478
1,0.432860042,0.741999157,0.950984002
0,0.0770715615,0.269295003,0.0027712817
0,0.206584775,0.000591389088,0.0178266258
"""]
if __name__ == "__main__":
    main()
