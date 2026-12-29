"""可靠性图与分箱样本量  /  Reliability and support   ·   reliability_hist
检查预测概率校准程度和每箱样本数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_reliability_hist.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   mineral   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   thermal   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   fusion   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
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
        "palette": "mineral",
        "rows": 620,
        "cols": 4,
        "seed": 393131121,
    },
    {
        "name": "正例约两成",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "thermal",
        "rows": 900,
        "cols": 4,
        "seed": 241690059,
    },
    {
        "name": "稀有正例",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "fusion",
        "rows": 1080,
        "cols": 4,
        "seed": 2036389213,
    },
]
KEY = "reliability_hist"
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
    figsize=(8.45, 5.85),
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
1,0.882522984,0.57437964,0.876467982
1,0.771811253,0.983185458,0.866667207
0,0.438868884,0.125861322,0.0591216888
1,0.924379661,0.715775834,0.995481718
0,0.103414613,0.113070536,0.00622209272
1,0.976801208,0.489201771,0.855476153
0,0.188378149,0.684337665,0.351086872
0,0.133758417,0.0682017677,0.0362498019
1,0.706896768,0.804178338,0.961777556
1,0.751819655,0.79984978,0.130159244
0,0.466089465,0.218739703,0.113175797
0,0.480358526,0.0302761846,0.031628434
1,0.455027927,0.537908576,0.891382639
0,0.363790985,0.412049372,0.02327668
0,0.530127928,0.0644430911,0.013305167
1,0.765984515,0.957260366,0.920961844
0,0.835084641,0.268579427,0.61218968
0,0.849242893,0.350895954,0.0128072146
0,0.126631771,0.551001293,0.0330737091
1,0.959621321,0.679619821,0.915823452
0,0.652161982,0.379339449,0.0517791772
0,0.765431241,0.0420386546,0.0251776919
1,0.430924375,0.827722553,0.928767705
1,0.568184316,0.878442242,0.9697009
1,0.776089044,0.916278351,0.929903375
1,0.649612232,0.780245715,0.985246897
1,0.566233729,0.948312357,0.847800525
0,0.417461178,0.00504023884,0.0697075905
1,0.931033512,0.887912083,0.998871981
1,0.986534157,0.848775022,0.986720109
0,0.0495871192,0.00122507994,0.000823635352
0,0.16258588,0.296656676,0.056061358
1,0.387975976,0.182557501,0.877844567
0,0.0311021806,0.835160834,0.0481060144
0,0.710905192,0.0182128803,0.10881015
0,0.622097027,0.373196312,0.471909843
1,0.809053748,0.524572581,0.615414264
1,0.880292126,0.846646152,0.826045226
1,0.881092321,0.961886519,0.733666679
0,0.118222935,0.259769284,0.000723720653
0,0.504411282,0.102423196,0.0453211532
1,0.401274921,0.989111415,0.892761035
0,0.128986979,0.153175655,0.0788928766
0,0.724805431,0.00591537439,0.0412401889
1,0.959347575,0.716274241,0.989045086
0,0.0994537009,0.0410976197,0.0126172678
1,0.376195911,0.539758553,0.966666346
0,0.571475059,0.53832157,0.225546228
0,0.829121922,0.0205388345,0.455037838
0,0.220011728,0.0533690117,0.0650051448
1,0.980860694,0.556326078,0.953617197
0,0.611054853,0.175886806,0.117451891
1,0.475117813,0.948258678,0.903221917
1,0.839220218,0.887997142,0.910235398
0,0.0948581097,0.015414496,0.00363406687
0,0.546554586,0.336402504,0.0236803186
0,0.728247721,0.579711981,0.0695408099
1,0.897764115,0.944888419,0.630003426
0,0.516942081,0.813582055,0.02027676
0,0.283893269,0.447746429,0.0459688076
0,0.0656085001,0.11891839,0.00371825189
0,0.158228519,0.164522971,0.00869795065
1,0.165025693,0.449851248,0.986012162
1,0.735022276,0.837624568,0.975733889
1,0.491938145,0.964105869,0.393199535
0,0.170543032,0.543461174,0.0331239591
0,0.0327549615,0.214752196,0.351407261
1,0.870722396,0.995319406,0.920925161
1,0.916636673,0.92631683,0.583173676
1,0.779963782,0.990644859,0.99767434
0,0.123360109,0.288236215,0.0475202111
0,0.188746372,0.748716697,0.00472905346
0,0.239995322,0.746468878,0.233533671
1,0.305656695,0.399926877,0.993823988
1,0.513698958,0.843708789,0.839794294
0,0.0666673339,0.196477026,0.0147356235
0,0.544916649,0.377996039,0.39717685
1,0.841198434,0.942943577,0.893171263
1,0.756725366,0.997122195,0.956201514
1,0.748450963,0.971604367,0.988923563
0,0.982585618,0.125694659,0.00162709211
1,0.666021003,0.72620618,0.983601932
1,0.687357881,0.69945459,0.980301734
0,0.143536343,0.15344495,0.610197244
1,0.616823656,0.943373589,0.986217598
0,0.605943378,0.194574987,0.01403738
1,0.339996671,0.633189513,0.849040737
1,0.321928608,0.59328989,0.48734893
0,0.303352071,0.11965424,0.0882667228
0,0.208384337,0.453363277,0.882571903
0,0.112554742,0.0155030092,0.00543217336
0,0.361247094,0.00905316856,0.0251624148
0,0.203408343,0.160482345,0.644771742
1,0.679106687,0.342214388,0.982599539
1,0.301940147,0.826498436,0.58693272
1,0.791428447,0.994629287,0.990844853
1,0.756483877,0.914756159,0.995528455
0,0.311718695,0.0097229367,0.00261367522
0,0.197099261,0.00502293346,0.0578709442
1,0.260597941,0.628665415,0.962431307
0,0.491403666,0.00557951644,0.497762751
0,0.0888871702,0.00133932324,0.171181336
1,0.208138228,0.925793802,0.97449232
1,0.386255967,0.181661817,0.807095372
0,0.807947365,0.381706345,0.0909477796
1,0.876886967,0.287387079,0.997432123
1,0.639722858,0.566886138,0.736106261
1,0.651703043,0.865287693,0.998883923
1,0.169062773,0.876693555,0.294940964
1,0.359090582,0.927165064,0.940467596
0,0.160317103,0.0321516139,0.0032407953
0,0.415707523,0.0127162754,0.0303067875
1,0.875413036,0.765914156,0.9694582
1,0.749066325,0.887667629,0.997114803
1,0.535429328,0.819551535,0.97891966
1,0.827690661,0.54645157,0.996888863
0,0.501804527,0.174391107,0.0029922649
0,0.788912668,0.194211471,0.363575271
0,0.968937943,0.980849971,0.0017605775
1,0.785038921,0.962120262,0.961544046
0,0.205847853,0.241600327,0.284007574
0,0.924132638,0.0224782602,0.00656208158
0,0.393510063,0.472869297,0.0168899717
0,0.0669060241,0.16028056,0.323418983
0,0.0435371439,0.274808614,0.0236422004
0,0.848899332,0.667935092,0.071467827
1,0.0797158992,0.350630849,0.917459341
0,0.212076691,0.194521431,0.971031002
0,0.0199497689,0.44781441,0.954093221
0,0.67126397,0.0320292918,0.128951864
0,0.418895286,0.00758233943,0.695559894
0,0.653400531,0.109262889,0.00138993778
1,0.836192194,0.192733008,0.850042323
0,0.788880998,0.849330678,0.0717562024
0,0.0660421585,0.0132587113,0.118424304
1,0.90413466,0.960054332,0.474284828
0,0.612641076,0.622901702,0.0586243571
1,0.762965892,0.85858234,0.965699213
0,0.0509250684,0.102437568,0.0187714393
1,0.82817517,0.720779879,0.685517126
0,0.718936933,0.378236161,0.000245823501
0,0.488351288,0.789004483,0.0574763224
1,0.847501981,0.955566153,0.789717746
0,0.107562869,0.385031117,0.0126185715
1,0.533758815,0.514074512,0.873904497
1,0.264642087,0.978251585,0.984512406
1,0.77149045,0.774111594,0.971502773
0,0.0880011784,0.823336264,0.338581029
1,0.839755319,0.95352782,0.984877994
1,0.515888053,0.904042438,0.981902355
1,0.191172198,0.475343586,0.97875075
0,0.538399148,0.0416455129,0.00374884663
0,0.330961154,0.00634914022,0.0158732203
0,0.677046853,0.037824183,0.482706157
1,0.866145434,0.953078283,0.984803466
0,0.35598615,0.0161483722,0.0451310649
1,0.714490459,0.891551585,0.999653337
0,0.509567229,0.0640623796,0.0304525411
1,0.665769229,0.922268551,0.969438835
1,0.835927201,0.792547511,0.414136883
0,0.309569855,0.0373458596,0.119020271
1,0.42087126,0.271420431,0.560960071
0,0.0493082155,0.248236412,0.00338211218
0,0.834757359,0.163820678,0.0773541024
1,0.762767782,0.635659193,0.417003604
0,0.37935893,0.0711763557,0.0184056073
0,0.0153144206,0.0371580967,0.0302216515
0,0.223705983,0.0249600762,0.0138181673
1,0.652076619,0.741556954,0.990380863
1,0.24312929,0.961625262,0.857921035
1,0.193445667,0.98987673,0.976707647
1,0.215626753,0.770622905,0.556227926
0,0.313858787,0.0654402014,0.0457287295
0,0.19891781,0.0488376452,0.380030612
1,0.52861341,0.969400157,0.981900423
1,0.819061624,0.497572714,0.178650639
0,0.16090657,0.00162082846,0.146584493
0,0.299035323,0.0579932794,0.00577502076
1,0.571838849,0.755678947,0.619524598
1,0.542005929,0.201906189,0.966333052
1,0.813261251,0.999115371,0.977847446
0,0.238231233,0.29876735,0.016431511
1,0.855732188,0.317363073,0.940506603
0,0.501345727,0.917493707,0.0125262317
1,0.921841739,0.867881166,0.977391798
1,0.896525352,0.956773482,0.970310569
0,0.213151533,0.0886691725,0.471680832
0,0.177182317,0.10069014,0.180167757
0,0.720833539,0.0336341487,0.00232524245
0,0.363999631,0.413753596,0.0253610572
0,0.158462139,0.0457755616,0.199007044
1,0.5685393,0.981406013,0.996509458
1,0.881574397,0.731323292,0.991119437
0,0.550988842,0.421003246,0.0345648322
0,0.606366037,0.1626984,0.0106714237
1,0.909699796,0.905532359,0.992583574
1,0.89216355,0.867244617,0.934467098
0,0.0619316304,0.521763234,0.000331090169
1,0.837479846,0.731595089,0.987512136
0,0.539888634,0.0378797956,0.199057562
0,0.0715332933,0.178855299,0.0495997356
1,0.931924335,0.647899291,0.851925638
1,0.0723566442,0.846833145,0.993584137
1,0.862551518,0.938970632,0.853027405
0,0.310604236,0.071313876,0.0603973639
1,0.163733542,0.919526229,0.657069548
0,0.12963284,0.0279684265,0.202674062
1,0.27036111,0.965198902,0.951827473
1,0.716391563,0.900807277,0.890616014
0,0.363439136,0.619150836,0.473256856
1,0.280713418,0.865863896,0.954921779
0,0.0899617559,0.0438067025,0.0576848607
1,0.895893213,0.564643501,0.95193001
1,0.869302215,0.90562927,0.907199135
0,0.347920944,0.563725384,0.537358117
0,0.0999666174,0.690814395,0.587161689
1,0.532968246,0.784187121,0.91329267
0,0.310971592,0.187946417,0.00717475493
1,0.973050629,0.822441204,0.992247778
1,0.773310692,0.96009021,0.975843652
0,0.805997819,0.786355301,0.360292302
0,0.476038072,0.298582365,0.0212171741
1,0.730688718,0.931461442,0.961500382
1,0.807386233,0.712410802,0.982500913
1,0.716575583,0.970291068,0.997435662
0,0.308425154,0.0303251391,0.30360383
1,0.794632598,0.482985301,0.699974768
0,0.413450562,0.450271693,0.0158536746
1,0.445082796,0.546807321,0.539609813
1,0.88749564,0.0883714955,0.999793512
0,0.237459995,0.233154481,0.135194355
1,0.887022793,0.78429869,0.949352594
1,0.529294843,0.603214135,0.984143731
0,0.0901110738,0.136010019,0.101738866
1,0.219909217,0.841555188,0.992630589
1,0.945211525,0.243259437,0.99605414
0,0.212602973,0.330973369,0.454763401
0,0.413159488,0.629824416,0.05765312
1,0.59108959,0.823586777,0.75768332
1,0.388046335,0.911932963,0.911461429
1,0.835854406,0.795002481,0.979736276
1,0.87938614,0.858046197,0.998191681
0,0.472016935,0.121901951,0.0958717785
1,0.811603808,0.932751701,0.838662971
1,0.388262064,0.92572358,0.0545098172
1,0.501318684,0.616472883,0.984786685
1,0.433638787,0.849754548,0.888830043
1,0.740366868,0.907451852,0.9876079
1,0.231575254,0.742875778,0.993286851
0,0.264749348,0.0900137025,0.603538524
1,0.837623962,0.872134805,0.995275786
0,0.289754842,0.576626515,0.0493783155
1,0.127281457,0.730026978,0.965391213
1,0.673841685,0.896747534,0.888871878
1,0.787144392,0.707038246,0.99407942
1,0.622198768,0.695813489,0.962835826
0,0.508358352,0.105318721,0.0116875291
0,0.632539641,0.0370160072,0.181874644
1,0.730722207,0.986836015,0.996498905
1,0.817050654,0.607401648,0.895527269
1,0.748809665,0.928310987,0.990474351
1,0.170137005,0.757224182,0.998028325
0,0.238143488,0.0295768126,0.521973673
1,0.941999259,0.400482836,0.987140383
1,0.635706374,0.872646852,0.99864804
0,0.380202319,0.259376232,0.2088145
0,0.225450153,0.0411704129,0.630245002
0,0.346114034,0.627329337,0.126100699
1,0.648022685,0.168117547,0.927867846
1,0.918084015,0.940800027,0.900651633
1,0.686419023,0.998479603,0.912665812
0,0.112477934,0.112904509,0.57807903
1,0.385080906,0.965104986,0.761569678
1,0.93761413,0.798580129,0.966850542
0,0.0961884476,0.365938069,0.138955127
1,0.775429664,0.229901467,0.955613715
1,0.472630705,0.40767295,0.0359998278
0,0.780384758,0.00663012991,0.0401146364
1,0.56344366,0.958788739,0.983703507
0,0.636864188,0.259356886,0.0182696224
0,0.413356022,0.104832178,0.143222566
1,0.835119792,0.808863929,0.749724823
1,0.928138159,0.802274701,0.979943536
0,0.128890706,0.0481242289,0.0422300059
0,0.842511524,0.116413197,0.241850745
1,0.698528368,0.966955681,0.989743377
1,0.813836087,0.612806449,0.881035599
0,0.937045112,0.0556390546,0.230840452
1,0.956895388,0.515348917,0.969645932
1,0.800843049,0.854246122,0.999894758
0,0.0966831589,0.428542288,0.196455692
0,0.220774846,0.384880175,0.0477924607
0,0.104856612,0.0295696985,5.89167344e-05
1,0.737556986,0.991631706,0.946973676
1,0.887623522,0.616127482,0.927211155
0,0.144511347,0.25160579,0.0122210929
1,0.0953570543,0.947100004,0.937301539
1,0.840016949,0.608780176,0.976313109
1,0.827349242,0.742952372,0.982543037
0,0.762731802,0.0423495432,0.0200481163
1,0.892736509,0.78077828,0.929255463
0,0.0683435772,0.0747306215,0.142496543
1,0.43772503,0.421320735,0.972067089
0,0.124153153,0.106872462,0.213770334
1,0.98686024,0.21191666,0.980405001
0,0.402125705,0.0553446578,0.00301438336
0,0.539292633,0.079035426,0.0129730409
1,0.520831248,0.563656091,0.815633814
0,0.239982078,0.0757166386,0.0583078088
1,0.710813101,0.81428002,0.947992065
1,0.565190862,0.0857995087,0.513176108
0,0.558661402,0.0251348977,0.733630467
1,0.891411868,0.250509803,0.75281718
0,0.139724829,0.342623026,0.517714675
1,0.470758217,0.80986616,0.776981633
0,0.0655986976,0.322540804,0.0541456514
1,0.843150658,0.526617806,0.992050933
0,0.222394484,0.14072724,0.00669574784
1,0.763733523,0.889259881,0.229394422
0,0.758725286,0.0466853336,0.050315001
1,0.826806577,0.992195239,0.728545223
0,0.363368385,0.0489342074,0.125317262
0,0.141263536,0.108570117,0.0500724839
1,0.980744257,0.951109767,0.864064019
1,0.948785683,0.864936396,0.955713814
1,0.395288414,0.987635419,0.998251748
1,0.65570543,0.918426403,0.998101924
0,0.869591896,0.047561711,0.187499182
0,0.211573814,0.078417795,0.326444902
1,0.515150925,0.345778938,0.990666786
1,0.643423218,0.968760156,0.954267027
0,0.615344974,0.771759802,0.124321056
1,0.101103553,0.59964343,0.999460784
0,0.509461552,0.0775451465,0.234623773
1,0.355801332,0.912278109,0.694828103
1,0.67420087,0.818429554,0.275607398
0,0.292116535,0.202177257,0.00448079746
1,0.71190608,0.718882542,0.999968728
1,0.954556625,0.443458545,0.998143253
0,0.395698727,0.0708742744,0.728462571
1,0.647717741,0.992690268,0.917854116
1,0.460402649,0.494509409,0.972453479
1,0.527285393,0.111686895,0.995172795
0,0.113386247,0.0763570155,0.207043153
1,0.898089796,0.883960331,0.434583133
0,0.0378805574,0.0129462102,0.0457780002
1,0.149722432,0.861529892,0.997507748
1,0.807169511,0.90141457,0.936387734
0,0.578140836,0.68167439,0.709498172
0,0.709582626,0.0326429358,0.0731303176
1,0.267222387,0.914763353,0.982172658
0,0.206025949,0.11197763,0.0608074455
0,0.408252338,0.137476385,0.250586815
1,0.404006051,0.211148834,0.98754921
0,0.246761184,0.0192671247,0.0392658815
1,0.602150882,0.967794176,0.6919116
0,0.458518376,0.0274019635,0.153093068
1,0.564567127,0.670896081,0.990634769
0,0.556797407,0.10177225,0.509422567
1,0.977994035,0.624258672,0.998432237
1,0.938207297,0.412536921,0.585816393
1,0.730954499,0.946881456,0.978240866
1,0.473842273,0.97004985,0.693839835
1,0.741389031,0.894542446,0.955053406
1,0.729227547,0.931288828,0.99879885
1,0.697432345,0.834568031,0.871265674
1,0.93366401,0.599251525,0.602716254
1,0.709094078,0.294341802,0.221480781
1,0.326439575,0.893990781,0.74956565
1,0.35942191,0.970014062,0.845431292
1,0.339345907,0.538156529,0.963482926
0,0.404951445,0.237099196,0.463069794
1,0.850367113,0.858776418,0.791449719
0,0.173352464,0.0188955981,0.0130425763
0,0.447990447,0.402870033,0.233937428
1,0.252487134,0.965456137,0.968840144
0,0.0496135699,0.430299136,0.0031668945
0,0.752078459,0.879748365,0.00642090849
1,0.94530163,0.748859421,0.991255542
0,0.479839459,0.0171708878,0.0296658776
1,0.730767199,0.647650529,0.332280724
0,0.613334588,0.00346664552,0.0432364209
1,0.783296797,0.174594243,0.830695137
0,0.463602398,0.00394559843,0.0059067594
1,0.822399721,0.909609553,0.805140631
1,0.384034154,0.93162773,0.998002587
1,0.548534206,0.877703771,0.937436407
0,0.123219936,0.0159516326,0.00913349865
0,0.724067346,0.236151657,0.0234913658
0,0.248107144,0.254239134,0.494363403
0,0.557839231,0.080797238,0.232865728
0,0.111024328,0.0200625651,0.379690466
0,0.240552431,0.0735839648,0.30958033
0,0.78395625,0.00586986883,0.142589079
0,0.131497342,0.00870942754,0.00160853412
1,0.948534101,0.965015805,0.995367
0,0.52622863,0.16703913,0.000697987595
1,0.863841256,0.193847319,0.828804136
0,0.537478722,0.106302633,0.0116820272
0,0.511239407,0.402195611,0.0116456767
0,0.211822191,0.389237542,0.00623339987
0,0.627849396,0.145594869,0.470883918
0,0.703762084,0.13434863,0.086224092
1,0.388688098,0.253557888,0.720641987
1,0.604256832,0.915684052,0.99647536
0,0.710433165,0.0645890998,0.00418983817
1,0.824167192,0.972944539,0.816806081
1,0.325220886,0.883315872,0.904942251
0,0.173678443,0.050839488,0.350652191
0,0.202276632,0.33065194,0.392983125
1,0.550896828,0.970285927,0.993563529
0,0.283261134,0.083207122,0.384758394
1,0.384414586,0.981528145,0.897362005
0,0.320184739,0.168547898,0.00430433212
1,0.828737986,0.982246249,0.358663963
0,0.275026111,0.2749981,0.0044502298
1,0.728130092,0.80948569,0.2903025
0,0.073527639,0.111194046,0.00849430927
1,0.931033986,0.973101888,0.980060687
0,0.172731724,0.0113951511,0.0177985545
1,0.3780886,0.830275035,0.580451818
1,0.722846596,0.945664426,0.99958639
1,0.67427272,0.871380024,0.988466231
1,0.602958776,0.233784625,0.99972417
0,0.136935219,0.17663506,0.00882968257
1,0.835767084,0.289917045,0.996767881
1,0.416891006,0.93334701,0.988735454
1,0.421026004,0.818405997,0.99926954
1,0.377035737,0.720187849,0.175638531
1,0.412620699,0.359729189,0.965199557
1,0.713207672,0.780505331,0.645839314
1,0.427258688,0.0636400052,0.982034279
0,0.213216919,0.518146617,0.00132667393
1,0.540055126,0.992985847,0.803714662
1,0.378887879,0.973935279,0.992454099
0,0.0354372902,0.0217737258,0.0391719887
0,0.791543465,0.13034223,0.031840843
1,0.717883398,0.551344245,0.959922777
0,0.191292947,0.108016609,0.0147791078
0,0.286860833,0.0260684445,0.144588142
1,0.455248895,0.786374423,0.844850773
0,0.546095277,0.375543221,0.00531962546
0,0.545164152,0.00593839945,0.0833052988
1,0.887925185,0.475054584,0.88449638
0,0.165683824,0.221567158,0.14958222
0,0.620568028,0.287593653,0.25976974
1,0.269453757,0.933327383,0.993604269
1,0.656755886,0.877959782,0.977933568
1,0.506014605,0.913707256,0.850990811
0,0.0849827843,0.0640906456,0.0111537395
0,0.248028179,0.0139925149,0.0106389938
0,0.239712375,0.330250359,0.465624843
1,0.78023992,0.462349254,0.999982966
1,0.734875413,0.678158326,0.897468034
1,0.745946008,0.981360804,0.989614906
0,0.47725943,0.522823457,0.0054165502
1,0.881264825,0.435638359,0.992536986
1,0.29304861,0.718507281,0.857951893
1,0.934598788,0.89875188,0.450865215
0,0.179168015,0.0748011246,0.0135100948
1,0.500513745,0.351990054,0.983806611
1,0.427574058,0.867704534,0.873820397
1,0.515000597,0.508250225,0.984044306
1,0.404135873,0.621456144,0.938473424
0,0.455893438,0.131045439,0.00091431896
1,0.939511583,0.930022905,0.991604086
0,0.207020336,0.178438553,0.0259769286
0,0.620985235,0.223293505,0.0726034239
0,0.560312444,0.100663209,0.0113138966
1,0.14913547,0.775304154,0.701072215
1,0.318110724,0.864778096,0.993831519
0,0.214505548,0.0174290344,0.0852264984
1,0.847476543,0.883940716,0.636501252
1,0.434641051,0.957022891,0.473430041
0,0.581693169,0.0375649859,0.101534716
1,0.596611378,0.624902859,0.977653709
1,0.702478159,0.879264714,0.252615795
0,0.180671509,0.0389753113,0.164664714
1,0.855350947,0.91604436,0.964995835
1,0.838724568,0.603424689,0.981686214
0,0.433601041,0.368577576,0.0145421417
1,0.753256012,0.732470727,0.8734557
0,0.099027763,0.0980342816,0.0461245731
1,0.231154858,0.696713843,0.569102352
0,0.505515959,0.0594910629,0.200446925
1,0.659707195,0.72309777,0.995819958
1,0.112117133,0.143255495,0.966837489
0,0.172786124,0.847156715,0.284277373
0,0.625486035,0.32797777,0.0359769745
1,0.416305102,0.843852055,0.951240645
1,0.758786476,0.671633731,0.359300027
0,0.382449883,0.166845426,0.00119434404
1,0.694410336,0.793276213,0.780395713
0,0.0725244147,0.09722578,0.534143918
0,0.329532967,0.896147128,0.00339005239
1,0.598533645,0.817096916,0.994773791
1,0.888575117,0.158233893,0.960508553
1,0.32382213,0.900086867,0.944168783
0,0.166858657,0.161997354,0.336963639
0,0.162512727,0.0318579036,0.077306378
1,0.718259078,0.595087139,0.997333816
0,0.227471366,0.345401517,0.00331985116
0,0.384258381,0.0652531108,0.149860401
0,0.601328222,0.171062874,0.0877853725
0,0.157993279,0.394969409,0.00544418805
0,0.0606505707,0.063169475,0.492398212
0,0.497639724,0.179876852,0.00590193681
0,0.198816098,0.1827958,0.0200537487
1,0.842568846,0.949204296,0.675906988
1,0.891102274,0.980100806,0.998514676
0,0.626972756,0.013187732,0.00406333229
0,0.685009626,0.142975379,0.0245723488
0,0.446623015,0.487332963,0.00671613469
0,0.180758105,0.0480661247,0.211655041
0,0.0896976811,0.71226974,0.174450092
1,0.857829225,0.273719867,0.417446686
1,0.868382075,0.57733231,0.94374681
0,0.421564879,0.828943545,0.290787591
0,0.683778445,0.861159328,0.225310754
0,0.0741333705,0.0384907294,0.00643513782
1,0.0254713499,0.988813195,0.646063186
1,0.691311051,0.721273097,0.9764142
1,0.773778299,0.626548829,0.0471096327
0,0.28063485,0.655429775,0.00892185383
0,0.451498323,0.215054715,0.295216014
0,0.176938843,0.669280426,0.031385578
0,0.609866112,0.0115593406,0.00509861049
0,0.636658125,0.16011707,0.0211021559
0,0.437521642,0.0389496714,0.000897091045
0,0.335096909,0.311931404,0.10836561
0,0.753263398,0.0325044644,0.0397874139
0,0.738246949,0.0810124378,0.000932767247
0,0.590535094,0.905702673,0.0211300753
0,0.274982981,0.0410844695,0.750654317
0,0.595970371,0.350867892,0.00706895343
1,0.640521959,0.940969805,0.999686632
1,0.723885651,0.618170222,0.951954691
1,0.556343105,0.955772852,0.999425684
1,0.840405425,0.95111585,0.550580134
0,0.702529522,0.278958212,0.133821891
1,0.415390471,0.422901102,0.995173868
1,0.971279737,0.733908878,0.590964227
0,0.62141771,0.00997100581,0.0077110139
0,0.683481752,0.00602090291,0.280658795
1,0.862315156,0.881239222,0.990341473
1,0.385884857,0.422438833,0.905492224
1,0.988232251,0.205346122,0.936578254
0,0.349551572,0.515968285,0.0796005957
0,0.37065513,0.185240245,0.223199121
1,0.42988757,0.80996764,0.960903992
0,0.662295406,0.534364973,0.408436705
1,0.640567889,0.786752317,0.75838786
1,0.452702594,0.806911344,0.995528363
0,0.580312834,0.109112358,0.120978127
1,0.876863977,0.8374894,0.954990915
1,0.622227066,0.414257295,0.998060903
0,0.386967271,0.464467872,0.00471450362
1,0.706626026,0.656688341,0.983853157
0,0.346422097,0.0262908558,0.0105968741
0,0.61180076,0.159834734,0.0307004173
0,0.308038602,0.658349911,0.00319567658
0,0.547997951,0.0422817837,0.00969753871
1,0.674669378,0.869139851,0.999595156
0,0.439621218,0.0998294684,0.0807093432
0,0.373944543,0.00844532788,0.00531391566
1,0.872784439,0.546429713,0.842325377
1,0.879537061,0.823819177,0.991201549
1,0.229731242,0.8924724,0.194625147
1,0.480210921,0.962399464,0.783305947
1,0.731237944,0.57801509,0.7583277
1,0.74007208,0.825472518,0.935668457
0,0.237559868,0.0963377696,0.00467168335
1,0.628096799,0.841299704,0.99860262
1,0.874712843,0.815067714,0.916754414
1,0.573008125,0.557278305,0.0487259666
0,0.139142217,0.431800351,0.0592620512
1,0.212016531,0.990882566,0.781898682
1,0.659029074,0.922572988,0.975417409
1,0.24427413,0.0634440127,0.888239309
0,0.750296536,0.15936178,0.0020517015
1,0.682473037,0.215449509,0.720054665
1,0.613430018,0.265271455,0.984627255
0,0.0692159825,0.620429942,0.0279683534
0,0.110157907,0.0621968007,0.00780424222
1,0.673059276,0.613146813,0.51908067
0,0.141125887,0.0295448815,0.0642291225
1,0.957334079,0.522075917,0.998123237
1,0.815282455,0.882224653,0.959637512
0,0.589840694,0.215802448,0.87794235
1,0.0881968132,0.967760855,0.635133416
0,0.76134056,0.131859075,0.0547205492
1,0.772210964,0.839004442,0.114533523
1,0.559511219,0.375597867,0.996469882
1,0.546228246,0.944584323,0.994721227
0,0.0687354142,0.242376839,0.026369906
0,0.137105085,0.0170723903,0.00348581389
1,0.759231932,0.748867292,0.552448315
0,0.588243243,0.219681976,0.0597096012
1,0.755581776,0.612300409,0.832859164
0,0.528676747,0.629855262,0.308550316
0,0.118789092,0.0763988879,0.885148771
1,0.0686527133,0.84372918,0.969718315
0,0.162591585,0.0907584821,0.00286966829
0,0.420168955,0.119618342,0.00496616996
1,0.780933377,0.942303158,0.966302547
1,0.631094196,0.913214906,0.744918118
1,0.295471622,0.681393609,0.984707467
1,0.331745832,0.864286358,0.997291995
0,0.0997257213,0.203269307,0.0208414632
1,0.634372868,0.673456078,0.997655377
0,0.115106705,0.0163531397,0.00471629171
1,0.869793788,0.889134392,0.726517102
0,0.757913822,0.0274832035,0.233166032
1,0.550929938,0.305154408,0.839072203
1,0.5259507,0.405016486,0.99536673
1,0.771626483,0.276904236,0.919509159
0,0.151984462,0.0269441613,0.211707453
1,0.447136703,0.86767822,0.935847792
0,0.263898184,0.026735302,0.700398804
1,0.934119259,0.994603642,0.961953696
""",
"""Truth,Linear,Forest,Fusion
0,0.0839145271,0.35436442,0.000926836382
0,0.238610438,0.184394883,0.00714484123
0,0.863342178,0.132544064,0.610658351
0,0.244963949,0.0103819345,0.078525928
0,0.244965776,0.448401441,0.00963799393
0,0.257150732,0.00312059404,0.00242833986
0,0.309901192,0.024938335,0.000808254853
0,0.17371713,0.34192926,0.000887792565
1,0.738288629,0.892160719,0.932437783
0,0.063172797,0.0164190101,0.00883302973
1,0.323460335,0.284451508,0.995034187
0,0.0487921633,0.00640398006,0.941057056
0,0.0675557562,0.137551015,0.000144058961
0,0.0364479091,0.057991507,0.0233272654
1,0.798987231,0.874722453,0.919607532
1,0.376407388,0.904085178,0.961560317
0,0.0471289363,0.0467474863,0.0122321137
1,0.786626657,0.992688543,0.906658651
0,0.592148355,0.0585192524,0.000985623864
0,0.1646724,0.223227749,0.113210287
0,0.20138665,0.0291769893,0.00599942111
0,0.657117495,0.0187431123,0.176723196
0,0.687686887,0.434433974,0.255331698
1,0.287449996,0.695750051,0.30314809
1,0.836541769,0.946563579,0.966946117
0,0.33890456,0.633963876,0.0088041824
0,0.200258351,0.262318813,0.019736123
0,0.122383092,0.192645858,0.113092979
0,0.0960556314,0.00957043153,0.00814683693
1,0.0646694274,0.953282343,0.995607751
0,0.356151867,0.00805070563,0.0191873653
0,0.413507055,0.0200801603,0.0253384975
0,0.0746816788,0.0179373156,0.0240866381
0,0.0655109264,0.318634937,0.00416636606
0,0.161314814,0.0126953587,0.160644341
0,0.222515231,0.0583816172,0.0269028081
1,0.453393606,0.328935429,0.992733279
0,0.0427733577,0.594735768,0.000474381737
0,0.153934054,0.0624464234,0.0033898939
0,0.0206820255,0.00780939192,0.496478113
0,0.217535617,0.0978755757,0.00489197767
0,0.198055755,0.142385438,0.0158459765
0,0.0723091345,0.0406467339,0.000491788532
0,0.0430066284,0.211571992,0.00151427457
0,0.422166019,0.0654482653,0.00612735527
1,0.800874552,0.789302523,0.939382658
0,0.0142984234,0.577834625,0.089992675
0,0.214712874,0.12559285,0.0229186249
0,0.3902821,0.662998405,0.381648973
0,0.101424912,0.816486393,0.685500786
0,0.0210019357,0.117509321,0.217343277
0,0.0934999995,0.172667446,0.105507124
0,0.434655753,0.925818359,0.0345043377
0,0.710054901,0.0180677299,0.0771338614
0,0.158452502,0.0170677635,0.0679217787
0,0.0820492181,0.0795673694,0.0284796408
0,0.614090719,0.0891803981,0.0588648062
0,0.0449985478,0.00388343971,0.0135823259
0,0.125222643,0.125490725,0.00915288258
0,0.484406443,0.193296303,0.00607875089
0,0.217927976,0.185896897,0.088021799
0,0.0283627195,0.488019014,0.0141218265
0,0.66802048,0.0400818398,0.0104209
0,0.144270153,0.14607136,0.598025907
0,0.354676223,0.00124687219,0.0753097856
0,0.0777698609,0.0113481328,0.00109892735
0,0.208432983,0.0140886451,0.0994292272
0,0.220094668,0.00552693202,0.0160562587
0,0.0790823834,0.00651829721,0.00252381146
1,0.277303965,0.832233211,0.00832106118
1,0.564529122,0.585719349,0.987246569
0,0.227621158,0.0431803343,0.000241406373
0,0.177580498,0.0232923726,0.0119689839
0,0.162349975,0.0360517453,0.0533623283
0,0.333499291,0.0287561723,0.000282318262
0,0.0291928733,0.0645848397,0.00345758265
0,0.0515711281,0.0811381848,0.0229713993
0,0.0459119953,0.00288570507,0.00147844199
1,0.709450497,0.662061336,0.993033732
1,0.702631121,0.163790524,0.878796418
0,0.0841657351,0.367873205,0.00926334173
0,0.021725551,0.149786082,0.00388292353
1,0.822632561,0.850178491,0.990059277
0,0.144676835,0.166407535,0.0695122852
1,0.741610272,0.413241164,0.963483483
1,0.707519442,0.796168758,0.0699521978
0,0.386042489,0.00958409826,0.436610383
1,0.754685246,0.951340018,0.970016972
1,0.252309598,0.0476480163,0.811204953
0,0.0155257956,0.271495038,0.22436815
0,0.160101975,0.0971248673,0.634310924
0,0.117284988,0.00761714728,0.468878959
0,0.0240310753,0.270579881,0.0882660027
1,0.891233327,0.069718311,0.910182104
1,0.736906446,0.85229906,0.950453009
0,0.423971011,0.157711855,0.605721073
0,0.0382032303,0.0385203743,0.00549042683
0,0.0133637277,0.031046063,0.00230580248
0,0.75156815,0.0052014596,0.0797689007
1,0.640266903,0.643522466,0.873107644
0,0.289529717,0.00322199322,0.318321675
0,0.153800073,0.186592613,0.000298815544
0,0.609069049,0.023072723,0.00542499857
0,0.30832164,0.299687628,0.00055589958
0,0.419693097,0.0676725823,0.0573461057
0,0.0587797645,0.323161144,0.827240106
0,0.0674626563,0.00521306469,0.0603053857
0,0.0162897092,0.134413639,0.00307224404
0,0.565885464,0.00612066413,0.142335724
0,0.282590024,0.0762536285,0.0164569611
0,0.0751645683,0.0982311427,0.0406144192
1,0.966892649,0.966256041,0.929139479
0,0.837690223,0.119131845,0.000172698935
0,0.328070341,0.0195346913,0.0131731897
1,0.589382415,0.020470451,0.865728246
0,0.0868387589,0.236577478,0.0384743909
0,0.271951742,0.0148558657,0.00407259654
0,0.0525484748,0.169168297,0.0969328617
0,0.201720459,0.0134068073,0.0434482018
0,0.0312202982,0.00643707523,0.333669076
0,0.228744462,0.169185604,0.295560227
0,0.0492001275,0.0323775274,0.010863746
0,0.128968349,0.0228680039,0.036660412
0,0.152176981,0.0223926987,0.887194842
0,0.126178107,0.0601387466,0.0148371067
0,0.154998899,0.0254843949,0.00372197996
0,0.18340866,0.171088761,0.91443944
0,0.226553086,0.0322204798,0.230274484
0,0.142045205,0.133960971,0.000523780326
0,0.639867023,0.0129626826,0.127469927
0,0.335574431,0.0224392711,0.000174218076
0,0.233086863,0.893358,0.000855382396
0,0.0511723449,0.0335988334,0.00152191984
0,0.468821331,0.746740053,0.099042428
1,0.786034619,0.350550493,0.922232393
0,0.286731404,0.0647386122,0.0298642215
0,0.181142792,0.0175324656,0.00142347927
0,0.333265312,0.0174936739,0.91140922
1,0.736367582,0.737240998,0.787492106
0,0.254667031,0.00144800504,0.0545544605
0,0.0576837177,0.0781047455,0.0858805346
0,0.163444728,0.0347396911,0.0250268027
0,0.297567383,0.0221010929,0.0430395588
0,0.0168820652,0.18842138,0.264720893
0,0.421110747,0.416208105,0.00663012992
0,0.151264931,0.0766669253,0.0542120384
0,0.127913214,0.056868477,0.0193009748
1,0.670223354,0.594370026,0.978800595
1,0.1399246,0.731231462,0.915749925
0,0.337469435,0.0182061871,0.165312126
0,0.0864883537,0.504260386,0.117841289
1,0.878080384,0.84967633,0.0210239932
0,0.664324855,0.454307882,0.150904925
0,0.163996477,0.447391635,0.171162666
0,0.611496028,0.430903321,0.000165126094
0,0.123188964,0.00488980856,0.236393727
0,0.657027157,0.136825723,0.00484948114
0,0.111337186,0.0181097223,0.0760229086
0,0.233599799,0.0501189011,0.0401172684
1,0.667744912,0.0748759802,0.977341686
0,0.391375502,0.0211107001,0.00148275589
1,0.0435053371,0.90538119,0.0440660145
1,0.230200777,0.953168478,0.956412457
0,0.530947167,0.000132491756,0.051284929
0,0.157950666,0.000883839288,0.0104305924
0,0.248042987,0.510453248,0.0800126946
0,0.304649449,0.141597629,0.135126189
0,0.0513608948,0.281642958,0.0881038399
0,0.227408996,0.0222669963,0.642728056
1,0.70622992,0.955815344,0.994068824
0,0.674961332,0.795335056,0.00595609968
1,0.203529444,0.082869197,0.141346234
0,0.116845596,0.0509604705,0.339128605
0,0.0126052112,0.0345361923,0.00248666091
0,0.166358093,0.40204549,0.213105673
0,0.601707487,0.00311067144,0.00211587272
0,0.0723533611,0.0918252827,0.33149874
0,0.186309826,0.00767764038,0.0169635058
1,0.0912564312,0.980692096,0.834459199
0,0.356394032,0.029949848,0.236533128
0,0.0630846357,0.125146627,0.0926428602
0,0.0640504756,0.203023504,0.00123456726
0,0.785789003,0.226351613,0.0435301042
0,0.00880503728,0.311292098,0.00370807047
0,0.221228301,0.0470402162,0.0860498191
0,0.0148378662,0.0209377501,0.283839684
0,0.116808718,0.508248785,0.068790253
0,0.0962877109,0.122687291,0.0225688593
1,0.256340051,0.0950670944,0.99357849
0,0.0865153354,0.0076980837,0.0887479105
0,0.407615676,0.3231635,0.337189326
0,0.210364711,0.00406426273,0.11553704
1,0.410853872,0.567872447,0.218510594
0,0.672860888,0.0939613759,0.0726781804
0,0.0303353355,0.553280526,0.311887057
0,0.381948043,0.00617356515,0.000228389369
0,0.699169251,0.00880994179,0.00551402987
0,0.189032538,0.0397030243,0.0342507444
1,0.248619885,0.774616745,0.99723768
0,0.476557231,0.0216802576,0.00346273919
0,0.0101096741,0.0384387176,0.251477273
0,0.0299495356,0.202703267,0.104823544
0,0.0371609294,0.146434992,0.115318641
0,0.96700217,0.232568495,0.190040753
0,0.337629459,0.0830471847,0.011866598
0,0.16960846,0.0445142013,0.354098152
0,0.353969804,0.00295605497,0.625328827
0,0.615390792,0.070045335,0.0451089427
0,0.167689712,0.0420571785,0.0031101457
0,0.555535482,0.494561325,0.345304688
0,0.178611422,0.0872809386,0.0657429187
1,0.852639426,0.88935245,0.968953913
0,0.00847313267,0.854822664,0.0368678146
0,0.0202743997,0.457743106,0.00218215584
0,0.117976052,0.0216142761,0.000575580254
0,0.169357175,0.268516897,0.0010449317
1,0.906970608,0.843996191,0.188045988
0,0.0846115609,0.0101830358,0.0409108708
0,0.0540274277,0.0129036571,0.0170245951
0,0.117955114,0.026715133,0.00353698937
0,0.604656142,0.00139589293,0.00488806005
0,0.062571656,0.118338557,0.00114512549
1,0.130838059,0.456722063,0.824333256
0,0.892182318,0.112869532,0.255682422
0,0.27777135,0.545825976,0.0425359003
0,0.0160360798,0.105403957,0.0260085048
0,0.416419059,0.110477882,0.0127838209
0,0.00674028578,0.345546926,0.00999680156
0,0.346940928,0.0339069255,0.00209887408
0,0.213146061,0.0543147844,0.000505763022
0,0.0446802038,0.15720575,0.0160502403
0,0.488341092,0.0929968439,0.154832592
0,0.217678,0.135905376,0.00488210356
0,0.4167902,0.00228016061,0.0591242227
1,0.396954411,0.978491851,0.995184378
0,0.323522011,0.0347325336,0.186855822
0,0.231227737,0.701370973,0.385315854
0,0.0375350001,0.00788357302,0.000258303279
0,0.139151296,0.0334192845,0.0919790303
0,0.0387870561,0.112326682,0.00483629002
0,0.0452232127,0.0203999371,0.000629286481
0,0.526896257,0.0075311201,0.234498581
1,0.478523198,0.997404133,0.345027562
0,0.334911243,0.00871861894,0.0186833377
0,0.504367018,0.340304615,0.537067747
1,0.670571524,0.751541544,0.993646691
0,0.293068916,0.000959768922,0.019153877
1,0.113475248,0.872794641,0.808191358
0,0.125842479,0.503952459,0.0870630252
0,0.278547674,0.012212717,0.0400744432
1,0.496926578,0.79194518,0.99755275
0,0.423126469,0.0412717281,0.00674476238
0,0.167987321,0.00103759432,0.000636110088
0,0.277743895,0.776530553,0.00141107278
0,0.369835904,0.4857296,0.231362845
0,0.276452163,0.000662038368,0.0265711189
0,0.0859378522,0.00630062379,0.000454894569
1,0.150788186,0.835577973,0.302551219
0,0.0626073753,0.00119644322,0.0625055533
0,0.354722835,0.40801321,0.0563619115
0,0.337701837,0.397241759,0.362032059
0,0.314970015,0.209076647,0.00131270826
0,0.837104213,0.549749973,0.000594712312
0,0.298498656,0.414873471,0.353180295
0,0.0413167606,0.00588825541,0.0107654988
0,0.111052684,0.0481088121,0.0137360106
0,0.355715802,0.0120907773,0.326870179
0,0.0363065296,0.172634909,0.000135455961
0,0.366367238,0.5124942,0.00449286032
0,0.125690855,0.00996782854,0.0552543611
0,0.230267266,0.363618617,0.00211657306
0,0.641603117,0.0364980403,0.176764866
0,0.107957151,0.309425628,0.0639909345
0,0.101380384,0.0135189563,0.0977492866
0,0.834508022,0.0581391562,0.0502002025
1,0.160701375,0.347042687,0.995829797
1,0.451102153,0.892122406,0.492369551
0,0.0287118806,0.0155318071,0.0488187
1,0.304730432,0.493499891,0.975182839
0,0.17985909,0.640840476,0.0308046204
1,0.471131505,0.678670991,0.903293197
0,0.542729126,0.0291438279,0.00830934
0,0.0811552781,0.0465677762,6.78533538e-05
0,0.0277011901,0.375348748,0.00335340484
1,0.46930777,0.767297719,0.325372723
0,0.849405593,0.00536670823,0.000855459516
1,0.592833846,0.867948833,0.937647709
0,0.141695657,0.188986204,0.0123884552
0,0.0526786425,0.132014691,0.0260391137
1,0.251490375,0.279039977,0.997844597
0,0.0461545255,0.715507801,0.00232808434
0,0.246538948,0.101679901,0.00663044232
1,0.0220442259,0.495401064,0.753671436
0,0.0352147849,0.285595754,0.548665669
0,0.354838664,0.0544328431,0.0190471477
0,0.518620367,0.227460487,0.0103103549
1,0.791316744,0.545496656,0.999429876
0,0.5490067,0.00921087575,0.86951394
0,0.0437648517,0.0254523364,0.0530718018
0,0.0179815374,0.0386138247,0.0200385376
0,0.0621392795,0.0196817781,0.0143148108
1,0.245379638,0.845835581,0.88882258
0,0.749661978,0.262243733,0.0687924244
0,0.104706257,0.233351373,0.00458030298
0,0.105547196,0.297437187,0.00881667956
0,0.0431647766,0.0527267579,0.00121538604
0,0.18057791,0.0405641767,0.0170605888
0,0.345467159,0.0681718651,0.000574341216
0,0.793720188,0.0802740445,0.371791049
0,0.283390568,0.0862210415,0.0310530626
0,0.171905872,0.0204575941,0.000265171471
1,0.812099207,0.956913456,0.379560931
0,0.186875161,0.281788427,0.500012896
0,0.0263794012,0.153262232,0.0141072974
0,0.153835055,0.242320202,0.4053253
1,0.590394251,0.828240456,0.844938091
0,0.330928179,0.0644301941,0.177316189
0,0.190191761,0.223184574,6.8510061e-05
0,0.209442514,0.518572434,0.0311999185
0,0.530947685,0.194465458,0.0209232051
1,0.0946558527,0.775133731,0.765498391
0,0.229126628,0.115606495,0.211827042
0,0.295520958,0.0114221119,0.956760322
0,0.650686071,0.973581676,0.00239166475
1,0.744172751,0.155183301,0.970277236
0,0.0247301615,0.00355815469,0.058309338
0,0.116271989,0.025385114,0.00106572384
0,0.116319966,0.00232348746,0.034662086
0,0.0812230994,0.241774213,0.132825077
0,0.449890128,0.00873878352,0.0585231186
0,0.0609783052,0.429346149,0.877195828
0,0.678721205,0.656506771,0.921849572
1,0.384687573,0.941447823,0.998136702
0,0.288676259,0.102039433,0.0751712779
0,0.575166929,0.0998674372,0.00393593284
0,0.0168780122,0.329018818,0.185393161
0,0.226635299,0.0167340059,0.653717534
1,0.686964357,0.215120968,0.937673821
0,0.0113122727,0.384271112,0.00255971762
0,0.0123245459,0.568757116,0.245280598
0,0.543931851,0.018402457,0.0677642192
0,0.0324312341,0.0351774004,0.0183427657
0,0.213587749,0.011311666,0.0154089245
1,0.512804009,0.964294535,0.893915663
0,0.55762032,0.0195241711,0.0168589892
0,0.295770968,0.0338081327,0.00117387702
0,0.383892025,0.608387523,0.00355791589
0,0.140885644,0.116599763,0.169492638
0,0.0319941221,0.0255528976,0.00126018573
0,0.287208187,0.451755435,0.0888785251
0,0.608512956,0.00663291587,0.0739659831
1,0.591389973,0.0387616405,0.841312404
0,0.0404730581,0.00977742125,0.00162561754
0,0.366057124,0.00314056518,0.00303354766
0,0.0647688694,0.034815192,0.00481663932
0,0.0727128089,0.0688143675,0.0588496372
0,0.217004423,0.286180181,0.197375907
0,0.144048363,0.0701118036,0.983905344
0,0.0946204306,0.041470937,0.0708965581
0,0.540800572,0.552041096,0.0181965831
0,0.127199082,0.58234914,0.067704148
0,0.458028592,0.0307347672,0.00489987221
1,0.655420235,0.609220068,0.966406551
0,0.763792016,0.00642912141,0.0170523209
0,0.166878631,0.0462342889,0.0483794658
0,0.221047447,0.249619655,0.00340597118
0,0.0673459706,0.0387105782,0.00687185583
0,0.281997297,0.31867442,0.00234388457
0,0.507230441,0.00752535846,0.227353754
0,0.0354685016,0.302479077,0.00590645539
0,0.0810722662,0.0406217554,0.0226819894
1,0.668662823,0.936280477,0.766580654
0,0.117748906,0.533247598,0.173100599
0,0.0452501023,0.0822355059,0.000632056935
1,0.63875747,0.539032655,0.987203994
1,0.408022606,0.416528129,0.262237405
0,0.0178676103,0.289118472,0.116488252
0,0.156978822,0.16000431,0.269469309
0,0.250856452,0.0314919556,0.166828056
0,0.189705429,0.534384156,0.0580419205
0,0.415298238,0.0474035895,0.000894251688
0,0.277955771,0.020031916,0.018611367
0,0.197001852,0.237899276,0.000735944942
0,0.0279496725,0.0285287084,0.000161329995
0,0.104093899,0.0670849976,0.000558592456
1,0.145453134,0.919691498,0.962079046
1,0.387130968,0.745387331,0.969268487
0,0.00662627469,0.0598616192,0.358979803
0,0.339976338,0.0217315337,0.00368560681
1,0.37645427,0.894607929,0.24506403
0,0.256853131,0.675104839,0.00190517507
0,0.68768214,0.0727613314,0.209108081
0,0.138352372,0.00235158184,0.0822919348
0,0.295741571,0.000393221165,0.00746430874
0,0.019228726,0.463932007,0.00930308873
0,0.0332414449,0.430504406,0.0223824194
0,0.432166517,0.640874296,0.0474521533
1,0.158729038,0.532420244,0.985485895
0,0.114082117,0.00631980381,0.0017230668
0,0.188100101,0.177206523,0.00339439016
0,0.242578076,0.00642792781,0.0482155118
0,0.383993828,0.329770283,0.00927556672
0,0.131708466,0.162080536,0.0303284128
0,0.592436755,0.0363820094,0.133315208
1,0.221455644,0.350687733,0.0970645088
0,0.649994072,0.0171822235,0.0616227147
0,0.453852871,0.537841529,0.00595408015
1,0.184307649,0.286242853,0.993763972
1,0.93091046,0.775104852,0.935515141
0,0.10920379,0.303043251,6.58036495e-05
1,0.470864185,0.737050616,0.931609844
1,0.873017024,0.815074546,0.987233089
0,0.450597675,0.269708892,0.150509004
0,0.24476144,0.626504896,0.508038361
1,0.0187348533,0.0147328403,0.0680235641
1,0.288869263,0.873679575,0.964171105
1,0.875105419,0.701190528,0.793382727
0,0.163818819,0.0368477456,0.152164118
0,0.408292681,0.0202946926,0.00802004397
0,0.403084457,0.141283202,0.188885522
0,0.124520001,0.00689172624,0.000620985314
1,0.20867721,0.543418217,0.953218592
1,0.405634676,0.0841816302,0.968354051
0,0.0738080637,0.154958295,0.00192690807
1,0.201643562,0.991839295,0.996556271
0,0.325406781,0.00780401635,0.12937983
0,0.085550544,0.041826168,0.0256676505
0,0.147481577,0.0593082168,0.465447682
0,0.0224123749,0.348703964,0.0665844531
0,0.722446268,0.120527691,0.27292386
0,0.109760517,0.0152330104,0.00892996562
0,0.586976607,0.0520427199,0.10591144
0,0.835449886,0.0329180493,0.030656966
0,0.182226673,0.702812449,0.000757680625
0,0.483842888,0.00215369782,0.0889507705
0,0.0447143985,0.134440746,0.00874865061
0,0.463279382,0.954772077,0.00697911625
0,0.5566766,0.34296699,0.168891897
0,0.660059835,0.00100673889,0.0310088783
1,0.117689166,0.801906408,0.469078667
0,0.0804932301,0.701889581,0.000401804878
0,0.0215539269,0.00354742326,0.106312016
1,0.86932306,0.429769398,0.965128078
0,0.119905738,0.303769541,0.26206857
0,0.0346717144,0.594564177,0.00172081458
1,0.10429557,0.360549649,0.850445564
0,0.405860325,0.146992995,0.105918902
0,0.613589068,0.00696822951,0.0877289462
0,0.875768648,0.00702788369,0.000544671884
1,0.4168926,0.939187412,0.735795565
0,0.258589892,0.215719445,0.00127685938
1,0.439651208,0.643533309,0.0341032751
0,0.526238579,0.601407958,0.0118044751
0,0.250578021,0.00227706415,0.0607125514
0,0.438567701,0.0670612055,0.020090014
1,0.171592928,0.577062135,0.68047612
0,0.247865598,0.0108641705,0.0614155006
0,0.808156595,0.0228354792,0.000525129193
1,0.123767732,0.922615126,0.975811307
0,0.254911558,0.0192270656,0.0469123365
0,0.25875972,0.154159343,0.000593364698
0,0.290706795,0.0257960014,0.0483128802
1,0.619672897,0.105825141,0.116094798
1,0.767475437,0.495520315,0.84422511
0,0.187216875,0.187566352,0.000623652312
0,0.16068227,0.032442988,0.00827449775
0,0.520368617,0.0953070879,0.00483462444
0,0.0252534239,0.787960438,0.000784644339
0,0.570948858,0.136197768,0.000887980676
0,0.183522527,0.46419814,0.000399763757
1,0.439043627,0.940214372,0.978936357
0,0.0676229012,0.321505719,0.744114468
0,0.262492944,0.732322564,0.086049243
0,0.632854315,0.416724883,0.0520066786
0,0.0365693564,0.0223684632,0.0275105724
0,0.542572908,0.0333407848,0.00152940641
1,0.163064154,0.715997839,0.926646671
0,0.264524671,0.031819306,0.00233886714
0,0.106613257,0.0546799436,0.119471392
0,0.0996409527,0.762802503,0.0508469698
0,0.0151355767,0.0522950176,0.339375473
0,0.035068867,0.254497274,0.750406095
0,0.0969269269,0.0356436648,0.272521128
0,0.0825361727,0.153371871,0.000310226327
0,0.186295011,0.0241844556,0.0015037322
0,0.763525104,0.970558171,0.0531019645
0,0.690788687,0.0181594044,0.0358914823
0,0.0690337133,0.0184708525,0.0413266338
0,0.351856578,0.155371615,0.789228285
0,0.15957841,0.0064964156,0.0617799288
1,0.554877938,0.875868671,0.990833654
0,0.144020461,0.0129614406,0.0258349409
0,0.144670724,0.0629821746,0.0385035929
0,0.0281652851,0.893068205,0.000343895327
0,0.029015472,0.401046196,0.0309692499
1,0.186534476,0.953939173,0.0928450032
0,0.0153791814,0.282625419,0.0368576053
0,0.248317463,0.240256749,0.000922307968
0,0.450775483,0.548473773,0.0761250209
1,0.261565382,0.810507476,0.985761896
0,0.0160596792,0.0326285461,4.98160374e-05
0,0.205747226,0.0952524713,0.0100706962
0,0.0524018153,0.138397721,0.00181315551
0,0.0768642488,0.156953368,9.13906892e-05
0,0.213618945,0.0146705991,0.00259919589
1,0.24313433,0.771357101,0.103422335
0,0.818048197,0.035316563,0.00458540944
1,0.510373347,0.510609638,0.990255528
0,0.172565023,0.0362102541,0.00194328787
1,0.284208872,0.948726073,0.725275364
1,0.860704612,0.384068761,0.995087478
1,0.527795762,0.232936087,0.963561554
0,0.812522069,0.312270623,0.00408525486
0,0.77784823,0.178730738,0.00116132169
1,0.657922035,0.942874278,0.941073783
0,0.600580514,0.0187689735,0.00478581346
0,0.11132421,0.020081934,0.0787142382
0,0.123167144,0.0340232931,0.0183172876
0,0.136240211,0.0627232,0.127286621
1,0.550498455,0.929254886,0.955546683
0,0.424902935,0.106065697,0.00136097137
0,0.475457852,0.124745645,0.00300576313
0,0.118165347,0.420089047,0.00727471299
0,0.374376103,0.187257758,0.00725939626
0,0.051454201,0.0469251747,0.00750527675
0,0.0990795896,0.104589143,0.00257316454
0,0.427150193,0.0461206428,0.00638547893
0,0.0518483739,0.00819954808,0.0295999111
1,0.773425866,0.797602823,0.679601469
1,0.254970145,0.922505722,0.861110432
0,0.243244088,0.0571632598,0.00211442962
0,0.386216071,0.0557625043,0.332638527
0,0.00301654011,0.335771248,0.00275422553
0,0.0663478664,0.0741978618,0.0988969273
0,0.138784308,0.0242666617,0.0014349567
0,0.0107681301,0.00243309735,0.00044169746
0,0.453215253,0.00344986047,9.43804658e-05
0,0.0860065397,0.191204309,0.0012692917
0,0.227752686,0.0655346941,0.0572226962
0,0.341807481,0.00698054414,0.0137654858
0,0.222012782,0.12795737,0.0919107444
0,0.19487617,0.0711957551,0.0765653443
0,0.221487183,0.0370555601,0.138492175
0,0.0539147988,0.168296781,0.0167853533
0,0.575076396,0.0454986092,0.397550578
0,0.0154692955,0.34119506,0.109766631
0,0.0472287618,0.0425360693,0.0189188699
0,0.237647463,0.355847698,9.37254142e-05
0,0.684409988,0.0816754215,0.253619842
1,0.0639841015,0.253044396,0.997340982
0,0.0486929021,0.120118091,0.746445902
0,0.726991647,0.0547167404,0.1481792
0,0.0392787273,0.621544335,0.00148394611
1,0.0634740427,0.790518172,0.850510523
0,0.158921579,0.00512140875,0.181619635
0,0.291386418,0.561359613,0.000198185216
1,0.0358250251,0.814631167,0.989696351
0,0.148863969,0.12010087,0.0167691944
1,0.126945718,0.876508022,0.749445905
0,0.843891527,0.458275635,0.00277191342
1,0.493648291,0.934961193,0.775258403
0,0.0480257998,0.0187628446,0.882427724
0,0.205608804,0.0078752279,0.00845908091
0,0.182662298,0.16221694,0.00063575172
0,0.18307979,0.0402570563,0.134606175
0,0.181006498,0.900403562,0.0160248016
0,0.417806735,0.335614476,0.0357258002
0,0.2767419,0.00154779935,0.0178203061
0,0.0558609497,0.0014243725,0.00109187516
0,0.548792416,0.163149143,0.0337373779
0,0.207561949,0.0100067119,0.0116401747
0,0.551861006,0.00149188777,0.117900077
0,0.312783342,0.360298705,0.018471346
0,0.0289647806,0.0580072461,0.0072233099
0,0.185060532,0.0587039073,0.00465005874
0,0.644166627,0.0423660768,0.00769259435
0,0.223501382,0.00793244445,0.512216022
1,0.183870821,0.957430654,0.654783765
1,0.189873697,0.457865447,0.990322044
0,0.693027586,0.0038229755,0.221745591
0,0.353060354,0.0191244552,0.0214623647
0,0.51715693,0.0137644548,0.0188901159
1,0.775059011,0.373118746,0.851413268
0,0.17849729,0.118599592,0.00921982039
0,0.0351788307,0.0173990962,0.00100135045
1,0.891828902,0.959910352,0.550738598
0,0.886102053,0.018809382,0.00237618143
0,0.0217410835,0.112397612,0.440617536
1,0.0592984975,0.78073364,0.999113587
0,0.0388038521,0.00213750875,0.0715713697
0,0.0350603305,0.132062727,0.00503058172
0,0.614985387,0.000589252525,0.021085514
0,0.376562885,0.00919191916,0.41664579
0,0.163600952,0.033257745,0.0915167585
1,0.702976752,0.16683391,0.975429867
0,0.314813277,0.679485427,0.176179765
1,0.881017591,0.834887992,0.872422279
1,0.778867655,0.896587387,0.344708642
1,0.236946961,0.197607883,0.996813504
0,0.248204462,0.0289947918,0.000333630941
1,0.274687214,0.937382541,0.979358165
0,0.228618741,0.18758939,0.238825953
1,0.214791238,0.506583785,0.99255839
1,0.143959228,0.10557117,0.99773505
0,0.5103978,0.0846634158,0.0921386752
0,0.0715808151,0.0927267178,0.0246592761
1,0.180011341,0.370786513,0.476350732
1,0.711579132,0.497787718,0.988760329
0,0.047450035,0.0456720209,0.00336657693
0,0.205998613,0.0730693253,0.00241922204
0,0.552781227,0.0354361307,0.0355599573
0,0.254376548,0.0196813981,0.0276102809
1,0.0386734517,0.282921943,0.992537859
0,0.315090186,0.504028708,0.000668657774
1,0.158871269,0.586134387,0.982159287
0,0.284137451,0.0301512083,0.277674648
0,0.0509167259,0.00305498137,0.00370012406
1,0.669769116,0.0890354344,0.683270143
0,0.454317728,0.0218768442,0.112125682
0,0.758348593,0.00423888247,0.0981855399
0,0.0651617961,0.101897396,0.112441031
0,0.151888156,0.323788657,0.151143585
0,0.199507772,0.188386139,0.00672174263
0,0.226986672,0.0271665,0.0747179747
0,0.26693127,0.0227045253,0.00331043863
1,0.148216254,0.0551396655,0.876381551
1,0.829811018,0.490919927,0.446072676
1,0.466001654,0.306800974,0.789681648
0,0.283382265,0.0694655391,0.0214663932
0,0.16086972,0.491928588,0.0684848651
0,0.166162617,0.270524385,0.0551004011
0,0.448573651,0.129416113,0.0033220269
0,0.313193851,0.0661790946,0.201875996
1,0.434908732,0.74592242,0.975961174
1,0.745011867,0.561118058,0.911262534
0,0.415973207,0.0926361063,0.365381425
1,0.935076164,0.993461081,0.823049407
0,0.147607933,0.363676147,0.00250734467
0,0.0492378612,0.756996941,0.00592747158
0,0.582952868,0.0652554469,0.122716025
0,0.0986988299,0.00461749936,0.00880193064
0,0.135926313,0.683956948,0.24372575
0,0.171721625,0.0472660394,0.0807929219
0,0.0165247829,0.18997016,0.0294045271
0,0.412425019,0.0553616774,0.00104897176
0,0.00660977681,0.129581051,0.0686869037
0,0.298743735,0.190083202,0.00531841325
0,0.215237502,0.583375664,0.00270566873
1,0.362588004,0.902334382,0.922044401
0,0.22315501,0.259330786,0.00462247724
1,0.44346154,0.231688264,0.443625652
0,0.202173572,0.0538706203,0.00542259992
1,0.758071883,0.946042097,0.976653722
0,0.374859359,0.219452617,0.00592920181
0,0.529154148,0.59668773,0.0132283243
0,0.239218205,0.576323002,0.0265445223
0,0.0227904237,0.0845660988,0.106622366
0,0.0773436844,0.0165617897,0.400997449
0,0.177669867,0.114865529,0.0220377712
0,0.401142535,0.0307775058,0.0185038097
0,0.336023996,0.00413780254,0.526619291
0,0.125442193,0.733073123,0.19560336
0,0.230684968,0.00632330481,0.0981057914
0,0.145452485,0.0693364478,4.12220285e-05
1,0.916223659,0.520631268,0.526967092
0,0.410347642,0.0964014785,0.214896693
0,0.583092977,0.205155271,0.000585681314
1,0.0295356377,0.24448659,0.377795822
0,0.130891895,0.0133738481,0.0166750267
0,0.348900521,0.00692968679,0.00573057918
0,0.324074556,0.154154983,0.0114108704
1,0.61091243,0.987128355,0.956232744
0,0.19912118,0.130131235,0.00791671459
0,0.613091389,0.0463090977,0.00156773414
0,0.115609978,0.0541282084,0.107397324
1,0.269193587,0.986468249,0.408683536
1,0.153125994,0.530012062,0.992631696
0,0.395794769,0.408406392,0.218706983
1,0.713754066,0.10499474,0.932662323
0,0.146138443,0.0150460628,0.0466619071
0,0.676013524,0.142778576,0.0124817867
0,0.069457252,0.0702835921,0.0422102608
1,0.495269058,0.422693337,0.949315003
0,0.174003486,0.422183683,0.025552218
0,0.883102739,0.0173881313,0.000301928337
0,0.0847520637,0.0503426495,0.0115388505
1,0.948584635,0.564182338,0.989654785
1,0.488125394,0.0633109457,0.125311659
0,0.0987640072,0.488359236,0.00393193007
0,0.485884052,0.515847538,0.165134809
0,0.289657946,0.0134503441,0.00023124739
0,0.472664647,0.218755792,0.0622963548
1,0.138644958,0.851254434,0.730484817
0,0.314559525,0.117281135,0.00539148152
0,0.149387873,0.51005995,0.0118338553
0,0.82114327,0.0311414911,0.0739258116
0,0.0795003857,0.0370296172,0.00302498777
0,0.213311311,0.00336103112,0.00672762255
0,0.0212053031,0.145257714,0.0100562883
0,0.145342954,0.226289469,0.0029502892
0,0.0444529235,0.0674973718,0.0278077934
0,0.400558102,0.214250936,0.00747495049
1,0.282564688,0.331966395,0.994911375
0,0.112857555,0.0571289445,0.0237134148
0,0.0380227921,0.137815877,0.074789349
0,0.662258334,0.0278908884,0.0174345164
0,0.492151853,0.115421004,0.0767229437
0,0.634575182,0.643424059,0.154339792
0,0.143813217,0.159084166,0.000718791302
0,0.0106041328,0.0665260255,0.138157681
1,0.26587155,0.189726725,0.9918358
0,0.267362567,0.0444170339,0.0032948543
1,0.774430595,0.846748135,0.999332448
1,0.728908095,0.942304062,0.999664535
0,0.358984909,0.587656759,0.158273624
1,0.802196396,0.964739824,0.826527767
0,0.0141422485,0.295787165,0.100830248
0,0.562893152,0.0582007524,0.000668635707
1,0.371326511,0.0349169071,0.881465647
0,0.737294747,0.814344344,0.695576803
0,0.116573447,0.00167710844,0.000392251437
0,0.340939376,0.29261049,0.00832839081
1,0.618682582,0.546951215,0.970553974
0,0.0512458538,0.0357583484,0.1754034
0,0.249125904,0.144612022,3.03995464e-05
0,0.0421398661,0.0633264823,0.00605270644
0,0.0407158418,0.0185604102,0.381966084
0,0.212646107,0.245172483,0.0680602022
0,0.558811421,0.0165210896,0.0511809775
1,0.87018109,0.720383281,0.94971994
0,0.162871746,0.029041659,0.00550854994
0,0.0287880383,0.437913052,0.00286706853
0,0.165289034,0.925311435,3.1721641e-05
1,0.575083586,0.174264506,0.991083147
0,0.29409826,0.00603297285,0.363529703
0,0.0112863654,0.0563433264,0.00526035032
0,0.0558047263,0.0772643837,0.0728233868
1,0.136071264,0.019777092,0.669024765
0,0.164638608,0.297217445,0.365385147
1,0.277990847,0.861810446,0.919392474
0,0.154806599,0.0439336253,0.027664717
0,0.276774296,0.00544520114,0.0418957295
0,0.197190794,0.0252703586,0.00400212127
1,0.244837194,0.504945774,0.996179506
1,0.786746584,0.190584363,0.874019267
0,0.132822435,0.442654383,0.00319680518
1,0.722214205,0.742456161,0.960373294
0,0.0714522397,0.0773122073,0.0599055762
0,0.113893695,0.225433771,0.00852317411
0,0.212654613,0.261784787,0.00506641997
0,0.648227093,0.278221146,0.000836087005
1,0.574857298,0.268917276,0.999814589
0,0.393177426,0.00884530332,0.00628941247
1,0.38216392,0.488118595,0.239654267
0,0.231089224,0.359037084,0.00104853502
0,0.170908902,0.0165562928,0.0242417239
0,0.043344684,0.0191059638,0.000767833675
0,0.344022863,0.0614526051,0.00510179022
0,0.251414567,0.318929123,0.00165905501
0,0.323135933,0.133174523,0.0363587825
0,0.0717055691,0.603964828,0.296825843
0,0.659225835,0.10073484,0.286407359
0,0.35464215,0.0626462596,0.134496963
0,0.931146952,0.0245859776,0.0534238143
0,0.639540895,0.0577868932,0.0388667973
0,0.0754829727,0.209141513,0.15137605
1,0.256241701,0.187523432,0.942231394
0,0.099039236,0.0637884905,0.697626269
0,0.466919071,0.0866239366,0.0207617164
0,0.133952511,0.906958928,0.911218538
0,0.364307459,0.051416159,0.00405014156
0,0.520660064,0.0349023561,0.0104799874
0,0.0889744952,0.0338159515,0.0363716745
0,0.228723789,0.187861192,0.0540614043
0,0.14305144,0.0462632786,0.16644348
0,0.0694267832,0.977259137,0.00440148709
0,0.103251103,0.170748897,0.0476787013
0,0.00668886435,0.168652067,0.0582635731
0,0.0890807284,0.165315132,0.00801089249
0,0.321823882,0.0323839797,0.0151264088
0,0.315187581,0.926258379,0.00207467465
1,0.185946944,0.897643785,0.999755954
0,0.187066242,0.549906206,0.118339924
1,0.532620975,0.476477243,0.712916671
0,0.443620926,0.0643457946,0.00343550318
0,0.0845972225,0.120713309,0.0010890996
0,0.295332138,0.129540319,0.135085235
0,0.294995234,0.0762863282,0.0559823674
0,0.502314492,0.569664143,0.330045809
0,0.0645981559,0.0121891036,0.0220268101
0,0.352624216,0.233811691,0.0531464924
0,0.0828113022,0.0194147348,0.00967983742
0,0.0564151593,0.153119796,0.000123715449
0,0.0610776281,0.144432717,0.0280404145
0,0.233228468,0.0765263733,0.550514677
0,0.438801714,0.0209971,0.0608441706
0,0.362331229,0.792751696,0.0282175174
0,0.22449173,0.161766099,2.58375027e-05
1,0.0654023124,0.955091995,0.823921614
0,0.239587611,0.125714195,0.0197185917
0,0.63200607,0.364198376,0.131322565
0,0.449791295,0.00736102129,0.576857811
0,0.218834654,0.0172679183,0.00214271116
1,0.223716558,0.0454022285,0.957393784
0,0.156685076,0.145596716,0.0849810773
0,0.510292413,0.243375345,0.000490980084
0,0.280164149,0.754888762,0.00207075025
0,0.386104434,0.0442575434,0.00193563888
1,0.101715275,0.908051064,0.671112534
1,0.12988104,0.389729164,0.93571817
0,0.251704412,0.827924019,0.0503783461
1,0.253189323,0.213327385,0.997595071
0,0.084658689,0.0870439265,0.00736745754
0,0.202565301,0.0913599084,0.199336457
0,0.0204662376,0.172670256,0.00574797133
0,0.0242353309,0.395990804,0.753190895
0,0.270301348,0.0152120537,0.748851374
0,0.156831791,0.726441638,0.047567134
0,0.317349992,0.17281598,0.0947247344
1,0.595365752,0.719255999,0.999566343
0,0.158938335,0.0285822239,0.00102314411
0,0.599528812,0.063460454,0.12307102
0,0.225887643,0.0126009309,0.164401408
0,0.786691066,0.775966899,0.105842505
0,0.151194734,0.00264302308,0.024209473
0,0.0130856342,0.480923231,0.000173336621
0,0.110443943,0.0441349905,0.264380513
0,0.445331883,0.0268273545,0.0574230142
1,0.743309016,0.991569489,0.325178876
0,0.0754967195,0.208855449,0.0167261503
0,0.142430569,0.108729632,0.00149347952
0,0.248838611,0.016050335,0.0219991472
0,0.656954995,0.000157139232,0.0193311411
0,0.790284561,0.0154891842,0.003793957
0,0.539028477,0.00895414574,0.0684623359
1,0.166175633,0.275541387,0.848119374
0,0.133647693,0.0263320617,0.35681121
0,0.0284209825,0.0188198268,0.0239509552
1,0.464632705,0.933022013,0.954216864
1,0.642390302,0.778394228,0.925476421
0,0.0762290453,0.240477709,0.00588382141
0,0.201969291,0.21215229,0.118475067
0,0.375488104,0.0726630376,0.0693828074
0,0.573218747,0.216265258,0.000352020765
0,0.587741948,0.109816098,0.0720249927
1,0.879417662,0.854266124,0.996245242
0,0.13297733,0.0877077445,0.000803958327
0,0.491329366,0.425909583,0.401994607
0,0.413585462,0.12256465,0.000252057189
0,0.264642329,0.00230688402,0.00266555262
0,0.630382201,0.0892207056,0.00309678951
0,0.541526514,0.0746342231,0.473690134
0,0.137136026,0.0355459479,0.600797301
0,0.243885659,0.00104164373,0.0112650361
0,0.0221427884,0.0755889125,0.0133122064
0,0.548739312,0.32170665,0.0479936219
0,0.163207408,0.305874639,0.0511715456
0,0.245960222,0.144750194,0.151669361
0,0.107556035,0.216711035,0.0412846885
0,0.298997839,0.061458337,0.0769534189
1,0.348808307,0.569223322,0.111099917
0,0.2614859,0.0473838908,0.217214736
0,0.169755042,0.206433378,0.164229348
0,0.188659394,0.206964885,0.06872204
1,0.875310576,0.890469312,0.0983077551
0,0.119280596,0.0816565062,0.0779379461
0,0.0728667494,0.0555846759,0.00588337432
0,0.253352608,0.0611467324,0.00157199018
1,0.426302039,0.726317423,0.922410818
0,0.617583325,0.0182331407,0.0173022566
0,0.818288307,0.888148896,0.000978073318
0,0.0378521282,0.102085125,0.025171163
1,0.616353637,0.169313369,0.995673977
1,0.398942999,0.503302926,0.590432997
0,0.0439989391,0.0623336705,0.00219486965
1,0.495457133,0.976162594,0.14900873
0,0.0314283501,0.0160096291,0.0594841186
0,0.46916109,0.114345335,0.0357933517
0,0.51877032,0.266329753,0.0024819907
0,0.864900175,0.363505131,0.000426865282
0,0.233507715,0.549085889,0.00953001141
0,0.370757234,0.0224816713,0.608524016
0,0.124577567,0.0242832133,0.0231760604
0,0.0300282613,0.0627430619,0.00830472351
0,0.415069812,0.0101816292,0.00290110059
0,0.28855667,0.0653799095,0.0140204862
0,0.0123863726,0.185699362,0.000960656689
0,0.761199402,0.0213569157,0.0327642855
1,0.889535062,0.149836033,0.900278658
0,0.478542357,0.260749839,0.186901493
0,0.0315990641,0.0176579139,0.0101369326
0,0.474027863,0.125862183,0.00256440716
0,0.210901447,0.282296064,0.124193762
1,0.273442735,0.465427635,0.974234201
0,0.275483964,0.852901573,0.0992575717
0,0.138172696,0.932812103,0.033969457
0,0.343304028,0.0514230857,0.732817559
1,0.721906544,0.689059057,0.742677225
0,0.235448902,0.0543453974,0.0243381489
0,0.363247809,0.0547408905,0.00371825303
""",
"""Truth,Linear,Forest,Fusion
0,0.00381766312,0.146792725,0.0231027747
1,0.333096254,0.917488997,0.917280097
0,0.204031327,0.0483018919,0.00217320173
0,0.00732806218,0.00191665297,0.0197702735
0,0.205377238,0.00315811296,0.031968435
0,0.144104068,0.263004706,0.00140343541
0,0.0775803244,0.0228462871,0.0123600852
0,0.0615827966,0.0132180242,0.00344059667
0,0.0164417104,0.281460814,0.0671906344
0,0.00958905281,0.146622474,0.0152724399
1,0.219070414,0.378418451,0.993607034
0,0.0260712744,0.00584042256,0.0837590301
0,0.0416738475,0.157593472,0.00709994911
0,0.0571710104,0.00347967802,0.000148121943
0,0.179688385,0.012126394,7.16449431e-05
0,0.167804118,0.026365812,0.678530694
0,0.235473487,0.052328079,0.443835822
0,0.0531548164,0.0398549313,0.00149631013
0,0.0196805357,0.00281493072,0.000237768235
1,0.118733247,0.173725895,0.831696162
0,0.0775973282,0.0032118519,5.5318656e-05
0,0.0340088163,0.027948984,0.00200193553
1,0.396071485,0.0680013526,0.694084501
1,0.0807058341,0.577098364,0.581583098
0,0.204876254,0.0114988972,0.000668134622
0,0.00868925799,0.226547398,0.0863497685
0,0.282176185,0.0729699988,0.0019457813
0,0.000431448763,0.229233544,4.54647054e-06
0,0.0396231549,0.0042619805,0.00387166889
0,0.132787087,0.00252430572,2.03761724e-05
0,0.100423012,0.0289825057,0.00190678887
1,0.64117362,0.211129904,0.998678103
0,0.503284818,0.000922671089,7.70702064e-05
0,0.407673776,0.0382992937,0.00621238304
0,0.0535518078,0.0292054495,0.00838050807
1,0.711115148,0.531492007,0.592307416
0,0.0832720646,0.0320750296,0.00103903487
0,0.0113887191,0.106951342,0.0606415136
0,0.104257395,0.00349677493,0.0190743687
0,0.0672115407,0.023994411,0.00187604448
1,0.112495248,0.104753257,0.0562572518
0,0.0427029016,0.00071890513,0.00903398417
0,0.0322907341,0.00637185248,0.310535719
0,0.724608439,0.0267130839,0.00865280219
0,0.0997670687,0.304201725,0.00365120826
0,0.0175008965,0.00242891516,0.420871519
1,0.885996613,0.990388485,0.871727106
0,0.0438152555,0.0318751045,0.81583165
0,0.164769461,0.00491610597,0.742783457
0,0.515199704,0.00112107938,0.0222623555
0,0.0738224235,0.372398644,0.0015582313
0,0.248229233,0.297822544,0.019536952
0,0.011877709,0.00726696602,0.00693554349
0,0.00558605247,6.63624832e-05,0.000561371086
1,0.2180685,0.12683088,0.964821564
1,0.897383561,0.852340497,0.890425399
0,0.0398284478,0.00246997184,0.236209488
0,0.104158595,0.328759993,8.9796466e-05
0,0.16532029,0.0108295904,0.0328282034
0,0.267058182,0.000759509156,0.0965974264
0,0.0213972473,0.00165440906,0.00275357322
0,0.0845267854,0.0162255222,0.00446776134
0,0.0712028742,0.0394907841,0.000138991523
0,0.067661212,0.0350312911,0.843793803
0,0.0219590242,0.0476124379,0.00111469172
0,0.0444698805,0.0222488328,0.00133472702
1,0.505939665,0.048230826,0.0113778128
0,0.314056933,0.0292717801,0.0779562577
0,0.148966776,0.184278125,3.71087444e-05
0,0.110847669,0.019187282,0.115396599
0,0.639597115,0.0869168682,0.0206154799
0,0.170139734,0.0845593729,0.000965947008
0,0.00802878475,0.19333654,0.000501990938
0,0.279734688,0.00279088044,0.0446145658
0,0.226592151,0.00628137605,0.000954641472
0,0.0391150985,0.00484430655,0.0894993341
0,0.528496927,0.0321948651,9.38746844e-05
0,0.112283838,0.16671318,0.0332968114
0,0.035462414,0.0901090873,0.00183514163
0,0.500624568,0.00754841271,0.00777287775
0,0.420528894,0.00546773023,0.1982287
0,0.0647457809,0.00501248036,0.0307308003
0,0.0123935885,0.0392645238,0.017901107
0,0.594957189,0.329686866,0.365972776
0,0.182754093,0.0769993421,0.0179814699
0,0.00457533481,0.00309840704,0.00194143701
0,0.0496930561,0.0714384,0.0564690407
0,0.105408338,0.00848276346,0.610624129
0,0.4032098,0.835226543,0.0711992953
0,0.195468858,0.00967480117,0.263532496
1,0.10498679,0.210332599,0.0582315657
0,0.066443198,0.0188884146,0.000953470331
0,0.161619497,0.00606272061,0.0173559903
0,0.208175367,0.002276986,0.000504616077
0,0.241522903,0.321992321,0.334054546
0,0.00347095377,0.117556061,0.00406573503
0,0.0746249168,0.0127130375,0.000397988535
0,0.380909488,0.103322135,0.0300676594
0,0.201625712,0.119454112,0.000314525867
0,0.0208333775,0.000741229865,0.000529677073
0,0.0269141521,0.0215498572,0.623566195
0,0.0251578851,0.00123454286,0.397283045
0,0.03856598,0.00020696464,0.0019931656
0,0.227896035,0.146733383,0.00145093415
0,0.0713461125,0.550045963,0.0132508712
1,0.918429445,0.275371653,0.998886106
0,0.0152774371,0.844534558,1.32090721e-05
0,0.432136667,0.0557316537,0.0287182439
0,0.0301434009,0.00620666396,0.111097992
0,0.0417760319,0.0306712466,0.160567276
0,0.616300501,0.0524759347,0.0754567419
0,0.450429107,0.00229457357,0.0622983129
1,0.325209128,0.683333681,0.428304137
0,0.141087588,0.135355603,0.0452088761
0,0.0632863672,0.00609459107,0.0132607731
0,0.0165275862,0.00113468683,0.00116369523
0,0.338833967,0.583887621,0.00339360989
0,0.0258824802,0.0265584622,0.0391028741
1,0.114371458,0.276848779,0.996775686
0,0.0428826188,0.000683355237,0.0716036678
0,0.015255454,0.0180579453,0.000145660356
0,0.0804927196,0.000225879156,0.0174561295
0,0.216834438,0.00619014627,0.348574909
0,0.0138755472,0.0126570045,0.00601164241
0,0.165354765,0.00493904083,0.00604473631
0,0.0636113135,0.0114829065,0.00276479961
0,0.181326612,0.0260857809,0.010580038
0,0.23047037,0.061976965,0.353341795
0,0.094035161,0.0320785341,0.0153923456
0,0.154275653,0.00323257645,2.87752528e-05
0,0.0741818295,0.000354674372,0.00514129436
0,0.956238366,0.138948263,0.054769876
0,0.0770977832,0.0550753421,0.0142849039
0,0.228272966,0.00690853858,1.19168574e-05
0,0.350461987,0.0101519998,0.000171264162
0,0.693133324,0.0623249416,2.84940284e-05
0,0.142595637,0.0452712197,0.00225499895
0,0.00952275601,0.0243989292,0.49766893
0,0.303409379,0.00145332226,2.53632789e-05
0,0.0907014521,0.0177447854,0.000913007292
0,0.098508308,0.143095001,0.00856803896
0,0.486713469,0.0795637349,0.00104657443
0,0.165017824,0.000135098065,0.397716546
0,0.222900159,0.034851184,0.232603655
0,0.0546708422,0.398709689,0.470027994
1,0.0984228675,0.43062983,0.992514454
1,0.0284525434,0.316572719,0.293584955
0,0.0168452645,0.000476746169,0.00307315431
0,0.00714533447,0.00984378526,0.0294634956
0,0.208442865,0.33644113,0.0103006053
0,0.125102154,0.876147035,0.923037227
0,0.122247755,0.012647044,0.00525977171
0,0.5887226,0.485524442,0.459902757
0,0.150958327,0.808156625,4.59688163e-05
0,0.205315733,0.0196293171,0.109157937
0,0.0162621881,0.0114929582,0.00107171371
0,0.0645765062,0.0232105537,0.0154140978
0,0.0659874515,0.445687542,0.0878611148
0,0.070709435,0.0195446955,0.00588797076
0,0.369493854,0.0515071695,0.00474904368
0,0.041051037,0.000759356512,0.419846135
0,0.140486259,0.0636743197,0.0028032289
0,0.0982661724,0.0536964137,0.000284994411
0,0.074077078,0.21375614,0.000403298923
0,0.243362352,0.063021468,0.00281952951
0,0.0156118195,0.0036705218,7.74290785e-05
0,0.27225406,0.00393818551,0.0310493417
0,0.0130349005,0.282519099,0.00592484193
0,0.361838773,0.173922616,0.000370894888
0,0.0230917555,0.0255128715,0.00129836178
1,0.819594145,0.643252079,0.481810843
0,0.0945998288,0.141053568,0.100728128
0,0.0171873763,0.00244581344,0.209619727
0,0.118472959,0.0111779258,0.307601649
0,0.719390902,0.00588491689,0.00434265064
0,0.544682623,0.289809507,0.0852247128
0,0.229265012,0.0176400593,0.169279684
1,0.616422942,0.696861325,0.724957781
0,0.245314828,0.00846213674,0.000313215916
0,0.0473452521,0.00421604114,0.000385667766
1,0.0444003922,0.226385171,0.121754545
0,0.844243393,0.27768996,0.577429477
0,0.102671877,0.00503105015,0.00125494266
0,0.199810592,0.0556323252,0.000338482732
0,0.110938642,0.0233171519,0.0483206832
0,0.172056089,0.190546126,0.0313755245
0,0.179703061,0.037984715,0.000115895389
0,0.0138058671,0.154331,0.0254000875
0,0.0763749219,0.161286824,0.00196631012
0,0.0238272636,0.0182504575,0.934270865
0,0.103902338,0.0182443324,0.00665681726
0,0.033894796,0.0765235437,0.66358887
0,0.0270472265,0.21462376,0.016739675
0,0.0161876515,0.00165970751,0.0231155142
1,0.757902142,0.231194725,0.990352624
0,0.0157890223,0.0728361977,0.00898307875
0,0.309459265,0.015294345,0.0414954627
1,0.46054268,0.751503128,0.402833943
0,0.0770535453,0.000835219964,0.023275197
0,0.266426714,0.0510583223,0.277893592
0,0.228091598,0.0120856216,0.00497553496
0,0.0876074937,0.0437887029,0.0869843629
1,0.925272669,0.437204029,0.228447013
0,0.118770025,0.0847981526,0.00870377664
0,0.057473104,0.0100944316,0.381577225
0,0.252932659,0.150852711,0.00356290201
0,0.0893478714,0.0150151256,0.0243216546
0,0.0843324537,0.339559585,0.0344021778
0,0.141480685,0.0877772527,0.0102102067
0,0.067713386,0.0360726759,0.00515774464
0,0.00469508436,0.00929729631,0.0217649984
0,0.0656437502,0.0877325742,0.00241142797
0,0.87471265,0.0106374085,0.000191832873
0,0.00952325924,0.154896158,8.52193465e-05
0,0.0507458485,0.0180954511,0.107492346
0,0.0259478154,0.00338348556,0.000687510402
0,0.09460169,0.0175003507,0.00129924899
0,0.0260233807,0.0460868863,0.00643620697
0,0.0127042644,0.00871520192,0.056276081
0,0.0228458844,0.00812731124,0.0211356098
0,0.134783238,0.0294312627,0.0109911616
0,0.19622415,0.000429268244,0.167837277
0,0.391128867,0.031801982,0.323060083
0,0.663257272,0.0973003313,0.00144284006
0,0.0212395814,0.0389927608,0.000759269999
0,0.442313034,0.0324673844,0.0503907218
0,0.0188712318,0.0623407242,0.00425803969
0,0.0136545108,0.0815194087,0.00308777243
0,0.0767381152,0.349821937,0.0122345098
0,0.140445749,0.0319988715,0.00912594033
0,0.258932179,0.149230788,0.00380277279
0,0.510139424,0.0286593337,0.00479181471
0,0.111052453,0.0401534686,0.0626731372
0,0.0698712079,0.204258006,0.00101107972
0,0.0975759972,0.0158831361,0.215753892
0,0.0992762635,0.0247870552,0.698598308
0,0.019024506,0.054681116,0.00915202173
0,0.0910940292,0.123039571,0.158073566
0,0.192940581,0.0264510929,0.00460487092
0,0.54728863,0.00446985572,0.00682127971
0,0.00466885277,0.0986093971,0.120211
0,0.0504872548,0.0102355244,0.00154840507
0,0.0196750307,0.00879428153,0.0153449188
0,0.422234049,0.109376144,0.00186351458
0,0.0325566534,0.116213077,0.000338280359
0,0.0464517596,0.181309356,0.00144354805
0,0.0205324558,0.0523650604,0.075952073
0,0.13493366,0.000390809144,0.00799359352
0,0.0671446868,0.375699012,5.51175845e-05
0,0.280616821,0.0245744776,0.0647965989
0,0.0454802204,0.0158223505,0.188642093
0,0.072841852,0.344417812,0.000250579225
0,0.144330119,0.0243420138,0.00487760648
0,0.0150256481,0.184318436,0.491047427
0,0.154007732,0.0549588612,0.0106579228
0,0.0856449198,0.00125410857,0.0152143811
0,0.162715208,0.228556458,0.173293152
0,0.1443653,0.000770437668,0.00700133987
0,0.0461158274,0.00350108296,0.0117490839
0,0.0706259278,0.011206596,0.0270542512
0,0.00616607615,0.149786178,0.00194150252
0,0.0128087217,0.0498340021,0.0484452569
0,0.630056627,0.16261982,0.00638785264
0,0.107128122,0.00294681713,0.00263128639
0,0.0416163576,0.01472379,0.0297171064
0,0.0408233157,0.000732482258,0.00564749431
0,0.204657517,0.327495811,0.0710546061
0,0.0189732321,0.0186719026,0.00270285882
0,0.0671838105,0.126243226,0.000288089601
0,0.0284925102,0.000554024671,0.0127222347
1,0.205231198,0.887994805,0.991419577
0,0.0785161573,0.013627836,0.480540267
0,0.0164842025,0.264157677,0.00747959772
0,0.407451691,0.15565862,0.0450727468
0,0.197257456,0.0793638672,0.0252702867
0,0.211935257,0.183792788,0.00445311944
0,0.0417807427,0.0123924227,0.00136411086
0,0.120480517,0.507918586,0.498250601
1,0.108303805,0.944805802,0.895982286
0,0.0133658724,0.233020986,0.00871924429
0,0.0458185847,0.0181495485,0.00607757883
0,0.00560608368,0.0995261254,0.000135561027
0,0.0732174631,0.00335599986,0.196219971
0,0.256401234,0.262696964,0.133219199
0,0.186240839,0.143600789,0.000517311287
0,0.0165592238,0.116015922,0.592142986
0,0.155093454,0.0379178606,0.00132521939
0,0.252492254,0.0484163343,0.00324817697
0,0.10529988,0.00359915019,0.00192456144
0,0.0384461094,0.000388892724,0.000617545062
0,0.0245297527,0.0373716318,0.0065234633
0,0.0199298155,0.00159696788,0.00372978744
0,0.00756535399,0.0199247336,0.0010865206
0,0.0221588731,0.0462005179,0.0382129754
0,0.141088817,0.00613599077,0.00186594651
0,0.245272665,0.194600227,5.43245928e-05
0,0.0087547041,0.0885013924,0.0716169832
0,0.0569766383,0.0338345311,0.000393080396
0,0.108979466,0.259394721,0.133476817
0,0.0249925974,0.0260447916,0.000943395477
0,0.112006973,0.0380211265,0.00551314487
1,0.2023404,0.887395874,0.75589523
0,0.0269473734,0.000728387152,0.00409155674
0,0.0888439641,0.0114574579,0.00552398414
0,0.146392025,0.0369875467,0.0404241809
0,0.170610066,0.00293140154,0.0109462754
0,0.0203822442,0.318024598,0.000677307793
0,0.336796758,0.00382166276,0.100389395
1,0.277047947,0.646204092,0.901105326
0,0.042018702,0.00435678762,0.00738218126
0,0.144702496,0.104431647,0.000720411669
0,0.616968621,0.229463445,0.00456420077
0,0.0618127752,0.0557574282,0.00347355727
1,0.100130781,0.279934578,0.195871661
0,0.229507751,0.0381294963,0.0209011244
0,0.201179765,0.30606879,0.0215646946
0,0.306224681,0.106901637,0.00399599536
0,0.188282138,0.0148949449,1.39691867e-05
1,0.0110923619,0.0199791257,0.975900267
0,0.22127239,0.00186270418,0.0006757401
1,0.494420182,0.167101074,0.995140665
0,0.0321291939,0.104523994,0.128657983
0,0.121483119,0.107710394,0.00329976357
0,0.251574086,0.0177595899,0.0403632619
0,0.0739910464,0.229114557,0.016779751
0,0.174046616,0.038183612,0.0152460255
0,0.015337835,0.00719947412,0.0280307252
0,0.109404668,0.0303903302,0.741034951
0,0.0164103885,0.0253047903,0.00121243023
0,0.489686482,0.101388708,0.187780116
0,0.356596864,0.265485454,0.0166508135
0,0.331759371,0.00723972669,0.002193206
0,0.0544617879,0.000657045362,0.00498921966
0,0.00723829172,0.00708493647,0.00313118244
1,0.425791314,0.915609754,0.731971435
0,0.0229143628,0.00727762448,0.0233228019
0,0.0885655155,0.306378613,0.00143874496
0,0.156752485,0.0459734245,0.0242543218
0,0.286762319,0.052082894,0.0613178719
0,0.00914545714,0.208129078,2.79097459e-05
0,0.004037679,0.146780977,0.00106255541
0,0.217964236,0.0461420754,0.0112794153
0,0.0806797389,0.00872336849,0.000271560954
0,0.257667519,0.0465660582,8.48242624e-05
0,0.0970505315,0.079609108,0.0911382418
0,0.53916362,0.06531658,0.00119395514
0,0.0282165365,0.00551389335,0.0123941114
0,0.117139203,0.0112072212,0.26102092
0,0.0803220465,0.0613606156,0.0289384995
0,0.172548842,0.00146521398,0.00109720991
0,0.0175301238,0.00942608994,0.0129659068
0,0.042265723,0.0046750196,0.000518929796
0,0.0552548322,0.000471826575,0.0111508874
0,0.0440809092,0.466320522,0.724556926
0,0.127940888,0.111848062,0.000222984406
0,0.043875068,0.00346403546,0.0022547639
0,0.0458230532,0.00248379692,0.0675452678
0,0.100826542,0.0295323431,0.388985021
0,0.17623152,0.020827896,0.00880761777
0,0.034048172,0.00354828853,0.0316316178
0,0.596272191,0.0208031627,0.0442132231
0,0.0311535155,0.00374439186,0.000338355498
0,0.105608115,0.263833481,0.00385440854
0,0.0545642541,0.0711412148,0.114544546
0,0.169355742,0.00294881499,0.0078826932
0,0.102842241,0.132249736,0.00654900637
0,0.0720203716,0.00362264331,0.0302299942
0,0.0645603643,0.00482072075,0.00846213159
0,0.146295894,0.0215156399,0.409525415
1,0.294753855,0.304942969,0.927106008
0,0.127768318,0.0234023483,0.000149688918
1,0.610219913,0.456158514,0.12516582
1,0.134224404,0.111096992,0.695116892
0,0.0969424949,0.0270043143,0.000708711647
0,0.174522777,0.0215741358,0.0177116095
0,0.0140356734,0.0182071102,0.0440826386
1,0.00223051477,0.102967789,0.929774199
0,0.0187530521,0.146847767,0.00148222123
0,0.0727281551,0.124928725,0.00050798635
0,0.24136281,0.00512610502,0.0123588739
0,0.0624477178,0.054770363,0.281841498
0,0.0282556261,0.022916744,0.025063132
0,0.706751714,0.00879371202,0.0325296901
0,0.056524496,0.000899882713,0.000550863718
0,0.103471219,0.208544029,0.0967630701
0,0.0425424091,0.012727635,0.0144434618
0,0.536059451,0.0293701281,0.0470678969
0,0.380851336,0.126069584,0.000308605512
0,0.0164832704,0.044718619,0.000861916895
0,0.0131649186,0.262698301,0.00779011548
0,0.00461880629,0.013590016,0.0147191577
1,0.00462305968,0.0407425101,0.918707983
0,0.244507004,0.065543636,0.00205415433
0,0.0655231789,0.352524032,0.00105291857
0,0.0483079823,0.00787038531,0.000560457501
0,0.168081325,0.0909896536,0.0176020937
0,0.0274799057,0.0251094032,0.00295926342
0,0.063668736,0.00786579217,0.0103773984
1,0.116694333,0.473666127,0.379012543
0,0.0674323279,0.0113353342,0.012543696
0,0.035201263,0.0686347537,0.0165519911
0,0.0369856711,0.0131190248,0.132621187
0,0.0463470515,0.012778637,0.00228388454
0,0.0300349972,0.0048869524,0.00311145653
0,0.133544204,0.0234819238,0.282678017
0,0.197891556,0.00302553913,0.0429931946
0,0.0488072097,0.0101765313,0.0435988371
0,0.0699106342,0.135795105,0.00391373805
1,0.236796467,0.729985316,0.955004794
0,0.485462434,0.00351724038,0.0313860539
0,0.820713047,0.391282197,0.0157832853
0,0.024067817,0.0493256403,0.0131633727
0,0.0385268626,0.00495498104,0.105404313
0,0.13410392,0.00254398073,0.268702185
0,0.0300405927,0.0737895469,0.000302407883
0,0.0701524396,0.103361355,0.00265053792
0,0.251826931,0.000490842944,0.000646562472
0,0.208509324,0.00532471928,0.00356609463
0,0.159721945,0.574928627,0.00462103312
0,0.231694573,0.0437150961,0.000213382553
0,0.228098018,0.0127665348,0.00228667465
0,0.0274715029,0.0178229007,0.239678164
0,0.435250853,0.233374614,0.00115098685
0,0.0934694062,0.0021980303,0.00230666757
0,0.0237286764,0.0247755117,0.413682637
0,0.0163029504,0.00230522984,0.196731649
0,0.0176333276,0.01116484,0.0709973685
0,0.605920565,0.0564667549,0.6167434
0,0.459466273,0.00710349071,0.0140485871
0,0.527648966,0.0122808212,0.0646980213
0,0.0988290555,0.0460975508,0.00761072498
0,0.0704027909,0.0477770836,0.0025092743
1,0.0474867731,0.0635143486,0.901260347
0,0.0225608343,0.298730296,0.000111653965
0,0.0783041596,0.582586731,0.0498961468
1,0.0216995401,0.797546585,0.166118056
0,0.0587098931,0.000834242683,0.000280370574
1,0.421370559,0.666374971,0.543673738
0,0.198363815,0.0261139063,0.324613156
0,0.00809617646,0.00839091697,0.00485452871
0,0.00159367272,0.1344173,0.000505503333
0,0.12370276,0.759785555,0.182062143
0,0.214418803,0.00251947574,0.00636941689
0,0.200701554,0.0962262778,0.428121221
0,0.441721345,0.304118905,1.3777308e-05
0,0.213026646,0.0612091447,0.00361178519
0,0.151586089,0.0852952191,0.039411582
0,0.0348454267,0.0198603257,0.260347407
0,0.03135203,0.165999976,0.000609282736
0,0.0182484822,0.0151547101,0.130226167
0,0.0687991385,0.0627317564,0.702851291
0,0.0513105508,0.0140556175,0.144642535
0,0.0142417403,0.00926698101,1.91700878e-06
0,0.0259986979,0.262486648,0.330703133
0,0.0470071454,0.0584586389,0.00125599547
0,0.00411493157,0.0298128661,0.676715351
0,0.192783903,0.0305522504,0.00310859401
0,0.207732786,0.0386177917,0.466114385
0,0.096244594,0.0174340904,0.0116150834
0,0.103368697,0.00283941624,2.59804386e-05
0,0.121097811,0.446857238,0.0135082533
0,0.0627004343,0.0327907346,0.0367808092
1,0.189383886,0.376052939,0.646618778
1,0.0122649512,0.201793803,0.917145103
0,0.0464177484,0.138914877,0.000930917919
0,0.492181933,0.00245365898,0.000171216229
0,0.131482305,0.000176022941,0.00393735806
0,0.225126831,0.393587265,0.0249952688
0,0.0459162787,0.195203272,0.00529060987
0,0.044714458,0.0143526036,0.114901857
0,0.00397719061,0.000161475357,0.0110100819
0,0.501428582,0.00174870809,0.0252604377
1,0.297314193,0.0650253745,0.0604655067
0,0.0569422252,0.0195347374,0.0723047511
0,0.0929729341,0.00177436301,0.0359433169
0,0.062958163,0.000924365341,0.00319026863
0,0.0275492203,0.0204838079,0.0129364557
0,0.0929859157,0.00486350274,0.00873882951
0,0.0216535063,0.0294787512,0.00157611026
0,0.459984727,0.0536666412,0.00196835812
1,0.739092834,0.592102151,0.0349200195
0,0.0482479658,0.402284,0.000757112393
0,0.0571916069,0.0159047122,0.132440026
0,0.257391748,0.591884015,0.00191253332
0,0.0267385477,0.20734603,0.00584412409
0,0.315309027,0.0512392707,7.47663412e-07
0,0.00320752613,0.389951289,0.00690290809
0,0.0311748937,0.00338805346,0.00911256378
0,0.0320558632,0.776795369,0.0500044801
0,0.00659397346,0.0351122392,0.0275214061
0,0.0322192529,0.279029872,0.000243712323
0,0.02237381,0.0608632783,0.00231819717
0,0.187620709,0.00532263124,0.00660222432
0,0.916896127,0.244023721,9.64738891e-05
0,0.303230992,0.112057642,0.000179017645
0,0.223652057,0.0210813197,0.0126336273
0,0.0265443543,0.18578315,0.015315304
0,0.157801499,0.092100812,6.37643596e-05
0,0.103574538,0.0557941873,0.00378696544
0,0.024107208,0.0535857763,0.0223569893
1,0.305182119,0.172527191,0.989072466
1,0.163568641,0.0297200815,0.992608076
0,0.550223118,0.00939438064,0.000940248298
0,0.094254105,0.218322136,0.001281455
0,0.152814468,0.0198487761,0.00479903498
0,0.00421038155,0.055810726,0.00287495755
0,0.169132311,0.0125094976,0.00341972009
0,0.0644955736,0.0925307885,0.000179675928
0,0.0390356536,0.00228619167,0.0167488249
0,0.62561717,0.0127399863,0.00866905156
0,0.37085249,0.00902582852,0.000444070202
0,0.61961611,0.151412208,0.000307538972
0,0.597749784,0.620600771,0.00234709521
0,0.0371561999,0.385446083,0.00216067199
0,0.0888318127,0.0151543527,0.000566048921
0,0.279527122,0.042141851,0.00718446861
0,0.0233507944,0.140995891,0.000794843458
1,0.150786599,0.48818942,0.736939041
1,0.482095673,0.621113076,0.69519245
0,0.0705472087,0.0331134442,0.0168326944
0,0.566011445,0.00772541109,0.803859091
0,0.0462766863,0.021623976,0.391761909
1,0.601195,0.222713356,0.99631048
0,0.0799699106,0.169959449,0.000127628014
0,0.277682638,0.198448925,0.00566501566
0,0.405261645,0.000434488136,0.0726173508
0,0.144229618,0.0165431283,0.427662353
0,0.0138513452,0.0262143214,0.0753115584
0,0.25313921,0.0520300164,5.1070974e-05
0,0.00596706806,0.0152346918,0.0144149454
0,0.616860749,0.0172694039,0.00312898291
0,0.127174047,0.00733300816,0.03170961
0,0.0520300435,0.678800844,0.0234137079
0,0.149833875,0.255059445,0.00320411335
0,0.667735648,0.104201742,0.00159277711
0,0.254402861,0.00572403064,0.000276957224
1,0.0366787788,0.292908118,0.99984594
0,0.245393031,0.020431018,0.000481556161
0,0.930390684,0.014645496,0.00372176411
0,0.0677795724,0.000598278539,0.32354813
0,0.018631323,0.600139405,0.0254541078
0,0.0785321325,0.000529872102,0.000290072181
0,0.123036875,0.00202549323,0.00105577924
1,0.538858432,0.90850334,0.998438936
0,0.320952336,0.0917282224,7.14422875e-05
0,0.254306895,0.000574522901,0.103016424
0,0.286468176,0.122327729,0.0251643686
0,0.656303068,0.0255116141,0.0110285387
1,0.429966682,0.231127407,0.402872945
0,0.104963727,0.034016355,0.775609194
0,0.0847067419,0.00499345116,0.000100583037
0,0.0158802058,0.0350644035,0.0742562098
0,0.240329025,0.0272675996,0.103618527
0,0.0363777833,0.00576537232,0.00425943329
0,0.00538501082,0.0307158542,0.14174578
0,0.389756102,0.0479886937,0.00145269074
0,0.0692004619,0.000579702998,0.0391475831
0,0.16481769,0.248992001,0.0545553514
0,0.0414695132,0.051908023,0.0115357482
0,0.079032813,0.0684504372,0.000345371023
1,0.0283049722,0.30478469,0.0811222908
0,0.0249258239,0.163246155,0.263898335
0,0.112890999,0.0858038332,0.000782630132
0,0.0322028778,0.0235082832,7.96897311e-05
0,0.0486709862,0.0600658315,0.020719312
0,0.104159535,0.00972259023,0.372478782
0,0.105883512,0.0113403803,9.20278658e-05
0,0.586069977,0.0152888709,0.205785955
0,0.0480961554,0.512341328,0.002366545
0,0.0726213916,0.125044053,0.00132942587
0,0.507852466,0.00474197367,0.165550829
1,0.0469767899,0.550697201,0.803621584
0,0.0218652617,0.0134090886,0.00232494156
0,0.141378748,0.00107983798,0.00252644905
0,0.178460256,0.0200930261,0.0159952402
1,0.050780586,0.766348723,0.839867809
0,0.146765498,0.031379112,0.0105967939
0,0.314739051,0.0401546731,0.0789867228
0,0.163281396,0.0171668928,1.88282307e-05
0,0.0758306456,0.0238530254,0.00307672959
0,0.0234962532,0.0812653098,0.00223535765
0,0.211135865,0.395887596,0.0128653062
1,0.106692651,0.747681223,0.223008933
0,0.312164371,0.0663856799,0.00248375895
0,0.0157816774,0.0418230532,0.0131768075
0,0.143770763,0.000337396927,8.66740245e-05
0,0.0109736371,0.0160956363,0.214696428
0,0.0542482645,0.0323217922,0.00158682389
1,0.389360672,0.00487394852,0.384946279
0,0.0715879513,0.0228671714,0.000977023866
1,0.195509539,0.950349785,0.79042796
0,0.290020886,0.240723036,0.497398372
0,0.0672465617,0.0215595006,0.000145545979
0,0.267704177,0.00580767875,2.27554473e-06
0,0.263354738,0.0343941777,0.00168864452
0,0.0927359756,0.004887022,0.0207196308
0,0.425838131,0.0292047141,0.0009510647
0,0.00355941933,0.0010730241,0.0102716123
1,0.218837145,0.349128134,0.700056724
1,0.0386444686,0.191832548,0.0112523665
1,0.165813917,0.947753635,0.999127287
0,0.00624700343,0.0337859522,0.0357600666
0,0.0545838831,0.0625147472,0.783768387
0,0.0473092958,0.795340059,0.00292435974
0,0.0382026365,0.081613898,0.110163482
1,0.132520802,0.106086162,0.0725039304
0,0.0545462626,0.146357664,0.001436486
0,0.0363979704,0.00429120378,0.00597859895
0,0.00684147521,0.536115559,0.075593804
0,0.692246346,0.0259254332,0.000569826273
0,0.174627655,0.0610701974,6.36776709e-05
0,0.0107767447,0.00103293316,0.00442126247
1,0.0828656265,0.602653719,0.285503678
0,0.0045214862,0.00108361941,0.0182775643
0,0.19438074,0.0125529713,0.0124506131
0,0.0353669079,0.00590156225,0.335905901
0,0.00175121672,0.00906155039,0.0630310346
1,0.242006127,0.0120576761,0.684854737
0,0.849064232,0.0343781799,0.000224466096
0,0.00872754022,0.0690207152,0.0315842106
0,0.298973494,0.220761857,0.0119335026
0,0.151328248,0.0473690078,0.00861053712
0,0.148175811,0.040058069,0.0290843752
0,0.0305909447,0.0409706108,0.0342790971
0,0.195998894,0.402647082,0.00268248017
0,0.121525902,0.00691122665,0.00676899096
0,0.499085602,0.0687253496,0.0408864946
0,0.428562303,0.00173849885,0.00896802688
0,0.02439096,0.0115353305,0.00456172865
0,0.00544896179,0.1738382,6.63347728e-05
0,0.345843228,0.156197738,0.00191852451
0,0.203835524,0.101576598,0.000715513942
0,0.0155337848,0.0600349114,0.000466266656
0,0.267311138,0.0603302775,0.000310664624
0,0.0230360395,0.00116819205,6.34916149e-05
1,0.636176888,0.174436009,0.357929256
1,0.863047591,0.088152597,0.140122736
0,0.121594518,0.00989782503,0.0547696245
0,0.0465372663,0.339092845,0.0012498672
0,0.100604616,0.0819205533,0.00698922439
0,0.0758081328,0.0182604817,0.00022957966
0,0.142811229,0.00311679639,0.0413827877
0,0.171202435,0.0614716575,0.123195283
0,0.0109428952,0.180467139,0.0218251137
0,0.095557961,0.00638390896,0.0134420389
1,0.411236529,0.244229753,0.983227914
0,0.0369080085,0.065102017,0.211448644
1,0.300495125,0.248624773,0.151271219
0,0.087058665,0.0270463442,0.00463604982
1,0.127716071,0.00520734976,0.945974661
0,0.0293123272,0.00327883415,0.000196713769
0,0.703008499,0.0669332173,0.123326101
0,0.0580174966,0.0526382934,0.11488856
0,0.0218370573,0.0541039452,0.153711083
0,0.619323731,0.0489037828,0.000173741202
0,0.0155882788,0.347978401,0.00143494302
0,0.0782426233,0.282086064,0.000638923876
0,0.235092869,0.00256269288,0.0713725792
0,0.208370512,0.264014612,0.00264223917
0,0.235068581,0.342966036,0.481532035
0,0.0483955224,0.00150676735,0.000660154186
0,0.206027273,0.00123319499,0.00452018747
0,0.116710692,0.279143386,0.000145891403
0,0.056983058,0.0106055728,0.00575105657
0,0.147519008,0.363077533,0.000436065117
0,0.0630930079,0.0065066211,0.00321591939
0,0.0908777127,0.00330847646,0.0151435313
0,0.0755304828,0.724931101,0.219044684
1,0.12304526,0.14702526,0.991621538
0,0.00589518043,0.0395967289,0.218203693
0,0.00563931202,0.622902391,0.603604329
0,0.278249886,0.00847552875,0.0197312328
0,0.0876491208,0.00758439099,0.0325549654
0,0.00131312819,0.321530919,0.00727861544
0,0.0981528544,0.00567987584,0.082697662
0,0.0437433667,0.010117657,0.0947571102
0,0.0453717731,0.0184643055,0.0147374052
0,0.218995239,0.061490186,0.62306599
0,0.029821603,0.0372268585,0.000168868544
0,0.437464603,0.0142273837,0.224858913
0,0.186368263,0.0168963825,0.0119862861
0,0.204266873,0.0616357059,0.00228166887
0,0.558891674,0.0113321334,0.000593803585
0,0.00726206556,0.00975090323,0.000605747777
0,0.00491495531,0.0432830905,0.219250722
0,0.125707319,0.00570688432,0.00216218442
0,0.141068713,0.0932841543,0.0332615098
0,0.390610063,0.00658857229,2.05437329e-05
0,0.0696107524,0.82423012,0.168357116
0,0.108794414,0.0376823109,0.000343646465
0,0.445026232,0.117602225,0.000368123828
0,0.23263857,0.0048812136,0.02436315
1,0.77656871,0.878113762,0.286087524
0,0.0364327308,0.134455943,0.00162936775
0,0.0441653191,0.000808506547,0.313409349
0,0.366477793,0.0642988345,0.000295935576
0,0.164880171,0.100951687,0.00504512002
0,0.096331528,0.00940833544,0.000195778791
0,0.479662388,0.0231066549,0.00186873032
0,0.284501553,0.39054946,0.0113647208
1,0.194900957,0.0594300232,0.480543547
0,0.0171088754,0.0156797359,0.000982140693
0,0.576377589,0.144985801,0.00130109837
0,0.0113331961,0.0716586687,0.000767300778
0,0.301812953,0.158286737,0.227054356
0,0.054774203,0.00791132615,0.0582651688
0,0.0808366685,0.456530568,0.00209899233
0,0.0154141072,0.0169232028,0.000414146003
0,0.20258072,0.0171020915,0.0522698504
0,0.596850238,0.0692819597,0.140291167
0,0.112061986,0.0871502752,6.5943884e-05
0,0.125684503,0.00164029196,0.0660559252
0,0.0460651311,0.0436439371,0.0574223658
0,0.0338886275,0.000719290327,0.0319599482
0,0.541631676,0.0164906109,0.00368364984
0,0.119859563,0.0119653446,0.00174645256
0,0.00425290332,0.210065443,0.0182149807
0,0.396579996,0.00896096626,0.0155652807
1,0.122045913,0.467598064,0.186219034
0,0.31743548,0.0024298615,0.0546824397
0,0.0992219306,0.0529402462,0.00632668713
0,0.294774003,0.0190256077,0.0175041662
0,0.23562254,0.0312814577,0.0108019198
0,0.0102263018,0.238928892,0.000593122037
0,0.0847169236,0.00986332826,0.021211686
0,0.140185001,0.0811378156,0.00202769594
0,0.438177738,0.195726573,0.000634519914
0,0.134551719,0.00702958886,0.202301848
0,0.893249054,0.169862727,0.880610137
0,0.456330579,0.0724652375,0.00111448112
0,0.0823697791,0.0100498331,0.00361756709
0,0.0705340269,0.0193430311,5.26389531e-05
0,0.0282609594,0.606007971,0.00783880929
0,0.162317799,0.00234455852,0.0300295283
0,0.169616927,0.00152902157,0.010622977
0,0.00526702564,0.0328671463,0.0178064459
0,0.451497177,0.0130718008,2.60692632e-05
0,0.0536660081,0.000917238998,0.196410194
0,0.123948205,0.0123963472,0.0691936444
0,0.0311553799,0.0111822447,0.0153969211
0,0.0892218853,0.000466116769,0.319792786
0,0.0487112162,0.126416921,0.000503093797
0,0.249709579,0.0136024206,0.00619124747
0,0.0533530156,0.1379974,0.000255471458
0,0.29058048,0.0105746121,0.0436075109
0,0.0120113195,0.0834658017,0.00320922828
0,0.166546406,0.00206012852,0.00850431438
0,0.639799807,0.370561869,0.00345441881
0,0.14818905,0.0354510682,0.0519425878
0,0.138515104,0.0760077002,0.000673248276
0,0.288344107,0.604354189,0.0764596617
0,0.0133726266,0.161290483,0.00861636969
0,0.0632284967,0.0219382534,0.00743975981
0,0.0733450522,0.00795862534,0.00178821066
0,0.0357136301,0.311679998,0.00401568336
0,0.56485884,0.0244351271,0.000811817778
1,0.515694297,0.0995785585,0.247684774
0,0.0580933145,0.00861824019,0.00241249713
0,0.639527497,0.0507579767,0.105559589
0,0.143362717,0.0625953124,0.00088995686
0,0.17663771,0.677663038,0.000346578037
0,0.0517795549,0.320391152,0.187099861
0,0.569912793,0.000532915481,0.00156189603
0,0.106269115,0.0345691746,5.2061682e-05
0,0.0581402242,0.298761016,0.00123174841
0,0.162541405,0.0608314369,0.0103916262
0,0.00175536773,0.0209769626,0.121039403
1,0.647750928,0.670885341,0.922461857
0,0.100627865,0.00379886565,0.000881951825
0,0.0166251317,0.0811566294,0.00304443623
1,0.591498448,0.0470181803,0.426859955
0,0.0656676366,0.458156415,0.0122839535
0,0.0286940904,0.00572847573,0.346617829
0,0.0644064999,0.00135545815,0.00237811241
0,0.108318104,0.0137697283,0.0644453289
0,0.0663572204,0.0764345546,0.00182368278
0,0.588803586,0.0516425428,0.00299522107
0,0.0545203003,0.406072055,0.000362170028
0,0.0297156403,0.27233265,0.000273700459
0,0.464505328,0.00998456969,7.18361321e-05
1,0.269804402,0.81863183,0.998912015
0,0.538402404,0.0725278525,0.00179597946
0,0.061912232,0.00100526116,0.0259629257
0,0.00346110877,0.0573800612,0.00255481999
0,0.0151477166,0.00228200294,0.0484758466
0,0.0946903425,0.00161830732,0.124474321
0,0.0161208381,0.114954561,0.00150841548
0,0.104000573,0.122839417,0.0199495135
0,0.155593059,0.0533731718,0.000129545913
0,0.0503766069,0.00170190848,0.0151860678
0,0.0325299919,0.229923014,0.0172921809
0,0.336074401,0.00193815371,0.00943288016
0,0.119164586,0.0226126019,0.011195611
0,0.0689769471,0.000372640154,0.0264209506
0,0.00628725904,0.788022665,0.00776527425
0,0.0360347384,0.0897924354,0.000275934805
1,0.0218543159,0.128768266,0.966592998
0,0.00366031382,0.0156995764,0.000958441286
0,0.011016528,0.0237292408,0.019031808
0,0.00651758015,0.0664792724,0.185424614
0,0.0250711343,0.0464807686,0.00095804876
1,0.738829001,0.968946343,0.871603359
0,0.130861401,0.0131124969,0.0976605541
0,0.0145641833,0.0218821317,0.0303287535
0,0.194063468,0.0579938857,0.117667002
0,0.0533549338,0.00228023996,0.00317788812
0,0.0335755649,0.0265112009,0.00196953044
0,0.0564990471,0.23268597,4.64615544e-05
0,0.0231248971,0.112156361,0.00241272289
0,0.0262836316,0.526374086,0.00107775688
0,0.202540927,0.022968556,0.0080217094
0,0.0607275186,0.0623982101,1.55902996e-05
0,0.571555054,0.0843643798,0.132195621
0,0.175266723,0.00426153704,0.000568854251
0,0.0583572069,0.00704543678,4.67437603e-05
0,0.1801022,0.0124339168,0.00159324715
0,0.0639118551,0.282441389,0.058368866
0,0.420981286,0.00929201675,0.000920512894
0,0.0424607851,0.0866990532,0.00070309741
0,0.493009333,0.255763364,0.46999973
0,0.317763962,0.00973057659,0.0405009051
0,0.047655693,0.0334920107,2.94885501e-05
0,0.0659991428,0.0258662154,0.163307787
0,0.127205721,0.0743802302,0.0616113517
0,0.34761454,0.0180682085,0.00122425897
0,0.356028653,0.029508936,0.0210633393
0,0.0190388869,0.102753998,0.00832952145
0,0.0428259205,0.00582882403,0.0015808882
0,0.0339536222,0.0341569992,0.0178380414
0,0.0158013822,0.012268047,0.00202263135
0,0.223006122,0.00346573561,0.000415668152
0,0.253556117,0.0639356774,0.155473256
0,0.144160396,0.659906264,8.02820769e-05
0,0.0186321321,0.00249640829,0.000890291616
0,0.0209565804,0.0177242143,0.0337209651
0,0.0308845755,0.0287396718,5.32411821e-06
0,0.659894347,0.137543144,0.0178891884
0,0.01423037,0.00769872488,0.263090522
0,0.481935,0.000231970368,0.0142304618
0,0.125697695,0.151947368,0.000722715335
0,0.00938751797,0.00180917643,0.0292126613
0,0.177264309,0.00406085041,0.36234228
0,0.0477377308,0.00343471949,0.0426003442
0,0.0543428912,0.353142003,0.0205880261
0,0.0191700247,0.0462637692,0.0151498001
0,0.223266829,0.00788785689,0.00372921697
0,0.150613431,0.00722155808,0.236222595
0,0.0187190478,0.0123668028,0.066204217
0,0.306608729,0.48177254,0.00121726197
0,0.0503873517,0.487258996,0.000155351886
0,0.0445581345,0.000820790945,0.373253657
0,0.0957539561,0.0207690974,0.0246551588
0,0.0580938751,0.0147392331,0.00734156794
0,0.213362445,0.00906525108,0.00543873075
0,0.296041902,0.343914559,0.0671130898
0,0.0286794505,0.00051255583,0.00937318681
0,0.0978021382,0.0141322917,0.00154838702
1,0.308850541,0.128544297,0.412276561
0,0.0253359223,0.134042066,0.0209496232
0,0.0624498253,0.0080111804,0.0215494435
0,0.0801696342,0.00597425579,0.232208191
0,0.0690434109,0.0112293097,0.0771618316
0,0.139957592,0.102585889,0.000307989912
0,0.222474108,0.263542802,0.0517270287
0,0.106145413,0.00552392513,0.00374445871
0,0.0215260468,0.00380564403,0.00483715808
0,0.0929683474,0.0136048718,0.0100942052
0,0.0112355154,0.00333023759,0.285473861
0,0.0263394426,0.00101892822,0.00670837703
0,0.755171526,0.347571695,0.00128452365
0,0.504213203,0.000538399497,0.000327498715
0,0.0289965658,0.0447317369,0.000980663315
0,0.00471625346,0.0178893275,7.89851799e-05
0,0.859425885,0.0573105861,0.00195908512
0,0.00845119916,0.157653344,0.000816877784
0,0.0905206675,0.00310884507,0.0113870085
0,0.0448333446,0.106601719,0.00428137845
0,0.746496895,0.971362286,0.124379237
0,0.0194506509,0.368345137,0.000714992453
0,0.738891881,0.0392304816,0.0409330864
0,0.197951735,0.000835646432,0.0259852452
0,0.193961509,0.0558230839,0.000573343525
0,0.0577346957,0.364752585,0.000169265196
0,0.0203034441,0.00805136232,0.0515126197
0,0.0827576023,0.106442706,0.00169159746
1,0.213213722,0.796176832,0.973754378
0,0.0700764344,0.000145163946,0.0284568146
0,0.0285454904,0.701132038,0.00921555495
0,0.294367561,0.0620724573,0.000519693338
0,0.00783370847,0.586651657,0.0556298965
0,0.0965869249,0.0563140737,1.16754093e-05
0,0.0859679436,0.0925992924,0.000324452536
0,0.427345051,0.00906119598,0.0734480712
0,0.011130212,0.652349269,0.153627734
0,0.0258308814,0.00202995616,0.0282136296
0,0.266966896,0.50545921,0.000703086259
0,0.0876246869,0.25436661,0.00101408722
1,0.231514079,0.772325752,0.858602432
0,0.148427803,0.0304026034,0.428063681
0,0.0458856797,0.0503565402,0.0226934684
0,0.37373544,0.000761295182,0.0089098036
0,0.0987918715,0.0581356625,0.00794236125
0,0.0533330974,0.166105039,0.00253038494
0,0.728355455,0.000143576666,0.00223853345
0,0.0145462089,0.0279397398,0.35659274
1,0.399297335,0.79954791,0.974949723
0,0.0523166718,0.00534649423,0.35195385
0,0.0207935166,0.158046802,0.0372166211
0,0.0271759955,0.0110034668,0.000471752894
0,0.759283619,0.0531278782,0.0252136172
1,0.366648939,0.341708973,0.947727714
0,0.0310471359,0.240183178,0.0178693536
0,0.265801666,0.00533773758,0.625694053
0,0.377152079,0.0541579182,0.359717749
0,0.0589658251,0.00860258379,0.00374474736
0,0.00123712926,0.0211357792,0.000451448605
0,0.0411231615,0.632089822,0.00186057158
0,0.214882139,0.00287637832,0.000245857272
0,0.446079604,0.785246482,0.0180804653
0,0.0230287109,0.00527325656,0.00339653897
0,0.0680034863,0.440063291,0.0136579662
0,0.039622837,0.00745389061,0.0924872158
0,0.0147547973,0.00893265129,0.0659662026
0,0.189066554,0.0111566983,0.00214687982
0,0.00803836103,0.339977715,0.0114949146
0,0.090531128,0.0133552946,0.00461064188
0,0.0153938608,0.238424946,0.162150916
0,0.146026055,0.471810185,0.000686669313
0,0.0710925999,0.00276014795,0.000436570645
0,0.396813213,0.000228638953,0.00086460931
0,0.876861418,0.00146075515,0.023130445
0,0.301816745,0.457750973,0.00212256955
0,0.396643869,0.402800899,0.0307200701
0,0.0237413069,0.153344973,0.0228540469
0,0.0981363337,0.247573506,0.000609771029
0,0.0245648351,0.00465710858,0.000684830019
0,0.0376865263,0.666048881,0.00115989403
0,0.117596801,0.00310373131,0.0595055059
0,0.346974465,0.0204384293,0.0365213551
0,0.0111065002,0.615379228,0.0102501516
0,0.0247129062,0.134651646,0.00422841392
1,0.0473302225,0.0253161596,0.849832655
0,0.0233927684,0.00554069358,0.00295851528
0,0.259207056,0.0251165557,0.16562231
0,0.0863115745,0.0238313423,0.0233105396
0,0.102862367,0.0484625669,0.0473399295
0,0.348518185,0.00418852171,0.397788834
1,0.115615732,0.322089097,0.998258166
0,0.0258839567,0.00483009455,0.025262193
0,0.0116990613,0.00753006519,0.000996828011
0,0.347758663,0.00104794093,0.00351357867
0,0.0453223578,0.00101911664,0.000520233565
0,0.0407118328,0.00238326136,0.447739385
0,0.31172915,0.0187371968,0.0451185453
0,0.0498714104,0.0222157656,0.000475891388
0,0.345887919,0.0281664805,0.250504046
0,0.185468212,0.182782344,0.00377365834
0,0.3459165,0.172059619,0.00181581779
0,0.109117117,0.721315667,0.00625371502
0,0.195479105,0.122478654,0.00351556658
0,0.16592735,0.0170247189,0.00518925222
0,0.286378585,0.524083551,0.0513072132
0,0.0460924132,0.00263031233,0.199995264
0,0.232010398,0.00423028314,0.000266717394
0,0.00956686712,0.567669354,0.0165408306
0,0.0798723299,0.00319807354,7.28921769e-05
0,0.189164495,0.0151652564,0.00245861995
0,0.0123836546,0.0419897123,0.00254566606
0,0.267041432,0.323508536,0.00324127204
0,0.016919458,0.231690469,0.0199202863
0,0.127325377,0.00317415555,0.00260959361
0,0.00652390805,0.151113455,0.00933492237
0,0.042983929,0.747106908,0.00600616706
0,0.137733553,0.0238394387,0.0351275477
0,0.0536482236,0.0122592891,0.0146545771
0,0.108305291,0.506204537,0.00277888879
0,0.114503515,0.178997714,0.208569233
0,0.0484175635,0.000976099064,0.000125932484
0,0.0198458833,0.0139622645,0.0174437975
0,0.0151558361,0.0439946372,0.029443046
0,0.0224516153,0.0118282386,0.000967035308
0,0.093036091,0.0303680197,0.00239524535
0,0.0905535426,0.0521271733,0.0849841434
0,0.0190805598,0.0453934012,0.0322190157
1,0.399321923,0.600514004,0.506502331
0,0.164231374,0.0927729651,0.25292992
0,0.0222053125,0.0173730333,0.00802949049
0,0.00507374631,0.00597117546,0.220330114
0,0.13560931,0.0150080941,0.000397715518
0,0.181759135,0.00584281694,0.0912633633
0,0.0217050492,0.0201189191,0.000423626747
0,0.0569299281,0.00815366537,0.131029915
0,0.0652025022,0.00257110851,0.000603657456
0,0.170456549,0.0171519004,0.00560752989
0,0.1053263,0.0206522854,0.00776771041
0,0.270767808,0.0737508875,0.000432072347
0,0.0596862588,0.519867654,0.400218107
0,0.0243717257,0.00110032238,0.00821728668
0,0.0105481705,0.000885456835,0.00802022195
0,0.114604467,5.90684138e-05,9.85875573e-05
0,0.0428262278,0.568123733,0.0167258953
0,0.032306505,0.708930127,0.00875956393
1,0.19893683,0.318993233,0.983714944
0,0.0598624355,0.0792950481,0.174987194
0,0.0713914407,0.348132445,0.00308397378
0,0.164593534,0.00123000954,7.63540879e-05
0,0.0923261602,0.0650683691,0.0034403984
0,0.0088985576,0.0618702089,0.856942183
0,0.0450524666,0.01232689,0.00516565722
0,0.221134831,0.00578343074,0.0130511503
0,0.168625562,0.000519443666,0.0119509664
0,0.0206641418,0.210554707,0.00468939351
0,0.0256398657,0.164375346,0.000269566964
0,0.0819026449,0.190311965,0.204471836
0,0.101587038,0.0531725781,0.000247997025
0,0.128801864,0.0149879966,0.000662500685
0,0.596857792,0.0316598371,3.8400024e-05
0,0.812760887,0.00130909066,0.0623585779
1,0.505688292,0.351665405,0.959536678
0,0.00910073017,0.0137518433,0.010144992
0,0.0816217775,0.0634485342,0.0153399112
0,0.0453705476,0.889389356,0.00627401946
0,0.185064899,0.0382001367,0.413275888
0,0.15742783,0.118880647,0.00356445013
0,0.128308234,0.00820822,0.0186220979
0,0.164235521,0.92294622,0.00321216802
0,0.130875313,0.0799407243,0.00155036969
0,0.224211729,0.00351585935,0.5999986
0,0.0417071581,0.0242111297,0.628276769
0,0.0973778873,0.00246934233,0.00984719418
0,0.00926027349,0.00731641815,0.105898967
0,0.0841838793,0.794877067,0.0157949953
0,0.0952580201,0.0444765015,0.0153112075
0,0.0269843298,0.000196305311,0.00752764692
1,0.254323882,0.432284424,0.122703704
0,0.0170416053,0.0193416315,0.265656753
0,0.206905025,0.0145571456,0.0231589972
0,0.0624076026,0.0442482832,0.00534688825
1,0.376120147,0.283472992,0.336187415
0,0.0528226901,0.00826063246,0.0165161908
0,0.0771054121,0.0264377616,0.00033069212
0,0.0843097299,0.0393597781,0.0857912535
0,0.049271352,0.0393421804,0.533353981
0,0.0151573747,0.12747463,0.0410333261
0,0.128459113,0.0635448979,0.0553878394
0,0.136227989,0.0202386948,5.08831399e-05
0,0.123140274,0.0224083903,0.000736196618
0,0.521966979,0.101577886,0.111309282
0,0.0445112957,0.143784032,0.000944311058
0,0.599744337,0.106963231,7.56121269e-05
0,0.114839896,0.0362521884,0.141291174
0,0.134360723,0.0338092383,0.00104301144
0,0.0284950242,0.422935168,0.00863851437
0,0.525416557,0.102868527,0.157919806
0,0.163585122,0.136393361,0.0175722367
0,0.2185597,0.0103052798,0.0114622283
0,0.0167739844,0.115525422,9.55595867e-05
1,0.395629754,0.963099686,0.446374146
1,0.598651828,0.630155969,0.993664926
1,0.123817982,0.627116649,0.993029167
0,0.0945868806,0.0146330658,0.000327640723
0,0.0215031307,0.0110813242,0.322356221
0,0.103688659,0.00256869264,0.00112031901
0,0.0551990264,0.0670708786,0.000112632595
0,0.00597334781,0.000570827969,0.0235667106
0,0.00861724529,0.505024301,0.00334092549
0,0.907626513,0.00152311638,0.00121494364
0,0.264891883,0.29649125,0.000102031677
0,0.046031754,0.0124037581,0.000206769286
0,0.537669411,0.0322079757,0.000159811066
0,0.557724679,0.0138743274,0.0804865168
0,0.296509326,0.0183268708,0.159008913
0,0.0142833074,0.068819856,0.144695277
0,0.36630919,0.909501372,0.00192193603
0,0.538958471,0.120469428,0.00795343712
0,0.165833317,0.0139396011,0.00017059809
0,0.209406323,0.518742738,0.0571496577
1,0.106494947,0.00640252391,0.259345712
0,0.427099002,0.00118981079,0.00167818961
0,0.0429209659,0.0715243131,0.00330015891
"""]
if __name__ == "__main__":
    main()
