"""校准曲线  /  Calibration curve   ·   calibration
分类概率可靠性
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_calibration.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   wash   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   balance   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   tide   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
参考入口  https://scikit-learn.org/stable/auto_examples/index.html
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
        "seed": 1132341173,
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
        "seed": 1517778447,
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
        "seed": 762332825,
    },
]
KEY = "calibration"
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
1,0.751983009,0.8836925,0.976826813
0,0.695069758,0.0717922479,0.00349287158
0,0.48607836,0.162720983,0.126583278
0,0.339976823,0.17593495,0.00123713677
0,0.229358571,0.473013275,0.00573978805
0,0.635625107,0.291047594,0.448630806
0,0.391028045,0.491324938,0.0112944318
0,0.800155431,0.0744202391,0.00549213067
1,0.243723935,0.909124144,0.692071268
0,0.650257929,0.369695905,0.200879661
0,0.259225883,0.0289426675,0.00317849114
0,0.838075943,0.430999146,0.0175161574
1,0.852053985,0.970190049,0.933109372
0,0.756597496,0.775133793,0.203969766
0,0.226139047,0.0434155522,0.00246190898
1,0.735241297,0.521730475,0.951221977
0,0.206131867,0.379959689,0.0240131823
0,0.244144595,0.54312435,7.53667365e-05
0,0.0687960977,0.415775252,0.0612940742
1,0.890444607,0.124248269,0.516450116
0,0.170397903,0.630012062,0.0515546929
0,0.0248467931,0.115157798,0.00434263257
0,0.103849144,0.907089235,0.00941388782
0,0.24547632,0.108164862,0.0218736438
0,0.131848995,0.0126865546,0.190695771
1,0.794477773,0.769356135,0.854184626
0,0.364332332,0.296463712,0.00656046399
1,0.36863919,0.918201954,0.986598894
1,0.161222854,0.786200165,0.877773331
1,0.760031545,0.969968884,0.857778084
1,0.972552668,0.939077373,0.863007545
1,0.239057737,0.658719667,0.477382676
1,0.729668058,0.802536172,0.991342785
1,0.913832635,0.217860769,0.985940004
0,0.0739188134,0.595697475,0.00152227873
0,0.460288517,0.0288642809,0.0005979939
0,0.624292502,0.0915047127,0.0630605735
0,0.703869347,0.15594614,0.183014032
0,0.453382456,0.0947330839,0.0626360849
0,0.185768672,0.161285322,0.0893613671
0,0.751235387,0.0189853199,0.00522305634
0,0.446656899,0.215659274,0.333493499
1,0.744485809,0.432913874,0.877160601
0,0.198823445,0.016611003,0.00850117393
1,0.887963744,0.890752177,0.976632378
1,0.0398481629,0.897122988,0.974269266
0,0.292198321,0.356371883,0.00105840377
1,0.737279368,0.872810436,0.799742659
0,0.851491403,0.117131601,0.64679315
1,0.0910459462,0.978095023,0.850601137
0,0.0147128222,0.412530497,0.00700665409
1,0.804951102,0.24802528,0.763574202
1,0.62743449,0.903509085,0.985391052
1,0.653035945,0.954499076,0.998299632
1,0.39747378,0.970076816,0.885202695
0,0.326898143,0.187598647,0.0413365619
0,0.608476167,0.2145199,0.253824464
0,0.61702322,0.609903863,0.00254350981
1,0.865870915,0.919813948,0.957852892
0,0.592158128,0.443778851,0.197284918
0,0.422597416,0.101151579,0.185024687
1,0.939562679,0.940216856,0.994182911
0,0.182489441,0.00649919467,0.523732006
0,0.887504275,0.436455679,0.00185237782
0,0.388325214,0.090760519,0.853122573
0,0.282026013,0.064369761,0.000346501859
1,0.318766119,0.866909961,0.99553307
1,0.966819616,0.992861589,0.629106634
0,0.547625099,0.142930452,0.00628446934
0,0.219509179,0.0846484343,0.0291602315
0,0.401387357,0.660598671,0.223872944
1,0.646692134,0.135423217,0.567819542
0,0.495159154,0.744652572,0.77034058
1,0.17098515,0.981173961,0.946064498
1,0.277678503,0.422781601,0.846472556
1,0.901762977,0.972640758,0.441627105
0,0.0243030334,0.50553868,0.0842128786
1,0.415527413,0.455094637,0.75311105
0,0.0792865564,0.370244029,0.143957731
0,0.179206146,0.0876107673,0.268974081
1,0.0770561354,0.910964836,0.933383278
0,0.118668364,0.00639985819,0.0490567736
0,0.358343977,0.0192863088,0.000218619343
1,0.537764997,0.115777299,0.995668904
0,0.180385588,0.418302768,0.00442403379
1,0.890885386,0.934196967,0.98284429
0,0.0581299191,0.107817658,0.104852937
1,0.746770253,0.930696517,0.77434727
0,0.531716695,0.0440672694,0.00108086241
0,0.0395997852,0.693594106,0.204169188
0,0.475197904,0.411042882,0.0986231391
1,0.464931653,0.669338847,0.570605405
0,0.5272283,0.108916917,0.175850106
1,0.665552351,0.898997283,0.937027007
0,0.200981313,0.260758794,0.00367418538
1,0.488563593,0.982595817,0.954878437
0,0.307815715,0.0390766562,0.0389918491
1,0.462580883,0.989063935,0.987353237
0,0.116723676,0.748443719,0.598199219
1,0.821975663,0.980847455,0.999756888
1,0.676981031,0.809259385,0.410280849
0,0.117369991,0.0739005724,0.339903593
1,0.505909547,0.866965622,0.958416718
1,0.632252366,0.825701793,0.992105281
1,0.630708893,0.865397729,0.52411741
1,0.853327787,0.840146571,0.981257447
0,0.704871449,0.215211561,0.300868489
1,0.920559031,0.871937587,0.997676276
1,0.499298622,0.922513626,0.847521434
0,0.176849962,0.119561918,0.00952345324
0,0.750905896,0.448991407,0.00406610556
0,0.210751724,0.163346738,0.0287895625
0,0.507257999,0.857416325,0.208312175
0,0.321708206,0.344203185,0.00315087662
1,0.423765595,0.331837861,0.793623838
1,0.85269706,0.714914217,0.703022747
0,0.297495568,0.335335941,0.0344133473
1,0.209766273,0.88320368,0.72377405
0,0.334364149,0.0345556325,0.00254065272
0,0.453337303,0.0625344892,0.547777387
0,0.480467341,0.281714541,0.000924218744
0,0.142425728,0.091942186,0.145961505
1,0.435947315,0.704481486,0.814774121
1,0.190888686,0.941077614,0.968013673
1,0.859167884,0.94509365,0.761954378
0,0.775597912,0.114005761,0.00224035627
1,0.489179108,0.915225045,0.92899356
1,0.429909195,0.682516352,0.997941327
1,0.579523586,0.812167689,0.840991824
0,0.277512551,0.340150677,0.0313189502
1,0.521861607,0.42362306,0.630240762
1,0.630070661,0.987941771,0.986323673
0,0.416045775,0.423398551,0.00107350247
1,0.209736999,0.7382807,0.707899961
0,0.500086344,0.346509924,0.077958229
0,0.126440271,0.0356600492,0.0187448045
1,0.629511202,0.533928227,0.998127794
1,0.415874837,0.985471866,0.864864654
1,0.523693356,0.950773586,0.718157251
1,0.523696896,0.83631004,0.935175856
1,0.156736889,0.45781576,0.996605576
1,0.0488812924,0.966374609,0.373420453
1,0.387364141,0.94874345,0.996550829
0,0.369806807,0.032069821,0.00820207485
0,0.138247959,0.0479786145,0.157642319
1,0.586805906,0.496103091,0.993481702
0,0.230407924,0.0901295842,0.24382269
0,0.144618026,0.387513973,0.0333111738
1,0.507290822,0.795772213,0.826005871
0,0.216337503,0.00818089793,0.054971907
0,0.0955474036,0.113461262,0.0976447694
1,0.579892267,0.658733755,0.997910919
1,0.211272817,0.832730433,0.979648621
1,0.393368669,0.942263769,0.749737064
1,0.397349874,0.71427703,0.987098299
0,0.749540193,0.702230059,0.000519851325
1,0.577795724,0.946854181,0.988766964
0,0.772339784,0.111069974,0.0130673867
1,0.300127031,0.664396107,0.993455579
1,0.431085357,0.633273691,0.961916782
1,0.870632448,0.973887612,0.998654952
0,0.157297441,0.0602115258,0.327347058
1,0.222906733,0.907869836,0.994889458
1,0.933180689,0.985158125,0.928623125
0,0.217319926,0.0281427949,0.00335284339
1,0.530381301,0.943091197,0.723796059
0,0.411442697,0.792716572,0.527240293
1,0.485629397,0.715572634,0.996417556
0,0.270988637,0.0182139958,0.0112270577
0,0.128256308,0.132616218,0.281520742
0,0.111806368,0.0897892174,0.0623785007
1,0.882807486,0.982307294,0.941820906
0,0.57242443,0.366883669,0.00457807232
0,0.317387452,0.0283459808,0.073293363
0,0.202576774,0.57910535,0.0175029678
0,0.22803635,0.0786283756,0.440994222
1,0.946855213,0.991221387,0.850954242
1,0.620577969,0.107709161,0.989005337
1,0.493247259,0.801442317,0.831645349
0,0.0968489997,0.0970151191,0.034157425
1,0.80672462,0.866962287,0.98594241
1,0.700839869,0.975179242,0.954931285
0,0.947796371,0.184329124,0.405575282
1,0.789300124,0.957675292,0.388563429
1,0.523182148,0.647716895,0.985492176
1,0.444418467,0.89250126,0.65837919
0,0.315383294,0.138178382,0.881036778
0,0.305011172,0.0610384557,0.225443874
1,0.825107181,0.980176675,0.986971099
1,0.784913103,0.966687996,0.336176307
0,0.31557982,0.202528523,0.0111477334
0,0.663493512,0.0216456767,0.015942344
1,0.851085159,0.530089593,0.95956273
1,0.81191508,0.802858987,0.779435101
0,0.206295096,0.117422414,0.0334832986
1,0.794534981,0.657767335,0.456398855
0,0.179433979,0.12494479,0.0338440228
0,0.634430911,0.0569164003,0.00325788606
0,0.618489748,0.216082911,0.000988981489
1,0.255426965,0.668295893,0.900822363
1,0.291492121,0.513374677,0.0632475894
0,0.233685519,0.470293241,0.0295576974
1,0.833364386,0.768781423,0.930081011
1,0.762030544,0.902261524,0.899957398
1,0.769462552,0.96838395,0.602713529
0,0.516452544,0.122308008,0.258668321
1,0.724447051,0.297598452,0.782492257
1,0.335708823,0.489129185,0.429199914
0,0.158734703,0.306213589,0.0683924004
0,0.606481549,0.0741352728,0.0261333749
0,0.281425454,0.222417484,0.135591749
0,0.34294212,0.0114233123,0.000628852099
1,0.787523375,0.730418915,0.496653474
1,0.896499201,0.90429587,0.870097491
1,0.955437656,0.929359131,0.997243732
1,0.768630911,0.0146249446,0.995454985
1,0.343040622,0.792406686,0.537474164
0,0.284672856,0.0532963442,0.001005569
0,0.270723076,0.189843555,0.0269974134
1,0.770617026,0.442139554,0.997073609
0,0.176470512,0.0269598178,0.0275091795
0,0.0632015413,0.176771909,0.0573242547
0,0.577138616,0.0244942543,0.00369847038
0,0.844703801,0.0955439138,0.0137787223
1,0.592219653,0.0808498289,0.992051818
0,0.163056157,0.268737168,0.0343176587
1,0.486235508,0.848610021,0.214175044
0,0.220787064,0.105569015,0.0297444713
1,0.918878621,0.743185927,0.87258033
0,0.112265643,0.0111178292,0.121862538
1,0.822750243,0.953982199,0.455182026
1,0.846161225,0.628450005,0.981823061
0,0.0382621923,0.0739174523,0.0187029167
0,0.545631206,0.350696293,0.224722722
1,0.452027095,0.959327612,0.998920044
1,0.527265967,0.833148595,0.929218438
1,0.635624547,0.928946785,0.893229691
1,0.854074809,0.265951377,0.933865509
0,0.945127354,0.104463961,0.78595905
1,0.58073516,0.792339132,0.788253503
0,0.722303553,0.460062242,0.0558449546
1,0.580190843,0.121351959,0.805308875
1,0.606771627,0.712758338,0.986252124
0,0.079391927,0.0541657616,0.00566020182
1,0.493537461,0.697269212,0.999661697
1,0.433343219,0.936856993,0.960089416
0,0.0623520115,0.134027782,0.00811316262
0,0.419068761,0.088017263,0.0136477847
0,0.0344343893,0.0399183764,0.013811077
0,0.0957332272,0.0944506615,0.00259103719
1,0.836849162,0.909699187,0.860062061
1,0.570989604,0.763724027,0.721969284
0,0.128197957,0.822563545,0.123639495
0,0.768188846,0.402581003,0.0860183693
1,0.622584424,0.966272857,0.719339948
1,0.389553267,0.989829901,0.969950363
0,0.0548289518,0.311575979,0.00259603749
1,0.809945578,0.967722283,0.593180311
0,0.36466729,0.119945296,0.150750609
1,0.786373086,0.413015085,0.997907988
0,0.284733025,0.35345135,0.57806931
0,0.235373883,0.0291018539,0.0060636678
1,0.906983699,0.786524733,0.941806334
0,0.34289274,0.557567163,0.0600544022
1,0.262208092,0.925561821,0.981872242
0,0.315530095,0.200307422,0.0218146583
0,0.385210296,0.54065396,0.152395949
1,0.681248,0.612224317,0.788883033
1,0.556930119,0.710693528,0.994692572
0,0.913421315,0.0405748852,0.000399093526
0,0.252750315,0.0790816351,0.138760801
0,0.0627222411,0.896782929,0.00679119667
1,0.455593481,0.956776645,0.102164749
1,0.667328982,0.376576297,0.985510596
0,0.100939637,0.182360357,0.018678267
1,0.261697257,0.0538851042,0.439251369
0,0.270980086,0.0429537414,0.0556932283
1,0.82155844,0.9734345,0.664963826
0,0.268620314,0.0852988863,0.0823403112
1,0.58243046,0.89398361,0.993120223
0,0.080621065,0.342876218,0.0376505209
1,0.810053881,0.863791724,0.928000865
1,0.613442179,0.966447748,0.859898993
0,0.230991502,0.543656176,0.00273480139
0,0.617690469,0.0626304787,0.0823242973
1,0.53948171,0.935941383,0.994277797
1,0.832026819,0.895816354,0.944186277
1,0.595600858,0.93639751,0.940125936
1,0.574722157,0.990922403,0.99972175
0,0.162912264,0.493606907,0.347922088
1,0.29159385,0.171232851,0.765138688
1,0.449734944,0.78651429,0.998934197
0,0.68221195,0.230714288,0.0874915671
1,0.764244277,0.87691294,0.955782552
0,0.687088889,0.644084143,0.143008503
1,0.728062432,0.981787949,0.997750406
1,0.911542796,0.768475802,0.746344953
0,0.797033941,0.0364375242,0.00401602042
0,0.376217282,0.0109932467,0.758744331
0,0.199715295,0.279388774,0.0119384903
0,0.690330837,0.0225845911,0.524057004
0,0.122035318,0.186137949,0.0225952536
0,0.748664153,0.688858708,0.634706585
1,0.804252171,0.946853502,0.556884857
0,0.382328893,0.110844535,0.542774734
1,0.450878409,0.966724905,0.969606173
1,0.363479896,0.709067672,0.837765267
1,0.102271045,0.916706564,0.96994
0,0.176320455,0.0268552252,0.292000142
0,0.13200434,0.417699142,0.328899313
1,0.659120311,0.637682435,0.834803605
0,0.186943394,0.0742229468,0.0858400663
0,0.116119142,0.00610202371,0.0465444035
1,0.505784755,0.330183737,0.866359232
0,0.692240656,0.0760382521,0.100267612
1,0.74337376,0.956105641,0.996487769
1,0.811326647,0.951509673,0.985918009
1,0.634822252,0.853072344,0.886410206
0,0.853136878,0.118183328,0.196912866
0,0.520673654,0.0319161633,0.0477822672
0,0.070381399,0.450080519,0.148394575
0,0.588648561,0.0513893395,0.00134878394
1,0.768116589,0.890646893,0.862018498
0,0.107151569,0.447166143,0.0274068355
0,0.225842234,0.321541323,0.00261894586
0,0.256252081,0.887363124,0.0017323931
0,0.176700913,0.751667834,0.213134107
0,0.177019686,0.0772273098,0.230432696
1,0.368899579,0.451617129,0.784806411
1,0.893640407,0.814100564,0.971481842
0,0.0922468372,0.207936288,0.168437084
1,0.531771649,0.900109083,0.974449588
1,0.734507062,0.606987568,0.903629447
1,0.974655718,0.690642875,0.995750392
0,0.20614151,0.569747206,0.084378315
1,0.519947856,0.732804262,0.977467532
0,0.141870472,0.0805440737,0.0485652123
1,0.973066285,0.873982098,0.688231487
0,0.601098343,0.0816118447,0.216906451
1,0.857546392,0.570628226,0.930346844
0,0.944055704,0.0340949817,0.00641729166
1,0.474020467,0.784809732,0.974131764
1,0.249780857,0.915043502,0.369662316
0,0.295958959,0.144590695,0.274887401
1,0.822018504,0.983904647,0.984273192
0,0.773436434,0.0859471716,0.0542391083
0,0.133539892,0.196416472,0.0216735929
1,0.199887092,0.671272335,0.990694258
0,0.896561561,0.146505106,0.0320152542
0,0.0304913648,0.9509935,0.0113719903
1,0.601171192,0.997245173,0.927715387
1,0.86329042,0.897849276,0.671315707
1,0.984857212,0.941103219,0.475697692
0,0.143935555,0.0257003105,0.117317202
0,0.904982632,0.220534682,0.153246534
0,0.134857454,0.775593775,0.112537653
0,0.13354402,0.216720027,0.0233510563
0,0.0424526302,0.00679124431,0.0136579855
0,0.166670234,0.0771388218,0.128189277
1,0.508312434,0.914843713,0.405480472
1,0.187748728,0.902126649,0.997898788
0,0.769731504,0.490348705,0.10967698
1,0.80179056,0.548891556,0.992211208
0,0.817342725,0.0580586816,0.0527831542
1,0.738395458,0.839661762,0.96469748
1,0.621702939,0.997884865,0.889968038
1,0.496441163,0.886085199,0.990202592
1,0.443060179,0.943708977,0.995034404
0,0.804268745,0.0397867638,0.0161462642
1,0.88658457,0.982588075,0.995521896
0,0.257586618,0.0303780504,0.23258678
1,0.302195601,0.952360751,0.781508289
1,0.550771098,0.691630164,0.88596961
1,0.682944146,0.370472848,0.52141859
1,0.518606677,0.93029005,0.99607284
1,0.918394152,0.980971456,0.605912702
1,0.731599523,0.869646495,0.980091039
0,0.440692599,0.840078081,0.0350128069
0,0.489574265,0.943407431,0.00212616331
0,0.188304833,0.499077332,0.32023756
0,0.404845404,0.0411878276,0.0105602722
0,0.780376668,0.0178232031,0.00272875112
1,0.822296276,0.680507254,0.265846339
1,0.632721822,0.31099695,0.876801054
0,0.399778078,0.059051804,0.13023661
0,0.120627125,0.0488680754,0.178434201
1,0.849085473,0.772819392,0.806632749
0,0.216934912,0.105227346,0.0326400671
0,0.126125823,0.357635196,0.010295556
1,0.843084104,0.907766244,0.953178719
0,0.338568366,0.399916269,0.00997592639
0,0.665664215,0.356703198,0.0289329976
1,0.50188593,0.836075293,0.924546108
0,0.322955051,0.139667947,0.0759911123
0,0.613334153,0.413732754,0.361157208
0,0.187144908,0.807488679,0.409757756
1,0.923255674,0.971531884,0.999373453
0,0.533988008,0.915778883,0.567297385
1,0.57374262,0.938243864,0.99514195
0,0.799849543,0.102254711,0.139032797
1,0.556448653,0.934566481,0.78099463
0,0.424587728,0.344103934,0.0015117473
0,0.452648425,0.544416439,0.06205681
0,0.205852875,0.0171109655,0.00199454906
1,0.923832415,0.863308386,0.991162502
0,0.599465719,0.0658332805,0.0236020826
0,0.372808413,0.17680755,0.0159119706
1,0.485740406,0.919521404,0.774911656
1,0.250576793,0.906937552,0.988763013
0,0.584540626,0.31829332,0.278696425
1,0.224505043,0.938442391,0.993704318
1,0.686203006,0.824474249,0.72064771
1,0.593823687,0.956767575,0.927117243
1,0.711625802,0.279859479,0.864587409
0,0.346747193,0.133655943,0.0150316887
0,0.712545559,0.047593503,0.109214398
1,0.321285346,0.868569866,0.989530983
0,0.185742371,0.0400068258,0.00218609218
1,0.290066513,0.570399837,0.973414586
1,0.613554479,0.852431679,0.592496298
1,0.183413924,0.87812671,0.881973589
0,0.229568708,0.102801086,0.625255266
0,0.0843864186,0.0160328295,0.0790536671
1,0.590137792,0.901001732,0.967301507
1,0.819115776,0.865583924,0.605605341
0,0.420838803,0.450833554,0.0149063417
1,0.6854106,0.565774861,0.715222104
0,0.197191092,0.163222683,0.57262714
1,0.285753469,0.113916975,0.696115071
1,0.864744866,0.963816761,0.974177249
0,0.148097239,0.44319888,0.00154051599
0,0.0553834333,0.531909046,0.22016902
1,0.33170438,0.976240134,0.540621685
0,0.507746096,0.34262205,0.00455473613
1,0.651873986,0.940454425,0.638910072
0,0.847490572,0.678395657,0.385323229
0,0.505016112,0.226984566,0.263435645
0,0.0539751097,0.27509495,0.00387392179
1,0.913714688,0.987561613,0.999094386
0,0.794465786,0.0960914906,0.00644454137
0,0.351307881,0.622928969,0.110014721
0,0.684210309,0.148369756,0.165981007
0,0.203142737,0.206419158,0.000563062792
0,0.641804636,0.102053769,0.0131526962
0,0.152947524,0.0818552433,0.268029019
1,0.800860556,0.987794749,0.839581029
0,0.352820507,0.18493851,0.0262285107
0,0.573293852,0.738505094,0.495934398
1,0.778479222,0.521795237,0.998364001
0,0.212403484,0.0222738562,0.0531178507
1,0.593750327,0.950001206,0.989318369
1,0.308786763,0.964906081,0.855230091
0,0.481241002,0.0376977635,0.298437958
1,0.244207249,0.760112544,0.974541332
1,0.36696552,0.892166655,0.760940705
0,0.487675285,0.0787698327,0.0903671568
1,0.853439074,0.698796827,0.998292927
0,0.0287544831,0.351474618,0.0419196999
1,0.599775566,0.845417038,0.518872073
0,0.522583022,0.659009306,0.0988593554
0,0.363697491,0.200604103,0.0412382575
1,0.397058315,0.501656831,0.994829416
1,0.684257419,0.849575935,0.9761444
0,0.301724093,0.0910507636,0.0383828403
0,0.143265549,0.0391250209,0.0549314446
0,0.367802295,0.745598822,0.0104297869
1,0.693462228,0.823480473,0.96080577
0,0.223667133,0.0351454251,0.175946927
1,0.926184795,0.978499307,0.626150403
1,0.685135999,0.770456238,0.0682490037
1,0.715016911,0.456107069,0.906802842
0,0.796652684,0.0703219403,0.755694548
0,0.225730752,0.434526184,0.117019048
0,0.367051666,0.0928638572,0.0145704408
1,0.417633671,0.871112186,0.988471101
1,0.260346785,0.85360055,0.93036192
0,0.371950851,0.0249559827,0.011940831
1,0.842963497,0.718323629,0.938433451
1,0.635105483,0.966047377,0.879360796
1,0.598788562,0.997787417,0.875809612
1,0.911151132,0.989085304,0.79541217
1,0.836923082,0.933149018,0.348110821
1,0.635372644,0.99039534,0.368648487
0,0.129559445,0.0229279381,0.0218222821
1,0.333039501,0.984752411,0.71447457
1,0.960278281,0.982712901,0.994319922
0,0.739421605,0.236915423,0.0206723907
0,0.0621462323,0.20646505,0.00415686004
0,0.20664942,0.0156363319,0.125042825
0,0.205448638,0.522667967,0.473854854
0,0.756347097,0.169658421,0.00515862542
0,0.404374876,0.0394406325,0.0596179578
1,0.726168314,0.262666989,0.992805348
1,0.666728995,0.545797729,0.976127118
1,0.331017295,0.97906604,0.854887266
1,0.773482348,0.454390536,0.961884418
1,0.375879416,0.20430975,0.996767
1,0.73266594,0.871564462,0.970897891
1,0.526754611,0.985554802,0.994492861
1,0.239604444,0.71549084,0.971435063
1,0.88320812,0.808572018,0.950340354
1,0.957502902,0.989460969,0.999001213
0,0.303947078,0.587593081,0.82171737
1,0.58979691,0.858280695,0.967802299
0,0.689073107,0.0134671423,0.000613252371
0,0.676729492,0.0674734309,0.0166317496
1,0.903666676,0.974824464,0.777693305
0,0.411534707,0.118295441,0.237073943
1,0.324793357,0.737235883,0.186055776
0,0.103451217,0.465591275,0.000319247267
1,0.661157032,0.949498488,0.799490057
1,0.414268679,0.449690864,0.99929007
1,0.741322001,0.358549934,0.861829
1,0.493230871,0.962321976,0.999394993
0,0.223916374,0.212373052,0.0585288758
0,0.209001888,0.490841833,0.0219788949
1,0.121503235,0.306050078,0.894516206
1,0.462638195,0.565663183,0.838169256
0,0.604287145,0.0673711848,0.539369206
0,0.72455968,0.0578093511,0.302287316
1,0.742294241,0.758702828,0.836567543
1,0.522652157,0.9970426,0.9967197
1,0.913798389,0.527920938,0.931013763
0,0.350262492,0.627932073,0.253768851
0,0.111589394,0.0744485237,0.00810344319
0,0.623242431,0.0800230785,0.0378947799
0,0.435093187,0.00599285205,0.0703238292
1,0.722293167,0.966080726,0.995906623
1,0.745881985,0.990823959,0.989650216
0,0.552083983,0.494018449,0.235045204
0,0.522594224,0.233419451,0.00799003042
1,0.0468503681,0.551949784,0.918518162
1,0.259618731,0.98834584,0.900275951
0,0.444553935,0.0634460266,0.574704748
0,0.227480478,0.122585369,0.157489655
1,0.761131556,0.905991565,0.932658554
1,0.554445912,0.290768046,0.931642689
0,0.170371203,0.269508607,0.0207257098
0,0.254630566,0.115056283,0.673164912
1,0.639343368,0.727734493,0.953738754
1,0.56086569,0.203430472,0.983397195
0,0.433675819,0.45978041,0.00777997831
0,0.850087476,0.0360157795,0.00676832033
0,0.658291234,0.0750983567,0.0120665005
0,0.0888067189,0.0417252855,0.223805054
0,0.316508748,0.0352159765,0.0374196559
0,0.706361545,0.172448251,0.064503036
0,0.128477663,0.683839288,0.856673132
0,0.0532203122,0.389930689,0.021048258
0,0.421772061,0.11729661,0.130701532
0,0.640516823,0.219479661,0.105384016
0,0.491641458,0.282375043,0.0843489375
0,0.535885128,0.175230219,0.0150186783
1,0.461738185,0.240594984,0.976273539
0,0.225744123,0.0318173226,0.00862223481
1,0.351659797,0.966094288,0.813151343
0,0.223459347,0.129276818,0.0433461308
0,0.906682969,0.110273818,0.144085647
1,0.162726013,0.861290456,0.999489471
1,0.765302554,0.936152539,0.868440718
0,0.124889157,0.00319871592,0.299755853
0,0.710874965,0.780307207,0.0162026443
1,0.231933892,0.955047924,0.629878488
1,0.790425784,0.985826378,0.975339702
0,0.272609803,0.0565693251,0.00871098016
0,0.742706498,0.0251726702,0.019457018
0,0.547793832,0.0332185596,0.0742264389
1,0.580936292,0.921044005,0.807993957
0,0.166096215,0.0156355976,0.332757021
0,0.762604691,0.329996676,0.0799648464
1,0.290070592,0.803477618,0.95240496
0,0.282721141,0.018602864,0.606485566
1,0.236258398,0.901105845,0.997995667
0,0.370064306,0.838272629,0.0232179307
1,0.633120256,0.96207086,0.187254604
1,0.740680875,0.98253768,0.821706096
1,0.834079779,0.8119457,0.922804669
1,0.54439571,0.939863698,0.594449101
0,0.716871882,0.556384614,0.0273031306
0,0.253973121,0.0111125254,0.0736726194
1,0.799094335,0.836884792,0.997147705
0,0.512132605,0.0197158709,0.547357812
1,0.768300602,0.597291748,0.454815379
1,0.668457171,0.933947866,0.783577166
1,0.29246918,0.986593414,0.975627013
0,0.640454535,0.909226861,0.0144423558
0,0.298314633,0.190419456,0.00152486695
1,0.812324015,0.940997743,0.860070738
1,0.504848675,0.953200952,0.986215279
1,0.256436829,0.927200616,0.990676494
1,0.901360493,0.559201005,0.999340655
1,0.413704034,0.592332022,0.983104411
1,0.155571774,0.806351688,0.97353274
1,0.861718722,0.423271245,0.764271317
1,0.36008727,0.751979282,0.992120598
1,0.784563804,0.800864482,0.999934132
1,0.400135139,0.915976075,0.982665893
0,0.679236257,0.718010674,0.833763056
0,0.727189835,0.0156346706,0.0431088189
0,0.271085913,0.255083671,0.00682126629
1,0.697587203,0.896415866,0.145309887
1,0.725773429,0.925562233,0.451802939
1,0.280171153,0.947282612,0.242605835
1,0.448918326,0.747391497,0.899810591
1,0.712249234,0.657606513,0.990612189
1,0.179462736,0.256222245,0.986530442
1,0.410445423,0.897567226,0.951795709
0,0.507530858,0.576295273,0.00807794094
1,0.417012769,0.213593707,0.783276014
0,0.63374073,0.0627611585,0.144418825
1,0.40860711,0.0870872029,0.921533048
0,0.523242133,0.175115196,0.405627572
0,0.777493833,0.00825363714,0.670511615
1,0.590257326,0.973044266,0.986148089
0,0.719321947,0.0557257878,0.0430550663
0,0.072115554,0.0373866014,0.00712514161
0,0.5468978,0.0750628515,0.0168207895
0,0.214969886,0.128004942,0.28921803
1,0.882394821,0.996734935,0.971053901
0,0.528953406,0.808088837,0.0347484783
""",
"""Truth,Linear,Forest,Fusion
0,0.402824641,0.0341462631,0.251530503
1,0.134155347,0.128536526,0.905173917
0,0.301340948,0.00234608608,0.10503656
0,0.359377685,0.0170798278,0.000711589166
0,0.248098404,0.025763325,0.763751703
0,0.0537942595,0.226396439,0.255695089
0,0.57270076,0.000128464136,0.0550065962
0,0.289434929,0.0398714554,0.0229697319
0,0.119545935,0.0835495271,0.00622398794
0,0.278839626,0.0287638134,0.000260620924
1,0.226241415,0.0997016209,0.985263783
0,0.0847898374,0.451207601,0.00312000415
1,0.12180917,0.506537691,0.902569271
1,0.872928055,0.662119816,0.820300826
0,0.10068009,0.0279980136,0.335508742
0,0.0974008032,0.988814221,0.0790923642
1,0.209156818,0.489353422,0.993453812
0,0.838368567,0.0148290294,0.0194800704
1,0.485503582,0.568857023,0.845229857
0,0.543795527,0.0246777991,0.0276279673
0,0.469954131,0.461334454,0.167711491
1,0.450758675,0.456058517,0.437369731
0,0.568708653,0.193551516,0.061315005
0,0.0461810813,0.655317357,0.00312901946
0,0.501005642,0.0560829166,0.500189958
0,0.638775116,0.0356431826,0.0289942144
0,0.239691913,0.443337313,0.0098525811
1,0.563096729,0.895290825,0.511432939
0,0.232678792,0.0511979525,0.0627643818
1,0.239026817,0.764077417,0.851890966
0,0.391327021,0.306713326,0.0526882388
0,0.217154744,0.0511194438,0.110654617
0,0.0995673309,0.0155181268,0.0823319473
0,0.0580913676,0.0159114476,0.0186814812
0,0.0436531207,0.106471593,0.0155327037
1,0.847325249,0.896786573,0.970908773
1,0.0116383481,0.800199325,0.825379477
0,0.551409678,0.0288589276,0.000281064263
0,0.180888343,0.058436935,0.00420846062
0,0.0821299328,0.265356822,0.0204097549
0,0.188829749,0.153802235,0.375829549
0,0.0777075813,0.00240925106,0.0030649362
0,0.131158259,0.828442253,0.548325647
0,0.0383332696,0.0713513811,0.00322442099
0,0.221694982,0.0807975531,0.0166590358
0,0.35439122,0.00503477595,1.7561624e-05
0,0.582756718,0.116895451,0.00964674091
0,0.245961385,0.592736353,0.00800025796
0,0.0171242829,0.00722060122,0.0466471082
1,0.734576729,0.894945593,0.882990554
0,0.117729405,0.0257704289,0.0196856254
1,0.307001932,0.374099099,0.954953828
1,0.27419627,0.930398513,0.690088545
0,0.117569503,0.0160942077,0.00369216348
0,0.0692019125,0.0661689205,0.729907764
1,0.469402125,0.698528092,0.928069792
0,0.238618354,0.0870432812,0.884291121
1,0.936498641,0.979829381,0.422648238
1,0.130969507,0.734132441,0.0843668733
1,0.679767651,0.959872551,0.987316736
0,0.134569354,0.00273535439,0.000376436977
0,0.179346753,0.164665616,0.0188511534
0,0.0823496882,0.0398524809,0.00757324748
0,0.216661557,0.226022256,0.00763854215
0,0.144005909,0.226556852,0.000106402583
0,0.00864145433,0.000470412227,0.0260151975
0,0.142467376,0.128675828,0.00248957041
0,0.0117855357,0.447189207,0.107464337
0,0.186601382,0.0667728659,0.000533915463
0,0.574405977,0.117347961,0.114104627
0,0.0440604398,0.61055476,0.243409027
0,0.351476635,0.0341498132,0.00732531796
0,0.495599193,0.0309703824,0.000128221175
1,0.241609876,0.831936046,0.965219388
0,0.484550581,0.0249076251,0.0449551461
1,0.263748242,0.97863038,0.920001084
0,0.0349993794,0.0397062116,0.0474412061
0,0.761665558,0.0158222008,0.564424261
1,0.586849572,0.526814558,0.813217298
1,0.763302632,0.0714095677,0.852586364
0,0.00802715489,0.0145744576,0.653528098
0,0.101703543,0.00268864566,0.0150825463
0,0.111835298,0.114824441,0.0120631114
0,0.0650916313,0.171892151,0.12590991
0,0.188188307,0.0700983698,0.00255744785
0,0.269691515,0.0441480246,0.00895672949
0,0.254590457,0.0639641459,0.366526485
0,0.457863374,0.0707632962,0.040662048
1,0.729127432,0.969242792,0.86139925
0,0.47637023,0.623585527,0.866125184
0,0.553573481,0.0208396688,0.0241922192
1,0.33958902,0.598035057,0.929500458
0,0.601053812,0.0402640414,0.93100761
0,0.47968578,0.113554799,0.33311291
0,0.207714453,0.116519538,0.0130268339
0,0.166006758,0.31384942,0.38211168
0,0.0479898125,0.129106341,0.0104500872
1,0.555270612,0.399579785,0.153224267
0,0.400873161,0.122931247,0.000273634552
0,0.0291717498,0.0459113913,0.00916577519
0,0.165861154,0.0301242363,0.685947106
0,0.0437942427,0.920383049,0.131385565
0,0.0890819652,0.0189599548,0.0550300132
0,0.16564711,0.170814453,0.00195370332
0,0.0899469303,0.00497461789,0.0162395423
1,0.246946962,0.239216742,0.936884973
0,0.318532242,0.00415747907,0.00770518876
1,0.719293835,0.707743827,0.293601435
0,0.379463006,0.0231839389,0.000420731886
1,0.551480979,0.286727458,0.224671801
0,0.0793312556,0.0197443121,0.00941091555
0,0.435656368,0.252698206,0.176764727
1,0.841488495,0.961116242,0.838106549
0,0.116360097,0.468383549,0.45278256
0,0.0790678294,0.00198445483,0.0577869542
0,0.134260004,0.00539949086,0.000160307133
0,0.0465038792,0.0122744667,0.0596525918
0,0.05185171,0.0251722995,0.00123082127
1,0.358236627,0.0705596165,0.926011506
0,0.0254589976,0.0117783633,0.0533985546
0,0.183474044,0.134939307,0.248679927
0,0.359001345,0.0752288527,0.0598604603
0,0.409434804,0.00330683989,0.0441583235
0,0.428940937,0.110651062,0.256641931
0,0.131235059,0.00826597703,0.333684747
0,0.0807517149,0.152942138,0.0021469259
1,0.0732696537,0.983238032,0.956187179
0,0.0966847102,0.115716155,0.00929050152
0,0.37346241,0.0357628766,0.000100064263
1,0.338604536,0.748761235,0.666116322
0,0.0818503664,0.00790877084,0.370393402
0,0.499110962,0.0299548851,0.286763495
0,0.068129784,0.076189551,0.0479842434
1,0.123063268,0.636264766,0.99720781
1,0.492752221,0.232057179,0.954789146
0,0.295680824,0.0713478038,0.000542261465
0,0.0254140437,0.540762347,0.00419655638
0,0.667869028,0.799356314,0.0868858005
0,0.215235592,0.679436165,0.321330916
0,0.281993672,0.0183114008,0.0053628234
0,0.247333712,0.0745631708,0.719237281
0,0.374590382,0.0156622258,0.000691793577
0,0.187963351,0.314377915,0.133754186
1,0.249026052,0.873808526,0.929476413
0,0.328609858,0.00471530186,0.0540986508
0,0.370580711,0.0273092819,0.00639091767
0,0.802804337,0.927511029,0.0608947075
0,0.219256546,0.0375749338,0.0245725254
1,0.273696303,0.179765668,0.875532319
1,0.819410264,0.318295392,0.438999003
0,0.223907737,0.295595058,0.00172971077
0,0.212631262,0.263666767,0.213422156
1,0.619658953,0.65186948,0.995455216
0,0.324463525,0.00509559202,0.00745244885
0,0.0741075252,0.0684094212,0.147574157
1,0.903148779,0.474462954,0.959928565
0,0.326004447,0.158048255,0.000720239647
0,0.147487249,0.900577007,0.0119678741
0,0.337366086,0.152269475,0.00606827137
0,0.326436538,0.0389326333,0.0505480772
1,0.31308057,0.969813255,0.567738944
0,0.22945613,0.0482302034,0.00383289906
0,0.126855289,0.0549763338,0.0241580559
0,0.374757579,0.232462064,0.623516334
0,0.012240609,0.0943670423,0.0216678447
0,0.081496391,0.15697062,0.00254421326
0,0.116579808,0.197060009,0.427589612
0,0.0379338453,0.11032605,0.00451583298
0,0.806269463,0.0829739787,0.00228184634
0,0.44485921,0.0106180466,0.00775696827
0,0.115359079,0.000636628817,0.0193460395
0,0.119430896,0.0910360894,0.000477846443
0,0.0274752432,0.0482222113,0.00147514567
1,0.34389076,0.69575196,0.991379374
1,0.627278795,0.916908276,0.997378353
0,0.197745895,0.163349588,0.0770851388
0,0.231067677,0.00672328528,0.00342162878
1,0.563848092,0.114122476,0.929424131
0,0.0963048435,0.0170404851,0.0519889122
0,0.034911306,0.0772530198,0.00150213346
1,0.84447871,0.207446965,0.533827796
0,0.726524961,0.176947564,0.00198674796
0,0.436557504,0.0494427519,0.134170862
0,0.757542954,0.137115151,0.0214436065
1,0.490077595,0.310424154,0.985202406
0,0.706538651,0.330936469,0.00446693826
0,0.224591322,0.149871497,0.0479490503
0,0.111679112,0.0106077267,0.0454552724
0,0.801872742,0.0473030383,0.00358343307
0,0.486954009,0.0223848526,0.0485944349
0,0.249326967,0.482881033,0.0208768112
0,0.0432145455,0.0263817694,0.0584053433
0,0.14290285,0.0109197098,0.817195836
0,0.361530219,0.0242494679,0.215580969
1,0.120399268,0.0674745226,0.809449181
0,0.0576071333,0.00334687815,0.360468322
0,0.244542208,0.170762763,0.07114825
0,0.723610522,0.129945609,0.0183454273
0,0.434096,0.181283124,0.0518190154
1,0.550569354,0.975461679,0.444607478
0,0.130298335,0.0103918504,0.923601931
0,0.0518571506,0.183174309,0.0149092507
0,0.305215602,0.277098008,0.120296888
0,0.388065617,0.000242625784,0.0223723637
0,0.228023842,0.289609394,0.0248039829
0,0.0560426794,0.2037569,0.000707882871
0,0.186269746,0.126260889,0.0254230319
0,0.0779886244,0.153473562,0.0150440378
0,0.20322443,0.153322986,0.52997351
0,0.255352806,0.0311956211,0.136561775
1,0.926442806,0.68182479,0.193005906
0,0.119410319,0.0626877773,0.0106781671
0,0.212000067,0.124281051,0.0877344141
0,0.0312480585,0.189414684,0.963225866
0,0.170520008,0.0578079229,0.000907437964
1,0.263370411,0.860230452,0.940809972
1,0.23712177,0.896450645,0.999122294
0,0.0524921038,0.0932181256,0.000849742329
0,0.0480686489,0.363155683,0.0386535789
1,0.0376778463,0.394795503,0.106260761
0,0.373936172,0.00227181258,0.00996040422
1,0.667952575,0.171505083,0.793245258
0,0.538714095,0.0117766816,0.000352900647
0,0.163821325,0.153777148,0.00708640105
0,0.0309681737,0.00256458922,0.0304579291
1,0.186343936,0.335859629,0.991551769
0,0.0766981086,0.0365430958,0.0617612951
0,0.132902576,0.00721116118,0.101994958
0,0.0906851954,0.364914914,0.00893907541
1,0.388781539,0.64586361,0.862198371
0,0.0583370187,0.00781446962,0.506671202
0,0.587769979,0.0710195518,0.934275952
1,0.184363055,0.960791156,0.806699828
1,0.539047923,0.349888558,0.995024929
1,0.693738185,0.900488519,0.841792811
0,0.540450696,0.0289097031,0.0427447366
0,0.347674094,0.0638833136,0.00359206836
0,0.479969294,0.00884481059,0.0707491914
1,0.656012911,0.328095652,0.655540534
0,0.251159431,0.113509322,0.000381937305
0,0.295115192,0.59529136,0.0296299472
0,0.0744398841,0.00480528332,0.00844630323
0,0.0869642401,0.16687362,9.43775544e-05
1,0.813259987,0.694228773,0.988750603
0,0.137903423,0.0221586109,0.0117956607
0,0.186150017,0.304852906,0.00157924234
1,0.339182198,0.97480825,0.998616121
0,0.0832924037,0.0479638597,0.0198050108
1,0.633782131,0.28304332,0.782423514
0,0.169947895,0.0216604784,0.00362803006
1,0.831994845,0.855287052,0.94248133
1,0.297882641,0.972730289,0.671721817
0,0.100469228,0.0593838603,0.00154599691
0,0.346301497,0.121206375,0.0806160358
0,0.104303415,0.0492254668,0.00410006625
0,0.837622367,0.129560899,0.937109613
1,0.414537834,0.962366669,0.999917703
0,0.40799169,0.138315647,0.00782789839
0,0.037426709,0.0176274047,0.0542889722
0,0.0364059599,0.0330375059,0.053233312
0,0.171431672,0.0200796535,0.449242009
0,0.0521008631,0.0619173473,0.00221781822
0,0.527049861,0.0865992331,0.0512996873
0,0.246140636,0.0345516078,0.0504369242
1,0.179957962,0.870725073,0.981599158
0,0.052432895,0.0129651362,0.12300348
0,0.0380349239,0.0031169773,0.0436768858
1,0.391541167,0.223360786,0.433228289
1,0.116949072,0.0754921224,0.114496399
0,0.0206591111,0.0368839294,0.0228336125
0,0.0185013677,0.0147786103,0.0762720299
0,0.631808904,0.496369607,0.00409124983
1,0.694166427,0.873158893,0.804414832
0,0.10435548,0.10991855,0.000833650075
0,0.260240406,0.527465848,0.0384183212
0,0.249456564,0.344553961,0.00328780095
0,0.291884523,0.167971666,0.00779330651
0,0.0579287451,0.000960188467,0.0739477823
0,0.836656855,0.0518427249,0.0044066782
0,0.218460209,0.0273745029,8.57891735e-05
0,0.0591010794,0.933451234,0.00555593824
0,0.495021296,0.243559405,0.0180453409
0,0.0391136845,0.0513992322,0.0101100032
0,0.525463799,0.300235067,0.00430728766
0,0.16648392,0.277027403,0.00196531108
1,0.573066889,0.749470856,0.867448059
0,0.440974691,0.0325009102,0.340514121
1,0.467970459,0.976949769,0.954434002
0,0.482717946,0.0375273546,0.25484942
1,0.515900658,0.671005115,0.67992772
1,0.437295852,0.889172649,0.994614701
0,0.0919856386,0.381653357,0.0321804072
0,0.191671682,0.243924463,0.00722284772
0,0.116678129,0.193051413,0.307765825
1,0.488843049,0.894965594,0.91359994
0,0.419090687,0.00766058308,0.00814232589
0,0.32456477,0.413534276,0.0136662366
0,0.0464952607,0.0231721063,0.114444023
0,0.285105013,0.0189529621,0.0301206043
1,0.547777923,0.293493514,0.990391913
0,0.0437707746,0.140866547,0.47373742
0,0.164464038,0.1690345,0.000838234761
0,0.273506849,0.02095862,0.0255303335
1,0.71603136,0.83290001,0.794230035
0,0.0201108142,0.0332757459,0.00408082363
0,0.0902880498,0.00110043787,0.330511752
0,0.223489726,0.090992151,0.0129206735
0,0.717671331,0.0637829493,0.000921632522
0,0.283761313,0.195588102,0.00370057372
0,0.711116785,0.0113617324,0.171587931
0,0.462979708,0.558799278,0.0109343991
0,0.163454772,0.0571610307,0.0019141067
0,0.557770236,0.00217201792,0.000275920168
0,0.0936290992,0.10544371,0.0319341716
0,0.460958585,0.0259011014,0.0242966912
0,0.0522822936,0.139343428,0.0047820488
1,0.71389403,0.349332981,0.391525811
0,0.773802309,0.54610215,0.0179822538
0,0.158529895,0.620884451,0.0741965761
0,0.245555456,0.166656871,0.000883323086
0,0.211447955,0.0411902107,0.141402233
0,0.278900436,0.00306618618,0.0124971787
0,0.0166216895,0.050714843,0.000295603258
0,0.238582905,0.066990633,0.000111669741
0,0.0295156513,0.300906234,0.00169314358
0,0.344829779,0.748234734,0.00235137241
0,0.150955558,0.0287384439,0.0119694658
0,0.106650304,0.0663298789,0.773316101
0,0.0336571586,0.584580477,0.00150005169
0,0.420611465,0.343408587,0.0102405753
0,0.314345699,0.133227104,0.0104192703
0,0.203340287,0.0111497697,0.0297866784
0,0.777046824,0.0509562024,0.00538331196
1,0.0661174742,0.410450434,0.998528555
0,0.0870231653,0.0409617367,0.0204047925
0,0.269347125,0.0390701875,0.14618217
0,0.81391921,0.0101320456,0.00213596641
0,0.553458843,0.143241823,0.11116542
1,0.0894681462,0.604397093,0.96899325
1,0.521473565,0.982126593,0.164305966
0,0.127971572,0.438591475,0.0521544492
0,0.169225009,0.232679217,0.0110508459
0,0.666696806,0.0600626038,0.00644802265
1,0.51625473,0.745093965,0.97934588
0,0.647661396,0.0228341114,0.0584103581
0,0.330662993,0.0172949703,0.00270336445
0,0.177871059,0.0276605814,0.00265372365
1,0.891155845,0.469025182,0.773134098
1,0.228609496,0.970213556,0.704046088
0,0.0209501724,0.0580040672,0.00464691416
0,0.124946925,0.508028988,0.0164192166
1,0.880406499,0.911378172,0.0711251936
0,0.845225486,0.35688825,0.00580705973
0,0.0904772948,0.0153937849,0.306044306
0,0.398293263,0.253493963,0.021192264
1,0.422574963,0.845422193,0.265338163
0,0.171128916,0.234323607,0.00629721589
0,0.426642091,0.127770494,0.00022732866
0,0.213347913,0.634442479,0.00117093147
0,0.685469689,0.111126832,0.228127114
0,0.253120637,0.194310776,0.0088732054
0,0.442967091,0.0114724344,0.00245327835
0,0.0670309864,0.378435788,0.0653042758
0,0.120735443,0.434021668,0.000529850801
0,0.559282162,0.0140863079,0.217002341
0,0.435083519,0.0958896702,0.262300173
0,0.514925721,0.0532628882,0.0286506709
0,0.257031687,0.0124933631,0.0607162865
0,0.106223217,0.000214150664,0.013328229
0,0.145412761,0.0636261806,0.144716883
0,0.461817649,0.11397191,0.00375842649
0,0.366731752,0.281904263,0.0325805225
1,0.646918915,0.92486491,0.803071123
0,0.229948145,0.394000993,0.00561417174
0,0.214375301,0.0264020304,0.00144643536
0,0.0217244686,0.00131870636,0.0214143484
0,0.164684384,0.0271268589,0.000440962744
0,0.23431182,0.00855816853,0.0207134589
0,0.915278001,0.10295272,0.00201037275
0,0.644739496,0.00219872233,0.136087271
0,0.271272629,0.45195736,0.398612177
1,0.806627542,0.486641959,0.47461739
0,0.165470601,0.00276810159,0.186521834
0,0.831359365,0.0146547241,0.031690294
1,0.287993803,0.17389836,0.992202666
0,0.143011249,0.00841919546,0.569269976
1,0.34676467,0.891285295,0.997695199
0,0.169191724,0.324459094,0.492488944
0,0.0838584213,0.156464186,0.0290146723
0,0.15522844,0.290623585,0.0118540935
1,0.686818932,0.941391151,0.790045146
0,0.403900954,0.0162354296,0.00140327701
0,0.0590472393,0.0119942534,0.00472045549
1,0.85741354,0.0500938687,0.994565539
1,0.390035956,0.901408487,0.757795305
0,0.213936207,0.384076589,0.0351441045
0,0.454014347,0.0817372871,0.164574493
0,0.0932157206,0.126118378,0.00891101
0,0.029746871,0.106258764,0.011481089
0,0.322071354,0.0381623554,0.000574745443
0,0.303220347,0.011676777,0.000382604327
0,0.105936612,0.00859861274,0.00986128449
0,0.136299686,0.0527895518,0.000477254237
1,0.591351299,0.957103428,0.412622352
0,0.0590950288,0.263690371,0.0215389994
1,0.188550574,0.28622604,0.0521155261
0,0.531785326,0.564438963,0.00270265588
0,0.184739431,0.767865824,0.644356609
0,0.0582748864,0.0780538916,0.1488937
0,0.0450152641,0.305096519,0.0056969014
0,0.0914914404,0.0421874,0.00621279849
0,0.167895208,0.0549160242,0.0255094616
0,0.249755253,0.169035553,0.000723770523
0,0.202217673,0.135916113,0.0255801794
0,0.2503503,0.109370637,0.0350778571
1,0.228610613,0.851624347,0.666716481
0,0.0597282009,0.00486302729,0.00944289361
0,0.22308477,0.186563547,0.0653828279
0,0.145138058,0.00603772192,0.00237913681
0,0.0849022573,0.265094105,0.00460810595
0,0.56871171,0.269602248,0.0489465399
0,0.599623671,0.125433882,0.0370800245
0,0.122437266,0.116908901,0.0185062981
0,0.0460597626,0.00101217307,0.216401238
0,0.653364247,0.166871547,0.157563607
0,0.120467692,0.00777564555,0.0140969344
0,0.0253480942,0.134021389,0.000106227481
0,0.0913703421,0.522039101,0.00477865756
0,0.900004893,0.00607893172,8.87777777e-05
0,0.0684079646,0.900929248,0.6653854
0,0.617907073,0.0524477808,0.214109195
0,0.36016304,0.610641699,0.00305602152
0,0.364558519,0.685562848,0.0246023553
1,0.318765532,0.662309484,0.124652417
0,0.0919483909,0.200249719,0.000418932349
0,0.530995708,0.0250805706,0.00664817294
0,0.47533306,0.00348911634,0.0666438236
0,0.297008611,0.0877797964,0.591066491
0,0.275361797,0.148263435,0.0331025722
1,0.195067804,0.296425408,0.335958832
0,0.145708414,0.0276399554,0.0306427868
0,0.0689943245,0.0621059265,0.994863624
0,0.102738662,0.561685929,0.575483239
0,0.18624912,0.511260491,0.00878170732
0,0.0614365921,0.0224065269,0.0932811087
0,0.471997187,0.023141622,0.110727478
0,0.0996141378,0.254536404,0.705695318
0,0.0902141806,0.382535698,0.535293921
0,0.239657121,0.000845114567,0.0789178561
0,0.365147554,0.680784844,0.0787134424
0,0.0265196101,0.28241994,0.00336687773
0,0.478316844,0.0207641214,0.28033819
0,0.0885173191,0.48513915,0.0183063436
0,0.32043619,0.282748516,0.123926454
0,0.33098431,0.0385957445,0.00595242371
0,0.0112751598,0.0207154849,0.0406812216
0,0.115178916,0.95406347,0.00271087319
0,0.17798707,0.000907937361,0.107659049
0,0.284847157,0.173224681,0.0106006008
0,0.157032616,0.0353626581,0.000630356074
0,0.217509459,0.252344154,0.00151198241
1,0.375714769,0.967091611,0.925827879
1,0.634215619,0.969605782,0.946872043
1,0.721073534,0.511910471,0.893455322
0,0.0950546414,0.054701533,0.306999845
0,0.825054059,0.486073944,0.0301609385
0,0.800930097,0.0341671151,0.114405712
0,0.176529069,0.0074013781,0.0238954591
0,0.786649788,0.414062566,0.0010448027
0,0.0102325881,0.101910295,0.0490443378
0,0.298419104,0.0107044024,0.0235875254
0,0.157834288,0.493059092,0.0014761349
0,0.0713230213,0.378387211,0.835085393
0,0.599289124,0.00281171475,0.0228408941
0,0.0200242531,0.00478315653,0.00335116875
0,0.277278553,0.0209903774,0.00381266673
0,0.435932954,0.0497266184,0.00699052057
0,0.325386855,0.752381505,0.00379314214
0,0.481805188,0.0654542753,0.138970628
0,0.192492142,0.646441515,0.0264054577
0,0.0462404144,0.490370863,0.00198330152
0,0.0266975497,0.387236632,0.00322457587
0,0.204020889,0.100066487,0.00482736504
1,0.346692867,0.783453703,0.720800921
0,0.0730373889,0.0155321492,0.338035383
0,0.232633551,0.153646798,0.000342926229
0,0.0444908836,0.155307551,0.00354374966
0,0.267376875,0.114927992,2.16472297e-05
0,0.0656225849,0.165578171,0.0151058319
1,0.87948525,0.69283914,0.0829139758
1,0.237747645,0.955175185,0.989204463
0,0.0166968867,0.218829202,0.000807896011
1,0.296061,0.329259446,0.998859275
0,0.255008803,0.184248184,0.173823083
1,0.510823658,0.94767384,0.317631767
0,0.284860677,0.879083547,0.0331196523
0,0.138072453,0.716768949,0.00239971905
1,0.561663102,0.346379072,0.97106845
0,0.203535689,0.149347084,0.0162712918
0,0.291761144,0.0540278078,0.282774038
0,0.13967647,0.014807939,0.163135352
0,0.301732949,0.0631400091,0.0347171954
0,0.0989536552,0.0816772924,0.304363107
0,0.0178056886,0.336116754,0.693491828
0,0.0943805784,0.183091924,0.022195051
0,0.19982481,0.171049789,0.497916597
0,0.217555117,0.0870104537,0.00672777392
0,0.123852997,0.00622325493,0.0223327795
0,0.28111363,0.754933872,0.013256034
0,0.144143654,0.0156551999,0.0100897855
0,0.113663134,0.144553787,0.934106124
1,0.837030238,0.911046132,0.630273059
0,0.25608477,0.0337196393,0.139448889
0,0.267990957,0.00914175062,0.0772648133
0,0.122906003,0.012440679,0.131445002
0,0.043163515,0.0339048888,0.000717469807
0,0.942662122,0.132968405,0.0901476262
0,0.0678723646,0.193191214,0.11810406
0,0.156872945,0.00169422491,0.305498461
0,0.302865962,0.0246507175,0.00316401974
1,0.0385383876,0.620019662,0.48613785
1,0.631213022,0.970978411,0.768250057
0,0.216719021,0.954664682,0.294297558
0,0.258207027,0.403337725,0.014008079
0,0.22055827,0.165680688,0.00584314121
0,0.0279709634,0.945592541,0.0129986501
0,0.0528342777,0.394497012,0.0409340899
0,0.0792455002,0.0707226322,0.0171651297
0,0.413431425,0.701865098,0.0559155696
0,0.0101268523,0.012453429,0.00402634736
0,0.195469038,0.0117349764,0.00013667342
1,0.225726609,0.0786535628,0.999622868
0,0.62425507,0.82349452,0.0735993288
0,0.0362309397,0.0791073295,0.128003782
1,0.722918813,0.879390979,0.835563939
0,0.0105142338,0.00350662313,0.0230879699
0,0.0376516745,0.362293308,0.00163338458
0,0.153708678,0.292514147,0.0038068277
1,0.780332866,0.803118292,0.94817663
0,0.130387792,0.0258140157,0.115437013
0,0.461111065,0.0690783967,0.0383110582
0,0.0109835188,0.318448463,0.042017431
0,0.128502522,0.421219317,0.0575973428
1,0.619285137,0.942994655,0.937673151
0,0.444630829,0.482816512,0.420749765
0,0.0335071684,0.00325528817,0.0356864543
0,0.0777162568,0.00418741402,0.706262272
0,0.0685051824,0.0155933581,0.158847129
1,0.729616694,0.816581707,0.899832499
1,0.0924902182,0.594065847,0.954084627
0,0.150700762,0.441181382,0.722009238
0,0.0486527746,0.0979729158,0.00419678569
0,0.186579397,0.157779261,0.0627965611
1,0.73070252,0.882778085,0.678460695
0,0.0607945233,0.540757494,0.093093116
0,0.346403638,0.000792721827,0.00211976143
0,0.431439653,0.661286583,0.303286754
0,0.0464913807,0.322406762,0.700581794
0,0.319787761,0.743324723,0.000344503291
0,0.213481961,0.108937241,0.59551392
0,0.896228877,0.151822154,0.0166957286
0,0.382448691,0.197245068,0.578923218
1,0.720500145,0.840096144,0.939617153
0,0.00426792586,0.115548482,0.0133025657
1,0.553436138,0.62046326,0.715259812
0,0.336210549,0.0197510044,0.00337816273
1,0.134315586,0.904346036,0.995212095
1,0.210300094,0.451091331,0.234022157
0,0.149544429,0.00303182757,0.0364689092
0,0.219704674,0.503372915,0.00107182782
0,0.122101094,0.206336277,0.00125127315
0,0.103014955,0.301709782,0.016208525
0,0.37800429,0.00714238588,0.00892513286
0,0.0284255362,0.0868009651,0.00398999791
0,0.599708057,0.707476683,0.00111208085
0,0.0575107884,0.123227979,0.00115839931
0,0.0632802195,0.0517655467,0.0136141498
0,0.0797096581,0.180782029,0.00993574574
0,0.091884405,0.0289443265,0.326371183
1,0.208314524,0.954866044,0.957680548
0,0.126183477,0.236319328,0.00446036067
0,0.215138138,0.72431664,0.0132598914
1,0.145871256,0.130473199,0.910581012
0,0.167516521,0.00498941023,0.0224010689
0,0.698115775,0.395411016,0.323551029
0,0.0266160749,0.922333502,0.0130422361
0,0.254418847,0.0213269195,0.00908203545
0,0.0428075575,0.0602395638,0.00313453223
0,0.146555785,0.55818968,0.027419115
0,0.668906556,0.0122809619,0.00970786819
0,0.147913199,0.0285689594,0.0501666523
0,0.0772936867,0.00425272078,0.00435373266
0,0.17846138,0.0664815577,0.0305880216
0,0.692755093,0.0888732298,0.0343913199
0,0.290979136,0.179976843,0.0268385909
0,0.19806649,0.0689667669,0.14038655
0,0.336003607,0.663114266,0.0121083144
0,0.0654530375,0.265564974,0.00379221861
0,0.438656275,0.0169987519,0.00069544031
0,0.029246239,0.394278206,0.00431289544
0,0.123357564,0.203493064,0.127460961
0,0.158404133,0.583239509,0.00217627827
0,0.477418837,0.135106561,0.0359672013
1,0.38695967,0.676339378,0.472140196
1,0.204699184,0.107537215,0.972554018
1,0.441443245,0.322221898,0.378353495
0,0.0381946459,0.00633120201,0.0777137046
0,0.745109921,0.164234135,0.0512381778
0,0.286222744,0.0173675046,0.274745659
0,0.206714674,0.100830038,0.0157085604
1,0.522735948,0.775964477,0.919477722
0,0.236713397,0.0324761037,0.00401791466
0,0.161044664,0.0831389101,0.582518108
0,0.167349968,0.0514218291,0.00873226223
0,0.321928145,0.0853819755,0.0365224227
1,0.22550037,0.74768022,0.983367831
0,0.126503842,0.344263544,0.0274144688
0,0.318623867,0.00601846004,0.032703293
0,0.550919168,0.111321169,0.00591358274
0,0.314514036,0.135205522,0.84154258
0,0.538440733,0.185746078,0.000672746182
0,0.16456603,0.761365518,0.621190796
0,0.225873313,0.0136530999,0.267437709
0,0.356858547,0.0450243332,0.197892396
1,0.327671772,0.548486682,0.985126092
1,0.0157757034,0.261129591,0.933442663
0,0.412211672,0.377212344,2.29319625e-05
1,0.594315711,0.990898195,0.969685192
0,0.129891904,0.151418658,0.223334076
0,0.0289708788,0.00738780899,0.039230953
1,0.716705622,0.97313008,0.998779658
1,0.199351308,0.381764461,0.786661657
0,0.168335814,0.138349444,0.000145840702
1,0.166507778,0.632122435,0.393521522
1,0.608486024,0.458241002,0.987359762
0,0.406555272,0.625232914,0.00167615214
0,0.173791416,0.141022581,0.00338012737
0,0.596938094,0.177144699,0.0740496006
0,0.148640871,0.0095177241,0.0841310406
0,0.492228883,0.727556979,0.00123986822
0,0.170168233,0.157710446,0.00139282923
0,0.114103163,0.108470907,0.117270152
0,0.420431099,0.0123609368,0.0128919176
0,0.0664892254,0.117827842,0.025830802
0,0.0414898816,0.0308330062,0.954116734
0,0.0651861298,0.143412172,0.0577181103
0,0.110961003,0.0423952303,0.0386602577
0,0.0726722337,0.0586388123,0.00581378006
0,0.748074805,0.0307110929,0.200649728
0,0.470727604,0.716046085,0.0645859005
1,0.256662084,0.797818655,0.946615696
0,0.159039871,0.0697121229,0.00825305329
0,0.139512312,0.055170545,0.00933224243
1,0.1770045,0.533344683,0.597271375
0,0.0369248314,0.073462518,0.0264265095
1,0.466947871,0.315923439,0.861695933
0,0.0856503442,0.754535792,0.00437250297
1,0.109027679,0.815287085,0.9999141
0,0.439541941,0.0722783381,0.535328722
1,0.0525678617,0.949173493,0.249840027
0,0.231532662,0.0239753642,0.000515027501
1,0.219270635,0.990718032,0.989392687
0,0.260126447,0.162910125,0.00252358699
0,0.436159962,0.657673307,0.000499407599
1,0.105535682,0.908383197,0.545342748
0,0.0318945092,0.286768562,0.0511989674
1,0.631498858,0.833646196,0.791950201
0,0.0833254884,0.00254943215,0.489700119
0,0.0497838239,0.029991054,0.0190477017
0,0.523348656,0.0184757331,0.0110944894
0,0.457149564,0.0343048269,0.0086128899
0,0.360979233,0.1623161,0.00568952
0,0.372900627,0.175539412,0.00255756793
0,0.565561708,0.0434355602,0.00542463584
1,0.381288792,0.710652511,0.993638121
0,0.263028392,0.00554100847,0.000311598005
0,0.0549169801,0.0127119371,0.0902665292
0,0.216693312,0.0308342972,0.0130106814
0,0.754025961,0.0126798578,0.060916993
0,0.0401919448,0.613114587,0.0320767604
0,0.100527629,0.0691698693,0.00348400837
0,0.269205071,0.0391940359,0.0855564494
0,0.239908376,0.67625692,0.0108050562
0,0.0158636423,0.881907217,0.0104339639
0,0.00249819689,0.266759034,0.0469145615
0,0.838896466,0.136885184,0.0103132547
0,0.31083686,0.104622482,0.344462187
0,0.419569986,0.00169961113,0.0987511271
0,0.139110944,0.345576817,0.0236968983
0,0.0522140268,0.115779216,0.0099914062
0,0.165057902,0.0193019014,0.00871469649
0,0.35842456,0.304243545,0.0228588652
0,0.446882466,0.0733034184,0.0210025913
0,0.0828132688,0.125269357,0.0657949626
0,0.184706785,0.020003853,0.00172504438
1,0.195263762,0.251989848,0.666968401
0,0.301238262,0.429839226,0.0396165873
0,0.0104994065,0.579459237,0.0119003206
0,0.184410634,0.00375213672,0.041390394
1,0.467912762,0.134764193,0.988325172
0,0.299503257,0.0205521187,0.092977068
0,0.558310636,0.150371817,0.000185516126
0,0.0331244528,0.0141533773,0.0704935356
0,0.193337626,0.754898774,0.728694889
0,0.269352562,0.120367643,5.20536614e-05
0,0.0585107505,0.0197582086,0.00263206801
0,0.135216732,0.039788146,0.0303566258
1,0.341387494,0.880515751,0.171197742
0,0.251912787,0.364712674,0.0146821309
0,0.0685244018,0.0688867087,0.000413445956
0,0.699130589,0.0516729213,0.0295265981
0,0.645428036,0.0172825679,0.111278859
0,0.509260516,0.143593785,0.00230678138
0,0.396385602,0.253182578,0.00844442121
1,0.27213202,0.113363875,0.96561894
0,0.147098244,0.752733609,0.000530382163
0,0.249513744,0.577352649,0.0070770628
0,0.0840061613,0.772887665,0.00157264515
0,0.239475854,0.11431491,0.00028233523
0,0.12115003,0.0408663425,0.060908066
0,0.819984116,0.677520145,0.062790727
0,0.370757286,0.169664534,0.00991399722
0,0.526775372,0.011989107,0.00483866198
1,0.634056331,0.916153604,0.975767643
0,0.428527437,0.0630378284,0.0153683598
0,0.0595032501,0.10564471,0.480285242
0,0.107871379,0.286690265,0.0397547596
1,0.225400559,0.973394751,0.968888661
0,0.0227322255,0.639210709,0.00739659069
1,0.338850161,0.915346585,0.999768542
1,0.675897791,0.956283879,0.164646929
0,0.0158881299,0.0147707073,0.439839169
1,0.25266009,0.783799858,0.9286906
0,0.49508327,0.665205221,0.0043799089
0,0.476838227,0.213183815,0.00713258597
0,0.519551486,0.0198109831,0.0496510894
1,0.258549689,0.857649061,0.493410736
0,0.464606497,0.154983896,0.123233205
1,0.165491635,0.732427141,0.0889004494
0,0.150665515,0.0587364349,0.00118564744
0,0.493827551,0.00902496423,0.0587312903
0,0.0883876518,0.033655555,0.0329694494
0,0.845305162,0.0852320349,0.300414023
0,0.201602379,0.300808517,0.147310393
0,0.0172230968,0.0952835245,0.50390186
0,0.325268838,0.494243594,0.229525621
1,0.407395352,0.393886473,0.766331861
0,0.154453246,0.0877539343,0.0176009342
0,0.0196873919,0.00449030744,0.0163049043
0,0.178062434,0.0276481887,0.753377817
0,0.438868023,0.243363701,0.00407513532
0,0.705436773,0.128101657,0.00283878572
0,0.116308855,0.221371182,0.246436423
1,0.0658867533,0.539674591,0.698570718
0,0.135093901,0.0811678942,0.306969901
0,0.105502043,0.232583048,0.163986235
0,0.0416308479,0.0576405474,0.114655109
0,0.537813963,0.014908511,0.00993705415
0,0.0745635425,0.161517801,0.0012661771
0,0.145711972,0.0198998492,0.000758271928
1,0.545893478,0.390727841,0.182296645
1,0.673602888,0.943915422,0.86475815
0,0.81560382,0.373566848,0.300357707
0,0.485777531,0.374213922,0.338262232
0,0.209753926,0.0862786821,0.017325266
0,0.0174019675,0.397610223,0.000677730791
1,0.170848176,0.404347315,0.265586496
0,0.402620416,0.0897667563,0.062338506
0,0.911408006,0.064010925,0.000709704682
0,0.218675298,0.0468911642,0.00160384264
0,0.340432157,0.053216238,0.00032599844
0,0.415531281,0.703266275,0.0742046488
0,0.0214295222,0.177933009,0.00454382349
0,0.097740333,0.0348042645,0.332872853
1,0.168543991,0.760558536,0.640526787
1,0.6952413,0.924252258,0.999895834
0,0.213214158,0.291639521,0.0109175628
0,0.45812683,0.300446731,0.0042975479
1,0.921416393,0.582190412,0.994501042
0,0.0770276475,0.00651141869,0.392067147
0,0.0240854257,0.00430042176,0.0397107263
0,0.659808925,0.0564723201,0.67672935
0,0.215148609,0.0751023038,0.444551124
0,0.134931046,0.307492112,0.101766202
0,0.699197643,0.00649581037,0.0143303748
1,0.809848846,0.291854825,0.860533602
1,0.322628856,0.629187849,0.998315191
0,0.0551473131,0.0882209495,0.000209352062
0,0.0761282722,0.419974146,0.00208081526
0,0.223134768,0.0322611604,0.0669937332
0,0.152034184,0.152633951,0.282024659
0,0.0507949754,0.075850003,0.0208052387
0,0.0535757993,0.0351857321,0.0122933118
0,0.218909818,0.620412635,0.316919976
0,0.726680248,0.00516982603,0.00234295418
0,0.0971505025,0.31777417,0.236194593
0,0.349435685,0.136514574,0.00489098243
0,0.0929710171,0.0337507805,0.0200372455
1,0.294861424,0.752796921,0.999222838
0,0.0691455379,0.039697041,0.10312855
0,0.589776075,0.937233695,0.19619561
0,0.102771994,0.0311651504,0.744062641
0,0.0613965142,0.096561114,0.00573989976
0,0.16059266,0.102596303,0.877858146
1,0.245997617,0.0147182162,0.93950275
1,0.809139318,0.36749579,0.758677563
0,0.05452239,0.158285777,0.0211791484
1,0.741089682,0.987907932,0.933053993
0,0.114112344,0.00629876215,0.0236844526
1,0.470139329,0.976574129,0.534361313
1,0.687727509,0.739162969,0.653681207
1,0.485946309,0.341371615,0.992106178
0,0.517134437,0.44938561,0.0344710075
1,0.522418757,0.517347458,0.993946259
0,0.311093465,0.288347358,0.00296282999
1,0.278132107,0.308214241,0.962425877
1,0.82161233,0.171415486,0.90768741
1,0.498114517,0.878456084,0.996348862
0,0.199573958,0.0583360665,0.0994810087
1,0.11847251,0.847036599,0.958340328
0,0.20311848,0.071408611,0.07332174
0,0.536391285,0.296322705,0.0177769238
0,0.148242031,0.219841602,0.139761264
0,0.0603547315,0.015320209,0.00481127753
0,0.113785427,0.261506558,0.198078937
0,0.173034531,0.0345920636,0.00644364395
0,0.298634376,0.0848255816,0.319643232
0,0.0873067359,0.498539761,0.00870936742
0,0.199834803,0.651739701,0.00794119894
0,0.670956954,0.450283384,0.0475514109
0,0.0287590602,0.0671203702,0.1474897
0,0.714555745,0.0426687607,0.000956483537
1,0.66990907,0.875823069,0.939922283
0,0.0352472555,0.0577578544,0.0465499338
0,0.211240227,0.398913923,0.00113652845
0,0.887886196,0.11182218,0.570748535
0,0.0343986737,0.0789298915,0.0268348535
1,0.245620474,0.304841711,0.989987919
0,0.585944,0.0623822377,9.92870818e-05
0,0.863065097,0.375057269,0.000159167349
0,0.191577226,0.0146582988,0.00977652652
0,0.223077175,0.156176527,0.0127848917
0,0.250584152,0.941259762,0.145820696
0,0.175003752,0.0559735745,0.00289999687
0,0.311087438,0.0218205175,0.14841229
0,0.0816554438,0.169063573,0.066390991
0,0.305001286,0.0550347282,0.00618856428
0,0.0676192859,0.0627318107,0.00176494995
0,0.325581194,0.442499044,0.0171103387
1,0.734172003,0.986975709,0.52993619
0,0.164512918,0.154026651,0.00192459511
1,0.579816576,0.198046915,0.0902183368
0,0.611706999,0.410001529,0.133914439
0,0.193832724,0.365955027,0.752152154
0,0.282838789,0.0046243008,0.00131985043
1,0.690893561,0.733877801,0.600960197
0,0.0301212889,0.0248194753,0.000873293245
0,0.189671812,0.00618926504,0.000506462016
0,0.0443435663,0.0963974825,0.275884131
0,0.405550681,0.0459503561,0.0182971322
0,0.0671081344,0.717778223,0.0138776277
0,0.0365850609,0.279913113,0.0571805368
0,0.479220621,0.0573710892,0.767277626
0,0.303557859,0.521310153,0.0709849377
1,0.885206294,0.981965145,0.990151024
0,0.477965271,0.0441628043,0.0333231691
0,0.12051377,0.000953955858,0.0198861306
1,0.578199171,0.703552389,0.969369346
0,0.5092851,0.488695294,0.0209884486
0,0.0618110492,0.0197872505,0.886130394
1,0.625135947,0.430580937,0.978005552
0,0.0281702646,0.352694604,0.28066478
0,0.428082777,0.371203239,0.268787159
0,0.30132124,0.0379765943,0.00584733033
1,0.461740703,0.833806555,0.979046525
0,0.406345886,0.570978501,0.0447287517
0,0.158542108,0.0266875579,0.00822392591
0,0.257733925,0.519165496,0.00769871429
0,0.1005408,0.152955276,0.00171869235
1,0.669480548,0.990650079,0.962350277
0,0.0574852891,0.616050552,0.0239402393
0,0.215500411,0.404625478,0.0386239155
0,0.182174774,0.0562766386,0.00051843598
0,0.755960027,0.107837034,0.0262389493
0,0.461403037,0.481372449,0.00108773776
0,0.227109955,0.152530329,0.000547953244
0,0.833581539,0.00350636556,0.00425174915
1,0.972775552,0.942063898,0.994232844
1,0.692199724,0.902573587,0.995520718
0,0.140034152,0.0362741234,0.0298281132
0,0.00554278187,0.176308001,0.0560233042
0,0.420651799,0.140122867,0.000834151536
0,0.147941664,0.193887504,0.131308843
0,0.22675106,0.00449508175,0.021165002
0,0.123025579,0.0202957918,0.00104367273
0,0.669268253,0.210585942,0.0521855274
0,0.0627542767,0.376119359,0.00859580942
1,0.870532679,0.271301753,0.993240482
1,0.193341119,0.49745663,0.930929325
0,0.524773403,0.0558866159,0.022006004
""",
"""Truth,Linear,Forest,Fusion
0,0.418124691,0.019319647,0.044152298
0,0.00269887025,0.256053202,0.0102128066
0,0.148972731,0.128541058,0.000860408567
1,0.10445784,0.49312639,0.336038618
0,0.4791564,0.000441696018,0.00559409421
0,0.402926086,0.114743497,0.00142637413
0,0.257589139,0.00496045563,0.00621698214
0,0.00089577232,0.286136391,0.0514093464
0,0.108434019,0.00326564152,0.00114088346
0,0.0487278958,0.0742755423,0.00609218371
0,0.0268349052,0.0124831939,0.000332263763
0,0.248306371,0.370399162,0.000964970139
0,0.321831671,0.0229668758,0.0520265989
0,0.0554100713,0.324845919,0.0310143076
0,0.01632226,0.0494840322,0.00548028185
0,0.113418849,0.00170033532,0.00691286687
0,0.280101624,0.046301326,0.00255992903
0,0.0468209577,0.0134870734,0.335517941
0,0.122292185,0.00753530638,0.067010915
0,0.0738364511,0.0190629618,5.5854023e-05
0,0.126690822,0.000978843606,0.0352856834
1,0.0334029483,0.551391901,0.839113064
0,0.653023996,0.368130109,0.0106087604
0,0.55460302,0.00277456347,0.0129410052
0,0.0165475924,0.0386117596,0.502343119
0,0.414561734,0.0117423451,0.00636223965
0,0.173082111,0.0029264691,0.0838030806
0,0.0522445177,0.0287254365,0.0323638228
0,0.0583723531,0.0206146628,0.584764095
0,0.00175187804,0.0543683547,0.0517868944
0,0.0406369711,0.011745073,0.000256974556
0,0.321785181,0.000257934971,0.00358105034
0,0.0207034945,0.0409327434,0.00272596432
0,0.00598355093,0.419384385,0.00136049424
0,0.0285079992,0.0617007157,0.00217776913
1,0.045663571,0.908855672,0.302584012
0,0.0567541955,0.262287968,0.188837493
1,0.360235984,0.229581984,0.242254833
0,0.0361757935,0.0159006444,0.0187117585
0,0.595710266,0.00663228294,0.0274572329
0,0.199904936,0.0564803139,0.000130224379
0,0.00297709169,0.0349892454,0.34880787
1,0.600751252,0.44962507,0.274172724
0,0.218277346,0.0105409719,0.00644149187
0,0.349780239,0.459121207,0.0691815347
0,0.00859079091,0.0150916168,0.00853950963
0,0.0521219165,0.182605475,0.000270403372
0,0.00507497323,0.0978809748,0.00535526496
0,0.0375865786,0.224995311,0.0155601039
0,0.0715158842,0.0117895824,0.0171724759
0,0.152660926,0.142382615,0.36151453
0,0.0279881872,0.0574233095,0.000188216816
0,0.0210847922,0.0714924697,0.541053182
0,0.0374113136,0.0208162955,0.024590596
0,0.0220719298,0.0188613584,0.0185444056
0,0.0373689825,0.0102131449,0.000621145659
0,0.00475074378,0.0125879576,0.00621228771
0,0.274723724,0.00590755513,0.061704162
0,0.00863882728,0.0234760533,0.0130957903
0,0.102474504,0.219250055,0.0004951606
0,0.0900343036,0.012261699,0.030090795
0,0.0152331179,0.0389660981,0.0066803009
0,0.0101183045,0.0900305733,0.00473652857
0,0.067902431,0.00732834465,0.0043260188
0,0.00457173899,0.000609632284,0.0313047803
0,0.332774516,0.00666786848,0.00669179405
0,0.0682669226,0.0942121396,0.0270568579
0,0.0405164782,0.0242653988,0.00334281068
1,0.0305589379,0.0772488498,0.976498128
0,0.170542775,0.00643752064,0.000299311921
0,0.03687039,0.000547669503,0.019838727
0,0.183140211,0.813067259,0.000749832248
0,0.15391763,0.0764914045,0.0405730214
0,0.0567094406,0.871815099,0.0043505529
0,0.0920453417,0.0352893984,0.877352111
0,0.00671162157,0.00813814106,0.000947041781
0,0.0408009268,0.000310680294,9.37173478e-05
0,0.183609455,0.00309035104,0.0402554842
0,0.0101213236,0.681467696,0.000361973169
0,0.0852868419,0.0114287411,0.0258752737
0,0.380823812,0.0810195967,0.35494012
0,0.0141557768,0.132504697,0.000366721817
0,0.198005491,0.0705622829,0.0113020824
0,0.0779564291,0.0554688838,0.000488240346
0,0.00481712979,0.137393292,0.00332934017
0,0.370344736,0.00805441677,0.000495698122
0,0.0349302709,0.000178318958,0.000324588839
0,0.132502324,0.416284908,0.525490606
0,0.342860858,0.281401516,0.00120060008
0,0.228792075,0.347884068,0.000585116641
1,0.0080948006,0.322341197,0.999662408
0,0.192538251,0.099301314,0.00462437631
0,0.114778722,0.0752168871,0.0479062252
0,0.0291975897,0.352574766,0.0316958484
0,0.0884868827,0.0529168361,0.00555622761
0,0.678765998,0.147262166,0.922316067
0,0.0308170655,0.000452582431,0.0239139278
0,0.152539153,0.0127104703,0.000410260953
0,0.353047224,0.0982041544,0.00109522285
0,0.236562695,0.0863992286,0.047909395
0,0.160290986,0.0189820498,0.00159202691
1,0.176975103,0.0286251501,0.763776552
0,0.239312771,0.0057421307,0.00294733392
0,0.0183473534,0.0087013169,0.013930168
0,0.0477804458,0.573620002,0.0155183778
0,0.0758390835,0.0225372238,0.0093566942
0,0.238034465,0.000702102673,0.78052723
0,0.548927894,0.0299372613,0.00335933424
0,0.00915213732,0.0493895628,0.000179561956
0,0.195459,0.0995736838,0.001929889
0,0.00317295353,0.101287069,0.0839101036
1,0.164749537,0.224439944,0.147124723
1,0.129313071,0.0712985182,0.97008233
0,0.163014129,0.0688054298,0.00111258064
0,0.162246402,0.000631585863,0.000566434203
0,0.0253373354,0.0020791607,0.0139208142
0,0.0479577374,0.0146753392,0.0427078348
0,0.151214473,0.0224749364,0.0154444521
0,0.0100081325,0.0118581665,0.0224644795
0,0.114701837,0.010562154,0.191927515
1,0.227517733,0.997421335,0.637016669
0,0.0551975377,0.0341106175,0.0733583457
0,0.108893816,0.0805635202,0.00337722658
0,0.353147618,0.107106389,0.330819933
0,0.369984837,0.00164322246,3.37768515e-05
0,0.103407231,0.0546514606,0.00224313268
0,0.0770010534,0.00384878769,0.00137067104
0,0.651716667,0.157113206,0.0441626093
1,0.233112691,0.234989439,0.932536751
0,0.624186233,0.00165514576,0.000272071767
0,0.419476298,0.01873745,0.143826423
0,0.0241034206,0.177276502,0.482143194
0,0.0496150916,0.421293087,0.393443706
0,0.0268820398,0.019501162,0.454889764
0,0.113543571,0.00531935494,0.000362087807
0,0.0224199555,0.0874335054,0.365435335
0,0.0384310351,0.0417630468,0.0155988569
0,0.700527822,0.0096025413,0.238937321
0,0.172878716,0.107568686,0.00742332754
0,0.11332551,0.479418042,0.00750768442
0,0.323558649,0.0272193711,0.00165529322
1,0.520074615,0.198344335,0.985119859
0,0.380241024,0.326884925,0.000987887085
0,0.0326082448,0.422142912,0.0209472756
0,0.278661477,0.0164729206,0.00145160788
1,0.372602481,0.836434267,0.463890651
0,0.341561533,0.00388528878,0.00171496249
0,0.0608242584,0.0649471298,0.000220929298
0,0.406828786,0.0750354633,0.00510956301
0,0.261070592,0.000477016919,0.0121259222
0,0.507707045,0.197370906,0.00821205649
0,0.0145248116,0.000590256272,0.00324095286
0,0.307869503,0.00111372956,0.302275109
0,0.0319273543,0.0799229392,0.00329012513
0,0.0572498623,0.00697234758,0.0634484041
0,0.310824782,0.00776725594,0.0124985679
0,0.103024985,0.00671288264,0.360479305
0,0.0149954311,0.00495692854,0.0399295119
0,0.0416552116,0.00280642457,0.0141242319
0,0.0230295079,0.546550383,0.000695142377
0,0.0380807365,0.0123169802,0.0203695429
0,0.226644561,0.701741996,0.0369748325
0,0.105875492,0.263474947,0.00828472762
0,0.345355235,0.135072965,0.00188635368
0,0.183550198,0.000197493635,0.0121827328
0,0.0137332511,3.34992487e-05,0.0104180261
0,0.0252934235,0.00155667889,0.00511187282
0,0.033044586,0.0288813259,7.68450355e-05
1,0.615171903,0.00745532729,0.363424745
0,0.0637219168,0.0806405078,0.000169767651
0,0.00729567165,0.0615973457,0.0109966855
0,0.263284192,0.0634692775,0.771570274
0,0.0416429418,0.10004211,0.00809922066
0,0.0735030172,0.00146302576,0.965991838
0,0.122800032,0.286620025,0.863498097
0,0.680421925,0.0143769654,0.204788403
0,0.0359310365,0.0159973571,0.206369838
0,0.307554593,0.00534856532,0.00414717203
0,0.107744119,0.00961419119,0.0177648289
0,0.0303183304,0.0873496554,0.0319219098
0,0.353585419,0.445935977,0.117493988
1,0.528610368,0.0821811528,0.105963659
0,0.00833333885,0.0318623568,0.00180333912
0,0.0766839451,0.14123909,0.000712152085
1,0.160508341,0.997755419,0.337084991
0,0.236252554,0.354585801,0.0671600468
0,0.0617136523,0.00268107255,1.59157753e-05
0,0.0405377001,0.0321873088,0.0217048972
0,0.037659176,0.111949212,0.0262020113
0,0.0509977823,0.0168543543,0.167330734
0,0.279171168,0.0165380399,0.00871574324
0,0.0611256831,0.0708246403,0.167508318
0,0.439919694,0.0150180717,0.00174662141
0,0.0188528765,0.307932064,0.00123317924
0,0.0542162419,0.218818459,0.00207411049
0,0.0298503961,0.141958632,0.00124459351
0,0.115324444,0.0049500059,0.000881744957
0,0.367851116,0.106494411,0.0155780887
0,0.0257505419,0.0789848408,0.00107515933
0,0.108955517,0.0278654327,0.012427832
0,0.0951257316,0.000816778825,4.63192949e-05
0,0.00706688233,0.25147648,0.00152817765
0,0.0617970795,0.00346228525,0.130285251
0,0.308086364,0.153674619,0.0407381294
0,0.257182123,0.123447655,0.000729039009
0,0.10090968,0.00367022061,0.00266636223
0,0.0707760965,0.0118280532,0.00934827029
0,0.0953006976,0.0183602839,0.00262165416
0,0.118362378,0.129105535,0.0510534214
0,0.0425096389,0.127164451,0.00692667517
0,0.112170631,0.353702138,0.0248099874
0,0.0172326079,0.00197392662,0.00115080893
0,0.105664657,0.00923801546,0.000228073032
0,0.325517625,0.0635182216,0.429960394
0,0.151316308,0.272913305,0.000552338197
0,0.078938925,0.0111945137,0.0213916925
0,0.016747334,0.00437325353,0.342081399
1,0.250690689,0.459497405,0.560150394
0,0.0240403861,0.311963048,0.00435669985
0,0.163601398,0.287684064,0.00774081631
0,0.0184037218,0.0369325908,0.0445995868
0,0.092505552,0.030734285,0.0234185774
1,0.507676446,0.10677162,0.962746141
0,0.198809157,0.173505102,0.106066421
0,0.494932561,0.0506310569,0.000750622772
0,0.0104526676,0.020498518,0.00091157861
0,0.00723123339,0.0130602005,0.00392095417
0,0.0807407767,0.00402078022,0.0109951296
0,0.692953727,0.0344892542,0.0452333935
0,0.00792367804,0.014182759,0.00148862056
1,0.0295419185,0.387310683,0.127914947
0,0.00280330512,0.0234887556,0.0166045822
0,0.146050076,0.0213694171,0.0148232625
0,0.142939088,0.142627889,0.00192837868
0,0.201901809,0.0123223085,0.0682991559
0,0.0779463737,0.328453815,0.00252249468
0,0.194660589,0.126870409,0.860342166
0,0.0275052875,0.0295265487,0.000465607128
0,0.0479255099,0.0959165823,0.000367998018
0,0.172004364,0.00564877628,0.00218645242
0,0.0949678602,0.030717498,0.000130881353
0,0.0513300228,0.0129168548,0.930306655
0,0.132009667,0.00695674004,0.00910014968
0,0.058851337,0.109076415,0.0294529543
0,0.0464385692,0.73959889,0.011813543
0,0.183266832,0.0136909109,0.00218526532
0,0.0717263311,0.00634688921,0.345264792
0,0.0175988826,0.0539478714,0.00122148915
0,0.0330022281,0.00286611601,0.149765284
0,0.243679538,0.389376759,0.00174297795
0,0.0652705903,0.257338564,0.923127083
1,0.167799288,0.0491599401,0.96860982
0,0.0424645471,0.00593105166,0.0116194321
0,0.138214084,0.0174750209,0.00139049925
0,0.277109423,0.00624791422,0.00233639906
0,0.0394756835,0.0416202506,0.00267135104
0,0.0619686039,0.18061222,0.00163327238
0,0.0411151755,0.0349465672,0.549981616
0,0.0298301617,0.890142947,0.00577814033
0,0.00538211701,0.0134215177,0.0277383899
0,0.0368993866,0.450800704,3.942769e-07
0,0.100896522,0.089667374,0.00404414266
1,0.965313814,0.918463995,0.0419338242
0,0.0712022837,0.00102112376,0.00927691523
1,0.582774522,0.0772730284,0.728207009
0,0.123874391,0.00314525141,0.000246651179
0,0.507436252,0.158345019,0.295281995
0,0.0537784248,0.0290582209,0.485444568
0,0.0949697425,0.101469142,0.000121066275
1,0.205527362,0.631382415,0.435556921
0,0.428726631,0.147483081,0.0127506363
0,0.0933414883,0.15605567,0.0580906744
0,0.0380694352,0.0051097472,0.0786083463
0,0.0406281906,0.00601911402,0.0248477495
0,0.143722621,0.0386754906,0.0904370934
0,0.762125765,0.0209553898,0.00246561129
0,0.0502204766,0.00866937081,0.00399537788
0,0.00126154086,0.00552593966,0.000353459829
0,0.158827805,0.18045284,0.319643238
0,0.0102410811,0.895397944,0.0321820376
0,0.0350877195,0.00150071121,0.00245848694
0,0.0198038241,0.280939797,0.0640431209
0,0.024100283,0.00989476705,0.000707575992
0,0.0153793861,0.0186575396,0.422637042
0,0.0911258204,0.032905174,0.00408217558
0,0.40167711,0.216583492,0.0307414409
0,0.13450739,0.0614628136,0.0124634524
0,0.0459058454,0.0966203957,0.0496334991
0,0.0823535646,0.296867121,0.101423219
0,0.203563626,0.00236017462,0.00120219809
0,0.0288231802,0.0225542191,0.0132817026
0,0.253081372,0.00122651125,0.034052724
0,0.0234764205,0.000574167674,0.00371258743
0,0.0736968183,0.00864508009,0.0139309451
0,0.0856653524,0.124400338,0.000490368423
0,0.0818210808,0.0113732468,1.64866187e-05
0,0.716552294,0.687590986,0.000455414881
0,0.0474642784,0.00230837433,0.16141309
0,0.0347526838,0.00251573628,0.0010875984
0,0.159232384,0.691870008,0.00963709707
0,0.0898693816,0.00164390183,0.00138715163
0,0.164224927,0.152952714,0.000164466465
0,0.17354651,0.0082202344,0.0116135884
0,0.059095163,0.29614078,0.00135722274
0,0.0103304107,0.478384916,0.00130090053
0,0.186307016,0.300808476,0.00414753175
0,0.0160526593,0.00136744624,0.0580659496
0,0.214655087,0.200215104,0.00457326573
0,0.0343698324,0.00390163829,0.00117342945
0,0.0571949834,0.0064565273,0.0604161891
0,0.041308695,0.0045427904,0.000700426414
1,0.394257094,0.111905886,0.942910599
0,0.0821735971,0.0486453009,0.479572218
0,0.0487528546,0.00341039396,0.00462321592
0,0.0936497199,0.735143462,0.899106826
0,0.0211171016,0.0722418702,0.00071712566
0,0.0793256613,0.0232859256,0.0151222645
0,0.256035383,0.00121702355,0.00938401759
0,0.341488561,0.236209759,0.077973203
0,0.193069142,0.0325935974,0.525438151
0,0.0531395393,0.0264872752,0.0860417647
0,0.0740990209,0.0127960243,0.00234043726
0,0.110661865,0.000574664842,0.355336992
0,0.107552664,0.016221721,0.00540077217
0,0.0258919186,0.046931397,0.0080348754
0,0.0894221546,0.0165743975,0.00455467954
0,0.0637022869,0.100745084,0.00165103518
0,0.00864213093,0.0034286939,0.004609682
0,0.0471204056,0.0677240982,0.0839991864
0,0.291597288,0.128931231,0.000613819825
0,0.598357273,0.176126429,0.00359806193
1,0.139848728,0.0725728735,0.297363254
0,0.0864701225,0.00256427755,0.000610722982
0,0.12463366,0.0357187833,0.121676335
0,0.158490509,0.0118496924,0.00184904577
0,0.0161710426,0.00716500973,0.139168649
0,0.00626337706,0.00295649989,0.0223565053
0,0.00553989693,0.113606816,0.0233122977
0,0.0247330484,0.00845550969,0.000615298894
0,0.054453616,0.0167994718,0.000238326287
0,0.470331021,0.00322052469,0.0142239921
0,0.30566199,0.896450228,0.00232950275
0,0.0730226046,0.0102585813,0.0294264624
0,0.0204937451,0.0312239868,0.0155204267
0,0.0391355801,0.0370645467,5.2803435e-06
0,0.359324396,0.02041574,0.000157787222
0,0.62126141,0.721997684,0.00704218834
0,0.0180601563,0.0361836486,0.050141376
0,0.0484534709,0.0535676546,0.00636377117
0,0.0159037088,0.026320763,0.0434100087
0,0.0214765935,0.0142915273,0.050067445
0,0.0479745153,0.00193043117,0.0173213214
0,0.0756311083,0.0401541338,0.000112392981
0,0.0663625032,0.0302071411,0.000180170007
0,0.325231828,0.000251248902,0.0104427255
0,0.0527668584,0.684353564,0.0320506616
0,0.0298020763,0.0339635737,0.471993923
0,0.019007637,0.100628224,0.278174421
0,0.041825914,0.00537421565,0.0120394003
0,0.0402581277,0.506330848,0.000224458925
1,0.516959681,0.683582842,0.761300213
0,0.467020284,0.151223428,0.000260792109
0,0.363765657,0.372301801,0.0203952352
0,0.492035498,0.161907548,0.000166342688
0,0.477600905,0.184330387,0.00011526722
1,0.264952645,0.0239728629,0.395103376
0,0.0616771522,0.0411473071,0.22235117
0,0.0115401457,0.0019699174,0.000244846563
0,0.720255337,0.00754681882,0.00142919846
0,0.0509289148,0.0369109536,0.0204027304
0,0.00348086996,0.00489270097,0.000682792979
0,0.0402136099,0.0482615447,0.00104427317
0,0.0305503875,0.0177856258,0.00632299505
0,0.0770734766,0.00286907671,0.0713400727
0,0.189490116,0.00743305217,0.000654031552
0,0.0405804618,0.0242267,0.218425339
0,0.499799536,0.0991880253,0.0168061795
0,0.100611663,0.103550341,0.00324217717
0,0.0241222067,0.070251848,0.00471173233
0,0.164997113,0.220455858,0.000452119537
0,0.0625191316,0.00228569231,0.144892269
0,0.0118207342,0.125234552,0.00142614118
0,0.220890071,0.0066463407,0.0284916714
0,0.575362776,0.026215016,0.0116043339
0,0.056445234,0.00747971815,0.0311320212
0,0.454369902,0.0784724864,0.000246952093
0,0.0449901218,0.0772152322,0.160729705
0,0.250228608,0.109682297,0.0138671678
0,0.0209813069,0.00672228627,0.0127569539
0,0.0192869051,0.155256273,0.0951362874
0,0.205506406,0.00883080038,0.229838657
0,0.0808499595,0.000636555344,0.00593647284
0,0.346518448,0.00748739205,0.00292718115
1,0.114548649,0.679290794,0.705275267
1,0.529252635,0.980071215,0.311918085
0,0.014071565,0.337173594,0.0208347083
0,0.0445863445,0.00444455144,0.00328667073
0,0.0126792889,0.0253548553,0.00109909915
0,0.0854437887,0.0193053179,0.0147506921
0,0.401131096,0.285972374,5.19325952e-05
0,0.162926854,0.331630886,0.00575951617
0,0.87934542,0.011424561,0.00113577207
0,0.024503308,0.105086454,0.128582781
0,0.0212705868,0.0121761768,0.007820587
0,0.0640729193,0.0553735854,0.00192554357
0,0.146700333,0.0120258067,0.00451433587
0,0.155848575,0.0497229531,0.00146165963
0,0.0331077218,0.00489604394,0.0674018458
0,0.0706479392,0.0326748198,0.000647004155
0,0.00466667702,0.160707568,0.00148408008
0,0.0204709325,0.218136704,0.00287001267
0,0.12077623,0.134158982,0.0331966084
1,0.116830891,0.642368756,0.407196714
0,0.258996045,0.00286386091,0.000134801273
0,0.0246188437,0.00106343616,0.00239366825
0,0.292399296,0.795222437,4.10647346e-05
0,0.0225125271,0.224802763,0.00607106606
0,0.0682224387,0.00828758671,0.0133529703
0,0.098762229,0.077434718,0.00133585332
0,0.00832429926,0.0156536433,0.0008293111
0,0.0457443237,0.0396734424,0.000502346012
0,0.0287702313,0.032454351,0.000600619356
0,0.531451341,0.166308749,0.10413836
0,0.167441234,0.0725608937,0.040528901
0,0.680278615,0.00118754083,0.0360927666
0,0.00330253051,0.163887247,0.000371706508
0,0.0202438211,0.00519238648,0.00208011487
0,0.178509193,0.197099656,0.000680676111
0,0.183998942,0.152557613,0.109011298
0,0.0535860568,0.0340505478,0.00541254501
0,0.176439786,0.658337436,0.00267949081
0,0.0523146702,0.0124983999,0.000676325282
0,0.0998810312,0.0190703109,0.0365396695
0,0.0482390543,0.291225143,0.00264864162
0,0.195174388,0.00628877622,0.0139407034
0,0.004613231,0.00626716215,0.19361939
0,0.368485027,0.0228940266,0.0118315672
1,0.643020418,0.326732946,0.8569883
0,0.250727178,0.020679568,0.129739745
0,0.203015793,0.0321986613,0.0134153781
0,0.01424145,0.0395025293,0.00470255912
0,0.0176652014,0.0657155709,0.000330614488
1,0.732227543,0.684085535,0.0333101914
0,0.223286419,0.0637771797,0.000391211092
0,0.0783085858,0.0354078085,0.056029018
0,0.0106520309,0.252152137,0.0390078608
0,0.264704827,0.0563083937,0.000409766626
0,0.054782392,0.043377496,0.000210827957
0,0.102886468,0.00661243787,0.0420712604
0,0.110380244,0.0139358412,0.144219535
0,0.055851344,0.0111084065,0.00010757808
1,0.299636734,0.406010216,0.970534786
0,0.0363487222,0.0149841064,0.0617526531
0,0.0460540739,0.0254776026,0.0399448031
1,0.0770231249,0.250388264,0.816937816
0,0.166700197,0.061550637,0.000276389631
0,0.0166067157,0.0308470981,0.00460582102
0,0.011772204,0.016494506,0.378820005
0,0.397272092,0.10045582,0.003545727
0,0.172307496,0.0195707628,0.00150240233
0,0.0684947563,0.0214819066,0.000102691236
0,0.0651444665,0.299827518,0.236291028
0,0.0722671516,0.41107237,0.0678656525
0,0.0139320271,0.341503914,0.00229952753
0,0.130848087,0.00198916037,0.0292609007
0,0.786468176,0.00187006931,0.0173096724
0,0.0476552249,0.00944648613,0.00382383582
0,0.070780214,0.137632704,0.015746833
0,0.10668661,0.100147934,0.622803688
0,0.023120192,0.00507042353,0.00192473321
0,0.248276762,0.00171639362,0.2204186
0,0.0932565231,0.127733714,0.00154290511
0,0.121044001,0.0130861856,0.0381136439
0,0.0146686927,0.0206806305,0.00158631814
0,0.104863828,0.367570811,0.000918684902
0,0.518631888,0.830737877,0.13776751
1,0.375494579,0.571937156,0.978851243
0,0.0668126044,0.00366118213,0.00174091804
0,0.25407382,0.00754671859,0.0654615165
0,0.00311821119,0.00402487942,9.31874656e-05
1,0.034642914,0.801978861,0.835260079
0,0.577444319,0.0681303136,0.000368699256
0,0.0939826206,0.00148275222,0.000158931565
0,0.0200354913,0.074796034,0.0572766542
0,0.0790751759,0.0942157265,0.0251068228
0,0.205294865,0.0307512746,0.285211067
0,0.141456657,0.0767786218,0.00917232047
0,0.0304760582,0.121932399,0.000211217896
0,0.0359885037,0.00998554405,0.039454574
0,0.178129468,0.0195743247,0.307566621
0,0.021644821,0.0100777046,0.245659498
0,0.182400955,0.252114209,0.000933487044
0,0.112165816,0.00440061228,0.00027637793
0,0.0662469947,0.0676435143,0.84177636
0,0.0292710559,0.293211703,0.00112360465
1,0.558271866,0.547655766,0.992215541
0,0.0823160771,0.0716469742,0.00161361388
0,0.0724560262,0.000924763439,0.0913837633
0,0.163605908,0.00481885416,0.0348670093
0,0.227446487,0.0135182823,0.000189878333
0,0.0303282265,0.0462483043,0.0696720335
0,0.0777122892,0.00171229983,0.00164988872
0,0.0687137755,0.122402323,0.0517556953
0,0.092659544,0.014451152,0.13830705
0,0.571989067,0.0250527574,0.0113339546
0,0.0824304318,0.137952056,0.0757890622
0,0.490616523,0.00141543469,0.0219607822
0,0.0830048913,0.434068021,0.000361771036
0,0.0482735126,0.186591435,0.046340755
0,0.357881023,0.016233773,0.594221667
0,0.015582224,0.129771724,0.0955351839
0,0.0595898437,0.807072744,0.00452868961
0,0.0221356908,0.000964231938,0.00519049546
0,0.00412759763,0.0351476426,0.073002103
0,0.326077554,0.015169784,0.0810943942
0,0.356664342,0.130558527,0.00400050275
1,0.183517258,0.603554287,0.94115486
0,0.382328167,0.0021574121,0.000796353866
0,0.124235521,0.0387415212,0.0229598013
0,0.0218448129,0.264630305,0.00258026286
0,0.00809671949,0.00319164432,0.0193045198
0,0.0694633949,0.0304967478,0.0301458549
0,0.0182713809,0.176006321,0.147630272
0,0.0343915612,0.122838348,0.333375849
0,0.0191937156,0.0577143848,0.780620651
0,0.0263890387,0.10848219,0.000327125308
0,0.0210263401,0.0738182399,0.0314300873
0,0.189928008,0.023309479,0.0157420112
0,0.0659180169,0.010853617,0.692682433
0,0.0202826018,0.145598764,0.0293298474
1,0.0181620133,0.149935836,0.129706244
0,0.215529972,0.0225780403,0.145777011
0,0.0980083766,0.0465799966,0.0485041801
0,0.215644743,0.634389411,0.103334665
0,0.112426487,0.484712968,3.42513755e-05
0,0.0509424527,0.00456555948,0.00968266411
0,0.0312425214,0.72924363,0.013393575
0,0.0211245605,0.0648524934,0.0320541194
0,0.115728081,0.42657791,6.72411346e-05
0,0.0762274822,0.0041624782,0.00292604701
1,0.240074413,0.125944709,0.961651091
0,0.223429367,0.128386898,0.0122070185
0,0.00695919999,0.143077143,0.000491639987
0,0.171789793,0.0153752694,0.000133718233
0,0.0496464877,0.0621636708,0.0439327564
0,0.0410897171,0.00166427791,0.00312699521
0,0.38334726,0.013313375,0.00203345084
0,0.0214113504,0.20985122,0.0176380333
0,0.0672621461,0.00833585548,8.7972323e-05
0,0.0229410711,0.027609468,0.000209213173
0,0.00253280141,0.0858533369,9.25878207e-05
0,0.0600836389,0.00212489144,0.160224193
0,0.0478007741,0.0310782757,0.438538309
0,0.148907173,0.778816427,0.000105252816
0,0.224804012,0.0319824712,0.00785524354
0,0.112594992,0.00805807002,0.000269273603
0,0.062347089,0.00804879639,0.000744381759
0,0.0690355009,0.0743948249,0.0075970621
0,0.0239390576,0.258822461,0.00180399052
0,0.190635839,0.386039273,0.000589981233
0,0.139420795,0.0164491699,0.00483197842
0,0.0094818011,0.0391008754,0.0454416221
0,0.0141976131,0.236160853,0.093524191
0,0.0991585894,0.0286758806,0.973546384
0,0.078385584,0.00316209448,0.00584961412
0,0.333081969,0.130625372,0.00625285687
0,0.0752991621,0.120123693,0.337356615
0,0.159472884,0.0170699181,0.000514569861
0,0.00667861694,0.00476169129,0.000215605366
0,0.339197212,0.0480526758,0.00194859059
0,0.0169575202,0.0322641459,0.128095985
0,0.099896462,0.0172115369,0.00821602632
0,0.147383041,0.00505996873,0.00290112097
0,0.110433702,0.00550914593,0.00274618242
1,0.220863806,0.324320532,0.964556579
0,0.331818399,0.366586406,0.0574116355
0,0.0537331364,0.198873412,0.0199301331
0,0.470518893,0.0288405159,0.0107114916
0,0.0241614233,0.0354624741,0.0462042441
0,0.185384257,0.310455951,0.471402144
0,0.0838144176,0.0118493971,0.0700866114
0,0.0879969617,0.00397795499,0.0004442189
1,0.386348518,0.556787879,0.840435637
0,0.102837933,0.0159963837,0.000333400364
0,0.68064561,0.000454571001,0.00461652274
0,0.28528672,0.0857603022,3.993877e-06
0,0.0497389302,0.000645634089,0.0613397457
1,0.53207044,0.719100035,0.998240792
0,0.192730931,0.251121335,0.00781998949
0,0.106704156,0.29040277,0.000280735656
0,0.285387777,0.00817092496,0.0979295367
0,0.399021794,0.0743387862,0.221371374
0,0.168191971,0.552608293,0.00694480549
0,0.129863278,0.0329563573,0.000116878038
0,0.0151119485,0.00597224444,2.03207352e-05
0,0.0772288675,0.023568938,0.00098708402
0,0.0962862773,0.010627755,0.000524710268
1,0.00975250667,0.112288084,0.301449512
1,0.267556576,0.741453003,0.692045689
0,0.00520275459,0.0684192785,0.0144533581
0,0.00443659275,0.00124021134,0.000789272999
0,0.098991268,0.0631104046,0.193068955
0,0.080518068,0.250862173,0.00727165379
0,0.0226519328,0.0037435867,0.0380331783
0,0.189140578,0.0455640365,0.00162650014
0,0.0841646051,0.028345655,0.00241014904
0,0.838104814,0.220467483,0.000649947466
0,0.158980406,0.0114726972,0.0138792917
0,0.000665347977,0.628930893,0.00130063729
1,0.0675194428,0.962408154,0.278149038
0,0.00835329254,0.0842919679,0.00811113577
1,0.0686216796,0.833856057,0.987982824
0,0.386850422,0.00426427025,0.110269637
1,0.501341751,0.399002751,0.720753973
0,0.522057772,0.0866561998,0.000440147217
0,0.00556988371,0.0299220762,0.0101674568
0,0.221311672,0.00498099614,0.00262767462
0,0.0100325132,0.0107147433,0.00294788482
0,0.0184945028,0.0201801166,0.304523689
0,0.0269465626,0.0482126022,0.026489743
0,0.00346865723,0.236275753,0.000902723787
0,0.00709313198,0.0324453736,0.00312380737
0,0.0622055808,0.0751750175,7.78831956e-05
0,0.122225819,0.0110644248,0.758140361
0,0.12261205,0.0105930832,0.0164199426
1,0.301090014,0.0643181627,0.163118379
0,0.0183757163,0.00120852993,0.0986170538
0,0.228585066,0.0190576522,0.210161008
0,0.0192807651,0.0386121937,0.000201160443
0,0.214167547,0.0103927224,0.00898160521
0,0.05699385,0.00711629807,0.0243481164
0,0.236044596,0.0512697632,0.000986610632
0,0.73882409,0.038689981,0.012311478
0,0.144590951,0.00455787281,0.00347388076
0,0.0299126127,0.454500899,0.0110288409
0,0.0360784878,0.00160935553,0.0514739856
0,0.162258184,0.00595185172,0.000475393649
0,0.12556741,0.0314285785,0.00670012457
0,0.0329699482,0.124766264,0.013204564
1,0.303395889,0.349187339,0.993131848
0,0.329792524,0.0608832521,0.0338524832
0,0.145288375,0.00317987055,0.000326142313
0,0.551367089,0.00455603034,0.00829066491
0,0.366948587,0.208375786,0.0624656398
0,0.0263876266,0.232672802,0.000813710469
0,0.228661534,0.0448996162,0.482076239
0,0.0063825301,0.00126058757,0.000567244222
0,0.772267535,0.00547099796,0.121773632
0,0.134602576,0.0410430243,0.000156525804
0,0.000753505981,0.00497701172,0.000113325661
0,0.130727965,0.348572846,0.0203003258
0,0.0026416533,0.0632278055,0.0257924584
0,0.0121236476,0.460751435,0.0123103087
0,0.0757615816,0.183969551,0.00186301089
1,0.396823589,0.496997795,0.909322383
0,0.0960769319,0.000333611187,9.04072041e-05
0,0.344828935,0.000508356168,0.000302709132
0,0.0489265777,0.124418555,0.00188764884
0,0.0139299136,0.00335414243,0.0106821349
0,0.0272907333,0.238120298,0.00260365705
1,0.06059524,0.962768793,0.872707581
0,0.000566089455,0.0109045347,0.586571059
0,0.215884559,0.410782887,0.0150824807
0,0.208892449,0.0437929029,0.0670024758
0,0.12281651,0.0165160227,0.00100860933
0,0.153134925,0.33883272,0.00660172238
0,0.0938524466,0.00362434428,0.00211433341
0,0.0454620621,0.0135729154,0.0166119966
0,0.0175604601,0.0758347318,0.000614492684
0,0.699820024,0.0768453793,0.0278853888
1,0.846413552,0.033513615,0.999741629
0,0.0256668204,0.0025057851,0.00242166981
0,0.0428255366,0.0819542811,7.01904663e-06
0,0.0153252306,0.0107967201,0.000367350531
0,0.207839268,0.0228220941,0.00472370321
0,0.338243008,0.0059203385,4.9230544e-05
0,0.0935644314,0.0124836533,0.0312900152
0,0.00743322051,0.185391197,0.00193062931
0,0.0632337141,0.307326431,0.000233430001
0,0.0112896036,0.071055027,9.64682635e-05
0,0.0642597908,0.12253692,6.1537872e-05
0,0.00657604884,0.160881388,0.00162904545
0,0.0242731675,0.0383457173,0.000607461926
0,0.0190867246,0.0257388575,0.00685296686
0,0.103213562,0.0315367707,0.10490457
0,0.0106949399,0.816831145,0.0101774886
0,0.162624541,0.0144405547,0.0242213782
0,0.0608585702,0.161406013,0.00784944175
0,0.0507222782,0.0210327204,0.000780948016
0,0.00167835085,0.00129518142,0.000689647127
0,0.136906567,0.0136939927,0.00252394512
0,0.0363403097,0.05142872,0.102605291
0,0.0414857224,0.00163948269,0.0195339183
0,0.0285412388,0.0440667894,0.192441971
0,0.258907199,0.0145482407,0.00734834979
1,0.440947056,0.570077197,0.382580603
0,0.118314977,0.650017748,0.00051898219
0,0.161112636,0.23046735,0.425210292
0,0.300517028,0.203299895,0.123383845
0,0.272254744,0.110818317,0.103294817
0,0.710623247,0.0176723884,0.105201288
0,0.0862868105,0.0124920865,3.24407615e-05
0,0.0343558136,0.0129706446,0.00058619089
0,0.0165582474,0.0773609732,0.0392237075
0,0.699196406,0.000443475198,0.00947579173
0,0.0207631645,0.0829000987,0.242387083
0,0.0445882394,0.0108196752,0.000510053279
0,0.04141192,0.00529398038,0.62998564
0,0.0630795976,0.00333477489,0.00442008911
0,0.136726312,0.00129454456,0.022513574
0,0.266740151,0.08446716,0.0318592571
0,0.0204805654,0.000426412411,0.0212071
0,0.0915731548,0.00200651671,0.000874839135
0,0.0911690842,0.247733706,0.052426113
0,0.506443886,0.111594535,0.0465712056
0,0.0378227716,0.919378553,0.000194408062
0,0.0154993208,0.00285713675,0.0350259541
0,0.0580148181,0.0207650886,0.00192024243
0,0.0393364273,0.0146208291,0.000251522807
0,0.0173800281,0.0155243097,0.004497675
0,0.12995278,0.00176471772,0.0201702701
0,0.107714713,0.675946325,0.0568685457
0,0.227393665,0.0797264575,0.00152162966
1,0.0507215544,0.211202701,0.990749718
0,0.481943774,0.14354153,0.0050277784
0,0.0675978979,0.324980333,0.0287910114
0,0.0240485682,0.0166177016,0.000399797547
1,0.465304258,0.0234280738,0.806960732
0,0.198239812,0.0657200501,0.306098055
0,0.0397167458,0.420080605,0.0326624953
0,0.0097954193,0.0429436716,0.00136239726
0,0.0316691442,0.0101258715,0.00534672406
0,0.0144763494,0.00744617993,0.000951970848
0,0.0253720428,0.00145266852,0.0485010079
0,0.25195503,0.0377152863,0.00260638968
0,0.131621133,0.00377868042,0.00667933138
0,0.179670497,0.0276853318,0.00174075431
1,0.669228856,0.496318317,0.955357285
1,0.113808347,0.0214820474,0.483342239
1,0.363319802,0.972372674,0.472391702
0,0.0284449062,0.0382553505,0.00269388066
0,0.0423543127,0.158242873,0.151219288
0,0.0165194067,0.0350514579,0.126540453
0,0.025240829,0.237002569,0.233521885
0,0.0464888311,0.112613619,0.0047107871
0,0.175715171,0.0626054912,0.00496329737
0,0.390602799,0.276385875,7.07101164e-05
0,0.0429756099,0.340745374,0.00343167616
0,0.243002216,0.600675272,0.00132217009
0,0.00248148461,0.00791504776,0.040578844
0,0.531081134,0.0636471936,0.0124246776
0,0.0665717171,0.0340434064,0.158409004
0,0.0542634477,0.0162576197,0.0216065796
0,0.013430796,0.00131302289,0.00831115581
0,0.0441161143,0.00666867152,0.0027419907
0,0.0461021496,0.0502316345,0.0200429695
0,0.0227610094,0.0019084556,0.00287757256
0,0.110701794,0.0771837036,0.000416492491
0,0.468764443,0.00550051033,0.0782267118
0,0.369883177,0.089788595,0.000830957664
0,0.340381869,0.0562948383,0.000638184894
0,0.247586519,0.0571751247,0.00643411692
0,0.199286973,0.213648458,0.00944157268
1,0.435489965,0.540802108,0.997130083
0,0.175335635,0.00827172074,0.066978962
0,0.00377866482,0.00365214609,0.000533587988
1,0.0498472187,0.916612964,0.927495702
0,0.0472567788,0.0579804626,0.0518435139
0,0.246941631,0.0716470798,0.465565661
0,0.132272733,0.361943041,0.00115513453
0,0.120314504,0.0787352032,0.0239247177
0,0.0589727344,0.0267573478,0.211729515
1,0.383362944,0.852309789,0.874784636
0,0.0662656931,0.00344353838,0.0336049493
0,0.0778212047,0.00437797472,0.00271331676
0,0.0492489433,0.271822164,0.000485736345
1,0.230246498,0.925703877,0.147713735
0,0.172612674,0.691776976,0.00101073228
0,0.181755376,0.492459739,0.0193415964
0,0.244601812,0.0279843223,0.000625570249
0,0.152181873,0.00456328518,0.00830630857
0,0.217025099,0.0442639619,0.000707772007
0,0.184942396,0.0133291601,0.000895302221
0,0.0270796979,0.374525619,0.000386392966
0,0.112424732,0.0749410259,0.00435665834
0,0.299543107,0.0905399236,0.00726360739
1,0.0551371831,0.628976184,0.00825768782
0,0.123715743,0.00221856497,0.004844435
0,0.0923374827,0.00178546359,0.00261221899
0,0.189708482,0.0836529692,0.00213765148
0,0.0931075858,0.109776137,0.000763559562
0,0.0911378072,0.0988670763,0.000648081731
1,0.086183339,0.972015813,0.600548977
0,0.0891674976,0.0686856932,0.447506801
0,0.0335645496,0.351044621,0.00131638763
0,0.148504563,0.145384685,0.000168300741
0,0.270787695,0.0696921343,0.000504458771
0,0.0933787197,0.029359857,0.741827459
0,0.0107959546,0.797461018,0.00643302986
0,0.356046118,0.26080923,0.000877043388
0,0.0751553363,0.0411554634,0.000439788359
0,0.169129662,0.897909361,0.0224159424
0,0.00890606817,0.00355401463,0.03358338
0,0.244997551,0.0186280095,0.00526309187
0,0.00780826554,0.613763894,0.207793655
0,0.0149519885,0.0101689071,0.597195987
0,0.0173551519,0.0656741962,0.00850829161
0,0.0201822295,0.0202387616,0.00116085945
0,0.028183777,0.07651169,0.00427179216
0,0.120660312,0.169821529,0.0678955717
0,0.360179443,0.0140734179,0.0222802624
0,0.133378765,0.0112320283,0.000843984615
0,0.0177773036,0.0494405607,0.00694105019
0,0.0123319366,0.0544527381,1.40113739e-05
0,0.0207284053,0.0483880231,0.0183503439
0,0.133006246,0.143476798,0.0127309014
0,0.00232461602,0.00699091755,0.00022804967
0,0.0230548638,0.0437317223,0.00108831667
0,0.0823906126,0.00388748922,6.38012173e-06
1,0.239384047,0.796960484,0.547692229
0,0.102435625,0.00795723589,0.0010020659
0,0.705889441,0.0121358144,0.000958186533
0,0.0110974048,0.125673116,0.114770999
0,0.0955327768,0.0381684304,0.655790645
0,0.0519683307,0.644141985,0.0187910336
0,0.189096486,0.504178615,0.000102818558
0,0.048527957,0.108893009,0.137745915
0,0.254436801,0.0781006407,0.00227335293
0,0.215213322,0.180451935,0.0274755121
1,0.733269908,0.901673048,0.564806911
0,0.0261103464,0.0186821221,0.0103346342
0,0.0381033458,0.134112415,6.64643604e-05
0,0.0814859845,0.00122635618,0.0231978292
0,0.0484718187,0.00618167634,0.0217186657
0,0.0365504027,0.234740984,0.0163821998
0,0.335736182,0.0184118477,0.000646184991
0,0.161617897,0.101713943,0.00193752312
0,0.00845300976,0.000136459439,0.0146509697
0,0.567891467,0.0475848847,0.0358772194
0,0.294424475,0.0021897063,0.016495212
1,0.0136168768,0.09079451,0.620292191
0,0.0934831668,0.125058701,0.125829825
0,0.00526601324,0.904181227,0.10696079
0,0.173454847,0.0502016652,0.000158433482
0,0.201501966,0.0879183351,0.379420158
0,0.00844428072,0.00516840071,0.0210687366
0,0.00693044878,0.00045010366,0.0103721626
0,0.00792046296,0.0048212372,0.00231671892
0,0.147648229,0.682721165,0.214089785
1,0.347363284,0.483971554,0.919329856
0,0.17339534,0.0701793587,0.0096172875
0,0.00549358049,0.21839836,0.090879468
0,0.0893168153,0.00453512665,0.522242089
0,0.0150088746,0.0291995445,0.00209738309
0,0.0270799551,0.150531767,0.00495635205
0,0.167646101,0.017869997,0.00220183334
0,0.5613055,0.508428056,0.119800129
0,0.0614306575,0.0549523703,0.0781221477
1,0.050843004,0.468788117,0.586275262
0,0.729895766,0.017697765,0.0150855063
0,0.317880032,0.0276574086,0.0165671069
0,0.0306452872,0.153967032,0.00217181567
0,0.123208289,0.00556836634,0.00364060478
1,0.562014514,0.972217668,0.00626582564
0,0.0723737422,0.00758440483,0.0802961314
0,0.180243226,0.000990703287,0.000448030628
0,0.0161574547,0.00169602372,0.00324219088
0,0.847647416,0.212015843,0.0751374213
0,0.16299445,0.000164354912,0.0339297187
0,0.094090766,0.0099501512,0.00838835981
0,0.149473864,0.0166461899,0.00195169268
0,0.101622216,0.0422270851,0.0518920612
0,0.154477614,0.00262204532,0.0112086198
0,0.0164844834,0.00100234432,0.0345858773
0,0.00128574696,0.00437481011,0.00513414539
0,0.043709452,0.00713311514,0.114002838
0,0.301403471,0.00770098242,0.00733193933
0,0.0146619845,0.342992254,0.0107692724
0,0.132928071,0.0847751131,0.00416752403
0,0.0305500319,0.00628674417,0.000268304675
0,0.0252203189,0.0676734569,0.116801355
0,0.00622858737,0.0118218564,0.105395811
0,0.232253548,0.932455219,1.36095038e-05
0,0.0342605411,0.0205549422,0.0546334646
0,0.14902339,0.0019997241,0.0176612882
0,0.0335206986,0.0225603572,0.000900538571
0,0.200441807,0.0233171146,0.163430076
1,0.0475302924,0.487375809,0.902537204
1,0.183729708,0.0204298356,0.560958081
0,0.213269965,0.0532321186,4.87515774e-05
0,0.138721269,0.0511745839,0.00201380339
0,0.300991778,0.143096437,0.349451539
1,0.452269216,0.481036032,0.0842999365
0,0.167431685,0.0412804596,0.000611778139
0,0.0508400205,0.00211488439,0.000423712042
0,0.0777761379,0.0133797559,0.0174358334
0,0.17901708,0.568666159,0.0357621502
0,0.332259518,0.00891412486,0.51119101
1,0.953114747,0.963064824,0.458726021
0,0.234398493,0.64497518,0.126405074
1,0.705978544,0.140413558,0.838253263
0,0.199334539,0.00472519964,0.00285870315
0,0.0925976512,0.0293938967,0.00612760839
0,0.506364984,0.18137195,0.000403009169
0,0.0899993609,0.00473288328,0.355144178
0,0.0587236827,0.0367490837,0.0081148451
0,0.0122175811,0.33070731,0.155870657
0,0.136584768,0.00717901439,0.354824789
0,0.094449856,0.101254332,0.0308922137
0,0.00647760102,0.697074403,0.00133154619
0,0.301274995,0.0282866983,0.029614864
0,0.408995137,0.159546823,0.369131282
0,0.128752713,0.0145648101,0.162425343
0,0.417297945,0.000802550637,0.00802885241
0,0.109050576,0.0858206921,0.000395078337
0,0.0041961013,0.0306966008,0.0343091085
0,0.517963297,0.00669968997,0.000692348177
0,0.0558139933,0.0620769006,0.0113606855
0,0.0725405489,0.0048669058,0.287027509
0,0.00102282806,0.505348094,0.367637025
0,0.166388754,0.338090344,0.367324621
0,0.424090305,0.297405369,0.0116619739
1,0.724952003,0.703520481,0.103838087
0,0.0609038453,0.127235139,0.348004744
0,0.1633814,0.250249184,0.0328830435
0,0.112816275,0.00328260391,0.0437362312
0,0.0619765837,0.00437456139,0.0260179837
0,0.0131851818,0.040534571,0.01378878
0,0.0295505533,0.00054287673,0.375824151
0,0.285599557,0.0712408295,0.00509567173
0,0.0114249534,0.0513113047,0.0984677302
0,0.292541246,0.0275752556,0.174627083
0,0.23027548,0.00732402429,0.128443746
0,0.0145305694,0.00496110096,0.148415091
0,0.0703782723,0.0167746316,0.0145842617
0,0.0742063039,0.0106243141,0.0408623176
0,0.0145739482,0.0343280758,0.00191978619
0,0.0384962638,0.0152526768,0.000126633827
0,0.0740930542,0.123649668,0.027972703
0,0.127845127,0.000686234827,0.000437069729
0,0.00405015109,0.00339549211,0.00116945809
0,0.146348874,0.170770856,0.00158119627
0,0.202340567,0.403503385,7.1380274e-05
0,0.0166103058,0.0162982199,0.000898512235
0,0.489432632,0.0247086562,0.0824453252
0,0.181028234,0.184085002,0.000235059486
0,0.110712794,0.0032563117,0.00173912588
0,0.28039893,0.00383687129,0.0174006274
0,0.115953785,0.0287709551,0.0046648834
0,0.00530291154,0.206225087,0.00471124241
0,0.0802912263,0.0364694899,0.0110874597
0,0.163866291,0.000311288687,0.00487426568
0,0.268336051,0.081674489,0.000994921724
0,0.122157195,0.446465806,6.04754331e-05
0,0.0183344343,0.0478869088,0.134683059
0,0.0767260142,0.00195621393,0.396736664
0,0.0651252395,0.0161029994,0.246744737
0,0.542685602,0.0103268802,0.0118748452
0,0.0748441263,0.0613798444,0.0243989354
0,0.0172079226,0.00224172559,0.664768779
0,0.0179683515,0.0620500332,0.00281846418
0,0.0671639518,0.055121007,0.0109586263
0,0.16403993,0.0296533169,0.499412903
0,0.35733581,0.004198616,0.00939614371
0,0.0388772821,0.196480351,0.000698768782
0,0.0755476186,0.323403389,0.895967794
0,0.028499191,0.000591093227,0.0722063354
0,0.0649147209,0.000367561408,0.00730523063
0,0.402836054,0.104674151,0.473204526
0,0.100031307,0.239343029,0.000774195401
0,0.0268668435,0.00018927489,0.0162847493
1,0.515502807,0.699270125,0.36119777
0,0.164810496,0.115599111,0.00112442199
0,0.207975018,0.00603434073,0.001170913
0,0.0662435873,0.0127548857,0.000203347558
0,0.0991131586,0.0243128019,0.715903501
0,0.0834570323,0.000368976787,0.0222001538
0,0.0123709952,0.0419495826,8.90087686e-06
0,0.0187806212,0.290169451,0.00560947082
0,0.0164219737,0.00161503692,0.00518308278
0,0.337913057,0.545827305,0.0683907996
0,0.112378685,0.00176236851,0.0237684692
1,0.0700981074,0.463829607,0.145493622
0,0.0908654292,0.00582055677,0.00403636849
0,0.219608929,0.0573939862,0.0574238231
0,0.053298571,0.126002807,0.00919771237
0,0.292817787,0.0193110483,0.0122482063
1,0.19264587,0.491052532,0.505181293
1,0.0229493549,0.485164358,0.640331137
0,0.0317347815,0.0273440231,0.417529166
0,0.608389186,0.0481637482,0.10530481
0,0.144097219,0.0100880671,0.00509599092
0,0.0673209054,0.435527802,0.0341075588
0,0.0335360725,0.00534852291,0.0786950519
0,0.179010777,0.00944941973,0.0145877326
0,0.165990883,0.00371454343,0.194299939
0,0.0044881524,0.00521956494,3.5684289e-06
0,0.146165728,0.000356306886,0.00128028297
0,0.353847673,0.0010687081,0.000506202044
0,0.0219170962,0.0208904153,0.00553649437
0,0.0116495635,0.0523574193,0.74721285
0,0.147752536,0.114217647,0.00409380161
0,0.219605929,0.210935225,0.00366871909
1,0.42953769,0.204780066,0.919918405
0,0.0112311053,0.0279096735,0.390097232
0,0.0535482352,0.0806654338,0.00028626631
0,0.153419394,0.00357561823,0.0777263506
0,0.0515494014,0.00535377013,9.92517837e-05
0,0.339726779,0.00834401435,0.00106273998
0,0.107692852,0.106998479,0.0173678821
0,0.00750191994,0.224594667,0.400286609
0,0.0520181275,0.618232489,0.0220664301
0,0.00988834539,0.0109178812,0.00615277442
0,0.755356145,0.616701698,0.0119039487
0,0.0105854511,0.106888151,0.0320035474
1,0.205933911,0.89911483,0.936034569
0,0.043863825,0.654462464,0.0276759087
0,0.00107960412,0.114983421,0.0110133297
0,0.14415728,0.264466275,0.00162154167
0,0.0201602284,0.0017847607,0.000715592082
0,0.0481928988,0.345551165,0.0192249667
0,0.0171216914,0.00156015615,0.00850286696
0,0.59082359,0.0241014008,0.0374933497
0,0.0210732805,0.251022265,0.000883866524
1,0.438182413,0.216082321,0.816240516
0,0.0419254856,0.017099811,0.00775440901
0,0.0455757886,0.203744221,0.00463975533
0,0.382169396,0.122029031,3.384758e-05
0,0.0919852658,0.264511937,0.0705045321
0,0.135314891,0.213209963,0.00297971675
0,0.436729258,0.000144814915,0.00477684864
0,0.095233032,0.0324002642,0.00066177713
0,0.0536451684,0.1008189,0.206652697
0,0.527890369,0.0580705835,0.0200746376
0,0.121219085,0.0551258731,0.0182625547
0,0.0887265316,0.00477631197,0.232153785
0,0.0322937578,0.00446033721,0.00263008529
0,0.0170576456,0.263393871,0.00023372469
0,0.0508614017,0.0058473855,0.00403391968
0,0.811326534,0.0872180146,0.00135504605
0,0.0255061401,0.00396737102,0.00220755889
0,0.340432758,0.0585830743,0.00961784327
0,0.017600693,0.00236552453,0.00177930658
0,0.305387629,0.793756072,0.130749375
0,0.592390847,0.329127076,0.0697919081
1,0.210257913,0.943358445,0.175966779
0,0.0833984085,0.0452123511,0.373136217
1,0.0451490091,0.424039977,0.685107969
0,0.0819584385,0.0232272867,0.0155545607
0,0.225503987,0.0148289926,0.00703087517
0,0.0675971387,0.598438403,0.00200394051
0,0.0669917312,0.0722215578,0.406272743
0,0.00706186698,0.00824888341,0.915799141
0,0.0329242518,0.18551513,0.000631916712
0,0.0183423053,0.00833345266,0.424593515
1,0.281807241,0.997604303,0.671933503
0,0.134410109,0.0162230531,0.0031485912
1,0.600717052,0.00650944713,0.478887667
1,0.242465036,0.866414055,0.0400686298
0,0.496446956,0.414529105,0.000288609287
0,0.00664057172,0.014053906,0.00398961866
0,0.0352920329,0.0608402461,0.0965706258
0,0.0414360647,0.287413327,0.0976110159
0,0.173042396,0.0094588524,0.107649796
0,0.165963047,0.0199039455,0.0364436157
0,0.211244601,0.320535306,0.983505016
0,0.0798938088,0.107563501,0.0112834677
0,0.115272836,0.0223328743,0.00352547417
0,0.124613071,0.00828087475,0.0265017403
0,0.00113929562,0.444607604,0.356425493
0,0.00667884868,0.0161893557,0.183962554
0,0.0416169203,0.000698924725,0.000508690481
0,0.220132362,0.0197320993,0.250323379
0,0.0368433667,0.00525389984,0.167082453
0,0.13511795,0.0268745332,0.0454590945
0,0.0939682459,0.0448626371,0.674536776
0,0.332397876,0.0109544007,0.0292538508
0,0.0278562966,0.00986949444,0.00104890994
0,0.0802453575,0.0437575274,0.0128541925
0,0.0119186612,0.00642263927,0.0796965077
"""]
if __name__ == "__main__":
    main()
