"""ROC曲线  /  ROC curve   ·   roc
二分类接收者工作特征
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_roc.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   mineral   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   thermal   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   fusion   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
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
        "palette": "mineral",
        "rows": 620,
        "cols": 4,
        "seed": 1874839575,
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
        "seed": 1991678381,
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
        "seed": 28420411,
    },
]
KEY = "roc"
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
0,0.0771948244,0.162200271,0.159510074
0,0.445022085,0.372972259,0.0149132511
0,0.826872024,0.242472463,0.121930588
1,0.68427254,0.558539704,0.25761268
0,0.31967094,0.0893559465,0.00487682271
1,0.905660023,0.593991337,0.847357936
0,0.542365349,0.0433628288,0.517194382
1,0.554295159,0.933477424,0.994728614
1,0.550458218,0.895517594,0.986712536
0,0.459319712,0.274362106,0.495351894
0,0.748771476,0.0707221153,0.321979235
1,0.799820283,0.867696432,0.96994221
0,0.370727948,0.904177017,0.00158997444
0,0.505663087,0.762632406,0.0723098771
1,0.213587796,0.983041879,0.998201545
0,0.694132437,0.167160015,0.125360323
0,0.375506397,0.204171916,0.125678196
0,0.509319366,0.207344614,0.0963421734
1,0.87613645,0.493761056,0.860003269
1,0.608673706,0.903407785,0.969368748
1,0.954456891,0.903810742,0.719758023
1,0.407157838,0.983322573,0.545118034
1,0.259751148,0.988265278,0.897426015
0,0.177172569,0.226483312,0.838349494
0,0.564038282,0.00911177487,0.0634908812
0,0.666578342,0.0927325956,0.00715495558
0,0.106922562,0.96424994,0.0210336936
0,0.359779453,0.109227583,0.0250050091
0,0.804556532,0.373136362,0.0140485681
1,0.713458296,0.874283613,0.980452505
0,0.411560311,0.0111977381,0.122133801
0,0.797184704,0.151005636,0.0207895185
0,0.281203446,0.114139972,0.00225404201
1,0.688327698,0.240176169,0.97416523
0,0.21950994,0.426977581,0.0639062224
0,0.239009984,0.493338602,0.000497405064
1,0.530017341,0.968394713,0.566747591
0,0.622726755,0.159107841,0.266591139
1,0.748421615,0.723447524,0.983545091
1,0.633358126,0.443068922,0.0646329622
1,0.844200955,0.916095319,0.96154446
0,0.230135633,0.379970082,0.0426507553
0,0.66824749,0.293601286,0.583810903
1,0.634016018,0.585643276,0.821090818
0,0.131416206,0.0435113344,0.0292496904
1,0.289151201,0.991623358,0.6199833
1,0.866539418,0.735328861,0.91943554
0,0.208532925,0.127035893,0.0123839371
1,0.474420462,0.931472036,0.973021428
1,0.238552155,0.895609659,0.690545413
1,0.551131086,0.953805959,0.96462688
1,0.0885459953,0.093294493,0.926135696
1,0.729122164,0.935619875,0.953931581
1,0.362213714,0.923125866,0.989487926
0,0.865599729,0.134909823,0.00547761252
1,0.287557343,0.959026596,0.987647669
1,0.659635842,0.953903512,0.974248524
0,0.675844042,0.021196464,0.0747911807
1,0.854807795,0.302511065,0.394433856
0,0.190521463,0.388262026,0.460740591
1,0.76564304,0.978841269,0.734697552
1,0.863323783,0.969370876,0.998165538
1,0.713674459,0.749402582,0.998677913
1,0.50592761,0.980299758,0.688213303
0,0.768606428,0.00626160328,0.282959751
1,0.965889017,0.663701667,0.977839439
1,0.838678873,0.873705639,0.588796258
1,0.850050632,0.733439317,0.974954418
0,0.150626692,0.35358387,0.0812122425
1,0.822236572,0.547452683,0.884271897
0,0.267185847,0.638185316,0.00239889801
0,0.102593247,0.146805874,0.00162305556
1,0.193012087,0.748664807,0.977225931
1,0.397126765,0.693862458,0.995866128
0,0.338188384,0.535264368,0.010184574
1,0.906484902,0.880194074,0.999648049
0,0.538633045,0.0601349408,0.150067926
0,0.298517199,0.159160179,0.131977453
1,0.962613777,0.529608065,0.950696416
0,0.335912406,0.608894915,0.00948674273
0,0.861318441,0.107654067,0.0268249695
0,0.355770008,0.665291983,0.0907683959
1,0.421058076,0.3709092,0.997160368
1,0.312320003,0.79913126,0.974629254
1,0.819482587,0.674898539,0.867218153
1,0.325504843,0.288850984,0.932375652
0,0.45099146,0.324145751,0.0486448111
1,0.959506721,0.493723888,0.756587494
0,0.116769263,0.245679305,0.232605931
0,0.733370447,0.146612805,0.0984062688
0,0.691911683,0.0222538408,0.0316364432
1,0.580873676,0.795305359,0.865074955
0,0.740871168,0.00282760021,0.183135978
0,0.759365521,0.968848756,0.00300834788
0,0.400331789,0.0109848985,0.101655087
1,0.379383308,0.944699072,0.975317535
0,0.536467493,0.353797659,0.0081862038
0,0.422592466,0.00154422036,0.0276079829
0,0.477460464,0.113461204,0.0698908771
0,0.532974868,0.0782954683,0.0225978329
1,0.527586139,0.770105063,0.771826643
0,0.224615424,0.0282249091,0.00592595983
0,0.267459939,0.438223299,0.000133019798
0,0.565632159,0.636037072,0.0371862791
1,0.595914933,0.632634306,0.924664494
1,0.784120297,0.967596172,0.135923027
1,0.357212067,0.985229745,0.49717844
1,0.653353265,0.888615033,0.993058848
0,0.0848737492,0.796429656,0.0065786101
0,0.220133555,0.027774829,0.0169458152
0,0.0966058521,0.0844328216,0.0564827504
1,0.920701473,0.99081672,0.984005272
0,0.308519622,0.060172744,0.140123661
1,0.217944561,0.816475236,0.999693546
1,0.110268116,0.795737571,0.982472691
1,0.920247989,0.917887478,0.891712197
0,0.171005009,0.0329091807,0.32285338
0,0.284591167,0.00227775416,0.271766333
1,0.832034863,0.926611965,0.951377705
1,0.301571666,0.889518783,0.868883509
1,0.81501331,0.0854822341,0.75455099
0,0.171059321,0.898291344,0.636431982
1,0.945383768,0.980363283,0.349168812
1,0.462516039,0.987617464,0.99798993
1,0.339143805,0.943567549,0.991669032
0,0.570504772,0.295035618,0.0086871682
0,0.828051862,0.428668764,0.000423568381
1,0.691681831,0.985978518,0.939246223
1,0.912294023,0.258011045,0.912884757
0,0.498116534,0.0441522234,0.00222014606
1,0.82556577,0.960825316,0.59188771
0,0.396014691,0.168566014,0.0334445947
1,0.352375502,0.962968039,0.524990682
1,0.774406807,0.977674169,0.702535927
1,0.89105066,0.931742798,0.998499064
0,0.80412768,0.0788575977,0.118222071
1,0.201506939,0.995208503,0.972139639
0,0.808472058,0.0475014685,0.00299915789
1,0.578655257,0.915415908,0.993190645
1,0.23181463,0.557600001,0.985132281
1,0.523955916,0.859698953,0.574611669
0,0.622499984,0.171607072,0.0594259109
1,0.51241239,0.784923485,0.793646649
1,0.740477715,0.99506368,0.367549619
0,0.146347689,0.162637911,0.00837700324
0,0.226309668,0.161490398,0.0183207462
0,0.103753064,0.378286823,0.263697332
0,0.207125437,0.822674293,0.0351738928
0,0.406733316,0.279056862,0.381011701
1,0.440572061,0.926180949,0.896767745
1,0.300296578,0.927580744,0.947107537
0,0.250690094,0.844399439,0.00149947425
0,0.332201322,0.28418861,0.534768103
0,0.227241805,0.102524728,0.0129198727
1,0.603037866,0.742848737,0.999316431
1,0.752776107,0.801787398,0.917875689
1,0.873185111,0.0873347852,0.878021927
1,0.692527521,0.953898367,0.735494754
1,0.754729583,0.800912508,0.0445273337
0,0.35661612,0.0110176355,0.954289476
0,0.269998383,0.0545466584,0.0289508641
0,0.293467752,0.267460527,0.108634613
1,0.188679277,0.734851129,0.640352056
0,0.607300499,0.10354947,0.0728088031
0,0.400949385,0.0123821565,0.0345731273
1,0.17631673,0.699874602,0.922962244
0,0.105734376,0.0808105388,0.00327160812
1,0.821348128,0.257079045,0.998508469
1,0.297397609,0.660635372,0.918240321
1,0.689752162,0.137298737,0.334435051
0,0.652092941,0.159194767,0.010619892
1,0.157226039,0.770808267,0.945654472
0,0.503465018,0.34241445,0.135336883
1,0.476192318,0.847549582,0.973787055
0,0.93446573,0.0329695522,0.00179402561
0,0.811191012,0.0145468779,0.0559698289
0,0.129439482,0.0700481206,0.0824308134
1,0.71236526,0.548364333,0.995621868
1,0.908611159,0.972381624,0.998650653
0,0.82811471,0.126102441,0.0260019803
1,0.242933669,0.894733887,0.884215066
1,0.508397327,0.618761404,0.991771626
1,0.720030057,0.827757492,0.889105315
1,0.614073831,0.853139565,0.957655276
0,0.117453908,0.866842405,0.473786314
0,0.445542749,0.0255988838,0.0737498233
1,0.719751453,0.955992057,0.641569133
1,0.895737684,0.842166428,0.968189822
0,0.590873293,0.506366395,0.00984739613
0,0.316186153,0.237325256,0.00720233208
0,0.148328385,0.157850122,0.0221328043
1,0.671387011,0.885254879,0.976577392
0,0.506889452,0.0428834375,0.0315924277
1,0.750142387,0.861648559,0.709540958
1,0.394934991,0.965224212,0.982872552
1,0.597541502,0.691534133,0.67945981
0,0.826459754,0.0616725053,0.00846806335
1,0.869359038,0.454656654,0.875593813
1,0.651087486,0.836771004,0.887122749
1,0.687729907,0.977279562,0.997919297
0,0.416749774,0.0499369752,0.00809102708
1,0.13651158,0.71484535,0.76103023
0,0.510567547,0.405690842,0.0178121166
1,0.980731739,0.864013547,0.866253571
1,0.784195892,0.981819124,0.940394252
0,0.43157691,0.40156383,0.0106843825
1,0.80226028,0.329137165,0.938070221
0,0.179554713,0.855599422,0.00210800817
0,0.14783557,0.0675919833,0.689027695
1,0.37143293,0.739700498,0.937370097
1,0.863553932,0.933810416,0.989815887
0,0.445444082,0.520361584,0.0596185389
1,0.942104733,0.956117277,0.983720684
0,0.0302660889,0.121834896,0.0301564548
1,0.326956132,0.982860304,0.984144378
1,0.629741086,0.987455564,0.733879955
0,0.662808475,0.744578884,0.995655637
0,0.455189555,0.402337527,0.561371536
0,0.285161921,0.40559755,0.13484116
1,0.268049752,0.904129292,0.874017863
1,0.805418713,0.925512383,0.953285034
0,0.699100969,0.440370035,0.0260797471
1,0.521187073,0.939389656,0.998740864
1,0.705511579,0.888269084,0.963948467
0,0.661100081,0.384834052,0.676046224
0,0.497575814,0.126893953,0.1890682
0,0.551916784,0.0293537206,0.00962093948
0,0.142836898,0.361862144,0.0474094665
0,0.480937165,0.558978093,0.588845771
1,0.325706993,0.724802905,0.932684123
0,0.209498955,0.32454682,0.173556638
0,0.198474172,0.904697424,0.185813667
1,0.724378214,0.942621205,0.998714513
0,0.201403428,0.0231404874,0.00551724651
1,0.43975558,0.932561982,0.808810754
0,0.739954234,0.0121852172,0.276288592
0,0.218529578,0.352479331,0.125149814
0,0.627069852,0.757470426,0.200937458
0,0.325938348,0.0845784345,0.321807266
1,0.717143939,0.994973982,0.69829415
1,0.545096989,0.375199899,0.983904644
1,0.473580304,0.962969602,0.993883205
0,0.6617618,0.0323288444,0.00242514606
0,0.241644316,0.660311424,0.0227440598
0,0.0798448426,0.0172967968,0.0184385637
1,0.728361643,0.908498683,0.996759718
0,0.450946788,0.0413271561,0.0130815382
1,0.268786273,0.828764975,0.999061656
0,0.335614976,0.157470243,0.530592323
1,0.735642554,0.988856547,0.999947187
1,0.50735134,0.943078303,0.415469878
1,0.455646856,0.952025627,0.952635076
1,0.0449305255,0.944211862,0.242253032
0,0.276483879,0.238812,0.00610667534
0,0.136809438,0.142574355,0.462478025
1,0.651075099,0.864658363,0.852761425
1,0.132138213,0.489220092,0.900557195
0,0.0950290197,0.00764376989,0.0235315815
1,0.643669026,0.833416281,0.164200093
1,0.550953365,0.471663924,0.978255403
1,0.946977231,0.0679710019,0.998588565
0,0.618060968,0.0559854806,0.0321969059
0,0.0422991237,0.115336343,0.0253570066
0,0.53144611,0.014942512,0.287174748
1,0.49427601,0.855035013,0.999067117
0,0.343795159,0.317916712,0.0525506428
0,0.478357037,0.0156494776,0.0151191226
1,0.585636329,0.948089575,0.989412075
0,0.347092792,0.0452098491,0.103598096
1,0.516047431,0.975154558,0.952477024
0,0.703359624,0.299801858,0.951089435
1,0.135681629,0.713935888,0.980982735
1,0.880686841,0.243278146,0.995266498
0,0.433249294,0.094224557,0.728138868
1,0.588495658,0.885172377,0.957358919
0,0.0904498754,0.472790174,0.00291405516
0,0.0895971627,0.0348556565,0.00966428806
1,0.481143355,0.6414365,0.720636794
0,0.72514067,0.0811950558,0.791846879
1,0.657173137,0.474205296,0.99837742
1,0.314632692,0.95284711,0.698010982
1,0.935310157,0.962322856,0.99712831
1,0.325490437,0.541079788,0.346383316
1,0.244693905,0.492100456,0.563475783
1,0.494350351,0.952158467,0.684390688
0,0.0738989141,0.702132607,0.160367977
1,0.119558862,0.644343145,0.948478684
0,0.423192628,0.300092246,0.061232938
1,0.795524367,0.98697418,0.980261423
1,0.342011044,0.843577896,0.981059788
0,0.599631252,0.123607181,0.0407016025
1,0.399071885,0.946798154,0.998174653
0,0.235842998,0.0424302039,0.0419596045
0,0.384495128,0.0554053879,0.142037282
1,0.281601811,0.980358091,0.105448451
0,0.717796187,0.265344531,0.0599650127
0,0.435112378,0.0512408447,0.00961557386
0,0.296516261,0.0607361644,0.0486190527
0,0.428374784,0.103007667,0.480089198
0,0.868551083,0.351282245,0.887332825
1,0.513156497,0.731706351,0.656529568
0,0.284936362,0.0379445559,0.316871652
0,0.112465901,0.170895303,0.0389499609
0,0.326103197,0.0196080215,0.0968068349
1,0.904250953,0.989196012,0.998656362
0,0.601397116,0.09848474,0.0680850324
1,0.774505207,0.989927374,0.865395093
1,0.841702297,0.706211892,0.983442262
0,0.0860751226,0.0346941492,0.023752674
0,0.235010802,0.678757116,0.0159581826
0,0.273948368,0.182489277,0.00214735734
1,0.735542355,0.212741525,0.915940935
0,0.173035949,0.123470284,0.0225192372
1,0.842575206,0.881236367,0.271903897
1,0.447347714,0.539699642,0.725738904
0,0.150753117,0.0375487124,0.0612874498
0,0.237672849,0.0102940889,0.305721689
0,0.171249523,0.516871535,0.424846959
1,0.381870883,0.893262706,0.997399713
1,0.324570142,0.760861712,0.753409214
0,0.600554736,0.867327027,0.119288304
0,0.484650499,0.235488734,0.36969298
1,0.852516113,0.97364371,0.906737611
0,0.121172308,0.152400812,0.00746402194
0,0.411131122,0.201613813,0.00365888364
0,0.29827206,0.0935869802,0.171728634
1,0.693392411,0.799931474,0.974219169
0,0.143120734,0.248569444,0.00329878204
1,0.342588926,0.663548222,0.997137681
0,0.820548,0.249456923,0.00207910736
0,0.755767978,0.0513116431,0.187749601
1,0.867208031,0.935762879,0.860785656
1,0.663244321,0.866967227,0.729144438
0,0.104670445,0.445372278,0.113273398
1,0.553661385,0.838971858,0.903792639
1,0.890594661,0.964369072,0.930190392
1,0.621918072,0.0628589246,0.905930766
0,0.018968182,0.0524547417,0.460572706
1,0.224319678,0.979263558,0.581987273
1,0.953084111,0.993752887,0.950751957
0,0.384342254,0.442641942,0.273049837
0,0.211307804,0.233836483,0.447399639
0,0.503865192,0.00607828617,0.476412812
0,0.226051651,0.639535025,0.0285165293
1,0.14370153,0.728201044,0.982285418
1,0.592461298,0.606500342,0.971248637
1,0.389948476,0.856536938,0.914272447
1,0.731722756,0.966443447,0.996229346
1,0.408393472,0.603768484,0.907122485
0,0.0373471943,0.240263953,0.110923529
1,0.858108048,0.492587547,0.979663564
1,0.874461657,0.829458131,0.824517746
0,0.411997925,0.930041208,0.0696492034
1,0.830265539,0.957342311,0.999591195
1,0.510698197,0.951658961,0.643777119
1,0.866955695,0.818148744,0.764410151
1,0.440516483,0.892657721,0.553231427
0,0.358605867,0.0531954119,0.269068075
0,0.304013508,0.227793236,0.975303019
0,0.54642674,0.632124906,0.043014134
1,0.919595047,0.935881924,0.644061453
1,0.504092303,0.877704275,0.749107127
0,0.0822393318,0.0313343914,0.580049612
0,0.128487958,0.0103351025,0.0290613084
0,0.0594984767,0.0391892385,0.0046904379
0,0.102718823,0.16594918,0.016764789
0,0.220704447,0.0324466952,0.00371685266
1,0.649053843,0.987002395,0.414803436
1,0.6327495,0.56554995,0.47132777
1,0.80335607,0.0788645549,0.972267215
1,0.880477323,0.880198874,0.943292006
0,0.839845823,0.0252407372,0.0118924683
0,0.567320187,0.333897473,0.113237294
0,0.0325914474,0.00316902167,0.262122881
0,0.763469058,0.134975457,0.194057656
1,0.255703604,0.989383813,0.728487905
1,0.383348374,0.384462297,0.812820079
1,0.393456888,0.99861973,0.850164493
0,0.704187431,0.0223541933,0.0541101378
0,0.156817231,0.0539777343,0.000272799118
0,0.567792626,0.849677236,0.0240632045
1,0.99297516,0.54723812,0.954903072
1,0.686566524,0.686711853,0.274197714
1,0.841435493,0.968343588,0.974512844
0,0.0509916682,0.067303464,0.320519397
0,0.404136851,0.00667509783,0.0123221722
0,0.62735396,0.568520772,0.138107099
0,0.844429481,0.510639123,0.0732916958
1,0.835327522,0.854496842,0.968992903
0,0.243414285,0.554820348,0.067768454
0,0.42190798,0.150021693,0.0274088211
0,0.293830055,0.00167723837,0.00105903055
0,0.0528050694,0.395492548,0.0156335147
1,0.365022875,0.866403927,0.904305354
0,0.273868225,0.0958354073,0.341221676
1,0.776906327,0.71673184,0.693311552
1,0.979207332,0.907738539,0.227271984
0,0.298917341,0.183688318,0.32965616
1,0.329885563,0.953510515,0.776354714
1,0.650590937,0.858745383,0.936626665
0,0.259138443,0.0218503686,0.00675203706
1,0.248520872,0.940613336,0.993609422
1,0.79025268,0.695390597,0.971828188
0,0.44529766,0.0495276354,0.00735687129
1,0.718058696,0.997489407,0.490159459
1,0.810765261,0.867498596,0.95761302
0,0.678026547,0.166480589,0.83279197
0,0.047716678,0.334367101,0.158713947
0,0.766633235,0.0149351944,0.378314452
0,0.646906842,0.344651297,0.104613061
0,0.289010704,0.0876692133,0.00479937825
0,0.896134621,0.106814598,0.321423686
0,0.0381300289,0.231332583,0.442635341
1,0.638002448,0.982095089,0.607758109
0,0.201376243,0.189649215,0.0104905664
1,0.0889858347,0.583257973,0.962123814
1,0.920558765,0.862685059,0.9855017
1,0.241064617,0.972358205,0.922181264
1,0.0800516397,0.397091648,0.760164861
1,0.104513356,0.883764145,0.987639682
1,0.951679242,0.672273845,0.759765038
1,0.909353479,0.614927823,0.897160829
0,0.175663898,0.0351807321,0.0408194277
1,0.862706966,0.361659867,0.984515936
1,0.855804534,0.613803226,0.975446741
1,0.842698804,0.917161981,0.955607404
1,0.320526359,0.943165811,0.989324944
0,0.131321795,0.0775997314,0.750869627
0,0.0616930582,0.737811746,0.0210437478
0,0.571914981,0.111671174,0.00253882692
0,0.163389465,0.0854418121,0.169049534
0,0.167904969,0.0603334572,0.0464450519
0,0.274271217,0.36203355,0.076208258
1,0.795409581,0.632533777,0.991427949
0,0.227354523,0.123384807,0.166633988
1,0.671924036,0.915970016,0.998096325
0,0.714772312,0.0338774874,0.121935095
1,0.941867073,0.832205101,0.810469719
1,0.906377896,0.759188107,0.994281555
1,0.0926903792,0.92720643,0.988299529
0,0.805375565,0.0320830604,0.0512883401
0,0.160951802,0.104902259,0.100186789
0,0.371746077,0.0270664119,0.0341223126
1,0.307674205,0.917406832,0.990211621
0,0.131586461,0.0777957982,0.0617396447
1,0.805916308,0.966803641,0.954223369
0,0.0796532082,0.0324215258,0.0222577799
1,0.891867853,0.804690624,0.749356956
0,0.109803405,0.0228411621,0.0403924251
0,0.336119364,0.0922824383,0.00171133724
0,0.545780912,0.140032126,0.00103339161
1,0.297471132,0.159754501,0.993074272
1,0.778099399,0.579391342,0.999167041
1,0.883239838,0.938935036,0.783266497
0,0.0426594517,0.552284037,0.0116852256
0,0.347443013,0.0495674337,0.136425557
0,0.078001774,0.0429239783,0.0217613578
0,0.0755576229,0.163045229,0.00351542036
0,0.359429393,0.00104089061,0.249251872
0,0.73127657,0.0105945466,0.000969177588
1,0.840437582,0.682428949,0.998946386
0,0.0987042487,0.342244684,0.00643912259
0,0.0419972096,0.0688218769,0.0408922792
1,0.70951467,0.849911642,0.9888313
0,0.143134095,0.0491291467,0.0847292403
0,0.741812109,0.418507829,0.0123516535
1,0.920162899,0.905735054,0.870523548
0,0.57499717,0.174903712,0.153506056
0,0.615350112,0.929965783,0.139299202
0,0.695747485,0.306164387,0.00044971206
1,0.463364784,0.948524245,0.986456809
0,0.646510081,0.0781849272,0.0227607206
1,0.715439225,0.656725934,0.924506543
0,0.250732749,0.175190774,0.176064881
0,0.117266689,0.0665479348,0.0662101009
1,0.256466488,0.618005735,0.848964633
0,0.490132868,0.60547146,0.0487546606
0,0.07723226,0.0293161879,0.230542427
1,0.783795656,0.676381163,0.926231155
0,0.097994889,0.235463518,0.0115385743
1,0.202551347,0.894571622,0.971186436
1,0.881408318,0.819221438,0.815230158
1,0.408665868,0.96575486,0.851164711
1,0.499408499,0.640216616,0.985870787
0,0.274338119,0.219407132,0.00477426961
1,0.4153987,0.817792039,0.994909542
1,0.434653797,0.994716718,0.563275483
0,0.118961758,0.120993272,0.018156078
1,0.62371316,0.914826768,0.996687205
0,0.21698893,0.276929448,0.00476276623
1,0.917388304,0.97746135,0.994712435
0,0.187298285,0.0495998973,0.0314815325
0,0.122359794,0.412608283,0.0491648016
1,0.760169131,0.77101903,0.995824756
0,0.626793776,0.479354345,0.0213647038
0,0.210741166,0.0038682269,0.0395115628
0,0.0972198057,0.132764827,0.0431366603
0,0.357323652,0.46263494,0.0270968738
0,0.174847176,0.0186794648,0.0211213991
0,0.595075944,0.605674629,0.286256516
0,0.421084511,0.0398050535,0.624816913
1,0.74270399,0.487577925,0.98546156
0,0.209863352,0.459038273,0.00487181424
1,0.587544722,0.853462601,0.477852611
1,0.602017104,0.937737401,0.976957284
0,0.123250776,0.00324985508,0.0571496918
0,0.346254622,0.542824727,0.00674872334
0,0.210198983,0.0784000171,0.0378033109
1,0.920833359,0.632423806,0.988686037
1,0.661601294,0.997516775,0.998858449
1,0.900139657,0.436562075,0.994202111
0,0.396024944,0.0379382515,0.357350851
0,0.154692921,0.115757767,0.148929467
1,0.876464981,0.268221586,0.998925622
0,0.626589351,0.107180142,0.187791876
0,0.849427671,0.0141636596,0.547524217
0,0.225627978,0.139532138,0.105711588
1,0.482763968,0.30028281,0.999842143
0,0.790876353,0.0502237527,0.242310812
0,0.585075202,0.0109488065,0.0851125535
1,0.507252178,0.783024795,0.780292086
0,0.594083865,0.584812682,0.00637027905
0,0.611678481,0.0962207214,0.76981406
0,0.0341351508,0.631741341,0.480067809
0,0.450325342,0.0429138451,0.0930234684
1,0.900245485,0.943182013,0.722140441
0,0.432270873,0.423207885,0.0699337819
0,0.598608706,0.553391694,0.569578507
0,0.157816869,0.32405615,0.0148494301
1,0.497468897,0.796760639,0.747233255
0,0.0493913349,0.383137852,0.290694059
1,0.744397743,0.85458724,0.905262595
1,0.641774817,0.69350703,0.938827406
1,0.770251489,0.92805617,0.256177216
0,0.417073035,0.0187840764,0.277975032
1,0.971173151,0.0238721788,0.867646715
0,0.275508654,0.0336550139,0.0014630472
1,0.708797104,0.883267233,0.986759724
0,0.441101731,0.0850333734,0.214834752
1,0.672398318,0.930755803,0.998324874
0,0.203671165,0.133691698,0.0831966073
0,0.635204028,0.385721272,0.122557982
1,0.276849519,0.627027676,0.839223499
1,0.753091039,0.550339252,0.726210031
0,0.499082534,0.964562182,0.0961292264
0,0.791454592,0.0234913137,0.127923099
0,0.572844207,0.0186889086,0.114849565
1,0.288820919,0.932516826,0.732042253
0,0.73231298,0.542214431,0.00115416303
1,0.805084224,0.747681413,0.968315807
0,0.0658163065,0.496145475,0.0662799062
0,0.513350065,0.0120408519,0.363806097
0,0.0916096915,0.0239691067,0.0449901632
1,0.5197007,0.952080209,0.953609922
1,0.829644994,0.948640115,0.994064185
1,0.0455777142,0.573561425,0.97408005
0,0.279788636,0.396246782,0.386520205
0,0.060085318,0.09946691,0.0306505537
0,0.241732091,0.128183502,0.255200303
0,0.205267059,0.278623882,0.00781177396
0,0.124075431,0.328116197,0.0174067284
1,0.895357756,0.970875759,0.985795068
0,0.550656499,0.0190651862,0.0301890469
1,0.0847922881,0.97983105,0.61785332
0,0.257715118,0.410095705,0.120772325
0,0.148861483,0.0354214765,0.0122474994
0,0.390315361,0.109480278,0.37847952
0,0.159477692,0.348116648,0.328161531
1,0.164530175,0.78946981,0.525041725
0,0.523643562,0.14388475,0.0026915824
1,0.717377812,0.960149297,0.943614164
1,0.571487574,0.755861769,0.759326952
0,0.485080411,0.311325859,0.299185895
0,0.245899315,0.0935046035,0.00492149301
0,0.0606734277,0.382726758,0.0373490484
0,0.483519237,0.0320307272,0.0839102428
0,0.361321022,0.0256083066,0.0219443987
1,0.785055972,0.560258968,0.00615907893
0,0.129802747,0.747516023,0.146675292
0,0.90740911,0.143908435,5.111306e-05
1,0.780587184,0.532720656,0.983500015
0,0.552112259,0.449888295,0.032180779
0,0.23396499,0.110236935,0.125553865
1,0.307100328,0.977863517,0.964287202
1,0.771660239,0.764369636,0.996294269
1,0.454013805,0.412500528,0.996398766
0,0.513657579,0.0938667845,0.0292724541
0,0.0583855748,0.248307355,0.020441988
0,0.465048928,0.879983109,0.00935631124
1,0.35314343,0.9930803,0.989068618
1,0.809560273,0.663373541,0.97548234
0,0.0959733101,0.0449598188,0.019522085
1,0.84773181,0.977240242,0.995722062
0,0.245092189,0.627952386,0.025313515
0,0.146820541,0.148932331,0.021414099
1,0.478276584,0.928326613,0.787876089
1,0.687708391,0.959813264,0.954414964
0,0.199947075,0.595169504,0.0145652854
0,0.0728252218,0.917466052,0.00702223587
0,0.451379864,0.527147663,0.00169093461
1,0.198699341,0.950556452,0.905194818
1,0.811067476,0.484834356,0.963244856
0,0.543160023,0.146969677,0.0141886094
1,0.621674007,0.992380324,0.930479295
1,0.827742347,0.924486416,0.800319976
1,0.454041267,0.962632003,0.947174614
1,0.237633283,0.944476163,0.867346839
1,0.884934381,0.763119408,0.980271229
0,0.678170969,0.274095338,0.308297527
0,0.155557755,0.0239986187,0.0395895472
0,0.633190736,0.733851165,0.0617958423
0,0.262640069,0.754390577,0.0290766695
0,0.291146212,0.093616281,0.0184091863
0,0.108084352,0.827505123,0.000897856727
0,0.237247662,0.12903957,0.19346093
1,0.44869145,0.876233285,0.418897519
1,0.815575631,0.946497985,0.982671179
1,0.763188455,0.936514381,0.998104573
1,0.0732535776,0.855236231,0.672143265
1,0.921261984,0.930939354,0.951116222
""",
"""Truth,Linear,Forest,Fusion
0,0.351962093,0.0790686603,0.0131425612
1,0.139509357,0.991919989,0.997859162
0,0.568234327,0.0311647704,0.00529327364
0,0.541945807,0.422317723,0.0239019965
0,0.0445100642,0.522568998,0.0328479772
1,0.0869934067,0.598834569,0.991517579
0,0.175798059,0.253905186,0.00483951843
0,0.0809869387,0.0382503599,0.00425904122
0,0.0360059123,0.0368151885,0.0207363819
0,0.733987588,0.0033231917,0.00479135859
0,0.14992171,0.0623229023,0.186367691
0,0.04389234,0.0571911525,0.00219693094
1,0.620445122,0.127926904,0.783555035
0,0.004734923,0.0182476775,0.000214028512
0,0.07951012,0.0675687695,0.0233347622
0,0.121985203,0.949461912,0.00338030852
0,0.0461672154,0.0289345568,0.16299021
1,0.585520077,0.971460296,0.800348408
0,0.253529587,0.314961679,0.0593648779
0,0.286443561,0.14412503,0.0125849135
0,0.16261934,0.241000673,0.184481314
1,0.622860884,0.74360793,0.883697266
0,0.144869145,0.0111715385,0.0237209232
0,0.0578139829,5.87316068e-05,0.772015953
1,0.754300281,0.764106589,0.992340809
0,0.176620369,0.0383313493,0.639442617
0,0.021683379,0.0792800821,0.00531213231
0,0.0650368688,0.00560940154,0.00123931415
1,0.288711452,0.811358937,0.924812321
0,0.302314076,0.0294310369,0.0407993102
0,0.533593545,0.150392578,0.20718572
0,0.0278932978,0.325346035,0.00714576288
0,0.168163417,0.0195240995,0.0124537925
0,0.392688144,0.0403393515,0.0774327726
0,0.0585121843,0.829926714,0.0177658685
0,0.475244792,0.0926786926,0.0053305166
1,0.447964521,0.823363265,0.0977058281
0,0.443424332,0.588757899,0.0461811026
0,0.34701679,0.0384630328,0.242611193
0,0.108989863,0.283597587,0.00559031304
0,0.329268438,0.0470469206,0.000365745682
0,0.693425181,0.319640981,0.0446942848
0,0.0347495005,0.00589471567,0.00112799695
0,0.596865956,0.0109065023,0.0161649931
0,0.274111024,0.250607751,0.0262636383
1,0.277255327,0.317778708,0.873156189
0,0.0369200078,0.332302716,0.00404649215
0,0.233494348,0.326943803,0.0685278666
0,0.882692644,0.363471181,0.224366819
0,0.62889515,0.808240729,0.000302803432
1,0.88472711,0.626996377,0.974253599
0,0.0227686679,0.0817005266,0.00303087637
0,0.103109364,0.00698184039,0.00578074107
0,0.477140123,0.00585310552,0.038135737
0,0.206057368,0.0255440819,0.0144406723
0,0.0366129695,0.162593552,0.00295376628
0,0.11668917,0.139679032,0.117087122
0,0.414270492,0.0253605768,0.0507820392
0,0.335840368,0.201641529,0.0506102354
0,0.212182412,0.599093973,0.364838059
0,0.157962819,0.0307955526,0.0442095558
0,0.0209061538,8.32969974e-05,0.00141677797
1,0.596684323,0.910723168,0.996241131
0,0.816856531,0.321125233,0.00492853546
1,0.513746097,0.722740635,0.307538776
1,0.775759639,0.0713195114,0.993016568
0,0.502623514,0.0230047516,0.0280304498
1,0.505790274,0.996798178,0.893222683
1,0.538930555,0.939240068,0.147974934
0,0.130980521,0.000171588492,0.0965016386
0,0.453878521,0.530366184,0.00132922256
0,0.331206324,0.00471393795,0.0437218972
0,0.0181333765,0.00105609484,0.0040051652
0,0.0536621754,0.334532413,0.00294489777
0,0.140465494,0.366002256,0.892783122
1,0.246702665,0.494643044,0.983132937
0,0.0485572185,0.519791844,0.198392924
1,0.389900245,0.160685469,0.952618318
0,0.201015997,0.0255132674,0.000297904922
0,0.116628495,0.0468112362,0.128275876
0,0.713919648,0.0370505913,0.0602414603
0,0.097778695,0.142854271,0.00132975913
0,0.038346888,0.0868846378,0.00445835239
0,0.0963455096,0.337666749,0.281831295
0,0.476359531,0.0209492559,0.0291141336
0,0.735884639,0.112730567,0.00423157183
0,0.021952752,0.0601435236,0.0349129071
0,0.177237528,0.00142397897,0.00305903284
0,0.133678425,0.141606119,0.137727927
0,0.8635174,0.00226185821,0.0627771023
0,0.0840268746,0.0267265689,0.0311871122
0,0.556328904,0.347630171,0.0804617984
0,0.470319695,0.658200311,0.204840293
0,0.269813349,0.0290869927,0.00513176772
1,0.863205915,0.432818935,0.589984445
0,0.352292089,0.00808609356,0.000280232944
0,0.477564287,0.090230158,0.00157834841
0,0.797929682,0.0316873112,0.163446289
1,0.864417403,0.995783372,0.98261066
0,0.22622156,0.415997309,0.139462705
1,0.874112004,0.970284105,0.906907238
0,0.0750243661,0.412013975,0.170410145
0,0.0394580878,0.023662546,0.0521990662
0,0.256667819,0.00741327998,0.205289392
0,0.0986927032,0.00607648652,0.00262491714
0,0.106858701,0.00173652592,0.525496072
0,0.356783598,0.0482282128,0.170718684
0,0.294935784,0.0103477452,0.00255200805
0,0.605735086,0.00571857377,0.0109099782
0,0.134980146,0.136806827,0.0790223444
0,0.0741878841,0.000545780182,0.00149185072
0,0.0318652337,0.119133407,0.00299769636
0,0.560196553,0.0154333238,0.0476327868
0,0.138703312,0.895579149,0.111210057
0,0.547365132,0.0511091007,0.241870841
0,0.133875368,0.170867878,0.00393952913
0,0.0479245338,0.0131815673,0.0245703678
0,0.28687355,0.441002405,0.0416278025
0,0.74548442,0.0707225893,0.0189766352
0,0.036471587,0.396548984,0.865365958
0,0.331078747,0.802846843,0.0208529366
0,0.190488838,0.00259333279,0.608811225
0,0.221581064,0.112144075,9.74279909e-05
0,0.0244380795,0.00616284714,0.0123738295
0,0.147165628,0.0664665639,0.494433176
0,0.686094342,0.0298800633,0.0182613233
1,0.385022514,0.942940284,0.993726414
0,0.039704537,0.0379521593,0.00580074008
0,0.24280806,0.0593389496,0.0576773198
0,0.350907005,0.0282888161,0.735756507
1,0.441412304,0.84679632,0.890306066
0,0.280166328,0.0119866839,0.00164005443
0,0.407247696,0.0178376369,0.00885155439
0,0.705543607,0.0984289213,0.000726564533
0,0.294044307,0.932645348,0.00460727922
0,0.241552518,0.0152340655,0.0021581741
0,0.157077144,0.240549932,0.509608396
0,0.103493711,0.00226820766,0.00148435093
1,0.412225381,0.660621315,0.83005019
0,0.910936982,0.00857640044,0.000892179912
0,0.135326811,0.0238557121,0.0134164056
0,0.431323818,0.628710408,0.0102283246
0,0.360736201,0.112053794,0.000421276645
0,0.126753073,0.0449587697,0.000505419477
0,0.527543624,0.0275324638,0.156675966
0,0.702240417,0.0305201841,0.0272999116
1,0.21115594,0.930730829,0.841598001
1,0.911822193,0.660281141,0.904686718
0,0.187635769,0.750102904,0.00175425502
1,0.166067104,0.262530713,0.540053174
0,0.0137650893,0.0380807787,0.0710019572
0,0.0696400746,0.178147306,0.221539544
0,0.0399228608,0.0570457224,0.122763232
0,0.368898832,0.374686981,9.21417597e-05
0,0.00855408672,0.00443574523,0.141191818
1,0.28532611,0.421080873,0.997162271
0,0.522354579,0.0980204233,0.0264179444
0,0.104102523,0.0153607893,0.0541453373
1,0.450179597,0.725494305,0.883913321
0,0.25458175,0.874751687,0.030428561
1,0.402580613,0.141899278,0.699661541
0,0.0877338575,0.192901947,0.0256745354
0,0.160958383,0.00160730288,0.076889812
0,0.247013508,0.0685827174,0.00933657807
0,0.152027162,0.0833062262,0.289414365
0,0.423108986,0.0233395701,0.439362994
0,0.0275454414,0.329700941,0.0567841681
1,0.327654421,0.443761916,0.958172444
1,0.28268783,0.890572496,0.948824704
0,0.24040661,0.126552165,0.204489641
0,0.275231062,0.0299592162,0.23664352
1,0.45013367,0.228396173,0.428042927
0,0.0145413556,0.0551088012,0.0125314247
0,0.253738669,0.00979412428,0.00825186789
0,0.772438559,0.130624098,0.00180048748
0,0.24166045,0.00368610878,0.00328647944
0,0.745721267,0.0891158317,0.224634607
0,0.0189565287,0.0208013407,0.155806658
1,0.728865929,0.988537645,0.214589372
0,0.0515224853,0.0137728907,0.0639441233
0,0.166159767,0.272961524,0.00687346462
0,0.0411328119,0.543453708,0.115904678
0,0.168173688,0.0678443279,0.0021031931
0,0.228306385,0.108826598,0.000935601371
0,0.133020117,0.224052096,0.684759893
0,0.0198626894,0.121461267,0.0603683568
0,0.0710744778,0.0691091516,0.00873677852
0,0.0256374765,0.0214033576,0.00214062629
0,0.903902958,0.246986691,0.000581861112
0,0.102577949,0.397241076,0.00218142324
1,0.290309814,0.961592038,0.984742915
0,0.433313193,0.0381598993,0.00268398355
1,0.231084969,0.184770714,0.984588226
0,0.074070558,0.04654856,0.00139714404
0,0.441720789,0.359575598,0.655033016
1,0.214063058,0.161683983,0.469788133
0,0.367726093,0.126341162,0.0161579733
0,0.0251950333,0.0785295712,0.54421956
1,0.648670071,0.131736524,0.998520464
0,0.192299032,0.0450436546,0.00421644385
0,0.243059254,0.0276482274,0.0258976071
1,0.878684678,0.19347882,0.942292076
0,0.396465879,0.472655755,0.0442683518
0,0.0525232239,0.0805655047,0.461872499
0,0.00562787063,0.088048361,0.0024561411
0,0.0277896655,0.019519886,0.0312909452
0,0.109482488,0.471516257,0.00316477121
0,0.193772541,0.157352421,0.0491564901
1,0.401022828,0.169942055,0.981462449
0,0.159753658,0.00336644277,0.0083596546
0,0.58814959,0.00289543848,0.0669029349
1,0.263813003,0.781767818,0.942572471
1,0.172251745,0.739254897,0.974070244
0,0.103312932,0.626013967,0.213320648
0,0.0233812859,0.0534738072,0.00205118299
0,0.121425089,0.157828707,0.0023296156
1,0.0988591099,0.565778036,0.75825829
0,0.196722192,0.164695945,0.0106652088
0,0.280792961,0.10076175,0.00837782096
0,0.678008207,0.00896001681,0.000604928078
0,0.785006938,0.0961914154,0.135566526
0,0.0286959829,0.46924668,0.474900834
0,0.196602683,0.0948470284,0.000443728539
0,0.0436428288,0.381817523,0.000297732223
0,0.204266401,0.879899284,0.112867153
0,0.469053596,0.00460094824,0.00108147089
0,0.832183364,0.0454553889,0.107552412
0,0.410325564,0.0039543266,0.000711433931
0,0.307969551,0.0115885465,0.030287955
1,0.422318106,0.341374734,0.982954323
0,0.0428476615,0.0252923763,9.83115065e-05
0,0.0273295976,0.115436196,0.0971060691
0,0.0954956041,0.105490453,0.335047449
1,0.459316718,0.868845452,0.789076711
0,0.0612589885,0.0100267039,0.000628995176
0,0.202551283,0.015978111,0.0180569952
1,0.59510609,0.701533534,0.836663492
0,0.21765124,0.050528826,0.00613000195
0,0.113521705,0.0147303809,0.00795043074
1,0.243951035,0.790000476,0.125078409
0,0.619593714,0.00822072935,0.0372125246
0,0.11394682,0.0857146347,0.00270858133
0,0.216402397,0.0153962976,0.200282311
1,0.0881862496,0.619342483,0.986791963
0,0.65926321,0.0636094767,0.318475883
0,0.819094336,0.00677656832,0.00887367495
0,0.39536302,0.0382071185,0.0714559744
0,0.224657183,0.211833401,0.000652837976
0,0.137302901,0.752702017,0.00710854655
0,0.0535965272,0.673699081,0.00450186925
0,0.659573171,0.266499737,0.122195928
0,0.447339949,0.22040224,0.110117204
0,0.183553155,0.853786697,0.0616371437
0,0.0252151863,0.108648229,0.381736261
0,0.363914503,0.0784300093,0.0016222593
1,0.0646091468,0.676437549,0.99384626
0,0.174548572,0.0127599974,0.0100254429
1,0.613174781,0.722400071,0.796967001
0,0.0436570014,0.0182769825,0.0622079947
0,0.107191681,0.181206748,0.170295206
0,0.130386369,0.195628031,0.599253761
1,0.207704356,0.090129316,0.981396245
0,0.802029568,0.00824903632,0.000736274888
0,0.046951129,0.104055631,0.419382395
0,0.137106381,0.0163129542,0.00072503717
0,0.110352626,0.0697553183,0.00891408868
0,0.0255414128,0.0111684907,0.000383402189
0,0.158222302,0.0120314266,0.0250550518
1,0.0935795937,0.543022339,0.919982964
0,0.583933663,0.0656258959,0.000165831851
0,0.805969787,0.763214264,0.261675871
0,0.494093095,0.321754281,5.21886932e-05
1,0.474151761,0.923686027,0.985232787
1,0.614264878,0.479117591,0.973618181
0,0.0166889216,0.178830829,0.000795183328
0,0.634779916,0.0697177206,0.0274821489
0,0.0807722832,0.000407017055,0.0288581633
0,0.80391286,0.225446262,0.0552874828
1,0.319789496,0.951704046,0.887427446
0,0.341050878,0.180191021,0.156700957
1,0.275953604,0.859739975,0.982056272
0,0.384111517,0.0597621134,0.00383107949
0,0.253651133,0.0144367745,0.00102087987
0,0.0839694833,0.298864764,0.0131368789
0,0.249187785,0.033777017,0.51496749
0,0.4158858,0.0789880312,0.534369806
0,0.0221525199,0.0253085259,0.00161804661
0,0.0259518589,0.0434672212,0.075181432
0,0.603726098,0.000942203259,0.375490447
0,0.241685321,0.0476792713,0.00830663553
0,0.493274812,0.00180646334,0.00171665156
0,0.396220323,0.488736059,0.851005233
0,0.30783516,0.0134912441,0.0642145475
0,0.356965457,0.251473689,0.00309088967
0,0.319313076,0.0479449756,0.0163849977
1,0.534133143,0.7706797,0.795930697
0,0.349135375,0.0823021253,0.00963222605
1,0.707085595,0.820564063,0.332090009
0,0.607391703,0.112614252,0.00304163637
0,0.0567041558,0.013254837,0.0351153181
0,0.243572523,0.020942479,0.0674358871
0,0.0504995579,0.0377405412,0.403142109
0,0.22287715,0.0139664485,0.334951962
0,0.334896972,0.0132436854,0.0486437807
1,0.824859354,0.149501975,0.443774145
0,0.11678928,0.173437496,0.000766855024
0,0.139794945,0.0177966794,0.272505133
0,0.139445228,0.00208633956,0.150845604
0,0.208357436,0.560650112,0.0234106339
1,0.184891365,0.199207453,0.991666313
0,0.0255400138,0.105873093,0.0043513861
0,0.0968129726,0.103974613,0.89580394
1,0.539448241,0.915834286,0.9868194
0,0.100277557,0.124311807,0.161806482
0,0.60696966,0.0191907026,0.0242477688
1,0.62407441,0.439470669,0.105578214
0,0.0754660658,0.320085255,7.38731011e-05
0,0.0836051334,0.448441461,0.179916797
0,0.255716965,0.280639942,0.0173747087
0,0.0346557125,0.254848082,0.101269977
1,0.493501668,0.880418322,0.692322924
0,0.273227679,0.0756392113,0.0504113041
0,0.119856525,0.40530258,0.00641329805
0,0.566306923,0.009767121,0.00450963617
0,0.0346029717,0.154024055,0.0267940842
0,0.569019756,0.0562662317,0.263219026
0,0.742926494,0.00195682799,0.583838209
0,0.561440707,0.0349616395,0.698681277
0,0.565393877,0.313261131,0.184043006
0,0.075512658,0.0761443546,0.581698043
0,0.304666396,0.0206573985,0.19729999
0,0.165066419,0.701612381,0.0170821207
0,0.112467648,0.0487613983,0.0130401052
0,0.138962416,0.00634072808,0.00501980447
0,0.259102717,0.0454546987,0.00197818799
0,0.564388109,0.0299315634,0.427125378
0,0.190007283,0.0978100693,0.850236942
1,0.519989731,0.933950181,0.510573102
1,0.12323315,0.591329582,0.883572559
0,0.548758922,0.166051158,8.98464795e-05
0,0.148244071,0.0161908025,0.821448648
0,0.0628716186,0.00596541936,0.00662963681
0,0.351516261,0.187251655,0.00682041852
0,0.169293657,0.118429703,0.00828350907
0,0.654439483,0.132509143,0.125742876
0,0.387987345,0.219516923,0.0047360267
0,0.175416234,0.170161258,0.00168138674
0,0.00985117078,0.00723853371,0.00274033098
0,0.362543208,0.48896661,0.0712151497
0,0.0357834072,0.0924006167,0.0152833844
0,0.2208843,0.921799517,0.00369887689
1,0.526133494,0.943194641,0.973424641
0,0.219157167,0.0131322999,0.000307579456
1,0.599584001,0.668980709,0.871762883
0,0.122777762,0.103011605,0.0462753969
0,0.178560536,0.0464897727,0.203659348
0,0.190263383,0.153883832,0.000239389127
0,0.347344439,0.0396467,0.00228821524
0,0.740693452,0.6252919,0.000133288903
0,0.192381824,0.0144999152,0.000266376504
0,0.0196983955,0.0331630771,0.251917793
0,0.121559666,0.00716131711,0.0601970115
0,0.0438493134,0.0700693242,0.0379783389
0,0.536345829,0.274651338,0.157809322
0,0.146983692,0.00606571078,0.00132542607
0,0.644779091,0.0249792147,0.162001893
0,0.261241924,0.0865138025,0.168745055
0,0.0562158632,0.0038793433,0.00515357112
0,0.106585403,0.0174226509,0.759957969
0,0.36655014,0.234416571,0.1182149
0,0.0203359271,0.238018821,0.0729769464
1,0.239789822,0.0488675186,0.993974571
1,0.88061177,0.449633346,0.900391647
0,0.023307978,0.857709139,0.000438676963
0,0.902853424,0.0358438867,0.0142359994
0,0.00572226033,0.00382158741,0.0183455406
0,0.0981949688,0.0402605587,0.0313719294
0,0.27296739,0.0227439101,0.0346312685
0,0.542321771,0.129258228,0.286788363
0,0.210227911,0.459046164,0.0221028895
0,0.460222343,0.0236078354,0.171831844
0,0.129848407,0.00595522229,0.510054548
0,0.0330404318,0.0243075943,0.00852864218
0,0.439426367,0.986982194,0.0455120232
0,0.180862256,0.110504553,6.38201104e-05
0,0.104672395,0.0588300856,0.0328683086
0,0.515531979,0.00345672418,0.00740451487
0,0.121400307,0.416818747,0.0569523926
1,0.738116251,0.150655302,0.987992935
0,0.283143005,0.40308297,0.00771303869
0,0.353869795,0.000797462558,9.87593227e-05
1,0.818580526,0.148410703,0.654609618
0,0.194927061,0.329972788,0.151038334
0,0.159616435,0.017182615,0.0204182475
1,0.336385446,0.518866262,0.907216766
0,0.0722179251,0.262643258,0.152174469
0,0.152498048,0.147054099,0.000466137884
0,0.25028917,0.0789791697,0.0987180386
1,0.479097163,0.584061465,0.839655305
0,0.515665419,0.81253894,0.0123887846
0,0.0687086631,0.0273620783,0.000352666874
0,0.228951236,0.255274294,0.0285034678
0,0.418040825,0.031669219,0.84710214
0,0.148589582,0.0120101582,0.00483443145
1,0.766701808,0.96185448,0.904083508
1,0.539977876,0.190350683,0.986442099
0,0.658081919,0.0177268534,0.380200501
1,0.64657586,0.66095664,0.791530239
0,0.0464846664,0.0199855233,0.00159077334
0,0.0241811126,0.0141402314,0.000396301461
0,0.173686965,0.0149869172,0.00925899741
1,0.541398611,0.766481837,0.962770961
0,0.351151868,0.859336776,0.0525534755
1,0.440245782,0.334718385,0.330289254
0,0.067283364,0.00422332972,0.179526223
0,0.41178877,0.263308389,0.826739275
0,0.618096748,0.0238129668,0.00228560265
1,0.433775614,0.342372446,0.995716023
0,0.448659316,0.346281529,0.218466053
0,0.333059387,0.084290779,0.00118780167
0,0.465924992,0.0084131914,0.00270814534
0,0.380522203,0.33373462,0.00282656439
0,0.032658293,0.0233928963,0.0529614986
0,0.180756815,0.0233819869,0.0143378475
0,0.0191835499,0.0239097615,0.0213402198
0,0.0518858498,0.0359470279,0.0820537248
0,0.31699329,0.00566213605,0.0194578461
0,0.055277255,0.22210115,0.0888261852
0,0.172674587,0.0181343359,0.0970609548
1,0.372415031,0.916070887,0.680644683
0,0.655784403,0.0250584593,0.022425151
0,0.269637532,0.00846736932,0.0684939971
0,0.0246800883,0.186681224,0.721046591
0,0.365988614,0.0102593399,0.0115463785
0,0.105580809,0.0340007147,0.0557739783
0,0.0788085497,0.0477719898,0.552189173
0,0.386088554,0.191912513,0.00110297216
0,0.321036001,0.0150812012,0.0192327797
0,0.710320528,0.0734738098,0.0151431446
1,0.42177989,0.300707373,0.630425116
0,0.558825386,0.0262111925,0.14749187
0,0.816960529,0.056974521,0.00355683993
0,0.331601471,0.444140884,0.01196899
0,0.138936822,0.000623456063,0.0529735587
0,0.370371542,0.360338189,0.00805538198
1,0.104515635,0.144341255,0.960230906
0,0.0167138173,0.00517157888,0.0780191223
0,0.0408421961,0.0255764693,0.0372362944
0,0.139802061,0.0257279224,0.182383711
0,0.0925244162,0.0569197373,0.0164768288
0,0.0725086352,0.389909606,0.0411753427
0,0.111134006,0.131505498,0.0519827063
0,0.0529309732,0.00647512905,0.0646181775
1,0.540790146,0.743119798,0.996792405
1,0.253173759,0.814979612,0.999394083
0,0.25234801,0.625061422,0.0132149591
0,0.0164794763,0.00276038111,0.0128319456
0,0.24881828,0.260649558,0.0144904829
0,0.263431526,0.288566312,0.0105225106
0,0.522541246,0.087217798,0.000231606084
1,0.669088945,0.196994706,0.997756424
1,0.704663539,0.808590836,0.161791213
0,0.140017904,0.0211693383,0.300840396
0,0.187767029,0.0987363807,0.0704093821
0,0.456489813,0.123759874,0.0200255215
1,0.612366787,0.541869804,0.996674054
0,0.0273362914,0.0159138759,0.00416534056
1,0.891290235,0.576420197,0.88497746
0,0.0656854653,0.341900795,0.0535993285
0,0.393645629,0.249940998,0.00184006014
0,0.299664594,0.662085811,0.0883474851
0,0.0181109925,0.0198477547,0.0111315003
0,0.213049877,0.053016855,0.00176557739
0,0.539612972,0.0136248205,0.414325309
1,0.317794455,0.756705915,0.999580016
0,0.165484648,0.925453702,0.00643784388
0,0.0518577701,0.619201968,0.00433548939
0,0.756670918,0.0809994286,0.0113414632
0,0.29366602,0.0223963818,0.00143111886
0,0.652050536,0.113752296,0.122212647
1,0.353663291,0.958547438,0.961263834
0,0.0332711278,0.615810999,0.672565075
1,0.443945017,0.424955899,0.904728407
1,0.311479092,0.12521947,0.453594688
1,0.714561339,0.631022664,0.994281263
0,0.19329259,0.0114582471,0.00338247652
0,0.48959355,0.0476586156,0.271272134
1,0.673414545,0.664724424,0.00374943947
0,0.0597942929,0.0157481956,0.0453251992
0,0.0609100708,0.0282227967,0.0389687841
0,0.31384364,0.0116580747,0.0725774219
0,0.179476312,0.0483840327,0.0218979602
0,0.497243896,0.0941067912,0.00154634607
0,0.166156879,0.0294981439,7.58091184e-05
0,0.291698569,0.104258024,0.0814985914
0,0.106657418,0.0029168228,0.0216673227
0,0.122261663,0.0102112547,0.203275479
0,0.0316557769,0.0112371971,0.0579311208
0,0.642832822,0.00332880348,0.0859668988
0,0.168355265,0.028436458,0.085361958
0,0.519427157,0.159649379,0.00442658566
0,0.0115863695,0.215385975,0.107518125
0,0.263032971,0.0918970306,0.0337688586
0,0.0312854145,0.0047801283,0.287056245
0,0.554215562,0.338895508,0.0150869683
0,0.28054227,0.0441390973,0.000555466542
0,0.0442039421,0.061031434,0.000681883034
0,0.543220153,0.00861942537,0.300903373
0,0.462596641,0.137505692,0.0062778848
0,0.10547746,0.541934319,0.03598142
0,0.0554488729,0.0042847121,0.0120852593
0,0.0421304171,0.0171824863,0.209709024
0,0.771760869,0.671000127,0.000727252815
0,0.392532418,0.0753652657,0.00658504815
0,0.13923918,0.04729534,0.889043805
0,0.572587026,0.00621225431,0.013705018
0,0.22615112,0.192822863,0.00047333584
1,0.384228051,0.597581408,0.677571813
0,0.0521604233,0.0297506792,0.0734606261
0,0.0543439781,0.0692458594,0.787007406
0,0.0255157059,0.137268133,0.00579730459
0,0.0886971374,0.226926405,0.0444417716
1,0.109423314,0.192173772,0.981002893
0,0.395032799,0.0102430225,0.0435525856
0,0.0668133485,0.0207991727,0.000962308651
0,0.114778334,0.140038998,0.0135328779
0,0.105264191,0.0987130426,0.0652496215
0,0.224866238,0.355616057,0.0994766555
0,0.196679007,0.154940173,0.00252077246
0,0.303272429,0.110458739,0.0594059592
0,0.360864085,0.0688491597,0.0294166546
0,0.586510087,0.0104742156,0.0139942207
0,0.161633879,0.245267523,0.000421871316
0,0.248175984,0.050949252,0.00356589765
0,0.699325574,0.128508848,0.0377664678
0,0.0989158796,0.00373842373,0.310219568
0,0.158239332,0.504618835,0.0807645197
0,0.181392063,0.0252749818,0.75804094
0,0.327743127,0.380092544,0.789409047
0,0.418629339,0.226717755,0.0056543565
0,0.477189233,0.712285996,0.0367919359
0,0.0682663553,0.012908208,0.0067996725
1,0.644047386,0.959459355,0.936769588
0,0.319764261,0.498408937,0.0408608053
0,0.92475488,0.0234034911,0.214934249
1,0.0749251431,0.412087162,0.0385527723
1,0.131691161,0.66691452,0.99033812
0,0.231475334,0.0499397788,0.000778009594
0,0.0539796107,0.236944344,0.000661698858
0,0.465594158,0.240747882,0.0043790415
0,0.861028458,0.0520145744,0.0315385359
0,0.28917537,0.145192022,0.00113839444
1,0.258438848,0.0449086201,0.799411287
0,0.070545612,0.0384519225,0.00881661307
0,0.138856757,0.446966316,0.00242063344
0,0.0207982183,0.459385298,0.0154797113
0,0.141044256,0.558595526,0.0228451553
0,0.863337185,0.537561011,0.0441205993
0,0.0238243716,0.409143737,0.702119099
1,0.791058154,0.738384935,0.904240234
1,0.0676151817,0.0512236622,0.997717862
0,0.172870757,0.0245465595,0.790968328
1,0.594076708,0.994051179,0.888060641
0,0.176087686,0.00852424881,0.278730379
0,0.0508025821,0.595798377,0.301504388
0,0.310769381,0.224810802,0.0263802457
0,0.32742357,0.751888299,0.343551364
0,0.607458505,0.393830852,0.320065254
0,0.123330485,0.0460231402,0.00283502102
1,0.170895497,0.0739636622,0.995034048
0,0.0939292617,0.889901457,0.144112992
0,0.289893054,0.0154050104,8.02112324e-05
0,0.390851367,0.42424637,0.0782679531
0,0.570308234,0.00267902993,0.0460214071
0,0.358812123,0.622699301,0.0119035487
1,0.131735022,0.42999306,0.652882151
0,0.332105149,0.0637042884,0.0749390453
0,0.0436398275,0.00177179644,0.000350467934
1,0.930724552,0.36244022,0.175002315
1,0.62492439,0.55763595,0.687367531
0,0.606585895,0.0999514125,0.0106095675
0,0.162852901,0.049189491,0.219675641
0,0.110439536,0.00337045841,0.0378471256
1,0.370399292,0.210063295,0.194259137
0,0.840144157,0.0562208791,0.00906325168
0,0.272194208,0.0422785961,0.00506430727
0,0.203246142,0.118154357,0.0114011051
0,0.126080203,0.291143278,0.00266263396
0,0.458586762,0.0731333061,0.00022221712
1,0.0651738465,0.80524106,0.925607977
0,0.438185505,0.166366103,0.000302851786
0,0.36322207,0.0864084237,0.0112838253
0,0.0607486922,0.120262304,0.000879883281
0,0.56449896,0.0406693984,0.190706518
0,0.188873176,0.00507737359,0.00241602546
1,0.788866482,0.446344139,0.467847506
0,0.532491546,0.028646301,0.286137954
0,0.0809245213,0.17875694,0.208620234
0,0.286545702,0.0446332358,0.00953349881
0,0.528302111,0.0935889842,0.0449617337
0,0.177911329,0.0186117839,0.00957538528
0,0.0292989439,0.0652810547,0.29267625
1,0.784090055,0.746734117,0.780120704
0,0.1545483,0.0128869884,0.00246312904
0,0.031044945,0.173771694,0.119039397
1,0.224477119,0.782110953,0.967660338
0,0.121551137,0.442593779,0.00590431516
1,0.208056282,0.814337897,0.996465838
0,0.0877248948,0.72744279,0.028843299
0,0.216452044,0.232831956,0.0110678375
0,0.194384862,0.235008093,0.0657189906
0,0.49118032,0.0579628535,0.000567122328
0,0.317671642,0.396171592,0.313952104
0,0.510857221,0.0167566393,0.00287993838
0,0.0970286473,0.000578645056,0.293581809
0,0.16369985,0.264112868,0.00630946336
0,0.170679251,0.41414435,0.000239778569
0,0.313275751,0.0085558377,0.101389747
0,0.34137912,0.0281043733,0.0837015796
0,0.156973885,0.394706042,0.0299823784
0,0.0378631995,0.00520143436,0.000166359713
0,0.205067357,0.0295731071,0.00564871843
0,0.0787412265,0.0544143839,0.0143688695
0,0.543422303,0.529622155,0.649838083
0,0.0824894366,0.196744365,0.0437781524
0,0.400363756,0.00172926358,0.132834032
1,0.807533248,0.885635211,0.87268505
0,0.0297272111,0.0951932986,0.00083005906
0,0.0313933401,0.0283130938,0.000492784664
0,0.380373627,0.475939672,0.0155591851
0,0.192453936,0.0723950058,0.448648342
0,0.621748571,0.0472086702,0.0803153514
0,0.261993412,0.133963733,0.177564735
0,0.437982866,0.270014973,0.0276122871
0,0.707692432,0.0655181697,0.0156443735
0,0.139182396,0.747545541,0.0106534717
0,0.692575119,0.0276996108,0.00723201347
0,0.0508451175,0.0221319831,0.0160212691
0,0.202621688,0.182322593,0.00209193269
0,0.0528438896,0.19644977,9.27443995e-05
0,0.0542664307,0.0579444332,0.000675591516
0,0.0220016739,0.0333120952,0.0790126066
0,0.455442348,0.100377179,0.105196102
0,0.0651756176,0.127784505,0.000624369626
0,0.0777946587,0.143525924,0.0302739601
0,0.0224432363,0.000954675748,0.00365070065
1,0.619326694,0.62795441,0.99881728
1,0.606155499,0.959043661,0.0293591374
0,0.102727959,0.213602862,0.00450067164
0,0.072071148,0.034907394,0.0287424826
0,0.0858139659,0.263109075,0.00463809741
0,0.137853612,0.127198305,0.0581237641
0,0.0591215646,0.263952129,0.201223245
0,0.542007445,0.00743059621,0.00360374337
0,0.116279353,0.00652570606,0.0195236333
0,0.0575283563,0.165571488,0.0134341254
0,0.326027329,0.222014308,0.0225335201
0,0.0797135633,0.147080405,0.00120151405
0,0.0246995834,0.24292512,0.00176751682
0,0.232448969,0.00529000323,0.00730891863
1,0.574906279,0.347532199,0.985095632
0,0.23571952,0.0084161514,0.00278658158
0,0.0565753924,0.271191855,0.00114165082
1,0.403977333,0.817616484,0.981980493
0,0.212502283,0.0307325436,0.00305228773
0,0.211956621,0.217344727,0.182177484
0,0.0630525409,0.0524682921,0.652517697
0,0.706035793,0.871899141,0.0101143188
0,0.0167822658,0.106964192,0.0062184977
0,0.0255260822,0.032396373,0.0168823465
0,0.090226337,0.180182063,0.00196550177
0,0.297306043,0.0148430084,0.0112661675
0,0.0913564214,0.00520135205,0.0483894351
0,0.104939944,0.0251580972,0.132641133
0,0.444257299,0.102596797,0.00303352931
1,0.632185098,0.908521461,0.812304085
0,0.0394489288,0.299022012,0.16027048
0,0.219225376,0.733744661,0.537283119
0,0.449083063,0.0380533914,0.00562099705
0,0.194915615,0.86679038,0.0436040352
1,0.915359478,0.958954071,0.989824626
0,0.0775501807,0.135698395,0.000115351581
1,0.39514189,0.215004457,0.57999981
0,0.107248327,0.371549322,0.0596555465
0,0.276573584,0.13710359,0.417854747
0,0.108020999,0.141084062,0.176986521
0,0.102079801,0.318016041,0.0254204971
0,0.0439000562,0.802219204,0.000286782456
0,0.0537335523,0.194938111,0.00905934833
0,0.0283329947,0.223943259,0.00132571312
0,0.435235751,0.0314267853,0.00196760877
0,0.501682643,0.14593194,0.116795902
0,0.0584437991,0.255315443,0.0116753434
1,0.206566719,0.836375362,0.933064733
0,0.19338924,0.068838069,0.0179011106
0,0.0497725873,0.509969782,0.0245489527
0,0.401938925,0.0146462074,0.135905222
0,0.0360584777,0.28437503,0.00371755239
0,0.0779449169,0.0495789934,0.00480989157
0,0.180573642,0.0318890613,0.118643528
0,0.108979376,0.0731506866,0.00776012723
0,0.223879765,0.00879785975,0.729530385
0,0.402051426,0.0347953983,0.00334426628
0,0.557952633,0.450218963,0.00579147161
0,0.215187265,0.0222221456,0.00567820174
0,0.0712933512,0.252757876,0.0256302374
0,0.109203037,0.0581645921,0.00429864136
1,0.53237761,0.88446314,0.793223842
0,0.0879587489,0.0872662857,0.0437924185
0,0.394423379,0.0239217326,0.0269627979
1,0.396240574,0.739869257,0.842194791
0,0.103855874,0.0954070289,0.00284753849
0,0.227767804,0.150436427,0.179965855
0,0.4072527,0.640585065,0.0167128217
0,0.394612988,0.0182992693,0.051647742
1,0.177782238,0.951578938,0.919106025
1,0.615438783,0.728600373,0.47870604
1,0.201745974,0.867818841,0.689109373
0,0.183102472,0.102929156,0.0798457836
0,0.0185507664,0.281412783,0.020276645
0,0.0385924252,0.0236048825,0.0180538122
0,0.402950342,0.126862625,0.0093814256
1,0.430721419,0.406757082,0.694122733
1,0.709130004,0.213186958,0.925897719
0,0.108302972,0.0085394085,0.00399454811
0,0.0531105784,0.0712063577,0.0225659984
0,0.313734952,0.078202556,0.000203023573
0,0.472284424,0.0447462415,0.12050225
1,0.279449377,0.463379912,0.143471568
0,0.0417368087,0.0300114179,0.00175232253
0,0.227085476,0.21200908,0.00261794247
0,0.497525424,0.0092971138,0.0877118653
0,0.69409975,0.00748546721,0.519681654
1,0.563543157,0.987717466,0.791913671
0,0.0256918428,0.0172123907,0.0140732219
1,0.12672977,0.910558199,0.947165743
1,0.76636932,0.953046372,0.997106206
0,0.0302666141,0.0452252494,0.00940930058
0,0.227074992,0.011608665,0.00112181344
0,0.201908599,0.699300499,0.0110803591
1,0.694576525,0.18541047,0.996969624
1,0.833537084,0.836324867,0.912770536
0,0.313574598,0.0501572489,0.00427855634
0,0.936333654,0.0083281443,0.01648182
0,0.0915983528,0.224605074,0.00651115928
1,0.167024467,0.765338236,0.890296859
1,0.558737338,0.304749757,0.997523665
0,0.0414423182,0.604290922,0.158821941
0,0.182419971,0.412569578,0.00365866168
0,0.0234579121,0.0303491028,0.00154294514
0,0.348019466,0.0621339282,0.190663726
0,0.2648917,0.0356255235,0.0344073932
0,0.155325777,0.460378298,0.00383282074
0,0.349225956,0.00121316729,0.132495749
0,0.197432292,0.0814577825,0.017299445
1,0.371915658,0.964986658,0.999851408
0,0.130094676,0.142995497,0.0018643476
0,0.0369094782,0.25735587,0.100877303
0,0.0466724994,0.543298655,0.73199841
0,0.275211662,0.336311562,0.0955782825
0,0.799540251,0.262162337,0.116537005
1,0.352344659,0.785141487,0.922773493
0,0.0819206982,0.0209390776,0.435901596
0,0.245384409,0.520918563,0.059037649
1,0.0430176837,0.269822917,0.905933619
0,0.405513595,0.00480655666,0.314905988
0,0.669041641,0.20156388,0.781963977
1,0.613748563,0.784149162,0.979712966
0,0.191827631,0.382685428,0.0108572853
0,0.140013335,0.0612646997,0.00523586169
0,0.119405767,0.0873751663,0.202340107
0,0.0789990287,0.0369394768,0.0227488145
0,0.418317131,0.0125219433,0.166790364
0,0.0943213551,0.155028967,0.00358843079
1,0.0209082973,0.676743343,0.991325208
0,0.549576711,0.0404101112,0.338574474
0,0.637465315,0.0161253929,0.0596189271
0,0.0851417233,0.317037044,0.340079362
0,0.447849863,0.044574126,0.00108399458
1,0.587121213,0.349879414,0.998208224
0,0.164934587,0.500665217,0.0027483065
1,0.595142155,0.205100204,0.981025508
0,0.406758112,0.51731193,0.101377785
0,0.276568172,0.0504614591,0.0114664668
0,0.457124762,0.0338138099,0.273829029
0,0.1743422,0.550300559,0.00257508814
0,0.452205522,0.0476175749,0.0962077283
0,0.0418864587,0.686491934,0.00455489631
0,0.691548482,0.0246402108,0.828938269
0,0.128428345,0.0784418776,0.00809443298
0,0.347490404,0.620821514,0.0206722308
0,0.216176679,0.102100112,0.0147753183
1,0.176288635,0.303953052,0.981151331
0,0.0994620154,0.0308280508,0.663025229
0,0.246152392,0.229208336,0.0129667026
0,0.111183212,0.0197820081,0.000273023817
0,0.647146209,0.000163806397,0.108572422
0,0.0653459745,0.408598118,0.727218351
0,0.14288542,0.208081986,0.121487373
0,0.10909103,0.0489276741,0.012613781
0,0.0357247361,0.00761613495,0.00761574013
0,0.0132569467,0.0195889961,0.00147299784
0,0.112398967,0.37485164,0.0137211896
1,0.769630731,0.328304038,0.578435575
1,0.69219938,0.905486806,0.991848003
0,0.250301825,0.0860859716,0.000566258798
0,0.300912598,0.10856656,0.00105884562
0,0.0562896585,0.0482377041,0.0239809413
0,0.057857526,0.0003253815,0.00112986799
0,0.188744911,0.411191745,0.00055103712
1,0.0237074896,0.478199841,0.86933873
0,0.0750226144,0.260332203,0.0236446858
1,0.307387675,0.209576583,0.981094086
1,0.435876932,0.435831085,0.845923568
0,0.440777277,0.218480388,0.000178311164
0,0.152214815,0.207975182,0.00045498619
0,0.112999428,0.0687517356,0.000958490059
0,0.381313731,0.0741063607,0.0398352131
1,0.180888307,0.592849533,0.973534819
0,0.371544152,0.315855818,0.112790727
0,0.515039562,0.0322672967,0.573687536
0,0.156517238,0.456574827,0.0570668624
1,0.769440482,0.883725455,0.986195252
0,0.497836204,0.130019485,0.0298743575
0,0.102079045,0.00685415791,0.642979579
0,0.248501931,0.0177116305,0.0115205005
1,0.990015038,0.857543187,0.911998484
0,0.0753496004,0.00929011503,0.004496223
0,0.23879826,0.00586977379,0.541739844
1,0.857670765,0.898385608,0.040049744
0,0.018631089,0.105576842,0.798209668
0,0.0861779601,0.195630598,0.011983509
0,0.484105657,0.174155799,0.0463458945
0,0.0174501054,0.113429802,0.00625199061
0,0.253824053,0.136528458,0.0164509225
0,0.0218681857,0.19586663,0.0177049111
0,0.360996725,0.0334640739,0.000274344484
0,0.0890631062,0.00692926582,0.00616803137
0,0.404684299,0.248143244,0.000313246489
0,0.201174496,0.0248186402,0.0812842578
0,0.122089508,0.00886513047,0.0206905822
0,0.200055616,0.497648721,0.0029855762
0,0.39594736,0.406307674,0.00257520048
1,0.660318739,0.456179471,0.960594423
0,0.043258056,0.119024766,0.0167610769
0,0.626897953,0.237046693,0.0237033425
0,0.136191567,0.0844597073,0.0322322541
0,0.0848754881,0.032895477,0.0532117051
0,0.150154473,0.0258848305,0.00235503269
0,0.210714143,0.160096658,0.000327954067
0,0.306358271,0.0543429981,0.0113944564
0,0.263016864,0.0191325429,0.0204229934
0,0.304948288,0.00867687343,0.0214482029
0,0.294201521,0.0822206781,0.00807796441
1,0.393364716,0.932012828,0.29426193
1,0.363324083,0.86341499,0.999214477
0,0.144912686,0.0496181418,0.0815352217
0,0.235240823,0.333393788,0.881294509
0,0.191172915,0.317405229,0.0797745884
0,0.165572549,0.181676105,0.114167444
1,0.621744847,0.986403745,0.991810682
0,0.620043637,0.0129666278,0.204411373
0,0.327208727,0.028556237,0.0303283356
0,0.414410261,0.005223236,0.00144269915
0,0.117120727,0.21343339,0.00115704152
1,0.0121853756,0.756484682,0.335187395
0,0.0793983399,0.0360772433,0.0457007891
0,0.1559175,0.00462637185,0.137826006
0,0.0350311487,0.0143862271,0.15197433
1,0.503395772,0.969040917,0.942266356
1,0.722670219,0.689550244,0.664433558
0,0.0672159998,0.466276223,0.00403824022
0,0.260500123,0.00123719415,0.0087886963
0,0.162649754,0.0969946375,0.0901380681
0,0.721993001,0.0431248568,0.0278235489
0,0.358962218,0.681628833,0.000115182132
0,0.498572358,0.111038976,0.324169087
0,0.153569795,0.00934216048,0.0216571946
0,0.0575550419,0.0693601798,0.033918119
0,0.0786136549,0.0486609167,0.000727586417
0,0.186846395,0.00968818787,0.048804085
0,0.308735912,0.0419554586,0.0188337361
0,0.185652645,0.101528386,0.0656560894
0,0.313772985,0.224241513,0.00313327851
0,0.0367500185,0.00272445902,0.00369602796
0,0.593930499,0.364635678,0.000556907211
0,0.231879201,0.478250025,0.0456218711
0,0.0914826051,0.0722028079,0.232228869
0,0.49339009,0.0914870067,0.0234616034
1,0.873351459,0.755183794,0.861589394
0,0.155023061,0.000932595203,0.155237147
0,0.0835551876,0.00477455486,0.0966674718
1,0.207303538,0.858175949,0.800282761
0,0.0396456215,0.405371465,0.0010661835
0,0.368345297,0.00781463211,0.0949850524
0,0.31069016,0.687667962,0.939961298
0,0.0919774035,0.0822819792,0.0240140167
0,0.167513657,0.0721688951,0.00158915203
1,0.971489103,0.728747874,0.9740737
1,0.319548648,0.0789188477,0.131016052
""",
"""Truth,Linear,Forest,Fusion
0,0.0293542602,0.00739580649,0.00736501781
0,0.436663807,0.08175341,0.00170343115
0,0.0193245433,0.0288734856,0.000446708408
0,0.0907445453,0.026455126,0.00865894913
0,0.00446655024,0.0488463418,0.67090604
0,0.0243898321,0.0192459102,0.051536383
0,0.0556238339,0.0409442787,0.00377524496
1,0.408849892,0.676548284,0.922183486
0,0.504194146,0.351478992,0.000489261495
0,0.0344497782,0.00608727859,0.0637855901
0,0.0609774087,0.0474782715,0.0383794791
0,0.268012759,0.00971841684,0.000687866595
0,0.0249838838,0.120412504,0.0340838314
0,0.00851461343,0.00599218878,0.021319835
0,0.130027641,0.0671281351,0.029596161
1,0.233030041,0.713492048,0.931488046
0,0.70994181,0.0172301669,0.0113102357
0,0.248966444,0.148473056,0.055811101
0,0.0678593059,0.0642504818,5.49169208e-05
1,0.334144892,0.261279294,0.85323659
0,0.0511068791,0.00117639522,0.000433513906
0,0.00124078551,0.350002589,0.132329011
0,0.126451349,0.0282001245,0.00165718372
0,0.61651272,0.412983497,0.657679644
0,0.400213928,0.00859527336,0.0226306475
0,0.000949015009,0.00979371079,3.29521918e-05
0,0.475626202,0.000845227878,0.0370657512
0,0.193174069,0.0158217649,0.00136727365
0,0.0350384802,0.0218419066,0.00136914445
0,0.00839315359,0.229152558,0.00057677922
0,0.303522863,0.0088358057,0.016252693
0,0.0549578931,0.00241742782,0.0389864421
0,0.0382641854,0.0748516788,0.00609977838
0,0.209062272,0.227603061,0.167232085
1,0.446719417,0.921630963,0.509607577
0,0.0678048233,0.0222650419,0.449701952
0,0.0720271147,0.0312309944,0.00256787891
0,0.120065782,0.462084518,0.0103211363
0,0.077119405,0.000625188749,0.00240372848
0,0.024824843,0.221110381,0.0560012271
0,0.131368556,0.119247315,0.0132944987
0,0.0633677104,0.264780307,0.00767937053
0,0.0255031975,0.58080013,0.779906783
0,0.00733084517,0.0787092203,0.0742098877
0,0.0682320806,0.0038072664,0.0239542469
0,0.0965529716,0.0442474436,0.0573932475
1,0.0518845396,0.430519519,0.999876224
0,0.00970630328,0.361047158,0.00170234746
0,0.0021081157,0.00342694305,0.00854922908
0,0.105813823,0.00997201232,0.00113752325
0,0.152424104,0.0715717269,0.111861882
0,0.152159115,0.000529852214,0.000906559311
0,0.538866606,0.00668479846,0.000692477763
0,0.252981129,0.00656761151,0.0129672015
0,0.265298738,0.0739982317,0.191961642
1,0.0123339391,0.460562475,0.791128131
1,0.549436184,0.40613763,0.445760796
0,0.018601096,0.00784397012,9.60409316e-05
0,0.053020946,0.163335304,0.13590795
0,0.108764005,0.0547016335,0.150477847
0,0.195326363,0.255711364,0.0269403734
0,0.573431773,0.00250368372,0.68297825
0,0.00770345709,0.410782454,0.013581011
0,0.0467126636,0.0149033206,0.00179494036
0,0.257605492,0.414232824,8.79312769e-05
0,0.111609108,0.375221512,0.00334169368
0,0.0139227476,0.0357865246,0.181168316
0,0.513459256,0.0334013732,0.00069101098
0,0.051477591,0.00892514553,0.32966892
0,0.280143261,0.0680049524,0.163266628
1,0.781719795,0.688871742,0.0159602202
0,0.0315381046,0.0830974281,0.0624359735
1,0.0323180011,0.0915680887,0.728906516
0,0.069826084,0.168316785,0.000601173337
0,0.0491320792,0.0464649185,0.139922735
0,0.024761791,0.0116081698,0.000162071063
1,0.33425756,0.760382675,0.86599609
0,0.0723457256,0.182871227,0.0031479704
0,0.0145152158,0.0408837882,0.0135851753
0,0.118279666,0.0528873704,0.0115741734
0,0.06034494,0.0232854047,0.00198189202
0,0.0238766058,0.245103501,0.0476014979
0,0.10719394,0.0861641877,0.161595851
0,0.426712268,0.133311689,0.0188905662
0,0.401899008,0.153673978,0.00128056839
0,0.333094626,0.000131404724,0.127106816
0,0.0140696779,0.0405866526,0.0138870633
0,0.0196131828,0.00234728331,0.00017696675
0,0.0967869131,0.0190169326,0.000767613426
0,0.193766692,0.346017014,0.540527576
0,0.0597045802,0.0192543062,0.000144019874
0,0.366490761,0.0241872236,0.00576619243
0,0.00598275786,0.278178644,0.000422457442
0,0.0231541444,0.536810504,0.0303835828
0,0.052100904,0.000668873503,0.45142885
0,0.398921573,0.00172077564,0.0119560712
0,0.291958886,0.394848566,0.00550958842
0,0.226530571,0.025543867,0.00161717896
0,0.109076465,0.0181814571,0.0557254762
0,0.0819802296,0.00743926873,0.0573165214
0,0.0739283736,0.0271895426,0.00441024788
0,0.00543422898,0.00659823589,0.075638841
0,0.160043554,0.0250700366,0.0395131668
0,0.0429943524,0.00284068167,0.0240390354
0,0.0213505598,0.00780149711,6.74247642e-06
0,0.0384482965,0.00769805989,1.6415422e-05
0,0.0619259352,0.0239052027,0.000261369521
0,0.110732947,0.00224635374,0.00136093788
0,0.0682208372,0.0658930494,0.00636230161
0,0.0140201241,0.391513906,0.117862879
0,0.000687021468,0.0192818486,0.0389442607
0,0.0437226457,0.214458159,0.00381017718
0,0.0383902867,0.0442993589,0.000115728199
0,0.065111224,0.0251485584,0.00536112721
0,0.0319712809,0.0689612495,0.00120161739
0,0.255725957,0.00797948252,0.0589449344
1,0.144205431,0.478717956,0.927621315
0,0.160072289,0.3383515,0.129914109
0,0.150412473,0.0067964573,0.0856654941
0,0.0508353548,0.0296574839,3.33932698e-05
0,0.089905033,0.0366715508,0.0376740717
0,0.250107215,0.0140591283,0.00331019354
0,0.0682603048,0.112106942,0.388857423
0,0.0111500781,0.00163091292,0.125334438
0,0.02766764,0.0283140011,0.000802672088
1,0.335060471,0.0223886837,0.996257485
0,0.315621754,0.0017574763,0.00331346785
1,0.136644025,0.986837155,0.0849654799
0,0.79099733,0.0181029992,0.0173604624
0,0.0580976119,0.0636282217,0.78181518
0,0.0145136887,0.00201745599,0.0185343621
0,0.681890829,0.0207634043,0.0116716764
0,0.144094108,0.00354702514,0.0498852383
0,0.0760589638,0.000419708637,1.51953769e-05
0,0.0209766418,0.222729198,0.433192916
0,0.111941854,0.0430949946,0.00506771712
0,0.0664518456,0.17832649,0.00100600534
0,0.203138961,0.0175948003,0.0488858038
0,0.0944053527,0.0485941469,0.0614126407
0,0.56704096,0.0563536478,0.343849494
0,0.783959436,0.00406430754,0.00139635067
0,0.216137334,0.00581501673,0.0169472589
0,0.166570792,0.0338457485,0.000524414163
1,0.135354818,0.10303675,0.837074041
0,0.0466817948,0.0206699107,0.00561496774
0,0.113394226,0.0485114694,0.0116392909
0,0.402568838,0.191445743,0.00419183447
0,0.13895327,0.108428488,0.000760474948
0,0.330929527,0.0137685245,6.73225762e-05
0,0.515743901,0.0471027233,0.00556180934
0,0.00488752505,0.0089428425,2.77068913e-05
0,0.0061413133,0.806256452,0.000917750545
0,0.231655523,0.0578047099,0.0572515318
0,0.147357076,0.00466228181,0.00148363274
0,0.00562700521,0.0444369969,0.00521160108
0,0.0645980976,0.363543016,0.00290283638
0,0.0678095629,0.0694107684,0.234596858
0,0.30471982,0.0509219115,0.000120092878
0,0.163153642,0.000453912863,0.0224595766
0,0.0672914177,0.0177655461,0.000426786333
0,0.0163313202,0.0464664168,0.572447529
0,0.18003013,0.00426431118,0.040764769
0,0.379730461,0.00224400957,0.0888678505
0,0.0288753544,0.0136959309,0.000459315959
0,0.0358761407,0.00644179582,0.333181811
0,0.0126474958,0.0228817939,0.000133044334
0,0.0285999632,0.0221402784,0.165447581
0,0.0150969515,0.610894311,0.014999161
0,0.0383253533,0.0423759371,0.0171771228
0,0.0431253606,0.030200353,0.00138542357
0,0.113019894,0.0139902341,0.905720652
0,0.0802014909,0.0668318824,0.0262616992
0,0.0284908995,0.0050502119,0.0170234529
0,0.0655685863,0.00405841596,0.000523897319
0,0.108616831,0.0171115676,0.647073898
0,0.0235806699,0.0310064915,0.00420000001
0,0.0576990507,0.0559127669,0.455003827
0,0.144298194,0.0128080324,0.00610225274
0,0.0214806456,0.22088818,0.000138187322
0,0.759941133,0.0794210874,0.000382412355
0,0.0360983491,0.00411999556,0.00252641392
0,0.287979439,0.00329201432,0.00443726014
0,0.248823269,0.134831783,0.00690238553
0,0.0574217695,0.0102563155,0.000247280429
0,0.225602263,0.0559109506,0.0301138287
0,0.0925197143,0.00277045978,0.0125657644
0,0.0473793285,0.0137693115,0.0652588427
1,0.0647688866,0.0669740956,0.99960726
0,0.188910346,0.00231588791,0.00619802982
0,0.077511068,0.00293582182,0.00339084406
0,0.371731865,0.0854000149,0.522372403
0,0.415179336,0.0158609524,0.00349009329
0,0.0564720553,0.064470533,0.351126675
0,0.0934931632,0.220393693,0.0974447932
0,0.0501853539,0.00580082283,0.214024477
0,0.0317661035,0.200851741,0.000318647896
0,0.30077728,0.0158996528,0.00455356726
0,0.0237065103,0.0034128112,0.00105568297
0,0.00849044361,0.000210472002,0.00038762983
0,0.0773225406,0.243226115,0.0104676424
0,0.0917058816,0.21017565,4.29168493e-05
0,0.0214702761,0.0204799441,0.136134613
0,0.364404463,0.00460127457,0.142015845
0,0.0731232815,0.00656220808,2.11798492e-05
0,0.0522264957,0.00614644752,0.0436836223
0,0.0939849554,0.0162981039,1.52924072e-05
0,0.0774133917,0.0486103181,0.00790778811
0,0.117991579,0.000680757822,0.0279194863
0,0.295465758,0.00350390195,0.10709048
0,0.0353334598,0.0403171302,0.158810993
0,0.0329900495,0.000365166346,0.0999925115
0,0.54817807,0.0274023077,0.639594044
0,0.0103994846,0.0124711579,0.0202097029
0,0.0334489514,0.566100028,0.000686899473
0,0.00463964893,0.00656093173,1.10313936e-05
0,0.161977537,0.00613782709,0.0298754685
0,0.128573505,0.43565315,0.00674662303
0,0.120691682,0.478938243,0.0307491411
0,0.434545848,0.0623325376,0.000846024041
0,0.176656622,0.00319226742,0.000628467679
0,0.0351066742,0.442049262,0.00642928818
0,0.838765602,0.00795146526,5.92334868e-05
0,0.22522679,0.0245090222,0.00693289109
0,0.0117222438,0.00039233197,0.00498534399
0,0.0126662141,0.0315499826,0.000801926029
0,0.0423524515,0.0105502154,0.000111388608
0,0.198100135,0.117414521,0.000222208589
1,0.809519453,0.0890394297,0.985179529
0,0.0263717687,0.00894767592,0.000421223846
0,0.110528878,0.011099512,0.00916447901
0,0.154629313,0.0949957434,0.188868036
0,0.0367577901,0.077278359,0.0021850897
0,0.0300035248,0.0225591503,0.0489027697
0,0.0409321095,0.00653075143,0.167206958
0,0.019674387,0.0101297169,0.457708564
0,0.0807538425,0.0291211167,0.0053277543
0,0.32054992,0.00286765188,0.259190648
0,0.150093449,0.00201049122,0.0160606155
0,0.176755752,0.00580325215,0.0104978239
0,0.218972947,0.199713539,0.000756528556
0,0.0127381254,0.00103479318,0.807378567
0,0.00619779737,0.057861079,0.0160219317
0,0.127694007,0.00266094464,9.15660975e-05
0,0.0309573627,0.00888747951,9.91389162e-05
0,0.0150587681,0.00181791788,0.0649684666
0,0.524495514,0.00442831915,0.226186486
0,0.412210007,0.00118790689,0.0333420838
0,0.291407511,0.0177024338,0.0432422691
0,0.0286935983,0.0458846147,4.6376959e-05
0,0.0354794851,0.0387615158,0.00339320446
0,0.184418991,0.000516221885,0.00114013958
0,0.0308764296,0.000698547791,0.00647585815
0,0.0476343483,0.00770967164,6.28785208e-05
1,0.0527092711,0.345287567,0.989387602
0,0.241083982,0.507592451,0.00038847579
0,0.0689862271,0.00726201238,0.000561050776
0,0.0202388559,0.0218520749,0.00197190006
0,0.66445516,0.00389187823,0.000534938651
0,0.0560482692,0.038863329,0.0727717263
0,0.100056473,0.019803793,0.000517704516
0,0.0318960125,0.214071351,0.0434155743
0,0.122286801,0.00615229084,0.00649603833
0,0.00484014624,0.555575288,0.0218725369
0,0.0887174892,0.0867859679,0.425205882
0,0.068621217,0.00409052435,0.0966992342
0,0.0672292494,0.00506592079,0.00376602418
0,0.0263662107,0.860653012,0.533068276
0,0.0086483662,0.0556876513,0.481015922
0,0.00301692336,0.0104160183,0.00418514181
0,0.0304088953,0.0259799161,6.22704508e-05
0,0.0327681694,0.00144918452,0.00382088957
1,0.161121649,0.0237641069,0.94320694
0,0.00365153781,0.00481110702,0.0390318255
0,0.136592773,0.082592293,0.000160428458
0,0.33105128,0.00708662648,0.00431448701
0,0.33507819,0.0138664778,0.00106852202
1,0.846389701,0.271316792,0.43948379
0,0.331867328,0.743629455,0.302369913
0,0.33369654,0.000901181966,0.00780152083
0,0.484616202,0.000241397541,0.0162029444
0,0.902401095,0.797525302,0.00093286645
1,0.221593835,0.661265913,0.997724909
0,0.0780055797,0.278102915,0.000630373789
0,0.00899408045,0.186904607,0.661804268
1,0.445070468,0.456928502,0.0071678354
0,0.371344943,0.00992683501,0.000843691405
0,0.0788989011,0.0335375605,0.173530457
0,0.0406100583,0.0734185349,0.0668161764
0,0.141390175,0.0363519873,0.012805819
0,0.0299967705,0.00850206921,0.00521229859
1,0.11859787,0.00356008996,0.965313678
0,0.0662722142,0.00627427038,0.0513810825
0,0.0292315086,0.000832160608,0.00251557576
0,0.402822123,0.160067073,0.0032354127
0,0.039735712,0.00385586214,0.0149828241
0,0.105316645,0.744277023,0.014567968
0,0.00488514004,0.0441041617,0.000637108466
0,0.105278971,0.0159215062,0.000238956624
0,0.185050941,0.0549112369,0.0121893792
0,0.258492333,0.0059536879,0.376732833
0,0.0747790562,0.42991623,0.0660410818
0,0.000969887026,0.034997194,0.000191936479
0,0.527647707,0.00144370389,0.234938395
0,0.0492984956,0.000138888108,0.0253637903
0,0.403462295,0.392637392,0.0580601093
0,0.0155764676,0.00518061713,0.119183791
0,0.144786279,0.0259679601,0.00219880399
0,0.250548639,0.358415043,0.419713208
0,0.0303874926,0.00434445004,0.000310552296
1,0.211513711,0.179604347,0.973229069
0,0.0136309658,0.88496494,0.00127816217
0,0.0356665539,0.147567059,0.00387178034
0,0.031499212,0.00395938042,0.000188186149
0,0.220435371,0.911889767,0.196799674
0,0.113266536,0.453059679,0.000553703834
1,0.0801457183,0.250243348,0.168228966
0,0.0612626381,0.0255465345,0.0158654142
0,0.171352042,0.0195916092,0.00164154053
0,0.0634119823,0.0126797352,0.00912852309
0,0.071967362,0.570232444,0.000590574597
0,0.0744698223,0.0166961962,0.00786748352
0,0.101444145,0.188466918,0.102086888
0,0.287229326,0.018907883,0.0965051564
0,0.0715212924,0.00109676915,0.55939933
0,0.124560526,0.00412229233,0.00197944902
0,0.0652309429,0.00466217444,0.0530232883
0,0.241465817,0.0101301731,0.00377155936
0,0.0591618649,0.199525212,0.0142921284
0,0.0275189483,0.00567151944,0.00334495259
0,0.0307729481,0.0186840343,0.00541793933
0,0.011126587,0.0294652551,0.101754702
0,0.0344646519,0.019853525,0.00212086692
0,0.0103330518,0.0579025142,0.02522746
0,0.45538112,0.656881999,0.000399824128
0,0.747463068,0.00156183016,0.00371075474
0,0.432404436,0.0887752451,0.00490037279
0,0.195023538,0.169486631,0.0369906075
0,0.0977877412,0.0929860357,0.00227138786
0,0.0813568567,0.035456659,0.000945764587
0,0.0502219662,0.0440487878,0.00271906741
0,0.104424678,0.103379706,0.00615030887
0,0.162250174,0.0213358251,0.00538662748
0,0.044152761,0.000726087822,0.0175506361
0,0.213726132,0.397840384,0.000163337651
0,0.0176852167,0.135250133,0.608612107
0,0.0650521683,0.154739194,0.016240292
0,0.0932644605,0.0217125839,0.00084504879
0,0.0545608796,0.0248253397,0.0661520975
0,0.0105951536,0.245264157,0.0019038005
0,0.26507255,0.0296428694,0.0043990968
0,0.396763739,0.759918353,0.0355124523
0,0.0711965107,0.575365745,7.21082932e-06
0,0.234512637,0.0783550499,0.00396129776
0,0.083188091,0.00216743137,0.0204953773
0,0.114096618,0.403749458,0.000136859606
0,0.202133202,0.0149354411,0.00750169364
1,0.152149678,0.569154236,0.282413437
0,0.249316549,0.00528445108,0.000907132745
0,0.0172511356,0.047055431,0.571617843
1,0.395588709,0.0997913625,0.606948634
0,0.0889843227,0.296328408,0.00414474844
0,0.012265604,0.02555628,0.00945356821
0,0.115633624,0.0182932383,0.0154509313
0,0.160604249,0.00206696895,0.012535578
0,0.0614236624,0.246851684,9.76622787e-05
0,0.0442250057,0.0243838376,0.547416267
0,0.17694887,0.00056269025,0.0514659971
0,0.0182288038,0.00995525049,0.0128212075
0,0.20717745,0.105463013,0.000752032906
0,0.13792072,0.0385935887,3.5072925e-05
0,0.134827285,0.000676029183,0.166945961
0,0.00955391809,0.00109227428,0.000557452739
0,0.253858621,0.000595254991,0.0238710249
0,0.131397763,0.252338506,9.244001e-05
0,0.110705162,0.0654344776,0.484385132
0,0.00154810409,0.011277656,0.000254348731
0,0.17194397,0.0399313257,0.0212300405
0,0.308045694,0.00480212812,0.00457368514
0,0.824232034,0.0051703511,0.000798655529
0,0.22335533,0.00172789151,0.00185792836
0,0.0312408244,0.0047187572,0.000697388751
0,0.462129642,0.07398945,0.00269589385
0,0.056306307,0.153512054,0.031716082
0,0.0488075019,0.027653012,0.687747508
0,0.0124067079,0.646861894,0.00170789782
0,0.655761387,0.0240642527,0.0514480296
0,0.0117629125,0.00171083151,0.203055841
0,0.476729409,0.370815475,0.000358015069
0,0.235690508,0.0152257387,0.00147976339
0,0.0737650156,0.0007399584,0.000691971672
0,0.00744319239,0.000548877612,0.802123633
0,0.0537384623,0.0398608724,0.610704651
0,0.0100275554,0.00685729404,0.0645177334
0,0.0432383442,0.0749987727,0.000249476447
0,0.0588108367,0.00162075595,0.0107181422
0,0.103084157,0.0457352805,0.00891211397
0,0.0394182913,0.00554031443,0.0484402276
0,0.149182902,0.0336001675,0.00742677612
0,0.0738216984,0.290214482,0.00898133198
0,0.0747785567,0.319083871,0.00202049834
0,0.351705634,0.17726351,0.0223439385
0,0.141213844,0.851686777,0.0665801973
0,0.0518385322,0.0340970773,0.00427650349
0,0.0636904429,0.009989417,0.00374960981
0,0.0404037623,0.00724846348,0.035940498
0,0.02116628,0.00152181087,0.00243503142
0,0.139203404,0.0141312475,0.0514170415
0,0.347743145,0.0171109802,0.202332234
1,0.144490621,0.75069488,0.992768069
1,0.782390831,0.899169453,0.0253587886
0,0.114359338,0.0882653267,0.0153482748
0,0.387484163,0.0627108768,0.00332082407
0,0.0244868772,0.3752221,0.238413732
0,0.0807432011,0.246850936,0.000105019985
0,0.059667725,0.00101376245,0.0452866559
1,0.241305726,0.200840454,0.696097853
0,0.844326989,0.550059651,0.414540151
0,0.0142124746,0.0474806754,0.00263471897
0,0.0516218531,0.216540908,0.155146568
0,0.0724185815,0.173232279,0.0115794603
0,0.578954249,0.0257785995,0.424709298
0,0.0114279203,0.0725921069,0.00173428971
0,0.0106626726,0.00370292751,5.38622246e-05
0,0.0427119767,0.00225951632,0.000338401713
0,0.0628172032,0.00502890247,0.0566915607
0,0.398804413,0.12948488,0.00123945804
0,0.475257659,0.000861045931,0.00122816914
0,0.0816542723,0.317306754,0.214590363
0,0.00781321772,0.0102876621,0.000437431498
0,0.150892412,0.00260449258,0.0405477755
0,0.178941377,0.0180870997,0.100290665
0,0.189169436,0.0305099719,0.0209172908
0,0.219237197,0.0168042986,0.0279172874
0,0.402892046,0.0134558281,9.55384505e-05
0,0.816993346,0.146718771,0.00156875315
0,0.420766174,0.197947735,6.76886365e-05
0,0.139090566,0.0224142608,0.00885992823
0,0.0369594838,0.00126553276,0.000196297268
1,0.64608678,0.371322018,0.975625612
0,0.0439790666,0.00297111916,0.000876817991
0,0.0492724647,0.269270064,7.60912623e-05
0,0.242010999,0.0744806383,0.0184772656
0,0.0635186481,0.0185027252,0.000541857803
0,0.0208084636,0.0643163035,0.11710082
0,0.0452122968,0.000866757862,3.27423508e-06
0,0.0233154577,0.000633019665,0.00861599666
0,0.287639073,0.390871119,0.000432069747
0,0.0481609622,0.115452356,0.000521068508
0,0.0346377352,0.224528468,0.0184778918
0,0.437084321,0.109857022,0.00996318995
0,0.281013205,0.0484703999,0.00311058413
1,0.249124399,0.237903133,0.997175127
0,0.506019405,0.307726664,0.693488821
0,0.182766119,0.04222246,0.0367831334
0,0.464988576,0.0050912228,0.12463299
0,0.175762785,0.0100609116,0.0127175694
0,0.234690108,0.000394901411,0.00591587471
0,0.195534398,0.589253028,0.0002362545
0,0.631199068,0.000427123534,0.339890632
0,0.183522395,0.0166561134,0.0988291154
0,0.269241028,0.116305047,0.0220534919
0,0.169728438,0.0911729756,0.326753868
0,0.361559888,0.737129895,0.00281257031
1,0.200454279,0.0639277636,0.224458668
0,0.369201098,0.0369619721,0.001234908
0,0.0331409352,0.0118974106,0.001206861
0,0.0426194623,0.00397262514,0.0197707331
0,0.118998542,0.144613575,0.00521587229
0,0.0559910426,0.103447577,0.0969941304
0,0.0492945005,0.0265925527,0.0295385213
0,0.096504955,0.00194314156,0.00948321441
0,0.228930045,0.0037167227,0.0395911136
1,0.0300518027,0.876635355,0.335318446
0,0.0492542399,0.0365923326,0.00107819855
0,0.0569726134,0.0473736078,0.0885294073
0,0.0533831486,0.165907872,0.206386925
0,0.0981792372,0.0854725114,0.0193991186
0,0.202597174,0.00639946136,0.0102743555
0,0.216809972,0.0138090941,0.000236177796
1,0.823148681,0.114103547,0.95345735
0,0.0555773658,0.734012634,0.0013653025
0,0.0161433616,0.10613242,0.00263432028
0,0.0399803829,0.061322693,0.000226389085
1,0.265142817,0.883387493,0.823782704
1,0.0810027408,0.936873817,0.272747837
0,0.00239276452,0.0149295514,0.00309516459
0,0.0430209877,0.120445089,0.164938727
0,0.446681473,0.00624908275,9.51115946e-05
0,0.0799614228,0.024202816,0.004580271
0,0.0507954879,0.00578113461,0.0285542306
0,0.730776722,0.659910523,0.000603321324
0,0.119266363,0.0693812291,0.000358800703
0,0.0375357791,0.04532323,0.00139444386
0,0.222284517,0.202501276,0.318321698
0,0.0380601555,0.00961767556,0.00260411916
0,0.0695855129,0.0949771866,0.0403003687
0,0.0365071132,0.259898284,0.00164415165
0,0.025296516,0.276249458,0.00201798738
0,0.0192545905,0.54112349,0.00208636099
0,0.119340336,0.128312194,0.0184439943
1,0.562322086,0.824693546,0.966718714
0,0.0560212188,0.125044681,0.0146880495
0,0.0621206641,0.000320695503,4.4392977e-05
1,0.372281524,0.732353327,0.973397052
0,0.0847631608,0.00638941545,0.0781774681
0,0.0440952117,0.233083502,0.0079633804
0,0.173299916,0.144045318,0.031583073
0,0.0639917215,0.216708012,0.0218285316
0,0.12809045,0.535241589,9.60263022e-06
0,0.0229306107,0.0453427537,0.00181564004
1,0.466565991,0.87840976,0.685282938
0,0.19690918,0.00648557587,0.1398133
0,0.267465716,0.00934433073,0.160156738
0,0.520644222,0.0305813431,0.00245084269
0,0.104546811,0.00123090091,0.0140887288
1,0.744345845,0.786322525,0.945318383
0,0.0217333211,0.0278324649,0.119460697
0,0.125198731,0.143597139,0.0266142631
0,0.521547554,0.419380377,0.00479414437
0,0.331620514,0.0846268466,0.20138843
0,0.0675492698,0.0169599551,0.00629737158
0,0.853486143,0.161863009,0.000253178678
0,0.692469684,0.0298763086,0.0836670149
0,0.0498013666,0.0670074096,0.0344948098
1,0.202777423,0.18874469,0.913359239
0,0.869592215,0.00928084864,0.00376275614
0,0.0500303118,0.135028538,0.00565888923
0,0.177009736,0.00229413022,0.0114792599
1,0.224606748,0.0486932259,0.930260557
0,0.0897361592,0.0132739371,0.011797036
0,0.0844275931,0.0839490554,0.156149001
0,0.0308126321,0.0145804501,0.00900923345
0,0.0126711619,0.00670011731,0.00049522249
0,0.346935096,0.0158472313,0.00247522865
0,0.033174687,0.519693603,0.0111504274
0,0.152509526,0.152731458,0.000348153475
0,0.0597667145,0.0214451793,0.0016631865
0,0.0121143491,0.0370813097,0.000276923485
0,0.0127629772,0.0100798431,0.000605719347
0,0.0377948294,0.00291819459,0.0136478479
0,0.1101325,0.000829165122,0.0172024667
0,0.0633617141,0.0145494326,0.00188521515
0,0.38738197,0.00885721363,0.00400338428
0,0.222476782,0.0308266284,0.000106089075
1,0.0324757288,0.95587677,0.122730876
0,0.00692372792,0.651521648,0.240164321
0,0.00816476831,0.02411925,0.0285798012
0,0.0679599949,0.0582200656,0.00419951476
0,0.00500663785,0.518327217,0.000288276166
0,0.099710728,0.0106556317,0.119591908
0,0.0259716381,0.0069576447,8.22055019e-05
0,0.0138490905,0.0152690826,0.0310958096
0,0.0555953054,0.00269909008,3.76551124e-05
0,0.0837868635,0.062219119,0.0226246924
0,0.0582241531,0.00143848033,0.0136796817
0,0.399607483,0.0150495922,0.000286802989
0,0.211476504,0.0150473663,0.00666654633
0,0.147630006,0.0290688784,0.00685633073
0,0.228444729,0.0118802987,0.00104345636
0,0.00603638344,0.00164142064,0.000844848957
0,0.0255279049,0.0619251531,0.0862986283
0,0.0771576189,0.00260695731,0.0250828253
0,0.0724077117,0.0250018589,0.726323262
0,0.122578967,0.00193414284,0.000292797289
0,0.0731139734,0.0207167398,0.0551539775
0,0.291473413,0.0957559565,0.00225479456
0,0.00845082684,0.00109297905,0.00213844145
0,0.510019148,0.21458837,0.00299216906
0,0.0149977766,0.0244694362,0.00295762923
0,0.0556705862,0.006543731,0.113402465
0,0.0237253271,0.104319612,0.114266797
0,0.00708282726,0.00424739144,0.0191633145
0,0.212154536,0.100413365,0.0100799119
0,0.297396744,0.00104141157,0.0237808014
0,0.0122951942,0.00991385745,0.0133916077
0,0.0609006017,0.00709175289,0.0694118708
0,0.0117999273,0.00553739467,0.154687671
0,0.0310885304,0.157250787,7.22718046e-05
0,0.0269211572,0.144967964,0.000864448884
1,0.71414171,0.607041066,0.814740668
0,0.158955855,0.436629536,0.00437308863
0,0.117003156,0.0454441971,0.00164794069
0,0.0253149327,0.0319839836,0.00054386911
0,0.0763428214,0.0604153439,0.00627753677
0,0.0687580724,0.331989792,0.0426146083
0,0.0745096343,0.0281806326,0.0226298659
0,0.0325198443,0.00129366171,0.0102514578
0,0.115641696,0.106536775,0.0140579754
0,0.139701963,0.0124745431,0.0305378188
0,0.204699944,0.174541664,0.502950977
0,0.018590545,0.00746962855,0.0492679562
0,0.0462514256,0.39223784,0.694743776
0,0.0406061334,0.0137015438,0.119085874
0,0.0553380577,0.00122498417,0.0764878601
0,0.112393274,0.123244215,0.013632444
0,0.00322741888,0.0285746291,7.38628309e-05
0,0.141596231,0.0217266176,0.00169215615
0,0.0825641719,0.240342841,0.0165589856
0,0.0824646339,0.00850069561,0.0290629471
0,0.119187565,0.140602554,0.172677248
0,0.126955103,0.0171145594,0.0133573536
0,0.0478144988,0.226766667,0.0128154486
0,0.230192876,0.164153498,0.000421202738
1,0.352809659,0.00229879665,0.995976294
0,0.0047725827,0.0744980798,0.0026015107
0,0.0716091433,0.116357472,0.000494564556
0,0.111710286,0.106298915,0.0029602256
0,0.0936494845,0.164762364,0.0101074655
0,0.176204243,0.0689743242,0.00718928619
1,0.104541959,0.76366748,0.134841652
0,0.0065787467,0.00606167685,0.11723844
0,0.526151943,0.672369433,0.000751903413
0,0.0580250419,0.0113333459,0.0187507919
0,0.707698829,0.651750239,0.00508646742
0,0.100133962,0.0131816046,0.00902166399
0,0.117506586,0.00198547804,1.64707344e-05
0,0.152258533,0.0490654101,0.00885020642
1,0.033254773,0.1818922,0.460776944
0,0.0979517635,0.210845841,0.147049452
0,0.214174709,0.174145097,0.00488996417
0,0.779519104,0.112994992,0.00830829288
1,0.263887854,0.417473994,0.978690615
0,0.177852528,0.0173402183,0.00341713311
0,0.11916576,0.0379354289,0.00194739358
0,0.0415976467,0.000439181361,0.0152792317
0,0.0187016619,0.00990496328,0.36664731
0,0.817816233,0.0663707765,0.00183191235
0,0.0102872683,0.59116631,0.000900259221
0,0.140944177,0.0399538146,0.00323078805
0,0.0574445847,0.099817853,0.000919377157
0,0.0413970762,0.00237141281,0.443003971
0,0.165224646,0.00327221089,0.0156255184
0,0.237573693,0.00268138698,0.00772906706
0,0.14525647,0.0127324095,0.00529027344
0,0.13044833,0.0155122019,0.0105379256
0,0.047674,0.151562321,0.0257252995
0,0.256235183,0.471956813,0.193351476
0,0.134592699,0.00939626275,0.00130481166
0,0.221135768,0.000899595694,0.0480047532
0,0.0030711433,0.00567678642,0.0584022555
1,0.0147612972,0.938560469,0.177525108
0,0.191325391,0.00664113546,0.0483258399
0,0.00709537348,0.0191150051,0.00626252079
0,0.249236931,0.234006006,0.545980114
1,0.010712819,0.850876325,0.228490333
0,0.222914604,0.0257244343,0.0017913023
0,0.207640968,0.104638042,0.117969598
0,0.0182304016,0.0210897951,0.0016725794
0,0.0948559777,0.107076532,0.372212997
0,0.152801448,0.345953751,0.00869301967
0,0.11902946,0.00507690477,0.0892047272
0,0.0345908506,0.0537576829,0.00159928596
0,0.113631203,0.0617479647,0.0373047729
0,0.00430470002,0.100520407,0.123667398
0,0.324533369,0.000289105372,0.0111883615
0,0.0767118268,0.320491742,0.279399223
0,0.0860261418,0.00271155734,0.231854558
0,0.0127892349,0.00264945602,0.773901451
0,0.131259831,0.0144201583,0.00193535193
0,0.158930936,0.400911919,0.00046078982
0,0.245363316,0.00402801395,0.65355434
1,0.427759567,0.537646284,0.370834794
0,0.0150972243,0.593865052,0.00418079917
0,0.182499416,0.984794373,0.000894902317
0,0.0957384765,0.0314357744,0.00243013625
0,0.0386442935,0.0131239385,0.00148656118
0,0.09479538,0.455616925,0.00856234802
0,0.0264968409,0.229174659,0.000901568857
0,0.0777343534,0.00374269373,0.0200974795
0,0.00411423617,0.755508564,0.127366973
0,0.154980382,0.371844111,0.00113211134
0,0.329886212,0.0249716025,0.217900044
0,0.0961367887,0.0258517125,0.00622583771
1,0.338359464,0.600023031,0.545901545
0,0.00489481052,0.000505465998,0.0241720901
0,0.00238034439,0.0670325401,0.0905339219
1,0.349524824,0.996577258,0.992100847
0,0.0459526113,0.0638220104,0.011966448
0,0.228064624,0.116618879,0.0132171817
0,0.44511271,0.41047364,5.82777104e-05
0,0.134688467,0.119199431,0.038770474
0,0.025987894,0.130956173,0.00158878303
0,0.0110042476,0.13439388,0.000447601469
0,0.0287644527,0.004991204,0.0021732189
0,0.0818192195,0.0048464557,0.00498828837
0,0.345363267,0.0298531476,2.3356627e-05
0,0.254344102,0.0269946865,0.162015065
0,0.0530952812,0.168422692,0.00151932649
0,0.170171763,0.121263401,0.0305201879
0,0.433790755,0.00599160181,0.00208489639
0,0.0114135824,0.102741037,0.00100559993
0,0.0245998724,0.20150454,0.0380070769
0,0.157443977,0.665754063,0.0002505591
1,0.289779433,0.0374728803,0.974967513
0,0.0321706123,0.00699337928,0.00633316921
0,0.228789499,0.00159993872,0.00234135812
0,0.0731774833,0.169916617,0.000364701679
0,0.0845007674,0.00224552608,0.0365231249
0,0.0155898261,0.0456842569,0.00135637011
0,0.698823061,0.0988122323,0.00115820941
0,0.165399673,0.00547425012,0.000226747206
0,0.369560765,0.00283110364,0.00803200925
0,0.358135909,0.0299202952,0.340298604
0,0.00445927866,0.0250018386,8.16888976e-05
0,0.0798072204,0.00766411637,0.00177663144
0,0.302100911,0.035028808,0.0117748718
0,0.0671177987,0.569358962,0.0300561616
0,0.097995461,0.696580402,0.013695076
0,0.33690905,0.00743516924,0.000867014652
0,0.0433980959,0.00452772283,0.00250488072
0,0.00793107309,0.00122710695,0.00416514271
0,0.416504338,0.0114318541,0.219735646
0,0.501833786,0.0157343341,0.250581198
1,0.274022712,0.631091122,0.918133001
0,0.0960418866,0.315407335,0.39713263
0,0.00536553808,0.0359408328,0.00932388759
0,0.412135336,4.94967029e-05,0.000917127784
0,0.0913915358,0.073825647,0.0131385641
0,0.0792789208,0.00901113248,0.00249019654
0,0.161366902,0.375298661,0.392887114
0,0.361445498,0.00329144057,0.0150492592
1,0.412866284,0.10949969,0.932127147
0,0.625854455,0.009223943,0.000396603463
0,0.464384347,0.0786729408,0.00660209277
0,0.0250301279,0.013508611,0.205045761
0,0.125409645,0.33863004,0.103134689
0,0.646581863,0.0150132395,0.016018946
0,0.18548405,0.0101702491,0.000260238198
0,0.0195686375,0.226872046,0.225066506
1,0.117084246,0.475269963,0.874125363
0,0.0153891289,0.0278279312,0.00132797659
0,0.278043854,0.185342594,0.00139185399
0,0.289639881,0.0105022573,0.0191550664
0,0.679269256,0.630981253,0.00115510764
0,0.204966373,0.0127733896,0.00488035986
0,0.806989164,0.00369269209,0.000191449104
0,0.196641435,0.589744373,0.004265402
0,0.350269739,0.131733685,0.0151224191
0,0.0287804798,0.0143411684,4.66019933e-05
1,0.739682616,0.00524379252,0.971983727
0,0.134307163,0.507153458,0.0300600713
0,0.015438522,0.0112165364,0.0201873789
0,0.22502353,0.121424923,0.977931356
1,0.717891968,0.640327332,0.726488711
0,0.0339635579,0.118790978,6.9731281e-05
0,0.0105440726,0.0870124124,0.0219829674
0,0.0809269788,0.00969274419,0.0104110638
1,0.0154059801,0.985744966,0.00897632253
0,0.0075775355,0.963253637,0.000854035893
0,0.259947054,0.00466518762,8.93750407e-05
0,0.663007205,0.0273194639,0.00212422897
0,0.72638138,0.0448164055,0.00127450867
0,0.068398968,0.100583259,0.0185339607
0,0.490065026,0.000393079421,0.00740410664
0,0.137706253,0.0161502303,0.0060790527
0,0.0728296921,0.00645388415,0.0161686077
1,0.160759581,0.196896686,0.14003504
0,0.283415883,0.0129425411,5.10844817e-05
0,0.37834965,0.0253042936,0.00300287213
1,0.069888378,0.153580607,0.874585628
0,0.0164548866,0.00212767818,0.734829852
0,0.0142948398,0.000420825863,0.0795868554
0,0.0268524859,0.420822885,0.00476578124
0,0.0642682655,0.105263151,0.0083337592
0,0.00220491901,0.0143743421,0.00583149718
0,0.0223838482,0.00647867413,0.335481485
0,0.555761764,0.0409769245,0.000431600712
0,0.188743314,0.0167942927,0.000643634772
0,0.0532442803,0.011243808,0.0039211785
0,0.379069956,0.0044794565,0.0728132541
0,0.387646929,0.0131367071,0.010535899
0,0.159619482,0.0137663157,0.0221516071
1,0.0448276769,0.164361738,0.281836723
0,0.00791792786,0.0393209283,0.00171032611
1,0.343559994,0.493486048,0.999437974
0,0.0776902801,0.0391238957,0.0105554618
0,0.00317429574,0.0832549728,0.0110322224
0,0.112691259,0.0146845344,0.240657926
1,0.0155352697,0.124123911,0.387078462
0,0.092802849,0.0186029681,0.57652015
0,0.113064593,0.617371028,0.00540198714
0,0.251148243,0.176274551,0.0535656189
0,0.107327412,0.00449066415,0.000156830318
0,0.0197193745,0.0154509291,0.0999332894
0,0.0237657408,0.000320787876,0.10980843
0,0.0227180098,0.0208571336,0.00878726371
1,0.808005668,0.664765728,0.943187876
0,0.065806415,0.0774278748,0.000281541795
0,0.0357331436,0.377781292,0.0528026773
0,0.177395662,0.0769173319,0.0726007958
1,0.125250593,0.800892264,0.162255542
0,0.164402951,0.0184693005,0.144276801
0,0.152003289,0.0645727121,0.000969266495
0,0.108104723,0.0985405363,0.0196869032
0,0.0224071899,0.00639234392,0.0185894011
0,0.0794374315,0.00527947264,0.11272841
0,0.0252312677,0.791717554,0.00880756271
0,0.179009625,0.0524564503,0.000211868806
0,0.510811541,0.0114975123,0.110981555
0,0.522452118,0.67196762,0.0433348778
0,0.165960323,0.0649123042,0.114137912
0,0.0597046949,0.251407734,0.000988730478
0,0.00615034917,0.000388475003,0.00542834493
0,0.116146061,0.0385861775,0.810456233
0,0.30532923,0.0136567813,0.00457675383
0,0.0567860521,0.00548439945,0.298495053
0,0.0639691251,0.0502310081,0.00293718909
1,0.149284567,0.524232568,0.527031324
0,0.057634091,0.134921785,0.29224588
0,0.0161377011,0.00301845974,0.00745093576
0,0.184157643,0.062931408,0.000541782419
0,0.0131920301,0.0149913045,0.278050486
0,0.193910556,0.0316509637,0.00156596785
0,0.542522389,0.0465388855,0.112046976
0,0.150976521,0.0034538411,0.00615361131
0,0.30829031,0.00345638741,0.00522427556
0,0.0640686074,0.365424447,0.00022440529
0,0.292329288,0.330370237,0.00784825343
0,0.394996073,0.0522964421,0.00167340057
0,0.0243093039,0.00501312094,0.0163656199
0,0.333019403,0.0368717084,0.000151920222
0,0.0845796478,0.740124876,0.0162046943
1,0.170583953,0.0568843433,0.910019631
0,0.0109141058,0.00784644995,0.0350401743
1,0.128338351,0.216068706,0.936743485
0,0.0609456819,0.11888201,0.00689173693
0,0.615592636,0.0557028725,0.0137654467
0,0.00923410384,0.0388332268,0.210303205
0,0.462335733,0.0657310848,0.296559067
1,0.259530788,0.0516275685,0.764990427
0,0.425674777,0.280964126,0.00651319706
0,0.23588927,0.150060368,0.0180568551
0,0.0925397092,0.0219393622,0.0101060941
0,0.136106075,0.500327452,0.23690362
0,0.0248781396,0.0949094747,0.00123099905
0,0.0434064263,0.179655023,0.00427489845
1,0.342573245,0.0650624903,0.965287926
0,0.0258037888,0.00936443993,0.00023043607
1,0.107400546,0.530809742,0.258371865
0,0.0852244089,0.0481904644,0.00125054696
0,0.0183230571,0.843395242,0.0838976186
0,0.124821014,0.0533371293,0.036364985
0,0.0272099205,0.00768908508,0.00435805984
0,0.041475329,0.0613232373,0.00825788781
0,0.0508888979,0.169221585,0.0109344342
0,0.0339295201,0.0574054212,0.00120968044
0,0.0397472295,0.715142299,0.160442481
0,0.0119447468,0.00346449386,0.253420964
0,0.00180101631,0.000225824953,0.0492089134
0,0.179596754,0.0865294264,0.00351043239
0,0.0162647353,0.304364699,0.0637206826
0,0.0143520449,0.0133395727,0.00669615272
0,0.115611066,0.0363850822,0.000977478599
0,0.224961365,0.000552654694,0.383423358
0,0.0125066707,0.0822021558,0.00886574622
0,0.65926131,0.000157190805,0.0196651792
0,0.00267988269,0.0617310387,0.147303617
0,0.0333015197,0.00533271602,0.000109927908
0,0.0928715599,0.223498798,0.000113495873
0,0.0600253251,0.00216660804,0.0533687453
0,0.0846438681,0.00512903717,0.000159403802
0,0.0389844733,0.171047385,0.00021380506
0,0.462904913,0.0415174977,0.00241824563
0,0.247699939,0.000866868467,0.0157672266
0,0.354202552,0.390734964,0.0430765121
0,0.77904566,0.100205405,0.290637579
0,0.0892647513,0.00611846636,0.000791629685
0,0.0477752603,0.206886638,0.0129628631
0,0.0561113727,0.00369707036,0.0023700573
0,0.0960279119,0.0378835138,0.0403474509
0,0.143582346,0.043522054,0.00113891293
0,0.174017423,0.0774137785,0.000107177977
0,0.0540686857,0.0637765851,0.0389603752
0,0.0826685999,0.88330477,0.00795464292
0,0.0426685861,0.0908572142,0.637438448
0,0.0175765576,0.000414161459,0.00497155935
0,0.806909829,0.000945225377,0.00633842501
1,0.305807144,0.990765832,0.0716522583
0,0.101185907,0.0581847641,0.155613851
0,0.00503225836,0.0426242606,0.0319899757
0,0.0574119642,0.531940603,0.00133680414
0,0.0199751898,0.0021804225,0.000152624252
0,0.00589408348,0.00689885024,0.0446356979
0,0.011617861,0.000558268529,0.0234005757
0,0.00667101727,0.00920828379,0.00143103568
1,0.302289789,0.911779859,0.426598395
0,0.0239332824,0.0263848862,0.0116380222
0,0.00471444101,0.38328275,0.00024142323
0,0.0139918143,0.772734699,6.62353981e-06
0,0.0767386317,0.0189185259,0.00247049665
0,0.182318529,0.0991619868,0.000431248324
0,0.0583372782,0.0209535459,0.0645118514
0,0.0218041,0.0817082825,0.00318090476
0,0.454821941,0.115380875,0.066636304
0,0.098816827,0.0011861947,0.0115757662
0,0.0104904849,0.422462031,0.000668563226
0,0.389070483,0.716673641,0.0110734385
0,0.54821286,0.144085948,0.000183851381
0,0.566045704,0.0255869477,0.000530459271
0,0.578365776,0.128310941,0.225069081
0,0.123157742,0.000448056187,7.85755443e-05
0,0.0141890436,0.0246096603,0.757302846
0,0.0396772549,0.0463179289,0.00616304259
0,0.0558203028,0.0276638811,0.00239286205
0,0.0764892857,0.00812771994,0.000549256327
1,0.405755703,0.101014087,0.41413841
0,0.0128799999,0.184894072,0.000431841458
0,0.0354596933,0.0330668187,0.00224167064
0,0.0577185437,0.0533573514,0.000397538908
0,0.23016752,0.0925536307,0.0247768118
0,0.738772569,0.823960319,0.00084655392
0,0.124865173,0.00478755977,0.0014221054
0,0.108099137,0.046672625,0.00769763309
0,0.169810231,0.00103380564,0.436606406
0,0.0562041147,0.0234934573,0.0630345389
0,0.0597784478,0.0125245841,0.0332893229
0,0.0943400407,0.0790737198,0.00432885967
0,0.183667658,0.0450293344,0.162038668
0,0.0351566218,0.139030178,4.29993081e-05
0,0.0244062786,0.00116737859,0.0856225302
0,0.0261550342,0.0191742905,0.0123289423
0,0.410220345,0.00190514267,0.00931729707
0,0.00570939169,0.0022105683,0.00129728945
0,0.0260962952,0.179934456,0.0218285236
0,0.129237924,0.0301683889,0.313094911
0,0.0909400293,0.0074111475,0.107957409
0,0.0423117123,0.0319368449,0.000320936816
0,0.113472431,0.129306846,0.00323152906
0,0.0322306318,0.00766845959,0.000828132294
1,0.184243814,0.826567571,0.457548383
0,0.200940694,0.00682660817,0.102858824
1,0.808768824,0.770181207,0.868845584
0,0.00727620529,0.0328730956,0.0115399829
0,0.0355563428,0.00803674262,0.0362283296
0,0.17187899,0.0119845649,0.00160603868
0,0.626452402,0.165959463,0.414837296
0,0.10056242,0.0104036353,0.0407107953
0,0.199124969,0.00405078494,0.00544238665
0,0.00252533505,0.00322205557,0.00813405573
0,0.00432655193,0.00785119078,0.0285667205
0,0.0553392011,0.0104576387,0.00870792817
0,0.00846547894,0.0038323229,0.00275262907
0,0.0481429937,0.00185692899,0.00201607496
0,0.0565283987,0.0509772627,0.0083572107
0,0.24377188,0.131130028,0.0048312392
0,0.17250985,0.491295793,0.0601234692
0,0.0036701456,0.0281419894,0.000114371923
0,0.143817346,0.00169615127,0.0232270752
0,0.192001034,0.318922381,0.000386779193
0,0.0265724712,0.293306484,0.000341910223
0,0.00235419347,0.0342692343,0.199163657
1,0.437248371,0.955326191,0.0756401218
0,0.348318982,0.0203644095,0.0181081977
0,0.00487196583,0.00369269448,0.597090678
0,0.0301896943,0.0081967994,0.000128859449
0,0.136418646,0.189792688,0.0114415417
1,0.0548194466,0.698729839,0.823551312
0,0.0154046521,0.152471984,0.0524754908
0,0.0238498856,0.00390167206,0.000263576847
0,0.00237285153,0.0393991552,0.046321004
0,0.0177777679,0.0366395357,0.0100620111
0,0.0573687599,0.0468972904,0.0148244377
1,0.343395887,0.0946141189,0.029882498
0,0.0113479567,0.112058057,0.000899280239
0,0.323705998,0.63219796,0.00202252759
0,0.711970513,0.644505835,0.00056103357
1,0.0517682054,0.0245016741,0.984362907
0,0.0448977385,0.0327991113,0.00196263233
1,0.0561385835,0.787935082,0.815039863
0,0.206501334,0.0152172524,0.305521967
0,0.0521761642,0.0446225016,0.000118584782
0,0.0605512573,0.251065672,0.00169535656
0,0.45673194,0.000197866614,0.0154392055
0,0.226114288,0.00135898553,0.00524448606
0,0.138044778,0.000557308338,0.000825729301
0,0.528954794,0.00332153342,0.118899188
0,0.0970747683,0.148934143,0.00838098235
0,0.0154568661,0.00536180829,0.00028356058
0,0.189321167,0.00134269835,0.00932719267
0,0.731257656,0.133873203,0.00872557458
1,0.466197954,0.531736979,0.294027697
0,0.0235219993,0.309026623,0.0193797566
0,0.600938732,0.0404824759,0.0077092287
0,0.0629854025,0.0163549074,0.119173389
0,0.0674184323,0.000732081513,0.285438339
0,0.109157989,0.00334973096,0.00111652618
0,0.0192676396,0.015088423,0.175011889
0,0.104249899,0.00164291576,0.00452673352
0,0.0500554008,0.0379991513,0.0466678277
0,0.0822716029,0.00690617885,0.0111877639
0,0.0432632416,0.00871471062,0.0271881499
0,0.265008833,0.0389477736,0.00615237987
0,0.121334952,0.221703369,0.221838586
0,0.00490873292,0.00382678909,0.00784621281
0,0.173090761,0.0269574928,0.00652994391
0,0.340844768,0.531061758,0.00141344168
0,0.0489143684,0.0567398159,0.0225947496
0,0.00913778853,0.0438479634,0.0992685904
0,0.210984764,0.062282056,0.00259566353
0,0.04326852,0.00556221778,0.000422025711
1,0.615949975,0.0279055095,0.953914259
0,0.0981977574,0.00999652594,0.00374451802
0,0.0254381416,0.235649341,0.129180077
0,0.133501959,0.688246995,0.17206493
0,0.0338537811,0.0190467916,0.0170958635
0,0.0231676733,0.00365329781,0.0389850205
0,0.250935977,0.119767234,0.000130120286
0,0.055084145,0.0257565869,0.000206979444
0,0.109004949,0.00215859309,0.00179999634
0,0.0223848566,0.0467944818,0.0127291416
0,0.0284917256,0.00923504441,0.0631929183
0,0.0510553346,0.000239174921,0.0587699823
0,0.593793342,0.00223063573,0.000273310044
0,0.0457448719,0.14139567,0.195230764
0,0.0243249851,0.182996284,0.00186221531
0,0.190524238,0.123739259,0.0113928361
0,0.353041248,0.743787509,0.0157822497
0,0.156327232,0.0116855045,0.00735762239
0,0.563910754,0.0187501484,0.00158355802
0,0.0165075014,0.0108145042,0.00469390477
0,0.101886605,0.00698207283,5.09023124e-05
0,0.00667045877,0.0678612737,0.000456679907
0,0.0854378855,0.0073114067,0.00217988025
0,0.194649215,0.46178887,0.00235182282
0,0.0467150368,0.428299478,0.100104146
0,0.176883734,0.73148897,0.877932049
0,0.0922796205,0.0414425355,0.00128953352
1,0.254996979,0.84871408,0.438998968
0,0.0048758292,0.00361202453,0.073462665
0,0.0380916465,0.00289082447,0.458983299
0,0.00722117653,0.0192109571,0.000794492728
0,0.0844284238,0.0941932379,0.0126701653
0,0.122146584,0.0443506443,0.0580490797
0,0.00980173366,0.275159179,0.025413651
0,0.0205279828,0.108587947,7.34017208e-05
0,0.243648199,0.00181145206,0.0388689611
0,0.125136463,0.0256761515,0.0224915249
0,0.00730206802,0.287212979,3.24035369e-05
0,0.00988286898,0.0999349563,0.0310020066
0,0.07168277,0.0270028653,0.00130179679
0,0.0125484334,0.00235552518,0.00947257189
0,0.0381473247,0.111268604,0.00098601616
0,0.23641825,0.112602982,0.0485367805
1,0.245245129,0.764772483,0.974865077
0,0.162663948,0.0328497687,0.276002554
0,0.183916437,0.00246755212,0.0399179068
0,0.0179013897,0.0204452863,0.0801398899
1,0.0720625097,0.880219658,0.150091135
0,0.13877458,0.00927775946,0.000434186382
0,0.0437593639,0.0301189869,0.01068233
0,0.0560554311,0.306154723,0.00988886074
0,0.612961302,0.0293424307,0.0211105689
0,0.190375946,0.0046127858,0.00274413099
0,0.216814109,0.440568525,3.73775978e-05
0,0.0190610439,0.0134265719,0.959708474
1,0.541554353,0.538636586,0.0855349332
0,0.0170886131,0.000254303933,0.00479176967
0,0.0195330817,0.047977602,0.000448935795
0,0.0284245696,0.0216326779,0.00456902506
1,0.0623077354,0.894873898,0.668623608
0,0.418174188,0.125053281,0.194945889
0,0.0761505757,0.431575209,0.200781462
0,0.58681581,0.00395096126,0.000897624327
0,0.619351457,0.109999763,0.0431480329
0,0.00934337644,0.0274442921,0.0164893677
0,0.0711656966,0.211090943,0.890866459
0,0.0473659228,0.0158355658,0.000818302983
0,0.0229892778,0.0414119358,0.0602628888
0,0.180514354,0.0524012589,0.788491796
0,0.0403640446,0.405575272,0.00245272421
0,0.130932338,0.0122620726,0.000204823569
0,0.640505887,0.00374306297,0.806004183
0,0.109302718,0.00015668073,6.00545229e-05
0,0.263517804,0.0911766943,0.00271977301
0,0.028132029,0.0650929475,0.0141380455
0,0.170031049,0.0264747572,0.0158643258
0,0.104779878,0.294999092,0.0114881554
0,0.0257810109,0.00983890798,0.00875315103
0,0.0916033163,0.048940939,0.0428199836
0,0.0668322997,0.401243775,0.0106811781
"""]
if __name__ == "__main__":
    main()
