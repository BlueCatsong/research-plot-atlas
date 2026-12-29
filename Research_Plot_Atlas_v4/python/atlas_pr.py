"""PR曲线  /  Precision–recall curve   ·   pr
不平衡分类评估
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pr.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   balance   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   tide   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   spectrum   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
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
        "palette": "balance",
        "rows": 620,
        "cols": 4,
        "seed": 2105968790,
    },
    {
        "name": "正例约两成",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "tide",
        "rows": 900,
        "cols": 4,
        "seed": 1687148844,
    },
    {
        "name": "稀有正例",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "spectrum",
        "rows": 1080,
        "cols": 4,
        "seed": 327739834,
    },
]
KEY = "pr"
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
0,0.862150831,0.0558074078,0.0539023777
1,0.311307722,0.881691001,0.648628369
0,0.233345315,0.187551608,0.0109460793
1,0.941752888,0.809934561,0.93164067
0,0.119017909,0.0136872513,0.00846280404
0,0.169590675,0.554452266,0.700549408
0,0.442519748,0.0117297795,0.160632703
1,0.902633719,0.979151355,0.965748103
0,0.126650348,0.0561087033,0.0140406899
1,0.418686907,0.142366545,0.94400883
1,0.82783621,0.885572751,0.187083818
1,0.630930973,0.997873117,0.700514539
0,0.0801488261,0.215209676,0.0296487134
0,0.242328429,0.0693762371,0.817100148
1,0.563924989,0.633954869,0.999619972
0,0.286709769,0.284536818,0.0034613707
0,0.0589087062,0.225735904,0.122322817
1,0.940497153,0.839902531,0.971763044
0,0.633666792,0.137809121,0.0348543086
1,0.217848469,0.800620981,0.998633024
1,0.678660296,0.933320091,0.708675121
0,0.260478763,0.151664793,0.0236587147
1,0.897703686,0.860298467,0.837302779
1,0.876259772,0.928045412,0.981519627
1,0.871088193,0.456296934,0.937018223
1,0.332559611,0.863324958,0.792628097
0,0.324088279,0.0841359171,0.00371854366
1,0.488608604,0.942837579,0.998041848
0,0.0852929579,0.106798595,0.00176684823
0,0.369449399,0.654439348,0.130617591
0,0.672697149,0.32612882,0.00480784175
1,0.827732968,0.616136566,0.999186117
1,0.627986084,0.409822894,0.998469538
1,0.84647154,0.976634356,0.990450136
1,0.720939409,0.968083361,0.952459251
0,0.130866813,0.0296624986,0.00868914875
0,0.259148448,0.100845659,0.00661650279
0,0.687142392,0.15847063,0.751037849
1,0.697251778,0.686318849,0.838596801
1,0.234090591,0.985114567,0.996931302
0,0.921855123,0.0832664551,0.817429479
1,0.941853724,0.882716955,0.846461066
0,0.789197236,0.396891875,0.188381421
1,0.336369792,0.13824509,0.659397402
0,0.0284826762,0.57206618,0.000694186927
1,0.459882918,0.290839963,0.985197575
0,0.477001054,0.0715504222,0.00353953191
1,0.969831727,0.943337839,0.977510972
0,0.39538539,0.233799392,0.0314070639
0,0.658449495,0.105523823,0.202194355
0,0.154203123,0.286990419,0.0409194097
1,0.684236156,0.994014767,0.985857902
1,0.9669126,0.488625659,0.552114562
1,0.154677135,0.625803728,0.998599389
0,0.0556235388,0.648039641,0.0636592352
0,0.158061816,0.0975597684,0.0100209879
1,0.247180215,0.895086939,0.964363527
0,0.0962192875,0.857440827,0.250413271
0,0.428351912,0.0256906745,0.00344182108
1,0.489023014,0.81843577,0.996808684
0,0.165531023,0.330592772,0.00145948993
1,0.610130422,0.89040306,0.926314567
1,0.862777014,0.568586589,0.284529856
1,0.37295328,0.448256961,0.724393189
0,0.340401455,0.093251868,0.018487273
0,0.255618449,0.120447466,0.550935641
0,0.262758793,0.220949856,0.0332033784
0,0.469818422,0.0117034273,0.0689305612
1,0.872729347,0.986285077,0.992702335
1,0.674959169,0.905289603,0.897228505
0,0.322783471,0.0364402246,0.221529632
1,0.4165741,0.957614104,0.942039237
0,0.229032988,0.364450666,0.146246028
0,0.0874887177,0.0665291544,0.509991876
1,0.964628172,0.887572887,0.997284746
0,0.570843745,0.193836852,0.0908563037
1,0.566643697,0.977798649,0.991448658
0,0.26820463,0.130662858,0.152146595
0,0.527431076,0.0174566866,0.358537659
1,0.588185118,0.128053962,0.984168981
1,0.844875831,0.7065523,0.420144208
1,0.882864726,0.829911501,0.915945029
0,0.46883554,0.00410756553,0.00325822629
1,0.364775376,0.921616264,0.986959363
0,0.432552747,0.0980570096,0.086576656
0,0.336858773,0.157294618,0.256646257
0,0.210289654,0.338020564,0.0450450702
1,0.0699158874,0.897138353,0.993082899
0,0.679556499,0.658134371,0.0066933639
1,0.310428142,0.114720123,0.975198103
0,0.13939506,0.521192142,0.00229034017
1,0.352398109,0.908480222,0.393414911
0,0.381265139,0.818459948,0.219380044
0,0.936729984,0.57778489,0.263319357
0,0.18735319,0.491409626,0.00350550291
1,0.339760336,0.963790033,0.972597832
1,0.955167567,0.772759086,0.936083415
0,0.236846357,0.132872242,0.00807136611
0,0.133305829,0.174369474,0.00404390657
0,0.397110695,0.0597015394,0.11288745
1,0.470136771,0.271995835,0.805406604
1,0.392008629,0.715148565,0.771699825
0,0.272383848,0.0746755807,0.0723463354
1,0.493078414,0.85108802,0.863479001
1,0.425042395,0.74696994,0.99178376
0,0.023649091,0.0933015409,0.0102044943
1,0.561274686,0.147220752,0.617446867
1,0.893803608,0.910908464,0.999309392
1,0.293199758,0.896972355,0.999220397
1,0.705007797,0.983383421,0.976129059
1,0.605655229,0.626505341,0.326560775
0,0.335657949,0.345767444,0.0929056318
1,0.245278659,0.888251369,0.994620135
0,0.143052193,0.670811019,0.530137055
0,0.254073214,0.621281084,0.00052330775
0,0.452629783,0.0120796615,0.0200987271
0,0.45213692,0.0256813888,0.00236958569
1,0.657990928,0.911286425,0.792297472
1,0.910527305,0.980269362,0.729911954
0,0.414936767,0.56557108,0.0619347185
1,0.704679989,0.9684974,0.991528669
1,0.805131873,0.682722663,0.689167159
1,0.63654414,0.960513141,0.784924088
0,0.20778947,0.212604809,0.367660489
1,0.825670728,0.738983093,0.988249284
1,0.441072769,0.906213586,0.978299358
1,0.73611241,0.884663237,0.935383799
1,0.497944982,0.0771932714,0.981476233
0,0.31134741,0.566649178,0.159822849
0,0.467032607,0.0337254225,0.183620334
0,0.102105243,0.0104583221,0.00157001194
1,0.236754448,0.824080491,0.975312665
0,0.347017441,0.652339417,0.0470539764
0,0.761044107,0.148220704,0.224908197
0,0.276467081,0.00932794216,0.00713821954
0,0.80597496,0.0366953177,0.0246536409
1,0.848944115,0.849856302,0.996381533
1,0.779967886,0.247097467,0.264360493
1,0.748085271,0.785229625,0.262434027
0,0.26170204,0.0124964895,0.967858506
0,0.459523338,0.0635560813,0.434595048
1,0.773270537,0.305202294,0.999174415
1,0.679160985,0.984394428,0.772966793
1,0.408012283,0.562049267,0.975860824
0,0.311464601,0.0835936862,0.000414864493
1,0.0801785796,0.848788437,0.998529205
1,0.90308839,0.922060795,0.940474356
0,0.151518174,0.17717193,0.68099161
1,0.0888756725,0.988071663,0.670392093
0,0.382177855,0.131963024,0.0408932207
1,0.308178594,0.671336628,0.67924196
1,0.513727395,0.812897993,0.997459456
1,0.632675732,0.579710866,0.96692582
1,0.556480253,0.569736723,0.995622436
0,0.378879064,0.0248661995,0.00543238691
0,0.143290392,0.341284166,0.365699466
1,0.535838643,0.908899889,0.637335498
0,0.385669276,0.581567545,0.122136127
0,0.0606186559,0.109938187,0.0153774074
0,0.829059273,0.184780628,0.0346550854
0,0.248040294,0.468712543,0.071663523
0,0.151440408,0.218381548,0.462285903
1,0.705376458,0.984439488,0.845006216
1,0.705404821,0.67008897,0.800346078
1,0.985572572,0.991623816,0.999875863
0,0.338049272,0.0824814675,0.00692446674
1,0.585250723,0.989580229,0.756552463
0,0.594954624,0.0809883664,0.0399314422
0,0.0859641066,0.260757742,0.00784632451
1,0.96114723,0.580729794,0.896249593
0,0.212968879,0.182065559,0.0045305366
1,0.871633008,0.71202942,0.551456182
0,0.248888639,0.10468829,0.11952342
1,0.9158103,0.717080855,0.938962164
1,0.578539189,0.872584465,0.648492993
0,0.4222796,0.084372928,0.00252186661
0,0.0888435641,0.00807867108,0.096772268
0,0.247292607,0.524232346,0.00320418025
1,0.13352499,0.347167156,0.764033253
0,0.322649802,0.414274094,0.00501669787
1,0.280961141,0.978713842,0.910783333
1,0.48937248,0.952241875,0.976254015
0,0.640853762,0.0447427799,0.663127159
1,0.579671189,0.815309512,0.994768128
1,0.660470311,0.706694196,0.776006341
0,0.194470787,0.0110186818,0.110197327
1,0.496662867,0.773721243,0.997030967
0,0.109365006,0.0292279759,0.236621816
1,0.689979005,0.938878452,0.573662983
1,0.833807148,0.670211222,0.992750953
0,0.0491101322,0.0676897964,0.461775042
1,0.602233457,0.333627703,0.975883907
0,0.179941044,0.007404814,0.236222039
0,0.206436167,0.0449892776,0.0508155147
1,0.770036651,0.973107449,0.849557322
1,0.647149406,0.638587284,0.832000003
0,0.397887415,0.375297646,0.365175273
1,0.407193232,0.955010306,0.988536884
1,0.608565403,0.152628574,0.99828791
1,0.0576201485,0.599582543,0.750836447
0,0.697102052,0.00147562248,0.00674262349
1,0.610129594,0.385676232,0.971878158
1,0.648504053,0.752173522,0.979915047
1,0.292255943,0.0665206649,0.975080992
0,0.589381687,0.255090566,0.138831306
1,0.714818655,0.690677089,0.944862775
1,0.267505039,0.579609198,0.892835591
0,0.547122483,0.515764112,0.637390157
0,0.516643634,0.346792961,0.125033584
0,0.208426479,0.274917533,0.0575773978
0,0.0508537929,0.11617633,0.0530249149
0,0.559082634,0.00311540888,0.878199789
1,0.378287594,0.951632729,0.699692269
1,0.55172643,0.7378646,0.780608301
0,0.126678685,0.323524925,0.00868496196
0,0.434703707,0.0784758091,0.658634027
1,0.416757788,0.984836673,0.974495993
1,0.85908719,0.978287208,0.766367406
0,0.0572532354,0.00651085474,0.304592744
1,0.246762539,0.857692516,0.981678373
0,0.130607652,0.425607656,0.0352194159
0,0.528770959,0.325567905,0.0494055865
1,0.891164225,0.896385703,0.540173114
1,0.940753512,0.684970627,0.997489876
0,0.34941043,0.261318742,0.297449311
0,0.84083903,0.225365807,0.262096284
0,0.769184246,0.301943117,0.013807579
1,0.747793128,0.891859621,0.995306904
1,0.462694455,0.988590465,0.995434619
1,0.368651912,0.692008805,0.899797652
1,0.930794337,0.951985305,0.975593633
0,0.466081646,0.0227051599,0.0375923516
0,0.584853101,0.0668737157,0.241912603
1,0.571189873,0.526265974,0.923686138
1,0.791747616,0.918337206,0.164885468
0,0.158757352,0.044653634,0.0114909305
1,0.60295344,0.919544964,0.988983298
0,0.376566678,0.348896652,0.114588624
0,0.46083341,0.369452898,0.0435917297
1,0.251966318,0.913845926,0.979436577
1,0.93982603,0.506807065,0.977911624
1,0.380567749,0.994812864,0.991116103
1,0.850347891,0.931858047,0.990746525
1,0.859282604,0.941416615,0.990804572
0,0.625393299,0.208177219,0.00471040912
0,0.388830585,0.454001563,0.305820961
0,0.563826412,0.0946972587,0.00386777782
0,0.759842267,0.0652056464,0.0753041904
1,0.774264762,0.812213919,0.98341441
1,0.477728581,0.945905626,0.967021116
1,0.699440967,0.853321892,0.93691662
1,0.307558415,0.888380263,0.609927452
0,0.184157878,0.137121953,0.000487452329
0,0.201509691,0.533345731,0.0035961836
0,0.886269744,0.0983977423,0.0575412997
0,0.96413333,0.116964827,0.00928030287
1,0.520091735,0.866741223,0.184387669
0,0.518551199,0.00983275273,0.000510735926
0,0.0530817795,0.651787964,0.0070501786
1,0.616503342,0.722587449,0.909639896
1,0.873657901,0.81187554,0.991098541
0,0.160990098,0.175731322,0.0325843424
0,0.0829686662,0.419986114,0.00359554791
0,0.232237501,0.315544317,0.162320335
0,0.540723299,0.152673056,0.00588446107
0,0.234039964,0.738201737,0.00105568176
1,0.614904073,0.89023388,0.987316605
1,0.692760526,0.26046243,0.735310497
0,0.205358307,0.155272849,0.0652795866
1,0.633284879,0.742149475,0.462494838
0,0.377510893,0.218434459,0.0322386578
1,0.553521048,0.816000341,0.996934368
0,0.263932898,0.275989148,0.219740039
1,0.66675497,0.892025554,0.883906659
1,0.544198396,0.697631291,0.984384484
0,0.0572117989,0.225180292,0.0107323508
0,0.128860425,0.34129925,0.453062556
1,0.798791208,0.966121689,0.994912513
1,0.821398957,0.377114036,0.978609716
1,0.697792439,0.944905557,0.984506184
1,0.280994092,0.376768412,0.94628491
1,0.854854415,0.953979919,0.759410531
1,0.3780109,0.882516731,0.964176531
0,0.422074743,0.871624087,0.181030286
0,0.165074329,0.0411706206,0.399338917
1,0.755393306,0.831995869,0.97853584
0,0.0665305794,0.61965281,0.168617814
0,0.610545716,0.590539666,0.114709687
1,0.705334649,0.927254627,0.58686801
1,0.976971104,0.85369826,0.875833469
0,0.535509772,0.432248723,0.0389919437
1,0.752845829,0.964614932,0.95010649
1,0.346702292,0.872410051,0.989929611
1,0.979142646,0.174515292,0.950526384
1,0.900172628,0.394462943,0.988574976
0,0.508176283,0.160746394,6.20454821e-05
0,0.684410274,0.0909033195,0.177718531
0,0.0861688475,0.24450309,0.002488828
1,0.678415244,0.852362233,0.998914277
1,0.822574103,0.362778824,0.757614132
0,0.723607377,0.206609449,0.0726581798
0,0.32671176,0.032021994,0.0737467678
1,0.772512995,0.995065355,0.575021467
1,0.797691067,0.931084518,0.967082171
1,0.592784132,0.868857606,0.944002312
0,0.883888613,0.233941322,0.0782519677
0,0.0514193427,0.0177819272,0.124000336
1,0.546196512,0.897555701,0.920384076
1,0.92545242,0.140365561,0.986343125
1,0.5793927,0.840835593,0.0172956444
0,0.753584453,0.23024247,0.470361816
0,0.859170924,0.0336084069,0.00886569628
0,0.223849141,0.0647879593,0.0243700617
0,0.784531737,0.667741646,0.0205577924
0,0.0456144924,0.0137995026,0.0150149243
1,0.905105619,0.903334253,0.347264308
1,0.952218216,0.665563307,0.680893764
1,0.941151858,0.990551459,0.997785609
0,0.260650817,0.475656351,0.000810710552
0,0.346885518,0.251090049,0.0402788489
1,0.842954161,0.813494924,0.984128186
0,0.518874588,0.0215355418,0.237829483
0,0.203907379,0.0495919103,0.28744789
0,0.339598544,0.0640677866,0.00227061612
1,0.180539985,0.569714595,0.911797985
1,0.647881303,0.779270574,0.989689367
0,0.353848061,0.0203063786,0.292926018
0,0.632318096,0.343114934,0.177971068
0,0.277715929,0.100866406,0.0280698409
0,0.0856471167,0.297824631,0.0694057906
1,0.410604741,0.887433958,0.91354134
0,0.395830335,0.562826128,0.0101806764
0,0.242549975,0.132756408,0.242690541
1,0.69198418,0.359047374,0.972961045
0,0.0530061416,0.207607836,0.00176331681
0,0.721458967,0.175428704,0.0143624436
0,0.498622449,0.162556999,0.399221628
0,0.0527475782,0.139448268,0.0399209408
0,0.132167246,0.0389114161,0.272800663
0,0.805338604,0.0257314933,0.00338853712
0,0.523872323,0.0523772065,0.411404495
0,0.364430738,0.0172963646,0.00256974549
0,0.559801181,0.424216178,0.0241373264
0,0.660974745,0.0242627801,0.0227652913
0,0.628000582,0.409701983,0.00324776331
0,0.249592888,0.0370125458,0.00673892644
0,0.380024091,0.346907067,0.333750571
0,0.894633653,0.151107908,0.0787382585
0,0.114602747,0.0427678328,0.0804337889
1,0.555346181,0.466006655,0.723998024
1,0.298587466,0.983521987,0.424956929
1,0.828531816,0.895230453,0.91643954
1,0.831874944,0.924122684,0.985369649
1,0.738805411,0.960645763,0.973017629
1,0.352085742,0.444120261,0.954165121
0,0.301520207,0.223396171,0.0912837777
0,0.472704816,0.074209045,0.00101271283
1,0.467272428,0.825290564,0.890588389
1,0.546971878,0.0299730334,0.996232973
1,0.642739953,0.948012682,0.96078413
0,0.057228985,0.033585583,0.276612638
1,0.382281477,0.996364375,0.958104093
0,0.2622496,0.43585231,0.0129305571
0,0.534134613,0.815163309,0.0272851131
0,0.66235861,0.238463867,0.0390816941
0,0.515945508,0.74951781,0.0670537882
0,0.248337874,0.680222808,0.00590973902
1,0.839821671,0.745926236,0.944778159
0,0.334283446,0.0390760724,0.765471719
1,0.318258063,0.991495586,0.452784858
0,0.850750713,0.00839804996,0.013711243
1,0.496774465,0.175518283,0.759672366
1,0.44318803,0.540345305,0.948743787
1,0.0340759445,0.787271399,0.917429814
0,0.214217867,0.0280484021,0.00150525233
0,0.630800309,0.297465853,0.0908503876
1,0.279040868,0.935028473,0.940982031
0,0.2581741,0.165541656,0.0437393902
1,0.982173152,0.352307699,0.936884051
1,0.80660454,0.94574095,0.875460384
0,0.289752791,0.741435969,0.207028281
1,0.208405351,0.804724819,0.70121616
0,0.250496127,0.631548456,0.0501121508
0,0.0612284698,0.572241843,0.881611274
1,0.327666912,0.766894515,0.988683865
0,0.241557967,0.555832064,0.000898696677
1,0.73920369,0.754588903,0.989992319
0,0.162625015,0.288076216,0.35603222
0,0.115960198,0.199077516,0.00254549238
0,0.544103157,0.0185047614,0.922141094
0,0.358464533,0.0682356289,0.160296309
0,0.177173787,0.107581357,0.183835679
0,0.332734982,0.035405478,0.0228797712
0,0.322681919,0.00711156829,0.303209144
1,0.38898146,0.911316848,0.98971833
0,0.56370788,0.0164249828,0.00449810377
0,0.534363874,0.101549418,0.0237751287
1,0.700503069,0.462878518,0.998381187
1,0.749621924,0.89383784,0.978708184
1,0.745918925,0.62269352,0.379241062
0,0.0513653177,0.772329697,0.331066121
1,0.67358563,0.6911668,0.990699715
0,0.0441750038,0.258609726,0.0366358775
0,0.596358853,0.719224517,0.0606725067
0,0.37222218,0.599313936,0.00398002991
1,0.16873784,0.36407596,0.972278414
0,0.484056594,0.0674076333,0.0178056186
1,0.927114118,0.508658961,0.998061217
1,0.560658156,0.325750347,0.976408535
1,0.298768593,0.952857787,0.95591035
0,0.150297269,0.519004088,0.00426460167
1,0.753159253,0.287609901,0.495417654
0,0.338794218,0.54801737,0.0104006982
1,0.439491404,0.911919105,0.983968695
0,0.473954291,0.247319585,0.00115084165
0,0.40428973,0.260448103,0.423723022
1,0.685887565,0.992272029,0.999654396
1,0.282818464,0.98202919,0.111369936
0,0.0413922325,0.662216943,0.639971913
0,0.254375652,0.00753499036,0.318482035
0,0.339719161,0.546201099,0.0134825311
1,0.419318797,0.760288686,0.995696707
0,0.480179152,0.130634239,0.0817326644
0,0.0506556144,0.54366119,0.0135427386
1,0.803199063,0.0262481245,0.996774065
0,0.336904318,0.348442887,0.0140639037
1,0.489317157,0.947725815,0.715613483
0,0.588351576,0.221357499,0.00105355605
0,0.0155025852,0.0501370962,0.044045449
1,0.742985552,0.997609834,0.995459176
0,0.23182986,0.0248215283,0.199770814
1,0.811563881,0.953426439,0.987367061
1,0.300285432,0.914077454,0.993776688
1,0.735852987,0.322343341,0.996124054
1,0.589627069,0.514748062,0.644633792
1,0.367547252,0.444013255,0.9333866
1,0.939382931,0.980326263,0.704799853
1,0.756992139,0.94680378,0.935933937
0,0.0629559862,0.0950877555,0.252032353
1,0.443552928,0.268178056,0.99725257
0,0.534138424,0.177935863,0.0222149475
0,0.0834175236,0.444639931,0.0565620901
0,0.186913645,0.132272442,0.0896342872
1,0.908357808,0.696756447,0.915752848
0,0.154897085,0.0696744334,0.0203583042
1,0.179544515,0.26741051,0.870025814
1,0.963667659,0.920074619,0.979230572
1,0.294059223,0.856020401,0.940923975
1,0.539774778,0.123312534,0.773434817
1,0.240989939,0.958783688,0.889746899
1,0.864052216,0.982959609,0.99800377
0,0.133175767,0.099073964,0.115193941
0,0.218120995,0.904384199,0.166447933
1,0.617874244,0.860757167,0.998566346
1,0.226288388,0.597369238,0.547088121
0,0.383732601,0.561590486,0.0507438268
1,0.819599713,0.739859619,0.992341213
0,0.182361887,0.0835387953,0.800456155
0,0.314108798,0.506828395,0.127064037
0,0.12034476,0.930330637,0.0228040559
0,0.117074979,0.0272191768,0.0684881833
0,0.399595638,0.0873115883,0.434804144
0,0.243481772,0.445436622,0.192316005
1,0.764495756,0.550954281,0.917476121
0,0.405750418,0.281458406,0.016294843
0,0.685936096,0.0710928044,0.0989165395
0,0.237765284,0.539959191,0.105699354
1,0.876605784,0.748541219,0.976768628
1,0.672228658,0.598033489,0.410071945
1,0.524743931,0.883893056,0.24878073
1,0.234350894,0.385598099,0.723927446
0,0.236424671,0.0694427218,0.284097836
0,0.790279467,0.114637794,0.142328782
1,0.91136666,0.849855602,0.965245129
1,0.712519667,0.779113644,0.982357263
0,0.185763687,0.455958778,4.91621882e-05
0,0.0938578029,0.0964900727,0.0935956193
1,0.5372989,0.88360585,0.878163202
1,0.869837803,0.845832367,0.999825758
1,0.39806424,0.988838507,0.992756371
1,0.953498037,0.991523407,0.996034419
1,0.544997288,0.850565741,0.98974552
1,0.564956824,0.487223985,0.651576958
0,0.0431454324,0.332060645,0.000966294306
1,0.530331133,0.965705699,0.998599866
1,0.178743246,0.979037202,0.779350174
0,0.0996486461,0.0421054848,0.0652729579
0,0.30832842,0.015018602,0.00350765092
0,0.232721554,0.124149798,0.00227649557
0,0.380786952,0.300690825,0.0772324627
1,0.880102897,0.484773081,0.710711663
1,0.573492407,0.860624846,0.793159569
0,0.487724964,0.175617251,0.603611293
0,0.12035607,0.405834404,0.00594912105
1,0.615953878,0.675773264,0.961206701
1,0.869941115,0.478533076,0.949411628
1,0.833916882,0.945713693,0.999708893
1,0.506406373,0.94120818,0.892762684
0,0.470402502,0.301799073,0.114855889
1,0.520173256,0.272610781,0.997146697
1,0.908904432,0.832795644,0.770909946
1,0.587353417,0.311921238,0.793157157
0,0.754989308,0.159741621,0.324739584
0,0.112092377,0.206844531,0.456468143
0,0.296346196,0.0759502532,0.00250492472
1,0.755313428,0.985008692,0.98706492
1,0.357413452,0.748475154,0.938198291
1,0.391592589,0.552306349,0.879968848
1,0.91383505,0.902621406,0.984193335
0,0.791277206,0.0976073015,0.000428707007
0,0.140373981,0.287211894,0.179157753
0,0.351938334,0.552615865,0.148510139
1,0.819460608,0.984462224,0.989176056
0,0.11371327,0.164738722,0.358619476
1,0.509646794,0.0336423698,0.788658559
1,0.86029378,0.914547184,0.999367685
0,0.0131613762,0.0810831031,0.0236318811
0,0.337508248,0.434848954,0.00971752718
0,0.053277129,0.0165574857,0.0220018108
1,0.39879277,0.891039249,0.998307801
0,0.480506272,0.579648223,0.0307808534
1,0.53416266,0.68034091,0.962225657
1,0.501664754,0.975602987,0.960129314
1,0.930362526,0.531427164,0.992333443
0,0.00546459975,0.73695655,0.137570323
0,0.0897795663,0.178614252,0.39604093
0,0.755846301,0.161076995,0.00368176777
1,0.758007301,0.933364788,0.817046983
1,0.910703108,0.91509611,0.640763615
0,0.373913128,0.708049033,0.595411859
0,0.649278264,0.603113471,0.412900637
0,0.141445729,0.657920499,0.00782798896
1,0.306702285,0.855732661,0.932096656
0,0.0649649844,0.543945147,0.00248879761
0,0.125531326,0.255294123,0.0250509834
1,0.747925345,0.675042506,0.908836023
1,0.216769602,0.210208859,0.997782215
1,0.951437247,0.937459521,0.990548029
0,0.266013376,0.0322050281,0.0136500815
0,0.398587535,0.0871589171,0.0452859219
1,0.67048938,0.1928388,0.983866729
1,0.735387432,0.975412172,0.998270868
1,0.547127466,0.639688679,0.970432937
1,0.418636313,0.866962291,0.998574907
1,0.937230516,0.437423143,0.870385401
0,0.195216152,0.193333617,0.0202707014
1,0.71275038,0.880533619,0.806438651
0,0.163911354,0.195255335,0.296454483
1,0.903646694,0.297290579,0.994767379
1,0.714317394,0.953163457,0.651495731
0,0.463864228,0.0121929158,0.417141556
0,0.229558497,0.150738801,0.204371627
1,0.964830761,0.652888498,0.911070052
0,0.0558122041,0.0144009946,0.177761968
1,0.606113697,0.98037852,0.975541524
0,0.442558947,0.185454759,0.000402798526
0,0.041138936,0.582876843,0.0733233145
0,0.630784753,0.068742848,0.193787551
0,0.0425774779,0.439595837,0.218753418
0,0.459239289,0.193096569,0.0157762657
0,0.482076976,0.0877769677,0.0026739728
0,0.887749503,0.156106226,0.0591829108
0,0.719568279,0.608337333,0.0112771661
0,0.510944834,0.107392802,0.0238820668
0,0.0839973005,0.142431963,0.00148101473
0,0.0902325186,0.434894539,0.417428096
0,0.319346464,0.00483881309,0.0812497614
1,0.524242139,0.849663568,0.802284327
0,0.173459825,0.264166337,0.00255807879
0,0.0620627348,0.325772343,0.0352743142
0,0.639025367,0.204930107,0.00600468826
1,0.247845189,0.507591324,0.983952519
0,0.703482562,0.300824086,0.129658123
1,0.404590662,0.862389832,0.662456656
1,0.921737836,0.926254986,0.574631121
0,0.444082843,0.329070704,0.569673138
0,0.536975321,0.120681087,0.214298679
0,0.680868639,0.396891327,0.193612499
1,0.298008914,0.10874729,0.278714652
1,0.707373514,0.939767009,0.991461427
1,0.497932368,0.66720739,0.927167003
0,0.138570893,0.926082769,0.0683091387
1,0.613531436,0.585420958,0.985264348
0,0.34335818,0.208227605,0.0143747583
1,0.346608899,0.749073211,0.988088307
1,0.284651298,0.838944919,0.924321686
0,0.751377934,0.00292806057,0.00395199163
0,0.60185281,0.108291333,0.0040654499
0,0.192822519,0.0581962635,0.00998440212
1,0.626607355,0.914159104,0.545311781
0,0.460864115,0.177908469,0.0198965526
0,0.33924178,0.367139675,0.0711157179
1,0.78634636,0.909651029,0.982998176
0,0.606618778,0.0477728781,0.136564815
1,0.0866451051,0.851920466,0.719305612
1,0.763150272,0.771646954,0.437470598
0,0.173205041,0.433222874,0.000256057101
0,0.294158813,0.607482669,0.00630228689
1,0.732257721,0.890581422,0.966136347
0,0.370506099,0.0933368105,0.00265937004
0,0.121812071,0.609316966,0.49520212
1,0.564835968,0.205442978,0.521538409
1,0.185005802,0.908045414,0.971224848
0,0.384161587,0.323328854,0.000680513837
0,0.0736632581,0.0187353428,0.0267345881
1,0.839864668,0.910695529,0.966701851
0,0.299065714,0.160217892,0.0017361232
1,0.657673671,0.758621252,0.975803706
1,0.862422232,0.997783759,0.762545075
0,0.0755714326,0.0700438938,0.462533722
0,0.923288876,0.570157426,0.0117609887
1,0.909477988,0.897250739,0.975619111
0,0.537405749,0.20530316,0.0396138516
1,0.640359231,0.709274059,0.936425411
1,0.789063042,0.845036658,0.994786354
0,0.207594922,0.0753300902,0.0015845493
0,0.281678526,0.0446347626,0.0688393621
1,0.766467174,0.495554641,0.510977689
0,0.172294302,0.491971256,0.0282117493
0,0.115970057,0.0496133325,0.0325079751
""",
"""Truth,Linear,Forest,Fusion
0,0.101315388,0.423166736,0.098749079
0,0.19866129,0.119096073,0.0210363539
0,0.692251153,0.135045282,0.0562385726
0,0.265895674,0.826865795,0.00113840985
0,0.405305405,0.11976864,0.00112419349
0,0.162108365,0.00640650436,0.512351964
0,0.049444113,0.0738863648,0.660046961
0,0.284032452,0.0155150909,0.00578612268
0,0.0323222493,0.076235253,0.0121974235
0,0.067906641,0.92557716,0.00366447886
0,0.0235908935,0.0516784727,0.000251494918
0,0.391862161,0.0122580205,0.0518904157
1,0.517279054,0.821445451,0.954524554
1,0.494265573,0.997621321,0.877089722
0,0.0806628502,0.341351104,0.0692480076
1,0.929701583,0.850083062,0.0672658543
1,0.923368223,0.853524945,0.996201458
0,0.0162755246,0.113215842,0.0336754608
1,0.529647887,0.306812656,0.78701912
0,0.0642832275,0.0255406274,0.664179602
0,0.263418804,0.103490346,0.0224486649
0,0.0475472422,0.0175616533,0.00088357284
0,0.238519036,0.0357510384,0.472863337
1,0.426033636,0.98076175,0.9932862
0,0.0315005635,0.462149426,0.914257474
0,0.202483484,0.0338482507,0.0108423604
0,0.11699674,0.044630592,0.129893149
0,0.567039585,0.057616628,0.70598111
0,0.800005563,0.00229300574,0.0611657543
1,0.115416343,0.00343775289,0.556707193
0,0.641298959,0.255079525,0.02543931
0,0.152446803,0.090048139,0.0142717085
0,0.0437062265,0.0256505013,0.0150351259
0,0.203615176,0.111266477,0.0110721131
0,0.266302163,0.469284798,0.0716062848
0,0.148364645,0.0023924482,0.362838311
0,0.299794317,0.125075322,0.698075109
0,0.295348294,0.620026217,0.00472164975
0,0.405401126,0.010552888,0.0236714929
0,0.110741705,0.0117425772,0.0202271634
0,0.0948517411,0.113038774,0.667210932
0,0.815027798,0.0554077854,0.000444845413
0,0.425200852,0.344049698,0.000481750413
0,0.800758025,0.750148143,0.00114359327
1,0.537785,0.313940141,0.952615586
0,0.183747109,0.00371846241,0.00174677108
0,0.0697853023,0.22002301,0.980954621
1,0.165726165,0.842484279,0.971561384
0,0.0257092631,0.005602551,0.101368021
0,0.221005529,0.057362193,0.0261628819
1,0.377608639,0.183816655,0.879683223
0,0.0407419215,0.138035542,0.0159137751
0,0.087184183,0.0287755668,0.764901396
0,0.805742893,0.0420859372,0.0299718265
1,0.384880648,0.974996589,0.977635789
0,0.282775987,0.0059392134,0.00880138857
0,0.0167663173,0.214761926,0.501889639
0,0.60240314,0.00943436546,0.043508071
0,0.222424904,0.128613531,0.195582579
0,0.238243092,0.285935778,0.00280048626
0,0.134396858,0.0148313916,0.0259097997
0,0.43437866,0.10433773,7.22578614e-05
0,0.368284924,0.00339286027,0.00114317329
0,0.638160535,0.0450005648,0.000393409728
0,0.188009047,0.112181416,0.0322043448
0,0.13220303,0.721928466,0.0134377113
0,0.344172437,0.0128442206,0.0422247685
0,0.241807352,0.0634859059,0.226106982
1,0.867371629,0.821166378,0.994996283
0,0.81179887,0.0252650213,0.00403326178
0,0.264630397,0.280011421,0.0216930165
0,0.175695651,0.0111401146,0.0167527626
0,0.201657324,0.0638595131,0.00347288175
0,0.173211498,0.187099337,0.0421572381
0,0.405043007,0.344040049,0.00799625517
1,0.682389547,0.55619918,0.942811972
1,0.236952812,0.27665148,0.983987849
0,0.377317869,0.0121767589,0.00727634521
0,0.262461451,0.0809730982,0.00259510581
1,0.41625397,0.62069771,0.901594767
1,0.327878908,0.773524575,0.948804554
0,0.587471731,0.696106969,0.0213919271
0,0.210789132,0.0718373401,0.00120813254
1,0.553763488,0.2860591,0.998206154
0,0.103952005,0.0102844652,0.435252606
0,0.0547620192,0.0026646942,0.216777849
1,0.289147855,0.41848946,0.0617007666
1,0.301667009,0.253262971,0.931235518
0,0.201858668,0.184034083,0.00620251202
1,0.845007704,0.539212425,0.995965815
0,0.739664277,0.0480113416,0.0176372728
0,0.85129493,0.669051472,0.00961460172
0,0.116412303,0.00346267641,0.385328713
0,0.23699744,0.0174831575,0.024616553
0,0.434402096,0.407944463,0.0250291811
0,0.0715830299,0.370524485,0.128892855
1,0.505114097,0.981754936,0.971250955
1,0.0631483459,0.960329338,0.98743239
0,0.0908329133,0.964441336,0.12615072
0,0.474684857,0.0661454765,0.622165827
0,0.367071444,0.114748241,0.000736849622
1,0.174106756,0.957664751,0.055336149
0,0.315367706,0.00183936143,0.0918066694
1,0.353142431,0.70136877,0.22255932
0,0.603667172,0.0588486833,0.693169516
0,0.380961167,0.0271823079,0.00292989907
0,0.353747397,0.0338673625,0.57543055
1,0.854614626,0.0985867959,0.648995102
0,0.462491627,0.25093815,0.0782233261
0,0.422859522,0.0397533551,0.0175089167
1,0.601554752,0.646909283,0.9665698
0,0.19027987,0.0476945991,0.6088876
0,0.0531790301,0.00709129044,0.00868086844
0,0.54231944,0.1842643,0.015804715
0,0.0365265253,0.0475098389,0.00233981442
1,0.552070543,0.774299258,0.999683784
1,0.066518078,0.775991228,0.698979539
0,0.926076242,0.592814758,0.00545484527
0,0.11499395,0.0478732739,0.0716187095
0,0.0939519189,0.69224578,0.0281423188
0,0.0788952666,0.0891087884,0.00601576492
0,0.469396347,0.133028953,0.0198553446
0,0.0371002325,0.0688497089,0.00228375475
0,0.0949022612,0.000278849202,0.00193232032
0,0.0608761122,0.0392145193,0.0412368033
0,0.0323764649,0.272063443,0.013818401
0,0.206863336,0.466582492,0.00393191547
0,0.47040674,0.0809383292,0.0381998009
0,0.531478134,0.0494730814,0.124914767
0,0.0903674386,0.0988384193,0.00324150282
0,0.325439757,0.00316275922,9.51074665e-05
0,0.230966988,0.15883214,0.000984922228
0,0.325487586,0.0590842722,0.0246283424
0,0.468461418,0.269726416,0.231496981
0,0.311059162,0.173353075,0.0106327735
0,0.0790024643,0.0212648897,0.535260442
0,0.096680589,0.00863574778,0.0718783608
0,0.331765497,0.134187045,0.0418207405
1,0.341589912,0.539963801,0.497364062
0,0.151763099,0.00331945526,0.0060167564
0,0.109604279,0.0513103902,0.62112622
0,0.551670959,0.0224911466,0.557651338
1,0.187973323,0.94510759,0.0991979721
0,0.0712669026,0.272799499,0.050638997
1,0.715968791,0.466643479,0.951464772
0,0.397648605,0.0365494568,0.0278811367
0,0.359583715,0.0294232372,0.00321598908
0,0.29989825,0.112482841,0.114009777
0,0.0626557369,0.299116537,0.00352486219
1,0.0255212698,0.30023335,0.985314426
0,0.443945387,0.101337666,0.00786250922
0,0.0595798298,0.114136141,0.0020458828
0,0.0975580112,0.0492493682,0.0269785932
1,0.706672424,0.356922963,0.662568775
0,0.0343065486,0.181177851,0.000247923549
0,0.193178108,0.0178679802,0.100022987
0,0.0752068394,0.0110695389,0.0815871201
0,0.00900055657,0.0408051405,0.007014828
0,0.0690574518,0.666655607,0.00881121289
0,0.202858554,0.00233295839,0.601827285
1,0.71592994,0.302258113,0.773755388
0,0.145375611,0.227269557,0.00236249882
0,0.641477912,0.024593062,0.0896991036
0,0.344059365,0.0498030506,0.0127460918
0,0.045699354,0.214471882,0.0280406693
0,0.253299917,0.422980354,0.203449511
1,0.126218223,0.309962658,0.983619335
1,0.884479049,0.237574619,0.675195131
0,0.47744456,0.415180539,0.0120550512
0,0.16395988,0.0563516931,0.0377634017
0,0.240897427,0.159865613,0.0720827166
0,0.69245765,0.314034832,0.0120868505
0,0.17077691,0.071238569,0.0153987662
0,0.373927698,0.17409681,0.00938041176
0,0.716755632,0.137976159,0.529895852
0,0.63851641,0.0294489958,0.00383661963
0,0.148341429,0.113349287,0.0130366989
0,0.136848594,0.00100479504,0.10444707
0,0.209209129,0.0024039229,0.0984015648
1,0.537967408,0.0629841016,0.880979738
0,0.109049336,0.000380200178,0.0308062194
0,0.141610631,0.0820390292,0.0078501792
0,0.140148412,0.0409976724,0.10435395
0,0.3957283,0.219624869,0.000200922935
0,0.284163699,0.228500658,0.000689087313
0,0.567087899,0.0443527033,0.00172749496
0,0.34873443,0.0110450335,0.904425316
0,0.358665515,0.195246357,0.136084153
0,0.100242751,0.403391211,0.128707829
0,0.441295801,0.208672204,0.562996735
0,0.55132866,0.00182457735,0.0153480806
0,0.293744211,0.423676752,0.0495906334
0,0.518265958,0.0556840344,0.245335848
0,0.120245456,0.726794292,0.0702130015
0,0.168352553,0.365124121,0.0626528469
0,0.362651147,0.00691079734,0.0147019698
0,0.0372690921,0.000916090226,0.279392077
0,0.231043021,0.010657175,0.00128298866
0,0.262217192,0.0501951659,0.0591519374
0,0.3791264,0.0496427975,0.866773722
0,0.790264013,0.265580294,0.844455688
0,0.482396731,0.148811428,0.0327248297
0,0.214800024,0.217433576,0.00480606971
0,0.13243046,0.298275884,0.0112509757
1,0.289804998,0.995825039,0.715814502
0,0.0487982842,0.0818313088,0.00466638876
1,0.0389694059,0.290246357,0.909442653
0,0.71948036,0.0125870296,0.000184817383
0,0.0399300046,0.0152822349,3.55508643e-05
1,0.203453646,0.180596486,0.596397049
0,0.0956503905,0.258414569,0.00398815545
0,0.645481045,0.0631700379,0.00610682141
0,0.188784836,0.142485467,0.421639931
0,0.670011627,0.0529860462,0.0117019974
0,0.0527010701,0.206176512,0.0331790194
0,0.38374652,0.107305201,0.000211087497
0,0.716464355,0.721280801,0.0100740774
0,0.207901347,0.055941648,0.368980653
0,0.0221979255,0.0221271961,0.00141791283
0,0.501306258,0.456515744,0.0570892748
0,0.171818135,0.156955999,0.431579072
0,0.174406362,0.568189529,0.013176773
0,0.135775921,0.00293584774,0.0102311642
0,0.139594576,0.094493221,0.0188078133
0,0.0434558091,0.0902982258,0.0311772916
0,0.155215311,0.0281419097,0.0321681143
0,0.230912095,0.0683949902,0.854397249
0,0.0252874232,0.0604310603,0.0170692286
1,0.485861404,0.946729663,0.824057088
0,0.56197282,0.0174134317,0.0420995317
0,0.359129681,0.137416359,0.0105386772
0,0.847908259,0.0528198345,0.190028649
0,0.544096572,0.289961436,0.105713817
0,0.00825787769,0.034322861,0.0789788471
0,0.0621856889,0.65685735,0.0589210966
0,0.79637043,0.129609703,0.00668596564
0,0.118626168,0.0179363953,0.147963553
0,0.334142984,0.0902121541,0.0161118271
0,0.116265706,0.0310240564,0.00458288681
0,0.180870654,0.415573443,0.00217734527
0,0.877432883,0.253870604,0.00219532785
0,0.189653082,0.0202795086,0.0377233341
0,0.424344738,0.0129994755,0.0671084434
0,0.458850609,0.062125005,0.00111367616
0,0.539084125,0.00755842659,0.00398923614
1,0.162180299,0.185401635,0.628347927
0,0.742912307,0.62873774,0.181294057
0,0.0196089448,0.0810721332,0.00574141402
1,0.785119326,0.977655872,0.444037679
0,0.116353332,0.0521968655,0.0257931791
0,0.642321073,0.0883254543,0.762861259
0,0.185912079,0.0106865737,0.0252718456
1,0.232235284,0.920275773,0.974087956
0,0.147402554,0.00933827562,0.592947087
0,0.588780689,0.00399431201,0.52103022
0,0.384250052,0.331797271,0.00851460376
0,0.158286114,0.00506233267,0.00188131742
1,0.846214807,0.732075509,0.985156014
0,0.336946399,0.0202642942,0.0749065275
1,0.458345254,0.263192306,0.335788288
0,0.0979806633,0.00474331038,0.00124857846
0,0.247726918,0.295791164,0.000969298632
1,0.70752774,0.9055412,0.986282295
0,0.526248019,0.0248544329,0.0124076483
0,0.810992788,0.005774467,0.0025207948
0,0.629406497,0.294919936,0.000167288992
0,0.143190059,0.364320316,4.35528695e-05
0,0.0624016132,0.601453626,0.00134562082
0,0.294765955,0.0700384803,0.00733799803
1,0.138603533,0.724381983,0.880578675
1,0.344287993,0.849561449,0.971224138
0,0.0572184619,0.00524966219,0.126703953
0,0.303168497,0.00426393231,0.0342700013
0,0.279104614,0.107415173,0.0136307429
0,0.30473287,0.131158311,0.00208942355
0,0.022564377,0.0891807856,0.000454050789
1,0.279576477,0.825919614,0.59046223
0,0.346730697,0.246015532,0.00108301114
0,0.154658203,0.144121642,0.103223221
0,0.097667017,0.172831467,0.198044648
0,0.0331068752,0.254497099,0.00228753712
1,0.0182063158,0.389436484,0.992723212
0,0.362090455,0.010609769,0.00719892078
0,0.0207857764,0.0992704102,0.0208805795
1,0.375196763,0.951451118,0.993513572
0,0.128708251,0.0036654889,0.059793144
0,0.0288831762,0.0777525011,0.00424425691
0,0.114986158,0.195897158,0.00185301029
1,0.323164537,0.583827176,0.998989486
0,0.41043564,0.456589759,0.0753742518
0,0.0832274944,0.678278271,0.00694013206
0,0.304904613,0.0412828054,0.000543724561
0,0.6072163,0.105169929,0.262226869
0,0.691549824,0.180576651,0.00255711785
0,0.0675658594,0.483029786,0.0124539577
0,0.396975657,0.189205096,0.00311901808
1,0.324389462,0.216798216,0.944050467
1,0.171102092,0.805900581,0.839651704
0,0.141561806,0.00212425785,0.0582870117
0,0.569305595,0.0329934085,0.00555300954
0,0.00654900168,0.0578910295,0.00140918819
0,0.124783422,0.0876021577,0.212251039
0,0.12058723,0.662999587,0.00291382307
0,0.329473307,0.259935843,0.00116107914
1,0.299053398,0.199025881,0.881549458
0,0.338042541,0.293181344,0.0830848324
0,0.0167079417,0.0625285095,0.00129292454
0,0.141336563,0.669249767,0.282459146
0,0.339002609,0.193396704,0.00988814029
0,0.0852467051,0.0469728147,0.0259391794
0,0.139208871,0.0955830131,0.199562466
0,0.0476120239,0.0148026951,0.0135236323
0,0.153819862,0.00900474135,0.0254471299
0,0.678972282,0.180746721,0.0360476693
0,0.0551347999,0.34515208,0.18879711
0,0.490371549,0.000933640301,0.0635001056
0,0.149289786,0.659206487,0.0855022655
0,0.422295278,0.363538519,0.00463222696
0,0.259034774,0.0683868936,0.0146393776
0,0.481476616,0.110073311,0.0275606029
0,0.562510537,0.00986643344,0.00106739671
0,0.189782491,0.914520886,0.00112629106
1,0.618350499,0.589586989,0.834098291
0,0.0875460647,0.016702396,0.00275061424
1,0.509907608,0.989344773,0.706359642
0,0.412245288,0.00831708196,0.440241335
1,0.348457365,0.841938583,0.995588741
0,0.203647333,0.706277954,0.495092081
0,0.144073148,0.0748363782,0.120160628
0,0.0275876284,0.238746945,0.321409194
0,0.117702101,0.123731618,0.0150316451
1,0.602027359,0.2397799,0.995293924
0,0.0662633417,0.00477275369,0.000819622356
0,0.120345122,0.000278606016,0.000499707479
0,0.0823608238,0.206086627,0.000817766127
1,0.522855943,0.921539972,0.998861888
0,0.212007692,0.0256364286,0.000177421907
0,0.349293611,0.578128127,0.0193752212
0,0.663413953,0.157961377,0.0070177888
0,0.8964192,0.106296417,0.000695658296
0,0.0579458011,0.0477515425,0.0554616789
0,0.535984466,0.128384654,0.0191488757
0,0.156847317,0.0612858609,0.000842127545
0,0.0840117815,0.307530606,0.0823576841
1,0.263826324,0.32478677,0.0654064783
0,0.519362692,0.16817512,0.00418118835
0,0.137534959,0.0767718763,0.00126804077
0,0.217465463,0.129443504,0.00189924795
0,0.154322613,0.305078072,0.00673416855
0,0.466620752,0.191437394,0.038484332
0,0.182653614,0.0886556308,0.00293823313
0,0.123928603,0.054756569,0.00162519662
0,0.315375269,0.633962923,0.00466291038
1,0.387952266,0.686705989,0.736145965
0,0.723701469,0.0201901341,0.0191207584
1,0.452609681,0.992338069,0.981960299
1,0.2786479,0.572654161,0.99918617
1,0.337381777,0.767434706,0.129297818
1,0.514259253,0.667029305,0.42364072
0,0.511041261,0.145535837,0.0205705875
0,0.0333257486,0.0456580039,0.0263956614
0,0.339061556,0.0325503991,0.0226624166
0,0.502037195,0.0645285186,0.00165045162
1,0.784884193,0.430162526,0.342354237
0,0.668490888,0.00271746285,0.546599418
0,0.0176701724,0.313962975,0.0927512163
0,0.224988859,0.135859063,0.000196441024
0,0.283893416,0.0159934866,0.00110131645
1,0.820130304,0.0120518454,0.994482495
1,0.82362051,0.922380698,0.902727577
0,0.160140089,0.0623561539,0.227985161
1,0.516447126,0.991995213,0.51588987
0,0.17294079,0.0093389444,0.0194686536
0,0.231083741,0.117934813,0.05126225
0,0.162797493,0.0495671694,0.0227359671
0,0.152552711,0.00825779385,0.00344401164
0,0.296791236,0.122377744,0.0290271846
1,0.193699502,0.992366442,0.981272981
0,0.664621609,0.158950589,0.000499834902
1,0.84133271,0.221127023,0.9230143
1,0.399283901,0.911249324,0.995172862
0,0.567662907,0.0217418411,0.0711967988
0,0.546921781,0.141108474,0.00993597788
0,0.473057244,0.0486510231,0.801134644
0,0.0831313583,0.808362382,0.000804051916
0,0.235724451,0.0881783147,0.00709050492
0,0.250425165,0.326626058,0.00441921269
0,0.387980029,0.0849287651,0.0283322437
1,0.651919391,0.656430643,0.928077797
0,0.653584204,0.081446645,0.282814123
0,0.211719852,0.157248235,0.105736531
1,0.889403489,0.896845454,0.980157766
1,0.380269164,0.590807596,0.974088363
0,0.0526605273,0.132966858,0.022040686
0,0.151609497,0.00428683984,0.0111692693
0,0.0383666902,0.0176289691,0.0101004409
0,0.455211108,0.523261898,0.021636782
0,0.213631671,0.00780250745,0.0774554558
0,0.114043624,0.0232980864,0.902213416
0,0.0244504272,0.144568257,0.106926388
0,0.175794586,0.758925632,0.00720368479
0,0.0731113376,0.00279527379,0.0318319503
0,0.724007563,0.0621167635,0.195480645
0,0.152816718,0.0926154498,0.0013527707
0,0.375165663,0.0599185606,0.00874009182
1,0.331493038,0.443839529,0.639106091
0,0.229259096,0.0705090253,0.0012060646
0,0.293763103,0.625783223,0.00213757003
0,0.206606741,0.19475448,0.0923455491
0,0.77874215,0.70380659,0.000349648764
1,0.810500203,0.294950229,0.0589794797
0,0.121145169,0.0238907257,0.00178782675
0,0.0594778335,0.189440514,0.36226107
0,0.0877718375,0.190814988,0.0188117937
0,0.257754493,0.00428657518,0.172789184
1,0.463988444,0.74292505,0.955061201
0,0.0510556578,0.00848915118,0.00340268891
0,0.20285789,0.34118086,0.219850603
1,0.0775388016,0.986424235,0.978716615
1,0.331699089,0.791808337,0.81500958
1,0.794060885,0.829133198,0.999014656
1,0.222162106,0.59944289,0.989994524
0,0.068808513,0.193347291,0.277936386
0,0.491737497,0.041510142,0.0900163667
0,0.481617657,0.0191650266,0.0421099861
1,0.0180520679,0.768197892,0.98118624
1,0.641079774,0.111879985,0.223361944
0,0.0381536762,0.428232462,0.0130839403
1,0.23563449,0.64195426,0.285142739
0,0.507213009,0.661733349,0.0517448204
0,0.230456894,0.133675461,0.219200336
0,0.113079083,0.00650622584,0.14127955
0,0.0274651372,0.0329702659,0.0429602608
0,0.294924927,0.0318248828,0.0374263993
0,0.533441227,0.0644631564,0.095455972
1,0.411743229,0.0746491529,0.990843654
1,0.290976284,0.301916835,0.149196044
0,0.0170679465,0.0859277197,0.00602004144
0,0.651882667,0.188174145,0.00163911864
0,0.135339328,0.842057225,0.00805486664
0,0.171534839,0.45583304,0.186580146
1,0.325805145,0.877834169,0.932249446
0,0.575510178,0.00602684043,0.000157211178
0,0.159080282,0.199202433,0.0802702466
1,0.474323283,0.974473263,0.977351237
0,0.392052495,0.00334390477,0.03701865
0,0.102893948,0.0578132026,0.0098462282
0,0.339088018,0.00276377487,0.176042846
0,0.423003533,0.173699287,0.361531529
0,0.839020867,0.0188169435,0.00174642717
0,0.023201662,0.0729591585,0.0154659691
1,0.555120282,0.940612457,0.639569718
1,0.751847231,0.363307947,0.946523223
0,0.442206602,0.0252839756,0.000371426125
0,0.0596972523,0.0224012163,0.0072781181
0,0.167349177,0.514389575,0.00290732596
0,0.193986017,0.541731752,0.101354439
0,0.146614636,0.821430809,0.0012430815
0,0.24763018,0.0037685666,0.0106224484
0,0.0106624984,0.0472215532,0.000131382713
0,0.563834711,0.537592229,0.00183084854
1,0.506170532,0.947985108,0.261194371
1,0.319590984,0.862686137,0.986237908
0,0.449341229,0.0480342821,0.134221449
0,0.0539816965,0.0227064709,0.00449642952
0,0.0552085632,0.151950336,0.148876284
1,0.815017902,0.512797499,0.982294459
1,0.817825223,0.983485213,0.99440311
1,0.510066918,0.0314127916,0.90963922
0,0.429031888,0.229489326,0.389847027
0,0.165319362,0.268554131,0.00126724515
0,0.129603044,0.0592012654,0.0124115619
0,0.455028116,0.0352254172,0.0175932982
0,0.0814520585,0.00560065353,0.0207406902
0,0.0408155648,0.18430777,0.046168766
0,0.210600872,0.0412700374,0.00480200646
0,0.840577915,0.530972893,0.0251970311
0,0.312853523,0.00688652893,0.000600402658
0,0.191958465,0.0640451931,0.982884741
0,0.270413075,0.0131376339,0.249453709
0,0.195419928,0.0793634563,0.0370298464
0,0.698810905,0.499273641,0.175161131
0,0.201917958,0.18499221,0.000659769382
0,0.0686651134,0.0187038375,0.150024672
0,0.628521736,0.844384317,0.00305077
0,0.253190961,0.012925081,0.00637186292
0,0.115574243,0.0275460827,0.00933515044
0,0.0344352035,0.0332895818,0.0849220106
0,0.126769113,0.121261082,0.000981241118
0,0.400296857,0.92069935,0.355169758
0,0.154551125,0.0103259506,0.000564287044
0,0.70579001,0.00305875361,0.00496927281
0,0.258845906,0.0242266456,0.00053006114
0,0.32001891,0.544710896,0.0148116153
1,0.396147134,0.642957408,0.997453571
1,0.149415142,0.839275096,0.169655605
0,0.152844538,0.0350757481,0.49564768
0,0.108065077,0.629502974,0.103805502
0,0.136414628,0.0386385193,0.00623883929
0,0.121251655,0.0909484216,0.00602978624
0,0.325891426,0.0128682648,0.242653743
0,0.0412713233,0.0756333273,0.0100100084
0,0.170444351,0.0934913297,0.00233880014
1,0.173941251,0.0467124328,0.912752583
0,0.353862221,0.00998307611,0.000955129069
0,0.176933157,0.958568745,4.53602038e-05
0,0.309543137,0.0715247538,0.0395127628
0,0.179263554,0.559980525,0.0699826149
0,0.0688264927,0.394642145,0.00424262359
0,0.0353992987,0.207146999,0.0276895199
0,0.211544778,0.144265864,0.2084329
0,0.0333725204,0.721469921,0.00035485309
1,0.955178696,0.926612803,0.881434077
0,0.475404069,0.252271664,0.0799320235
0,0.546664495,0.018844497,2.14138387e-05
0,0.906858425,0.0418636734,0.0153704148
0,0.546794616,0.174511984,0.00117805263
1,0.166529267,0.857546672,0.879434678
0,0.396334733,0.143076052,0.00726656378
0,0.41084635,0.761432835,0.0675547175
0,0.0665863867,0.489853532,0.00261003816
0,0.19595812,0.164066407,0.0545454632
0,0.0184931043,0.114737784,0.0147863857
0,0.364071384,0.0115038683,0.00196839761
0,0.0382207227,0.0111351446,0.502260064
1,0.742582293,0.395574535,0.324537159
0,0.621766103,0.167729827,0.0167930468
0,0.0190083299,0.0380623026,0.00137736097
0,0.988261655,0.104531588,0.0490179796
0,0.0503805808,0.00642892236,0.000309159165
0,0.157214897,0.896151398,0.0824823842
0,0.478263565,0.01769558,3.66268756e-05
0,0.27791703,0.131432425,0.0242055232
0,0.0795188831,0.124324789,0.000128020653
0,0.471467161,0.0255766819,0.105600255
1,0.842402229,0.879589869,0.946148573
0,0.104909297,0.00454248459,0.0050234429
1,0.69880986,0.10009406,0.999225929
0,0.0821822609,0.400725277,0.0997205238
1,0.887903378,0.200295552,0.440084396
0,0.207947146,0.129522733,0.916305023
0,0.045327961,0.455640275,0.00470256229
0,0.334568289,0.0299482363,0.00167811452
0,0.561495405,0.0915827306,0.0112604247
0,0.334485541,0.0266516264,0.00410448939
0,0.425521769,0.294277955,0.00810042622
0,0.1187483,0.0236006151,0.00383627643
0,0.585393526,0.00092711634,0.140641069
1,0.383328966,0.926828206,0.99533206
0,0.133856277,0.126189346,0.195372253
1,0.723634957,0.271165152,0.818847044
0,0.552842616,0.0358245828,0.00622303318
0,0.0793115142,0.111483053,0.121997
0,0.458385444,0.0612185281,0.155105468
0,0.102679658,0.216590407,0.13033837
1,0.723700521,0.658038452,0.993616455
1,0.236016805,0.346682144,0.383756768
0,0.0235643429,0.00567336007,0.0428231457
0,0.154313841,0.490183196,0.219919544
0,0.249469232,0.0320279486,0.724996122
0,0.173461768,0.0863969521,0.032013222
0,0.376654358,0.00254770694,0.018476709
0,0.411806907,0.425617736,0.108850585
0,0.374966196,0.0292567647,0.0728727105
0,0.471331651,0.211619325,0.189193333
0,0.0321282861,0.0389238111,0.0385053927
0,0.124983661,0.0112924421,0.482334554
0,0.250961143,0.0631950068,0.381473254
0,0.037746976,0.00732606633,0.000680692806
0,0.0905496639,0.0285339038,0.00361104831
0,0.0695609326,0.0132632841,0.351191361
0,0.108357877,0.372702098,0.0260021676
1,0.630422658,0.899907969,0.727603219
0,0.197590498,0.113131426,0.0301400736
0,0.432372861,0.0202410207,0.557929758
0,0.606527959,0.0895140186,0.0261324684
0,0.843120767,0.171588248,0.0588263848
0,0.232700152,0.0621741993,0.123201267
0,0.055237918,0.0435581864,0.0519329278
0,0.23039378,0.00606678089,0.00787309876
1,0.431046354,0.788322228,0.995218648
0,0.594580447,0.0285631855,2.12669894e-05
0,0.350993287,0.680213264,0.000225013822
0,0.470428496,0.0644098896,0.00509878436
1,0.332654435,0.91439777,0.977097334
0,0.0958509398,0.0924069153,0.00164977502
0,0.697502874,0.0963249282,0.0427002261
1,0.284695025,0.996897994,0.0612697189
0,0.378792314,0.158326213,0.0451982515
0,0.411211453,0.0450173869,0.101669365
0,0.132580178,0.079994029,0.0126323137
0,0.0288275477,0.0143964416,0.00780013743
0,0.155647559,0.184510024,0.00330974789
1,0.0684895707,0.22754755,0.990391292
1,0.497988281,0.900782927,0.518094421
0,0.202023355,0.0226244952,0.0138646885
0,0.222551854,0.0521573178,0.0021367108
0,0.193579214,0.525233258,0.0370722851
1,0.937079513,0.824401275,0.0215641813
0,0.347030479,0.0677789118,0.00092281034
0,0.590043046,0.685825349,0.00860249607
0,0.0220169754,0.752998912,0.0229789816
0,0.152062508,0.0110272491,0.00304875388
1,0.299224676,0.929385195,0.928954129
0,0.238888933,0.00387886471,0.0227942794
0,0.322477694,0.0287431546,0.226620697
0,0.35345929,0.261864406,0.00103264807
0,0.0793152668,0.00917199646,0.185340859
0,0.816535325,0.0285833095,0.00462527134
0,0.074448434,0.0230340699,0.0254449154
0,0.325313418,0.00992056478,0.127704194
1,0.663444115,0.984259052,0.962365111
0,0.0829116906,0.0508311866,0.0994638097
0,0.1589716,0.872501055,0.195150147
0,0.405548622,0.0186884437,0.163555636
0,0.830869941,0.130978782,0.488221202
0,0.118432517,0.0454984348,0.208336173
0,0.481264581,0.0247572223,0.286615022
0,0.0322794724,0.0796072983,0.0327097867
0,0.316783799,0.0276286116,0.131013783
0,0.532929547,0.101102932,0.992522612
0,0.527651126,0.291185769,0.311325909
0,0.0869557068,0.154614565,0.0154032447
0,0.0652398648,0.187903538,0.00796628916
0,0.0982239209,0.0396427367,0.105393737
0,0.0253991531,0.0900971434,0.0106270406
0,0.0193339904,0.0283843385,0.738533385
1,0.695480129,0.911051902,0.83588475
0,0.0438722798,0.0602145821,0.00103925853
0,0.698341777,0.000771201495,0.00359085129
0,0.324239634,0.00842830033,0.377765683
1,0.492294586,0.765876883,0.99975009
0,0.0484901752,0.0596278595,0.0104742609
0,0.295655706,0.336040551,0.0364316609
0,0.242960888,0.84011975,0.163730402
0,0.119849926,0.859059398,0.848614398
0,0.0356512547,0.0657625761,0.00440208445
0,0.566294298,0.184240838,0.0023605413
1,0.303056084,0.562282577,0.787356415
0,0.0910760069,0.359816133,0.0384629159
0,0.210828134,0.00517054387,0.407021401
0,0.148650845,0.0760635096,0.00378503893
1,0.491063481,0.0812328312,0.174104941
0,0.779980586,0.159194639,0.00757909996
0,0.0275870516,0.69280415,0.099358396
1,0.909494848,0.979755542,0.992069348
0,0.448797004,0.269845252,0.0220202837
1,0.734676772,0.860863767,0.998180192
0,0.0762110932,0.038080948,0.00690586947
0,0.328802071,0.677752926,0.102017928
1,0.37308937,0.176849798,0.971015675
0,0.0184853657,0.0237435844,0.240259137
0,0.532713371,0.292296128,0.087359075
0,0.0471828783,0.0108431754,0.473749126
0,0.0594106773,0.231208902,0.0370687971
1,0.550910964,0.510549911,0.974954899
0,0.0262577519,0.0200382538,0.00194432222
0,0.262139863,0.288945215,0.0119352859
0,0.0804493174,0.0154429818,0.0270413026
0,0.0959077713,0.0116798682,0.516161548
0,0.686145008,0.0326927851,0.00128317724
0,0.295401263,0.420425887,0.0140001989
0,0.431708552,0.248190849,0.0258532257
0,0.177186038,0.0104999071,0.0987161836
1,0.067486985,0.686170368,0.858753785
0,0.246221507,0.0939639692,0.00169583984
0,0.0644333615,0.024115464,0.577696076
0,0.0565354951,0.00426789413,0.00474569595
0,0.264548281,0.0100077334,0.000441978036
1,0.530052426,0.268107646,0.902361587
0,0.0618187086,0.0100909565,0.114180994
0,0.177551291,0.678638853,0.000431872665
0,0.0691743792,0.00108876383,0.153756592
0,0.50488488,0.490832353,0.0143458033
0,0.0351287955,0.1137354,0.0218581771
0,0.225829821,0.0206731984,0.105285098
0,0.235504658,0.102249001,0.0121562985
0,0.893723878,0.0298058781,0.000301296206
0,0.203887011,0.166888184,0.0200000003
1,0.138146919,0.941146542,0.734644458
0,0.204391606,0.140596389,0.138913177
0,0.0902760393,0.0645598924,0.0323363392
1,0.626921884,0.995406334,0.808410711
0,0.197900028,0.841120608,0.161364616
0,0.0698220096,0.0406606303,0.118442882
1,0.239919192,0.214889593,0.206376248
0,0.011149869,0.426001376,0.00364283087
0,0.474150487,0.369786638,0.211562656
0,0.174404528,0.0258714743,0.000633610721
0,0.0382892874,0.00742316213,0.0600546008
0,0.462130984,0.0961592171,0.0534776078
0,0.0193212745,0.0316881866,0.268073164
0,0.14374117,0.398542657,0.5587544
0,0.209027404,0.0812589412,0.0307739092
0,0.527687064,0.19854923,0.0190460678
0,0.0371450393,0.712316875,0.155085982
0,0.0972931949,0.0910314219,0.627026832
0,0.521787048,0.011958525,0.00468953744
0,0.611224426,0.64429803,8.82529439e-05
0,0.0290371372,0.587678357,0.00142696833
0,0.5581969,0.186912625,0.000152537906
0,0.712903603,0.055806073,0.184460154
0,0.288888682,0.039657578,0.0086475175
1,0.482120283,0.482448179,0.992294586
0,0.186608765,0.04491901,0.00393347542
0,0.131046691,0.275539845,0.0185431512
0,0.540139599,0.0182908095,0.157454348
0,0.073054318,0.0554607022,0.169105903
1,0.404745688,0.282040399,0.847001593
1,0.351755335,0.599693287,0.807088608
0,0.0400581283,0.118705667,0.154383937
0,0.161214198,0.860074621,0.0100712723
1,0.048092531,0.186629351,0.260581451
0,0.161293406,0.0833647196,0.058314616
1,0.851450714,0.936027414,0.87639214
0,0.469803561,0.0183463101,0.229808042
0,0.248173614,0.0213832601,0.0158004355
1,0.455176418,0.696850205,0.857132367
0,0.456428331,0.0863440818,0.416093594
0,0.331534198,0.235521581,0.23082073
0,0.0790965927,0.381521282,0.00803577181
0,0.122598584,0.147792637,0.0525494877
1,0.887517118,0.919428039,0.938182103
0,0.175981734,0.036689931,0.0918958102
0,0.15287622,0.0482368098,0.510963202
0,0.0324085235,0.611152612,0.012128248
0,0.187036173,0.0215482872,0.000302819544
1,0.601747293,0.310944616,0.993997924
0,0.552533532,0.184590559,0.000296879773
0,0.10247076,0.0285173153,0.0188219842
0,0.641927947,0.0650273503,0.0244050286
0,0.268875395,0.481090254,0.100828523
0,0.147967781,0.0700507019,0.003927784
0,0.150273194,0.0736749084,0.20190597
1,0.433533714,0.948214488,0.15990878
0,0.122116994,0.0322479976,0.0449126435
0,0.677931777,0.0176011096,0.162481989
0,0.0168662296,0.154299971,0.034566138
0,0.148767535,0.922501196,0.14442648
0,0.133948908,0.272461849,0.0067563057
1,0.158240416,0.362228001,0.940939291
0,0.087545298,0.814744634,0.000451110798
0,0.193885767,0.173361357,0.0239970849
0,0.227630315,0.00387843731,0.00557069081
0,0.0942073969,0.0742464602,0.00280363123
0,0.242140566,0.00590598934,0.00632801988
0,0.0600069346,0.15944881,0.0036440849
0,0.425228454,0.0293034064,2.67932289e-05
0,0.302969268,0.014861103,0.429575249
0,0.752160911,0.00903526586,0.26764392
0,0.129378693,0.0216915049,0.0115493871
0,0.173745079,0.0673874556,0.0666703157
0,0.538788097,0.0464839069,0.321729154
0,0.0810220681,0.0826162939,0.00905843181
0,0.339420805,0.0419972095,0.00605405969
0,0.0714569456,0.0692700354,0.00189945574
1,0.14934251,0.991114563,0.983182708
0,0.164002215,0.202489044,0.0899740147
1,0.782983905,0.245790962,0.41762506
1,0.329006789,0.815740255,0.396039385
0,0.110161093,0.10407272,0.0421407194
1,0.579149847,0.23954445,0.820258449
0,0.0390370154,0.650220652,0.299659721
0,0.144576706,0.00896571144,0.000859574605
1,0.902578873,0.96420863,0.979417883
1,0.683940917,0.713046051,0.940202971
0,0.0265092549,0.46961334,0.909808362
0,0.810914227,0.12144289,0.0574226674
1,0.225544619,0.370906259,0.99778004
0,0.112966611,0.0822181869,0.000415145555
0,0.0440017466,0.00976700113,0.143216371
1,0.736850348,0.737480605,0.969565292
1,0.971069655,0.495357641,0.848972293
0,0.470363934,0.735958172,0.00395243924
0,0.521157531,0.00287911313,0.00398728807
0,0.428602393,0.107174827,0.241105847
1,0.350025991,0.809091736,0.284684419
0,0.0486474059,0.0082124959,0.000213971068
0,0.0601404203,0.718706645,0.030794164
0,0.256233231,0.02840187,0.371745
1,0.498721335,0.118639389,0.730905308
1,0.505425946,0.681317885,0.39202721
0,0.0287662935,0.0191055871,0.00477319325
1,0.278128631,0.974652975,0.698660597
0,0.11613981,0.15165741,0.00614793762
0,0.325477453,0.00302161232,0.0738042529
0,0.211295704,0.886072647,0.0429995329
1,0.547953192,0.858285962,0.972586033
0,0.0167748819,0.0404937327,0.191369341
1,0.0940875773,0.884856428,0.056803254
0,0.812027809,0.0039538986,0.000597687018
0,0.423709334,0.102562433,0.928737537
1,0.401048175,0.731306274,0.0578233901
0,0.0453718732,0.104256196,0.0541149176
0,0.460032594,0.0232435993,0.00180675666
0,0.265540519,0.162112517,0.000104734756
1,0.0307942606,0.684042114,0.136929343
0,0.0088959443,0.877572853,0.0712756488
0,0.0658435636,0.461873797,0.0282204945
0,0.692480456,0.00798523176,0.00497461856
0,0.128606041,0.162568419,0.000517889369
1,0.836087578,0.931575929,0.988312122
1,0.264426422,0.926526078,0.997674788
0,0.121556917,0.140045569,0.00215188846
0,0.0719206488,0.0271634581,0.000307202897
0,0.11395449,0.302737285,0.0292458588
0,0.0227847769,0.0334680382,0.000352546012
0,0.204001948,0.0255429996,0.230267937
1,0.894198008,0.505573694,0.616305541
0,0.0700481892,0.0230183218,0.0465600549
0,0.121447985,0.867867022,0.446469254
1,0.847607047,0.992568047,0.967132617
0,0.425809771,0.0967037917,0.463559238
0,0.177260577,0.00719769985,0.00175034442
0,0.351627005,0.109931022,0.000280282795
1,0.424167446,0.959988213,0.97152461
0,0.0102496801,0.00823746163,0.020351077
0,0.322775183,0.0182336744,0.749968955
1,0.0766871273,0.443073656,0.965838732
0,0.59973234,0.202545042,0.037293705
0,0.193125453,0.0408283994,0.00426133845
0,0.543896841,0.0147544663,0.232100552
0,0.205530279,0.172882663,0.217400023
0,0.206220802,0.378232432,0.000876987088
0,0.138131464,0.723354084,0.00311481379
0,0.151358044,0.000172029513,0.286293632
1,0.220103557,0.679606244,0.973501502
0,0.0402706274,0.00943504424,3.60922481e-06
1,0.855210047,0.780761127,0.639477178
1,0.89410021,0.609943982,0.368717241
1,0.688697654,0.213000089,0.770273545
0,0.81136385,0.223632138,0.00301801064
0,0.331620187,0.00421677176,0.00133387871
0,0.654661656,0.38318904,0.00539061826
0,0.401756962,0.16469112,0.0374181847
0,0.169025557,0.264868026,0.0624471995
0,0.0505758837,0.34014998,0.71176747
1,0.627332574,0.995415982,0.953745687
0,0.0578229276,0.0175060642,0.0187136669
0,0.0550051364,0.167259606,0.0330398801
0,0.482029023,0.396270507,0.069927767
0,0.09095539,0.103497552,0.00537608494
0,0.548250558,0.00972999667,0.0666682479
0,0.0284579135,0.41912458,0.00583098232
0,0.240075157,0.366365211,0.00850426494
1,0.605388466,0.0735050197,0.992092123
0,0.11692285,0.11390515,0.0190766912
0,0.160811783,0.17487569,0.255535416
1,0.863837754,0.981986812,0.883993707
0,0.0414680133,0.0152677817,0.00149653599
0,0.0290693932,0.0184241653,0.0714967298
1,0.0991340757,0.229902178,0.926248956
0,0.88486673,0.59327565,0.0233849552
0,0.022285688,0.0118579201,0.00169401002
0,0.0430062823,0.133474925,0.172591035
0,0.0186368381,0.172482188,0.306894536
1,0.494901833,0.446363849,0.260960252
1,0.191505107,0.662415275,0.904746031
0,0.0266108052,0.0399012123,0.201773356
0,0.345495154,0.52151029,0.100802546
0,0.402520897,0.495762796,0.0507030689
0,0.104092987,0.114285096,0.123386155
0,0.158433116,0.114321776,0.0104419468
1,0.429897847,0.993194423,0.998802796
0,0.680328803,0.00846791491,0.000210630365
0,0.484241806,0.116961471,0.000362069473
0,0.325110516,0.0772787709,0.0311515309
0,0.117964448,0.20735998,0.0180954612
0,0.628835904,0.795304093,0.00550427771
1,0.194560924,0.858463764,0.116607444
0,0.0916768908,0.0249657771,0.556921364
0,0.153241393,0.104501261,0.579115408
1,0.0784823387,0.0812158676,0.596011121
0,0.205082992,0.0483893361,0.00292987853
0,0.403051807,0.232206301,0.300190559
0,0.246498979,0.00930324923,0.000320872826
0,0.341746312,0.0692264668,0.000201273031
0,0.239205589,0.874000226,0.000957602456
0,0.576419445,0.0756831213,5.8650095e-05
0,0.716328299,0.091689742,0.00553834768
0,0.0361357462,0.108745217,0.000442849911
0,0.130088028,0.0837456916,0.0636659927
0,0.140134135,0.0160646668,0.0398711497
0,0.410514054,0.233615769,0.0102529844
0,0.182668852,0.00235264962,0.887327712
1,0.407113701,0.37677147,0.875803497
0,0.892279663,0.198898891,0.0041651527
0,0.114824088,0.0526260827,0.0372015968
0,0.547737944,0.023686602,2.72097276e-05
0,0.0769240686,0.877519474,0.00770472656
0,0.847846184,0.189543676,0.00331865856
0,0.440256105,0.0508724378,0.00730502819
0,0.0557777791,0.00515958492,0.132235792
0,0.0181721026,0.866242604,0.16115995
0,0.524883084,0.0919124402,0.588966016
0,0.082759157,0.215895158,0.00418500731
0,0.0439921043,0.444907671,0.269661938
0,0.600051186,0.0504957549,0.0039114797
0,0.381360924,0.0711193288,0.00403454604
0,0.134427481,0.181223099,0.0309099618
""",
"""Truth,Linear,Forest,Fusion
0,0.473027041,0.487097675,0.0018313195
0,0.195594185,0.00467042847,0.30468924
0,0.513541832,0.0746945807,0.000681033115
0,0.153912643,0.0732155877,0.0011670863
0,0.0198411781,0.0796609193,0.0421542292
0,0.0599619976,0.00950495425,0.0113019581
1,0.449652953,0.735813823,0.243840982
0,0.395695061,0.183656276,0.0143619487
0,0.0265347583,0.0569368298,0.00422664216
0,0.934777174,0.37575161,0.40013645
0,0.014834896,0.0461833424,0.00300674669
0,0.769591263,0.473297434,0.139112192
0,0.0556088665,0.0904253653,0.104775138
0,0.967047601,0.00833296136,0.00462475863
0,0.0688552726,0.00204183622,0.569841807
0,0.00184811149,0.0173134213,0.00121850072
1,0.301442339,0.194934921,0.978996737
1,0.769014369,0.954473379,0.733704914
0,0.0275688814,0.043773479,0.0023770524
0,0.288190103,0.172872903,0.012043267
0,0.165843425,0.0718910074,0.000258486633
0,0.0193459581,0.0184785229,0.054511915
0,0.0640820126,0.00799262325,0.00531166484
0,0.212471436,0.502946976,0.0609639539
0,0.07040062,0.00397814213,0.00120692313
0,0.0252225865,0.111762776,3.10506128e-05
1,0.432992389,0.013641349,0.918433674
0,0.0430209909,0.062828507,0.00166183038
0,0.099967656,0.00387702603,0.521315674
0,0.0263965529,0.461134597,0.0244313243
0,0.0839553245,0.00206440743,0.000383490687
0,0.0440267621,0.0514658109,0.0109442657
0,0.256345395,0.00734780474,0.00042465005
0,0.0334119804,0.0581151813,0.000638166843
0,0.0201116345,0.0716669628,0.00650776744
0,0.412018139,0.00179681687,0.317539463
0,0.345353741,0.0645343509,0.0293300503
0,0.527315297,0.0283659562,0.00331534552
0,0.012200159,0.0544174926,0.000475985821
0,0.0387314191,0.0617651901,0.112177643
0,0.0300593914,0.16087372,0.0456883417
0,0.00924443111,0.00833288439,0.00172452597
0,0.474361613,0.00578282635,0.017772811
1,0.503517159,0.167560819,0.86362897
0,0.0753447772,0.00152335238,0.001727487
0,0.0269414239,0.0390874258,0.461996333
1,0.262868277,0.0523965393,0.815678713
0,0.0586965676,0.0174116236,0.00847033271
0,0.0105731243,0.190659244,0.0637594848
0,0.460384888,0.00684851944,0.0593475648
0,0.209071271,0.111871254,0.00784793495
0,0.0736214383,0.00324463122,9.62025545e-05
0,0.1178985,0.00526498472,0.000817904343
0,0.0872354309,0.000512158464,0.00107011475
0,0.0043410914,0.00724038951,0.0341505544
0,0.790034552,0.105658974,0.00607265708
0,0.11218698,0.00505949878,0.00165280304
0,0.0378866692,0.00418759961,0.011893091
0,0.310387757,0.00133576987,0.00219893824
0,0.190613519,0.081966041,0.000313445913
0,0.614398433,0.0375201868,0.00249710207
0,0.0248823607,0.0991418627,0.000610158087
0,0.0221342231,0.332693689,0.168778311
0,0.601510777,0.0988412033,0.042814648
0,0.00509095188,0.00130617552,0.0528015174
1,0.933492987,0.147810464,0.978792183
0,0.53032326,0.00576343648,0.00585445725
0,0.155549965,0.0241760219,0.169561471
1,0.436083209,0.0277995477,0.10959377
0,0.194360315,0.02098581,0.0016249138
0,0.827198118,0.0237711274,0.0208493721
0,0.0464017285,0.0442352416,0.193381856
0,0.743505631,0.0772039286,0.0111352258
0,0.205706379,0.0617529957,0.000795023461
0,0.000940570062,0.00237681562,0.000242415561
0,0.0623743546,0.5486021,0.0621343871
0,0.259014296,0.159656073,9.50769882e-05
0,0.0347813716,0.0243433557,0.0017888918
0,0.124335451,0.0216112903,0.0141154729
0,0.0947411084,0.00102171475,0.00331353876
0,0.206645889,0.00131816739,0.00221282516
0,0.576606539,0.0652910925,0.312591428
0,0.291253501,0.035406838,0.00165445342
0,0.386639158,0.000387170894,0.00110280041
0,0.040378088,0.0119183517,0.00454945998
0,0.144496293,0.147825701,0.00960471204
0,0.302214385,0.0247727702,0.00605874476
0,0.0435808206,0.517756771,0.00746592855
0,0.22670392,0.00765847807,0.0402765431
0,0.00489817167,0.0255698537,0.134738948
0,0.0141849892,0.00658854755,0.00241557092
0,0.0108328555,0.0121205775,0.0192505412
0,0.31480481,0.0278679431,0.175625152
0,0.0107810861,0.0359064536,0.000841195062
0,0.485222914,0.00308050471,0.00407707711
0,0.168003708,0.0420803293,0.00485157425
1,0.299144416,0.094964189,0.774504813
0,0.538249953,0.0302918581,0.022993561
0,0.0185051535,0.000118833642,0.00155422875
0,0.449136789,0.0355397121,0.0374883843
0,0.328258082,0.164474815,0.00940042367
0,0.477167684,0.261726861,0.000629497813
0,0.0851478573,0.547032775,7.72601999e-05
0,0.100330993,0.001313369,0.566464942
0,0.0755651532,0.128982346,0.225997513
0,0.0246503375,0.108777564,0.0473714933
0,0.147877856,0.0972587239,0.0383167399
0,0.00833865696,0.0151474289,0.102560653
0,0.0858642533,0.0296371861,0.0868463788
0,0.118839564,2.55412402e-05,0.0599690541
0,0.702652973,0.0491952707,0.00220661234
0,0.0852310457,0.00205964808,0.0131726233
0,0.0250630957,0.292455685,0.0196866824
0,0.486113848,0.00923700456,0.195726216
0,0.0444447385,0.0302351355,0.191278077
0,0.598267649,0.00548069475,0.00784020048
0,0.0180371406,0.0337157921,0.00145296068
0,0.0210223378,0.700313862,0.00224045634
0,0.0109213198,0.000936092851,0.0251363028
0,0.336051511,0.0036984366,0.000213774517
0,0.0649691541,0.0124432638,0.00271310199
0,0.230973821,0.030980235,0.00455331593
0,0.777654127,0.00922908641,0.000701557761
0,0.0271925818,0.115086678,0.0495578848
0,0.0159817503,0.775677327,0.0153893132
0,0.124556356,0.0232270771,0.000157150748
0,0.00298904201,0.392405521,0.00993021651
0,0.370863571,0.0164158553,0.003834771
0,0.0257885035,0.220840019,2.46876037e-05
0,0.147260178,0.00206345568,0.0353905747
0,0.190326787,0.277125558,0.322031042
0,0.382692467,0.299867587,0.00509540081
0,0.0368034245,0.0253886736,0.00707352308
0,0.0373426732,0.060145431,0.109331784
0,0.0360438917,0.00174724112,0.00130567993
0,0.352891565,0.0492387086,2.89982592e-05
0,0.0619986915,0.384889121,0.0250061806
0,0.741345875,0.00241678145,0.0447395602
0,0.094229824,0.0352055299,0.0400300327
0,0.0634312898,0.239557684,0.00579385332
0,0.382300304,0.00423651651,0.222966408
0,0.279784104,0.0318941225,0.00255591715
1,0.00957372944,0.536854503,0.2790243
0,0.0231650454,0.0120087674,0.473860438
0,0.207179326,0.000587613869,0.0108798528
1,0.359674817,0.811274993,0.0912787375
0,0.19635337,0.0264700199,0.0972915182
0,0.0281295001,0.956248706,0.00026006751
0,0.275048736,0.00631689983,0.535688023
0,0.0448336946,0.0386710947,0.00216616576
0,0.0204034505,0.0538130604,0.00174838233
0,0.191701989,0.227772177,0.00436355543
0,0.143479382,0.0727216587,0.0004547061
0,0.0568234197,0.000805380367,0.0424167495
0,0.0727800543,0.000522989845,0.018534601
0,0.0670715725,0.0140017497,0.05324141
0,0.0144026748,0.259573748,0.013969898
0,0.053390409,0.238536038,0.00189903219
0,0.505982438,0.00172871278,0.00015702926
0,0.334204008,0.209042981,0.00513509161
0,0.078741957,0.0240351005,4.4081577e-05
0,0.0175460214,0.000844053391,0.0236503859
0,0.0337944103,0.00632888448,0.0199065213
1,0.299247344,0.947584029,0.859138073
0,0.0783981618,0.00313215043,6.43560974e-05
0,0.0332027876,0.0576788861,0.0312359942
0,0.162963386,0.330155629,0.0799273232
0,0.0740829924,0.0268559805,0.0236749585
0,0.0941286235,0.0221642598,0.0635726178
0,0.00737114789,0.0726711538,0.00469230063
0,0.00909690325,0.101274056,0.0294583223
0,0.158990698,0.105358488,0.00777882691
0,0.576398727,0.00250746423,0.000641323993
0,0.18203003,0.0449547452,0.00948727513
0,0.0859067966,0.039044194,0.0360341018
0,0.0357432164,0.00363441603,0.000425907355
1,0.970135995,0.694560789,0.865469518
0,0.0252592816,0.0448857243,0.954842579
0,0.0361686002,0.000571001849,0.00202904522
0,0.0167000847,0.00160626852,0.00232147239
0,0.579844364,0.362827473,0.00828279387
0,0.219010672,0.0208246772,0.00775239072
0,0.044324106,0.0174968249,0.00738980255
0,0.113122046,0.0504277263,0.000399427029
1,0.047580627,0.0287014171,0.565088809
0,0.0128278713,0.0015919283,0.00942258558
0,0.00764078996,0.134014127,0.000618846473
0,0.00433162684,0.0668406174,0.0497445828
0,0.0251023075,0.0301118193,0.00741379566
1,0.597778761,0.751390256,0.998027085
0,0.0749605104,0.0200473111,0.00475007871
0,0.0643046,0.000142504032,0.0197855065
0,0.0765605235,0.0543263251,0.0313322134
0,0.844015038,0.766474869,0.0066141783
0,0.116769978,0.0152532242,0.0846638986
0,0.188242741,0.00532383511,0.000342365607
1,0.867751376,0.400748195,0.999777649
0,0.0138665568,0.00546647632,0.000973865332
0,0.0182895079,0.114707216,0.00852777507
0,0.0246867255,0.0438739762,0.140849415
0,0.315453295,0.0178511733,1.55450487e-05
0,0.0138592767,0.150997899,0.00184976715
0,0.198356226,0.143324476,0.225271412
0,0.47548613,0.017665465,0.00604611368
0,0.00374520896,0.0518385731,0.00257164954
0,0.61511266,0.0017627259,0.00542767251
0,0.0759888659,0.060142804,1.4439763e-05
0,0.155180449,0.10507701,0.0740097799
0,0.00339559657,0.00397270159,0.06935773
0,0.407630197,0.00446649776,0.0178580966
0,0.148713828,0.0539777324,0.0875710063
0,0.114722346,0.00823770925,0.00360539945
0,0.0294603734,0.800958988,0.453774353
0,0.0725287513,0.00011431193,0.00183344279
0,0.109062008,0.113451888,0.144293405
0,0.0367896729,0.0252036428,0.0025927243
1,0.0477252347,0.0366696554,0.789670882
0,0.0968317567,0.281523654,0.0239851271
0,0.0334974478,0.00542273551,0.000656902301
0,0.0245415012,0.00278239579,0.387964954
0,0.0829618012,0.00798452105,0.0714036379
1,0.0247582847,0.0249461718,0.960728087
0,0.00517483059,0.0286956786,0.000102570246
0,0.0125640084,0.00305308966,0.0956042064
0,0.375855872,0.261370505,0.363168916
0,0.0262502076,0.0211109542,0.000467133513
0,0.0487122647,0.0395148604,0.0422505263
0,0.0273256235,0.0381285105,0.00794731293
0,0.0257657575,0.019743051,0.0427913033
0,0.32331232,0.00612504156,0.00773111156
0,0.3373641,0.0329371275,0.0139516784
0,0.0914716326,0.0218227774,0.000356863669
0,0.211567071,0.079460786,0.00190915796
0,0.00813510805,0.0255742042,0.00180680106
0,0.148333966,0.0393676222,0.000505226657
0,0.212853935,0.0248450967,0.00699192219
0,0.150374699,0.0102412116,0.0317067095
0,0.00259742661,0.334480377,0.0033517694
0,0.0104718105,0.234555622,0.000169485908
0,0.0996086864,0.619362736,0.00137858295
0,0.0838049552,0.467635004,0.00177098224
0,0.0389271087,0.0196970025,0.000407661794
0,0.0520996979,0.143205698,0.00263817618
0,0.211575721,0.253802129,0.406966859
0,0.0566916972,0.000191230132,0.00250923931
0,0.0240078553,0.329782739,0.0262417113
0,0.0604064466,0.00132357076,0.00169912372
0,0.356909856,0.102055396,0.586341647
1,0.00578978106,0.980918505,0.999346279
0,0.593187675,0.00127232492,0.000636629985
0,0.144942094,0.0871477887,2.21922762e-05
0,0.102825655,0.00892184398,0.000548377273
0,0.256576311,0.000350160594,0.000133034133
0,0.0128373061,0.0397429439,0.0017731908
0,0.288136046,0.0109484316,0.0963791507
0,0.473461029,0.488523972,0.0745693582
0,0.0143812383,0.0648563059,0.0387007786
0,0.0143886658,0.0340635276,0.135205377
0,0.0233395281,0.0983403169,0.0299777915
0,0.0357903855,0.010980915,0.0561262216
0,0.216252297,0.79642794,0.766486272
0,0.10825112,0.00942577543,0.000483592137
0,0.0474401593,0.270243818,0.00908645774
0,0.178367636,0.415081173,0.000761984065
0,0.0754749453,0.000674027143,0.289913101
0,0.0185514719,0.0661966105,0.0174739278
1,0.576496469,0.852641105,0.989492348
0,0.119712182,0.000692185656,0.0537740029
0,0.0902856619,0.265808236,0.0223608554
1,0.225394771,0.788367019,0.997414317
0,0.0502624278,0.404823967,0.0218568862
0,0.0206608793,0.00305856954,0.425841288
0,0.305484562,0.00623956859,0.00050521917
0,0.00926398124,0.0075907923,0.000110608355
0,0.0216638134,0.0425678199,0.0894297527
1,0.0220177805,0.896215541,0.928864344
0,0.0946059747,0.0060242529,0.00161060859
0,0.128213554,0.100068045,0.0140476857
0,0.133045231,0.0759763543,0.000213526149
0,0.490426702,0.0475444484,0.00446051312
0,0.0948569535,0.0231621665,0.987931088
0,0.0367245604,0.00263332299,0.156259266
0,0.0780450529,0.0278287347,0.00459593123
0,0.00329646574,0.102134033,0.000163734739
0,0.383034432,0.0147347926,0.000342068219
0,0.0548114588,0.00791059536,0.367554547
0,0.0752620862,0.029109025,0.0408519033
0,0.404114112,0.0351958552,0.124640168
0,0.10227947,0.0569794509,0.111133428
0,0.0968517792,0.000969005271,0.00440766966
0,0.000678052792,0.151363371,0.000817583199
0,0.0197757254,0.000994382938,0.631364854
0,0.27006053,0.295927075,0.000200744969
0,0.00167698551,0.060562292,0.0986799635
0,0.0202178008,0.0233143778,0.0041613067
0,0.0195877604,0.166507914,0.0370403726
0,0.118048364,0.00146588115,0.0179611864
0,0.0554251392,0.00438914182,0.324125528
0,0.286602427,0.0206313713,0.0269433716
0,0.101343719,0.0821525874,0.0232167524
0,0.0101531941,0.0562184244,0.0943955412
0,0.0481154815,0.318418455,0.000395111908
0,0.295485538,0.161990719,0.000186247712
0,0.113996877,0.000652650454,0.00473865657
0,0.290200564,0.000673778942,0.0157562705
0,0.0513360721,0.0189948253,0.000333188604
0,0.110292698,0.00208102372,0.00115053377
0,0.690568246,0.004620413,0.000708817464
0,0.398630345,0.0295099424,0.000133460802
0,0.0629783878,0.218735895,0.157119385
0,0.0307007522,0.34579059,0.0164083033
0,0.223941495,0.0320706401,0.002597219
0,0.103865117,0.370114407,0.00117165889
0,0.0859090354,0.0205065444,0.0309964664
0,0.181450086,0.155643813,0.00240706581
0,0.0519058389,0.0896286931,0.00223874139
0,0.102687494,0.342668258,0.0126580528
0,0.00699586973,0.0362344587,0.00129466119
0,0.185906186,0.128446721,0.000299049395
0,0.192290344,0.00132172621,0.0259356444
0,0.866095461,0.352426562,0.0229883517
0,0.100083843,0.0110787484,0.0119613744
0,0.285398059,0.000903126301,0.437234515
0,0.0184061802,0.0147712888,0.169306614
0,0.271471307,0.766831036,0.00409712068
0,0.0107051285,0.255256244,0.00265643824
0,0.0785017735,0.121223525,0.00619404714
0,0.107346747,0.0241137107,0.0151905935
1,0.721283943,0.300576249,0.907521851
0,0.100653954,0.489522869,0.00122534923
0,0.0874293527,0.0573614989,0.115804263
1,0.16609618,0.061859856,0.0149953265
0,0.0178049876,0.215261546,0.000168519214
0,0.310527009,0.0672764637,0.0774377144
0,0.0788710849,0.0146021979,0.0034952995
0,0.0549092885,0.0407371509,0.563777927
0,0.0733295348,0.0854122288,0.0474252302
0,0.0148428857,0.0200938928,0.000105270032
0,0.848833608,0.000462767019,0.000302301085
0,0.00722774031,0.0437955946,0.0150426911
0,0.357287896,0.234899294,0.096781298
0,0.0565255274,0.000974317138,0.000454878262
0,0.012187676,0.0128695688,0.00609110339
0,0.0337540424,0.0121287583,0.0013996959
0,0.0141248818,0.0573500024,0.129929731
0,0.0440230429,0.00501904937,0.298909944
0,0.586046187,0.0255300806,0.200944021
0,0.357616157,0.647288574,0.00173983385
0,0.0617591744,0.0560788817,0.00265477642
0,0.0116089662,0.122286274,0.00314354896
0,0.164017388,0.00184663736,0.758404121
0,0.354284325,0.0229088994,0.00777062418
0,0.850481345,0.0050264448,0.00121226892
0,0.0884641775,0.00157111382,0.000337854138
0,0.439192641,0.031452502,0.00070105551
0,0.0548773367,0.19702676,0.0773710361
0,0.0716458923,0.0464773211,0.0440101812
0,0.0335247436,0.00262739444,0.00105074334
0,0.0977093065,0.0878326697,0.913466733
0,0.00372088874,0.0978088155,0.0916387507
0,0.146587884,0.0361016244,0.0388382057
0,0.184678812,0.0521054411,0.0230941143
0,0.0643107115,0.00114367422,0.673737767
0,0.456506532,0.0156765018,0.000610712785
0,0.086942344,0.0488375048,1.71154549e-05
0,0.188521151,0.088201362,0.0291207433
0,0.155378236,0.014073571,0.0110847344
1,0.0254107816,0.713593975,0.744711974
0,0.120121658,0.0354105793,0.0742744012
0,0.160039823,0.00250697678,0.00121276798
1,0.121209071,0.482631715,0.979808811
0,0.0798372212,0.0168941669,0.0426339052
0,0.0409345826,0.0866107989,0.00384669671
0,0.011909862,0.00870698858,0.0520030513
0,0.013045567,0.225562065,0.74147048
0,0.00427395139,0.359769423,0.00416961849
0,0.00673024804,0.0198617848,0.139834717
0,0.275921586,0.0128617245,0.000585329442
0,0.315263194,0.2586717,0.0119072623
0,0.013721267,0.0275135281,0.00165989402
0,0.00154524934,0.024932029,2.950652e-05
1,0.828122009,0.718651393,0.774383982
1,0.0487866683,0.176583728,0.865668887
0,0.169552648,0.0148577688,0.01425852
0,0.306101294,0.137913637,0.00301895095
0,0.0706802154,0.00132471785,0.0259935284
0,0.0213229168,0.0095669691,0.00696598509
0,0.0527195412,0.00701514007,0.214637475
0,0.721666645,0.0367030181,7.32805074e-05
0,0.126013899,0.390412413,0.00150052043
0,0.0198064216,0.0337872204,0.00233683228
1,0.0599096192,0.514041545,0.996769675
0,0.0448175096,0.00391576077,0.00838997259
0,0.0614667547,0.0492412342,0.00380828655
0,0.31425437,0.138840886,0.0303916167
0,0.0570945858,0.0355586788,0.000449596343
0,0.174644873,0.606853025,0.000304392729
0,0.0460706237,0.00104777825,0.034607308
1,0.466714083,0.657531715,0.99932985
0,0.0229083088,0.46492196,0.00371375925
0,0.0177482413,0.0203122898,0.00390679641
1,0.0806711109,0.968641015,0.408638689
0,0.136375977,0.236875235,0.00633661252
0,0.0487554253,0.00129238757,0.00972770989
0,0.138373762,0.0540548198,0.0352855225
0,0.0081100473,0.0455287092,0.0611960847
0,0.00256768697,0.678506787,0.0367831531
0,0.00222663317,0.452025992,0.00022430098
0,0.0189290616,0.00857553443,0.00124935523
0,0.0199440506,0.0310695202,6.03531785e-06
1,0.178274481,0.171536419,0.993369335
0,0.341390039,0.00512162831,0.0165632558
0,0.0316614088,0.0439305946,0.0100029964
0,0.0256788113,0.120467957,0.123871992
0,0.574982484,0.00510613388,0.16272346
1,0.143323215,0.101627777,0.970213515
1,0.10573643,0.381607005,0.991053761
0,0.0294635329,0.0609555172,0.00502892477
0,0.0993203265,0.0111856396,0.785575547
0,0.0752638704,0.0107762749,0.0044592013
0,0.119603566,0.00973277663,0.0338600655
1,0.0333354731,0.114221057,0.00176907352
0,0.0569167739,0.259515171,0.00130420322
0,0.0255454698,0.055900974,0.0645499288
1,0.152080298,0.0769929374,0.976296871
0,0.298560121,0.448024635,0.00112399943
0,0.0087951425,0.0018283138,0.0350674058
0,0.118427691,0.11252825,0.00102148113
0,0.0529826434,0.0572888546,0.0105049314
0,0.237964373,0.117577728,0.0176833226
0,0.153522445,0.125359701,0.00674331017
0,0.842096878,0.00565130763,7.43082485e-05
0,0.0407045259,0.292932712,0.00123588626
0,0.0348404546,0.00177799532,0.0705942238
0,0.376960574,0.197499722,0.000838671342
0,0.0217082036,0.00826635991,0.0281476314
0,0.0229169727,0.169842891,0.0178391164
0,0.025363568,0.0750759309,0.00962744638
0,0.0964390406,0.0207770164,0.000953969253
0,0.00622660588,0.278669558,0.000584376778
0,0.0893878397,0.00272179391,0.21946428
0,0.0121705641,0.0529793867,0.0870807118
0,0.0403465827,0.0581888603,0.000570035694
0,0.237261593,0.234088553,0.315438164
0,0.0875176091,0.013101255,0.884640464
0,0.0170442449,0.00246619704,0.00152137085
0,0.0238002683,0.0989725344,0.00657659699
0,0.0341874478,0.0159941038,0.0142059551
0,0.16360165,0.0145082471,0.000117448394
0,0.00757707942,0.0910858967,0.215421385
0,0.0189219489,0.00144613129,0.429114619
0,0.159298708,0.00835726206,0.00056702774
0,0.0110017712,0.0753280778,0.180443164
0,0.352201374,0.0779039644,0.092418548
0,0.0491636869,0.082569007,0.00619621192
0,0.0824069972,0.0102159977,0.0286907083
0,0.0179637966,0.245906966,0.000275415015
0,0.234327803,0.308564418,0.456496729
0,0.0414052067,0.000759200645,0.0243671026
0,0.015064566,0.16983232,0.957061975
0,0.3137728,0.0986834337,0.0666415134
0,0.169267264,0.00724525503,0.895820982
1,0.0606671575,0.7511444,0.175247121
0,0.120129156,0.0183413491,0.0354477331
0,0.00684267845,0.0196643395,7.31180845e-05
0,0.174211579,0.0233580192,0.151092893
0,0.0361554038,0.0541750523,0.000744664767
0,0.210249885,0.00658719308,0.183978295
0,0.0516617541,0.0740798995,0.0480207604
1,0.24201202,0.471657967,0.845181912
0,0.0861784249,0.031694504,0.0302516817
0,0.0332381545,0.0377085771,0.0290757834
0,0.144165938,0.00387397304,0.0112904981
1,0.196696937,0.148222046,0.0988158982
1,0.230402546,0.270498826,0.98113389
0,0.123636097,0.180205493,0.00814580198
0,0.0208792905,0.00238488966,0.000974991878
0,0.632242535,0.00639996759,0.241778411
0,0.0688822133,0.0543078953,0.00512435158
0,0.297159267,0.0184038871,0.00843253918
0,0.212890822,0.507333232,0.00169915506
0,0.104937442,0.331359508,0.0127907893
0,0.0341852423,0.00152492479,0.00645708747
0,0.0113258124,0.137549535,0.111685928
0,0.599789261,0.0246929914,0.00694871269
0,0.00641789993,0.0928880591,0.0225103286
0,0.579534832,0.0929519546,0.0153298401
0,0.112519127,0.0583838384,6.31788193e-05
0,0.56304039,0.0833121423,0.0723665478
0,0.0721946702,0.0411820295,0.00507074542
0,0.014909853,0.00506000727,0.00243125017
0,0.00562847764,0.0140097895,5.8063974e-05
0,0.219439078,0.159073606,0.000149956843
0,0.201734673,0.650093888,0.00505136249
0,0.433216024,0.00386070665,0.220749815
0,0.0230336218,0.472687027,0.0151437743
1,0.538913509,0.959255108,0.0136270864
0,0.497827578,0.00132597603,0.000285982007
0,0.0268731146,0.136771692,0.0141977315
0,0.121705962,0.0517366342,0.0223289491
0,0.0118661683,0.0496255886,0.000662311915
0,0.523432325,0.081990127,0.0503872365
0,0.240718824,0.0389651799,0.0470454084
0,0.0944404027,0.0285682428,0.00368515976
1,0.259476051,0.150465612,0.0649357182
0,0.205616493,0.192647329,0.000133022847
0,0.287221548,0.180047992,0.490490606
0,0.54038485,0.00159153205,0.0175458947
0,0.0372890789,0.0123692313,0.0064770894
0,0.106665692,0.00658310821,9.21448701e-05
0,0.0394257288,0.0233789779,0.0586540244
0,0.161667652,0.732979752,0.000121935298
0,0.0594063804,0.0591687679,0.0593253551
0,0.0561514862,0.00425269205,0.000151550109
0,0.259153784,0.00261314462,0.040608743
0,0.0686227462,0.00979484604,0.984583113
0,0.228776495,0.0402897889,0.000720253918
0,0.857674297,0.149462763,0.00404539146
0,0.576167598,0.0689065623,0.432253367
0,0.0210208045,0.0183733879,0.00775850615
0,0.367696482,0.00898591595,0.00259886582
0,0.0685195257,0.000444190012,0.00574036084
0,0.770127808,0.00656778426,0.000448484939
0,0.209043698,0.0014007299,0.010357924
0,0.110225057,0.133739054,0.0973930548
0,0.0119447717,0.00415977281,0.0293939833
0,0.232282279,0.0254751382,0.0915654701
0,0.0683546157,0.499458031,0.570689391
0,0.151879265,0.126450618,0.00482099375
0,0.109460099,0.00118967753,0.151577358
0,0.24238007,0.00578352893,0.039908955
0,0.016945022,0.0169432497,0.00950836864
0,0.0246277646,0.0573030498,0.0012776026
1,0.338392302,0.800458845,0.0459703882
1,0.651757562,0.702579731,0.924602517
0,0.210914465,0.00334794763,0.0214450068
1,0.728500288,0.158402312,0.659853109
0,0.168801606,0.678894811,0.054079222
0,0.0215053939,0.0189516021,0.000849699292
0,0.0571781651,0.00544347868,0.000896009563
0,0.326121139,0.00489477994,0.0291173652
0,0.0168169841,0.00176383328,0.376246537
0,0.0345558921,0.249713529,0.006962055
0,0.321949047,0.0414473068,0.000429894896
0,0.0102441361,0.241419393,0.0631879724
0,0.0234117037,0.00077148927,0.000108041507
0,0.142981359,0.0164774931,0.0644177297
0,0.083161793,0.63350421,0.0156505345
1,0.110152989,0.117980186,0.918750341
1,0.133908239,0.00898708339,0.0670987672
0,0.00295731818,0.0578452799,0.0011849703
0,0.0903714108,0.0396061558,0.0259661165
0,0.0093088134,0.120303944,0.0138291301
0,0.385071419,0.00217652851,0.00463840484
0,0.175520488,0.00837914694,0.00102754215
0,0.0515567455,0.00982136881,0.00012640488
0,0.102652581,0.105474418,0.00241277071
0,0.782884012,0.0412528083,0.00326315674
0,0.071011438,0.0166693196,0.0610664195
0,0.070740844,0.00114676723,0.00154844804
1,0.289798036,0.582775009,0.643317547
0,0.345805283,0.0533882207,0.556798852
0,0.148839436,0.0383809802,0.000587187808
0,0.0681876853,0.0312211599,0.0110031795
0,0.173547245,0.274382871,0.00833073977
0,0.290226816,0.0473653096,0.0363233357
0,0.137066964,0.00749345131,0.00975713518
0,0.0206431979,0.163404476,0.000474825056
0,0.0331949797,0.000845559002,0.0282589658
0,0.0827828968,0.00322311536,0.00129676312
0,0.0145031497,0.213926128,0.000181874834
0,0.0451737592,0.767444398,0.0100867907
0,0.115506938,0.2329506,0.0224677806
0,0.0271275231,0.109358237,0.00172513486
0,0.291534308,0.00511355866,0.000175710483
0,0.0336907758,0.360440339,0.000144969899
0,0.0190363283,0.163639285,0.00214334581
0,0.0770302392,0.0109653142,0.00509161631
0,0.0683756119,0.00209276187,0.00105594058
0,0.0573843032,0.00215891874,0.00472093935
0,0.158126787,0.031749723,0.000123771322
0,0.00870942627,0.00791456828,1.81179469e-05
0,0.0754716609,0.00140325714,0.126719521
0,0.0325403273,0.720812337,0.000655701152
0,0.417511195,0.0369733577,0.0106318535
0,0.0735323473,0.139723151,0.00417321708
0,0.0604337476,0.0753950621,0.017722702
0,0.0363875852,0.00146661051,0.00201816425
0,0.258562548,0.025242685,0.000801742815
0,0.166988889,0.173968356,0.00146019395
0,0.0173075953,0.000386709754,0.0191479195
0,0.00217046745,0.0229920108,0.0216786064
0,0.586930211,0.0155332011,0.0147859079
0,0.302162964,0.00331246664,0.00767209983
0,0.0161445515,0.210184839,0.00568248949
0,0.245094352,0.517279055,0.00110943338
0,0.0583657926,0.263462988,0.000145674923
0,0.0236287507,0.796691166,0.00111265746
0,0.297077715,0.0171110772,0.19085298
0,0.0172467028,0.0374841297,0.000226142392
1,0.0823239065,0.647240472,0.884088862
0,0.0181156259,0.0215738161,0.841953591
0,0.0158857723,0.00198402774,0.00360424418
0,0.0254263021,0.0031817155,0.52363634
0,0.31536707,0.233735957,0.000112073249
0,0.0542327966,0.0734713225,0.0113709579
0,0.0377587671,0.00148535648,0.00342756925
0,0.763625665,0.0164202569,0.0118821182
0,0.385701694,0.274354089,0.0848736449
1,0.683807643,0.582222489,0.862856394
0,0.0722158995,0.368211318,0.0926436959
0,0.346493224,0.00213602622,0.00375209276
0,0.284168365,0.0802631913,0.000761011026
1,0.945934655,0.62856862,0.663284414
0,0.277564415,0.00225388277,0.181945094
1,0.0179411582,0.925597896,0.948893207
0,0.125761565,0.108900193,0.743895661
0,0.00908304578,0.00286037082,0.0462479096
0,0.259726708,0.0756487111,0.000585524869
0,0.0527792471,0.0431355285,0.000602527743
1,0.468963383,0.967356332,0.479822467
0,0.288876109,0.504589777,0.00581567947
0,0.029535168,0.00743405083,0.0109953613
0,0.14760284,0.0017735268,0.000908713801
0,0.141073692,0.0810057639,0.00648114204
0,0.0185076018,0.00169898286,0.272760447
0,0.080844604,0.00815647427,0.0794207194
0,0.00814454208,0.0129500339,0.000107245075
0,0.0419110494,0.00984798481,0.00488403458
0,0.0518616619,0.000775881797,0.0461251436
0,0.829655617,0.912041727,0.0253251941
0,0.0308733584,0.00676623569,0.000226575178
0,0.132407988,0.0828980929,0.00593004113
0,0.207135797,0.19632082,0.00860340284
0,0.145141645,0.00133828477,0.00598527536
0,0.0141462607,0.0686231408,0.0409602862
0,0.517091619,0.0775308113,0.0190546774
1,0.368406167,0.775737496,0.967704259
1,0.0656603428,0.914112,0.982765794
0,0.198945057,0.0546827024,0.00111682031
0,0.0262937276,0.0106118431,0.0858663212
0,0.299582233,0.0685556329,0.00616323071
0,0.00135494501,0.103599728,0.51073876
0,0.103696518,0.0417279928,0.456908265
0,0.252177976,0.0254995463,0.00375324111
0,0.229944235,0.0692220198,0.00537906349
0,0.107484844,0.0419213821,0.00114914661
0,0.0143961393,0.0334550492,0.134981102
0,0.13509703,0.0124929516,0.0425388762
0,0.0393191027,0.0284663684,0.000123826444
0,0.244048037,0.126479692,0.410653946
0,0.119929641,0.0412675455,0.000815023788
0,0.138226789,0.0115020476,0.00356928484
0,0.108632314,0.229120141,0.0177786294
0,0.0238434368,0.00872319261,0.022456056
1,0.140750911,0.895195717,0.949814946
0,0.0143894081,0.0531871479,0.00258983378
0,0.089901627,0.00453411628,0.0783892981
0,0.928597513,0.00343313601,0.0075282654
0,0.0819967191,0.140616649,0.000176488545
0,0.817187229,0.907320005,0.055371643
0,0.0534977977,0.567700578,0.0105665752
0,0.0344518798,0.00618466941,0.194553904
0,0.0502059901,0.1894697,0.340997782
0,0.125103718,0.0555335937,0.0127071445
0,0.0309105895,0.0485444717,0.0060172939
1,0.564546635,0.947640399,0.668955087
0,0.0775849223,0.0111297134,0.123330505
0,0.0759174426,0.00285495481,0.00118909341
0,0.21752004,0.030882934,0.301811587
0,0.396067183,0.096876437,0.0138296629
0,0.012389415,0.16310069,0.0502147051
0,0.177690402,0.0543281666,0.000287510984
0,0.0759934743,0.00807940853,0.197153859
0,0.288911106,0.00232948005,0.0469410119
0,0.0234839072,0.149487967,0.000166098361
0,0.164638457,0.0471379503,0.115194445
0,0.133482714,0.0336736732,0.00787267561
0,0.0213561853,0.586770056,0.0193655946
0,0.231934057,0.0314776869,0.000610160078
1,0.0646993957,0.139915289,0.553059523
1,0.112730012,0.892393686,0.979406231
0,0.200050913,0.0145558519,0.0268259025
0,0.260794289,0.00997371674,0.00136886616
0,0.0104503065,0.0532347971,0.000947488882
0,0.547571882,0.28677666,1.0001736e-05
0,0.185686931,0.00564659013,0.000960253659
0,0.0189464054,0.907984414,0.208143209
0,0.0152486154,0.713720388,0.0130739985
0,0.00777429444,0.0111536342,0.0345573486
0,0.209708705,0.0942558189,0.00117971004
0,0.0481177297,0.20414949,0.299532337
0,0.685352079,0.00374473847,0.000365021961
0,0.0184818962,0.00614895813,0.00316215723
0,0.0580384176,0.0502390197,0.000783347381
0,0.198962236,0.045251455,0.000967609418
0,0.206770256,0.0542827284,0.004167562
0,0.00745626802,0.38762666,0.0138023341
0,0.0390349649,0.0261827094,0.527861426
0,0.00066154741,0.0163716043,0.0373261032
0,0.0322732263,0.0952262978,0.0249227002
0,0.0476616947,0.00255148818,0.0214368354
0,0.0729283526,0.753008831,0.010192832
0,0.37446151,0.0561025321,0.0233280811
0,0.173321925,0.0479969272,0.00183288899
0,0.00950565689,0.00511010892,0.000196804097
0,0.200777185,0.433414024,0.0602368149
0,0.365910126,0.0160218464,0.0415751953
0,0.0302351707,0.0284305884,0.0171200607
0,0.020686391,0.858102736,0.0019282471
0,0.0740288093,0.0620195211,0.0883520329
0,0.286534346,0.158654771,0.0377479446
0,0.201480004,0.62950932,0.128645096
0,0.56516387,0.0796434421,0.000196755818
0,0.0901781457,0.0210963887,0.000522215807
0,0.0595654615,0.0640264828,0.0608589134
0,0.542004808,0.00177245741,0.842205957
0,0.0132824389,0.00763841861,0.000785046292
0,0.0142469467,0.0685478247,0.0307483331
0,0.0537407795,0.011750869,4.18928211e-05
0,0.0223881106,0.0972046019,0.0021911942
0,0.00227609149,0.906493371,0.317982608
0,0.134580754,0.0181910886,0.000585666907
0,0.14807641,0.816335236,0.000905243072
0,0.0107515182,0.0771666566,0.397616814
0,0.0913372796,0.0844636038,0.000128822556
0,0.0399760273,0.0376439614,0.0124830163
0,0.0982166535,0.172038499,0.000572469152
0,0.00953366815,0.0691513972,3.07348087e-05
1,0.315862495,0.619853858,0.115769213
1,0.174863294,0.849777332,0.938812206
0,0.00316641305,0.0244039435,0.0122196492
0,0.0185679638,0.203409023,0.00657066597
0,0.0615140538,0.0993694453,0.00443357195
0,0.0340028952,0.0805204572,0.0466699169
0,0.147760552,0.278123916,0.0184118864
0,0.0846692914,0.0267422348,0.000630199278
0,0.0991936543,0.0193763937,0.431673365
0,0.0234876497,0.00901067006,0.737003038
0,0.108985155,0.0020510692,0.00100860777
0,0.0625427445,0.30206351,0.145216909
0,0.0162734796,0.022963242,3.9910141e-05
0,0.0205378831,0.00250041709,0.0536811253
0,0.900264221,0.325400229,0.000752582724
0,0.0474037666,0.0604303401,0.000301167061
0,0.229883428,3.97190337e-05,0.00946353463
0,0.0128644487,0.00523498268,0.00305378312
0,0.0634327887,0.123815516,0.229663776
0,0.0741235633,0.0204368952,0.634141438
0,0.00351050132,0.0991977307,0.0818793616
0,0.0235296058,0.46672395,0.00108371146
0,0.146504904,0.00564555107,0.144212037
0,0.00604775645,0.255383651,0.677379313
0,0.0461540519,0.023765798,0.0610610917
1,0.110763851,0.0105193481,0.244165959
0,0.0235818232,0.209452842,0.0448274298
0,0.00654507021,0.00125394715,0.00266766214
0,0.0680757469,0.00165403833,0.000535887578
0,0.0434193179,0.0698940363,0.000980702186
0,0.00237734094,0.338899491,0.00301453114
0,0.00674846796,0.0679816571,0.00104991205
0,0.0570101932,0.0300061176,0.312717207
0,0.0631731822,0.137496382,0.00476152445
0,0.016664761,0.000907358296,0.0746515163
0,0.196854078,0.009358133,0.0214437225
0,0.0117759173,0.0138989787,0.0205071265
0,0.00135344958,0.018813563,0.00108530408
0,0.0988267717,0.227507961,0.0559658974
0,0.261917638,0.44739522,0.00696905013
0,0.0296036526,0.0146644398,0.011260363
0,0.163070463,0.0386968789,0.000781328073
0,0.112058743,0.180370871,6.69859996e-05
0,0.087673204,0.100664484,0.00515833163
0,0.0214226081,0.0307598007,0.527211592
0,0.110868258,0.0731538294,0.0355248627
0,0.0765495459,0.0651693628,0.0341065418
0,0.25161208,0.0296722024,0.00012748082
0,0.0278037854,0.282763999,0.00141488712
0,0.135687129,0.00567491665,0.179159374
0,0.186983799,0.0408753786,0.000737969754
0,0.0499538009,0.00367273571,0.0417201924
0,0.00416463525,0.00757359799,0.0345820985
0,0.017289208,0.0476550485,0.00110768178
0,0.0647359104,5.17366846e-05,0.00088545318
0,0.00867816644,0.0185110377,0.217345953
0,0.169953578,0.0681400549,0.00473626286
0,0.00230594513,0.0363936618,0.0386953717
0,0.0251460363,0.144099475,0.193335676
1,0.227695217,0.931800694,0.114707421
0,0.195118132,0.0267165363,0.0149954451
0,0.0471127362,0.00786562627,0.061842313
0,0.0216182144,0.343004805,0.379576203
0,0.28589313,0.000171997692,0.0842671455
0,0.0926011179,0.0180284436,0.202996164
0,0.794102386,0.0459150152,0.0293000184
0,0.0889357239,0.19532738,0.00112282986
1,0.166081557,0.771057612,0.965841573
0,0.0753900773,0.151736143,0.00267770074
0,0.292055579,0.116955599,0.122748464
0,0.135968137,0.000301848708,0.000679171081
0,0.123727996,0.097928625,0.0115086993
0,0.205633884,0.329331244,0.00032126882
1,0.0739039834,0.977559196,0.98873369
0,0.162790264,0.275880334,0.00543110747
0,0.111350146,0.175941193,0.110029886
0,0.0669931493,0.103354848,0.0810354117
0,0.15172083,0.00242343387,0.0676226769
0,0.117437382,0.0657826784,0.0174604977
0,0.17879889,0.0296503385,0.0898999917
0,0.0556426593,0.00700511772,0.00355263805
0,0.0144629076,0.0881997658,0.324238542
0,0.304256762,0.0877399745,0.0100974856
0,0.0118697353,0.180329805,0.00031595722
1,0.288503151,0.0590708736,0.72495265
0,0.35117135,0.152741169,0.00562267184
0,0.154410146,0.00398368393,0.00580874784
0,0.470483557,0.0770224757,0.151721453
0,0.146805407,0.379768728,0.000366605244
0,0.123310417,0.00759537925,0.00161032641
0,0.0155285088,0.126728158,0.00533512512
0,0.165434438,0.0201161653,0.075628843
0,0.0868242254,0.228281485,0.0565640898
0,0.327597567,0.00390651575,0.00913321805
0,0.0904528111,0.0481081363,0.0213547664
0,0.0314286103,0.0287810383,0.543147523
0,0.0686302724,0.00952670167,0.0320114133
1,0.110816776,0.0818678533,0.991962387
0,0.0171641605,0.028204736,0.000336707114
1,0.301298797,0.859465025,0.819698804
0,0.146584291,0.00401315991,0.000807462649
0,0.0925753095,0.603849512,0.0266383864
0,0.323106804,0.0499929278,0.000601519971
0,0.214864648,0.0618160641,0.000918366164
0,0.213186358,0.0339504436,0.0964249736
0,0.0324692333,0.234630134,0.00180722033
0,0.227735085,0.21935066,0.0108497027
0,0.0718987142,0.00694241503,0.16457185
0,0.0166841429,0.213517528,0.000775528707
1,0.803568009,0.105723806,0.0927466928
1,0.83981234,0.152340315,0.822465196
0,0.0610192671,0.00343403426,0.0015876737
1,0.117610554,0.762867023,0.865294315
0,0.389103851,0.00385114633,0.365042022
0,0.0415585635,0.00112465393,0.0107959728
0,0.42187385,0.0182791868,0.00379839182
0,0.0795460089,0.0238204758,0.00142744969
0,0.0102183299,0.0307242109,0.0479839152
0,0.030676382,0.00664062335,0.00881996468
0,0.249032403,0.0591697214,0.0300599286
0,0.0116842668,0.00339292115,0.0259256027
0,0.0181163601,0.00115765465,0.000492335501
0,0.721285076,0.157896837,0.000790505421
0,0.0743958227,0.0118931036,0.00120541379
0,0.0978293575,0.00101213214,0.21111087
1,0.0748295047,0.665358004,0.991460504
0,0.127149109,0.0036570991,0.0255796896
0,0.000418128325,0.00734540967,0.138529945
1,0.0165277902,0.471921978,0.0172413723
0,0.151841389,0.0307598494,0.00342715518
0,0.132121385,0.490873044,0.0336286922
0,0.003376348,0.00185843821,6.19531656e-05
0,0.124252481,0.269327774,0.00463680063
0,0.0245570025,0.0755727572,0.0839824777
0,0.0859855974,0.0131752193,0.524179673
0,0.0464541386,0.0103809472,0.48696263
0,0.0150410988,0.183261347,0.00261304509
0,0.0190463292,0.0202804395,0.00244828913
0,0.115519532,0.0936014899,0.0116409353
0,0.0274823255,0.0245856605,1.40096063e-05
0,0.00730265269,0.0184403876,0.0378484042
0,0.53125851,0.0622805982,0.0412248222
1,0.433332899,0.429505493,0.186597769
0,0.365278039,0.064500868,3.55693224e-05
0,0.11027844,6.19428957e-05,1.9536228e-06
0,0.0135350372,0.00284610655,0.00458018895
0,0.0727378696,0.188715356,0.0398542762
0,0.373052885,0.180416277,0.0031351604
0,0.011802876,0.239319579,0.0480854684
0,0.0846728665,0.0254178622,0.212389957
0,0.393610576,0.0595050845,0.196289419
0,0.0640659064,0.0642929104,0.00915312819
1,0.0360018361,0.785437477,0.991769785
0,0.152124813,0.380774162,0.00143053429
0,0.254338527,0.265697114,0.0317697873
0,0.112776814,0.146483378,0.573792847
0,0.15269334,0.221519739,0.00118254279
0,0.00926345351,0.0407905624,0.00134291414
0,0.241310973,0.00355894971,0.0021560565
0,0.287136057,0.0114852192,0.000922835203
0,0.00148220894,0.0588661242,0.00227646204
0,0.00661332342,0.0211797546,0.00271564147
0,0.0143146149,0.0176955713,0.000629179641
0,0.339574514,0.00380716366,0.0121685878
1,0.159569063,0.316804145,0.495670707
0,0.0294442731,0.0487543069,0.0305499323
0,0.00553964272,0.0666013393,0.00981406804
0,0.317065918,0.0191558203,0.0873068532
0,0.0569790444,0.00316289612,0.971396889
0,0.0129208487,0.14827137,0.0020983189
0,0.541689853,0.00857242633,0.00270156473
0,0.0567047208,0.254405177,3.99387574e-05
0,0.298456154,0.00495411532,0.00101352989
0,0.138980109,0.00903788862,0.0204769735
1,0.477771701,0.835292716,0.457910367
0,0.0411964276,0.000460114493,0.000732499093
0,0.53871493,0.0971976119,0.00737361275
0,0.255031772,0.00178452658,0.025733696
1,0.344299108,0.835835166,0.875876193
0,0.0181739032,0.151306814,0.0022010395
0,0.062508526,0.358167067,0.08070846
1,0.335684997,0.957639683,0.997264157
0,0.0719738576,0.0468234739,0.0137012968
0,0.102301511,0.0427825573,0.0643568871
0,0.022153778,0.000170943382,0.000439221027
0,0.0174623771,0.0810054704,0.00621083371
0,0.281887189,0.172431653,0.0167176157
0,0.0513867315,0.019511298,0.2660291
1,0.199694435,0.0508148639,0.794120809
1,0.973132002,0.245232406,0.760294446
0,0.093180134,0.0574256743,0.00082436769
0,0.0554405548,0.000291107859,6.13658768e-05
0,0.230369343,0.000196074598,0.00494869722
1,0.911711159,0.450280257,0.14141946
0,0.0277145676,0.0179069954,0.00216226847
0,0.0747312782,0.0130763864,0.705423828
0,0.46165641,0.459780342,0.00857529553
0,0.0999544414,0.0900295439,0.0284068004
0,0.244643805,0.0560891261,0.00695873848
0,0.0535321788,0.00306488556,0.236026612
0,0.0372880674,0.059860409,0.0112356065
0,0.157871366,0.0688015109,0.286201796
1,0.0724805616,0.737793396,0.587324853
0,0.0761513395,0.127559233,4.57741443e-05
0,0.098690337,0.00213936854,0.146837187
0,0.063338814,0.00830465208,0.00227311065
0,0.101133495,0.00990845239,1.35508585e-06
0,0.377879881,0.00216352086,0.526878702
0,0.825372865,0.188257667,0.000416395359
0,0.135803523,0.0670042109,0.00815125061
0,0.746374898,0.0309594669,0.00224440626
0,0.0717314454,0.086191789,0.00357936209
0,0.0137058936,0.0137357066,0.00299444621
0,0.0253025226,0.0151870513,0.000643615377
0,0.193656473,0.0305443616,0.0725428608
0,0.313072751,0.00111133473,0.000213180116
0,0.160864797,0.213190005,0.000728352409
0,0.0138487909,0.0100846843,0.000858103051
0,0.0430279547,0.338045623,0.301232149
0,0.00401415847,0.000299576926,0.148055136
0,0.0206535309,0.17919612,0.0020477273
0,0.0183300579,0.0336419442,3.87224253e-05
0,0.191378851,0.049636836,0.000591221584
0,0.407091256,0.533680209,0.0067920548
0,0.285285614,0.0708427306,0.00646431325
0,0.529997471,0.0102466562,0.00199666146
0,0.290198476,0.0730147477,0.0172892156
0,0.0138298597,0.860482047,0.323206711
0,0.122973321,0.00482164542,0.00607682076
0,0.0367762996,0.00440239325,0.000707326502
0,0.39773853,0.0344044692,0.000177731234
1,0.336919731,0.751322346,0.978845497
0,0.545573717,0.0209447333,0.619155621
0,0.00829892504,0.563950798,0.0001664161
0,0.109001133,0.0202394896,0.000186096452
0,0.350485,0.0281193009,0.00380045704
0,0.0791486615,0.0234816884,0.747387605
1,0.262892917,0.910347862,0.371019535
0,0.109064428,0.0941661364,0.22600403
0,0.0519888677,0.00102858591,0.00503274237
0,0.337717345,0.00223349367,0.0988050638
1,0.0509781782,0.242259988,0.46179063
0,0.0334979752,0.0673817605,0.0137793582
0,0.0682032798,0.0156336322,0.0318489144
1,0.106934832,0.0698565976,0.717357984
0,0.0648313313,0.0518254486,0.00855275337
0,0.0924152168,0.00115016711,0.00490574878
0,0.0585635324,0.0570793221,0.00359576855
0,0.178090489,0.361540827,0.0382702028
0,0.42401469,0.524262471,0.000950118492
0,0.285526058,0.00345617259,0.00131649901
0,0.111978385,0.0219220121,0.798885045
0,0.527117658,0.0442429941,0.00910980654
0,0.0044401377,0.050850526,0.0540730799
0,0.016869911,0.00742454832,0.00126986546
0,0.387778973,0.0126898146,0.059527562
0,0.0187068653,0.0156126186,0.01116767
0,0.00234134243,0.0893126536,0.0246798515
0,0.00596925733,0.275376133,0.00363076683
0,0.147481692,0.0522748846,0.000300303644
0,0.0109250224,0.00650455042,9.52955597e-05
0,0.354888984,0.00879800704,0.0647352616
0,0.130714747,0.0768448719,0.0134358039
0,0.0125580751,0.502837378,0.00956689323
0,0.0644967343,0.151846023,0.0260921779
0,0.0435283109,0.0347338876,0.000154772522
0,0.293172999,0.000335578136,0.0461284
0,0.0391020478,0.089773209,0.000105919722
0,0.476288513,0.00284744762,0.00503982179
0,0.19752183,0.0179081566,0.0129309714
0,0.113570108,0.0175158476,0.000504645427
0,0.288060431,0.0950849163,0.00609569084
1,0.242532437,0.708104831,0.583663458
0,0.0687876029,0.00444888507,0.187828039
0,0.266748849,0.70504726,0.00756631555
0,0.626791632,0.254792133,0.00196267236
0,0.157378077,0.0365257187,7.7993765e-05
0,0.0981016027,0.126353388,0.0784099715
0,0.0361085473,0.0128632785,0.0615098277
0,0.0397598426,0.440572749,0.0315955529
0,0.171337915,0.0011692236,4.04847865e-05
0,0.213210993,0.0124550091,0.101627054
0,0.103184648,0.00259848432,0.00719858408
1,0.247956284,0.116058497,0.97553321
0,0.0897016648,0.0098575291,7.11680486e-05
0,0.546516002,0.415266603,4.66551267e-06
1,0.0754820239,0.832970478,0.990112265
1,0.396382887,0.0708920889,0.557602676
0,0.220541414,0.0220914036,0.0125242845
0,0.0693888656,0.217575587,0.0550936179
0,0.251017915,0.00465138089,0.0190026837
1,0.58236496,0.237852709,0.511748696
0,0.0117266333,0.723605768,0.0626834219
0,0.759808814,0.00442757156,0.0185742519
0,0.0438028857,0.0672525564,0.137847587
0,0.191512043,0.121885329,2.24588857e-05
0,0.0377492262,0.275498098,0.00137550233
0,0.486150164,0.133086966,4.31167566e-05
0,0.0887085777,0.0625754794,0.000621572644
0,0.0310195748,0.0519091351,0.307445241
0,0.250012142,0.00519717344,0.00139618432
0,0.0317285093,0.111460769,0.0148356424
0,0.312625621,0.448988443,7.59868427e-05
0,0.203991189,0.0152130577,0.00720562765
0,0.0195235721,0.0326908137,0.00163681798
0,0.0779625698,0.454045535,0.000358166103
1,0.0141914199,0.282430158,0.864166234
0,0.255007159,0.00773128888,0.018840532
0,0.63511034,0.0991022963,0.00752834032
0,0.078068606,0.020618923,0.000773965714
0,0.685108091,0.108475232,0.00220296568
0,0.0140878081,0.705963614,0.0048459402
0,0.0862315683,0.108086316,0.00942800717
0,0.0105745161,0.0998398297,0.358891186
1,0.361957796,0.677672117,0.837014727
0,0.114521373,0.00854817604,0.0651998083
0,0.187677666,0.0267123947,0.000411299534
0,0.143223156,0.158177414,2.54437257e-05
0,0.590254654,0.160132669,0.0450260275
0,0.0634055683,0.130531424,0.0372575224
1,0.184170365,0.729447828,0.916975476
0,0.0110962662,0.00142106956,0.104116879
0,0.0536613013,0.4412973,0.443250233
0,0.0169993468,0.0132970842,0.0225403065
0,0.103972187,0.00138774951,0.00541070011
0,0.0305279345,0.10126709,0.543671559
0,0.250642004,0.0813266462,0.00047964064
0,0.0361269893,0.0129140392,0.00118949108
0,0.127890908,0.727381485,0.0253805066
0,0.120580118,0.574703361,0.00860416715
0,0.0868792164,0.0235595178,0.00132528396
0,0.0312516557,0.311582456,0.00313670949
0,0.160486377,0.0266886187,0.137486039
0,0.106560063,0.0263454753,0.00119892722
0,0.0457043172,0.0160781644,3.30765183e-05
0,0.0139628844,0.000610061959,0.0051693107
0,0.633568277,0.114674035,0.0725241052
0,0.0207207842,0.500596592,0.0042424481
0,0.00612807493,0.190670051,0.0468933797
0,0.0629126059,0.000347339798,0.00606541182
0,0.00407534268,0.00431196081,1.45830887e-05
1,0.0275717425,0.805645835,0.818619258
0,0.220052193,0.0260339013,0.0054918277
0,0.211276588,0.0123796341,0.0247087574
0,0.0257029714,0.00330889539,0.272858322
0,0.260952576,0.00621365724,0.0441971435
1,0.0161259395,0.71709778,0.0433970765
0,0.029724608,0.0283811846,0.0501400649
0,0.159951723,0.00162306992,0.000351366546
0,0.900150798,0.0223375701,0.000612338006
0,0.0264316152,0.434955135,0.00101790735
"""]
if __name__ == "__main__":
    main()
