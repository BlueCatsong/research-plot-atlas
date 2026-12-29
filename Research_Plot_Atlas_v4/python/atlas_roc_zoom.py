"""低误报区 ROC 放大图  /  Low-FPR ROC detail   ·   roc_zoom
突出低误报区内三种模型的表现
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_roc_zoom.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   coral   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   wash   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   balance   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
参考入口  https://matplotlib.org/stable/gallery/subplots_axes_and_figures/zoom_inset_axes.html  ·  https://www.mathworks.com/help/matlab/ref/axes.html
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
        "seed": 1122132225,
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
        "seed": 1542140091,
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
        "seed": 753664045,
    },
]
KEY = "roc_zoom"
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
1,0.708186505,0.644676802,0.585931311
1,0.222084191,0.650286501,0.734603391
0,0.286907462,0.128128935,0.594360566
0,0.547927799,0.187388045,0.18219419
1,0.349739292,0.916201488,0.99518358
1,0.596312448,0.969812635,0.99221507
1,0.623584839,0.699312325,0.977098131
0,0.501446748,0.270963822,0.171668371
1,0.702125621,0.811299767,0.996046814
0,0.0827024507,0.0195254733,0.0105075358
1,0.854927107,0.988868841,0.995382433
0,0.251194946,0.0305360647,0.736729009
0,0.494097224,0.00525234674,0.0400112796
1,0.845715881,0.92188655,0.805995531
0,0.823101372,0.887188383,0.169268543
1,0.222557257,0.594950167,0.961844882
0,0.534248698,0.020745909,0.00198156495
0,0.432912797,0.835857033,0.0164697762
1,0.299599918,0.993763535,0.999731678
1,0.384890757,0.617654864,0.798921794
1,0.851827438,0.572566447,0.999340636
0,0.324886127,0.191952091,0.216497218
0,0.290451973,0.176685207,0.0635769958
0,0.24529709,0.732386282,0.000822420728
0,0.334981391,0.0509686931,0.0447321816
1,0.297553026,0.755008354,0.996941146
0,0.419917363,0.012312425,0.0986219696
1,0.760259161,0.989156124,0.996209532
1,0.353126713,0.531723122,0.299469461
1,0.872813369,0.995226154,0.988218247
0,0.119972015,0.0223673999,0.100366103
0,0.318855125,0.574971194,0.71313778
1,0.582257665,0.976201529,0.273911256
0,0.286405423,0.0154665514,0.043677067
1,0.812998324,0.930983901,0.647169704
0,0.165864706,0.631805989,0.110849727
1,0.710581723,0.973284641,0.762521262
1,0.672991824,0.72341229,0.0668361821
0,0.143226752,0.168114522,0.650987647
1,0.911683326,0.698875144,0.935164876
1,0.809694839,0.865095451,0.996732858
0,0.317127789,0.0502367947,0.0427322337
0,0.529992425,0.0203623837,0.115643643
0,0.80168867,0.224536396,0.449572523
0,0.667094519,0.0365100172,0.0305038538
0,0.319350141,0.477261131,0.179604313
1,0.896141537,0.860208692,0.701921092
0,0.203590364,0.0101272021,0.00400266973
0,0.541272868,0.0617941582,0.00821955602
1,0.586540646,0.855397601,0.763814537
1,0.721023623,0.843078819,0.982953148
0,0.813839681,0.0228196198,0.00530461562
0,0.37854418,0.281615955,0.0211200819
0,0.257418552,0.553653447,0.102774882
1,0.90641276,0.973666168,0.993782191
0,0.388121603,0.324778423,0.00408394877
1,0.910273261,0.897524718,0.985071212
0,0.273610165,0.738628597,0.0524795989
0,0.308643417,0.0832721947,0.459564872
0,0.693630415,0.614315971,0.363344838
1,0.702811213,0.995458788,0.898881504
1,0.765965999,0.834039894,0.999874452
1,0.764771873,0.941377846,0.710865537
0,0.173294858,0.00856994918,0.124446506
1,0.580568532,0.570230677,0.954666689
0,0.259308311,0.542094416,0.00289510053
0,0.186109589,0.313905185,0.00362935112
1,0.917916101,0.818058425,0.926145822
1,0.480255444,0.385789336,0.986191874
1,0.956219248,0.987932107,0.999656191
1,0.448236612,0.94962403,0.874007388
1,0.596236425,0.0997797517,0.873425822
0,0.78067571,0.265942014,0.0029840707
0,0.189063524,0.00264617342,0.196113778
1,0.184723743,0.688834399,0.989980912
1,0.312977828,0.489363806,0.908954839
1,0.4699456,0.973471749,0.999788288
1,0.465806207,0.357979521,0.969424319
0,0.795285138,0.0486920728,0.304470126
1,0.717335797,0.857871749,0.630121291
0,0.611380714,0.336010629,0.0609498998
1,0.851420052,0.990064398,0.998091319
0,0.0483410363,0.312646372,0.770747996
0,0.146556766,0.419004047,0.0250138179
0,0.30964871,0.00836859101,0.193973891
0,0.892221749,0.521857881,0.0595680402
1,0.597215446,0.64725457,0.83123178
1,0.721849042,0.84649349,0.0687290369
1,0.576787332,0.66853179,0.288754109
1,0.814098412,0.684691569,0.991956548
0,0.746810301,0.110804445,0.313615232
1,0.212551839,0.969235112,0.930908955
0,0.149126548,0.62830198,0.242275964
0,0.348237657,0.6950024,0.545750559
0,0.692545944,0.716992794,0.0787573069
1,0.81557139,0.99685769,0.217341567
0,0.522314198,0.244780086,0.00289979116
1,0.622408418,0.906963058,0.57138105
0,0.179935764,0.125144728,0.866183781
0,0.0790910986,0.0730604436,0.252938117
1,0.225433248,0.917427861,0.839687331
0,0.633470403,0.0798439004,0.134256548
1,0.78243021,0.729262325,0.981025788
0,0.260566483,0.226296207,0.00190517268
1,0.642606335,0.683603828,0.992648277
1,0.888578584,0.353950938,0.879752493
1,0.207661208,0.293580323,0.740324798
0,0.157829193,0.139415726,0.151287167
0,0.594970538,0.171956627,0.00247434969
1,0.679656806,0.939924293,0.942383149
0,0.0235723114,0.703476335,0.0182027471
1,0.949827807,0.27497244,0.587858341
1,0.407271842,0.933525334,0.996525351
0,0.209497814,0.0404555246,0.139772328
1,0.656000814,0.752226938,0.969265839
0,0.156895443,0.380053378,0.00516495544
0,0.572708515,0.0375890763,0.0296429998
1,0.94097407,0.832742069,0.95816823
1,0.891040284,0.979680466,0.17220463
0,0.0487628302,0.0812153597,0.00174301467
0,0.55882615,0.110566448,0.0299788494
1,0.74060265,0.801350484,0.256142547
0,0.12042089,0.138807587,0.397326366
0,0.508149662,0.418800738,0.00570721318
0,0.345396641,0.243935544,0.00199567388
1,0.53729234,0.994112727,0.969519874
0,0.430588649,0.36319489,0.0680296474
1,0.722516161,0.851305999,0.743514041
0,0.259838778,0.240352915,0.412386169
0,0.485715959,0.384333933,0.1163796
1,0.537054077,0.99914612,0.970561121
1,0.226767212,0.891879409,0.978458467
1,0.935946496,0.91406883,0.987656684
0,0.325735549,0.0849136809,0.789215241
0,0.040916788,0.155880863,0.000802861598
1,0.608445243,0.855575693,0.964684848
0,0.596006639,0.316826337,0.0686088087
1,0.890699431,0.994327959,0.838614403
0,0.826447807,0.700831939,0.515470917
1,0.934332675,0.252265738,0.88846273
0,0.315760575,0.130575597,0.0261552639
1,0.822636798,0.988670636,0.968981826
1,0.830230981,0.763948247,0.73057423
1,0.511066101,0.209345616,0.956481718
1,0.671024099,0.807644455,0.704331759
1,0.630738167,0.535559694,0.918250298
1,0.849592812,0.274159291,0.999117102
1,0.873955788,0.946275151,0.944436958
1,0.671633639,0.938970955,0.939185675
1,0.837545897,0.77681636,0.986464832
1,0.796186981,0.686617708,0.535750776
0,0.44010331,0.0973981202,0.00954218739
1,0.488821548,0.632669326,0.998449467
1,0.572002989,0.958914523,0.974442813
1,0.85474109,0.570741218,0.471371145
0,0.0983480317,0.447349361,0.0184770743
0,0.401957508,0.448576533,0.135422008
1,0.252582912,0.938254054,0.948184759
0,0.643529641,0.308812054,0.575602676
1,0.613355784,0.945006873,0.581141833
1,0.40015674,0.714388328,0.919674285
0,0.244016144,0.354792979,0.803434724
1,0.639894117,0.0455425136,0.998825184
0,0.341564707,0.480765601,0.0230311514
1,0.919691941,0.779893296,0.997515133
0,0.0514249044,0.514915982,0.00202403679
1,0.777732806,0.213598214,0.98268763
0,0.390457224,0.00576053843,0.0403999427
0,0.30065611,0.32322206,0.145784321
0,0.070191731,0.0686535936,0.00726672752
1,0.648556383,0.990593024,0.975905968
1,0.683878705,0.918941518,0.837872286
0,0.757559995,0.616482295,0.0116643225
1,0.713393399,0.956400883,0.972365597
1,0.6478469,0.936107895,0.986729645
0,0.0946163835,0.391765099,0.0795228844
1,0.667990152,0.652559564,0.984810249
0,0.234602404,0.0844751377,0.0790449074
0,0.210164749,0.218509663,0.0292508089
0,0.258170309,0.00221644733,0.00356278499
0,0.372135068,0.0807078275,0.06892999
0,0.863719819,0.0323474621,0.0202360161
1,0.422338918,0.938712662,0.558892995
1,0.548357854,0.919190395,0.962967773
1,0.646179239,0.815198537,0.842650732
1,0.745825842,0.854779077,0.852318449
1,0.498954246,0.658172614,0.988308968
0,0.18964145,0.0353381737,0.00633435707
1,0.86307804,0.883092933,0.998565553
1,0.418464124,0.933930829,0.992314706
0,0.536216869,0.0179691976,0.0310691873
0,0.885106999,0.0916156538,0.00422929499
1,0.406908289,0.963593522,0.568648411
0,0.468980714,0.0529112724,0.950242549
1,0.420994003,0.111421323,0.869476748
1,0.601795191,0.867918227,0.206196157
1,0.864952449,0.972932103,0.984715736
0,0.0601177194,0.0290345927,0.356555367
1,0.312732609,0.111346499,0.930908814
0,0.393610159,0.00305181622,0.00370978155
1,0.84413909,0.810822924,0.996870589
0,0.423545533,0.143565736,0.00878676036
0,0.4908775,0.0311036439,0.0800898511
0,0.109892935,0.0903918024,0.0152339608
1,0.897236832,0.878027477,0.971159203
1,0.47087611,0.982643069,0.9976752
1,0.884121102,0.170503709,0.984890849
1,0.955897854,0.384858715,0.913795589
1,0.537797207,0.953139757,0.85446378
1,0.154161594,0.736605452,0.841510623
1,0.945720473,0.762269124,0.997871302
0,0.131538177,0.0839979216,0.163230075
0,0.150662118,0.0121046437,0.000266816749
1,0.667604969,0.980395319,0.886589977
0,0.673286696,0.238149022,0.0755839316
0,0.154394423,0.395101695,0.000926581226
1,0.399281992,0.779265542,0.917356974
1,0.738583153,0.678074201,0.972215055
1,0.667170916,0.881910727,0.938955912
0,0.19020206,0.05005886,0.0155309428
0,0.065623328,0.174885387,0.293542448
1,0.364283361,0.942714204,0.789805035
0,0.163442033,0.102436114,0.0583025954
0,0.393194315,0.10758844,0.00230412753
0,0.058740347,0.049441466,0.250683842
0,0.653384237,0.340812007,0.0513711824
0,0.289028049,0.0243636407,0.267309745
1,0.945707652,0.734894833,0.998718682
0,0.193458945,0.12161656,0.422784867
0,0.34924292,0.290753495,0.0122982492
1,0.595930459,0.835574796,0.869168196
0,0.429090662,0.419481374,0.265747431
1,0.401372623,0.822650582,0.857273987
0,0.503532963,0.0486615849,0.31176926
1,0.983321639,0.96786861,0.863020196
0,0.715355797,0.306247798,0.609049929
0,0.90349782,0.028738875,0.0110392337
0,0.7748619,0.0381091864,0.0233020847
1,0.955389519,0.974730672,0.944545557
0,0.362850083,0.453708099,0.211587348
0,0.492160439,0.0296574243,0.0962313338
1,0.213849593,0.379825257,0.994914373
0,0.547847009,0.157679901,0.622286192
0,0.0778051268,0.499845473,0.0146351021
0,0.109278197,0.14714511,0.0979486591
1,0.462902506,0.850912254,0.802378531
1,0.231399969,0.123716068,0.727259898
1,0.74554514,0.973694424,0.997592949
1,0.0700140272,0.899055703,0.97865964
1,0.642317326,0.840900948,0.986490105
1,0.555037725,0.884461692,0.971367846
0,0.226601291,0.0405855029,0.000954934975
1,0.464489663,0.216516372,0.993821621
0,0.252663919,0.0619764762,0.00159682252
0,0.29355141,0.0386046417,0.810261792
1,0.76519419,0.749073508,0.97192696
0,0.784851893,0.45840554,0.00969963214
0,0.392969879,0.181268429,0.145288724
1,0.777329144,0.661019011,0.721298393
0,0.507737246,0.0280847693,0.680026911
0,0.398709409,0.0505769603,0.00290896508
1,0.472409186,0.315936492,0.89746009
1,0.830844525,0.581563969,0.92397154
0,0.376753183,0.33792703,0.392997899
0,0.641117127,0.00845748853,0.0387820875
0,0.130810712,0.0184147704,0.466394679
0,0.123037143,0.329841931,0.0702184967
1,0.445886119,0.0980170525,0.952379299
0,0.132863423,0.0598504379,0.0498617792
1,0.630481853,0.166310234,0.99911166
1,0.480773463,0.992091745,0.788149931
0,0.351155185,0.0188339475,0.516804366
0,0.0542887009,0.176075136,0.520562613
0,0.33044139,0.0104542379,0.0211433147
1,0.748393174,0.957855462,0.814004671
1,0.140657827,0.764326886,0.965040557
1,0.698069537,0.917660496,0.730739456
1,0.660828133,0.802157155,0.98266398
1,0.664544363,0.943169518,0.645806326
0,0.232392014,0.139716219,0.412422662
1,0.277845491,0.977852316,0.361948007
0,0.434779041,0.0221137371,0.138904549
0,0.402471355,0.500709583,0.289950062
1,0.124171159,0.475445405,0.980673524
1,0.496206721,0.998527682,0.997546047
1,0.914566533,0.973437887,0.961538337
0,0.283821624,0.0623268618,0.0142896862
0,0.391409396,0.843836885,0.50576871
1,0.853274085,0.984141171,0.960565235
1,0.695008774,0.770222034,0.156474025
1,0.40868532,0.98827665,0.930617519
1,0.755218608,0.811502071,0.922366531
0,0.103156489,0.0516432784,0.0437328229
1,0.815930735,0.966951787,0.992967172
0,0.0694962987,0.516188156,0.0823613637
1,0.84373814,0.972353071,0.907637576
1,0.586183293,0.571867071,0.997111837
1,0.473895574,0.997179696,0.997690801
0,0.207335098,0.110937519,0.0139311971
1,0.63367377,0.882236002,0.891433275
0,0.637198622,0.376050017,0.458757478
1,0.560744834,0.759011218,0.645093079
1,0.274110667,0.970443099,0.773959209
0,0.718342512,0.201032962,0.0966758965
1,0.489314294,0.694407608,0.696122181
1,0.873808992,0.865972166,0.955826657
0,0.219405149,0.165988244,0.0348922856
0,0.189263144,0.479022329,0.0273028684
0,0.219342643,0.0222324522,0.000267423834
0,0.226880213,0.508714432,0.0449248416
1,0.35621187,0.855725571,0.989576385
1,0.440878698,0.992638582,0.843135822
1,0.269027793,0.881841673,0.699608201
0,0.363859629,0.0263640279,0.122444023
1,0.659826141,0.418074052,0.796138947
1,0.821605582,0.94007097,0.999288061
0,0.0275692972,0.184010898,0.216503307
1,0.513717767,0.87678088,0.895525487
0,0.25600091,0.43302839,0.00445334407
1,0.714964208,0.170087237,0.966896626
1,0.923830234,0.425327646,0.981545981
0,0.316723084,0.266484502,0.0207309885
1,0.890161115,0.634654584,0.997437679
1,0.518275166,0.60094244,0.883023013
0,0.0665864124,0.7211187,0.0226073784
0,0.645013028,0.0398221147,0.894037723
0,0.0754193457,0.61389766,0.252501379
0,0.0404612266,0.628290517,0.0252805234
0,0.216653554,0.0047642178,0.0342805535
0,0.905880322,0.52538046,0.0028551215
0,0.343041989,0.785743743,0.00332976639
0,0.476636574,0.203311779,0.0176748404
0,0.203205812,0.272026589,0.000180349254
1,0.811972203,0.966413317,0.441727932
0,0.544045635,0.146417723,0.0246137673
1,0.215409843,0.96443324,0.285327801
1,0.659962553,0.462412623,0.722067283
1,0.195833273,0.934103647,0.932270383
0,0.713784303,0.0446862916,0.705226272
1,0.53395194,0.950900674,0.930269918
0,0.677229677,0.0710177598,0.00495732773
0,0.356801118,0.248206846,0.541910475
0,0.0514082585,0.210624398,0.426921685
0,0.194404359,0.00799083763,0.179275645
1,0.787643083,0.942889339,0.601965263
0,0.341123201,0.0349845097,0.00925987314
1,0.506219747,0.816769849,0.948506833
0,0.514633542,0.0158048013,0.00422469073
0,0.349037236,0.322794839,0.0730335115
0,0.308036277,0.180295485,0.234197114
1,0.576506053,0.72873721,0.99598186
1,0.658565956,0.837204656,0.999060959
1,0.509101829,0.998372164,0.469590521
0,0.359604744,0.119391103,0.157154317
0,0.775281108,0.296536837,0.00684877692
0,0.559775348,0.0457520943,0.00848534278
1,0.583497542,0.847574111,0.223090636
0,0.0642079048,0.679965624,0.0498320776
1,0.371619069,0.69446067,0.874352961
0,0.519835761,0.0413969433,0.00441547348
1,0.788597938,0.75120217,0.986524897
0,0.0706844563,0.631355381,0.145050389
0,0.230061996,0.785450535,0.0672762686
1,0.647329674,0.221309338,0.731210257
0,0.178171478,0.0836499761,0.000875205493
1,0.224678835,0.745400372,0.855761043
0,0.834163919,0.621152624,0.0182585578
0,0.0903761876,0.00318687775,0.34767591
0,0.763078329,0.00745765183,0.0670925857
0,0.840267489,0.0552374408,0.457007115
0,0.298720414,0.0534943812,0.94402852
1,0.948208927,0.910243549,0.995049861
1,0.685673914,0.99531434,0.978933766
1,0.715599092,0.0856979591,0.992881653
0,0.436991426,0.361647927,0.299779705
0,0.244574173,0.0525723791,0.0480996834
0,0.58080174,0.123731792,0.0894942821
0,0.573942717,0.0158543678,0.0181850691
0,0.442482359,0.0786258451,0.0843350209
1,0.191445141,0.509023984,0.942696843
0,0.370430639,0.283227539,0.0842769913
1,0.865476529,0.912010053,0.993791298
0,0.136627661,0.44439972,0.038736131
1,0.599456462,0.607360469,0.915468359
1,0.478533763,0.992481876,0.999886156
0,0.422618637,0.00589851574,0.286571812
1,0.39894245,0.874748688,0.97392691
0,0.226609512,0.234211571,0.817926666
1,0.191363702,0.962929203,0.91018414
1,0.0538222869,0.75482545,0.773561858
0,0.186643219,0.0163811917,0.00391865683
0,0.594925505,0.388921733,0.00842550668
0,0.524565326,0.103723623,0.234386752
1,0.190251689,0.679085044,0.98842521
1,0.188343308,0.503487202,0.438919792
0,0.971548259,0.161715191,0.586881763
1,0.673185182,0.914302213,0.998941142
0,0.131182175,0.104522096,0.0455389577
0,0.0745779984,0.0311466206,0.0429747513
1,0.850056117,0.958104438,0.839053814
1,0.125303304,0.734327718,0.884352436
0,0.395605513,0.187489657,0.000601701494
1,0.244511508,0.15706263,0.990499685
1,0.468955788,0.796501508,0.8425045
0,0.132936684,0.0598217927,0.0370718961
1,0.813548774,0.447273558,0.159104604
1,0.744699607,0.878944306,0.636837718
1,0.614295378,0.762944676,0.184053208
0,0.159905054,0.546482035,0.0682244719
0,0.65438505,0.022305275,0.0339282137
0,0.0780386,0.0609585842,0.192002293
0,0.762612943,0.469839154,0.0100267146
1,0.218082916,0.94638332,0.999667763
1,0.124147499,0.761036211,0.974097783
1,0.822904074,0.520215767,0.999060017
1,0.777278929,0.860062592,0.817428836
1,0.677361609,0.519697079,0.492169172
0,0.223538917,0.270493292,0.0557508889
0,0.519811001,0.033376154,0.318004631
1,0.605271918,0.929835774,0.974541581
1,0.85257176,0.940933868,0.959455587
1,0.813298941,0.477128135,0.990256491
1,0.58165511,0.979714425,0.944656997
0,0.642162083,0.667140075,0.0036314815
1,0.985037566,0.972188479,0.988631479
1,0.343884294,0.994474978,0.980967515
0,0.673398989,0.221311392,0.239149288
1,0.269598719,0.876173315,0.860280008
0,0.469961553,0.00381475337,0.0439457059
1,0.836024847,0.72300678,0.324809097
0,0.786424249,0.145904264,0.0212001712
0,0.861577924,0.330408991,0.000104693418
1,0.478923041,0.960443375,0.999526933
1,0.898331031,0.721857117,0.985687836
0,0.580546393,0.0880775072,0.00738080731
1,0.697838323,0.909471398,0.420375298
1,0.785482932,0.310265739,0.998203401
0,0.477905869,0.228960819,0.372260394
1,0.65718736,0.846049489,0.92646794
0,0.0325228943,0.016279272,0.0355400999
0,0.305876614,0.215773653,0.00831102367
0,0.461457157,0.0682966117,0.820915852
0,0.374165769,0.0297195313,0.000841629601
0,0.61640912,0.0140829541,0.867449774
1,0.963745744,0.454938749,0.989684871
0,0.762272793,0.0843718186,0.00585947603
1,0.534815955,0.951875115,0.988009715
0,0.800467657,0.418774365,0.000733633348
0,0.125612517,0.0134569025,0.105571238
0,0.806485975,0.652628161,0.110142489
0,0.0366275863,0.840088066,0.0107004918
0,0.234087943,0.0207544031,0.00118729085
1,0.450333415,0.967855703,0.841387019
1,0.540481605,0.909556268,0.488071126
0,0.302617634,0.010139883,0.0372239606
0,0.555865569,0.353290003,0.00220346538
1,0.332908091,0.939457346,0.986906297
1,0.724622392,0.63444203,0.760298739
0,0.128593074,0.0241475242,0.055086151
1,0.618323405,0.265710491,0.966166485
0,0.290761037,0.800952961,0.0180206518
1,0.888510498,0.636256666,0.986341607
1,0.242548689,0.574647172,0.115149301
0,0.071792411,0.0485151437,0.142303164
1,0.404818462,0.967901231,0.997858087
1,0.882426946,0.957318597,0.991248266
1,0.387096337,0.82145142,0.994955809
0,0.397870667,0.0840849084,0.00693862885
1,0.308110555,0.726891868,0.77995329
0,0.235575597,0.0414649842,0.0625319742
1,0.74827896,0.820354981,0.932245043
0,0.552425095,0.00692490572,0.00559645231
0,0.0493180952,0.139145571,0.0578347425
1,0.83894829,0.970411198,0.893354578
0,0.0825196831,0.623853828,0.110779922
0,0.493062751,0.558834097,0.127767358
0,0.220046431,0.0620894816,0.886327785
1,0.714557692,0.676883001,0.992471315
1,0.931325161,0.949642428,0.925707747
0,0.852187316,0.00895401603,0.00416774239
1,0.378668173,0.953487191,0.87451781
0,0.142795959,0.0491249596,0.140225912
0,0.763282368,0.11719862,0.0949703946
1,0.789678334,0.761970586,0.934691112
1,0.122657012,0.473844228,0.944738403
0,0.528250447,0.428711942,0.420748855
1,0.56531828,0.97902555,0.996206422
1,0.243606417,0.774339507,0.957100923
1,0.717546,0.103719723,0.995098565
0,0.153136727,0.00699290228,0.0722881391
1,0.467425625,0.784484646,0.835580875
1,0.957631086,0.993304543,0.471142436
0,0.209201452,0.551839492,0.00388564461
0,0.0434739704,0.0875836406,0.0145298062
1,0.865120635,0.614183815,0.85006467
0,0.495223801,0.0979568804,0.0711185807
0,0.180711836,0.107810645,0.073314279
1,0.572835743,0.779234317,0.881631699
1,0.704303845,0.976382409,0.792680697
0,0.496668526,0.275344352,0.0570696914
1,0.224991153,0.91658933,0.848530945
0,0.527340786,0.0348428548,0.426988284
1,0.759184128,0.823056578,0.968827083
0,0.508190891,0.497437838,0.282602259
0,0.492215999,0.537436236,0.0279185007
0,0.678265362,0.855694075,0.00409025124
1,0.782346093,0.10637932,0.966216864
1,0.41554297,0.642625864,0.987842081
0,0.474516109,0.134619449,0.0310793043
0,0.341344538,0.0747493688,0.347069505
1,0.770702112,0.980922569,0.961664953
0,0.169288436,0.158428953,0.0115947483
1,0.526854889,0.5285151,0.26584872
1,0.745860466,0.856642399,0.360538911
1,0.606785029,0.684313126,0.779897589
1,0.977724337,0.876433238,0.987621383
0,0.738055656,0.790214093,0.00556267682
0,0.12342595,0.223382264,0.00086196515
0,0.356353571,0.0319049948,7.82573303e-05
1,0.659310063,0.953237166,0.0662514651
0,0.12122572,0.41476236,0.154157234
1,0.953140576,0.104404398,0.968103123
1,0.155988912,0.753837565,0.234635404
1,0.142111116,0.919347209,0.875106697
1,0.766638794,0.929128913,0.163564423
1,0.926212847,0.87420476,0.998854837
0,0.500324916,0.101987588,0.0437686746
1,0.986206271,0.499590882,0.99733061
0,0.242896906,0.382894632,0.163471259
1,0.788732351,0.963479592,0.962715607
1,0.931716361,0.922529252,0.747908852
0,0.314813635,0.218363038,0.0235113985
1,0.704662194,0.856100962,0.406891545
0,0.546810845,0.0365855392,0.00984716301
1,0.975714838,0.932607728,0.942103104
0,0.207277154,0.221088086,0.0230336643
1,0.867889473,0.321952983,0.882118429
0,0.048999555,0.0563325063,0.0170203968
1,0.46721887,0.854387937,0.50149065
1,0.500123411,0.495010804,0.835341655
0,0.152994984,0.339809945,0.0204023267
0,0.343594687,0.192443638,0.0251429113
1,0.676829029,0.751323579,0.994591861
1,0.671455199,0.353031148,0.978655789
0,0.373771044,0.285061611,0.839431888
1,0.458365537,0.388550655,0.98751534
1,0.668512887,0.884991048,0.995503357
1,0.319292665,0.551265918,0.60391208
1,0.579608449,0.87213912,0.686541512
0,0.152399133,0.164826888,0.00448206744
1,0.915788331,0.88032078,0.562967938
1,0.110906923,0.129874713,0.938514961
1,0.683860383,0.0749489431,0.208597405
0,0.0491894335,0.064440535,0.0401066726
0,0.495049562,0.819659951,0.200807971
0,0.462054498,0.0595811863,0.0526235174
0,0.34483672,0.0255278074,0.00141877304
1,0.518417265,0.92691498,0.879388018
1,0.390542853,0.549545165,0.924900052
0,0.67653143,0.499535517,0.652244113
0,0.670121683,0.144502502,0.273273896
0,0.0712549666,0.243984874,0.943993074
0,0.465873304,0.314959803,0.00579078575
1,0.800507747,0.868818741,0.506573247
0,0.51270781,0.640444386,0.00989797911
1,0.92899555,0.937223744,0.946150692
1,0.545656365,0.791597741,0.962231557
1,0.7361223,0.703381127,0.96420882
0,0.0668957114,0.552784998,0.00449197905
0,0.292929919,0.174294631,0.442537692
0,0.866319853,0.0905832149,0.803932027
1,0.447592869,0.535315794,0.981964377
0,0.419958817,0.563263534,0.05526229
0,0.110240741,0.0957270095,0.155688861
1,0.394681947,0.83031961,0.999253689
1,0.591283603,0.841253641,0.941034052
0,0.176113149,0.851086585,0.0973777124
1,0.371783907,0.896890497,0.978824504
0,0.0523915274,0.76266889,0.391078833
0,0.0307090238,0.167968586,0.626891547
1,0.548555891,0.809592145,0.711265063
1,0.166486252,0.0144796025,0.99444315
0,0.158813819,0.316906802,0.0349892459
0,0.1118093,0.169266192,0.0121356684
1,0.733481732,0.683953253,0.170316451
0,0.146944746,0.65691533,0.318915758
1,0.640624603,0.809887363,0.99255729
1,0.671132179,0.938328488,0.98848437
1,0.926963247,0.680944534,0.971316917
0,0.612346219,0.817795121,0.00848570031
1,0.836384352,0.880492395,0.757097186
1,0.842983037,0.409583024,0.989241721
1,0.823016406,0.126813442,0.754165016
0,0.42192203,0.807768757,0.375534276
0,0.8636904,0.171506663,0.000807876247
1,0.938985999,0.974344701,0.835638356
0,0.191415372,0.112996589,0.229524571
1,0.881108926,0.834445722,0.994678442
1,0.417045439,0.975420631,0.971016248
0,0.171566601,0.821418769,0.145026282
1,0.441797529,0.932386149,0.976396435
0,0.216919047,0.0457267721,0.0213354819
0,0.420395382,0.849161505,0.0511046817
0,0.380002061,0.0689453526,0.910997956
1,0.538544366,0.896233222,0.996114947
0,0.0728510577,0.377518572,0.121037293
0,0.445885852,0.347107808,0.0090660155
0,0.083130622,0.365109737,0.00580128091
0,0.666831454,0.305577959,0.00442148138
1,0.0350518361,0.634482914,0.99229819
1,0.944033333,0.649945696,0.97060839
0,0.492369806,0.206477659,0.0385815767
0,0.686240916,0.0844897887,0.191237685
0,0.629249997,0.311443465,0.137778077
1,0.764178209,0.630470512,0.992108071
1,0.119457191,0.922385636,0.84022454
0,0.708090182,0.0614036865,0.0010644902
1,0.541258859,0.994541729,0.915460913
1,0.54266885,0.815912972,0.363641807
1,0.752666492,0.885589457,0.146363195
""",
"""Truth,Linear,Forest,Fusion
0,0.083964467,0.090609726,0.0835801956
0,0.25844445,0.05818696,2.85176088e-06
0,0.483723018,0.0220339986,0.0364359893
0,0.0613229933,0.350919546,0.00633290544
0,0.178820936,0.242655858,0.00394997497
0,0.41386177,0.505744021,0.034548279
0,0.291232952,0.0149386082,0.000601347058
0,0.153734984,0.0722334421,0.0150317281
0,0.0837776945,0.00863531329,9.80877676e-05
0,0.128706016,0.104148759,0.0215836483
0,0.0884379019,0.180047125,0.0298913495
0,0.306355501,0.0020649574,0.00562359823
0,0.213698994,0.635028667,0.0179543117
0,0.023165547,0.381696199,0.469040074
0,0.157604546,0.253606935,0.00531878197
0,0.0961020064,0.141113161,0.518561993
0,0.638442479,0.758774508,0.0339725456
0,0.0703934539,0.0437709486,0.00266099359
1,0.763382964,0.419600712,0.626465941
0,0.0904177539,0.104381535,0.00395484752
0,0.028710464,0.527652016,9.86958836e-05
0,0.168631735,0.0876527021,0.00359888645
0,0.203320986,0.00686819083,0.005376739
1,0.684386309,0.925376443,0.888008277
0,0.312751883,0.00887781319,3.81313422e-05
0,0.174793964,0.0141296741,0.0115593333
1,0.0852282904,0.0562490257,0.921419636
0,0.405797206,0.00841839981,2.25676056e-05
0,0.141604735,0.00913880487,0.0703518484
0,0.131544272,0.0083058845,0.00940587429
0,0.207210488,0.348161821,0.0155529696
0,0.305513097,0.125788247,0.0814385873
0,0.384358687,0.0735949015,0.00353891638
0,0.526758167,0.18248758,0.562003224
0,0.173712881,0.176738546,0.0114973325
0,0.050348024,0.0629913062,0.0351946598
0,0.109685501,0.205074676,0.931337624
0,0.160750825,0.624779075,0.199073204
0,0.142406726,0.026296191,0.0806124308
0,0.124389732,0.00720157528,0.221398176
0,0.255126449,0.0112528517,0.00135226962
0,0.107421276,0.0295253997,0.074989311
1,0.0490131821,0.963984369,0.809994927
0,0.066672047,0.0764493973,0.00143857158
0,0.060511207,0.677686562,0.312897747
0,0.63627197,0.256800366,0.0323580331
0,0.430061929,0.00220996091,0.135926543
0,0.241035327,0.292146087,0.00771713222
0,0.756838736,0.00998665442,0.0132509812
0,0.0792539658,0.107487218,0.0988744236
0,0.91657564,0.267141442,0.105674355
0,0.750899481,0.0522562182,0.00225506351
0,0.118095043,0.0571946716,0.922394045
1,0.0955185733,0.867413037,0.0448706293
0,0.176668511,0.0266147154,0.0107441431
0,0.102684411,0.00935672734,0.356868927
1,0.91005999,0.912460076,0.967009701
0,0.305379884,0.00778846907,0.062799985
0,0.422689721,0.045920794,0.0505434561
0,0.677075554,0.0607688759,0.00525352591
0,0.0902118248,0.252900679,0.0142056215
1,0.450435962,0.731417768,0.901306098
0,0.20834109,0.05027566,0.0506859688
0,0.187381819,0.01133713,0.277664854
0,0.0184691356,0.00183135285,0.0305580456
0,0.00492219909,0.030894596,0.026980289
1,0.681703094,0.745745011,0.542796185
0,0.255198984,0.240852847,0.0130911397
0,0.172462112,0.844119028,0.0012695752
0,0.309974845,0.0831421538,0.041841608
1,0.234181046,0.947675017,0.979521707
1,0.246340124,0.64037279,0.963654972
0,0.00793479716,0.0127275411,0.0628397656
0,0.395276028,0.0464981008,0.0267328289
0,0.0106352233,0.551669931,0.000741832278
0,0.49329122,0.0329279438,0.284826369
0,0.0399459988,0.0391452264,0.179354116
0,0.702285467,0.0622752215,0.378900691
0,0.295748858,0.311465551,0.0011089012
0,0.95723058,0.0563286841,0.357012856
0,0.166939271,0.105593478,0.161475761
0,0.502739402,0.0044392037,0.0580700988
0,0.190283738,0.0828950113,0.0183539091
1,0.516988364,0.660690748,0.894071659
0,0.590295594,0.0673617981,0.578909918
0,0.303768081,0.0279103964,0.000602308549
0,0.0877975845,0.0526038287,0.10039198
0,0.779803916,0.0630682628,0.0998284967
0,0.0920876338,0.0535306433,0.266378498
0,0.0369737735,0.142356529,0.26685587
1,0.972794475,0.536056453,0.46678774
0,0.289331407,0.0890793645,0.0580626639
1,0.133972988,0.969100869,0.98964761
0,0.217220753,0.831362925,0.030857248
1,0.803155229,0.913890152,0.994042638
0,0.273970487,0.0419111851,0.050296167
0,0.0426156167,0.0693224914,0.00678623147
1,0.202692515,0.203594101,0.370140219
0,0.0408518766,0.0737736868,0.413231481
1,0.759624012,0.370147795,0.476598653
0,0.0387414565,0.0203595113,0.0732740826
1,0.150620031,0.752648058,0.798090939
0,0.0100101824,0.011867171,0.36328205
0,0.228137092,0.190617873,0.108962198
1,0.146921979,0.660912063,0.720120807
1,0.65473858,0.966913111,0.897224008
0,0.135947323,0.19208629,0.0285778982
1,0.00332240523,0.823672781,0.916212913
0,0.0555870842,0.0216558836,0.0173955539
1,0.618605056,0.341908688,0.972238358
0,0.609065899,0.157234324,0.00219843574
0,0.097138502,0.0313896626,0.0103035351
0,0.124348499,0.610407556,0.0493989509
0,0.503491278,0.00853975802,0.0126063445
0,0.694644664,0.783135611,0.0409256337
0,0.683796196,0.566105793,0.0307919872
0,0.430967154,0.11201856,0.000587240436
0,0.0403940329,0.105513677,0.00131627966
1,0.53720489,0.688209572,0.930099696
0,0.0680155577,0.0656534883,0.861594033
0,0.436692839,0.082062588,0.0612399708
1,0.0769221675,0.976337075,0.984232611
0,0.124731286,0.0424471006,0.0162749356
1,0.291253115,0.580310547,0.975603961
0,0.111612726,0.13902108,0.000592307653
0,0.67594935,0.825023247,0.215241707
0,0.0483068401,0.00170294052,0.00640905755
0,0.0409393326,0.0604061183,0.236305387
0,0.121660443,0.730421746,0.0490274372
0,0.26117667,0.000874296912,0.168759829
0,0.0321793709,0.738934639,0.0158644598
0,0.273836069,0.0128900105,0.876910694
0,0.246446664,0.0156877186,0.0545890927
1,0.522530397,0.874974792,0.103383241
0,0.191140381,0.0450712796,0.00226278284
0,0.0689766496,0.170473067,0.0169546121
0,0.710686167,0.0218763665,0.00718299532
0,0.102055073,0.101303013,0.466271566
1,0.342828475,0.710854541,0.999612072
1,0.400040084,0.185770097,0.975909681
0,0.0609734031,0.808690651,0.00436093705
0,0.0614356282,0.190675687,0.00219790707
0,0.874619931,0.0101503366,0.0376769453
0,0.398527314,0.185978552,0.00221429924
1,0.47052849,0.769490347,0.929878776
0,0.104186667,0.0998773292,0.00239798706
0,0.0731554295,0.794355302,0.00476322144
0,0.206951236,0.208128908,0.00969551306
0,0.157606121,0.223960592,0.00350518633
0,0.317204533,0.017068039,0.331899925
1,0.0394778931,0.931975047,0.995119312
1,0.451931022,0.312700677,0.776946282
0,0.378432246,0.0270181814,0.152872908
0,0.40276693,0.300017991,0.000168121256
1,0.354561557,0.329041227,0.354493369
0,0.097782117,0.002832287,0.00705139001
0,0.138355364,0.840403659,0.0145084742
0,0.64182642,0.0163672006,0.00226363854
0,0.62782527,0.48006329,0.0903394085
0,0.0414248729,0.158568004,0.00981026665
1,0.61652206,0.685735844,0.968613355
1,0.228995089,0.273241674,0.944953728
0,0.0376284517,0.0437161908,0.24561031
0,0.0846628127,0.422334571,0.00182786654
1,0.757003278,0.837833929,0.223723431
0,0.286830366,0.0615980235,0.0763447227
0,0.433930709,0.00731254812,0.0603038245
0,0.226985494,0.92319875,0.0444929486
0,0.183553763,0.470842094,0.105149361
1,0.654260441,0.884601841,0.998010478
0,0.040740361,0.0908673952,0.0191535922
0,0.126494143,0.175767149,0.00532545938
0,0.0859363343,0.022915367,0.0876036352
1,0.527289599,0.746896505,0.518455446
0,0.335358626,0.278677071,0.00249928039
0,0.0456037136,0.0746006197,0.000862952284
0,0.040515473,0.0696241805,0.0806569375
0,0.376822272,0.12927808,0.803818207
0,0.0662345617,0.00820395313,0.0424861693
0,0.108145966,0.0392395507,0.000531961178
0,0.115667712,0.160155045,0.0291357321
0,0.027645575,0.521904642,0.00597355623
0,0.223189888,0.0255404498,0.00645554578
0,0.0238012228,0.0489664252,0.0107114002
0,0.330150165,0.0104116032,0.0107706458
0,0.0501468592,0.0228714746,0.00420602849
0,0.300870951,0.484999889,0.000501188798
0,0.151530478,0.00838244114,0.0357030776
1,0.24769593,0.968912424,0.172139572
0,0.268687304,0.604174349,0.15078391
0,0.652397146,0.0193079039,0.965998442
0,0.517639129,0.164071547,0.927970013
0,0.522962122,0.453813231,0.0418753114
0,0.184589775,0.389043013,0.00987175015
0,0.0940283029,0.0343526224,0.019969429
0,0.0196638408,0.0104172615,0.188215311
0,0.0642980994,0.0901962821,0.0274416903
1,0.355339597,0.703553534,0.0626126344
0,0.157000019,0.187515097,0.0217585821
0,0.528099113,0.0414347623,0.0560292152
1,0.0837668445,0.9490839,0.852024932
0,0.187405174,0.209975637,0.000110266019
0,0.308312637,0.409986983,0.0274907557
1,0.199254769,0.97526192,0.976868213
0,0.175674732,0.477675653,0.00225135157
0,0.50291514,0.0263399009,0.000572803772
0,0.121513693,0.00882139012,0.0309097596
0,0.238269647,0.28790425,0.311586309
0,0.586507105,0.197940177,0.00101500055
0,0.101555132,0.150776452,0.0146688643
1,0.528106594,0.323161464,0.991770562
0,0.534445114,0.149569371,0.0384072074
0,0.492857591,0.915106921,0.000480156615
0,0.483307079,0.420355844,0.000737767098
0,0.231040684,0.0035925715,0.121584015
0,0.314137407,0.0582328567,0.0167851156
0,0.0598448248,0.0665950223,0.116187149
0,0.0674468989,0.375106975,0.00187978214
1,0.970887533,0.133416833,0.998232734
0,0.255737912,0.0497498347,0.139518971
0,0.507200266,0.265738867,0.00320190048
0,0.297701337,0.0433049769,0.0803680916
0,0.0970953302,0.0945138873,0.0069199152
0,0.040670944,0.175812794,0.00757356273
0,0.0340600024,0.30657526,0.00728926635
0,0.0102119197,0.061110644,0.0377648172
1,0.0688561473,0.107016311,0.997303584
0,0.45850177,0.0146443065,0.24185801
0,0.714324697,0.00235698686,0.0405495031
0,0.470019621,0.069933795,0.000143161659
0,0.0314314705,0.0277589319,0.00435088558
0,0.0888581813,0.94657471,0.612001018
0,0.123722824,0.00139084308,0.00253895147
0,0.394104712,0.0598651726,0.0191633378
0,0.271112063,0.036413156,0.0213036316
0,0.212294584,0.294705793,0.162249391
1,0.495207214,0.0610629054,0.33835458
1,0.793814971,0.135525664,0.337809782
0,0.0286098823,0.0756721229,0.209954091
0,0.118814309,0.519786801,0.23607003
0,0.739525892,0.0177333391,0.00278953073
1,0.548391921,0.998930798,0.0630765776
0,0.00956790649,0.231412384,0.0103042092
0,0.712584356,0.308258268,0.0153569325
1,0.465754887,0.090843765,0.520025652
0,0.0609067892,0.0680887317,0.00757330019
0,0.124237906,0.0232134788,0.0292603846
0,0.248244512,0.544313357,0.0885260229
0,0.233515053,0.0458735506,0.0500635451
0,0.109097526,0.276027546,0.00273235003
1,0.779977715,0.719032366,0.987280878
0,0.106165873,0.00395008825,0.000411593633
0,0.849239185,0.037229069,0.00607864372
0,0.222372551,0.0312025925,0.00629173682
0,0.166199402,0.487676981,0.534880907
0,0.519270592,0.0926085732,0.166795071
0,0.134069743,0.228746904,0.0789078681
0,0.0503765962,0.0746145778,0.0073920448
0,0.0317042616,0.401017176,0.00207333811
0,0.638816514,0.00990750344,7.38609547e-05
0,0.162545128,0.0970859761,0.0118448982
0,0.153552591,0.0114194875,0.00574679654
0,0.05499074,0.293068388,0.00703002691
0,0.392485353,0.29436235,0.0651103916
0,0.278086789,0.0287109569,0.506461107
0,0.478709901,0.308835938,0.00595084949
0,0.635688531,0.0142730695,0.00445967423
0,0.194734393,0.00674653251,0.0357509737
0,0.233868622,0.616351549,0.0111951123
0,0.0315269238,0.356771056,0.471060558
1,0.519886533,0.60925144,0.943465211
0,0.28583773,0.00456620198,0.0122336677
0,0.00556426891,0.0625339478,0.715347858
1,0.546146494,0.212773564,0.973624315
0,0.170850339,0.00162678684,0.00448227036
1,0.728671815,0.672466165,0.993314868
0,0.240791805,0.0100128186,0.0790011762
0,0.22377278,0.129716814,0.138993376
0,0.79171343,0.259794858,0.165229332
1,0.531933782,0.849023319,0.939583137
0,0.265822115,0.794149956,0.000771447623
0,0.0277232844,0.0156892393,0.124667197
1,0.0854761321,0.93914466,0.990007697
0,0.285869922,0.210002375,0.0695685083
0,0.199727442,0.0989809986,0.00635651973
0,0.336314213,0.296727173,0.00218465655
0,0.140997731,0.382343783,0.00282629224
0,0.468246564,0.144801909,0.0981152277
0,0.120964499,0.270343014,0.175511079
0,0.162136785,0.199767062,0.0226577709
0,0.0600141343,0.177416212,0.00606145841
0,0.0250737824,0.773673545,0.065698919
0,0.146606323,0.836877741,0.000303783102
0,0.226986659,0.459598462,0.015345285
0,0.0810165843,0.202411125,0.900000969
1,0.924177075,0.0518406844,0.981569842
0,0.0260126015,0.020368349,0.0612536004
1,0.163186151,0.93748994,0.248409208
0,0.00403154381,0.0846613015,0.00130039498
0,0.167354404,0.528355904,0.014535995
0,0.260965903,0.124054641,0.0876625751
0,0.639656532,0.67741093,0.000529426966
1,0.315751453,0.0467044008,0.874658045
0,0.255953592,0.130073508,0.317342693
0,0.0640122141,0.0323257,0.632823883
1,0.198531961,0.0961560539,0.803539215
0,0.564698442,0.888520108,0.00937826132
1,0.292771077,0.611800855,0.930662556
1,0.807446482,0.758867605,0.975959399
1,0.46983456,0.383646067,0.539813866
0,0.134134291,0.0487927436,0.000129098004
0,0.515129469,0.0927655451,0.013072593
1,0.0895193315,0.721682459,0.8849169
0,0.0827295808,0.0646632713,0.00218820475
1,0.567527706,0.0652138478,0.884651809
0,0.0455346003,0.272830818,0.638252611
1,0.461550647,0.954565622,0.721045616
0,0.14925753,0.574389783,0.277512994
1,0.383436314,0.450261571,0.271961238
0,0.0313199752,0.17877346,0.0594643625
0,0.382002679,0.00331706315,0.0414979521
0,0.0328539213,0.12404509,0.00246369955
0,0.803635577,0.00950502524,0.107042463
0,0.0651735329,0.0942444078,0.00188524511
1,0.345982795,0.66788118,0.902973853
0,0.307995956,0.0559953049,0.00541036476
0,0.173315744,0.335986864,0.00305714886
0,0.450096572,0.525745805,0.0301761577
0,0.556946987,0.0334051078,0.0497676004
1,0.86596075,0.926847984,0.995635748
0,0.0940832815,0.977826093,0.44369101
0,0.261602406,0.00588132289,0.00043642804
0,0.0675521922,0.545003274,0.0221352091
0,0.0489876494,0.105616255,0.00118868571
0,0.0112353161,0.0685460785,0.00714392677
0,0.469343836,0.0270476759,0.0196395216
0,0.495348344,0.0253431549,0.784461309
1,0.808315729,0.174038944,0.60821908
0,0.0368638537,0.00769525163,0.00566556111
0,0.580533345,0.249469484,0.683150841
0,0.168253789,0.0719326209,0.241474613
1,0.341489515,0.456988637,0.919691177
1,0.48247326,0.801786379,0.973125207
0,0.280350263,0.0986277563,0.00708873324
0,0.0969032463,0.337422129,0.00271450771
0,0.184973225,0.0311695855,0.03696171
0,0.35658243,0.0463845388,0.273606602
1,0.081013578,0.241482371,0.182026373
0,0.190061683,0.275925584,0.00946017391
1,0.659678308,0.0695615817,0.564797173
0,0.649892332,0.00331866966,0.241190747
1,0.549696055,0.648171058,0.980500323
0,0.066731823,0.00511659699,0.979635485
0,0.286719438,0.175848319,0.197040133
0,0.00811285514,0.216043079,0.065607655
1,0.632671502,0.91990013,0.949955717
0,0.865667975,0.0285146083,0.0352685176
1,0.878575204,0.616144406,0.99246115
0,0.0267054582,0.721462051,0.00538309082
0,0.117319902,0.0170902121,0.834964339
0,0.496547631,0.00568890307,0.0213926354
0,0.2259708,0.0206849519,0.0347454305
0,0.787800868,0.419732932,0.285601052
0,0.103052865,0.154094862,0.278430084
1,0.516000523,0.74411254,0.650739347
0,0.28653427,0.0534150364,0.00557086231
0,0.0339000329,0.216876884,0.00403057179
0,0.746627298,0.234787019,0.0050778803
0,0.419411887,0.216070218,0.00141132433
0,0.0814325937,0.0400919058,0.0155552465
0,0.0619614532,0.0167772228,0.62346235
0,0.420648067,0.0766180677,0.00998182393
0,0.0522299389,0.0253409018,0.00483314096
0,0.0953646845,0.137358611,0.0143199448
1,0.253438439,0.985684801,0.956029075
0,0.925341559,0.0149687885,0.0165770429
0,0.256202432,0.307106927,0.00301239884
1,0.0982745818,0.248223385,0.898960273
0,0.716248766,0.0256898436,0.00779101495
0,0.0566201544,0.0383138911,0.0276188587
1,0.173814213,0.823188251,0.990336127
0,0.114550748,0.112966972,0.00026604862
0,0.237967659,0.198536006,0.34802303
0,0.0732813762,0.0107474606,0.136488037
0,0.12860441,0.064649188,0.0299754038
0,0.2383571,0.0201635006,0.0474603777
0,0.761931513,0.00741374107,0.125993593
0,0.529071274,0.132788428,0.0106804989
0,0.136190888,0.124998024,0.00676899702
1,0.249767389,0.872714394,0.964672638
0,0.605776346,0.0708339511,0.0974822692
0,0.145417835,0.141795152,0.167940339
1,0.0249670325,0.864908711,0.0998747662
0,0.103392916,0.00911420502,0.264917531
0,0.015372915,0.0197391593,0.0102079624
0,0.260121534,0.00977725975,0.0804389097
0,0.101112829,0.311387632,0.0176257509
0,0.327495896,0.45971963,0.0853655251
0,0.134412463,0.0146945877,0.00126656779
0,0.30719122,0.509395403,0.105625203
1,0.528131697,0.702040116,0.94354167
0,0.279216032,0.0240072076,0.0457007934
0,0.252763211,0.0269244701,0.059884901
1,0.537263285,0.535583209,0.406255909
1,0.887976127,0.148496908,0.998544051
0,0.0389948478,0.0642030347,0.0032026806
0,0.642698128,0.496644248,0.000376035264
0,0.229001347,0.0122511625,0.00136386283
1,0.304652328,0.832253458,0.628235589
0,0.0817307076,0.0803035796,0.0863970715
0,0.299009348,0.0882849663,0.005703566
0,0.546509286,0.268193067,0.0102677801
0,0.884499725,0.405082454,0.000929415327
0,0.171355682,0.0239426208,0.00603717596
1,0.139126461,0.741948793,0.971388728
0,0.912092051,0.0540152668,0.0227217809
0,0.332067521,0.299633864,0.0129147534
0,0.018585623,0.0349671421,0.0546414297
0,0.0335883945,0.430078593,0.658906734
0,0.428485385,0.282695675,0.183559507
1,0.833571775,0.858420296,0.992916303
0,0.203753099,0.0225768675,0.109823996
1,0.441312731,0.856642244,0.922564261
0,0.587997806,0.184247296,0.0193192722
0,0.0349655133,0.0460030301,0.0128072719
0,0.406521924,0.203164053,0.0153975407
0,0.372003994,0.760345267,0.00165205867
0,0.466593797,0.594184663,0.000668140731
0,0.1410022,0.0117388797,0.140251351
0,0.254054338,0.0590760334,0.0157854938
1,0.837573997,0.403042979,0.871726002
0,0.361815791,0.0445112675,0.000501574197
0,0.125197559,0.00744004505,0.00192933009
1,0.556279685,0.678064645,0.899156607
1,0.731831375,0.882152614,0.866280359
0,0.0174247405,0.205620484,0.00619875248
0,0.291147031,0.0263369103,0.00320796841
0,0.064771263,0.0441745393,0.0139699793
1,0.0546645007,0.32606159,0.998429256
0,0.178562038,0.07164924,0.000668130823
0,0.0945919064,0.0799131668,0.0100827749
1,0.0807146758,0.994058391,0.353509365
0,0.082173346,0.353110101,0.245804619
1,0.151841781,0.267655129,0.270079553
1,0.337054327,0.737673031,0.984230098
0,0.410846269,0.560857904,0.0196033204
0,0.856301209,0.356411355,0.000452502893
0,0.121829126,0.00668438116,0.00989179569
0,0.623835732,0.110604972,0.00113978981
0,0.357199802,0.0635673015,0.00534628639
0,0.115842241,0.664253418,0.669233473
0,0.154383497,0.131496398,0.446536006
0,0.437637954,0.0305922688,0.0772621391
1,0.201148399,0.982880005,0.989305214
0,0.45478854,0.635195419,0.0447107438
0,0.381803722,0.0465385809,0.00280764297
0,0.0242048609,0.00100784736,0.0062079303
0,0.684104055,0.000607881835,0.0943928626
0,0.382541422,0.467295293,0.499276771
0,0.0449486449,0.0242123492,0.00720020521
0,0.345823384,0.251436269,0.0137257198
0,0.0867057698,0.0244406607,0.209613933
1,0.806003489,0.38827182,0.60419389
1,0.453195349,0.143575383,0.951613669
0,0.0372522456,0.0246722564,0.0105940203
0,0.0546595494,0.0213993275,0.00163494519
0,0.407852242,0.00923294299,0.120709931
0,0.162593837,0.0564207394,0.00980623483
0,0.138145992,0.0126005022,0.0296990214
0,0.284557497,0.0606328254,0.00611477252
0,0.313248581,0.00353516126,0.912459824
0,0.228166961,0.510313881,0.0018979565
1,0.763169794,0.772354999,0.31745572
0,0.0558469264,0.0129361615,0.0468449258
0,0.468924283,0.111090237,0.00833240033
0,0.0839573681,0.151180053,0.000269209902
0,0.208380684,0.0270599501,0.0681163485
0,0.403024066,0.00181947529,0.639202704
0,0.278399119,0.0319320371,0.493873157
0,0.278352495,0.490896735,0.31568823
0,0.0876056742,0.0726667091,0.00143942721
1,0.205965042,0.664096976,0.948805452
0,0.10378974,0.072149524,0.000121280419
0,0.0788613646,0.0512389534,0.285892901
0,0.0756383805,0.00919606654,0.828757602
0,0.681688467,0.0647363997,0.323245232
0,0.372438986,0.475442833,0.0531813886
0,0.477411916,0.00037239416,0.265637995
0,0.178999453,0.163006907,0.00155115391
0,0.0270270131,0.00500436669,0.000644878548
0,0.288160987,0.369617926,3.71622561e-05
1,0.8020897,0.982636192,0.387697927
0,0.268994865,0.002391009,0.00607801717
1,0.537242008,0.203431939,0.398686744
0,0.33712861,0.251889209,0.00715776523
0,0.137319769,0.885063946,0.00236872071
0,0.806078401,0.179968871,0.746041699
1,0.598024804,0.812191505,0.639233278
1,0.827901007,0.516827097,0.955166423
0,0.880059778,0.00951367809,0.0158679746
0,0.399075959,0.0079311422,0.0193624647
0,0.135785565,0.0580022443,0.00411295336
0,0.168919459,0.0638440284,0.112101869
0,0.363111282,0.762265246,0.102763245
0,0.775881696,0.318402215,0.0928926685
0,0.182075731,0.0113381227,0.00295108693
0,0.813940814,0.039788229,0.00804521214
0,0.0733889578,0.316623257,0.260833918
0,0.231919853,0.61377851,0.00280446927
0,0.143107137,0.184817775,0.266335628
0,0.879972892,0.258103457,0.60037428
0,0.363820192,0.108006298,0.0156740064
0,0.0631136825,0.00627057315,0.00803259775
0,0.572658597,0.0024436414,0.00116224509
1,0.110120847,0.281966407,0.970586907
0,0.102529325,0.0995731794,0.287038866
0,0.0147349167,0.0483877394,0.0525563003
1,0.852071579,0.548833448,0.94560128
1,0.360016319,0.625717279,0.907394614
0,0.355763473,0.781618632,0.868515852
0,0.195288743,0.0431039844,0.008399196
0,0.0553472734,0.0151329528,0.584641932
1,0.749849929,0.565185537,0.0194650934
0,0.235232911,0.42977058,0.185272933
0,0.583515634,0.0145838066,0.00251850767
0,0.0101218373,0.0146003376,0.000344137378
1,0.289915526,0.0572238338,0.913744106
0,0.0134850259,0.142276763,0.00723008154
0,0.0425002372,0.0159591431,0.0842974637
1,0.159621122,0.0202485313,0.991845565
0,0.142843601,0.337003604,0.0939365791
0,0.176338779,0.482697686,0.000385706685
0,0.209629657,0.118810115,0.227946639
0,0.0601063425,0.0620064639,0.0599422581
0,0.124346553,0.177448311,0.000231629067
0,0.122625404,0.485613435,0.0271311884
0,0.211071942,0.0707110804,0.0209282672
0,0.113540503,0.0037697148,0.00409519011
0,0.106125833,0.0142165607,0.628785902
0,0.390329836,0.00290759707,0.00121212727
0,0.524114259,0.0482590227,0.0184623655
0,0.102326979,0.284213446,0.0204768139
0,0.114759508,0.00318603186,0.000114010071
0,0.225032157,0.654753457,0.259196794
0,0.1313103,0.352645208,0.0584008398
0,0.165029422,0.00282255334,0.00710914786
0,0.0157840877,0.0537912769,0.0214412023
0,0.23249977,0.0749521019,0.35476339
0,0.280338842,0.015032777,0.00602894333
0,0.547179815,0.00383258888,0.230708036
0,0.485196845,0.0515308021,0.837134811
0,0.0693051718,0.00823298379,0.0599988932
0,0.242685526,0.0502266063,0.00242153073
0,0.261843318,0.330729776,0.00703593736
0,0.203409988,0.302489788,0.0306911628
0,0.01127838,0.383758359,0.200361368
0,0.760692778,0.399608607,0.890411326
0,0.524980289,0.599730488,0.0866348691
0,0.782790945,0.0116151772,0.00381257685
0,0.379761841,0.120856342,0.392606813
1,0.790128868,0.297072051,0.998310717
1,0.636432614,0.205963937,0.952685651
1,0.775003431,0.798467267,0.209974711
0,0.233192445,0.156821731,0.0406454569
0,0.225493867,0.382948737,0.0894123618
1,0.90872246,0.0863707605,0.669007149
0,0.266288944,0.397891488,0.09997724
0,0.185368846,0.0302929102,0.00638112459
0,0.0387776023,0.0735253588,0.676844692
0,0.180382917,0.592297541,0.0655414698
0,0.200155952,0.0353244158,0.00480336365
0,0.123994139,0.241698215,0.0015435242
0,0.241845115,0.0758984224,0.00170983163
0,0.449487184,0.288823066,0.00141423579
0,0.195598725,0.0014532868,0.0415877646
0,0.514037238,0.801705159,0.00853555935
1,0.0974327307,0.475868264,0.864568007
0,0.202723168,0.173455022,0.00016009111
0,0.117190144,0.201947238,0.299043132
0,0.176599487,0.126038977,0.00692127106
1,0.896404117,0.309074645,0.997330129
1,0.169701195,0.604684907,0.99899417
1,0.141554466,0.634616705,0.681934592
0,0.189115005,0.00790078153,0.000157935912
0,0.231241827,0.0121315078,0.00800078783
1,0.842459251,0.949815664,0.661961518
0,0.303638085,0.00393903009,0.0338270002
0,0.521326014,0.14319176,0.011098782
1,0.229519706,0.950832136,0.374405465
0,0.0638944799,0.0245521246,0.0139887969
0,0.0388102451,0.402545732,0.00119265568
0,0.173959137,0.508572191,0.500167807
0,0.0159444216,0.427541396,0.000845572378
0,0.269187707,0.394697614,0.014841332
1,0.405011926,0.936533379,0.603925562
1,0.900563276,0.0626509505,0.286750625
0,0.00574998066,0.0499630438,0.0317524861
0,0.368047158,0.487235769,0.0550939791
0,0.0645508933,0.0198814477,0.0308586598
0,0.846662689,0.263998425,0.00129006036
0,0.101680291,0.37037551,0.00347738689
0,0.258890778,0.00819774619,0.0073473705
0,0.326944198,0.0252265041,0.00698343141
0,0.612875174,0.320524515,0.000407977018
0,0.128046602,0.536732553,0.0081532156
0,0.596231026,0.599153663,0.00385898022
0,0.533337843,0.440696635,0.738865683
0,0.287030175,0.22792984,0.702392029
0,0.0474318334,0.0349577983,0.137337396
0,0.0196180666,0.0148038935,0.00647125989
0,0.0498671678,0.314268762,0.000714675018
0,0.759923666,0.0129311658,0.0102861662
0,0.0359378157,0.0022452685,0.00684732529
0,0.330423264,0.0222184844,0.0258504891
0,0.194005607,0.0395812081,0.00308197775
0,0.149106309,0.53438853,0.46440877
0,0.0243984155,0.00604672917,0.00998939296
0,0.0321585128,0.238117372,0.000122461068
0,0.297598786,0.061597407,0.000364822402
1,0.125435919,0.877966672,0.993483057
0,0.0309874362,0.830243828,0.006689935
0,0.639326165,0.382209827,0.0448406162
0,0.0137468922,0.479776572,0.864713428
0,0.0291446747,0.121423013,0.0696917508
0,0.207228798,0.0621537988,0.742739207
0,0.276929204,0.0851236238,0.0534257535
0,0.487625744,0.906956203,0.385533128
0,0.0601363456,0.0112558361,0.000664673441
1,0.181541658,0.603639375,0.916340546
0,0.168643784,0.52166918,0.0146119587
0,0.351567762,0.195935273,0.0727284896
1,0.241532627,0.33784004,0.453039522
0,0.295208291,0.138562809,0.0739855866
0,0.0736528865,0.112916902,0.0206349265
0,0.0307784713,0.108960286,0.00312066197
0,0.810916296,0.136250249,0.26600255
0,0.164908886,0.0269516682,0.0164908239
0,0.217024966,0.114789129,0.361638392
0,0.0445076881,0.0258682974,0.0833502614
0,0.10785655,0.0845498955,0.00722399223
0,0.203172337,0.54889171,0.22455911
0,0.0187949124,0.0553001655,0.967837155
0,0.0318101772,0.852091697,0.00482838377
0,0.0502079769,0.146265791,0.512489546
1,0.151010453,0.960469113,0.951628889
1,0.740874955,0.999325211,0.986480208
0,0.0791615755,0.0411048454,0.0550935008
1,0.560307142,0.759477371,0.943797166
1,0.513560548,0.214745737,0.697063891
1,0.670228503,0.650153683,0.0283862699
0,0.0489097944,0.114816779,0.000742484453
0,0.818186693,0.251720648,0.000695042469
1,0.899870866,0.843873216,0.976808804
0,0.531781087,0.00370978513,0.502932352
0,0.738845915,0.00558142965,0.0337348961
0,0.404529546,0.142204232,0.19807144
0,0.08534296,0.0561342711,0.02911844
0,0.191390509,0.740918517,0.00382073396
0,0.262412319,0.00718367551,0.0205422071
1,0.632914589,0.376192615,0.964640478
0,0.908000877,0.00308303045,0.0664771208
0,0.011784354,0.808755426,0.00797972486
0,0.246697575,0.829072407,0.00601522182
0,0.157380623,0.0761851656,0.00248154679
0,0.34483498,0.008217536,0.00606997061
0,0.163784278,0.0472471478,0.186143123
0,0.720586303,0.151260313,0.0185160677
0,0.214920125,0.00193530064,0.00611419669
0,0.136603437,0.664039457,0.175421745
0,0.234948099,0.237306924,0.00210342048
0,0.113468428,0.00992837603,0.0145924729
0,0.0910968206,0.0251233139,0.0543885389
0,0.0759361438,0.0274729787,0.128220276
1,0.426193405,0.863946643,0.572368585
0,0.373704367,0.235651294,0.00464049569
0,0.218458285,0.117014193,0.279589427
0,0.123339774,0.19124444,0.124208357
0,0.658320288,0.00415927769,0.437705812
0,0.614236451,0.653864764,0.00440438992
0,0.407194523,0.232738596,0.473605643
0,0.689880407,0.130057428,0.0542877765
0,0.42184589,0.0910681504,0.000697837918
0,0.239688459,0.145585187,0.00307216223
1,0.260015351,0.757749754,0.938813267
0,0.0993370805,0.249115049,0.0593932199
1,0.58551507,0.54519767,0.777320836
1,0.853715468,0.23952289,0.393900075
1,0.367744108,0.840935824,0.575694537
0,0.06215861,0.0589384209,0.00506542849
1,0.139348298,0.324358685,0.947765289
1,0.212929434,0.99766459,0.604254582
0,0.0909501758,0.115583493,7.72246836e-05
0,0.608848061,0.430089346,0.0201956205
1,0.282244509,0.941196311,0.741961414
0,0.116583258,0.0442448099,0.0144153749
0,0.150006942,0.00981347439,0.00917111468
0,0.512091429,0.131830994,6.82276122e-05
0,0.511890036,0.155528698,0.0322485619
0,0.296982727,0.361349651,0.259579576
0,0.396948956,0.917816847,0.150652819
0,0.134751618,0.000171533596,0.0935473654
1,0.651561055,0.111393989,0.620003242
0,0.6959311,0.146641846,0.0443130762
0,0.039051172,0.311524382,0.0347264643
1,0.151952573,0.164760355,0.930731752
0,0.34946657,0.11212491,0.0236281386
0,0.243514842,0.0304139903,0.0177628616
0,0.481234826,0.917110789,0.00294149503
0,0.232808018,0.0315238144,0.207819167
1,0.162387191,0.0249390658,0.902914161
0,0.461714911,0.256032655,0.139280175
0,0.401757221,0.0411267721,0.0129513119
0,0.0666090012,0.00655033232,0.426013062
0,0.928874103,0.00764014825,0.0762660259
1,0.416194231,0.93186848,0.768662044
0,0.0515161918,0.121242905,0.000599501761
0,0.0842047906,0.099065172,0.00402358404
0,0.141055051,0.109254802,0.00543004161
0,0.006022026,0.211127685,0.0379005394
0,0.0993127378,0.103838964,0.0012189238
0,0.0813193788,0.104550805,4.21200839e-05
0,0.00594547339,0.164588671,0.00381490184
0,0.22775991,0.703183092,0.0439700181
0,0.0346919801,0.0244989105,0.0124491119
0,0.271238333,0.675507886,0.0552560122
0,0.783619492,0.062612857,0.00242613338
0,0.0106040826,0.0243248731,0.00716993723
0,0.0418091493,0.221252981,0.0781766284
0,0.125127124,0.0103559439,0.0942125151
0,0.161511782,0.165546973,0.032539963
0,0.122137514,0.768173524,0.00428868495
1,0.814972104,0.586696298,0.995026833
0,0.354632793,0.0354920112,0.000163011069
1,0.112804631,0.204501744,0.384071
0,0.0523297711,0.180428618,0.00575070765
0,0.461861615,0.0817092869,8.65889059e-05
0,0.181413286,0.085132712,0.000686335641
0,0.0986928768,0.0649414118,0.00169010255
1,0.0328108563,0.841185994,0.936594334
1,0.167702356,0.0905141428,0.823855894
0,0.055749929,0.827446325,0.00117313141
1,0.467311817,0.705795396,0.97837226
0,0.115825843,0.161733254,0.0223877414
1,0.756185928,0.959181084,0.936028263
0,0.685858692,0.362539546,0.158575073
0,0.269487695,0.0860770599,0.0625994473
0,0.116364023,0.0109468521,0.00530843233
1,0.108743168,0.781897886,0.997749114
0,0.635065852,0.38061072,0.0253930524
0,0.539110628,0.0041359156,0.000585144762
0,0.334545667,0.503836185,0.0296387463
0,0.574295163,0.342598903,0.481592095
1,0.222011925,0.84295317,0.601103784
1,0.0624009434,0.992830299,0.128243562
0,0.271902987,0.0235114177,0.0158661163
0,0.186838273,0.0642682558,0.0627709069
0,0.364763723,0.0582608574,0.0341165444
0,0.179623702,0.167363075,0.00376902816
0,0.133215414,0.321143116,0.0653785741
0,0.135495006,0.00361104449,0.00742862599
1,0.620744252,0.740760263,0.978157741
0,0.744783162,0.26970636,0.0113760961
0,0.13891618,0.0310613944,0.00411187908
1,0.61212919,0.430910476,0.997291853
0,0.446909674,0.282846902,0.265253688
0,0.342140193,0.0272393849,0.00162451369
0,0.138808007,0.00717269643,0.00131557417
0,0.101701417,0.0978104009,0.000367528442
0,0.202213691,0.0207409381,0.00624192449
0,0.245504006,0.00256859213,0.178028781
0,0.152338766,0.0622384308,0.00140964949
0,0.7526009,0.0634075225,0.000225519725
1,0.542565562,0.454510452,0.650832702
0,0.0669606555,0.0632726698,0.365984334
1,0.653845593,0.58644157,0.982519626
0,0.295277678,0.108789609,0.116348675
0,0.336052,0.163224343,0.0116161865
0,0.268856697,0.15423261,0.0198904024
0,0.277403209,0.742774868,0.140835455
0,0.0253853306,0.119780132,0.00748557335
0,0.699490811,0.747809276,0.0347896346
0,0.118964311,0.00104849536,0.0735488777
0,0.0529009651,0.58448668,0.000882983349
0,0.594437017,0.156908172,0.0192980149
0,0.429045442,0.394931386,0.0940937311
1,0.275141632,0.440601527,0.00643186256
1,0.289256163,0.568495558,0.974591003
0,0.442756199,0.0078218205,0.235343565
0,0.357431676,0.284911358,0.0103734437
1,0.628988609,0.749714859,0.884230367
1,0.739413933,0.984454892,0.714663423
0,0.0453950009,0.0753605215,0.0100589766
0,0.13576354,0.0944893828,0.0350935269
0,0.0201902774,0.100420587,0.0113819882
1,0.135440896,0.136136956,0.958605126
0,0.192041245,0.0151582337,0.123620891
0,0.199816573,0.0657262411,0.00991177889
0,0.420014995,0.433485773,0.0135235585
0,0.106850141,0.104472064,0.0155800142
0,0.05079106,0.0124452976,0.551051038
0,0.195451871,0.030091665,0.0248167741
0,0.438788275,0.25126838,0.0273966075
0,0.315595056,0.00397005387,0.00563111455
0,0.0757145201,0.000666780469,0.00240837157
0,0.187162682,0.0331125789,0.00129505714
1,0.0580735441,0.165219953,0.0903330217
0,0.049717681,0.12669433,0.00187213186
0,0.342737347,0.0101425048,0.000475867691
1,0.3238388,0.774575866,0.977776941
0,0.433820954,0.6852819,0.0520827131
0,0.050265028,0.0518439197,0.0044877185
0,0.418122347,0.0764471882,0.0102911832
0,0.203303501,0.218679828,0.00980830353
0,0.269537313,0.00582391649,0.0106802432
1,0.589607954,0.837718698,0.227256722
0,0.108255838,0.491706832,0.171985535
0,0.374083569,0.0216973484,0.201481746
0,0.253622176,0.0641916477,0.000956587374
0,0.160923494,0.0269291726,0.00947303921
0,0.212511927,0.0919365873,0.00739840901
0,0.0183343092,0.0902833949,0.00389311839
1,0.49169688,0.947963337,0.861469562
1,0.891990263,0.788817551,0.882713067
0,0.243537411,0.164164035,0.00358148764
1,0.616750376,0.303893572,0.969174456
0,0.335573145,0.374032596,0.0127199308
0,0.445293008,0.031704719,0.648750008
0,0.582356878,0.0579494448,0.00489887366
1,0.183366572,0.988406674,0.991421713
1,0.0871863163,0.198125917,0.985408853
1,0.421460894,0.969031191,0.954266267
0,0.0886866027,0.114626403,0.0682015856
0,0.778486433,0.352646522,0.0431438442
0,0.0576560545,0.0205592021,0.0784478584
0,0.23922871,0.183467753,0.0296671958
0,0.0795221146,0.140278837,0.91962299
0,0.0563046032,0.218761429,0.0604748615
1,0.209312185,0.768584663,0.566521635
1,0.393275315,0.404123178,0.993719236
0,0.105993324,0.051039987,0.000989068633
0,0.0052277966,0.101251106,0.0876953004
0,0.255956549,0.267075826,0.000307750883
0,0.047363749,0.0138767433,0.00223840624
0,0.0551823062,0.0486503879,0.0048007278
0,0.166848602,0.0272416308,0.00310360553
0,0.385098708,0.118441313,0.163361099
1,0.625122114,0.982681093,0.937316619
0,0.0605976257,0.819395909,0.0338164677
0,0.358928759,0.0158727224,0.0672414492
0,0.437171029,0.0327551327,0.0674557297
0,0.812684732,0.212424654,0.132644368
0,0.758637097,0.0886067444,0.00695511688
0,0.284105226,0.243854143,0.00452756867
0,0.0743987065,0.06159785,0.00891088825
0,0.393447825,0.012695815,0.0032963331
0,0.00420540249,0.280068983,0.0254577907
1,0.390733547,0.0775052215,0.843398307
0,0.110991018,0.000327181509,0.814879812
0,0.0945402894,0.00250596327,0.0218870113
0,0.0900919457,0.0547272884,0.000182435932
0,0.379932245,0.0278870783,0.0132757439
0,0.380690786,0.710363143,0.191082638
0,0.509007644,0.0718458541,0.00140556198
0,0.843817385,0.313004049,0.00163557689
0,0.0241848608,0.0690077191,0.0256273902
0,0.408010815,0.024547627,0.00325828995
0,0.0886319593,0.865200733,0.160753623
0,0.0839510019,0.698175527,0.006899079
0,0.310956575,0.541629284,0.0364852703
0,0.835663916,0.0707555279,0.0599272713
1,0.832403452,0.415706126,0.515677181
0,0.035021854,0.0569404822,0.00117253252
0,0.0934123431,0.00403927901,0.00207980906
0,0.0433438432,0.00375774694,0.314295985
0,0.0222286731,0.0120737696,0.00473520402
0,0.281490933,0.0203162223,0.00668398978
0,0.199583909,0.0698557744,0.00293166845
0,0.186958922,0.0290200193,0.0811074172
0,0.642600171,0.103418314,0.605425943
0,0.0159152305,0.00215729017,0.0111224191
0,0.135328438,0.593716705,0.0305346955
0,0.172772816,0.664059719,0.00189367279
0,0.448802014,0.0371875192,0.00311460788
1,0.294939918,0.930233665,0.805108159
0,0.285888614,0.0229527994,0.153541847
0,0.112334633,0.0194479628,0.018473407
1,0.815594186,0.206282388,0.0318854394
0,0.35423737,0.0197863833,0.0958119265
1,0.74352871,0.231319416,0.966614864
0,0.0637324368,0.0971875565,0.0208495969
0,0.118880561,0.00820903624,0.0338835276
1,0.677049365,0.917333863,0.986851483
0,0.386203361,0.00567139811,0.00996161935
0,0.0837588403,0.0242339756,0.0406244948
0,0.24980692,0.0155185465,0.0539436624
1,0.860882611,0.802870724,0.262204339
0,0.143536389,0.149385653,0.000840814225
0,0.173166831,0.0244205423,0.00183345725
0,0.123485372,0.19615195,0.0435821377
0,0.0139084084,0.00334862242,0.111684661
""",
"""Truth,Linear,Forest,Fusion
0,0.299665912,0.0156922053,0.00730878271
1,0.253240606,0.740575303,0.399841617
0,0.0106053974,0.136755092,0.038872453
0,0.127303198,0.660061452,0.038253418
0,0.016596576,0.018185041,0.229377325
0,0.185164684,0.0341991197,0.0207741226
0,0.21435064,0.0206294561,5.25956708e-05
0,0.162587276,0.00669970976,0.0111077123
0,0.0190944544,0.00611223624,0.005068108
0,0.165617117,0.0192570833,0.0187602749
0,0.0189818806,0.25476424,2.05491968e-05
0,0.099918477,0.00111369427,0.000233302965
0,0.0753353567,0.00803863191,0.0960535876
0,0.0249692148,0.0593493994,0.0172198312
0,0.0024588129,0.362624853,7.02687e-05
0,0.0606203639,0.0441319163,0.00344723959
0,0.081447461,0.335443936,0.000272515748
0,0.009551777,0.0961200893,0.00376109883
0,0.160522384,0.00497291951,0.107355933
0,0.0199911294,0.0146334491,0.000488850131
0,0.067199159,0.0813632783,0.183570983
0,0.0606078042,0.00130469964,0.0979921925
0,0.0690817438,0.00330287933,0.000416100233
0,0.407364475,0.00309262172,0.107395049
0,0.129636496,0.0485943166,0.012107628
0,0.00989407978,0.0550796448,0.00304629837
0,0.00984472209,0.389184271,0.0209891361
0,0.0639534401,0.355786048,0.217336246
0,0.193174554,0.0410148152,0.00132952298
0,0.0784904675,0.64062286,0.0812609814
0,0.0272751752,0.000386019989,0.00821323192
1,0.222269548,0.785923867,0.309074456
0,0.0349489157,0.00101511614,0.109113218
0,0.0463679286,0.116089062,0.000968688415
0,0.171354398,0.0279293926,0.00885756742
0,0.287146788,0.212953437,0.0102085145
0,0.054094304,0.252327234,0.0181470553
0,0.0421214727,0.00379039586,0.00526802956
0,0.296276569,0.00750490155,0.0289145479
1,0.162959681,0.161892452,0.985674839
0,0.0161901601,0.0116658835,0.0751514809
0,0.00813113864,0.190143163,0.00224125831
0,0.367865669,0.172075538,0.134808869
0,0.175549101,0.0186713045,0.345737374
0,0.0564867299,0.00614446451,0.00573810029
0,0.0180478429,0.0178535827,0.0331207276
0,0.235177742,0.432216197,0.0198495219
0,0.10238772,0.0771466425,0.00302905288
0,0.200459783,0.382562079,0.000764221345
0,0.167694212,0.0174373744,1.27020211e-05
0,0.113806964,0.0736853797,0.0497491112
0,0.0861122516,0.0394245537,0.00473218129
0,0.254032286,0.0144190106,0.00325075622
1,0.566328063,0.0444871928,0.951224697
1,0.0524318915,0.244755234,0.256903966
0,0.0449870782,0.0129517336,0.006193569
0,0.0964399093,0.0841113567,0.00936783556
0,0.0680869214,0.094444933,0.144647584
0,0.019249859,0.475500712,0.00728471154
1,0.556959693,0.684604609,0.0473896378
0,0.0311748172,0.0385481948,0.000895980271
0,0.187082034,0.437960737,0.0104634593
0,0.484136407,0.0514747302,0.000461106141
0,0.261215679,0.00119402728,0.000296865851
0,0.416178508,0.0122305684,0.0554157017
0,0.329947823,0.0826559048,0.023432197
0,0.0748796497,0.00301364039,0.00516913398
1,0.243232942,0.45464861,0.671919692
0,0.155479705,0.00608809663,0.000285889917
0,0.0318877297,0.134218638,0.118979922
0,0.032607036,0.00158526708,8.86166407e-05
0,0.812883758,0.0204445308,0.000131449019
0,0.264307188,0.0184481589,0.0137719155
0,0.0269227659,0.0175213877,0.00113768249
0,0.00217914585,0.0128413821,0.000823389638
0,0.00179181194,0.247779001,0.27357415
0,0.0503593494,0.00357722502,0.00891114877
0,0.0116065125,0.0868943279,0.00548416447
0,0.290616237,0.222132874,1.62972809e-05
0,0.0503995885,0.172137179,0.00253172667
0,0.189841278,0.085932919,0.0228311158
0,0.565515183,0.00435859344,0.325806087
0,0.0308027585,0.0104567165,0.00280182081
0,0.0556250418,0.06713087,0.339248933
1,0.0434202332,0.303223185,0.554488383
0,0.0126504015,0.0694529206,0.000487075092
0,0.34112696,0.404564453,0.835729306
0,0.0229941213,0.023536695,0.000373233133
0,0.0253394741,0.0733521379,0.182695099
0,0.0204969372,0.0649756884,0.187088493
1,0.605406659,0.071554525,0.982223054
0,0.787532144,0.0113577635,0.00302468791
1,0.0685378205,0.67871851,0.999905637
0,0.64941704,0.129046123,0.228606045
0,0.58631747,0.000256418001,0.10016473
0,0.472887001,0.2218741,0.596361573
0,0.214750763,0.0222426725,0.041590435
0,0.00988426704,0.417482153,7.68005909e-05
0,0.165780952,0.099651882,0.00335584191
0,0.150253149,0.00585815341,0.137086471
0,0.0240236622,0.137429875,0.0558235961
0,0.217347892,0.00205996669,0.0156358905
0,0.14701916,0.00738949302,0.00319135209
1,0.433038553,0.313292135,0.934256798
0,0.0164088744,0.0227037776,0.273264673
0,0.0156922043,0.64854049,0.0394639846
0,0.544148493,0.152180155,0.00196422195
0,0.0428951199,0.00565728084,0.0464822293
0,0.119778297,0.248859162,0.832555903
0,0.130782713,0.1025265,0.0066087919
0,0.0914477783,0.00583749291,0.0542448219
0,0.213053247,0.429368934,0.849609372
1,0.055752443,0.813490363,0.986425368
0,0.103806782,0.0141012443,0.0336659165
0,0.0142916119,0.188034043,0.012487726
0,0.0679251645,0.0152507089,0.296112547
0,0.0283335905,0.0426813914,0.0197130743
0,0.0315393856,0.289562495,0.00167478625
0,0.455043561,0.0644361894,0.00407602237
0,0.433860513,0.149845299,0.0840134887
0,0.0141285474,0.0118823419,0.0186401948
0,0.0892058137,0.0286434049,0.00653003474
0,0.0619002883,0.146742459,0.121395055
1,0.441953124,0.172783069,0.999494189
0,0.675842982,0.0372294455,0.343518183
0,0.254657608,0.0586929337,0.0478302572
0,0.275041617,0.148534082,0.0421602986
0,0.168295164,0.0101491004,0.205634063
0,0.036378856,0.000408742688,0.000161293903
0,0.0173971759,0.14295804,0.00806796214
0,0.0372973094,0.117611758,0.0241291805
0,0.385204583,0.259843281,0.00236831833
0,0.824748,0.120443971,0.0502913202
0,0.0237575587,0.158703197,0.000435267152
0,0.0213419351,0.00332977358,0.0022128703
0,0.666815184,0.0142246122,0.00400203013
0,0.174167095,0.00484998035,0.00902987192
0,0.140887702,0.0242242203,0.000867010221
0,0.0455789786,0.2172041,0.000493650847
0,0.0836100779,0.0541532007,0.00689426411
0,0.0381661932,0.0343177056,0.0102389678
0,0.0937873225,0.0302841749,0.000847680742
0,0.0787499359,0.00264367058,0.0103616921
1,0.0071969739,0.900227196,0.832755351
0,0.0290131745,0.0579346653,0.289440728
0,0.0321535889,0.00935297703,0.0102837629
0,0.0315138761,0.126497988,0.0276924331
0,0.344702333,0.011426353,0.00126844387
0,0.0624711793,0.650186441,0.211616938
0,0.218841266,0.0874736369,0.00558645372
0,0.48605978,0.0152949175,0.136975677
0,0.00814273041,0.376571207,0.000171786208
0,0.0991079927,0.714535289,0.00104720431
0,0.00423084128,0.0198307857,0.0134055789
1,0.233771808,0.347187016,0.809292493
0,0.216126736,0.00902920479,0.0021961205
0,0.0054685851,0.0855293662,0.0070625507
0,0.102135837,0.0572189065,0.30702495
0,0.0185986655,0.237868647,0.703304466
0,0.233375032,0.164652683,0.0283083871
0,0.0434471836,0.0020074523,0.035407232
0,0.0290676305,0.0178238853,0.00044549018
0,0.0359831545,0.181786356,0.00216627294
0,0.322866685,0.00830344081,0.000351432274
0,0.101032666,0.00241682972,0.00148535496
1,0.00350803563,0.910795583,0.0427649948
0,0.00223573134,9.61821073e-05,0.0403745722
0,0.127688469,0.0339525395,1.58452827e-06
0,0.0666490061,0.0260776784,0.00047522038
0,0.02341594,0.000655977911,0.00505475255
0,0.226405453,0.0210312086,0.0117779762
0,0.213465474,0.0037983363,0.000545270504
0,0.551063421,0.00568255107,0.000477067544
0,0.0450531799,0.00406339791,2.53493987e-05
0,0.00478745682,0.0595909149,0.00547518049
0,0.179423348,0.0803303723,0.0175952191
0,0.341575386,0.0496713013,0.0137773367
0,0.0271177233,0.111008148,0.0136561463
0,0.000220764849,0.183708201,0.0693208793
0,0.0162614766,0.240899696,0.143515125
0,0.0218413368,0.00373107075,0.247985856
0,0.0462062532,0.0293114954,0.00385681648
0,0.173327412,0.218846821,3.78792268e-05
0,0.0471265215,0.00692675272,5.89392453e-06
0,0.00945255846,0.435082216,0.0241137056
0,0.010762498,0.572957067,0.000205647021
0,0.394981438,0.0533019888,0.0760092412
1,0.541348918,0.0437067039,0.205481903
1,0.217945559,0.0431242198,0.637261504
0,0.0100987388,0.297724148,0.00213961304
0,0.164436169,0.0351702657,0.00250264436
0,0.166641274,0.013990083,0.00483177804
0,0.0725480198,0.0153480822,0.158799308
0,0.0245530144,0.0254359532,0.00659678457
0,0.093517418,0.0244028241,0.00221483166
0,0.0678654082,0.00195073678,0.164136596
0,0.0304988624,0.00252053867,0.00435398974
0,0.472486667,0.123011667,0.0164610421
0,0.0663914439,0.054948184,0.383823331
0,0.146557264,0.0102067498,0.00190505298
0,0.58173495,0.0459919243,0.00042515199
0,0.195976852,0.00594403466,0.0036978735
0,0.548162474,0.0390565027,0.0441884391
0,0.0078334663,0.361687975,0.0891529966
0,0.386837746,0.000843898821,0.020654714
0,0.00778759527,0.00464155251,6.14577367e-05
0,0.165944579,0.00142519462,0.341018088
0,0.0841131681,0.0384175469,0.00176321016
0,0.00328168959,0.0176863151,0.218808643
0,0.0142162448,0.0118474592,0.000223321942
0,0.162787973,0.0359279164,0.121323157
0,0.21593792,0.0195420921,0.000753439745
0,0.128079866,0.0505241175,0.0292498155
0,0.214601639,0.000166532673,0.14507473
0,0.0329530388,0.336509066,0.00157581291
0,0.0492780894,0.0444410934,0.0182084051
0,0.029666405,0.116772339,0.00192025888
0,0.00361300413,0.320368246,0.0251005469
0,0.231553674,0.0170925091,0.000228444699
0,0.0104663782,0.0101500571,0.0141343746
0,0.0955545801,0.00371159648,0.0292776379
0,0.192155642,0.022950252,0.00354533304
0,0.408797189,0.0125665535,0.00232111595
0,0.127707567,0.0143967992,0.00436655691
0,0.0331129913,0.0610665244,0.0230109965
0,0.00537002954,0.117679165,0.0038151753
0,0.040661996,0.0174023633,0.0450721015
0,0.61060672,0.0749022441,2.20363465e-06
0,0.296008558,0.0230431174,0.00246461508
0,0.00826525896,0.00065559742,0.00271378632
0,0.0215119089,0.1360223,0.0559224355
0,0.0071012682,0.0261156386,0.224386201
0,0.0429415845,0.0596789445,0.0925025061
0,0.010513193,0.00158656451,0.00019352318
0,0.279159821,0.0492160497,0.502000624
1,0.882975332,0.154228192,0.991861524
0,0.231447611,0.000358847748,0.00369251617
0,0.161266697,0.0115047539,0.0124566986
0,0.0953341618,0.0534487757,0.0919983138
0,0.103540228,0.0142827965,0.0016633233
0,0.208959267,0.0984590773,0.150700747
0,0.0357543127,0.275827627,0.00370696274
0,0.0412776897,0.074835925,0.0105102013
0,0.309166201,0.0152104699,0.00612399323
0,0.519474315,0.129854668,0.013361895
1,0.0244689955,0.117873847,0.595425541
0,0.233064596,0.0858469906,0.000209641043
0,0.0116112454,0.063366751,0.000363378602
1,0.282319958,0.85648161,0.873685405
0,0.0174094604,0.0450288426,0.0208964399
0,0.192611548,0.24597782,0.00403210451
0,0.0115930529,0.00346551771,0.0127405166
0,0.206952782,0.0101095986,0.0668140493
0,0.157451962,0.00232676128,0.00350389862
0,0.19113853,0.0940281353,0.0134253822
0,0.0342737921,0.00304951217,0.000323107712
0,0.0469969924,0.00887847466,0.000129182969
0,0.218245453,0.0107744797,0.0265800959
0,0.0359624024,0.0338915968,0.0333590364
0,0.138160156,0.000430736362,0.0577322241
0,0.101625262,0.0231407934,0.000985893331
0,0.0752175585,0.0355433265,0.191163385
0,0.0983946178,0.014395343,0.000376140686
0,0.0752000316,0.0753965104,0.000607242445
0,0.0819703782,0.000393440869,0.0113284505
0,0.180382144,0.00251339795,9.31015553e-05
0,0.161737287,0.0547644898,0.730291508
0,0.0174574172,0.00635886462,0.937584442
0,0.313471669,0.000102694984,0.00167460926
0,0.222789394,0.0354631874,0.0292723902
0,0.189845605,0.00578700662,0.120110037
0,0.0545589906,0.044693368,0.00276926206
0,0.498423613,0.0313904797,0.161115523
0,0.248979162,0.0359038344,0.144852842
0,0.0882988297,0.175241607,0.00490415834
0,0.0686228611,0.0268225297,0.551778492
0,0.44420233,0.0373163977,0.000570228616
0,0.0263287806,0.00785418775,0.0876316334
1,0.38143549,0.267269354,0.860976193
0,0.0279808244,0.0883239954,0.156959427
1,0.130709118,0.855349635,0.617634944
0,0.435083303,0.072864371,0.0898369035
0,0.486985621,0.0355798556,0.00630316613
0,0.377757228,0.00732295787,0.0567626163
0,0.0378109042,0.00445312085,0.403958541
0,0.00843854392,0.00727771483,0.0432895274
0,0.00483154259,0.00581433737,0.00103839673
0,0.0230980573,0.0322372141,0.00513560725
0,0.0246058985,0.314939363,0.202872383
0,0.124717999,0.038264087,0.00426468244
0,0.00561997328,0.000324477211,0.0165289067
0,0.386057044,0.0461768058,0.011187454
0,0.0415846188,0.345066086,0.968068355
0,0.681140491,0.0126537107,0.00249851031
0,0.0274330717,0.00869027938,0.908004701
0,0.0211256569,0.185044878,0.00219430882
0,0.123315993,0.08472764,0.193916878
0,0.0513731025,0.0299789887,0.116583835
0,0.0374345568,0.0918170157,0.00129218694
0,0.19018335,0.424398993,0.00108529541
0,0.0584560892,0.00547170644,0.123302602
0,0.168878806,0.156925904,0.00309458958
0,0.12773439,0.00405747183,0.00264577669
0,0.603371033,0.132051832,0.000482693192
0,0.735047622,0.481834396,0.00565859263
1,0.171414607,0.135464237,0.930978374
1,0.0680617756,0.757674081,0.264621291
0,0.0386642354,0.00482430708,0.00119910446
0,0.452853825,0.00373812282,2.64643444e-05
0,0.445579023,0.0617543975,0.000649585516
0,0.565564595,0.0161443196,0.0670692526
0,0.3067036,0.0473027043,0.024360444
0,0.0546074941,0.831125392,0.0398204588
0,0.0544071942,0.0392323185,0.00917538066
0,0.0156117889,0.00745636818,0.00610462637
0,0.0165933504,0.518746203,0.679851205
0,0.00972512009,0.0366337655,0.0259307462
1,0.332513853,0.342886682,0.657994582
0,0.0712242894,0.0457505793,0.000659039637
0,0.148129562,0.0126556154,0.00742336687
0,0.0581299913,0.190447274,0.0806537112
1,0.56167142,0.149136555,0.277385063
0,0.0278785986,0.106110897,0.070627367
0,0.0108329377,0.0609471303,0.0939814885
0,0.138155846,0.00320161738,0.0291610069
0,0.179754043,0.0108835758,0.000662534188
0,0.0558636879,0.0220394768,0.210658241
0,0.29916288,0.0348030858,0.127317475
0,0.0396338811,0.00443249211,0.000630083752
1,0.0426085988,0.234890118,0.997886021
0,0.128238071,0.534875912,0.185895701
0,0.0867097011,0.00646604634,0.0334310552
0,0.322944352,0.155286339,0.00454550538
0,0.385277009,0.816219878,0.00455452253
0,0.0294831361,0.00314947596,0.672868176
0,0.062481222,0.00373490333,0.0517258258
0,0.146518731,0.0173642577,3.0289813e-05
0,0.0453777237,0.294103659,0.0248776475
0,0.0632387377,0.0376856628,0.709701978
0,0.385493957,0.0570948982,0.000715806202
0,0.0361060848,0.929984782,0.0220613039
0,0.0469419117,0.397483354,0.00547012287
0,0.0979536239,0.533200961,0.00332080608
0,0.00554789772,0.0203330925,0.00239095006
0,0.0523476858,0.0875965645,0.00095568184
0,0.16523839,0.147151529,0.0258286864
0,0.146093023,0.0715366441,0.065832006
0,0.0263777614,0.305448065,0.0915376176
0,0.145179376,0.000953092938,0.632735629
0,0.0903328109,0.0745294131,0.000191768641
0,0.11799866,0.0233953132,0.0114276045
0,0.131556603,0.00469335329,4.37885974e-05
1,0.512835208,0.902505962,0.243059812
0,0.0020521793,0.0155039119,0.0874482695
0,0.326813008,0.500411105,0.000214331867
0,0.160500378,0.00973901174,0.538118245
0,0.38564339,0.00042290096,0.000394631379
0,0.0681977562,0.338226288,0.00366102709
0,0.0242009163,0.142644545,0.716736073
0,0.00801321813,0.0294551839,0.00680238192
0,0.0968874035,0.181716836,0.441993326
0,0.106180222,0.00196478772,0.0052886051
0,0.029153454,8.51277849e-05,0.00995672291
0,0.847728584,0.00928300907,0.00763054335
0,0.00284228771,0.00924075198,0.0488358124
0,0.028971827,0.160786187,0.00950310373
0,0.148968934,0.347011308,7.02729989e-05
0,0.0116484372,0.00140382794,0.00165253787
0,0.0847441628,0.241943956,0.00104884403
0,0.422711693,0.000989347429,0.0013873269
0,0.110711566,0.0208206352,4.48098995e-05
0,0.103652352,0.00665847382,0.0347573873
0,0.0763094632,0.0248493973,0.000116749849
0,0.0429083577,0.0269049395,0.305652124
0,0.12156278,0.0434811164,0.00431555927
0,0.0670479402,0.000367802999,0.0304661146
0,0.496259174,0.0108459762,0.0017414355
0,0.0204115682,0.0194933782,0.00084712467
0,0.0531837215,0.0379814291,0.00183319003
0,0.498995498,0.00300453259,0.0206493367
0,0.0145014384,0.414895692,0.0044082948
0,0.0894752688,0.00479493125,5.09344643e-06
1,0.037796325,0.0162848006,0.830856678
0,0.0183535123,0.560630537,7.27116595e-05
0,0.0103263899,0.00120108358,0.00209011087
0,0.0456209926,0.00317232739,0.00293068907
0,0.0265627659,0.0414740863,0.0688363509
0,0.0702376415,0.00854688432,0.00164899086
0,0.0567079895,0.0188938278,0.00272254588
0,0.156408754,0.0738659032,0.312820376
0,0.184879057,0.234539663,0.00735932867
0,0.0480907728,0.0390637455,0.0287539113
0,0.260489691,0.0029431992,0.0161974881
0,0.39087729,0.0922337355,3.06490797e-05
0,0.509764848,0.0321374246,0.178847205
0,0.0447969764,0.013837563,0.178279949
0,0.0340356615,0.00932311306,0.00104053504
0,0.196429138,0.0074947574,0.904032689
0,0.133114036,0.0257352723,0.00740315734
0,0.338312671,0.226696892,0.00874576824
0,0.0974896911,0.837313583,0.0029244754
0,0.017920113,0.0361419406,0.00760119732
0,0.234006762,0.00274910944,0.001785963
0,0.0551164684,0.0438502376,0.02058981
0,0.137425568,0.708929188,0.00323808844
0,0.179425551,0.00824397284,0.00132673496
0,0.262356648,0.045294433,0.000168734185
0,0.121182911,0.0043544231,0.000258363829
0,0.033393904,0.185111015,0.000740899401
0,0.347121146,0.000569847505,0.0151750142
0,0.239466193,0.0465456894,0.00615218478
0,0.0372979001,0.0304424008,0.0350653131
0,0.54753011,0.0961920191,0.0020236964
0,0.452735178,0.306592642,0.0242827501
0,0.270437752,0.226290865,0.017696465
1,0.138882196,0.910525621,0.903557422
0,0.0100884747,0.0136093922,0.514315459
0,0.324221779,0.0939363386,0.00153772695
0,0.137814139,0.782618956,0.00169146122
0,0.298912257,0.00127232907,0.00200830435
0,0.222908087,0.0160648103,0.00312470948
0,0.249006738,0.131836915,0.0115789583
0,0.0567571066,0.0725311367,0.000217546881
0,0.189263639,0.02006504,0.201140344
0,0.0800398388,0.382371903,0.0343984495
1,0.600941142,0.949591911,0.102230087
0,0.721278878,0.878434092,0.00177103047
0,0.101260863,0.0105547308,0.214034167
0,0.0389706857,0.186800888,0.240480971
1,0.204768994,0.432747701,0.903334918
0,0.00840378559,0.233672887,0.0572856159
0,0.0383443697,0.00853723116,0.186345025
0,0.150180678,0.0268115864,0.00891686027
0,0.0136529534,0.0391254979,0.20790595
1,0.12137179,0.147219106,0.205653958
0,0.111806588,0.0651215281,0.479568493
0,0.00478207377,0.315335447,0.000920105054
0,0.0233305216,0.00116201053,0.0593580838
0,0.0447778997,0.203737709,0.0217774798
0,0.0166986209,0.0413339855,0.000560432388
1,0.657970017,0.263099401,0.968993788
0,0.661490955,0.000616301132,0.00663748494
0,0.0221053765,0.00110853738,0.0573924464
0,0.005119483,0.0903179159,0.00375078326
1,0.523281696,0.659567198,0.932713876
0,0.134437201,0.0165255913,0.50779026
0,0.704991305,0.0341010084,0.605699588
0,0.281608892,0.168941904,0.0511953749
0,0.273240033,0.0455904715,0.00680509395
0,0.310188527,0.0340008775,0.0850808575
0,0.00293163969,0.275771089,0.000154222609
0,0.424917966,0.0841841193,0.028902912
0,0.603475006,0.106227615,0.00198853942
0,0.128744894,0.117483831,0.0160798131
1,0.270065821,0.0169850204,0.0241101067
0,0.0653832316,0.00631355013,0.731444267
1,0.699134179,0.474081962,0.510282899
0,0.0127741532,0.0339237324,0.0446154138
0,0.0177720748,0.433006392,0.425274846
0,0.0770672359,0.0745231758,0.0137978583
0,0.0854627012,0.164031646,0.000309750986
0,0.0201140729,0.00270322899,0.0205094017
0,0.124174583,0.0119693279,0.031652076
0,0.00489747415,0.402699881,0.918270715
0,0.0258201753,0.0386372588,0.00178072747
0,0.0241003615,0.0742170561,0.0552835461
0,0.292292977,0.0253166242,0.0134602256
0,0.472778972,0.085621832,0.0488151232
0,0.0541795623,0.0133265319,0.0485554391
0,0.351287815,0.0597476862,0.318384264
0,0.257450318,0.658935089,0.000435076595
0,0.395012916,0.716572237,0.0312409288
0,0.0686215009,0.000661645473,0.0145851135
0,0.0982518483,0.0648987637,5.8547281e-05
0,0.171630112,0.0436804982,0.00481384173
1,0.3136116,0.125098971,0.336837706
0,0.0765910599,0.0148034386,0.0307968715
0,0.791722652,0.096741133,0.000203857067
0,0.0434957499,0.0397923176,0.0433502413
0,0.0507251081,0.0167487749,0.0158299996
0,0.0607196482,0.0550760965,0.0103395653
0,0.0838777394,0.0978761931,0.0727247327
1,0.527781259,0.90694007,0.468832429
0,0.361372623,0.040981803,0.00143666312
0,0.0121686562,0.00323782115,0.092027576
0,0.00778066146,0.264028207,0.0146481637
0,0.166330531,0.686520794,0.00401461543
0,0.1768808,0.0587878348,0.0143752089
0,0.140777667,0.011256368,0.0676794736
0,0.37154644,0.0311920394,0.000100330674
1,0.252442342,0.342422871,0.279531088
0,0.233062114,0.0392133908,0.0499471578
0,0.0397524045,0.1274813,0.000152823458
0,0.0102281569,0.0763016569,0.117048164
0,0.564237141,0.216189305,0.000750104221
1,0.457754872,0.485328862,0.982872976
0,0.00117417914,0.0043842752,0.00693455361
0,0.0629343577,0.0105408383,0.000219616221
0,0.0231483013,0.0209782169,0.000480585831
0,0.0384839324,0.0316509327,0.0181791207
0,0.00956455323,0.746015619,0.00689445553
0,0.00394552503,0.085351845,0.00766719342
0,0.22158335,0.00688330033,0.0802754304
0,0.207819923,0.00329508882,0.00928372536
0,0.23195104,0.0137367743,0.000835969018
1,0.0216067225,0.839565634,0.881181047
1,0.501968816,0.234767587,0.0295706561
0,0.0873986891,0.103289525,0.00102241625
0,0.0285284608,0.0202686624,0.0861360648
0,0.0355443482,0.00548552872,0.0350808639
0,0.0245088188,0.115021477,0.00515660873
0,0.12939782,0.183586498,0.00487541271
0,0.111446998,0.212282142,0.00947358052
0,0.341973639,0.0429315787,0.00297463467
0,0.0720442972,0.0310862525,0.00548865659
0,0.0334263016,0.0768554773,5.99060674e-05
0,0.0233278466,0.000710015746,0.0135415627
0,0.014276864,0.033300036,0.00156046179
0,0.0219757199,0.0713598046,0.00183479843
1,0.0705481758,0.0315351011,0.908901728
0,0.0445258392,0.0511615692,0.00193748772
1,0.0665418962,0.318005986,0.996598882
0,0.521269259,0.00402445065,0.00224283343
0,0.272637826,0.00440658917,0.535349474
0,0.0279261259,0.0323503017,0.414802816
0,0.36032964,0.0478649618,0.0264923942
0,0.070727797,0.136732354,0.00391012124
0,0.103482726,0.0617953186,0.082314767
0,0.0515320483,0.0654088753,0.00826706259
0,0.0867256632,0.00983498458,0.000307376558
1,0.505773811,0.0627941423,0.941392326
0,0.208148411,0.386437866,0.011808754
0,0.119233859,0.00710141141,0.0670251172
0,0.338252485,0.00656325111,0.0144921579
0,0.00212857784,0.0382667578,0.220786435
0,0.0666112891,0.00400140369,0.000801813765
0,0.0157919776,0.00105404569,0.00257572835
0,0.0109224235,0.392554501,0.0349971029
1,0.121060932,0.00403756277,0.104915493
0,0.0221311357,0.0546436219,0.00165907574
0,0.424468554,0.055497997,0.532679282
0,0.109365986,0.050019683,0.0105859269
1,0.139820029,0.00961171938,0.994601175
0,0.222799153,0.279727171,0.542271029
0,0.400065908,0.0573485016,0.00199280331
0,0.199936906,0.0954047124,0.064144062
0,0.14772147,0.0539766175,0.233851012
0,0.236944345,0.0224257918,0.0235674025
0,0.230143918,0.0719077442,0.0334923599
0,0.390542049,0.0353727113,0.0015267621
0,0.362054233,0.00675428734,0.0514790494
0,0.0681451486,0.0866707209,0.000548731882
0,0.252784392,0.0929829919,0.00123645419
0,0.518939212,0.00459302521,0.00827657628
0,0.0811499732,0.281940182,0.00367039428
0,0.0134029394,0.0034835119,0.00395341609
0,0.0441112095,0.0248376855,0.000396879748
0,0.150888883,0.0181689921,0.0959865815
0,0.0168253046,0.000449830154,0.407229191
0,0.0456917075,0.0399238565,0.046945781
0,0.0846812252,0.0176351468,0.000230772461
0,0.449961235,0.014477432,0.000834441547
0,0.0049682272,0.288473839,0.112389408
0,0.401018376,0.00218588349,0.476670846
0,0.0391305014,0.0366336614,0.282677005
0,0.752843267,0.201224498,0.00555918895
0,0.311011306,0.00730036524,0.012372392
0,0.0648403492,0.000737154359,0.000776833646
0,0.0483340868,0.201498443,0.0135461693
0,0.0391250492,0.798102537,0.267733843
0,0.0939497195,0.104397446,0.00799791499
1,0.59907542,0.376471698,0.998614786
0,0.00836360771,0.000790505602,0.0175869623
0,0.259951559,0.0268861839,0.00043271898
0,0.016330022,0.0490422847,0.015384985
0,0.0285413774,0.765970663,0.04143864
0,0.100685249,0.235963172,0.000781648287
0,0.516936239,0.237358215,0.0605104548
0,0.0201692285,0.413840281,0.301871002
0,0.0516237003,0.0263846422,0.00200334891
0,0.412456225,0.0135569256,0.000627884918
0,0.0050110174,0.0517433341,0.00193452231
0,0.389334059,0.0235953074,0.02973575
0,0.450133644,0.000328126893,0.0019861606
1,0.762367048,0.793513874,0.977350527
0,0.138339308,0.00048665139,0.000187171248
0,0.455171607,0.00297754252,0.0785175334
0,0.10043227,0.0629375415,0.316012826
0,0.121419139,0.0337698872,0.000224541893
0,0.0683289434,0.00126036547,0.0989386009
0,0.656403851,0.00864926614,0.015609638
1,0.212073123,0.301689244,0.998095811
0,0.220167069,0.0303230246,0.00281612464
0,0.228884042,0.381178846,0.138615757
0,0.149143519,0.00617732741,0.019440519
0,0.481535085,0.282682247,0.1411074
0,0.153136212,0.0329377878,0.000829194114
0,0.0607424241,0.0248820165,0.00178358816
0,0.388140307,0.249642797,0.0212255636
0,0.0321936719,0.000839789663,0.00306180553
0,0.106955801,0.24869768,0.0111185504
0,0.00121345329,0.00858787867,0.00308345551
0,0.235845765,0.0114740525,0.000567699163
0,0.0772815405,0.489453406,9.21503444e-05
0,0.122992341,0.001300477,0.0125750023
0,0.1364662,0.0289340523,0.0879378273
0,0.615435218,0.0032056285,0.17196585
0,0.0900611841,0.00286417379,0.0246534856
0,0.0828999946,0.102445769,0.000721358197
0,0.00694824863,0.000532052482,0.058354338
1,0.0801280358,0.00113842445,0.527600779
0,0.0272719316,0.00777147702,0.321157699
0,0.812149858,0.00474435672,0.0142916852
0,0.306455626,0.0957453226,0.000851360224
0,0.0110333626,0.0836550489,0.00160908546
0,0.119615114,0.000343733403,0.000319455882
0,0.107682288,0.00999145103,0.000183233839
0,0.703243042,0.0781146362,0.248961502
0,0.28834668,0.111962895,0.000277606376
0,0.0947777129,0.0116423996,0.0225920458
0,0.123740399,0.0376384175,0.00212735511
0,0.050780266,0.0134165035,0.00623275056
0,0.0183671838,0.368884295,0.00032967271
0,0.370893986,0.022614159,0.0491911414
0,0.720011281,0.00348159833,5.23136954e-06
0,0.270578005,0.00195747062,0.000116811206
1,0.499716797,0.0108684234,0.998415961
0,0.0214312277,0.397561811,0.001930151
0,0.0529173809,0.0550351494,7.69884855e-06
0,0.00467664649,0.00123631239,0.00886127636
0,0.0839109802,0.32605815,0.000141482131
0,0.0982240828,0.0147044302,0.0206534857
0,0.345383842,0.243263813,0.00190143145
0,0.0937202463,0.52568082,0.00147978786
0,0.0618949721,0.00867639982,0.00643115128
0,0.00551112661,0.0190327503,0.155229251
0,0.439420867,0.0606914263,0.127438792
0,0.347534366,0.0228741112,0.985342225
0,0.0216548531,0.522870377,0.0061602902
0,0.080178502,0.0375295245,0.146000557
0,0.0112147244,0.00268836647,0.00262541296
0,0.0821009528,0.0613853609,0.0731131009
0,0.221016992,0.026271921,0.240744348
0,0.0304920407,0.0255906164,0.00194959885
0,0.00853895791,0.0162639539,0.000205901372
0,0.452195544,0.125042315,0.00207616024
0,0.193426994,0.0140879838,0.0214928424
0,0.27584686,0.324687192,0.000604532414
0,0.186979459,0.190540594,0.00283739305
0,0.0944040713,0.631119904,0.0029096442
0,0.0569053641,0.106421735,5.4838415e-05
0,0.0708179876,0.755554672,0.221419791
0,0.00797384442,0.0243833443,0.00921451954
0,0.109255728,0.631133723,0.000813913836
0,0.380552866,0.00180296099,0.000456232568
0,0.00746123925,0.652550555,0.0164269675
0,0.173732793,0.435182657,0.975846562
0,0.1922015,0.0463760253,0.00106299579
0,0.00328109073,0.699970938,0.0107116694
0,0.0619542423,0.0207519601,0.0063072404
0,0.187674726,0.0189884871,0.152037086
0,0.00724052699,0.44621556,0.00812212651
0,0.00801715393,0.0280634192,0.000518838642
0,0.0631579049,0.00490831472,0.000321835528
0,0.0670090284,0.00156138372,0.0881072373
0,0.0577073263,0.00473993404,0.00148238796
0,0.0860341802,0.0238331862,0.0530552313
0,0.0525279731,0.00962577762,0.00625760854
0,0.833830258,0.00610456616,0.000115380909
0,0.239747204,0.000546910867,0.00504124731
0,0.200841759,0.46258749,0.000333418762
0,0.0175237774,0.412964458,0.561410513
0,0.077329872,0.0187541727,0.00291899912
0,0.101351615,0.000666522218,0.000160001191
1,0.0716160056,0.578975072,0.988712167
0,0.747754341,0.0108098412,0.00293792019
0,0.00747217366,0.0116684559,0.00199640623
0,0.176240469,0.0442983469,0.00669403011
0,0.11950556,0.020966601,0.0308469193
0,0.104190347,0.38995805,0.0833019469
0,0.00488334471,0.00456421222,0.933325784
1,0.218792145,0.673472499,0.439408332
0,0.0305816243,0.00365630701,0.0430263288
0,0.0285709793,0.0435253085,5.16236456e-05
0,0.398200392,0.0129521654,0.00987933153
0,0.0335498924,0.0187512872,0.00265727669
0,0.0229518371,0.120144854,0.348817537
0,0.253502852,0.0804179952,0.00130848027
0,0.0222051701,0.00275265467,0.00794380366
0,0.367457371,0.002922555,0.0506278574
0,0.079051653,0.344040583,0.000187531037
0,0.436181192,0.100894629,0.831996617
0,0.144198222,0.331592499,0.0130968799
0,0.0779255081,0.0353775206,0.00177417816
0,0.00841203816,0.000305887185,0.0150202199
0,0.141907784,0.365854661,0.000262173646
0,0.250245596,0.0476043978,0.129354008
1,0.257003597,0.0628643084,0.98780148
0,0.0056914229,0.0225650205,0.00165169492
0,0.266973369,0.0203898243,0.00388530041
0,0.134901908,0.0187941402,0.0357498018
1,0.0902857493,0.977653026,0.672481734
0,0.0833601913,0.00669769664,0.00164383162
0,0.776572869,0.039245829,0.00233081106
0,0.532033856,0.0380471101,3.64808954e-05
0,0.142949812,0.448123567,0.00115544406
0,0.114128624,0.102319113,4.17690605e-05
1,0.647252957,0.380854753,0.00778021508
0,0.308956726,0.0166873934,0.00962182054
0,0.262049508,0.00233339767,0.00392911212
0,0.314878698,0.0953088433,0.221973188
1,0.763897234,0.264097299,0.952449342
0,0.0520950799,0.0634721177,0.0448099892
0,0.0653603267,0.00893795851,8.54274328e-08
1,0.145725273,0.963669229,0.223447954
0,0.249329336,0.00374996137,0.000992928841
1,0.138602027,0.390967034,0.739259581
0,0.409223696,0.0044528466,0.0712256513
0,0.101613598,0.00478438448,4.34957569e-05
0,0.0756338683,0.0245372483,0.0320808457
0,0.00813086599,0.00279299806,2.40330809e-05
0,0.158184417,0.137385136,0.000128229602
0,0.14218385,0.00262394639,0.0195788964
0,0.0151949251,0.0209136215,0.00878478855
1,0.0814653634,0.0133915788,0.947407628
1,0.00932002318,0.175384927,0.997204555
0,0.131172126,0.782831068,0.00212804233
0,0.171414987,0.0173219453,0.000555008832
0,0.0689462366,0.0114277519,0.0203397543
1,0.157516339,0.530584755,0.370088075
0,0.416035066,0.111667311,0.0305732548
0,0.00199614627,0.423658146,0.00046423311
0,0.15950409,0.0102946609,0.0827404736
0,0.0233001376,0.0234022307,0.0894079678
0,0.0368889064,0.346797318,0.00127857907
0,0.202354868,0.00915175787,0.106380324
0,0.00275021851,0.0387527648,2.55338094e-05
0,0.0916958408,0.0260786813,0.0161897852
0,0.0238136297,0.192933524,0.0247465794
1,0.315961529,0.630324107,0.226007973
0,0.0325978135,0.0202973084,0.248346192
0,0.16568248,0.020377382,0.00406350798
0,0.0707599862,0.00183876078,0.0128715638
0,0.138700851,0.239080377,0.0157073719
0,0.178951175,0.0356015083,0.00147819299
0,0.201272047,0.0283597866,0.0369897466
0,0.0793150656,0.000244167617,0.0468813011
0,0.00645851512,0.0058122163,0.00139666693
0,0.00334438334,0.0671396539,0.017186786
0,0.0799977441,0.00552557157,0.693443283
0,0.0676721403,0.0804512799,0.013023153
0,0.398964198,0.0629298385,0.00537034531
1,0.0345902001,0.0311653451,0.928719527
0,0.00331024188,0.0433323457,0.311556467
0,0.146720786,0.104588379,0.00838305308
0,0.0108389981,0.0234005239,0.00139949492
0,0.0101725209,0.0756015519,0.207847609
0,0.0159519025,0.113379992,0.00174854065
0,0.360529057,0.00510439516,4.51126988e-05
0,0.428242378,0.509538119,0.000431390535
0,0.154131552,0.00963734001,0.0526440294
0,0.0367171679,0.0319784022,0.00269819855
1,0.214774585,0.0327434378,0.0643650719
0,0.0371694026,0.294014522,0.123511645
0,0.141530718,0.66488217,0.00100697694
0,0.555032301,0.00158812287,0.385543243
0,0.0184022942,0.00121288235,0.0291438743
0,0.0533364408,0.00364515743,0.00579743677
0,0.104885015,0.412430467,0.00643081643
0,0.0404330503,0.52634895,0.00891612539
0,0.00262025225,0.105291581,0.0628903995
0,0.00222328048,0.0181346634,0.305203276
0,0.237007959,0.0086462622,1.44426154e-05
0,0.0813676534,0.0340668842,0.0117003284
0,0.0102774553,0.161131485,0.0137586782
0,0.333028526,0.00663315681,0.000641873917
0,0.333821814,0.0202817824,0.00992460515
0,0.0605802745,0.413699738,0.00031683073
0,0.417966987,0.0294511819,0.235074648
0,0.114259264,0.0463265739,0.19123446
0,0.184597528,0.00218680483,0.0162846257
0,0.00641678105,0.0503660791,0.00179470518
0,0.225058312,0.0209603742,0.00289893654
0,0.0320008043,0.206190565,0.000491455914
0,0.0668350992,0.231255519,0.0352698993
0,0.00954035125,0.0267140643,1.51335692e-05
0,0.0253172539,0.0105091097,0.0132155503
0,0.0172446421,0.241767477,0.000865636261
1,0.727277818,0.618929043,0.999690031
0,0.201829089,0.0505321016,0.000123796352
0,0.020554596,0.0243660511,0.00687887914
0,0.166509127,0.0696147333,0.00988510506
0,0.110993835,0.1122733,8.19937676e-05
0,0.035768919,0.0136453178,0.154880377
1,0.120983307,0.645362374,0.944509741
0,0.0375798407,0.0126445376,5.57482884e-05
0,0.0206373309,0.0523050944,0.00400856808
0,0.0150700219,0.00782441475,0.145245129
0,0.00738563604,0.0106624865,0.0206414406
1,0.625364528,0.968970495,0.298873372
0,0.154377504,0.00721973474,0.000239602742
1,0.411134964,0.0707085987,0.995443595
0,0.0394783316,0.0234692813,0.107158305
0,0.406214585,0.0316708335,0.0573497175
0,0.00402956862,0.144076592,0.0232947809
0,0.0349990452,0.236717364,0.759288021
0,0.0131231075,0.0116148892,0.000526934185
0,0.00448898954,0.0711321783,0.265209932
0,0.0419363848,0.189433778,5.88747567e-05
0,0.0793671359,0.293176393,0.00929999861
0,0.142790274,0.171384985,0.00315839061
0,0.0217436108,0.00627218176,0.0027280671
0,0.018462513,0.00544411287,0.0808723741
0,0.0263784985,0.00419353921,0.0473889202
0,0.135183341,0.00140590979,0.00593791324
0,0.144913166,0.0294175266,0.0285086538
0,0.0242623139,0.072490784,0.000465017057
0,0.0825203913,0.0213708069,0.158506565
1,0.086291578,0.671160952,0.640687866
0,0.185932109,0.00227628125,0.00836219321
0,0.571386137,0.0212141456,0.0736493244
0,0.0767594173,0.0181348072,0.00356115816
0,0.0243164315,0.139029272,0.000185556784
0,0.0930630737,0.0157907521,0.00221076801
0,0.0681824017,0.370568494,0.0126005203
0,0.193846933,0.0239907949,0.0125224158
0,0.0759892063,0.155813917,0.00883805081
0,0.0867072343,0.019696974,1.74944783e-05
0,0.23729601,0.0112041744,0.00363859262
0,0.0152062473,0.0751245354,0.000537695875
0,0.210890407,0.0107093419,0.0476974806
0,0.0497649658,0.00836298265,0.00250276213
0,0.0150988796,0.1832261,0.00333699493
0,0.506446832,0.0632436369,0.000804180807
0,0.0443636228,0.0127807543,0.289766548
0,0.0166572151,0.0221524056,0.0373065659
0,0.269465956,0.757012441,0.00131363238
1,0.016335568,0.447239191,0.212094824
0,0.0304566769,0.00882184168,0.00108707979
0,0.246795969,0.146830987,0.00127462951
0,0.0822737605,0.00375654151,0.0115234094
0,0.00860444425,0.0243511841,0.00762935057
0,0.428808842,0.0407357335,0.0273478985
0,0.279852705,0.0723368813,0.0141465425
0,0.0255574162,0.00677625832,0.000452504975
0,0.0382513966,0.00437694988,0.00901245979
0,0.0905438985,0.0628181253,8.79844108e-05
0,0.0396889785,0.0302360697,0.0211334904
0,0.0520986246,0.135199295,0.00130067263
0,0.0543274692,0.0033121125,0.00806602985
0,0.287042358,0.102078715,0.000365039982
0,0.189758615,0.149597169,0.000452958346
0,0.071534823,0.553315387,0.00145879207
0,0.0942727891,0.711745707,0.000371647868
0,0.0238939501,0.00505550989,0.00046090614
0,0.111047327,0.0338998603,0.00117389796
0,0.0953296802,0.0478434099,0.0586335006
0,0.0155214029,0.00588659308,0.00705469856
0,0.0266297474,0.422680683,0.00102053291
1,0.323314081,0.876190482,0.68429587
0,0.145761087,0.648223877,0.0249128892
0,0.0513174997,0.0364154505,0.00115965403
0,0.0578293317,0.0980713399,0.00588356057
0,0.0385574942,0.0048477694,8.62746508e-05
0,0.0861241881,0.0318024999,0.0631676203
0,0.139259211,0.000954906857,0.0051534041
0,0.184890456,0.0125762043,7.92471309e-05
0,0.25305455,0.139282603,0.162392147
0,0.0776848289,0.0220574355,0.329748258
0,0.0306247578,0.0302761121,0.0822374192
0,0.322634497,0.00805685378,7.9848613e-05
0,0.161879421,0.189346884,0.0130402582
0,0.0414960068,0.106735673,0.00524206096
0,0.178528187,0.0398683263,0.000562732529
0,0.272194671,0.000932435785,0.199981796
0,0.0271569499,0.229387369,0.00026573067
0,0.0310180482,0.00930694277,0.0475205382
0,0.101016868,0.00284202151,0.0426338315
1,0.795968305,0.985934373,0.877691946
0,0.0123340017,0.276210061,0.0210329904
0,0.17904061,0.00726462899,0.0145866879
0,0.00982774916,0.424538812,0.000431510254
0,0.244437662,0.837055341,0.0160540986
0,0.0112576344,0.343732164,0.00150083684
0,0.0677771287,0.258157099,0.19470907
0,0.0723854803,0.0138463452,0.0151923492
1,0.830956091,0.0472683835,0.654160816
0,0.209729862,0.00584378349,0.0358986532
0,0.0319763831,0.162245029,0.0213034307
0,0.0817420343,0.0728743778,0.0165143776
0,0.0199690115,0.240913468,0.165895682
0,0.141283632,0.549525628,0.000196186602
0,0.0479695689,0.00234358847,0.0368930354
0,0.16788827,0.121163217,0.00594901429
0,0.0221469499,0.0399471176,0.152867132
0,0.1063449,0.248871469,0.228562855
0,0.272002897,0.0618706327,0.00592480186
0,0.0852226239,0.0193449436,0.000283709706
1,0.0751176686,0.957983762,0.66906122
0,0.0487365468,0.0823411168,0.0853093602
1,0.72054247,0.0118689923,0.577986683
0,0.0205221787,0.129623025,0.0633836426
0,0.00985384855,0.195851037,0.727708227
0,0.00270949825,0.56027483,0.000283419253
0,0.281249344,0.20023189,0.0213184047
0,0.0243750584,0.0976626471,0.0023377259
0,0.0427411084,0.016699464,0.0145387513
0,0.0240439526,0.0217917503,0.00552527544
0,0.059516335,0.0180885583,0.000869765212
0,0.144139313,0.00271079173,0.000480137969
0,0.0523273694,0.0706639291,0.000481635585
0,0.95157379,0.0209699532,0.0611219882
0,0.102822193,0.00111049382,0.0303639647
0,0.456925912,0.00545827129,0.000216946565
0,0.0395375596,0.0870057717,0.139397462
0,0.409412735,0.496496934,0.000972781184
0,0.0326607995,0.0163946367,0.00038204433
0,0.396703223,0.219124074,5.03684949e-05
0,0.0219026918,0.0200022174,0.000390465226
0,0.0668579573,0.173586951,0.926294976
0,0.433308275,0.0328085959,0.00460872994
0,0.342753245,0.220595494,0.0142371541
0,0.15335438,0.00615979907,0.00182038273
0,0.0249546874,0.034502567,0.00168157374
0,0.0457798028,0.0515584767,0.015906112
0,0.0762535689,0.0456335736,0.0172660461
0,0.101986089,0.0255997661,0.0142795285
0,0.471439007,0.05051817,0.0457249051
0,0.481120141,0.259372782,0.00762979899
0,0.0453502942,0.00708419211,0.00101781279
0,0.00978196625,0.884409483,0.00160281426
0,0.0351444967,0.0147804676,0.0572784749
0,0.0605772064,0.341052164,0.0148764258
0,0.00703483508,0.220061908,0.00207838629
0,0.0507614563,0.0140051282,0.00186256349
0,0.581207704,0.0160866005,0.000347411713
0,0.312505144,0.0220670621,0.332968606
0,0.0064010865,0.0751458906,0.153765792
0,0.0673714054,0.076663662,0.00081987605
0,0.0298392071,0.0416127647,0.000808618536
0,0.468072063,0.275314738,0.00357028481
0,0.00813256985,0.203084852,0.173211454
0,0.118647088,0.0375786274,0.0850321105
0,0.00719258998,0.289046658,0.232922988
0,0.183149646,0.0269879707,0.641838197
0,0.0307993375,0.00520456111,0.0263108789
0,0.177563934,0.0176130472,0.39123814
0,0.00529773916,0.480422676,0.0897279737
1,0.052504435,0.244245656,0.977714654
0,0.746282899,0.052059474,0.00456120613
0,0.382000332,0.000356283324,0.00376824906
0,0.148690569,0.321052878,0.0238499945
0,0.056209172,0.21489632,0.0405582656
0,0.0175848346,0.271696283,0.544506364
0,0.0617126958,0.107385156,0.0153769846
0,0.0921039016,0.000419886893,0.0374967298
0,0.0883612511,0.0491958827,0.00059703418
0,0.0182372898,0.0228246155,0.00938299392
0,0.00463809691,0.112883115,0.0122065092
0,0.0432511596,0.177532702,0.121196398
0,0.109650381,0.00159995105,0.000685324993
0,0.00468053803,0.158554819,0.406286421
0,0.0727218875,0.0445336851,0.000996565041
0,0.0114711854,0.00178129508,0.0111701391
1,0.526724312,0.0300167332,0.99066078
0,0.0306435011,0.378501861,0.00895237547
0,0.151797146,0.028960537,0.00436119184
0,0.249170061,0.222497887,0.000664132517
0,0.0882576353,0.0722791399,0.0049981886
0,0.115900668,0.0453648217,0.00137089807
0,0.805391378,0.0121415029,0.000878120191
0,0.0801416915,0.232032619,0.00679778453
0,0.130224537,0.0569286635,0.0248971955
1,0.0272100754,0.166986271,0.170749186
0,0.132874085,0.00054778887,2.84640956e-05
0,0.1326118,0.216753241,0.000163118284
0,0.0798852479,0.00191122507,0.082410133
0,0.00443489657,0.00622485331,0.011736598
0,0.0122895622,0.0323784233,0.254630878
0,0.0191718905,0.0281903716,0.0410940612
0,0.717175632,0.00717800336,0.0108346694
0,0.0218759595,0.200710737,0.0523494325
0,0.0608697285,0.0344163995,0.019305191
0,0.24557315,0.0700885312,0.0839299401
0,0.165987355,0.000209657062,0.069083456
0,0.00738210896,0.133719373,0.125109693
0,0.0102713208,0.00960274475,0.040427898
0,0.0785191818,0.0059882634,0.0538846972
1,0.0451313139,0.78604035,0.993810301
0,0.0228425086,0.131897041,0.00402453463
0,0.148661576,0.0160912071,0.00166011293
0,0.0230896296,0.0366320201,0.00139897166
0,0.125854472,0.148768756,0.0374974205
0,0.356453156,0.487002887,0.18306666
1,0.219167695,0.271634376,0.144297924
0,0.0715898913,0.00448302567,0.00428826631
1,0.106695457,0.75334419,0.959823943
0,0.472444068,0.302056472,0.0328143378
0,0.00961565679,0.183704857,0.00451983499
0,0.00268253587,0.480708903,0.294541558
0,0.0240647546,0.287018971,0.0200779823
0,0.0582925147,0.0150447978,0.983419732
0,0.11029497,0.0211861672,4.8812705e-05
1,0.5101402,0.0102501742,0.381116541
0,0.491627571,0.00619078539,0.000276837991
0,0.113420853,0.0210953711,0.0705911897
0,0.382276031,0.000145433163,0.0244567141
0,0.133954866,0.0270443369,0.0912297351
0,0.111547337,0.00128050601,0.00715306992
0,0.295475953,0.0156792728,0.0288402756
0,0.184736381,0.548262669,0.0177356188
0,0.389168733,0.0209506109,0.103610134
1,0.810571285,0.690396765,0.994700157
0,0.0549290013,0.0716061707,0.00131787806
0,0.126009713,0.00363446386,0.183998994
0,0.0391321901,0.00949261477,0.00506537174
0,0.185870025,0.15595898,0.000254682534
0,0.0339238293,0.259069646,7.88467279e-05
0,0.00171598317,0.00377044557,0.0606126037
0,0.0241268403,0.0813041829,0.0406099734
0,0.199586828,0.0091514545,0.0196527842
0,0.137812081,0.0803518716,0.000991789903
0,0.166815439,0.00149006648,0.509693917
0,0.1015169,0.914664174,0.00694256869
0,0.00302374528,0.00327031079,0.00576983239
0,0.0180436318,0.0542885935,0.006031699
1,0.528856622,0.382741787,0.999136865
0,0.451501594,0.028248819,0.00708083678
0,0.00897564455,0.177469996,0.00177415403
0,0.106944566,0.0388018264,0.000575671212
0,0.0824246533,0.126522116,0.0310840015
0,0.213630717,0.0147692953,0.422221901
1,0.404449316,0.628640061,0.532579335
0,0.155100215,0.133322055,3.43223903e-05
0,0.0183758344,0.0557068578,0.009674883
0,0.0259505502,0.000802750932,0.0320000393
0,0.333587358,0.00809500909,0.0484397978
0,0.0541938297,0.000298863903,0.0302246657
0,0.146867087,0.0188304292,0.309272605
0,0.020972187,0.596440556,8.58108426e-05
0,0.172248795,0.000355137103,0.00682979262
0,0.0448028899,0.141177325,0.0560721583
0,0.226293187,0.819292343,0.190985851
0,0.115586031,0.00497555792,5.80174543e-05
0,0.102140662,0.113153571,0.00362978411
0,0.0127864934,0.0112046893,0.00533925083
0,0.0966301541,0.0505859541,0.0993236824
0,0.778515411,0.120031616,0.279508874
0,0.0195618662,0.0236874322,0.00482241154
0,0.0110486232,0.00707947327,0.00475896041
0,0.187188535,0.296394353,0.0237999784
0,0.406639639,0.00376659519,0.0042785418
0,0.354331913,0.0136910943,0.0310781332
0,0.123768074,0.000712017008,0.00487998557
0,0.0115799652,0.15256949,0.0072405994
0,0.0349164429,0.0499330712,0.0285165912
0,0.358173019,0.0521822569,0.000118500551
0,0.111393718,0.103511326,0.00994697988
0,0.552162894,0.00433652801,0.000591218694
0,0.0699769151,0.147081193,0.00599115765
0,0.0666115745,0.00188502623,1.64751252e-05
1,0.34515511,0.988333099,0.707384327
0,0.0580065875,0.0143814345,0.0731221667
0,0.0232664356,0.00660782117,0.264773265
0,0.161186761,0.268072965,0.00306606596
0,0.00691581471,0.252648455,0.00546790296
0,0.0846146911,0.154629408,0.00867270508
0,0.100954944,0.312364726,0.000913844588
0,0.0544820315,0.0235514635,0.00038259517
0,0.166930047,0.046333578,0.111784904
0,0.240727067,0.390113899,0.00257660164
1,0.0541475589,0.0983385462,0.622179838
0,0.0287909266,0.186518733,4.81965131e-06
0,0.0798698628,0.110471258,3.00244755e-05
0,0.00311057408,0.678919014,0.000340962002
1,0.0591361641,0.618905815,0.556162982
0,0.301862956,0.260102558,0.119773219
1,0.366332043,0.989597583,0.950402405
0,0.261397295,0.00682296132,0.00571332385
0,0.191646947,0.0017656056,0.000859859644
"""]
if __name__ == "__main__":
    main()
