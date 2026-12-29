"""等 F1 线与 PR 曲线  /  Iso-F1 precision–recall   ·   pr_iso
沿 PR 曲线标记最佳 F1 点，并绘制参考等值线
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pr_iso.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  均衡类别   /   ember   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  02  正例约两成   /   mineral   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
  03  稀有正例   /   thermal   ·   首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。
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
        "palette": "ember",
        "rows": 620,
        "cols": 4,
        "seed": 1873161187,
    },
    {
        "name": "正例约两成",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "mineral",
        "rows": 900,
        "cols": 4,
        "seed": 1991211609,
    },
    {
        "name": "稀有正例",
        "x": "Predicted probability",
        "y": "Observed fraction",
        "h": ["Truth", "Linear", "Forest", "Fusion"],
        "note": "首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。",
        "palette": "thermal",
        "rows": 1080,
        "cols": 4,
        "seed": 27806415,
    },
]
KEY = "pr_iso"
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
1,0.207475666,0.831593552,0.77345644
1,0.881285104,0.923702956,0.963005542
1,0.497259529,0.956158329,0.988399501
1,0.864817748,0.930132342,0.677550053
0,0.189928603,0.616318839,0.008228799
1,0.768677109,0.777735079,0.906179014
1,0.223832327,0.974368518,0.976510022
1,0.659602602,0.918523343,0.997629433
1,0.177340375,0.581867098,0.879107867
1,0.390607069,0.973566918,0.783583228
1,0.348431018,0.600794338,0.999560956
1,0.71482753,0.804105792,0.885478081
0,0.0298194054,0.0485041885,0.0180929008
1,0.634250477,0.96172028,0.812141844
1,0.988991366,0.97019649,0.979116106
1,0.587960767,0.974638862,0.948564686
0,0.0749559715,0.0152416013,0.0172223365
1,0.694370589,0.716581529,0.970634261
1,0.946898787,0.939449747,0.963051931
1,0.835863524,0.966164369,0.988871755
1,0.54694545,0.660246745,0.757469224
1,0.434754165,0.769753819,0.962604522
1,0.980701675,0.890537647,0.950637321
1,0.604508909,0.268667158,0.968429543
1,0.492428441,0.279305717,0.823610248
1,0.139114393,0.987289799,0.99716909
0,0.171667755,0.289122699,0.398744572
0,0.717314475,0.124075622,0.0501009275
0,0.10739766,0.0232081866,0.160416815
1,0.558803302,0.809183564,0.996047526
0,0.140312455,0.0272544763,0.012255935
0,0.818497404,0.0116795597,0.00350841299
1,0.867380171,0.768855223,0.998500162
0,0.52707223,0.00492658933,0.00624647858
0,0.362863038,0.0735849609,0.0561342248
1,0.493934178,0.946781012,0.995867685
1,0.127306265,0.981305022,0.957946246
0,0.148126035,0.0215623225,0.246317906
0,0.755676571,0.0641043549,0.0323111596
0,0.673878882,0.538034607,0.0344790559
1,0.343730071,0.991159346,0.565952313
0,0.343412674,0.610150993,0.000873608154
1,0.465339051,0.916483585,0.811436843
1,0.334606754,0.776595218,0.684981013
1,0.683901483,0.790227153,0.995410723
0,0.210475846,0.295274279,0.0599154199
1,0.855041723,0.922180754,0.793901975
1,0.569756003,0.734185484,0.967528758
1,0.883086681,0.883620739,0.999597859
1,0.410598497,0.665672492,0.996027547
0,0.501487966,0.355745987,0.0071730308
0,0.243365673,0.012589557,0.0162850974
0,0.398362597,0.588804525,0.0201196914
0,0.0739962142,0.293277235,0.0317323702
1,0.263960538,0.612435697,0.913723512
0,0.497852696,0.508221734,0.000710071251
1,0.622799263,0.807330743,0.991659338
1,0.945996078,0.64978579,0.917417255
0,0.0392574374,0.113584124,0.0408412545
0,0.353468744,0.0184742492,0.126408659
0,0.128069546,0.00453207926,0.0871946239
0,0.20880838,0.344529768,0.0085420587
1,0.269343433,0.893589247,0.89616233
0,0.576544556,0.66478238,0.130090896
1,0.539942359,0.96077874,0.944703157
1,0.430500026,0.893672785,0.353340197
0,0.881098678,0.119295524,0.0547393847
1,0.368552936,0.965565799,0.990872976
0,0.171837258,0.329849087,0.0799580348
0,0.489381176,0.205568637,0.0869760163
0,0.73528275,0.195699089,0.0306043745
0,0.614590975,0.0995534767,0.128670025
1,0.501807438,0.753945022,0.995728793
0,0.391033658,0.144237642,0.00819466769
1,0.624114468,0.632736406,0.595375644
1,0.872405206,0.410374625,0.826460475
1,0.731775393,0.0737884415,0.858385386
0,0.511641837,0.359095787,0.113579866
0,0.645392028,0.38394686,0.515316267
1,0.547069778,0.985375471,0.96449938
0,0.455325085,0.0936031326,0.00586878819
1,0.779309906,0.823042884,0.985056904
1,0.940450727,0.964674828,0.999475174
0,0.862263384,0.341648189,0.884153701
1,0.922716499,0.992089378,0.332458575
0,0.867354829,0.00116485106,0.029224808
0,0.19574881,0.410247685,0.072921452
0,0.68795099,0.303497968,0.126749429
1,0.517800367,0.73237557,0.973278621
1,0.0558936648,0.991463624,0.642243816
0,0.174150566,0.493401016,0.00120473224
0,0.269569129,0.0778796763,0.0165299031
0,0.299677527,0.336573809,0.00756945127
0,0.720248166,0.413222273,0.342433949
1,0.794508338,0.917023365,0.943698364
0,0.173047277,0.259771584,0.124572842
1,0.783049985,0.500994189,0.0588257638
0,0.654762126,0.518172408,0.0541716693
1,0.751491814,0.517844808,0.428216991
1,0.511746339,0.528167579,0.0965687514
0,0.0471477194,0.0209781924,0.000193495387
1,0.321285337,0.0971584884,0.987782036
0,0.629224682,0.0668375941,0.00465201786
1,0.712335501,0.997883534,0.870208837
1,0.60194727,0.950162448,0.989521366
0,0.320729484,0.909160593,0.480017018
0,0.732269179,0.68640086,0.008011452
0,0.794940838,0.134788392,0.423320398
0,0.218286223,0.179519778,0.0627187076
1,0.548066351,0.724819958,0.222249014
1,0.84043424,0.939239437,0.318348399
1,0.235671869,0.798186151,0.952577569
0,0.115492275,0.359568008,0.410945834
1,0.855681173,0.81721442,0.998665396
1,0.604722307,0.321697752,0.707356249
0,0.323562788,0.662896586,0.0243425481
0,0.754705786,0.0964723857,0.00440976606
1,0.498299969,0.788618036,0.976348257
1,0.540253534,0.417779199,0.973876477
1,0.615140517,0.50539549,0.965024888
1,0.822183728,0.928105745,0.959912977
0,0.54694606,0.147964901,0.0197123974
1,0.407707477,0.232809893,0.953156402
0,0.417346818,0.00658712176,0.0162582545
0,0.211711334,0.220086747,0.0401019902
1,0.817344342,0.934809211,0.988910906
0,0.160485022,0.098004057,0.0468756302
0,0.372740653,0.201702552,0.108438904
0,0.452675193,0.13481674,0.00448496403
1,0.806734517,0.447918953,0.998153275
0,0.488694314,0.373396297,0.0299881323
0,0.525592535,0.00659257194,0.0351177104
0,0.712601914,0.737690636,0.000468518573
0,0.282417504,0.759198795,0.0561161812
1,0.693721068,0.799432401,0.530465429
0,0.228181333,0.420911265,0.00910214367
0,0.336350112,0.0380667767,0.00323393813
1,0.674654904,0.999079013,0.842691498
0,0.28104833,0.910393448,0.000970273511
0,0.68860141,0.0947193406,0.0126884267
1,0.108233409,0.997651361,0.953474013
0,0.115369027,0.193760223,0.228893696
1,0.699286228,0.3320257,0.842037207
1,0.889306518,0.623384654,0.909111358
1,0.65129108,0.88452881,0.288622054
1,0.565058645,0.741382459,0.978748081
1,0.123616371,0.825035225,0.984115962
1,0.536010384,0.988624199,0.593402425
0,0.604396617,0.581878306,0.0119501494
1,0.626381251,0.949992931,0.996652291
1,0.783166794,0.966434417,0.21336551
1,0.317513495,0.968033095,0.312722664
0,0.385669488,0.279326724,0.0200893043
1,0.489298435,0.158642354,0.984661125
1,0.313941516,0.506382587,0.998741461
1,0.931030822,0.955109179,0.927124485
0,0.276280377,0.299575843,0.0324457395
0,0.146645181,0.0235910133,0.0621798673
0,0.184908496,0.101275861,0.111790434
0,0.647014199,0.0470999821,0.0794958078
1,0.709510449,0.7122673,0.550256356
1,0.766123194,0.985843286,0.988124199
1,0.631317872,0.825024258,0.900402248
1,0.878951345,0.756978154,0.951301908
1,0.370671679,0.972291394,0.977768423
1,0.768853147,0.318139636,0.988626375
1,0.722832661,0.985194742,0.997834145
1,0.545955102,0.994460668,0.955666968
1,0.297240942,0.87166148,0.891107449
1,0.595346989,0.916965155,0.639729031
1,0.855784357,0.219564139,0.520846347
0,0.0425707483,0.947693162,0.0731826149
1,0.546252364,0.973240089,0.725075612
0,0.559145128,0.290083162,0.188574146
1,0.794856922,0.0883298782,0.894614536
0,0.385448206,0.10142854,0.108550221
0,0.147907246,0.18714447,0.00704460984
0,0.167973327,0.0320780282,0.05241644
0,0.351814992,0.0498698411,0.432090823
0,0.755989861,0.0113039936,0.0590154322
0,0.672836557,0.0131379323,0.00230891626
1,0.32977332,0.829942489,0.998688608
1,0.466869896,0.968675938,0.900321278
0,0.105637436,0.0781578616,0.316441561
0,0.152543102,0.530952632,0.0165203849
0,0.0789396868,0.186542206,0.0609710561
0,0.0684974324,0.044506111,0.866766953
1,0.843379694,0.554275535,0.914752205
0,0.340465707,0.045342648,0.830185329
0,0.359215768,0.124341815,0.00106172333
0,0.666653237,0.386544808,0.130452812
0,0.074805535,0.0307782724,0.00223253349
0,0.110687811,0.0398593359,0.857746607
0,0.662265086,0.644827001,0.117513174
0,0.450154588,0.429123811,0.0105985347
0,0.866450981,0.0110404992,0.00361161693
1,0.888613308,0.834615099,0.997202879
1,0.883742102,0.91812711,0.713079024
1,0.119519183,0.846858687,0.80455481
1,0.575574776,0.945425755,0.893520916
0,0.167504695,0.0186664278,0.0138779456
1,0.925365534,0.389450736,0.960475154
1,0.679227784,0.906017028,0.990319992
0,0.31817686,0.147128915,0.0884057798
0,0.060466327,0.00655676566,0.00878434389
1,0.386004365,0.944669545,0.991112234
0,0.691733211,0.319281277,0.134115802
0,0.470998961,0.0212958587,0.0153252131
0,0.111371635,0.143641322,0.115731888
1,0.449071719,0.898125062,0.515016431
0,0.049849536,0.143667094,0.128768959
0,0.45877496,0.0832322702,0.0403825678
1,0.703695454,0.495540334,0.955796017
0,0.685704822,0.354680251,0.0410672681
0,0.254752798,0.155344896,0.164176088
0,0.418646361,0.0817513027,0.17460283
0,0.409931485,0.13308231,0.0909918381
0,0.537127299,0.0323647694,0.374525089
1,0.348040634,0.821158084,0.995688721
0,0.594638164,0.40592856,0.022688826
1,0.765998481,0.20351989,0.795507886
1,0.434378995,0.989919013,0.98620837
1,0.124985337,0.875200313,0.999618195
1,0.947994106,0.991600577,0.986865064
1,0.582940402,0.644548448,0.998498328
1,0.777195514,0.2400605,0.974439562
1,0.689782585,0.726661607,0.998118023
0,0.526436865,0.203568248,0.509703441
1,0.634734456,0.843512836,0.984251191
1,0.18243003,0.74208333,0.988268201
0,0.220675623,0.0551907191,0.00329382741
1,0.510349371,0.55800834,0.844106263
1,0.567523697,0.857875955,0.965187186
1,0.579587471,0.229375909,0.973775587
0,0.119507613,0.00127999592,0.883847721
1,0.678110614,0.981960073,0.997936882
0,0.561142313,0.313207706,0.00834255349
1,0.454969623,0.8739414,0.984630217
0,0.256153307,0.0881446947,0.100741755
0,0.795946011,0.222991402,0.0678784232
0,0.49028907,0.0543476169,0.0231414142
0,0.899673511,0.0166558683,0.203745681
0,0.348278417,0.173492865,0.444165368
0,0.125800258,0.699335736,0.308834913
0,0.759700059,0.175571805,0.673418919
1,0.888938456,0.539540407,0.939896515
1,0.452573971,0.547111972,0.999649987
0,0.605073909,0.0245193866,0.0124904796
0,0.381918158,0.0167680964,0.0123759752
0,0.235771323,0.0544320189,0.0022833142
1,0.644758031,0.741995738,0.871247044
1,0.421129585,0.951374691,0.849399461
1,0.654976469,0.574942001,0.876031508
1,0.251603168,0.836710105,0.986110874
0,0.680681094,0.460002004,0.562047258
1,0.333003953,0.996288061,0.992232603
0,0.312053861,0.450856428,0.017701627
0,0.247495128,0.37841318,0.115950459
1,0.693038262,0.823200731,0.269867688
1,0.936531256,0.902259471,0.130159586
0,0.207392779,0.270274468,0.0182988508
1,0.260558382,0.894674101,0.828561269
0,0.240538285,0.489120147,0.015447833
1,0.588724076,0.363210853,0.998473326
0,0.304444971,0.181898405,0.407973396
0,0.248438038,0.842371004,0.285529807
1,0.24222599,0.876676774,0.963156815
0,0.462890693,0.0570560203,0.108262708
0,0.0666374602,0.167007348,0.845856142
0,0.129052139,0.355006148,0.0867317441
1,0.626354795,0.994012292,0.846115833
1,0.784834971,0.754863616,0.982009426
0,0.708854863,0.472468574,0.545116011
1,0.346565349,0.696240677,0.447100293
0,0.0417063956,0.00834292845,0.00729671033
0,0.913557486,0.363185971,0.237927704
1,0.851250522,0.993444406,0.958359818
0,0.385349065,0.143586845,0.0214874634
0,0.374532815,0.0324624055,0.0206339463
1,0.834103968,0.333852056,0.863843753
0,0.296520307,0.00996743055,0.0186039946
0,0.384421916,0.107172603,0.0129124472
1,0.704939828,0.890292544,0.996431486
0,0.241037316,0.0612551145,0.0789969068
0,0.144370542,0.321372131,0.0578169633
1,0.718228241,0.934315856,0.967214815
0,0.117417103,0.0784973876,0.644312033
1,0.929805348,0.364391982,0.735963455
1,0.840045281,0.943595217,0.988698567
1,0.768670583,0.427278483,0.777819324
0,0.354834638,0.323729949,0.00873863346
0,0.568187111,0.0860357249,0.282980183
0,0.445122398,0.254830844,0.0125847457
0,0.730836053,0.0120833156,0.0309698017
0,0.139171725,0.140792519,0.0812015483
0,0.384844322,0.701386147,0.0903483778
1,0.98357894,0.930878896,0.988458179
0,0.585489634,0.35395189,0.0380770403
0,0.710016131,0.650429464,0.0958813841
1,0.448724796,0.958203202,0.739598826
0,0.256667039,0.626492251,0.0365791974
0,0.487577657,0.405474265,0.0109213897
1,0.0935330181,0.993154514,0.938188905
0,0.119483664,0.273482567,0.497456911
1,0.0769283043,0.695482946,0.0982642218
0,0.88153969,0.029938003,0.00670072029
1,0.393847325,0.969964618,0.454720083
0,0.522680181,0.442008121,0.0218261179
0,0.0880655682,0.262268785,0.00536418506
1,0.131498864,0.345145066,0.995945877
1,0.946568271,0.976408946,0.992105832
1,0.533678234,0.814606401,0.150194306
0,0.254407417,0.0141458883,0.0587356511
1,0.925951767,0.993207578,0.998214393
0,0.667293859,0.5811704,0.219517201
0,0.634903941,0.294157137,0.00257282142
1,0.973929162,0.904722469,0.994542191
1,0.601245496,0.716390111,0.947313814
0,0.301753239,0.0123536287,0.0183939081
0,0.612078916,0.177277107,0.0871674933
1,0.804438331,0.933172186,0.775286168
0,0.0246325366,0.2371998,0.00865276292
0,0.442471599,0.430737752,0.212323671
0,0.566000599,0.527674621,0.00194274985
1,0.951951622,0.966935943,0.894534312
0,0.228961666,0.769353115,0.512718928
0,0.276283324,0.852335957,0.0317006713
1,0.230635717,0.998229818,0.997294873
1,0.318364558,0.904980874,0.925497347
1,0.770941851,0.139909757,0.998800667
0,0.583452353,0.335149425,0.00230993429
1,0.185803699,0.743963772,0.525597112
1,0.583749198,0.344193143,0.994880453
0,0.103862898,0.273414674,0.0189879922
0,0.68836657,0.395524398,0.672557259
0,0.361443051,0.536512831,0.983964148
1,0.114840989,0.757343408,0.995470951
0,0.466974999,0.000820808739,0.00471500909
0,0.0709235333,0.0319669475,0.00189439267
0,0.294183193,0.0231864715,0.0147660228
0,0.442765728,0.509813349,0.00984458181
1,0.765103616,0.429225447,0.997227859
1,0.793887378,0.842306512,0.903397185
1,0.495594552,0.922991828,0.426464262
0,0.142440805,0.93541993,0.174411809
0,0.266298377,0.414874339,0.40868316
0,0.342325543,0.95057525,0.0727674996
1,0.843259874,0.628441752,0.981624147
0,0.0524329214,0.0262032012,0.468354861
1,0.726442175,0.89584184,0.944774626
0,0.55866697,0.0405123647,0.00916796729
1,0.21544425,0.133590354,0.970964997
0,0.691139146,0.0452168358,0.0337892581
0,0.213382954,0.727130443,0.00107308771
1,0.417027188,0.96038947,0.992440472
0,0.0789478819,0.0189347842,0.406831702
0,0.467829407,0.270969234,0.0066333617
0,0.418866438,0.142238234,0.0144998973
0,0.291534854,0.472064743,0.169322935
0,0.387767315,0.0659933181,0.066392924
0,0.0368251772,0.490383025,0.0891708764
0,0.557146484,0.0339628698,0.0442108121
0,0.147465727,0.424493128,0.039385777
1,0.573684506,0.948151835,0.987797085
1,0.968906518,0.857907516,0.808312471
1,0.449216827,0.745241353,0.959942685
1,0.581943319,0.977021949,0.827267378
0,0.275152578,0.0122149963,0.00481583447
1,0.717176533,0.988868389,0.998991378
0,0.342986082,0.101049186,0.019508946
1,0.966777149,0.959923384,0.999362261
1,0.444594685,0.664014547,0.995079803
0,0.193421916,0.53755052,0.0136075118
1,0.767564666,0.907058767,0.998934974
0,0.226319644,0.252715927,0.145212239
0,0.158287988,0.0336922214,0.78116737
0,0.686025819,0.409059741,0.00623498298
0,0.461160122,0.0463702251,0.291751116
0,0.235505001,0.0521725225,0.110486873
0,0.195031883,0.490724626,0.122768705
0,0.620280112,0.124682736,0.00793195894
1,0.882641678,0.935590427,0.993291878
1,0.70000807,0.403005391,0.309350023
1,0.694747952,0.890743789,0.574006222
1,0.795993876,0.673550313,0.991579147
1,0.483349137,0.573146733,0.871207518
0,0.210788274,0.0171852736,0.00156701145
1,0.10637878,0.982978714,0.542197786
0,0.074334731,0.15434759,0.169786268
0,0.361651391,0.47467285,0.00224990477
1,0.0804377534,0.804962248,0.973356657
1,0.296943732,0.919926287,0.999852363
0,0.281721728,0.106075563,0.205170223
0,0.845926538,0.348887176,0.1316448
1,0.781163461,0.723655086,0.929489021
1,0.718093579,0.318935359,0.753510949
0,0.851695116,0.273001746,0.0101542036
0,0.196968303,0.016070716,0.147298335
1,0.34223115,0.904697918,0.953717344
0,0.478459143,0.0155533836,0.04157509
1,0.87531339,0.704277648,0.605457371
0,0.445053869,0.0382265026,0.333373007
0,0.85169897,0.321206096,0.0248655025
1,0.663342456,0.518175988,0.990140359
1,0.798337063,0.90349105,0.986654617
1,0.9495299,0.612902247,0.992250912
1,0.301512347,0.792714369,0.996616784
0,0.220503595,0.228212449,0.0931932632
1,0.832448228,0.610348236,0.960210329
0,0.64435189,0.0596757321,0.00265322025
0,0.84338141,0.105664667,0.004490587
1,0.888926666,0.989904461,0.949867804
1,0.948615186,0.947539602,0.998926908
1,0.858980076,0.738068081,0.719181116
0,0.0700005876,0.168484927,0.0235494556
0,0.356234108,0.0337501006,0.121581916
0,0.0708880238,0.806266387,0.0151587862
0,0.646909468,0.312955501,0.129159756
1,0.689638065,0.979523281,0.812039395
1,0.214630164,0.585508104,0.982109142
0,0.345158041,0.812920427,0.0259225768
1,0.53817448,0.859351541,0.994757147
1,0.604362286,0.929354255,0.982869989
0,0.115105082,0.00709388705,0.00150043339
0,0.190641751,0.118309509,0.0298315985
1,0.875620511,0.196244884,0.995428852
1,0.788920608,0.502298661,0.989487674
1,0.726705056,0.528932047,0.61373997
1,0.965196642,0.488687003,0.927428295
0,0.755355212,0.931720919,0.0550073484
1,0.865690642,0.884741114,0.996793794
0,0.412649821,0.0610378213,0.0941936619
1,0.747927871,0.944173687,0.482971803
1,0.673272391,0.881789602,0.352572809
1,0.705134912,0.954980589,0.863392182
0,0.221875438,0.433220087,0.000468861934
1,0.885555025,0.0495415609,0.160865558
1,0.418419589,0.874709422,0.900232803
1,0.868889677,0.499256685,0.935116047
1,0.727744982,0.727228002,0.976473586
0,0.195234329,0.0171198082,0.0146024047
1,0.233429319,0.412864469,0.991324832
1,0.495373379,0.908907961,0.924206694
1,0.642544976,0.992149862,0.998547243
1,0.302768704,0.952857881,0.913893618
1,0.62337091,0.936399344,0.296650663
1,0.582990512,0.283170602,0.968294656
0,0.484433086,0.181932106,0.222085943
0,0.539125923,0.344400418,0.0041729857
1,0.641563425,0.916069649,0.926743423
1,0.462197979,0.790804015,0.846975498
1,0.983743519,0.0757850384,0.943870203
0,0.245958134,0.472073802,0.00203917076
1,0.645033135,0.804968818,0.988661438
0,0.575515209,0.102536025,0.151133012
0,0.557612306,0.751400541,0.01027659
1,0.933053707,0.965981565,0.790872357
1,0.693047166,0.652021511,0.973593726
0,0.34210826,0.118101911,0.0589523017
0,0.253683585,0.661556981,0.0140974326
1,0.732836973,0.923837682,0.903762339
0,0.4970127,0.0874282653,0.00788398979
1,0.851780408,0.894199189,0.991848969
0,0.481054524,0.137357704,0.00538914857
0,0.0903321351,0.414721667,0.00684981905
0,0.245079384,0.896826216,0.0124679038
0,0.071375687,0.00860862827,0.146156964
0,0.0318621658,0.133419944,0.0653704065
1,0.881338949,0.774889714,0.998866971
1,0.492688449,0.90010798,0.964348688
0,0.108800266,0.368462345,0.000852966266
0,0.354729757,0.326871736,0.0178909858
0,0.222757409,0.258538178,0.0056198223
0,0.126364444,0.367857036,0.019231058
0,0.134873019,0.607321322,0.713198101
0,0.346858052,0.0195699792,0.0962961791
0,0.200035379,0.107986508,0.242756268
0,0.556420401,0.0485057567,0.103594586
1,0.770139969,0.392592807,0.50604987
0,0.503594057,0.186073652,0.0432136575
1,0.593587556,0.364675749,0.98785225
1,0.505920407,0.955017839,0.395061373
0,0.539574459,0.460212406,0.0131716876
1,0.790357925,0.540185124,0.380280249
0,0.193946479,0.225407978,0.00046576955
0,0.5034463,0.538798746,0.00512366862
0,0.501201471,0.136066957,7.54376347e-05
0,0.237585126,0.387339332,0.0753344263
1,0.698051306,0.572130229,0.999640082
0,0.322732955,0.0363278243,0.0699088131
1,0.966971285,0.708918926,0.920215048
0,0.580193706,0.0353535917,0.075800247
1,0.909321678,0.0389300713,0.987167843
0,0.388420662,0.0336272486,0.00384992276
1,0.604405911,0.307362776,0.965605042
0,0.46454072,0.703653747,0.0374763952
0,0.288964874,0.531809301,0.0261706079
0,0.338819405,0.383068346,0.957704582
1,0.683640926,0.394532071,0.885905865
0,0.787226151,0.282957407,0.135162394
1,0.659699701,0.965674279,0.995306772
1,0.886196624,0.81279656,0.678248123
1,0.405193391,0.150930308,0.908494276
1,0.848418606,0.965624967,0.984217169
1,0.834320192,0.977688072,0.894602258
1,0.494564663,0.54094235,0.576424105
1,0.359132183,0.382692238,0.990789417
1,0.923410766,0.254751435,0.913262468
0,0.0773639476,0.0175156132,0.0027936506
0,0.42636348,0.00796339001,0.0162359578
0,0.118200385,0.084023885,0.39272088
1,0.665883215,0.983536033,0.77874357
0,0.649664574,0.384198931,0.0888916747
0,0.4329587,0.0113562417,0.0621425875
1,0.785045894,0.921182295,0.336431224
0,0.273102764,0.636349518,0.0216457438
0,0.7882274,0.31893951,0.0017161206
1,0.162058378,0.398678997,0.866429299
1,0.826074963,0.850696212,0.733656173
0,0.397375456,0.738243597,0.00258164191
1,0.647217241,0.491485408,0.794914062
1,0.414352076,0.990238735,0.998232783
0,0.522596393,0.141296675,0.109368249
1,0.872869835,0.982538809,0.951721638
0,0.653450254,0.615426434,0.0130811565
0,0.198344235,0.0904493828,0.00204445139
1,0.570217299,0.815102538,0.986944689
0,0.109091907,0.137004393,0.49235135
0,0.332645451,0.0738400294,0.163819366
0,0.0787993502,0.736970446,0.855079306
1,0.313438726,0.626057345,0.62599645
1,0.8508505,0.996020012,0.995247791
0,0.817899657,0.0788974209,0.142207595
0,0.477633031,0.159493596,0.0279767921
0,0.099273976,0.0682133136,0.0107195346
0,0.0628266774,0.0489644951,0.164427648
0,0.629433059,0.574592161,0.00978061398
1,0.369541073,0.990838253,0.998475801
1,0.211698394,0.416906182,0.990433202
1,0.569981576,0.945756336,0.997575397
1,0.409127604,0.5471635,0.952187643
0,0.132194218,0.434585641,0.0127462713
1,0.189748221,0.979802638,0.938578535
1,0.64885535,0.995423175,0.995218284
1,0.687127499,0.910987719,0.903329618
1,0.224002208,0.596426935,0.994617233
1,0.820320538,0.811791218,0.994239327
0,0.466327242,0.11855454,0.265977568
1,0.924042554,0.181643254,0.998198765
1,0.841576753,0.920014938,0.969295139
1,0.672030797,0.719000566,0.559547773
0,0.177582136,0.425500555,0.00295270611
1,0.876486284,0.493305453,0.966563987
1,0.953194255,0.948919466,0.85565352
1,0.286115327,0.623075144,0.568600047
1,0.791593541,0.9819346,0.908775617
0,0.072200555,0.485637257,0.739583128
0,0.92274718,0.115951243,0.000768922212
1,0.837068878,0.899362095,0.988817909
1,0.617965379,0.663216638,0.966040621
0,0.292398016,0.0603745864,0.207481148
0,0.0675142064,0.29710457,0.19841594
0,0.117704929,0.0635244694,0.0183011553
0,0.354920818,0.34640197,0.478841955
0,0.120854474,0.0452188915,0.0925634204
1,0.541128696,0.701908015,0.999134168
0,0.618240185,0.404391172,0.216998713
0,0.80918324,0.285059884,0.238948201
0,0.528919618,0.0509368121,0.0302688973
0,0.650141593,0.0467328208,0.0829287934
0,0.676947448,0.377770255,0.0532687593
1,0.399255199,0.816981666,0.838908514
0,0.347305369,0.512424079,0.0150406101
0,0.289958782,0.394944775,0.146691253
0,0.205500459,0.136738457,0.0280394684
1,0.399064813,0.593206596,0.976449361
0,0.79925045,0.442102075,0.0767744826
1,0.725451403,0.691967732,0.915912957
0,0.741089501,0.918755229,0.253628252
1,0.933361171,0.698658097,0.856811195
0,0.321996108,0.82238214,0.225240194
0,0.127279441,0.45271757,0.166557712
0,0.330615777,0.00278745924,0.0591485488
1,0.347064632,0.850152248,0.998418069
1,0.888032064,0.737460343,0.970801088
0,0.972921111,0.0129329169,0.0042717893
0,0.386030915,0.339311178,0.0257997281
0,0.670100322,0.109818995,0.0290625416
0,0.454729889,0.00622177782,0.0763831756
0,0.375272621,0.171056434,0.00286804137
0,0.659859885,0.265280462,0.13244215
0,0.136397438,0.539520823,0.22988531
0,0.208744813,0.00981025623,0.0293580204
0,0.288586738,0.165979352,0.0226116939
0,0.118372468,0.840804092,0.0328922172
1,0.310036283,0.315872459,0.105426345
0,0.545484573,0.316420658,0.118948933
1,0.194607569,0.748170455,0.930813766
1,0.700781616,0.856943172,0.980252678
1,0.603327262,0.967276751,0.998026249
1,0.349250423,0.868758991,0.600849368
0,0.077176883,0.607062523,0.000585763778
0,0.276762244,0.134603139,0.211585099
0,0.832822699,0.0274372038,0.00336962196
1,0.730472115,0.86934037,0.844319289
0,0.441195759,0.00625336411,0.000970714966
1,0.55589064,0.659298606,0.781625461
0,0.393356486,0.289231899,0.00994347459
0,0.224639327,0.0497558828,0.309540857
0,0.782846203,0.310179624,0.0150119059
1,0.608942543,0.624405452,0.821042167
0,0.235055555,0.0845422111,0.19102481
0,0.0910962233,0.0175621624,0.132000975
1,0.394238362,0.913475277,0.998906324
1,0.498304645,0.529724957,0.998854796
0,0.0535803473,0.346557923,0.0719773415
1,0.746570182,0.823978366,0.804961796
0,0.0747575601,0.0217178042,0.624976053
1,0.510338051,0.629045367,0.990628886
1,0.377154483,0.954291936,0.973243575
""",
"""Truth,Linear,Forest,Fusion
0,0.0625132575,0.0799890411,0.572642342
0,0.505172108,0.0289525525,0.451545992
1,0.183561713,0.0126718625,0.994055457
0,0.0879885027,0.162597922,0.0017886513
0,0.51072089,0.326596847,1.42420882e-05
0,0.0153351354,0.068790875,0.0169146927
0,0.056337637,0.00466552474,0.000587580981
0,0.152488969,0.0243093017,0.00538679697
1,0.0415336694,0.607829577,0.305876177
0,0.0571910254,0.212790624,0.0288034376
0,0.253897616,0.622120089,0.0374080556
0,0.352963055,0.0755399152,0.0235793413
0,0.0523467064,0.0491957989,0.0824639981
0,0.0845546983,0.419184908,0.000156440651
0,0.0621097657,0.00229621466,0.00862138471
1,0.88727352,0.587789642,0.52044076
0,0.156404762,0.134408121,0.196616857
0,0.22350195,0.0546824096,0.0494512022
0,0.138324436,0.0256655966,0.0244111603
0,0.182082313,0.0146871916,0.147625831
0,0.800443288,0.0112461939,0.163801173
0,0.393092686,0.160350344,0.704552613
0,0.280384588,0.104118355,0.170243069
0,0.100231871,0.155998128,0.459971898
0,0.0560377666,0.113450673,0.00178390259
0,0.140062533,0.0375534018,0.3426351
0,0.249115839,0.0357553438,0.002878926
0,0.78560896,0.00519107475,0.00160704182
1,0.533186115,0.161378733,0.873092988
1,0.12713461,0.587821726,0.980827978
0,0.271436917,0.0759167217,0.0407344591
0,0.117786167,0.0982117185,0.169378139
0,0.513442079,0.0044341866,0.0073820803
0,0.54000454,0.0695153778,0.113229463
0,0.119436083,0.174630351,0.063109832
0,0.213317601,0.138104186,0.0250645541
0,0.103041375,0.00212859535,9.90662121e-05
0,0.0592896052,0.638342925,0.000269100649
0,0.488850609,0.0938091003,0.166672336
0,0.0285354392,0.015617019,0.00175681786
0,0.0789835055,0.000894471191,0.120598288
0,0.49367516,0.0290680239,0.00375881816
0,0.146561098,0.38639463,0.110397542
0,0.372268506,0.284080643,0.0218766498
0,0.289226191,0.0376189539,0.022256512
0,0.0166484598,0.0277401373,0.281129255
1,0.614403844,0.605133745,0.836696677
0,0.169006445,0.0633647362,0.00157400031
1,0.74465692,0.976572828,0.884785495
0,0.461787993,0.257577,0.0137957635
0,0.47096842,0.0381275106,0.0630079403
0,0.379606951,0.00737086146,0.00315756506
0,0.52117424,0.015257102,0.000401152153
0,0.247519184,0.318372133,0.0200345464
1,0.783752397,0.391935891,0.386872899
0,0.346630382,0.254143399,0.0934359152
1,0.210627765,0.925688963,0.957228804
0,0.213151782,0.00733492106,0.0241707062
0,0.101659091,0.106837282,0.0871062214
0,0.471529389,0.240792481,0.0137075711
0,0.0310695169,0.12242997,0.00636469144
0,0.104464831,0.763408887,0.0107480782
0,0.0494604922,0.0198120257,0.000799384233
0,0.147554079,0.489207274,0.00100867588
1,0.265725769,0.752902685,0.995660523
0,0.0543865419,0.431557258,0.56339078
0,0.2619672,0.0313851402,0.0202489647
0,0.847960081,0.433882634,0.00159736021
0,0.0512299725,0.194526919,0.0014924276
0,0.237348475,0.438341429,0.000298197559
0,0.424729236,0.0623928687,0.0130408787
0,0.0774463616,0.168211748,0.00299380681
1,0.946229491,0.464170899,0.952550093
0,0.0722694062,0.0100313438,0.0129761708
1,0.109163555,0.460719429,0.671020393
0,0.0791968112,0.501631806,0.0191692708
0,0.704571026,0.0519647147,0.0106517805
0,0.00982918553,0.0491188121,0.0221221959
1,0.940957893,0.675281711,0.922730125
0,0.404216619,0.0942520974,0.00121490663
0,0.523839058,0.1039515,0.39541682
0,0.276109162,0.255602309,9.50384428e-05
0,0.111703996,0.815717193,0.00350824121
0,0.0315915233,0.196773273,0.0388699938
0,0.235926028,0.0489430186,0.267896916
1,0.801631413,0.825809778,0.908243535
0,0.506913278,0.164054591,0.479239401
0,0.386702018,0.0693656204,0.0674303831
0,0.16909171,0.224412962,0.0239493105
0,0.129306288,0.150726618,0.0351179243
0,0.149688567,0.0556501221,0.0127094961
1,0.788281627,0.985411699,0.998368634
0,0.16222517,0.250455372,0.530360399
0,0.524722043,0.0723274349,0.00249583099
0,0.664858606,0.396791185,0.0406267688
0,0.274037821,0.00826354956,0.237627475
0,0.355901233,0.0377774913,0.753145295
0,0.0508731276,0.0541349153,0.00304436909
1,0.638310327,0.358102262,0.755344492
0,0.0294875233,0.365256792,0.11204172
0,0.331835936,0.0139085814,0.000789019723
0,0.826050193,0.042467989,0.00600148207
0,0.0621926363,0.0165594821,0.00312948652
0,0.0551194928,0.119344017,0.00151861939
0,0.578477067,0.0298608195,0.0125065774
1,0.549313428,0.861834891,0.992748025
1,0.425790535,0.943009566,0.00395538544
0,0.0991320806,0.0579618686,0.0261537217
0,0.394756299,0.479178249,0.227046035
0,0.0924452266,0.0127935997,0.0355723383
0,0.0553907149,0.15794396,0.471350705
0,0.0239901067,0.0430011539,0.00761605578
1,0.23493688,0.747880882,0.975659577
0,0.518675905,0.0181087292,0.00266744552
1,0.591465617,0.143083663,0.877853188
0,0.192559831,0.0824739392,0.0433900905
1,0.247220372,0.924945632,0.74557414
0,0.239896043,0.248385184,0.000730432618
0,0.305912772,0.305156849,0.0157771919
0,0.321477958,0.0416943316,0.366312631
0,0.248004968,0.111131151,0.00389356687
0,0.124336964,0.253514594,0.272544615
0,0.0439112648,0.143995088,0.000294994241
0,0.109895687,0.140662642,0.00358855094
1,0.0426701361,0.745396649,0.973563746
0,0.131071959,0.0324784666,0.226932366
0,0.27425143,0.0458584573,0.0855145619
0,0.013177878,0.389905426,0.51308408
0,0.64428422,0.470222802,0.000121752795
0,0.111571353,0.14282901,0.127988466
0,0.206534378,0.00656323379,0.00071994727
1,0.722097435,0.2228573,0.870306051
0,0.451837196,0.191264723,0.0611779896
0,0.472353759,0.0574321823,0.00357394668
1,0.372577911,0.769861317,0.976386967
1,0.282603271,0.986041615,0.214190725
0,0.0174629436,0.025854146,0.00488492274
0,0.0603907636,0.071596126,0.00610097975
0,0.123407223,0.588357995,0.00659729899
0,0.134834681,0.00912553364,0.00370035474
1,0.909296076,0.508831878,0.903300262
0,0.168439808,0.0665624949,0.0295475265
0,0.300178594,0.162148836,0.0280750577
0,0.0890632744,0.864541725,0.0426855282
0,0.389876242,0.0251189038,0.000326348822
0,0.0416111392,0.0276182075,0.817913359
0,0.546056983,0.0121193301,0.0255842968
0,0.171383862,0.342537871,0.00448878292
0,0.151246276,0.0130234939,0.00960513792
0,0.143865733,0.179911861,0.0100530533
0,0.136569195,0.00155765628,0.0600663646
0,0.688272649,0.605994525,0.00174764441
0,0.201001584,0.109891808,0.00153752709
0,0.0239818121,0.0905125688,0.865943833
0,0.181413715,0.81070396,0.0413955708
0,0.303266621,0.101435463,0.000936878711
0,0.0452500315,0.0133787794,0.0884948621
1,0.868267624,0.696679539,0.989895774
0,0.012036433,0.129121708,0.534563045
1,0.676584471,0.870071764,0.135277171
0,0.604612952,0.0117276624,0.00450905759
0,0.455145371,0.0367644475,0.182346034
0,0.151018793,0.0140720545,0.0361225783
0,0.743857195,0.11345372,0.00510965233
1,0.982140417,0.626815815,0.195893985
0,0.0150561687,0.0496177233,0.0106842418
0,0.218037191,0.00831065711,0.0100982748
0,0.373564749,0.0119713318,0.70137597
0,0.0504197937,0.0123168752,0.0127738579
0,0.19793425,0.252154456,0.036405763
0,0.202682173,0.0176357361,0.00258386112
0,0.386688066,0.0397114204,0.00714517743
1,0.753235357,0.896325742,0.454781071
0,0.00454834974,0.120470821,0.0407693744
0,0.273786118,0.446105483,0.086419408
0,0.38133573,0.35253522,0.00911535928
0,0.588422813,0.392682377,0.0010250206
0,0.503468438,0.00362449234,0.108452809
0,0.263607495,0.0113493868,0.00152458914
0,0.534547079,0.00465579709,0.0346831718
0,0.491065418,0.00634913506,0.179121204
0,0.177714123,0.127342284,0.0404900238
0,0.0669006534,0.101028177,0.000989884521
0,0.0361123108,0.00742166575,0.452270976
0,0.0237245545,0.253064162,0.0230603111
0,0.450105085,0.022085914,0.000502269931
0,0.0393706539,0.0542414944,0.0825833109
0,0.0473478099,0.350678849,0.0349966876
0,0.18970921,0.0226332307,0.00705882384
0,0.335116931,0.309889419,0.525358366
1,0.0610774886,0.856941121,0.0163229624
1,0.693042152,0.498468126,0.954007648
0,0.663504216,0.0740228907,0.533425057
0,0.178704629,0.136685223,0.00152558524
0,0.0291051047,0.00495947054,0.000841232596
1,0.501551681,0.67310865,0.999122376
0,0.446861643,0.0486582831,0.000384939375
0,0.107021655,0.0485564547,0.00988768306
0,0.0419875862,0.948310134,0.86130359
0,0.0398760476,0.0340475075,0.0757683461
0,0.0305745289,0.0783416423,0.0768113978
0,0.0479978479,0.0676658612,0.235104005
0,0.0201978297,0.669388068,0.00715696173
0,0.1611168,0.730591195,0.301093346
0,0.127573069,0.228310466,0.246381471
0,0.0739150577,0.0118819203,0.00522375669
0,0.289700079,0.0232871841,0.00437863111
0,0.356681574,0.382080665,0.0106307275
0,0.337442978,0.167842735,0.803827104
0,0.19752779,0.240438323,0.0465333598
0,0.340000056,0.0197256123,0.500141347
0,0.477719664,0.37578986,0.000939185733
0,0.543812519,0.052274572,0.000117633035
0,0.216694325,0.0139290149,0.158898271
0,0.203440664,0.119058084,0.0121249834
0,0.743869759,0.0855974027,0.018834516
0,0.130235687,0.0733525202,0.0703008854
0,0.70211166,0.0083511949,0.0446595607
0,0.149059185,0.216982764,0.00282767677
0,0.142250976,0.131419678,0.0379412527
0,0.0371604858,0.016431833,0.706135309
0,0.444832193,0.682981697,0.000519195904
0,0.0281742331,0.0414081201,0.149830886
1,0.112019449,0.972983301,0.262474541
0,0.191818566,0.104935726,0.000576388796
0,0.169675855,0.064192274,0.00829631511
0,0.0844185627,0.105421403,0.0922453957
0,0.0751372913,0.158687703,0.00258177902
0,0.411320802,0.0172128307,5.01296062e-05
1,0.170131612,0.704736937,0.952088851
1,0.0905616009,0.971595349,0.966845262
0,0.811106119,0.618416923,0.00804807958
0,0.0616613415,0.0927983881,0.000678557995
0,0.114649208,0.0380225382,0.0685826904
0,0.0908224774,0.228891703,0.01650973
0,0.0142935103,0.00165705195,0.342123105
0,0.106595773,0.0389204365,0.467332522
0,0.215963824,0.177146712,0.000229581327
0,0.171956642,0.00883079457,0.886893557
0,0.266471791,0.18368594,0.0179665103
0,0.151601106,0.0372032038,0.246387796
0,0.288263761,0.0684203475,0.0849455403
0,0.150726261,0.0626528679,0.905196117
0,0.116361476,0.0272128195,2.89847959e-05
1,0.174795908,0.930315592,0.60897736
1,0.264455645,0.727020972,0.942304483
0,0.803081594,0.206262791,0.0022375769
0,0.00718393084,0.0806796179,0.175548616
0,0.532367538,0.0551261649,0.000115574665
0,0.120547105,0.00226532772,0.106904561
0,0.126887358,0.0139279288,0.00324574368
1,0.919705471,0.938883489,0.960082694
0,0.0965181074,0.0930716537,0.190060683
0,0.0441438083,0.0883372393,0.00504091914
0,0.0562605725,0.434854485,0.00220491495
0,0.390917614,0.248974551,0.0158925574
1,0.069037534,0.86368475,0.470102338
0,0.343221216,0.165297989,0.17276002
0,0.205940631,0.495472755,0.010171552
0,0.0558500751,0.0235995804,0.00375077719
1,0.103812596,0.995055807,0.127715976
0,0.0662751857,0.121331004,0.0015900194
1,0.362167934,0.193360508,0.989491244
0,0.605476566,0.0144843851,0.0317016425
0,0.838796317,0.76424659,0.0721255508
0,0.0248455419,0.393517523,0.0744263004
0,0.190576973,0.155884098,0.204949449
0,0.184592841,0.142980892,0.894356297
0,0.477896499,0.341044975,0.789519236
0,0.131890366,0.0229224363,0.215137561
0,0.251498389,0.426828558,0.00380971539
0,0.0530683763,0.0447034276,0.000522968706
0,0.223589942,0.00896590508,0.00401246653
0,0.167676127,0.865664647,0.371425962
0,0.186384421,0.0207891206,0.000225374268
0,0.112449905,0.704922651,0.0243525447
1,0.678610218,0.128506252,0.94739699
0,0.374549273,0.0660066059,0.0129202771
0,0.783176278,0.462593109,0.0888755787
0,0.0729370256,0.0505506415,0.0134787704
0,0.136732239,0.208250729,0.00212536203
0,0.380469223,0.719538798,0.0115953657
0,0.47346929,0.109843119,0.014612681
0,0.665663253,0.0994971399,0.0353611807
1,0.500799815,0.409266468,0.961465433
0,0.239040775,0.00431159949,0.781090147
0,0.257682542,0.0709684622,0.00606979098
0,0.10437023,0.101502106,0.00109844231
0,0.125543818,0.0288336513,0.0121655902
0,0.613209547,0.0554488021,0.197201434
0,0.314011081,0.231821452,0.415258466
0,0.0682532642,0.200936836,0.00851865756
1,0.573608655,0.48532709,0.937408101
0,0.752226757,0.355954366,0.0803177942
0,0.24496348,0.014163515,0.0847728648
0,0.124639039,0.0222304757,0.0657477436
0,0.120697132,0.0442469634,0.0169873634
0,0.033416383,0.104229697,0.0502494619
1,0.285732979,0.144168431,0.904251377
0,0.269196264,0.0781101038,9.39980611e-05
0,0.455652249,0.0107415498,0.0126968792
0,0.13661731,0.0014496687,0.0257072525
0,0.183182385,0.0138117772,0.168541808
0,0.0437714214,0.0637690843,0.122866121
0,0.629529669,0.19536657,0.0101777818
0,0.0305796318,0.31942325,0.0110203086
0,0.428347098,0.0477344085,0.00510508123
0,0.0666144341,0.206127918,0.00835572014
0,0.0492951491,0.273301267,0.000592363513
1,0.364409378,0.455771423,0.689711914
0,0.224793687,0.0759867832,0.00300297634
0,0.168529017,0.0888734345,0.0774796367
0,0.110988801,0.745644537,0.21434726
0,0.0609854075,0.0246215926,0.0513024011
0,0.215258385,0.378801831,0.00846513193
0,0.28876906,0.00620393521,0.0628503076
0,0.0903554379,0.224301118,0.0162788278
0,0.0630710057,0.0207201486,0.338385988
0,0.155585909,0.453393488,0.00248774396
0,0.475356487,0.0980204264,0.000109004018
0,0.480845827,0.260011335,0.000719246701
0,0.103784785,0.0109091844,0.0334852428
1,0.900160369,0.746185434,0.996826808
0,0.0253828981,0.462571819,0.00918976743
0,0.580206807,0.0173042642,0.00542617228
1,0.467672391,0.49771836,0.976191651
0,0.681377076,0.468822101,0.202874004
0,0.165233489,0.0429020075,0.123097367
0,0.22339128,0.0152222324,0.00503872209
0,0.771445395,0.00879812148,0.00665322284
0,0.26857967,0.544968348,0.00378745452
1,0.601667474,0.682579367,0.895107124
0,0.503536099,0.00687168739,8.30634808e-05
0,0.465810598,0.0925956185,0.00429872961
0,0.0355250571,0.00262769081,0.0179653735
0,0.122930566,0.039583578,0.00508789517
0,0.0804758489,0.0726908779,0.00355451581
0,0.0446537467,0.0203702796,0.0430949978
0,0.120063892,0.882922347,0.0126268651
0,0.130037752,0.948525275,0.0104115954
1,0.34977238,0.641810326,0.140280951
0,0.0924608996,0.00121977914,0.0442889149
0,0.228451333,0.208726703,0.00657664416
1,0.282642198,0.88510002,0.646650239
0,0.795860094,0.0107506272,0.141128487
0,0.103176361,0.0959089954,0.000485291929
0,0.0568427702,0.136128499,0.00102681634
0,0.764539703,0.0333049951,0.0480347451
0,0.0695415909,0.0740994818,0.942499028
0,0.0882083768,0.141338697,0.365500042
1,0.475248947,0.345261216,0.993091095
1,0.185776778,0.16183317,0.978488137
0,0.213367069,0.00585027275,0.000893203727
0,0.289602621,0.156099273,0.0189420835
0,0.168139797,0.0469292553,0.00269125089
1,0.143820357,0.100712102,0.983184141
1,0.692998004,0.0580671966,0.721583439
0,0.19170341,0.0587671533,0.124426167
0,0.390500038,0.077656799,0.0309985213
0,0.243417432,0.535992881,0.00857381968
0,0.499061411,0.0147416172,0.00900179167
1,0.353079583,0.287656593,0.940403436
0,0.357952334,0.156557773,0.361707787
0,0.402639191,0.0562550581,0.000237369895
1,0.23146344,0.624218026,0.62718171
1,0.519147285,0.805637913,0.92393192
0,0.193664128,0.151248519,0.00287022595
0,0.0691411592,0.0623023318,0.144456176
0,0.0681776511,0.0794389823,0.00885365075
0,0.148450248,0.0257125098,0.00288196302
0,0.0270982698,0.00956434896,0.474357907
0,0.386885709,0.0278603602,0.142585909
0,0.106187217,0.0517520047,0.00184753786
0,0.0959839897,0.214533078,0.0163345095
1,0.525402483,0.472905687,0.440035559
0,0.464159635,0.0669739981,0.132772062
0,0.552005233,0.152573701,0.117043008
0,0.453633623,0.0729154188,0.03308229
0,0.137931737,0.20889077,0.0128518847
0,0.367376717,0.0254537752,0.118901449
1,0.274468545,0.504599251,0.493886431
0,0.0541935125,0.0387567153,0.000445676539
1,0.459709146,0.0774533097,0.0427297331
1,0.502205641,0.0625998386,0.996979186
1,0.579950844,0.451498822,0.798111727
0,0.16300409,0.485794088,0.0328774833
0,0.0309134215,0.150102364,0.0196328213
0,0.0592495963,0.209211673,0.00254719246
0,0.446192443,0.00535498505,0.00441069157
1,0.779943508,0.885269708,0.935926507
0,0.161762555,0.0424799436,0.00203489704
0,0.168570626,0.125189098,0.0329220427
1,0.925341621,0.807072002,0.855469462
1,0.729580668,0.785090023,0.99097143
0,0.510597923,0.0343778775,0.060662134
0,0.0852020477,0.0157552677,0.00350929334
1,0.469400517,0.252337587,0.275979438
0,0.190174627,0.212313901,0.356615813
0,0.00898527937,0.00253196007,0.00763065929
1,0.429169597,0.0544633075,0.981635789
0,0.0116249218,0.846068907,0.874343799
0,0.46416436,0.105230078,0.321868356
0,0.495946161,0.178208145,0.00897868183
0,0.470138479,0.668059752,0.41080881
0,0.178541553,0.0140977863,0.0592469154
1,0.485562384,0.751619581,0.227061721
0,0.106971905,0.0378386755,0.0742718175
0,0.831495641,0.0703002135,0.0220502128
0,0.430419311,0.279705513,0.00228993576
0,0.898613678,0.0700405206,0.0117924354
0,0.11230355,0.329795533,0.0620558163
1,0.641015891,0.735559783,0.972068762
0,0.0797097274,0.578193159,0.598296205
0,0.184406584,0.307801243,0.000718484623
0,0.0353484721,0.0127271234,0.262052724
0,0.117268554,0.0422179458,0.0249939643
0,0.650059485,0.640510632,0.518172374
0,0.0610265899,0.0781928656,0.0229330115
0,0.157275691,0.475534248,0.0152127156
0,0.583285247,0.427910565,0.0103854813
0,0.127131971,0.023940588,0.000589962599
1,0.0646743705,0.866654498,0.644458204
0,0.249202059,0.703248411,0.0455206208
0,0.0165873071,0.00893632768,0.154673445
1,0.532498296,0.585677147,0.273698866
0,0.189500958,0.000794126074,0.0544140739
1,0.331654686,0.965823213,0.138212218
1,0.207032566,0.421638683,0.89882564
0,0.208831667,0.0387133087,0.00157182944
0,0.164317388,0.011843955,0.000100938403
0,0.0448590613,0.0667367982,0.000309184506
0,0.34814715,0.165701374,0.00973561917
0,0.574304344,0.0728296212,0.00155028572
0,0.0296993475,0.033040016,0.00760714169
1,0.228377831,0.549556346,0.965207362
0,0.563532422,0.0403693875,0.00363028784
0,0.446000158,0.865821774,0.00752767359
0,0.732162647,0.0121819313,0.00830357262
1,0.838735056,0.985874756,0.859279202
0,0.81975283,0.737308823,0.264280849
0,0.0255328136,0.0164598769,0.00441472817
0,0.206858656,0.0527415184,0.172441563
1,0.446733258,0.753038684,0.999857046
0,0.369628161,0.0800849643,0.0330983887
0,0.517816442,0.0104630452,0.138507607
0,0.0105203317,0.0715906248,0.0239181027
0,0.0137822831,0.244747803,0.0241148295
0,0.647676296,0.0355401408,0.000289055768
1,0.233223202,0.704369192,0.872896992
0,0.105586977,0.321457925,0.106038362
0,0.132439634,0.224767593,0.00297896601
0,0.285746421,0.950053848,0.0068097456
0,0.122110265,0.177526957,0.0201666312
0,0.0738496226,0.293631399,0.0625009391
0,0.0353580464,0.421569854,0.0190832399
1,0.246300212,0.706462467,0.897158507
1,0.534850778,0.204708358,0.958239493
1,0.55650868,0.970100989,0.939362731
0,0.11255515,0.0317437283,0.00945028063
0,0.240312099,0.00166300768,0.289677091
0,0.243032209,0.12391038,0.00998342847
1,0.0832831914,0.631135781,0.995532172
0,0.245080638,0.0225344215,0.0155271782
1,0.506203752,0.0934633553,0.530067443
1,0.959482688,0.959196995,0.654803069
0,0.436722447,0.286464597,0.211930895
0,0.29292304,0.198241303,0.00146599956
1,0.297240683,0.488997004,0.642202128
1,0.536740639,0.36941715,0.535554116
1,0.339996205,0.989707243,0.959966913
0,0.159680719,0.0120409181,4.38365112e-05
0,0.0995282819,0.0800096437,0.0245754002
1,0.357771565,0.986463884,0.879314617
0,0.227816689,0.870592533,0.02153003
0,0.548866958,0.412289767,0.00585623354
0,0.404080068,0.0261297,0.02106094
0,0.766448699,0.0142343223,0.00946071463
0,0.128297205,0.37571531,0.007109836
0,0.699974287,0.0217992961,0.00692361141
0,0.76879533,0.758260012,0.00550988496
0,0.141956844,0.643509687,0.000604306037
1,0.746700276,0.231970443,0.548418466
0,0.066012931,0.154068933,0.000500814045
1,0.425286655,0.366542182,0.994263656
0,0.116032208,0.122947202,0.0206146523
0,0.487481632,0.713481352,0.0116089572
1,0.352430799,0.904575296,0.618342839
0,0.196601847,0.18841745,0.0247187616
0,0.453555752,0.370563433,0.17129476
0,0.212628596,0.0024805603,0.0925387061
0,0.41941502,0.00466808799,0.0525176548
1,0.349699402,0.916360839,0.931934201
0,0.546227268,0.836571376,0.00457499445
0,0.0671402789,0.0061733226,0.000445812409
0,0.461584527,0.635788279,0.00878569291
0,0.0158833607,0.451553664,0.00985154827
0,0.0326652877,0.0461323109,0.0428446644
0,0.293140654,0.0375754959,0.515309332
0,0.136058745,0.00535224391,0.00435734151
0,0.134786658,0.0973354882,0.217157111
0,0.7682125,0.00103565268,0.0235361981
1,0.531646873,0.990690462,0.997942166
1,0.737134713,0.994702921,0.954845187
0,0.217542121,0.135792716,0.000500622522
1,0.873752115,0.43916559,0.422686501
0,0.496636985,0.507310431,0.112490671
0,0.554807058,0.213803353,0.0595282956
0,0.605264248,0.0195701315,0.011046278
0,0.378852342,0.271569334,0.00248754678
1,0.189374777,0.855734645,0.759688946
0,0.0753709724,0.317433671,0.0364024131
0,0.113375971,0.0105763626,0.0190112269
0,0.391789098,0.197454381,0.0029812869
0,0.294683604,0.00363419306,0.00297100522
1,0.258107855,0.33581462,0.995544373
0,0.214138012,0.021815952,0.00160683123
0,0.144150981,0.271957874,0.000193462006
0,0.151056053,0.0066343039,0.0283140099
0,0.128215243,0.00912753308,0.00762044783
0,0.124550183,0.27559805,0.0598563452
1,0.750352719,0.918385097,0.938644374
0,0.502337485,0.0641359561,0.000770528451
0,0.0397651739,0.0889082487,0.201832917
0,0.361601523,0.214213332,0.339931179
0,0.256756123,0.0156296634,0.318346355
0,0.132476424,0.0695191409,0.0991486286
0,0.488252471,0.742211776,0.00572702492
1,0.077727922,0.882711474,0.864096798
0,0.143500841,0.637498532,0.248807732
0,0.0417785756,0.0320175519,0.00948510325
1,0.573989601,0.924448067,0.856153595
0,0.517447807,0.00735106551,0.226258942
0,0.0176660479,0.00219067684,0.0405177625
0,0.192350432,0.280923983,0.0402446869
1,0.581147806,0.0303682017,0.565962747
0,0.56826729,0.0591237459,0.00658181912
0,0.0776324471,0.0220347267,0.0125040543
1,0.839354395,0.633743082,0.641801084
0,0.691571813,0.0618068593,0.0168305766
0,0.384431884,0.243405417,0.902497699
0,0.0638098377,0.0455529281,0.112776075
0,0.265235609,0.228836911,0.000812438213
0,0.484265226,0.811976144,0.0305978718
0,0.150943502,0.0322354246,0.00770167242
0,0.0216747414,0.965642458,0.0318632573
0,0.0730414737,0.151510864,0.532394324
0,0.0684945839,0.0755338241,0.00727773972
1,0.362091316,0.51923371,0.506456833
1,0.620618834,0.492396602,0.880150051
0,0.233521506,0.0351532297,0.00369161182
0,0.00729096025,0.0419201951,0.098159654
0,0.191996156,0.0859246442,0.046860079
0,0.488291826,0.0803767378,0.00787623978
0,0.624865715,0.005465819,0.0376889349
0,0.207454462,0.12977926,0.582204699
1,0.525810339,0.252506185,0.58131908
0,0.276341637,0.0352051488,0.2179311
0,0.0337972652,0.849697516,0.0110414243
0,0.112050846,0.130164598,0.890698647
0,0.441610649,0.246815741,0.0058239988
0,0.0604808508,0.0701948135,0.247123217
1,0.851780397,0.949827657,0.999367317
0,0.433835298,0.672480008,0.00475657128
1,0.307423267,0.752161175,0.298968206
0,0.181753447,0.708015313,0.556388375
0,0.427840462,0.0829947325,0.0323796861
0,0.467110225,0.196472589,0.0545645266
0,0.352646633,0.773468511,0.0410652625
0,0.149403157,0.0407741422,0.000282671446
0,0.10222325,0.11948433,0.0762957363
0,0.216777379,0.670344445,0.853656272
0,0.18727145,0.187585124,0.00132743129
1,0.786770519,0.835347986,0.0167466562
0,0.541754344,0.0429096479,0.000263398226
0,0.116489443,0.0287579957,3.98523176e-05
0,0.0611738588,0.327588274,0.558286977
1,0.41501049,0.968182489,0.985115287
0,0.560042465,0.161883951,0.00286642663
1,0.863923753,0.833193005,0.987766858
1,0.36473801,0.777537883,0.998455374
0,0.432074016,0.234244909,0.000270691143
0,0.0810297885,0.486675401,0.0365947071
0,0.361435392,0.00471592705,0.0169529996
0,0.19275245,0.0450259889,0.0218251794
0,0.582639376,0.129507932,0.00509399447
0,0.114645495,0.294510927,0.00875029665
1,0.661823162,0.779729834,0.974996
0,0.090414703,0.124317214,0.0714798931
0,0.761635376,0.0058960312,0.000827879348
0,0.0298099025,0.0208074343,0.00260172858
0,0.23487557,0.548728266,0.816494071
1,0.897522685,0.93283332,0.902580161
0,0.211721297,0.0193138899,0.117610607
0,0.0102914596,0.00189214574,0.126269402
1,0.198367003,0.490088973,0.325309945
0,0.44404985,0.315607647,0.174615848
0,0.0790133806,0.00435610053,0.00426113099
0,0.343117282,0.0615701517,0.830546011
0,0.782235363,0.185507202,0.00933956603
0,0.165747133,0.500371999,0.00524459691
0,0.047960139,0.152229967,0.0170364953
1,0.341926806,0.724980845,0.853411869
0,0.159016151,0.246404413,0.135280307
0,0.110930438,0.58447638,0.0856676757
0,0.280487272,0.00684648396,0.00683858666
1,0.0685856987,0.698233133,0.990197848
0,0.265986299,0.00394673829,0.000451357162
0,0.0329455369,0.144707027,0.0420298636
0,0.373308195,0.146178078,0.10149977
0,0.549508203,0.156554521,0.00288588813
0,0.844686739,0.0112313953,0.00197514402
1,0.121513565,0.793142984,0.898019143
0,0.0365185779,0.00200274822,0.369271616
0,0.520220991,0.0348353523,0.00423382637
1,0.551838895,0.667598839,0.968630412
0,0.262353858,0.0135093178,0.145133782
0,0.354076136,0.121363064,0.0474329346
1,0.594803125,0.420140021,0.52305089
1,0.0779853433,0.997356641,0.659951359
1,0.551912625,0.110607371,0.988524994
0,0.0153587859,0.250744468,0.434574744
0,0.103341358,0.012262178,0.0850669717
0,0.344665082,0.102020962,0.000858466011
0,0.116116868,0.0162098483,0.226049985
0,0.218267684,0.385659779,0.0021216967
0,0.0367968405,0.616911735,0.0107332586
1,0.470862431,0.3051416,0.926598437
0,0.138789363,0.642218129,0.835976508
0,0.191169182,0.877667574,0.585678617
0,0.0760793067,0.163581849,0.143278141
0,0.55940207,0.018698104,0.000171240619
0,0.0379345477,0.486037728,0.00226368471
0,0.709684028,0.293687368,0.267280966
0,0.351056796,0.212011844,0.020435871
0,0.609015152,0.364972413,0.0608928015
0,0.0393347572,0.935625527,0.00323695545
0,0.601387151,0.877221741,9.22544319e-05
0,0.4099705,0.0570453883,0.481363315
1,0.0817843362,0.986934844,0.981086267
1,0.839130727,0.940820245,0.694743259
0,0.0811499752,0.0903089386,0.00165522061
1,0.967702256,0.283369697,0.998880442
0,0.594457377,0.585711482,0.0810700805
1,0.854588456,0.569256682,0.999641352
1,0.119729195,0.791178078,0.985390933
0,0.200978605,0.0187151096,0.0199391103
0,0.595325753,0.0838972471,0.133324539
1,0.736260839,0.692373043,0.816574026
0,0.241346832,0.00730281141,0.00033847361
1,0.681617165,0.324738865,0.953211145
0,0.132241047,0.0102590806,0.0353207911
0,0.0392353623,0.564929469,0.0742478785
0,0.210963145,0.0754279459,0.112036539
0,0.0323440494,0.0475543637,0.0159899746
0,0.00928728065,0.458441315,0.117479273
0,0.284139019,0.0285777499,7.5154493e-05
1,0.166270978,0.912332234,0.976652472
1,0.364835785,0.636504277,0.165749474
0,0.0496974555,0.0363258764,0.0222340182
0,0.0553433133,0.0252097449,0.0452244651
1,0.655646537,0.268030792,0.982621707
0,0.200116283,0.0160734209,0.614371429
1,0.357496676,0.824008521,0.902733995
0,0.166431264,0.0149689951,0.00411633638
0,0.0850850883,0.00131919491,0.126197067
0,0.0150887519,0.307278636,0.00176208044
0,0.323941388,0.286054821,0.00126691365
0,0.110105241,0.605219454,0.0318030689
0,0.639402039,0.119907371,0.0591376049
0,0.140777833,0.00106971373,0.0937020396
0,0.101159068,0.283933449,0.0159585614
0,0.149044849,0.0633206364,0.00442956392
0,0.0851254186,0.00396456516,0.0191407597
0,0.45477242,0.101861477,0.00156387887
0,0.0689622968,0.239411245,0.159507387
0,0.412490032,0.0500129797,0.904617681
0,0.408962761,0.00597916725,0.000498378104
0,0.118163406,0.0161957066,0.135198054
0,0.531569943,0.10839832,0.0538665405
0,0.0339796818,0.0436050228,0.0321714516
0,0.0396788174,0.118536401,0.00726383058
0,0.247600636,0.584896356,0.00376665759
0,0.168037404,0.0232017664,0.029258452
1,0.309921653,0.787736385,0.39285793
1,0.83943582,0.546801088,0.554259913
0,0.643502127,0.115765937,0.161784153
0,0.777906007,0.204127568,0.0498127096
1,0.109542687,0.868603109,0.758431006
0,0.109570241,0.0479564597,0.0243692907
1,0.704183511,0.949328627,0.714977525
0,0.330579619,0.000279558272,0.0032085166
0,0.765317402,0.042875652,0.230552132
1,0.259666284,0.904322052,0.85269455
0,0.0716802776,0.0110309071,0.000163167643
1,0.665397567,0.496509461,0.998390053
1,0.400191313,0.893847714,0.996927089
0,0.0282886222,0.808228481,0.00326382091
1,0.169615565,0.970560915,0.853412978
0,0.40326598,0.0256439513,6.12915204e-05
0,0.34110388,0.427678861,0.00128714463
1,0.858464154,0.661047142,0.993896402
0,0.0117803071,0.277789851,0.118952489
0,0.333923571,0.120652141,0.00765996757
1,0.126039222,0.909574171,0.850224309
0,0.202243164,0.304648058,0.000157459528
1,0.117346977,0.76745214,0.468937042
1,0.240473604,0.924593396,0.794091015
0,0.0415557912,0.470166904,0.00108069863
0,0.125114963,0.187438682,4.68197717e-05
1,0.191425606,0.973478756,0.929176577
0,0.215768862,0.273830894,0.000298369522
0,0.0156738683,0.0163735774,0.00919776422
0,0.195949023,0.493120811,0.0335729144
0,0.0883527118,0.0909632999,0.384599723
0,0.0476103479,0.339274264,0.00108264029
0,0.0940766702,0.26865003,0.399164882
0,0.103682265,0.281872718,0.550189212
0,0.0941500669,0.00313680373,0.00702830021
0,0.15642056,0.00264185309,0.190633867
1,0.30587458,0.887110173,0.503009084
1,0.244779786,0.0295701935,0.620276329
1,0.604337595,0.781773076,0.917523134
0,0.216707735,0.00378396167,0.59322347
0,0.282265929,0.0911729212,0.139666741
0,0.0410189385,0.147277244,0.0155031338
0,0.305579494,0.0563458104,0.00652151456
0,0.0320250664,0.0473860302,0.0200785511
0,0.117100876,0.0507294687,0.0015104328
0,0.221234482,0.193215458,0.210106282
0,0.0224798502,0.155246386,0.27230972
0,0.245340841,0.0599695903,0.00229169498
0,0.0812306325,0.0871391893,0.00128743572
0,0.566130376,0.0107376562,0.000102067821
0,0.291644844,0.178724362,6.2692528e-05
0,0.190579282,0.245304199,0.00328032453
0,0.0148180403,0.0040323642,0.00258428945
0,0.14385364,0.142718139,0.0153483378
0,0.0486089437,0.887871293,0.169776804
0,0.418372358,0.039649056,0.0102320639
0,0.264048009,0.0300533773,0.00579965807
0,0.0617201876,0.00472168821,0.00341008317
0,0.0510729508,0.553036721,0.00675493423
0,0.189917287,0.386058979,0.955824958
0,0.122219914,0.185685181,0.657035653
0,0.70541048,0.139938551,0.000984308393
0,0.0690665417,0.494194908,0.00645340797
0,0.750121042,0.0160238563,0.000576090054
0,0.068601665,0.016386715,0.0140214273
0,0.199949789,0.0254975723,0.536016338
1,0.211926545,0.450833842,0.992196428
0,0.00996030878,0.00821939365,0.189404636
0,0.703207199,0.00784511961,0.0100794638
0,0.267995562,0.00642319583,0.00138611506
0,0.269185212,0.0656130315,0.000433218228
1,0.944464493,0.998487304,0.994153713
0,0.176725789,0.0168622165,0.00318858724
0,0.211844191,0.144520581,0.0314972425
1,0.200546207,0.752016151,0.587404398
0,0.271289801,0.10000205,0.00487449896
0,0.731941989,0.446098021,0.0108518637
0,0.0922183688,0.332311974,0.475582728
0,0.468194793,0.688941605,0.0277784031
0,0.529756922,0.817074827,0.0525531015
1,0.155096482,0.768990942,0.974531575
1,0.272326667,0.892901424,0.952328168
1,0.560184708,0.187808412,0.969869131
0,0.0880402591,0.759459684,0.0018486264
0,0.556817805,0.383414602,3.9803931e-05
1,0.533475572,0.884560818,0.438104501
1,0.0788011314,0.111558347,0.817110881
0,0.0547920841,0.0399583553,0.0221326044
0,0.21368054,0.034930349,0.0604071627
0,0.279838354,0.842577492,0.370400121
0,0.0779582764,0.148316317,0.000662412859
1,0.626434211,0.113110612,0.428657297
1,0.0482505048,0.761515601,0.585880761
1,0.0345996167,0.795286867,0.507357552
1,0.826126933,0.361907815,0.737004086
0,0.341545014,0.0494137328,0.168927171
1,0.369943011,0.306285117,0.954003267
0,0.643217078,0.532336609,0.00204085169
0,0.5785572,0.0184033877,0.0172534882
0,0.186796433,0.191820307,0.00453820181
0,0.172515064,0.0270293861,3.9544134e-05
0,0.308092657,0.0869193932,0.0104366329
0,0.113145114,0.186086443,0.0504365621
0,0.649987705,0.0897830207,0.000691307508
1,0.514115773,0.857667182,0.0590750965
0,0.196863308,0.00215786342,0.0900142011
0,0.349961649,0.0519303664,0.000558273075
0,0.0681137224,0.148481062,0.0371684637
0,0.382687407,0.131026574,0.0505842445
0,0.167115647,0.207676993,0.428875286
0,0.129427538,0.689203893,6.45536221e-05
0,0.0973297654,0.0070952236,0.0486750512
0,0.1039996,0.594236262,0.0298026971
0,0.47670988,0.065446163,0.0166508937
0,0.268499172,0.0100596014,0.0014209441
0,0.517587423,0.0923062233,0.00451915097
0,0.0482762235,0.444915858,0.00100180408
0,0.30070975,0.013717829,0.040573012
0,0.162674342,0.024004409,5.74204792e-06
0,0.466238506,0.456158047,0.00739465799
0,0.0149344471,0.0824621139,0.0168406316
0,0.00300769058,0.420912884,0.50255282
1,0.273307369,0.911720475,0.635122557
0,0.050535694,0.0701536377,0.401851861
0,0.484008413,0.0469006671,0.0641544542
0,0.102391371,0.0867021759,0.0112915257
0,0.503941783,0.106491058,0.0107760536
0,0.702966154,0.0546863485,0.175040167
0,0.574741032,0.260809642,0.163412936
0,0.0113154368,0.0702756597,0.00362671637
0,0.00739893158,0.0146223098,0.119456337
0,0.0612457725,0.785423804,0.0183053845
0,0.0613305731,0.0172257815,0.00421782544
0,0.074314817,0.0288265871,0.000587821848
0,0.0294282693,0.0159268343,0.0376724028
0,0.0378202575,0.922704752,0.0422421125
0,0.434037855,0.245330171,0.00106367372
1,0.643525964,0.161422685,0.7994854
1,0.672728719,0.694702003,0.930673308
0,0.28495606,0.104491669,0.00357530662
0,0.58861575,0.142418898,0.0125873669
0,0.137485959,0.058805646,0.00520605291
1,0.499777041,0.765946556,0.114817197
0,0.194976942,0.637133184,0.22784211
1,0.329271989,0.781565783,0.618035329
0,0.287037551,0.0798067631,0.675455852
1,0.363804882,0.782164881,0.633909365
0,0.59978422,0.127880821,0.000974829237
0,0.138253682,0.0444333296,0.00717420885
0,0.396614911,0.0292979568,0.251956719
0,0.0717721126,0.260993762,0.0784698454
1,0.0748446013,0.632020588,0.38190228
0,0.244648778,0.0388320297,0.0137283215
0,0.632676464,0.0335998744,0.190612226
0,0.0270503621,0.270154718,0.336440166
0,0.188465219,0.0570843363,0.123353147
0,0.584942861,0.043892803,0.0399101931
0,0.424616264,0.0549649946,4.69628694e-05
1,0.133819034,0.582566766,0.944616615
0,0.0429129773,0.0759987152,0.00135752005
1,0.631072994,0.215471508,0.998514334
1,0.443737999,0.665374482,0.987178757
0,0.315374214,0.0355319094,0.435057462
0,0.517698156,0.0041656676,0.145630184
0,0.0193066951,0.0229935272,0.000614899573
0,0.0981646246,0.15078701,9.94470852e-05
1,0.253733719,0.883210503,0.22831061
1,0.146216555,0.742289252,0.904341273
1,0.731778254,0.95396915,0.605647303
0,0.0711615885,0.311931603,0.808454069
0,0.341705549,0.553343168,0.00450281156
0,0.176010907,0.0168791381,0.000626062264
1,0.586817629,0.975725108,0.775715213
0,0.10764309,0.00159537528,0.0172167967
0,0.310566709,0.0436091499,0.0240447479
0,0.0980426544,0.519661398,0.00535534873
0,0.154419923,0.102172609,0.0758110619
0,0.0770022774,0.0839891405,0.0418918547
1,0.124930613,0.993792611,0.853852594
0,0.307938873,0.0590310603,0.271142267
0,0.854580732,0.483186009,0.0119567926
0,0.158354981,0.0322426075,0.0203787293
0,0.133049789,0.0348304336,0.0208674928
1,0.150468896,0.617542409,0.92915908
1,0.34132499,0.778638447,0.636793368
0,0.300309388,0.0843131496,0.00456094308
0,0.195779093,0.0270423994,0.0648490987
1,0.699073221,0.998285314,0.223977162
1,0.716425219,0.757041902,0.461616185
1,0.286559204,0.974959138,0.893440165
0,0.0772980169,0.00612313247,0.0244739189
0,0.490152497,0.0240374475,0.0341618164
0,0.232524118,0.127874102,0.1822451
1,0.833561446,0.627748177,0.0621286572
1,0.615453102,0.95075723,0.985943906
0,0.201246518,0.0147211952,0.0993615265
1,0.275605241,0.534292287,0.976137618
0,0.143348824,0.00879259338,0.00533935326
1,0.592519233,0.616614914,0.860396683
0,0.0548794201,0.264223102,0.294735097
0,0.295375855,0.928051603,0.0649159713
1,0.466957992,0.594652873,0.69791607
0,0.468983755,0.0127338598,0.218472465
0,0.0559335918,0.0321712141,0.000798731046
0,0.0259296299,0.371684071,0.00161585341
0,0.039696282,0.0343942826,0.000585337178
0,0.300694192,0.150008895,0.0311619705
0,0.0112829726,0.106441337,0.051442084
0,0.311430502,0.0607961593,0.00107366086
0,0.0708680598,0.0393542008,0.0348727042
0,0.134879381,0.577908745,0.00548331308
0,0.188494456,0.642756638,0.18650873
0,0.285043565,0.0936416402,0.146557303
0,0.237068901,0.236368503,0.0478747866
0,0.403462008,0.0307446238,0.0577431786
0,0.447269026,0.425169582,0.00809670954
0,0.348285547,0.274885094,0.00163906523
""",
"""Truth,Linear,Forest,Fusion
1,0.11260619,0.169617809,0.0263646355
0,0.0463651063,0.0504018515,0.177297003
0,0.200457637,0.0127486564,0.00210172405
0,0.411349667,0.0685979516,0.00031667264
0,0.0939067898,0.00191999551,0.00434829014
0,0.00465683216,0.0474224163,0.000121869047
0,0.369660501,0.0193854645,0.00587250804
0,0.198770068,0.0318216016,0.00349690741
0,0.0610118573,0.0271349746,0.117452723
0,0.0359075792,0.0106422861,0.00111608538
0,0.0101455381,0.00416097005,0.00117001939
0,0.0390588513,0.0024256427,7.20208967e-05
0,0.0460289729,0.00111648217,0.0065331251
0,0.0261899956,0.00871228408,0.00669137508
0,0.219282283,0.00708939629,0.065439512
0,0.0287635287,0.0500802745,0.00275579077
0,0.0739481489,0.00815495288,0.208974874
0,0.133926627,0.0140395133,0.00802196313
0,0.156121587,0.00322999808,0.0255286471
0,0.0338015218,0.369532708,0.00091253777
0,0.0227934187,0.273900727,0.00563334043
0,0.0414303826,0.00165236173,0.0225070803
0,0.145841034,0.00101895129,0.262432503
0,0.036130797,0.0163843001,0.202376912
0,0.103871621,0.535192574,2.36048552e-05
0,0.019460796,0.0201203515,0.0639830504
0,0.0335120325,0.0113516203,0.0154912998
0,0.0215726471,0.00149604003,0.0590496416
0,0.0366669487,0.00541270379,0.00188089002
0,0.0184423463,0.00100922689,0.0452044453
0,0.0565768434,0.0161392561,0.00536383957
0,0.611233047,0.00447521734,0.069953758
0,0.0607743496,0.000884856228,0.000128887805
0,0.00397001792,0.015740151,0.00727570064
0,0.721541336,0.0974493519,0.0308052563
0,0.00734536805,0.178679118,0.000657278848
0,0.305067296,0.012068633,0.00090144558
0,0.0745928773,0.496152655,0.22882002
0,0.531313344,0.0239160647,0.200847616
0,0.56602115,0.015624112,0.98643639
0,0.00125814225,0.000209839185,0.00475594333
0,0.0126103293,0.0112640316,0.00206903114
0,0.738781221,0.00603146979,0.0535108084
0,0.416660133,0.177496481,0.0143543975
0,0.508713994,0.168627355,0.0368075419
0,0.0197970747,0.0322514849,0.00236428022
0,0.197273754,0.0624123253,7.68996857e-05
0,0.00660202227,0.00108897599,0.0301952159
0,0.127728147,0.160307293,0.0134668731
0,0.305475776,0.0309225598,0.0275802607
0,0.0276494682,0.0515820253,0.00102336109
0,0.0367942096,0.175290631,0.103641772
0,0.167220228,0.175965018,0.150247874
0,0.155382634,0.00341042441,0.000209282556
0,0.151011808,0.00395252974,0.0124280705
0,0.0625288315,0.210622157,0.891296232
0,0.0153729166,0.0911342468,0.0342758369
0,0.0623238715,0.508506357,0.0083396752
0,0.0129326012,0.0827914984,0.000897419449
1,0.773690331,0.61964441,0.529583656
0,0.192164233,0.805954719,0.00120187099
0,0.162505268,0.0127285971,0.0879617614
0,0.143004286,0.00133642613,0.00312496044
0,0.182023646,0.152640532,0.000341235048
1,0.13884226,0.620050248,0.99709466
0,0.408946203,0.0227824529,0.000242287816
0,0.109981295,0.725782797,0.00139064986
0,0.0923173498,0.00533028403,0.0068133229
0,0.192006511,0.138458903,0.000125174909
0,0.195871747,0.00692389959,0.000949463259
0,0.161469239,0.0304092186,0.0067405422
0,0.0475444653,0.108347055,0.104883828
0,0.0743151316,0.0175611991,0.00395860194
0,0.146735701,0.673368789,0.297973546
0,0.226013146,0.0164089466,0.856423898
0,0.654793809,0.00920869972,0.017844913
0,0.110016859,0.0448821706,0.00795221796
0,0.0476626949,0.0157325092,0.470338433
0,0.0729121426,0.0322187647,0.0114545552
0,0.162928116,0.344549101,0.0179060465
0,0.0743758105,0.0847204468,0.000170808177
0,0.0713554564,0.0857291368,0.000129776267
0,0.621040628,0.300427526,1.33207343e-05
0,0.0184779065,0.00678927979,0.106003476
0,0.0267074081,0.454291577,0.00961042867
1,0.256525995,0.155380486,0.0657027583
0,0.126178367,0.40160384,0.0149836377
0,0.132408621,0.00510001682,0.000735708464
0,0.0397102167,0.0168722099,0.0881378254
0,0.0343065202,0.0200976963,0.011480626
0,0.059536359,0.174766531,0.00044112764
0,0.10915017,0.023729819,0.000286052105
0,0.234922389,0.234323976,0.00496639068
0,0.199459821,0.00422411058,0.0050682123
0,0.155720503,0.0466066136,0.00226720232
0,0.0293171442,0.103953731,1.12424575e-05
0,0.0395784342,0.369046278,0.364434515
0,0.00617837424,0.189488737,3.55044067e-05
0,0.63371138,0.035614079,0.00586103852
0,0.0473737676,0.0283007512,0.0181399838
0,0.248926868,0.256949501,0.00898659028
0,0.0678458028,0.00201967928,0.00124723262
0,0.124513483,0.0011588014,0.000596331999
0,0.190367862,0.0257988335,0.0212013702
0,0.0437158829,0.00184726155,7.40997904e-06
0,0.234309786,0.00159092728,0.00433607084
0,0.0745800702,0.0669500043,0.00809280342
0,0.00619576195,0.125154757,0.000104555905
0,0.170887524,0.0266398103,0.00325824877
0,0.16866576,0.330536866,0.00480526305
0,0.363006529,0.0118966789,0.0114645579
0,0.184150715,0.177985503,0.00218172895
1,0.545401149,0.692048143,0.224130408
0,0.182214751,0.0181658729,0.000137898035
0,0.0327654909,0.00827191964,0.00129008902
0,0.122933124,0.0029835,0.18978286
0,0.278332714,0.00951397375,0.155941143
0,0.860592903,0.296375693,0.036037118
0,0.181889051,0.0119132566,0.0029602912
0,0.00591225413,0.117348606,0.00121154409
0,0.0561020797,0.00183557442,0.00780681352
1,0.508354479,0.568490088,0.984088206
0,0.0619088698,0.0343165086,3.08962553e-05
0,0.131861494,0.0665524212,0.00144515161
0,0.0614275804,0.58325035,0.00391086131
0,0.317447126,0.0970575551,0.000429925504
0,0.175963477,0.00535943546,0.242686763
0,0.298770266,0.131151353,0.000881440627
0,0.17826776,0.0825844773,0.329831847
0,0.106531304,0.0107478931,0.00355185095
0,0.0176391116,0.120955123,0.0791746336
0,0.742810124,0.0307581847,0.00293094357
0,0.0973221296,0.072086203,0.00261765236
0,0.0379383692,0.0194846434,0.00214719961
0,0.437199862,0.27596073,0.0311132105
0,0.556782245,0.0787309986,0.0704135775
0,0.129063809,0.124254085,0.00177878499
0,0.0132899156,0.191575142,0.00542788607
0,0.0193469926,0.089084016,0.0301490031
0,0.177973371,0.0540665291,0.000221942996
0,0.0260352,0.0167672763,0.00884527713
1,0.0676765067,0.256586638,0.171385109
0,0.423674958,0.0647520625,0.484975911
0,0.00895910524,0.00349904624,0.000681679641
0,0.666945126,0.0100150706,2.09998732e-05
0,0.230864474,0.0354447848,0.000570470358
1,0.80306956,0.687390894,0.716411632
1,0.135403326,0.0790955589,0.907984061
0,0.0471067148,0.085713897,0.00060515254
0,0.413424483,0.00242813655,0.309204518
0,0.276551967,0.0905065392,2.77498942e-05
0,0.127902824,0.00855811621,0.0237124545
0,0.0412221237,0.0010421688,5.55531672e-06
0,0.159197619,0.293129487,0.136039009
0,0.0452293042,0.0200236261,0.042667246
0,0.240560779,0.000286813281,0.00932669204
0,0.00414301125,0.0309891216,0.00265799583
0,0.135085602,0.00190968084,0.317440503
0,0.00595521319,0.163879816,0.00193497977
0,0.231060239,0.0118826043,0.00155413089
1,0.885605856,0.116684471,0.259481194
0,0.0822474111,0.0262882765,0.00481034063
0,0.0588359305,0.109380794,0.00488406092
0,0.00476988523,0.00235332595,0.00870932433
1,0.627719852,0.38186645,0.988769824
0,0.316725434,0.00385806051,0.000423361145
0,0.0688636962,0.00433133764,0.00056247552
0,0.0131637672,0.0119962317,0.202492638
0,0.386732151,0.223129244,0.00220359455
1,0.170200806,0.21803475,0.995924515
0,0.0322598743,0.0583479116,0.000563006603
0,0.13731112,0.00504666688,0.000363202118
0,0.319016885,0.0542233052,0.779710581
0,0.0499393754,0.0398456858,0.00344127611
0,0.909042715,0.029927743,0.0553681475
0,0.231213754,0.000293445587,0.000966230018
0,0.0105946418,0.103897033,0.00102092204
0,0.16054296,0.0309081471,0.00154098393
0,0.013740954,0.571378056,0.0147598764
0,0.0407616922,0.123884189,0.580631697
0,0.0144843399,0.00327236278,0.000835701297
0,0.029966168,0.231975826,0.0159136573
0,0.303966849,0.0070128684,0.00222215352
0,0.59485752,0.0250939167,0.00894268852
0,0.0578353709,0.166058728,0.000310051032
0,0.0239464215,0.0199573418,0.197335493
0,0.140644417,0.00643886009,0.0849497223
0,0.0459298906,0.0201181322,0.000358603583
0,0.0371815622,0.165677002,8.6921887e-05
0,0.0356201366,0.0260126727,0.139457113
0,0.106092404,0.460078378,0.000158527219
0,0.00562309011,0.0544801555,0.00196254435
0,0.23701796,0.0873191463,0.0325762621
0,0.568593043,0.00209932249,0.00985918877
0,0.0397794811,0.114791328,0.00816830422
1,0.750538543,0.624530567,0.0143110111
0,0.352290898,0.210575853,0.000161818229
0,0.105908773,0.0547388029,0.00576945307
0,0.217703225,0.000502482973,3.06300938e-05
0,0.112744244,0.091108644,0.00502064895
0,0.338089027,0.00966660742,0.00890400306
0,0.485715005,0.16238303,0.00248402729
0,0.603785385,0.0524586928,0.485669741
0,0.117973268,0.00141790944,2.22916963e-05
0,0.311683184,0.0881732393,0.00475190746
0,0.0125105873,0.691469223,0.000295955708
0,0.0979171506,0.0317033291,0.0012171656
0,0.167783635,0.0193645704,0.16755946
1,0.347112459,0.210072687,0.873181714
0,0.0676586074,0.158453406,2.64636952e-05
0,0.602033117,0.000260932464,0.000216460975
0,0.243052475,0.196487725,0.00488108859
0,0.252842762,0.00160392086,0.199473364
0,0.0129125143,0.188039811,0.00442723714
0,0.0723363304,0.00720405732,0.0886624277
0,0.0408536195,0.00548415937,0.00394856211
0,0.0130835431,0.0848557659,0.070474597
0,0.0105060152,0.0603992868,0.215817177
0,0.0494553773,0.214648991,0.0973445313
0,0.0821215481,0.0464213441,0.0125194911
0,0.0582069165,0.0487246011,0.000566453669
0,0.00280291432,0.00107418864,5.82495939e-05
0,0.0120186121,0.0353040882,0.135833024
0,0.123280715,0.00186049936,0.00299667708
0,0.0173704666,0.00524167005,0.000344500696
0,0.0531153416,0.00705125783,0.0130165879
0,0.23437125,0.0529213895,0.00456535664
0,0.311987507,0.0047571096,0.567382627
1,0.0545058382,0.979608849,0.0961523676
0,0.0159532252,0.0529893622,0.0188718408
0,0.0193736017,0.00116481168,0.00134087555
0,0.0356659066,0.00172521076,0.672193784
0,0.0804381693,0.258377965,0.00147829043
1,0.49900446,0.184784424,0.17721353
0,0.0761850422,0.0545452647,0.0134183859
0,0.0702056825,0.0469484564,0.00511704989
0,0.0857181505,0.0442749572,0.0140371763
0,0.425980633,0.0154414044,0.000202578333
0,0.0855017686,0.191075994,0.13324338
0,0.039691799,0.00267398621,0.00185423938
0,0.264637857,0.281640439,0.00694062633
0,0.021250977,0.0383564489,0.0873282414
0,0.114980743,0.00800854241,0.00378931049
0,0.107456893,0.0860908319,0.000207006752
0,0.124405994,0.000490666108,0.000144752243
1,0.465388983,0.0690421602,0.0741915029
0,0.194207164,0.00274980378,2.76264982e-05
0,0.1982369,0.572944644,0.003289706
0,0.0940800702,0.105558321,0.00098127181
0,0.0222505301,0.00551124051,0.0879804096
0,0.0121947462,0.301092625,0.0958967092
0,0.00414199377,0.551159164,0.382681412
0,0.323215055,0.036155972,0.00241985641
0,0.881631885,0.00194177211,0.00388367477
0,0.329747089,0.774861961,0.00569098645
1,0.187710785,0.0702899647,0.802324752
0,0.153279192,0.0121738479,0.0235008121
1,0.162335314,0.427748285,0.665888756
0,0.234539899,0.0136463918,0.0222117215
0,0.0540558394,0.010323176,0.00986685986
0,0.031903696,0.293300785,0.000386813705
0,0.00981346789,0.0447998956,0.000306793986
0,0.00861543167,0.127872714,0.223429768
0,0.0970621802,0.0154699245,0.00238037484
0,0.230473913,0.0278764115,0.0135206316
0,0.00883632618,0.00631986127,0.000142248585
0,0.11707751,0.00881284392,0.00953351933
0,0.0166275617,0.0117701636,0.582997294
0,0.754520325,0.00523804781,0.0218204277
0,0.0367919634,0.127430476,0.114084396
0,0.106424064,0.435392702,0.000526522574
1,0.332855314,0.797828895,0.54665634
0,0.0178098761,0.55761653,0.0391501736
0,0.162205594,0.12134495,0.00136381417
0,0.108049421,0.0863863804,0.00190836096
0,0.00800523473,0.00767236531,0.000515991595
0,0.161224348,0.00139382254,0.0063396416
0,0.15695442,0.551707292,0.0483337023
0,0.104009272,0.179313837,0.00149139831
0,0.413984188,0.000997227013,0.000721549096
0,0.105030199,0.0128366398,0.102030299
0,0.281065112,0.00822539747,0.000107124155
0,0.195764303,0.0142494687,0.00145024401
1,0.095256452,0.482573132,0.0237642462
0,0.0189143492,0.917176318,0.0789612046
0,0.0766550314,0.0192228347,0.0231086716
0,0.048529609,0.280449769,0.372901684
0,0.0106413955,0.0815743245,0.0116116503
0,0.0862399058,0.166656207,0.015364776
1,0.534788679,0.474320572,0.903815892
0,0.426682407,0.0362031169,0.0100897532
0,0.0414907403,0.000764537383,9.66946006e-05
0,0.131804098,0.0383624068,0.000317390174
0,0.123479837,0.0757045546,0.00308038375
0,0.0235134594,0.0734359366,0.148626641
0,0.914250081,0.00255548968,0.0738811819
0,0.0456983552,0.0040799105,0.0773136929
0,0.165938627,0.697098314,0.0111501777
0,0.0786019173,0.0429943724,0.00172908504
0,0.267010168,0.0715075212,0.00138324026
1,0.203973097,0.202489843,0.498916032
0,0.0751774702,0.0724286692,0.0106942259
0,0.0674055077,0.00479708053,0.00150816029
0,0.0488600248,0.00154870093,0.0164368054
0,0.0631669037,0.00290266816,5.02846674e-05
0,0.00213432559,0.438229547,0.00164289827
0,0.195773385,0.240759227,0.000523883555
1,0.0921571732,0.101584727,0.903214239
0,0.0428201643,0.108043965,0.0124159638
0,0.160632625,0.0214857772,0.752032253
0,0.0378842306,0.372469047,0.201130567
0,0.0289809245,0.0386940363,0.00116712249
0,0.0938029215,0.0687577426,0.0031721092
0,0.127924413,0.0170669255,0.0235842238
0,0.0182543322,0.169702976,0.0749570601
0,0.0151911141,0.312424713,9.93776172e-05
0,0.269723737,0.225430056,0.000160043362
1,0.144421204,0.476310472,0.0781291518
0,0.144979469,0.00228726517,0.0228118869
0,0.00686522362,0.14391926,0.000200422448
0,0.708354309,0.289882193,0.00101555405
0,0.030796687,0.151869524,0.0608044197
0,0.410906768,0.00130828839,0.081638601
0,0.197167209,0.00802378678,0.00178299469
0,0.0190758604,0.0464032789,0.275436888
0,0.0201935706,0.574834572,0.00334334133
1,0.246801424,0.535863409,0.949884924
0,0.0135368899,0.343651447,0.000157326612
0,0.0424358159,0.277665625,0.000955019917
0,0.0274226793,0.00574182234,0.00221319808
0,0.0929251857,0.0142595498,0.000947422576
0,0.725765246,0.274779663,0.196810159
0,0.369298954,0.000546188135,0.0156960133
0,0.01415106,0.000490019922,0.00617633544
0,0.0485584299,0.00116377385,0.00596554059
0,0.220402129,0.0299367151,9.49293277e-08
0,0.162540098,0.0382775562,0.00295438969
0,0.088085218,0.394252095,0.0193485067
0,0.0484298811,0.268067534,0.0919373866
0,0.0209807464,0.00613409208,0.166877058
0,0.0192840697,0.0262904021,0.000539249271
0,0.0683969089,0.065225293,4.94806627e-05
0,0.421048329,0.00787943533,0.0598419987
0,0.0278584815,0.300327033,0.859882461
0,0.12495566,0.0219253614,0.0044870077
0,0.0598162401,0.00641289798,0.168361911
0,0.153339735,0.0221631833,0.0280359182
0,0.0414150284,0.0113547339,0.00121174908
0,0.025724217,0.0526337126,0.0723008741
0,0.435291677,0.0170055276,0.00563393766
0,0.230507332,0.0018166022,0.0232851829
0,0.0259190664,0.0184952216,0.0327804453
0,0.0867715663,0.00200296385,0.0901420591
0,0.243171017,0.0205691402,2.31356146e-05
0,0.0196581208,0.00140055261,0.627551659
0,0.16802158,0.0402789882,0.0415733682
0,0.0801680699,0.249560359,0.000445378528
0,0.035606563,0.0720720833,0.00245401424
0,0.0260550067,0.00673699145,0.00694693926
0,0.161452191,0.0869298273,0.000913357304
0,0.145466629,0.0594166009,0.0507690768
0,0.532023192,0.0387619992,0.0749373213
1,0.969393419,0.196137843,0.585927447
0,0.0147964653,0.0362643622,0.522262834
0,0.00112400478,0.157892914,0.170702902
0,0.0192886568,0.187802807,0.355148266
0,0.0600365139,0.0366754154,0.0754896648
0,0.0265974626,0.162261796,0.89405195
0,0.013882338,0.00344679508,0.214936551
0,0.43309013,0.0170798975,0.00265969902
0,0.0167121404,0.0208914492,0.0350004339
0,0.232396892,0.0289701248,0.00050570412
0,0.100777951,0.0149296892,0.00126477533
0,0.285557072,0.0316253515,0.000182130947
1,0.00647144724,0.894015024,0.317876737
0,0.0119053543,0.15899515,0.0163870189
0,0.0106488182,0.55071281,0.0116444395
0,0.123042756,0.0606188581,0.0373694974
0,0.135342006,0.00653267955,0.107435255
0,0.00611129719,0.042832706,0.717873199
0,0.0194355817,0.0011900326,0.00229678906
0,0.0300214013,0.106694809,0.000810323083
0,0.225972472,0.0257990072,0.000366374664
0,0.0240756127,0.0568001577,0.000985727953
1,0.334284612,0.0517809031,0.930694026
0,0.129646773,0.927364414,0.0796701371
1,0.173273542,0.3149898,0.99046307
0,0.0487179705,0.343067946,0.0517055898
0,0.225521148,0.000612921473,0.0212313104
1,0.706616557,0.856735047,0.986680614
0,0.0108944399,0.00347658131,0.00935801982
1,0.0456529604,0.868712423,0.928337348
0,0.121466126,0.0126918353,0.000737126943
0,0.0311849531,0.0543969679,0.0172382161
0,0.0574717082,0.00529600118,0.263974361
1,0.0115496306,0.403675136,0.730196888
0,0.106413905,0.0362211055,0.0228219672
0,0.5062878,0.0380004953,0.0108990582
0,0.0211834692,0.00280875184,0.071043965
0,0.179261794,0.0583079248,0.000252763837
0,0.272918012,0.033477691,0.0159808455
0,0.147352695,0.00553219926,0.151668612
0,0.0362411946,0.00897832287,0.00317232996
0,0.098817268,0.000272501927,0.00551501518
0,0.0598438921,0.0838946922,0.000741254149
0,0.0782056305,0.0191528021,0.252038458
0,0.0635888306,0.00325466898,0.0375173902
0,0.146849283,0.142876472,0.128423593
0,0.033048982,0.0758203295,0.00990940598
0,0.0956082537,0.476014932,0.307109389
0,0.0384488692,0.0138772442,0.00412652118
0,0.126170686,0.00898139253,0.000927104932
0,0.0437597181,0.0501902881,0.00218464934
0,0.0934552341,0.0988208822,0.00321685031
0,0.00668664597,0.10010456,0.0930035267
0,0.0581774872,0.258084833,0.037821397
0,0.17076949,0.000853715198,8.08997803e-05
0,0.355617079,0.0290344374,0.006249033
0,0.394296958,0.0609425336,0.0320128396
0,0.0810965885,0.00545925576,0.000189878966
0,0.0990122067,0.011518064,0.000823586862
0,0.0264778978,0.395736724,0.0142872055
0,0.550692741,0.476491368,0.00282019837
0,0.0298516886,0.588570223,0.00703580461
0,0.0323252655,0.23719848,0.0213086439
0,0.0857086198,0.00596272154,0.039600098
0,0.00304875821,0.00227196444,0.00564532761
0,0.160110455,0.113971851,0.00493563209
0,0.134190841,0.0180324971,0.0700772256
0,0.183302361,0.00507416302,0.0219875295
0,0.12677271,0.0343451528,0.221230875
0,0.0249116596,0.00840350609,0.0615533791
0,0.0379363914,0.0857482605,4.83499394e-05
0,0.0156818437,0.00452515256,0.00269058794
0,0.397747704,0.0182429249,0.0580104635
0,0.0620292331,0.0542805379,0.171667324
0,0.255101385,0.00593564383,0.00716379657
0,0.0108495342,0.00475816124,0.0167762395
0,0.0101857748,0.00014536308,0.0139749332
0,0.0168720854,0.378256003,0.066698297
0,0.184012991,0.0335308559,0.439132023
0,0.119154568,0.0123249835,0.00840434514
0,0.548200253,0.00418430225,0.000140742038
1,0.157206663,0.851842061,0.983121585
0,0.0121138889,0.559252839,0.00430023684
0,0.00323520323,0.420030473,0.158586318
0,0.117531495,0.00168248793,0.451049428
0,0.053447605,0.0974501486,0.000164866591
0,0.41920888,0.0292167326,1.04652201e-06
0,0.112290433,0.00026831386,0.00386393931
0,0.0442685359,0.0773768191,0.0125215773
1,0.237581326,0.730223717,0.711147815
0,0.129131512,0.0519054224,0.00955340188
0,0.480354848,0.0627946801,0.131923054
0,0.0144153126,0.0304278452,0.00364897777
0,0.213597254,0.00282993004,0.00492539138
0,0.764793112,0.0428397085,0.0243777126
0,0.0362966137,0.0261274869,0.0411511667
0,0.0183476548,0.0354960421,8.93101356e-05
1,0.555679474,0.192498648,0.621785834
0,0.0664247995,0.00169117158,0.0355307338
1,0.245553168,0.0654932751,0.11517987
0,0.281680125,0.415556489,0.00187708612
0,0.00651262678,0.0921489408,0.00561365162
0,0.101425093,0.0031302327,0.0125229621
0,0.00569302982,0.00754197161,0.00327149953
0,0.213010868,0.0469828076,0.0232439586
0,0.0206238573,0.0988432594,0.000173516345
0,0.195528187,0.0253839912,0.0302364825
1,0.254721445,0.0122716644,0.753191247
0,0.0617361729,0.0947175465,0.204061323
0,0.0518460794,0.0279192488,0.000994619199
0,0.00364308867,0.00523107676,0.00120097865
1,0.108509253,0.442612441,0.971953461
0,0.057519231,0.11819611,0.0445500421
0,0.0431818016,0.0223922376,6.63281348e-05
0,0.014733167,0.0238240019,0.114379658
0,0.166239191,0.398488664,0.0126246367
0,0.475379872,0.00805557011,0.0111329726
0,0.388366719,0.00449790932,0.024017729
0,0.153056336,0.358483268,0.00118384875
0,0.0323177053,0.00389534436,0.0196691197
0,0.00103400507,0.0220112306,0.0880716765
0,0.127353312,0.805377747,0.102433578
0,0.0616775341,0.00586153469,3.44517664e-05
0,0.0488728267,0.00897699621,0.436704747
0,0.0151755887,0.00630738427,0.00217732837
0,0.113464323,0.11670728,0.00124131036
0,0.0580688254,0.00557030581,0.0420928753
0,0.224789207,0.0788432553,0.000803336795
0,0.0444908881,0.00181662431,0.00163475531
0,0.027413002,0.0942864997,0.236970998
0,0.458270799,0.142121007,0.017598457
0,0.356783218,0.0101917313,0.000287839025
0,0.0436998324,0.0588099942,0.00308351535
0,0.638268853,0.00163837251,0.0173606212
0,0.168355707,0.177925121,0.00385256511
0,0.823549362,0.0163825446,0.000418835755
0,0.428216698,0.0532598563,0.0141156891
0,0.0895962999,0.00077801648,0.143769511
0,0.059384939,0.045444794,0.0800552986
0,0.0556062432,0.134201627,0.0533285524
0,0.0729763132,0.00256848366,0.000837104422
0,0.0628645314,0.279931607,0.00792035542
0,0.226302556,0.0134555337,0.00100296365
0,0.28801568,7.64734949e-05,0.0038369726
0,0.374694113,0.000922031699,0.000156211233
0,0.135919272,0.147863355,0.0021832697
0,0.0500555704,0.00286606614,0.00288435795
1,0.377812869,0.814049188,0.102221589
0,0.0118707416,0.00210148433,0.459852246
0,0.0184425576,0.0173966135,0.000601238791
0,0.0900362639,0.12519378,0.0277974278
1,0.749075445,0.44559112,0.972153159
0,0.267497228,0.489772252,0.00150728677
0,0.160511511,0.00452388118,0.00795608305
0,0.304617031,0.040662239,0.0411083219
0,0.0172824529,0.128530922,0.00903723666
0,0.120756275,0.0192241468,0.00664419401
0,0.0305188463,0.0136411528,0.00130302758
0,0.0251542149,0.00422573164,0.000391581444
0,0.0845681201,0.0847719493,0.0202111213
0,0.00765301788,0.0455981564,0.00106846439
0,0.197074389,0.0525153098,0.840040308
0,0.227742019,0.133538292,0.00768604741
0,0.0405907732,0.0260070196,0.000402535284
0,0.0471770213,0.0036884843,0.00672797952
0,0.177516943,0.39404103,0.268652174
0,0.0113077347,0.130633802,0.0019957307
0,0.214243762,0.350654028,0.080014495
0,0.0062345958,0.334154474,0.00496929891
0,0.158568225,0.0251496945,0.0249125163
0,0.319572127,0.16002449,0.00867044099
0,0.556226184,0.0554737355,0.00367425602
1,0.057943264,0.751461321,0.952642635
0,0.0379623018,0.348415262,0.0738231226
0,0.0328080996,0.217255177,0.0548686688
0,0.0874691436,0.629273262,0.125740386
0,0.186130948,0.110286817,0.533893301
0,0.00974870779,0.0195020365,0.00971514657
0,0.0306582367,0.00417886367,0.00714540822
0,0.158417783,0.0152088759,6.48991377e-05
0,0.624334908,0.0156400692,0.000577933951
1,0.0345408285,0.0813426703,0.950065546
0,0.110941576,0.0685812112,0.000864870746
0,0.0160085296,0.0271001361,0.019661494
0,0.0746502044,0.0114770879,0.147802659
0,0.145733241,0.0560973742,3.6282652e-06
0,0.0495005076,0.00039464183,0.0775520484
0,0.0787041661,0.0141184169,0.0957833341
0,0.719806239,0.0322457642,0.17228981
1,0.345515359,0.422272393,0.900689684
0,0.0121238373,0.109309967,0.138166901
0,0.130966139,0.0524922248,0.00188837156
0,0.0856981663,0.0530762932,0.000889205748
0,0.805255172,0.0223807217,0.0269514562
0,0.129801634,0.0295388392,0.0239936046
0,0.047863724,0.0517046741,0.000334534279
0,0.357826457,0.000522872312,0.000350941285
0,0.00639698504,0.000922570691,0.131917557
0,0.012499397,0.0134229178,0.124527111
0,0.059595702,0.0600815008,0.566867135
0,0.458217226,0.158828011,0.0151697685
0,0.0659759818,0.234457982,0.0187868896
0,0.0923630059,0.00360944458,5.83437101e-05
0,0.0926973503,0.0075198494,0.00687057719
0,0.0623110742,0.0284393575,0.115091986
0,0.223245638,0.00439795857,0.00661363804
0,0.109571007,0.0517275297,0.0578851859
0,0.0198593228,0.145657004,0.0904112357
0,0.0080936546,0.0435478268,0.00345855314
0,0.0121222383,0.017505405,0.105938361
0,0.0747337545,0.50999053,0.106326703
0,0.0223425992,0.0622576546,0.00379833974
0,0.150352688,0.00130622516,0.0159796657
0,0.201654009,0.0197096004,0.119450816
0,0.131716764,0.10298268,0.00630461632
1,0.418617824,0.531316276,0.489410339
0,0.0341064064,0.00916716995,0.000606156788
0,0.0399018987,0.0759355599,0.0610847895
0,0.0190652541,0.184454126,0.0136333196
0,0.0355501923,0.0146988584,0.0318842667
1,0.0634198625,0.495000457,0.802298614
0,0.0130217462,0.0182568881,0.109029801
0,0.0402204978,0.00805748809,0.300489437
1,0.411597795,0.644732349,0.0801239764
0,0.0601021399,0.513761463,0.00113143117
0,0.047603837,0.0607462883,0.107072338
0,0.0283455125,0.00329758538,0.00867879168
0,0.0921617011,0.00577870773,0.000603391933
0,0.0109040695,0.0102903078,0.000151015864
0,0.0992139071,0.00776466248,0.304233171
0,0.258894853,0.0377715493,0.00366162492
0,0.0798276915,0.000508890848,0.00676085834
0,0.21481693,0.0814088341,0.0118705129
0,0.010508366,0.102898652,0.00239544868
0,0.256248178,0.00831672969,0.0650062851
0,0.0682587918,0.0429769799,0.00053735565
0,0.145734811,0.00323316008,0.0534918525
0,0.395482752,0.46799413,0.00268397052
0,0.206509469,0.0402814522,0.0038372932
0,0.0138298841,0.606284205,0.0980339176
0,0.235614527,0.227952067,0.0347497063
0,0.0393571127,0.105383776,0.00180826769
0,0.0151007053,0.0700612971,0.173547023
0,0.0401062835,0.0865337267,0.00660067991
0,0.0525303872,0.00159883705,0.000810740851
0,0.212838145,0.0424474822,0.00163142959
0,0.279448272,0.155996814,0.00246974935
0,0.232225965,0.00835551614,0.000228627594
0,0.0151923263,0.309324387,0.052122007
0,0.038785397,0.0119972863,0.00470463178
1,0.277867926,0.952302816,0.983089233
0,0.0653091702,0.0160376129,0.000725096054
0,0.130089082,0.0285051389,0.0118711187
0,0.202321185,3.47803088e-05,0.0307699986
0,0.654312768,0.131493641,0.0096933957
0,0.102808971,0.0306690968,7.5481739e-05
0,0.0617683176,0.168555238,0.025824384
0,0.453919171,0.561227439,0.0646893025
1,0.482878973,0.64686266,0.612883401
0,0.061671005,0.0134337471,0.0518546088
0,0.0105073521,0.020084192,0.0019059617
0,0.205863134,0.242243358,2.87865611e-05
1,0.229121385,0.611190113,0.992858609
0,0.00211981111,0.00209355803,0.174748791
0,0.488430814,0.00071952685,0.0435718906
1,0.0524817811,0.982471174,0.436105776
0,0.0620572918,0.208746125,0.000452397409
0,0.153258929,0.0783711642,0.00825391311
0,0.0453394256,0.0154455014,0.0152005787
0,0.391806648,0.0228358885,0.000129630663
1,0.681377833,0.935515786,0.0233362061
0,0.0891485248,0.151643137,0.00107387712
1,0.572752034,0.539878252,0.573186495
0,0.111922494,0.00704512737,0.000754920079
0,0.538594602,0.0319665654,0.000762925526
0,0.184843392,0.00429873265,0.000753670524
0,0.0660529468,0.276385314,0.00393695564
0,0.109718887,0.0271731905,0.528708444
0,0.0257325405,0.13682833,0.220569614
0,0.0196303109,0.219569094,3.6078925e-05
0,0.420313023,0.028747617,0.000324969301
0,0.00612284931,0.023553614,0.000784562378
1,0.0784955609,0.0479136936,0.971109009
0,0.09626373,0.0309840047,0.00740755531
0,0.0834564611,0.344803586,0.00382714302
0,0.0736418944,0.152536438,0.0197897862
0,0.0895520973,0.111558122,0.23156728
1,0.0155980118,0.094294517,0.663852861
0,0.0343708304,0.185395461,1.69331528e-05
0,0.00906962581,0.00165275484,0.00627295032
0,0.17897922,0.00209101646,9.49306096e-05
0,0.0202486627,0.0398695327,3.33004572e-06
0,0.151243207,0.0190762034,0.0254157193
0,0.0163487562,0.049553352,3.27617258e-05
0,0.0515387047,0.0156163824,0.0366069467
0,0.0257382056,0.0690190799,0.0802006173
0,0.133004604,0.629473336,0.0142161965
0,0.00888149029,0.14633438,0.0708214096
0,0.0370696356,0.0130967776,0.201373939
0,0.0191127497,0.072012433,0.000488806291
0,0.155580121,0.0654305472,0.0198771618
0,0.119852015,0.0118690396,0.000110721153
0,0.262538707,0.0104055779,0.000157047849
0,0.010656984,0.00343185316,0.00220717607
0,0.0946174581,0.193616417,0.0619517937
0,0.0970399265,0.0578611874,0.272667837
0,0.564990475,0.344789753,1.40504662e-05
0,0.831121225,0.0298438688,0.000109851052
0,0.73045945,0.0120657669,0.0082295957
0,0.0424170934,0.00427689468,0.00331735285
0,0.0239622801,0.0836369798,8.09581555e-05
0,0.286791331,0.222613085,0.233035634
0,0.411747705,0.221158528,0.0133538484
0,0.00933644334,0.0243545065,0.0136128456
0,0.0041283316,0.00738454179,0.000182992661
0,0.0928697446,0.0326530277,0.000374568315
0,0.0936235257,0.000904129668,0.00816212995
0,0.0498518229,0.0124914737,0.00231485534
0,0.0645682291,0.0971240595,3.16115642e-06
0,0.101151043,0.36905347,0.00138621442
0,0.246117668,0.00381494143,0.00271886522
0,0.165492574,0.36775533,0.00040439132
0,0.00245007506,0.00548928318,0.802275185
0,0.0534513711,0.000764074002,0.00045557712
0,0.0753431775,0.155813388,0.00109161992
0,0.0846210398,0.178779735,0.00506732319
0,0.0950136109,0.192719827,0.00115702973
0,0.0167747615,0.00266841158,0.00382610806
0,0.373416666,0.0220359934,0.0884702481
0,0.0804633737,0.00577688614,0.0410798764
0,0.0709429028,0.0760655219,0.00413451899
0,0.343088308,0.00638993203,0.0446142664
1,0.26060755,0.0363079764,0.990667767
0,0.0227515414,0.0656584035,0.0424765477
0,0.152337219,0.0138485521,0.019366213
0,0.0933619653,0.0460596954,0.0162195773
0,0.0320920019,0.766691272,0.00115836696
0,0.00892655472,0.00255813264,0.00186623771
0,0.33130453,0.0115873601,0.00753424102
0,0.00629361,0.184380878,0.152015336
0,0.392331147,0.416154309,0.139137636
0,0.0693111734,0.00892230918,4.85028422e-05
0,0.245731435,0.0635659804,9.06796375e-05
0,0.173961392,0.000138311115,0.00175633752
0,0.611657813,0.689117763,0.00745015601
0,0.203526417,0.0384825002,0.00284102937
0,0.338634059,0.160779179,0.00742456569
0,0.352478338,0.00314692491,0.00107173883
0,0.297237588,0.0102262623,0.000841813422
0,0.0225072306,0.287056281,0.233942798
0,0.100253502,0.198236196,0.509737696
0,0.0476799062,0.132853348,0.0348293182
0,0.0559143571,0.0714038615,0.00330957817
0,0.202702907,0.506097851,0.00138807
0,0.129436173,0.0285610734,0.000573880581
0,0.116670117,0.117566644,6.19825842e-05
0,0.0120369674,0.271348954,0.000444260796
0,0.294420556,0.0134655467,0.00298659096
0,0.0379656729,0.0207360799,0.000898180806
0,0.270975831,0.221293844,2.22978453e-06
0,0.0304474049,0.00200142321,0.00401322027
0,0.0119283533,9.74211626e-05,0.00337325987
0,0.0314717226,0.000784445272,0.0288769175
0,0.00610672715,0.829297525,0.000170196411
0,0.400418369,0.0101181408,0.000187233174
0,0.129537881,0.00101661068,0.00119206414
0,0.0749519585,0.0543614881,0.136356856
0,0.081708049,0.129714027,0.10101483
0,0.0317552508,0.0122875506,0.0653801406
0,0.132931647,0.0100132815,0.0472862046
0,0.152298439,0.00350795368,0.461443831
0,0.154466829,0.0179669021,0.00666532395
0,0.113608145,0.0060117286,0.00107246127
0,0.00208394666,0.021960785,0.117920525
0,0.0512907669,0.0216035245,0.00144097232
0,0.175469075,0.00238575129,0.00194287812
0,0.00410669373,0.100265188,0.00139984787
0,0.0258265313,0.274019209,0.129519961
0,0.0212642228,0.081355551,0.0500992482
0,0.0239581393,0.0158977607,0.100756421
0,0.0197215898,0.0130156572,8.01057565e-05
0,0.0143478559,0.0163063949,0.000380533379
0,0.159889545,0.0595629343,0.00267488168
0,0.0623854132,0.192795219,0.000207010216
0,0.136655984,0.105315194,0.00708647738
0,0.0303225247,0.00866566781,0.00295034425
0,0.302134659,0.0118604988,0.0978620552
0,0.0135293773,0.323826575,6.54071332e-05
0,0.230738399,0.387017659,0.062886511
0,0.01816738,0.036015224,0.00298683495
0,0.230364076,0.00317105792,0.000441090481
0,0.14501866,0.00406625771,0.00717888612
0,0.00550716341,0.0250199456,0.00898423322
0,0.205244557,0.0706258085,0.0258425079
1,0.0347637245,0.0722830242,0.970036154
0,0.0761815951,0.0195648281,0.00026551045
0,0.00457398133,0.0413924842,0.00720982965
0,0.0429167961,0.00950107234,0.0160149927
0,0.653907544,0.000617832079,2.32473254e-05
0,0.0274800742,0.128411023,0.000826603279
0,0.045039144,0.00340730339,0.0040320469
0,0.591174347,0.469476674,0.000169269661
0,0.202455031,0.00289346154,0.00782367586
1,0.510605152,0.831589359,0.995303784
0,0.325092964,0.00537382564,0.0390490589
1,0.463065606,0.051794597,0.995237658
0,0.0477387084,0.803898893,0.000459844849
1,0.691784694,0.968408222,0.933279714
0,0.39072767,0.0121081819,0.00218649138
0,0.0645129644,0.153166983,0.0996371269
0,0.0167357822,0.0399911687,0.380819947
0,0.104513129,0.00240686903,0.00309334029
0,0.230996725,0.0136397828,7.09818318e-05
0,0.566076843,0.0787627513,0.0035330101
0,0.0339685477,0.0586789173,0.0509418663
0,0.109506519,0.0206273679,0.000374234202
0,0.0638085519,0.187616056,0.00218759316
0,0.389558591,0.0557953724,9.96583109e-06
0,0.0515215801,0.0168669915,0.00611761989
0,0.179795265,0.86890578,0.00948538527
0,0.260109006,0.189319907,0.000349503603
0,0.347697306,0.108929129,0.579546686
0,0.134159529,0.773318372,0.0160097668
0,0.0661113121,0.0733587762,0.00539867011
0,0.108049042,0.000149312044,0.0123535412
1,0.558924014,0.579081776,0.957995133
0,0.0570130607,0.00733858674,0.386907399
0,0.0119156252,0.0285861846,0.00629289826
0,0.169908041,0.00552139622,0.0226105152
0,0.0489386005,0.00262555964,0.111970537
0,0.0607821629,0.313389948,0.0680679768
0,0.0616950303,0.128626546,0.0024553739
0,0.266469879,0.0126668934,0.0103995202
0,0.590708502,0.00107913272,0.00184036538
0,0.128074698,0.186781513,0.000942454226
0,0.151752216,0.154258664,0.000776304076
0,0.00504474638,0.0335674024,1.17717078e-05
0,0.494556738,0.00108815723,0.0242059389
0,0.135693932,0.00322016495,2.05894007e-05
0,0.327706547,0.158389348,0.000756535262
0,0.124708687,0.0390887266,0.000263555957
0,0.221360507,0.0020649222,0.013559272
0,0.254314267,0.154662066,0.00119133647
0,0.0103977297,0.000359763266,0.00275240059
0,0.112698036,0.0197971563,0.146169031
0,0.0403496963,0.0804933509,0.000921369986
0,0.0790418479,0.135261426,0.259981949
0,0.0129926852,0.0317885325,0.0188317041
0,0.131151825,0.360720459,0.00218676181
0,0.0188484729,0.736055479,0.000275092589
1,0.0541436827,0.931066113,0.942669733
0,0.15318565,0.00389439861,0.0116736079
0,0.0875185685,0.12599672,0.0231459964
0,0.243643641,0.704800728,0.980518605
0,0.0990147169,0.04769644,0.00672064315
0,0.53226887,0.00352827118,0.000803774222
0,0.0206010875,0.0127436395,0.000384161283
0,0.00662743148,0.0357897966,0.00126432463
0,0.026827847,0.710821125,0.00038802767
0,0.321130424,0.167285354,0.00150332238
0,0.00950234063,0.0716147509,0.0192675387
1,0.144257518,0.944593615,0.344675707
0,0.00325596381,0.145099614,0.0172866286
0,0.175557759,0.00851245007,0.439886318
0,0.179922112,0.380827979,0.0825557625
1,0.11430251,0.0537749384,0.989110065
0,0.229972739,0.0151187278,0.00236924422
0,0.0342302185,0.0642488632,0.000779050159
0,0.298063573,0.000772624813,0.0147460382
0,0.301696206,0.00116681296,0.0165633512
0,0.0586908453,0.00686017437,0.0198198255
0,0.122329608,0.0236551982,0.0244579677
0,0.0212871456,0.00824229132,0.00268985928
1,0.0481601869,0.510496084,0.29359364
0,0.168708666,0.0163561169,0.000275085349
0,0.0295981026,0.00949250764,0.000152967495
0,0.0434255278,0.057006186,0.000836128717
0,0.0619625255,0.0216685311,0.000334192298
0,0.236376955,0.412627112,0.00290191832
1,0.0705560865,0.690524384,0.518945974
0,0.165511224,0.0584345779,0.00297618392
0,0.111268612,0.3230405,0.00589988957
0,0.167913048,0.00228435106,0.000291688856
0,0.234470918,0.0546642995,0.0785899801
1,0.827005779,0.0745993732,0.715248365
0,0.0639464151,0.172712974,0.00676029412
0,0.264709872,0.247102773,0.0253769268
0,0.352287501,0.0133759908,0.00441642669
0,0.0905504798,0.107770544,0.000294460046
0,0.178777002,0.125161148,1.72686217e-06
0,0.00753232237,0.0024390425,0.000728370707
0,0.0603332663,0.0419956977,0.00142717761
0,0.00753358928,0.172933449,0.022680484
0,0.119782892,0.0107329996,0.00108518487
0,0.0986415291,0.016674742,0.0157556371
0,0.115393263,0.0126063741,0.000883662398
0,0.409825197,0.0554958296,0.00385424953
0,0.0794333467,0.16891239,0.000671534367
0,0.0753389273,0.00579961326,0.0332773546
0,0.0381726639,0.00373380035,0.000256209478
0,0.0234096734,0.010118872,0.00270754749
1,0.031834935,0.669432698,0.96526544
0,0.0104410587,0.772894276,4.56235014e-05
0,0.103117886,0.626877722,0.387504819
0,0.0025130919,0.0930686278,0.00434849707
0,0.0718623181,0.00977388797,0.0018345187
0,0.339856106,0.773222448,0.00035737808
0,0.268935789,0.0159588971,0.705222009
0,0.0705844144,0.0832325974,0.0166218054
0,0.175695545,0.0629578089,0.00467965722
0,0.543476716,0.206618805,0.0140185527
0,0.323075886,0.881048496,0.00440516289
0,0.103273075,0.0439501168,0.148089219
0,0.0353988224,0.0625994746,0.0056674087
0,0.288870658,0.0507467541,0.0514875281
0,0.0676577992,0.0112936928,0.00492555336
0,0.0303338152,0.000838719118,0.0818448464
0,0.472967053,0.0655495389,0.597398483
0,0.0182750324,0.00468235327,0.00842354667
0,0.0228707576,0.00593116838,0.0647212116
0,0.0405224697,0.0566752079,0.00462788411
0,0.0111488475,0.241246068,0.0407736307
0,0.360384294,0.0889727082,0.0145986291
0,0.0508786097,0.736862469,0.00723825151
0,0.0308877246,0.0271339134,2.10943561e-05
0,0.0530298223,0.0499261159,0.547111441
0,0.00851244343,0.0957025902,0.0579538116
0,0.0359068588,0.14062275,0.00196634878
0,0.00379696699,0.0954406276,0.103351014
0,0.0442015671,0.0307891446,0.00153899678
0,0.0213349419,0.0190060929,0.00607426716
0,0.0555060799,0.0212970416,0.000723365815
0,0.248917683,0.059750765,0.253225146
0,0.00306344405,0.0677049607,0.00237441234
0,0.0206270468,0.428028852,0.0508160314
1,0.881701335,0.98242001,0.0264565075
0,0.0426441141,0.0846868144,0.0213402475
0,0.34034127,0.0866237226,0.0727228842
0,0.0402290793,0.0191410624,0.394872918
0,0.0427818842,0.0390877369,0.00398586152
0,0.137461921,0.409034647,0.00518550222
1,0.0717136272,0.30329518,0.262941791
0,0.0739839276,0.0084035471,0.0013808734
0,0.745930257,0.0122786058,0.0657988303
0,0.0466022841,0.0883992641,0.007198215
0,0.0787473584,0.00926053538,0.00571235409
0,0.00770941567,0.0123538438,0.312861141
0,0.240118525,0.000619200126,0.00034333239
0,0.305999782,0.0137837961,0.014484702
0,0.242822763,0.00893584396,0.00704933912
0,0.442551164,0.00318070906,0.00314724182
0,0.398238246,0.0230661104,0.0296137855
0,0.0914516928,0.0551298477,0.00401737364
0,0.59144355,0.00379520146,0.0645513741
0,0.64546426,0.406389696,0.00593253485
0,0.269701716,0.0446002034,0.000176713229
0,0.11039781,0.0404866738,0.000238654425
1,0.1136162,0.229070542,0.563656015
1,0.422765186,0.049817702,0.0754690404
0,0.102543909,0.158307493,0.00151422504
1,0.63801708,0.597525569,0.0507796355
1,0.448809799,0.305836181,0.832315253
0,0.311901266,0.290675274,0.0136563005
0,0.329471673,0.00746504673,0.14880573
0,0.323306932,0.0337544575,0.162845677
0,0.0871910838,0.0118046303,0.00349548363
0,0.112714549,0.142752434,0.00229966309
0,0.0149998786,0.00488540843,0.000831037096
0,0.206380713,0.000262887033,0.0175451298
0,0.651476644,0.0171772549,0.00319131683
0,0.0313708105,0.00102633664,9.00497077e-05
0,0.235314905,0.0434281649,1.75104019e-05
0,0.621088757,0.121424002,0.784166076
0,0.0192126347,0.00209984642,0.0984911797
0,0.0172627965,0.487948349,0.00402008421
0,0.00860278756,0.0383692843,0.00722531224
0,0.180482841,0.000293402622,0.0634954717
0,0.135544667,0.161615445,0.000784376381
0,0.00753972981,0.246546041,0.0401251389
0,0.52474681,0.0027498279,0.000470764314
0,0.0897922981,0.00692165414,0.004309123
0,0.90120295,0.0306703453,0.0875451173
0,0.015063094,0.143988421,0.0267913314
0,0.511466257,0.131099573,0.00883102061
0,0.144929117,0.185804062,0.0015655912
0,0.0630866174,0.0362578585,0.006729361
0,0.277509192,0.00864863154,0.0477522743
0,0.00344303904,0.0786752771,0.153913315
0,0.298235834,0.00458238362,0.00038846383
0,0.264665766,0.0149113593,0.00431244413
0,0.0517817939,0.167626386,0.0217725346
0,0.051749233,0.117989014,0.0132615647
0,0.105879393,0.0255850374,0.00528782955
1,0.0523888897,0.451071153,0.782506602
0,0.327086881,0.0821455617,0.574518516
0,0.0326081446,0.00211551983,0.942497969
0,0.0548277101,7.52668309e-05,0.207246702
0,0.401998137,0.000363669015,0.0282270297
0,0.111872662,0.256742613,0.0107879579
0,0.0248608118,0.464813245,0.00137847912
1,0.420870151,0.952567017,0.667222916
0,0.434091024,0.00817586909,0.000635914377
1,0.0765613546,0.0323614463,0.310458234
0,0.0258902417,0.0239017228,0.0128563804
0,0.106230489,0.00467701845,0.038244723
0,0.033187505,0.270348234,8.78333433e-06
0,0.105567166,0.197902341,0.00147300343
0,0.0867712597,0.121000442,1.19791773e-05
0,0.0320300258,0.0464453397,0.000641786943
0,0.0148337384,0.0479324302,0.020302064
0,0.0427968498,0.00619799818,0.0652165693
0,0.0783676884,0.000566296212,0.00148192904
0,0.415144509,0.0261222306,0.241443335
1,0.0393912005,0.89339443,0.608590693
0,0.119225585,0.164386753,0.00462574583
1,0.669254086,0.607281317,0.24100111
0,0.0607007392,0.149093628,0.0205109953
1,0.0272006214,0.911665945,0.987742363
0,0.0412609398,0.00584490741,0.00886592752
0,0.153770614,0.0179842053,0.00754233464
0,0.0776032654,0.00229543539,0.511590703
0,0.9234271,0.0771065041,0.187073779
0,0.153582539,0.00512063316,0.0652518425
0,0.00493341163,0.00819780757,0.000894331871
0,0.0168763894,0.185043684,0.000321235968
0,0.00601776123,0.0159388554,0.000149000495
0,0.202367598,0.00334944133,0.00114898852
0,0.248453234,0.00601516506,0.000789380644
0,0.462257172,0.0526551586,0.00692057033
0,0.153304738,0.125289547,0.0245898056
0,0.486229402,0.0077468652,0.00960314235
0,0.191126903,0.355451241,0.00199161168
1,0.454000107,0.826115178,0.951207287
0,0.0504599004,0.00306664943,0.0209023227
0,0.0172229675,0.0393917293,0.130136536
0,0.0110979433,0.174265722,0.0155322644
0,0.797641045,0.00989150123,0.7041952
0,0.0107866019,0.00564696626,0.039364213
0,0.0406013017,0.0169492062,0.0089787946
1,0.314173967,0.473196522,0.597187399
0,0.259647105,0.00235656554,0.00214092896
0,0.162660224,0.00309911506,0.0101649522
0,0.110022555,0.100993261,0.0531974227
0,0.0101937137,0.189705508,0.00216030999
1,0.141437163,0.645931912,0.00884598517
1,0.669381591,0.680602589,0.373958881
0,0.281448969,0.0107799198,0.00728545869
0,0.0189510204,0.0039890105,0.000964535448
0,0.0443309842,0.0111932139,0.000161379401
0,0.0586166619,0.0141925674,0.0146144572
0,0.0104900969,0.0228947986,0.0420201623
0,0.155453798,0.00048016239,0.000300506292
0,0.0968491512,0.0401289757,0.00152763552
0,0.0202355725,0.179038173,0.00418000952
0,0.290397572,0.0034129592,0.000289311761
0,0.305323864,0.105341096,0.00010386104
0,0.0236221375,0.141387907,0.000730362209
0,0.106317333,0.00705111955,0.0004122996
0,0.336170021,0.018098583,0.0530530085
0,0.249043385,0.0777920742,0.821014784
0,0.0558762728,0.00179451178,0.000340106543
0,0.0822774238,0.151592955,0.0124561252
0,0.069508221,0.0359568138,0.0466841671
0,0.246814986,0.417877655,0.000650187698
1,0.128371855,0.586622325,0.909207271
0,0.0404927468,0.556965405,0.0301053323
0,0.052825214,0.0012734115,0.00279055344
0,0.0209983763,0.006764993,0.00183327315
0,0.0603087651,0.402014953,0.0144573041
0,0.043035286,0.0310323455,0.155061576
0,0.248636913,0.0122831002,0.00961437597
0,0.635617179,0.0634323125,0.0365587999
1,0.177262085,0.81095986,0.971057807
1,0.0665018389,0.244297884,0.399729192
0,0.107496819,0.128929118,0.018673181
0,0.233063423,0.0557939408,0.000269493138
0,0.132604315,0.00043839688,0.0264077485
0,0.296826672,0.188640579,0.869847302
0,0.113941763,0.010358686,0.0392603341
0,0.038347137,0.0161299916,0.0734518336
0,0.00287902349,0.00537780181,0.149608457
0,0.241489785,0.0663064564,0.0249529096
0,0.168243598,0.0470542631,0.25303695
0,0.0886654905,0.198567731,0.000486304641
0,0.250268679,0.0171439085,0.0492630503
0,0.0865007612,0.0546409931,0.00201939631
1,0.445582556,0.176549726,0.365354142
0,0.145089705,0.00017027819,0.00456859233
0,0.0207482316,0.0626891722,0.00270943026
0,0.519999703,0.0705450872,0.00264079023
0,0.320055006,0.00371129475,0.00218976621
0,0.0255607359,0.00337428767,0.334229802
0,0.00228347024,0.0106215203,0.0211411346
0,0.040941549,0.128157615,0.523297664
0,0.393421389,0.252382618,4.98063012e-05
0,0.0985730643,0.220797458,0.0733283137
0,0.130869622,0.680632942,0.0380848015
0,0.241243003,0.00250640463,0.137069524
0,0.141173187,0.366625958,6.58095024e-06
0,0.0261922616,0.229470726,0.00142201571
0,0.0619208153,0.000734308071,0.127596351
0,0.338357145,0.0027144841,0.00455791489
0,0.84098194,0.0453385553,0.00335389387
0,0.108245244,0.0168258753,0.00558461183
0,0.163598867,0.201446039,0.00182692592
1,0.596154486,0.0186114054,0.998117223
0,0.186512856,0.00362371554,0.000263749051
0,0.0835511477,0.0100318704,0.00702706188
0,0.0030863642,0.000283035432,0.0223519059
0,0.0325632308,0.608714176,0.0172529008
1,0.0346232947,0.320068184,0.998393668
0,0.276498514,0.53602227,0.0809899044
0,0.0204997287,0.0331945853,0.117533218
0,0.064182488,0.00422862862,0.00151110357
0,0.0446396017,0.00455470908,0.158348041
0,0.0481821723,0.00120577687,0.00563084352
0,0.161497881,0.00748111503,0.0263917018
0,0.0251882153,0.00817800149,0.00161931096
"""]
if __name__ == "__main__":
    main()
