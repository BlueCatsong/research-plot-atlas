"""横向排名柱与波动  /  Ranked bars and dispersion   ·   horizontal_bar
零起点绝对量与标准差并列，区分均值和稳定性
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_horizontal_bar.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   prism   ·   每列为一种方法，每行是一次独立试验。
  02  工艺良品率   /   ember   ·   每列为一种方法，每行是一次独立试验。
  03  任务完成率   /   mineral   ·   每列为一种方法，每行是一次独立试验。
  04  多模型识别率   /   ember   ·   每列为一种方法，每行为一次独立试验。
  05  多站点检出率   /   bloom   ·   每列为一种方法，每行为一次独立试验。
  06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html  ·  https://www.data-to-viz.com/graph/lollipop.html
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
        "palette": "prism",
        "rows": 12,
        "cols": 4,
        "seed": 128113152,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "ember",
        "rows": 18,
        "cols": 4,
        "seed": 514558906,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "mineral",
        "rows": 24,
        "cols": 4,
        "seed": 1772927788,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "ember",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650403,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "bloom",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650404,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "fusion",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 650405,
    },
]
KEY = "horizontal_bar"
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
    figsize=(8.7, 4.5),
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
        n = len(h)
        idx = np.argsort(-mu, kind="stable")
        b = rowPair(f, a, n, 0.11, 0.501, 0.048)
        lim = spanPad(np.r_[mu, 0], 0.22)
        a.set_xlim(min(0, lim[0]) if min(mu) < 0 else 0, lim[1])
        rowFrame(a, [h[j] for j in idx], n, False)
        a.axvline(0, color="k", lw=0.8)
        b.set_xlim(0, max(max(sd), 1e-10) * 1.31)
        rowFrame(b, None, n, False)
        for i, j in enumerate(idx, 1):
            rgb = P[0]
            v = mu[j]
            a.barh(
                i,
                v,
                height=0.603,
                color=tint(rgb, 0.15 + 0.43 * (i - 1) / n),
                ec=tint(rgb, -0.15),
                lw=0.75,
            )
            offset = 0.012 * np.ptp(lim) * (1 if v >= 0 else -1)
            centerLabel(a, v + offset, i, f"{v:.2f}", 9.45, "left" if v >= 0 else "right", True)
            b.plot([0, sd[j]], [i, i], color=tint(P[1], 0.42), lw=2.75)
            b.plot(sd[j], i, "D", ms=6.6, mfc=P[1], mec=tint(P[1], -0.2))
            centerLabel(b, sd[j] + 0.066 * max(sd), i, f"{sd[j]:.2f}", 9.45, "left")
        panelName(a, "Ordered means")
        panelName(b, "Standard deviation")
        a.set_xlabel(yl)
        b.set_xlabel(f"SD   /   n = {len(D)}")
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
73.2044843,84.6317809,84.9212645,95.2240105
80.1002471,85.0450493,86.2633085,92.8583055
72.3974506,83.3460456,88.3969922,95.2353945
81.6968889,84.8717868,85.966311,90.5318182
75.6235679,86.2600959,87.7329434,94.3704997
79.8164953,80.6381599,87.2379846,94.5312355
74.9472075,83.3304869,85.6446834,90.6028204
74.4919036,83.2718781,85.8836868,92.8571838
77.8604282,84.7936536,85.2078279,93.5728831
82.3072227,83.3244657,85.0676185,90.0299267
80.4103384,87.264761,85.7692127,92.6247416
80.126539,82.4500787,88.3171786,95.7048149
""",
"""Line1,Line2,Line3,Line4
91.5090375,82.2050606,92.0207432,83.1094034
89.0489494,85.8289766,94.2027621,80.8176275
89.7899348,87.3425934,90.9543113,83.9817392
87.4799028,85.8846807,95.2568564,83.7160023
88.9604354,86.1274889,94.5020073,84.1396159
90.4192698,80.4637039,93.7004951,82.7240425
93.5413891,83.4546221,91.5798883,84.7059944
89.6872096,87.1211622,91.4689831,87.811881
93.0376555,86.2344601,97.5877486,84.3229642
89.0104342,84.9704196,94.7812944,83.3826591
93.3297757,85.0736323,92.3025722,85.2710496
90.6051363,85.6821231,92.7154821,84.4473872
91.2990792,89.6543014,93.5206439,83.9278224
88.9144271,87.2340434,94.1879863,83.752735
88.0902044,85.0525392,92.7318145,85.2550709
86.8290699,82.1724756,91.5278206,85.3104744
95.7465227,82.1701145,92.5503384,85.1392542
91.967363,83.5754552,92.3728966,83.3629577
""",
"""Arm1,Arm2,Arm3,Arm4
67.2012131,80.5180591,93.3090213,87.4782134
66.3853798,85.4386409,92.9527318,89.0203009
66.2930003,82.2516122,94.2443371,88.0308847
69.4265583,82.6979513,92.6717246,88.3129344
68.2068317,81.7097981,89.1007044,85.6163285
68.0934089,82.6043328,91.4601555,87.8915287
68.7470552,80.7836142,93.9490657,86.9767337
68.4764325,80.9029368,91.7977484,89.6016431
71.2837685,83.7576756,94.0978583,90.5208291
71.8678703,83.7676015,92.8819425,86.0449088
67.6643858,82.7136921,94.1513869,85.9303524
69.7053368,79.2132952,90.776303,86.0236152
70.0919359,86.6739055,91.7824571,85.5297268
69.8657093,84.2268937,93.6638024,89.527447
68.6896353,81.4977111,92.1158757,89.1625375
70.0802309,80.2557875,94.9212676,89.4841042
71.4833973,81.7833512,92.1946837,86.2935558
70.7484972,80.2318638,92.0410861,86.9994967
69.4834528,83.8974802,93.4711551,89.4068721
71.732716,81.9837215,92.9523668,87.6410072
70.9196782,76.4553051,90.3509536,86.1310866
74.3248116,85.6631652,93.1798381,91.0322339
69.7435121,79.8082413,92.0248648,88.1944801
67.3193094,81.5862693,91.0926801,87.6226889
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
79.3192402,85.8590716,69.194854,85.3843231,91.9805813,78.3004182,91.8721514,88.8596318
76.9622956,85.5698687,78.3808132,82.5900877,89.1148525,83.5919457,89.2925365,90.9891935
73.393205,87.8250522,65.5608529,85.5487835,90.0883919,85.9638808,90.0640388,90.0756264
83.3394893,81.2627282,70.0978042,83.1875876,94.0132119,78.549262,88.9671542,86.5328503
79.6224567,82.6222647,72.8922085,83.6739917,95.378362,76.0069311,90.4686931,91.1342114
78.0200977,86.0431967,71.5097055,80.6665752,90.7171193,83.7540386,91.0633722,89.6992193
75.2119611,86.7913912,75.4904101,80.7821439,90.3301159,84.2280215,90.6456536,87.892782
78.3187936,87.8563629,65.6088038,84.2143363,91.5187923,75.5831769,87.8893907,90.3742683
76.278426,79.7391102,67.810628,82.6619671,89.0694069,80.5064924,88.1610038,89.7684054
78.9821096,85.2064587,75.8867689,83.2300516,88.9372218,82.6445886,90.4361223,87.0053325
74.5910724,85.8701025,69.1200816,85.4205043,92.2481003,80.2976158,89.7768083,89.6143803
78.706408,85.4712194,67.5533224,84.8481112,92.9113287,89.2737995,88.8925296,91.772464
77.1283974,85.8418388,73.8626387,82.7839486,93.1704919,79.868029,90.218242,91.6516155
74.1460079,89.174103,73.3030999,83.3730328,92.0754197,83.3568022,90.8801892,88.8711151
76.5762596,83.9079837,67.5801411,84.9733968,91.437185,81.6570422,89.0204219,90.9422822
72.6157707,79.847528,71.782815,85.7804284,84.3468786,83.3832409,89.3942736,89.5824586
72.1290838,86.9155273,69.1845651,86.9683054,93.0217314,83.195761,87.8782135,91.167543
73.2610421,85.1783787,71.3600323,84.9622233,90.0292191,83.0567753,88.5107153,89.7569563
78.3288222,83.2245572,71.2769759,87.5084049,85.5385315,85.1329401,91.8821362,90.7231346
77.7894746,84.8077016,72.0865983,80.9552383,87.7228561,81.3552358,91.7677237,92.1722436
72.7571363,87.1008636,78.3449448,82.4305024,86.748019,83.1234695,90.7960422,89.3636994
80.3877997,83.6090102,75.1869609,80.0889597,87.8707258,80.8883733,88.6802971,89.4839481
""",
"""North,West,South,East,Coast,Hills,Lake,City
77.6048463,87.7724994,72.761378,85.9205024,89.2836136,82.1476665,88.3750219,94.0628045
80.1458699,82.7815915,66.3216153,83.9753267,90.0693099,81.883957,88.2896754,94.1398183
84.002952,83.9854017,72.6291014,87.4926574,88.5135283,77.9187412,91.7724578,90.3202348
84.6684601,84.029226,72.4626926,83.6046691,89.1417273,86.1750693,86.2432615,92.78876
74.7156202,84.6768567,74.4484912,87.2240703,88.8169548,79.7993753,87.5472702,88.8688111
78.9787304,83.5530103,70.1753367,86.3576763,87.8116465,77.8661479,90.4286238,91.800531
81.5295022,85.0597119,66.7030693,87.8067133,90.8519693,82.2436054,90.6895234,91.8966702
81.5922339,77.6463451,74.0133762,87.309661,85.9342109,76.7452815,89.4061615,89.8888794
81.6711844,87.1878513,71.8287131,86.0051827,89.0666374,81.237518,86.3245982,93.3619997
82.6997619,83.4625886,75.0285877,85.3140613,88.3263185,81.8338949,83.9212001,92.1028279
81.7661332,85.1444018,80.3508899,84.2056515,90.7776788,81.8690956,86.2041443,91.0875662
77.0253475,83.1674123,72.4129804,87.2648547,88.3918034,79.5492971,88.7486829,89.7637278
81.3156348,87.1729229,75.7004088,85.891038,85.7239956,79.6837744,85.4322521,95.6578476
76.2215682,88.1712978,76.1753521,89.6318886,89.1980451,79.7226476,87.1757888,92.4374062
79.4915016,87.6573656,77.0520312,88.2979465,91.7306091,84.1825171,89.3643547,93.3275631
79.006915,82.0813173,67.855541,87.4688293,90.2365516,78.9468828,89.8111949,91.2119296
82.991742,83.0065493,70.5443937,84.0088102,85.6802923,77.9265566,88.820181,90.9332868
80.7020413,81.321107,66.0194063,82.4941417,86.3947807,78.6829428,86.2855863,90.7525282
82.1618538,89.508992,73.3331611,86.5274343,93.1721689,83.4302735,89.1675037,90.9125368
86.3004159,82.0500352,71.8365866,79.759322,91.8430423,78.6075002,87.0795921,92.0375554
82.9804108,83.0081627,72.9338735,83.5837873,87.6856319,79.3167133,86.4154712,92.9632524
77.9034897,84.0669081,76.0571268,84.1436336,89.8807164,83.6359812,85.9998262,90.8395707
79.9209763,83.7867431,83.3971876,84.2338379,91.3701577,81.4765538,88.3821709,93.2433983
81.4223547,88.171157,69.9591727,87.1747944,91.8341013,81.6899442,90.9216757,93.4935733
80.5610721,82.6538646,70.3381358,85.7296872,88.0036702,77.5331322,86.0177791,96.2507532
73.0377021,82.9431617,71.6067439,86.0679674,84.9408661,86.243281,87.6414959,94.0068666
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
74.9514099,84.9277715,68.4322325,88.032585,84.325884,83.2536785,89.4170952,93.6472745
77.1558288,83.7322136,66.8290081,84.3141377,83.3351439,87.783024,90.7481713,88.021928
79.5899487,85.5765378,74.9359238,81.1090529,82.4550068,82.7101464,88.0815823,90.38034
79.056158,84.8920356,77.5461113,81.9040663,85.8248733,80.5849201,87.9574527,92.401204
83.2999671,84.8391697,73.6717933,82.2964505,85.9395455,79.5152018,90.6068297,91.579569
80.842286,82.1936108,76.1486261,83.2800823,90.9233916,79.8684803,90.4223737,90.1873743
75.9028881,83.9764438,75.1385771,82.9873089,86.1573597,83.3887015,90.959905,93.0858212
79.8645042,84.2791982,74.6908864,81.1282282,91.5435365,82.1541993,87.5291575,93.6735913
77.0492673,86.2877939,73.4627127,79.9705858,88.3918698,81.4672114,88.4843893,92.9734741
77.3885094,86.1553571,75.0494949,81.9590454,86.900063,78.9506403,89.4373912,94.05474
78.4273799,83.4992889,68.529752,81.5049665,88.3178637,80.8290976,89.5363536,91.3203464
76.4667017,84.2211186,76.2046127,83.8743791,85.1077863,81.6553984,92.0862211,93.5019977
79.5186639,85.1636594,72.1126007,83.5623774,87.0623143,81.5323281,90.0646353,91.5476314
79.6528889,80.2731151,77.358468,82.4049035,83.89644,88.4638005,89.9615607,94.2280648
82.987524,78.0519167,72.7455945,82.8675873,86.9964638,77.488799,90.1163071,94.5043074
78.7505505,82.0643957,76.7216832,81.9938739,85.1285576,80.5099006,88.4057182,92.8300898
82.0560034,81.4237294,74.0192053,82.8845085,87.4772288,83.5230679,89.4648733,91.0195053
74.768486,80.4952079,79.0158217,82.0455152,82.8336902,82.9990925,90.0137152,92.4824203
73.7051815,79.0847849,76.5840842,84.6314075,84.6775194,78.8872697,87.9058107,95.988354
76.0236093,78.6355002,75.6239922,83.9371847,86.1878845,83.1303035,91.0819799,91.8175795
77.0167717,82.0280022,78.3229927,84.604072,91.1866286,80.931423,88.9892473,94.1090016
81.6746033,82.9600234,70.3737235,83.0935586,85.5963455,80.9615924,91.4992998,88.8637674
76.4471561,81.6412985,66.4702011,78.3815941,87.7239614,86.6369914,87.9728113,92.8361959
72.6601824,82.8959008,70.2609552,81.3385606,89.380867,86.6020383,88.9354348,90.3943664
79.2042924,85.94454,76.6258405,81.8612519,86.9527797,80.769406,89.4075331,91.8990372
74.4947319,83.3282277,72.0922698,84.7454371,88.8608075,80.7383002,87.7541634,92.8823022
79.5361953,81.90417,70.788846,82.6502171,87.0719753,75.1986238,88.2028056,89.758268
77.7016042,85.9816572,71.700637,82.9827978,89.4476608,80.2172378,88.6637478,95.1053832
79.0547797,82.5276222,73.4460468,84.0066852,88.7096515,82.5036684,90.2311437,89.4973591
79.3490289,82.7678275,68.2564423,81.1550931,83.0011582,85.5703977,89.7894458,94.1544726
"""]
if __name__ == "__main__":
    main()
