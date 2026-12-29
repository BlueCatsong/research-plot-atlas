"""逐次偏差与排名热图  /  Ranked deviation table   ·   deviation_table
逐列显示相对整体均值的偏差，附均值与标准差
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_deviation_table.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   tide   ·   每列为一种方法，每行是一次独立试验。
  02  工艺良品率   /   thermal   ·   每列为一种方法，每行是一次独立试验。
  03  任务完成率   /   mist   ·   每列为一种方法，每行是一次独立试验。
  04  多模型识别率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
  05  多站点检出率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
  06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
参考入口  https://github.com/jokergoo/ComplexHeatmap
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
        "palette": "tide",
        "rows": 12,
        "cols": 4,
        "seed": 1900162134,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "thermal",
        "rows": 18,
        "cols": 4,
        "seed": 1749777900,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。",
        "palette": "mist",
        "rows": 24,
        "cols": 4,
        "seed": 525094266,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "mineral",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 651903,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "spectrum",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。",
        "seed": 651904,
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
        "seed": 651905,
    },
]
KEY = "deviation_table"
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
    figsize=(9.45, 4.65),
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
        n = len(h)
        idx = np.argsort(-D.mean(0), kind="stable")
        b = rowPair(f, a, n, 0.106, 0.626, 0.047)
        a.set_position([0.106, 0.239, 0.626, 0.627])
        b.set_position([0.779, 0.239, 0.189, 0.627])
        avg = D.mean()
        Z = D[:, idx].T - avg
        lim = max(np.max(abs(Z)), 1e-12)
        step = max(1, int(np.ceil(len(D) / 12)))
        im = a.imshow(
            Z,
            cmap=LinearSegmentedColormap.from_list("signed", [P[1], "#ffffff", P[0]]),
            aspect="auto",
            vmin=-lim,
            vmax=lim,
            interpolation="nearest",
        )
        a.set_xticks(np.arange(0, len(D), step), np.arange(1, len(D) + 1, step))
        a.set_yticks(np.arange(n), [h[j] for j in idx])
        a.set_xticks(np.arange(0.5, len(D) - 1), minor=True)
        a.set_yticks(np.arange(0.5, n - 1), minor=True)
        a.grid(False)
        a.grid(which="minor", color="white", lw=1.2, alpha=1)
        a.tick_params(axis="both", which="minor", length=0)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        for i, j in enumerate(idx, 1):
            centerLabel(b, 0.26, i, f"{D[:,j].mean():.2f}", 9.8, "center", True)
            centerLabel(b, 0.755, i, f"{D[:,j].std(ddof=1):.2f}", 9.6)
        panelName(a, f"Trial deviation from overall mean {avg:.2f}")
        panelName(b, "Mean         SD")
        b.set_xlabel(yl, fontsize=10)
        cb = f.colorbar(
            im,
            cax=f.add_axes([0.147, 0.087, 0.544, 0.028]),
            orientation="horizontal",
            ticks=[-lim, 0, lim],
        )
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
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
80.0394403,80.374985,88.5491979,92.6255874
78.6067478,82.6218896,84.0247709,92.7102278
74.8975168,83.5199436,87.8916937,96.2915467
73.8832349,81.5179652,88.5976563,92.074908
79.71114,82.7455555,89.7352948,92.5523368
78.1440473,88.5214761,86.2416591,93.6601982
78.0541513,83.8780526,88.9126825,92.9499004
80.1903243,86.5827985,86.0641253,92.7601555
80.7225222,84.8584765,88.7454254,91.292718
76.3226626,81.7755079,84.8445518,91.1003734
78.0509787,86.1107065,85.7175863,93.7054143
73.85186,86.5829898,86.4494577,94.5888368
""",
"""Line1,Line2,Line3,Line4
89.4307336,84.6296822,91.5806545,82.9432795
90.988138,81.0802455,92.6973995,81.9371713
92.7866074,85.4971674,93.8099346,85.3129591
91.5654469,87.2227859,91.3040058,81.5901184
91.4305139,83.2547208,95.3254207,81.1694619
92.4356826,84.7489321,94.9408843,83.231061
86.5363591,86.3373771,92.5840301,83.9205308
91.6685683,86.1019195,94.8465658,82.4199588
86.6427255,85.1128041,91.4759399,85.9988392
89.3169383,81.079361,94.1455756,85.7975326
90.9609112,88.778748,94.2537861,82.7719412
93.8720569,86.3911251,91.920342,84.1180034
90.9001071,84.6140616,95.132343,83.6777979
95.9833433,85.8716105,94.2627595,83.5991941
90.8741598,82.8990648,94.3008273,79.9103118
92.2417362,83.9319261,95.513921,85.8847688
91.0219301,86.1520128,90.5181134,85.7938344
91.118591,84.4260185,93.0288049,82.2412131
""",
"""Arm1,Arm2,Arm3,Arm4
70.2042795,86.1758621,93.2075113,90.9006846
71.2586649,85.6687996,95.5263363,89.4502158
70.375874,82.5199211,92.6376118,89.9075916
71.1068403,82.8175614,89.3838136,86.1847059
69.0251002,84.2524225,92.541116,86.0874817
72.1477857,82.4280867,93.6618158,90.041714
72.9305326,78.9934994,92.3464481,87.5490566
73.7246807,79.6548881,94.6300808,89.2501262
74.617893,84.0764429,93.8677237,86.5455628
68.0175447,81.2991382,92.3794909,90.3431913
68.6884793,83.6727997,92.7142562,85.5604266
67.0842086,83.0950608,93.4434844,87.4048566
71.7123705,82.0046269,90.7418147,85.4558486
72.1015115,84.0103204,92.5896078,89.2634032
70.303777,82.6162101,92.4635752,89.3943043
71.3947727,79.3447949,93.3440414,88.8196685
70.9679919,81.997768,92.733791,84.2999265
65.2958133,81.8323957,94.4409962,86.042169
70.8895488,83.0137539,95.8003444,86.7735055
69.1701434,80.7430193,93.3669059,89.0245715
70.0365005,83.8306237,94.4242639,89.0720251
67.1085256,81.1632955,96.7036907,89.0785148
70.5248226,81.3279987,92.3762387,88.9519674
72.4218545,85.8754917,90.3848582,88.9214927
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
77.2222651,88.9325491,71.4714796,82.283234,87.6594665,77.6453051,89.4958581,92.9306061
81.1270401,86.5489734,75.4296852,88.3376413,87.4114192,81.6960258,90.5326125,90.0974856
79.0867415,83.0422104,74.7782079,84.1225408,88.1084168,81.1235209,89.3945119,92.5166852
76.0086301,82.0852581,69.075184,84.7597894,89.0691241,85.0343282,88.645916,89.8063692
82.9180349,79.4147896,76.2113113,87.5905445,90.4921751,79.5807032,89.5026165,93.0977001
80.6288303,84.8624002,75.7932224,83.2160896,93.2149718,85.2344748,89.7975382,94.1572084
76.3829144,86.9433638,73.5578207,86.2240402,89.3260836,84.2207857,91.4196224,91.0027936
79.1032447,86.9897777,72.8821119,85.0671045,86.7121641,82.2075335,87.842889,91.1762223
74.5275163,79.7885828,69.7276317,82.4156358,83.9122848,80.9106152,88.4184599,89.2479788
73.7884785,82.2236763,68.7349133,85.4388242,91.4836895,84.5607094,87.7247545,92.3779537
79.8385237,79.0335588,66.6768095,84.2056035,86.1830346,80.6805991,88.5800984,92.5189219
76.2314707,79.7208315,69.4125496,81.3696605,88.5238131,82.998285,88.6027299,89.1506818
79.0442385,86.145773,66.7349414,84.8808213,91.4910458,81.699237,88.0529265,94.741935
83.4285062,83.460327,68.4290279,81.2360994,86.0913207,81.4351056,90.1249823,93.3182866
81.7184113,86.4268326,72.0579043,85.5717981,90.1706517,80.3731129,90.3288646,94.4894404
82.0330366,78.189414,79.7670648,85.9014419,84.9047244,79.6644804,91.3193164,95.1385618
81.8350673,82.5618784,65.8953409,84.8646738,93.9335981,81.7179784,88.9901063,93.5344184
82.657349,83.5464751,74.2320525,84.6849504,90.1311935,82.7814633,90.0722567,91.4355305
76.2807975,84.5634499,72.8402564,82.9759779,86.8258963,78.2427796,89.8958316,95.2964643
80.2127876,82.3763767,73.3781027,85.2039636,91.344149,80.3361824,90.6294193,93.1405872
82.1382352,85.3150471,73.165589,83.7497754,82.8464591,81.0960793,89.5139584,90.909086
75.4058575,89.3769396,70.2064864,84.1207156,91.9327063,82.2829869,87.6014961,91.9156444
""",
"""North,West,South,East,Coast,Hills,Lake,City
80.5778971,86.1260126,73.886484,82.1516559,88.4213013,87.1276129,90.1605135,90.531091
79.9532865,78.4393329,72.9126443,85.1608602,87.5963912,73.634354,89.5606316,91.0197595
80.0245694,83.7673775,68.9248231,84.1451643,90.0687858,80.9157853,91.0763667,89.8271066
81.8243641,88.5866067,71.1895866,86.3301589,91.9725813,77.8440308,89.9489469,89.2474935
81.4683222,86.1774795,71.687242,84.9255051,89.7818182,76.3537927,89.3775897,88.2062146
82.4118713,81.1824059,68.0207332,86.0830467,89.6095771,83.8049135,90.8806916,91.579871
78.8451411,73.0240606,64.3579203,87.0082279,90.6356519,81.4895969,90.0257619,89.9123132
76.4190331,83.3495411,64.1460013,88.406617,87.3552691,82.6002029,91.1961702,88.5840555
77.2701721,89.952819,71.7067022,87.5943225,86.243067,76.4357304,90.7002126,92.4785473
77.1785931,86.0098027,70.9885651,83.6512364,88.9944284,79.2006729,90.822967,90.7871087
77.0981396,80.6655941,76.5341902,84.0635768,88.9603923,73.2968484,89.7539357,89.4654467
75.3387738,83.8766055,62.2122566,85.3802599,91.0420763,78.5794415,88.8122644,90.2857746
79.7723181,86.0603836,66.7150099,82.9892741,88.1612686,79.4885004,89.686764,92.3405477
77.0923774,79.9571076,67.9594264,82.9844556,88.8008327,79.0377698,89.4335329,91.2119894
75.8452287,83.4395354,72.6355823,88.6132793,93.2242976,82.7577692,89.4433463,90.8098148
77.7661579,82.9585496,73.2021322,83.2873745,91.4343366,79.1566479,89.8552263,93.0616322
77.521908,78.412606,74.6322988,84.3798093,91.52906,76.0430957,91.0414258,91.5672903
81.8754673,83.7019934,74.7990166,84.6696827,88.0422145,81.9838953,87.4355609,92.6844607
77.0599481,81.951422,72.021997,89.235532,94.080731,81.3280151,90.4855408,87.7461257
80.206708,78.7846352,71.3512463,84.3345495,85.9415573,81.8573825,91.7636148,90.8294832
77.0349938,83.5663378,67.2970567,84.6673918,94.0472995,77.367159,89.9351284,87.956742
74.9767207,82.9996383,70.6153008,86.8802887,89.6451717,79.2530611,89.6576586,94.1478955
78.9192006,82.1358913,71.7598346,86.0080551,87.4397705,76.1952817,88.522908,88.6555435
78.4660132,84.0476387,69.4296185,85.403515,89.267138,75.0250982,90.7557803,93.6269821
79.4636973,87.0445058,77.2009059,86.7218145,86.845268,82.3142016,89.6069239,90.0270003
82.3495809,85.8191891,66.3694217,83.7598844,85.8057059,77.1867337,89.3692814,89.8225638
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
84.9125551,88.4684935,70.5754616,81.945124,88.3039467,79.4872195,91.0750995,93.6892915
82.835749,84.2604655,72.4008277,84.6028661,82.580981,84.8745664,91.0947442,95.9698609
83.9278413,87.6661947,76.2300573,84.2943801,90.6794563,78.0026715,91.7254919,96.1145093
74.7633204,87.1782305,78.5554353,86.4162325,84.7012599,79.1175835,91.3375537,89.5844388
77.5171721,85.1026925,74.7244354,83.5469781,86.0048247,72.9691797,88.7629976,95.0996048
75.0904665,84.5741981,73.8561721,87.4831437,87.9603993,86.2480281,90.2278091,90.2378572
79.3547672,82.4818117,75.1117498,84.1129167,80.6220069,81.7230806,88.3405087,91.5179453
79.8369322,83.5552502,69.2772672,84.332317,86.3080031,82.1188289,89.3958296,94.940864
79.2377183,84.2410555,71.2937361,85.0651145,87.076747,72.8108445,88.4627075,97.8651799
81.3039853,82.7801501,74.4310632,84.7976182,88.7172791,79.5990125,92.5773542,95.0236168
87.5893654,89.9391536,72.6446992,84.4806435,87.7985603,79.9105234,89.733259,93.1446532
78.8287611,86.2627715,70.2995562,85.8406754,83.8313722,82.8208862,90.2787891,94.9100084
76.5790797,83.6915166,74.4128262,85.7905873,89.1403696,81.6524377,89.552882,92.9791226
82.489398,83.9201853,76.3467391,83.68179,86.7618744,82.7311487,90.842087,92.6855497
78.3162202,87.2037355,70.8746283,86.6413327,87.030123,80.7376104,89.7381891,91.9418621
81.3141646,86.3060521,72.9336013,88.2889313,85.1189976,77.7135072,90.5464548,97.8066561
84.0056031,82.2916102,70.8475397,85.1494099,85.9480636,81.3011643,87.9964876,91.8875848
77.7360926,88.0557877,73.1941944,82.0949983,86.9973775,77.3846108,91.7455853,92.1955878
82.5317532,84.072422,65.8583424,86.2989983,92.3213165,80.4086766,89.8795897,97.1574871
81.8296656,81.3603119,72.4982,84.8390877,89.5532875,78.7341919,89.6058014,92.0947099
82.0198456,87.1944913,71.3088552,82.9444326,82.6670632,79.424074,87.835647,96.9666738
78.6424059,85.9337806,69.4673559,86.2006726,88.2882787,79.534014,91.0639289,95.4110913
79.2901249,85.0462059,71.7005594,82.4398379,84.757802,77.9501087,86.6409046,94.3346633
83.1776668,77.9700603,69.2514703,82.2854239,88.3489277,81.8775128,92.2963829,94.2486532
81.779723,82.421765,80.5084001,82.9368597,87.9954463,81.4057792,91.2249401,93.1627268
80.6817069,87.8817538,71.4899019,82.5752842,86.3525291,77.7145442,89.8523513,89.8210407
81.6467543,78.0732654,67.7319557,84.0052523,89.6125922,79.1274535,91.3747562,91.158302
81.6797019,77.255551,69.3337302,84.208308,87.4084006,84.5362292,91.1396153,93.0119598
75.978437,82.6658105,75.3657254,85.5074891,91.2984615,75.1973636,92.0150294,92.9719048
80.0337755,83.3323661,71.3390763,88.0477801,86.7429432,82.0712448,89.5624395,94.3920445
"""]
if __name__ == "__main__":
    main()
