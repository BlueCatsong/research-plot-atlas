"""重复测量四分位雷达  /  Quantile envelope radar   ·   radar_band
同向评分的中位轮廓与四分位带，配逐指标原始点
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_radar_band.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  感知质量与时效   /   mineral   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
  02  识别性能与部署   /   spectrum   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
  03  采集系统评分   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
  04  多模型指标权衡   /   ember   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
  05  巡检性能指标   /   bloom   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
  06  导航与能耗评分   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。
参考入口  https://github.com/NewGuy012/spider_plot  ·  https://github.com/mjskay/ggdist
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
        "name": "感知质量与时效",
        "x": "Metric",
        "y": "Score",
        "h": ["Recall", "Speed", "Safety", "Precision", "Utility"],
        "palette": "mineral",
        "rows": 36,
        "cols": 5,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682800,
    },
    {
        "name": "识别性能与部署",
        "x": "Metric",
        "y": "Score",
        "h": ["Accuracy", "Speed", "Safety", "Cost", "Recall", "Stability"],
        "palette": "spectrum",
        "rows": 36,
        "cols": 6,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682801,
    },
    {
        "name": "采集系统评分",
        "x": "Metric",
        "y": "Score",
        "h": ["Quality", "Speed", "Range", "Safety", "Energy", "Repeat"],
        "palette": "fusion",
        "rows": 36,
        "cols": 6,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682802,
    },
    {
        "name": "多模型指标权衡",
        "x": "Metric",
        "y": "Score",
        "h": ["Recall", "F1", "Speed", "Stability", "Utility", "Safety"],
        "palette": "ember",
        "rows": 36,
        "cols": 6,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682803,
    },
    {
        "name": "巡检性能指标",
        "x": "Metric",
        "y": "Score",
        "h": ["Speed", "Power", "Recall", "Utility", "Safety", "Accuracy", "Range"],
        "palette": "bloom",
        "rows": 36,
        "cols": 7,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682804,
    },
    {
        "name": "导航与能耗评分",
        "x": "Metric",
        "y": "Score",
        "h": ["Quality", "Range", "Precision", "Speed", "Comfort", "Energy", "Safety", "Recall"],
        "palette": "fusion",
        "rows": 36,
        "cols": 8,
        "note": "每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。",
        "seed": 682805,
    },
]
KEY = "radar_band"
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
    figsize=(9.7, 5.0),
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
        scoreCheck(D)
        if len(D) < 4:
            raise ValueError("At least four trials are required")
        b = radarPair(f, a)
        x, y = webFrame(a, h)
        lo, med, hi = sampleQuant(D, [0.25, 0.5, 0.75])
        for j in range(len(h)):
            k = [j - 1, j, j, j - 1]
            v = [lo[j - 1], lo[j], hi[j], hi[j - 1]]
            a.fill(x[k] * v, y[k] * v, fc=tint(P[0], 0.48), ec="none", zorder=1)
        for v in [lo, hi]:
            a.plot(
                np.r_[x * v, x[0] * v[0]], np.r_[y * v, y[0] * v[0]], color=P[0], lw=0.97, zorder=2
            )
        webTrace(a, x, y, med, P[0], 0, False, 2.05)
        a.set_xlabel("Score   /   0 to 1 in steps of 0.25", fontsize=10)
        panelName(a, "Median and interquartile band")
        b.set_xlim(-0.035, 1.035)
        rowFrame(b, h, len(h))
        for j, v in enumerate(D.T):
            b.scatter(
                v,
                j + 1 + swarm(v, 0.26),
                s=13,
                lw=0.5,
                edgecolors=tint(P[0], 0.24),
                facecolors=tint(P[0], 0.78),
            )
            b.plot(
                [lo[j], hi[j]], [j + 1] * 2, color=P[0], lw=3.75, solid_capstyle="butt", zorder=3
            )
            b.plot(
                med[j], j + 1, "D", ms=5.7, mfc="white", mec=tint(P[0], -0.2), mew=1.5, zorder=5
            )
        panelName(b, f"Individual trials   /   n = {len(D)}")
        b.set_xlabel(yl)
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


def sampleQuant(data, p):
    return np.quantile(data, p, axis=0)


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


def scoreCheck(D):
    if np.min(D) < 0 or np.max(D) > 1 or D.shape[1] < 3:
        raise ValueError(
            "Use at least three higher-is-better metrics, already on a common 0 to 1 scale"
        )


def webFrame(ax, h, mode=0, fs=9.25):
    # The common scale is fixed. Never stretch a poor score to the outer ring.
    t = np.pi / 2 - 2 * np.pi * np.arange(len(h)) / len(h)
    x = np.cos(t)
    y = np.sin(t)
    ax.set(xlim=(-1.52, 1.52), ylim=(-1.245, 1.245), xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    if mode < 2:
        for k in range(4, 0, -1):
            v = k * 0.25
            tx = x
            ty = y
            if mode:
                z = np.linspace(0, 2 * np.pi, 241)
                tx = np.cos(z)
                ty = np.sin(z)
            ax.fill(
                tx * v,
                ty * v,
                color="#eef2f7" if k % 2 == 0 else "#ffffff",
                ec="#8897a6" if k == 4 else "#b2becb",
                lw=0.95 if k == 4 else 0.62,
                zorder=-8 + (4 - k) * 0.3,
            )
        if not mode:
            for xi, yi in zip(x, y):
                ax.plot([0, xi], [0, yi], lw=0.7, color="#a3b0bf", zorder=-4)
    for name, xi, yi in zip(h, x, y):
        ha = "center" if abs(xi) < 0.15 else ("left" if xi > 0 else "right")
        centerLabel(ax, xi * 1.064, yi * 1.125, name, fs, ha)
    return x, y


def webTrace(ax, x, y, v, c, j, fill=True, width=1.85):
    X = x * v
    Y = y * v
    if fill:
        ax.fill(X, Y, fc=c, alpha=0.095, ec="none", zorder=1)
    (handle,) = ax.plot(
        np.r_[X, X[0]],
        np.r_[Y, Y[0]],
        color=tint(c, -0.075),
        lw=width,
        ls=["-", "--", "-.", ":"][j % 4],
        marker="os^Dvp"[j % 6],
        ms=5.45,
        mec=tint(c, -0.16),
        mfc="white" if j % 2 else c,
        mew=1.25,
        zorder=4 + j * 0.05,
    )
    return handle


def radarPair(f, a):
    a.set_position([0.024, 0.125, 0.49, 0.752])
    b = f.add_axes([0.63, 0.125, 0.345, 0.752])
    return b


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
SAMPLES = ["""Recall,Speed,Safety,Precision,Utility
0.75,0.39,0.49,0.75,0.66
0.81,0.22,0.83,0.71,0.55
0.99,0.46,0.88,0.55,0.7
0.87,0.31,0.78,0.85,0.58
0.99,0.42,0.88,0.59,0.65
0.8,0.64,0.79,0.93,0.63
0.51,0.65,0.49,0.75,0.57
0.68,0.61,0.73,0.92,0.52
0.99,0.43,0.99,0.66,0.54
0.75,0.55,0.84,0.75,0.54
0.99,0.35,0.99,0.98,0.69
0.74,0.5,0.94,0.9,0.76
0.98,0.45,0.89,0.79,0.81
0.64,0.55,0.68,0.7,0.68
0.99,0.43,0.96,0.68,0.77
0.59,0.35,0.83,0.92,0.72
0.85,0.41,0.72,0.99,0.74
0.79,0.33,0.6,0.74,0.63
0.45,0.65,0.42,0.62,0.65
0.92,0.33,0.74,0.8,0.53
0.91,0.73,0.76,0.71,0.44
0.81,0.42,0.99,0.84,0.63
0.64,0.45,0.59,0.85,0.75
0.78,0.35,0.88,0.86,0.59
0.84,0.52,0.8,0.6,0.6
0.75,0.34,0.77,0.66,0.74
0.81,0.21,0.63,0.81,0.57
0.6,0.64,0.89,0.78,0.65
0.61,0.32,0.63,0.9,0.51
0.99,0.54,0.79,0.86,0.56
0.99,0.33,0.78,0.89,0.77
0.76,0.21,0.68,0.65,0.49
0.82,0.3,0.84,0.68,0.67
0.99,0.52,0.8,0.81,0.47
0.73,0.34,0.69,0.65,0.67
0.67,0.45,0.99,0.66,0.51
""",
"""Accuracy,Speed,Safety,Cost,Recall,Stability
0.6,0.71,0.63,0.75,0.08,0.71
0.76,0.99,0.39,0.74,0.61,0.73
0.49,0.67,0.38,0.63,0.29,0.45
0.77,0.39,0.59,0.8,0.4,0.55
0.7,0.61,0.99,0.61,0.4,0.6
0.26,0.65,0.57,0.67,0.44,0.56
0.67,0.54,0.95,0.59,0.69,0.42
0.6,0.22,0.79,0.64,0.99,0.2
0.31,0.47,0.54,0.7,0.13,0.76
0.75,0.13,0.68,0.78,0.24,0.91
0.63,0.72,0.53,0.65,0.1,0.99
0.35,0.37,0.67,0.64,0.24,0.7
0.61,0.58,0.59,0.56,0.48,0.88
0.33,0.28,0.65,0.83,0.05,0.61
0.59,0.3,0.78,0.7,0.14,0.46
0.66,0.39,0.48,0.61,0.46,0.75
0.33,0.63,0.35,0.75,0.25,0.99
0.72,0.38,0.85,0.8,0.46,0.9
0.57,0.41,0.94,0.69,0.76,0.46
0.52,0.47,0.52,0.52,0.33,0.85
0.55,0.21,0.76,0.63,0.05,0.99
0.99,0.32,0.61,0.69,0.21,0.55
0.57,0.54,0.66,0.64,0.69,0.51
0.52,0.46,0.63,0.63,0.57,0.93
0.58,0.75,0.99,0.65,0.05,0.55
0.39,0.64,0.8,0.68,0.56,0.55
0.33,0.2,0.46,0.66,0.33,0.36
0.42,0.24,0.78,0.74,0.21,0.28
0.54,0.42,0.13,0.65,0.51,0.83
0.33,0.22,0.63,0.86,0.54,0.49
0.52,0.31,0.37,0.62,0.17,0.34
0.37,0.36,0.82,0.75,0.46,0.72
0.44,0.48,0.56,0.62,0.61,0.53
0.41,0.32,0.79,0.73,0.59,0.78
0.5,0.78,0.47,0.61,0.34,0.26
0.79,0.31,0.85,0.71,0.18,0.72
""",
"""Quality,Speed,Range,Safety,Energy,Repeat
0.87,0.92,0.5,0.64,0.55,0.41
0.58,0.51,0.55,0.48,0.7,0.49
0.79,0.74,0.52,0.63,0.82,0.4
0.48,0.45,0.61,0.69,0.82,0.4
0.99,0.54,0.43,0.41,0.76,0.43
0.63,0.64,0.39,0.49,0.64,0.34
0.69,0.31,0.55,0.75,0.76,0.56
0.79,0.64,0.45,0.27,0.75,0.54
0.99,0.69,0.64,0.25,0.71,0.49
0.44,0.88,0.3,0.29,0.6,0.59
0.99,0.59,0.51,0.49,0.97,0.44
0.83,0.7,0.45,0.38,0.43,0.39
0.93,0.73,0.41,0.38,0.68,0.28
0.68,0.38,0.7,0.5,0.27,0.54
0.99,0.6,0.57,0.62,0.67,0.5
0.68,0.68,0.27,0.53,0.99,0.52
0.62,0.72,0.58,0.45,0.94,0.29
0.89,0.56,0.39,0.38,0.29,0.57
0.99,0.74,0.44,0.5,0.59,0.33
0.99,0.39,0.3,0.43,0.47,0.4
0.64,0.8,0.69,0.32,0.82,0.47
0.73,0.7,0.42,0.46,0.55,0.34
0.98,0.86,0.78,0.72,0.45,0.46
0.99,0.57,0.71,0.4,0.21,0.34
0.99,0.46,0.34,0.63,0.83,0.57
0.99,0.87,0.73,0.34,0.66,0.39
0.9,0.38,0.67,0.72,0.99,0.37
0.75,0.58,0.62,0.35,0.57,0.31
0.99,0.83,0.92,0.45,0.54,0.41
0.72,0.64,0.34,0.53,0.55,0.55
0.83,0.68,0.49,0.32,0.88,0.46
0.99,0.46,0.5,0.49,0.66,0.62
0.92,0.7,0.45,0.6,0.43,0.56
0.71,0.71,0.45,0.57,0.87,0.54
0.56,0.87,0.69,0.5,0.27,0.46
0.38,0.73,0.4,0.6,0.83,0.51
""",
"""Recall,F1,Speed,Stability,Utility,Safety
0.8,0.42,0.49,0.36,0.54,0.62
0.5,0.62,0.44,0.6,0.48,0.64
0.56,0.54,0.46,0.58,0.27,0.53
0.5,0.57,0.32,0.22,0.39,0.71
0.59,0.44,0.55,0.38,0.28,0.9
0.49,0.66,0.39,0.71,0.42,0.55
0.59,0.61,0.26,0.55,0.39,0.71
0.45,0.43,0.46,0.64,0.43,0.74
0.76,0.67,0.4,0.6,0.46,0.54
0.64,0.37,0.36,0.49,0.57,0.45
0.61,0.83,0.42,0.56,0.46,0.59
0.61,0.67,0.41,0.54,0.54,0.79
0.59,0.34,0.45,0.54,0.43,0.47
0.52,0.92,0.37,0.61,0.37,0.68
0.36,0.35,0.5,0.8,0.63,0.74
0.63,0.59,0.33,0.63,0.43,0.78
0.51,0.72,0.52,0.41,0.58,0.99
0.94,0.75,0.33,0.58,0.44,0.76
0.81,0.87,0.45,0.69,0.52,0.51
0.7,0.5,0.48,0.54,0.77,0.76
0.55,0.42,0.56,0.67,0.33,0.63
0.68,0.64,0.55,0.67,0.63,0.54
0.58,0.61,0.49,0.58,0.38,0.8
0.68,0.5,0.48,0.56,0.51,0.53
0.48,0.74,0.54,0.58,0.41,0.65
0.51,0.53,0.54,0.44,0.41,0.82
0.73,0.41,0.56,0.64,0.65,0.57
0.58,0.55,0.25,0.58,0.45,0.48
0.63,0.51,0.65,0.64,0.35,0.5
0.66,0.47,0.35,0.72,0.47,0.48
0.4,0.41,0.5,0.48,0.48,0.5
0.6,0.8,0.58,0.48,0.34,0.74
0.56,0.77,0.4,0.45,0.23,0.87
0.4,0.82,0.56,0.74,0.45,0.87
0.81,0.69,0.6,0.62,0.52,0.76
0.51,0.42,0.31,0.62,0.76,0.88
""",
"""Speed,Power,Recall,Utility,Safety,Accuracy,Range
0.49,0.4,0.81,0.76,0.46,0.83,0.48
0.77,0.46,0.54,0.71,0.58,0.47,0.47
0.53,0.41,0.35,0.65,0.65,0.42,0.37
0.5,0.61,0.44,0.94,0.41,0.42,0.68
0.59,0.43,0.63,0.78,0.54,0.69,0.6
0.61,0.16,0.44,0.8,0.52,0.36,0.53
0.79,0.28,0.58,0.77,0.62,0.57,0.46
0.58,0.41,0.41,0.62,0.62,0.59,0.4
0.49,0.4,0.5,0.63,0.53,0.57,0.53
0.52,0.57,0.69,0.58,0.52,0.5,0.64
0.62,0.45,0.62,0.76,0.61,0.81,0.63
0.5,0.38,0.76,0.87,0.54,0.19,0.69
0.58,0.35,0.81,0.74,0.57,0.61,0.51
0.3,0.49,0.64,0.54,0.53,0.35,0.4
0.57,0.6,0.54,0.76,0.49,0.61,0.58
0.88,0.56,0.54,0.73,0.56,0.09,0.52
0.6,0.38,0.53,0.63,0.46,0.78,0.38
0.99,0.51,0.61,0.79,0.74,0.39,0.37
0.46,0.48,0.59,0.66,0.43,0.44,0.8
0.24,0.42,0.86,0.74,0.59,0.65,0.52
0.91,0.51,0.72,0.84,0.39,0.11,0.69
0.55,0.5,0.71,0.69,0.54,0.4,0.35
0.63,0.46,0.64,0.76,0.37,0.59,0.34
0.58,0.51,0.99,0.72,0.47,0.46,0.46
0.44,0.48,0.68,0.93,0.52,0.28,0.41
0.69,0.59,0.9,0.72,0.75,0.27,0.31
0.88,0.55,0.9,0.73,0.45,0.05,0.62
0.61,0.37,0.67,0.47,0.58,0.55,0.49
0.58,0.52,0.54,0.88,0.43,0.48,0.31
0.64,0.35,0.7,0.91,0.6,0.46,0.42
0.56,0.56,0.36,0.81,0.6,0.41,0.67
0.47,0.51,0.81,0.82,0.45,0.49,0.57
0.33,0.43,0.36,0.74,0.64,0.3,0.3
0.45,0.35,0.55,0.99,0.53,0.62,0.46
0.32,0.59,0.52,0.89,0.73,0.6,0.36
0.39,0.26,0.78,0.62,0.62,0.28,0.61
""",
"""Quality,Range,Precision,Speed,Comfort,Energy,Safety,Recall
0.54,0.71,0.42,0.61,0.8,0.46,0.53,0.73
0.57,0.58,0.51,0.25,0.83,0.3,0.48,0.63
0.41,0.61,0.33,0.36,0.75,0.7,0.58,0.48
0.48,0.81,0.82,0.62,0.64,0.58,0.49,0.69
0.33,0.5,0.44,0.85,0.85,0.67,0.7,0.49
0.5,0.67,0.43,0.38,0.99,0.11,0.47,0.52
0.56,0.61,0.16,0.52,0.68,0.57,0.73,0.8
0.48,0.68,0.75,0.25,0.56,0.54,0.52,0.56
0.5,0.67,0.41,0.43,0.62,0.48,0.65,0.48
0.59,0.46,0.77,0.64,0.77,0.5,0.6,0.66
0.41,0.61,0.72,0.56,0.76,0.54,0.55,0.31
0.48,0.65,0.37,0.45,0.94,0.81,0.45,0.51
0.55,0.65,0.66,0.52,0.75,0.45,0.59,0.4
0.43,0.77,0.4,0.41,0.48,0.77,0.38,0.73
0.58,0.58,0.9,0.35,0.71,0.48,0.53,0.69
0.48,0.59,0.39,0.63,0.6,0.65,0.62,0.4
0.52,0.42,0.44,0.28,0.49,0.35,0.64,0.48
0.59,0.91,0.56,0.43,0.62,0.7,0.73,0.85
0.57,0.69,0.27,0.2,0.84,0.76,0.55,0.68
0.63,0.84,0.65,0.45,0.79,0.27,0.54,0.76
0.75,0.62,0.54,0.32,0.99,0.62,0.73,0.44
0.53,0.51,0.54,0.57,0.64,0.56,0.57,0.5
0.52,0.72,0.58,0.38,0.87,0.48,0.31,0.52
0.4,0.75,0.62,0.38,0.87,0.29,0.65,0.57
0.61,0.56,0.45,0.62,0.97,0.9,0.49,0.55
0.61,0.62,0.7,0.42,0.38,0.64,0.42,0.6
0.45,0.79,0.52,0.53,0.42,0.23,0.69,0.86
0.55,0.63,0.43,0.6,0.87,0.99,0.47,0.7
0.53,0.86,0.63,0.4,0.6,0.5,0.56,0.25
0.38,0.78,0.57,0.5,0.8,0.45,0.53,0.48
0.53,0.65,0.5,0.64,0.6,0.22,0.57,0.28
0.43,0.73,0.24,0.23,0.78,0.5,0.66,0.62
0.44,0.59,0.51,0.36,0.73,0.41,0.47,0.54
0.27,0.68,0.51,0.4,0.8,0.69,0.63,0.37
0.24,0.64,0.38,0.43,0.61,0.57,0.67,0.68
0.51,0.42,0.55,0.29,0.93,0.83,0.55,0.36
"""]
if __name__ == "__main__":
    main()
