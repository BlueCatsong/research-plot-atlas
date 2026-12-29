"""双窗局部放大折线图  /  Twin zoom windows   ·   zoom_dual
在同一张图中比较瞬态尖峰和稳定段的细微差异
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_zoom_dual.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  双峰载荷   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓变温升   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  04  周期振动   /   ember   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  05  阻尼振荡   /   bloom   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  06  短时脉冲   /   prism   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
        "name": "冲击与回稳",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "balance",
        "rows": 241,
        "cols": 5,
        "seed": 1591714100,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "fusion",
        "rows": 241,
        "cols": 5,
        "seed": 1205268622,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "tide",
        "rows": 241,
        "cols": 5,
        "seed": 819052568,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "ember",
        "rows": 241,
        "cols": 5,
        "seed": 783635899,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "bloom",
        "rows": 241,
        "cols": 5,
        "seed": 1504863533,
    },
    {
        "name": "短时脉冲",
        "x": "Time (s)",
        "y": "Current (A)",
        "h": ["Time", "S01", "S02", "S03"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "prism",
        "rows": 241,
        "cols": 4,
        "seed": 1086010519,
    },
]
KEY = "zoom_dual"
OPTIONS = dict(
    width=1.75,
    size=5.4,
    marks=10,
    markers="os^Dv<>phX*+",
    styles=["-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", "-.", ":"],
    fill=False,
    font="Times New Roman",
    fontsize=11,
    ordered=False,
    zoom=None,
    zoom2=None,
    focus=1,
    threshold=None,
    grid=False,
    figsize=(8.95, 5.42),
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
        x = D[:, 0]
        Y = D[:, 1:]
        double = KEY in ("zoom_dual", "zoom_stack")
        below = KEY == "zoom_stack"
        tail = KEY == "log_tail"
        # 自动计算纵向范围。也可给 zoom 传入 [xmin,xmax] 或 [xmin,xmax,ymin,ymax]。
        ratios = [(0.245, 0.395), (0.66, 0.801)]
        if KEY == "dropout_zoom":
            ratios[0] = (0.691, 0.765)
        if tail:
            ratios[0] = (0.78, 0.99)
        if below:
            a.set_position([0.11, 0.535, 0.85, 0.35])
        else:
            a.set_position([0.113, 0.145, 0.84, 0.73])
        lineSet(a, x, Y, h, trace, not tail, False)
        legend(a, 4 if Y.shape[1] > 6 else 6)
        axes_label(a, None if below else xl, yl)
        if tail:
            a.set_yscale("log")
            a.set_ylim(np.min(Y) * 0.6, np.max(Y) * 1.55)
        else:
            a.set_ylim(withPadding(Y, 0.08, 0.15 if below else 1.14))
        for i in range(2 if double else 1):
            reg = windowRange(x, Y, o["zoom2" if i else "zoom"], ratios[i])
            if tail:
                reg = (*reg[:2], max(np.min(Y) * 0.65, reg[2]), reg[3])
                if o["zoom"] is None or len(o["zoom"]) == 2:
                    reg = (*reg[:3], reg[3] * (reg[3] / reg[2]) ** 0.155)
            if below:
                pos = [0.11 + i * 0.453, 0.126, 0.395, 0.24]
            elif double:
                pos = [0.145 + i * 0.425, 0.597, 0.355, 0.236]
            elif tail:
                pos = [0.56, 0.616, 0.354, 0.229]
            else:
                pos = [0.501, 0.588, 0.408, 0.238]
            ins = f.add_axes(pos)
            if tail:
                ins.set_yscale("log")
            zoomDraw(ins, x, Y, reg, trace, KEY == "dropout_zoom")
            if below:
                axes_label(ins, xl)
            if tail:
                ins.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1g}"))
                ins.minorticks_off()
            zoomLink(f, a, ins, reg, tint(P[i], -0.18), not below)
            ins.text(
                0.915 if tail else 0.035,
                0.93,
                chr(65 + i),
                ha="left",
                va="top",
                transform=ins.transAxes,
                color=ink,
                fontsize=9,
                weight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.84, pad=1),
            )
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


def lineSet(ax, x, Y, h, trace, marks=True, show=True):
    for i, y in enumerate(Y.T):
        trace(ax, x, y, i, h[i + 1], marks)
    ax.set_xlim(x[0], x[-1])
    if show:
        legend(ax, 4 if Y.shape[1] >= 7 else min(6, Y.shape[1]))


def windowRange(x, Y, request, ratio):
    if request is None:
        request = x[0] + (x[-1] - x[0]) * np.array(ratio)
    lo, hi = request[:2]
    select = (x >= lo) & (x <= hi)
    if select.sum() < 2:
        raise ValueError("Zoom window needs at least two data points")
    val = Y[select]
    y0, y1 = np.nanmin(val), np.nanmax(val)
    pad = max(0.12 * (y1 - y0), abs(y1) * 0.004, 1e-9)
    return (lo, hi, y0 - pad, y1 + pad) if len(request) == 2 else tuple(request)


def zoomLink(f, main, detail, region, c, top=True):
    lo, hi, y0, y1 = region
    main.add_patch(
        Rectangle(
            (lo, y0),
            hi - lo,
            y1 - y0,
            lw=1.3,
            ls="--",
            edgecolor=c,
            facecolor=(*to_rgb(c), 0.055),
            zorder=5,
        )
    )
    detail.set(xlim=(lo, hi), ylim=(y0, y1))
    detail.tick_params(axis="both", labelsize=8, pad=2)
    detail.xaxis.set_major_locator(MaxNLocator(4))
    if detail.get_yscale() == "linear":
        detail.yaxis.set_major_locator(MaxNLocator(3))
    for spine in detail.spines.values():
        spine.set(visible=True, edgecolor="black", linewidth=1)
    for xx, u in [(lo, 0), (hi, 1)]:
        line = ConnectionPatch(
            (xx, y1 if top else y0),
            (u, -0.132 if top else 1),
            coordsA="data",
            coordsB="axes fraction",
            axesA=main,
            axesB=detail,
            color=c,
            alpha=0.58,
            lw=0.8,
            ls="--",
            clip_on=False,
        )
        line.set_in_layout(False)
        f.add_artist(line)


def zoomDraw(ax, x, Y, reg, trace, marks=False):
    lo, hi, y0, y1 = reg
    mask = (x >= lo) & (x <= hi)
    for i, row in enumerate(Y.T):
        trace(ax, x[mask], row[mask], i, None, marks, lw=1.28, ms=3.8)
    ax.set(xlim=(lo, hi), ylim=(y0, y1))


def withPadding(arr, lo=0.06, hi=0.12):
    y0, y1 = np.nanmin(arr), np.nanmax(arr)
    span = max(y1 - y0, 1e-8)
    return y0 - lo * span, y1 + hi * span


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
SAMPLES = ["""Time,S01,S02,S03,S04
0,6.02301593,11.5480836,15.4405506,19.1027959
0.0416666667,5.74744187,11.3351326,15.6526829,19.6229963
0.0833333333,6.15508532,11.2731604,15.1857709,18.4624243
0.125,5.92353035,11.1574889,15.3012043,18.3136704
0.166666667,6.06537117,11.0311411,15.5759053,18.0572732
0.208333333,6.20837558,11.0433018,15.1846187,18.2143717
0.25,6.23771199,10.9275091,14.6415916,17.4517201
0.291666667,5.94433672,11.0260879,14.7970717,17.5370269
0.333333333,6.6638552,11.0075398,14.3013072,17.2493735
0.375,6.53167554,10.962624,13.9137228,17.0609462
0.416666667,6.50894709,10.8950945,13.8578352,16.8177018
0.458333333,6.61693528,10.5651778,13.4744575,16.4535054
0.5,7.06846217,10.7031908,13.3041207,16.5734175
0.541666667,6.52331234,11.0001219,13.4062919,16.2984682
0.583333333,6.75652398,10.4404197,12.9534329,16.0226072
0.625,6.1347949,10.0322012,12.8605068,15.7188669
0.666666667,6.40137865,10.0935892,12.6434834,16.2171152
0.708333333,6.57927433,9.57255365,12.9111264,15.6162258
0.75,6.61336758,9.40999395,12.4003652,15.2245069
0.791666667,6.2888663,9.20964863,12.0848411,15.5721009
0.833333333,6.50358927,9.08533911,12.4318485,15.2045656
0.875,6.4885062,9.41575112,12.0800276,15.0979155
0.916666667,6.19538826,8.89043045,12.0593355,15.392747
0.958333333,5.84432935,8.676765,11.6567231,15.4257675
1,6.29709759,8.98664504,11.7053444,15.0971647
1.04166667,5.25811818,8.63991032,11.6534792,14.8395193
1.08333333,6.06430643,8.71290824,11.4096535,14.61061
1.125,5.87309712,8.78685141,11.4023783,14.6341361
1.16666667,5.82544375,8.45759862,11.5697843,15.1716357
1.20833333,5.85076495,8.21806229,11.4302155,14.8209708
1.25,5.45884155,8.43260986,11.9846274,14.9477279
1.29166667,5.76197102,8.29086228,11.6093301,14.81102
1.33333333,5.64964757,8.32807948,11.982157,14.5097326
1.375,4.91519878,8.05592696,11.4654306,14.3791914
1.41666667,5.36685019,7.93711513,11.2125256,14.4156992
1.45833333,5.37321276,8.40967284,11.0925076,14.8152406
1.5,4.97124198,8.32033735,11.5517733,14.5264931
1.54166667,5.15262127,8.27178353,11.2426421,14.3383446
1.58333333,5.53710847,7.58725517,11.7884539,14.543611
1.625,5.23383721,8.24940727,12.0917721,14.4041376
1.66666667,5.05217075,8.65440826,11.4913065,14.6698411
1.70833333,5.40912432,8.19760043,11.9228215,14.8833465
1.75,5.194434,8.2578678,11.6322162,14.7390141
1.79166667,5.13049947,8.64577709,11.9847018,14.3791195
1.83333333,5.18186041,8.93665448,11.8215683,14.5304527
1.875,5.42165196,8.34765287,11.7764187,14.0089773
1.91666667,5.58613214,9.11047669,12.0158683,14.3960895
1.95833333,5.13892491,8.96285869,12.0342537,15.0158198
2,5.48614329,9.0041521,12.1306245,14.6113457
2.04166667,5.73711085,9.38399944,12.0822684,14.9438008
2.08333333,5.83206621,9.02666569,11.9070825,14.7649373
2.125,5.74298317,9.31615905,12.8821961,14.8336034
2.16666667,6.29412145,9.73064972,12.185905,15.3146179
2.20833333,5.87784391,9.81861247,12.3339875,15.3719947
2.25,6.77192263,10.4789791,13.3222162,15.776045
2.29166667,7.57134865,10.5556774,12.955427,15.8024796
2.33333333,8.17396612,11.0454325,13.4738606,15.9678629
2.375,8.82094287,11.7009127,13.5836779,16.2498255
2.41666667,9.98023148,12.0600137,14.5813361,17.1828184
2.45833333,11.0206847,13.3152705,15.2395082,18.3485406
2.5,13.5374791,14.8020553,16.2791992,18.6149926
2.54166667,15.4211082,16.8320585,18.0282804,19.8333951
2.58333333,18.6793979,19.0118395,19.6135106,21.8757338
2.625,22.1968698,21.0840881,21.6190512,23.4553761
2.66666667,26.9347257,25.4657874,25.0201469,26.3310905
2.70833333,31.775304,30.1080442,28.170467,28.7842148
2.75,35.5284667,34.3032118,33.2502108,33.3096058
2.79166667,39.2377278,39.1539708,37.9023677,37.9678789
2.83333333,42.2142346,42.2797321,41.8208399,42.8098556
2.875,43.9306419,44.8989147,45.8666037,47.430468
2.91666667,44.5395096,46.86587,48.5255693,50.8829142
2.95833333,44.4841563,46.9439881,50.2644805,53.7769571
3,43.3444488,47.8655134,51.4853644,55.7199254
3.04166667,41.9257924,46.7602507,51.308026,57.2837585
3.08333333,39.7064257,45.071267,50.8007636,56.9631843
3.125,36.7587756,43.073396,49.3256636,56.437248
3.16666667,34.3303806,40.4201934,47.317525,55.3258125
3.20833333,32.2083448,37.8645325,44.8314264,52.1711323
3.25,29.6291426,35.5951975,42.5282793,50.5786739
3.29166667,27.9437081,33.696249,40.0617541,48.2457996
3.33333333,27.2351373,32.0770927,38.4681257,46.3725819
3.375,26.4567431,30.7815,36.9370118,44.0616584
3.41666667,26.3667145,30.4457304,35.9366761,42.7654151
3.45833333,26.3464795,30.2707997,36.2424699,42.091938
3.5,26.4532366,30.5451639,35.8272575,41.2206395
3.54166667,26.2127826,30.8881285,35.6227571,41.8445432
3.58333333,26.2115558,30.8194177,36.0371927,41.729882
3.625,26.1538534,31.4354037,36.3981817,42.1955794
3.66666667,25.3949438,30.6864866,36.3568433,42.0417129
3.70833333,25.3536877,30.4549194,36.8039462,42.1461671
3.75,24.210511,29.4927677,36.5272591,41.7422661
3.79166667,23.2911005,29.5752873,35.6438233,41.8202502
3.83333333,22.5160125,28.6553201,35.0442761,40.9796553
3.875,21.9318976,27.8362505,34.0041847,40.0420904
3.91666667,20.6658034,26.3681322,33.1564844,39.1951477
3.95833333,19.9995663,26.3008929,32.1396635,37.6970582
4,19.7282139,25.4330495,31.424889,36.5207613
4.04166667,19.6031221,25.3256071,31.0373285,35.7858717
4.08333333,19.4115792,25.072994,30.7425274,34.9343699
4.125,20.3302346,24.9859883,30.7296199,34.5349225
4.16666667,20.7579247,25.9428479,30.8123079,34.0559112
4.20833333,21.8158092,26.7418167,30.9826616,34.1408851
4.25,21.9633386,27.2430184,31.7947625,34.5140122
4.29166667,22.9026399,27.8096427,32.3076187,34.6797405
4.33333333,24.2318325,28.8831423,32.477199,35.3825956
4.375,24.5738561,29.313592,33.4775972,35.1977627
4.41666667,24.9942358,29.8004021,33.6048884,36.2236256
4.45833333,25.2111763,30.5115771,34.460075,36.1392012
4.5,25.2118538,30.1120374,34.1041342,36.882117
4.54166667,24.8484649,30.4879615,34.1064236,36.4072273
4.58333333,24.3139712,29.9352741,33.5992336,36.1119692
4.625,23.7858333,29.4529017,33.1033718,35.8967072
4.66666667,22.8235015,28.47427,32.5499419,35.176539
4.70833333,22.9940334,27.5945588,32.0853166,34.1456764
4.75,22.1741709,27.6256025,30.5258677,33.8261796
4.79166667,22.2041538,26.8524951,30.4562259,33.6102537
4.83333333,21.9778463,26.2039714,29.1271868,31.7581351
4.875,21.4566329,25.7692496,28.6526439,31.6987038
4.91666667,22.0682147,25.5957596,28.5120391,30.9681587
4.95833333,21.9103893,25.905307,27.6554688,30.3957161
5,22.6673672,25.631874,27.7070191,30.1620641
5.04166667,23.4040288,25.8963952,27.677892,30.223781
5.08333333,23.873669,26.1508871,28.0931222,30.7158002
5.125,23.8589561,26.9582208,28.8945087,30.9478304
5.16666667,24.447209,26.7119131,28.7014897,31.7153383
5.20833333,24.8744788,27.5931161,29.93654,31.294332
5.25,24.6235407,27.2058341,29.3943259,32.0945576
5.29166667,24.7341477,27.3822539,29.8245852,32.285724
5.33333333,24.3844623,27.7059481,29.9564967,32.7037869
5.375,24.1780175,26.7871069,29.4142884,32.9328219
5.41666667,23.5446589,26.6647314,29.1365643,32.4153372
5.45833333,23.741073,25.8396148,29.1909391,32.8569693
5.5,22.7008194,25.8132096,28.8128318,32.2017743
5.54166667,22.8251058,24.6873813,28.1688055,31.9590729
5.58333333,22.1082786,24.7256127,27.6639875,31.6335956
5.625,22.1842605,24.1743221,27.4681597,31.3057658
5.66666667,21.9620626,23.6938555,27.5831787,31.2030577
5.70833333,21.5750976,24.1152229,26.8859475,30.7060367
5.75,21.6447682,23.8836048,26.9587919,30.57223
5.79166667,21.94246,24.5215208,26.724786,30.2537464
5.83333333,21.9063959,24.1174809,27.442141,30.6444045
5.875,22.6260018,24.3725675,27.9448839,30.8660366
5.91666667,22.1042313,24.4003316,27.7128634,30.9906704
5.95833333,23.1717804,25.2819991,28.1537786,31.3042201
6,22.7578802,25.3551596,28.9947563,31.9360358
6.04166667,22.9731264,25.4652046,28.9831901,31.9442961
6.08333333,23.5426763,25.9225183,29.384257,32.4259707
6.125,23.2051926,26.0792531,29.4587499,32.6442061
6.16666667,22.9367374,25.9501648,29.8637111,32.8352739
6.20833333,22.5059968,25.8956577,29.6487637,32.8809686
6.25,22.6613796,26.3949983,29.933152,33.1373161
6.29166667,22.2576265,26.4400208,29.3501659,33.6100808
6.33333333,22.3709278,25.4231942,30.1953136,33.4114875
6.375,21.4192828,25.7544674,29.7052496,33.234663
6.41666667,22.1179488,25.4933617,29.6789073,32.3206987
6.45833333,22.1792125,25.5069697,29.5004847,32.6321716
6.5,21.7995807,25.5429571,29.0826576,32.6524712
6.54166667,22.0656483,26.2372781,29.4913011,32.8574694
6.58333333,22.7569262,25.6854409,29.3760862,32.7661733
6.625,22.8966674,25.9054587,29.3847495,32.2811772
6.66666667,23.2553391,26.3071124,29.5170016,32.315802
6.70833333,23.3297824,26.2261908,29.8607903,33.0002991
6.75,23.7939026,27.4861192,29.9279721,33.250793
6.79166667,23.6861696,27.5599734,30.5579182,34.0257496
6.83333333,24.7637998,28.0516442,31.0975245,34.4324523
6.875,25.5292151,28.7203555,31.6831557,35.272427
6.91666667,25.8508726,29.0738615,32.0942177,35.6080935
6.95833333,26.0068684,29.2970625,32.3765589,36.0193721
7,26.7567992,30.1848605,33.2525128,36.5696038
7.04166667,26.8245804,29.9978182,33.3224453,36.9810487
7.08333333,27.044548,30.5135633,33.5545729,37.2109242
7.125,28.0254046,31.4079699,33.8381486,38.3536761
7.16666667,27.1955409,31.2582376,34.8682334,38.7243147
7.20833333,28.6874528,31.7422043,35.3583879,39.1233708
7.25,28.8953267,31.908568,35.2599045,39.3661275
7.29166667,28.8557135,31.720607,35.5757729,40.6765608
7.33333333,28.4914325,32.4751564,35.7986066,40.694985
7.375,29.2889307,32.4878725,36.3181799,41.1466691
7.41666667,29.0915679,32.1162479,36.5020538,41.4262215
7.45833333,29.0932338,32.6018961,36.7152185,41.6459015
7.5,29.0010226,32.5085847,36.6030606,42.3871919
7.54166667,28.9154962,32.352669,36.7351527,42.542346
7.58333333,28.574962,31.8780166,36.7937461,42.617452
7.625,28.1179997,31.8016788,36.4264346,42.803863
7.66666667,27.8270559,31.3689608,36.451346,42.8096656
7.70833333,27.251087,31.5893466,36.5938407,42.6863611
7.75,27.152307,30.8042536,36.2167403,42.1937244
7.79166667,26.3201556,30.6597384,35.8488022,42.0795527
7.83333333,25.4052785,29.9642316,35.52327,41.365498
7.875,25.0703268,29.6976664,34.8666901,41.3153298
7.91666667,24.2112739,29.2687427,34.875871,40.8888999
7.95833333,24.0175365,28.5324249,34.5090104,40.7074397
8,23.2601725,27.9286141,33.4140641,40.3996801
8.04166667,23.3108673,27.6860214,33.710116,39.7284398
8.08333333,22.8975303,27.724565,33.5441572,38.8260342
8.125,22.6042373,27.6908076,32.9851097,38.3688498
8.16666667,22.2755492,27.1150993,33.0550471,38.2975297
8.20833333,22.4550472,27.0049552,33.1127562,37.809134
8.25,22.1766896,26.9250225,32.9916814,37.5219955
8.29166667,22.315688,27.4890028,32.7058377,37.3423551
8.33333333,22.296068,27.2682723,32.5260736,37.1418947
8.375,21.66853,27.8348211,32.6888315,36.8788593
8.41666667,22.0992036,27.0187346,32.7533946,37.2874442
8.45833333,22.5796778,27.9550253,33.3535918,36.8599687
8.5,22.8667085,27.7099795,32.9747643,36.9610215
8.54166667,22.5973375,28.0863752,32.8080579,36.0387646
8.58333333,22.4032559,28.0607681,32.8143941,35.9778268
8.625,22.3559245,27.6532529,32.9537525,36.4282622
8.66666667,22.3976129,28.3156526,33.1402061,35.6778093
8.70833333,22.7357649,27.702029,32.6362736,35.4858199
8.75,22.8090815,28.0681183,32.3196661,34.9540664
8.79166667,22.8002504,27.7878429,32.0476243,34.2383167
8.83333333,22.9597511,28.2973989,31.9219741,34.1941617
8.875,22.323329,27.5323377,31.3510954,33.7242925
8.91666667,22.5802324,27.6963167,31.2955434,33.6035497
8.95833333,22.4868709,27.6669784,31.2340017,33.4795805
9,22.7771957,27.8250858,30.86171,33.1952465
9.04166667,22.702808,27.7700692,30.6428039,33.1006567
9.08333333,23.0833186,27.8160137,30.5701407,32.5173155
9.125,23.059651,27.0195702,30.3197294,32.1431242
9.16666667,24.0044311,27.1318251,29.8651166,31.9981971
9.20833333,23.2690149,27.24341,29.7155136,32.0012629
9.25,23.3437903,27.1184,29.4101329,32.0204333
9.29166667,23.6128108,27.3277816,29.2291254,31.2609578
9.33333333,23.2725136,27.4238036,29.3604911,31.1500416
9.375,23.718427,27.472271,29.0962713,31.3509854
9.41666667,24.1007718,27.3168227,29.0961905,31.1087458
9.45833333,23.9010536,26.8422038,29.2317337,31.0286367
9.5,23.7139147,26.074339,28.700642,31.0063501
9.54166667,23.6515163,26.8557671,28.3885347,30.5625485
9.58333333,23.8554708,26.3511619,28.2875839,31.1063582
9.625,23.6240443,26.2302997,28.1594925,30.9213698
9.66666667,23.2506061,25.5959131,28.1962317,30.7793481
9.70833333,23.4582558,26.3358798,28.1198663,30.8393719
9.75,23.8723956,26.1487848,27.735858,30.3270375
9.79166667,23.4641229,25.8312834,27.3628623,30.8990115
9.83333333,23.2875581,25.2438371,27.5540389,30.4142859
9.875,23.0989426,25.0831376,27.4091595,30.5984207
9.91666667,22.8315792,25.2281916,27.8625246,31.0667033
9.95833333,23.2845619,25.2418324,27.6462907,31.0753755
10,23.2686754,25.1003656,27.5982736,31.2071878
""",
"""Time,S01,S02,S03,S04
0,22.4773154,32.8796428,39.6597274,45.8484644
0.0416666667,23.5933084,32.5548982,40.2472797,45.9541954
0.0833333333,23.6007862,34.1237419,39.9317197,45.8512259
0.125,25.0002861,34.0724725,40.412497,45.750812
0.166666667,24.6867124,33.8555091,40.1903109,45.4937509
0.208333333,25.5137442,32.7058832,40.6520663,45.8992743
0.25,25.7127333,33.9062505,40.8330537,45.9441024
0.291666667,26.2723854,34.4282762,40.7592779,46.0795924
0.333333333,25.9797187,34.3500123,39.9216811,45.639416
0.375,26.8907419,34.9430806,39.8388297,44.682769
0.416666667,26.5147582,33.8142844,40.7293538,45.4318058
0.458333333,26.9217831,35.1361192,39.7208724,45.9133124
0.5,27.0440152,33.9322642,39.2732297,44.9899652
0.541666667,27.5229079,33.5916498,39.2907368,44.767416
0.583333333,27.9926309,34.104022,38.9420514,44.3911911
0.625,26.8335309,33.9398063,39.1398789,43.9623522
0.666666667,26.1136745,33.008192,37.5440681,44.0682365
0.708333333,26.3643123,33.1588098,38.5422442,43.4761426
0.75,25.9481332,32.4457124,37.2972256,43.1928627
0.791666667,26.0872664,31.4002795,36.5682736,42.5281605
0.833333333,24.9795833,31.0924724,35.7605757,42.0400255
0.875,25.3603746,30.550974,35.9929182,41.9152841
0.916666667,24.0231248,30.0749281,34.5207467,41.0514963
0.958333333,24.4097461,29.3902335,34.9321081,41.433276
1,23.6586597,28.3962118,33.8502813,40.5894176
1.04166667,22.4999025,27.582026,33.780091,39.4530364
1.08333333,21.8888307,28.1640542,32.9765606,39.3145512
1.125,21.3888906,27.0564014,33.3541079,39.6024567
1.16666667,20.4123476,25.8135673,32.2089622,39.1458474
1.20833333,21.142888,25.7155066,31.8033587,37.7781284
1.25,19.9506102,25.8585123,32.0351227,38.3124988
1.29166667,19.9837293,24.6036701,30.4174588,37.126782
1.33333333,19.0202869,24.5439671,31.7368832,37.1881148
1.375,18.9839785,24.8196457,31.0276076,36.3105456
1.41666667,19.8370222,24.358242,30.9456525,36.4068938
1.45833333,19.1269576,24.1183616,31.0752344,36.3231257
1.5,19.3623201,23.7197723,30.8048871,35.5741285
1.54166667,18.4116823,25.0728922,30.872021,35.9140235
1.58333333,19.9033652,24.0727081,30.4264622,35.9424887
1.625,19.4724367,25.5009485,31.438112,35.9589679
1.66666667,19.4033178,25.2197091,30.9841715,35.7440817
1.70833333,20.3406889,26.069825,30.9045913,36.8633676
1.75,21.2048464,26.2161559,31.8149,35.6643749
1.79166667,21.2106393,26.839099,32.0456513,37.291498
1.83333333,21.5250915,27.081062,33.1167725,38.1294676
1.875,23.135009,28.4388013,33.3529533,38.0058829
1.91666667,23.9452524,28.7414494,33.1587978,38.5730872
1.95833333,24.9215268,29.6048397,35.3418075,38.619267
2,24.8725128,31.0145833,36.1463673,39.1856906
2.04166667,25.7446981,32.2992376,36.5554825,41.0221566
2.08333333,27.4767276,32.8919334,38.1759019,41.4385067
2.125,28.8874452,33.9548259,38.7294867,43.3070573
2.16666667,29.6805096,35.2007272,38.3907864,44.2765791
2.20833333,31.2338133,37.3241845,40.8366182,44.3869509
2.25,32.5625966,37.8068393,42.0762665,46.7174153
2.29166667,33.8112607,38.4220354,43.8268393,47.4993402
2.33333333,36.5132114,39.738528,45.3896177,49.141711
2.375,36.8333203,42.1313135,45.8260858,50.7332964
2.41666667,37.8897354,43.0236508,46.2539369,52.5724069
2.45833333,40.544623,44.5760061,49.4806495,53.77313
2.5,42.4242951,46.2866997,51.1648721,56.1783103
2.54166667,42.9786826,47.7519037,52.2895224,56.6390508
2.58333333,46.6081341,49.321323,53.5643288,58.4297678
2.625,46.7206333,51.1263413,55.1883077,61.3187413
2.66666667,49.2809355,53.2092259,57.4503783,63.2336654
2.70833333,50.7314922,54.2221469,58.2805526,64.9317665
2.75,50.9579989,55.6939316,60.5310818,66.4147778
2.79166667,53.0367813,57.9559256,62.2317449,67.8887628
2.83333333,54.4335332,58.24128,63.4875221,70.278418
2.875,54.8944746,60.1044099,65.3595976,72.737148
2.91666667,55.998354,60.9520572,66.3822129,74.2500585
2.95833333,57.2040282,62.2408216,68.1196376,76.2729065
3,57.7819703,63.4154425,69.7723177,77.8434093
3.04166667,58.1865054,64.4774903,70.3248729,79.1399157
3.08333333,58.8927867,63.937125,71.0323837,79.5665092
3.125,58.4193832,64.4032217,71.9788969,81.7275186
3.16666667,58.7632657,64.7393783,71.9117175,82.3986527
3.20833333,58.6128177,64.5948515,71.9381596,83.3858955
3.25,57.7524496,63.6459451,73.0025544,83.6264631
3.29166667,56.3131319,63.5309815,72.7556518,83.3724233
3.33333333,55.6354207,63.8130131,73.1632194,84.250776
3.375,54.5278296,62.7038173,73.1359598,83.3607742
3.41666667,53.9702161,61.0180449,73.3491053,84.687529
3.45833333,52.6955425,60.9201718,71.5608411,82.7920254
3.5,50.9643635,59.8849376,70.3253657,83.2763718
3.54166667,49.8082056,58.9201055,70.181162,82.0535611
3.58333333,47.8249156,57.0173146,68.8809508,80.8125896
3.625,46.4916497,55.7996935,67.1345532,79.3509276
3.66666667,44.6622586,54.4430566,66.9425571,77.5232689
3.70833333,43.5106814,53.1656243,65.835975,75.6720762
3.75,41.4588692,51.7304139,64.3827063,75.4135097
3.79166667,40.0255203,51.234655,62.8742892,73.1551083
3.83333333,38.3869853,49.0408728,61.5180679,71.181292
3.875,37.7572925,47.9537593,59.5922704,71.0237437
3.91666667,36.4986924,47.0887519,59.3761407,69.2173898
3.95833333,35.0891255,46.4743808,57.6323597,67.0227258
4,34.9511661,44.0306605,56.427936,65.9288575
4.04166667,33.4372858,43.7002371,55.5895859,64.2503421
4.08333333,32.7991989,43.4208632,54.0649756,62.8170066
4.125,32.1917307,42.9166762,52.5448991,61.7056607
4.16666667,30.6436446,42.4624728,51.400186,59.3367104
4.20833333,29.9295436,41.4662294,49.9265856,57.8873171
4.25,29.8848243,41.0830744,50.2879556,58.0569827
4.29166667,29.3986242,40.7246709,49.0746601,55.4187479
4.33333333,28.4469398,39.5508255,48.3329949,54.6811632
4.375,28.3277972,39.3680919,47.4513275,53.2004437
4.41666667,27.9746832,38.3918292,46.7529315,52.4918472
4.45833333,26.8259046,37.4815774,45.3829515,51.3712811
4.5,28.1564665,37.6508325,44.9684395,51.0111176
4.54166667,27.3622612,37.253344,44.2466963,49.4954849
4.58333333,26.0488163,36.7707287,43.4302458,48.1710733
4.625,26.5441501,36.0905188,42.5851968,47.6938218
4.66666667,26.8813794,35.5156422,42.4904086,46.3922107
4.70833333,26.4304766,35.0433698,41.3898627,44.5846803
4.75,25.3739391,34.6295177,39.8225376,44.7920607
4.79166667,25.3272292,33.4813661,39.012104,43.2142556
4.83333333,24.7757983,32.4899305,37.8119389,43.1853935
4.875,25.1090336,32.6624495,36.8854763,42.5350625
4.91666667,24.1582013,31.9201738,36.7511534,40.81778
4.95833333,23.1781065,30.9833266,35.927468,41.0321492
5,24.3074017,30.6226192,35.1559652,40.6221979
5.04166667,23.2803586,29.7675624,34.3146512,39.3845677
5.08333333,22.6815115,28.1516125,33.7120431,38.477948
5.125,21.3925657,27.9567357,32.8290165,38.3448902
5.16666667,22.0430123,28.102933,31.4563297,36.9765876
5.20833333,22.003961,26.8465974,32.113302,36.1366038
5.25,21.5729928,27.0173298,31.3874816,37.1355286
5.29166667,21.982025,25.262343,30.8028519,35.768046
5.33333333,21.786821,25.0858924,30.6121175,35.6406071
5.375,21.278379,25.6489063,29.9218099,35.7202343
5.41666667,21.0464375,24.8477748,29.7380974,34.9742955
5.45833333,21.4290014,25.1132632,29.663922,34.8951711
5.5,20.6374283,24.4631933,28.3460458,35.5107945
5.54166667,20.4380594,24.4042356,29.9787983,34.0567281
5.58333333,20.8743893,24.8694261,29.8213514,34.4361656
5.625,20.183932,24.4720609,29.6948153,35.2714056
5.66666667,20.3761115,25.1666526,29.6168597,35.6239581
5.70833333,21.090087,25.2870471,29.6315713,36.678268
5.75,21.1215995,24.7564925,30.7094842,36.6514505
5.79166667,21.089183,24.9611058,30.4041001,36.3953582
5.83333333,21.5721776,26.1357471,31.1951431,37.9415633
5.875,21.9705411,25.91963,31.6774959,37.4550378
5.91666667,22.5538667,27.2129339,31.696957,37.8883584
5.95833333,22.6129493,26.5639851,33.2420417,38.1970996
6,22.788448,27.8143797,33.4471921,39.5115719
6.04166667,23.7419362,27.5477204,33.7430058,39.7868794
6.08333333,23.2341257,28.2884737,33.8099081,40.7340554
6.125,24.3853333,29.032103,35.4053192,40.6585539
6.16666667,23.1275889,29.6938212,34.8722301,42.1782195
6.20833333,24.4601112,30.6388551,36.4016999,41.2663762
6.25,25.1805661,30.0129583,37.1255679,42.3589433
6.29166667,25.5400338,30.9612116,36.9924196,42.8621509
6.33333333,25.8611439,32.0215133,38.1958071,43.6494252
6.375,26.3180109,33.2513941,38.353595,44.1054533
6.41666667,26.8634104,33.278703,39.6519615,45.2149001
6.45833333,27.4222297,34.8534464,40.3613447,45.0407493
6.5,29.1888873,34.925394,40.9583565,44.3330756
6.54166667,29.679097,35.0292553,41.0735891,46.9629457
6.58333333,30.4855022,36.4315358,42.6757949,47.4805885
6.625,31.5555275,37.4550961,42.0567775,48.7820006
6.66666667,33.3262854,38.6396742,43.5507674,49.148924
6.70833333,34.3306243,39.6531154,44.9045632,50.2839119
6.75,35.3964712,41.1069985,46.1494285,51.4803268
6.79166667,36.1001259,43.0466425,47.7060223,52.4052005
6.83333333,39.0766112,43.6410987,48.6968299,53.4700104
6.875,39.8555404,45.2429163,50.7338214,56.0691953
6.91666667,41.4272178,47.1721583,52.4224947,57.2440415
6.95833333,43.103768,48.3840278,52.2492491,59.2161036
7,43.8841236,49.3189521,54.8738809,60.611097
7.04166667,44.8225535,50.825528,55.6216722,61.5122004
7.08333333,46.5333784,51.4559102,57.5627044,63.2137998
7.125,46.3591978,52.8319392,58.4744864,65.0677085
7.16666667,46.1005793,53.1486077,58.4991792,66.5781979
7.20833333,46.7001299,53.3990773,59.3649506,67.4505967
7.25,45.3701087,53.1135128,59.8140877,66.9203729
7.29166667,45.4609916,52.3714874,59.5997299,68.7410262
7.33333333,44.8445134,51.6363814,60.060709,68.8145878
7.375,43.3001382,51.1441516,59.3080187,69.1673523
7.41666667,42.7269347,49.630333,57.5226378,68.4970735
7.45833333,40.4126825,48.3803425,57.1348786,67.4527625
7.5,39.1441191,46.4657129,55.2706194,66.7587996
7.54166667,37.3176239,44.7796185,54.7744994,65.5705746
7.58333333,35.8601011,44.1555219,52.8415732,64.6317366
7.625,33.0848874,42.3118264,51.6378352,63.964591
7.66666667,33.4636643,40.087741,50.3118068,62.913732
7.70833333,31.6752614,39.4561953,49.5386629,61.8942559
7.75,30.2608065,37.6428503,48.2251624,60.5797697
7.79166667,29.5072434,36.6355938,47.2749523,58.7544481
7.83333333,28.6865218,36.2386723,46.4009093,57.7932587
7.875,27.4362518,36.2385423,44.6915248,57.7340501
7.91666667,26.5146914,34.2691251,44.8592964,56.3366681
7.95833333,26.7434511,33.9233049,45.75221,55.8595546
8,25.8590655,33.8364204,43.7151243,54.7966307
8.04166667,26.0862847,33.3882724,44.1948189,54.5954498
8.08333333,25.6468709,33.8333729,44.419631,53.8601695
8.125,24.3491252,34.0396537,43.4301724,53.7236479
8.16666667,25.383879,33.8518545,43.7064021,52.8914272
8.20833333,25.4676613,34.2076525,44.0074269,53.3571722
8.25,24.3464032,34.0734803,44.1262911,52.2318304
8.29166667,24.6640057,34.4590061,44.0020897,51.9297929
8.33333333,24.5734081,34.2033154,43.8907763,52.8007925
8.375,24.5506735,34.7307326,44.685203,52.4302688
8.41666667,25.0771338,34.2396466,42.9697297,52.1473622
8.45833333,25.2153447,33.5436689,44.5905868,51.528864
8.5,23.8820928,34.6045773,43.4086429,50.9320439
8.54166667,24.1520057,33.8867468,43.377897,49.5716088
8.58333333,24.3143011,33.8646199,42.929533,49.8234439
8.625,23.3134333,33.5643595,42.5963162,48.1281691
8.66666667,23.2127713,33.1629821,42.4600563,48.5199693
8.70833333,23.0681834,32.7850995,41.7666943,47.0417863
8.75,23.4762789,32.7171196,40.7808799,46.301755
8.79166667,23.1794203,32.6615122,40.2208516,46.0081355
8.83333333,22.2543351,31.658415,40.3676623,44.5403581
8.875,22.394822,32.1528834,38.5326629,43.5919267
8.91666667,21.7594949,31.0532489,38.8045911,42.3287579
8.95833333,22.6877436,31.0720781,37.6387402,41.9455026
9,20.8836678,30.357476,36.6431526,41.0868005
9.04166667,22.2296025,29.677447,35.4957309,41.2321285
9.08333333,21.8171189,29.428436,34.5594232,38.8384699
9.125,21.6132347,29.810104,34.5017089,38.5953898
9.16666667,21.3025775,29.5242907,33.6635416,37.8499028
9.20833333,21.9804949,28.6069383,33.6698866,37.0851676
9.25,21.6852182,28.2613825,32.7934523,36.6921614
9.29166667,20.856578,28.413204,32.6408524,35.6384117
9.33333333,21.5780043,27.5412013,31.0847105,36.420838
9.375,21.3203764,28.0100043,30.9157954,35.6500747
9.41666667,21.4780482,27.3493308,30.9534247,35.1204429
9.45833333,21.777258,27.4063191,31.1029753,34.7471175
9.5,21.4485923,27.1159289,30.5855609,34.9452489
9.54166667,21.8310717,26.9485497,30.2387531,34.4637774
9.58333333,21.311199,26.0502774,30.3861274,34.3890447
9.625,22.3002398,26.8397219,29.712296,34.0597901
9.66666667,22.9757911,26.5905792,30.2067797,34.1747155
9.70833333,23.0076466,27.5044684,31.0250909,34.9960906
9.75,23.4185149,26.4234226,29.7377272,35.4739299
9.79166667,23.484698,27.6589167,30.9371535,35.4415473
9.83333333,24.4147784,28.1615076,30.5849787,35.5762941
9.875,24.9934048,28.0472995,31.3231443,37.0696417
9.91666667,24.6977855,27.5830794,31.1236476,36.6971245
9.95833333,24.8090658,27.6308945,32.3831086,37.4994888
10,25.2782274,27.7742956,32.1252857,38.4935691
""",
"""Time,S01,S02,S03,S04
0,21.0748307,24.2434185,26.5626339,28.2142575
0.0416666667,21.4861465,24.4006245,26.3868771,28.4138372
0.0833333333,21.6399363,24.6165504,26.9595683,28.510795
0.125,21.9229691,24.6107956,26.9385525,28.3066704
0.166666667,21.9979221,24.9456629,26.9205,28.7734366
0.208333333,22.1991904,25.4093561,27.3161856,28.9733682
0.25,22.6567996,25.406208,27.4451404,29.0446315
0.291666667,22.9232035,25.1003094,27.3680674,28.9394232
0.333333333,22.8775288,25.6333369,27.5290106,28.6976565
0.375,23.2798136,25.9985054,27.4351976,28.9833579
0.416666667,23.6613878,25.9779429,27.5302517,29.062091
0.458333333,24.0848524,26.1301363,27.5710856,29.4065091
0.5,24.0546501,26.0144087,27.5737563,29.3742053
0.541666667,24.4829697,26.1813504,27.9169326,29.3430718
0.583333333,24.4216932,26.5636959,27.6958292,29.5861605
0.625,24.2873727,26.9195371,28.0714911,29.7368111
0.666666667,24.7333506,26.5439678,28.1503577,29.8338877
0.708333333,24.8264955,26.6751763,28.1713962,29.6731823
0.75,24.7618778,26.7196783,28.5742932,29.839483
0.791666667,25.2214885,26.7725773,28.4692271,30.1999917
0.833333333,25.4124636,26.8663091,28.4245324,30.4769269
0.875,25.6802943,27.1685522,28.9092146,30.3397842
0.916666667,25.6907237,27.2040066,28.8942607,30.6189865
0.958333333,25.8983916,27.3857684,28.9996292,30.440222
1,25.8257182,27.2446254,28.9330884,30.9287966
1.04166667,26.0331253,27.5087157,28.9766529,30.9015502
1.08333333,26.6246374,27.5428683,29.1607217,31.2276207
1.125,26.3120644,27.7062566,29.2995918,31.1324005
1.16666667,26.6647319,27.710831,29.6567487,31.27818
1.20833333,26.2490533,28.0501352,29.6100683,31.6621603
1.25,26.48889,28.0541817,29.844036,31.6844143
1.29166667,26.88557,28.397087,29.9771001,31.8289542
1.33333333,26.9651265,28.3872501,30.1999246,31.7769159
1.375,27.0765445,28.6549156,30.0189412,32.0031581
1.41666667,27.0791872,28.9616397,30.5643216,32.2436615
1.45833333,27.3850507,28.6860554,30.8369863,32.2650608
1.5,27.1723885,28.9463227,30.8842013,32.4865833
1.54166667,27.4563849,29.2297936,30.9638783,32.6524367
1.58333333,27.482195,28.9436413,31.390778,32.9220794
1.625,27.847344,29.3738551,31.4632166,32.9073905
1.66666667,27.8743844,29.5714011,31.3245799,33.1666139
1.70833333,27.9109906,29.7282355,31.7615661,33.1903401
1.75,28.1742451,29.8328436,31.8159168,33.3799001
1.79166667,28.3391373,30.0898539,32.0565569,33.4222042
1.83333333,28.4253553,30.4130238,32.1341738,33.7797083
1.875,28.6341254,30.3976499,32.1775577,33.8013134
1.91666667,28.8267096,30.8777379,32.3928004,33.9560499
1.95833333,28.5854242,30.8512696,32.8178269,34.4040306
2,29.0530391,31.1867479,32.8480084,34.4618555
2.04166667,29.4369331,31.4905306,32.9713341,34.5250136
2.08333333,29.6020443,31.3133585,33.0208922,34.6552061
2.125,29.5306354,31.4994386,33.0171349,34.7887959
2.16666667,29.8680388,31.7959365,33.7027278,35.0867703
2.20833333,30.0492277,31.7159733,33.43764,35.1899876
2.25,30.2679102,32.0856777,33.6610637,35.4628046
2.29166667,30.1700431,32.3038152,33.7440731,35.5836219
2.33333333,30.5406449,32.6459701,33.6840167,35.6843573
2.375,30.9825459,32.4517399,34.1266638,36.0412113
2.41666667,30.961028,32.9557403,34.6127691,36.2461503
2.45833333,30.9227644,32.9610219,34.5486142,36.4642471
2.5,31.283108,33.4587386,34.5794949,36.3758248
2.54166667,31.507201,33.2185813,34.8480844,37.1529666
2.58333333,31.7180528,33.5525569,35.0573323,37.2044541
2.625,31.7404233,33.6756711,35.2513495,37.2279994
2.66666667,32.3112657,33.7582085,35.4737561,37.6558746
2.70833333,32.1516077,33.9136574,35.4446773,37.9595661
2.75,32.3240954,33.9199596,35.6696866,38.179498
2.79166667,32.8364018,34.2971186,36.031918,38.4241264
2.83333333,32.9770517,34.6570846,36.2703997,39.0457013
2.875,32.8329904,34.6750425,36.8756833,39.2731662
2.91666667,33.2070394,34.764798,36.9172436,39.7066938
2.95833333,33.356774,35.0107076,37.1477701,39.995029
3,33.7108855,35.2916036,37.3500561,40.4562881
3.04166667,33.7504744,35.4410295,37.6407428,40.5625864
3.08333333,34.1891971,35.4559482,37.8395853,41.1548455
3.125,33.999368,35.5667581,38.199586,41.6135169
3.16666667,34.2202098,35.5112417,38.461979,41.8439242
3.20833333,34.3487651,35.9862909,38.7075856,41.9963475
3.25,34.2461398,36.1249725,38.8392518,42.0777085
3.29166667,33.7763333,35.8596709,38.8199104,42.2957639
3.33333333,34.1918525,36.2408491,39.5227763,42.7353291
3.375,34.2274625,36.2720573,39.0070686,42.9436987
3.41666667,33.9658421,36.1220073,39.5869125,42.970029
3.45833333,34.1095327,36.6926542,39.348017,42.8842781
3.5,33.9827159,36.30625,39.5807459,43.2282855
3.54166667,33.8554107,36.53908,39.6079936,43.1246938
3.58333333,33.7734344,36.3539732,40.037262,43.2283607
3.625,34.1240924,36.6208463,39.8072624,43.3311787
3.66666667,33.7965497,36.4423039,40.1803614,43.4697758
3.70833333,33.7805562,36.40413,39.5665041,43.3249425
3.75,33.6155534,36.8053811,40.1063826,43.3454755
3.79166667,33.5428677,36.56754,40.1045008,43.2616779
3.83333333,33.6271104,36.7711006,39.9303637,43.0803473
3.875,33.645172,36.9565496,39.9575504,43.1005619
3.91666667,33.6866654,36.6008883,40.1536261,43.1153067
3.95833333,33.7282558,37.0183054,39.9997379,42.822374
4,33.941437,37.1601626,40.2512462,42.9239519
4.04166667,34.0668256,36.9032466,40.3169095,42.663455
4.08333333,33.7706425,37.2224127,40.3519242,42.3591923
4.125,34.1253117,37.4897492,40.5862979,42.6765656
4.16666667,33.9899335,37.46964,40.5695362,42.4434888
4.20833333,34.2656158,37.5225312,40.5312955,42.6286799
4.25,34.3206995,37.8071033,40.6287606,42.2430208
4.29166667,34.5188751,37.6673195,40.486245,42.4456321
4.33333333,34.6212305,37.9674179,40.7253034,42.4491724
4.375,34.5775721,37.713869,40.512994,41.9837402
4.41666667,34.5600881,38.0596479,40.22535,42.1633404
4.45833333,34.7261028,37.9041821,40.3066428,41.7104637
4.5,34.9347332,38.1120029,40.3201194,41.9954154
4.54166667,35.1212502,38.0014766,40.338841,41.799799
4.58333333,35.3923922,38.3884497,40.4362381,41.6335443
4.625,35.5725689,38.6273312,40.5751777,41.3886161
4.66666667,35.2750418,38.1458249,40.416725,41.5038072
4.70833333,35.563438,38.3348791,40.3039161,41.3809816
4.75,35.5739259,38.2280245,40.2886914,41.4858396
4.79166667,35.6393479,38.2945566,40.0325151,41.2026321
4.83333333,35.981701,38.6616246,39.818496,41.1843517
4.875,35.7053566,38.2282425,39.6349881,41.085607
4.91666667,35.9725145,38.2125217,39.7046867,41.1750861
4.95833333,35.9264813,38.0353624,39.746464,40.9655474
5,36.1134156,38.0345216,39.5869156,40.888899
5.04166667,36.2085959,38.2439164,39.4604529,41.0955026
5.08333333,36.3812089,38.2258088,39.2996876,41.1310487
5.125,36.2215627,37.8330196,39.7785817,40.9821967
5.16666667,36.3576244,38.0411191,39.4322542,40.9039606
5.20833333,36.0747109,37.926186,39.3196247,40.6904771
5.25,36.2198426,37.9616623,39.1806347,40.7668479
5.29166667,36.4654282,38.2234805,39.3999696,40.9618518
5.33333333,36.4098239,37.8043394,39.2332461,41.0924042
5.375,36.535098,37.7164826,39.113148,41.1161169
5.41666667,36.5854925,37.6170323,39.3035282,41.0531822
5.45833333,36.3096381,37.6271016,39.3606964,41.1786852
5.5,36.1278618,37.6057702,39.4948794,41.2183952
5.54166667,36.5767327,37.9197182,39.1660024,41.3677542
5.58333333,36.161562,37.6808521,39.63706,41.1369502
5.625,36.4571449,37.8878809,39.4789901,41.325601
5.66666667,36.1852868,37.7501243,39.6186008,41.3988492
5.70833333,36.5141048,37.7674608,39.5292524,41.5955806
5.75,36.2891741,37.8841804,39.6508442,41.4199156
5.79166667,36.4469824,37.8638095,39.554129,41.7180089
5.83333333,36.6679272,37.773275,39.6289837,42.0796406
5.875,36.4769377,38.0482958,39.9414231,41.8456312
5.91666667,36.4783308,37.9055725,40.0068056,41.8692022
5.95833333,36.5657782,38.0112979,40.0547476,42.2139138
6,36.591367,38.0721382,40.0949225,42.0703549
6.04166667,36.6076162,37.9558864,40.2765004,42.1038294
6.08333333,36.4792249,38.3037819,40.4560254,41.9718367
6.125,36.574129,38.5516545,40.6887719,42.4080466
6.16666667,36.4855634,38.2777794,40.6177455,42.4393591
6.20833333,36.4258988,38.594762,40.7318691,42.3760721
6.25,36.9262741,38.5095793,40.8243348,42.660028
6.29166667,36.5210553,38.565146,40.74215,42.7394503
6.33333333,36.6869888,38.8324751,40.766141,42.3996158
6.375,36.6181093,38.5265933,40.9746494,42.838905
6.41666667,36.6488066,38.9705086,40.9072567,43.1812006
6.45833333,36.5372884,39.0240012,41.0310028,42.9452923
6.5,36.7386421,39.0776471,41.0647049,43.2278166
6.54166667,36.6850283,38.7747669,40.9603682,42.9575366
6.58333333,36.5761846,38.8940193,41.0189905,43.0200663
6.625,36.5166792,38.9122318,41.0479436,43.1792028
6.66666667,36.1945071,38.9263526,40.8724564,43.1691136
6.70833333,36.4409169,38.752378,40.606015,43.035307
6.75,36.2656825,38.7178406,40.8143414,42.9409997
6.79166667,35.9303916,38.2247125,40.7056138,42.9356871
6.83333333,35.8407405,38.3212445,40.5378656,42.9215092
6.875,35.8868712,38.1328754,40.4412117,42.8433557
6.91666667,35.6030523,37.8353636,40.2908646,42.549126
6.95833333,35.4562382,37.7635808,40.2614019,42.6828304
7,35.6892035,37.5296981,39.3004718,42.2828462
7.04166667,34.9901543,37.4650704,39.6790931,42.4477553
7.08333333,34.4826991,37.3033604,39.547033,42.1793299
7.125,34.4900094,36.9642145,39.1383784,41.9902008
7.16666667,34.5115502,36.5837102,39.0928325,41.6837814
7.20833333,34.6239088,36.7689921,38.8133558,41.8014701
7.25,34.3513913,36.6303663,38.6498321,41.7523826
7.29166667,34.2028619,36.4594727,38.5807587,41.7520999
7.33333333,34.4957868,36.7018242,38.9624797,41.9674307
7.375,34.6527588,36.3518737,38.7620824,42.0088495
7.41666667,34.4747458,36.4671138,38.8352822,42.2180282
7.45833333,34.7881096,36.5477611,39.064101,42.2681227
7.5,35.1450495,36.9530134,39.3117184,42.290941
7.54166667,35.0575159,37.3069814,39.556623,42.6194933
7.58333333,35.4439779,37.5974807,39.9202199,43.1410501
7.625,35.7096564,37.6556253,40.1074267,43.187042
7.66666667,36.02563,37.9247057,40.6208934,43.5846052
7.70833333,36.5268795,38.2636326,40.5686047,43.8457458
7.75,36.3305868,38.3294595,40.7902951,44.63892
7.79166667,36.6881585,38.6383704,41.7905029,44.7218335
7.83333333,36.9009115,38.9658386,41.6129495,44.7693582
7.875,37.1046733,39.3073363,42.2007339,45.3753823
7.91666667,37.1151763,39.5240976,42.2028277,45.6113464
7.95833333,37.3931944,39.8318428,42.9851682,45.5837443
8,37.5293594,39.9473933,43.2134505,46.0557598
8.04166667,37.8245263,40.0521396,43.3325504,46.5052421
8.08333333,37.5767899,40.6356073,43.5342137,46.7541708
8.125,38.0244677,40.4229462,43.7144342,46.6909325
8.16666667,38.0003564,40.7258566,43.783008,46.8149914
8.20833333,37.91232,40.945912,44.3576504,46.758352
8.25,38.0568838,40.8198298,44.2232272,46.9375523
8.29166667,38.0781859,40.9912115,44.1765133,46.7895928
8.33333333,37.9424153,41.2250194,44.3817334,46.9023182
8.375,38.0743292,41.1321516,44.3690792,46.8674178
8.41666667,38.0522799,41.413329,44.3863454,46.8764123
8.45833333,37.9773233,41.2033593,44.4572807,46.6855536
8.5,38.4486572,41.435906,44.4766209,46.7281013
8.54166667,38.3949039,41.2091641,44.4538562,46.3558051
8.58333333,38.4011768,41.6120723,44.6620002,46.5128091
8.625,38.4277438,41.5970714,44.2543202,46.3382691
8.66666667,38.3365341,41.6815314,44.6192255,46.3347375
8.70833333,38.5872851,41.7451377,44.2701969,46.1628477
8.75,38.4180418,41.8002072,44.1474429,45.7690982
8.79166667,38.6830484,41.8725272,44.3891135,45.8461609
8.83333333,38.957314,42.0190539,43.8911025,45.6084307
8.875,38.6934743,41.9255555,44.1863714,45.569818
8.91666667,38.7903673,42.0093392,43.9855874,45.2556392
8.95833333,38.6096032,41.7396745,43.7832127,45.0872968
9,38.7433298,41.7894459,43.7935005,45.1827225
9.04166667,39.0909275,42.1520541,43.5065599,44.8585782
9.08333333,38.9514685,41.8090972,43.1988221,44.6943482
9.125,38.9881278,41.7212505,43.3104207,44.6182599
9.16666667,39.207573,41.8436693,43.161913,44.7043768
9.20833333,39.3193936,41.7397169,42.9843619,44.3053211
9.25,39.295037,41.8064452,43.1982736,44.3494545
9.29166667,39.2634285,41.4705623,42.8925482,44.1216264
9.33333333,39.4377055,41.6223172,42.7129358,44.1658977
9.375,39.6223429,41.3587893,42.7213396,44.0185105
9.41666667,39.4651832,41.5192886,42.6429024,43.9606293
9.45833333,39.6417595,41.2632552,42.577905,43.7173347
9.5,39.6141755,41.4569135,42.2694738,43.5152847
9.54166667,39.5763438,41.1546063,42.1947178,43.8091548
9.58333333,39.525863,40.9192744,42.2991434,43.7916803
9.625,39.4745452,40.9710133,42.1882617,43.7131479
9.66666667,39.6330047,41.1878291,41.9999014,43.7019559
9.70833333,39.7415419,40.9882103,42.5388624,43.5557942
9.75,39.6192372,40.9360777,42.3053695,43.6484116
9.79166667,39.3405245,40.7019393,42.0718509,43.8884986
9.83333333,39.2158812,40.7837617,42.0593393,43.7034124
9.875,39.2965018,40.9034383,42.2195594,43.6514633
9.91666667,39.5216975,40.5570904,42.1620823,43.7246047
9.95833333,39.4829961,40.7344346,42.2357766,44.0600019
10,39.3629413,40.364015,42.1885101,43.8265125
""",
"""Time,S01,S02,S03,S04
0,0.533355739,0.9155668,1.25125043,1.52348255
0.0416666667,0.579669592,0.974526548,1.29303643,1.55262356
0.0833333333,0.641560302,1.03704767,1.36683706,1.6228479
0.125,0.673068777,1.08147153,1.38651198,1.61856514
0.166666667,0.689472112,1.12368481,1.40812168,1.64033522
0.208333333,0.731104311,1.11340142,1.41209863,1.64342474
0.25,0.757480842,1.10318196,1.4355686,1.64103375
0.291666667,0.758741771,1.11350873,1.39258868,1.62906625
0.333333333,0.789244103,1.10236919,1.38813582,1.57751501
0.375,0.774615938,1.11080691,1.34719598,1.56067803
0.416666667,0.770710413,1.08408879,1.34159622,1.52948237
0.458333333,0.751662346,1.06349829,1.25128353,1.47265862
0.5,0.74155437,0.988841412,1.2164422,1.40257127
0.541666667,0.719977207,0.995981954,1.16334309,1.30664997
0.583333333,0.700294784,0.937585956,1.09248799,1.24671903
0.625,0.692320099,0.902800591,1.06307528,1.21242742
0.666666667,0.673482498,0.858002429,0.993824705,1.12983605
0.708333333,0.639016979,0.834632815,0.934718174,1.05707165
0.75,0.639075159,0.754615304,0.854299616,0.967868015
0.791666667,0.60133493,0.732396156,0.797313985,0.923446928
0.833333333,0.573199446,0.678881109,0.75726823,0.839265238
0.875,0.556277947,0.640552342,0.71802199,0.751769662
0.916666667,0.542340171,0.590464975,0.670197371,0.701333349
0.958333333,0.509569087,0.573434969,0.623828315,0.632468903
1,0.514371236,0.53954163,0.596405657,0.642927881
1.04166667,0.516465559,0.497209092,0.544782077,0.572184116
1.08333333,0.508857146,0.478152359,0.504469113,0.555567447
1.125,0.461536521,0.472785029,0.486516185,0.49564126
1.16666667,0.440174099,0.427610852,0.464461186,0.494492164
1.20833333,0.419423551,0.448624354,0.439863799,0.462414392
1.25,0.433544949,0.411731598,0.432556284,0.447489157
1.29166667,0.397831744,0.400268144,0.420948952,0.458988846
1.33333333,0.328163605,0.371961551,0.399650647,0.444476868
1.375,0.352381302,0.353515323,0.39331461,0.433385804
1.41666667,0.322536418,0.328893758,0.376078466,0.425219572
1.45833333,0.276309344,0.288274643,0.373797694,0.425890166
1.5,0.238996588,0.292606361,0.372621747,0.422354841
1.54166667,0.187959617,0.239163612,0.349933319,0.459750427
1.58333333,0.150807674,0.244045681,0.352029427,0.446193155
1.625,0.105369206,0.197836773,0.303358069,0.435930916
1.66666667,0.0416240711,0.176450157,0.312244003,0.458764645
1.70833333,-0.00186928662,0.1298563,0.297301954,0.419714756
1.75,-0.0378849361,0.0980867122,0.271832174,0.43090525
1.79166667,-0.107164745,0.047516272,0.257050796,0.450058087
1.83333333,-0.145357574,0.0243127195,0.235278592,0.420268407
1.875,-0.217329973,0.0137218685,0.208496395,0.418028938
1.91666667,-0.249649482,-0.0246583675,0.178742748,0.404559747
1.95833333,-0.283574517,-0.042752189,0.182009861,0.405967938
2,-0.315984691,-0.0728376144,0.160102961,0.419811779
2.04166667,-0.342774925,-0.114286881,0.155465906,0.420016372
2.08333333,-0.37628675,-0.106285048,0.163003212,0.443479687
2.125,-0.377062431,-0.113893673,0.165548004,0.41210687
2.16666667,-0.372676878,-0.0979725637,0.157497119,0.43939781
2.20833333,-0.369547307,-0.107848005,0.184501562,0.454649221
2.25,-0.337146436,-0.0817043575,0.181838689,0.470632018
2.29166667,-0.298796422,-0.0505170005,0.235591714,0.513114044
2.33333333,-0.265124167,0.00480221291,0.25869265,0.582341252
2.375,-0.220103339,0.0493329102,0.327846286,0.613570373
2.41666667,-0.141223262,0.0877138872,0.37094183,0.664925251
2.45833333,-0.0811679195,0.172692607,0.424041555,0.707305327
2.5,0.011972615,0.255424473,0.504351186,0.809240779
2.54166667,0.109704624,0.378124161,0.57486366,0.896396874
2.58333333,0.218985624,0.429969962,0.669921726,0.964096983
2.625,0.348287686,0.562450876,0.779464634,1.02841789
2.66666667,0.453027316,0.64778784,0.879661886,1.1345196
2.70833333,0.581770369,0.764605927,1.01865334,1.24454735
2.75,0.683277813,0.898060083,1.08647492,1.31651808
2.79166667,0.826635744,1.0152155,1.23496928,1.44259464
2.83333333,0.947677902,1.13849866,1.31169976,1.56618032
2.875,1.04842699,1.21415667,1.43144116,1.6560498
2.91666667,1.14990685,1.3105843,1.50978073,1.77550062
2.95833333,1.20822295,1.41426402,1.59887239,1.85111004
3,1.28615705,1.45656764,1.71297767,1.90794039
3.04166667,1.30744157,1.52729967,1.73895774,1.97125592
3.08333333,1.3430185,1.54194066,1.76127903,2.05565331
3.125,1.3367133,1.54676635,1.7993089,2.05560283
3.16666667,1.34435348,1.56555561,1.78973019,2.07707942
3.20833333,1.28929767,1.52975638,1.79105905,2.09277741
3.25,1.27204083,1.50507988,1.7457915,2.0637755
3.29166667,1.23548686,1.41361402,1.70629467,1.98299776
3.33333333,1.15893883,1.38633365,1.62605232,1.91664395
3.375,1.06035362,1.31009852,1.55693259,1.84379739
3.41666667,1.00454832,1.23013481,1.47894674,1.74810424
3.45833333,0.921113205,1.16079725,1.40809425,1.64513539
3.5,0.839191412,1.03985435,1.31156414,1.57981195
3.54166667,0.733403756,0.952837012,1.20879717,1.47002873
3.58333333,0.653034608,0.858871362,1.10389692,1.35960092
3.625,0.567986617,0.772309458,1.00694191,1.2367511
3.66666667,0.456503375,0.647509627,0.909127088,1.14182774
3.70833333,0.369567997,0.585312374,0.776492494,1.02006346
3.75,0.298783328,0.500603472,0.726514975,0.915891691
3.79166667,0.231381032,0.421016833,0.628961502,0.818913103
3.83333333,0.158284347,0.35957659,0.54842284,0.751670764
3.875,0.0604231118,0.268685026,0.43576188,0.652544104
3.91666667,0.0337548339,0.202493263,0.407471515,0.583181865
3.95833333,-0.0420143425,0.150500107,0.34510971,0.49851583
4,-0.0663613492,0.0923909864,0.285963914,0.428863735
4.04166667,-0.116724706,0.0558401039,0.253500392,0.376489825
4.08333333,-0.122663217,0.0517233131,0.213717876,0.351755263
4.125,-0.177737335,0.0180161904,0.180350555,0.328042685
4.16666667,-0.159085576,0.0265832377,0.178955495,0.317954685
4.20833333,-0.176603806,0.00813673702,0.14959428,0.277196184
4.25,-0.176902224,-0.0039818718,0.186802346,0.29907267
4.29166667,-0.175818797,0.0139465769,0.182023678,0.299012618
4.33333333,-0.164635827,0.0334612141,0.198467874,0.301574619
4.375,-0.168196438,0.0203749103,0.206060339,0.359454355
4.41666667,-0.134589802,0.0782897841,0.245909436,0.400701291
4.45833333,-0.0919152791,0.108977846,0.281233913,0.412435101
4.5,-0.0852189331,0.117731046,0.339001207,0.468159983
4.54166667,-0.0606858679,0.171729485,0.333202105,0.532082863
4.58333333,-0.0261204179,0.196244822,0.40727268,0.582292339
4.625,-0.0292583114,0.268268728,0.456262692,0.635218911
4.66666667,-0.0134517945,0.283465204,0.484904532,0.679017371
4.70833333,0.0257869292,0.302314784,0.539804269,0.701164411
4.75,0.0503495091,0.327741987,0.581232578,0.775029572
4.79166667,0.0452584251,0.337237922,0.596966354,0.819841268
4.83333333,0.0924378885,0.400360948,0.611604888,0.862957498
4.875,0.0977321814,0.405778804,0.680668382,0.894754289
4.91666667,0.112620433,0.432932203,0.667845898,0.915637687
4.95833333,0.14029164,0.446205928,0.707294772,0.975318083
5,0.134321987,0.47442141,0.713223878,0.962640217
5.04166667,0.125062351,0.446280538,0.72559209,1.03673884
5.08333333,0.158311937,0.477603917,0.718952515,1.00444772
5.125,0.142957364,0.479868621,0.752090683,1.06848104
5.16666667,0.189041462,0.478503719,0.74879156,1.02326673
5.20833333,0.197428162,0.482625778,0.7439274,1.05891932
5.25,0.19534476,0.490280662,0.77475781,1.03153611
5.29166667,0.223238288,0.494418305,0.753957581,1.02547475
5.33333333,0.245842755,0.528433121,0.770403513,1.05654837
5.375,0.284904085,0.533319145,0.783447066,1.02061069
5.41666667,0.308066757,0.555483456,0.801383114,1.03236969
5.45833333,0.343525012,0.545419219,0.804909406,1.0438152
5.5,0.399719056,0.606438414,0.795425588,1.01294966
5.54166667,0.394640148,0.609740476,0.8198058,1.03815214
5.58333333,0.501236656,0.648333525,0.821254459,1.05202775
5.625,0.51009285,0.701439325,0.850903347,1.04542305
5.66666667,0.572251149,0.731899426,0.875043092,1.04372755
5.70833333,0.625161337,0.759100691,0.905996954,1.0809616
5.75,0.682140802,0.790330376,0.936961848,1.05080455
5.79166667,0.713323287,0.809241053,0.971858001,1.05974888
5.83333333,0.750294689,0.840131617,0.977857223,1.09461677
5.875,0.803919925,0.911390926,0.985227592,1.08448475
5.91666667,0.855191345,0.945495842,1.03342666,1.07702579
5.95833333,0.870941328,0.9393434,1.02688145,1.10156779
6,0.878260166,0.946818009,1.05585263,1.11550231
6.04166667,0.91053779,0.980602063,1.04220234,1.10211647
6.08333333,0.921215975,0.973187615,1.0545166,1.1041779
6.125,0.923732074,0.957001982,1.03647843,1.10694761
6.16666667,0.886231681,0.954935165,1.05711577,1.07799329
6.20833333,0.874436205,0.955804378,0.998375237,1.07345416
6.25,0.860748086,0.921282723,0.988026097,1.04886566
6.29166667,0.818842203,0.882795656,0.958381041,1.00314048
6.33333333,0.775826606,0.835003922,0.908687326,0.944901785
6.375,0.685645578,0.777080371,0.895384235,0.923100472
6.41666667,0.622227923,0.731731744,0.821995978,0.862795395
6.45833333,0.54998792,0.661386579,0.725970328,0.806134555
6.5,0.468860548,0.583482031,0.709226301,0.758856508
6.54166667,0.408870013,0.514803202,0.611125552,0.720616173
6.58333333,0.284415589,0.428994739,0.540873877,0.642414449
6.625,0.203346868,0.360154367,0.467925364,0.574511906
6.66666667,0.135964985,0.2637832,0.40810179,0.528964482
6.70833333,0.0453193569,0.175434715,0.320431695,0.473212521
6.75,-0.0402356108,0.113766404,0.246122281,0.43149216
6.79166667,-0.105738287,0.032649848,0.162116223,0.346587847
6.83333333,-0.193171247,-0.0264327329,0.112628584,0.296318557
6.875,-0.267489732,-0.122010397,0.0782453324,0.281562729
6.91666667,-0.308410987,-0.180423641,-0.0169511575,0.23130631
6.95833333,-0.360790617,-0.186109848,-0.0332607662,0.196113669
7,-0.400626776,-0.243285892,-0.0485766612,0.185660543
7.04166667,-0.433927704,-0.28156952,-0.0759629295,0.19645699
7.08333333,-0.455140589,-0.26610859,-0.0770282471,0.187956937
7.125,-0.471523586,-0.290828822,-0.0926645017,0.210081242
7.16666667,-0.457613297,-0.283914261,-0.0393980738,0.224403112
7.20833333,-0.434857116,-0.239180008,-0.000754751747,0.258463156
7.25,-0.403659831,-0.192126864,0.028615446,0.342799669
7.29166667,-0.369669632,-0.168896534,0.0768670714,0.380786608
7.33333333,-0.309594381,-0.109866614,0.107676249,0.461157376
7.375,-0.2506288,-0.0535076455,0.208702803,0.544673971
7.41666667,-0.189260371,0.0501638352,0.270964347,0.630374869
7.45833333,-0.112209719,0.0765404899,0.381897906,0.723411793
7.5,-0.0670817624,0.159455299,0.451139174,0.793866881
7.54166667,0.0206800026,0.262851911,0.547820811,0.918904933
7.58333333,0.0840595951,0.340600688,0.654334354,1.029838
7.625,0.172633784,0.425789211,0.758644816,1.13128096
7.66666667,0.238376242,0.535842662,0.834570364,1.21771301
7.70833333,0.300817376,0.586358015,0.948095208,1.34045344
7.75,0.388860002,0.672699329,1.02171482,1.4352147
7.79166667,0.448657077,0.74548362,1.09786592,1.48402652
7.83333333,0.500758224,0.823500603,1.20548525,1.57911765
7.875,0.536824628,0.867251812,1.24922675,1.65298434
7.91666667,0.595040886,0.916770531,1.296967,1.67705322
7.95833333,0.634403555,0.987326737,1.36991906,1.75974917
8,0.656686939,1.00507584,1.41558567,1.77612928
8.04166667,0.667668545,1.02373872,1.43729898,1.79085526
8.08333333,0.698583068,1.05462737,1.44975439,1.81218219
8.125,0.701133736,1.05746869,1.47441734,1.82941105
8.16666667,0.716556763,1.09499479,1.4684122,1.77306421
8.20833333,0.711086623,1.08240191,1.44088858,1.75280103
8.25,0.70726374,1.04376066,1.44014489,1.71559419
8.29166667,0.697462464,1.03369338,1.38746791,1.68498833
8.33333333,0.696728733,1.0438671,1.3609113,1.60602941
8.375,0.667617019,0.985740315,1.3213599,1.54745353
8.41666667,0.644970438,0.989142172,1.27078929,1.50930307
8.45833333,0.635005078,0.915162374,1.22383078,1.41081487
8.5,0.598359047,0.881115889,1.1765791,1.34768086
8.54166667,0.575587217,0.866327381,1.09352035,1.27813006
8.58333333,0.571247121,0.845645844,1.0614054,1.20254741
8.625,0.53682901,0.809688019,0.994683468,1.10451893
8.66666667,0.549400904,0.77311044,0.942243391,1.04111193
8.70833333,0.526353536,0.733575213,0.861623476,0.980202973
8.75,0.533310186,0.700446938,0.865702019,0.878062731
8.79166667,0.509204403,0.682828078,0.78063284,0.839368777
8.83333333,0.48599958,0.640448996,0.744493565,0.768268814
8.875,0.468729647,0.642055207,0.689932185,0.67960948
8.91666667,0.481959857,0.629394327,0.67351752,0.646369325
8.95833333,0.473400117,0.596310289,0.636430418,0.62629731
9,0.460984887,0.548442738,0.618706037,0.569712961
9.04166667,0.450222687,0.562038795,0.557580992,0.55671792
9.08333333,0.454602865,0.547815831,0.541158064,0.509126087
9.125,0.424976037,0.529879651,0.504558061,0.485451664
9.16666667,0.434468082,0.526922479,0.500810331,0.460472996
9.20833333,0.411397987,0.48429969,0.484244424,0.453192874
9.25,0.38202686,0.463965108,0.459437363,0.438851668
9.29166667,0.342450164,0.430711873,0.444168273,0.419109366
9.33333333,0.348999436,0.391396251,0.418417719,0.430492151
9.375,0.299382815,0.366576243,0.402811731,0.437284276
9.41666667,0.260243956,0.334315353,0.387289378,0.412740358
9.45833333,0.20163088,0.302983164,0.335801411,0.427274129
9.5,0.140888459,0.252594471,0.314880919,0.394821049
9.54166667,0.121402849,0.203433577,0.296306341,0.393468537
9.58333333,0.0513857023,0.141477322,0.253627655,0.381121255
9.625,-0.000571762277,0.13213935,0.210496924,0.366727923
9.66666667,-0.0788953587,0.0804907169,0.211468575,0.380213736
9.70833333,-0.114313578,0.0427560277,0.176372696,0.365115854
9.75,-0.154424857,-0.0282355984,0.156521862,0.341299558
9.79166667,-0.21193877,-0.0433314131,0.142089538,0.369191413
9.83333333,-0.253089642,-0.0939468349,0.089298176,0.37023524
9.875,-0.285968841,-0.115782165,0.0964647126,0.361748124
9.91666667,-0.325162391,-0.142222104,0.070407789,0.356874097
9.95833333,-0.331824613,-0.15707597,0.0509584487,0.370893615
10,-0.373307655,-0.193080875,0.0864211286,0.390428722
""",
"""Time,S01,S02,S03,S04
0,2.21825499,3.0689686,3.70486716,4.03578184
0.0416666667,2.24259118,3.06402699,3.61017961,4.08898256
0.0833333333,2.25130253,3.02315033,3.54188181,4.06263875
0.125,2.29353774,2.98010474,3.5549135,3.99753897
0.166666667,2.22205782,3.01239114,3.58717689,3.9574653
0.208333333,2.34517932,3.03127855,3.57434156,3.93661585
0.25,2.31852899,2.99289711,3.49406011,3.90363988
0.291666667,2.35272712,2.98861649,3.47871984,3.87043678
0.333333333,2.36454858,3.01808463,3.46933599,3.83602278
0.375,2.3167131,2.95528954,3.40146988,3.8690957
0.416666667,2.29950468,2.95407354,3.34766871,3.81510904
0.458333333,2.3038794,2.95256636,3.35053278,3.8146401
0.5,2.36706238,2.87141621,3.24210924,3.73085193
0.541666667,2.35674952,2.8456479,3.27178316,3.66900675
0.583333333,2.37241524,2.8772555,3.29188872,3.64472602
0.625,2.38299463,2.82826677,3.27902579,3.6940398
0.666666667,2.30224538,2.81206985,3.24707324,3.62321378
0.708333333,2.34735962,2.76682018,3.22622371,3.67394036
0.75,2.37211879,2.7487959,3.17860543,3.64254614
0.791666667,2.23591474,2.75373883,3.20076698,3.65583498
0.833333333,2.29885113,2.68847094,3.08684809,3.54322523
0.875,2.34278277,2.71060499,3.13296012,3.59026085
0.916666667,2.32309022,2.6262196,3.13044189,3.5535592
0.958333333,2.28961829,2.71247807,3.05719828,3.57416716
1,2.26639109,2.6116982,3.09493285,3.56228603
1.04166667,2.27488339,2.59719212,2.99896072,3.52772297
1.08333333,2.24095624,2.66333302,3.06955948,3.5403824
1.125,2.22225062,2.65174011,3.08616552,3.49520628
1.16666667,2.21035929,2.59679702,3.03054922,3.50527324
1.20833333,2.16359301,2.58639121,3.03994207,3.49919443
1.25,2.18904487,2.60885216,3.02377403,3.48903494
1.29166667,2.17290675,2.6067791,3.04709647,3.49231884
1.33333333,2.16983164,2.48926061,3.0540346,3.48946479
1.375,2.11154716,2.60361265,3.0236962,3.51220544
1.41666667,2.16480827,2.54262628,3.01483861,3.4588694
1.45833333,2.18059198,2.55236142,2.97570043,3.46514058
1.5,2.18453557,2.58721718,3.02959783,3.44733527
1.54166667,2.17458976,2.5667818,2.99784715,3.43725847
1.58333333,2.1625038,2.5676735,3.00116287,3.49616855
1.625,2.09761691,2.55299802,3.04006075,3.44454309
1.66666667,2.13547148,2.54791973,3.07490348,3.44985905
1.70833333,2.08966616,2.60840162,3.13226249,3.43908313
1.75,2.1481554,2.62014721,3.11185645,3.46287215
1.79166667,2.16157679,2.58740276,3.09820551,3.47184142
1.83333333,2.12439631,2.60337809,3.12238155,3.43832541
1.875,2.18994636,2.60321603,3.09405339,3.49541455
1.91666667,2.12225596,2.64443159,3.0948632,3.48940448
1.95833333,2.11585113,2.63215013,3.14576278,3.50976941
2,2.16799069,2.65795704,3.11598219,3.50172954
2.04166667,2.20702183,2.6520633,3.10955527,3.41492956
2.08333333,2.26402066,2.70410077,3.16090883,3.47456249
2.125,2.14074882,2.72376871,3.18487273,3.46564284
2.16666667,2.20763738,2.67487427,3.16889151,3.52943303
2.20833333,2.24028061,2.6922328,3.12996461,3.50195605
2.25,2.15385308,2.71330579,3.2004824,3.53452148
2.29166667,2.1919306,2.69287082,3.07997539,3.56160881
2.33333333,2.21258504,2.75235089,3.14643052,3.58724357
2.375,2.25082451,2.74805793,3.18212584,3.62721957
2.41666667,2.29239858,2.78135843,3.13913257,3.62890828
2.45833333,2.29010502,2.81258538,3.14255673,3.6083859
2.5,2.29070238,2.72386699,3.164447,3.64163346
2.54166667,2.36217169,2.7169167,3.2214763,3.72286123
2.58333333,2.31443245,2.7855998,3.1224321,3.72840702
2.625,2.72625359,2.76753179,3.2151566,3.73056904
2.66666667,3.4526948,3.19273703,3.19151516,3.79787145
2.70833333,4.05450721,3.95615187,3.6797534,3.86374857
2.75,4.59111063,4.52640649,4.45194815,4.39170661
2.79166667,5.00770812,5.08627,5.10173903,5.18580571
2.83333333,5.2696551,5.55452448,5.5404396,5.7820399
2.875,5.48330967,5.73856889,6.05549255,6.2792184
2.91666667,5.46552613,5.90701388,6.30889406,6.82525139
2.95833333,5.39554105,5.91393944,6.46116672,7.12830394
3,5.1269649,5.73373877,6.47875312,7.26345883
3.04166667,4.82386625,5.50525988,6.27642185,7.28761298
3.08333333,4.33298027,5.07662329,5.96306561,7.01186984
3.125,3.80362908,4.59995441,5.54652925,6.78088635
3.16666667,3.18641894,4.03334364,5.05456535,6.24793873
3.20833333,2.65072907,3.404357,4.46813337,5.7289072
3.25,1.95051751,2.81737306,3.94395505,5.1649008
3.29166667,1.33998636,2.26201639,3.26121369,4.47179651
3.33333333,0.851875749,1.60184642,2.69223477,3.85973951
3.375,0.306763999,1.11258102,2.06330767,3.27799022
3.41666667,-0.0517256147,0.707614114,1.66337649,2.67703173
3.45833333,-0.335849135,0.335873266,1.27821606,2.29428662
3.5,-0.511600649,0.10801526,0.939981552,1.92599277
3.54166667,-0.495244567,0.0499694023,0.863370203,1.72726527
3.58333333,-0.508347903,0.0463486836,0.838921741,1.54697986
3.625,-0.26858381,0.231282756,0.934937795,1.66875686
3.66666667,0.0114375509,0.499748337,1.2121399,1.83271385
3.70833333,0.412920428,0.885512078,1.61800909,2.10231924
3.75,0.863451314,1.39679236,1.99409851,2.60412516
3.79166667,1.35621784,1.8964138,2.55888389,3.01065036
3.83333333,1.82679207,2.40939358,3.03835493,3.57002488
3.875,2.39645085,2.92699689,3.61774126,4.1641785
3.91666667,2.785281,3.56046585,4.11738715,4.77611318
3.95833333,3.37223791,4.03850678,4.65832662,5.22644166
4,3.75619372,4.45095306,5.21575697,5.68835478
4.04166667,4.11139625,4.86004746,5.51037538,6.07601477
4.08333333,4.39786928,5.09750215,5.83236603,6.40259425
4.125,4.48493108,5.28448398,6.0543047,6.59705965
4.16666667,4.51924657,5.36440782,6.04474919,6.70789461
4.20833333,4.44690395,5.27097783,6.02519804,6.63974057
4.25,4.32801507,5.13725023,5.88122662,6.38690537
4.29166667,4.03430205,4.84132669,5.57584547,6.07878075
4.33333333,3.69743842,4.59860392,5.24600847,5.7343113
4.375,3.40410974,4.1503757,4.79366202,5.20827788
4.41666667,2.97739326,3.71369173,4.32479686,4.66104718
4.45833333,2.4595651,3.21740654,3.85626984,4.27878837
4.5,2.07986307,2.73302446,3.29949039,3.63874994
4.54166667,1.66556479,2.29147709,2.73316076,3.20268511
4.58333333,1.25211475,1.85220493,2.34292218,2.64844379
4.625,0.90774783,1.54085917,1.87847405,2.23174716
4.66666667,0.702641173,1.32264831,1.64355421,1.97214096
4.70833333,0.392248087,0.981676439,1.40645271,1.75998891
4.75,0.294009817,0.876438883,1.23355908,1.60133748
4.79166667,0.314776214,0.857293302,1.22976353,1.59915128
4.83333333,0.346834667,0.977967225,1.33147729,1.62792524
4.875,0.445740176,1.11058308,1.4574253,1.81194572
4.91666667,0.702017046,1.27410715,1.71427921,2.13466598
4.95833333,0.938023302,1.58123424,2.04230305,2.43656677
5,1.35310715,1.94675084,2.36812946,2.88685019
5.04166667,1.68904974,2.30628106,2.76977043,3.16972529
5.08333333,2.05682015,2.6349869,3.18594376,3.71163392
5.125,2.47811223,3.09522388,3.53213932,4.07954209
5.16666667,2.82378669,3.43045825,3.92363403,4.52057893
5.20833333,3.22833451,3.7829253,4.26553422,4.81394899
5.25,3.51713708,4.04919005,4.53441375,5.07001989
5.29166667,3.74231832,4.23082622,4.6390909,5.17385827
5.33333333,3.97156156,4.36851348,4.76971232,5.22424312
5.375,4.0041454,4.48106355,4.86935764,5.22739518
5.41666667,4.03280446,4.40215009,4.82039824,5.15331463
5.45833333,4.04308343,4.40197204,4.59500488,4.98353858
5.5,3.906664,4.1706212,4.41507435,4.74129017
5.54166667,3.74358545,3.8475382,4.07188155,4.40366081
5.58333333,3.47438551,3.50510449,3.73527674,3.96898592
5.625,3.1276523,3.20150603,3.4493361,3.65251116
5.66666667,2.86880257,2.90814156,3.15280099,3.31223655
5.70833333,2.44701345,2.53074554,2.67950805,2.92197932
5.75,2.13853971,2.16192191,2.36850019,2.54807745
5.79166667,1.76340137,1.83577254,2.06411885,2.30467726
5.83333333,1.40980823,1.54416878,1.85883283,2.14426405
5.875,1.19142612,1.27742331,1.57484526,1.97157384
5.91666667,0.947187082,1.22819068,1.4974382,1.83167634
5.95833333,0.74923829,1.00070932,1.42203672,1.88337162
6,0.602173675,0.981647188,1.52756741,1.96888708
6.04166667,0.622058859,1.02598779,1.56787012,2.17574172
6.08333333,0.618309916,1.08782925,1.77873108,2.41805766
6.125,0.720894343,1.29840643,1.99086614,2.67967592
6.16666667,0.935212126,1.56131682,2.22242775,3.01238012
6.20833333,1.10720619,1.75405103,2.61392066,3.2651665
6.25,1.31598168,2.0693592,2.88278315,3.68261006
6.29166667,1.6486976,2.43620866,3.27621556,4.07376212
6.33333333,1.92123167,2.69540576,3.54475394,4.30092322
6.375,2.23277228,3.05116244,3.92375793,4.68286613
6.41666667,2.55930114,3.38821359,4.14090954,4.86718061
6.45833333,2.86308836,3.63315268,4.45390459,5.0126911
6.5,3.09284983,3.9119099,4.54877385,5.12405991
6.54166667,3.36825082,4.031719,4.71043067,5.20797998
6.58333333,3.51836436,4.22818356,4.70431533,5.0632477
6.625,3.6265094,4.21552373,4.68231026,5.01397237
6.66666667,3.71568571,4.19424716,4.60743546,4.81178713
6.70833333,3.7456592,4.17798326,4.46414699,4.64254242
6.75,3.78566465,4.15064188,4.2913044,4.44642426
6.79166667,3.56138189,3.92212145,4.03817228,4.27138972
6.83333333,3.48183599,3.72570071,3.83453032,3.94523455
6.875,3.42690545,3.46032544,3.55194155,3.6502199
6.91666667,3.11810044,3.25465383,3.36446075,3.55892149
6.95833333,2.91692061,3.07533367,3.07931583,3.3282412
7,2.76175724,2.82748507,2.9273158,3.18538063
7.04166667,2.46998378,2.59590336,2.7845362,3.14245584
7.08333333,2.25521412,2.4638502,2.72642919,3.12564303
7.125,2.15566464,2.31432472,2.63071584,3.20325715
7.16666667,1.94003882,2.26145545,2.59055217,3.33641941
7.20833333,1.7891416,2.14411804,2.70239605,3.38691691
7.25,1.76481235,2.18786499,2.71659827,3.64318616
7.29166667,1.65329123,2.20437553,2.91852917,3.86634296
7.33333333,1.71677229,2.34581479,3.15088811,4.16045336
7.375,1.8023592,2.45023211,3.35431056,4.45257157
7.41666667,1.83664535,2.61448249,3.5590357,4.72242543
7.45833333,1.93723591,2.78600712,3.8414979,5.01732727
7.5,2.07096076,2.97507425,3.96196806,5.24323625
7.54166667,2.28003121,3.18532906,4.26513415,5.44071617
7.58333333,2.49228025,3.41300933,4.44027402,5.6070883
7.625,2.65059822,3.59836903,4.65526109,5.65369343
7.66666667,2.83559903,3.73474204,4.8246971,5.67167619
7.70833333,2.92090623,3.8852442,4.81980763,5.73890182
7.75,3.14264139,4.04325675,4.83763795,5.74013943
7.79166667,3.24750418,4.02492253,4.77948811,5.53648687
7.83333333,3.28359558,4.04029434,4.76121416,5.38510656
7.875,3.33889055,4.00042136,4.62996996,5.29035899
7.91666667,3.355801,3.93564224,4.47724045,5.02485693
7.95833333,3.31866849,3.76662292,4.33974975,4.74676143
8,3.2664372,3.66959552,4.17559624,4.5268057
8.04166667,3.06435219,3.57837341,3.87017009,4.3194276
8.08333333,2.95139839,3.29103476,3.59994001,4.09742407
8.125,2.71395711,3.10801884,3.4199983,3.87298494
8.16666667,2.60333449,2.86830708,3.24181339,3.6524252
8.20833333,2.39957159,2.70531572,3.07633121,3.53829963
8.25,2.22166411,2.50410817,2.93791086,3.42580606
8.29166667,1.9654305,2.34044986,2.88119212,3.36112744
8.33333333,1.81451856,2.20907053,2.78416324,3.45891905
8.375,1.62573249,2.08846172,2.8063288,3.42540246
8.41666667,1.53220164,2.05422228,2.74090009,3.51097658
8.45833333,1.43329298,2.01792713,2.87176198,3.67288268
8.5,1.26329193,2.01832504,2.93655037,3.8862612
8.54166667,1.2643369,2.0677538,3.00817301,3.93818707
8.58333333,1.30754659,2.17567342,3.21508719,4.07125026
8.625,1.38924743,2.33206744,3.38255058,4.26634595
8.66666667,1.4293241,2.45516785,3.48418846,4.3814053
8.70833333,1.51641135,2.62942436,3.63272851,4.54378415
8.75,1.70314323,2.81534185,3.92175508,4.64156917
8.79166667,1.80533645,2.9917417,3.99457291,4.68112327
8.83333333,1.96972371,3.18577901,4.12312617,4.68864157
8.875,2.1810364,3.34643374,4.1498446,4.66265631
8.91666667,2.32286652,3.5292969,4.2137961,4.55665354
8.95833333,2.57143039,3.58644191,4.18279854,4.48137557
9,2.72283574,3.65363103,4.21345065,4.37647417
9.04166667,2.75437305,3.66601592,4.09619026,4.13425527
9.08333333,2.87877133,3.66616608,3.98548909,3.9220094
9.125,2.98987264,3.61848052,3.83567277,3.7965599
9.16666667,3.04272057,3.57663415,3.60562499,3.5338369
9.20833333,3.07656879,3.51314223,3.44930861,3.38141464
9.25,2.97527921,3.32344704,3.32959494,3.16465151
9.29166667,2.9936279,3.18760716,3.15197199,2.98316076
9.33333333,2.81831281,3.02917975,2.99045188,2.83233305
9.375,2.7751733,2.86848752,2.72227405,2.74420107
9.41666667,2.66532663,2.67616436,2.63521512,2.69800806
9.45833333,2.55614965,2.5065523,2.48132108,2.65181988
9.5,2.38740349,2.36470096,2.39203316,2.68641884
9.54166667,2.21175993,2.25486225,2.38044632,2.66190545
9.58333333,2.15050271,2.1530726,2.33048634,2.8162242
9.625,2.03810521,2.0893761,2.35484668,2.94315759
9.66666667,1.87728194,1.99325155,2.37695952,2.98516225
9.70833333,1.78875323,1.93640264,2.4304275,3.11284427
9.75,1.68617616,2.04749057,2.52498267,3.30719952
9.79166667,1.65985072,2.09464086,2.6887427,3.486413
9.83333333,1.7091302,2.12469679,2.76816198,3.63339266
9.875,1.70834543,2.16807646,2.95233295,3.80297098
9.91666667,1.69585268,2.27556006,3.08115691,3.86354549
9.95833333,1.77724683,2.41448534,3.161699,3.89524375
10,1.85484803,2.57145013,3.28798131,3.95211649
""",
"""Time,S01,S02,S03
0,0.620762409,1.20353166,1.62814276
0.0416666667,0.656231051,1.22516614,1.64306745
0.0833333333,0.648573427,1.20743521,1.65823082
0.125,0.697855361,1.21932268,1.58714288
0.166666667,0.694561844,1.22761306,1.6093088
0.208333333,0.714102468,1.22286029,1.58355537
0.25,0.721222287,1.2585249,1.56993046
0.291666667,0.743279908,1.20599269,1.56191094
0.333333333,0.702540809,1.22291711,1.55951542
0.375,0.736368946,1.18535335,1.54973535
0.416666667,0.76414696,1.21858798,1.55604776
0.458333333,0.751925232,1.20132916,1.54928068
0.5,0.744423333,1.20228765,1.50871187
0.541666667,0.729325561,1.12880152,1.51472022
0.583333333,0.739124126,1.12868847,1.50174527
0.625,0.738733175,1.12683866,1.46316859
0.666666667,0.692030542,1.09989174,1.44564576
0.708333333,0.703828069,1.0637452,1.46285726
0.75,0.699124198,1.08180397,1.40948574
0.791666667,0.663397092,1.02256617,1.41773979
0.833333333,0.642613764,1.0321825,1.33442291
0.875,0.653277621,0.993164505,1.36712131
0.916666667,0.608738902,0.982702335,1.36471212
0.958333333,0.615258414,0.961590675,1.2985379
1,0.609803363,0.926712782,1.31198753
1.04166667,0.593599715,0.891213327,1.31751615
1.08333333,0.613705024,0.867644458,1.31251355
1.125,0.572259483,0.93195845,1.26591667
1.16666667,0.565470092,0.892585859,1.3044824
1.20833333,0.538335898,0.871155357,1.28121121
1.25,0.536973978,0.870284068,1.24770382
1.29166667,0.528475859,0.881141238,1.26109001
1.33333333,0.573523886,0.860829381,1.24379537
1.375,0.54210569,0.892861312,1.23914084
1.41666667,0.522389247,0.877185506,1.284655
1.45833333,0.569361183,0.912324508,1.24985539
1.5,0.562821694,0.902532205,1.25017146
1.54166667,0.59181834,0.919118485,1.25788285
1.58333333,0.538697988,0.925524774,1.27522885
1.625,0.58649158,0.951167531,1.29608374
1.66666667,0.609594504,0.957937617,1.29606338
1.70833333,0.612870475,0.968298381,1.29571418
1.75,0.636959906,0.988294567,1.29899515
1.79166667,0.625043759,1.00336926,1.31187802
1.83333333,0.625559712,1.0256702,1.33873929
1.875,0.64137421,1.05779351,1.34933905
1.91666667,0.658996322,1.02933872,1.33884759
1.95833333,0.658892626,1.04712567,1.35244101
2,0.59870766,1.01531516,1.35978226
2.04166667,0.620303754,1.06313953,1.35911257
2.08333333,0.669101132,1.08126855,1.41097064
2.125,0.623679134,1.06348689,1.40059513
2.16666667,0.677385222,1.08804727,1.39060476
2.20833333,0.672598436,1.05269409,1.40405158
2.25,0.684984824,1.02331744,1.38390493
2.29166667,0.689740657,1.05362155,1.41937151
2.33333333,0.655641068,1.05776004,1.4377503
2.375,0.660111682,1.01304558,1.39824402
2.41666667,0.652724485,1.02498018,1.39069623
2.45833333,0.6248082,1.00871052,1.40637131
2.5,0.639813411,1.00845582,1.39235682
2.54166667,0.649661355,1.02835116,1.39131464
2.58333333,0.646459111,0.960834652,1.3960255
2.625,0.669325981,0.994344545,1.44690766
2.66666667,0.699203804,1.03509236,1.45850877
2.70833333,0.808510349,1.02506103,1.45044161
2.75,0.988358553,1.10666518,1.49785584
2.79166667,1.17942532,1.24636247,1.55604409
2.83333333,1.51051893,1.48071071,1.68938637
2.875,1.90292555,1.73575525,1.90764185
2.91666667,2.25075716,2.08304759,2.1396221
2.95833333,2.49879062,2.45069848,2.48547338
3,2.61302423,2.74772716,2.86021122
3.04166667,2.51410482,2.97696046,3.24794153
3.08333333,2.26914393,2.96185071,3.51230195
3.125,1.92479432,2.78388158,3.62823529
3.16666667,1.59623103,2.49199296,3.54605125
3.20833333,1.26760874,2.11701589,3.28611246
3.25,1.02801966,1.81552348,2.95323385
3.29166667,0.898027727,1.55616502,2.65056535
3.33333333,0.775966335,1.37012013,2.35305493
3.375,0.710537638,1.23841322,2.1059665
3.41666667,0.663517192,1.19106884,1.99914509
3.45833333,0.704377628,1.19511962,1.9272909
3.5,0.674782615,1.19550713,1.87516828
3.54166667,0.692604797,1.18952698,1.88489284
3.58333333,0.656581587,1.17862552,1.88740192
3.625,0.646128688,1.22556913,1.89701506
3.66666667,0.654936369,1.18537858,1.88266395
3.70833333,0.616082352,1.19985278,1.84790388
3.75,0.593488248,1.20819374,1.86408928
3.79166667,0.588996025,1.23490914,1.88587661
3.83333333,0.5627842,1.21317105,1.87794259
3.875,0.593777882,1.23814929,1.83174482
3.91666667,0.563030664,1.25448454,1.82404245
3.95833333,0.57484649,1.22600831,1.78322062
4,0.576685858,1.22173193,1.80491568
4.04166667,0.569515732,1.23748176,1.74667168
4.08333333,0.54756749,1.21168853,1.7561401
4.125,0.511121138,1.19713757,1.68220672
4.16666667,0.538106446,1.19337405,1.6804536
4.20833333,0.532846452,1.17600616,1.64350195
4.25,0.530684669,1.15827397,1.65402221
4.29166667,0.522656762,1.17894594,1.60367162
4.33333333,0.548510203,1.16606585,1.56491228
4.375,0.549824031,1.12810185,1.56429807
4.41666667,0.573467797,1.17980189,1.51897715
4.45833333,0.557226048,1.15962818,1.48824563
4.5,0.579721269,1.15142917,1.45347327
4.54166667,0.603311967,1.11902811,1.44864276
4.58333333,0.628165124,1.17125702,1.45969265
4.625,0.646037304,1.15176761,1.41268358
4.66666667,0.648151472,1.11580966,1.42951796
4.70833333,0.677347301,1.12375058,1.43478541
4.75,0.676405676,1.11907216,1.38829
4.79166667,0.703835188,1.15297218,1.39417706
4.83333333,0.715597809,1.1119639,1.37373124
4.875,0.767972522,1.12742517,1.38081706
4.91666667,0.740907778,1.08206324,1.40185237
4.95833333,0.747016592,1.07641194,1.33836302
5,0.697021326,1.11609171,1.37652799
5.04166667,0.761609283,1.07327826,1.39509299
5.08333333,0.77079686,1.06322843,1.35183099
5.125,0.741609723,1.06219576,1.36665039
5.16666667,0.710871869,1.08851474,1.34718127
5.20833333,0.765278084,1.06700812,1.39936499
5.25,0.700858631,1.03214925,1.34161258
5.29166667,0.725651371,1.01060926,1.35692644
5.33333333,0.731094135,0.983599991,1.34512739
5.375,0.686617511,0.98138516,1.32667742
5.41666667,0.681978305,0.967744494,1.3225928
5.45833333,0.689526143,0.966845493,1.28353406
5.5,0.650383605,0.912990468,1.27961184
5.54166667,0.633804558,0.956545627,1.30824063
5.58333333,0.587004472,0.893207502,1.24000751
5.625,0.587328641,0.912764462,1.28022071
5.66666667,0.558872945,0.897623415,1.29136754
5.70833333,0.586256709,0.873343157,1.2535114
5.75,0.543713516,0.855140337,1.24875931
5.79166667,0.53680577,0.817954839,1.2452404
5.83333333,0.536860213,0.862729814,1.22519349
5.875,0.516256096,0.845921095,1.27790806
5.91666667,0.50188933,0.839531991,1.22144181
5.95833333,0.528199632,0.898461687,1.23540505
6,0.540416385,0.857307963,1.25909273
6.04166667,0.529286188,0.836327155,1.27335778
6.08333333,0.465575913,0.904553312,1.25075641
6.125,0.550845279,0.902169082,1.25491281
6.16666667,0.540210674,0.908874382,1.28380489
6.20833333,0.578645693,0.951726204,1.27295559
6.25,0.576769585,0.939997582,1.32918097
6.29166667,0.595571069,0.958327045,1.33130171
6.33333333,0.588677389,0.983745874,1.34543876
6.375,0.579131036,1.00419129,1.36177044
6.41666667,0.609190121,1.05587184,1.38716712
6.45833333,0.609251178,1.02700734,1.43456943
6.5,0.655668386,1.07814196,1.41269103
6.54166667,0.695287207,1.10392962,1.45102418
6.58333333,0.704744609,1.12978352,1.44414078
6.625,0.638742764,1.09134239,1.5022866
6.66666667,0.690062749,1.12753873,1.48679024
6.70833333,0.723755281,1.1500718,1.53127427
6.75,0.695025768,1.12815415,1.48778558
6.79166667,0.689502206,1.12208619,1.56433036
6.83333333,0.74208747,1.13291582,1.49436307
6.875,0.688037208,1.16677245,1.52763669
6.91666667,0.702141057,1.10865578,1.54911661
6.95833333,0.72534919,1.12111227,1.57232014
7,0.815577506,1.16761802,1.61637036
7.04166667,0.860415337,1.19269768,1.59412655
7.08333333,0.94039921,1.26999653,1.65554575
7.125,1.05529593,1.34226807,1.73205084
7.16666667,1.23464781,1.43516542,1.76787386
7.20833333,1.38999201,1.57619686,1.88910851
7.25,1.56951365,1.73110259,2.01639101
7.29166667,1.74590325,1.89128308,2.18588601
7.33333333,1.89138556,2.11826243,2.41850633
7.375,1.9144094,2.22910169,2.57755431
7.41666667,1.9564082,2.32076803,2.74402303
7.45833333,1.88771485,2.3629474,2.87870049
7.5,1.77022017,2.37761213,2.9552786
7.54166667,1.58001395,2.24418546,2.96709155
7.58333333,1.42848535,2.05812126,2.95064059
7.625,1.21186214,1.92542908,2.79072822
7.66666667,1.03702381,1.78338671,2.64601716
7.70833333,0.946669404,1.5999543,2.48748461
7.75,0.784605826,1.41275598,2.3145
7.79166667,0.714354551,1.32910041,2.16062109
7.83333333,0.670939432,1.24322435,2.00125797
7.875,0.637335121,1.23085795,1.93573517
7.91666667,0.671033143,1.19080128,1.87917237
7.95833333,0.643078963,1.18639983,1.83405512
8,0.634904008,1.16679322,1.86158189
8.04166667,0.659314093,1.19499566,1.84563455
8.08333333,0.654983348,1.2348405,1.81026113
8.125,0.631933389,1.18378127,1.81250085
8.16666667,0.643075138,1.21220981,1.8272706
8.20833333,0.634526505,1.24012088,1.84214102
8.25,0.684076166,1.24642892,1.83078632
8.29166667,0.640114787,1.24792106,1.83150348
8.33333333,0.654747563,1.24299373,1.83798654
8.375,0.623449718,1.26012171,1.77161119
8.41666667,0.59653564,1.23170523,1.77067691
8.45833333,0.59616803,1.21798147,1.77660272
8.5,0.598820403,1.29169503,1.70393447
8.54166667,0.581487255,1.22872622,1.70741407
8.58333333,0.588800584,1.23824185,1.71659386
8.625,0.597041674,1.21744951,1.67138611
8.66666667,0.621495416,1.24060757,1.61072198
8.70833333,0.603064642,1.18088768,1.58217672
8.75,0.551556122,1.23665283,1.54440203
8.79166667,0.581944329,1.16788057,1.52415958
8.83333333,0.553413082,1.15091205,1.52414757
8.875,0.554678376,1.14315357,1.44347987
8.91666667,0.576731203,1.12620169,1.42878685
8.95833333,0.570859744,1.07364771,1.40293386
9,0.545770302,1.07477891,1.37635305
9.04166667,0.555300124,1.07522088,1.37277721
9.08333333,0.561181306,1.04707038,1.34233575
9.125,0.598300556,1.02411793,1.30465422
9.16666667,0.615214107,1.06310767,1.29672322
9.20833333,0.621110155,1.04078624,1.22894532
9.25,0.658314929,1.03234976,1.25804987
9.29166667,0.619339633,1.01810758,1.23079044
9.33333333,0.638499805,1.01293888,1.2587181
9.375,0.685337646,1.03648414,1.21358928
9.41666667,0.678821271,1.01648244,1.25184978
9.45833333,0.657849988,0.996932558,1.21158407
9.5,0.687908401,1.03668347,1.24486824
9.54166667,0.682066036,1.02884168,1.24174514
9.58333333,0.707389269,1.00515498,1.26306845
9.625,0.729354864,0.985700313,1.26939139
9.66666667,0.723733978,0.974730798,1.24938871
9.70833333,0.695638266,1.0089946,1.24743886
9.75,0.720636043,0.995551193,1.30603618
9.79166667,0.72793666,0.962081543,1.31767672
9.83333333,0.716136198,0.958620379,1.31793136
9.875,0.717794174,0.993074064,1.31646569
9.91666667,0.71753918,0.955880485,1.31360035
9.95833333,0.690262801,0.9615292,1.28097401
10,0.728726136,0.936429069,1.30413928
"""]
if __name__ == "__main__":
    main()
