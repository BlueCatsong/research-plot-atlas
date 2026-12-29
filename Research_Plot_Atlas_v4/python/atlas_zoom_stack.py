"""总览与分段放大图  /  Overview and detail strips   ·   zoom_stack
主图标出两个时间段，下方并排展开细节
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_zoom_stack.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  双峰载荷   /   thermal   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓变温升   /   ember   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  04  周期振动   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  05  阻尼振荡   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
        "palette": "fusion",
        "rows": 241,
        "cols": 5,
        "seed": 815972307,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "thermal",
        "rows": 241,
        "cols": 5,
        "seed": 699133545,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "ember",
        "rows": 241,
        "cols": 5,
        "seed": 1588387583,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "balance",
        "rows": 241,
        "cols": 5,
        "seed": 1086868316,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "mineral",
        "rows": 241,
        "cols": 5,
        "seed": 936344522,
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
        "seed": 784738928,
    },
]
KEY = "zoom_stack"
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
0,6.13429363,11.832184,15.5809632,19.0236259
0.0416666667,5.90061703,11.9467672,15.7230689,19.1386506
0.0833333333,5.89649176,11.1372038,15.4164954,18.8077847
0.125,5.94021271,11.4132808,15.2103497,18.3652166
0.166666667,6.11605325,11.2275116,14.9663975,18.0358293
0.208333333,6.34186861,11.3980043,14.8173732,17.5256273
0.25,5.98871367,11.7375532,14.9486284,17.7542528
0.291666667,6.58265579,10.9886258,14.5925395,17.7018834
0.333333333,6.14933841,10.7084874,14.3803781,17.0683267
0.375,6.34104853,11.1187946,14.5195383,17.0960121
0.416666667,6.5977539,10.843545,13.8086574,17.0006557
0.458333333,6.461985,10.4064488,13.7543099,16.3911946
0.5,6.64564766,10.6152665,13.5130695,16.3371127
0.541666667,6.40356702,10.5996869,13.5727547,16.007861
0.583333333,6.72659113,10.2009146,12.7084136,15.8341912
0.625,6.77770023,10.1455491,12.8476224,15.754678
0.666666667,6.58267321,9.92827638,12.8368178,15.6812324
0.708333333,6.65175249,10.2655761,12.5583446,15.8021947
0.75,6.31797847,10.1238711,12.4655996,15.5138055
0.791666667,6.27525894,9.02839148,11.9993397,15.5791047
0.833333333,6.70242543,8.90663984,12.2256978,15.3022431
0.875,6.95799316,9.07660829,11.9892017,15.2398485
0.916666667,6.10614559,8.69954665,12.3124009,14.8470936
0.958333333,5.46063201,9.23252802,11.5437325,15.0496224
1,5.36524812,9.10174447,11.1893606,14.8803299
1.04166667,5.62260684,8.68538375,11.5436181,14.4807332
1.08333333,5.2891042,8.60830117,11.9621773,14.778343
1.125,6.02043663,8.53505794,11.69331,14.5868016
1.16666667,5.46494223,8.10925009,11.7706528,14.4521658
1.20833333,5.35055014,8.2270929,11.7219471,14.8143915
1.25,5.81690601,7.95785111,11.6092196,14.8350351
1.29166667,5.45899888,7.93935052,11.4854502,14.5702481
1.33333333,5.89914599,7.78184017,11.1859124,14.5667544
1.375,5.69567673,7.90467067,11.4726057,14.7480093
1.41666667,5.6894518,8.08685381,11.3643794,14.3580309
1.45833333,5.48303184,8.20540429,11.1294399,14.8134157
1.5,5.09258869,8.02776181,11.4463244,14.4594832
1.54166667,4.89092313,8.36281114,11.2663647,14.3892351
1.58333333,5.27659866,8.51916207,11.4160049,14.4883939
1.625,4.82933811,8.15010607,11.4780613,14.5613056
1.66666667,4.89756606,8.18694392,11.8738049,14.0975803
1.70833333,5.20284784,7.74197037,11.7677341,14.452015
1.75,5.4120181,8.30113807,11.7576924,14.9147347
1.79166667,5.31050695,8.9454663,11.5255091,14.9969681
1.83333333,5.24815054,8.76566868,11.949903,14.26305
1.875,5.03345652,8.43738067,11.7943026,14.7196965
1.91666667,5.52543791,8.93066827,11.95509,14.3655561
1.95833333,5.3562891,9.03079267,12.1359213,14.7771482
2,5.00894209,8.42609673,12.2044135,14.6606656
2.04166667,5.1500824,9.13477854,12.1196161,14.3454288
2.08333333,5.94578066,9.22343879,11.7799193,15.1182308
2.125,6.01742643,8.87605418,12.2490399,15.2134502
2.16666667,5.94149072,9.79987941,12.684585,15.0315789
2.20833333,6.90310266,9.71074077,12.2600488,15.0402727
2.25,6.38824369,10.2095354,12.9512154,15.5415693
2.29166667,7.76479995,10.402067,12.9513503,16.248115
2.33333333,7.95184382,10.8113527,13.1909192,16.359906
2.375,8.74199467,11.6984346,13.7993788,16.3664389
2.41666667,10.4376925,12.3917779,14.6401425,17.1971248
2.45833333,11.61282,13.3455876,15.1777478,17.8060233
2.5,13.5382484,15.2354487,16.46435,18.6013346
2.54166667,15.5708547,16.8691742,18.2394663,20.1658431
2.58333333,18.2176135,18.5141841,19.7655241,21.8140086
2.625,22.0831542,21.3887531,22.0243898,23.9498841
2.66666667,26.9589395,25.8766569,24.6375772,25.8594288
2.70833333,31.1823252,29.9194537,28.2540364,28.5319732
2.75,35.4531123,34.7868013,33.6925827,33.8474064
2.79166667,38.7892564,38.878894,37.9645786,38.2243484
2.83333333,42.0771145,42.3193272,42.2554762,42.9076219
2.875,43.4019667,44.8509319,45.8531524,47.489676
2.91666667,44.6455354,47.2571854,48.8067713,50.7473959
2.95833333,44.620921,47.6986577,50.6188948,53.926904
3,43.8061058,47.9919797,51.5338433,55.7535153
3.04166667,42.0693541,46.860752,51.3731397,56.6136326
3.08333333,39.6190253,45.2766122,50.9687194,57.1178135
3.125,37.3437209,42.7849406,49.417295,56.1884371
3.16666667,34.931183,40.4058804,47.4822135,54.9439173
3.20833333,31.9907977,37.558384,44.6191503,53.0040769
3.25,29.8480846,35.364778,42.7359779,50.7333417
3.29166667,28.596123,33.397542,39.9810431,48.48007
3.33333333,27.1686118,32.1000403,38.5363223,46.4352237
3.375,25.9052637,30.5678928,37.1417559,43.8722503
3.41666667,26.2716027,30.2184423,35.8880236,42.7357301
3.45833333,26.3842754,30.2151394,35.4764122,42.5267373
3.5,26.2003488,29.8141616,35.3579491,41.6326727
3.54166667,26.9994024,30.2598926,36.2775227,41.243438
3.58333333,26.6037703,30.6783111,35.7654211,41.5040954
3.625,26.3082101,31.1763885,36.3383741,41.8821505
3.66666667,25.9723649,30.8675817,37.0069603,42.15097
3.70833333,25.734364,30.5793959,36.3489836,42.220773
3.75,24.9679981,30.1896143,36.5797673,41.9991139
3.79166667,23.3575873,29.1462821,35.2534242,41.5054353
3.83333333,22.9575279,28.5354647,35.1005625,40.5423918
3.875,21.184024,27.7413334,34.127807,39.8418709
3.91666667,20.6560287,26.9486359,33.4338811,39.0771123
3.95833333,20.2312637,26.6544446,32.1536478,37.6980498
4,19.6800683,25.6968952,31.8535793,36.7376048
4.04166667,19.9218609,25.3457964,31.4273775,35.646063
4.08333333,19.5532686,25.1816558,30.6644597,35.2131136
4.125,20.1041969,25.6817239,30.6605317,34.3859087
4.16666667,20.5622776,25.8656066,30.1819105,34.8858933
4.20833333,21.8652489,26.9901234,31.0506462,33.926517
4.25,22.2429866,26.9919479,31.630622,34.0898886
4.29166667,23.2508557,28.0603989,32.2682054,34.9147464
4.33333333,24.1110606,28.8889276,32.4593675,35.1723418
4.375,24.718929,29.7464241,33.5816227,35.4078439
4.41666667,24.8419919,30.3575489,33.804885,35.7974549
4.45833333,24.9087107,30.2439982,33.9266486,36.2915195
4.5,24.788796,30.3136179,34.2854363,36.7946188
4.54166667,24.063409,30.1909626,34.2040539,36.155339
4.58333333,24.4959621,30.0167882,33.7203435,36.5216756
4.625,23.8280292,29.0563589,33.0150954,36.0732016
4.66666667,23.3724281,28.5325155,32.7415598,35.6077089
4.70833333,22.6030065,28.1460745,31.6000229,34.4343037
4.75,22.1655636,27.4212154,30.577229,33.6778617
4.79166667,21.8279538,26.5924315,29.8331849,33.1820029
4.83333333,21.6641629,25.9845088,28.7640544,31.918558
4.875,22.2487155,25.5246326,28.7965493,31.1957883
4.91666667,21.8284402,25.5750532,28.6116516,30.7556341
4.95833333,22.3404113,26.0404961,28.4847594,30.7707957
5,22.5378593,25.3146343,27.4021196,30.6169539
5.04166667,23.0433231,25.9586946,27.8872053,30.0849842
5.08333333,23.6508681,26.5674068,28.4536395,29.9311693
5.125,24.0414395,26.0316247,28.1488026,30.4569543
5.16666667,24.2905167,26.7435737,28.9504374,31.3449897
5.20833333,24.7747417,27.2890208,29.3517201,31.4370345
5.25,24.7480311,27.5016609,29.3622238,31.7565096
5.29166667,24.9831339,27.4489812,29.8956339,32.2611028
5.33333333,24.9640406,27.3649118,29.3106568,32.887664
5.375,24.3346006,27.1744539,29.6558497,32.3612106
5.41666667,24.1852447,26.9884726,29.2824124,32.7591142
5.45833333,23.6037855,26.4023095,28.9495413,31.8393524
5.5,23.3464472,25.7992142,28.5397487,32.591675
5.54166667,22.6422574,25.225361,28.6745844,31.5929013
5.58333333,21.9787415,25.0943003,27.2728035,32.0535678
5.625,22.2564288,24.5254998,27.4998285,31.17846
5.66666667,21.7573693,24.4016777,27.00651,30.8877047
5.70833333,21.5992038,24.0598699,27.0663791,30.8754993
5.75,21.7661771,23.7855249,27.1130575,30.2937056
5.79166667,22.3054551,24.408862,27.1470963,30.2477091
5.83333333,21.2644237,24.102282,26.7911276,30.8024934
5.875,21.9321386,24.2430681,27.7180643,30.2104707
5.91666667,22.8592472,25.0819079,27.629072,31.1140584
5.95833333,22.8434762,24.9578512,28.0004627,30.8485322
6,22.9508519,25.4729758,29.0114135,31.5317875
6.04166667,23.0717492,25.7329678,29.2404167,31.8659528
6.08333333,23.5518248,25.9192463,29.3049688,32.0043656
6.125,22.9715036,26.2329386,29.7220644,33.220673
6.16666667,22.9743082,26.0874389,29.6666716,33.2456666
6.20833333,22.660823,26.1948701,29.7155566,32.9913595
6.25,22.7891701,26.056865,29.9618592,32.9689982
6.29166667,22.3732863,26.2804028,30.1731658,33.1932782
6.33333333,22.0397181,25.7350748,29.3707032,33.361093
6.375,22.0391995,26.4215228,29.6713926,33.0166407
6.41666667,22.0784932,25.7218313,29.8434182,33.3229203
6.45833333,22.0157689,25.5216901,29.2488274,32.7715824
6.5,22.0620692,25.5107116,29.0391897,32.5910406
6.54166667,22.5175598,25.5954091,29.1274862,32.5978941
6.58333333,22.5707818,26.157234,29.4830541,32.2549098
6.625,22.7750272,25.9297504,29.4592154,32.3821043
6.66666667,22.7471792,26.4119675,29.1725158,33.1611709
6.70833333,23.3355842,26.6570492,30.103647,32.5194793
6.75,23.631836,27.1342842,30.0763823,33.1861727
6.79166667,24.3018239,27.2357328,30.5825434,33.8889385
6.83333333,24.5718578,28.0505573,30.9141731,33.9741188
6.875,25.2985929,28.6050815,31.3406528,35.0728605
6.91666667,25.8953892,28.9852657,31.9986532,35.4942145
6.95833333,26.4431963,29.6212568,32.6008102,36.4690711
7,26.0096671,29.8999143,33.0271826,36.4217916
7.04166667,26.919169,30.2755976,33.1515011,37.3614753
7.08333333,27.5913437,30.7466106,33.7244245,37.6951494
7.125,27.6885723,31.0469409,34.3874654,38.5586715
7.16666667,27.6727921,31.5816016,34.8590963,38.566129
7.20833333,28.3365754,31.3615277,35.0356727,39.2410977
7.25,28.2544545,31.9620414,35.5550577,39.7784719
7.29166667,28.8438857,32.3068209,35.1040677,40.495591
7.33333333,29.3582463,32.6664858,35.735491,41.0871718
7.375,29.2735681,32.2230896,36.0122178,41.2872206
7.41666667,29.1476425,32.4721669,36.3420434,41.1279836
7.45833333,29.007382,32.6887129,36.6594347,41.6667686
7.5,29.1136161,32.7715066,36.7595328,42.2326656
7.54166667,28.5011299,32.4736413,36.9589794,42.0939216
7.58333333,28.5351184,32.5306724,37.2673471,42.7667027
7.625,27.8571687,31.9684416,37.1825599,42.9160739
7.66666667,27.4997214,32.0727875,36.8096625,42.5922338
7.70833333,26.9691612,31.2273696,36.0967609,42.809033
7.75,26.5504835,30.9271662,36.3097652,42.5068526
7.79166667,25.9382299,31.1551514,36.0219552,42.6614877
7.83333333,25.9618736,30.265224,35.713443,41.5824205
7.875,24.8229524,29.7931063,35.5289083,40.7924728
7.91666667,24.4185655,28.9526901,34.7562992,41.3476444
7.95833333,23.7642293,28.6026134,34.7876433,40.126277
8,23.4775313,27.8719262,34.0132911,40.1051497
8.04166667,23.4848821,27.7974858,33.543105,39.4032943
8.08333333,23.1982894,27.6433343,33.7862566,38.9547461
8.125,22.9570391,27.0833414,33.0860993,38.7716806
8.16666667,23.0565987,27.3818131,32.9658237,38.3318513
8.20833333,21.9376046,27.088456,32.8204338,37.8163685
8.25,22.3863739,26.9670344,32.4997147,37.4157788
8.29166667,22.3987245,27.4929169,32.6632624,37.2892261
8.33333333,21.7938836,27.0571877,32.609526,37.3542211
8.375,22.2283333,27.3372872,32.9149938,36.8678406
8.41666667,22.0972362,27.1438265,32.7330335,37.0126259
8.45833333,22.4205893,27.9068563,32.9205164,36.651106
8.5,22.6822436,28.1031861,32.9131563,36.1745502
8.54166667,22.9850827,27.9509781,32.5308242,36.5821758
8.58333333,22.6539614,28.3817916,32.6357041,36.5950209
8.625,22.9973668,28.3368706,32.6347588,35.6998943
8.66666667,23.1829337,28.125659,32.6881409,35.3258739
8.70833333,22.5173895,28.2334934,32.5052981,35.4196582
8.75,22.6345461,27.8739077,32.5951655,35.2111408
8.79166667,22.5420787,27.9722974,32.0258071,35.0281778
8.83333333,22.5464728,27.89093,31.8133298,34.3381876
8.875,22.9696986,28.1740215,31.885201,34.0517958
8.91666667,22.7240928,27.9767739,31.4406521,33.7265852
8.95833333,22.9488263,27.8404441,30.7182006,33.9186155
9,22.7757601,27.7176122,30.9115874,32.8113117
9.04166667,23.1431179,27.5804287,30.7311962,32.5470334
9.08333333,23.0753705,27.6087366,30.9572831,32.5397305
9.125,23.1783363,27.7035449,30.235729,31.9844668
9.16666667,23.0840194,27.6593596,29.6991432,32.1844723
9.20833333,23.0432442,27.3769245,29.8912139,31.4887409
9.25,23.5095033,27.106524,29.8462953,31.4179656
9.29166667,23.1790895,27.2634547,29.4537053,31.2023299
9.33333333,23.6711865,27.2203343,29.1683465,31.6739672
9.375,23.7884132,27.129697,29.2337047,31.058809
9.41666667,24.0668511,27.2985963,29.2432354,31.364481
9.45833333,23.6644726,26.7478677,28.8873015,31.4317948
9.5,23.4717241,26.2920232,28.5901219,31.2677937
9.54166667,24.0609354,26.6401105,28.651648,30.6968508
9.58333333,23.8358776,26.8183308,28.5675847,30.9630308
9.625,24.091471,25.7907705,27.9905559,30.5544752
9.66666667,23.3525306,26.279729,28.1265348,31.1531298
9.70833333,23.7366396,25.7266407,27.7210574,30.637485
9.75,23.277551,25.8701457,27.7370844,30.7540925
9.79166667,23.6366519,25.2782964,27.6875601,30.2651223
9.83333333,23.4816042,24.8006317,27.486933,30.4806177
9.875,23.432559,25.244252,27.3576944,30.9317095
9.91666667,23.1386782,25.3561519,27.5113101,31.0595637
9.95833333,23.3622128,24.4922795,27.4453437,30.9510298
10,23.1356987,24.9807674,27.3403205,31.0141871
""",
"""Time,S01,S02,S03,S04
0,22.5996311,31.6953714,41.2593462,46.9591586
0.0416666667,23.4477273,32.0518362,40.0651775,45.4279276
0.0833333333,24.0160596,34.3659408,40.8376342,46.4044114
0.125,24.4169339,34.4500403,40.5316943,45.9492152
0.166666667,25.4426142,34.0145013,40.7438502,45.0361962
0.208333333,24.9675809,34.4605778,40.277717,45.5967535
0.25,25.1719781,33.9564043,40.2508272,46.6292942
0.291666667,26.3739487,34.8202508,40.6425086,45.8797418
0.333333333,25.7314774,35.1817611,40.1465375,45.6920779
0.375,27.78681,34.7651783,39.5685128,45.7325779
0.416666667,27.1882853,34.5082162,39.6989669,45.2845347
0.458333333,27.46733,35.183858,40.503775,44.9414005
0.5,26.4898275,33.3554971,40.1256363,45.1897443
0.541666667,27.7089027,33.9368599,39.8576627,44.6376189
0.583333333,27.6560166,34.0978153,39.4570615,43.6350817
0.625,26.4385091,33.0728171,38.5490128,44.4992039
0.666666667,26.8760875,33.5524028,38.1186568,44.9206827
0.708333333,26.3388925,32.9786957,38.0266255,43.7756577
0.75,25.6682056,32.2705594,37.2730619,42.0598167
0.791666667,25.9718752,31.6227434,36.6584449,42.6570447
0.833333333,24.40255,30.5971261,35.8783752,42.1313142
0.875,24.8082187,30.0650434,35.7085675,42.59024
0.916666667,23.5285759,29.2475445,35.2474759,41.5587688
0.958333333,24.0787248,28.9254555,34.7152698,41.1136432
1,23.0679836,28.9065847,34.3208837,40.9979899
1.04166667,22.4429493,28.0041919,33.5677826,40.3388158
1.08333333,21.5434215,28.486496,33.019047,38.9736003
1.125,21.7083936,26.7684288,32.3209238,39.1590584
1.16666667,21.3082792,26.7637073,32.2561618,37.8411277
1.20833333,20.8994072,25.7876968,31.2354061,37.3145896
1.25,20.1193317,25.901542,31.2601818,36.8276181
1.29166667,19.9703913,24.5822462,30.9327063,36.5075918
1.33333333,19.6891619,25.1310424,31.2837896,36.7101328
1.375,18.9627578,23.3373515,30.6208308,37.2861046
1.41666667,19.4755597,23.9714845,30.9190356,37.0473602
1.45833333,18.5115678,24.4477549,31.1403019,35.1678474
1.5,18.7300063,24.5026775,31.0552884,35.6789445
1.54166667,19.35835,24.2127087,30.1421893,35.1887272
1.58333333,19.5837661,25.4525394,30.59874,35.678731
1.625,19.7088004,25.0798579,31.1726627,36.8402641
1.66666667,19.4999292,25.9870653,31.9336294,37.0079918
1.70833333,19.8146959,25.5182703,31.6718279,36.6947474
1.75,20.4366306,26.553961,31.9341524,36.6131054
1.79166667,21.5505501,26.8197882,33.0975991,37.5289326
1.83333333,21.1753352,27.5730374,33.3908968,37.6043177
1.875,22.6572243,27.0481824,33.7356102,38.0751595
1.91666667,23.4173932,28.430412,34.1090871,38.2435484
1.95833333,25.2651853,30.0603047,35.5182076,39.3147695
2,24.8913773,31.0637583,35.2219906,39.4429007
2.04166667,26.4759837,31.8283257,37.5045809,40.5646693
2.08333333,27.6709846,33.3448486,37.9535459,41.4370743
2.125,28.8034756,33.7667445,38.5959349,41.9695051
2.16666667,29.7356607,35.3648259,39.5840404,43.6032689
2.20833333,30.4442616,36.4033334,41.0753293,45.0040952
2.25,33.1981708,37.3559359,42.1719615,46.608591
2.29166667,33.5933879,39.3848111,43.094018,47.4190137
2.33333333,35.2220245,40.8947066,44.196007,48.2758553
2.375,36.7529733,41.8110331,46.1934736,50.7301884
2.41666667,38.8872907,44.1737298,46.1819287,51.0787588
2.45833333,40.7122349,44.3891889,49.4016301,53.2995443
2.5,41.7409254,46.3070118,50.5789167,55.2429547
2.54166667,43.770671,47.531428,51.6153508,57.4268472
2.58333333,45.5540987,49.5469353,53.2294932,58.5097326
2.625,46.293387,50.7332355,55.172464,60.9014502
2.66666667,49.1220847,53.3821169,57.2501466,63.1140441
2.70833333,51.0297601,53.7045211,58.5922635,64.3708916
2.75,51.6884751,55.6737687,60.4788427,67.1762954
2.79166667,52.6344502,57.0788883,62.1538507,69.0390398
2.83333333,54.5014965,59.0836565,63.8872757,70.1327113
2.875,55.1287672,59.5408814,64.7534242,72.306036
2.91666667,57.0705213,60.7497665,66.4324275,74.4727526
2.95833333,57.211736,62.4859859,67.3472838,76.6672308
3,57.9957058,62.9771661,68.8330608,77.7526428
3.04166667,59.3013748,63.2204928,69.3303971,79.2476625
3.08333333,58.8059392,64.7327634,71.2371869,80.3274818
3.125,58.1660066,64.3617582,72.1262658,81.1678651
3.16666667,58.9822305,64.4267597,71.6781305,82.0863161
3.20833333,57.6896474,64.1645251,72.3572928,83.7184512
3.25,57.666238,64.2812644,73.1692115,83.9697114
3.29166667,56.9340361,63.1575945,73.9858773,83.6787202
3.33333333,56.4581608,62.8868818,72.4313725,84.4919227
3.375,54.3841064,62.7865829,73.7584489,84.1550371
3.41666667,53.8067098,61.5522893,72.3023185,84.1765119
3.45833333,52.5554194,61.7258977,70.8632237,82.8398013
3.5,51.4957587,58.7475427,70.5886933,82.0915136
3.54166667,50.1629609,58.7892143,69.9028778,81.6944364
3.58333333,48.193515,57.6197973,68.9639299,79.9432199
3.625,47.0962994,55.299477,67.9086303,79.2295212
3.66666667,45.2994536,55.2246814,65.7715292,77.8894851
3.70833333,42.8627745,53.8388625,64.5872547,76.5153344
3.75,42.2379284,52.1284414,63.6805873,74.9811084
3.79166667,40.4021735,50.7292428,62.361319,73.729682
3.83333333,39.3789559,49.6309216,61.3772875,72.5204924
3.875,37.6218539,48.4675575,59.9925845,70.8283362
3.91666667,36.4161212,46.6505773,59.1874196,68.8963884
3.95833333,35.1439198,45.7174196,58.2959118,66.2074113
4,34.8545855,44.8077811,56.823678,64.9061472
4.04166667,33.0401233,44.2765753,54.80189,64.3545172
4.08333333,33.4469852,42.9915544,53.799113,62.5416595
4.125,31.1167533,42.5466561,51.9130718,60.601355
4.16666667,30.7308383,41.3225919,51.5736554,59.6622269
4.20833333,30.244074,41.3665647,51.6634909,58.2720244
4.25,29.8547576,40.3739554,50.2921009,56.9938094
4.29166667,29.928392,39.2854535,49.2384339,56.4529268
4.33333333,29.1226809,38.6791225,48.871423,54.3130635
4.375,28.8248029,38.821678,48.2027631,53.4318706
4.41666667,28.4197004,38.0332162,46.9377383,51.9542788
4.45833333,27.5294345,39.4619129,45.3389486,50.8483036
4.5,27.4431404,37.6335307,44.4517005,50.0431136
4.54166667,27.812725,37.7376223,43.9394655,50.1452216
4.58333333,27.2338651,37.7506852,43.9274354,48.6476562
4.625,26.8722646,36.2922874,41.9534221,47.9417181
4.66666667,26.7459349,34.5669335,41.4696756,47.0392948
4.70833333,26.1725621,35.5227056,41.1473303,45.4091231
4.75,25.8675975,34.5405743,39.8691966,44.7152985
4.79166667,25.1105578,34.1031654,39.5463068,44.2389854
4.83333333,24.6903829,33.3423153,38.2246826,43.0550659
4.875,25.1586875,32.4123348,38.0428313,42.3668997
4.91666667,24.4489614,31.6482674,36.3885341,40.9267443
4.95833333,23.5101992,31.6246542,35.4163667,41.0289523
5,23.4126822,30.169671,35.190876,39.798771
5.04166667,22.9322324,30.605352,35.0401816,39.3582162
5.08333333,22.9207893,29.1526291,33.4444397,38.6486356
5.125,21.9089171,29.2924022,32.8458708,37.7037675
5.16666667,22.5207844,26.8626176,32.4441726,36.7973023
5.20833333,22.8812578,27.0957065,31.4226673,36.5722075
5.25,22.4669784,26.1109823,31.2460933,36.5974679
5.29166667,20.9101502,26.6002549,30.2666448,35.7230563
5.33333333,20.9767915,25.8885553,29.6180027,35.4240288
5.375,21.8027773,24.4100469,29.8344116,36.2801198
5.41666667,20.108185,25.2159112,29.4153492,35.8973694
5.45833333,20.5678389,25.0908064,29.5419773,35.999138
5.5,21.118241,25.3425167,29.8083996,34.2039848
5.54166667,20.4269113,25.3948235,29.7080701,35.411839
5.58333333,20.5370364,25.2468581,29.4386862,36.1048635
5.625,21.4230842,24.7981614,29.1948126,35.1943627
5.66666667,20.3552342,25.1210231,29.7326279,35.3988034
5.70833333,20.9667835,25.816188,29.5274193,35.9189295
5.75,21.0436396,25.8141219,30.7586903,36.5633836
5.79166667,22.2378758,25.7284305,30.6522255,36.1685081
5.83333333,21.2000192,25.7136799,31.3336561,36.853161
5.875,21.9998185,26.3174187,32.9384921,36.9734563
5.91666667,22.5492161,26.7916441,32.099771,37.9831724
5.95833333,22.7865718,26.2334888,32.6463052,38.3813341
6,22.9438085,28.4886877,32.9907666,39.2229865
6.04166667,23.0037691,27.8371571,33.8986364,40.0688586
6.08333333,23.593258,27.8073633,34.5731845,39.8765971
6.125,24.0474731,28.9586339,34.615206,41.5038939
6.16666667,24.2765863,29.9227634,36.3203032,41.5855755
6.20833333,23.8312748,30.533112,35.8990688,41.9577359
6.25,24.7040679,31.245872,36.2404531,42.3642656
6.29166667,25.7200221,30.4776964,36.7206665,42.7537198
6.33333333,25.9570023,31.3459376,37.7180762,43.7063358
6.375,26.5051103,33.1288358,39.0383234,43.5750531
6.41666667,26.9359128,33.7512434,39.205928,44.0640313
6.45833333,27.049823,33.0698149,40.8929886,45.3905533
6.5,28.0476536,34.5403233,40.5388038,45.3428134
6.54166667,29.2388484,35.0117289,39.7603604,45.4960066
6.58333333,30.5266016,36.6139081,41.5893825,47.9159522
6.625,31.7930803,37.8187653,43.1851083,48.3060203
6.66666667,32.7154678,38.9330849,43.0600524,48.7599551
6.70833333,33.8225408,39.7851175,44.4456443,50.1173798
6.75,34.5589545,41.3009441,47.3272471,51.8019008
6.79166667,36.9509303,42.4018635,47.5008292,53.068393
6.83333333,38.3996423,44.3361832,49.0013154,54.7385106
6.875,39.6337194,45.2320187,50.5211356,55.8976121
6.91666667,41.6479126,47.1096711,50.5369149,57.8777268
6.95833333,41.9952326,47.964725,53.4490859,58.2448338
7,43.546547,49.0923287,55.3217813,61.9447878
7.04166667,44.7928989,50.0924262,55.6242705,62.2865914
7.08333333,45.471339,51.1236104,56.8927215,64.1504168
7.125,45.9915765,52.0571818,57.5578378,65.5800888
7.16666667,46.6676793,53.3539573,58.367633,66.3076799
7.20833333,46.5815198,52.1498274,59.5778226,67.162316
7.25,45.9627536,52.8686387,59.6494195,67.9079062
7.29166667,45.1332969,52.1275492,59.7884544,69.3648808
7.33333333,44.3609213,50.9719061,58.9438739,68.5902174
7.375,42.5990527,50.6704653,58.5828715,69.036508
7.41666667,41.9283338,49.6906141,57.6715292,69.1769983
7.45833333,40.98608,48.2330995,57.8749524,68.188665
7.5,38.0631005,46.7250437,55.445437,66.8248686
7.54166667,37.1724623,45.7411959,54.9010933,66.2072021
7.58333333,35.1747215,43.9393819,53.5982368,64.8192694
7.625,33.7111335,42.119014,52.4519667,63.5187966
7.66666667,32.74739,41.1246171,50.1483078,61.8735436
7.70833333,31.6484423,39.3673844,48.5803252,61.1211101
7.75,30.3039749,37.2097039,47.8132568,59.7801618
7.79166667,28.9234591,37.4628777,47.0810276,59.30066
7.83333333,28.7643691,36.5324776,46.4818254,58.0103969
7.875,26.7602208,35.5616895,45.4309774,55.8400078
7.91666667,27.0584488,35.0334365,44.910256,55.9091984
7.95833333,26.1311841,34.0874844,45.0240575,54.7447233
8,25.6475898,34.1774549,44.3978604,54.685013
8.04166667,25.3153455,33.5742962,44.0316594,54.4630048
8.08333333,24.7517103,33.0569541,43.8730541,54.3810945
8.125,25.7976011,33.4284864,44.4839545,54.2358777
8.16666667,25.738698,33.0719841,44.2631436,53.1119004
8.20833333,24.7648086,33.879812,44.2996618,52.9224566
8.25,25.346364,33.7189995,43.9046783,53.167436
8.29166667,24.6484716,33.8883641,44.0994983,51.8885593
8.33333333,24.7346004,33.9058065,42.7153462,52.6078954
8.375,24.1180739,33.9476481,44.2949759,51.4165308
8.41666667,24.0595978,33.7324394,44.3456674,51.1759834
8.45833333,23.7643705,33.8270602,43.386672,50.7766021
8.5,24.2705003,33.6885001,44.2158909,51.3526986
8.54166667,23.8972215,34.3399039,44.5329879,50.0720749
8.58333333,23.7529442,34.9475828,43.2752532,50.3376651
8.625,23.4386401,33.9195775,42.8658696,49.3444337
8.66666667,23.3973698,33.883299,42.2082225,48.4827836
8.70833333,23.1162449,33.5224174,42.194579,47.6028395
8.75,22.469954,32.6585372,40.4527412,46.0518268
8.79166667,23.1880423,32.8504166,39.810764,45.6091292
8.83333333,21.7060768,33.0498737,40.1492832,44.9310946
8.875,21.627144,31.5609554,38.7743561,44.0450933
8.91666667,21.880495,31.3638706,38.5826349,42.3429324
8.95833333,22.1940348,30.9123365,37.7028356,42.3223917
9,22.6099719,31.008673,37.1232272,40.9231253
9.04166667,21.9044223,30.0076873,36.3659597,40.361911
9.08333333,21.2803913,29.3342972,36.2536073,39.3204903
9.125,21.1895747,29.385396,34.2457194,38.7388141
9.16666667,21.8872134,28.519213,33.2381649,38.1931694
9.20833333,21.8726054,28.4753569,33.6253282,36.9579708
9.25,21.7395138,28.5703537,31.9698129,36.4107202
9.29166667,21.2669559,28.4704107,32.1962943,35.5292625
9.33333333,21.2727679,27.6647006,31.9211535,35.8434585
9.375,21.0536823,28.1384469,32.0920234,35.6395359
9.41666667,21.301243,27.166453,30.9281305,33.7993986
9.45833333,21.6917348,27.2272542,30.4580548,34.616047
9.5,21.8668285,28.0141662,30.952481,34.709823
9.54166667,22.4564613,26.8905073,29.2791448,34.495506
9.58333333,22.150259,26.4602138,28.9751998,34.3835918
9.625,22.6852953,27.5943129,29.9798678,34.112976
9.66666667,22.5912235,27.4121845,30.9203629,34.5235212
9.70833333,23.561402,28.0555886,31.2588665,34.7864255
9.75,23.590153,27.1502983,30.5094765,35.0085093
9.79166667,22.6038438,27.4622417,29.6118441,35.0713567
9.83333333,24.148546,27.1320181,30.3454036,36.0566347
9.875,24.9288492,27.2361934,31.9342991,36.9024151
9.91666667,24.3079922,27.3005058,31.4392309,37.4059466
9.95833333,24.6807376,29.4167501,32.2915081,37.6294192
10,25.0471239,27.4918423,31.9945116,38.1528091
""",
"""Time,S01,S02,S03,S04
0,21.2925078,24.1196733,26.5687511,28.1603291
0.0416666667,21.3145743,24.131647,26.5121349,28.4547701
0.0833333333,21.6487607,24.6998394,26.6319631,28.7043128
0.125,21.8749771,24.6757217,27.061136,28.5081949
0.166666667,22.1131973,24.8897514,26.9174266,28.4407914
0.208333333,22.4938144,24.9676681,27.0424264,28.714831
0.25,22.5455019,25.2835428,27.1778029,28.7565779
0.291666667,22.8820384,25.413648,27.230716,29.0225309
0.333333333,23.0836842,25.6993427,27.497128,28.9896328
0.375,23.1872842,25.9526616,27.2934895,28.9106594
0.416666667,23.616785,25.6845205,27.7795669,29.073014
0.458333333,23.9549696,25.9990868,27.6250226,29.3359823
0.5,24.3902709,26.1112497,27.8152984,29.3650131
0.541666667,24.1197679,26.427112,27.843537,29.490102
0.583333333,24.7037681,26.4154763,27.8629389,29.7389185
0.625,24.7769358,26.6758804,28.0809536,29.5522809
0.666666667,24.965545,26.3861756,28.0858129,29.9565032
0.708333333,25.0882109,26.8024147,28.330236,29.9574194
0.75,25.3967283,27.2841157,28.1401382,29.9207722
0.791666667,25.2508039,27.1752032,28.2858295,30.040878
0.833333333,25.1527559,26.8265753,28.3335409,30.4154058
0.875,25.783679,27.3535092,28.8429258,30.1162857
0.916666667,25.6352,26.9621973,28.5175621,30.3097633
0.958333333,26.0627706,27.3018219,29.0680366,30.5196153
1,25.9120393,27.4044808,29.1542358,30.6316582
1.04166667,25.8745591,27.6302086,29.3376048,30.8862911
1.08333333,26.283464,27.8482085,29.4312874,31.0877915
1.125,26.0070495,27.743165,29.3801404,31.4500017
1.16666667,26.5091672,27.7423401,29.612672,31.4243445
1.20833333,26.3350422,28.2619241,29.55867,31.6827341
1.25,26.5667494,28.4246204,29.6865141,31.7026529
1.29166667,26.539846,28.2673783,30.00735,31.7447534
1.33333333,27.1728446,28.4462227,30.1947319,31.8894876
1.375,27.0272047,28.8658733,30.2693113,31.940254
1.41666667,27.0761894,28.6463142,30.3600434,32.3864849
1.45833333,27.316353,28.6659613,30.6580792,32.4068871
1.5,27.1868435,28.9679837,30.9293838,32.3970161
1.54166667,27.3662872,29.1716506,31.1353746,32.8725707
1.58333333,27.6791577,29.4633169,31.1784196,32.714361
1.625,27.9007459,29.3653489,31.3103512,32.79913
1.66666667,27.8848861,29.7107363,31.5925243,32.9274894
1.70833333,27.8613169,29.8309273,31.8626746,33.1307948
1.75,28.1652242,29.9286292,31.6477679,33.3750162
1.79166667,28.501543,30.326746,32.2854604,33.296768
1.83333333,28.6860967,30.2794983,32.4212078,33.7874789
1.875,28.8521633,30.5461697,32.4713303,33.9852396
1.91666667,28.9462515,30.6681053,32.4603738,34.0428907
1.95833333,29.223996,30.9737115,32.6292346,33.894339
2,29.0998946,31.2267921,32.9086928,34.1080243
2.04166667,29.0536296,31.1819823,33.1966243,34.7365106
2.08333333,29.7645651,31.3342311,33.3350737,34.7172073
2.125,29.3983042,31.7942133,33.4534636,34.4707072
2.16666667,30.0783846,31.9719111,33.8182201,35.0163276
2.20833333,30.1593169,31.7622871,33.6856621,35.0899169
2.25,30.2241884,31.825201,33.7733611,35.5418813
2.29166667,30.3777444,32.1607266,33.7931303,35.5443949
2.33333333,30.5807574,32.6300596,33.9972406,35.7505147
2.375,30.8463246,32.6486486,34.2559673,35.9642252
2.41666667,30.9992272,32.8330246,34.2030587,36.1931508
2.45833333,31.1515005,32.8914342,34.4724394,36.3121649
2.5,31.1639696,33.1016668,34.5922574,36.6825816
2.54166667,31.4570204,33.3883198,34.8885405,37.1130593
2.58333333,31.6804165,33.0311551,34.9547729,37.1204758
2.625,32.0984452,33.7174345,35.1992392,37.7123463
2.66666667,31.943574,33.7056482,35.3902596,37.8953786
2.70833333,32.198225,33.9163345,35.7011723,38.1826054
2.75,32.3266211,34.1082122,35.8323845,38.4419365
2.79166667,32.8337374,34.2943544,35.8345182,38.4921618
2.83333333,32.9339092,34.4652906,36.1333435,39.1884855
2.875,33.1797913,34.7158447,36.6254895,39.3872257
2.91666667,33.0090458,35.1067657,36.9724431,39.8334172
2.95833333,33.4209323,35.0516007,37.2024871,39.9728383
3,33.5905333,35.4126351,37.3993635,40.2776248
3.04166667,33.708098,35.5695175,37.8987966,40.7348461
3.08333333,33.6984305,35.6943752,37.9861729,41.0193361
3.125,34.0628771,35.7370874,38.4057113,41.3999074
3.16666667,34.2216235,35.7892881,38.3970806,41.4520986
3.20833333,34.0335665,36.1640709,38.6707643,41.8374315
3.25,34.1110901,36.1585313,38.7933636,42.2600839
3.29166667,34.1144176,36.211874,39.0638752,42.5072992
3.33333333,34.1421973,36.3391565,39.113352,42.5695594
3.375,33.9932472,36.3909932,39.3588493,43.1580555
3.41666667,34.0468712,36.3654348,39.4503789,43.1057192
3.45833333,33.668766,36.5077674,39.6414929,43.2283766
3.5,33.9578671,36.5682389,39.445575,43.1113655
3.54166667,33.804507,36.361994,39.5718912,42.9911489
3.58333333,33.771825,36.4263744,39.85151,43.4332025
3.625,33.4263566,36.4658263,39.8615943,43.1914569
3.66666667,33.6599449,36.4541866,40.0049765,43.3121771
3.70833333,33.8798128,36.5819131,39.8954733,43.3551251
3.75,33.5558438,36.3947666,39.7612476,43.709385
3.79166667,33.7535071,36.7532695,39.920521,43.4527721
3.83333333,33.5515265,36.7747226,39.8563729,43.0181789
3.875,33.7353535,36.7671839,40.1028763,43.0962299
3.91666667,33.6516718,36.9223987,40.253196,43.0651075
3.95833333,33.6932811,36.7556756,40.2864822,43.0020183
4,33.8405684,37.2640688,40.4975766,42.8264371
4.04166667,33.9751113,37.13554,40.0088997,42.9588594
4.08333333,33.991891,37.041378,40.3353166,42.872506
4.125,34.23898,37.2640447,40.4180365,42.6135621
4.16666667,33.999148,37.3825168,40.3995441,42.5250989
4.20833333,34.255258,37.7253106,40.3877806,42.4850371
4.25,34.4409342,37.5290379,40.6016088,42.5965623
4.29166667,34.2799493,37.6990024,40.2209962,42.3738683
4.33333333,34.2479729,37.7181789,40.2644447,42.1242516
4.375,34.7318581,37.9087828,40.5299731,42.4117577
4.41666667,34.8827616,37.8961281,40.246909,42.0484992
4.45833333,34.9091156,37.8046511,40.1605484,41.9049344
4.5,35.0135345,38.1386899,40.419288,41.8991881
4.54166667,34.6181354,37.9664859,40.1935502,41.927618
4.58333333,35.3389915,38.3468215,40.2972934,41.7239568
4.625,35.3183837,38.4835312,40.186408,41.6769459
4.66666667,35.4484678,38.2129791,40.0178461,41.3292203
4.70833333,35.5887213,37.9103113,40.1365808,41.4780132
4.75,35.7160476,38.4645391,39.8861032,41.4073009
4.79166667,36.0247948,38.4796073,39.9095673,41.1870684
4.83333333,36.0191469,38.1769916,39.7336687,41.246899
4.875,36.031832,38.0561484,39.6646779,40.8861286
4.91666667,36.1099918,38.1083127,39.4342506,41.1245125
4.95833333,36.256602,38.2045194,39.4832633,40.8937887
5,36.252657,37.9872057,39.5346919,40.8943759
5.04166667,36.0736963,37.9701299,39.3457375,40.7918159
5.08333333,36.3143711,38.1433625,39.3252912,41.0675877
5.125,36.5853223,38.0444241,39.3654293,40.9541864
5.16666667,36.2466157,37.8574583,39.2741633,40.9485607
5.20833333,36.3381408,38.1280849,39.194165,41.0393743
5.25,36.1787494,37.9235487,39.2817915,40.8206797
5.29166667,36.5656491,38.0111774,39.4911486,40.8511623
5.33333333,36.5097131,37.9413119,39.1022979,40.696087
5.375,36.5842809,37.7360308,39.349293,40.8618992
5.41666667,36.4322165,37.9687571,39.1024862,41.1294563
5.45833333,36.4758966,37.9875149,39.354172,40.7681379
5.5,36.3899785,37.7867764,39.3030411,41.1091449
5.54166667,36.2185503,37.9860185,39.5122522,40.8989055
5.58333333,36.5067853,37.8077187,39.4474986,41.3547245
5.625,36.3761774,37.9282183,39.4063436,41.4025373
5.66666667,36.5183783,37.7182164,39.3645342,41.3912252
5.70833333,36.2070743,37.574355,39.6352117,41.4726421
5.75,36.541243,37.7301369,39.6200753,41.625726
5.79166667,36.4351712,37.9903071,39.4394744,41.6039927
5.83333333,36.4924796,37.7755885,39.7249202,41.6592939
5.875,36.4454263,37.8085275,39.5806887,41.9307826
5.91666667,36.3618325,37.5241795,39.9082701,42.0261485
5.95833333,36.5309655,37.9436756,39.8849096,41.6477185
6,36.6550201,38.1364742,40.1044292,42.2365883
6.04166667,36.3491609,38.1289299,40.2410057,42.1086272
6.08333333,36.7944572,38.216924,40.2164681,42.0861906
6.125,36.634281,38.2680751,40.3400852,42.330965
6.16666667,36.7065074,38.4616997,40.7053459,42.6967601
6.20833333,36.5060135,38.4032297,40.7294887,42.5320428
6.25,36.7469916,38.6341921,40.5851499,42.6818794
6.29166667,36.654498,38.601436,40.6555934,42.8878447
6.33333333,36.6768505,38.5713046,40.8491732,43.0930776
6.375,36.6162372,38.7354231,40.6825042,42.919321
6.41666667,36.6574922,38.8549867,40.9346669,42.9392367
6.45833333,36.987602,38.8855437,41.1639695,42.9384724
6.5,36.786392,38.6649801,40.9702332,42.9379324
6.54166667,36.4903099,39.1671573,41.2199548,43.2808803
6.58333333,36.5127212,38.8030103,41.1392498,42.8453694
6.625,36.5202005,38.9047239,41.2699118,42.9420057
6.66666667,36.5451144,38.7288093,41.1340127,43.16196
6.70833333,36.3141464,38.7570309,41.0259862,42.8398629
6.75,36.1944121,38.4850347,41.0733111,42.8950543
6.79166667,36.0453117,38.4626147,40.7185469,42.9586251
6.83333333,35.6949795,38.1717647,40.4974191,42.5285581
6.875,35.7178864,38.3476849,40.5086679,42.6592776
6.91666667,35.4171011,38.1903876,40.0066697,42.65809
6.95833333,35.2369236,37.6184403,40.0900902,42.7915729
7,35.2848238,37.524203,39.9459359,42.6099017
7.04166667,34.8275701,37.2867704,39.7071653,42.3622114
7.08333333,34.8502651,36.8747379,39.0746828,42.195973
7.125,34.7705257,36.8496152,39.1796457,41.976923
7.16666667,34.5530226,36.7618322,39.0571053,42.0448725
7.20833333,34.1865877,36.431348,38.9605291,41.9590949
7.25,34.2618451,36.8769352,38.8053343,41.8133008
7.29166667,34.3086252,36.7128936,38.6801301,41.765319
7.33333333,34.7236912,36.2866932,39.0106636,41.7128182
7.375,34.3624704,36.7458436,38.8845895,42.3236925
7.41666667,34.5142266,36.4175431,38.7573406,41.7784923
7.45833333,34.8559046,36.6400889,39.2314306,42.2915551
7.5,35.0643709,36.8097565,39.1046981,42.3770458
7.54166667,34.9754089,36.9072044,39.5336204,42.7406235
7.58333333,35.6621667,37.4736184,39.675402,42.8001595
7.625,35.767597,37.591946,39.9972515,43.2891888
7.66666667,36.1743082,37.6488059,40.4906254,43.558345
7.70833333,36.2801052,37.9672761,40.6827549,43.9945392
7.75,36.4553986,38.2440224,40.947293,44.2665341
7.79166667,36.648298,38.4692195,41.5647637,44.7628575
7.83333333,36.8127028,39.0169794,41.77309,45.0838071
7.875,36.9260452,39.341179,42.1653876,45.2368753
7.91666667,37.304925,39.5947934,42.3237472,45.5913591
7.95833333,37.4263204,39.8314561,42.7933714,46.0766159
8,37.9799262,40.1316537,42.845887,46.1691206
8.04166667,37.6069973,40.2425037,43.4226579,46.5119934
8.08333333,37.8806103,40.3871737,43.4071399,46.7595514
8.125,38.0134645,40.4334506,43.646456,46.5814532
8.16666667,37.9264341,40.6113729,43.9014986,46.6137633
8.20833333,38.0198966,40.8552413,43.9987295,46.9015341
8.25,38.0829209,40.6419113,43.9470806,46.7752478
8.29166667,37.9473182,41.1595156,44.2852648,46.764491
8.33333333,38.4420862,41.1640367,44.4184917,46.979085
8.375,38.0650557,41.3461798,44.4517769,46.7441124
8.41666667,38.1803837,41.186404,44.5947337,46.8366832
8.45833333,38.1356799,41.1651579,44.2463366,47.1135001
8.5,38.3484097,41.5220081,44.776783,46.8700316
8.54166667,38.1517383,41.5044561,44.4035407,46.8095433
8.58333333,38.2696947,41.4303677,44.4635169,46.2096535
8.625,38.4204362,41.7508012,44.6334265,46.437426
8.66666667,38.5195161,41.8014949,44.6805385,46.2126128
8.70833333,38.6936434,41.9657182,44.4039582,45.9532667
8.75,38.4276781,41.7999891,44.2687874,45.7632299
8.79166667,38.8904689,41.9255251,44.23262,45.8773707
8.83333333,38.7890465,41.9749358,44.1639019,45.5214218
8.875,38.8214173,41.7207915,44.1037749,45.5813853
8.91666667,38.9026177,41.7672903,43.9838926,45.3801127
8.95833333,38.9466415,42.0460277,43.7422118,45.1413491
9,39.0168893,41.7539925,43.8020531,44.662233
9.04166667,39.1184844,41.8979324,43.5143267,45.0937918
9.08333333,38.9662364,41.807712,43.8346767,44.9125563
9.125,38.9546789,41.5610805,43.201902,44.8001018
9.16666667,39.2825846,41.754725,43.2415135,44.6803604
9.20833333,39.4688453,41.6356638,43.0661146,44.6880828
9.25,39.301745,41.5270064,42.9021184,44.21344
9.29166667,39.4926066,41.6585651,43.1143516,44.1973676
9.33333333,39.3719209,41.62807,42.8360485,44.2371823
9.375,39.4673247,41.5817783,42.9113833,44.0166849
9.41666667,39.3810593,41.4463434,42.5050925,43.8610746
9.45833333,39.4671941,41.2269094,42.4937161,43.8563974
9.5,39.5199746,41.1982307,42.4436754,43.8857527
9.54166667,39.5136334,41.3291221,42.4273469,43.9616374
9.58333333,39.326397,41.1456936,42.3088917,43.8504528
9.625,39.6876538,41.0583795,42.4521281,43.8817005
9.66666667,39.8471039,40.9438468,42.1493493,43.6294485
9.70833333,39.7395301,40.9363072,42.226149,43.697254
9.75,39.4038628,40.9249984,41.8627248,43.8398589
9.79166667,39.510062,41.1060667,41.9159709,43.759062
9.83333333,39.3837135,40.7402162,41.9070919,43.9052507
9.875,39.5028993,40.7898401,41.9800069,43.9249572
9.91666667,39.4988304,40.9709071,42.1533779,43.8783444
9.95833333,39.6100517,40.7176733,41.9915876,43.8980443
10,39.4873983,40.4423827,42.2785277,44.1467109
""",
"""Time,S01,S02,S03,S04
0,0.503862798,0.936432374,1.2610821,1.53070283
0.0416666667,0.599291899,0.996777159,1.31353221,1.58353088
0.0833333333,0.651584736,1.01955047,1.360092,1.64812126
0.125,0.689994455,1.04786829,1.40394184,1.61755339
0.166666667,0.713912678,1.12097176,1.40143699,1.65067351
0.208333333,0.757286693,1.10827992,1.41722049,1.66428709
0.25,0.764711582,1.14036552,1.42867216,1.67675041
0.291666667,0.764464381,1.16111274,1.38977864,1.64016857
0.333333333,0.775179661,1.13833214,1.40787288,1.58554902
0.375,0.762594839,1.10785067,1.36049094,1.57340154
0.416666667,0.784367695,1.08068189,1.28968862,1.49100217
0.458333333,0.757958356,1.05570711,1.27859097,1.46094308
0.5,0.717531414,1.02137702,1.2220192,1.40320524
0.541666667,0.729242623,1.00094271,1.18507026,1.36667298
0.583333333,0.719574592,0.950167084,1.11848279,1.27714443
0.625,0.685423801,0.901850671,1.02908816,1.19629556
0.666666667,0.660776757,0.853878895,0.96728671,1.12435319
0.708333333,0.658350582,0.786601778,0.924777569,1.0583313
0.75,0.645510788,0.775252058,0.853632972,0.972886574
0.791666667,0.595642739,0.725361766,0.813863143,0.902720684
0.833333333,0.57221133,0.682116219,0.752289058,0.820076361
0.875,0.565470949,0.63162251,0.692334798,0.786278895
0.916666667,0.55355462,0.61859823,0.639475631,0.738965833
0.958333333,0.536396578,0.553041762,0.617786572,0.65453897
1,0.503392528,0.537370204,0.570451477,0.611108325
1.04166667,0.499378101,0.534455136,0.550423747,0.590371253
1.08333333,0.477890515,0.500063678,0.514731346,0.523628985
1.125,0.486484042,0.472439877,0.501496655,0.517984198
1.16666667,0.462089344,0.448018417,0.466450964,0.510217219
1.20833333,0.457186152,0.430625747,0.450715749,0.465147481
1.25,0.417697206,0.40889227,0.417125567,0.475791682
1.29166667,0.414269585,0.37888314,0.458090611,0.447820117
1.33333333,0.359249219,0.370162569,0.412814509,0.455317559
1.375,0.348835041,0.360463378,0.370412514,0.433998054
1.41666667,0.309192879,0.336639501,0.384085984,0.424461156
1.45833333,0.286491399,0.283237987,0.38758232,0.451959856
1.5,0.230311789,0.274969652,0.369384015,0.427441105
1.54166667,0.198376607,0.255768562,0.337641694,0.429524258
1.58333333,0.132301574,0.239279199,0.330667873,0.435227002
1.625,0.0952223113,0.197371792,0.321914279,0.438826551
1.66666667,0.062281812,0.142036391,0.297348468,0.43561366
1.70833333,0.016108191,0.1605376,0.276788044,0.435177936
1.75,-0.0398456304,0.096882352,0.292244338,0.409310954
1.79166667,-0.102656506,0.070106395,0.279658367,0.434409126
1.83333333,-0.172546462,0.0248455288,0.251283559,0.403890115
1.875,-0.198853308,0.00143950235,0.221651194,0.419852598
1.91666667,-0.237199782,-0.0329688479,0.218635839,0.413593982
1.95833333,-0.301004639,-0.055972219,0.181631407,0.400274893
2,-0.323368835,-0.0680746801,0.167784201,0.438738134
2.04166667,-0.319499061,-0.079707587,0.192099467,0.419270982
2.08333333,-0.348069778,-0.0763132623,0.156760953,0.418216183
2.125,-0.360611031,-0.106277799,0.153883702,0.443975122
2.16666667,-0.378686618,-0.0835230268,0.189935769,0.470079134
2.20833333,-0.358520204,-0.0689689552,0.18739633,0.461513325
2.25,-0.361948695,-0.0877793813,0.174118236,0.474116542
2.29166667,-0.314135083,-0.0421086075,0.222697478,0.517518689
2.33333333,-0.287024682,-0.00666286283,0.272408781,0.558109252
2.375,-0.228991241,0.0566688575,0.308437395,0.584695284
2.41666667,-0.168602489,0.118329315,0.367391124,0.625538204
2.45833333,-0.0521358252,0.194667411,0.424443727,0.717775853
2.5,-0.00339014082,0.238691571,0.492929946,0.796541663
2.54166667,0.115930762,0.341661007,0.611587687,0.8577837
2.58333333,0.230826879,0.457990018,0.664957598,0.960720473
2.625,0.336752803,0.578024018,0.784960657,1.05338255
2.66666667,0.451742216,0.64634948,0.873888553,1.14139529
2.70833333,0.562541716,0.805433023,1.00468104,1.24852531
2.75,0.692651839,0.898954929,1.09820486,1.35791222
2.79166667,0.804158537,1.00225156,1.18748977,1.44613215
2.83333333,0.93434849,1.11088756,1.32551819,1.5785552
2.875,1.05051629,1.24541134,1.43012163,1.65924091
2.91666667,1.12970785,1.29622364,1.48813907,1.7543066
2.95833333,1.22014384,1.4179887,1.61246403,1.85781348
3,1.25574846,1.4906693,1.69480916,1.91399801
3.04166667,1.31566977,1.49537915,1.68828497,1.9742274
3.08333333,1.34476901,1.56186493,1.75811783,2.03062636
3.125,1.35643809,1.55401415,1.79537201,2.06647542
3.16666667,1.3311014,1.56387502,1.798244,2.05022522
3.20833333,1.32602781,1.5139238,1.79328502,2.0719371
3.25,1.29038942,1.49160676,1.7403762,2.04693594
3.29166667,1.20899926,1.40588155,1.700045,1.98461438
3.33333333,1.16309434,1.37089304,1.64230696,1.92170901
3.375,1.08173582,1.31748733,1.58768478,1.84088036
3.41666667,0.989332804,1.20019955,1.4768632,1.77647876
3.45833333,0.946356546,1.13814346,1.39121797,1.68273907
3.5,0.822106864,1.0263027,1.29090414,1.55872892
3.54166667,0.762770406,0.952984037,1.1971291,1.44084112
3.58333333,0.642540539,0.85437118,1.09396414,1.33424843
3.625,0.554273528,0.759992963,0.99850396,1.26188571
3.66666667,0.477823622,0.687974735,0.886884454,1.13509895
3.70833333,0.387203335,0.571096927,0.808824727,1.04378975
3.75,0.296080454,0.482261746,0.715052735,0.90497133
3.79166667,0.24690883,0.413006403,0.646843262,0.841444232
3.83333333,0.144368892,0.32065967,0.543253002,0.724133227
3.875,0.0997934348,0.253972943,0.47400458,0.672711009
3.91666667,0.0317544157,0.213182579,0.410779753,0.570990265
3.95833333,-0.0326341883,0.157632392,0.337167964,0.507048664
4,-0.0955749014,0.0986981719,0.301176995,0.443688428
4.04166667,-0.122516401,0.0585077818,0.255124058,0.374037739
4.08333333,-0.16136252,0.0554459165,0.212830022,0.378628604
4.125,-0.190491395,0.00116538274,0.188067181,0.354111248
4.16666667,-0.161324718,-0.00744237343,0.189973922,0.28418185
4.20833333,-0.1849047,0.0116423357,0.143525466,0.298909351
4.25,-0.183378666,-0.00158630003,0.167888059,0.283015686
4.29166667,-0.195738815,0.00823416889,0.178590113,0.289621741
4.33333333,-0.160939509,0.0428056353,0.195777003,0.331334014
4.375,-0.17394853,0.0516268559,0.240322174,0.358641802
4.41666667,-0.140920323,0.088051945,0.24761672,0.396396174
4.45833333,-0.116039935,0.107173653,0.287037803,0.411546668
4.5,-0.0898993781,0.113281453,0.353489244,0.447469431
4.54166667,-0.0725822141,0.175830689,0.357369855,0.515843249
4.58333333,-0.0654636303,0.2097234,0.40880771,0.573005153
4.625,0.00562271154,0.258874126,0.45856908,0.619976875
4.66666667,-0.0134344818,0.264389613,0.48727487,0.682039279
4.70833333,0.0113131175,0.320909609,0.535178727,0.710410703
4.75,0.0441548912,0.340268797,0.581213946,0.786607363
4.79166667,0.0714648428,0.371825983,0.599032297,0.821309575
4.83333333,0.0873764096,0.384992203,0.62796938,0.858394142
4.875,0.0836731811,0.434076295,0.647327737,0.917489953
4.91666667,0.104846333,0.401589679,0.675973826,0.923150934
4.95833333,0.104897295,0.454888689,0.688730939,0.968823262
5,0.131716154,0.443707342,0.694368107,0.977135637
5.04166667,0.147582444,0.465038112,0.734297689,1.00314115
5.08333333,0.133291526,0.468276615,0.733692889,1.00409811
5.125,0.159803654,0.450033545,0.747273335,1.02790203
5.16666667,0.196128009,0.487823799,0.75172304,1.02719543
5.20833333,0.20670819,0.512788755,0.771492012,1.03061743
5.25,0.214510305,0.511680073,0.760421521,1.06765352
5.29166667,0.25537368,0.49943128,0.752579384,1.04626252
5.33333333,0.262987837,0.532970156,0.770273322,1.02189482
5.375,0.288533585,0.531955314,0.78058597,1.02657437
5.41666667,0.309170059,0.554865113,0.794152988,1.06161401
5.45833333,0.363633219,0.572801524,0.77933133,1.01401016
5.5,0.367506744,0.618895488,0.799553854,1.01678106
5.54166667,0.422549407,0.599677062,0.806373942,1.0371071
5.58333333,0.476787527,0.667999008,0.839061711,1.01832449
5.625,0.519418742,0.683682379,0.85747948,1.05811036
5.66666667,0.562426364,0.717857778,0.895447152,1.06936265
5.70833333,0.612310029,0.756465008,0.915268925,1.08111259
5.75,0.679847583,0.778266136,0.930039741,1.0573339
5.79166667,0.699617452,0.817351914,0.95458978,1.05822096
5.83333333,0.760609107,0.861777253,0.995406133,1.07532012
5.875,0.795478837,0.880121735,0.985336806,1.09435959
5.91666667,0.848541726,0.933130718,1.02289465,1.09353653
5.95833333,0.820832022,0.926281852,1.01798567,1.1019221
6,0.880700106,0.95373852,1.06186157,1.09750766
6.04166667,0.895418951,0.988836257,1.06078742,1.12561828
6.08333333,0.886329315,0.970250036,1.08660899,1.10525661
6.125,0.900362601,0.969359075,1.0445611,1.07997972
6.16666667,0.867080966,0.964338123,1.03574036,1.06442968
6.20833333,0.885356191,0.940671541,1.02255896,1.0501066
6.25,0.86399383,0.904233319,0.986833046,1.03239224
6.29166667,0.796375896,0.882653982,0.947696525,1.01293288
6.33333333,0.76188618,0.84902315,0.900436409,0.979991124
6.375,0.709134519,0.805736787,0.887195514,0.938016973
6.41666667,0.629070215,0.717032107,0.815112437,0.882148616
6.45833333,0.557208716,0.683336395,0.76061473,0.842669218
6.5,0.475052635,0.603341842,0.680664495,0.775068708
6.54166667,0.389021568,0.502578861,0.591090052,0.735429486
6.58333333,0.294580736,0.436188242,0.518286141,0.685312188
6.625,0.208646764,0.361408172,0.456167102,0.600390563
6.66666667,0.109148351,0.283950694,0.378852707,0.530230918
6.70833333,0.0527179163,0.173730754,0.31533937,0.463162072
6.75,-0.0045364311,0.0960936657,0.254075459,0.416857693
6.79166667,-0.0949765641,0.0185999694,0.172416813,0.366517875
6.83333333,-0.192014385,-0.0242788387,0.0897476001,0.310227447
6.875,-0.251589627,-0.0772340585,0.0720504745,0.278646614
6.91666667,-0.316746747,-0.158646322,0.0307875855,0.23191873
6.95833333,-0.4010698,-0.212917809,-0.0464740595,0.203445596
7,-0.408832649,-0.226695296,-0.0605484655,0.148152021
7.04166667,-0.431946896,-0.250381122,-0.0657876165,0.171621411
7.08333333,-0.431891782,-0.250632301,-0.0787706842,0.181352934
7.125,-0.460975478,-0.277698638,-0.073034081,0.202711309
7.16666667,-0.432716824,-0.26065825,-0.0597420246,0.227470539
7.20833333,-0.420427489,-0.247392763,-0.0329030876,0.260225972
7.25,-0.408108728,-0.217934201,0.027603567,0.312596656
7.29166667,-0.351040466,-0.164967774,0.0467296209,0.405263031
7.33333333,-0.308865522,-0.088490696,0.120946072,0.455225581
7.375,-0.247988489,-0.0374210495,0.185725277,0.520381497
7.41666667,-0.192964017,0.0367232359,0.263694039,0.632758317
7.45833333,-0.149679184,0.089219682,0.3598496,0.736033911
7.5,-0.0500151714,0.171070975,0.45156972,0.834339102
7.54166667,-0.00208470089,0.263503342,0.554169618,0.911850965
7.58333333,0.101805153,0.350739387,0.640755317,1.01750298
7.625,0.141843746,0.463714822,0.745266603,1.1102236
7.66666667,0.241817093,0.52406387,0.851395582,1.21198968
7.70833333,0.303309417,0.588345242,0.928620555,1.31611617
7.75,0.378810277,0.703962052,1.02236217,1.43248279
7.79166667,0.442855781,0.748453821,1.11444159,1.51765656
7.83333333,0.504214855,0.812697284,1.19037939,1.58667971
7.875,0.547569246,0.87001184,1.26453445,1.62658133
7.91666667,0.627312876,0.930989479,1.31104879,1.69359735
7.95833333,0.634518679,0.976355236,1.35706735,1.75439772
8,0.670117905,1.0034788,1.41183547,1.78441636
8.04166667,0.688835826,1.03475515,1.4532705,1.80777568
8.08333333,0.692549402,1.0621604,1.45075272,1.80812166
8.125,0.695521128,1.08401927,1.4570864,1.8207979
8.16666667,0.697566663,1.06663432,1.45499915,1.79998339
8.20833333,0.705987314,1.08290394,1.44386641,1.76032668
8.25,0.717392945,1.06156892,1.41151383,1.7112629
8.29166667,0.669560786,1.06288621,1.3934872,1.69031784
8.33333333,0.670863252,1.02875037,1.38871268,1.63403064
8.375,0.665222871,0.996493956,1.3427624,1.57317011
8.41666667,0.655361521,0.940527724,1.30206965,1.49737142
8.45833333,0.615822405,0.927412044,1.2427438,1.42738228
8.5,0.61946768,0.880229223,1.1536033,1.35375595
8.54166667,0.589217762,0.849186189,1.10661826,1.26961273
8.58333333,0.566620698,0.83524379,1.06366859,1.2169889
8.625,0.520353576,0.802948721,0.978075959,1.09231638
8.66666667,0.530205426,0.770196295,0.952597242,1.03211896
8.70833333,0.52289278,0.73945371,0.910159187,0.956894366
8.75,0.495476086,0.694661268,0.838345444,0.878709813
8.79166667,0.495024704,0.679674706,0.782390587,0.826725037
8.83333333,0.517698889,0.682935683,0.747328985,0.752242504
8.875,0.498742513,0.651134516,0.709860777,0.715087742
8.91666667,0.485426358,0.611116415,0.679899824,0.649198805
8.95833333,0.490390996,0.608216582,0.669543385,0.626402496
9,0.485372244,0.5650386,0.611135173,0.576738556
9.04166667,0.481861396,0.554637246,0.580124686,0.51925152
9.08333333,0.458946597,0.562621906,0.552506438,0.495860507
9.125,0.432907906,0.53203421,0.52033051,0.491113963
9.16666667,0.43392468,0.527545609,0.5129712,0.483917343
9.20833333,0.407961056,0.495443799,0.490458522,0.467665157
9.25,0.390269576,0.464895739,0.438948558,0.447253523
9.29166667,0.343203849,0.40855293,0.442955002,0.435806663
9.33333333,0.333345914,0.392607046,0.414829589,0.432881524
9.375,0.289595883,0.365232902,0.390115376,0.410942144
9.41666667,0.250712511,0.349200581,0.365688946,0.399361037
9.45833333,0.211766887,0.294896179,0.349038729,0.414813879
9.5,0.155172622,0.224646202,0.292738278,0.42861761
9.54166667,0.0941733808,0.204245357,0.299298024,0.38219579
9.58333333,0.0588340102,0.156856814,0.266283475,0.388571966
9.625,0.00400544591,0.107807382,0.215628614,0.38566426
9.66666667,-0.0409215538,0.0670066378,0.203095294,0.382371323
9.70833333,-0.133862688,0.0445918448,0.163896803,0.375280043
9.75,-0.163098437,0.0147096199,0.167469987,0.386055204
9.79166667,-0.214543455,-0.0440974488,0.116344103,0.365842413
9.83333333,-0.240333056,-0.0876643702,0.120784944,0.369400893
9.875,-0.316776739,-0.121961993,0.0805913747,0.351256026
9.91666667,-0.310626151,-0.144959087,0.0827669547,0.385542649
9.95833333,-0.371135752,-0.166426052,0.0636144756,0.371842363
10,-0.350456672,-0.160541819,0.058254052,0.398921429
""",
"""Time,S01,S02,S03,S04
0,2.25210625,3.0234698,3.66755697,4.11708468
0.0416666667,2.20832073,3.12540431,3.57256142,4.06247116
0.0833333333,2.17502749,2.98936798,3.62483567,3.97041041
0.125,2.29411536,3.02951028,3.62419289,4.0503077
0.166666667,2.36713773,2.98902738,3.63019931,4.02950732
0.208333333,2.27400383,2.99767559,3.57532862,3.95406497
0.25,2.2686037,3.05822179,3.53470152,3.9024945
0.291666667,2.31328009,3.04782694,3.39124237,3.90308092
0.333333333,2.33670842,3.00167643,3.40932755,3.79205847
0.375,2.33570706,2.99218737,3.38864757,3.8599272
0.416666667,2.34725139,2.86365858,3.38124176,3.81906632
0.458333333,2.35023841,2.91461708,3.32335459,3.81787075
0.5,2.3579635,2.84515231,3.30075154,3.79585321
0.541666667,2.32562374,2.90242004,3.3055622,3.68749141
0.583333333,2.41183413,2.92192537,3.28594929,3.69310888
0.625,2.39075848,2.86956309,3.24173601,3.67289308
0.666666667,2.37419904,2.79234468,3.21459387,3.65637413
0.708333333,2.30892914,2.78830956,3.20536629,3.59195463
0.75,2.33798374,2.74686784,3.2166781,3.64301867
0.791666667,2.36840062,2.75224051,3.19751992,3.65574003
0.833333333,2.2437296,2.77004023,3.1328821,3.60712815
0.875,2.32696299,2.73103053,3.08569419,3.60153885
0.916666667,2.30337611,2.67614987,3.08219972,3.55297709
0.958333333,2.29583559,2.70853849,3.00550636,3.59010602
1,2.30234789,2.68731605,3.02839287,3.46130549
1.04166667,2.2594645,2.58590554,3.09516363,3.49980067
1.08333333,2.27439502,2.64946395,3.03645281,3.48727648
1.125,2.20788327,2.6365781,3.01350533,3.44568415
1.16666667,2.29486678,2.60413637,3.01929025,3.51586555
1.20833333,2.24996334,2.51862294,3.02237178,3.47394395
1.25,2.2253755,2.5443549,3.03904925,3.44670471
1.29166667,2.18798488,2.54812,3.00113365,3.4424464
1.33333333,2.20223452,2.59774952,3.04468082,3.4643937
1.375,2.15007569,2.55909016,2.98447577,3.47105679
1.41666667,2.13582731,2.5764547,3.09028895,3.46059396
1.45833333,2.16043905,2.61850366,3.05078578,3.49659626
1.5,2.09747797,2.56929733,3.01625303,3.43432556
1.54166667,2.13311925,2.53543178,2.98941698,3.46472785
1.58333333,2.15228,2.59667704,3.03993114,3.4725039
1.625,2.10155937,2.55702487,3.07569924,3.50795417
1.66666667,2.15432312,2.60825413,3.06939033,3.49855544
1.70833333,2.12764188,2.6088749,3.08299716,3.48846435
1.75,2.13265449,2.62106992,3.04524444,3.46199567
1.79166667,2.16334364,2.62486469,3.07314195,3.49334203
1.83333333,2.12215531,2.64444725,3.07338784,3.49660839
1.875,2.2136148,2.61937369,3.0989687,3.42832497
1.91666667,2.19373321,2.68681394,3.12250305,3.49317046
1.95833333,2.14861535,2.60442377,3.07387856,3.50592333
2,2.16264426,2.71094939,3.08763443,3.49525005
2.04166667,2.18498531,2.62709352,3.1351367,3.49518973
2.08333333,2.16002368,2.70116936,3.12748795,3.5588335
2.125,2.20730279,2.70779802,3.10254802,3.55120323
2.16666667,2.22133649,2.70161381,3.16284037,3.55743995
2.20833333,2.25797857,2.73167967,3.14043045,3.46442289
2.25,2.23921837,2.72619381,3.13460417,3.57630507
2.29166667,2.29626685,2.7249752,3.1516738,3.54815442
2.33333333,2.25479094,2.69684902,3.13397861,3.51797468
2.375,2.21465406,2.76037092,3.15149186,3.57818065
2.41666667,2.31196743,2.73266944,3.21053941,3.66910885
2.45833333,2.28766453,2.75402349,3.15570859,3.64823193
2.5,2.28262633,2.76403596,3.13043737,3.65124562
2.54166667,2.38015904,2.77746088,3.2201321,3.68572442
2.58333333,2.31670385,2.73353647,3.24316499,3.73058979
2.625,2.73615227,2.83522273,3.21988566,3.7739429
2.66666667,3.37449597,3.23828574,3.20832159,3.77614142
2.70833333,4.04102922,3.87679482,3.74688026,3.79864481
2.75,4.58709011,4.49124966,4.40368222,4.41819145
2.79166667,5.01752637,5.09146947,5.05163737,5.1976401
2.83333333,5.31001536,5.51723086,5.60239673,5.80196844
2.875,5.46166865,5.77215873,6.06989711,6.40450988
2.91666667,5.50459912,5.94534774,6.28096788,6.83517094
2.95833333,5.36969183,5.91294447,6.40060585,7.1003796
3,5.12129588,5.72330865,6.42181706,7.1645779
3.04166667,4.84323934,5.48885679,6.31917138,7.20233138
3.08333333,4.3059306,5.02127123,6.01874934,7.06983343
3.125,3.72472593,4.62225075,5.6022193,6.65219417
3.16666667,3.12935289,4.06623477,5.02536053,6.28769042
3.20833333,2.51961822,3.43736895,4.41793094,5.73291415
3.25,1.95910396,2.85515298,3.89624604,5.16018965
3.29166667,1.42764583,2.20550133,3.21669205,4.50288249
3.33333333,0.83144103,1.68848102,2.60328612,3.85775775
3.375,0.334753976,1.10690656,2.06352914,3.37431393
3.41666667,-0.0837174141,0.653253212,1.65185982,2.7169252
3.45833333,-0.360892554,0.318441583,1.22296319,2.279666
3.5,-0.476217873,0.150417915,0.989493712,1.921821
3.54166667,-0.53616705,0.0513716593,0.786199273,1.76202872
3.58333333,-0.430905626,0.031278961,0.819088105,1.63051361
3.625,-0.269578351,0.235428262,0.948964392,1.71168564
3.66666667,-0.00839650571,0.545462638,1.23063885,1.80086031
3.70833333,0.425142872,0.89682986,1.57120026,2.14422081
3.75,0.791668327,1.33880746,1.97855024,2.58376541
3.79166667,1.26920723,1.86589328,2.45928923,2.99106689
3.83333333,1.80298739,2.45112706,3.0459851,3.59275622
3.875,2.41986545,2.97929019,3.59207883,4.12879011
3.91666667,2.83981176,3.49500374,4.1628773,4.65352644
3.95833333,3.37409397,3.9669483,4.73129068,5.2290784
4,3.77518225,4.43762924,5.15250553,5.74019913
4.04166667,4.10087325,4.78328135,5.55961393,6.16011584
4.08333333,4.30866039,5.12265873,5.83496477,6.40669648
4.125,4.44128735,5.31006998,6.02039601,6.54799558
4.16666667,4.59017239,5.40260704,6.09139036,6.65711641
4.20833333,4.46648194,5.23949924,6.03191461,6.52877775
4.25,4.30352547,5.09258005,5.87713632,6.39030373
4.29166667,4.05832425,4.89293026,5.59616189,6.0674096
4.33333333,3.70469794,4.50731784,5.21335058,5.75606347
4.375,3.3805851,4.11353298,4.75505491,5.21566068
4.41666667,3.00360283,3.70614817,4.31323036,4.71119458
4.45833333,2.507416,3.24851162,3.76928986,4.25842305
4.5,2.10143684,2.76702894,3.2974366,3.64655481
4.54166667,1.63158361,2.31771354,2.81207174,3.19813456
4.58333333,1.19775893,1.94851031,2.30318179,2.6892202
4.625,0.870365607,1.51012126,1.93530145,2.2635198
4.66666667,0.631471248,1.21271098,1.62804818,1.95229187
4.70833333,0.412488848,0.977480795,1.37912185,1.65864616
4.75,0.271611041,0.927063238,1.23609755,1.50858056
4.79166667,0.280626356,0.793812836,1.22615976,1.54406709
4.83333333,0.285887519,0.89533978,1.35833366,1.61771663
4.875,0.420358486,1.07812496,1.42857477,1.82437053
4.91666667,0.645809372,1.28280859,1.68439841,2.17207198
4.95833333,1.00272138,1.63046849,2.06562146,2.5146798
5,1.33247364,1.97613124,2.42522329,2.85428566
5.04166667,1.63250913,2.32254406,2.78045745,3.22557185
5.08333333,2.04403624,2.7013101,3.08704527,3.68360164
5.125,2.49918789,3.09588393,3.61711779,4.10301618
5.16666667,2.81295098,3.42097628,3.894857,4.43692919
5.20833333,3.15125934,3.71774733,4.23990438,4.70327954
5.25,3.47034072,4.11114007,4.51853958,5.06431861
5.29166667,3.68314049,4.19015121,4.72521808,5.17534735
5.33333333,3.92471945,4.42640701,4.80190719,5.21654832
5.375,4.00745269,4.4503812,4.81330317,5.26710382
5.41666667,4.06099655,4.47173966,4.80074007,5.1140912
5.45833333,3.95634439,4.26299974,4.63817602,4.95984066
5.5,3.88858079,4.15988383,4.39910097,4.7305105
5.54166667,3.69461768,3.84293376,4.05563367,4.39035888
5.58333333,3.42692235,3.53213863,3.70669398,4.08501577
5.625,3.19672691,3.26062835,3.42806467,3.69443537
5.66666667,2.82279245,2.98244222,3.02477151,3.21821384
5.70833333,2.53098855,2.55964598,2.64084552,2.88215624
5.75,2.11688058,2.18766117,2.3387286,2.5953597
5.79166667,1.71520927,1.86187847,2.04048524,2.30147767
5.83333333,1.42559618,1.51693527,1.835083,2.15683503
5.875,1.21959215,1.3345804,1.63643421,1.94041777
5.91666667,0.932646665,1.16628449,1.4284642,1.89566358
5.95833333,0.793334354,1.04145879,1.4890279,1.86340634
6,0.665471851,0.974225429,1.46000741,1.98709178
6.04166667,0.573436401,0.997576196,1.54623721,2.20673147
6.08333333,0.593794689,1.12713825,1.73228121,2.43798322
6.125,0.71442184,1.34555585,1.96812771,2.65958105
6.16666667,0.854315417,1.49045064,2.25004934,2.90678281
6.20833333,1.13635344,1.75493523,2.59691659,3.3536335
6.25,1.34738142,2.09767554,2.88380269,3.76392134
6.29166667,1.61854051,2.48164742,3.25848121,4.05246837
6.33333333,1.94580477,2.71986089,3.61270284,4.31321371
6.375,2.22334476,3.1259524,3.91953219,4.64169142
6.41666667,2.57690818,3.39842471,4.18962359,4.87154175
6.45833333,2.84338701,3.68852023,4.3607031,5.00123614
6.5,3.13744451,3.88453007,4.57197955,5.11283244
6.54166667,3.36720517,4.10940056,4.60861349,5.13010057
6.58333333,3.5693783,4.16772365,4.7667236,5.13545662
6.625,3.64474085,4.29333261,4.66830185,5.05239073
6.66666667,3.72825434,4.24915802,4.56470305,4.9162933
6.70833333,3.74127398,4.19675629,4.50837543,4.70957877
6.75,3.76343986,4.03897096,4.29124537,4.44374474
6.79166667,3.60823278,3.88421307,4.05887584,4.16969669
6.83333333,3.53997834,3.66119344,3.87570654,3.92732807
6.875,3.32278623,3.5084447,3.63027901,3.68217057
6.91666667,3.19288954,3.33252431,3.30123804,3.52254123
6.95833333,2.93639369,3.03069911,3.09638812,3.32749825
7,2.76611412,2.8193224,2.95798995,3.22394417
7.04166667,2.44769019,2.56774376,2.77107947,3.12992741
7.08333333,2.33192442,2.47524404,2.69055615,3.09195171
7.125,2.17174592,2.25875871,2.6456541,3.16561292
7.16666667,1.90974289,2.21408258,2.62925569,3.32477075
7.20833333,1.87160005,2.17147063,2.67314598,3.43068388
7.25,1.81945416,2.20792349,2.79615377,3.58807338
7.29166667,1.72874901,2.2677283,2.91521807,3.9261583
7.33333333,1.75474779,2.32410548,3.10675593,4.15273932
7.375,1.74132967,2.47169933,3.31120519,4.46255381
7.41666667,1.78917888,2.60116221,3.59556209,4.70603066
7.45833333,1.95483892,2.78584581,3.80266534,4.9958672
7.5,2.07694402,3.02768681,4.14435916,5.18308891
7.54166667,2.26501403,3.24888213,4.27287479,5.43504863
7.58333333,2.42786846,3.46748367,4.53285849,5.60732363
7.625,2.64599046,3.64725695,4.61251798,5.66302831
7.66666667,2.81479957,3.81554544,4.76114094,5.78937341
7.70833333,3.00320341,3.85103938,4.8663026,5.81958616
7.75,3.08859179,4.00716406,4.82456245,5.68035013
7.79166667,3.17623246,4.03618672,4.84405311,5.59381161
7.83333333,3.32885888,4.04529587,4.76152949,5.3890903
7.875,3.37773468,4.03251128,4.67020489,5.25767342
7.91666667,3.34252261,3.89462359,4.46858788,5.00889511
7.95833333,3.30703211,3.79667357,4.34544325,4.73270689
8,3.23134168,3.62991992,4.11205775,4.46931064
8.04166667,3.04617178,3.44955059,3.85987363,4.24789563
8.08333333,2.96032345,3.22242882,3.58892809,3.98820611
8.125,2.80136832,3.0598993,3.45940573,3.81424464
8.16666667,2.58779232,2.86333744,3.2948879,3.64782408
8.20833333,2.42436328,2.64611882,3.1031363,3.50621479
8.25,2.16090207,2.45992934,2.90885531,3.43268652
8.29166667,1.98625725,2.31133933,2.86448345,3.39421022
8.33333333,1.87189917,2.14490087,2.74736177,3.40018911
8.375,1.65247157,2.10565794,2.7398575,3.49351008
8.41666667,1.4890019,2.09312216,2.84931346,3.5223987
8.45833333,1.38482688,2.02613386,2.88721031,3.61043039
8.5,1.29778931,2.01247963,2.92320039,3.75660608
8.54166667,1.38246648,2.12449389,3.07427105,3.94046936
8.58333333,1.34287164,2.16125069,3.2209294,4.14105257
8.625,1.3744411,2.32419052,3.40193998,4.29422436
8.66666667,1.38722895,2.46777565,3.4853772,4.38828142
8.70833333,1.50842614,2.64004854,3.71860219,4.51192301
8.75,1.65972885,2.8517174,3.90766906,4.60934971
8.79166667,1.85779203,3.05049095,3.99590159,4.68155393
8.83333333,2.00667443,3.1933679,4.22991597,4.69941493
8.875,2.22820849,3.3099823,4.18940659,4.60352206
8.91666667,2.33168651,3.46794913,4.18100376,4.57395183
8.95833333,2.50372652,3.62805455,4.23723099,4.44309178
9,2.65582572,3.59635644,4.15622031,4.30443125
9.04166667,2.75706565,3.73918046,4.10332301,4.17509921
9.08333333,2.95021957,3.67503694,4.02525884,3.98992026
9.125,3.03166043,3.67411251,3.89463647,3.77477902
9.16666667,3.04006552,3.65131824,3.6985205,3.4794
9.20833333,3.01192684,3.47672546,3.47305535,3.406849
9.25,2.97252699,3.37971569,3.32390648,3.22324623
9.29166667,2.92575898,3.20692515,3.17746064,2.975655
9.33333333,2.82532273,3.03959951,2.95709715,2.85573763
9.375,2.70384897,2.89336609,2.76249947,2.80414299
9.41666667,2.7011926,2.71536347,2.64429831,2.71891387
9.45833333,2.50666752,2.48894414,2.44454957,2.69104492
9.5,2.35482009,2.37307077,2.37731149,2.61828285
9.54166667,2.20966444,2.30992393,2.34686084,2.78394181
9.58333333,2.13567097,2.18137849,2.33045062,2.7554583
9.625,1.95441574,2.02671857,2.29280706,2.91092428
9.66666667,1.85788307,2.0061821,2.38132397,2.98099514
9.70833333,1.74074432,2.00608054,2.44728206,3.19737941
9.75,1.71884816,2.01607769,2.52157052,3.30382901
9.79166667,1.61994593,2.03520804,2.68119545,3.49499392
9.83333333,1.71931403,2.10270865,2.81986902,3.62950414
9.875,1.65221968,2.26031437,2.88993677,3.69755208
9.91666667,1.74207355,2.29502623,3.01677158,3.88184468
9.95833333,1.76484747,2.46725161,3.17103709,3.96557416
10,1.87809112,2.52675253,3.31240119,3.97446707
""",
"""Time,S01,S02,S03
0,0.615149003,1.1884195,1.62979011
0.0416666667,0.637849252,1.24234361,1.60422944
0.0833333333,0.691528245,1.25326449,1.6111826
0.125,0.672065993,1.22336173,1.55586189
0.166666667,0.677615677,1.2711265,1.6198117
0.208333333,0.694189728,1.23962694,1.61266393
0.25,0.700206503,1.23922802,1.56439818
0.291666667,0.752766007,1.23740266,1.55691443
0.333333333,0.753345554,1.19288203,1.5902722
0.375,0.752409694,1.1947969,1.57220178
0.416666667,0.760191261,1.21391599,1.51276196
0.458333333,0.719588756,1.18821488,1.52210351
0.5,0.733742336,1.17361616,1.54880559
0.541666667,0.732991865,1.1742255,1.49023386
0.583333333,0.70437068,1.14012657,1.49008083
0.625,0.735965663,1.13183114,1.49678292
0.666666667,0.733353574,1.11602493,1.43359633
0.708333333,0.717506904,1.04957834,1.42009998
0.75,0.691925742,1.09261783,1.40900404
0.791666667,0.650097991,1.05876327,1.38531308
0.833333333,0.667840913,1.00110477,1.397408
0.875,0.632404236,0.980843552,1.36052393
0.916666667,0.668563021,0.972814791,1.36438276
0.958333333,0.559749663,0.978499157,1.34100727
1,0.608654815,0.931258703,1.29371225
1.04166667,0.558542039,0.919915223,1.30173334
1.08333333,0.557855353,0.889131734,1.28212028
1.125,0.568338564,0.886512462,1.25598693
1.16666667,0.564462362,0.88847379,1.27312709
1.20833333,0.542331609,0.861450202,1.24995878
1.25,0.538710667,0.866095436,1.27370128
1.29166667,0.548454067,0.901820663,1.2585799
1.33333333,0.538530021,0.873685001,1.23790775
1.375,0.570775363,0.871866702,1.26467188
1.41666667,0.521977928,0.902162885,1.24298159
1.45833333,0.603369101,0.917277659,1.25055821
1.5,0.558115681,0.922492887,1.24827855
1.54166667,0.551744912,0.958302989,1.30048244
1.58333333,0.572778127,0.950322781,1.26135787
1.625,0.584310615,0.972469936,1.27285382
1.66666667,0.586969383,0.945415569,1.28177815
1.70833333,0.60951731,0.965483246,1.32084164
1.75,0.606139952,0.983261253,1.30137795
1.79166667,0.628896417,1.00798638,1.29595889
1.83333333,0.640536404,1.02403443,1.33374549
1.875,0.641604671,1.02830193,1.32840948
1.91666667,0.64837556,1.03476386,1.34154255
1.95833333,0.661064428,1.06131256,1.36166742
2,0.669494945,1.10348949,1.36878115
2.04166667,0.6539755,1.06854841,1.34947132
2.08333333,0.645306967,1.05809296,1.41479183
2.125,0.672391051,1.1002889,1.3939753
2.16666667,0.647995396,1.05082897,1.40109633
2.20833333,0.644597939,1.06014327,1.40919502
2.25,0.66552942,1.06204441,1.38617764
2.29166667,0.629477193,1.06456298,1.42496592
2.33333333,0.647774139,1.04245832,1.40505573
2.375,0.686317202,1.05163287,1.37566208
2.41666667,0.677992432,1.05753949,1.39814264
2.45833333,0.638390915,0.977989676,1.41512355
2.5,0.6379304,1.02797611,1.36940636
2.54166667,0.620073077,1.01312207,1.3884752
2.58333333,0.618967024,0.991561459,1.43030956
2.625,0.662971538,0.993456764,1.43399419
2.66666667,0.68307686,0.978954509,1.44138724
2.70833333,0.787191862,1.05349367,1.43723595
2.75,0.950104954,1.12486676,1.47630253
2.79166667,1.18493374,1.23934166,1.57343281
2.83333333,1.5173788,1.47474002,1.68667651
2.875,1.90337583,1.72614291,1.8835871
2.91666667,2.2889536,2.08615597,2.12104942
2.95833333,2.48827301,2.4494483,2.4820648
3,2.5971517,2.75885662,2.88524007
3.04166667,2.48598529,2.95325508,3.24511731
3.08333333,2.27197337,2.95725328,3.48971039
3.125,1.94668489,2.79632165,3.62932015
3.16666667,1.58515692,2.48686945,3.53675453
3.20833333,1.24011184,2.15425661,3.2817788
3.25,0.971818107,1.76610099,2.93589549
3.29166667,0.884822417,1.51962792,2.65848005
3.33333333,0.753843153,1.39459108,2.32587463
3.375,0.723995308,1.28057468,2.14725479
3.41666667,0.711677815,1.20529789,2.0098853
3.45833333,0.693136285,1.23708705,1.92575155
3.5,0.691794887,1.2003213,1.87820232
3.54166667,0.662272597,1.19674334,1.90575263
3.58333333,0.664352573,1.27449422,1.89402592
3.625,0.673505676,1.19520672,1.89007944
3.66666667,0.646257079,1.24080999,1.89540283
3.70833333,0.662074218,1.22259638,1.87454125
3.75,0.618676305,1.22458538,1.88091725
3.79166667,0.624369806,1.23120187,1.85423515
3.83333333,0.599557817,1.24299663,1.85140099
3.875,0.583984482,1.23199379,1.84552237
3.91666667,0.595579178,1.22946433,1.80020638
3.95833333,0.577767881,1.19869589,1.78934893
4,0.59682313,1.21329315,1.74651493
4.04166667,0.525755269,1.20823712,1.77992903
4.08333333,0.572158501,1.18245655,1.7433816
4.125,0.540613776,1.17572955,1.72763502
4.16666667,0.540308139,1.20734374,1.67772484
4.20833333,0.546176825,1.17639063,1.66055428
4.25,0.518468434,1.18410347,1.63087854
4.29166667,0.539231724,1.1661867,1.59132191
4.33333333,0.534467402,1.19685853,1.55098546
4.375,0.546308457,1.15869938,1.5636178
4.41666667,0.526007416,1.12971329,1.54735966
4.45833333,0.564283474,1.1470275,1.48827233
4.5,0.599993906,1.18468906,1.52203506
4.54166667,0.613664405,1.13202939,1.49087551
4.58333333,0.621894593,1.14751074,1.44673182
4.625,0.607119835,1.12982942,1.42725874
4.66666667,0.632065587,1.15840927,1.43908396
4.70833333,0.652192048,1.14632202,1.42880289
4.75,0.687414996,1.10960363,1.40904454
4.79166667,0.711439364,1.13416549,1.39824387
4.83333333,0.709668884,1.15991558,1.41649772
4.875,0.730878018,1.08375805,1.35998011
4.91666667,0.714088345,1.12565284,1.35731879
4.95833333,0.75892394,1.08403949,1.38805264
5,0.764051082,1.06766908,1.34015558
5.04166667,0.740342046,1.055591,1.37906457
5.08333333,0.739132496,1.1148006,1.36517125
5.125,0.753377477,1.03536055,1.35198183
5.16666667,0.743545221,1.06463868,1.32976476
5.20833333,0.726474469,1.07213697,1.32820747
5.25,0.747877393,1.03413227,1.34320327
5.29166667,0.698268388,1.01095899,1.34737708
5.33333333,0.712844268,0.980859554,1.34019094
5.375,0.682781916,0.980320153,1.34311637
5.41666667,0.647644601,0.964371567,1.29104982
5.45833333,0.649408753,0.944555516,1.30728436
5.5,0.633203824,0.917824461,1.29658388
5.54166667,0.620366898,0.924277921,1.2849648
5.58333333,0.601036304,0.913564205,1.28976432
5.625,0.593554088,0.880966076,1.27394271
5.66666667,0.571541519,0.872327587,1.28034496
5.70833333,0.561457129,0.882543873,1.2799243
5.75,0.590426386,0.879093956,1.25347412
5.79166667,0.539150537,0.876133569,1.28167242
5.83333333,0.481940165,0.843890813,1.27278492
5.875,0.53789778,0.867245181,1.25612846
5.91666667,0.528599909,0.823327632,1.22310614
5.95833333,0.503415573,0.871528247,1.27910573
6,0.54249391,0.885793761,1.24619361
6.04166667,0.517523248,0.897190374,1.27956184
6.08333333,0.536750208,0.903798684,1.28834957
6.125,0.553896314,0.875726228,1.2503773
6.16666667,0.537247308,0.915716604,1.29991905
6.20833333,0.58802252,0.932491247,1.29653444
6.25,0.565662368,0.934510523,1.31820287
6.29166667,0.594105016,0.976932921,1.32477266
6.33333333,0.606786583,0.974945844,1.36925303
6.375,0.61610422,0.992115584,1.36613425
6.41666667,0.648853971,1.03008453,1.34799402
6.45833333,0.653148626,1.0248228,1.39680743
6.5,0.653964611,1.07983775,1.4470239
6.54166667,0.645822299,1.06971423,1.46828885
6.58333333,0.669597283,1.08283291,1.46343115
6.625,0.675110639,1.12258713,1.45308654
6.66666667,0.684820756,1.08774079,1.52773018
6.70833333,0.714804944,1.12598441,1.51970253
6.75,0.692506468,1.09613414,1.5500607
6.79166667,0.664206671,1.15384857,1.5051541
6.83333333,0.71333949,1.17805074,1.55854059
6.875,0.729991139,1.11730104,1.55570511
6.91666667,0.722233825,1.10026432,1.52385591
6.95833333,0.768179567,1.15663856,1.60890512
7,0.773371328,1.18590126,1.59322294
7.04166667,0.823590843,1.17632701,1.63874889
7.08333333,0.936828638,1.25186391,1.6351658
7.125,1.05378306,1.35059563,1.72332093
7.16666667,1.20317369,1.4356895,1.77775469
7.20833333,1.36907884,1.56897869,1.87020052
7.25,1.57142332,1.71898299,2.02688434
7.29166667,1.76041568,1.88813211,2.19758911
7.33333333,1.8639737,2.0684788,2.38318227
7.375,1.94536432,2.23617512,2.5862535
7.41666667,1.95015054,2.32154592,2.77613454
7.45833333,1.86323931,2.38446941,2.8612371
7.5,1.75164363,2.33860159,2.9628823
7.54166667,1.60663728,2.19305964,3.03096741
7.58333333,1.37432771,2.06767518,2.90958213
7.625,1.20295611,1.90579998,2.78089826
7.66666667,1.03448156,1.734791,2.6355908
7.70833333,0.918080524,1.59601371,2.50925102
7.75,0.79238565,1.45847468,2.30012244
7.79166667,0.772864186,1.33309125,2.17552874
7.83333333,0.701798857,1.24816561,2.01385297
7.875,0.654078659,1.19887164,1.95101193
7.91666667,0.66149555,1.20563707,1.87532658
7.95833333,0.6508276,1.20376757,1.85362218
8,0.648802671,1.17868584,1.84504427
8.04166667,0.665824785,1.18396548,1.81916823
8.08333333,0.62675062,1.20695029,1.82436047
8.125,0.663179228,1.19636024,1.81318477
8.16666667,0.633470423,1.24893934,1.85485667
8.20833333,0.633407297,1.24972817,1.8201974
8.25,0.640188928,1.25506243,1.7976866
8.29166667,0.646760163,1.23778956,1.81829309
8.33333333,0.618260602,1.28536057,1.80267031
8.375,0.642592975,1.2523343,1.80011545
8.41666667,0.630378454,1.27048383,1.77811435
8.45833333,0.624483785,1.23891302,1.70201155
8.5,0.629217725,1.26562978,1.71016943
8.54166667,0.578854309,1.22774225,1.71397121
8.58333333,0.607223633,1.23904763,1.65068879
8.625,0.608556297,1.19918983,1.67195412
8.66666667,0.568394551,1.22274527,1.60441695
8.70833333,0.537699822,1.18376164,1.5846287
8.75,0.560899878,1.19329549,1.58392276
8.79166667,0.549642066,1.18287724,1.53540154
8.83333333,0.541816427,1.14223904,1.49330495
8.875,0.559425499,1.12226697,1.43526698
8.91666667,0.562701848,1.13794639,1.40449867
8.95833333,0.58600718,1.11726474,1.37641138
9,0.557070791,1.09060454,1.35882937
9.04166667,0.558539213,1.08336664,1.35949683
9.08333333,0.604104698,1.07718564,1.32257701
9.125,0.579934143,1.04684575,1.29155105
9.16666667,0.593035948,1.07109902,1.28337994
9.20833333,0.643907772,1.01305754,1.28110837
9.25,0.622326768,1.03199765,1.25657854
9.29166667,0.66889618,1.02539999,1.26939744
9.33333333,0.670332282,0.995572397,1.20459131
9.375,0.680208563,0.997255607,1.24369732
9.41666667,0.65917603,0.98690621,1.25612713
9.45833333,0.676214357,0.993740643,1.24066698
9.5,0.72609251,1.02025742,1.23201332
9.54166667,0.71330886,0.993997451,1.28720806
9.58333333,0.733006743,1.0030324,1.22512086
9.625,0.726401871,1.00074971,1.25787037
9.66666667,0.750191034,0.98421534,1.25249476
9.70833333,0.708320616,1.0066512,1.26935517
9.75,0.699821952,1.00103511,1.26538005
9.79166667,0.723310537,0.984965312,1.32245048
9.83333333,0.744048577,0.97604815,1.25893592
9.875,0.712861954,0.960741456,1.2942849
9.91666667,0.710546099,0.962526275,1.31889667
9.95833333,0.697024491,0.934302263,1.3044597
10,0.679235009,0.970819127,1.32507659
"""]
if __name__ == "__main__":
    main()
