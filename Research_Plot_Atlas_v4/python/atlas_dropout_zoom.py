"""故障片段局部放大  /  Dropout detail   ·   dropout_zoom
框选传感器短时跌落，展开故障附近采样点
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_dropout_zoom.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
  02  双峰载荷   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
  03  缓变温升   /   spectrum   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
  04  周期振动   /   prism   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
  05  阻尼振荡   /   ember   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
  06  短时脉冲   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。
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
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "balance",
        "rows": 241,
        "cols": 5,
        "seed": 82729864,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "tide",
        "rows": 241,
        "cols": 5,
        "seed": 501680690,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "spectrum",
        "rows": 241,
        "cols": 5,
        "seed": 1793079972,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "prism",
        "rows": 241,
        "cols": 5,
        "seed": 1954852615,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "ember",
        "rows": 241,
        "cols": 5,
        "seed": 58957713,
    },
    {
        "name": "短时脉冲",
        "x": "Time (s)",
        "y": "Current (A)",
        "h": ["Time", "S01", "S02", "S03"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。",
        "palette": "mineral",
        "rows": 241,
        "cols": 4,
        "seed": 445304363,
    },
]
KEY = "dropout_zoom"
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
0,6.03205382,11.487838,15.2784763,18.9383455
0.0416666667,6.2329661,11.4873798,15.4007842,18.9234683
0.0833333333,5.93699686,11.6363168,15.6529678,18.5620875
0.125,5.82573929,11.112456,15.0083426,18.6733226
0.166666667,5.97180935,11.0483747,15.1766155,18.1619642
0.208333333,6.28945975,11.0086276,14.7535918,18.4808067
0.25,6.46884846,10.7430541,14.7839114,18.3320082
0.291666667,6.24880083,10.9302939,14.1667247,17.5093866
0.333333333,6.2854119,10.6392275,14.0757231,17.3714324
0.375,6.377854,10.2860745,13.7662928,17.0879555
0.416666667,6.38854512,10.50777,13.8424261,16.9144258
0.458333333,6.69542189,10.5066734,13.7586721,16.8671091
0.5,6.67276909,10.3582819,13.078993,16.3512686
0.541666667,6.31882504,10.285557,13.2372117,16.1067946
0.583333333,6.34338374,10.4638118,12.9974392,16.0161795
0.625,6.67959807,10.0105315,12.8797615,15.401339
0.666666667,6.28490699,9.91924301,12.5693071,15.7731579
0.708333333,5.95303454,9.86576699,12.7153643,15.3736221
0.75,6.37099284,10.2341774,12.1139338,15.1469949
0.791666667,6.18012819,9.48524749,12.1915611,15.4403786
0.833333333,5.9192517,9.09811425,12.189273,15.4630655
0.875,6.61445561,9.09181032,11.9203684,15.5282741
0.916666667,6.43139577,9.13893455,11.6606483,14.9664256
0.958333333,5.9036961,8.93285218,12.0071733,15.0396083
1,6.22126495,8.81004004,12.0591692,14.8392967
1.04166667,5.8118886,8.46136848,11.4903376,14.8677745
1.08333333,5.97151728,8.62351994,11.7582159,15.0700657
1.125,5.89519236,8.05943759,10.9608962,14.8110657
1.16666667,5.94814928,7.9558963,12.1490912,14.4317946
1.20833333,5.4714635,7.98540264,11.260035,14.4007361
1.25,5.37661768,8.39106936,11.3581842,14.7698362
1.29166667,5.55161614,8.23952325,11.8742383,14.4900562
1.33333333,5.53276706,7.97010147,11.7364622,14.857249
1.375,5.26196466,8.34875154,11.7551115,14.727525
1.41666667,5.26799621,7.7474448,11.5474514,14.3711873
1.45833333,5.06045128,8.7581339,11.408446,14.5816657
1.5,5.56957544,8.23584305,11.3232081,14.5012585
1.54166667,5.33447059,7.96023098,11.7639865,14.5613684
1.58333333,5.03712421,8.46458198,11.4545941,14.2496103
1.625,5.16446372,8.62648987,11.653863,14.4371658
1.66666667,5.0792589,8.30213574,12.1545208,14.2248438
1.70833333,5.15705652,8.94058251,11.7205542,14.6160623
1.75,5.08827772,8.43015697,11.590227,14.775563
1.79166667,5.30565894,8.31406734,12.1883854,14.5286701
1.83333333,5.4164259,8.62507524,12.1522773,14.4618318
1.875,5.30879548,8.35596535,11.3538497,14.7694873
1.91666667,5.09925837,8.83400629,11.8789782,14.4603764
1.95833333,5.30856245,9.20730406,12.0700987,15.0965611
2,5.77073694,9.08623045,12.5397854,15.0750124
2.04166667,5.24600955,9.47411019,12.6017274,14.3134348
2.08333333,5.54351658,9.19482581,12.2547491,14.7064417
2.125,6.216945,9.41152961,12.1478887,15.0921901
2.16666667,6.46918429,8.88444723,12.9301162,15.2067767
2.20833333,6.55438446,9.36079631,13.0687124,14.8931211
2.25,7.31252516,9.97241795,12.7909715,15.2662267
2.29166667,7.72505196,10.2421064,12.943986,15.2932208
2.33333333,8.22924383,10.8664591,13.5155809,15.9013003
2.375,8.86382674,11.8779435,14.0136897,16.2899936
2.41666667,10.3788625,12.2548821,14.4767436,16.7720147
2.45833333,11.7871726,13.9054545,15.5758811,17.6955716
2.5,13.4294351,15.0238287,16.2744969,19.074771
2.54166667,15.7841924,16.892652,18.0118962,20.3093846
2.58333333,17.829732,19.2766074,20.2845014,21.8243607
2.625,22.2424438,21.1669571,21.9303736,24.0396624
2.66666667,26.8950299,25.4157791,24.7232639,26.0788795
2.70833333,31.4355324,29.9513045,29.3058406,28.7550689
2.75,35.6905349,34.7693124,33.526654,33.3608473
2.79166667,38.8317099,38.6991679,38.1631577,38.7934437
2.83333333,41.7943277,42.0279959,42.1650966,42.9831872
2.875,43.5718252,44.8356809,45.9251736,47.3273005
2.91666667,44.6515134,46.8032612,49.1064412,51.1653332
2.95833333,44.5890679,48.2602084,50.7384011,54.0527022
3,43.2897708,47.4094789,51.4125239,56.2133619
3.04166667,42.2532418,47.0016988,51.4047178,57.1826582
3.08333333,40.206273,44.9237647,50.8696348,57.281549
3.125,36.9572893,43.059676,49.4733046,57.0052769
3.16666667,34.6433383,40.4754976,46.9638808,54.8904049
3.20833333,32.0001374,37.7532322,44.2402424,52.7760012
3.25,29.8247597,35.3228494,42.2466056,50.4068074
3.29166667,28.4276764,33.7090506,40.1498585,48.1666119
3.33333333,27.2050295,31.7325411,38.5752169,46.1403207
3.375,26.4359224,30.8268756,36.7297342,44.1205552
3.41666667,26.1523417,30.1884907,36.0707525,42.8461179
3.45833333,26.3222227,30.4057386,35.3398904,41.8801254
3.5,26.1874756,30.0606167,35.851652,41.6434935
3.54166667,26.2211997,30.7127092,35.857694,41.125163
3.58333333,26.4058495,30.8499451,35.9898085,41.5305616
3.625,26.1731061,30.9867908,36.3594194,42.1371658
3.66666667,26.1821476,30.3630019,36.5780866,42.3858966
3.70833333,25.6404086,31.0224098,36.7262506,41.9753793
3.75,24.4500002,29.8277075,36.81257,42.002332
3.79166667,23.0750631,29.5319937,36.0299738,41.5170686
3.83333333,22.3166936,28.193923,34.6318537,41.6146975
3.875,21.7444127,27.5294596,34.4791439,40.1253
3.91666667,20.7732977,26.7265668,33.2583221,38.8281618
3.95833333,19.8483752,26.1483135,32.1582388,37.5154651
4,19.4619445,25.5334464,31.59426,36.4442471
4.04166667,20.0635058,25.0052691,31.0125248,35.8017672
4.08333333,19.9955299,24.9368771,30.8221876,34.8832615
4.125,19.6305686,25.5975228,30.4189501,34.3585952
4.16666667,20.9983949,25.8937085,30.5967022,34.5186732
4.20833333,21.614195,26.4574845,30.9422277,34.2476589
4.25,22.2454776,27.0893546,31.4297674,34.2117551
4.29166667,23.1350711,27.8292485,31.8423171,34.6872485
4.33333333,24.3018805,28.7129362,32.9894082,35.1011853
4.375,24.5619661,29.2775264,33.0796079,35.6284479
4.41666667,25.0950843,29.9749827,33.8171529,36.286939
4.45833333,25.4308764,30.7453861,34.03604,36.2983481
4.5,24.7676208,30.4834688,34.5869963,36.2331465
4.54166667,24.7492618,29.9533165,34.241133,36.7270402
4.58333333,24.189993,29.8677725,33.7472992,35.636497
4.625,23.631648,29.6924371,32.8723206,35.9761212
4.66666667,23.2198542,28.8207266,32.2218103,35.4294507
4.70833333,22.9710917,27.8569033,31.9562954,34.6419933
4.75,22.3178433,27.3607685,30.4163295,33.7672449
4.79166667,21.8005168,26.6766816,29.6578147,32.8005217
4.83333333,21.6447335,25.530702,29.3120689,32.318421
4.875,21.3939449,25.5375725,28.7008471,31.3506458
4.91666667,22.3452299,25.5173149,28.5972871,30.9054461
4.95833333,22.6517269,25.6684086,28.2182314,30.9972358
5,22.9638127,26.0380807,28.2112373,30.4598618
5.04166667,23.2830905,26.1890215,27.7739522,30.5057076
5.08333333,23.7582904,26.403812,28.3487111,30.3137578
5.125,24.1194413,27.0122501,28.4148555,31.1405796
5.16666667,24.6607658,26.9394759,29.125957,31.378648
5.20833333,24.9552479,27.0697946,29.1302359,31.9954301
5.25,25.0458609,27.5257178,29.3846401,31.6676203
5.29166667,24.9611356,27.6149729,29.5591425,32.0115662
5.33333333,24.3793702,27.4265957,29.9457169,32.5596832
5.375,24.2719878,26.8816099,29.5189377,32.4197717
5.41666667,24.2069756,26.967998,29.4779314,32.3585178
5.45833333,23.3991281,26.2712792,29.1102434,32.1413736
5.5,22.8209185,26.5185979,28.6536605,32.0107514
5.54166667,22.7284579,25.3441882,27.8690882,31.672535
5.58333333,22.2871334,24.8648982,27.5523702,31.3385225
5.625,21.9267175,24.2090686,27.5351173,30.8707073
5.66666667,21.6412609,23.8025239,27.1639619,30.3006637
5.70833333,21.5984583,24.1612221,27.361784,31.0011097
5.75,21.1764166,23.7507724,27.0314026,30.4753525
5.79166667,21.9172972,24.0077035,27.5437942,30.2363069
5.83333333,21.9384548,24.7327355,27.5755535,30.2927063
5.875,22.5911509,24.3475132,27.5006732,30.4067095
5.91666667,22.3084482,24.7796157,28.0291546,30.5772184
5.95833333,23.0050377,24.7491211,28.2311702,30.8643397
6,23.4949174,25.5885762,28.5797894,31.7247145
6.04166667,23.0934617,25.9809126,29.0263026,32.0333332
6.08333333,23.0867239,26.5263242,29.4663921,32.1947146
6.125,22.707975,26.4485532,29.2959145,32.8171748
6.16666667,22.9600837,26.0305383,29.4245294,33.0858465
6.20833333,22.5466008,26.1626765,29.2012345,33.2200322
6.25,22.8645422,26.1193079,29.9883391,33.4919842
6.29166667,22.7759187,26.2879138,30.0410217,33.2812821
6.33333333,22.0194968,26.2376966,29.5554072,33.0918976
6.375,22.1906397,25.8872271,29.6243055,33.1482621
6.41666667,21.7735088,25.3290281,29.4804966,32.841707
6.45833333,21.8691513,25.6030494,29.1994699,32.3349357
6.5,22.0798559,25.6432663,28.4095671,31.9907104
6.54166667,22.4660557,25.3890633,29.4054721,32.5405811
6.58333333,22.582417,26.0649281,29.2909632,32.5899436
6.625,22.4316917,25.7693133,29.8309249,33.0045702
6.66666667,22.66947,26.6517545,29.8051517,32.7170943
6.70833333,23.2848042,27.1090026,29.5026221,32.4495344
6.75,23.6934688,27.416338,30.7269784,33.238179
6.79166667,24.2777075,27.7179927,30.934622,33.9103942
6.83333333,24.8112545,28.0935034,31.4278915,34.6226273
6.875,25.1491395,28.4739947,31.9761094,34.8595497
6.91666667,25.5212402,28.9280635,31.447063,35.441595
6.95833333,26.6109554,29.4315647,32.4797418,35.9184259
7,26.6382397,29.7985632,33.0912531,36.5664409
7.04166667,26.8831458,30.4919127,33.3098036,37.38322
7.08333333,27.5869787,30.3645137,33.7536903,37.7996943
7.125,26.7010668,31.0227882,34.6301788,38.3812296
7.16666667,26.1027756,31.5972492,34.3486677,38.8562054
7.20833333,22.4269066,31.6939305,34.9365854,38.8585179
7.25,20.0071058,32.3529581,35.41346,39.8164766
7.29166667,22.8390848,32.2327374,35.2291898,40.2571311
7.33333333,26.5872176,32.5885069,36.2726609,41.0903875
7.375,29.0074765,32.2311016,35.936951,40.760772
7.41666667,28.6422451,32.7372713,36.6446927,41.6730583
7.45833333,29.0494742,32.5923061,36.3598293,41.9017982
7.5,28.4786899,32.4872678,36.5784243,42.0474417
7.54166667,28.5753652,32.5035142,36.9603153,43.0426314
7.58333333,28.856209,32.3950811,37.1684672,42.5566298
7.625,28.085472,31.956234,37.0400906,42.4115886
7.66666667,27.799348,31.8329635,36.2660162,42.7448636
7.70833333,27.4492797,31.4885512,36.1946496,42.5586027
7.75,26.7758243,31.0285701,36.4319364,42.1231815
7.79166667,26.327932,30.517269,36.1776517,42.2641146
7.83333333,25.288016,29.9274497,35.6685871,41.6618766
7.875,25.1698573,29.8928004,35.1557991,41.5569412
7.91666667,24.6689972,28.88951,34.8408038,40.8147614
7.95833333,24.1331031,28.7670997,34.2876794,40.7460509
8,23.312184,28.4806473,33.8586677,40.0103259
8.04166667,22.4773575,28.0461897,33.9890674,39.5978287
8.08333333,23.0082237,28.1001509,33.6104581,39.4348143
8.125,22.5212447,27.4782249,33.4228143,38.8753902
8.16666667,22.333924,27.674448,33.5355119,38.1454159
8.20833333,22.7366543,27.2423552,33.1743888,38.3073003
8.25,22.1548088,26.9680202,32.6382403,38.1086501
8.29166667,22.0424651,26.9172183,32.9006044,37.5238491
8.33333333,21.9766448,27.4294735,32.6218729,36.8590232
8.375,22.0373752,27.2878355,33.0011956,37.1304473
8.41666667,22.2279,27.3190132,32.4142865,37.4801216
8.45833333,22.0238845,27.7373445,32.8055212,36.7802303
8.5,22.3218998,27.8455197,32.8729792,36.3297312
8.54166667,22.4568885,27.6738859,32.3797513,36.2844442
8.58333333,22.5507126,28.1963084,32.8574724,36.126759
8.625,22.5687146,28.1712188,33.0382339,35.6884855
8.66666667,22.552958,27.5837083,32.410887,35.5571702
8.70833333,22.223603,28.4957809,32.0750675,35.5877785
8.75,22.257196,27.9727801,32.1657178,35.0200349
8.79166667,22.7650364,28.1310805,32.041368,34.9211482
8.83333333,22.7429302,27.9279355,31.8727544,34.1585625
8.875,22.6781216,27.5487444,31.7143804,33.5489214
8.91666667,22.8121081,27.6714212,31.7891036,33.5139613
8.95833333,23.0710858,27.9534214,31.2173299,33.1868855
9,22.8569308,27.2799968,31.1339086,33.1502312
9.04166667,23.3509187,27.5726422,30.4584094,32.4912717
9.08333333,22.9104273,27.5304999,30.6830035,32.1962892
9.125,23.12577,27.0902148,30.4335849,32.3169928
9.16666667,23.3343758,27.9070122,30.3669979,32.3702425
9.20833333,23.7368411,27.4622121,29.7425122,32.1319462
9.25,23.4013483,27.4946396,29.3955827,31.3223148
9.29166667,23.4845273,27.3078566,29.8729646,31.5857775
9.33333333,23.7546994,27.0305078,29.2637584,31.551397
9.375,23.4360905,26.933158,29.5770428,31.2645818
9.41666667,23.9695455,26.7136037,29.1123662,30.8036688
9.45833333,22.9454019,26.7109973,28.740047,31.144365
9.5,23.9797908,26.6296581,29.2723205,30.8355269
9.54166667,23.2518288,26.7203028,28.2075427,30.6170143
9.58333333,23.788539,26.5946839,28.3307655,30.7349136
9.625,23.5462514,25.9572986,28.281586,30.8905695
9.66666667,23.854891,25.9668539,28.2372704,30.7052451
9.70833333,23.6566817,25.8800726,28.2102586,30.4777955
9.75,23.5071765,25.3782152,27.7414346,30.4526416
9.79166667,23.2076042,25.2025175,27.4179844,31.1912637
9.83333333,23.1103913,25.7867094,27.5798791,30.6088647
9.875,23.336604,25.2895634,27.6123667,30.8617644
9.91666667,23.5481543,24.8303455,27.2061724,31.2357087
9.95833333,23.4180176,25.1205557,27.2994608,30.8246111
10,23.525247,24.8059556,27.8865981,31.0596245
""",
"""Time,S01,S02,S03,S04
0,22.9681611,33.1824945,40.3166048,45.9779672
0.0416666667,23.8435789,33.2879183,39.6557934,46.1032968
0.0833333333,23.4513725,33.9652901,40.5617101,45.7327736
0.125,24.0279972,34.0927247,40.8393626,45.5478831
0.166666667,24.696642,34.6916493,40.6843645,46.0907131
0.208333333,25.5231396,34.954819,40.4082689,45.3088507
0.25,26.925191,34.6155322,40.8505758,46.1642435
0.291666667,26.3877085,34.6720953,40.0121276,44.9540948
0.333333333,25.8113417,34.8626589,39.8946645,45.9809147
0.375,27.1513023,34.654219,40.1684678,45.9730577
0.416666667,27.1596792,35.1205677,39.757911,45.9782942
0.458333333,27.4759432,35.5604595,40.0749871,44.8117305
0.5,27.0474993,34.3373097,40.1745801,45.1195988
0.541666667,26.7730774,33.8524608,40.1226409,44.8859899
0.583333333,27.9375812,34.3061876,39.6148593,44.1934771
0.625,27.2589327,33.7379985,38.7383231,43.7916992
0.666666667,26.626006,33.4260027,38.6109327,43.0911887
0.708333333,25.8563622,32.3836285,38.0192454,43.4261606
0.75,25.8372219,32.0733537,37.5783555,43.0580022
0.791666667,25.813348,31.4005394,37.9063173,42.8132288
0.833333333,25.6667887,30.1247531,36.43668,42.4362301
0.875,24.9108724,30.7519749,36.0088134,41.6009654
0.916666667,24.116554,29.7036981,36.0169825,41.418887
0.958333333,23.4773797,29.3617217,34.8438933,40.7588167
1,23.5882196,28.7853349,34.1403209,41.1109884
1.04166667,22.98621,27.7199601,34.3357027,39.5292283
1.08333333,22.6172499,28.4070768,32.8598153,39.8752255
1.125,21.7602804,26.7384826,32.5269066,38.8929673
1.16666667,20.6686131,27.0828453,31.3125245,38.8459771
1.20833333,20.1422281,25.9322615,32.1856662,38.2472396
1.25,20.6074447,25.3820481,31.7906974,36.1545036
1.29166667,20.1993267,24.6191179,30.8987265,37.6226306
1.33333333,19.1266101,24.0332529,31.7523657,36.4615204
1.375,19.788492,24.9804302,31.0772056,36.2256985
1.41666667,19.6234158,24.2204458,30.5013423,35.8247258
1.45833333,19.1143969,24.2654644,31.217435,36.7541239
1.5,19.4627931,24.5156941,29.9866834,36.165182
1.54166667,19.8851506,24.8878386,30.4709102,35.8456918
1.58333333,19.5306744,24.2886903,30.6349007,35.9795013
1.625,19.3984849,25.2256118,31.4146621,36.1782739
1.66666667,19.4910231,25.0968052,31.5208994,35.8109027
1.70833333,20.247871,25.4807767,31.7070333,35.9374389
1.75,20.6861383,25.9529893,32.1218834,36.1798625
1.79166667,20.8556135,25.9615498,32.5918711,36.3253561
1.83333333,22.2030451,27.2571525,33.5181761,37.1794772
1.875,23.5235947,28.7906625,34.2025973,37.7405675
1.91666667,22.6739744,28.3053898,33.5061752,38.2040876
1.95833333,24.0213719,29.7113475,34.7084201,39.4271784
2,25.6375766,30.4839729,36.5360551,40.369563
2.04166667,26.0628195,31.4827879,36.340692,40.4976954
2.08333333,27.201222,33.6264964,37.4871288,41.2789917
2.125,28.4009188,34.0530037,38.1513613,42.1398335
2.16666667,30.165826,35.2153267,38.8095144,43.893857
2.20833333,31.0203184,36.2328922,41.3039326,44.9202988
2.25,32.447541,37.4003901,41.8712646,45.4551833
2.29166667,35.1467818,38.6882807,42.7725634,47.4378162
2.33333333,34.9461557,40.4197006,44.3677738,48.9776245
2.375,37.183913,42.1558321,45.9474408,50.0762747
2.41666667,38.4882804,43.1983929,47.2917129,52.4330022
2.45833333,40.3979657,44.432387,48.2966976,53.6946391
2.5,42.4417832,46.4082752,50.5624319,54.8980716
2.54166667,44.243971,48.0069699,52.0330442,56.4843244
2.58333333,46.6826108,49.230835,52.5805733,59.635636
2.625,47.6524751,50.4662209,54.8375373,61.7119696
2.66666667,48.558944,53.2879283,56.6565814,62.5705092
2.70833333,50.4918028,54.4265457,58.17991,64.9280434
2.75,52.0613256,56.0386665,60.3658153,66.0531529
2.79166667,52.651181,56.9356098,61.9826228,68.6993019
2.83333333,54.4192961,58.4178537,63.3770687,71.0460816
2.875,54.4084877,59.6284613,65.2574518,73.0549358
2.91666667,56.662282,59.9657229,67.2848052,73.873528
2.95833333,57.0369449,62.5943478,67.6945039,76.8220852
3,57.347581,62.4868518,69.638262,77.7334448
3.04166667,59.0217175,63.2218078,71.169659,79.0333976
3.08333333,59.4692814,63.4351581,71.2329667,80.7210701
3.125,58.5191756,64.6977731,71.5926333,81.7145382
3.16666667,57.7425736,63.8471399,72.6142153,82.0536532
3.20833333,57.8039616,64.656834,72.7671029,83.2715071
3.25,57.8149188,64.149582,73.3614275,83.9637426
3.29166667,57.5620139,63.9127679,73.5485474,84.3784623
3.33333333,56.2770293,62.8664201,72.7685202,84.2542632
3.375,54.918598,63.3195411,72.1510174,84.1009319
3.41666667,54.5155265,61.8281763,72.4554611,83.7665754
3.45833333,52.9766263,61.2041009,70.3974376,82.4150496
3.5,50.9184187,60.2035514,70.4709004,83.1573272
3.54166667,49.4832725,58.9902071,69.9893368,81.1576898
3.58333333,48.1989162,57.2752395,68.4417052,81.0735617
3.625,47.7039336,56.0616734,67.4498401,78.8802183
3.66666667,45.7374498,54.8777394,66.9566362,77.7339317
3.70833333,43.4535455,53.4719218,65.3741433,76.4564317
3.75,41.9004281,52.1673603,63.0573968,74.8938797
3.79166667,39.6034641,51.3757817,62.4847685,73.8448584
3.83333333,38.5829647,49.2462794,61.4536689,71.6266991
3.875,37.1400248,47.6601939,59.8761713,70.1758611
3.91666667,36.9104293,46.7448976,58.2506906,68.9460443
3.95833333,35.6197109,46.3825496,57.3088984,67.1583179
4,35.2203775,45.4287561,55.5973134,64.2497874
4.04166667,32.6417075,44.2208181,55.3228011,63.9274748
4.08333333,32.3574522,42.7994999,54.0644803,61.7915263
4.125,31.3494594,42.6488747,52.9030655,61.005331
4.16666667,31.1049459,41.9301153,52.1572769,59.5659288
4.20833333,30.9405095,41.101085,51.0899512,58.293983
4.25,29.9444994,40.3147045,49.5796729,57.6335649
4.29166667,29.4179637,39.9765654,48.8296809,55.8853762
4.33333333,29.4430016,39.8191504,48.7332642,54.6328659
4.375,28.8003145,39.2414215,48.1865433,52.9968872
4.41666667,27.2977886,38.2083193,46.6044459,52.291139
4.45833333,27.8798363,37.1931474,45.4932122,51.2495167
4.5,27.4415584,37.3148183,45.7298834,50.4532267
4.54166667,27.5179844,36.2610371,44.1034102,48.8103714
4.58333333,26.6672634,35.7865076,42.8291133,48.7757456
4.625,26.4073252,36.2538567,42.2843286,47.0423478
4.66666667,26.0471002,36.550452,40.8483403,47.0046535
4.70833333,26.1958262,35.0413619,41.9625612,45.8907122
4.75,26.3181835,34.4668464,39.7583144,45.0288715
4.79166667,25.5976308,33.7111531,38.3224941,44.0628099
4.83333333,25.7793043,32.5713456,38.1575882,42.969475
4.875,24.6167703,32.2772152,37.2971255,41.8188837
4.91666667,23.4781383,31.6525295,35.8308634,41.5436587
4.95833333,23.637494,30.5277726,35.6923124,41.0901834
5,24.0656376,30.0893112,35.4071329,39.2696572
5.04166667,23.4513967,29.4318973,34.7391889,39.9148243
5.08333333,22.304353,28.0850625,34.1572157,39.05795
5.125,21.5284386,28.1187174,31.4345806,37.9070423
5.16666667,21.6679577,27.7184769,31.9782238,37.4297212
5.20833333,21.4193856,27.3866419,31.9045441,37.2032881
5.25,21.1800083,27.1148271,31.7813224,35.9922889
5.29166667,21.8030199,25.682451,30.5442052,35.8557299
5.33333333,20.9570056,25.5655139,30.5471661,36.2869252
5.375,20.9993953,24.8999174,28.9816612,36.6849465
5.41666667,21.5407902,25.5487424,29.9822239,36.0222614
5.45833333,19.8619666,24.5426811,30.2768844,34.8305002
5.5,20.8167061,24.7827707,28.5269719,35.0768995
5.54166667,20.4968401,23.8458507,29.755446,34.7157101
5.58333333,20.1103831,25.308862,29.8504085,36.0109749
5.625,20.5106838,23.2512027,29.7125088,35.8223801
5.66666667,21.4398993,23.9999337,30.1066254,36.1137913
5.70833333,21.6261017,24.9602628,30.7291572,35.1851893
5.75,20.8769775,25.0492949,30.6401585,36.5217521
5.79166667,21.444564,25.0046529,30.6647633,36.8220783
5.83333333,20.4710992,26.0837275,31.5441294,36.8979331
5.875,22.1844748,25.8666094,31.5708986,37.6875638
5.91666667,21.6817847,26.5287044,32.4071088,39.0206414
5.95833333,23.1110274,26.444601,33.1764011,39.1751966
6,22.5642035,27.8737495,33.5422772,39.2154704
6.04166667,23.5302336,28.7524854,34.4388783,40.1710517
6.08333333,23.9217698,28.3166797,33.732439,39.9276222
6.125,24.3242447,28.3162892,35.262564,40.8897646
6.16666667,24.6727301,29.5940336,34.9854826,42.1812474
6.20833333,25.0273153,30.3989141,35.5874027,41.7029117
6.25,24.5439482,31.0683779,36.8363079,42.911682
6.29166667,25.6414801,31.6696221,36.4643868,42.7724966
6.33333333,25.8787429,32.2730086,38.2331462,43.2140717
6.375,26.5549695,32.167632,38.6885977,44.3859086
6.41666667,26.6003132,32.8983417,39.1871241,44.340787
6.45833333,27.1424029,33.6759444,39.3957794,45.2320869
6.5,27.7413921,34.404932,40.433452,45.5515806
6.54166667,29.0447353,35.2409338,40.8290234,46.7058085
6.58333333,30.591941,35.7638596,41.4081204,47.72978
6.625,31.9257985,37.3509188,42.2447344,48.3913515
6.66666667,32.5431228,38.3719301,43.6965923,49.4361509
6.70833333,34.1374854,39.4216328,45.3287728,51.2966965
6.75,35.5992058,40.9999147,45.5356428,52.6218897
6.79166667,37.2517691,41.5069064,47.5502306,52.0413651
6.83333333,39.2486484,44.7352023,49.2242074,54.1137488
6.875,39.5859607,44.2811325,51.0093028,55.7055926
6.91666667,41.2125003,47.0091315,51.6500744,57.9507112
6.95833333,42.0058271,48.3939225,53.2298106,58.724695
7,43.8017932,48.4527538,54.4316801,60.584667
7.04166667,45.5465414,51.0922725,55.8859102,62.0444457
7.08333333,45.1264175,51.3459731,56.445417,64.1015083
7.125,46.0865287,52.8529007,56.6829258,65.1312832
7.16666667,42.4632439,52.7313795,58.5949338,66.3805518
7.20833333,34.4070215,53.1725238,59.9678354,66.8029176
7.25,28.5460432,52.760667,59.9414096,68.951898
7.29166667,33.2931963,52.5154392,60.0296876,68.6376826
7.33333333,39.8449748,51.5553974,58.876628,69.1411758
7.375,41.6465089,50.6799843,59.1044214,68.6324469
7.41666667,42.3068032,49.2920159,57.3230493,68.2425615
7.45833333,40.5869468,48.120374,56.3039557,67.1084839
7.5,39.051434,47.2197378,55.7789317,67.4364062
7.54166667,37.0254213,45.3447861,54.7987103,66.3971143
7.58333333,35.4081187,43.2534374,53.5322584,65.7586069
7.625,34.017911,41.5829478,52.0457593,62.855183
7.66666667,31.5165284,41.2894069,50.3188688,62.8025706
7.70833333,30.4499074,38.8719407,49.9789179,60.6730667
7.75,30.2368624,38.0577267,48.2468818,59.9154712
7.79166667,29.1926725,37.1152559,47.1602322,58.4140508
7.83333333,28.0330118,35.1641529,46.9728986,57.7707017
7.875,27.4568398,35.1557218,45.3041691,56.8727282
7.91666667,25.6288017,34.7658316,44.8907367,56.692902
7.95833333,26.0032979,34.1749592,44.6309125,55.2099982
8,26.259951,34.3237124,43.9223511,55.1053884
8.04166667,25.1986243,33.7107334,43.7249032,53.2650703
8.08333333,25.8160544,33.4289535,43.1235359,53.739919
8.125,25.4794779,33.3491835,43.5191065,53.5804843
8.16666667,25.3098217,33.3652756,44.4912341,53.3833185
8.20833333,25.0531172,33.8030514,44.5246032,52.5615642
8.25,25.3560946,34.0619758,44.3130093,52.4397034
8.29166667,25.0918381,34.9361438,43.9103231,52.6448417
8.33333333,25.0285842,34.7471044,44.0905973,51.6638831
8.375,25.3157507,33.4990324,44.1766685,51.0480147
8.41666667,24.1856505,33.8679002,44.6108825,51.6651035
8.45833333,24.2914607,33.8693706,44.4311476,51.447135
8.5,24.0339465,34.4679169,43.5282909,51.3107275
8.54166667,24.2430748,34.2379426,44.7385824,49.8228232
8.58333333,23.8128991,34.3546629,42.9813075,49.6245068
8.625,23.31998,34.2191438,42.8245452,48.9274045
8.66666667,22.7227497,33.3068979,42.3891992,47.4677788
8.70833333,24.107687,32.4922613,40.5421648,46.7992971
8.75,23.7547686,32.8235337,41.7870286,46.3738103
8.79166667,22.8527618,32.7199056,40.6649471,46.2797491
8.83333333,22.2387859,32.7386612,38.8814306,44.2221573
8.875,22.3829286,32.1373288,39.0179218,44.0663484
8.91666667,21.947663,31.730699,39.1010704,43.2405895
8.95833333,21.9538577,31.5494114,37.9608277,42.0856619
9,21.4326499,30.3026112,36.6903393,41.2520721
9.04166667,21.3081677,31.0433113,36.183716,39.7518793
9.08333333,21.4290999,29.7563089,35.6456327,39.9257038
9.125,20.3418794,29.7213546,35.3282675,38.3445819
9.16666667,21.6048798,28.3338425,34.3995928,38.3392121
9.20833333,21.8062924,28.7091571,32.8867188,37.0770459
9.25,20.2259321,28.8751659,32.5706175,35.8794579
9.29166667,20.6771065,28.5796642,32.9063027,36.6349842
9.33333333,20.8885097,28.0297719,32.0849917,35.0523503
9.375,20.4529553,27.8041146,31.2036596,35.8773972
9.41666667,21.1216878,28.1784741,31.5595766,35.5206257
9.45833333,21.3268302,27.5255977,30.8234696,34.4954764
9.5,21.661805,26.8616643,30.0417266,34.8729129
9.54166667,22.0685187,26.7001689,29.5588014,34.9301906
9.58333333,22.1054825,27.0586865,31.0438038,34.9473766
9.625,22.2374655,27.0147535,30.0543846,34.4840361
9.66666667,22.8839351,26.8030356,30.6324267,34.1186227
9.70833333,22.7631359,27.0048652,29.7266956,34.8989009
9.75,23.7190858,27.4358964,31.4830666,35.1709717
9.79166667,23.9343503,27.5843928,30.3081457,36.2231653
9.83333333,24.2413303,26.8999418,30.9555087,36.7636937
9.875,24.3205989,27.4229971,31.6922632,36.5868334
9.91666667,24.9498117,28.3941672,31.9918521,37.4268538
9.95833333,24.7735636,27.5875017,32.2180624,36.8327995
10,24.9829924,27.1978343,32.0658847,38.4671123
""",
"""Time,S01,S02,S03,S04
0,21.127676,24.3082047,26.8773328,28.2150408
0.0416666667,21.2291798,24.3499044,26.6719904,28.2610348
0.0833333333,21.7434885,24.697177,26.7251294,28.2986078
0.125,21.9153868,24.8127439,26.8563298,28.7533461
0.166666667,22.2153295,25.4312654,27.1001724,28.9649637
0.208333333,22.3104872,25.3346077,27.259338,28.4326179
0.25,22.6124487,25.2950025,27.3123297,28.7532922
0.291666667,23.0233574,25.3298742,27.2204794,29.0925594
0.333333333,22.9879179,25.7684155,27.3360211,29.0763851
0.375,23.1893122,25.9672274,27.6925794,29.3679793
0.416666667,23.6417763,25.9248227,27.6877144,29.3673821
0.458333333,23.9244505,26.2119138,27.6254201,29.1125513
0.5,24.1686976,26.1057136,27.624569,29.1379295
0.541666667,24.4492468,26.1832831,27.826036,29.3225514
0.583333333,24.2175195,26.3449039,27.9700037,29.4977435
0.625,24.637506,26.5664811,28.1347702,29.7265073
0.666666667,24.8222403,26.5650989,28.4674243,30.0406671
0.708333333,25.0386179,26.9879737,27.9018905,29.7722817
0.75,25.1497698,26.7946553,28.2019752,30.318453
0.791666667,25.022865,26.7339827,28.4022639,30.0300354
0.833333333,25.3185447,26.9672449,28.6175129,30.1433368
0.875,25.5315447,27.1629936,28.6429415,30.4474324
0.916666667,25.7692931,27.2226073,28.8062484,30.4352554
0.958333333,25.4350462,27.2821732,28.8605639,30.6376017
1,25.9791026,27.0376297,28.9417659,30.7040029
1.04166667,25.9954617,27.4010757,29.077988,30.9045887
1.08333333,26.4180071,27.6579403,29.1726705,31.142992
1.125,26.2132168,28.1158998,29.3828743,31.1818234
1.16666667,26.7210904,28.2024034,29.4691085,31.5644463
1.20833333,26.3910007,28.0624607,29.8549025,31.3689225
1.25,26.8155761,28.0878618,29.9002984,31.679786
1.29166667,26.5924574,28.2321714,29.6961445,31.7979922
1.33333333,26.9103206,28.3637543,30.094171,32.0863327
1.375,27.1129013,28.4654337,30.0929301,31.8889397
1.41666667,27.2391077,28.6522328,30.7576875,32.2401313
1.45833333,27.1226242,28.7622182,30.4544849,32.3630415
1.5,27.065646,28.7651567,30.8652177,32.5346843
1.54166667,27.6975601,29.1236167,31.0691487,32.7097836
1.58333333,27.6409322,29.2210725,31.3757131,32.7229893
1.625,27.5802691,29.5034885,31.6143369,33.069603
1.66666667,27.9119495,29.5854619,31.4872671,32.9003766
1.70833333,28.2573231,29.9802078,31.6413596,33.185717
1.75,28.2641722,30.0521597,31.7159273,33.5640056
1.79166667,28.3037802,29.9501802,32.1056555,33.6460439
1.83333333,28.5023691,30.4054556,32.3770938,33.6997142
1.875,28.6092242,30.5812727,32.3441651,34.0247534
1.91666667,29.0723335,30.442077,32.7617114,34.0440492
1.95833333,28.8596659,30.967987,32.8860045,34.1271942
2,29.0199198,31.034977,32.9029258,34.5293959
2.04166667,29.434875,31.3832079,33.0744662,34.4604259
2.08333333,29.4449775,31.3614766,33.4074943,34.5931467
2.125,29.5367439,31.7797338,33.2548639,35.025436
2.16666667,29.6739348,31.733493,33.3738902,34.7871791
2.20833333,29.8977083,31.9996053,33.682579,34.964231
2.25,30.2010119,32.0044889,33.7525587,35.5462913
2.29166667,30.4891951,32.1923432,33.6587371,35.3985038
2.33333333,30.411481,32.6170338,33.8652628,35.5578032
2.375,30.7912131,32.7439346,34.3336725,35.9994871
2.41666667,30.7309044,32.9109383,34.5536324,36.3238411
2.45833333,31.0832721,32.8382642,34.3840431,36.5018817
2.5,31.1191258,32.8306106,34.57248,36.6147687
2.54166667,31.3671041,33.2354774,34.7376947,37.0069209
2.58333333,31.7283797,33.2457544,35.0727941,37.0666928
2.625,31.7111667,33.5436686,35.2651025,37.393211
2.66666667,32.1906407,33.6614413,35.2531681,37.6443438
2.70833333,32.0833509,34.1381684,35.6337919,38.0200621
2.75,32.3638956,34.0087954,35.945077,38.2592848
2.79166667,32.6966992,34.3315262,36.1701511,38.5432341
2.83333333,32.9250026,34.4322692,36.3733315,39.0447847
2.875,33.1107889,34.6919024,36.6461498,39.1124327
2.91666667,32.9865725,35.1005536,36.8747737,39.4224838
2.95833333,33.3737624,35.1914463,36.8776049,39.829663
3,33.4698467,35.3618535,37.5259361,40.3784291
3.04166667,33.6384767,35.53051,37.7578711,40.5228138
3.08333333,33.9007723,35.6524677,37.9673748,41.202809
3.125,34.0739691,35.9766771,38.2422461,41.4320723
3.16666667,34.1259034,35.9783227,38.562664,41.5598248
3.20833333,34.0661715,35.9104219,38.87426,42.1138978
3.25,34.1128141,35.9340073,38.6858189,42.2453451
3.29166667,34.3187314,36.2937717,39.0676158,42.3817659
3.33333333,34.0861835,36.1605112,39.131778,42.7015516
3.375,34.0942217,36.3205655,39.5393748,43.0421067
3.41666667,33.9851487,36.6441593,39.1583043,42.8359183
3.45833333,33.8728973,36.3926743,39.5174332,42.9919847
3.5,34.0704982,36.5560125,39.3139207,43.2636916
3.54166667,33.9369959,36.5661457,39.563789,43.2752457
3.58333333,33.9187857,36.6912377,40.0715862,43.2391647
3.625,33.9723844,36.3770123,39.8838172,43.3910182
3.66666667,33.3338831,36.743296,39.9559966,43.0678764
3.70833333,33.5186018,36.5752396,39.9758884,43.3213453
3.75,33.577437,36.6574257,40.2573245,43.1767025
3.79166667,33.768405,36.4647888,39.9148473,43.1732309
3.83333333,33.577882,36.6147842,40.2912129,43.1049077
3.875,33.7093543,36.6360927,40.5641788,42.5208944
3.91666667,33.7336689,37.0318676,40.1798355,43.1748246
3.95833333,33.8807159,36.910575,40.525734,43.1078042
4,33.8711552,37.3932048,40.1577125,42.9417187
4.04166667,33.788893,37.2754641,40.3818938,42.6304277
4.08333333,33.7860718,37.1853143,40.4330283,42.8529079
4.125,34.3224886,37.3388084,40.3774471,42.5438071
4.16666667,34.1021236,37.4355538,40.2570626,42.6944419
4.20833333,34.0679902,37.560112,40.3293697,42.5454851
4.25,34.2872523,37.4190423,40.530334,42.3195543
4.29166667,34.4631048,37.4995954,40.5029732,42.5545385
4.33333333,34.3881848,37.9023095,40.7406612,42.4091766
4.375,34.6470036,37.8558527,40.3996814,41.9704134
4.41666667,34.6724876,38.1116404,40.3205615,42.1151254
4.45833333,35.2270786,38.0398648,40.2581332,41.9388927
4.5,35.0449784,38.0816735,40.5510341,41.8205298
4.54166667,35.0363292,38.1793329,40.0532707,41.926182
4.58333333,35.3145824,38.1808509,40.3533476,41.5667293
4.625,35.4967574,38.1319543,40.4008588,41.5292379
4.66666667,35.2563783,38.2298344,40.0997138,41.6771866
4.70833333,35.4889881,38.2564795,39.9562694,41.3261364
4.75,35.5112231,37.9345823,39.8219187,41.3773873
4.79166667,35.6852848,38.3672239,39.7453596,41.240745
4.83333333,35.7792195,38.0881659,40.0276675,41.289906
4.875,35.9044827,37.997172,39.8138243,41.3574747
4.91666667,36.2035302,38.2598237,39.6200988,40.9794847
4.95833333,36.168072,38.0619688,39.4209352,41.0658763
5,36.1193368,38.317211,39.605718,41.2526598
5.04166667,36.0015668,38.1301981,39.389578,41.0773348
5.08333333,36.3863667,38.2141941,39.4147695,40.7576245
5.125,36.1523159,37.9733469,39.4551226,40.8756251
5.16666667,36.0464995,37.818307,39.5278262,40.7655108
5.20833333,36.3616955,37.8259847,39.2408721,40.8980913
5.25,36.3910818,37.9202187,39.3282912,40.9390356
5.29166667,36.5457163,38.107652,39.3502509,40.9041911
5.33333333,36.3874755,37.7944348,39.2625742,41.1940187
5.375,36.3216711,38.0839105,39.4477021,41.0071348
5.41666667,36.6729834,37.9343634,38.9993908,40.9628092
5.45833333,36.4623932,38.0905577,39.4611958,41.1760354
5.5,36.1915239,37.5941034,39.1973366,41.1617594
5.54166667,36.532557,37.8568383,39.3025119,41.2102687
5.58333333,36.4172186,37.6316938,39.4944102,41.4457087
5.625,36.2757818,37.6585799,39.5189113,41.3958325
5.66666667,36.7894693,37.6719823,39.502172,41.5223094
5.70833333,36.5877913,37.9860407,39.4538819,41.6854483
5.75,36.4598888,38.0267376,39.6344198,41.5114196
5.79166667,36.5726474,37.8099396,39.5640518,41.8904377
5.83333333,36.4578146,38.1302084,39.784644,41.7683092
5.875,36.6088639,37.9086389,39.4974554,42.0179443
5.91666667,36.3749959,38.1478462,39.9405329,41.9523251
5.95833333,36.4052961,38.1512027,39.8505811,42.1751141
6,36.4786082,38.0773935,39.8222838,41.8513399
6.04166667,36.5909611,38.1491784,40.4477797,42.3446107
6.08333333,36.3590992,38.4737812,40.2883907,42.2551077
6.125,36.7351572,38.2015236,40.6973376,42.2835154
6.16666667,36.7854546,38.3368189,40.6656599,42.4296562
6.20833333,36.6853158,38.6399593,40.5085046,42.5420047
6.25,36.6405745,38.500216,40.6618712,42.6697764
6.29166667,36.571543,38.7093226,40.7239186,42.8056447
6.33333333,36.7752025,38.7818925,40.9570285,42.9571935
6.375,36.4178827,38.5301309,40.8019226,42.7763814
6.41666667,36.3088723,39.002248,41.1058086,42.6678227
6.45833333,36.7915764,38.9994945,40.860687,42.9278285
6.5,36.6695753,38.8118093,40.9564616,43.2030145
6.54166667,36.4923612,39.1577074,41.0376246,42.8769085
6.58333333,36.6079531,39.0443706,41.2707568,43.1263254
6.625,36.6399599,39.0048412,41.2038025,43.0534519
6.66666667,36.135262,38.9027309,41.0820262,43.2889969
6.70833333,36.2722605,38.7943268,40.8708973,43.2101099
6.75,36.3186755,38.6550521,41.0172067,43.0065711
6.79166667,35.9539562,38.4222905,40.9553405,43.0310869
6.83333333,35.81183,38.4177219,40.5366116,42.6212655
6.875,35.6098094,38.0365979,40.3677519,42.6283176
6.91666667,35.4841745,38.0706523,40.2644357,42.7344805
6.95833333,35.1560361,37.6423876,39.932484,42.7273827
7,35.2765652,37.5193033,39.894055,42.3533035
7.04166667,34.8208579,37.4497988,39.5329435,42.2280826
7.08333333,34.6086093,37.0079135,39.2408336,42.157595
7.125,34.5526114,36.6309272,39.2214955,42.0283832
7.16666667,33.2245458,36.6164227,39.3011601,42.0785958
7.20833333,30.3732522,36.434482,38.8401652,42.2154378
7.25,28.1455641,36.6204788,38.8390568,41.7060333
7.29166667,29.9211354,36.2688367,38.9213955,41.7048737
7.33333333,32.9905859,36.4123317,38.8950964,41.8727706
7.375,34.1982961,36.4828331,38.6367464,41.6193626
7.41666667,34.6267966,36.5898566,38.915958,42.0601009
7.45833333,34.6829744,36.8556912,39.1266365,42.1185321
7.5,34.7108426,36.9841866,39.197641,42.3600652
7.54166667,35.2012218,37.0844598,39.4303153,42.8041193
7.58333333,35.3736954,37.580717,39.786587,42.9279312
7.625,35.8617155,37.5356897,40.0796135,43.1972268
7.66666667,35.7494987,37.8732553,40.3931898,43.5116036
7.70833333,36.3604774,38.0766574,40.8490654,43.9378666
7.75,36.3118083,38.543906,41.0777186,44.231501
7.79166667,36.5134769,38.8551859,41.3683379,44.4410896
7.83333333,36.9333823,38.8962843,41.9811866,44.987721
7.875,37.1550385,39.4696651,42.2892479,45.0025019
7.91666667,37.2717619,39.2432331,42.3235068,45.6341022
7.95833333,37.2830587,39.9920101,42.7439204,45.9777834
8,37.3602567,39.6637117,43.0542827,46.2691822
8.04166667,37.8571587,40.1463943,43.5093067,46.3779568
8.08333333,37.6746434,40.2681704,43.6204445,46.5745507
8.125,37.6335677,40.3688897,43.9167951,46.9741061
8.16666667,38.0849541,40.7464161,44.0030471,46.868424
8.20833333,38.2958362,40.9494695,43.8438651,46.9310683
8.25,37.9607898,40.6650825,44.1699997,46.8397138
8.29166667,38.248736,41.0860848,44.1201943,46.8904722
8.33333333,38.2044953,40.9370117,44.2237555,46.8884073
8.375,38.2486832,41.3410181,44.4919704,46.952605
8.41666667,37.8640602,41.1832899,44.5164273,46.7515966
8.45833333,38.1209157,41.472503,44.2771112,46.7941546
8.5,38.346127,41.6146972,44.4810668,46.4902358
8.54166667,38.3357187,41.3788397,44.5832028,46.3504201
8.58333333,38.2819764,41.707173,44.5482719,46.6545365
8.625,38.2279764,41.7045428,44.5958335,46.70858
8.66666667,38.4595354,41.8025363,44.2726729,46.1715548
8.70833333,38.3934062,41.5451698,44.6760897,46.0285578
8.75,38.4340822,41.827958,44.2484463,46.118322
8.79166667,38.6630492,41.5736478,44.2103273,45.8679421
8.83333333,38.7992471,41.7572489,43.9273972,45.9960971
8.875,38.9062654,41.8165257,44.0621265,45.5216982
8.91666667,38.8949618,41.59157,44.0263134,45.2539041
8.95833333,38.6072728,42.0298883,43.9331133,45.0807398
9,38.9997391,41.7062704,43.6772538,44.7947867
9.04166667,38.8699166,42.1079425,43.5995344,44.703159
9.08333333,39.0441748,41.8270696,43.5724189,44.7416841
9.125,39.2116108,41.7412835,43.3652783,44.7416433
9.16666667,39.2922397,41.6806122,43.3917145,44.4602276
9.20833333,39.1650571,41.6243374,42.9710632,44.5468477
9.25,39.4419299,41.6450426,43.1205429,44.6295746
9.29166667,39.2850359,41.670339,42.7642284,44.316619
9.33333333,39.534842,41.4581473,42.8077013,43.635694
9.375,39.6871293,41.7754421,42.6264084,44.1712532
9.41666667,39.4957052,41.4401106,42.7093463,43.8000509
9.45833333,39.2783822,41.2391815,42.6198091,44.0000231
9.5,39.5113086,41.3544995,42.5255135,43.6175003
9.54166667,39.7121398,41.3889276,42.493061,43.7667993
9.58333333,39.6880035,40.9961559,42.4378282,43.8261644
9.625,39.2739776,41.2661288,42.4197976,43.7787997
9.66666667,39.5147085,41.2589648,41.8716911,43.8615275
9.70833333,39.5778019,40.9290093,42.1338788,43.8098337
9.75,39.5268757,40.8525937,42.0786148,43.7280811
9.79166667,39.5260461,40.9933587,42.1381978,44.1266056
9.83333333,39.7688716,40.842037,42.1750171,43.9559093
9.875,39.2829589,40.8537441,41.984815,44.1066216
9.91666667,39.534298,40.7098974,41.9344669,43.7662855
9.95833333,39.2667446,40.6169448,42.3346447,44.045102
10,39.2579476,40.4237322,41.9440858,43.9158052
""",
"""Time,S01,S02,S03,S04
0,0.522096926,0.909993458,1.24604518,1.51001234
0.0416666667,0.570330121,0.97549391,1.32140494,1.58177557
0.0833333333,0.631783016,1.02192202,1.35404294,1.59767112
0.125,0.6651646,1.06714046,1.41016106,1.62554333
0.166666667,0.718963003,1.08716529,1.38731647,1.67112169
0.208333333,0.734364063,1.10359359,1.39714155,1.66235767
0.25,0.761549579,1.11359009,1.43555382,1.66799597
0.291666667,0.768647365,1.12504125,1.37779479,1.64503199
0.333333333,0.749692662,1.13134391,1.38756067,1.60939635
0.375,0.752376909,1.10292651,1.34694689,1.56094356
0.416666667,0.753988247,1.07660592,1.32479039,1.49186279
0.458333333,0.784468331,1.04160519,1.28375034,1.43532309
0.5,0.718075733,0.992395928,1.20621345,1.41092001
0.541666667,0.732031824,0.984038785,1.16756986,1.34391466
0.583333333,0.708553357,0.958755947,1.09896701,1.2709846
0.625,0.664905043,0.923737083,1.05242425,1.18255553
0.666666667,0.660119279,0.850102248,0.970650438,1.14709834
0.708333333,0.648985142,0.790575087,0.923245517,1.05883771
0.75,0.599450613,0.780248281,0.868992534,0.968614823
0.791666667,0.61542087,0.716818079,0.830390442,0.900434561
0.833333333,0.57892276,0.678229833,0.745754233,0.860983192
0.875,0.574766689,0.655907037,0.669760079,0.775617563
0.916666667,0.528959532,0.594186848,0.649984828,0.723695609
0.958333333,0.539481086,0.56313323,0.624669764,0.679540607
1,0.504459752,0.553151823,0.58009015,0.627224927
1.04166667,0.525553276,0.492860074,0.556072269,0.578211129
1.08333333,0.494927737,0.489460679,0.521371196,0.559894754
1.125,0.487889202,0.470419376,0.491758898,0.54957945
1.16666667,0.493286618,0.438484047,0.451040062,0.475835743
1.20833333,0.464257633,0.421238996,0.462188041,0.475642899
1.25,0.411149211,0.41400968,0.432170339,0.464471935
1.29166667,0.414999735,0.385249484,0.440513201,0.454728014
1.33333333,0.356135869,0.366321254,0.386268258,0.412275253
1.375,0.338894179,0.350414746,0.411442879,0.424102467
1.41666667,0.327632938,0.323396456,0.393039609,0.4687612
1.45833333,0.294151282,0.323153391,0.390770739,0.430520387
1.5,0.247694611,0.282715229,0.37711027,0.458812422
1.54166667,0.188383864,0.239876187,0.357112715,0.433664502
1.58333333,0.150921545,0.251001208,0.338170301,0.436331944
1.625,0.0962149683,0.213323322,0.324090055,0.443029847
1.66666667,0.0455701042,0.166693022,0.327414914,0.470875039
1.70833333,-0.00149856747,0.121387468,0.318247563,0.411803871
1.75,-0.0448594696,0.100849119,0.268088775,0.41045232
1.79166667,-0.115989413,0.0826442854,0.271704826,0.417352083
1.83333333,-0.159386921,0.0459257091,0.228442515,0.440995354
1.875,-0.193802559,0.00329032211,0.229415829,0.429106278
1.91666667,-0.237292021,-0.0338210716,0.187683708,0.423245547
1.95833333,-0.267665897,-0.0645995014,0.194250853,0.416326758
2,-0.310416695,-0.0676690796,0.16797229,0.443536768
2.04166667,-0.340993889,-0.0833911485,0.161509602,0.416361915
2.08333333,-0.380684532,-0.106579786,0.150859978,0.426178286
2.125,-0.385010998,-0.115631887,0.160811347,0.435477915
2.16666667,-0.383604807,-0.101702014,0.182917508,0.439091605
2.20833333,-0.375790884,-0.112662474,0.178764603,0.470395649
2.25,-0.335508258,-0.0839507629,0.205874164,0.458509344
2.29166667,-0.332649353,-0.0357183411,0.24626481,0.511434064
2.33333333,-0.288401704,-0.00255870272,0.261101638,0.52741041
2.375,-0.237538388,0.0653931836,0.300785938,0.592524257
2.41666667,-0.15095643,0.12087967,0.374662036,0.643516601
2.45833333,-0.0813547904,0.174922511,0.4450414,0.714268436
2.5,0.00531731127,0.253377136,0.493366697,0.79967777
2.54166667,0.121522096,0.357901779,0.580279939,0.874995678
2.58333333,0.20482309,0.452257543,0.699535879,0.939006127
2.625,0.320377433,0.557337177,0.755322687,1.03603238
2.66666667,0.459247295,0.674399185,0.86825629,1.14627741
2.70833333,0.575938673,0.787535904,0.949535303,1.24426762
2.75,0.686751749,0.902591954,1.10130108,1.34643226
2.79166667,0.833890549,1.00621412,1.20128146,1.45320739
2.83333333,0.916395048,1.13069128,1.31614266,1.54614893
2.875,1.04124548,1.22837388,1.42963477,1.65280888
2.91666667,1.16018416,1.31748618,1.52613757,1.76843725
2.95833333,1.22438272,1.41113212,1.61724016,1.85318264
3,1.27791649,1.47799814,1.65510003,1.93318724
3.04166667,1.32181861,1.51684369,1.74831691,1.98513468
3.08333333,1.33536131,1.56176336,1.77077067,2.03019538
3.125,1.35515112,1.57072848,1.79527518,2.06271304
3.16666667,1.31794815,1.56650614,1.80645375,2.07941851
3.20833333,1.31719708,1.53454543,1.76910788,2.04913315
3.25,1.27382946,1.50110152,1.7374669,2.01647169
3.29166667,1.22043181,1.44358781,1.67592407,1.94395195
3.33333333,1.13959858,1.38722389,1.64946326,1.91363158
3.375,1.07061462,1.3066689,1.58391043,1.83866973
3.41666667,0.998598811,1.22316439,1.50421888,1.76135374
3.45833333,0.908603826,1.13541267,1.37952075,1.64312083
3.5,0.823610067,1.03664103,1.27709604,1.55840878
3.54166667,0.751413183,0.960382569,1.22039666,1.47737496
3.58333333,0.646862651,0.845475508,1.09683113,1.35377259
3.625,0.570755783,0.760989524,1.01592829,1.242921
3.66666667,0.488012088,0.692787853,0.90582209,1.1312285
3.70833333,0.394019413,0.592638221,0.800065807,1.05709916
3.75,0.310005374,0.474414354,0.748222326,0.9259083
3.79166667,0.203870111,0.398738569,0.618821898,0.838778475
3.83333333,0.158173241,0.342672622,0.55107457,0.728003785
3.875,0.0845675373,0.230188778,0.475702291,0.645476888
3.91666667,0.0201963298,0.183795497,0.405426177,0.569515799
3.95833333,-0.0370899165,0.175672795,0.33866651,0.490547506
4,-0.0902600843,0.106971626,0.315045272,0.451327536
4.04166667,-0.111567654,0.0559603913,0.259781313,0.374891892
4.08333333,-0.147448997,0.0326533023,0.204030821,0.363606917
4.125,-0.150757383,-0.0057312341,0.198163067,0.307717361
4.16666667,-0.174301493,-0.00266151034,0.196115838,0.288764923
4.20833333,-0.194448147,-0.00805462611,0.159508489,0.279165759
4.25,-0.175184059,-0.00156641378,0.189565022,0.299625013
4.29166667,-0.170378489,0.0146907685,0.155926311,0.319019958
4.33333333,-0.160272814,0.024496519,0.208290508,0.314988473
4.375,-0.154398504,0.064972228,0.23509714,0.321992266
4.41666667,-0.136905295,0.0864189399,0.24632251,0.388447896
4.45833333,-0.117228548,0.116026957,0.277612126,0.4331778
4.5,-0.11370341,0.165362953,0.300952085,0.455262878
4.54166667,-0.0913642144,0.19464695,0.352422692,0.535469706
4.58333333,-0.0424796245,0.232080257,0.409762445,0.593085163
4.625,-0.0195151781,0.252676442,0.451898396,0.606958214
4.66666667,-0.00626934194,0.295548936,0.478133519,0.685810815
4.70833333,0.00861820742,0.301724473,0.503359069,0.732579156
4.75,0.0710132433,0.332215068,0.568422464,0.784034348
4.79166667,0.0613594618,0.347323216,0.631200734,0.829234706
4.83333333,0.0830816641,0.386583315,0.627301473,0.872042691
4.875,0.0790481106,0.404635889,0.656387673,0.909109443
4.91666667,0.103512284,0.414940844,0.671256546,0.917757282
4.95833333,0.116918583,0.432897533,0.709210213,0.953691328
5,0.122839568,0.472487441,0.704947639,0.978639505
5.04166667,0.146271781,0.446023625,0.721774126,1.003221
5.08333333,0.166947663,0.463194018,0.758045478,1.01133982
5.125,0.159889269,0.442851258,0.749186594,1.03377805
5.16666667,0.181903013,0.469603259,0.768824637,1.03828612
5.20833333,0.176140311,0.49962707,0.750647794,1.06195404
5.25,0.22897833,0.485813064,0.772834186,1.06040836
5.29166667,0.224955223,0.501727727,0.79468843,1.06183429
5.33333333,0.273267086,0.50934567,0.758416109,1.06095744
5.375,0.276413069,0.534385582,0.767592599,1.00465164
5.41666667,0.294926362,0.563834369,0.801613438,1.04658636
5.45833333,0.358767247,0.559926333,0.800373345,1.03850429
5.5,0.368506557,0.63220537,0.809068895,1.03642271
5.54166667,0.419259659,0.615816795,0.814386438,1.03568208
5.58333333,0.477365776,0.678034725,0.836918563,1.06306263
5.625,0.532510896,0.680780713,0.84838557,1.07386825
5.66666667,0.56490887,0.69481505,0.885625275,1.05590626
5.70833333,0.629696979,0.743510283,0.918146944,1.04538146
5.75,0.651435679,0.779243791,0.941119185,1.04463108
5.79166667,0.72580884,0.831351944,0.952967573,1.08306765
5.83333333,0.745137723,0.85912339,0.981380014,1.08520651
5.875,0.786859756,0.889053213,0.980129669,1.09941177
5.91666667,0.830861313,0.944449507,1.01041456,1.09722726
5.95833333,0.843043511,0.939638841,1.03381144,1.10202856
6,0.894182633,0.938311468,1.05520322,1.1002271
6.04166667,0.928283496,0.978149677,1.05007801,1.09733504
6.08333333,0.92085121,0.983137017,1.04297814,1.11865645
6.125,0.895885832,0.982882027,1.05677853,1.10138282
6.16666667,0.885361511,0.955980292,1.0510854,1.07692435
6.20833333,0.883131915,0.956511143,1.02890705,1.07360915
6.25,0.851174363,0.888263365,1.00579702,1.03759225
6.29166667,0.803985107,0.879354856,0.973523666,1.03455964
6.33333333,0.740571428,0.849515177,0.937440243,0.96743983
6.375,0.67172042,0.803292212,0.86248004,0.961779219
6.41666667,0.651681202,0.731172089,0.823050192,0.890474545
6.45833333,0.563741123,0.659587792,0.750360106,0.841077299
6.5,0.484632996,0.580389237,0.694165128,0.786927374
6.54166667,0.411735395,0.531249356,0.629119318,0.712023817
6.58333333,0.30838609,0.446821169,0.543238636,0.66246251
6.625,0.224209405,0.367218178,0.445675571,0.608031265
6.66666667,0.128133277,0.271431212,0.40713671,0.514693576
6.70833333,0.0460515553,0.17447754,0.330696768,0.451928564
6.75,-0.0434465,0.097324321,0.236380259,0.407096949
6.79166667,-0.1208131,0.0386548458,0.187363927,0.37375558
6.83333333,-0.199995355,-0.0414962467,0.115779201,0.312227851
6.875,-0.26930279,-0.116513414,0.0765971746,0.274813302
6.91666667,-0.314557741,-0.159069163,0.00728202099,0.23689016
6.95833333,-0.352453474,-0.169585057,-0.0134936439,0.193767813
7,-0.398662994,-0.26018031,-0.082073896,0.179225476
7.04166667,-0.433295097,-0.268764608,-0.0905670094,0.177264181
7.08333333,-0.436436615,-0.26368728,-0.100232929,0.17516508
7.125,-0.47179677,-0.286934598,-0.0944859731,0.202783911
7.16666667,-0.577066836,-0.297097097,-0.0772417365,0.248332434
7.20833333,-0.836856642,-0.238668512,-0.0353710081,0.281172177
7.25,-0.973879777,-0.195360829,0.0132711941,0.348136517
7.29166667,-0.77523243,-0.160159075,0.0777725951,0.366361077
7.33333333,-0.426636049,-0.108397272,0.121581376,0.454668355
7.375,-0.288798564,-0.0349160063,0.206018137,0.527035236
7.41666667,-0.206250779,0.00876563146,0.283177939,0.618610052
7.45833333,-0.138660709,0.0867861154,0.364729051,0.729450212
7.5,-0.0589508298,0.165076525,0.457283178,0.827088019
7.54166667,-0.0116382885,0.281894298,0.56770071,0.918548271
7.58333333,0.107382378,0.340996144,0.651836819,1.0347701
7.625,0.153807235,0.442530478,0.77555145,1.11963773
7.66666667,0.252183957,0.524572327,0.851546808,1.25123357
7.70833333,0.306504197,0.596259067,0.953895052,1.35153683
7.75,0.374692676,0.650732672,1.02073879,1.40953816
7.79166667,0.457565373,0.761824881,1.12777018,1.49656231
7.83333333,0.503026701,0.821910707,1.1843098,1.56388884
7.875,0.543341156,0.878969079,1.25085383,1.64347191
7.91666667,0.610078419,0.952157477,1.32084821,1.69858195
7.95833333,0.634694929,1.00176448,1.36926998,1.74201518
8,0.672576677,1.02462462,1.42768272,1.78843812
8.04166667,0.667599044,1.03602046,1.42263478,1.80305661
8.08333333,0.70094952,1.05560957,1.45207861,1.80150798
8.125,0.710875164,1.09019037,1.45847686,1.81580385
8.16666667,0.694745946,1.06661251,1.4626991,1.78381317
8.20833333,0.706749969,1.06268752,1.44298615,1.77437308
8.25,0.712757624,1.03968108,1.45104343,1.74382817
8.29166667,0.694661566,1.03127204,1.40485326,1.68145891
8.33333333,0.637727035,1.03135484,1.38539702,1.63625247
8.375,0.652194201,1.01706677,1.32523256,1.54558301
8.41666667,0.656317744,0.96340899,1.27825981,1.50098789
8.45833333,0.608044955,0.918487732,1.20280584,1.42357239
8.5,0.606393413,0.884590719,1.13907114,1.35499921
8.54166667,0.569442695,0.862691691,1.10287449,1.28223923
8.58333333,0.569475346,0.821346128,1.06599528,1.19164575
8.625,0.566718214,0.780452644,0.998136226,1.09045657
8.66666667,0.535042407,0.768324868,0.968205861,1.04851065
8.70833333,0.514908654,0.711011298,0.890533416,0.971557865
8.75,0.493393432,0.687336661,0.825996936,0.889558183
8.79166667,0.506362457,0.681847232,0.800138494,0.818581961
8.83333333,0.508777713,0.662097526,0.751319871,0.765389092
8.875,0.477098766,0.646528583,0.743202886,0.709894545
8.91666667,0.47122166,0.624464937,0.707898157,0.625686621
8.95833333,0.465687087,0.588916637,0.634848169,0.611824018
9,0.469800622,0.572230765,0.625976821,0.568998111
9.04166667,0.485962699,0.554331162,0.578612034,0.519933045
9.08333333,0.45139092,0.53877034,0.547635996,0.515561016
9.125,0.437613815,0.511208657,0.503405052,0.495031377
9.16666667,0.423193491,0.521525243,0.50885169,0.493544064
9.20833333,0.403668024,0.479538045,0.501904389,0.460406273
9.25,0.35695826,0.462786784,0.479066352,0.459497811
9.29166667,0.377852401,0.44508193,0.432210027,0.431961623
9.33333333,0.342027067,0.42713922,0.437408617,0.44483651
9.375,0.292477183,0.389683553,0.386453126,0.427473112
9.41666667,0.256243691,0.366120589,0.336920656,0.40757909
9.45833333,0.220501066,0.288969238,0.328401546,0.399233788
9.5,0.16884379,0.251910012,0.326655729,0.419606024
9.54166667,0.100503791,0.228862496,0.287427899,0.398932131
9.58333333,0.0466937583,0.160291497,0.261165173,0.407919225
9.625,0.00761165544,0.1262678,0.233137177,0.38213802
9.66666667,-0.048381015,0.0710055965,0.207070403,0.387936734
9.70833333,-0.111734223,0.0305763728,0.171816772,0.369398897
9.75,-0.156492749,-0.00397710479,0.15899678,0.352832685
9.79166667,-0.19446412,-0.066633997,0.10355068,0.338723972
9.83333333,-0.268543301,-0.079720167,0.0857221142,0.363192531
9.875,-0.326806216,-0.0781905163,0.0892190273,0.369718674
9.91666667,-0.302968824,-0.139089901,0.0722717127,0.377225164
9.95833333,-0.355712761,-0.149560653,0.0834059631,0.373095232
10,-0.362443897,-0.154073111,0.0921488091,0.413451862
""",
"""Time,S01,S02,S03,S04
0,2.255986,3.07557367,3.65297143,4.14689884
0.0416666667,2.25180073,3.02696468,3.64557954,4.08831732
0.0833333333,2.26061564,3.00611014,3.62178236,4.04313593
0.125,2.2795271,3.03181606,3.60303759,3.9754155
0.166666667,2.32636045,3.03026858,3.55133475,3.96868879
0.208333333,2.29281877,2.99942508,3.45097577,3.99860263
0.25,2.33343362,3.01237571,3.53276277,3.94991887
0.291666667,2.35490086,2.97480025,3.44879188,3.92177733
0.333333333,2.30192472,3.02265412,3.42627117,3.88011585
0.375,2.31533013,2.97788233,3.45764007,3.85315211
0.416666667,2.32266436,2.97478794,3.34845287,3.82391381
0.458333333,2.41960134,2.88740984,3.41510869,3.78103426
0.5,2.31911916,2.93692476,3.22998361,3.74087867
0.541666667,2.34010501,2.89193782,3.32553678,3.74957213
0.583333333,2.32378486,2.89876937,3.24597193,3.66854926
0.625,2.35993598,2.83815645,3.22849244,3.68783373
0.666666667,2.31607458,2.78073493,3.17704504,3.68540362
0.708333333,2.30493819,2.86014606,3.21445726,3.65741584
0.75,2.34393518,2.7520479,3.23344061,3.59961672
0.791666667,2.33289463,2.7681596,3.10271355,3.65058494
0.833333333,2.37581143,2.75333425,3.14972245,3.60837952
0.875,2.30362873,2.76618534,3.11189544,3.59696655
0.916666667,2.28828357,2.72705908,3.04977131,3.56206915
0.958333333,2.29140905,2.68970191,3.06553741,3.55342801
1,2.27957538,2.61861523,3.08527582,3.52289086
1.04166667,2.18213419,2.61949898,3.08949795,3.51528517
1.08333333,2.24673094,2.63137537,3.11008401,3.54440031
1.125,2.25828945,2.55804733,3.06898743,3.48944894
1.16666667,2.22393568,2.57084915,3.0383549,3.56289176
1.20833333,2.18155568,2.6459085,3.00783982,3.53256868
1.25,2.15680175,2.59513707,3.0640639,3.46391146
1.29166667,2.22058882,2.56030841,3.04247313,3.48066062
1.33333333,2.21819425,2.58111849,3.0589569,3.51878166
1.375,2.22447196,2.55532394,2.91636486,3.52181507
1.41666667,2.18007604,2.55521827,3.07486852,3.48913842
1.45833333,2.14531037,2.67817127,3.11071682,3.49786226
1.5,2.1808918,2.59884903,3.06046908,3.49364277
1.54166667,2.15651171,2.54627471,3.04484344,3.44072687
1.58333333,2.18085079,2.62005778,3.05093146,3.44056195
1.625,2.14123644,2.58334836,3.06208359,3.5363081
1.66666667,2.13008838,2.5430036,3.0868183,3.42664549
1.70833333,2.10870353,2.62122233,3.07114921,3.44705167
1.75,2.12928749,2.61795505,3.06349542,3.39330221
1.79166667,2.15093366,2.65287891,3.10099063,3.47889368
1.83333333,2.12561242,2.64116585,2.99748838,3.43951819
1.875,2.229038,2.60281233,3.08236075,3.44066632
1.91666667,2.09894305,2.60532584,3.11968719,3.46619307
1.95833333,2.10364312,2.65314652,3.13137362,3.51975971
2,2.2041249,2.72310575,3.15506185,3.48695328
2.04166667,2.16353627,2.74232656,3.0595401,3.52830241
2.08333333,2.21908127,2.6784119,3.12504692,3.47517036
2.125,2.24426621,2.69265269,3.10965625,3.50067774
2.16666667,2.16226989,2.72802718,3.20341526,3.5368852
2.20833333,2.24978268,2.76779204,3.16023302,3.60603263
2.25,2.23708509,2.74994089,3.1366723,3.58470564
2.29166667,2.27429213,2.76161909,3.2175957,3.55213223
2.33333333,2.21532888,2.69780568,3.18518002,3.57226614
2.375,2.25197095,2.70635895,3.18733099,3.62571148
2.41666667,2.27910582,2.71860579,3.17575303,3.63294978
2.45833333,2.35857672,2.77421123,3.24282932,3.64220677
2.5,2.32257153,2.80403234,3.09878379,3.64423362
2.54166667,2.34965382,2.75307804,3.23921601,3.73398073
2.58333333,2.30168903,2.7556891,3.17431986,3.74066752
2.625,2.7841905,2.74345086,3.17918949,3.76290466
2.66666667,3.39188083,3.23356871,3.22670603,3.82833961
2.70833333,4.089137,3.89627207,3.73488007,3.82847525
2.75,4.57761849,4.53781093,4.41478622,4.40676129
2.79166667,4.96946084,5.05366004,5.08104918,5.12965229
2.83333333,5.28628076,5.45045933,5.65768779,5.88412678
2.875,5.52481632,5.81522984,6.0153194,6.36291014
2.91666667,5.50860627,5.89813023,6.32864548,6.77196092
2.95833333,5.36589521,5.95638055,6.47683018,7.11677588
3,5.18339528,5.76891021,6.42337754,7.30069546
3.04166667,4.80067564,5.45939446,6.29227926,7.22481357
3.08333333,4.29163569,5.05225307,6.04430986,7.00152916
3.125,3.75507112,4.5978648,5.52159257,6.71072383
3.16666667,3.14882428,4.00357271,5.06685025,6.29839797
3.20833333,2.53604801,3.48101136,4.47050678,5.68855768
3.25,2.007135,2.81754041,3.88241917,5.07334383
3.29166667,1.41430162,2.15951913,3.25358472,4.52456209
3.33333333,0.809845101,1.5615709,2.63518491,3.84648085
3.375,0.300966311,1.0761701,2.1913795,3.21706716
3.41666667,-0.00835817781,0.658244938,1.64179191,2.74197744
3.45833333,-0.276290411,0.354067778,1.19377441,2.2969463
3.5,-0.448718851,0.170077458,0.993213373,1.92908992
3.54166667,-0.540672855,0.0562142771,0.850641228,1.6712053
3.58333333,-0.544030138,0.0641455151,0.835889684,1.66885716
3.625,-0.246483746,0.224508759,0.932286706,1.66127348
3.66666667,0.000559649883,0.549632203,1.20397358,1.81212837
3.70833333,0.349025251,0.885743094,1.60805032,2.11342234
3.75,0.819899489,1.34275551,2.03656681,2.52335443
3.79166667,1.31028146,1.89110878,2.46376562,3.0150583
3.83333333,1.87991641,2.51739514,3.05433175,3.57411354
3.875,2.40519141,3.00156376,3.643037,4.1410826
3.91666667,2.83940567,3.52257848,4.16921651,4.6733709
3.95833333,3.30477702,4.03347099,4.69702746,5.27036673
4,3.82990925,4.46027333,5.16405385,5.7193824
4.04166667,4.10948699,4.80773764,5.59542549,6.09710419
4.08333333,4.26890933,5.0949532,5.81123805,6.34577854
4.125,4.42632779,5.30533079,6.02641234,6.57083224
4.16666667,4.46559481,5.33154759,6.10402149,6.60828615
4.20833333,4.45071252,5.25578317,5.98380028,6.60584681
4.25,4.23388426,5.13448472,5.8637083,6.37339364
4.29166667,4.09906496,4.90943763,5.58729857,6.06296642
4.33333333,3.78170416,4.59687313,5.22642964,5.76114488
4.375,3.38632526,4.17056246,4.71552442,5.29521559
4.41666667,2.93400575,3.68875055,4.31915969,4.73017308
4.45833333,2.52294272,3.27407968,3.86134642,4.21095293
4.5,2.09314679,2.7772538,3.28682118,3.67598848
4.54166667,1.63840108,2.30546132,2.76183587,3.1080552
4.58333333,1.21007968,1.88291422,2.34734512,2.65950535
4.625,0.882941443,1.49162644,1.89445592,2.20432229
4.66666667,0.606500772,1.26964785,1.61848863,1.95405165
4.70833333,0.391515261,1.02524086,1.41231091,1.68618182
4.75,0.288267318,0.885882579,1.29798001,1.59584062
4.79166667,0.26768012,0.879022321,1.28734114,1.51279508
4.83333333,0.297410756,0.927795736,1.26420978,1.67701862
4.875,0.419319225,1.10022216,1.40940555,1.89267004
4.91666667,0.689736884,1.26655025,1.64906254,2.06484237
4.95833333,0.924391225,1.67935801,2.03294918,2.42836952
5,1.23565212,1.87271153,2.4118753,2.83318397
5.04166667,1.70645901,2.30161948,2.76652073,3.27731596
5.08333333,2.09214419,2.73227839,3.16410583,3.63765211
5.125,2.48250872,3.10128129,3.57108377,4.09674511
5.16666667,2.85038239,3.37293742,3.90852465,4.48748593
5.20833333,3.14433351,3.8123953,4.19473237,4.80297498
5.25,3.48863065,4.01501984,4.43868005,5.03178961
5.29166667,3.75593479,4.2168568,4.72073416,5.18688928
5.33333333,3.91480065,4.37023139,4.77995601,5.2353589
5.375,4.05676686,4.40576954,4.81248407,5.24010236
5.41666667,4.08323222,4.44353335,4.73029025,5.11228082
5.45833333,4.01905297,4.24050088,4.56645085,4.93944794
5.5,3.91246594,4.16007984,4.42222655,4.67984866
5.54166667,3.70529157,3.88168626,4.10916413,4.34913338
5.58333333,3.48878579,3.60882669,3.79250899,3.99351888
5.625,3.15007293,3.25882328,3.41214509,3.68474219
5.66666667,2.8808037,2.89689118,3.02638482,3.31006228
5.70833333,2.52387912,2.52705441,2.69656555,2.90224146
5.75,2.12006582,2.21482907,2.2783863,2.57138796
5.79166667,1.85159495,1.92222573,2.00895658,2.33128094
5.83333333,1.44188568,1.56697571,1.78212114,2.02056281
5.875,1.12574366,1.37268039,1.67688015,1.92971924
5.91666667,0.965024552,1.12784916,1.45975122,1.88127271
5.95833333,0.765954165,1.02906454,1.39539591,1.92522883
6,0.641296124,1.01060994,1.44584174,2.06946195
6.04166667,0.678705477,1.00185798,1.649668,2.17575508
6.08333333,0.596460916,1.15689316,1.74132409,2.39264336
6.125,0.722199468,1.27105183,2.04243307,2.68076414
6.16666667,0.908710965,1.51754503,2.25807557,2.98864061
6.20833333,1.06596624,1.7828615,2.56774858,3.34401558
6.25,1.3105996,2.07006844,2.93375058,3.7662758
6.29166667,1.63854916,2.41860225,3.27078652,4.05314287
6.33333333,1.8527587,2.7503325,3.57155683,4.31924574
6.375,2.25830497,3.08882815,3.91613166,4.62940357
6.41666667,2.58475365,3.33011194,4.17665495,4.80913898
6.45833333,2.83828999,3.69421247,4.36146006,5.05211547
6.5,3.10216423,3.94842545,4.57008422,5.11517279
6.54166667,3.35616825,4.10073415,4.61359501,5.12012597
6.58333333,3.54245002,4.17841436,4.70576045,5.12712208
6.625,3.66822469,4.23737187,4.63637664,4.90807015
6.66666667,3.72651362,4.22310421,4.5936628,4.878201
6.70833333,3.69276311,4.23107369,4.46394331,4.70131958
6.75,3.72828886,4.03205306,4.23563888,4.43566716
6.79166667,3.68967052,3.86307925,4.04809406,4.12194011
6.83333333,3.54637545,3.75283835,3.82178527,3.95745931
6.875,3.37017753,3.53342939,3.55771049,3.71854015
6.91666667,3.14951004,3.24565903,3.29193866,3.48894979
6.95833333,2.9491402,3.07529358,3.1763156,3.37414526
7,2.68606057,2.87319687,2.92484004,3.23767101
7.04166667,2.42217097,2.62606189,2.7583715,3.19577909
7.08333333,2.28366332,2.42560117,2.57914917,3.07923802
7.125,2.08546972,2.37133502,2.63035425,3.11771197
7.16666667,1.60298438,2.20958194,2.61672628,3.24581714
7.20833333,0.687152457,2.2037966,2.59071906,3.42562209
7.25,0.0177571278,2.19464473,2.78282273,3.62817203
7.29166667,0.59398424,2.2306016,2.91192053,3.91150109
7.33333333,1.33403974,2.27935879,3.13488576,4.14789914
7.375,1.6951955,2.47594315,3.39982023,4.42940668
7.41666667,1.84439381,2.5855534,3.6244986,4.67678529
7.45833333,1.96769192,2.74275034,3.74618231,5.04134755
7.5,2.09674958,3.00351372,4.05684934,5.23051383
7.54166667,2.28210466,3.18907013,4.27464631,5.43065763
7.58333333,2.42845604,3.44283526,4.40345305,5.62673929
7.625,2.56299846,3.58479496,4.63805916,5.7324612
7.66666667,2.74968232,3.7341561,4.74243409,5.73055438
7.70833333,2.99204776,3.95849962,4.84107871,5.715716
7.75,3.12547228,3.96392071,4.88392739,5.66405622
7.79166667,3.24874872,4.01985087,4.87772881,5.56171556
7.83333333,3.27882039,4.00402146,4.75611473,5.4026179
7.875,3.34764539,4.10795949,4.68759561,5.26669399
7.91666667,3.33182123,3.88676448,4.47377407,4.99759197
7.95833333,3.29533339,3.84500136,4.3631366,4.82938775
8,3.23492498,3.66392777,4.08993096,4.45043849
8.04166667,3.11661089,3.44854011,3.90996698,4.25243044
8.08333333,2.97829569,3.2734339,3.69376563,4.0249038
8.125,2.79316221,3.05198149,3.48542551,3.80292313
8.16666667,2.57926495,2.82321163,3.27055035,3.57730667
8.20833333,2.45776854,2.67282329,3.08759117,3.55952439
8.25,2.2143846,2.44827827,2.92788568,3.41996331
8.29166667,2.03952419,2.30090551,2.81265156,3.36262793
8.33333333,1.80010215,2.20699515,2.83000836,3.42180814
8.375,1.66535307,2.13130602,2.77030519,3.42546566
8.41666667,1.53419337,2.07245575,2.76124684,3.524329
8.45833333,1.42583948,2.03362022,2.82743036,3.64677985
8.5,1.32531622,2.0924959,2.94519839,3.80165291
8.54166667,1.24206925,2.11387504,2.97402921,3.94110286
8.58333333,1.30143301,2.17946239,3.18390394,4.07722267
8.625,1.35624735,2.32872243,3.40198517,4.32171142
8.66666667,1.4403726,2.4734779,3.54986031,4.46364925
8.70833333,1.56434655,2.57147985,3.69063733,4.48771748
8.75,1.68773155,2.7837046,3.8765675,4.63402579
8.79166667,1.77488696,3.03305525,4.01274263,4.67593059
8.83333333,2.03295007,3.19604151,4.07607227,4.71445761
8.875,2.13061093,3.29434108,4.20331229,4.67572376
8.91666667,2.34722668,3.48705701,4.26401681,4.60358848
8.95833333,2.54075108,3.60645806,4.20399822,4.47218658
9,2.68699902,3.6382411,4.26146352,4.31433177
9.04166667,2.88407286,3.72058611,4.08511567,4.156147
9.08333333,2.94496602,3.72992757,3.99626574,4.01696233
9.125,2.94677152,3.58345493,3.82899554,3.7802564
9.16666667,3.02474123,3.52909393,3.64056082,3.54042014
9.20833333,3.01652364,3.46432298,3.4820213,3.33033508
9.25,2.99366156,3.3735463,3.29885635,3.11015106
9.29166667,3.0272678,3.23935331,3.12979396,3.01944475
9.33333333,2.82595131,3.07186321,2.91009156,2.83495551
9.375,2.69457677,2.81253043,2.77431408,2.70540404
9.41666667,2.66675624,2.68855771,2.57671484,2.65090635
9.45833333,2.52936143,2.58552566,2.44732128,2.6859515
9.5,2.38105714,2.3025089,2.43375048,2.70467486
9.54166667,2.17294984,2.15619552,2.32656159,2.68652666
9.58333333,2.11570317,2.14675098,2.31556767,2.81989733
9.625,1.97975499,2.08305745,2.30041662,2.89773711
9.66666667,1.87517472,1.95790725,2.36867185,2.99205964
9.70833333,1.77747292,1.9932355,2.42299234,3.18550973
9.75,1.73878542,2.04595297,2.51321374,3.33431999
9.79166667,1.6403802,2.02206476,2.63597813,3.52042283
9.83333333,1.69876288,2.10405007,2.73837964,3.62235287
9.875,1.69066772,2.21552643,2.92072957,3.72523491
9.91666667,1.75743782,2.26621073,3.07497179,3.86303752
9.95833333,1.81732844,2.34881259,3.11828805,3.91425755
10,1.88839651,2.54720322,3.33567493,4.0685134
""",
"""Time,S01,S02,S03
0,0.624736005,1.22930915,1.63175235
0.0416666667,0.636877791,1.22877893,1.64677899
0.0833333333,0.682313868,1.22085712,1.6101089
0.125,0.702950906,1.25219773,1.60217713
0.166666667,0.66726742,1.27567984,1.60120792
0.208333333,0.720399695,1.24546265,1.57774883
0.25,0.736196448,1.23600242,1.56868761
0.291666667,0.707194965,1.23863165,1.54365494
0.333333333,0.720161653,1.19770471,1.59236629
0.375,0.756339142,1.26313983,1.55760733
0.416666667,0.697012013,1.22412058,1.55443701
0.458333333,0.702563036,1.16633315,1.50679276
0.5,0.711780678,1.15871744,1.51547625
0.541666667,0.752622967,1.16666323,1.52597701
0.583333333,0.739106344,1.1452768,1.47911326
0.625,0.725813603,1.10368093,1.48617171
0.666666667,0.687743502,1.09900634,1.46217745
0.708333333,0.70851758,1.05237277,1.3988246
0.75,0.690999579,1.06739004,1.40531168
0.791666667,0.66403831,1.06283648,1.40846472
0.833333333,0.669639071,1.0162145,1.37550258
0.875,0.629963637,0.971832741,1.35390141
0.916666667,0.614351071,0.958748554,1.3450365
0.958333333,0.592622627,0.96765153,1.32246701
1,0.607172528,0.939885144,1.32328706
1.04166667,0.603575112,0.919725108,1.32296034
1.08333333,0.590880808,0.908456008,1.2941563
1.125,0.566933018,0.874278935,1.28411694
1.16666667,0.5608101,0.876827835,1.29682233
1.20833333,0.540157283,0.867771241,1.24385842
1.25,0.556100042,0.869812547,1.3086357
1.29166667,0.570212867,0.862252256,1.25532649
1.33333333,0.551586253,0.841897342,1.21438987
1.375,0.581008866,0.860396707,1.26246664
1.41666667,0.58716411,0.879673407,1.24879014
1.45833333,0.564494179,0.882420416,1.2724525
1.5,0.555733632,0.919721208,1.24218738
1.54166667,0.533752807,0.917332206,1.27515516
1.58333333,0.59817541,0.945206082,1.27519458
1.625,0.611380951,0.931538999,1.30475964
1.66666667,0.603360955,0.972894607,1.2895395
1.70833333,0.58938207,0.944829903,1.27186869
1.75,0.595242104,0.994332738,1.32140013
1.79166667,0.626726613,1.02204525,1.33857387
1.83333333,0.615215618,1.00889046,1.34855816
1.875,0.661930119,1.01417819,1.32683508
1.91666667,0.642008783,1.03609866,1.36844408
1.95833333,0.686080405,1.06962268,1.34240152
2,0.650553609,1.06789055,1.36546072
2.04166667,0.649858843,1.04675011,1.38475461
2.08333333,0.646913382,1.06050351,1.35883199
2.125,0.684912049,1.05467086,1.39987384
2.16666667,0.64384701,1.02292919,1.40579818
2.20833333,0.669646418,1.07134728,1.41495357
2.25,0.654841635,1.07040578,1.38257601
2.29166667,0.678924585,1.05864082,1.38720151
2.33333333,0.656640659,1.04792743,1.40892437
2.375,0.643397734,1.02255851,1.38334943
2.41666667,0.636872728,0.972894496,1.40711847
2.45833333,0.638484662,1.03783169,1.40611067
2.5,0.628664999,1.00381309,1.40369026
2.54166667,0.605265346,1.00495133,1.41098349
2.58333333,0.617143365,1.0035334,1.41897385
2.625,0.687014826,1.01697803,1.42609269
2.66666667,0.695010822,0.98289763,1.42756476
2.70833333,0.820631464,1.06448564,1.45739676
2.75,0.957591109,1.09247842,1.52394165
2.79166667,1.20458573,1.2427613,1.58109554
2.83333333,1.54939709,1.4428259,1.64668219
2.875,1.9428757,1.72518185,1.88714483
2.91666667,2.30238452,2.12269192,2.18087221
2.95833333,2.49322861,2.46726611,2.5030598
3,2.61943826,2.79538278,2.91009455
3.04166667,2.51761408,2.95439132,3.22153429
3.08333333,2.30106426,2.96592644,3.51756605
3.125,1.93851353,2.79702992,3.60740566
3.16666667,1.54452775,2.53218312,3.50304309
3.20833333,1.23618212,2.16256263,3.27454324
3.25,1.0174662,1.84280198,2.97335742
3.29166667,0.826951816,1.52828625,2.60461609
3.33333333,0.781382109,1.38496848,2.3393984
3.375,0.692878191,1.25913379,2.11882613
3.41666667,0.682438431,1.20815987,1.98983223
3.45833333,0.668515468,1.184625,1.92971677
3.5,0.666742297,1.22829041,1.8958248
3.54166667,0.681066488,1.21539338,1.85963693
3.58333333,0.642599497,1.22469969,1.88124638
3.625,0.639061045,1.20776671,1.89266559
3.66666667,0.675664322,1.2106991,1.86670712
3.70833333,0.622549918,1.22227795,1.8944523
3.75,0.659984796,1.22437595,1.88783212
3.79166667,0.626654088,1.24088951,1.85180364
3.83333333,0.597337109,1.23436057,1.8833995
3.875,0.563652929,1.22568527,1.84093171
3.91666667,0.587834606,1.24122779,1.83549432
3.95833333,0.582395911,1.20666735,1.80729761
4,0.556575775,1.23135254,1.81161407
4.04166667,0.529811851,1.22015262,1.77516034
4.08333333,0.554464942,1.19530006,1.74001289
4.125,0.508463204,1.22246736,1.71703109
4.16666667,0.531513666,1.23461752,1.71397483
4.20833333,0.52092276,1.19374451,1.64566899
4.25,0.505483948,1.13793871,1.62384112
4.29166667,0.530838023,1.17257604,1.58454959
4.33333333,0.52424015,1.19298534,1.56756211
4.375,0.573242119,1.14314545,1.54422143
4.41666667,0.550654234,1.13472554,1.5359831
4.45833333,0.57001428,1.12720532,1.50140394
4.5,0.592012273,1.15925103,1.47978588
4.54166667,0.61238717,1.16280834,1.4891695
4.58333333,0.640578509,1.14735564,1.45900651
4.625,0.609970247,1.1408347,1.42480629
4.66666667,0.619262338,1.15256651,1.42477514
4.70833333,0.63938951,1.14923814,1.39604835
4.75,0.673662411,1.13547986,1.41795977
4.79166667,0.703432764,1.12583233,1.39889538
4.83333333,0.723313419,1.15949333,1.39938301
4.875,0.734982707,1.11557649,1.37689092
4.91666667,0.709095805,1.10133368,1.36534587
4.95833333,0.767291503,1.12937934,1.36622125
5,0.762603203,1.09504178,1.37883574
5.04166667,0.711622409,1.08450932,1.37345202
5.08333333,0.742185384,1.06170299,1.36485475
5.125,0.728523638,1.06055769,1.36356618
5.16666667,0.715346522,1.07130017,1.36678706
5.20833333,0.722368183,1.06106465,1.35368347
5.25,0.706079204,1.03440766,1.33575041
5.29166667,0.719330701,1.02803937,1.35783672
5.33333333,0.723803529,1.01543029,1.31965763
5.375,0.697317067,0.977134735,1.34060452
5.41666667,0.653101349,0.975257615,1.32004545
5.45833333,0.648278083,0.960697666,1.32776262
5.5,0.609886956,0.946551393,1.28885903
5.54166667,0.653412859,0.93987277,1.31032274
5.58333333,0.599620445,0.909184924,1.2902065
5.625,0.609376619,0.859795201,1.32046975
5.66666667,0.579470467,0.864498726,1.28315666
5.70833333,0.551901348,0.880515613,1.25466439
5.75,0.561324657,0.860452528,1.27037215
5.79166667,0.534973059,0.837137976,1.28240229
5.83333333,0.560040304,0.828780474,1.25941452
5.875,0.532708566,0.860165547,1.24371808
5.91666667,0.536436223,0.85565461,1.25056713
5.95833333,0.53497168,0.863596981,1.24121668
6,0.506761522,0.865496357,1.25952141
6.04166667,0.550417089,0.876778106,1.25802241
6.08333333,0.535061655,0.87206649,1.26488133
6.125,0.541448217,0.903245801,1.31520376
6.16666667,0.518464395,0.923427794,1.30795372
6.20833333,0.564059899,0.936469717,1.30365362
6.25,0.547108307,0.999031515,1.34835374
6.29166667,0.583468022,0.994474984,1.30722051
6.33333333,0.611964386,0.947843418,1.34710358
6.375,0.569512879,1.02629142,1.37526153
6.41666667,0.631791698,1.02332258,1.38958981
6.45833333,0.613525404,1.01304979,1.4074276
6.5,0.640472525,1.03982008,1.43311642
6.54166667,0.662499039,1.03387751,1.4470381
6.58333333,0.647685358,1.08181629,1.49365741
6.625,0.67647779,1.10915752,1.50308303
6.66666667,0.669845139,1.11346874,1.48243671
6.70833333,0.703821318,1.12843166,1.51865951
6.75,0.683288657,1.14504727,1.5142078
6.79166667,0.749813102,1.14621995,1.52904935
6.83333333,0.678968247,1.12853494,1.54005964
6.875,0.742856049,1.11952915,1.57032948
6.91666667,0.726970821,1.14142361,1.55062662
6.95833333,0.772778259,1.1214354,1.59844355
7,0.796982568,1.1336487,1.59543644
7.04166667,0.856398968,1.16055032,1.5881243
7.08333333,0.955305365,1.23079476,1.639673
7.125,1.03429678,1.3045121,1.6789199
7.16666667,1.01245988,1.43828629,1.78605481
7.20833333,0.774185708,1.56524646,1.87500354
7.25,0.5802768,1.7271585,2.01636016
7.29166667,1.06116893,1.91917483,2.1887537
7.33333333,1.69102491,2.09035896,2.38271918
7.375,1.91460499,2.21264495,2.591113
7.41666667,1.97744727,2.34649107,2.78781977
7.45833333,1.84280034,2.3505387,2.89439925
7.5,1.73871535,2.32477615,2.97291467
7.54166667,1.56654829,2.24558569,2.93696638
7.58333333,1.36286961,2.07941797,2.88638089
7.625,1.21188312,1.92882195,2.80614947
7.66666667,1.07859625,1.71511833,2.61917668
7.70833333,0.900696992,1.60321044,2.47656653
7.75,0.811270815,1.46412292,2.31358935
7.79166667,0.72997585,1.33871995,2.15845806
7.83333333,0.728336484,1.23943051,2.0634331
7.875,0.665456983,1.21402152,1.9339635
7.91666667,0.655009556,1.16721181,1.87298249
7.95833333,0.663774068,1.15506487,1.83314523
8,0.649190878,1.20347563,1.87293338
8.04166667,0.679787795,1.2144019,1.82560445
8.08333333,0.643584948,1.23074637,1.78254374
8.125,0.636012314,1.20822385,1.84744306
8.16666667,0.685672214,1.26350849,1.81762983
8.20833333,0.626413763,1.27423719,1.80541041
8.25,0.631538064,1.25150624,1.8213217
8.29166667,0.629706816,1.2652904,1.84901772
8.33333333,0.652349006,1.26516975,1.80615711
8.375,0.610207173,1.27190224,1.80530464
8.41666667,0.64485193,1.24035542,1.78365479
8.45833333,0.610769122,1.22059208,1.80319916
8.5,0.58752705,1.25320711,1.73869667
8.54166667,0.60058844,1.23944988,1.72172175
8.58333333,0.555913334,1.20546943,1.6627955
8.625,0.594941266,1.23730045,1.68081238
8.66666667,0.576961707,1.19350291,1.6256144
8.70833333,0.590084586,1.21278798,1.60832684
8.75,0.54079502,1.17667348,1.56461733
8.79166667,0.540130195,1.14422584,1.52667485
8.83333333,0.575087048,1.18384391,1.46694934
8.875,0.543235806,1.13040184,1.47437342
8.91666667,0.562778322,1.15855685,1.4415633
8.95833333,0.583077478,1.10081893,1.44054856
9,0.556135442,1.08967963,1.36851626
9.04166667,0.583573374,1.07537119,1.33655404
9.08333333,0.586965426,1.09528016,1.31494879
9.125,0.60641855,1.07772979,1.34043282
9.16666667,0.613984629,1.03758869,1.27932891
9.20833333,0.64337338,1.01962688,1.27492842
9.25,0.608500649,1.00662792,1.25193496
9.29166667,0.637150148,1.00724749,1.24009342
9.33333333,0.667038255,1.04678437,1.24866752
9.375,0.650083788,1.03649521,1.23772886
9.41666667,0.653513177,0.979759867,1.20531309
9.45833333,0.677624115,0.987297078,1.21363198
9.5,0.698777503,1.00256147,1.24231456
9.54166667,0.741269025,0.992585836,1.19852535
9.58333333,0.702039038,1.00875473,1.26209859
9.625,0.726921767,0.98181048,1.27466825
9.66666667,0.733786138,0.985687084,1.25398947
9.70833333,0.708760355,0.975452748,1.23528902
9.75,0.750444236,0.97272344,1.23853655
9.79166667,0.727681613,0.961309496,1.3059662
9.83333333,0.727205295,0.976477338,1.27419574
9.875,0.70604042,0.920186654,1.2872135
9.91666667,0.68952177,0.986701893,1.34445554
9.95833333,0.698011381,0.90919003,1.31217306
10,0.675699145,0.965577952,1.33127644
"""]
if __name__ == "__main__":
    main()
