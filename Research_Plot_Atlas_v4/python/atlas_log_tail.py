"""收敛尾部放大图  /  Log convergence with tail zoom   ·   log_tail
对数纵轴比较多算法误差，放大末段的收敛差异
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_log_tail.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  多速率衰减   /   thermal   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
  02  缓慢收敛   /   fusion   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
  03  早期平台   /   bloom   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
  04  八组策略   /   coral   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
  05  稳态抖动   /   wash   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
  06  三组策略   /   balance   ·   正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。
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
        "name": "多速率衰减",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03", "S04", "S05"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "thermal",
        "rows": 200,
        "cols": 6,
        "seed": 1583101018,
    },
    {
        "name": "缓慢收敛",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03", "S04", "S05", "S06"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "fusion",
        "rows": 200,
        "cols": 7,
        "seed": 1196778976,
    },
    {
        "name": "早期平台",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03", "S04"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "bloom",
        "rows": 200,
        "cols": 5,
        "seed": 810702198,
    },
    {
        "name": "八组策略",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "coral",
        "rows": 200,
        "cols": 9,
        "seed": 775340245,
    },
    {
        "name": "稳态抖动",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03", "S04", "S05"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "wash",
        "rows": 200,
        "cols": 6,
        "seed": 1496444995,
    },
    {
        "name": "三组策略",
        "x": "Iteration",
        "y": "Error (a.u.)",
        "h": ["Iteration", "S01", "S02", "S03"],
        "note": "正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。",
        "palette": "balance",
        "rows": 200,
        "cols": 4,
        "seed": 1077453305,
    },
]
KEY = "log_tail"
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
SAMPLES = ["""Iteration,S01,S02,S03,S04,S05
1,0.942533419,0.988914424,0.983920568,0.938411946,0.899669888
2,0.886609186,0.926206214,0.914164537,0.8734531,0.852013819
3,0.831397753,0.863096334,0.846895232,0.81475616,0.811455403
4,0.77641619,0.800408518,0.783358823,0.762791785,0.77714927
5,0.721618872,0.739136643,0.724588151,0.717606143,0.747963339
6,0.667310364,0.680315666,0.671321661,0.678849366,0.722596035
7,0.614041964,0.624906604,0.623958173,0.645836291,0.699697692
8,0.562503231,0.573703779,0.582547333,0.617630796,0.677985094
9,0.513418599,0.527269584,0.546812478,0.593143924,0.656339799
10,0.467457364,0.485898933,0.516200184,0.571235752,0.633883166
11,0.42516293,0.449612685,0.489949101,0.550811699,0.610023697
12,0.386904706,0.418176912,0.467169811,0.530905404,0.584475174
13,0.352853541,0.391142959,0.446927436,0.510742287,0.557246727
14,0.322979431,0.367902124,0.428319415,0.489780206,0.528608342
15,0.297068407,0.347748235,0.410542156,0.467725994,0.499037125
16,0.274754316,0.329941598,0.392941973,0.444528904,0.469150804
17,0.255560467,0.313768474,0.37504759,0.420353877,0.439635483
18,0.23894601,0.29859139,0.356583435,0.39553905,0.411174479
19,0.224352201,0.283886985,0.337464728,0.37054281,0.384384345
20,0.211244426,0.269269611,0.317776819,0.345886088,0.359762982
21,0.199146836,0.254500375,0.297742355,0.322095417,0.337653215
22,0.187667525,0.239482643,0.277680518,0.29965162,0.318223557
23,0.176513333,0.224246079,0.257962771,0.278948043,0.301466193
24,0.165494411,0.208922031,0.238969366,0.260260968,0.28721075
25,0.154519548,0.19371351,0.221050316,0.243733531,0.275151128
26,0.143583962,0.178863034,0.204493729,0.229373152,0.26488183
27,0.132751664,0.164621423,0.189503412,0.21706129,0.255939697
28,0.122134696,0.151220126,0.17618665,0.206573395,0.247846894
29,0.111871481,0.138849053,0.164552049,0.197606249,0.240151266
30,0.102106303,0.127641138,0.154516488,0.189809544,0.232460772
31,0.0929715278,0.117664118,0.145919507,0.18281847,0.224469551
32,0.0845737303,0.108919321,0.138543038,0.176284378,0.215974118
33,0.0769843571,0.101346665,0.132134112,0.169901011,0.206879209
34,0.070235093,0.0948346361,0.126428216,0.163424457,0.197193717
35,0.0643176429,0.0892337178,0.121171175,0.156685731,0.187018027
36,0.0591873017,0.0843716465,0.11613779,0.149595629,0.176524641
37,0.0547694415,0.0800689129,0.111145971,0.142142224,0.165934428
38,0.0509679098,0.0761531026,0.106065617,0.134381966,0.155490975
39,0.0476743135,0.0724709548,0.100822073,0.126425835,0.145435458
40,0.0447772268,0.0688973574,0.0953944505,0.118422239,0.135984171
41,0.0421705118,0.0653408677,0.0898095404,0.110538499,0.127310429
42,0.03976013,0.0617457033,0.0841323541,0.102942675,0.119532007
43,0.0374690498,0.0580904657,0.078454483,0.0957872798,0.112704684
44,0.0352400767,0.0543841157,0.0728815467,0.089196113,0.106821884
45,0.0330366451,0.050659891,0.0675209241,0.08325503,0.101819865
46,0.0308417817,0.0469679558,0.0624708033,0.0780070561,0.0975874748
47,0.0286555855,0.0433675797,0.0578113576,0.0734518145,0.0939791893
48,0.0264916509,0.0399195878,0.0535985717,0.0695488743,0.0908299885
49,0.0243728918,0.0366797034,0.0498609563,0.066224317,0.0879705831
50,0.0223272161,0.0336932519,0.0465991055,0.0633796154,0.0852416349
51,0.0203834455,0.0309915129,0.0437878119,0.0609018065,0.0825058168
52,0.0185678021,0.0285898292,0.0413802594,0.058673933,0.0796568602
53,0.0169011851,0.026487413,0.0393136883,0.0565848113,0.0766250811
54,0.0153973613,0.0246686481,0.0375158674,0.0545373375,0.0733792306
55,0.0140620942,0.023105582,0.0359117119,0.0524547543,0.069924852
56,0.0128931526,0.021761236,0.0344294482,0.0502845366,0.0662996144
57,0.0118810673,0.0205933361,0.0330058356,0.0479998001,0.0625663133
58,0.0110104616,0.0195580817,0.0315900912,0.0455983615,0.0588043664
59,0.010261753,0.018613615,0.0301463196,0.0430997707,0.0551006879
60,0.0096130197,0.01772292,0.0286544011,0.0405407819,0.0515407943
61,0.00904184313,0.0168559683,0.0271094339,0.0379698174,0.0482008961
62,0.00852696437,0.0159910144,0.0255199395,0.0354410088,0.0451415706
63,0.00804963263,0.0151150335,0.0239051267,0.0330083778,0.0424034197
64,0.00759456921,0.0142233685,0.0222915589,0.0307206508,0.0400049029
65,0.00715051463,0.0133187146,0.0207095799,0.0286170906,0.0379423296
66,0.00671036802,0.0124096126,0.0191898382,0.0267246058,0.0361918076
67,0.006270963,0.0115086432,0.0177601998,0.0250562571,0.0347127924
68,0.00583254949,0.0106305156,0.0164432744,0.0236111457,0.0334527767
69,0.00539806751,0.00979023041,0.0152546998,0.0223755511,0.0323526027
70,0.00497230468,0.0090014661,0.0142022477,0.0213250901,0.0313518741
71,0.00456102681,0.00827530145,0.0132857352,0.0204276013,0.030393987
72,0.00417016024,0.00761934146,0.0124976564,0.0196464302,0.0294303733
73,0.00380508929,0.00703727148,0.0118243974,0.0189437842,0.0284236637
74,0.00347011283,0.00652882333,0.0112478613,0.0182838589,0.0273495914
75,0.00316808396,0.00609010339,0.0107473141,0.0176354845,0.0261975921
76,0.00290023731,0.00571420746,0.0103012647,0.0169741112,0.0249701675
77,0.00266619136,0.00539203143,0.00988921052,0.0162830275,0.0236811845
78,0.00246409982,0.00511318176,0.00949311103,0.0155537841,0.0223533588
79,0.0022909168,0.00486689276,0.00909849133,0.014785867,0.0210152168
80,0.00214273553,0.00464286929,0.0086951209,0.0139857261,0.0196978503
81,0.00201515997,0.00443199029,0.00827725627,0.0131653088,0.0184317654
82,0.00190367152,0.004226829,0.00784347574,0.0123402784,0.0172440899
83,0.00180395913,0.00402196746,0.00739616661,0.0115281027,0.0161563493
84,0.00171218887,0.00381410361,0.00694074882,0.0107461936,0.0151829492
85,0.00162519777,0.00360196794,0.00648473241,0.0100102534,0.0143304298
86,0.00154060588,0.00338608095,0.00603670941,0.00933294927,0.0135974828
87,0.00145684834,0.00316839264,0.00560537516,0.00872299829,0.0129756582
88,0.00137313624,0.00295185043,0.00519866052,0.00818469738,0.0124506301
89,0.00128935988,0.00273994206,0.0048230373,0.00771789404,0.0120038618
90,0.00120595132,0.00253625636,0.00448303711,0.00731835319,0.0116144825
91,0.00112372412,0.00234409754,0.00418100052,0.00697844637,0.0112611952
92,0.00104370747,0.00216617955,0.0039170512,0.00668806927,0.0109240434
93,0.000966990181,0.00200441637,0.00368927092,0.00643568309,0.0105858976
94,0.000894586332,0.00185981379,0.00349403628,0.0062093757,0.0102335578
95,0.000827331254,0.00173245859,0.00332646861,0.00599784751,0.00985841228
96,0.000765812082,0.00162159277,0.00318094395,0.00579124357,0.00945663802
97,0.000710333636,0.00152575497,0.00305161142,0.00558177522,0.00902896873
98,0.000660917019,0.00144296723,0.0029328729,0.00536409889,0.00858009235
99,0.000617325786,0.00137094439,0.0028197865,0.00513544436,0.0081177661
100,0.00057911283,0.0013073044,0.0027083669,0.00489550765,0.00765175364
101,0.000545680284,0.0012497602,0.00259576825,0.00464614269,0.00719269434
102,0.000516344703,0.00119627872,0.00248034696,0.00439090004,0.00675101008
103,0.00049040052,0.00114519666,0.00236161317,0.00413446937,0.00633594174
104,0.000467175935,0.00109528848,0.00224008801,0.00388208487,0.0059547872
105,0.00044607704,0.00104578673,0.00211709042,0.00363894978,0.00561238814
106,0.000426617677,0.000996359103,0.00199448088,0.00340972877,0.0053108867
107,0.000408434285,0.000947050036,0.00187438968,0.0031981457,0.00504974707
108,0.000391286506,0.000898196907,0.00175895604,0.00300671113,0.00482601446
109,0.000375045599,0.000850331799,0.00165009996,0.00283658988,0.00463476561
110,0.000359673588,0.000804079817,0.00154934355,0.00268760548,0.0044696924
111,0.000345196573,0.000760063813,0.00145769191,0.00255836659,0.00432375407
112,0.000331675723,0.000718823576,0.00137557766,0.0024464912,0.0041898336
113,0.000319179236,0.000680755175,0.00130286634,0.00234889812,0.00406133951
114,0.000307758056,0.000646073609,0.0012389154,0.00226213268,0.00393270479
115,0.000297427372,0.000614799374,0.0011826751,0.00218269368,0.00379974833
116,0.000288155169,0.000586767252,0.00113281723,0.002107332,0.00365987951
117,0.000279858227,0.000561653787,0.00108787674,0.00203329694,0.00351214257
118,0.000272405211,0.000539018595,0.00104639174,0.00195851313,0.00335711153
119,0.000265625836,0.000518353906,0.00100702901,0.00188167916,0.00319665908
120,0.00025932463,0.000499136626,0.000968684981,0.00180228667,0.00303363143
121,0.000253297503,0.000480877599,0.000930555404,0.00172056602,0.00287146692
122,0.000247349241,0.000463163568,0.00089217039,0.00163737054,0.00271379733
123,0.000241310134,0.000445688505,0.000853395068,0.00155401569,0.00256406913
124,0.000235050161,0.000428272269,0.000814399159,0.00147209192,0.00242521647
125,0.000228489523,0.000410865945,0.00077560122,0.00139327053,0.00229941057
126,0.000221604709,0.000393544452,0.000737595022,0.00131912063,0.0021879009
127,0.000214429767,0.000376488137,0.000701066406,0.00125095255,0.0020909543
128,0.000207052841,0.00035995586,0.000666708977,0.00118969937,0.00200788882
129,0.000199608463,0.000344252632,0.000635146325,0.00113584361,0.00193719106
130,0.000192266385,0.000329695046,0.000606867153,0.00108939176,0.00187669949
131,0.000185217963,0.000316577663,0.000582177961,0.00104989452,0.00182383181
132,0.000178661239,0.000305143171,0.00056117598,0.0010165071,0.00177583249
133,0.000172785867,0.000295558562,0.000543743036,0.000988080827,0.00173001714
134,0.000167759009,0.000287898894,0.000529559186,0.000963275248,0.00168399223
135,0.00016371313,0.000282139453,0.000518133342,0.000940679366,0.001635833
136,0.000160736469,0.000278156395,0.00050884694,0.000918930606,0.0015842075
137,0.000158866707,0.000275735243,0.000501005945,0.000896821441,0.00152844011
138,0.000158088097,0.000274586072,0.000493896205,0.000873385551,0.001468514
139,0.000158332084,0.00027436379,0.000486837324,0.00084795778,0.00140501713
140,0.000159481218,0.000274691662,0.000479230789,0.000820204941,0.00133904095
141,0.000161375942,0.000275186138,0.000470598909,0.000790127202,0.00127204411
142,0.000163823725,0.000275481117,0.000460612172,0.000758032264,0.00120569562
143,0.000166609872,0.000275249975,0.000449103769,0.000724486638,0.00114171217
144,0.000169509302,0.000274223975,0.00043607114,0.000690249829,0.00108170396
145,0.000172298583,0.000272206072,0.000421665439,0.000656198109,0.00102704095
146,0.000174767529,0.000269079506,0.000406170645,0.000623244839,0.000978749214
147,0.000176729753,0.000264810979,0.000389974687,0.000592263952,0.00093744338
148,0.00017803166,0.000259448615,0.000373535324,0.000564022321,0.000903297756
149,0.000178559461,0.000253115178,0.000357343654,0.000539125551,0.000876055352
150,0.000178243956,0.000245997311,0.000341888016,0.000517980205,0.000855070855
151,0.000177062919,0.000238331732,0.00032762076,0.000500773926,0.000839381239
152,0.000175041087,0.000230389388,0.000314929895,0.000487473352,0.000827795974
153,0.000172247822,0.000222458645,0.000304117084,0.000477838377,0.00081899794
154,0.000168792673,0.000214828489,0.000295382852,0.000471450178,0.000811646103
155,0.000164819112,0.000207772662,0.000288819304,0.000467749639,0.000804471696
156,0.000160496798,0.000201535499,0.000284410082,0.000466082377,0.000796360968
157,0.000156012785,0.000196320054,0.000282036871,0.000465746465,0.000786419288
158,0.000151562101,0.000192278969,0.0002814914,0.000466039173,0.000774013428
159,0.000147338147,0.000189508318,0.000282491655,0.000466299547,0.000758790866
160,0.000143523357,0.000188044515,0.000284700933,0.000465944286,0.000740676921
161,0.00014028053,0.000187864243,0.000287748329,0.000464495205,0.000719852194
162,0.000137745214,0.00018888718,0.000291249389,0.000461597358,0.000696714067
163,0.000136019459,0.000190981264,0.000294825775,0.00045702771,0.000671826877
164,0.000135167208,0.000193970098,0.000298123029,0.000450694916,0.00064586574
165,0.000135211491,0.000197642076,0.000300825748,0.000442631336,0.000619558918
166,0.000136133554,0.00020176077,0.000302669714,0.000432978801,0.000593633184
167,0.000137873919,0.000206076075,0.000303450741,0.000421969844,0.000568765822
168,0.000140335334,0.000210335663,0.000303030205,0.000409906193,0.000545545949
169,0.000143387456,0.000214296237,0.000301337369,0.000397136202,0.000524446745
170,0.000146873055,0.000217734173,0.000298368727,0.000384032679,0.000505809117
171,0.000150615444,0.000220455121,0.000294184703,0.000370972331,0.000489836332
172,0.000154426812,0.000222302208,0.000288904032,0.000358317647,0.00047659835
173,0.000158117055,0.000223162528,0.00028269624,0.000346401776,0.000466044017
174,0.000161502712,0.000222971692,0.000275772588,0.000335516605,0.000458018913
175,0.000164415593,0.000221716231,0.000268375858,0.000325904007,0.000452286564
176,0.000166710691,0.000219433797,0.000260769369,0.000317750039,0.000448550848
177,0.000168273009,0.000216211122,0.000253225547,0.00031118174,0.000446477701
178,0.000169022985,0.000212179826,0.000246014434,0.000306266148,0.0004457147
179,0.00016892025,0.000207510238,0.000239392451,0.000303011127,0.000445907524
180,0.000167965532,0.000202403488,0.000233591782,0.000301367699,0.000446712868
181,0.000166200626,0.000197082184,0.000228810712,0.000301233603,0.000447807807
182,0.000163706398,0.000191780095,0.000225205246,0.000302457939,0.000448895983
183,0.000160598941,0.000186731263,0.000222882359,0.000304846785,0.000449711284
184,0.000157024032,0.000182159064,0.000221895123,0.000308169797,0.000450019811
185,0.000153150169,0.000178265677,0.000222239999,0.000312167751,0.000449620937
186,0.000149160502,0.000175222493,0.000223856439,0.000316561067,0.000448348178
187,0.000145244053,0.000173161884,0.000226628921,0.00032105922,0.000446070417
188,0.00014158663,0.000172170763,0.00023039141,0.000325370954,0.000442693765
189,0.000138361893,0.000172286235,0.000234934131,0.000329215053,0.000438164084
190,0.000135722974,0.000173493594,0.000240012453,0.000332331372,0.00043246995
191,0.000133795083,0.000175726758,0.000245357536,0.000334491706,0.000425645594
192,0.000132669438,0.000178871171,0.000250688321,0.00033551001,0.000417773262
193,0.000132398836,0.000182769043,0.000255724323,0.000335251426,0.000408984297
194,0.000132995057,0.000187226699,0.000260198661,0.000333639576,0.000399458342
195,0.000134428256,0.000192023697,0.000263870683,0.000330661593,0.000389420116
196,0.000136628355,0.000196923291,0.000266537576,0.000326370463,0.000379133413
197,0.000139488385,0.000201683738,0.00026804435,0.000320884347,0.000368892228
198,0.000142869609,0.000206069894,0.00026829168,0.000314382732,0.000359009145
199,0.000146608187,0.000209864556,0.000267241162,0.000307099403,0.000349801416
200,0.000150523058,0.000212878971,0.000264917665,0.000299312457,0.000341575411
""",
"""Iteration,S01,S02,S03,S04,S05,S06
1,0.94772558,0.993151585,0.987293205,0.941043765,0.901772532,0.909964179
2,0.896404132,0.934160051,0.920442245,0.878359182,0.856000951,0.882323122
3,0.845213006,0.874237801,0.855633697,0.821630281,0.817157977,0.85835912
4,0.793665539,0.814214158,0.794154319,0.771384642,0.784439653,0.83652347
5,0.74171377,0.755106564,0.737091348,0.727724992,0.756744192,0.815352516
6,0.689670637,0.69799204,0.685246176,0.690352155,0.732787421,0.793582332
7,0.638112428,0.643889757,0.639083005,0.658621342,0.711224105,0.770236677
8,0.587772579,0.593663622,0.59871315,0.631623582,0.690764016,0.744682742
9,0.539437212,0.547950965,0.563912524,0.608282699,0.670273058,0.716652497
10,0.49385126,0.507120426,0.534167151,0.587457798,0.648851959,0.68623063
11,0.451641936,0.471259194,0.508739701,0.568041776,0.625887661,0.653812908
12,0.413263881,0.44018719,0.486748933,0.549047589,0.601075357,0.620041042
13,0.378967846,0.413493683,0.467253684,0.52967595,0.574411896,0.585721706
14,0.348792461,0.390590438,0.44933354,0.509360319,0.546163687,0.551738081
15,0.322576666,0.370774717,0.432159473,0.487787483,0.516814189,0.518962273
16,0.299988902,0.353295411,0.415049321,0.46489429,0.486997413,0.488176171
17,0.2805682,0.337416101,0.397504851,0.440843154,0.457424477,0.460006941
18,0.26377192,0.322469856,0.37922914,0.415980525,0.428810252,0.434881573
19,0.249025006,0.307901901,0.360124835,0.39078362,0.401806492,0.413002848
20,0.235766175,0.293297861,0.340275487,0.365801199,0.37694668,0.394347034
21,0.223487338,0.27839676,0.319913383,0.341594129,0.354606361,0.378681699
22,0.211763663,0.263089448,0.299378134,0.318680944,0.334981012,0.365600402
23,0.20027282,0.247404287,0.279070604,0.297492654,0.318081793,0.354569812
24,0.188803144,0.231482851,0.259406707,0.27833983,0.303747941,0.344984116
25,0.177251424,0.215548927,0.240775101,0.261393638,0.29167321,0.336221328
26,0.165611874,0.199874322,0.223502057,0.246681086,0.281442782,0.32769644
27,0.153958385,0.184744814,0.207825774,0.234093514,0.272576466,0.318907011
28,0.142422515,0.170429215,0.193881387,0.223406272,0.26457385,0.309467856
29,0.131169657,0.157153855,0.181696785,0.214306757,0.256957275,0.299132692
30,0.120375738,0.145084074,0.171198456,0.206427535,0.249309066,0.287801944
31,0.110206375,0.13431348,0.162225756,0.199381161,0.241300281,0.275517172
32,0.100799995,0.124860994,0.154551429,0.192793452,0.232709227,0.262443724
33,0.0922558431,0.116674992,0.147905909,0.186332483,0.223429043,0.248844099
34,0.0846272751,0.109643326,0.14200287,0.179731161,0.213464661,0.235045122
35,0.0779201961,0.103607633,0.136563628,0.172802037,0.20292037,0.22140231
36,0.0720960889,0.0983801658,0.1313384,0.165443816,0.191979909,0.208264778
37,0.0670787372,0.0937613479,0.126122867,0.157639804,0.180881493,0.19594369
38,0.0627635479,0.0895564304,0.120769109,0.149449206,0.16989041,0.184686727
39,0.0590282954,0.0855898803,0.115190536,0.140992746,0.159271799,0.174660293
40,0.0557441405,0.0817165037,0.109361043,0.132434394,0.149265963,0.165940361
41,0.0527859093,0.0778287094,0.103309053,0.123961199,0.140068145,0.158512048
42,0.0500408151,0.0738597264,0.097107531,0.115763153,0.131814133,0.152277217
43,0.0474150548,0.0697829677,0.0908612642,0.108014846,0.124572411,0.14706878
44,0.044837974,0.0656080471,0.0846928049,0.100860339,0.118342967,0.14266988
45,0.0422637485,0.0613741902,0.0787284514,0.0944022522,0.113062251,0.138835883
46,0.0396707587,0.0571419199,0.0730854812,0.0886956086,0.108613291,0.13531701
47,0.0370590111,0.0529839458,0.0678616155,0.0837465071,0.104839622,0.131879583
48,0.0344460863,0.0489761438,0.0631273931,0.0795152566,0.101561471,0.12832414
49,0.0318621605,0.0451894035,0.0589218052,0.0759232652,0.0985925631,0.124499095
50,0.0293446562,0.0416829472,0.0552512193,0.0728627083,0.0957560359,0.12030912
51,0.026933035,0.03849953,0.0520913312,0.0702078585,0.0928981481,0.115717948
52,0.0246641684,0.0356627129,0.049391645,0.0678269207,0.0898987743,0.110745824
53,0.0225686119,0.0331761981,0.0470818165,0.0655932868,0.0866780621,0.105462262
54,0.0206679848,0.0310250377,0.0450791023,0.0633952815,0.0831990107,0.0999751284
55,0.0189735373,0.0291783836,0.0432961413,0.0611436918,0.0794661102,0.0944173212
56,0.0174858675,0.0275933519,0.0416483517,0.0587766384,0.0755205136,0.0889323902
57,0.0161956588,0.0262195285,0.040060333,0.0562616195,0.0714324714,0.0836604536
58,0.0150852338,0.0250036429,0.03847082,0.0535948237,0.0672919351,0.0787256097
59,0.0141306764,0.0238939772,0.036835907,0.0507980372,0.0631983124,0.0742258188
60,0.0133042584,0.0228441551,0.0351304441,0.0479136478,0.059250344,0.0702259332
61,0.0125769141,0.021816048,0.0333476777,0.0449983671,0.0555369726,0.0667542201
62,0.0119205371,0.0207816488,0.0314973522,0.0421163423,0.0521299126,0.0638023914
63,0.0113099183,0.019723868,0.0296026019,0.0393323178,0.0490784138,0.0613288454
64,0.0107242017,0.0186363085,0.0276960331,0.0367054362,0.0464064792,0.0592645686
65,0.0101477916,0.0175221589,0.0258154231,0.0342841578,0.0441125574,0.0575209626
66,0.00957070226,0.016392404,0.023999452,0.0321026299,0.0421715152,0.0559987504
67,0.00898839238,0.0152635888,0.0222838341,0.0301786814,0.0405385099,0.0545970959
68,0.00840116545,0.0141553829,0.0206981442,0.0285134574,0.0391542549,0.0532221212
69,0.00781324436,0.0130881803,0.0192635388,0.0270925635,0.0379510907,0.0517941283
70,0.00723164361,0.0120809389,0.0179914747,0.0258884738,0.0368592613,0.050253002
71,0.00666496335,0.0111494198,0.0168834289,0.0248638654,0.0358128262,0.0485614726
72,0.00612222011,0.0103049296,0.0159315357,0.0239754998,0.0347547274,0.0467061319
73,0.00561181054,0.00955361702,0.0151199867,0.0231782562,0.0336406426,0.0446962988
74,0.00514068014,0.00889631707,0.0144269881,0.0224289509,0.0324413983,0.0425610121
75,0.00471374148,0.00832889067,0.013827044,0.0216896299,0.0311438609,0.0403445685
76,0.00433355859,0.00784297059,0.0132933325,0.0209300978,0.0297503637,0.0381011137
77,0.00400028885,0.00742699928,0.0127999538,0.0201295373,0.0282768517,0.0358888381
78,0.00371185232,0.00706743255,0.0123238704,0.0192771665,0.0267500211,0.0337643145
79,0.00346428253,0.00674998372,0.0118464009,0.0183719709,0.0252037909,0.0317774591
80,0.00325220323,0.00646079426,0.0113541853,0.0174216229,0.0236754757,0.0299675028
81,0.00306937192,0.00618743703,0.0108395942,0.0164407624,0.0222020181,0.028360239
82,0.00290923326,0.00591968408,0.0103006053,0.0154488509,0.0208166045,0.0269666806
83,0.00276543204,0.00564999988,0.00974021554,0.0144678269,0.0195459216,0.0257831259
84,0.00263224608,0.00537374924,0.00916548911,0.0135197863,0.0184082376,0.0247925081
85,0.00250491159,0.00508913576,0.00858636356,0.0126248864,0.0174123962,0.0239668045
86,0.00237982668,0.00479690809,0.00801434382,0.0117996337,0.016557732,0.0232702051
87,0.00225463149,0.00449988724,0.00746120944,0.0110556673,0.0158348271,0.0226627019
88,0.00212817444,0.0042023773,0.00693784595,0.010399092,0.015226969,0.0221037488
89,0.00200038267,0.00390952485,0.0064532882,0.0098303674,0.0147121172,0.0215556681
90,0.00187206093,0.00362668866,0.00601403566,0.00934470486,0.0142651609,0.0209865274
91,0.00174464605,0.00335887328,0.00562366924,0.00893288797,0.0138602449,0.0203722803
92,0.00161994437,0.00311026783,0.00528276977,0.00858240263,0.0134729529,0.0196980453
93,0.00149987733,0.00288391713,0.00498911191,0.00827874662,0.0130821721,0.0189584848
94,0.00138625616,0.00268153761,0.00473808601,0.00800678673,0.012671505,0.0181573256
95,0.0012806013,0.00250347587,0.00452328567,0.00775203952,0.0122301448,0.0173061366
96,0.00118401597,0.002348796,0.00433719122,0.00750177164,0.0117531896,0.0164225306
97,0.00109711734,0.00221547165,0.0041718784,0.00724584113,0.0112414164,0.0155279976
98,0.00102002303,0.00210065299,0.0040196872,0.00697723193,0.0107005857,0.0146455884
99,0.000952386232,0.00200097547,0.00387379636,0.00669226538,0.0101403796,0.0137976652
100,0.000893469233,0.00191287775,0.00372866345,0.00639050232,0.00957309985,0.0130039068
101,0.00084224313,0.0018328995,0.00358030636,0.00607437526,0.00901226128,0.0122797249
102,0.000797500904,0.00175793481,0.00342641907,0.0057486098,0.00847121397,0.0116351916
103,0.000757971584,0.00168542426,0.00326632952,0.00541950707,0.00796191119,0.0110745307
104,0.000722424841,0.00161347584,0.00310082076,0.00509416397,0.00749391799,0.0105961687
105,0.000689757695,0.0015409128,0.00293184617,0.00477970597,0.00707372503,0.0101932924
106,0.000659057797,0.00146725298,0.00276217563,0.00448259856,0.00670439972,0.00985482348
107,0.000629640658,0.00139262986,0.00259501138,0.00420808996,0.00638557417,0.00956668616
108,0.000601060931,0.0013176697,0.00243361117,0.00395982105,0.00611373985,0.00931323435
109,0.000573100255,0.00124334089,0.00228095107,0.00373962001,0.00588279493,0.00907869742
110,0.000545735972,0.00117079285,0.00213945366,0.00354748133,0.00568477262,0.00884851683
111,0.000519096246,0.00110119998,0.0020107986,0.00338171236,0.00551066977,0.00861046465
112,0.000493407659,0.00103562452,0.00189582332,0.00323921782,0.00535129315,0.00835546417
113,0.000468941238,0.000974908189,0.00179451289,0.00311588297,0.00519804712,0.00807806493
114,0.000445962296,0.000919599357,0.00170607012,0.00300701166,0.00504359816,0.00777655959
115,0.000424688392,0.000869917898,0.00162905091,0.00290777468,0.0048823685,0.00745276194
116,0.000405258456,0.000825756656,0.00156154552,0.00281362735,0.00471083065,0.00711149411
117,0.000387714683,0.000786715008,0.00150138437,0.00272066205,0.00452759434,0.00675985228
118,0.000371997426,0.000752157706,0.00144634722,0.00262587044,0.00433329692,0.0064063341
119,0.000357952074,0.000721290631,0.00139435614,0.00252730052,0.00413032419,0.00605991624
120,0.000345345893,0.000693244487,0.00134363669,0.00242410463,0.00392240158,0.00572916769
121,0.000333892114,0.000667157735,0.00129283553,0.00231648429,0.00371410334,0.00542147412
122,0.000323278165,0.000642251081,0.00124108852,0.00220554657,0.00351033039,0.00514243271
123,0.000313194903,0.000617887427,0.00118803764,0.00209309305,0.00331580595,0.00489545707
124,0.000303363922,0.000593613148,0.00113380055,0.00198136645,0.00313463207,0.00468160987
125,0.000293560502,0.000569178668,0.00107889981,0.00187278154,0.0029699412,0.00449965971
126,0.00028363036,0.000544538408,0.00102416214,0.00176966552,0.00282366535,0.00434633894
127,0.000273499137,0.000519831983,0.000970599585,0.0016740304,0.00269643342,0.0042167636
128,0.000263174272,0.000495350047,0.000919284785,0.00158739457,0.00258759467,0.00410496538
129,0.000252739602,0.000471489202,0.000871232229,0.00151066515,0.0024953558,0.00400447973
130,0.00024234367,0.000448700924,0.000827295361,0.00144408603,0.00241700981,0.0039089337
131,0.000232183116,0.000427439541,0.000788087331,0.00138725065,0.00234922884,0.00381258188
132,0.000222482876,0.000408113872,0.000753930283,0.0013391726,0.00228838984,0.00371074697
133,0.000213475004,0.000391046442,0.000724835134,0.00129840288,0.00223090165,0.0036001339
134,0.0002053779,0.000376443139,0.000700510995,0.00126317963,0.00217350465,0.0034789995
135,0.000198377562,0.000364375063,0.000680400873,0.00123159431,0.00211351885,0.00334717386
136,0.000192612173,0.000354773132,0.000663738365,0.00120175859,0.00204902286,0.00320594302
137,0.00018816099,0.000347434891,0.000649618696,0.00117195729,0.00197895374,0.00305781363
138,0.000185038073,0.000342042015,0.000637076876,0.00114077531,0.00190312512,0.00290618908
139,0.000183191018,0.000338186284,0.000625165777,0.00110718977,0.00182216874,0.00275499191
140,0.000182504458,0.000335401286,0.000613027572,0.00107062224,0.0017374102,0.00260826941
141,0.000182807785,0.000333196931,0.000599953152,0.00103094992,0.00165069509,0.00246981756
142,0.000183886284,0.00033109388,0.000585425593,0.000988478146,0.00156418404,0.00234285463
143,0.00018549472,0.000328655264,0.000569145421,0.000943879515,0.00148013673,0.00222976852
144,0.000187372319,0.000325513518,0.00055103712,0.000898107653,0.00140070406,0.00213195404
145,0.000189258088,0.000321390725,0.000531237893,0.000852294635,0.00132774539,0.00204974725
146,0.000190905489,0.000316111507,0.000510071014,0.000807641939,0.00126268421,0.00198245502
147,0.000192095598,0.000309608113,0.000488007154,0.000765314346,0.00120641132,0.00192846999
148,0.000192648075,0.000301917997,0.000465617644,0.000726345166,0.00115923971,0.00188545473
149,0.000192429422,0.000293174654,0.000443523965,0.000691559452,0.00112091076,0.00185057414
150,0.000191358258,0.000283592888,0.000422347565,0.000661519816,0.00109064695,0.00182075264
151,0.000189407497,0.000273449987,0.000402663744,0.000636497204,0.00106724297,0.00179293276
152,0.000186603519,0.000263064355,0.000384962606,0.000616466711,0.00104918451,0.00176431321
153,0.000183022585,0.000252773203,0.000369619289,0.000601126551,0.00103478263,0.00173254812
154,0.000178784848,0.00024291079,0.000356874723,0.000589936563,0.00102231157,0.00169589403
155,0.000174046428,0.000233788469,0.000346827265,0.000582171481,0.00101013833,0.00165329656
156,0.000168990064,0.000225677595,0.000339434724,0.000576983453,0.000996834495,0.00160441451
157,0.000163814889,0.000218796009,0.00033452558,0.000573468157,0.000981262711,0.00154958452
158,0.000158725853,0.00021329853,0.000331817659,0.000570729127,0.000962633323,0.00148973426
159,0.000153923323,0.000209271608,0.000330942219,0.000567935634,0.000940529342,0.0014262556
160,0.000149593315,0.000206732007,0.000331471251,0.000564370454,0.000914900774,0.00136085161
161,0.000145898759,0.000205629202,0.000332945834,0.000559465051,0.00088603169,0.00129537221
162,0.000142972144,0.000205851002,0.000334903609,0.000552820958,0.000854485338,0.00123165299
163,0.000140909788,0.000207231799,0.000336903741,0.000544217335,0.000821033802,0.00117136997
164,0.000139767923,0.000209562804,0.000338548121,0.00053360577,0.000786579333,0.00111592064
165,0.000139560688,0.000212603597,0.000339498022,0.000521094212,0.000752074381,0.00106633861
166,0.000140260055,0.000216094368,0.00033948579,0.00050692254,0.000718446705,0.0010232455
167,0.000141797641,0.000219768261,0.000338321585,0.000491432579,0.000686534836,0.000986840243
168,0.000144068281,0.000223363307,0.000335895475,0.000475035409,0.0006570377,0.00095692301
169,0.000146935176,0.000226633507,0.000332175421,0.00045817863,0.000630480647,0.000932948198
170,0.000150236383,0.000229358719,0.00032720187,0.000441315858,0.000607198486,0.000914099012
171,0.00015379235,0.000231353062,0.000321079708,0.000424880202,0.000587334679,0.000899375224
172,0.000157414179,0.00023247162,0.000313968373,0.000409262895,0.000570854597,0.000887685419
173,0.000160912245,0.000232615323,0.000306070806,0.000394797639,0.000557569866,0.000877935537
174,0.000164104823,0.000231733885,0.000297621894,0.000381750703,0.000547170253,0.000869106811
175,0.000166826326,0.000229826797,0.000288876871,0.00037031631,0.000539259444,0.000860317795
176,0.000168934816,0.00022694235,0.00028010007,0.000360616564,0.000533391187,0.000850867224
177,0.000170318441,0.000223174787,0.000271554295,0.000352704903,0.000529102808,0.000840256439
178,0.000170900516,0.000218659661,0.000263490972,0.000346572028,0.000525943755,0.000828192112
179,0.000170643004,0.000213567585,0.000256141208,0.000342153296,0.000523497662,0.000814571642
180,0.000169548243,0.000208096587,0.000249707832,0.000339336693,0.000521397253,0.000799454895
181,0.000167658808,0.000202463323,0.000244358488,0.000337970714,0.000519332215,0.000783026777
182,0.000165055519,0.000196893495,0.000240219868,0.000337871752,0.000517050842,0.000765555399
183,0.000161853656,0.000191611807,0.000237373192,0.000338830772,0.000514356748,0.000747350474
184,0.000158197555,0.000186831883,0.000235851053,0.000340619345,0.000511102253,0.00072872594
185,0.000154253808,0.000182746561,0.000235635792,0.000342995208,0.000507180143,0.00070996994
186,0.000150203393,0.000179518973,0.000236659535,0.000345707662,0.000502515388,0.000691324144
187,0.000146233083,0.000177274849,0.000238806027,0.000348503125,0.000497058152,0.000672973195
188,0.000142526545,0.00017609639,0.000241914337,0.000351131126,0.000490779016,0.000655043947
189,0.000139255545,0.000176018051,0.000245784461,0.000353350929,0.000483666897,0.000637613095
190,0.000136571682,0.000177024463,0.000250184739,0.000354938817,0.000475729674,0.000620721076
191,0.000134599056,0.000179050643,0.000254860921,0.000355695923,0.000466997079,0.000604389602
192,0.000133428224,0.000181984537,0.000259546583,0.000355456318,0.000457525103,0.000588640021
193,0.000133111742,0.000185671829,0.000263974526,0.000354094918,0.000447400878,0.000573509858
194,0.000133661527,0.000189922815,0.000267888659,0.000351534664,0.000436746949,0.00055906524
195,0.000135048161,0.000194521073,0.000271055834,0.000347752389,0.000425723837,0.000545407579
196,0.000137202199,0.000199233517,0.00027327702,0.000342782754,0.00041452999,0.000532673598
197,0.000140017405,0.000203821375,0.000274397242,0.000336719743,0.000403398467,0.000521028609
198,0.000143355788,0.000208051568,0.000274313711,0.000329715302,0.00039259006,0.000510653724
199,0.000147054186,0.000211707925,0.000272981642,0.000321974875,0.00038238292,0.00050172835
200,0.000150932081,0.000214601685,0.000270417386,0.000313749823,0.000373059157,0.000494409845
""",
"""Iteration,S01,S02,S03,S04
1,0.952248586,0.996899365,0.990312957,0.943423894
2,0.904980588,0.941223587,0.926081339,0.882807916
3,0.857371819,0.884172031,0.86350868,0.827880219
4,0.808924721,0.826573476,0.803914623,0.779218087
5,0.759581536,0.76946102,0.74843226,0.73697417
6,0.709654858,0.713944329,0.697917242,0.700894371
7,0.659735627,0.66109037,0.652890968,0.670369989
8,0.610589374,0.611822051,0.613519318,0.644516352
9,0.563051213,0.56684158,0.579625126,0.622268563
10,0.517928878,0.526582439,0.550729859,0.602484398
11,0.475921226,0.491190915,0.526117825,0.584044678
12,0.437557384,0.460535457,0.504915007,0.565942564
13,0.40315922,0.434239873,0.486174095,0.547355
14,0.372827484,0.411734755,0.468957654,0.527691726
15,0.346449808,0.392320563,0.452412311,0.506619636
16,0.323727108,0.375235487,0.435828384,0.484062681
17,0.30421371,0.359721611,0.418681208,0.46017956
18,0.287365939,0.345083736,0.400652391,0.43532324
19,0.272593804,0.330736515,0.381631173,0.409987507
20,0.259310822,0.316237075,0.361697793,0.384746432
21,0.246977816,0.301301863,0.341092121,0.360192678
22,0.235137557,0.285808005,0.320171796,0.336880147
23,0.223438322,0.269780771,0.299364584,0.315275552
24,0.211645667,0.253369786,0.279119698,0.295722309
25,0.199642822,0.236817318,0.259862418,0.278418737
26,0.18742106,0.220422281,0.241955647,0.263411134
27,0.175062134,0.204503585,0.225671028,0.250600924
28,0.162715274,0.189366082,0.211171172,0.239763944
29,0.15057143,0.175271799,0.198503404,0.230579032
30,0.138837341,0.162418352,0.187604388,0.222662547
31,0.127711717,0.150925632,0.178314111,0.215605251
32,0.117365333,0.140830969,0.170397043,0.209008099
33,0.10792629,0.132092244,0.163567879,0.202513901
34,0.0994710644,0.12459778,0.157519138,0.195832483
35,0.0920214052,0.118181358,0.15194802,0.188757743
36,0.0855466025,0.112640481,0.146580226,0.181175862
37,0.0799702494,0.107755896,0.141188982,0.173064783
38,0.0751803301,0.103310523,0.135608061,0.164485798
39,0.0710413242,0.099106203,0.129738303,0.155568738
40,0.0674070034,0.0949770135,0.123547687,0.14649262
41,0.064132703,0.090798387,0.117065629,0.137463891
42,0.0610860469,0.0864916861,0.110372571,0.128694373
43,0.0581553711,0.0820243418,0.10358625,0.12038087
44,0.0552553859,0.0774060355,0.0968461875,0.11268805
45,0.0523299169,0.072681696,0.0902979237,0.105735805
46,0.0493518429,0.0679222783,0.0840784051,0.0995917541
47,0.0463205786,0.0632143732,0.0783036754,0.0942690796
48,0.043257625,0.0586496857,0.0730597116,0.0897293679
49,0.0402008116,0.0543153137,0.0683968818,0.0858897525
50,0.0371978954,0.0502855824,0.0643281365,0.0826333226
51,0.0343001532,0.0466159732,0.0608307102,0.0798215831
52,0.0315565259,0.0433394395,0.0578508227,0.0773076853
53,0.0290087556,0.0404651605,0.0553106628,0.0749491964
54,0.0266878156,0.0379795671,0.0531168083,0.072619335
55,0.0246117801,0.0358492915,0.0511691976,0.0702158305
56,0.0227851399,0.0340255655,0.049369812,0.0676668536
57,0.0211994396,0.0324495167,0.0476303349,0.0649337698
58,0.0198350136,0.0310577967,0.045878223,0.06201077
59,0.0186635286,0.0297880101,0.0440608162,0.0589217007
60,0.0176510075,0.0285834881,0.0421473271,0.055714628
61,0.0167610073,0.0273970618,0.0401287476,0.0524548214
62,0.0159576496,0.0261936149,0.0380158931,0.0492169149
63,0.0152082569,0.0249513264,0.0358359414,0.0460770054
64,0.0144854084,0.0236616407,0.0336279204,0.0431053826
65,0.0137683071,0.0223281082,0.0314376445,0.0403604648
66,0.0130434218,0.0209643222,0.0293125962,0.0378843575
67,0.0123044367,0.0195912315,0.0272972038,0.0357002685
68,0.0115515975,0.0182341341,0.0254288864,0.0338118328
69,0.0107905847,0.0169196469,0.0237351322,0.0322042264
70,0.0100310713,0.0156729179,0.0222317583,0.0308468047
71,0.00928512791,0.0145152973,0.0209223834,0.0296968921
72,0.00856563299,0.0134626173,0.0197990349,0.0287042852
73,0.00788482608,0.0125241612,0.0188437206,0.0278160075
74,0.00725311094,0.0117023347,0.0180307296,0.02698088
75,0.0066781815,0.0109929878,0.0173293862,0.0261535223
76,0.00616450558,0.0103862852,0.0167069703,0.0252974903
77,0.00571316613,0.00986798751,0.0161315312,0.0243873563
78,0.00532202821,0.00942098381,0.0155743607,0.0234096479
79,0.00498617577,0.00902691408,0.0150119436,0.0223626701
80,0.00469854557,0.00866772824,0.0144272685,0.021255331
81,0.00445067749,0.00832705301,0.0138104495,0.0201051646
82,0.00423350065,0.00799126834,0.0131586743,0.0189357982
83,0.00403808162,0.00765023187,0.0124755524,0.0177741373
84,0.00385627367,0.00729762758,0.01176998,0.0166475383
85,0.00368122245,0.00693095011,0.0110546714,0.0155812163
86,0.0035077017,0.00655116719,0.0103445163,0.0145960914
87,0.00333227069,0.00616212541,0.00965492531,0.0137072196
88,0.003153262,0.00576978018,0.00900030872,0.0129228893
89,0.00297062186,0.00538133638,0.00839280543,0.0122443995
90,0.00278563544,0.0050043847,0.00784134826,0.0116664732
91,0.00260057555,0.00464610907,0.00735111124,0.0111782119
92,0.00241831491,0.00431262587,0.00692334737,0.0107644535
93,0.00224194049,0.00400849742,0.00655559032,0.0104073801
94,0.00207440297,0.00373644177,0.00624216435,0.0100882083
95,0.00191822759,0.00349724154,0.00597492572,0.00978880862
96,0.00177530342,0.00328983639,0.00574414636,0.00949311814
97,0.00164675931,0.00311156993,0.0055394477,0.00918824288
98,0.00153292604,0.00295855101,0.00535069726,0.00886518234
99,0.00143337654,0.00282608451,0.00516879341,0.00851914902
100,0.00134703033,0.00270912537,0.00498628085,0.00814949321
101,0.00127230436,0.00260271307,0.00479776045,0.00775927699
102,0.00120729058,0.00250235039,0.00460007867,0.00735456798
103,0.00114994086,0.00240429917,0.00439230288,0.00694354141
104,0.00109824151,0.00230577659,0.00417550699,0.0065354872
105,0.00105036308,0.00220504581,0.0039524058,0.00613981821
106,0.001004775,0.00210140509,0.00372688618,0.00576516646
107,0.000960319193,0.00199508806,0.00350348689,0.0054186383
108,0.000916241273,0.00188709405,0.00328687838,0.00510527872
109,0.000872181784,0.00177897169,0.00308138841,0.00482777205
110,0.00082813344,0.00167258035,0.00289061062,0.00458638268
111,0.000784372517,0.00156985329,0.00271712206,0.00437911839
112,0.000741373914,0.00147258347,0.00256232338,0.00420208036
113,0.000699719729,0.00138224869,0.00242640311,0.00404995142
114,0.000660010551,0.00129988724,0.00230841636,0.003916566
115,0.000622787307,0.00122602948,0.00220645899,0.00379550372
116,0.000588469601,0.00116068541,0.00211791206,0.00368065142
117,0.00055731427,0.00110338287,0.00203972724,0.00356668697
118,0.000529395574,0.00105324738,0.00196872364,0.00344944873
119,0.000504606335,0.00100911172,0.00190186806,0.00332616868
120,0.000482677475,0.000969642044,0.0018365153,0.00319556067
121,0.00046321203,0.000933467188,0.00177059069,0.0030577694
122,0.000445728842,0.000899299038,0.0017027042,0.00291419704
123,0.000429710776,0.000866033812,0.00163219235,0.00276723414
124,0.000414652456,0.00083282698,0.00155909123,0.00261992713
125,0.000400103109,0.000799137581,0.00148404934,0.00247561761
126,0.00038570099,0.000764740899,0.00140819389,0.00233758805
127,0.000371196994,0.000729711382,0.00133296665,0.00220874451
128,0.00035646627,0.000694380132,0.00125994693,0.00209136146
129,0.000341507819,0.000659273149,0.00119067844,0.00198690574
130,0.000326433136,0.000625037574,0.00112651515,0.00189594844
131,0.000311445794,0.000592363563,0.00106849807,0.00181816483
132,0.000296814486,0.000561909053,0.00101727094,0.0017524149
133,0.000282842351,0.000534233755,0.000973039,0.00169689056
134,0.00026983548,0.000509747302,0.000935570528,0.00164931095
135,0.000258073288,0.000488674806,0.000904237342,0.00160714465
136,0.000247783044,0.000471041281,0.000878087411,0.00156783722
137,0.000239120302,0.00045667466,0.000855940498,0.0015290237
138,0.000232156354,0.000445225569,0.000836496656,0.0014887089
139,0.000226873133,0.000436200799,0.000818447179,0.00144540244
140,0.000223165403,0.000429006575,0.000800578337,0.00139820063
141,0.000220849506,0.000422997219,0.000781859723,0.00134681237
142,0.000219677486,0.00041752484,0.000761511033,0.00129153146
143,0.000219355154,0.000411985944,0.000739043509,0.00123316198
144,0.000219562443,0.000405861528,0.000714274705,0.00117290681
145,0.000219974438,0.000398748044,0.000687317585,0.00111223177
146,0.000220281537,0.000390377606,0.000658547001,0.00105271854
147,0.000220207435,0.000380626794,0.00062854817,0.000995919834
148,0.000219523876,0.000369514371,0.000598052822,0.000943228375
149,0.000218061472,0.000357189049,0.000567869164,0.000895769464
150,0.000215716201,0.000343909081,0.000538811736,0.00085432396
151,0.000212451538,0.000330015894,0.000511636649,0.000819285346
152,0.000208296456,0.000315904192,0.000486986755,0.000790651433
153,0.000203339765,0.000301990972,0.000465350046,0.000768048366
154,0.000197721446,0.00028868571,0.000447033232,0.000750782114
155,0.000191621751,0.000276363627,0.000432151021,0.000737910849
156,0.000185248863,0.000265343547,0.000420630395,0.000728330535
157,0.000178825934,0.000255871324,0.000412228033,0.000720865695
158,0.000172578251,0.000248109328,0.00040655826,0.00071435768
159,0.000166721167,0.000242132028,0.000403128354,0.000707743748
160,0.00016144936,0.000237927238,0.000401377858,0.000700121639
161,0.000156927808,0.000235402341,0.0004007186,0.000690796081
162,0.000153284777,0.000234394499,0.00040057251,0.000679305464
163,0.000150606955,0.000234683805,0.000400404794,0.000665428713
164,0.000148936795,0.000236008239,0.000399750714,0.000649173975
165,0.000148271988,0.000238079383,0.000398234923,0.000630752016
166,0.000148566957,0.000240597952,0.000395582997,0.000610538112
167,0.00014973614,0.000243268352,0.000391625432,0.000589026722
168,0.000151658857,0.000245811679,0.000386294897,0.000566783264
169,0.000154185453,0.000247976735,0.000379617913,0.000544397042
170,0.000157144452,0.000249548845,0.000371702341,0.000522438749
171,0.000160350386,0.000250356372,0.00036272216,0.000501425149
172,0.000163612007,0.000250274996,0.000352900925,0.000481792616
173,0.000166740572,0.000249229858,0.000342495171,0.000463880212
174,0.000169557873,0.000247195762,0.000331778748,0.000447922135
175,0.000171903753,0.000244195638,0.00032102881,0.000434048564
176,0.000173642795,0.000240297475,0.000310513897,0.000422293395
177,0.000174669961,0.000235609923,0.000300484251,0.000412606984
178,0.000174914938,0.000230276752,0.000291164328,0.000404871896
179,0.000174345029,0.000224470349,0.000282747255,0.000398919739
180,0.00017296644,0.000218384408,0.000275390943,0.000394547418
181,0.000170823903,0.000212226009,0.000269215475,0.000391531494
182,0.000167998618,0.000206207257,0.000264301488,0.000389639831
183,0.000164604578,0.000200536712,0.000260689278,0.000388640147
184,0.000160783405,0.000195410838,0.0002583785,0.000388305554
185,0.000156697897,0.000191005778,0.000257328436,0.000388417512
186,0.000152524563,0.000187469717,0.00025745889,0.000388766923
187,0.000148445444,0.000184916188,0.000258651873,0.000389154182
188,0.00014463961,0.000183418612,0.000260754251,0.00038938909
189,0.000141274701,0.00018300638,0.000263581574,0.000389291359
190,0.000138498926,0.000183662717,0.000266923205,0.000388692311
191,0.000136433892,0.000185324538,0.000270548855,0.000387438084
192,0.000135168632,0.000187884379,0.000274216451,0.000385394384
193,0.000134755134,0.000191194432,0.000277681212,0.000382452519
194,0.000135205592,0.000195072563,0.000280705595,0.000378536221
195,0.00013649156,0.000199310128,0.00028306973,0.00037360855
196,0.000138545057,0.000203681248,0.000284581796,0.000367678074
197,0.000141261585,0.000207953147,0.000285087773,0.000360803496
198,0.000144504956,0.000211897066,0.000284479954,0.000353095965
199,0.000148113676,0.000215299216,0.000282703638,0.000344718473
200,0.000151908611,0.000217971214,0.000279761485,0.000335881939
""",
"""Iteration,S01,S02,S03,S04,S05,S06,S07,S08
1,0.956223923,1.0002379,0.993032443,0.945586784,0.905445774,0.91313366,0.964744974,1.015399
2,0.912552284,0.947538211,0.931174456,0.886860355,0.862988661,0.888480133,0.945847558,0.98710453
3,0.868154203,0.89308461,0.870641855,0.833587137,0.827184176,0.867359293,0.925548283,0.954883192
4,0.822517023,0.837701232,0.812781186,0.78638818,0.797298654,0.848238592,0.902797221,0.919053869
5,0.775568646,0.782431126,0.758764598,0.745460522,0.772281847,0.829650405,0.876941294,0.880324236
6,0.727615618,0.728409494,0.709494944,0.710590439,0.750878907,0.810310451,0.847748872,0.839699363
7,0.679256309,0.676743018,0.665544082,0.68120171,0.731751218,0.789211291,0.815395919,0.798370612
8,0.631279686,0.628405144,0.627126522,0.656431559,0.71359481,0.765684625,0.780417657,0.757595853
9,0.584560162,0.584154753,0.594107268,0.635225144,0.695246186,0.739429346,0.743632447,0.71858207
10,0.539958147,0.544482789,0.56603983,0.616438681,0.675767364,0.710505532,0.706046526,0.682380447
11,0.498234297,0.509588535,0.542228147,0.598941417,0.654504397,0.679297508,0.668749311,0.649802258
12,0.459983296,0.479384411,0.521804655,0.581707623,0.631116464,0.64645157,0.632809078,0.621361517
13,0.425590649,0.453525821,0.503816112,0.563891461,0.605575397,0.612795779,0.599178118,0.597247577
14,0.395213517,0.431460757,0.487308912,0.54487971,0.57813813,0.579250169,0.568614951,0.577328059
15,0.36878441,0.412492684,0.471406453,0.524319692,0.549296697,0.546735981,0.54162919,0.561179793
16,0.346034682,0.395849791,0.455372576,0.502122183,0.519712007,0.516091892,0.518452223,0.548143173
17,0.326533433,0.380753831,0.438656858,0.478441263,0.490138495,0.488004032,0.49903441,0.537393596
18,0.309736532,0.366482582,0.420919548,0.453634926,0.461346997,0.462954835,0.48306715,0.528022561
19,0.295040284,0.352421102,0.402035942,0.428211577,0.434052707,0.441193731,0.470026073,0.51912071
20,0.281834435,0.338098482,0.382081781,0.402768369,0.408854093,0.422730561,0.459230076,0.50985539
21,0.269549949,0.323208403,0.361302787,0.377927459,0.386187192,0.407350534,0.449909886,0.499536338
22,0.257697942,0.307613409,0.340072529,0.354275945,0.366298002,0.394647771,0.441279481,0.487664539
23,0.245897385,0.291334231,0.318843413,0.332314379,0.349233873,0.384073044,0.432603915,0.473961123
24,0.233890457,0.274526674,0.298095738,0.312417598,0.334853089,0.374990476,0.423257864,0.458375119
25,0.221545616,0.257449397,0.278289446,0.294810172,0.322850274,0.366737531,0.412770464,0.441070819
26,0.208849556,0.240426358,0.259822522,0.279557305,0.312794116,0.358682806,0.400853475,0.422397222
27,0.195890038,0.223807752,0.242998998,0.266570607,0.304173069,0.350276742,0.387411539,0.402843461
28,0.182832153,0.207933029,0.228008444,0.255626889,0.296444388,0.341091359,0.372534896,0.382985027
29,0.169890857,0.193098966,0.214917599,0.246397176,0.289081939,0.330846391,0.356476465,0.363426139
30,0.1573026,0.179535058,0.203673696,0.238482482,0.281618685,0.319420578,0.339616418,0.344743547
31,0.145298626,0.167387581,0.194118034,0.231452625,0.273680603,0.30684826,0.322418239,0.327436583
32,0.134082088,0.156712792,0.186007631,0.224884397,0.265009741,0.293302716,0.305380715,0.311887404
33,0.1238105,0.147478884,0.179042264,0.218395822,0.255475324,0.2790687,0.288990351,0.298334224
34,0.114584437,0.139575577,0.172893995,0.211673852,0.245072894,0.264507418,0.273678343,0.286858983
35,0.10644273,0.132829698,0.167236377,0.204493653,0.233912577,0.250017575,0.25978552,0.27738956
36,0.0993637903,0.127024735,0.1617708,0.196728559,0.222198363,0.235996202,0.247537771,0.269715356
37,0.0932722346,0.121922223,0.156247943,0.188350635,0.210200976,0.222802701,0.237033328,0.26351398
38,0.0880495811,0.117282906,0.150482943,0.179422649,0.198227218,0.210728993,0.228242172,0.258385934
39,0.083547604,0.112885819,0.144363544,0.17008291,0.186588751,0.199977916,0.221016739,0.253893755
40,0.0796028519,0.108543853,0.137851201,0.160524928,0.175573099,0.190651117,0.215112179,0.249601859
41,0.0760509133,0.104114807,0.130975714,0.150974141,0.165419207,0.182746769,0.2102137,0.24511356
42,0.0727392029,0.0995074216,0.12382449,0.141663983,0.156299322,0.176166553,0.205968102,0.240102233
43,0.0695373151,0.094682419,0.116527886,0.132813466,0.148308247,0.170730582,0.202016445,0.23433426
44,0.0663443165,0.0896489554,0.10924229,0.124608063,0.141460304,0.166198351,0.1980249,0.227682335
45,0.0630926927,0.0844573012,0.102132634,0.1171853,0.135693623,0.162293417,0.193711225,0.22012859
46,0.0597489895,0.0791887746,0.0953559168,0.110625867,0.13088079,0.15872936,0.188864867,0.211757971
47,0.0563114773,0.0739440985,0.089047086,0.10495054,0.126844378,0.155234668,0.183359372,0.202743089
48,0.0528053853,0.0688313645,0.0833082634,0.100122667,0.12337562,0.151574436,0.177156595,0.193322457
49,0.0492764054,0.0639546914,0.0782019449,0.0960554935,0.120254312,0.147567238,0.170302903,0.183774447
50,0.045783233,0.0594044968,0.0737483723,0.0926232617,0.117268119,0.143096068,0.162918299,0.174389548
51,0.0423899071,0.0552500539,0.0699269026,0.0896747686,0.11422964,0.138112833,0.15517991,0.165443452
52,0.0391586401,0.0515347428,0.0666808657,0.0870479849,0.110989915,0.132636518,0.147301696,0.157173276
53,0.0361437051,0.04827412,0.0639251447,0.0845843558,0.107447508,0.126745656,0.139512419,0.149758779
54,0.0333867876,0.0454566741,0.061555552,0.0821415633,0.103552708,0.120566196,0.132033918,0.143309889
55,0.0309140355,0.0430469141,0.0594590051,0.0796037705,0.099306907,0.114256192,0.12506158,0.137861188
56,0.0287348614,0.0409902711,0.0575235335,0.0768886749,0.0947575887,0.107988883,0.118748538,0.133373392
57,0.0268423953,0.0392191882,0.0556472578,0.0739510379,0.0899897351,0.101935764,0.113194722,0.129741201
58,0.0252153523,0.0376597399,0.0537456532,0.0707826942,0.0851146915,0.0962511389,0.108441367,0.126806418
59,0.0238209817,0.036238144,0.0517566286,0.0674093518,0.0802576714,0.0910593762,0.104471064,0.124374828
60,0.0226187115,0.0348866047,0.0496431858,0.0638847476,0.0755451046,0.0864457815,0.101212955,0.12223511
61,0.0215640858,0.0335480466,0.0473936602,0.0602829004,0.0710929437,0.082451602,0.0985522392,0.120177983
62,0.0206126123,0.0321794417,0.0450197543,0.056689309,0.0669968711,0.0790732832,0.0963428697,0.118013914
63,0.0197231943,0.0307535848,0.0425527474,0.0531919538,0.0633251035,0.0762657152,0.0944220756,0.115587913
64,0.0188608914,0.0292593272,0.0400383884,0.0498729053,0.0601142079,0.0739488792,0.0926253311,0.112790335
65,0.0179988457,0.0277004074,0.0375310424,0.0468012162,0.0573680441,0.0720170516,0.0908004194,0.109563006
66,0.0171193002,0.0260931313,0.0350876747,0.0440276028,0.0550596694,0.0703495653,0.0888194304,0.105900448
67,0.0162137269,0.0244632223,0.0327622098,0.0415812188,0.0531357932,0.0688220693,0.0865877924,0.101846442
68,0.0152821533,0.0228422051,0.0306007226,0.0394686172,0.051523182,0.0673172631,0.0840497589,0.097486513
69,0.0143318428,0.0212636862,0.0286377978,0.0376747938,0.0501362952,0.0657342108,0.0811901275,0.092937306
70,0.0133755148,0.0197598662,0.0268942632,0.0361660363,0.0488853823,0.0639955273,0.0780323087,0.0883339547
71,0.0124293157,0.0183585614,0.0253763579,0.0348941681,0.0476842969,0.0620519746,0.0746331749,0.083816705
72,0.0115107454,0.017080942,0.0240762717,0.0338016924,0.0464573681,0.0598842634,0.0710753707,0.0795180019
73,0.0106367241,0.0159401049,0.0229738716,0.0328273064,0.045144808,0.0575021176,0.0674579367,0.0755511376
74,0.00982195153,0.0149405171,0.0220393516,0.0319112714,0.0437063013,0.0549408927,0.0638861869,0.0720013477
75,0.00907766614,0.0140782856,0.0212364829,0.0310001833,0.0421226169,0.0522562298,0.0604617753,0.0689199679
76,0.0084108654,0.0133421403,0.0205261234,0.0300507784,0.0403952598,0.0495173637,0.0572738063,0.0663219534
77,0.00782399952,0.0127149688,0.0198696535,0.0290325311,0.0385443577,0.0467997692,0.0543916883,0.0641867515
78,0.00731510941,0.0121757097,0.0192320463,0.0279289218,0.036605111,0.0441778407,0.0518602292,0.0624622248
79,0.00687834354,0.011701399,0.018584339,0.0267373836,0.0346232326,0.0417182374,0.0496972396,0.0610710745
80,0.00650476346,0.0112691773,0.0179053476,0.02546805,0.032649861,0.039474426,0.0478936729,0.0599190355
81,0.00618333289,0.010858083,0.0171825488,0.0241415196,0.0307364297,0.0374828017,0.0464161069,0.058904006
82,0.00590198189,0.0104504998,0.0164121324,0.0227859188,0.0289299469,0.0357606056,0.0452111805,0.0579252526
83,0.00564864382,0.0100331681,0.0155983001,0.0214335828,0.0272690593,0.0343056808,0.0442114586,0.0568918802
84,0.00541217731,0.00959771746,0.0147519444,0.0201176753,0.0257811808,0.033097946,0.0433421089,0.0557298775
85,0.00518310592,0.00914072529,0.0138888838,0.0188690499,0.0244808452,0.032102326,0.04252775,0.0543872194
86,0.00495413216,0.00866334707,0.0130278489,0.0177136006,0.0233693261,0.03127277,0.04169886,0.0528367111
87,0.00472040733,0.00817059489,0.0121884209,0.0166702918,0.0224354508,0.0305569231,0.040797218,0.0510764804
88,0.00447956231,0.00767036534,0.0113891052,0.0157499753,0.0216574387,0.0299009934,0.0397799736,0.0491282325
89,0.00423152463,0.00717232777,0.0106456948,0.0149550281,0.0210055166,0.0292543736,0.0386220871,0.0470335723
90,0.00397816307,0.00668678449,0.00997003721,0.0142797673,0.0204450202,0.0285736336,0.0373170473,0.0448488476
91,0.00372281097,0.00622360514,0.00936927264,0.013711536,0.0199396683,0.027825584,0.0358759259,0.0426390613
92,0.00346972418,0.00579131974,0.00884556342,0.0132323047,0.0194547113,0.0269892151,0.0343249737,0.0404714505
93,0.0032235286,0.00539643233,0.00839628929,0.0128206021,0.0189596886,0.0260564281,0.0327020729,0.038409313
94,0.00298870662,0.00504299079,0.00801464574,0.0124535761,0.0184305868,0.0250315908,0.031052438,0.0365066055
95,0.00276916245,0.00473242265,0.00769055311,0.0121089937,0.0178512604,0.0239300442,0.0294239957,0.0348037322
96,0.00256789474,0.00446362197,0.00741176608,0.0117670101,0.0172140522,0.022775775,0.0278628696,0.0333248096
97,0.002386792,0.0042332523,0.00716506679,0.0114115741,0.0165196268,0.0215985195,0.0264093572,0.0320765468
98,0.00222655377,0.00403621544,0.0069374286,0.0110313785,0.0157760953,0.0204305972,0.0250947141,0.0310487282
99,0.00208672898,0.0038662268,0.00671705158,0.0106203138,0.0149975695,0.0193037712,0.023938968,0.030216147
100,0.00196585383,0.00371643496,0.00649419155,0.0101774319,0.0142023178,0.018246408,0.0229498781,0.029541721
101,0.00186166469,0.00358002613,0.00626173017,0.0097064645,0.0134107175,0.01728116,0.0221230478,0.0289804372
102,0.00177135805,0.00345076185,0.00601546176,0.00921498091,0.0126431994,0.0164233349,0.0214430962,0.0284837239
103,0.0016918685,0.00332340974,0.0057540995,0.00871329071,0.0119183665,0.0156800383,0.0208857088,0.0280038374
104,0.00162013798,0.00319404093,0.00547902802,0.00821321004,0.0112514339,0.0150501066,0.0204203245,0.0274978788
105,0.00155335313,0.00306018215,0.00519384913,0.00772681253,0.0106531022,0.014524772,0.0200131755,0.026931114
106,0.0014891334,0.00292082501,0.00490378096,0.00726527522,0.0101289248,0.014088946,0.0196303901,0.0262793541
107,0.00142565915,0.00277630681,0.00461497764,0.00683791225,0.00967918425,0.0137229595,0.0192408802,0.0255302513
108,0.00136173517,0.00262808745,0.00433383732,0.00645146394,0.00929924416,0.013404572,0.0188187768,0.0246834702
109,0.0012967919,0.00247845329,0.0040663603,0.00610968041,0.00898030784,0.0131110516,0.0183452326,0.0237497973
110,0.00123083143,0.00233018207,0.00381760911,0.00581320962,0.00871048112,0.0128211392,0.0178094795,0.0227493386
111,0.00116432982,0.00218620274,0.00359130782,0.00555977209,0.00847602138,0.0125167319,0.0172091022,0.0217090246
112,0.00109810957,0.00204928101,0.00338960236,0.00534458072,0.00826264703,0.0121841601,0.0165495605,0.0206596904
113,0.0010331973,0.00192175569,0.00321298705,0.00516094673,0.00805678715,0.0118149782,0.0158430569,0.0196330142
114,0.000970681153,0.00180534385,0.00306038756,0.0050010012,0.00784666623,0.0114062353,0.0151068965,0.0186585942
115,0.000911580893,0.00170102476,0.00292937755,0.00485645823,0.00762314208,0.0109602438,0.0143615185,0.0177614095
116,0.000856740851,0.00160900461,0.00281649659,0.00471934833,0.00738024344,0.0104839045,0.0136283977,0.0169598632
117,0.00080675286,0.00152875644,0.00271763142,0.00458265991,0.00711538464,0.00998768025,0.0129280088,0.0162645391
118,0.00076191267,0.00145912384,0.00262842021,0.00444084013,0.00682926508,0.00948433831,0.0122780276,0.0156777346
119,0.000722209994,0.00139847231,0.00254464185,0.00429012331,0.006525488,0.00898758647,0.0116919112,0.0151937554
120,0.000687349259,0.0013448697,0.00246255673,0.00412867283,0.0062099553,0.00851073359,0.0111779535,0.0147998987
121,0.000656795746,0.00129627647,0.0023791734,0.00395654045,0.00589010997,0.0080654892,0.0107388667,0.014477988
122,0.00062984007,0.00125072757,0.00229242416,0.0037754624,0.00557410532,0.0076609979,0.010371886,0.0142062912
123,0.00060567309,0.00120649042,0.00220124249,0.00358852458,0.00526998017,0.00730317534,0.0100693534,0.0139616247
124,0.00058346328,0.00116218705,0.00210554453,0.00339973776,0.00498491235,0.00699438167,0.00981969274,0.0137214476
125,0.00056242919,0.00111687301,0.00200612494,0.00321356805,0.00472460989,0.00673343552,0.00960866453,0.0134657621
126,0.000541900874,0.00107007004,0.0019044844,0.00303446805,0.00449288261,0.00651594182,0.00942076884,0.0131786658
127,0.000521365786,0.00102175409,0.00180261014,0.00286644996,0.00429141732,0.00633488087,0.00924066325,0.0128494418
128,0.000500496482,0.000972303906,0.00170273318,0.00271273485,0.00411976033,0.00618138731,0.00905446978,0.0124731227
129,0.000479159357,0.000922418527,0.00160708599,0.00257550252,0.00397549219,0.00604563635,0.0088508635,0.0120505122
130,0.000457405403,0.000873013815,0.00151768171,0.00245575563,0.0038545642,0.00591775115,0.00862186249,0.0115876985
131,0.000435445453,0.000825109175,0.00143613278,0.00235330033,0.00375175422,0.00578865015,0.00836327033,0.0110951363
132,0.000413613478,0.000779715286,0.00136352127,0.0022668356,0.00366119232,0.00565076411,0.00807475639,0.0105864042
133,0.000392322219,0.000737732623,0.00130032782,0.00219413419,0.00357690477,0.00549856958,0.00775959187,0.0100767704
134,0.00037201565,0.000699868679,0.00124642047,0.00213229187,0.00349332693,0.0053289053,0.00742408834,0.00958170236
135,0.000353122631,0.000666579389,0.00120109891,0.00207801753,0.00340574274,0.00514105957,0.00707680849,0.00911545654
136,0.000336015582,0.000638037728,0.00116318585,0.00202793531,0.00331061773,0.00493663759,0.00672763377,0.00868986512
137,0.000320977217,0.000614129752,0.00113115322,0.00197887143,0.00320580473,0.00471923631,0.00638678023,0.00831341419
138,0.00030817742,0.000594476059,0.00110326951,0.0019281021,0.00309061405,0.00449396895,0.00606385199,0.00799067437
139,0.000297661304,0.000578474599,0.0010777537,0.00187354388,0.00296575225,0.00426689156,0.00576701259,0.00772211127
140,0.000289348461,0.000565359375,0.00105292183,0.00181387477,0.00283314484,0.00404438856,0.00550233811,0.00750426747
141,0.000283042526,0.000554268715,0.00102731449,0.00174858105,0.00269566716,0.00383257355,0.00527339626,0.00733027647
142,0.000278449387,0.000544316581,0.000999795814,0.00167793171,0.00255681346,0.00363675635,0.00508107254,0.0071906421
143,0.000275201885,0.000534660749,0.000969617892,0.00160288859,0.00242033767,0.00346101753,0.00492364159,0.00707419851
144,0.0002728885,0.000524562504,0.000936448259,0.00152496482,0.0022898987,0.00330791967,0.00479706114,0.00696915571
145,0.000271083489,0.000513433721,0.00090036103,0.00144604788,0.00216874046,0.00317837014,0.00469544751,0.00686413396
146,0.000269376033,0.000500868603,0.000861795575,0.00136820516,0.00205943134,0.0030716365,0.0046116794,0.00674909821
147,0.000267396317,0.000486658873,0.000821488858,0.00129348961,0.00196368082,0.00298550206,0.00453806877,0.00661611789
148,0.000264836868,0.00047079266,0.000780389262,0.00122376215,0.00188224287,0.00291653792,0.00446703652,0.00645989755
149,0.000261468028,0.000453438618,0.000739560529,0.00116054403,0.00181490772,0.00286045992,0.00439173412,0.00627804729
150,0.000257146977,0.000434917831,0.000700084497,0.00110490924,0.00176057571,0.00281253356,0.00430656162,0.00607108658
151,0.000251820269,0.000415666799,0.000662970611,0.00105742248,0.00171740071,0.00276798878,0.00420754459,0.00584219845
152,0.000245520303,0.000396195131,0.00062907887,0.00101812401,0.00168298531,0.00272240857,0.00409254732,0.00559677164
153,0.000238356547,0.000377041672,0.000599061175,0.000986558675,0.00165460752,0.00267206026,0.0039613156,0.00534178402
154,0.000230502621,0.000358732473,0.00057332405,0.000961842964,0.00162945715,0.00261414555,0.00381535719,0.00508509084
155,0.000222180491,0.000341743533,0.000552013694,0.000942761239,0.00160486147,0.00254695419,0.00365768174,0.00483468525
156,0.000213643083,0.000326470586,0.000535022416,0.00092788073,0.00157848206,0.00246991569,0.0034924322,0.00459799643
157,0.000205156587,0.000313207359,0.000522013888,0.000915674242,0.00154846884,0.00238355229,0.00332444707,0.00438128303
158,0.00019698358,0.000302132991,0.000512463388,0.000904639896,0.00151356194,0.00228934499,0.00315879557,0.0041891674
159,0.000189367888,0.000293308491,0.000505708396,0.000893408468,0.00147313746,0.00218953049,0.00300032741,0.004024341
160,0.000182521905,0.000286681479,0.000501004596,0.00088083081,0.00142719795,0.00208685166,0.00285327417,0.00388745436
161,0.000176616811,0.000282097916,0.000497582387,0.00086604019,0.00137631333,0.00198428626,0.00272093252,0.00377718839
162,0.000171775909,0.000279319191,0.000494699565,0.000848486967,0.00132152133,0.00188477834,0.00260544998,0.00369048813
163,0.000168071083,0.000278042752,0.000491686569,0.000827945554,0.00126419938,0.00179099477,0.00250772365,0.00362292778
164,0.00016552219,0.000277924444,0.000487981738,0.000804495894,0.00120592109,0.00170512515,0.00242741197,0.0035691662
165,0.000164099064,0.000278600866,0.000483155086,0.000778483573,0.00114831045,0.00162873832,0.00236304975,0.00352344777
166,0.000163725741,0.000279710285,0.000476920206,0.000750464001,0.00109290623,0.00156270272,0.0023122487,0.0034801022
167,0.000164286409,0.00028091098,0.000469134898,0.000721136837,0.00104104644,0.00150717171,0.00227195963,0.00343400078
168,0.000165632656,0.00028189624,0.000459791937,0.000691276989,0.000993780818,0.00146162952,0.00223876921,0.00338093305
169,0.000167591521,0.000282405605,0.00044900199,0.000661668075,0.000951815397,0.00142498845,0.00220920314,0.00331787754
170,0.00016997397,0.000282232275,0.000436971034,0.000633043376,0.000915490813,0.00139572457,0.00218000944,0.00324315112
171,0.000172583416,0.000281226876,0.000423974755,0.000606038116,0.000884792422,0.00137203702,0.00214839921,0.00315643341
172,0.000175223988,0.000279298015,0.000410332262,0.000581155473,0.00085938813,0.00135201497,0.00211222788,0.00305867346
173,0.000177708305,0.000276410148,0.000396381155,0.000558747305,0.000838687717,0.00133379756,0.00207010634,0.00295189581
174,0.000179864549,0.000272579387,0.000382455574,0.000539009179,0.00082191629,0.00131571373,0.00202143833,0.00283893039
175,0.000181542681,0.000267867839,0.000368868283,0.000521988126,0.000808194055,0.00129639183,0.00196638724,0.00272309561
176,0.000182619673,0.000262377023,0.000355897384,0.000507600653,0.000796614845,0.00127483269,0.00190578129,0.00260786577
177,0.000183003649,0.000256240814,0.000343777692,0.000495657954,0.000786316816,0.00125044328,0.00184097064,0.00249655293
178,0.000182636847,0.000249618246,0.000332696401,0.000485895058,0.000776540087,0.00122303216,0.00177365331,0.00239202989
179,0.000181497336,0.000242686398,0.00032279237,0.000478000727,0.000766667889,0.00119277091,0.0017056877,0.00229651527
180,0.000179599424,0.000235633487,0.000314158117,0.000471645329,0.000756249599,0.00116012847,0.00163890971,0.00221143456
181,0.000176992743,0.000228652191,0.000306843574,0.00046650447,0.000745005929,0.0011257872,0.00157497,0.00213736326
182,0.000173759996,0.000221933219,0.000300860689,0.000462276943,0.000732818096,0.00109055001,0.00151520421,0.00207405051
183,0.000170013419,0.000215659096,0.000296188088,0.000458696292,0.000719704123,0.001055248,0.00146054478,0.00202051462
184,0.000165890024,0.00020999816,0.000292775235,0.000455536082,0.000705786253,0.00102065713,0.00141147841,0.00197519596
185,0.000161545772,0.00020509881,0.000290545768,0.00045260959,0.000691253875,0.000987430672,0.00136804909,0.001936149
186,0.000157148854,0.000201084088,0.000289399931,0.000449765167,0.0006763263,0.000956052118,0.00132990199,0.0019012527
187,0.000152872325,0.000198046755,0.00028921626,0.000446878801,0.000661219241,0.000926810932,0.0012963607,0.00186841895
188,0.000148886375,0.000196045056,0.000289852833,0.000443845563,0.000646118089,0.000899801069,0.00126652735,0.00183577978
189,0.000145350558,0.000195099418,0.000291148556,0.000440571512,0.00063116002,0.000874940063,0.00123939435,0.0018018381
190,0.000142406336,0.000195190342,0.000292924922,0.000436967404,0.000616425872,0.000852004672,0.00121395595,0.00176557074
191,0.000140170283,0.000196257731,0.000294988717,0.000432945186,0.000601941583,0.000830677833,0.00118930901,0.00172647782
192,0.000138728299,0.000198201864,0.000297135986,0.000428417779,0.000587687997,0.000810601007,0.0011647341,0.00168457807
193,0.000138131129,0.000200886152,0.000299157467,0.000423302198,0.000573617021,0.00079142595,0.00113975058,0.0016403544
194,0.000138391466,0.000204141711,0.000300845469,0.000417525584,0.000559671599,0.000772860457,0.00111414233,0.00159465847
195,0.000139482805,0.0002077737,0.000302002004,0.000411033353,0.000545806687,0.000754703646,0.00108795375,0.00154858634
196,0.00014134016,0.000211569225,0.000302447791,0.00040379837,0.000532008523,0.000736867703,0.00106145853,0.00150333881
197,0.000143862662,0.00021530652,0.00030203157,0.000395829919,0.000518309747,0.000719384564,0.00103510608,0.00146008098
198,0.000146917943,0.000218764996,0.000300639092,0.000387181215,0.000504798553,0.000702397629,0.00100945255,0.00141981443
199,0.000150348121,0.000221735671,0.000298201052,0.000377954324,0.000491620703,0.000686140092,0.000985084009,0.00138327353
200,0.000153977132,0.000224031431,0.000294699309,0.000368301603,0.000478974065,0.000670902721,0.000962540145,0.00135085445
""",
"""Iteration,S01,S02,S03,S04,S05
1,0.959745356,1.00323072,0.995494317,0.947560875,0.907059424
2,0.919285793,0.95321691,0.935797162,0.890567156,0.866067336
3,0.877780647,0.901125046,0.87713311,0.838818742,0.831614485
4,0.834699811,0.847771906,0.820870923,0.792975492,0.802997316
5,0.789954185,0.79420635,0.768216321,0.753274186,0.779187723
6,0.743840563,0.741583676,0.720113561,0.719537483,0.758943355
7,0.69695967,0.691043891,0.677179342,0.69121857,0.740928095
8,0.650117472,0.643604135,0.639671811,0.66747453,0.723831373
9,0.60422018,0.600073183,0.607494092,0.647259554,0.70647598
10,0.560172816,0.560993256,0.580228842,0.629428169,0.687905861
11,0.518789774,0.526611439,0.55719791,0.612838568,0.667447809
12,0.480723825,0.496880192,0.537539561,0.596447036,0.644743733
13,0.446417712,0.471483952,0.520294876,0.579385947,0.619753002
14,0.416080011,0.449886844,0.50449492,0.561019933,0.59272704
15,0.389684667,0.431395197,0.489240979,0.540977166,0.564160576
16,0.366991568,0.415227856,0.473771494,0.519155144,0.534725661
17,0.34758401,0.400587385,0.457511057,0.495702644,0.505195568
18,0.33091787,0.386725793,0.440098842,0.470981448,0.476366034
19,0.316376857,0.372999603,0.421395881,0.445512897,0.448980911
20,0.303328319,0.358910497,0.401472499,0.419915249,0.423668379
21,0.29117463,0.34412944,0.380578826,0.394838067,0.400892447
22,0.279396142,0.328503814,0.359102523,0.370899635,0.380922749
23,0.267582855,0.312048658,0.33751859,0.348632586,0.36382384
24,0.255453267,0.294924357,0.316336363,0.328441798,0.349463348
25,0.242860171,0.277404093,0.296048576,0.310577169,0.33753679
26,0.229784317,0.259834929,0.27708675,0.295122377,0.327605547
27,0.216317824,0.242596551,0.259786201,0.281999239,0.31914364
28,0.202639926,0.226061503,0.244362838,0.270985942,0.311588502
29,0.188988002,0.210560237,0.230902663,0.261746371,0.304391016
30,0.17562695,0.196353522,0.219363731,0.253867013,0.29706048
31,0.162819735,0.183613897,0.209589217,0.246897567,0.289200974
32,0.15080157,0.172416837,0.201329431,0.240391389,0.280536648
33,0.139759558,0.162741442,0.194270014,0.233942254,0.270924566
34,0.129818975,0.15447961,0.188063283,0.227214521,0.260355005
35,0.121036629,0.147452026,0.182359681,0.219964646,0.248940145
36,0.113401105,0.141428883,0.176836581,0.212052881,0.236893074
37,0.10683908,0.136153033,0.17122216,0.203444986,0.224499699
38,0.101226491,0.131363301,0.165312705,0.194204642,0.212086589
39,0.0964030222,0.126815891,0.158982463,0.184478032,0.199987862
40,0.0921882719,0.122302216,0.152185829,0.174472588,0.188514103
41,0.0883979921,0.117661936,0.144952421,0.164432269,0.17792585
42,0.0848589646,0.112790544,0.137376094,0.154611822,0.168413607
43,0.081421357,0.107641398,0.129599432,0.145252343,0.160085611
44,0.0779677509,0.102222553,0.121795484,0.136560187,0.152963807
45,0.0744184179,0.0965892121,0.114148577,0.128690752,0.146987719
46,0.0707327913,0.0908328816,0.106835991,0.121738159,0.142025269
47,0.0669074231,0.0850685134,0.100011987,0.11573121,0.137889034
48,0.0629709894,0.0794209543,0.0937953801,0.110635443,0.134356084
49,0.0589771062,0.0740119553,0.0882614129,0.106360586,0.1311894
50,0.0549958217,0.0689488169,0.0834382292,0.10277229,0.128158852
51,0.0511046728,0.064315494,0.079307838,0.0997067578,0.125059958
52,0.0473801343,0.060166688,0.0758110635,0.0969867275,0.121728942
53,0.0438901614,0.0565251389,0.0728556769,0.0944373159,0.118053082
54,0.0406883538,0.0533820285,0.0703267063,0.0919003333,0.113975799
55,0.0378100698,0.0507001444,0.0680978189,0.0892459549,0.109496474
56,0.0352706116,0.0484192478,0.0660426824,0.0863809525,0.10466542
57,0.0330654084,0.0464629518,0.0640453115,0.0832530582,0.0995748205
58,0.0311719577,0.0447463546,0.0620085895,0.0798514081,0.0943467577
59,0.0295531573,0.0431836846,0.0598603872,0.0762033599,0.0891196002
60,0.0281615824,0.0416952838,0.0575569641,0.0723682703,0.084034066
61,0.0269442241,0.0402133864,0.0550836063,0.0684290326,0.0792202054
62,0.0258472248,0.038686307,0.052452697,0.0644823046,0.0747863662
63,0.0248201928,0.0370808306,0.0496996255,0.0606283889,0.0708109467
64,0.0238197654,0.0353827759,0.0468770886,0.0569616789,0.0673374366
65,0.0228121895,0.0335958647,0.0440484306,0.0535624543,0.0643729153
66,0.0217748017,0.0317391662,0.0412806893,0.0504906276,0.0618898681
67,0.0206963996,0.0298434804,0.0386379823,0.0477818189,0.0598308946
68,0.0195765923,0.027947083,0.0361757774,0.0454459034,0.0581156719
69,0.0184242994,0.0260912656,0.0339364654,0.0434679466,0.0566493833
70,0.0172556228,0.0243160811,0.0319464996,0.0418112406,0.0553317624
71,0.0160913446,0.0226566423,0.0302152062,0.0404219979,0.0540659117
72,0.014954311,0.0211402419,0.0287352151,0.0392351502,0.0527661453
73,0.0138669425,0.0197844595,0.0274843217,0.0381806524,0.0513642468
74,0.0128490713,0.0185963229,0.0264284853,0.0371896974,0.0498137218
75,0.0119162597,0.0175724865,0.0255255968,0.0362003069,0.048091833
76,0.0110786895,0.0167003114,0.0247296146,0.0351618636,0.0461994137
77,0.0103406583,0.0159596582,0.0239946747,0.034038279,0.0441586536
78,0.00970065507,0.0153251663,0.0232788172,0.032809637,0.0420092098
79,0.00915194641,0.0147687683,0.0225470397,0.0314722995,0.0398031131
80,0.00868356261,0.0142621986,0.0217734741,0.0300375952,0.0375990118
81,0.00828155378,0.0137792761,0.020942576,0.0285293278,0.0354563046
82,0.00793037512,0.013297784,0.0200493159,0.0269804206,0.033429684
83,0.00761426582,0.0128008245,0.0190984464,0.0254290635,0.0315645331
84,0.00731850141,0.0122775817,0.0181029952,0.0239147408,0.029893508
85,0.00703042399,0.0117234865,0.017082187,0.0224744956,0.0284345105
86,0.00674018484,0.011139829,0.0160590269,0.0211397359,0.027190115
87,0.00644116633,0.0105329082,0.0150577885,0.0199338141,0.0261483854
88,0.00613008192,0.00991283994,0.0141016334,0.0188705238,0.0252848982
89,0.00580678109,0.00929216027,0.0132105567,0.0179535656,0.0245656991
90,0.00547380915,0.00868436836,0.0123998079,0.0171769458,0.0239508606
91,0.00513578745,0.00810254029,0.0116788786,0.0165261911,0.023398282
92,0.00479868812,0.00755812786,0.0110510938,0.0159802042,0.0228673804
93,0.0044690781,0.00706002783,0.0105137845,0.0155135414,0.0223223592
94,0.00415340191,0.00661397488,0.0100589715,0.0150988786,0.0217348026
95,0.00385736116,0.00622227795,0.00967445458,0.0147094324,0.0210854231
96,0.00358543381,0.00588388735,0.00934517096,0.0143211292,0.0203648775
97,0.00334055932,0.00559475285,0.00905468118,0.0139143547,0.0195736547
98,0.00312399826,0.00534841111,0.00878663912,0.013475167,0.0187211185
99,0.00293535852,0.00513672733,0.00852611941,0.0129959131,0.0178238576
100,0.00277276692,0.00495071023,0.00826069932,0.0124752469,0.016903543
101,0.00263315429,0.00478132104,0.00798122325,0.011917599,0.0159845172
102,0.00251261587,0.00462020611,0.00768221268,0.0113321905,0.0150913499
103,0.00240680664,0.00446029652,0.00736191889,0.010731719,0.0142465755
104,0.00231133256,0.00429623562,0.00702204716,0.0101308579,0.0134687949
105,0.00222210345,0.00412461437,0.00666720745,0.00954471688,0.0127712802
106,0.00213562067,0.00394401349,0.0063041654,0.00898740306,0.0121611615
107,0.00204918126,0.00375486843,0.00594097789,0.00847079811,0.0116392226
108,0.00196098997,0.00355918713,0.00558610006,0.00800364127,0.0112002723
109,0.00187017938,0.00336016045,0.00524754458,0.00759097143,0.0108340144
110,0.00177674678,0.00316171062,0.00493216233,0.00723394625,0.0105262976
111,0.00168142261,0.00296802371,0.00464509625,0.00693002152,0.0102606079
112,0.0015854898,0.00278310921,0.00438944014,0.00667344381,0.0100196499
113,0.00149057562,0.00261042272,0.00416611331,0.00645598582,0.00978687328
114,0.00139843757,0.00245257875,0.0039739418,0.00626783891,0.00954781312
115,0.00131076313,0.00231116981,0.00380991983,0.00609857047,0.00929114176
116,0.00122899963,0.00218669721,0.00366961138,0.00593805611,0.009009362
117,0.00115422619,0.00207860811,0.00354764351,0.00577730669,0.00869910943
118,0.00108707454,0.00198542511,0.00343823909,0.005609126,0.00836106793
119,0.00102770046,0.00190494727,0.00333573812,0.00542855543,0.0079995365
120,0.000975802914,0.00183449763,0.00323506247,0.00523308437,0.00762171278
121,0.000930683975,0.0017711905,0.0031320879,0.0050226275,0.00723677871
122,0.000891339745,0.00171219263,0.00302389875,0.00479929049,0.00685488429
123,0.000856570828,0.00165495555,0.00290891329,0.00456696248,0.00648612682
124,0.000825100282,0.00159740108,0.00278688009,0.00433078574,0.00613961597
125,0.000795687637,0.00153804796,0.00265875731,0.00409655946,0.00582270005
126,0.000767229089,0.00147607376,0.00252649581,0.00387013578,0.00554040937
127,0.000738836217,0.00141131279,0.00239275386,0.00365686171,0.00529514863
128,0.000709888272,0.001344196,0.00226057451,0.00346111261,0.00508664644
129,0.000680055919,0.00127564368,0.00213305743,0.00328595061,0.00491214641
130,0.000649297034,0.00120692464,0.00201305461,0.00313292787,0.00476680466
131,0.000617827587,0.00113949749,0.00190291463,0.00300204027,0.00464424302
132,0.000586072483,0.00107484951,0.00180429379,0.00289182329,0.00453719742
133,0.000554602552,0.00101434753,0.00171804497,0.00279957036,0.00443819733
134,0.000524064434,0.000959112705,0.0016441874,0.00272164446,0.00434021433
135,0.000495110103,0.000909928124,0.00158195297,0.00265384842,0.0042372252
136,0.000468332118,0.000867184241,0.00152989869,0.00259181665,0.00412464671
137,0.00044420965,0.000830863588,0.00148606988,0.00253139247,0.00399961356
138,0.000423068887,0.000800562623,0.00144819564,0.00246895925,0.00386108693
139,0.000405059883,0.000775545575,0.00141389695,0.00240170015,0.00370979669
140,0.000390150328,0.000754822871,0.00138088837,0.0023277694,0.00354803467
141,0.000378135221,0.000737245329,0.00134715638,0.00224636743,0.00337932793
142,0.000368660258,0.00072160473,0.00131110113,0.00215772058,0.00320802922
143,0.00036125575,0.000706731724,0.00127163226,0.00206297487,0.00303886622
144,0.00035537739,0.000691583074,0.00122821459,0.00196401943,0.00287649151
145,0.000350449953,0.00067531186,0.00118086384,0.00186326043,0.00272507203
146,0.000345910155,0.000657316302,0.00113009683,0.00176336856,0.0025879504
147,0.000341245372,0.000637265038,0.00107684432,0.00166702372,0.00246740178
148,0.000336025527,0.000615098843,0.00102233661,0.00157667887,0.00236450004
149,0.000329926323,0.000591010729,0.000967974082,0.0014943614,0.00227909638
150,0.000322742828,0.000565407974,0.000915194403,0.00142152593,0.00220990382
151,0.000314393292,0.000538860748,0.000865347872,0.00135896664,0.00215467225
152,0.000304913848,0.000512042653,0.000819590355,0.00130679181,0.00211043235
153,0.000294445377,0.000485668644,0.000778801101,0.0012644575,0.00207378227
154,0.00028321428,0.000460435439,0.000743529929,0.00123085264,0.00204118954
155,0.00027150917,0.000436968844,0.000713975444,0.00120442431,0.0020092815
156,0.000259655572,0.000415781376,0.000689993228,0.00118332912,0.0019751005
157,0.000247990625,0.00039724244,0.000671130556,0.00116559618,0.00193630526
158,0.000236839564,0.000381562027,0.000656682349,0.00114928689,0.00189130563
159,0.000226495374,0.000368787776,0.000645761834,0.00113263886,0.00183932486
160,0.000217202651,0.000358814158,0.000637378819,0.00111418329,0.00178038995
161,0.000209146223,0.000351401782,0.000630518586,0.00109282861,0.00171525684
162,0.00020244472,0.000346204206,0.000624215038,0.00106790661,0.0016452822
163,0.000197148857,0.000342799399,0.000617612911,0.00103918069,0.00157225696
164,0.000193243946,0.000340722965,0.000610015251,0.00100681908,0.00149821876
165,0.000190655889,0.000339500481,0.000600914013,0.000971338741,0.00142526097
166,0.000189259821,0.000338676686,0.000590003243,0.000933527238,0.00135535436
167,0.000188890491,0.000337839833,0.000577175768,0.000894351304,0.00129019538
168,0.000189353535,0.000336640103,0.000562505611,0.000854860888,0.00123109124
169,0.000190436864,0.000334801616,0.000546219224,0.000816097057,0.00117888803
170,0.000191921542,0.000332128127,0.000528659211,0.000779010917,0.001133944
171,0.000193591669,0.000328502995,0.00051024437,0.000744399026,0.00109614572
172,0.000195242961,0.000323884361,0.000491429706,0.000712858826,0.00106496189
173,0.000196689864,0.000318296689,0.000472669624,0.000684765482,0.00103952621
174,0.000197771141,0.000311819938,0.000454386768,0.000660269583,0.00101873965
175,0.000198354019,0.000304577557,0.000436948194,0.000639313373,0.00100138115
176,0.000198336972,0.000296724392,0.000420649678,0.000621661843,0.00098621648
177,0.000197651327,0.000288435344,0.000405708112,0.000606944161,0.000972095997
178,0.000196261802,0.000279895384,0.000392261261,0.000594700471,0.000958033949
179,0.000194166128,0.000271291249,0.000380373554,0.000584429252,0.000943264337
180,0.000191393843,0.000262804885,0.00037004626,0.000575630922,0.00092727095
181,0.000188004319,0.000254608514,0.000361230218,0.000567844236,0.000909791736
182,0.000184084059,0.00024686103,0.000353839362,0.00056067313,0.000890799981
183,0.00017974328,0.000239705356,0.000347763477,0.000553802849,0.000870466638
184,0.000175111786,0.000233266377,0.000342878984,0.000547005355,0.000849109444
185,0.00017033417,0.000227649101,0.000339056965,0.000540135088,0.000827135131
186,0.00016556438,0.000222936802,0.000336168116,0.000533116954,0.000804981051
187,0.000160959776,0.00021918901,0.000334084732,0.000525929015,0.000783061966
188,0.000156674797,0.000216439356,0.000332680214,0.000518582595,0.000761726707
189,0.000152854465,0.000214693415,0.000331826872,0.0005111025,0.000741227982
190,0.000149627957,0.000213926788,0.000331392936,0.000503509744,0.000721707042
191,0.00014710255,0.000214083738,0.000331239754,0.000495808662,0.000703193269
192,0.000145358233,0.000215076738,0.000331220051,0.000487979622,0.000685617266
193,0.000144443297,0.00021678725,0.000331177959,0.000479977821,0.000668834793
194,0.000144371204,0.000219068012,0.000330951255,0.0004717379,0.000652657993
195,0.000145118946,0.000221746993,0.000330375952,0.000463183493,0.000636889885
196,0.000146627097,0.000224633039,0.000329293068,0.00045424026,0.000621358034
197,0.000148801626,0.000227523115,0.00032755712,0.000444850665,0.00060594367
198,0.000151517476,0.000230210863,0.000325045627,0.000434988563,0.000590603194
199,0.000154623794,0.000232496077,0.000321668765,0.000424671759,0.00057537998
200,0.00015795061,0.000234194598,0.000317378229,0.000413970937,0.00056040542
""",
"""Iteration,S01,S02,S03
1,0.962886405,1.00592889,0.997733523
2,0.925312841,0.958351054,0.940011701
3,0.886427076,0.908415103,0.883065209
4,0.84568039,0.856928666,0.828281291
5,0.80296523,0.804943388,0.776894767
6,0.758566287,0.753630452,0.729886484
7,0.713083064,0.704158086,0.68791326
8,0.667333692,0.657581509,0.651272622
9,0.622250314,0.614753748,0.619902348
10,0.578776059,0.576263064,0.593411736
11,0.537772407,0.542399888,0.571139071
12,0.49994392,0.513153308,0.552227931
13,0.46578507,0.488234536,0.53571399
14,0.435551467,0.467122722,0.520613808
15,0.409255399,0.449126927,0.506007652
16,0.38668351,0.433457295,0.491109647
17,0.367432711,0.419298284,0.475320232
18,0.35095925,0.405877377,0.458257906
19,0.33663525,0.392523663,0.439769299
20,0.323806962,0.378712156,0.419918616
21,0.311849455,0.364091328,0.39895918
22,0.300213309,0.34849305,0.37729114
23,0.288460062,0.331925763,0.355410254
24,0.276284475,0.314553069,0.333852996
25,0.263523051,0.296661012,0.313143117
26,0.250149483,0.278617972,0.29374417
27,0.236258803,0.260831393,0.276021629
28,0.222042795,0.243705412,0.260217047
29,0.207759711,0.227602994,0.246435443
30,0.193701558,0.212815453,0.234645845
31,0.180162037,0.199541292,0.224693764
32,0.167407862,0.187875311,0.216323466
33,0.15565562,0.177807952,0.209207209
34,0.145055583,0.169233934,0.202978274
35,0.135683161,0.161968533,0.197264576
36,0.127537927,0.155769349,0.191719852
37,0.120549503,0.15036111,0.186049909
38,0.114589052,0.145461071,0.18003209
39,0.109484787,0.140802705,0.173526837
40,0.105039711,0.136155797,0.166481038
41,0.101049785,0.1313415,0.158923604
42,0.0973209046,0.126241553,0.150954326
43,0.0936833017,0.120801374,0.142727586
44,0.0900023921,0.115027372,0.134432805
45,0.0861854816,0.108979248,0.126273606
46,0.0821841778,0.102758447,0.118447633
47,0.0779927449,0.0964941217,0.111128732
48,0.073642966,0.090328087,0.104452823
49,0.0691963269,0.0844001611,0.0985083918
50,0.0647344824,0.0788351419,0.0933320052
51,0.0603490159,0.0737323928,0.088908799
52,0.0561314587,0.0691586972,0.0851774604
53,0.0521644124,0.06514469,0.0820388651
54,0.0485144308,0.0616848308,0.0793672931
55,0.0452270971,0.0587405816,0.0770230132
56,0.0423244937,0.0562462002,0.0748650149
57,0.039805032,0.0541163924,0.0727627618
58,0.037645408,0.0522549717,0.0706060228
59,0.0358042862,0.0505636754,0.0683120943
60,0.0342272078,0.0489503469,0.0658300078
61,0.0328521636,0.0473358318,0.0631416235
62,0.0316152718,0.0456591052,0.0602597855
63,0.0304560544,0.0438803523,0.0572239596
64,0.0293218892,0.0419819268,0.054093954
65,0.0281713347,0.0399673066,0.0509424408
66,0.0269761551,0.0378583287,0.0478470344
67,0.0257220014,0.0356911075,0.0448826565
68,0.0244078312,0.0335111197,0.0421148297
69,0.0230442477,0.0313679615,0.0395943987
70,0.0216510157,0.0293102681,0.0373540168
71,0.0202540568,0.0273812208,0.0354065444
72,0.0188822399,0.025614978,0.033745331
73,0.0175642679,0.0240342499,0.0323461902
74,0.0163259205,0.0226491201,0.0311707424
75,0.0151878565,0.0214570952,0.030170715
76,0.0141641075,0.0204442593,0.029292738
77,0.0132613201,0.019587327,0.0284831733
78,0.0124787348,0.0188563279,0.0276925528
79,0.0118088238,0.0182176271,0.0268792719
80,0.0112384627,0.0176369866,0.026012283
81,0.0107504774,0.017082395,0.0250726404
82,0.01032539,0.0165264414,0.0240538655
83,0.00994319131,0.0159480689,0.0229612023
84,0.00958498065,0.0153336157,0.0218099274
85,0.00923434488,0.0146771204,0.0206229455
86,0.00887838226,0.0139799348,0.019427942
87,0.00850831972,0.0132497464,0.0182543809
88,0.00811971207,0.0124991503,0.0171306226
89,0.00771224989,0.0117439399,0.0160814022
90,0.00728923375,0.0110012914,0.0151258555
91,0.00685679598,0.0102880112,0.0142762157
92,0.00642296436,0.00961899134,0.0135372347
93,0.00599666591,0.0090059887,0.012906314
94,0.00558676401,0.00845680213,0.0123742709
95,0.00520120902,0.00797488006,0.0119266148
96,0.00484636442,0.0075593513,0.0115451781
97,0.00452654824,0.00720543444,0.0112099255
98,0.00424380681,0.00690515329,0.0109007692
99,0.00399791548,0.00664826545,0.0105992285
100,0.00378658173,0.00642330204,0.0102898056
101,0.00360581111,0.00621861642,0.00996097882
102,0.00345038609,0.00602334897,0.00960576366
103,0.00331440376,0.00582823162,0.00922182952
104,0.00319181834,0.00562617685,0.00881120191
105,0.00307694046,0.00541262053,0.00837961334
106,0.00296485347,0.00518561234,0.00793559113
107,0.00285171895,0.00494567029,0.00748938551
108,0.00273495632,0.00469543507,0.00705184626
109,0.00261329373,0.00443917387,0.00663335096
110,0.00248669967,0.0041821921,0.00624287426
111,0.00235621376,0.00393021339,0.0058872672
112,0.00222370241,0.00368878579,0.00557079115
113,0.00209156877,0.00346276363,0.00529492443
114,0.00196244764,0.00325590361,0.00505843434
115,0.00183891377,0.00307059947,0.0048576846
116,0.00172322806,0.00290776547,0.00468712998
117,0.00161714019,0.00276686439,0.004539938
118,0.0015217593,0.00264606387,0.0044086715
119,0.00143749704,0.00254249475,0.00428596635
120,0.00136408066,0.00245257894,0.00416514495
121,0.00130062755,0.00237239087,0.00404071676
122,0.00124576841,0.00229801751,0.0039087315
123,0.00119780294,0.00222588488,0.00376696655
124,0.0011548709,0.00215302533,0.00361494624
125,0.00111512165,0.00207726723,0.00345380566
126,0.00107686728,0.00199733734,0.00328602454
127,0.00103870705,0.0019128749,0.00311506537
128,0.000999615037,0.00182436392,0.00294495601
129,0.00095898663,0.00173299732,0.00277985823
130,0.000916643609,0.00164049069,0.00262366108
131,0.000872801379,0.00154886688,0.00247963308
132,0.000828004689,0.00146023263,0.00235015857
133,0.000783040452,0.00137656781,0.00223657453
134,0.000738837384,0.00129954438,0.00213911368
135,0.00069636243,0.00123038843,0.00205695011
136,0.000656523254,0.00116979356,0.00198833505
137,0.000620084655,0.0011178885,0.00193080336
138,0.000587604847,0.00107425728,0.0018814271
139,0.000559395249,0.00103800551,0.00183709018
140,0.000535505084,0.00100786309,0.00179475863
141,0.000515729852,0.000982311394,0.00175172329
142,0.000499640793,0.000959721959,0.00170579634
143,0.000486630974,0.00093849371,0.00165544835
144,0.000475972627,0.000917177284,0.00159987901
145,0.000466879975,0.000894576969,0.00153902063
146,0.000458571832,0.00086982357,0.00147347988
147,0.000450328882,0.000842414594,0.00140442734
148,0.000441541432,0.000812221221,0.00133344891
149,0.000431744672,0.000779464353,0.00126237435
150,0.000420639764,0.000744664443,0.00119309965
151,0.000408100396,0.000708571549,0.00112741829
152,0.00039416569,0.000672083106,0.00106687512
153,0.000379021305,0.000636157226,0.00101265285
154,0.000362971394,0.000601728976,0.000965497976
155,0.000346404458,0.000569636118,0.000925688754
156,0.000329756358,0.000540559374,0.000893044338
157,0.000313473575,0.000514980619,0.000866970543
158,0.000297979462,0.000493160575,0.000846535245
159,0.000283645683,0.000475135821,0.000830564519
160,0.000270770378,0.000460733409,0.000817749688
161,0.00025956388,0.000449600089,0.000806755519
162,0.000250142145,0.000441242291,0.00079632058
163,0.000242527407,0.00043507257,0.000785342343
164,0.000236655123,0.000430458137,0.00077294157
165,0.000232385875,0.000426767463,0.000758502827
166,0.00022952072,0.000423411542,0.00074169025
167,0.000227818435,0.000419877237,0.000722439877
168,0.000227013165,0.000415751101,0.000700931654
169,0.000226831203,0.000410733037,0.00067754563
170,0.000227005889,0.000404640075,0.000652807678
171,0.000227289931,0.000397401328,0.000627330393
172,0.000227464772,0.000389045772,0.000601754597
173,0.000227346921,0.000379684867,0.000576696209
174,0.000226791442,0.000369492192,0.000552702219
175,0.000225692948,0.000358682183,0.000530218309
176,0.000223984607,0.000347489847,0.000509569312
177,0.000221635695,0.000336152911,0.000490952439
178,0.000218648216,0.000324897442,0.000474442085
179,0.000215053055,0.00031392745,0.000460004126
180,0.000210906017,0.000303418535,0.000447517009
181,0.000206283985,0.000293515212,0.000436796687
182,0.000201281308,0.000284331267,0.000427622427
183,0.000196006421,0.000275952256,0.000419760883
184,0.00019057861,0.000268439214,0.000412986284
185,0.000185124783,0.000261832668,0.000407095296
186,0.000179776109,0.000256156179,0.000401915848
187,0.000174664376,0.000251418853,0.000397309916
188,0.000169918005,0.000247616506,0.000393170949
189,0.00016565771,0.000244731438,0.0003894171
190,0.000161991876,0.00024273101,0.000385981798
191,0.000159011827,0.000241565437,0.000382803341
192,0.000156787223,0.000241165321,0.000379815147
193,0.000155361866,0.000241439553,0.000376938104
194,0.000154750255,0.000242274156,0.000374076112
195,0.000154935199,0.00024353261,0.000371115453
196,0.000155866763,0.000245058006,0.000367928169
197,0.000157462786,0.000246677215,0.000364379126
198,0.00015961108,0.000248207043,0.000360336029
199,0.000162173337,0.000249462113,0.000355681327
200,0.000164990643,0.000250264042,0.000350324707
"""]
if __name__ == "__main__":
    main()
