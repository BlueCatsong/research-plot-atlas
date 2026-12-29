"""局部放大图  /  Inset zoom   ·   inset_zoom
碰撞瞬时或局部差异
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_inset_zoom.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  双峰载荷   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓变温升   /   spectrum   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
参考入口  https://matplotlib.org/stable/gallery/  ·  https://github.com/Kkkakania/matlab-scientific-figures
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
        "seed": 1803595154,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "tide",
        "rows": 241,
        "cols": 5,
        "seed": 1921645608,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "spectrum",
        "rows": 241,
        "cols": 5,
        "seed": 93244606,
    },
]
KEY = "inset_zoom"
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
0,5.59824818,11.2179527,15.5928326,18.8978793
0.0416666667,5.31786328,11.5474073,15.3944239,18.4646048
0.0833333333,5.76921222,11.1560886,15.0229411,18.8673741
0.125,5.92088624,11.3440327,15.4878566,18.4769581
0.166666667,6.34965987,11.6998416,14.8359413,18.1781551
0.208333333,6.31435626,11.0734141,14.4858957,17.7362898
0.25,6.34644106,11.1365923,14.6399642,17.7383348
0.291666667,6.12371141,10.9330454,14.87604,17.1057611
0.333333333,6.68800792,10.5813654,14.7020584,17.6789411
0.375,5.89125199,11.125342,13.7105886,16.671149
0.416666667,6.06356622,11.0602549,14.0133748,16.6350446
0.458333333,6.12099774,10.1209934,13.9934003,16.4196602
0.5,6.49398365,10.7994141,13.5491415,16.2562839
0.541666667,6.35012712,10.3626032,13.4053046,15.8264713
0.583333333,7.01898134,10.357808,13.3084122,15.7153307
0.625,6.65753785,10.668907,13.5336585,15.8741871
0.666666667,6.58421999,10.1945621,12.5408782,15.796138
0.708333333,6.33784398,9.38672257,11.8975334,15.4249184
0.75,6.03470443,9.67507189,12.5393444,15.8368419
0.791666667,6.23796807,9.17855409,12.1799566,15.5184002
0.833333333,6.27597741,9.62567509,12.1828632,15.1629153
0.875,6.28996348,9.34950666,12.3845211,15.1280924
0.916666667,6.05946014,8.72467353,12.2234928,15.1658111
0.958333333,6.152661,9.29291747,11.7973091,14.9935972
1,6.05204109,9.0779999,11.9955368,14.4685123
1.04166667,6.35365708,8.57221549,11.5263128,15.0478417
1.08333333,5.88308857,8.47987111,11.3171011,14.8376315
1.125,5.87653027,8.81277553,11.374335,14.9349946
1.16666667,5.61710023,8.34087121,11.7434331,14.8154672
1.20833333,5.92424866,8.2582577,11.3474071,14.883408
1.25,5.81649421,8.63633675,11.5146022,14.5032321
1.29166667,5.62177736,8.5218679,11.3775309,14.6146068
1.33333333,5.42229438,8.3508482,11.792817,14.100229
1.375,5.14457972,8.06875774,11.7821857,14.7002436
1.41666667,5.08219883,8.16685311,11.4775004,14.4109833
1.45833333,5.21913056,7.95954987,11.6901783,14.3237966
1.5,5.26597351,8.02050402,11.4519687,14.8648394
1.54166667,4.87111204,8.36273728,11.6023116,14.6073255
1.58333333,5.01345745,7.96698265,11.5787672,14.3313946
1.625,5.28428548,8.20295133,11.3447534,14.2580452
1.66666667,5.25911282,8.58843506,12.1920602,14.3012058
1.70833333,4.93334731,8.07655796,11.7894387,14.1047083
1.75,5.05523501,8.38766535,11.820739,14.5488332
1.79166667,5.29772334,8.52266967,11.7388461,14.8561899
1.83333333,5.27926228,8.55655402,11.8591132,14.3756392
1.875,5.18446023,8.52246011,12.0597095,14.3172988
1.91666667,5.69004127,8.69033649,11.6619236,14.2495559
1.95833333,5.29732554,8.57062382,12.0876017,14.4147326
2,5.56149761,9.28547721,12.4405305,14.1811136
2.04166667,5.44135157,9.36318909,11.955749,15.0056451
2.08333333,5.29411041,9.38545135,12.5718408,14.9064653
2.125,5.96218443,9.24575032,12.2013435,15.2441871
2.16666667,6.10071825,9.56392781,12.4343294,15.3673034
2.20833333,6.55445604,9.78668866,12.8223805,14.7803548
2.25,6.50348604,9.90117909,12.8796333,15.6898835
2.29166667,7.53080028,9.96118656,13.0322007,15.8503996
2.33333333,7.48016,11.0126736,13.3250896,16.1311487
2.375,8.92802157,11.8303385,13.995138,16.677388
2.41666667,10.1326395,12.5361172,14.6173518,17.4289946
2.45833333,11.6788522,13.4091817,15.0035793,17.8518002
2.5,13.3632568,15.0534733,16.2305884,18.7946653
2.54166667,15.6038575,17.2074148,17.6069982,20.1714145
2.58333333,18.3922411,18.7986148,19.8543749,21.520241
2.625,21.851035,21.1778335,22.0242342,23.6690087
2.66666667,26.7469851,25.3047328,24.7480358,26.4654214
2.70833333,31.3902769,30.2381597,28.8632652,29.0566122
2.75,35.4167344,34.6539847,33.7672295,33.48886
2.79166667,39.1738779,38.8289231,38.2386287,38.4278025
2.83333333,41.7178042,41.8596008,42.0537416,42.9544459
2.875,43.9718656,44.7348912,46.1015926,47.4123689
2.91666667,44.7836266,47.0008026,48.7691044,51.0392692
2.95833333,44.3289734,47.7575309,50.5221859,53.4467757
3,43.6429314,47.5440269,51.6412211,56.220779
3.04166667,42.0106506,46.8785463,51.4130038,56.5077966
3.08333333,40.1596005,45.1493478,50.7317642,57.4443138
3.125,37.0637681,42.9805289,49.102082,56.6738003
3.16666667,34.3981949,40.2887377,47.0944725,54.7792837
3.20833333,32.276342,37.9708055,44.9023932,52.9075775
3.25,30.0803725,35.3223124,42.4145464,50.9738542
3.29166667,28.3277637,33.291684,39.9979978,48.1258461
3.33333333,26.9731615,32.1080739,38.2681332,46.4511286
3.375,26.7506733,30.9776774,36.9656049,44.2645345
3.41666667,26.2311194,30.2859263,36.2916599,42.9070489
3.45833333,25.9771974,29.8158098,35.738188,42.0345625
3.5,26.0157495,30.30634,35.2949404,41.708319
3.54166667,26.0518478,30.4062639,35.352072,41.3374336
3.58333333,26.1091572,30.978193,35.9609799,41.533217
3.625,26.0036078,30.5187604,36.6390227,41.8813007
3.66666667,25.8078934,31.0075513,37.0223368,41.8917167
3.70833333,25.5663509,30.8499745,36.7625983,41.7446596
3.75,24.4350274,30.1654479,36.3354865,41.9989678
3.79166667,23.1057115,29.4018022,36.0850641,41.4005305
3.83333333,22.4743522,28.1640258,35.1278334,40.9665719
3.875,21.4706955,27.3858409,34.6117141,39.874316
3.91666667,20.9378712,26.5729733,33.5828861,38.856349
3.95833333,20.1747177,26.0423574,31.9957532,38.1690229
4,19.9141281,25.4527333,31.741508,36.4777433
4.04166667,19.4703897,25.6325027,30.7053756,35.6484008
4.08333333,19.921601,25.2855075,30.7057536,34.8813478
4.125,20.2252898,25.0060319,30.7349822,34.6617839
4.16666667,20.9484827,25.6968643,30.1855215,34.3528834
4.20833333,21.0220702,26.5611905,30.8521542,34.3053024
4.25,22.4368728,27.6314038,31.764117,34.4022838
4.29166667,23.3406417,28.159775,32.0777341,34.554707
4.33333333,24.0343702,28.774585,32.7495366,35.229402
4.375,24.0654298,29.8885024,34.164157,35.5717742
4.41666667,25.1657586,29.9930466,34.1201591,36.1554632
4.45833333,25.2305973,30.2459916,34.0050896,36.5163239
4.5,24.6596316,30.0372426,34.2820781,36.6002117
4.54166667,24.5649214,30.3600896,33.862834,36.4960837
4.58333333,24.8429343,30.1951734,33.8060086,35.8961372
4.625,24.2141529,28.6998234,33.5824937,35.9915682
4.66666667,23.1663479,28.8822524,32.237356,35.6001869
4.70833333,22.8067116,28.0244095,31.3578325,34.8524439
4.75,22.5337395,27.4373354,30.8960755,33.5096786
4.79166667,21.6524392,27.1544559,29.7242034,32.7120658
4.83333333,21.397818,26.2973513,29.4562215,32.2739107
4.875,21.8703755,25.9328175,28.9163074,31.7466711
4.91666667,22.0241986,25.6140105,28.2270611,30.8807799
4.95833333,21.9397869,26.2811127,28.2890799,31.0081904
5,22.8102297,25.4965599,28.0913079,30.4996491
5.04166667,22.8055924,26.1374238,27.7229699,30.4087129
5.08333333,23.3887499,26.743505,28.0605176,30.1671543
5.125,24.13936,26.9539475,28.20968,30.988175
5.16666667,24.5961952,27.7964077,28.7481939,31.102166
5.20833333,25.3950451,27.3766628,29.3002127,31.9911447
5.25,24.8874538,27.3234553,29.8044584,32.1135323
5.29166667,24.8395595,28.3276082,29.2525348,32.0688505
5.33333333,24.7319566,27.1044758,29.7612122,32.743994
5.375,24.0742587,26.7149725,29.0594605,32.4208277
5.41666667,23.9825752,26.205921,29.4835851,32.5966807
5.45833333,23.6292078,26.5808701,29.4880468,32.4991096
5.5,23.1008719,25.5407237,28.9252417,32.2671503
5.54166667,22.7508759,25.0310512,28.2041415,32.1357664
5.58333333,22.4243963,24.6275065,27.9629945,31.4736536
5.625,22.33492,24.4680101,27.5082015,31.1812557
5.66666667,21.7111002,24.0189785,27.4156938,31.0332327
5.70833333,21.5421867,24.0937355,27.2788337,30.3538957
5.75,21.7052826,24.1872761,27.4501401,30.2650851
5.79166667,21.5664862,24.0300804,27.001037,30.246548
5.83333333,22.0473693,24.2446952,27.6544314,30.46606
5.875,22.4560229,24.9465634,27.3621341,30.7660538
5.91666667,22.897553,24.81321,27.5384723,31.0887296
5.95833333,22.5014296,25.1700861,28.1058726,31.236884
6,22.7705455,25.5162848,28.6189575,31.9048536
6.04166667,22.9130513,25.5239233,29.1194222,31.8075737
6.08333333,22.8691326,25.9626841,29.6812478,32.3454441
6.125,23.248458,26.1774769,30.0099058,33.2620537
6.16666667,23.3101125,26.5083496,29.7932511,33.0636568
6.20833333,22.814468,25.9194051,29.9745486,33.6092265
6.25,22.5095918,26.1495307,29.6973824,33.2636351
6.29166667,22.1591616,25.8556855,29.968188,33.0518085
6.33333333,22.1141689,26.3052149,29.7398014,33.540729
6.375,22.3370145,25.8620095,29.4930721,33.2681602
6.41666667,21.8462688,25.8083383,28.8011467,33.02034
6.45833333,22.2419779,25.6346056,29.2011811,33.1170432
6.5,22.2990885,25.5521116,28.9837638,32.4378817
6.54166667,22.1522087,26.1923183,28.944957,32.3174339
6.58333333,22.2435316,25.4738088,29.5493085,32.4337704
6.625,22.0804201,25.9380246,29.5569948,32.5297798
6.66666667,22.8231038,26.8827997,29.8318,33.1044819
6.70833333,23.1669046,27.2380379,29.7284089,32.9118706
6.75,23.9584862,26.7684255,30.5570194,33.4119438
6.79166667,24.5028089,28.0154057,30.7292706,33.870747
6.83333333,24.595397,27.8540868,31.3966454,34.9464252
6.875,25.7599968,28.2718313,31.2334446,34.7425002
6.91666667,25.7173229,28.8574485,31.7553838,35.8619885
6.95833333,26.237228,29.5420538,32.3361976,36.3004243
7,26.6018927,29.896641,33.3420369,36.4531923
7.04166667,27.1446455,30.2316673,33.3531841,37.4613448
7.08333333,26.9208463,30.6285731,33.8421482,38.1156539
7.125,27.6862436,30.8878497,34.1864943,38.6639651
7.16666667,27.6788489,31.2261469,34.9239397,38.435914
7.20833333,27.8731064,31.6677346,34.7870796,39.5129499
7.25,28.4829371,31.7250505,35.1514323,39.5789831
7.29166667,28.6467705,32.0696924,35.1814758,39.866691
7.33333333,28.7492433,32.0605362,35.655355,40.5244406
7.375,29.2063359,32.7370757,36.2075747,41.3599749
7.41666667,29.1285905,32.2073055,36.1215399,41.478649
7.45833333,28.6655273,32.3148012,36.35924,42.0480369
7.5,29.1903084,32.4768312,36.3670127,42.3264106
7.54166667,29.1086333,32.6690439,37.0669038,42.4124045
7.58333333,28.2946906,32.0803409,36.5088641,42.3830731
7.625,28.5063393,32.1448609,36.5064476,42.5851709
7.66666667,27.6931653,31.8620189,37.1280071,42.3988223
7.70833333,26.7172737,31.6881949,36.5371187,42.8551614
7.75,26.5156151,30.8655055,35.907274,42.1439022
7.79166667,25.8772727,30.2081358,36.0767664,42.33988
7.83333333,25.5560204,30.2586558,35.94483,41.5094448
7.875,25.2533826,29.4519338,35.7396506,40.9729885
7.91666667,24.3143583,29.1199162,34.5599677,41.0628701
7.95833333,24.3603188,28.7680152,34.361584,40.8169334
8,23.5338902,28.4536844,34.6029071,40.0643721
8.04166667,23.1873038,27.3727819,33.683423,39.9617797
8.08333333,23.2801167,27.9940247,33.731532,39.3236422
8.125,23.1034243,27.4949844,33.2618112,38.8250848
8.16666667,22.3336419,27.2660533,32.8952361,37.9165016
8.20833333,22.1710166,27.4488568,32.9997476,37.8428921
8.25,22.4193837,27.1319035,32.6164009,37.7129862
8.29166667,21.8791576,27.3280611,32.6737687,37.533638
8.33333333,21.9118751,27.1319577,32.6422305,37.2941997
8.375,22.2612546,27.7799773,32.9211735,36.6528958
8.41666667,22.4416635,27.6805453,32.7972224,36.860046
8.45833333,22.4808376,27.5143743,32.778893,36.4366363
8.5,22.9099709,27.6442987,32.98408,36.8796293
8.54166667,22.425424,27.7729783,32.6041338,36.5381966
8.58333333,22.9550906,28.1826697,32.4983394,35.8707575
8.625,22.6840333,28.5205222,32.5657523,35.9580905
8.66666667,22.6852313,27.9655827,32.5526633,35.8759466
8.70833333,23.1604217,28.2734099,31.946408,35.4456507
8.75,22.3938353,28.0453177,32.4805158,35.0461076
8.79166667,22.3620219,27.5625624,32.1697986,34.8437284
8.83333333,22.7722189,27.7638779,31.8725545,34.3478042
8.875,22.9365778,27.4829136,31.5035266,33.9734426
8.91666667,23.2010489,27.5723666,31.6884795,34.0933822
8.95833333,22.6384172,27.6699506,31.0388132,33.4912757
9,22.5054093,27.6737895,31.1439046,33.1251165
9.04166667,22.4040384,27.2876436,30.9186534,32.959045
9.08333333,22.913229,27.3159709,30.4797063,32.3978334
9.125,23.3249219,27.6392314,30.3860078,31.8740603
9.16666667,23.16803,27.4946636,30.072326,32.2416844
9.20833333,23.4598723,27.1128141,30.1901451,32.0050162
9.25,23.8058613,27.2630065,29.99957,31.5910328
9.29166667,23.2333736,27.2087677,29.7509457,31.5403988
9.33333333,23.8680582,27.2762837,29.3153902,31.4131997
9.375,23.6009647,27.3369655,28.9870913,31.307234
9.41666667,23.8941392,27.0633303,29.5306322,31.3832936
9.45833333,23.8257345,26.6032484,29.0104106,31.4217741
9.5,24.1866533,26.796656,28.8295638,31.089797
9.54166667,23.8145906,26.4657636,28.190572,31.0793555
9.58333333,23.8625749,26.2053808,27.8566402,31.0291241
9.625,23.1965905,26.0105068,28.4918148,30.451967
9.66666667,23.6173315,25.8527277,28.3883435,30.8534422
9.70833333,23.4784708,26.1030967,28.2596498,30.55874
9.75,23.4775343,25.5165488,27.7562923,30.6043436
9.79166667,23.4881174,25.7947287,27.9804482,30.8874779
9.83333333,23.207102,25.4586619,27.2312712,30.438433
9.875,23.3446907,25.6752501,27.1541199,30.5822471
9.91666667,23.3670793,24.7979486,27.4685638,30.7319466
9.95833333,22.9552053,24.9694511,27.918356,31.4722094
10,23.0306864,24.6757593,27.7849944,31.0717676
""",
"""Time,S01,S02,S03,S04
0,23.4864119,32.3280093,40.5909578,45.6312222
0.0416666667,23.2520099,33.5482673,40.4308366,45.8438681
0.0833333333,23.7614935,34.4929712,40.5934201,45.9185334
0.125,24.4693076,34.5025839,39.9624784,44.2806455
0.166666667,24.9642118,33.8606974,40.1647084,45.6952987
0.208333333,25.4653298,34.7705817,41.3250031,45.4298182
0.25,26.1234505,35.305521,40.3419375,45.5481629
0.291666667,25.7122271,35.0185402,41.0406364,45.6055373
0.333333333,27.0754646,34.5297155,39.6669955,44.7551528
0.375,26.9878847,34.5907455,40.4492206,44.6884462
0.416666667,26.7888135,34.6586464,39.4020441,44.7691425
0.458333333,26.452115,34.6399199,40.2360885,44.6627662
0.5,27.0017827,34.4897542,40.0184019,45.0750109
0.541666667,26.7214239,34.1940179,40.0695415,44.5705785
0.583333333,27.1464732,33.2487939,38.6270709,44.3186908
0.625,26.2717055,32.7619871,37.9739556,43.5742789
0.666666667,26.4528005,33.5114996,37.7453847,43.7143978
0.708333333,26.5673835,32.1826134,38.4590497,43.6217021
0.75,26.3050493,32.1816951,37.4246455,43.1701888
0.791666667,25.47336,31.4117573,36.2344911,42.5739887
0.833333333,24.7559791,31.4643228,35.8640215,42.5925235
0.875,24.8890495,30.7566179,36.0147812,41.9874477
0.916666667,24.2831575,29.369945,35.2489558,40.7091388
0.958333333,23.1693703,29.1636652,34.2400979,41.1443832
1,22.3768834,28.5241695,33.9081083,40.384176
1.04166667,22.9892267,27.6963894,34.8529994,39.9869178
1.08333333,21.4590939,27.0862137,32.9975107,38.6344864
1.125,21.5736166,27.2145712,31.6596089,38.5531826
1.16666667,21.5105194,26.9444589,32.3377983,39.192778
1.20833333,21.0929366,26.6278966,32.0089107,39.045614
1.25,20.5660935,25.8023469,31.7721389,36.9785891
1.29166667,19.2524043,24.8912032,31.9427196,37.7191285
1.33333333,19.9655888,24.8192764,30.95165,36.8146989
1.375,19.8813004,24.4685232,29.7057695,36.3867624
1.41666667,19.5914048,24.6357149,30.7657681,36.0301299
1.45833333,20.0376393,24.6205397,30.4560455,36.0003769
1.5,19.012824,24.3501619,30.9448765,36.3425999
1.54166667,19.1317862,24.4198605,30.7223708,35.5326345
1.58333333,20.3413203,25.3029743,30.6237652,36.0991262
1.625,19.0160743,24.931753,30.599456,36.6155594
1.66666667,19.6334062,25.2924665,31.406851,35.4165729
1.70833333,20.2069991,26.1258775,31.9334047,35.4193359
1.75,20.2090192,26.0761986,31.8110967,36.9596788
1.79166667,22.1379222,26.7513428,32.7519124,37.4037835
1.83333333,21.2415091,27.2449649,32.7395831,37.2660165
1.875,22.7735196,28.5168053,32.4592941,37.8039549
1.91666667,23.4089433,29.3086725,33.9434459,37.9613321
1.95833333,24.1599611,29.7727614,35.6790314,39.1044245
2,25.1876096,31.4284693,36.5427235,40.3880553
2.04166667,26.6180238,31.6873604,36.8033601,40.5167422
2.08333333,27.0145831,32.3725387,38.2378679,42.7838934
2.125,28.284902,34.4883484,38.5785449,42.173369
2.16666667,30.5009021,35.212188,40.2004558,42.7045395
2.20833333,31.4124149,36.2580677,41.3942934,45.0421278
2.25,32.5925194,37.9249675,42.9234383,45.9350315
2.29166667,34.1817074,38.7069374,43.724174,47.6575442
2.33333333,35.5796805,40.5223573,44.3438677,48.1340119
2.375,37.9484348,41.4082622,46.3162335,50.2058358
2.41666667,38.4304687,43.5989985,46.151124,51.546042
2.45833333,40.3561446,45.015153,48.8971899,54.1837005
2.5,41.9241313,45.9929815,51.1878973,55.5132795
2.54166667,43.6899805,48.4678101,51.5815139,57.4251921
2.58333333,45.0907107,49.769771,53.0644143,58.9302254
2.625,46.8937868,51.1675778,55.2556598,60.2725141
2.66666667,48.6412671,52.9217558,56.72161,62.5586595
2.70833333,49.6385537,54.7164359,57.6229238,64.5153331
2.75,51.7323259,55.3109447,59.9416302,66.3091098
2.79166667,52.7691794,57.88137,61.6545079,68.413583
2.83333333,53.7843144,58.3646418,63.4380184,70.5684219
2.875,54.780144,60.175747,64.426189,72.5212474
2.91666667,56.3180029,60.6213937,66.5999112,75.1370067
2.95833333,57.8599338,60.6796596,67.239585,76.6625671
3,57.6184418,63.1327711,69.260413,78.1545842
3.04166667,59.3239964,63.3550041,70.047003,79.2342319
3.08333333,58.6227289,64.1060438,71.1427443,80.150966
3.125,58.4918217,64.3015804,71.4971962,81.9044416
3.16666667,58.1639874,64.9270186,71.7750712,81.6140331
3.20833333,57.7159904,64.7331742,73.3780628,83.0708088
3.25,58.0980775,64.3408041,73.3058427,83.1058665
3.29166667,57.5351561,64.0581743,73.5860357,83.8760755
3.33333333,56.1151655,62.9384207,73.1219138,84.4054082
3.375,55.512205,62.8074067,72.6372474,83.7496498
3.41666667,52.9592537,61.8151477,71.9005655,83.2689821
3.45833333,52.9209136,60.915838,72.0276152,83.1579859
3.5,51.4043352,59.4328338,70.5953664,81.7395197
3.54166667,49.5760004,58.8257987,69.989166,81.6000546
3.58333333,48.050305,57.7524555,68.9646992,80.3277613
3.625,46.7987393,56.0492969,67.770295,80.037422
3.66666667,45.3503343,54.828864,65.9430842,76.8806763
3.70833333,43.192664,54.4189948,64.866257,76.3284744
3.75,41.8589272,52.5010233,63.301309,75.6714488
3.79166667,41.0543656,50.8125354,62.7047425,72.7843452
3.83333333,39.2416545,50.6686508,60.8524427,71.6719983
3.875,37.4400127,48.3968837,59.7175143,70.3941608
3.91666667,36.8912764,47.5238527,58.8487334,68.0455473
3.95833333,34.9925677,46.6401055,57.5560979,67.4133787
4,34.6008153,45.2113777,55.9303183,65.60683
4.04166667,33.5681105,43.9331057,54.8344367,63.6652204
4.08333333,32.1568179,43.9473804,54.3268957,62.5370221
4.125,31.5863295,42.9052422,53.0465021,61.4036386
4.16666667,31.077947,41.8409132,52.0989837,59.5264654
4.20833333,29.5010251,41.8175104,50.8552461,58.400156
4.25,29.1643937,41.3899684,50.2409569,56.9306446
4.29166667,29.2028227,39.5668419,49.8801486,55.4519468
4.33333333,28.9630623,39.3863042,48.3675271,54.0102109
4.375,28.9934488,39.1611519,46.9823781,53.7769002
4.41666667,28.2741124,38.3075604,46.8476148,52.6345846
4.45833333,28.4181278,37.720418,46.3030006,51.340089
4.5,27.6338039,38.7689818,44.7428765,50.5144541
4.54166667,27.7905629,37.1262982,44.8141327,49.0662677
4.58333333,26.9887446,36.4240246,42.9051805,48.3211009
4.625,25.9849877,36.2244069,42.7251539,47.1970086
4.66666667,26.1382541,35.7261591,42.0841108,46.9343528
4.70833333,25.307151,34.9947049,41.1692278,45.2116285
4.75,26.0474601,34.6914328,39.5948991,45.1199289
4.79166667,25.1891855,32.7452334,38.5838713,44.1649988
4.83333333,24.9072165,33.1557918,38.7153471,43.7028827
4.875,24.4436057,31.9371576,37.1853077,43.4883357
4.91666667,24.3618608,31.6322981,36.2293353,42.5747634
4.95833333,23.3699189,30.6052239,36.0707914,41.23717
5,23.649664,30.4367075,35.3742947,39.9899622
5.04166667,23.3455678,29.5613831,34.8397405,39.5738635
5.08333333,23.0077986,29.197672,33.6485382,38.8257921
5.125,22.8512349,28.0914371,32.656579,37.5277395
5.16666667,21.6116121,27.7820591,32.2047465,37.5241266
5.20833333,22.5891353,26.3584881,32.738447,36.6704695
5.25,21.540962,26.5899754,31.8528144,35.6912828
5.29166667,21.6014443,26.8644591,31.5071777,36.1680548
5.33333333,21.1488672,25.0632593,29.9387389,36.5359231
5.375,20.9250152,25.6348535,29.7988865,35.5080999
5.41666667,20.812439,24.9953025,29.4610344,35.7877776
5.45833333,20.8701295,25.5362246,29.7450297,34.2028793
5.5,20.6051737,24.1321519,29.2318695,35.6614271
5.54166667,21.1552276,24.2935306,29.6554937,35.2391079
5.58333333,20.6942258,24.3896389,30.1090052,35.8338122
5.625,21.1152585,24.9462636,28.7851079,35.47016
5.66666667,20.9370577,24.4744659,29.4768339,34.9148235
5.70833333,21.7514492,25.2812115,30.3701004,36.0682353
5.75,20.1474778,24.9082329,30.357,36.4478973
5.79166667,22.6152412,25.0979273,30.053137,37.1169661
5.83333333,21.1740706,26.0083198,31.2265398,36.1898142
5.875,21.6876768,25.9925359,31.9793494,37.613089
5.91666667,22.401115,26.4265029,32.5518785,38.0768146
5.95833333,22.8809679,26.6852439,33.493206,38.8209432
6,22.5826727,27.9472002,34.1227168,39.0098059
6.04166667,22.6334401,28.4009908,34.8440188,39.0933559
6.08333333,22.9509904,28.8010195,33.7592722,40.5692324
6.125,24.2337035,28.9266353,35.220287,40.9679757
6.16666667,24.4893524,29.1944465,35.8148309,40.5568194
6.20833333,24.7952074,29.9525371,35.9914785,41.7862756
6.25,24.7549815,30.8163458,37.367796,42.0139287
6.29166667,24.7656972,31.0615443,37.7773767,43.2772347
6.33333333,25.6558996,32.4947003,37.7907478,43.3745304
6.375,26.497979,32.3026964,38.7210992,43.9404501
6.41666667,26.7606051,32.980024,38.8045546,44.2579685
6.45833333,27.7884604,34.3628155,39.4129382,44.860395
6.5,28.4479604,34.0513843,40.4845295,45.8162615
6.54166667,29.7652626,34.9895846,40.6787445,47.7074215
6.58333333,30.5369709,36.2612844,41.8235606,46.431801
6.625,31.063095,36.6517399,42.5826237,47.8791182
6.66666667,32.9650669,38.5253206,43.9786676,48.9255717
6.70833333,32.5725843,39.8219801,44.8035165,50.0674949
6.75,36.2250857,41.345543,46.5395808,50.7492321
6.79166667,36.1843836,42.0895847,47.7386916,52.9865774
6.83333333,38.6167896,43.5354641,48.8689139,54.2373783
6.875,39.6491212,45.951855,50.4094056,55.7642525
6.91666667,41.4928781,47.1894216,52.1795853,56.8011734
6.95833333,42.9936061,47.9320528,53.7297288,59.1422256
7,43.7907989,50.091422,54.2937158,60.6753555
7.04166667,44.4342156,50.5367955,55.5421098,62.5606941
7.08333333,46.1497401,51.1575808,56.0292071,63.2954621
7.125,46.2443998,51.9697901,58.6575841,64.9408862
7.16666667,46.617405,53.082964,58.429189,66.9664975
7.20833333,46.4629326,53.2259604,59.2066171,67.2813186
7.25,45.9489991,53.5194541,59.1806179,68.3467291
7.29166667,45.4931216,52.0296994,59.3192615,69.0080289
7.33333333,45.0882098,51.6014987,59.18573,69.613942
7.375,43.1058284,50.5632132,58.81834,67.9603339
7.41666667,42.0035271,49.2909744,57.875223,68.9945817
7.45833333,40.1124231,48.2141903,57.2482188,67.7835515
7.5,39.0482482,46.599922,55.6991366,67.0374832
7.54166667,36.9415846,44.8740304,54.7116507,65.3597588
7.58333333,35.6254386,43.2076388,54.7092609,65.2303394
7.625,33.5495307,42.3212014,51.1618347,63.4189784
7.66666667,32.186838,41.1689255,49.4871269,62.3863035
7.70833333,31.8597205,39.3087801,49.5227259,61.8316648
7.75,30.070448,38.2939666,48.3137027,59.9995912
7.79166667,29.2766375,37.4792464,48.0427401,58.6099096
7.83333333,27.00102,36.3949133,46.9488225,57.537743
7.875,26.7641609,34.9395725,45.8076043,57.1633114
7.91666667,26.6016826,34.7460509,44.6548088,55.9876552
7.95833333,26.3512715,33.9359448,44.8607415,55.2971702
8,26.4367427,34.6754673,43.6942124,54.1708416
8.04166667,25.8146145,33.0803297,43.9125916,53.680569
8.08333333,25.305484,34.3501172,44.6295176,54.009458
8.125,25.1585309,33.0009033,44.8539635,53.5315661
8.16666667,25.703801,33.3995732,43.1502543,52.8621493
8.20833333,24.7297947,33.4237381,43.9755882,51.9612638
8.25,25.0093795,34.3216046,44.3376254,53.1840373
8.29166667,23.1708423,33.8871987,44.0715626,52.989667
8.33333333,25.0842465,34.6840996,44.0195287,52.3285138
8.375,24.1933908,35.0066795,44.8769046,51.5059487
8.41666667,25.1690415,33.4170116,43.8044331,51.532996
8.45833333,24.9445342,33.5076089,43.300498,50.8435258
8.5,23.9213635,34.5356074,43.6810284,50.776407
8.54166667,23.2789479,34.0035617,42.8455332,50.1644693
8.58333333,23.9708919,34.0742513,43.306634,49.2940417
8.625,23.6193972,32.903135,42.7218569,49.6217775
8.66666667,23.4481139,33.6493899,42.1554721,47.9021203
8.70833333,23.4382323,33.3747006,41.9554749,47.0451342
8.75,23.6624034,32.3009,41.4751987,47.8253964
8.79166667,22.2688796,33.288804,40.9626875,45.7093677
8.83333333,22.4934722,32.2426181,40.0586453,45.9681919
8.875,22.3842439,31.5776075,40.0296663,44.3579065
8.91666667,21.2757763,30.8427559,39.0756778,42.9733301
8.95833333,21.8448082,31.5291771,38.2292711,42.1819387
9,21.9461539,30.7923091,36.78685,40.9971934
9.04166667,20.8192551,30.0289968,37.3905946,39.8785612
9.08333333,21.6914775,30.485383,35.6732639,40.0964428
9.125,21.0940138,29.5808474,35.2828127,37.9108193
9.16666667,21.0200143,27.8367258,33.7490609,38.2712555
9.20833333,20.6239386,29.0730197,33.6603582,36.8589214
9.25,21.1707246,28.9278585,33.0036927,37.1257063
9.29166667,20.9891366,27.8673111,32.1973097,36.3032813
9.33333333,21.3557209,28.0068975,31.3354927,35.5234925
9.375,21.0706267,27.2879222,31.3358159,34.8865736
9.41666667,21.2472434,28.1829945,31.4689282,34.5526831
9.45833333,21.181198,27.6173075,31.3505105,34.8439897
9.5,21.3899278,26.8073482,30.2656053,34.4372252
9.54166667,22.5475786,26.814053,30.205361,34.5180354
9.58333333,22.312792,26.7383522,29.6767502,34.4999752
9.625,22.3298326,27.5525332,30.6660447,34.5758013
9.66666667,22.4892113,27.0595049,29.3188241,34.4416807
9.70833333,23.1041481,26.9309579,30.7195525,35.0263503
9.75,22.9310044,26.4657405,29.9111847,35.4037594
9.79166667,24.0510212,27.3365177,29.6414114,35.5498339
9.83333333,23.6994417,26.6757731,31.1425293,36.5392773
9.875,24.2286668,27.4701331,30.5948262,37.1349855
9.91666667,24.5239832,28.7453262,31.2234509,36.8045865
9.95833333,25.038369,27.8808808,32.3711805,37.05054
10,24.1367719,28.5218087,32.0811728,37.5801382
""",
"""Time,S01,S02,S03,S04
0,21.0688998,24.1008666,26.6318274,28.248325
0.0416666667,21.2790834,24.1692808,26.6065986,28.4066384
0.0833333333,22.0366718,24.3014557,26.9234074,28.4497475
0.125,21.6542251,24.8172199,26.8950417,28.7297639
0.166666667,22.4125057,24.7700427,27.161543,28.8055259
0.208333333,22.2729281,25.2021041,27.3106985,28.5001495
0.25,22.7367334,25.3489843,27.3552866,28.9633711
0.291666667,22.9575128,25.7387221,27.3163188,28.8459485
0.333333333,23.0535944,25.7850532,27.2259216,29.2560597
0.375,23.417131,25.722843,27.5133398,29.1417019
0.416666667,23.4513508,26.0272097,27.4595671,29.1089625
0.458333333,23.7825037,25.9762854,27.6245676,29.3224102
0.5,24.0479906,26.290451,27.5270855,29.3503157
0.541666667,24.0973745,26.5746507,27.9381844,29.6909521
0.583333333,24.4649229,26.3442925,28.0491512,29.6615468
0.625,24.4915726,26.6559888,28.0448546,29.9089202
0.666666667,24.9635749,26.8032205,28.4215024,29.595777
0.708333333,24.9967455,26.728722,28.4876512,30.1271991
0.75,25.1448381,27.0875102,28.2676897,30.0147461
0.791666667,25.4590737,26.9482134,28.8247704,30.1819187
0.833333333,25.3172914,27.3017194,28.5724914,30.0516136
0.875,25.5925578,27.1934973,28.7218962,30.314987
0.916666667,25.876335,27.4550025,28.5960758,30.4211852
0.958333333,26.1031785,27.1621611,28.7593092,30.5740373
1,25.9640622,27.3048823,29.0548658,30.6733658
1.04166667,26.055808,27.7925649,29.1136693,30.5376642
1.08333333,26.3867702,27.4290512,29.1010714,30.8044331
1.125,26.2813988,27.6623817,29.203629,31.2066633
1.16666667,26.4648343,27.6823687,29.3159932,31.6507079
1.20833333,26.6432823,27.8079169,29.3036465,31.4976072
1.25,26.8652479,27.8809857,29.7673534,31.844088
1.29166667,26.6838114,28.1163244,29.8520532,31.7107093
1.33333333,27.0008048,28.4093647,29.952099,31.9414297
1.375,27.0478117,28.2712647,30.3416934,32.1739877
1.41666667,27.1861077,28.6154001,30.3824893,32.1200082
1.45833333,26.8854667,28.7522038,30.7080508,32.3969178
1.5,27.4665472,29.0955513,31.0459276,32.55633
1.54166667,27.4806766,29.3943895,30.6709815,32.7543273
1.58333333,27.6873008,29.4627829,31.3230623,32.8821155
1.625,27.7675493,29.6362966,31.5814727,32.8977027
1.66666667,27.9589448,29.7418576,31.4220402,32.9338267
1.70833333,28.1286441,29.7948746,31.6818709,33.2000468
1.75,27.9976679,29.9319142,32.0484783,33.1829244
1.79166667,28.3456716,29.8655354,32.2535593,33.711296
1.83333333,28.5024029,30.1997249,32.3346102,33.7180672
1.875,28.6558703,30.2136831,32.4588121,33.5472913
1.91666667,28.7595839,30.6000808,32.7140569,34.2649857
1.95833333,29.0576526,30.7994496,32.5277198,34.3844458
2,29.1769693,30.9763986,32.8210579,34.4419332
2.04166667,29.1321974,31.3108832,33.2256444,34.4565658
2.08333333,29.4700999,31.2786774,32.8066245,34.6653963
2.125,29.5739453,31.6597031,33.3686393,34.6961116
2.16666667,29.765884,31.6076179,33.3483459,34.8745893
2.20833333,30.1843179,31.8005043,33.5245678,35.1828585
2.25,30.0377688,32.2982048,33.6626868,35.4347604
2.29166667,30.3522813,32.5781623,33.9524003,35.5980583
2.33333333,30.4768117,32.3157646,34.186662,35.8189668
2.375,31.077093,32.8262503,34.3058463,36.0379165
2.41666667,30.8318165,32.7630721,34.2366723,36.1698664
2.45833333,31.1555876,32.8631511,34.6690753,36.2237502
2.5,31.4883603,33.288726,34.4460571,36.8723754
2.54166667,31.1691441,33.15952,34.8329438,36.5682253
2.58333333,31.7706688,33.3532381,35.0035199,37.1405012
2.625,32.0668081,33.5647167,35.2156127,37.5342433
2.66666667,32.2127062,33.7763796,35.5316699,37.8918563
2.70833333,32.2352989,33.8105292,35.5734561,38.1140187
2.75,32.3733519,34.0986794,35.8243335,38.3418334
2.79166667,32.5433404,34.009106,36.2865018,38.6577566
2.83333333,32.6844413,34.6078627,36.1796485,38.8797188
2.875,32.7678517,34.5414497,36.7672795,39.2823074
2.91666667,33.1281177,35.0627995,36.7288772,39.6223851
2.95833333,33.3623972,35.2736978,37.2161999,40.231191
3,33.5847355,35.3367285,37.4912593,40.3804194
3.04166667,33.9315164,35.687274,37.7856101,40.6472064
3.08333333,33.6247599,35.6754108,37.8572572,41.0836371
3.125,34.0864923,35.9583126,38.361572,41.4674227
3.16666667,34.1313335,36.207224,38.3402406,41.651292
3.20833333,34.0042211,36.0551268,38.4700882,42.1323536
3.25,33.9497179,36.2771441,39.0560461,42.2505675
3.29166667,34.3350616,36.1379746,39.1195339,42.3486639
3.33333333,34.0977919,36.2334904,39.3891676,42.4877008
3.375,34.0359402,36.2859916,39.3422492,42.7498177
3.41666667,34.2543197,36.4138408,39.7101938,43.112756
3.45833333,34.3231788,36.579682,39.259878,43.2566924
3.5,33.6995242,36.3784695,39.9913784,42.9058198
3.54166667,33.7900718,36.423021,39.7147148,43.3114222
3.58333333,34.0559496,36.5639028,39.4550325,43.1654781
3.625,33.5532163,36.3828343,39.8894567,43.1998352
3.66666667,33.3745532,36.462283,39.8023631,43.175383
3.70833333,33.8373579,36.6493453,40.1568576,43.2201401
3.75,33.6441833,36.7948454,40.2053503,43.1891861
3.79166667,33.711776,36.7085305,40.2214308,43.078686
3.83333333,33.8354623,36.6097187,40.2521964,43.1515028
3.875,33.6491381,36.7838975,40.2005304,43.1746971
3.91666667,33.586812,36.8795878,39.9750266,43.1011152
3.95833333,33.828713,36.8800581,40.0701086,42.7852842
4,33.590452,37.1289631,40.6191722,42.8207097
4.04166667,33.8613298,37.1924877,40.4283084,42.6303858
4.08333333,33.9517594,37.1043897,40.6716212,42.88249
4.125,33.9451737,37.3625683,40.0827366,42.7792454
4.16666667,33.9318475,37.0230517,40.3130615,42.8289899
4.20833333,34.1423462,37.4895142,40.3452643,42.3343739
4.25,33.8414226,37.5113769,40.5417723,42.4778036
4.29166667,34.5864665,37.784993,40.6564112,42.2005215
4.33333333,34.4169204,37.6739442,40.3171674,42.1341095
4.375,34.7520712,38.0318985,40.4440208,42.1549366
4.41666667,34.8138657,37.8395328,40.5078869,41.7611238
4.45833333,35.0041069,37.9998296,40.3095729,41.902984
4.5,34.8674911,38.3501462,40.2837851,41.92754
4.54166667,34.9082725,38.0839577,40.1469934,41.9564685
4.58333333,35.257459,38.1559927,40.267212,41.5166537
4.625,35.1028111,38.2815368,39.8459406,41.6866345
4.66666667,35.6489508,38.2939588,39.9315274,41.3863071
4.70833333,35.3797684,38.2108437,39.9622,41.7384447
4.75,35.7596943,38.2259223,40.0823165,41.3851809
4.79166667,35.7804606,38.221722,39.8769211,41.229673
4.83333333,35.9473905,38.5458498,39.5965553,41.2634807
4.875,35.9312816,38.0436983,40.0023572,41.4528124
4.91666667,36.1235135,38.1095736,39.6400029,40.8590891
4.95833333,36.2132549,38.1547603,39.7976749,40.9499578
5,36.1135175,38.5828177,39.4721709,40.8126856
5.04166667,35.7883677,38.3212558,39.561885,41.173827
5.08333333,36.1089244,38.3327085,39.6211987,41.0753239
5.125,36.4278711,38.036957,39.4350071,40.8328076
5.16666667,36.4112823,37.9702815,39.3992525,41.2650409
5.20833333,36.5413722,37.7874469,39.1124187,40.8594046
5.25,36.347254,38.1596369,39.0848257,40.7583453
5.29166667,36.3726416,37.9962806,38.9622849,41.0913434
5.33333333,36.4070629,37.7566909,39.228478,41.0530296
5.375,36.4579367,37.7221327,39.2819088,41.0076104
5.41666667,36.2593467,37.681684,39.2657452,41.1166163
5.45833333,36.4624145,37.904183,39.4175038,41.2681893
5.5,36.494943,37.9310998,39.3267847,41.1551358
5.54166667,36.362486,37.6635819,39.5737403,41.0671678
5.58333333,36.2399767,37.7310904,39.6859883,41.3378035
5.625,36.5573236,37.6049702,39.3659477,41.5072839
5.66666667,36.3506861,37.6707913,39.650093,41.4583063
5.70833333,36.55209,37.6046714,39.4528762,41.3759013
5.75,36.568624,37.8793264,39.6272694,41.6019824
5.79166667,36.4925003,37.8463407,39.734971,41.955964
5.83333333,36.2882593,37.964052,39.8056573,41.9571861
5.875,36.3363993,37.7432484,39.8081573,42.0014958
5.91666667,36.3236269,38.0488379,40.0878981,41.8030503
5.95833333,36.674915,37.8297767,39.7192157,42.2484221
6,36.6774192,38.0708341,40.3263641,41.9998075
6.04166667,36.5732178,37.9992441,40.2685603,42.1162486
6.08333333,36.5064843,38.2785595,40.1276941,42.4846639
6.125,36.5839136,38.3157144,40.4550218,42.2440095
6.16666667,36.701686,38.4916717,40.4967278,42.4241816
6.20833333,36.6381477,38.465671,40.9074996,42.4907127
6.25,36.7754709,38.4959642,40.8106281,42.8125941
6.29166667,36.6861625,38.9035324,40.4163221,42.7600944
6.33333333,36.6365162,38.8574499,40.7071795,42.6370866
6.375,36.8356348,38.7290023,40.9203462,42.9748632
6.41666667,36.6155091,38.7618691,41.1134392,42.7734735
6.45833333,36.6744618,38.9223023,41.1872998,43.2893115
6.5,36.5362041,38.7676072,40.9204113,42.6970677
6.54166667,36.5617928,38.7786871,41.1581717,42.985349
6.58333333,36.4526823,39.0809031,40.7834203,42.8522791
6.625,36.6657997,38.8795634,41.1279967,42.9955891
6.66666667,36.2859844,38.7874883,41.1511939,43.0628062
6.70833333,36.6459446,38.6299281,40.7333984,43.2987181
6.75,36.2544385,38.5633455,40.6961767,43.0234374
6.79166667,35.8794272,38.2763948,40.3938779,42.9677347
6.83333333,35.7899105,38.445984,40.3410849,42.8416504
6.875,35.58672,38.2705515,40.2222733,42.7298578
6.91666667,35.5551249,37.9920358,40.111941,42.7177057
6.95833333,35.5261487,37.8279992,39.9516521,42.741872
7,34.9231811,37.3130487,39.5657577,42.6928911
7.04166667,35.0296033,37.4765649,39.6997863,42.2587892
7.08333333,34.7388329,37.4429307,39.3044558,42.0870799
7.125,34.6101106,36.9083412,39.3262681,42.0526224
7.16666667,34.087876,36.752043,39.0517196,42.0270041
7.20833333,34.4331613,36.6397383,39.3289246,42.0385699
7.25,34.5369569,36.3523313,39.1232262,41.7798153
7.29166667,34.4038493,36.2188018,39.0490165,41.9472602
7.33333333,34.6737669,36.804163,38.8700073,41.8237283
7.375,34.4156621,36.3892187,38.7877306,41.8843627
7.41666667,35.0001892,36.4739139,38.8499228,42.0047822
7.45833333,34.8312722,36.7705998,39.1218239,42.2713126
7.5,35.2299402,36.6403299,39.0283974,42.6801796
7.54166667,35.3046572,37.2632,39.8359044,42.7595802
7.58333333,35.2271363,37.1672768,39.5925625,42.6775131
7.625,35.8142466,37.7681816,40.088707,43.3608966
7.66666667,35.7842238,37.9931968,40.3308488,43.5970649
7.70833333,36.1049889,38.045582,40.8229341,44.1241823
7.75,36.3944628,38.64466,41.1318342,44.1460667
7.79166667,36.7826274,38.8669083,41.4141968,44.6786069
7.83333333,37.0506725,38.9508258,41.8784596,44.9135011
7.875,37.2720013,39.319774,41.9241151,45.1210515
7.91666667,37.3406549,39.5360628,42.6391933,45.6620121
7.95833333,37.3006606,39.8866383,42.6089213,45.9033967
8,37.5841545,40.0276467,43.1181534,46.2602425
8.04166667,37.7571917,40.4150487,43.0326358,46.1997947
8.08333333,37.852528,40.2722124,43.4287212,46.5613181
8.125,38.0066839,40.406937,43.9516744,46.5776685
8.16666667,37.9107191,40.3421958,44.0471607,46.7131192
8.20833333,37.8144838,40.7748751,44.1452495,47.231634
8.25,37.9383083,40.7734167,43.8520185,47.0148458
8.29166667,38.0573093,40.8501346,44.0584249,47.283085
8.33333333,38.302355,41.1034797,44.425523,47.07989
8.375,38.0621308,41.4097794,44.4937128,47.0827321
8.41666667,38.3047215,41.4908108,44.4452723,46.7403056
8.45833333,38.2364612,41.2461137,44.5721101,46.9434841
8.5,38.5728787,41.558628,44.6844015,46.4227254
8.54166667,38.4545063,41.3725521,44.3694747,46.7349888
8.58333333,38.430235,41.8400625,44.5852184,46.2338702
8.625,38.8683646,41.5697931,44.4897735,46.2973685
8.66666667,38.474317,41.6519583,44.4577261,46.4363197
8.70833333,38.6658329,41.7846951,44.6825996,46.2876915
8.75,38.3044497,41.74973,44.0821171,45.6601715
8.79166667,38.416732,42.1557337,44.3428569,45.933823
8.83333333,38.7192951,41.7133935,44.0093681,45.629418
8.875,38.8423225,41.8989503,44.0441018,45.6553666
8.91666667,38.9931184,41.787373,43.9153159,45.0721751
8.95833333,38.8463701,41.8816639,43.8705001,44.9092294
9,39.0574851,41.8430567,43.936189,45.1570002
9.04166667,39.3163774,41.8632032,43.5164755,44.863254
9.08333333,38.9806495,41.8356654,43.5759796,44.5894989
9.125,39.0432739,41.7889282,43.3097618,44.645232
9.16666667,39.1919815,41.4913499,43.4213323,44.2486428
9.20833333,39.2570717,41.4374873,42.9957225,44.624215
9.25,39.4376856,41.6070935,43.3218374,44.1475511
9.29166667,39.3399153,41.7474759,42.8251526,44.0202422
9.33333333,39.7573106,41.4711771,42.939828,44.1484526
9.375,39.6062474,41.3654478,42.8395238,44.0181974
9.41666667,39.7277162,41.5697451,42.6740716,43.8402165
9.45833333,39.664645,41.2864272,42.5314464,43.7435873
9.5,39.4758027,41.2832581,42.4430048,43.9545943
9.54166667,39.3961588,41.2013125,42.4613498,43.8095697
9.58333333,39.6382526,41.1744393,42.3253309,43.8646335
9.625,39.5721638,41.3839709,42.2574425,43.4011392
9.66666667,39.595096,40.9848331,42.5093776,43.8473898
9.70833333,39.605935,41.1078979,42.0391878,44.1560983
9.75,39.4860318,40.9905854,42.2662993,43.6081831
9.79166667,39.6817658,40.9569371,42.01229,43.9749612
9.83333333,39.6368824,40.7451046,41.9431995,44.0340753
9.875,39.4868649,40.9040227,41.9706137,43.9370623
9.91666667,39.6861699,40.8118048,42.2592367,44.2574341
9.95833333,39.1401848,40.3904823,41.8983458,44.205751
10,39.7094876,40.9727977,42.2857059,44.3147183
"""]
if __name__ == "__main__":
    main()
