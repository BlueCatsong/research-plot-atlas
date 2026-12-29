"""动态排名与原始读数  /  Rank traces and measured values   ·   rank_trace
各时刻按数值从大到小排序，附同时间轴的信号读数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_rank_trace.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
  02  双峰载荷   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
  03  缓变温升   /   duo   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
  04  周期振动   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
  05  阻尼振荡   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
  06  短时脉冲   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
参考入口  https://github.com/davidsjoberg/ggbump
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
        "h": ["Time", "S01", "S02", "S03", "S04", "S05"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "fusion",
        "rows": 10,
        "cols": 6,
        "seed": 1633681414,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04", "S05", "S06"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "tide",
        "rows": 13,
        "cols": 7,
        "seed": 2020168124,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "duo",
        "rows": 15,
        "cols": 5,
        "seed": 258892074,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": ["Time", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "tide",
        "rows": 12,
        "cols": 9,
        "seed": 285930633,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": ["Time", "S01", "S02", "S03", "S04", "S05"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "tide",
        "rows": 9,
        "cols": 6,
        "seed": 1712178207,
    },
    {
        "name": "短时脉冲",
        "x": "Time (s)",
        "y": "Current (A)",
        "h": ["Time", "S01", "S02", "S03"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。",
        "palette": "tide",
        "rows": 16,
        "cols": 4,
        "seed": 2131006885,
    },
]
KEY = "rank_trace"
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
    figsize=(9.75, 5.8),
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
        m = Y.shape[1]
        rank = KEY == "rank_trace"
        a.set_position([0.113, 0.465, 0.841, 0.374])
        b = f.add_axes([0.113, 0.137, 0.841, 0.279])
        if rank:
            Z = 1 + np.argsort(np.argsort(-Y, axis=1, kind="stable"), axis=1, kind="stable")
            a.set(yticks=range(1, m + 1), ylim=(m + 0.4, 0.6))
            a.set_ylabel("Rank (1 = highest)")
            b.set_ylabel(yl)
            U = Y
            o["marks"] = len(x)
        else:
            Z = Y
            U = np.vstack([np.zeros((1, m)), np.diff(Y, axis=0)])
            b.axhline(0, lw=0.91, c="#545f6a")
            a.set_ylabel(yl)
            b.set_ylabel("Change")
        handles = []
        for i, v in enumerate(Z.T):
            if rank:
                handles.append(trace(a, x, v, i, h[i + 1], True, lw=1.65, ms=5.25))
                trace(b, x, U[:, i], i, None, True, lw=1.46, ms=4.1)
            else:
                xx, yy = stepCoords(x, v)
                handles.append(trace(a, xx, yy, i, h[i + 1], False))
                changes = np.flatnonzero(U[:, i])
                a.scatter(x[changes], v[changes], fc="white", ec=P[i], lw=1.45, s=30, zorder=4)
                gap = 0.55 * min(np.diff(x)) / m
                pts = x[changes] + (i - (m - 1) / 2) * gap
                b.bar(pts, U[changes, i], width=gap * 0.918, ec=P[i], fc=tint(P[i], 0.22), lw=0.88)
        for ax in (a, b):
            ax.set_xlim(spanPad(x, 0.046))
            ax.grid(axis="y", lw=0.51)
        a.tick_params(axis="x", labelbottom=False)
        b.set_xlabel(xl)
        doubleLegend(a, handles, h[1:], min(m, 5))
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


def stepCoords(x, y):
    return np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def doubleLegend(ax, handles, labels, k=3):
    return ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.018),
        borderaxespad=0,
        ncol=k,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.2,
        fontsize=9.7,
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
SAMPLES = ["""Time,S01,S02,S03,S04,S05
0,11.9659077,15.9827217,9.44485123,9.89214975,18.237339
1.11111111,12.5297193,7.3137213,1.29598556,9.50483932,17.6288029
2.22222222,10.2622644,2.39882677,4.30575144,16.5621635,19.497519
3.33333333,24.2277372,21.7409675,35.1690107,47.2129287,48.6864308
4.44444444,17.8312877,23.7109808,38.9959284,39.9559998,34.4507994
5.55555556,14.8344873,26.5885629,35.1095902,28.9044055,26.5536705
6.66666667,19.3190479,33.5356505,32.7161151,24.4400321,28.6195741
7.77777778,29.4892698,38.5555464,31.1571929,30.3821895,42.8611426
8.88888889,30.6136223,29.9993417,21.3868465,29.0666862,38.8022261
10,31.0329599,21.1341296,18.7274912,32.1244667,36.5856883
""",
"""Time,S01,S02,S03,S04,S05,S06
0,32.8504646,42.0879146,34.1085409,25.99403,32.4352326,43.8385677
0.833333333,37.4721434,35.7682953,22.7010531,20.0814826,33.3705397,45.7498604
1.66666667,29.9018086,20.5334779,10.8343267,19.0950744,37.1133466,43.8774284
2.5,45.1927824,33.7830152,31.3675715,47.7657168,62.1649513,62.8087562
3.33333333,51.4350513,44.8900818,56.1080508,78.3337639,89.2237221,88.9240569
4.16666667,19.6340185,23.0068783,45.2514432,63.6495249,64.4775343,58.6042358
5,8.88191704,20.9970596,42.0079709,49.1254875,38.3991067,32.3649259
5.83333333,8.59122758,26.6228648,42.9660562,38.8838638,27.78344,28.073669
6.66666667,26.6347161,47.582226,54.7854891,42.0077681,34.8249587,43.1284259
7.5,41.2519424,60.0078364,57.0943877,43.7533923,48.2326993,65.5303286
8.33333333,34.8145713,44.9726447,34.8423299,27.7947306,40.7923816,58.3732802
9.16666667,36.4819296,33.4835875,18.8781609,20.096892,37.7156499,48.298956
10,40.2537103,25.0053731,12.5647158,25.1579636,44.3857658,47.4338896
""",
"""Time,S01,S02,S03,S04
0,24.5345534,25.9965692,21.750674,27.5495171
0.714285714,29.1739363,25.7277777,23.9700876,30.9003843
1.42857143,30.6364586,25.0002061,27.7551965,34.3272795
2.14285714,31.9693418,26.5352225,33.3328612,37.6376633
2.85714286,33.2991441,29.4708722,38.8284707,41.3397178
3.57142857,31.7676373,32.6112842,44.0560985,43.991175
4.28571429,30.4717638,36.2161293,45.2895962,41.6441971
5,31.376176,39.9178277,43.1659572,38.5509908
5.71428571,32.2599398,41.9290194,41.1470823,38.6739987
6.42857143,33.987575,43.9468271,39.7187189,40.3177212
7.14285714,34.0826426,42.1088499,35.9082805,40.8446519
7.85714286,38.9787007,42.6444338,37.2930424,45.9163878
8.57142857,42.5660631,42.2518185,40.1541163,49.2300544
9.28571429,44.5435749,39.5748204,40.4054272,47.4472846
10,44.088224,36.5595666,41.9196264,47.4704775
""",
"""Time,S01,S02,S03,S04,S05,S06,S07,S08
0,0.823160433,1.11413221,1.16861308,0.962458678,0.824267024,0.914500215,1.18933211,1.47401581
0.909090909,0.897433857,0.874933712,0.550605409,0.275849457,0.17700268,0.408802447,0.701115617,0.826276023
1.81818182,0.125296441,-0.0280717085,-0.323191612,-0.38162827,-0.158364926,0.233073497,0.557884476,0.642423629
2.72727273,0.710234871,0.456352441,0.331559567,0.509043017,0.955966371,1.33268255,1.48838036,1.51277849
3.63636364,0.316777976,0.161676022,0.280367993,0.73102529,1.17626803,1.40676752,1.39172073,1.27344179
4.54545455,-0.463984687,-0.375316662,0.00455810705,0.441915781,0.737559916,0.747703828,0.536990149,0.395755061
5.45454545,-0.0679734015,0.216241258,0.732292205,1.08594849,1.12808906,0.938261543,0.765717757,0.778246269
6.36363636,0.430991948,0.851538133,1.19644065,1.24842772,1.02220694,0.73537792,0.602387704,0.716977277
7.27272727,-0.379634667,0.083538086,0.259018019,0.0935942077,-0.181377621,-0.294120477,-0.116438454,0.273604748
8.18181818,0.98321285,1.34660902,1.34111197,1.0877013,0.966913828,1.13344701,1.53701006,1.92125
9.09090909,0.914681532,0.878459352,0.538257832,0.186703547,0.0995529936,0.381428436,0.659245037,0.79809196
10,0.0585815401,-0.171716215,-0.506276297,-0.562797587,-0.252445543,0.232417482,0.56608998,0.659510473
""",
"""Time,S01,S02,S03,S04,S05
0,3.04391996,3.66563377,2.80378581,2.79872684,4.01928189
1.25,3.1263744,2.28023573,1.58475662,2.85777289,3.94432723
2.5,2.57620765,1.55263743,2.21191313,3.94542456,4.3093874
3.75,0.218522794,0.0863127383,2.11639861,3.18477888,2.67225411
5,0.137129245,1.55344429,3.36597446,2.86755365,2.28587732
6.25,0.568614169,2.69274782,3.46062018,2.61920287,3.0354344
7.5,2.254932,4.03669484,3.3906069,3.27108992,5.20019892
8.75,2.79621136,3.11448151,2.2540109,3.61071444,5.26260769
10,3.07746871,1.87085453,1.81575221,3.99735868,4.84383263
""",
"""Time,S01,S02,S03
0,1.11553851,0.91065183,1.5502342
0.666666667,1.21515657,0.529659786,1.54189837
1.33333333,1.05400001,0.195164038,1.4880938
2,0.999540938,0.447993261,1.72463333
2.66666667,0.845380558,0.674581548,1.77563017
3.33333333,0.577680837,1.35991323,2.5273428
4,0.145329978,1.58184065,1.71618254
4.66666667,0.0351909672,1.71378414,1.24390239
5.33333333,0.0723096132,1.67899187,0.969746151
6,0.0301632381,1.46277256,0.860349075
6.66666667,0.419262043,1.43115739,1.18862711
7.33333333,1.90051711,2.11058599,2.28226107
8,0.930262533,0.860961584,1.9600654
8.66666667,1.14257418,0.678290197,1.98314384
9.33333333,1.36464711,0.333384199,1.65560469
10,1.34224714,0.383717817,1.72737849
"""]
if __name__ == "__main__":
    main()
