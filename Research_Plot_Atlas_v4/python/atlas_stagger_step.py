"""错时阶跃与变化量  /  Staggered steps and increments   ·   stagger_step
阶梯触发时刻及各次指令跳变量
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_stagger_step.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  4 路 · 10 个指令时刻   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  4 路 · 13 个指令时刻   /   thermal   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  4 路 · 15 个指令时刻   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  04  4 路 · 12 个指令时刻   /   bloom   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  05  4 路 · 9 个指令时刻   /   coral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  06  3 路 · 16 个指令时刻   /   wash   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/step_demo.html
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
        "name": "4 路 · 10 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "mineral",
        "rows": 10,
        "cols": 5,
        "seed": 2072788145,
    },
    {
        "name": "4 路 · 13 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "thermal",
        "rows": 13,
        "cols": 5,
        "seed": 1652911371,
    },
    {
        "name": "4 路 · 15 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "fusion",
        "rows": 15,
        "cols": 5,
        "seed": 360865181,
    },
    {
        "name": "4 路 · 12 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "bloom",
        "rows": 12,
        "cols": 5,
        "seed": 199673918,
    },
    {
        "name": "4 路 · 9 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "coral",
        "rows": 9,
        "cols": 5,
        "seed": 2095184040,
    },
    {
        "name": "3 路 · 16 个指令时刻",
        "x": "Time (s)",
        "y": "Command (a.u.)",
        "h": ["Time", "S01", "S02", "S03"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "wash",
        "rows": 16,
        "cols": 4,
        "seed": 1709746450,
    },
]
KEY = "stagger_step"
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
    figsize=(9.4, 5.45),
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
SAMPLES = ["""Time,S01,S02,S03,S04
0,0,4.5,9,13.5
1.11111111,45,4.5,9,13.5
2.22222222,45,50.4,9,13.5
3.33333333,45,50.4,55.8,13.5
4.44444444,45,50.4,55.8,61.2
5.55555556,45,50.4,55.8,61.2
6.66666667,15.75,21.15,55.8,61.2
7.77777778,15.75,21.15,26.55,31.95
8.88888889,15.75,21.15,26.55,31.95
10,15.75,21.15,26.55,31.95
""",
"""Time,S01,S02,S03,S04
0,0,8.2,16.4,24.6
0.833333333,0,8.86763952,17.735279,26.6029186
1.66666667,90.9785798,9.09785798,18.195716,27.2935739
2.5,87.3982187,97.886005,17.4796437,26.2194656
3.33333333,80.281077,89.9148062,99.5485354,24.0843231
4.16666667,74.2901315,83.2049473,92.119763,101.034579
5,73.350503,82.1525634,90.9546238,99.7566841
5.83333333,78.0778132,87.4471508,96.8164884,106.185826
6.66666667,29.8811954,40.1261767,105.864807,116.109788
7.5,31.6612659,42.5165571,53.3718483,64.2271395
8.33333333,31.5011875,42.3015946,53.1020018,63.9024089
9.16666667,29.5058396,39.6221275,49.7384154,59.8547032
10,26.9825254,36.2336769,45.4848285,54.73598
""",
"""Time,S01,S02,S03,S04
0,0,2.7,5.4,8.1
0.714285714,0,2.99400121,5.98800243,8.98200364
1.42857143,27.8334693,2.78334693,5.56669386,8.35004079
2.14285714,24.2962696,27.2118219,4.85925392,7.28888087
2.85714286,25.4000453,28.4480507,31.4960562,7.62001359
3.57142857,29.2501564,32.7601752,36.2701939,39.7802127
4.28571429,29.2378556,32.7463983,36.2549409,39.7634836
5,25.3842573,28.4303682,31.4764791,34.5225899
5.71428571,24.3040946,27.220586,30.1370773,33.0535687
6.42857143,9.74801648,13.0901936,34.5358298,37.8780069
7.14285714,10.4780521,14.0705271,17.6630021,40.7147168
7.85714286,9.44342786,12.6811746,15.9189213,19.1566679
8.57142857,8.42008474,11.3069709,14.1938571,17.0807433
9.28571429,9.16459962,12.3067481,15.4488965,18.5910449
10,10.3990066,13.9643803,17.529754,21.0951277
""",
"""Time,S01,S02,S03,S04
0,0,0.24,0.48,0.72
0.909090909,0,0.250627782,0.501255564,0.751883345
1.81818182,2.20542863,2.47008007,0.441085726,0.66162859
2.72727273,2.64993967,2.96793243,3.28592519,0.794981902
3.63636364,2.13698666,2.39342506,2.64986346,2.90630186
4.54545455,2.63158005,2.94736965,3.26315926,3.57894887
5.45454545,2.23904107,2.507726,2.77641093,3.04509586
6.36363636,0.862085152,2.75867249,3.05424454,3.34981659
7.27272727,0.855902557,1.14935486,1.44280717,1.73625947
8.18181818,0.788800756,1.05924673,1.3296927,1.60013868
9.09090909,0.917832027,1.23251729,1.54720256,1.86188783
10,0.748705878,1.00540504,1.26210419,1.51880335
""",
"""Time,S01,S02,S03,S04
0,0,0.64,1.28,1.92
1.25,5.72491731,0.572491731,1.14498346,1.71747519
2.5,6.01700914,6.73905023,1.20340183,1.80510274
3.75,6.85780264,7.68073896,8.50367527,9.32661159
5,7.04271346,7.88783907,8.73296469,9.5780903
6.25,2.20738853,7.06364329,7.82046222,8.57728114
7.5,1.99654901,2.6810801,3.36561118,4.05014227
8.75,2.13449579,2.86632292,3.59815005,4.32997717
10,2.42359588,3.25454304,4.0854902,4.91643736
""",
"""Time,S01,S02,S03
0,0,0.35,0.7
0.666666667,0,0.342663133,0.685326267
1.33333333,3.64404822,0.364404822,0.728809645
2,3.29055187,3.6854181,0.658110374
2.66666667,3.76717134,4.2192319,4.67129246
3.33333333,3.18489781,3.56708554,3.94927328
4,3.85148392,4.31366199,4.77584006
4.66666667,3.12501693,3.50001897,3.875021
5.33333333,3.88473833,4.35090693,4.81707553
6,3.11960782,3.49396076,3.8683137
6.66666667,1.35173636,1.81518883,4.78900882
7.33333333,1.10930968,1.48964443,1.86997918
8,1.325404,1.77982823,2.23425245
8.66666667,1.14356233,1.53564084,1.92771936
9.33333333,1.28448649,1.72488186,2.16527723
10,1.18964499,1.59752327,2.00540155
"""]
if __name__ == "__main__":
    main()
