"""跟踪误差与局部细节  /  Tracking diagnostics   ·   tracking_board
联排参考轨迹、局部放大、误差时序及误差直方图
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_tracking_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   ember   ·   第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。
  02  双峰载荷   /   balance   ·   第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。
  03  缓变温升   /   fusion   ·   第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。
参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/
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
        "h": ["Time", "Ref", "S02", "S03", "S04", "S05"],
        "note": "第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。",
        "palette": "ember",
        "rows": 241,
        "cols": 6,
        "seed": 1839714364,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "Ref", "S02", "S03", "S04", "S05", "S06"],
        "note": "第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。",
        "palette": "balance",
        "rows": 241,
        "cols": 7,
        "seed": 1957593478,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "Ref", "S02", "S03", "S04"],
        "note": "第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。",
        "palette": "fusion",
        "rows": 241,
        "cols": 5,
        "seed": 61452560,
    },
]
KEY = "tracking_board"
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
    grid=False,
    figsize=(9.05, 6.3),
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
        tracking = KEY == "tracking_board"
        rows = Y.shape[1]
        a = f.add_axes([0.098, 0.584, 0.464, 0.266])
        b = f.add_axes([0.674, 0.584, 0.269, 0.266])
        c = f.add_axes([0.098, 0.117, 0.464, 0.268])
        d = f.add_axes([0.674, 0.117, 0.269, 0.268])
        f.delaxes(f.axes[0])
        lineSet(a, x, Y, h, trace, False, False)
        idx = (
            np.argmax(np.max(abs(Y[:, 1:] - Y[:, [0]]), axis=1)) if tracking else Y[:, 0].argmax()
        )
        span = (x[-1] - x[0]) * 0.065
        loc = x[idx]
        box = windowRange(
            x,
            Y,
            (
                o["zoom"]
                if o["zoom"] is not None
                else [max(x[0], loc - span), min(x[-1], loc + span)]
            ),
            [0.24, 0.39],
        )
        zoomDraw(b, x, Y, box, trace, True)
        u, v, lo, hi = box
        a.add_patch(Rectangle((u, lo), v - u, hi - lo, fc="none", ec=ink, ls="--", lw=1))
        a.set_ylim(withPadding(np.r_[Y.ravel(), lo, hi]))
        for side, top in enumerate([lo, hi]):
            f.add_artist(
                ConnectionPatch(
                    (v, top),
                    (0, side),
                    "data",
                    "axes fraction",
                    axesA=a,
                    axesB=b,
                    color=grey,
                    lw=0.8,
                    ls="--",
                    alpha=0.62,
                )
            )
        b.yaxis.tick_right()
        b.xaxis.set_major_locator(MaxNLocator(4))
        for sp in b.spines.values():
            sp.set_visible(True)
        axes_label(a, xl, yl, "a)  Full response")
        axes_label(b, xl, None, "b)  Detail")
        if tracking:
            R = Y[:, 1:] - Y[:, [0]]
            for i, z in enumerate(R.T):
                trace(c, x, z, i + 1, None, False, lw=1.15)
            c.axhline(0, color=grey, lw=0.75)
            c.set_xlim(x[0], x[-1])
            axes_label(c, xl, "Error", "c)  Relative to " + h[1])
            histSeries(d, R.ravel(), 22, P[0])
            axes_label(d, "Error", "Count", "d)  Pooled residuals")
        else:
            from scipy.integrate import cumulative_trapezoid

            for i, z in enumerate(Y.T):
                trace(c, x, cumulative_trapezoid(z, x, initial=0), i, None, False)
                a.scatter(x[z.argmax()], z.max(), ec="white", fc=[P[i]], s=24, lw=0.4, zorder=5)
            c.set_xlim(x[0], x[-1])
            axes_label(c, xl, "Impulse (N s)", "c)  Accumulated impulse")
            peaks = Y.max(0)
            d.bar(np.arange(1, rows + 1), peaks, color=P[:rows], width=0.63)
            for j, t in enumerate(peaks):
                d.text(j + 1, t + peaks.max() * 0.02, f"{t:.1f}", ha="center", fontsize=8.3)
            tickText(d, h[1:])
            d.set_ylim(0, peaks.max() * 1.23)
            axes_label(d, "Channel", "Force (N)", "d)  Peak force")
        f.legend(
            *a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.002), ncol=6
        )
        # Allow for the two adjacent tick labels at the lower-left corner.
        for axis in f.axes:
            if not hasattr(axis, "_colorbar"):
                axis.tick_params(axis="x", which="major", pad=6.5)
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


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def histSeries(ax, y, bins, c, density=False, alpha=0.78, horizontal=False):
    counts, edges = np.histogram(y, bins=bins, density=density)
    q = (edges[1:] + edges[:-1]) * 0.5
    w = np.diff(edges)
    return (ax.barh if horizontal else ax.bar)(
        q, counts, w, color=c, alpha=alpha, edgecolor="white", lw=0.65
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
SAMPLES = ["""Time,Ref,S02,S03,S04,S05
0,5.93172908,6.57306571,6.90970867,7.50398725,7.5390216
0.0416666667,5.29962003,5.5872705,6.03128146,6.59172989,7.15369625
0.0833333333,5.87012879,6.32986106,6.70411279,7.31509733,7.6249827
0.125,6.06686799,6.42682927,6.83644777,7.61322855,7.7965312
0.166666667,6.18166035,6.4881367,7.12036614,7.49215333,7.90470641
0.208333333,6.36789895,6.75863467,7.21775078,7.44803755,7.81843514
0.25,6.43289321,7.00157513,7.18673981,7.51316607,7.39391245
0.291666667,6.25841666,6.83607809,7.01614823,7.01861813,7.01300794
0.333333333,6.18697012,6.62715857,6.73497926,6.91138977,6.62621573
0.375,6.73630465,7.14039577,7.54372136,7.15433438,6.7839268
0.416666667,6.36782822,6.57597484,7.20775057,6.77933386,6.15404787
0.458333333,6.7783181,7.01843375,7.45705603,7.02355518,6.09821949
0.5,6.54177034,6.81241922,6.67388028,6.63965582,5.77209902
0.541666667,6.14657569,6.70059418,6.58925271,5.95053158,5.04091885
0.583333333,6.66852953,7.16623731,7.290511,6.29707358,5.51690846
0.625,6.6313101,6.76563146,6.95053148,6.41406114,5.17243368
0.666666667,6.35578589,6.39167232,6.7577906,5.53103372,5.08038459
0.708333333,6.4803885,7.02514797,6.56027814,5.65633411,4.90686686
0.75,6.52542824,7.04221154,6.52128099,5.5506842,4.55531643
0.791666667,6.42949726,6.72150012,6.58403956,5.42398877,4.79714328
0.833333333,6.31300444,6.74210808,6.2792919,5.15041027,4.16743916
0.875,6.666259,7.00273784,6.50836659,5.59503046,5.01595573
0.916666667,6.03836778,6.1556619,6.15474038,4.61928664,4.36960801
0.958333333,6.36424574,6.70696808,6.11013307,4.83202086,5.08722434
1,5.79930963,5.95936291,5.59110986,4.38984682,4.86871225
1.04166667,6.12186571,6.27051875,5.76026858,4.58678845,4.98752962
1.08333333,6.40949508,6.74881962,5.91953312,5.30411697,5.59216682
1.125,5.94837436,6.07948021,5.41412701,4.89950473,5.45634917
1.16666667,5.72774295,5.96737306,5.01448384,4.17221573,5.60159222
1.20833333,5.89030802,6.01326483,5.34449343,4.80702174,5.88734519
1.25,5.88463577,6.15379732,5.00415762,4.92441706,6.23797511
1.29166667,5.68512627,6.00300556,4.85013761,4.62746858,6.52935591
1.33333333,5.48161569,5.88674135,4.57375414,4.67985661,6.14007183
1.375,5.02828369,4.98976552,3.84607322,4.14657232,6.18840555
1.41666667,4.67565832,4.78771155,4.07051658,4.21999087,6.09161955
1.45833333,5.7182706,5.62506893,5.03442418,5.36825702,7.16860772
1.5,4.69917884,4.48835482,4.17030656,4.61704018,6.15739903
1.54166667,5.68819046,5.90482154,4.9360256,5.11917485,7.45002527
1.58333333,5.32746415,5.51971795,4.49136128,5.42145765,7.02174803
1.625,5.12609132,5.34288046,4.19275617,5.08796866,6.71461924
1.66666667,5.07159923,5.0070287,4.39341853,5.3807904,6.5406972
1.70833333,4.94490395,4.84063144,4.32472992,5.51448427,6.39709549
1.75,5.22117091,5.35279471,4.30876213,5.81267162,6.46512965
1.79166667,5.23841102,4.77827941,4.36100134,6.15478839,6.39744614
1.83333333,4.97734177,4.48821269,4.03180225,5.7113454,5.61370557
1.875,5.42127552,5.45795068,4.87174231,6.3048795,6.10484877
1.91666667,5.85320309,5.47126508,5.31256294,7.04977774,6.2388933
1.95833333,5.39399769,5.26457163,4.72545799,6.67804457,5.30550191
2,5.6732214,5.49957759,5.11599446,6.8647642,5.19081371
2.04166667,5.8405448,5.77243406,5.25480033,7.29125159,5.43707202
2.08333333,5.50631726,5.23625691,5.18314178,6.7894235,4.6957162
2.125,5.45238473,5.34909199,4.63740996,6.70634843,4.50771399
2.16666667,6.02489713,5.87183908,5.58413454,7.20020724,4.72178811
2.20833333,6.32091574,5.95384921,6.16248466,7.66192151,4.860946
2.25,7.01413089,6.6404656,6.82487665,8.36214873,5.32859851
2.29166667,7.14397306,6.62748976,7.28023635,8.48234041,5.66941676
2.33333333,8.24845039,8.08881533,8.01049532,9.2066427,6.42540475
2.375,9.09437106,8.87839169,8.92492899,10.0932292,7.12196908
2.41666667,10.4863583,10.2219927,10.433966,11.2364382,8.75158097
2.45833333,11.5851123,11.507255,11.8373145,12.4802091,9.97862635
2.5,13.4159352,13.2327795,13.5890717,13.6565008,11.9134633
2.54166667,15.154449,14.8200918,15.6197561,15.4371446,13.9823304
2.58333333,17.9225554,17.5655221,18.1122374,18.095217,16.9363941
2.625,22.2039338,21.666681,22.840647,22.18385,21.4322216
2.66666667,26.6945679,26.3046168,27.4664378,26.7464639,26.4444148
2.70833333,31.4836743,31.0444118,32.6258177,31.5381427,31.850167
2.75,35.5839987,35.4315698,36.981572,35.9887762,36.3173967
2.79166667,39.2685962,39.3624107,40.7961495,39.93395,41.4397536
2.83333333,41.8969615,42.1140649,44.2179627,43.1792195,45.2565825
2.875,43.7606808,44.3738,46.5294529,45.5431167,48.1967687
2.91666667,44.3565533,44.8122936,47.2467092,46.5300048,49.8801949
2.95833333,44.6441139,45.6186588,47.9973901,47.6085374,51.0636212
3,43.5589762,44.5606234,47.0513729,46.4438489,50.5490818
3.04166667,42.2227068,42.5757112,45.9605003,44.8482718,49.0329557
3.08333333,39.4945473,39.8715833,42.8095264,41.5860603,46.0329841
3.125,37.2831352,37.969876,40.1310196,38.4347568,42.6400189
3.16666667,34.2590248,34.4094104,36.8483385,34.8565853,38.9152312
3.20833333,31.6201492,31.5186945,33.4671719,31.3243651,35.0333751
3.25,30.1087835,30.1147758,31.3433849,29.4246192,32.9603855
3.29166667,28.2982157,28.2519165,29.557751,27.8370363,30.4512373
3.33333333,27.2562636,26.805224,28.162072,26.5915286,28.8067469
3.375,26.560412,25.9920415,27.4483643,25.5873628,27.7477417
3.41666667,26.349336,25.972042,27.0406581,25.8914126,27.1818389
3.45833333,26.5141425,26.069372,27.11513,25.6172068,26.9676108
3.5,26.0613746,25.7108373,26.9160848,25.7763271,26.0244847
3.54166667,26.32703,25.868492,26.7048606,25.9616923,26.4833431
3.58333333,26.1879797,25.5197691,26.7132837,25.6984654,26.0268844
3.625,26.301905,26.1913122,26.8465911,25.9651249,25.7383156
3.66666667,26.1574573,25.9498719,26.6545542,26.1067398,25.1476982
3.70833333,25.5851359,25.5531759,25.9260946,25.7894578,24.6422329
3.75,23.9609113,23.5785483,24.2042695,24.2222409,22.5782126
3.79166667,23.8153782,23.5273533,24.0755072,24.5919694,22.4034867
3.83333333,22.6618906,22.7498716,22.7041935,23.4473823,20.9668658
3.875,21.5406284,21.5556204,21.3638582,22.7170373,20.0001232
3.91666667,20.4032908,20.2027488,20.5520823,21.5132846,18.5753559
3.95833333,20.1650903,20.0562952,20.0524995,21.0350998,18.4060188
4,19.802659,19.1319077,19.5261548,21.1991711,17.9916124
4.04166667,19.3999757,19.0619769,19.3108359,20.7491246,17.6375768
4.08333333,19.6357491,19.2480998,19.3800054,21.1331184,18.0343394
4.125,20.2012637,20.0089623,19.794756,21.4561168,18.9598009
4.16666667,20.7716154,20.3516321,20.2615153,22.0742918,19.4334769
4.20833333,21.7304335,21.8014359,20.963562,23.2438553,20.9673938
4.25,22.1382877,22.0254245,21.9463008,23.2378337,21.5214015
4.29166667,23.2090901,23.0018492,22.7809117,24.3554955,23.1266442
4.33333333,23.7879163,23.5460745,23.023295,25.1178798,23.6456368
4.375,24.2393065,23.8084146,23.6593384,25.3747562,24.508189
4.41666667,24.7003932,24.3815225,24.1521426,25.6219437,25.4071968
4.45833333,24.9882468,24.8895488,24.2222008,25.8636316,25.8763359
4.5,24.7782767,24.7753347,23.8980263,25.6754099,26.274999
4.54166667,24.8874385,24.4740134,24.1802348,25.4670494,26.3475749
4.58333333,24.3193858,24.6003784,23.1666608,24.8594126,26.0208166
4.625,24.1894901,24.3722607,23.3707621,24.2867416,25.7978027
4.66666667,23.476465,23.3618019,22.2366029,23.4588629,25.2450923
4.70833333,23.2167232,23.3474987,22.3856385,23.4466376,25.1685279
4.75,22.1737165,22.1218569,21.6661236,22.1759318,24.1953231
4.79166667,22.0416626,21.8354338,21.12709,21.5682696,23.9941921
4.83333333,22.2543193,22.364504,21.2716394,21.8602732,23.6158653
4.875,21.5825778,21.5724571,20.4229373,20.8680937,22.83726
4.91666667,21.8185194,21.9791506,21.1793092,21.160108,23.0372651
4.95833333,22.2387211,22.2207863,21.3968407,21.1290434,23.4737139
5,22.7822024,22.8899567,22.1236085,21.6717309,23.7585886
5.04166667,23.3775855,23.7266906,22.4532605,22.1827035,23.6460286
5.08333333,23.7635191,23.9759764,23.0671704,22.7510739,23.8527962
5.125,24.194101,24.3445481,23.5183946,22.72295,24.0553314
5.16666667,24.4217795,24.4690185,23.880024,23.1269641,23.7670872
5.20833333,25.1266466,25.3174484,24.643491,23.9744523,24.3035663
5.25,24.8438373,25.0984664,24.3863622,23.1611051,23.859707
5.29166667,24.5617454,24.5854514,24.1465913,23.2487952,23.4545708
5.33333333,25.2137201,25.4570543,24.8858505,24.3066969,23.7551561
5.375,24.3455245,24.1617567,24.1309665,23.1674659,22.8710078
5.41666667,24.0355714,24.1731658,24.0280433,22.8082744,22.3294775
5.45833333,23.5401475,24.3016575,23.694042,22.2927552,21.8622741
5.5,23.344193,23.7613909,23.0375143,22.4018354,21.6061514
5.54166667,22.9584723,23.210005,23.1680362,22.2259481,21.2327452
5.58333333,22.2514825,22.9228656,22.4603562,21.5242798,20.392059
5.625,22.4632232,23.2215758,22.7655801,22.085338,21.3118261
5.66666667,21.3011267,21.7777134,21.7073318,20.9392234,19.8382689
5.70833333,21.4244959,21.5994838,21.9231687,20.7311429,20.2901486
5.75,21.6874633,22.3132881,22.0124683,21.7302267,20.8685047
5.79166667,22.2232549,22.3633003,23.1520157,22.361568,21.3635271
5.83333333,22.0971795,22.6517877,22.6019647,22.1555364,21.4229228
5.875,22.6555375,22.9946023,23.1707097,23.0069255,22.683006
5.91666667,22.6771403,23.1407618,23.4492807,23.2296858,23.0681031
5.95833333,22.6028109,23.1224757,23.2691009,23.497083,23.1038614
6,22.744363,23.2970954,23.386899,23.686485,23.6661445
6.04166667,23.3717609,23.7784909,24.1010593,24.2972963,24.3198199
6.08333333,23.6375604,24.1827825,24.3818089,24.4422283,24.9061752
6.125,22.7101408,23.178963,23.5344747,24.2415557,24.2311308
6.16666667,23.3339509,23.9130649,24.0037201,24.5751784,24.5641431
6.20833333,22.9411337,23.2348045,24.0539166,23.8967313,24.6937353
6.25,22.8294891,23.417193,23.7652459,24.4735355,24.2287416
6.29166667,22.5178358,22.8911037,23.5756489,24.0411487,24.2969114
6.33333333,22.4623215,22.7193819,23.6181788,23.9490582,24.2563128
6.375,22.6481828,23.2289052,23.6885144,23.8361716,24.5071603
6.41666667,22.6627845,23.16378,23.561435,23.7944768,24.0383109
6.45833333,21.7635025,22.2424296,22.6162174,23.191342,22.9874328
6.5,21.8178226,22.3377673,22.4744676,22.9502157,23.0217757
6.54166667,22.067407,22.5946578,22.7044625,23.287539,23.1296267
6.58333333,22.1960667,22.488512,23.2269665,23.0622879,22.885849
6.625,22.5348418,22.8948772,23.4454892,23.0108852,22.8431708
6.66666667,22.7323104,23.2032667,23.4691087,23.3378313,22.8543995
6.70833333,23.2859107,23.809581,23.8791738,23.6379309,23.0741551
6.75,23.7313597,24.5311603,24.1459818,23.8392281,23.166531
6.79166667,23.8431453,24.2077697,24.2777715,23.8941143,22.9736203
6.83333333,24.9512074,25.1727839,25.5057195,24.7432457,24.0847319
6.875,25.2346809,25.8165121,26.034704,24.7736908,23.8061854
6.91666667,25.5376228,26.0915422,25.8972794,24.8728929,23.9847399
6.95833333,26.2021614,26.789884,26.3996589,25.6554737,24.7594822
7,26.2830697,26.7709316,26.3267826,25.4492527,24.6244387
7.04166667,26.8666188,27.5552434,26.6172295,26.272485,25.089963
7.08333333,27.401192,27.6262999,27.2545263,26.355705,25.6794485
7.125,27.5499378,27.7972528,27.481703,26.6471237,26.0302582
7.16666667,27.8415385,28.1830925,27.8327647,26.5032812,26.1618211
7.20833333,28.4304176,28.7734912,28.3527351,27.4211114,26.8069795
7.25,28.9872132,29.4789136,28.8049591,27.4255029,27.6132928
7.29166667,28.5053746,28.6756003,28.3589509,27.4107248,27.3362716
7.33333333,28.8588403,29.0132109,28.4286926,27.3849872,28.321133
7.375,29.3109158,29.4989371,28.6784295,28.250209,28.628378
7.41666667,28.9905933,29.366222,28.3770362,27.7477842,28.5501541
7.45833333,29.2586575,29.4920538,28.5296913,28.1137297,29.1306982
7.5,29.1754165,29.0524383,28.6332542,28.1210398,29.1242867
7.54166667,28.2988122,28.612867,27.9687663,26.9861866,28.9907513
7.58333333,28.4871324,28.5744881,27.5995835,27.5672069,29.3900487
7.625,27.7158873,27.8713062,26.7744519,27.1271866,29.027196
7.66666667,28.0221881,27.960455,27.1292825,27.4497341,29.0854935
7.70833333,27.4470835,27.8653535,26.3491581,27.0888526,28.8745108
7.75,26.7797923,27.1612031,26.3083954,26.4585641,28.4417356
7.79166667,26.2186763,26.2862764,24.9278312,25.8192095,28.4251107
7.83333333,25.4987491,25.5495246,24.4726338,25.5700697,27.3825839
7.875,24.5633097,24.6843411,23.3218708,24.7713045,26.507698
7.91666667,24.1542523,24.0231966,23.0593499,24.1925169,25.4542574
7.95833333,23.968541,23.6642064,23.1367028,24.4010835,25.5459517
8,23.7484948,23.9704607,23.2122416,24.3003818,25.3734473
8.04166667,23.1817165,23.2519854,22.4047545,23.7422782,24.4617619
8.08333333,22.6004152,22.5662564,21.8586913,23.7436561,23.7349057
8.125,22.553067,22.4024517,21.5332808,23.2064128,23.2391491
8.16666667,22.2254323,21.9681058,21.2714264,23.1567138,22.6555733
8.20833333,21.9605253,21.7102529,21.3032851,23.2272302,22.297328
8.25,22.3011376,22.178729,21.5101398,23.5225157,22.5595482
8.29166667,22.5180086,22.5608419,22.0659906,23.6482209,22.4399423
8.33333333,21.9828591,21.6321667,21.4671195,22.9498885,20.9410681
8.375,22.1645886,21.9729078,22.1093453,23.3048699,21.484495
8.41666667,22.4512497,22.3130856,22.1063809,23.7516349,21.2765136
8.45833333,22.4773748,21.9416122,22.141108,23.8045874,21.3680905
8.5,22.4281502,22.1897662,22.3339218,23.6243022,21.1285799
8.54166667,22.7005814,22.4074396,22.8640361,23.7656678,21.0986629
8.58333333,22.3977258,21.9586461,22.3731952,23.7009357,20.5776388
8.625,22.9185257,22.445601,22.8778955,23.5188544,21.1243844
8.66666667,22.4653586,21.9009816,22.4985106,23.0419106,20.7077018
8.70833333,22.6384533,22.2956261,23.0661216,23.6482247,21.0338018
8.75,22.5110943,22.0279392,22.4726258,23.2692096,20.8411402
8.79166667,23.2210735,22.5371861,23.4425135,23.6833767,21.5917794
8.83333333,22.7611943,22.5022419,22.8613814,22.9245886,21.3908719
8.875,22.116255,21.6385448,22.2855822,21.9416587,20.8841468
8.91666667,22.8786683,22.6769983,23.3420332,22.7705158,22.2038386
8.95833333,22.8324897,22.4347484,23.3974445,22.5083257,22.3074063
9,23.4433543,23.1258401,23.8729057,23.0968025,23.4911502
9.04166667,22.8774567,22.1863674,23.7218895,22.2804968,22.8395978
9.08333333,23.293372,23.0911175,23.8950184,22.606096,23.6246809
9.125,22.466197,21.9353768,22.7526758,21.4777785,22.8448388
9.16666667,23.0157708,22.3288561,23.3759812,21.9810752,23.6361002
9.20833333,23.4770828,22.8923069,24.5192567,22.3280765,24.4944419
9.25,23.2922159,22.8327562,24.2879833,22.2667248,24.6626619
9.29166667,23.9174703,23.0899907,24.7020022,22.8606875,25.4369245
9.33333333,23.6396086,23.1136916,24.4298306,22.4342997,25.2042641
9.375,23.7428172,23.4461081,24.5862109,22.5439594,25.1159714
9.41666667,23.9291569,23.2893201,25.1654881,22.4836739,25.6941243
9.45833333,24.0468025,23.3527702,25.3169351,22.4213738,25.8580793
9.5,24.1167915,23.8815491,24.6849959,22.6868406,25.8086318
9.54166667,23.9522117,23.3688046,24.8770746,22.5652395,25.8594587
9.58333333,23.8028468,23.3538496,24.4540184,22.4484827,25.4724719
9.625,23.2667994,22.7644271,24.0105855,21.7357457,24.2970347
9.66666667,23.8015393,23.2039893,24.5023418,23.0340951,24.9503685
9.70833333,23.6978204,23.2804841,24.6482419,22.8718562,24.5468085
9.75,23.0779146,22.5525378,23.5848523,22.1751571,23.6965852
9.79166667,23.5435934,23.2163621,24.4974227,22.9481496,23.8858114
9.83333333,23.2133607,22.9021984,23.7883366,22.900358,22.6083515
9.875,23.254135,22.5963655,23.6787023,23.0121854,22.7609007
9.91666667,23.1145073,22.8841126,23.5819462,23.354632,22.206352
9.95833333,22.9155747,22.7178018,23.3050599,22.8867512,21.8837525
10,22.8749671,22.5054102,23.4394081,23.0115767,21.5797156
""",
"""Time,Ref,S02,S03,S04,S05,S06
0,23.4259623,24.4281448,25.4242356,25.5636623,26.5622141,27.7310627
0.0416666667,23.1811106,24.1526948,25.311011,25.483717,26.6674478,27.5809943
0.0833333333,23.9153868,24.5731903,25.508714,26.8325383,27.0433813,28.5032829
0.125,24.7831026,25.1056698,26.5329977,27.4485203,27.6965102,28.0622373
0.166666667,25.2205448,26.4209917,26.66761,27.2780096,27.730515,27.9601236
0.208333333,24.8984968,26.0321289,26.6177906,26.4225545,26.802121,26.8358793
0.25,25.8643489,26.2463042,26.9681549,28.1366374,27.4963303,27.2838392
0.291666667,25.9784406,26.4505842,27.4685536,27.0442288,27.3959459,26.6576474
0.333333333,25.040359,26.1037878,26.6827703,26.7491562,25.3865096,24.5023396
0.375,26.9703195,27.6703243,28.5889206,28.284166,27.1899125,25.6871141
0.416666667,26.6795609,28.1341959,27.6775721,27.4630218,26.4131082,24.3487849
0.458333333,26.8658102,27.052598,27.8957581,27.2599705,25.0987872,24.2928772
0.5,27.727575,28.4924016,28.9077763,28.0626433,26.2109253,24.4575223
0.541666667,26.9275199,28.0661509,27.3525816,26.863138,24.7277849,23.2143635
0.583333333,27.4634263,27.8846352,27.9734134,26.8342017,25.3345572,23.1909088
0.625,26.9388371,27.6216909,27.1593698,26.3976141,24.4887656,22.9290984
0.666666667,26.7126432,27.6290973,27.0417627,25.7702572,23.3601511,22.7570154
0.708333333,25.8235344,26.3866254,26.3728401,23.9696994,22.9613419,21.5317137
0.75,25.8141779,25.9355784,26.4339517,24.5903151,22.7710772,22.6985519
0.791666667,25.5346207,25.9096773,25.4764452,23.8908266,22.2950181,22.5010726
0.833333333,24.6343074,25.519738,24.0030287,22.4485825,21.47716,22.6064231
0.875,25.7599519,26.2918233,25.4057489,23.3676514,22.8050947,24.5380374
0.916666667,23.6318488,23.8497144,22.8283525,21.3061792,21.0441864,22.7504918
0.958333333,23.163099,23.1515392,23.2670378,20.666262,20.8772045,23.8897133
1,23.0381169,23.4951956,21.7393946,21.2053099,21.0357761,24.508082
1.04166667,23.2859035,23.3981883,22.3807417,20.3864485,22.1809428,24.8448912
1.08333333,21.6858085,22.617932,21.1578628,19.3597465,20.1655548,24.3104882
1.125,21.6366935,21.1876705,20.009631,19.4002228,20.9371591,24.9086931
1.16666667,21.152035,21.0717403,19.9804875,18.7034712,20.6644117,24.8879659
1.20833333,20.618172,20.8365685,19.5667963,19.3056847,21.0654585,24.5797726
1.25,19.8878117,20.2131322,18.7321157,17.5663876,21.0619631,24.3804912
1.29166667,19.5263895,19.3076572,18.057481,17.5315498,21.5052551,23.3966955
1.33333333,19.8147836,20.1866322,18.6848768,18.0012055,21.5064345,23.7106805
1.375,19.8899498,20.3563124,18.6533017,18.6889453,21.9152294,23.6796091
1.41666667,19.3600462,20.0349602,17.7566865,18.4077963,22.1013848,22.9835921
1.45833333,19.1068455,19.0383949,17.4368001,18.4376142,21.880776,20.8316683
1.5,19.6129062,19.6117225,18.2844292,19.0472204,22.5985679,21.2635003
1.54166667,19.3666515,20.0546529,17.673299,19.2156552,22.1502771,19.8429962
1.58333333,19.1051647,19.0670147,17.2835427,19.3978465,22.1572913,18.3622195
1.625,19.8301078,20.2526476,18.2902098,19.9966199,23.1343833,18.2507685
1.66666667,19.9696726,20.2274255,18.4250677,20.4816844,22.5898728,18.327366
1.70833333,19.8995841,20.0927628,18.4060976,21.1962891,22.6646467,17.5206665
1.75,20.6384291,20.1639523,18.7310342,21.5171424,23.3083683,18.1531196
1.79166667,22.1857054,21.9071761,20.9761862,23.9031802,24.0464109,18.4054916
1.83333333,21.7214265,21.3013626,19.9359682,23.5956749,22.8644416,17.4915648
1.875,23.0425697,22.670173,20.9750589,25.1801785,24.7839485,18.8464166
1.91666667,23.8821135,23.2968495,22.5883215,25.8335999,24.1891921,20.5616367
1.95833333,24.0883307,23.8660339,22.8579478,26.873901,23.9332325,20.1163011
2,25.3025708,25.3273932,23.9493037,28.1395286,25.0187942,21.8319885
2.04166667,26.2919489,25.5960003,24.8984832,28.9072643,25.1859518,23.411955
2.08333333,27.80707,27.8792061,26.749166,29.5989984,26.5660466,25.4189438
2.125,29.5308301,29.13827,28.7043882,31.8947243,27.8508472,28.3589142
2.16666667,30.2868227,29.5552353,29.945337,32.8610493,28.1718709,29.4061815
2.20833333,30.4888623,30.4400467,30.0244167,33.1056913,27.5431129,30.7690286
2.25,32.2756219,31.4758146,31.8438672,34.6335852,29.1908923,32.7890762
2.29166667,34.4011571,33.6548212,34.1190277,36.9148617,31.0643225,36.4822724
2.33333333,36.0121778,35.5593472,35.8831263,37.2930058,32.4220264,38.7995428
2.375,36.9281787,35.950504,37.2859693,38.1973783,33.3898142,39.6990584
2.41666667,38.7339803,37.9887824,39.0044222,40.8058988,35.9141808,42.7051724
2.45833333,39.8348567,38.7380657,40.59045,41.2608848,37.100973,44.1904153
2.5,42.1730338,41.8110109,42.6889437,42.9511678,39.3176881,46.3272489
2.54166667,44.6420597,44.3596101,45.3635252,44.893275,42.6225955,48.6516973
2.58333333,45.971946,45.6521469,46.6761609,46.2994982,43.6063523,50.0470841
2.625,46.525427,46.363079,47.901813,46.9729455,45.4534995,49.591381
2.66666667,49.4398193,49.1511831,50.6409832,49.1318192,49.0737596,53.0217112
2.70833333,50.8355023,50.1966016,51.9001508,51.0190731,51.2517881,54.6416456
2.75,52.5038661,52.201707,54.6770491,53.0788106,54.3894114,56.0663185
2.79166667,53.1991805,53.1951266,56.3179076,54.5642082,57.162434,58.2764572
2.83333333,54.4831646,54.6065136,58.6635525,56.8208528,59.8006486,60.2663696
2.875,55.4230856,56.5411326,60.2287212,59.2503348,63.4462578,62.9725312
2.91666667,56.6071824,58.1742603,62.5374051,61.0278357,67.5865939,64.9295504
2.95833333,57.5926657,58.9188781,63.5645864,62.4467608,69.6281122,66.8977808
3,57.8447111,59.2761315,64.4017674,62.3853025,69.983664,66.9592066
3.04166667,58.3330682,59.5120293,64.6204931,62.7682363,70.4245595,66.5506831
3.08333333,58.4930472,59.9255937,63.8900904,62.2880212,70.5306425,64.8635922
3.125,58.2029268,58.5655574,62.9847413,60.8081757,68.0304529,62.3172034
3.16666667,58.9251084,58.7858147,62.7639925,60.4856835,66.9569424,61.0132928
3.20833333,58.0761869,57.6361018,60.8269054,57.8312374,64.3758863,58.5524138
3.25,57.4463922,56.745317,60.0272295,56.9646546,62.5868152,56.3229022
3.29166667,57.301216,56.5471757,58.9726166,55.9666658,61.2098566,56.1021049
3.33333333,55.6805231,55.0500365,57.90028,54.461448,58.8721715,53.9682843
3.375,55.1259839,55.3313107,56.6654505,52.9564266,56.8816126,53.4594327
3.41666667,53.7308219,53.3242741,54.768292,52.1688134,55.5900738,53.1162025
3.45833333,52.4211723,52.1240962,54.4484115,51.3043832,53.0334519,53.0325748
3.5,51.6439806,50.9339516,52.9298086,50.1779035,52.2011155,52.2146609
3.54166667,49.4284738,49.0836822,50.8078832,48.6228691,49.0805206,51.1771729
3.58333333,47.6671562,46.5327067,49.0763766,47.0930492,46.5946248,50.7104033
3.625,45.3500583,45.7973928,46.5524219,44.5662435,44.1490048,48.7984748
3.66666667,44.5999761,43.7580657,44.9319434,44.6234906,42.7961891,48.0396018
3.70833333,42.8201111,41.7974479,43.3215052,42.6328983,40.6795624,46.7653179
3.75,41.2115715,40.4231504,41.7752976,42.0914209,38.1815122,45.0790429
3.79166667,39.5077763,39.2454238,39.9285132,40.0335287,36.4672961,43.2381921
3.83333333,38.7190415,38.1053957,39.4984897,40.2966595,35.8172188,42.5770544
3.875,38.1074578,37.2359517,38.4773764,39.8272719,34.6254633,41.8928097
3.91666667,36.2456898,35.7608113,35.8183832,37.8247187,32.5848748,39.1982351
3.95833333,35.0768505,34.3863874,34.8160345,37.1510756,31.9115059,37.9290463
4,34.0862867,33.2991154,33.4455485,36.0180651,30.816197,35.6932851
4.04166667,33.4073226,32.5254773,32.4746907,35.6649527,31.1804391,33.4542899
4.08333333,32.5180712,32.1857303,31.9244664,35.2942059,29.6249389,32.1403333
4.125,31.4138154,31.1821695,30.5739535,34.2038805,29.1444318,30.3055234
4.16666667,31.2406027,30.8378059,30.6314955,33.7760885,29.5658372,29.6977351
4.20833333,30.1507804,30.121568,29.5597186,32.689148,28.5930987,27.3665785
4.25,29.457858,29.356402,28.4023533,31.9495025,28.7767467,26.6560912
4.29166667,29.0779792,28.4899684,28.0098234,31.9841719,29.2149245,25.8430644
4.33333333,29.1141631,29.2430463,27.9612627,31.5525566,29.5181926,25.3796003
4.375,28.325324,28.251852,27.2519538,30.4173754,29.4188701,24.2646853
4.41666667,27.7712235,27.3926109,26.57641,29.6390944,29.2231277,23.2089724
4.45833333,27.497267,27.3324404,26.2396225,29.273155,29.6030617,23.5337324
4.5,27.9892403,28.1718081,26.609994,28.9503716,30.3202733,24.1815082
4.54166667,27.1288504,27.4046312,25.3624198,28.6960055,30.1007288,23.5694722
4.58333333,27.0502526,26.645282,24.4247206,28.8644342,29.603237,24.3832631
4.625,27.170845,26.7276074,25.1612115,27.112007,30.4248977,24.8575191
4.66666667,26.4636979,26.4237775,24.6111796,26.8079196,30.1696339,25.8612422
4.70833333,25.8688459,25.40194,24.6212788,25.9969451,28.6162799,25.8783064
4.75,26.2614901,26.5146365,24.5911688,25.6537074,29.6679014,26.9823362
4.79166667,25.5988385,25.3702743,23.7203931,25.1841427,28.520493,27.0843989
4.83333333,25.4991139,26.1715099,24.2762418,24.9137493,28.7577459,28.040583
4.875,25.0020557,25.353889,24.0940616,24.2446772,27.8659413,27.5494983
4.91666667,24.2764996,24.4159467,22.8911132,23.4759115,26.6721912,27.9573054
4.95833333,23.0483848,23.2959612,21.3014393,21.7595979,24.8168031,26.1198565
5,24.5660657,24.913139,23.3506165,22.7773971,26.0529427,28.9677109
5.04166667,23.6724903,23.5797011,22.6647784,21.6695563,24.9351686,28.4843063
5.08333333,23.5925962,23.9900075,22.4609441,21.8007609,24.1795181,27.6172437
5.125,22.7911342,23.3235637,22.1928552,20.333719,22.0459111,26.6765612
5.16666667,22.2564381,22.5325646,21.2707059,20.0101635,21.5563869,25.2001084
5.20833333,21.04101,21.6648958,20.1671929,18.936323,19.5511611,23.3316408
5.25,21.7801147,22.5460151,21.5301132,19.5002851,20.1581935,23.9077708
5.29166667,21.6347229,21.7748077,21.2559638,18.6224531,19.3164353,22.7841672
5.33333333,20.5159096,20.4687848,19.6479442,18.4325816,17.6688581,20.4728815
5.375,20.3040652,20.2866046,20.2083903,17.9616942,17.66081,20.0850651
5.41666667,21.5923692,22.5521512,21.2491471,19.6259971,18.7245067,19.8545552
5.45833333,20.7045251,21.4890886,20.7163493,18.0885992,17.4631997,17.8845331
5.5,21.0472853,21.5066131,21.0409984,19.031285,17.1662161,18.1563666
5.54166667,20.0570507,20.0180972,20.5320498,18.3268647,16.7227542,16.8678788
5.58333333,20.7263542,21.1892101,21.2973688,19.3630479,17.3373666,17.0156186
5.625,20.7593383,21.3267778,21.0799309,19.6230696,17.8636194,16.5999864
5.66666667,20.1188452,20.4885263,20.2657821,19.4928265,17.61221,15.7557212
5.70833333,21.3078223,21.8316243,21.4891082,21.0915418,18.8582337,16.8286468
5.75,21.0852253,21.5478046,21.5056033,21.2550801,20.2261321,17.4727624
5.79166667,21.2718992,22.0741204,22.1716955,21.61717,20.1367185,18.4521396
5.83333333,21.1843444,22.1869411,21.7525249,21.6483009,20.4985388,18.4133399
5.875,21.8695407,22.7597859,23.2132191,22.5463837,21.7654548,20.5613231
5.91666667,22.4322271,22.703883,23.7398796,23.0220387,23.0385177,21.0254404
5.95833333,23.1726819,23.6675,24.284457,24.4190647,23.6841882,22.5169547
6,22.6934098,22.6844359,24.3924312,24.3069361,23.7163607,23.1537204
6.04166667,23.6405437,24.6136522,24.995022,25.221321,25.6282527,24.9524773
6.08333333,23.5802981,24.1336127,24.6554059,25.5052811,25.6079789,26.3096675
6.125,24.3236065,25.3312064,26.3907956,26.733498,26.7880808,27.4287339
6.16666667,24.4426121,25.4433726,25.8243658,26.8795998,27.0886744,27.3582483
6.20833333,25.6565251,26.8862447,27.1292853,27.7981861,28.8895451,29.5172032
6.25,25.3334535,26.3430538,27.3273489,28.3579987,29.2669026,28.9099933
6.29166667,24.6614874,25.5815258,26.3554577,27.0135475,28.0477533,28.7123533
6.33333333,26.1552919,27.2113545,27.9620192,28.5898003,29.4642461,30.3724722
6.375,26.4365853,27.3119624,28.6667593,28.9983931,29.1407087,30.0899352
6.41666667,26.5942387,27.4290908,27.4460684,28.5187503,29.7907636,30.1415074
6.45833333,27.8884158,28.9001793,28.97856,30.6658845,30.0332179,29.8632855
6.5,29.6938048,30.6245601,31.2636213,31.1509054,31.2731089,31.6571385
6.54166667,29.1882408,29.7157607,30.6372877,30.4296606,30.2602865,30.7403595
6.58333333,30.7804639,31.3458238,32.1635086,32.7673158,32.1734164,30.9876567
6.625,31.1530515,31.5878532,32.5919776,32.1508904,31.6687181,30.5076792
6.66666667,32.8527253,33.8968448,34.5592421,33.9651028,32.038037,31.7214339
6.70833333,33.6369812,34.5746422,35.1520575,34.1161569,33.2146438,31.5961131
6.75,35.8575825,36.0912585,36.7742039,36.2155969,34.5907598,33.5934283
6.79166667,35.350261,35.8720651,36.0177772,35.94999,34.1959769,31.6461566
6.83333333,37.937321,39.2264291,38.7069096,37.5351937,36.3002471,33.7978395
6.875,40.3893538,40.5613804,41.2479414,39.9415778,38.2823668,36.8382463
6.91666667,41.8725054,42.2458597,42.5658761,41.0362493,39.3756158,37.6019358
6.95833333,42.3824171,43.183258,42.5243197,41.6090021,39.7331235,38.3750877
7,44.4940963,44.9423245,44.7351651,43.8231323,40.9286392,40.7779385
7.04166667,44.2945102,44.9082684,44.1561206,42.1735542,41.017648,40.8635937
7.08333333,45.1423474,46.0323856,45.5884209,43.1273721,41.3161966,42.6738034
7.125,45.8210624,46.4415825,45.4049761,43.5196221,42.9710506,43.9153801
7.16666667,46.674392,47.1727786,46.7520485,44.9191284,43.5892845,44.9963421
7.20833333,46.37442,47.033318,45.5361112,43.9113422,43.7212759,46.2029812
7.25,46.054095,46.5496111,45.6521093,43.5841823,43.9634187,46.8644778
7.29166667,45.5313921,45.8996655,44.5466075,43.6441482,43.3953396,46.688889
7.33333333,44.0355682,44.3513034,43.2311169,41.8061911,42.7873756,46.7386793
7.375,42.9689825,42.9898535,42.3363418,40.6689265,42.5474133,45.863906
7.41666667,42.1869775,42.3266439,41.1590601,39.2331866,41.6512681,45.0534971
7.45833333,39.8991732,40.152869,38.4846401,37.3985969,39.9224948,44.1938114
7.5,38.3946295,38.3870846,36.8571589,36.428234,39.2271218,42.5718084
7.54166667,37.8311218,37.6896592,36.6009104,35.7401621,39.5526536,41.4122035
7.58333333,35.6265965,35.8346562,33.9288528,34.05071,37.1040117,39.2727335
7.625,34.4143922,34.9875899,32.9026815,33.3794367,37.4608975,38.322188
7.66666667,32.9822971,33.4095091,31.5332852,31.9113878,35.8381269,36.3652282
7.70833333,31.4899719,31.6418333,29.65475,30.7126043,34.2636312,33.9866627
7.75,29.8350358,30.3373999,28.7421278,28.8313477,32.9234708,31.6301646
7.79166667,29.401143,28.9495878,27.9632516,29.0373173,32.6328384,30.6202802
7.83333333,28.2060726,28.3698462,26.6255793,27.9265078,31.58277,28.6746473
7.875,27.340724,27.2298725,25.0619382,26.9807437,30.7913263,26.8609303
7.91666667,26.6525901,26.7150974,24.8203838,26.9541739,29.1668062,25.3959638
7.95833333,25.5096746,25.3621752,23.8006516,26.6356562,28.5155068,23.2688433
8,25.9538327,26.2529079,24.4339917,27.3080769,28.6139519,23.7444279
8.04166667,25.4597263,25.8102242,23.9369103,26.7523056,27.6765055,22.3156683
8.08333333,25.5050205,25.0479291,24.3168791,27.13661,26.9193018,21.62779
8.125,24.9699693,24.9425392,23.807432,26.733108,26.5798591,20.8812864
8.16666667,24.7762519,24.7646804,23.467514,26.9945048,25.8008902,20.3908655
8.20833333,25.1170371,25.1308822,24.3366473,27.4602158,25.9821155,20.83286
8.25,24.5749416,24.2735952,23.4902515,27.0618217,24.5367889,21.2136628
8.29166667,24.346798,23.9084334,23.1063662,27.0634156,23.9669491,20.8716063
8.33333333,24.989961,24.0543115,24.2285854,27.4074572,23.4392622,21.8991236
8.375,23.8754677,23.6181635,22.2344974,26.7485183,22.101108,21.4240255
8.41666667,24.4446983,24.1871872,23.3997231,27.5202967,22.5408856,23.4989821
8.45833333,24.4737965,23.7313867,23.7926768,27.2573665,21.5268689,23.8637003
8.5,24.3895627,23.9270763,23.4018942,27.2296726,21.746947,24.9657834
8.54166667,24.1451086,23.7965532,23.8948844,26.101028,21.0159381,25.0764277
8.58333333,23.7725809,23.4358312,23.9604583,25.3835693,20.480096,25.6724867
8.625,23.5118145,23.1198507,23.1865188,25.5732089,20.2758386,26.3507783
8.66666667,23.2615497,23.1898581,23.105809,25.0293977,20.1576915,26.5672129
8.70833333,23.1015157,22.5583274,23.6708505,25.1010769,20.1496323,27.2107461
8.75,23.1576382,21.7923117,23.918157,24.6648109,19.8450742,26.9557075
8.79166667,22.0543784,21.2229947,22.7237006,22.3689833,19.2000821,26.1242329
8.83333333,22.1086728,21.8529709,22.9424696,22.9867675,20.286705,26.5800769
8.875,21.0698522,20.3485546,21.5142403,21.5197392,19.5632755,24.7386174
8.91666667,22.7949564,22.5450113,23.8965575,22.2448258,20.6545709,25.4236624
8.95833333,22.2046529,21.3580828,23.2828714,21.4099739,21.1990086,24.9832025
9,21.0148547,20.5863181,22.2122229,19.9259782,20.88741,23.2140198
9.04166667,21.3227556,20.0314283,22.4904464,20.3392071,21.8183306,22.4178498
9.08333333,21.1644053,20.306662,22.2159431,19.6003665,21.6087191,22.3332082
9.125,20.9655104,19.8207884,22.3324088,19.0246571,21.9184733,20.2694553
9.16666667,20.997689,19.4231808,22.6981266,19.6457956,22.9091646,19.7075976
9.20833333,21.0891041,20.0913301,23.075292,19.2503118,23.1230801,18.9836306
9.25,20.27244,19.5515813,22.3244995,17.6910709,22.6711789,17.3575921
9.29166667,20.9569018,19.8018917,22.1837113,19.179396,24.2235851,17.2290318
9.33333333,20.6546568,20.1670651,22.0563719,18.3165866,23.6966068,17.6869572
9.375,21.4517501,20.5257776,23.3885866,19.0457447,24.2849339,17.0046088
9.41666667,21.546808,20.6567875,23.237902,18.7525661,24.973828,17.2851023
9.45833333,21.967415,21.058529,23.5553382,19.2943151,24.6864701,18.5655238
9.5,21.2649668,20.0966286,22.9506137,19.071503,24.9995765,17.4952917
9.54166667,22.6595983,21.2841209,24.1942897,20.4669992,25.7715015,18.6954903
9.58333333,22.089161,21.1685532,23.3427587,20.0427816,24.9357692,18.9145631
9.625,22.8780039,23.0607011,24.0524001,20.2790854,24.8537399,20.1841206
9.66666667,23.3053713,22.8713905,24.728336,22.3990081,25.1041758,22.4498918
9.70833333,24.2789894,23.3387794,26.2746429,22.1423414,26.2209429,24.2498806
9.75,23.978941,23.0229898,25.1211781,22.0259552,25.0357205,24.3864717
9.79166667,23.2132605,22.849144,24.6472715,21.8255181,23.5098125,24.2021542
9.83333333,23.8577554,22.9730897,24.7197361,22.6075468,23.4775042,25.7981011
9.875,22.9537248,22.0669058,23.7004866,22.5646638,22.4376673,25.2679826
9.91666667,24.3024584,23.4425314,25.0729041,24.4609932,22.7485787,27.1205774
9.95833333,25.247403,25.0484324,26.0715301,25.1660166,23.4669624,28.7869832
10,24.8005391,23.9576168,25.5603174,25.2221312,22.665532,29.0397207
""",
"""Time,Ref,S02,S03,S04
0,20.8713842,21.0591768,21.5841672,21.501067
0.0416666667,21.2287442,21.7141927,21.7158531,21.957956
0.0833333333,21.5053153,21.7593411,21.9835265,22.0575582
0.125,21.7531036,22.1415023,22.2627795,22.5734825
0.166666667,22.1210424,22.633164,22.6183656,22.6773417
0.208333333,22.3165235,22.6901556,22.5906668,23.171701
0.25,22.7311574,22.9722478,23.3882305,23.4722211
0.291666667,22.9575922,23.1466575,23.2856807,23.379567
0.333333333,23.1324126,23.2751625,23.6678383,23.6262773
0.375,23.5838258,23.6406391,24.073252,23.8607012
0.416666667,23.7969003,24.128121,24.2844587,23.9484825
0.458333333,23.6890948,23.9025899,23.8465356,23.8586796
0.5,23.8064215,23.9901892,24.010574,23.919619
0.541666667,24.2362183,24.5581986,24.593973,24.1493926
0.583333333,24.3047614,24.5968523,24.7924707,24.0026979
0.625,24.6146935,24.7922848,24.7756597,24.289154
0.666666667,24.7475816,24.9376667,24.9176517,24.4040495
0.708333333,25.1469464,25.2983432,25.1208356,24.8035652
0.75,24.9389341,25.1944545,24.8469948,24.2934346
0.791666667,25.3170593,25.4293921,25.3295582,24.7593045
0.833333333,25.4132592,25.6152516,25.4405919,24.7578569
0.875,25.6940909,25.8993236,25.663534,25.106792
0.916666667,25.6900147,25.8581231,25.6550685,25.0737148
0.958333333,26.1007681,26.2915856,25.8722451,25.5522031
1,25.8314457,26.1307066,25.5911857,24.8136573
1.04166667,25.8746257,25.9007801,25.6587469,25.1539799
1.08333333,26.3736559,26.194181,25.9468667,25.6130013
1.125,26.4194562,26.5961554,26.0584131,25.7573564
1.16666667,26.3270836,26.3697797,25.9609135,25.6148637
1.20833333,26.2785805,26.3276336,25.8967477,25.5730349
1.25,26.4481081,26.5531903,26.0318819,25.5442365
1.29166667,27.2035852,27.3556592,26.6576811,26.7649878
1.33333333,27.2043084,27.3284446,26.7965273,26.7767358
1.375,26.9166631,26.9471076,26.4875324,26.5525202
1.41666667,27.2352997,27.2377939,26.7085141,26.8913516
1.45833333,27.223478,27.2232778,26.7691646,27.1398614
1.5,27.4341864,27.2924985,26.8469379,27.3836114
1.54166667,27.7097799,27.8613897,27.1397692,27.5755541
1.58333333,27.4988641,27.4067144,26.9448565,27.4846553
1.625,27.7481889,27.7060931,27.1230408,27.8171584
1.66666667,28.1584408,27.9395977,27.7501453,28.5169167
1.70833333,28.0498826,28.1444098,27.4646192,28.2225621
1.75,28.1962479,28.0768121,27.7089336,28.6654727
1.79166667,28.4378833,28.3671855,28.0683848,29.0120331
1.83333333,28.5915902,28.3237123,28.140217,29.1883757
1.875,28.7080277,28.5490027,28.2789797,29.2986181
1.91666667,28.8382526,28.8185057,28.4180443,29.6525293
1.95833333,28.7736478,28.6654756,28.4207926,29.358001
2,29.1411851,29.0695534,28.614143,29.9086632
2.04166667,29.3141685,29.3156652,29.1185842,30.2151166
2.08333333,29.4097231,29.2610985,29.1652752,30.3325989
2.125,29.5541968,29.3540928,29.2845423,30.3894191
2.16666667,29.6111484,29.5420385,29.2201891,30.4031618
2.20833333,29.9758665,29.8522793,29.8105376,30.9177726
2.25,30.3357789,30.1664085,30.2309913,31.1618072
2.29166667,30.4976218,30.4149804,30.3365714,31.0110424
2.33333333,30.4913458,30.4082015,30.4191724,31.0713447
2.375,30.7896572,30.6236305,30.9101533,31.346235
2.41666667,30.8627729,30.7530835,30.9070584,31.3056113
2.45833333,31.2238243,31.0528556,31.4328433,31.7579606
2.5,31.4337236,31.3510509,31.4658753,31.7431381
2.54166667,31.4036295,31.1782237,31.5953297,31.471257
2.58333333,31.5011016,31.3572978,31.8553504,31.4850647
2.625,31.7030731,31.5154297,32.0317658,31.6752252
2.66666667,32.1560657,32.1942976,32.4330655,32.1855622
2.70833333,32.2188041,32.2689162,32.841338,32.2689469
2.75,32.5857098,32.4754399,33.2984011,32.6480295
2.79166667,32.3245148,32.3293641,33.4077834,32.6366287
2.83333333,32.9207145,33.2284834,34.1508418,33.670598
2.875,33.0874045,33.3583594,34.6187327,34.1856264
2.91666667,33.4351379,33.7036684,35.0654568,34.9101907
2.95833333,33.7170047,34.0535882,35.7748478,35.4334459
3,33.5832212,34.1741631,35.8721978,35.2240078
3.04166667,33.58499,34.168176,35.5192371,35.0080072
3.08333333,34.1789644,34.6462771,36.113125,35.5241192
3.125,33.8756029,34.1940661,35.6512588,34.6957016
3.16666667,34.0642381,34.2838144,35.3837327,34.5197898
3.20833333,34.1033629,34.0997227,35.2262517,34.1154895
3.25,33.8451242,33.7513104,34.8681358,33.6175365
3.29166667,33.8081014,33.4559654,34.5019134,33.2260587
3.33333333,34.1049752,33.7617316,34.5501825,33.5570229
3.375,34.1882448,34.1982828,34.4524826,33.5997077
3.41666667,34.0648429,33.7175859,34.5370084,33.50165
3.45833333,34.0722635,33.8663421,34.4459441,33.657158
3.5,34.2793934,34.0962402,34.7629426,33.725316
3.54166667,33.6945348,33.5170495,34.2258984,33.16368
3.58333333,33.7954634,33.4354799,34.1658946,33.664936
3.625,33.5425654,33.5527105,33.7504794,33.3308561
3.66666667,33.7751883,33.5507511,33.8079392,33.9270905
3.70833333,33.6525596,33.6892518,33.7678201,33.6400105
3.75,33.6209153,33.3989061,33.9161237,33.6586407
3.79166667,33.7804654,33.5124542,33.6920767,34.2249514
3.83333333,33.6638424,33.4227381,33.7518648,33.9525327
3.875,33.5689493,33.4240385,33.6211672,33.9153194
3.91666667,33.7843367,33.4942821,33.8925701,34.2555182
3.95833333,33.7413545,33.7230636,33.9052456,34.5515225
4,33.4891674,33.2462937,33.37089,34.3713538
4.04166667,33.7213395,33.6984475,33.6288883,34.4586071
4.08333333,33.8663132,33.676241,33.7308301,34.3990998
4.125,33.8729293,33.6082712,33.6407082,34.7630389
4.16666667,34.0845102,33.993988,33.8668959,34.8172652
4.20833333,34.4452569,34.3168378,34.163381,35.3031525
4.25,34.1070289,33.9621075,33.8901668,34.7565623
4.29166667,34.5028106,34.3888339,34.0898008,35.2776652
4.33333333,34.4421629,34.4081709,33.8773637,35.1112719
4.375,34.5259705,34.4356462,34.0459406,35.0713463
4.41666667,34.7233746,34.4233948,34.3052393,35.2995136
4.45833333,34.9082694,34.9088986,34.3819961,35.5409676
4.5,34.939417,34.8279129,34.4749347,35.5374764
4.54166667,35.0174072,35.0320246,34.3290153,35.3572741
4.58333333,35.2656304,35.2621907,34.5991626,35.5460747
4.625,35.3295196,35.0587154,34.9219541,35.3213208
4.66666667,35.1299684,34.8240335,34.6572551,35.1041145
4.70833333,35.3115887,35.3380752,34.7216461,35.4015885
4.75,35.6521298,35.5918109,35.1665223,35.5449733
4.79166667,35.8495745,35.8202698,35.2261002,35.6408677
4.83333333,35.7549518,35.6750932,35.4253726,35.5249712
4.875,35.7164157,35.8913433,35.2436313,35.1311783
4.91666667,36.0079052,36.0833199,35.6292734,35.5233471
4.95833333,36.1052817,36.1961184,35.7493667,35.6036151
5,35.8676265,35.9793063,35.4350974,35.4067626
5.04166667,35.9672896,35.9728002,35.5455041,35.2203717
5.08333333,36.2438199,36.3585937,35.9369815,35.6014341
5.125,36.1183659,36.3231087,35.6296168,35.5132934
5.16666667,36.2993112,36.4351356,36.0636308,35.480326
5.20833333,36.2573023,36.2664524,36.0096146,35.2486954
5.25,36.3247038,36.5754726,36.1304598,35.5128508
5.29166667,36.3507542,36.586726,36.1202623,35.5642633
5.33333333,36.2327349,36.4127892,36.2426811,35.3253253
5.375,36.4943239,36.6388322,36.4772711,35.706849
5.41666667,36.1864568,36.2990269,36.0478709,35.563575
5.45833333,36.4809138,36.7857909,36.3259848,35.8580681
5.5,36.4649906,36.569478,36.4879898,35.8578961
5.54166667,36.6320427,36.6653618,36.8494543,36.013956
5.58333333,36.4478172,36.7533643,36.4610691,36.0451848
5.625,36.4971218,36.6348946,36.5071444,35.9931269
5.66666667,36.2390771,36.6602968,36.3748322,36.1177369
5.70833333,36.2866163,36.671886,36.4784377,36.2600351
5.75,36.5123202,36.7565146,36.6317937,36.4021636
5.79166667,36.1910988,36.2582402,36.4955449,36.2344177
5.83333333,36.3436505,36.5662447,36.7051631,36.5528625
5.875,36.3963384,36.4026279,36.8882466,36.7364564
5.91666667,36.4713491,36.8215019,36.7813077,36.8347914
5.95833333,36.5315655,36.7951483,36.8759751,37.0747828
6,36.3043118,36.5027243,36.7880136,36.6300179
6.04166667,36.5727982,36.8951899,37.1121757,37.3780883
6.08333333,36.7240571,36.9148485,37.191928,37.5769561
6.125,36.4116728,36.7055215,36.7987512,36.9667035
6.16666667,36.6938576,36.8773982,37.2755465,37.3495862
6.20833333,36.5450367,36.7743631,37.0815467,37.4284214
6.25,36.5473474,36.8007431,37.103173,37.3904094
6.29166667,36.6023673,36.9910431,37.1011422,37.4862995
6.33333333,36.7223372,36.8828235,37.1907294,37.6342824
6.375,36.5982526,37.0150467,37.1620858,37.4139536
6.41666667,36.6233659,37.0248041,37.3104289,37.4297605
6.45833333,36.4165104,36.6363539,37.0857111,36.9747187
6.5,36.8604279,36.9698784,37.2297389,37.5460708
6.54166667,36.8733124,36.8579641,37.2475342,37.5563702
6.58333333,36.7431248,37.1248845,37.1619994,37.3537328
6.625,36.1755473,36.4305175,36.4709297,36.5607895
6.66666667,36.4749205,36.5701628,37.0313794,36.9401676
6.70833333,36.2538073,36.5172623,36.5667071,36.3314082
6.75,36.1497021,36.5724589,36.4921501,36.2839641
6.79166667,35.949175,36.2890023,36.0854804,36.023506
6.83333333,35.7662834,36.0747033,35.8596293,35.5322038
6.875,35.2947309,35.4505372,35.5970512,35.2989114
6.91666667,35.4621813,35.4523648,35.735639,35.2496291
6.95833333,35.1872888,35.5020482,35.1385643,34.5850748
7,35.1713795,35.2270342,35.30989,34.6417474
7.04166667,34.910697,35.1203803,34.8398167,34.5122868
7.08333333,34.5770733,34.7041994,34.7783767,33.9337326
7.125,34.5878002,34.9362539,34.4708079,33.9511929
7.16666667,34.484284,34.7881845,34.5595373,33.7731463
7.20833333,34.3013003,34.2713968,34.1379823,33.6554127
7.25,34.4115802,34.4792073,34.2531913,33.6060551
7.29166667,34.4491029,34.5898473,34.2798127,33.6994062
7.33333333,34.3629896,34.5546941,34.0337898,33.6271331
7.375,34.4052337,34.5140803,34.0769662,33.4672697
7.41666667,34.6768399,34.9063448,34.4157529,33.8352103
7.45833333,34.8176377,34.8593837,34.4001634,34.0210995
7.5,34.6710217,34.6881908,34.2880585,33.90936
7.54166667,34.8620025,35.0474246,34.3677718,34.2402017
7.58333333,35.2194008,35.273997,34.7494416,34.5981271
7.625,35.323886,35.1689043,34.8615809,34.6695944
7.66666667,35.6834171,35.6772958,35.1976641,35.2751706
7.70833333,36.3197158,36.3444314,35.9419767,35.7755315
7.75,36.6208222,36.6748208,36.1172383,36.4618062
7.79166667,36.7863762,36.8598889,36.4783955,36.4816415
7.83333333,37.0699952,37.1465889,36.5400297,37.0734182
7.875,37.1277129,37.2170086,36.7841243,37.1878369
7.91666667,37.3219123,37.3178418,36.7341191,37.3356947
7.95833333,37.6535256,37.872994,37.3085343,37.8912549
8,37.8708136,37.9256538,37.3270427,38.1971002
8.04166667,37.6128776,37.5940823,37.2078889,38.0360127
8.08333333,37.9110481,37.7488858,37.4306399,38.4537435
8.125,37.8067971,37.8579782,37.4253915,38.4194199
8.16666667,37.7267506,37.6902416,37.3225337,38.3885052
8.20833333,37.932923,37.5016917,37.4894741,38.4627414
8.25,38.5287001,38.3776747,38.0817492,39.2605014
8.29166667,38.0893807,37.8856447,37.6915202,38.7699892
8.33333333,38.0459261,38.009527,37.8064731,38.8974959
8.375,38.0573404,37.9920976,37.8001501,38.7980151
8.41666667,38.0606103,37.8570792,37.9374111,38.8047816
8.45833333,38.3622562,38.3726568,38.1035341,39.3419369
8.5,38.5948494,38.3817006,38.3884851,39.3571065
8.54166667,38.2671694,37.8999429,38.0079822,38.8574904
8.58333333,38.2735505,38.0728609,38.3049058,38.8990497
8.625,38.6180437,38.5610711,38.5301033,39.1000568
8.66666667,38.5713504,38.4263711,38.6218096,38.9653311
8.70833333,38.3662886,38.1229153,38.3261392,38.7590094
8.75,38.5889462,38.5611798,38.7325905,38.9773181
8.79166667,38.6412707,38.3192452,39.0086922,38.8767303
8.83333333,38.495278,38.3228209,38.7736821,38.7151649
8.875,38.8968259,38.6658855,39.0113443,38.9106106
8.91666667,38.9143285,38.4705699,39.1297581,38.8042307
8.95833333,38.9924213,38.9213188,39.2977046,38.9258308
9,38.9189534,38.6155035,39.1530413,38.5162826
9.04166667,39.1315154,38.8449993,39.1897382,38.6968433
9.08333333,38.9486995,38.8088592,39.4307843,38.5304127
9.125,39.1629234,38.9892948,39.3950834,38.7265488
9.16666667,39.4323773,39.2127031,39.9398141,39.1157776
9.20833333,39.2383454,39.1619982,39.69435,38.4840583
9.25,39.1045737,38.8333848,39.755526,38.2423374
9.29166667,39.7026826,39.3541828,40.2807668,38.8954893
9.33333333,39.5403571,39.1754217,40.0489358,38.5708387
9.375,39.6250185,39.2348623,40.2355299,38.8567857
9.41666667,39.2012807,38.8650128,39.7499575,38.5175301
9.45833333,39.4431294,39.1453416,39.9303571,38.6617841
9.5,39.7762461,39.6287875,40.2882123,38.9474274
9.54166667,39.482395,39.2954344,40.1456119,38.6236116
9.58333333,39.8730827,39.4770791,40.3363676,39.1166288
9.625,39.8108515,39.6032772,40.324655,39.0264705
9.66666667,39.4090451,39.2060453,39.9560114,38.8896722
9.70833333,39.6538662,39.5102142,40.1664444,39.2603136
9.75,39.5390251,39.3701852,40.0978114,39.080059
9.79166667,39.7664753,39.7397975,40.1759609,39.463082
9.83333333,39.3672055,39.1354715,39.6414952,38.9385309
9.875,39.3070678,39.0537688,39.6629487,39.0925173
9.91666667,39.4565924,39.4287842,39.9930889,39.3415942
9.95833333,39.4319907,39.3120332,39.7674398,39.3525196
10,39.4792052,39.3040055,39.503654,39.7259761
"""]
if __name__ == "__main__":
    main()
