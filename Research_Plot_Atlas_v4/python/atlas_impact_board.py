"""冲击过程与峰值分析  /  Impact diagnostics   ·   impact_board
定位冲击峰、展开局部时间窗并比较累计冲量
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_impact_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  短时冲击   /   bloom   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  宽脉冲   /   coral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓冲响应   /   wash   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
        "name": "短时冲击",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": ["Time", "A", "B", "C", "D"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "bloom",
        "rows": 241,
        "cols": 5,
        "seed": 284288609,
    },
    {
        "name": "宽脉冲",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": ["Time", "A", "B", "C", "D"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "coral",
        "rows": 241,
        "cols": 5,
        "seed": 167294939,
    },
    {
        "name": "缓冲响应",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": ["Time", "A", "B", "C", "D"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "wash",
        "rows": 241,
        "cols": 5,
        "seed": 2130675533,
    },
]
KEY = "impact_board"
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
    figsize=(8.45, 5.85),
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
SAMPLES = ["""Time,A,B,C,D
0,8.45377167e-73,6.43350084e-60,1.30831011e-50,1.19048777e-43
0.0416666667,9.23057822e-71,2.79410187e-58,2.93498056e-49,1.63483612e-42
0.0833333333,9.43846367e-69,1.15273614e-56,6.3178472e-48,2.17018755e-41
0.125,9.03790389e-67,4.51762706e-55,1.30497553e-46,2.78480039e-40
0.166666667,8.10453566e-65,1.68183599e-53,2.58645528e-45,3.45433645e-39
0.208333333,6.805853e-63,5.94770887e-52,4.91900132e-44,4.14198918e-38
0.25,5.35218356e-61,1.99806016e-50,8.97673207e-43,4.80094847e-37
0.291666667,3.94160812e-59,6.3761748e-49,1.57191459e-41,5.37921484e-36
0.333333333,2.71837831e-57,1.93287899e-47,2.64124681e-40,5.82618801e-35
0.375,1.75565977e-55,5.56598348e-46,4.258517e-39,6.09991608e-34
0.416666667,1.06185405e-53,1.52255138e-44,6.58835729e-38,6.17357866e-33
0.458333333,6.01427532e-52,3.95635085e-43,9.78059463e-37,6.03981828e-32
0.5,3.19003753e-50,9.76585868e-42,1.39322973e-35,5.7119516e-31
0.541666667,1.58453664e-48,2.2899124e-40,1.90436227e-34,5.22178426e-30
0.583333333,7.37059911e-47,5.1005863e-39,2.49773155e-33,4.61452594e-29
0.625,3.21068207e-45,1.07923029e-37,3.1434844e-32,3.94193101e-28
0.666666667,1.30974221e-43,2.16920677e-36,3.79617494e-31,3.25510278e-27
0.708333333,5.00343604e-42,4.14171843e-35,4.39896479e-30,2.59832908e-26
0.75,1.78996644e-40,7.51195518e-34,4.89129787e-29,2.00492145e-25
0.791666667,5.99674298e-39,1.29425008e-32,5.21875724e-28,1.49545837e-24
0.833333333,1.88139502e-37,2.1182451e-31,5.34292943e-27,1.07826388e-23
0.875,5.52762475e-36,3.29326757e-30,5.24881347e-26,7.51535579e-23
0.916666667,1.52086661e-34,4.86374303e-29,4.94780072e-25,5.06346479e-22
0.958333333,3.91866109e-33,6.82349725e-28,4.47540783e-24,3.29776575e-21
1,9.45536488e-32,9.09360775e-27,3.88438612e-23,2.07618272e-20
1.04166667,2.13654916e-30,1.15121969e-25,3.23505396e-22,1.26352867e-19
1.08333333,4.52107274e-29,1.38443637e-24,2.5852945e-21,7.43324405e-19
1.125,8.95909432e-28,1.58154148e-23,1.98247571e-20,4.22712842e-18
1.16666667,1.66257303e-26,1.71625165e-22,1.45873057e-19,2.32373314e-17
1.20833333,2.88929151e-25,1.76918866e-21,1.02993936e-18,1.23481195e-16
1.25,4.70214483e-24,1.73244766e-20,6.97778498e-18,6.34291882e-16
1.29166667,7.16629446e-23,1.61153186e-19,4.53620704e-17,3.14956985e-15
1.33333333,1.02279196e-21,1.42400156e-18,2.82968122e-16,1.51177478e-14
1.375,1.36701717e-20,1.19529425e-17,1.69375861e-15,7.01449979e-14
1.41666667,1.71101826e-19,9.53085785e-17,9.72825347e-15,3.14615473e-13
1.45833333,2.00553075e-18,7.21908161e-16,5.36151589e-14,1.36407173e-12
1.5,2.2013952e-17,5.19427222e-15,2.83536958e-13,5.71699881e-12
1.54166667,2.26287578e-16,3.55026081e-14,1.43880227e-12,2.31618238e-11
1.58333333,2.17829865e-15,2.30509382e-13,7.00586733e-12,9.07091645e-11
1.625,1.96366834e-14,1.42170585e-12,3.27334712e-11,3.43402411e-10
1.66666667,1.65772643e-13,8.32959131e-12,1.4675455e-10,1.25669322e-09
1.70833333,1.31054396e-12,4.63586128e-11,6.31335843e-10,4.44558549e-09
1.75,9.70251527e-12,2.45092469e-10,2.6061456e-09,1.52020592e-08
1.79166667,6.72683979e-11,1.23089866e-09,1.0323008e-08,5.02515698e-08
1.83333333,4.36748923e-10,5.87228907e-09,3.92358631e-08,1.60572292e-07
1.875,2.65550186e-09,2.66124802e-08,1.43096666e-07,4.95981345e-07
1.91666667,1.51201251e-08,1.14566085e-07,5.00777928e-07,1.48092763e-06
1.95833333,8.0622854e-08,4.68510781e-07,1.68162905e-06,4.27440915e-06
2,4.02582563e-07,1.82001892e-06,5.41856866e-06,1.19259259e-05
2.04166667,1.88254671e-06,6.71622156e-06,1.67536069e-05,3.2164876e-05
2.08333333,8.24385928e-06,2.35432775e-05,4.97051533e-05,8.3858177e-05
2.125,3.38072144e-05,7.83973939e-05,0.000141502422,0.000211340491
2.16666667,0.000129832139,0.000247987121,0.000386541108,0.000514865473
2.20833333,0.000466927065,0.000745159811,0.00101320392,0.00121249117
2.25,0.00157256965,0.00212697565,0.0025483988,0.00276017845
2.29166667,0.0049598066,0.00576724509,0.00615045551,0.00607392602
2.33333333,0.0146491897,0.0148548098,0.0142434938,0.0129203892
2.375,0.0405187903,0.0363461637,0.0316515612,0.0265677914
2.41666667,0.104952635,0.0844778512,0.0674905709,0.0528091369
2.45833333,0.254579971,0.18651765,0.138089426,0.101469717
2.5,0.578294587,0.391191859,0.271110981,0.188467984
2.54166667,1.23017821,0.779385781,0.510743854,0.338386076
2.58333333,2.45064803,1.47505409,0.923269626,0.587301543
2.625,4.5718067,2.65189429,1.60148659,0.985334209
2.66666667,7.98709385,4.52894731,2.66555361,1.59801091
2.70833333,13.0672357,7.34735669,4.25716906,2.50524197
2.75,20.0203962,11.3229027,6.52414688,3.79658719
2.79166667,28.724708,16.5759041,9.59391622,5.56174199
2.83333333,38.5951367,23.0509841,13.5374689,7.87593381
2.875,48.5627816,30.4505061,18.3294056,10.7811984
2.91666667,57.2227247,38.2113475,23.813797,14.2661169
2.95833333,63.1433356,45.5494345,29.6878176,18.2481263
3,65.25,51.5782285,35.5138093,22.5633999
3.04166667,63.1433356,55.4807918,40.7648267,26.9689825
3.08333333,57.2227247,56.6906812,44.8996858,31.1600641
3.125,48.5627816,55.0267037,47.4537307,34.8021347
3.16666667,38.5951367,50.7373893,48.1245608,37.5739788
3.20833333,28.724708,44.4401516,46.8309056,39.2140996
3.25,20.0203962,36.9756437,43.7288132,39.561347
3.29166667,13.0672357,29.2246119,39.1806994,38.5810153
3.33333333,7.98709385,21.9419164,33.6857357,36.3705606
3.375,4.5718067,15.6492367,27.7900448,33.143632
3.41666667,2.45064803,10.6024091,21.9989431,29.1960408
3.45833333,1.23017821,6.82352443,16.7102806,24.8611713
3.5,0.578294587,4.17162962,12.1796562,20.4641151
3.54166667,0.254579971,2.42267708,8.51835381,16.2831384
3.58333333,0.104952635,1.33652816,5.71670362,12.5244025
3.625,0.0405187903,0.700411867,3.68133245,9.31214398
3.66666667,0.0146491897,0.348675693,2.27475045,6.69292729
3.70833333,0.0049598066,0.164885569,1.34875118,4.65003575
3.75,0.00157256965,0.0740689892,0.767360207,3.12298744
3.79166667,0.000466927065,0.0316069788,0.418924799,2.02748637
3.83333333,0.000129832139,0.0128121599,0.219453354,1.27238754
3.875,3.38072144e-05,0.00493349292,0.110310724,0.771888614
3.91666667,8.24385928e-06,0.00180459382,0.0532062446,0.452651142
3.95833333,1.88254671e-06,0.000627042851,0.0246250339,0.256593923
4,4.02582563e-07,0.000206970177,0.0109360484,0.140605683
4.04166667,8.0622854e-08,6.48949822e-05,0.00466029459,0.0744788806
4.08333333,1.51201251e-08,1.93289054e-05,0.00190561725,0.0381361782
4.125,2.65550186e-09,5.46885238e-06,0.000747699928,0.0188762167
4.16666667,4.36748923e-10,1.46986665e-06,0.000281506457,0.00903163761
4.20833333,6.72683979e-11,3.75277451e-07,0.000101699482,0.00417726292
4.25,9.70251527e-12,9.10164307e-08,3.52548182e-05,0.00186763016
4.29166667,1.31054396e-12,2.09691066e-08,1.17270176e-05,0.000807167576
4.33333333,1.65772643e-13,4.5891563e-09,3.74305349e-06,0.000337217649
4.375,1.96366834e-14,9.54066329e-10,1.14639385e-06,0.00013618543
4.41666667,2.17829865e-15,1.88415699e-10,3.36907765e-07,5.31648698e-05
4.45833333,2.26287578e-16,3.53466612e-11,9.50074259e-08,2.00628499e-05
4.5,2.2013952e-17,6.29901303e-12,2.57083049e-08,7.31870519e-06
4.54166667,2.00553075e-18,1.06632456e-12,6.67511404e-09,2.58077203e-06
4.58333333,1.71101826e-19,1.7147433e-13,1.6630806e-09,8.79708511e-07
4.625,1.36701717e-20,2.61939874e-14,3.97591656e-10,2.89868954e-07
4.66666667,1.02279196e-21,3.8009916e-15,9.1207507e-11,9.23290516e-08
4.70833333,7.16629446e-23,5.23944157e-16,2.00767434e-11,2.84281636e-08
4.75,4.70214483e-24,6.8606599e-17,4.24058046e-12,8.46122018e-09
4.79166667,2.88929151e-25,8.53374332e-18,8.59462055e-13,2.43439444e-09
4.83333333,1.66257303e-26,1.00833782e-18,1.67146568e-13,6.77052989e-10
4.875,8.95909432e-28,1.13178865e-19,3.11915949e-14,1.82023781e-10
4.91666667,4.52107274e-29,1.20675029e-20,5.58530708e-15,4.73050345e-11
4.95833333,2.13654916e-30,1.2222563e-21,9.59678773e-16,1.18839374e-11
5,9.45536488e-32,1.17598004e-22,1.58224627e-16,2.88593874e-12
5.04166667,3.91866109e-33,1.07480683e-23,2.50317741e-17,6.77466183e-13
5.08333333,1.52086661e-34,9.33154763e-25,3.79995575e-18,1.53731156e-13
5.125,5.52762475e-36,7.69608287e-26,5.53521898e-19,3.37217363e-14
5.16666667,1.88139502e-37,6.02946238e-27,7.73678329e-20,7.15042278e-15
5.20833333,5.99674298e-39,4.48724974e-28,1.03766081e-20,1.46563988e-15
5.25,1.78996644e-40,3.17230319e-29,1.33542579e-21,2.90399985e-16
5.29166667,5.00343604e-42,2.13040382e-30,1.64912456e-22,5.56211115e-17
5.33333333,1.30974221e-43,1.35907046e-31,1.9541438e-23,1.02980856e-17
5.375,3.21068207e-45,8.23597105e-33,2.22192266e-24,1.84309233e-18
5.41666667,7.37059911e-47,4.74111451e-34,2.42421265e-25,3.18868374e-19
5.45833333,1.58453664e-48,2.59262005e-35,2.53794291e-26,5.3327296e-20
5.5,3.19003753e-50,1.34675967e-36,2.54954301e-27,8.6210753e-21
5.54166667,6.01427532e-52,6.64559892e-38,2.45760564e-28,1.34724653e-21
5.58333333,1.06185405e-53,3.1150925e-39,2.27316733e-29,2.03519708e-22
5.625,1.75565977e-55,1.38707698e-40,2.01752987e-30,2.97193719e-23
5.66666667,2.71837831e-57,5.86709307e-42,1.71821656e-31,4.19514081e-24
5.70833333,3.94160812e-59,2.35742664e-43,1.40412311e-32,5.7243637e-25
5.75,5.35218356e-61,8.99800426e-45,1.10103679e-33,7.55060335e-26
5.79166667,6.805853e-63,3.26247354e-46,8.28452923e-35,9.62741856e-27
5.83333333,8.10453566e-65,1.12367469e-47,5.98140482e-36,1.1866204e-27
5.875,9.03790389e-67,3.67643586e-49,4.14388711e-37,1.41379854e-28
5.91666667,9.43846367e-69,1.14263149e-50,2.75474875e-38,1.62830969e-29
5.95833333,9.23057822e-71,3.37348029e-52,1.75721714e-39,1.81284321e-30
6,8.45377167e-73,9.46112897e-54,1.07556888e-40,1.95099988e-31
6.04166667,7.25046948e-75,2.52058035e-55,6.31713824e-42,2.02968201e-32
6.08333333,5.82338834e-77,6.37897536e-57,3.56017948e-43,2.04113872e-33
6.125,4.38005319e-79,1.53353644e-58,1.92527497e-44,1.98422446e-34
6.16666667,3.08515527e-81,3.50211234e-60,9.99040267e-46,1.8645878e-35
6.20833333,2.03501997e-83,7.59729241e-62,4.97442149e-47,1.69374739e-36
6.25,1.25705515e-85,1.56559854e-63,2.37668446e-48,1.48726446e-37
6.29166667,7.27166727e-88,3.064748e-65,1.08960687e-49,1.26241318e-38
6.33333333,3.93919675e-90,5.69904294e-67,4.79333183e-51,1.03583027e-39
6.375,1.99836749e-92,1.00670421e-68,2.02336632e-52,8.21579208e-41
6.41666667,9.49373376e-95,1.68925276e-70,8.19560271e-54,6.29918032e-42
6.45833333,4.22369693e-97,2.69265173e-72,3.18534617e-55,4.66866166e-43
6.5,1.75971549e-99,4.07716728e-74,1.18795977e-56,3.34483365e-44
6.54166667,6.86572136e-102,5.86448219e-76,4.25124554e-58,2.31648987e-45
6.58333333,2.50855657e-104,8.01297173e-78,1.45982233e-59,1.55081519e-46
6.625,8.58332652e-107,1.04004072e-79,4.81008971e-61,1.00360646e-47
6.66666667,2.75030828e-109,1.28233022e-81,1.52081262e-62,6.27827899e-49
6.70833333,8.25279634e-112,1.50190411e-83,4.61389383e-64,3.79657106e-50
6.75,2.3190755e-114,1.67100338e-85,1.34316339e-65,2.21930104e-51
6.79166667,6.10270891e-117,1.76605917e-87,3.75197082e-67,1.25404944e-52
6.83333333,1.50391895e-119,1.77307035e-89,1.00567908e-68,6.8499415e-54
6.875,3.4707251e-122,1.69098394e-91,2.58659683e-70,3.61686939e-55
6.91666667,7.50084188e-125,1.53195424e-93,6.38362583e-72,1.84608864e-56
6.95833333,1.51807704e-127,1.31839304e-95,1.51173429e-73,9.10848262e-58
7,2.87721041e-130,1.07779659e-97,3.43520661e-75,4.34423468e-59
7.04166667,5.10673641e-133,8.36992384e-100,7.49030704e-77,2.00287702e-60
7.08333333,8.48807619e-136,6.17446032e-102,1.56716865e-78,8.92625003e-62
7.125,1.32120164e-138,4.32682467e-104,3.14630783e-80,3.84554212e-63
7.16666667,1.92585218e-141,2.88026461e-106,6.06116413e-82,1.60147387e-64
7.20833333,2.62888024e-144,1.82132847e-108,1.12041841e-83,6.44697377e-66
7.25,3.36056782e-147,1.09404947e-110,1.98734738e-85,2.50879808e-67
7.29166667,4.02298612e-150,6.24278587e-113,3.38249135e-87,9.4373329e-69
7.33333333,4.51001942e-153,3.38386256e-115,5.5241945e-89,3.43167856e-70
7.375,4.7348072e-156,1.74236761e-117,8.65706318e-91,1.206251e-71
7.41666667,4.65500546e-159,8.52235575e-120,1.30179192e-92,4.09866605e-73
7.45833333,4.28580195e-162,3.95979156e-122,1.87837333e-94,1.34623582e-74
7.5,3.69520052e-165,1.74774388e-124,2.60070812e-96,4.27438373e-76
7.54166667,2.98358168e-168,7.32784119e-127,3.45517997e-98,1.31189669e-77
7.58333333,2.25596242e-171,2.91854978e-129,4.40472797e-100,3.89223921e-79
7.625,1.5974225e-174,1.10420817e-131,5.38811515e-102,1.11628007e-80
7.66666667,1.05925798e-177,3.96851117e-134,6.32446806e-104,3.09471443e-82
7.70833333,6.57775509e-181,1.35486821e-136,7.12328789e-106,8.29357446e-84
7.75,3.82514289e-184,4.39399234e-139,7.69850416e-108,2.14850652e-85
7.79166667,2.08310727e-187,1.35367477e-141,7.98365128e-110,5.38028604e-87
7.83333333,1.06235487e-190,3.9615229e-144,7.94449193e-112,1.30241028e-88
7.875,5.07366284e-194,1.10129281e-146,7.58577672e-114,3.04764252e-90
7.91666667,2.26917296e-197,2.9082801e-149,6.95029665e-116,6.89372562e-92
7.95833333,9.50402579e-201,7.29562424e-152,6.11048927e-118,1.50736256e-93
8,3.72770572e-204,1.73852716e-154,5.15487322e-120,3.18606927e-95
8.04166667,1.36920868e-207,3.93544003e-157,4.1728171e-122,6.50978228e-97
8.08333333,4.70968297e-211,8.46248504e-160,3.24123164e-124,1.28573502e-98
8.125,1.51707731e-214,1.72860325e-162,2.41579539e-126,2.45476682e-100
8.16666667,4.57633451e-218,3.35417358e-165,1.72774476e-128,4.53046497e-102
8.20833333,1.29277165e-221,6.18256284e-168,1.18568242e-130,8.08256243e-104
8.25,3.419951e-225,1.08254097e-170,7.80776142e-133,1.39389198e-105
8.29166667,8.47250741e-229,1.80058214e-173,4.93348766e-135,2.32371537e-107
8.33333333,1.96561311e-232,2.84494801e-176,2.99123764e-137,3.74464372e-109
8.375,4.27049413e-236,4.27000639e-179,1.74027205e-139,5.83326673e-111
8.41666667,8.68864851e-240,6.08801219e-182,9.71522212e-142,8.7838908e-113
8.45833333,1.65546627e-243,8.24546775e-185,5.20424436e-144,1.27860318e-114
8.5,2.95380929e-247,1.06083509e-187,2.6750505e-146,1.7991128e-116
8.54166667,4.93558433e-251,1.29650219e-190,1.31939747e-148,2.44711719e-118
8.58333333,7.72304757e-255,1.50519037e-193,6.2443706e-151,3.21754701e-120
8.625,1.131704e-258,1.65997826e-196,2.8357703e-153,4.08948665e-122
8.66666667,1.55299837e-262,1.73902638e-199,1.23572772e-155,5.02442593e-124
8.70833333,1.99573631e-266,1.73062404e-202,5.16706454e-158,5.96729987e-126
8.75,2.40175845e-270,1.63603313e-205,2.07316726e-160,6.85082758e-128
8.79166667,2.70675845e-274,1.46917744e-208,7.98167713e-163,7.60294716e-130
8.83333333,2.85669376e-278,1.25328316e-211,2.9486507e-165,8.15632771e-132
8.875,2.82339654e-282,1.01558658e-214,1.04525405e-167,8.45826178e-134
8.91666667,2.6132086e-286,7.81767302e-218,3.55541049e-170,8.47893562e-136
8.95833333,2.26501086e-290,5.71650839e-221,1.16045151e-172,8.21628156e-138
9,1.83848676e-294,3.9707906e-224,3.63440737e-175,7.69631881e-140
9.04166667,1.3974772e-298,2.62008826e-227,1.0922186e-177,6.96890502e-142
9.08333333,9.94770659e-303,1.64228171e-230,3.14959631e-180,6.09985908e-144
9.125,6.63124709e-307,9.77849876e-234,8.71504382e-183,5.16117778e-146
9.16666667,4.1396294e-311,5.53081983e-237,2.31394811e-185,4.22135227e-148
9.20833333,2.42003527e-315,2.97166353e-240,5.89531499e-188,3.33755271e-150
9.25,1.32498525e-319,1.51671001e-243,1.44121831e-190,2.55081188e-152
9.29166667,0,7.35357067e-247,3.38081875e-193,1.88452754e-154
9.33333333,0,3.38677841e-250,7.60997732e-196,1.3458613e-156
9.375,0,1.48172665e-253,1.64366836e-198,9.29120161e-159
9.41666667,0,6.15803564e-257,3.40654702e-201,6.20036452e-161
9.45833333,0,2.43113514e-260,6.77460436e-204,3.99978199e-163
9.5,0,9.11735363e-264,1.2927747e-206,2.49418797e-165
9.54166667,0,3.24803945e-267,2.36717907e-209,1.50347357e-167
9.58333333,0,1.09917436e-270,4.15918979e-212,8.76064694e-170
9.625,0,3.53349659e-274,7.01222305e-215,4.93458141e-172
9.66666667,0,1.07903507e-277,1.13441527e-217,2.68681781e-174
9.70833333,0,3.13010743e-281,1.76099355e-220,1.41416433e-176
9.75,0,8.62533005e-285,2.62308778e-223,7.19507455e-179
9.79166667,0,2.25779755e-288,3.74918821e-226,3.53870597e-181
9.83333333,0,5.61418952e-292,5.14198753e-229,1.68239287e-183
9.875,0,1.32611729e-295,6.76696849e-232,7.73186247e-186
9.91666667,0,2.9755661e-299,8.54528688e-235,3.43490383e-188
9.95833333,0,6.34234794e-303,1.03544849e-237,1.47509097e-190
10,0,1.28417237e-306,1.20392577e-240,6.12345859e-193
""",
"""Time,A,B,C,D
0,1.84924099e-62,1.70400531e-54,3.38950733e-48,3.95987585e-43
0.0416666667,3.88514416e-61,2.31742655e-53,3.27359082e-47,2.90609168e-42
0.0833333333,7.90630385e-60,3.06835401e-52,3.09028048e-46,2.09116589e-41
0.125,1.55844902e-58,3.95520869e-51,2.85139307e-45,1.47543165e-40
0.166666667,2.97553071e-57,4.96361164e-50,2.57159142e-44,1.02070711e-39
0.208333333,5.50286691e-56,6.06443909e-49,2.2669009e-43,6.92364225e-39
0.25,9.85748942e-55,7.21353153e-48,1.95320932e-42,4.60489289e-38
0.291666667,1.7103948e-53,8.35352321e-47,1.64494253e-41,3.00300379e-37
0.333333333,2.87461145e-52,9.41793926e-46,1.3540614e-40,1.92018761e-36
0.375,4.67966399e-51,1.03372862e-44,1.08946096e-39,1.20387911e-35
0.416666667,7.37909207e-50,1.10464224e-43,8.56782676e-39,7.40071247e-35
0.458333333,1.12705192e-48,1.14921479e-42,6.58590356e-38,4.46082943e-34
0.5,1.66739178e-47,1.16397919e-41,4.94818291e-37,2.63638685e-33
0.541666667,2.38937395e-46,1.14776686e-40,3.6338066e-36,1.52775633e-32
0.583333333,3.31652541e-45,1.10186046e-39,2.60833616e-35,8.68061474e-32
0.625,4.4589774e-44,1.02982627e-38,1.82999963e-34,4.83613378e-31
0.666666667,5.80684121e-43,9.37056523e-38,1.25494337e-33,2.64178557e-30
0.708333333,7.32482691e-42,8.30103152e-37,8.4116839e-33,1.41497334e-29
0.75,8.94968025e-41,7.15917189e-36,5.51096237e-32,7.43105345e-29
0.791666667,1.05918156e-39,6.01115559e-35,3.52904857e-31,3.82651964e-28
0.833333333,1.21418828e-38,4.91380141e-34,2.20888706e-30,1.9320081e-27
0.875,1.34820024e-37,3.9105846e-33,1.3513725e-29,9.56456834e-27
0.916666667,1.45002503e-36,3.02991345e-32,8.08094828e-29,4.64272799e-26
0.958333333,1.5105995e-35,2.28551045e-31,4.72318837e-28,2.20969605e-25
1,1.52431917e-34,1.67842003e-30,2.69832273e-27,1.03120088e-24
1.04166667,1.48989349e-33,1.2000036e-29,1.50673961e-26,4.71851613e-24
1.08333333,1.41054606e-32,8.35273871e-29,8.22371795e-26,2.11699118e-23
1.125,1.29351675e-31,5.66030321e-28,4.38716426e-25,9.31288169e-23
1.16666667,1.14897235e-30,3.73434939e-27,2.2876273e-24,4.01698822e-22
1.20833333,9.88552725e-30,2.39858246e-26,1.16592962e-23,1.69890254e-21
1.25,8.23839922e-29,1.49988793e-25,5.8082471e-23,7.04511047e-21
1.29166667,6.6502591e-28,9.13119085e-25,2.82815705e-22,2.86456436e-20
1.33333333,5.19980474e-27,5.41203358e-24,1.34600802e-21,1.14203863e-19
1.375,3.93811362e-26,3.12289942e-23,6.26148666e-21,4.46431098e-19
1.41666667,2.88896437e-25,1.75436504e-22,2.84703601e-20,1.71111627e-18
1.45833333,2.05281053e-24,9.59503106e-22,1.26530186e-19,6.43066719e-18
1.5,1.41288978e-23,5.10901594e-21,5.49643405e-19,2.36964879e-17
1.54166667,9.41933922e-23,2.6484549e-20,2.33374598e-18,8.56176624e-17
1.58333333,6.08254497e-22,1.33663356e-19,9.68527225e-18,3.03315207e-16
1.625,3.80454703e-21,6.56744721e-19,3.92876244e-17,1.05360164e-15
1.66666667,2.30501269e-20,3.14155938e-18,1.55770565e-16,3.58847664e-15
1.70833333,1.35268422e-19,1.46304744e-17,6.03671545e-16,1.19838191e-14
1.75,7.68904251e-19,6.63339709e-17,2.28666058e-15,3.92402532e-14
1.79166667,4.23351241e-18,2.92804695e-16,8.4661974e-15,1.25985276e-13
1.83333333,2.25778275e-17,1.25830096e-15,3.06380248e-14,3.96605942e-13
1.875,1.16631591e-16,5.26447994e-15,1.08372433e-13,1.22419352e-12
1.91666667,5.83583475e-16,2.1443263e-14,3.74681779e-13,3.70503547e-12
1.95833333,2.82841094e-15,8.50336308e-14,1.26616997e-12,1.09947687e-11
2,1.32780644e-14,3.28288014e-13,4.18222248e-12,3.19912538e-11
2.04166667,6.0378145e-14,1.23391085e-12,1.35023059e-11,9.12699598e-11
2.08333333,2.65936225e-13,4.51519998e-12,4.26083229e-11,2.55314742e-10
2.125,1.13456131e-12,1.60855032e-11,1.31421562e-10,7.00285861e-10
2.16666667,4.6884704e-12,5.57900517e-11,3.96209147e-10,1.88332928e-09
2.20833333,1.87666659e-11,1.88383703e-10,1.16753002e-09,4.96625019e-09
2.25,7.27605218e-11,6.192904e-10,3.36277109e-09,1.28405127e-08
2.29166667,2.73248146e-10,1.98202815e-09,9.46699701e-09,3.25527415e-08
2.33333333,9.93965656e-10,6.1757505e-09,2.6050308e-08,8.09178265e-08
2.375,3.50217845e-09,1.87341554e-08,7.00646846e-08,1.97220603e-07
2.41666667,1.19524765e-08,5.5327742e-08,1.84192171e-07,4.71315574e-07
2.45833333,3.9512114e-08,1.59080236e-07,4.7329166e-07,1.10439068e-06
2.5,1.26518889e-07,4.45301298e-07,1.18869989e-06,2.53737765e-06
2.54166667,3.92403804e-07,1.21354573e-06,2.91810747e-06,5.71608821e-06
2.58333333,1.17886422e-06,3.2197547e-06,7.00190201e-06,1.2625953e-05
2.625,3.43041845e-06,8.31675439e-06,1.64216375e-05,2.7345184e-05
2.66666667,9.66903539e-06,2.09145931e-05,3.7644591e-05,5.80696174e-05
2.70833333,2.63980555e-05,5.12046517e-05,8.43479227e-05,0.000120911752
2.75,6.98093287e-05,0.000122048899,0.000184727642,0.000246853619
2.79166667,0.000178816555,0.000283219248,0.000395434967,0.000494153548
2.83333333,0.000443664542,0.000639846973,0.000827377947,0.00096991968
2.875,0.00106623874,0.00140732346,0.00169207067,0.00186664211
2.91666667,0.00248202944,0.00301353462,0.00338235154,0.00352239278
2.95833333,0.00559644368,0.00628236112,0.00660852712,0.00651727338
3,0.0122227825,0.012750701,0.0126204923,0.0118234857
3.04166667,0.0258571566,0.0251947282,0.0235577389,0.0210318055
3.08333333,0.0529839321,0.0484674026,0.0429810082,0.0366825077
3.125,0.105162364,0.0907724939,0.076648786,0.0627325457
3.16666667,0.20217583,0.16550962,0.133604058,0.105190917
3.20833333,0.376487764,0.293803299,0.227624868,0.172947786
3.25,0.679086713,0.507755396,0.379057811,0.278806699
3.29166667,1.18645791,0.854312732,0.616988234,0.440699784
3.33333333,2.00785422,1.39940578,0.98159876,0.683020761
3.375,3.29127944,2.23169531,1.5264297,1.03794994
3.41666667,5.22576735,3.46489908,2.32009251,1.54657271
3.45833333,8.03689183,5.23733955,3.44682697,2.25951753
3.5,11.9723364,7.70717687,5.00517597,3.23677507
3.54166667,17.2751743,11.0419143,7.10403195,4.54632795
3.58333333,24.1445269,15.4013174,9.85544298,6.26124122
3.625,32.6864458,20.9139384,13.3638958,8.45495976
3.66666667,42.8617043,27.6489236,17.7123301,11.194742
3.70833333,54.4407261,35.5864844,22.9458422,14.5334281
3.75,66.9778371,44.5919429,29.054807,18.5000746
3.79166667,79.8162034,54.3991555,35.9598338,23.09034
3.83333333,92.1305683,64.6089037,43.5013809,28.257817
3.875,103.007577,74.7062677,51.4368184,33.9076995
3.91666667,111.55456,84.0980952,59.4471228,39.8941739
3.95833333,117.019496,92.1679083,67.1542138,46.0226966
4,118.9,98.3417102,74.148332,52.0578325
4.04166667,117.019496,102.155142,80.0230666,57.7366439
4.08333333,111.55456,103.311142,84.4140392,62.7868109
4.125,103.007577,101.718172,87.0361878,66.9478676
4.16666667,92.1305683,97.5021924,87.7143656,69.9933059
4.20833333,79.8162034,90.9902103,86.4026933,71.7509571
4.25,66.9778371,82.6683765,83.189693,72.1191046
4.29166667,54.4407261,73.1220909,78.2884059,71.0762305
4.33333333,42.8617043,62.9683403,72.0130269,68.6830992
4.375,32.6864458,52.7910554,64.7456163,65.0768936
4.41666667,24.1445269,43.0886507,56.8977849,60.4581953
4.45833333,17.2751743,34.2396958,48.8726668,55.0725237
4.5,11.9723364,26.4887432,41.0319732,49.1887983
4.54166667,8.03689183,19.9506597,33.6716544,43.0773403
4.58333333,5.22576735,14.6291004,27.0079857,36.9898853
4.625,3.29127944,10.4434125,21.1741323,31.1435792
4.66666667,2.00785422,7.25824627,16.2257484,25.7102023
4.70833333,1.18645791,4.91117509,12.1531691,20.8110456
4.75,0.679086713,3.23521828,8.89733676,16.5170979
4.79166667,0.376487764,2.07484764,6.36672667,12.853607
4.83333333,0.20217583,1.29548768,4.45305511,9.80771254
4.875,0.105162364,0.787489578,3.0442872,7.33773247
4.91666667,0.0529839321,0.466037427,2.03422441,5.3827902
4.95833333,0.0258571566,0.268510472,1.32861083,3.87172468
5,0.0122227825,0.150614268,0.84816901,2.73056749
5.04166667,0.00559644368,0.082249914,0.52924005,1.88822089
5.08333333,0.00248202944,0.0437289696,0.32278154,1.28027751
5.125,0.00106623874,0.0226343218,0.192420069,0.851151496
5.16666667,0.000443664542,0.0114059164,0.112118616,0.554831428
5.20833333,0.000178816555,0.00559573748,0.0638543928,0.354622816
5.25,6.98093287e-05,0.00267269212,0.0355459002,0.222240768
5.29166667,2.63980555e-05,0.00124281071,0.0193407781,0.136562739
5.33333333,9.66903539e-06,0.000562633377,0.0102859416,0.0822795948
5.375,3.43041845e-06,0.000247976457,0.00534687283,0.0486075244
5.41666667,1.17886422e-06,0.000106404467,0.00271669787,0.0281556979
5.45833333,3.92403804e-07,4.44502006e-05,0.00134917572,0.0159911805
5.5,1.26518889e-07,1.80780691e-05,0.000654909635,0.00890525146
5.54166667,3.9512114e-08,7.15805136e-06,0.00031072767,0.00486254109
5.58333333,1.19524765e-08,2.75931976e-06,0.000144100061,0.00260334554
5.625,3.50217845e-09,1.03555628e-06,6.53181822e-05,0.00136663262
5.66666667,9.93965656e-10,3.78364021e-07,2.89394119e-05,0.00070343372
5.70833333,2.73248146e-10,1.34589262e-07,1.25323063e-05,0.00035501444
5.75,7.27605218e-11,4.66096071e-08,5.3046653e-06,0.000175679177
5.79166667,1.87666659e-11,1.57146577e-08,2.19467725e-06,8.52405007e-05
5.83333333,4.6884704e-12,5.15820815e-09,8.87501349e-07,4.05530133e-05
5.875,1.13456131e-12,1.64837968e-09,3.50794738e-07,1.89169756e-05
5.91666667,2.65936225e-13,5.12837877e-10,1.35526058e-07,8.65230283e-06
5.95833333,6.0378145e-14,1.55334308e-10,5.11774013e-08,3.88028079e-06
6,1.32780644e-14,4.58056589e-11,1.88894512e-08,1.70626322e-06
6.04166667,2.82841094e-15,1.31502901e-11,6.81469052e-09,7.35665419e-07
6.08333333,5.83583475e-16,3.67549626e-12,2.40302685e-09,3.11004081e-07
6.125,1.16631591e-16,1.00014067e-12,8.28241134e-10,1.28914945e-07
6.16666667,2.25778275e-17,2.64954101e-13,2.79023419e-10,5.23952459e-08
6.20833333,4.23351241e-18,6.83352293e-14,9.18777187e-11,2.08800691e-08
6.25,7.68904251e-19,1.71586501e-14,2.9570961e-11,8.15874606e-09
6.29166667,1.35268422e-19,4.19455634e-15,9.30264312e-12,3.12583705e-09
6.33333333,2.30501269e-20,9.98282365e-16,2.86044084e-12,1.17425032e-09
6.375,3.80454703e-21,2.31305106e-16,8.59696714e-13,4.32520279e-10
6.41666667,6.08254497e-22,5.21772867e-17,2.52547603e-13,1.56208153e-10
6.45833333,9.41933922e-23,1.14588812e-17,7.25148449e-14,5.53162019e-11
6.5,1.41288978e-23,2.45000738e-18,2.03514933e-14,1.92066863e-11
6.54166667,2.05281053e-24,5.09984554e-19,5.58279046e-15,6.53888907e-12
6.58333333,2.88896437e-25,1.03350148e-19,1.4968975e-15,2.18276474e-12
6.625,3.93811362e-26,2.03905828e-20,3.92300158e-16,7.144327e-13
6.66666667,5.19980474e-27,3.91663073e-21,1.00491792e-16,2.29280518e-13
6.70833333,6.6502591e-28,7.32419783e-22,2.51610284e-17,7.214802e-14
6.75,8.23839922e-29,1.33343533e-22,6.15760563e-18,2.22604077e-14
6.79166667,9.88552725e-30,2.36346026e-23,1.47292638e-18,6.73431222e-15
6.83333333,1.14897235e-30,4.07839327e-24,3.44378396e-19,1.99758291e-15
6.875,1.29351675e-31,6.85163708e-25,7.87003102e-20,5.80988875e-16
6.91666667,1.41054606e-32,1.12063467e-25,1.75793445e-20,1.65684642e-16
6.95833333,1.48989349e-33,1.78442463e-26,3.83808507e-21,4.63284876e-17
7,1.52431917e-34,2.76628433e-27,8.19053375e-22,1.27018046e-17
7.04166667,1.5105995e-35,4.17503265e-28,1.70842335e-22,3.41455544e-18
7.08333333,1.45002503e-36,6.13461609e-29,3.48308828e-23,9.00024522e-19
7.125,1.34820024e-37,8.77565122e-30,6.94095376e-24,2.32608698e-19
7.16666667,1.21418828e-38,1.22218169e-30,1.35194651e-24,5.89452745e-20
7.20833333,1.05918156e-39,1.65713024e-31,2.57386374e-25,1.46461498e-20
7.25,8.94968025e-41,2.18746929e-32,4.78957837e-26,3.56820161e-21
7.29166667,7.32482691e-42,2.81119998e-33,8.71153534e-27,8.52367204e-22
7.33333333,5.80684121e-43,3.51727211e-34,1.54873748e-27,1.99643655e-22
7.375,4.4589774e-44,4.28434711e-35,2.6912039e-28,4.58496187e-23
7.41666667,3.31652541e-45,5.08074949e-36,4.57089331e-29,1.03244608e-23
7.45833333,2.38937395e-46,5.86590963e-37,7.5882434e-30,2.27955704e-24
7.5,1.66739178e-47,6.59336936e-38,1.23130916e-30,4.9349753e-25
7.54166667,1.12705192e-48,7.21512561e-39,1.95289391e-31,1.04754078e-25
7.58333333,7.37909207e-50,7.68678687e-40,3.02744235e-32,2.18026019e-26
7.625,4.67966399e-51,7.97278835e-41,4.58731751e-33,4.44935593e-27
7.66666667,2.87461145e-52,8.05081938e-42,6.79402915e-34,8.90302117e-28
7.70833333,1.7103948e-53,7.91469865e-43,9.83516609e-35,1.74674335e-28
7.75,9.85748942e-55,7.57518315e-44,1.39162326e-35,3.36025491e-29
7.79166667,5.50286691e-56,7.05856378e-45,1.92463042e-36,6.33821236e-30
7.83333333,2.97553071e-57,6.40330224e-46,2.60170889e-37,1.17222986e-30
7.875,1.55844902e-58,5.65530605e-47,3.43760319e-38,2.12574033e-31
7.91666667,7.90630385e-60,4.86264624e-48,4.4395451e-39,3.77971519e-32
7.95833333,3.88514416e-61,4.07055561e-49,5.60411308e-40,6.58960489e-33
8,1.84924099e-62,3.31741008e-50,6.91450339e-41,1.1264479e-33
8.04166667,8.52575059e-64,2.63214058e-51,8.33874677e-42,1.88805342e-34
8.08333333,3.80736464e-65,2.0332157e-52,9.82938316e-43,3.10290786e-35
8.125,1.64690693e-66,1.52905209e-53,1.13249797e-43,5.00005656e-36
8.16666667,6.90027468e-68,1.11950377e-54,1.27536438e-44,7.90009636e-37
8.20833333,2.80037659e-69,7.9798236e-56,1.40383746e-45,1.22388692e-37
8.25,1.10082741e-70,5.53764964e-57,1.51037593e-46,1.85909522e-38
8.29166667,4.19155112e-72,3.74129636e-58,1.58832353e-47,2.76893914e-39
8.33333333,1.54590584e-73,2.46083899e-59,1.63259542e-48,4.04367851e-40
8.375,5.52260578e-75,1.57582774e-60,1.64022665e-49,5.79016933e-41
8.41666667,1.91098724e-76,9.82423484e-62,1.61070068e-50,8.12937848e-42
8.45833333,6.4050757e-78,5.96284035e-63,1.54600718e-51,1.11911536e-42
8.5,2.07942607e-79,3.52348219e-64,1.45042027e-52,1.51058026e-43
8.54166667,6.53906175e-81,2.02700786e-65,1.33003142e-53,1.99923657e-44
8.58333333,1.99177432e-82,1.13528065e-66,1.19210807e-54,2.59439443e-45
8.625,5.87648399e-84,6.19035411e-68,1.04437158e-55,3.30110437e-46
8.66666667,1.67937515e-85,3.28618646e-69,8.94293646e-57,4.11845136e-47
8.70833333,4.64869041e-87,1.69837412e-70,7.48498501e-58,5.03802202e-48
8.75,1.24642532e-88,8.5455295e-72,6.12332643e-59,6.0427916e-49
8.79166667,3.23708899e-90,4.18609466e-73,4.89631755e-60,7.10667747e-50
8.83333333,8.14321218e-92,1.99638163e-74,3.82681465e-61,8.19496362e-51
8.875,1.98421898e-93,9.26920604e-76,2.92341834e-62,9.26571395e-52
8.91666667,4.68312971e-95,4.18992221e-77,2.18288167e-63,1.02721696e-52
8.95833333,1.07062039e-96,1.84388502e-78,1.59314428e-64,1.11659816e-53
9,2.37075989e-98,7.89998318e-80,1.13649023e-65,1.19009895e-54
9.04166667,5.08501651e-100,3.29520887e-81,7.92431986e-67,1.24371441e-55
9.08333333,1.05645232e-101,1.3381481e-82,5.40062438e-68,1.27441155e-56
9.125,2.12598488e-103,5.29041657e-84,3.59758974e-69,1.28041326e-57
9.16666667,4.14403276e-105,2.03629179e-85,2.34242118e-70,1.26136874e-58
9.20833333,7.82418164e-107,7.6305282e-87,1.49074728e-71,1.2183874e-59
9.25,1.43089381e-108,2.7837719e-88,9.27318129e-73,1.15393187e-60
9.29166667,2.53471202e-110,9.88728707e-90,5.63818294e-74,1.07158437e-61
9.33333333,4.34913191e-112,3.41888973e-91,3.35069782e-75,9.75717311e-63
9.375,7.22818521e-114,1.15095275e-92,1.94633257e-76,8.71110168e-64
9.41666667,1.16361337e-115,3.77219687e-94,1.10505661e-77,7.62559244e-65
9.45833333,1.81443271e-117,1.20363736e-95,6.13250185e-79,6.54523934e-66
9.5,2.74047453e-119,3.73905125e-97,3.32641582e-80,5.50844361e-67
9.54166667,4.00925251e-121,1.13081518e-98,1.763604e-81,4.54552153e-68
9.58333333,5.68137933e-123,3.32955578e-100,9.13926561e-83,3.67781572e-69
9.625,7.79824546e-125,9.54432925e-102,4.6292135e-84,2.91774709e-70
9.66666667,1.03679466e-126,2.66359986e-103,2.29186383e-85,2.26963886e-71
9.70833333,1.33518467e-128,7.23697388e-105,1.10906269e-86,1.73108067e-72
9.75,1.66549243e-130,1.91429771e-106,5.24576789e-88,1.29458118e-73
9.79166667,2.01231852e-132,4.92976717e-108,2.42520096e-89,9.49276454e-75
9.83333333,2.35506839e-134,1.2359696e-109,1.09590291e-90,6.82507709e-76
9.875,2.66970367e-136,3.01684933e-111,4.84040963e-92,4.81142641e-77
9.91666667,2.93140166e-138,7.16908792e-113,2.08967063e-93,3.32576508e-78
9.95833333,3.11774319e-140,1.65858848e-114,8.81777981e-95,2.25403536e-79
10,3.21187093e-142,3.73575025e-116,3.63685803e-96,1.49789481e-80
""",
"""Time,A,B,C,D
0,7.4567164e-58,3.68017875e-52,1.99611069e-47,1.8866142e-43
0.0416666667,7.03298305e-57,2.69878499e-51,1.18804038e-46,9.42395437e-43
0.0833333333,6.50992425e-56,1.94688886e-50,6.96942905e-46,4.64736142e-42
0.125,5.91366499e-55,1.38161658e-49,4.02979193e-45,2.26257468e-41
0.166666667,5.27207912e-54,9.64511512e-49,2.29661114e-44,1.08748329e-40
0.208333333,4.61266102e-53,6.62370217e-48,1.29006541e-43,5.16018731e-40
0.25,3.96064192e-52,4.47473869e-47,7.14258499e-43,2.41730548e-39
0.291666667,3.33752124e-51,2.97377472e-46,3.89779078e-42,1.11794595e-38
0.333333333,2.76011333e-50,1.944115e-45,2.09652986e-41,5.10426573e-38
0.375,2.2401351e-49,1.25028592e-44,1.11148346e-40,2.30074742e-37
0.416666667,1.78429199e-48,7.90988615e-44,5.80797012e-40,1.02382991e-36
0.458333333,1.39476827e-47,4.92271424e-43,2.99133578e-39,4.49790085e-36
0.5,1.06999713e-46,3.01378677e-42,1.518537e-38,1.95081076e-35
0.541666667,8.05577976e-46,1.81507226e-41,7.59810016e-38,8.35302167e-35
0.583333333,5.95219259e-45,1.07534748e-40,3.74717581e-37,3.53098012e-34
0.625,4.3160929e-44,6.26725293e-40,1.8214722e-36,1.47356784e-33
0.666666667,3.07148934e-43,3.59318126e-39,8.72690898e-36,6.07111134e-33
0.708333333,2.14512033e-42,2.02653698e-38,4.12114378e-35,2.46938871e-32
0.75,1.47027552e-41,1.12435496e-37,1.91820274e-34,9.91594066e-32
0.791666667,9.8898615e-41,6.13657224e-37,8.80016206e-34,3.93098674e-31
0.833333333,6.52869099e-40,3.29474467e-36,3.97929608e-33,1.53848206e-30
0.875,4.22966952e-39,1.740168e-35,1.77354111e-32,5.94437906e-30
0.916666667,2.68925e-38,9.04136695e-35,7.79104451e-32,2.2674815e-29
0.958333333,1.67803238e-37,4.62115478e-34,3.37341315e-31,8.53894486e-29
1,1.02757592e-36,2.32348801e-33,1.43966949e-30,3.17459161e-28
1.04166667,6.17549699e-36,1.14922181e-32,6.05585534e-30,1.16518455e-27
1.08333333,3.6422884e-35,5.59166037e-32,2.51077389e-29,4.22206361e-27
1.125,2.10824543e-34,2.67640118e-31,1.02602782e-28,1.51035148e-26
1.16666667,1.19760175e-33,1.26018743e-30,4.13266394e-28,5.334018e-26
1.20833333,6.67648834e-33,5.83703872e-30,1.64066709e-27,1.85974812e-25
1.25,3.65281929e-32,2.65964399e-29,6.41992955e-27,6.40142967e-25
1.29166667,1.96133916e-31,1.19214188e-28,2.4760504e-26,2.17531938e-24
1.33333333,1.03352653e-30,5.25661151e-28,9.41256784e-26,7.29780537e-24
1.375,5.34484331e-30,2.280118e-27,3.52676222e-25,2.41704493e-23
1.41666667,2.71264365e-29,9.729315e-27,1.3024578e-24,7.90315266e-23
1.45833333,1.35112314e-28,4.08395275e-26,4.74100665e-24,2.55116893e-22
1.5,6.60452423e-28,1.68636918e-25,1.70097092e-23,8.13020062e-22
1.54166667,3.1683457e-27,6.85011882e-25,6.01509699e-23,2.55791734e-21
1.58333333,1.49165368e-26,2.73726633e-24,2.09656244e-22,7.94501918e-21
1.625,6.89204124e-26,1.07599315e-23,7.20265129e-22,2.43627659e-20
1.66666667,3.12515922e-25,4.16078681e-23,2.43891351e-21,7.37532961e-20
1.70833333,1.39072368e-24,1.58275947e-22,8.13991424e-21,2.20424302e-19
1.75,6.07370881e-24,5.92281108e-22,2.6777047e-20,6.50370322e-19
1.79166667,2.60322379e-23,2.1802904e-21,8.68210341e-20,1.89445875e-18
1.83333333,1.09499834e-22,7.89540306e-21,2.77464004e-19,5.44794598e-18
1.875,4.52022275e-22,2.8125987e-20,8.73992619e-19,1.54669125e-17
1.91666667,1.83126262e-21,9.85631873e-20,2.71349048e-18,4.33508549e-17
1.95833333,7.28091304e-21,3.39777963e-19,8.30363518e-18,1.19954046e-16
2,2.84096233e-20,1.15225654e-18,2.50453808e-17,3.27684076e-16
2.04166667,1.08790138e-19,3.84394049e-18,7.44571555e-17,8.83728724e-16
2.08333333,4.08844346e-19,1.26147205e-17,2.18174838e-16,2.35291265e-15
2.125,1.50789425e-18,4.07241577e-17,6.3011861e-16,6.1846601e-15
2.16666667,5.4579329e-18,1.29330242e-16,1.7937395e-15,1.60490403e-14
2.20833333,1.9387862e-17,4.04037405e-16,5.03287167e-15,4.11154927e-14
2.25,6.75890067e-17,1.24169965e-15,1.39184785e-14,1.03988456e-13
2.29166667,2.31241953e-16,3.75392028e-15,3.7939106e-14,2.59649779e-13
2.33333333,7.76428755e-16,1.11641853e-14,1.01929957e-13,6.40050123e-13
2.375,2.55847403e-15,3.26619813e-14,2.69920589e-13,1.55762609e-12
2.41666667,8.27379647e-15,9.40007933e-14,7.04513965e-13,3.74227449e-12
2.45833333,2.6258691e-14,2.6613011e-13,1.81243575e-12,8.87628553e-12
2.5,8.17872736e-14,7.41190786e-13,4.59573581e-12,2.07850029e-11
2.54166667,2.50001612e-13,2.03067074e-12,1.14859497e-11,4.80498585e-11
2.58333333,7.49970714e-13,5.47296302e-12,2.82942501e-11,1.09662296e-10
2.625,2.20795501e-12,1.45103877e-11,6.86987583e-11,2.47084645e-10
2.66666667,6.37941057e-12,3.78450448e-11,1.64406509e-10,5.49613484e-10
2.70833333,1.80890311e-11,9.70985024e-11,3.87800664e-10,1.20695812e-09
2.75,5.03378286e-11,2.45069656e-10,9.01607491e-10,2.61667761e-09
2.79166667,1.37473208e-10,6.08471238e-10,2.06607411e-09,5.60055978e-09
2.83333333,3.68456377e-10,1.48615487e-09,4.66652611e-09,1.18341169e-08
2.875,9.6916675e-10,3.5707676e-09,1.03886933e-08,2.46867246e-08
2.91666667,2.50181593e-09,8.43980873e-09,2.27954187e-08,5.08410239e-08
2.95833333,6.33806398e-09,1.96235296e-08,4.93007633e-08,1.03368521e-07
3,1.57580438e-08,4.48843715e-08,1.05094293e-07,2.07484433e-07
3.04166667,3.84496515e-08,1.0099193e-07,2.20812699e-07,4.11155336e-07
3.08333333,9.20718629e-08,2.23538175e-07,4.57286498e-07,8.04358293e-07
3.125,2.16374398e-07,4.8673237e-07,9.33409319e-07,1.55351824e-06
3.16666667,4.99032961e-07,1.04256289e-06,1.87791231e-06,2.96214536e-06
3.20833333,1.12952803e-06,2.19678622e-06,3.72389909e-06,5.57595906e-06
3.25,2.50904938e-06,4.55351562e-06,7.27846709e-06,1.03622958e-05
3.29166667,5.46972921e-06,9.28494571e-06,1.40217223e-05,1.90114654e-05
3.33333333,1.17021824e-05,1.86245337e-05,2.66245467e-05,3.44348664e-05
3.375,2.45704051e-05,3.67506437e-05,4.98290381e-05,6.15749983e-05
3.41666667,5.06293311e-05,7.1337518e-05,9.19183473e-05,0.000108701019
3.45833333,0.000102385035,0.00013622115,0.000167124966,0.000189446253
3.5,0.000203196018,0.00025588486,0.000299502104,0.000325957984
3.54166667,0.000395765856,0.000472844281,0.000529027008,0.000553682028
3.58333333,0.000756494671,0.000859538221,0.000921033087,0.000928501114
3.625,0.00141911582,0.00153704205,0.00158049105,0.00153719028
3.66666667,0.00261260785,0.00270383263,0.00267318043,0.00251244192
3.70833333,0.00472035904,0.00467893879,0.00445639752,0.00405403628
3.75,0.00836989978,0.00796504851,0.00732249355,0.00645806527
3.79166667,0.0145649803,0.013338377,0.0118591481,0.0101564148
3.83333333,0.0248739045,0.0219730859,0.018930732,0.0157689082
3.875,0.0416890928,0.0356084133,0.0297852154,0.0241705216
3.91666667,0.0685717675,0.0567659214,0.0461905894,0.0365757818
3.95833333,0.11069109,0.0890217778,0.070603411,0.0546417264
4,0.175357522,0.137334085,0.106369541,0.0805894898
4.04166667,0.27263434,0.208417371,0.157953156,0.117342571
4.08333333,0.415988316,0.311145118,0.23118452,0.168677048
4.125,0.622911182,0.456946728,0.333509811,0.239375436
4.16666667,0.915409764,0.66014852,0.474217854,0.33537167
4.20833333,1.32022932,0.938190949,0.664609597,0.463870082
4.25,1.86864853,1.31163901,0.918067761,0.633416761
4.29166667,2.59567487,1.80389359,1.24997776,0.853897888
4.33333333,3.53848519,2.44051232,1.67744874,1.13643742
4.375,4.73400693,3.24806415,2.21878719,1.49316676
4.41666667,6.21562515,4.25247426,2.89268714,1.93684246
4.45833333,8.00912664,5.47686821,3.71712101,2.48029582
4.5,10.1281453,6.93899205,4.70794473,3.13570982
4.54166667,12.569532,8.64836462,5.87726717,3.91373529
4.58333333,15.3092075,10.6033988,7.23167553,4.82247773
4.625,18.2991421,12.7887972,8.7704495,5.86640729
4.66666667,21.4661011,15.1735713,10.483932,7.04526595
4.70833333,24.7126904,17.710035,12.3522467,8.35306327
4.75,27.9210217,20.3340801,14.344557,9.77726417
4.79166667,30.9590056,22.9669405,16.4190394,11.2982746
4.83333333,33.6889222,25.518507,18.5237014,12.8893229
4.875,35.9775555,27.8920786,20.5981027,14.5168129
4.91666667,37.7068805,29.9902441,22.5759528,16.1411939
4.95833333,38.784123,31.7214202,24.3884601,17.7183481
5,39.15,33.0064448,25.9682146,19.201449
5.04166667,38.784123,33.7845684,27.253308,20.5431943
5.08333333,37.7068805,34.0182137,28.1913438,21.6982719
5.125,35.9775555,33.6959834,28.7429774,22.625882
5.16666667,33.6889222,32.8335823,28.8846527,23.2921237
5.20833333,30.9590056,31.472548,28.6102708,23.6720493
5.25,27.9210217,29.6769348,27.9316253,23.7512146
5.29166667,24.7126904,27.5283183,26.8775618,23.5265904
5.33333333,21.4661011,25.1196639,25.4919437,23.0067545
5.375,18.2991421,22.5486979,23.8306261,22.2113484
5.41666667,15.3092075,19.9114374,21.9577268,21.1698455
5.45833333,12.569532,17.2964614,19.9415414,19.9197394
5.5,10.1281453,14.7803736,17.8504632,18.5043066
5.54166667,8.00912664,12.424733,15.7492428,16.9701303
5.58333333,6.21562515,10.274536,13.6958594,15.3645816
5.625,4.73400693,8.35816376,11.7391951,13.7334452
5.66666667,3.53848519,6.68856628,9.91760418,12.1188514
5.70833333,2.59567487,5.26536759,8.25837586,10.5576344
5.75,1.86864853,4.07753651,6.77800585,9.08019084
5.79166667,1.32022932,3.10627945,5.48313142,7.70986074
5.83333333,0.915409764,2.32785911,4.37194603,6.46280853
5.875,0.622911182,1.71611489,3.4358987,5.34834292
5.91666667,0.415988316,1.24454193,2.66149302,4.36958709
5.95833333,0.27263434,0.887863507,2.03202821,3.52439644
6,0.175357522,0.623098035,1.5291622,2.80641767
6.04166667,0.11069109,0.430169941,1.13421869,2.20619074
6.08333333,0.0685717675,0.29214418,0.829200323,1.71220992
6.125,0.0416890928,0.195176678,0.597505007,1.31188015
6.16666667,0.0248739045,0.128272071,0.424368419,0.992326317
6.20833333,0.0145649803,0.0829296424,0.297073549,0.741033869
6.25,0.00836989978,0.0527425327,0.204976624,0.546317114
6.29166667,0.00472035904,0.0329978521,0.139400428,0.39762598
6.33333333,0.00261260785,0.0203087814,0.0934422525,0.285711616
6.375,0.00141911582,0.0122957651,0.0617364869,0.202676896
6.41666667,0.000756494671,0.00732319766,0.0402031376,0.141939669
6.45833333,0.000395765856,0.0042906141,0.0258046162,0.0981355885
6.5,0.000203196018,0.00247292905,0.016325041,0.0669842152
6.54166667,0.000102385035,0.00140209474,0.0101795969,0.0451379276
6.58333333,5.06293311e-05,0.000782017669,0.00625642584,0.030028522
6.625,2.45704051e-05,0.000429071109,0.00379001948,0.0197219338
6.66666667,1.17021824e-05,0.000231587696,0.00226295546,0.0127875762
6.70833333,5.46972921e-06,0.000122963211,0.00133177234,0.00818559351
6.75,2.50904938e-06,6.42256353e-05,0.000772508728,0.00517291463
6.79166667,1.12952803e-06,3.300009e-05,0.000441668292,0.00322733203
6.83333333,4.99032961e-07,1.6679973e-05,0.000248890585,0.00198781143
6.875,2.16374398e-07,8.29371416e-06,0.000138242041,0.00120873172
6.91666667,9.20718629e-08,4.0567317e-06,7.5681761e-05,0.000725617674
6.95833333,3.84496515e-08,1.9519874e-06,4.08377438e-05,0.000430040131
7,1.57580438e-08,9.23955887e-07,2.17195925e-05,0.00025161314
7.04166667,6.33806398e-09,4.30228291e-07,1.13857339e-05,0.000145338559
7.08333333,2.50181593e-09,1.97069855e-07,5.88287748e-06,8.28803507e-05
7.125,9.6916675e-10,8.88004016e-08,2.99597373e-06,4.66600833e-05
7.16666667,3.68456377e-10,3.93625445e-08,1.5038538e-06,2.59335899e-05
7.20833333,1.37473208e-10,1.71642528e-08,7.44033788e-07,1.42299367e-05
7.25,5.03378286e-11,7.36275148e-09,3.628266e-07,7.70843996e-06
7.29166667,1.80890311e-11,3.10691151e-09,1.74391374e-07,4.12242934e-06
7.33333333,6.37941057e-12,1.28970721e-09,8.2617168e-08,2.17652242e-06
7.375,2.20795501e-12,5.26655802e-10,3.85775843e-08,1.1344785e-06
7.41666667,7.49970714e-13,2.11561248e-10,1.77549386e-08,5.83784547e-07
7.45833333,2.50001612e-13,8.36024242e-11,8.05420615e-09,2.96573346e-07
7.5,8.17872736e-14,3.24993835e-11,3.60118746e-09,1.48742419e-07
7.54166667,2.6258691e-14,1.2428104e-11,1.58704097e-09,7.36479666e-08
7.58333333,8.27379647e-15,4.67528547e-12,6.89366175e-10,3.60006118e-08
7.625,2.55847403e-15,1.73015452e-12,2.9514214e-10,1.73732953e-08
7.66666667,7.76428755e-16,6.29847127e-13,1.24546606e-10,8.2770908e-09
7.70833333,2.31241953e-16,2.25558353e-13,5.18026516e-11,3.89310787e-09
7.75,6.75890067e-17,7.94613942e-14,2.12369188e-11,1.80774993e-09
7.79166667,1.9387862e-17,2.75376545e-14,8.58124781e-12,8.287117e-10
7.83333333,5.4579329e-18,9.3879597e-15,3.41765958e-12,3.75052259e-10
7.875,1.50789425e-18,3.14839336e-15,1.34161091e-12,1.67572713e-10
7.91666667,4.08844346e-19,1.03867639e-15,5.1909134e-13,7.39159245e-11
7.95833333,1.08790138e-19,3.37089354e-16,1.9796135e-13,3.21881433e-11
8,2.84096233e-20,1.07617603e-16,7.44108815e-14,1.38381183e-11
8.04166667,7.28091304e-21,3.37983185e-17,2.75684224e-14,5.8732887e-12
8.08333333,1.83126262e-21,1.04419203e-17,1.00671561e-14,2.46098439e-12
8.125,4.52022275e-22,3.1735048e-18,3.62344028e-15,1.01802764e-12
8.16666667,1.09499834e-22,9.48792944e-19,1.28544896e-15,4.15751167e-13
8.20833333,2.60322379e-23,2.79046921e-19,4.49477532e-16,1.67621832e-13
8.25,6.07370881e-24,8.07340101e-20,1.54910394e-16,6.67192093e-14
8.29166667,1.39072368e-24,2.29778462e-20,5.26226302e-17,2.62176884e-14
8.33333333,3.12515922e-25,6.43332678e-21,1.76191099e-17,1.01709402e-14
8.375,6.89204124e-26,1.7718845e-21,5.81453247e-18,3.89539055e-15
8.41666667,1.49165368e-26,4.80074576e-22,1.89132018e-18,1.47286896e-15
8.45833333,3.1683457e-27,1.27954484e-22,6.06365851e-19,5.49794526e-16
8.5,6.60452423e-28,3.35487089e-23,1.91612498e-19,2.02609551e-16
8.54166667,1.35112314e-28,8.65305804e-24,5.96804864e-20,7.371275e-17
8.58333333,2.71264365e-29,2.19551761e-24,1.83214691e-20,2.64757648e-17
8.625,5.34484331e-30,5.47996435e-25,5.54380133e-21,9.38809796e-18
8.66666667,1.03352653e-30,1.34552585e-25,1.65338671e-21,3.28647181e-18
8.70833333,1.96133916e-31,3.24997379e-26,4.86027282e-22,1.13580927e-18
8.75,3.65281929e-32,7.7222023e-27,1.40820627e-22,3.87528908e-19
8.79166667,6.67648834e-33,1.80499496e-27,4.02153009e-23,1.30534707e-19
8.83333333,1.19760175e-33,4.15034608e-28,1.13197228e-23,4.34081318e-20
8.875,2.10824543e-34,9.38784985e-29,3.1405064e-24,1.42508047e-20
8.91666667,3.6422884e-35,2.08891832e-29,8.58782121e-25,4.61881834e-21
8.95833333,6.17549699e-36,4.5724639e-30,2.31465212e-25,1.47790179e-21
9,1.02757592e-36,9.84583637e-31,6.14904798e-26,4.6685656e-22
9.04166667,1.67803238e-37,2.08558764e-31,1.61008742e-26,1.45594361e-22
9.08333333,2.68925e-38,4.34588047e-32,4.15537722e-27,4.48258822e-23
9.125,4.22966952e-39,8.90841853e-33,1.05703866e-27,1.36249945e-23
9.16666667,6.52869099e-40,1.79637478e-33,2.65027361e-28,4.08852843e-24
9.20833333,9.8898615e-41,3.56341816e-34,6.54952755e-29,1.21121408e-24
9.25,1.47027552e-41,6.95360681e-35,1.5953231e-29,3.54240323e-25
9.29166667,2.14512033e-42,1.33483312e-35,3.83007041e-30,1.02281781e-25
9.33333333,3.07148934e-43,2.5206777e-36,9.06325675e-31,2.91555854e-26
9.375,4.3160929e-44,4.68253645e-37,2.11388438e-31,8.20480849e-27
9.41666667,5.95219259e-45,8.55694058e-38,4.85956724e-32,2.27949336e-27
9.45833333,8.05577976e-46,1.53825866e-38,1.10111679e-32,6.25217914e-28
9.5,1.06999713e-46,2.72028071e-39,2.45917024e-33,1.69296389e-28
9.54166667,1.39476827e-47,4.73229248e-40,5.41331408e-34,4.52571472e-29
9.58333333,1.78429199e-48,8.09846923e-41,1.17451151e-34,1.19440016e-29
9.625,2.2401351e-49,1.36335136e-41,2.51171727e-35,3.11197237e-30
9.66666667,2.76011333e-50,2.25780359e-42,5.29424025e-36,8.00469539e-31
9.70833333,3.33752124e-51,3.67822273e-43,1.09990699e-36,2.03271779e-31
9.75,3.96064192e-52,5.89472285e-44,2.25230758e-37,5.09603689e-32
9.79166667,4.61266102e-53,9.29313529e-45,4.54588932e-38,1.26127921e-32
9.83333333,5.27207912e-54,1.44123444e-45,9.04335205e-39,3.08186146e-33
9.875,5.91366499e-55,2.19877355e-46,1.77320701e-39,7.43426753e-34
9.91666667,6.50992425e-56,3.29989316e-47,3.42695863e-40,1.77046138e-34
9.95833333,7.03298305e-57,4.87183708e-48,6.52796332e-41,4.1625353e-35
10,7.4567164e-58,7.07553259e-49,1.22564859e-41,9.66167892e-36
"""]
if __name__ == "__main__":
    main()
