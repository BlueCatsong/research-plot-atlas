"""对开雨云图  /  Split raincloud   ·   split_cloud
同一横坐标两侧排布配对条件的密度和原始点
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_split_cloud.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   fusion   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
  02  偏态长尾   /   balance   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
  03  双峰混合   /   spectrum   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html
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
        "name": "近正态组",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A_1", "A_2", "B_1", "B_2", "C_1", "C_2", "D_1", "D_2"],
        "note": "每相邻两列为同一对象组的两种条件，四个对象组依次排列。",
        "palette": "fusion",
        "rows": 32,
        "cols": 8,
        "seed": 402930386,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A_1", "A_2", "B_1", "B_2", "C_1", "C_2", "D_1", "D_2"],
        "note": "每相邻两列为同一对象组的两种条件，四个对象组依次排列。",
        "palette": "balance",
        "rows": 41,
        "cols": 8,
        "seed": 17656680,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A_1", "A_2", "B_1", "B_2", "C_1", "C_2", "D_1", "D_2"],
        "note": "每相邻两列为同一对象组的两种条件，四个对象组依次排列。",
        "palette": "spectrum",
        "rows": 48,
        "cols": 8,
        "seed": 1980390398,
    },
]
KEY = "split_cloud"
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
        horizontal = KEY == "violin_horizontal"
        split = KEY == "split_cloud"
        m = D.shape[1] // (2 if split else 1)
        for i, z in enumerate(D.T):
            pos = (i // 2 if split else i) + 1
            if split:
                side = 2 * (i % 2) - 1
                c = P[i % 2]
                kdeShape(a, pos, z, c, side, 0.33)
                a.scatter(
                    pos + side * r.uniform(0.08, 0.275, len(z)),
                    z,
                    fc=[c],
                    ec="white",
                    lw=0.35,
                    s=11,
                    alpha=0.74,
                    zorder=3,
                )
                a.plot([pos, pos + side * 0.19], [np.median(z)] * 2, c=ink, lw=1.9, zorder=4)
            elif KEY == "raincloud":
                kdeShape(a, pos + 0.055, z, P[i], 1, 0.315)
                boxGlyph(a, pos - 0.04, z, P[i], 0.112, False, False)
                a.scatter(
                    pos + r.uniform(-0.345, -0.145, len(z)),
                    z,
                    s=18,
                    ec="white",
                    fc=[P[i]],
                    lw=0.32,
                    alpha=0.8,
                )
            else:
                side = 1 if KEY == "half_violin" else 0
                kdeShape(a, pos, z, P[i], side, 0.35, horizontal)
                q = np.percentile(z, [25, 50, 75])
                loc = pos + 0.042 * side
                u, v = ([loc] * 3, q) if not horizontal else (q, [loc] * 3)
                a.plot(u, v, c=tint(P[i], -0.37), lw=3.4, solid_capstyle="round")
                a.scatter(u[1], v[1], s=30, ec=ink, fc="white", lw=0.85, zorder=4)
        labs = [v.rsplit("_", 1)[0] for v in h[::2]] if split else h
        if split:
            for i in range(2):
                a.plot(
                    [], [], c=P[i], marker="s", ls="none", ms=8, label="Condition " + str(i + 1)
                )
            legend(a, 2)
        tickText(a, labs, horizontal)
        if horizontal:
            a.set_ylim(m + 0.55, 0.45)
            axes_label(a, yl, xl)
        else:
            a.set_xlim(0.45, m + 0.55)
            axes_label(a, xl, yl)
        a.grid(False, axis="y" if horizontal else "x")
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


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def boxGlyph(a, x, y, c, w=0.48, horizontal=False, outliers=True):
    v = np.ravel(y)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    gap = 1.5 * (q3 - q1)
    lo = v[v >= q1 - gap].min()
    hi = v[v <= q3 + gap].max()

    def line(u, z, **kw):
        a.plot(*((z, u) if horizontal else (u, z)), **kw)

    line([x, x], [lo, hi], c=c, lw=1.15)
    for end in [lo, hi]:
        line([x - w * 0.22, x + w * 0.22], [end, end], c=c, lw=1.15)
    rect = (
        Rectangle((q1, x - w / 2), q3 - q1, w)
        if horizontal
        else Rectangle((x - w / 2, q1), w, q3 - q1)
    )
    rect.set(edgecolor=c, facecolor=tint(c, 0.69), linewidth=1.35, zorder=3)
    a.add_patch(rect)
    line([x - w / 2, x + w / 2], [med, med], c=tint(c, -0.4), lw=1.95, zorder=4)
    if outliers:
        out = v[(v < lo) | (v > hi)]
        line(np.full(len(out), x), out, ls="none", marker="o", mfc="white", mec=c, ms=3.8)


def kdeShape(a, i, z, c, sign=0, w=0.38, horiz=False):
    grid = np.linspace(z.min() - 0.19 * z.std(), z.max() + 0.19 * z.std(), 160)
    density = sampleKde(z, grid)
    delta = w * density / max(density.max(), 1e-12)
    u = i - delta if sign <= 0 else np.full_like(grid, i)
    v = i + delta if sign >= 0 else np.full_like(grid, i)
    (a.fill_between if horiz else a.fill_betweenx)(grid, u, v, fc=tint(c, 0.52), ec=c, lw=1.15)


def sampleKde(x, q):
    x = np.asarray(x).ravel()
    width = max(np.std(x, ddof=1) * len(x) ** (-0.2), 1.0e-10)
    return np.mean(np.exp(-0.5 * ((q[:, None] - x[None, :]) / width) ** 2), axis=1) / (
        np.sqrt(2 * np.pi) * width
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
SAMPLES = ["""A_1,A_2,B_1,B_2,C_1,C_2,D_1,D_2
3.83372673,4.35821574,4.97520338,5.50849233,6.31042662,6.67684089,5.64098229,5.83320849
3.82467137,3.96263346,4.7314455,4.40264218,3.46808293,3.9363354,5.45225704,5.71345434
3.42490532,3.97252151,4.58115923,5.01879879,6.70894912,7.11799245,5.9896043,6.43867294
3.45992259,4.13516797,4.63828303,5.39427542,6.1850644,6.40288923,5.43241095,5.2521146
4.11549832,4.5388883,3.88863172,4.11602349,4.26233817,4.67032025,5.64601977,6.58595512
4.07299066,4.34880744,4.49797776,4.41957219,4.5727599,4.65455611,5.91684953,5.96972478
4.3155854,4.52708676,4.75316261,5.11173054,5.34028744,5.59368561,5.24343835,5.84645657
4.42869056,5.00221945,4.51080088,5.10391289,5.49594359,5.62720073,5.06464984,5.22765277
3.7957976,3.8051011,4.47669527,4.85096094,5.6252906,5.41376188,6.28061435,6.90916054
4.43860021,5.05032138,4.59254757,5.23892027,4.18177768,4.77350341,5.36081565,6.03336484
4.74100167,5.22091631,4.42320806,4.88711952,5.22887348,5.56662169,5.51804052,6.15738283
5.05031831,5.62689351,3.69865216,3.86148619,5.60033391,5.85688965,5.97402208,6.2201885
4.40820465,4.84021596,4.24922704,4.31812608,3.72818896,4.21648286,5.41561503,6.03415682
4.4168705,4.37811829,4.27871607,4.4115919,6.90918447,7.61392041,5.45521891,5.99567559
3.26232439,4.02998578,3.65756424,4.03468403,6.04864201,6.45306817,5.57955714,6.24325701
3.85337954,3.83822382,4.13855029,4.41046991,5.49878696,5.78533423,5.86626699,6.269385
3.49839862,3.9624734,4.1272401,4.19984458,4.670369,5.2349269,6.17893738,6.33811419
4.01934807,4.16882582,4.87233079,4.7507806,5.9516932,6.30132918,5.8035795,6.42689595
3.73050836,4.44424526,5.03464135,5.76579594,4.72617005,5.21763333,4.5155572,4.43758534
3.78605538,4.35638418,4.29423712,4.1594231,4.0275799,4.36711559,6.49683644,6.6199589
3.75322127,3.61196933,4.3362201,4.83644868,4.19540917,4.79455321,4.67457661,5.11293619
4.13509414,4.9380902,4.48436005,5.0056718,5.13213253,5.5274242,6.28091653,6.63480219
3.37192224,4.11756297,4.26357693,5.16505834,4.3057103,4.4226041,6.81870172,7.03380928
5.02850667,4.97311676,4.51702759,4.35352732,5.77655544,6.25120009,5.08747685,5.66747131
3.81062942,3.98174152,3.66773718,4.25898235,5.89470681,6.65711782,6.43038773,6.47723534
3.50159719,3.63573979,4.22890347,4.63115213,5.39948866,5.63688895,4.80862204,5.19245316
4.6293113,5.20490173,4.53642647,4.65610901,4.0606105,4.49331809,4.65608442,4.781053
4.67980494,4.76414249,4.69843666,4.6881383,5.41341092,5.81643586,5.99175235,6.46260174
3.3160416,3.7093064,4.75885401,5.07300304,3.73564109,4.39241979,5.80042824,5.98885254
3.79145313,3.6251102,4.53013458,5.41217005,5.38092914,6.06751377,5.40644705,6.05405757
4.42629894,4.2695197,5.04771525,5.81512137,6.33329171,6.50821902,6.03744831,5.97139592
3.72286425,4.34041477,4.99238346,5.51286308,4.30759177,4.9493812,5.84684663,6.2524511
""",
"""A_1,A_2,B_1,B_2,C_1,C_2,D_1,D_2
4.35077676,5.47516604,4.44683989,4.23604249,4.47510131,5.10439097,3.91952638,4.63266138
3.92939679,4.17257923,3.4437795,4.28436871,3.86225649,4.15262991,3.86744182,4.0075262
4.36725445,4.62606527,4.32636251,5.13642966,5.02234679,5.45878669,5.17243422,5.86050541
3.62122648,4.09143879,4.4324762,4.50924129,3.50332238,4.13772716,4.28078549,4.26775438
3.97226606,4.45179564,5.0356708,5.2415433,5.05444022,5.59693022,5.61313283,6.1684588
4.29697293,4.23529389,3.50114634,3.64548992,5.13330321,5.91264101,4.66988549,5.31998325
3.23407113,3.54141194,5.19762121,6.05094129,4.71584912,4.82603778,5.0586689,5.70317371
3.70220785,4.49734569,4.73182246,5.12653399,4.36800587,4.89710292,4.75945964,5.23343019
3.51539834,3.70953658,3.35590336,3.91648163,4.44422898,4.54141657,4.24697022,4.29655732
3.39695634,3.33607314,4.7278809,5.02303855,4.49273627,4.7904448,4.58331734,5.24888075
3.20208927,3.84024619,5.30726648,5.520675,5.02587899,4.89982971,3.31182595,3.83898931
3.70080828,4.54356065,3.54264201,3.89143428,4.21920448,4.80233217,3.83705894,4.40424188
4.84048971,5.40528286,4.07084463,4.9291711,5.61288435,6.07577777,3.49109545,4.27863389
4.23104588,4.75544858,4.67674511,5.18083679,5.64068866,6.13712501,4.22604438,4.60553984
4.24930104,4.39992247,4.68354937,5.16733755,4.58784844,5.1538018,4.59543898,5.11549299
3.73766601,4.28597274,3.81419614,4.23231056,4.37069594,4.99455785,4.38879491,4.22736838
3.73441243,4.07922906,4.35670161,4.4845582,5.09036865,5.51929996,6.02157815,6.40740167
4.31318552,4.26829003,3.40975231,3.89932,3.59290544,4.33485101,5.85621303,6.75857744
3.68782731,3.97373569,6.06092434,6.29346739,3.53138403,4.13694595,6.1102902,6.62396899
3.2312816,3.46999448,3.92998358,3.96609082,4.54856658,4.6483346,4.53777903,4.72610458
4.3790233,4.53509359,2.97150138,3.13433926,3.63686506,3.80497135,3.93871651,4.20246249
3.69449329,3.96489334,4.60630437,5.19172144,3.75142522,4.23882349,4.13783036,4.54531567
4.54104807,5.08479624,3.28017113,3.62494337,4.25755245,4.38808913,6.67504901,6.95916532
3.3256181,3.6431356,4.98395049,5.87366524,4.02429089,4.41586518,3.42892244,3.51351591
4.03563861,4.72221641,3.53266444,3.59705216,4.52242557,5.17781323,4.09916099,4.24571263
3.9168178,4.23392718,5.42081606,5.62920238,4.12624411,4.86034254,4.23389878,4.44744252
3.20599509,3.70910759,3.37733539,3.80641895,3.84607296,3.5283943,4.50850958,5.19466309
3.77932449,3.89349577,3.2825914,3.19351859,3.80792443,4.44490719,5.37306097,5.22279936
3.65940128,3.7955812,4.89195004,5.35571387,4.98556699,5.02813655,3.32183947,3.71185301
4.07670718,4.47148914,3.39145077,3.23447567,6.09261313,5.95818066,4.66545338,5.04878161
4.79810862,4.90894642,4.99998064,5.43931031,5.04912396,5.15058855,4.42588153,5.08435851
3.8480091,4.3919592,4.72169761,4.72287578,4.34993417,5.12854136,3.76359447,4.30674213
3.90438579,4.23926442,4.05668733,4.22152902,4.16790132,4.75647549,4.23451527,4.49473792
4.15278456,4.78089385,3.45025316,3.97225365,4.96610792,5.26096661,3.54982853,4.11161094
3.98461997,4.23871305,3.93167745,4.68729791,4.25036249,4.4950586,4.61527395,5.1108071
4.74211588,5.05015216,5.4184214,5.69055491,3.97919019,4.41332763,3.37014213,3.97329298
4.62441437,4.95043683,3.27009356,4.2500117,4.61575356,5.18350345,7.48862653,7.83009512
3.91787789,4.34330834,3.63708299,4.24789443,3.57049126,4.0796188,4.3195337,5.13482505
4.44104324,4.50428245,3.24221996,4.31570832,3.64738355,4.33947866,3.80433599,3.91837274
3.49605876,3.76865372,3.35449937,3.66788736,4.58792179,4.68971382,5.91149778,6.42053067
3.7984838,3.89732543,4.06965045,4.24948482,4.78596962,5.14595025,3.85564565,4.23197617
""",
"""A_1,A_2,B_1,B_2,C_1,C_2,D_1,D_2
4.29092854,4.77598333,3.97308427,4.35075045,5.25145026,5.74053661,6.45840375,6.49841549
5.90706326,5.99836324,6.14751697,7.00367992,6.61889506,7.60674988,6.65494684,7.31836608
4.52498056,4.90262178,4.73998038,4.98495098,4.31423405,4.56279464,6.26833868,6.45852799
4.31178449,4.65981394,4.43121217,4.75002608,4.61999439,4.88740865,6.45579572,6.65186857
4.46669883,5.0424266,5.69531649,5.67843279,6.56767497,6.91254544,6.56787966,6.988856
4.0953561,4.46203651,5.02259219,5.5619116,5.46815862,5.75112626,5.41698821,6.08357428
4.36443086,4.84642697,4.94863707,5.21184769,5.54989399,5.55275811,5.127576,5.48788448
6.16930355,6.75617454,3.72170221,3.61206345,5.02246073,5.64389371,6.48089215,7.16427346
3.86794132,4.40244757,6.18617118,6.28860906,5.00267766,5.23877328,6.19483735,7.15006398
5.89195654,5.75130226,4.67314701,5.11389937,6.69502229,6.88182185,6.79301868,7.17011142
4.262547,5.03162955,6.48278177,6.97364389,3.99881563,4.52236568,6.45923154,6.86258958
5.75855781,6.05482901,5.91164352,6.26030589,6.16321272,6.28188996,6.46556352,7.17682237
5.58143844,6.31633973,4.18655642,5.12809782,7.05372939,7.53094301,6.0235384,6.47603281
5.80755563,5.46213739,4.90695381,4.97734471,5.12358684,5.17178087,6.43964791,7.16039107
5.42728828,5.92916381,6.1822514,6.75631135,4.96100834,5.58968738,6.59990385,6.8499649
4.23866404,4.1596944,6.22349255,6.79451577,4.25009453,4.93509154,6.37027249,7.06898755
4.49467871,5.03301015,4.34970808,4.39709533,4.79569358,4.99032348,4.55439953,4.59456449
6.01306454,5.99054806,5.18846263,5.7892651,5.98700337,6.67879748,5.16904471,5.76349754
4.61567873,4.67548038,5.95248652,5.96836422,5.04925466,5.8408174,6.69589244,7.2602844
4.37977339,4.8091843,5.06436262,5.41193417,6.15002889,6.32029568,6.33212566,6.89113623
5.94183009,6.40202233,4.2906311,4.52908473,6.86662866,7.32663649,6.49145817,6.69866975
4.40038686,4.43674151,4.1387221,4.42314881,4.28816914,4.58390293,5.02156034,5.49757254
5.98829906,5.89304739,5.90174424,6.08561848,5.4131554,6.26425143,6.4063476,6.80341417
4.27943105,4.54877351,4.22711503,5.04930108,5.05769945,5.33184921,4.98266947,4.93532152
6.07712251,6.89517666,5.76928847,6.07176117,6.04796212,6.72467175,6.66701865,7.28560234
5.47172641,5.73724074,6.05100168,6.40744356,4.35296398,4.42732335,6.28022543,6.68789645
5.68824605,6.2713445,5.15398437,5.41034496,5.81870957,6.61518655,5.07058177,5.36278572
4.25317373,4.52607747,5.65209283,5.99412106,4.40280276,4.96370839,6.53024779,7.06397673
4.29441707,4.78921592,6.1199215,6.45544637,6.52965804,6.6124721,6.38808447,6.60443771
5.93207753,6.42319146,5.26269172,5.33099375,6.19893764,6.69100097,6.69928627,6.8078214
4.40490851,4.6918086,5.59939026,5.95945871,5.22033406,5.76843404,6.19641248,7.06343918
4.57456249,5.48890362,6.15496702,6.32983531,3.88969305,3.49383025,5.04340246,5.66973002
4.46356223,4.83430815,4.28328036,4.58977817,5.70404633,5.64083947,5.24131473,5.91354136
4.15095771,4.45694491,4.71343296,5.17438316,5.22158687,5.83166929,6.24337513,6.67626187
4.31156499,5.171561,4.57469033,5.18321408,3.54365169,3.84657853,4.90322451,5.07143538
5.83965935,5.69635369,4.71685971,4.60656145,5.06550243,5.65928177,4.97137354,4.77271044
4.37345555,5.48202641,4.55444109,4.41712341,4.37806573,5.09783654,5.01535751,5.89354981
6.37316694,6.05663305,4.25932926,4.44436082,5.04328636,5.10231465,6.25364253,6.78952528
4.17278615,4.49831375,5.08824601,5.62198139,5.31758911,5.54939311,6.52995611,6.84437115
4.15146108,4.93650714,4.00657992,4.4730816,4.60478877,5.12918288,6.29872573,6.59024391
4.35424009,4.68064092,6.16683751,6.3167641,4.96156466,5.01907975,5.10356607,5.50176233
5.751155,5.62247824,4.59300463,4.57334736,4.67721965,5.05822906,6.62791322,7.08937867
4.42373134,4.21120122,3.73555375,3.97184578,4.61482826,4.3484468,4.76497226,5.38033511
4.56206062,4.82143371,6.74567491,7.26711116,5.01770594,5.28343977,6.79655939,6.76678316
4.2762481,4.57723076,6.00078063,6.36967433,6.1155836,6.7067798,6.4271863,6.8076059
4.35337673,4.72790053,6.14555773,6.63247867,4.28930577,4.61652525,6.4727169,6.51977845
4.25150826,4.9480194,5.9679212,6.29781385,5.78220208,5.87974425,4.68802007,4.95752321
4.30425207,4.70989304,3.76264175,3.78033782,6.69454119,7.71898587,6.69134931,6.73938163
"""]
if __name__ == "__main__":
    main()
