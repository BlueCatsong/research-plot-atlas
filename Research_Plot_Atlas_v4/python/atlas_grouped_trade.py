"""多目标筛选与平行坐标  /  Selection across objectives   ·   grouped_trade
在成本与精度平面选取前沿，回看各项指标
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_grouped_trade.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  时延与精度   /   prism   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
  02  高精度饱和区   /   ember   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
  03  资源受限方案   /   mineral   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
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
        "name": "时延与精度",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "prism",
        "rows": 54,
        "cols": 4,
        "seed": 1527138361,
    },
    {
        "name": "高精度饱和区",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "ember",
        "rows": 54,
        "cols": 4,
        "seed": 1108285827,
    },
    {
        "name": "资源受限方案",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "mineral",
        "rows": 54,
        "cols": 4,
        "seed": 889727253,
    },
]
KEY = "grouped_trade"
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
        x, y = D[:, :2].T
        sel = frontIndex(D)
        n = len(D)
        if KEY == "efficiency":
            dx = max(np.ptp(x), 1e-6)
            dy = max(np.ptp(y), 1e-6)
            # Try each quadrant, avoiding the other markers and the labels already placed.
            points = np.column_stack((x / dx, y / dy))
            occupied = points.copy()
            offsets = np.array(
                [
                    [0.042, 0.056],
                    [0.042, -0.056],
                    [-0.042, 0.056],
                    [-0.042, -0.056],
                    [0, 0.081],
                    [0, -0.081],
                    [0.065, 0],
                    [-0.065, 0],
                ]
            )
            for i, (u, v) in enumerate(zip(x, y)):
                a.scatter(
                    u,
                    v,
                    s=39 + 6 * D[i, 3],
                    c=[P[i]],
                    marker=o["markers"][i % len(o["markers"])],
                    ec="white",
                    lw=0.7,
                )
                probes = points[i] + offsets
                distances = np.linalg.norm(
                    (probes[:, None, :] - occupied[None, :, :]) / [0.06, 0.056], axis=2
                )
                pos = probes[np.argmax(distances.min(axis=1) - np.arange(len(offsets)) * 0.008)]
                occupied = np.vstack([occupied, pos])
                a.text(pos[0] * dx, pos[1] * dy, f"M{i+1}", ha="center", va="center", fontsize=9)
            a.margins(0.13, 0.17)
            axes_label(a, xl, yl, "Marker area increases with energy")
        elif KEY == "ablation_board":
            a, b, c = panel(f, 1, 3, gridspec_kw={"width_ratios": [1, 1, 1.4]})
            f.subplots_adjust(left=0.072, right=0.963, top=0.835, wspace=0.45)
            idx = np.arange(n) + 1
            labs = [f"V{j}" for j in idx]
            for i in range(n):
                a.barh(i + 1, y[i] - y[0], height=0.55, color=P[0 if y[i] >= y[0] else 1])
                b.barh(i + 1, x[i], height=0.55, color=P[2])
                c.scatter(x[i], y[i], c=[P[i]], s=55, marker=o["markers"][i])
                c.annotate(
                    labs[i],
                    (x[i], y[i]),
                    xytext=(4, 6 if i % 2 == 0 else -12),
                    textcoords="offset points",
                    fontsize=8,
                )
            for ax in [a, b]:
                ax.set_ylim(n + 0.5, 0.5)
                tickText(ax, labs, True)
            c.margins(0.18)
            axes_label(a, "Gain (pp)", None, "a)  vs V1")
            axes_label(b, xl, None, "b)  Cost")
            axes_label(c, xl, yl, "c)  Trade-off")
        else:
            if KEY == "grouped_trade":
                a, b = panel(f, 1, 2)
                f.subplots_adjust(top=0.8, left=0.092, right=0.968, wspace=0.34)
            a.scatter(x, y, c=[tint(P[0], 0.55)], s=25, ec="white", lw=0.36, label="Candidates")
            a.plot(
                x[sel],
                y[sel],
                marker="o",
                ms=5.2,
                mfc="white",
                c=P[1],
                lw=1.5,
                label="Pareto front",
            )
            axes_label(a, xl, yl)
            if KEY == "grouped_trade":
                norm = (D - D.min(0)) / np.maximum(np.ptp(D, axis=0), 1e-12)
                norm[:, [0, 2, 3]] = 1 - norm[:, [0, 2, 3]]
                b.plot(np.arange(1, 5), norm.T, c=tint(grey, 0.78), lw=0.62)
                for j in sel:
                    b.plot(np.arange(1, 5), norm[j], c=P[1], lw=1.15, alpha=0.8)
                tickText(b, h)
                b.tick_params(axis="x", rotation=24)
                axes_label(b, None, "Utility (scaled)")
                f.legend(*a.get_legend_handles_labels(), ncol=2, loc="upper center")
            else:
                legend(a, 2)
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


def frontIndex(X):
    # Minimize the first column and maximize the second. Cost ties favor higher scores.
    order = np.lexsort((-X[:, 1], X[:, 0]))
    sel = []
    best = -np.inf
    for j in order:
        if X[j, 1] > best:
            sel.append(j)
            best = X[j, 1]
    return np.array(sel, dtype=int)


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
SAMPLES = ["""Latency,Accuracy,Memory,Energy
1.82247699,81.9370244,5.80761976,6.92471982
2.08220491,83.3318682,11.4097325,6.50026251
2.17437365,82.8152614,10.8850288,4.419283
2.30701993,84.4992235,6.3172606,7.73999808
2.84173242,85.7197729,7.70906632,7.35427575
2.86442062,84.9800066,9.67661235,4.86689528
2.91659047,84.6450039,7.04222037,8.39374249
3.62477115,85.5264228,12.4914675,5.17560461
3.68162155,86.8253327,7.65828646,6.84061259
4.28997369,87.4565057,10.0762787,6.62722268
4.48904127,86.5650413,13.2955124,8.09354866
5.02956012,86.4261472,11.4480582,9.99510435
5.21437627,88.8548004,9.58619248,8.56698232
5.5632023,89.3201051,12.8251684,10.3846323
6.04493268,89.7468381,10.4520943,9.14867132
7.03056379,90.5429971,10.4333773,11.2437683
7.15449228,89.1480786,11.2790722,6.7260543
7.32653958,89.6231653,12.1862495,11.4277116
7.96120393,90.8642003,12.2724755,7.390611
7.98085557,89.2768445,10.5541161,9.96925891
8.82526172,90.2895628,16.2985492,9.59345722
8.92745064,91.350822,13.7496722,11.0396671
9.17790514,92.4336262,14.2458506,10.7808122
9.77702748,91.0661641,15.8399541,12.5104194
9.84996989,92.3299727,16.2081716,10.9620982
10.1059095,91.8796997,17.3230759,10.435027
10.2083278,91.6359966,13.7574667,9.66778337
10.4371225,92.9442771,17.3371957,13.0855127
10.6322362,93.1058768,16.3307529,8.68363913
10.7430813,93.2036089,16.2353369,10.1446802
10.752491,92.9534029,18.4728402,10.4983958
11.3668366,93.2875103,17.9376361,12.6887881
11.8913814,91.792448,19.1461322,10.4034942
12.4753109,94.1892857,16.6834743,10.5559636
12.7790358,92.7875785,16.6518989,10.5833957
13.5885761,93.3256307,19.3038398,10.8811466
13.7302294,92.6779627,19.0463306,14.0661818
14.2325874,93.0273242,19.8035939,14.2811896
14.2538502,94.8344379,18.2833483,14.4260187
14.9965681,94.0678759,20.8607366,13.0751962
15.3574591,93.5559935,17.4656393,12.3301243
15.5809998,93.78508,20.1756581,14.7208541
15.7166452,93.3548045,20.9769306,15.7581363
15.9120355,93.3802121,18.958024,14.9525249
15.9365033,94.5535301,20.1265915,15.5263654
15.9432257,93.3558594,18.1349719,14.8842833
16.4270923,94.6869125,21.9449683,14.5384595
16.5170117,94.8561899,18.769715,15.6406951
17.1210992,93.6007605,19.7552044,15.6820085
17.5099294,93.5269198,20.3098414,16.2844898
17.591679,94.6369976,22.8738992,13.6013667
17.7758756,95.7930578,20.2444254,12.008611
18.0288752,93.6964013,23.443653,16.2553399
18.8083445,95.804659,23.3950108,14.2183851
""",
"""Latency,Accuracy,Memory,Energy
1.57185927,84.4659502,11.0680455,6.5869176
2.00794707,86.7219011,7.43974392,6.43468024
2.27740043,88.7429533,10.1828004,7.48736687
2.35916451,89.1946488,10.193032,8.74631268
2.52382718,87.6503538,8.51892981,5.61190289
2.59153141,89.9419947,6.79439289,4.74210819
2.67488883,89.7228852,10.0604323,5.69993926
2.70043736,88.3089379,10.7961804,8.03946695
2.92709509,90.4063422,6.70810696,8.46641338
3.0160076,90.0538164,8.68412649,6.48380854
3.41239852,91.159334,10.5103413,6.56894465
3.53608535,91.454847,9.589011,8.32562255
4.61199415,93.092439,10.9911846,9.57229647
4.80560707,92.5108079,13.6204472,7.41649893
4.96793387,93.6111122,13.8808025,5.88154531
5.07896494,92.2854155,13.775895,8.0278045
5.24284234,92.8510024,11.1423684,5.96108308
6.4080724,94.8015977,9.94042628,10.3060943
7.5870066,92.4446445,11.6498948,7.52953894
7.83902719,95.7298352,14.338293,11.8131416
7.87960479,93.413922,14.4527134,9.86543842
8.33364726,93.7417647,15.9978044,12.1344108
8.55425517,95.6829531,13.5518406,11.3165425
8.6566016,93.149974,11.026553,10.5372698
8.79652904,92.8361679,11.1937431,7.67296157
9.01619319,95.2426471,15.5963169,10.3635197
9.38917,93.3919031,17.125534,11.4906283
9.46417693,94.3352206,15.2254349,10.1994151
10.2458017,94.912618,14.5516977,9.12332529
10.3812288,95.5258467,13.5077328,9.62677222
10.7858714,93.4217296,14.0019895,9.13643744
12.0833862,95.3946712,14.4538045,13.1033635
12.4423802,93.6142104,17.3917473,10.6318061
12.4476102,94.4268096,17.3938921,9.91049685
13.202062,96.2292758,15.746357,13.9692142
13.2908515,96.0075797,16.9957069,14.4410243
13.6496571,96.3337476,17.7823042,11.0900379
13.8371327,94.3270074,20.9701668,10.808269
14.4312272,96.3452876,19.235968,10.8613889
14.5717481,94.6826037,18.6073332,11.6928735
14.6312958,96.8236891,21.2777625,15.1121627
14.6964827,95.0919276,18.4237757,14.5807848
15.2818692,95.365251,21.6527122,14.2071492
15.379503,95.3771991,18.6082704,15.1654194
15.3946075,93.6283528,17.6506827,14.0282689
15.9352576,93.7209354,19.1629246,11.7983289
16.040506,94.1990819,17.3703694,12.4236428
16.6268893,93.8286633,22.4086838,12.2567216
16.7962786,96.3624481,19.3752944,12.4824065
17.7838839,95.3870729,23.3246308,13.7463925
18.0077615,95.4224343,18.6960507,16.641163
18.2029271,95.4882191,19.5914441,13.5715977
18.4990745,96.5749202,20.0271726,16.0011373
18.5522272,94.2635839,23.8257397,12.8933745
""",
"""Latency,Accuracy,Memory,Energy
1.36578846,80.0049233,5.69548014,6.99693626
1.63273231,79.6019925,10.7753206,4.86847315
1.82670527,80.591775,8.95072463,6.36592951
2.05781047,80.0439085,9.86541512,4.05343604
2.36342152,81.0106199,7.54250986,5.60650405
2.4779065,83.0588925,10.6289223,9.00076111
2.83257269,83.4606109,8.42813004,5.54442098
2.96759832,83.9266072,7.97859705,9.05147851
3.35860451,82.5439729,12.3757253,9.39444921
4.67191401,83.8505897,10.0933652,8.17136661
4.67420891,83.9269276,12.4314873,6.85926005
5.28080586,85.6266486,12.0801087,8.88022243
5.2923724,83.9429448,10.8490946,9.21760471
5.59976837,82.9035822,11.1145996,10.1960094
6.92313304,86.156864,14.3250229,11.3955118
7.18151841,85.2135255,13.2688241,8.51199342
7.30452564,86.4210205,10.3105771,6.97265022
7.33865846,87.4439685,11.9704366,9.3835939
7.63353234,88.610133,15.9169077,7.25797179
8.16209274,88.2021876,15.3107638,11.4529986
8.41356004,85.5530552,13.0536496,11.2615076
8.71098682,88.0629841,11.533349,10.1420222
8.7506936,89.806822,12.4195545,10.5735351
9.78835406,89.4429894,12.9719474,11.0622743
9.90992377,86.7603701,12.7689195,10.8656492
10.4165107,90.741485,16.6885452,10.3154367
10.5635337,88.6542037,12.9565291,12.9547228
11.3459919,89.7349587,18.2100914,9.84842896
11.6903461,88.3871804,13.3884573,13.1189183
11.7994557,90.0874323,19.2148347,10.5134999
11.8564129,90.9710224,15.5177581,10.884699
12.054422,88.616789,18.0252489,13.8858312
12.9905903,91.0039595,19.0323022,13.8795042
13.1078295,90.7299701,17.3407535,12.895818
13.3795388,88.975299,17.1315109,13.1436954
14.1997272,92.0371326,18.6200962,11.724644
14.313884,91.5682937,16.0327903,11.2382027
15.2016205,93.1008653,21.0792478,13.5714553
15.3024404,92.2523249,18.8017718,12.5408975
15.4219543,90.263748,20.1778577,14.1778333
15.6212859,92.8007939,19.330934,11.6247377
15.8390073,89.8547263,22.1146609,13.509382
16.0818926,92.9842464,20.3728743,13.893351
16.4172069,90.3165808,17.5457456,14.2132399
16.5144773,91.6508746,21.4779263,14.1194315
16.5261414,91.7425384,23.0610458,12.6805342
16.8909125,89.8417064,18.7883658,14.2811914
17.2746089,92.4964847,22.0956805,14.0878902
17.5733144,92.3070479,22.7752897,15.6800345
18.3255633,91.0273357,19.4865525,15.0310337
18.3511973,94.2630355,24.5964092,16.8101751
18.3650137,90.4242844,22.9622437,12.4782049
18.8309983,91.5161675,22.4000194,12.5958565
18.9395692,93.94739,19.2692249,12.5796591
"""]
if __name__ == "__main__":
    main()
