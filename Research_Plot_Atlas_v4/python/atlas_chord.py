"""弦图与连接权重  /  Chord view and weighted degree   ·   chord
对称非负连接的弦图与节点强度排名
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_chord.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  7 个有序节点   /   spectrum   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
  02  9 个有序节点   /   tide   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
  03  11 个有序节点   /   duo   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
参考入口  https://github.com/jokergoo/circlize  ·  https://github.com/networkx/networkx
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
        "name": "7 个有序节点",
        "x": "Node",
        "y": "Weight",
        "h": ["N1", "N2", "N3", "N4", "N5", "N6", "N7"],
        "note": "输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。",
        "palette": "spectrum",
        "rows": 7,
        "cols": 7,
        "seed": 1483438820,
    },
    {
        "name": "9 个有序节点",
        "x": "Node",
        "y": "Weight",
        "h": ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
        "note": "输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。",
        "palette": "tide",
        "rows": 9,
        "cols": 9,
        "seed": 1096952670,
    },
    {
        "name": "11 个有序节点",
        "x": "Node",
        "y": "Weight",
        "h": ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N11"],
        "note": "输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。",
        "palette": "duo",
        "rows": 11,
        "cols": 11,
        "seed": 912595912,
    },
]
KEY = "chord"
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
    figsize=(9.15, 5.1),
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
        n = len(h)
        if (
            D.shape != (n, n)
            or D.min() < 0
            or not np.allclose(D, D.T)
            or np.any(D.diagonal() != 0)
        ):
            raise ValueError("Use a symmetric nonnegative matrix with zero diagonal")
        strength = D.sum(1)
        mx = max(1e-9, D.max())
        edges = np.argwhere(np.triu(D, 1) > 0)
        t = np.linspace(0, 1, 101)
        if KEY == "arc_links":
            a.set_position([0.095, 0.491, 0.864, 0.391])
            b = f.add_axes([0.095, 0.139, 0.864, 0.263])
            a.set(xlim=(0.4, n + 0.6), xticks=[], yticks=[])
            for i, j in edges:
                x = np.linspace(i + 1, j + 1, 120)
                y = np.sqrt(np.maximum(0, (x - i - 1) * (j + 1 - x)))
                a.plot(
                    x, y, c=tint(P[(i + j) % 5], 0.12), lw=0.48 + 2.6 * D[i, j] / mx, alpha=0.78
                )
            a.set_ylim(-0.28, max([0.65, *[(j - i) * 0.54 for i, j in edges]]) + 0.15)
            a.scatter(
                np.arange(1, n + 1), np.zeros(n), s=70, fc=P[:n], ec="white", lw=1.05, zorder=4
            )
            b.bar(np.arange(1, n + 1), strength, fc=tint(P[0], 0.42), ec=P[0], width=0.625, lw=0.9)
            b.set(
                xlim=(0.4, n + 0.6),
                xticks=range(1, n + 1),
                xticklabels=h,
                ylim=(0, max(strength.max(), 1e-9) * 1.29),
            )
            for i, v in enumerate(strength):
                centerLabel(b, i + 1, v + 0.095 * strength.max(), f"{v:.2f}", 9.3)
            b.set_ylabel("Weight sum", fontsize=10)
            panelName(a, f"{n} nodes   /   {len(edges)} undirected links")
        else:
            ring = KEY == "chord"
            a.set_position([0.022, 0.133, 0.455, 0.757])
            b = f.add_axes([0.566, 0.133, 0.402, 0.757])
            a.set_aspect("equal", adjustable="box")
            a.set(xlim=(-1.253, 1.253), ylim=(-1.253, 1.253), xticks=[], yticks=[])
            ang = np.pi / 2 - np.arange(n) * 2 * np.pi / n
            xy = np.column_stack((np.cos(ang), np.sin(ang)))
            for i, j in edges:
                z = (
                    0.9 * ((1 - t[:, None]) ** 2 * xy[i] + t[:, None] ** 2 * xy[j])
                    if ring
                    else 0.94 * ((1 - t[:, None]) * xy[i] + t[:, None] * xy[j])
                )
                a.plot(
                    *z.T,
                    color=tint(P[i] if ring else P[0], 0.64 - 0.44 * D[i, j] / mx),
                    lw=0.42 + 2.62 * D[i, j] / mx,
                    alpha=0.8,
                )
            for i in range(n):
                if ring:
                    theta = np.rad2deg(ang[i])
                    a.add_patch(
                        Wedge(
                            (0, 0),
                            1,
                            theta - 145 / n,
                            theta + 145 / n,
                            width=0.103,
                            fc=P[i],
                            ec="white",
                            lw=0.92,
                            zorder=4,
                        )
                    )
                    centerLabel(a, *(1.119 * xy[i]), h[i], 9.3, "center", True)
                else:
                    a.plot(
                        *(0.94 * xy[i]),
                        "o",
                        mfc=tint(P[0], 0.94 - 0.49 * strength[i] / max(1e-9, max(strength))),
                        mec=tint(P[0], -0.25),
                        ms=24,
                        mew=1.15,
                        zorder=5,
                    )
                    centerLabel(a, *(0.94 * xy[i]), h[i], 8.75, "center", True)
            panelName(a, "Weighted connections")
            a.set_xlabel(f"{n} nodes   /   {len(edges)} undirected links", fontsize=10)
            if ring:
                idx = np.argsort(-strength, kind="stable")
                b.set_xlim(0, max(1e-8, max(strength)) * 1.32)
                rowFrame(b, [h[j] for j in idx], n, False)
                for i, j in enumerate(idx, 1):
                    b.barh(
                        i,
                        strength[j],
                        height=0.549,
                        fc=tint(P[j], 0.31),
                        ec=tint(P[j], -0.115),
                        lw=0.8,
                    )
                    centerLabel(
                        b,
                        strength[j] + 0.045 * max(strength),
                        i,
                        f"{strength[j]:.2f}",
                        9.4,
                        "left",
                    )
                panelName(b, "Node strength")
                b.set_xlabel("Sum of incident weights", fontsize=10)
            else:
                b.set(
                    xticks=range(1, n + 1),
                    yticks=range(1, n + 1),
                    xticklabels=h,
                    yticklabels=h,
                    xlim=(0.5, n + 0.5),
                    ylim=(n + 0.5, 0.5),
                )
                b.tick_params(length=0, pad=5, labelsize=8.75)
                for i in range(n):
                    for j in range(n):
                        v = D[i, j]
                        col = tint(P[0], 0.965 - 0.53 * v / mx)
                        b.add_patch(
                            Rectangle((j + 0.5, i + 0.5), 1, 1, ec="white", fc=col, lw=0.85)
                        )
                        if v > 0:
                            centerLabel(b, j + 1, i + 1, f"{v:.2f}", min(9.4, 84 / n))
                panelName(b, "Adjacency weights")
                b.set_xlabel("Empty cells = no link", fontsize=10)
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


def centerLabel(ax, x, y, text, sz=9.4, ha="center", bold=False):
    return ax.text(
        x,
        y,
        text,
        va="center",
        ha=ha,
        color="k",
        fontsize=sz,
        fontweight="bold" if bold else "normal",
        zorder=9,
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
SAMPLES = ["""N1,N2,N3,N4,N5,N6,N7
0,0,0,0,0,0,0
0,0,0.88,0,0,0.75,0
0,0.88,0,0,0.78,0.58,0
0,0,0,0,0,0.53,0.91
0,0,0.78,0,0,0,0
0,0.75,0.58,0.53,0,0,0.61
0,0,0,0.91,0,0.61,0
""",
"""N1,N2,N3,N4,N5,N6,N7,N8,N9
0,0.89,0,0.75,0.88,0,0.69,0.81,0.53
0.89,0,0,0,0.73,0.7,0.98,0,0
0,0,0,0.86,0.88,0.89,0,0.8,0.84
0.75,0,0.86,0,0,0,0.67,0,0.53
0.88,0.73,0.88,0,0,0,0.59,0.93,0.55
0,0.7,0.89,0,0,0,0.59,0.98,0.73
0.69,0.98,0,0.67,0.59,0.59,0,0.96,0
0.81,0,0.8,0,0.93,0.98,0.96,0,0.53
0.53,0,0.84,0.53,0.55,0.73,0,0.53,0
""",
"""N1,N2,N3,N4,N5,N6,N7,N8,N9,N10,N11
0,0.96,0.85,0,0.97,0,0.85,0,0.52,0,0.79
0.96,0,0,0,0,0.93,0.62,0.7,0.64,0,0.77
0.85,0,0,0,0,0,0,0,0.77,0,0
0,0,0,0,0,0.81,0.77,0,0,0,0
0.97,0,0,0,0,0.67,0,0,0.88,0.92,0
0,0.93,0,0.81,0.67,0,0,0.62,0.55,0.6,0
0.85,0.62,0,0.77,0,0,0,0.55,0,0.63,0
0,0.7,0,0,0,0.62,0.55,0,0.59,0.95,0.81
0.52,0.64,0.77,0,0.88,0.55,0,0.59,0,0,0.91
0,0,0,0,0.92,0.6,0.63,0.95,0,0,0
0.79,0.77,0,0,0,0,0,0.81,0.91,0,0
"""]
if __name__ == "__main__":
    main()
