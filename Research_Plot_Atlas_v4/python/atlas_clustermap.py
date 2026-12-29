"""聚类热图  /  Cluster map   ·   clustermap
行列层次聚类
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_clustermap.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  正相关样本   /   tide   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  02  负相关样本   /   thermal   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  03  非线性样本   /   mist   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
参考入口  https://seaborn.pydata.org/examples/  ·  https://github.com/slandarer/matlab-special-heatmap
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
        "name": "正相关样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "tide",
        "rows": 240,
        "cols": 5,
        "seed": 1707006863,
    },
    {
        "name": "负相关样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "thermal",
        "rows": 320,
        "cols": 5,
        "seed": 2092403253,
    },
    {
        "name": "非线性样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "mist",
        "rows": 420,
        "cols": 5,
        "seed": 196131491,
    },
]
KEY = "clustermap"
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
    figsize=(8.65, 6.86),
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
        if KEY == "dendrogram":
            T, order = treeOrder(D)
            plotTree(a, T, order, P[0])
            tickText(a, [f"S{i+1}" for i in order])
            a.grid(False, axis="x")
            axes_label(a, xl, yl)
        elif KEY in ("calendar_heatmap", "matrix_heatmap", "matrix_tracks", "hyperparam"):
            if KEY == "calendar_heatmap":
                displayHeat(f, a, D.T, cm, "Count")
                tickText(a, h, True)
                a.set_xticks(range(1, len(D) + 1))
            elif KEY == "hyperparam":
                displayHeat(f, a, D[:, 1:], cm, "Validation", [0.68, 0.96], "%.2f")
                tickText(a, h[1:])
                tickText(a, [str(int(d)) for d in D[:, 0]], True)
            else:
                track = KEY == "matrix_tracks"
                if track:
                    a.set_position([0.113, 0.148, 0.637, 0.58])
                    top = f.add_axes([0.113, 0.749, 0.637, 0.142], sharex=a)
                    side = f.add_axes([0.763, 0.148, 0.16, 0.58], sharey=a)
                    top.bar(np.arange(1, D.shape[1] + 1), D.sum(0), color=P[0], width=0.77)
                    side.barh(np.arange(1, D.shape[0] + 1), D.sum(1), color=P[1], height=0.77)
                    top.tick_params(labelbottom=False)
                    side.tick_params(labelleft=False)
                    top.grid(False)
                    side.grid(False)
                    top.set_title("Column sums", loc="left")
                    side.set_title("Row sums")
                displayHeat(f, a, D, cm, "Count", None, "%.0f", not track)
                tickText(a, h)
                tickText(a, [f"C{i+1}" for i in range(len(D))], True)
            axes_label(a, xl, yl)
        else:
            F = D[:, 1:7] if KEY == "feature_corr" else D
            labs = h[1:7] if KEY == "feature_corr" else h
            M = np.corrcoef(F.T)
            m = len(M)
            if KEY == "partial_corr":
                Q = np.linalg.pinv(M)
                M = -Q / np.sqrt(np.outer(np.diag(Q), np.diag(Q)))
                np.fill_diagonal(M, 1)
            if KEY == "triangular_heatmap":
                M[np.triu_indices(m, 1)] = np.nan
            if KEY == "bubble_corr":
                ii, jj = np.tril_indices(m)
                im = a.scatter(
                    jj + 1,
                    ii + 1,
                    c=M[ii, jj],
                    s=44 + 1110 * abs(M[ii, jj]),
                    cmap=div,
                    vmin=-1,
                    vmax=1,
                    ec=grey,
                    lw=0.45,
                )
                for i, j in zip(ii, jj):
                    v = M[i, j]
                    if abs(v) > 0.54:
                        rgb = div((v + 1) / 2)
                        clr = "white" if np.dot(rgb[:3], [0.299, 0.587, 0.114]) < 0.56 else ink
                        a.text(
                            j + 1,
                            i + 1,
                            f"{v:.1f}",
                            color=clr,
                            ha="center",
                            va="center",
                            fontsize=8.4,
                        )
                f.colorbar(im, ax=a, label="Pearson r", shrink=0.9)
                a.set(xlim=(0.5, m + 0.5), ylim=(m + 0.5, 0.5), aspect="equal")
                a.grid(False)
            else:
                clustered = KEY == "clustermap"
                if clustered:
                    T, order = treeOrder(F.T)
                    M = M[order][:, order]
                    labs = [labs[i] for i in order]
                    a.set_position([0.25, 0.185, 0.545, 0.574])
                    top = f.add_axes([0.25, 0.771, 0.545, 0.159])
                    left = f.add_axes([0.09, 0.185, 0.152, 0.574])
                    plotTree(top, T, order, P[0])
                    plotTree(left, T, order, P[0], True)
                    top.set_axis_off()
                    left.set_axis_off()
                    a.yaxis.tick_right()
                displayHeat(
                    f,
                    a,
                    M,
                    div,
                    "Partial r" if KEY == "partial_corr" else "Pearson r",
                    [-1, 1],
                    "%.2f",
                    not clustered,
                )
            tickText(a, labs)
            tickText(a, labs, True)
            a.tick_params(axis="x", rotation=24)
            a.tick_params(length=0)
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


def displayHeat(f, a, M, cm, label, lim=None, fmt=None, bar=True, reverse=True):
    bounds = lim if lim is not None else [np.nanmin(M), np.nanmax(M)]
    im = a.imshow(
        M,
        origin="upper" if reverse else "lower",
        cmap=cm,
        aspect="auto",
        interpolation="nearest",
        vmin=bounds[0],
        vmax=bounds[1],
        extent=(
            (0.5, M.shape[1] + 0.5, M.shape[0] + 0.5, 0.5)
            if reverse
            else (0.5, M.shape[1] + 0.5, 0.5, M.shape[0] + 0.5)
        ),
    )
    a.grid(False)
    if bar:
        f.colorbar(im, ax=a, pad=0.028, shrink=0.89, label=label)
    if fmt is not None:
        for i, j in np.ndindex(M.shape):
            v = M[i, j]
            if np.isfinite(v):
                rgb = im.cmap(im.norm(v))
                clr = "#162837" if np.dot(rgb[:3], [0.299, 0.587, 0.114]) > 0.56 else "white"
                a.text(j + 1, i + 1, fmt % v, color=clr, ha="center", va="center", fontsize=9.3)
    return im


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def treeOrder(X, mode="average"):
    Z = cluster.hierarchy.linkage(X, method=mode)
    return Z, cluster.hierarchy.leaves_list(Z)


def plotTree(ax, T, order, c, side=False):
    n = len(order)
    pos = np.zeros(2 * n)
    pos[order] = np.arange(1, n + 1)
    level = np.zeros(2 * n)
    for j, row in enumerate(T):
        left, right = map(int, row[:2])
        d = row[2]
        u = [pos[left], pos[left], pos[right], pos[right]]
        z = [level[left], d, d, level[right]]
        ax.plot(*((z, u) if side else (u, z)), c=c, lw=1.55)
        pos[n + j] = (pos[left] + pos[right]) / 2
        level[n + j] = d
    if side:
        ax.set_ylim(n + 0.5, 0.5)
        ax.set_xlim(max(level) * 1.05, 0)
    else:
        ax.set_xlim(0.5, n + 0.5)
        ax.set_ylim(0, max(level) * 1.07)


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
SAMPLES = ["""Current,Speed,Load,Torque,Force
-0.279940394,0.147573324,0.202872942,-1.04393514,0.452100675
0.551126553,-0.239284311,-0.235198288,-1.58218177,0.132719093
-0.529888122,-1.07806093,0.0231560334,1.01946925,-0.885260654
0.174826432,0.818822242,0.826282108,1.27081091,0.442733594
-1.0985938,-0.611982213,1.43959326,-1.650037,-0.899287683
-1.1324282,-1.79285311,2.56597079,0.397776062,-1.01091636
-0.0592654601,-0.594974922,-0.483409656,2.31198829,-0.481634887
0.871559666,1.11269659,-1.59643652,0.671488979,0.428280142
-0.713865358,-0.755606538,0.494348739,-0.596961551,-0.629062202
-0.186712633,-0.486189349,-0.199246688,1.53969715,-1.08206323
0.406705308,1.22566761,0.140380066,0.323057637,1.95772434
-0.11039442,-0.269133291,0.280098499,-1.64892665,-0.611422652
-0.616604715,-0.996113396,0.912294332,0.159891757,-0.11727896
0.0261520091,0.0424288275,0.756750654,1.57252308,0.0812220045
-0.0172288841,-0.21340281,0.427932299,0.985082296,0.24173208
-0.869543081,-0.791525628,0.657871163,0.550727958,-0.509685191
0.789034558,-0.115624204,-0.430787815,0.578420191,-0.292317813
0.00476353542,1.03135294,0.440319415,2.2994407,0.919140291
1.53631299,0.302549321,-1.07470374,0.687102518,0.0962687227
0.0895631519,0.440006017,-0.349911845,0.125653417,0.509287546
-0.263977427,0.0943712376,0.608624514,-1.01535865,0.307659712
-1.07278847,0.353590313,0.334481071,1.61658839,0.416353462
-0.390378637,-0.643631209,-0.120665368,-0.26199272,-0.212241938
3.05999745,2.37583073,-1.72503481,0.501739649,1.35920393
-1.58283388,-1.78994365,0.710619754,0.257148599,-1.31334326
-0.234758983,0.55154275,0.644370663,-0.615392759,1.33080795
0.368160693,-0.343398469,0.67155909,-0.893376093,-0.0244150541
-0.493421908,-0.213172312,0.681648964,-1.42295124,-0.0536196707
-0.0385973988,0.538051649,0.546409665,-0.259476027,0.735291726
0.0653457941,0.165394233,-0.382645633,-0.322781278,0.673312491
1.19339517,0.693867891,-0.496567822,-0.665680534,1.10179112
-0.556399694,-1.27377291,1.04966346,-1.34816147,-0.647511448
0.92843448,-0.081272916,-0.551001596,-0.41209818,-0.562457726
1.64691333,0.653551063,-1.84199212,0.711222333,0.272453797
0.816160486,1.55361296,-2.09526375,-0.533713801,1.49737045
0.665886137,-0.329274117,-0.310626694,0.270402401,-0.0568667414
0.606432646,0.534365558,-0.491788319,-2.31617257,1.13644265
0.285557669,0.660930077,0.726760126,0.734653533,0.136933782
-0.0448830878,-1.29710352,-0.650424465,-0.128240784,-1.7567433
-1.90417518,-0.533267052,0.331329314,-0.166482937,0.119882767
0.166826806,-0.0226946487,0.215779298,1.96157234,0.147545063
-2.86149407,-1.97315322,2.42100561,-1.45710392,-1.20262486
0.117653986,0.190258914,1.22038386,-1.09741274,0.284703466
1.21254059,1.67818068,-0.965896532,-0.31495501,1.44237241
-0.898455752,-0.742005014,1.12649498,0.733628896,-0.601257818
-1.40719824,0.532230594,0.192331364,0.543143482,0.127706676
-0.55372516,-0.0621406398,-0.242787134,-1.1255885,0.204283453
-0.136355062,-0.199801213,1.07300655,3.30551167,-0.518828922
-0.0808152681,-2.28784726,-0.332881193,0.197018728,-1.8741362
0.687999744,0.826541318,-0.581478963,-0.894586311,0.375306318
1.32001089,0.281409954,-1.3510367,-0.412131776,0.47712808
0.221424997,0.916173451,0.924978008,1.30131579,1.06864527
-0.68694291,-1.17124658,-0.19888295,-0.945351422,-1.23210921
-0.43694931,-0.0704190222,1.47881143,-0.689669418,-0.644057867
-0.333383697,-0.358484153,1.04486438,0.0613950224,0.10663146
-1.82757637,-1.4164061,1.32563559,-0.735584582,-1.51035842
-0.784726614,-0.135749358,0.650021949,0.980208242,0.278836277
0.606971436,0.733018361,0.019385026,0.727147192,0.0544121875
-0.442923879,-0.298592998,0.314694982,1.12481176,-0.215471256
-0.19887609,-0.710148831,0.211430167,0.564810278,-0.849364948
-0.99188309,-1.19664997,1.62708377,0.819325284,-0.912460241
0.738148871,0.134276581,-1.847487,0.550167713,-0.0482287202
-0.273702635,-0.602395868,0.51310661,-0.146318193,-0.301323378
-1.1570295,0.394561986,0.1263581,0.155989789,-0.481040039
0.754679359,0.823086871,-1.74607248,0.791192425,0.928874886
0.144113107,-0.129373173,0.0739885734,-0.70161251,-0.710342547
-0.330403502,-0.314990015,-0.491700439,2.12632699,-0.535209115
-0.529424623,0.093398077,0.378572277,-1.07394783,0.283728891
-0.28927998,-0.948238654,0.838146886,-0.583237643,-0.192574493
-0.49599935,0.434251915,-0.464912084,-1.87475058,0.416502992
0.294715414,-1.82459605,-0.158240141,-0.506230688,-1.66800987
-0.0779236312,0.137061517,-0.560687542,-1.60237131,-0.330749644
-0.852445349,-0.64063094,0.0976147295,0.449946586,-0.987600952
-1.73240155,-1.51998934,1.10971053,0.299992602,-0.698569374
0.98766572,0.498426056,-1.00818883,0.171467929,0.67896208
0.280908199,-0.408210268,-1.18975293,0.0823228968,0.101383778
-1.04061721,0.298084498,-0.00225542088,1.10003786,-0.324990376
0.53618315,1.6677914,-1.02096807,0.350133863,2.21343486
-0.550499068,-0.968453577,0.841923393,0.0524997689,-1.1074415
-0.817029666,-0.702502727,0.600503565,-0.0639620515,-0.798689039
0.00786795375,0.512877041,-0.100817656,0.635387815,0.362508378
-1.22518073,-0.948719545,0.535179634,-0.0425778315,-1.34086197
-0.386180791,1.17177178,0.0810617352,-1.58619578,1.61854783
-0.925759428,-1.66150646,0.538416979,-0.0637404469,-2.41906826
1.97192383,0.584602277,-1.76144845,-0.486209285,0.610031638
-1.81810889,-0.955506466,0.885489976,-0.539307823,-1.32165908
2.34243797,1.59432268,-1.33620824,0.793230679,1.68431519
0.466358603,0.381335965,0.0834405286,-2.00810106,0.94384385
0.311267997,0.703081869,0.825866821,0.0368762636,0.32168519
1.42445304,1.11599913,-1.66043225,0.598485058,1.21986837
0.0985302285,-0.57273313,0.182801302,0.401960699,-0.567084418
0.011773267,-0.673141198,-0.441970454,-0.603418459,-0.477927663
-0.485522851,-0.653360187,0.334195501,-1.38562351,-0.740673469
0.320083943,1.14574164,-1.03389739,-3.10114717,1.45062304
2.10214845,2.31904597,-1.26518017,-1.2061526,2.44151495
0.0778671674,1.11951952,-0.433544786,-1.19673856,1.38097986
0.605494918,0.873094358,0.148043046,0.146469837,1.58056058
-0.43581044,-0.419412197,0.165112463,-0.330562091,-0.46099153
-1.1568564,0.318780446,-0.0865070226,0.606433402,0.672354718
-0.452277469,0.5423954,1.0724927,0.768647864,1.08221403
-0.569046613,0.549213053,-0.0469928456,-0.564119279,-0.138762607
-1.2052721,-1.45048494,1.1955776,-0.362820728,-1.06438111
0.32325826,0.0432476185,-0.196563776,0.315158595,0.411328371
2.01379602,2.42135152,-1.82094539,-0.874210308,2.31979381
0.914372693,0.429604498,0.0193545508,0.307193334,0.193577426
-0.28502741,0.0302240666,0.582486572,-0.836248826,-0.0183783607
-0.12809991,-0.119795649,0.12412681,-1.29504033,-0.503204062
1.95431288,1.28512883,-3.20244216,-0.341773057,1.31315816
0.171705377,-0.262463456,-1.25705139,0.00790056624,-0.334667733
-0.308436464,-1.02801365,0.223692189,-0.435915495,-0.907025961
0.422319508,-0.50363435,-0.346137743,-0.397357769,-0.459513994
0.883687734,1.08055648,-1.34777054,-0.383954167,0.797196355
-0.143933184,0.861918441,-0.292467994,-0.88918047,1.13146109
1.45643838,0.973962186,-0.207482847,-0.667660773,0.856821216
-1.98809233,-1.5138266,0.915073105,-1.13891789,-1.2752937
0.916186552,0.705540804,-0.946603553,-0.971639146,-0.230704606
-0.235665407,0.0427267295,0.19336097,-0.593008134,0.0962643067
1.01479715,-0.00789026582,-0.221712606,0.201094734,0.223647958
-1.08653685,-1.16680557,1.02314131,1.49241114,-0.48367645
-0.486970251,-0.266337832,0.429132749,-0.774364578,-0.339597649
1.84544546,1.66472726,-0.788370841,-0.208990032,2.07174357
0.432441498,-0.475680148,-0.600630709,-0.409482654,-0.102966794
0.345942604,0.676205824,-0.410190517,-0.230622139,0.730581764
0.111914573,0.256307804,0.0243844848,0.472786386,0.47509786
-0.285522052,0.942177456,0.445208357,0.460863227,1.06486163
0.389108667,0.792142642,-0.321246079,0.969328242,0.65046209
-1.25305732,-1.85882884,1.77065209,1.62075431,-0.986158576
-0.195055252,1.25143897,0.604672341,-1.48975235,1.31691978
1.32477994,0.64079814,-1.570225,-0.462422239,0.387286666
0.327402271,0.605565607,0.593052136,-0.21607183,0.885495349
0.0336287875,0.2287335,-0.564516605,-0.862668375,0.211363118
0.791445488,0.247005525,-1.7555486,-0.317342908,-0.328748648
-0.14411718,0.182116341,-1.62514455,0.550653842,-0.0806051545
0.0765924352,-0.551082833,-0.241775143,0.134530535,0.089874185
1.21968693,0.84298867,-1.31880837,1.62849981,0.61887138
-0.562950945,-0.0653692428,-0.493248498,-0.702875307,-0.213039338
0.796869088,0.0770010608,0.377217224,-1.99239087,0.0252706326
0.751182377,0.574503126,-0.470970597,0.248236087,0.79464234
-0.321581846,0.351086138,1.02315304,0.835869277,-0.527477523
-0.997690208,-1.38215944,0.228564267,-1.55523214,-1.24479285
-0.533398393,-0.881507655,1.36588937,-0.37133014,-0.836786795
-0.772965295,-0.634709819,-0.679814849,-1.82927887,-0.785010358
-0.743174219,-0.663698966,1.60056633,-1.47146443,-0.776260794
-0.634676839,-0.456154323,0.762483017,0.209005712,-0.220151058
-0.351594015,0.433334634,0.0266186415,0.938612663,0.648304677
-0.53056617,-0.0086225795,0.33673401,-1.51699288,0.510292033
0.909993333,-0.0698612486,-1.06904586,-1.33950317,-0.569927877
-0.349625427,0.24193826,0.99659988,0.22884054,0.47410404
0.330200737,-0.363671763,0.641516203,-0.499651748,0.279735691
1.20994831,0.409067329,-0.348449189,1.5173969,-0.312496776
-1.17586584,-0.124048233,0.117940806,-0.213585535,0.170540899
-0.597709452,-0.736944351,0.778431734,-1.18768566,-0.974740957
0.157467447,0.432427474,-0.763303121,-0.164835308,0.268163362
-0.152370774,0.16260392,-0.375090885,-0.144513981,0.373721489
0.161678818,1.26758087,0.771583266,-0.0269805232,1.63853527
0.562698393,0.325429368,0.34532869,-0.41025559,0.258127617
0.640311015,0.442957387,-0.228222175,-2.08294067,-0.162082557
1.28237025,0.596464105,-0.667042392,-0.396632497,0.0325141555
1.51063391,1.31371918,-1.42471493,-0.284482317,0.467502892
-0.0267282371,0.829940665,-0.392327048,-0.150337647,0.2406321
0.896398706,2.18518083,0.158874376,-0.505102007,1.7676796
-0.893274969,-0.757215202,1.29540948,0.167071412,-0.534537302
-0.439881628,0.345605233,1.57792416,-0.482490807,-0.103525678
-0.694045293,-1.10206862,-0.083190024,-0.404771893,-1.0034927
0.273558807,1.51629064,-1.00580761,-0.408450558,0.804008279
-1.41845133,-0.00559329741,0.760352797,-0.643101515,-0.122268969
-1.45707882,-2.06887385,0.809849205,-0.0189092878,-0.711101549
-1.35188572,-1.49954934,-1.23835482,-1.10553191,-0.692636
-0.564092167,0.0808849666,0.763375171,-1.3190596,0.00926193255
-0.247576588,0.325207994,-0.0376520508,0.758453432,0.390249675
-0.324983506,-0.538638701,0.498365272,-0.134793895,0.226255188
-0.349041368,-0.720887555,0.16564751,0.0579338822,-0.876114545
-1.05837054,-1.44576282,0.697947897,-1.32461031,-1.17290959
-0.410565177,-0.246209997,0.386065899,-1.01122146,-0.0127171768
0.874866001,0.598295308,-1.5736058,0.161939608,1.10269722
-0.0396408905,-0.760892371,0.968032986,1.73648855,-1.93836706
-1.02441067,0.042653134,0.904681524,-1.5338904,0.426842629
-1.52444756,-1.20928262,1.23617305,-0.83155292,-0.805554756
0.365117622,0.564608388,0.435377012,0.756678175,0.00830657893
-2.05647668,-2.2124472,0.823293015,-0.0216156451,-2.13408656
-0.680112644,-0.580665641,1.35202946,-1.06172088,-0.702022727
1.09684743,0.57922692,0.419333953,0.425548101,0.29552175
-0.511122809,-0.0459562519,-0.15123276,-0.560036683,0.166286393
1.37578575,1.46310022,-0.561869671,1.39187688,1.57645908
3.01380331,2.54229465,-2.59495819,1.12889823,2.64843703
-1.24580621,-0.998280289,0.879161903,0.863609329,-0.939817122
0.206020778,0.0282927529,-0.744860135,-0.721821541,0.860269219
0.0386801555,-0.704176214,0.344780925,-1.05607309,-0.517541852
-0.584775619,0.163489804,1.24592603,0.0910078187,-0.01127738
0.960451401,0.062411741,-1.1623518,-0.967156461,-0.423817244
-1.09255889,-0.253493452,1.24109585,-1.26821178,-0.72039698
0.675518577,1.28175496,-0.242103754,-0.244397992,0.719343982
-0.271550738,-0.0767316367,0.31948615,0.121011096,-0.164177376
-0.592733805,0.25596667,0.478361217,-1.40995688,0.0293959141
-0.287414441,-0.530725452,0.371137791,-0.450621712,-0.150883678
-2.18321703,-1.80372962,1.4685772,-1.64507011,-2.35905108
-0.793559606,0.346427136,0.234259532,-1.90431707,0.509571621
0.592039026,0.494038541,0.124977472,0.309828561,0.271802181
2.54214854,0.744251402,-2.2634358,-1.06465187,0.732756677
-1.22608127,-1.05396522,0.415911563,1.54174032,-0.897139415
0.875647533,0.527472911,0.0870459104,-0.0749118778,0.621580706
0.33015751,-0.281287009,-1.27002846,0.229698868,-0.617482829
0.348307489,-0.0734855184,0.0234003016,-1.18552931,1.04020524
-0.500976424,-0.280221421,1.12154175,0.699886442,0.0619266519
-0.512841645,-1.60471279,1.04613129,0.655609598,-1.59491705
-0.325837585,-0.821474347,1.86054604,1.20984164,-1.19410531
-0.490077227,0.158429699,0.593512676,-0.506020103,0.309486456
-0.466567344,-1.37606299,0.829812428,-0.253447335,-0.66224254
1.11394156,1.11846689,-0.561959211,-1.69536245,-0.0200134244
-0.517997832,-0.498872583,0.356504056,-0.890557948,-0.141213757
0.526141399,0.360054555,-1.59339635,0.188386701,0.556362096
1.94100377,1.52698951,0.0664199811,1.61034981,1.09008911
2.45601267,1.88493952,-2.16426342,-0.920520892,1.38430154
-1.04545448,-0.859748076,0.144739906,-0.173307191,-1.57834573
1.30906051,-0.79386572,-1.01028291,0.699771777,-0.799982267
1.76065069,1.95976296,-0.702406525,-0.793699063,2.30619859
1.40650465,1.90228331,-1.630398,-1.01686661,2.33175018
-0.0255502854,0.476578625,-0.115962184,0.0736018218,-0.163925708
-1.68877389,-1.24173524,0.512611033,-2.03852739,-1.48448541
2.419202,1.26152891,-1.55792902,0.649827704,1.64126087
0.845138613,0.926164165,-0.859728645,0.293305397,0.982139159
-0.430360246,-0.278059364,0.411612684,0.802530013,-1.05095134
-0.51098546,-0.697935889,0.0699579911,1.1227805,-0.814404067
-0.566167066,0.810835563,0.751019893,-1.70420377,0.543045163
-1.32377095,-0.968167462,1.2847279,1.58088009,-1.00351628
-1.36449634,-0.612478032,1.24833099,-0.551209305,-0.0313743297
-1.03227877,-0.0259937361,0.840975371,0.726685454,-0.0961541263
0.526890752,0.873029492,-0.739943502,-0.0100621296,0.372160403
0.0331371975,-0.506150024,-0.595969422,-0.712084141,0.400533167
-0.909060335,-0.917403593,2.19366422,0.753745067,-1.29963718
-1.11665417,-1.9564689,0.279997706,-0.548191325,-1.29820083
0.991316171,0.505092579,-0.3541989,-1.58002049,1.07468582
-0.168100513,-0.659223878,0.479177067,0.893505188,-1.25616485
-1.1679578,-0.873170848,-0.392165505,-0.873046362,-0.414419886
0.206074764,1.05763691,0.0286624818,-1.0508578,0.782469332
-0.169569516,0.218450734,-0.225999314,1.27926576,0.0459017989
0.29802248,0.588609896,0.00979221928,-1.10436964,0.73641038
-0.502992573,0.415159935,-0.109035579,-2.04853965,-0.028417583
-1.0864288,-1.06392077,1.46050434,-1.68158377,-0.633245082
0.191472686,0.00394670433,-0.663728387,-1.21071274,-0.496115868
""",
"""Current,Speed,Load,Torque,Force
-0.707754398,0.0128184703,0.860864895,-2.19470424,0.271894167
0.446359047,0.017304911,0.415953417,0.882630128,0.0158038728
-0.185635002,-0.13879791,0.851152252,-0.342465297,0.0610020815
0.18128601,-0.857860362,-0.970897761,-1.92906719,-0.746941343
0.0209133336,1.12626037,-0.277285515,0.87771536,1.38434158
0.092380025,0.796468346,0.101248058,0.449887667,0.72876806
-1.05830217,0.389701782,1.90858279,1.33456369,0.468813832
-0.39844614,0.0272763628,-0.451264119,0.355929622,-0.48691039
-0.411126574,-0.0157981084,1.10357516,-1.02706127,0.253751272
2.42531104,0.834939711,-2.01427963,-0.107877583,1.21014505
-0.74073038,0.254296063,0.0463970813,0.486912456,0.302056662
0.609367621,-0.894297471,-0.0957898275,-1.18336752,-0.427749868
0.513916846,0.545556413,-0.420854057,-0.222548169,0.568499804
-1.28292793,0.715831313,0.768655722,-1.39866084,0.0305831654
0.404049855,-0.612882829,-0.51686715,-2.59644229,-0.580948798
0.206359019,-1.72712485,0.660294269,-0.364164368,-1.77689338
0.499068467,-0.494548543,-0.351961744,-0.0149308162,-0.509234503
1.45114924,0.701074941,-1.95488392,1.55068622,1.22862403
0.615515253,-0.169794386,-0.636173474,1.51742487,-0.010927545
-2.18855263,3.08153233,2.16895811,-1.78471249,2.37810214
0.261830075,-0.947737611,-0.63948001,-0.0632897593,-0.592295933
-0.580271928,0.764829827,0.058593091,-0.55308433,0.943514753
0.637123466,0.251260032,-1.37690935,0.180077543,0.849693682
-1.26219903,0.650015715,1.47358641,0.854840581,0.789252964
0.384756784,-0.440120375,-0.630548775,1.3689563,-0.0600551145
1.36476658,0.0737299072,-1.24390724,-0.547855716,0.0865516527
1.09028605,-1.35959445,-0.248992663,0.810446261,-1.22254007
1.07067694,-1.38481301,-0.542086019,0.977582631,-0.902454212
-1.75665294,1.75461786,2.4705415,-0.0857818226,0.875759368
1.27185398,-0.0873591512,-1.53997041,-0.0611111704,-0.272309675
0.538802587,-1.86933098,-0.210868419,-1.0260508,-1.34829977
-0.520991065,0.242703585,0.728626725,0.850890828,0.74198116
0.222570189,-0.676516587,-0.41886191,1.51371779,-1.12189695
-0.150339949,-0.429937246,-0.665656998,-0.0809122033,-0.734625381
0.824353381,0.15005762,-0.377463407,0.448404589,-1.01172774
2.02711375,1.05959386,-2.8057989,-1.18013066,1.49792341
2.08868069,0.613947635,0.0474655251,1.00483552,0.0220368925
0.828996495,-0.34722356,-1.00058137,-2.51152622,-0.389389406
1.8864317,-0.317959491,-2.50497952,-1.11982941,-0.482956364
0.491490915,-0.787873312,-1.27877299,0.319373358,-0.250340978
1.19336236,0.23919734,0.0378324698,1.81679193,-0.463536082
0.914504157,-0.381205907,-0.927097611,1.46358953,0.247595708
0.28007195,-0.555139365,-0.52915636,-1.28261587,-0.439347477
-1.08551257,-0.174706777,1.19309347,-0.225706959,-0.644520976
0.0192920926,-0.899976912,0.114289736,-1.32166209,-0.768515195
1.41143715,-0.860208055,0.0327496983,0.257081147,-0.00356305744
1.04356514,-0.39391833,-1.02741914,-0.210010021,-1.22281936
-1.18872523,1.58592316,0.408779309,2.32881786,2.3879875
1.1428567,0.251623416,-1.28393668,0.714717607,0.849140296
-1.44512598,1.78925296,2.33910257,2.56731206,1.48344552
0.321219692,0.236613523,0.46411313,-0.410737358,-0.367216902
0.700155733,-1.03610441,-1.42936839,0.82303122,-0.875836879
-0.639549499,0.628332203,0.854828278,-0.788139691,0.113284798
0.898077237,-0.062616378,-0.0424873228,-1.32783958,0.0663105641
0.179061088,0.196052567,-0.567546257,-0.861231549,0.268555606
-0.352523378,-1.6483053,0.271369444,0.537291667,-1.90397329
-0.938235655,0.187051381,-0.507427548,1.3713227,0.206136086
0.554655233,-0.776966338,-0.729621596,-0.134494319,-1.01975067
2.04881313,-0.0596727163,-1.1909385,-0.644799258,-0.106040686
-0.419461398,-1.02287083,0.329993159,-0.596298844,-0.867938727
0.521567001,-1.07480806,-0.449562845,0.0928287702,-0.739687211
-0.120060605,-0.148486026,1.11642091,-1.64520382,-0.381867676
-1.27335584,1.10860532,2.3235727,0.231289904,1.41613303
-1.08806944,-0.541395728,1.13017742,-0.161042665,-0.686785407
0.604524201,0.471926427,-0.863026969,-0.755764574,0.739098813
-1.09382673,0.33584768,0.0650919852,-1.19973438,-0.218559194
-0.242662475,-1.2598436,0.675462449,-0.718506573,-1.37701156
1.1250495,0.99190646,-1.09852334,-1.0885057,1.38201208
-0.837832061,0.465059845,1.38274163,0.205371251,0.0804602783
-0.431856884,0.351157889,0.52345059,1.19015517,-0.28998551
-0.571206249,0.547243715,0.987153869,0.175220884,0.519774899
-0.676076437,-0.655590267,0.576443311,0.821880675,-0.504063766
-0.49183982,-0.966083752,-0.521497139,1.54804948,-0.570467445
-1.43594754,-0.28427694,0.0126300706,-1.72397928,0.287796374
1.12487712,0.0776953388,-0.418072711,-0.794518304,0.463817564
-0.562077286,0.284528621,0.113822982,0.276064936,1.34357549
-1.32377278,1.84401696,0.534322345,1.24361235,1.29812265
0.629888113,-0.0659041859,-0.324187318,2.09914537,-0.191721044
-0.252052345,0.493355127,0.0508989879,-1.04755212,0.40681021
1.01121436,-0.685741701,-0.22816104,0.827078865,-0.0949344161
0.718106566,-1.03897906,-1.13095039,0.26823329,-0.865746052
-0.102232788,-1.64880152,0.0366382657,-0.485553925,-2.19452644
-0.288156754,-0.737289445,-0.802273512,0.0857454346,-0.562516665
-1.04882716,-0.299482107,0.860924343,-1.03612568,-0.297426492
0.0230522047,-0.911118028,-1.01922732,2.01456924,-1.62408245
-1.81594988,1.82641507,0.701976695,-0.473412273,1.8696198
0.748479462,0.0935147461,0.0407469468,0.631618277,0.177766024
2.15400299,1.21595068,-1.47725366,0.866192598,1.41944001
-0.164576173,-0.528324236,-0.102169032,1.81034249,0.0254516523
0.235885789,-0.324432406,0.594594671,-0.560526123,0.663758139
0.490891382,-0.0631260733,1.15393706,-1.68587715,0.221082161
0.728086705,-0.375290891,-0.114428166,0.606691668,-0.263616577
-0.504622115,0.329733911,-0.544214066,-1.0828157,1.06604663
0.596700203,-0.791863217,-0.367963077,-0.446717001,-0.618432694
-0.121630591,-0.786688427,-0.949439189,0.7549633,-0.598816965
-0.966502628,-0.498451849,0.672631843,0.477585994,-0.184562878
-1.49306327,1.93739729,1.1478779,-0.885836981,1.9941924
-0.766281452,0.301878719,-0.235295343,-0.267869875,1.12191397
0.559376829,-0.874351062,-1.56867525,-1.12957741,-1.06607155
0.46854324,0.192604119,-0.161283931,-0.13853156,0.932980948
1.04277551,0.331677167,-0.280938256,1.66353027,-0.207858702
0.0462052026,-0.117038826,0.72141109,-0.425244889,-0.312039021
0.152858489,-0.183022705,0.471463799,-0.599294445,-0.076865188
-2.76082229,5.85468736,2.29823358,-0.515873271,5.00168998
0.0473745832,-0.709509142,-0.923368957,2.01130923,-0.731493261
-0.513286216,-0.830571469,0.672371263,-0.407148763,-0.658594764
-0.533340412,-0.0338417525,0.214892968,1.02866141,0.699057229
0.496071949,-1.14489781,0.0330706448,-0.46568608,-1.52659296
-0.31525202,-0.171726115,-1.10790776,-0.932118864,0.561197331
0.0768935304,-1.05688913,-1.39432547,-0.458935843,-0.710722769
-1.87035402,1.50696232,2.55406701,0.630681259,0.776526277
-0.924729321,-0.00882514451,1.33079181,0.764961405,-0.135941221
-0.972619497,0.749471219,0.593086228,-2.40542419,0.0877433262
0.225477166,0.419097088,-1.44668285,0.284851075,0.0158495953
0.597833749,-1.49178737,0.409090675,-0.310348061,-1.39908351
0.630576736,-0.0613092044,0.307646566,-1.02750994,-0.0368944154
1.3097487,-1.95796358,-1.34278493,-1.02324298,-1.9163242
0.626720368,-0.70960511,0.0110033417,-0.0469853154,-0.879268477
-0.454986114,-1.07375548,-0.460788215,-1.00528803,-1.65573572
-0.357965051,-0.853510608,-0.172890595,-1.49537602,-0.282322061
-0.388033021,-0.288043626,0.412807443,0.78661717,-0.690002987
-1.5639821,0.87040546,1.28287902,0.244541521,0.400996595
-0.238568083,-1.60219989,-0.0789405959,-0.252704779,-1.68186913
-0.0630910579,-1.00853845,-0.302899515,1.85208151,-0.815395594
-0.390591422,0.640770149,-0.933017931,-0.178747882,0.560945301
0.907648061,-0.11164701,-1.71509144,0.479042728,-0.220147537
-0.27144774,-0.181336841,-0.308931135,1.11652979,-0.450629674
-2.50861458,3.60961804,0.320699687,-2.04637393,3.01521977
-0.56852555,0.925047215,0.886826256,-0.566027867,0.246928542
0.0187510841,-1.18811392,-0.969215883,-0.128490348,-1.36881349
0.966512162,0.0837922014,-0.750339982,1.36809301,0.240602645
1.58623059,-0.44238469,-0.274539928,0.483528371,-0.0545551128
-0.664766796,-0.042554544,0.662060014,1.24076836,-0.243682657
1.21965063,0.118287173,-0.758588741,0.118316782,-0.238821073
0.27660094,-1.04431476,-0.664802979,-0.0222313643,-0.891908325
-0.192763251,-0.0911911652,-0.393778438,-0.904767287,-0.110892358
1.34409499,0.104283953,-1.03390408,0.691322014,0.235491617
-1.1028172,0.834123215,1.67567384,-1.31452567,1.22326826
-0.460428086,-0.45844071,0.187169346,0.886462755,-0.323919522
-0.892511393,0.413106773,1.22643824,-0.984289803,0.0593922407
0.330542092,-1.4647955,-0.178360588,0.993496683,-1.24971399
-0.558748556,-0.156021968,1.088683,-0.522792993,-0.317478624
0.195954639,-0.154598359,0.211561657,1.25840138,-0.221281757
0.704498798,0.514461061,0.0734259805,1.00189724,0.0566370597
-0.752329101,0.401172386,-0.221255981,0.11037857,0.841370404
0.056892203,-0.642120928,-0.424674345,0.215292288,-0.767865286
0.175258441,-0.575307078,1.49125219,-0.450630288,0.013521985
1.06799929,0.323213311,-1.48650369,-0.515815312,-0.58750646
-0.435774402,0.0459609715,1.27297187,1.4145816,-0.525368739
-1.10280061,0.828544991,1.22264206,0.0085799777,1.16493074
1.27550495,-0.727807092,-1.73318536,0.773342207,-0.479647375
-1.12273833,1.5821769,1.57527419,0.223962717,0.711453991
-1.16527056,1.72251229,0.347581974,-1.40697368,1.52413035
1.33362029,-0.191799607,0.219649795,-0.445064015,-0.31011193
0.88452221,-0.867440815,-1.34579965,0.331637516,-1.42204354
-1.0980548,-0.0640631406,1.22701798,0.737398216,-0.200323652
-0.685950539,0.0596397204,0.462279718,0.516668121,-0.366219812
0.655925225,-0.787663776,0.521027925,0.962138825,-0.458939177
0.31531518,-0.989578316,-0.0734166872,0.888111932,-1.453593
0.319970016,0.667452553,0.515242312,-0.545713198,0.393983721
-0.271180486,0.131184868,-0.256766971,-1.82374244,0.122182887
-0.61131601,-0.267744044,0.0225332129,-0.533923061,-0.249293791
-1.95119189,1.76545074,0.254837038,-1.38776258,1.86445425
1.22176182,0.108864829,-0.0172506481,-0.477676401,0.321291789
0.188945351,0.0790803383,0.589958387,0.796910709,0.0662580828
-1.52351017,0.601738883,1.6031239,-0.465214487,-0.205826048
-1.53934238,1.30142867,0.853191507,-0.189760756,1.58447801
-0.157399006,0.122805585,1.26324522,0.445142445,-0.470995354
0.154639731,-0.051432626,-0.621143583,0.186997466,0.365479628
-1.36746242,2.01947306,0.474181895,0.558441638,1.81579289
-0.315588803,-0.908072686,0.731606438,-1.11057224,-0.888590046
-0.297406372,-0.587976281,-0.758200828,-0.809261348,-0.224818329
0.802133215,-0.389376216,0.462222685,0.77007627,-0.784578661
1.29344283,0.966577852,-1.13379963,0.34553782,0.151271502
0.877423064,-1.06683305,-0.718532333,2.09971309,-1.97498153
0.0950827809,0.120348224,-1.13815181,-0.265807437,0.359840436
-1.31649032,0.869208502,0.322641233,-1.18033765,1.21487144
-1.81115562,1.70541263,2.99184035,1.2428527,1.42223233
-1.07461988,0.527213945,0.875144099,0.123273843,0.911664214
1.84905823,-0.0252745208,-1.96568915,1.1199322,0.0901954263
0.545823584,0.321801015,0.441460482,0.956476549,0.611197359
0.528732307,-0.437741692,0.42040173,-0.654003133,-0.31155284
-1.49966574,1.27951065,0.701668112,-0.343028458,0.743230337
-0.336691407,-0.616286902,1.13978158,0.00234612453,-0.899354854
-2.37993435,4.26159972,1.49988031,0.842829555,3.68012544
1.94179575,-0.859525259,-0.97601028,0.570830315,-1.63298835
0.0347516331,0.452853056,0.222837112,-2.66948877,0.140713696
-1.35895835,2.35401666,0.657260705,0.981302843,2.15959072
-0.125925636,-0.230738105,1.0802468,-2.09922669,0.142136471
-0.825055687,0.843158332,0.681213955,-0.293423223,0.555972554
0.610654386,-0.361098291,1.05448958,-1.22167086,-0.0929489637
0.637279839,-2.04142874,-0.937010489,-0.644276329,-1.51161694
-1.26306351,0.103805085,0.977991092,-0.622317287,0.368364249
0.170322158,-0.762446055,-0.548697164,1.02557534,-1.02846414
0.830083877,-0.46834986,-0.112823321,-0.639023168,-0.532179827
-0.0451465062,-0.745227069,0.602016406,1.26691445,-1.10983311
0.819525013,0.33007797,-0.855863722,0.414706368,0.234273013
1.37279654,-0.152913017,-0.696694234,0.798020818,-0.205467472
0.109406624,-0.737610944,0.479336528,0.754387149,-1.35892923
-1.04123198,0.56835496,0.770029181,-1.89400905,0.237424431
-0.100028824,-0.513991877,-0.131736257,0.419593687,-0.82795995
0.175953212,-0.452876976,-1.01736754,-0.47264988,0.221512689
1.14891255,1.18590758,-0.487397029,-0.376723859,0.715646078
1.22577703,-0.0171473112,-0.636275342,1.63176119,0.0226681483
0.0576014717,-2.33612029,0.589894962,-0.84096913,-1.50602137
-0.885674389,0.528096737,0.835818091,-2.06902227,-0.0898116785
-1.89351825,2.81524662,1.97659267,0.34857951,1.29249413
2.05798649,0.108770986,-0.832177208,0.0850183997,0.74265616
-0.522622221,0.65958764,0.777263453,-0.357283845,0.348121007
0.310429274,0.461632472,-0.497611616,-0.234112394,0.30658015
-0.741385362,0.187650078,0.824633689,-0.0886334069,0.323688404
-0.989045303,0.898016977,0.215315721,0.546256324,0.615266957
-1.42129754,0.767816631,0.479960924,-2.18228227,0.991176552
-1.42301686,1.09296475,0.69622937,0.948834597,1.18463746
-1.13775541,2.40518446,0.771573976,0.296321355,2.68638112
0.102499853,-0.65215116,-0.790517106,-1.49530693,0.147899113
0.179705308,-0.40068697,0.359435795,0.311074106,-0.519636282
-0.394448792,0.101668836,-0.0719680612,-0.199531184,0.0919148855
-1.98905218,3.16535671,0.765624264,1.09322517,3.00796258
-0.535110887,0.276989811,0.703241019,-0.535202362,0.57556968
1.11213219,0.311553519,-1.4521806,-0.0574538623,0.859642301
1.1341852,-0.634917953,0.47638152,0.185650663,-0.955908248
-0.683500241,1.00577668,1.01277654,0.210014063,0.613647757
0.241500526,-0.730852259,-0.159214213,-0.153028224,-0.942601814
-1.10641903,0.0545510567,1.06754565,1.47660527,-0.589546178
-0.316391651,0.532971341,-0.224275941,-0.587601295,1.43016964
-0.126118128,-0.692968828,-0.139972921,-0.394350425,-0.395771253
1.03602069,-0.51637234,-0.264449385,-0.597916484,-0.200273824
0.692112652,0.127258865,-0.175241702,-0.685523579,-0.0482208299
0.745990049,-1.19606606,-1.33706138,0.809363815,-1.13512747
-0.195347348,-0.218905266,0.931168373,-0.569605432,0.245051251
-1.09022648,0.126574903,0.598681486,0.497310099,-0.304850227
-0.0124161169,-1.32023707,-0.174363065,-1.05978076,-1.0653661
0.586351979,-0.0480429423,0.259553715,0.278707812,-0.868479497
-1.66745669,1.59909162,-0.263127007,-0.853281351,1.44244546
-0.649065942,-0.855228498,-0.187161251,0.185037687,-0.951867203
0.232007691,-0.829762534,-0.073983,-0.0836622612,-1.4087829
0.0642594388,-0.574037593,-0.661763076,-1.36975373,-0.589347959
0.134949241,-0.604354012,0.0917114137,0.899500669,-0.221922396
-0.297476387,-0.119531357,0.897702688,-0.914248374,-0.491057523
-0.0569475718,-1.19327026,0.184012748,-1.02243724,-0.723751892
1.49106813,-0.959948579,-0.980930232,-0.304511461,-0.83406215
0.802836754,-0.859108177,-1.47880627,0.159917177,-0.785592729
-3.41369277,6.07192494,3.41370311,0.724038995,4.64060407
0.365227244,-0.650736472,0.368063292,0.9443716,0.0140851153
0.260756201,0.120571342,-0.336670344,-0.286473768,0.693985075
1.20395898,0.144751808,-1.03635635,1.15548267,-0.954118976
0.278075313,-0.685538829,-0.550126289,2.00406423,-0.00682790506
-0.515284607,-0.770401151,-0.334987615,0.264615939,-0.948791496
0.120354745,-0.627968701,0.0894063261,-0.433873335,-0.627598143
1.7514695,0.260913212,-2.03332795,1.46953754,0.411845675
0.998980399,-0.696309922,0.341886569,1.07132687,-0.994273314
-1.11482773,0.581290413,0.311246726,-0.447382307,0.250293508
-0.0114205153,-1.59122759,1.22444965,0.651127436,-1.47069164
0.71842563,-0.992035434,0.511237393,-0.297288478,-1.01383688
0.668120755,-0.63963893,0.394323917,-2.27967946,-0.85242546
0.344259168,-0.452080826,-1.0887522,-0.314681244,-1.03663232
-0.567979283,0.1829946,1.76665417,0.588918283,0.106823112
-1.52153778,1.30902231,0.419254246,0.11861825,0.883718258
0.627092037,-0.642080738,-0.667306139,0.640947362,-1.05454871
1.41540637,0.241786369,-0.42072304,2.20847357,-0.361113236
0.43510668,-1.06885558,-0.445423881,-0.557292777,-1.21389105
-1.30068817,0.7703867,0.355717278,0.705449615,0.211230289
-0.508291264,0.39226035,1.33166452,-1.07274652,0.219199678
-0.364312245,-0.837497845,1.08954756,-0.0499595491,-1.48350914
-1.66759165,1.68692021,2.44160498,0.349465936,1.71110812
0.290389664,-1.52466255,-0.757340512,-0.966209021,-1.98624731
0.271809857,-0.842702673,-0.989595679,-0.229865433,-0.681567984
-0.56770212,-1.17157497,1.27508435,-1.45141194,-1.63156258
2.30172989,0.563296556,-1.35331879,-0.16931533,0.517904943
0.38597901,-0.587976057,-0.372001484,-0.672100136,-1.15603554
0.471879292,-0.871987782,-1.10707242,-0.445828461,-0.832364832
-0.505208162,0.329179286,1.27354973,-1.62346044,0.590907001
-0.419132632,0.320304882,0.138339564,0.631737566,0.300836922
0.777869406,-2.01864374,-0.818722955,-0.467647724,-0.896844978
-0.575334124,-0.441379826,0.800661138,-0.537258927,0.583204625
1.90259796,0.254554104,-1.29234875,1.16821006,-0.0407432791
0.438159223,-1.4017395,-0.106890193,0.586899192,-1.54832211
-0.0934641632,0.172358528,0.812473339,0.332108574,-0.298619972
0.586160299,0.0629790422,-0.406591246,1.12080915,0.400580143
-0.624412255,0.691843081,1.27349727,0.390052437,0.0228085501
0.506167931,-0.84556098,0.0561513197,0.992329843,-0.153180921
-0.807792822,-0.420611423,1.58281561,-1.67500835,0.213649733
0.382649699,-1.0074316,-0.53270682,0.555026079,-0.264413823
-0.317729033,-1.10594532,0.478519299,0.741886341,-1.29522844
-0.0090007461,-1.11160455,-1.2659844,1.54537572,-0.506662398
-0.241601147,0.475848384,-0.084032874,0.70141902,0.288070398
0.0805427865,-0.921818538,-0.56006865,-0.18944145,-0.635441409
0.0145130693,-1.26157362,-0.559053352,1.46514201,-1.5043509
0.842098921,-1.60104781,-0.759371684,0.388167076,-1.64357227
-0.574993309,0.0269655726,-0.00490930727,-0.823586145,0.224567604
2.10495242,0.0339541029,-2.75321896,0.141756199,0.79470448
0.61077734,-0.850149364,-0.511698444,0.459658555,-0.855212012
-1.71257033,1.27380708,1.09833816,1.93795268,1.82616941
0.923204206,-0.724453328,-1.60542357,-0.903550366,0.164224575
0.360597544,-0.119924402,0.0777947644,1.22475497,0.157684368
0.882464957,-1.41815932,0.295306794,0.565866302,-0.992911662
0.263205456,-1.5853775,0.623154611,0.240166013,-1.57449639
-0.200523155,0.372217136,0.437066137,0.137909114,0.0439930469
-0.563461864,0.464807885,0.255677314,-1.35207859,0.385418126
-0.584900994,0.985192082,0.142114824,1.81862551,0.903893123
1.02806441,-0.0257811881,-0.725726817,0.621946535,0.400365414
-0.569409252,-0.775809907,1.18747674,-0.162658098,-1.02517287
0.22976845,-1.4842462,-0.965501477,0.312870356,-0.642713314
-1.32555555,1.48875424,0.231093984,-0.501000783,1.38940538
-0.817919303,-0.40078369,0.906825768,0.987377656,-1.54618448
0.0305316418,-1.32301763,-0.329016904,0.225722487,-0.472995151
0.0340291204,-0.274522495,-0.758975952,-1.05864386,0.367712164
-1.90087586,1.82487301,1.00924546,2.16751963,0.949645552
-0.449383328,-0.0354251507,0.732960938,0.742460033,-0.323819548
1.51341584,-0.145751018,-1.37935621,-0.225576021,-0.23753193
0.709703015,-1.12860154,-0.481352084,-0.571367056,-0.987330996
-1.24429901,0.730766592,1.33501359,-1.17064265,0.772871399
-0.0727218602,-1.02727491,-0.662085757,0.925607738,-0.748566043
-0.563182154,-0.0325815069,0.180126495,-1.01452366,-0.0106947741
-0.0293556487,0.570172323,-1.33115044,-1.29435931,0.404669626
0.195418488,0.243179159,0.810143374,0.266611544,-0.441981417
0.664898344,-0.102646993,-0.937541675,-0.59231275,0.123950649
0.522063109,0.1052709,-0.204298902,0.233065431,-0.873528225
0.00964762722,0.154935329,-0.100414118,-0.442500393,0.309944463
""",
"""Current,Speed,Load,Torque,Force
0.193849142,-0.0262359125,-0.726368371,0.193998229,0.0966138666
0.22639394,-1.39061647,-0.105341619,-0.822729087,-0.69979802
0.56569828,-1.45229583,-1.17169115,-0.804789081,-0.803305628
0.73328709,-0.0331208062,-0.544112407,1.80722435,-0.437697953
-0.0929297005,-1.78576268,0.865161046,0.775964699,-1.60759818
-0.234491955,-1.28469795,0.574564282,0.845344147,-1.36749508
-0.270054883,-1.57626193,0.229103655,-0.397839568,-1.1648471
-0.107513106,-1.52034178,-1.21757701,0.823567217,-1.02360489
0.157377816,-0.501093289,0.257633258,1.06098365,-0.177681559
-0.426162042,-0.422581819,2.0950031,-0.957862732,-0.122104977
-0.668869654,-0.838762083,0.0395295758,-0.355858223,-1.73458313
-1.07007198,-0.703180893,0.380092747,1.08295525,-1.03270762
0.471761558,-1.60038639,-1.10743012,1.20971974,-1.59847784
2.50116846,4.80240502,-1.73698081,-0.309917954,4.26827252
0.0481280919,-1.12428849,0.879682562,0.433978528,-0.515813366
-0.0603044237,-2.25978479,0.223394304,0.943123111,-1.9457847
-0.538315152,-0.592263931,0.919702755,0.526422792,-0.596850929
0.307850205,-1.27931618,0.121593316,-0.286702416,-1.4260477
-1.44479828,0.532731012,1.81028021,0.418672361,-0.032952824
-0.130753688,-0.702497595,0.458961261,0.379804317,-0.898799837
-1.19908332,1.49940039,1.28422845,-0.910199805,1.56789495
2.92670763,6.96960988,-2.52481263,-1.00811009,5.80240493
1.53970354,1.39406853,0.41754762,-0.519721765,0.741059232
0.744133748,-0.685268906,0.107636315,-0.448832381,-0.607718824
-0.840878024,-1.08327239,0.666766199,1.49140646,-0.45694967
-0.718577029,0.832595154,-0.28626656,-0.41557378,0.593773226
-0.310539479,-1.23506723,-0.75019777,-0.302403928,-0.696316115
-2.27029139,2.73220409,2.11184722,0.702471123,2.02315757
-1.69617852,1.73845354,0.856014176,0.503637681,1.44635661
-0.465254929,-0.454637502,-0.158186196,0.678738504,-0.324373822
2.40599263,5.22019553,-2.82964084,-0.00997871351,4.88350118
2.02994779,3.29738451,-0.689050802,0.372347737,3.36615675
1.09067778,0.744996087,-0.953916146,-1.9682339,-0.255746613
0.0120695088,-1.54423739,-0.789094953,0.747607675,-1.3385397
-2.33427128,3.34476944,1.57942056,-0.459174317,2.46042709
0.911031177,-0.296643237,-0.703722974,-0.816940302,-0.565490609
0.137549832,-1.03556719,-0.22449981,0.0162503976,-0.849724814
-1.33246217,0.553185865,0.110671667,0.982724665,0.77324862
-1.15126365,0.258689939,0.967130415,-1.94885878,0.118968702
-1.23447378,-0.229076701,1.66035049,-0.204458259,-0.884695191
-0.228854023,-0.960546088,0.672614839,0.655027718,0.205610872
-1.94954442,2.23294807,1.53544035,1.18937771,2.81412013
0.296006273,-1.71558264,-0.684980103,-1.67648832,-1.51853963
0.811692101,0.65670283,-0.465714118,0.694251106,0.456931955
-1.15159225,0.416477217,1.16469215,0.14987306,-0.13310268
-0.864400892,-0.394595776,0.447338593,1.52445102,-0.111985477
-1.31050591,2.1123126,-0.105051637,2.74852627,1.63918375
-1.81928177,2.23480707,0.477777055,1.02967258,1.73294477
1.59984079,2.43305037,-0.460628615,0.873110506,1.92911608
2.33909555,4.61317596,-0.160535365,0.0985104117,4.01617924
0.689578869,0.0337999659,-0.0142310378,1.10291605,0.136810691
-1.0861157,-0.366770252,0.783894431,-1.24042607,-0.609787808
-0.278661877,-1.17785135,0.376717081,0.57252608,-1.27304023
0.911018696,0.999615028,-1.05830661,0.78183535,0.856388108
-0.871127586,-0.235202088,0.831766096,0.19875977,-0.309283893
-1.12971898,-0.780610717,1.62319326,-0.780110988,-0.883530966
1.21425444,1.08893378,-1.23384629,0.0797082851,1.47299843
1.22777676,0.868171524,-1.14891345,0.271385175,1.1589231
-1.25725559,0.74280707,-0.577715126,0.748572806,-0.262918527
0.0271578167,-1.16080111,1.43720181,0.31651869,-1.46035182
-0.72291165,0.0835650592,0.853521031,-1.32878901,0.565087889
0.306177663,-0.946244649,0.455646586,0.184925246,-0.145708805
-0.665863245,-1.04229122,0.952207769,-0.617932098,-0.746853216
0.250118053,0.63471123,0.0291724963,-1.5061562,0.391196523
-0.75213702,-1.01181054,0.765903773,-0.964361011,-0.505268595
-0.0970227951,-0.410285934,1.14349426,1.20546543,-0.54787018
0.280690374,-1.24251246,0.384089009,0.536264804,-0.940018431
0.74486803,-0.955828088,0.511729528,-1.16353642,-0.840676936
-0.385507249,0.00791197303,0.501901802,-0.223052968,0.686983436
-0.309753542,-0.296027954,-0.619351892,-0.083629851,0.127918076
-1.38604641,0.0440379232,2.29099134,0.0445906049,0.367193302
0.407106834,-1.07620837,0.330397783,2.00504215,-1.31641427
1.15371645,1.37691646,-0.482969713,0.854655917,1.04757363
-0.0928269248,-0.352637188,0.879413131,2.06721477,0.424488383
-0.965860191,-1.10983487,0.215305421,-0.232321875,-1.82920947
-0.0118729462,-0.949750364,0.336784366,1.62885694,-0.784482122
-2.68327057,5.14088949,2.63466368,-0.621824156,3.99408228
-0.0503709985,-0.456021263,-0.795485793,0.3931331,0.0192946912
-0.579531108,-0.506695937,0.128177505,0.0941856574,-0.974446544
1.45744105,0.582520204,-0.528064746,0.565619019,0.0532302303
-1.09935461,0.111250209,0.178234508,-0.361871825,0.839647755
-0.701071728,-0.588037492,-0.256560822,-0.0471149295,-0.529214655
-0.205942975,-1.04337941,0.0152629516,-1.48184856,-0.381692978
-0.379548905,0.654281063,0.119904205,0.437724403,0.763965811
-1.85050525,0.9901547,3.13767571,-1.56445989,1.73711827
-1.7819181,2.16734265,0.69156749,0.731453423,1.25667001
0.820586875,-0.0954413773,-0.289599479,-0.340799659,-0.296491795
-2.02429649,3.82032266,1.03219297,-1.06489378,3.69076508
-0.74058896,-0.661823146,0.620552159,-0.272723518,-1.02100773
-0.225507032,-1.41233172,-0.86426241,1.51620772,-1.03932314
1.22155037,0.352735663,-0.98857815,0.72997686,0.178838895
-0.371930651,-0.816158313,0.0622728321,-0.560525803,-1.29588181
0.601633652,-0.301210674,-0.63455565,0.54756742,-0.433940575
0.0667413699,-0.515835221,-0.197107995,0.277131305,-0.857202207
0.155256417,-0.704084928,-1.10215769,-0.507341965,-0.800131894
-1.18014077,0.432501556,2.04014762,-1.11670317,0.490189957
-1.1188793,-0.437068636,0.765042568,-0.358368396,0.503723652
-0.912680352,-1.04266778,2.59758524,0.398630227,-0.846706926
0.527851461,0.551617305,-0.594215067,0.0545320037,0.942043013
-0.299388216,0.220313601,0.0924229932,-0.268812729,0.633691762
-0.0217355015,-0.0262842296,-0.344297872,-0.906022015,-0.138788017
-1.7030373,1.77151168,0.862531278,0.52644506,1.58006491
-2.12880026,3.79402312,1.07340257,-1.18155046,3.53066427
0.0154453279,-0.884813571,0.603418014,0.744844412,-0.5632985
0.688585685,0.0542032423,0.0450192889,-0.484669957,-0.0236917269
0.939056612,-0.0459794313,-0.696274829,0.151114706,-0.523689796
-0.47640228,-1.28345157,0.103200831,-1.59975882,-1.47093442
-0.271889662,-1.59488075,0.35538259,-0.38373601,-1.43955421
-0.707444694,-0.913694935,1.67832672,-2.38264475,-0.911474397
-0.99384393,-0.525355399,1.04690128,0.38278384,-0.332030496
0.739706142,-0.738990555,-0.794922438,0.0871944843,-0.925112866
1.03211918,0.369244404,-0.299629694,0.0963412001,-0.170060436
-0.132183318,0.199256707,0.627883913,0.157147185,0.44970464
-0.0719312993,-0.913562509,-0.40355939,0.550679938,-0.888168736
-0.739649421,-1.13415898,1.50698399,1.14116942,-0.916138372
-1.43575301,0.219564353,1.2872875,-1.15119595,-0.0341491179
1.61024903,2.50776487,-1.70559635,-0.162218368,2.17895899
0.737731595,-1.00176709,-0.571273152,0.654175357,-0.195762144
0.861961268,-0.468095825,-1.40128899,-1.70528707,-1.12868654
-0.260171019,-1.68333963,-1.02764553,-0.669340945,-1.44616238
0.360974782,-0.745808575,-1.12883186,-0.284986734,-0.417948808
-0.573088504,-2.34873981,1.52190186,0.543860686,-2.0944769
-2.65642479,4.09707717,2.38690639,0.241722949,2.7708572
0.275087658,-1.09102689,-1.47201509,-0.693607636,-1.38084788
0.100447879,-1.77743437,-0.246709497,0.137199678,-1.96197315
1.17108072,0.720672017,0.407788443,1.46692661,0.567809325
0.354626935,-0.635544163,-0.697522286,-0.45636313,-0.979320745
1.78617606,2.1938802,-1.20356078,-0.54086671,1.84794329
3.08208274,7.69415224,-2.01874054,-0.297373381,6.7115347
-0.131646394,-0.386469097,0.0970286731,-0.830156053,-0.0506409616
0.429285973,-0.634564065,0.000682761128,-0.518126861,-0.327373585
2.49893228,4.73482225,-1.67618212,-0.0709161205,4.08982425
-0.896913198,-0.166691897,-0.00826751545,2.02761684,-0.387848228
1.91981443,1.56556484,-1.91391139,-0.279534075,1.77664831
0.397254256,-1.25448106,-0.896575354,-1.37596741,-1.37948747
0.641436533,-0.519832145,-1.64703219,0.230650116,-0.463071288
1.12680492,-0.19084447,-0.460351524,0.29732242,-0.0863988844
1.11024876,-0.226092468,-1.75452495,0.42928238,-0.750833351
0.436163051,-0.783675696,-0.20546404,1.23676804,0.122733733
0.410048566,-1.27177054,-0.519656769,0.592347983,-1.22077899
0.732702026,-0.216481388,-0.308125566,1.1154268,0.546409214
1.1768355,-0.699797804,-0.384122339,-0.657410914,-1.18028947
0.690242621,-1.16956804,-0.918362267,-1.23552241,-0.832508945
0.504372792,0.644718679,-0.404244346,2.76598602,0.296535189
1.00972989,0.421517693,-0.0344807464,-0.0414598546,0.517676005
-0.695648419,-1.85307237,1.21920211,0.799013656,-1.4421786
-0.087435963,-0.739553622,0.267356734,1.43343909,-0.133302735
-1.46408336,-0.748405925,1.55333555,1.21602722,-1.37612336
0.617772232,-0.627341208,0.376093735,-1.24806204,-0.634784836
-0.532835612,-1.61863186,0.391171815,0.610232356,-0.956732449
-0.40510308,-1.59137396,0.620624966,-1.91374148,-0.261522832
-0.215539239,-1.27528288,-0.429447746,0.0162844856,-0.424436799
1.95248334,3.50402059,-1.70945686,-0.41896134,3.38581255
-2.84672559,6.05360565,1.52921363,0.166281382,5.63934245
-0.327433102,-0.0991789839,0.434511556,-1.16989376,0.400055578
1.65695071,2.23171928,-1.76510533,-0.12370179,1.51618863
0.850191001,1.24524048,-0.468559131,-0.512300416,0.905195482
-1.68025928,1.12368939,2.36382277,0.600752898,1.02011571
0.323770065,-0.283539908,-0.713199808,-0.17118086,-0.511205153
-1.82463945,3.24214943,1.43792788,0.134678311,3.30338618
1.90528258,2.15128557,-0.237027362,-1.42085223,1.17948176
0.0819992821,-0.910237351,0.270546473,1.13182033,-1.24093725
1.05690002,0.861479989,-0.827159689,0.199597411,0.986945614
2.49768902,4.54274481,-1.16035412,1.20228246,3.56654828
0.253549088,-0.496098557,-0.026104673,0.251007341,-0.703951474
3.05024617,9.14002432,-2.83957217,1.32247862,8.63625581
-1.08133837,-0.602368967,1.20202751,1.59964364,-0.712629245
0.874269697,-0.123668949,-1.27612771,0.858588493,-0.0201872872
0.856939377,0.152005111,-0.222868204,-0.999623148,-0.179545844
1.18616826,1.44784411,-1.02442499,-0.00696147254,1.08723994
0.703806238,-1.44648341,-1.45061162,1.36108907,-1.33415643
-0.133613028,-1.13959306,-0.420876737,0.367881919,-0.952117535
0.00411004496,-0.864101444,-2.78307291,0.239184587,-0.0504815178
0.227827249,-0.929763953,-0.104212536,0.50229472,-1.12224266
0.506901286,-1.16919577,0.118455919,1.02362302,-0.641680593
1.68185396,2.34044742,-2.38910774,-0.849820923,1.62313493
0.141728455,-1.0185934,-1.63305594,-1.32397979,-0.595479767
-0.712922225,-0.954307367,1.022188,1.15644997,-0.441523559
0.528177822,-0.645266949,-0.453659406,1.24787385,-0.332896411
-0.182612366,-0.309299626,-0.242637487,0.835280417,0.352137465
-0.0881488132,-0.602790201,-0.0870843943,-0.933133105,-0.278280722
0.277868012,-1.16654916,-0.354627035,0.199065224,-0.506402822
0.0696847085,-1.15579224,-0.303718222,0.402248002,-0.825565761
-0.62390141,-0.987883838,-0.833739585,-0.559212486,-0.338539715
0.00383494405,-1.76126238,-0.535760448,-0.376184543,-1.40968127
-1.4466215,-0.0285641909,0.124027415,1.80542971,0.644631691
0.274591104,-0.0703075751,0.0898497246,-0.457482057,-0.147981801
0.0921102697,-0.482117968,0.161674566,1.00543668,-0.528129512
-0.721534812,-0.749935712,-0.196150955,-0.410943071,-0.911195388
-0.148136285,-1.24454517,0.311143116,0.661313359,-0.923497148
-0.66769854,-0.898816798,0.215639537,-0.702275714,-1.18170318
0.834412029,-0.0918850337,-0.770318123,0.901002361,-0.47810085
-0.417233218,-2.63763658,0.807715037,-0.562964185,-2.26053014
-1.75884155,1.87539901,1.02214923,-0.172960944,1.34967643
-0.193133927,-1.47689088,-0.630340129,0.0526939904,-1.98678187
0.416553675,-0.290247391,-0.707242734,0.826825782,-0.0683310194
2.243186,3.60150036,-2.50769515,-0.88634453,3.23485729
-0.771338929,0.592389785,-0.459975753,1.12249181,0.520093766
-0.929827236,-1.08906167,0.719925463,0.127868686,-0.781150049
1.56871333,1.45272572,-0.944187798,-0.774414983,1.51846611
0.630630172,0.191492186,-0.277355477,0.758474068,0.237704168
1.01762603,0.0682850702,-1.86644217,-1.33183274,0.25190518
-1.51809644,-0.310732601,1.94658218,-1.27699172,-1.07854696
0.331292742,-1.36543781,-0.576509542,-0.373290799,-0.553070859
1.88592316,2.99098795,-0.736095211,2.14449941,2.2319066
1.33438591,0.604493832,-1.36398998,0.0346856428,0.510697554
-0.986402721,-1.10106329,0.72796657,-0.0663685669,-1.47637732
-0.455960126,-1.64140672,0.475800901,0.924266829,-1.18986606
-0.2810963,-1.33650424,0.816422565,0.25683126,-0.663443485
-0.261021952,-1.1611265,-0.105725422,0.689806807,-1.34499773
0.585638891,0.495019749,-0.406353155,-0.581534273,0.209636387
-0.251770192,-1.3256674,0.197189099,0.176349277,-1.76231822
-0.857607794,0.5595112,1.19248589,0.427011926,0.334038986
-1.24618623,-0.614415815,0.184334837,0.984157968,-0.0558569226
0.120073341,-1.02112659,-0.454139987,0.169157127,-0.520166209
-1.08728122,0.252456547,1.74238962,0.184673844,1.18621042
-1.0455408,-0.63058597,1.36902083,-0.137429242,-0.848016565
-1.43321548,-0.377404857,0.516010319,-0.138386557,0.0393971953
0.103894902,-1.0647484,0.389112313,1.42320087,0.195714218
-0.119247289,0.528947494,-0.337320082,1.24419374,-0.331522047
0.431649504,-0.725693043,-1.23523303,-0.0435394896,-0.736077743
0.169536423,-1.05972132,-1.02918722,0.142791441,-0.46642127
-1.10364563,0.596962704,1.28213529,2.58119222,0.249415883
0.409168821,0.0451117259,-0.419792445,-1.23326001,-0.20860239
0.517662473,0.965405435,-0.162450338,0.959467649,0.523729059
-0.414848413,-1.03398096,0.45603187,-1.05684467,-1.21843805
2.03817593,3.68839594,-2.04627855,0.27001686,2.48867953
0.614493094,-1.1532714,0.190835087,-1.7278803,-0.364249095
-1.34187706,1.93047006,0.839137666,-0.420882043,2.23010981
0.505578091,0.187087159,0.00597875313,0.314392288,0.457727788
-0.245827339,-2.0451883,0.348339508,1.00376051,-1.86873924
1.05197799,0.136558808,-0.932905942,0.241084473,-0.0691631715
-0.7656965,1.13777944,0.72611424,0.74102605,1.20195735
-1.39666768,0.3827691,1.10362598,0.173291976,0.890634033
0.823791999,-0.987261808,-0.347951981,-0.0109547475,-1.3521255
1.38923626,1.10189132,-0.658886614,-0.193677189,1.05811033
-0.287003248,-1.06381391,0.262514124,-0.733436007,-0.285124486
-0.699674157,0.0948644281,0.29308794,-0.37453493,0.748168686
0.307684256,-1.73955104,-1.13004598,0.295501216,-1.62832167
1.18651184,0.252035893,-1.31834389,-0.825293364,-0.336257891
-0.433655516,-1.05789851,-0.635800606,-1.10300431,-0.841315592
0.762058469,-1.5582229,0.060729114,1.64381404,-1.61055872
0.862072762,-0.120264738,-0.861072031,0.27983947,-0.437338308
-1.8339077,1.5990584,2.28915601,-0.523162704,1.30244361
0.455069365,-0.57999093,-0.0685875617,-1.91196799,-0.307137536
1.0087848,-0.55113169,-0.402228245,-1.63360021,-0.533038893
-0.278913545,-1.07001688,0.71663869,-0.526492198,-0.957927147
-0.968712113,-0.231255251,0.925044657,0.0115252034,-0.232033009
0.658076677,-0.367766375,0.072149635,-0.415051579,-0.499983741
0.0511736235,-1.0288099,-0.308123389,1.21165654,-0.440058426
0.462648414,-0.0616597498,1.19234527,0.569581382,0.415893558
-0.841174556,0.666164389,0.486378464,-1.89126582,0.126965291
-0.885200065,-1.07889643,0.270449926,-0.770815434,-0.518301496
-0.804690931,-0.675702812,0.789219754,-0.00128366856,-0.329128514
-1.54669357,1.30332526,0.562490212,1.43440185,1.71097352
-0.373797392,-0.0385353796,0.712510895,0.244936269,0.379898716
1.17797048,1.58860609,-1.75307019,-0.486900667,1.14367792
1.14333895,0.00381021295,-1.25874921,1.54436843,0.274477534
-0.0669301087,-0.916328043,-0.394484203,-1.04427332,-0.57080898
1.56393569,2.01738894,-1.52937303,-0.359211965,2.53487298
-0.390105193,-0.232888897,0.898640387,0.711310734,-0.400131437
-1.19109759,0.18892653,2.40516083,-1.02248245,-0.0781005344
-1.21536864,1.20277154,2.48048403,-0.329976485,0.604761024
1.8747828,2.33470594,-1.55192481,-0.659211219,2.07284575
-1.14251686,0.0145521522,0.617910394,-0.371304201,0.226944875
0.742628228,-0.773084389,-0.902259364,-0.93149484,-0.69749907
-0.452197815,-0.754252358,0.0165288102,-0.348660283,-0.513066058
1.02863699,-0.106026081,-0.731986426,0.812629124,0.706944424
0.988398569,2.04570926,-1.0698328,0.288098956,1.71658516
-0.731406662,0.213230547,0.74051013,-0.56648141,0.0540302335
2.86819307,6.28413385,-3.52156132,1.6692326,6.15531912
0.480986446,-1.06878422,-0.631637446,-0.417404928,-0.694244997
-0.86036773,-0.623464213,0.00515392299,0.97865989,-0.756061565
-0.168806174,-1.22659868,0.225538851,1.89432724,-1.20520614
1.08097217,1.39720278,-0.657046542,0.437724609,1.37114133
-0.0799040896,-0.988370503,-0.143739057,-1.75244246,-0.45906973
-0.0816076918,-0.622298037,-0.099925807,1.03049696,-1.31673517
-0.922470839,0.972922552,0.722537186,0.759017429,0.55048532
-2.05865919,1.20474255,2.57036326,0.399417673,1.31228125
-1.50502042,0.945426837,0.886246056,-0.950753337,0.335106278
-0.0646508559,-2.42119975,1.13334293,-0.576144362,-2.00063379
1.69940729,1.33305594,-0.746580145,-0.360225737,1.16891386
-0.426903284,-2.29617301,0.161828911,1.25292637,-1.47001907
1.13140969,1.87579499,-0.961117365,-2.0225051,1.81131273
-0.301006431,-1.27518443,-0.674915215,0.346923205,-1.07387905
2.36839081,4.55487569,-1.81235378,-0.707520219,3.72658945
-1.05216159,1.45142391,0.199478436,-0.845607287,1.10659875
0.688500703,-0.411378528,-0.559245206,-0.0657441552,-0.207803321
-0.218272388,-1.48339853,-0.0526458064,-0.408142591,-1.29264842
-0.168448598,-0.598356508,0.155320915,-0.454286151,-0.275408726
-0.213007408,0.276229116,-0.19407658,0.0503452372,0.640394477
-0.156443615,-0.730547473,-0.244014702,-0.838109105,-0.561804944
-0.522497332,-1.78176953,-0.845128576,0.34888673,-1.15810667
0.673939194,-1.03119846,-0.626546132,0.494615777,-0.577652159
0.49898934,-0.839837343,-1.54888248,0.954015367,-0.892429148
1.02137806,-0.839435632,-0.19447322,0.000490911879,-1.3771718
0.466022898,-0.577843336,0.442392347,-0.414212741,-0.183050387
0.0815489396,-1.27078989,-0.60388203,-1.00243574,-1.20770226
-1.12509708,1.6969927,1.48897978,-0.113162868,1.4011316
0.886647054,-0.456120905,-0.865761608,0.832251324,-0.0888171279
0.55672778,-0.884018928,-0.213066049,-2.06373928,-1.41464041
0.800649023,-0.478756935,0.296760638,-0.695438869,-1.06435167
0.444572682,-0.509285697,-0.0160009811,1.12532111,-0.144444085
-0.559069457,-0.851363787,-0.577602988,0.693860717,0.391298938
-0.0461645848,-2.28372147,1.90127809,-0.535920157,-2.42178495
2.35417064,4.86306222,-1.17713622,-0.122767228,3.99027643
3.26664392,8.52408347,-1.44998144,1.28279291,6.70853118
-0.69505056,1.06886556,0.979875518,0.142683902,1.0891729
-0.862483497,0.178547769,0.790914487,-0.0724310918,0.371122157
-0.666592668,0.550798115,0.38636434,-0.624913134,0.165523911
0.162525922,-0.869976704,0.123890517,1.10540839,-1.58858727
-0.115569076,-1.02057475,-0.298656187,-0.123941089,-0.595362768
-0.22599842,-0.231042164,0.865422426,0.060332684,-0.415066401
-0.0625611194,-1.04690145,0.0859392544,-1.19660846,-1.0254214
-0.611146768,-0.908299758,-0.182816262,0.219564632,-0.0957398593
-1.38221683,0.48027059,1.43837753,0.712220746,0.302166505
-1.20354476,0.00842512712,1.58364851,0.0787394208,0.00608356508
-1.69358685,2.57802544,1.27073229,-1.238499,2.18667489
-1.48307379,1.41597957,1.22357931,0.383679357,1.53652815
-1.32073513,0.529653876,1.80268499,0.14626503,0.364943672
-1.09783694,-0.173476206,0.582967088,-0.280007585,0.345749664
-0.632632788,-0.805655796,1.07222236,-0.581446934,-0.584358109
0.189121096,-1.65324953,0.871174204,0.0362804619,-1.42218982
-1.486399,0.783773299,1.73711628,-0.690014326,0.826287959
-0.629419194,0.0199542519,0.109034893,2.1329193,-0.333706126
0.428734328,0.259740329,0.0147034951,-1.31383743,0.421953032
-2.15436768,2.05637613,0.571338119,-0.447823049,2.5471141
2.71781883,6.20720123,-2.68318384,-1.41021626,5.28747367
-1.18953447,-0.915884777,1.47001384,1.97500631,-0.453522761
-1.00131682,-0.349819517,0.416613144,0.619610507,-0.827317808
-0.750625288,-1.72155772,1.29926536,0.29352735,-0.730048529
-0.526180992,-0.272428764,0.720958782,0.0703210983,-0.966858318
-0.485343062,-0.101559113,-0.926767185,-0.259176384,-0.17757451
-0.465722837,-0.513536862,0.411867148,-0.909890581,-0.0395842384
-1.56452911,-0.0721644033,1.79914263,0.463865526,-0.530526886
0.578335457,-0.148701835,-1.57936076,0.985898483,-0.0875650801
-0.720695739,-0.894329741,0.686787414,0.196649152,-0.0107524311
1.24307464,-0.179461823,-1.08524411,-1.01645027,0.15003329
-0.989726137,-0.417288143,2.65028485,1.0238645,-0.604610926
-0.859768857,0.0014477796,-0.135578829,0.0369475618,0.0333807539
0.534046783,0.127076152,-0.316719108,-1.0262743,-0.348762298
-0.875672094,0.440868297,1.79178321,1.0816518,0.843319127
-0.512077693,-1.63913461,-0.548644138,0.405163809,-2.24955511
0.610805893,-0.8997452,-0.963258911,1.12439812,-1.54656751
-1.21519998,0.217553882,-0.308781457,-0.397919218,0.00432919996
0.474295058,-0.880132691,0.623147603,-0.884818993,-0.283136505
-1.2930013,0.346151059,-0.732164335,0.0219323803,0.816133708
-0.64180011,-1.19751153,-0.119852272,0.87983239,-0.371510412
1.3071765,2.26726686,-0.346307823,0.56034915,2.17964978
0.624461141,0.301478073,-0.415806085,0.259673138,0.536849947
0.352473935,-0.808151663,0.119494194,-0.46878213,-0.34945191
-0.0047875139,-1.88637171,0.325268462,0.169664374,-2.06448421
-0.0989034211,-0.443465247,-0.385127637,-1.0541425,-0.394482673
1.35306629,1.58861405,-0.769194955,1.01828229,0.984520988
-2.53756519,5.66028761,1.37315843,1.13579359,5.45094427
0.578474506,-1.58157588,-0.205132639,-0.578232571,-1.43351696
-0.188709433,-0.776869709,0.902140979,-0.975777071,-0.117272326
2.40455638,5.49073892,-1.78122902,-0.540914461,4.17377414
0.570879426,-0.0978087961,-1.31646028,-0.0236033383,0.0323852309
-0.0372447864,-0.847282774,-0.41530611,-0.443952014,-0.483926109
-1.41783648,1.1006836,1.52079369,1.14361052,0.938688852
0.823011179,0.997813925,0.14181932,2.12548032,0.647708064
-2.06594174,3.25392611,1.58624431,0.385986457,3.97075408
-0.945050724,0.00830423323,0.0838972086,-0.274106555,-0.562732697
-0.175460181,-2.30700582,1.36553147,1.51861456,-1.25861924
0.167839262,0.101985005,0.969349828,1.61807792,0.874577428
0.172188474,-1.05013479,-0.137601834,1.70945944,-0.65396662
1.05435777,0.473233404,-0.76453949,-0.0738564078,1.29886682
-0.0501816429,0.977265484,-0.00424269179,0.890858147,0.157796045
0.570760821,-0.987143481,-1.4736145,-0.666087832,-1.09449928
1.46667823,0.685361066,-2.19670702,0.923965536,1.12799355
1.17221217,1.80516287,0.48223833,-0.0190785417,1.95397674
-0.513944221,-0.342120295,0.916904762,-0.484581336,-0.536679927
0.850571822,-0.744442945,-1.14254955,-0.848978007,-0.96674441
-1.49702702,0.0899875193,2.06213662,0.126823619,-0.288763711
-0.912932681,0.405975654,1.3163829,-1.25802263,-0.190296534
0.541644677,-0.021431449,0.265991883,1.46121565,-0.165121227
1.31536062,1.01921545,-1.7334333,-1.07471369,1.3642883
0.724409135,-0.236007136,-0.787344066,-1.26600018,0.185791616
-1.93320721,1.85972391,1.87284384,-1.97825785,1.63720611
1.41300991,0.417727763,-1.09216383,-0.657033415,0.326897354
1.0798636,0.176711115,-0.734091112,0.0486801917,-0.283632395
-0.650254396,-1.04267661,1.02439414,-0.397172931,-1.6759365
-0.789493115,-0.727683928,1.31408231,-0.206898011,-1.67047344
1.44436391,1.54108999,-1.83793229,-0.291923904,1.93077731
2.60264187,4.61434528,-2.13804942,-0.00676052252,4.34183215
0.485464682,-1.76478454,-0.159595843,0.213169573,-1.32363743
0.345678241,-0.0464478977,0.165352414,-0.0360372817,0.378735895
0.49476166,-1.3592794,-1.31759777,-0.224861889,-1.25081991
-0.503501594,-1.65090464,0.549609571,0.540539757,-1.96437776
-1.19100865,0.685103439,-0.233432929,-1.2914337,0.324646912
1.2132336,0.682701566,-0.955785692,0.942007046,0.460103536
-0.965660481,-0.129157989,1.55922038,-0.512097189,-0.632252954
-1.98779153,1.62436011,2.38617613,-0.0913389056,1.50559997
-1.68426461,2.83499882,1.33498605,0.64976542,2.79962338
-0.197771871,-0.927082411,0.853253929,1.44218341,-1.99311057
0.604122861,-0.252031168,0.473729236,-0.451004733,-0.602612292
-2.65764251,5.61657132,1.2876589,-0.435541205,4.12674852
-1.69062779,0.627459864,1.15470057,1.76166007,0.557636619
1.62814628,0.862693362,-1.75898168,-1.22360961,0.725037553
-1.48565122,1.11077066,1.27021117,0.0155306423,0.866557041
1.69420229,3.05848593,-0.8709968,-0.0575970304,2.22372627
-0.144379964,-1.52035872,0.187575513,1.17280383,-1.97613572
0.856354175,0.603284166,0.0599667004,1.06111816,0.974424345
1.55944041,0.7800387,-0.999350978,-0.361746975,0.68284578
-0.983825206,-0.000225199448,0.155579603,-0.180712087,-0.0248143671
-0.391343608,-0.934822385,0.444767503,-1.03192717,-0.812171068
-1.25663794,-0.0546691299,0.595934624,-1.26220128,0.349793628
-0.252204871,-1.26351211,0.988153781,0.470556759,-1.00987425
-0.138601296,-0.577094396,0.174252563,-0.445343832,-0.106955393
-1.07816344,0.167964435,2.63277196,0.0827223254,0.741021208
-0.758466283,-0.149068261,0.984453537,-0.150730856,0.617480285
-0.34096745,-1.59350833,0.545146753,0.263260563,-1.46087524
-0.275231586,-1.72684989,0.974946097,-2.30277348,-1.59876564
0.659915017,0.915263259,-0.138678596,1.0760534,0.377225005
-0.00247415258,-1.47072898,0.0630209572,-0.319813231,-0.634396931
0.688210638,-0.686073505,0.0287620357,-0.562403922,-0.720244982
-0.0418929125,-0.777493259,1.72447863,0.983161691,-1.09176466
-0.206791782,-0.401476651,0.446743779,0.314585054,-0.827795245
1.61468679,1.72834952,-1.50154582,0.328454348,2.05902157
"""]
if __name__ == "__main__":
    main()
