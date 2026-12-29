"""相关性热图  /  Correlation heatmap   ·   correlation
特征相关性
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_correlation.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  正相关样本   /   balance   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  02  负相关样本   /   tide   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  03  非线性样本   /   thermal   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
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
        "palette": "balance",
        "rows": 240,
        "cols": 5,
        "seed": 80818089,
    },
    {
        "name": "负相关样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "tide",
        "rows": 320,
        "cols": 5,
        "seed": 500727315,
    },
    {
        "name": "非线性样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "thermal",
        "rows": 420,
        "cols": 5,
        "seed": 1793019525,
    },
]
KEY = "correlation"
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
    figsize=(7.35, 4.64),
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
0.458851909,0.445939473,-1.43977364,-1.25984541,-0.0885062829
-0.76299244,-1.38465798,0.305397154,0.731838867,-1.3341291
0.508176954,0.204495922,0.206223346,-2.09413296,-0.222843719
1.60601157,0.602553086,-1.55661346,0.236457515,0.989975707
-0.0735090214,0.53078004,0.113774418,-0.943693572,0.516851325
0.389944773,0.221300925,-0.521416885,0.145151806,0.0177957761
0.113419244,0.476844631,-0.163957838,0.347302203,1.28432005
-1.598134,-1.35841478,2.52747525,-0.54673729,-1.59084747
2.17510079,1.77235321,-0.943238009,-0.584707282,1.35883145
-0.329850022,0.231583062,0.624466155,0.626388158,0.108128003
0.141746564,0.0304191577,0.541528108,-1.56460359,0.28032041
0.963543814,0.215378233,-1.1056566,-1.71851466,0.354351125
1.57049734,0.378077722,-0.510321847,0.405089195,0.269595732
0.637887862,0.111778804,-1.41147735,1.60840646,1.22227522
-1.01575821,-0.203989642,0.47069816,-0.475219852,-0.336907361
-0.829824707,-0.404145203,1.41575961,-1.0357008,-0.340171987
0.434186265,-0.313302451,-0.684781713,-0.027395918,-0.494678893
-0.790741854,-0.0719437308,0.462363348,-0.0628464309,-0.0169284751
-0.947152827,-0.742444971,0.806513161,1.89976061,-1.62809542
-0.0179026663,-0.308248265,-0.162050103,0.789595862,-0.466840381
-0.226775188,-0.438308377,0.131653956,0.767533182,-0.270898761
0.0629960329,-0.418450018,0.707981863,1.31570097,-0.332995634
0.172465196,-0.0912825674,-0.772418607,1.67871782,-0.4021616
1.06622765,-0.0154237663,-0.305233932,-0.208564983,-0.228308734
-1.92558333,-1.59233629,1.58203602,1.19413868,-1.48016873
1.06016061,1.54904679,-0.55164112,-0.642807432,1.84194246
1.07950908,-0.404532358,-0.789279035,-0.742092158,0.160741424
-1.11091253,-0.160952918,1.3515948,-2.53810908,-0.347978807
-1.59874009,-0.795211822,2.13436403,0.726218839,0.134359813
1.0262419,-0.382026924,-0.49834526,-0.89874015,0.0551863755
-0.193295092,0.290021118,0.577599646,-0.30466369,-0.294567676
1.12806533,0.875004948,-2.27126721,-0.571328889,1.35817617
0.906645582,-0.0592968913,-0.566508645,-1.57599345,0.115497755
-0.575035475,-0.55448733,0.632602987,-0.0140559543,-0.646218837
0.0141404396,0.43953917,0.010119737,0.0495980776,0.106782451
1.12157011,1.03421624,-0.17255255,-0.631410323,0.615759091
0.335884756,0.087977351,-0.43163971,0.808752116,-0.197371122
0.339984059,0.358616502,-0.589594591,-0.687520724,0.888538811
1.27644786,1.67550669,-1.40054078,0.250202338,0.765543153
1.28745709,1.47810774,-1.01779593,0.854749534,0.51720366
0.347291651,-0.570414969,-0.534247869,0.242172086,-1.17069225
-0.683242575,-0.487299843,0.221348311,-2.19333324,-0.296249392
0.172956982,-0.675928007,-0.799406114,-0.940593338,0.025253345
-2.75327373,-2.62003278,1.78628578,1.58705185,-2.10496797
-1.44850575,-1.94611897,0.721070462,-0.522790325,-2.13527466
0.335228703,1.04624764,0.252060989,-0.0994443319,0.676986521
0.639695947,-0.595020895,0.200452113,-0.102749672,-0.321652658
-0.40122918,-1.64484759,0.30624391,-0.512294493,-0.522967649
-0.299456544,0.0744996571,0.922420744,-0.803692059,-0.363367548
0.967992266,1.03215473,-0.673825426,-1.42133175,0.920881933
0.173909861,-0.100201423,-0.415049009,-0.63419267,-0.311671662
1.00381987,-0.0578889496,-0.426034277,0.551100342,-0.208170696
-0.431136171,-0.510689763,-0.601662135,-0.256309622,-0.539240814
1.52522534,0.286142718,-1.39302637,-0.925172906,0.131233552
0.756376327,0.874991008,-0.0287421094,-0.530855532,0.762391859
-2.44612262,-1.61225763,1.94436678,2.25782253,-0.928181704
-0.673634299,-0.644162372,0.754067519,1.91671478,-0.667405059
0.74645202,0.72246943,0.339204692,-0.757949311,1.24245919
-1.32554273,-1.83943377,0.611584313,-0.360792379,-2.04002308
-0.635933911,-0.945926987,-0.319956555,-0.742475929,-0.216472628
-0.530470216,-1.0936687,0.723742404,0.586603172,-0.979980682
1.07756903,1.64314181,-1.61317758,0.723250609,0.446671964
0.543080101,1.00136739,0.312888964,-1.54228559,0.363512767
-2.13251582,-2.00662337,1.39313974,-0.700334671,-1.83468027
-0.480600635,0.0106215529,0.0135252914,-0.425575475,-0.642442034
-1.2929232,-1.03549132,1.09721814,-1.71605771,-1.18891435
0.61685172,-0.309372728,-0.355616634,-0.929511813,0.290216809
-0.816509704,-1.37092663,0.946440652,-0.260405067,-1.82028782
0.397109172,-0.382548587,-0.248643762,1.16540551,0.0898162373
1.62363799,1.29144282,-0.193693784,-0.570605783,0.837996999
-1.13308149,-0.813158148,0.875956888,0.531802211,-0.643769866
-0.426237938,-0.234145735,0.117615601,0.166928018,-0.0103456532
-0.451808536,-0.0923157781,1.52912773,1.11198814,0.14991761
0.0653003266,0.773071045,1.28137798,0.411390016,1.20388169
-1.1042069,-0.848759915,-0.273712612,-0.0927743128,-0.94505497
0.838511523,0.135405708,-0.631781708,-0.0859643166,0.116207829
0.761244359,1.06198333,-0.034118437,0.684891035,1.07610062
1.10734407,0.554737681,-0.138512962,-1.32739072,0.306939465
-1.68492102,-1.82069187,-0.152924065,0.491312624,-1.89477277
0.624802716,0.57766744,-1.27790762,-2.88693619,0.011378314
0.462527289,0.293938579,-0.278938429,-0.80444918,-0.274945327
-0.129382999,0.325812026,-0.0543453448,1.27690705,0.602663823
0.0585279962,-0.182780931,0.239772534,1.42745604,0.287106946
-0.792098472,-0.17412124,-0.119273288,-0.6858185,0.476081062
-0.674457432,0.77765485,-0.494350679,0.654003709,1.00811743
-0.813606886,-1.99473593,0.0649854578,-0.636045802,-1.45670447
-1.75332463,-1.18477347,0.474094436,-0.063469808,-0.443395098
0.10600919,0.340929998,1.29442742,-0.689773196,0.142154307
-0.67815125,-1.01785638,1.25020627,-1.34815685,-1.25463812
0.385140064,0.0149743523,-0.420525916,1.66010526,-0.459979793
-1.97958384,-0.621157825,1.35584541,-0.470384968,-0.441825167
0.0467868182,-0.448921832,-0.250044185,0.0478401957,-0.153760461
0.29585273,0.810439623,0.350401435,0.204432958,1.02100823
-0.397593687,-0.40178169,-0.219215948,-0.755522296,-0.137993268
-2.30752992,-2.30071641,1.3017957,-0.600351411,-2.31299146
-0.915168252,-1.18062076,0.876911501,0.71161954,-1.1683106
-1.41644793,-1.83464702,1.68233817,-0.0195146244,-1.80188289
-1.08876739,0.0419481952,1.34973238,1.34487673,-0.124071209
-0.165039997,0.909710506,-0.596979795,-0.472999153,1.04078361
-0.647814786,-0.330045839,0.715749484,-0.0199559449,-0.795071191
0.207962114,0.531355749,-0.138935553,-2.64307309,-0.332025231
0.151032071,1.72894916,0.322870638,0.172655345,1.49240304
0.849273406,0.443888858,-1.30563412,-0.711799337,0.0904382445
0.00942719762,1.48135681,-0.6918608,-0.750532516,1.42749044
0.235404091,-0.370673538,0.0525190179,-0.732639449,-0.396801415
-0.846356529,-1.85486267,1.52272181,-1.33974363,-0.807663669
-0.147400802,-0.450210231,0.841940435,0.540524601,-0.287726049
0.22376696,-0.649062113,0.461087742,1.04545054,-0.576969756
0.187949024,0.179422969,-0.210602774,0.450308297,0.291807755
-0.820706462,-1.26285854,0.588402535,1.30901848,-1.06779043
-1.14220104,-1.07894858,0.996374283,-1.10815864,-1.16129639
-0.207522319,-0.555670715,-0.342308406,-1.81731903,-0.2817092
-0.270883662,-0.258555901,1.30443501,1.30218386,-0.292083774
-1.294588,-0.954680305,0.815899418,2.13211037,-1.8397205
1.01285031,0.704366631,-0.15735338,-0.179867507,-0.0325380601
1.53868567,0.767759363,-1.34321841,0.488740466,0.416488389
-0.718686947,0.406635261,0.374416022,-1.942467,-0.0779520889
-0.553847423,-0.63131033,0.157073442,1.01662716,-0.551107205
-0.48136184,-0.517000285,1.08909549,-0.108124462,-1.22851817
1.05304786,0.0440243553,-0.033561445,0.505499368,0.213531578
-0.533979623,0.112118373,0.0702727041,1.68313769,0.351232249
1.39793684,1.15753789,-0.628899211,0.338052929,1.71687858
-0.53366642,-0.397385532,1.36216889,1.19191167,-0.0716477683
-0.987845095,-0.449096401,1.18657824,-0.272821144,-0.482162002
0.104419587,0.116449286,-0.919952168,0.797857985,-0.381776128
0.467661776,-0.41793645,1.37382106,1.87630078,-0.0666814047
-0.712161473,-1.61914828,0.927800655,0.921884544,-1.71795629
1.53713673,0.677926423,-2.00813765,0.0366674993,0.887967026
-1.16575475,-0.694512694,1.51747304,0.372771534,-0.338898083
0.150410464,0.059620972,-0.87244213,1.26024362,0.19849811
0.0283966827,0.338916129,-0.221953229,2.12804192,-0.0986919277
0.472695616,1.012289,-0.711820266,-1.72838293,0.599242082
-0.889704331,-0.218122155,1.77787548,0.12856846,-0.701852477
0.0664171638,-1.0313062,-0.147646043,0.707086422,-0.746878426
-0.154939474,-0.323690602,-0.330576532,0.110716523,-0.298511298
0.129350082,0.365669995,-0.98797262,1.24166254,1.07462483
-1.63583941,-1.66503319,1.43100768,-1.25387559,-1.00404792
0.554763669,-0.23377117,0.134046961,1.4212453,0.313963135
-0.0528332978,-0.293325539,-1.20093167,-0.0776665726,0.345799747
0.137738977,-0.185352175,1.19882107,-0.121941354,-0.495213797
-0.164944368,0.276331736,-0.410091008,2.63544134,-0.0367091382
-0.828681199,0.15736487,0.592557164,-0.424290009,0.288359036
1.48123723,0.700157289,-1.73465969,-0.259341537,0.589771159
0.969943344,0.379089313,-1.13891738,-0.179228087,0.643454046
-0.920105385,-0.37840039,0.156302603,0.212460912,-0.315957969
0.920821796,0.241479753,-0.980208984,-0.890579237,-0.00696667209
1.21889261,2.4624562,-1.06561759,-0.210204679,1.71210088
0.140323591,0.716458216,-0.517284744,0.769943242,1.00872202
-0.394128475,-0.637153449,-0.234920705,0.316970378,-0.747342914
0.38065431,-0.652124174,0.684289226,-0.926555263,-0.281301679
1.57982602,1.50257843,-1.66646763,-0.948044727,2.27260601
-0.446858296,-0.666002795,0.803685291,1.03045276,-0.632072656
-0.534485635,-0.455601112,0.626252837,-0.74633183,-0.74075882
-1.63916601,-0.87686569,1.32208285,-1.62403924,-1.24708591
-0.0147214342,0.172437476,0.0843164257,0.837698265,0.288091798
0.877888563,-0.0207547384,-0.93936728,0.472191884,-0.152899827
-0.665964711,0.305961045,1.40926756,1.13233082,-0.312425865
0.631625063,0.146141015,-0.483111011,0.910742585,0.074372883
-1.00044892,-0.98905627,0.884442514,1.93481594,-0.998092132
-0.0750778996,-1.7160095,0.0999224768,1.71595737,-1.79208918
2.87760396,1.8625616,-3.236506,0.166823902,1.65740378
0.66728304,1.52444088,-0.309044272,0.344930538,0.810529094
0.28608431,-0.551961257,0.597634926,0.865890415,-0.0156770521
0.0750954163,-0.259639103,0.915716052,0.200368349,-0.772738888
1.72526163,1.56508236,-0.0987223501,-0.025153699,0.83809663
-0.538035585,-0.255494788,1.38031067,-0.0550144668,-0.459051584
-1.98948373,-1.53034225,1.44433985,-0.211255065,-1.11169172
-0.333729515,-0.108141255,0.426925312,-0.628306132,-0.291791827
0.412271623,0.493178324,-1.19727052,0.479845373,-0.308034124
-1.38535079,-1.36230823,0.589989602,0.087658159,-0.699571916
0.333443441,-0.204000588,-0.207675077,-0.809514126,0.0708958356
-0.243193705,0.869731668,0.167604706,2.33384876,1.58210635
0.178153828,-0.50673522,-0.409501958,-0.164205534,-0.0360560978
0.108451913,1.08600704,-0.284360491,-1.97058891,0.890637619
0.909318469,0.532055296,-1.50928257,0.433082175,0.358468089
0.835864274,0.337579847,-0.640260656,-0.977544174,0.508683886
1.31203928,1.87327328,-0.00733016066,-1.2466309,1.17604277
-1.5144227,-0.913979499,1.28321553,-1.05647083,-0.135601103
-0.063952824,-0.327652533,0.293055401,0.603036604,-0.583007497
-0.732572522,-0.825466156,1.19940113,1.13784342,-0.746242972
-0.252720777,-0.31305398,0.0785585831,-1.02562157,-0.742060093
0.319112646,1.18984033,0.275513852,-0.777867283,0.737439328
0.00296506615,0.000228177253,-0.0405104401,0.908436081,0.384596238
-1.12205121,-1.25231518,1.34171555,-0.447056899,-1.10222959
-0.695764697,0.831634718,0.326308156,-0.145623884,1.4108586
0.802752382,0.753459656,-1.56141975,-0.438962709,0.954887133
0.799031656,1.24872616,-0.581685087,-1.2640338,1.41138532
-1.75921586,-2.39919775,0.119646797,2.51492944,-1.92790392
-2.03313063,-1.08857285,1.35807238,-1.09792745,-1.20936831
-0.768932135,-0.327868664,1.51936138,0.301579632,0.384051419
0.890320775,0.583505716,-0.269315416,-0.508661657,0.0195938467
-0.724715235,-0.437142205,0.940756846,-0.20005143,-0.44054682
-0.662929806,0.376440936,-0.541415838,0.671359573,-0.18196837
-0.53737596,0.120362963,0.238908067,-1.08311873,0.727743438
0.292459527,-0.232819704,-0.448630554,0.0805647232,-0.618529597
-1.07277947,-0.347219604,0.210732849,0.807131052,-0.616490611
0.449101989,0.499784529,-0.172914972,0.244936432,0.433227237
-0.535319211,-0.943602356,-0.158949919,1.64869627,-0.819968067
1.00795819,0.221043087,-1.80663076,-0.590023362,0.322009195
0.185429308,-0.0912035751,0.376636872,-0.502835619,0.413550075
-0.284219574,-0.490165726,0.23905276,-1.0142444,-0.326084617
-2.36928299,-0.710493156,3.62244401,0.391796907,-0.855706977
1.69481028,1.68860006,-1.203351,2.22570541,0.989279938
1.10780041,-0.966082047,-0.740651959,0.769935769,-0.557469812
-2.78939939,-1.95100972,1.62410228,-0.220905212,-1.66665364
-0.693968064,-1.15479879,0.538302229,-0.54283527,-1.37831428
1.05235134,1.42133128,-1.24106097,-0.770053303,1.4565566
0.513191672,-0.372842182,-0.59248582,-0.508125971,-0.206387795
-0.414149865,-0.609241105,0.0735769634,-0.773016002,-0.122329422
-0.687516147,-0.167193661,0.641425829,0.442088282,0.00627870804
-1.100875,-0.195532305,-0.591840607,0.605804373,0.459939846
1.6765736,1.53203164,-0.932728752,-0.346905321,1.19852307
-0.835982802,0.467149201,1.12225934,-0.898022012,-0.139184246
-0.501300018,-0.425052004,0.930198146,-0.240898491,-0.848635964
0.0347106034,-0.985205318,0.140832421,0.489911201,-0.868100245
0.612177798,0.63963838,-0.849049957,-0.362079939,0.803843253
1.22830626,0.879731447,-1.51237935,0.215057888,0.786547065
-1.64603381,-1.09321793,1.44468772,2.02682695,-1.85364256
2.08528402,1.81305574,-1.65562213,-0.395972408,1.80193115
0.992654958,-0.115262167,-0.139428541,-0.857129546,-0.793427546
-1.71068362,-0.601830042,1.38319843,-1.10588409,-1.02969312
-0.641949176,-1.14534724,0.154352996,-0.641202462,-0.87118333
-0.737153264,-0.717735204,0.584191037,-0.382253017,-0.635592553
0.375629385,-0.183515475,0.479240409,2.50178034,-0.415231762
1.72958997,1.3412308,-0.836872349,-0.212274542,1.10402812
-0.128029673,-0.93859835,1.29181738,-0.0836571671,-0.580363404
-0.399243204,-0.685897157,0.596559724,1.51851942,0.0404020823
-1.79391333,-1.3426619,0.751100907,-0.278115204,-1.21434888
0.414426509,1.18524137,0.541225367,0.781628778,0.54158657
0.495596923,0.917169248,-0.926141065,-0.795804768,0.461290526
0.64658002,0.914262625,-0.583900691,-0.977289015,0.498127175
-1.85463696,-1.46798287,0.793864516,-0.542556994,-0.875865002
0.0863445271,1.0519629,-0.747010589,-0.273213402,1.11578907
-0.619648221,-0.370445803,0.269976293,-0.134721031,0.166043209
-0.623031049,-0.380592154,0.184246045,0.85340264,-0.158198179
1.41139711,1.90741015,-0.971100316,-0.490356741,1.53500746
-1.01502163,-0.519295624,2.11605331,-0.419235559,-0.844119383
1.05066988,0.625280273,-1.9390309,-1.03056149,0.43957452
0.617379633,-0.366250056,-2.18401143,1.23518314,0.506749683
-0.158949396,0.608940658,0.29362443,-1.2899466,0.460328382
""",
"""Current,Speed,Load,Torque,Force
0.495731408,-0.399508659,-1.36915915,-0.123573886,0.149784365
0.815106787,-0.280077091,-1.7243935,0.729779327,0.201724258
-0.584366049,-0.322318,0.492990618,-1.19912641,0.432477945
-1.28641341,0.126494467,1.05140566,-1.85765558,-0.396364233
1.32667512,0.768776574,-1.52196104,-0.673364464,1.01873651
0.677434538,0.182075851,-1.55154207,0.688372597,0.09696051
-1.35293299,0.46987243,2.33299354,0.609611033,0.656682041
0.730121185,-0.933057203,0.645358131,-1.1718614,0.341618028
0.303167468,-0.839756157,-1.46399947,-0.355455967,-0.693018315
0.376505746,-2.05839181,0.827901036,-0.317963596,-1.3490845
1.28629432,0.932559989,-1.79004969,-1.1435702,0.586543403
0.053849615,-1.51842925,0.351173152,-0.526402168,-1.64774623
1.04066442,-1.33825613,-1.50376425,-0.666433774,-0.948994223
-0.477761134,1.0417972,-0.0565635982,-0.133950112,0.249808908
0.0734548043,-1.03375408,0.014536573,-1.46636123,-1.60381735
0.720987137,-0.871057793,-0.417111179,-2.03654015,-0.717721972
0.9653201,-0.305838797,-0.274063832,1.723591,-0.567478661
-0.703897472,-0.248775731,0.120849556,-0.361175471,0.0793541814
0.210635214,0.0147258108,-1.45434937,-0.905757098,0.572129296
-1.79277068,1.50516649,-0.0840636538,-0.107388299,1.35430611
0.0378902825,-0.0504627898,0.644365103,0.350192573,-0.0765264683
0.856810639,-0.91925085,-1.35506657,0.256116585,-0.193708949
1.71941747,0.108598379,-1.38248081,0.994145133,-0.628499746
0.686419145,-0.440144599,-0.314799375,-1.18417849,-0.179516548
-0.968483107,0.231598942,2.18062336,0.295977056,-0.23109705
-0.497132736,-1.10987967,-0.383514797,-0.0575199824,-1.3201927
-1.03321631,1.40786189,0.182693084,0.788862905,0.353329087
-0.0365304605,-1.57652049,0.838825258,-0.346679288,-2.0780318
0.865159878,-0.247276674,0.0166646577,-0.110473766,-0.745689512
0.00880945898,-1.03537499,0.542679034,0.517390685,-0.596594347
-0.746377423,0.139930986,0.363604674,-1.03401578,-1.10795741
1.05359408,0.30340872,-1.29620441,0.361085973,1.01483344
-1.78597472,2.7910422,0.0829946459,-0.231240387,2.2285499
1.04512372,-1.28217167,-1.52860501,1.03051731,-0.723697592
-0.132068034,0.286843742,-0.305231461,0.21301698,0.575960581
-0.537915901,0.510768184,0.957183908,-1.18867859,0.111063511
-0.380271565,0.0413318597,-0.076173069,1.57301853,-0.0911116669
0.100448705,-1.50011822,0.353852148,-2.41489159,-1.74715022
-0.709892974,0.000557659364,0.234401338,-0.245259228,0.472266372
-0.773221136,0.20133426,0.688712219,-1.16591433,1.01048045
0.506702375,-0.703081535,-1.17971254,1.00909954,-0.968054184
-0.25756265,0.419066277,-0.548406054,1.18809626,0.610012237
0.0793020069,-0.699679345,1.83781099,-0.379459128,-0.412398248
-0.842317996,0.340038368,0.11168789,-1.09212622,-0.0274836106
0.954487696,-0.00232310063,-0.428550994,1.21040425,0.225815641
1.51087322,-0.101308037,-1.86832385,0.255193135,0.338726946
-0.392520712,-0.844241394,-0.286727091,-0.502028903,-1.19852428
-0.088083618,0.0138192959,0.151518056,-0.0206269517,0.494216457
1.59877873,-0.700488687,-2.01380122,0.10340685,-0.661247764
-1.66461341,1.30748766,0.0982161163,-0.355157788,1.19384665
-0.59636481,-0.72443356,-0.53812715,0.637231944,-0.874316165
1.29826355,-0.908925857,-1.64684374,-1.46230785,-1.44515402
0.37158828,-0.472662373,-0.0606716517,-0.341971464,-0.903027089
-2.18571011,3.7650737,2.28742703,-0.0761859435,3.67500822
0.321683554,-1.3605022,-0.0715010263,0.376472907,-0.524566289
0.203248533,-1.7384018,0.0110200341,1.61866314,-1.32674725
-0.298271848,0.380609098,0.743238791,0.26811847,0.374947437
-0.464285018,0.0557921349,0.581170169,-0.0941927519,-0.777700955
0.522239094,-1.15554179,0.0200304116,1.02883195,-0.995871082
0.672338777,0.49807541,-0.39342886,-1.43631112,0.556961707
-0.119626865,-0.241859425,0.23493228,-1.0691911,-0.0867821016
0.697845129,0.621088745,-0.731461912,0.842374157,0.584164704
0.480149175,-0.88886634,-1.19971167,-1.4710084,-0.444065686
-0.830021207,0.757802863,0.948125414,-0.83741117,0.544106644
0.744585392,-0.445129943,-1.49046662,-0.223166493,-0.793761891
0.278176032,0.415879967,-0.599469292,-0.296238874,1.02129408
-0.303091758,-0.357289843,0.965303102,1.32875058,-0.660476985
-1.57214646,1.39437741,1.50425106,0.838498511,1.16831133
-0.29354739,0.183878814,0.949303546,1.37192498,-0.510953829
0.34201025,-1.0685658,0.212712797,-0.447189623,-1.48028506
0.42360141,-1.06993247,0.0782369346,-0.05099297,-0.85548834
0.447811,-0.256973191,-0.689604744,0.403462586,-0.397552872
-0.0155566241,-0.156417876,0.905216652,-0.0352406718,0.191338166
-0.222404022,-0.0513802901,-0.494820701,-0.530466654,0.175608951
0.362816467,-1.90484618,-1.08279336,-0.753207083,-1.84292739
-0.574282709,-0.338929944,0.0155313294,0.625616828,-0.782110538
0.898492183,-0.218081314,-0.383790691,0.0640674457,-0.53698862
1.25267554,-0.0237481741,-0.69738044,0.0549997491,-0.603284672
0.471532153,-1.4749412,-1.29739114,-0.488995347,-0.398449081
-0.240376807,-0.491989026,0.660029386,-0.363507358,-1.28093588
0.0220468832,-1.55887394,-0.0992771939,-0.0204314719,-0.841972203
-1.62264388,1.09914499,1.43284093,-1.05750155,0.468844714
-0.287718245,-0.863217855,-0.164947886,1.45614428,-1.07686181
-0.109106397,-0.879596549,0.0239605178,-0.335352667,-0.199859415
-0.178048205,-0.505785628,-1.28671415,0.356827956,-1.20051633
-0.00832839125,0.0998903843,-0.81038764,0.00782066585,-0.44945233
-1.02811778,1.39278258,1.01544462,0.579971168,1.44111453
-1.82433479,2.38627324,1.28606673,-0.708001696,1.98046045
-1.18562642,0.313834749,1.69494485,0.35727699,0.264825325
-0.5179748,-0.213773151,-0.439810269,-0.109809473,-0.1170089
0.820020139,0.11070449,-0.808128356,1.04170915,0.116517777
-0.845811165,-0.774384769,0.459004737,-1.32435974,-1.14400859
0.338195517,0.532689817,-1.16298018,-0.172748911,-0.0272696234
0.771770917,-0.72371253,-0.591127645,-0.412538849,-0.886422974
1.9735598,-0.372798057,-1.16168053,0.965416531,-0.156631865
-0.993224109,-0.25318885,1.46167146,0.747462731,0.0752995541
-1.03575484,-0.265654319,-0.041318448,0.376724668,-0.637562146
0.914428123,-0.424712571,0.0136885031,-0.341442464,-0.387613328
-0.976720122,0.427921068,-0.16304455,-0.940846523,0.29871035
-0.74757047,-0.763462627,0.989453118,2.2868452,0.241658306
0.236476571,0.662298828,0.986013341,-1.76391718,0.0229828291
1.18319352,-1.07816784,0.0229177439,-0.706858293,-0.791520804
-0.229953808,-1.23821637,0.288631531,0.16393021,-0.567445415
-0.456382315,0.160854454,-1.01856278,0.989862267,0.538978915
-2.24859735,3.18458914,1.5589944,0.309013991,3.08219152
-0.633568453,0.0279383673,0.280451536,-2.0396043,0.255134674
0.406201497,-1.0713749,0.152708725,1.87094588,-0.605606379
0.923042276,-0.481166258,-0.542561134,-0.61377891,-0.0486233078
0.148215356,-0.901081972,-0.509818285,0.10264918,-0.542691473
0.930312077,-0.830558354,-0.517643625,0.972202951,-0.838764752
-1.15997624,0.19003868,-0.540954159,0.223027402,0.449212335
0.0608727538,-0.161497399,0.189057783,-2.12097155,0.261430021
-0.941912065,1.61298271,0.363882188,-0.834800646,0.990866908
-0.586949409,0.625142972,0.754476293,-1.25829342,0.0534181283
-0.333009275,-0.0673549315,1.52151306,0.151147749,-0.882250085
2.1601885,1.07076741,-1.47720608,0.802749897,2.01862238
0.577209771,-0.150769009,-0.178337722,-0.680545481,0.245497342
0.454417091,-1.26930117,-0.448043597,0.906534551,-1.37088889
-1.74112156,1.09190867,0.318811659,0.54521034,0.78615407
0.986881355,-0.913330185,-0.134055299,-2.22513033,-0.356676867
-0.888503729,0.888293652,1.67238644,-0.855553006,1.08820314
-0.65096174,0.538108544,0.466943735,0.120799802,0.614998382
-0.767028915,0.902221798,0.699119574,-0.672560564,0.562245767
0.193088242,-0.843275543,0.511203265,0.01732611,-0.47215575
-0.753726056,0.622403684,2.30615185,1.49754812,0.231229708
0.538610463,-0.662963562,0.0679071784,1.25621609,-0.476323008
-1.20980437,1.69754014,0.738289548,-0.80062441,1.90584094
0.638847855,-0.0944897154,-1.37943208,2.28482682,0.427582833
0.325864217,-1.36495756,-0.316461958,0.451485217,-1.39456557
-0.341349737,-0.466788467,0.363511282,1.2207969,-0.128359518
-1.27206023,1.58040529,0.496323652,-0.361178098,1.83431854
1.21037783,0.577496233,0.30830897,-0.888882355,1.29223449
-0.275588237,0.371880103,0.569608456,-1.55800007,0.278567933
0.329446526,1.04386082,-0.249346368,-0.55235972,0.843151679
0.553361599,-0.414069896,-0.555117373,0.30546484,-1.14297302
1.15981419,-0.76897726,-0.368005388,1.37331864,-0.284711776
-0.93500646,1.31859163,1.4274997,-0.214650505,1.17481371
-0.784090836,1.03790727,-0.0975997411,1.01049534,1.08922648
1.01151848,-1.40838059,-1.34001478,1.47994184,-1.44213413
-0.310423166,0.157678636,1.0263908,-2.15797128,0.0552492557
-1.16405577,0.187406248,1.77405127,-1.24585993,0.26263052
-0.606802091,0.514294884,-0.291322686,-0.524578318,-0.352984861
-0.499765974,0.0660712076,-0.0448017336,-3.43827199,0.285987178
0.0367166788,-0.375121954,0.801888233,-0.414325051,-0.315934887
1.07029072,-1.15725176,0.16084819,-0.601418102,-0.276883425
-2.18574806,3.14440001,2.08371234,0.366515813,3.31673626
-1.85669632,1.59773482,2.68641207,-0.54845151,0.835074486
-0.389796899,0.352738458,0.773285334,0.716999496,0.185352603
-0.507369691,0.818076168,1.21341285,-0.226200246,0.876073856
2.05279266,-0.518081087,-1.38716446,0.676402292,0.267685699
0.211982991,-0.862391625,-0.368973681,0.978237428,-0.370681748
0.479123917,-0.311335062,0.374623044,2.18836389,-0.746424992
-0.698508903,0.303119741,0.351769601,1.1965815,0.819588291
-2.44144393,3.98000777,1.57694581,0.351856236,3.09662447
-1.07476959,0.638540526,1.11938303,-0.703447733,0.756340813
-0.323907298,-0.208877946,0.377330276,-0.452282213,-0.690572565
-0.226781063,0.960950139,0.622698188,0.788579906,1.10645858
0.784017963,1.23984679,-0.236936643,-0.989686326,0.436905004
0.664075326,0.565756525,0.289550883,1.06383546,-0.367368013
0.110798366,0.0625236493,-0.446323066,0.769507529,-0.48272866
-1.08430408,0.92933562,0.985403814,2.11835625,0.907498469
-0.142611695,-0.635972262,0.212263806,-0.0923776712,-0.210897187
-0.72964083,0.0786074978,0.455144941,-0.24862378,-0.428591576
-1.6949484,1.3054561,0.667352212,0.148850151,1.88987537
1.22558112,-0.375947848,-0.68859373,0.00076709111,0.39573119
-1.26833589,2.31121527,2.62107404,-0.402596346,1.58005176
-0.229031864,-0.713755228,-0.143365722,-0.682839711,-0.846963922
1.70264567,-0.644344454,-1.44580728,-1.58364044,0.392387268
-0.756589739,-0.393673525,1.34876172,0.138336851,-0.936127611
-1.05704191,2.31017742,1.21017694,-1.26826749,1.75624082
0.143098987,-1.00878455,-0.209013335,-0.0773152179,-0.498062101
-0.355898997,0.389652472,0.0695276253,0.255654339,0.501691349
-1.37170333,1.49837513,0.181122487,2.04230161,0.251434282
-1.07158589,1.14461794,0.17763973,-0.626493492,1.16579228
0.309571256,0.484252533,-0.582794094,0.722480169,0.122131387
-0.413630901,-0.295065053,0.0280066119,-0.205973358,-0.277648897
2.37019843,0.593965699,-2.13181071,0.638311803,0.578647805
-0.90456419,-0.738859262,-0.308901051,-2.30559684,-0.996319658
-1.54777864,1.78683535,0.74289402,0.671422732,1.78486644
-2.16591253,2.52903845,2.10902889,0.217812124,1.74653816
-0.696463166,1.20109618,-0.213142095,-0.460428876,1.10310451
-1.88002772,1.79219448,1.63618323,0.88876394,1.13503914
-1.47936717,1.45839526,0.987878252,0.84277534,1.39733871
-1.59622791,1.08625275,0.771946002,-0.0405273693,1.49875691
-2.88307604,5.10045632,2.67850892,0.851183022,3.92326473
-0.547707418,0.316438334,-0.30618418,1.56786211,0.214931246
-1.01813842,1.0024453,0.680679144,-0.237044693,0.789700105
0.542680672,-0.557754048,0.256635757,1.13232207,-0.293205496
-2.22254089,2.38544652,2.39671648,0.342970216,2.15593249
-0.033026404,-1.11862286,-0.115340463,1.6368195,-1.09733026
0.646016363,-0.557477387,0.56123947,0.346695413,-1.00742924
-0.0615807218,-1.02759228,-0.969183617,1.69161573,-1.26464163
-1.166885,0.465955706,1.29316718,1.56076396,-0.00208266479
0.438707686,-0.433729785,0.427153309,-1.47160139,-0.886292135
-0.407412169,-1.28319855,0.284068457,0.211121643,-1.25315811
0.675890241,-0.763844536,-0.698784741,2.0489462,-0.605270525
-0.272451459,0.663435949,0.4409049,-0.612769418,1.01539265
-1.38823508,0.150333808,0.657427402,-0.234782605,-0.198774149
-0.165844145,0.0972305817,-0.0693644546,-0.222363137,0.0126966058
-1.9350914,1.58204765,1.52748217,-0.593117499,1.47943493
0.703724442,-0.62173226,-0.975553265,0.191300012,-0.555269773
0.206710689,-0.851642332,0.567112288,-0.0709605358,-0.510068971
-0.937620344,0.266622468,0.566691424,-0.193433687,0.505050586
1.40037543,-1.09841794,-1.30809854,0.0589324016,-1.6096957
0.745158523,-0.403758348,0.137294815,-0.391680774,-0.754628015
-0.947812789,0.15142407,0.682732113,-0.158078982,0.201761234
0.616732133,-0.84801701,-1.43673383,-0.305287982,-0.701462049
0.173448561,-0.839407438,0.356316208,0.881136073,-0.262317294
1.32005558,0.0175223356,-0.208672049,-0.725342837,-0.251631262
-1.02019943,1.20405005,1.39369652,0.586091216,0.332135747
-1.05896409,0.222876975,1.84700526,1.1552336,0.179911091
0.592957172,0.841660318,0.184219225,-0.0821369019,0.890331577
-0.789103664,0.554554813,1.29322185,0.54834098,0.505375112
-0.544258523,-0.145698532,0.59793463,1.54905792,-0.0988257291
0.512022627,0.644510499,-1.54906495,-1.7003652,0.628676614
0.79410159,0.178136625,-0.309575115,0.111548664,-0.203555288
-0.383078938,-0.877995164,0.388378553,1.33978379,-0.614675358
1.35088594,0.323229427,-1.27992153,-2.13484233,-0.27800911
-0.388150299,0.764723711,-0.153118897,-0.0681393891,0.437864129
0.487596101,-0.613192455,-0.557522251,0.364222179,-0.731034245
0.14700631,-0.243450262,-0.103860754,-0.169606194,-0.543607314
-0.709750634,0.714128618,0.766964983,-0.990476429,0.242819184
0.797735247,-0.996178496,0.205398121,1.33978665,-1.09842473
0.294944642,-0.201260223,0.506009551,-0.651486179,-0.458454453
1.32586643,-0.541897505,-0.554537753,-0.752718475,-0.256992663
1.31553803,-0.161919396,-1.71765049,2.2847499,-0.27284462
-0.91523667,-0.223455574,0.676599981,0.427707037,-0.0732207763
0.976543788,-1.09344206,-0.44825942,-0.289040838,-0.846027261
0.88994203,-1.52129553,0.371196258,-1.17179652,-1.46215156
-1.53156464,2.58217683,0.856958372,-0.0759706699,2.09332966
-1.41936776,2.40940428,1.45649248,-0.202187568,2.03253355
-2.65024259,3.26352301,2.50209852,2.03323665,3.04197211
-0.536370044,-0.653901831,0.503406232,-0.448414742,0.472682023
-0.0654004606,0.699317432,0.466170717,-0.679823197,0.693317519
-1.90795677,1.99636509,0.972347681,-0.763093401,1.82523159
0.414355971,0.219430265,-1.06624245,0.121013625,0.232137974
0.106707132,-1.02126575,0.754588506,0.395486747,-1.33158985
0.528967538,0.414378418,-0.552701838,0.302614759,-0.0764776524
-0.681029607,1.20654181,0.473256654,0.328929183,0.262116781
1.26051124,-0.00137904781,-0.787985039,-0.725359032,0.777896269
-0.0582632641,0.177215021,0.402916966,-0.150744829,-0.046047201
-0.173636405,-0.270990668,0.900500024,0.492058516,-0.340748859
-2.04416314,2.47298445,1.45655174,0.459823387,2.0236293
1.27939583,-1.43489608,-1.76369121,-0.86687466,-0.811656725
1.31607831,-0.862663404,-1.84367308,0.386030095,-0.662011513
-1.14134018,0.676317795,-0.154889803,-0.126221197,0.90385969
0.117238766,0.0280061749,0.0986060198,0.428424384,-0.0312875004
-0.791842373,0.569262166,0.715359024,1.16461809,-0.347240721
0.37186456,-1.43407348,-1.33882149,-0.911199852,-1.78205567
-0.56088463,-0.964796677,0.849287333,0.337844235,-0.313757516
0.199152985,-0.360896077,-0.459825644,-1.01285414,0.0476194422
0.235944213,-1.15676615,0.0489518174,2.30288812,-0.585875976
0.374302648,0.634067932,-0.392590551,0.0639511703,0.784956315
0.762637194,-0.730747144,-0.930663657,-0.83639063,-1.30119045
-0.596150909,-0.262348284,0.374720715,0.363401097,-0.154609099
-0.832088072,-0.589660785,0.964928852,-1.44141605,-0.65705733
-0.491225876,-1.39848769,1.5385915,0.944952788,-1.09106935
0.407635431,-1.05588556,0.626964365,0.278005658,-0.451569815
-0.482010516,0.173763687,-1.19665717,-1.09530844,-0.335056713
0.0592958818,-0.397562563,0.545136972,-0.275160552,0.508576588
1.73915001,-0.0670832485,-1.79083042,-0.96069705,0.484732029
-0.0361903364,-0.0285914376,-0.229558696,0.996704871,0.633304207
0.633715504,-0.444006138,-0.939365202,-0.876388751,0.157717642
-0.7236826,1.16302218,-0.0131348837,0.527298684,0.995280044
1.56607672,-1.81667489,-1.11821019,-0.241707246,-1.9761764
-0.261485121,0.317290435,-0.191653917,0.273900546,0.617970107
-0.154417897,-0.856765303,0.043101378,-0.0337923662,-1.11490448
-1.80253586,1.09406841,0.239381091,-2.70619118,0.488513259
-1.08568464,1.52373534,1.15501953,-0.770189223,1.34450657
-0.181182872,-0.503750689,0.86425,-0.893580871,0.383702955
0.584258866,-1.23317889,-0.0531977619,0.0737221453,-1.4371806
0.56897357,-1.54184988,0.388080167,0.2661024,-1.67648721
-1.06794,0.58970071,-0.557491068,0.0078687805,0.421231609
0.0207766929,-0.0577254808,1.0839684,0.143295777,0.605124601
1.5337673,0.0381671223,-1.67937229,0.369359936,-0.277878087
-0.750946841,0.901851147,0.38021212,-0.361474448,0.927077118
0.0534172668,-1.39566332,-0.631136765,0.675975087,-1.32271398
1.25119317,-0.109793583,-0.959838305,-1.93580542,0.413501426
-0.682920031,0.421831959,0.978697444,1.43048115,0.279383966
-1.16917438,-0.69222579,1.1518783,-1.18913211,-0.959537257
-1.23412765,-0.168647099,0.543890953,0.881520444,0.0890404205
1.20450049,-0.207249707,-0.442633002,-0.484565224,0.595284862
-1.60976142,1.6159454,1.88736704,1.42634433,1.43262741
0.464365037,-0.853356278,1.05606732,-1.3182018,-0.578295695
0.171543978,0.707009374,-0.644490464,1.38708753,0.126521821
2.63323826,1.58879489,-2.02179671,-0.0554458844,1.4345771
1.02500875,-0.806412772,-0.614565165,-0.383926635,-0.282973053
0.524629218,-0.44696739,-1.29807418,0.246745659,-1.18426934
0.150062263,-1.51911006,-1.03631678,0.866810704,-1.3387452
-0.424333419,0.335260809,-0.0428948487,0.22660179,0.399872599
0.784059395,-1.17616783,-0.236009989,-0.134284281,-1.13667099
-0.366382977,0.291496002,-0.292917291,-0.340170884,0.682812737
-1.19854466,0.873026563,1.22674488,-1.07579392,-0.30604328
0.233474473,-0.331185978,-1.16217816,0.939795785,-0.18414082
2.29483152,1.56842986,-1.98446985,0.377080871,0.766636261
-0.403388361,-0.601286272,-0.374730554,0.904377916,-0.196736673
0.0898728198,0.088343389,0.304825683,0.821288643,0.266085612
-1.5207462,1.54112383,1.8503332,-1.51848657,1.26587319
0.852768025,-2.44429711,-0.447567182,0.955440164,-1.89993906
1.42577211,-0.60497992,-1.58707047,-0.964476332,-0.096643385
1.87192358,0.489769237,-1.82290015,0.288341436,0.450912062
-1.81018205,2.39912064,1.79026963,0.1894459,1.49316291
-0.601102611,0.292800472,0.393428393,-0.401912912,0.95949184
-0.667020517,-0.0638844545,-0.332423509,-1.351996,0.731196655
-1.00107212,0.322498373,1.52673703,-0.521265046,-0.218758133
-0.88052188,0.102726206,1.17715713,0.210027816,-0.0688531175
-1.19640254,1.62343751,1.91073137,-0.502185589,1.2560111
0.0388319257,-0.710090185,-1.12875671,-2.09408062,-0.197876369
-0.465284559,0.895256162,0.536642434,-1.88748439,0.659265283
1.43494994,-0.0186049296,-1.50166221,0.248235796,0.307670223
0.602214096,-0.6745729,-1.02470191,1.80838021,0.296803587
0.000636614494,-0.658564729,-1.41984238,1.90067956,-0.485798646
0.10554698,-0.245420786,0.202320535,-0.302910191,0.252314666
1.02081029,-0.140537284,-1.01489685,0.504544678,-0.234097823
-1.09768276,0.435419854,0.972082196,-2.19316913,0.81025274
1.23400022,-0.640292288,0.448884823,0.859255647,-0.207579899
-1.2064459,0.897605985,0.566180145,0.691798892,0.980467812
-0.867726013,0.158939929,0.290612855,1.62517884,0.113578873
-1.79642519,2.31892318,1.45270991,0.188055306,1.96168912
-0.888671085,0.389165189,-0.129685057,0.281296782,0.352784915
""",
"""Current,Speed,Load,Torque,Force
0.390114717,-0.0663688334,0.274400719,2.03925904,0.289157066
-1.10688262,1.11379961,-0.538084469,1.73830498,0.715085972
-0.620554447,-0.596525873,0.177437597,-0.990285224,-0.967803708
0.0329257541,-1.22083413,-1.05967897,0.764930177,-0.747859462
0.628551521,0.273444087,-0.0789609303,1.77426114,0.294628896
1.35130486,0.875384129,-1.29120743,-0.343385997,0.278728138
0.648539672,-0.708502287,-0.655597884,1.37789702,-1.0729519
-1.17079506,0.426222598,1.22577238,1.09897366,0.337157777
-1.08258538,-0.183633072,0.136700519,-1.13516817,0.171580798
-0.399009229,-2.02611226,0.628478189,-0.514280176,-1.72599752
1.24395616,0.54024572,-1.22879986,1.10096437,0.0510318885
0.935752019,-0.895130173,-0.0992815566,-0.271325071,-0.901915081
-0.721063179,0.75652535,1.9046852,0.249793863,0.143399245
0.539459356,0.388346681,0.114555364,1.00399646,0.793035757
0.0114742653,-1.66671262,0.277222996,-0.368926195,-1.77753181
1.45981376,1.49929076,-1.33087592,2.75427886,1.61657866
0.934974114,-1.114123,-0.686914482,0.126843648,-1.30433089
-1.10862698,-1.26129658,0.326813388,-0.0533734104,-1.32119466
-0.888197429,-0.376576802,0.984584346,-0.532352145,-0.137006498
-0.072049236,-1.51417879,0.196143807,0.750712332,-1.01917158
-0.0206813746,-0.545011238,0.514836777,-0.770841037,-0.0714084086
-0.426499414,-1.87229746,-0.688457584,1.84138003,-1.99398729
0.499809736,-0.476647182,-0.0824522304,-0.735713072,0.676141377
0.0540014871,0.00877581381,-0.203345412,0.396758183,-0.995231691
-0.876374272,-0.792672079,-0.380919323,0.436490158,-0.766129321
-0.590758376,-0.367098612,0.67130054,-0.203066542,-0.0976925654
0.105020125,-1.56003487,-0.0594128026,-0.100230452,-1.0116308
1.63913534,1.79272639,-1.44144957,0.0588643658,1.8850916
-1.29715028,1.03876873,0.799117573,-1.4588807,1.6980187
0.180328354,-1.17497521,1.12923226,-1.0715054,-0.816235306
0.551980257,-0.371571683,0.0703458957,1.16293355,0.709864422
0.607140474,0.0700096165,-0.590832688,-1.37902656,0.284777352
-0.719921599,-0.339557755,1.25609351,-1.36057288,-0.230163391
1.23121021,1.33974946,-3.1456599,0.766022911,1.40317421
-1.47651739,1.15010517,1.41263753,0.759575601,1.44840898
0.56087937,-0.862562047,-0.895815903,-2.37342124,-0.775117405
0.511068163,0.0628017684,-0.217051168,-1.58670831,0.771289829
0.0998859031,-1.03251155,-0.704852276,-1.00666848,-1.75459941
-0.189449755,-0.435647094,0.610589893,0.533342924,-0.423633864
-0.907155089,-0.706886349,0.569194681,0.262472424,-0.485852743
1.02142991,0.0781088614,-0.597426527,0.571862185,0.145957782
0.069686946,-0.761142569,-0.596554598,-0.386535323,-0.65499811
-0.296749475,-0.676935706,1.03871376,1.17381769,-0.490125136
0.187424134,-0.652718848,-0.178456691,-0.996116021,-0.742090824
0.0375310568,-0.15287683,-0.0522011352,-0.823083048,-0.516618834
0.129047852,-1.67743973,-0.36800008,-1.03213823,-0.558576452
-2.13277687,2.39735554,1.53561689,0.405480521,2.71142292
0.609989604,-1.21359574,-0.86141766,0.303313575,-1.34752164
0.105225647,-0.0293697267,0.724348366,1.21006434,-0.681273264
-1.73910982,1.67900702,2.7272627,1.42603507,1.81578102
1.89737818,1.91361019,-1.47248254,-0.139038316,1.59069278
1.05464451,-1.31631555,-1.73084485,0.0714558151,-1.4062279
-1.3058647,0.266093508,1.35962516,-1.21663092,0.92843156
1.17698676,1.69100275,-0.0866780221,-1.31070987,1.79186745
0.723823786,-0.4787773,-0.549435344,-0.610049781,-0.51317241
2.12031564,3.39414758,-1.22632431,-0.523656506,2.55115658
-0.434122938,-0.805564841,1.04573517,-0.485679435,0.128498219
1.32144679,0.481453949,-0.0270509423,-0.950436069,0.0263790931
-1.6113602,0.607891929,0.711165479,2.10345974,0.452180772
-0.61560846,-1.43612692,-1.01221581,-0.556156185,-0.949434724
0.0832721513,-1.04757458,0.375957878,1.5647356,-0.367469083
0.0348975047,-2.60875507,-0.232788577,-0.500772755,-2.66428939
0.856209053,-0.990057498,-0.990235675,0.346673755,-1.2877869
0.983975503,0.872421704,-1.23954622,-0.537683898,0.866995768
-0.246522633,-1.32931788,-0.761602747,0.2742145,-1.53598874
-0.231085691,-1.6304199,0.603203854,-0.699094435,-1.11611961
0.260601516,0.235999163,-1.21768276,1.75826451,-0.560214395
-0.199008338,-1.0770843,0.432833812,-0.741334783,-0.474908202
-0.68888369,-1.3302843,-0.96855924,-0.191689285,-1.12101294
0.553529376,0.445255507,-2.12935964,0.660153763,0.770347901
-1.08663177,-0.454864736,0.157869843,1.0978018,0.402816984
-0.528193935,-1.35704941,-0.596730924,-1.40828907,-1.48397721
0.574675225,0.0308332939,-1.64417003,-1.33682656,1.19000059
-1.08227157,0.0552854898,1.82750914,0.184678469,0.316003589
-0.0507409232,-0.72534174,0.814490666,0.192077712,-1.05114736
-0.685845426,-0.864680532,0.972467452,-1.57626951,-0.519396366
-0.0422429482,-1.55532419,-0.981698587,-2.25717991,-1.86814104
1.76409034,1.84390505,-1.60199994,1.61923763,0.889690867
-1.01751616,0.745555828,0.791351566,-0.661195013,0.512116503
1.18617929,1.02028731,-0.384328909,1.03471115,0.753069875
0.694076974,-2.17168917,-0.544668854,-0.161699637,-1.75469929
1.35742198,1.4668888,-0.961749558,-0.123307919,1.36359372
-0.0138893889,-0.00925202937,1.55840728,1.24462328,0.110756988
-1.0211095,0.676238714,1.33233572,1.89372216,0.181940396
-1.21208418,0.449534503,0.676708038,-0.491777324,-0.411591676
-0.0518304531,-1.01534034,-0.623514717,-0.508054102,-0.977196765
0.29160341,-0.34735872,-0.434018891,1.98388888,-0.55322401
-0.875675904,-0.611446721,0.325975112,0.144889307,0.946447324
0.0281140861,-1.110917,-1.11372829,-0.187593927,-1.72718844
1.01589764,0.442982169,0.654815437,0.439353915,0.405604734
-1.91660683,3.00678065,1.00468597,1.75064288,2.94708804
0.905162108,-0.32702575,-0.297537027,-1.5908978,-0.0170957111
1.98940339,2.41867051,-1.41097949,-0.0375011573,2.58348359
-0.574414904,-1.3064053,0.268156492,1.63828416,-0.927632923
1.17742435,1.44767004,-1.10461579,-0.2255048,1.67949594
0.118435164,0.603899097,-0.732996123,1.12788839,1.14248991
0.498265812,-0.538336906,-0.469290167,0.402519812,-0.367281699
-2.11046077,2.77208151,1.58943856,-1.24734739,2.23721227
-1.11551364,-0.497812631,-0.570957081,0.769701991,-0.243021169
-2.68796035,5.24038709,2.3209184,0.812171046,4.00812138
-0.194654766,-0.999847551,0.100390379,1.68817785,-1.10318808
-0.643688035,-0.429837924,0.108252239,1.07512616,0.269731444
-0.833990434,0.199140681,0.799358008,-0.34306026,0.43220757
0.729545898,0.36747772,-0.586773568,-0.738742018,0.476401231
1.73152769,1.35120938,-2.16764028,1.15505073,1.33943809
0.117975575,-1.82574169,0.249390378,0.053305449,-1.51262646
1.08802554,0.968103989,-1.2252262,-0.0820452036,0.83344359
0.119312397,-1.24590748,-0.191166893,-0.455850496,-1.01326274
0.827573322,-1.02834599,-1.6568156,0.321194715,-1.1447955
0.335255804,-1.18242167,0.492014806,-1.3686065,-1.05862594
1.0093416,0.384723466,-1.85607437,-1.09654701,0.344757635
0.100011616,-1.16714565,0.847683628,-1.25631882,-0.345659246
0.872048173,0.317730761,-0.912966491,1.32203997,0.127499109
-1.40170122,0.704989222,1.24409231,-0.665090902,0.541862284
-0.790133882,-1.08144721,0.63787492,0.759076164,-0.530738181
1.0831671,1.18325401,-1.18945871,-0.051888316,0.558052647
1.10322299,-0.915991927,-0.893701815,-1.58651381,-0.650939311
0.335098986,-1.91692853,0.431989133,-0.560792014,-1.64179456
-0.0781228644,-0.959166271,-0.0353137865,-1.74328662,-0.261366585
0.221652261,-0.70034763,-1.13187638,0.447660403,-0.216878389
-0.585497838,0.309265759,0.268908232,1.05238952,0.221035914
0.300447237,-0.738211172,-1.30848765,-0.770181652,-0.468766995
0.395900165,0.0625907017,0.181024085,-0.614148938,0.618416897
0.589495878,-1.15434406,-0.089588535,-0.952631445,-1.09980971
-0.335353887,-2.08025688,0.0435979884,-0.912441477,-1.68764364
-0.338378164,-0.799726351,0.851451366,0.126712038,-0.877532086
0.732867492,-0.496170301,-2.19728019,1.62644044,-0.950617607
1.25913477,1.18595074,-0.116835693,-0.288412315,0.592282022
-0.734291294,-0.528327351,0.750176628,0.570748126,-0.402950564
0.943530353,-0.938620871,-1.27900036,-0.388792468,-0.291974887
1.07659198,1.06202729,0.426767529,1.46429254,0.863537469
1.8195859,2.3640582,-3.05078243,1.50897001,1.54686669
1.04849876,0.0176985034,-0.955394496,-0.217061199,0.263388667
0.919040653,0.810719933,0.0660504745,0.43433548,1.02638121
0.627495154,-0.158914061,0.155084934,-0.267984422,0.0528779286
-2.04575155,3.02552595,0.663768765,-0.831141653,2.89809454
-0.122838819,-1.16490249,0.0939291333,-1.62882816,-1.53875566
0.234867858,-1.44713988,-0.936870653,-0.101287258,-1.25628431
-1.17211709,0.216162677,2.12370297,-0.981582417,0.139782454
-0.110584734,-0.640350707,0.190745819,-1.22008269,-1.33174038
-0.216341472,-1.26819965,-0.794955545,-0.30631384,-0.683993104
-0.471728823,-0.661114035,0.615070413,0.604370351,-1.24351567
-1.92411429,2.72955012,0.75220081,0.777702928,2.36351868
0.212559627,-1.22719686,-0.101141717,-0.873753395,-0.795465709
1.28683593,0.282881198,-0.467482762,-0.233370594,-0.0523122324
1.02398416,0.549742017,-0.480991438,0.353936049,0.69020828
0.0288511209,0.295749166,0.0729577118,-1.73650115,0.0659508567
-1.19152405,-0.734634753,0.994711942,-0.700199013,-0.608679132
1.63451108,1.29711572,-0.190715335,-0.933354257,1.13189535
0.301192375,-1.46415717,-1.19232911,-0.773949373,-0.879839589
-1.43931172,1.57271878,1.72457953,0.422319561,1.43704638
0.905157713,-0.823271872,-0.939692217,-1.81249227,-0.956878153
0.607304479,0.146624178,-1.63700702,0.452450827,0.538360599
-1.81655704,2.06765567,2.37308638,0.367718204,1.48795105
0.337176809,-0.815573523,-0.0967229779,2.03427989,-0.445274077
0.820883204,-1.02365066,-1.31579589,0.185705035,-0.943891081
1.33727739,1.31811946,-1.17779874,1.49594647,1.13531115
2.32784951,4.73287151,-3.08288791,0.417819766,4.3332711
-0.657642217,-1.42727157,0.470928382,0.438463864,-1.38532215
-0.720933295,-0.741520043,-0.122291236,-0.902824911,-0.395642034
1.04290986,0.200927457,-0.624094985,1.5669935,0.140813425
0.378793744,-0.774839361,-0.452295644,1.14646913,-1.0109146
-0.719345176,-0.358545389,1.32226058,1.64484084,0.810311783
-1.0393886,-0.594178497,1.1802829,-0.751838762,-0.94256546
-0.319940884,0.460323644,0.137254538,0.483756729,0.963618568
-1.67166305,0.968976961,1.8246055,-1.61958961,0.76414036
-2.25550971,3.77678367,1.11102412,0.686055104,2.54219193
-0.148813355,-0.582842697,0.387039281,-0.77543429,-0.284046149
0.512949991,-0.3437619,-0.116867173,-0.872888196,-0.48475759
0.476740356,-0.420810511,0.100504344,0.460229066,-0.410220462
-0.0151439361,-0.374326618,0.550138132,0.53237217,0.127890968
1.04811732,-0.323713179,-1.02659134,-1.03575261,-0.695708763
-0.467497309,0.192141351,0.40579294,1.36857236,0.354270277
1.00831005,-0.276314142,-0.595016663,-1.15802744,0.528241046
-0.219675293,-0.240987578,1.0922375,1.74240726,-0.691513063
-1.07256598,0.0626517844,1.47120203,-0.0697615233,0.0476748194
-0.270491804,-0.404806347,-0.668191044,-0.476541814,0.497299412
0.81243803,0.13298332,-0.249897777,-0.899212057,0.257759229
0.263522732,0.0994226269,0.59767403,-0.237021325,0.296098992
1.15098609,0.881965127,-1.93591899,0.272991621,0.580875559
-0.269263521,-0.950046727,0.6706589,0.577705398,-0.944474712
-1.04886381,-0.210558421,0.876676746,-0.485324936,-0.409286896
0.000735556667,-0.0556887516,0.727623877,-0.348474427,0.293303675
1.0410822,-1.07337882,-1.33011235,-1.00830682,-1.85150189
1.70501852,1.88783995,-0.892573373,1.41581514,1.92256425
0.687048705,-0.249107256,0.569939445,1.40947397,-0.294876272
-1.98042419,2.59509245,1.96777762,-0.646634342,2.21759584
-0.138792038,-0.84448877,-0.0613986686,-0.519824273,-0.505881117
0.0946336627,-0.710807194,0.294304593,1.6918093,-0.0573425646
0.57667399,-1.14104454,-0.973680816,-0.0398356039,-0.769784747
0.620441672,0.803116926,-0.381408781,0.207677573,0.162983461
-1.2559236,0.586622981,0.66937366,-0.958877526,0.657503189
0.237821304,-1.30474695,-0.397306149,0.860758682,-0.297019166
0.966752543,0.864185217,0.200887208,-1.69440273,0.535256712
-1.04205003,0.506429298,1.49797275,-0.751910621,1.01084806
2.22921262,4.17551496,-2.94304009,0.241746749,3.27106
-0.462606292,-1.60883165,0.302329674,-0.024196045,-0.86840441
-0.295249952,0.745782477,0.187871654,0.307412469,1.25550838
0.537794877,-0.511493099,-0.422819717,-0.786389748,-0.396284074
-2.72138071,5.57622552,0.80442928,-0.969990713,4.73330117
-0.239628409,-1.74762758,0.174976595,1.18191849,-1.05200851
0.398005837,-0.927081701,-0.0440902026,0.829903378,-0.750789383
-0.376643542,-0.772591761,0.127706356,0.0725996019,-0.915934022
-1.08489367,0.63052573,-0.459922176,1.64070863,0.758356767
1.10988369,-0.0230054341,0.610246296,1.65534744,-0.575295219
0.0337973482,-0.396131713,-0.0284587284,0.0177411464,0.213583604
-0.591901178,-0.692508385,-0.622509212,-0.326578015,-0.655252211
-0.881003908,0.14290394,1.98767311,-0.458228999,0.720136551
-0.892474445,0.312829387,1.81916818,0.743686633,0.648211556
-0.120513335,-0.634158882,-0.422355224,0.425699898,-0.413837772
0.362020173,-1.19032054,-0.00892452321,0.888281184,-1.58177502
0.182466405,-0.404768024,-0.936362324,-0.264584588,-0.765584489
1.27639262,1.60927116,-1.37725205,-0.789473618,1.01446375
-0.670846654,-1.33462079,0.594765198,0.582076289,-1.73314949
0.0033347553,-2.21262728,0.211208639,-0.00802896701,-2.19008301
0.707898985,-0.912232435,-1.30733063,-0.724774536,-0.281095222
1.39547202,0.423266995,-0.92682491,-0.366250931,0.487996183
-0.0192298459,-0.77617171,-0.114878813,0.424621386,-0.465544787
0.173833482,-0.835393664,0.606691587,0.563027588,0.24048114
-1.00283985,-0.457918677,0.0945956654,1.47768519,-0.989958064
1.33240204,1.04937192,-0.402541911,1.84540014,0.877601467
-0.389622362,-0.858939266,-0.555720927,0.526724283,-0.988060046
0.765157315,0.238350362,-1.45846104,1.41130027,0.438396893
-0.23392323,-2.62107776,-0.469412339,-0.924529972,-2.35795263
-0.392016454,-1.81367469,0.889517084,1.38546264,-0.752183089
-0.991913214,-0.0140808282,1.29340913,0.795620987,0.147115752
-0.341682421,-1.70650397,1.25897813,0.717800385,-1.83749042
-2.31172377,3.17476004,1.19033236,-0.275465857,2.79823704
0.175697627,-0.17219504,0.813934286,-1.22675649,-0.660584484
0.0226224999,-0.05071387,-0.222621014,-0.366514752,0.35819637
-0.686371825,0.0259114331,0.616437556,0.114662411,0.318170446
0.60836678,-0.0799752552,-0.180994682,-1.5940375,0.498546481
0.275006456,0.337559127,-1.73894799,-0.488669402,0.0733487583
-0.142505259,-0.418892221,1.01916578,1.38159331,-0.450063795
-0.227276726,-0.0949631892,0.120724649,0.182210844,0.173618407
1.13704622,0.0512036084,-0.785942591,1.20383931,0.191113914
0.369482626,-1.46038662,-0.788582642,-0.603032136,-1.12671286
0.87840867,1.75402835,0.398389853,0.0171522877,1.66261812
0.049957479,-0.115909116,0.537803678,-1.44737431,-0.150881949
0.48830264,-0.869931495,-0.746862833,0.0209636422,-0.763557238
-0.411479294,-0.672857524,0.0975500214,-0.0158992888,-0.262023797
0.841578855,-0.50922011,-0.369415418,-0.401896446,0.212639938
-0.162588332,-0.497800286,-0.881682487,-0.602955394,-0.279697866
1.46443521,1.8751798,-1.92148904,-0.703569187,1.23575525
-0.480293637,0.277969303,0.715221685,1.82572356,0.516363526
-0.90315215,-0.434748265,0.199797738,0.550328064,-0.598695517
-0.99066341,0.257826108,1.82337414,-1.36216963,-0.315757658
0.125957543,-0.203436457,-0.877851868,-0.155610385,-0.419109767
-0.512516071,-0.741608445,-0.498768132,0.494180244,-0.452085475
-0.406634738,0.214710193,0.686117901,-0.808756388,-0.144067832
-0.539355731,-1.74401395,0.966537864,1.29848891,-1.39228492
-0.410357135,-0.889737658,0.861797375,-0.29885198,-0.913934298
1.22835267,0.0692598727,-0.967023949,-2.44668915,-0.799308382
1.43770818,1.22248108,-1.3223759,-1.11675446,0.854006832
-1.15153965,-0.586794377,1.69645322,0.0893241618,-0.489701631
-0.12129484,-1.08654095,1.60562332,0.74290169,-0.531459422
-0.054200435,-0.776077869,0.233003598,-1.14068626,-1.70195907
-0.861212817,-0.644047517,1.026121,-0.00453841359,-1.16027853
1.32412479,1.15235937,-0.538891964,-2.04465178,0.311273183
-1.58505977,0.534010948,1.78200521,-0.836063612,0.770676313
0.942603526,0.138207807,-0.0581283139,-0.352446013,0.39729925
1.14415983,0.282505248,-0.645503335,0.682200378,-0.0604709581
0.875245181,-0.573146339,-0.596040824,-1.82778123,-0.339449226
-0.202209534,-1.4979242,0.215618609,-0.539456738,-1.04323673
1.07056091,-0.126152647,-0.936128291,0.103864725,0.303002758
-1.61386324,1.8135715,1.7999142,-0.516568966,1.96138977
0.668193974,-0.197405185,0.227637723,1.72105632,-0.591774397
0.643927469,-0.459981274,0.149400834,1.09074316,0.151427652
-0.137399955,-0.709460882,-0.412433269,0.289007093,-0.9966771
0.374818883,-0.444294621,0.81716688,0.389418807,-0.203808896
0.927423448,-0.263272094,-1.09053546,0.843730511,-0.274626918
0.622987092,-0.169581122,-0.5089111,-0.297440956,-0.301462439
0.113373001,-0.185666016,-0.340219589,0.556898075,0.0730151981
1.50141429,1.80283504,-0.508666218,0.424769448,1.18739836
-0.190142617,-0.988537563,0.325856912,-0.338813238,-0.909199913
-1.08252962,-0.254204691,1.12748864,0.0341394792,-0.319566097
-1.40518385,1.80232871,1.08968673,-0.292827239,1.66015759
-0.725128051,-1.40657147,0.803593821,0.431224571,-1.33382124
-0.601540139,-1.25361487,0.832735472,1.94590921,-1.58206942
0.981729079,0.877428327,-0.494399424,-0.935445095,0.522951785
-1.6417701,1.27906978,0.634174224,-0.811897624,0.765924384
-1.95416734,0.817073429,1.59728447,-0.605778137,1.15129542
-0.226740126,-0.798159783,-0.111127032,1.38732171,0.128059462
-0.137869477,-1.37522698,0.234639051,-0.228879824,-0.733715945
-0.830192005,0.267726814,1.05961716,1.1889778,0.240097769
0.297660681,0.510506764,-0.852046782,-0.0600695617,0.176394709
-0.352861372,-0.562558776,0.57522252,1.71311363,0.00761470612
2.35812791,4.71290699,-1.78758586,-2.04292646,4.18575445
-0.929253856,-0.709752114,1.00135303,0.638537531,-0.948734137
1.64431427,1.94418158,-1.75319122,-0.0244605133,2.01483559
1.3082456,1.8311685,-0.980238514,1.39004446,1.55502973
0.630194571,-1.06850199,-0.576340978,-0.0602331043,-1.15337805
0.308956145,-1.69814252,-0.531322574,0.746763283,-2.07067031
-0.323127057,-1.64696053,0.442895876,0.271664732,-1.94071824
0.766333331,0.0559723681,0.283995269,0.25436914,-0.248877775
-0.631124323,-0.882686886,1.11331965,-1.47908302,-0.575857773
-0.128945926,-0.943048712,0.770116824,-0.877243465,-0.81177545
2.33571758,4.33016821,-1.64926521,-1.4513323,3.47793596
-0.369612305,-0.742799336,0.530894162,1.09589486,-0.664893606
-0.700148866,0.851219653,0.0400720566,-0.952523205,1.52596201
1.77530126,1.72151,-0.558986227,-0.85350525,2.38516687
-1.93380324,2.43291829,1.75741821,-0.0581742392,1.98450825
-0.468443175,-0.871562271,0.234871423,0.540106045,-0.497661618
2.22374334,3.89114641,-3.01410179,0.405071537,2.97084584
0.129743247,-0.636444699,0.0623593841,-0.183359015,-0.524507777
0.350929228,-0.330386063,0.411548401,-1.92533236,-0.417992563
0.207587334,-0.0834152639,0.109279516,-0.585719629,0.418058009
1.47083444,1.51220226,-0.67046936,-0.892419429,1.47935164
0.197633186,-1.44254263,-0.525721003,0.192330977,-1.31703796
-0.160772771,-0.611530729,-0.102201958,1.28973685,-0.198262717
-0.95716993,0.243611846,-0.0306183024,-0.0391461166,0.304658824
0.510843119,-1.94711241,-0.536467051,0.984275729,-1.42465932
0.257693342,-2.10572367,-0.0678971726,-0.874839062,-1.80079025
0.174083397,-1.77636595,-0.555089986,-0.483014136,-1.58489634
0.0177125957,-1.24027786,0.702808106,-0.198318331,-1.45954653
-1.18891183,0.418628205,0.63846652,-1.49446889,0.396877768
0.0164753667,-1.86834385,0.375460294,1.38668331,-1.61572955
1.63830432,1.25209794,-1.38613944,1.38436339,0.717100452
0.108887667,-1.23490834,-0.359756884,-2.04912812,-1.51569502
0.850816679,-1.41887093,-1.70153095,1.97399242,-1.03412482
0.577652049,-0.810849242,-1.09678255,-0.502184913,-0.435234628
1.99710575,3.56005789,-1.72290012,0.246288834,3.17822596
0.391840776,-1.40967694,-0.62057793,0.439885178,-0.819293294
-0.0415795628,-2.12916494,1.2387195,0.302772146,-2.36533546
-0.390456685,-1.80032192,-0.475807332,0.317259925,-1.15145137
-0.341541764,-1.23633584,-0.183629951,0.282244528,-0.372403947
-1.04348576,-0.0840353442,0.0629758313,-1.14558346,-0.0599290622
-0.830233938,-0.868508367,1.34414069,-1.15388062,-1.27879392
-1.0672261,-0.12917153,-0.171356124,1.70658608,-0.448071961
-0.525952265,-1.04030817,-0.00918781712,0.889298046,-0.683114023
-0.575425677,-0.847188364,0.553970225,-0.497382292,-1.42155943
1.07417963,-0.00684977165,-2.30896454,-0.0990884667,0.450644133
1.94973701,3.48938663,-2.41779863,-1.43388599,2.91710705
0.644629566,-1.04300493,-0.114510076,-0.383534035,-0.429675995
1.19281885,0.0969883094,-0.399713655,0.0384778354,0.148128211
0.161537301,-1.26306276,-1.00488917,-1.10570178,-1.07639919
0.141884873,-1.4989145,-1.80575939,-0.415570571,-0.959698891
-1.1787209,0.869539207,1.63132683,0.558168461,0.436033435
-0.0624107677,-1.53257702,-1.06422648,0.391885249,-1.88633364
0.560733096,-0.550267903,-0.864523496,-2.07934795,-0.444959786
1.60290007,0.577984168,-1.31966979,-0.332159345,0.409035139
1.4858238,0.706917172,-0.246572662,-2.1912596,-0.0626884514
1.24397075,2.43323068,-0.669043802,-0.0671894232,2.56800511
0.032225791,-1.69433486,-0.243440897,1.46653655,-0.500790363
-1.8770104,2.65768047,1.85293153,-0.389746677,1.19331655
-1.01767985,0.236506287,-0.252767226,0.135499299,0.901084761
-0.112907717,0.784343042,0.378455461,-0.679431235,0.781723276
-1.11866313,-0.954878182,2.35139785,0.0276411729,-1.45579948
-0.567875894,-0.98296731,-0.46695877,-1.205954,-0.460438844
0.279606585,-0.526628397,0.497147986,-0.314280417,-0.602096831
-0.539613431,-0.186711727,1.05075139,0.286703431,0.756361363
-0.215283302,-0.406795274,0.606997857,-1.25792303,-0.416248575
1.89681921,2.94312811,-0.515745904,-0.821484975,1.87130666
-0.491966759,-0.468725902,0.862836861,-1.64447262,-0.795511625
-0.240332074,-1.26386694,0.129083502,0.793865684,-1.10561565
-0.072815798,-0.24794381,0.236664867,0.53405465,-0.645681281
-1.84579888,0.906219493,0.10062133,0.2859247,0.593384163
-0.174675315,-0.322799011,-0.112266207,0.47324509,0.834760063
0.281059343,-1.45357646,-0.666624324,0.335990641,-1.41902679
-0.384994929,-0.194398927,0.540510468,-0.20958937,-0.159954789
0.518477997,-0.554112529,-0.396554901,0.800520481,-0.265770723
0.0538132132,-0.710418805,0.0236517469,-0.811873436,-0.730969428
-0.154100849,-1.00006658,0.485300851,0.234982959,-1.07498681
-0.819889548,-0.908948869,0.0930323897,-0.576792322,-0.326930814
0.828413422,-0.220755655,-1.37703495,-0.0653626977,-0.18085707
-0.791188437,-0.92904716,0.383952655,-1.3300085,-1.01230843
1.52403347,0.984387919,-0.732244324,-0.219526374,0.863665762
1.123919,-0.375704395,0.151180239,-1.55601244,-0.531322648
-0.798932221,-1.2449707,1.20729321,1.48141183,-1.26315235
0.224859571,-0.850598876,-0.381763089,-0.0374272406,-0.327472299
-0.218138626,0.698509022,-0.261296082,-0.252961876,0.628356875
-0.835340041,-1.11164328,0.840677362,0.958528539,-0.367875603
0.433741249,-0.408024416,0.100614045,0.251178351,-0.436097162
0.245858995,0.388317861,-0.42532103,-0.0129726696,-0.139950414
1.16316052,-0.576637368,-1.2991097,-0.250422486,-0.945153134
1.29059518,1.70760557,-1.36607203,0.917146082,1.34337658
-1.1435245,-0.40258737,2.11737928,-0.162495339,-0.996484678
1.60149452,1.84301369,-1.40635215,1.42230342,1.25712844
-0.0744411629,-1.69438429,-0.0496035117,2.02883263,-0.910633063
-0.0684593815,-0.987586355,0.992524084,-0.962345848,-0.76988803
-1.46025769,0.687357442,1.41930953,1.61422055,0.417837209
-1.61654644,0.634087478,-0.0836612431,-0.600304019,0.305742388
-0.462393357,-0.41765285,-0.993062925,0.0741935763,-1.48144666
0.546545105,0.270948865,-0.222167699,-1.65012259,0.438132199
0.0146441435,-1.86054109,-0.0342164496,1.52175314,-1.67431506
0.136275259,-0.726826575,0.262305217,-1.2001899,-0.79342998
-0.720287017,-0.0879957702,0.344354824,1.072437,0.327519914
-0.328081486,-0.183708833,-0.866311568,0.990177279,-0.326677995
-0.140631147,-0.676423535,0.109152175,0.522268076,-1.34566569
-1.81700488,1.75618095,1.79862907,-0.178479293,1.67040586
-0.752838958,-1.04780136,0.265217203,0.272676036,-0.928270527
0.658075679,-0.290442009,-0.844982021,1.36695007,0.0634541912
0.35373391,-0.595740271,-0.827775365,-1.33361128,-0.967680338
0.32223267,-1.29812008,0.472235546,-1.4218606,-1.78529216
-1.28927084,0.809479965,0.63366953,0.572417976,0.680547586
0.595005493,0.43533589,0.0584469801,0.586179874,0.660069799
0.387559955,-0.614654614,-0.122899243,0.85299487,-0.217189364
1.40821182,0.404136772,-0.371343406,-0.32027675,-0.159546332
0.44962052,0.297450912,-1.55824054,-1.01613995,-0.0304993321
0.967768746,0.0473792757,-0.546317013,-0.947889872,0.119063546
0.27645581,0.216189309,-0.164381355,-1.76799051,-0.0293679092
0.173010025,-1.67538089,0.427414302,0.408902788,-1.02005684
0.547297507,0.132177334,-0.285870772,-0.437208351,-0.202607498
-0.354788961,0.148865667,-0.473038798,-0.34818085,0.240634108
1.02687442,0.472763925,-0.836366293,0.10407112,0.107965427
1.896935,3.88708832,-0.908836774,-0.195818732,3.16106932
1.95593144,3.53662021,-1.73724536,1.03633401,2.88413373
0.685311324,-0.369569997,-1.17523444,-1.28467737,0.260056335
1.28239747,0.591374768,-0.69903056,-0.154086917,0.0595341051
0.37876908,-0.074125479,-0.663116023,0.964255261,0.371109647
-0.935934484,-1.43409652,0.600399342,-0.167683558,-1.19710814
-0.500498149,-1.02153574,0.417298862,-0.694356756,-0.970529238
-1.70378458,0.0206314609,2.03853414,0.945853865,0.04930741
-0.334869713,-1.88349077,-0.242903747,0.215534251,-1.44569763
-0.117784377,-2.12744984,0.748920295,-1.39386549,-1.87028852
-0.191587452,-0.783958294,0.0275447001,1.46555672,-0.962116289
1.6167058,2.50913004,-1.55875991,0.877516939,1.8619357
1.54356956,1.57975102,-0.42848695,0.902240586,0.614835365
0.0688692302,-0.549982324,0.511820818,-0.31811934,-0.940403122
0.895639725,-0.908384305,-0.858811079,0.407275462,-0.118600848
"""]
if __name__ == "__main__":
    main()
