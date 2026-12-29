"""树状聚类图  /  Dendrogram   ·   dendrogram
层次聚类结构
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_dendrogram.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  弱分群   /   prism   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
  02  中等分群   /   ember   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
  03  明显分群   /   mineral   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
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
        "name": "弱分群",
        "x": "Sample",
        "y": "Linkage distance",
        "h": ["A", "B", "C", "D"],
        "note": "十二个样本各有四项特征，使用欧氏距离和平均链接聚类。",
        "palette": "prism",
        "rows": 12,
        "cols": 4,
        "seed": 986623155,
    },
    {
        "name": "中等分群",
        "x": "Sample",
        "y": "Linkage distance",
        "h": ["A", "B", "C", "D"],
        "note": "十二个样本各有四项特征，使用欧氏距离和平均链接聚类。",
        "palette": "ember",
        "rows": 12,
        "cols": 4,
        "seed": 600309001,
    },
    {
        "name": "明显分群",
        "x": "Sample",
        "y": "Linkage distance",
        "h": ["A", "B", "C", "D"],
        "note": "十二个样本各有四项特征，使用欧氏距离和平均链接聚类。",
        "palette": "mineral",
        "rows": 12,
        "cols": 4,
        "seed": 1421921695,
    },
]
KEY = "dendrogram"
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
SAMPLES = ["""A,B,C,D
-0.276267667,0.784016475,0.0750735487,0.409077192
-1.62730924,1.27235011,-1.52611122,-0.335935465
1.77643386,0.579540476,-0.839120753,1.20814141
0.032971503,0.0534224766,-0.663181773,-0.47939629
1.24580481,-1.23793511,-1.21570944,1.55521691
2.51518663,-0.162910554,1.0648767,0.217933346
1.53877061,-0.638268482,1.23357961,1.71506369
2.17535031,0.732911159,0.488772201,0.189989203
1.90600534,-0.550109135,1.12299771,1.19020012
-1.33183552,-1.51362501,-0.248400952,0.956221678
0.251723941,-1.78583257,-0.0163416132,1.11973122
1.22818085,-0.189444073,1.10325812,0.664030252
""",
"""A,B,C,D
-3.18112282,0.493904758,-0.443859782,0.534534867
-2.27113621,2.06089568,-0.668172837,-0.576192382
-0.875945637,-0.760448358,-0.12832616,0.20360606
-0.561938186,1.04976154,-2.91080145,-1.61636124
3.14875091,0.0220277872,-0.30264347,1.37384481
0.424371123,-1.31246196,1.70750969,1.48726947
0.980475929,-0.768831988,0.336738493,1.99817502
3.06076138,0.85778367,0.687525714,0.443442865
-0.299921647,-1.68141886,2.80906358,1.51033995
0.397634758,-0.54764166,2.0276327,1.90706171
0.551301933,-2.81563921,1.92318127,0.899551862
-0.247068822,0.146795893,0.151594745,1.4870036
""",
"""A,B,C,D
-3.30444293,1.27046156,-0.903243137,0.0784570686
-0.96093769,2.6972106,-1.31244698,0.618977948
-1.58394126,1.86515895,-1.29253302,1.56163561
-2.168374,1.85481513,-2.34322264,1.13380476
2.43433482,1.14611415,2.56048212,3.76128753
1.34522933,-0.852907032,1.05367822,2.00036465
3.06293551,0.996935592,0.835192963,2.71892023
0.458998217,0.457962167,0.463903154,4.34497335
-0.926556726,-2.01562308,1.03092557,2.4808611
0.760441498,-4.11069408,0.595879371,3.01258562
1.46384891,-1.03210141,1.20120886,2.78056824
0.919054732,-0.976996461,2.08472901,0.268109126
"""]
if __name__ == "__main__":
    main()
