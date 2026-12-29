"""偏相关矩阵  /  Partial correlations   ·   partial_corr
从精度矩阵估计控制其他变量后的相关
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_partial_corr.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  正相关样本   /   spectrum   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  02  负相关样本   /   balance   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
  03  非线性样本   /   tide   ·   每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/users/explain/colors/colormaps.html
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
        "palette": "spectrum",
        "rows": 240,
        "cols": 5,
        "seed": 317705347,
    },
    {
        "name": "负相关样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "balance",
        "rows": 320,
        "cols": 5,
        "seed": 199662905,
    },
    {
        "name": "非线性样本",
        "x": "Feature",
        "y": "Feature",
        "h": ["Current", "Speed", "Load", "Torque", "Force"],
        "note": "每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。",
        "palette": "tide",
        "rows": 420,
        "cols": 5,
        "seed": 2095164847,
    },
]
KEY = "partial_corr"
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
-1.94068031,-0.929732001,2.02545202,-0.138598756,-0.162175822
0.068335068,0.623015998,-0.193073126,-0.860483226,0.906703923
-0.720821266,-1.93201165,2.16953412,-1.06449602,-1.163059
0.7761984,-0.670866217,0.413035659,0.256323637,-0.46848624
0.137182758,-1.74419559,0.398191607,-0.964790511,-1.56388121
1.21492809,0.214242007,-1.64875879,-0.067662253,0.389811429
0.0950692303,0.122981165,-0.064459598,0.915926873,0.0986614183
-0.14846555,-0.393122113,0.188141674,-0.78422971,-0.273079366
-0.102914823,-0.42283487,0.428260882,0.727101569,-0.763868755
0.40485974,-0.271728268,-0.101563279,0.39455729,-0.461297432
0.645980653,-0.279951158,-1.32081503,-0.731901403,-0.58533388
0.155255082,0.571655299,0.657339143,-1.99525311,0.0871652795
-0.228607171,-0.641097371,-1.08867399,-0.206538626,-0.192770697
1.37722987,1.22537238,0.398576171,2.02959272,0.608111666
-1.50432196,-1.3887726,2.20459301,0.402032908,-0.848820989
0.290146863,-0.624836141,-0.517955843,-0.402639301,0.190733795
2.46598947,0.935063128,-2.2729627,-0.229261735,1.20290497
1.41616044,1.45804684,0.0244725972,-0.360947142,2.33502802
0.864227052,1.43207878,-0.458080005,-0.502498429,1.2087899
-0.373915183,-0.452122892,0.670084896,-0.792806082,-1.04696144
0.209930415,0.316605613,-0.585937867,-0.0805636253,0.1266601
0.235830219,0.937298431,-0.760728898,-2.83943371,0.722687483
2.90958114,1.51112406,-3.30696533,0.0828019136,1.47545935
0.255159573,0.972728574,0.0683653864,0.909861919,-0.175955691
-1.04844387,-1.01147047,0.785867836,-2.08552914,-0.63888978
0.602962681,0.131464644,-0.0920447617,-0.0994870491,0.319605492
-0.681332715,-0.512349075,-0.402181183,-0.706541642,-0.497704297
-1.17267188,-1.57436685,0.25385187,0.30798402,-1.46986047
-0.93737209,-0.400700929,1.14854487,0.517686104,-0.105836601
1.01690667,-0.238445158,-0.444322696,0.371166615,-0.16336373
0.627515313,0.491107908,0.721675993,-1.38422732,0.24325836
0.374188239,-0.235344982,-0.951926677,-0.52189445,-0.442258029
0.119682781,0.249817736,0.736120729,0.248629429,0.782795792
0.465223309,0.296006018,-1.35549513,1.35998785,0.457073995
-0.487645169,-1.08786266,1.43359538,0.413545955,-1.09730994
-0.0961289658,0.770563413,0.513683162,0.3014004,1.32438885
-0.708915426,-0.362893726,0.905217773,0.689259933,-0.705112615
-0.560001957,-1.25223268,1.07116751,-0.847907036,-0.736048792
-0.566822195,-0.599977147,-0.219131442,-1.33603282,-0.709327194
0.349510231,-0.752536638,0.6386196,1.39563679,-1.08454034
-0.29710079,-0.19341094,-0.267425716,-0.678171136,-0.623076779
-1.7980324,-0.975841796,1.57659885,-2.31139074,-0.422177289
0.792882748,1.22815671,-1.40349005,-0.931234089,0.6556147
-0.217544067,-0.646529052,0.934165415,0.0993621798,-0.957683599
1.07846898,1.35010996,0.325728925,2.18090294,0.589316536
2.39891883,1.5362404,-1.28821972,0.824502055,1.65841773
-0.524889555,0.317611155,1.3610119,0.545063242,-0.474420477
-0.185977785,-1.3222182,0.678497122,0.4526846,-0.854457939
0.4883738,-0.917371013,-0.559549139,1.33607849,-0.973024934
-1.08452682,0.213141294,1.33844748,-0.681505521,0.162590984
-1.21355666,-1.03222447,1.5534113,-1.20381425,-0.877519763
0.630959742,0.100533144,-1.54063282,0.0957012114,-0.516645012
0.457130316,1.01454564,-0.417887405,1.50947245,1.01706427
0.551989147,-0.449415406,0.22430749,0.302353178,-0.588025321
1.40587716,0.612514198,-2.53571607,0.299027876,0.765026349
-1.93819688,-2.54471918,1.12975401,-0.833057983,-2.4610564
0.590183709,0.144467063,-0.656621371,0.201055031,0.502439559
0.786600608,0.838199334,-1.38271252,0.491508741,0.786176898
-1.75045607,-1.93506363,1.637118,-0.914885084,-1.53239084
0.587690733,-0.440727237,-1.57341116,1.47708088,-0.506557334
-0.835613167,-0.32123359,-0.272523029,-0.271212298,-0.223188202
-0.729568974,0.214126994,0.283432306,1.29107634,0.0633542438
0.715765241,0.587165276,-0.333823352,-0.0742611642,0.329009658
0.0401978602,-0.401536176,-0.489891362,-0.197525173,-0.667673544
1.01077798,1.17500377,-0.400542055,-1.60558945,1.35678182
1.09336012,1.51608078,-1.08759048,-0.73558969,1.56717005
-0.614690371,-1.14990139,-0.799920382,1.80286373,-1.5634827
0.191029284,-0.347446449,-0.984328246,-0.509230884,-0.54248077
-1.86129025,-1.05760057,2.37682962,-1.82723895,-0.869912449
-1.29633756,-1.69680893,0.746316128,-0.652351528,-1.67903193
-1.77766793,-1.40741019,1.96945833,0.425213455,-0.408141741
0.41130663,-0.429399418,-0.0664961286,-1.45103471,0.144152775
-0.418559771,-0.323804665,1.4681461,0.540305672,-0.274564313
1.91058872,0.802002007,-0.730008425,0.0696816845,-0.0656961565
0.75863284,0.28468403,-0.00758376889,-0.0735362546,0.575797615
-0.544325734,-1.34011519,-0.713482287,-0.440032494,-1.01115036
1.35094391,0.370542849,-0.199590126,-0.405190739,0.544103739
1.29492413,0.395975146,-0.605919421,-0.553076307,0.699243396
-0.471036269,-0.602149852,0.185523214,-1.84967944,-0.00211383867
-0.208218245,0.420924403,0.0165921254,-1.26028863,0.248542775
-0.336146921,0.921586869,0.699666572,0.524835713,1.20851528
0.395042481,0.693738965,0.0817799383,-1.04269679,1.13015026
-0.206642888,-0.216063295,-8.36617454e-06,1.16362901,-0.880795339
0.962459323,0.931366424,-0.458212816,-1.56070857,0.255924793
-1.54879447,-1.67712677,0.319571868,-1.3370679,-0.892332684
-0.0556946695,0.287601533,-0.492328117,-0.242366578,0.941077626
0.0569087164,0.773067977,0.589370895,-0.0688520288,0.956877412
-1.15971133,-0.305881335,0.568770031,-0.976279862,-1.24077518
-1.49417686,-0.932863194,0.96541534,-0.452215635,-1.04586784
-0.197835959,0.130774507,0.0177006172,0.582560381,-0.182724543
1.19993399,1.64964848,-0.496779595,0.189320069,1.37317981
1.31536695,0.856312959,-1.45099585,1.07228914,0.687166225
0.209572111,0.164472467,-0.404312111,0.259563846,-0.0235061827
-1.14316832,-0.179288947,2.03566128,-1.44385756,-0.555256561
1.01217962,-0.490769635,-1.35033916,1.65081236,-0.79409845
0.0994300612,-0.0251364854,-0.700426963,-0.433203699,0.19986218
-0.478613579,0.079643165,0.272619684,1.9400962,-0.202201617
-1.88646268,-1.12692482,1.30340019,-0.0936574475,-0.605199098
0.126256736,0.529280365,-0.89505695,-0.850868633,0.988716098
-0.649468497,-1.49229767,1.73826904,-0.79620002,-1.63737146
-0.155226146,-0.76284492,0.611784418,-0.969076949,-0.279916698
1.92073155,1.04769294,-1.154863,0.622027353,-0.0735234081
0.596337403,-0.262244614,0.030063796,-0.885433031,-0.0156687743
1.33687124,0.744722937,-1.26407327,-0.232206307,0.0910144043
0.166632485,0.199456184,0.81597802,-0.229787766,0.292476752
-0.844903252,-1.49849048,1.8684536,-1.08922443,-2.564771
1.79253399,0.231299818,-1.51208432,-0.0979151547,-0.3644036
0.44472465,0.0593632476,-1.02929664,-0.00135178916,0.196767378
2.08991356,1.35665772,-1.01954202,-1.38571531,1.03861605
-1.43251093,-0.775225096,1.35234171,1.80114433,-0.558182251
0.387101645,1.38438553,-1.94071274,0.132147398,1.50231254
-1.13335622,-1.38477378,0.969636096,1.21340657,-1.82068375
-0.104835813,-0.4801103,-0.805070951,-0.542883441,0.33156794
-0.203089418,0.888385177,0.0624878304,2.96139369,0.075029744
-0.353637032,-0.244135612,-0.0174100601,-0.00486061597,0.282105877
1.18469097,1.34211368,-0.993020628,-1.38264044,1.15867113
0.168945547,0.945448129,-0.212331848,0.599569948,0.426568007
-1.83941086,-2.32029932,1.14641045,-1.63006528,-1.797785
1.21170251,0.942628215,-0.831363024,-2.30276003,0.666436611
-0.137420777,-0.0675297653,0.499092234,0.284394531,0.237569887
1.15013606,-0.0758933125,-0.850742084,-0.141947355,-0.146345422
-2.99083089,-2.1198955,1.40833407,-0.35396164,-1.9012516
-0.853776743,-1.40174555,1.12797644,1.64187354,-1.15934761
-0.483213724,-0.798164673,1.03542846,0.262878783,-0.673434567
-0.417991797,-1.18543794,0.796961579,-0.868066522,-0.422205276
1.60684695,1.93806121,-0.62431146,0.356109812,2.66218392
1.12864575,0.87514382,-0.214148162,0.565225877,0.394580479
0.541706459,0.870213415,-0.34374712,-0.703585186,0.956550427
-0.334542854,0.418871318,1.85691115,-1.19093184,0.173033027
2.57467221,2.46896914,-2.50853296,-0.877433746,2.67029757
0.371992902,-0.145132518,0.310439355,-0.233333425,-0.504360847
-0.419976739,-1.6558282,1.48430065,-0.204164797,-1.00684506
-0.100395639,-0.174896585,0.208767023,0.402987046,-0.523553608
0.131208862,0.338199491,0.123217873,0.267374742,-0.536414247
0.790166937,0.278853246,-0.0910095786,-0.854363995,-0.587690929
-0.729186007,-1.3543907,0.576220034,-1.68097652,-1.02853094
-0.275776053,0.607610944,-0.524237801,-0.278416541,0.919420263
0.728125232,0.199459832,-1.39449505,-1.8825508,0.136372402
-0.0526514813,1.25493628,0.646163473,-1.07415615,0.868765717
-0.887147097,-0.957035351,-0.0736752208,0.441997275,-0.931204263
-1.33893994,-1.90482628,0.803964615,0.759945286,-2.582558
0.276329804,0.657440433,-0.542433023,-0.406170437,0.168280563
1.31666969,0.138653421,-1.20136005,0.395141474,1.04945168
0.141205227,-0.76811967,-0.618832304,-1.01299757,0.420502533
-0.635720162,-1.00544552,0.257999513,-0.555843483,-0.657282471
-0.95411402,0.22927623,0.524800372,-0.87450816,-0.258821703
1.58061961,0.451096957,-1.02081496,0.677794432,0.187219412
0.00720124753,-0.721664392,-0.0697150751,-1.58835793,-1.02360514
0.0602835525,-1.16069898,-0.0159729928,-1.8202572,-1.24854337
0.324889785,0.0365688119,-0.00540476234,0.706580066,0.114286347
0.827577893,1.03455367,-1.84238241,-0.714333213,0.742611027
0.411009026,0.390113754,0.635991551,-0.00840106826,0.511775987
-0.229890872,-0.631036274,0.304278285,0.649318128,-0.353538997
1.35584989,0.417397862,-1.19704663,0.799629504,0.204608667
0.349725453,0.998382886,-1.24662779,0.885868313,0.983560155
-1.24915986,-1.2680389,1.38512964,0.864765975,-1.79873022
-0.344390824,0.207459155,-0.305822756,-1.58590667,-0.493368246
0.131846043,1.11770734,0.489754969,-0.34824368,-0.427482223
-1.60032126,-1.47860833,0.970411607,1.40186901,-1.35174054
0.0498495952,-0.128270899,-1.02175965,1.29531296,-0.115866257
-0.60408198,-0.157081479,0.0167498403,-0.138867964,0.470191349
0.165328807,0.103622986,0.114072526,-0.67884748,-0.437868432
0.0428814536,-0.42176856,-0.2961607,-0.213764109,-0.702984593
0.905789473,1.31685696,-0.906102857,-0.651156342,1.02604225
-0.949000431,-0.160109461,0.587286913,-0.186967563,-0.855460724
-1.2774084,-0.879031172,1.07272381,-0.223356323,-0.834077416
2.14561148,0.383078657,-1.8127079,-0.590359208,0.752254226
-0.201916127,-1.66434264,1.07801225,0.107009695,-1.45573824
-0.25328164,0.271053247,-0.0336490804,0.717290152,0.425697113
1.53051478,0.698344309,-0.45032648,-1.69919367,0.0472910582
0.232786122,1.23120734,-0.221731795,-0.39729897,1.71439635
-0.522099578,-0.656248842,-0.0518713222,0.682777373,-0.255017273
-1.74774598,-0.333265955,1.92836537,0.810763457,-1.24595878
1.7576537,1.54420253,-1.29419312,1.09814157,1.08527551
0.179994911,0.0504538695,-0.498112074,-0.907042692,-0.0919414977
-0.395864867,0.890112567,0.474236159,-0.689443112,0.83979505
0.679823389,0.408795258,-0.964310841,-0.612074736,1.1320479
0.0805454001,0.855285475,1.21409445,-0.828800454,1.30203238
-0.986167491,0.282840223,2.61537063,0.206864044,0.254699402
-0.266018298,-0.16238805,-0.204445377,1.09799649,0.150509172
0.179971616,1.21860579,-0.714048932,0.233985358,1.15910399
-0.15001222,-0.291930292,0.930326934,-2.88537859,-0.481270709
-1.12516918,-0.570559977,0.527866556,1.17101664,-1.45342271
0.900692869,0.749935678,-0.240043316,-0.694508488,0.793606518
0.40014735,0.0236999774,0.14432553,0.022875147,-0.0441666626
0.840230502,0.274507761,0.111127388,-0.746957564,0.525541752
-0.200291209,-0.121406818,1.30237773,-0.245443274,-0.274787732
-0.864217365,-0.0824110029,1.08475606,0.678485137,0.349547387
-1.27661609,-0.00147964175,1.17681109,-0.297808127,-0.152799251
-0.535150408,-0.335008407,0.0224403072,-0.525683713,-0.211810921
0.592652601,0.599321513,-0.237534797,-0.787019706,0.367564418
-0.18078896,0.415388293,0.93052989,0.0707242824,1.47068063
-0.648000356,-1.23007045,-0.532869794,0.276226839,-1.22410038
-0.0790342805,-0.645771746,0.154108599,-0.00473739471,-0.352526886
-0.648757186,-0.552410772,1.8731177,-0.511084894,-1.22091063
0.569251622,-0.0322273251,0.104892613,-1.21425961,0.188085451
1.60392514,0.364106274,-0.49746664,-0.938024062,0.244119424
-1.49430479,-1.7545919,1.11207316,1.25293222,-1.31451469
-1.16457731,-0.852271252,0.65272383,0.575245173,-0.761335364
-2.09689894,-2.09026969,1.40115181,0.984523889,-2.65829883
1.17790004,1.59000794,-1.36622944,1.52868191,1.58857365
1.1120629,0.574770291,-1.72317793,-1.31343838,0.806924349
-1.18705914,-0.997341003,1.23344381,-0.248478277,-0.575409746
0.974151049,1.46451153,-1.14107715,-0.76027247,1.5684074
-0.0151925217,-0.411671787,0.393130636,-0.18364135,-0.598105454
0.26160841,0.357736706,-0.55016503,-0.00234641195,0.634145463
-4.03830224,-3.54990827,2.12500448,1.64613778,-2.43807509
0.165052503,-0.299296404,0.406649292,0.613757666,-0.547191837
-1.24796366,-0.329316561,1.84506114,-0.258733797,-0.0168580672
1.34042771,-0.157178044,-1.09620331,0.481446771,0.0588376633
-0.482748098,-1.28981661,-1.27515377,2.35827125,-1.0236003
-2.10315222,-0.47488659,0.606859462,1.2044058,-0.654686975
-1.12297655,-1.74359487,1.44138972,0.0342729304,-1.09119471
0.635829463,0.317713838,-1.19157591,0.998486792,1.01577606
0.459153677,0.0414797115,0.271077151,-0.134955914,-0.358403066
0.75374001,0.757143682,-1.7106105,-0.46225055,1.25150041
1.01908359,1.13582713,-1.02273863,0.356388385,1.46352527
0.269307656,-0.21856256,-0.474850573,-0.95091122,-0.745595763
1.40711795,0.431385082,-1.28257057,0.44622054,1.21887638
-1.21279577,-0.699246584,-0.53175055,-0.882244215,-1.23389337
-0.718873073,0.454719274,0.124074046,-0.957424947,-0.260967229
-1.67532733,-1.73788612,2.09349085,0.309699646,-1.00343798
0.944522325,0.278189209,-0.507209132,-0.360797194,0.368443893
0.533819664,0.45985368,1.18530757,0.814917194,0.155770203
0.891131221,1.48915502,-1.54653648,0.417212952,1.8634598
-1.1375685,-0.525838814,0.684504757,0.0875877369,-0.926915912
-0.401199011,-0.0182630565,0.47888347,-0.588011764,-0.15990479
-1.27424171,-1.24767756,0.735277167,-0.992623839,-1.06311233
-0.100519721,-8.83888596e-05,0.596142457,1.10379777,-0.270244065
-1.43250532,-1.13305796,1.96066807,0.114011173,-1.53903473
-2.11332581,-1.475707,1.32514569,-0.632868152,-1.52684898
2.1729181,1.27336111,-0.364179108,-0.578287485,0.964000898
-0.083659042,-0.525019923,-1.51422328,1.07883183,-0.816886471
0.582250197,-0.0991447067,-1.2508515,1.66849819,0.071072716
1.24449085,1.08726808,-1.40094287,-0.214242864,0.590400476
1.22000069,0.905478959,-0.463652599,1.04485733,0.516476238
-0.348021105,0.071674713,0.866132682,-0.829510429,0.406571367
0.58886576,0.804520886,-1.75347215,0.150919326,0.606905646
-0.664038956,-1.0548947,1.33263089,-1.06277724,-0.765394158
-0.71045849,0.11198762,0.457923136,0.076238299,0.884204889
""",
"""Current,Speed,Load,Torque,Force
-0.431762322,-0.0758215444,0.169381475,-0.153703261,-0.671194971
1.24443868,0.14517236,-0.662418926,-1.62694315,0.371370452
-0.866064903,1.04106167,1.19350236,-1.21736627,1.25359228
1.12221523,-1.02280255,-1.82641764,0.11185896,-0.784014973
0.620498541,0.589092193,-0.672080342,-0.769281518,-0.167443971
0.390368876,-0.241386103,0.0763261607,-2.75037691,-0.29611096
1.79176853,-0.0561988299,-0.348812561,-0.602535356,0.69595629
-0.478729772,1.06626464,0.260898656,0.78257579,1.02321579
-0.31407148,-0.621197121,-0.0354003261,1.20635876,-0.923179384
0.626717848,-0.338836371,-0.480321412,0.112595364,-0.205635705
0.931571526,0.0533943354,0.17651229,-0.742316465,0.322733195
1.3916749,-0.848928308,-0.115573218,1.97347048,-0.623477373
1.49073428,-0.532522701,-0.772513623,-1.22337659,-1.4282236
-0.336510665,-0.157060297,0.840809572,-0.70581791,0.600614569
0.0736892308,0.441383079,-1.12009504,1.68027203,0.847663968
0.724935056,-1.22255051,-1.39909333,0.0783642467,-0.749250687
-0.462848595,0.502384437,0.351539425,0.493688122,0.377109645
-0.352467698,-0.935799169,-0.133231884,1.66216767,-1.44845824
-0.069037937,-0.0923742065,2.04834713,0.669972684,-0.922973262
-0.606941438,0.00999119199,-0.371139136,-0.373951693,-0.40328678
-0.596765941,0.549018219,0.859785582,1.52517581,0.636074844
0.281632635,-0.517446483,-0.449302491,-0.0271007391,0.0900693009
-0.844120348,0.488099589,-0.27361015,0.0952752201,0.477085853
-0.363370549,-0.0280806736,0.574678627,1.46285379,-0.23311539
0.665082138,-0.019866165,-1.08111337,-0.119446475,-0.322575505
0.223318875,0.15050251,0.0417791513,-3.61841877,-0.0270861326
0.490376573,-0.162474956,-0.940377337,0.266879125,-0.240756352
-0.622297176,-0.00120330089,0.674504181,-0.757346899,-0.617951416
-1.19975075,1.40848514,0.93743255,1.02317565,1.7435116
-3.22816124,6.55400749,1.52777565,-1.1794242,6.36096299
0.531000273,-0.167980147,-0.484502776,-0.248010207,0.245012341
0.322015344,-0.920533492,-0.41245397,1.76887618,-0.0462216402
0.915044288,-1.38390753,-2.34834286,0.611290689,-1.22665083
0.714358353,-0.370804405,0.203608709,1.57252459,-1.37422699
-1.57430704,1.60517884,2.7626385,-0.165235448,1.13255273
0.81270488,-0.62914666,-0.716640159,0.858057625,-1.13128695
-1.34932339,0.999505671,-0.370597455,-0.440255898,0.324447456
-1.04594239,0.0530612407,1.24533841,0.389564366,-0.16660353
-1.70865878,1.55707731,2.35778612,1.0068457,0.910768202
-0.240401181,-0.888366517,0.283558209,1.39754219,-0.935676638
0.672170689,-0.351227019,-0.275228539,-0.535762793,0.130801208
-0.190307166,0.473832159,0.55367154,1.07860845,0.613488958
-0.354928999,-1.37912073,-1.53450902,0.585956093,-1.13692919
0.753815952,-1.22737938,-0.788195761,-0.130272393,-0.675176723
-0.700374434,-0.245739338,1.9783204,-1.35009194,-0.0411754991
0.888612428,-0.864062601,-2.31813542,1.82631468,-1.08348082
0.37183239,-0.416731123,-0.000704348402,0.596345986,-0.144161619
-1.76389901,1.30666703,1.709428,-0.879623646,1.18737582
-0.281208526,-0.0882049246,0.723848493,-0.837660604,0.658221748
-0.173122113,1.42955357,1.04423555,-1.78683198,1.00992079
1.60875935,0.612760072,-1.6879581,-0.191229446,-0.0155664614
1.0222468,0.198822139,-1.39847841,-0.676514795,0.0880063826
-0.194870267,-0.328656261,-0.524256036,-0.434456516,0.13938748
-0.761233552,0.502124394,0.323628514,-1.16862892,-0.121828527
-1.72062485,1.8825554,0.498906225,1.92010857,1.6371198
1.4638866,-0.673756578,-1.77608567,0.39255648,-0.540184668
0.770424531,-0.790668172,-1.04459524,1.52167159,-1.37975351
-0.80446333,0.599217824,-0.25023195,1.315414,0.471546496
0.279556211,-1.04119583,-1.85352923,0.581476764,-1.43328292
1.21190066,-0.698757652,-1.71690011,0.130205035,-0.0723772521
-1.93089869,2.15361945,0.67437848,-0.0883875106,1.57692984
0.420409902,-0.684090218,-0.862265218,0.111647662,-0.192345456
-0.972591002,0.0293024432,-0.312044521,-1.77690566,0.678171806
-0.0655959396,1.11898607,-0.239523552,2.27439316,0.701030081
-0.0781495229,0.389236103,-0.812125614,0.368073702,0.243588524
-0.532853549,0.252793286,-1.00273351,-1.2456049,0.0161128013
-0.545032088,-1.32856503,0.828224195,-1.13807128,-1.34554095
0.105081513,-0.0132746481,-0.971056887,0.193992655,-0.0929185067
0.626133371,-1.64864985,-1.37656665,-0.3326192,-1.86280656
0.0943237235,-0.530469653,-0.432448406,1.88634194,-0.778451285
0.645594072,0.527806592,-0.679363203,0.238367091,-0.0195268207
-0.55431854,1.05341113,-0.838466669,0.282273746,0.44141553
1.87214185,0.167259633,-2.30019664,0.248612726,0.47066718
-0.398566651,-0.0541821561,0.258290248,-0.221273522,-0.273962661
-1.42824309,2.3036902,1.84938798,1.1980512,1.49149427
-2.24988395,3.48466622,2.14221759,1.24512863,2.75078788
-0.565985089,0.187745281,0.69323439,0.211527277,0.577761668
-0.617328736,-0.151587628,-0.635484277,-0.31209889,0.364687343
0.411594695,-0.581063777,0.318532983,-0.769298799,-0.328675003
-1.43894084,2.42476674,1.13383417,0.630500306,1.54059101
0.115180305,-0.761753867,-0.219370396,0.823826,-1.17358395
-1.07825743,0.295522833,2.31647163,-2.08399396,-0.447162026
-0.975313745,1.84688803,-0.102746559,-2.45072111,2.01199773
-0.212542596,-0.901152133,-0.143819857,1.21797225,-0.761312707
-0.37935766,0.505506632,0.393992132,-0.772803661,-0.332843906
2.2961441,-0.488386704,-2.03533617,0.934146836,-0.494564523
-1.01724159,0.362306898,1.36220065,0.828296987,0.64206967
0.15737582,-0.942630874,0.606892056,0.0883964887,-1.49765891
-0.965790438,0.337579245,-0.574219047,-0.183687705,0.640597354
0.0757787124,-0.775505894,0.417802999,-0.774642287,-0.0465689792
-0.740608571,-0.196588158,0.795500876,0.421267894,-0.723928334
-0.47182253,-0.519636839,0.813970838,-0.205935347,-0.959634337
0.314534569,0.330851856,-0.415182033,-0.49124414,1.12991459
-1.34651944,0.920993539,1.25116263,-0.0617494939,0.833396017
-0.627248253,1.0789226,1.3340413,-0.409046466,0.309122929
-1.33342362,0.38381056,1.28267771,0.352234258,0.190795476
-0.0775785225,-1.12202826,0.89946141,0.610705591,-1.32344076
0.581262046,-0.797047727,-0.833490507,2.05686068,-1.06090712
0.789632871,-0.800991175,-0.141056851,1.61532829,-1.13461308
0.482761455,-0.793906621,0.172642272,0.627469506,-0.591653479
0.0296841784,0.00570282801,0.40378909,0.126354717,-0.275366981
-1.28189032,0.0762997547,1.63582949,-2.46126249,0.288356677
0.444973203,-1.78022855,-0.460851928,1.11585948,-1.32342584
1.73363175,-0.30995443,-0.297163861,0.613176106,-0.453541055
1.95821504,-0.0606185817,-0.750765617,1.96789791,-0.00958449686
0.763675727,-0.545379352,-0.247707074,-0.388806618,0.0353152151
-0.646320799,0.599782258,-0.983228078,1.55578776,0.69739415
0.242128907,-1.09420751,1.07846555,-0.72818152,-1.30411864
-1.05796794,0.000187949316,0.400814453,0.466556477,0.442461015
0.667382195,-0.593473834,-0.938244042,0.319959249,-0.653158769
0.332528339,-0.793588557,-0.932069747,1.56319231,-0.0992922283
0.344789482,-0.790760776,-0.181173652,0.789738401,-0.805120478
1.44092899,-1.04692572,-1.07612689,-0.669679162,-1.13369265
-0.791863822,1.10827012,0.197188928,1.95485673,1.0751046
1.90802409,-0.100328409,-1.5828586,0.57877395,0.290054238
0.434942536,-0.48464431,0.192639246,-0.283473543,-0.651323217
-0.447611188,0.543163677,0.215735481,0.0349306184,0.147601448
1.12174145,-0.72319327,-0.779993776,-0.0250444241,-0.84458738
-0.983881473,0.569795655,0.465347083,-1.56654015,1.27862729
-0.727365867,0.31258646,1.1963765,1.17750253,0.599907302
0.32449603,0.549991963,-1.06721634,-0.359579425,0.456515682
-0.945268655,0.329516562,0.535714488,0.727271234,0.197386677
-0.361112972,-1.53163107,-0.656985343,0.26823302,-1.58329526
-1.46503158,1.98936499,1.39042603,0.192075785,1.87851813
-0.120297482,-0.807494137,0.0630317078,-0.313734494,-0.991652803
1.89104916,-0.780137096,-0.920652327,1.40819903,-0.437830343
-0.275142401,0.312148015,0.0406321912,1.55232903,-0.0580396321
-0.0367360963,0.416796734,-0.540399499,0.726750862,-0.384531135
-0.836434687,0.249640497,0.597176063,-0.995169823,-0.617870195
1.23936347,-0.544684608,-0.437569324,0.636212286,-0.643640523
1.20555219,-1.37594356,-0.865829301,0.756519371,-0.553678176
-1.51624807,-0.0055770845,1.09301528,2.26707824,-0.327458438
-0.233972571,0.240630981,1.17878637,0.00143181441,0.0709220275
-0.169438117,-0.42815107,0.217329086,-1.65998594,-0.564055139
1.10029585,0.10230516,-2.31788758,0.335907387,-0.271798632
-0.795898476,0.3852997,0.932665171,-0.136970826,0.39787617
-0.604224892,0.878426953,0.750026936,-0.0913202506,0.319755765
-1.11232592,3.00790022,0.595801114,0.612377398,2.83705857
0.592176079,-0.54362954,-0.811532616,1.09500899,-0.393257065
-0.805723864,0.911969357,0.83257701,0.96556234,0.353311167
1.54192981,-0.619322661,-0.988555677,1.15795008,-0.902874253
2.78164584,2.19711364,-1.82512993,1.09228007,1.81022886
-0.813911717,-0.618771306,0.567082022,0.232875619,-0.598263311
1.57703276,-0.0743829199,-1.45401939,0.406000235,0.966286346
1.83717091,0.148260507,-1.06653234,0.164260228,-0.439387214
0.551483456,-1.24531818,-0.74039387,-0.426767694,-1.50893079
-1.50080349,1.12993697,-0.105650015,0.78193562,1.51084864
-0.835046998,-0.398259619,-0.0533345454,-2.11755377,-0.629004729
0.330368092,0.300267635,-0.476033208,-0.992801856,0.979518923
1.04330554,-1.62628462,-0.436376928,-0.0739994311,-0.912938464
0.874844421,-0.0342777929,-0.446664014,-0.426840229,-0.216436392
-0.355715835,-1.08528828,0.794785388,1.39657037,-1.00509983
0.974715987,-1.4274603,-0.186525726,0.234278614,-1.05384534
-0.690142939,0.479585157,1.07878464,2.00152069,0.519875385
0.542617652,-0.448815004,-0.300927412,-1.81944572,-1.06554216
-0.604639919,-1.98564607,-0.669473237,-1.03405175,-2.4736275
0.223173289,0.172744781,0.717613467,-0.396452109,-0.0991180453
0.656519057,-0.715056441,1.18555445,-1.8315893,-0.5955825
-0.0367453328,-0.661954538,-0.00284467117,-1.17138495,-0.120780065
0.302944737,-0.993777505,0.970470076,-0.29350581,-0.750489126
0.805806249,-0.470058483,-0.288409424,0.0527637381,-0.791279971
1.09020745,-1.11039422,-0.927586753,-2.39051199,-1.5057022
0.314561559,-0.462822969,0.253336958,-1.62837565,-0.84836523
0.0351030664,-0.999030419,0.0325741224,-1.50723643,-0.715631493
0.126880969,-0.997690848,-0.466707515,1.10615655,-0.643154626
-1.03213437,0.231150653,1.26825428,0.6558579,0.0292465945
0.585487465,-0.447768469,-1.14123282,-0.409426557,-0.323862995
0.330082568,-0.516344451,-0.961391478,0.19543416,-0.420145701
0.739965468,-0.795331782,-0.398896,-0.488106374,-0.899837515
-0.347871958,0.409552885,-0.128784531,-1.52793327,0.0341666037
-1.41637101,1.433986,1.86478879,-1.61318186,1.21069415
-1.59491413,0.376766531,1.36875939,0.755224493,0.509500978
0.544058915,-1.38129176,0.468066881,0.417959811,-0.765373627
0.741772287,-1.04935016,-0.908712334,0.963628693,-1.15531665
-2.35013619,3.33429998,1.65890314,-0.797225608,3.12349088
0.386298188,-0.680270241,-0.655624254,-1.0891435,-0.566913785
-1.44278688,2.75691449,1.32003435,-1.10288433,3.12003166
-2.27041063,3.46041857,1.383748,0.582405906,2.00308902
0.382690841,-1.65329028,1.57615209,-0.866611614,-0.686081503
1.98901829,0.607794442,-1.98814116,1.63438318,1.00277975
0.653988831,-0.88529056,-0.872405242,0.93718531,-1.02625452
-0.638778413,0.212184665,1.08826931,0.903779213,-0.0850032684
0.953622749,-0.703952777,-0.184290084,1.06854076,0.0400514191
0.694534796,-0.522500161,-0.860648192,0.604710004,-0.283152231
0.386631841,-0.834213816,0.423611428,-0.841815603,-0.511196121
0.0114320688,-0.0315043008,-0.0615529341,-0.488164585,-0.233105716
0.714666628,-0.289474781,-1.06295617,-1.70266276,-1.2798406
0.275146152,-0.863813419,0.755587689,-0.807770219,-0.739965188
2.24986831,0.124754282,-1.38110553,-1.24456877,0.453757441
0.326721951,-0.168378931,-1.31321449,-0.60800154,-0.0883069175
-0.157430592,0.863186545,-0.816418663,-1.371924,0.941483001
0.880056367,-0.989794865,-0.471833392,-0.478150569,-0.79851738
-1.15922957,0.841269891,1.22897817,-0.204579002,0.146960448
1.21552499,-0.865519755,-0.256146103,-2.14297365,-1.1020791
-0.231512909,-0.494770144,-0.35205117,0.456982079,-0.157128828
-0.379866082,1.22289049,0.662587983,-0.890103246,1.20771985
0.552558572,-0.756576608,-1.15324711,1.79902155,-0.512330787
0.548557543,-0.901547271,-1.09399894,-0.0779081976,0.0103185812
-0.0655895644,-0.272576646,-0.178586019,-0.961616504,-0.343571218
1.37040384,-0.354121646,-0.836959906,-0.786749261,-0.50177779
1.85799845,-0.457822611,-1.31063414,-0.345667224,-0.403762748
-1.39979245,1.86284287,2.13896755,0.54051417,1.59085839
0.0664548451,-0.365070715,-1.14388846,-1.6779437,-1.1289639
0.364731228,-0.375265637,-0.138649464,0.649697738,-0.454364544
2.21740093,0.70905257,-1.73315786,-1.13912628,0.661740869
-0.858677797,0.604616195,0.84891658,-1.08727872,2.22432664
0.880096352,-0.628981947,-1.17504091,-0.311225341,-0.296182789
-0.365230173,0.000400011524,0.223066024,1.39429544,-0.233802262
-0.347589524,0.0120163146,-0.594934594,1.48124249,-0.139342425
1.3792922,-1.125045,0.0727674301,0.473525342,-1.31702927
-0.85017463,0.403989067,0.562990972,-0.162492688,0.0209642263
1.01210857,-1.12020914,-0.526631669,0.599251012,-0.512033701
1.34275155,-0.519370161,-1.53602604,0.0780112744,-0.649478003
-1.46320976,0.179598829,-0.00592574709,0.319274799,0.0772957341
0.16314975,-0.579346617,-1.06986534,-0.527339271,-0.681158517
-0.466516263,-0.640097981,0.372538936,-0.423599318,-0.909303056
-0.636181295,1.27330548,-0.30491604,-0.889421922,0.750697469
0.101410773,-0.595997739,-0.259206108,1.63722257,-0.282285904
-0.660919397,0.345708851,-0.625391762,0.410536362,1.01247608
0.891278717,-0.878617804,-0.365413183,-0.525656996,-0.993335567
0.197312411,-0.16476694,0.754556547,-1.16052172,0.406895023
0.051636862,-0.848278881,0.113708479,-1.18541288,0.479533034
1.68880214,1.14114639,-1.17146516,-1.34020067,0.450533506
-1.10928212,0.606615564,0.504266578,0.0159630137,0.241184235
1.77369768,-0.573564631,-0.853970237,-0.63276883,-0.630704522
-1.4634538,1.0327705,-0.054014204,0.0481282804,0.141935805
1.21542736,-1.04440407,-1.52752111,-1.6907312,-0.759757447
0.89803949,-1.15277291,0.448215134,-0.676017026,-0.707438829
-2.01987257,2.94040797,1.08748043,0.938209467,1.98007208
0.216457043,-0.867027299,-0.236646701,0.0410416156,-0.402302464
2.23423112,0.27038047,-1.72115232,0.0930175655,0.259786594
-0.0935560657,-0.108752666,1.10997984,-0.0181320548,-0.141032132
1.52116613,0.916015508,-1.70757114,-1.02713002,0.563997755
1.37237113,-1.7273958,-0.467772311,-1.0614797,-1.78096729
-1.30093635,1.87759468,0.547595981,1.73407934,2.02106338
-1.07204134,-0.0963932486,1.5161891,-1.13004931,0.280470454
1.02453145,-2.57777111,-0.661556679,1.27250202,-2.48822223
0.812374197,-0.375687497,-0.225583821,0.548785713,0.217120473
0.573093486,-0.821671497,0.447482959,-0.859065771,-0.335333915
0.718325492,-0.0145154666,0.197189723,0.33034001,-0.397292784
0.0631191379,-0.597403032,-1.07365526,-0.801946864,-1.08099329
0.935773118,-0.437970943,-0.137461675,0.0618699972,-0.185512306
-0.235597352,-0.168294898,-0.729412919,-0.311843513,0.991366007
-1.02399693,1.22688941,0.248992573,-0.129204695,1.03311266
0.241693797,-0.405818184,0.38331793,2.1339113,-0.0785909025
-0.492095823,-2.2847462,0.352883419,1.91900461,-1.73530733
-0.314676629,-0.326016026,0.614226698,-1.6437537,-0.704822768
0.519505525,-1.64581994,-1.06221083,1.43630154,-0.877069139
0.868447851,0.0806800097,-0.27564237,-1.28902649,0.0733635028
-0.863957366,0.182808839,-1.45405628,0.160138096,-0.1357963
-0.1476047,0.162811951,0.0762002744,2.20169838,0.582080258
-1.06791517,0.151779044,1.53125346,-0.0683032745,0.0532302438
0.523410026,-1.87580474,-1.33973093,0.256341087,-1.94417349
0.638069131,0.220594987,-0.234805097,0.603102368,0.223155064
-2.31299892,3.92265554,2.14936167,-0.517909165,3.6767573
0.0970097227,-1.22708465,-0.294532787,1.02590899,-1.02323256
0.569825189,-0.265952785,-0.879553009,0.716498432,0.131753925
-0.56887986,-0.401257002,0.761906038,-0.143002139,-0.448186662
0.266383625,-1.06731387,-0.524353353,-2.37611548,-1.00593441
1.33741252,-0.154794396,-1.75845036,-1.16602474,0.10064836
-0.390813574,-0.47120802,0.742698623,0.0672892993,-0.372731419
-0.955895079,0.555244259,1.05760018,1.26395059,1.37906845
-1.00024596,-0.0774894789,1.46037121,-1.2407454,-0.987043021
1.90172734,0.322713636,-1.19837182,-0.176384584,-0.0194660042
-0.453934784,0.0108126961,1.03200768,-0.654885691,0.0475993635
0.657548956,-2.05996145,0.288568689,1.35843082,-2.3245972
-0.55371977,-0.235617115,-0.173549024,-1.76766909,0.113352942
1.54026582,-1.21598216,-1.7889125,1.25476001,-0.240301248
0.401780304,-0.163251626,0.879001337,-0.257436095,-0.0337184662
0.853737763,-0.18680281,-1.02881381,1.76931044,-0.242586134
0.327444051,-0.627502587,-0.455278319,-0.129449659,-0.0754642571
-0.190517045,0.570215727,0.965936157,0.384841554,0.197664686
-0.110466562,-0.350132177,0.893573509,-0.274509095,-0.791565133
-1.57327794,1.26833256,-0.640698281,0.80396869,1.16143568
1.44569707,-0.148557672,-0.15680418,-0.805682273,-0.234461815
-0.393336633,0.328758056,0.945096808,0.338660377,-0.148336472
1.36674655,0.173755914,-1.53723874,0.0625011927,0.287886039
0.0743094898,0.593517882,-0.176723357,2.26227604,0.543711968
-0.312974155,-0.343649093,-0.223992434,-2.18688619,-0.890707834
1.50139782,-0.649499527,-1.94628391,-2.57496889,-0.301499715
0.172968456,0.0509182685,-0.279885697,-0.236287904,-0.806976329
-0.581011345,0.130453362,0.108262384,-0.964870031,0.131880812
-1.26468419,-0.552280312,1.28449702,1.79748704,-0.231966761
-0.504887889,-0.087611754,-0.305869716,-0.101772773,-0.402853554
0.906081731,-0.459528255,-0.397831503,-0.37915892,-1.1508275
0.983007018,-1.18615758,-0.0514780145,1.85873838,-0.821395072
-0.285858321,-0.140927987,-0.74706465,0.515790834,-0.926774722
0.637383326,-0.145913636,-0.474145485,-0.917220563,-0.454113425
1.05474121,-0.0481013545,-1.38290125,-0.800575782,-0.057538108
-1.18720128,1.95217885,1.31963222,-1.25465919,1.58660853
0.0778714735,-0.0968466413,0.128461882,-0.477190132,0.425894481
1.06236486,-0.0910498995,-1.56591868,1.16679089,-0.434701065
1.37821094,-0.132591152,0.65862691,-0.249585212,-0.386980273
-1.84020138,1.79709981,1.91221783,0.0821375676,1.55337307
0.127392281,0.0542870129,0.557481084,0.180460357,0.232108908
-0.245335334,0.716721884,0.938699297,0.83991432,0.922971613
-0.807163817,1.04201258,0.975362677,0.698212447,1.1206005
0.0177798831,-0.866938912,0.0824806454,-1.03385944,-1.04818293
-0.500114242,0.925596508,0.183364651,-2.29500051,1.02596349
1.18866379,-1.55342049,-0.850150765,-1.83541423,-1.39678952
0.0477453235,-1.28130781,-0.576531652,-0.679954189,-1.256275
-1.21848647,0.367739421,1.98253037,-1.28276147,1.00796647
-0.330084117,0.0558923312,-0.79750053,1.54670477,-0.277565325
1.08624579,-1.21835571,-1.27303269,1.05574235,0.0998834426
0.18993729,-0.422947094,0.256127751,-0.815861695,0.08825943
-0.308653541,-0.329568325,-0.151075966,1.59671252,-0.676029243
0.22883487,-0.449972493,-0.454817348,-2.19712135,-0.305396973
0.986012159,0.0158383155,-0.162947837,0.166457772,0.226418841
-0.57573705,0.834186812,0.572217802,-0.0595620945,0.479267745
0.491532943,-0.596616167,-0.40287461,1.44693016,-0.647181277
-0.547604272,0.29688226,0.70386557,0.881923444,-0.486812551
0.394003227,-0.517770567,-0.971379779,0.614660551,-0.559862526
1.12642452,-0.303032137,-0.808078582,-0.75948115,-0.539325859
-1.76729211,1.59014876,2.11957626,0.687257426,1.64499507
0.849309632,-0.547043083,-0.55864462,0.717979213,-0.222665344
-0.103338616,-0.714375077,-0.650760888,0.793958728,0.25726075
-1.60637665,1.60812462,1.61270486,-0.992425072,2.15148649
0.755415803,0.403622331,-0.481813699,2.09589438,0.383089006
0.223217746,-0.350135222,-0.0421330608,0.459091796,-0.632670539
0.560652024,-0.396218089,-1.023222,0.295436411,0.0611748309
""",
"""Current,Speed,Load,Torque,Force
-0.14190973,-2.43523285,-0.177418075,-0.445379329,-2.11290124
-0.308811502,-2.14164341,-0.0739593599,-0.911040545,-2.78493399
0.91424832,1.18667616,-0.163578132,0.274909833,0.89892489
0.77669985,-1.36018317,-0.896914395,-0.475478286,-1.64713087
0.873195892,-0.0352925373,-1.45258337,-0.185124389,-0.259900508
0.0965906695,-1.80597733,-1.021205,-0.47368931,-1.29653099
0.686861334,-0.163172492,-0.790990158,0.22628797,0.0118631744
0.287294603,-0.431085689,-0.255488822,1.34593344,-0.0904061458
0.539095521,-0.0355620875,-1.34938625,-2.13633338,0.270005561
0.207163804,-0.861199632,-1.1984623,1.22881776,-0.544580576
-0.641092053,-1.0349282,-0.652763091,0.384497416,-1.28087091
-0.915882819,-0.679908093,0.850788243,-1.33507583,-0.240081853
0.396997433,-0.0333925687,-0.920517848,0.835007617,0.698731619
0.330452822,-1.25949236,-0.967997482,-1.14571412,-0.704039836
-0.498098799,-0.930778824,0.402603966,-0.267258838,-0.455193001
1.26450083,1.34069383,-2.28828236,-0.0713600035,1.06154502
-0.878727771,0.644332433,0.582024644,-0.466507813,0.0300755355
-1.19054771,1.42425707,-0.115387847,1.3453608,1.15114155
0.359589953,-1.28579567,0.595676134,-0.323146417,-1.23503946
-1.56837265,1.65927061,2.35853901,0.793101466,1.66559651
-0.00560879377,-1.60188627,-0.582819885,-0.042577794,-0.459916244
-1.03328406,0.287522006,1.09797189,-0.0615852287,1.28391831
-0.244194168,-0.282941759,-0.999928774,-1.2801105,-0.388612882
1.49454025,0.171455365,-0.270525686,0.279670828,-0.445810245
0.0464566418,-1.30825974,-0.156915593,0.667392355,-0.454792822
1.45632744,0.957351898,0.295310457,-2.09567946,0.970982082
0.175613621,-0.371645081,0.193479086,0.318853589,-1.23795669
0.922293739,0.508503322,-1.11939177,0.392775953,0.651592486
-0.232567575,-1.00847242,0.294449351,0.794496716,-0.943563598
0.175946862,-1.09148973,-0.16807053,-0.260592927,-1.29153689
0.928557339,0.404170924,-1.81444998,-0.624680931,-0.452491385
-0.557985594,-0.498595926,0.352361869,1.61560915,-0.653167022
0.528214906,-0.659602807,-0.234184903,-0.229030361,-0.519614765
-1.74164385,1.29684146,1.03265403,-0.429091534,0.906284076
-1.79689209,1.74113971,1.88793918,0.0901242967,1.0758452
-0.934065555,-0.644422037,0.0158728499,0.210074886,-0.68242734
1.92809151,2.82118847,-0.613940502,-0.0308172449,2.7862066
-0.0689842464,-1.22389638,0.239085601,0.717112004,-0.5694714
-0.94033056,-0.691803162,0.613824217,2.01172679,-1.10966537
0.0147009698,-1.30929798,0.781766701,-0.993598942,-1.42341235
1.39556016,0.30199425,-0.871347911,-1.11160401,0.0567949468
0.35244563,-1.03024356,-0.0880530328,0.949989582,-0.910298043
-0.136138494,-0.992956041,-0.0369449828,1.24574511,-0.550759989
1.17972293,0.861045965,-1.78917622,0.661300629,0.821008827
-0.421984531,0.290307106,-0.275832885,-1.39507608,0.245695379
0.579020281,1.04837985,-0.107475554,-0.0577042369,0.247748807
-1.1831291,0.510370281,2.1228296,1.16458711,0.0326521656
0.911111335,-0.617907651,-0.434633222,-0.968176521,-0.685051682
1.65651226,1.37737488,-0.524219727,-0.469624529,1.67035665
2.04568401,2.13118204,-0.797319353,-0.850364664,2.64842928
-0.100617247,-1.11194071,-0.681143575,0.994012311,-0.192759158
0.672054971,-0.230542676,-0.860743188,0.58181131,-0.44599769
-0.156185047,-0.924818113,-0.542566572,1.1240602,-0.564750014
-1.06493381,1.27096733,1.17113627,0.0729699857,0.940981407
-0.151634717,-1.6364892,1.55301175,1.47088072,-1.33234163
-1.41498107,0.901180625,1.66580492,-0.189818345,0.67904703
0.936183465,0.020583832,-0.549321529,-0.438935463,0.0980616274
0.952442973,-0.186391158,-1.35659178,1.31722407,-0.37265067
-0.977375589,-0.749436659,0.534949635,-0.00693069739,-0.454631855
1.72378274,2.15802102,-2.75004762,1.36311408,2.38799259
-0.816988155,-0.207538812,1.1273887,0.473773194,-0.156946435
-0.431664933,0.90847914,0.265722356,0.80338429,1.42208218
0.0855211754,0.0452134651,-0.717261569,-1.06106956,-0.00345843861
-0.173683047,-1.72291365,-0.174781883,-1.05122201,-1.05773582
0.127075265,-0.235222147,0.152230064,-0.16353963,-0.294469594
0.694776383,-0.836981616,-0.0817374565,1.62102406,-0.0859701191
2.01556916,3.35656851,-1.9974042,0.786435617,2.97248648
0.61634789,-0.552002409,-0.894417552,1.0257937,-0.0455192343
0.751349793,-0.0944055032,-0.178349897,1.12314954,0.0594701253
0.608608996,-1.27787091,0.0398169683,-2.50560198,-0.996538298
-0.506334499,-1.4418093,0.221920423,-1.11663764,-1.27138356
2.29260393,3.30675728,-2.27295972,-0.823240218,2.65773887
0.221217967,-0.0372091394,-0.282947305,-1.13049283,-0.281188894
-0.201704278,-0.870161911,-1.05954289,1.23719026,-1.28071979
-0.480112478,-0.202369472,-0.525969379,2.65062425,-0.0967507164
0.416458051,0.831946313,0.263226049,0.827413922,0.389229887
1.54249542,1.88720089,-0.49940305,-0.233580306,2.76603341
0.592898161,0.113303633,-0.596705925,0.411356057,0.459514552
-1.15869227,-0.323359008,0.384659246,0.478018837,-0.6084688
0.37880784,0.163307746,-0.507420944,-1.38743495,0.568975167
-0.976468488,0.0740943935,0.365877576,0.944037803,-0.512881224
-0.411345492,-1.69162551,0.637383389,-2.24830417,-1.30800223
1.04410039,0.296754623,-0.503888524,-1.36065351,0.700182505
0.49778615,-1.3705848,-1.18422087,-0.189613402,-0.734862856
-1.24201715,0.301113511,0.536101728,2.10392142,-0.124410341
-0.490526279,-0.961656547,0.460798279,0.17564027,-0.515939156
0.229531422,-1.13176737,0.0867480896,0.720428096,-0.736314945
1.33328887,0.598605099,-1.31366479,0.342640852,0.770592809
-0.780969469,-1.01807293,1.02494054,-0.428396423,-0.818414811
-0.186079813,-0.0654213996,0.469350343,-1.17288014,-0.220755701
0.273937672,-0.612539925,-0.352007769,-1.98250114,-0.629666247
0.732242688,-1.0799939,-0.881682167,1.5238848,-0.695162853
1.01312006,1.35781038,-0.119237511,-0.759667134,0.953127896
-0.623293269,0.46541726,0.798439189,-0.188331647,0.319944364
-0.951831657,0.513873605,1.06110515,0.688767748,1.41495983
0.697943144,-0.426215906,-0.138511338,-1.80202868,-0.293922675
-0.395421278,-0.552476423,0.790710803,0.764971833,0.113198431
-1.79438932,2.82540889,0.450169744,1.76437409,2.34328227
1.22074778,-0.730036731,0.0317791411,-0.564394301,-0.432098585
-0.385720508,0.280430268,2.02032326,0.116633107,0.950926204
1.38533352,0.141773391,-1.10641926,0.736474876,-0.29913811
0.670380154,-0.131604221,-0.454156208,-0.132588145,-0.478869673
-0.39509455,-0.637985929,0.0221242976,-0.20318248,-0.831581193
-0.368566249,-1.24997101,-0.303303138,0.37258382,-1.22028957
1.80570585,1.72776722,-1.39787603,-0.210316013,1.56217106
-1.20462687,0.133210427,1.11946925,-2.23054831,-0.386732076
0.498734647,-0.493987634,0.0182248342,0.170214149,-0.627094337
-2.6875115,4.66845532,1.46138715,0.436545505,3.72590101
0.0370056323,-0.871387189,-2.54549602,0.37012469,-1.25756018
-1.52104666,1.35386344,0.836940932,0.196203739,0.521860256
-2.22007295,3.35919933,1.90529147,-0.69732087,3.24630105
0.520335,-1.15722513,-0.143213081,-0.0374717396,-0.706749549
1.20757144,1.16259322,-1.28206373,-0.887090707,0.710203661
0.276798101,-0.86343611,0.214181883,-0.74798976,-0.332758542
0.465985219,-1.43335243,-0.0380224628,0.949498265,-1.14859698
-0.469975682,-0.878190758,0.82074792,-1.46085172,-0.558905659
1.58045375,2.28562579,-1.13253032,-0.00601679762,2.2869461
-0.0363103929,-0.928000015,0.101718861,0.613222223,-0.440022763
-0.430943716,0.0260832546,-0.725464432,-0.244207421,-0.330043893
1.95463257,2.843929,-1.62209599,-0.413045599,3.0568546
-0.522610833,-1.06976955,0.069649529,-0.190451344,-0.0454168457
-1.99253317,3.23780653,0.543289453,-0.761852493,2.86780443
-1.00315385,-1.03876345,1.93082608,-1.68518723,-1.55985418
-1.8692229,1.93838503,1.48169159,0.386175308,1.70920587
0.343665476,-0.928271731,-0.680492025,0.787413665,-0.266936551
0.199733114,-0.230245753,-0.508204333,0.998384944,0.297227217
-0.299466818,-2.48051037,0.119156579,-2.15074305,-2.99577704
1.43906527,1.3923373,-1.35955906,0.397624943,1.38840471
0.985409554,-0.939563293,-1.79173398,2.16687316,-0.358109724
0.0336807446,-1.68141161,-0.159687927,0.783990141,-1.42086
1.61026516,2.35709247,-0.89475317,-1.8078254,0.371583504
2.02816741,2.56056841,-2.05901828,-0.919327002,2.15593199
1.46236923,2.47795598,0.203834606,1.72831064,2.12321342
1.30519931,1.16540886,-1.36278532,0.244840293,0.884233288
0.724031007,-0.528014676,-0.319537227,0.107212728,-0.356470196
0.124168789,-1.20212759,-0.83954083,-0.446590731,-0.679084368
-1.06437194,0.356873297,0.229502453,1.07411669,0.0977838496
-1.13513447,-0.142903047,1.18817918,-2.05085013,-0.207529103
2.70687552,6.35928365,-1.5871993,0.895973911,5.9786835
-0.484194803,-0.915061801,0.218023894,1.30183895,-0.993950722
-1.08708729,-0.513556934,0.275848504,0.277191008,-0.49197067
0.37222391,-1.36793067,0.21087936,-0.482121836,-1.62048733
0.692396615,-1.79128576,-1.190432,1.48544428,-1.23326483
-0.969026028,-0.524876989,0.315369338,2.62896019,-0.652860384
-1.92460985,2.18195251,0.986624862,-0.908076617,2.55147894
-0.381731296,-1.25128782,0.236268621,1.04140313,-0.345653236
-0.730075748,-1.83259968,0.648371987,-0.722113898,-1.31745829
-1.20560468,-1.08651536,0.674520193,-0.206924509,-1.49076514
-0.413170263,-0.884373938,1.65619022,-0.208619145,-1.43179481
-0.21553885,-0.367981218,0.534698916,-0.80034922,-0.176942029
-0.287261258,-0.482895082,1.4074202,-0.260270203,-0.815751801
-1.56436394,1.28066816,0.746650955,0.181381029,1.46177542
-1.94776048,3.06997495,0.972491094,-0.696585163,2.60819434
-0.133060724,-0.820839399,-0.262851781,0.603936546,-0.562056297
-2.14005135,3.02731864,2.71573916,-0.657878605,2.89580148
0.471283104,-0.66485971,-0.418911109,-0.275690208,-0.307961135
0.626703673,0.246508502,0.130479019,-0.082130727,0.486036935
0.397541374,-0.947375368,-0.89517474,-0.668861022,-0.768619115
-0.497740574,-1.16315551,0.416935266,0.0217639467,-0.266489482
-0.606152605,-0.478807419,1.0275329,-0.233859144,-0.976918987
0.232574522,-0.587232833,-0.809312218,-2.29801049,-0.66341506
-0.808349853,-0.139054164,0.639915843,0.27585185,0.238736537
0.958390443,-0.150033162,-0.876527062,0.628350154,-0.5220314
1.16078063,1.46938617,-0.670516386,1.20932777,1.79289384
-0.691207996,0.577023369,0.145211285,-0.674959196,-0.189123608
0.785338586,0.966897978,-0.014512123,0.38110164,0.0848537268
-0.129337651,0.205799613,-0.924756885,-1.1128141,0.448804926
0.418322126,0.0949592437,0.752301924,-0.40361185,-0.90150678
-0.637818657,-0.189047267,0.84191331,0.155960309,0.483096436
-1.3207122,-0.440455706,0.823886276,-0.0399391355,-0.620991661
-0.118036912,-1.1015312,-1.18474131,-1.67358554,-0.550217501
-0.096972564,-1.95648584,0.79663617,1.34966685,-1.47148356
1.90413852,1.98607414,-1.04680622,-0.789398292,1.40932848
-0.24656868,-1.77046786,-0.118192612,-1.87832818,-2.06941562
0.109291608,-0.765156532,0.0203147132,0.604603849,-0.784872926
-0.138650291,-1.3426408,0.3548603,0.681178856,-0.958665092
1.62425515,2.23164217,-1.14758533,0.234816717,2.9199542
-0.108262371,-1.11299024,1.20938763,0.989488541,-1.91452609
0.8871475,0.223922122,-0.767352819,1.0367221,-0.248772943
0.109882872,-1.82281898,-0.305424396,0.7459024,-1.49266568
-2.24124758,4.09256089,1.44985823,0.214424396,3.06293227
-1.35152115,0.943256739,1.65524955,-0.204449799,0.654517713
0.605993762,-0.168202391,0.678326086,-1.29812394,-0.445261434
-0.62331192,0.0531481089,0.207042553,1.08166775,0.329199149
-1.46061294,1.09536635,0.894037014,-0.0997264283,1.55737581
-0.149158938,-1.5877639,0.706241625,0.0464324609,-1.57908938
1.83430871,2.24283009,-2.12740969,-2.10664697,1.8419338
-1.3068074,-0.188819036,1.06791581,-0.606987505,0.381583214
-0.320110822,-2.09830323,0.483070624,0.563929763,-1.53048552
-1.6859387,2.06500385,2.05039411,-1.64637059,1.77299055
1.26518994,0.802892656,-0.554003515,0.17571282,0.547098479
0.549351159,-0.466384704,-0.451213025,1.2339403,0.374866196
1.67435298,2.02480721,-2.24521699,0.115829044,1.73742433
-1.32701,-0.126642308,0.552841219,-1.00161603,-0.270857081
0.336463153,-1.66971862,-0.186537785,0.00481599261,-1.13417398
-0.147306499,-0.956791133,0.00480614827,-1.1620247,-0.95999956
-0.138501938,-1.00144514,0.76589528,0.779357664,-0.864333514
0.300233825,0.340346736,-0.473403926,-1.11872177,0.609033133
0.851227777,0.0686304129,-1.19904957,-0.0207524028,0.254203371
0.509715657,-0.106872441,-1.41122398,0.904282543,-0.277879533
0.0906616137,-1.22545555,0.0636670239,-0.691197782,-0.684205671
0.306505559,-0.98120824,0.160074565,0.957238357,-0.465028762
1.60232471,1.18354022,-1.61558539,1.42649692,0.581102565
0.209146841,-0.825725867,0.078633449,0.646281424,-1.22679859
0.527903661,0.2517516,-1.33898326,-1.61780249,0.295486914
-0.822294463,-1.07551156,0.641727542,-2.0551531,-2.03057819
0.813131718,0.551525737,-0.715009062,0.223125942,0.257394832
0.211935532,-2.71495394,-0.535357282,0.832445231,-2.46147183
1.06858637,1.11065088,-1.31257225,2.2764397,1.11649262
0.731510006,0.191112622,-0.636469384,-1.04131639,-0.392817471
-1.68057688,1.11330678,0.783930526,-0.595901099,1.06484937
-0.971336877,0.280070502,0.649557774,-0.690124772,0.683078328
-1.40231414,0.649375087,0.676651925,1.40124015,0.504278993
-0.431141455,-1.21533632,0.211273208,0.848847949,-0.546672669
1.4243883,0.755536009,-0.727426825,-0.556577713,0.3183881
0.367749592,-0.29482278,-0.117548017,1.0398166,-0.769299399
-0.174125314,-0.671315161,-0.606855691,-0.220092998,-0.790551734
0.328756896,-1.79112463,0.0142333926,1.12097721,-1.98870808
-1.96469692,2.58480893,0.905807372,-0.376420693,2.05981598
-0.580579058,0.0196258152,0.667468644,0.526649624,-0.415986808
0.706443104,-0.0571710777,0.201938254,-1.22655122,0.269253787
-0.0461825146,-1.28580313,-0.0960680924,-0.11484869,-1.20011665
0.48155231,-0.784404813,-1.22444543,-0.838808519,-0.9665556
0.324896198,-0.22160153,-0.747871077,1.30232399,0.187745447
0.469087954,-1.28327144,-1.28267288,1.00623348,-1.18726129
0.0163206053,-0.947206897,-0.0616688676,0.968447183,-0.733126775
0.404798148,-1.37507003,-1.02006271,0.961442604,-1.26862444
-0.00979418301,-1.24544463,0.455060413,0.309700379,-0.991218043
-0.0367319153,-0.738129139,0.464240213,-0.978781986,-0.656723196
1.09622447,0.540828964,-1.50385963,1.78949309,1.17235087
-0.702079919,-1.0723784,0.713091208,1.93617504,-0.53676207
-0.787730616,-1.07510593,1.22146012,1.03341834,-1.05453992
0.930559322,-0.206458411,-1.05334617,0.732599142,-0.371563937
-0.161735675,-0.507481638,-0.643304818,1.38098619,0.228856497
-0.31260812,-1.97945017,-0.158965954,-1.79938627,-1.99727267
0.345949592,-0.511815756,-0.598476185,1.46244342,0.16214809
-1.00661807,0.0134826372,1.35295482,0.451454797,0.0787036386
1.07685434,0.290417653,-1.30774866,1.23270581,0.0625304786
-0.134354619,-2.1306374,-0.777989374,-0.379875672,-1.72249206
0.628006801,0.0745892675,-0.0630715341,-0.735929759,-0.200310465
0.228201115,-0.598603388,-0.846343141,0.00263055599,-0.398138817
0.5383437,-0.719413527,-0.0991300232,-0.62953875,-0.149955449
-0.456848688,0.612997692,-0.638212685,1.17746235,0.738864186
-0.177452551,0.0712765679,0.250025826,2.28631057,-0.702833504
-1.16981094,0.447239326,1.27089067,-2.11442454,0.458969156
-0.613206536,-0.742316612,1.79675787,0.17625781,-0.748510238
-0.702931674,-1.1368073,0.730648979,-1.75939645,-0.962808602
1.90186783,3.27141101,-1.76934027,-0.026926945,3.23345375
-0.525940144,-0.501161574,0.954235011,0.503706836,-0.72813702
1.01825389,-0.0643955998,-0.583802924,0.208874491,-0.0514761858
-0.259401954,-0.449128393,-0.113920965,2.29344737,0.18313293
1.9339922,1.2887159,-2.11697532,1.16232948,0.947033805
-0.857049042,0.0362456379,0.578035552,-1.29722696,-0.322573687
-0.828602936,-0.491475509,0.429275737,1.42145796,-1.15543275
-0.7532949,0.178899805,-0.173894387,1.80695592,0.231187636
-0.797004857,0.603470725,0.210079525,0.674423203,0.9184291
2.22186785,3.22288126,-2.05326622,-1.52730535,1.7073012
-0.655601267,-0.0907726485,0.346823083,-0.0587285485,-0.0301122586
-0.105034742,-0.466488518,-0.174833672,-2.8040419,-0.792804947
1.45487063,0.80718178,-2.21065342,-0.889917326,0.399814754
-1.51932185,-0.69856605,-0.336404577,0.174239176,-0.358028027
0.677381771,-0.688767643,-0.850440517,-1.15845991,-0.205540056
-0.527954434,-0.397352337,0.440835308,0.172101702,-0.186645669
1.01590129,1.13694685,-1.17489971,0.171364573,0.984918936
-2.4192529,3.77508531,1.40321127,-0.582099612,4.03558819
-0.150046854,-0.435211791,-0.0311924774,-0.432624826,-0.124533366
1.2226002,0.487702542,-0.451519273,-0.140010327,0.907113658
0.688290746,0.139028867,0.212274662,0.61274815,0.258867934
0.939195349,-0.331345358,-1.69986922,1.95189191,-1.29452067
-0.772540446,-2.17736953,0.492973086,1.11559481,-1.11630647
0.541342031,-1.15850488,-0.075036668,0.690114384,-1.195016
-0.447624732,-1.41774003,-0.662504059,0.148290389,-0.938964907
1.52528515,2.93364723,-0.433566645,-1.23576726,3.0444896
0.753717938,-0.53636562,-0.864898517,-0.660512715,-0.805816411
1.00692425,-0.0825548421,-0.271784843,-0.0830192766,-0.282439465
0.856472929,-0.405245592,-0.108481678,-1.21810903,0.0868283709
0.319219183,-0.836488452,-1.13876508,1.21600272,0.00226770172
-1.30312544,-0.0542234803,2.18336115,-0.428742616,-0.110922641
-0.50290468,-1.83574124,0.627531535,-1.62631636,-1.63426163
0.468458221,-0.189036784,-1.4761052,-0.753687087,-1.43074032
-0.491085744,-0.495326892,1.06451589,-0.689038628,-0.609936639
0.580538623,0.358224553,-1.20552792,-2.1678115,0.344840217
0.89073,-0.615412885,-1.55048167,-0.838195544,-1.39791981
-1.25252242,-0.303476792,1.76632586,-1.00995289,0.0675679569
0.391875967,-1.41743443,-0.176342029,-0.89695025,-0.904767899
-0.102319665,-1.57705578,-0.323339536,0.252645695,-1.11321351
0.177204881,-0.469332176,-0.058591302,-0.66200419,-1.11937528
0.425268111,-0.0655312049,0.419006205,1.32394361,-0.128754043
-0.739710966,-1.03879387,-1.02758054,1.96430965,-0.359421636
1.58866834,1.66033706,-0.774561514,-0.955351224,0.979493671
1.46817265,1.06140657,-1.43909864,0.94971414,1.06514729
0.649680323,-0.687514968,-1.95191701,9.31184146e-05,-0.298230925
0.711830127,-0.640171482,-1.52859492,1.92985601,-0.760358897
0.0791334454,-0.45875912,-0.530002423,0.587243857,0.215323088
1.02382919,0.342159886,0.407893106,-1.66413815,0.0131008871
2.46480851,3.9714586,-1.61488426,-0.0927393114,3.32221465
2.29834227,4.57489158,-1.8477406,1.02396449,3.44190379
-1.03620139,-0.620795561,2.25353909,0.232779582,-0.65150684
-1.29179883,1.33535207,0.65772451,0.0308882782,0.733928824
-0.727606293,-0.164403719,-0.00614957892,-0.647674449,-0.745123428
0.680567248,-0.00528757697,-0.921946999,-0.479808613,0.0833055269
-0.505555578,-2.21222957,-0.272597855,-0.124420881,-2.8342828
-0.922805225,-0.308392797,-0.197477263,-1.56879596,0.304534459
-1.33025303,0.414295205,0.308345335,-1.27838726,0.905237223
-0.876861697,-0.169953661,0.930578219,1.47471382,-0.101238965
1.2002846,0.168698109,-0.155431784,-0.661451304,-0.032390748
1.18437727,0.235284188,-2.01704983,-0.00475157,0.595957163
-0.199832987,-1.15870554,-0.145032996,0.942156195,-1.12638475
0.579480439,-0.615311445,0.734175231,1.326845,-0.104547967
-1.01339235,0.170674381,1.40289372,-0.480020542,-0.0243380183
-0.325718317,-0.0453700033,-0.0202704602,-0.0508323169,-0.763215495
-0.446469186,-0.649562805,0.348132751,1.62835517,-1.39724223
-0.781474949,-0.84104798,1.47002963,0.574110606,-1.077556
-0.739153133,-1.90676573,-0.0617427032,-0.510857937,-1.32506424
0.0393867393,-1.00333542,0.334080744,1.18058621,-0.444221524
0.811897156,-0.589033027,-1.14127263,-0.700711382,0.387493993
0.984759471,0.109591464,-1.3595455,-0.789367371,-0.143062953
1.44330044,2.12958921,-2.23652355,-1.55218212,1.27392494
0.718950922,0.323579056,-0.422122021,-0.934199558,0.392443862
-0.570219925,-0.754344518,0.817841808,0.996769907,-0.771156314
-1.48646285,0.602751989,0.889078285,1.99099277,1.02942724
0.661332506,0.188453944,-0.610491132,0.317760671,-0.0102406259
1.15432541,0.857604259,-0.596866763,-1.9987444,1.19731423
0.42632233,-1.22591783,-1.10650548,0.0590377662,-0.739242385
0.108305923,-0.0260754775,-0.301395111,-1.29044506,-0.242630588
0.573044472,-0.85929126,-0.735928616,-0.168189046,-0.629903619
0.522640039,-0.219981629,0.145462161,0.378291962,-0.343950496
0.451966755,-1.30160081,0.296931162,0.589885363,-1.28502543
-0.344990723,-0.85361055,0.553034674,-0.0793181563,-0.532945242
-1.59015132,1.6931018,0.123387315,-0.40436344,1.11157186
-1.84333196,1.81928751,1.4656832,-0.465224286,1.47865986
0.582877543,0.373991338,0.094609917,0.624320871,0.107790627
-0.444451762,-0.420383225,0.201627841,0.531211488,-0.299219085
0.461314136,-0.728191652,0.219429732,1.40616101,-0.694065215
0.607034061,0.114013687,0.0405291027,-0.796515259,0.146599944
0.801654818,-0.180247361,-0.508038412,0.978944447,0.0511820468
-0.720898605,-0.105527854,-0.909001165,-0.765049472,-0.124031615
0.460756681,-0.757534264,0.179779009,0.144558346,-0.00487301777
0.138695747,-1.11239421,0.694110618,-0.600730908,-1.43269314
-1.81298401,2.28578095,2.54006759,-0.450192685,1.91314518
-0.606057944,-0.427423824,-0.139780241,-0.455885046,-0.15401188
0.717314024,0.0732794415,-0.625188248,-0.868917175,-0.211111276
-1.03554077,0.0850974138,1.17248015,1.03689184,0.646313964
0.420530793,-1.22747926,-1.5841527,-1.13725619,-0.424255421
-0.276222387,-1.46991554,1.10439203,1.13256556,-1.20972255
0.56888035,-0.494977042,-1.16737621,0.714739107,-0.654532034
-0.893363341,0.265459287,-0.157615929,1.0278963,0.532927749
0.996304234,0.143811895,0.234718703,-0.765820935,0.522753411
-0.473492552,-1.10845695,-0.102554512,-2.15736219,-1.13752039
0.524638483,-0.642871986,-1.01804155,-0.269925161,-0.636507193
-0.346990169,-1.10889216,1.64107122,-1.32573438,-0.509879106
0.806785389,0.149492791,-1.62322472,-1.79292292,-0.268953719
-1.47956981,-0.320124491,2.38447703,0.138926172,-0.246708041
0.390029287,0.184644059,0.00353974325,-0.221108306,0.525363573
0.973558238,0.826742093,-0.396260713,-1.34696421,0.608938111
-0.322051674,-1.758492,0.818528382,-0.500115642,-1.70134273
1.45492505,0.998532635,-1.42970729,0.700025728,0.344731758
-0.568788096,-1.68464825,0.92772896,0.2581173,-1.62929547
-0.406246075,-0.542676498,-0.207573384,-0.628899204,-1.31759234
-0.11039315,-1.84601095,0.221109134,0.824544732,-1.38884806
0.230172643,0.066889258,0.457865006,0.306563366,0.0237114898
-0.565554463,-0.41949858,-0.0448344363,1.88803696,-0.489470062
0.333240202,-0.0585922154,1.06801348,0.352664582,-0.703534674
0.361418985,-0.755119955,-0.534322238,-0.170552388,-0.862158757
-0.205808425,-1.27788826,0.455331898,0.507214576,-0.109972532
-0.469630945,-1.36359842,0.695498682,-1.87234393,-1.0087373
0.213445356,0.14252479,0.17086684,-1.72604807,0.392941954
-1.17079134,0.740949332,1.67277631,0.093703027,1.36910021
1.73182465,0.777494429,-1.04893576,2.89520164,0.834398102
-0.841639947,-0.257115607,0.340151239,1.38682323,0.385227459
0.588463134,-1.06036364,-0.202338063,0.498057393,-1.25163334
-0.599043255,0.207466062,0.416598167,-1.19403326,0.342288596
-0.10148209,-0.802479564,0.932502408,0.855036203,-0.542499693
0.833599108,0.468451056,-0.758056342,-0.307279592,0.428385597
-0.569014299,-2.43834428,-0.678076447,1.50734113,-2.01869342
1.31147922,1.19214371,-1.64186165,-0.268781908,0.988860435
-2.75432689,4.9747965,3.59487961,-0.24892745,3.8966846
-1.19974211,0.222946135,-0.409433016,0.0554573859,0.503635972
0.128302667,-0.142382437,-0.406241262,-0.523127075,-0.178041715
-1.78515652,2.30002821,0.718293375,1.02019878,2.45699094
0.977810803,-0.918495146,1.38976031,-0.913971982,-0.719874844
1.37450226,0.389698648,-0.0105882515,1.47221121,-0.0588054503
1.07648815,-0.590712274,-1.41535112,-0.833922585,0.379110863
1.34549,0.774724907,-0.539572782,1.60631778,0.776906947
-0.697527507,-1.42339069,0.482378178,0.386048811,-1.36040325
-1.26208089,0.178177451,0.632147731,1.83110973,0.534735801
0.683406094,-0.159472134,-0.337277742,-1.21672758,-0.396258817
0.95889534,0.770104158,-0.822076236,-1.61073619,0.531036778
1.51964149,2.4637373,-0.333077741,2.09381763,1.77697903
-0.0940018522,-1.04344549,-0.868016928,-0.365624933,-1.52302173
0.421233394,-0.597161645,-0.0719031312,0.206280118,-1.24341991
0.737570573,0.24887243,0.333288013,-0.10411404,-0.299515052
0.877586651,0.870548272,0.227328934,-1.93752248,-0.227233521
0.55954507,-0.832239,-0.526423057,1.32017921,0.0702571863
-0.877699704,0.178880418,0.508842791,0.202379489,-0.545177213
-0.502293917,0.125948454,0.562737479,-0.171595438,0.385738524
0.225469328,-2.032613,-2.17421527,-0.252108662,-2.38354703
-0.680842549,0.219552737,-0.0111432149,1.32392112,0.618631843
-0.321170286,-1.1129938,-0.628651976,0.0594344486,-1.0559964
-1.7126506,1.52480768,0.0906447018,-0.356057379,1.37786774
0.427898573,-1.03127211,-0.977972789,0.454629784,-1.42903093
-0.374880584,-0.879465415,0.72348375,-1.82851516,-0.61720757
-0.44088316,-1.35111209,0.386005222,-0.380197513,-0.883043368
-1.36562119,0.424964887,1.38447168,-0.389290199,0.495541484
0.272829406,0.0385880999,0.451263273,1.1392182,0.0925847599
0.974648046,0.822225808,-0.645401225,0.441681668,0.0487641537
-0.411676585,-0.585715645,0.0133301727,0.953767363,-0.0261608601
1.22625785,1.08219066,-1.04142638,-0.400616673,1.18468159
0.928442731,-0.00377763439,-0.354965209,-0.599401367,0.157272907
0.948492969,0.229298031,-0.626628533,-0.30909792,0.560049509
1.82798214,0.849787703,-0.269144203,-0.447407035,0.741667465
0.938372812,0.894940839,-1.33640239,-0.0776071686,0.57154691
-0.726817719,-0.291659396,0.466818007,0.0212734786,-0.148899123
0.545048352,-0.320045942,-1.30528149,-0.786796898,-0.312213492
-0.223857747,-0.36633946,-0.0725529585,0.571499549,-1.28305557
0.13607277,-0.581916442,-0.775941738,-0.576162862,-0.795242799
1.57694463,2.36968836,-0.853015289,0.759427512,2.22555674
-0.34023493,-0.362590776,-0.36213889,-0.143031565,0.256681868
0.0177184356,-0.740418494,0.751369984,0.552260062,-0.607660843
-1.3231573,0.0226322456,0.960150675,-0.512707754,0.718717594
"""]
if __name__ == "__main__":
    main()
