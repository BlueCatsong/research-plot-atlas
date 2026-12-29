"""特征相关性热图  /  Feature-correlation matrix   ·   feature_corr
识别特征冗余
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_feature_corr.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   ember   ·   首列为类别编号 1–3，随后六列为合成特征。
  02  重叠类别   /   mineral   ·   首列为类别编号 1–3，随后六列为合成特征。
  03  非线性环簇   /   thermal   ·   首列为类别编号 1–3，随后六列为合成特征。
参考入口  https://seaborn.pydata.org/examples/  ·  https://scikit-learn.org/stable/auto_examples/index.html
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
        "name": "清晰分群",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "ember",
        "rows": 264,
        "cols": 7,
        "seed": 3205690,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "mineral",
        "rows": 324,
        "cols": 7,
        "seed": 423213952,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "thermal",
        "rows": 360,
        "cols": 7,
        "seed": 1849592598,
    },
]
KEY = "feature_corr"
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
SAMPLES = ["""Class,Speed,Load,Current,Motion,Force,Torque
1,-3.41526069,-0.362576683,1.95775845,-1.00375476,1.66075564,0.61957349
2,2.21479994,-1.31390297,-2.40133842,0.905385101,0.101635121,1.62452246
1,-1.32981559,-1.07442855,2.09476588,0.0541966843,1.24451656,-0.0111258352
2,2.28032193,-0.546315756,-1.94487031,1.63730327,1.36033068,0.511541368
1,-1.55993831,0.25235842,2.78579994,-0.330291739,1.40904853,0.542800097
3,0.336451945,2.13571343,-0.101496892,-0.404713913,0.614164986,-1.65180503
1,-2.01586746,-1.56080384,2.47294785,0.284514035,1.33492066,-0.294182481
2,2.21334032,-0.729823678,-0.361624205,0.0298958274,0.613674232,0.467262085
2,2.44615046,-0.529713009,-0.968578781,1.23147693,-0.145961718,0.795202456
3,0.483603228,1.49838306,0.0863610657,-0.779115594,0.813427715,-0.628352441
2,1.96545687,-0.723607655,-2.37439186,1.23726793,-1.25149053,0.624281059
2,1.57657897,-1.50325242,-2.10338177,0.834211824,-0.0682985738,0.130332754
1,-1.4127784,-1.09440776,1.57778609,-1.58774299,0.0905023889,-0.838992776
3,0.125963209,1.52529867,0.00943039687,-1.1043314,1.65768162,-0.775621687
3,-0.832546625,3.99068033,-0.63219405,-0.487980587,0.798609854,-2.13067352
3,-0.709228528,0.726850374,-1.37393064,-0.88043736,1.8866076,-0.49270965
3,-0.593452437,2.22551136,1.04548505,-2.18294172,0.654670161,-0.252330623
1,-1.4811815,-1.01467244,1.72288579,0.276680092,1.75085898,-0.493653309
3,1.42459776,2.67062468,-0.515498522,-0.0972271185,-0.25799474,-1.80959271
3,0.300967052,1.96242846,0.660008925,-0.518991102,1.8830192,-1.43885662
1,-1.99780412,-0.958690969,2.7240933,0.137349633,1.95482181,-0.499909034
1,-3.88052833,-1.31227025,2.98147159,0.403405184,-1.00427081,-0.737897589
2,1.7640067,-0.241444046,-0.931341261,0.770238049,0.300995488,0.457730977
2,2.37141712,-0.684602038,-2.52554951,0.863189158,-1.79256232,0.712290195
2,2.39787278,-0.904697532,-2.35578223,1.44398145,0.469922586,-0.277984154
2,1.62386567,-2.04260139,-2.00749589,1.22688742,-0.163462702,0.0274190964
3,-1.17234446,0.986552267,-0.234966673,-2.49759686,0.51404661,-0.147239591
1,-1.05720592,-1.44222811,0.320062006,-0.42449437,1.81370506,-0.461738059
3,0.741525676,1.68084479,2.19363858,-0.0563682654,-0.541481008,-2.24986954
1,-1.7400891,-1.47803284,1.61214049,0.705762635,1.59925066,0.562804274
2,1.62673532,-0.613299514,-1.53401792,1.05005777,0.214971399,1.0584348
2,3.19031303,-0.401339298,-1.91546368,0.699925244,0.0513141422,-0.0713873716
3,0.368674132,1.39453459,-0.297929743,-1.36067061,0.826604772,-1.16165828
2,1.55041703,-1.64634992,-0.757060637,1.43576676,0.128876127,1.17788156
2,2.11428981,-1.81943362,-3.56014603,1.07838494,0.085646559,0.484805382
2,1.81568327,-0.932364818,-1.60122856,0.707013128,1.22358109,1.27983953
1,-2.77671587,0.498570054,1.5398654,1.32916139,1.45606498,0.559191989
1,-1.41943369,-0.42013303,0.414012065,0.43319694,1.258786,-0.737719197
3,0.946470087,1.93014905,0.222373913,-1.62278864,0.30991894,-0.959611872
1,-1.7808595,-1.33065012,1.31869886,1.03243317,1.55752645,-0.034005798
3,0.661427104,0.769642795,-1.56139028,-0.740724025,0.63035194,-0.936767165
2,1.31659772,-1.33751567,-2.64031734,0.922870566,0.233329505,0.817258355
3,0.650780618,2.514645,-0.841582489,-0.46771589,1.14404097,-0.955195103
3,-0.450250132,1.79904099,-0.0559309138,-1.33235469,1.78938954,-0.854718116
3,0.604882011,1.65964198,0.694207455,0.112019564,1.8317176,-1.70993437
3,-0.765061399,0.697209738,-0.3778467,-1.8580234,1.50562412,-1.52543931
3,0.0941097993,2.98213334,-0.149714112,-2.01076505,0.640557634,-0.953953304
3,-0.830742321,2.05894872,0.528145004,-1.79784859,0.607507503,-0.347182951
1,-1.8287034,-1.45092771,4.16845321,0.101539491,1.74842035,-0.56498662
3,0.0379416337,1.18358706,-0.890137037,-0.241074491,-0.00800222303,-0.443196505
2,2.57195631,-2.64122938,-2.11128153,2.01859037,0.506528385,1.66209939
1,-2.70658749,-0.637767573,1.12229236,-0.680965471,0.146288398,-0.179832191
3,-0.564261816,1.3469786,-0.878462279,-0.869953938,0.496305383,-0.137656602
3,-0.716442656,2.24279951,1.06350092,-0.483488696,-0.698672888,-0.223842291
2,2.42373502,-2.69942718,-1.09368878,1.54836789,-0.16135769,0.604786313
3,-0.120887492,1.54125773,0.959834817,-0.86298824,1.78295713,-0.878537449
2,1.03498125,0.0587614692,-3.27102726,-0.327802769,-0.888376012,1.58009294
1,-1.18434201,-1.35545573,2.12435873,0.322548616,0.405107425,-0.524571798
3,0.551228949,1.70670367,1.03488216,-0.687627622,-0.43862704,-0.544161315
2,1.68452478,-0.485970924,-2.48308841,1.090164,0.623229863,-0.506280408
2,1.78672697,-0.580930629,-1.52990344,1.3984195,-0.00412389148,1.49954911
1,-1.60403959,-1.49203268,1.71660408,0.549246697,1.62804099,0.971715615
2,1.61449953,-1.88725222,-2.78501126,-0.627188526,-0.540583847,-0.257472265
3,0.0764982224,1.74719326,-1.21401605,-1.47301753,0.616595609,1.14167701
1,-2.03853225,-1.70314405,3.09677637,1.57427536,1.08566164,-0.102295559
3,-0.0272940702,1.96207216,0.694054613,-0.968068486,1.6834676,-2.8194538
2,2.18879008,-0.359231253,-3.43707201,0.0776993752,0.211587633,0.894873056
2,2.43637367,-0.821761485,-3.03002667,1.44128688,0.222708913,-1.48350899
2,2.32475218,-1.81839654,-2.83347117,-1.37681973,-0.0998979654,0.933506568
3,1.28075748,1.90087426,-0.946658559,0.263068604,0.565517327,-1.07241853
2,2.95928932,-1.28463616,-1.39741623,2.78683482,0.128034164,-0.502266608
2,2.54714719,-2.1732506,-2.7024166,2.80661551,1.43447321,0.0567442693
2,2.64082243,-0.623977079,-0.478935655,1.96180622,0.325001818,1.57144991
3,-0.651036528,1.88212263,0.125338028,-1.35283492,0.823313862,-0.293911398
3,0.381684142,0.974805216,0.129266786,-1.2164585,1.09283686,-0.341115537
3,-0.0257094312,1.00321619,0.509290351,-0.193318221,0.854875943,-1.833878
1,-1.70259549,-1.67768449,2.07352533,-1.02784398,-0.20444167,-0.211746831
1,-1.2057334,-0.984161487,2.31683585,0.275111758,1.53064288,0.713841997
3,-0.393568507,2.13974343,-0.444598945,-3.41513317,1.91468728,-0.756022373
3,0.166841301,2.98451335,-0.908453708,-0.861015634,0.108538437,0.768656838
1,-0.435412291,-1.65245187,0.130456693,0.570999724,0.982590819,0.354781729
3,-0.0754817093,1.0394977,-0.528609213,-1.69292713,0.959708105,-0.669949449
3,1.09361169,1.56702873,1.71402471,0.131082628,1.5320484,-2.96607084
2,2.57472681,0.545683208,-2.22518782,1.63399083,-0.761832131,1.32791103
1,-4.18658996,-0.36641222,0.243866964,0.0818304661,1.66370145,1.34059009
3,-0.567873072,1.85244224,-0.519342747,-1.39153613,0.260921566,-1.65271857
3,1.04520062,1.20960466,0.275666614,-1.4400498,0.727920482,-0.998560376
2,2.37023496,-2.92781001,-1.8854483,1.13244926,-0.463593085,1.45575475
2,2.22237241,0.256883408,-1.72003949,0.102131436,0.707932659,2.48479415
2,1.9368462,-1.50089267,-2.6311783,0.978816319,0.471086689,2.61899893
3,1.3985536,1.94583316,0.502483192,-0.752782787,0.624179375,-1.37177082
1,-1.53848702,-2.07047047,1.35410684,1.0979845,0.968606641,-0.310474398
2,1.12640502,-0.837765171,-0.720532566,2.50805877,-0.89573001,1.9418091
2,2.43707522,-0.948598255,-2.80205089,2.97094868,0.242127332,1.77250868
2,3.0783404,-1.88172631,-2.0847106,1.24788594,0.213900153,1.49388616
2,2.56628816,-0.550734254,-2.53577122,1.02509097,-0.236770223,1.03553911
3,0.815007034,2.86622065,0.529397029,-1.4614906,0.845324016,-1.45231929
1,-1.07769911,-1.12728008,2.68472904,1.33325413,1.4288688,-0.513266105
2,1.50331688,-0.244863201,-3.55932334,1.12547873,1.20323898,1.75755305
2,1.95115152,-0.305809558,-2.09479773,0.264480728,0.327929484,-0.00651487756
3,-0.335728884,1.72735379,0.661495964,-1.98207198,1.77991876,-1.28945198
1,-1.87084648,-1.06123273,2.39865526,0.260978455,1.53098372,-0.0430415461
2,2.60038539,-2.20855201,-3.30912811,-0.326816774,-0.0409704512,0.797577649
2,3.18411636,0.427954724,-2.45911153,1.13631113,1.28776567,0.0304575576
1,-3.11503993,-1.781871,2.25247555,-0.274553705,2.19715959,0.102862779
1,-1.43127748,0.329457112,2.07352718,-2.3346647,2.38091295,-0.0376051358
2,2.83591026,-0.771895853,-2.00778946,-0.35966354,-0.698741013,1.11554855
1,-0.33773217,-1.92007237,1.29686259,-0.712284666,1.05640655,-0.218680474
2,1.94550367,-2.60804321,-1.43095065,0.660396658,0.651619645,1.61204799
2,2.91655416,-2.93264035,-3.18869867,1.29139204,-1.42474681,-0.292685411
1,-1.95285087,-0.891962165,1.76449927,-0.513804739,0.510792046,-0.18477286
2,2.62166984,-0.888318544,-0.578093537,1.82258472,0.512993213,0.888444084
2,0.814154467,-1.19606809,-0.77296489,1.93981038,0.125271107,0.68630962
2,2.11917435,-0.868152044,-2.1621044,-0.991845322,-0.409090285,2.00519487
2,1.44322033,-0.559487145,-3.23964554,1.13603086,-0.857414708,1.55053324
2,2.18549132,-1.42115448,-1.69949957,1.85979934,-0.46707685,1.52690385
1,-2.28488354,-1.42011748,1.98453675,0.494569813,-0.165677049,0.899188756
2,2.47202241,-1.11563415,-1.84766929,1.00112804,0.336681346,0.315793504
1,-1.35419372,-1.01955907,1.29381509,0.57330753,0.96772472,0.734068799
1,-2.31074541,-1.49738788,1.26481305,-1.7034057,0.348365168,-0.418857698
1,-2.75046595,-1.5060336,2.4445749,0.306008248,0.702789083,0.324981948
1,-4.46917369,-3.1417641,2.26078259,-1.05241486,1.01888432,-0.0829179885
2,1.42022766,-0.298792152,-2.1405908,2.90420034,0.201156711,-0.00227157837
3,-0.344615273,2.21983668,-0.342880415,-0.0654497048,1.0695844,-1.5874084
3,-1.30777535,1.05225704,-1.39214489,-0.87834842,0.843984149,-1.19809984
1,-2.21241774,-1.73048213,2.17212954,-0.4860132,0.0202004664,-1.38030812
1,-2.70191597,0.220132379,2.68847455,0.197288274,1.63708735,-0.111179175
3,0.712914307,2.63700751,0.676392478,-2.92771403,0.497842152,-1.10785954
2,2.15017542,-0.497237188,-1.28006911,0.693828003,0.760472555,1.96478693
1,-2.14015322,-1.95901808,3.19888976,-0.401390863,1.34108355,-0.886818372
2,3.67043384,-1.19823635,-1.42998551,0.989506502,-0.960309354,1.48644106
1,-0.683034368,-0.535483583,0.451607639,0.301977782,0.939354126,1.30418599
2,2.62073518,-1.27852149,-1.99863823,0.516020123,0.597351839,0.782022754
3,0.553519636,2.377958,0.182660414,-0.29215631,0.482321132,-0.914654138
1,-2.85666086,-2.04324604,2.6189956,-0.563568131,1.5712912,0.127898904
3,0.303775696,3.45050266,-0.0776818193,-2.25177379,1.13549369,-0.752046766
2,1.47166101,-0.799018281,-1.78277672,1.60660446,0.101284404,2.20933254
2,1.57670136,-1.31666194,-1.91891866,-0.0366258347,0.790389922,-0.0210224995
1,-2.3717644,-0.340553224,2.098182,-0.279586506,2.18381648,0.460266582
1,-4.27774313,-0.569727728,1.65565303,0.724657821,2.07213297,1.06862257
3,0.0707715505,1.52761991,-0.132634914,-0.836088579,0.912153364,-1.95783506
2,2.63182822,0.136722902,-1.15507038,1.01849936,-0.504875776,1.86553185
1,-1.90935938,0.101167086,2.11184676,-0.430183739,1.75048065,0.0139844189
1,-0.88578837,-0.77985961,2.34802989,-0.698334448,1.94310952,0.544155137
3,-0.537394731,2.26027237,0.788771494,0.19297785,0.98210379,-1.24683457
3,-0.601912173,1.41653441,0.705642875,-1.96687106,0.684634634,-1.28607603
3,-0.173866737,2.05085028,0.311911759,-0.605112413,0.348125106,-0.986314209
3,-0.106590452,1.51345123,1.41894685,-0.548271878,0.854584098,0.430188436
1,-3.74015613,-1.08251959,1.74684835,-0.977934067,0.215317787,1.10461798
1,-0.595701465,-0.44809813,1.59538885,-0.875446183,1.04459761,0.400245173
1,-1.65127738,-0.908240005,1.42844138,0.0546386803,1.30540454,0.91530892
2,1.26793243,-1.01711299,-1.27500684,-0.298583767,-0.0985313701,1.89252412
1,-1.33615049,-1.33039325,1.22584016,0.936361945,1.32285035,-0.0512890198
2,0.933303839,-1.31173041,-1.75045441,-0.913781989,0.441140699,-0.107447611
1,-2.6654428,-0.00783271984,2.28479979,0.653910522,0.630250603,1.35614172
1,-1.46184476,-0.638893845,2.30274001,-0.610325283,0.918582704,0.0847219251
1,-2.00262646,-1.29754815,1.64255655,-0.140966801,0.876338976,-0.15747559
3,-0.232341995,1.60577414,0.181267081,-0.766934168,0.934169167,-2.19505357
1,-1.30308479,-0.166036213,3.13383039,0.739143953,0.418520864,0.45740036
1,-0.840693346,0.384804247,2.81108116,0.0987716159,-0.86579336,0.101210186
3,-0.189179912,1.28337894,0.021334081,-0.762837041,0.90788361,-1.16146773
2,1.89192833,-1.51161553,-2.37556084,0.827666275,0.00733713484,1.75738499
3,0.388365556,1.82895922,-0.420847115,-0.197456782,3.14041996,-0.529730406
2,1.40035758,-1.89574649,-2.2876188,2.12869327,-0.200663388,1.36082884
2,1.79445909,-0.674001954,-1.38625694,1.86834915,-0.291008358,0.454409029
1,-1.83268605,-1.2464715,1.91529914,0.362573736,0.937264401,-1.21270499
3,-0.156094879,0.947589015,-0.562950356,-0.722008062,1.70363462,-0.417495979
2,2.24817368,-0.619984437,-0.668743991,1.11221084,-1.39209459,0.615566429
2,3.0266694,-1.24198956,-1.83972603,1.96664494,0.152414493,0.833860015
2,3.14177075,-0.51507467,-2.51154012,0.717809118,0.716586347,-1.102703
3,-0.255802682,1.76176371,0.393806561,-1.50411883,1.98231258,-1.04463557
1,-2.27279042,-0.981936684,2.40933779,0.28923831,1.96348624,1.20552927
3,0.0233677198,2.5693164,-0.333037045,-0.98275841,0.74393334,-1.45857194
2,1.13680864,-1.55599836,-2.24768927,0.649531162,0.720984799,0.593002742
3,1.18117282,1.38615447,0.419886102,-0.440129885,0.246384289,-0.0966310112
1,-1.68685449,-0.493305401,2.57189133,0.304026325,1.43195616,0.31347603
1,-1.25260717,-1.92880367,2.22559859,-0.418323209,0.826543529,0.324503832
1,-3.65602744,-0.878634437,2.4628921,0.115319284,1.32170336,0.606685742
3,1.11057759,1.05165798,-0.978342903,-0.887020701,0.869138865,-0.331251949
1,-2.09250627,-0.231183091,2.3310024,0.836518082,0.672026008,-0.422814513
2,0.927140506,-0.796127254,-2.0349521,-0.173767845,-0.606149596,1.46033143
1,-0.988559257,-0.957797638,1.74908511,-0.88264058,0.0348888837,0.233003059
3,-1.44664307,0.81420553,-0.275612017,-0.889930153,0.694192939,-1.75322973
1,-2.80240208,-1.60433468,1.98550843,0.736709791,0.696723506,0.172919301
1,-0.369403363,-0.460353824,1.25797238,-1.04412155,0.568698811,-0.611237199
3,-0.566172201,3.50741427,-0.0845268869,0.71233601,1.83863157,-0.865978053
2,1.10775113,-1.04965443,-2.61527271,1.17565659,1.43325001,0.878249841
1,-2.07196226,-0.741425708,1.61971051,-0.166446389,1.28874941,-0.185418346
1,-1.0288746,0.50031862,2.85187601,-0.609409475,1.15196192,0.773138132
2,2.10120969,-1.40324165,-2.27513807,0.767038437,0.0570939312,0.238207162
2,1.79654717,-2.11206452,-1.71890916,1.3107594,-0.969849018,0.0982955197
1,-1.9412757,-1.72937997,2.2703225,-0.569988633,1.62728438,0.335743452
3,1.43753472,1.47730387,-1.7461108,-1.5166506,1.00605939,-0.952675407
3,-0.444112975,1.99682458,0.176516176,-1.15145495,1.68142588,-0.79945731
2,1.36235208,-1.36060316,-1.45798803,0.561354817,-0.427881499,-0.323966725
2,2.3604419,-0.58199311,-2.35035575,1.04710566,-0.025543582,0.446347257
3,-0.486601628,2.53172261,-1.2554159,-0.688560832,0.61902156,-1.36789657
1,-3.45217442,-0.273594178,1.66682248,-0.93105515,2.23921279,-0.413962448
3,-0.314113951,2.82277257,-1.01768298,-0.675808773,-0.0492605358,-1.74342096
1,-1.43097358,-1.29269034,2.26273975,-0.304601104,0.544013692,-0.250621096
1,-1.21007626,-1.39850905,1.90853423,0.676268867,1.95563807,0.00257465628
1,-2.64189191,-1.32802647,1.91296946,0.960239943,1.43557922,-0.924985651
2,1.94800579,-0.187353628,-2.28978738,0.0491861044,-0.927027605,0.75287532
1,-2.45185941,-2.05161016,1.41682939,1.48861295,0.49418288,1.5269989
3,-0.322994947,0.596770473,0.175185206,-1.79765339,0.0378201832,-1.35330695
1,-2.65675391,-2.08121178,2.08485946,0.19402636,0.510581428,-1.27478396
3,1.03047255,2.97010226,-0.334118626,-0.431266486,0.673430806,-0.227273132
3,0.769071672,1.78051642,-0.618228946,0.3963037,1.25522961,-1.51193809
2,2.03858866,-1.46976499,-2.30346749,0.330891806,0.0276404652,0.255704653
1,-2.3617189,-2.26365804,3.32889541,0.25101079,0.857414213,0.495387915
2,2.06209249,-0.828204203,-1.16014167,1.58545189,-0.328462282,0.959926848
3,-0.594754801,2.08944738,0.484259362,-0.427903601,1.53741951,-0.773157402
3,-0.28130976,1.42383751,-0.67523625,-0.828798732,0.708569467,-1.10658889
3,-0.181410425,2.52991564,-0.0893923778,-1.46315549,1.65105795,-2.11412794
1,-2.57484234,-0.756033797,1.8153259,0.0157834827,1.24921533,-0.120774381
2,2.17075431,-1.8988738,-2.21573261,-0.224253257,2.05770618,1.48054253
1,-2.61632269,-0.974877987,1.62635179,0.892775889,1.07376072,0.410474674
3,0.632954467,1.62122895,-0.486994992,-1.99620348,0.80835482,-1.03130567
1,-1.92572293,-0.601020473,2.68567546,-0.329837972,1.97373894,-0.0564623557
3,-0.819071193,2.20216988,0.455188588,-1.0276811,0.321122191,-1.78418071
1,-3.22757172,0.395961436,2.08522172,1.66687404,1.0250036,1.30793016
1,-1.56205004,-1.57996691,2.0407818,-0.00548893652,2.0715406,0.0682784563
3,-0.0287357073,1.28263948,0.396437004,-1.36024441,0.335392942,-1.10584227
2,1.73800753,-1.16943557,-2.39675242,1.48521445,0.143993008,-0.409505762
3,-0.760134916,1.37281034,0.564625329,-0.449754408,1.30860384,-1.89408674
2,2.55446196,-2.3333001,-1.75511017,-0.5990705,-0.336835764,0.272746866
3,0.217333501,2.21861296,0.22491438,0.494173397,0.399958128,-1.14457931
3,-0.0709801842,2.02033925,0.240350846,-1.05388909,2.26903423,0.0161117024
3,0.138893378,1.88911633,0.0813649377,-0.693906278,0.830871142,-1.10235705
1,-2.17829094,-0.954891029,1.4956943,-0.419030579,1.81508716,-0.553348692
1,-3.19263374,-1.46329844,2.41490827,0.470981234,0.196105998,0.410558171
2,2.44821267,0.220205341,-2.00604878,1.18391007,0.373137901,-0.142293923
2,1.99035566,-0.797257,-2.70600626,0.466766996,0.0669097306,2.99584768
2,1.65198952,-1.59932476,-2.78674677,-0.220356822,0.513229566,0.878320711
2,1.51068841,-1.45772825,-2.32016458,0.939229214,-0.0411904819,0.202817979
3,-0.301227868,1.28483503,-1.12161495,-0.728763151,-0.550660386,-1.38359041
2,1.48331403,-1.57573103,-1.40953514,0.794266501,-1.43154225,0.392446843
2,0.936225536,-0.299576707,-1.29622823,0.742465453,-0.0198012447,0.455375767
3,-1.35634633,1.53288388,-0.757022719,-1.54707171,2.27604908,-0.66989887
2,2.35433138,-1.76145601,-3.04070561,1.36506721,-0.0414150541,1.5991352
3,1.1379462,2.58644273,-1.115077,-1.68283733,1.08320086,-0.578371293
3,0.155995191,1.3828054,-0.58413832,0.138420065,1.6155698,-0.392916585
1,-2.04063236,-0.657089218,2.47558288,0.0676029032,0.510502625,0.858597856
3,0.130430709,0.897965658,-0.959443497,-1.41734203,1.56231802,-0.460823377
1,-1.85262009,-0.0782943808,2.1755855,-0.526900427,1.08133086,-1.80612393
1,-3.15792528,-0.114933865,3.68591055,0.282517834,0.685924231,0.221857418
1,-1.60124309,-0.214591358,2.37232779,-0.276826311,0.975015404,1.33465344
1,-1.82529365,0.381230786,2.19740439,0.686442688,1.76865308,1.10874107
1,-2.15842734,-1.7583279,1.83755279,-0.735248132,1.71914674,-0.330012527
2,2.18203238,-0.357043348,-2.88938208,0.997158776,-0.200500299,0.70283971
3,-0.694333623,1.15572859,-0.27760493,-0.852214202,1.40945718,-1.14260958
2,2.7074782,0.532338164,-2.09764391,0.975798701,-0.275392442,0.388177884
1,-2.16514361,-1.83329164,1.24301864,-1.7950931,1.00022229,0.233974974
3,-0.61956331,2.24441253,-0.784603954,0.177278746,0.569807872,-0.664310958
2,2.94787348,-1.031119,-1.38438407,1.2452815,-0.0822450306,-0.0116375795
3,0.293783221,2.14480631,-0.296120406,0.644235583,0.774496319,-1.55258158
1,-2.30227045,-1.31119906,3.09081861,0.036847126,0.66418362,0.888083238
2,2.77107946,-1.55180819,-2.52495324,0.0578909675,0.144690078,1.29540563
1,-1.97965187,-0.850418008,1.43868333,-0.93042897,1.34605467,0.529301115
1,-1.96375089,-1.93648092,2.73708814,-0.169066034,1.14777054,0.302333789
3,0.584258094,2.12299821,1.0545524,-1.35180973,0.766075256,-1.73944212
3,0.260076241,2.61853229,-0.745632549,-0.788381524,0.648853843,-1.13595621
3,0.387511398,2.13296305,0.240190054,-0.1494543,0.676984377,-0.0622028372
3,0.139637015,2.39389377,0.0224646264,-1.7410437,1.4744434,-0.249446751
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
1,-2.69179492,-1.92910446,3.5739556,-0.0181511274,0.705386878,-1.16619862
2,1.29338607,1.02899907,-1.66841542,-0.275836781,0.641788773,0.243151583
3,0.397099788,1.07958781,0.44547012,-1.11874379,0.0401452386,-0.0317719764
1,-2.07515428,-2.29186514,0.346338143,-0.321755282,1.11404847,0.325002969
1,-0.781079412,-0.957917105,0.407020537,0.125885525,1.21346397,0.534149147
2,1.51477269,-1.32047555,0.436516171,0.738610964,-0.820456476,2.55419946
2,-0.652432716,-0.860078039,-1.2039863,0.709869466,0.0838021949,-1.23617036
2,1.55162546,-0.354516434,0.202720874,-0.324597902,-0.129238079,-0.0135887014
2,2.74643433,-1.2689656,-0.336581726,0.302115464,1.20685509,-0.572604825
2,-1.29172899,-1.98901552,-1.03352596,0.68257228,1.68173735,-0.254112657
2,0.169166051,0.0619635462,-1.93122317,0.445343312,1.4252072,0.124244761
1,-2.11010242,-1.97694844,3.17410128,-0.0135724336,-1.1422121,0.614788435
1,-0.618622005,-0.929538867,1.23335375,0.428610499,0.81785948,0.937834735
1,-0.282640777,-2.16940426,-0.159404318,-0.904562483,0.206652147,0.91402839
3,-0.722234993,1.6188139,0.0507725177,-0.108209027,-1.61002215,-2.28066066
2,2.86839143,-0.464011803,-1.72962682,0.290556126,0.992629247,0.855252025
1,-0.411188817,0.305733734,0.0661087302,0.789600757,-0.290613048,1.84465918
2,3.06086127,-0.835124789,2.43882953,0.174862342,-2.11366408,1.93704432
1,-1.13070965,-2.34188484,1.15640501,-0.126797071,0.940735108,0.0201537946
3,0.318424027,1.90833946,0.855650514,-0.649463736,0.16998753,0.305637145
1,-3.10316892,2.70472184,1.00373799,-0.238436269,0.854949779,-0.804675787
3,-0.153249154,0.486917268,-0.149127696,-0.200093593,1.3654821,-0.632714748
1,-1.94466191,-0.442564291,0.893372401,0.0205740244,-0.911233877,0.624580739
3,1.18566208,0.712494884,-1.87061437,-0.300541346,-1.06341933,-0.97332784
2,1.35680094,-1.04596406,-0.864057309,0.971429634,1.99068727,0.554238105
2,1.10010029,-2.8197342,-2.31875666,0.367505237,0.698736543,-0.96711941
1,-0.554564908,0.895089296,0.692371842,1.31148371,-0.0200742434,2.8312195
2,0.693346158,0.0967269755,0.0651900479,0.753795599,0.273486243,0.0772916286
1,-2.42635089,-1.53007069,2.12889963,-0.041929663,1.68816116,1.55097895
1,0.0243222434,-1.76644974,-0.795248641,0.0180083149,0.337691757,0.238331734
2,2.64524419,-1.54087062,-1.04875407,0.164390803,-1.76736823,0.469680197
3,-0.0498135475,0.64185863,-1.34617561,-0.606265236,0.833021112,-0.639103391
1,-3.28862896,-0.220103585,1.28058736,0.369142335,0.704564698,0.113047754
2,1.80972562,-1.87622768,-0.970637477,0.258283407,-0.0451100672,0.211985858
1,-0.796130017,-0.46458148,0.472696632,-0.130257749,0.377071864,-0.268026411
3,-1.04438231,2.07766195,0.512991368,0.800278833,0.13193542,-1.52610433
3,-0.307990871,0.926182186,1.65056248,-0.125268885,1.03633608,-0.461333851
3,-0.245498775,0.158916178,0.535408316,-1.2631609,2.05272256,-0.0987972066
2,-1.13156052,0.117538863,-2.4240689,0.149649963,0.514762014,1.17143096
3,0.812066422,2.43526744,0.562256246,-0.899313138,-0.671088611,-1.08984121
1,-1.69473013,1.99766986,-1.19238271,0.810396467,0.324103511,-0.783238765
2,0.365485306,2.30130153,-0.202759848,0.913435813,1.15884757,-1.97446192
2,1.03641905,-1.88624866,1.59599444,0.388573633,0.751343784,-0.310825687
3,-0.878198257,-0.933438723,-4.03843557,-0.667783951,-0.214089745,-0.0265461442
1,-1.59012769,-2.99158088,0.74966176,0.64106098,0.393539462,-0.350605163
3,0.185994057,0.226117497,0.95561046,-0.0297961563,1.53309976,-0.493355929
3,0.429017091,1.2659434,0.93090141,-0.328896189,1.86688331,-0.759996843
3,-0.774620082,0.436498365,-0.590357341,-0.30254992,0.239773143,-1.6658517
3,-1.21720432,-0.378207823,-1.09654306,-0.568443879,-0.722976856,-1.96933521
1,-2.35048869,-0.55280755,2.54464446,-0.284369461,0.71024511,-2.62337435
3,-1.66145845,1.56071186,-0.738552741,-0.77993718,1.08666387,-1.05448464
1,-0.0551944688,-0.3514059,-0.66363627,0.00192470454,1.96743693,2.00854867
1,-1.51226258,2.82171784,0.204145213,0.0201586979,-1.29067328,1.05275634
2,1.78522699,-0.596065354,-1.58548245,0.388731491,1.05524423,-0.942885128
1,-1.14532704,2.32563853,-1.46706938,-1.12782449,-0.491915044,0.277149032
2,1.43282563,3.26936194,-1.70754297,1.27093692,0.380850698,-0.176560426
2,0.0108051295,-2.33787474,-1.43397007,1.25719139,0.838061402,1.09510815
1,-0.71315354,-1.41550595,2.54748304,-0.203500799,1.09051199,-1.02430486
2,0.591126393,-0.204737438,0.334004802,1.27309331,0.638422403,0.0589796809
1,0.11233069,1.17620869,3.61859507,-0.122379927,0.389019749,1.30586079
2,2.06218199,-0.453513639,-0.175649341,0.175050306,0.882217647,-0.962797371
2,1.31751255,-2.32480483,-0.860421527,0.796184243,-1.87445041,0.723248943
3,-1.42528577,-0.020156124,0.666493726,-0.0588547458,-0.497208445,-1.84252948
1,-1.78942917,-0.418015922,0.997600588,-0.928426314,2.00672432,0.58370048
3,0.726739444,0.366148118,0.280771014,-0.310815756,-0.914586871,0.0158240968
3,0.668709263,0.445067453,0.651380772,-0.694879829,-0.767744625,-2.58828368
3,-0.217898818,3.12975122,-3.43334198,-0.408597641,1.18153662,-1.44651555
3,0.921531185,1.49808704,-1.50389241,-0.807015935,0.514746015,0.0200742836
1,-0.993557705,-0.2965847,1.20471297,0.607054763,0.92635504,-0.741037589
2,-0.613390268,-0.390281629,-1.01707609,1.12315132,1.2116887,0.992470298
1,-1.16062928,-2.69082764,1.9895348,-0.176441107,0.403311075,-0.590495974
2,0.849136736,-2.13166382,-1.72406911,-0.79163709,0.250458123,2.04018273
3,-0.897160911,-0.93260324,-2.55643546,0.313565195,0.854693132,0.296148378
3,-0.669972139,-1.21635057,-1.27530408,-0.449349622,0.960264342,-0.138315473
1,-1.25388283,0.0818332369,2.85463326,-0.0550771537,1.04041513,0.453589436
2,0.670938853,-0.940012007,-3.47225938,0.617370346,-0.682247707,1.03326748
3,-0.963896516,5.25865096,1.13316623,0.306631974,0.601409186,-0.285870192
2,2.50655814,2.79241895,1.37367136,1.4399735,-0.943441217,0.520366298
1,-1.91663554,-0.442708809,-0.105035672,0.0267271552,0.25086483,-0.413824843
2,0.658966712,-1.84984376,-0.460498354,0.119277726,0.70221349,0.447013842
3,-0.517089798,2.45859959,0.83715889,-0.654389113,-0.205475935,0.0145893584
2,2.74471556,1.76783056,0.678660695,0.813862004,0.449843654,2.18038744
3,-0.211550609,-0.486488038,-0.790107012,-0.931422137,-0.709512154,0.367016199
2,1.53603001,1.10814201,-0.681283028,0.825659017,0.807379275,1.23365275
1,-3.85459485,-0.155109493,0.993236857,0.563198211,0.931095655,0.392398047
2,0.843666644,-1.37769862,0.630502205,1.33231254,-1.88832552,2.06142975
2,0.943073068,1.02930542,0.762976053,0.832910174,-1.30847434,1.49279848
1,-1.22196924,1.62699792,-0.101445377,-0.205300331,-0.55593317,-1.12904433
2,2.19374239,-0.682978507,0.702580053,0.478311262,0.856056058,-0.604102353
2,0.56510145,1.53138235,1.25341726,0.895773833,1.09181323,1.91249503
1,-2.24796915,1.75694236,1.31513594,-0.598889578,0.187861031,0.219548222
2,0.378843846,-4.12073245,-0.301081066,0.924975158,2.06894868,0.81277816
1,-2.40812374,0.66346944,1.67403924,0.959649292,0.194630569,-0.213410413
3,-1.07098332,2.54262169,-0.392794826,-0.179909154,0.30625426,-0.753638273
3,-0.509030711,0.718968286,0.232045862,-0.562832088,1.90780292,-0.25722724
3,0.529578784,0.680626573,-0.529599537,-0.986893853,1.31883024,0.167057932
2,0.563959645,-1.21520631,-0.746995765,0.257926474,0.623959097,-0.539379205
3,1.30421997,1.88972181,-0.00260451664,-0.421240741,1.2936621,0.417401461
3,0.455626736,1.31510203,1.23277339,-1.2539696,-0.611650915,-1.01184486
1,-1.06519908,-0.944314375,2.23096125,-0.3036192,-0.0351941779,-0.07211581
3,-1.89449743,3.69187029,-2.43167284,-0.888123578,1.08732468,-3.16698153
3,-0.418598424,-1.0959811,1.24040564,-0.441505155,0.294760069,-0.0718393244
1,-1.82547981,1.95401677,1.59210883,1.05458388,1.29230596,1.47926858
1,-1.99096073,-2.37501019,0.234744851,0.476548334,-0.0364056452,-1.48680498
2,2.23371691,-2.51087144,-3.20063283,0.542037277,-1.02548598,0.178919236
2,0.952277261,0.708595166,0.357023833,0.483449289,1.31943172,0.785602018
3,0.174716379,2.39382423,-2.29511818,-0.659682014,-0.945050384,-2.16525272
3,2.07815472,-0.465876604,2.51706847,-0.33418417,1.84276352,-0.616244307
2,2.57617763,2.32471334,0.666634596,0.628232361,-0.0677218337,-0.37691958
2,0.390897682,-1.32524379,-0.963252516,0.290466389,0.772285676,3.64972851
3,0.313945804,1.66114008,2.82612868,-1.01846332,1.53769018,0.990088153
3,-1.42596371,1.79947615,2.17878736,-0.317528347,1.3487163,-0.938154883
2,1.10730684,-0.891944816,-2.74954568,0.343797364,0.934465744,-1.61324834
1,-0.145168281,2.5420232,0.838952805,0.407395934,0.259748349,0.840030616
3,-0.133129353,1.90487957,2.01371262,-0.507557151,1.51469036,-0.521873537
2,3.1342405,0.22153152,0.496242876,0.873634893,-1.68499792,0.46962724
2,1.51205658,0.532351925,-1.33051706,0.927128222,-0.644617932,-0.651041147
2,2.01041946,1.19473962,-1.86698479,-0.456464601,0.0667936866,-0.710422635
3,-0.815804697,0.98978972,1.45689197,-0.371071496,-0.989897983,-1.34856279
3,0.381284344,0.5392837,-0.8406709,-0.833426392,1.17396775,-0.276300002
2,0.681692975,1.91902729,-0.690185146,0.530472033,-0.37977918,0.810949789
1,-1.59654313,-1.77713457,1.50272438,-0.115368025,-1.09193183,-0.632876358
2,1.8881362,-0.406898986,0.174950106,0.828947721,0.0825808599,-0.207642441
3,1.25090833,0.481735734,-2.32691566,-0.73446233,0.359157216,0.306692762
3,-1.83275149,4.46961599,-0.787702185,-0.189286387,-1.1895231,-1.18435959
1,-2.95980303,-1.83617497,2.87360365,0.949141932,0.472968045,0.0415345243
1,-1.43587827,-1.98043146,-0.489187377,0.366352843,0.0576025966,-0.463971402
1,-2.44695108,-1.15765578,3.29840821,0.780518861,-1.81041139,1.17896114
2,1.97054653,0.316634756,0.51817129,1.41777012,0.477708639,0.858064418
2,1.32902472,-1.50189802,-0.786487862,0.758268158,-0.962549229,-0.909379339
2,1.07065254,0.147979032,-1.19171834,0.135274704,-0.229812608,-1.80797961
1,-2.47333706,0.124380083,2.73254046,0.0403223949,-0.221363918,-1.15166604
2,-0.643812285,-1.64595882,-1.18375471,0.131051974,0.2818689,-1.16403629
1,-1.76272656,-1.75665337,2.71095152,0.827307942,0.363527521,-1.92536657
3,-0.806766878,0.37720961,2.16650067,-0.499071533,0.653932438,2.31208361
3,-0.54828847,1.91326357,-1.21322479,-0.49024662,-0.237091015,-1.19671032
1,-1.03701781,2.46736987,-0.869710043,0.269317756,1.16154002,0.500197961
2,-0.515517585,1.61907215,-0.765336342,0.222135056,0.686654712,1.46770642
2,0.892820424,-2.0071608,1.87321008,1.32909105,0.574491097,1.78569599
2,0.385074645,0.855106328,-2.43632139,0.468327794,-1.0675331,3.34693047
3,-0.141515118,1.31301771,-1.20236135,0.33521356,2.78259574,1.33537258
2,0.663106882,1.14427085,-3.00005317,1.83401493,-1.60016851,0.220064799
1,-1.3965972,-1.39925618,0.972394568,-0.860013646,-1.29231167,-0.260890744
1,-2.53653991,0.235060625,0.852310257,0.41088229,1.31503513,-0.177175745
1,-1.97607132,-1.82501135,1.86288779,-0.206885633,-1.14615539,-0.871817612
2,2.7015901,-1.70092829,-1.32383768,1.1333271,-1.50628061,1.26840698
2,0.554913007,1.18232852,-0.211953089,0.167142626,0.630873101,-1.1141597
2,1.76563125,-2.00637255,-0.45975225,1.04951723,-0.477557795,-0.322433609
3,-0.19021143,-1.20208022,0.902229009,-0.769268643,1.10484084,-1.15918237
1,-1.02783192,-3.94998318,1.92403885,-1.17392447,-1.52402036,0.00573916508
1,-0.94932803,0.71694081,0.0706186032,0.185498631,2.67865228,1.00742114
1,-2.78336455,-0.257836594,-1.18007665,-0.341477205,0.619647859,0.493241577
3,-1.03734643,0.349932934,-2.34586118,-1.40478987,2.14317758,1.92898809
3,-0.846150492,-0.0326586486,-0.927711922,-0.113417649,0.193747952,-0.189663445
1,-0.187594723,-1.4488747,-0.281102635,0.233230237,2.20279345,0.564275842
2,1.45050691,-2.7084941,-1.41711799,0.767205049,-0.230309036,1.24111486
3,1.03490398,0.79844386,0.135800034,-1.76537072,0.669408909,-0.251447161
2,-0.0427715057,-0.765691137,-0.885651111,0.152506829,-0.637084617,-1.07646981
2,2.66895331,3.5280434,-0.599216418,0.994406042,0.358965999,1.28334066
2,1.24827687,2.16312144,-1.15096727,0.526307174,0.730620069,-1.02612189
2,0.82776036,-2.53663638,-1.34256419,1.09105304,0.378386054,0.384970488
2,2.3497577,0.482870139,-1.43050291,0.927610486,-0.790250736,1.65063157
3,-0.198252226,0.975927711,1.51898287,-0.0633397837,-0.0833888905,-0.447230527
2,1.76765825,1.18276846,-2.6838163,0.00706403149,-0.453959636,0.351417743
1,-1.88729084,-1.72099269,2.24763402,-0.196989786,-0.296346868,-2.11288063
2,-0.0606677493,1.14913053,-1.67700827,-0.0643147602,-0.520532794,-0.422680394
3,-0.526032901,-1.39307739,-1.56189164,-1.61175439,-1.07263672,0.0526449154
3,0.37083428,1.3259676,-0.089870386,-1.1516603,-0.177370196,0.396845295
1,-2.28015697,0.471944895,1.50685616,-0.159079654,0.667243705,-0.220276499
1,0.15515866,-1.40792259,2.24555085,-0.346506853,0.548379688,0.114292228
1,0.0945865821,-1.45422907,2.00270003,0.727851263,0.540402587,0.335280079
1,-0.0664399671,1.18819361,2.17110146,-0.807252975,0.822618467,0.534904794
3,-0.570302099,2.40433167,-0.530633241,-0.196570441,1.48240446,-0.272855327
2,0.622945612,-2.91887583,-3.24315102,0.698408748,0.00463516353,1.35569937
3,-1.80389168,2.33207317,-1.26283784,-1.0938172,-0.27293301,-1.08677463
1,-0.219700436,0.105358354,1.82518563,-0.400772331,0.0124549863,-0.490136232
1,-0.926113462,-1.95061888,1.8818242,-0.436331897,0.442342653,0.226514846
2,0.370033723,-0.401209845,-2.03439626,-0.11599115,-0.170458848,2.3843692
1,-1.18934406,-1.19203576,1.07343988,-1.04221087,-0.472740439,0.321618578
1,0.38973375,-0.756275027,0.528584612,-0.0176019874,-0.0726113694,-0.995098
3,-0.223736841,1.50762281,0.0783320915,-0.562256797,0.45454386,1.29381966
3,0.179979369,1.05042227,2.10906286,-1.18477969,-0.281714116,0.786779109
2,0.315914639,-0.341679611,0.302414056,1.03462339,0.140852517,1.1932257
3,1.6987164,-0.586779917,-1.82449014,-0.745725612,-0.382204933,0.325477075
3,0.286527611,0.17095588,0.775377314,-0.791744509,0.594056078,-1.19668179
3,0.405678871,0.875401705,1.28497615,-0.311313767,0.616308654,0.67010978
1,-1.26372233,-0.159906329,1.977711,0.215061131,-0.614809683,0.48192656
1,-1.71678174,-2.58143102,1.48923727,0.559817147,0.927049717,1.1766847
3,0.652509352,0.969416084,-1.10586758,-1.12082532,0.85998002,-0.730280121
3,0.374734555,-1.49084952,1.21479797,0.495921166,0.42849547,0.193937482
3,0.252248625,1.10135897,1.28102812,-0.675721766,-0.805022691,-0.255575684
1,-0.753425393,-0.430801711,1.50613994,-0.501119926,1.78807484,-1.96817588
1,-1.23729795,-2.18314748,1.57467033,0.182394563,0.711281713,2.73170776
2,1.70524275,1.32095764,-2.70453231,1.68473639,0.00333245784,1.06809931
1,-3.09430998,-0.830096374,0.0454514665,-0.437422443,1.3428477,-0.499337925
2,1.06152271,0.0225070902,-4.27774451,0.976778863,1.0676968,-3.02676024
1,-1.26453026,-0.101793534,-0.147083269,0.543724437,1.54294899,-2.57752246
1,-1.51021112,-0.539747437,1.42423889,-1.0357729,1.43533859,-2.08443296
3,-0.722024043,0.832866419,1.48202238,-0.600651042,0.44801469,-1.32341878
1,-2.76122884,-0.2756375,-1.94451904,0.375742382,-0.104557673,-1.24240227
3,1.34066229,1.02535054,-0.724761502,-1.02906151,0.699450087,-1.17056431
1,-1.3442466,-1.87783389,1.43573935,-0.594846665,-0.135401028,-1.93742183
3,0.359895719,1.02926289,0.763838894,-0.731631519,0.0223215874,0.963312427
1,-2.27635906,0.334463788,1.40447464,-0.822767329,2.41496504,0.867127534
2,-0.0538402295,-1.38774676,0.18937913,0.0495910378,-0.473076471,-0.444676616
1,-0.95716163,0.0186073151,0.609129151,0.28739075,-0.271014374,-1.2731342
3,0.560539156,-0.780456662,1.56149847,-0.987747087,1.05200541,0.0327817842
3,-0.0347875859,1.77760893,1.18744634,-1.48380804,-0.645077899,-1.00560124
1,-0.133747837,0.934804092,3.06289418,-0.216568357,1.24421172,0.490237099
2,0.425865616,-0.32385421,-3.08238103,0.179400189,-1.37287117,-0.0800585531
3,1.05530735,1.49872981,0.563663446,-0.31188906,1.87826244,0.526883219
2,0.843736011,-2.13072054,-1.29027216,0.731113542,-0.0772523175,0.670081751
2,0.422304211,2.97505262,-0.594673064,1.47573945,0.135904318,-0.0861354811
3,-1.19397719,-0.641140988,0.452417868,-0.686974522,-0.174772138,-0.34306933
2,1.04627353,-0.0375675957,-2.77593642,0.277220264,-0.403082404,-2.22339438
3,-0.72924905,-0.776029493,2.82957216,-1.38192452,1.93428408,0.0386279323
2,1.56763353,0.663879211,-1.63205888,0.864387201,0.710282887,0.161098474
1,-1.45741734,0.582738313,0.764213604,0.685497735,1.30058413,-0.706743053
1,-2.08733469,0.637108073,-1.4531678,-0.537942027,0.575604182,1.04845778
2,1.53821655,-1.40496245,0.0229354701,0.993009141,1.69858901,0.0328317478
2,1.07003455,0.937386172,-2.59656778,0.603432836,0.541335445,1.20164061
3,1.52546883,2.22748507,1.07810711,-1.3493318,0.711757023,-0.217676775
2,-0.266144595,1.86597159,-2.3866122,0.517818914,1.22378899,0.271614599
1,-1.2032294,-0.654454367,-0.732197585,0.0158350382,-0.315272948,-1.5196035
1,1.04622607,-2.32652328,1.35065437,-0.418132349,0.67732977,2.43252191
2,1.10452831,-0.567142123,-2.05015725,1.39165228,0.787696054,0.264401448
3,0.549197767,3.0397647,0.323160036,-0.0845610318,1.69638618,0.940647543
1,-1.34565809,-1.16297594,2.1944524,0.377961103,0.177149872,-0.894284155
3,-0.539750064,1.05192831,1.8318333,-0.49100745,-0.389165218,-0.969550826
3,0.218705319,1.36881535,-0.519185079,-0.676645754,-0.426272273,-0.842091023
3,-0.259968406,-0.931869798,-0.224231293,-0.094886003,2.57042123,0.934465382
1,-0.966346565,-0.871321176,1.85245911,-0.360490888,2.48329539,-0.201642661
3,0.465155573,0.231768149,1.60889187,-0.0048007329,1.39526507,1.59030916
3,1.791346,-4.33664899,-0.413124878,-0.326428383,-0.204120795,0.0394978958
1,-1.13747601,-1.49570438,0.318638345,0.409626303,-0.729439394,-2.97282086
1,-1.45131256,3.33084728,2.97162184,0.0606181657,1.38364689,0.268887747
3,1.51020782,-0.708327894,0.760495485,-1.23959309,1.03570644,0.0192947623
3,-0.474758544,-2.08605845,-0.163171587,-1.72450591,-0.329447789,-0.165788471
2,0.948934411,-0.72898464,1.39103938,0.626140384,-1.74516458,0.204460845
2,2.12930395,-0.741507965,-2.61198804,1.04834205,0.0388645995,-0.620084311
2,1.75844115,0.836745584,-0.159094736,1.2337668,1.02048697,0.0425577855
1,-1.87018739,2.61088147,1.39868111,-0.399009393,-0.446402517,-0.961140678
2,1.13355744,-1.42054687,-1.4960138,-0.39981257,0.0171412456,0.765447573
1,-2.17645145,-1.96285098,1.19021194,-0.177987842,0.216660555,-1.77094328
3,-0.51515996,3.10270931,-0.0595087219,0.00988468067,0.826043968,-0.293985494
2,0.9262765,0.418227727,-2.28165142,0.473101097,-0.887566516,0.253887676
2,0.995724147,0.216132447,-1.28634663,0.294804798,-0.0748169256,0.346018196
1,-1.00858364,-0.085773144,1.19410235,-0.0940800316,0.961277523,-1.95573203
3,0.644761454,-0.54981034,2.84119914,-0.200285402,0.240878367,-0.863512051
1,-2.12316463,-2.60746277,-1.82296683,0.530052083,0.265564046,0.703698863
1,-0.573679142,-1.55724959,3.02446565,-0.582539947,2.66451439,0.432378402
3,-0.533613767,-0.343642252,-0.111141719,-0.0894199498,-2.01164562,-0.555219815
3,1.8520073,1.27352305,0.0730176017,-0.639346559,0.259990659,-0.160614136
1,-1.75150411,-0.765344522,1.08796406,0.0301337089,1.43217003,-0.761639247
3,-0.46527082,0.474166389,-0.0666964646,-0.696583304,2.0775864,0.324030225
2,1.4372767,1.61245824,1.60221284,0.932376431,0.455510229,0.682871752
3,-0.264742978,0.502918926,0.612091058,-0.124210322,0.227152488,-0.596094629
1,-2.53818894,-1.46419073,0.736452565,0.392038636,1.74749756,0.259274049
1,0.771099991,-1.93095383,2.01939756,0.204972241,0.279355361,-1.13104485
1,-1.76070423,-2.89077636,2.32078624,0.146343681,-0.357644523,0.0649619997
1,-1.27504925,-3.25194118,1.70817799,0.336269307,-0.104349435,-0.0303330252
1,-1.07189534,0.0387675961,2.37569591,-0.347844466,0.544264404,2.96042762
1,0.384907188,0.70453512,1.15641135,0.151799194,-0.114126015,-0.980508508
2,0.120156627,-0.246470978,-0.991022549,0.272100023,-0.204379482,1.48440672
3,-0.704282818,0.767892051,2.0865931,-0.377200479,-1.22638182,0.664988481
3,0.0840469878,2.06540457,-1.038196,-0.395888209,0.0177187194,-0.33701197
1,1.45384927,0.832198564,2.44455189,-0.0593448677,0.879629864,-0.587942322
1,-0.842563816,0.926546609,0.809705192,0.268628946,-1.33010706,-2.27100161
2,0.798618216,0.592340728,0.381209974,0.726428051,0.237809393,0.873896127
2,0.946370077,-1.27805786,-1.00421946,1.2708895,-0.788547996,-0.37892472
3,-1.0128433,-1.07577757,-1.38354035,-0.862001807,0.201766188,-3.68050377
3,0.137447342,1.36328118,-0.514645427,-0.692336561,1.30837667,0.787692176
3,-0.694285528,0.457915939,-1.64137109,-0.95096519,1.48263403,-0.907788942
3,-0.0629194855,-0.403936544,0.84817199,-0.414814946,-0.018601207,1.45121213
1,-1.99669043,-3.18857098,1.00227458,-0.448673789,0.705545437,-1.42324597
1,-1.33529537,-0.703815542,1.13072397,0.368810577,-0.933794715,1.36614679
1,-1.9137979,2.90871293,2.29591035,-0.681836874,1.46460439,-1.77806442
1,-1.32722234,0.450784818,-0.844699528,-0.221395035,-0.591709979,1.95931452
2,2.86986004,1.21488454,-0.901610973,1.24295418,0.606808508,0.157769579
2,0.725556133,-1.76511968,-2.57896223,1.25505849,0.284293176,-1.89859629
3,-0.245351229,3.80570805,0.135453197,-1.07163665,-0.421543845,-1.04496147
2,1.19020749,-0.204097449,-1.20451055,0.743031561,-0.610999503,0.175185689
3,0.988249829,1.3247187,-0.0906340261,-0.094291706,1.71025088,0.894397452
3,0.282741548,-0.464510706,0.372878762,-0.131893778,0.68361157,-0.775674296
1,-1.36834516,-0.624403612,0.671378844,-0.334246383,0.999729734,0.827749774
3,-0.971078857,2.64607627,-0.00819493228,0.185755988,0.146363958,-0.842025446
2,0.6860449,-1.41867562,0.267509591,0.458596481,0.992273304,0.381144226
2,0.307812163,0.693985623,-0.880563319,0.171531763,-0.647921719,-0.335031946
2,1.22657562,-1.80668565,-1.11969903,0.681571772,0.00601746348,0.155203118
2,0.88385727,0.10464508,-2.31077564,0.423065589,0.537453242,0.60396705
1,-2.545926,-1.27715923,1.51474156,-0.0281410641,-1.31912658,0.0744574903
3,1.14064802,0.124706079,-1.10149679,-0.86212829,1.7058522,0.488701463
2,0.25300861,0.324296383,-0.882577071,0.828692662,1.51639921,-0.833380028
3,1.23523184,0.0606065179,0.758937315,-0.044171171,-0.276770757,0.0203855338
1,-1.65937356,-2.70464578,0.116105713,-0.264281656,0.815552666,-0.436417155
2,0.92113546,0.294161808,-0.846822119,0.920486468,0.27255142,2.2348541
1,-1.0664181,-0.0589386852,1.58894509,0.134838256,-1.74160711,0.249060901
2,1.22133657,-0.979033077,-2.31655048,1.10580085,-0.0892036592,1.48394715
1,-0.193547076,1.43390087,0.710507599,1.22773328,1.24654546,0.644295167
1,-1.78167181,-0.458133646,0.184718913,0.236997482,0.268379311,-0.0826165519
3,0.0288341263,0.983009572,3.02239335,-1.11577364,1.21671958,-0.76844013
3,0.140686566,1.53002349,-1.21572421,-1.56095999,-0.0343437522,-2.01988698
2,0.561866931,-1.49829034,1.3143944,1.28576035,0.500406933,0.446888195
3,-1.88377777,0.831402522,-0.152874725,-0.299113719,-1.30994319,-2.37228008
1,-1.12700699,-1.99578673,2.09075889,0.05233278,0.438266358,1.85170135
2,2.6149425,0.469227919,0.103709063,0.613445295,1.38025195,-0.20542667
3,-1.16331123,1.5641953,0.120124033,-0.211561613,1.69057287,0.846273492
1,-0.46070457,1.84796122,-1.05853234,0.28775649,1.7144554,1.6562614
1,-0.793703342,1.7635522,1.48878249,-0.567116947,-0.47495831,-1.3686022
3,-0.670348273,3.70462304,1.06409198,-0.493303892,1.53389974,0.08072062
2,2.15695961,1.40903922,-0.162664324,0.837734261,-0.834875327,3.01482333
2,2.26606,1.8961129,-1.39013574,0.648736251,-0.521858531,0.134487041
1,-2.01252711,1.63711944,0.824101043,0.392110755,1.76892404,0.579814651
2,1.56578646,0.246825696,-0.0560546849,0.338212299,-0.258409493,0.19881798
3,0.947239405,2.4897985,0.242059125,-0.852173061,1.19591639,-2.07728157
2,0.928518657,-2.23923351,-0.6436622,0.0820668946,-0.903303084,0.851697102
2,1.34029917,-1.06273191,-1.55775245,1.39968834,0.498472613,-0.0712934698
3,0.590329534,1.93005653,0.477884309,-0.170824487,1.77647485,-1.55397314
3,0.13969968,2.42345064,-1.9762392,-0.965982848,0.734668079,-0.329687926
2,2.42402678,-3.7810206,-1.29951595,1.0180526,1.47618646,-0.918950399
3,0.313201239,-0.10694657,0.170968455,-0.61761987,0.629671264,-2.22739811
1,-1.86883431,-1.86509932,2.31000166,-0.0506427301,0.32675185,-0.785596118
3,0.142056828,2.62767812,1.23255773,-0.917281741,0.554265562,0.0160469332
3,0.501540679,1.15175065,0.464292649,-1.24157228,0.2930927,-0.599734158
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
2,1.76211846,0.514933119,0.753005065,-0.509784174,0.311243277,0.82643229
3,-2.71423838,-0.970477291,0.719888119,-0.731414168,1.90749326,2.52642831
1,-0.72339005,0.863856638,-1.05611078,-0.177499635,2.4623895,-0.0751914262
2,1.82270134,0.404091304,-0.124847724,-1.07750367,0.574825966,1.1087686
1,-1.11875819,-0.315295936,0.101160275,-1.18622292,2.08139714,0.0655669281
2,-1.06303566,1.4275594,-1.09360512,-0.16567714,1.99656864,0.932160972
2,-1.57919014,0.768306032,-0.827192446,-0.326482615,1.96563005,0.885833751
1,0.26375373,0.415176986,0.940479958,0.00603749501,0.436095799,0.278910913
3,-2.71243147,-1.28045983,0.910830809,-0.433821358,1.72128038,2.03871704
1,0.753847734,0.0401538391,0.386422076,-1.0957214,0.199166425,-0.194652508
2,-1.94923234,-0.0839443349,0.632118432,-0.967774133,1.81732053,0.79231458
1,0.0213322827,0.869121901,0.218903186,1.16174846,-0.0852074117,-0.226005007
3,2.90501696,-0.559415643,-0.310373819,-1.05171994,0.661761208,2.23361101
1,-0.942985348,-0.664125463,1.23540115,-0.391850084,1.8265695,-0.349913276
1,0.850481364,0.307467762,1.14466373,-0.296012705,0.631758121,0.476869283
3,0.759912896,-2.93746091,-0.619321062,0.487892747,1.26722511,2.2833496
3,-0.601338525,-3.17451893,0.383381881,0.691870502,1.25124286,2.17868889
3,1.93536278,-2.805328,-1.33025371,0.518190218,0.81945245,2.30688785
1,-0.975679465,-1.07313722,0.701569897,-0.338741514,1.66222209,0.061851407
3,1.00271853,-2.98055908,-0.332444386,1.28534862,0.897187335,2.26364506
3,3.46643195,-0.438638508,-0.334155123,-0.905625042,0.78952833,2.2816964
1,0.928194684,0.333156431,-0.0618025233,-1.19825583,0.585155458,-0.103966432
3,-2.91009196,-0.496843281,0.0450001511,-1.03907249,1.66611514,2.42071386
2,-1.00302838,-1.81391184,0.923186287,0.29413589,1.55768589,1.12009415
2,0.900480353,1.46867021,1.13539055,0.511953011,-0.0291992635,1.18629716
3,2.96928074,-1.85056329,-1.18494566,-0.596246448,1.02530852,1.76443354
1,0.927154742,0.329673602,0.671536649,-0.64948176,0.264813466,0.382499392
1,0.784262746,0.60541412,0.767663271,-0.668238085,0.100140376,0.107952819
3,2.99289997,0.393863755,-0.228361369,-1.15824459,0.577160704,2.23775444
2,-1.90538096,1.07965076,-0.607181139,-0.472956806,1.92950881,1.25939705
2,-1.05928798,-1.83288469,0.866967733,0.280802769,1.2008221,1.01568521
1,0.853605308,-0.905301116,-0.756976435,0.391582255,0.804667235,-0.314627651
3,-2.86874957,-0.411149526,-0.122934823,-0.67448762,1.94036473,2.26788491
3,1.3390585,2.1074906,0.920572939,0.383618248,0.592097674,2.09697879
2,-2.04608175,0.19078657,-0.220779872,-1.12984729,2.08245629,1.20551762
2,-1.89249936,-0.198349475,0.626424027,-0.667306456,1.92410975,1.24509806
2,0.794122742,-2.11724469,-0.330704792,0.77317989,1.38056807,1.05425426
3,2.29977557,1.96313649,1.28061487,-0.188591839,0.414800294,2.37101907
2,0.393875195,-2.02279499,-0.281095286,0.917092379,1.44309943,0.835521405
1,-0.686347936,-0.938179253,0.800550054,0.588349631,1.34794118,0.0926054821
3,-2.56468029,1.41730108,-0.988872499,-0.603326267,1.65000908,2.12236712
1,0.546312864,1.02165573,0.924729806,0.278376837,0.0722945737,-0.187390882
3,2.23848631,2.18551889,0.609728193,-0.0144309983,0.342545762,2.10168292
3,-2.99102361,-0.550365012,0.297308812,-0.871502339,1.88468215,2.40825466
1,0.972416219,-0.237598127,-0.677220376,-0.7269662,0.689378273,0.154875675
1,-0.702337211,0.444504355,-0.634840732,-0.29999528,1.78180751,0.0747379219
2,-2.10098461,-0.67757377,0.447614875,-0.53369533,1.3708788,1.07399118
1,-0.197348807,-0.874251524,0.67653778,0.637906482,1.03558142,0.109447916
1,0.356228444,-0.826962131,-0.631239778,0.571776123,1.34008334,0.0890784249
3,2.52686264,1.55121474,0.927796839,-0.554744585,0.629483324,2.44247938
3,-2.77994837,1.57957097,-0.751859721,-0.65150339,2.07740809,2.07542106
1,-0.56654228,-0.831160041,1.01627087,0.222430316,1.5577517,0.116846355
3,-2.40873826,-1.89003547,0.790823392,-0.187543081,1.36773508,1.93643976
2,0.442352023,-1.80608547,-0.351791051,0.766891748,1.06755745,0.815538693
3,2.63396435,0.0323181309,0.106752897,-0.702275761,0.842491807,2.20131831
2,1.40653696,1.55331132,0.846444776,0.35501739,0.156252762,1.21565026
2,-2.15587772,0.798563833,-1.07922375,-0.779272198,2.07607245,1.02211143
3,-2.89520783,-1.41048569,0.878643167,-0.243285568,1.66690103,2.55986272
1,0.848559989,-0.662261201,-0.987434741,-0.268996077,0.9204404,0.0739418071
1,-0.930279431,-0.403228301,0.613337676,-0.851456136,2.09213807,-0.161254749
1,1.07762559,-0.70834661,-0.862546325,-0.238751396,1.14788075,0.14935613
3,2.88394702,1.00936404,0.821818084,-0.761517632,0.318848711,2.11350329
3,-0.442375393,-3.15791858,0.171729125,1.16802816,1.23740685,2.50536755
3,1.29789513,-2.86733317,-0.483394295,0.817013806,1.28386052,2.17716421
2,1.6470552,0.405418064,0.427625056,-0.846323734,0.376437078,1.23879506
1,0.109734647,-0.353823609,-0.810109517,0.877394067,0.943118172,-0.0639352522
3,2.62489221,-2.10307696,-1.01682907,-0.511483691,0.817861231,2.1650683
1,-1.19703028,0.107316531,-0.558208307,-1.08415904,2.2304128,0.266302592
2,-1.00086577,-1.77869997,0.883324025,0.300876683,1.64328545,1.2214043
1,-0.261541451,-0.828162025,0.382950285,0.897028322,1.16528321,0.106275925
2,-0.69076787,-1.83195551,0.424482173,0.731925859,1.61253835,1.06678013
3,2.85311992,-0.531116263,-0.333585316,-0.675567549,0.598088999,2.10108685
3,2.65714802,-0.694973594,-0.273620391,-0.856758475,0.683866468,2.38164232
3,-2.41925693,1.14835111,-0.73048945,-0.929112057,1.94578779,2.44616704
2,-1.75909076,-0.203346532,0.632843793,-0.819300831,1.68475991,1.18365194
3,0.753128958,-2.69345039,-0.747109622,0.849070405,1.47721665,2.57193185
3,-1.66604442,-2.50557004,0.792331157,0.6877572,1.22015062,2.29707782
2,1.783073,-0.280985269,-0.0616400577,-0.823141125,0.635968711,1.04338937
3,-2.53983732,-2.02168742,1.10795642,0.295494202,1.7163392,2.25552184
1,-0.928145255,0.360669436,-0.213001535,-0.830774337,1.79345936,0.3059819
2,-2.19550707,-0.707181683,0.829212007,-0.569299432,1.7603651,1.47708047
1,0.55895444,-0.796879803,-0.808667094,0.464238132,0.884197933,-0.324716362
1,0.438295809,-0.754136852,-0.663119133,0.66445634,1.31007067,-0.0388262441
2,-1.96413368,0.503323546,-0.412011296,-0.95794992,2.30559022,1.1963917
3,1.36687262,2.52454407,0.863598699,0.649696519,0.250059517,2.15850285
2,-1.95845611,0.857322468,-0.768804597,-0.735505289,1.82440281,0.874189003
1,0.369634709,-1.03546925,-0.170532166,1.32297538,1.2599097,-0.304265655
2,0.32567089,1.72052475,0.239518306,1.08340242,0.00356012897,1.16692191
3,-1.73890426,-2.68802348,1.21980968,0.354677853,1.44822153,2.09182308
1,0.339155568,-1.11770313,-0.613183326,0.654997978,0.728976893,-0.102704476
2,1.72554238,0.636459856,0.895788584,-0.117087893,0.390114523,1.48906954
1,-0.714399764,0.830687989,-1.02037234,-0.473276309,2.26860177,-0.152393101
2,-1.90253743,-1.18309906,1.04242619,-0.789255438,1.66212893,1.04230729
2,-1.57041194,-1.72597767,0.964691855,0.525303755,1.46517778,0.829688191
3,2.51462344,0.889090251,0.628061667,-0.862376222,0.437050309,2.26634047
1,0.615558424,0.809981586,0.900009519,-0.260011297,0.318741471,0.22821414
2,-1.4247145,-1.14191395,0.928376504,-0.603408339,1.79133377,1.28312993
2,-1.37627273,-1.39223948,1.06668019,-0.459494667,1.69440006,1.11222849
1,0.0706277593,0.993083005,0.0941818747,1.08787488,-0.135894076,-0.180121122
2,1.56585597,1.81006977,1.33353811,0.242855864,0.534527624,0.800508515
1,0.263392493,-0.646235057,-0.858417386,0.210045423,0.833654397,-0.129283714
3,-2.41379982,1.98777762,-1.36136965,-0.217196504,1.90331412,2.19422197
1,1.19469866,0.00495406338,-0.711575647,-0.576407546,1.05803314,-0.0784345687
1,-0.60230199,0.675675993,-1.2688316,-0.0560065729,2.11475869,-0.0612702054
1,0.160886431,1.03482538,0.13758602,1.10086497,0.0460078163,-0.280139407
2,0.43932359,-1.61396553,-0.534290429,0.481318674,1.40502094,1.24720964
1,-1.03511866,-0.324717884,0.738690088,-0.55876067,1.88312496,0.0667303648
3,2.73677054,1.55588919,0.93754156,-0.443831851,0.557852403,2.23325289
2,-1.95733958,-0.895820332,0.331332876,-0.81953487,1.89538933,1.06307648
2,2.0808359,-0.484670783,-0.15263394,-0.8396569,0.763581226,0.702971158
2,0.249101475,1.90851939,0.32828191,1.03214137,0.197937091,0.920254679
3,2.02420752,-2.30518636,-1.16159106,0.402549208,0.634898051,2.40879592
2,-2.04710388,0.860046316,-0.986432194,-0.388096846,2.06980254,0.97263539
1,-0.790320488,-0.659365285,0.690375824,0.17705979,1.4951018,0.446722666
3,-0.333048135,-3.18345374,0.326989587,1.10306894,1.38536189,2.20470268
3,2.3982144,-2.00761106,-0.817007867,0.0062383182,0.914371482,2.11501339
3,2.52095832,-1.51426786,-1.05608553,-0.224344559,0.906409331,2.4924633
3,1.68777538,-2.43753231,-0.667244279,0.290673045,0.979775989,2.19788897
2,0.108323747,1.90986899,0.377915462,1.1282589,-0.0438245454,1.29978758
1,-0.0558810159,-1.01375238,-0.275336814,0.629551392,1.27041099,-0.127238741
1,0.626070654,-0.549115226,-1.08251718,-0.106667162,1.20962375,0.320766151
3,2.66347134,-1.05309148,-0.931147524,-0.899981717,0.876452224,2.18619329
2,1.69515989,-1.09180666,-0.883827884,-0.643265911,0.862569102,0.914729361
1,0.915829854,0.664483129,0.307129141,-0.783908925,0.331563926,0.147054735
1,-1.07921115,-0.0733797213,0.262977119,-0.719331192,1.45327324,-0.149827326
2,-2.1681661,-0.378791833,0.451843067,-0.819595753,1.68728235,0.87401668
3,0.0927943227,3.2828267,0.446499957,0.925597242,0.177207038,2.25233087
3,-2.71225469,-1.27121003,0.642088926,-0.990859964,1.91031186,2.12310928
1,-0.955217708,0.437386928,-0.69888582,-0.494918058,2.07613679,-0.0554264315
3,2.82561307,-0.945967157,-0.609582499,-0.784450177,0.561383352,2.29280332
1,0.276021874,0.94458676,0.408670889,1.11186096,0.134607921,0.136250345
2,0.432218034,2.17825046,0.737909932,0.812413571,0.117594327,0.931876248
2,2.10335633,-0.22107854,-0.42405187,-0.318393203,0.828136044,1.49620962
2,-2.03038475,-0.174184848,-0.298834194,-1.08608892,1.87290519,1.51382178
2,-0.218837896,-2.31306861,0.451290306,1.10541443,1.49264383,1.21212994
1,0.223286139,0.552419575,0.838747128,0.530617198,0.0129783347,-0.143427221
3,2.89885409,0.209999896,0.0433333154,-0.835872403,0.671880666,2.30564566
3,0.0550797146,-3.36534152,0.10276375,1.15072452,1.06002001,2.18255686
2,0.816465483,2.02948868,0.84853477,0.857585046,0.484519419,1.35223098
2,-0.210449216,-1.71506065,0.335016424,0.896195163,1.11881235,0.78203642
3,-2.86063295,0.091428639,-0.0684165143,-0.654757049,1.81351681,2.55794408
3,1.67838025,2.87089734,0.904813965,0.805096043,0.326406911,2.35225685
1,1.19907446,0.0966959993,-0.386177858,-0.827427382,0.801784927,0.0111832917
3,1.73034579,2.71222403,0.747476313,0.495762459,0.307469445,1.95318134
2,1.34682973,-1.27836039,-1.00420083,-0.139538814,0.968672157,1.07721636
2,-0.62258689,-1.58794325,0.430888274,0.989122391,1.49176825,1.42450343
3,2.79910335,-0.0326358816,0.409373118,-0.979910612,0.218687782,1.90165782
3,3.14610477,0.401146255,0.551647822,-0.678600723,0.455121133,2.09245867
3,-1.5465943,-2.46704148,1.07255846,0.408856296,1.48396131,1.99064549
3,-3.06303009,-0.247545733,-0.252131407,-0.72397027,1.66380056,2.37876498
2,0.807626318,-1.39038742,-0.613648945,0.820987783,1.42113352,1.01368658
3,3.28674817,-0.279922708,0.22841805,-1.01557108,0.972080023,1.91963869
1,-0.51326489,-1.03910508,1.2602855,0.519728252,1.18265687,-0.225403223
1,-0.895186022,-0.839629854,0.584559612,-0.0440443717,1.63625589,0.264913559
1,-1.15956985,0.0127713445,-0.564345683,-0.968953536,1.96482797,-0.0718702731
1,0.28203969,0.821275003,0.634371684,0.812879957,0.00419957709,0.113303895
2,2.21367651,0.185144537,0.273460339,-1.19219163,0.695938326,1.64686181
1,-0.933237197,-0.493605167,0.57219775,-0.459675976,1.61837594,0.142618529
3,-3.14720401,0.107444358,-0.313168571,-1.13863327,1.78536833,2.59007813
3,2.83393959,-0.565105842,-0.419723224,-0.688499692,0.581544602,2.32421146
3,-1.93063842,2.35249228,-1.09531882,0.252001188,1.76108932,2.56805063
2,2.16758259,0.475056166,0.291633002,-1.01355706,0.593665396,1.33821017
2,-0.064698973,-1.8429435,-0.222908366,0.933304446,0.995905684,1.28865275
2,-1.12215556,-1.44625068,0.751513898,0.595835292,1.4661164,1.13041727
3,-2.04226007,2.2139796,-1.14177149,0.0880595289,2.14278536,1.96266876
2,0.279227954,-1.81373863,-0.291548874,1.07528575,0.97295633,0.986354315
2,-1.12488413,1.48378768,-1.2046841,0.134173095,2.46465807,0.995153665
1,0.433457087,-1.09919315,-0.53185145,0.326414313,0.986575659,-0.113383964
2,0.0891136608,2.36476977,0.300720539,0.753924549,-0.0534068181,0.958208305
2,0.848982306,-2.15266352,-0.89652756,0.920928451,0.788508463,0.956298733
3,0.677730516,2.783806,0.386880302,0.503491926,-0.0406609052,2.04635191
3,-1.40135927,-2.48185667,0.819406008,0.25308653,1.55790407,2.42308188
3,2.42468173,-2.39951895,-0.981499808,0.11068209,0.820473681,2.33353736
2,0.484258172,1.7072091,0.475523701,0.636466728,-0.107428432,1.23989721
2,-1.08675799,1.28725543,-1.04751615,-0.287263091,1.90408374,1.60320352
1,0.131423081,0.717462251,0.423927731,0.728352929,-0.0347585746,0.234070234
2,1.18437151,-1.49054378,-0.850737986,-0.0349143345,1.3467643,0.925563639
1,0.78698031,-0.403653662,-0.850165798,-0.317672679,0.635743788,0.116202492
2,-1.49846776,1.54399328,-0.587760957,0.349098114,2.22854374,0.68366349
1,0.605476343,0.535793511,0.58892416,-0.610638823,0.643305302,0.0707340484
2,1.47467892,1.23610763,1.13991871,-0.142544774,-0.136883033,1.12387255
2,1.29275611,-1.57503692,-0.981205929,0.437518105,1.03880479,0.82391282
3,-1.59576614,-2.74391839,1.18074332,0.414072628,1.61369035,2.34528383
3,-2.25165028,1.8911037,-1.07629751,-0.222295912,2.25860349,2.06629925
2,-1.96619196,0.571431446,-0.119433837,-1.10566823,1.91605395,0.663222947
2,-0.548612721,-1.6317401,0.721803863,0.729489637,1.0478285,1.22100533
1,-0.617890823,0.567572413,-0.904780409,0.288082758,2.47875472,-0.0641753646
3,-1.32401247,-2.41614067,1.00402288,0.0717390832,1.61178394,1.93477071
2,-1.60399905,-1.42080819,1.17895184,-0.214599966,1.37937961,0.971850902
2,1.90882093,1.11176001,0.675259407,-0.4306701,0.312996956,0.902138749
1,0.600695175,0.698485011,1.30352666,0.275529203,-0.102491002,0.0301088528
2,-2.1622906,-0.253643205,-0.0243599053,-1.1435748,1.83579379,1.13206613
2,-1.89515803,0.147455922,0.628124035,-0.931084729,2.11802035,0.953400199
3,0.932176649,2.79414122,0.562434514,0.63895084,0.330907877,2.21351257
1,-0.21175481,-0.610062608,0.51183824,1.00994378,1.31207439,0.0303633982
1,0.72497655,0.573796545,0.746902756,-0.348241263,0.169372022,0.189713284
3,-2.80481693,-0.322160463,0.211281698,-0.978687709,2.30608873,2.70846066
3,1.01287752,-2.97583619,-0.923111113,0.68169839,0.868788832,1.93902579
2,-1.88982395,-1.10913959,0.701050735,-0.474080913,1.97023442,1.07167538
1,0.110892379,1.1329944,0.347959974,0.29319863,0.154815882,-0.0226578914
1,0.512373232,-0.781001137,-0.508007106,0.988655516,1.04654661,0.0581809795
3,1.7715517,-2.35420605,-0.974622991,0.845277917,1.0471048,1.61315558
2,1.56241942,0.729504252,0.538695717,-0.378838347,0.632292129,1.06041327
2,1.4957334,1.41066956,0.856937545,0.122770404,0.299364018,0.925272753
2,-1.87489064,0.948878222,-0.665587026,-0.844091692,2.05838617,1.13877293
2,1.03632894,1.96279399,0.722943187,0.569671986,0.109651417,1.10150396
1,0.0100170873,1.25439573,0.35337211,1.22055175,-0.0656908555,0.0399414959
1,-0.207763716,-1.00735581,0.962116312,0.72004495,1.15314207,-0.196615203
3,0.892196816,2.95245982,0.625534905,1.20480068,0.043299573,2.15734446
3,2.59285515,-1.42949153,-0.65378692,-0.520471737,1.19787209,2.44259562
3,1.02037893,-2.65002627,-0.334726312,0.555022733,1.14343786,2.05639902
1,-0.0539320672,-0.977657569,0.389352752,1.4702625,1.14469856,-0.17349779
2,-1.03462739,1.70016122,-0.770077462,-0.132538302,2.36175893,1.20505874
1,-0.0328692866,-0.989866429,-0.610147341,1.14339947,1.33336485,-0.0226494646
2,-1.31841247,-1.65000713,0.968969796,0.371874505,1.8679257,1.15142537
3,2.61442193,1.42067739,1.00755608,-0.208255623,0.424817353,2.49515628
2,2.05358171,0.055897714,0.043436275,-0.858411475,0.902900189,1.34332237
1,0.779690295,-0.57484969,-0.690896644,0.0407849258,0.74439398,0.0177786039
1,1.18759539,0.521602163,0.0498990948,-0.893478078,0.529915283,0.11791419
2,1.65954677,1.79506461,0.936537308,0.483200684,0.316601734,0.67240065
3,0.887646529,-2.75425432,-0.557728872,0.585374703,1.11365214,2.55737547
2,1.41252749,-1.17301252,-0.947634125,-0.241373344,1.01163769,1.06322768
1,-1.11838475,0.104054438,-0.209467118,-1.25336318,1.72365556,0.354861555
2,2.2241838,-1.10397585,-0.881938598,-0.437431482,0.453822561,1.42467742
3,-0.122907432,-2.88387009,0.246806752,0.979811096,1.37805736,2.21179367
1,-0.803182211,0.197058022,0.060998325,-0.900735855,2.04248321,0.0624610706
2,1.1571781,-1.54624264,-0.713887604,0.534109777,1.18788404,0.909746282
2,-0.658732834,-1.82773519,0.89865983,0.727192062,1.55121603,0.920351257
1,-1.05593533,0.146337117,-0.555522349,-1.31901705,2.13968364,0.0499593377
1,-1.12847864,-0.36538583,-0.18427302,-1.04958242,1.94712562,0.205152684
2,-0.513223225,-1.69229012,0.234295903,0.874792923,1.45396342,0.975305103
2,1.19302498,-1.41586747,-0.353496438,0.493006831,1.35140732,1.35130014
2,-1.88979318,0.488563054,-0.668182778,-0.770437958,2.0658897,0.994109602
1,-0.582673349,-0.699788451,0.444643299,0.419296977,1.53901603,-0.0648053375
2,-2.290833,-1.08757863,0.657250219,-0.765712368,1.8804261,1.27345069
1,-1.04221807,-0.330748496,0.750126364,-0.711027165,1.79540388,0.028610186
2,-1.59203375,-1.05126684,1.03199557,-0.0911446694,1.64393854,1.23812376
2,-0.397567866,-2.07838303,0.508427408,0.593625116,1.61338961,1.01803529
2,1.92986697,-0.0612554983,0.341511887,-0.742005065,0.210882374,1.09622146
3,2.76690616,1.2321971,0.849095875,-0.61171928,0.52412829,2.05212088
3,1.14911725,2.45879641,0.859677356,0.552470745,0.0925980201,2.37334474
2,-0.242209591,-1.76518773,0.193749648,1.16861898,1.30657534,1.06946816
3,-0.807168485,-2.87426317,0.796639263,0.525928184,1.62849203,2.39916867
2,-0.976132282,-1.48304776,0.73203429,0.296553606,1.58403053,0.895621305
3,-2.03573684,-2.17981895,1.04267664,-0.266454481,1.60684331,2.1942226
1,0.185012055,-0.809798622,-0.43135044,0.722455241,1.46696458,0.192831545
2,-1.9763286,0.746984483,-0.691779863,-0.579687481,2.15978748,1.2516937
2,1.47175501,1.25663936,0.984315225,-0.191940641,0.267018097,0.744164142
3,2.11416551,2.29871816,1.08891457,0.559069535,0.314543253,2.2851738
3,2.62418356,-0.886164401,-0.639262936,-0.69268494,0.593479223,2.00527151
2,-1.78810877,0.801602585,-0.696872135,-0.517641431,1.84465234,0.78379389
3,0.12239745,3.13212431,0.106194248,0.954411755,0.0398409023,2.0652924
2,-1.74321593,-0.785194166,0.994375739,-0.588327658,1.7083085,0.875748865
2,-0.18841324,-2.19994331,-0.35488775,0.951685441,1.16310204,1.03992732
1,-1.23890796,0.429046303,-0.347420049,-0.834748846,2.03195437,-0.22233652
2,-1.7710395,-1.44090598,1.28902499,0.0916500807,1.14690686,1.389427
3,2.95608021,-0.0791266663,-0.00806821068,-0.877806814,0.81453191,2.35560669
2,-2.09422345,-0.0883986509,0.197826966,-0.890517645,2.21400594,1.53087033
1,1.22345858,-0.0348856246,0.774013135,-0.600734206,0.314616408,-0.0658520828
3,-3.09910731,-0.158891727,0.10536767,-0.704972435,1.31395313,2.23258748
1,0.847545162,0.302475398,0.480102308,-0.91967711,0.794680314,-0.214354867
1,0.310193514,0.734536917,0.550780098,0.953929551,0.0736388337,-0.224727251
1,0.467545822,-0.812236941,-0.380517299,0.35398587,0.987596333,0.137911902
3,1.36025738,2.68137817,0.633864638,0.283368912,-0.342360037,2.20487318
2,-1.45214229,-1.16412541,0.879885875,-0.181870203,1.49872602,0.946156452
3,0.579805327,2.94343816,0.323396445,0.983027328,0.153439661,2.16848763
1,-0.0632745263,-1.07808027,0.275138348,1.01235997,1.47147303,-0.103666566
3,1.95285074,2.16031676,0.936302375,0.108839993,0.254619638,2.44929634
2,0.321653863,1.69890225,0.444292962,0.767275523,-0.0525131825,0.876813248
1,-1.02078878,-0.43344031,0.188059738,-1.07624612,1.67233118,0.31130526
3,-3.01839753,-1.43516026,0.169956851,-0.803706873,2.00855682,2.24755343
3,-2.95385503,1.30125085,-0.657888775,-0.991490759,2.17770965,2.43130882
3,-2.68175354,-0.883899979,0.806190501,-0.393757738,1.66708787,1.91960108
3,-3.11773324,0.614540371,-0.240887095,-0.597039013,1.66293227,2.07222936
1,0.198633541,-0.703677408,-0.387465365,0.78848189,1.2401908,-0.230634302
3,3.09158624,-0.888974285,-0.319445349,-1.05685559,0.671000067,2.35495266
3,-2.28517735,-2.01762533,1.34011328,-0.0216107178,1.69691968,2.40186353
1,-0.970000335,-0.209992368,0.531581443,-0.902740595,1.78745024,-0.213343183
3,-1.61292616,2.58692444,-0.869106674,0.190597714,2.19358138,1.90479179
1,-1.14451291,0.0364340787,0.0461290714,-0.487640754,1.69884655,-0.181737969
3,1.22180233,2.71601759,0.999484898,0.338643588,-0.119457315,2.30347997
3,1.63374238,2.4418421,0.80330663,-0.0996984583,0.329315605,2.09250824
1,-0.730514898,-0.435343478,0.704948931,-0.690630604,1.63075884,0.245977563
3,-0.608743691,-2.85596488,0.673449274,0.773975144,0.836477618,2.05195489
2,-0.695750088,-1.80445983,1.18506511,0.959109917,1.5556754,1.02631948
1,-0.116366031,-0.616487259,0.917395019,0.816465117,1.60934808,-0.220222788
3,-2.25037512,-2.19657606,1.49632727,0.0898852346,1.69938819,2.34494409
3,-1.10318171,-2.96301523,0.587517835,0.808993993,0.980799094,2.30217552
3,-1.9106117,2.13057462,-0.997196281,-0.0347663557,2.16786718,1.76924418
1,-1.05936861,0.0423268665,-0.46103025,-1.46728436,2.09255446,0.103002639
1,-0.519345143,0.0717489806,-0.803324573,-0.635389753,1.63944655,0.0328557506
3,-0.438067712,-2.95540116,0.55516217,0.905050579,1.3060762,2.20694696
1,0.243817535,-1.00837809,-0.381351385,0.931959617,1.45833726,-0.303526527
2,-0.540165474,-1.90236317,0.0885403747,0.843861679,1.51312569,0.942827089
1,0.772310122,0.623856553,0.699150281,0.302861638,0.256810231,0.113457873
1,0.92421978,0.448295533,1.00026345,-0.167578441,0.493820142,-0.0857947761
2,-1.6531847,-0.593684036,0.721718564,-0.763838463,1.52937647,1.07379885
3,0.972784661,2.59069065,0.753120068,0.847011057,0.156328487,2.10584051
1,0.157047825,-1.12034207,-0.475915133,0.889508764,1.40208365,0.127475931
3,-2.11380537,-1.88275591,1.29008027,0.0975056885,1.51902612,2.58904507
2,0.923856856,1.64427341,0.941297248,0.723663415,0.174531799,0.801688306
3,-2.82182685,1.79776553,-1.13439111,-0.19367313,2.1928983,2.24378466
1,0.624855211,-0.580033116,-0.897944251,0.768510626,1.14955273,-0.394370464
2,2.19857888,-0.72808666,-0.426608232,-0.721838397,0.510190813,1.53380266
2,-2.39122106,0.443675075,-0.31266571,-0.729344178,2.04667384,1.06722197
1,-1.01489479,0.0198390757,0.310486257,-1.16010493,1.93480522,-0.141485116
3,-2.64336005,0.474218617,-0.0459212364,-0.721365718,2.05387882,2.14212779
2,-1.1819451,-1.78335812,0.762689735,0.718158859,1.48142272,1.18456855
3,-2.29109575,-2.00293658,0.926573516,-0.0790041144,1.84578293,2.15075358
2,-1.59781766,-1.40909294,0.859579773,-0.389146087,1.83466728,1.19901166
3,2.66022727,-1.39528498,-0.962002467,-0.579522656,0.761865954,2.26862481
3,-2.02384992,1.98737102,-1.14125594,-0.036916116,2.35187753,2.25054107
2,1.68017402,-1.34519388,-1.08599235,0.0841126843,0.995428157,0.894433912
1,0.908727646,0.322393528,0.544915374,-0.630336444,0.678219827,0.134655434
2,1.52419813,-1.02257282,-1.32720145,-0.172639945,1.2503106,0.625790405
2,-2.20375408,0.242198482,-0.244944582,-0.745016171,2.26879483,1.08964885
1,-0.750984283,-0.557689156,1.06179631,-0.340137301,1.6907742,-0.0866322911
2,1.58001462,1.55395054,1.18936489,0.0865346986,0.357007645,1.05375785
3,2.29674737,-1.60943025,-1.17406326,-0.569219911,1.08416976,1.99713591
3,-0.585350947,-2.68386216,0.452122537,0.698667528,1.19129028,2.19642107
2,1.31288862,-1.01934774,-1.32590682,-0.0972864898,1.43705742,1.26940605
1,-0.318875265,-0.624661332,0.927824949,0.133767539,1.42816989,0.186112497
1,-1.18056741,0.790399863,-0.982841021,0.158833134,2.27566771,0.194292815
1,0.329153832,0.933897986,0.957381388,0.484652899,0.292443083,0.12581273
2,1.1919011,1.66931413,1.01671974,0.407244371,0.154385666,1.13483249
1,-0.190733802,-0.993256573,0.0882253295,1.29819194,1.13979644,0.129455966
1,0.592053549,-0.135344086,0.00474087194,-0.782631066,0.501615702,-0.0150949886
2,1.6689876,-1.23293475,-0.884323711,0.0248177089,0.697650348,1.37641552
3,0.387278501,3.16143749,0.251060402,0.925111056,-0.0156533436,2.42063871
1,-0.874070789,0.813500454,-1.52987698,0.165434659,1.8618742,0.115078483
3,2.48839321,1.99664129,0.970467039,-0.316373474,0.0392728894,2.24685559
2,-1.80779004,0.238735158,-0.101806602,-1.1570122,1.77290842,1.34168886
1,0.231882541,0.864574606,0.36834455,0.679369438,0.0405866708,0.212324527
3,2.77747485,1.70648055,0.907370983,-0.271584742,0.540823715,2.44004376
1,-1.08564048,-0.196445101,0.478208368,-0.790788746,1.74168219,-0.29025592
1,-0.298257143,0.551869234,-0.765047142,0.137047907,1.78689751,-0.0454461333
1,0.125131121,-1.23548141,0.282374735,0.970099397,1.39196065,-0.0211971124
1,0.998555679,0.37333982,0.672312532,-1.06397432,0.527733958,-0.106276616
2,1.66759967,1.24968614,0.868767345,-0.548302589,-0.0444922788,1.1128617
1,1.29418105,0.672963342,0.585617576,-0.628450127,0.792774239,-0.210638096
3,-1.74067944,-2.27787678,0.909580173,-0.22249625,2.0191144,2.65883196
3,2.54067061,1.27169943,0.57951891,-0.707377944,0.325502045,2.20406735
1,0.601709878,-0.531112671,-0.990216705,0.303218404,0.949101688,0.00695707007
1,-0.497962646,-0.958490314,0.947930599,0.440221638,1.36547729,0.404102401
1,-0.76175816,-0.674640004,0.777106776,0.119030738,1.38161965,-0.00195197447
1,0.848547162,-0.684024948,-0.882883315,0.122549739,1.20262404,-0.20218608
2,-1.89077364,0.404216938,-0.364543861,-0.803788047,1.98167177,1.19746164
3,-1.81148892,-1.91855349,1.02410769,0.161620562,1.54377852,2.07814124
1,0.204514792,0.477494205,0.25645599,1.14780747,0.0747183763,-0.286123461
1,0.36867311,0.884788107,0.920222153,0.0408201746,0.105252806,0.167700895
2,1.04203843,1.58274379,0.843814454,0.272410992,0.536801246,1.26192722
1,0.287498881,-0.470907116,-0.99093036,0.72341182,1.20899831,-0.046311248
3,-2.73006049,0.342204944,-0.294034756,-0.897708222,1.72435842,2.08151673
1,-1.18367065,-0.360389884,0.510648228,-0.44936516,1.64780817,-0.0583830764
1,0.913954288,-0.386154637,-0.195409715,-1.34474371,1.09075641,-0.335808383
3,3.00962802,-0.497807543,-0.424884254,-0.936948089,0.633958129,2.0662211
1,0.552925152,0.546795097,1.09032533,-0.150766709,0.351615455,0.0946416037
3,-2.93388095,-1.42383065,0.745408967,-0.73529658,1.70260352,2.70811931
1,-0.85067405,-0.598510767,0.503484127,-0.42089074,2.03618792,0.209923128
2,-1.32669128,1.18381926,-0.979654985,0.107039804,1.90291667,1.1703476
"""]
if __name__ == "__main__":
    main()
