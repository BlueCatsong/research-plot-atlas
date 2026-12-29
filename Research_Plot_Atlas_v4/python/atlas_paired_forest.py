"""配对差值森林与原始变化  /  Paired changes with intervals   ·   paired_forest
同一受试对象配对相减，分组展示变化分布与均值区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_paired_forest.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  跨域配对试验   /   spectrum   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
  02  分组前后测   /   fusion   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
  03  任务干预   /   ember   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
  04  模型校准效果   /   bloom   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
  05  分层配对试验   /   fusion   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
  06  控制器切换   /   mineral   ·   第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。
参考入口  https://github.com/ACCLAB/DABEST-python  ·  https://github.com/LSYS/forestplot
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
        "name": "跨域配对试验",
        "x": "Group",
        "y": "Accuracy (%)",
        "h": ["Group", "Before", "After"],
        "palette": "spectrum",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652300,
    },
    {
        "name": "分组前后测",
        "x": "Group",
        "y": "Yield (%)",
        "h": ["Group", "Before", "After"],
        "palette": "fusion",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652301,
    },
    {
        "name": "任务干预",
        "x": "Group",
        "y": "Success rate (%)",
        "h": ["Group", "Before", "After"],
        "palette": "ember",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652302,
    },
    {
        "name": "模型校准效果",
        "x": "Group",
        "y": "Accuracy (%)",
        "h": ["Group", "Before", "After"],
        "palette": "bloom",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652303,
    },
    {
        "name": "分层配对试验",
        "x": "Group",
        "y": "Recall (%)",
        "h": ["Group", "Before", "After"],
        "palette": "fusion",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652304,
    },
    {
        "name": "控制器切换",
        "x": "Group",
        "y": "Success rate (%)",
        "h": ["Group", "Before", "After"],
        "palette": "mineral",
        "rows": 133,
        "cols": 3,
        "note": "第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。",
        "seed": 652305,
    },
]
KEY = "paired_forest"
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
    figsize=(9.2, 4.8),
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
        if D.shape[1] != 3:
            raise ValueError("Use group, before, after")
        G = np.unique(D[:, 0])
        n = len(G)
        names = condNames(o["groups"], n) if o["groups"] else [f"{h[0]} {g:g}" for g in G]
        diffs = [D[D[:, 0] == g, 2] - D[D[:, 0] == g, 1] for g in G]
        mu = np.array([v.mean() for v in diffs])
        ci = np.array([intervalWidth(v) for v in diffs])
        idx = np.argsort(-mu, kind="stable")
        b = rowPair(f, a, n, 0.125, 0.489, 0.046)
        a.set_xlim(spanPad(np.r_[np.concatenate(diffs), mu - ci, mu + ci, 0], 0.065))
        rowFrame(a, [names[j] for j in idx], n)
        a.axvline(0, color="#303d4a", ls="--", lw=1)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        for i, j in enumerate(idx, 1):
            vals = diffs[j]
            c = P[int(mu[j] < 0)]
            a.scatter(
                vals,
                i + 0.15 + swarm(vals, 0.142),
                s=16,
                fc=tint(c, 0.69),
                ec=tint(c, 0.03),
                lw=0.55,
            )
            a.errorbar(
                mu[j],
                i - 0.137,
                xerr=ci[j],
                fmt="D",
                color=tint(c, -0.24),
                capsize=3.15,
                ms=5.75,
                mfc=c,
                lw=1.7,
                mew=1.2,
            )
            centerLabel(b, 0.119, i, f"{mu[j]:+.2f}", 9.45, "center", True)
            centerLabel(b, 0.537, i, f"[{mu[j]-ci[j]:+.2f},  {mu[j]+ci[j]:+.2f}]", 9.55)
            centerLabel(b, 0.907, i, f"{len(vals)}", 9.6)
        for x0 in [0.239, 0.827]:
            b.axvline(x0, lw=0.65, color="#b9c4ce")
        panelName(a, "Paired changes and mean estimates")
        panelName(b, "Mean           95% CI             n")
        a.set_xlabel(deltaUnit(yl))
        b.set_xlabel(h[2] + " minus " + h[1])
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


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def rowPair(f, a, n, left=0.115, width=0.535, space=0.043):
    if n <= 5:
        h = f.get_figheight() * (0.78 if n >= 4 else 0.69)
        f.set_figheight(h)
    base = 0.189 if n <= 5 else 0.148
    top = 0.85 if n <= 5 else 0.885
    a.set_position([left, base, width, top - base])
    cut = left + width + space
    return f.add_axes([cut, base, 0.968 - cut, top - base])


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


def condNames(names, n, prefix="M"):
    if names:
        if len(names) != n:
            raise ValueError("Supply one label per condition or method")
        return list(names)
    return [f"{prefix}{i+1}" for i in range(n)]


def intervalWidth(D):
    n = D.shape[0]
    if n < 2:
        raise ValueError("At least two independent observations per group.")
    return tcrit(n) * D.std(axis=0, ddof=1) / np.sqrt(n)


def deltaUnit(yl):
    return "Difference (percentage points)" if "%" in yl else "Difference in " + yl


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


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
SAMPLES = ["""Group,Before,After
1,72.8734562,72.0188096
1,74.5966368,69.9030231
1,82.8232531,80.518815
1,73.400336,71.9900421
1,77.6951521,76.8708411
1,74.686693,65.9338257
1,81.2653568,84.4028845
1,74.7351805,73.5144024
1,83.4744808,82.2259134
1,78.5084,76.0481653
1,71.5413654,71.2685694
1,75.7217401,73.8380698
1,75.3856484,71.195418
1,85.0231213,79.9700575
1,76.9979199,80.6766186
1,73.9880863,71.7233677
2,74.0835127,74.0767012
2,73.6763476,76.7041039
2,76.4952891,74.2516571
2,78.9374785,78.5201569
2,76.7137742,79.7509655
2,81.7906887,81.5638529
2,80.084835,87.2377582
2,77.3738508,78.8592592
2,75.716967,77.9357329
2,77.1706589,80.3186464
2,81.1028832,85.4107772
2,72.3290699,69.3141938
2,78.1713544,78.1662856
2,76.9588297,69.7339414
2,79.3077144,80.3550146
2,76.0008736,82.4166545
2,77.6589852,79.8792243
3,82.2716262,85.2597655
3,80.8836543,82.1439181
3,75.24265,75.258364
3,70.8813724,71.573052
3,76.8257739,84.3318157
3,78.6762401,83.6042213
3,73.6308633,79.7403127
3,83.0201241,83.9369948
3,79.1575264,81.1679545
3,77.0340883,83.6450611
3,76.5313085,79.3654157
3,76.4581389,85.9023593
3,76.7781906,76.5638977
3,78.2190865,82.4547167
3,75.5885709,81.6538874
3,64.5373205,73.9976701
3,70.8948572,72.9118056
3,76.8916754,86.321583
4,80.7354097,79.4543432
4,77.2045894,70.4786747
4,75.1365725,72.9930116
4,69.4016237,67.9214528
4,68.6812846,55.5249091
4,76.4230057,77.7630631
4,70.8706131,67.7066495
4,76.2710507,79.9978651
4,76.3599874,76.8822091
4,82.8206807,75.560203
4,75.9134943,78.6075045
4,76.4862826,67.49946
4,71.2256615,62.6781023
4,81.7706345,84.0296889
4,73.7386881,73.1743266
4,72.512136,73.1915277
4,78.4716155,74.502817
4,80.8903193,79.0514241
4,75.0961174,81.9565579
5,73.1679264,83.5664561
5,72.6249253,89.3444308
5,73.1595817,77.1284386
5,79.2488879,89.709738
5,69.8016009,78.9202622
5,70.5334512,81.3115377
5,85.4177532,93.6562031
5,79.5654356,89.6748489
5,82.9360562,87.5796164
5,78.6506982,80.4048779
5,76.354623,88.4296023
5,84.3961172,91.3589104
5,76.6082486,87.1715437
5,73.388494,79.5707477
5,67.753692,72.124978
5,68.535797,72.3863928
5,69.7319088,82.1516624
5,75.945796,77.0480016
5,77.6955462,87.9416285
5,78.9217334,90.3748968
6,64.1811084,61.8732378
6,80.4633762,87.1311013
6,80.7586264,85.6524313
6,77.9259476,72.7979353
6,76.580362,70.8054412
6,77.7996519,75.4617472
6,74.6692736,76.5686839
6,74.8946188,84.3775485
6,76.3017734,83.3193658
6,80.4222591,79.0153978
6,78.5400089,74.6263778
6,73.4002445,66.7203238
6,79.2546812,80.2499838
6,72.4345865,83.9618873
6,67.1926826,72.6559511
6,77.302942,78.1832972
6,80.0996837,79.4014759
6,78.1471559,77.3928876
6,74.0033358,67.807494
6,74.9963362,79.7769752
6,75.1943377,72.4628077
7,72.0820653,76.1327223
7,81.0730375,82.7361585
7,70.465516,71.8340252
7,80.3725158,82.0060536
7,72.39913,70.8641967
7,74.3115771,79.9691424
7,76.7373483,70.2795864
7,81.7868935,71.8443486
7,75.6315121,85.9286951
7,79.6820088,79.5083538
7,77.8383002,86.0368376
7,72.7313123,66.9788084
7,76.5255192,80.6514706
7,75.8778692,84.3986858
7,79.6965388,84.9254845
7,77.8202494,82.5739903
7,72.3622804,73.5559941
7,81.3611511,93.8928699
7,71.3844621,68.7710401
7,68.0962901,76.5752742
7,71.2059218,66.6977885
7,74.7805749,76.2501545
""",
"""Group,Before,After
1,74.9480888,66.4010473
1,77.4554396,75.7237689
1,73.1815861,69.7354366
1,80.0126989,78.0811719
1,72.6425365,72.6065669
1,79.8301664,73.5450969
1,74.3288494,76.5510446
1,75.9384825,69.7836816
1,81.0243443,75.6977891
1,72.1078474,66.0203467
1,76.406673,73.3780235
1,73.7331249,70.680534
1,80.1598351,80.9945319
1,71.7113086,67.8189227
1,74.4324766,67.4313777
1,71.7132508,66.7114323
2,75.5643837,79.9629157
2,70.7445107,71.3519317
2,76.6006556,71.6988199
2,66.643423,71.0340323
2,79.9842983,78.560065
2,83.3667178,88.9940767
2,72.2441935,68.6365491
2,68.6742997,74.3411515
2,83.7175876,85.7810127
2,79.8515561,83.2858588
2,68.6377792,72.1050636
2,75.3804001,76.6361897
2,79.1610083,82.2282235
2,69.4365357,67.2180951
2,75.951388,83.9587706
2,80.618804,87.2422792
2,76.7006115,75.5571788
3,75.0718723,80.1290696
3,76.3504717,85.4993522
3,81.1951067,85.8824609
3,82.1863497,83.635932
3,74.7211297,79.3499913
3,80.5709136,87.7588635
3,75.2543875,84.6039673
3,76.6017221,80.3134061
3,70.0151947,74.5333191
3,76.1223949,78.5650886
3,76.0438219,79.2797121
3,77.786203,75.7180068
3,79.973,85.6104015
3,72.1081269,76.7161359
3,75.8431095,88.0338339
3,74.2959206,82.9216037
3,70.2107414,73.1017817
3,85.5861316,93.6295629
4,76.9098638,82.9166336
4,73.1083127,72.9119841
4,77.743631,72.7122887
4,71.2006752,65.0236315
4,72.1564044,75.0153571
4,76.4283548,71.9047678
4,78.4478801,80.6722533
4,73.8198484,68.3000889
4,76.3670686,69.6458329
4,73.2356505,71.9545463
4,78.6202133,76.0591487
4,71.3501301,66.9676089
4,76.5538888,74.6238204
4,80.9115055,78.7331842
4,79.0820338,77.1529509
4,79.7546878,79.6022329
4,78.1250383,78.4578126
4,81.1647381,80.4119076
4,70.6735475,76.2462432
5,76.5879679,81.2229203
5,71.9132236,79.1384575
5,68.6754381,77.9291967
5,84.1928456,89.1242071
5,75.2239222,79.9050767
5,76.614164,80.7808901
5,71.0043337,76.6503833
5,75.9795519,77.4443076
5,72.7368138,81.559085
5,81.3099788,91.2907695
5,73.7682153,73.7808559
5,76.7263897,90.0756177
5,75.891941,88.2547948
5,77.2636062,83.0246923
5,83.9046137,92.8020189
5,73.6746526,81.5502327
5,73.3310234,84.5084036
5,74.6151538,85.3351078
5,75.1789227,91.984712
5,78.6115029,87.0353113
6,80.9679887,87.695298
6,74.9465591,72.7347883
6,70.119114,70.9308564
6,75.5194485,85.6093459
6,75.5943154,74.2472773
6,68.2822768,70.7884356
6,74.9278702,79.5455009
6,71.0486154,75.4492423
6,75.9809185,77.1849775
6,75.1168315,83.7500602
6,67.640119,66.2907904
6,68.6193699,73.5748199
6,80.6717117,72.1909318
6,70.98055,66.3902942
6,79.5540439,84.4299906
6,79.4523506,71.0918738
6,77.8891859,73.1398585
6,86.4244651,95.1271186
6,75.7982024,75.502862
6,77.5325886,77.4275639
6,77.2975699,82.1995258
7,75.7524352,77.562082
7,75.5727083,79.1840043
7,71.3210034,80.7493265
7,77.7440365,78.7900318
7,72.5192378,80.9572756
7,76.498297,75.3133206
7,70.2408748,68.5496416
7,72.6173399,81.3728583
7,80.5480601,87.9282448
7,83.2322439,85.7692893
7,73.6010985,82.7096105
7,77.7556809,78.0528373
7,76.9030759,79.2648636
7,75.9340758,75.5672283
7,81.626864,86.7591273
7,79.3807795,80.3759738
7,70.6752244,70.929776
7,74.8949728,84.1796332
7,72.30791,76.457121
7,75.5255131,75.8180904
7,76.3843097,85.877218
7,76.2115354,81.818253
""",
"""Group,Before,After
1,78.7497466,74.2491819
1,69.4434666,67.900281
1,71.9272425,69.9315184
1,73.8410461,68.5394735
1,77.8039199,75.7991289
1,78.5939714,77.1597032
1,74.9744247,69.5853849
1,78.8693289,70.3844536
1,79.5481174,78.0910456
1,75.9851641,76.9032634
1,69.9821297,69.7968024
1,76.228907,74.0534462
1,74.0470222,73.1256495
1,73.645523,69.3809419
1,78.5332572,79.6509161
1,81.7715109,74.4878459
2,78.1528623,76.5125655
2,76.4610221,78.9102862
2,82.0666303,86.5172811
2,71.53626,69.6827558
2,78.94422,77.7939227
2,79.1567158,80.0823655
2,76.9914342,74.6497253
2,79.4904403,81.9440417
2,73.1780918,78.5987913
2,80.2171126,82.9979419
2,74.4845149,70.0825818
2,76.1364187,81.6725419
2,76.3658856,85.5909935
2,78.3830268,76.7191772
2,76.8639228,78.0121742
2,80.0126252,83.197876
2,72.6471255,73.7599143
3,75.1751321,76.702996
3,81.7887175,94.9117147
3,77.8135821,75.1512525
3,74.9013462,78.7919677
3,78.5482631,87.2153062
3,70.0504669,71.6985639
3,73.9227338,83.9180092
3,70.5399813,74.5567623
3,75.2353293,80.7504922
3,79.2955075,82.3950508
3,83.4985141,93.1612544
3,71.9310321,77.5363118
3,70.7729651,77.9505004
3,75.3747116,80.9157188
3,78.5634882,86.0736817
3,69.7488549,78.2835906
3,71.1086025,74.1249633
3,68.0626526,75.0191983
4,75.8482508,73.4857857
4,71.6708668,67.8244961
4,72.3886352,70.0272209
4,80.0136957,80.1010104
4,75.8298916,75.5349403
4,79.9129248,80.3901992
4,76.3310719,76.6136434
4,71.893232,66.9624647
4,72.649146,77.0590687
4,72.1283881,66.6813593
4,72.5199104,67.6938652
4,75.6949473,79.1803525
4,78.8773475,75.1096125
4,75.3372534,79.3481425
4,79.4089046,78.2352142
4,75.0257173,67.3564899
4,73.7528569,70.1185859
4,81.2564962,81.0858153
4,73.5557535,68.3168635
5,74.1517747,81.6277256
5,74.1042482,72.672584
5,75.7384836,82.3784251
5,69.5284455,79.9191278
5,72.2530156,75.5978693
5,69.5144165,78.4372621
5,78.9020538,88.7834861
5,77.5592238,81.315251
5,81.4808104,81.9981297
5,66.6714041,73.9464188
5,72.0197029,78.0541138
5,85.3494979,92.5274519
5,77.2824918,85.2151574
5,84.5480075,83.1976938
5,77.8785509,83.2630383
5,77.7249189,92.4962263
5,76.0128548,88.2687984
5,69.5712796,74.4885777
5,77.816242,79.099456
5,76.0163024,90.5862101
6,75.4151619,78.4463959
6,79.9112361,86.7008094
6,74.0137821,70.4257611
6,73.0542427,68.2548085
6,72.5035503,75.1839745
6,76.3303638,71.8677175
6,67.4397376,66.4874611
6,77.1253544,84.7342789
6,71.5375042,85.281574
6,73.1294504,73.8503005
6,82.501406,88.7039215
6,76.8305934,77.5722038
6,73.2135895,68.618426
6,70.5499123,75.5064417
6,75.1704255,68.0014927
6,78.5163479,84.2717092
6,77.365195,81.9424626
6,83.6925341,80.4484111
6,74.847221,79.736424
6,80.0688141,81.0076958
6,69.8269751,66.3093149
7,79.5090589,82.9744325
7,74.3898959,72.5698738
7,74.9634748,81.1472177
7,74.4004133,85.960947
7,72.1188461,84.5640284
7,72.1410809,75.4753395
7,77.5664734,73.7200907
7,70.7445621,68.0791381
7,74.8448887,80.0737298
7,81.5863837,87.8296782
7,72.3722916,77.4861133
7,74.9229696,82.0628254
7,72.9941075,65.6977437
7,79.6501063,77.9609417
7,73.6090374,78.512861
7,82.4396879,85.7637686
7,76.928629,76.6129818
7,80.473201,88.2480072
7,73.3138281,67.5265304
7,78.6725305,77.6739751
7,74.5416421,67.5364998
7,80.7605447,81.4748552
""",
"""Group,Before,After
1,72.3605348,68.5219667
1,75.8062724,70.2940128
1,87.116006,82.0524861
1,78.9397142,74.3887127
1,79.0153849,78.9699374
1,73.6272008,67.2311762
1,78.7231924,74.462772
1,72.314513,70.1888362
1,84.0534269,85.6401751
1,74.6711749,64.1475299
1,76.2705928,76.4839078
1,75.8402784,72.5733821
1,75.4143621,69.3455967
1,69.0661752,62.8007925
1,76.8939738,71.0857872
1,70.5894731,69.3887758
2,74.3987849,72.9507937
2,77.2634242,83.4726643
2,72.7384592,66.5585371
2,74.439625,77.320497
2,79.4059497,81.172956
2,71.3228195,73.6566856
2,74.6916951,75.4102379
2,80.992505,84.3342366
2,83.0604571,83.1703867
2,79.9880058,78.6555217
2,70.5353634,66.0423579
2,74.0126486,67.7500794
2,79.0855988,81.1099803
2,76.4955413,78.3099646
2,73.1059082,76.7362632
2,75.530512,77.8969945
2,69.2066636,71.383242
3,78.7260088,80.8264363
3,72.1805007,76.5976557
3,75.1645943,79.005843
3,73.3025906,83.2888265
3,74.436924,79.6928553
3,73.753469,71.8528138
3,77.9902803,86.2074921
3,76.7947733,86.3001872
3,81.1833884,82.6090632
3,75.6281073,81.8667354
3,73.5051417,76.5316059
3,77.9252895,80.0237041
3,69.5113249,76.5000754
3,80.30923,83.4078785
3,74.7976927,79.3378982
3,76.7919235,83.488359
3,80.3335736,84.7534672
3,77.4578409,85.7533639
4,66.9277468,66.4278178
4,71.9335748,68.1150619
4,75.6796394,81.5664271
4,72.1004497,73.9130493
4,75.8123995,68.1574053
4,73.8105817,75.7917296
4,80.0821198,82.428614
4,73.6444072,68.9012095
4,74.4360342,75.3793318
4,72.3052332,64.2752002
4,73.0308826,69.856744
4,82.5409713,87.8865095
4,72.9595783,69.7327547
4,74.2456645,64.0538173
4,76.3938347,77.8463301
4,79.469613,76.7231164
4,83.5267899,79.3357009
4,81.3943728,76.0842084
4,71.198558,73.3345673
5,83.8411434,93.7284179
5,72.829502,76.6640016
5,73.5637532,78.0145915
5,81.1771392,94.5402898
5,83.7909414,92.8162246
5,76.5214821,86.8984992
5,67.960354,77.6363206
5,79.4665156,85.0943899
5,74.0977274,75.0602706
5,72.0049623,78.6905354
5,82.599806,93.2213655
5,74.589971,89.5069047
5,72.4939676,67.4903256
5,73.1772278,77.5892955
5,77.7029435,78.9623607
5,71.8582736,76.5379632
5,79.6387119,90.2895964
5,70.0655862,69.3679471
5,79.166168,78.771156
5,77.6851675,87.4100996
6,78.6258223,78.7059276
6,72.9868451,78.3836435
6,74.3583077,77.3120148
6,75.4063814,70.0936304
6,82.8332786,86.5902129
6,74.0567947,89.1801549
6,82.840607,81.3240399
6,80.1331514,77.6091271
6,80.0233665,80.3735169
6,73.7939637,75.6129039
6,79.0526696,79.8885531
6,79.4242855,84.1931762
6,79.9714855,76.2335469
6,84.0498557,82.1888692
6,83.8838959,87.9638729
6,74.7380342,73.0422709
6,80.3298373,78.3340868
6,71.5519888,72.8923438
6,70.8823499,71.6191234
6,69.221387,62.9317093
6,78.6316947,74.814322
7,78.5526045,80.6425493
7,76.2961539,78.2085278
7,78.6846009,78.557431
7,78.8703461,84.6205739
7,79.5489974,76.8403808
7,76.2823733,80.7536633
7,74.3254435,79.9741156
7,72.6684164,73.0624758
7,78.6295551,88.8225737
7,80.7697614,83.5077211
7,77.9045843,76.999247
7,75.2508186,68.6873976
7,83.5333027,92.051105
7,77.3896613,79.5860537
7,70.7609522,87.3160937
7,70.2391539,76.3547565
7,75.6622321,81.7940441
7,75.5147472,79.441355
7,69.875502,74.1770443
7,78.0518893,76.8372189
7,78.4054984,83.1239843
7,69.1155599,72.5679549
""",
"""Group,Before,After
1,73.8981424,70.5706115
1,72.7898412,72.6484644
1,66.2139472,52.5928702
1,77.2964126,65.8796394
1,72.5744117,66.4039321
1,76.5689892,68.6783206
1,77.653585,74.6497291
1,75.2440127,65.8098966
1,77.6071081,69.4033796
1,78.9972638,75.9695753
1,71.8325297,74.5046847
1,76.17828,70.5643254
1,80.4503812,76.1710968
1,75.1258955,66.7279793
1,77.0144138,70.7114077
1,81.7791493,72.2825086
2,72.2134845,67.778874
2,76.5154068,75.3548306
2,80.1272448,84.2806202
2,63.5558312,67.4218127
2,73.534213,73.9362544
2,72.9814185,77.2421725
2,78.7963322,78.5044559
2,75.2727059,83.7878402
2,75.3527924,77.6138928
2,79.3749714,81.0030581
2,73.4019324,74.753889
2,77.4474371,86.4358918
2,74.6849677,77.1617187
2,68.4368341,66.3875194
2,78.9240326,84.6119078
2,76.0866827,77.0880044
2,72.2534651,67.1141368
3,78.7238579,74.4184051
3,76.3416909,80.1194305
3,72.0148794,80.4915685
3,74.7225043,85.1934651
3,77.0867505,89.1057159
3,78.8347693,82.6532888
3,66.7486444,78.8434521
3,74.1321375,76.0875045
3,77.3357766,82.4935832
3,74.5353069,72.8981725
3,74.9738493,81.31751
3,76.6267098,94.1614465
3,77.1802717,81.1572862
3,84.2985407,89.4405002
3,75.0489706,84.7733956
3,80.0842178,87.950156
3,74.6281286,84.8558526
3,77.5781087,84.6559158
4,78.180665,77.1237363
4,77.7592131,63.7897996
4,78.870286,81.4240515
4,74.723966,76.0415055
4,76.9349572,73.946894
4,72.9157083,71.471396
4,68.7895444,64.5758235
4,71.6473606,71.4588295
4,73.8308977,73.3854896
4,71.2346898,63.4307095
4,72.6168483,67.7744379
4,72.3134791,74.0162801
4,76.4947467,74.9454498
4,75.6959917,74.8991905
4,74.989496,69.4308482
4,77.1672742,68.4691019
4,73.9667069,72.6452549
4,71.2248932,67.9890996
4,76.4309463,74.1853951
5,67.7318861,74.3875875
5,74.1585085,82.8169023
5,79.6890351,86.0408901
5,77.0953929,89.716009
5,80.4373074,80.6886318
5,72.280797,78.9167633
5,72.8585917,76.4035826
5,74.5590629,82.6351462
5,75.5166836,83.5511751
5,76.8445931,81.0616823
5,73.2054536,85.4274205
5,83.7867236,96.9116963
5,76.3322404,80.966189
5,86.0869357,96.5712558
5,77.0072888,85.5896136
5,77.3127629,79.0346044
5,80.3059832,88.7977266
5,67.6608438,72.6866593
5,70.5434364,76.2133917
5,77.0627569,87.0745887
6,70.2769228,72.1207042
6,80.9374291,87.9873839
6,76.5908613,81.6907824
6,83.1830066,86.0749962
6,80.1840554,75.2378173
6,73.1537963,64.5710306
6,77.4208121,67.308408
6,79.7849091,79.2475657
6,77.1090972,79.8210829
6,78.0710052,76.0652859
6,70.9749011,60.5024932
6,69.4235946,66.7616657
6,74.670987,77.1023067
6,73.6517676,62.8640902
6,72.4439632,72.0447956
6,78.2623362,81.9133301
6,69.3780008,71.2439662
6,78.9726541,73.6183644
6,78.1878182,73.5947399
6,78.5668056,74.0077057
6,78.1558283,90.6522276
7,78.2150683,93.1020755
7,69.5824451,74.1470752
7,78.2279429,80.3834531
7,70.2946697,79.194382
7,77.8420656,86.5336982
7,68.6980195,75.9967175
7,68.0983281,75.5230852
7,80.0706805,87.7411882
7,75.7522365,68.7638783
7,78.7755144,81.7618381
7,70.9201104,76.3789358
7,84.4806798,83.0052604
7,70.7302027,65.3592878
7,78.0261883,80.4304921
7,73.3752345,74.4469975
7,79.9510748,77.8310642
7,76.2373475,81.3304716
7,82.9518449,99.4350703
7,76.9924144,73.2667516
7,82.4945543,81.7466328
7,80.44469,80.3568436
7,78.9646006,76.7844682
""",
"""Group,Before,After
1,74.5234469,69.7656768
1,74.5030937,69.9336021
1,70.4152501,69.9823842
1,72.9909996,67.1778521
1,77.6259373,78.8145335
1,76.7603834,76.5399532
1,75.9487979,72.2918984
1,71.8376755,66.9701375
1,70.9119084,68.5703451
1,76.6495278,73.926369
1,82.1298517,84.390415
1,72.7281022,70.4495465
1,79.2661589,67.5084627
1,70.218253,66.1218848
1,86.3993591,84.5947648
1,75.707535,70.7759434
2,72.0063346,75.536763
2,73.5264041,76.101818
2,77.6263829,83.4899416
2,83.8563015,84.5849872
2,78.7715148,82.2009134
2,79.7328616,74.668639
2,75.5291581,77.0600828
2,77.7349072,81.9789945
2,77.3733553,82.195881
2,75.8984244,79.7166929
2,82.398831,84.4907498
2,67.9577678,65.6788064
2,75.9083099,73.372795
2,72.8633071,73.4431235
2,74.1515055,73.8418757
2,74.2466736,78.6139748
2,79.8809355,81.6849485
3,69.0427153,82.5650955
3,76.8878302,87.7575564
3,75.4026155,78.3824704
3,71.8243558,81.9671756
3,81.7355621,87.5469529
3,73.4928466,75.6858836
3,73.7670706,77.9652244
3,74.3240328,77.4823359
3,79.0686307,81.5929624
3,79.2196772,88.7520119
3,77.1201319,86.5377051
3,81.7453217,87.0238775
3,82.0938296,87.0376682
3,68.3142563,72.5245398
3,73.5088372,89.8778388
3,82.2587386,87.8310345
3,82.6336614,90.4753161
3,80.0644187,83.4438041
4,82.0710058,86.6689803
4,73.2021874,70.878987
4,82.6093253,72.9528195
4,76.4896531,76.3512843
4,80.4810477,83.6225445
4,78.2830049,72.4879148
4,74.5566668,70.9362527
4,68.4755075,71.5051143
4,78.8065373,85.2070769
4,79.6100769,74.0428547
4,78.2236359,71.3460986
4,73.2974708,64.3898642
4,74.7749384,77.6568583
4,72.3950051,72.228733
4,76.5004882,72.8069698
4,76.4143439,72.8927526
4,78.8823412,81.1921984
4,69.878282,80.0094147
4,75.092112,66.4071793
5,71.0335885,80.5311754
5,77.9565955,85.6058682
5,77.5971947,80.9151475
5,80.3279551,87.7543226
5,83.3699335,88.2460044
5,86.3536215,80.7505965
5,76.8280167,76.2375469
5,77.8460061,84.362595
5,76.5707135,83.1466118
5,78.5002468,83.9424459
5,68.8929051,84.4112782
5,73.9962798,82.9867838
5,74.0848143,83.2548736
5,84.0720009,90.8370764
5,80.6188573,85.9762737
5,79.2782975,77.8147134
5,72.5567416,80.5702203
5,80.8572218,81.6190255
5,72.9513694,73.1143072
5,77.9678631,86.6168501
6,80.4437283,73.2890652
6,75.6529026,83.3663291
6,77.0733915,80.6069628
6,73.5083717,72.8880162
6,77.9927109,72.8759257
6,78.023907,82.2881225
6,76.5646522,82.9865884
6,78.4987079,78.0486411
6,83.3169928,72.7079735
6,77.761968,81.0003118
6,75.2783019,71.059757
6,84.1608039,77.5980532
6,74.5622281,67.4018063
6,85.3113163,87.9983078
6,74.7292379,74.1671691
6,72.7549889,75.1852221
6,79.8472727,88.7240544
6,78.8949736,75.8531328
6,76.9618665,74.4752093
6,76.0245551,73.9106405
6,77.1248444,80.4330161
7,74.8944838,79.308126
7,75.6642477,79.7434196
7,74.5973196,75.3338404
7,71.4186235,67.1570577
7,81.9323585,86.8260011
7,71.189959,79.7907284
7,69.0118341,70.77841
7,80.9146313,88.3457736
7,74.3784975,80.6760922
7,83.2579296,91.5595482
7,71.5879553,83.0153285
7,76.1348732,73.7587228
7,70.4083258,72.204334
7,73.5264158,85.7141838
7,70.1293095,69.7457587
7,77.8254612,76.3946128
7,75.9720145,78.261475
7,77.3013534,75.4354275
7,76.6181757,76.0016493
7,76.2248903,75.9046526
7,77.9248113,75.6207014
7,80.9933983,97.785886
"""]
if __name__ == "__main__":
    main()
