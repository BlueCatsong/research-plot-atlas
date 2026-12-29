"""组内配对变化与增减构成  /  Paired differences and direction counts   ·   paired_change
保留每个对象的后测减前测，按组给出均值 95% t 区间及增减、持平人数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_paired_change.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  正负变化并存   /   balance   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
  02  轻微改善   /   fusion   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
  03  同向下降   /   ember   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
  04  基线相关   /   tide   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
  05  前两组上升   /   bloom   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
  06  普遍降低   /   thermal   ·   每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。
参考入口  https://github.com/ACCLAB/DABEST-python  ·  https://github.com/mjskay/ggdist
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
        "name": "正负变化并存",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "balance",
        "rows": 180,
        "cols": 3,
        "seed": 829903539,
    },
    {
        "name": "轻微改善",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "fusion",
        "rows": 248,
        "cols": 3,
        "seed": 679346953,
    },
    {
        "name": "同向下降",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "ember",
        "rows": 192,
        "cols": 3,
        "seed": 1601778591,
    },
    {
        "name": "基线相关",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "tide",
        "rows": 160,
        "cols": 3,
        "seed": 1092462140,
    },
    {
        "name": "前两组上升",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "bloom",
        "rows": 304,
        "cols": 3,
        "seed": 907712170,
    },
    {
        "name": "普遍降低",
        "x": "Cohort",
        "y": "After - before (ms)",
        "h": ["Group", "Before", "After"],
        "note": "每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。",
        "palette": "thermal",
        "rows": 212,
        "cols": 3,
        "seed": 789825296,
    },
]
KEY = "paired_change"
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
    figsize=(9.65, 4.95),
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
        groups = np.unique(D[:, 0])
        m = len(groups)
        d = D[:, 2] - D[:, 1]
        labels = condNames(o["groups"], m, "G") if o["groups"] else [f"G{g:g}" for g in groups]
        b = rowPair(f, a, m, 0.098, 0.498, 0.048)
        samples = [d[D[:, 0] == g] for g in groups]
        mu = np.array([v.mean() for v in samples])
        err = np.array([intervalWidth(v[:, None])[0] for v in samples])
        a.set_xlim(spanPad(np.r_[0, d, mu - err, mu + err], 0.09))
        rowFrame(a, labels, m)
        b.set(xlim=(0, 100), xticks=np.arange(0, 101, 25))
        rowFrame(b, None, m, False)
        a.axvline(0, ls="--", c="#344451", lw=1)
        for j, v in enumerate(samples):
            i = j + 1
            c = P[j % len(P)]
            a.scatter(
                v,
                i + 0.10 + swarm(v, 0.20),
                s=17,
                fc=tint(c, 0.46),
                ec=tint(c, -0.1),
                lw=0.52,
                zorder=3,
            )
            a.errorbar(
                mu[j],
                i - 0.155,
                xerr=err[j],
                fmt="D",
                mfc=c,
                mec=tint(c, -0.32),
                ecolor=tint(c, -0.22),
                capsize=4.7,
                ms=6,
                lw=1.8,
                zorder=4,
            )
            base = 0
            for cnt, col in zip(
                [sum(v < 0), sum(v == 0), sum(v > 0)],
                [tint(P[1], 0.45), np.full(3, 0.8), tint(P[0], 0.46)],
            ):
                wd = cnt * 100 / len(v)
                b.barh(i, wd, height=0.58, left=base, color=col, edgecolor="white", lw=0.92)
                if wd > 9:
                    centerLabel(b, base + wd / 2, i, str(cnt), 9.55, "center", True)
                base += wd
        a.set_xlabel(yl)
        panelName(a, "Paired differences and mean 95% CI")
        panelName(b, "Decrease   /   Tie   /   Increase")
        b.set_xlabel("Share (%)    /    labels give counts", fontsize=9.4)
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
1,6.71626754,7.01592012
1,6.23900641,6.8320513
1,6.38575745,6.89360596
1,5.76181507,6.49273412
1,8.07266333,8.43747252
1,7.67242527,8.26239113
1,7.15443149,7.37101875
1,6.53736045,7.28885433
1,6.4026899,6.91819581
1,7.61822072,7.29981774
1,5.55993307,5.78481695
1,6.06437327,6.58034778
1,7.23251893,8.16983437
1,6.31668225,7.10982608
1,6.4872918,6.95409915
1,7.98277327,8.3826339
1,7.92253923,8.49538725
1,7.41864948,8.04749834
1,6.96699315,7.57680367
1,6.18641276,6.37672763
1,6.37843693,6.74600105
1,7.82397824,8.41483445
1,7.83672949,7.96325217
1,6.50006261,7.1841442
1,5.6812977,6.08225997
1,7.38517369,7.94598389
1,7.33204234,8.07856141
1,7.25698315,7.81052533
1,6.50691082,6.52139564
1,5.93860101,6.36751727
1,7.85822881,8.30302443
1,7.04168441,7.61100751
1,7.07209835,7.33825206
1,7.15977844,7.92330399
1,7.61425283,8.16921179
1,5.55296422,5.80212991
1,6.23532433,6.59967657
1,8.72665252,9.39887047
1,7.40471197,8.05959475
1,6.83712938,7.26622036
1,6.75319371,7.64895691
1,6.58437962,7.08079491
1,7.04997209,7.75468062
1,6.45952792,7.21737143
1,6.46745351,6.81974924
2,7.11412946,7.285005
2,7.40132557,7.96830877
2,7.85333698,8.84837044
2,7.09051607,7.69820595
2,6.90255817,8.20251182
2,6.67422026,7.06961335
2,6.39001488,6.68858639
2,6.06913631,6.44744035
2,8.11135091,8.88481923
2,6.31937859,6.86297786
2,8.05221143,7.24841755
2,6.40165323,6.67235439
2,6.35106146,6.8317508
2,8.05044085,8.44325641
2,6.77643259,6.57948803
2,7.09746424,7.34035567
2,6.87641672,6.63883963
2,7.53837922,7.91577456
2,7.45806612,7.93678537
2,6.49967848,7.39858457
2,5.59999872,5.73575993
2,6.58923416,6.92316251
2,6.25915535,6.98097671
2,7.78060031,8.49787768
2,6.39101775,6.79550123
2,7.37481709,7.39032361
2,8.61742512,8.81730379
2,7.26919779,7.65310304
2,9.06982066,9.74940021
2,5.65188929,6.38636146
2,7.17593057,7.68197609
2,5.65194229,6.04789257
2,7.1093903,6.97289901
2,7.21924959,7.36731812
2,7.56540888,6.77410065
2,6.86523545,6.68742591
2,6.04337339,6.60669971
2,8.39949853,8.57107004
2,5.01713717,5.88548778
2,7.39139592,7.85679197
2,6.96492067,7.56993506
2,5.87980626,6.76624146
2,7.87840798,7.73577127
2,7.7134389,8.49332279
2,7.63505451,8.26354804
3,7.80268783,7.3916946
3,8.30482374,8.01688365
3,6.43991208,6.9955723
3,7.47770664,8.31587675
3,5.99114951,6.02087252
3,7.49684597,7.70661285
3,7.51030206,8.04374112
3,5.92521257,6.65352083
3,6.00276022,5.91463046
3,7.50412612,7.58642422
3,7.46477027,7.38212313
3,7.18764213,6.83294313
3,8.50447179,8.70917713
3,5.49731809,5.4474501
3,7.13308868,7.38642139
3,5.79243393,6.26337875
3,6.69546911,5.96079361
3,6.83073151,6.92533953
3,6.53383608,6.60038023
3,6.3935776,7.21522636
3,7.31279432,7.32792601
3,7.09235419,7.75404154
3,6.36468705,7.1420935
3,5.76802638,5.30632066
3,7.82062891,7.99298452
3,7.00017836,7.11558264
3,7.45478663,7.91993143
3,6.34611999,5.77042548
3,7.25767236,7.33814561
3,6.55874406,7.64303142
3,8.1395322,7.9292576
3,6.94230944,6.72216943
3,5.36144341,4.71744259
3,6.91409319,6.83199882
3,5.47684775,5.69954219
3,7.07473396,7.99130554
3,6.43655523,5.56829416
3,7.79207535,7.96799277
3,7.50335333,7.47968453
3,5.68608873,6.10332719
3,6.4739911,6.47784974
3,5.92411921,5.9830274
3,5.49137982,5.51795884
3,5.75355511,5.81361563
3,6.33306643,6.78908195
4,7.49021254,7.66362473
4,6.95626602,7.15324159
4,6.7326688,6.10287112
4,5.34997787,6.0513436
4,8.27106775,7.8147639
4,6.95071735,7.68742743
4,7.43675335,7.58676285
4,6.74800558,6.34173055
4,6.9971786,7.06436647
4,6.04469105,6.10391137
4,7.22693715,7.37589643
4,6.5021633,6.65648689
4,5.90659848,5.3518776
4,6.52849584,7.01705286
4,6.76847123,5.66383679
4,8.66549977,8.28317635
4,7.01512961,6.86020938
4,5.84214743,5.13085186
4,6.9334246,6.0148063
4,6.1648544,6.10895282
4,7.1610197,7.77716951
4,6.43789314,6.29332668
4,7.74462501,7.21052882
4,6.92127392,6.76519522
4,6.12439126,6.04669697
4,8.46559204,8.06230889
4,7.36415024,7.50876716
4,7.32133175,7.5472132
4,7.26789923,7.95524348
4,7.22013284,7.76933143
4,6.76020706,6.50808978
4,6.62116444,6.33007214
4,6.97014667,7.45844541
4,6.91038985,5.35039256
4,5.16341559,5.07140643
4,6.44165196,5.67001368
4,9.06106718,9.09491437
4,6.34711956,5.93610521
4,6.15554707,6.36270186
4,6.59917118,6.23142887
4,7.68111187,6.61749991
4,8.76642968,7.8436697
4,7.88558963,7.2169021
4,7.15144234,7.17073625
4,6.1984556,7.37506965
""",
"""Group,Before,After
1,6.85226486,6.66219632
1,6.63032543,6.48975095
1,7.91364002,8.13722391
1,8.33882739,8.36736793
1,7.38887553,7.42081244
1,6.65327783,6.84005001
1,6.29344116,6.35064512
1,6.25699584,6.20886924
1,6.70104763,7.09966108
1,6.37031371,6.52113962
1,6.79085802,7.26220011
1,8.44824887,8.57382173
1,7.55376802,7.59898666
1,6.58074782,6.79185839
1,5.45674466,5.7813031
1,6.87320969,7.11416855
1,6.9833974,7.11768799
1,7.84929376,7.98754297
1,6.84564071,7.28743618
1,5.86587077,6.14982522
1,8.00813349,7.84494633
1,7.58677289,7.92523828
1,6.66698567,6.8546773
1,7.70490203,7.66341703
1,5.67323679,5.84158848
1,6.83829423,7.34153943
1,7.02948944,7.16586171
1,7.5336621,7.94648588
1,5.99128431,5.91752662
1,6.22321917,6.6620334
1,6.58875045,6.72859335
1,6.20814708,6.14352296
1,7.59119141,8.04777186
1,7.37087219,7.53141679
1,5.38118174,5.31941563
1,7.61719637,7.94826184
1,5.99486956,6.50097921
1,7.31178053,7.27498154
1,7.40163934,7.75699202
1,5.92095753,6.31371142
1,7.02866635,7.28026812
1,8.40344978,8.74733811
1,5.84043495,6.05546187
1,6.03082484,5.98103789
1,7.63738051,7.91049397
1,5.89988124,6.33005177
1,7.75494982,7.90123448
1,5.6358291,6.32363579
1,6.44059378,7.0594677
1,7.60244667,7.70566555
1,8.29887713,7.70451888
1,4.43986403,4.51071855
1,6.20068549,6.69894966
1,7.44185771,7.73925323
1,6.66441734,6.82807296
1,7.1366658,7.4632837
1,8.0827487,8.10591423
1,7.36128437,7.67965125
1,7.51309486,7.33219116
1,6.26113613,6.48942973
1,6.10835681,6.56067717
1,5.87139617,5.82237127
2,6.96440395,6.76467831
2,6.0506732,5.88771603
2,8.16541084,8.3041473
2,7.52627578,7.72609893
2,7.4965755,8.16100749
2,7.42087103,7.48124256
2,6.58454361,6.82078063
2,7.42466656,7.40188746
2,7.45423087,7.27178466
2,6.64866771,6.81914723
2,7.08168008,7.34722199
2,5.679148,5.81077574
2,4.92222036,5.5954008
2,7.76405787,7.52807493
2,8.11013945,7.61573804
2,6.00417623,5.81980825
2,5.334852,5.47048036
2,7.42016345,7.97946774
2,6.38932378,6.44799337
2,7.34528729,7.10292413
2,7.20303927,7.18480072
2,5.70097553,6.03349572
2,6.96193363,7.12801519
2,7.32069201,7.33250404
2,7.15740447,7.24211441
2,7.4925043,7.5658545
2,6.99202793,7.24708496
2,6.80440623,7.35019897
2,6.98843909,6.50480353
2,5.84350379,5.47286233
2,6.20684885,6.6140511
2,8.0261445,7.75454062
2,7.17918599,7.5683934
2,7.07818852,7.3739893
2,6.25321973,6.50834879
2,6.81296192,6.97185589
2,6.87074621,6.35200408
2,7.43327635,7.44679884
2,6.80453991,6.90139556
2,8.49669592,8.62067206
2,5.78501088,6.01700602
2,5.56285116,5.62186338
2,7.23631848,7.28633461
2,7.03724174,6.93764117
2,7.03121972,6.8074837
2,7.53480071,8.04193837
2,6.6340774,6.0932244
2,6.44419464,6.8053553
2,7.33414174,7.26351882
2,8.40424742,8.90487256
2,5.53396709,5.67085182
2,6.27564079,6.37544923
2,7.36835218,6.95261143
2,7.53272834,8.07512166
2,7.39994503,7.41231643
2,6.91620063,6.82550574
2,6.85580308,7.01159624
2,8.47679095,8.68357325
2,5.41362433,5.90412309
2,6.89047675,6.80386595
2,6.87358063,6.80546586
2,9.65760041,9.97331512
3,6.89551328,6.42359979
3,6.87714027,6.07075418
3,5.86395773,5.41740027
3,8.74304336,8.5609483
3,6.73325099,6.51775879
3,6.80759912,7.13930194
3,6.62298877,6.50250805
3,8.61728525,8.65669654
3,7.59029308,7.45695206
3,5.47111933,4.34847792
3,6.34793401,5.53370013
3,7.14853982,7.04980704
3,8.0387628,8.07825809
3,6.80543599,6.35949947
3,6.96770855,6.93228374
3,6.45786757,6.43234094
3,6.9468198,6.77144328
3,7.51719965,7.36514638
3,8.51353319,8.52332105
3,8.4776233,8.43940737
3,7.51424062,7.30516556
3,6.57318698,6.681939
3,5.50011087,5.13076928
3,6.77113743,5.97129997
3,5.84729462,5.21026299
3,7.01898783,6.591509
3,7.5598021,6.91276846
3,7.34189363,7.24131887
3,7.81976772,7.55971665
3,6.55015237,6.11999762
3,7.50556525,7.21739989
3,7.81456137,7.836733
3,6.60068811,6.60601186
3,7.31876721,7.21742829
3,6.60812594,5.74374337
3,6.89656749,5.98834714
3,5.72500338,5.56307049
3,5.98454046,6.84575245
3,7.30366538,7.26654603
3,7.17286754,6.16352582
3,5.77079934,4.28998322
3,6.1156739,5.63022143
3,7.40747399,7.4581618
3,6.74417924,6.5438028
3,5.75782475,5.5867995
3,8.79073571,8.43185295
3,6.96213045,6.34966956
3,6.50416096,6.04701433
3,6.33205163,5.91293408
3,6.38034688,5.92877239
3,6.28505887,5.88654858
3,6.65988425,6.75602236
3,6.89772233,6.52359441
3,6.84742037,6.62117694
3,6.20792089,6.04889202
3,7.67406676,7.39554342
3,8.52525659,8.32930662
3,7.55378006,7.82220374
3,7.7479403,6.80833631
3,6.72138508,6.63319846
3,6.04336058,5.75101457
3,8.21904029,8.08867703
4,6.83565097,5.56449767
4,7.70874884,7.95794536
4,6.3435053,6.01230376
4,7.67966155,7.10541425
4,7.5226842,7.13284183
4,5.67793659,5.95376157
4,5.77741686,5.52274783
4,5.8307706,5.28895656
4,5.94763228,5.83010651
4,7.76419486,7.71032987
4,6.97095863,7.21569824
4,6.91647654,6.83752602
4,7.22670967,6.73060247
4,7.86683219,7.19841923
4,7.25544718,6.42807383
4,6.53360304,5.6548676
4,7.33042892,6.87244828
4,6.47473814,6.02210355
4,6.66859686,6.34979592
4,5.60288842,6.12292914
4,7.63119572,7.54761929
4,6.99776242,6.99668444
4,7.17150744,6.9591835
4,8.35227009,7.40439006
4,7.61484902,7.98507054
4,6.79519795,5.79361019
4,6.41067356,5.7702683
4,6.6741585,7.11089397
4,6.63677063,6.50217481
4,5.7419549,4.58812127
4,7.44596929,7.73686581
4,7.68925374,6.42224016
4,7.56935153,7.1153163
4,7.49887672,7.24509021
4,6.54039889,5.67024816
4,7.42692283,7.48288535
4,8.10639725,7.45039866
4,6.31673117,6.96228836
4,6.00953291,5.71118741
4,6.24759793,4.71018415
4,6.97474354,6.52246548
4,5.8292543,5.06137869
4,6.8219107,7.26765963
4,6.94845911,6.22131636
4,7.11242647,7.04534887
4,8.4931451,8.1522676
4,6.35634872,5.96120548
4,6.58378648,6.01521572
4,6.34115509,5.42472532
4,6.62370891,6.01309116
4,6.72491438,6.58218454
4,6.72823003,6.83005471
4,7.44069717,7.02350594
4,5.72831864,5.47457377
4,8.21244791,8.52065933
4,7.56102563,7.18110263
4,7.49306824,7.01367816
4,6.37078562,6.00686416
4,5.85773598,4.79673659
4,6.84505111,6.62129271
4,7.28187098,6.55393123
4,7.05245451,7.45306806
""",
"""Group,Before,After
1,6.16933963,5.84217988
1,7.95404081,7.39049101
1,6.49147228,6.00869503
1,5.49857297,5.02801584
1,6.69723763,6.17118174
1,7.85635025,7.48196487
1,6.91547395,6.72481727
1,7.27706718,6.95981391
1,5.53253535,4.83109516
1,7.35103904,6.65635243
1,6.99440189,6.62147203
1,6.41293261,5.65955588
1,6.66752647,6.23879787
1,7.18024297,6.3155683
1,7.93890707,7.78951659
1,5.05244292,4.62396779
1,7.1444792,6.77770599
1,7.0608731,7.06332617
1,6.71184169,6.60767577
1,6.71180641,6.10629509
1,7.23034404,6.60054079
1,8.31244899,7.82241915
1,7.42203503,7.00264828
1,7.4948442,7.28123334
1,7.19913401,6.41894401
1,6.14788405,5.40366965
1,6.96097256,6.20126287
1,6.31460893,6.02455176
1,6.71089032,6.59083505
1,8.27857766,8.03336375
1,7.19296244,6.60556632
1,5.21771354,5.0222976
1,7.75933181,7.06633684
1,6.82672578,6.44236421
1,7.61160055,6.96441443
1,9.10033468,8.91916839
1,5.92040579,5.66184631
1,7.68962644,7.34961186
1,5.97119909,5.64675518
1,7.55529544,6.87072495
1,5.82564447,5.72330219
1,7.187609,7.11725933
1,7.75642038,7.65909896
1,6.80526013,6.61947065
1,6.78994287,6.45342459
1,6.65699851,6.41009353
1,5.70280314,5.25729522
1,8.22988977,7.77113837
2,7.64376838,6.40976036
2,7.74132774,6.82146582
2,6.13797675,5.50685447
2,8.00980464,7.52392294
2,7.75903683,7.14040449
2,6.68771519,6.26398821
2,6.61712806,6.24568712
2,4.46961324,4.52842366
2,5.32854652,5.18779681
2,7.09850772,6.58438319
2,5.90546978,5.2676799
2,6.40432126,6.01254515
2,7.59253414,7.47902032
2,7.19991168,7.19278324
2,6.58564861,6.24568919
2,6.78064291,6.04276753
2,7.29742623,7.24814434
2,7.96552599,7.56070065
2,7.824055,7.29778582
2,6.69117609,6.62629848
2,8.32522165,6.96820721
2,6.71454776,6.58796979
2,7.33094856,7.0123944
2,8.21337459,7.23917832
2,8.22502651,7.46425893
2,6.1592364,5.36380478
2,7.55649152,7.45012672
2,5.59379602,4.79311038
2,6.96395636,6.32121092
2,7.00105617,6.53146666
2,6.97724498,6.29039297
2,7.9244683,7.50118945
2,6.56571704,6.34853828
2,7.46333237,7.00400438
2,7.06326344,6.70602596
2,6.66540499,5.93903954
2,7.64662596,6.64400253
2,8.37388108,7.90053832
2,7.36862115,6.33916312
2,6.53175576,5.98995456
2,6.31503672,5.82281241
2,8.12268861,7.67350655
2,6.40282293,5.6580661
2,7.38230255,6.6475182
2,6.35452497,5.64872815
2,6.93190526,6.68406591
2,6.85338023,6.25164612
2,5.8537799,4.82348411
3,5.85275527,4.07079794
3,6.88503237,6.38864725
3,7.31353348,6.29013644
3,6.41975743,5.64132871
3,6.99776572,6.06430394
3,9.20740606,8.32774958
3,7.18025944,5.54089983
3,6.86881237,6.10622958
3,7.17977717,6.19416191
3,6.95541126,6.58192249
3,7.38482924,7.26336211
3,7.96423558,6.84917914
3,7.59175559,7.24280418
3,7.33931503,6.34049528
3,6.99362714,6.37236132
3,6.26799988,5.15037817
3,6.90778575,6.3031972
3,7.14863833,5.69628806
3,7.82226068,7.63168852
3,7.2267088,6.33076498
3,6.21995881,5.34328092
3,7.28342212,6.22438564
3,8.15695561,7.19893114
3,6.79117629,5.54484605
3,7.82656932,7.189591
3,6.87030517,5.86291956
3,4.98549236,4.86460976
3,8.28685914,7.46868046
3,7.01306428,5.92332695
3,6.08200495,5.84640205
3,7.46601923,7.02035976
3,7.49711154,6.94303945
3,7.92410505,7.18310528
3,5.8642595,4.61337214
3,7.23775618,6.11358536
3,6.81457656,5.73138107
3,7.57948737,6.8406756
3,6.11992596,5.44865934
3,6.50184589,5.68437028
3,7.33475711,6.21563554
3,6.96118898,6.5689859
3,6.08322274,5.93888193
3,7.58660763,6.84853984
3,7.21403346,6.38111927
3,6.01209103,5.64926457
3,5.96872814,5.10562575
3,7.10862839,6.33032255
3,6.96210289,5.47208515
4,6.77787397,6.24185595
4,6.23505313,6.75957137
4,6.82763438,6.55960354
4,8.30718535,6.61865726
4,5.81604727,5.10509598
4,7.06763577,6.1302379
4,6.72824016,6.36040642
4,7.27015638,5.71058704
4,6.90393682,4.81734309
4,6.8291587,5.70211657
4,6.65182138,6.34732592
4,6.42394542,4.93853828
4,6.81042108,6.17069513
4,5.93676397,4.54507844
4,7.27960844,5.85106586
4,6.15255583,4.82824277
4,6.34480982,6.17934657
4,6.44681264,4.99699478
4,6.59458907,5.27721022
4,7.17016088,4.72905308
4,7.66575761,6.90463289
4,7.84566899,6.07771738
4,7.32453338,7.23370219
4,7.70767544,6.65475628
4,5.21872679,3.00746818
4,5.93424095,5.20072828
4,6.88361568,6.09647954
4,7.56018738,6.12760254
4,6.90459926,5.76018319
4,7.26436617,5.70054434
4,6.67624792,5.42376931
4,8.06258612,7.79806205
4,7.31967997,6.47509325
4,8.25208107,6.90425033
4,6.72176633,5.78351889
4,7.87948778,7.55780302
4,8.36374759,7.70398329
4,7.27547143,6.44461218
4,6.95483262,5.77817905
4,6.05852732,5.56825681
4,6.23836469,5.30669791
4,6.19458147,4.44665398
4,5.69393641,4.90637982
4,7.43730992,6.63325089
4,8.06272902,6.27732092
4,6.1990879,5.34075566
4,5.46193357,5.25066498
4,7.19932414,5.96497924
""",
"""Group,Before,After
1,6.94083999,7.58757719
1,7.40248516,7.77865789
1,6.98646582,7.3689033
1,7.8123459,8.54872506
1,6.05932243,5.90476474
1,5.42356066,5.06440778
1,7.59873716,8.00210589
1,6.83599131,7.21765254
1,7.73164972,7.69549223
1,6.6691611,6.71701737
1,6.32596871,6.3187774
1,6.6935793,6.86655572
1,7.62130655,8.34338321
1,6.46888727,6.49788454
1,6.22857991,6.55350153
1,7.4063033,7.88442532
1,5.90587788,5.73132842
1,7.94855834,8.3229734
1,7.64911597,8.34522956
1,6.00213558,5.50716067
1,6.82462657,6.85098073
1,6.78761568,6.7781256
1,7.05481178,6.75759567
1,7.53633873,7.89710053
1,7.97157953,8.50074556
1,6.07295002,5.32922019
1,6.34005677,5.68181489
1,5.83781873,5.60843458
1,7.53134699,7.972333
1,6.97116098,6.95076657
1,6.51504847,6.66036565
1,4.99224235,4.26142433
1,7.54864638,7.87288084
1,6.60230552,6.34655155
1,6.51807911,6.59582235
1,8.4392004,8.98967888
1,6.53044988,6.54216773
1,8.18926895,8.75244768
1,7.43927466,7.43899489
1,6.71124797,6.67132754
2,7.11571434,5.89614195
2,8.82394813,9.38743915
2,7.35334364,7.35786266
2,6.87853482,6.64263104
2,5.64106599,5.1691193
2,6.03586939,5.88092286
2,7.03683107,6.66957714
2,7.42856616,7.4111456
2,7.48463574,7.31812377
2,8.08048854,7.74304762
2,7.52255416,7.92127201
2,7.14359162,7.56393748
2,7.38367915,7.38552019
2,5.92036605,5.49618133
2,6.80948711,6.48506498
2,7.05245882,7.02543206
2,6.52847499,6.33876965
2,7.92634799,8.19081415
2,7.90134656,8.74177445
2,7.60349098,7.59800773
2,7.91003194,7.78457197
2,7.84539585,7.62082699
2,8.65921151,9.30442329
2,8.28017734,8.47660714
2,7.00590315,6.56341129
2,7.07552468,6.9392467
2,7.73835242,7.67741935
2,6.64581056,6.26806331
2,7.35270049,7.91590923
2,8.26633807,8.69880046
2,6.39749525,5.95447021
2,8.1141896,8.64916508
2,7.27265854,6.92414602
2,7.55542686,7.29628604
2,7.44498959,7.82145218
2,5.79468674,4.97531428
2,6.4431189,5.84931886
2,7.11919191,7.19110055
2,6.75737317,5.98864898
2,6.31689564,6.02843819
3,6.48625579,5.69441617
3,7.82260398,7.77385407
3,6.74808513,6.45581307
3,6.54494364,6.0077039
3,7.94653063,7.87205805
3,7.93219696,7.64156427
3,6.97893442,7.29483391
3,6.94120929,6.46162518
3,6.46561795,6.60601955
3,5.6883283,5.07042265
3,7.5411145,6.73585109
3,6.2658072,4.4765792
3,8.55302746,9.26397899
3,6.52900633,6.12648391
3,7.17698593,7.50376772
3,5.89776809,5.00991361
3,6.78862133,5.64313809
3,6.45711044,5.53510111
3,7.02078001,6.92078163
3,7.16593564,7.72974358
3,7.3639667,6.97530086
3,6.53449204,5.8271438
3,6.93692475,6.56576267
3,7.22225601,7.16740121
3,7.02211957,6.21054841
3,7.3568816,8.17018777
3,7.38185855,6.73783896
3,6.82341161,6.31326567
3,6.90639932,7.70651131
3,6.68877107,6.98015688
3,5.97035715,5.46419583
3,6.15110885,6.14290229
3,6.47416371,6.04762362
3,8.92898178,10.2284192
3,6.00552038,5.45680426
3,6.39818322,5.58348069
3,5.27277363,3.96823349
3,6.59184347,5.96119249
3,7.76922971,7.86788555
3,6.48298402,7.0999508
4,6.87572925,7.33292029
4,6.42833242,5.7764158
4,7.40131371,6.5442481
4,6.36453929,5.1746063
4,8.31953932,8.43020608
4,5.52731147,4.608135
4,5.73512721,4.89645946
4,7.195786,7.45190272
4,7.6625979,7.31440668
4,6.11797361,5.13744908
4,6.68605765,5.47909904
4,6.45408742,5.44762344
4,6.99164649,5.98791108
4,8.46431689,9.01522078
4,6.2032149,5.76015297
4,5.60063014,5.3447058
4,5.47846866,4.03400484
4,5.71566763,4.60978911
4,7.68509843,6.74352108
4,7.20163208,6.41492017
4,7.11031387,5.70880465
4,8.14623566,7.54360971
4,6.81565621,6.05241873
4,5.9037308,4.78207267
4,6.95039126,5.98467755
4,7.56843057,7.18915495
4,6.2839688,5.57265084
4,8.80372489,8.4909789
4,8.51736307,9.06406675
4,6.97625727,7.26267799
4,6.22976138,5.57436089
4,7.75405587,7.34824746
4,7.36913138,7.343153
4,6.95246588,6.02022678
4,6.80033492,6.84924203
4,7.9641306,7.83939586
4,7.70294783,7.92541233
4,7.1218648,6.16521699
4,6.96940824,5.56948049
4,8.14861791,8.2942322
""",
"""Group,Before,After
1,7.18601184,7.53884448
1,5.65511614,6.00212368
1,6.88015603,7.05756804
1,6.87911569,7.390002
1,6.33493357,6.74028325
1,6.67252585,7.03871261
1,6.52304879,6.6672245
1,7.73907661,7.72845881
1,5.69073943,6.26007846
1,6.97380215,7.14758093
1,6.85134476,7.37305076
1,6.84675999,7.42278187
1,7.81858636,7.95189813
1,6.77595747,7.14909713
1,6.2783335,7.02089695
1,7.00738391,7.49125955
1,7.39547784,8.05412022
1,8.449391,8.49504944
1,6.67465309,6.80402376
1,6.91075998,7.13443583
1,6.05462104,6.45008863
1,6.78322937,6.71680046
1,7.42341594,7.99624188
1,6.73915896,7.06321818
1,8.99960964,8.8441957
1,7.26454745,7.33456505
1,7.25226949,7.75425314
1,6.2501663,6.44192889
1,6.33715581,6.72047568
1,8.12448156,8.89258151
1,8.67940789,8.96017849
1,6.46094905,7.02616263
1,7.59235671,7.82965954
1,7.05435105,7.50166079
1,8.09116303,8.51318273
1,5.86374299,5.78924183
1,5.53388425,5.96911053
1,5.56536572,5.41734696
1,6.56706403,7.12836989
1,6.21962503,6.6271918
1,7.66454137,8.17215775
1,6.57720118,6.70404588
1,7.08951072,7.44728482
1,4.99326303,5.09250887
1,5.39968536,5.46722513
1,6.627475,6.98410129
1,7.21247156,7.84677346
1,7.31718867,7.28950471
1,7.00201408,7.55993635
1,7.29826313,7.86359748
1,8.55991443,9.0004628
1,6.79829943,6.79141871
1,6.39207387,6.98493614
1,6.43155818,6.46383916
1,6.6251723,7.21813255
1,6.82523188,7.09878294
1,7.58864031,7.67391569
1,6.75722517,7.4659133
1,5.95929378,6.10498857
1,6.29622631,6.69942154
1,6.76034633,7.1928349
1,7.79426005,8.12650917
1,6.81025656,7.40130569
1,7.15531794,7.62596371
1,7.442646,7.90198146
1,7.40684872,7.55163036
1,7.33537135,7.19620985
1,7.12080233,7.27438049
1,5.17862076,5.51956009
1,7.66650372,7.8082631
1,6.78871195,7.0737426
1,5.41031732,5.40171827
1,6.97182386,7.6364527
1,6.91833704,7.16196817
1,5.56819081,6.19451683
1,6.73927453,7.14250565
2,7.32900472,7.32060443
2,6.29109221,6.27643755
2,6.62866549,6.76598633
2,7.34914034,7.329738
2,7.80262774,8.59774503
2,7.10153161,7.88979287
2,5.33580059,5.18886598
2,6.86002993,7.43423084
2,7.70776937,7.80843667
2,5.04455857,4.85955973
2,6.9303892,6.78142304
2,6.28001404,6.19690864
2,5.93544618,5.67443969
2,7.04844405,7.03563043
2,7.38565541,7.15989417
2,7.79496922,7.66453065
2,7.41069138,8.07147644
2,6.27480235,6.55358761
2,7.29139222,7.57497427
2,5.69554545,5.96505811
2,7.84183196,8.90163376
2,6.76288044,6.93548176
2,7.19869116,7.73623775
2,7.55547351,6.74488956
2,6.80487255,6.99790052
2,7.01420925,7.05926271
2,7.67447319,8.02330146
2,7.2493399,7.39820253
2,8.10189924,7.7533665
2,6.46000174,6.65991479
2,6.87955396,7.2088559
2,6.88004051,7.01524046
2,6.49570251,6.57943223
2,5.7399949,6.27893775
2,8.44086417,7.96694884
2,8.18258754,8.38735961
2,8.11199126,8.36008703
2,7.10098356,7.32505738
2,7.77984482,7.88203033
2,6.4451172,6.80361268
2,6.56035833,6.35529544
2,7.18049804,7.57860761
2,7.03482594,8.0524607
2,6.44365935,5.99206454
2,7.92065883,8.13958661
2,6.28561321,6.33335789
2,7.53562115,7.95285841
2,6.2614069,6.21993234
2,5.60316219,6.23697038
2,6.84015224,6.97532729
2,5.76844057,6.23089621
2,5.79817927,5.41783819
2,7.37901438,7.13395133
2,8.42045163,8.1287436
2,8.19897111,8.06425515
2,7.02915421,6.59460862
2,7.28467384,7.35652844
2,7.51825842,7.98573905
2,6.44923296,6.48377671
2,6.16330198,6.49731577
2,6.01870268,5.99884671
2,6.80195681,7.01345505
2,7.89184022,8.33549113
2,7.85895815,7.88872558
2,8.48618352,8.42620364
2,8.18853365,8.10694837
2,5.15691562,4.82603262
2,6.75141216,7.24832684
2,5.85461075,5.85818954
2,7.26631322,7.33867437
2,7.25644004,7.01507953
2,9.10126601,9.13249043
2,5.62385112,5.16114424
2,7.35208736,6.64066901
2,8.04186539,8.00640412
2,7.47391252,7.92752583
3,8.30886251,7.6179539
3,7.95104248,7.64868805
3,7.83883575,7.41196656
3,7.57808227,6.85139577
3,5.98694264,6.90111451
3,6.33098686,6.82899488
3,8.15373387,8.26235399
3,8.84597977,8.84402175
3,7.23695732,7.67524262
3,5.58339274,5.14377583
3,7.06811944,7.14571996
3,7.96819183,8.12625182
3,7.15522481,7.5419609
3,4.91856066,4.56717732
3,7.57883903,6.49136068
3,7.98354388,8.30984263
3,6.92517586,6.69552892
3,6.36785782,6.11449569
3,7.60412666,7.8073661
3,7.35880516,7.88127479
3,6.98022367,6.0652703
3,5.6599087,5.69427287
3,4.83681385,4.79658615
3,6.95921255,6.70361438
3,6.73902261,6.78590465
3,7.11849822,7.1731876
3,7.12016708,7.27097433
3,8.54513503,8.1942757
3,8.02248505,7.8763748
3,6.34018594,5.99491185
3,7.34510126,7.05341269
3,7.72221144,8.0253255
3,7.80893614,7.95089581
3,6.7893885,5.96947625
3,7.6262886,8.00214016
3,6.74001555,5.8670522
3,6.46969417,7.13515902
3,6.77616576,7.07282413
3,4.92784658,4.41446262
3,7.28136466,7.21577806
3,7.06295783,7.02171359
3,6.33131564,4.78782095
3,7.65019589,6.2966808
3,6.71703039,6.80154107
3,8.12028232,8.39963286
3,7.80926247,8.13546763
3,6.64154576,6.73413072
3,7.43219241,8.07243344
3,6.89168805,6.56640694
3,7.17900727,7.57799742
3,5.65070763,5.75680533
3,6.34803966,6.53576291
3,7.31962681,8.04686162
3,6.96392554,6.43959195
3,6.18227054,7.14646822
3,7.13712017,7.11629422
3,7.29616698,6.76189193
3,6.250788,6.21173876
3,8.46693055,8.42098945
3,6.49390988,7.00623812
3,5.29941617,4.75315534
3,9.16403759,9.0673271
3,8.37284258,8.32640079
3,5.4876723,5.92577898
3,7.81163893,7.02806406
3,5.39775114,5.60125909
3,6.94953214,7.73935117
3,8.14178063,8.08542579
3,6.91918824,6.98979711
3,8.13709984,7.16422273
3,6.38261204,5.75926197
3,6.56298778,5.39277418
3,7.44012927,7.93409959
3,7.10704181,6.84700769
3,7.14087504,6.72161158
3,7.15305825,6.6726043
4,5.84638962,6.54189584
4,6.29913026,6.23059423
4,6.41433852,5.96842603
4,6.39612718,6.05899006
4,8.27197238,7.88176841
4,6.61881526,5.27520603
4,7.10803928,6.1551217
4,6.50993716,6.5950573
4,6.18465044,5.59779206
4,6.84551561,6.41602383
4,5.90697208,5.83558947
4,7.48063326,7.98153209
4,6.86066732,6.61726691
4,6.8999006,6.79291779
4,7.50710524,7.22918026
4,6.62457877,5.8235542
4,7.29317071,6.77020062
4,6.05617144,5.92877037
4,7.54730599,8.31316935
4,6.75844147,7.14606207
4,5.79655448,4.22721837
4,6.14102634,5.49293164
4,7.79519932,7.14882122
4,8.52976231,8.57693982
4,6.31641649,6.48209104
4,8.25159483,8.1311112
4,8.15065518,7.85624419
4,6.40432469,7.14406638
4,8.45067913,8.53323532
4,6.67023042,5.5115223
4,6.39232878,6.02272673
4,7.00179998,6.52188576
4,6.25150239,5.44287656
4,7.10351894,6.01132247
4,7.97374593,6.85902263
4,6.92601832,6.01996546
4,4.8750054,5.0651091
4,7.23026437,5.81717232
4,7.83045825,7.25805816
4,7.71057768,7.49934476
4,7.47766765,6.64995463
4,7.34910662,6.73208796
4,6.40325768,5.55966058
4,6.26319797,6.48311175
4,8.97003761,8.98942274
4,6.42027256,5.77392291
4,7.50068587,7.30869601
4,6.31455653,6.57380996
4,8.2312792,8.58404623
4,7.64345307,6.82457336
4,6.36858895,6.81602457
4,7.22531659,7.01952445
4,6.78957005,5.75679296
4,7.18736905,7.11288351
4,7.12233954,6.80622933
4,6.31646229,5.57861639
4,6.22882034,5.43637614
4,6.83953493,6.80137121
4,6.11516806,6.58768036
4,5.93381835,5.26461874
4,7.08409005,5.93709553
4,6.88487676,7.02879238
4,8.46241152,7.97579622
4,6.53330599,6.65231998
4,7.63075841,7.87674372
4,7.50292207,8.00123134
4,6.97300146,5.81542469
4,6.9885052,7.11584472
4,5.80496613,5.56814432
4,5.64257999,5.65157948
4,5.82583786,5.57678647
4,6.52447306,5.90481968
4,7.55893286,7.39990665
4,6.6055368,6.06155288
4,7.88849888,8.21232401
4,6.19517818,6.59514923
""",
"""Group,Before,After
1,8.12241045,8.24454069
1,6.63844335,6.64381873
1,7.55279034,6.98006681
1,6.79917097,6.65591418
1,6.53826594,6.72879293
1,8.01976874,8.29478246
1,6.96109238,6.79296837
1,6.99049393,6.6651611
1,6.71900216,6.68937395
1,6.46869171,6.42526225
1,6.94542791,6.74073196
1,5.83421865,5.50272303
1,5.90161353,5.78161604
1,7.12856005,6.68402602
1,7.85610094,7.22722324
1,7.27758872,7.077427
1,7.64444475,7.80121141
1,7.57840778,7.63747502
1,5.61609192,5.38554985
1,6.93856377,6.25697251
1,7.94862742,8.13559208
1,8.09435334,7.25163068
1,6.61012651,6.36836282
1,6.58466174,6.60646855
1,7.12378229,6.5536212
1,6.77402082,6.66156586
1,6.65879562,6.25649712
1,7.06912809,7.38214693
1,7.17274739,7.06608206
1,6.83923295,6.55917977
1,6.39396492,6.17537442
1,6.04785079,5.46810284
1,7.60165374,7.44474991
1,6.19761305,6.13240076
1,6.1510563,5.94530165
1,7.56798746,7.75480016
1,6.52385877,6.58358221
1,6.4804321,6.49432694
1,8.24258906,8.15594379
1,6.01439444,5.98357036
1,6.54154557,6.31811459
1,7.15061725,6.65568538
1,8.19993349,8.23396031
1,7.26131421,6.97621116
1,5.99215433,5.82447789
1,6.78515031,6.51775822
1,7.02914151,6.63650051
1,6.9592069,6.28562262
1,7.37769453,7.26920136
1,6.84664757,6.9283766
1,8.36340735,7.91181854
1,8.40580803,8.31402183
1,6.71596499,6.81502131
2,7.90218298,8.15652996
2,7.61641437,6.91033046
2,7.9526725,7.76684953
2,6.16880853,5.95172046
2,7.55607445,6.9691259
2,5.45109964,5.46852962
2,7.30692224,7.08848162
2,8.24465633,7.92308624
2,7.03565101,6.74054021
2,8.01037092,7.34674113
2,7.00645011,6.82738331
2,7.0188839,6.68462178
2,7.24866621,6.4175971
2,7.41727771,7.46993615
2,6.52572552,5.81866575
2,6.04885027,5.73183531
2,6.53528233,6.06128894
2,6.83989971,6.49024085
2,5.97794198,5.55518389
2,5.99688596,5.41503688
2,7.49946775,6.95109935
2,8.95960633,9.10891203
2,7.84213724,7.19135803
2,8.43828586,8.02273442
2,6.5940066,7.06476122
2,6.76427506,6.00548326
2,6.28843583,5.59322735
2,6.0275823,5.44824831
2,6.63005877,6.54126605
2,7.21671509,6.52872834
2,7.54088216,7.56791814
2,5.81483526,5.1687806
2,6.53022384,5.93342874
2,5.53463256,5.39432739
2,6.44374659,6.19839464
2,8.75046301,8.8355966
2,6.31725531,5.90120523
2,5.83620849,5.39158465
2,8.02946783,7.52471997
2,8.58181089,8.84054045
2,6.43242762,5.97546804
2,8.16552963,8.14052229
2,6.84177633,5.84507996
2,7.01253843,6.23953272
2,6.07432741,5.55138524
2,6.73667183,6.25923461
2,6.38530177,6.51780594
2,7.01823705,6.33215729
2,6.88756826,6.51112287
2,7.63927006,6.96351907
2,5.21956273,4.70545385
2,6.64314383,6.52525485
2,5.61844595,4.95678525
3,6.9200027,6.46446121
3,8.05440564,7.4413756
3,6.39860863,6.01566303
3,7.48111766,7.13830049
3,8.55347154,8.15379207
3,7.55101046,7.33865801
3,7.49961829,6.5362699
3,7.66644564,6.80539129
3,7.88882376,7.88174468
3,8.24309737,8.50303012
3,7.17574581,6.71706622
3,8.00722251,6.83601372
3,6.05435028,5.48449143
3,6.27432367,5.66902606
3,6.85908007,7.02040909
3,6.52481948,6.01706672
3,7.84135075,7.50144313
3,7.84405225,6.73474869
3,6.94259392,7.36388117
3,8.45289124,8.4287941
3,8.16005729,7.39420536
3,5.59597771,5.67952037
3,9.17851022,8.99026051
3,6.56509366,5.30392417
3,6.71600096,5.78678788
3,5.90943983,5.2023418
3,6.12572373,5.81691234
3,7.14393791,7.36200368
3,6.6673591,5.5151722
3,6.38788837,6.38225372
3,6.85736719,6.48646517
3,7.80017428,6.47438372
3,7.15185797,6.59058404
3,6.98088799,6.28877149
3,7.68113599,7.62148924
3,6.99946773,6.8149203
3,7.58806591,6.97837592
3,5.71720039,4.8543845
3,6.5900959,5.39951952
3,7.07249812,6.34165717
3,5.79293796,5.22439116
3,5.32193858,4.72654918
3,6.79545114,6.3968152
3,6.42024374,5.71287353
3,6.98051552,6.29569097
3,7.89820955,7.04946549
3,7.02463623,6.11228691
3,5.6891326,5.65239554
3,5.79505384,5.39342622
3,7.5066457,6.03777094
3,5.37080013,5.04769282
3,5.7166995,4.36346209
3,6.36193865,5.85345417
4,5.99723685,5.41977625
4,8.64281044,7.192357
4,8.20816523,8.08281251
4,6.73925003,5.75506319
4,5.826345,5.449414
4,6.15592529,5.32518124
4,7.08649844,6.22153793
4,7.61842127,6.34545531
4,6.85129013,5.70073405
4,6.61982869,4.55190339
4,7.51152826,6.41160461
4,6.26859885,5.27069113
4,6.65770864,6.24250557
4,6.61687101,5.60300589
4,7.86588731,6.99127748
4,6.98187304,7.14696375
4,6.44950029,6.43058015
4,7.46454753,6.76866545
4,5.97064701,4.77235111
4,7.23778605,6.18054246
4,7.67060928,6.61336748
4,7.05159883,5.56873694
4,5.90143551,4.14171881
4,7.10494067,7.39327961
4,7.63017734,7.05740413
4,5.95170749,5.67893224
4,6.55257546,5.46020761
4,5.97839508,4.91347027
4,6.64320323,5.92771671
4,7.49880627,7.02528336
4,6.16278665,6.31484633
4,7.66792384,8.10497486
4,6.49568552,6.2658972
4,7.3688175,5.90664918
4,7.04028752,5.83289502
4,7.42011255,7.18455888
4,7.79253491,6.73229094
4,4.52436759,2.7091334
4,6.89325469,6.62703315
4,6.29206628,5.28019253
4,7.23110437,6.63406144
4,6.96390019,7.17403315
4,6.95554595,5.60612083
4,5.57766048,6.06778805
4,7.21291879,6.68537134
4,6.49449663,5.04602995
4,6.71196037,5.87376228
4,6.08061774,5.28916826
4,6.71855728,6.16484289
4,7.43916892,6.71824216
4,7.45826551,6.60296593
4,6.76437439,5.43443793
4,7.01053732,5.90625529
"""]
if __name__ == "__main__":
    main()
