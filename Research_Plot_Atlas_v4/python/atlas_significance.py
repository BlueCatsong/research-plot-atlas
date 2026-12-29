"""带统计显著性标注箱线图  /  Annotated box plot   ·   significance
两独立样本 Welch 双侧检验，在括号处标明实际 p 值
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_significance.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/trevismd/statannotations  ·  https://seaborn.pydata.org/examples/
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
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 48,
        "cols": 4,
        "seed": 776576425,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "tide",
        "rows": 64,
        "cols": 4,
        "seed": 926993427,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "spectrum",
        "rows": 80,
        "cols": 4,
        "seed": 1078459525,
    },
]
KEY = "significance"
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
        n, m = D.shape
        if KEY == "grouped_box":
            for i in range(m):
                boxGlyph(a, 1 + i // 2 + (-0.17 if i % 2 == 0 else 0.17), D[:, i], P[i % 2], 0.285)
            for i in range(2):
                a.plot(
                    [],
                    [],
                    marker="s",
                    ms=8,
                    ls="none",
                    color=P[i],
                    label="Condition " + str(i + 1),
                )
            legend(a, 2)
            tickText(a, [v.rsplit("_", 1)[0] for v in h[::2]])
            m = m // 2
        else:
            for i, z in enumerate(D.T):
                pos = i + 1
                if KEY in ("box", "significance", "box_jitter"):
                    boxGlyph(a, pos, z, P[i], 0.47, False, KEY != "box_jitter")
                if KEY in ("box_jitter", "mean_sd", "beeswarm", "mean_ci_raw"):
                    if KEY == "beeswarm":
                        z = np.sort(z)
                        dx = swarm(z, np.ptp(D))
                    else:
                        dx = r.uniform(-0.195, 0.195, len(z))
                    a.scatter(
                        pos + dx,
                        z,
                        c=[P[i]],
                        s=22 if KEY != "beeswarm" else 26,
                        ec="white",
                        lw=0.48,
                        alpha=0.68 if KEY != "beeswarm" else 0.89,
                        zorder=5,
                    )
                if KEY in ("mean_sd", "mean_ci_raw"):
                    w = z.std(ddof=1) * (1 if KEY == "mean_sd" else tcrit(n) / np.sqrt(n))
                    a.errorbar(
                        pos,
                        z.mean(),
                        yerr=w,
                        fmt="D",
                        color=ink,
                        mfc="white",
                        mew=1.6,
                        ms=6.4,
                        lw=2.2,
                        capsize=7,
                        zorder=6,
                    )
            tickText(a, h)
        if KEY == "significance":
            d, ci, p = welchCI(D[:, 0], D[:, -1])
            span = np.ptp(D)
            q = D.max() + 0.112 * span
            a.plot([1, 1, m, m], q + np.array([-0.045, 0, 0, -0.045]) * span, c=ink, lw=1.2)
            a.text((1 + m) / 2, q + 0.017 * span, f"Welch test   /   p = {p:.3g}", ha="center")
            a.set_ylim(withPadding(D, 0.07, 0.295))
        if KEY in ("mean_sd", "mean_ci_raw"):
            yl += "  /  mean ± SD" if KEY == "mean_sd" else "  /  mean and 95% CI"
        a.set_xlim(0.4, m + 0.6)
        a.grid(False, axis="x")
        axes_label(a, xl, yl)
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


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


def withPadding(arr, lo=0.06, hi=0.12):
    y0, y1 = np.nanmin(arr), np.nanmax(arr)
    span = max(y1 - y0, 1e-8)
    return y0 - lo * span, y1 + hi * span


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


def swarm(y, width):
    # Place the next sorted point in the nearest vacant slot.
    height = max(0.029 * width, 1e-9)
    u = np.zeros(len(y))
    slots = np.r_[0, np.array([[q, -q] for q in range(1, 25)]).ravel()] * 0.058
    for j in range(1, len(y)):
        sel = np.abs(y[j] - y[:j]) < height
        dist = ((slots[:, None] - u[:j][sel]) / 0.056) ** 2 + ((y[j] - y[:j][sel]) / height) ** 2
        u[j] = slots[np.all(dist > 1, axis=1)][0]
    return u


def welchCI(z1, z2):
    v1 = z1.var(ddof=1) / len(z1)
    v2 = z2.var(ddof=1) / len(z2)
    se = np.sqrt(v1 + v2)
    diff = np.mean(z2) - np.mean(z1)
    df = (v1 + v2) ** 2 / (v1 * v1 / (len(z1) - 1) + v2 * v2 / (len(z2) - 1))
    return diff, se * stats.t.ppf(0.975, df), 2 * stats.t.sf(abs(diff) / se, df)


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
3.09418022,4.20564379,4.19521864,5.38496898
4.78658534,4.78816362,4.66946359,5.85546508
3.40146694,4.65820797,5.15583484,5.37588984
3.75903933,4.97957763,4.73167721,5.92300813
4.06052732,3.89450172,4.02515607,5.19420784
3.61414083,4.36956555,4.94928656,6.38110727
3.81114292,3.56790655,4.99083842,4.69062563
5.33756107,4.60344729,5.27648268,6.56990307
4.42615053,3.9265597,5.90021925,5.23935957
3.73624126,4.55350171,5.5962261,5.65571383
4.3811396,4.39332076,6.85873749,5.87954542
4.26724575,4.56504715,4.50405894,6.23804412
3.65173063,4.97305083,6.01883831,4.80521142
4.29039246,4.49787366,4.51053508,5.33523706
3.36996573,4.35575861,6.11269696,5.49724732
3.40149812,4.50320324,4.94647864,5.73007796
3.54904457,5.13675351,4.67477331,6.0495632
2.90313998,4.44348566,3.78088313,6.19596792
4.40027846,4.2614838,5.3491019,5.34303763
4.15773848,4.75631453,5.54585704,6.1021174
4.57557829,4.32916549,3.85439073,5.93938946
4.02187127,4.5675224,5.85739987,6.69691245
4.51139959,4.63430483,4.90280171,5.40586465
3.48559671,4.21176468,6.87967973,5.6232181
4.09919478,4.64352559,5.66146728,5.36910842
4.27284131,4.95025275,5.02148054,6.49332563
4.0800124,3.97631289,5.86429009,5.98021522
3.1756156,4.43778078,5.86674929,5.69883513
3.56989743,3.99906293,5.23571388,5.73577544
4.54346794,4.15227526,4.9950433,6.56106978
3.36188354,4.66407846,5.5721217,5.82568351
3.49497892,4.03739193,5.12463852,5.450125
4.44171709,3.96554161,6.18234906,6.54499774
3.76708025,4.90827168,4.48477985,5.74023408
5.03400706,5.21729329,4.01150736,5.59033232
4.3016247,4.88810081,6.05049909,4.85608914
4.35114018,5.14646684,5.91725617,5.3567925
4.97458876,4.76002988,4.96495306,5.58936965
4.48287677,5.33889977,4.45244451,5.3418237
3.67602533,3.53129956,4.95752998,4.66237128
4.8961315,4.11334682,3.69378324,5.03716659
3.79261493,4.61877387,4.93391766,5.07501793
3.65575326,4.148175,5.336247,5.9540707
4.66453895,4.15290068,6.27234098,5.06243049
4.57632095,4.67815771,5.53097079,5.51533618
4.02619577,4.79206669,4.03064921,6.10808671
3.24476664,4.09830047,6.95151449,6.00890535
4.96500289,3.81837339,4.39994595,5.27879772
""",
"""A,B,C,D
4.06873744,4.11097284,3.62736408,5.56294791
3.56203941,3.42656765,3.8898726,4.61274844
3.82305421,4.1580031,4.50984547,4.12143545
4.10332325,2.61420564,4.31391496,5.98291686
3.99488686,4.36363966,4.76639764,3.46956342
3.66386858,3.40533125,4.79551562,4.01503385
3.64078984,3.4653538,5.19523369,7.14590258
3.89791841,2.95842261,4.54774634,3.71995742
4.17075017,3.17750505,4.68346803,4.15215595
3.6628179,3.39111387,4.45393113,3.77238806
3.8480904,4.91487512,5.52072036,5.20180357
3.05647028,4.12793423,4.51379284,4.19802228
3.62551489,5.02253854,4.90971497,4.58775528
3.45841848,4.39689184,3.31614027,3.63150809
3.45187446,5.09831646,4.42845664,3.95667534
4.73782059,4.55991189,4.45565629,4.56717457
3.76797225,4.34393826,4.26671712,4.48883595
3.44604807,3.94514556,3.72583058,4.2964819
3.76504249,3.47236696,4.31512935,5.87739853
3.98633229,4.5451271,4.70332328,5.03227034
3.83946756,5.49394047,3.84403709,3.6806385
3.65728875,3.95132692,4.42653601,4.62843916
4.43356358,3.61808343,4.09588863,4.6660601
3.37108981,3.19288402,4.16365414,4.92598249
3.51819829,4.73019922,3.82895434,4.82814208
3.25563413,3.92090159,3.61289033,4.75386655
4.05348704,4.03889601,5.2541011,3.62489086
3.89321201,7.75966452,3.61659179,4.74169447
3.63822463,4.65172335,4.30339178,4.50143246
3.25208818,3.95917051,5.46636607,4.63121303
3.18179159,5.35359683,5.26828501,4.05392686
3.27088499,5.47244831,4.48940066,4.57391865
4.12289614,5.37967873,4.13523413,7.19589429
3.0302338,4.45078034,4.11122933,5.0152473
3.88812679,3.89395556,4.67195812,3.59065617
3.51373804,4.91365181,4.42295316,4.03891081
3.07382723,4.94973502,4.69033417,4.92846789
4.34571259,4.08818541,3.9800703,5.18703332
3.61310847,3.15887132,3.51384487,6.02092323
3.78769315,3.66600574,4.01265268,3.68641514
3.49917308,5.31576949,4.19469323,7.15875652
3.46071315,3.6041454,4.33319674,4.2836539
3.66679945,5.44025502,4.09487235,4.86715089
4.01416073,4.46264233,4.51383196,4.34847511
3.20230008,3.23148137,4.02117837,5.91501635
3.79548234,3.68141203,3.74600884,4.69076283
3.67244884,4.68452448,4.0070214,3.65888388
3.83290509,4.41833793,3.73797415,5.12239043
3.89766308,4.47388635,4.07314899,3.27611559
3.9174403,3.56410393,4.24640196,3.78995562
4.21909322,4.66239488,3.59542269,4.34265173
4.49287307,3.85026056,3.16069147,3.38641434
3.35129014,4.10233398,4.38661573,3.39469241
3.70982084,3.7025253,4.53618869,4.91778586
4.16257915,3.77582852,4.59267644,3.41492557
3.66967444,2.81723455,4.34839863,3.88916243
4.30794027,6.25033586,4.21717452,4.53759234
3.9527347,5.27752898,4.59005832,3.88364757
3.53572716,4.07573897,4.71658825,5.5092153
3.36642322,5.73726466,5.08361445,3.2055154
4.13470665,4.71418928,3.61293505,4.97157462
3.53686608,4.14206834,5.16607886,6.12710176
3.69205336,4.45471521,4.51341599,3.93891112
3.92021236,2.94243153,4.78170105,3.16619699
""",
"""A,B,C,D
4.53443185,4.10917173,4.48950917,6.52660806
4.3292857,5.83906676,4.83349749,6.53286167
4.40071142,4.83263578,4.64081624,6.40277026
5.68169258,5.2706615,5.86284389,5.0044007
5.57753,6.1428119,4.39581936,4.84822225
4.46320599,4.26730119,4.88294525,6.75447172
3.94205761,4.57537072,4.6267967,6.44435492
4.38198029,6.29858958,5.37675115,6.69752549
3.97745406,6.41458006,5.2675373,6.49226002
5.35889399,5.51456589,4.46288677,4.6806591
4.64666322,6.34493917,6.98001609,6.93868221
4.26878163,5.54072263,4.71575615,6.86750388
4.28959748,4.47517438,5.52946605,6.31659362
4.32513251,5.76707703,5.66737112,6.52581169
4.43266135,5.77629469,5.30714245,5.23815462
5.68952429,6.00737497,5.96838989,5.13070705
3.97811251,4.32047567,5.5227706,6.27545753
5.4284746,4.49431546,6.59290449,6.6183043
4.29182746,6.40377933,5.79059636,5.24131395
5.55904315,6.14098024,4.58136238,4.86901734
5.45230414,4.50240381,5.18102243,5.10676539
4.52599312,4.42377595,5.83466821,6.80712508
4.8833122,6.51539306,5.67907545,6.55511349
4.15554166,4.84203626,6.17583077,6.61941182
4.59068651,4.88429287,5.52649923,5.01526874
5.89196455,4.85847972,6.21226437,6.7592002
4.48544201,6.14790549,5.17204112,6.27000775
4.67661587,6.25248698,4.40866994,6.62719138
3.62090572,4.91979824,4.64860779,6.52553485
5.65602451,4.78930876,5.08034757,5.99285148
4.45514371,4.35046977,5.43389434,4.72589558
3.86676047,5.07888774,4.67624983,6.77918621
5.60513138,6.4811948,6.12063625,6.63579439
3.98818986,5.52100582,6.25113089,5.44119967
6.29687675,4.91258314,3.80675657,6.73490023
4.02173339,4.96633295,5.07735308,6.03577424
5.90421987,4.1571476,5.16232259,6.3955458
4.29887769,5.88250536,3.63551744,6.61292809
5.31323602,5.26106784,5.28086784,6.76261107
4.56776219,5.84162172,5.45970922,4.70822628
5.44106851,4.42541752,6.49912281,4.85214989
4.00232197,4.22961517,4.49376043,5.18520383
6.07071892,4.64607027,4.7450049,6.61898164
4.09951372,4.2880865,4.83048095,4.6495485
4.24432783,6.84311613,5.04848708,6.67815892
4.86692703,5.89858971,6.02980128,4.60969975
4.17103131,5.81156459,5.74271526,6.75367219
4.09862597,4.00845678,6.44206921,6.71271828
4.41894737,5.96009113,5.40663557,4.82988286
4.30378167,5.05685504,5.90183046,6.5241777
4.05247101,6.46502487,4.61031181,6.37630799
5.80681373,5.1257444,4.97348725,4.72025912
4.38649452,4.20102077,3.37358999,5.2523696
4.06043268,6.55276962,4.78831254,6.83202448
4.4634966,4.890999,5.76516509,4.83561883
4.2642004,5.48260311,4.3419148,4.86866246
4.10187178,4.37573331,4.47536166,5.0004118
4.09931112,4.59223657,5.26476675,5.83824403
4.0060344,3.95586538,5.10630752,4.82002599
5.49695863,4.13709452,3.91827259,6.72121455
4.73124464,4.94629657,6.72257053,6.49907261
3.5789064,5.95807579,5.69071084,6.70178115
4.8678797,6.74743089,4.24418261,6.3061781
4.3728008,3.92700143,6.37197639,6.87122608
5.2879024,6.18250828,4.25701009,5.99694674
4.13868987,6.42134818,5.69064907,6.36582989
5.96612538,4.1934853,5.41358637,6.20176311
5.90336244,4.49949744,3.78479548,6.61116052
4.55950687,6.58088605,6.38886581,6.38393976
4.10863641,4.42083991,5.30387424,5.09259587
3.82661912,4.49406063,5.60798233,6.75947464
3.89083008,4.10891046,4.7520577,6.68871809
4.17571892,6.22710024,4.94551755,6.56782289
4.09678614,5.95265497,6.27984302,6.63309405
4.69346013,5.85410015,4.73670362,4.494658
5.75911113,4.56826699,5.87390019,6.35222085
5.99307063,4.52176014,5.99834336,6.02937628
4.33278843,4.80653029,5.47297267,6.74903104
6.06923172,4.62275056,6.24962557,4.91773998
4.19896239,5.45545191,6.76369001,4.8003386
"""]
if __name__ == "__main__":
    main()
