"""箱线图  /  Box plot   ·   box
中位数和四分位数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_box.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/examples/  ·  https://matplotlib.org/stable/gallery/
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
        "palette": "bloom",
        "rows": 48,
        "cols": 4,
        "seed": 522982148,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 64,
        "cols": 4,
        "seed": 103105214,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 80,
        "cols": 4,
        "seed": 1898082856,
    },
]
KEY = "box"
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
4.1900555,3.98213933,5.55855608,6.20561092
4.1645149,4.74123988,4.50270137,5.67607655
4.56976641,4.33093465,5.76049115,6.26877746
3.69008119,5.25408583,5.17118156,5.6713094
4.16183056,4.87905499,6.23656083,5.54814498
3.69794139,4.57911672,4.49301577,4.84047385
4.88256368,4.44683344,5.68205324,5.10117898
4.85762319,4.4908938,6.17548811,6.22146985
2.8508776,5.01560961,5.3839573,5.17912447
4.32800817,5.32366949,5.32271288,6.05843667
4.42725378,4.40324743,4.9513194,5.61958763
4.19986047,4.12396632,5.42061684,5.57774129
3.91088614,3.7548926,4.3849215,6.49154994
3.43814437,5.07742342,5.37487204,4.72717832
3.98618005,4.36561633,5.44186765,5.38546753
3.07494904,5.04002028,4.33616787,6.79011733
3.88364379,3.9139174,4.96700462,5.86118697
2.71058377,3.76742273,4.14481799,5.41583361
3.58518771,3.47689923,5.47891413,4.81153124
4.5126154,3.85066906,5.32636433,5.6728212
3.52876429,4.91910212,7.09319821,5.86398673
3.62958772,5.17769401,6.52125171,5.0092651
3.74929305,3.9531393,5.15909973,4.85857539
3.92198589,4.0188988,5.6550829,5.38765315
5.19661752,4.27695737,6.20843278,5.53038863
2.98220231,4.50163602,5.25027628,5.26936063
3.39784997,4.00105648,4.37418061,5.41007955
4.73130425,3.8350662,6.40471305,5.55468131
4.1620248,4.3182436,4.35170959,6.00156305
3.46067866,4.2796735,3.35370104,5.86063856
4.56189311,4.80069106,4.69513859,5.94363235
3.70853437,4.58111388,5.37712589,5.95644466
3.91196952,4.61177908,5.12680476,6.07269596
4.4094093,3.8908373,5.30012518,5.34623006
3.12747342,4.64614919,6.13293679,4.61085083
4.04915653,4.89223049,6.47546302,5.78978365
4.28654101,4.60504297,5.03137965,5.80303393
4.41791382,4.69018942,5.78619072,5.26838872
3.84808679,5.28358606,4.3830343,6.12120393
3.72477761,5.00726409,5.51206509,5.33235227
4.08897664,3.53487354,5.54034187,5.70082862
4.47771232,4.67475108,4.83405446,5.88046363
4.45315601,5.18802522,4.77601374,5.87539806
3.74489599,5.00959486,5.64955105,5.20531103
3.81288703,4.06581837,5.2472985,5.17784919
4.30991037,4.12704514,5.48848207,5.69795086
4.29059144,4.31331916,4.91975268,5.58403485
2.89249462,3.65728959,5.0860675,5.5830664
""",
"""A,B,C,D
4.04890076,4.94495136,4.25532163,4.25345484
2.76587825,4.43639799,5.91744014,3.82429817
3.17105122,3.20513974,4.70237848,5.01458655
3.98812065,4.132443,4.46159591,5.974008
5.37356282,5.9761813,3.89793818,5.40840278
3.34802346,3.7827705,4.32732609,5.17455963
3.81492512,4.05602783,4.74817718,4.62556625
3.4657182,3.69509932,3.59224262,3.11686313
3.75166829,3.11698272,3.68937449,6.38014782
4.08378946,3.2323996,5.40002723,4.20016096
4.5782757,3.42199782,4.01137105,4.25925851
3.33562202,4.32135345,5.70030837,3.83012161
4.35197366,4.01906337,4.44222568,3.58707695
4.9326049,4.76815716,3.77729967,3.14615931
4.8081056,4.81594963,4.37190906,5.14287907
3.61412517,3.52704794,4.03537393,3.94040767
4.24627198,3.83937442,4.35334678,4.64081354
3.91562914,3.6650367,4.85147053,4.4030784
3.70696929,5.06481048,4.79124499,3.77698723
3.40855645,4.41226629,4.71396702,4.60903708
4.41157028,4.50271814,3.95994658,3.97426566
3.5873486,5.86529167,4.78795276,4.24442011
4.29022624,3.46988893,3.69861752,4.20853412
3.88491895,3.3859177,3.52596991,4.02729027
3.57446834,4.2036174,4.16971353,4.01434144
3.5087119,4.17551176,5.36639209,4.18415099
3.71861229,3.95252061,4.14298154,4.95178807
3.12406081,4.73472559,4.30550546,4.23623824
3.90854819,4.48491543,4.26437151,3.7636144
4.52059267,3.84356666,3.76491437,3.68358029
3.23112843,3.74068429,5.91416904,3.69501611
4.46121708,4.02709377,4.27767729,4.85705547
3.75395319,3.47129788,4.75384827,3.51452288
4.03904498,3.62883101,4.14441804,4.12142622
4.59481669,3.30288659,4.09153945,4.22932978
3.55228636,4.67192764,4.83658237,5.25353318
4.13971572,3.34156317,4.3979383,5.19449925
4.56741643,3.73531592,3.84724968,4.97498673
3.58981166,3.86128074,6.05215632,4.52769381
3.86844686,4.87399901,5.28747755,4.50399092
5.90494443,3.07223647,4.68664329,3.57866659
4.11649718,3.50507329,4.80498667,3.37924459
4.23571674,4.95209623,5.2143917,4.9007396
3.67096128,3.51862463,4.7698553,4.05263778
3.71771403,4.49926989,5.16899896,5.66924301
4.72813856,5.30189113,4.05700393,3.54876682
4.1897723,3.58971302,3.76955717,4.91832634
3.29628899,3.07894988,5.27093676,3.63019692
4.23828681,3.48242037,4.34375969,3.27400183
3.65228195,3.46427911,4.2024904,4.44175008
3.87885708,2.93939687,4.04306604,4.74424598
3.84335192,4.03213305,4.65149147,4.41317335
4.16662611,7.9608326,5.36596914,5.88635973
3.97242866,2.7065553,4.19492365,4.08428268
4.2620433,3.76545433,3.93055272,4.07160702
4.58570371,3.26437002,4.71403753,4.08023458
4.54660993,3.25933961,3.89849732,4.63014182
3.25651299,4.64614526,4.47615399,4.37091926
3.25395182,3.84769072,4.27431494,4.61522559
4.60461999,3.65483254,4.2608785,5.15008452
3.31499847,4.41755923,5.03607881,3.59930635
4.1536569,4.60129767,3.71411776,5.41675166
3.74296474,3.4029415,4.2281366,4.31155496
3.97029667,4.44692682,4.42875939,5.16341627
""",
"""A,B,C,D
5.86175487,6.45376326,6.05112819,4.93367793
4.56408238,3.9419518,6.39936523,6.40104294
3.90346781,4.67508559,6.35786014,6.45774023
4.06964016,6.42460551,6.05632224,6.26830146
4.08720778,6.28754493,3.97034416,6.44307109
4.87480586,4.435137,4.24824413,4.8335206
4.41201129,5.71203291,7.01784089,6.7314924
4.0781533,4.95238599,4.38678075,6.58775658
5.81397723,4.84864686,4.9788327,5.02517256
5.60229103,4.15316457,6.76887662,6.07195615
6.40547349,6.09497421,5.42039349,4.87519354
4.61866756,4.84472226,4.09071036,6.61141029
4.316987,5.96433512,6.10915839,6.52521025
4.1758508,6.84504687,5.41137559,5.22405739
3.87567938,6.4934642,5.42823627,6.26186853
5.28518005,4.45859512,5.2067681,6.03337516
4.09783351,6.37845126,6.0938412,6.82419353
6.06264313,3.70018516,4.94271287,6.47842528
4.19804291,6.47908123,5.42544922,6.24116818
6.07065461,4.15618348,4.79134904,6.57652175
5.26457017,4.24480413,6.16049986,6.18300969
4.14441374,6.34528589,6.42051954,6.46077822
4.01968826,4.14162966,5.12948302,6.81486856
5.10772341,5.64557717,6.01807468,4.79991687
4.50088147,6.31410692,5.47148215,6.27826
5.69028929,5.77931297,4.24707626,6.49898279
5.68414504,6.0741244,4.40229646,6.78851037
4.49988225,5.95789191,4.92926255,6.50575201
5.54545017,4.37222545,4.53281049,6.26224839
4.56530967,5.02436226,5.92849188,4.82926101
4.1246035,5.04557507,5.40463253,5.06277946
4.27788233,4.43474105,5.03778694,5.31393901
3.925233,5.92408501,5.07207296,6.27044993
4.3931317,6.31225489,5.46313172,6.57928403
3.89933946,5.81362999,6.40866023,6.41327314
3.86836861,4.61337023,5.25762092,6.88347451
4.54855205,4.47962174,5.03684022,4.80142517
4.49431842,4.7270791,4.81329493,6.55026954
5.38848247,6.35597621,5.26082787,6.35188977
4.18247921,4.33470563,4.41634487,5.28399143
4.31168901,4.90829736,6.30570022,6.67579061
4.06054256,6.93281708,4.84387391,6.16010919
4.35412692,6.01629929,4.08822349,4.93020241
3.66141712,6.00652963,4.03121182,6.21028001
4.63936775,4.67356721,5.45112343,6.27562885
4.26901714,4.78006235,4.07025508,5.18107352
3.89401594,5.7900423,5.08131489,4.7283808
4.04329433,4.48052116,6.28297691,4.75885151
4.01634346,4.07188527,4.03243214,4.93040273
4.35598168,4.46986484,5.73746516,5.02426676
5.5277422,4.25072127,4.84979239,6.32793879
3.98798398,6.21321837,4.48311303,5.06191724
4.46142867,4.28733971,6.72440013,4.84735605
4.08129772,4.6051988,6.56460131,4.84455517
4.68138987,4.81873629,4.61488843,6.36477254
4.32585825,6.34932084,5.33019424,4.82210199
4.32223871,6.13704871,5.48996089,6.66306532
4.33442032,5.87730574,4.93355232,6.72852743
4.31518295,4.68144003,4.22451545,5.11081054
6.59159795,5.56575025,4.90088397,6.43480318
4.32369839,5.66868881,5.12836584,4.538558
6.32196936,6.77653758,4.49572914,6.34060831
4.63223506,5.42481977,6.00597608,5.17864184
4.62276254,3.72752992,3.82137536,4.61889331
4.46193458,6.10252941,6.2517723,6.57304232
3.94176737,6.41492678,4.96633767,6.41941897
4.27305397,5.79698019,5.3554235,6.67783916
5.81812462,6.22596177,5.85377294,6.60779526
5.69145962,4.34169717,4.08344556,4.56987114
4.05793978,4.59400879,6.23857218,6.52260713
4.46140162,4.28739918,3.98501846,6.79678641
4.15188777,6.07210959,4.3432656,6.84639017
4.38353094,6.38685551,4.50161344,6.6479257
4.30877911,4.28763088,3.99838329,5.00432552
3.93294105,4.85661002,6.17908922,4.96558866
4.04048966,4.03112514,5.21246648,6.54609135
5.73613382,3.80229264,4.65993181,5.26728376
4.38513692,4.73316975,5.81296899,5.12685662
4.30910912,3.71622889,5.63673502,4.79915062
4.20645606,5.84992813,6.43031859,6.04011019
"""]
if __name__ == "__main__":
    main()
