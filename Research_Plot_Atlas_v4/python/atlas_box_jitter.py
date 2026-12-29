"""箱线图与散点  /  Box + jitter   ·   box_jitter
显示小样本原始观测
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_box_jitter.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/examples/  ·  https://github.com/raacampbell/notBoxPlot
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
        "palette": "fusion",
        "rows": 32,
        "cols": 4,
        "seed": 1864111964,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 41,
        "cols": 4,
        "seed": 1981105894,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "spectrum",
        "rows": 48,
        "cols": 4,
        "seed": 17987184,
    },
]
KEY = "box_jitter"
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
3.45296072,4.99649595,3.4458626,4.85683128
3.7044579,4.59496579,5.28002223,5.60194427
3.51659303,4.99880451,4.52463388,7.10236677
3.76995116,5.07231601,5.54090084,4.8911473
3.80961699,4.53280167,4.60094703,5.72014389
3.94818919,4.2545728,6.34242366,5.79471781
3.47015204,4.00377876,3.79111441,6.40745059
3.53306282,4.04438061,5.7313393,5.46172027
4.9153128,4.85115201,4.79734114,5.04737438
3.75450251,4.69936668,5.87158759,5.16107638
4.37858403,4.15046437,4.07484511,5.25374668
3.71764177,4.40802514,4.46131317,4.24931416
3.76708141,4.93071148,4.84563748,5.92736925
3.89479383,4.33327436,4.94757444,5.61338251
3.73664768,4.57878547,4.71045274,5.74918055
4.13635744,4.47956929,5.03027127,6.10446664
4.24705198,4.51672729,5.25003027,6.24135057
4.26647811,4.86567006,5.84200738,6.00629071
3.53190662,4.39271937,5.84764079,5.63370372
3.56617327,5.21102528,6.0362888,5.38947677
3.58457396,4.71622622,4.42269064,6.20820375
5.12926477,5.13769218,4.92028764,6.33197532
4.30933261,3.82841388,5.28880655,5.05936994
3.20696006,3.97283107,6.32397767,5.42569094
3.51000253,4.1010463,7.21701167,5.44285187
4.63940841,4.23102561,5.7305098,4.67218764
4.10684823,4.47440578,5.98673077,5.26940876
4.43369504,4.91549165,5.73997012,5.85326324
3.97398961,4.5725213,5.45973386,4.01489052
4.51489274,4.73434949,5.40770115,5.6311452
3.51067382,3.76879582,6.66924887,4.76975825
4.29470239,4.57482363,4.52049913,5.04182758
""",
"""A,B,C,D
4.11347413,5.99200233,3.74870147,3.95855273
4.56676238,4.66472992,4.53445203,4.83842269
3.94129407,4.33359331,4.03219785,3.84083182
3.18149734,3.47181769,5.25156573,5.73436574
3.32214684,3.82149522,4.41323076,3.67801618
3.24927434,2.95107536,5.00608214,3.64488063
4.27963365,3.70352314,3.95266889,7.71106016
3.42989443,4.52808986,4.72750154,4.83266245
3.92337469,5.1260754,4.42659414,4.3100096
3.70787958,5.18392268,4.63566141,3.82486368
3.28668771,4.01735089,4.13406544,4.15902856
4.1788132,3.44047538,3.9143271,5.36057134
4.11862808,3.36097577,4.4644883,4.76545666
3.56108397,3.53693542,4.68199032,4.26189135
4.06650881,5.29085953,4.07865167,3.76537944
4.42613236,3.0194534,4.48463264,4.90684271
4.50850591,4.53338849,4.28595267,4.15811583
4.20260014,6.16787043,4.81648299,4.11020952
3.72435864,3.50370603,5.23481144,4.33981965
3.57229773,3.3677213,4.92350092,5.27004218
4.46000819,4.01372068,4.74301805,3.8527567
4.77116271,3.37625458,4.71107945,3.99602791
4.14012351,6.61112105,5.1872633,4.09729294
4.08874994,3.5663041,5.15685898,3.47013693
4.53489264,4.11847164,4.74004361,4.15530855
3.89518253,5.94345148,4.49735253,5.31261917
3.72410115,3.14887986,4.20243333,4.06782057
3.90571931,3.45525403,4.93300347,4.3718847
4.22084635,3.69102839,5.26797321,5.43578744
4.69258162,4.68671661,4.34912998,3.85967683
4.18283122,4.04207181,4.09185993,3.94527015
3.98523964,4.40567869,3.82998243,3.35072645
3.5725276,4.55207371,5.19091615,3.34838115
3.82470468,5.0310878,4.54280421,3.55709164
4.43279514,3.97216035,3.97190414,4.08085599
5.15754498,3.92102842,5.32884225,5.44766202
4.03026219,7.51080936,3.74991012,5.45128024
3.62459306,3.36598366,4.46598419,4.73592113
3.40367252,3.2122721,4.63853188,3.8431325
4.13538639,4.04026832,4.28763347,6.18931618
3.12989351,4.8909675,4.13277996,3.84128792
""",
"""A,B,C,D
5.41286297,5.74597543,4.73241694,6.74092046
4.31002733,5.61471171,6.43210831,5.212718
6.29153493,4.50797931,4.66411193,6.35745001
4.35248768,4.24369209,4.5968436,6.63875595
5.45079306,5.08576787,3.91850582,6.60145135
4.29582441,5.70980526,5.45689325,6.17044399
5.52735927,5.84887635,6.35078589,6.2623587
4.42322778,5.87804674,5.49767144,6.59095046
4.29384732,6.01598266,4.46621586,4.85699025
4.69194363,6.04647963,5.02862301,4.86594396
5.60466419,5.40336093,4.76206626,6.44313273
3.97613636,4.92112682,5.0329856,4.8260153
4.44248805,4.94538823,5.78170147,6.15642864
4.39129561,6.66199613,4.43733075,6.07275612
4.1233616,5.69926516,5.03846958,6.81628377
5.50148086,6.35358958,6.37922074,6.77776492
5.57868334,4.07349849,5.46291432,4.73968204
5.28306669,4.87663492,5.99485355,4.98952975
4.15433657,4.60920847,3.88493149,6.56698584
4.49296911,4.62199654,4.72001591,5.24164284
5.5892264,5.62013589,6.43019673,6.17708629
4.02543285,6.45818794,4.36956125,6.72850624
6.22341444,4.9349082,6.63814971,6.15116051
4.21749529,5.63809207,6.36326676,5.12033373
3.98286174,6.66291172,6.1672511,4.81790159
5.88599927,5.98963606,4.77800001,4.63630028
4.53656946,4.82152995,6.2865918,4.86346415
4.51762516,4.40688236,5.54292275,6.69099833
4.53808199,4.49275193,5.23865266,4.73717409
4.48056445,3.93568664,4.98694013,6.26738512
4.51322906,5.78267025,4.56935703,5.00460709
4.3003116,5.37472947,4.90212983,6.8596771
3.99696438,5.37715814,5.10148209,5.51585399
4.36204847,5.17792154,5.63139486,6.50810664
4.27485721,6.32536344,3.78629854,4.97031654
4.2330849,6.13265269,4.03474371,6.91350353
4.35216382,4.37286084,4.70061255,6.70322323
4.21395269,5.01412777,4.45250545,6.64135346
5.9121664,6.43410176,4.75090379,6.52553606
4.70099856,6.18964064,6.40067947,6.22178243
5.00879804,4.64022423,5.52657494,5.16991669
4.23946127,6.88090142,3.99086029,5.21281969
4.65276615,5.83143204,5.70309463,5.04837693
4.22251878,5.26536354,4.44811675,4.80971094
4.32404061,5.13325818,6.22101735,5.08942068
4.53080801,5.84303952,4.45288848,6.86659999
4.70910475,4.45863444,5.13731391,4.91343672
3.96513302,5.99033468,5.52397096,4.93051218
"""]
if __name__ == "__main__":
    main()
