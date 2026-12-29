"""分位数位移图  /  Quantile shift function   ·   shift_function
对比两个独立样本在 10% 至 90% 分位处的差异和点区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_shift_function.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
  02  偏态长尾   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
  03  双峰混合   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
参考入口  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html  ·  https://docs.scipy.org/doc/scipy/reference/stats.html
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
        "h": ["A", "B"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "spectrum",
        "rows": 48,
        "cols": 2,
        "seed": 727864766,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "prism",
        "rows": 64,
        "cols": 2,
        "seed": 845874180,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。",
        "palette": "ember",
        "rows": 80,
        "cols": 2,
        "seed": 1164719250,
    },
]
KEY = "shift_function"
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
        B = 3000
        if KEY == "shift_function":
            q = np.arange(0.1, 1, 0.1)
            delta = np.quantile(D[:, 1], q) - np.quantile(D[:, 0], q)
            boot = np.quantile(D[r.integers(n, size=(B, n)), 1], q, axis=1) - np.quantile(
                D[r.integers(n, size=(B, n)), 0], q, axis=1
            )
            lo, hi = np.quantile(boot, [0.025, 0.975], axis=1)
            band(a, q, lo, hi, P[0], 0.18)
            a.axhline(0, c=grey, lw=0.95, ls="--")
            trace(a, q, delta, 0)
            axes_label(a, "Quantile", "B - A (ms)", "Pointwise 95% bootstrap intervals")
        elif KEY == "simultaneous_rank":
            samples = np.column_stack([z[r.integers(n, size=(B, n))].mean(1) for z in D.T])
            rank = np.argsort(np.argsort(samples, axis=1), axis=1)
            M = np.stack([(rank == i).mean(0) for i in range(m)], axis=1)
            displayHeat(f, a, M, cm, "Probability", [0, 1], "%.2f")
            tickText(a, h, True)
            a.set_xticks(range(1, m + 1))
            axes_label(a, "Rank (1 = lowest mean)", "Group", "Bootstrap rank frequencies")
        elif KEY == "bootstrap_dist":
            z = D[:, 0]
            means = z[r.integers(n, size=(B, n))].mean(1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            histSeries(a, means, 35, P[0])
            vspan(a, lo, hi, P[1])
            a.axvline(z.mean(), color=P[1], lw=2)
            for v in (lo, hi):
                a.axvline(v, c=P[1], ls="--", lw=1.15)
            axes_label(
                a,
                "Bootstrap mean (ms)",
                "Count",
                f"{B:,} draws   /   95% percentile interval [{lo:.2f}, {hi:.2f}]",
            )
        else:
            pool = D.T.ravel()
            obs = np.mean(D[:, 1]) - np.mean(D[:, 0])
            null = np.empty(B)
            for j in range(B):
                z = r.permutation(pool)
                null[j] = z[n:].mean() - z[:n].mean()
            p = (1 + np.sum(abs(null) >= abs(obs))) / (1 + B)
            histSeries(a, null, 36, P[0])
            a.axvline(obs, c=P[1], lw=2.1, label="Observed")
            a.axvline(-obs, c=P[1], lw=1.15, ls="--")
            axes_label(
                a,
                "Mean difference B - A (ms)",
                "Count",
                f"Permutation null   /   observed {obs:.2f} ms   /   two-sided p = {p:.3g}",
            )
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


def band(ax, x, lo, hi, c, alpha=0.2):
    return ax.fill_between(x, lo, hi, color=c, alpha=alpha, linewidth=0, label="_nolegend_")


def vspan(ax, lo, hi, c, q=0.12):
    return ax.axvspan(lo, hi, color=c, alpha=q, lw=0, zorder=0)


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def histSeries(ax, y, bins, c, density=False, alpha=0.78, horizontal=False):
    counts, edges = np.histogram(y, bins=bins, density=density)
    q = (edges[1:] + edges[:-1]) * 0.5
    w = np.diff(edges)
    return (ax.barh if horizontal else ax.bar)(
        q, counts, w, color=c, alpha=alpha, edgecolor="white", lw=0.65
    )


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
SAMPLES = ["""A,B
4.08434169,4.26257965
3.1895188,4.87676621
3.37841342,5.04725087
4.81168353,4.70730665
3.52241685,4.22152844
3.32000304,5.22378259
3.68018839,4.11412575
4.02183732,4.04454458
3.78040778,4.89801983
3.64064043,4.74451619
3.9962511,4.164779
4.52848488,4.66459685
4.30601744,4.84429465
3.28153642,4.07838185
3.45114623,4.24443861
3.36717569,4.93710688
3.80010126,4.7448042
3.58150804,4.21261714
2.87771249,3.57015123
4.68642801,4.59178749
3.95272189,4.19967137
3.3447041,4.48146522
3.01796578,4.55907216
4.47217339,4.04392741
3.34176734,3.96399289
3.48407771,5.47092448
3.62009445,5.25822215
3.54539871,4.65495619
3.56688432,5.3841385
4.5986317,4.94751683
3.68065305,4.21486609
3.47138099,3.96902884
4.39060616,3.70255955
5.20577915,4.71014759
4.31235026,5.23165377
3.8171671,3.66615152
3.22971077,4.6124175
4.53122799,4.81633093
3.61320325,4.51711618
4.06761986,4.63707584
4.09848502,4.89601902
3.9413553,3.97238594
3.68751394,5.03954491
4.10578124,4.79359838
3.64808821,4.45971937
4.42934312,4.60997626
3.99521646,4.41003522
3.32293024,4.72353414
""",
"""A,B
4.48575454,4.06003914
4.18785696,3.72749195
3.57681779,3.48427821
3.17493978,3.69692006
4.45505692,4.07928401
4.34021694,5.05845043
4.2703307,4.78488014
4.14549077,3.6456306
3.86937097,2.84488802
4.00398352,5.03397361
2.94631972,4.36373868
4.37516171,3.55819825
4.62786694,4.60939259
3.02042425,3.26287846
3.54861361,3.53211984
4.02814343,3.84626373
3.21028851,5.09535376
3.48601695,3.54442599
4.77000963,4.56457272
3.88846166,4.98430156
4.74167038,3.27933179
4.29016547,3.45407017
3.77016318,4.72605548
4.14714829,4.65676215
3.8014867,4.09130739
3.70793191,5.67704985
4.42312955,5.10425733
4.05768773,3.68198719
3.37892227,4.65110151
4.2768868,4.71021399
3.73677243,3.01248892
3.03116992,4.09886368
2.83945327,3.22372193
4.29908675,3.84442884
4.19997175,3.57235843
5.11207709,3.02821202
4.40645407,5.09334923
3.18366357,4.62634397
4.48053257,5.7748631
3.80000446,2.78969832
4.16794194,4.2936841
3.77280581,4.46085113
4.89277799,3.93686918
3.19164366,3.84183562
4.15345466,7.29046658
4.04733962,4.77001085
4.556619,3.63023514
5.24130769,4.48595927
3.78440262,3.44389926
3.76215769,3.6199171
3.65512891,3.75355703
3.63601645,5.5084203
4.20331478,4.05990742
3.86876997,5.96255189
5.21413081,4.09467878
3.80989631,3.62364188
4.28798904,3.9144669
3.92286296,3.59349795
3.47235961,6.63039098
4.85877502,4.0555692
5.18474919,3.34282896
3.97832364,4.05063558
3.15076941,4.271239
4.95383058,5.21282145
""",
"""A,B
4.87709868,5.55540906
5.61024316,4.35890146
4.44717785,6.38027551
4.34899463,5.07270699
3.90677112,4.80447134
4.13660559,4.72452017
5.65001144,5.83092061
4.1271722,5.37717537
4.5505337,4.92238203
4.43442421,4.27553676
3.68711877,6.37740641
3.72614664,4.69961791
4.33589086,6.31035551
5.21963362,4.35440847
3.90713296,4.23923198
4.0522942,6.49624542
3.87171706,5.85762939
4.11326696,5.67985186
4.28188956,4.32795578
4.27591919,5.48166411
5.75900339,6.21310871
4.65852024,4.53625517
4.27382433,5.14470381
4.9629233,4.7672318
4.37559357,6.36862899
4.28823911,6.45157426
4.05245057,6.18229083
3.89478249,5.46199375
4.23894945,4.60968777
4.4297378,4.79635249
5.8074991,4.51449529
5.90163203,4.42687361
4.46661123,5.89702751
4.244591,4.46848611
4.15663523,4.22944595
4.28812451,4.32920915
4.64102214,4.2469233
3.9560809,6.14549587
5.64540701,4.3998568
6.23434,5.43418414
4.55878446,5.9945673
4.25521836,6.03348913
4.73881859,4.57523576
4.42848185,5.036863
5.0309058,4.36555112
4.59343751,5.02522106
4.00099349,4.91088541
4.45089005,4.14551686
6.04803589,4.71532402
5.86390659,4.22198598
5.6832307,6.56295332
3.97877483,3.97098851
5.53010481,5.01938393
4.7931104,5.95981707
5.7750896,6.26463843
4.13891107,4.02583138
3.87844745,4.04988251
4.48083608,4.4209567
6.16720898,6.48405106
4.09882961,5.83627153
4.14028304,4.77067064
4.13817259,5.78334116
4.48006006,5.69456433
4.28971109,5.96100525
5.37898395,5.03962321
4.3268465,4.66234095
4.25694867,5.22148296
4.34142756,5.74856651
4.02927644,4.4966572
3.72225667,5.74827206
5.64620845,5.10363121
3.67804766,3.84014486
4.23138171,4.51682661
4.08291189,4.00195548
3.86219806,4.50532435
3.71926127,5.88847553
3.83685352,6.43379829
3.91008702,6.2936109
4.600393,4.61216885
4.23591409,4.09287824
"""]
if __name__ == "__main__":
    main()
