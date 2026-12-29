"""位置与离散度联图  /  Location and dispersion   ·   variance_profile
对比组均值、标准差及中位绝对偏差
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_variance_profile.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html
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
        "palette": "ember",
        "rows": 48,
        "cols": 4,
        "seed": 1077351963,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "mineral",
        "rows": 64,
        "cols": 4,
        "seed": 1497253793,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "thermal",
        "rows": 80,
        "cols": 4,
        "seed": 775518007,
    },
]
KEY = "variance_profile"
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
        if KEY == "lorenz":
            if D.min() < 0 or (D.sum(0) <= 0).any():
                raise ValueError("Nonnegative observations required")
            t = np.linspace(0, 1, n + 1)
            a.plot(t, t, ls="--", c=grey, lw=1)
            for i, z in enumerate(D.T):
                w = np.r_[0, np.cumsum(np.sort(z))] / z.sum()
                g = 1 - np.sum((w[1:] + w[:-1]) / n)
                trace(a, t, w, i, h[i] + f"  /  G = {g:.3f}", False)
            legend(a, 2)
            axes_label(a, "Cumulative sample fraction", "Cumulative value share")
        elif KEY == "prob_superiority":
            M = np.empty((m, m))
            for i, z in enumerate(D.T):
                for j, y in enumerate(D.T):
                    e = z[:, None] - y[None, :]
                    M[i, j] = (e > 0).mean() + 0.5 * (e == 0).mean()
            displayHeat(f, a, M, div, "P(row > column) + 0.5 P(tie)", [0, 1], "%.2f")
            tickText(a, h)
            tickText(a, h, True)
            axes_label(a, "Comparison group", "Focal group")
        else:
            a, b = panel(f, 1, 2)
            ix = np.arange(1, m + 1)
            a.errorbar(
                ix, D.mean(0), yerr=D.std(0, ddof=1), c=P[0], fmt="o", ms=6, capsize=5, lw=1.7
            )
            b.bar(ix - 0.155, D.std(0, ddof=1), width=0.30, color=P[0], label="SD")
            b.bar(
                ix + 0.155,
                np.median(abs(D - np.median(D, axis=0)), axis=0),
                width=0.30,
                color=P[1],
                label="MAD",
            )
            for ax in (a, b):
                tickText(ax, h)
                ax.set_xlim(0.5, m + 0.5)
            axes_label(a, xl, yl, "a)  Mean ± SD")
            axes_label(b, xl, yl)
            legend(b)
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
2.94610366,4.29655677,5.3707404,4.73138677
4.08978744,5.27913201,5.76248785,5.07169544
3.20100173,3.75197296,4.44459907,4.74787131
4.06539154,5.03780905,6.20027691,5.95567072
4.53333192,4.49168247,5.70729037,5.82704179
4.00868878,3.91177774,7.07087267,6.39585337
3.52508557,4.28325395,5.55754538,6.09148725
4.44724943,4.56758369,4.59810781,5.55735624
4.34195572,4.7614211,5.55146663,4.50770445
3.14906381,4.21016323,5.64866514,5.20556227
3.88390418,5.49042249,3.75035976,5.12061404
4.25241078,4.96460101,3.18030464,5.63721918
3.3002747,4.36104091,4.26509569,6.22849102
3.53384632,4.4807651,5.98556331,5.70366052
3.32587632,4.35770919,6.37799226,5.36757655
3.87479508,3.84547238,5.09435587,6.19525037
3.63447242,3.80346194,5.68331172,5.46903579
4.3193748,4.70867499,4.95493457,5.19218704
4.08194135,4.26151399,4.76773569,4.80555502
4.2623308,4.43759526,5.20494477,6.20139933
3.18419938,4.4173799,4.50446234,5.79594923
3.84299528,4.07256739,5.55736619,5.84473516
4.54067455,4.78072855,5.32522427,5.22673034
3.57404379,4.17414095,3.25390572,5.69651324
3.95830187,5.34023704,4.32250125,4.68890351
3.88706461,5.34489773,6.0485429,5.77045285
3.84591602,4.01018682,4.62607724,5.28656949
3.74310842,5.04907309,4.01913099,5.30391599
3.20526578,4.3029396,4.43932694,6.32132474
3.81718876,4.98045003,5.27772777,5.67564892
4.03781348,4.53857036,4.56767989,5.67855169
3.2476702,4.71074579,4.54624992,6.16687654
3.9184352,4.99033277,5.26108307,4.97857599
2.93421068,4.52827114,5.45287284,6.3562053
4.00707862,4.67528995,4.750155,6.10449385
4.17898314,4.34230894,6.13873322,5.86055006
4.29437942,4.49164638,5.6695598,6.04725928
3.39467909,4.9352604,5.10866272,5.40825711
4.47183623,4.22309134,5.87222208,5.04033472
3.68043678,4.19120272,4.8421535,5.09986235
4.070102,4.05996346,6.0652829,5.35653218
4.7233542,5.02122528,5.04704469,5.9532487
4.35846179,4.63244932,4.42584975,5.43549934
3.5770068,4.29084635,5.91687483,5.52557374
3.41503884,4.77433469,4.71548343,5.3243088
2.96941333,4.72335059,5.8648024,4.27707251
4.85030335,3.97103884,5.23982809,5.9633406
3.79014537,4.25892799,3.91405019,5.97142337
""",
"""A,B,C,D
3.25890392,3.4575624,5.99665671,5.18931822
3.50390349,5.76396277,3.97512378,4.85132447
3.81155115,3.92137992,4.61624405,4.54476321
3.579766,4.90979742,4.64672039,4.4707114
4.84564069,3.52751376,6.4754976,4.74887349
3.53309252,3.97468886,5.29185511,5.8160498
4.82130443,3.71861719,4.74637178,4.30957147
4.22179073,3.46645474,4.2003445,6.47414712
3.8131026,5.89793561,5.1434268,3.4148014
3.67532277,6.05465796,3.55962382,3.6966366
3.66994505,3.39254313,4.05690858,4.74897814
3.53783088,5.1263989,4.92117265,4.06783288
4.10869577,4.41629666,3.6123431,4.4684073
3.83465128,5.16106158,4.30493266,3.80048212
3.90318156,5.30112086,4.31853414,4.67920803
4.59271662,5.48650526,4.75149229,5.74886682
3.62208561,4.65814757,4.4555946,4.4510391
4.22833186,6.16543772,5.07544862,3.08772887
4.28102468,4.61136233,3.82328847,3.80072381
3.28181762,4.7544011,4.54751011,4.8956656
4.21971141,3.30823196,4.72931541,5.20538524
4.28114563,3.74017802,5.11251462,3.95746516
4.14631143,5.50113565,3.9253652,5.1565011
3.91291044,4.5438462,4.85858077,5.12794045
3.81127747,3.78504041,4.27528203,4.85601982
4.22609762,4.61940928,3.99457439,4.86516019
4.32485051,4.48327937,4.92540012,5.48431333
4.60336032,3.81645386,4.39164082,3.99493121
3.21545848,3.97619033,4.64360162,4.5249738
4.25258102,5.46192483,3.98866731,3.49320788
4.05437092,5.84294871,3.30406731,4.13787676
5.31159875,3.87206937,4.4120358,5.80772545
4.58873642,4.64040372,4.31384272,4.66390141
3.64940677,4.74356673,4.81268281,6.21501568
3.40286157,3.65159377,4.19710395,3.92431931
4.82898739,3.32168959,3.83524197,4.7826127
3.46872078,4.61774581,4.51694102,5.8291756
4.28156875,4.8288813,3.76747356,4.75972932
3.45530332,3.39230951,5.44124866,4.44382145
4.11172822,4.61795038,4.41335673,4.05455378
3.91842353,3.83243558,3.65815067,5.14185122
4.01493845,3.39277702,5.17613614,6.98218174
4.3548437,3.29142671,4.37032759,4.25962451
3.47179417,4.62752244,5.17820353,5.0759789
4.0720109,3.81389076,4.13261835,5.35338976
4.16423223,4.27698078,3.95748089,3.39496445
3.59620985,4.98973612,4.00106553,5.00510259
4.21803856,6.7019416,4.2025265,6.26734338
3.79862579,3.72461669,4.30631074,4.08335618
4.18874491,3.4627257,3.50950394,3.79216004
3.44317099,3.95084748,4.2553401,5.21468158
3.21410656,6.83257999,3.59950742,4.09925798
4.1083608,5.39486213,4.92071438,3.14261243
4.16265839,5.31091072,5.0850867,4.01681638
3.74624977,3.33246672,4.17964629,4.47471997
3.55274768,6.70047733,4.34951442,4.6096563
3.70680968,4.40533699,4.17980557,5.26022791
3.95126849,4.54080717,3.87548526,4.39431265
3.93471822,3.82250085,3.46808601,4.36958709
4.54146145,3.2628309,3.33051302,5.0046963
3.21605968,3.38600922,4.07363015,5.03955746
4.25172889,3.66448608,4.38902076,7.28687873
3.88222871,5.80703144,4.13338401,4.32657163
4.26645956,5.41327411,4.8524189,3.9791381
""",
"""A,B,C,D
5.73848774,6.32840864,6.55261864,5.01655521
4.86630361,4.38250069,4.21690049,6.25122146
6.02341454,6.13480915,4.86781223,5.18524387
3.85635085,4.32938505,4.68559933,5.04975756
5.95137304,6.4411542,4.47090055,6.21158279
5.65319567,4.94983426,3.99287654,4.78173246
4.38298147,5.81950103,6.59806199,5.06958965
4.57178834,5.40948025,4.95171513,6.42357104
4.06935295,5.30281078,6.46738276,6.85135879
4.22532366,4.51295187,4.713176,6.97430389
5.83906996,4.20361698,4.39893883,6.66273403
4.18521549,4.68033524,5.209662,6.37509046
5.74279566,5.2475152,4.08895349,4.8286189
4.33964758,4.51795333,3.86662425,4.42166365
4.14863763,4.9644144,5.6508201,6.49367643
4.02066432,4.49016075,4.45004363,4.66214859
4.62273263,5.80459508,4.67296409,6.45995905
4.25415093,5.10773581,4.21368174,5.24105699
3.9664347,4.30579674,5.9429646,6.69369483
4.60589685,5.45609081,4.06080183,5.2558244
3.89298165,6.29392831,5.9446581,7.50257869
4.11534028,6.50723599,5.71089011,4.81011708
4.43832995,6.8650487,6.39849995,4.88847758
4.39538807,5.52657345,5.09860953,6.70936205
4.6947001,4.13386453,6.4651472,6.24596998
4.17589521,6.10474389,5.87238921,6.90971702
4.03699119,5.8658889,5.76114346,6.37557059
4.12504049,6.43281855,6.02892952,5.05312125
6.35058678,6.59303927,6.39458397,6.6690119
3.83487134,4.81731112,4.3720046,6.52629954
5.63725349,3.95755769,4.92553714,6.64963374
5.73008733,5.74747382,6.61192333,6.48198235
4.59399003,4.14087202,5.78277131,4.90444492
4.40993867,3.86148849,4.54017604,6.18353566
3.78533641,6.19755086,4.63156817,5.21571395
5.71974802,4.49462354,6.55364892,5.24380562
3.99425951,5.62862999,6.5058122,6.31908815
4.09563258,4.82190173,4.9900294,6.55252987
3.75055732,4.57359913,4.87223469,6.30247458
5.38411003,3.75961529,5.57421664,5.06473087
6.010466,4.36819115,4.93253367,6.46594519
4.37689541,6.1176091,7.03524037,6.79392977
4.39591701,6.05377746,4.91706524,4.94986939
4.35225368,4.90665602,5.16777335,4.95724332
3.89630358,6.81051409,5.36075546,6.53848436
3.9034044,6.39784277,3.84981573,6.62709759
3.91406691,6.29424022,4.37943081,4.7037556
3.93452399,6.21368711,4.95149967,4.80881222
4.58183018,5.53852385,4.72775641,5.02232053
4.5782805,4.13493956,6.32311166,6.87875646
5.93688231,6.71493333,5.15105648,5.03941857
3.86659903,4.65810998,5.26051984,4.48384373
5.65925693,5.41840244,4.69585362,5.24724063
4.13695704,6.10530761,6.29818589,5.2232829
4.42661601,5.85259211,4.4109866,7.32341506
4.62737766,5.11970275,5.67431574,6.65323458
5.53789341,4.69119942,4.91650207,6.62591739
5.53700173,5.9718799,4.60192696,6.49805741
4.35321674,4.98381467,5.6163985,6.50613309
4.23876478,4.64049584,3.62555422,6.90045649
4.73728123,4.00291581,4.41907691,6.46156376
4.3962836,5.36481956,3.99001737,6.33250831
4.41549152,4.34177802,5.12974187,6.6535625
4.199354,5.63427275,4.86724835,6.23691988
4.35788515,6.3093075,7.22888139,6.52894114
5.84238418,5.72815384,5.56934855,6.47771897
3.95715423,5.74549158,4.35181738,6.42138387
4.3520374,4.42556305,5.58791809,4.84572428
4.35163666,5.92013001,3.93205918,6.53703551
4.23416082,4.97003138,4.66933908,5.21167067
5.76408196,4.1060565,5.53942537,6.5017893
5.29281231,5.2042119,6.03583049,6.34990209
5.9142783,6.28739406,4.6902411,4.91572255
4.09564006,5.71072729,4.16205408,4.56691205
4.15310994,6.36539474,4.39668405,4.64821695
5.5774549,6.20488604,5.40217974,5.27055469
3.90016133,5.71047522,6.35656757,6.38647639
4.18238565,4.12496218,6.26270104,4.81629531
4.2941124,4.62181525,3.98626044,6.61740484
4.48147003,6.12695974,5.44474233,6.62402309
"""]
if __name__ == "__main__":
    main()
