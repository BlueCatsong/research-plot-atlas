"""优势概率矩阵  /  Probability of superiority   ·   prob_superiority
计算各组随机观测胜过另一组的比例，平局各计一半
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_prob_superiority.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   mist   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
        "palette": "thermal",
        "rows": 48,
        "cols": 4,
        "seed": 2094741432,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "mist",
        "rows": 64,
        "cols": 4,
        "seed": 1708287490,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "tide",
        "rows": 80,
        "cols": 4,
        "seed": 315971220,
    },
]
KEY = "prob_superiority"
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
3.48501011,3.92336007,4.64952645,5.64798246
4.66223447,4.01899986,4.20817256,6.11231099
3.52304073,5.22609109,5.06050933,4.88819555
4.15453598,5.17268904,5.35974934,5.69679
3.59903646,4.29928136,4.92349862,5.7745667
3.76126746,4.39619261,4.95845546,4.60808141
4.13005528,4.27209336,4.12871447,5.31925749
4.78515957,4.11202296,5.53733111,5.1289488
3.4243416,4.39773198,5.20853209,5.27941728
3.94108218,4.91262038,5.45912887,5.53535583
3.69798117,4.67303947,5.68107398,5.50058835
3.78640556,4.17373093,4.96769811,5.78795401
3.18308624,4.05869278,4.67390929,4.85599812
3.55585702,4.37748069,4.04683792,6.37379299
3.93888492,4.97774695,5.25612149,5.47520093
3.81258186,4.2278382,5.15159804,6.07586192
3.28430713,4.42793021,5.58331209,5.04916466
4.24674681,5.29633379,6.15145903,4.2054063
3.86036961,4.94269785,5.26814075,6.56295904
3.34649795,3.62415487,5.79908326,5.98381995
2.85403563,4.09129522,4.03819246,5.53335201
4.21775488,4.13443983,7.55184087,6.34875471
4.82929711,4.40122508,5.10083334,5.28414408
4.11358388,5.00569196,4.15814697,5.44560404
3.68764488,4.60296587,3.9968195,6.17406423
4.53015563,4.27900743,6.0262772,6.49008676
3.45362322,4.71941645,5.75529312,5.2523597
3.78017928,5.29108272,4.3084084,4.74410708
4.40712,4.07699104,4.96290789,5.85630043
4.72343821,3.94461906,4.83146647,5.84596627
2.8043794,3.77112455,5.26507266,5.37215157
4.53389882,4.07586078,4.21185738,5.86364805
4.26893312,4.63648292,5.92493913,6.04349545
3.82786277,4.64234231,4.99285164,5.71563046
3.53439722,4.28971905,6.09888138,6.17137243
3.90432959,4.5430604,5.09979566,6.26881002
4.33132769,5.36108529,5.63737727,5.42676888
4.16009754,4.36605818,5.09956007,5.47808627
3.94631907,4.13325517,5.42701704,5.416888
3.90045935,4.20707091,5.77433444,5.30134986
4.39482698,4.18503646,5.09822878,6.62345534
3.50145111,4.20270511,4.63251502,5.2525956
4.78585862,4.62552862,5.56886551,5.93185979
4.32548916,4.70104495,5.48039637,4.87063115
3.92321744,4.72956693,5.78448723,6.00110123
3.02520155,4.34068139,5.67551144,4.41010072
4.6516932,4.38749534,4.77074627,4.97026179
5.38301664,4.48947612,4.57273376,6.06384375
""",
"""A,B,C,D
3.40710519,5.78719532,4.64041513,4.14569049
3.59371114,2.86032786,5.17141865,2.79872994
3.83651297,4.64458925,3.99056435,4.40395167
3.58426332,4.51523914,4.56564136,5.43100181
4.41493451,3.92312798,5.15422334,3.78574424
3.52682285,3.84641127,3.77006329,3.2358521
3.72179031,4.11836786,5.41733937,4.73203857
3.31285229,5.85818554,4.52333578,7.0083923
3.77223463,4.30742562,4.83162948,4.39693245
4.52848175,5.1427854,3.90260656,4.45656221
3.3849865,4.55641825,4.1446126,4.27879587
3.67488377,3.99775783,3.92037198,4.00879464
4.0059157,3.7747962,4.93425259,5.02507935
4.14121902,4.7457656,4.38961814,4.66684782
4.05544844,3.41252346,4.66026899,3.55861869
4.26911648,4.70088529,4.63280583,4.55440678
3.35621329,3.99562678,5.83444353,5.30005652
3.59986128,3.53893672,4.24858776,4.71784887
4.46927587,4.00986082,3.59963508,4.14588766
4.18486661,5.25849496,4.68758451,3.27234198
3.27299408,3.39079231,4.02853641,4.81329795
3.46351248,3.89692213,4.88836827,3.93547914
4.53664582,3.92496628,4.71420478,3.6196868
4.856179,4.62336782,4.89141174,5.65279331
3.87754734,5.48005661,4.15626529,4.23564975
4.07859964,3.80515117,6.5733805,5.35862133
4.09512127,4.10916114,4.50783943,4.47536702
3.40812965,4.42008961,4.42119765,4.48208842
3.68997159,4.26752354,4.55363372,3.88361852
4.41605208,3.56126465,4.28968733,3.66473701
4.06099128,4.01962077,4.12762501,3.47523864
4.42141746,4.16654584,4.64271132,4.8910828
3.66255586,4.13817665,4.33223476,4.34526909
4.46837333,3.4806862,4.13608851,5.61093555
4.41490911,3.4896336,4.80689954,3.63748785
4.03005166,4.66050964,5.32830803,4.2674911
4.36656661,3.54488492,3.90215259,4.53669811
3.74079059,3.02389926,3.55791639,4.3098083
4.08340455,3.34416418,4.15672495,3.5790108
5.09594554,3.61792962,3.98702048,3.39561123
4.12948509,3.64239859,6.36628416,3.06397016
3.70709881,3.82682737,2.86352613,4.66050724
4.26272311,3.91227554,3.69020444,3.89588095
3.57435833,3.67355402,5.35847247,3.94815749
4.22121226,5.38729618,5.60885875,5.58359688
3.51484495,4.20170491,3.78781407,3.32312506
3.05467302,3.76506208,4.1436136,3.46671685
4.23412994,6.8373007,4.73634584,3.96466714
4.5685886,3.30424839,4.52357795,3.59149229
3.41796074,3.20794781,3.93708601,4.77151172
3.3373736,3.21506314,4.36028863,4.75651875
4.02891475,3.23299935,4.56227679,4.18150303
4.31716335,5.50076891,4.03328276,3.80419544
3.02140714,3.73046932,4.10346805,3.67747393
3.0873944,4.38014096,4.02839937,6.76222954
3.74590175,3.69085889,4.57970866,5.93275558
3.92048704,6.10351452,3.86334286,4.78178734
3.73980228,4.33777011,3.88210095,3.69725048
3.7620243,4.00285475,5.75839984,4.69470859
3.59503352,4.46132982,4.40238545,4.74913843
3.46263907,3.86623917,4.52742784,5.0174432
3.11130567,3.63346824,4.46301302,4.98740917
3.61168805,4.61840754,4.88775262,3.41451557
3.73424863,3.85079332,4.29240402,4.96941246
""",
"""A,B,C,D
4.22614846,5.28619798,5.74472225,6.83387741
4.49830474,4.92656781,6.20999503,6.30070587
4.15695055,4.24745698,4.65068421,5.12740389
4.2424469,5.63291343,6.47121811,4.70122161
4.17871137,7.08623474,4.29107956,6.29139557
5.87115482,6.04250609,5.89041824,4.18758755
6.01359175,5.39588229,5.08626624,6.47553018
4.62236863,4.03426209,4.55397212,4.63802025
4.43407371,4.67341919,4.95656833,4.72921093
4.16120634,4.37681224,6.64680557,6.26707617
4.14644596,4.53389968,3.943503,5.19815806
3.95356274,6.05700018,5.74353465,5.48360711
4.69629662,4.79830924,5.49457956,5.09046543
5.57026285,6.51412649,4.58514624,6.52462953
4.07007651,6.5358258,5.19250956,5.35341997
4.06346591,5.15851437,7.15138849,6.52370285
4.67675855,6.70098996,4.54871972,5.01905645
4.02150022,4.46355929,4.42915238,4.92449288
5.78928836,6.17843176,4.45706543,4.97568478
5.76128913,4.14230315,4.95137757,5.19745293
4.2530774,6.01457563,6.17607221,5.57520394
5.85423512,6.09759423,6.00265459,4.9162485
4.41882199,4.75873985,4.40691559,4.93242796
4.3694615,4.51478138,4.49630502,5.05974546
4.22511705,5.16653739,5.30335606,4.81291979
4.34697292,4.56048283,4.46645186,4.8794518
5.72033197,4.88443566,5.84604225,5.22612076
4.15585088,6.3937304,4.84062173,6.62491583
5.69086761,5.0803185,4.40763766,6.55521384
4.43441656,4.82069395,4.9093078,6.51139309
4.3545708,4.1677783,6.54440462,6.76025415
4.33368148,4.49081378,4.69963227,6.52728685
3.94625381,4.49247156,7.47378936,6.45442625
4.32803319,5.96328309,5.94646222,6.41370833
3.86441359,4.26905093,4.88952951,6.88001168
4.5251517,6.62500116,4.70817267,4.94392827
4.4325513,5.96376666,6.48293392,4.99722555
4.81493429,5.88888668,4.32267274,5.11475206
4.06826671,4.79121196,4.66550816,5.25280039
4.4432522,4.80405328,6.94293239,6.68714585
4.35596161,4.84666704,6.77945422,6.34380693
5.82595937,6.27194639,4.2266537,4.94720791
3.87977015,6.18352028,5.51754769,6.36971554
4.79510951,6.18675878,3.59905781,6.44973686
4.53856922,4.69066771,4.57214727,6.5351543
5.68912468,5.58309182,4.73252867,5.17164185
4.63095522,5.9072344,6.01351538,6.72073492
4.50936873,4.14223454,5.7134688,6.23807277
4.70775453,6.09075915,5.85464658,6.47262589
4.41500656,4.47515728,4.60000533,4.72613529
3.65194768,4.51582012,6.61983161,5.34039144
5.82069863,5.90627478,6.89266664,4.93939844
4.42486597,3.9231675,6.26382208,6.27462492
3.89853756,3.88241554,5.94951253,6.36507035
5.84521425,4.89084929,5.17873323,6.63257882
5.52629849,7.18354313,6.66537297,6.80200721
4.39959889,6.48145171,4.99181264,6.98733152
4.17734033,4.57139505,5.41535388,6.61119366
4.34438869,3.70123307,5.23898562,4.63892168
4.12188337,5.27944664,6.48208697,6.641287
4.35962237,5.94101122,6.14721809,4.90529947
3.84214841,4.39229551,5.4633644,4.66011196
6.37629048,4.67494015,4.84417744,6.32669365
5.74220733,5.16433689,6.77543742,4.95539793
5.63551408,6.19679172,4.62136087,5.1755624
4.73665451,4.65705138,6.72897222,6.54998301
4.30667561,6.4866354,4.13166116,6.60580928
3.613,6.97258293,7.39734226,6.5751203
4.52647782,4.41544178,4.45791703,6.27293518
4.67363058,4.61009644,5.90155962,5.06843935
4.45403227,6.34268345,6.06787888,7.08267889
3.80037549,5.10265437,4.17674566,4.95256042
4.46904464,5.97938311,5.61003623,6.60741516
4.35583259,4.77291465,6.17198432,6.63229053
4.12706787,4.76185797,5.08493901,6.21428751
4.79444604,6.20639936,6.96991217,5.05879485
4.11184747,4.16036726,6.1901373,5.16665849
5.46142052,4.23312633,6.32055032,6.20851612
3.9334355,6.17970626,4.18092987,6.58814609
4.40124206,3.99746138,6.49119219,6.35942167
"""]
if __name__ == "__main__":
    main()
