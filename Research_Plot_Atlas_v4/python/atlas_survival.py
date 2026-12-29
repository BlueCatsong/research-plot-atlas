"""经验生存曲线  /  Empirical survival   ·   survival
无删失寿命/超过阈值概率
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_survival.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://matplotlib.org/stable/gallery/  ·  https://seaborn.pydata.org/examples/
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
        "palette": "wash",
        "rows": 48,
        "cols": 4,
        "seed": 2002065384,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "balance",
        "rows": 64,
        "cols": 4,
        "seed": 1851541074,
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
        "seed": 425424580,
    },
]
KEY = "survival"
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
        if KEY == "ecdf_delta":
            gridx = np.unique(D.ravel())
            cdf = np.array(
                [np.searchsorted(np.sort(z), gridx, side="right") / len(z) for z in D.T]
            )
            delta = cdf[0] - cdf[1]
            idx = np.argmax(abs(delta))
            a.step(gridx, delta, where="post", c=P[0], lw=1.7)
            a.fill_between(gridx, 0, delta, step="post", color=P[0], alpha=0.13)
            a.axhline(0, c=grey, lw=0.85)
            a.scatter(gridx[idx], delta[idx], s=55, c=[P[1]], zorder=5)
            axes_label(
                a, yl, "F(A) - F(B)", f"Maximum absolute gap   /   D = {abs(delta[idx]):.3f}"
            )
        else:
            for i, z in enumerate(D.T):
                xx, yy = ecdfPoints(z)
                if KEY == "survival":
                    yy = 1 - yy
                if KEY == "ecdf_band":
                    eps = np.sqrt(np.log(2 / 0.05) / (2 * len(z)))
                    band(a, xx, np.clip(yy - eps, 0, 1), np.clip(yy + eps, 0, 1), P[i], 0.17)
                trace(a, xx, yy, i, h[i], False)
            legend(a)
            lab = (
                "Exceedance probability"
                if KEY == "survival"
                else ("ECDF with 95% DKW band" if KEY == "ecdf_band" else "Cumulative probability")
            )
            axes_label(a, yl, lab)
            a.set_ylim(-0.03, 1.03)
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


def band(ax, x, lo, hi, c, alpha=0.2):
    return ax.fill_between(x, lo, hi, color=c, alpha=alpha, linewidth=0, label="_nolegend_")


def ecdfPoints(y):
    val, count = np.unique(y, return_counts=True)
    p = np.r_[0, np.cumsum(count) / len(y)]
    return np.repeat(val, 2), np.repeat(p, 2)[1:-1]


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
4.28873156,4.34307977,4.44494051,6.21516892
3.97495557,4.3541271,5.965946,5.22573241
4.45284467,3.86302069,4.88169438,5.6734288
3.61139519,4.38977855,4.72184031,5.43091457
3.67283726,4.30113633,4.61538149,5.97077302
3.81907711,4.51021744,5.45931218,5.96648364
3.48507208,3.97583482,5.36055727,5.56230192
4.03945858,4.52557305,6.26677553,4.24429386
4.35495114,3.91109478,5.40420349,5.03769449
3.71022815,4.56434342,5.31767635,5.04493461
4.4884726,4.19690605,4.22217825,5.70286514
5.25364626,4.01674645,5.19913256,5.23980943
3.03538864,4.94254555,5.69615077,4.77920727
4.04485737,4.53553145,4.80513706,5.58290125
4.69439747,4.77574379,4.936426,6.72775148
3.51253062,4.90118247,3.35182124,6.12096724
4.53124276,4.78747736,4.13763663,6.4934373
4.88052915,5.08999931,4.25989665,5.76111431
4.70133388,4.72907731,4.98702085,5.24246075
3.89278149,4.30398255,4.31674374,5.21913176
3.42923751,4.3013777,4.86230037,5.33333925
4.0325619,4.50014513,5.59976054,5.52428077
4.16447924,4.85567345,5.71909488,5.88129961
3.50960618,4.97616001,5.65550962,6.4696189
3.814267,4.94727329,5.73841592,5.29124866
3.9052444,4.70391253,4.59097565,5.33529541
3.61307104,4.76115928,6.18039367,5.01362305
2.65240189,4.76816848,5.72028809,5.6738273
3.49240942,4.20402052,3.90150998,4.28206916
3.95887949,4.15358917,4.31791021,6.124622
4.3246516,4.80663579,5.4215553,6.12382257
4.22412092,4.36592129,5.09400442,6.02210663
4.32570478,4.73821357,4.7961605,5.84320359
4.5614321,3.67082245,5.40259414,6.09518135
3.74185133,3.79063051,5.2541962,6.12034058
4.10867386,4.61436595,5.6511008,5.90900585
3.25522958,4.3812441,4.95835023,5.24258746
4.12925693,4.33658657,4.81848475,6.32125306
3.29645245,5.48291256,5.19607828,4.90099476
4.89277656,4.33735887,4.6242394,5.35684913
4.33572139,4.67349172,4.06542016,5.96913428
4.3999328,4.50410481,6.08156238,5.98661096
4.67169065,4.30759784,4.88614509,5.88102302
5.6568246,4.7543132,6.38145772,5.21064555
3.80027823,3.32708408,5.35365319,5.86190927
4.1780939,4.17848106,5.01566073,5.63109878
4.74244139,5.10809014,5.30729584,5.81438256
4.4298357,4.87515088,6.08296524,5.78620888
""",
"""A,B,C,D
4.24325565,5.56298115,5.83673354,3.88024825
3.49336132,3.8084432,4.14358285,4.48671371
4.53679915,4.48690186,5.6301586,4.34614807
3.72474161,3.83323234,4.36807833,5.79820496
3.78357522,3.69156512,5.62386321,6.2052019
4.22644916,4.06762984,4.87114002,3.7364738
3.57598926,3.73364995,4.66453186,4.47094402
4.03742321,5.79694704,3.69444068,6.24979721
3.71055934,4.2109339,4.10173486,3.48478854
4.24775,3.65161351,4.16501587,4.46445272
3.43864784,3.26099651,4.89397647,3.85034925
3.34929932,5.34245449,4.10934314,5.01041999
3.57472881,4.27449327,3.75829927,3.6322474
4.45931113,4.91592226,5.1922656,3.70901622
4.7846062,2.95899258,3.81542919,5.90722063
4.07560371,4.32736817,5.01417035,3.96777777
3.25335917,3.92518916,4.4218502,4.16949039
3.61388104,4.23641841,3.98453752,4.64819194
3.54698072,4.64850659,4.21190291,6.33799611
4.32785203,4.91800089,4.67973391,3.42180964
4.11743541,4.071158,4.60479216,5.5370762
3.92229218,4.26996516,5.0930299,5.51748524
4.27391731,4.76008119,4.68851106,6.27833692
3.74946349,4.10127261,3.51633562,4.33694472
3.6399466,4.59735741,4.19556757,5.51790291
3.84579641,6.15626935,4.19600754,3.94520121
3.16587551,3.43202553,3.71243046,3.93184865
4.16447279,3.54764612,5.39844386,4.14406033
3.40708286,3.67872086,4.37596576,3.8852369
4.76696903,3.33814353,3.87205515,3.84412899
3.64487985,3.18692668,5.30944043,5.51479202
3.6178133,4.32277855,4.19195434,4.1898095
4.28438606,5.11355293,5.16309055,4.83542653
3.82164872,7.1166133,4.38837037,4.11589058
4.37097794,3.55700848,4.04418291,3.50062329
3.82010648,3.94624176,4.6513225,4.74988298
4.4939977,3.86074833,4.51819904,5.84138191
3.43153832,4.04958773,3.4023738,3.52366484
3.73772938,3.52064632,3.68056114,4.46381151
3.15488628,4.40670134,4.99099529,3.53732149
2.98510347,3.96783256,5.22017178,5.97814049
3.91536644,6.38283756,3.65665166,5.16350824
3.31064174,5.66138585,4.51228701,6.80035559
3.44007798,3.50118139,4.35792744,4.90792826
4.45094027,3.35265284,5.35841282,5.8064826
3.85807125,5.06393132,4.08061335,3.874013
3.21166684,5.48836503,4.59279328,4.54194658
5.1954357,4.76617361,5.64329946,4.14610915
3.60913198,3.77286583,4.12569709,4.54616497
3.85729643,4.90091711,3.94000323,4.6326127
3.80774994,3.54540842,4.12539815,3.51807117
4.29447209,7.32474847,5.37527326,5.30315398
4.24469877,3.94857526,3.9158115,4.88544941
3.95574567,5.01946118,4.05117059,4.5985795
3.66020466,3.98080575,4.70554024,4.01483782
4.0441068,4.17213576,3.79826274,4.46390138
3.74334402,5.37241573,3.42357185,4.76638165
4.08925516,5.50213675,5.19095813,4.10703729
3.8236206,4.34490702,3.90265517,4.4441152
4.09399643,3.57974146,4.68589113,3.38681677
3.81697037,2.57721824,3.70553131,4.44862254
3.54214519,4.13186667,4.47540331,3.6093127
3.43497724,6.86944906,4.12604186,4.51343979
3.40863474,4.41589541,4.24463655,5.08423908
""",
"""A,B,C,D
4.15391647,5.84527816,6.38530806,6.47339165
4.55096759,5.73641467,4.98295536,5.05565126
6.20719124,4.00994146,7.70695052,4.68904878
4.4968247,5.58367073,6.36425976,4.97338955
3.88107337,5.90064908,4.99985462,6.1261446
4.54350646,4.66782783,5.28570075,6.02578266
4.4427456,5.48620812,3.5256049,4.80472206
4.15515117,5.79479251,4.76806073,6.88456185
4.02074119,5.6567078,4.77085982,6.89728965
4.28856485,6.39087927,5.04977913,5.33935212
4.50183465,4.78869258,4.76035192,4.76272606
4.23047067,5.68671896,4.27509737,6.4088215
6.37687611,4.87162883,6.44146235,6.09226065
3.9971965,6.01730003,6.22229345,7.12470237
4.23585757,4.44706656,5.66947597,4.90425812
4.30982165,5.65711051,5.06431705,6.38279878
5.60081346,4.61653754,5.80183931,6.2262442
4.31547146,5.97296976,4.04124016,6.57782055
6.03107303,6.08035645,4.3881719,6.42140032
4.45741969,6.21955992,4.67294226,6.56533534
4.6138111,4.32288035,4.4842367,6.25677725
4.04446976,4.73923078,4.64757883,6.3486593
4.75856663,5.8220311,4.25472447,6.71169882
3.98504281,4.45144704,4.78682688,6.35174846
4.07643721,5.83734343,6.53244263,5.65797375
6.0339973,6.70831133,4.72130562,6.44678486
4.74688827,5.9545072,6.14938233,5.11253386
4.30603025,5.67386809,5.17150691,6.44344321
5.9762855,5.31952996,5.88469361,5.18102296
4.11969478,5.6660664,5.94071801,5.73886306
4.14552827,5.22793992,4.62077319,6.38004875
4.53766817,6.05322962,5.51793197,6.39705165
5.95396066,4.18802304,5.51865543,6.44365305
5.80906711,5.56663299,6.23253703,5.23610808
4.01007358,4.9287986,3.90733861,5.09070836
4.1004132,4.93455225,6.44334689,6.46513779
4.47245821,6.13914273,4.09928568,5.13150839
4.43118355,5.56140914,4.92140355,6.93674275
4.00818944,4.46423485,6.67605071,6.50038366
4.41567334,5.96776261,4.83366847,6.46457115
4.42240324,6.04225392,4.71728799,6.96855869
3.97888971,5.25175786,6.79525327,6.91399754
4.72934658,4.94389119,5.96090312,6.94826311
4.49181752,4.76900363,5.63291313,5.63794213
5.48212258,4.11212008,4.10575067,6.52752799
5.7820008,4.89349466,6.09520919,6.37452212
5.40627955,5.7110231,5.31802788,6.61984774
4.09033494,4.86607958,6.37443093,5.128571
4.54048122,4.42136662,4.42553398,6.30590974
4.42663501,4.86042465,5.35624248,6.66155669
5.70555517,4.62826511,4.1337832,6.34123936
4.53947899,5.7837904,6.89713443,5.07644579
4.52080541,6.76941399,5.99707448,6.51048584
4.1831918,5.86358038,5.74179236,6.44938904
4.48059195,6.54058175,4.707688,5.18126417
5.3851459,4.96481896,6.81104643,6.38543661
4.5207435,6.24347571,4.77511726,6.68831016
4.86625449,6.21755378,4.89253197,6.68466138
4.40949348,6.58885103,4.4296771,5.13188023
3.93735449,6.50733727,5.49779584,4.67921544
3.61418274,6.4794918,4.43577523,6.761738
4.0784041,5.71980874,6.07549934,6.2214802
4.4649274,4.51299951,4.79482888,5.12480521
4.42334813,5.58498286,6.66568417,6.22524769
3.94926322,6.5714154,5.30468803,6.5330418
4.34921241,6.46193039,4.95552476,4.83218362
4.43489405,4.56162729,5.44195174,4.87583016
4.02084004,4.75891797,5.24820812,5.27629965
4.4504136,6.35919448,5.16838148,6.78780297
4.5232739,4.50767422,4.32463183,5.16660931
5.90074252,5.92273606,4.58621863,4.94783506
5.83906099,4.51408972,6.05010651,6.32039013
3.99662656,6.3012059,4.9325417,6.49672203
4.44693565,4.78467086,4.2879093,5.03499921
4.27656182,6.13598896,3.98641146,4.9153505
4.73428719,4.09205414,5.20522419,6.80498686
4.61647336,6.23630002,4.52209976,5.04809379
4.97551537,3.8933443,5.19866805,4.98196409
4.16467973,4.79368918,6.47199263,4.95866432
5.90293482,6.0653819,5.32533834,6.62741728
"""]
if __name__ == "__main__":
    main()
