"""分位点堆积图  /  Quantile dot plot   ·   quantile_dots
每个点代表相同概率质量，比较分布宽度和尾部
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_quantile_dots.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
        "palette": "bloom",
        "rows": 48,
        "cols": 4,
        "seed": 901261435,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "coral",
        "rows": 64,
        "cols": 4,
        "seed": 749828545,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "wash",
        "rows": 80,
        "cols": 4,
        "seed": 1538672983,
    },
]
KEY = "quantile_dots"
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
        q = (np.arange(60) + 0.5) / 60
        cuts = np.linspace(D.min() - 0.02, D.max() + 0.02, 32)
        centers = (cuts[:-1] + cuts[1:]) / 2
        counts = np.array([np.histogram(np.quantile(z, q), bins=cuts)[0] for z in D.T])
        d = 0.77 / counts.max()
        for i, row in enumerate(counts):
            for j, c in enumerate(row):
                if c:
                    a.scatter(
                        np.full(c, centers[j]),
                        i + 1 + np.arange(c) * d,
                        fc=[P[i]],
                        s=18,
                        edgecolors="white",
                        lw=0.45,
                    )
        tickText(a, h, True)
        a.grid(False, axis="x")
        a.set_ylim(0.77, m + 1)
        axes_label(a, yl, xl, "Equal-mass dots   /   1 point = 1/60 of a group")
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
4.41826116,5.09835847,5.02833971,5.38155564
4.83643888,4.06455411,4.79522791,5.61854353
3.65226964,4.3473685,6.35644225,4.65818696
3.76931688,4.7150304,4.414672,5.73182907
4.39274019,4.76815159,5.5432894,6.17897709
3.5782192,4.45541004,4.9776697,5.70276396
3.95490233,4.98114908,5.03719562,5.13042314
4.25975995,4.32233903,6.28692412,5.40564196
4.32249109,4.9814134,5.52013353,6.26317393
3.93163577,4.19337638,6.3078886,5.19174341
3.60670125,4.13109318,5.53053945,6.04888635
3.97516716,4.78836989,6.1380476,6.41981823
4.10943203,4.55831835,4.13122741,5.61798319
4.08726032,4.44014454,4.64216946,5.18193791
4.16913925,4.50735625,4.74352072,4.83418523
3.8619857,4.55811735,5.6606643,5.88812626
4.13453557,4.61139167,6.0816639,4.94266384
4.00441702,5.12755796,4.87885882,6.03668527
4.17711535,4.69753349,4.68600731,6.57220666
3.95331277,4.79744229,4.33780315,6.4558825
4.11474904,4.0501305,5.29971617,5.8960393
4.34616089,4.92737103,4.06664241,6.05151039
3.9806916,4.23891685,4.7618886,6.22555303
3.7978392,4.74026936,4.73073839,4.80801705
3.60119134,4.68268164,4.1306064,5.47867287
3.82608675,4.31690135,5.24268504,5.13764584
4.52145072,4.3699303,5.49063943,5.84714324
4.51214027,4.33676592,4.88753674,4.74814478
3.9935198,4.1209732,4.49723725,5.33738262
4.08518177,4.51950659,5.23883426,5.92732456
3.93362335,5.06489318,4.71902587,5.58796565
3.60004717,4.74706669,4.74396176,4.94757481
4.08698693,4.53369808,5.95125738,4.92811456
3.46822205,3.99703916,5.5766337,6.4761585
2.93801727,4.12061079,6.7614312,5.20029564
3.92697035,4.46472483,5.71875469,5.37003656
3.40178587,4.68486912,5.05761065,5.13477999
4.15043567,4.91055607,6.89443334,5.23458161
4.36068806,4.93708302,4.90787106,5.76962385
3.91354299,4.90434702,5.25180893,5.66311036
4.64524847,4.18801351,4.19525682,5.82469569
3.88297439,4.30541271,5.13518319,5.61917916
4.82235534,4.69793623,5.87959759,4.97556
4.42666128,3.60691951,4.93097694,5.44608317
4.35200804,3.75099945,4.77444691,5.16422595
3.81319125,5.19535058,4.83445692,6.19195469
4.07082512,4.92486889,5.14672903,5.39865678
3.50248889,4.34061173,4.72783931,5.57615039
""",
"""A,B,C,D
4.18703988,4.70316579,5.62299992,2.92589718
4.18877004,4.5376154,3.97497887,4.34895863
4.5253037,4.54297883,4.17995426,3.90119022
3.58414813,5.01792245,3.84936405,5.68943864
4.03087561,4.20937287,4.85327093,4.48507278
5.15485073,3.78135373,5.41416852,4.79540306
4.65084193,3.76297044,3.76470574,3.8814385
4.25854263,4.95881734,4.83983764,5.37318666
4.09972812,3.28694244,5.05145838,5.82531558
3.8982428,4.98016478,3.58039375,5.0530845
4.63551009,5.36466367,3.45123477,5.15249066
4.02207224,3.95264859,5.73424543,4.50290567
3.60849998,3.84787682,4.76707032,7.31523019
4.03400144,3.8893559,4.77125152,4.62180665
3.96759665,5.30836543,3.67958457,3.66329907
3.86887291,4.16784945,4.49151029,3.44538592
3.50156528,2.73820725,3.34816044,4.07199612
4.84476441,4.46990364,3.86089328,4.44069423
3.85089665,5.292164,3.88518086,3.5143942
3.28077669,4.9783578,3.81184779,4.11308742
3.67722604,4.10416596,4.28861735,4.45019243
4.46838616,5.05805413,4.30843915,4.87289511
4.13349382,4.45197755,4.61438642,3.32865759
3.87110296,4.0011358,3.96200292,4.34212996
3.17894376,3.35919702,3.36084407,4.49907531
4.17715266,4.59651398,3.85026011,4.34093304
3.23793246,4.09661453,3.41620755,7.04263609
4.73628783,4.35366206,4.3883515,5.675951
4.12567828,4.24428549,4.71098063,4.2816685
3.68908468,4.65663861,5.07131459,5.40049339
3.65036399,3.64548953,4.20918859,4.65529501
3.66731475,4.92062121,3.85832077,3.96298468
3.23262631,4.72212702,5.25094194,3.34735818
3.8299431,6.06531164,4.47205722,5.98197066
3.2533977,3.51896008,3.70006896,4.23360812
4.37041055,4.67716541,3.71298337,4.83043799
4.85773718,4.01014625,5.1033059,4.37833321
3.64643824,2.76345584,4.15119511,4.39258379
3.80646828,3.50350223,5.27567328,3.37806823
4.20915712,4.21018219,4.3240946,4.3198571
3.32715904,6.12879846,4.31888007,4.23673486
4.0386396,4.6168851,5.06554208,4.21556708
4.84252758,5.15169333,3.68472336,4.12576012
3.70953083,4.09945212,4.05031592,4.56802524
3.68244313,3.17674077,4.63680181,6.20030164
3.21239585,5.98098435,4.49848554,5.22760124
3.53873881,5.63799539,5.63579879,4.48060093
3.60778475,4.68549736,5.55585139,4.66697023
4.13672481,3.82893519,3.52507288,4.37376182
3.61187159,3.22337861,3.86796828,5.78587549
3.93622701,4.45208202,4.39621677,4.22122237
3.69704533,4.28012631,4.43962537,4.22291817
3.92234425,4.37488998,3.99877703,3.60167523
4.55241075,3.86993048,4.03321396,4.53437203
4.61244358,4.1432598,5.52463656,4.30712522
3.60361435,3.88922356,3.94519244,3.27494557
4.83550194,4.80474111,3.24746191,6.52637688
3.7503776,7.48879425,4.30499387,4.01732438
3.84573096,4.22498818,3.63051013,4.79564745
3.14030308,5.06333707,4.92871171,4.08636055
3.30825772,3.75800136,4.34370975,4.01092907
3.66113826,4.33579035,3.88990144,4.83937804
4.20613722,4.15887685,4.77859044,5.1955928
4.2206025,3.18160764,3.76384375,3.26119162
""",
"""A,B,C,D
4.57821722,4.91555864,5.54012977,4.73997851
5.8773872,6.112527,4.20407847,4.90388713
3.55237946,6.18858982,4.70185829,6.48984129
4.16325039,6.25940767,6.82489983,5.27819615
3.84762569,3.95313828,4.32006214,6.50761483
4.39402357,4.59287783,6.39232591,6.60998649
6.02252654,5.99790023,5.11916916,6.44815002
4.53192404,4.11054113,3.66775069,6.9572852
4.1035334,6.05627122,6.10836846,4.63695328
5.65583846,4.68080554,4.71651425,6.27374123
4.22946534,4.01813577,5.54145018,4.64617179
4.05122637,5.72535364,6.25758073,6.72223736
4.65986948,6.1705502,5.10714172,6.38506407
5.323229,4.0195989,4.05069849,6.46685559
5.59684618,5.52491274,5.00747517,6.93203302
5.63158632,4.41596659,6.82164876,6.51328285
5.46745095,6.44346669,6.58749497,5.25463675
5.65793849,6.46407506,6.65841716,6.79665221
4.34997968,5.9041829,3.926706,6.67549423
4.90836988,6.05227224,4.63573715,6.03229452
4.24973894,5.35328003,4.32653788,6.31284788
4.56339375,5.60008623,6.13874713,6.24090328
4.32132626,4.72865658,6.7453326,6.61872036
6.11575777,4.80459021,5.9626905,6.22044671
3.45861797,5.77429143,3.54912622,6.61218434
4.30288813,6.3657052,4.89766886,6.82181227
4.00836428,4.78242106,3.54205021,6.75524421
4.6939253,5.98635185,6.71652716,6.50810016
4.1478407,3.87465395,4.1671162,5.12514718
5.90967399,4.51538255,6.45983021,6.89117126
4.46793808,4.41182495,4.77957701,6.54450765
3.92142752,4.60370498,4.89184494,5.40496045
3.9110866,4.28839888,7.05577598,4.8169895
4.49679663,4.84213561,4.40182231,7.12167085
4.21428361,4.61168323,6.78056698,6.4355085
4.42192741,4.86018553,7.01068875,6.78947011
4.2992348,4.27462644,4.2197996,6.04921736
4.45855411,4.93425732,4.73473697,5.19307019
4.33514379,4.28766563,4.84789743,6.68650534
6.00786393,4.5448717,5.01631139,4.87944297
3.99196845,5.22753837,4.50406022,6.53424396
4.28038098,5.62606592,4.39564807,4.98152479
3.84796243,6.03306247,4.64106197,4.91470935
4.3515716,6.45746484,5.78258639,6.18915611
4.41631783,4.56911404,4.41248858,6.39921478
4.07801573,4.98244773,4.32858376,6.22160547
6.37984482,5.77373878,4.50347471,6.34003263
4.21224838,6.87214052,3.54887308,6.64149245
4.08952981,6.32746984,4.73477138,6.97739864
5.83563515,6.33587341,6.09980375,5.02499596
4.16138359,4.74802478,4.17028657,5.12210219
4.32458793,4.05823957,4.24255768,4.64823725
5.83487582,4.42432787,4.28686447,6.40348207
4.6470132,5.72857691,4.70516475,6.57278968
3.96480849,5.15205239,4.49301277,6.62294536
4.51499697,4.4377145,4.32608849,5.4360508
4.5048816,4.1361225,4.87065208,4.77632569
5.28052114,6.13766568,4.130899,6.40772375
4.28954986,4.47989552,4.72064939,6.65160099
5.87694596,4.16702427,6.07494424,5.48465159
4.44955789,4.90295264,5.44700758,6.61089235
4.16113416,6.46166731,4.38505807,6.602887
6.03570736,4.98052833,7.15470975,6.4451557
4.24377278,5.34220861,4.23057153,4.89699447
4.89415941,5.99767425,6.2637839,6.70410377
4.19083227,5.90633127,5.89393059,6.80956387
4.7011808,4.74961279,4.86599463,4.96750366
4.4639592,6.15624009,4.37224125,6.2737215
4.10942081,6.00452801,4.36515382,6.83781464
4.62584077,4.11997341,4.8116866,5.21088536
4.29270068,3.90025372,6.66188022,6.07836167
4.06791271,5.92032356,4.87569588,6.17938962
4.34391513,5.05148488,6.23087152,6.6962571
4.47387431,6.07444631,5.53354583,6.80386005
4.24873974,3.963959,4.84171212,6.87219266
4.41802407,5.01861742,4.78907314,6.27240746
4.45753315,4.52725419,6.46175321,6.59781342
4.16718151,4.98404518,6.14213323,6.83143968
4.24513272,5.69613958,6.35483254,5.11318578
4.54187754,5.44620521,6.51929639,6.77757143
"""]
if __name__ == "__main__":
    main()
