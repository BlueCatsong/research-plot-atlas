"""经验累积分布图  /  ECDF   ·   ecdf
误差或延迟累计概率
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_ecdf.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://seaborn.pydata.org/examples/  ·  https://python-graph-gallery.com/all-charts/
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
        "palette": "tide",
        "rows": 48,
        "cols": 4,
        "seed": 1830730675,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "spectrum",
        "rows": 64,
        "cols": 4,
        "seed": 1947724297,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "prism",
        "rows": 80,
        "cols": 4,
        "seed": 51436191,
    },
]
KEY = "ecdf"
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
3.10201676,3.85495538,4.62133216,5.56803241
3.76858671,5.3452102,4.37908334,5.20685715
4.98366055,3.75927584,4.93093001,5.99734003
3.81848174,4.47295696,5.16976952,5.27541692
3.35477439,4.56524532,5.04633748,6.13971287
4.00246365,5.43196258,4.78860917,5.32289197
4.05242137,4.43567926,5.17587402,6.38463179
4.45332582,3.40339355,5.34243221,5.48609868
3.63113913,4.41624882,5.98646574,5.13991998
3.72444968,4.21661061,6.18733634,4.91649911
4.57483129,5.58194149,6.39140511,5.01810571
4.00822742,3.93064043,3.83597118,6.14664581
4.49049607,4.21327411,4.80725026,5.807225
3.01030551,4.71548367,5.62930642,4.84250693
3.26258147,4.65668731,3.90468384,5.97492444
4.04975213,4.5065268,4.72985115,5.30448684
4.7214428,4.45809814,5.56301333,4.02614214
4.45735028,4.50351914,5.30943294,5.07769099
4.437213,4.66164025,4.88339286,5.7765179
3.91589748,4.56891899,5.14456777,5.76887463
3.94858975,4.57308698,5.63585835,4.95586112
3.62519551,4.00929448,5.43402242,6.14597969
4.13663324,4.45430366,4.60815724,5.24553316
4.40756372,4.67289872,4.33903969,5.76619117
3.63833846,5.15686512,4.26091204,5.40845244
3.7379958,4.64732275,5.24549718,5.41893662
3.19141004,3.61034484,5.57819516,6.2150158
4.21016383,4.85289841,5.06330951,5.664342
2.81604044,4.17667261,5.37383881,5.02072612
2.73566502,4.66910795,6.35172722,5.93197608
4.11063903,3.88707827,4.67718709,5.28467292
4.34440974,4.84294305,4.33965516,5.65061417
4.57881413,4.5639246,4.95716705,6.29032966
4.38007498,4.51215271,5.40994198,5.88328673
4.36816958,4.64107988,5.00787991,5.92070749
3.79332283,4.39717756,4.86204456,4.71998946
4.88147694,5.58091936,5.02958008,4.9200887
3.80006566,4.21753065,3.4146581,6.47518031
4.74355243,4.95049222,5.04839957,5.68136895
4.06361102,4.58391568,5.27065138,5.30591934
2.85493189,5.09130242,3.94866318,5.05248447
4.99808327,4.76362989,4.84183037,5.45155299
4.32035304,4.36674035,5.016216,5.93353331
3.66850603,5.04806144,4.7125821,5.02536788
3.71071522,4.83744356,5.11010802,5.36552111
3.23927306,4.60812426,5.54458511,5.32188121
3.73390217,4.48264233,4.45040039,5.49617348
3.899473,3.83844422,5.98753619,5.08954841
""",
"""A,B,C,D
3.83765865,6.56461171,3.60634407,5.72077833
3.60069831,2.81529445,4.02184424,3.76576989
3.55566943,3.68407465,4.80993773,4.61350679
3.4300266,4.19267089,3.84218538,5.53434449
4.10173661,4.33219767,4.57786727,4.48196605
3.32718677,4.35021795,4.2644956,4.88361285
3.58933925,4.53809182,3.69140086,4.83065749
4.50674242,4.8445441,4.45694756,4.82783756
3.00323084,4.85873111,3.71363822,3.66282684
3.19226889,2.61559574,3.59310099,4.17351798
3.99293252,4.84099486,3.83484919,4.63376954
3.93173588,5.15095271,3.92170294,5.32772746
3.56803575,3.14288541,4.1962529,5.29866281
3.58278183,4.46307946,5.28093028,3.40159308
3.46133194,3.40074071,4.19771623,3.85232172
3.45098376,4.54498036,4.00403605,4.17122188
3.51124177,4.88605844,3.47434396,4.87869884
3.54710177,5.06381366,4.27854833,4.62818607
3.78006369,4.41488903,4.56229261,4.14873891
3.62894475,3.12371307,4.29299448,5.3175206
3.84920327,3.58139883,3.94969453,4.54325904
4.48660093,3.3820264,3.85162835,4.33901341
3.79175887,3.35441848,4.56920219,5.24822954
4.51649036,4.77041637,3.99146324,5.68737656
3.87307097,4.42808665,4.21879542,4.2068763
4.0266937,3.68390159,4.05915552,5.22771556
3.21361492,3.93905123,3.88237578,3.25795392
3.41587848,3.2536533,3.73868655,3.48212463
4.11129555,5.87456623,4.40320504,5.14820937
4.06360747,3.45566952,4.74556754,5.98144198
4.2874915,5.34406439,4.04299777,4.14807648
3.42709031,6.18145482,4.85607725,4.3350109
4.22191455,4.71545467,3.72257566,5.28723165
3.93297189,3.17069201,4.53741817,4.87688196
5.23889489,3.3796455,4.94880253,4.75730573
3.76153782,3.40543203,4.86464519,3.66126105
3.76887371,3.23178249,4.48138424,5.29361991
4.59975621,3.21942917,3.86158812,3.90629523
3.8821967,6.73802525,4.286592,4.19098036
3.74033125,3.79520573,4.24986158,4.97005428
2.64294923,5.6588775,4.22568555,4.42927966
3.2123645,4.38507122,3.89807615,6.11262422
4.00892846,3.9054119,5.38855905,3.97353014
3.50979127,3.64092935,4.30367226,4.47592803
3.57634296,4.79229329,5.08041636,3.5494533
3.17498583,3.84966169,3.98147552,4.24755353
3.47362681,3.99024401,4.36151964,4.42660807
4.25024588,4.09037948,4.72452437,4.09570292
4.6055236,3.82580417,3.92319483,5.20503709
3.59792897,5.22791124,3.27442814,4.03675563
4.39324415,4.62271629,4.20828571,3.72801137
4.74606643,6.88714455,3.39015345,3.8691759
4.46676472,4.00047856,4.72607002,4.90411089
3.28345538,4.4397017,5.28696504,4.36673217
3.51501392,4.27654602,4.69405644,3.70932828
3.37169007,3.99023907,3.63429872,5.10029188
3.71946496,3.33139408,4.51893766,4.94213283
4.00942782,3.29898475,3.72642788,4.04102388
3.24997478,5.54603694,3.86733196,3.76830387
4.14046678,3.91064931,3.5126169,3.57706829
3.72746387,3.72864286,6.33151646,3.97559697
3.56716823,4.76506622,4.54331981,4.01042822
4.38815873,4.60694364,3.97598219,3.14208879
3.5479543,4.98053487,6.17120802,3.40120279
""",
"""A,B,C,D
5.80620234,5.69703775,6.90154073,5.11315437
4.3484531,5.8146874,4.88297222,5.30496862
4.27136582,5.08556642,5.11811813,5.0983355
4.24992007,5.55614459,4.40563592,4.98779645
4.24054031,5.7398322,4.09959087,6.56857497
4.49136155,5.93579554,4.74432624,6.66814146
4.47951822,4.65789363,5.04986191,6.48318698
4.56280076,4.71264938,3.82995206,6.62440896
5.70024453,6.14050558,4.55693874,4.95306012
3.92522473,4.82846904,6.03945959,6.3683455
4.42639551,6.74679366,3.85259435,5.03395815
5.85390464,6.03854689,3.97706154,6.60258436
5.36633869,5.69581515,6.43341294,4.81536401
4.53336891,4.67450349,5.66733942,6.25289597
5.62523376,5.80616262,6.98820392,6.34326032
3.9691149,5.10974899,4.83348996,4.5837325
4.71795753,4.49036421,6.19577499,6.21642653
4.61521059,4.35277843,6.07123086,7.04030951
4.39243105,5.86179484,5.06437925,6.42021895
4.06945683,5.19834389,4.84269276,5.13520802
4.43555369,4.17258444,4.60917441,4.93511425
4.37860926,5.65638162,4.65844948,4.72113054
4.4122965,4.50983901,4.33363129,6.51093443
5.78223669,5.95998319,6.03054047,4.97404865
5.66111001,4.77893018,3.73934601,6.34863707
5.69506211,4.59667468,4.758828,4.75774608
5.76157219,4.15344913,5.49353602,4.8566597
4.32283669,6.21848233,6.86273962,6.26931834
5.12566651,6.23237357,4.13859317,5.0423556
4.15382739,6.89622959,5.0710332,4.7196661
3.85918505,6.16708274,4.89558232,6.350924
4.16981059,4.30219945,5.07504556,6.58564924
4.18139193,5.23029505,6.723972,6.04267921
5.7198952,6.86688461,5.06950261,6.70318038
6.20475687,6.37547958,5.09840037,6.43029722
5.09440451,3.99219824,4.90554156,6.8125256
4.36778652,5.83602162,3.90904477,6.76216391
4.39792755,3.97430289,5.58606853,6.29149527
3.76379253,4.42510745,3.86146124,5.03868417
6.17306935,5.60176714,4.00662651,6.4216261
4.70183078,5.77027375,5.28721383,6.14336232
5.84374146,4.50439427,7.71806508,6.25548569
5.23597685,4.64583128,4.24802958,6.56822416
4.83699346,5.92802857,4.28647906,5.07623918
4.66322644,5.95859054,6.68643758,6.36727403
4.23342136,4.2963642,5.27804749,4.85380685
4.50518039,5.4957158,4.10551284,5.4033113
5.71103713,5.00794912,4.07091455,6.8042934
5.43722503,4.47913816,4.2976274,7.05476932
4.17231812,5.91326296,5.89495871,6.60458699
4.80972449,4.46911967,5.06020387,4.864221
4.49873101,6.33631124,5.37357069,6.52699589
4.01368599,5.88886676,5.1063706,6.26811271
5.87593933,6.18967441,4.77325839,5.25528562
3.99461318,4.49005901,4.07926153,6.35765798
3.88880653,4.13077125,6.56277034,5.34267925
4.14782941,4.03320872,4.93848258,6.3496854
4.39616739,6.06951245,4.10847364,5.29843418
4.5935333,6.34799283,6.42535437,4.97573542
4.40048714,3.96885808,3.54809619,6.42290876
4.28852851,6.06134051,4.15499743,6.50593242
4.74551508,6.63258003,4.32064822,6.19078443
4.08369882,4.53882845,4.86272282,6.44488478
5.82947721,5.99497621,6.1525934,6.65967617
5.8662045,4.05923338,4.24127212,4.82844272
3.96077625,5.97827735,5.77533592,6.50002577
3.63500306,3.86131857,3.99887202,6.95478286
5.72870694,4.83447822,5.44663824,5.26200535
4.30331206,4.29918505,5.18293745,4.8970211
4.35702567,6.80616407,5.81456094,6.72962047
4.54699773,6.10209822,6.24330285,4.8055681
4.6761993,5.99424335,4.49731994,6.54045338
4.0950115,6.00919213,5.84078067,4.75021883
4.130279,3.99719481,5.26068192,6.52974036
3.87778575,4.87970585,5.10947062,5.35549661
4.16958674,5.87512369,4.32406851,5.04839732
3.57516273,4.28232786,4.87728252,6.2018637
4.05705666,5.20373433,5.0086335,6.40963715
6.14118468,4.58354359,6.27268903,6.04428899
6.05726254,5.56698843,5.90138566,6.49109779
"""]
if __name__ == "__main__":
    main()
