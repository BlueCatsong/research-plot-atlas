"""帕累托前沿与效率损失  /  Pareto frontier and shortfall   ·   pareto_front
以相同时延预算下的最佳准确率为参照，显示候选落差
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pareto_front.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  时延与精度   /   wash   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
  02  高精度饱和区   /   balance   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
  03  资源受限方案   /   tide   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
参考入口  https://github.com/plotly/plotly.py  ·  https://github.com/thomasp85/patchwork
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
        "name": "时延与精度",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "wash",
        "rows": 54,
        "cols": 4,
        "seed": 125106166,
    },
    {
        "name": "高精度饱和区",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "balance",
        "rows": 54,
        "cols": 4,
        "seed": 511551052,
    },
    {
        "name": "资源受限方案",
        "x": "Latency (ms)",
        "y": "Accuracy (%)",
        "h": ["Latency", "Accuracy", "Memory", "Energy"],
        "note": "每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。",
        "palette": "tide",
        "rows": 54,
        "cols": 4,
        "seed": 1769641690,
    },
]
KEY = "pareto_front"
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
    figsize=(9.5, 4.72),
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
        sel = frontIndex(D)
        x, y = D[:, :2].T
        gap = np.array([y[x <= limit].max() for limit in x]) - y
        a.set_position([0.089, 0.164, 0.393, 0.70])
        b = f.add_axes([0.606, 0.164, 0.357, 0.70])
        a.scatter(x, y, s=25, fc=tint(P[1], 0.42), ec="white", lw=0.55)
        a.plot(
            x[sel],
            y[sel],
            "o-",
            drawstyle="steps-post",
            color=P[0],
            ms=5.5,
            lw=1.6,
            mec=P[0],
            mew=1.28,
            mfc="white",
        )
        b.vlines(x, 0, gap, color=tint(P[1], 0.4), lw=1.45)
        b.scatter(
            x,
            gap,
            c=np.where((gap == 0)[:, None], P[0], P[1]),
            s=25,
            ec="white",
            lw=0.54,
            zorder=3,
        )
        for ax in [a, b]:
            ax.set_xlim(spanPad(x, 0.06))
            ax.set_xlabel(xl)
            ax.grid(axis="y", lw=0.55)
        a.set_ylabel(yl)
        b.set_ylabel("Accuracy loss (percentage points)", fontsize=10.3)
        panelName(a, f"{len(sel)} nondominated configurations")
        panelName(b, "Gap to the best feasible accuracy")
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


def frontIndex(X):
    # Minimize the first column and maximize the second. Cost ties favor higher scores.
    order = np.lexsort((-X[:, 1], X[:, 0]))
    sel = []
    best = -np.inf
    for j in order:
        if X[j, 1] > best:
            sel.append(j)
            best = X[j, 1]
    return np.array(sel, dtype=int)


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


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
SAMPLES = ["""Latency,Accuracy,Memory,Energy
1.12727707,81.5992542,5.28489979,7.46603616
1.19472788,82.2021071,9.48551666,7.43106071
2.04072445,82.8018704,11.296018,6.66861919
2.1498592,84.3179604,7.11150041,6.68668228
2.1720191,84.2826291,5.9662587,5.93556505
2.64790442,84.1829936,6.54632703,5.53417053
3.16428713,83.8329734,8.81081973,8.22139402
3.45335676,84.3382311,7.76988055,6.68483043
3.68135436,86.9849815,10.7364175,8.70279866
3.96427269,85.5034651,12.1118501,5.54163108
4.31427585,86.3934271,9.99666623,9.40974913
4.57057629,87.4284441,13.4844179,8.39586949
4.73276161,87.3642626,13.6770138,5.80559742
4.89632687,86.7381588,10.4492238,8.076031
4.98770542,87.9959325,10.5917148,6.5079004
5.60361829,88.2017391,14.2423048,10.0645091
5.89763192,87.44473,11.8773822,7.5204263
6.02670021,87.5303441,11.3042507,10.1732198
6.24339472,88.3012806,14.698324,8.86233413
6.31552628,89.3949785,11.3356785,7.64443675
6.49096596,87.9999617,10.2121501,8.38357893
6.81626188,90.477812,14.8417987,9.01680267
6.87473264,88.9457771,11.3225912,8.01470596
7.14145834,89.6688152,13.4644302,10.2979904
7.54209145,89.6815998,14.4987245,8.92864285
7.62801735,88.9209843,12.2607554,8.41393031
8.28690922,91.0742202,11.333808,7.41766001
8.653882,90.3273045,13.5772837,9.5580686
9.03555669,92.2535603,15.3802582,8.08005608
9.72620586,90.6702828,13.2221975,9.00195765
10.0412305,91.8654903,14.7301698,12.8114277
10.163544,91.5886529,16.3343401,12.9115096
10.6322517,92.7361352,12.9328116,9.10010505
10.8485917,92.6522839,15.5742349,10.2781845
11.3681418,92.3804075,13.9690851,9.20287192
11.3879011,92.1100528,16.046608,11.2333331
11.4767928,92.7527868,17.8976399,9.19722856
11.681513,92.2694866,15.4330028,12.2245888
12.2327861,93.3740711,16.292308,9.30261314
12.5507669,94.1411933,14.516624,12.533372
12.895563,93.4541589,18.3071481,11.1423752
13.2946264,93.0150205,16.8585859,11.3989808
13.7006503,93.0234651,19.879559,10.3560363
14.0844212,94.7017095,17.8948098,13.0991182
14.6182811,94.2671435,16.7660898,13.6196545
15.5080586,95.0701337,17.8560112,14.7924803
15.7375707,93.28485,19.7700907,13.8474682
15.8521291,95.2460674,17.4067554,13.7659302
16.0718942,93.5317044,20.7099787,14.1345907
16.657261,95.1471701,17.5989192,14.0235599
16.9620393,93.7215361,19.2111177,11.9131556
17.4180808,94.9343565,19.3371194,14.5036083
17.7129091,95.1726093,19.140522,15.730885
18.113897,93.7987808,22.4065617,13.6787613
""",
"""Latency,Accuracy,Memory,Energy
1.17870255,83.8211613,10.615662,3.7829761
1.32016524,82.9270494,9.71506535,4.58994737
1.66495364,86.5011592,7.64685145,6.07028206
2.65201937,89.0549366,7.72235146,6.34467743
2.75257381,89.9138991,10.9511505,8.871761
2.96656976,88.3867564,6.97617759,7.47131792
3.00374148,87.4263843,10.7172936,4.55067859
3.04953979,87.5733449,6.93163176,5.11303074
3.16177221,88.1404353,11.5772546,7.86376601
3.60832568,90.4224218,9.08461497,8.03955187
4.02934933,90.9357885,8.61097873,8.14725989
4.51588741,91.2380617,9.66774173,5.94703341
4.80119266,92.2112228,13.1404064,6.19158019
4.9495259,92.5900963,9.37704952,6.89251933
5.26574996,93.3160309,8.55265104,10.2630724
5.93493821,94.4475543,12.21361,6.70022759
6.89742278,94.7619855,11.2921211,9.79296283
7.32184835,93.9610569,12.4895938,7.84202459
7.7787089,95.092142,12.7199207,7.50854212
8.19408919,93.9620722,14.2083637,10.9667665
8.23278928,94.9082346,11.0683112,10.2879779
8.6157882,95.0769152,13.393002,11.1598353
8.63777018,93.4368817,16.5724753,7.47288273
8.71449928,94.3011918,11.8684543,7.73313862
8.74476943,95.3106301,16.718591,8.57469495
9.78600411,96.2863281,12.3779149,8.09370874
9.95231879,95.7175475,15.159627,12.5764814
10.3296058,93.751011,16.8698679,9.64803326
10.3350283,96.0994861,16.1469314,12.2868606
10.4681891,93.2342194,17.9671645,8.9430279
11.8641992,94.7812812,17.2474736,10.7829432
11.9374571,93.7827299,16.9581675,9.97952395
11.9562229,96.1134087,16.7796888,9.09321232
12.0725679,93.7169586,18.7678722,13.3539141
12.4218262,95.105196,16.7207655,10.588805
13.2336348,94.354973,18.5378551,13.4993247
14.3182762,96.5812546,18.7450716,11.0232552
14.5193478,95.0154106,19.0147456,12.3680368
14.8575438,95.7535097,17.6730193,12.7038053
14.888969,94.5782496,19.3829933,13.4727758
15.0339373,96.528189,20.5761227,15.0387576
15.2143569,93.9994238,20.4048,14.9144673
15.2231512,96.2181409,17.7917009,13.6881263
15.4596567,95.7944927,18.563702,12.256076
15.503278,94.582049,18.771953,12.8359796
15.7723279,96.7491151,17.0539741,13.1694277
16.8902935,96.5662332,22.2537563,14.5029362
17.1990502,96.1650186,20.6698125,15.8351599
17.2836788,95.104676,21.8356579,14.2520177
17.2898867,95.5491105,21.4382594,13.5207681
18.147752,96.1269664,21.7228393,13.3515936
18.5163465,93.7566919,23.7393686,16.0548856
18.576245,96.5021833,23.8726313,13.226012
18.9735977,96.4718665,20.7769738,15.1710707
""",
"""Latency,Accuracy,Memory,Energy
1.26757611,78.4060656,7.96478366,6.15742968
1.28105156,79.7629431,10.3586202,8.16057364
1.30806098,77.699589,7.63156857,8.20561674
1.50953652,82.0102488,8.75330482,6.0339482
1.52447302,78.0986079,9.26823022,7.75144387
1.62309655,78.6821578,6.33462741,6.60132972
1.68005012,80.2365012,5.68723692,6.36743509
1.92733967,81.5935755,10.9747389,7.61127087
2.17295899,78.910171,11.7315307,5.15333546
2.21938047,79.1216486,11.2958533,6.03201848
2.5509815,81.658454,11.7189563,6.50027631
2.68851639,80.8208936,10.085294,6.69131811
3.10620563,83.3646055,10.1601466,6.32735921
3.39333411,82.2028404,7.98015711,7.33339423
3.83681244,83.6344577,7.37605044,7.19253215
4.469466,81.709289,11.6952905,6.89800166
4.47890335,85.1238763,11.8101801,8.91722654
5.81672861,86.7114795,9.79941209,7.02737824
5.99620064,84.6853723,10.5649113,7.47757793
6.52624964,85.2540005,10.2102778,8.90866538
6.58949859,86.4561203,10.6155555,11.0315972
6.91813241,84.9315365,13.5900117,8.81847947
7.14749447,86.0256932,15.0970729,8.72043039
7.57768041,85.841481,11.1152972,9.2992749
8.01499864,85.6267137,13.697735,9.1357059
9.09399377,89.0562115,13.948299,8.00391512
9.10835834,89.4614038,11.8422728,8.64580488
9.28964335,86.1256602,12.3727196,12.2074352
9.34809468,86.2203503,16.9287817,7.99399327
9.43004735,90.475117,12.1266977,10.5139089
9.72019728,89.6669659,17.4394939,12.0447349
10.5003195,89.4128192,17.1910207,10.0841115
10.6093602,87.0358428,13.727663,10.0257413
10.8222604,88.9402454,15.4442291,10.3832105
10.9186474,91.13779,13.2627564,13.4079348
11.2324418,91.0525036,17.5078858,8.62913293
11.4736686,91.4240398,15.964754,10.4094726
11.4858477,87.3857575,18.6997501,11.2074338
11.6967794,91.5756985,18.641613,13.3207824
12.8450276,89.8977945,15.5516943,14.4028614
13.1029307,91.7892856,14.6147453,10.7340723
13.2006917,90.0317946,17.5768514,14.2312398
13.8490262,88.9156312,20.1268946,12.708685
14.2571298,91.4881939,19.7812798,14.7249749
14.330337,88.7574066,18.056368,13.4147588
14.4682874,90.4105937,18.7482291,10.7368587
14.9447642,89.7385042,16.5306945,15.0730547
16.6587265,92.0779477,19.5930554,12.7108611
17.0209648,92.5015736,21.4396785,14.9205559
17.8471485,90.9459064,20.5018245,15.3724372
18.323945,92.7598864,18.9594858,12.1959438
18.6577234,90.6566522,20.0012019,14.4857051
18.8682186,91.7300915,23.8174994,16.8386258
18.9268007,90.1519776,22.016461,17.454887
"""]
if __name__ == "__main__":
    main()
