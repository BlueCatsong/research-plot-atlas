"""轨迹与代价等高线  /  Paths on a cost surface   ·   contour_paths
对照多条迭代路径和沿程目标值
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_contour_paths.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  水平起步   /   balance   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
  02  斜向起步   /   tide   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
  03  纵向起步   /   spectrum   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/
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
        "name": "水平起步",
        "x": "Parameter 1",
        "y": "Parameter 2",
        "h": ["Xa", "Ya", "Xb", "Yb", "Xc", "Yc"],
        "note": "每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。",
        "palette": "balance",
        "rows": 42,
        "cols": 6,
        "seed": 134959671,
    },
    {
        "name": "斜向起步",
        "x": "Parameter 1",
        "y": "Parameter 2",
        "h": ["Xa", "Ya", "Xb", "Yb", "Xc", "Yc"],
        "note": "每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。",
        "palette": "tide",
        "rows": 42,
        "cols": 6,
        "seed": 285344653,
    },
    {
        "name": "纵向起步",
        "x": "Parameter 1",
        "y": "Parameter 2",
        "h": ["Xa", "Ya", "Xb", "Yb", "Xc", "Yc"],
        "note": "每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。",
        "palette": "spectrum",
        "rows": 42,
        "cols": 6,
        "seed": 1711616795,
    },
]
KEY = "contour_paths"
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
    figsize=(8.45, 5.85),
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
        a, b = panel(f, 1, 2)
        f.subplots_adjust(top=0.813, left=0.098, right=0.954, bottom=0.18, wspace=0.35)
        X, Y = np.meshgrid(np.linspace(-2.6, 2.6, 92), np.linspace(-2.25, 2.25, 85))
        obj = a.contour(
            X, Y, X**2 + 1.7 * Y**2, levels=12, colors=[tint(grey, 0.53)], linewidths=0.89
        )
        for i in range(D.shape[1] // 2):
            u, v = D[:, i * 2 : i * 2 + 2].T
            trace(a, u, v, i, "Path " + str(i + 1), True, ms=3.5)
            trace(b, np.arange(len(u)), u * u + 1.7 * v * v, i, None, True, ms=4)
        a.scatter(0, 0, s=80, c=ink, marker="*", zorder=7)
        axes_label(a, xl, yl, "a)  Cost contours")
        axes_label(b, "Iteration", "Cost", "b)  Objective value")
        f.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3)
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
SAMPLES = ["""Xa,Ya,Xb,Yb,Xc,Yc
2.2,0,2.2,0,2.2,0
2.14378832,0.0856293265,2.11253032,0.171054935,2.07673105,0.256073594
2.0827316,0.166778562,2.00728674,0.33197096,1.91550262,0.494006117
2.01722963,0.243269914,1.88668305,0.481339293,1.72365679,0.709118779
1.94769162,0.314946809,1.75321051,0.617940776,1.50878531,0.897482695
1.8745345,0.381674203,1.60940119,0.740755554,1.27850176,1.05598856
1.79818145,0.443338823,1.45779203,0.848970117,1.04022706,1.18239351
1.71906022,0.499849322,1.30088995,0.941981668,0.800993734,1.27534457
1.63760155,0.551136368,1.14113863,1.0193998,0.567273654,1.33437874
1.5542376,0.597152656,0.980887195,1.0810455,0.344832926,1.35990029
1.46940029,0.637872838,0.822361248,1.12694757,0.138616799,1.35313656
1.38351979,0.673293387,0.667636618,1.15733648,-0.0473336786,1.31607373
1.29702289,0.703432383,0.518616059,1.17263586,-0.209932486,1.25137506
1.21033149,0.728329222,0.377009175,1.17345167,-0.347067177,1.16228394
1.12386107,0.748044266,0.244315767,1.16055929,-0.457586374,1.05251478
1.03801922,0.762658406,0.121812747,1.13488873,-0.541258291,0.926134914
0.953204182,0.772272574,0.0105447265,1.09750805,-0.598703178,0.787440871
0.869803413,0.777007172,-0.0886816838,1.04960542,-0.631303255,0.640832429
0.788192264,0.777001451,-0.175299852,0.992469876,-0.641094228,0.490687886
0.708732644,0.772412819,-0.248981449,0.927471132,-0.630642896,0.341243865
0.631771763,0.763416093,-0.309631208,0.8560387,-0.602915586,0.196482792
0.55764093,0.750202689,-0.357378286,0.779640579,-0.561142242,0.0600309198
0.486654413,0.73297977,-0.392564396,0.69976179,-0.508680933,-0.0649305501
0.419108362,0.711969327,-0.415728978,0.617883043,-0.448887321,-0.175739128
0.355279804,0.687407228,-0.427591653,0.535459792,-0.384993282,-0.27030776
0.295425704,0.659542206,-0.429032283,0.453901962,-0.319998393,-0.347163423
0.239782105,0.628634822,-0.421068972,0.374554583,-0.256577421,-0.405466886
0.188563346,0.594956379,-0.40483436,0.298679583,-0.19700628,-0.445013465
0.141961351,0.558787807,-0.381550603,0.227438963,-0.143108211,-0.466215133
0.100145015,0.520418518,-0.352503422,0.161879555,-0.0962211408,-0.470064833
0.0632596529,0.480145231,-0.319015644,0.102919557,-0.0571864497,-0.458084332
0.0314265547,0.438270779,-0.282420627,0.0513369969,-0.0263585628,-0.432257402
0.00474261151,0.395102897,-0.244036029,0.00776026277,-0.00363409054,-0.394950477
-0.0167199638,0.350952994,-0.205138339,-0.027339179,0.0115014534,-0.348823277
-0.0329138288,0.306134914,-0.166938666,-0.0536518128,0.0199119197,-0.296732142
-0.0438166159,0.260963695,-0.130560401,-0.0710327855,0.0227368608,-0.241628988
-0.0494309466,0.215754321,-0.0970195917,-0.0795022823,0.0213094689,-0.186458903
-0.0497843578,0.170820482,-0.067209695,-0.0792435701,0.0170700575,-0.134059414
-0.0449291386,0.126473336,-0.041894549,-0.0705987455,0.0114795748,-0.0870643744
-0.0349420797,0.0830202816,-0.021721573,-0.0540622515,0.00593891686,-0.0478153054
-0.0199241355,0.0407637476,-0.00730762398,-0.0302722542,0.00172494427,-0.0182827583
-0,0,-0,-0,0,-0
""",
"""Xa,Ya,Xb,Yb,Xc,Yc
2.02633419,0.700953016,2.02633419,0.700953016,2.02633419,0.700953016
1.93380403,0.761912964,1.86525434,0.838156688,1.79359496,0.912406383
1.83894362,0.817202771,1.69434614,0.959873269,1.5395179,1.0934148
1.74220582,0.866786064,1.51635518,1.06537852,1.27239367,1.24119571
1.64404203,0.910648999,1.33397866,1.15416975,1.00021802,1.35388752
1.54490058,0.948800045,1.14983122,1.2259658,0.730490553,1.43056165
1.44522513,0.981269692,0.966413078,1.28070441,0.470040012,1.47121072
1.34545315,1.0081101,0.786080775,1.31853687,0.22487947,1.47671385
1.24601439,1.02939464,0.611020811,1.3398202,9.41181285e-05,1.44878048
1.14732939,1.04521744,0.443226531,1.34510694,-0.20023686,1.3898748
1.04980805,1.05569278,0.28447844,1.33513273,-0.373083893,1.3031231
0.953848253,1.06095445,0.136328144,1.3108018,-0.516476673,1.19220706
0.859834501,1.06115509,8.60451963e-05,1.27317073,-0.629481426,1.061246
0.768136638,1.05646541,-0.123187138,1.22343049,-0.712148271,0.914671409
0.679108623,1.0470734,-0.232684988,1.16288724,-0.765431898,0.75709736
0.593087364,1.03318341,-0.327856178,1.09294195,-0.791089495,0.593190191
0.510391618,1.0150153,-0.408401521,1.01506926,-0.791560339,0.427541022
0.431320964,0.992803419,-0.474267384,0.930795732,-0.76983185,0.264544365
0.356154841,0.966795613,-0.525635661,0.84167786,-0.729297124,0.108285933
0.28515167,0.937252176,-0.562910516,0.749280098,-0.673608962,-0.0375575528
0.218548048,0.90444475,-0.586702147,0.655153156,-0.606535356,-0.169804151
0.156558025,0.868655203,-0.597807878,0.560812859,-0.531821102,-0.285836095
0.0993724599,0.830174475,-0.59719089,0.467719834,-0.453059794,-0.38365128
0.0471584682,0.78930139,-0.585956955,0.377260253,-0.373579977,-0.461895835
5.89455724e-05,0.746341462,-0.565329542,0.290727895,-0.296348577,-0.519877305
-0.041807814,0.701605662,-0.536623677,0.209307712,-0.223894041,-0.557558503
-0.0783484151,0.655409191,-0.501218971,0.134061121,-0.158250856,-0.575532599
-0.109494568,0.608070226,-0.460532199,0.0659131766,-0.100926322,-0.574980539
-0.135203207,0.55990867,-0.415989846,0.0056417831,-0.0528896797,-0.55761234
-0.15545652,0.511244902,-0.369000995,-0.0461309382,-0.0145828833,-0.525594229
-0.170261885,0.462398518,-0.320930942,-0.0889450315,0.0140483948,-0.481463965
-0.179651724,0.413687091,-0.273075864,-0.122506772,0.0335056165,-0.428036964
-0.183683262,0.365424935,-0.226638874,-0.146690381,0.0446727648,-0.368306098
-0.182438203,0.317921882,-0.18270772,-0.161537381,0.0487394128,-0.305338148
-0.176022317,0.271482089,-0.142234329,-0.167253621,0.047115,-0.24216998
-0.164564947,0.226402849,-0.106016363,-0.164204016,0.041338095,-0.18170748
-0.148218427,0.182973448,-0.0746808302,-0.15290509,0.0329845762,-0.126630179
-0.127157421,0.14147404,-0.0486698097,-0.134015424,0.0235787621,-0.0793043247
-0.101578189,0.102174559,-0.0282284932,-0.108324158,0.0145117061,-0.0417068755
-0.0716977672,0.0653336721,-0.01339735,-0.0767376799,0.00697170736,-0.0153626088
-0.0377530841,0.0311977693,-0.004021458,-0.0402647167,0.00189646141,-0.0012961089
-0,0,-0,-0,0,0
""",
"""Xa,Ya,Xb,Yb,Xc,Yc
1.53275476,1.29124096,1.53275476,1.29124096,1.53275476,1.29124096
1.41851461,1.3179073,1.32349571,1.37293193,1.22728967,1.42469027
1.30482688,1.33860863,1.11390554,1.43623269,0.92047715,1.52019733
1.19212601,1.35345575,0.906628171,1.48121791,0.620247573,1.57731514
1.08083436,1.36257974,0.70414091,1.5081807,0.333738298,1.59654328
0.971360823,1.36613122,0.508728173,1.51762301,0.0671509514,1.5792805
0.86409954,1.36427965,0.322458753,1.51024365,-0.174356014,1.5277561
0.759428619,1.35721245,0.147166733,1.48692409,-0.386738318,1.44494247
0.657708951,1.34513414,-0.0155637598,1.44871245,-0.567100277,1.33445165
0.559283091,1.32826538,-0.164409858,1.39680557,-0.713693649,1.20041864
0.464474197,1.30684204,-0.298317259,1.33252979,-0.825882843,1.04737515
0.37358505,1.28111412,-0.416503546,1.25732034,-0.904079356,0.880117109
0.286897154,1.25134473,-0.518457553,1.17269994,-0.94964909,0.703569525
0.204669906,1.21780894,-0.603934911,1.08025654,-0.964796812,0.522652373
0.127139857,1.18079266,-0.672949899,0.981620859,-0.952432556,0.342150912
0.054520049,1.14059148,-0.725763822,0.878443674,-0.916025063,0.166593779
-0.0130005598,1.09750943,-0.762870149,0.77237336,-0.859447526,0.000141847634
-0.0752575819,1.05185784,-0.784976692,0.665033865,-0.786820924,-0.153509437
-0.132111601,1.00395401,-0.792985157,0.558003417,-0.702360041,-0.291211988
-0.183448483,0.954120022,-0.78796839,0.452794213,-0.610226983,-0.410429459
-0.229179599,0.902681468,-0.771145718,0.350833334,-0.51439653,-0.509282752
-0.269241951,0.849966161,-0.743856752,0.25344512,-0.418537105,-0.586575876
-0.303598219,0.796302884,-0.707534074,0.161835199,-0.325910476,-0.641801909
-0.332236711,0.742020119,-0.663675214,0.0770763649,-0.239292569,-0.675129345
-0.355171219,0.68744479,-0.613814327,9.6456391e-05,-0.160916947,-0.687369654
-0.372440797,0.632901012,-0.559493992,-0.0683316228,-0.0924417433,-0.679927354
-0.384109443,0.57870886,-0.502237515,-0.127597644,-0.0349399604,-0.654734369
-0.390265697,0.525183154,-0.44352213,-0.177259471,0.0110876834,-0.614170829
-0.391022153,0.472632265,-0.384753439,-0.21704611,0.0456789686,-0.560974819
-0.386514889,0.421356957,-0.327241425,-0.24685837,0.0693576909,-0.498143854
-0.376902816,0.371649247,-0.272178302,-0.266767156,0.0830653066,-0.428831024
-0.362366946,0.323791308,-0.220618426,-0.277009415,0.0880799957,-0.3562389
-0.343109587,0.27805441,-0.173460425,-0.277981839,0.0859267729,-0.283514284
-0.319353461,0.234697896,-0.13143157,-0.270232383,0.0782824905,-0.213646839
-0.291340752,0.193968211,-0.0950743189,-0.254449761,0.0668796577,-0.149374503
-0.259332092,0.156097971,-0.0647346717,-0.231451043,0.0534129529,-0.0930983558
-0.223605476,0.121305091,-0.0405516077,-0.202167545,0.0394521443,-0.0468093344
-0.184455124,0.0897919569,-0.0224460316,-0.16762919,0.0263648986,-0.0120288264
-0.142190277,0.0617446653,-0.010105779,-0.128947567,0.015252758,0.010235222
-0.0971339538,0.0373323123,-0.00295798008,-0.0872979159,0.00690381857,0.0195155059
-0.049621651,0.0167063492,-0.000100392226,-0.0439002658,0.00176856899,0.0158951676
-0,0,0,-0,0,0
"""]
if __name__ == "__main__":
    main()
