"""洛伦兹曲线与均等差距  /  Lorenz and equality gaps   ·   lorenz
各组累计份额、基尼系数及与完全均等线的差距
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_lorenz.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/thomasp85/patchwork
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
        "palette": "mineral",
        "rows": 48,
        "cols": 4,
        "seed": 82307001,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "thermal",
        "rows": 64,
        "cols": 4,
        "seed": 502183427,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 80,
        "cols": 4,
        "seed": 1793689237,
    },
]
KEY = "lorenz"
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
    figsize=(9.35, 4.75),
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
        if D.min() < 0 or (D.sum(0) <= 0).any():
            raise ValueError("Nonnegative observations required")
        a.set_position([0.089, 0.161, 0.366, 0.664])
        b = f.add_axes([0.588, 0.161, 0.377, 0.664])
        t = np.linspace(0, 1, n + 1)
        a.plot(t, t, ls="--", c=grey, lw=1)
        handles = []
        names = []
        for i, v in enumerate(D.T):
            share = np.r_[0, np.cumsum(np.sort(v))] / v.sum()
            g = 1 - np.sum((share[1:] + share[:-1]) / n)
            trace(a, t, share, i, None, False)
            handles.append(trace(b, t, t - share, i, None, True, ms=4.7))
            names.append(f"{h[i]}   G = {g:.3f}")
        f.legend(
            handles,
            names,
            ncol=m,
            loc="upper center",
            bbox_to_anchor=(0.528, 0.977),
            columnspacing=1.48,
            handlelength=2.32,
            fontsize=9.4,
        )
        for ax in (a, b):
            ax.set_xlim(-0.018, 1.018)
            ax.set_xlabel("Cumulative sample fraction", fontsize=10.1)
            ax.grid(axis="y", lw=0.46)
        a.set_ylabel("Cumulative value share", fontsize=10.1)
        b.set_ylabel("Equality line minus observed share", fontsize=10.1)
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
SAMPLES = ["""A,B,C,D
4.01153617,5.10418034,4.74206782,6.63998171
4.87285948,4.63865272,4.92375512,5.9149533
4.54583538,3.7059435,4.90485117,5.09481581
3.84567649,4.61543602,5.18871647,4.5542026
4.84424155,4.58646965,5.34997111,6.01158215
3.98557713,4.2108787,6.19503033,5.77698309
3.79595231,4.92116967,4.89312591,5.96766271
2.91386106,5.11551044,6.5023864,5.64392446
4.11328069,3.25339141,4.30437748,5.47801611
3.32877323,4.57923965,4.49590846,6.68297638
4.80230542,4.70209712,5.54746978,5.49892846
4.59274553,3.8381009,5.7897323,6.05118261
3.71728906,4.64692835,5.23934979,6.41859273
3.68522377,4.6102756,5.03405035,4.95502629
4.02289821,4.44654447,4.23602495,5.8969993
4.26089854,4.39084894,4.16353333,6.13501698
4.3914569,4.34249904,4.84562696,5.65222406
4.77964894,4.70100129,5.92300376,4.99221449
3.80923638,4.2570951,4.83137361,4.58002556
4.56284422,2.98449954,4.94616558,6.09766399
4.30045594,5.30922208,3.58734154,5.84961667
4.72043196,5.31731808,5.00527805,5.51067319
3.66166972,4.52196342,5.44575028,5.35106151
3.78658294,4.0210746,4.61527801,5.43219636
4.5677483,4.00777972,5.04600856,4.92390991
4.32788308,4.41661119,4.77963167,5.24558681
4.3303318,4.70166713,4.6377883,5.20551015
3.76824932,5.35233696,4.5691545,6.02573602
4.65311528,3.51991052,5.38940654,5.6124623
4.14321384,4.93610834,5.17310203,4.64518497
4.3379554,5.01061301,3.90841046,5.81489797
3.31271246,4.85432289,5.34615569,5.27497816
3.78712389,4.53784946,5.06129824,5.78859265
3.95511681,5.00019813,5.18144897,6.14358383
3.70992635,4.15619871,6.03115988,5.70851859
3.73797556,4.7415049,5.52411474,5.58490627
4.21983227,4.3779116,5.42785031,6.36267485
4.84766692,4.3203281,6.0334199,6.15187522
3.75907541,4.59276504,5.30152178,5.25159189
2.97973587,4.14822959,5.15866872,4.75485819
3.8373353,3.78207643,5.86504549,4.48466363
3.941318,4.9685411,5.07547612,6.0321863
3.87990852,4.28417053,5.3230639,5.56040765
3.40944079,4.77194737,6.65709847,5.14816677
3.85379655,4.48391709,4.73604882,6.04792346
3.5206565,5.06433103,5.19525902,6.06474755
4.13258016,4.94466449,4.80655221,5.72922485
3.42402756,4.08671846,5.7493599,5.68509881
""",
"""A,B,C,D
3.95965965,2.91368625,4.17905017,5.52858405
3.84809734,4.30232889,4.83295927,5.22361905
3.29297725,2.65146325,4.70697837,3.47363773
3.84106829,3.52736904,4.51349707,4.77595249
3.52054902,3.54786386,4.4530587,4.15725803
3.95691179,3.99726089,4.768697,3.79238212
3.52464352,3.94635971,4.55992455,3.92720662
4.23913541,4.58428265,4.91236751,5.60398503
4.21943959,4.04204904,5.13072258,4.30490211
3.26315871,3.71185772,3.45062045,5.64439563
3.59946469,3.6957569,4.35881445,4.42514715
3.92039301,3.64685392,4.12641802,6.25009172
3.78494801,3.2349291,4.1693713,5.38543014
3.19708475,5.06319981,4.64325551,3.97137881
3.95207027,3.61391419,4.0406225,5.44473316
3.30706784,3.42528049,3.84717249,4.01574082
4.52261984,5.24372736,4.32262148,5.01932928
3.79614352,4.69733136,5.42376409,4.04135573
3.70800263,4.01804612,4.86268614,5.13841136
3.97740461,5.32284647,4.54267723,4.72718075
3.73228034,6.37103221,5.47391877,3.78998823
3.62686333,3.83304126,4.14481054,4.65700003
3.89610888,3.90806417,3.81497092,3.64468583
4.45233753,4.0998597,4.18711133,3.70856474
3.64567188,4.99157829,3.55036644,7.17779999
3.72006516,3.94187775,3.75569022,4.88523454
3.6519448,3.69140434,3.33072086,5.03255619
4.25181402,3.39462608,3.79165063,3.16975936
4.6743315,5.41767097,3.36509076,4.71416826
3.1976425,3.43630181,4.77652562,4.23418967
3.99072378,3.73310975,4.71526216,4.98865036
4.05456455,5.63808347,3.88818643,6.01344453
4.38714,5.56687895,3.49065931,5.06425736
3.72445784,3.66333763,3.45652456,4.41865697
4.77506163,3.33103276,4.18348141,4.09106008
3.78187449,3.5063315,4.84506685,3.83561271
3.45339668,4.46897613,5.43675505,3.26321651
3.45035854,5.38242193,4.79691932,3.67685312
3.70872115,3.38693646,3.86816875,4.33964574
3.79054858,5.15814166,3.44745006,5.3844567
3.58382481,8.59132489,4.28689168,5.15836438
3.20101862,3.36080279,4.22553648,3.57564712
4.97139316,5.61665886,3.65399665,4.90446903
3.80098278,3.85109005,4.54994336,5.07058886
3.97005887,3.7328669,4.26295345,3.00155135
4.47911884,4.02608474,4.42184836,4.32989604
3.92980617,5.39257054,4.60900307,4.41144274
3.32315528,3.58609497,4.12657195,3.87761182
3.3553081,4.6501053,3.90422717,6.88699193
3.61907246,4.15843327,5.38062963,4.25422573
3.86174204,3.57259883,5.49448589,4.83990317
3.50608463,7.31276781,4.59616443,4.60079568
3.54608703,4.76602395,3.97323339,4.23191685
3.73398913,4.11850218,4.78893642,4.21388383
3.3079472,4.10682567,3.97780114,2.94371784
3.19495735,2.73779383,4.41668554,4.39781365
3.57479074,5.12547217,4.77674593,5.9578533
4.29822597,4.77034329,4.06486835,4.21706592
3.35233838,3.55381207,3.6115396,5.43836757
3.50457774,4.60644408,4.62887252,7.39311631
3.60781391,4.05030806,4.80220575,4.2107908
4.66775966,3.34367456,3.86395166,4.19186609
3.93298427,4.049677,4.13552539,3.82650997
4.20131937,3.64833972,4.99973456,3.93664594
""",
"""A,B,C,D
4.84728416,4.45174578,3.95540218,5.32895273
4.3217108,4.58656378,7.37164943,4.68783689
4.109331,4.28150276,5.71899489,6.50134166
4.17451073,5.96420465,6.09800479,6.94099288
5.61335243,4.67623236,5.26528442,6.28225432
3.80674227,6.23201831,5.06112001,6.34453604
3.90820153,5.5301329,4.58215172,6.46257471
5.43624712,4.34611877,6.69990118,6.46302113
4.39231237,6.25468945,5.57040178,6.13902509
4.2795731,4.88546728,4.95622958,6.13807415
4.14700921,4.69661228,5.52293901,6.64624416
4.44108807,4.04067562,5.23180691,6.41367437
5.26207258,4.78685852,4.2022757,6.28687399
6.12028525,6.29486843,4.87506766,6.62494225
4.0200701,4.1534829,3.84374577,6.75042684
6.38171321,6.44555279,5.45859144,6.31602322
4.11007041,6.00902161,4.6691004,6.3320953
4.7209531,4.82540246,5.02830308,6.77646318
4.24919017,4.50337707,5.20901859,6.63919502
5.74720153,4.46992787,5.42006803,6.24257026
3.99984879,5.07543871,6.74151572,6.19501804
4.59994442,4.3966903,6.18991285,5.32319508
3.90010587,4.68354135,4.92431994,5.24217619
4.2919454,4.34046333,7.08896447,5.36139246
4.09719457,5.27273667,5.09907387,5.26522163
5.91564469,4.66554786,5.61495419,6.46082939
4.10910155,6.30454762,4.83943957,5.14333077
5.43859207,4.0870506,4.02561385,6.8582029
4.22970527,4.44107056,4.58606772,6.48092428
4.666153,6.19779228,4.16547329,6.63252759
4.21002178,5.82121447,5.62368103,6.20271888
3.74631523,6.41052586,3.9489882,6.63155708
4.09771925,4.6584757,4.78808058,6.43654379
6.33538291,4.05841569,6.70578226,6.5812269
3.87918488,6.30030468,7.06757343,6.84999238
4.2408979,6.87855477,4.03221346,6.3460252
4.18209242,5.82704433,6.23149414,6.50678757
5.8869237,5.49978391,4.95754322,4.63600751
4.12272667,4.89986084,5.96257162,4.81223461
5.77630618,4.12312379,4.41772217,6.35995437
4.12354192,6.24084429,4.65556615,7.06500706
4.04478802,5.77974067,6.32639422,5.14186336
4.54529397,6.25406515,5.38822409,5.07315753
4.1422088,4.97351009,4.45516145,6.8290027
3.96778156,5.02576729,6.40765894,4.85862746
4.33493638,3.82924578,6.07620184,6.45427062
4.79003175,4.15605454,6.25012237,7.14920724
3.66105018,6.47945764,6.00839389,6.29373883
3.94867704,6.51595418,5.88041546,6.31472486
5.97344508,5.0983624,4.29325787,4.75746551
4.42662069,6.51688668,6.07870819,6.12458922
5.57874085,5.91673868,3.90102822,4.89826226
4.36112254,5.37253647,4.80275321,4.82513415
3.79241196,4.01915479,6.25522683,4.82464642
3.80730809,5.87572712,5.86517864,4.57486752
5.7403157,3.90183403,5.51013525,5.19530625
4.31308801,4.69372648,6.46223688,6.66607248
4.68922828,4.61622797,4.55700306,4.55089753
4.44898909,4.4318071,5.8151336,5.13278416
4.28432362,6.62400069,5.30123554,4.97082889
4.96034947,6.046869,5.01616925,6.3471465
5.78393527,6.40946862,5.17000913,6.82225759
4.43114539,6.2412376,5.37932004,6.04103517
5.85596519,6.10980111,4.03675324,5.67380177
3.83637043,4.44821302,5.25568408,4.95858634
4.01011585,6.41408758,4.99447137,6.52493245
4.32816166,4.81711235,6.18739276,5.36194594
5.94514348,4.54194645,3.59665066,6.83361218
4.63515132,4.73758467,5.77604715,6.55501374
4.54545239,6.42509133,5.85950263,4.8131888
4.83440589,5.7693178,4.50638882,6.44292714
4.46285201,3.94789747,5.60029939,6.42103974
4.45070404,6.21584764,4.42659618,5.14621537
4.19314455,5.9835062,7.26498404,5.02987382
4.31083527,6.12234253,3.43485544,4.58116604
4.85568156,6.1298254,4.4707163,6.15443146
5.52088967,3.81904054,4.36824243,5.25025299
4.2551849,4.23753611,4.72532425,6.74471297
5.64471806,4.71627853,4.92030468,6.51171353
4.73404587,4.49875125,4.09561754,5.10356722
"""]
if __name__ == "__main__":
    main()
