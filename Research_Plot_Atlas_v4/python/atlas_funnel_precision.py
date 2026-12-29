"""精度漏斗图  /  Funnel plot   ·   funnel_precision
展示估计与标准误，标出固定效应中心和近似界限
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_funnel_precision.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  共同效应   /   tide   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
  02  轻微异质性   /   spectrum   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
  03  较大异质性   /   prism   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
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
        "name": "共同效应",
        "x": "Effect estimate",
        "y": "Standard error",
        "h": ["Effect", "SE"],
        "note": "各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。",
        "palette": "tide",
        "rows": 60,
        "cols": 2,
        "seed": 628451159,
    },
    {
        "name": "轻微异质性",
        "x": "Effect estimate",
        "y": "Standard error",
        "h": ["Effect", "SE"],
        "note": "各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。",
        "palette": "spectrum",
        "rows": 60,
        "cols": 2,
        "seed": 1014773485,
    },
    {
        "name": "较大异质性",
        "x": "Effect estimate",
        "y": "Standard error",
        "h": ["Effect", "SE"],
        "note": "各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。",
        "palette": "prism",
        "rows": 60,
        "cols": 2,
        "seed": 1266353787,
    },
]
KEY = "funnel_precision"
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
        effect, se = D.T
        if (se <= 0).any():
            raise ValueError("SE must be positive")
        w = 1 / se**2
        avg = np.average(effect, weights=w)
        ci = 1.96 / np.sqrt(w.sum())
        if KEY == "meta_forest":
            for i, z in enumerate(effect):
                horizontalCI(
                    a,
                    i + 1,
                    z - 1.96 * se[i],
                    z,
                    z + 1.96 * se[i],
                    P[0],
                    "s",
                    np.sqrt(w[i] / w.max()) * 10 + 2.7,
                )
            k0 = len(effect) + 1.4
            a.add_patch(
                Polygon(
                    [(avg - ci, k0), (avg, k0 - 0.39), (avg + ci, k0), (avg, k0 + 0.39)],
                    fc=P[1],
                    ec=P[1],
                )
            )
            a.axvline(0, c=grey, ls=":", lw=1.1)
            a.axvline(avg, c=P[1], ls="--", lw=1.02)
            a.set_yticks(
                [*range(1, len(effect) + 1), k0],
                [f"S{i+1:02}" for i in range(len(effect))] + ["Pooled"],
            )
            a.set_ylim(k0 + 0.7, 0.3)
            a.grid(False, axis="y")
            axes_label(
                a,
                "Effect estimate",
                None,
                f"Common effect   /   {avg:.2f}  [{avg-ci:.2f}, {avg+ci:.2f}]",
            )
        else:
            lim = se.max() * 1.09
            a.fill_betweenx(
                [0, lim],
                [avg, avg - 1.96 * lim],
                [avg, avg + 1.96 * lim],
                fc=tint(P[0], 0.87),
                ec=P[0],
                ls="--",
            )
            a.axvline(avg, c=P[1], lw=1.3)
            a.scatter(effect, se, s=32, c=[P[0]], ec="white", alpha=0.83, lw=0.45)
            a.set_ylim(lim, 0)
            axes_label(a, xl, yl, "Reference limits   /   pooled effect ± 1.96 SE")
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


def horizontalCI(ax, y, lo, mid, hi, c, marker="o", ms=6):
    ax.plot([lo, hi], [y, y], c=c, lw=1.6)
    ax.plot([lo, hi], [y, y], c=c, marker="|", ms=7, ls="none", mew=1.25)
    return ax.plot(mid, y, marker=marker, c=c, ms=ms, lw=0)[0]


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
SAMPLES = ["""Effect,SE
0.402692284,0.307058037
0.0610987054,0.0601374582
0.244852809,0.159328361
0.0208531067,0.315184569
0.231316534,0.138058596
0.62879469,0.39198004
0.621278181,0.148278517
-0.0581549743,0.421248027
0.13609694,0.1730018
-0.0238119134,0.160896992
0.527679306,0.273028892
-0.0896751877,0.176371143
0.427696361,0.251198633
0.0875450671,0.0870898313
-0.22238162,0.244079486
0.440984429,0.427368857
0.123374084,0.220042388
0.123263825,0.0748462435
0.0368214418,0.423714472
0.0383874452,0.108127932
0.353595338,0.354812433
0.350033902,0.131689436
-0.120225283,0.410999939
0.0523379002,0.301269961
0.221874491,0.395224406
0.075184369,0.117770222
0.481428626,0.227324485
-0.237293853,0.233296703
-0.0943795053,0.343698531
0.317847722,0.369765593
0.220643801,0.339800568
0.161280359,0.0895330119
0.263838342,0.103289955
0.324482075,0.225777278
0.24234704,0.209495967
0.118402737,0.147908492
0.27398562,0.126401329
0.00777080472,0.414707905
0.0598285887,0.0789620985
0.00498639035,0.16865706
0.153337362,0.17168682
0.229406549,0.133852145
0.261876055,0.111344982
0.743101042,0.25842615
0.485424759,0.385247726
0.302650932,0.256025307
0.233063967,0.1312714
-0.12649523,0.368875578
0.186510464,0.0849713841
0.35926765,0.298429019
0.319048999,0.317326468
0.0322213988,0.270702359
-0.11433617,0.224980226
0.0332249017,0.162038189
0.300380044,0.266565693
0.632239759,0.328019416
0.498981747,0.248281413
-0.231626647,0.317953138
-0.324923447,0.400221355
0.581449903,0.427404983
""",
"""Effect,SE
0.148072667,0.0878724671
0.479117042,0.244403747
0.0728379498,0.262864073
0.0896425438,0.190749383
0.101225592,0.161204679
0.143737501,0.253331645
0.141854172,0.224222377
0.430230339,0.201457757
0.0426535075,0.157086298
-0.0672318092,0.178318577
0.202438388,0.139194788
-0.062619046,0.294674632
-0.211380969,0.40607341
0.381490619,0.368846343
0.130458306,0.326474112
0.44946006,0.182475816
-0.379465621,0.35655292
0.060128849,0.238381304
0.0357480822,0.307648288
0.0935399388,0.197529766
0.232349065,0.0852783766
-0.0999983847,0.138442004
0.112122745,0.306268215
-0.195602734,0.417065992
0.137558212,0.23693617
0.657585913,0.296952755
0.125333949,0.216209786
-0.0120629918,0.144153173
0.139273363,0.377815355
0.529199448,0.293954652
-0.33197424,0.184128753
0.287458381,0.100845735
-0.1313378,0.400078884
-0.0214349471,0.366289653
-0.0886753149,0.317699778
0.340290867,0.174003939
0.158710342,0.386917347
0.473321324,0.142635888
-0.127265203,0.395197275
0.478675273,0.162655588
0.341794,0.29658571
-0.176399675,0.322023399
0.08833229,0.0810353986
0.417558141,0.188939161
-0.125376807,0.0737417273
-0.0155082545,0.233794694
-0.0404683138,0.0634703555
0.292170374,0.15734492
0.620511434,0.399796803
-0.0800336249,0.231574188
0.0729216158,0.401586774
0.293850627,0.220594025
0.260741131,0.0856363694
0.276269673,0.248622881
0.202863403,0.202260505
0.506510283,0.203331616
0.147029888,0.174915152
-0.129616442,0.273216989
0.386484863,0.228778594
-0.0159266771,0.157750348
""",
"""Effect,SE
0.236306833,0.157561246
0.038004059,0.414852087
0.458540653,0.202147268
0.556135751,0.243350569
-0.249640852,0.163385627
0.196117841,0.140404334
0.416826373,0.161736559
0.540724193,0.375194197
-0.254499662,0.258337095
0.752497314,0.419884071
-0.371016728,0.193750704
-0.0941585813,0.207155126
0.122414571,0.14480935
-0.285015358,0.120545908
-0.237494803,0.114769573
0.582564818,0.233371714
-0.40324442,0.311024075
0.247595786,0.127543302
0.44459269,0.398515179
-0.352513816,0.369921766
0.151085136,0.131102334
0.070973414,0.123222317
0.032457675,0.382417664
0.511102382,0.109886794
0.0231368561,0.212800577
-0.0509049082,0.0942434297
-0.00944565273,0.0948908005
-0.184289467,0.319453698
0.0584125334,0.192817166
-0.138776366,0.233635481
0.138098557,0.0602771966
-0.033272007,0.0601688598
0.285143321,0.147633118
0.290219253,0.166772913
0.091441176,0.304465389
0.234830134,0.11057715
0.155857068,0.356381562
-0.0991612541,0.326319437
0.365722,0.312180022
0.548673461,0.218778059
0.241675362,0.164889344
-0.173984189,0.160210349
0.120175776,0.128998758
-0.761329154,0.420374933
-0.282823037,0.360603943
-0.309035407,0.210412289
-0.405126129,0.421298255
-0.145100797,0.117237867
0.599995761,0.235724594
0.430024735,0.252110439
0.285010332,0.40253706
-0.0489773488,0.0953640544
0.0113488819,0.2226813
0.622515258,0.337348393
-0.0183226721,0.338793217
0.620128291,0.254070272
-0.0666721949,0.393680966
0.468913709,0.247845796
0.00903366931,0.147729691
0.134571026,0.106246848
"""]
if __name__ == "__main__":
    main()
