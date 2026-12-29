"""方向玫瑰与角度直方图  /  Rose and angular histogram   ·   polar_hist
同一分箱的方向分布与角度频数，零度向右、逆时针增加
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_polar_hist.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  东北方向   /   tide   ·   各行是方向角，单位 rad，逆时针为正，右方为零。
  02  西偏北方向   /   spectrum   ·   各行是方向角，单位 rad，逆时针为正，右方为零。
  03  南偏东方向   /   prism   ·   各行是方向角，单位 rad，逆时针为正，右方为零。
参考入口  https://matplotlib.org/stable/gallery/pie_and_polar_charts/polar_bar.html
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
        "name": "东北方向",
        "x": "Direction",
        "y": "Count",
        "h": ["Angle"],
        "note": "各行是方向角，单位 rad，逆时针为正，右方为零。",
        "palette": "tide",
        "rows": 350,
        "cols": 1,
        "seed": 1056899385,
    },
    {
        "name": "西偏北方向",
        "x": "Direction",
        "y": "Count",
        "h": ["Angle"],
        "note": "各行是方向角，单位 rad，逆时针为正，右方为零。",
        "palette": "spectrum",
        "rows": 350,
        "cols": 1,
        "seed": 670453891,
    },
    {
        "name": "南偏东方向",
        "x": "Direction",
        "y": "Count",
        "h": ["Angle"],
        "note": "各行是方向角，单位 rad，逆时针为正，右方为零。",
        "palette": "prism",
        "rows": 350,
        "cols": 1,
        "seed": 1357996053,
    },
]
KEY = "polar_hist"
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
    figsize=(9.25, 4.75),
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
        hist = KEY == "polar_hist"
        a.set_position([0.026, 0.159, 0.427, 0.721])
        b = f.add_axes([0.564, 0.159, 0.398, 0.721])
        a.set_aspect("equal", adjustable="box")
        a.set(xticks=[], yticks=[], xlim=(-1.28, 1.28), ylim=(-1.28, 1.28))
        a.grid(False)
        t = np.linspace(0, 2 * np.pi, 240)
        for k in range(1, 5):
            a.plot(0.25 * k * np.cos(t), 0.25 * k * np.sin(t), c="#a0aebe", lw=0.63, zorder=0)
        for k in range(8):
            theta = k * np.pi / 4
            x = np.cos(theta)
            y = np.sin(theta)
            a.plot([0, x], [0, y], color="#b9c5d2", lw=0.63, zorder=0)
            centerLabel(a, x * 1.136, y * 1.136, f"{45*k}°", 9.1)
        if hist:
            cnt, edges = np.histogram(
                np.mod(D[:, 0], 2 * np.pi), bins=np.linspace(0, 2 * np.pi, 19)
            )
            mx = cnt.max()
            angles = np.rad2deg(edges[:-1])
            c = tint(P[0], 0.22)
            for v, ang in zip(cnt, angles):
                a.add_patch(Wedge((0, 0), v / mx, ang, ang + 20, fc=c, ec="white", lw=0.85))
            b.bar(angles, cnt, width=20, align="edge", fc=c, ec="white", lw=1.1)
            b.set_ylabel("Count")
            panelName(a, "Angular distribution")
            panelName(b, f"Counts per 20° bin   /   n = {len(D)}")
            a.set_xlabel(f"Outer ring = {mx} events", fontsize=10)
        else:
            if D[:, 1:].min() < 0 or D[:, 1:].max() <= 0:
                raise ValueError("Use nonnegative response")
            mx = D[:, 1:].max()
            angle = D[:, 0]
            handles = []
            for i, v in enumerate(D[:, 1:].T):
                trace(a, v * np.cos(angle) / mx, v * np.sin(angle) / mx, i, None, False, lw=1.87)
                handles.append(trace(b, np.rad2deg(angle), v, i, h[i + 1], True, lw=1.75, ms=4.4))
            panelName(a, "Angular response")
            a.set_xlabel(f"Outer ring = {mx:.3g}", fontsize=10)
            b.set_ylabel(yl)
            doubleLegend(b, handles, h[1:])
        b.set_xlim(0, 360)
        b.set_xticks(np.arange(0, 361, 60))
        b.set_xlabel("Direction (degrees)")
        b.grid(axis="y", lw=0.52)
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


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


def centerLabel(ax, x, y, text, sz=9.4, ha="center", bold=False):
    return ax.text(
        x,
        y,
        text,
        va="center",
        ha=ha,
        color="k",
        fontsize=sz,
        fontweight="bold" if bold else "normal",
        zorder=9,
    )


def doubleLegend(ax, handles, labels, k=3):
    return ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.018),
        borderaxespad=0,
        ncol=k,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.2,
        fontsize=9.7,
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
SAMPLES = ["""Angle
0.28094817
1.30096005
-0.616062472
-0.496206721
-0.243525311
1.91953994
0.290933125
-1.40864144
0.137522696
0.739760432
0.474984405
1.56769654
-0.44470119
-0.680008376
0.19478479
-0.00632833898
2.57552709
-0.38410996
2.21561046
0.98929072
-0.684090836
0.849008049
0.165441052
0.954549616
1.44025561
0.943627718
-0.67471085
0.701086076
0.83903531
1.30955292
1.22258305
0.502391751
0.744052924
1.06092402
0.347829736
-0.42179011
0.573989353
0.118955476
2.62192864
0.942572932
0.765779727
-0.0271812933
0.422293712
0.242691076
-0.404314348
2.18166983
2.08487373
1.48590104
0.990757683
-0.280266209
0.870548085
-0.312810642
1.86105542
-0.0119068044
1.0636494
0.695493762
0.563153758
0.978628577
0.466882156
0.720109753
0.717500783
1.60090148
2.11177451
0.563313779
1.29628665
1.72266719
2.12637082
0.808008672
0.673395695
-0.868974611
0.356656989
2.18843291
0.141681353
0.0675309594
-0.646700995
1.85059857
1.82615361
0.989660347
0.417304379
-2.59049288
0.869954885
0.82368543
-1.39328971
0.89669707
-0.0268453426
0.333736447
2.51994911
0.259335873
-0.499791886
0.644301888
1.67699494
0.628505876
0.619207858
0.364733275
0.939336673
0.754778452
-0.088595248
0.157198738
-0.219053516
0.563599611
1.11944458
0.630850295
1.16053554
1.05573624
-0.325284449
2.08403582
1.94936732
1.35345974
0.104114001
0.685183258
1.43815082
2.48590654
-2.45234646
0.166990727
2.12706758
1.57407078
1.5105198
0.268980551
1.05973048
1.60206112
0.680785131
0.952539422
0.752682917
-0.672605274
1.5586996
1.12890159
1.64883947
0.783037703
-0.809652179
1.88718331
0.894268574
0.0722219923
0.318372889
0.586922395
0.715624792
-0.258418759
-0.289001871
0.118913983
-0.201666719
1.57202861
-3.08912356
1.12940739
0.99737378
0.143156468
0.298273088
-1.82537424
-0.60548872
0.387795864
1.88874953
1.53396644
1.36635969
1.59834586
0.0237254259
0.563871894
2.88121694
0.143963674
1.34350719
1.4827374
0.71605635
-0.754278547
0.759889343
0.938421127
0.76385706
1.07894742
0.951921835
0.088797981
-0.104171943
0.615386724
-0.0559488999
2.98297454
0.580490035
0.786374226
-0.356808211
0.247519317
1.1746262
2.07589105
0.288598312
-0.253505227
1.41096536
-2.37695856
1.22520457
-2.93650551
1.41262087
1.55680521
0.157592874
-0.591739608
0.318994162
0.448815651
-1.56359035
0.486955701
1.19048563
1.3919007
-0.921416138
0.214908475
-0.0685938769
-0.182364001
0.540695506
-0.0589653228
1.47571654
1.96986107
-0.504694364
0.321100277
-0.381522745
-1.36229666
1.4347978
-0.546621675
-0.00209773656
1.32246958
-0.205126542
0.655076129
0.554521402
0.782141606
1.53949613
1.51639234
-0.0315483734
-0.327599829
0.740921693
0.182440407
1.16895722
0.226227593
1.74005512
0.463849286
1.09809142
0.16973768
0.491575109
1.17292885
1.51299114
1.29682807
0.90449586
1.17138141
0.435793956
0.733337194
1.43395521
1.8588793
-0.656103106
1.51877975
1.00345801
1.77913447
0.876851445
0.545604589
1.03748562
1.86003211
1.45079529
0.0867928963
0.793423589
3.0745195
0.946482078
-0.0469573802
0.417622901
2.50702964
-0.199243346
0.486624817
-0.818314877
0.506065302
0.756109328
0.92723687
-0.169624142
1.22804982
0.38707811
2.48109582
1.57706774
1.69841074
-1.64669546
0.42525293
1.16394878
1.02061051
0.825818412
1.9377385
1.10981066
1.32454086
1.68443658
0.461109125
2.00512278
1.46234713
0.996914026
1.06576223
1.24600346
0.910823332
0.500311891
0.311731058
0.496396451
1.16531409
0.818959669
1.33149281
0.763666469
1.61341531
0.871405677
-0.0270393591
1.54402041
0.235020347
-1.02283876
1.11951145
0.253696319
0.904880117
0.353243116
-0.149391739
0.0598987377
-0.575919245
0.646119584
1.72752042
-0.499625127
1.8669866
0.75883596
-0.423048539
2.19312308
1.25809285
0.441150509
1.08527505
-0.458246869
-1.57495109
0.79542647
1.8826975
1.21551899
0.72741703
2.38550024
-0.119173492
0.531545489
2.33594811
1.14696457
0.418996963
-2.93982472
0.129287404
0.488094074
0.360163599
1.36181307
-0.50290681
-0.182875876
0.362246884
0.450931164
1.06659591
0.364463256
0.648496531
2.7676279
0.441600846
1.41713861
-0.476495615
1.12098133
1.63111486
-0.228560876
-0.373624451
-0.317222549
-0.747909964
1.38625153
0.55953618
0.683926716
0.160136897
0.374864647
-0.0254043422
0.523499719
0.734521263
""",
"""Angle
2.55931546
2.37784226
2.82020676
2.34658599
2.73099873
3.05636134
-2.95504207
-2.80659985
2.56794194
2.88635861
-2.74078386
1.71884182
2.49953661
2.5109129
2.52764755
2.439409
-2.96218875
-2.99698379
3.00464472
2.33935188
-3.08917484
2.90856614
1.45447938
2.76002767
-2.52670352
2.28921031
2.5520515
-2.9695891
1.90232252
-2.93772316
2.73391912
3.13175794
-2.77684925
3.06192278
1.68255035
2.86672305
3.06384698
2.71148918
2.41053118
2.39553046
1.99635898
2.45067464
2.7514612
2.85902728
2.46426638
-2.98260237
2.5480225
2.6867517
2.95878089
-3.0071368
2.95209875
2.59146352
3.04954677
2.10532751
-2.9030137
-3.06930355
3.0444651
2.31017935
2.13921197
2.66225502
1.99295721
2.69674839
2.84214338
-2.963019
-2.98168659
2.48135569
2.13233193
2.01163345
1.89105139
3.04383644
2.7428457
2.99622087
3.12683342
3.0886114
-2.94169516
2.79429443
2.75827478
2.84144873
2.79127627
2.87975915
2.77472831
-2.49187632
-2.86942604
2.05529835
2.37904968
2.20865113
2.05361837
2.39943387
1.79997493
2.22148873
2.4814403
-3.04531187
2.63279979
1.84982871
2.27673083
2.87026312
2.98537452
2.42333538
2.83441264
2.98186707
3.09505764
1.93988733
3.10381151
2.31954042
2.63009582
1.56101786
2.44658598
3.0819316
2.45652513
2.80665554
1.77917711
2.69064497
2.85115593
-2.97610959
2.60385835
2.2604259
2.67654414
2.35423744
2.95216337
2.48245314
2.97403871
3.12741106
2.44346419
2.59966444
2.62104353
-3.08011741
2.40101839
-2.21249996
-2.80999144
-2.17885287
2.46082506
2.65704844
-3.13246565
2.84380445
2.70574621
-2.96072656
-2.50581638
1.91255256
-2.7512545
2.80383878
2.99422755
-3.07705409
2.23549088
-2.11719601
2.28565132
2.17343038
-2.73931812
2.79062641
2.09264402
2.52257045
-3.10559285
-2.97011887
2.81905436
-2.89252761
2.58443651
2.8827614
-2.93065062
1.84374947
2.96508876
2.88950032
2.76835149
2.58444026
2.48179768
-3.05247017
2.5787178
2.09497018
2.34208684
2.96540754
-2.7778947
2.18776927
-3.06289854
2.35763566
2.28615493
-2.4710717
2.06937873
2.13939631
2.29765205
-3.04327898
3.08843499
2.93825138
1.97919412
2.32361029
2.55328642
1.80624026
2.64988268
3.06455243
2.4515981
-3.12651492
2.79914377
2.49347915
2.86442968
2.50218757
-2.79214342
2.72786709
2.9545585
3.07771588
2.61760562
2.27834389
2.17541975
2.01040673
2.19646546
3.09324173
2.9343283
-2.9588553
-2.52033741
-2.60067077
2.40783262
3.05794553
2.26394986
2.27468232
2.76962941
2.79771673
2.57258153
-2.18410869
-2.54922793
-2.70217041
-2.85013979
2.94862187
2.32046462
-3.10154696
-2.65298022
3.06396107
2.33696498
2.446748
1.72051979
-3.08866903
-2.81281391
1.8309749
1.77704565
-2.4628857
2.88322838
2.73612775
1.57479621
-2.97086084
2.92368316
2.38639016
2.30067939
2.78709988
2.19573351
-2.95276856
2.41985639
2.10632695
-3.06068781
2.95880947
2.58439212
3.00828199
2.93224146
2.94361212
-2.89091559
-2.19609633
1.48948239
-3.08324712
2.83369885
2.47169279
1.89036086
2.25781279
2.0318769
-2.92836146
-2.58839469
2.50964661
-2.33785234
-1.75563655
2.83683194
2.22304693
2.68887957
-2.70962233
-2.86876729
2.83387578
2.11754765
-2.94011588
2.57397291
1.64193555
2.35236141
-2.90360586
1.97204942
2.4498589
3.07330719
2.7954375
-2.7819138
-2.62535787
2.19366638
2.82334387
0.975300388
2.50829004
-3.05415176
2.33221269
2.72342098
2.85533739
2.93358276
2.53286242
1.85995202
2.6951751
-2.65214083
2.0343357
-1.85115336
2.57912315
2.84641701
3.10016614
-3.09554304
-3.12285634
-3.11046539
2.70711161
2.47827329
-3.04833112
-3.13062488
-2.15506156
2.91140687
-3.01939619
-2.51732372
3.00300302
3.13481055
2.77162009
2.01864529
2.91917957
2.53125764
-2.23129623
2.88595929
-2.90543734
2.67703738
2.52334268
-2.51343385
2.8032603
-2.95270595
2.90265787
2.98161499
-2.94189587
2.39546258
-2.38998982
2.73110163
-2.55350417
-3.02649813
2.60348285
-2.52358367
2.8681299
2.60004504
2.30073323
2.86049824
2.31725969
-2.97696443
2.85699463
1.98034432
2.25977396
2.67001641
2.66887504
-2.73327117
2.49033575
2.65925567
1.94386203
2.33327051
2.41580862
""",
"""Angle
-2.3881116
-0.725906343
-1.89656051
-0.0178318127
1.51957468
2.62534551
-1.81562362
-1.3560302
0.216074832
2.30622565
-1.48514429
-2.63994133
-1.58557166
0.508367108
-0.704893262
0.310007462
-1.56903956
-2.74275764
2.87225047
-0.779826613
-1.98185402
-1.57880942
-3.05893929
-1.87890431
-0.0424077525
-1.11928312
2.45660125
-0.436655952
-1.00256951
-1.45675014
2.56143201
-1.40504734
-0.499172794
2.40985031
-1.22704626
-2.20598468
-1.10886711
-1.33377409
-0.0916355648
-0.724734366
1.86964497
1.15572278
-1.73219689
-3.06281422
2.90119919
-0.694317766
-1.90931659
-1.48666159
-1.89881848
-2.70103311
2.35646487
-1.77553914
0.144381237
1.93736463
-2.09808499
1.11858359
2.52515535
-0.692848653
-0.047384992
-2.61348879
-2.17879548
3.09596572
-1.79095867
-0.389801518
-1.7114056
-2.525296
0.728552567
-0.750509528
-1.01080348
-1.6728958
1.77785379
-1.39854682
3.06429176
-3.09295055
2.35132081
-0.932345655
-1.39512228
-0.725033563
-0.61571888
1.37871216
-1.42143778
-2.62483836
-0.481720364
3.12774162
-0.672109596
-1.32338987
-1.9509712
-0.779546093
-2.77750814
0.889470806
-0.00728301424
-1.0543404
0.221715235
-1.29743413
-0.176272958
-1.16295212
-1.26649948
1.51008286
2.87162043
2.57724593
-0.862725731
-0.876962798
1.64551721
-1.04855071
-1.28947186
-1.23741647
-1.29116855
0.176587267
1.42414278
-1.19543881
-0.823449446
-0.594856993
-0.156604217
-2.50365786
-1.23714987
-1.53986496
-2.31869278
0.725983205
2.64941564
1.2878259
-1.01345005
-1.89770194
-0.289102702
-2.81607532
-1.62521636
1.93107989
-1.79013677
-1.27283211
-2.27641397
-0.0134633449
-1.17496039
0.830870709
-1.81095308
2.34491088
-1.72900527
-2.3423684
-1.87430891
0.175504055
-0.242954773
-1.52028573
-1.30336803
2.62296947
-0.404104066
-0.984536503
1.97462436
-2.15485852
-1.5802222
-2.10265241
-0.266902156
-3.0721042
0.198303267
-2.28507583
-1.20176036
-0.839835901
-1.2331529
-1.48830509
-1.8007345
-0.675475444
-0.114049043
-1.81397789
-2.91062797
-0.410263498
-1.43274146
-1.18643417
3.13254256
-1.27246172
-1.41141394
-1.38786887
-1.21146843
-0.596396615
-0.811322173
-1.59534804
-1.77291413
3.11001696
0.824756602
-0.345278848
-1.26280917
0.75324268
-2.04773049
-1.80667672
0.0196826758
0.564749255
-2.59854892
-0.0621817678
-1.45081442
-1.18554129
-0.571644678
2.59131396
-1.80286315
-0.188605145
0.631458945
-0.408510126
-1.45150912
-3.10565902
-2.46614734
-0.996300981
-1.52735665
2.967536
-0.855905149
-0.305508813
-2.10850074
-0.494223403
0.653145168
-2.80131544
2.5076068
-3.04801751
-2.29416916
0.172804481
2.96646826
-0.781052211
2.97597966
1.71299274
-2.09937651
-0.521547135
-2.26235368
-0.659950032
-1.74975967
-1.5381261
-0.154853809
1.61161691
-2.55018664
-1.83629163
-1.61708052
-1.63180301
-1.15720208
-0.186360318
-1.71441764
0.362406728
-1.34628139
-0.525075522
-1.34884847
-2.16080189
-1.14934542
0.163557283
-0.592789218
-0.55986636
-1.21811841
-2.43901056
-1.21104782
-0.594159426
-1.09636298
0.0160696468
-2.52063057
-0.288603005
1.1892317
-0.332606888
-2.5806502
-1.42395394
-0.494691879
-2.02159643
-2.27267837
-3.11924658
-1.39153017
-0.902396658
-1.37792253
-1.67353935
-1.61647303
-1.26885182
0.662632195
2.04549004
-0.97829888
-1.30244409
-1.56554964
-3.04028165
-0.920114117
-2.92279248
-0.465070603
0.633351787
-0.217481264
-2.02824777
-0.935335991
-0.598805193
2.53234946
0.0696411676
-1.31352112
2.2708042
-2.08357327
-1.4316075
0.115802803
-2.55931749
-1.41605581
-2.65690677
-0.436046267
-2.69910759
1.01024056
-1.07696935
-2.27055437
-2.22124183
-0.285787664
1.53785567
2.07049916
-0.911819306
-2.16755627
-2.14507384
0.0168610163
-1.06229812
-1.8106118
-0.779980736
-1.22618392
0.327321413
-1.35305454
-2.30399308
-1.80247974
-2.80626398
-2.86500293
-1.92073465
-1.12425342
0.85294082
2.80493962
2.97348003
-0.786918038
-1.01112507
-0.44577053
-1.34158939
-2.60374579
-2.13328442
-2.59228106
-1.95160978
-2.27980998
0.89008634
2.73265604
-1.59210154
-2.90171233
-1.83531593
-0.175158373
-0.0084107281
-0.949798324
-2.53865347
-0.911602931
-0.625730828
-1.62327763
-2.19020975
-2.57725519
-2.79685741
0.155774551
-1.20296253
-0.502942244
-2.22564303
-0.838335106
-0.363186815
-1.97464086
1.8002823
-1.95875276
-1.26169582
-1.42907461
0.623105048
-1.05385618
-0.593953176
-1.44683514
-1.01445409
"""]
if __name__ == "__main__":
    main()
