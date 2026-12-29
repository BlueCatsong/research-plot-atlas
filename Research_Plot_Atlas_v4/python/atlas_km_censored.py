"""含删失的生存曲线  /  Kaplan–Meier with censoring   ·   km_censored
从时间、事件及分组计算生存概率，单列删失点和风险人数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_km_censored.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  较少删失   /   bloom   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
  02  集中事件   /   coral   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
  03  早期风险   /   wash   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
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
        "name": "较少删失",
        "x": "Time (h)",
        "y": "Probability",
        "h": ["Time", "Event", "Group"],
        "note": "每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。",
        "palette": "bloom",
        "rows": 210,
        "cols": 3,
        "seed": 434303422,
    },
    {
        "name": "集中事件",
        "x": "Time (h)",
        "y": "Probability",
        "h": ["Time", "Event", "Group"],
        "note": "每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。",
        "palette": "coral",
        "rows": 210,
        "cols": 3,
        "seed": 15441924,
    },
    {
        "name": "早期风险",
        "x": "Time (h)",
        "y": "Probability",
        "h": ["Time", "Event", "Group"],
        "note": "每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。",
        "palette": "wash",
        "rows": 210,
        "cols": 3,
        "seed": 2011992210,
    },
]
KEY = "km_censored"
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
        groups = np.unique(D[:, 2])
        tmax = D[:, 0].max() * 1.04
        riskT = np.linspace(0, np.floor(tmax), 5)
        if KEY == "km_censored":
            # Align the body columns with the time ticks above, keeping labels within the table.
            a.set_position([0.03 + 0.95 * 0.16 / 1.22, 0.405, 0.95 / 1.22, 0.46])
            b = f.add_axes([0.03, 0.045, 0.95, 0.208])
            b.set_xlim(-0.16 * tmax, 1.06 * tmax)
            b.set_ylim(0.37, len(groups) + 1.65)
            b.set_axis_off()
            b.axhline(len(groups) + 0.48, c="black", lw=0.65)
            b.text(
                -0.085 * tmax,
                len(groups) + 1,
                "At risk",
                ha="center",
                va="center",
                weight="bold",
                fontsize=9.3,
            )
            for t in riskT:
                b.text(
                    t,
                    len(groups) + 1,
                    f"{t:g} h",
                    ha="center",
                    va="center",
                    fontsize=9.1,
                    weight="bold",
                )
        for i, g in enumerate(groups):
            z, event = D[D[:, 2] == g, :2].T
            times = np.unique(z)
            at = np.array([(z >= t).sum() for t in times])
            d = np.array([((z == t) & (event == 1)).sum() for t in times])
            km = KEY == "km_censored"
            value = np.r_[1, np.cumprod(1 - d / at)] if km else np.r_[0, np.cumsum(d / at)]
            xx, yy = stepCoords(np.r_[0, times], value)
            trace(a, xx, yy, i, f"G{int(g)}", False)
            if km:
                c = z[event == 0]
                a.plot(
                    c,
                    value[np.searchsorted(times, c, side="right")],
                    ls="none",
                    marker="+",
                    color=P[i],
                    ms=6.4,
                    mew=1.1,
                )
                b.text(
                    -0.085 * tmax,
                    len(groups) - i,
                    f"G{int(g)}",
                    ha="center",
                    va="center",
                    color="black",
                    weight="bold",
                    fontsize=9.3,
                )
                for t in riskT:
                    b.text(
                        t,
                        len(groups) - i,
                        str(sum(z >= t)),
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=9.3,
                    )
        a.set_xlim(0, tmax)
        a.set_ylim(bottom=0)
        if KEY == "km_censored":
            a.set_ylim(0, 1.04)
            a.set_xticks(riskT)
        legend(a, 3)
        axes_label(a, xl, "Survival probability" if KEY == "km_censored" else "Cumulative hazard")
        # Allow for the two adjacent tick labels at the lower-left corner.
        for axis in f.axes:
            if not hasattr(axis, "_colorbar"):
                axis.tick_params(axis="x", which="major", pad=6.5)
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


def stepCoords(x, y):
    return np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]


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
SAMPLES = ["""Time,Event,Group
6.67415316,1,1
14.0756578,1,1
2.72012475,1,1
3.9537449,1,1
4.09493219,1,1
14.0756089,1,1
5.20270327,1,1
12.9026094,1,1
12.1908654,1,1
10.0096587,0,1
1.52291267,1,1
3.31241597,1,1
2.13829848,1,1
4.17654059,1,1
7.69341185,1,1
3.80629403,1,1
3.87817673,1,1
5.1862543,1,1
18.2996267,1,1
8.52119807,1,1
1.26759939,1,1
4.08617311,1,1
9.06753502,1,1
14.397218,1,1
7.35694774,0,1
6.92987133,1,1
4.93676333,1,1
8.4967966,1,1
4.47282167,1,1
0.242830516,1,1
12.9086686,0,1
1.97896461,1,1
8.04476392,1,1
4.32013902,1,1
6.6981285,1,1
8.31249627,1,1
3.41461622,1,1
6.05335839,1,1
5.54504754,1,1
10.5329679,0,1
8.0943811,1,1
9.04048884,1,1
12.0518468,1,1
2.66840566,1,1
14.5414143,1,1
0.0740685055,1,1
6.82849564,1,1
0.949749045,1,1
20.5694198,1,1
6.45469895,1,1
6.62199127,1,1
10.1882064,1,1
0.982986714,1,1
2.29393055,1,1
4.18537362,1,1
2.35291079,1,1
4.67988622,1,1
2.87293253,1,1
1.52629846,1,1
9.16433315,0,1
0.383355338,1,1
3.29324058,1,1
3.06368978,1,1
4.57971116,1,1
5.62268503,0,1
9.31325596,0,1
1.07220533,1,1
0.221637461,1,1
6.76497023,0,1
0.451513429,1,1
3.14459678,1,2
3.91212577,1,2
11.6734031,1,2
6.52870106,1,2
28.2073701,1,2
27.3525066,0,2
22.5969869,0,2
25.9909899,0,2
0.742564796,1,2
6.84966709,1,2
13.0598739,1,2
7.50612144,1,2
4.72666646,1,2
0.70805885,1,2
10.3302575,1,2
6.88110128,0,2
16.2202682,1,2
12.9674784,0,2
18.3148156,1,2
16.6149877,1,2
13.8415492,1,2
10.9677456,1,2
9.19732674,1,2
1.72514836,1,2
5.04830587,0,2
6.51633352,1,2
4.23664087,1,2
11.3893067,1,2
18.1238386,0,2
5.7410563,1,2
11.8955632,1,2
4.35735268,1,2
3.87045073,1,2
16.622268,0,2
12.2044347,0,2
4.88080103,1,2
8.27120987,1,2
13.6124946,0,2
12.840679,1,2
9.86111214,1,2
11.5816394,0,2
16.5835919,0,2
14.3305612,0,2
4.22623847,1,2
5.67856172,1,2
1.11970097,1,2
8.46658976,1,2
0.980077694,1,2
20.5162627,0,2
9.73347093,1,2
6.66119487,1,2
14.0437257,0,2
4.40286419,1,2
12.3717472,0,2
4.05293034,1,2
7.97805732,0,2
16.2890817,1,2
12.1391798,0,2
20.8581825,0,2
20.2587794,1,2
2.7097833,1,2
2.5889882,1,2
2.33067872,1,2
5.67705024,1,2
1.58887691,1,2
3.91785434,1,2
4.91209262,1,2
5.95738395,1,2
8.85147505,1,2
1.95672424,1,2
5.74030108,1,3
20.2941965,1,3
10.5318586,1,3
6.10692113,1,3
6.04892668,0,3
24.9102493,0,3
1.72768197,1,3
32.4740063,0,3
1.60682467,1,3
21.3683977,1,3
12.7368102,1,3
5.35926362,0,3
36.5640081,0,3
20.5325342,0,3
19.3094016,1,3
25.7570048,1,3
13.1088248,0,3
3.69656695,1,3
11.6801329,1,3
12.4931623,1,3
22.1064212,1,3
20.0440791,1,3
13.4149711,1,3
8.82333637,1,3
33.0852914,0,3
1.03316721,1,3
8.71533328,0,3
9.29987154,1,3
13.4747727,1,3
6.33556464,1,3
2.5319288,1,3
10.8316607,1,3
4.6559292,1,3
15.5452746,1,3
4.6979107,1,3
2.17223377,1,3
15.315094,0,3
5.81541145,1,3
5.92482272,1,3
0.0889302379,1,3
9.26018219,0,3
2.00723567,1,3
5.83158547,1,3
15.423837,0,3
10.1337309,0,3
7.19769117,0,3
33.6837848,0,3
6.10278461,1,3
0.383168057,1,3
19.0449784,0,3
9.05909143,1,3
12.3668983,1,3
4.90225785,1,3
5.80414913,1,3
0.979957098,1,3
2.92380062,1,3
8.02921586,1,3
6.06108256,1,3
10.5694876,1,3
27.0183676,0,3
9.73879658,1,3
4.65669683,1,3
7.08046825,1,3
7.40562854,1,3
10.1786055,0,3
20.9186002,0,3
0.728180058,1,3
0.378026107,1,3
9.83333417,1,3
22.3071847,0,3
""",
"""Time,Event,Group
5.07017712,0,1
5.73968248,1,1
3.45920233,1,1
9.61288962,0,1
5.3307697,0,1
3.21900007,1,1
7.4810358,1,1
7.21818258,1,1
10.0074067,1,1
7.88910963,1,1
4.47044651,1,1
4.77943604,1,1
4.50540052,1,1
0.239188677,1,1
7.30883574,1,1
12.3008126,1,1
5.14135796,1,1
16.462055,1,1
12.4269215,1,1
10.1760675,0,1
10.2166701,1,1
2.09720892,1,1
16.1175374,1,1
9.67053934,1,1
6.30734965,1,1
9.26758734,0,1
7.51910287,1,1
5.0386614,1,1
4.31114543,1,1
4.36781015,1,1
6.41134234,1,1
9.98529005,1,1
11.9836452,1,1
5.40533125,0,1
10.5885804,1,1
5.54200457,1,1
2.50274273,1,1
3.66485912,1,1
9.86096946,0,1
3.35113344,1,1
6.48736882,1,1
9.56872008,1,1
2.04768989,1,1
8.88061723,1,1
5.71200071,1,1
5.52160895,1,1
6.51432407,1,1
8.44213029,0,1
8.46698189,0,1
4.8087091,1,1
8.74666044,1,1
0.597776447,1,1
11.324473,0,1
12.7479599,1,1
7.50337195,1,1
4.42625254,1,1
11.9957143,1,1
4.53908547,1,1
2.08806287,1,1
4.74504228,1,1
8.54443392,1,1
7.38721694,0,1
5.25573708,1,1
4.22172817,1,1
5.96732235,0,1
6.04401073,1,1
3.58605215,1,1
4.21678986,1,1
7.16093157,1,1
10.6972328,1,1
10.2421145,1,2
9.18478152,1,2
20.0473365,0,2
3.50116163,1,2
5.27936141,1,2
6.34719897,1,2
7.20192951,1,2
3.68327412,1,2
12.1043157,1,2
11.051752,1,2
9.66859004,1,2
14.5550839,0,2
12.2702915,1,2
6.8727762,0,2
8.27661614,0,2
6.789961,0,2
4.20447427,1,2
7.52704206,1,2
6.67992747,0,2
6.84537282,0,2
4.80555269,1,2
2.37652386,1,2
7.38835027,0,2
16.6928448,0,2
8.80070129,0,2
11.3010144,0,2
11.7911044,0,2
20.8213838,1,2
5.47041568,0,2
7.15013624,0,2
11.3331801,1,2
10.1478781,1,2
4.38989012,1,2
11.4026951,1,2
7.88688787,1,2
2.57443127,1,2
7.86511772,1,2
5.70312467,0,2
9.30673473,1,2
12.9471206,1,2
3.61985552,1,2
5.51609399,0,2
9.28539251,0,2
6.34104491,1,2
5.76443356,0,2
12.7559118,0,2
6.48602263,1,2
10.6201142,1,2
8.78126211,0,2
12.7470229,1,2
15.3117968,0,2
10.5856028,0,2
9.04456992,1,2
6.58237484,1,2
6.72826383,1,2
3.89326331,1,2
5.53981241,1,2
12.1166395,1,2
9.94087058,0,2
3.07540828,1,2
5.78232701,1,2
15.3664244,0,2
6.58718756,0,2
9.14018119,1,2
6.44847743,1,2
6.16082967,0,2
14.1309495,1,2
9.2677068,0,2
2.72936783,1,2
17.4576741,0,2
3.14748446,1,3
15.8599441,1,3
8.48953245,0,3
12.13503,0,3
15.4975493,1,3
8.32174483,0,3
11.14204,1,3
1.85858804,1,3
12.4775601,1,3
16.0200949,0,3
9.94153425,0,3
11.7790623,0,3
6.98790254,1,3
8.399227,1,3
1.96164899,1,3
4.57076835,1,3
6.34077655,0,3
13.4322521,0,3
9.12089214,1,3
5.64761645,0,3
4.43207918,1,3
6.08494799,0,3
18.5309793,0,3
4.93227779,1,3
5.41793421,0,3
5.53597213,1,3
7.37781866,0,3
3.2230983,1,3
12.0732427,0,3
8.99106107,1,3
10.1091067,1,3
14.5865559,1,3
5.6149603,0,3
7.07690651,1,3
11.286783,0,3
9.34727839,1,3
5.25990116,0,3
4.50863735,1,3
8.28159503,0,3
6.54441814,1,3
17.4774045,1,3
6.90342541,0,3
9.40833783,0,3
8.79234395,1,3
13.0120507,0,3
14.1608751,1,3
6.21561146,1,3
15.4692186,0,3
13.3555318,0,3
6.98232614,1,3
15.9143483,0,3
5.04515014,1,3
12.1832252,0,3
10.3508457,0,3
9.29942967,1,3
8.65905295,0,3
6.99117566,0,3
10.588569,1,3
5.16192231,0,3
16.2910098,0,3
18.293503,1,3
5.96758821,1,3
14.1393836,0,3
11.0069934,0,3
6.02342313,0,3
18.2045124,0,3
1.43305272,1,3
11.0603067,0,3
5.14417593,1,3
16.046266,0,3
""",
"""Time,Event,Group
1.4485816,1,1
11.6105694,0,1
6.57203382,0,1
2.93972301,1,1
0.211391925,1,1
6.25522181,1,1
4.75807323,1,1
1.42458883,1,1
2.71594191,1,1
0.40483915,1,1
1.41004341,1,1
7.55567066,0,1
1.08362443,1,1
0.290187069,1,1
7.24830139,1,1
14.7542678,0,1
12.0242154,0,1
8.91295523,0,1
0.584424793,1,1
5.96817814,1,1
9.45538156,1,1
5.2617823,0,1
2.77676157,1,1
14.1655314,0,1
1.08095,1,1
10.4432768,1,1
9.43129364,0,1
1.30425255,1,1
7.17502312,0,1
5.66895428,1,1
1.56086014,1,1
13.0017335,0,1
0.22607008,1,1
3.00148836,1,1
11.175813,0,1
2.10073554,1,1
5.59182649,1,1
1.95479626,1,1
5.19952911,1,1
3.84758101,1,1
3.34276974,1,1
0.000208473438,1,1
9.05567223,0,1
6.41595865,0,1
0.832680548,1,1
8.31665127,0,1
1.19241436,1,1
5.22447337,0,1
0.861549283,1,1
0.300950321,1,1
6.73351273,0,1
3.26148189,1,1
2.34562932,1,1
0.211578767,1,1
1.81453687,1,1
0.694755924,1,1
0.418109679,1,1
2.27968332,1,1
3.07183649,1,1
9.07465416,0,1
6.81024119,1,1
0.180767434,1,1
6.10940239,1,1
7.02439886,1,1
12.8275037,0,1
13.0064729,0,1
7.46360275,1,1
7.77406868,1,1
4.28400925,1,1
15.0964197,0,1
6.08992859,0,2
5.76783974,0,2
2.44578738,1,2
8.25290237,1,2
1.72981016,1,2
6.93778648,1,2
12.7391032,1,2
15.2836315,0,2
6.86422986,0,2
5.26070858,0,2
3.69782752,1,2
5.82398129,0,2
7.65250481,1,2
0.0187985202,1,2
12.4384293,0,2
9.42731875,0,2
3.7392425,1,2
10.1774836,0,2
9.62310371,1,2
3.09781957,1,2
3.10520994,1,2
5.46950743,1,2
7.90921557,1,2
3.79730148,1,2
3.68738086,1,2
8.28710708,1,2
14.0638573,0,2
6.82143976,0,2
12.8585213,1,2
13.6749083,0,2
14.8885245,0,2
5.0914513,1,2
12.9959934,0,2
9.31636805,0,2
12.9364964,0,2
3.82319612,1,2
5.85771099,0,2
1.85253181,1,2
12.3902344,0,2
10.8296315,0,2
6.96788807,1,2
3.0462841,1,2
9.20500019,1,2
4.89874558,1,2
14.8835279,0,2
12.5076407,1,2
12.6594175,0,2
8.51478284,0,2
2.04730401,1,2
13.826155,0,2
7.72844,0,2
9.23863489,0,2
0.240674259,1,2
4.14207785,1,2
7.95371898,0,2
7.07436271,1,2
4.82239347,1,2
11.221242,0,2
2.33746548,1,2
9.75733577,0,2
15.4788214,0,2
6.49581347,1,2
15.6000543,0,2
9.55124077,1,2
3.03214768,1,2
1.63886576,1,2
6.00215533,1,2
6.10526589,0,2
12.4188915,0,2
8.93917482,0,2
9.92200609,0,3
7.37926794,1,3
5.76720752,0,3
0.690790632,1,3
7.89293726,1,3
4.26583172,1,3
2.94954815,1,3
2.91860434,1,3
4.52753471,1,3
11.4237679,0,3
5.07493378,1,3
7.57548914,0,3
0.287485812,1,3
3.94291178,1,3
12.9010954,0,3
5.07596409,1,3
14.4592828,0,3
11.3478698,0,3
1.14146554,1,3
1.80743923,1,3
2.28146409,1,3
2.87317808,1,3
8.25078894,1,3
0.433325246,1,3
6.2331544,0,3
4.97678926,1,3
14.2415097,0,3
11.5411542,1,3
0.205966063,1,3
0.71357556,1,3
14.6555717,0,3
7.32837682,0,3
0.807254375,1,3
5.03694919,1,3
8.26256206,0,3
12.7607394,0,3
8.44054425,1,3
4.98319333,1,3
1.90615183,1,3
7.73531585,0,3
4.59248674,1,3
2.48276984,1,3
5.35778187,1,3
12.5254081,0,3
7.67318488,0,3
7.841772,0,3
9.31675949,0,3
12.1142997,0,3
1.25588984,1,3
7.98213538,0,3
5.95855245,0,3
10.3447547,0,3
10.6577309,0,3
12.1107254,0,3
9.94756798,0,3
11.8100855,0,3
8.55928901,0,3
1.52235328,1,3
7.76916785,0,3
13.2329796,0,3
0.00703843303,1,3
1.67041021,1,3
3.00582624,1,3
4.71628849,1,3
5.3877029,0,3
3.5668493,1,3
4.18040582,1,3
8.43202354,0,3
7.84586686,0,3
7.44205847,0,3
"""]
if __name__ == "__main__":
    main()
