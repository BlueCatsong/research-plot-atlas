"""累积风险与在险人数  /  Cumulative hazard with risk counts   ·   hazard_steps
Nelson–Aalen 阶梯估计，另表逐组对齐各时点前仍在险的样本数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_hazard_steps.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  较少删失   /   prism   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
  02  集中事件   /   ember   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
  03  早期风险   /   mineral   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
参考入口  https://lifelines.readthedocs.io/en/latest/lifelines.plotting.html  ·  https://lifelines.readthedocs.io/en/latest/fitters/univariate/NelsonAalenFitter.html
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
        "palette": "prism",
        "rows": 210,
        "cols": 3,
        "seed": 2005352630,
    },
    {
        "name": "集中事件",
        "x": "Time (h)",
        "y": "Probability",
        "h": ["Time", "Event", "Group"],
        "note": "每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。",
        "palette": "ember",
        "rows": 210,
        "cols": 3,
        "seed": 1854804236,
    },
    {
        "name": "早期风险",
        "x": "Time (h)",
        "y": "Probability",
        "h": ["Time", "Event", "Group"],
        "note": "每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。",
        "palette": "mineral",
        "rows": 210,
        "cols": 3,
        "seed": 428417434,
    },
]
KEY = "hazard_steps"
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
    figsize=(8.65, 5.35),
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
        times, ev, g = D.T
        groups = np.unique(g)
        m = len(groups)
        if times.min() < 0 or not np.isin(ev, [0, 1]).all() or times.max() <= 0:
            raise ValueError("Nonnegative follow-up and 0/1 event indicators required")
        stop = times.max() * 1.02
        ticks = np.linspace(0, np.floor(times.max()) if times.max() >= 1 else times.max(), 6)
        a.set_position([0.123, 0.423, 0.802, 0.439])
        b = f.add_axes([0.056, 0.123, 0.936, 0.195])
        a.set(xlim=(0, stop), xticks=ticks)
        a.grid(axis="x", color="#ced8e2", lw=0.58)
        b.set(xlim=(-stop / 12, stop * 13 / 12), xticks=[])
        rowFrame(b, [f"G{v:g}" for v in groups], m)
        for j, k in enumerate(groups):
            v = times[g == k]
            events = ev[g == k]
            t = np.unique(v)
            risk = np.array([np.sum(v >= x) for x in t])
            count = np.array([np.sum(events[v == x]) for x in t])
            H = np.r_[0, np.cumsum(count / risk)]
            xx, yy = stepCoords(np.r_[0, t], H)
            trace(a, xx, yy, j, f"G{k:g}    {int(events.sum())}/{len(v)} events", False)
            cens = v[events == 0]
            a.plot(
                cens,
                H[np.searchsorted(t, cens, side="right")],
                ls="none",
                marker="+",
                ms=5.45,
                mew=1,
                c=P[j],
            )
            for z in ticks:
                centerLabel(b, z, j + 1, str(np.sum(v >= z)), 10.05, "center", j == 0)
        a.set_ylim(bottom=0)
        a.set_ylabel("Cumulative hazard")
        legend(a, min(3, m))
        b.set_xlabel("Number at risk just before each time   /   " + xl, fontsize=10.15)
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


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
7.37553458,0,1
9.54749396,1,1
4.46504728,1,1
3.94283387,1,1
10.1615141,1,1
2.42593339,1,1
7.85748375,1,1
23.6856168,1,1
3.18500989,1,1
24.1038265,1,1
3.81954785,1,1
6.19674214,1,1
1.54808711,1,1
6.20633845,1,1
24.3049318,1,1
3.13496109,1,1
1.91648349,1,1
5.21332041,1,1
6.91837899,1,1
4.37720523,1,1
8.62078441,1,1
14.5301544,0,1
2.89515118,1,1
1.60399983,1,1
6.28876241,1,1
6.00598754,1,1
2.96670083,1,1
17.9522737,1,1
5.63744664,0,1
6.92670266,1,1
3.74710747,1,1
9.85047875,1,1
8.24055545,1,1
8.60148213,1,1
6.55341709,1,1
11.0415087,1,1
17.3293829,1,1
1.78852907,1,1
6.80248442,1,1
9.49964825,1,1
7.12577716,1,1
27.5311997,0,1
3.76403928,1,1
5.84970793,0,1
4.14520965,1,1
4.51853186,1,1
0.828707608,1,1
1.27737128,1,1
7.77533072,1,1
5.47403989,1,1
2.77140346,1,1
1.50189156,1,1
4.43212811,1,1
4.26116685,1,1
6.62501268,1,1
15.8015636,1,1
4.32769897,1,1
3.63524283,1,1
0.261430993,1,1
7.22849127,1,1
1.66025689,1,1
17.721709,1,1
1.77700871,1,1
11.1055628,0,1
0.209387735,1,1
14.6347487,1,1
2.03789699,1,1
4.80518129,1,1
9.4974449,0,1
5.64714651,1,1
16.6535443,1,2
0.696065318,1,2
5.08640861,1,2
15.0596697,1,2
15.7491203,1,2
2.54090381,1,2
5.51763952,0,2
3.50171312,1,2
5.71317764,1,2
0.0978276182,1,2
2.35547249,1,2
2.51484752,1,2
27.8861117,0,2
23.686982,0,2
16.1311885,0,2
4.94492484,1,2
6.07552651,1,2
1.34827238,1,2
3.5648279,1,2
7.07512523,1,2
8.76408808,1,2
2.71671193,1,2
20.4292227,1,2
4.82253575,1,2
12.5061313,1,2
7.33314022,0,2
4.69882691,1,2
0.557694407,1,2
9.3555076,0,2
1.19546367,1,2
15.1946619,0,2
8.65338167,0,2
9.31297835,1,2
25.9485238,0,2
4.97874182,1,2
5.8192596,0,2
0.590103174,1,2
11.9987872,1,2
14.2834448,1,2
16.7539183,1,2
5.99793232,1,2
14.7745077,1,2
18.485981,1,2
2.7426568,1,2
8.27407544,1,2
10.5453689,0,2
1.59353677,1,2
0.58549979,1,2
4.16321935,1,2
7.38012319,0,2
6.75296087,0,2
10.6148152,1,2
21.4528357,1,2
3.76515876,1,2
19.1039717,1,2
9.58171831,1,2
3.09634776,1,2
27.0265343,1,2
6.37255145,1,2
1.52498754,1,2
4.91701313,1,2
11.8003554,1,2
12.0847302,1,2
15.709528,0,2
6.54324046,0,2
36.4228607,0,2
15.6194951,1,2
7.12601845,1,2
9.46867481,1,2
8.83800941,0,2
11.4921645,1,3
9.32887058,0,3
36.9470831,0,3
6.98273325,0,3
27.2465984,0,3
22.6315702,0,3
2.65017165,1,3
7.70035327,0,3
26.3251417,1,3
5.19258038,0,3
0.813092303,1,3
9.31498556,1,3
6.58265539,1,3
8.55974825,0,3
29.5395552,0,3
17.0493461,1,3
5.9597691,0,3
19.8600744,1,3
13.4697734,1,3
12.9427835,1,3
5.97006258,1,3
4.34293363,1,3
6.23325995,1,3
23.4564054,1,3
6.91408108,1,3
16.0186603,0,3
13.5225624,1,3
2.41341421,1,3
3.6898919,1,3
5.94543004,1,3
3.03036324,1,3
20.8048622,1,3
3.77903171,1,3
5.47691168,1,3
14.0663985,1,3
29.6462384,1,3
9.64069526,1,3
15.657832,1,3
9.23516658,1,3
6.82286297,1,3
11.7348262,1,3
8.08815956,0,3
11.4437167,0,3
7.33922818,1,3
2.23174209,1,3
35.7363296,0,3
7.5612734,1,3
26.1880038,0,3
4.16130825,1,3
5.46563022,1,3
26.5624478,0,3
33.8616102,0,3
7.19255802,1,3
1.82179183,1,3
17.2487561,0,3
26.5330039,1,3
8.54349677,0,3
6.3764973,1,3
5.89240021,1,3
18.9260409,0,3
16.3507386,1,3
11.1793339,1,3
33.9254614,0,3
25.1899737,1,3
18.384303,1,3
15.9055994,1,3
24.1212992,0,3
21.9974958,1,3
3.96673716,1,3
7.41038342,1,3
""",
"""Time,Event,Group
7.22664254,1,1
1.88953449,1,1
5.89830762,1,1
9.89535355,1,1
11.2078398,1,1
10.4797939,1,1
9.89817074,1,1
0.8457779,1,1
5.30060944,1,1
1.12395214,1,1
4.06679768,1,1
7.40085375,1,1
4.83805611,1,1
12.6305533,0,1
13.312796,0,1
5.10378425,0,1
5.60521155,0,1
6.50684586,1,1
9.8662389,1,1
6.0056168,1,1
4.79310581,1,1
1.68818913,1,1
10.9596359,1,1
3.67465442,1,1
4.70206532,1,1
6.2975158,0,1
1.05736374,1,1
6.43589306,1,1
2.0823704,1,1
5.04598257,1,1
10.0348161,0,1
4.49371558,1,1
0.977500118,1,1
8.70363059,1,1
5.65374015,1,1
10.3247361,1,1
3.99333783,1,1
1.34829186,1,1
6.25249857,1,1
8.70243288,0,1
7.05455911,0,1
7.1791541,0,1
5.6441221,1,1
4.99445187,1,1
9.92282645,1,1
3.02679629,1,1
10.7568487,1,1
4.39212851,1,1
7.09776694,1,1
5.51819443,1,1
8.19664479,1,1
13.6796879,0,1
7.16426084,0,1
10.8261785,1,1
4.85380783,1,1
4.5927824,1,1
14.827449,1,1
6.25540867,1,1
5.56746499,1,1
7.20374686,1,1
11.6891109,1,1
12.7270657,1,1
1.62706491,1,1
5.61871741,1,1
9.58159893,0,1
4.25028363,1,1
8.87502473,1,1
7.78321807,1,1
3.04632607,1,1
11.5608283,1,1
14.0614254,1,2
6.15437147,1,2
12.2442442,1,2
7.73860192,1,2
5.61158396,1,2
4.83161317,1,2
9.63577641,1,2
5.72551,1,2
4.57332135,1,2
8.1196032,0,2
16.889221,0,2
5.78760043,0,2
6.04233077,0,2
7.95233278,1,2
3.32769313,1,2
8.7439376,0,2
5.61428334,0,2
6.20051708,0,2
5.10514382,1,2
6.58618012,1,2
7.88193245,0,2
6.80212147,0,2
8.06130249,0,2
3.25217629,1,2
6.08832611,1,2
15.1511395,0,2
8.20963144,1,2
11.500407,0,2
4.49738989,1,2
13.6347458,0,2
10.7434005,1,2
17.4263554,0,2
2.29115759,1,2
9.33668672,1,2
2.50776601,1,2
6.71893529,0,2
19.6808522,0,2
17.2452608,0,2
11.2936609,1,2
9.64057286,1,2
6.33806853,0,2
9.84802332,1,2
13.7961403,1,2
7.30848529,1,2
10.8254304,1,2
3.87841883,1,2
9.31608511,1,2
7.62277017,1,2
9.08109881,1,2
9.36678975,1,2
7.86101554,1,2
7.39048964,0,2
4.35724633,1,2
12.6979845,1,2
3.12553605,1,2
10.3985911,0,2
7.53218481,0,2
9.19639417,1,2
6.88410185,1,2
8.87235901,1,2
9.76860436,1,2
15.3089302,0,2
7.80222653,0,2
15.0556933,0,2
9.12004989,0,2
5.25335274,0,2
0.80721534,1,2
12.6435473,0,2
17.1953975,0,2
6.46640595,1,2
5.83785942,1,3
16.1671857,1,3
10.947193,1,3
11.392563,0,3
7.72791054,0,3
5.17327151,1,3
8.16815968,0,3
1.69643018,1,3
18.7853646,0,3
16.3895262,1,3
5.33159372,0,3
16.8032391,0,3
7.58612529,0,3
13.5395179,0,3
5.21032257,0,3
20.141885,0,3
8.40072822,1,3
15.4143933,0,3
18.2827255,1,3
9.8563762,1,3
6.2171187,0,3
6.78829682,0,3
12.632656,1,3
10.9182054,0,3
7.20151915,1,3
15.0048007,1,3
4.85957814,1,3
11.5361446,0,3
3.10933183,1,3
12.5001565,0,3
7.68094611,1,3
10.1109292,1,3
16.0417653,0,3
7.62298436,0,3
16.9570898,0,3
13.01927,1,3
10.60172,0,3
14.3419025,0,3
16.6976308,0,3
8.09501185,0,3
6.43329762,1,3
11.5600314,0,3
7.4103943,0,3
2.94826742,1,3
6.53717757,1,3
10.7305658,1,3
7.25011388,0,3
7.54816715,0,3
12.0284058,1,3
15.4126151,0,3
7.62118306,0,3
6.20395029,0,3
1.80405004,1,3
6.78025992,0,3
17.1035975,1,3
4.73360847,1,3
3.76542987,1,3
7.76906615,1,3
9.44736857,1,3
7.55697291,0,3
9.59230011,0,3
8.15540231,1,3
6.42469223,1,3
13.1049701,0,3
13.8406438,0,3
10.4250961,1,3
10.4388932,0,3
9.47148654,0,3
15.3776546,0,3
16.257616,1,3
""",
"""Time,Event,Group
2.41521436,1,1
15.3166977,0,1
0.144992636,1,1
0.544167613,1,1
7.33168483,0,1
10.8469045,0,1
11.9032562,0,1
1.93439794,1,1
4.08046288,1,1
0.517028921,1,1
2.00767338,1,1
2.78357865,1,1
0.981915196,1,1
15.2134599,0,1
5.46807996,0,1
6.79629401,0,1
2.92524846,1,1
6.83168847,1,1
7.68361624,0,1
0.0662401184,1,1
1.55341478,1,1
7.30356615,1,1
1.41586653,1,1
2.38810456,1,1
12.0525321,0,1
7.82668577,0,1
0.753221124,1,1
0.388006523,1,1
5.08615075,0,1
6.52117868,0,1
13.038675,0,1
2.31791982,1,1
1.67542189,1,1
0.985167246,1,1
1.19816862,1,1
5.03851795,1,1
10.9276577,1,1
0.720774574,1,1
5.87561664,1,1
5.81382718,0,1
9.78226265,1,1
0.786632262,1,1
10.6579049,1,1
0.701912901,1,1
0.0535014438,1,1
1.18252964,1,1
0.029441919,1,1
14.2852824,0,1
10.6023537,0,1
3.67440322,1,1
3.78395166,1,1
9.77431442,0,1
2.30789391,1,1
1.11401167,1,1
7.51819269,1,1
11.4367145,0,1
1.29157405,1,1
9.01492624,1,1
15.5834734,0,1
8.54265766,0,1
8.21306772,0,1
0.248733401,1,1
5.5912971,1,1
4.08671658,1,1
0.402035278,1,1
9.03553639,0,1
9.38052335,0,1
7.1605143,0,1
5.12939115,0,1
12.0142584,0,1
3.35354876,1,2
12.0100915,1,2
9.96423981,1,2
5.53472967,1,2
7.15555715,0,2
0.63100539,1,2
9.11030057,1,2
3.05255448,1,2
5.92316807,0,2
12.2494737,0,2
6.78789639,1,2
4.11814846,1,2
5.8137181,0,2
4.46393176,1,2
5.29081138,0,2
9.95655185,0,2
14.9336466,0,2
2.09134124,1,2
4.17733664,1,2
3.1153426,1,2
4.52333356,1,2
3.68030262,1,2
1.71341416,1,2
1.30618007,1,2
13.0474434,0,2
5.71549809,1,2
0.725650183,1,2
4.57043067,1,2
6.35528834,0,2
12.6953409,0,2
0.625538252,1,2
4.33148226,1,2
1.37551113,1,2
3.36174917,1,2
5.94197023,1,2
4.51203063,1,2
10.5951024,0,2
4.38012197,1,2
9.05826132,0,2
4.32605996,1,2
9.46108795,0,2
6.48319744,0,2
5.7281373,0,2
4.5163507,1,2
13.5016672,1,2
6.73518006,0,2
1.20935878,1,2
5.63456399,1,2
3.24982742,1,2
6.36550985,0,2
8.65871312,0,2
3.26905403,1,2
8.78883255,0,2
5.15006205,1,2
2.55769756,1,2
13.9002676,0,2
1.37709015,1,2
6.4820827,0,2
7.1565361,1,2
7.93933768,0,2
13.5309849,0,2
1.38353184,1,2
6.95091196,0,2
0.0326030254,1,2
12.6680826,0,2
7.69989389,0,2
11.4572163,0,2
7.59634041,0,2
13.8274083,0,2
9.70658033,0,2
8.87149274,1,3
15.5028126,0,3
2.2156604,1,3
0.579549268,1,3
15.0263414,0,3
0.520022195,1,3
1.50516528,1,3
4.02087847,1,3
0.816938815,1,3
8.22885844,0,3
6.91327802,0,3
10.2551271,0,3
7.84181103,0,3
14.324496,0,3
9.70103786,0,3
2.28481771,1,3
14.652732,0,3
10.2811934,0,3
7.96187394,0,3
9.1096833,1,3
14.1961996,0,3
6.68907533,0,3
8.3076022,0,3
6.94148724,1,3
7.57131415,1,3
6.61756892,1,3
6.74973089,1,3
4.77753752,1,3
2.52943447,1,3
13.5712257,1,3
0.0371584648,1,3
8.05443549,1,3
1.33698612,1,3
6.54111584,0,3
0.415330972,1,3
3.65300867,1,3
0.149485868,1,3
7.22187018,0,3
12.7023054,0,3
7.13540013,0,3
0.00507472403,1,3
3.54750145,1,3
9.68851723,0,3
11.3302841,1,3
6.07797631,0,3
12.0682526,0,3
0.908463017,1,3
2.86288421,1,3
11.4719863,0,3
7.69054301,1,3
14.9800904,0,3
10.7349414,0,3
12.682295,0,3
7.10265725,1,3
7.90350501,1,3
9.78857649,1,3
6.18850974,0,3
12.824659,0,3
8.75250562,0,3
0.0767419322,1,3
7.69352097,0,3
14.0490325,0,3
9.79242777,0,3
12.589943,0,3
9.42902554,0,3
12.472631,0,3
2.2928178,1,3
5.69622567,0,3
8.41383938,1,3
5.66387837,0,3
"""]
if __name__ == "__main__":
    main()
