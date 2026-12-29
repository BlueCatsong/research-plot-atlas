"""多层区间与观测分布  /  Nested intervals with trials   ·   nested_intervals
原始点、中位数、中央 50% 与 90% 经验区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_nested_intervals.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
  03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/LSYS/forestplot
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
        "palette": "thermal",
        "rows": 48,
        "cols": 4,
        "seed": 631526595,
    },
    {
        "name": "偏态长尾",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "fusion",
        "rows": 64,
        "cols": 4,
        "seed": 1017972089,
    },
    {
        "name": "双峰混合",
        "x": "Group",
        "y": "Latency (ms)",
        "h": ["A", "B", "C", "D"],
        "note": "每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。",
        "palette": "bloom",
        "rows": 80,
        "cols": 4,
        "seed": 1269446127,
    },
]
KEY = "nested_intervals"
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
    figsize=(9.6, 4.35),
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
        n = len(h)
        b = rowPair(f, a, n, 0.074, 0.541, 0.047)
        a.set_xlim(spanPad(D))
        rowFrame(a, h, n)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        for i, z in enumerate(D.T):
            y = i + 1
            lo, q, med, v, hi = np.quantile(z, [0.05, 0.25, 0.5, 0.75, 0.95])
            c = P[i]
            a.plot([lo, hi], [y - 0.107] * 2, lw=2, color=tint(c, 0.25))
            a.plot([q, v], [y - 0.107] * 2, lw=8.25, color=c, solid_capstyle="butt")
            a.plot(med, y - 0.107, "o", mfc="white", mec=tint(c, -0.25), ms=6.7, mew=1.46)
            a.scatter(
                z, y + 0.204 + swarm(z, 0.104), fc=tint(c, 0.55), ec=tint(c, -0.03), s=10, lw=0.48
            )
            for j, value in enumerate([lo, q, med, v, hi]):
                centerLabel(b, 0.1 + 0.2 * j, y, f"{value:.2f}", 9.38, "center", j == 2)
        for v in [0.2, 0.4, 0.6, 0.8]:
            b.axvline(v, c="#c9d1dc", lw=0.59)
        panelName(a, "Median and central 50% and 90% intervals")
        panelName(b, "P5       P25       P50       P75       P95")
        a.set_xlabel(yl)
        b.set_xlabel("Sample percentiles")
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


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def rowPair(f, a, n, left=0.115, width=0.535, space=0.043):
    if n <= 5:
        h = f.get_figheight() * (0.78 if n >= 4 else 0.69)
        f.set_figheight(h)
    base = 0.189 if n <= 5 else 0.148
    top = 0.85 if n <= 5 else 0.885
    a.set_position([left, base, width, top - base])
    cut = left + width + space
    return f.add_axes([cut, base, 0.968 - cut, top - base])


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
4.2100854,4.1366554,5.57076711,5.27581603
4.35314959,4.83765644,4.87212054,6.00985191
3.85263817,4.1045536,4.45979732,5.64296522
4.57548521,4.44660255,5.65912686,4.85013757
2.99683644,4.30333232,3.8687753,5.81136388
4.32365125,3.89789197,3.88115711,5.63571583
3.94472788,4.88262727,3.63577253,5.65281118
3.26072867,4.77512903,5.44675698,6.09747769
4.16785162,4.81875698,4.65264395,6.49367457
3.24619022,4.06319187,5.04340596,5.75752147
3.59965313,5.39776533,5.45110219,5.208514
5.43203275,4.29061174,5.39958196,5.73849998
3.70038453,4.66586233,6.02461469,6.3004077
3.40858202,4.458726,5.56716126,6.32984187
4.20099258,5.28531811,6.88574279,6.29394108
3.10811817,4.85733382,5.63517758,6.53130493
4.72466785,4.38431936,4.53772437,4.80958757
3.1875086,4.52682026,5.03443888,6.05104313
3.74158642,4.33706533,4.39595631,6.61965269
3.46807059,4.55672664,6.34798849,5.91268897
3.35190807,4.40935043,7.36124582,5.5542933
4.29597512,4.26631138,4.8250089,6.05054284
3.92951595,4.45447552,4.54464355,5.78050749
4.16201941,4.38639171,5.53768574,6.38031233
3.13879,4.94636411,6.2440209,5.91618578
4.36613881,4.64057068,4.18117645,5.08459227
5.52114072,3.52854444,5.03812714,5.18446459
3.70899553,3.84535009,4.45853005,4.72422882
4.29960636,4.65338565,5.64017321,5.74194892
4.93546638,5.50500635,4.07197196,5.84587997
4.56936274,4.7262177,6.04024822,5.83497436
3.37037796,4.1237718,5.06347923,6.47468659
3.05355992,4.81475693,4.09139126,5.44286523
4.01110414,4.79232864,5.39118408,5.13787651
3.60399797,4.89255762,5.47101553,5.36010064
4.35920841,4.65904171,5.48479738,5.43748824
5.1952056,4.95678835,6.17498759,5.17374149
4.42011677,4.34876956,5.42386891,5.4310062
3.57586227,4.44564623,4.77671518,5.58868426
3.21429254,4.83939842,5.1412064,6.11352051
4.01119834,4.57515523,6.22268664,6.20706428
3.79514063,4.02125114,4.5508311,5.50739769
3.820953,4.38391327,5.04236897,5.01469934
3.20574246,3.40362919,4.18495426,6.355098
3.25192555,4.2046884,4.37628487,5.54765614
3.0526631,4.1350081,4.9626316,5.82049921
5.72951434,4.82462068,4.29377032,5.26739244
4.21997798,4.48800248,4.37443098,5.07024142
""",
"""A,B,C,D
3.51263152,3.24196468,5.10285911,4.59489413
3.59285194,3.88486229,4.84666553,5.26574781
3.41011515,4.3778282,3.47991695,3.27702241
4.64354052,5.71725264,3.74994848,4.64064735
4.27254781,4.74106698,3.94323558,4.5191273
3.74353062,5.52350272,4.18884142,4.99112407
3.86651793,3.37919592,3.55764223,6.06488791
3.46366943,4.6900287,6.06952206,3.51469868
3.9661835,7.21170138,4.40015357,5.05056392
3.79505395,3.93485965,5.23190198,3.96608512
3.34481366,4.51195409,4.41573549,3.31507453
3.45742592,3.84985791,5.6125808,4.84558951
4.00947798,3.22420376,4.66172871,4.38205349
3.23476587,7.38779714,3.62905983,4.29245506
4.54231043,3.31989278,4.39463748,4.13439838
4.19503916,5.12972336,4.44585424,4.40280615
3.89069411,4.7511384,4.2957498,6.87076082
3.8330919,4.21530371,4.01988131,4.64770591
3.84840545,4.40699617,3.83990233,6.30854178
3.45186715,5.05932383,4.89389839,4.79177644
4.43621414,3.43084249,4.22302596,3.85912488
3.98752731,4.29411101,3.96990454,5.52377791
4.69759324,3.96209754,4.84467959,4.04934189
3.3364698,4.27101597,4.70979893,3.61928336
3.32659157,3.46420175,4.9667161,3.74634378
4.60555383,4.35366076,3.91393961,3.95359101
3.2874517,3.55788601,5.15514812,3.53431312
3.42350752,4.30374845,3.80825328,4.84210785
3.64542135,4.17189666,4.72331191,6.05482051
3.50349343,4.25782764,3.41593501,7.00717021
5.01596396,4.47949353,4.57263755,3.51718
3.90635493,2.8540063,4.03874813,4.03662159
4.03069244,4.06494935,4.46742397,4.18916441
4.80185048,5.98662133,4.13128236,4.31417177
3.31884359,3.27484612,4.37836302,5.08838442
3.64089591,2.9100284,3.90614231,4.92348358
3.48614761,4.22622712,3.7986177,3.87908765
4.44779557,3.4517171,4.32050656,3.54448765
3.6129885,4.17893566,4.9841877,4.53005986
3.36084513,3.38129141,4.52804998,3.9940392
5.18019292,3.05573218,4.13016734,7.15421755
3.76241922,3.02549539,5.82422988,3.74816786
5.30606677,3.59064231,4.5538049,4.11959887
3.22727616,4.85888545,5.38709876,3.30364526
3.35811151,3.94964545,4.15388803,3.28013518
4.29926368,3.1441367,4.11456586,4.27465299
3.59722646,4.0688054,4.39681065,4.96043272
4.26198238,3.34961056,3.98150737,4.94572348
3.07103589,4.31872699,3.58944457,4.63223605
3.3813617,4.5834583,5.18015081,5.63440975
4.39075307,4.04495632,4.98394907,4.02980082
3.5062196,4.98877521,3.99186773,6.56829935
4.14775582,4.16119772,5.55431901,6.62016426
3.64650994,3.05091525,4.49466754,4.12495435
3.60904513,6.01961878,3.99158126,4.9015542
3.6953781,6.75543673,3.68438272,5.60307361
3.51380857,4.68297031,4.3694876,4.04077039
3.46909232,3.79083463,5.33991024,4.98124594
4.63683406,3.91769251,4.93642288,6.64049067
4.45584647,4.05637341,5.43018165,3.822973
4.30184571,3.75227061,5.24581167,5.12191816
3.22031821,3.78017264,3.96206373,4.42367717
3.89946398,5.90571328,3.96661987,4.59252554
4.27515376,4.85488883,4.07613767,4.11386833
""",
"""A,B,C,D
4.34126956,4.35980128,6.13020683,5.28539008
4.36992497,4.80347923,6.35804663,6.36006918
6.3726434,5.7706844,4.31235891,6.13424633
4.25167404,5.7671743,5.24712418,5.51936805
4.27080997,5.79564937,6.17918724,4.90795345
5.72553755,4.10398723,4.53555708,6.53945568
4.45951398,5.05807906,4.56651711,5.26226384
4.15580732,4.23260689,5.69072104,6.17190311
4.25719406,4.24825353,5.71040531,6.84383832
4.38323095,6.24395055,4.81860823,4.69467387
4.1706646,5.38603814,3.98730716,6.85730794
5.92101085,5.17232737,4.9724753,6.55383364
4.55598579,4.38942179,4.0878654,6.36202458
4.10369317,4.90925157,5.99774851,6.58260134
4.06166289,5.08661683,6.19717214,5.41068351
6.2028419,6.65166556,5.49075061,6.74548389
4.4771147,5.12969278,6.03881921,5.17755636
5.75379589,4.73392002,5.55876309,6.74515186
5.40467494,6.02496047,5.88335646,5.04547817
4.21610199,5.7555015,5.00506396,5.26802338
5.56192373,5.33369897,4.01195565,4.87405975
4.01981405,4.68686808,6.62213311,6.60845961
4.25846805,6.69159723,4.13426351,4.75560286
4.4390545,4.71189867,4.56150317,4.93911809
5.65641525,4.39040156,4.29403475,6.22893799
5.61342766,6.38558871,5.71873753,4.85160254
4.02110466,4.73973573,5.24328752,4.99824065
3.74023787,5.63376665,4.91577295,5.1317307
3.80549354,6.20388099,4.97710145,5.01209177
6.06274398,5.69930305,5.78547569,6.57495146
4.61104453,5.21701661,3.87580594,6.38453418
3.99051627,5.23816726,5.80184429,6.21465227
5.74371597,4.25440796,5.36654859,5.20853629
3.6961035,4.08200423,4.04202278,6.51860853
4.30797912,5.04310904,6.22629496,6.36914654
4.48375669,6.05163779,5.07487712,6.44446018
4.17457208,6.28428292,4.32885467,6.76477601
5.77434478,5.88085525,4.71101556,6.60078956
6.02750728,6.02263789,5.24472442,6.03332649
4.22830792,5.28380396,4.87276844,6.79309356
4.48548809,4.91921633,4.57709624,7.05997907
5.63213033,4.71860968,4.50291696,6.33123513
5.93561542,6.13845961,5.73791885,4.75088641
4.7161285,6.30242417,5.06665684,6.18975648
5.83501611,6.49333965,5.21055828,6.60785404
3.96597514,4.67047482,4.81494469,6.64827778
4.20710799,4.65393281,5.11208535,5.06386926
4.21267744,6.26979071,4.69931341,6.30558754
4.27448778,6.25933133,4.85618104,4.86397286
4.73719564,6.92869792,4.83246633,5.52269465
6.01969005,5.16145213,3.88668216,4.90988732
6.01942707,5.90966743,5.49613255,6.15306568
4.35532404,6.35624082,6.76006218,6.91835467
5.92650581,4.30081623,4.18079986,6.68650571
4.22981273,5.9431366,5.77571791,6.27637831
4.30483182,3.82399221,6.66637111,6.76113774
4.28777099,6.0545027,4.0446386,5.03316007
4.72669088,6.00272526,6.69882815,6.13851277
4.50509419,4.26104839,4.56807176,6.66544755
4.03202031,4.63756122,4.95689717,4.89201743
4.2181161,4.4769507,4.90290898,5.31785542
5.55686151,4.80516278,6.50226412,6.79693419
4.31926009,4.82603509,4.91918342,6.51324088
4.40542648,4.44290768,5.1587711,6.19710522
4.08629627,4.42401784,4.49088149,5.15871626
4.51155087,4.77416577,5.22264365,6.56673929
3.85445393,6.38651478,6.45061439,6.21781572
4.9385586,4.57029789,4.58009021,5.90280089
4.52329194,6.43201426,4.2412239,6.0248568
3.90341314,4.4119162,6.43024162,6.9447259
5.72390263,5.9315531,5.78492317,5.2252884
4.31561309,3.8730946,6.36473817,4.97721716
4.16994324,3.78911983,4.95434003,6.48427548
4.31662615,4.41908273,4.32285064,5.00094374
5.80295934,4.63365302,4.61890646,6.46208751
4.18475509,4.62429493,4.46772742,4.97435017
4.53427673,4.56468077,3.89188295,4.92958455
4.44972003,6.18981748,6.92261401,6.26306242
6.15235263,4.86986628,5.35892098,6.53872876
5.99738258,7.33081377,5.58878985,4.96654726
"""]
if __name__ == "__main__":
    main()
