"""坎贝尔图与交叉转速  /  Campbell diagram and crossings   ·   campbell
按模态、阶次和转速列出交点，供排查潜在共振
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_campbell.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  柔性转子   /   tide   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
  02  中等刚度   /   spectrum   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
  03  高刚度   /   prism   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
参考入口  https://github.com/python-control/python-control  ·  https://github.com/thomasp85/patchwork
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
        "name": "柔性转子",
        "x": "Speed (rpm)",
        "y": "Frequency (Hz)",
        "h": ["RPM", "Mode1", "Mode2"],
        "note": "首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。",
        "palette": "tide",
        "rows": 121,
        "cols": 3,
        "seed": 1483822732,
    },
    {
        "name": "中等刚度",
        "x": "Speed (rpm)",
        "y": "Frequency (Hz)",
        "h": ["RPM", "Mode1", "Mode2"],
        "note": "首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。",
        "palette": "spectrum",
        "rows": 121,
        "cols": 3,
        "seed": 1098385206,
    },
    {
        "name": "高刚度",
        "x": "Speed (rpm)",
        "y": "Frequency (Hz)",
        "h": ["RPM", "Mode1", "Mode2"],
        "note": "首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。",
        "palette": "prism",
        "rows": 121,
        "cols": 3,
        "seed": 914306976,
    },
]
KEY = "campbell"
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
    figsize=(9.65, 4.65),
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
        rpm = D[:, 0]
        if np.min(np.diff(rpm)) <= 0:
            raise ValueError("Use increasing speeds")
        a.set_position([0.092, 0.162, 0.486, 0.674])
        b = f.add_axes([0.692, 0.162, 0.282, 0.674])
        handles = []
        hits = []
        for j in [1, 2, 3]:
            order = rpm * j / 60
            a.plot(rpm, order, color="#758697", lw=1.12, ls=["--", ":", "-."][j - 1])
            a.text(
                1.014,
                order[-1],
                f"{j}×",
                transform=a.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=9.5,
            )
            for i, v in enumerate(D[:, 1:].T):
                diff = v - order
                ids = np.flatnonzero((diff[:-1] * diff[1:] < 0) | (diff[:-1] == 0))
                for k in ids:
                    speed = (
                        rpm[k]
                        if diff[k] == 0
                        else rpm[k] - diff[k] * (rpm[k + 1] - rpm[k]) / (diff[k + 1] - diff[k])
                    )
                    hits.append((i, j, speed))
                if diff[-1] == 0:
                    hits.append((i, j, rpm[-1]))
        for i, v in enumerate(D[:, 1:].T):
            handles.append(trace(a, rpm, v, i, h[i + 1], False, lw=2, ls="-"))
        for i, j, u in hits:
            a.plot(u, u * j / 60, "o", mfc="white", mec=P[i], ms=6.77, mew=1.48, zorder=4)
        a.set(xlim=(rpm[0], rpm[-1]), ylim=(0, 1.054 * max(D[:, 1:].max(), rpm[-1] * 3 / 60)))
        doubleLegend(a, handles, h[1:])
        axes_label(a, xl, yl)
        hits.sort()
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, max(1, len(hits)))
        if not hits:
            centerLabel(b, 0.5, 1, "No crossing")
        for k, (i, j, v) in enumerate(hits, 1):
            b.plot(0.083, k, "o", mfc=P[i], mec=P[i], ms=6.04)
            centerLabel(b, 0.274, k, h[i + 1], 9.48)
            centerLabel(b, 0.534, k, f"{j}×", 9.65)
            centerLabel(b, 0.81, k, f"{v:.0f}", 9.9, "center", True)
        panelName(b, "Interpolated crossings")
        b.set_xlabel("Mode   /   order   /   rpm", fontsize=10)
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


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
SAMPLES = ["""RPM,Mode1,Mode2
0,41,108
50,41.06,108.15
100,41.12,108.3
150,41.18,108.45
200,41.24,108.6
250,41.3,108.75
300,41.36,108.9
350,41.42,109.05
400,41.48,109.2
450,41.54,109.35
500,41.6,109.5
550,41.66,109.65
600,41.72,109.8
650,41.78,109.95
700,41.84,110.1
750,41.9,110.25
800,41.96,110.4
850,42.02,110.55
900,42.08,110.7
950,42.14,110.85
1000,42.2,111
1050,42.26,111.15
1100,42.32,111.3
1150,42.38,111.45
1200,42.44,111.6
1250,42.5,111.75
1300,42.56,111.9
1350,42.62,112.05
1400,42.68,112.2
1450,42.74,112.35
1500,42.8,112.5
1550,42.86,112.65
1600,42.92,112.8
1650,42.98,112.95
1700,43.04,113.1
1750,43.1,113.25
1800,43.16,113.4
1850,43.22,113.55
1900,43.28,113.7
1950,43.34,113.85
2000,43.4,114
2050,43.46,114.15
2100,43.52,114.3
2150,43.58,114.45
2200,43.64,114.6
2250,43.7,114.75
2300,43.76,114.9
2350,43.82,115.05
2400,43.88,115.2
2450,43.94,115.35
2500,44,115.5
2550,44.06,115.65
2600,44.12,115.8
2650,44.18,115.95
2700,44.24,116.1
2750,44.3,116.25
2800,44.36,116.4
2850,44.42,116.55
2900,44.48,116.7
2950,44.54,116.85
3000,44.6,117
3050,44.66,117.15
3100,44.72,117.3
3150,44.78,117.45
3200,44.84,117.6
3250,44.9,117.75
3300,44.96,117.9
3350,45.02,118.05
3400,45.08,118.2
3450,45.14,118.35
3500,45.2,118.5
3550,45.26,118.65
3600,45.32,118.8
3650,45.38,118.95
3700,45.44,119.1
3750,45.5,119.25
3800,45.56,119.4
3850,45.62,119.55
3900,45.68,119.7
3950,45.74,119.85
4000,45.8,120
4050,45.86,120.15
4100,45.92,120.3
4150,45.98,120.45
4200,46.04,120.6
4250,46.1,120.75
4300,46.16,120.9
4350,46.22,121.05
4400,46.28,121.2
4450,46.34,121.35
4500,46.4,121.5
4550,46.46,121.65
4600,46.52,121.8
4650,46.58,121.95
4700,46.64,122.1
4750,46.7,122.25
4800,46.76,122.4
4850,46.82,122.55
4900,46.88,122.7
4950,46.94,122.85
5000,47,123
5050,47.06,123.15
5100,47.12,123.3
5150,47.18,123.45
5200,47.24,123.6
5250,47.3,123.75
5300,47.36,123.9
5350,47.42,124.05
5400,47.48,124.2
5450,47.54,124.35
5500,47.6,124.5
5550,47.66,124.65
5600,47.72,124.8
5650,47.78,124.95
5700,47.84,125.1
5750,47.9,125.25
5800,47.96,125.4
5850,48.02,125.55
5900,48.08,125.7
5950,48.14,125.85
6000,48.2,126
""",
"""RPM,Mode1,Mode2
0,55,128
50,55.06,128.15
100,55.12,128.3
150,55.18,128.45
200,55.24,128.6
250,55.3,128.75
300,55.36,128.9
350,55.42,129.05
400,55.48,129.2
450,55.54,129.35
500,55.6,129.5
550,55.66,129.65
600,55.72,129.8
650,55.78,129.95
700,55.84,130.1
750,55.9,130.25
800,55.96,130.4
850,56.02,130.55
900,56.08,130.7
950,56.14,130.85
1000,56.2,131
1050,56.26,131.15
1100,56.32,131.3
1150,56.38,131.45
1200,56.44,131.6
1250,56.5,131.75
1300,56.56,131.9
1350,56.62,132.05
1400,56.68,132.2
1450,56.74,132.35
1500,56.8,132.5
1550,56.86,132.65
1600,56.92,132.8
1650,56.98,132.95
1700,57.04,133.1
1750,57.1,133.25
1800,57.16,133.4
1850,57.22,133.55
1900,57.28,133.7
1950,57.34,133.85
2000,57.4,134
2050,57.46,134.15
2100,57.52,134.3
2150,57.58,134.45
2200,57.64,134.6
2250,57.7,134.75
2300,57.76,134.9
2350,57.82,135.05
2400,57.88,135.2
2450,57.94,135.35
2500,58,135.5
2550,58.06,135.65
2600,58.12,135.8
2650,58.18,135.95
2700,58.24,136.1
2750,58.3,136.25
2800,58.36,136.4
2850,58.42,136.55
2900,58.48,136.7
2950,58.54,136.85
3000,58.6,137
3050,58.66,137.15
3100,58.72,137.3
3150,58.78,137.45
3200,58.84,137.6
3250,58.9,137.75
3300,58.96,137.9
3350,59.02,138.05
3400,59.08,138.2
3450,59.14,138.35
3500,59.2,138.5
3550,59.26,138.65
3600,59.32,138.8
3650,59.38,138.95
3700,59.44,139.1
3750,59.5,139.25
3800,59.56,139.4
3850,59.62,139.55
3900,59.68,139.7
3950,59.74,139.85
4000,59.8,140
4050,59.86,140.15
4100,59.92,140.3
4150,59.98,140.45
4200,60.04,140.6
4250,60.1,140.75
4300,60.16,140.9
4350,60.22,141.05
4400,60.28,141.2
4450,60.34,141.35
4500,60.4,141.5
4550,60.46,141.65
4600,60.52,141.8
4650,60.58,141.95
4700,60.64,142.1
4750,60.7,142.25
4800,60.76,142.4
4850,60.82,142.55
4900,60.88,142.7
4950,60.94,142.85
5000,61,143
5050,61.06,143.15
5100,61.12,143.3
5150,61.18,143.45
5200,61.24,143.6
5250,61.3,143.75
5300,61.36,143.9
5350,61.42,144.05
5400,61.48,144.2
5450,61.54,144.35
5500,61.6,144.5
5550,61.66,144.65
5600,61.72,144.8
5650,61.78,144.95
5700,61.84,145.1
5750,61.9,145.25
5800,61.96,145.4
5850,62.02,145.55
5900,62.08,145.7
5950,62.14,145.85
6000,62.2,146
""",
"""RPM,Mode1,Mode2
0,69,148
50,69.06,148.15
100,69.12,148.3
150,69.18,148.45
200,69.24,148.6
250,69.3,148.75
300,69.36,148.9
350,69.42,149.05
400,69.48,149.2
450,69.54,149.35
500,69.6,149.5
550,69.66,149.65
600,69.72,149.8
650,69.78,149.95
700,69.84,150.1
750,69.9,150.25
800,69.96,150.4
850,70.02,150.55
900,70.08,150.7
950,70.14,150.85
1000,70.2,151
1050,70.26,151.15
1100,70.32,151.3
1150,70.38,151.45
1200,70.44,151.6
1250,70.5,151.75
1300,70.56,151.9
1350,70.62,152.05
1400,70.68,152.2
1450,70.74,152.35
1500,70.8,152.5
1550,70.86,152.65
1600,70.92,152.8
1650,70.98,152.95
1700,71.04,153.1
1750,71.1,153.25
1800,71.16,153.4
1850,71.22,153.55
1900,71.28,153.7
1950,71.34,153.85
2000,71.4,154
2050,71.46,154.15
2100,71.52,154.3
2150,71.58,154.45
2200,71.64,154.6
2250,71.7,154.75
2300,71.76,154.9
2350,71.82,155.05
2400,71.88,155.2
2450,71.94,155.35
2500,72,155.5
2550,72.06,155.65
2600,72.12,155.8
2650,72.18,155.95
2700,72.24,156.1
2750,72.3,156.25
2800,72.36,156.4
2850,72.42,156.55
2900,72.48,156.7
2950,72.54,156.85
3000,72.6,157
3050,72.66,157.15
3100,72.72,157.3
3150,72.78,157.45
3200,72.84,157.6
3250,72.9,157.75
3300,72.96,157.9
3350,73.02,158.05
3400,73.08,158.2
3450,73.14,158.35
3500,73.2,158.5
3550,73.26,158.65
3600,73.32,158.8
3650,73.38,158.95
3700,73.44,159.1
3750,73.5,159.25
3800,73.56,159.4
3850,73.62,159.55
3900,73.68,159.7
3950,73.74,159.85
4000,73.8,160
4050,73.86,160.15
4100,73.92,160.3
4150,73.98,160.45
4200,74.04,160.6
4250,74.1,160.75
4300,74.16,160.9
4350,74.22,161.05
4400,74.28,161.2
4450,74.34,161.35
4500,74.4,161.5
4550,74.46,161.65
4600,74.52,161.8
4650,74.58,161.95
4700,74.64,162.1
4750,74.7,162.25
4800,74.76,162.4
4850,74.82,162.55
4900,74.88,162.7
4950,74.94,162.85
5000,75,163
5050,75.06,163.15
5100,75.12,163.3
5150,75.18,163.45
5200,75.24,163.6
5250,75.3,163.75
5300,75.36,163.9
5350,75.42,164.05
5400,75.48,164.2
5450,75.54,164.35
5500,75.6,164.5
5550,75.66,164.65
5600,75.72,164.8
5650,75.78,164.95
5700,75.84,165.1
5750,75.9,165.25
5800,75.96,165.4
5850,76.02,165.55
5900,76.08,165.7
5950,76.14,165.85
6000,76.2,166
"""]
if __name__ == "__main__":
    main()
