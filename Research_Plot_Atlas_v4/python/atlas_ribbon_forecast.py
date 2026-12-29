"""历史与多模型预测带  /  Forecast splice and ribbons   ·   ribbon_forecast
区分历史观测、各模型预测和给定上下界
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_ribbon_forecast.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   thermal   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
  02  双峰载荷   /   fusion   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
  03  缓变温升   /   bloom   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
  04  周期振动   /   coral   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
  05  阻尼振荡   /   wash   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
  06  短时脉冲   /   balance   ·   首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。
参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/marker_reference.html  ·  https://www.mathworks.com/help/matlab/ref/matlab.graphics.chart.primitive.line-properties.html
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
        "name": "冲击与回稳",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "thermal",
        "rows": 241,
        "cols": 11,
        "seed": 1819742841,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "fusion",
        "rows": 241,
        "cols": 11,
        "seed": 1971209155,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "bloom",
        "rows": 241,
        "cols": 11,
        "seed": 41513813,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "coral",
        "rows": 241,
        "cols": 11,
        "seed": 471721718,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "wash",
        "rows": 241,
        "cols": 11,
        "seed": 1796920928,
    },
    {
        "name": "短时脉冲",
        "x": "Time (s)",
        "y": "Current (A)",
        "h": [
            "Time",
            "Observed",
            "M1_fit",
            "M1_lo",
            "M1_hi",
            "M2_fit",
            "M2_lo",
            "M2_hi",
            "M3_fit",
            "M3_lo",
            "M3_hi",
        ],
        "note": "首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。",
        "palette": "balance",
        "rows": 241,
        "cols": 11,
        "seed": 1913882586,
    },
]
KEY = "ribbon_forecast"
OPTIONS = dict(
    width=1.75,
    size=5.4,
    marks=10,
    markers="os^Dv<>phX*+",
    styles=["-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", "-.", ":"],
    fill=False,
    font="Times New Roman",
    fontsize=11,
    ordered=False,
    zoom=None,
    zoom2=None,
    focus=1,
    threshold=None,
    grid=False,
    figsize=(8.2, 4.92),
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
        x = D[:, 0]
        y = D[:, 1]
        cut = x[np.where(np.isfinite(y))[0][-1]]
        a.plot(x, y, c=ink, lw=1.9, label="Observed")
        for i in range((D.shape[1] - 2) // 3):
            pred, lo, hi = D[:, 2 + 3 * i : 5 + 3 * i].T
            band(a, x, lo, hi, P[i], 0.2)
            trace(a, x, pred, i, f"Model {i+1}", False)
        a.axvline(cut, ls=":", c=grey, lw=1.35)
        a.set_xlim(x[0], x[-1])
        legend(a)
        axes_label(a, xl, yl)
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
SAMPLES = ["""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,5.86110914,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,5.76750043,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,6.09290387,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,5.936742,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,6.36625361,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,5.92894263,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,6.37633581,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,6.28499711,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,6.26051383,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,6.54589907,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,6.1445258,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,6.38096633,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,6.59212296,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,7.26011836,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,6.51800381,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,6.64100833,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,6.51607279,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,6.60324566,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,6.51455898,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,6.66757637,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,6.10200777,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,6.45720381,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,6.26661935,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,5.95262589,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,6.19529587,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,5.47887125,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,6.37064625,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,5.99679039,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,5.45572489,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,5.94943214,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,5.31323624,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,5.15884432,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,5.38674492,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,5.30961446,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,5.36467049,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,5.38896597,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,5.46902075,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,5.26331248,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,5.0930932,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,4.97182034,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,5.05831956,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,5.04950666,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,5.09664836,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,5.4432437,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,5.30859569,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,5.34130934,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,5.31976478,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,5.3818252,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,5.42811405,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,5.59384743,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,5.42871506,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,5.93055319,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,6.08656577,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,6.81651929,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,6.8406391,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,7.33674005,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,8.13292486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,8.85294851,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,9.97053986,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,11.5202594,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,13.901455,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,15.4160669,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,17.9844307,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,22.251573,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,26.8964812,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,31.378284,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,36.0279137,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,39.5093852,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,41.9799325,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,43.5030163,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,44.7797591,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,44.3466856,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,43.5833664,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,42.024122,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,39.9720854,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,37.007778,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,34.2377988,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,31.7421135,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,30.3478897,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,28.4812766,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,27.2922766,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,26.8333599,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,26.5363371,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,26.104373,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,25.9781844,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,26.2623069,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,26.4787679,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,26.5465338,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,26.1557345,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,25.3780009,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,24.7706188,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,23.5610487,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,22.4241059,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,21.1496197,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,20.7692279,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,20.093311,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,19.8855328,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,19.6324818,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,19.5296555,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,20.1028542,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,20.665411,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,21.5856377,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,22.3960609,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,23.2898724,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,24.3999411,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,24.9742478,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,24.996034,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,25.1467084,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,25.1813564,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,24.5672399,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,24.7451797,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,23.7511249,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,23.5362854,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,23.0565157,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,22.081884,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,21.7134706,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,21.8823641,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,21.7326071,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,21.9887349,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,22.4285945,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,22.6140727,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,23.2263886,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,23.3177535,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,24.3563511,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,24.8455919,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,24.6085845,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,24.8181158,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,25.2835089,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,24.7680568,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,24.1256128,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,23.6068202,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,23.5289667,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,23.2158141,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,22.3894495,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,22.4376074,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,22.1675311,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,21.8549953,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,21.5674045,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,21.5769943,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,21.7193557,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,21.8223382,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,22.1220462,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,22.9907422,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,22.309372,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,22.2099443,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,23.240118,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,23.4171282,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,23.0063976,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,22.9587957,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256,22.9709256
6.25,NaN,22.6548076,22.5078382,22.801777,22.752232,22.4582933,23.0461708,22.8495722,22.408664,23.2904803
6.29166667,NaN,22.3613621,22.153516,22.5692082,22.555758,22.1400658,22.9714502,22.7494811,22.1259428,23.3730194
6.33333333,NaN,22.8181352,22.5635768,23.0726936,23.1085993,22.5994824,23.6177161,23.3968014,22.6331261,24.1604767
6.375,NaN,22.5983852,22.3044464,22.892324,22.9835683,22.3956907,23.5714458,23.3634195,22.4816032,24.2452358
6.41666667,NaN,22.418789,22.0901554,22.7474225,22.8969034,22.2396363,23.5541704,23.3646786,22.378778,24.3505792
6.45833333,NaN,22.7290781,22.3690781,23.0890781,23.2979073,22.5779073,24.0179073,23.8490268,22.7690268,24.9290268
6.5,NaN,22.6511724,22.262328,23.0400169,23.3080825,22.5303936,24.0857713,23.9371621,22.7706287,25.1036954
6.54166667,NaN,22.6659376,22.2502454,23.0816298,23.4078916,22.5765072,24.239276,24.1088017,22.8617251,25.3558783
6.58333333,NaN,23.5021429,23.0612347,23.943051,24.325717,23.4439007,25.2075333,25.0916502,23.7689258,26.4143747
6.625,NaN,23.5403051,23.0755471,24.0050631,24.4417069,23.5121909,25.3712229,25.2652531,23.8709791,26.6595271
6.66666667,NaN,24.0241579,23.5367156,24.5116002,24.9992468,24.0243622,25.9741314,25.8724755,24.4101486,27.3348024
6.70833333,NaN,24.7738783,24.2647614,25.2829952,25.8181876,24.7999539,26.8364214,26.7327365,25.2053858,28.2600871
6.75,NaN,25.2045307,24.674625,25.7344363,26.3132919,25.2534806,27.3731032,27.2604609,25.6707439,28.8501778
6.79166667,NaN,26.2415488,25.6916397,26.7914578,27.4097171,26.3098989,28.5095352,28.380567,26.7308397,30.0302942
6.83333333,NaN,26.4377305,25.8685205,27.0069405,27.6600123,26.5215923,28.7984322,28.645467,26.937837,30.3530969
6.875,NaN,27.3945856,26.8067081,27.9824632,28.6654671,27.489712,29.8412222,29.6564182,27.8927856,31.4200508
6.91666667,NaN,27.5487684,26.9427981,28.1547387,28.8625458,27.6506052,30.0744864,29.849959,28.0320482,31.6678699
6.95833333,NaN,27.7805905,27.1570522,28.4041288,29.1314012,27.8843246,30.3784777,30.1064237,28.2358088,31.9770386
7,NaN,27.9169528,27.2763281,28.5575775,29.2988076,28.0175582,30.5800569,30.2528742,28.3310001,32.1747483
7.04166667,NaN,29.1377308,28.4804638,29.7949979,30.544547,29.2300128,31.8590811,31.4694854,29.4976842,33.4412866
7.08333333,NaN,29.1117047,28.4382064,29.785203,30.5373398,29.1903432,31.8843365,31.4254732,29.4049782,33.4459682
7.125,NaN,30.2541318,29.5647843,30.9434793,31.6924181,30.3137231,33.0711132,32.536664,30.4686214,34.6047065
7.16666667,NaN,30.4053154,29.700475,31.1101558,31.8500946,30.4404137,33.2597754,32.6440595,30.5295383,34.7585807
7.20833333,NaN,29.9907344,29.2707344,30.7107344,31.4358922,29.9958922,32.8758922,32.1739609,30.0139609,34.3339609
7.25,NaN,30.887695,30.1528481,31.6225419,32.3271965,30.8575026,33.7968903,33.0046143,30.8000735,35.209155
7.29166667,NaN,31.0328742,30.2834744,31.7822739,32.4607984,30.9619989,33.9595979,33.0737469,30.8255476,35.3219462
7.33333333,NaN,31.6209959,30.8573206,32.3846712,33.0315705,31.5042198,34.5589211,33.5772351,31.2862091,35.868261
7.375,NaN,31.6612355,30.8835466,32.4389244,33.0488706,31.4934928,34.6042484,33.5254991,31.1924324,35.8585657
7.41666667,NaN,31.6027828,30.8113284,32.3942371,32.9621046,31.3791959,34.5450133,33.3690566,30.9946935,35.7434196
7.45833333,NaN,31.8019528,30.9969683,32.6069373,33.1278362,31.5178673,34.7378052,33.4656225,31.050669,35.8805759
7.5,NaN,31.5407904,30.7224995,32.3590813,32.8283906,31.1918088,34.4649724,33.098702,30.6438293,35.5535747
7.54166667,NaN,31.1081397,30.2767553,31.9395241,32.3529226,30.6901538,34.0156914,32.5586487,30.0644955,35.0528018
7.58333333,NaN,31.5488737,30.7045988,32.3931485,32.7466455,31.0580958,34.4351951,32.8918808,30.3590563,35.4247053
7.625,NaN,30.6288405,29.7718691,31.4858119,31.7757753,30.0618325,33.4897182,31.8658157,29.2949015,34.4367299
7.66666667,NaN,30.3864825,29.5169999,31.2559651,31.479149,29.7401837,33.2181142,31.5204755,28.9120277,34.1289233
7.70833333,NaN,30.1299035,29.2480872,31.0117198,31.1652891,29.4016564,32.9289217,31.1655411,28.5200922,33.81099
7.75,NaN,29.5055531,28.6115733,30.399533,30.4810873,28.6931275,32.269047,30.449024,27.7670844,33.1309636
7.79166667,NaN,28.6031547,27.6971746,29.5091348,29.5167295,27.7047693,31.3286898,29.4621804,26.74424,32.1801208
7.83333333,NaN,28.5389988,27.6211753,29.4568223,29.3889881,27.5533411,31.2246351,29.3227926,26.5693221,32.0762632
7.875,NaN,28.0720738,27.1425578,29.0015898,28.8573497,26.9983177,30.7163817,28.7912866,26.0027386,31.5798347
7.91666667,NaN,27.3991697,26.4581064,28.3402329,28.1191173,26.2369909,30.0012438,28.0658241,25.2426344,30.8890138
7.95833333,NaN,26.9562896,26.0038191,27.9087601,27.6108191,25.7058781,29.51576,27.5837022,24.7262907,30.4411136
8,NaN,26.0615621,25.0978194,27.0253048,26.6511185,24.7236331,28.5786039,26.6642547,23.7730265,29.5554828
8.04166667,NaN,26.427764,25.4528794,27.4026486,26.9533346,25.0035654,28.9031038,27.0213649,24.096711,29.9460187
8.08333333,NaN,25.7268057,24.7409051,26.7127063,26.189925,24.2181238,28.1617262,26.3279412,23.3702394,29.285643
8.125,NaN,25.2988985,24.3021036,26.2956933,25.7016507,23.7080609,27.6952404,25.9250761,22.9346915,28.9154607
8.16666667,NaN,25.5097899,24.5022186,26.5173613,25.8548085,23.8396658,27.8699512,26.1792736,23.1565595,29.2019876
8.20833333,NaN,25.2545993,24.2363655,26.272833,25.5450644,23.5085968,27.5815319,25.9862778,22.9315765,29.0409791
8.25,NaN,25.2096712,24.1808855,26.2384569,25.4493042,23.3917328,27.5068756,26.0229216,22.9365646,29.1092787
8.29166667,NaN,25.3077954,24.2685649,26.3470258,25.5008513,23.4223903,27.5793122,26.2223416,23.1046501,29.340033
8.33333333,NaN,24.9596373,23.9100659,26.0092086,25.110894,23.0117513,27.2100367,25.995405,22.8466909,29.144119
8.375,NaN,24.9859412,23.9261299,26.0457525,25.1006867,22.9810641,27.2203093,26.1629112,22.9834772,29.3423451
8.41666667,NaN,25.3992207,24.3292674,26.469174,25.4832376,23.3433311,27.6231441,26.7372809,23.5274211,29.9471407
8.45833333,NaN,25.4697827,24.3897827,26.5497827,25.5293306,23.3693306,27.6893306,26.9885808,23.7485808,30.2285808
8.5,NaN,25.223863,24.1339089,26.3138171,25.2656581,23.0857498,27.4455663,26.9426599,23.6727975,30.2125223
8.54166667,NaN,25.3840469,24.2842288,26.4838651,25.4152397,23.2156034,27.614876,27.3215735,24.022119,30.621028
8.58333333,NaN,24.8456203,23.7360258,25.9552149,24.8737709,22.6545819,27.09296,27.0199377,23.6911541,30.3487213
8.625,NaN,24.8837713,23.7644858,26.0030568,24.9168228,22.6782518,27.1553937,27.312136,23.9542795,30.6699924
8.66666667,NaN,25.2108167,24.0819235,26.33971,25.2570664,22.9992799,27.5148529,27.9095521,24.5228723,31.2962319
8.70833333,NaN,25.437642,24.299222,26.5760619,25.5057108,23.2288709,27.7825507,28.4220167,25.0067568,31.8372766
8.75,NaN,24.9672191,23.8193515,26.1150866,25.0660195,22.7702843,27.3617547,28.2513337,24.8077309,31.6949364
8.79166667,NaN,25.0797295,23.9224914,26.2369676,25.2184315,22.9039553,27.5329076,28.676412,25.2046977,32.1481262
8.83333333,NaN,25.211901,24.0453676,26.3784343,25.3998964,23.0668298,27.7329631,29.1326122,25.6330122,32.6322121
8.875,NaN,25.3698732,24.1941181,26.5456283,25.6167396,23.2652295,27.9682498,29.6246232,26.097358,33.1518885
8.91666667,NaN,25.164778,23.9798729,26.349683,25.4802404,23.1104303,27.8500505,29.7620536,26.2073384,33.3167687
8.95833333,NaN,25.1136609,23.919676,26.3076459,25.5075532,23.1195834,27.8955231,30.0603649,26.4784101,33.6423197
9,NaN,25.5508642,24.347868,26.7538605,26.0330892,23.6270967,28.4390817,30.8522673,27.2432786,34.4612561
9.04166667,NaN,25.2281643,24.0162237,26.4401049,25.8086534,23.3847722,28.2325346,30.8878699,27.2520481,34.5236917
9.08333333,NaN,24.7009917,23.4801723,25.9218111,25.3896643,22.9480255,27.8313031,30.7209136,27.0584554,34.3833718
9.125,NaN,24.8510683,23.6214342,26.0807024,25.6577903,23.1985222,28.1170585,31.2314218,27.5425196,34.9203241
9.16666667,NaN,25.0388301,23.8004441,26.2772162,25.9733728,23.4966007,28.4501449,31.7781363,28.0629781,35.4932944
9.20833333,NaN,25.269234,24.0221574,26.5163105,26.3412326,23.8470794,28.8353858,32.3643372,28.6231075,36.1055669
9.25,NaN,25.4191903,24.1634834,26.6748973,26.6381032,24.1266892,29.1495171,32.8652894,29.0981685,36.6324103
9.29166667,NaN,25.248529,23.9842506,26.5128075,26.6235965,24.0950396,29.1521534,33.0392204,29.2463851,36.8320558
9.33333333,NaN,25.114387,23.8415948,26.3871792,26.6545918,24.1090074,29.2001762,33.2417212,29.4233445,37.0600978
9.375,NaN,25.4270257,24.1457763,26.7082751,27.1410532,24.5785544,29.703552,33.8815751,30.0378269,37.7253233
9.41666667,NaN,25.1527586,23.8631075,26.4424097,27.0489586,24.4696564,29.6282609,33.9236973,30.054744,37.7926507
9.45833333,NaN,25.0476075,23.7496091,26.345606,27.133957,24.5379601,29.7299539,34.1228016,30.2288063,38.016797
9.5,NaN,25.4428099,24.1365174,26.7491023,27.7268766,25.1142917,30.3394615,34.8089176,30.8900402,38.727795
9.54166667,NaN,24.8862435,23.5717094,26.2007777,27.3751516,24.7460834,30.0042199,34.5288248,30.5852224,38.4724272
9.58333333,NaN,24.8135786,23.4908541,26.136303,27.5139754,24.8685265,30.1594244,34.7172129,30.7490395,38.6853863
9.625,NaN,24.3765421,23.0456777,25.7074065,27.294567,24.6328383,29.9562958,34.5249534,30.5323603,38.5175466
9.66666667,NaN,24.8123687,23.4734139,26.1513235,27.9536234,25.2757138,30.631533,35.1885568,31.1716923,39.2054212
9.70833333,NaN,24.4212824,23.0742858,25.7682791,27.7908035,25.0968102,30.4847969,35.0076592,30.9666692,39.0486491
9.75,NaN,24.5623463,23.2073555,25.917337,28.16458,25.4545985,30.8745616,35.340876,31.2759037,39.4058484
9.79166667,NaN,24.1019102,22.7389722,25.4648482,27.9406894,25.2148134,30.6665654,35.0542532,30.9654392,39.1430673
9.83333333,NaN,24.4681224,23.0972832,25.8389615,28.5466455,25.8049672,31.2883238,35.5757795,31.463262,39.6882969
9.875,NaN,24.0214716,22.6427765,25.4001666,28.3422847,25.5848946,31.0996748,35.2659296,31.1298445,39.4020147
9.91666667,NaN,24.1939546,22.8074482,25.580461,28.7589356,25.9859228,31.5319484,35.5568309,31.3973117,39.7163501
9.95833333,NaN,24.081019,22.686745,25.4752931,28.8913643,26.1028163,31.6799123,35.5442042,31.3613822,39.7270263
10,NaN,23.789408,22.3874094,25.1914066,28.8456223,26.0416251,31.6496194,35.3352052,31.1292095,39.5412009
""",
"""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,22.3190802,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,22.7117286,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,24.7904534,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,23.5239103,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,24.9464486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,25.794623,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,25.4313668,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,25.8199867,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,26.0546371,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,27.205993,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,27.1723017,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,27.762558,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,26.4240413,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,27.0979301,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,25.6314996,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,26.7813906,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,27.1715624,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,26.1097785,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,25.9845431,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,25.1697343,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,25.7994345,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,24.7504118,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,24.2094688,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,24.309013,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,22.999759,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,21.9803616,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,22.5162425,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,21.7676125,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,21.2955904,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,20.438923,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,20.088804,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,19.5641981,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,20.0074777,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,19.5003204,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,19.3682443,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,18.6881942,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,19.3650798,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,19.367895,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,18.3114183,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,19.8410268,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,20.299972,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,20.3552239,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,20.8885012,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,20.8911204,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,21.5808882,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,22.4653407,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,22.7461341,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,24.3286327,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,25.7583916,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,26.6942361,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,27.2125305,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,28.7762464,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,29.6149529,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,30.8094821,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,33.0516939,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,34.1659263,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,35.3304933,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,37.0827838,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,38.9864176,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,39.6800377,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,41.957147,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,43.2472752,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,44.6856355,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,46.8448669,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,48.4346319,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,50.319238,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,51.7698649,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,53.515726,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,54.1679079,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,55.6152575,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,55.7250272,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,57.0209687,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,57.8706617,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,58.2094017,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,58.9596959,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,59.0198722,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,58.9197122,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,58.3234839,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,56.8432528,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,56.7692658,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,56.1174325,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,55.7664572,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,53.4777649,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,52.9122583,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,51.2139576,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,49.9623442,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,48.2757541,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,46.2008088,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,45.6079885,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,44.0728814,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,41.8083475,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,40.8516306,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,39.2382392,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,37.8634772,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,36.1535491,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,35.7601259,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,33.9569293,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,33.3854857,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,32.9482844,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,31.435405,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,31.1024914,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,30.6643102,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,29.456302,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,29.3513717,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,29.2537929,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,28.1992325,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,27.6513843,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,28.1078319,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,28.619029,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,26.2781167,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,26.9491814,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,26.9944481,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,26.1486365,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,25.906635,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,25.8522146,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,26.042231,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,25.1231504,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,24.8286993,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,23.9428289,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,23.5035276,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,24.2711745,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,22.4955278,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,22.7184281,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,21.9782837,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,22.2809966,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,21.5043554,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,21.397867,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,20.9933392,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,21.0315077,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,21.0758453,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,20.6811975,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,20.8003944,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,19.5388627,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,20.9605386,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,20.0956579,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,20.2771682,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,20.6383432,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,20.6401032,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,20.2856001,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,21.1291315,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,21.4407636,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,21.7427468,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,22.9878883,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,22.9099188,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,23.2572856,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,23.8670889,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,23.0069954,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,24.0035383,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,23.2421308,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997,23.7844997
6.25,NaN,25.025968,24.7581571,25.2937789,25.203497,24.6678752,25.7391187,25.3808723,24.5774397,26.1843049
6.29166667,NaN,26.5317535,26.1530117,26.9104953,26.8859861,26.1285026,27.6434697,27.2389927,26.1027673,28.375218
6.33333333,NaN,26.6209787,26.1571167,27.0848408,27.1502688,26.2225447,28.0779929,27.6754371,26.283851,29.0670233
6.375,NaN,27.5563174,27.0206956,28.0919391,28.2582065,27.186963,29.32945,28.9503799,27.3435146,30.5572452
6.41666667,NaN,28.254192,27.6553487,28.8530354,29.1254227,27.9277361,30.3231094,29.9778131,28.1812831,31.7743431
6.45833333,NaN,28.962665,28.306665,29.618665,29.9991981,28.6871981,31.3111981,31.0034603,29.0354603,32.9714603
6.5,NaN,29.9459908,29.2374298,30.6545518,31.1430269,29.7259049,32.5601488,32.2893497,30.1636667,34.4150326
6.54166667,NaN,31.7714903,31.0140068,32.5289739,33.1234954,31.6085283,34.6384625,34.4007095,32.1282588,36.6731601
6.58333333,NaN,32.5842256,31.780793,33.3876582,34.0849607,32.4780954,35.691826,35.4806613,33.0703634,37.8909592
6.625,NaN,33.1092883,32.2623959,33.9561806,34.7518428,33.058058,36.4456275,36.2525269,33.7118499,38.793204
6.66666667,NaN,34.5352949,33.6470667,35.4235231,36.3121236,34.5356673,38.08858,37.9033403,35.2386557,40.5680249
6.70833333,NaN,36.6975836,35.7698595,37.6253077,38.6005473,36.7450991,40.4559955,40.2670585,37.4838862,43.0502308
6.75,NaN,37.7463336,36.7807278,38.7119395,39.766743,37.8355312,41.6979547,41.4926953,38.5958777,44.3895129
6.79166667,NaN,39.0450505,38.042994,40.0471071,41.1737128,39.1695997,43.1778259,42.9428171,39.9366474,45.9489867
6.83333333,NaN,40.9941761,39.956949,42.0314032,43.2214451,41.146991,45.2958993,45.0171626,41.9054813,48.1288438
6.875,NaN,42.2351518,41.1639083,43.3063953,44.5509802,42.4084932,46.6934673,46.3567133,43.1429828,49.5704438
6.91666667,NaN,44.5907189,43.4865063,45.6949314,46.9847132,44.7762881,49.1931383,48.7839996,45.471362,52.0966373
6.95833333,NaN,46.5331142,45.3968889,47.6693395,48.9945914,46.7221408,51.2670421,50.7712991,47.3626232,54.1799751
7,NaN,47.9028288,46.7354683,49.0701894,50.4208753,48.0861541,52.7555964,52.1593967,48.657315,55.6614783
7.04166667,NaN,48.36557,47.1678833,49.5632566,50.9291016,48.5337282,53.3244749,52.6145449,49.0214849,56.2076049
7.08333333,NaN,49.3234481,48.0961845,50.5507117,51.9212721,49.4667448,54.3757993,53.5396484,49.8578575,57.2214393
7.125,NaN,50.3940118,49.1378674,51.6501562,53.0148891,50.5026004,55.5271779,54.5532927,50.7848596,58.3217258
7.16666667,NaN,50.9862813,49.7019054,52.2706571,53.61899,51.0502383,56.1877417,55.0657705,51.212643,58.9188981
7.20833333,NaN,50.4288443,49.1168443,51.7408443,53.062243,50.438243,55.686243,54.4071681,50.4711681,58.3431681
7.25,NaN,50.4499577,49.1109033,51.7890121,53.0730493,50.3949405,55.7511581,54.307455,50.2902919,58.3246182
7.29166667,NaN,49.9085008,48.5429279,51.2740737,52.5104961,49.7793503,55.2416419,53.6274245,49.5307058,57.7241432
7.33333333,NaN,49.2910326,47.8994465,50.6826188,51.861413,49.0782407,54.6445853,52.8557352,48.6809767,57.0304936
7.375,NaN,48.1995875,46.7824656,49.6167095,50.7281671,47.8939231,53.562411,51.5966901,47.3453242,55.848056
7.41666667,NaN,46.8717253,45.4295196,48.313931,49.3487118,46.4643004,52.2331232,50.0902687,45.7636515,54.4168858
7.45833333,NaN,45.5919768,44.1251162,47.0588374,48.0080311,45.0743099,50.9417522,48.6235526,44.2229708,53.0241344
7.5,NaN,43.2364037,41.7452958,44.7275116,45.5826973,42.6004816,48.564913,46.0752649,41.6019413,50.5485885
7.54166667,NaN,41.7997541,40.284787,43.3147212,44.0680251,41.0380909,47.0979594,44.4429038,39.8980025,48.9878051
7.58333333,NaN,39.9290989,38.3906425,41.4675553,42.1117052,39.0347925,45.188618,42.3763563,37.7609872,46.9917254
7.625,NaN,39.1434342,37.5818418,40.7050265,41.2334043,38.1102196,44.356589,41.3974779,36.7127009,46.082255
7.66666667,NaN,37.3372477,35.7528572,38.9216383,39.3283288,36.1595478,42.4971099,39.4036349,34.6504634,44.1568065
7.70833333,NaN,36.2889304,34.6820651,37.8957956,38.175633,34.9619025,41.3893635,38.1760923,33.3554964,42.9966881
7.75,NaN,34.8830248,33.2539948,36.5120548,36.6606648,33.4026048,39.9187247,36.6022383,31.7151484,41.4893283
7.79166667,NaN,34.0395283,32.3886312,35.6904254,35.7042647,32.4024704,39.0060589,35.604864,30.6521727,40.5575554
7.83333333,NaN,33.6843898,32.0119114,35.3568682,35.2332592,31.8883024,38.578216,35.1126363,30.0952011,40.1300715
7.875,NaN,32.3626496,30.6688649,34.0564343,33.7935969,30.4060274,37.1811663,33.6732152,28.5918611,38.7545694
7.91666667,NaN,31.6666567,29.9518304,33.3814831,32.9785613,29.5489087,36.408214,32.8814493,27.7369703,38.0259283
7.95833333,NaN,32.0112433,30.2756304,33.7468561,33.2039414,29.7327157,36.6751671,33.1545284,27.9476898,38.3613669
8,NaN,31.3448862,29.5887328,33.1010396,32.4191888,28.9068821,35.9314956,32.4431259,27.1746658,37.711586
8.04166667,NaN,30.7583641,28.9819077,32.5348205,31.7160704,28.1631576,35.2689832,31.8400367,26.5106675,37.1694059
8.08333333,NaN,30.1379239,28.3413939,31.9344539,30.9818302,27.3887702,34.5748902,31.2333264,25.8437364,36.6229164
8.125,NaN,30.5317425,28.7153608,32.3481243,31.2656465,27.632883,34.89841,31.6727773,26.2236321,37.1219226
8.16666667,NaN,29.6439759,27.807957,31.4799948,30.2726764,26.6006386,33.9447142,30.8639238,25.3558672,36.3719805
8.20833333,NaN,30.7996339,28.9441857,32.6550821,31.3289258,27.6180294,35.0398222,32.1329148,26.5665702,37.6992594
8.25,NaN,30.2423312,28.3676551,32.1170074,30.6789959,26.9296436,34.4283482,31.7242543,26.1002258,37.3482827
8.29166667,NaN,29.1863078,27.2925989,31.0800167,29.5380986,25.7506808,33.3255164,30.8528142,25.1716876,36.5339409
8.33333333,NaN,29.7895516,27.8769993,31.7021038,30.0651749,26.2400704,33.8902793,31.6769504,25.9392938,37.4146071
8.375,NaN,30.1219,28.1906883,32.0531117,30.3309917,26.4685683,34.1934151,32.2666008,26.4729656,38.0602359
8.41666667,NaN,29.0995171,27.1498245,31.0492097,29.2526146,25.3532293,33.1519998,31.5377602,25.6886823,37.3868381
8.45833333,NaN,28.8739406,26.9059406,30.8419406,28.9824501,25.0464501,32.9184501,31.6415282,25.7375282,37.5455282
8.5,NaN,28.9538125,26.9676738,30.9399511,29.0299724,25.0576951,33.0022496,32.0858423,26.1274264,38.0442582
8.54166667,NaN,29.7318622,27.7277491,31.7359753,29.7887023,25.7804761,33.7969285,33.2624662,27.2501268,39.2748055
8.58333333,NaN,28.7363795,26.7144517,30.7583073,28.7876761,24.7438205,32.8315317,32.6984689,26.6326855,38.7642522
8.625,NaN,28.3816708,26.3420839,30.4212577,28.4418979,24.3627241,32.5210717,32.8066909,26.6879302,38.9254515
8.66666667,NaN,28.2840432,26.2269488,30.3411376,28.3683203,24.2541316,32.4825091,33.2017388,27.0304556,39.373022
8.70833333,NaN,27.5408283,25.4663742,29.6152825,27.6648649,23.5159566,31.8137732,32.9790223,26.7556599,39.2023848
8.75,NaN,27.5679493,25.4762794,29.6596191,27.7479856,23.564646,31.9313253,33.5523359,27.2773264,39.8273454
8.79166667,NaN,27.2427393,25.1339943,29.3514843,27.4954851,23.2779951,31.712975,33.796694,27.4704591,40.1229289
8.83333333,NaN,27.2006216,25.0749387,29.3263046,27.5431911,23.2918252,31.794557,34.3450287,27.9679799,40.7220776
8.875,NaN,26.6085133,24.4660263,28.7510003,27.0583588,22.7733848,31.3433329,34.3616134,27.9341523,40.7890745
8.91666667,NaN,25.6806809,23.5215206,27.8398412,26.2555236,21.9372029,30.5738443,34.0579387,27.5804577,40.5354197
8.95833333,NaN,25.548505,23.3727991,27.7242109,26.2662643,21.9148526,30.617676,34.5624989,28.0353813,41.0896165
9,NaN,26.5206298,24.3285033,28.7127563,27.3993508,23.0150978,31.7836038,36.1809643,29.6045848,42.7573439
9.04166667,NaN,25.6371439,23.4287188,27.845569,26.6949241,22.2780739,31.1117742,35.9503853,29.32511,42.5756605
9.08333333,NaN,25.1749464,22.9503422,27.3995506,26.4298609,21.9806524,30.8790694,36.1445819,29.4707692,42.8183946
9.125,NaN,24.8695131,22.6288465,27.1101796,26.3395398,21.8582067,30.820873,36.495935,29.7739353,43.2179347
9.16666667,NaN,24.7961804,22.5395658,27.052795,26.4991249,21.9858957,31.012354,37.0766938,30.3068501,43.8465375
9.20833333,NaN,24.5326128,22.2601622,26.8050635,26.4860326,21.9411313,31.0309339,37.4614676,30.6441156,44.2788196
9.25,NaN,24.2335376,21.9453604,26.5217147,26.4546676,21.8783133,31.0310219,37.8019847,30.9374533,44.6665162
9.29166667,NaN,24.2341796,21.9303833,26.5379759,26.7398581,22.1322655,31.3474507,38.4305505,31.5191617,45.3419394
9.33333333,NaN,24.4938761,22.1745658,26.8131863,27.3004714,22.6618509,31.9390919,39.3036849,32.3457542,46.2616157
9.375,NaN,24.9311737,22.5964526,27.2658948,28.0545127,23.3850705,32.7239549,40.3372415,33.3330781,47.3414048
9.41666667,NaN,23.4902123,21.1401813,25.8402432,26.9455101,22.2454483,31.645572,39.4728118,32.422719,46.5229045
9.45833333,NaN,25.6113527,23.2461111,27.9765944,29.4131451,24.6826618,34.1436284,42.1483731,35.0526482,49.244098
9.5,NaN,24.5692125,22.1888573,26.9495676,28.7312896,23.9705793,33.4919999,41.6363421,34.4952766,48.7774076
9.54166667,NaN,24.0369267,21.6415534,26.4323001,28.5722704,23.7815238,33.363017,41.6078526,34.4217327,48.7939726
9.58333333,NaN,25.4502945,23.0399966,27.8605924,30.3710177,25.5504219,35.1916136,43.4969171,36.2660234,50.7278108
9.625,NaN,24.7944649,22.3693342,27.2195955,30.1117548,25.2614935,34.9620161,43.2871255,36.0117336,50.5625175
9.66666667,NaN,25.087373,22.6474998,27.5272463,30.8114372,25.9316907,35.6911836,43.9950936,36.6754739,51.3147132
9.70833333,NaN,25.8103166,23.3557894,28.2648439,31.9503328,27.0412784,36.8593873,45.1010475,37.7374658,52.4646293
9.75,NaN,25.3829461,22.9138518,27.8520404,31.9470165,27.0088279,36.8852051,45.0238226,37.6165397,52.4311055
9.79166667,NaN,25.2293842,22.7458083,27.7129602,32.2244929,27.2573411,37.1916448,45.1869871,37.7362593,52.6377148
9.83333333,NaN,25.1673555,22.6693819,27.665329,32.5993309,27.6033838,37.5952781,45.4079751,37.9140544,52.9018958
9.875,NaN,25.826373,23.3140843,28.3386617,33.6998548,28.6752773,38.7244322,46.3162744,38.7794082,53.8531405
9.91666667,NaN,26.1769933,23.6504705,28.7035161,34.4954031,29.4423575,39.5484486,46.8826791,39.3031108,54.4622474
9.95833333,NaN,25.8439793,23.3033023,28.3846564,34.6094974,29.5281433,39.6908516,46.7324501,39.1104189,54.3544814
10,NaN,26.6779466,24.1231937,29.2326996,35.8914927,30.7819868,41.0009986,47.7169549,40.0526961,55.3812138
""",
"""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,20.9048619,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,21.2309089,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,21.74123,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,21.7865271,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,21.8982416,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,22.2211583,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,22.6326594,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,22.8707039,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,23.1628608,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,23.2863401,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,23.7733743,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,23.7600585,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,24.1539965,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,24.2731798,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,24.6757763,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,24.4496565,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,24.5451303,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,24.9724773,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,25.3452538,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,25.0969383,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,25.4782392,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,25.3979974,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,25.6415726,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,25.7510729,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,25.862757,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,25.8718272,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,26.2730255,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,26.2259364,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,26.3427884,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,26.5479263,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,26.5382931,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,26.829933,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,26.6203472,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,27.2304153,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,27.0760271,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,27.2228163,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,27.3123652,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,27.4661036,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,27.767146,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,27.9266899,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,27.9676218,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,28.1933362,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,28.0084647,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,28.3133135,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,28.5920483,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,28.7280395,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,28.7720601,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,28.8845946,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,29.1085676,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,29.5578196,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,29.1971798,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,29.4308604,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,29.6431162,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,30.0157627,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,30.2027555,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,30.330667,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,30.5757028,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,30.3940479,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,31.227969,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,30.9572353,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,31.158706,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,31.3808057,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,31.8732304,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,31.7812969,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,31.931257,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,32.5316389,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,32.8755234,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,32.7640749,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,32.9432552,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,32.9134329,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,33.3617224,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,33.6084888,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,33.7394868,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,33.7745579,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,33.7559491,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,33.9554419,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,33.8717884,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,34.1732624,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,34.1585354,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,33.911132,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,34.3936279,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,34.2376444,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,34.1228099,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,33.7628891,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,33.4214944,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,33.8519145,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,33.9903285,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,33.8165441,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,33.7514772,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,33.7231723,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,33.7535245,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,33.6953591,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,33.791764,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,33.7971373,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,33.5071559,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,33.679248,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,33.877103,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,33.7656055,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,33.5839152,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,34.0260593,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,34.1361618,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,34.0509047,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,34.3307778,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,34.4507971,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,34.6079952,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,34.4480269,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,34.4966958,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,35.0046961,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,34.8873616,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,35.1143268,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,35.1300315,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,35.4006631,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,35.5231158,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,35.5864234,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,35.5788213,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,35.743412,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,35.8484024,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,36.0221671,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,35.7935471,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,36.0320559,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,36.0868309,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,36.1409475,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,36.0048877,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,36.3343993,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,36.577077,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,36.4245615,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,36.3350691,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,36.2946572,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,36.2660074,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,36.5100512,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,36.6033696,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,36.2241508,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,36.67844,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,36.7837289,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,36.6412777,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,36.3264891,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,36.6947952,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,36.6936124,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,36.411828,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,36.3727029,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,36.4398383,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,36.5024149,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,36.6910576,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,36.4236765,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,36.6518223,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,36.572811,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,36.4809665,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,36.5671028,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,36.568012,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422,36.4678422
6.25,NaN,36.8376366,36.749455,36.9258183,36.8960913,36.719728,37.0724546,36.9544954,36.6899505,37.2190403
6.29166667,NaN,36.9149497,36.790242,37.0396574,37.0315873,36.782172,37.2810026,37.1478211,36.7736982,37.5219441
6.33333333,NaN,36.7975012,36.6447662,36.9502363,36.9717797,36.6663095,37.2772498,37.1447009,36.6864958,37.6029061
6.375,NaN,36.8781277,36.7017645,37.054491,37.1092375,36.756511,37.4619641,37.3371483,36.8080585,37.8662381
6.41666667,NaN,36.8087573,36.6115772,37.0059374,37.095626,36.7012657,37.4899862,37.3762911,36.7847507,37.9678315
6.45833333,NaN,37.2437458,37.0277458,37.4597458,37.5850433,37.1530433,38.0170433,37.915715,37.267715,38.563715
6.5,NaN,36.933582,36.7002753,37.1668887,37.327728,36.8611147,37.7943414,37.7051758,37.0052558,38.4050958
6.54166667,NaN,37.1326889,36.8832736,37.3821042,37.5778613,37.0790306,38.0766919,37.9984074,37.2501614,38.7466533
6.58333333,NaN,36.9712629,36.706718,37.2358078,37.4654074,36.9363176,37.9944972,37.9249673,37.1313327,38.718602
6.625,NaN,36.678205,36.3993502,36.9570598,37.2190461,36.6613365,37.7767557,37.7131738,36.8766094,38.5497382
6.66666667,NaN,37.2504073,36.9579419,37.5428726,37.8354606,37.2505298,38.4203914,38.3593978,37.4820017,39.236794
6.70833333,NaN,37.0920989,36.7866287,37.397569,37.7186845,37.1077442,38.3296247,38.2674138,37.3510034,39.1838242
6.75,NaN,36.9437776,36.6258342,37.261721,37.6090343,36.9731475,38.2449211,38.1773357,37.2235055,39.1311659
6.79166667,NaN,37.0915222,36.7615768,37.4214677,37.7924232,37.1325323,38.4523141,38.3749332,37.3850968,39.3647695
6.83333333,NaN,36.879513,36.537987,37.221039,37.612882,36.9298301,38.295934,38.2041548,37.1795769,39.2287328
6.875,NaN,36.5355279,36.1828014,36.8882544,37.2980568,36.5926037,38.0035098,37.8926274,36.8344479,38.950807
6.91666667,NaN,36.7332734,36.3696912,37.0968555,37.5215398,36.7943754,38.2487041,38.1139878,37.0232412,39.2047343
6.95833333,NaN,36.5028056,36.1286826,36.8769286,37.313292,36.5650461,38.061538,37.8983055,36.7759366,39.0206744
7,NaN,36.2123746,35.8279998,36.5967495,37.0414875,36.2727379,37.8102371,37.6139275,36.460803,38.7670519
7.04166667,NaN,36.0286215,35.6342612,36.4229817,36.8727112,36.0839907,37.6614316,37.4276742,36.2445935,38.6107549
7.08333333,NaN,36.3568053,35.9527063,36.7609043,37.2121864,36.4039884,38.0203844,37.7450664,36.5327694,38.9573634
7.125,NaN,36.0600211,35.6464126,36.4736296,36.9229929,36.0957759,37.7502099,37.4295404,36.1887149,38.6703659
7.16666667,NaN,35.5506553,35.1277511,35.9735596,36.4175228,35.5717143,37.2633313,36.8939018,35.6251891,38.1626145
7.20833333,NaN,35.8074193,35.3754193,36.2394193,36.674514,35.810514,37.538514,37.1173552,35.8213552,38.4133552
7.25,NaN,35.6796745,35.2387663,36.1205826,36.5433754,35.661559,37.4251917,36.949826,35.6271016,38.2725505
7.29166667,NaN,35.8457708,35.396131,36.2954107,36.7025254,35.8032456,37.6018051,37.0702945,35.7213749,38.419214
7.33333333,NaN,35.8786875,35.4204823,36.3368927,36.7250323,35.8086219,37.6414426,37.052431,35.6778154,38.4270466
7.375,NaN,36.0578613,35.5912479,36.5244746,36.8904423,35.9572157,37.823669,37.1764194,35.7765794,38.5762594
7.41666667,NaN,36.2243426,35.74947,36.6992153,37.0399358,36.0901905,37.989681,37.2841069,35.8594891,38.7087248
7.45833333,NaN,36.4380981,35.9551074,36.9210888,37.2336282,36.2676468,38.1996096,37.4362999,35.9873279,38.885272
7.5,NaN,36.5487681,36.0577935,37.0397426,37.3213282,36.3393791,38.3032773,37.4835151,36.0105914,38.9564387
7.54166667,NaN,36.6989829,36.2001523,37.1978135,37.4458526,36.4481914,38.4435139,37.5692883,36.0727964,39.0657802
7.58333333,NaN,36.9867344,36.4801695,37.4932993,37.7053975,36.6922677,38.7185273,37.7925387,36.272844,39.3122334
7.625,NaN,37.2971732,36.7829903,37.811356,37.9853341,36.9569684,39.0136998,38.0393583,36.4968098,39.5819069
7.66666667,NaN,37.2741183,36.7524287,37.7958078,37.9297181,36.886339,38.9730972,37.954514,36.3894453,39.5195827
7.70833333,NaN,37.7431554,37.2140656,38.2722451,38.3643867,37.3062071,39.4225663,38.3645379,36.7772686,39.9518073
7.75,NaN,38.1515495,37.6151616,38.6879374,38.73687,37.6640941,39.8096458,38.717632,37.1084682,40.3267958
7.79166667,NaN,38.3880855,37.8444974,38.9316736,38.9362304,37.8490543,40.0234066,38.9035009,37.2727367,40.5342652
7.83333333,NaN,38.4857861,37.935092,39.0364802,38.9957797,37.8943914,40.0971679,38.9560624,37.30398,40.6081447
7.875,NaN,38.5861896,38.02848,39.1438992,39.0573551,37.9419359,40.1727743,39.0177173,37.3445885,40.6908461
7.91666667,NaN,39.2072926,38.6426546,39.7719305,39.6392611,38.5099853,40.768537,39.6072852,37.9133714,41.301199
7.95833333,NaN,39.3450769,38.7735946,39.9165592,39.7377946,38.59483,40.8807591,39.7215244,38.0070776,41.4359713
8,NaN,39.2332931,38.6550475,39.8115387,39.5870269,38.4305356,40.7435181,39.5949086,37.8601717,41.3296455
8.04166667,NaN,39.6147413,39.0298105,40.199672,39.9300836,38.7602221,41.0999451,39.9709018,38.2161095,41.725694
8.08333333,NaN,39.5967422,39.0052019,40.1882826,39.8746138,38.6915331,41.0576946,39.9574235,38.1828025,41.7320446
8.125,NaN,39.5761534,38.9780765,40.1742303,39.8178047,38.6216509,41.0139586,39.95186,38.1576292,41.7460908
8.16666667,NaN,39.737485,39.1329422,40.3420278,39.9444961,38.7354105,41.1535817,40.1391751,38.3255467,41.9528036
8.20833333,NaN,39.7709098,39.1599696,40.3818501,39.9451889,38.7233084,41.1670694,40.209917,38.3770962,42.0427377
8.25,NaN,39.8075404,39.190269,40.4248119,39.9513203,38.7167774,41.1858631,40.2954907,38.4436765,42.147305
8.29166667,NaN,39.7443325,39.1207942,40.3678707,39.860166,38.6130894,41.1072426,40.2930602,38.4224453,42.163675
8.33333333,NaN,39.8437491,39.2140063,40.4734919,39.9345031,38.6750175,41.1939888,40.4652097,38.5759813,42.3544381
8.375,NaN,39.7816895,39.1458027,40.4175763,39.8505368,38.5787632,41.1223104,40.4878715,38.5802111,42.3955318
8.41666667,NaN,39.9156283,39.2736563,40.5576003,39.9660384,38.6820945,41.2499824,40.7184644,38.7925485,42.6443803
8.45833333,NaN,40.0332381,39.3852381,40.6812381,40.0689668,38.7729668,41.3649668,40.9445169,39.0005169,42.8885169
8.5,NaN,40.2612692,39.6072968,40.9152417,40.2863463,38.9784013,41.5942912,41.2925474,39.3306299,43.2544648
8.54166667,NaN,39.8189028,39.1590119,40.4787937,39.8376184,38.5178366,41.1574002,40.9814187,39.001746,42.9610914
8.58333333,NaN,39.9163146,39.2505579,40.5820713,39.933205,38.6016915,41.2647184,41.220905,39.2236349,43.2181752
8.625,NaN,40.21453,39.5429587,40.8861013,40.2343609,38.8912183,41.5775035,41.6715488,39.6568349,43.6862627
8.66666667,NaN,39.9172478,39.2399118,40.5945837,39.9449976,38.5903257,41.2996695,41.536489,39.5044811,43.5684969
8.70833333,NaN,40.0840751,39.4010232,40.7671271,40.1249164,38.7588125,41.4910204,41.8747,39.8255441,43.9238559
8.75,NaN,40.120139,39.4314185,40.8088596,40.1794193,38.8019782,41.5568604,42.0906078,40.0244461,44.1567695
8.79166667,NaN,40.0830927,39.3887498,40.7774355,40.1663138,38.7776281,41.5549995,42.2411021,40.1580736,44.3241307
8.83333333,NaN,40.1056633,39.4057433,40.8055833,40.2184606,38.8186206,41.6183006,42.45809,40.35833,44.55785
8.875,NaN,40.2213774,39.5159244,40.9268305,40.3694973,38.9585912,41.7804034,42.7742275,40.6578683,44.8905866
8.91666667,NaN,40.2255865,39.5146435,40.9365296,40.414864,38.9929779,41.8367501,42.9839519,40.8511228,45.116781
8.95833333,NaN,40.205065,39.4886741,40.921456,40.4414004,39.0086185,41.8741823,43.1730874,41.0239146,45.3222603
9,NaN,40.4929228,39.7711251,41.2147206,40.7822578,39.3386623,42.2258533,43.6737647,41.5083714,45.8391579
9.04166667,NaN,40.3243584,39.597194,41.0515228,40.6726519,39.2183231,42.1269806,43.7201818,41.5386887,45.9016748
9.08333333,NaN,40.3710985,39.6386069,41.1035902,40.7843021,39.3193188,42.2492854,43.9830517,41.7855768,46.1805266
9.125,NaN,40.1727939,39.4350134,40.9105743,40.6568271,39.1812662,42.132388,44.001006,41.7876646,46.2143473
9.16666667,NaN,40.0193188,39.2762872,40.7623504,40.5800444,39.0939811,42.0661077,44.0629025,41.8338076,46.2919974
9.20833333,NaN,40.1747063,39.4264603,40.9229522,40.8179055,39.3214136,42.3143974,44.4317682,42.1870304,46.6765061
9.25,NaN,39.9729307,39.2195065,40.7263548,40.7042783,39.19743,42.2111267,44.4405901,42.1803175,46.7008626
9.29166667,NaN,40.2787766,39.5202095,41.0373437,41.1038171,39.586683,42.6209512,44.9531914,42.6774902,47.2288926
9.33333333,NaN,40.2067088,39.4430335,40.9703842,41.1308317,39.6034811,42.6581823,45.0831093,42.7920834,47.3741353
9.375,NaN,40.3990994,39.6303497,41.167849,41.4275159,39.8900166,42.9650151,45.471829,43.1655801,47.7780779
9.41666667,NaN,40.1923127,39.418522,40.9661033,41.3300327,39.7824514,42.877614,45.4548759,43.1335039,47.7762479
9.45833333,NaN,40.4284158,39.6496167,41.2072149,41.6802255,40.1226273,43.2378236,45.8735323,43.537135,48.2099295
9.5,NaN,40.6695426,39.8857671,41.4533181,42.0399826,40.4724317,43.6075336,46.2892072,43.9378808,48.6405337
9.54166667,NaN,40.0468246,39.2581041,40.8355451,41.5401694,39.9627285,43.1176104,45.8323734,43.4662119,48.1985348
9.58333333,NaN,40.4130224,39.6193877,41.206657,42.0332605,40.4459911,43.6205299,46.355203,43.9742989,48.736107
9.625,NaN,40.4971289,39.6986103,41.2956475,42.2479439,40.6509066,43.8449811,46.5861757,44.1906198,48.9817316
9.66666667,NaN,40.2178547,39.4144818,41.0212276,42.1026076,40.4958618,43.7093533,46.4435676,44.0334489,48.8536863
9.70833333,NaN,40.5266523,39.7184543,41.3348503,42.548365,40.931969,44.164761,46.8784783,44.4538843,49.3030723
9.75,NaN,40.4713788,39.6583844,41.2843733,42.6327191,41.0067301,44.258708,46.9384967,44.4995133,49.3774801
9.79166667,NaN,40.167631,39.3498682,40.9853938,42.4708985,40.8353729,44.1064241,46.7390369,44.2857484,49.1923253
9.83333333,NaN,39.9217097,39.0992062,40.7442132,42.3688236,40.7238166,44.0138305,46.586304,44.1187935,49.0538144
9.875,NaN,40.300874,39.473657,41.128091,42.8933619,41.2389279,44.5477959,47.0475488,44.5658978,49.5291999
9.91666667,NaN,40.3074772,39.4755733,41.139381,43.0464657,41.3826581,44.7102734,47.125203,44.6294914,49.6209145
9.95833333,NaN,40.1081739,39.2716095,40.9447383,42.994381,41.3212522,44.6675098,46.986085,44.4763918,49.4957782
10,NaN,39.8223003,38.9811012,40.6634995,42.8560289,41.1736306,44.5384272,46.7497787,44.2261812,49.2733761
""",
"""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,0.529327707,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,0.575070766,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,0.618153816,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,0.672121177,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,0.725532605,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,0.721838829,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,0.741667347,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,0.752868761,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,0.767052338,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,0.77304927,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,0.770774297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,0.744655206,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,0.748089712,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,0.72922046,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,0.699671757,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,0.681610178,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,0.650368004,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,0.656056748,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,0.594882227,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,0.562437781,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,0.60147181,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,0.545578357,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,0.558413426,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,0.563546446,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,0.53196247,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,0.506005978,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,0.479745433,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,0.471584544,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,0.465077012,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,0.432520171,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,0.432875545,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,0.411665073,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,0.365402681,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,0.364791951,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,0.303130268,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,0.258282278,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,0.22969086,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,0.200913265,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,0.162176099,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,0.0855915724,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,0.0645297122,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,0.0213685295,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,-0.0516100752,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,-0.107440295,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,-0.161486852,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,-0.202408534,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,-0.245350048,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,-0.265463554,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,-0.324421596,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,-0.348048229,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,-0.385836767,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,-0.36167178,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,-0.397541988,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,-0.365574602,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,-0.348551181,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,-0.318481715,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,-0.268931524,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,-0.245302646,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,-0.129188902,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,-0.0927583122,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,-0.00370759131,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,0.117128535,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,0.211674034,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,0.309286339,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,0.456805835,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,0.59059663,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,0.68950189,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,0.82204594,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,0.939767229,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,1.04677251,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,1.1368302,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,1.20810367,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,1.28631154,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,1.30276895,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,1.36517377,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,1.3477965,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,1.36591036,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,1.28992331,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,1.27247412,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,1.21337418,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,1.15832861,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,1.08571094,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,1.01304331,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,0.908656877,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,0.831536772,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,0.761239169,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,0.64826351,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,0.560719807,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,0.491868529,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,0.410079547,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,0.304130006,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,0.224538301,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,0.150384777,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,0.107464966,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,0.0048133804,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,-0.03526142,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,-0.0833448539,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,-0.126468848,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,-0.141011161,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,-0.142121335,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,-0.206281511,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,-0.190874987,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,-0.184810829,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,-0.186902674,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,-0.172351975,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,-0.178320389,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,-0.165275642,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,-0.136355796,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,-0.0980148469,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,-0.0544729606,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,-0.0590801837,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,-0.0233322795,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,0.00240854474,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,0.0466079315,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,0.0529502941,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,0.0668192523,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,0.0909757131,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,0.0967199337,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,0.106259916,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,0.110517909,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,0.116608736,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,0.163350956,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,0.136857972,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,0.158235097,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,0.166606337,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,0.18669894,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,0.215142033,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,0.210147545,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,0.256224982,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,0.285741632,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,0.305059347,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,0.343871441,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,0.374906636,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,0.427907675,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,0.470854074,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,0.510558222,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,0.575054342,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,0.613129689,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,0.691592634,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,0.701509469,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,0.758555257,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,0.808623661,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,0.867529241,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,0.88053615,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,0.887932719,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,0.91168304,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,0.907569867,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,0.899022053,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,0.88037002,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543,0.882289543
6.25,NaN,0.862049186,0.854210819,0.869887553,0.867245156,0.851568421,0.88292189,0.872436629,0.848921528,0.895951731
6.29166667,NaN,0.811343346,0.800258221,0.822428471,0.82171113,0.79954088,0.843881381,0.832043029,0.798787653,0.865298404
6.33333333,NaN,0.780674325,0.767097875,0.794250775,0.796165741,0.769012841,0.823318642,0.811536523,0.770807172,0.852265873
6.375,NaN,0.722488788,0.706812054,0.738165522,0.743031884,0.711678415,0.774385353,0.763290618,0.716260415,0.810320821
6.41666667,NaN,0.654433303,0.636906181,0.671960425,0.679932738,0.644878494,0.714986981,0.70488075,0.652299385,0.757462116
6.45833333,NaN,0.582256371,0.563056371,0.601456371,0.612593925,0.574193925,0.650993925,0.641986964,0.584386964,0.699586964
6.5,NaN,0.533045732,0.512307362,0.553784102,0.568080934,0.526604193,0.609557674,0.601631846,0.539416735,0.663846957
6.54166667,NaN,0.442864751,0.420694501,0.465035002,0.482435632,0.438095131,0.526776132,0.519817507,0.453306756,0.586328258
6.58333333,NaN,0.361573389,0.338058287,0.38508849,0.405497343,0.35846714,0.452527546,0.446347116,0.375801812,0.516892421
6.625,NaN,0.29301702,0.268229927,0.317804114,0.341091786,0.2915176,0.390665973,0.38501425,0.31065297,0.459375531
6.66666667,NaN,0.199606925,0.173610002,0.225603848,0.251611668,0.199617822,0.303605514,0.298183863,0.220193094,0.376174632
6.70833333,NaN,0.100429788,0.0732768877,0.127582688,0.156126288,0.101820487,0.210432088,0.204902225,0.123443524,0.286360926
6.75,NaN,0.0477164024,0.0194547677,0.0759780372,0.106850334,0.0503270649,0.163373604,0.157366013,0.0725811086,0.242150917
6.79166667,NaN,-0.0451609816,-0.0744894661,-0.0158324972,0.0171413285,-0.0415156404,0.0757982974,0.0689199914,-0.0190654619,0.156905445
6.83333333,NaN,-0.114704208,-0.145062073,-0.0843463422,-0.0495158468,-0.110231578,0.0111998843,0.00304173698,-0.0880318596,0.0941153336
6.875,NaN,-0.171080389,-0.202433858,-0.139726921,-0.103300044,-0.166006982,-0.040593107,-0.0504493205,-0.144509727,0.0436110856
6.91666667,NaN,-0.243190706,-0.275509122,-0.21087229,-0.17312258,-0.237759411,-0.108485748,-0.120460538,-0.217415786,-0.0235052908
6.95833333,NaN,-0.246710033,-0.279965408,-0.213454657,-0.174666797,-0.241177548,-0.108156046,-0.122665596,-0.222431722,-0.0228994691
7,NaN,-0.309653878,-0.343820528,-0.275487227,-0.235954958,-0.304288259,-0.167621657,-0.185071405,-0.287571356,-0.0825714534
7.04166667,NaN,-0.329862298,-0.364916542,-0.294808054,-0.254832105,-0.324940592,-0.184723617,-0.205502055,-0.310664787,-0.100339324
7.08333333,NaN,-0.350312115,-0.386232026,-0.314392204,-0.274278242,-0.346118064,-0.202438421,-0.226911131,-0.334670863,-0.119151398
7.125,NaN,-0.322240571,-0.359005772,-0.28547537,-0.245531966,-0.319062368,-0.172001565,-0.200505521,-0.310801124,-0.0902099179
7.16666667,NaN,-0.333744232,-0.371335721,-0.296152744,-0.256689344,-0.331872321,-0.181506367,-0.214344547,-0.327119012,-0.101570082
7.20833333,NaN,-0.320780289,-0.359180289,-0.282380289,-0.243705206,-0.320505206,-0.166905206,-0.204341543,-0.319541543,-0.0891415434
7.25,NaN,-0.283827903,-0.323019739,-0.244636067,-0.20705449,-0.285438162,-0.128670818,-0.170925541,-0.288501049,-0.0533500338
7.29166667,NaN,-0.208424866,-0.248392854,-0.168456879,-0.132268907,-0.212204882,-0.0523329331,-0.0995783193,-0.219482281,0.0203256423
7.33333333,NaN,-0.192410242,-0.233139592,-0.151680891,-0.117179598,-0.198638299,-0.0357208967,-0.0880774854,-0.210265537,0.0341105664
7.375,NaN,-0.13437217,-0.175848911,-0.0928954299,-0.0603649645,-0.143318445,0.0225885164,-0.0349447789,-0.159375,0.0894854425
7.41666667,NaN,-0.0622532239,-0.104464123,-0.0200423248,0.0102439416,-0.0741778566,0.0946657397,0.0319480453,-0.0946846519,0.158580743
7.45833333,NaN,0.000521548049,-0.0424109571,0.0434540532,0.0712353313,-0.0146296791,0.157100342,0.0892505963,-0.0395469192,0.218048112
7.5,NaN,0.10301112,0.0593689387,0.146653302,0.171683129,0.084398766,0.258967492,0.186099741,0.0551731971,0.317026286
7.54166667,NaN,0.154662448,0.110321948,0.199002949,0.22105087,0.132369868,0.309731871,0.232022927,0.0990014249,0.365044429
7.58333333,NaN,0.226602295,0.181574304,0.271630286,0.290483456,0.200427474,0.380539439,0.298229342,0.163145368,0.433313316
7.625,NaN,0.315594366,0.269889224,0.361299508,0.376764224,0.285353941,0.468174508,0.381566378,0.244450952,0.518681804
7.66666667,NaN,0.361912989,0.315540584,0.408285395,0.420188533,0.327443722,0.512933344,0.422392614,0.283275397,0.561509831
7.70833333,NaN,0.446603307,0.399573104,0.49363351,0.501823872,0.407763466,0.595884278,0.501837314,0.360746704,0.642927923
7.75,NaN,0.519190172,0.471511246,0.566869098,0.571218659,0.475860807,0.666576512,0.569508617,0.426471839,0.712545396
7.79166667,NaN,0.621252392,0.572933451,0.669571332,0.669976383,0.573338502,0.766614263,0.667067096,0.522110275,0.812023917
7.83333333,NaN,0.671230222,0.622279635,0.72018081,0.716562986,0.618661811,0.81446416,0.713032559,0.566180797,0.859884321
7.875,NaN,0.675573946,0.625999759,0.725148133,0.71745533,0.618306956,0.816603704,0.713931965,0.565209405,0.862654526
7.91666667,NaN,0.742764098,0.692574059,0.792954137,0.781161305,0.680781228,0.881541383,0.778319002,0.627748885,0.928889118
7.95833333,NaN,0.783849825,0.733051399,0.83464825,0.818758063,0.717161212,0.920354913,0.817311828,0.664916552,0.969707103
8,NaN,0.81191406,0.760514449,0.863313671,0.843357064,0.740557843,0.946156286,0.844057662,0.689858829,0.998256494
8.04166667,NaN,0.818659697,0.766665851,0.870653543,0.846690126,0.742702435,0.950677818,0.850318407,0.69433687,1.00629994
8.08333333,NaN,0.849819874,0.797238509,0.90240124,0.874519571,0.76935684,0.979682302,0.881880434,0.724136338,1.03962453
8.125,NaN,0.876233005,0.823070613,0.929395398,0.897713122,0.791388336,1.00403791,0.909629146,0.750141967,1.06911632
8.16666667,NaN,0.863054386,0.809317248,0.916791524,0.881455375,0.773981099,0.988929651,0.898760178,0.737548764,1.05997159
8.20833333,NaN,0.849531816,0.795226015,0.903837617,0.865023286,0.756411685,0.973634888,0.88855467,0.725637267,1.05147207
8.25,NaN,0.851803856,0.796935286,0.906672427,0.864584285,0.754847145,0.974321426,0.895177215,0.730571504,1.05978293
8.29166667,NaN,0.839452856,0.78402723,0.894878482,0.849749171,0.73889792,0.960600423,0.888228653,0.721951776,1.05450553
8.33333333,NaN,0.837456125,0.781478987,0.893433263,0.845523149,0.733568872,0.957477425,0.892697067,0.724765653,1.06062848
8.375,NaN,0.778265461,0.721742191,0.83478873,0.784385219,0.67133868,0.897431758,0.841037191,0.671467383,1.010607
8.41666667,NaN,0.812311731,0.755247557,0.869375905,0.816792633,0.702664284,0.930920982,0.883674943,0.71248242,1.05486747
8.45833333,NaN,0.754867941,0.697267941,0.812467941,0.758043828,0.642843828,0.873243828,0.835870505,0.663070505,1.0086705
8.5,NaN,0.743668986,0.685538099,0.801799872,0.745898056,0.629636283,0.86215983,0.835338153,0.660945492,1.00973081
8.54166667,NaN,0.726067595,0.667410627,0.784724564,0.727731209,0.610417272,0.845045147,0.829402346,0.653431439,1.00537325
8.58333333,NaN,0.70574626,0.646567886,0.764924634,0.707247624,0.588890875,0.825604373,0.821709852,0.644174729,0.999244975
8.625,NaN,0.721049385,0.661354159,0.780744611,0.72281213,0.603421678,0.842202582,0.850562168,0.671476491,1.02964785
8.66666667,NaN,0.659411315,0.599203675,0.719618956,0.661877964,0.541462682,0.782293245,0.803343869,0.622720947,0.983966791
8.70833333,NaN,0.658456907,0.597741175,0.719172638,0.662087245,0.540655783,0.783518708,0.81762356,0.635476367,0.999770753
8.75,NaN,0.640904591,0.579684986,0.702124196,0.646173948,0.523734739,0.768613158,0.81605737,0.632398556,0.999716185
8.79166667,NaN,0.637180551,0.575461187,0.698899916,0.644577988,0.521139259,0.768016718,0.829003615,0.643845521,1.01416171
8.83333333,NaN,0.614173265,0.551958154,0.676388376,0.624199689,0.499769468,0.748629911,0.823277863,0.636632531,1.0099232
8.875,NaN,0.632431756,0.569724818,0.695138693,0.645597966,0.520184091,0.771011841,0.859351759,0.671230947,1.04747257
8.91666667,NaN,0.587755061,0.524560125,0.650949998,0.604579726,0.478189853,0.730969599,0.832943094,0.643358284,1.0225279
8.95833333,NaN,0.611939223,0.548260027,0.675618419,0.632946812,0.50558842,0.760305204,0.875763435,0.684725847,1.06680102
9,NaN,0.586247063,0.522087262,0.650406863,0.611965727,0.483646126,0.740285328,0.868988561,0.67650916,1.06146796
9.04166667,NaN,0.570363569,0.505726737,0.6350004,0.601322987,0.472049324,0.730596651,0.872214535,0.67830404,1.06612503
9.08333333,NaN,0.569738967,0.504628599,0.634849335,0.606468171,0.476247436,0.736688907,0.890801471,0.695470367,1.08613257
9.125,NaN,0.533515528,0.467935043,0.599096013,0.576540702,0.445379732,0.707701672,0.873801049,0.677059594,1.0705425
9.16666667,NaN,0.530442462,0.464395206,0.596489717,0.580284739,0.448190227,0.71237925,0.889872122,0.691730355,1.08801389
9.20833333,NaN,0.524324952,0.457814201,0.590835703,0.581498214,0.448476712,0.714519716,0.902730459,0.703198206,1.10226271
9.25,NaN,0.479763357,0.412792319,0.546734396,0.544772041,0.410829964,0.678714118,0.87688864,0.675975524,1.07780176
9.29166667,NaN,0.445677219,0.378249035,0.513105403,0.519014151,0.384157783,0.653870519,0.861180759,0.658896207,1.06346531
9.33333333,NaN,0.408801331,0.34091908,0.476683582,0.490945585,0.355181083,0.626710086,0.842259151,0.638612398,1.0459059
9.375,NaN,0.380713316,0.312380016,0.449046617,0.472128116,0.335461515,0.608794718,0.831622618,0.626622715,1.03662252
9.41666667,NaN,0.337950943,0.26916955,0.406732336,0.439081612,0.301518827,0.576644398,0.805734343,0.599390165,1.01207852
9.45833333,NaN,0.270939464,0.20171288,0.340166049,0.382211436,0.243758267,0.520664605,0.754949817,0.547270063,0.96262957
9.5,NaN,0.237462481,0.16779355,0.307131413,0.359279373,0.21994151,0.498617236,0.736988226,0.527981432,0.94599502
9.54166667,NaN,0.184764974,0.114656487,0.254873462,0.31750674,0.177289765,0.457723715,0.699035976,0.488710514,0.909361438
9.58333333,NaN,0.129515261,0.058969956,0.200060565,0.273536428,0.132445818,0.414627037,0.657709091,0.446073178,0.869345005
9.625,NaN,0.0590768228,-0.0119026108,0.130056256,0.21470482,0.0727459523,0.356663687,0.600325427,0.387387127,0.813263728
9.66666667,NaN,-0.00286255247,-0.074273476,0.0685483711,0.164671031,0.0218491841,0.307492878,0.550534145,0.336301375,0.764766916
9.70833333,NaN,-0.051856467,-0.123696289,0.0199833548,0.127851325,-0.015828319,0.271530968,0.512750291,0.297230825,0.728269756
9.75,NaN,-0.114031259,-0.186297434,-0.0417650847,0.0780878738,-0.0664444755,0.222620223,0.460823661,0.244025137,0.677622185
9.79166667,NaN,-0.142093742,-0.214783768,-0.0694037147,0.0626411473,-0.0827389063,0.208021201,0.442031219,0.223961139,0.6601013
9.83333333,NaN,-0.182531709,-0.255643131,-0.109420287,0.0349895246,-0.111233319,0.181212368,0.409876671,0.190542405,0.629210936
9.875,NaN,-0.25579632,-0.329326722,-0.182265918,-0.0253529521,-0.172413756,0.121707852,0.343908109,0.123316904,0.564499315
9.91666667,NaN,-0.27882588,-0.352772888,-0.204878872,-0.035360228,-0.183254244,0.112533788,0.327194192,0.105353168,0.549035216
9.95833333,NaN,-0.29679539,-0.37115667,-0.222434109,-0.040243641,-0.188966201,0.108478919,0.314574488,0.0914906468,0.537658328
10,NaN,-0.322921948,-0.397695206,-0.248148691,-0.0532571859,-0.2028037,0.0962893286,0.292853904,0.0685341324,0.517173676
""",
"""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,2.26524974,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,2.28188205,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,2.25739002,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,2.29615893,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,2.23057491,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,2.28962796,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,2.30695616,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,2.35701188,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,2.36538089,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,2.32374813,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,2.32356386,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,2.33434161,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,2.30142958,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,2.33946414,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,2.33881664,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,2.30699472,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,2.31775252,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,2.29119621,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,2.36107735,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,2.39624486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,2.31508572,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,2.34284616,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,2.33133693,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,2.20815163,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,2.29957995,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,2.30225087,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,2.20407353,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,2.20321972,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,2.24037096,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,2.18608498,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,2.19718279,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,2.24680857,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,2.18614403,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,2.20808591,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,2.14660328,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,2.15406795,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,2.09519011,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,2.06195488,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,2.18823473,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,2.10257619,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,2.09420998,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,2.1555431,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,2.09408409,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,2.17173359,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,2.16740866,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,2.21576888,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,2.13289501,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,2.13399781,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,2.15886707,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,2.24230649,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,2.15732213,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,2.22004671,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,2.14999259,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,2.23870102,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,2.26657361,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,2.26831759,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,2.16247568,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,2.26747772,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,2.36142195,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,2.28862363,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,2.35483096,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,2.28396326,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,2.30083355,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,2.75147968,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,3.36454607,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,4.01224752,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,4.61984137,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,5.0411388,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,5.24959641,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,5.52569392,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,5.46415074,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,5.35740939,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,5.13772347,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,4.81324324,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,4.29423566,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,3.80353581,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,3.18780938,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,2.60402677,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,1.90984064,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,1.30473616,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,0.788985177,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,0.350484369,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,-0.0115781789,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,-0.263790319,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,-0.467556307,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,-0.497683322,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,-0.510864661,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,-0.313179469,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,0.0437363665,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,0.397092739,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,0.802095594,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,1.31361226,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,1.86687312,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,2.385238,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,2.87675944,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,3.402024,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,3.79022714,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,4.13435308,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,4.37143719,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,4.48606653,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,4.49237105,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,4.44510642,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,4.35001507,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,4.03066666,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,3.79438698,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,3.44485198,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,2.94133836,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,2.47873748,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,2.07815571,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,1.62023825,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,1.29070236,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,0.946331912,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,0.688228877,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,0.452898568,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,0.357667248,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,0.288258629,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,0.348817153,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,0.397196246,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,0.681515873,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,1.0031986,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,1.3110135,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,1.73287231,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,2.10865141,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,2.44361568,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,2.86437879,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,3.18041485,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,3.51029148,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,3.7275951,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,3.96142744,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,3.98108406,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,4.09036486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,3.97536618,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,3.88993981,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,3.76835618,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,3.4686591,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,3.19772603,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,2.85040611,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,2.4832738,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,2.14188639,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,1.81536739,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,1.44921127,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,1.28926345,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,0.874306474,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,0.735024167,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,0.628873216,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,0.545796852,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,0.654608283,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,0.766670217,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,0.872033697,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957,1.16912957
6.25,NaN,1.3522013,1.33129899,1.37310362,1.36605722,1.3242526,1.40786185,1.37990115,1.31719421,1.44260809
6.29166667,NaN,1.65275227,1.62319194,1.6823126,1.68039969,1.62127903,1.73952036,1.70795142,1.61927042,1.79663242
6.33333333,NaN,1.96647843,1.93027457,2.0026823,2.00778888,1.93538114,2.08019661,2.04877763,1.94016603,2.15738923
6.375,NaN,2.3013693,2.25956467,2.34317392,2.35615089,2.27254164,2.43976014,2.41017418,2.2847603,2.53558805
6.41666667,NaN,2.6442822,2.59754321,2.69102119,2.7122807,2.61880271,2.80575868,2.77880873,2.63859175,2.9190257
6.45833333,NaN,2.90798307,2.85678307,2.95918307,2.98888321,2.88648321,3.09128321,3.06726465,2.91366465,3.22086465
6.5,NaN,3.22138348,3.16608116,3.2766858,3.31481069,3.20420604,3.42541533,3.40427978,3.23837282,3.57018675
6.54166667,NaN,3.47822573,3.41910507,3.5373464,3.58374808,3.46550675,3.70198942,3.68343308,3.50607108,3.86079508
6.58333333,NaN,3.58768907,3.52498213,3.650396,3.70481961,3.57940574,3.83023349,3.81375234,3.62563153,4.00187315
6.625,NaN,3.80159684,3.73549792,3.86769576,3.92979621,3.79759838,4.06199405,4.04692279,3.84862604,4.24521953
6.66666667,NaN,3.87990399,3.81057886,3.94922912,4.0185833,3.87993305,4.15723356,4.14277582,3.93480044,4.35075121
6.70833333,NaN,3.86774905,3.79534131,3.94015678,4.01627305,3.87145758,4.16108852,4.14634221,3.92911901,4.36356542
6.75,NaN,3.90612397,3.83075961,3.98148833,4.06381446,3.91308574,4.21454317,4.19852293,3.97242985,4.42461601
6.79166667,NaN,3.81636189,3.7381526,3.89457118,3.98250138,3.8260828,4.13891997,4.12057782,3.88594994,4.35520569
6.83333333,NaN,3.71709727,3.63614296,3.79805158,3.8909329,3.72902428,4.05284152,4.03108646,3.78822353,4.27394938
6.875,NaN,3.61038456,3.52677531,3.69399381,3.79113215,3.62391365,3.95835065,3.93206741,3.68123966,4.18289516
6.91666667,NaN,3.36923099,3.28304855,3.45541343,3.55607933,3.38371444,3.72844421,3.69651144,3.43796411,3.95505876
6.95833333,NaN,3.19401578,3.10533478,3.28269678,3.38613108,3.20876907,3.56349308,3.52480095,3.25875794,3.79084395
7,NaN,2.98338911,2.89227804,3.07450018,3.17991956,2.99769743,3.3621417,3.31560904,3.04227583,3.58894224
7.04166667,NaN,2.79844629,2.70496831,2.89192427,2.99852681,2.81157084,3.18548277,3.1300736,2.84963966,3.41050755
7.08333333,NaN,2.51367078,2.41788435,2.60945721,2.71642777,2.52485492,2.90800063,2.84274007,2.55538078,3.13009936
7.125,NaN,2.39618107,2.29814053,2.49422161,2.60073735,2.40465628,2.79681842,2.72080787,2.42668626,3.01492948
7.16666667,NaN,2.26045268,2.16020871,2.36069664,2.46593238,2.26544444,2.66642032,2.57885184,2.27811993,2.87958374
7.20833333,NaN,2.13844333,2.03604333,2.24084333,2.34397688,2.13917688,2.54877688,2.44894665,2.14174665,2.75614665
7.25,NaN,2.11312892,2.00861736,2.21764049,2.31785802,2.1088349,2.52688115,2.41420189,2.1006672,2.72773657
7.29166667,NaN,2.02727608,1.92069478,2.13385738,2.23035864,2.01719604,2.44352124,2.31753354,1.99778964,2.63727744
7.33333333,NaN,2.02455563,1.91594402,2.13316723,2.22517068,2.00794747,2.44239388,2.30277631,1.97694151,2.62861111
7.375,NaN,2.11460036,2.00399572,2.225205,2.31195291,2.09074363,2.53316219,2.37974007,2.04792615,2.71155399
7.41666667,NaN,2.20352252,2.09096012,2.31608491,2.39684829,2.1717235,2.62197309,2.4547259,2.11703871,2.79241309
7.45833333,NaN,2.4220891,2.30760242,2.53657578,2.61065919,2.38168583,2.83963255,2.6586999,2.31523986,3.00215994
7.5,NaN,2.46187695,2.3454978,2.5782561,2.6450023,2.412244,2.8777606,2.6834466,2.33430915,3.03258406
7.54166667,NaN,2.63728165,2.51904031,2.75552298,2.81431744,2.57783476,3.05080011,2.84357625,2.48885225,3.19830026
7.58333333,NaN,2.77742042,2.65734578,2.89749507,2.94777019,2.7076209,3.18791947,2.96842588,2.60820195,3.32864981
7.625,NaN,3.0884343,2.96655392,3.21031468,3.25155392,3.00779317,3.49531468,3.26435967,2.89871853,3.6300008
7.66666667,NaN,3.20520133,3.08154158,3.32886108,3.36060278,3.11328328,3.60792227,3.36648033,2.99550108,3.73745957
7.70833333,NaN,3.38830762,3.26289374,3.51372149,3.53556246,3.28473471,3.78639021,3.5355983,3.15935668,3.91183992
7.75,NaN,3.55584142,3.42869761,3.68298522,3.69458405,3.44029644,3.94887166,3.69002394,3.30859253,4.07145535
7.79166667,NaN,3.60227494,3.47342443,3.73112544,3.73220558,3.47450456,3.98990659,3.72444748,3.33789596,4.110999
7.83333333,NaN,3.769013,3.6384781,3.8995479,3.88990037,3.62883057,4.15097017,3.8804859,3.4888812,4.2720906
7.875,NaN,3.74140675,3.60920892,3.87360458,3.85309044,3.58869478,4.1174861,3.8436948,3.4471013,4.24028829
7.91666667,NaN,3.71177104,3.57793094,3.84561114,3.81416359,3.54648339,4.0818438,3.80658412,3.40506381,4.20810443
7.95833333,NaN,3.71287851,3.57741604,3.84834097,3.80596714,3.53504221,4.07689208,3.80211051,3.39572311,4.20849792
8,NaN,3.69440276,3.55733713,3.83146839,3.77825077,3.50411952,4.05238203,3.78011903,3.36892215,4.19131592
8.04166667,NaN,3.51472613,3.37607587,3.65337639,3.58947394,3.31217343,3.86677445,3.59914936,3.18319859,4.01510012
8.08333333,NaN,3.40631949,3.26610252,3.54653646,3.47218535,3.1917514,3.7526193,3.49181432,3.07116339,3.91246524
8.125,NaN,3.18744573,3.04567935,3.32921211,3.24472604,2.96119328,3.52825881,3.27650211,2.85120297,3.70180125
8.16666667,NaN,3.03619645,2.89289742,3.17949549,3.08526576,2.79866769,3.37186383,3.1314119,2.70151479,3.561309
8.20833333,NaN,2.83360768,2.68879221,2.97842315,2.87491827,2.58528733,3.1645492,2.93766862,2.50322222,3.37211503
8.25,NaN,2.60633021,2.46001402,2.7526464,2.64041135,2.34777898,2.93304373,2.7219925,2.28304394,3.16094106
8.29166667,NaN,2.3919851,2.24418343,2.53978677,2.41944194,2.1238386,2.71504528,2.52205389,2.07864889,2.9654589
8.33333333,NaN,2.1412505,1.99197813,2.29052287,2.16276256,1.86421782,2.4613073,2.28855968,1.84074257,2.73637678
8.375,NaN,2.10448129,1.95375257,2.25521001,2.12080065,1.81934321,2.42225808,2.27187257,1.81968642,2.72405873
8.41666667,NaN,1.90131338,1.74914225,2.05348451,1.91326245,1.60892019,2.21760471,2.09161528,1.63510188,2.54812867
8.45833333,NaN,1.78086126,1.62726126,1.93446126,1.78933029,1.48213029,2.09653029,1.99686809,1.53606809,2.45766809
8.5,NaN,1.71833223,1.56331653,1.87334793,1.72427642,1.41424502,2.03430781,1.96278334,1.49773625,2.42783043
8.54166667,NaN,1.68405368,1.5276351,1.84047227,1.68848999,1.37565282,2.00132716,1.95961302,1.49035727,2.42886877
8.58333333,NaN,1.64889957,1.49109057,1.80670857,1.65290321,1.33728521,1.9685212,1.95813581,1.48470882,2.43156281
8.625,NaN,1.74274474,1.58355747,1.90193201,1.74744539,1.42907085,2.06581993,2.08811216,1.61055035,2.56567397
8.66666667,NaN,1.75356564,1.59301193,1.91411935,1.76014337,1.43903595,2.08125079,2.13738578,1.65572466,2.61904691
8.70833333,NaN,1.8163248,1.65441618,1.97823341,1.8260057,1.50218847,2.14982293,2.24076921,1.75504336,2.72649505
8.75,NaN,2.00457817,1.84132589,2.16783045,2.01862979,1.69212523,2.34513435,2.47165225,1.98189541,2.96140909
8.79166667,NaN,2.1707545,2.00616953,2.33533948,2.190481,1.86131106,2.51965095,2.68228268,2.18852776,3.17603759
8.83333333,NaN,2.37759119,2.21168423,2.54349815,2.40432832,2.0725144,2.73614225,2.93520345,2.43748257,3.43292434
8.875,NaN,2.49037775,2.32315925,2.65759625,2.52548764,2.19105064,2.85992464,3.09549775,2.59384226,3.59715325
8.91666667,NaN,2.73285366,2.56433383,2.90137349,2.77771943,2.44067977,3.11475909,3.38668841,2.88112892,3.8922479
8.95833333,NaN,2.87206655,2.70225536,3.04187774,2.92808678,2.5884644,3.26770916,3.57559778,3.06616421,4.08503135
9,NaN,2.97832502,2.80723222,3.14941782,3.04690812,2.70472252,3.38909373,3.73230235,3.21902394,4.24558075
9.04166667,NaN,3.06087535,2.88851047,3.23324024,3.1434338,2.79870404,3.48816357,3.86581126,3.34871661,4.38290592
9.08333333,NaN,3.25889037,3.08526273,3.43251802,3.35683492,3.00957962,3.70409021,4.11505705,3.59417411,4.63593999
9.125,NaN,3.24500827,3.07012698,3.41988956,3.35974207,3.00997948,3.70950465,4.15243633,3.62779245,4.67708021
9.16666667,NaN,3.32634151,3.15021549,3.50246753,3.45925425,3.10700222,3.81150628,4.28482061,3.75644256,4.81319865
9.20833333,NaN,3.2857842,3.1084222,3.46314621,3.43824623,3.08352223,3.79297024,4.29486555,3.76277955,4.82695156
9.25,NaN,3.26995209,3.09136266,3.44854153,3.44330858,3.08612971,3.80048746,4.32895285,3.79318454,4.86472115
9.29166667,NaN,3.20174611,3.02193762,3.3815546,3.39731126,3.03769428,3.75692824,4.30975555,3.77033007,4.84918102
9.33333333,NaN,3.08240573,2.9013864,3.26342507,3.30145708,2.93941841,3.66349575,4.23829325,3.69523525,4.78135126
9.375,NaN,3.04371186,2.86148972,3.22593399,3.28748466,2.92304039,3.65192893,4.24613666,3.69947025,4.79280307
9.41666667,NaN,2.85452881,2.67111176,3.03794586,3.12421059,2.7573765,3.49104469,4.10195121,3.55170007,4.65220235
9.45833333,NaN,2.8555307,2.67092647,3.04013492,3.15225596,2.78304751,3.52146441,4.14622497,3.5924123,4.70003765
9.5,NaN,2.56716278,2.38137897,2.7529466,2.89200783,2.52044019,3.26357546,3.89923144,3.34187999,4.45658289
9.54166667,NaN,2.46598362,2.27902765,2.65293958,2.81996166,2.44604972,3.19387359,3.83737295,3.27650505,4.39824085
9.58333333,NaN,2.32579551,2.1376747,2.51391632,2.70985195,2.33361033,3.08609358,3.73431239,3.16994995,4.29867483
9.625,NaN,2.13573131,1.94645282,2.3250098,2.5507393,2.17218232,2.92929628,3.57906092,3.01122545,4.14689639
9.66666667,NaN,2.09910654,1.90867741,2.28953567,2.54586277,2.16500451,2.92672102,3.57483107,3.00354368,4.14611846
9.70833333,NaN,1.96201683,1.77044397,2.15358968,2.4412376,2.05809189,2.82438332,3.46763485,2.89291627,4.04235342
9.75,NaN,1.87835379,1.68564399,2.07106359,2.39067148,2.00525188,2.77609108,3.41130025,2.83317085,3.98942964
9.79166667,NaN,1.82451769,1.63067762,2.01835776,2.37047739,1.98279725,2.75815753,3.38218425,2.80066403,3.96370446
9.83333333,NaN,1.78499831,1.59003452,1.9799621,2.36505494,1.97512735,2.75498252,3.36475399,2.77986262,3.94964537
9.875,NaN,1.80904441,1.61296334,2.00512548,2.42356006,2.03139791,2.8157222,3.40825622,2.82001301,3.99649944
9.91666667,NaN,1.81639804,1.61920602,2.01359006,2.46563978,2.07125574,2.86002382,3.43245157,2.8408755,4.02402763
9.95833333,NaN,1.95073999,1.75244325,2.14903674,2.63487799,2.2382845,3.03147148,3.58105967,2.98616942,4.17594991
10,NaN,1.97115024,1.77175489,2.1705456,2.69025628,2.29146557,3.08904698,3.61321919,3.01503313,4.21140524
""",
"""Time,Observed,M1_fit,M1_lo,M1_hi,M2_fit,M2_lo,M2_hi,M3_fit,M3_lo,M3_hi
0,0.651192098,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0416666667,0.620399987,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.0833333333,0.632462933,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.125,0.700986725,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.166666667,0.702411015,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.208333333,0.703914332,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.25,0.719333728,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.291666667,0.75609221,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.333333333,0.702752902,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.375,0.724004533,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.416666667,0.757662269,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.458333333,0.703184142,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.5,0.754211484,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.541666667,0.721876999,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.583333333,0.749850682,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.625,0.728743543,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.666666667,0.70342186,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.708333333,0.672387234,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.75,0.695160369,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.791666667,0.685406184,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.833333333,0.678671846,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.875,0.634582956,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.916666667,0.619278002,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
0.958333333,0.614248969,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1,0.588712535,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.04166667,0.606579689,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.08333333,0.604834358,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.125,0.569887863,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.16666667,0.570930422,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.20833333,0.592191491,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.25,0.539458864,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.29166667,0.577001445,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.33333333,0.537997274,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.375,0.512056912,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.41666667,0.593867862,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.45833333,0.575848359,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.5,0.585179554,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.54166667,0.572503008,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.58333333,0.57844268,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.625,0.555625236,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.66666667,0.537005202,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.70833333,0.621657884,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.75,0.593313352,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.79166667,0.633384589,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.83333333,0.630321953,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.875,0.668516588,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.91666667,0.649943782,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
1.95833333,0.684496846,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2,0.669239487,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.04166667,0.66571823,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.08333333,0.68477418,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.125,0.624445863,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.16666667,0.660218165,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.20833333,0.671613552,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.25,0.688090486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.29166667,0.640329342,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.33333333,0.648373119,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.375,0.645829245,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.41666667,0.624099064,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.45833333,0.616917297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,0.622243921,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.54166667,0.659655825,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.58333333,0.585292651,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.625,0.663369138,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.66666667,0.717808826,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.70833333,0.80715818,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.75,0.995072215,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.79166667,1.24865773,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.83333333,1.5254379,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.875,1.89920947,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.91666667,2.26052484,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.95833333,2.465633,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3,2.60080882,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.04166667,2.52780435,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.08333333,2.26793483,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.125,1.91812297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.16666667,1.60843267,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.20833333,1.2748962,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.25,1.02650404,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.29166667,0.876017941,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,0.739671661,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.375,0.734010252,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.41666667,0.682088658,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45833333,0.697789962,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.5,0.685766552,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.54166667,0.677129551,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.58333333,0.652242267,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.625,0.64192496,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.66666667,0.647115457,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.70833333,0.665439215,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.75,0.647927329,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.79166667,0.610179934,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.83333333,0.588275105,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.875,0.596044234,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.91666667,0.596932013,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.95833333,0.528781788,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4,0.551332698,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04166667,0.549656288,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.08333333,0.543086084,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.125,0.543393226,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,0.522065114,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.20833333,0.544607576,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.25,0.516401433,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.29166667,0.570596499,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.33333333,0.542073241,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.375,0.552428149,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.41666667,0.578621788,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.45833333,0.562511451,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.5,0.5849374,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.54166667,0.610973528,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.58333333,0.567902841,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.625,0.646404991,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.66666667,0.613589154,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.70833333,0.644068327,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.75,0.647736621,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.79166667,0.6757373,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.83333333,0.699425653,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.875,0.725675807,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.91666667,0.734571322,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.95833333,0.733262719,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,0.754614994,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.04166667,0.762274553,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.08333333,0.762578242,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.125,0.741194489,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.16666667,0.749174115,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.20833333,0.74714147,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.25,0.73917518,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.29166667,0.725640989,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.33333333,0.727490057,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.375,0.700203741,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.41666667,0.712969256,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.45833333,0.666039317,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5,0.677334234,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.54166667,0.612959226,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.58333333,0.588912651,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.625,0.567846459,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.66666667,0.603480644,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.70833333,0.548955298,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.75,0.531878692,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.79166667,0.502111889,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,0.547679445,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.875,0.55308702,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.91666667,0.533232712,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95833333,0.499453695,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6,0.527906752,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.04166667,0.566424828,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.08333333,0.513091156,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.125,0.537129494,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.16666667,0.539548163,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.20833333,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938,0.533270938
6.25,NaN,0.568664061,0.557233109,0.580095013,0.576241517,0.553379613,0.599103422,0.583812416,0.54951956,0.618105272
6.29166667,NaN,0.561682679,0.545516871,0.577848486,0.576802364,0.544470749,0.609133979,0.591869716,0.543372293,0.640367139
6.33333333,NaN,0.603853908,0.584054918,0.623652898,0.626445557,0.586847577,0.666043537,0.64886128,0.58946431,0.70825825
6.375,NaN,0.610105272,0.587243368,0.632967177,0.640063954,0.594340145,0.685787762,0.669607941,0.601022228,0.738193654
6.41666667,NaN,0.651719443,0.626159057,0.677279829,0.688906119,0.637785347,0.740026891,0.725288637,0.648607479,0.801969795
6.45833333,NaN,0.667999901,0.639999901,0.695999901,0.712242166,0.656242166,0.768242166,0.755107016,0.671107016,0.839107016
6.5,NaN,0.696130021,0.665886564,0.726373477,0.747223023,0.68673611,0.807709937,0.796151437,0.705421067,0.886881807
6.54166667,NaN,0.765094466,0.732762851,0.797426081,0.822802,0.75813877,0.88746523,0.877317235,0.780322389,0.97431208
6.58333333,NaN,0.75625353,0.721960673,0.790546386,0.820309296,0.751723583,0.888895009,0.879881882,0.777003313,0.982760451
6.625,NaN,0.754168798,0.718020953,0.790316642,0.824277831,0.751982142,0.896573521,0.888331425,0.779887891,0.996774958
6.66666667,NaN,0.781205401,0.743293221,0.81911758,0.857045651,0.781221293,0.93287001,0.924963435,0.811226897,1.03869997
6.70833333,NaN,0.806260192,0.766662212,0.845858172,0.887484254,0.808288294,0.966680213,0.958615829,0.839821889,1.07740977
6.75,NaN,0.809721449,0.768506565,0.850936333,0.895958433,0.813528665,0.978388202,0.969627131,0.845982479,1.09327178
6.79166667,NaN,0.803340294,0.760569587,0.846111,0.894197829,0.808656416,0.979739242,0.969708379,0.84139626,1.0980205
6.83333333,NaN,0.832087436,0.787815549,0.876359323,0.927153795,0.838610021,1.01569757,1.00380027,0.87098461,1.13661593
6.875,NaN,0.847327983,0.801604174,0.893051791,0.946174319,0.854726702,1.03762194,1.02324829,0.886076866,1.16041972
6.91666667,NaN,0.893458011,0.846326988,0.940589034,0.995640696,0.90137865,1.08990274,1.07243951,0.931046437,1.21383258
6.95833333,NaN,0.896026775,0.847529353,0.944524198,1.00108983,0.904094981,1.09808467,1.07692491,0.931432645,1.22241718
7,NaN,0.926862006,0.877035641,0.976688371,1.0343396,0.934686866,1.13399233,1.10854478,0.959065683,1.25802387
7.04166667,NaN,0.986729842,0.93560907,1.03785061,1.09614887,0.99390733,1.19839042,1.16808853,1.01472621,1.32145085
7.08333333,NaN,1.09218007,1.03979687,1.14456327,1.2030628,1.09829639,1.30782921,1.27213984,1.11499023,1.42928945
7.125,NaN,1.22729466,1.17367874,1.28091058,1.33916138,1.23192954,1.44639321,1.40482494,1.24397719,1.5656727
7.16666667,NaN,1.3789683,1.32414738,1.43378922,1.49134001,1.38169817,1.60098185,1.55309284,1.38863008,1.7175556
7.20833333,NaN,1.55026442,1.49426442,1.60626442,1.66266558,1.55066558,1.77466558,1.72007092,1.55207092,1.88807092
7.25,NaN,1.76991069,1.71275592,1.82706545,1.88187191,1.76756239,1.99618143,1.93455996,1.76309568,2.10602424
7.29166667,NaN,1.91296827,1.85468162,1.97125491,2.02402904,1.90745574,2.14060234,2.07170281,1.89684287,2.24656276
7.33333333,NaN,2.06728416,2.00788719,2.12668113,2.17699552,2.05820158,2.29578945,2.2194361,2.04124519,2.397627
7.375,NaN,2.13474442,2.07425751,2.19523134,2.2426716,2.12169777,2.36364543,2.2797427,2.09828196,2.46120344
7.41666667,NaN,2.13940856,2.077851,2.20096612,2.24513359,2.12201847,2.36824871,2.27678541,2.09211273,2.46145809
7.45833333,NaN,2.05353086,1.99092095,2.11614076,2.15665512,2.03143532,2.28187493,2.18292739,1.99509768,2.3707571
7.5,NaN,1.93312674,1.86948189,1.99677158,2.03327342,1.90598372,2.16056311,2.05429764,1.8633631,2.24523219
7.54166667,NaN,1.77230453,1.7076413,1.83696776,1.86912097,1.73979451,1.99844743,1.88512189,1.6911322,2.07911158
7.58333333,NaN,1.58649224,1.52082642,1.65215806,1.67965227,1.54832062,1.81098391,1.69094835,1.49395089,1.88794581
7.625,NaN,1.42497293,1.3583196,1.49162626,1.51417897,1.38087231,1.64748563,1.52118211,1.32122212,1.72114211
7.66666667,NaN,1.30574878,1.23812236,1.37337521,1.39073395,1.2554811,1.5259868,1.39394823,1.19106896,1.59682751
7.70833333,NaN,1.10868288,1.04009717,1.1772686,1.18921287,1.05204145,1.3263843,1.18923248,0.983475337,1.39498961
7.75,NaN,1.09657277,1.027041,1.16610453,1.17244764,1.03338411,1.31151118,1.16995383,0.961358531,1.37854914
7.79166667,NaN,0.982733917,0.912268796,1.05319904,1.05378974,0.912859495,1.19471998,1.04954703,0.838151664,1.26094239
7.83333333,NaN,0.906531647,0.835145374,0.97791792,0.972641927,0.829869381,1.11541447,0.967493389,0.753334569,1.18165221
7.875,NaN,0.888424029,0.81612834,0.960719718,0.949501048,0.804909669,1.09409243,0.944362807,0.72747574,1.16124987
7.91666667,NaN,0.873334232,0.800140425,0.946528038,0.929330159,0.782942546,1.07571777,0.925185133,0.705603713,1.14476655
7.95833333,NaN,0.880329806,0.806248769,0.954410842,0.931237653,0.783075579,1.07939973,0.92912856,0.70688545,1.15137167
8,NaN,0.889382278,0.814424512,0.964340044,0.935236659,0.785321127,1.08515219,0.936258363,0.711385066,1.16113166
8.04166667,NaN,0.863815811,0.787991453,0.93964017,0.90469352,0.753044804,1.05634224,0.909984764,0.682511689,1.13745784
8.08333333,NaN,0.832775038,0.75609388,0.909456196,0.868795429,0.715433112,1.02215774,0.879530021,0.649486547,1.1095735
8.125,NaN,0.871694267,0.794165778,0.949222757,0.903019437,0.747962458,1.05807642,0.920396972,0.687811504,1.15298244
8.16666667,NaN,0.905332682,0.826966023,0.983699342,0.932167459,0.77543414,1.08890078,0.95740363,0.722303651,1.19250361
8.20833333,NaN,0.896429792,0.817233832,0.975625751,0.919021519,0.7606296,1.07741344,0.95333812,0.715750242,1.190926
8.25,NaN,0.867948629,0.787931964,0.947965294,0.886586755,0.726553425,1.04662008,0.931201443,0.691151448,1.17125144
8.29166667,NaN,0.85117572,0.770346683,0.932004758,0.86619118,0.704533105,1.02784926,0.922307091,0.679819978,1.1647942
8.33333333,NaN,0.873034898,0.791401571,0.954668225,0.884799308,0.721532654,1.04806596,0.953594606,0.708694626,1.19849459
8.375,NaN,0.831065105,0.748635337,0.913494873,0.839989752,0.675130216,1.00484929,0.922607212,0.675317907,1.16989652
8.41666667,NaN,0.869307433,0.786088845,0.952526021,0.875842081,0.709404906,1.04227926,0.973378783,0.72372302,1.22303455
8.45833333,NaN,0.832671276,0.748671276,0.916671276,0.837302777,0.669302777,1.00530278,0.950800014,0.698800014,1.20280001
8.5,NaN,0.819557475,0.734783265,0.904331685,0.822808203,0.653259783,0.992356623,0.953241676,0.698919047,1.20756431
8.54166667,NaN,0.816459454,0.730918041,0.902000867,0.818885557,0.647802732,0.989968383,0.967155965,0.710531726,1.2237802
8.58333333,NaN,0.830811668,0.744509872,0.917113464,0.833001157,0.660397565,1.00560475,0.999925239,0.741019851,1.25883063
8.625,NaN,0.793581478,0.70652594,0.880637016,0.796152148,0.622041072,0.970263223,0.982454287,0.721287673,1.2436209
8.66666667,NaN,0.791077706,0.703274897,0.878880515,0.794674902,0.619069283,0.97028052,1.00097935,0.737570919,1.26438778
8.70833333,NaN,0.771776587,0.683232813,0.860320362,0.777070832,0.599983283,0.954158381,1.00389462,0.7382633,1.26952595
8.75,NaN,0.765202965,0.675924375,0.854481555,0.772887444,0.594330264,0.951444625,1.0206341,0.752798331,1.28846987
8.79166667,NaN,0.771271863,0.681264456,0.86127927,0.782059792,0.602044978,0.962074606,1.05101383,0.78099161,1.32103605
8.83333333,NaN,0.72076885,0.630038481,0.81149922,0.735390719,0.55392998,0.916851459,1.02571306,0.753521947,1.29790417
8.875,NaN,0.733240309,0.641792692,0.824687926,0.752441032,0.569545798,0.935336266,1.06416531,0.789822462,1.33850816
8.91666667,NaN,0.742379401,0.650220118,0.834538683,0.76691537,0.582596806,0.951233935,1.09994528,0.823467434,1.37642313
8.95833333,NaN,0.7276186,0.634753106,0.820484094,0.758254667,0.572523679,0.943985655,1.11236224,0.83376576,1.39095872
9,NaN,0.756441468,0.662875092,0.850007844,0.793947853,0.606815101,0.981080604,1.16877282,0.888073692,1.44947195
9.04166667,NaN,0.726088306,0.63182626,0.820350352,0.771237458,0.582713366,0.95976155,1.16628763,0.883501493,1.44907377
9.08333333,NaN,0.715551258,0.620598638,0.810503877,0.769114681,0.579209441,0.95901992,1.18376741,0.898909549,1.46862527
9.125,NaN,0.718899462,0.623261254,0.814537669,0.781644507,0.590368092,0.972920921,1.21514918,0.928234558,1.5020638
9.16666667,NaN,0.73816241,0.641843495,0.834481324,0.810849064,0.618211234,1.00348689,1.26233066,0.973373921,1.55128741
9.20833333,NaN,0.750771397,0.653776552,0.847766242,0.83414907,0.640159379,1.02813876,1.30261276,1.01162822,1.5935973
9.25,NaN,0.780177044,0.682510947,0.877843142,0.874981375,0.679649179,1.07031357,1.35931808,1.06631979,1.65231637
9.29166667,NaN,0.758538969,0.660206201,0.856871738,0.865488662,0.668823125,1.0621542,1.36448163,1.06948333,1.65947994
9.33333333,NaN,0.753456464,0.654461515,0.852451414,0.873250168,0.675260269,1.07124007,1.38558245,1.0885976,1.6825673
9.375,NaN,0.797542196,0.697889466,0.897194927,0.930855446,0.731549985,1.13016091,1.45511826,1.15616007,1.75407645
9.41666667,NaN,0.812727929,0.712421731,0.913034127,0.960210156,0.75959776,1.16082255,1.49491205,1.19399346,1.79583065
9.45833333,NaN,0.801570915,0.700615479,0.902526351,0.96384254,0.761931669,1.16575341,1.50741935,1.20455304,1.81028565
9.5,NaN,0.816005892,0.714405367,0.917606417,0.993655525,0.790454475,1.19685657,1.54448094,1.23967936,1.84928251
9.54166667,NaN,0.812472501,0.710230957,0.914714045,1.00605424,0.801571154,1.21053733,1.56245105,1.25572641,1.86917568
9.58333333,NaN,0.839953007,0.737074438,0.942831576,1.04998388,0.844226738,1.25574101,1.61023568,1.30159997,1.91887138
9.625,NaN,0.794817028,0.691305354,0.898328702,1.02177452,0.814751175,1.22879787,1.58413791,1.27360289,1.89467293
9.66666667,NaN,0.849209946,0.745069016,0.953350876,1.09352976,0.885247895,1.30181162,1.6562468,1.34382401,1.96866959
9.70833333,NaN,0.815579781,0.710813374,0.920346187,1.07765364,0.86812083,1.28718646,1.63896464,1.32466542,1.95326386
9.75,NaN,0.818615201,0.71322703,0.924003373,1.09878894,0.888012594,1.30956528,1.65694529,1.34078078,1.97310981
9.79166667,NaN,0.782262433,0.676256143,0.888268722,1.08083415,0.868821567,1.29284672,1.63411133,1.31609247,1.9521302
9.83333333,NaN,0.773489251,0.666868427,0.880110074,1.09070772,0.87746607,1.30394936,1.63741814,1.31755567,1.95728061
9.875,NaN,0.801268034,0.694036198,0.90849987,1.13733128,0.922867606,1.35179495,1.67583699,1.35414149,1.9975325
9.91666667,NaN,0.7697718,0.661932414,0.877611187,1.12482588,0.909147103,1.34050465,1.65355107,1.33003291,1.97706923
9.95833333,NaN,0.761733078,0.653289544,0.870176611,1.13587104,0.918983977,1.35275811,1.65331415,1.32798355,1.97864475
10,NaN,0.771728824,0.662684491,0.880773158,1.16498994,0.946901269,1.3830786,1.66973528,1.34260228,1.99686828
"""]
if __name__ == "__main__":
    main()
