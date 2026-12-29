"""异步传感器采样图  /  Asynchronous samples   ·   async_lines
以各自的时间戳展示不同采样频率，不强行对齐
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_async_lines.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   spectrum   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
  02  双峰载荷   /   prism   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
  03  缓变温升   /   ember   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
  04  周期振动   /   duo   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
  05  阻尼振荡   /   thermal   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
  06  短时脉冲   /   fusion   ·   每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。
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
        "h": ["T1", "S01", "T2", "S02", "T3", "S03", "T4", "S04", "T5", "S05"],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "spectrum",
        "rows": 85,
        "cols": 10,
        "seed": 478711163,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["T1", "S01", "T2", "S02", "T3", "S03", "T4", "S04", "T5", "S05", "T6", "S06"],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "prism",
        "rows": 85,
        "cols": 12,
        "seed": 92396737,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["T1", "S01", "T2", "S02", "T3", "S03", "T4", "S04"],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "ember",
        "rows": 85,
        "cols": 8,
        "seed": 1921444951,
    },
    {
        "name": "周期振动",
        "x": "Time (s)",
        "y": "Velocity (m/s)",
        "h": [
            "T1",
            "S01",
            "T2",
            "S02",
            "T3",
            "S03",
            "T4",
            "S04",
            "T5",
            "S05",
            "T6",
            "S06",
            "T7",
            "S07",
            "T8",
            "S08",
        ],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "duo",
        "rows": 85,
        "cols": 16,
        "seed": 1826781684,
    },
    {
        "name": "阻尼振荡",
        "x": "Time (s)",
        "y": "Displacement (mm)",
        "h": ["T1", "S01", "T2", "S02", "T3", "S03", "T4", "S04", "T5", "S05"],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "thermal",
        "rows": 85,
        "cols": 10,
        "seed": 468011362,
    },
    {
        "name": "短时脉冲",
        "x": "Time (s)",
        "y": "Current (A)",
        "h": ["T1", "S01", "T2", "S02", "T3", "S03"],
        "note": "每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。",
        "palette": "fusion",
        "rows": 85,
        "cols": 6,
        "seed": 49027288,
    },
]
KEY = "async_lines"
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
        if KEY == "line_gaps":
            x = D[:, 0]
            for i, y in enumerate(D[:, 1:].T):
                trace(a, x, y, i, h[i + 1], False)
                start = np.flatnonzero(np.isfinite(y[:-1]) & np.isnan(y[1:]))
                end = np.flatnonzero(np.isnan(y[:-1]) & np.isfinite(y[1:])) + 1
                pick = np.r_[start, end]
                a.scatter(x[pick], y[pick], s=31, fc="white", ec=P[i], lw=1.3, zorder=4)
        else:
            for i in range(D.shape[1] // 2):
                t, y = D[:, 2 * i : 2 * i + 2].T
                mask = np.isfinite(t + y)
                trace(
                    a,
                    t[mask],
                    y[mask],
                    i,
                    h[2 * i + 1] + " / " + str(mask.sum()),
                    True,
                    ms=4.4,
                    markevery=1,
                    lw=1.35,
                )
        legend(a, 4)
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
SAMPLES = ["""T1,S01,T2,S02,T3,S03,T4,S04,T5,S05
0,6.14992123,0.03,9.73008543,0.06,13.3265755,0.09,16.0748159,0.12,18.3970938
0.119047619,5.83017458,0.250222222,10.0563731,0.387333333,12.908178,0.513043478,13.9427996,0.655555556,15.9430736
0.238095238,6.36072172,0.470444444,9.90862804,0.714666667,11.0061008,0.936086957,12.5078554,1.19111111,14.5291655
0.357142857,6.14156909,0.690666667,9.19135319,1.042,9.82476337,1.35913043,11.9742996,1.72666667,14.3400897
0.476190476,6.61885019,0.910888889,8.22635259,1.36933333,9.54505307,1.78217391,12.8673484,2.26222222,15.1357713
0.595238095,6.31378719,1.13111111,8.04004053,1.69666667,10.1488353,2.20521739,13.2327332,2.79777778,39.1159059
0.714285714,6.42696651,1.35133333,7.5529143,2.024,10.3510513,2.62826087,22.0551711,3.33333333,45.9455762
0.833333333,6.54830597,1.57155556,7.44962201,2.35133333,12.3184922,3.05130435,52.9317615,3.86888889,40.1467763
0.952380952,6.55334138,1.79177778,7.80682044,2.67866667,25.8296147,3.47434783,37.0322421,4.40444444,35.9340424
1.07142857,6.32354641,2.012,8.22612144,3.006,49.8697912,3.8973913,34.8491477,4.94,30.4295586
1.19047619,5.85984464,2.23222222,9.23656616,3.33333333,34.6055812,4.32043478,33.0192454,5.47555556,32.5301712
1.30952381,5.28514937,2.45244444,13.0661283,3.66066667,34.2281181,4.74347826,31.2045916,6.01111111,31.3520947
1.42857143,5.15685763,2.67266667,26.3917651,3.988,28.6742568,5.16652174,29.3122302,6.54666667,32.6470164
1.54761905,5.42468868,2.89288889,45.7781246,4.31533333,30.8413909,5.58956522,28.7936493,7.08222222,37.8608704
1.66666667,5.17179998,3.11311111,42.3396631,4.64266667,31.4005712,6.0126087,30.0048184,7.61777778,42.5659331
1.78571429,5.05328981,3.33333333,30.4855641,4.97,26.8269768,6.43565217,30.4738732,8.15333333,38.5828719
1.9047619,5.2123856,3.55355556,28.906201,5.29733333,28.8270799,6.85869565,32.3328794,8.68888889,35.7308625
2.02380952,5.250101,3.77377778,28.1513448,5.62466667,25.9414356,7.28173913,36.3253664,9.22444444,31.641701
2.14285714,6.24014747,3.994,24.1511075,5.952,26.545251,7.70478261,38.2106985,9.76,30.6532477
2.26190476,6.70803806,4.21422222,25.7460693,6.27933333,27.3997757,8.12782609,34.5100738,NaN,NaN
2.38095238,9.09132467,4.43444444,28.882015,6.60666667,27.6110278,8.55086957,33.9176094,NaN,NaN
2.5,13.3436859,4.65466667,26.8703819,6.934,30.6484257,8.97391304,31.6191859,NaN,NaN
2.61904762,21.1022742,4.87488889,25.1070002,7.26133333,33.4855082,9.39695652,29.6754214,NaN,NaN
2.73809524,34.3432605,5.09511111,26.0646492,7.58866667,34.3952443,9.82,28.4152293,NaN,NaN
2.85714286,43.2330215,5.31533333,26.7560937,7.916,31.9012996,NaN,NaN,NaN,NaN
2.97619048,44.083619,5.53555556,24.4984529,8.24333333,30.3320749,NaN,NaN,NaN,NaN
3.0952381,39.1062121,5.75577778,23.0948811,8.57066667,30.6500924,NaN,NaN,NaN,NaN
3.21428571,31.7930265,5.976,24.7606652,8.898,29.8838887,NaN,NaN,NaN,NaN
3.33333333,27.0198239,6.19622222,25.1796522,9.22533333,28.8616426,NaN,NaN,NaN,NaN
3.45238095,25.6788435,6.41644444,24.9114146,9.55266667,27.6188287,NaN,NaN,NaN,NaN
3.57142857,26.2430261,6.63666667,25.3817629,9.88,26.2730991,NaN,NaN,NaN,NaN
3.69047619,25.5055498,6.85688889,27.5640707,NaN,NaN,NaN,NaN,NaN,NaN
3.80952381,23.410385,7.07711111,30.2190305,NaN,NaN,NaN,NaN,NaN,NaN
3.92857143,20.9236195,7.29733333,31.3749125,NaN,NaN,NaN,NaN,NaN,NaN
4.04761905,20.070289,7.51755556,31.896784,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,21.1314779,7.73777778,30.0316945,NaN,NaN,NaN,NaN,NaN,NaN
4.28571429,23.3005464,7.958,27.4036806,NaN,NaN,NaN,NaN,NaN,NaN
4.4047619,24.5046717,8.17822222,26.1689291,NaN,NaN,NaN,NaN,NaN,NaN
4.52380952,24.7114315,8.39844444,25.6882523,NaN,NaN,NaN,NaN,NaN,NaN
4.64285714,23.1411098,8.61866667,26.6495965,NaN,NaN,NaN,NaN,NaN,NaN
4.76190476,22.014935,8.83888889,26.6118567,NaN,NaN,NaN,NaN,NaN,NaN
4.88095238,22.0206842,9.05911111,26.760854,NaN,NaN,NaN,NaN,NaN,NaN
5,22.9231834,9.27933333,26.4203374,NaN,NaN,NaN,NaN,NaN,NaN
5.11904762,24.2254899,9.49955556,26.0287252,NaN,NaN,NaN,NaN,NaN,NaN
5.23809524,24.3496992,9.71977778,25.0104742,NaN,NaN,NaN,NaN,NaN,NaN
5.35714286,24.9339433,9.94,24.8402355,NaN,NaN,NaN,NaN,NaN,NaN
5.47619048,23.087054,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5952381,22.2652491,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.71428571,21.232293,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,21.8159701,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95238095,22.6832248,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.07142857,22.7611426,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.19047619,22.7251369,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.30952381,22.2553618,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.42857143,21.7100906,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.54761905,22.1163115,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.66666667,22.9149179,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.78571429,23.9960747,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.9047619,25.6782041,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.02380952,26.6861092,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.14285714,27.6928997,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.26190476,28.1731347,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.38095238,28.8198085,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.5,29.5639533,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.61904762,28.5659975,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.73809524,26.7366035,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.85714286,25.9366448,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.97619048,23.9607919,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.0952381,22.6727527,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.21428571,22.160057,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.33333333,22.2979757,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.45238095,22.6709527,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.57142857,22.4722634,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.69047619,23.0191443,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.80952381,22.8251513,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.92857143,22.9036561,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.04761905,22.9217662,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.16666667,23.0634557,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.28571429,23.3297685,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.4047619,23.8154858,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.52380952,23.6082398,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.64285714,23.6658744,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.76190476,23.8026605,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.88095238,22.8670789,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
10,23.5360907,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
""",
"""T1,S01,T2,S02,T3,S03,T4,S04,T5,S05,T6,S06
0,22.3662523,0.03,29.2086859,0.06,34.6363648,0.09,38.7381122,0.12,42.5032251,0.15,45.6135023
0.119047619,25.2155545,0.250222222,31.8647409,0.387333333,36.0041346,0.513043478,38.6705299,0.655555556,40.648878,0.786666667,43.0433166
0.238095238,25.525477,0.470444444,31.0902112,0.714666667,32.9627599,0.936086957,33.7649311,1.19111111,34.4238227,1.42333333,36.3981559
0.357142857,26.9427348,0.690666667,30.811063,1.042,29.0018565,1.35913043,29.7850072,1.72666667,33.7862032,2.06,40.4610908
0.476190476,28.242842,0.910888889,27.0729894,1.36933333,25.7621702,1.78217391,31.6782358,2.26222222,43.7134428,2.69666667,64.5492222
0.595238095,27.0729301,1.13111111,24.9861114,1.69666667,26.5597603,2.20521739,40.2239465,2.79777778,64.2944316,3.33333333,84.0652417
0.714285714,25.8507936,1.35133333,22.6220415,2.024,31.6752812,2.62826087,54.3188948,3.33333333,77.4743152,3.97,66.6937261
0.833333333,25.0097858,1.57155556,21.8569621,2.35133333,41.5231064,3.05130435,68.9115914,3.86888889,64.4375465,4.60666667,46.9966743
0.952380952,23.3906809,1.79177778,24.6131006,2.67866667,54.1270484,3.47434783,67.9823404,4.40444444,49.5120706,5.24333333,36.9061362
1.07142857,21.3695166,2.012,28.9903076,3.006,64.2191153,3.8973913,57.896839,4.94,38.0208055,5.88,36.5031952
1.19047619,20.3950069,2.23222222,34.6175372,3.33333333,65.0617217,4.32043478,47.1400828,5.47555556,31.8037055,6.51666667,46.2331649
1.30952381,19.5333809,2.45244444,43.3449596,3.66066667,57.2855926,4.74347826,38.8069594,6.01111111,36.0026282,7.15333333,65.2652099
1.42857143,19.4066368,2.67266667,51.0856136,3.988,47.5795268,5.16652174,31.2942114,6.54666667,43.1595497,7.79,58.3044537
1.54761905,19.5492731,2.89288889,58.1601591,4.31533333,41.113179,5.58956522,27.8088118,7.08222222,59.6321688,8.42666667,52.037901
1.66666667,19.6463544,3.11311111,62.1571573,4.64266667,38.2022648,6.0126087,32.2608232,7.61777778,56.6124471,9.06333333,39.8360326
1.78571429,20.7985875,3.33333333,60.3625192,4.97,31.0073036,6.43565217,38.2666427,8.15333333,48.3782335,9.7,34.5983328
1.9047619,23.5815046,3.55355556,54.5570588,5.29733333,26.4206596,6.85869565,48.7939953,8.68888889,44.5605484,NaN,NaN
2.02380952,26.1520929,3.77377778,47.589006,5.62466667,25.3830001,7.28173913,57.9527351,9.22444444,34.5373621,NaN,NaN
2.14285714,29.2069592,3.994,41.6851295,5.952,28.4451317,7.70478261,47.3044616,9.76,33.5580012,NaN,NaN
2.26190476,33.2350715,4.21422222,36.5091973,6.27933333,32.9409731,8.12782609,41.3825054,NaN,NaN,NaN,NaN
2.38095238,37.1893566,4.43444444,34.2594347,6.60666667,37.8414716,8.55086957,41.9528848,NaN,NaN,NaN,NaN
2.5,41.8522633,4.65466667,32.3627857,6.934,47.8883607,8.97391304,36.5774345,NaN,NaN,NaN,NaN
2.61904762,46.2866879,4.87488889,29.6676518,7.26133333,54.4058418,9.39695652,29.8500994,NaN,NaN,NaN,NaN
2.73809524,51.5070527,5.09511111,26.7464512,7.58866667,45.7250632,9.82,30.5862449,NaN,NaN,NaN,NaN
2.85714286,54.789142,5.31533333,24.2022452,7.916,36.5739927,NaN,NaN,NaN,NaN,NaN,NaN
2.97619048,57.5688474,5.53555556,23.4022112,8.24333333,35.3281548,NaN,NaN,NaN,NaN,NaN,NaN
3.0952381,58.7982036,5.75577778,23.5417691,8.57066667,36.9006597,NaN,NaN,NaN,NaN,NaN,NaN
3.21428571,57.5499993,5.976,24.6685776,8.898,33.3836476,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,56.3835674,6.19622222,28.1345014,9.22533333,30.3988922,NaN,NaN,NaN,NaN,NaN,NaN
3.45238095,52.5398407,6.41644444,31.0135125,9.55266667,27.1951337,NaN,NaN,NaN,NaN,NaN,NaN
3.57142857,48.3320339,6.63666667,35.4102935,9.88,28.6336646,NaN,NaN,NaN,NaN,NaN,NaN
3.69047619,44.4518531,6.85688889,42.7303737,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.80952381,40.0267408,7.07711111,49.7333948,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.92857143,35.7206757,7.29733333,49.4653667,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04761905,33.0199207,7.51755556,43.0577404,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,30.7291152,7.73777778,35.0467548,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.28571429,29.2135504,7.958,30.3858472,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.4047619,28.7556475,8.17822222,30.2290447,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.52380952,27.6438264,8.39844444,29.7785462,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.64285714,27.3663906,8.61866667,29.6291327,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.76190476,25.2123023,8.83888889,28.6002241,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.88095238,23.861534,9.05911111,27.0651109,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,24.0043838,9.27933333,25.6641252,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.11904762,21.7877425,9.49955556,25.1903224,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.23809524,20.6459348,9.71977778,25.5735335,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.35714286,20.558987,9.94,26.4805163,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.47619048,20.9233932,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5952381,20.9855553,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.71428571,21.6537297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,20.6025571,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95238095,21.6816389,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.07142857,23.2252006,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.19047619,24.7376678,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.30952381,24.5136181,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.42857143,26.3891162,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.54761905,30.0969705,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.66666667,32.6410558,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.78571429,36.8121602,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.9047619,41.1713375,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.02380952,44.9699015,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.14285714,45.6861156,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.26190476,45.9133183,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.38095238,42.8536751,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.5,39.4127408,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.61904762,34.5720142,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.73809524,31.1844291,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.85714286,27.6851039,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.97619048,26.5532152,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.0952381,25.8964426,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.21428571,24.7421002,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.33333333,24.536364,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.45238095,24.6132864,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.57142857,23.9435437,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.69047619,23.4474457,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.80952381,21.6770941,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.92857143,22.6167448,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.04761905,21.9344297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.16666667,21.7785193,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.28571429,20.8271735,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.4047619,21.2611212,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.52380952,21.9866563,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.64285714,23.1842411,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.76190476,23.1420486,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.88095238,24.5521012,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
10,24.8719924,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
""",
"""T1,S01,T2,S02,T3,S03,T4,S04
0,20.9554007,0.03,24.2340246,0.06,27.0902496,0.09,28.2968118
0.119047619,21.607352,0.250222222,25.2576923,0.387333333,27.5564015,0.513043478,29.3941655
0.238095238,22.5582428,0.470444444,26.3383405,0.714666667,28.2078831,0.936086957,30.3975509
0.357142857,23.3228113,0.690666667,26.6679136,1.042,29.289389,1.35913043,32.0053843
0.476190476,23.9783402,0.910888889,27.3152402,1.36933333,30.1614988,1.78217391,33.3555902
0.595238095,24.5392237,1.13111111,27.5243585,1.69666667,31.5607569,2.20521739,35.2832478
0.714285714,24.9343279,1.35133333,28.3504863,2.024,33.2679052,2.62826087,37.5332955
0.833333333,25.1935347,1.57155556,29.1143713,2.35133333,34.2133016,3.05130435,40.8886622
0.952380952,25.6636222,1.79177778,30.3251788,2.67866667,35.4368442,3.47434783,43.2460612
1.07142857,26.0731538,2.012,31.1024029,3.006,37.4366411,3.8973913,43.2703258
1.19047619,26.3709629,2.23222222,32.372229,3.33333333,39.2157467,4.32043478,42.0031961
1.30952381,26.5842213,2.45244444,32.8488783,3.66066667,39.9897487,4.74347826,41.3822464
1.42857143,26.9198528,2.67266667,33.9776319,3.988,40.3726337,5.16652174,41.1225164
1.54761905,27.4674828,2.89288889,35.0701489,4.31533333,40.346571,5.58956522,41.3357712
1.66666667,28.0240086,3.11311111,36.0323784,4.64266667,40.3816176,6.0126087,42.1732699
1.78571429,28.2709615,3.33333333,36.5752097,4.97,39.5788985,6.43565217,42.6879514
1.9047619,28.8365217,3.55355556,36.5458561,5.29733333,39.2340469,6.85869565,43.0910748
2.02380952,29.1006972,3.77377778,36.8296962,5.62466667,39.3630048,7.28173913,41.4897145
2.14285714,29.5449774,3.994,36.984838,5.952,40.0285677,7.70478261,43.8939234
2.26190476,30.3553143,4.21422222,37.3668792,6.27933333,40.8521947,8.12782609,46.7862143
2.38095238,30.7574979,4.43444444,38.0698274,6.60666667,40.9038037,8.55086957,46.7460314
2.5,31.3032401,4.65466667,38.1683121,6.934,40.1284451,8.97391304,45.3536484
2.61904762,31.8130438,4.87488889,38.2444454,7.26133333,38.6591862,9.39695652,44.0063638
2.73809524,32.7391224,5.09511111,37.9690007,7.58866667,39.606219,9.82,43.7124836
2.85714286,32.8875798,5.31533333,37.6566239,7.916,42.5843236,NaN,NaN
2.97619048,33.5984078,5.53555556,37.6477704,8.24333333,44.1570585,NaN,NaN
3.0952381,34.27921,5.75577778,37.6457444,8.57066667,44.3474862,NaN,NaN
3.21428571,34.2581732,5.976,38.1281882,8.898,43.8483861,NaN,NaN
3.33333333,34.1028289,6.19622222,38.2042955,9.22533333,43.1573129,NaN,NaN
3.45238095,34.0723702,6.41644444,39.1485506,9.55266667,42.5770605,NaN,NaN
3.57142857,33.8866722,6.63666667,38.9748815,9.88,42.0408939,NaN,NaN
3.69047619,33.7764558,6.85688889,38.1644622,NaN,NaN,NaN,NaN
3.80952381,33.6892557,7.07711111,37.0815996,NaN,NaN,NaN,NaN
3.92857143,33.8702157,7.29733333,36.5118469,NaN,NaN,NaN,NaN
4.04761905,34.0489958,7.51755556,36.95094,NaN,NaN,NaN,NaN
4.16666667,34.0884123,7.73777778,38.3187388,NaN,NaN,NaN,NaN
4.28571429,34.3904629,7.958,39.5389192,NaN,NaN,NaN,NaN
4.4047619,34.721984,8.17822222,40.6853083,NaN,NaN,NaN,NaN
4.52380952,35.2926315,8.39844444,40.9994851,NaN,NaN,NaN,NaN
4.64285714,35.3145587,8.61866667,41.5685921,NaN,NaN,NaN,NaN
4.76190476,35.614929,8.83888889,41.875513,NaN,NaN,NaN,NaN
4.88095238,35.9263416,9.05911111,41.7123488,NaN,NaN,NaN,NaN
5,36.1811364,9.27933333,41.8686815,NaN,NaN,NaN,NaN
5.11904762,36.2091095,9.49955556,41.3553787,NaN,NaN,NaN,NaN
5.23809524,36.2706047,9.71977778,40.8027037,NaN,NaN,NaN,NaN
5.35714286,36.4233466,9.94,40.6820908,NaN,NaN,NaN,NaN
5.47619048,36.6454992,NaN,NaN,NaN,NaN,NaN,NaN
5.5952381,36.6959804,NaN,NaN,NaN,NaN,NaN,NaN
5.71428571,36.2968813,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,36.2155316,NaN,NaN,NaN,NaN,NaN,NaN
5.95238095,36.4954581,NaN,NaN,NaN,NaN,NaN,NaN
6.07142857,36.408433,NaN,NaN,NaN,NaN,NaN,NaN
6.19047619,36.4084558,NaN,NaN,NaN,NaN,NaN,NaN
6.30952381,36.9662599,NaN,NaN,NaN,NaN,NaN,NaN
6.42857143,36.7014506,NaN,NaN,NaN,NaN,NaN,NaN
6.54761905,36.8083613,NaN,NaN,NaN,NaN,NaN,NaN
6.66666667,36.5262256,NaN,NaN,NaN,NaN,NaN,NaN
6.78571429,36.1522417,NaN,NaN,NaN,NaN,NaN,NaN
6.9047619,35.6441134,NaN,NaN,NaN,NaN,NaN,NaN
7.02380952,34.996971,NaN,NaN,NaN,NaN,NaN,NaN
7.14285714,34.4265694,NaN,NaN,NaN,NaN,NaN,NaN
7.26190476,34.3001491,NaN,NaN,NaN,NaN,NaN,NaN
7.38095238,34.5116697,NaN,NaN,NaN,NaN,NaN,NaN
7.5,35.1591526,NaN,NaN,NaN,NaN,NaN,NaN
7.61904762,35.6576374,NaN,NaN,NaN,NaN,NaN,NaN
7.73809524,36.5114859,NaN,NaN,NaN,NaN,NaN,NaN
7.85714286,36.9851403,NaN,NaN,NaN,NaN,NaN,NaN
7.97619048,37.6303531,NaN,NaN,NaN,NaN,NaN,NaN
8.0952381,37.9970902,NaN,NaN,NaN,NaN,NaN,NaN
8.21428571,37.8975109,NaN,NaN,NaN,NaN,NaN,NaN
8.33333333,38.0150562,NaN,NaN,NaN,NaN,NaN,NaN
8.45238095,38.2537846,NaN,NaN,NaN,NaN,NaN,NaN
8.57142857,38.0268755,NaN,NaN,NaN,NaN,NaN,NaN
8.69047619,38.1259284,NaN,NaN,NaN,NaN,NaN,NaN
8.80952381,38.6134835,NaN,NaN,NaN,NaN,NaN,NaN
8.92857143,38.7103946,NaN,NaN,NaN,NaN,NaN,NaN
9.04761905,39.2070009,NaN,NaN,NaN,NaN,NaN,NaN
9.16666667,39.4356982,NaN,NaN,NaN,NaN,NaN,NaN
9.28571429,39.3825814,NaN,NaN,NaN,NaN,NaN,NaN
9.4047619,39.60694,NaN,NaN,NaN,NaN,NaN,NaN
9.52380952,39.766572,NaN,NaN,NaN,NaN,NaN,NaN
9.64285714,39.5591632,NaN,NaN,NaN,NaN,NaN,NaN
9.76190476,39.2292059,NaN,NaN,NaN,NaN,NaN,NaN
9.88095238,39.4041969,NaN,NaN,NaN,NaN,NaN,NaN
10,39.3813714,NaN,NaN,NaN,NaN,NaN,NaN
""",
"""T1,S01,T2,S02,T3,S03,T4,S04,T5,S05,T6,S06,T7,S07,T8,S08
0,0.517561396,0.03,0.744144466,0.06,0.976197995,0.09,1.15846146,0.12,1.29209133,0.15,1.46140964,0.18,1.53974576,0.21,1.63099994
0.119047619,0.702087285,0.250222222,0.94348715,0.387333333,1.06459428,0.513043478,1.06930731,0.655555556,0.973495662,0.786666667,0.830312842,0.907692308,0.710483039,1.06181818,0.564706957
0.238095238,0.73943359,0.470444444,0.872701074,0.714666667,0.768667675,0.936086957,0.605230985,1.19111111,0.470790954,1.42333333,0.399239394,1.63538462,0.38953758,1.91363636,0.420694166
0.357142857,0.752110782,0.690666667,0.734066596,1.042,0.511299855,1.35913043,0.374823788,1.72666667,0.263319172,2.06,0.210560534,2.36307692,0.455342156,2.76545455,1.39702727
0.476190476,0.740380944,0.910888889,0.568064979,1.36933333,0.339362253,1.78217391,0.138277403,2.26222222,0.147189457,2.69666667,1.02749036,3.09076923,1.9217943,3.61727273,1.26040924
0.595238095,0.686855243,1.13111111,0.472995347,1.69666667,0.117415038,2.20521739,-0.0125693946,2.79777778,1.18115245,3.33333333,1.67229028,3.81846154,0.697154655,4.46909091,0.422990628
0.714285714,0.630646334,1.35133333,0.340520185,2.024,-0.119146444,2.62826087,0.621618504,3.33333333,1.54275001,3.97,0.373486136,4.54615385,0.45058613,5.32090909,1.05230392
0.833333333,0.598908776,1.57155556,0.20245397,2.35133333,-0.00190047954,3.05130435,1.57559303,3.86888889,0.404428468,4.60666667,0.441483215,5.27384615,0.948167732,6.17272727,1.07452646
0.952380952,0.537834749,1.79177778,-0.0305278277,2.67866667,0.660016148,3.47434783,1.14724367,4.40444444,0.216302898,5.24333333,0.802613808,6.00153846,1.07150495,7.02454545,0.160493498
1.07142857,0.485001674,2.012,-0.224089401,3.006,1.46118356,3.8973913,0.284085085,4.94,0.61161836,5.88,1.01097935,6.72923077,0.342971858,7.87636364,1.65155191
1.19047619,0.451042378,2.23222222,-0.243439262,3.33333333,1.32092981,4.32043478,0.07515488,5.47555556,0.731875214,6.51666667,0.673611609,7.45692308,0.547346696,8.72818182,0.940050774
1.30952381,0.372786946,2.45244444,0.0297909673,3.66066667,0.633207396,4.74347826,0.399563414,6.01111111,1.03196037,7.15333333,-0.0403992714,8.18461538,1.65727817,9.58,0.385038896
1.42857143,0.285926398,2.67266667,0.593472991,3.988,0.103919382,5.16652174,0.561784174,6.54666667,0.56556955,7.79,1.18425311,8.91230769,0.666353746,NaN,NaN
1.54761905,0.181425811,2.89288889,1.17151249,4.31533333,-0.0009239975,5.58956522,0.718408274,7.08222222,-0.124685584,8.42666667,1.28567494,9.64,0.289114356,NaN,NaN
1.66666667,0.0437743042,3.11311111,1.42701055,4.64266667,0.263486356,6.0126087,0.988189668,7.61777778,0.634100762,9.06333333,0.550822577,NaN,NaN,NaN,NaN
1.78571429,-0.0995601476,3.33333333,1.26044375,4.97,0.392490988,6.43565217,0.729525325,8.15333333,1.3500829,9.7,0.223678689,NaN,NaN,NaN,NaN
1.9047619,-0.235027902,3.55355556,0.795369452,5.29733333,0.475056722,6.85869565,-0.0181642363,8.68888889,0.90669593,NaN,NaN,NaN,NaN,NaN,NaN
2.02380952,-0.309123885,3.77377778,0.336213479,5.62466667,0.675309628,7.28173913,-0.106104218,9.22444444,0.465087514,NaN,NaN,NaN,NaN,NaN,NaN
2.14285714,-0.39916881,3.994,3.86100165e-05,5.952,0.928323404,7.70478261,0.669670986,9.76,0.0737171364,NaN,NaN,NaN,NaN,NaN,NaN
2.26190476,-0.347567658,4.21422222,-0.116420552,6.27933333,0.878731023,8.12782609,1.19253297,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.38095238,-0.202323826,4.43444444,-0.0165888709,6.60666667,0.375603392,8.55086957,0.924864238,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.5,-0.00403024344,4.65466667,0.120787114,6.934,-0.200003038,8.97391304,0.612800981,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.61904762,0.320987502,4.87488889,0.219488736,7.26133333,-0.237505622,9.39695652,0.374570721,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.73809524,0.673058981,5.09511111,0.304149507,7.58866667,0.325260135,9.82,-0.0103116619,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.85714286,1.00242566,5.31533333,0.376309316,7.916,0.900916882,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
2.97619048,1.24925827,5.53555556,0.513657022,8.24333333,1.00879907,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.0952381,1.35567792,5.75577778,0.720302847,8.57066667,0.784052997,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.21428571,1.33104618,5.976,0.903583267,8.898,0.61196645,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.33333333,1.1540688,6.19622222,0.906881764,9.22533333,0.452701289,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.45238095,0.932359017,6.41644444,0.690255817,9.55266667,0.18537073,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.57142857,0.670063245,6.63666667,0.256476673,9.88,-0.13211484,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.69047619,0.426793025,6.85688889,-0.186765947,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.80952381,0.189977802,7.07711111,-0.390436779,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
3.92857143,0.0120710627,7.29733333,-0.287444817,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.04761905,-0.0804876377,7.51755556,0.0716100644,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,-0.181715244,7.73777778,0.47514544,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.28571429,-0.19207352,7.958,0.782922912,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.4047619,-0.148985107,8.17822222,0.84429177,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.52380952,-0.05811792,8.39844444,0.775829517,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.64285714,-0.00354878193,8.61866667,0.674911385,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.76190476,0.0207292222,8.83888889,0.577418648,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
4.88095238,0.100863794,9.05911111,0.509520702,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5,0.101808237,9.27933333,0.385773353,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.11904762,0.133654746,9.49955556,0.191643939,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.23809524,0.196606142,9.71977778,-0.0360782255,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.35714286,0.265988596,9.94,-0.264441137,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.47619048,0.345337542,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5952381,0.486792335,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.71428571,0.622562762,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,0.747857067,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95238095,0.858597177,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.07142857,0.921366813,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.19047619,0.892155466,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.30952381,0.774315556,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.42857143,0.618327986,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.54761905,0.373128101,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.66666667,0.138588798,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.78571429,-0.110675182,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.9047619,-0.284368369,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.02380952,-0.411736957,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.14285714,-0.45476852,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.26190476,-0.403735728,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.38095238,-0.246786717,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.5,-0.0666574715,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.61904762,0.177648395,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.73809524,0.39410936,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.85714286,0.529977382,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.97619048,0.648498387,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.0952381,0.712338074,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.21428571,0.715629435,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.33333333,0.677697449,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.45238095,0.591365584,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.57142857,0.562456441,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.69047619,0.512008104,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.80952381,0.479094997,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.92857143,0.471075818,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.04761905,0.468525692,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.16666667,0.45674545,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.28571429,0.368509825,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.4047619,0.273311091,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.52380952,0.141481307,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.64285714,-0.03733211,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.76190476,-0.191669982,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.88095238,-0.312138202,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
10,-0.350826695,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
""",
"""T1,S01,T2,S02,T3,S03,T4,S04,T5,S05
0,2.21799403,0.03,2.77742359,0.06,3.28372106,0.09,3.7359086,0.12,4.00064295
0.119047619,2.23642133,0.250222222,2.8637818,0.387333333,3.17755906,0.513043478,3.46917936,0.655555556,3.68170328
0.238095238,2.35098163,0.470444444,2.78869019,0.714666667,3.01614384,0.936086957,3.22988484,1.19111111,3.53628877
0.357142857,2.30343494,0.690666667,2.6848423,1.042,2.84610072,1.35913043,3.19114315,1.72666667,3.4063741
0.476190476,2.33036816,0.910888889,2.54912473,1.36933333,2.77415107,1.78217391,3.15549187,2.26222222,3.54064603
0.595238095,2.32487438,1.13111111,2.48825453,1.69666667,2.88569589,2.20521739,3.27249388,2.79777778,5.26140387
0.714285714,2.35001077,1.35133333,2.48208716,2.024,2.87857496,2.62826087,3.24657905,3.33333333,3.89025345
0.833333333,2.34354199,1.57155556,2.43492958,2.35133333,3.03349865,3.05130435,6.460165,3.86888889,4.10393419
0.952380952,2.32298285,1.79177778,2.51048252,2.67866667,3.24626905,3.47434783,1.39062852,4.40444444,4.86936998
1.07142857,2.19849632,2.012,2.59309816,3.006,6.00109327,3.8973913,4.10054997,4.94,2.29913609
1.19047619,2.24575859,2.23222222,2.5942004,3.33333333,2.08858121,4.32043478,5.528159,5.47555556,4.86042964
1.30952381,2.15970321,2.45244444,2.61345045,3.66066667,0.798961782,4.74347826,1.34166006,6.01111111,2.07464542
1.42857143,2.20283337,2.67266667,3.33623272,3.988,4.75864548,5.16652174,4.09595674,6.54666667,5.16709316
1.54761905,2.13220589,2.89288889,5.76902408,4.31533333,5.07819769,5.58956522,3.7902539,7.08222222,3.14689778
1.66666667,2.11445424,3.11311111,4.57646027,4.64266667,1.62879158,6.0126087,1.67576955,7.61777778,5.65927956
1.78571429,2.12604367,3.33333333,1.39938427,4.97,1.94390848,6.43565217,4.46107834,8.15333333,3.66889221
1.9047619,2.12543031,3.55355556,-0.068673547,5.29733333,4.50202691,6.85869565,3.73192035,8.68888889,4.4387209
2.02380952,2.12835629,3.77377778,1.52199458,5.62466667,3.37687086,7.28173913,3.0947739,9.22444444,3.30902631
2.14285714,2.16927517,3.994,4.24991666,5.952,1.19755439,7.70478261,5.05198248,9.76,3.39811516
2.26190476,2.24466717,4.21422222,5.03845184,6.27933333,2.70512528,8.12782609,3.61034999,NaN,NaN
2.38095238,2.29230535,4.43444444,3.36047421,6.60666667,4.45934995,8.55086957,3.3449187,NaN,NaN
2.5,2.28945826,4.65466667,1.16622897,6.934,3.22947861,8.97391304,4.24049447,NaN,NaN
2.61904762,2.66387307,4.87488889,0.936675791,7.26133333,2.47333781,9.39695652,2.64079928,NaN,NaN
2.73809524,4.41369703,5.09511111,2.68882987,7.58866667,3.97080407,9.82,2.89233877,NaN,NaN
2.85714286,5.37645591,5.31533333,4.18259524,7.916,4.27599319,NaN,NaN,NaN,NaN
2.97619048,5.29360384,5.53555556,3.94035507,8.24333333,2.71730877,NaN,NaN,NaN,NaN
3.0952381,4.19554119,5.75577778,2.09902074,8.57066667,2.64076567,NaN,NaN,NaN,NaN
3.21428571,2.45855521,5.976,0.942065563,8.898,3.89162834,NaN,NaN,NaN,NaN
3.33333333,0.858172108,6.19622222,1.51113342,9.22533333,3.44603174,NaN,NaN,NaN,NaN
3.45238095,-0.335806163,6.41644444,3.20007936,9.55266667,2.21409475,NaN,NaN,NaN,NaN
3.57142857,-0.459781341,6.63666667,4.12697007,9.88,2.52404257,NaN,NaN,NaN,NaN
3.69047619,0.194015091,6.85688889,3.55783083,NaN,NaN,NaN,NaN,NaN,NaN
3.80952381,1.51702296,7.07711111,2.51221293,NaN,NaN,NaN,NaN,NaN,NaN
3.92857143,3.02674801,7.29733333,2.10630904,NaN,NaN,NaN,NaN,NaN,NaN
4.04761905,4.14931361,7.51755556,2.83481209,NaN,NaN,NaN,NaN,NaN,NaN
4.16666667,4.52226695,7.73777778,3.82243192,NaN,NaN,NaN,NaN,NaN,NaN
4.28571429,4.05258202,7.958,3.6876745,NaN,NaN,NaN,NaN,NaN,NaN
4.4047619,3.09139478,8.17822222,2.74116892,NaN,NaN,NaN,NaN,NaN,NaN
4.52380952,1.82865554,8.39844444,1.92998936,NaN,NaN,NaN,NaN,NaN,NaN
4.64285714,0.834722501,8.61866667,2.09170414,NaN,NaN,NaN,NaN,NaN,NaN
4.76190476,0.276457599,8.83888889,2.87468959,NaN,NaN,NaN,NaN,NaN,NaN
4.88095238,0.481917809,9.05911111,3.58248411,NaN,NaN,NaN,NaN,NaN,NaN
5,1.32192194,9.27933333,3.29483295,NaN,NaN,NaN,NaN,NaN,NaN
5.11904762,2.29869993,9.49955556,2.33256857,NaN,NaN,NaN,NaN,NaN,NaN
5.23809524,3.43589163,9.71977778,1.88045485,NaN,NaN,NaN,NaN,NaN,NaN
5.35714286,4.01017603,9.94,2.21575709,NaN,NaN,NaN,NaN,NaN,NaN
5.47619048,3.95603731,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.5952381,3.35372255,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.71428571,2.41276738,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.83333333,1.47441444,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
5.95238095,0.846241453,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.07142857,0.620528359,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.19047619,1.06304395,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.30952381,1.76693634,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.42857143,2.66482344,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.54761905,3.34146375,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.66666667,3.72152382,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.78571429,3.65643502,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
6.9047619,3.21619435,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.02380952,2.59427079,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.14285714,2.04796204,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.26190476,1.74569377,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.38095238,1.8243984,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.5,2.12954232,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.61904762,2.58088488,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.73809524,3.0409389,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.85714286,3.27922452,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
7.97619048,3.2525519,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.0952381,2.93082943,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.21428571,2.42029825,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.33333333,1.78848354,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.45238095,1.45999509,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.57142857,1.24568105,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.69047619,1.4378188,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.80952381,1.89678156,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
8.92857143,2.40195686,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.04761905,2.88075591,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.16666667,2.99728257,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.28571429,3.00733039,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.4047619,2.68042901,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.52380952,2.27246764,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.64285714,1.92366064,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.76190476,1.71474002,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
9.88095238,1.71198697,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
10,1.87818766,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN
""",
"""T1,S01,T2,S02,T3,S03
0,0.638135244,0.03,1.24134994,0.06,1.64953504
0.119047619,0.658870872,0.250222222,1.20641039,0.387333333,1.56235518
0.238095238,0.72693818,0.470444444,1.2008142,0.714666667,1.4246241
0.357142857,0.712459866,0.690666667,1.07782988,1.042,1.3046302
0.476190476,0.71127869,0.910888889,0.961257844,1.36933333,1.23615705
0.595238095,0.723207522,1.13111111,0.877741853,1.69666667,1.27129006
0.714285714,0.733456631,1.35133333,0.910766031,2.024,1.36393932
0.833333333,0.666569816,1.57155556,0.945247048,2.35133333,1.3872356
0.952380952,0.632018668,1.79177778,1.03002212,2.67866667,1.44679372
1.07142857,0.582468327,2.012,1.04269727,3.006,2.92317747
1.19047619,0.544968059,2.23222222,1.04926201,3.33333333,2.28457942
1.30952381,0.535048049,2.45244444,1.00538162,3.66066667,1.88693931
1.42857143,0.55652923,2.67266667,1.00157671,3.988,1.77706212
1.54761905,0.571097546,2.89288889,1.87872318,4.31533333,1.61212004
1.66666667,0.584458734,3.11311111,2.82618111,4.64266667,1.42252425
1.78571429,0.638280929,3.33333333,1.35382608,4.97,1.35796449
1.9047619,0.598672427,3.55355556,1.20026277,5.29733333,1.34801106
2.02380952,0.645867107,3.77377778,1.22685664,5.62466667,1.27883586
2.14285714,0.674323106,3.994,1.22379739,5.952,1.26288039
2.26190476,0.709879834,4.21422222,1.1991536,6.27933333,1.33452087
2.38095238,0.620954423,4.43444444,1.1795199,6.60666667,1.48499846
2.5,0.64817219,4.65466667,1.14498893,6.934,1.54702468
2.61904762,0.661129786,4.87488889,1.11508073,7.26133333,2.02862749
2.73809524,0.941238015,5.09511111,1.08928327,7.58866667,2.9190891
2.85714286,1.75475382,5.31533333,1.0090195,7.916,1.87807307
2.97619048,2.60644995,5.53555556,0.86963409,8.24333333,1.81792451
3.0952381,2.1974212,5.75577778,0.876686728,8.57066667,1.69858326
3.21428571,1.19874431,5.976,0.853813576,8.898,1.4249588
3.33333333,0.747717094,6.19622222,0.920595986,9.22533333,1.24487011
3.45238095,0.683295532,6.41644444,1.02780967,9.55266667,1.23403692
3.57142857,0.668110828,6.63666667,1.11793915,9.88,1.32587062
3.69047619,0.636829478,6.85688889,1.11092379,NaN,NaN
3.80952381,0.596382915,7.07711111,1.23105711,NaN,NaN
3.92857143,0.557250814,7.29733333,1.91350191,NaN,NaN
4.04761905,0.578436628,7.51755556,2.31632498,NaN,NaN
4.16666667,0.518105947,7.73777778,1.53332846,NaN,NaN
4.28571429,0.533504637,7.958,1.1863302,NaN,NaN
4.4047619,0.564371498,8.17822222,1.22483802,NaN,NaN
4.52380952,0.577192159,8.39844444,1.23203986,NaN,NaN
4.64285714,0.646930983,8.61866667,1.20446823,NaN,NaN
4.76190476,0.668534295,8.83888889,1.14538724,NaN,NaN
4.88095238,0.723761414,9.05911111,1.09318741,NaN,NaN
5,0.74533579,9.27933333,0.999680167,NaN,NaN
5.11904762,0.759284121,9.49955556,1.00466027,NaN,NaN
5.23809524,0.729754861,9.71977778,0.968010086,NaN,NaN
5.35714286,0.704866473,9.94,0.974494746,NaN,NaN
5.47619048,0.635614997,NaN,NaN,NaN,NaN
5.5952381,0.628564323,NaN,NaN,NaN,NaN
5.71428571,0.541714254,NaN,NaN,NaN,NaN
5.83333333,0.521863771,NaN,NaN,NaN,NaN
5.95238095,0.522604224,NaN,NaN,NaN,NaN
6.07142857,0.513706355,NaN,NaN,NaN,NaN
6.19047619,0.551045462,NaN,NaN,NaN,NaN
6.30952381,0.581888199,NaN,NaN,NaN,NaN
6.42857143,0.608983472,NaN,NaN,NaN,NaN
6.54761905,0.652265335,NaN,NaN,NaN,NaN
6.66666667,0.710387347,NaN,NaN,NaN,NaN
6.78571429,0.696192324,NaN,NaN,NaN,NaN
6.9047619,0.696487993,NaN,NaN,NaN,NaN
7.02380952,0.825086842,NaN,NaN,NaN,NaN
7.14285714,1.10626717,NaN,NaN,NaN,NaN
7.26190476,1.64298358,NaN,NaN,NaN,NaN
7.38095238,1.92790438,NaN,NaN,NaN,NaN
7.5,1.7406033,NaN,NaN,NaN,NaN
7.61904762,1.26262389,NaN,NaN,NaN,NaN
7.73809524,0.845111928,NaN,NaN,NaN,NaN
7.85714286,0.682077536,NaN,NaN,NaN,NaN
7.97619048,0.671772384,NaN,NaN,NaN,NaN
8.0952381,0.674907454,NaN,NaN,NaN,NaN
8.21428571,0.634040472,NaN,NaN,NaN,NaN
8.33333333,0.641573756,NaN,NaN,NaN,NaN
8.45238095,0.633699374,NaN,NaN,NaN,NaN
8.57142857,0.595417336,NaN,NaN,NaN,NaN
8.69047619,0.600143459,NaN,NaN,NaN,NaN
8.80952381,0.576611225,NaN,NaN,NaN,NaN
8.92857143,0.594271554,NaN,NaN,NaN,NaN
9.04761905,0.568854836,NaN,NaN,NaN,NaN
9.16666667,0.614059295,NaN,NaN,NaN,NaN
9.28571429,0.646085038,NaN,NaN,NaN,NaN
9.4047619,0.672570319,NaN,NaN,NaN,NaN
9.52380952,0.719145003,NaN,NaN,NaN,NaN
9.64285714,0.738320105,NaN,NaN,NaN,NaN
9.76190476,0.743848791,NaN,NaN,NaN,NaN
9.88095238,0.714659612,NaN,NaN,NaN,NaN
10,0.699474189,NaN,NaN,NaN,NaN
"""]
if __name__ == "__main__":
    main()
