"""事件锁定平均与试次矩阵  /  Event-locked trials   ·   event_board
同一时标下对齐试次热图、均值和逐点标准误
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_event_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低抖动   /   thermal   ·   首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。
  02  中等抖动   /   fusion   ·   首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。
  03  高抖动   /   bloom   ·   首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。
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
        "name": "低抖动",
        "x": "Time from event (s)",
        "y": "Response",
        "h": [
            "Time",
            "T1",
            "T2",
            "T3",
            "T4",
            "T5",
            "T6",
            "T7",
            "T8",
            "T9",
            "T10",
            "T11",
            "T12",
            "T13",
            "T14",
            "T15",
            "T16",
            "T17",
            "T18",
            "T19",
            "T20",
        ],
        "note": "首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。",
        "palette": "thermal",
        "rows": 151,
        "cols": 21,
        "seed": 2018393099,
    },
    {
        "name": "中等抖动",
        "x": "Time from event (s)",
        "y": "Response",
        "h": [
            "Time",
            "T1",
            "T2",
            "T3",
            "T4",
            "T5",
            "T6",
            "T7",
            "T8",
            "T9",
            "T10",
            "T11",
            "T12",
            "T13",
            "T14",
            "T15",
            "T16",
            "T17",
            "T18",
            "T19",
            "T20",
            "T21",
            "T22",
            "T23",
            "T24",
            "T25",
            "T26",
            "T27",
            "T28",
        ],
        "note": "首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。",
        "palette": "fusion",
        "rows": 151,
        "cols": 29,
        "seed": 1632071089,
    },
    {
        "name": "高抖动",
        "x": "Time from event (s)",
        "y": "Response",
        "h": [
            "Time",
            "T1",
            "T2",
            "T3",
            "T4",
            "T5",
            "T6",
            "T7",
            "T8",
            "T9",
            "T10",
            "T11",
            "T12",
            "T13",
            "T14",
            "T15",
            "T16",
            "T17",
            "T18",
            "T19",
            "T20",
            "T21",
            "T22",
            "T23",
            "T24",
            "T25",
            "T26",
            "T27",
            "T28",
            "T29",
            "T30",
            "T31",
            "T32",
            "T33",
            "T34",
        ],
        "note": "首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。",
        "palette": "bloom",
        "rows": 151,
        "cols": 35,
        "seed": 373316903,
    },
]
KEY = "event_board"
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
        x = D[:, 0]
        Y = D[:, 1:]
        if KEY == "event_board":
            a, b = panel(f, 2, 1, sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
            f.subplots_adjust(left=0.12, top=0.925, right=0.843, bottom=0.123, hspace=0.39)
            im = a.imshow(
                Y.T,
                extent=[x.min(), x.max(), Y.shape[1] + 0.5, 0.5],
                aspect="auto",
                cmap=cm,
                interpolation="nearest",
            )
            a.grid(False)
            f.colorbar(im, cax=f.add_axes([0.865, 0.557, 0.017, 0.343]), label="Response")
            mu = Y.mean(1)
            err = stats.sem(Y, axis=1)
            band(b, x, mu - err, mu + err, P[0], 0.23)
            trace(b, x, mu, 0, None, False)
            for ax in (a, b):
                ax.axvline(0, color=ink, ls="--", lw=1)
            axes_label(a, None, "Trial", "a)  Event-locked trials")
            axes_label(b, xl, yl, "b)  Mean ± SE")
        elif KEY == "time_dist":
            a, b = panel(f, 1, 2, gridspec_kw={"width_ratios": [1.6, 1]})
            f.subplots_adjust(top=0.776, wspace=0.29, left=0.113, right=0.97, bottom=0.157)
            lineSet(a, x, Y, h, trace, False, False)
            ix = np.array_split(np.arange(len(x)), 3)
            for i, j in enumerate(ix):
                vspan(a, x[j[0]], x[j[-1]], P[i], 0.1)
                z = Y[j].ravel()
                kdeShape(b, i + 1, z, P[i])
                boxGlyph(b, i + 1, z, P[i], 0.13, False, False)
            tickText(b, ["I", "II", "III"])
            b.set_xlim(0.5, 3.5)
            bounds = withPadding(Y, 0.125, 0.125)
            a.set_ylim(bounds)
            b.set_ylim(bounds)
            axes_label(a, xl, yl, "a)  Three operating phases")
            axes_label(b, "Phase", None, "b)  Pooled samples")
            f.legend(
                *a.get_legend_handles_labels(),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.973),
                ncol=6,
            )
        elif KEY == "drift_board":
            a, b = panel(f, 2, 1, sharex=True)
            f.subplots_adjust(hspace=0.386, bottom=0.122, top=0.906)
            z = Y[:, 0]
            win = 21
            q = x[win // 2 : -win // 2 + 1]
            mu = rolling(z, win)
            sd = np.std(np.lib.stride_tricks.sliding_window_view(z, win), axis=1, ddof=1)
            a.plot(x, z, lw=0.95, c=tint(P[0], 0.37))
            a.plot(q, mu, lw=2.1, c=P[1])
            band(b, q, np.zeros(len(q)), sd, P[2], 0.23)
            b.plot(q, sd, c=P[2], lw=1.6)
            axes_label(a, None, yl, "a)  Raw signal and moving mean")
            axes_label(b, xl, "Local SD", "b)  Variation over 21 samples")
        else:
            f.clear()
            a = f.add_axes([0.108, 0.175, 0.39, 0.642])
            b = f.add_axes([0.642, 0.595, 0.32, 0.264])
            c = f.add_axes([0.642, 0.155, 0.32, 0.264])
            u, v = D[:, 1:3].T
            velocity = np.gradient(D[:, 1:3], x, axis=0)
            accel = np.gradient(velocity, x, axis=0)
            color = a.scatter(u, v, c=x, cmap=cm, ec=grey, lw=0.22, s=17)
            a.set_aspect("equal")
            a.scatter(u[0], v[0], marker="*", s=116, color=P[1], zorder=5)
            axes_label(a, xl, yl, "a)  Path and start point")
            for ax, z, i, lab, cap in [
                (b, velocity, 1, "m/s", "b)  Speed"),
                (c, accel, 2, "m/s²", "c)  Acceleration"),
            ]:
                trace(ax, x, np.linalg.norm(z, axis=1), i, None, False, ls="-")
                axes_label(ax, "Time (s)", lab, cap)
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


def lineSet(ax, x, Y, h, trace, marks=True, show=True):
    for i, y in enumerate(Y.T):
        trace(ax, x, y, i, h[i + 1], marks)
    ax.set_xlim(x[0], x[-1])
    if show:
        legend(ax, 4 if Y.shape[1] >= 7 else min(6, Y.shape[1]))


def band(ax, x, lo, hi, c, alpha=0.2):
    return ax.fill_between(x, lo, hi, color=c, alpha=alpha, linewidth=0, label="_nolegend_")


def vspan(ax, lo, hi, c, q=0.12):
    return ax.axvspan(lo, hi, color=c, alpha=q, lw=0, zorder=0)


def withPadding(arr, lo=0.06, hi=0.12):
    y0, y1 = np.nanmin(arr), np.nanmax(arr)
    span = max(y1 - y0, 1e-8)
    return y0 - lo * span, y1 + hi * span


def rolling(y, n):
    return np.convolve(y, np.ones(n) / n, mode="valid")


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def boxGlyph(a, x, y, c, w=0.48, horizontal=False, outliers=True):
    v = np.ravel(y)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    gap = 1.5 * (q3 - q1)
    lo = v[v >= q1 - gap].min()
    hi = v[v <= q3 + gap].max()

    def line(u, z, **kw):
        a.plot(*((z, u) if horizontal else (u, z)), **kw)

    line([x, x], [lo, hi], c=c, lw=1.15)
    for end in [lo, hi]:
        line([x - w * 0.22, x + w * 0.22], [end, end], c=c, lw=1.15)
    rect = (
        Rectangle((q1, x - w / 2), q3 - q1, w)
        if horizontal
        else Rectangle((x - w / 2, q1), w, q3 - q1)
    )
    rect.set(edgecolor=c, facecolor=tint(c, 0.69), linewidth=1.35, zorder=3)
    a.add_patch(rect)
    line([x - w / 2, x + w / 2], [med, med], c=tint(c, -0.4), lw=1.95, zorder=4)
    if outliers:
        out = v[(v < lo) | (v > hi)]
        line(np.full(len(out), x), out, ls="none", marker="o", mfc="white", mec=c, ms=3.8)


def kdeShape(a, i, z, c, sign=0, w=0.38, horiz=False):
    grid = np.linspace(z.min() - 0.19 * z.std(), z.max() + 0.19 * z.std(), 160)
    density = sampleKde(z, grid)
    delta = w * density / max(density.max(), 1e-12)
    u = i - delta if sign <= 0 else np.full_like(grid, i)
    v = i + delta if sign >= 0 else np.full_like(grid, i)
    (a.fill_between if horiz else a.fill_betweenx)(grid, u, v, fc=tint(c, 0.52), ec=c, lw=1.15)


def sampleKde(x, q):
    x = np.asarray(x).ravel()
    width = max(np.std(x, ddof=1) * len(x) ** (-0.2), 1.0e-10)
    return np.mean(np.exp(-0.5 * ((q[:, None] - x[None, :]) / width) ** 2), axis=1) / (
        np.sqrt(2 * np.pi) * width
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
SAMPLES = ["""Time,T1,T2,T3,T4,T5,T6,T7,T8,T9,T10,T11,T12,T13,T14,T15,T16,T17,T18,T19,T20
-0.5,-0.160979826,-0.136968407,0.0725570369,-0.0595492952,-0.131169702,0.0816221449,-0.0870804294,-0.142114868,0.156093513,0.0171056118,-0.0672382362,0.1819252,0.0726856807,0.112376855,0.240354784,-0.156222966,0.0493921724,-0.0572792842,-0.181253432,0.0734885089
-0.49,-0.112640141,0.0319544544,-0.0801589973,0.0740827385,0.0361123533,-0.24410894,-0.126001529,-0.178976176,0.0639444526,0.056131737,-0.19445812,0.0249051646,0.0484654277,-0.118645995,0.0923181753,0.16272868,-0.137599961,0.329401422,0.0305614777,-0.149218796
-0.48,0.085936542,0.175410663,-0.0839059166,-0.114937991,-0.00560121063,-0.096937759,0.323591334,0.162862381,-0.14724005,-0.0927759994,-0.0767967928,-0.0177588021,-0.159930578,0.0679504688,0.128613659,0.172687277,-0.101228289,0.07142043,0.146770684,-0.0816324811
-0.47,-0.332338272,0.042981567,-0.19192749,-0.0458172952,-0.00858644156,0.055874695,-0.036465145,0.0275508741,-0.326548625,0.109889496,0.139132926,0.0410502694,0.00933024626,0.174076805,0.118800049,0.10844765,0.0649710989,0.108564552,-0.224791692,-0.250244835
-0.46,-0.250295395,0.119090335,-0.189407827,-0.20908986,-0.0314469173,-0.240950061,-0.17928247,0.00203103895,0.0912691599,0.0152229437,-0.269977225,-0.0355506788,-0.171533398,-0.0830636162,0.11783583,0.161521875,-0.11981211,0.182862431,0.135064909,0.215662395
-0.45,-0.196465958,-0.0230315432,0.207258711,0.202824448,0.0424980935,0.314009294,0.212182692,-0.0484773023,-0.14185454,-0.1357535,-0.0293814178,0.0294632271,0.0961206156,0.0358728646,-0.175447626,-0.0292483249,0.149789879,0.142585465,0.183988181,-0.112044262
-0.44,-0.00861635493,-0.0153642469,0.0351258132,-0.133965631,0.0472321467,-0.136064314,0.211320508,0.0010150734,-0.115145475,0.0247293548,0.332998651,0.182743153,-0.0738296514,-0.0145061164,0.0398394416,-0.116423933,0.0519616317,0.0220566824,0.13044582,-0.0042476717
-0.43,-0.0394697771,0.164109827,0.132007334,0.064146941,-0.0465249336,-0.0432811162,-0.105125717,-0.053483162,-0.0554304524,0.0510732592,0.11026281,-0.0853608085,-0.0479660646,0.0824369176,-0.0908895473,-0.00839857688,0.29717947,-0.199182541,-0.0815443627,-0.0307118009
-0.42,0.202964541,-0.0815366275,0.1021323,0.239851766,0.0250554822,-0.131818018,-0.0922207942,0.0362586742,0.0235638256,-0.0233491623,0.0338819051,0.0120464053,-0.0846040429,0.0268316517,-0.0775826601,0.0308727163,-0.0761978096,0.167556673,0.0393803446,-0.206762333
-0.41,0.166031591,-0.0367849512,0.14395934,0.105429421,-0.00941688411,-0.305395737,-0.230196653,0.20467633,-0.0901864148,0.0819980876,-0.00352722942,0.181444652,0.00220432928,0.195411048,-0.178282667,-0.0563604569,0.0767131548,-0.257026645,0.186392148,0.0291482743
-0.4,-6.83085407e-05,-0.057500785,-0.267437916,-0.0302527365,0.207483969,0.11517619,0.0466071433,0.152349095,0.068708193,0.0887096438,0.129440793,-0.0539967429,0.0829894768,-0.150583821,0.0553804699,-0.0472551357,-0.0310969733,-0.0642968359,-0.143841393,-0.163020467
-0.39,0.185079631,0.00388172696,0.0474535346,-0.0539607381,0.105424598,-0.0714312145,0.361662915,0.169803018,-0.0924023897,-0.154450147,0.104536997,0.133236302,0.185343542,-0.161049184,0.0105469841,-0.097830696,-0.118712367,-0.112624672,-0.03939185,0.118823608
-0.38,-0.00743978322,-0.0541309492,0.036592734,0.0214744798,-0.0974820814,0.229732526,-0.227281745,0.141632799,-0.090935908,-0.122501002,0.0204194937,-0.0258563847,-0.113976698,0.345334098,-0.138322142,0.113660185,0.146671668,0.227487315,0.273811564,0.0826195403
-0.37,-0.171188935,-0.0220608466,-0.0200168039,-0.0909887732,-0.175340243,0.245070145,0.159728249,-0.0694257876,-0.0360300099,-0.0869845877,-0.135924601,0.0151982044,-0.196143127,-0.0663831592,-0.255725343,-0.260597415,0.13182844,0.238354519,0.332235861,0.0188655048
-0.36,0.110101589,-0.0686479556,-0.293174733,-0.0564449054,-0.0468400259,-0.0184703619,0.0885546195,-0.0410788207,0.21026107,-0.0186260289,0.108746662,0.166926746,0.0795663877,-0.132857277,-0.0177820931,0.0669089814,0.124951818,0.0811532973,0.0555213747,0.0570808953
-0.35,0.10875149,-0.0399644462,0.169020851,-0.105427515,0.16366856,0.0674590591,0.0616499608,0.241129565,0.288436517,-0.0471419774,0.244401814,-0.227630177,0.146267053,0.000983866734,-0.154871057,0.1065621,-0.0792087954,0.00529717784,-0.0488022648,-0.0229033179
-0.34,0.0514172429,0.0853084988,-0.101509165,-0.0641815392,-0.130140158,0.176587183,-0.0561794694,0.110318025,0.15655348,0.146431969,-0.148543951,0.100092522,0.105297775,0.109970761,-0.0129677344,0.0422890946,0.176206341,-0.116817389,0.100677062,-0.183902714
-0.33,-0.0469020773,-0.0298608271,-0.124197447,0.291143863,-0.0878677559,0.00600298162,-0.0196893893,0.0250017168,0.0631558491,-0.110375518,-0.0640038813,0.0882772485,0.057598331,0.0364906157,-0.0148767825,-0.243147248,-0.0594581237,0.225209705,0.0693700612,-0.0495996962
-0.32,-0.0537949475,-0.0126054345,-0.131904918,0.0402637868,-0.0681846706,-0.0512954915,0.102370257,-0.134245907,0.0928214537,0.101144807,-0.0191261445,0.0595063229,-0.22277393,-0.0555336853,0.0602141638,-0.0184821692,0.0185784785,0.16212504,-0.123872421,-0.116119638
-0.31,0.0143743054,0.213370209,-0.0651387635,0.0719098865,-0.0722111647,0.169876655,-0.298696242,0.0940939515,-0.116016102,0.0741772554,-0.0778027399,-0.0788891434,0.176540531,0.110563193,0.0492171074,-0.0270089665,-0.0390194704,0.0554408403,0.258503425,-0.25790229
-0.3,-0.00657807691,0.164421679,-0.197491315,-0.0214749604,0.151960954,0.0113776789,0.020914503,0.0641853452,0.220673494,-0.394602417,0.121654984,0.402890922,0.104220723,-0.0387598713,-9.3432181e-05,0.0805946507,0.091363931,0.0927806028,-0.042432884,0.308646625
-0.29,0.124033992,0.169654442,0.0939596267,-0.0650438624,0.0644617221,0.248732585,-0.0406867309,-0.13176586,-0.0512575886,-0.0548529769,-0.16311662,-0.0335957674,-0.0176253364,-0.113931568,-0.177091718,0.150587281,-0.147495562,-0.272189403,0.129649181,-0.0281362049
-0.28,0.0752345481,0.0531245809,0.0215323514,0.121017549,-0.0460661618,-0.296682616,0.000286584976,-0.0310114681,-0.0434082065,-0.133489411,-0.0193402293,0.138663392,0.0822536574,-0.317391699,0.0522757813,0.0154143788,0.131838674,0.0787874243,-0.071613765,0.196559886
-0.27,-0.272156618,0.00989565562,0.0408232093,0.0184017107,0.297671038,0.307848148,-0.00236109049,0.0155274444,-0.0653871548,-0.134403037,-0.225566158,-0.00754659536,-0.209378671,-0.00466192153,-0.179808086,0.0381805949,-0.258172969,-0.151593127,0.182287551,0.194440722
-0.26,-0.114975736,0.0109824826,-0.00617710963,-0.192873096,-0.18416744,0.123091291,-0.0885472945,0.0886411316,-0.100899829,-0.0119293194,-0.0318353869,-0.157535946,0.289546693,0.00360452696,-0.0206834708,-0.150017567,0.0712884617,0.192808189,0.0731184311,-0.211225095
-0.25,0.292537718,0.0404770091,0.117637528,-0.0882385764,-0.113395917,0.0876240697,-0.199821531,-0.208340088,-0.00972073902,0.0164660433,-0.0806345259,-0.185232047,0.091548645,-0.0326009664,-0.151648537,0.0494968133,-0.0356337901,0.0606689073,0.107376932,-0.188177224
-0.24,0.0307370108,0.0188889719,0.0692533725,0.16556508,0.152530104,0.144940577,-0.046492477,0.0110774828,0.135853406,-0.114179034,-0.186657847,-0.0257111244,0.204599806,-0.112866444,-0.26183288,0.253313609,-0.0792245794,0.0501252746,0.117916251,0.214383385
-0.23,0.0115316563,-0.212500998,-0.103881179,0.148919305,-0.0759658023,-0.179935568,0.056204207,-0.0568268614,-0.184124383,-0.134723249,-0.092107124,0.0324640889,-0.191040919,-0.204494245,0.172336406,0.209510403,-0.0269605614,0.0342861844,-0.023220515,-0.038019564
-0.22,-0.0414169579,0.0388718546,0.135532536,0.016183349,0.217146209,-0.195220053,0.161367332,0.061376711,0.0352071621,-0.166051522,0.165271957,-0.00933579307,-0.0170196723,0.0265284787,-0.115008458,0.0578699357,0.0204498687,0.0262823744,0.00693781238,0.0331650838
-0.21,0.242372574,0.101562223,-0.138115039,0.071291585,0.0750104026,0.13001875,-0.0457733228,-0.0907391956,0.428250866,0.169221137,0.0280592073,0.283741732,0.108852953,0.10461077,-0.171682349,-0.266061175,-0.129773145,-0.0730378944,0.043900327,-0.0174167104
-0.2,-0.0315098341,-0.0625492875,-0.167498199,-0.00513833413,-0.373057774,0.0486070193,0.074745078,0.10477985,-0.0169751088,-0.113137795,-0.0441351108,0.108191196,0.0177190238,-0.262696186,-0.1518259,0.0750211736,0.13548675,-0.140629357,0.132465938,0.00968612122
-0.19,-0.0691321233,0.0244264622,-0.0507629104,-0.0105521678,0.0016374369,-0.171241617,-0.225484149,-0.00333178723,0.0465170661,0.114929368,-0.0552618665,0.135720111,-0.0949330904,-0.0320991157,0.0201737986,0.0379144052,-0.0194457625,0.190633478,0.185549734,-0.16603066
-0.18,-0.0628408306,-0.102405693,-0.153086595,-0.102005213,-0.0844430259,-0.127274869,0.00174932065,-0.0862768458,-0.0528289116,-0.0330814457,0.0981063886,-0.0347069711,0.151157896,-0.241304784,-0.0279781932,-0.0200311235,0.0988210143,0.303294019,0.221955848,-0.0398844699
-0.17,0.0356080336,0.0161966069,-0.0337796117,-0.00585324293,0.0295620656,0.0739043285,-0.00585177854,-0.0181866655,0.12376006,-0.151534779,0.138412666,0.231084651,0.0178746523,0.27916053,-0.0071622242,-0.252406356,-0.13221185,-0.0882328041,-0.00213038127,0.114728175
-0.16,0.0244311911,0.0623747912,-0.00530641321,-0.00615845159,0.185670789,0.185766918,0.00570054566,-0.053219137,-0.0102338363,-0.0153974657,-0.00353422891,-0.0307575431,0.192406694,-0.122775003,0.167424754,0.0694300322,-0.113928765,0.0842703202,-0.0448883592,0.00766329724
-0.15,-0.142851424,-0.311475504,-0.0385817633,0.164795161,0.162081533,0.0674818547,0.0206290335,-0.0851418247,-0.0690427495,0.276744094,-0.0262512686,0.000925737904,-0.0767580502,0.0866695038,-0.309468441,-0.152877897,0.169510873,-0.101913544,0.0164861321,-0.118899452
-0.14,0.136955325,0.0669413753,0.0763194385,-0.125999284,0.0930299012,0.162229194,-0.203039827,0.0740879234,-0.0304930396,0.140426679,-0.0300708719,0.0518192754,0.17087357,0.0567189481,-0.113357579,0.240095154,0.105955696,0.0272462298,-0.129561167,0.123532763
-0.13,-0.00376145123,0.130339042,0.413222656,-0.13926468,-0.017112029,0.123695113,-0.11787449,0.0831600547,0.266947256,-0.271646047,-0.124691734,0.120515189,0.00760620701,-0.0127294246,-0.212649456,-0.032243812,0.264361776,-0.0194201096,0.0132194219,-0.0964615373
-0.12,0.00441236084,-0.0901317592,0.120228523,-0.369550551,-0.0350587665,-0.160218016,-0.0781620612,-0.0521499575,0.126083837,-0.0191165051,0.00659450481,-0.0201958547,0.0937832399,0.0797506863,-0.343412059,-0.262873122,-0.0434787506,-0.0845502103,-0.171535103,-0.0261987935
-0.11,-0.0311786289,0.222154333,-0.190951365,-0.083809723,0.105370521,-0.0611285719,-0.133296688,-0.0686144098,0.00549987144,0.131502905,-0.132209045,-0.0150549032,0.0610205578,0.0626307383,0.105863048,0.069876081,0.0838883,0.227741668,-0.0889450578,0.175487227
-0.1,0.13756476,0.0447752763,-0.118664518,0.0558026682,0.031503315,0.0101554621,0.137765271,0.157433327,0.0500538633,0.171865419,-0.180410286,0.152628882,0.156137213,0.0372496899,-0.0684700591,-0.136496904,0.0327483752,0.0535475532,-0.147829512,-0.146421742
-0.09,-0.150632404,-0.298073209,-0.016760577,0.0982848479,-0.295655475,-0.161093783,0.178359892,0.00276899197,-0.111324247,0.177582896,0.160315316,0.063288076,0.0755802749,0.207129161,-0.160496946,0.0265055924,0.149111502,0.00975779153,0.14138571,-0.0683095132
-0.08,0.139921236,0.22061149,-0.102295713,-0.0428546772,-0.191805589,0.121978484,0.0416284366,-0.336378038,0.0293119365,0.0704666509,-0.134356746,0.137443329,0.232298852,0.192669684,-0.149166028,0.351184636,0.134782254,0.144868783,-0.107448795,-0.0263789571
-0.07,0.143694277,-0.175006087,-0.00343007624,-0.0889252434,-0.0942045612,0.0997869393,0.0289201194,0.168402072,-0.158664093,0.0542165382,0.13052845,-0.24376652,-0.0511341628,-0.115074752,0.194379909,-0.308681618,-0.105217183,0.0535064963,-0.00587870673,-0.0500464156
-0.06,-0.0490305151,-0.172974017,0.096366468,0.162179801,0.102603371,-0.0685287425,-0.211461615,-0.00681801502,-0.0678193323,-0.253585452,0.0883969887,-0.116289733,0.190563698,0.121896775,-7.50429287e-05,0.0370941038,-0.103316262,-0.0388914151,0.0199576599,-0.0762870762
-0.05,0.0135667857,-0.0978919424,0.18626623,0.133583198,-0.0287269452,-0.111382884,-0.0215107661,-0.142283299,-0.0109717654,0.124077969,-0.139268961,-0.0569558275,0.126157436,0.183004182,0.136267531,0.104879585,-0.0443060709,0.121438144,0.0644483873,0.0765955082
-0.04,-0.156529802,-0.182610277,0.339166538,-0.125728352,-0.0625889405,-0.0144493566,0.0690205796,-0.0239721067,0.0820162365,0.0636305526,0.0320414216,-0.219588081,-0.0791856205,0.141201897,0.151264141,0.0838339743,0.290440146,-0.0556720863,-0.159808312,-0.0433391173
-0.03,-0.126557621,0.437851623,-0.144671664,-0.145592216,0.0188561085,-0.13430504,-0.0358389272,0.0827444927,0.119606147,-0.0300694245,0.126561873,-0.00669270505,-0.204955364,0.172415986,0.0462036676,0.000956177998,0.131762458,0.128967541,0.089950658,0.0618476033
-0.02,0.229660762,-0.0021818767,-0.238125233,-0.0765782747,-0.0358541398,0.245462147,0.0627447337,-0.0598551624,0.0902990174,-0.216073014,-0.0319730661,-0.0707827894,0.158711975,-0.154805424,0.0414930481,0.0091303787,0.128420266,-0.105682523,-0.0581311635,0.10312654
-0.01,0.375069672,0.110556526,-0.0178032788,0.0200539435,0.103734248,-0.139870794,0.279710512,0.0359652859,0.0640237086,-0.230516442,-0.169853636,0.12995558,-0.00528052135,-0.0384737006,0.0053152671,0.02413658,-0.108217363,0.125426266,0.0374344804,0.0115209093
0,-0.0980094107,-0.334998632,-0.100107103,-0.0380593143,-0.0281624116,0.0591631279,0.0487617055,0.0330135169,0.252084923,0.342549811,0.198240319,-0.0914898405,-0.127162974,0.0272030959,-0.0115351612,0.364226095,0.127742906,0.182609362,0.132375023,-0.171861139
0.01,-0.237631292,-0.0974035597,-0.0432144821,0.214243496,-0.0448081914,0.00252621868,-0.0354746979,0.158967402,0.0687124617,0.169535064,0.026762061,-0.0237225967,-0.0868943439,-0.0231477487,-0.125936567,-0.0858914706,0.0713150674,-0.274848281,0.14087913,0.0188934975
0.02,-0.124423883,-0.120289251,0.180056803,-0.162340708,0.229882581,-0.14696525,0.0755892152,0.136936854,-0.0374499422,0.0299335386,0.123218231,-0.202486864,0.118162448,0.0732688891,0.144045391,0.149622876,0.0845410975,0.164902801,0.0242192117,-0.00912916659
0.03,0.0849086417,-0.103879736,-0.225577708,-0.00505470338,-0.0861863787,-0.0564194219,0.189058966,-0.101779512,0.0368422592,-0.23702037,-0.0552816332,0.035564642,-0.0761539861,0.257558191,-0.0217600737,-0.00593004624,-0.118574652,0.258758398,0.201974871,-0.123043554
0.04,-0.189798317,0.220511293,0.207076309,0.183385765,0.0558862264,0.27341443,0.0658707645,0.207953687,0.379650866,-0.273952253,0.0722646463,0.186535675,0.00813848385,-0.163623916,0.0836728293,0.164299725,-0.136262226,0.0400196916,0.246737536,0.0107077817
0.05,0.386060216,0.104077429,-0.1179037,0.0630804104,0.125238523,-0.125031187,0.165987144,-0.0657385792,0.225302435,0.139986538,0.319628239,0.0326235015,0.156322879,0.118539715,0.103148759,0.308392689,0.247139613,-0.0992098308,0.334198909,0.116921514
0.06,-0.197785258,0.0925863337,0.00858324787,0.0293936381,0.299509143,-0.195351257,0.237867092,0.365149732,0.0725493295,0.130077727,0.0531420213,0.158403142,0.0161329372,0.0950423322,0.102437583,0.141748385,0.22093123,-0.0750505989,0.218700125,0.103451743
0.07,-0.0580831339,0.130781281,0.452212853,-0.411258913,0.264963045,0.11301842,0.434803472,0.111578646,0.222126988,0.11960959,0.139982803,0.103618691,0.29524761,0.113671468,0.135562183,0.597500366,0.00948510817,0.125087496,0.384555997,0.108849662
0.08,0.224789422,-0.0342465958,0.00187649062,0.147717744,0.517181648,0.11351696,0.231595196,0.563523425,0.386340399,0.0162002705,-0.221973557,0.214155409,0.124259455,0.0579592853,0.21665462,0.646066412,0.00721355527,0.321761484,-0.0115374744,0.189962747
0.09,0.152895213,0.197880263,0.145336569,0.0106677929,0.43896764,0.143183543,0.420359364,0.440506915,0.25048806,0.488330205,0.430296794,0.0302549829,0.10323801,0.1582434,0.274344364,0.194224655,0.189577779,-0.157595537,0.458358212,0.308887024
0.1,0.0730462492,0.209081643,0.221363807,0.395550729,0.312333589,0.332191585,0.315031794,0.180837905,0.444958389,0.398136822,0.486584571,0.258396485,0.0820803671,0.266353009,0.0278655428,0.249228688,0.146791045,0.084588338,0.473690563,0.050595123
0.11,0.230525281,0.34269386,0.083504979,0.161786494,0.354532949,0.298276545,0.735180348,0.735968413,0.589715252,0.385138913,0.209517032,0.332224901,0.304214964,0.380235733,0.142857777,0.532289228,0.303830444,0.247157202,0.454480482,0.241338769
0.12,0.273834298,0.373594286,0.323268143,0.126010979,0.634302433,0.216539506,0.302811166,0.642685467,0.675431062,0.483522222,0.378165909,0.245436072,0.0461791135,0.23793596,0.468548399,0.413674993,0.31930414,0.455444049,0.326478762,0.375722412
0.13,0.436462099,0.206773125,0.476350547,0.374965427,0.63381296,0.179421191,0.633125656,0.784304104,0.301297439,0.635893281,0.838297128,0.451451666,0.303666985,0.670322944,0.308855463,0.586708655,0.341082122,0.0679305353,0.693891853,0.281100152
0.14,0.598937332,0.643156964,0.296537057,0.621728655,0.72697673,0.218737064,0.619042702,0.833982366,0.674312548,0.532727564,0.421460212,0.504955042,0.102082433,0.377692303,0.474826689,0.623645917,0.456071468,0.398487486,0.59455455,0.428010985
0.15,0.634858532,0.383034859,0.499646247,0.576983992,0.720139566,0.321430448,0.916475944,0.944640699,0.66137369,0.596445071,0.466409138,0.436051486,0.189087202,0.80253772,0.46986344,0.708438538,0.553809156,0.534076085,0.753998142,0.456165803
0.16,0.752821354,0.896654034,0.503921397,0.696756906,0.603815945,0.521919031,0.880649956,0.927731994,0.644922659,0.71013122,0.479864152,0.616772818,0.454727989,0.526256819,0.493053738,1.10563047,0.418017773,0.593000458,1.06676566,0.864385487
0.17,0.663768687,0.639170382,0.889684025,0.636003957,0.740995396,0.533114201,0.945426015,0.898111756,0.715769589,0.662196625,0.4618268,0.340646391,0.487213007,0.797247581,0.516296363,0.864233021,0.912613001,0.383322936,0.84430943,0.853669111
0.18,0.744227565,0.928460969,0.710116118,0.644346686,1.01264984,0.475327188,0.926043342,1.09618018,0.951533625,0.632577244,0.621032166,0.84153768,0.875780011,0.716943712,0.582877861,1.21760617,0.586199104,0.532017348,1.12429705,0.765383784
0.19,0.613061659,1.02003273,0.975863807,0.488156484,1.0857464,0.921136162,1.0111785,1.07307253,1.13293536,0.808495147,0.652665844,0.624759223,0.705859655,0.687889676,0.718328892,0.981594742,0.62565122,0.61857056,0.860885415,0.583299387
0.2,1.03368389,0.900243008,1.16740182,0.814743804,1.01853645,0.713081482,1.01851302,0.785686277,0.707173618,0.882707427,1.05034135,0.872286913,0.493182269,1.12175019,0.807061143,0.870734213,1.05556537,0.823027049,0.710547098,0.692425643
0.21,1.06036791,0.987076966,0.982394359,0.628191645,0.90809937,0.838529678,0.808672566,0.981529594,0.929857096,0.958270833,0.863426162,0.924832262,0.666916968,0.848345154,0.78412873,1.1331814,0.779933248,1.1717518,0.980841016,0.930195282
0.22,1.09471698,1.0849742,0.856091415,1.1608833,0.894358239,1.19668576,0.839716715,1.01250987,1.14178253,0.931452789,0.772178692,1.17922058,0.917515704,0.892302847,0.942201278,1.03158507,0.967559556,0.870851483,1.15646726,1.01301269
0.23,1.29433856,1.26508932,0.934097325,0.907246286,1.20338548,0.852921664,0.747198128,0.946893318,0.817438901,0.880979705,0.843891654,1.11824379,0.771995908,1.26890882,0.874385614,0.784523743,0.974440516,0.901855461,0.884790375,0.938443492
0.24,1.0119801,0.93819647,0.841587249,0.793485478,0.955720426,0.911747397,0.889118246,1.02341222,0.789741259,0.619772469,0.769711857,0.939707447,0.641523256,0.977383588,1.20976666,0.871741715,1.08523096,1.17495982,0.83963661,0.906287305
0.25,1.2054174,0.949479628,0.835968208,0.732004396,1.07916676,0.983139062,0.726903834,0.801375396,0.806085795,1.08421904,1.08489714,1.015666,1.08350472,1.06138514,1.26179162,0.911231145,1.10570489,1.02243332,0.501496754,1.19084037
0.26,0.993591367,0.976168677,1.213737,0.837254988,1.02013978,0.854164274,0.896659849,0.935399921,0.874263846,0.931475639,1.03526486,1.02024501,1.03825833,0.825381164,0.753897203,0.889738074,1.23647569,1.01471874,1.09208669,0.926772647
0.27,1.05125017,0.908490021,0.907425961,0.966445544,0.980500092,0.987391286,0.470222909,0.937261397,0.676741176,0.753705661,1.12249259,0.917603735,1.05184554,0.864217116,1.29149572,0.995761605,0.845955209,1.16073107,0.667527416,1.15054776
0.28,0.811750259,1.12471445,0.714333465,0.774048329,0.700828046,0.784069117,0.571640459,0.783411506,0.526030914,0.602045012,1.082521,0.801086685,1.04394846,0.913002531,0.749472428,0.649736816,1.27520989,1.01568975,1.11016281,0.615765984
0.29,0.840504909,0.641344006,0.816835642,0.8869537,0.948078684,0.961485441,0.504278936,0.530570561,0.876811542,0.853912262,1.0842649,0.9678727,1.03967217,0.649533824,0.980990642,0.805432483,0.699850703,0.901207881,0.735509565,1.09532249
0.3,1.08758045,0.773921875,0.959704746,1.03153373,0.77004997,0.758970566,0.507779788,0.450972831,0.784161408,0.676757434,0.804738874,0.609046527,0.84896661,0.536916925,0.867274692,0.372020448,0.938424648,0.747261704,0.591832536,0.728509854
0.31,0.706657527,0.720439489,0.800386968,0.867745383,0.708019699,0.808928308,0.50237917,0.23512456,0.52282531,0.765929774,0.879411925,0.920768854,0.90854056,0.691408705,0.813999855,0.235822182,0.621565152,0.906725223,0.318385193,0.630925541
0.32,0.665878277,0.620309597,0.554908028,0.9214145,0.318569452,0.801269933,0.00690722879,0.620480598,0.415589883,0.526411761,0.90978829,0.394879533,0.879408103,0.630162741,0.449239382,0.387906515,0.900867731,0.681752813,0.646787825,0.702949948
0.33,0.436990582,0.6945794,0.656994259,0.518675472,0.359603057,0.814477496,0.395443029,0.321455953,0.621252137,0.442177319,0.701875824,0.483798516,0.79128612,0.342525503,0.874958687,0.256552901,0.61093768,0.502778441,0.610596762,0.643401515
0.34,0.555919343,0.324328016,0.508732469,0.910866929,0.399060097,0.428957949,0.23660379,0.265734521,0.435179454,0.416435693,0.902609415,0.49895475,0.857215934,0.427627943,0.554109172,0.0550837156,0.771213922,0.506115797,0.379345755,0.403806497
0.35,0.258035635,0.298962555,0.307312838,0.385683156,0.409798988,0.627946449,0.309473991,0.244832133,0.282837677,0.473191689,0.534457864,0.626795471,0.679365639,0.367506818,0.636531118,0.45075184,0.729670223,0.462868426,0.38482278,0.298777747
0.36,0.512050332,0.299866134,0.666963051,0.70797084,0.0520067528,0.506419088,0.296070363,0.151130471,0.208914004,0.425453588,0.163567298,0.247953614,0.721525645,0.186095648,0.350311764,0.181202035,0.149632742,0.526005371,0.440692858,0.345667461
0.37,0.435630261,0.165687281,0.299469545,0.373173578,-0.0116051584,0.528116292,-0.123925061,0.251412237,0.112186261,0.295812417,0.498014778,0.19748271,0.397900475,0.268884636,0.459882027,0.205006289,0.436709091,0.518125396,0.202602388,0.147880513
0.38,0.207322061,0.406964771,0.050989932,0.357513696,0.203458175,0.702356784,0.424882372,0.250191995,0.0631052053,0.100713444,0.485778069,0.420461412,0.313501734,0.290797638,0.449154648,0.148010814,0.183727174,0.148239158,-0.0813160294,0.0425176814
0.39,0.171316086,0.278398664,0.241790534,0.2489458,-0.22769907,0.361204956,0.142096711,0.125169195,0.124844742,0.0548893799,0.30757318,0.50061847,0.551154205,0.0718401158,0.173055499,-0.0967114502,0.212148089,0.324737143,0.30874305,0.0689622773
0.4,0.272043549,0.368693139,0.0310704401,-0.0467787283,0.0376354555,0.225916112,0.190006407,-0.0565384231,-0.230130536,0.320628109,0.43230054,0.110867235,0.458896448,0.113187036,0.136554892,0.0450011764,0.198282875,0.15642,0.134464346,0.0320927825
0.41,0.0963236258,0.299206448,0.323144575,0.0518194681,0.127594731,0.259331434,0.0363083819,0.00411746566,-0.20833023,0.233707086,0.175285756,0.122795154,0.349487312,0.388454648,0.291675877,0.327681522,0.206061438,0.12235844,-0.00495336824,0.13515594
0.42,0.19392437,0.231674926,0.173014894,0.0211747859,-0.0766494575,0.156922724,0.122581513,0.00637682661,0.144909232,0.250454379,-0.194128724,-0.0325356443,0.149297889,-0.0603136575,0.165166691,0.0539335351,0.216928198,0.00566413397,0.0980810634,0.0742214366
0.43,-0.0541036526,-0.038923167,0.413780204,0.13450636,-0.00689568656,-0.0350010607,0.0284617963,-0.272700296,0.00911331441,0.174949338,0.131110292,-0.0175049308,0.0998520806,-0.0182736424,-0.0577489397,-0.00221680267,0.224449716,0.24905959,-0.0069711967,0.194702066
0.44,-0.0911204259,-0.117845701,0.0278475526,0.00873197165,0.0625108155,0.0969767977,0.00452676438,0.0782525755,-0.0796821257,0.173290216,0.0511605618,0.0311228755,0.074454982,0.124400091,0.0768112104,-0.0753300868,0.00813746041,-0.0810246703,-0.091238782,0.207113362
0.45,0.312309313,-0.00409964295,0.0585228914,-0.0873349101,-0.184391898,0.250557261,-0.121521911,-0.0255544903,-0.0331585603,-0.114714349,0.24042734,0.0929886237,0.0550065286,0.0763956799,0.0755700773,0.156182961,-0.0969682666,0.172644225,0.105907644,-0.00806951282
0.46,0.12947157,0.118077363,0.108154815,0.0121850356,-0.13769668,0.215299738,-0.122613067,0.0967405567,-0.260636204,-0.0556151399,0.120837202,-0.0324057814,0.296267404,0.0565639835,0.253698688,0.0969846558,0.0491946698,0.310664084,0.0328056277,0.10381907
0.47,0.260128938,0.323705794,0.0520474451,-0.0201411905,-0.0886864327,0.0422406364,0.100915772,0.078658464,0.0425271236,0.0780060039,0.257397273,0.250780041,0.0976251168,0.0591105257,0.40232979,0.158010956,-0.0477732113,0.221568102,0.277002486,0.0430530102
0.48,0.0815403347,0.133293018,-0.0869946578,0.154323219,0.108400558,0.241160227,0.0718932362,0.068531848,-0.0538431995,0.0969784724,0.0366193368,-0.0487696023,-0.0123868978,-0.213130792,0.0165244524,-0.0424945237,0.164379945,0.197366895,0.0614297435,0.114346402
0.49,-0.00558856266,-0.307390434,0.065371022,-0.0385549608,0.105526926,0.130502913,0.0145352518,-0.234445752,-0.0917264948,0.111948792,-0.0403876186,-0.0397862082,-0.178702133,0.107329673,0.0304781121,-0.114245711,-0.198420436,-0.0414900875,-0.134896357,-0.246874619
0.5,0.135856849,-0.159692535,0.201795909,0.143387055,-0.023974881,-0.22146412,0.146884763,-0.0147809373,0.0676707963,0.0893727483,0.0263428804,0.141629606,-0.0734576154,-0.054127638,-0.0272009368,-0.231116189,-0.186502601,-0.20449107,-0.236956231,-0.118193297
0.51,0.0255681751,-0.242308587,0.122236006,-0.05101764,0.0556306216,-0.0846370968,-0.173918975,-0.168744355,0.0355020875,-0.0544781282,0.257189985,0.138089679,-0.194246816,0.161445536,0.0429491216,0.313581359,-0.0720030714,0.0865969283,0.0514624032,0.0996113645
0.52,0.0236501394,0.0421095493,0.148710101,0.234759916,0.0684770723,0.0239043968,-0.0496382101,0.0567475957,0.0234010031,-0.0736372008,-0.0401266724,0.0140466137,-0.0791925349,-0.194407415,-0.0250654819,-0.162121411,-0.0394007306,0.195378054,-0.33647488,0.0297904161
0.53,0.163337927,0.159570122,0.162735711,0.15129984,-0.171637908,0.157317101,-0.248814335,-0.0757487524,0.12390467,-0.0725250345,0.124999693,-0.0299451637,0.0971579923,0.168448775,-0.140378344,-0.117998991,-0.091143008,0.147201765,0.131155239,0.00227452549
0.54,0.0231250158,-0.0594179165,-0.0108198008,-0.0712460971,0.0631734571,-0.0771872165,0.0665627143,-0.332409327,0.0171278264,0.128149587,0.0356992754,0.0625081197,-0.00380058621,0.149686918,-0.0301899456,0.114356834,-0.0690753208,-0.00211231432,-0.119126516,-0.0963114433
0.55,-0.0337316255,0.24969351,0.0322171113,0.0924080757,0.209531291,-0.0166592359,-0.0858350998,0.0155848086,0.17888841,0.0113689985,0.102476858,0.0343279873,-0.230099938,0.142168442,0.104723806,0.0112417204,-0.0502959295,-0.124309673,-0.00302458291,-0.328646036
0.56,-0.0813973189,0.170097014,0.0741528827,0.0767097644,-0.0368089977,0.190347187,-0.0311319683,0.00171047853,0.00986257115,0.250033971,-0.160279787,-0.27173532,0.224494657,0.0360806268,0.0542882581,-0.0236190393,-0.133695035,0.011086854,-0.295604833,0.211523523
0.57,-0.0767503614,0.0534820027,-0.132278019,-0.105431186,-0.108069098,-0.242362067,0.0936528096,0.0823610453,-0.277095468,0.094745128,0.197963716,-0.0170336197,-0.0116842827,-0.0676347343,0.147970869,-0.243623208,0.106309712,-0.0337482672,-0.112226374,0.262382921
0.58,-0.118659895,-0.000444916325,0.163245386,-0.0470005982,-0.0872465765,0.275809999,0.0683139155,-0.194809316,-0.0661986522,0.0629310263,-0.085355429,0.0701709616,0.162334135,0.0261064002,-0.240535795,-0.0801145861,0.0506911909,-0.284043519,0.030288183,-0.0019360972
0.59,0.165662577,0.27074976,0.0669815762,0.143915336,-0.0752398987,0.147851693,-0.0629274566,0.0856819399,-0.0246906437,0.162033596,-0.182910525,-0.101120473,-0.0352050144,0.00275931786,0.0921719787,0.102671374,-0.135556341,0.154045016,0.252194131,0.0669407915
0.6,0.129167413,-0.304608159,0.131255924,-0.059565007,-0.0302200085,0.187216303,-0.297061033,-0.27997516,0.170035915,0.105267953,-0.124912951,0.138792178,0.160063223,0.0264019467,0.167653699,0.129399727,-0.140342608,0.229582849,-0.00754225493,-0.116785369
0.61,0.186064568,-0.16298441,-0.0196268425,0.199034607,0.044359977,0.00359441467,-0.171871791,-0.0406613135,-0.194797339,0.110510643,-0.0272041596,-0.338729307,0.127209123,-0.0512243686,-0.0252114756,0.0521048016,-0.0549148986,-0.0859810765,0.0149664569,0.068177046
0.62,-0.0681825819,-0.120838279,0.149177655,-0.311098156,-0.318127603,-0.0208541244,0.119163214,0.0469896908,0.115992377,-0.035549599,-0.114638618,0.0153863463,-0.0792391082,0.184549834,0.0532168163,0.145364598,0.104073198,-0.0499711201,0.113490819,-0.116699116
0.63,-0.112396819,0.135744071,0.0753375854,-0.0781860438,0.154165427,0.109510955,-0.0633900397,0.0814353709,-0.178267928,0.100473828,-0.0519057479,-0.0406005925,-0.0961878163,-0.0364728369,0.204564334,0.00715647072,-0.00676907396,-0.179279331,0.0276247772,-0.247241594
0.64,-0.0776333965,-0.0582042107,-0.0784914101,-0.0697240545,-0.045069289,0.149433954,-0.248276845,-0.0557951633,0.24309561,0.119510173,-0.00138045379,0.165759141,-0.00332053936,0.00102392323,-0.080702581,-0.301771764,-0.0451864602,0.111190004,0.110163249,0.122625784
0.65,0.0142583517,0.0478800567,-0.143282181,-0.0333494029,0.286534716,-0.20069071,-0.0941158613,0.375118437,-0.167975836,-0.0466541465,0.18094536,-0.015165084,0.222466327,-0.0782687668,0.0468092713,-0.118790913,0.0588588491,0.0360431311,-0.111210423,-0.109002798
0.66,0.200610118,0.0694679128,0.233269298,0.0606843503,-0.00869743457,0.0876181652,0.0742587727,-0.120979181,-0.146163049,0.280349049,-0.0948986016,-0.0265922889,0.0865610943,0.118731648,-0.0742865679,0.125833995,0.153501462,0.0433209284,0.24449904,0.108382906
0.67,-0.154001976,-0.153772771,0.16912179,-0.0744659716,0.0468757187,-0.158439734,0.0797495081,-0.232033688,-0.0230630519,-0.175299704,0.146355705,0.0954361427,-0.195303601,0.165850873,-0.0265144579,0.0270737995,-0.25279018,0.205797198,0.0395336939,-0.139704062
0.68,-0.0446745431,0.0263273,-0.214786034,-0.360108445,-0.119973819,-0.108570209,0.10945925,0.172296512,-0.0421899077,0.0471124587,-0.135278562,0.0128706311,-0.308688363,0.0669867566,0.0154441309,-0.175664764,-0.00280494199,-0.084980013,-0.0577073502,0.0836684984
0.69,0.0408339144,-0.0558723224,-0.0445369812,-0.130578827,-0.0390208741,-0.0598358006,-0.202789661,0.167486592,-0.0425474418,0.143369429,-0.0788101815,-0.0546327563,0.0935691605,-0.137772902,0.20660675,-0.149641876,-0.182418381,-0.17110762,0.0339349591,0.0241925403
0.7,0.0286773477,-0.167536453,0.225989577,-0.153333187,-0.199968185,-0.0435107504,0.157274605,0.160663805,0.00243681863,-0.0195224539,0.0435111705,-0.129155996,-0.122371678,-0.084972329,-0.0877908482,-0.0806176856,0.0985421056,0.02675337,-0.0519907572,0.0834411826
0.71,-0.24344255,-0.0400608474,-0.105214879,-0.114031273,0.0968204055,-0.231629527,-0.0561367798,-0.105126418,-0.016315346,0.0709352578,0.0168717607,0.0844464446,0.0763468492,0.105633975,0.223921853,0.160770049,-0.159187749,-0.0535224944,0.00295791051,0.250033065
0.72,-0.223063143,0.233887047,-0.010772341,0.0921016036,0.0449583255,0.0264552482,0.0807079212,0.290696611,0.0580515192,0.138019996,-0.017018491,-0.0603796239,-0.143474986,-0.0225539723,0.135264646,0.00443925978,-0.00290148077,0.177969852,-0.0650333995,-0.0402810236
0.73,-0.172834125,-0.0868633261,0.0676619484,-0.010636202,0.110377741,-0.144820345,-0.104305689,-0.0126886365,0.34105339,-0.0878789825,-0.0855157506,-0.375210732,0.0931404169,-0.0944600346,-0.0770197188,-0.127339585,-0.0826585123,-0.0929337758,0.0463111428,-0.191050607
0.74,0.0496467791,-0.0634710547,-0.341201406,0.0505341839,0.0331439207,0.0119131634,0.0349671798,0.276420091,-0.111953222,-0.0243588555,-0.261646867,-0.167349147,-0.00431010136,-0.0354989103,-0.00901750507,0.223095683,-0.221721385,-0.0561770743,0.0829826428,-0.0928080895
0.75,0.0617555189,0.0918609848,0.209783295,-0.013494599,0.240713073,-0.141803395,0.200948204,0.23974507,0.0829788543,-0.056626963,0.101341229,0.194092099,-0.0557637775,-0.225528412,-0.236813265,-0.0909756368,-0.0784691808,-0.0318611419,-0.175992081,-0.179514612
0.76,0.0847568725,-0.142019463,-0.0935800261,-0.0249834011,0.124570995,0.0156369175,-0.126183221,0.0392080028,-0.0697921378,0.152800999,-0.00484797517,-0.102925586,-0.106311702,-0.114370632,-0.118926939,-0.0934855063,0.157961116,-0.146861553,0.0529485837,0.0603479053
0.77,0.0348410789,-0.140017839,-0.250567269,0.10900173,-0.111533466,0.10334066,0.0137411823,0.106576357,-0.191102012,-0.0514056779,-0.0835136984,-0.0083794995,0.0974352989,-0.0813758744,-0.0183755728,-0.0516936365,-0.101659305,0.1226945,0.0505628336,-0.0809762991
0.78,0.0385508091,-0.0680752597,0.0821518867,0.0156805145,0.212672918,-0.0695503969,-0.134035804,0.127933403,-0.0956669917,0.110353928,-0.200268225,-0.071032383,-0.0433993859,-0.135684732,-0.205608933,-0.00786165547,0.192313352,-0.174425031,-0.267279045,-0.214047673
0.79,0.0256317315,0.105304607,-0.105378186,0.0913450779,0.0022546916,0.23027152,0.0639409752,0.0268343258,-0.00205480392,0.0896969816,-0.304900525,0.0802798348,0.244240766,-0.119365015,-0.00609643699,-0.0789342653,-0.187800996,-0.0459047722,-0.0841528061,0.148311707
0.8,-0.0719920392,0.0697048488,-0.0868037337,0.267962486,0.100584289,-0.0634002831,-0.0329157842,-0.150237842,0.313607021,0.0226749283,0.00448488146,-0.19895248,-0.163064522,-0.0471589038,0.0804681597,0.192777255,0.0592754573,-0.174167825,0.0952977628,0.01724894
0.81,0.208560719,-0.102322245,-0.0192401595,0.112063382,-0.0192170022,-0.209110279,0.531493957,-0.0122232235,0.349840791,0.0636991258,0.00586791448,-0.173932832,0.0783259113,-0.0612814954,-0.061066307,-0.134670766,0.0887546858,0.124000923,0.00200348688,0.0317971049
0.82,0.0556797293,-0.213218611,0.192023052,-0.161241966,0.137231348,0.127826702,0.0338435922,0.190492833,0.0401586602,-0.0762765737,0.0984469062,0.113798474,0.0561379092,0.0966084973,0.082650466,-0.0540026064,-0.0357663579,0.0469710754,-0.166976986,-0.314487323
0.83,-0.244797216,-0.100726006,-0.0719600973,-0.0185685447,0.0749797336,0.294065858,0.078042486,-0.210677734,0.171169141,0.196302559,0.0871082681,0.234627525,0.197240771,-0.067586941,-0.23947013,-0.00256178975,-0.00520308852,-0.132695335,-0.218026569,-0.027431662
0.84,-0.23152403,0.108202315,0.0441463416,0.0503385906,-0.00304790203,-0.0113233538,-0.235247975,0.255406196,-0.401951745,0.0492556426,-0.165778443,0.0256320468,0.0883583838,0.0498961178,-0.0565593115,0.199935856,-0.0598162263,0.0530561753,0.119907132,-0.0782412445
0.85,-0.138841002,0.0751878631,-0.115672882,-0.0238477692,0.0872892385,0.011745268,-0.127885145,0.0238585657,-0.00303983363,-0.00261338701,-0.0628354336,0.223894626,-0.214126023,-0.131063863,-0.132242019,-0.0123833239,-0.0492280034,0.223193723,-0.0965152062,0.0662128887
0.86,-0.19493405,-0.0222641994,-0.112962618,0.0316928857,0.0857732008,-0.174258105,-0.162107285,0.0708143434,0.223179604,0.0644377499,-0.0372415436,0.0952646504,-0.158816954,0.108442539,0.29074483,-0.270148946,0.0194845129,-0.0450218367,-0.0743713537,-0.0668447844
0.87,-0.0184002333,-0.0282110345,-0.0496988604,0.166319006,0.0272401097,-0.109952302,-0.0131358524,-0.0701402472,-0.220896661,0.0503798791,0.0863323135,0.118869825,0.202039557,0.110814354,0.0938117244,0.0372526513,0.201414227,0.329993228,0.313997112,-0.0758028209
0.88,-0.254707115,-0.00193762196,-0.00707817829,-0.145334938,-0.3002184,-0.137557939,-0.0435095915,-0.102297535,-0.0887348759,-0.00196285742,-0.154043414,-0.208595731,-0.269994991,-0.162122508,-0.0295144627,0.00337770846,0.0824521129,-0.0866093353,0.00332118678,-0.0910555808
0.89,-0.0196628966,-0.0552214758,-0.0309479072,-0.0774485761,0.040330151,0.0762523597,-0.0700409667,0.0995139905,0.0348347021,0.0284751783,-0.104160325,-0.0268655979,-0.0265788199,0.200232058,0.0819112129,0.0064938748,0.0117654213,-0.199091349,-0.343680272,0.0363956123
0.9,0.264726419,-0.0978373538,0.0158390055,-0.406775082,-0.0455515556,0.029593661,0.185214819,-0.103030698,0.0965042097,-0.29660493,-0.0246430219,0.152315089,-0.117001301,-0.106576388,0.0277413971,0.191176707,-0.25792284,0.137507809,-0.020822855,0.307156825
0.91,0.116476519,0.0743591015,-0.0707789674,-0.0691150895,0.18578833,-0.294652385,-0.0766039638,0.321748919,0.160438029,-0.218600586,-0.00758535601,0.0626389033,-0.147790729,0.0554956055,0.0703073489,0.112979917,0.101581177,-0.06062682,-0.202261089,0.240171273
0.92,0.0130134005,-0.0564272347,0.0794609889,0.066983312,0.208860219,-0.0329210904,0.070095767,-0.221877401,0.013597566,-0.100438745,-0.252068122,0.0682604866,0.00552534183,0.0809809383,0.215754465,0.205350663,0.23619783,0.0872027358,-0.123643265,-0.0877347208
0.93,0.0709414479,-0.152453843,0.0265032022,-0.0405445952,0.0945673692,-0.0376799738,0.069797122,-0.0182372378,0.15444527,-0.0408709751,-0.223878303,0.0491064948,0.0684342067,-0.0370128515,-0.0215273781,0.139821328,-0.161584166,-0.0325027029,-0.110345128,0.166251762
0.94,0.0400697899,0.0236886135,0.133106725,0.0367969479,-0.0953528764,0.318334268,-0.0742042344,0.0692986189,-0.0420007212,0.012637928,0.0356402155,0.0414148569,-0.00172997641,0.139988319,0.170524303,0.0743097839,0.0138906628,-0.0324330187,-0.044256255,0.079256581
0.95,-0.07119932,-0.0399828787,0.241291024,0.0563962338,0.0973795492,-0.0923397463,-0.0172466485,0.110367711,-0.022826367,-0.163528101,0.0135498583,0.169334229,-0.0641535531,0.205461907,0.127978148,0.00404145059,0.0538542583,0.0248843924,0.00436201218,0.197436446
0.96,0.133927949,0.0202144473,0.101251735,-0.0346606392,-0.197714816,-0.193905646,0.0126159764,0.0858737676,-0.0566701025,0.207933457,-0.0204621196,-0.287838348,-0.0906803496,-0.000765520282,-0.0547354763,-0.148682858,-0.0730125605,0.218326153,0.00748469632,0.123139698
0.97,-0.00449757412,0.324617456,0.177081529,0.212070334,-0.0450043426,0.156579935,-0.126595437,0.107795213,-0.0477951531,-0.303448159,0.00361064706,0.00287385899,0.147365942,-0.059348904,-0.0966637309,0.00565072418,-0.0833499322,-0.102303558,-0.111152735,-0.168111482
0.98,-0.197634553,-0.222810579,-0.0996061626,-0.105682802,0.0829420547,-0.0164000366,-0.0796122923,0.0549393496,-0.0965598205,-0.194133608,0.0527392222,-0.162868809,-0.110262135,0.0341827519,0.00374642934,-0.000917719038,-0.0782587305,0.240844639,-0.029380973,-0.00379557542
0.99,-0.0237297348,-0.059206085,0.0100363534,0.089208611,0.0157033134,-0.255767807,-0.234586125,0.0106822001,0.249156258,-0.0319181007,-0.0770091231,-0.101618324,-0.28675258,0.0755753434,-0.244950178,0.33995659,-0.277926713,-0.0195605218,-0.0715489332,-0.162820634
1,0.00996090674,0.0870505307,-0.0122326681,-0.000366155886,0.0206786423,0.175212981,0.0666932737,-0.245396286,0.00963952124,0.0523178486,-0.0435470004,0.182252619,-0.0972631833,0.0404942846,-0.15472398,-0.0568416395,0.206324442,-0.0642682292,-0.113445642,0.13593775
""",
"""Time,T1,T2,T3,T4,T5,T6,T7,T8,T9,T10,T11,T12,T13,T14,T15,T16,T17,T18,T19,T20,T21,T22,T23,T24,T25,T26,T27,T28
-0.5,0.214793427,0.0267492612,-0.00269491832,0.150952496,0.162806722,-0.142936189,-0.403352128,-0.0131662775,0.200663493,0.0222561095,-0.197656736,0.252915277,-0.0156570337,0.00718113448,0.0772967037,-0.180345742,-0.0196614832,-0.12442411,0.0326428673,-0.0801938028,0.0810978199,-0.111620703,0.504198101,-0.293076986,0.0860490823,-0.154074739,-0.0559383106,-0.1344152
-0.49,0.239324125,0.0265287522,-0.0703807111,-0.143618911,0.12493492,-0.13283979,-0.156304673,-0.0535600376,0.0112166502,0.14857763,-0.0118167078,-0.176304592,-0.0861322152,-0.107556422,0.339400359,0.158769305,0.155717481,0.0142410475,-0.141293201,-0.162726986,-0.138660679,0.0653428134,0.0673110323,0.0765872114,0.160257469,0.160517647,-0.0805417486,-0.281744565
-0.48,-0.0806231638,0.371454669,-0.0337674965,-0.0985849346,-0.0514997744,-0.00637018027,-0.0160315477,0.0396846178,0.0959441526,0.217641115,-0.263511548,-0.11149748,-0.0392772233,0.228073339,-0.0840994666,0.0479654243,-0.0574614248,-0.165933078,-0.0228984318,0.00925845701,-0.00201633349,0.221586657,-0.121861161,-0.0908352,-0.12948508,0.11028146,0.0341181442,-0.289490557
-0.47,0.0371339466,-0.0996386958,-0.0416345138,0.117519464,0.0162870766,0.261667316,-0.151889292,0.132810493,-0.0756705034,0.179660069,-0.0966625419,-0.238742626,-0.127019641,-0.065975966,0.325762222,-0.16846731,-0.0208856305,0.0697352522,-0.086029759,0.0433475408,0.275684546,-0.0101046028,0.145880684,-0.204065386,0.169056655,-0.0972547143,0.0188055871,-0.161257998
-0.46,0.0374970112,-0.125778914,0.023391316,-0.143042083,0.179292556,0.142057209,-0.0309201253,-0.0793579406,-0.146447753,0.102909661,-0.224250942,-0.0428979,-0.0481555011,0.0611661898,0.306451709,0.112939248,0.143530815,0.0844550459,-0.131135668,0.0985353663,0.122155739,-0.175334201,0.0333613972,0.103709299,-0.265350841,-0.20969929,-0.177699575,-0.217206182
-0.45,-0.127225533,-0.176174312,-0.07133344,0.0849385686,0.102557898,0.199957875,-0.0611477256,-0.112691195,-0.15808272,-0.028082525,0.248111475,0.071477703,0.22116699,0.00936296443,-0.217192337,0.202367934,0.412982009,0.0211276639,-0.031890893,-0.127705121,-0.148107463,-0.10167276,-0.0615707524,0.105655438,-0.340267291,-0.0559080954,0.0379992398,-0.154777055
-0.44,-0.0277900076,0.00623663429,-0.0885273719,-0.395336699,0.0343916478,-0.10500225,-0.101431878,-0.00806226458,0.0434362135,-0.070674675,0.0392349694,-0.0203294962,0.0865894974,0.125389723,-0.00107864323,-0.186532349,-0.0592323273,0.134261227,-0.0152066827,-0.107270544,0.00514923043,0.179662663,0.0419393057,0.284046046,-0.151424128,0.0630127418,-0.15051943,-0.210906007
-0.43,-0.211988582,0.0408094588,0.186728759,0.0601059197,0.0703986226,0.056645548,0.334915525,-0.0505579036,-0.0848977347,-0.341056342,0.225221185,0.228791968,-0.105876087,0.175759107,-0.0617428641,0.0549711004,0.0273322057,0.0636515797,-0.189191434,0.195209719,0.0374166353,0.0963760414,-0.174108688,0.072385673,0.284599258,0.187664316,-0.0313294916,0.124244526
-0.42,0.190390547,-0.12197397,0.174554277,-0.044681516,-0.333160737,0.00270247899,0.0785896629,0.00729699428,0.0580239182,-0.00842215212,0.00147804392,-0.130865985,0.0904583342,0.034816834,0.0928692261,-0.0811164602,0.0682294736,0.000215993005,-0.0510399181,0.2901572,0.020963551,-0.375446017,-0.281903334,0.0626769108,-0.0778859313,0.240649394,0.0398159429,-0.0176166175
-0.41,-0.0481739806,-0.26911126,-0.261332773,-0.181036677,0.140777082,0.0583184011,0.0464813998,-0.0432308214,0.198117273,0.0942675185,-0.272045527,-0.280435783,-0.208434593,-0.280837662,-0.0832292649,0.041111241,0.355387166,-0.265115539,0.331327803,0.0550654538,0.347739237,-0.514984118,-0.169350852,0.154003043,0.31149396,-0.164900446,0.141706179,0.0478179007
-0.4,-0.0686975554,0.0183712645,0.0322032956,0.149503887,0.0510980973,-0.0821641482,-0.0822234519,-0.13387807,0.0588157295,-0.0207374152,-0.0186338375,0.00488157256,0.289290544,0.106837272,0.0679124714,-0.000943037025,0.0779185208,-0.205648333,-0.115943557,0.14599964,-0.0574043875,0.205605585,-0.0996731196,0.0795650278,0.202858695,-0.0281965168,0.120663755,-0.448939637
-0.39,-0.00647271416,-0.087916102,0.022610365,-0.161134575,-0.180696718,-0.257754189,0.116424342,0.0122603201,0.0781863322,0.102231239,-0.00363400055,0.00520138993,-0.00722874436,-0.132572521,-0.0771633977,-0.0448882474,-0.138604609,0.187949853,-0.0810470247,-0.27023542,-0.129867623,-0.0862761362,0.179871163,0.0915583165,-0.175707551,-0.0271892546,0.0365371127,0.129871968
-0.38,-0.272301629,0.233566856,0.137505015,0.0828130088,0.0476422535,-0.0739003625,-0.00995156076,-0.0425330585,-0.284996862,0.0027507488,0.128427825,0.0351162216,0.0519094272,0.0520197148,0.135421,-0.136015226,0.00806025144,0.210932572,0.0759322819,0.149951765,0.0906121426,-0.153740848,0.273743537,-0.138723223,0.0694726862,-0.101078769,0.195860954,0.252882423
-0.37,-0.130574215,-0.241867946,0.0815176643,0.0770869414,-0.045018629,-0.0257875031,0.175038908,0.00415932264,0.131944861,-0.100043982,0.479973879,0.0892605523,0.00180520554,-0.0468713824,-0.29433774,0.00236311451,-0.173441496,0.0463427579,-0.199116673,-0.27500418,-0.0175292862,0.0609232362,0.066545434,0.0722828884,0.396921852,-0.000722472811,0.269105538,0.079651691
-0.36,0.024225972,0.126607335,0.0358653327,-0.182387559,0.109298818,0.013146703,0.045886451,-0.188258646,-0.0156687711,0.105352662,-0.148564831,-0.0758184712,-0.130204658,-0.0925528374,-0.205699133,0.197084535,0.0934343028,0.212084059,0.279603016,0.107551732,0.0694072541,-0.287870798,0.158926838,0.0590643719,-0.125875666,-0.167532441,0.0824625128,-0.109223483
-0.35,0.00439799008,0.0795643688,-0.192931747,0.20092351,0.0200329527,0.0601400468,0.112270499,0.246442477,0.244115972,0.0333934017,-0.0306532726,0.0616606998,-0.163755909,-0.158770363,-0.0946235847,0.200739361,-0.0262706638,-0.0161505355,-0.310334707,-0.117672753,-0.0362922607,-0.0872842042,-0.221461815,0.0139511505,-0.105878794,-0.0552930725,-0.138794994,0.0801261463
-0.34,-0.123572917,-0.027049717,0.333580339,-0.0988029469,0.162666924,0.274588932,-0.0725468443,-0.14525957,-0.269327489,-0.28354901,-0.00596974287,-0.235344477,0.212599961,0.102280514,-0.232928814,0.0695347826,0.116760107,-0.053170505,-0.276205632,-0.0299602936,0.0834751612,-0.0158530269,0.109176722,-0.128867663,0.0386683341,0.12875356,0.019415648,-0.00838019001
-0.33,0.122099418,-0.139613938,-0.0148508102,-0.093308558,0.139700179,-0.328404724,-0.0403906635,0.0077136111,-0.156565042,-0.0909204457,-0.136458349,-0.280839977,-0.186798657,-0.211654856,-0.083246638,-0.20532585,-0.305060561,-0.0531650511,-0.0867107608,0.0541094545,-0.123363488,0.0930850958,0.0247633089,0.177221443,0.0145714379,-0.16636483,-0.0917148007,0.242860997
-0.32,0.109883396,-0.403116862,-0.116868544,-0.070200045,0.0148559744,-0.00147663933,-0.13326817,0.0976063508,0.0658271823,0.401192968,0.0920349727,0.172788387,-0.101658404,-0.222542921,-0.0649629617,0.141794776,0.0831190838,0.0815956996,-0.235022827,-0.153143806,-0.0052847091,-0.00175619066,-0.151885476,-0.0779818665,-0.0213304194,-0.0378644148,-0.091931568,-0.0932545864
-0.31,-0.268449875,0.265131911,-0.000304441919,0.21783491,0.0568079535,0.0508386671,0.032907625,-0.0263292312,-0.137029685,0.0820841944,-0.0701195423,-0.0902686156,0.0513969766,-0.170959679,0.0969009545,-0.175499468,-0.203491575,-0.190677676,-0.287668857,-0.0860188011,0.1304042,-0.0613181034,0.0190523829,-0.0175417986,0.181777591,0.145912149,0.073558152,-0.0242797745
-0.3,0.0366684021,-0.372235818,0.0354937752,0.29418795,0.0839742594,0.0336435817,0.132815463,-0.120779113,0.225352892,0.184586042,0.0444688635,-0.0292620653,0.332784567,-0.166555747,-0.0382659826,0.0143479842,-0.35796131,-0.10409991,-0.136504732,-0.0348657615,-0.00977755769,-0.133056823,0.243900011,-0.188763384,-0.209885121,0.0280692462,-0.0288365134,0.147077379
-0.29,-0.143876641,0.0373106316,-0.156025792,-0.225862937,-0.116881384,-0.168593514,0.114891043,-0.0260921357,-0.187380565,-0.170374418,0.217645125,0.528124271,-0.121224235,0.145705978,0.196028282,-0.0123963434,-0.0923466746,-0.0276689642,-0.0585808828,0.182847482,-0.0999435835,-0.0928847089,-0.0380565904,-0.0675869726,0.0149360933,0.272933756,0.0694602597,0.0345238364
-0.28,-0.0157840012,0.0422973244,-0.0575427216,-0.0474221538,0.319914384,-0.0547374507,-0.199143412,-0.0512982853,0.0828820952,-0.0504808711,0.0813338588,0.256229139,0.293282445,-0.0208357572,0.263771683,0.277204925,0.224540229,0.131680839,0.128035006,-0.174469461,-0.0424107007,0.0968426382,0.223688197,-0.0359988665,-0.168244283,0.0405154011,-0.0351509294,0.117048646
-0.27,0.238357909,0.0822271931,0.139859445,-0.0947362989,-0.158027156,-0.217240087,0.12846272,-0.00872945029,-0.0559317164,-0.275656849,0.192831054,-0.343454751,-0.258977045,0.0605676894,-0.27563278,-0.317586372,-0.293662258,0.0751385003,-0.175022865,-0.0776829584,0.0757266248,0.0328274275,0.171800659,0.186317395,-0.13431885,-0.226848755,0.260761947,0.101103756
-0.26,0.0671664845,-0.174781884,-0.061665278,-0.119484586,-0.120132423,-0.0512754101,-0.288290024,0.0690946799,-0.153396087,-0.0851352068,0.24880146,0.0282621548,0.0256245578,0.0221737362,-0.053773113,-0.163793805,-0.0155769742,-0.163135742,-0.270261602,0.191987893,0.210704867,-0.226870337,-0.0874766775,-0.0454894042,0.101894025,-0.0572073293,0.183198089,-0.144040058
-0.25,-0.354752603,-0.0472608738,-0.008342506,0.104274643,-0.0525118328,0.257563257,0.0905448647,0.066628632,0.127275203,0.15617695,0.115710255,-0.193268308,0.00450507251,0.0265744548,-0.0764579882,-0.0548425559,-0.0202917715,0.123007486,-0.0807244179,-0.195081776,-0.0744517552,0.358517085,0.454492644,-0.291500166,-0.149657752,0.0801375679,0.180608525,0.0738574479
-0.24,0.0830783933,-0.193080689,-0.124041004,-0.139631135,-0.0279642337,-0.001575295,-0.113538267,0.332916301,0.00881781106,-0.266360989,-0.0466147652,0.12382807,-0.0942206963,-0.00529656513,-0.00172546425,-0.12354412,0.00827492029,0.0540081338,-0.13582168,0.00867151992,-0.158508396,0.23518533,0.0477420324,0.0572670102,0.0712500028,-0.154512744,0.349513619,-0.12079582
-0.23,0.253330128,0.134240952,0.0872436447,-0.254138025,-0.0169025607,0.36913098,-0.310629187,-0.126926347,0.139204797,0.0893207166,0.0502598403,0.0529591298,0.0178586705,-0.0939307775,-0.250904532,-0.0436005629,0.162283123,-0.18859666,0.0257051022,-0.121685527,-0.286393766,0.091190368,0.0477326637,-0.102398107,0.260360217,0.0582921407,-0.253810711,0.156331784
-0.22,-0.0499429676,-0.175464327,0.203481095,-0.18091128,0.0187201135,-0.0614658987,0.186085322,-0.23740558,-0.198833215,0.167627631,-0.174081799,0.0487257099,-0.200422859,-0.171172675,-0.0810818519,-0.169581988,-0.0581747096,-0.369249499,0.113790064,-0.0549023149,0.110259073,-0.0746484217,0.158237217,0.194436035,0.0286320368,0.0408616118,-0.220346704,0.00153186354
-0.21,0.153133722,0.211485573,0.344567275,-0.0542175733,-0.0753099529,0.520082851,0.0101232124,-0.218598454,-0.209562349,-0.087480529,-0.0331152232,-0.103239584,0.148511872,-0.1235083,-0.0399151093,0.175366347,0.0659695833,-0.209973829,0.030236663,-0.0148077111,-0.222850844,0.112708545,-0.146612833,-0.0177022712,-0.0754606657,-0.0313888007,0.101096016,-0.0912269271
-0.2,-0.0235207177,0.0791166636,-0.260932402,-0.12609963,-0.0872708375,-0.0838233436,0.0327674412,0.351560362,0.143436224,0.0445468047,0.0193306207,-0.00599542575,0.0765380643,0.0856840869,0.188417945,0.338424851,0.109489292,0.163158579,-0.0600599177,0.0559290641,0.126869416,-0.0841022659,-0.0412742159,-0.0242210125,-0.0135028404,0.0481707026,-0.232252145,0.087677813
-0.19,-0.270782924,-0.263228031,-0.0447754121,0.117439636,0.0518731464,-0.279771003,0.0526728692,0.165049313,0.125111904,0.130825281,-0.0745036173,-0.00778413894,0.043891221,-0.240412844,-0.0655622804,0.109908712,-0.0449891107,-0.27120905,0.190143741,-0.128096698,-0.311968915,0.00733261206,0.0765330977,-0.398453862,0.222116301,0.29910303,0.151660799,-0.100440136
-0.18,0.127223865,-0.116156442,-0.110918793,-0.252083047,-0.0284939601,-0.158321869,0.183260668,-0.130273029,0.0302707044,0.0662291069,-0.0265004064,-0.15579656,0.108152723,-0.0135434736,0.120142705,-0.150288456,0.130846179,-0.178887487,0.3219763,0.0451712653,-0.0134656257,-0.203638883,-0.155866896,0.282639848,0.101436745,0.115124782,-0.14745867,-0.0878208544
-0.17,0.0373836782,0.0397978554,0.214329881,0.0737054489,0.0670242117,-0.0674778943,0.12831662,-0.0514396172,0.136799086,0.150088625,-0.172321143,-0.0675337796,0.0295845677,0.318598312,0.224327321,-0.138911501,0.134991669,-0.0923894342,-0.00188591562,-0.109656116,0.356037533,0.216451799,0.0471362094,-0.0907870387,-0.0678183704,-0.0602822239,0.0125763853,-0.0865482019
-0.16,-0.147291375,0.0684104439,0.054153803,-0.160999582,-0.102179789,0.108062452,-0.30875855,-0.200624821,0.131322233,0.0122348355,-0.0483386115,-0.0419395588,0.0748091608,0.279147742,0.0918105298,0.0156599008,-0.0170075398,-0.286871078,0.151089429,-0.0779611548,-0.184524218,-0.088598687,0.0491863835,-0.0351570675,-0.0438496343,-0.268179546,0.0413348803,0.0348989338
-0.15,0.0193263328,-0.101736467,0.0189003643,0.133551415,0.227452151,0.266288053,0.0370861758,0.0860633256,-0.0402214742,-0.290145938,-0.024019308,-0.105900454,-0.0666107244,0.0738367457,0.0405442417,0.107467967,0.0977124595,-0.00481001531,-0.0207854392,0.00937626892,-0.116842621,-0.0232076669,-0.0528356278,0.188555926,0.00821580643,-0.0300130752,-0.056596552,-0.0927187011
-0.14,0.0839761282,0.147092474,-0.052874438,0.413907627,0.0204410799,0.113952107,-0.344618164,-0.082473856,-0.045931459,-0.175119712,-0.141274047,-0.143054575,0.266035724,0.151269547,-0.181337198,0.130060804,0.275123382,0.195499809,-0.171823566,-0.16074662,-0.10512758,-0.180362537,-0.0357439389,-0.0963446455,0.199373462,0.0775538821,-0.00772924152,0.261561542
-0.13,0.192964093,0.060216782,-0.202664218,0.135246142,0.0626092593,0.1160569,-0.0800152993,-0.0374961506,0.0199860871,0.0428372119,-0.0951028193,0.208643231,0.228380902,0.0263153405,0.0922122201,-0.377667711,0.00534949193,0.093611989,-0.060142934,0.0288406262,0.16626228,0.32544735,-0.125122893,-0.303436331,0.227454583,-0.269502228,0.160335475,0.118555422
-0.12,-0.242208763,-0.2599895,-0.0362938088,0.0138634302,0.0628382924,0.282256086,-0.0125179975,-0.0787598118,-0.0869946026,-0.218663457,-0.0345630726,0.0753647029,0.19872179,0.217223768,0.117286915,-0.231159488,0.0795148367,0.145970781,-0.0875570845,-0.0718446227,-0.0617335812,0.253027776,0.112043174,0.305425326,0.0757002188,0.103673912,-0.0175366837,-0.330954901
-0.11,0.0928097911,-0.132717277,-0.189599016,-0.0256323102,0.0672271296,0.110632074,-0.148749329,0.0289533289,-0.00742463814,-0.119810666,0.16522755,-0.0228304243,0.0525832153,0.0193725789,0.258025086,-7.24500969e-05,-0.0881692026,0.326834519,0.0504065031,-0.135800309,-0.297731027,0.0271155388,-0.160768028,-0.117728606,-0.0787749881,-0.204165427,-0.0824082255,-0.194214881
-0.1,0.082631886,0.447449235,0.432199167,0.00250809769,0.0707498449,0.264810814,-0.0422801135,-0.330660679,0.0110501161,-0.184097028,0.0611090033,0.166699557,-0.296659043,0.0233173683,-0.262358379,-0.118806239,-0.0852883638,0.113378718,0.0396763877,0.121324862,0.00950926876,-0.140640325,-0.0213730911,0.0611613246,-0.276885887,0.256737004,-0.0781231113,-0.113911127
-0.09,0.156513082,0.000454024769,0.0673298796,-0.028308828,-0.0474463156,0.00753897451,0.0604381108,0.0292664284,0.10015994,0.00677380705,-0.109056455,-0.399843213,0.0454824267,0.0384843924,0.234146094,0.23605447,0.0775059835,0.00999628548,0.0166968672,0.146396543,-0.0828763685,-0.321178555,-0.144578789,0.0570005666,0.201311588,0.173885589,-0.121762561,-0.297640813
-0.08,0.0787739204,0.157756916,-0.0690798414,0.236962111,0.181251047,0.200985845,-0.155599489,0.141379178,-0.20490105,-0.212805034,0.126679941,0.374835691,-0.0527491976,-0.132747645,-0.122756946,0.194239002,-0.0360118584,-0.0150450676,0.00168387798,0.0299007995,-0.105698314,-0.184882584,0.0519318891,-0.0320467683,0.0351672654,0.0813681988,0.113234879,-0.166269798
-0.07,0.00891451947,-0.179391836,-0.10259908,-0.0804189661,0.288442669,-0.0215251118,0.02198178,0.0874504157,0.0485033255,-0.108493464,-0.0664382997,-0.360565206,0.429657404,-0.0518447881,-0.260246168,0.0402879052,-0.104496382,-0.213926034,-0.0250284942,-0.0784148647,-0.38955834,0.100816632,-0.236985007,0.0538204473,-0.0434258697,-0.0921318759,0.148674673,0.20301197
-0.06,-0.0499482058,-0.0392207543,0.0526502241,-0.150821505,-0.127144038,0.00535824314,0.00245536074,0.258930079,0.0352671248,0.0561538825,-0.118514713,0.111153339,-0.0416025121,-0.0938309077,0.0727388538,0.345128307,0.158988445,0.141927211,0.324620699,0.229634278,-0.0490027861,0.380138448,-0.189262817,0.00225785002,-0.327059335,0.0309068009,-0.21542668,0.131879876
-0.05,-0.345523737,-0.199253469,-0.100581173,-0.137513363,-0.0133579607,0.15800235,-0.0362879499,-0.220651177,0.252693891,0.15288378,0.0239862946,-0.122725614,0.0106040368,-0.0826714624,0.017430603,0.110070458,-0.0345341175,0.0656047346,0.132820206,0.106970955,-0.0935085298,-0.0655507206,0.125058116,-0.0466555399,-0.0246275856,-0.162703197,-0.141507013,-0.333175104
-0.04,0.3061641,0.0413892773,0.25574984,-0.134169507,-0.414463003,-0.353113252,-0.198380034,-0.138235956,-0.135671414,-0.00572952315,0.0675133062,0.0701692456,-0.11777416,0.00944981758,-0.281155984,-0.13184659,-0.450487844,-0.020911001,-0.123583261,0.0333647688,-0.0919565225,0.0889788002,0.131533572,-0.00745639314,-0.480214927,-0.127539293,0.135540474,0.245863638
-0.03,0.273756732,-0.0492673888,-0.408649269,0.104951346,-0.110624724,0.172095604,-0.00215916961,-0.022460066,-0.121437811,0.257993904,0.21919555,0.0139060009,0.0698498457,-0.0532963619,0.0354736818,-0.115791408,-0.299223427,0.0151344117,-0.224114932,0.293479523,0.165712023,-0.104260005,0.11779836,-0.0813355281,0.228555686,-0.279878314,0.240545568,-0.0887714385
-0.02,0.196987728,0.400617147,0.0499991143,0.0412309019,0.295017466,-0.246108356,0.458283066,-0.160836654,-0.00280462553,0.131760047,-0.00220009293,0.236433252,-0.0994982437,0.0408476761,-0.144157995,0.108016317,-0.0131008288,-0.0181199237,0.133125596,0.100732884,0.0809546723,0.0620856324,0.025943611,-0.102927765,-0.017039791,0.198903243,0.0977700747,0.144101906
-0.01,0.042632129,-0.0719413462,0.184415082,-0.0582266459,-0.0374591805,0.0438045979,0.152365211,0.0672130427,-0.11543453,-0.0851814738,-0.0881685806,-0.144235735,0.0520490183,0.0668769759,0.00395315262,-0.120783652,-0.118755594,-0.101077245,0.21060054,0.209413936,-0.215934485,0.108816144,-0.000826953785,-0.115513882,-0.034178201,-0.0360447135,-0.0779050303,0.0723050018
0,-0.0522184719,0.127916928,0.158559445,0.136808972,0.304838606,-0.0611105379,-0.118663829,0.204567989,0.397981045,0.0596304167,0.0838609741,0.180482887,-0.131726884,-0.0437392072,0.0564252519,0.0187246176,0.0480398183,0.191146089,0.190631265,-0.0166510339,-0.273655941,-0.0736998088,0.100344851,0.542181284,0.0636247012,-0.249736064,0.234494132,0.05819399
0.01,0.0695383823,-0.0190938569,0.177832642,-0.046794951,0.489760742,-0.33582934,0.292295759,-0.0051728996,-0.198753065,0.144041468,0.363793162,0.144098218,0.149963756,-0.0107635337,-0.0403028763,0.350604463,0.00261589312,0.364811886,0.0523500496,-0.0314351293,-0.0363946905,0.0987619287,-0.0101202577,0.103230589,-0.0158326733,0.099158735,0.240356606,-0.106457039
0.02,0.0436984143,0.108535353,0.11730782,0.154964075,-0.0674879417,0.0855856998,0.188858279,0.0824843094,0.0576712589,-0.211668258,-0.167937646,-0.082152613,-0.333266512,-0.0852520583,0.194293752,0.127209051,0.282529765,-0.00953485648,0.0369172931,-0.045107177,-0.0654668768,-0.411828397,-0.084089226,0.165921818,0.284933733,-0.0187978242,0.120838297,0.032316266
0.03,0.0200859303,0.207928879,0.157087999,-0.293608679,0.0392258663,0.128330791,-0.0150660461,0.324867539,0.105338064,-0.0433757024,0.455505262,-0.106231988,0.376046912,-0.0272977069,0.13411422,0.21572407,-0.129335785,0.0186943939,-0.212592307,0.000902765511,0.204343223,0.156198428,0.308530493,0.046493549,-0.123530276,-0.305548916,-0.139967875,-0.10636664
0.04,0.120337962,0.0828747604,0.132561491,-0.284942747,0.233367557,-0.0281563263,0.224859627,0.0556025251,0.403678569,-0.230346596,0.123381334,0.140618938,0.228166822,-0.107221646,-0.0405554462,0.409643603,0.158771946,0.302581006,-0.0588385217,0.0808459846,0.342516589,-0.250983685,0.235831953,0.0983000276,-0.0776076216,0.213166108,-0.357753963,-0.203493524
0.05,0.0301144292,-0.0899692197,0.253986455,0.131070341,-0.00625705188,0.251165534,0.154781953,0.135984609,0.306359607,-0.0598708128,0.283755373,0.0245917705,0.0857468648,-0.14089639,0.251863994,0.295887863,0.250138422,0.27370432,0.30243105,-0.12916689,0.0895497237,0.176175935,-0.192370563,0.0155453626,0.128384125,0.0937378862,-0.0933754739,-0.21042169
0.06,-0.194749773,-0.183737548,0.238985145,-0.221029811,-0.243485488,0.168688901,0.259699334,0.297983853,0.470754501,0.118200703,0.0145713762,-0.243632155,0.187522489,-0.170361639,0.0643552007,0.303422544,0.372139998,0.0560011561,0.162553094,0.198816781,0.517793451,0.101353436,-0.0790647928,0.173140136,0.279717848,0.107419714,0.179125641,-0.0575864374
0.07,0.0071021459,0.199636199,0.108961255,-0.0739956349,0.257116837,0.335831032,0.400517665,0.727299488,0.290904424,-0.182203409,0.170674515,0.0889406515,-0.0645609203,-0.175209495,0.0819205537,0.341922277,0.506741248,0.241296566,0.267442286,0.0507114504,0.183828523,0.026933336,0.159130941,0.232965369,-0.0657356156,0.121993992,-0.143165344,-0.0792880037
0.08,-0.0489319108,-0.27608935,0.163272133,0.137246502,0.440047636,0.341054935,0.281929936,0.560273453,0.50822657,0.045143474,0.475221318,-0.0479813926,0.251308902,0.00276588729,0.493321833,0.470076177,0.208465237,0.236891514,0.32743709,0.22573869,0.732597792,0.0608873243,0.290955367,0.436572858,-0.00937934285,-0.0617430435,0.00974878167,0.108894134
0.09,0.218758121,0.0517387448,0.307592518,0.112461456,0.454540537,0.270803716,0.44657943,0.130409386,0.603105182,-0.0587475016,0.329493706,-0.126505076,0.706733164,0.290073352,0.271358303,0.509082631,0.0990887047,0.286037484,0.405253007,0.175327302,0.270209873,0.0213327504,0.291795998,0.197980243,0.23271868,0.150850866,-0.17142356,0.193082811
0.1,-0.0894540508,-0.143597699,0.18998848,0.314219738,0.217674587,0.233943696,0.462654229,0.771667592,0.552080797,0.100403274,0.294439471,0.197941535,0.538899883,-0.0491483933,0.430779476,0.437061087,0.467169244,0.326668594,0.282617489,-0.0420299389,0.622852544,0.0804203682,0.228738645,0.0302463323,-0.107708214,0.149527933,-0.186581595,0.0619037473
0.11,-0.105354334,0.0694929981,0.640299901,0.121799784,0.315879062,0.573139772,0.367814582,0.799353354,0.532707248,0.359888971,0.191332035,0.189739036,0.550766435,0.326208164,0.389668098,0.944173965,0.718367533,0.321690838,0.39751123,0.0489234443,0.899326583,-0.0598520625,0.453184696,0.474937222,0.0929851001,0.343971051,0.258830247,-0.131528285
0.12,0.240506536,0.144342124,0.693838887,0.438568343,0.0413684989,0.510568289,0.476130451,0.66763845,0.616150231,0.318771599,0.571207602,-0.0973485106,0.447974033,0.144041011,0.432347991,0.528500962,0.666353479,0.458020605,0.555022566,-0.13006666,0.728681003,0.188798598,0.202294818,0.39074768,0.264727685,0.158208747,0.119156169,0.155465156
0.13,0.131221505,-0.0410076975,0.471887992,0.405677692,0.497995682,0.433339964,0.705181321,0.784950717,0.966212296,0.37390403,0.366063911,0.270895869,0.919172908,0.562833584,0.925138819,0.58256811,0.854454054,0.497790311,0.458165162,0.141194118,0.991786007,0.0308339307,0.454927771,0.066916484,0.0163994394,0.452918989,-0.0730065443,0.0363636828
0.14,0.138423913,0.175812064,0.698395224,0.487566984,0.429666463,0.584529251,0.848651291,0.727004704,0.928407761,0.531645999,0.474596896,0.116875044,0.533531576,0.121363453,1.07112987,0.709337357,0.814401454,0.626682119,0.514462932,0.11419964,1.21209548,0.0138621845,0.319471841,0.442195979,0.203861195,0.604627618,0.379234979,0.264080084
0.15,0.510040978,0.131454527,1.05008674,0.464838803,0.655794929,0.724605276,0.725724782,1.05582491,1.01779458,0.124476884,0.285834655,0.347725012,0.923588503,0.482442068,0.822985456,1.11892555,1.15064562,0.725970319,0.648807353,0.124279992,0.735955983,0.210105916,0.560931223,0.231424219,0.455572838,0.187220819,0.238608275,0.604981762
0.16,0.362243523,0.148829829,0.717824188,0.614782569,0.719474021,0.378672518,0.717669483,0.910027314,0.772374972,0.314213015,0.212070669,0.289098358,1.06359618,0.378971636,0.977853943,0.764838589,0.891966494,0.763839961,1.05797858,0.200778608,0.858258073,-0.0731355495,0.432534208,0.553598188,0.170297487,0.427374129,0.292706747,0.534444997
0.17,0.19300731,0.366640658,1.00217246,0.726012377,0.618554921,0.836213261,1.14551366,1.01746341,0.914735496,0.256529874,0.801682278,0.515598863,0.682488102,0.533304349,0.654594101,0.876141616,0.86572556,0.974835356,0.736190536,0.45892176,0.993200633,0.119478512,0.801599182,0.716891208,0.608870653,0.353684187,0.317371008,0.361294091
0.18,0.202260086,0.324014376,0.989683916,0.705379759,0.987780776,0.817943731,0.580877077,1.15046032,1.0098214,0.422083872,0.552166854,0.348346317,0.737237693,0.872074845,0.738133943,0.810374221,0.860436398,0.8662722,0.7777248,0.296161643,0.823862776,0.197540768,0.873923745,0.953632681,0.168196251,0.810423707,0.32571844,0.47892985
0.19,0.37059204,0.325846154,0.787548725,0.459834106,0.825819735,0.626647879,1.06759826,1.41786601,0.587787018,1.03782878,0.986251586,0.578148659,0.998775385,0.788015679,0.533777975,1.34881279,1.10512813,0.868361608,0.746085783,0.658676907,1.01547698,0.521300191,0.895188223,0.670083612,0.54539639,0.810498216,0.324070307,0.81009869
0.2,0.648729912,0.711432565,1.29146299,0.776365836,0.805713368,0.702436468,1.16132326,0.868662993,0.821776625,0.738535562,0.962039554,0.690805492,1.10157439,0.511645305,1.04962842,0.727181095,0.756634545,1.0829913,0.709301595,0.455813826,1.0868505,0.0522701636,1.03325008,0.766902893,0.334335351,0.878287963,0.49364737,0.623627697
0.21,0.482758547,0.603787466,0.992235151,0.962126551,0.787483847,0.886941443,0.9983433,0.981362389,0.916187935,0.761028441,0.944785205,0.956623482,1.264468,0.55024031,1.143608,0.630878296,1.07692012,0.770929629,1.2086106,0.979400789,1.21327088,0.607762851,0.966429006,0.917475045,0.55118528,0.791903878,0.68100032,0.865040288
0.22,0.642071828,0.463542781,1.29420147,0.912039311,0.87915073,0.953339049,1.12883892,0.778079959,1.04664816,0.882584318,0.703394247,0.909802325,0.935882678,0.816718883,1.20761095,0.820463211,0.928643213,0.849194318,1.07730027,0.722545474,0.815997544,0.495928153,1.07148436,0.79695186,0.443048937,0.882415369,0.499264889,0.837764761
0.23,1.21175405,0.766611391,1.07254447,0.832995494,0.977650447,0.997680676,1.05239291,1.19553653,1.02995551,0.776121115,1.00133227,0.584302328,0.978308557,0.861654716,0.867739079,0.476281575,1.02729444,0.970226807,1.2211449,0.895715522,0.51159293,0.477735977,1.09087744,0.75988833,0.724027304,0.837884031,0.925327052,0.852857964
0.24,0.569222676,0.79258082,0.6915874,0.844983841,1.06021936,1.23981548,0.473083095,0.902841426,0.91113807,0.785775794,1.1764057,0.88453273,0.932288411,0.587473239,0.809534781,0.912388757,0.964724433,1.26138861,0.977699264,0.891904539,0.63744512,0.886246287,1.20336052,1.12634079,0.846751906,1.11559884,0.783314839,1.24962839
0.25,0.767771185,0.85345964,0.838762905,0.842087802,1.18782087,0.892589531,1.02239285,0.85640159,0.740050521,1.05547031,0.994167744,0.706825335,0.733946571,1.11190516,0.950514853,0.994277582,0.942410752,1.01509037,0.747884614,1.00340299,0.871311855,0.524150503,1.10638204,1.25088685,0.881434739,0.655874923,1.07447023,0.971540063
0.26,0.773553382,0.623933194,1.03957667,0.849613412,0.713908488,0.882075788,0.858031332,0.607233374,0.62066735,1.25977759,0.693725081,1.44475097,0.883231304,0.99168225,0.489746929,0.810430911,0.769702743,1.061873,0.724322577,0.599984156,0.901470471,0.786810693,1.23188625,1.01350588,0.840330213,0.851580816,1.2230867,0.997021376
0.27,0.679334502,0.967094716,0.67479885,1.00908362,0.748658925,1.17388743,0.677608114,0.54682983,0.43103753,1.03637385,1.06912228,0.766727401,0.790560436,1.07701601,0.797672674,0.670721549,1.01685837,0.951559466,0.804408861,1.11096219,0.361434068,1.00145066,1.13618146,1.03484137,1.1896521,0.834900318,1.01264172,1.63322487
0.28,1.02624388,0.682368756,0.672341495,0.916582898,0.806427584,0.719962418,0.157669734,0.49361269,0.333331971,0.998269399,0.820811312,1.13168624,0.6145452,1.02257319,0.845616286,0.714301759,0.753155139,0.877577654,0.89510848,0.68533553,0.559771373,0.938345756,0.757316067,0.751018508,1.16917486,0.903844818,0.789311593,1.11631506
0.29,1.00443354,1.14545973,0.36341033,1.15403609,0.783687416,0.844686944,0.548846692,0.560723914,0.533532702,0.864250461,0.898617759,1.07154487,0.601661328,0.906115279,0.310510792,0.648685672,0.425537259,0.793213869,0.633616276,1.05002534,0.634896805,1.02567171,1.11258164,1.08970762,1.14656551,0.797812417,0.82070629,0.92360068
0.3,0.889402131,1.08303208,0.400903321,0.665886533,0.62029573,1.08469512,0.401224231,0.30354297,0.24094643,0.791130991,0.699131674,1.06815145,0.589364668,1.152656,0.640613449,0.303139475,0.488259918,0.324566492,0.845031236,0.823921569,0.280519072,0.794084621,0.848880319,0.786403497,0.728912868,0.88748041,0.897236773,0.747577996
0.31,0.865244015,0.904289789,0.577687337,0.917260409,0.605238087,0.626410148,0.751893903,0.237753873,0.719834645,1.12976448,0.740094069,1.05634904,0.512439253,0.712362038,0.414639218,0.201404387,0.505966574,0.712108465,0.539558595,1.25736947,0.178252523,1.02659138,0.478715296,0.705428325,1.09164483,0.911668424,0.847758183,0.860635366
0.32,1.00958231,0.85636421,0.279896138,0.637871812,0.5819925,0.576434587,0.156088019,0.485160669,0.280633858,0.92452961,0.782281989,0.965737834,0.441412031,0.743567368,0.318783498,0.239819855,0.093205346,0.480263525,0.690833385,0.72722997,0.418635002,0.817540397,0.647110597,0.752828198,0.932087392,0.521707003,1.16005277,0.62610645
0.33,0.660320748,0.70386561,0.252396393,0.978604609,0.536122046,0.832135557,0.390216887,0.544508866,0.299262629,0.735423915,0.578287166,0.896112312,0.522612382,1.04351974,0.203159392,0.464146527,0.433133591,0.514665041,0.770386922,1.11624136,0.260173047,1.11393314,1.00560029,0.705056131,0.791655049,0.894772656,0.868545355,0.439080731
0.34,0.955805386,0.861699897,0.2520077,0.33230159,0.445966794,0.417399184,0.162548254,0.351696574,0.123244926,0.609555149,0.583568267,0.961678109,0.22308535,0.802709054,0.413916954,0.459312604,0.253132817,0.359985384,0.428306109,0.796685083,0.199239753,1.05495737,0.400665728,0.204483083,0.816403811,0.825165773,0.838880013,0.759296318
0.35,0.533063159,1.03201469,0.417428528,0.560687554,0.416986108,0.351854252,0.17423193,-0.0406148393,0.0280689014,0.461654469,0.0353836836,0.830005258,0.338474112,0.583054551,0.280121552,0.142745978,0.197161628,0.358872556,0.156286407,0.652936803,0.0177078231,1.03364952,0.446021881,0.482986478,1.19153702,0.381733757,0.715913805,0.429898943
0.36,0.837569774,0.730054921,0.256850602,0.493622523,0.182094408,0.23384879,-0.0164183355,0.262937869,0.0363826004,0.68736566,0.664451252,0.672031519,0.114314616,0.716675564,0.380188287,0.272604609,0.456621729,0.181994572,0.184320474,0.590915299,-0.193566392,0.753858274,0.353058289,0.0755234374,0.706872216,0.580785983,0.513572379,0.735290181
0.37,0.72592599,0.852975628,0.017926539,0.765624075,0.414589308,0.128175468,-0.275274528,-0.0476773185,0.377685283,0.756775446,0.0577328599,0.559648856,0.27171729,0.635921217,0.128867597,0.167806845,0.17522698,0.192311388,0.0855494278,0.709752402,0.286499629,0.681930019,0.292649916,0.276225465,0.636612483,0.574056141,0.604681351,0.516423601
0.38,0.819829477,0.892362575,0.383930667,0.698695872,0.387245777,0.405694197,0.29665386,-0.0711076679,-0.0148556448,0.31520905,0.410090051,0.613224002,0.240213128,0.295618609,0.054729206,0.0680144286,0.299818564,0.293304423,0.026294931,0.387395586,-0.227589794,0.908966055,0.547887256,0.485699177,0.905556138,0.169801189,0.677795467,0.443477105
0.39,0.655781182,0.361040143,0.0927323947,0.501648121,0.450167324,0.430640865,0.234499492,-0.11780007,0.15131141,0.26268305,0.0500236662,0.376214201,0.178314462,0.484723688,0.0375295529,0.202131922,-0.305464865,0.305395708,0.413867084,0.623398092,0.0490630368,0.717304313,0.06505606,0.080096233,0.698343,0.197190742,0.49771482,0.707959276
0.4,0.560211134,0.47942688,-0.238623034,0.43014939,-0.0260397978,0.27099467,0.116011544,-0.00757030595,0.313751672,0.202990492,0.482046368,0.301721211,-0.0761274865,0.374670295,-0.0937566671,0.445964997,0.26181892,0.0690950812,0.023775793,0.419203208,-0.219197232,0.383137494,0.18202447,-0.111864746,0.398053323,0.192578763,0.545880409,0.330778014
0.41,0.142803457,0.383635424,0.0245928276,0.2156035,0.111767067,0.191244524,-0.237174991,0.152998487,0.115871914,0.258438706,0.179997493,0.30588701,0.166428181,0.290030776,-0.178417118,0.0171619466,0.0122551907,-0.258898585,0.341916646,0.351924917,-0.0384801911,0.407544125,0.198755776,-0.230363255,0.34982871,-0.0190260212,0.417611096,0.177891888
0.42,0.41952025,0.356920846,-0.208609573,0.457751078,-0.167948398,0.284617821,-0.150977051,0.0815526963,0.147433564,0.31607776,0.0713851668,0.408099954,0.10186098,0.290862185,0.0349663031,-0.0742948231,0.290314679,0.0724900788,-0.0681205779,-0.0470853441,-0.0672072175,0.049323052,0.104299925,0.0674902947,0.686858059,0.402777445,0.622555117,0.0179681102
0.43,0.333164253,0.154496145,0.175232926,0.311438268,0.00725402196,0.249901649,-0.0867268092,0.316978987,0.0439310577,0.514847838,0.124982534,0.0540993903,0.221677245,0.270789623,0.141642193,-0.332913783,0.265922191,0.281828032,0.0445844939,0.229006518,0.127711786,0.250195659,0.118931564,0.360812501,0.311847853,0.387334417,0.417552379,-0.0280009175
0.44,0.204862282,0.532597079,-0.18315763,0.202776225,0.0226030469,0.544045402,0.225210905,-0.135739757,-0.0715428708,0.0437861507,-0.0808856163,0.266939695,0.0779890811,0.12921089,-0.062796861,-0.00241945433,-0.0385463067,0.2698189,0.0573684867,0.0276323262,-0.0342095193,0.063460386,-0.236138473,0.15498092,-0.00757136969,0.195455885,0.10024417,0.399554664
0.45,0.476711884,0.276799506,-0.288351402,0.0172691659,-0.071344514,0.0935858669,0.247384499,-0.14142359,0.0667811017,0.264989204,0.152581759,0.212196757,-0.27510704,0.0527002793,-0.214887402,0.165755381,-0.205834785,-0.100222938,0.291960913,-0.0195051288,0.373322121,0.298586961,-0.0104689172,0.360183642,0.278745292,-0.121538571,0.109270268,-0.04849838
0.46,0.172145849,0.424392071,0.047868315,0.635234077,-0.0442394315,0.0570652214,0.0765884464,-0.0314327055,0.0990829476,0.0802138895,0.0458751584,0.283183228,0.0502588882,0.176016152,-0.0930230391,-0.135348465,0.0263205995,0.0213475557,0.0114278275,-0.210511261,-0.103560381,0.342013692,0.129296521,-0.0620154937,0.297532204,0.0732454276,0.140237678,-0.204352059
0.47,0.253515961,0.26989676,0.0908316186,0.41814429,-0.0620564972,0.167862195,0.275071835,-0.154695178,-0.204449896,-0.0990451821,-0.0981250773,0.225090999,-0.0993409995,-0.183945496,0.160668561,0.224479136,0.141107222,-0.255357323,0.349912331,0.256496947,0.112667499,0.0502808309,-0.280213195,0.060117193,0.400759369,-0.0284848473,0.288314515,0.198537759
0.48,0.00827969691,0.115502674,-0.195938056,0.0575547024,0.146027551,0.0139784483,-0.0704769255,-0.0926687479,0.126066318,0.217984297,0.0324031011,0.201767005,0.0603073198,-0.0903067028,-0.109867876,-0.0707253759,0.190470602,0.0346317966,-0.315791107,-0.199224995,0.0274869641,0.0278805876,0.164737026,-0.00850457162,0.135761334,0.104981261,0.149345694,-0.0424733292
0.49,0.0403830206,0.330431751,0.212215049,-0.0467477373,-0.165687685,-0.0545493285,-0.243076328,0.00990542404,-0.068712503,-0.0102360102,0.0610484247,0.202362807,-0.18748054,0.178776008,-0.0504605305,0.146189233,-0.130705986,-0.20393492,0.107981617,0.14669292,-0.0299542374,0.0718333397,-0.0536799958,0.198549315,0.194734795,-0.0131996241,0.0942536052,0.0899383466
0.5,0.247083899,0.191335167,-0.0691416621,0.0438795223,-0.0208870254,0.112519803,-0.144159006,0.00429024768,0.00461985779,0.0734800176,0.117130457,-0.306887288,-0.122896973,0.0948617809,0.0339458652,0.205140407,0.145012125,-0.215783073,0.221432993,-0.145065113,0.0122667276,-0.0266939128,-0.295207279,-0.016391434,0.391964078,-0.0860174756,0.135499217,0.0825858517
0.51,-0.15407406,0.0651562022,0.212501388,0.062834753,0.144629614,-0.217160118,0.0502491549,-0.00622115426,0.200695162,0.0297396219,0.097693599,0.0364125855,0.0679672211,-0.246859179,0.00902051219,0.15332944,-0.311938593,-0.238464781,-0.032290164,0.275714462,-0.0475394893,-0.260836878,-0.00140856769,-0.0536352248,0.11554601,-0.00417399818,0.461823779,-0.11210554
0.52,0.234528742,-0.171561059,0.0422736378,0.28412777,-0.010714726,0.0713877218,0.0149652201,0.161306991,0.0171692292,0.000541809086,0.00785561749,0.183141858,0.120775808,-0.268678232,-0.121389685,-0.0539313155,-0.0789590215,0.111129189,-0.0990063373,-0.00307733194,0.085235646,0.137566285,0.294741954,-0.18757721,0.414284767,0.289021147,-0.168673145,-0.0273253033
0.53,0.0965512036,0.226209937,-0.121221678,0.192619071,-0.108277719,0.0866957023,-0.0710855345,0.0571375452,-0.0774804418,-0.107849937,0.254028752,-0.115016871,0.0891627489,0.0986239788,0.0566391362,-0.195515988,-0.00445643209,0.052036169,0.0971721141,-0.266499562,0.018748381,0.272509899,-0.255029176,-0.10219977,0.0254223657,0.158532055,0.118751292,0.131187555
0.54,0.0595866182,-0.0910502637,0.0573963861,-0.165019103,-0.104928957,-0.110874343,-0.155950878,0.0684840678,-0.129775233,-0.210963053,-0.172725672,0.0809106364,-0.100591178,-0.133451567,-0.0399876407,-0.0138295321,-0.310462195,-0.15176377,-0.137360703,-0.167366881,0.121923889,-0.0995941178,-0.0159205466,-0.0681521021,0.639760636,-0.0721855292,0.373792205,-0.0202726204
0.55,0.0856494646,0.00324519066,0.174354871,0.0340113792,-0.146544293,0.0224495367,0.051670021,-0.285661073,-0.0376532423,0.074811827,0.20344913,0.179874649,-0.0702915518,-0.152607079,-0.0415402987,0.215094204,-0.366149357,0.0688792882,0.17007896,-0.0576271731,0.044422133,-0.0085406448,0.16196421,0.0918013584,0.124348672,-0.0621019366,0.227741039,0.0913785383
0.56,-0.00462732511,0.0910734895,-0.0734731218,-0.303970767,0.183883744,-0.0290047479,0.0450229544,0.029368596,0.0406400807,-0.194155373,0.317235616,-0.10820484,-0.213876829,0.264874565,0.00277097968,-0.11749239,0.175993425,0.14642111,-0.236533164,0.168593103,0.276452324,0.00108158951,0.126617889,-0.212293773,0.372391681,-0.023009306,-0.0596337762,-0.074915267
0.57,-0.300515121,-0.229052841,0.282829687,-0.0829397505,0.132539997,0.148211399,-0.171759221,-0.0707630758,0.0567110284,0.0786063926,-0.00687679239,-0.118745955,0.205969663,0.124347665,0.0682209566,0.151060759,-0.105062371,-0.0734959151,0.275582366,-0.0255009463,0.122741877,0.185975585,-0.282433418,0.0663880244,-0.0503978223,0.215750791,0.298375549,0.147413218
0.58,-0.363868442,-0.033124524,0.204669082,0.131980623,0.248376096,-0.0275780369,-0.21744253,-0.0481368606,-0.118594595,0.177804616,0.166909191,-0.260348703,-0.0806309454,0.079541679,-0.0856895966,0.235880138,-0.2558667,0.109526638,-0.140107274,-0.152664241,0.076164518,0.26065403,-0.168521423,-0.069135219,-0.0588381177,-0.195356251,0.0355000797,-0.0076009878
0.59,-0.159290909,-0.150796172,-0.121428473,-0.256577838,0.119850075,-0.0619843353,0.0463234966,-0.0486553051,0.120291401,0.0825076129,0.162428406,0.208453377,-0.144394535,-0.028250942,0.214214586,0.00710483563,0.172276619,0.300194341,-0.16655744,0.200135256,0.169663569,0.0562815103,0.256746783,-0.0507472076,-0.110212419,-0.0261661666,-0.00780290898,0.228818094
0.6,-0.188359031,-0.0193428895,-0.0233468789,0.0743791175,-0.162648728,-0.0868922512,0.0225547341,-0.113030332,0.334115212,0.239872787,-0.025585343,-0.142861524,0.134341908,0.0855049573,0.150920141,0.0678308414,-0.233417424,0.0195511684,-0.0827600581,0.133395321,-0.0748883813,0.193676285,-0.101062429,-0.266762272,0.0796521594,-0.150082549,0.00617687172,-0.352111679
0.61,0.159291645,-0.114026522,-0.199823232,0.0406139803,0.0382647032,-0.0411272968,0.286570181,0.13429165,0.155479519,-0.198007332,-0.0526990921,0.054383712,-0.0323577873,0.0763741177,0.296434445,0.12380353,-0.120507242,0.170948395,0.0115615024,0.0840586438,0.0831033442,-0.505112011,-0.206498101,-0.165879129,-0.190890566,-0.156401537,0.109607799,-0.00816239785
0.62,-0.12099442,0.208128549,0.12385132,0.0702890814,0.183572173,0.106138285,-0.0550414442,0.0785921043,-0.10828246,-0.0908671218,-0.238912899,0.124916601,0.0568717594,0.150565353,0.26107454,0.0244142886,0.206310899,0.0543303196,-0.0516265098,0.186651803,0.152977449,-0.145994246,-0.110162594,-0.080507665,-0.0585222406,0.267571129,0.0569498768,0.07124017
0.63,-0.14791829,-0.0309571448,0.155376241,-0.0473964873,-0.29438263,-0.189315698,-0.0513707023,-0.267472337,-0.0328356824,-0.0570607857,0.077725232,-0.194529118,-0.143352532,0.22166325,0.0299824824,0.203901973,0.137092226,0.138603282,-0.00371305578,0.187588266,-0.0338632647,-0.126254777,0.135852655,0.31986904,-0.106914579,-0.242104632,-0.169401356,0.22109992
0.64,0.0468181449,0.0850562887,-0.294020681,0.171026672,0.128588319,0.0692363638,0.158718699,0.196793303,-0.201182013,0.13627521,-0.0855236208,0.130222902,-0.015547514,0.0452268341,0.400333388,0.26149631,-0.00893672509,-0.0519615595,-0.114804568,0.24926772,0.316094265,0.0899367685,0.116324292,0.190701159,0.0880330675,-0.126457379,0.00530341238,0.0468851897
0.65,-0.0686508039,-0.281976569,0.0856220372,0.197124136,0.0137253562,-0.0548259353,-0.146350753,-0.0018004629,0.0385167662,0.152453989,-0.00387249949,-0.210373981,-0.169892565,-0.355919958,-0.0209432564,-0.0529162688,-0.0308821881,-0.106814557,0.254194983,-0.101465901,-0.0730418654,0.143608408,-0.226370534,0.0362417797,0.135108933,0.103656974,-0.0385063215,0.0958097978
0.66,0.0467177835,-0.0722255509,-0.192409448,0.0370949822,0.046517747,0.0549405505,0.0748214457,0.253403833,0.443395647,0.0571296323,-0.00132226443,-0.0129880438,0.121807722,-0.00326370123,-0.0646144364,0.0869058949,-0.0233453592,0.0473360151,-0.16916022,-0.0508000827,0.117805169,0.11122825,-0.226984237,-0.127277466,-0.170091102,-0.0601884913,0.0865647107,-0.0735582694
0.67,-0.00814491027,0.0413012404,0.260662009,-0.0245463268,0.105367815,0.183975968,-0.0207772702,-0.0149270079,0.141538879,0.0212727672,0.43327988,-0.155530349,-0.0773306069,-0.337946737,-0.175927393,-0.102083816,-0.0879495493,-0.00484276495,-0.128420731,-0.00980171698,-0.167475113,0.093772122,-0.227030752,0.027566154,0.209698527,0.0637465412,0.1580425,0.0127086145
0.68,-0.0982691091,0.339805656,0.0449496798,0.119526964,-0.119549753,-0.103008226,0.387538521,-0.420174745,-0.181183531,-0.174829255,-0.135605776,-0.0198400799,0.122840986,-0.166357597,0.0570831878,-0.0558924748,-0.1626234,-0.106928388,0.0870791935,-0.0197050292,0.0898919636,-0.161989136,0.0125232186,-0.149568419,-0.0870420908,-0.125331522,-0.186760986,-0.276863754
0.69,0.064761434,-0.119081435,-0.0182063276,-0.128509556,-0.101387148,-0.227892846,0.0786942211,-0.309939049,0.0116905337,-0.0866247071,-0.136060971,0.00467386738,0.0602439497,0.254895884,0.0293732103,-0.173869425,0.0830876693,-0.128905106,-0.1122726,0.0473604323,-0.104090736,-0.102221416,-0.0300760794,-0.114791868,-0.216963144,-0.0444131393,0.0571585097,0.0465425622
0.7,-0.0411322517,-0.071384529,0.0562528962,0.0481962743,0.0459026299,0.185777425,-0.183774988,0.111641197,-0.169567823,-0.244799536,-0.16773338,-0.10592819,-0.0667130641,-0.0800342837,-0.0897014973,-0.100263431,-0.0835698946,0.156153718,-0.142378366,0.118644488,-0.129932419,0.316780372,0.176003417,-0.155468528,-0.0980283749,0.0164601138,0.215275081,-0.194951601
0.71,-0.224553526,-0.143524125,0.151165011,0.150355881,0.236577655,0.11408945,-0.0966536484,-0.116675827,0.116369563,0.22656432,0.411863111,0.00164900575,-0.0934851653,0.0384020376,-0.0760755799,-0.0330852402,0.03910965,0.154365066,-0.178362035,-0.12855991,0.103924463,-0.213220528,-0.0900792879,0.0207074737,0.0850369784,-0.000462771811,0.00326728013,0.0563109376
0.72,0.338027058,-0.01099138,0.166974043,0.0241647731,-0.237591147,0.0893581317,-0.115037651,0.117998868,-0.228159591,0.151001773,0.0323601604,0.00091975353,-0.136703191,-0.153692042,-0.0474719192,-0.124186456,0.010260491,-0.0583435055,-0.0441875154,-0.0475686622,0.130799614,-0.0965574491,0.065144581,-0.433142922,-0.0675478565,0.0262113491,0.0700156632,-0.0201928388
0.73,-0.0392346574,0.17855306,0.105977671,0.117639514,-0.168778358,0.0867225823,-0.0948515081,-0.183708895,-0.00705908168,0.140448756,0.317101598,0.16149193,0.132683508,0.03597266,-0.196817987,0.152454991,0.367767552,0.0332703744,0.14699152,0.268199447,0.00256277265,-0.123307859,-0.080713646,0.108686804,0.265265641,-0.292931062,0.157242176,-0.035621567
0.74,-0.167222266,0.163527786,-0.238414685,-0.29724706,-0.00847809014,0.200167849,0.314385016,0.163390707,-0.169747053,-0.0576833496,0.272664354,-0.0154947346,-0.0890041968,0.0228344092,0.172343806,-0.0442199768,-0.114108371,0.25243287,-0.00651038407,-0.125140974,0.141897256,0.17308638,-0.0380834821,-0.148800199,-0.23763352,0.245101052,0.0281667018,0.13361671
0.75,0.0986915363,-0.112037112,0.303719252,0.101821182,-0.0328827147,-0.101119649,-0.0884238327,-0.33316793,-0.16294864,-0.0381860863,0.323194969,-0.0780329902,-0.201115764,0.372313748,-0.139966633,-0.525922852,0.117625085,-0.134331973,0.0457354178,0.0967149212,0.120963846,0.0395347583,0.152221375,-0.113342063,0.52200916,0.00274474312,0.0721757677,-0.154905888
0.76,-0.101210259,0.0783304628,-0.176079646,-0.130467867,-0.198511055,-0.0127936142,0.0302736468,-0.113836998,0.0145823303,0.182849373,0.109418967,0.158580533,0.0411972283,-0.271114443,0.0342657329,0.0487522982,-0.10854073,-0.325016652,0.321112197,-0.0114781714,-0.296522938,-0.0805865333,0.305596058,0.192349528,-0.018307574,-0.0245179873,-0.203638204,0.0268651085
0.77,-0.143198671,-0.0693735355,0.195922044,-0.290304787,0.156934345,0.0108488975,0.10061335,-0.137312666,0.00312659787,-0.236134608,-0.0701990913,-0.0432038684,0.0442629145,-0.125229627,-0.129369323,0.064086487,-0.169668809,0.118938773,-0.107148866,-0.0744120119,-0.248660541,0.0223473838,0.107905234,-0.277440969,0.017689812,-0.157550395,-0.11444048,0.148580685
0.78,0.12934842,-0.133639518,0.284051176,0.0212887239,0.1059782,0.086830538,0.041811475,0.171677726,-0.126811136,-0.140941217,0.0456045794,0.185030843,-0.15849034,0.100806558,0.144668973,0.0299783367,0.169793414,-0.137592819,-0.0120840309,0.087675342,-0.122673975,0.0664897832,-0.350147699,0.126799504,-0.217395916,0.245176685,0.0276743612,-0.000569564733
0.79,-0.0171055642,0.179865639,0.177594414,0.271130593,0.0941191811,-0.000682988091,-0.0101680483,-0.173309999,-0.0323699723,0.240975598,-0.368020104,0.0328312732,0.0559330868,-0.0526559603,-0.0647447661,0.261741956,0.119644633,-0.00256237244,-0.197833221,-0.170198296,-0.0728602373,-0.166904854,0.120090359,-0.109535582,0.111381928,0.193147466,-0.0822675837,0.0869349945
0.8,-0.0254873015,0.250340128,0.0505642504,0.101795352,-0.0591643873,-0.173507604,-0.10283254,0.120219209,-0.0833364002,0.324164432,-0.0430291352,-0.110082174,-0.0423965679,0.227181191,-0.0348978091,-0.104576789,-0.143003579,-0.304034901,0.200676035,0.0639916816,-0.00965103808,0.184851724,-0.0492190764,-0.0723326564,-0.111627841,-0.0384256632,-0.240122071,-0.167082353
0.81,0.420653005,-0.139333548,-0.0826369522,-0.188126978,0.018069869,-0.125772157,0.0225042691,-0.214106404,0.14647857,-0.26133476,0.120297199,-0.0335980474,0.00646419122,-0.22385805,-0.238535864,0.0552899229,0.295146317,-0.252662009,-0.156156214,0.184369611,-0.110244529,-0.161839212,-0.094162693,0.371009469,0.0809899381,-0.292389337,0.168052496,0.195110323
0.82,-0.231554606,-0.0490503983,0.158742708,0.110135452,0.275888614,-0.217090893,0.00523182896,0.0519273759,0.0934520197,-0.221824727,0.0409664204,0.121870273,-0.099997408,-0.206630072,0.0435591098,-0.297023899,-0.186402736,0.0304106558,-0.104103915,-0.0262623131,-0.00688019243,-0.105758663,0.061614659,0.0960168065,0.0484356708,0.200244617,0.00924785495,-0.030036626
0.83,-0.252689995,0.0268504004,-0.0498062895,-0.207152864,0.0674998244,0.117505601,-0.135871831,-0.00905502586,0.271303821,0.316006459,0.0499181191,-0.0176628261,0.198118036,-0.151845369,0.0937669683,-0.105674464,0.0465742775,0.144969514,-0.140294898,0.339209854,0.124460279,0.134357102,-0.124714374,0.0938961077,-0.0197805307,-0.0622799575,-0.199197233,0.0420672648
0.84,0.12696659,0.100991646,0.0555734963,-0.135944641,0.315518302,0.136388437,-0.117554715,0.171718403,0.0317085644,-0.0179435443,-0.10745253,-0.110301558,-0.100998742,0.379299366,0.169764878,-0.145871191,0.201717677,-0.301540156,0.228145086,-0.0852533145,-0.0586255416,0.150184635,-0.0671286332,-0.0951613919,-0.0695244539,-0.0782589921,-0.0764447808,-0.168582332
0.85,-0.194683623,0.328681365,-0.32898458,0.427753032,0.274095539,-0.234421304,0.0637749841,-0.0848009398,-0.247748916,-0.095099772,-0.111044804,-0.263741453,0.0670616021,-0.0616213236,-0.0827184151,0.0582516012,0.00230655059,0.146332013,-0.0376562892,-0.311757284,-0.0486491789,-0.135892868,0.0102116096,0.0445533575,-0.141393657,0.222776858,-0.212752194,-0.0386449866
0.86,0.0656909412,0.254644733,-0.0354130032,0.204419261,-0.2360565,-0.298221398,0.362220377,0.0825408985,0.062760276,-0.00826503998,0.209356409,-0.0650384234,0.266148317,-0.0405171718,-0.0822342468,0.0579655261,0.290290152,0.0361879262,-0.144292306,-0.00554213569,-0.293847569,-0.203959545,0.238079812,0.201249891,-0.1102872,-0.0137579112,0.10921814,-0.0858267963
0.87,-0.00848828372,0.122936402,-0.0155282089,-0.0575178219,0.210440002,0.136960155,-0.0582144417,-0.222468479,0.190345769,-0.0769116011,0.158985165,0.031766025,0.174385441,-0.0368911567,0.0879008661,-0.250658642,-0.0506837076,-0.369649183,-0.160308295,0.0895672677,0.27600556,0.184395418,0.164242871,-0.0297754052,-0.151554893,-0.0643795841,0.16719766,-0.096620744
0.88,-0.0799349239,0.00405759472,-0.245854895,-0.135059086,-0.131848988,-0.0538953253,-0.00452550703,-0.0595500251,0.270612397,-0.015476945,0.0590834534,0.57128403,-0.0649184477,-0.0130735092,0.0650706547,0.0112336648,0.00220601842,-0.025758997,0.062829161,0.17493386,0.174701285,0.101178056,0.26018092,0.385801197,-0.0835548113,0.208861716,0.0994367007,-0.0392142597
0.89,-0.103435496,-0.115343517,0.0306526558,0.294256879,-0.225295145,0.145637666,-0.0547560642,-0.0660091556,0.315257009,-0.307394944,0.0227979507,0.00745503233,-0.417180113,0.217963404,-0.338338333,-0.289559667,0.108799219,-0.309774963,-0.211988718,-0.179899363,-0.258076459,-0.172266547,0.106611549,-0.131931343,0.0578042557,0.00672805272,-0.315371804,-0.146989146
0.9,0.298056135,-0.262032616,0.259400656,0.0583604572,-0.0618318338,0.05222177,-0.207011769,-0.0207806872,0.107591802,0.196653493,0.252731345,-0.186492787,0.174885273,0.117083196,0.0802890938,-0.272173957,0.021206908,-0.0398944507,-0.0012640068,0.149612162,0.184731239,-0.134902817,-0.0323599656,0.115345126,-0.0958299043,0.0139614225,0.0462627917,-0.453181198
0.91,0.082205599,-0.00120368391,-0.011620049,-0.0708888261,-0.0679196724,0.0670154875,-0.144611211,-0.121376397,-0.267586453,-0.0949370069,-0.0100033194,0.144183112,0.0672756297,0.130930796,0.165992404,-0.123390645,-0.00899464026,-0.353182469,0.115541127,-0.206191778,-0.0877213532,-0.120957494,-0.0776719859,0.0594945542,-0.248358645,-0.313854269,-0.0547294696,-0.0726870423
0.92,-0.0400656773,-0.287795531,0.00782556586,-0.052556587,-0.0531992643,0.000374648976,-0.161600985,-0.0715258543,-0.0198361426,0.284561468,-0.0492840494,-0.150863091,-0.204875036,0.100521991,-0.00512983778,0.126036361,-0.104176263,-0.0151118673,-0.318160005,0.02660387,0.137950305,0.273263402,-0.149078199,0.224928243,0.0388796421,-0.129798456,0.0758496045,-0.0741371566
0.93,0.289195723,0.0922314208,0.107802447,0.0553101526,-0.176886784,0.0114346365,0.0726029791,0.0400788803,-0.0609948032,0.119355887,-0.114927748,0.0798864377,0.019530111,-0.0369976037,-0.156767301,0.039199359,0.0598475468,0.010418766,-0.0956993734,-0.165781343,-0.190589553,0.359196366,-0.0175482418,0.0723379196,0.318240048,0.0799621473,-0.088796248,0.172976338
0.94,0.0679978744,-0.346281107,0.0373191656,0.146855405,-0.205981153,-0.261221958,-0.0323594603,0.0621883773,-0.0477800218,-0.0861665032,0.0569077752,-0.107311245,0.0993191089,-0.205573119,-0.0151481984,-0.106084259,0.195913752,-0.17046284,-0.163228405,-0.0524592642,0.104155554,0.0250666401,-0.137793478,-0.0645742392,0.0131342189,-0.175123954,-0.16173642,0.0608382129
0.95,0.0378991788,-0.0122298633,0.25945544,0.194655852,0.0546779018,-0.245830039,-0.184063648,0.280296464,-0.105196152,0.0503497826,-0.180578582,-0.033001644,0.0974026305,0.199397192,0.197192388,0.286664617,0.0613170181,0.107163611,0.142485052,0.0707307692,0.0598780391,-0.109052394,-0.199298977,0.0754167926,-0.10336619,-0.187945231,-0.463317376,-0.0595707159
0.96,-0.140384254,-0.10327191,-0.137395115,0.0143087121,-0.00365887269,0.100881664,0.129554063,0.0892851173,0.165874687,0.0501321743,0.268104246,-0.0029289467,-0.0551442594,-0.323846661,0.0257903917,-0.0142230427,0.251269788,0.171617108,0.0504349337,0.0492318608,-0.058235654,-0.0670522647,0.249660621,0.274795892,0.23065938,0.182008717,-0.016299225,-0.096841552
0.97,-0.0487582808,0.0236997526,-0.139099962,-0.108980066,0.0520462463,-0.253008238,-0.00577557608,0.196598299,0.0462219827,0.0264184189,-0.215933772,-0.0657949501,0.121555913,0.146503179,-0.0389972026,0.0400396576,0.0606789377,0.406457411,-0.159210488,-0.28398948,-0.137735383,-0.163765917,-0.287681498,0.0286355197,0.0892458116,-0.226265714,0.115456855,-0.225225699
0.98,-0.176135477,0.214386437,-0.138643007,-0.0815459476,-0.166619555,0.119833675,0.0200041265,0.0737150354,0.13143309,0.0910432911,-0.128749406,0.128856567,0.0320557238,0.00606309126,0.00217522596,-0.213415809,0.101071835,0.0593765767,-0.269423344,0.0165599869,0.168377777,0.0407261645,-0.143747842,0.0920281576,0.0182083136,0.231228237,0.158718863,-0.0605270051
0.99,0.00339496223,0.175443808,0.097092624,0.17139391,-0.287582762,-0.185857785,-0.0749918297,0.204938557,0.135791359,-0.108124016,0.123050924,0.0258986254,0.0607477583,-0.0217306321,0.011946501,-0.0660560787,-0.303231083,0.0629719631,0.132429565,0.150452212,0.0200139879,-0.129397937,0.0796857374,-0.163511505,-0.279793867,0.112335822,0.240585491,-0.0417343078
1,-0.130506045,0.136982986,0.351419944,0.140978209,0.132825405,0.0127596945,-0.0428319369,-0.0829807112,-0.0515047499,-0.0588424991,-0.041864812,0.0174523896,0.1655132,-0.0371893308,0.165974443,0.0175789468,0.176476441,-0.0907282438,0.092646032,0.188368056,-0.288755075,-0.147328173,0.229848338,0.196428836,0.173913504,0.202978492,-0.11191927,0.141306799
""",
"""Time,T1,T2,T3,T4,T5,T6,T7,T8,T9,T10,T11,T12,T13,T14,T15,T16,T17,T18,T19,T20,T21,T22,T23,T24,T25,T26,T27,T28,T29,T30,T31,T32,T33,T34
-0.5,0.164023569,-0.158183074,-0.116177703,-0.174143678,-0.113267352,0.0534836583,-0.0250533049,-0.166531524,0.0675962361,0.0439072219,0.494858283,-0.213901879,0.192357404,0.0951688096,0.316818217,-0.0280248615,0.00963881104,0.0795442415,0.200574696,-0.258665767,-0.231839242,0.0528395369,0.161007919,-0.0487295109,-0.252071784,-0.0208801967,-0.102037402,-0.0965940188,0.0202419167,0.090426211,0.166751499,0.103391363,0.261475287,-0.0232832606
-0.49,0.2122566,0.427164955,-0.197511125,0.332358835,0.246318505,0.127262159,-0.0268939749,-0.204348237,-0.104996482,0.453222771,0.289616001,-0.0553452952,-0.143781809,0.050966786,-0.0141865815,0.0608318173,-0.238539796,0.403850938,-0.0276309559,0.108760219,-0.123033521,0.0800803702,-0.1435322,0.388001125,-0.069866597,-0.14970232,0.0621100488,-0.24911108,0.218310297,-0.128182638,0.0734796972,0.171446271,0.121535312,0.0472714451
-0.48,0.119074723,0.0400914598,0.0155534099,0.0828797033,0.200383959,0.360365599,0.132047866,-0.0686114176,-0.304969957,0.239642222,0.157927061,-0.122357665,-0.197078405,0.0307090431,0.0347949756,-0.0919833012,0.194041232,-0.216212028,0.109289499,-0.426768715,0.162551332,0.159300014,-0.133420022,-0.0274663252,-0.0211635795,-0.0250613372,-0.278553245,-0.00431161441,0.108380866,-0.295834374,-0.347515733,-0.118449136,-0.0519304212,0.335133775
-0.47,-0.312979628,-0.232752867,-0.281200368,0.0960465716,-0.351379101,0.118174591,0.280444182,-0.0413037684,0.133947983,-0.0109850737,-0.0195282889,0.0245116845,0.0775169981,-0.0298310114,0.0683223332,0.515585792,-0.29132972,-0.146021843,0.00985966887,0.125400533,0.00795379929,-0.306184954,-0.0872858113,0.250872603,0.286382526,-0.130214384,0.0714529983,-0.171501635,-0.311432381,-0.0508211557,-0.357285834,-0.123996303,0.168494254,-0.283944114
-0.46,-0.203620942,-0.467472273,-0.284433578,0.30775082,0.297745208,-0.187026706,0.443987893,-0.0653918929,-0.193098557,-0.218888252,0.210060108,-0.0324549688,0.00476489232,-0.160845242,0.281464924,-0.101195112,-0.262186194,-0.300635814,-0.0582904094,0.269418477,0.215051801,-0.149674538,-0.53821656,0.0452800838,0.0947921309,-0.253031185,0.0429652257,-0.232668982,0.221663871,0.252992157,-0.101668898,-0.249569903,0.157956874,0.000327354474
-0.45,0.140814483,-0.167179193,0.393593507,-0.377354188,-0.303858245,0.132533046,-0.188295197,0.109017145,-0.203485546,-0.11739922,-0.13384537,0.293190403,-0.017245784,-0.0525718573,0.0585595515,0.338732298,0.0467182022,-0.0668249374,-0.214675721,-0.110807239,-0.0276365173,-0.22170361,0.182069195,-0.243650712,-0.343391767,0.168088562,0.200671617,-0.04561124,-0.258858221,-0.363421627,-0.0889435499,-0.209434955,-0.25388979,-0.246109898
-0.44,0.001294515,-0.293879136,0.0937010579,0.100687937,0.0890999176,0.193064088,-0.0539446114,0.232589997,-0.286564476,0.000746865625,-0.322956313,-0.0898664034,0.290595635,0.0977971057,-0.29833242,-0.118867143,0.0352077757,-0.23347082,0.207206504,0.310495958,0.0855812146,0.0848945186,0.220948644,0.0309143202,-0.115085903,0.390962983,0.251985468,0.0575940479,0.148434838,0.176777829,-0.0705845743,0.202708431,0.00268008228,0.00225464414
-0.43,-0.222502637,-0.0777859743,-0.185986496,-0.282133461,0.0389526336,-0.169010008,-0.344008235,-0.00386777854,0.198702455,-0.0387838446,0.347529005,0.381172865,0.0855179277,-0.0186007565,0.323055688,-0.0470027949,-0.189748643,-0.263354212,-0.0770260563,0.0724453079,-0.329738575,0.286648932,-0.0914159022,0.0672003298,0.1563435,0.0101551606,0.0248204475,0.147777442,-0.418638377,-0.215936071,-0.0687992376,0.391485009,0.137538621,0.00865902934
-0.42,0.0420741329,0.0137766228,-0.154048845,-0.0277463961,0.142446277,-0.141801835,0.0350159219,0.220989884,-0.0205786404,0.105123324,0.137547082,-0.0672578253,0.285594596,0.0368580629,0.192255822,-0.139043453,-0.249193609,0.120887968,-0.269572276,0.112774242,0.113098908,0.472084397,-0.0528240489,0.205258289,0.0029430641,-0.102473447,-0.378123673,-0.386660891,0.0303797173,-0.0602389734,-0.208212376,0.186540172,0.227270686,-0.0350191964
-0.41,0.105386083,0.274059866,0.300797775,0.24442639,0.263174437,0.173127856,-0.122466555,-0.153868552,0.0624386534,-0.135583589,-0.117023574,0.0362009273,-0.10788499,-0.171601123,0.0377311039,0.0185940439,0.0421818186,0.0659999813,-0.0722656125,0.447054185,0.176182717,0.212242006,0.0652404216,-0.11544636,0.135104097,0.122602169,-0.157809072,-0.0613109504,0.219325437,-0.107455195,-0.215473842,-0.085617712,-0.140329749,0.0188406565
-0.4,-0.115619586,0.0167263429,0.321475328,-0.20567575,-0.00707247464,0.0678103863,0.116123327,-0.283748268,0.0615231128,-0.298438655,0.137709241,-0.0357609355,-0.0453468345,0.126858391,-0.0382790706,-0.112980794,0.137526407,0.229638847,0.219751773,0.235933988,0.0403614592,0.0110034378,0.0905123188,0.213761139,-0.0039273948,0.284467093,0.0656520869,-0.0926541506,-0.0883763988,-0.000117951087,-0.0613121313,-0.0714353049,0.162044221,-0.0865783524
-0.39,0.00923500743,0.0497466113,0.111623396,-0.137729339,0.120749355,0.108482557,0.070347186,-0.0989419143,0.0843036868,0.261292256,0.0558590468,-0.0638261635,0.133325514,0.00233077335,0.322574797,0.175335965,0.193701286,-0.121488732,-0.159953083,-0.155140709,-0.0834147958,-0.289689187,-0.329913448,0.169778179,0.0626986134,-0.0282700987,0.048410423,0.0336386025,0.356743752,0.121507502,-0.0168756072,0.0965758268,0.197724215,-0.0596518786
-0.38,-0.186385137,0.257189981,-0.0765145892,-0.11235499,0.216849219,0.270570493,0.169482421,-0.289853326,0.2944693,-0.357553079,0.291801011,0.0432617487,-0.292834357,-0.100065455,-0.0898067417,0.129451133,0.135487133,-0.256750345,0.102823794,0.162657807,0.134762738,-0.181625352,0.168471645,0.0244234648,0.0911405749,-0.287632578,0.314717948,-0.0153013127,0.00903723706,0.0132679927,-0.163217291,0.317175658,-0.00469947249,-0.133496626
-0.37,0.0167967837,-0.104322953,0.0839090733,-0.0904852827,0.248805614,-0.201248659,-0.384625549,-0.249613408,-0.280539386,-0.20161044,0.210739697,0.142897442,0.151405731,-0.150045398,-0.0297012412,0.105548292,0.0959773542,-0.283353941,0.163193047,-0.191555667,-0.0448527009,-0.0272874719,-0.060147692,0.133867255,-0.119054884,0.0575649425,-0.18595272,-0.0606250604,-0.0569361618,0.0171800936,-0.0647195912,-0.250418126,-0.165848307,-0.397754392
-0.36,-0.0530422305,0.105864643,-0.0498250724,-0.0633424733,-0.476418142,0.238386167,0.0694022228,0.0896781531,-0.0903275135,0.114970903,-0.0691409784,0.174483207,-0.0411459647,0.138303283,0.182670183,-0.222350164,0.169520691,0.100347961,0.0453408768,0.00148416094,-0.0593618403,0.120362177,-0.0491099214,-0.256237911,-0.160493615,0.21649507,-0.0741513426,0.162933913,-0.151646535,0.136804105,0.26976533,0.0882394836,0.304343304,-0.303225809
-0.35,-0.0302353508,0.0260437346,-0.0739975301,-0.0898778305,0.156797941,-0.129439454,0.0385176327,-0.156642876,0.386227378,0.0624671801,0.0231789883,-0.0675193554,0.154398959,-0.369232482,0.190666919,0.0589855308,-0.0812781864,0.0233988877,-0.0885911309,0.22166616,-0.137111642,0.113458288,-0.00738657204,-0.15848106,0.34938349,0.481911663,-0.0168736285,0.405973147,-0.105276469,0.265443666,0.0939214046,0.0309946069,0.136702584,0.0185554608
-0.34,0.133696348,0.00458142592,-0.259022653,-0.23334633,-0.0476339273,-0.262505428,-0.300441154,0.0792390552,-0.10029881,-0.0779768339,0.173985196,-0.0424934091,-0.014102681,0.112059728,-0.0758970408,-0.100076022,-0.202034303,-0.25041086,-0.427597109,-0.0245594527,-0.246180077,-0.0103855062,-0.271428975,0.156263872,0.0993097954,0.113888483,-0.216493041,-0.112985249,0.0470789829,-0.0817847027,-0.105600783,-0.302799642,0.683658807,0.167411789
-0.33,0.209754,-0.188009028,0.0495822879,0.357621451,-0.000933589821,-0.088779378,-0.259391986,0.257393597,0.0625619815,-0.226164804,0.319077933,-0.0607337469,-0.0730597785,0.159768548,-0.213199226,-0.0211252442,0.0226821572,-0.252304411,0.322845598,0.218678535,0.112345623,0.0517715231,0.210903612,0.136910219,-0.130421215,0.0314370043,-0.125881961,0.186887248,-0.0125584825,-0.281433135,-0.0382124015,0.0572387691,-0.0192807803,-0.348406174
-0.32,0.32138294,-0.186158235,0.166062994,0.0980089511,-0.0160005232,-0.15329505,-0.141120047,0.00273863301,-0.273284597,-0.201112342,0.0548665331,-0.0569233399,0.0918603235,-0.12732315,0.2330535,0.0532726751,0.182036221,-0.501772829,-0.00495631689,0.0117346963,0.340831891,-0.121048125,-0.126125735,-0.0920794125,-0.132025888,0.114160668,-0.0856604327,0.291243081,0.0135655358,0.0636846115,0.246285502,0.105442151,0.0114295257,-0.125148167
-0.31,0.0431090245,0.399240824,-0.0943376464,0.0929223322,-0.022271083,-0.132829451,-0.358350254,-0.149837168,0.014357278,0.080110811,-0.608188607,0.187580862,-0.215887473,-0.178751156,-0.0850698566,-0.318016386,0.182973489,0.0320490375,0.139422426,0.254371833,0.0658585697,0.084116921,0.0245253656,0.142882738,-0.0157502282,0.0296133183,-0.0535699984,-0.518813043,-0.119846811,0.180528603,0.00569784236,0.0116676651,0.051577291,-0.141724231
-0.3,0.0584259319,0.186388577,-0.0658229115,0.132236137,0.13550773,0.208926888,-0.125163837,0.175639827,0.180737856,-0.136901017,-0.397551811,-0.256910643,0.421838391,0.179988518,0.16404257,-0.136634253,0.0191700584,-0.0571356655,0.309670381,0.0113974379,-0.471495655,-0.0707789956,-0.416727508,0.291703644,0.00649023953,0.147197984,-0.0134662564,0.355093896,-0.199777035,0.132269889,0.340424285,0.0196588762,-0.135385315,0.121989496
-0.29,0.0526502134,-0.0830379844,0.046953831,0.0989396607,-0.018430502,0.142896825,0.294749088,-0.0836051978,0.0136148426,0.0707627438,-0.46348064,-0.0124475654,-0.237812916,-0.235468261,-0.104023756,0.0665349803,-0.458627186,-0.0843934155,-0.0934009891,-0.432492085,-0.133457987,-0.0249539682,-0.0521619481,-0.292319804,-0.125593114,0.0641292313,0.116858602,-0.196048252,-0.34498529,0.166974616,0.117073702,-0.192831018,0.0407546478,-0.843004702
-0.28,0.0964709578,0.383047235,0.15966179,-0.167304556,-0.0498476476,-0.297527745,-0.270084505,0.0314664085,-0.0467961911,-0.0732615066,0.039098991,0.332222807,-0.0147956463,-0.355425615,0.00496423059,-0.215322827,0.236061533,0.134051514,0.204896261,-0.160277485,-0.178001438,-0.328184809,0.0573579118,0.0997186278,-0.206093543,0.0365254346,0.0942225208,0.0238053407,-0.320169773,0.0219404394,-0.274293945,0.294538928,-0.172216259,-0.146439369
-0.27,0.209130349,-0.0132723097,-0.119105056,-0.00710896791,0.541171484,-0.052942059,-0.126344115,0.0447922407,-0.201776053,-0.344471833,-0.172615158,0.304355492,0.294764767,0.232567445,-0.258244456,-0.142379996,-0.0113056732,0.349835477,0.199557316,0.255879395,0.151380718,0.107590242,0.00747485069,0.315417551,-0.398757718,-0.117430843,0.0791611908,0.0613593115,-0.42360505,0.335430075,-0.242596142,0.113679255,-0.187276844,-0.0968619947
-0.26,-0.168040915,-0.198839806,-0.408969437,-0.0653839208,-0.0238478485,-0.0926270381,0.115726305,-0.0969711607,0.198624108,-0.0491234812,-0.00297533565,-0.0740045686,-0.178300906,-0.0951517446,0.26513229,0.0339208399,-0.0767889941,-0.276776106,0.0194463335,-0.0232849516,-0.0812168562,-0.193834053,0.0511094592,-0.000554605615,-0.396993315,0.116393495,-0.095686356,-0.235616969,-0.0751816445,-0.0603146111,-0.118587628,-0.144864324,-0.0807929482,-0.0438372782
-0.25,0.0766871792,0.283575561,-0.00996779809,-0.0300545079,-0.240317848,0.134535189,-0.0208395838,-0.018855824,0.0172479227,0.080878589,-0.390920296,0.0350514242,-0.166259899,-0.0541154737,-0.0951177242,0.0402093697,0.00148471616,-0.136307496,0.0331395286,0.0652198184,-0.0156692104,0.100195853,-0.116408874,-0.157558717,-0.166520356,0.123973958,0.236823296,0.0985513296,0.334450427,-0.158495045,0.0343391069,0.308008605,-0.0341066145,-0.0972531296
-0.24,0.054713608,-0.464106186,0.290289429,-0.0664257765,-0.28289063,-0.182866888,-0.0370954338,0.0645702314,0.119117767,0.0923739198,0.193505282,-0.00615843782,-0.130697709,-0.00538522471,0.155273595,-0.346644752,-0.0864800135,-0.123279442,0.0847269995,0.0864717692,-0.387069248,0.11092232,0.417940455,-0.587681253,-0.166780944,0.30081094,-0.145005215,-0.31779637,-0.110749353,0.153031393,-0.0942437605,0.0523065994,-0.040308663,-0.0632328883
-0.23,-0.143402694,0.446732077,0.171164784,0.304207542,0.140546808,-0.12838751,0.168004115,0.177190884,0.0599575585,0.144990585,0.238129683,0.137732053,-0.12347862,-0.441335847,0.226853188,-0.124165079,0.0536878378,-0.039474352,-0.153360833,-0.140607203,0.300235389,0.0175690668,-0.424129891,-0.110755296,0.0905581996,0.136925056,-0.12193683,0.220048062,0.0675016816,-0.0167675288,0.0877815027,0.244673022,-0.142277159,-0.1343623
-0.22,-0.50479881,-0.271555708,-0.00125896638,-0.00796678161,0.117594753,-0.0200083847,0.10008294,-0.324283108,0.042753629,0.246824904,0.398920695,-0.203067058,0.0584600497,0.00186681109,-0.0436276892,0.274522233,0.166719481,0.45932432,-0.508011628,0.104689737,0.201580781,0.286250676,-0.206683324,-0.134292141,0.0927318016,-0.00726160156,0.0268309399,-0.193558252,0.162987735,0.236129577,-0.0120910112,-0.312987664,-0.0098762427,-0.145537284
-0.21,0.0259100818,-0.0577278601,-0.348921407,0.13074284,0.0432383262,0.420354784,-0.0520414789,-0.234699515,-0.109139472,-0.392134691,-0.0488093249,0.10081068,-0.321005576,-0.398019511,0.121435732,-0.140217497,-0.22331246,0.0660356371,0.0154398662,0.22383192,-0.0799382286,-0.181980739,0.110687875,-0.0702051492,-0.0238352672,0.102997348,0.0438608451,-0.0393026784,-0.0312778706,0.0103570204,-0.118112332,0.0855276871,-0.0930679121,-0.574171465
-0.2,-0.227470206,0.168115979,-0.433530399,-0.0619111339,0.177147631,0.00206954142,-0.210651757,0.00808120951,0.0355002525,0.20175219,-0.176362049,0.291821206,-0.0876472213,-0.144093332,0.130239411,0.122430857,0.27386057,0.166170774,0.323085246,0.169866024,-0.224204174,-0.347564526,-0.22745634,0.150875426,0.175717067,-0.233822556,-0.217859946,-0.088098268,0.174094861,-0.230027366,0.053479411,-0.262178824,-0.0482729026,0.151100348
-0.19,0.182894161,-0.125036057,-0.0645795023,-0.182095565,0.15664181,-0.430892102,0.129082667,0.0623366639,0.329937806,0.00504357189,-0.155788686,-0.0726818147,0.0281162811,-0.213045896,-0.0569697828,0.00551666377,-0.190889513,0.099028408,-0.0902682508,0.027171538,-0.136490482,-0.188431502,0.21221876,-0.0661341431,0.0844580751,0.137899628,-0.0123194931,-0.0969121647,0.0513825336,-0.142539246,-0.187477457,-0.405313468,0.159112029,-0.0947949758
-0.18,0.141532028,-0.167805404,0.0542948147,0.151745439,0.00861245905,0.0779769729,0.0861080962,0.0216730664,-0.158094929,-0.440718079,0.0932520207,0.136672139,0.0886595165,0.221313786,-0.266922389,0.142499937,-0.17134659,-0.0413581168,0.188639561,0.148432625,-0.109665749,0.0341719566,1.89910407e-05,0.155718988,0.228606596,-0.108407647,0.0621727359,-0.0854241818,0.141779197,-0.028641729,-0.294016577,-0.0400064881,-0.0166699893,-0.0305638726
-0.17,-0.0696462962,0.113365798,0.311127535,-0.610037204,-0.211671306,0.231042477,0.361692822,0.231059275,0.280457038,0.582566678,-0.0322809586,-0.158682123,0.00481326834,0.151311149,0.138373083,-0.0127726026,-0.034437833,-0.0198561055,-0.215334989,-0.232283136,0.350571527,0.349123071,-0.174787403,-0.213774153,-0.0803495119,-0.0312774671,0.202283293,-0.120880098,0.0739608805,-0.185333161,-0.135354823,-0.19758336,0.1668804,0.00264727009
-0.16,0.0902059074,0.104064248,-0.130521989,-0.0354414498,-0.0389130944,0.517700588,0.134936528,-0.251490833,0.274234956,-0.159898186,0.220948385,-0.0742500949,0.205058611,0.0713929309,-0.249340548,-0.375296442,0.141752406,0.0382272533,-0.0660573515,-0.237802942,-0.173480605,-0.000100603579,-0.189273005,-0.00643378967,-0.0366584113,0.214568387,-0.196102959,-0.329210948,-0.0774516562,0.103800317,-0.111981156,0.0159522673,-0.0689967285,-0.12754118
-0.15,-0.118834511,0.210334196,0.244713208,-0.142742501,0.088135148,-0.110606961,0.10362107,0.0158444619,-0.175064697,0.0819420262,0.0149112714,0.125777688,0.0904561657,-0.19259892,-0.175157069,0.130003931,-0.336999847,-0.336562487,-0.000341902475,-0.195594613,0.272059552,-0.16720874,-0.127713426,-0.0779253805,0.162713232,-0.592964631,0.129807644,-0.261396657,-0.2806433,0.0138287881,-0.239213464,0.0609925193,-0.246041689,-0.00574725079
-0.14,0.274203775,-0.164553981,0.100745137,-0.0690346373,0.0488305267,-0.203375904,0.0585895997,0.220619021,-0.108002042,-0.325966996,0.0628774176,-0.110213554,0.200950343,0.449613642,-0.087309884,-0.149647279,0.323191806,0.0191245084,-0.350027275,0.0779703388,0.37983079,0.262895633,0.489926662,0.106755365,0.244531282,-0.222836625,0.28311001,-0.40083661,-0.0457121769,0.181510366,-0.154702934,0.0901664998,-0.0788284206,0.0970933186
-0.13,0.157946482,0.151576283,-0.116661008,0.189064552,-0.18971255,0.293300687,-0.166607738,-0.0162283238,0.0123511812,0.0392493562,-0.181361023,-0.143393742,0.123087208,0.17457766,-0.0451649682,0.0533019215,3.20159735e-05,0.138552073,-0.0702018246,0.374923085,0.0593683421,0.197784143,0.0234823733,-0.314538959,0.0492328502,-0.0151167135,-0.00990408802,0.0646010143,0.385308723,0.0658747728,0.205543533,0.1683597,-0.173614909,0.133880133
-0.12,0.0339435859,0.291140739,-0.247402998,-0.0421859256,0.105112324,-0.0410102491,-0.13283072,-0.0961249422,0.0651701349,0.176435227,-0.344328293,0.0558887612,-0.0052626505,-0.0359313703,0.334824263,0.203428345,0.018404871,0.0999437274,-0.122042364,-0.0593782907,0.222060196,-0.0467786688,-0.0535715649,0.124488611,-0.0179751998,-0.149207204,0.0400719643,0.195959071,0.00965257514,-0.278005874,-0.0795024193,-0.0561388442,-0.478587562,0.126514447
-0.11,0.22711877,0.21909346,0.000482354194,-0.0857418202,-0.144965085,-0.0843758965,-0.19031906,-0.0300753177,-0.290052187,0.139364703,-0.00974361071,0.197421518,-0.194439002,-0.302419965,-0.28422382,0.115923857,0.182650701,0.112099871,0.209966098,0.000805407571,-0.124308592,0.11402618,0.17805802,-0.254580523,0.0703272372,0.236141011,0.382941416,0.0257966394,0.209440445,-0.404246902,0.222920626,-0.165751148,-0.0723599465,0.178064947
-0.1,0.0831437809,-0.0884817162,-0.134561296,0.0472481038,0.115531152,-0.0239674831,0.319935928,0.0895135731,-0.0781057027,0.135684482,0.063395802,0.211826734,0.291455559,0.0998395425,-0.00408257919,-0.0578147188,0.124545758,0.164586004,-0.234202377,-0.189985556,-0.356461432,0.00626732795,0.553882106,-0.0455472945,-0.452277412,-0.132284388,-0.234066932,-0.170190823,0.0260414746,0.0817392996,0.155935315,-0.187138616,0.00490115281,-0.0798696386
-0.09,0.0506526582,0.250260384,0.140466813,0.0905828442,-0.0836444649,-0.0172241314,-0.0102055378,-0.16636728,0.0216592444,-0.117787964,-0.430818247,-0.268228505,0.405981225,0.107644954,0.2500629,-0.202104239,-0.14284109,-0.0468566803,0.147860401,-0.0595288827,0.084674929,-0.0811105048,0.237732019,-0.0313935588,0.102194237,-0.00168296285,-0.0399571125,-0.251458271,-0.292523638,-0.287299288,-0.0102107706,0.0093995362,-0.0659254175,-0.178089439
-0.08,0.196860932,0.0991253565,0.17597868,0.0224739648,0.326866371,0.0151146831,-0.243152326,0.0906160601,0.247731692,0.127310485,0.0560902697,-0.041617185,0.17864614,0.0497562242,0.0192104399,0.0353121293,-0.270445598,0.117644837,0.0849808952,0.227171563,0.0290381041,-0.0473018292,-0.23702222,0.276532979,-0.13411419,0.243695451,0.0696261388,0.0330351442,0.260570343,0.0718451444,-0.492820586,0.0440396244,0.339633582,-0.0433250659
-0.07,0.174891191,-0.231622264,0.420832144,-0.394371509,0.101541476,0.0661320298,0.118399215,0.0497220192,-0.00416440555,0.066470388,-0.288474976,-0.186351008,0.262245006,0.0496521067,-0.184333362,-0.227065655,-0.401581263,-0.080315744,0.108353655,0.0922828127,0.260898532,0.0864561304,-0.0792124907,-0.0796463516,-0.398435458,0.114041708,0.130501818,-0.110371581,-0.0208764202,-0.0787303892,0.0564600573,0.425522228,0.132298809,0.0333490395
-0.06,0.0882406165,-0.181169904,0.0476332742,-0.237490767,0.189295891,0.117156873,0.133070327,0.19142727,-0.108059056,0.169771119,0.0724088912,-0.00355005762,-0.124318929,-0.121050063,-0.0252451676,-0.0204746052,-0.0220909171,-0.021501469,0.0201333492,-0.0561411737,0.148654029,0.200027608,0.332672341,-0.117160685,-0.147452296,0.00281844882,-0.185370281,0.0500787401,0.170278013,-0.104590535,0.0638165042,0.00594362084,-0.124239723,0.20526737
-0.05,-0.0544097205,0.142013046,0.0337176342,-0.128811409,-0.176115107,-0.0635343297,-0.159544499,-0.0635411362,0.0501974354,-0.0989446929,0.0236631089,-0.141006379,0.380215512,0.0488226444,0.122530512,-0.0929287699,0.0052333378,-0.083322755,0.157550919,-0.0916675519,-0.418303206,0.5276599,0.134142494,0.0437401251,0.0612623676,0.0476464204,0.246154473,0.0627819416,-0.325608741,-0.148139454,-0.279730181,-0.105008609,-0.00620417435,0.124057701
-0.04,-0.31544599,-0.0977689202,0.45907047,-0.124458751,-0.182794668,-0.302701936,-0.0798434178,-0.0349320706,0.0731545968,-0.0608234074,0.100425676,-0.00659773457,0.00442568307,-0.0794272164,-0.0507610058,-0.10243835,-0.0649964008,-0.196352173,0.265692488,-0.0587083768,0.217869676,0.140407504,0.0276135189,-0.168243481,0.154256576,-0.0818819305,0.0189699286,0.0678661814,-0.177476891,0.0598139882,0.012459095,-0.0201265876,0.317606582,0.24540796
-0.03,0.0056210312,0.275053598,-0.108521074,-0.0421230699,0.182815214,-0.00393207354,0.103444392,0.272788333,0.045065171,0.259283243,-0.0483861459,-0.239766248,-0.283489121,-0.14748345,-0.215965424,0.487417524,0.328669954,0.189132211,0.121409817,0.151198666,-0.134775971,-0.0226851145,-0.0626648409,0.370511486,0.113191691,0.0118446561,0.110471753,0.123705312,-0.178379608,0.200334952,-0.3521998,-0.036220735,0.189709205,0.147366653
-0.02,-0.0470991508,0.0519071802,0.178174609,-0.00527871414,-0.100956372,0.177645344,0.450234291,-0.164715881,-0.0499403811,0.131487237,-0.206424352,-0.0725330792,0.0106304072,-0.0273629508,0.114931533,0.0071321571,0.0975329138,0.226932716,0.352438296,0.221900007,0.0259272458,0.236306258,0.0847949011,-0.255149554,0.445949354,0.165460498,-0.0856591872,0.133514581,-0.23676363,0.344734021,-0.13464446,0.171235236,-0.155398315,0.145151187
-0.01,-0.0913304667,-0.094760388,-0.151717984,-0.110579068,0.135484638,-0.117520669,-0.035500242,-0.142281944,0.181047763,-0.20861968,0.0581339298,0.0266323526,0.209944869,0.122999717,-0.328227509,0.0977204908,0.187989526,-0.0667391152,0.667953491,-0.39706387,-0.154909263,0.0540296151,-0.0844907572,0.00693137995,-0.271099936,-0.0474549733,0.0774263005,-0.0168486481,-0.0688733369,0.00938065109,-0.0688754899,0.37686649,0.244383717,0.266296355
0,-0.165028924,-0.0809076498,0.0542116412,-0.149770431,-0.0634060649,-0.161438453,0.233220903,0.378632377,0.166208536,0.277109065,0.0851535075,-0.188174757,0.345317831,0.17684872,-0.0763215955,-0.145593383,0.0684833313,-0.0683687423,0.535688218,0.0962053409,0.177252962,0.20268421,-0.00705420176,0.0795732577,0.11445689,0.188382545,-0.000913876191,-0.318945209,0.106512932,0.101944034,0.271842094,-0.0701241286,-0.181683602,0.308492724
0.01,-0.045726628,0.20770972,-0.266199223,-0.0812524802,-0.157434242,0.0169876617,-0.133221348,0.120895601,-0.103941888,0.239137786,0.244274861,-0.223947261,0.148574741,0.0107034942,0.0114245279,0.014041807,-0.136662795,0.280338863,1.02740437,0.0875201715,0.0889260347,-0.0849612542,0.466742638,0.256335192,0.0103716458,0.333785502,-0.22406011,0.188489197,0.00734531114,0.0301853813,0.0247280622,-0.232083652,-0.187113476,0.261054891
0.02,-0.174891935,-0.149601147,0.155595315,0.309886765,0.479089269,0.138404632,0.0642845141,-0.00780683294,-0.06873503,-0.146463836,-0.211650087,0.184479458,0.262625789,0.38481406,0.16827932,0.145448432,0.0321531606,-0.0238458294,0.56510713,-0.272167379,0.0598574542,0.287294391,-0.021764496,-0.0696375388,0.637889251,0.00218304741,-0.186423326,0.228665611,0.153123737,0.174830526,0.0250958738,0.0168964584,0.185482344,0.48243713
0.03,-0.0278318973,-0.211934987,0.0531591111,0.0101080827,-0.0436164714,0.199918176,0.0136982954,0.160483669,0.386650601,0.0863596415,0.128522691,0.0385157996,0.403550499,0.26278254,0.0662856766,-0.016480024,0.332273408,0.0387071014,0.811320675,-0.401684429,0.401838419,0.212452056,0.248285355,0.37584064,0.551279822,0.151604895,0.179117787,0.443598494,0.254381937,0.139350487,-0.171125398,0.180727846,-0.0300372074,0.408572401
0.04,0.138049184,0.151766115,0.0534648917,0.0479991989,-0.202439866,0.198895529,-0.182829969,0.0863667219,0.29059272,0.247728638,0.219234468,-0.0389623185,0.355127102,0.596389629,0.00491346953,-0.202876782,0.321528224,0.104413018,0.941132317,-0.261045353,0.216717806,0.349170991,0.0711075675,-0.0171674781,0.327174596,-0.0801478199,0.000590896144,0.264832253,0.390092736,0.310164427,-0.276608932,-0.159807878,0.189610668,0.906519738
0.05,0.463565393,0.160492351,0.0914790088,0.0393378044,-0.0494328532,-0.101656295,0.471031268,0.161513488,0.0904245536,-0.0705108921,0.00548071927,-0.101231471,0.0564901835,0.408379743,0.221335239,-0.125278389,0.443804883,0.465591319,0.941804811,0.0825609043,-0.0469979141,0.422977242,0.0866087884,0.0352779308,0.120142108,0.0404507167,-0.129643401,0.185498134,0.150916004,-0.254067033,-0.378011113,0.318555799,-0.195591547,0.606433002
0.06,0.0207139799,-0.0272534089,-0.0488785983,-0.186966717,-0.123876293,-0.033956124,0.182917599,0.151518703,0.25201031,-0.301286348,0.0264279152,0.32137133,0.446906759,0.193337685,0.145757717,-0.0961349086,0.651338609,0.106673694,0.754306939,-0.0326294883,-0.00639518358,0.636257494,0.300500366,0.232851112,0.011185063,-0.0939793819,-0.207753584,0.487995136,0.125351749,0.033317589,0.152126398,-0.0278239585,-0.0136411043,0.456438127
0.07,-0.0638368512,0.163134596,-0.186298539,0.290645649,0.000503298985,-0.323034211,-0.0605758317,0.0581497197,0.43854156,0.0179754944,0.519802944,0.274058255,0.37850543,0.52476209,0.249499847,0.032843659,0.304461853,0.22527167,1.29532075,-0.0674638213,0.519527122,0.684716656,0.087633414,-0.00108641343,0.407044907,-0.0374637542,0.0461876353,0.52764818,0.0816324034,-0.144070626,0.223045825,0.119277408,0.11661803,0.619633242
0.08,0.244752051,-0.240552633,0.0756683661,0.259685489,-0.248094964,0.119812228,0.00161582006,0.124719818,-0.124053658,-0.0755153368,0.403794091,0.0277314971,0.581615321,0.592878308,-0.248520854,0.17523589,0.40119672,0.166796491,0.760908251,-0.13769925,0.459173191,0.92115317,0.00650937764,0.25454698,0.599930444,-0.0330118256,0.257560755,0.391824727,0.54320916,-0.045473102,0.0312723562,-0.0318437057,-0.0872611469,0.405354019
0.09,0.220162043,0.0343599605,0.140544549,0.0177804853,-0.30857822,0.260401116,0.209177842,0.105595483,0.317260102,-0.055127895,0.200300051,0.0836653103,0.62864202,0.494529299,0.570542124,-0.15186232,0.584497123,0.16026577,0.661430695,0.198228875,0.398009438,0.738826843,0.207143379,0.112514348,0.210894688,0.0870822057,0.179821474,0.310219329,0.381471461,0.0834342218,-0.224700473,0.0734171051,0.134476301,0.653050326
0.1,-0.082523378,-0.196574659,0.0343061764,-0.157932806,-0.141726185,0.205849925,-0.292263488,0.238870761,-0.359606734,0.101765656,-0.0898734894,-0.0797163667,0.683892735,0.662736048,0.582939292,0.235269341,0.544352492,-0.242464342,0.819110045,-0.026313505,0.445316769,0.940064508,-0.107962894,0.345655663,0.413288499,0.261538266,0.0474347788,0.487735442,0.321917154,0.0996413207,0.0662314766,0.285547061,0.47162068,1.0739488
0.11,0.349310951,0.105306988,0.0737790138,0.0296140921,0.111301121,0.631574996,0.393870329,0.470709637,0.265921339,0.151628752,-0.241522531,-0.16231687,1.10451256,0.888408197,0.540451038,0.018200311,0.826030344,0.193700324,1.20752615,0.15216263,0.418851567,0.699693977,0.215622586,0.0880917664,0.229313876,0.308195692,0.27594662,0.806755617,0.526058722,0.387509296,-0.294776781,0.117831365,-0.400862298,0.717742501
0.12,0.0356256357,0.000943298652,0.0681709006,0.268342243,-0.0510810984,0.0761954642,0.263458884,0.0977408639,0.42174037,-0.0713205044,0.206816689,0.0241166682,0.913837413,0.646788202,0.738187446,0.159245889,0.7730764,0.329358387,0.999353166,0.202585279,0.729233948,0.997823452,0.0334563213,0.219245467,0.418913186,0.100847289,0.277626483,0.960956789,0.683387466,0.161127067,-0.164963876,0.256873389,0.0936331461,0.93618061
0.13,0.262484013,0.0786247433,0.0958924107,0.52912151,0.0468019254,0.0907234204,0.148232717,0.459114453,0.0114223687,0.323174065,-0.0469270579,-0.062244945,0.764218279,0.983793061,0.828966842,-0.257409097,1.00852115,0.29962337,0.698983075,-0.0414402094,0.58642427,0.515637446,0.174343538,0.614492106,0.928152261,0.326284982,0.695407772,0.756231443,0.596751168,0.0536827935,0.324769122,0.0558454316,-0.0619205806,0.686076031
0.14,0.448361331,0.00333778801,-0.0370910074,0.194176844,0.125087104,0.417911098,0.0430412647,-0.0194359271,0.425146626,-0.378969242,0.156691983,0.0954438572,0.75501491,0.994659334,0.510419752,0.457739922,0.823908847,0.693968857,0.457454713,-0.00539451744,0.460436251,0.984802264,0.130543524,0.754848236,0.82913062,0.665104539,0.167000277,0.617258218,0.708293174,0.388925253,0.0648725296,0.467353528,-0.0919132773,0.508821558
0.15,0.342845485,-0.0161210866,0.0228942857,0.383483835,-0.0498398657,0.615433969,-0.071054314,0.532565363,0.169590399,0.0584133666,0.180319418,0.318008407,0.934692029,1.08449964,0.66351795,0.170524594,0.823184099,0.846127594,1.03121023,0.0593481814,0.7345728,1.13302067,0.0380491561,0.534683979,0.74621542,0.260555227,0.563898778,0.952248772,0.661377241,0.631186947,-0.142163471,0.406533374,-0.292629636,0.84680678
0.16,0.368841457,0.0833353466,0.357052646,0.317222017,-0.0496918124,1.06541003,0.0910287523,0.170766423,0.331478315,0.209365168,0.0926165095,0.00156645485,0.957104525,0.987786137,0.893317491,0.231230111,1.21553113,0.337187096,0.544017318,0.0389697399,0.717818322,1.51436042,0.146362679,0.416328244,0.881685186,0.483541321,0.418867256,0.671332989,1.08881388,0.386887938,0.368632804,0.331251453,-0.11576011,1.24980514
0.17,0.782301166,0.124795212,0.632378841,0.473701454,0.170781977,0.928739502,0.481426023,0.127731172,0.29993747,0.226642013,0.211159071,0.190027539,1.10302465,0.88909598,0.961155511,0.552375688,0.709242503,0.294444882,0.761051264,0.407020648,1.30117521,0.792335047,0.0332400355,1.02641304,1.09407257,0.706269182,0.623919929,0.833705089,0.890076486,0.737960854,0.24671759,0.436581147,-0.168187852,0.843226113
0.18,0.627339939,-0.0902442983,0.588270466,0.0962246749,-0.133921869,0.648784841,-0.0166620785,0.585867982,0.543747372,0.45725417,0.347555472,0.0907607437,0.955117512,0.987589882,1.1713156,0.402402935,0.809846231,0.813285406,0.634803532,-0.0249766117,1.29258231,0.95165827,-0.00412399586,0.432192875,0.718574781,0.508012406,0.689312992,0.852665379,0.515725327,0.26524267,0.291628239,0.53437819,0.692011182,0.966838754
0.19,0.368663211,-0.148911583,0.257182015,0.460267505,0.3914681,1.06263641,0.00898672195,0.241574863,0.297253169,0.196940262,0.104542786,0.170925439,0.956318614,0.755336283,0.497357105,0.504369174,0.931450659,0.50644162,0.2972491,0.312015526,0.954000115,0.734502246,0.367949638,0.958900013,1.10503483,0.48427247,0.544020994,1.01437049,0.945841612,0.611046621,0.292868533,0.841037766,0.0868043296,0.942979815
0.2,0.804304575,0.139241272,0.703810017,0.635464727,0.213653171,0.496139795,0.139713739,0.488319696,0.263939274,0.278446109,0.274532906,0.255087065,1.02811304,1.17306382,0.684380351,0.733883834,1.03212777,0.707929764,0.482207539,-0.257528306,0.822541759,0.804083651,0.741094671,0.662951938,0.722058852,0.891392359,1.01681206,0.969455797,1.22218286,0.447461608,0.425264308,0.72775557,0.440229795,0.598571926
0.21,0.676840576,0.128768103,0.592172507,0.923344921,0.194146222,1.07227678,0.528514936,0.640342573,0.353872547,0.0892521687,0.632434434,0.0613830315,1.06602704,0.719376431,0.781736437,0.543672729,1.01233016,0.657852556,0.540517515,0.607423413,0.906648854,1.22175362,0.530263668,1.22125825,0.727286582,1.24114504,0.995930096,0.983556977,1.27184183,1.03995358,0.32464348,0.876418251,0.130330516,0.63948752
0.22,1.00555337,0.438895379,0.453517533,0.519506074,0.281273023,1.09403615,0.417334652,0.991847301,0.352391722,0.221338028,0.0799822873,0.0955820279,0.801173218,0.562961474,0.734735467,0.900567839,0.797646765,0.844854222,0.466206082,0.140423072,0.398470487,0.553787872,0.338475918,1.00616854,0.7803889,0.906404975,1.16154772,0.950185129,0.873538529,0.607777629,0.64056706,1.09194704,0.15179328,0.724744699
0.23,1.13783754,0.117957616,0.400456379,0.439673324,-0.129967182,0.985053772,0.687574874,0.685248436,0.980785071,-0.0220324158,0.439834363,0.242888208,0.559681388,0.595404846,0.740775112,0.660564205,0.789260461,1.11630261,0.115486575,0.549524352,1.29219484,1.07312406,0.574114762,1.05003198,0.745888924,0.81773661,0.975744519,0.960620801,1.13718644,0.904072145,0.700728876,0.971295364,0.312315497,0.649171597
0.24,1.13937868,0.204096039,0.699408054,0.772292302,0.55237298,1.02865015,0.639104889,0.844694278,0.425434704,0.302579748,0.601554079,0.41577331,1.06834633,0.57087064,0.806511966,0.969037346,1.01705943,1.23914248,0.306896707,0.335331767,0.742316752,0.812131245,0.481589285,0.675818816,0.778628974,1.09186436,0.861527269,0.869072419,1.02019527,0.931240146,0.427985101,0.816525988,0.542165226,0.695239593
0.25,0.872324939,0.341227455,0.856807896,1.02328424,0.203605301,0.764736076,0.881211705,0.7806865,0.633202059,0.328808093,0.845685637,0.510483411,0.650383121,0.60948382,0.419460157,1.26019489,0.579580104,0.807928397,0.16153471,0.338187959,0.539097855,0.59111061,0.64749016,0.874066846,0.888684544,1.07107149,0.833715808,0.620412262,0.982029448,1.13793544,0.833041498,0.858372327,0.894512576,0.603282054
0.26,0.944771971,0.641562551,0.737974892,0.686480642,0.27487612,0.980652477,1.00005449,0.830951645,1.05613299,0.842310821,0.575306432,0.548426803,0.608052536,0.829619496,0.744931958,1.27065475,0.886126446,1.40909835,0.275363705,0.209900418,0.663243797,0.527107411,0.529881625,0.978265325,0.506306743,1.14041387,1.35424769,0.836215333,1.05464069,0.743002614,0.909034726,0.810211673,0.438595805,0.372258421
0.27,1.06821264,0.325256791,0.740997853,0.823933949,0.487353901,0.877588665,0.997983988,0.969269188,1.00125708,0.379751802,0.734912502,0.665831142,0.63131713,0.460545868,0.0401662264,1.11161561,0.599156423,0.951861944,-0.170832639,0.841424552,0.731260271,0.644398332,0.829548442,0.955824279,0.609027356,1.31493902,0.886386282,0.73805513,0.861930895,1.00799522,0.634221636,1.06393997,0.839193799,0.318126486
0.28,1.20250425,0.569423602,0.849241957,0.97152969,0.352906256,0.941144595,0.871740417,0.936503229,1.19517652,0.591890514,1.05901619,1.05182082,0.38259127,0.538574795,0.729723528,0.497360962,0.824618123,1.0852471,0.0193488608,0.960652865,0.744071983,0.106998637,0.633376582,1.2201622,0.608071975,0.746675332,0.790094487,0.599257875,0.719946458,1.15553679,0.622038799,0.978210537,0.859716838,0.394909235
0.29,0.785156214,0.320734016,1.17872237,1.19408453,0.555872018,0.757777023,0.828657154,1.21821212,0.695798104,0.560654853,0.957884827,0.498951069,0.296780087,0.146821502,0.591751883,1.15821756,0.51531675,0.58164065,0.437055436,0.898945852,0.359716925,0.611577658,0.744262912,0.84166922,0.685142065,1.12946052,0.617228837,0.167829971,1.01021582,0.70895603,1.33340567,1.23060179,0.860260353,0.541026669
0.3,0.678703225,0.408701886,1.16950351,0.85456302,0.925891312,0.682124799,1.1076702,1.08697445,1.00938736,0.851237737,0.878717827,0.782258609,0.10832239,0.321232795,0.261846668,1.18767957,0.573955941,0.968471009,0.246539689,1.02192775,0.974658199,0.0818173981,1.0831984,0.546701593,0.417226806,0.795325448,0.896063929,0.445124572,0.943345313,1.45024672,1.02454744,0.738390089,1.12959845,0.158596313
0.31,1.15763002,0.715195742,0.833833883,1.24434786,1.16918696,0.807028648,0.995268782,0.975741096,0.942622387,1.23652492,0.970674984,1.02442435,-0.0339555749,0.673387855,0.74162776,1.27348092,0.392936937,0.973045172,-0.345269704,0.880424166,0.45679745,0.145239536,1.20254268,0.817522048,0.073787225,0.827296283,0.752206089,0.392598113,0.834735143,0.764224258,0.995594515,0.938749439,0.880241396,0.209395043
0.32,0.875439267,0.72655253,0.797702278,1.09735401,0.883828503,0.782826164,1.0702129,0.946895288,1.18055017,0.893377712,0.989217446,0.547795549,0.258763056,-0.251238412,0.777495741,0.885027799,0.486671693,0.519901367,-0.385064372,0.899773292,0.103438651,0.141792283,0.874938969,0.975432195,0.278889289,0.434273114,0.743661994,0.212647144,0.323096684,0.535613421,1.08741488,0.621184472,0.943625232,0.403735426
0.33,0.493009669,1.0619205,0.651701265,0.627634876,1.0604377,0.613912009,0.942179634,1.08186159,0.968723491,0.765765927,0.612303755,1.00115682,0.225417504,0.370100869,0.387326471,1.02916225,0.443754146,0.978205296,-0.0454171799,0.831876644,0.519030404,0.303335906,0.683924618,0.641882411,0.400330945,0.709946552,0.372452693,0.223684422,0.519297542,0.707595427,0.895952555,0.679057008,0.85169355,0.126229594
0.34,0.684054967,1.30662275,0.906683302,0.728330006,0.820144208,0.381639771,0.890072439,0.803376186,1.24805673,1.09289081,1.09691745,1.30803967,0.268611106,0.109099943,0.424016275,0.742297628,0.15331467,0.604862943,-0.285712917,0.846470723,-0.088695596,-0.131459467,0.842325047,0.713600295,0.330241268,0.713588164,0.664827771,-0.335707929,0.343121963,0.389783237,0.870195737,0.525042821,1.0246144,-0.21075386
0.35,0.522774029,0.884164506,1.19017146,0.625576303,0.967795609,0.655285847,1.00342138,1.04017786,0.847189251,0.855815743,0.986715117,0.741119677,0.293877036,-0.00173843296,0.218568968,0.882927873,0.157921996,0.462735601,-0.180837008,0.945104663,0.321407055,-0.0994301348,0.72299287,0.525217565,0.152996419,0.722862383,0.445054415,0.479916079,0.155124145,0.348557914,1.05328158,0.626838469,1.29525983,0.219286598
0.36,0.0485181379,0.672778191,0.589006501,0.522338668,1.30041038,0.0341575649,0.83914088,0.418152227,0.820192221,1.07836829,0.889487168,1.45940101,0.0686474208,0.0938815649,0.458788749,0.811660084,0.11863394,0.135922968,0.13454833,0.932749144,0.279172186,0.0125235623,0.911461322,0.163728533,0.490170697,0.121183046,0.426014282,0.338169909,0.242426543,0.588444847,0.661711615,0.326471719,0.648965798,-0.150388891
0.37,0.525665288,0.961507765,0.85739594,0.575615826,0.857242901,0.167807224,0.70343637,0.630272901,0.715901983,0.908652624,0.761739252,0.856013412,-0.0168494779,0.0150946085,0.21251758,0.527953862,0.0791551132,0.549427634,0.000183653739,0.749990014,0.0369728564,0.134958815,0.858209462,0.415932698,-0.0332769063,0.0354411805,0.339338656,-0.00436760202,0.0612253113,0.49287782,0.866166708,0.724121263,1.09459615,0.199328628
0.38,0.609633652,0.760115801,0.771859658,0.382932242,1.21156316,0.584124007,0.673150631,0.646785445,0.841211316,1.28593899,0.72672123,0.663071498,-0.0664715295,0.0660904555,0.145667206,0.765902341,0.399542906,0.66593873,0.0380233847,0.694855102,0.157414474,0.36602396,0.808618165,-0.117860287,-0.11660174,0.844719058,0.482489506,0.395585551,-0.0788163839,0.411196022,0.754802952,0.139459447,0.339464795,0.113773382
0.39,0.0833113575,0.911070058,1.02528419,0.6933572,0.804486242,0.0431399956,0.724831112,0.415816056,0.753477311,0.579193178,0.639738278,0.657011402,-0.208128219,0.149844059,0.0637086058,0.518695733,0.109631296,0.194282497,-0.268215515,0.686532567,0.185188248,0.0785819515,0.696367214,0.10850659,0.170456264,0.577835723,0.357249791,0.121299894,0.310546792,0.0920437385,1.17920422,0.431312514,0.945748977,0.198606843
0.4,0.138256241,1.29264022,0.570682322,0.594120677,0.780855381,0.35126514,0.793968165,0.611161173,0.666947145,0.688999693,0.342069596,0.952724026,0.00156253609,-0.180907668,0.0769896729,0.514976938,0.00737611144,0.438697202,-0.0818879086,1.1041945,0.111771794,0.0487537239,0.77401522,0.47753854,0.0897459777,0.192788718,0.516769974,-0.00166124819,-0.190045379,0.334462557,0.747951514,-0.0199120096,0.718880051,-0.214193725
0.41,-0.105420397,0.670456839,0.472653,0.312785711,0.687623976,0.159440227,0.460594214,0.462924697,0.669156956,0.430141654,0.303447653,0.562514954,-0.133667038,-0.00478974171,-0.00470254123,0.299544794,0.267333219,0.133721513,-0.162890684,0.873876498,0.0813780164,0.148169875,0.458111319,0.158851227,0.0450304961,0.213701326,0.122582617,0.485865612,0.0999450347,0.264125668,0.491743558,-0.00692596923,0.581507756,-0.096286174
0.42,0.253718305,0.859831994,0.582130583,0.514458411,0.918251465,0.0432489324,0.238143267,0.256328782,0.872733386,0.574314402,-0.0467339735,0.968882599,-0.29057075,-0.0870177026,-0.173050949,0.171360275,0.0632224811,0.239417878,-0.0190932732,0.290108936,0.0603039021,0.344496735,0.653542138,-0.216171462,0.289915081,0.37265187,0.241319252,-0.144310809,-0.0781650929,0.635698706,0.881373171,-0.0271893434,0.410728705,-0.0750879827
0.43,-0.123543217,1.1895604,0.515554043,0.311244335,0.435774381,0.224652881,0.479502485,0.112722775,0.476324386,0.520208612,0.410588098,0.78352253,0.23145775,-0.229147185,-0.190151317,0.322564441,0.060093915,0.0755870814,-0.0910867006,0.837082296,0.134673008,-0.131945602,0.283702194,0.26126739,0.0902763412,-0.0757527684,0.225157462,0.246638524,0.177018186,-0.0850567396,1.03721016,0.233636197,0.565543487,0.288084301
0.44,0.258142988,0.921232853,0.305126074,0.00598615821,0.959765438,0.183858542,0.154553919,0.239412554,-0.196660664,0.685449051,0.209683193,0.59959367,0.410534963,-0.0400232333,0.62562837,0.0838559113,0.278086351,0.197104493,0.10646058,0.548462057,-0.159884234,0.263206974,0.299598899,0.0484512022,-0.418339053,-0.0722305296,-0.0191491766,0.00653976363,0.181701809,0.365966285,0.639135325,0.0519527259,0.459266505,-0.153649773
0.45,0.0584868472,1.01481473,0.0468352837,-0.0995230201,0.78419119,0.0747175884,0.0252795943,-0.00464990759,0.574520777,0.418275385,0.349694197,0.300531665,-0.15598217,0.0586762148,0.00471358584,0.210511723,0.179121951,0.0242382489,0.211178047,0.153748238,0.0197885591,0.0103019368,0.669138618,-0.235334894,0.27173443,-0.0376029548,0.06904595,-0.408467861,0.000678044578,-0.0792106281,0.341485516,0.454505159,0.360552719,-0.174747124
0.46,0.249194205,0.54078481,0.480256692,0.0941715517,0.818624976,0.205560716,0.703576975,0.319371203,-0.233688798,0.260648407,-0.266792775,0.432074583,0.0945061974,-0.171488242,-0.207794579,0.382027361,-0.223142681,-0.336839996,0.138914244,0.425596304,-0.149269595,0.0183283006,0.218066104,-0.0952285762,-0.235773814,0.164173932,0.0455278321,-0.000299676811,-0.0513499521,0.0850085476,0.503679433,0.0871026101,0.269594977,-0.115525866
0.47,-0.445400779,0.423065657,0.0369442317,-0.111258043,0.369336375,-0.224570047,0.257240701,-0.273845708,0.241574592,0.0989252769,-0.243804092,0.278492191,0.19463049,-0.206486869,0.0208454829,-0.0677064093,0.229829662,-0.00607124676,-0.459769246,0.0648522981,0.359720196,-0.226403782,0.197187502,0.0119556909,0.243759792,0.233643384,-0.0598910098,0.166459967,0.104774223,0.12745184,0.326880566,0.0192837068,0.0110437179,-0.165862606
0.48,0.0535800549,0.816270667,0.346751472,0.268786263,0.704750321,0.232891391,0.469397009,0.237066941,0.363387838,0.513774974,0.415596718,0.306506904,0.139395741,0.00991279923,-0.198893272,0.0486175171,0.150214986,0.3410601,-0.303434958,-0.191684005,-0.108435612,0.0738966784,0.0125603786,-0.0921226415,0.205823001,-0.234901386,0.347076678,0.13077828,-0.0941778271,-0.124637388,0.305002561,0.102125442,-0.0915551713,0.197736153
0.49,-0.184720836,0.639866524,0.149296894,0.0713061059,0.374957766,0.0883117145,-0.153224545,0.195940405,0.0469147709,0.428726591,0.311052742,0.134563382,0.0639710442,-0.11257522,0.0742574659,0.37467406,0.222189361,-0.147526333,0.483297801,0.334520339,-0.00231120583,-0.111265613,0.288541073,0.191172968,-0.0499142124,0.315365294,-0.530896453,-0.0997598191,0.182086868,0.438501097,0.461529519,-0.222835768,0.328767157,0.00749975288
0.5,0.178878631,0.353246788,0.514199025,0.121543878,0.428936514,-0.061725922,0.173746846,-0.141691863,0.321746918,0.443511344,0.274374353,0.149999422,0.00746469269,-0.427008922,0.155118694,0.46399691,-0.0816753846,-0.29340407,-0.0797600021,0.366455451,-0.00678189495,-0.169192708,-0.149061725,0.246980376,-0.0596779844,-0.0425458628,-0.342034054,-0.169267145,0.0503577165,0.126803855,0.0970416837,-0.202527108,0.039475874,0.230588847
0.51,-0.0656963192,0.234131157,-0.142459242,0.10679259,0.0439819011,0.108359493,0.366764394,0.244816509,-0.0473347887,0.307133313,0.470837336,0.309245573,-0.0396397857,0.261353036,0.111659297,-0.097600575,0.0586434027,0.224096126,0.0207936158,0.029927771,0.00184890243,-0.330045872,-0.132648946,-0.159678369,0.102763413,0.561677256,-0.587397967,-0.0334821236,-0.0831594798,0.0837973239,-0.127991466,0.0594592277,0.0432201077,0.0499777271
0.52,0.0904241602,-0.206287963,0.393780894,-0.132100682,0.0120874707,0.130443709,0.177358268,-0.11894415,0.153525631,0.192187158,0.0996728143,-0.266859264,0.128527533,-0.107007683,0.132759396,-0.0455590637,0.15369732,0.0703924027,-0.24477964,-0.236705317,0.0854868831,0.0900797842,0.0761079745,-0.022271205,0.027276408,-0.185594679,0.213409727,0.169200464,0.0209621322,0.0589493563,0.0575898961,0.228391481,0.244602087,0.080794278
0.53,-0.123910053,0.102564134,0.26601855,0.167036016,0.076598407,0.3536695,0.0475470481,-0.26006045,-0.0180815704,-0.0389407352,0.265643405,0.16323017,-0.226080691,-0.334703502,-0.122145687,-0.0495404159,-0.0292318678,-0.31654833,-0.0749247324,0.102680941,-0.160533305,-0.169131282,0.0185718323,0.19567718,-0.0738411737,0.265246146,-0.121143311,0.223733555,0.139699091,0.0983537783,0.222824634,-0.225070469,-0.144257683,0.262730728
0.54,-0.0300201844,0.222101369,0.456171559,-0.221516228,0.0838403066,0.0499588021,0.164137069,-0.00779506885,0.13332192,0.135267176,-0.193933447,0.431098679,-0.0892870044,-0.0451714718,-0.120368662,-0.0849764792,-0.0558680771,-0.0989041162,0.268523866,0.0412480326,-0.205184998,-0.0892332255,0.0518381032,0.528098638,0.221027565,0.0197680734,0.0750685041,-0.122613681,-0.115549864,-0.00731842568,0.177179845,-0.135416337,0.21582424,0.279912733
0.55,0.161236602,0.00032175338,0.260915256,-0.243145631,0.12250876,0.0389880253,-0.298073139,-0.0968214731,-0.451496017,-0.123776416,0.399736308,-0.266814975,-0.278195939,-0.219551897,0.20144498,-0.122587498,0.189232672,0.0690865015,0.0102818005,0.0698914525,-0.230865021,-0.176487652,0.152045443,0.0536631062,-0.0664182223,-0.0770038328,0.103583255,-0.0930511149,-0.0857568578,-0.0486564831,0.0285622021,0.147672792,-0.310972807,0.000534432928
0.56,-0.0249804702,-0.121148471,-0.0548132983,0.0526908351,0.17106336,0.00608746913,-0.170996937,0.288182878,0.00257722648,0.021964968,0.228921626,-0.0511574762,0.3296515,-0.0485290236,-0.22972265,0.00896306966,0.07865009,-0.261718946,-0.0471611191,-0.387073413,-0.0288968433,0.359390426,0.308671905,-0.0501651031,-0.033027156,0.123025823,0.00202768723,-0.341092732,0.206209031,-0.235418848,0.011688486,0.0781785153,-0.306066778,0.170468714
0.57,0.171300963,0.0638407927,0.163722639,-0.418457135,0.10009307,-0.0937277455,0.255481548,0.0246047555,-0.182298941,-0.119942071,0.11926646,0.116204701,0.221587212,-0.266769892,-0.0949311953,0.040366385,0.138838539,-0.0819558031,-0.158100965,0.130775357,-0.213568752,0.282490706,0.0588326477,-0.30589962,0.0226567542,0.28044877,-0.366518766,0.122846583,0.235355591,0.282560165,-0.0453677464,0.0406427283,-0.0869471512,0.272886361
0.58,-0.0263079932,0.0627740927,-0.190797592,-0.0551286192,0.0539744987,-0.209174919,0.0470184536,-0.227009518,-0.163766295,-0.0796944727,0.156115691,0.032750568,-0.0731990809,0.238496628,0.109966044,0.113321263,-0.294395193,0.0338976768,-0.207641417,0.0827603282,0.161060852,-0.0913657275,-0.213725106,0.000117510249,-0.0443453636,0.180316445,0.269425844,0.130063084,0.101781301,2.25745302e-05,-0.113681441,-0.162189079,0.28889553,0.00719616235
0.59,0.0561341871,0.0881713513,-0.134420608,0.169803344,0.106258504,-0.0267788377,0.0248796812,-0.109217129,0.21618851,-0.0882613903,0.0855353152,-0.295321362,0.324248005,0.145777613,-0.211564873,0.243529465,0.223234375,0.137489422,-0.0811196542,-0.306393163,0.111199604,-0.221492306,-0.0875406621,-0.106843185,-0.405757463,-0.124308827,0.354409799,-0.00345417584,0.276137233,-0.0246211934,-0.0591844698,-0.0412818851,0.229550449,0.261180868
0.6,0.207826333,0.0783691983,0.0503242244,-0.175500229,-0.226896217,0.238084909,-0.228931998,-0.360560164,-0.171756125,0.0197970381,0.273407234,0.0386903854,0.226931988,-0.383948581,-0.0312888348,0.12450331,0.261574523,-0.0152632594,-0.0424783818,0.289818299,0.0890807336,0.0712179883,-0.0419013054,-0.0974417861,0.1319451,0.11142162,-0.253764512,0.290930315,0.0183370261,-0.0565913839,0.229638377,0.12798175,0.0465663099,-0.0959941935
0.61,-0.201195715,-0.225879385,0.320579103,-0.131905776,0.123988153,0.118528357,-0.333346513,-0.0236587519,-0.22581978,-0.384479988,0.0226852036,0.0685246454,0.149466763,-0.0757741612,-0.105899367,0.0718226305,-0.224352031,0.263779794,0.283868191,-0.133109815,-0.106374563,0.133258017,0.418659439,0.386634274,0.322299092,0.203666528,-0.11448965,-0.0348303082,0.0190982297,-0.113438857,0.333604884,0.184008365,0.0431802968,0.199457119
0.62,0.0331541162,0.241566715,0.0607338657,-0.0474514279,0.156123929,-0.0564791675,-0.0704570817,0.170620469,-0.0617279922,0.0679101222,-0.0161283693,0.069526907,0.105514411,-0.240101157,-0.128076784,-0.320957308,-0.161496553,-0.178420407,-0.112514527,-0.087151121,-0.00340322289,0.0117217881,-0.0680572862,0.14603359,-0.0234638454,-0.145478537,0.187089246,0.0358290728,0.17986136,-0.0142529366,0.29305555,0.13720849,-0.0178886322,0.107954614
0.63,0.0619743977,0.390222685,-0.0626326094,-0.0856815136,-0.0909284639,-0.223699521,0.368754805,-0.282608945,-0.0678259404,0.14536496,0.20387631,-0.364842047,-0.112555185,0.211757618,-0.161583084,-0.138977526,-0.239027282,0.0329846515,0.511770182,0.0492045005,-0.30116158,0.146863622,-0.0950534113,-0.179776211,0.0327760474,-0.0227299433,-0.180456556,-0.037746723,-0.165799641,-0.314482218,0.261590663,0.0218572533,0.144042012,-0.0363936702
0.64,-0.0916511543,0.227554056,0.248425588,0.199519118,-0.149143112,-0.0640296135,0.0149109731,-0.230845315,-0.149395501,-0.0737995254,-0.128210796,-0.361257788,-0.0323735344,-0.219743736,0.00299715701,-0.0274038666,0.218806711,-0.21094032,-0.289628542,0.0446451785,0.182217425,0.158767352,-0.0923905751,-0.213988307,-0.0406379158,0.0743930282,-0.0660552274,-0.239653277,0.0770681113,-0.114383578,0.176959009,-0.120964266,0.0900162647,0.141534422
0.65,0.274344609,0.0158672647,-0.0445461947,0.00167120497,-0.0271719273,0.279658845,-0.0708945975,0.0699494562,-0.129735776,0.00636263637,-0.021243671,0.150434358,-0.0705780398,-0.0866888018,-0.070288548,0.457080283,0.0490573454,0.248797792,-0.159213857,-0.17650881,-0.00415051074,-0.103090656,0.375433112,0.0651614135,0.262828141,0.182977942,0.0874671219,0.0933811641,0.267511689,-0.163288435,0.462831294,0.000503487131,0.199337411,-0.134315623
0.66,0.0674340783,-0.108032136,0.148706426,-0.0318556445,0.195407139,0.0820456809,0.0786387517,0.0674687272,-0.277828796,0.221438037,-0.273655984,0.0653980069,-0.218008473,-0.0198958206,0.0259659767,0.0965899882,0.0971629953,-0.0151524207,-0.250784788,-0.0311474897,0.209113494,0.0564464145,-0.28327164,-0.0827217941,-0.00401466307,-0.0460686758,-0.140576425,0.0712960916,0.136558866,-0.486876392,-0.345467972,-0.0670118922,0.0878725308,-0.215858386
0.67,0.413545289,-0.192164431,-0.33654697,0.247041688,-0.268404111,0.00416593842,0.351900209,-0.237662603,-0.115148702,0.0399228809,0.0046440779,-0.0570656495,-0.102522501,0.0804843067,-0.0799464746,-0.405114791,0.0262315115,0.0807165897,0.047060145,0.00968412528,-0.364144387,0.0820691848,-0.288976601,0.164542055,-0.259100707,-0.236391815,-0.137384845,-0.0434052865,0.0110643199,-0.0191527859,0.0493520417,-0.219282821,0.170010321,-0.319229991
0.68,0.000529277581,0.137138824,-0.220000738,0.103044739,-0.0222542221,0.045411306,-0.0393962077,-0.0800067061,0.142062173,-0.307955671,-0.361302226,-0.299405876,0.182069841,-0.0567458761,0.074675977,-0.0413495751,0.0849226162,-0.133501352,-0.227254985,-0.16969046,0.270303376,-0.194956518,0.136941069,0.086467409,0.198769632,-0.0925604498,0.0873025925,0.136856204,-0.103064573,-0.407205127,0.0162749521,0.0797705465,-0.185054515,0.351436865
0.69,0.153438928,0.122432641,0.43069759,-0.384212016,0.0309610659,4.2124484e-05,0.0883691383,-0.512618864,0.0558124288,-0.251283209,-0.00111115698,-0.369274185,-0.186310442,-0.0771383009,-0.472860877,-0.148884811,0.26843377,0.077838516,0.0397355714,0.0629148421,0.053519108,-0.484573461,0.0182443283,-0.181107814,-0.125921879,-0.0787925265,-0.0310335062,0.234279979,0.262463109,-0.0593332776,-0.250122694,0.0434629284,0.0676665629,0.165727155
0.7,0.215329514,-0.0479858156,-0.215811952,-0.108129752,0.134355948,-0.0449542134,-0.250534214,-0.110518968,-0.0558598736,-0.284293107,-0.0789259618,0.329927194,0.103537168,0.246196347,0.0275854034,-0.335480255,-0.0516368478,-0.144195652,-0.201698212,-0.242862625,-0.0256889672,-0.103059103,-0.173224931,-0.26785543,0.559188208,0.259701399,0.144958209,0.197924329,0.087200587,-0.0201789401,1.93174135e-05,0.0197880763,0.0749116127,0.141172824
0.71,0.0377137507,-0.000767037016,-0.157858821,0.292706064,-0.0698270945,-0.0176809193,-0.126891611,-0.152465203,-0.0226840218,-0.0806579469,0.423831916,-0.0576538208,0.0150056238,0.264235019,-0.167004741,-0.135291409,-0.0795947729,-0.39421276,-0.112864471,-0.0581026875,0.0675358765,-0.0598877837,-0.0820995257,-0.224233295,-0.264144671,0.0365685474,-0.415990517,-0.117026058,0.22685258,-0.304462752,-0.00582859909,-0.116565321,0.113373398,0.206256757
0.72,0.201927676,0.00994129773,0.166078309,-0.37451021,-0.128750629,0.0224713025,-0.329428083,0.318972152,-0.12876866,0.0540135772,0.379053746,0.308266039,-0.173914807,0.103638559,-0.305719211,0.0165118074,0.26635503,0.149853275,0.0439360996,-0.176663426,0.00559206138,-0.0368471334,-0.267672234,0.0831752761,0.228175327,0.137361134,0.0396032802,-0.150815543,-0.130149871,-0.318051387,-0.115555988,-0.221139952,0.0420267963,-0.0386847494
0.73,-0.357918302,0.0159071227,0.226669647,-0.0160974525,0.0652305389,-0.0518922676,0.164886496,0.228216599,0.248616035,-0.0446966556,0.182869686,-0.0894410072,-0.130904716,0.286954412,-0.366448297,0.087278668,-0.178195637,0.00168167933,0.166871862,0.240412241,-0.0891450056,0.0317176345,-0.0747123446,0.0966037575,0.127002011,0.0902316133,0.00152884049,0.00157396804,0.0996062389,-0.0712305734,0.196367115,-0.266100568,-0.0729461415,-0.107623081
0.74,-0.125004711,-0.0123708551,0.0650949279,0.115650707,-0.332413531,-0.33125218,-0.00553999069,0.0490188099,0.118609235,-0.00805686411,-0.0504196578,-0.180840822,0.0263400077,0.125936422,0.0149310181,0.227267574,-0.171034115,-0.013845155,-0.0535376504,0.0264297633,0.162015645,-0.103428523,-0.234074199,0.0115653246,0.111978665,-0.0961558855,-0.0426940971,-0.290245727,-0.00156265134,-0.130253405,-0.017544536,0.0179825518,0.0638866722,-0.195843699
0.75,-0.107186311,-0.232320716,-0.232502133,0.310710211,-0.147155939,0.0991336378,0.189266432,0.0139426364,-0.0637736391,0.141499642,-0.0981509226,0.276952097,-0.327126057,-0.162118006,0.0265697411,-0.280526515,0.247972822,0.0368956436,-0.0807773168,-0.546540401,0.172066723,-0.135182919,-0.0479214493,0.166535194,0.316069529,0.0602420308,-0.00811825899,0.045167779,0.0402953854,-0.127163259,-0.0846926201,-0.206165917,-0.347658152,-0.245591314
0.76,-0.220382882,0.243685354,0.0430021497,0.145528346,0.149781946,-0.277297963,-0.370752446,0.0606576617,0.110147618,0.0374276858,-0.107309695,0.0326711813,-0.100759886,-0.232525998,0.228268592,0.0429912404,0.121350767,0.122485426,-0.220040364,0.39312249,0.228073473,0.242586474,0.0701693327,-0.0277495224,0.148989279,-0.20214594,0.15181834,0.240595529,0.132818481,-0.220782738,0.0222524073,-0.0262063838,0.0205128964,-0.174338218
0.77,0.23879029,-0.00520709554,-0.0305937882,0.238482352,0.260345455,0.0132392382,0.180646666,-0.129791115,-0.0268664859,-0.00920176481,0.127952502,-0.0104352574,0.171579428,-0.0271908536,0.0689423586,0.169178453,0.00807639713,0.0465996358,-0.390041907,0.213044327,0.0433075766,-0.0918926849,0.183793959,0.196558236,0.0434143851,-0.166002121,-0.133178795,-0.290329568,0.000541932984,-0.223503918,-0.12378192,0.154390767,-0.0629377484,0.177794779
0.78,0.0440566269,-0.0799511131,0.0253155283,-0.132500122,0.355351462,-0.106429071,0.189257111,-0.200051218,-0.466165805,-0.0161459817,-0.184039104,-0.292527572,-0.0706523035,-0.322030008,-0.0743504358,0.00627728637,-0.184437546,0.101964737,0.0772403879,0.170977785,0.0547013278,0.241100045,0.067959793,0.0289139259,-0.118362004,-0.14054297,0.201994045,-0.132657787,-0.0183011941,-0.107460988,0.0723145107,0.10965101,0.0607848658,-0.0874729134
0.79,-0.144448333,-0.11407625,-0.0888125756,0.160245766,0.0259215259,-0.0283254173,0.0834346006,-0.0738750731,0.227832254,0.0580980982,0.0817186928,-0.633291266,0.139414519,-0.33135162,0.169335851,0.213702505,0.107093428,0.0383049128,0.207241777,0.164423216,0.255910269,0.336903064,-0.00683139544,-0.0310498692,0.26266809,-0.185381801,-0.252479053,0.104456333,-0.112869294,-0.0396198109,0.264240116,-0.32908539,-0.343073312,-0.222774037
0.8,0.0838130183,-0.392636461,-0.0590493369,-0.204768127,0.0120850813,0.205251454,-0.0745033803,-0.0398671235,-0.156195801,0.190648843,0.0278750409,0.111708139,-0.123676685,0.240720621,-0.149557053,0.174569552,-0.0576530006,-0.016887362,-0.0657142973,-0.0263743379,-0.18471739,0.147377751,-0.145525165,0.0880130773,-0.0963730966,-0.18976337,0.189741242,-0.126202247,0.0208282371,0.252548164,-0.258676224,-0.0153014625,0.0602529599,0.374637151
0.81,-0.398582866,-0.209528198,-0.0871150511,-0.0677952045,0.0927749176,-0.0181275739,0.371562595,-0.0913200983,-0.296009841,0.18503931,-0.253493606,0.0685638357,-0.185066413,-0.164712785,-0.00520349963,0.236961542,0.0035781425,-0.483783257,-0.25322515,-0.464555843,-0.087030486,-0.245309734,-0.315016305,0.0969676294,-0.23431253,0.0619893726,0.113416177,0.197823793,-0.0243258801,0.214799799,0.363207359,-0.137094346,-0.0180819349,-0.0611694744
0.82,0.0456085848,-0.0160112417,-0.110112981,0.148202799,-0.0372210693,-0.0304900679,-0.0121333764,-0.256047176,0.110262623,0.193237293,-0.0704265244,0.100053071,0.240494986,-0.0604492192,-0.308258469,0.228666849,0.342924801,0.022909957,-0.121217724,0.0760513226,0.00454810862,0.113767736,0.0763924064,0.17258665,-0.0223288275,0.0608924295,0.246828976,0.133776295,0.163370788,-0.236034171,-0.0958960062,-0.159422052,-0.273595507,-0.173462154
0.83,0.206273905,0.0918149762,-0.17450952,-0.125362173,0.240170731,-0.0175033061,-0.000785854551,0.0127082276,0.155948074,-0.120478294,0.414383622,0.528144698,0.104426528,-0.0366251026,-0.201968564,-0.107982162,-0.298039395,-0.00587836567,-0.0726121716,-0.320658321,0.142936095,-0.18448949,0.184978425,-0.306428661,0.228795736,-0.240694211,-0.260783376,-0.296754647,0.183961167,0.304363783,-0.209727145,-0.176107851,0.0493414168,-0.193635001
0.84,0.195860962,-0.137653972,0.046975486,-0.126556966,0.0368641643,0.0888004389,0.146852254,0.0721114488,0.174285508,-0.215092346,-0.0909770042,-0.349524992,-0.283980892,0.0986035079,0.172760161,0.38940729,-0.0481859568,-0.117354094,-0.263362395,-0.327397323,-0.224076846,-0.118396556,0.0211123884,-0.342017846,0.0707253587,-0.00836835723,0.136244705,-0.0556875776,0.0596874074,0.151184028,-0.132445066,-0.205449721,-0.302022065,0.386295859
0.85,-0.304489072,-0.148083582,0.0267650716,-0.0913540178,-0.181168569,-0.38174847,-0.178885098,-0.0871765,0.322496524,-0.0876745334,0.482196275,0.0486038627,0.0940698499,-0.186833708,0.311859456,0.245930553,0.00438009128,0.0643202992,0.128116616,-0.201652397,0.0772467806,-0.188637921,-0.056979837,0.271877192,-0.0975504872,0.119157617,0.0186367048,-0.115040258,0.131616887,-0.137590033,-0.0612745157,-0.422971563,0.0944704081,0.0120040105
0.86,0.393524693,-0.110593946,-0.352348502,-0.402442258,-0.236506937,-0.100251567,0.190326643,0.0126302575,-0.0199108791,-0.0774210146,-0.0677705064,-0.0272047236,-0.00768307778,0.138107265,0.000353816547,-0.273440597,0.108087118,-0.154886083,0.0640826125,0.143720756,0.141968544,-0.308153038,0.0497648016,0.0974407036,0.118363799,-0.123831001,-0.247697193,-0.194277919,-0.302765751,0.0546147099,-0.250187641,-0.0328629083,-0.184860883,-0.0182463831
0.87,0.328301696,-0.257809187,-0.0419200283,-0.0428678944,9.58837722e-05,0.0471382927,0.18865681,-0.191583406,-0.0212853632,-0.180911067,0.246559678,-0.249409124,0.190282151,-0.0161063002,0.0213508707,0.333343773,0.0365971126,-0.00574618592,-0.194817173,0.204275441,0.0884897447,0.513439142,0.109447103,-0.155624365,-0.110380901,0.11610231,-0.071444609,0.103011762,-0.0395337152,0.0590590688,-0.262061736,-0.191223993,-0.174044834,-0.0642336474
0.88,0.112484821,0.0963291456,-0.363236474,0.0705918899,0.0263499126,-0.00624252107,0.173577792,-0.0765842125,-0.102211508,-0.163380707,-0.263148531,0.0580085908,-0.0994909026,-0.270378655,-0.237185085,-0.164826932,0.0559372036,-0.180242406,-0.272593916,-0.0934955068,-0.0193440272,0.085684365,0.0324044451,0.158339026,0.172811153,0.091468231,0.277643915,-0.0728554896,-0.10295981,-0.442377306,-0.423420184,0.26933732,0.171556434,0.19213727
0.89,-0.443032829,0.00351514225,-0.123106135,0.0840035262,-0.110308045,-0.131376239,-0.106303693,0.119350679,-0.225966737,0.274658137,0.283369157,0.194580431,0.161133391,0.248285863,-0.0636520833,0.135781046,0.0957739209,0.00231785691,0.419236131,0.123817364,0.0612722415,-0.0626862408,-0.149327817,-0.0202548073,0.0454679706,0.0551342139,-0.259987979,0.24652719,0.14551866,-0.00946594339,-0.0135697891,-0.665826171,0.0465807119,0.0456281224
0.9,-0.00756706652,0.064955978,-0.176053515,-0.357095998,0.0867801199,0.286538134,-0.294229728,0.140532539,0.216762824,0.210682992,-0.208854362,0.280344067,-0.0462062203,-0.379727316,0.153450374,0.0786526959,-0.120669689,-0.136370632,-0.0756599879,0.155007529,-0.202797635,0.317539304,0.0913780032,-0.00399069311,-0.245198756,0.165391064,0.215552532,-0.0576040829,-0.371758636,0.10169907,-0.0762363799,-0.0333127569,-0.0315682416,0.0350987698
0.91,-0.121904403,-0.382669202,0.175437542,0.160258399,0.09117924,0.110936949,-0.182778168,-0.114737709,-0.0905941999,0.0292298215,0.213690463,-0.109968256,0.0262286321,-0.421650562,-0.33897453,-0.106605061,0.0297665886,-0.124152312,-0.0940418188,0.278200786,-0.198128146,-0.000684292653,0.135224561,-0.540311826,-0.159765117,0.270801567,0.156734493,-0.105674283,-0.0423733106,-0.444238059,0.0482193588,-0.244747482,-0.187461313,0.232595274
0.92,-0.0113917756,0.0856569325,0.226133156,0.145959697,-0.0755132762,0.0268521194,-0.411130593,-0.157244003,0.203246594,0.259602619,-0.229811739,0.102747471,0.365361741,0.345211452,-0.295191264,0.0377852358,0.338863353,0.150621941,0.0476064599,-0.0569296019,0.00915405068,-0.153987776,-0.16012521,-0.233601599,-0.181004052,-0.160935469,-0.159161247,0.16097071,-0.23186614,0.225622515,0.0257121146,0.00436525901,-0.100791601,-0.135961222
0.93,0.206079752,0.193004202,0.00867932955,-0.0357413061,0.196298466,-0.242543271,-0.161880371,-0.0521318724,-0.205024364,-0.133057997,0.28221198,-0.279382113,0.0280337998,0.0023251222,0.118325635,-0.0232471559,0.0624798887,-0.474538673,0.11534613,0.00671565195,0.125976047,0.0585818729,-0.0631025989,0.232764259,-0.057450514,0.1521112,0.215989152,0.210305873,-0.197064457,0.120210861,0.0568972901,0.320121367,-0.095288109,-0.00106052576
0.94,-0.0343115366,-0.192223663,-0.388519931,-0.274319483,0.224235079,0.201548263,0.377200345,-0.139362641,-0.183900229,0.281821029,-0.010162446,0.308158005,-0.0238926614,-0.339885008,-0.172046268,0.188258203,-0.147248435,-0.132303514,-0.220522772,-0.158390728,-0.170245923,0.0316250596,-0.0434932375,-0.238093303,0.248561028,0.0984116515,-0.230987985,-0.241682356,0.105011221,-0.0800109728,0.12765708,0.015692667,0.00080079956,-0.0378251338
0.95,0.0818801551,0.0264089442,-0.0682310686,-0.225904159,-0.201961143,0.505240582,-0.0966890728,-0.105862061,0.160764538,0.277793911,0.120030836,0.0186144865,-0.172565731,-0.28188844,-0.0553068645,-0.131355258,-0.201205871,-0.285067455,-0.0979453445,0.0104280026,-0.345443308,-0.068381038,-0.126893453,0.0212006475,0.0247168361,-0.195490627,0.0167496427,-0.277105619,0.188820657,-0.0259288011,-0.184824156,-0.206060127,0.183814905,-0.182749644
0.96,0.0431285328,-0.187640389,0.0734793286,0.101550523,-0.0621191415,0.0364080672,-0.0213111989,0.229131399,-0.20005965,-0.0172771377,0.18044201,-0.0254494407,0.0786933524,-0.248125341,-0.0681055373,0.0642928047,0.152857999,0.051906718,-0.130528016,-0.0276671399,0.111634255,0.00158116338,0.229563525,-0.195360331,0.108229454,-0.153916826,-0.0660975414,0.187915021,0.0292942027,-0.0654336308,0.188606292,0.125887357,-0.0959217915,-0.118316533
0.97,0.16081997,-0.0358515781,-0.180434785,0.0907232654,-0.135849147,0.293372053,0.0824395868,-0.217730127,-0.0416330053,0.00232726207,-0.0823122386,0.24036409,-0.228883323,0.33084363,0.102504453,0.15450516,-0.30055761,0.337313637,-0.155951764,-0.0798534269,-0.17496186,-0.0638411291,-0.0950203627,0.101986913,-0.022831629,0.162128482,-0.193983553,0.148359005,0.10725656,0.0742423037,-0.0549971202,0.0737951234,-0.141721143,-0.0911927355
0.98,0.0808173304,-0.0373924667,-0.445140602,-0.0769234009,0.0108229482,-0.0348515708,-0.263760062,-0.209464865,0.282399716,-0.427604041,-0.111434473,0.167207327,-0.120148761,-0.324141423,0.090319325,0.255444318,0.333779929,-0.0663707063,0.185165021,0.0932999616,0.182782207,0.0353266823,-0.226267138,-0.258451542,0.16223761,-0.192290452,0.195654105,0.15744624,0.0174528019,-0.136011831,0.328520188,-0.242643111,0.0629475723,-0.0229068127
0.99,-0.2501418,-0.248078111,0.183795936,-0.343024703,-0.285224654,-0.0710651511,0.0819980038,0.383254262,-0.0347537458,0.31344321,-0.229196777,-0.200946466,0.0154116923,0.275813773,-0.0587544569,-0.0335102319,0.325217653,0.183181339,-0.145473236,-0.299602094,0.193916101,0.106721478,0.0965244547,-0.133304416,-0.106696949,0.10281266,0.0292532012,-0.0742756753,-0.118103857,0.0850475836,-0.0740191782,-0.353007399,-0.071965402,0.0618935812
1,-0.00914926579,0.0503971751,0.00518923258,0.124537864,-0.0248205029,-0.0402993695,-0.0104613342,-0.193290556,0.11423612,0.456784924,-0.0611615151,0.105210007,0.394062193,-0.14278705,-0.317238713,-0.224749024,0.108873299,-0.154440434,0.0645144819,-0.0840440832,0.0886233983,-0.0759659907,-0.288613882,-0.248100968,0.0573584802,0.0245924472,-0.0633301863,-0.183745755,0.00425931979,0.0038383229,-0.189883778,-0.211183315,0.176785714,0.357260867
"""]
if __name__ == "__main__":
    main()
