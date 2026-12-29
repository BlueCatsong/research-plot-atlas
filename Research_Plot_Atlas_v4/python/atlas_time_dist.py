"""分阶段时程与统计分布  /  Phased series and distributions   ·   time_dist
按运行阶段汇总多通道分布，与原曲线对应
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_time_dist.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   coral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  双峰载荷   /   wash   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓变温升   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
        "name": "冲击与回稳",
        "x": "Time (s)",
        "y": "Force (N)",
        "h": ["Time", "S01", "S02", "S03", "S04", "S05"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "coral",
        "rows": 241,
        "cols": 6,
        "seed": 831643161,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01", "S02", "S03", "S04", "S05", "S06"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "wash",
        "rows": 241,
        "cols": 7,
        "seed": 681086883,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01", "S02", "S03", "S04"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "balance",
        "rows": 241,
        "cols": 5,
        "seed": 1604304693,
    },
]
KEY = "time_dist"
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
SAMPLES = ["""Time,S01,S02,S03,S04,S05
0,6.00883501,10.0497472,13.6693811,16.475955,19.0429696
0.0416666667,6.21538708,9.90906124,13.5754594,16.3711642,19.0857841
0.0833333333,5.90152991,10.0256935,13.5996273,16.2338681,17.9927907
0.125,6.23679516,10.2989561,13.2429867,15.9965554,18.292875
0.166666667,6.05869691,10.2152329,12.9709775,16.1729674,17.876352
0.208333333,6.32106922,10.0014785,13.0174267,15.5620634,17.3079047
0.25,6.49553759,9.68505391,12.8756423,15.8391179,17.9099284
0.291666667,5.88400452,9.92619562,13.4006593,15.3799438,17.2695689
0.333333333,6.66527368,9.66379967,12.50565,14.6593349,17.0531587
0.375,6.4094335,9.83981424,12.5445393,15.2105727,16.7067992
0.416666667,6.49504126,9.34795641,12.2114264,14.5773715,16.7746133
0.458333333,6.57486522,9.75037695,12.2454097,14.3747613,16.8058711
0.5,6.67812116,9.99013333,12.0159355,14.2054792,16.1038412
0.541666667,6.81191238,9.33932998,11.7929049,14.1424338,16.4537192
0.583333333,6.72549143,9.36416018,11.8790843,13.9901628,16.6662326
0.625,6.56820958,9.15594324,11.7730457,13.5541853,16.2531544
0.666666667,6.30342273,9.79943312,11.2286317,13.8717824,15.6610032
0.708333333,7.05756112,9.05710988,11.5321473,12.8229742,15.8517859
0.75,6.32395287,9.25865494,10.5582943,13.1264777,15.6698301
0.791666667,6.4175398,9.0431544,11.0365467,13.3176189,15.2546772
0.833333333,6.52067892,8.36492458,10.9347882,12.8257683,15.1170769
0.875,6.21235117,8.36375255,10.6283136,12.6903157,15.1754829
0.916666667,6.20230691,8.62818086,10.4005328,12.7258298,14.8234344
0.958333333,6.28332514,8.17003369,9.9750016,12.9845412,15.1253373
1,6.11890784,8.27927207,10.2189565,12.6621285,14.1777563
1.04166667,6.17359537,8.04357396,10.0478878,12.0651529,15.4232362
1.08333333,6.2287972,8.08308895,9.86862198,11.9443919,14.3690261
1.125,5.56501589,7.43090108,9.44005576,12.4077569,14.7326092
1.16666667,6.29344676,7.27240598,10.2834722,12.4897605,14.9441627
1.20833333,5.90140901,7.46329988,9.24203404,12.2953233,14.8228313
1.25,5.28791512,7.64416332,9.6136132,12.1012449,14.7551606
1.29166667,6.06249036,7.64510136,9.81213842,11.9584148,14.2084505
1.33333333,5.46351838,7.85490049,9.66907822,12.1410109,14.7004618
1.375,5.58774387,7.2003121,9.81947906,12.5065041,14.7975858
1.41666667,5.01078301,7.4300461,9.02275852,12.7909828,14.4120532
1.45833333,4.93157364,7.61849633,9.95706636,11.8350047,14.5895641
1.5,5.55307997,7.26975266,10.255246,12.1508493,13.9919072
1.54166667,4.91846601,7.26495149,9.62027108,12.4403439,14.5404039
1.58333333,4.86358717,7.72374798,9.95404521,12.6545412,14.4334107
1.625,5.88061815,7.26094967,9.62389674,12.3397065,14.6267079
1.66666667,5.25088507,7.3871604,9.70250754,12.3164679,14.5926999
1.70833333,5.30915439,7.56195887,9.901187,12.2639675,14.4506554
1.75,5.49067561,7.5630708,10.1589131,12.4266057,14.1959351
1.79166667,5.36202901,8.02521791,10.3180572,12.7210586,14.0865897
1.83333333,5.06528265,7.55143263,10.1143354,12.4043176,14.3749674
1.875,5.27202536,7.69226404,10.2564918,12.416104,14.4160048
1.91666667,5.2904861,8.13678123,10.2080382,12.7739121,14.4453435
1.95833333,5.53252138,7.98206685,10.4117921,12.7704026,14.3805511
2,5.5159481,7.69352294,10.5897919,12.849737,14.4421692
2.04166667,5.5168244,7.6529893,10.5914267,12.8120632,15.1882708
2.08333333,5.96663684,8.73370763,10.8587756,13.7216634,14.8953379
2.125,5.77297103,8.47202974,10.5454221,12.7756576,14.9785916
2.16666667,6.32262874,8.75872017,11.2787898,12.9438771,14.4371678
2.20833333,5.86106905,8.86587222,11.4892258,12.8527435,14.9740436
2.25,6.74906243,9.68148948,11.5764671,13.143335,15.4956643
2.29166667,7.59655604,9.39540337,11.9353863,13.4519507,15.8530657
2.33333333,8.19458862,10.1872211,12.3512594,13.7514257,16.2327529
2.375,8.80363777,11.0094274,13.0091203,14.4302556,15.8912228
2.41666667,10.1563476,11.9412075,13.5662013,14.7252987,17.3531593
2.45833333,11.5067726,12.9740351,14.6871462,15.670833,17.7174903
2.5,13.5849048,14.673284,15.6661745,16.6039235,18.6912864
2.54166667,15.1330099,16.4497999,17.2651491,17.7831882,20.4248033
2.58333333,18.2887426,18.7522801,19.3625747,19.9775365,21.9547194
2.625,22.5269695,21.0391269,21.5421508,22.3245568,24.2308581
2.66666667,26.6685443,26.5837736,24.6792993,24.6926005,26.4127061
2.70833333,31.6988218,30.5542429,29.5982563,28.8607468,28.8862466
2.75,35.6173406,34.9751877,33.6633895,32.9807527,33.2749042
2.79166667,39.5657617,38.8128906,38.5129662,38.0302875,38.2619195
2.83333333,41.828318,42.3822383,42.5982793,42.4477953,42.819959
2.875,43.7102554,44.9515292,45.1943007,46.1189298,47.5860152
2.91666667,44.8505546,46.4146011,47.951407,49.5164571,51.4046845
2.95833333,44.7038656,47.2618603,49.5082931,50.8193886,53.7561952
3,43.7383663,46.5399831,49.8549398,52.6995172,55.927853
3.04166667,42.0267858,45.3793021,48.9442084,52.5579359,56.6484112
3.08333333,39.7607397,44.007675,47.5891553,52.3665766,56.9650914
3.125,37.0001462,41.5557957,45.7620511,50.9161055,56.3848288
3.16666667,35.051341,39.0615592,43.6205337,49.1876688,54.9348004
3.20833333,32.2460307,36.4730458,41.5332124,46.6466239,52.7006782
3.25,29.5266338,33.9788648,38.3539702,44.6159405,50.5112059
3.29166667,28.7469863,32.017476,36.1150135,41.5083658,48.5357778
3.33333333,27.5062189,30.1189534,34.854649,39.8615831,45.9441936
3.375,26.509699,29.5940402,33.5712555,38.6659658,44.3065963
3.41666667,26.488642,29.3235794,32.7785958,38.0057419,43.0831465
3.45833333,25.9772024,29.0112073,32.8677422,37.3163996,41.8263257
3.5,26.4295964,29.3482551,32.7000089,36.6788206,41.6024625
3.54166667,26.5151012,29.4624514,32.7908081,37.2789948,41.9957373
3.58333333,27.1668987,29.49683,33.1606366,37.3551715,41.6567406
3.625,26.3035311,29.6504799,33.3092853,37.9184808,42.0362905
3.66666667,26.0227728,29.5737047,33.604891,38.3537969,42.1867036
3.70833333,24.9377778,29.0804247,33.6077135,38.1541612,41.8839176
3.75,24.1056945,28.6365107,33.4075021,37.9203211,41.6390699
3.79166667,23.5476698,28.2094017,32.6643503,37.2140837,41.4546259
3.83333333,22.5435117,26.423301,32.14707,36.4436039,40.8575421
3.875,21.4484211,25.8059817,30.8032528,35.9537144,39.7801499
3.91666667,20.6766563,24.923852,29.95665,34.5628169,39.1966344
3.95833333,20.0320798,24.7689226,29.1262332,34.0354087,37.5029197
4,19.8786398,23.7578528,28.7065393,32.8108355,37.0778711
4.04166667,19.7192561,23.8143574,28.2920415,32.2643179,35.7159928
4.08333333,19.7508093,24.0178105,27.9665161,31.5473229,35.3126309
4.125,20.2078524,24.1545362,28.4090979,31.7684143,34.3201304
4.16666667,20.4358013,24.5057574,28.8263999,31.5032301,34.1233459
4.20833333,21.7392219,25.4105757,28.5637327,31.4933282,34.4438268
4.25,22.3149948,26.0854056,29.3924499,32.4018015,34.0227545
4.29166667,22.6618388,26.8133997,30.3121173,32.8380542,35.2166839
4.33333333,24.0872012,27.4119086,30.8695125,33.2841602,35.3961995
4.375,24.4294125,28.6155371,32.1887639,34.137275,35.3544234
4.41666667,25.1061081,28.3954724,32.5578005,34.3018286,35.5637827
4.45833333,24.8808421,28.881914,32.0242669,34.9512464,36.2772836
4.5,24.9491271,29.205943,32.2337733,34.9285696,36.4352049
4.54166667,25.2576287,29.1830517,32.0277781,35.0957632,36.4156021
4.58333333,24.0951229,28.864008,31.915904,34.252792,36.3579088
4.625,24.2624414,27.8951052,31.2421577,34.0925562,35.8635369
4.66666667,23.3031142,27.3634174,30.8187972,33.4706061,35.7553539
4.70833333,22.8915181,26.6516117,30.2420858,32.15012,34.4814391
4.75,21.7667683,26.1468527,29.3761878,31.4477906,33.3367438
4.79166667,22.1303992,25.2659147,28.5339613,30.9059814,32.8434849
4.83333333,21.8425438,25.037799,27.8018903,29.9329483,31.925082
4.875,22.3062251,24.754475,27.2260146,29.2247437,31.4623629
4.91666667,22.1998999,25.3858614,26.8771822,28.6857705,30.9724449
4.95833333,22.0096368,24.9906497,26.5581616,28.2333816,30.4521617
5,22.517833,25.0245344,27.2085405,28.8220477,30.225665
5.04166667,23.2513514,25.5711961,26.5943573,28.0863324,30.6615194
5.08333333,23.4147221,26.1631691,27.0744664,28.4776995,30.6020317
5.125,23.6808355,25.9480102,27.754605,29.4357283,30.7876428
5.16666667,24.592284,26.6557963,28.0725548,29.3556065,31.2653132
5.20833333,24.8320527,27.416796,28.3814155,29.6054719,31.7407512
5.25,24.9726523,26.6630131,28.4901859,29.9426635,31.6662059
5.29166667,25.4325355,26.538472,28.237587,30.3294155,32.5123335
5.33333333,24.8810642,26.9332209,28.3843453,30.1541103,32.7010242
5.375,24.2411826,26.4918924,28.32782,30.3974031,32.5581765
5.41666667,24.3840873,25.9219132,28.1023605,30.0570677,32.6847639
5.45833333,23.7409502,25.1928331,27.4995659,29.8090393,32.4397462
5.5,23.220516,24.8462788,27.150266,29.6775082,32.2208888
5.54166667,22.6981421,24.04891,26.2969321,29.4074043,31.530103
5.58333333,22.5866865,23.9760917,25.8909042,28.7855606,31.5807499
5.625,21.9109463,23.0934477,25.7879614,28.4499199,30.8222998
5.66666667,21.8020908,23.3580078,25.8415466,28.2138931,30.6976744
5.70833333,21.4274479,23.7162727,25.5265343,27.784235,30.3943926
5.75,20.7771513,23.6981102,25.5527095,27.9807804,30.2637325
5.79166667,21.5449169,23.336191,25.4946681,27.763407,30.5592977
5.83333333,22.2724483,23.4524819,25.5085753,28.0576926,30.9665496
5.875,22.1626106,24.3013044,25.901712,28.0129528,31.2275689
5.91666667,22.4683816,24.0794655,26.3059577,28.6614429,30.8771443
5.95833333,22.4569761,24.1237973,26.7075817,29.2337897,31.5172882
6,22.6030643,24.9737588,27.2644141,29.6892957,31.6194435
6.04166667,23.0579088,25.2244024,27.5566383,29.8480346,32.1992525
6.08333333,23.0192364,25.6359938,27.2339991,30.426641,32.5430338
6.125,22.9477736,25.0990058,27.4305486,30.2908544,32.7976379
6.16666667,23.1894104,24.9433434,27.9876892,30.6275775,32.9279902
6.20833333,23.0033644,24.8401063,28.4892984,30.5288173,33.0536344
6.25,23.1381381,25.4278987,28.3406407,31.0090703,33.2188607
6.29166667,22.1703388,24.9592652,28.0447834,30.7266301,32.8828527
6.33333333,22.1875745,24.880953,27.7729709,30.7990113,32.7796047
6.375,22.5783929,24.5572565,27.5722989,30.2120994,33.0407744
6.41666667,22.5740614,25.1972548,27.5046965,30.6784497,33.0032174
6.45833333,21.3766072,24.9461674,27.3842578,30.3843627,32.4517312
6.5,22.1199321,24.9552603,27.6989021,30.117971,32.1305203
6.54166667,22.4655889,24.7402788,27.3522776,30.4815726,32.5834849
6.58333333,22.3756633,25.0866809,27.5920276,30.5906606,32.4388103
6.625,22.5486718,25.0049996,27.4514905,30.1687906,32.6626575
6.66666667,22.8221266,25.8661779,28.2946789,30.4319883,32.9191757
6.70833333,23.1689623,26.1859484,28.7660359,30.6699206,33.1687877
6.75,23.7876441,26.3777598,29.0145378,30.8365627,33.438533
6.79166667,24.1769355,26.6053854,29.1723181,31.3569571,33.4483225
6.83333333,24.7200351,27.1919419,29.487622,32.1548223,34.8300376
6.875,24.7888131,27.5268128,30.0619643,31.7954099,34.6581538
6.91666667,25.6529163,28.1692177,30.1228824,32.9699129,35.6372297
6.95833333,26.0048925,28.5545863,31.1646458,33.231738,36.2211878
7,26.8705774,28.7179016,31.3448175,33.54162,37.0837402
7.04166667,27.2645485,29.2875714,31.8576551,34.242037,37.0768243
7.08333333,27.3254904,29.5981165,32.226419,34.4358518,37.6227834
7.125,27.5949039,30.0407799,32.8554623,35.0567206,38.4099255
7.16666667,28.0123144,30.5884895,33.076656,35.7218358,38.9862635
7.20833333,28.2489943,30.7227404,33.1008043,36.1204035,39.1273916
7.25,28.4081508,31.0086162,33.2493999,36.2009451,39.657193
7.29166667,28.4503326,31.3927141,33.7454158,36.9400598,40.03287
7.33333333,29.0306871,31.1405409,33.8862929,37.5625282,40.9486496
7.375,29.5007545,31.7975778,34.0026494,37.4687299,41.1752211
7.41666667,29.0048484,31.8760159,34.4268701,37.9780911,41.73693
7.45833333,29.1497412,31.7533045,34.4491313,37.4875677,41.6869415
7.5,28.4873261,31.3204403,34.5860296,38.4665112,41.6879159
7.54166667,28.7938944,31.5435875,34.4043785,38.2828743,42.5794029
7.58333333,28.4678102,31.2871413,34.6029861,38.2071281,43.1934902
7.625,27.8627625,31.2551242,34.063747,38.7707705,42.4851446
7.66666667,27.728897,30.8010758,34.29137,37.8312561,42.8614182
7.70833333,27.4202936,30.5181483,33.7439628,37.7245823,42.2909026
7.75,26.7760585,29.6060975,33.0951379,38.1001945,42.2283999
7.79166667,25.9388162,29.0236601,32.5194049,37.3890181,41.7756808
7.83333333,25.4201122,29.1579134,32.9751963,37.0842879,42.144485
7.875,25.0623727,28.4879132,32.3363771,36.8851744,41.1535442
7.91666667,23.946954,27.8529936,31.9334359,36.5258431,40.6405063
7.95833333,24.2644458,27.3024844,31.2973965,36.3157028,40.3421286
8,23.828045,27.044077,31.2722524,35.3947958,40.2768647
8.04166667,22.9881239,26.4647743,30.629029,35.3787231,39.35948
8.08333333,22.6132226,26.6654027,30.9339572,34.4947449,38.913452
8.125,22.923896,26.0648506,30.2011793,34.9417293,38.559244
8.16666667,22.7568522,25.8282926,30.1438153,34.452584,38.1513328
8.20833333,22.5675534,25.9285917,30.0614968,34.2580595,37.9184697
8.25,22.3354044,25.4092273,30.0399872,34.7248229,37.2917058
8.29166667,22.0899121,25.9412506,29.9946592,34.2311058,37.3304015
8.33333333,21.9379207,25.8047886,30.3663563,34.4226271,37.4699402
8.375,21.8801495,25.6511418,30.3658333,33.8653784,36.7895516
8.41666667,22.0285523,26.5639063,30.0355392,34.1821688,36.5077532
8.45833333,22.3449551,26.0654061,30.2902331,34.4889596,36.7505007
8.5,22.8324975,26.4658552,30.6029779,33.9931485,36.4255576
8.54166667,21.9915604,26.8425989,30.3484369,33.5978817,36.6966396
8.58333333,22.7292295,26.2918047,30.5563904,33.4807438,36.0229948
8.625,22.1789929,26.6056424,30.7068026,33.741121,36.3164203
8.66666667,22.1278692,26.5570452,30.4466027,33.7264743,36.0136254
8.70833333,22.7152499,27.1997629,30.1948506,33.2030579,35.2624469
8.75,22.4318744,26.7085608,30.0853737,33.1473874,34.9823289
8.79166667,22.7845601,26.7056237,30.2261671,33.0688541,34.9035427
8.83333333,22.1526639,26.8501173,30.0935891,32.7861648,34.3919401
8.875,22.183591,26.4747033,29.9446303,32.7002181,33.925502
8.91666667,22.1692126,26.6762493,29.8127008,31.7005704,33.4580368
8.95833333,22.7089173,26.8126168,29.9277184,31.9839233,33.2470469
9,22.8428086,26.6129885,29.4565194,31.4819244,32.7799265
9.04166667,23.0884063,26.4531552,28.9092873,31.2774506,33.0359292
9.08333333,22.8341507,26.305331,29.1365201,30.7058556,32.3758834
9.125,23.678737,26.2965643,29.0822924,30.6879719,32.0740338
9.16666667,23.283725,26.7501373,28.8446952,30.7984738,31.9799119
9.20833333,23.6158682,26.3043498,28.8048504,30.8814831,32.051863
9.25,23.527773,26.3500212,29.0129755,30.3242512,31.8925419
9.29166667,23.5153258,26.7897988,28.5856055,30.0816204,31.2625441
9.33333333,23.7402939,26.3150112,28.3608771,29.4982949,31.6075386
9.375,23.9236859,26.5992087,28.2823137,29.6659699,31.3493246
9.41666667,23.6947533,26.6167429,27.9813358,29.1564987,31.2543728
9.45833333,24.1046552,26.1457746,27.6664956,29.8655909,31.3572382
9.5,23.668393,25.8563107,27.6556846,29.2049753,31.0547501
9.54166667,23.8867092,25.5032822,27.7549735,28.9630356,31.3450391
9.58333333,24.3313192,25.567043,27.4607214,29.0906355,30.6932614
9.625,23.5598965,25.5334074,27.0190283,28.5395751,30.630375
9.66666667,23.7792136,25.5095698,27.5976618,28.6421434,30.7670995
9.70833333,23.2903754,25.0735578,26.8124281,28.5713769,30.5963962
9.75,23.2018126,24.9151416,26.9352648,28.4717612,30.7481093
9.79166667,23.5554034,25.1855033,26.4939138,28.191444,30.8628009
9.83333333,23.123693,24.4702402,26.2618339,27.7906374,30.5564846
9.875,23.641473,24.9712056,26.3819372,28.0977373,30.6020537
9.91666667,23.2225553,24.7488603,26.0360363,28.3837189,30.8025607
9.95833333,23.1705029,24.6880766,26.161071,28.5179022,30.4759232
10,23.1417326,24.4328895,26.5439787,28.6064753,31.2012777
""",
"""Time,S01,S02,S03,S04,S05,S06
0,22.9326084,29.6155465,34.3639282,39.0621448,43.4497711,46.3020361
0.0416666667,23.2562615,28.6566523,34.6119167,38.6176017,42.248287,45.9919155
0.0833333333,23.6031441,29.7115162,35.02717,39.9705916,43.2256333,45.898949
0.125,23.9741091,30.1566581,35.3672195,39.713555,43.1453447,45.4833864
0.166666667,24.9953895,30.4965598,35.6482751,39.2301594,41.9637415,45.5621573
0.208333333,25.4927334,31.2056027,35.1717051,39.5727824,43.0696734,45.9974288
0.25,26.0872055,31.2017044,35.8813949,39.6729863,42.6622031,45.925288
0.291666667,26.9760608,31.5042267,35.7633265,39.945588,42.5876773,45.8695134
0.333333333,26.0089921,31.9804217,35.9875452,40.0271904,42.413335,45.912089
0.375,26.644106,32.2263696,36.2572574,39.4092839,42.7495835,45.4536109
0.416666667,26.7777,32.0967223,35.5586723,39.5122253,42.0663731,46.2781302
0.458333333,26.9025154,31.8191677,36.1189922,38.8820662,42.2479788,45.5349106
0.5,26.8671063,31.6305308,35.0836885,38.7332297,41.5245656,45.2499369
0.541666667,26.8002891,30.9010657,34.8570953,37.4230869,40.5212929,44.6011838
0.583333333,26.3573757,31.8468461,35.0828486,37.3468822,40.6090971,43.795592
0.625,26.8557026,30.7230071,34.8114479,37.8100819,40.4965844,44.4976206
0.666666667,26.4813793,30.9098129,34.1514035,37.4997643,40.5331702,44.4331811
0.708333333,25.8593333,31.3201348,33.1668598,36.5532381,39.2035204,43.8428776
0.75,26.1593321,30.4799361,32.9117568,35.966094,39.5907866,43.4603228
0.791666667,25.3358975,30.107498,33.1014036,35.7997548,38.7862479,43.066767
0.833333333,25.3847348,29.2934378,32.7067932,35.3174461,37.5878238,41.648084
0.875,24.7096395,28.5841789,31.7588274,35.1869006,37.3938002,41.6297792
0.916666667,23.7619726,27.4243475,30.2969071,34.0388989,37.4148066,41.5731669
0.958333333,24.3080937,26.2893231,29.9916294,33.7395252,36.9058834,40.1198243
1,23.5975031,26.8905889,29.0003531,32.767352,36.4598672,40.0260673
1.04166667,22.8632979,25.661116,29.6617189,32.6009319,36.4669433,40.3193243
1.08333333,22.1680354,25.2948071,28.3699428,32.0274889,35.3006599,39.9681133
1.125,21.9647255,25.1177695,27.3852623,31.4892264,35.3483669,38.8390824
1.16666667,21.7013026,23.2088833,26.9289181,31.2435475,34.8543611,39.2230198
1.20833333,20.3411336,23.7390199,26.6859569,29.8397542,34.8446937,37.788348
1.25,20.2223892,23.2830912,26.2007476,29.5407657,34.4665489,37.5042434
1.29166667,20.3226108,22.5631366,25.8278001,30.7098979,34.1970812,37.3340707
1.33333333,19.737569,22.0023492,26.1706747,30.1649824,33.0689871,36.5119679
1.375,18.8046848,22.0767134,26.0925232,28.8975255,33.5043979,36.4832173
1.41666667,19.1094268,22.6440941,25.9467643,29.2950965,33.3227761,36.1320822
1.45833333,18.7029564,22.3198859,24.4067727,29.076044,32.7687176,36.6438536
1.5,19.415308,21.9977835,25.5335916,28.7954998,32.514209,36.1962781
1.54166667,18.8322824,22.7783488,25.9959777,29.0075087,32.2131762,36.1398124
1.58333333,19.5383525,21.794027,25.7454072,30.2965922,32.8713582,36.603805
1.625,19.8285098,22.6160185,26.482389,30.1207581,33.6747339,35.7215152
1.66666667,20.3447244,23.243418,27.1189741,30.8843867,32.5098383,36.4337682
1.70833333,19.9639955,23.9408567,27.6060611,30.2112495,33.2511384,37.2624188
1.75,21.2125766,23.6908961,28.1862325,30.4109544,33.0359685,36.6469854
1.79166667,21.365044,23.8624426,27.5930911,31.7091878,33.7809426,37.5686812
1.83333333,21.7144702,25.0464519,28.8835158,31.9585735,34.9448074,37.0450348
1.875,22.7032166,26.5769264,29.7543385,33.0958321,35.4237531,38.6105845
1.91666667,23.1432938,26.4508541,29.4831453,33.767146,34.9280801,39.6454048
1.95833333,24.4565505,27.5762605,31.5308,34.9120521,36.883705,39.3653936
2,25.1137278,28.3211106,32.4854409,34.7870507,37.0504851,40.0121566
2.04166667,26.0146937,29.1795943,33.4389548,35.574662,37.6797319,41.0269329
2.08333333,28.2717876,30.1188698,33.5458534,36.4393316,38.510098,41.3280028
2.125,27.6805629,32.3481247,35.060318,37.3161557,40.1128777,42.4478479
2.16666667,30.7720693,32.5840261,35.6152917,38.8901441,41.3269294,43.6706372
2.20833333,32.1261482,34.231698,37.4679762,39.6169668,42.0523159,45.7184638
2.25,31.8076079,35.2252587,38.5660308,41.3372568,43.8565111,45.5789816
2.29166667,33.9807446,37.038998,39.9116308,42.8904575,44.2343062,46.7963208
2.33333333,36.0065983,38.507262,41.0127585,43.5779378,45.8138448,48.7084631
2.375,37.8621411,40.185604,42.9324367,45.3899288,47.3924347,50.7942955
2.41666667,38.9425989,42.3648951,44.3440627,46.9021218,48.2511501,52.243346
2.45833333,40.3894166,43.3466177,45.6775546,48.0974539,50.1881604,53.7827605
2.5,43.4418311,44.8793608,46.5955412,50.5426043,52.0683476,55.862457
2.54166667,44.4582403,46.2521983,49.4284847,51.4263894,52.7852608,57.1154275
2.58333333,45.421387,47.9606062,50.3171381,52.7356138,55.5779613,59.3141636
2.625,47.1250735,50.3950098,52.0905526,54.463549,57.7592692,61.0555485
2.66666667,48.7723655,50.7929976,53.9850243,56.4802033,59.110706,63.5443526
2.70833333,50.2638279,53.2753379,55.2016728,57.3629294,60.9022914,65.3539415
2.75,51.7421563,54.8737682,56.5112814,59.035677,62.2661939,66.9224439
2.79166667,53.3512702,55.9262045,58.6692894,61.675444,64.7378595,68.660633
2.83333333,54.273799,56.8912812,58.3920645,62.8207862,66.0260184,70.6204695
2.875,55.9875986,59.138403,60.8751867,63.883838,68.0551207,72.638132
2.91666667,56.0258055,59.1551762,61.9367042,65.3205942,68.7298762,74.7286334
2.95833333,57.7727395,60.547725,62.6052008,66.9615174,70.9018712,76.1163793
3,58.0298354,60.7339242,63.9556675,67.7086754,71.4953612,77.4065266
3.04166667,58.4366732,61.1627586,64.9147691,68.9090662,73.4245751,79.8584227
3.08333333,58.6809355,62.0820593,65.2864272,69.268754,74.7999334,81.1393458
3.125,58.2781406,61.8285304,65.3521527,69.4047659,75.7198914,81.2986685
3.16666667,59.1093363,61.8578705,65.5720843,69.5079087,76.4070132,82.1071679
3.20833333,58.6327265,62.3204283,65.7800264,71.3146679,77.3099574,83.4608519
3.25,57.7020789,60.9900421,65.4797348,71.3906388,77.6495903,83.5332874
3.29166667,57.171115,61.0100295,65.5328829,71.2995168,76.5204924,84.0780133
3.33333333,55.5490496,60.3891917,65.4663918,71.1098881,77.2743417,83.8597309
3.375,55.3679918,59.5211713,64.1873488,70.3506924,76.5199639,83.6748694
3.41666667,53.5548032,58.186557,64.4776393,70.3102173,76.6830169,84.8825877
3.45833333,52.7720302,57.1023504,62.7588521,69.792405,76.770545,83.5141059
3.5,51.8188584,55.899674,62.5711234,68.6320847,74.8374912,83.0514817
3.54166667,49.568926,54.1849232,61.7370267,67.4395388,74.7198897,81.4849722
3.58333333,48.5034632,53.6747063,58.8957323,66.5845795,73.7518316,79.7021018
3.625,46.6401805,51.9974487,57.8876551,64.7402656,72.0260419,79.443848
3.66666667,45.7836634,51.5317671,56.7530977,64.0046707,70.9502135,77.5888481
3.70833333,43.9811807,48.2508961,55.6544659,61.9517366,70.6647747,76.5099921
3.75,42.1948652,47.0473386,54.5806694,62.0815047,69.1373457,75.3992221
3.79166667,40.3173421,46.2346231,53.2813168,59.6003716,66.7386536,73.8695943
3.83333333,39.0741881,44.7643607,52.3226479,59.1247685,66.1580187,71.055799
3.875,37.660536,44.0368444,51.1277511,57.4477624,64.3281386,70.0212108
3.91666667,36.0361436,42.435113,49.9914826,55.8979876,63.7840261,69.043688
3.95833333,34.8415851,41.1893665,48.1335038,54.9284433,61.8488446,67.6920749
4,33.8787505,40.652856,47.3864995,53.5675782,60.4723144,64.8492193
4.04166667,32.6471064,40.4065659,46.3996344,53.4794949,58.7237427,63.6594285
4.08333333,32.3311031,38.7302584,45.7829431,51.2484207,57.7512827,62.8521281
4.125,31.0176778,38.9245964,45.1559305,51.6102242,56.7608458,60.5943683
4.16666667,31.1230902,37.7456523,44.1043171,49.886537,54.5329195,60.1418477
4.20833333,29.4562923,36.9012128,42.8274266,48.9862415,54.2997367,58.3397118
4.25,30.001584,36.2445757,42.8864622,48.1952494,52.880799,56.457888
4.29166667,28.8135816,36.248685,42.0124308,47.7656549,52.1087415,55.5503818
4.33333333,28.551495,35.4809129,41.7152272,46.8177762,50.8904851,54.1995774
4.375,27.8599603,34.7656599,40.9870211,45.5849936,50.1116275,52.9673041
4.41666667,28.1736707,34.1319537,39.9760247,46.1941925,48.8397757,52.626744
4.45833333,27.8267622,34.9277297,40.2596435,43.957744,48.5751636,51.2197464
4.5,27.1972077,33.781935,39.6057533,43.6758613,47.4829053,50.6723891
4.54166667,27.6818367,33.2714855,38.6027089,43.4951313,46.9481398,49.1663338
4.58333333,27.2113927,33.9199383,38.523081,42.5259154,45.7434206,48.3894303
4.625,26.9697116,32.6910434,37.4429922,41.5485174,44.9283996,46.88306
4.66666667,26.9780767,31.6291101,37.2354133,40.8209668,44.0352536,46.8335689
4.70833333,26.1363695,31.7322529,37.5695732,39.4052019,41.9793282,45.543379
4.75,25.4402925,31.5685668,35.5535445,39.7494185,41.8067565,45.152789
4.79166667,25.5281032,31.201716,34.8781222,37.8911582,41.7560426,43.7830962
4.83333333,25.5758477,29.8510979,34.5994458,37.297973,40.2416952,43.6784213
4.875,24.587522,30.0000305,32.9615852,36.2942685,39.4485854,42.3426459
4.91666667,24.4875606,29.0532891,33.6086728,35.677214,38.6477684,41.232113
4.95833333,23.3657534,28.8434912,32.4044737,35.0945875,38.3442483,40.4349436
5,23.9957533,27.4052626,32.1335574,34.3812333,37.112734,39.8996826
5.04166667,23.1506128,27.3963621,30.6008365,33.5389836,36.0925223,39.1049558
5.08333333,22.6702786,26.7659899,29.2905652,33.0393662,35.5336275,38.8823082
5.125,22.6276917,26.6285145,29.8980568,31.8907977,36.0020513,38.8153626
5.16666667,22.1353803,26.8226756,28.3697964,31.2563032,34.5285413,36.7560246
5.20833333,22.2530204,25.0643477,28.0704593,30.7185852,32.8757676,36.6003732
5.25,21.2586845,24.3348844,27.2470265,29.5942836,33.457739,36.2122261
5.29166667,21.2852026,24.3325873,27.0583729,30.2221245,32.9001486,35.7935778
5.33333333,21.2606526,23.7255923,27.5706302,28.956945,31.9409429,36.3561832
5.375,20.6109181,24.0863194,26.5371472,28.8051566,32.4696573,35.2942823
5.41666667,20.7892113,23.0150661,25.4820828,28.7806772,31.804873,34.4424272
5.45833333,20.5449943,24.2656771,25.1858276,28.8872501,31.519978,35.6484107
5.5,20.138589,22.2968753,24.7739553,28.5588533,31.2895457,34.7926974
5.54166667,21.0611133,23.0960815,25.7293014,27.8165713,32.0496363,35.1637218
5.58333333,19.7822641,22.8260642,25.0689342,28.9578713,32.0125414,35.0135284
5.625,20.7746687,22.4415324,25.3917226,28.8540006,32.4402258,35.7288009
5.66666667,20.4576435,23.6965758,26.0922238,28.4288652,32.3423055,35.5867529
5.70833333,20.7410076,23.307876,25.515901,29.1725703,32.5934599,36.1203048
5.75,20.7626338,23.3260171,25.6983903,28.786764,32.3336375,35.4532619
5.79166667,22.2979045,23.1425423,26.2621398,29.0445675,33.5367177,36.0030934
5.83333333,21.3634769,24.2925194,27.1735811,29.8438297,32.4133196,36.6854782
5.875,22.1719183,23.997616,27.4349495,31.3558771,34.7554348,37.0178952
5.91666667,21.9491581,24.3578633,28.0280088,31.413306,34.050114,38.6573635
5.95833333,22.313898,25.3419539,27.6051082,32.3363204,35.1120325,38.3765183
6,23.1064244,25.2606022,28.9719983,31.765738,36.0059176,38.5333307
6.04166667,23.4915339,25.3530721,28.7955894,32.2524161,36.8255179,39.4176709
6.08333333,23.2468686,26.8900712,30.2092171,32.5699564,37.2414823,40.5942028
6.125,23.2060161,26.5326153,29.8156622,34.4607954,37.7547882,40.3693732
6.16666667,25.3221792,27.6234372,30.7051565,34.3620108,37.4150882,41.3492844
6.20833333,24.5832345,27.9126791,31.2340229,35.7247645,38.4697206,42.3798667
6.25,24.9601921,28.027255,32.3920088,35.4749295,39.2767185,42.4862045
6.29166667,25.2832898,29.7915695,32.6668955,36.5864538,39.7222806,42.7304906
6.33333333,26.1862812,28.8549052,32.638747,36.9687458,40.2160114,44.7556881
6.375,26.2880475,30.4555926,34.0048086,37.7514789,41.0564117,44.1083382
6.41666667,27.6691682,30.3290984,34.4887365,37.8104427,41.7649242,44.6980654
6.45833333,27.9210984,31.575607,35.0802497,38.7348646,42.2673476,45.1304097
6.5,27.6649351,32.4988897,35.5617791,39.2948065,41.9056813,46.4548193
6.54166667,29.9632584,32.881738,37.1402693,40.4574422,43.536993,46.8530582
6.58333333,30.0138976,33.5837949,36.7693533,40.569136,44.0482428,47.9025504
6.625,31.6181382,34.661942,38.9237132,42.2535907,45.6891948,47.1548096
6.66666667,32.4891725,36.7793528,38.9090908,42.4477588,45.8534552,49.0458139
6.70833333,34.3736479,38.7358259,41.002693,44.0314173,47.4004012,49.5954523
6.75,35.6301554,38.8772266,43.11246,45.1302492,48.1450042,51.2657663
6.79166667,36.7081039,39.9776355,43.6043278,46.7696778,49.6033632,52.2254817
6.83333333,38.2985958,41.676416,44.8119146,47.2540246,50.8368767,54.1374791
6.875,40.7860773,43.4160783,46.0362505,49.343321,52.6490325,56.1347647
6.91666667,41.3823491,45.0270317,48.3524728,51.1116685,53.3220782,57.5643614
6.95833333,42.0571833,46.6844236,49.0633029,51.341729,55.6602342,59.098304
7,43.4470566,46.9744843,51.2747174,53.4616128,56.98412,60.1086584
7.04166667,44.7423304,47.8218511,52.1956137,55.5833126,58.6328261,61.6395776
7.08333333,45.3372632,49.1244958,52.0544768,55.9382401,59.0505481,63.4822412
7.125,46.6384175,50.084835,53.4532655,57.2332981,60.6728084,65.3828353
7.16666667,45.7901632,50.6277685,53.2543249,58.087315,60.9596744,66.2951082
7.20833333,45.6060427,50.2311665,54.0292837,57.4369829,62.8011982,67.1457845
7.25,45.5812157,50.4281415,53.5994997,58.2622448,62.1889839,67.6827449
7.29166667,46.0999839,48.9923534,54.3464246,57.7610655,62.8381063,69.4319292
7.33333333,44.243996,49.0532628,53.7737659,57.2845301,62.6719409,68.743705
7.375,43.6491149,47.7137356,52.3441338,57.6884887,61.8514192,69.3126799
7.41666667,41.5378947,47.2489484,51.3009017,56.9022182,62.1165016,68.6976439
7.45833333,40.3624928,44.4931958,49.7343754,54.5553679,60.0591462,67.6790146
7.5,37.8676865,43.4248922,47.7010206,54.1579071,60.7862817,67.2016412
7.54166667,37.8156703,42.2535743,46.4650395,52.137241,58.4934791,65.8177963
7.58333333,36.5511634,39.9877422,45.7346683,50.4086387,57.9984577,63.8732456
7.625,34.2306604,38.9985648,44.3699132,49.6750777,56.5453932,63.9129818
7.66666667,32.1477978,37.3640578,42.7867222,49.0083935,54.7688654,62.8583177
7.70833333,31.1777896,36.7495053,41.2827687,47.3545205,53.6195221,61.7313518
7.75,29.8102795,34.0750517,39.1485985,46.5042372,53.7378024,60.6396465
7.79166667,29.2671769,33.0496532,38.6520641,44.4578311,51.8522186,58.3475102
7.83333333,27.9532253,33.1162972,38.641645,43.7426838,50.3020477,58.5393451
7.875,28.0812667,32.3116844,37.4263716,43.3800622,49.9514869,56.874989
7.91666667,26.8288756,31.9376972,36.3119101,42.769521,49.7600305,55.6160986
7.95833333,26.006919,31.4409224,36.5009124,43.0563875,48.7798489,55.5896039
8,25.4077487,30.355951,36.4087633,42.8622834,48.8523955,55.604648
8.04166667,25.4272592,29.9347869,35.7841035,42.1569673,48.0441582,54.3111101
8.08333333,26.1905907,30.1359677,35.2826376,41.777975,47.8514671,53.4602666
8.125,24.4346136,30.2000414,35.8243607,41.7672144,47.4568347,53.1298562
8.16666667,24.7249426,29.5646574,35.4464207,41.5869673,47.0390106,53.3667527
8.20833333,25.0154023,30.6728285,35.9975414,41.2662528,48.1849096,52.8842528
8.25,24.6743676,29.1962493,35.8336138,42.5862349,47.4102301,53.2652985
8.29166667,24.8310074,30.471926,35.636939,42.3120353,47.5849714,52.4998415
8.33333333,24.8800108,30.3193483,35.6121774,42.2627428,47.4704465,51.9261397
8.375,23.8427726,29.6976782,35.9286281,41.891628,46.8869761,52.1518387
8.41666667,24.198558,30.2021334,36.4634406,43.0078272,48.1118231,51.4782674
8.45833333,24.4578077,29.9890432,36.2082922,42.3519432,47.3285879,50.6537335
8.5,23.8733108,31.354782,35.9700643,42.412393,47.2615279,51.2816403
8.54166667,23.557105,30.2034094,36.4029963,41.7387712,46.3980733,49.8166852
8.58333333,24.1882734,29.9773986,36.0913297,41.3848027,45.9975795,49.8322959
8.625,23.0288189,29.5090448,36.3107307,41.5210648,45.3040799,48.1752796
8.66666667,23.9008415,29.7788733,35.7107293,40.8109038,45.0543852,47.5346429
8.70833333,23.8260796,28.846279,34.794741,40.2129401,44.2229717,47.5244948
8.75,23.8553585,29.3306034,34.2303389,39.5508166,43.8022295,46.2295203
8.79166667,23.3336607,29.3570881,33.9928793,38.8947744,42.7380054,44.9926912
8.83333333,22.6728816,29.5792978,33.7911141,38.7424268,42.2364198,44.0573529
8.875,22.6489625,28.3392649,33.6538826,38.5685285,41.7507584,43.7380354
8.91666667,21.554573,27.7944409,34.025848,37.0017226,40.5175505,43.079147
8.95833333,21.7099992,27.5850279,31.5207393,36.5271553,39.7093407,42.7438844
9,21.7699694,27.2150984,32.1684673,37.0056058,38.0104343,41.1476246
9.04166667,21.5534816,26.4965035,31.5111363,34.630007,37.9469521,39.7424773
9.08333333,21.0376159,26.4687345,32.2027414,34.7664732,37.0050075,39.1713143
9.125,20.9034739,27.1087207,30.6442172,34.2505369,36.5743579,38.5621602
9.16666667,20.5524679,25.4929563,29.5319377,33.71986,35.2187781,37.1801904
9.20833333,21.5321434,26.3873658,29.4646176,32.6717795,34.6010794,37.2673373
9.25,20.6510906,24.9428447,29.8041585,31.4727964,33.5369284,36.1627297
9.29166667,21.2001824,25.2407137,28.9649695,32.2396785,33.5439304,34.9942295
9.33333333,21.6277479,25.8184207,28.3687774,30.7324268,32.829632,35.1846543
9.375,21.3556905,25.1188033,28.582277,30.7856866,32.9329824,35.5100474
9.41666667,21.0576741,25.6493508,27.6236196,30.6958476,32.6632158,34.7339622
9.45833333,20.965399,24.7685658,27.5284855,30.4631997,32.0904608,34.7608663
9.5,22.1179115,25.4360653,27.761643,29.5544931,32.0482257,35.310444
9.54166667,22.1151037,25.2156833,27.6692783,29.2941817,31.8198142,34.8360646
9.58333333,22.3720475,24.8522089,28.2125879,29.5850038,32.3844201,34.1404394
9.625,22.7900561,25.3775369,27.912873,29.5624509,31.6681048,34.6863183
9.66666667,22.5178174,25.6007118,28.2754852,29.3936438,32.1960177,35.1512196
9.70833333,23.8101883,25.4540512,27.7736194,28.7241927,31.7837969,36.239992
9.75,23.5527561,25.8567722,27.9308969,29.4405797,32.7412326,35.4973354
9.79166667,23.3089481,25.5317139,27.4031817,30.2542364,33.4965817,35.1912226
9.83333333,23.6725586,26.4271979,28.4267548,30.0569366,33.143967,36.0804056
9.875,24.2334289,26.7459419,27.9975223,31.2508552,33.6490702,37.3979213
9.91666667,25.0965282,26.6576653,27.4772844,31.1807323,33.6023008,37.0725216
9.95833333,25.0787416,27.073998,28.2338665,31.0466221,33.8501091,37.5851042
10,25.117313,27.4080973,28.9964738,31.8997177,35.0771343,38.7205607
""",
"""Time,S01,S02,S03,S04
0,21.0159048,24.3426949,26.6447483,28.2929682
0.0416666667,21.1480988,24.3065551,26.6535232,28.2899626
0.0833333333,21.5901729,24.5265986,26.8972771,28.3498274
0.125,21.8434767,24.852772,27.0468332,28.6279316
0.166666667,22.3649003,25.046622,26.9562027,28.5499429
0.208333333,22.270957,25.0961549,26.9685984,29.1555536
0.25,23.065799,25.4961928,27.4904562,28.8811681
0.291666667,22.6328801,25.5449628,27.303415,28.7205331
0.333333333,23.1339569,25.5481434,27.3215135,28.8709386
0.375,23.1561783,26.0626442,27.4322116,29.2647645
0.416666667,23.7336998,25.8969736,27.4149816,29.0902778
0.458333333,23.8050821,26.0479991,27.9046037,29.4748769
0.5,23.8725278,26.1709656,27.9259486,29.1622638
0.541666667,24.290305,26.1602942,27.6347428,29.5350579
0.583333333,24.2514653,26.7159114,28.099492,29.4830414
0.625,24.7338525,26.6552696,28.1449937,29.5156186
0.666666667,24.7213826,26.472972,27.9617263,30.0796885
0.708333333,25.2079232,26.6717518,28.4982485,29.9334019
0.75,25.1183295,27.1150647,28.1034072,30.2895905
0.791666667,25.3339234,26.9519918,28.3411373,30.3502697
0.833333333,25.4639888,27.0337209,28.5104686,30.0988435
0.875,25.5293594,27.1211341,28.5630795,30.4478877
0.916666667,25.6538243,26.998663,28.8895296,30.5762441
0.958333333,25.6718427,27.3928261,28.8955035,30.6286847
1,25.8410862,27.4781679,29.1901242,30.7379672
1.04166667,26.1259522,27.3915662,29.0907352,30.8230184
1.08333333,26.1838259,27.755096,29.5620984,30.7610001
1.125,26.5349404,27.6026652,29.2704823,31.2171797
1.16666667,26.7136093,28.0355874,29.6850987,31.3529471
1.20833333,26.541551,27.9364897,29.5833079,31.7728816
1.25,26.7984959,28.059319,29.6941074,31.2453573
1.29166667,26.9413268,28.3335608,30.3754526,31.8059533
1.33333333,26.8198266,28.6546135,30.0528191,32.0088953
1.375,27.0425707,28.5267363,30.3543193,32.0990333
1.41666667,27.2686151,28.4509428,30.3400012,32.2198775
1.45833333,27.3149096,29.0268719,30.8235935,32.2064326
1.5,27.6285142,28.9739273,30.7167975,32.3289557
1.54166667,27.311503,28.9465474,31.0640008,32.8835756
1.58333333,27.837079,29.1053632,31.0628773,32.933305
1.625,27.7110888,29.5043372,31.4953786,33.0596423
1.66666667,27.7504031,29.7439417,31.6938738,33.4188592
1.70833333,27.8239891,29.6250383,31.6459279,33.4187604
1.75,27.7225386,30.0076953,31.9256102,33.4459082
1.79166667,28.3468539,30.0661049,32.0084511,33.51646
1.83333333,28.5435533,30.4875473,32.0521364,33.7456934
1.875,28.7788183,30.4164047,32.3712032,34.0315701
1.91666667,28.9324531,30.7148095,32.492141,34.1123181
1.95833333,28.958494,30.8429689,32.717408,34.0322872
2,29.1158438,31.036044,32.6005184,34.6592457
2.04166667,29.3069769,31.2691443,33.0175283,34.3844162
2.08333333,29.6069113,31.4961091,33.0820402,34.4597433
2.125,29.5958584,31.7029291,33.3345148,34.7420768
2.16666667,29.6891401,31.8808903,33.406726,35.1399596
2.20833333,30.1531169,31.8027443,33.6471025,35.2070846
2.25,30.138081,32.0497099,33.5877132,35.7177458
2.29166667,30.5277994,32.2421894,33.8929793,35.5682353
2.33333333,30.7743463,32.8703173,34.0528575,35.6779545
2.375,31.0081581,32.4881917,34.2028723,35.4733795
2.41666667,30.6975342,32.7937393,34.3380493,36.1162726
2.45833333,30.7671091,33.1726112,34.5019365,36.7439441
2.5,31.3515482,33.0516041,34.4907988,36.4775956
2.54166667,31.2587947,33.3715522,34.7446396,36.784223
2.58333333,31.777384,33.5912706,34.7871348,37.0461612
2.625,31.912516,33.505546,35.2965788,37.4080939
2.66666667,31.9271421,33.7628574,35.6020701,37.7466392
2.70833333,32.3330804,34.4027771,35.5806501,38.0054938
2.75,32.2824169,33.8139469,35.9603603,38.1346851
2.79166667,32.5905451,34.270556,35.7075067,38.681743
2.83333333,32.7703909,34.4360382,36.0460985,39.1958023
2.875,33.077643,34.471304,36.5896182,39.3322477
2.91666667,33.2134757,34.7799319,36.9426979,39.7561399
2.95833333,33.4899861,34.9934534,37.153071,39.907633
3,33.2695759,35.2333707,37.4400611,40.1848802
3.04166667,33.4927766,35.5354804,37.7382357,40.744896
3.08333333,33.9926459,35.7093444,37.6923505,40.9135555
3.125,34.0753829,35.9162533,38.5388836,41.1947626
3.16666667,34.2186147,35.8222856,38.4711573,41.8556309
3.20833333,34.3822848,36.0127033,38.6085783,42.2132802
3.25,33.9339965,36.1218768,38.9034553,42.2196077
3.29166667,34.0516159,36.4316486,38.8537361,42.5419641
3.33333333,34.3066771,36.5135473,38.9636345,42.5208756
3.375,34.0259474,36.3887754,39.5309513,43.0728112
3.41666667,34.1077092,36.1859765,39.5805991,42.9502628
3.45833333,34.0792452,36.193459,39.4537477,43.0124344
3.5,33.7808896,36.5305462,39.9513905,43.3120554
3.54166667,33.6841537,36.5230171,39.6194325,43.2836859
3.58333333,33.8228657,36.6059956,39.9940932,43.1048578
3.625,34.012875,36.3571589,39.8806996,43.3498712
3.66666667,33.7746385,36.5442612,39.9002236,43.3099471
3.70833333,33.7817695,36.7476943,39.9616865,43.0698035
3.75,33.6546011,36.523414,40.0919758,43.2222821
3.79166667,33.5321576,36.5391776,40.1626436,43.3801476
3.83333333,33.8204562,36.6079298,40.0428052,43.1242226
3.875,33.7615098,36.9409395,39.9468018,42.9859312
3.91666667,33.6472511,36.8916162,40.2214649,43.383942
3.95833333,33.9336144,37.1352573,40.2491233,42.9056342
4,33.8120614,36.9380561,40.4293261,42.9019165
4.04166667,33.9720533,37.2868318,40.2957406,42.8253221
4.08333333,33.6685514,37.2520855,40.6524437,42.7175995
4.125,34.2831653,37.0387093,40.5646592,42.4525939
4.16666667,34.0606318,37.24017,40.3824344,42.7643039
4.20833333,34.2475382,37.491273,40.1591488,42.542894
4.25,34.4162711,37.5456901,40.5871216,42.6098723
4.29166667,34.2059805,37.5511359,40.7663191,42.3509727
4.33333333,34.7422401,37.9609591,40.353984,42.0581853
4.375,34.5612139,37.6484753,40.321105,42.3899412
4.41666667,34.6605671,37.7999961,40.3661728,42.0465838
4.45833333,34.8931069,37.8617441,40.7470665,41.9430888
4.5,35.0520489,38.0815113,40.3358878,41.7608135
4.54166667,35.0373245,38.0355571,40.3471244,41.9656047
4.58333333,35.1881626,38.1389815,40.1461334,41.8401862
4.625,35.3828227,38.0247123,40.3122063,41.7555981
4.66666667,35.6073799,38.2198949,40.3177659,41.4601938
4.70833333,35.4552881,38.2976326,40.1329211,41.4559768
4.75,35.7488086,38.2192689,39.7942244,41.3145532
4.79166667,35.645534,38.3592184,39.7530301,41.425649
4.83333333,35.849813,38.4910857,39.8916946,41.0940154
4.875,35.7033467,38.0168338,39.8787775,41.1842571
4.91666667,35.7837348,38.0436639,39.8809251,41.1898389
4.95833333,36.1036118,38.1572623,39.8642499,41.1655074
5,36.0250123,37.929892,39.4691209,40.8922338
5.04166667,36.005716,38.4228563,39.5860214,40.9617754
5.08333333,36.0257471,38.0733863,39.4612788,40.9028389
5.125,36.0495535,37.9467685,39.2513266,40.7722632
5.16666667,36.4016949,37.8892145,39.6463967,40.848766
5.20833333,36.0306977,38.1109093,39.2316573,41.0348039
5.25,36.2277774,38.161833,39.1781531,41.0110046
5.29166667,36.3896722,38.0886448,39.434702,40.666513
5.33333333,36.4491895,37.6168135,39.0950717,40.8527061
5.375,36.2547798,37.9247709,39.3515845,40.9183966
5.41666667,36.437191,37.9254552,39.2501709,40.9949759
5.45833333,36.6251694,37.8288039,39.3353729,41.0632604
5.5,36.6238716,37.8438876,39.1361337,41.1807342
5.54166667,36.4393804,37.852389,39.3706315,41.2082699
5.58333333,36.289398,37.8298461,39.3583069,41.6448641
5.625,36.5713604,37.6307473,39.1381328,41.4530434
5.66666667,36.4444964,37.7658053,39.4154326,41.2479391
5.70833333,36.4059685,37.608128,39.7165625,41.4813565
5.75,36.367368,37.7297873,39.6973942,41.5957994
5.79166667,36.5491551,37.874559,39.5372737,41.7876154
5.83333333,36.156707,37.7040369,39.9309965,41.6252993
5.875,36.527007,37.9681776,40.0340077,41.8432545
5.91666667,36.4177834,38.4982601,39.9989991,41.7276873
5.95833333,36.4911759,38.1302054,39.928719,42.1191299
6,36.4100591,37.9769727,40.1424531,42.2018143
6.04166667,36.4453163,38.077954,40.3953528,41.9021639
6.08333333,36.5508374,37.8689032,40.2704462,42.2526552
6.125,36.2432765,38.3759306,40.2834339,42.0586819
6.16666667,36.4814026,38.3455813,40.8079267,42.3828303
6.20833333,36.4890217,38.4442262,40.8105006,42.4921107
6.25,36.7163958,38.7323296,40.6718685,42.7963523
6.29166667,36.5640219,38.5090129,40.7364426,42.4990392
6.33333333,36.7097977,38.8158213,40.9220191,42.7966529
6.375,36.5814518,38.9846605,40.9395822,42.9570488
6.41666667,36.8507358,38.8675643,40.9011892,42.8633091
6.45833333,36.5498656,38.9314992,40.7739832,42.9770825
6.5,36.5274697,39.0840602,40.9267263,43.1197763
6.54166667,36.6385149,38.9386007,41.085678,42.8928359
6.58333333,36.321247,38.8624434,40.9646637,43.1837882
6.625,36.5338546,38.9720821,41.0407382,43.1433629
6.66666667,36.3615469,38.6048954,41.0672825,43.3232319
6.70833333,36.3720384,38.7720074,40.9022289,43.326495
6.75,36.0511893,38.4378948,40.7419071,43.002654
6.79166667,36.0338085,38.7370242,40.5613018,43.1638715
6.83333333,35.7170326,38.4512171,40.5188831,42.9405029
6.875,35.8237623,38.0492539,40.2439878,42.8178089
6.91666667,35.5281874,37.7857173,40.2210591,42.6762968
6.95833333,35.2373191,37.8039995,40.0858643,42.5299548
7,34.8467438,37.4381692,39.9860684,41.9571963
7.04166667,34.8524827,37.1353977,39.6478865,42.3663918
7.08333333,34.9666332,36.9495602,39.2416192,42.6560221
7.125,34.6509901,36.8797378,39.4452924,42.1556094
7.16666667,34.5127649,36.6610816,38.7181338,42.3302607
7.20833333,34.0562423,36.6147382,38.8553191,41.8938602
7.25,34.3911389,36.6619288,38.7535055,41.824162
7.29166667,34.4955346,36.5473302,38.8026889,41.5048578
7.33333333,34.4026352,36.4604986,38.666431,41.6621419
7.375,34.4163151,36.4505181,38.8852677,41.7747909
7.41666667,34.6730124,36.7606784,38.8272576,41.9378191
7.45833333,34.5912044,36.8347192,39.0853893,42.2589446
7.5,35.0686254,36.7994707,39.2731776,42.2490926
7.54166667,35.1962135,37.0811273,39.4430143,42.3822535
7.58333333,35.4393109,37.084874,40.1264799,42.7783249
7.625,35.8805656,37.877575,39.9730978,43.2790643
7.66666667,35.8072554,37.8739975,40.2448545,43.5732011
7.70833333,36.4826528,38.0073748,40.7531923,44.0164348
7.75,36.4743638,38.4658002,41.0594158,44.3193436
7.79166667,36.7400956,38.868414,41.3310132,44.6178184
7.83333333,37.1102999,39.1464364,42.1042651,44.9662769
7.875,37.4222574,39.1408086,42.3141512,45.28386
7.91666667,37.1008385,39.4582231,42.5208848,45.6448726
7.95833333,37.5476636,39.9105624,42.4961971,46.1771243
8,37.6904223,39.9405082,43.2547142,46.2339922
8.04166667,37.6417527,40.1704164,43.2672618,46.6667845
8.08333333,37.7084324,40.3706889,43.4223029,46.6225864
8.125,37.5487687,40.6015666,43.7365161,46.7256857
8.16666667,37.7753067,40.4862787,43.8857853,47.0893008
8.20833333,37.9198889,40.6422039,44.1707841,47.244904
8.25,38.0457734,40.992106,44.4186805,47.0914482
8.29166667,38.0816983,40.7584211,44.2804856,47.0540027
8.33333333,38.1563223,41.2237849,44.235686,46.724138
8.375,38.0917774,41.2437416,44.8276503,46.9905757
8.41666667,38.2386979,41.3769564,44.4951603,46.9206972
8.45833333,38.1565669,41.175729,44.2655212,46.9973473
8.5,38.322991,41.2269005,44.5227841,46.6445069
8.54166667,38.2724849,41.5276476,44.4833485,46.4872352
8.58333333,38.1906726,41.721357,44.4498325,46.4171672
8.625,38.6468958,41.7617914,44.4427573,46.5214105
8.66666667,38.5713045,41.7853591,44.5381168,46.2703651
8.70833333,38.1861354,41.6858992,44.3756399,46.3307909
8.75,38.4379276,41.3439324,44.3747364,45.9344959
8.79166667,38.649294,41.6683933,44.1853346,45.9393043
8.83333333,38.5926912,42.0424133,44.1796598,45.5982276
8.875,38.8782983,41.7757753,44.0088402,45.4943401
8.91666667,38.863739,41.8143408,44.0089918,45.5308806
8.95833333,38.9465464,42.2922936,44.1377404,45.194365
9,38.8445577,41.5969176,43.4712794,44.8647084
9.04166667,38.8045563,41.821237,43.7236892,44.8663543
9.08333333,39.368932,42.0285792,43.5660074,44.6353793
9.125,39.2394452,41.506304,43.7207058,44.7999954
9.16666667,39.0912357,41.7937326,43.3470203,44.4245165
9.20833333,39.4401086,41.9922476,43.2382473,44.4834197
9.25,39.203069,41.64185,43.1427411,44.3409916
9.29166667,39.4385821,41.7496033,43.1506271,44.218167
9.33333333,39.5150353,41.9107814,42.885365,44.3130409
9.375,39.3085388,41.6668501,42.8233194,43.872485
9.41666667,39.333477,41.3364258,42.833167,43.9319305
9.45833333,39.5132142,41.1963098,42.3517982,43.9374615
9.5,39.5362582,41.4103584,42.4831786,44.0248789
9.54166667,39.4726211,41.3636027,42.5294399,43.6729238
9.58333333,39.6528116,41.2328598,42.1757688,43.6386706
9.625,39.9555448,40.8471006,42.4392626,43.8819004
9.66666667,39.6078631,41.0513418,42.0988518,43.6281515
9.70833333,39.7844782,40.8795444,41.968154,43.7903441
9.75,39.6997542,40.7508622,42.1560035,43.8494437
9.79166667,39.6070709,40.9307175,42.2547506,43.6160552
9.83333333,39.4289233,40.8751359,41.9214787,43.6183831
9.875,39.5659468,40.7291571,41.9407116,43.9286362
9.91666667,39.5017769,40.8064643,42.0966852,44.0050682
9.95833333,39.251983,40.4531942,42.1052482,44.0924808
10,39.3907229,40.3782397,42.2785718,44.1481889
"""]
if __name__ == "__main__":
    main()
