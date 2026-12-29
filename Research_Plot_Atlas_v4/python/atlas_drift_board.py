"""漂移与滑窗诊断  /  Drift monitoring   ·   drift_board
对照原始数据、滑动中心和离散度随时间变化
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_drift_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  冲击与回稳   /   ember   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  02  双峰载荷   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
  03  缓变温升   /   thermal   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
        "h": ["Time", "S01"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "ember",
        "rows": 241,
        "cols": 2,
        "seed": 1058213058,
    },
    {
        "name": "双峰载荷",
        "x": "Time (s)",
        "y": "Load (N)",
        "h": ["Time", "S01"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "mineral",
        "rows": 241,
        "cols": 2,
        "seed": 639262072,
    },
    {
        "name": "缓变温升",
        "x": "Time (s)",
        "y": "Temperature (C)",
        "h": ["Time", "S01"],
        "note": "首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。",
        "palette": "thermal",
        "rows": 241,
        "cols": 2,
        "seed": 1360883182,
    },
]
KEY = "drift_board"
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
SAMPLES = ["""Time,S01
0,6.11124522
0.0416666667,6.38473469
0.0833333333,5.27042026
0.125,6.86876046
0.166666667,7.82930745
0.208333333,5.7802679
0.25,7.50957369
0.291666667,5.39601791
0.333333333,6.29065695
0.375,5.19135351
0.416666667,4.40024331
0.458333333,7.32519473
0.5,7.69365964
0.541666667,5.6167825
0.583333333,7.21814817
0.625,6.26911367
0.666666667,8.01766448
0.708333333,5.7738996
0.75,5.4009066
0.791666667,4.74206743
0.833333333,6.57635867
0.875,4.70275658
0.916666667,5.48059839
0.958333333,5.93987913
1,6.90848083
1.04166667,7.5185826
1.08333333,7.73288994
1.125,5.80699286
1.16666667,6.84878149
1.20833333,5.20749137
1.25,5.52961693
1.29166667,5.87408949
1.33333333,4.78305442
1.375,5.71508766
1.41666667,5.36114316
1.45833333,3.97667967
1.5,5.34017767
1.54166667,4.18313687
1.58333333,4.38661463
1.625,4.86592412
1.66666667,4.45386321
1.70833333,5.58973184
1.75,5.07742592
1.79166667,5.45985724
1.83333333,5.93420326
1.875,5.2626348
1.91666667,4.94793835
1.95833333,6.04821398
2,3.03505507
2.04166667,3.37851653
2.08333333,4.87757277
2.125,6.80025113
2.16666667,4.33391114
2.20833333,6.28527768
2.25,8.01743353
2.29166667,7.97946168
2.33333333,9.53140286
2.375,8.03206572
2.41666667,9.6659453
2.45833333,11.5770639
2.5,13.8878651
2.54166667,15.6031791
2.58333333,18.1334886
2.625,22.1584483
2.66666667,27.4630626
2.70833333,30.5386541
2.75,34.6381318
2.79166667,37.9983081
2.83333333,41.4875234
2.875,41.6821412
2.91666667,43.7724559
2.95833333,45.8218961
3,42.1133812
3.04166667,42.3752001
3.08333333,41.0075113
3.125,38.0539459
3.16666667,33.3246196
3.20833333,31.7496126
3.25,30.5995761
3.29166667,30.5508679
3.33333333,25.2665122
3.375,27.8773363
3.41666667,25.22311
3.45833333,24.5173144
3.5,27.6208046
3.54166667,26.9262185
3.58333333,27.1026616
3.625,26.8537806
3.66666667,26.7702187
3.70833333,25.695395
3.75,23.0051689
3.79166667,24.0942285
3.83333333,23.2735765
3.875,22.3476119
3.91666667,20.8918548
3.95833333,20.3854665
4,19.4286359
4.04166667,20.1663772
4.08333333,18.6274747
4.125,19.3673442
4.16666667,20.3732722
4.20833333,21.6589959
4.25,24.0789298
4.29166667,23.3438719
4.33333333,21.777986
4.375,25.3500832
4.41666667,25.5804442
4.45833333,25.4833576
4.5,24.3682232
4.54166667,25.0290661
4.58333333,25.2080953
4.625,22.1812316
4.66666667,22.4454707
4.70833333,20.2329133
4.75,23.483971
4.79166667,21.5511313
4.83333333,21.4902802
4.875,21.4057408
4.91666667,21.7212828
4.95833333,21.6454244
5,21.9376999
5.04166667,22.9311538
5.08333333,24.6367709
5.125,23.2606909
5.16666667,24.0762965
5.20833333,25.1339528
5.25,24.315526
5.29166667,24.2640771
5.33333333,25.7386959
5.375,25.6526943
5.41666667,24.7383654
5.45833333,23.9521881
5.5,23.374192
5.54166667,21.4988439
5.58333333,21.4682683
5.625,22.2478033
5.66666667,22.86952
5.70833333,21.711862
5.75,22.1148023
5.79166667,20.9849508
5.83333333,22.4685409
5.875,21.7233723
5.91666667,21.7501488
5.95833333,24.4287143
6,22.9900131
6.04166667,21.4708465
6.08333333,21.3030055
6.125,22.2999746
6.16666667,22.9450651
6.20833333,22.9277253
6.25,21.4110095
6.29166667,20.6714552
6.33333333,22.801235
6.375,22.7706504
6.41666667,22.3523788
6.45833333,21.5009878
6.5,22.0974737
6.54166667,21.70729
6.58333333,21.5156888
6.625,22.590011
6.66666667,23.6262364
6.70833333,22.7067384
6.75,23.2547326
6.79166667,23.1266992
6.83333333,24.2633576
6.875,25.1559549
6.91666667,26.9889673
6.95833333,24.8596846
7,25.2838802
7.04166667,27.4562822
7.08333333,25.4321832
7.125,27.9075209
7.16666667,27.8985317
7.20833333,28.7531237
7.25,28.1066498
7.29166667,28.2601189
7.33333333,30.3604284
7.375,28.3847507
7.41666667,27.687975
7.45833333,28.9598755
7.5,28.5410987
7.54166667,29.9571309
7.58333333,28.2604758
7.625,29.1336478
7.66666667,27.1755163
7.70833333,26.0006355
7.75,26.825598
7.79166667,23.558683
7.83333333,26.7603415
7.875,23.325429
7.91666667,24.1605841
7.95833333,24.3559065
8,24.8978618
8.04166667,23.2074661
8.08333333,22.4067162
8.125,21.5328761
8.16666667,22.5963006
8.20833333,22.3963807
8.25,22.1598811
8.29166667,21.4212185
8.33333333,22.0722326
8.375,22.1261252
8.41666667,21.9433171
8.45833333,22.1317195
8.5,24.4317324
8.54166667,21.0366616
8.58333333,22.4720174
8.625,24.5476385
8.66666667,21.8192661
8.70833333,22.6691046
8.75,21.4991458
8.79166667,21.3759657
8.83333333,23.7847522
8.875,21.2333001
8.91666667,22.5814449
8.95833333,21.0470406
9,21.5200518
9.04166667,23.8089897
9.08333333,23.0633788
9.125,22.8525102
9.16666667,25.7666394
9.20833333,21.3293521
9.25,22.6761033
9.29166667,23.1435876
9.33333333,23.3752238
9.375,22.6616311
9.41666667,23.0967012
9.45833333,22.3821275
9.5,24.5528783
9.54166667,23.4893532
9.58333333,22.8246284
9.625,23.9367476
9.66666667,22.9226374
9.70833333,23.0687198
9.75,22.8124066
9.79166667,23.3646292
9.83333333,24.436241
9.875,22.6352123
9.91666667,23.9621778
9.95833333,21.9963869
10,23.1210134
""",
"""Time,S01
0,21.0632781
0.0416666667,25.3491034
0.0833333333,22.274813
0.125,24.2907737
0.166666667,25.8274629
0.208333333,24.3031929
0.25,28.3666286
0.291666667,26.6236966
0.333333333,26.1257689
0.375,28.8507469
0.416666667,29.3490394
0.458333333,27.6076451
0.5,30.5147353
0.541666667,28.9345935
0.583333333,26.2929974
0.625,26.045049
0.666666667,21.9716299
0.708333333,29.4971802
0.75,27.0600103
0.791666667,24.3000148
0.833333333,23.1416332
0.875,27.2673265
0.916666667,25.1972664
0.958333333,21.731621
1,26.8029262
1.04166667,20.4510741
1.08333333,25.9498812
1.125,20.6444699
1.16666667,18.0671818
1.20833333,23.3565962
1.25,20.5692706
1.29166667,20.6565306
1.33333333,18.6469741
1.375,20.2972287
1.41666667,18.9133895
1.45833333,21.9901502
1.5,21.6013238
1.54166667,20.7044973
1.58333333,18.8044216
1.625,22.015779
1.66666667,20.8918865
1.70833333,20.7677841
1.75,19.1757842
1.79166667,19.7158014
1.83333333,26.5959827
1.875,20.5556264
1.91666667,24.8868056
1.95833333,23.7483097
2,25.3449114
2.04166667,22.7031076
2.08333333,25.8798721
2.125,28.8008608
2.16666667,26.5884256
2.20833333,26.9008508
2.25,37.0733355
2.29166667,32.2775829
2.33333333,33.4951093
2.375,35.7008886
2.41666667,38.3170255
2.45833333,39.0917819
2.5,39.7312837
2.54166667,41.5732428
2.58333333,44.0571928
2.625,47.631259
2.66666667,49.0969076
2.70833333,51.9742254
2.75,54.5219751
2.79166667,48.3077057
2.83333333,62.0181775
2.875,56.6716437
2.91666667,59.7527287
2.95833333,51.4076185
3,58.8772604
3.04166667,57.6627976
3.08333333,59.4782485
3.125,60.3368172
3.16666667,53.7138293
3.20833333,60.7132558
3.25,59.4110323
3.29166667,61.428304
3.33333333,55.4107421
3.375,52.0566526
3.41666667,51.3185638
3.45833333,50.6367238
3.5,49.0663982
3.54166667,44.7597428
3.58333333,48.7856262
3.625,49.0810962
3.66666667,43.5976816
3.70833333,43.0752057
3.75,41.8798626
3.79166667,41.4562396
3.83333333,38.955267
3.875,40.8112984
3.91666667,32.6771053
3.95833333,32.7159538
4,37.0592582
4.04166667,30.3032621
4.08333333,32.2868129
4.125,27.8056542
4.16666667,30.0411476
4.20833333,29.4132405
4.25,31.2466063
4.29166667,26.412282
4.33333333,28.4798227
4.375,25.7322944
4.41666667,27.8154473
4.45833333,28.2806392
4.5,27.6172184
4.54166667,25.7119434
4.58333333,29.9519236
4.625,26.945834
4.66666667,24.5307403
4.70833333,24.0945688
4.75,25.9334186
4.79166667,24.334388
4.83333333,24.0826372
4.875,25.3289181
4.91666667,26.7347866
4.95833333,24.4527147
5,25.0427128
5.04166667,25.3773112
5.08333333,23.540043
5.125,26.3628685
5.16666667,20.0741515
5.20833333,21.8400827
5.25,24.2470769
5.29166667,21.9311838
5.33333333,23.5764601
5.375,24.6321368
5.41666667,21.4996015
5.45833333,15.604767
5.5,23.0101675
5.54166667,19.8781935
5.58333333,20.0832676
5.625,23.1929314
5.66666667,20.7238723
5.70833333,23.4468887
5.75,22.9611727
5.79166667,19.2996463
5.83333333,24.6333319
5.875,22.7621329
5.91666667,18.5456891
5.95833333,22.9169547
6,21.3474845
6.04166667,23.6995045
6.08333333,29.4378289
6.125,23.6501833
6.16666667,26.5030684
6.20833333,22.7562779
6.25,25.7913025
6.29166667,25.6733906
6.33333333,23.9930466
6.375,28.5867644
6.41666667,27.1500794
6.45833333,25.8131274
6.5,30.8792
6.54166667,28.4312702
6.58333333,30.1297474
6.625,27.6552291
6.66666667,33.0259895
6.70833333,33.2379167
6.75,41.4528043
6.79166667,38.7053156
6.83333333,35.5397953
6.875,36.3293618
6.91666667,40.6345003
6.95833333,40.4810502
7,39.5261654
7.04166667,43.9683488
7.08333333,42.5005787
7.125,45.3102398
7.16666667,45.8919195
7.20833333,43.5979388
7.25,44.3170286
7.29166667,43.6643645
7.33333333,48.4132819
7.375,42.5329249
7.41666667,40.5028314
7.45833333,41.4222746
7.5,41.7888493
7.54166667,39.7215517
7.58333333,39.7963169
7.625,32.3567041
7.66666667,36.3629211
7.70833333,30.8748226
7.75,27.1722099
7.79166667,33.3099889
7.83333333,29.5233083
7.875,26.1010769
7.91666667,26.7955231
7.95833333,26.555282
8,25.9778158
8.04166667,23.541066
8.08333333,26.0830317
8.125,26.6601312
8.16666667,26.6918743
8.20833333,25.8931991
8.25,26.8823569
8.29166667,28.561182
8.33333333,23.500373
8.375,25.0879637
8.41666667,26.9149275
8.45833333,22.3726911
8.5,22.9898238
8.54166667,21.365516
8.58333333,22.485153
8.625,25.0307191
8.66666667,25.0284684
8.70833333,23.4512138
8.75,19.3011067
8.79166667,21.4775513
8.83333333,20.9438955
8.875,23.6148142
8.91666667,26.1357316
8.95833333,20.6882329
9,22.3346245
9.04166667,20.5275121
9.08333333,23.2472864
9.125,23.0468712
9.16666667,16.9038616
9.20833333,22.273268
9.25,23.6973732
9.29166667,17.6813531
9.33333333,21.6956939
9.375,16.6953351
9.41666667,22.1410915
9.45833333,25.1743532
9.5,20.1840909
9.54166667,22.2952196
9.58333333,23.3805829
9.625,23.4390176
9.66666667,22.1807468
9.70833333,22.4297011
9.75,21.9638234
9.79166667,22.4506642
9.83333333,25.1748214
9.875,22.2146986
9.91666667,25.4189661
9.95833333,25.9931487
10,22.5006013
""",
"""Time,S01
0,21.5748843
0.0416666667,19.3860924
0.0833333333,19.9468127
0.125,20.4295383
0.166666667,22.4951995
0.208333333,23.2960051
0.25,22.3605823
0.291666667,22.6772873
0.333333333,23.1574289
0.375,23.7505076
0.416666667,24.0406383
0.458333333,24.5084806
0.5,24.8438416
0.541666667,23.2541792
0.583333333,23.3452742
0.625,25.1311444
0.666666667,24.1521471
0.708333333,24.2228973
0.75,24.8026103
0.791666667,24.2366108
0.833333333,23.3030718
0.875,26.1728442
0.916666667,24.710718
0.958333333,26.43376
1,25.1782715
1.04166667,24.4846957
1.08333333,27.1350683
1.125,26.0378686
1.16666667,25.2005142
1.20833333,27.4030489
1.25,27.562288
1.29166667,27.5925583
1.33333333,26.9890414
1.375,26.0007249
1.41666667,27.9604548
1.45833333,27.3388835
1.5,25.7086154
1.54166667,27.7631145
1.58333333,25.8978165
1.625,29.8373499
1.66666667,29.9968401
1.70833333,27.5355832
1.75,27.3661865
1.79166667,27.9793372
1.83333333,28.0803716
1.875,27.1655952
1.91666667,29.0018726
1.95833333,28.5237585
2,27.9398244
2.04166667,29.0229133
2.08333333,27.9063479
2.125,28.9954471
2.16666667,29.3741763
2.20833333,29.3687876
2.25,29.4339421
2.29166667,31.0227246
2.33333333,29.670223
2.375,30.3217407
2.41666667,31.2792027
2.45833333,31.2605252
2.5,32.0292135
2.54166667,32.2177237
2.58333333,31.8407699
2.625,32.0431257
2.66666667,31.9699448
2.70833333,32.319284
2.75,33.1702014
2.79166667,31.854822
2.83333333,32.9806543
2.875,32.0007061
2.91666667,33.5758916
2.95833333,32.8063877
3,33.8936022
3.04166667,34.2943625
3.08333333,33.0920084
3.125,35.5222509
3.16666667,32.7425061
3.20833333,33.3477544
3.25,32.9833139
3.29166667,32.993968
3.33333333,34.1248688
3.375,34.0225267
3.41666667,33.2644332
3.45833333,34.8125062
3.5,34.7101641
3.54166667,34.4168012
3.58333333,34.4860555
3.625,35.6199707
3.66666667,31.9625567
3.70833333,33.6466254
3.75,34.2192879
3.79166667,35.9246461
3.83333333,33.8549088
3.875,34.5195808
3.91666667,34.4195553
3.95833333,32.9972474
4,33.427706
4.04166667,34.3618156
4.08333333,33.1580438
4.125,32.9206981
4.16666667,33.7722607
4.20833333,33.8056921
4.25,34.2427446
4.29166667,34.0203956
4.33333333,35.8846117
4.375,33.1357223
4.41666667,36.0582854
4.45833333,35.1325731
4.5,36.4854924
4.54166667,35.3732949
4.58333333,34.8688823
4.625,34.8686509
4.66666667,35.9652833
4.70833333,34.7477533
4.75,34.9791143
4.79166667,36.2861993
4.83333333,34.0522795
4.875,36.2273937
4.91666667,36.9062878
4.95833333,35.996952
5,36.5517567
5.04166667,39.7713697
5.08333333,37.0536229
5.125,35.4104028
5.16666667,37.409833
5.20833333,36.8695347
5.25,37.2867268
5.29166667,37.2723102
5.33333333,36.083174
5.375,36.3341602
5.41666667,36.8525069
5.45833333,36.4058027
5.5,36.4284989
5.54166667,37.0100437
5.58333333,36.4323135
5.625,36.5255495
5.66666667,37.5999531
5.70833333,35.8350565
5.75,37.5013306
5.79166667,36.4384907
5.83333333,35.7320801
5.875,37.2841488
5.91666667,37.8610797
5.95833333,35.5618468
6,37.5444564
6.04166667,36.9829859
6.08333333,37.0385468
6.125,35.2703532
6.16666667,34.4469046
6.20833333,36.5994492
6.25,36.469208
6.29166667,36.3005637
6.33333333,35.8264155
6.375,37.3596186
6.41666667,36.9264774
6.45833333,35.2892656
6.5,36.4796861
6.54166667,36.5685502
6.58333333,37.3435434
6.625,35.5592906
6.66666667,35.7122207
6.70833333,35.3351605
6.75,35.556391
6.79166667,37.0979418
6.83333333,34.2601501
6.875,35.9832759
6.91666667,34.3666629
6.95833333,36.2477002
7,35.0570136
7.04166667,34.4298066
7.08333333,35.348601
7.125,35.8204658
7.16666667,33.4799228
7.20833333,35.6789383
7.25,33.6482726
7.29166667,33.4561844
7.33333333,35.5755774
7.375,34.8393996
7.41666667,34.6393881
7.45833333,35.2351938
7.5,36.7029415
7.54166667,34.7073682
7.58333333,36.4103688
7.625,36.3890926
7.66666667,35.5840446
7.70833333,35.1772622
7.75,37.3931569
7.79166667,35.332118
7.83333333,37.8196006
7.875,37.2230127
7.91666667,37.5566585
7.95833333,36.6903649
8,38.6595638
8.04166667,38.2442767
8.08333333,36.6237541
8.125,37.0996699
8.16666667,37.1305986
8.20833333,37.4989102
8.25,38.8649023
8.29166667,36.9352328
8.33333333,38.3134626
8.375,37.1941615
8.41666667,37.2458349
8.45833333,36.5901914
8.5,37.6032384
8.54166667,39.4843342
8.58333333,38.6744899
8.625,38.6376181
8.66666667,37.6054085
8.70833333,38.059482
8.75,38.0138982
8.79166667,38.000357
8.83333333,37.7249322
8.875,40.8691299
8.91666667,38.4419054
8.95833333,38.1827438
9,40.1111287
9.04166667,40.0542455
9.08333333,38.1616702
9.125,38.6572166
9.16666667,40.4863458
9.20833333,40.0643298
9.25,39.8521866
9.29166667,40.2112991
9.33333333,40.7076187
9.375,40.0603824
9.41666667,38.0114004
9.45833333,40.7113029
9.5,38.4503124
9.54166667,38.9976533
9.58333333,39.4551891
9.625,40.0538252
9.66666667,40.28949
9.70833333,39.2104339
9.75,39.5940569
9.79166667,37.5796231
9.83333333,38.3334927
9.875,39.9145953
9.91666667,39.712056
9.95833333,39.2944022
10,40.4162962
"""]
if __name__ == "__main__":
    main()
