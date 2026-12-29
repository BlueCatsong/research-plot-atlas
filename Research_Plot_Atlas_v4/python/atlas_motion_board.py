"""平面运动学联图  /  Planar kinematics   ·   motion_board
同时显示轨迹、速度模长和加速度模长
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_motion_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  单周轨迹   /   wash   ·   按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。
  02  双周轨迹   /   balance   ·   按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。
  03  三周轨迹   /   tide   ·   按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。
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
        "name": "单周轨迹",
        "x": "X (m)",
        "y": "Y (m)",
        "h": ["Time", "X", "Y", "Z", "Xobs", "Yobs", "Zobs"],
        "note": "按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。",
        "palette": "wash",
        "rows": 321,
        "cols": 7,
        "seed": 1930833514,
    },
    {
        "name": "双周轨迹",
        "x": "X (m)",
        "y": "Y (m)",
        "h": ["Time", "X", "Y", "Z", "Xobs", "Yobs", "Zobs"],
        "note": "按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。",
        "palette": "balance",
        "rows": 321,
        "cols": 7,
        "seed": 1780449232,
    },
    {
        "name": "三周轨迹",
        "x": "X (m)",
        "y": "Y (m)",
        "h": ["Time", "X", "Y", "Z", "Xobs", "Yobs", "Zobs"],
        "note": "按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。",
        "palette": "tide",
        "rows": 321,
        "cols": 7,
        "seed": 488132422,
    },
]
KEY = "motion_board"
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
SAMPLES = ["""Time,X,Y,Z,Xobs,Yobs,Zobs
0,0,0,0,0,0.05,0
0.0196349541,0.0196336925,0.0266966747,0.00490873852,0.0251141861,0.076455911,0.0054977493
0.0392699082,0.0392598158,0.0533521851,0.00981747704,0.0501174338,0.102391449,0.0109952715
0.0589048623,0.0588708037,0.0799254303,0.0147262156,0.074900757,0.127772447,0.0164923397
0.0785398163,0.0784590957,0.106375436,0.0196349541,0.0993590383,0.152569413,0.021988727
0.0981747704,0.0980171403,0.132661419,0.0245436926,0.123392872,0.176757482,0.0274842068
0.117809725,0.117537397,0.158742847,0.0294524311,0.146910298,0.200316328,0.0329785531
0.137444679,0.137012342,0.184579506,0.0343611696,0.169828399,0.223230029,0.0384715399
0.157079633,0.156434465,0.210131556,0.0392699082,0.192074726,0.245486895,0.0439629421
0.176714587,0.17579628,0.235359599,0.0441786467,0.213588522,0.267079263,0.0494525351
0.196349541,0.195090322,0.260224734,0.0490873852,0.234321733,0.288003246,0.0549400949
0.215984495,0.214309153,0.284688622,0.0539961237,0.254239777,0.308258458,0.0604253983
0.235619449,0.233445364,0.30871354,0.0589048623,0.273322057,0.327847711,0.0659082232
0.255254403,0.252491577,0.332262444,0.0638136008,0.291562212,0.346776678,0.0713883481
0.274889357,0.27144045,0.355299024,0.0687223393,0.308968103,0.36505354,0.0768655528
0.294524311,0.290284677,0.377787758,0.0736310778,0.325561528,0.382688615,0.0823396181
0.314159265,0.309016994,0.399693972,0.0785398163,0.341377674,0.399693972,0.0878103262
0.333794219,0.32763018,0.420983886,0.0834485549,0.356464323,0.416083029,0.0932774602
0.353429174,0.346117057,0.441624673,0.0883572934,0.370880815,0.431870157,0.0987408051
0.373064128,0.3644705,0.461584507,0.0932660319,0.384696795,0.447070273,0.104200147
0.392699082,0.382683432,0.480832611,0.0981747704,0.39799077,0.46169844,0.109655273
0.412334036,0.400748833,0.499339306,0.103083509,0.410848496,0.47576947,0.115105974
0.43196899,0.418659738,0.517076057,0.107992247,0.423361233,0.489297545,0.12055204
0.451603944,0.436409241,0.534015513,0.112900986,0.435623893,0.502295849,0.125993263
0.471238898,0.4539905,0.550131556,0.117809725,0.447733121,0.514776217,0.13142944
0.490873852,0.471396737,0.565399336,0.122718463,0.45978535,0.526748814,0.136860365
0.510508806,0.488621241,0.579795312,0.127627202,0.471874852,0.538221831,0.142285839
0.53014376,0.505657373,0.593297285,0.13253594,0.48409184,0.549201222,0.147705661
0.549778714,0.522498565,0.605884436,0.137444679,0.496520643,0.55969046,0.153119636
0.569413668,0.539138323,0.617537358,0.142353417,0.50923799,0.569690341,0.158527567
0.589048623,0.555570233,0.628238082,0.147262156,0.522311449,0.579198818,0.163929263
0.608683577,0.57178796,0.637970108,0.152170894,0.535798029,0.588210872,0.169324533
0.628318531,0.587785252,0.646718431,0.157079633,0.549742992,0.596718431,0.17471319
0.647953485,0.603555942,0.654469561,0.161988371,0.564178879,0.604710324,0.180095049
0.667588439,0.619093949,0.661211546,0.16689711,0.579124788,0.612172282,0.185469928
0.687223393,0.634393284,0.666933991,0.171805848,0.594585895,0.619086974,0.190837647
0.706858347,0.649448048,0.671628072,0.176714587,0.610553252,0.625434095,0.196198028
0.726493301,0.664252438,0.675286551,0.181623325,0.627003841,0.631190488,0.201550898
0.746128255,0.678800746,0.677903787,0.186532064,0.643900905,0.636330306,0.206896086
0.765763209,0.693087363,0.679475745,0.191440802,0.661194536,0.640825222,0.212233423
0.785398163,0.707106781,0.68,0.196349541,0.67882251,0.644644661,0.217562744
0.805033117,0.720853597,0.679475745,0.201258279,0.696711359,0.64775608,0.222883887
0.824668072,0.734322509,0.677903787,0.206167018,0.71477766,0.650125275,0.228196693
0.844303026,0.747508327,0.675286551,0.211075756,0.732929507,0.651716714,0.233501006
0.86393798,0.760405966,0.671628072,0.215984495,0.751068151,0.6524939,0.238796674
0.883572934,0.773010453,0.666933991,0.220893233,0.769089768,0.652419757,0.244083547
0.903207888,0.785316931,0.661211546,0.225801972,0.786887324,0.65145703,0.24936148
0.922842842,0.797320654,0.654469561,0.23071071,0.804352505,0.649568704,0.25463033
0.942477796,0.809016994,0.646718431,0.235619449,0.821377674,0.646718431,0.259889959
0.96211275,0.820401444,0.637970108,0.240528188,0.837857813,0.642870965,0.265140231
0.981747704,0.831469612,0.628238082,0.245436926,0.853692422,0.637992598,0.270381014
1.00138266,0.842217234,0.617537358,0.250345665,0.868787331,0.632051592,0.275612182
1.02101761,0.852640164,0.605884436,0.255254403,0.883056403,0.625018608,0.280833608
1.04065257,0.862734386,0.593297285,0.260163142,0.896423075,0.616867122,0.286045173
1.06028752,0.872496007,0.579795312,0.26507188,0.908821734,0.607573823,0.29124676
1.07992247,0.881921264,0.565399336,0.269980619,0.920198878,0.597119001,0.296438257
1.09955743,0.891006524,0.550131556,0.274889357,0.930514058,0.585486895,0.301619553
1.11919238,0.899748284,0.534015513,0.279798096,0.939740574,0.572666036,0.306790544
1.13882734,0.908143174,0.517076057,0.284706834,0.947865912,0.558649537,0.311951129
1.15846229,0.916187957,0.499339306,0.289615573,0.954891921,0.54343537,0.317101211
1.17809725,0.923879533,0.480832611,0.294524311,0.960834714,0.527026588,0.322240697
1.1977322,0.931214935,0.461584507,0.29943305,0.96572431,0.509431524,0.327369498
1.21736715,0.938191336,0.441624673,0.304341788,0.969604013,0.490663937,0.332487528
1.23700211,0.944806046,0.420983886,0.309250527,0.972529541,0.470743122,0.337594708
1.25663706,0.951056516,0.399693972,0.314159265,0.974567926,0.449693972,0.342690961
1.27627202,0.956940336,0.377787758,0.319068004,0.975796205,0.427546995,0.347776214
1.29590697,0.962455236,0.355299024,0.323976742,0.976299919,0.404338288,0.352850399
1.31554192,0.967599092,0.332262444,0.328885481,0.976171458,0.380109461,0.357913454
1.33517688,0.97236992,0.30871354,0.333794219,0.975508284,0.354907516,0.362965317
1.35481183,0.976765881,0.284688622,0.338702958,0.974411049,0.328784685,0.368005934
1.37444679,0.98078528,0.260224734,0.343611696,0.972981668,0.301798215,0.373035255
1.39408174,0.984426568,0.235359599,0.348520435,0.971321361,0.274010121,0.378053232
1.41371669,0.987688341,0.210131556,0.353429174,0.969528721,0.245486895,0.383059824
1.43335165,0.99056934,0.184579506,0.358337912,0.967697822,0.21629917,0.388054992
1.4529866,0.993068457,0.158742847,0.363246651,0.965916427,0.186521359,0.393038704
1.47262156,0.995184727,0.132661419,0.368155389,0.964264309,0.156231256,0.398010931
1.49225651,0.996917334,0.106375436,0.373064128,0.962811727,0.125509608,0.402971648
1.51189146,0.99826561,0.0799254303,0.377972866,0.961618092,0.0944396641,0.407920834
1.53152642,0.999229036,0.0533521851,0.382881605,0.960730827,0.0631067012,0.412858476
1.55116137,0.99980724,0.0266966747,0.387790343,0.960184467,0.0315975317,0.41778456
1.57079633,1,8.32759823e-17,0.392699082,0.96,9.85840673e-17,0.422699082
1.59043128,0.99980724,-0.0266966747,0.39760782,0.960184467,-0.0315975317,0.427602037
1.61006623,0.999229036,-0.0533521851,0.402516559,0.960730827,-0.0631067012,0.43249343
1.62970119,0.99826561,-0.0799254303,0.407425297,0.961618092,-0.0944396641,0.437373266
1.64933614,0.996917334,-0.106375436,0.412334036,0.962811727,-0.125509608,0.442241556
1.6689711,0.995184727,-0.132661419,0.417242774,0.964264309,-0.156231256,0.447098316
1.68860605,0.993068457,-0.158742847,0.422151513,0.965916427,-0.186521359,0.451943567
1.70824101,0.99056934,-0.184579506,0.427060251,0.967697822,-0.21629917,0.456777332
1.72787596,0.987688341,-0.210131556,0.43196899,0.969528721,-0.245486895,0.46159964
1.74751091,0.984426568,-0.235359599,0.436877728,0.971321361,-0.274010121,0.466410525
1.76714587,0.98078528,-0.260224734,0.441786467,0.972981668,-0.301798215,0.471210025
1.78678082,0.976765881,-0.284688622,0.446695205,0.974411049,-0.328784685,0.475998182
1.80641578,0.97236992,-0.30871354,0.451603944,0.975508284,-0.354907516,0.480775042
1.82605073,0.967599092,-0.332262444,0.456512682,0.976171458,-0.380109461,0.485540655
1.84568568,0.962455236,-0.355299024,0.461421421,0.976299919,-0.404338288,0.490295078
1.86532064,0.956940336,-0.377787758,0.46633016,0.975796205,-0.427546995,0.49503837
1.88495559,0.951056516,-0.399693972,0.471238898,0.974567926,-0.449693972,0.499770594
1.90459055,0.944806046,-0.420983886,0.476147637,0.972529541,-0.470743122,0.504491818
1.9242255,0.938191336,-0.441624673,0.481056375,0.969604013,-0.490663937,0.509202115
1.94386045,0.931214935,-0.461584507,0.485965114,0.96572431,-0.509431524,0.513901562
1.96349541,0.923879533,-0.480832611,0.490873852,0.960834714,-0.527026588,0.518590238
1.98313036,0.916187957,-0.499339306,0.495782591,0.954891921,-0.54343537,0.523268229
2.00276532,0.908143174,-0.517076057,0.500691329,0.947865912,-0.558649537,0.527935624
2.02240027,0.899748284,-0.534015513,0.505600068,0.939740574,-0.572666036,0.532592516
2.04203522,0.891006524,-0.550131556,0.510508806,0.930514058,-0.585486895,0.537239002
2.06167018,0.881921264,-0.565399336,0.515417545,0.920198878,-0.597119001,0.541875183
2.08130513,0.872496007,-0.579795312,0.520326283,0.908821734,-0.607573823,0.546501163
2.10094009,0.862734386,-0.593297285,0.525235022,0.896423075,-0.616867122,0.551117053
2.12057504,0.852640164,-0.605884436,0.53014376,0.883056403,-0.625018608,0.555722965
2.14021,0.842217234,-0.617537358,0.535052499,0.868787331,-0.632051592,0.560319016
2.15984495,0.831469612,-0.628238082,0.539961237,0.853692422,-0.637992598,0.564905326
2.1794799,0.820401444,-0.637970108,0.544869976,0.837857813,-0.642870965,0.569482019
2.19911486,0.809016994,-0.646718431,0.549778714,0.821377674,-0.646718431,0.574049224
2.21874981,0.797320654,-0.654469561,0.554687453,0.804352505,-0.649568704,0.578607073
2.23838477,0.785316931,-0.661211546,0.559596191,0.786887324,-0.65145703,0.583155699
2.25801972,0.773010453,-0.666933991,0.56450493,0.769089768,-0.652419757,0.587695244
2.27765467,0.760405966,-0.671628072,0.569413668,0.751068151,-0.6524939,0.592225847
2.29728963,0.747508327,-0.675286551,0.574322407,0.732929507,-0.651716714,0.596747657
2.31692458,0.734322509,-0.677903787,0.579231146,0.71477766,-0.650125275,0.601260821
2.33655954,0.720853597,-0.679475745,0.584139884,0.696711359,-0.64775608,0.605765492
2.35619449,0.707106781,-0.68,0.589048623,0.67882251,-0.644644661,0.610261826
2.37582944,0.693087363,-0.679475745,0.593957361,0.661194536,-0.640825222,0.614749982
2.3954644,0.678800746,-0.677903787,0.5988661,0.643900905,-0.636330306,0.619230122
2.41509935,0.664252438,-0.675286551,0.603774838,0.627003841,-0.631190488,0.623702411
2.43473431,0.649448048,-0.671628072,0.608683577,0.610553252,-0.625434095,0.628167018
2.45436926,0.634393284,-0.666933991,0.613592315,0.594585895,-0.619086974,0.632624114
2.47400421,0.619093949,-0.661211546,0.618501054,0.579124788,-0.612172282,0.637073872
2.49363917,0.603555942,-0.654469561,0.623409792,0.564178879,-0.604710324,0.64151647
2.51327412,0.587785252,-0.646718431,0.628318531,0.549742992,-0.596718431,0.645952088
2.53290908,0.57178796,-0.637970108,0.633227269,0.535798029,-0.588210872,0.650380908
2.55254403,0.555570233,-0.628238082,0.638136008,0.522311449,-0.579198818,0.654803115
2.57217899,0.539138323,-0.617537358,0.643044746,0.50923799,-0.569690341,0.659218896
2.59181394,0.522498565,-0.605884436,0.647953485,0.496520643,-0.55969046,0.663628442
2.61144889,0.505657373,-0.593297285,0.652862223,0.48409184,-0.549201222,0.668031945
2.63108385,0.488621241,-0.579795312,0.657770962,0.471874852,-0.538221831,0.672429599
2.6507188,0.471396737,-0.565399336,0.6626797,0.45978535,-0.526748814,0.676821602
2.67035376,0.4539905,-0.550131556,0.667588439,0.447733121,-0.514776217,0.681208154
2.68998871,0.436409241,-0.534015513,0.672497177,0.435623893,-0.502295849,0.685589455
2.70962366,0.418659738,-0.517076057,0.677405916,0.423361233,-0.489297545,0.689965708
2.72925862,0.400748833,-0.499339306,0.682314654,0.410848496,-0.47576947,0.694337119
2.74889357,0.382683432,-0.480832611,0.687223393,0.39799077,-0.46169844,0.698703896
2.76852853,0.3644705,-0.461584507,0.692132131,0.384696795,-0.447070273,0.703066246
2.78816348,0.346117057,-0.441624673,0.69704087,0.370880815,-0.431870157,0.707424382
2.80779843,0.32763018,-0.420983886,0.701949609,0.356464323,-0.416083029,0.711778514
2.82743339,0.309016994,-0.399693972,0.706858347,0.341377674,-0.399693972,0.716128857
2.84706834,0.290284677,-0.377787758,0.711767086,0.325561528,-0.382688615,0.720475626
2.8667033,0.27144045,-0.355299024,0.716675824,0.308968103,-0.36505354,0.724819038
2.88633825,0.252491577,-0.332262444,0.721584563,0.291562212,-0.346776678,0.72915931
2.9059732,0.233445364,-0.30871354,0.726493301,0.273322057,-0.327847711,0.733496662
2.92560816,0.214309153,-0.284688622,0.73140204,0.254239777,-0.308258458,0.737831314
2.94524311,0.195090322,-0.260224734,0.736310778,0.234321733,-0.288003246,0.742163488
2.96487807,0.17579628,-0.235359599,0.741219517,0.213588522,-0.267079263,0.746493405
2.98451302,0.156434465,-0.210131556,0.746128255,0.192074726,-0.245486895,0.750821289
3.00414797,0.137012342,-0.184579506,0.751036994,0.169828399,-0.223230029,0.755147364
3.02378293,0.117537397,-0.158742847,0.755945732,0.146910298,-0.200316328,0.759471854
3.04341788,0.0980171403,-0.132661419,0.760854471,0.123392872,-0.176757482,0.763794985
3.06305284,0.0784590957,-0.106375436,0.765763209,0.0993590383,-0.152569413,0.768116982
3.08268779,0.0588708037,-0.0799254303,0.770671948,0.074900757,-0.127772447,0.772438072
3.10232275,0.0392598158,-0.0533521851,0.775580686,0.0501174338,-0.102391449,0.776758481
3.1219577,0.0196336925,-0.0266966747,0.780489425,0.0251141861,-0.076455911,0.781078436
3.14159265,1.2246468e-16,-1.66551965e-16,0.785398163,1.5675479e-16,-0.05,0.785398163
3.16122761,-0.0196336925,0.0266966747,0.790306902,-0.0251141861,-0.0230625616,0.789717891
3.18086256,-0.0392598158,0.0533521851,0.79521564,-0.0501174338,0.00431292107,0.794037846
3.20049752,-0.0588708037,0.0799254303,0.800124379,-0.074900757,0.0320784135,0.798358255
3.22013247,-0.0784590957,0.106375436,0.805033117,-0.0993590383,0.0601814596,0.802679345
3.23976742,-0.0980171403,0.132661419,0.809941856,-0.123392872,0.0885653558,0.807001342
3.25940238,-0.117537397,0.158742847,0.814850595,-0.146910298,0.117169367,0.811324473
3.27903733,-0.137012342,0.184579506,0.819759333,-0.169828399,0.145928983,0.815648963
3.29867229,-0.156434465,0.210131556,0.824668072,-0.192074726,0.174776217,0.819975038
3.31830724,-0.17579628,0.235359599,0.82957681,-0.213588522,0.203639935,0.824302922
3.33794219,-0.195090322,0.260224734,0.834485549,-0.234321733,0.232446222,0.828632839
3.35757715,-0.214309153,0.284688622,0.839394287,-0.254239777,0.261118785,0.832965013
3.3772121,-0.233445364,0.30871354,0.844303026,-0.273322057,0.289579368,0.837299665
3.39684706,-0.252491577,0.332262444,0.849211764,-0.291562212,0.31774821,0.841637017
3.41648201,-0.27144045,0.355299024,0.854120503,-0.308968103,0.345544508,0.845977289
3.43611696,-0.290284677,0.377787758,0.859029241,-0.325561528,0.372886901,0.850320701
3.45575192,-0.309016994,0.399693972,0.86393798,-0.341377674,0.399693972,0.85466747
3.47538687,-0.32763018,0.420983886,0.868846718,-0.356464323,0.425884743,0.859017813
3.49502183,-0.346117057,0.441624673,0.873755457,-0.370880815,0.451379189,0.863371945
3.51465678,-0.3644705,0.461584507,0.878664195,-0.384696795,0.476098741,0.86773008
3.53429174,-0.382683432,0.480832611,0.883572934,-0.39799077,0.499966783,0.872092431
3.55392669,-0.400748833,0.499339306,0.888481672,-0.410848496,0.522909143,0.876459207
3.57356164,-0.418659738,0.517076057,0.893390411,-0.423361233,0.544854568,0.880830619
3.5931966,-0.436409241,0.534015513,0.898299149,-0.435623893,0.565735177,0.885206872
3.61283155,-0.4539905,0.550131556,0.903207888,-0.447733121,0.585486895,0.889588173
3.63246651,-0.471396737,0.565399336,0.908116626,-0.45978535,0.604049859,0.893974724
3.65210146,-0.488621241,0.579795312,0.913025365,-0.471874852,0.621368792,0.898366728
3.67173641,-0.505657373,0.593297285,0.917934103,-0.48409184,0.637393348,0.902764382
3.69137137,-0.522498565,0.605884436,0.922842842,-0.496520643,0.652078413,0.907167885
3.71100632,-0.539138323,0.617537358,0.927751581,-0.50923799,0.665384375,0.911577431
3.73064128,-0.555570233,0.628238082,0.932660319,-0.522311449,0.677277346,0.915993212
3.75027623,-0.57178796,0.637970108,0.937569058,-0.535798029,0.687729345,0.920415419
3.76991118,-0.587785252,0.646718431,0.942477796,-0.549742992,0.696718431,0.924844239
3.78954614,-0.603555942,0.654469561,0.947386535,-0.564178879,0.704228797,0.929279856
3.80918109,-0.619093949,0.661211546,0.952295273,-0.579124788,0.71025081,0.933722455
3.82881605,-0.634393284,0.666933991,0.957204012,-0.594585895,0.714781007,0.938172213
3.848451,-0.649448048,0.671628072,0.96211275,-0.610553252,0.717822048,0.942629309
3.86808595,-0.664252438,0.675286551,0.967021489,-0.627003841,0.719382614,0.947093916
3.88772091,-0.678800746,0.677903787,0.971930227,-0.643900905,0.719477268,0.951566205
3.90735586,-0.693087363,0.679475745,0.976838966,-0.661194536,0.718126267,0.956046345
3.92699082,-0.707106781,0.68,0.981747704,-0.67882251,0.715355339,0.960534501
3.94662577,-0.720853597,0.679475745,0.986656443,-0.696711359,0.711195409,0.965030835
3.96626073,-0.734322509,0.677903787,0.991565181,-0.71477766,0.705682299,0.969535506
3.98589568,-0.747508327,0.675286551,0.99647392,-0.732929507,0.698856388,0.97404867
4.00553063,-0.760405966,0.671628072,1.00138266,-0.751068151,0.690762243,0.978570479
4.02516559,-0.773010453,0.666933991,1.0062914,-0.769089768,0.681448225,0.983101083
4.04480054,-0.785316931,0.661211546,1.01120014,-0.786887324,0.670966062,0.987640627
4.0644355,-0.797320654,0.654469561,1.01610887,-0.804352505,0.659370418,0.992189254
4.08407045,-0.809016994,0.646718431,1.02101761,-0.821377674,0.646718431,0.996747103
4.1037054,-0.820401444,0.637970108,1.02592635,-0.837857813,0.633069251,1.00131431
4.12334036,-0.831469612,0.628238082,1.03083509,-0.853692422,0.618483566,1.005891
4.14297531,-0.842217234,0.617537358,1.03574383,-0.868787331,0.603023124,1.01047731
4.16261027,-0.852640164,0.605884436,1.04065257,-0.883056403,0.586750265,1.01507336
4.18224522,-0.862734386,0.593297285,1.04556131,-0.896423075,0.569727448,1.01967927
4.20188017,-0.872496007,0.579795312,1.05047004,-0.908821734,0.5520168,1.02429516
4.22151513,-0.881921264,0.565399336,1.05537878,-0.920198878,0.533679672,1.02892114
4.24115008,-0.891006524,0.550131556,1.06028752,-0.930514058,0.514776217,1.03355732
4.26078504,-0.899748284,0.534015513,1.06519626,-0.939740574,0.49536499,1.03820381
4.28041999,-0.908143174,0.517076057,1.070105,-0.947865912,0.475502576,1.0428607
4.30005494,-0.916187957,0.499339306,1.07501374,-0.954891921,0.455243243,1.0475281
4.3196899,-0.923879533,0.480832611,1.07992247,-0.960834714,0.434638635,1.05220609
4.33932485,-0.931214935,0.461584507,1.08483121,-0.96572431,0.41373749,1.05689477
4.35895981,-0.938191336,0.441624673,1.08973995,-0.969604013,0.392585409,1.06159421
4.37859476,-0.944806046,0.420983886,1.09464869,-0.972529541,0.371224649,1.06630451
4.39822972,-0.951056516,0.399693972,1.09955743,-0.974567926,0.349693972,1.07102573
4.41786467,-0.956940336,0.377787758,1.10446617,-0.975796205,0.328028522,1.07575796
4.43749962,-0.962455236,0.355299024,1.10937491,-0.976299919,0.30625976,1.08050125
4.45713458,-0.967599092,0.332262444,1.11428364,-0.976171458,0.284415427,1.08525567
4.47676953,-0.97236992,0.30871354,1.11919238,-0.975508284,0.262519563,1.09002129
4.49640449,-0.976765881,0.284688622,1.12410112,-0.974411049,0.240592558,1.09479814
4.51603944,-0.98078528,0.260224734,1.12900986,-0.972981668,0.218651253,1.0995863
4.53567439,-0.984426568,0.235359599,1.1339186,-0.971321361,0.196709076,1.1043858
4.55530935,-0.987688341,0.210131556,1.13882734,-0.969528721,0.174776217,1.10919669
4.5749443,-0.99056934,0.184579506,1.14373608,-0.967697822,0.152859842,1.114019
4.59457926,-0.993068457,0.158742847,1.14864481,-0.965916427,0.130964336,1.11885276
4.61421421,-0.995184727,0.132661419,1.15355355,-0.964264309,0.109091582,1.12369801
4.63384916,-0.996917334,0.106375436,1.15846229,-0.962811727,0.0872412646,1.12855477
4.65348412,-0.99826561,0.0799254303,1.16337103,-0.961618092,0.0654111964,1.13342306
4.67311907,-0.999229036,0.0533521851,1.16827977,-0.960730827,0.043597669,1.1383029
4.69275403,-0.99980724,0.0266966747,1.17318851,-0.960184467,0.0217958177,1.14319429
4.71238898,-1,2.49827947e-16,1.17809725,-0.96,1.1508585e-16,1.14809725
4.73202393,-0.99980724,-0.0266966747,1.18300598,-0.960184467,-0.0217958177,1.15301177
4.75165889,-0.999229036,-0.0533521851,1.18791472,-0.960730827,-0.043597669,1.15793785
4.77129384,-0.99826561,-0.0799254303,1.19282346,-0.961618092,-0.0654111964,1.16287549
4.7909288,-0.996917334,-0.106375436,1.1977322,-0.962811727,-0.0872412646,1.16782468
4.81056375,-0.995184727,-0.132661419,1.20264094,-0.964264309,-0.109091582,1.1727854
4.8301987,-0.993068457,-0.158742847,1.20754968,-0.965916427,-0.130964336,1.17775762
4.84983366,-0.99056934,-0.184579506,1.21245841,-0.967697822,-0.152859842,1.18274133
4.86946861,-0.987688341,-0.210131556,1.21736715,-0.969528721,-0.174776217,1.1877365
4.88910357,-0.984426568,-0.235359599,1.22227589,-0.971321361,-0.196709076,1.19274309
4.90873852,-0.98078528,-0.260224734,1.22718463,-0.972981668,-0.218651253,1.19776107
4.92837348,-0.976765881,-0.284688622,1.23209337,-0.974411049,-0.240592558,1.20279039
4.94800843,-0.97236992,-0.30871354,1.23700211,-0.975508284,-0.262519563,1.20783101
4.96764338,-0.967599092,-0.332262444,1.24191085,-0.976171458,-0.284415427,1.21288287
4.98727834,-0.962455236,-0.355299024,1.24681958,-0.976299919,-0.30625976,1.21794593
5.00691329,-0.956940336,-0.377787758,1.25172832,-0.975796205,-0.328028522,1.22302011
5.02654825,-0.951056516,-0.399693972,1.25663706,-0.974567926,-0.349693972,1.22810537
5.0461832,-0.944806046,-0.420983886,1.2615458,-0.972529541,-0.371224649,1.23320162
5.06581815,-0.938191336,-0.441624673,1.26645454,-0.969604013,-0.392585409,1.2383088
5.08545311,-0.931214935,-0.461584507,1.27136328,-0.96572431,-0.41373749,1.24342683
5.10508806,-0.923879533,-0.480832611,1.27627202,-0.960834714,-0.434638635,1.24855563
5.12472302,-0.916187957,-0.499339306,1.28118075,-0.954891921,-0.455243243,1.25369512
5.14435797,-0.908143174,-0.517076057,1.28608949,-0.947865912,-0.475502576,1.2588452
5.16399292,-0.899748284,-0.534015513,1.29099823,-0.939740574,-0.49536499,1.26400578
5.18362788,-0.891006524,-0.550131556,1.29590697,-0.930514058,-0.514776217,1.26917677
5.20326283,-0.881921264,-0.565399336,1.30081571,-0.920198878,-0.533679672,1.27435807
5.22289779,-0.872496007,-0.579795312,1.30572445,-0.908821734,-0.5520168,1.27954957
5.24253274,-0.862734386,-0.593297285,1.31063319,-0.896423075,-0.569727448,1.28475115
5.26216769,-0.852640164,-0.605884436,1.31554192,-0.883056403,-0.586750265,1.28996272
5.28180265,-0.842217234,-0.617537358,1.32045066,-0.868787331,-0.603023124,1.29518415
5.3014376,-0.831469612,-0.628238082,1.3253594,-0.853692422,-0.618483566,1.30041531
5.32107256,-0.820401444,-0.637970108,1.33026814,-0.837857813,-0.633069251,1.3056561
5.34070751,-0.809016994,-0.646718431,1.33517688,-0.821377674,-0.646718431,1.31090637
5.36034247,-0.797320654,-0.654469561,1.34008562,-0.804352505,-0.659370418,1.316166
5.37997742,-0.785316931,-0.661211546,1.34499435,-0.786887324,-0.670966062,1.32143485
5.39961237,-0.773010453,-0.666933991,1.34990309,-0.769089768,-0.681448225,1.32671278
5.41924733,-0.760405966,-0.671628072,1.35481183,-0.751068151,-0.690762243,1.33199965
5.43888228,-0.747508327,-0.675286551,1.35972057,-0.732929507,-0.698856388,1.33729532
5.45851724,-0.734322509,-0.677903787,1.36462931,-0.71477766,-0.705682299,1.34259963
5.47815219,-0.720853597,-0.679475745,1.36953805,-0.696711359,-0.711195409,1.34791244
5.49778714,-0.707106781,-0.68,1.37444679,-0.67882251,-0.715355339,1.35323358
5.5174221,-0.693087363,-0.679475745,1.37935552,-0.661194536,-0.718126267,1.3585629
5.53705705,-0.678800746,-0.677903787,1.38426426,-0.643900905,-0.719477268,1.36390024
5.55669201,-0.664252438,-0.675286551,1.389173,-0.627003841,-0.719382614,1.36924543
5.57632696,-0.649448048,-0.671628072,1.39408174,-0.610553252,-0.717822048,1.3745983
5.59596191,-0.634393284,-0.666933991,1.39899048,-0.594585895,-0.714781007,1.37995868
5.61559687,-0.619093949,-0.661211546,1.40389922,-0.579124788,-0.71025081,1.3853264
5.63523182,-0.603555942,-0.654469561,1.40880796,-0.564178879,-0.704228797,1.39070128
5.65486678,-0.587785252,-0.646718431,1.41371669,-0.549742992,-0.696718431,1.39608314
5.67450173,-0.57178796,-0.637970108,1.41862543,-0.535798029,-0.687729345,1.40147179
5.69413668,-0.555570233,-0.628238082,1.42353417,-0.522311449,-0.677277346,1.40686706
5.71377164,-0.539138323,-0.617537358,1.42844291,-0.50923799,-0.665384375,1.41226876
5.73340659,-0.522498565,-0.605884436,1.43335165,-0.496520643,-0.652078413,1.41767669
5.75304155,-0.505657373,-0.593297285,1.43826039,-0.48409184,-0.637393348,1.42309067
5.7726765,-0.488621241,-0.579795312,1.44316913,-0.471874852,-0.621368792,1.42851049
5.79231146,-0.471396737,-0.565399336,1.44807786,-0.45978535,-0.604049859,1.43393596
5.81194641,-0.4539905,-0.550131556,1.4529866,-0.447733121,-0.585486895,1.43936689
5.83158136,-0.436409241,-0.534015513,1.45789534,-0.435623893,-0.565735177,1.44480306
5.85121632,-0.418659738,-0.517076057,1.46280408,-0.423361233,-0.544854568,1.45024429
5.87085127,-0.400748833,-0.499339306,1.46771282,-0.410848496,-0.522909143,1.45569035
5.89048623,-0.382683432,-0.480832611,1.47262156,-0.39799077,-0.499966783,1.46114105
5.91012118,-0.3644705,-0.461584507,1.47753029,-0.384696795,-0.476098741,1.46659618
5.92975613,-0.346117057,-0.441624673,1.48243903,-0.370880815,-0.451379189,1.47205552
5.94939109,-0.32763018,-0.420983886,1.48734777,-0.356464323,-0.425884743,1.47751887
5.96902604,-0.309016994,-0.399693972,1.49225651,-0.341377674,-0.399693972,1.482986
5.988661,-0.290284677,-0.377787758,1.49716525,-0.325561528,-0.372886901,1.48845671
6.00829595,-0.27144045,-0.355299024,1.50207399,-0.308968103,-0.345544508,1.49393077
6.0279309,-0.252491577,-0.332262444,1.50698273,-0.291562212,-0.31774821,1.49940798
6.04756586,-0.233445364,-0.30871354,1.51189146,-0.273322057,-0.289579368,1.5048881
6.06720081,-0.214309153,-0.284688622,1.5168002,-0.254239777,-0.261118785,1.51037093
6.08683577,-0.195090322,-0.260224734,1.52170894,-0.234321733,-0.232446222,1.51585623
6.10647072,-0.17579628,-0.235359599,1.52661768,-0.213588522,-0.203639935,1.52134379
6.12610567,-0.156434465,-0.210131556,1.53152642,-0.192074726,-0.174776217,1.52683338
6.14574063,-0.137012342,-0.184579506,1.53643516,-0.169828399,-0.145928983,1.53232479
6.16537558,-0.117537397,-0.158742847,1.5413439,-0.146910298,-0.117169367,1.53781777
6.18501054,-0.0980171403,-0.132661419,1.54625263,-0.123392872,-0.0885653558,1.54331212
6.20464549,-0.0784590957,-0.106375436,1.55116137,-0.0993590383,-0.0601814596,1.5488076
6.22428044,-0.0588708037,-0.0799254303,1.55607011,-0.074900757,-0.0320784135,1.55430399
6.2439154,-0.0392598158,-0.0533521851,1.56097885,-0.0501174338,-0.00431292107,1.55980106
6.26355035,-0.0196336925,-0.0266966747,1.56588759,-0.0251141861,0.0230625616,1.56529858
6.28318531,-2.4492936e-16,-3.33103929e-16,1.57079633,-3.13509581e-16,0.05,1.57079633
""",
"""Time,X,Y,Z,Xobs,Yobs,Zobs
0,0,0.174814775,0,0,0.224814775,0
0.0196349541,0.0392598158,0.213198243,0.00490873852,0.0447403094,0.26295748,0.0054977493
0.0392699082,0.0784590957,0.250842174,0.00981747704,0.0893167137,0.299881438,0.0109952715
0.0589048623,0.117537397,0.287615988,0.0147262156,0.133567351,0.335463005,0.0164923397
0.0785398163,0.156434465,0.323392126,0.0196349541,0.177334408,0.369586103,0.021988727
0.0981747704,0.195090322,0.358046488,0.0245436926,0.220466053,0.402142551,0.0274842068
0.117809725,0.233445364,0.391458865,0.0294524311,0.262818264,0.433032346,0.0329785531
0.137444679,0.27144045,0.423513358,0.0343611696,0.304256508,0.462163881,0.0384715399
0.157079633,0.309016994,0.454098776,0.0392699082,0.344657255,0.489454115,0.0439629421
0.176714587,0.346117057,0.483109026,0.0441786467,0.383909299,0.51482869,0.0494525351
0.196349541,0.382683432,0.510443477,0.0490873852,0.421914844,0.538221989,0.0549400949
0.215984495,0.418659738,0.536007312,0.0539961237,0.458590362,0.559577149,0.0604253983
0.235619449,0.4539905,0.559711856,0.0589048623,0.493867193,0.578846028,0.0659082232
0.255254403,0.488621241,0.581474883,0.0638136008,0.527691877,0.595989117,0.0713883481
0.274889357,0.522498565,0.601220901,0.0687223393,0.560026218,0.610975417,0.0768655528
0.294524311,0.555570233,0.618881417,0.0736310778,0.590847084,0.623782274,0.0823396181
0.314159265,0.587785252,0.634395169,0.0785398163,0.620145932,0.634395169,0.0878103262
0.333794219,0.619093949,0.647708345,0.0834485549,0.647928093,0.642807488,0.0932774602
0.353429174,0.649448048,0.658774763,0.0883572934,0.674211806,0.649020247,0.0987408051
0.373064128,0.678800746,0.667556036,0.0932660319,0.69902704,0.653041802,0.104200147
0.392699082,0.707106781,0.674021705,0.0981747704,0.722414118,0.654887533,0.109655273
0.412334036,0.734322509,0.678149341,0.103083509,0.744422173,0.654579504,0.115105974
0.43196899,0.760405966,0.679924626,0.107992247,0.765107461,0.652146114,0.12055204
0.451603944,0.785316931,0.679341402,0.112900986,0.784531583,0.647621738,0.125993263
0.471238898,0.809016994,0.676401693,0.117809725,0.802759616,0.641046354,0.13142944
0.490873852,0.831469612,0.671115696,0.122718463,0.819858225,0.632465173,0.136860365
0.510508806,0.852640164,0.663501746,0.127627202,0.835893775,0.621928265,0.142285839
0.53014376,0.872496007,0.653586255,0.13253594,0.850930474,0.609490191,0.147705661
0.549778714,0.891006524,0.641403617,0.137444679,0.865028602,0.59520964,0.153119636
0.569413668,0.908143174,0.626996091,0.142353417,0.878242841,0.579149074,0.158527567
0.589048623,0.923879533,0.610413654,0.147262156,0.890620748,0.56137439,0.163929263
0.608683577,0.938191336,0.591713826,0.152170894,0.902201405,0.54195459,0.169324533
0.628318531,0.951056516,0.570961474,0.157079633,0.913014256,0.520961474,0.17471319
0.647953485,0.962455236,0.548228582,0.161988371,0.923078174,0.498469346,0.180095049
0.667588439,0.97236992,0.523594006,0.16689711,0.932400759,0.474554742,0.185469928
0.687223393,0.98078528,0.497143198,0.171805848,0.940977891,0.449296181,0.190837647
0.706858347,0.987688341,0.468967909,0.176714587,0.948793544,0.422773933,0.196198028
0.726493301,0.993068457,0.439165875,0.181623325,0.95581986,0.395069811,0.201550898
0.746128255,0.996917334,0.40784047,0.186532064,0.962017493,0.36626699,0.206896086
0.765763209,0.999229036,0.375100357,0.191440802,0.96733621,0.336449835,0.212233423
0.785398163,1,0.341059104,0.196349541,0.971715729,0.305703765,0.217562744
0.805033117,0.999229036,0.305834791,0.201258279,0.975086799,0.274115127,0.222883887
0.824668072,0.996917334,0.269549605,0.206167018,0.977372484,0.241771093,0.228196693
0.844303026,0.993068457,0.232329411,0.211075756,0.978489637,0.208759574,0.233501006
0.86393798,0.987688341,0.194303317,0.215984495,0.978350526,0.175169146,0.238796674
0.883572934,0.98078528,0.155603228,0.220893233,0.976864595,0.141088994,0.244083547
0.903207888,0.97236992,0.116363386,0.225801972,0.973940313,0.10660887,0.24936148
0.922842842,0.962455236,0.0767199046,0.23071071,0.969487088,0.0718190475,0.25463033
0.942477796,0.951056516,0.0368102988,0.235619449,0.963417196,0.0368102988,0.259889959
0.96211275,0.938191336,-0.00322699378,0.240528188,0.955647706,0.00167386324,0.265140231
0.981747704,0.923879533,-0.0432530926,0.245436926,0.946102342,-0.0334985765,0.270381014
1.00138266,0.908143174,-0.083129156,0.250345665,0.934713271,-0.0686149222,0.275612182
1.02101761,0.891006524,-0.122716863,0.255254403,0.921422763,-0.103582691,0.280833608
1.04065257,0.872496007,-0.161878892,0.260163142,0.906184696,-0.138309055,0.286045173
1.06028752,0.852640164,-0.200479398,0.26507188,0.888965891,-0.172700887,0.29124676
1.07992247,0.831469612,-0.238384486,0.269980619,0.869747226,-0.206664822,0.296438257
1.09955743,0.809016994,-0.275462671,0.274889357,0.848524528,-0.240107332,0.301619553
1.11919238,0.785316931,-0.311585336,0.279798096,0.825309221,-0.272934813,0.306790544
1.13882734,0.760405966,-0.346627181,0.284706834,0.800128704,-0.3050537,0.311951129
1.15846229,0.734322509,-0.380466652,0.289615573,0.773026473,-0.336370588,0.317101211
1.17809725,0.707106781,-0.412986368,0.294524311,0.744061962,-0.366792391,0.322240697
1.1977322,0.678800746,-0.444073525,0.29943305,0.713310121,-0.396226509,0.327369498
1.21736715,0.649448048,-0.47362029,0.304341788,0.680860726,-0.424581026,0.332487528
1.23700211,0.619093949,-0.501524169,0.309250527,0.646817444,-0.451764933,0.337594708
1.25663706,0.587785252,-0.527688373,0.314159265,0.611296662,-0.477688373,0.342690961
1.27627202,0.555570233,-0.552022141,0.319068004,0.574426102,-0.502262905,0.347776214
1.29590697,0.522498565,-0.574441066,0.323976742,0.536343247,-0.525401802,0.352850399
1.31554192,0.488621241,-0.594867382,0.328885481,0.497193608,-0.547020365,0.357913454
1.33517688,0.4539905,-0.613230234,0.333794219,0.457128864,-0.567036257,0.362965317
1.35481183,0.418659738,-0.629465925,0.338702958,0.416304905,-0.585369862,0.368005934
1.37444679,0.382683432,-0.643518138,0.343611696,0.374879819,-0.601944657,0.373035255
1.39408174,0.346117057,-0.655338128,0.348520435,0.33301185,-0.616687605,0.378053232
1.41371669,0.309016994,-0.664884894,0.353429174,0.290857374,-0.629529555,0.383059824
1.43335165,0.27144045,-0.672125322,0.358337912,0.248568931,-0.640405658,0.388054992
1.4529866,0.233445364,-0.677034295,0.363246651,0.206293334,-0.649255783,0.393038704
1.47262156,0.195090322,-0.679594785,0.368155389,0.164169904,-0.656024948,0.398010931
1.49225651,0.156434465,-0.67979791,0.373064128,0.122328858,-0.660663739,0.402971648
1.51189146,0.117537397,-0.677642967,0.377972866,0.0808898792,-0.663128733,0.407920834
1.53152642,0.0784590957,-0.673137429,0.382881605,0.0399608863,-0.663382913,0.412858476
1.55116137,0.0392598158,-0.666296926,0.387790343,-0.000362957859,-0.661396069,0.41778456
1.57079633,1.2246468e-16,-0.657145185,0.392699082,-0.04,-0.657145185,0.422699082
1.59043128,-0.0392598158,-0.645713953,0.39760782,-0.0788825894,-0.65061481,0.427602037
1.61006623,-0.0784590957,-0.632042881,0.402516559,-0.116957305,-0.641797397,0.43249343
1.62970119,-0.117537397,-0.616179392,0.407425297,-0.154184916,-0.630693626,0.437373266
1.64933614,-0.156434465,-0.598178513,0.412334036,-0.190540072,-0.617312684,0.442241556
1.6689711,-0.195090322,-0.578102683,0.417242774,-0.22601074,-0.60167252,0.447098316
1.68860605,-0.233445364,-0.556021544,0.422151513,-0.260597394,-0.583800055,0.451943567
1.70824101,-0.27144045,-0.532011687,0.427060251,-0.294311968,-0.563731352,0.456777332
1.72787596,-0.309016994,-0.5061564,0.43196899,-0.327176614,-0.541511739,0.46159964
1.74751091,-0.346117057,-0.478545368,0.436877728,-0.359222264,-0.51719589,0.466410525
1.76714587,-0.382683432,-0.449274367,0.441786467,-0.390487045,-0.490847847,0.471210025
1.78678082,-0.418659738,-0.418444932,0.446695205,-0.42101457,-0.462540995,0.475998182
1.80641578,-0.4539905,-0.386164004,0.451603944,-0.450852136,-0.432357981,0.480775042
1.82605073,-0.488621241,-0.352543559,0.456512682,-0.480048875,-0.400390576,0.485540655
1.84568568,-0.522498565,-0.317700217,0.461421421,-0.508653882,-0.366739481,0.490295078
1.86532064,-0.555570233,-0.281754843,0.46633016,-0.536714364,-0.33151408,0.49503837
1.88495559,-0.587785252,-0.244832124,0.471238898,-0.564273842,-0.294832124,0.499770594
1.90459055,-0.619093949,-0.207060137,0.476147637,-0.591370455,-0.256819373,0.504491818
1.9242255,-0.649448048,-0.168569903,0.481056375,-0.618035371,-0.217609167,0.509202115
1.94386045,-0.678800746,-0.129494937,0.485965114,-0.64429137,-0.177341954,0.513901562
1.96349541,-0.707106781,-0.0899707821,0.490873852,-0.6701516,-0.136164759,0.518590238
1.98313036,-0.734322509,-0.0501345383,0.495782591,-0.695618546,-0.0942306015,0.523268229
2.00276532,-0.760405966,-0.0101243888,0.500691329,-0.720683227,-0.0516978694,0.527935624
2.02240027,-0.785316931,0.02992088,0.505600068,-0.745324641,-0.00872964268,0.532592516
2.04203522,-0.809016994,0.0698623598,0.510508806,-0.769509461,0.0345070208,0.537239002
2.06167018,-0.831469612,0.109561503,0.515417545,-0.793191999,0.0778418383,0.541875183
2.08130513,-0.852640164,0.148880601,0.520326283,-0.816314437,0.121102089,0.546501163
2.10094009,-0.872496007,0.187683265,0.525235022,-0.838807318,0.164113428,0.551117053
2.12057504,-0.891006524,0.225834897,0.53014376,-0.860590286,0.206700725,0.555722965
2.14021,-0.908143174,0.263203157,0.535052499,-0.881573076,0.248688923,0.560319016
2.15984495,-0.923879533,0.299658424,0.539961237,-0.901656723,0.289903908,0.564905326
2.1794799,-0.938191336,0.335074242,0.544869976,-0.920734966,0.330173385,0.569482019
2.19911486,-0.951056516,0.369327761,0.549778714,-0.938695837,0.369327761,0.574049224
2.21874981,-0.962455236,0.402300164,0.554687453,-0.955423385,0.407201021,0.578607073
2.23838477,-0.97236992,0.433877076,0.559596191,-0.970799528,0.443631592,0.583155699
2.25801972,-0.98078528,0.463948964,0.56450493,-0.984705966,0.478463197,0.587695244
2.27765467,-0.987688341,0.492411515,0.569413668,-0.997026155,0.511545686,0.592225847
2.29728963,-0.993068457,0.519165999,0.574322407,-1.00764728,0.542735836,0.596747657
2.31692458,-0.996917334,0.544119611,0.579231146,-1.01646218,0.571898122,0.601260821
2.33655954,-0.999229036,0.567185791,0.584139884,-1.02337127,0.598905456,0.605765492
2.35619449,-1,0.58828453,0.589048623,-1.02828427,0.623639869,0.610261826
2.37582944,-0.999229036,0.607342639,0.593957361,-1.03112186,0.645993161,0.614749982
2.3954644,-0.996917334,0.62429401,0.5988661,-1.03181717,0.66586749,0.619230122
2.41509935,-0.993068457,0.639079842,0.603774838,-1.03031705,0.683175905,0.623702411
2.43473431,-0.987688341,0.651648848,0.608683577,-1.02658314,0.697842824,0.628167018
2.45436926,-0.98078528,0.661957427,0.613592315,-1.02059267,0.709804444,0.632624114
2.47400421,-0.97236992,0.669969822,0.618501054,-1.01233908,0.719009086,0.637073872
2.49363917,-0.962455236,0.675658239,0.623409792,-1.0018323,0.725417476,0.64151647
2.51327412,-0.951056516,0.679002947,0.628318531,-0.989098777,0.729002947,0.645952088
2.53290908,-0.938191336,0.679992343,0.633227269,-0.974181267,0.729751579,0.650380908
2.55254403,-0.923879533,0.678622995,0.638136008,-0.957138317,0.727662259,0.654803115
2.57217899,-0.908143174,0.674899654,0.643044746,-0.938043507,0.722746671,0.659218896
2.59181394,-0.891006524,0.668835235,0.647953485,-0.916984446,0.715029212,0.663628442
2.61144889,-0.872496007,0.660450774,0.652862223,-0.89406154,0.704546837,0.668031945
2.63108385,-0.852640164,0.649775354,0.657770962,-0.869386554,0.691348835,0.672429599
2.6507188,-0.831469612,0.636846007,0.6626797,-0.843080999,0.67549653,0.676821602
2.67035376,-0.809016994,0.621707582,0.667588439,-0.815274373,0.657062921,0.681208154
2.68998871,-0.785316931,0.604412589,0.672497177,-0.786102279,0.636132254,0.685589455
2.70962366,-0.760405966,0.585021023,0.677405916,-0.75570447,0.612799535,0.689965708
2.72925862,-0.734322509,0.563600148,0.682314654,-0.724222846,0.587169985,0.694337119
2.74889357,-0.707106781,0.540224268,0.687223393,-0.691799444,0.55935844,0.698703896
2.76852853,-0.678800746,0.514974469,0.692132131,-0.658574451,0.529488703,0.703066246
2.78816348,-0.649448048,0.487938338,0.69704087,-0.62468429,0.497692854,0.707424382
2.80779843,-0.619093949,0.459209655,0.701949609,-0.590259805,0.464110512,0.711778514
2.82743339,-0.587785252,0.428888076,0.706858347,-0.555424573,0.428888076,0.716128857
2.84706834,-0.555570233,0.397078778,0.711767086,-0.520293382,0.392177921,0.720475626
2.8667033,-0.522498565,0.363892102,0.716675824,-0.484970911,0.354137586,0.724819038
2.88633825,-0.488621241,0.329443164,0.721584563,-0.449550606,0.31492893,0.72915931
2.9059732,-0.4539905,0.29385146,0.726493301,-0.414113806,0.274717288,0.733496662
2.92560816,-0.418659738,0.25724045,0.73140204,-0.378729113,0.233670613,0.737831314
2.94524311,-0.382683432,0.21973713,0.736310778,-0.343452021,0.191958619,0.742163488
2.96487807,-0.346117057,0.18147159,0.741219517,-0.308324815,0.149751926,0.746493405
2.98451302,-0.309016994,0.142576566,0.746128255,-0.273376733,0.107221227,0.750821289
3.00414797,-0.27144045,0.103186974,0.751036994,-0.238624392,0.0645364516,0.755147364
3.02378293,-0.233445364,0.06343945,0.755945732,-0.204072463,0.0218659694,0.759471854
3.04341788,-0.195090322,0.0234718682,0.760854471,-0.169714591,-0.020624195,0.763794985
3.06305284,-0.156434465,-0.0165771323,0.765763209,-0.135534522,-0.0627711089,0.768116982
3.08268779,-0.117537397,-0.0565686304,0.770671948,-0.101507444,-0.104415647,0.772438072
3.10232275,-0.0784590957,-0.0963639043,0.775580686,-0.0676014777,-0.145403168,0.776758481
3.1219577,-0.0392598158,-0.135824913,0.780489425,-0.0337793221,-0.185584149,0.781078436
3.14159265,-2.4492936e-16,-0.174814775,0.785398163,-2.10639249e-16,-0.224814775,0.785398163
3.16122761,0.0392598158,-0.213198243,0.790306902,0.0337793221,-0.26295748,0.789717891
3.18086256,0.0784590957,-0.250842174,0.79521564,0.0676014777,-0.299881438,0.794037846
3.20049752,0.117537397,-0.287615988,0.800124379,0.101507444,-0.335463005,0.798358255
3.22013247,0.156434465,-0.323392126,0.805033117,0.135534522,-0.369586103,0.802679345
3.23976742,0.195090322,-0.358046488,0.809941856,0.169714591,-0.402142551,0.807001342
3.25940238,0.233445364,-0.391458865,0.814850595,0.204072463,-0.433032346,0.811324473
3.27903733,0.27144045,-0.423513358,0.819759333,0.238624392,-0.462163881,0.815648963
3.29867229,0.309016994,-0.454098776,0.824668072,0.273376733,-0.489454115,0.819975038
3.31830724,0.346117057,-0.483109026,0.82957681,0.308324815,-0.51482869,0.824302922
3.33794219,0.382683432,-0.510443477,0.834485549,0.343452021,-0.538221989,0.828632839
3.35757715,0.418659738,-0.536007312,0.839394287,0.378729113,-0.559577149,0.832965013
3.3772121,0.4539905,-0.559711856,0.844303026,0.414113806,-0.578846028,0.837299665
3.39684706,0.488621241,-0.581474883,0.849211764,0.449550606,-0.595989117,0.841637017
3.41648201,0.522498565,-0.601220901,0.854120503,0.484970911,-0.610975417,0.845977289
3.43611696,0.555570233,-0.618881417,0.859029241,0.520293382,-0.623782274,0.850320701
3.45575192,0.587785252,-0.634395169,0.86393798,0.555424573,-0.634395169,0.85466747
3.47538687,0.619093949,-0.647708345,0.868846718,0.590259805,-0.642807488,0.859017813
3.49502183,0.649448048,-0.658774763,0.873755457,0.62468429,-0.649020247,0.863371945
3.51465678,0.678800746,-0.667556036,0.878664195,0.658574451,-0.653041802,0.86773008
3.53429174,0.707106781,-0.674021705,0.883572934,0.691799444,-0.654887533,0.872092431
3.55392669,0.734322509,-0.678149341,0.888481672,0.724222846,-0.654579504,0.876459207
3.57356164,0.760405966,-0.679924626,0.893390411,0.75570447,-0.652146114,0.880830619
3.5931966,0.785316931,-0.679341402,0.898299149,0.786102279,-0.647621738,0.885206872
3.61283155,0.809016994,-0.676401693,0.903207888,0.815274373,-0.641046354,0.889588173
3.63246651,0.831469612,-0.671115696,0.908116626,0.843080999,-0.632465173,0.893974724
3.65210146,0.852640164,-0.663501746,0.913025365,0.869386554,-0.621928265,0.898366728
3.67173641,0.872496007,-0.653586255,0.917934103,0.89406154,-0.609490191,0.902764382
3.69137137,0.891006524,-0.641403617,0.922842842,0.916984446,-0.59520964,0.907167885
3.71100632,0.908143174,-0.626996091,0.927751581,0.938043507,-0.579149074,0.911577431
3.73064128,0.923879533,-0.610413654,0.932660319,0.957138317,-0.56137439,0.915993212
3.75027623,0.938191336,-0.591713826,0.937569058,0.974181267,-0.54195459,0.920415419
3.76991118,0.951056516,-0.570961474,0.942477796,0.989098777,-0.520961474,0.924844239
3.78954614,0.962455236,-0.548228582,0.947386535,1.0018323,-0.498469346,0.929279856
3.80918109,0.97236992,-0.523594006,0.952295273,1.01233908,-0.474554742,0.933722455
3.82881605,0.98078528,-0.497143198,0.957204012,1.02059267,-0.449296181,0.938172213
3.848451,0.987688341,-0.468967909,0.96211275,1.02658314,-0.422773933,0.942629309
3.86808595,0.993068457,-0.439165875,0.967021489,1.03031705,-0.395069811,0.947093916
3.88772091,0.996917334,-0.40784047,0.971930227,1.03181717,-0.36626699,0.951566205
3.90735586,0.999229036,-0.375100357,0.976838966,1.03112186,-0.336449835,0.956046345
3.92699082,1,-0.341059104,0.981747704,1.02828427,-0.305703765,0.960534501
3.94662577,0.999229036,-0.305834791,0.986656443,1.02337127,-0.274115127,0.965030835
3.96626073,0.996917334,-0.269549605,0.991565181,1.01646218,-0.241771093,0.969535506
3.98589568,0.993068457,-0.232329411,0.99647392,1.00764728,-0.208759574,0.97404867
4.00553063,0.987688341,-0.194303317,1.00138266,0.997026155,-0.175169146,0.978570479
4.02516559,0.98078528,-0.155603228,1.0062914,0.984705966,-0.141088994,0.983101083
4.04480054,0.97236992,-0.116363386,1.01120014,0.970799528,-0.10660887,0.987640627
4.0644355,0.962455236,-0.0767199046,1.01610887,0.955423385,-0.0718190475,0.992189254
4.08407045,0.951056516,-0.0368102988,1.02101761,0.938695837,-0.0368102988,0.996747103
4.1037054,0.938191336,0.00322699378,1.02592635,0.920734966,-0.00167386324,1.00131431
4.12334036,0.923879533,0.0432530926,1.03083509,0.901656723,0.0334985765,1.005891
4.14297531,0.908143174,0.083129156,1.03574383,0.881573076,0.0686149222,1.01047731
4.16261027,0.891006524,0.122716863,1.04065257,0.860590286,0.103582691,1.01507336
4.18224522,0.872496007,0.161878892,1.04556131,0.838807318,0.138309055,1.01967927
4.20188017,0.852640164,0.200479398,1.05047004,0.816314437,0.172700887,1.02429516
4.22151513,0.831469612,0.238384486,1.05537878,0.793191999,0.206664822,1.02892114
4.24115008,0.809016994,0.275462671,1.06028752,0.769509461,0.240107332,1.03355732
4.26078504,0.785316931,0.311585336,1.06519626,0.745324641,0.272934813,1.03820381
4.28041999,0.760405966,0.346627181,1.070105,0.720683227,0.3050537,1.0428607
4.30005494,0.734322509,0.380466652,1.07501374,0.695618546,0.336370588,1.0475281
4.3196899,0.707106781,0.412986368,1.07992247,0.6701516,0.366792391,1.05220609
4.33932485,0.678800746,0.444073525,1.08483121,0.64429137,0.396226509,1.05689477
4.35895981,0.649448048,0.47362029,1.08973995,0.618035371,0.424581026,1.06159421
4.37859476,0.619093949,0.501524169,1.09464869,0.591370455,0.451764933,1.06630451
4.39822972,0.587785252,0.527688373,1.09955743,0.564273842,0.477688373,1.07102573
4.41786467,0.555570233,0.552022141,1.10446617,0.536714364,0.502262905,1.07575796
4.43749962,0.522498565,0.574441066,1.10937491,0.508653882,0.525401802,1.08050125
4.45713458,0.488621241,0.594867382,1.11428364,0.480048875,0.547020365,1.08525567
4.47676953,0.4539905,0.613230234,1.11919238,0.450852136,0.567036257,1.09002129
4.49640449,0.418659738,0.629465925,1.12410112,0.42101457,0.585369862,1.09479814
4.51603944,0.382683432,0.643518138,1.12900986,0.390487045,0.601944657,1.0995863
4.53567439,0.346117057,0.655338128,1.1339186,0.359222264,0.616687605,1.1043858
4.55530935,0.309016994,0.664884894,1.13882734,0.327176614,0.629529555,1.10919669
4.5749443,0.27144045,0.672125322,1.14373608,0.294311968,0.640405658,1.114019
4.59457926,0.233445364,0.677034295,1.14864481,0.260597394,0.649255783,1.11885276
4.61421421,0.195090322,0.679594785,1.15355355,0.22601074,0.656024948,1.12369801
4.63384916,0.156434465,0.67979791,1.15846229,0.190540072,0.660663739,1.12855477
4.65348412,0.117537397,0.677642967,1.16337103,0.154184916,0.663128733,1.13342306
4.67311907,0.0784590957,0.673137429,1.16827977,0.116957305,0.663382913,1.1383029
4.69275403,0.0392598158,0.666296926,1.17318851,0.0788825894,0.661396069,1.14319429
4.71238898,3.6739404e-16,0.657145185,1.17809725,0.04,0.657145185,1.14809725
4.73202393,-0.0392598158,0.645713953,1.18300598,0.000362957859,0.65061481,1.15301177
4.75165889,-0.0784590957,0.632042881,1.18791472,-0.0399608863,0.641797397,1.15793785
4.77129384,-0.117537397,0.616179392,1.19282346,-0.0808898792,0.630693626,1.16287549
4.7909288,-0.156434465,0.598178513,1.1977322,-0.122328858,0.617312684,1.16782468
4.81056375,-0.195090322,0.578102683,1.20264094,-0.164169904,0.60167252,1.1727854
4.8301987,-0.233445364,0.556021544,1.20754968,-0.206293334,0.583800055,1.17775762
4.84983366,-0.27144045,0.532011687,1.21245841,-0.248568931,0.563731352,1.18274133
4.86946861,-0.309016994,0.5061564,1.21736715,-0.290857374,0.541511739,1.1877365
4.88910357,-0.346117057,0.478545368,1.22227589,-0.33301185,0.51719589,1.19274309
4.90873852,-0.382683432,0.449274367,1.22718463,-0.374879819,0.490847847,1.19776107
4.92837348,-0.418659738,0.418444932,1.23209337,-0.416304905,0.462540995,1.20279039
4.94800843,-0.4539905,0.386164004,1.23700211,-0.457128864,0.432357981,1.20783101
4.96764338,-0.488621241,0.352543559,1.24191085,-0.497193608,0.400390576,1.21288287
4.98727834,-0.522498565,0.317700217,1.24681958,-0.536343247,0.366739481,1.21794593
5.00691329,-0.555570233,0.281754843,1.25172832,-0.574426102,0.33151408,1.22302011
5.02654825,-0.587785252,0.244832124,1.25663706,-0.611296662,0.294832124,1.22810537
5.0461832,-0.619093949,0.207060137,1.2615458,-0.646817444,0.256819373,1.23320162
5.06581815,-0.649448048,0.168569903,1.26645454,-0.680860726,0.217609167,1.2383088
5.08545311,-0.678800746,0.129494937,1.27136328,-0.713310121,0.177341954,1.24342683
5.10508806,-0.707106781,0.0899707821,1.27627202,-0.744061962,0.136164759,1.24855563
5.12472302,-0.734322509,0.0501345383,1.28118075,-0.773026473,0.0942306015,1.25369512
5.14435797,-0.760405966,0.0101243888,1.28608949,-0.800128704,0.0516978694,1.2588452
5.16399292,-0.785316931,-0.02992088,1.29099823,-0.825309221,0.00872964268,1.26400578
5.18362788,-0.809016994,-0.0698623598,1.29590697,-0.848524528,-0.0345070208,1.26917677
5.20326283,-0.831469612,-0.109561503,1.30081571,-0.869747226,-0.0778418383,1.27435807
5.22289779,-0.852640164,-0.148880601,1.30572445,-0.888965891,-0.121102089,1.27954957
5.24253274,-0.872496007,-0.187683265,1.31063319,-0.906184696,-0.164113428,1.28475115
5.26216769,-0.891006524,-0.225834897,1.31554192,-0.921422763,-0.206700725,1.28996272
5.28180265,-0.908143174,-0.263203157,1.32045066,-0.934713271,-0.248688923,1.29518415
5.3014376,-0.923879533,-0.299658424,1.3253594,-0.946102342,-0.289903908,1.30041531
5.32107256,-0.938191336,-0.335074242,1.33026814,-0.955647706,-0.330173385,1.3056561
5.34070751,-0.951056516,-0.369327761,1.33517688,-0.963417196,-0.369327761,1.31090637
5.36034247,-0.962455236,-0.402300164,1.34008562,-0.969487088,-0.407201021,1.316166
5.37997742,-0.97236992,-0.433877076,1.34499435,-0.973940313,-0.443631592,1.32143485
5.39961237,-0.98078528,-0.463948964,1.34990309,-0.976864595,-0.478463197,1.32671278
5.41924733,-0.987688341,-0.492411515,1.35481183,-0.978350526,-0.511545686,1.33199965
5.43888228,-0.993068457,-0.519165999,1.35972057,-0.978489637,-0.542735836,1.33729532
5.45851724,-0.996917334,-0.544119611,1.36462931,-0.977372484,-0.571898122,1.34259963
5.47815219,-0.999229036,-0.567185791,1.36953805,-0.975086799,-0.598905456,1.34791244
5.49778714,-1,-0.58828453,1.37444679,-0.971715729,-0.623639869,1.35323358
5.5174221,-0.999229036,-0.607342639,1.37935552,-0.96733621,-0.645993161,1.3585629
5.53705705,-0.996917334,-0.62429401,1.38426426,-0.962017493,-0.66586749,1.36390024
5.55669201,-0.993068457,-0.639079842,1.389173,-0.95581986,-0.683175905,1.36924543
5.57632696,-0.987688341,-0.651648848,1.39408174,-0.948793544,-0.697842824,1.3745983
5.59596191,-0.98078528,-0.661957427,1.39899048,-0.940977891,-0.709804444,1.37995868
5.61559687,-0.97236992,-0.669969822,1.40389922,-0.932400759,-0.719009086,1.3853264
5.63523182,-0.962455236,-0.675658239,1.40880796,-0.923078174,-0.725417476,1.39070128
5.65486678,-0.951056516,-0.679002947,1.41371669,-0.913014256,-0.729002947,1.39608314
5.67450173,-0.938191336,-0.679992343,1.41862543,-0.902201405,-0.729751579,1.40147179
5.69413668,-0.923879533,-0.678622995,1.42353417,-0.890620748,-0.727662259,1.40686706
5.71377164,-0.908143174,-0.674899654,1.42844291,-0.878242841,-0.722746671,1.41226876
5.73340659,-0.891006524,-0.668835235,1.43335165,-0.865028602,-0.715029212,1.41767669
5.75304155,-0.872496007,-0.660450774,1.43826039,-0.850930474,-0.704546837,1.42309067
5.7726765,-0.852640164,-0.649775354,1.44316913,-0.835893775,-0.691348835,1.42851049
5.79231146,-0.831469612,-0.636846007,1.44807786,-0.819858225,-0.67549653,1.43393596
5.81194641,-0.809016994,-0.621707582,1.4529866,-0.802759616,-0.657062921,1.43936689
5.83158136,-0.785316931,-0.604412589,1.45789534,-0.784531583,-0.636132254,1.44480306
5.85121632,-0.760405966,-0.585021023,1.46280408,-0.765107461,-0.612799535,1.45024429
5.87085127,-0.734322509,-0.563600148,1.46771282,-0.744422173,-0.587169985,1.45569035
5.89048623,-0.707106781,-0.540224268,1.47262156,-0.722414118,-0.55935844,1.46114105
5.91012118,-0.678800746,-0.514974469,1.47753029,-0.69902704,-0.529488703,1.46659618
5.92975613,-0.649448048,-0.487938338,1.48243903,-0.674211806,-0.497692854,1.47205552
5.94939109,-0.619093949,-0.459209655,1.48734777,-0.647928093,-0.464110512,1.47751887
5.96902604,-0.587785252,-0.428888076,1.49225651,-0.620145932,-0.428888076,1.482986
5.988661,-0.555570233,-0.397078778,1.49716525,-0.590847084,-0.392177921,1.48845671
6.00829595,-0.522498565,-0.363892102,1.50207399,-0.560026218,-0.354137586,1.49393077
6.0279309,-0.488621241,-0.329443164,1.50698273,-0.527691877,-0.31492893,1.49940798
6.04756586,-0.4539905,-0.29385146,1.51189146,-0.493867193,-0.274717288,1.5048881
6.06720081,-0.418659738,-0.25724045,1.5168002,-0.458590362,-0.233670613,1.51037093
6.08683577,-0.382683432,-0.21973713,1.52170894,-0.421914844,-0.191958619,1.51585623
6.10647072,-0.346117057,-0.18147159,1.52661768,-0.383909299,-0.149751926,1.52134379
6.12610567,-0.309016994,-0.142576566,1.53152642,-0.344657255,-0.107221227,1.52683338
6.14574063,-0.27144045,-0.103186974,1.53643516,-0.304256508,-0.0645364516,1.53232479
6.16537558,-0.233445364,-0.06343945,1.5413439,-0.262818264,-0.0218659694,1.53781777
6.18501054,-0.195090322,-0.0234718682,1.54625263,-0.220466053,0.020624195,1.54331212
6.20464549,-0.156434465,0.0165771323,1.55116137,-0.177334408,0.0627711089,1.5488076
6.22428044,-0.117537397,0.0565686304,1.55607011,-0.133567351,0.104415647,1.55430399
6.2439154,-0.0784590957,0.0963639043,1.56097885,-0.0893167137,0.145403168,1.55980106
6.26355035,-0.0392598158,0.135824913,1.56588759,-0.0447403094,0.185584149,1.56529858
6.28318531,-4.8985872e-16,0.174814775,1.57079633,-5.5843894e-16,0.224814775,1.57079633
""",
"""Time,X,Y,Z,Xobs,Yobs,Zobs
0,0,0.337878494,0,0,0.387878494,0
0.0196349541,0.0588708037,0.383136977,0.00490873852,0.0643512973,0.432896213,0.0054977493
0.0392699082,0.117537397,0.426033293,0.00981747704,0.128395015,0.475072557,0.0109952715
0.0589048623,0.17579628,0.466302972,0.0147262156,0.191826233,0.514149988,0.0164923397
0.0785398163,0.233445364,0.503697738,0.0196349541,0.254345306,0.549891715,0.021988727
0.0981747704,0.290284677,0.53798704,0.0245436926,0.315660409,0.582083103,0.0274842068
0.117809725,0.346117057,0.568959473,0.0294524311,0.375489957,0.610532954,0.0329785531
0.137444679,0.400748833,0.596424082,0.0343611696,0.433564891,0.635074605,0.0384715399
0.157079633,0.4539905,0.620211538,0.0392699082,0.489630761,0.655566877,0.0439629421
0.176714587,0.505657373,0.640175184,0.0441786467,0.543449615,0.671894848,0.0494525351
0.196349541,0.555570233,0.656191936,0.0490873852,0.594801644,0.683970448,0.0549400949
0.215984495,0.603555942,0.668163048,0.0539961237,0.643486566,0.691732884,0.0604253983
0.235619449,0.649448048,0.676014711,0.0589048623,0.689324742,0.695148883,0.0659082232
0.255254403,0.693087363,0.67969852,0.0638136008,0.732157998,0.694212754,0.0713883481
0.274889357,0.734322509,0.679191761,0.0687223393,0.771850163,0.688946277,0.0768655528
0.294524311,0.773010453,0.674497559,0.0736310778,0.808287304,0.679398416,0.0823396181
0.314159265,0.809016994,0.665644855,0.0785398163,0.841377674,0.665644855,0.0878103262
0.333794219,0.842217234,0.652688229,0.0834485549,0.871051378,0.647787372,0.0932774602
0.353429174,0.872496007,0.635707564,0.0883572934,0.897259765,0.625953047,0.0987408051
0.373064128,0.899748284,0.614807549,0.0932660319,0.919974579,0.600293316,0.104200147
0.392699082,0.923879533,0.590117042,0.0981747704,0.93918687,0.570982871,0.109655273
0.412334036,0.944806046,0.561788267,0.103083509,0.95490571,0.53821843,0.115105974
0.43196899,0.962455236,0.529995881,0.107992247,0.967156732,0.502217369,0.12055204
0.451603944,0.976765881,0.494935893,0.112900986,0.975980534,0.463216229,0.125993263
0.471238898,0.987688341,0.456824462,0.117809725,0.981430962,0.421469123,0.13142944
0.490873852,0.995184727,0.415896555,0.122718463,0.98357334,0.377246033,0.136860365
0.510508806,0.999229036,0.372404508,0.127627202,0.982482647,0.330831028,0.142285839
0.53014376,0.99980724,0.326616464,0.13253594,0.978241708,0.282520401,0.147705661
0.549778714,0.996917334,0.27881472,0.137444679,0.970939412,0.232620743,0.153119636
0.569413668,0.99056934,0.229293991,0.142353417,0.960669007,0.181446974,0.158527567
0.589048623,0.98078528,0.178359588,0.147262156,0.947526496,0.129320324,0.163929263
0.608683577,0.967599092,0.126325539,0.152170894,0.931609161,0.0765663027,0.169324533
0.628318531,0.951056516,0.0735126511,0.157079633,0.913014256,0.0235126511,0.17471319
0.647953485,0.931214935,0.0202465331,0.161988371,0.891837872,-0.0295127032,0.180095049
0.667588439,0.908143174,-0.0331444114,0.16689711,0.868174012,-0.0821836754,0.185469928
0.687223393,0.881921264,-0.0863310096,0.171805848,0.842113875,-0.134178026,0.190837647
0.706858347,0.852640164,-0.138985348,0.176714587,0.813745368,-0.185179325,0.196198028
0.726493301,0.820401444,-0.190782796,0.181623325,0.783152846,-0.23487886,0.201550898
0.746128255,0.785316931,-0.241404005,0.186532064,0.750417091,-0.282977486,0.206896086
0.765763209,0.747508327,-0.290536878,0.191440802,0.715615501,-0.3291874,0.212233423
0.785398163,0.707106781,-0.337878494,0.196349541,0.67882251,-0.373233833,0.217562744
0.805033117,0.664252438,-0.383136977,0.201258279,0.6401102,-0.414856641,0.222883887
0.824668072,0.619093949,-0.426033293,0.206167018,0.5995491,-0.453811804,0.228196693
0.844303026,0.57178796,-0.466302972,0.211075756,0.55720914,-0.489872809,0.233501006
0.86393798,0.522498565,-0.503697738,0.215984495,0.51316075,-0.52283191,0.238796674
0.883572934,0.471396737,-0.53798704,0.220893233,0.467476051,-0.552501274,0.244083547
0.903207888,0.418659738,-0.568959473,0.225801972,0.42023013,-0.578713989,0.24936148
0.922842842,0.3644705,-0.596424082,0.23071071,0.371502351,-0.601324939,0.25463033
0.942477796,0.309016994,-0.620211538,0.235619449,0.321377674,-0.620211538,0.259889959
0.96211275,0.252491577,-0.640175184,0.240528188,0.269947947,-0.635274327,0.265140231
0.981747704,0.195090322,-0.656191936,0.245436926,0.217313131,-0.64643742,0.270381014
1.00138266,0.137012342,-0.668163048,0.250345665,0.163582439,-0.653648814,0.275612182
1.02101761,0.0784590957,-0.676014711,0.255254403,0.108875334,-0.65688054,0.280833608
1.04065257,0.0196336925,-0.67969852,0.260163142,0.0533223818,-0.656128683,0.286045173
1.06028752,-0.0392598158,-0.679191761,0.26507188,-0.00293408881,-0.651413249,0.29124676
1.07992247,-0.0980171403,-0.674497559,0.269980619,-0.0597395269,-0.642777895,0.296438257
1.09955743,-0.156434465,-0.665644855,0.274889357,-0.116926931,-0.630289516,0.301619553
1.11919238,-0.214309153,-0.652688229,0.279798096,-0.174316863,-0.614037707,0.306790544
1.13882734,-0.27144045,-0.635707564,0.284706834,-0.231717712,-0.594134083,0.311951129
1.15846229,-0.32763018,-0.614807549,0.289615573,-0.288926216,-0.570711486,0.317101211
1.17809725,-0.382683432,-0.590117042,0.294524311,-0.345728251,-0.543923066,0.322240697
1.1977322,-0.436409241,-0.561788267,0.29943305,-0.401899865,-0.51394125,0.327369498
1.21736715,-0.488621241,-0.529995881,0.304341788,-0.457208564,-0.480956617,0.332487528
1.23700211,-0.539138323,-0.494935893,0.309250527,-0.511414828,-0.445176657,0.337594708
1.25663706,-0.587785252,-0.456824462,0.314159265,-0.564273842,-0.406824462,0.342690961
1.27627202,-0.634393284,-0.415896555,0.319068004,-0.615537415,-0.366137319,0.347776214
1.29590697,-0.678800746,-0.372404508,0.323976742,-0.664956063,-0.323365244,0.352850399
1.31554192,-0.720853597,-0.326616464,0.328885481,-0.712281231,-0.278769447,0.357913454
1.33517688,-0.760405966,-0.27881472,0.333794219,-0.757267602,-0.232620743,0.362965317
1.35481183,-0.797320654,-0.229293991,0.338702958,-0.799675486,-0.185197928,0.368005934
1.37444679,-0.831469612,-0.178359588,0.343611696,-0.839273225,-0.136786107,0.373035255
1.39408174,-0.862734386,-0.126325539,0.348520435,-0.875839593,-0.0876750164,0.378053232
1.41371669,-0.891006524,-0.0735126511,0.353429174,-0.909166144,-0.038157312,0.383059824
1.43335165,-0.916187957,-0.0202465331,0.358337912,-0.939059476,0.0114731311,0.388054992
1.4529866,-0.938191336,0.0331444114,0.363246651,-0.965343366,0.0609229231,0.393038704
1.47262156,-0.956940336,0.0863310096,0.368155389,-0.987860754,0.109900846,0.398010931
1.49225651,-0.97236992,0.138985348,0.373064128,-1.00647553,0.15811952,0.402971648
1.51189146,-0.984426568,0.190782796,0.377972866,-1.02107409,0.20529703,0.407920834
1.53152642,-0.993068457,0.241404005,0.382881605,-1.03156667,0.251158521,0.412858476
1.55116137,-0.99826561,0.290536878,0.387790343,-1.03788838,0.295437735,0.41778456
1.57079633,-1,0.337878494,0.392699082,-1.04,0.337878494,0.422699082
1.59043128,-0.99826561,0.383136977,0.39760782,-1.03788838,0.37823612,0.427602037
1.61006623,-0.993068457,0.426033293,0.402516559,-1.03156667,0.416278777,0.43249343
1.62970119,-0.984426568,0.466302972,0.407425297,-1.02107409,0.451788738,0.437373266
1.64933614,-0.97236992,0.503697738,0.412334036,-1.00647553,0.484563566,0.442241556
1.6689711,-0.956940336,0.53798704,0.417242774,-0.987860754,0.514417203,0.447098316
1.68860605,-0.938191336,0.568959473,0.422151513,-0.965343366,0.541180962,0.451943567
1.70824101,-0.916187957,0.596424082,0.427060251,-0.939059476,0.564704418,0.456777332
1.72787596,-0.891006524,0.620211538,0.43196899,-0.909166144,0.584856199,0.46159964
1.74751091,-0.862734386,0.640175184,0.436877728,-0.875839593,0.601524661,0.466410525
1.76714587,-0.831469612,0.656191936,0.441786467,-0.839273225,0.614618456,0.471210025
1.78678082,-0.797320654,0.668163048,0.446695205,-0.799675486,0.624066984,0.475998182
1.80641578,-0.760405966,0.676014711,0.451603944,-0.757267602,0.629820735,0.480775042
1.82605073,-0.720853597,0.67969852,0.456512682,-0.712281231,0.631851503,0.485540655
1.84568568,-0.678800746,0.679191761,0.461421421,-0.664956063,0.630152497,0.490295078
1.86532064,-0.634393284,0.674497559,0.46633016,-0.615537415,0.624738322,0.49503837
1.88495559,-0.587785252,0.665644855,0.471238898,-0.564273842,0.615644855,0.499770594
1.90459055,-0.539138323,0.652688229,0.476147637,-0.511414828,0.602928993,0.504491818
1.9242255,-0.488621241,0.635707564,0.481056375,-0.457208564,0.5866683,0.509202115
1.94386045,-0.436409241,0.614807549,0.485965114,-0.401899865,0.566960533,0.513901562
1.96349541,-0.382683432,0.590117042,0.490873852,-0.345728251,0.543923066,0.518590238
1.98313036,-0.32763018,0.561788267,0.495782591,-0.288926216,0.517692204,0.523268229
2.00276532,-0.27144045,0.529995881,0.500691329,-0.231717712,0.4884224,0.527935624
2.02240027,-0.214309153,0.494935893,0.505600068,-0.174316863,0.456285371,0.532592516
2.04203522,-0.156434465,0.456824462,0.510508806,-0.116926931,0.421469123,0.537239002
2.06167018,-0.0980171403,0.415896555,0.515417545,-0.0597395269,0.384176891,0.541875183
2.08130513,-0.0392598158,0.372404508,0.520326283,-0.00293408881,0.344625997,0.546501163
2.10094009,0.0196336925,0.326616464,0.525235022,0.0533223818,0.303046627,0.551117053
2.12057504,0.0784590957,0.27881472,0.53014376,0.108875334,0.259680548,0.555722965
2.14021,0.137012342,0.229293991,0.535052499,0.163582439,0.214779757,0.560319016
2.15984495,0.195090322,0.178359588,0.539961237,0.217313131,0.168605072,0.564905326
2.1794799,0.252491577,0.126325539,0.544869976,0.269947947,0.121424682,0.569482019
2.19911486,0.309016994,0.0735126511,0.549778714,0.321377674,0.0735126511,0.574049224
2.21874981,0.3644705,0.0202465331,0.554687453,0.371502351,0.0251473901,0.578607073
2.23838477,0.418659738,-0.0331444114,0.559596191,0.42023013,-0.0233898953,0.583155699
2.25801972,0.471396737,-0.0863310096,0.56450493,0.467476051,-0.0718167758,0.587695244
2.27765467,0.522498565,-0.138985348,0.569413668,0.51316075,-0.119851177,0.592225847
2.29728963,0.57178796,-0.190782796,0.574322407,0.55720914,-0.16721296,0.596747657
2.31692458,0.619093949,-0.241404005,0.579231146,0.5995491,-0.213625493,0.601260821
2.33655954,0.664252438,-0.290536878,0.584139884,0.6401102,-0.258817213,0.605765492
2.35619449,0.707106781,-0.337878494,0.589048623,0.67882251,-0.302523155,0.610261826
2.37582944,0.747508327,-0.383136977,0.593957361,0.715615501,-0.344486454,0.614749982
2.3954644,0.785316931,-0.426033293,0.5988661,0.750417091,-0.384459812,0.619230122
2.41509935,0.820401444,-0.466302972,0.603774838,0.783152846,-0.422206908,0.623702411
2.43473431,0.852640164,-0.503697738,0.608683577,0.813745368,-0.457503761,0.628167018
2.45436926,0.881921264,-0.53798704,0.613592315,0.842113875,-0.490140023,0.632624114
2.47400421,0.908143174,-0.568959473,0.618501054,0.868174012,-0.519920209,0.637073872
2.49363917,0.931214935,-0.596424082,0.623409792,0.891837872,-0.546664846,0.64151647
2.51327412,0.951056516,-0.620211538,0.628318531,0.913014256,-0.570211538,0.645952088
2.53290908,0.967599092,-0.640175184,0.633227269,0.931609161,-0.590415947,0.650380908
2.55254403,0.98078528,-0.656191936,0.638136008,0.947526496,-0.607152672,0.654803115
2.57217899,0.99056934,-0.668163048,0.643044746,0.960669007,-0.620316031,0.659218896
2.59181394,0.996917334,-0.676014711,0.647953485,0.970939412,-0.629820735,0.663628442
2.61144889,0.99980724,-0.67969852,0.652862223,0.978241708,-0.635602457,0.668031945
2.63108385,0.999229036,-0.679191761,0.657770962,0.982482647,-0.63761828,0.672429599
2.6507188,0.995184727,-0.674497559,0.6626797,0.98357334,-0.635847036,0.676821602
2.67035376,0.987688341,-0.665644855,0.667588439,0.981430962,-0.630289516,0.681208154
2.68998871,0.976765881,-0.652688229,0.672497177,0.975980534,-0.620968565,0.685589455
2.70962366,0.962455236,-0.635707564,0.677405916,0.967156732,-0.607929052,0.689965708
2.72925862,0.944806046,-0.614807549,0.682314654,0.95490571,-0.591237713,0.694337119
2.74889357,0.923879533,-0.590117042,0.687223393,0.93918687,-0.570982871,0.698703896
2.76852853,0.899748284,-0.561788267,0.692132131,0.919974579,-0.547274033,0.703066246
2.78816348,0.872496007,-0.529995881,0.69704087,0.897259765,-0.520241365,0.707424382
2.80779843,0.842217234,-0.494935893,0.701949609,0.871051378,-0.490035036,0.711778514
2.82743339,0.809016994,-0.456824462,0.706858347,0.841377674,-0.456824462,0.716128857
2.84706834,0.773010453,-0.415896555,0.711767086,0.808287304,-0.420797412,0.720475626
2.8667033,0.734322509,-0.372404508,0.716675824,0.771850163,-0.382159024,0.724819038
2.88633825,0.693087363,-0.326616464,0.721584563,0.732157998,-0.341130698,0.72915931
2.9059732,0.649448048,-0.27881472,0.726493301,0.689324742,-0.297948892,0.733496662
2.92560816,0.603555942,-0.229293991,0.73140204,0.643486566,-0.252863828,0.737831314
2.94524311,0.555570233,-0.178359588,0.736310778,0.594801644,-0.2061381,0.742163488
2.96487807,0.505657373,-0.126325539,0.741219517,0.543449615,-0.158045203,0.746493405
2.98451302,0.4539905,-0.0735126511,0.746128255,0.489630761,-0.10886799,0.750821289
3.00414797,0.400748833,-0.0202465331,0.751036994,0.433564891,-0.0588970558,0.755147364
3.02378293,0.346117057,0.0331444114,0.755945732,0.375489957,-0.0084290692,0.759471854
3.04341788,0.290284677,0.0863310096,0.760854471,0.315660409,0.0422349464,0.763794985
3.06305284,0.233445364,0.138985348,0.765763209,0.254345306,0.0927913719,0.768116982
3.08268779,0.17579628,0.190782796,0.770671948,0.191826233,0.14293578,0.772438072
3.10232275,0.117537397,0.241404005,0.775580686,0.128395015,0.192364741,0.776758481
3.1219577,0.0588708037,0.290536878,0.780489425,0.0643512973,0.240777641,0.781078436
3.14159265,3.6739404e-16,0.337878494,0.785398163,4.0168415e-16,0.287878494,0.785398163
3.16122761,-0.0588708037,0.383136977,0.790306902,-0.0643512973,0.33337774,0.789717891
3.18086256,-0.117537397,0.426033293,0.79521564,-0.128395015,0.376994029,0.794037846
3.20049752,-0.17579628,0.466302972,0.800124379,-0.191826233,0.418455955,0.798358255
3.22013247,-0.233445364,0.503697738,0.805033117,-0.254345306,0.457503761,0.802679345
3.23976742,-0.290284677,0.53798704,0.809941856,-0.315660409,0.493890977,0.807001342
3.25940238,-0.346117057,0.568959473,0.814850595,-0.375489957,0.527385993,0.811324473
3.27903733,-0.400748833,0.596424082,0.819759333,-0.433564891,0.557773559,0.815648963
3.29867229,-0.4539905,0.620211538,0.824668072,-0.489630761,0.584856199,0.819975038
3.31830724,-0.505657373,0.640175184,0.82957681,-0.543449615,0.608455519,0.824302922
3.33794219,-0.555570233,0.656191936,0.834485549,-0.594801644,0.628413425,0.828632839
3.35757715,-0.603555942,0.668163048,0.839394287,-0.643486566,0.644593211,0.832965013
3.3772121,-0.649448048,0.676014711,0.844303026,-0.689324742,0.65688054,0.837299665
3.39684706,-0.693087363,0.67969852,0.849211764,-0.732157998,0.665184286,0.841637017
3.41648201,-0.734322509,0.679191761,0.854120503,-0.771850163,0.669437245,0.845977289
3.43611696,-0.773010453,0.674497559,0.859029241,-0.808287304,0.669596702,0.850320701
3.45575192,-0.809016994,0.665644855,0.86393798,-0.841377674,0.665644855,0.85466747
3.47538687,-0.842217234,0.652688229,0.868846718,-0.871051378,0.657589086,0.859017813
3.49502183,-0.872496007,0.635707564,0.873755457,-0.897259765,0.64546208,0.863371945
3.51465678,-0.899748284,0.614807549,0.878664195,-0.919974579,0.629321783,0.86773008
3.53429174,-0.923879533,0.590117042,0.883572934,-0.93918687,0.609251214,0.872092431
3.55392669,-0.944806046,0.561788267,0.888481672,-0.95490571,0.585358104,0.876459207
3.57356164,-0.962455236,0.529995881,0.893390411,-0.967156732,0.557774392,0.880830619
3.5931966,-0.976765881,0.494935893,0.898299149,-0.975980534,0.526655558,0.885206872
3.61283155,-0.987688341,0.456824462,0.903207888,-0.981430962,0.492179801,0.889588173
3.63246651,-0.995184727,0.415896555,0.908116626,-0.98357334,0.454547078,0.893974724
3.65210146,-0.999229036,0.372404508,0.913025365,-0.982482647,0.413977989,0.898366728
3.67173641,-0.99980724,0.326616464,0.917934103,-0.978241708,0.370712527,0.902764382
3.69137137,-0.996917334,0.27881472,0.922842842,-0.970939412,0.325008697,0.907167885
3.71100632,-0.99056934,0.229293991,0.927751581,-0.960669007,0.277141008,0.911577431
3.73064128,-0.98078528,0.178359588,0.932660319,-0.947526496,0.227398852,0.915993212
3.75027623,-0.967599092,0.126325539,0.937569058,-0.931609161,0.176084775,0.920415419
3.76991118,-0.951056516,0.0735126511,0.942477796,-0.913014256,0.123512651,0.924844239
3.78954614,-0.931214935,0.0202465331,0.947386535,-0.891837872,0.0700057695,0.929279856
3.80918109,-0.908143174,-0.0331444114,0.952295273,-0.868174012,0.0158948526,0.933722455
3.82881605,-0.881921264,-0.0863310096,0.957204012,-0.842113875,-0.0384839929,0.938172213
3.848451,-0.852640164,-0.138985348,0.96211275,-0.813745368,-0.0927913719,0.942629309
3.86808595,-0.820401444,-0.190782796,0.967021489,-0.783152846,-0.146686733,0.947093916
3.88772091,-0.785316931,-0.241404005,0.971930227,-0.750417091,-0.199830524,0.951566205
3.90735586,-0.747508327,-0.290536878,0.976838966,-0.715615501,-0.251886355,0.956046345
3.92699082,-0.707106781,-0.337878494,0.981747704,-0.67882251,-0.302523155,0.960534501
3.94662577,-0.664252438,-0.383136977,0.986656443,-0.6401102,-0.351417312,0.965030835
3.96626073,-0.619093949,-0.426033293,0.991565181,-0.5995491,-0.398254781,0.969535506
3.98589568,-0.57178796,-0.466302972,0.99647392,-0.55720914,-0.442733135,0.97404867
4.00553063,-0.522498565,-0.503697738,1.00138266,-0.51316075,-0.484563566,0.978570479
4.02516559,-0.471396737,-0.53798704,1.0062914,-0.467476051,-0.523472806,0.983101083
4.04480054,-0.418659738,-0.568959473,1.01120014,-0.42023013,-0.559204957,0.987640627
4.0644355,-0.3644705,-0.596424082,1.01610887,-0.371502351,-0.591523225,0.992189254
4.08407045,-0.309016994,-0.620211538,1.02101761,-0.321377674,-0.620211538,0.996747103
4.1037054,-0.252491577,-0.640175184,1.02592635,-0.269947947,-0.645076041,1.00131431
4.12334036,-0.195090322,-0.656191936,1.03083509,-0.217313131,-0.665946452,1.005891
4.14297531,-0.137012342,-0.668163048,1.03574383,-0.163582439,-0.682677281,1.01047731
4.16261027,-0.0784590957,-0.676014711,1.04065257,-0.108875334,-0.695148883,1.01507336
4.18224522,-0.0196336925,-0.67969852,1.04556131,-0.0533223818,-0.703268357,1.01967927
4.20188017,0.0392598158,-0.679191761,1.05047004,0.00293408881,-0.706970272,1.02429516
4.22151513,0.0980171403,-0.674497559,1.05537878,0.0597395269,-0.706217223,1.02892114
4.24115008,0.156434465,-0.665644855,1.06028752,0.116926931,-0.701000194,1.03355732
4.26078504,0.214309153,-0.652688229,1.06519626,0.174316863,-0.691338752,1.03820381
4.28041999,0.27144045,-0.635707564,1.070105,0.231717712,-0.677281044,1.0428607
4.30005494,0.32763018,-0.614807549,1.07501374,0.288926216,-0.658903613,1.0475281
4.3196899,0.382683432,-0.590117042,1.07992247,0.345728251,-0.636311019,1.05220609
4.33932485,0.436409241,-0.561788267,1.08483121,0.401899865,-0.609635284,1.05689477
4.35895981,0.488621241,-0.529995881,1.08973995,0.457208564,-0.579035145,1.06159421
4.37859476,0.539138323,-0.494935893,1.09464869,0.511414828,-0.54469513,1.06630451
4.39822972,0.587785252,-0.456824462,1.09955743,0.564273842,-0.506824462,1.07102573
4.41786467,0.634393284,-0.415896555,1.10446617,0.615537415,-0.465655792,1.07575796
4.43749962,0.678800746,-0.372404508,1.10937491,0.664956063,-0.421443772,1.08050125
4.45713458,0.720853597,-0.326616464,1.11428364,0.712281231,-0.374463481,1.08525567
4.47676953,0.760405966,-0.27881472,1.11919238,0.757267602,-0.325008697,1.09002129
4.49640449,0.797320654,-0.229293991,1.12410112,0.799675486,-0.273390054,1.09479814
4.51603944,0.831469612,-0.178359588,1.12900986,0.839273225,-0.219933069,1.0995863
4.53567439,0.862734386,-0.126325539,1.1339186,0.875839593,-0.164976062,1.1043858
4.55530935,0.891006524,-0.0735126511,1.13882734,0.909166144,-0.10886799,1.10919669
4.5749443,0.916187957,-0.0202465331,1.14373608,0.939059476,-0.0519661973,1.114019
4.59457926,0.938191336,0.0331444114,1.14864481,0.965343366,0.00536589976,1.11885276
4.61421421,0.956940336,0.0863310096,1.15355355,0.987860754,0.0627611728,1.12369801
4.63384916,0.97236992,0.138985348,1.15846229,1.00647553,0.119851177,1.12855477
4.65348412,0.984426568,0.190782796,1.16337103,1.02107409,0.176268563,1.13342306
4.67311907,0.993068457,0.241404005,1.16827977,1.03156667,0.231649489,1.1383029
4.69275403,0.99826561,0.290536878,1.17318851,1.03788838,0.285636021,1.14319429
4.71238898,1,0.337878494,1.17809725,1.04,0.337878494,1.14809725
4.73202393,0.99826561,0.383136977,1.18300598,1.03788838,0.388037834,1.15301177
4.75165889,0.993068457,0.426033293,1.18791472,1.03156667,0.435787809,1.15793785
4.77129384,0.984426568,0.466302972,1.19282346,1.02107409,0.480817206,1.16287549
4.7909288,0.97236992,0.503697738,1.1977322,1.00647553,0.52283191,1.16782468
4.81056375,0.956940336,0.53798704,1.20264094,0.987860754,0.561556877,1.1727854
4.8301987,0.938191336,0.568959473,1.20754968,0.965343366,0.596737985,1.17775762
4.84983366,0.916187957,0.596424082,1.21245841,0.939059476,0.628143746,1.18274133
4.86946861,0.891006524,0.620211538,1.21736715,0.909166144,0.655566877,1.1877365
4.88910357,0.862734386,0.640175184,1.22227589,0.875839593,0.678825706,1.19274309
4.90873852,0.831469612,0.656191936,1.22718463,0.839273225,0.697765417,1.19776107
4.92837348,0.797320654,0.668163048,1.23209337,0.799675486,0.712259111,1.20279039
4.94800843,0.760405966,0.676014711,1.23700211,0.757267602,0.722208688,1.20783101
4.96764338,0.720853597,0.67969852,1.24191085,0.712281231,0.727545537,1.21288287
4.98727834,0.678800746,0.679191761,1.24681958,0.664956063,0.728231025,1.21794593
5.00691329,0.634393284,0.674497559,1.25172832,0.615537415,0.724256795,1.22302011
5.02654825,0.587785252,0.665644855,1.25663706,0.564273842,0.715644855,1.22810537
5.0461832,0.539138323,0.652688229,1.2615458,0.511414828,0.702447466,1.23320162
5.06581815,0.488621241,0.635707564,1.26645454,0.457208564,0.684746828,1.2383088
5.08545311,0.436409241,0.614807549,1.27136328,0.401899865,0.662654566,1.24342683
5.10508806,0.382683432,0.590117042,1.27627202,0.345728251,0.636311019,1.24855563
5.12472302,0.32763018,0.561788267,1.28118075,0.288926216,0.60588433,1.25369512
5.14435797,0.27144045,0.529995881,1.28608949,0.231717712,0.571569361,1.2588452
5.16399292,0.214309153,0.494935893,1.29099823,0.174316863,0.533586416,1.26400578
5.18362788,0.156434465,0.456824462,1.29590697,0.116926931,0.492179801,1.26917677
5.20326283,0.0980171403,0.415896555,1.30081571,0.0597395269,0.44761622,1.27435807
5.22289779,0.0392598158,0.372404508,1.30572445,0.00293408881,0.40018302,1.27954957
5.24253274,-0.0196336925,0.326616464,1.31063319,-0.0533223818,0.350186301,1.28475115
5.26216769,-0.0784590957,0.27881472,1.31554192,-0.108875334,0.297948892,1.28996272
5.28180265,-0.137012342,0.229293991,1.32045066,-0.163582439,0.243808225,1.29518415
5.3014376,-0.195090322,0.178359588,1.3253594,-0.217313131,0.188114104,1.30041531
5.32107256,-0.252491577,0.126325539,1.33026814,-0.269947947,0.131226396,1.3056561
5.34070751,-0.309016994,0.0735126511,1.33517688,-0.321377674,0.0735126511,1.31090637
5.36034247,-0.3644705,0.0202465331,1.34008562,-0.371502351,0.0153456761,1.316166
5.37997742,-0.418659738,-0.0331444114,1.34499435,-0.42023013,-0.0428989275,1.32143485
5.39961237,-0.471396737,-0.0863310096,1.34990309,-0.467476051,-0.100845244,1.32671278
5.41924733,-0.522498565,-0.138985348,1.35481183,-0.51316075,-0.15811952,1.33199965
5.43888228,-0.57178796,-0.190782796,1.35972057,-0.55720914,-0.214352633,1.33729532
5.45851724,-0.619093949,-0.241404005,1.36462931,-0.5995491,-0.269182517,1.34259963
5.47815219,-0.664252438,-0.290536878,1.36953805,-0.6401102,-0.322256542,1.34791244
5.49778714,-0.707106781,-0.337878494,1.37444679,-0.67882251,-0.373233833,1.35323358
5.5174221,-0.747508327,-0.383136977,1.37935552,-0.715615501,-0.421787499,1.3585629
5.53705705,-0.785316931,-0.426033293,1.38426426,-0.750417091,-0.467606773,1.36390024
5.55669201,-0.820401444,-0.466302972,1.389173,-0.783152846,-0.510399035,1.36924543
5.57632696,-0.852640164,-0.503697738,1.39408174,-0.813745368,-0.549891715,1.3745983
5.59596191,-0.881921264,-0.53798704,1.39899048,-0.842113875,-0.585834057,1.37995868
5.61559687,-0.908143174,-0.568959473,1.40389922,-0.868174012,-0.617998737,1.3853264
5.63523182,-0.931214935,-0.596424082,1.40880796,-0.891837872,-0.646183318,1.39070128
5.65486678,-0.951056516,-0.620211538,1.41371669,-0.913014256,-0.670211538,1.39608314
5.67450173,-0.967599092,-0.640175184,1.41862543,-0.931609161,-0.68993442,1.40147179
5.69413668,-0.98078528,-0.656191936,1.42353417,-0.947526496,-0.7052312,1.40686706
5.71377164,-0.99056934,-0.668163048,1.42844291,-0.960669007,-0.716010064,1.41226876
5.73340659,-0.996917334,-0.676014711,1.43335165,-0.970939412,-0.722208688,1.41767669
5.75304155,-0.99980724,-0.67969852,1.43826039,-0.978241708,-0.723794583,1.42309067
5.7726765,-0.999229036,-0.679191761,1.44316913,-0.982482647,-0.720765241,1.42851049
5.79231146,-0.995184727,-0.674497559,1.44807786,-0.98357334,-0.713148081,1.43393596
5.81194641,-0.987688341,-0.665644855,1.4529866,-0.981430962,-0.701000194,1.43936689
5.83158136,-0.976765881,-0.652688229,1.45789534,-0.975980534,-0.684407893,1.44480306
5.85121632,-0.962455236,-0.635707564,1.46280408,-0.967156732,-0.663486075,1.45024429
5.87085127,-0.944806046,-0.614807549,1.46771282,-0.95490571,-0.638377386,1.45569035
5.89048623,-0.923879533,-0.590117042,1.47262156,-0.93918687,-0.609251214,1.46114105
5.91012118,-0.899748284,-0.561788267,1.47753029,-0.919974579,-0.576302501,1.46659618
5.92975613,-0.872496007,-0.529995881,1.48243903,-0.897259765,-0.539750397,1.47205552
5.94939109,-0.842217234,-0.494935893,1.48734777,-0.871051378,-0.49983675,1.47751887
5.96902604,-0.809016994,-0.456824462,1.49225651,-0.841377674,-0.456824462,1.482986
5.988661,-0.773010453,-0.415896555,1.49716525,-0.808287304,-0.410995698,1.48845671
6.00829595,-0.734322509,-0.372404508,1.50207399,-0.771850163,-0.362649992,1.49393077
6.0279309,-0.693087363,-0.326616464,1.50698273,-0.732157998,-0.31210223,1.49940798
6.04756586,-0.649448048,-0.27881472,1.51189146,-0.689324742,-0.259680548,1.5048881
6.06720081,-0.603555942,-0.229293991,1.5168002,-0.643486566,-0.205724154,1.51037093
6.08683577,-0.555570233,-0.178359588,1.52170894,-0.594801644,-0.150581076,1.51585623
6.10647072,-0.505657373,-0.126325539,1.52661768,-0.543449615,-0.0946058748,1.52134379
6.12610567,-0.4539905,-0.0735126511,1.53152642,-0.489630761,-0.038157312,1.52683338
6.14574063,-0.400748833,-0.0202465331,1.53643516,-0.433564891,0.0184039895,1.53232479
6.16537558,-0.346117057,0.0331444114,1.5413439,-0.375489957,0.074717892,1.53781777
6.18501054,-0.290284677,0.0863310096,1.54625263,-0.315660409,0.130427073,1.54331212
6.20464549,-0.233445364,0.138985348,1.55116137,-0.254345306,0.185179325,1.5488076
6.22428044,-0.17579628,0.190782796,1.55607011,-0.191826233,0.238629813,1.55430399
6.2439154,-0.117537397,0.241404005,1.56097885,-0.128395015,0.290443269,1.55980106
6.26355035,-0.0588708037,0.290536878,1.56588759,-0.0643512973,0.340296114,1.56529858
6.28318531,-7.34788079e-16,0.337878494,1.57079633,-8.033683e-16,0.387878494,1.57079633
"""]
if __name__ == "__main__":
    main()
