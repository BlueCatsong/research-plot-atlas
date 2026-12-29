"""回归置信带与预测带  /  Confidence and prediction bands   ·   pi_ci
区分均值估计和单次新观测的 95% 区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pi_ci.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  同方差噪声   /   tide   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  02  随输入增加的噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  03  少量异常值   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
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
        "name": "同方差噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "tide",
        "rows": 125,
        "cols": 2,
        "seed": 73217085,
    },
    {
        "name": "随输入增加的噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "spectrum",
        "rows": 180,
        "cols": 2,
        "seed": 492070279,
    },
    {
        "name": "少量异常值",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "prism",
        "rows": 150,
        "cols": 2,
        "seed": 1783846161,
    },
]
KEY = "pi_ci"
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
        x, y = D[:, :2].T
        fit, e, lev, sd, q, mu, se = regressFit(x, y)
        if KEY in ("regression", "pi_ci"):
            t = tcrit(len(x) - 1)
            a.scatter(x, y, c=[P[0]], alpha=0.48, s=20, ec="white", lw=0.3)
            if KEY == "pi_ci":
                delta = t * sd * np.sqrt(1 + se**2)
                band(a, q, mu - delta, mu + delta, P[0], 0.115).set_label("95% prediction")
            delta = t * sd * se
            band(a, q, mu - delta, mu + delta, P[1], 0.30).set_label("95% mean CI")
            a.plot(q, mu, c=P[1], lw=2, label="OLS fit")
            legend(a, 3)
            axes_label(a, xl, yl)
        elif KEY == "parity":
            pred = y
            a.scatter(x, pred, c=[P[0]], alpha=0.66, s=22, ec="white", lw=0.3)
            limits = withPadding(np.r_[x, pred], 0.03, 0.03)
            a.plot(limits, limits, ls="--", color=P[1], lw=1.5)
            a.set(xlim=limits, ylim=limits, aspect="equal")
            axes_label(a, "Measured", "Predicted")
        elif KEY == "residual_model":
            a.scatter(fit, e, c=[P[0]], s=24, alpha=0.73, ec="white", lw=0.45)
            a.axhline(0, c=P[1], lw=1.2, ls="--")
            axes_label(a, "Fitted response", "Observed - fitted")
        else:
            a, b, c, d = panel(f, 2, 2)
            f.subplots_adjust(
                left=0.107, right=0.96, top=0.924, bottom=0.098, hspace=0.70, wspace=0.33
            )
            a.scatter(x, y, c=[P[0]], s=16, alpha=0.65, ec="white", lw=0.25)
            a.plot(q, mu, c=P[1], lw=1.65)
            axes_label(a, xl, yl, "a)  Linear fit")
            b.scatter(fit, e, c=[P[0]], s=16, alpha=0.67, ec="white", lw=0.25)
            b.axhline(0, c=P[1], lw=1)
            axes_label(b, "Fitted value", "Residual", "b)  Residuals")
            if KEY == "residual_board":
                rs = e / (sd * np.sqrt(1 - lev))
                cook = rs**2 * lev / (2 * (1 - lev))
                j = cook.argmax()
                c.scatter(lev, rs, c=[P[0]], s=17, alpha=0.59)
                c.scatter(lev[j], rs[j], s=49, ec=P[1], fc="none", lw=1.45)
                c.axhline(0, c=grey, lw=0.9)
                axes_label(c, "Leverage", "Std. residual", "c)  Influence")
                d.vlines(np.arange(1, len(e) + 1), 0, cook, color=P[0], lw=1.1)
                d.scatter(j + 1, cook[j], c=[P[1]], s=31)
                d.axhline(4 / len(e), ls="--", lw=1, c=P[1])
                axes_label(d, "Observation", "Cook distance", f"d)  Maximum at #{j+1}")
            else:
                v = np.sort(e)
                z = stats.norm.ppf((np.arange(len(e)) + 0.5) / len(e))
                c.scatter(z, v, c=[P[0]], s=14)
                c.plot(z, np.polyval(np.polyfit(z, v, 1), z), c=P[1], lw=1.25)
                axes_label(c, "Normal quantile", "Residual", "c)  Q-Q plot")
                histSeries(d, e, 15, P[2])
                axes_label(d, "Residual", "Count", "d)  Residual distribution")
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


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


def withPadding(arr, lo=0.06, hi=0.12):
    y0, y1 = np.nanmin(arr), np.nanmax(arr)
    span = max(y1 - y0, 1e-8)
    return y0 - lo * span, y1 + hi * span


def regressFit(x, y):
    n = len(x)
    v = x - x.mean()
    S = v @ v
    b = (v @ (y - y.mean())) / S
    intercept = y.mean() - b * x.mean()
    fit = intercept + b * x
    e = y - fit
    sigma = np.sqrt(e @ e / (n - 2))
    lev = 1 / n + v**2 / S
    q = np.linspace(x.min(), x.max(), 181)
    pred = intercept + b * q
    se = np.sqrt(1 / n + (q - x.mean()) ** 2 / S)
    return fit, e, lev, sigma, q, pred, se


def histSeries(ax, y, bins, c, density=False, alpha=0.78, horizontal=False):
    counts, edges = np.histogram(y, bins=bins, density=density)
    q = (edges[1:] + edges[:-1]) * 0.5
    w = np.diff(edges)
    return (ax.barh if horizontal else ax.bar)(
        q, counts, w, color=c, alpha=alpha, edgecolor="white", lw=0.65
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
SAMPLES = ["""Input,Response
7.52899444,9.28322906
7.37877649,9.67544592
5.80780523,7.59787096
3.75968604,5.01129102
1.56583808,1.82784446
8.95799945,11.4011047
7.56400325,10.8022355
4.58019164,6.83630163
5.23641937,6.57263012
8.0443251,10.3497987
0.340219014,1.37012412
1.31573228,1.46199158
8.378855,9.46298391
6.12428456,6.46607157
7.74037799,10.0493455
7.77257409,10.3618921
9.74092798,12.591783
8.6967797,9.86494867
6.18687883,7.60551621
4.74093637,6.73714763
7.47819409,9.86669718
4.7949132,6.59837114
2.25896837,3.73744413
1.29954518,2.69645365
3.46104817,4.13426983
9.00734979,11.8084013
5.9798023,8.73953883
1.39262063,2.48939649
4.20169537,6.61081883
5.21845755,6.92370336
0.6150316,1.27517207
8.45733239,9.60467898
3.16748467,4.81007023
1.79484329,2.97470724
4.3282978,5.57949854
4.70995418,4.34986991
9.68750412,12.3349944
7.28649599,8.49721698
8.91400888,11.3263319
3.67192254,4.88246653
9.47334127,11.7980615
8.08859794,10.886504
1.04959211,1.62348598
6.64615974,8.3223435
7.30337369,9.23746995
4.56591357,5.98263225
6.78123152,8.90921373
0.797800519,1.41339178
5.47117897,7.46364584
1.54964984,2.95932134
3.5663006,3.53349329
7.48579683,8.61706949
7.45288861,9.09478692
8.66806108,11.3155001
7.74766377,9.85369514
4.96471317,6.45014652
2.02947055,2.72600608
8.38144967,10.094349
4.10575614,5.5870751
6.98630091,10.657382
2.77819549,4.48265205
7.72732663,8.25990479
7.08189658,9.58003242
2.36386145,1.86399898
8.66444174,10.6542022
3.17149874,5.5766578
2.34174227,2.53738539
6.09408381,7.60841807
5.26100382,6.59453908
6.44904711,8.04698719
1.05531395,2.4571446
0.817668524,2.40213174
8.72762978,11.2082299
3.01372293,4.76911839
8.4896322,10.793034
4.77650449,7.6515055
2.59353696,4.16413838
1.06870314,2.97397447
7.89127179,10.0210239
3.38592345,4.64199257
6.0458217,7.65347794
7.69643759,9.57565933
4.59566845,6.47825133
6.85286812,9.40545829
3.45593809,4.32003686
8.99240403,11.566632
9.35315184,11.4389387
4.49824992,5.46360036
6.56091053,9.46096279
2.35009247,3.87917248
5.45604474,6.89474599
3.24168482,5.24544054
8.02801573,11.1037529
2.42117302,3.5575235
2.57342593,4.69438932
5.94653363,8.31778927
5.88879726,8.63191345
9.10728835,11.2155185
7.22969032,10.3104776
0.418697646,3.71540747
4.28436135,4.03658205
9.77215963,11.0327527
6.04495668,6.92046658
5.99007122,7.39260345
5.47436834,6.20653248
5.700811,6.43197356
1.71771446,3.44944021
0.322111874,1.09277121
6.76528814,7.76873323
8.85385322,11.4239726
7.94117003,10.6527828
3.10406451,4.6358599
2.0275949,2.94210242
3.26937963,2.8607778
5.46665779,8.3399578
7.04051144,8.11190291
3.44420224,4.92324073
1.14286097,1.46637198
6.0840338,7.1892838
0.519861007,0.837885299
3.27799201,5.75969339
4.76404318,6.32529107
4.75073012,6.53731967
5.60539661,6.23496104
4.62187406,4.92226752
""",
"""Input,Response
9.74379048,12.202713
6.16014376,7.42767081
5.41079738,7.86109211
8.2427707,9.67749729
7.55262378,9.90781739
6.75256077,8.03823845
5.42007048,6.36485065
5.13697374,6.60182097
7.91600147,10.4492954
2.60609008,3.44373155
1.11980134,2.83069751
9.82905303,11.3358909
2.92281512,3.6606994
9.26221052,9.30786019
4.26418392,5.81460366
5.42063617,8.73737139
5.56353127,8.94647496
4.15136151,5.06411913
1.8892111,3.45958114
3.54642922,4.11032886
8.17456234,9.6257824
8.88919572,12.2718705
2.55139786,3.37453856
5.45912388,7.56907988
2.49823369,3.6836198
3.77937721,4.10616887
3.80058392,3.91775743
1.96186048,2.36524358
0.802779854,1.80510682
5.85543396,10.0048574
5.03346512,6.18926886
2.72600711,4.1541358
3.1994162,3.94652477
3.18141805,4.43689006
3.38620915,4.97199431
7.13419404,6.05126095
9.06972122,11.4668374
4.63124778,4.96669347
7.58450252,9.88947154
3.45622647,5.77751184
9.50714116,12.1976055
4.91734795,6.29791319
4.30931912,6.03769544
6.37947968,6.12339444
2.6329587,4.24093222
0.26263383,1.00283756
5.09885066,7.0716411
3.4187625,4.28190472
5.31624669,6.44733941
2.80949551,3.24691972
6.88865722,6.43388808
0.23751797,0.686288451
3.19005845,4.86285803
4.63162399,6.58169365
2.13485795,3.28570399
2.04027954,2.55229263
7.98089478,9.95402443
3.67394186,4.60642488
1.16154094,2.8905991
7.82931261,9.17909968
0.813070519,1.97047457
8.82225475,7.07006058
9.96323788,16.0941988
3.71991717,5.81293083
7.67826808,8.07947139
4.28103322,4.77206358
2.39227743,2.2527306
1.76421139,2.79420434
4.79248603,6.41106778
8.91471531,11.7141666
8.74392851,10.0235418
7.42751616,6.9284132
1.21402396,1.61374985
4.19805895,5.95332706
3.15032877,5.19915738
8.33237108,9.89081131
3.93428545,6.05554505
9.70082454,9.73702123
2.24961032,2.84834258
9.89876474,14.6725936
1.78921783,3.24430415
3.29852251,4.01363356
6.15549108,8.49039611
3.55400058,5.47099063
5.68327372,8.1194425
4.52641367,5.57126061
0.323507474,1.01474777
1.45065924,2.7440256
4.92424566,7.31505492
4.15328477,6.00645971
2.24881853,3.39404482
1.18178222,1.87988359
9.23079515,10.8668419
4.7594021,4.97683695
1.26513839,2.24190532
1.45086009,1.73755745
5.2105047,5.87188336
6.25909662,9.03808775
6.33506103,8.56503409
9.95407372,13.2077936
9.94283454,13.3690727
2.64081737,3.49931591
7.25652401,9.62149838
2.53335505,3.44138016
4.03889599,5.90104297
7.29301981,8.97160981
7.08234063,9.64323314
2.15718816,2.86630225
2.48351389,3.36259896
7.40118652,9.6325766
4.30994957,6.11728348
1.89025589,2.8505351
7.97287702,9.9270458
9.79337094,14.8677873
4.08123072,3.76557673
3.34482602,4.66795934
7.88918591,9.33773422
3.00672633,4.07076051
1.94340732,2.49453113
5.25373734,7.8196162
0.268666182,1.18430413
9.96330219,14.4800225
0.816173953,1.4566014
5.53348444,7.43949652
4.74273931,4.08463853
2.4204647,3.39062867
1.2496198,1.84906494
8.43734044,11.7162036
1.20627737,2.34106227
7.15827235,8.99301947
7.39209541,10.5100116
9.32498524,10.7555952
5.42564831,5.85346709
6.94269823,7.44810352
4.08845121,4.73218351
5.62078403,7.63743416
0.589151158,1.33675912
1.84405356,3.09551361
8.84650384,9.81261217
0.71644475,1.66517168
7.20471615,8.90836679
2.49106132,3.37591831
7.43034786,9.76410587
2.12058191,2.76575312
8.76609281,11.6602979
8.75177826,9.56486823
4.86514005,6.3575021
8.87738708,12.4031736
4.60101264,6.00169345
1.20909975,1.63501445
0.0788042715,0.654543098
3.01699109,3.92207755
9.92373014,9.93618306
2.79749152,5.08777973
6.33203007,6.84195177
1.52128784,2.52102056
6.3937744,7.67687771
2.93745645,4.40652885
1.40499936,2.19565732
1.8775296,3.455503
9.34883353,11.0336738
9.88001832,9.0972407
1.08653805,1.70161527
4.36027782,4.68763704
8.87735419,13.4387406
5.05453403,5.41597629
3.2043245,6.4009493
2.41163129,3.04974214
6.09379475,7.21910863
7.99963005,9.32347316
2.22316938,3.41048686
8.4566432,10.9499555
2.31198338,3.05856777
8.85565531,11.4304802
9.36844263,11.9158072
5.72791769,7.03988112
2.49319041,3.65888792
3.63666908,5.4700696
2.50770865,4.38979273
4.37643907,5.81525104
""",
"""Input,Response
3.4964841,4.94316687
0.439224683,1.11091435
4.59866209,5.30059042
4.91119855,5.37453062
8.00102143,14.2344792
0.966058005,1.37152798
1.51307056,2.32724536
3.70059964,4.72419162
1.53727826,-2.21332793
0.489423992,1.21626371
5.70033126,7.8280994
1.80721158,4.16027563
0.143632375,0.746057668
5.61540348,6.59550335
7.23837688,9.42047611
6.03471362,7.82261741
1.59662751,1.68242335
2.12842649,2.85097218
4.39628087,8.44973901
5.19760085,7.64020746
1.99242517,2.90930715
5.96217315,7.18339922
8.02513928,9.39504203
1.57299308,3.04220543
5.78410194,7.64078323
9.10755653,10.2879357
8.95563751,10.138021
5.72631729,7.28075101
6.65902869,9.94831188
3.45758253,4.01658678
5.983914,6.89880977
6.12522657,8.69098524
9.96852138,12.3997653
7.69884717,10.608453
5.51727842,7.38418422
6.85981206,8.58813569
8.71055955,9.94726945
0.420626233,1.16015728
0.947594968,1.60645182
0.308358361,1.11574515
9.15027642,10.2313843
4.65003845,7.22585536
8.39947738,8.91213073
0.254254909,1.68395042
5.32039104,6.43144696
6.22253845,7.92847898
5.723668,8.2830705
2.65709268,3.39612155
1.57460044,2.60925442
6.80680727,9.24901193
5.06767064,6.34501682
0.31553439,0.836929679
1.0697993,1.68113609
0.858907903,1.70751508
4.85446103,6.22656283
5.23153671,7.37122493
9.53344302,11.6152948
5.71898832,8.54130787
3.60222362,5.97646912
4.20770019,4.70681445
7.68593231,9.12612608
9.37693919,10.0479431
8.09849545,9.95719929
1.94687975,2.89102956
7.19063104,8.6348055
8.41218444,11.1862663
0.439698253,0.592315511
2.28020777,3.24001534
3.09922324,5.37560822
7.72917418,9.33904094
5.19768872,6.69803937
5.41543625,6.35577009
6.65902675,8.22709079
8.48180204,10.5415445
5.93013193,7.08704682
6.66291209,7.77658352
0.093441274,-0.150972844
8.63779954,11.0860278
3.98501803,5.50949298
1.20316127,2.67641526
0.738194655,2.24014402
7.35917924,8.48900402
5.03044825,6.51210601
2.57585419,4.61276577
4.62105067,6.33394984
4.07698542,4.65244993
0.329902991,1.00954754
5.53044212,7.07802784
6.8866832,7.55575967
5.88278994,6.60359376
3.90130995,5.50528689
9.8262514,13.908132
4.15980847,4.95403788
8.55195983,10.1017602
4.15484162,5.41478099
0.0742936888,-0.44506741
6.13289569,6.71747539
2.32555405,3.55642016
7.42256195,8.98581198
3.26937611,3.84427982
1.18132563,1.3277945
7.57993816,9.00109479
4.77529347,5.24911408
6.37725003,8.55478258
2.37328606,3.05545458
7.6311948,8.79278071
1.93900572,4.3881637
8.17121574,9.51506466
5.36960769,7.68941972
1.15818939,0.788864419
9.62037161,12.4633163
4.87364218,6.16824506
8.97180137,10.5696895
8.05354645,10.708968
8.46456124,10.7806959
6.26292247,8.73076121
6.52730937,7.99666241
9.89794046,12.1728832
0.417548961,1.80208948
8.09571028,9.83879646
2.6993086,4.2715156
6.26605026,6.52526997
5.82900357,7.48291026
6.90758295,9.45271393
8.70305379,9.80898577
9.8332645,12.399414
7.51409083,9.99097204
6.39576685,8.46574764
6.33042227,8.06005594
7.95808654,10.8560142
2.74900045,3.3579528
0.475012212,1.82825915
7.4109447,8.87498909
6.29792005,8.24625611
7.44639001,9.54013634
2.01582365,2.69915223
1.87237392,4.15953465
9.84167341,11.7625534
2.42741457,3.44397087
0.869247092,2.59834323
7.22276273,8.47866209
8.34208619,11.3643835
7.00854527,8.27734078
1.0157758,1.76350923
7.96002269,8.47936061
3.73510795,3.99986889
5.7298461,7.03037308
0.099204959,1.18570819
6.95390774,7.64091936
6.41728871,8.53979925
"""]
if __name__ == "__main__":
    main()
