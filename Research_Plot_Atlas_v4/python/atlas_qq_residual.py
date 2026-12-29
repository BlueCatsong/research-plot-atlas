"""回归诊断多面板  /  Regression diagnostics   ·   qq_residual
残差、Q-Q、预测一致性
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_qq_residual.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  同方差噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  02  随输入增加的噪声   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  03  少量异常值   /   ember   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
参考入口  https://seaborn.pydata.org/examples/  ·  https://scikit-learn.org/stable/auto_examples/index.html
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
        "palette": "spectrum",
        "rows": 125,
        "cols": 2,
        "seed": 725776047,
    },
    {
        "name": "随输入增加的噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "prism",
        "rows": 180,
        "cols": 2,
        "seed": 843786005,
    },
    {
        "name": "少量异常值",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "ember",
        "rows": 150,
        "cols": 2,
        "seed": 1162614659,
    },
]
KEY = "qq_residual"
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
5.07791942,7.5260064
6.59962625,8.40276268
2.3630134,3.01815303
2.41336149,3.10320203
9.78360033,11.1754977
3.86895219,6.02942485
4.52192576,6.30660753
7.92102721,10.6499087
2.18022164,3.76688195
4.68628764,6.46623101
2.00556458,3.24952012
8.54797477,11.7898904
9.06288166,11.2564664
6.27011687,6.52957711
9.86306792,12.3072238
0.864086591,2.64055505
2.78459706,4.05270425
8.91288389,9.93020887
9.77305963,11.8765618
4.5447466,6.11965164
1.10573914,2.94282967
3.1551807,4.24492617
7.55807819,9.5764368
4.74544324,4.50192052
0.636093276,1.82331547
1.9653593,2.47291305
8.22687426,10.25442
3.44778523,4.26075256
4.87528658,5.60146289
5.60101077,7.10411715
5.91584975,6.67575136
4.40551379,6.35569905
5.04664291,7.24697797
0.852312371,2.28625255
5.79511182,8.39352438
8.14367897,9.47958172
7.09776387,9.99874357
6.13354127,7.24596821
3.94856516,5.02389093
0.698654276,1.77774507
0.551422174,2.1254435
6.09351564,7.22318336
3.70829901,5.44094313
1.57474599,2.62573585
3.3330824,4.15951332
3.72387709,5.05959801
3.38149098,4.56258613
1.86573354,2.2758709
3.17025497,4.68574324
8.6380583,10.2935786
4.36465677,5.47886029
1.70883478,2.72543494
2.62306918,3.03237019
4.75715216,6.54625793
8.75997861,10.5261857
8.31167869,10.0946901
7.88310751,9.33765952
6.23415535,8.30963821
9.83092809,12.5262584
6.18299739,7.14062946
2.58832657,3.40633449
8.74364161,11.3612881
7.44409403,9.5485496
1.77779361,2.74407263
3.57049371,4.82844776
4.17366646,5.6177913
5.77633104,7.49000116
0.822011159,2.05842621
7.84821248,9.65356891
6.88650351,9.76997463
2.27905259,3.55903516
8.56466047,10.16631
0.0239036705,0.561515311
0.209131031,0.468474786
3.51306175,4.79757013
2.05204559,3.22646719
4.78424726,6.09260904
4.56681387,5.23273727
4.64608953,6.2709429
9.08418334,12.2661912
7.50872408,10.0749374
5.07062395,6.78334265
8.23740112,10.7266523
4.98611459,7.29592002
7.37230221,9.84329374
4.52208981,5.05749333
2.87105452,3.17211909
9.87398958,12.4396229
2.36240812,4.23815035
6.18066339,8.44668841
9.02424947,10.3428348
2.56044757,2.79211426
2.36532351,3.76571223
2.33175011,3.30447016
0.770287776,1.92964223
2.26214952,3.30844822
5.08480878,6.28445227
9.14600799,10.9954783
4.01418653,5.5030965
3.70615304,5.29831542
1.95906968,2.73846259
3.89776124,6.49730397
4.92729746,5.77713797
1.02053798,2.17784397
7.99053693,10.1582211
2.39299817,2.63245442
9.41163114,11.4966876
8.45150911,10.2580698
2.10915582,3.2046352
4.52313484,5.33505134
4.28143199,4.34522411
5.22262756,8.03201732
4.45334276,6.95707648
5.7919331,8.29686277
1.26979582,2.21625747
2.34997079,2.46247847
3.57803497,5.57725302
2.32242686,4.61917408
7.97691284,9.77725815
1.7465577,2.82128885
8.03517754,10.2772647
6.07623859,8.16914987
3.75014189,4.76424814
9.74631084,10.8547459
6.02481124,7.77189933
""",
"""Input,Response
4.48485921,5.89793573
7.08591649,8.88371979
5.02483936,5.72440358
5.68400721,5.69771263
9.80349901,12.848664
4.18996154,6.04514611
8.40658921,10.6719348
2.47322497,2.23650029
2.78071562,4.09656302
9.5594501,13.1490815
1.86338921,2.27834207
9.76687076,11.7016428
1.74590742,2.20364028
4.64466742,7.33476599
2.80655194,4.57551918
0.986025668,2.37338187
7.01120093,9.14945245
0.837965014,1.74591824
6.47001959,9.63519967
7.8823414,9.08973146
4.23062433,5.44499677
3.39344832,5.50087363
3.99511421,6.5669975
0.293725731,1.12144461
4.5624924,5.88161696
9.29859762,12.189388
0.23886887,0.960481114
5.09435901,6.36777833
9.59008714,12.7896893
8.51690484,10.9162598
2.22495375,3.21361217
0.345130269,1.15896974
9.75146412,12.3926724
1.61605305,2.60813971
7.5239023,9.1918159
2.97008177,3.43928497
0.454702191,1.6160577
0.3859877,0.78882614
8.55771489,8.91904031
4.07353028,5.3549034
6.58925533,7.27930748
2.04904414,3.0135856
1.58828902,2.42815412
3.90507062,5.52259159
6.87804084,8.23098832
0.247162476,1.05047901
6.73694373,7.13524632
0.354131712,1.03235949
6.89559152,8.10259324
3.4004985,4.42018709
1.42712776,2.60749178
7.38817097,9.11835865
4.05786768,6.88954472
3.51716328,5.27708158
1.73470091,3.19548264
4.15723238,6.0824768
4.17126589,5.74774651
8.05172254,9.79406554
2.049147,3.08047165
6.72553169,8.16544488
3.32686154,4.60056151
6.59440278,8.46880809
9.99009473,13.8140363
9.68181094,11.0503519
6.18375966,8.6364004
8.78050068,9.98862297
0.846431511,1.58867797
1.51930134,2.37471249
2.34148128,3.10936917
6.19859393,9.96224505
6.39732637,7.04059219
2.94133567,3.40774952
4.76899453,4.33524507
3.36158751,4.7801486
3.33550664,4.07939768
5.37212264,6.18775745
6.5521141,5.88258624
8.00674982,9.30761507
8.62517791,10.6240672
4.94425493,6.28912068
1.47392742,2.81623907
1.41784361,2.21235548
8.04593997,8.96634577
5.68743785,6.0990712
1.7543049,2.92116633
6.88890806,8.7166426
5.69143335,6.91936301
2.03449658,3.2819216
1.75760577,2.59780817
2.37061843,3.15695807
3.23361163,4.94574207
8.12391335,11.2226968
0.780148252,1.46101729
5.13590925,5.49500663
7.73411069,7.52072729
3.51651171,4.52962107
2.17879323,3.16930231
8.02119145,7.99896737
0.927413925,1.99918423
6.0991122,8.27029006
7.90136701,10.8408048
3.66802864,5.71177537
6.45989851,9.27223769
0.778221187,1.53005479
5.23261542,7.35369469
9.74647951,11.6471886
3.37564414,5.74169891
4.98991897,7.47444772
1.09357426,2.31277554
6.34687292,8.48001294
5.41700644,6.60906648
2.27896672,2.95654023
0.569782922,1.78509502
4.9189418,6.33511421
7.33900666,8.67713994
6.02025861,9.11605562
7.19201465,9.71732561
9.96852898,13.0164251
4.46670256,6.57981173
0.369283768,1.00360734
2.54817144,4.08949005
8.64552974,9.58716327
6.82155344,9.12158175
5.23466274,7.02904473
1.68461891,2.54641472
6.52593396,8.34968284
7.94729522,9.39688252
3.1460924,4.04269561
0.594211093,1.22184434
5.45407174,4.68694236
6.80129557,9.23256311
6.22774417,8.80479608
8.11377147,11.1145398
4.51142653,6.88129399
2.5235672,3.33866652
2.77545755,3.14653648
7.41362923,10.8217362
5.61070109,8.43700292
3.78613041,4.83332207
2.88533172,3.93380259
7.60294404,6.8119389
5.54404672,5.72714098
7.28397741,11.3867419
3.82701612,5.56699084
7.57364962,9.49817041
7.101217,6.87823508
0.175775012,0.984181258
7.79165015,11.4351996
6.54992949,6.82587812
5.57269708,6.39596043
6.71239246,8.68166667
7.09045257,8.57880729
0.838499733,1.63945868
4.77610912,6.55944762
8.89173292,11.9525932
9.69587199,14.6894115
3.77177421,4.86509581
9.29272232,8.24045847
8.80282066,13.3592679
1.46052692,2.70856142
5.76681201,6.74699459
5.74062055,8.52231133
9.20708557,11.8472665
9.23633746,10.5879452
5.19496507,6.72421825
5.71557744,6.65863613
3.91095093,4.58155435
8.72640357,10.7522932
1.01974098,1.79008839
8.69505392,10.5543811
8.84086224,11.7823503
8.41810537,10.106333
3.57569417,3.95243833
5.77498422,8.59216852
1.50469519,1.55748618
1.73430327,2.61968236
6.68950954,8.29282214
1.5394489,2.71286088
7.02711716,8.20002849
3.20619333,3.45827392
""",
"""Input,Response
9.72476122,11.2350934
8.67062648,12.638318
1.25807647,2.08180422
1.38979453,0.777587097
4.37837395,9.37545626
9.91379606,11.2540491
3.4868897,5.8085262
1.6287098,2.34121169
7.05496313,4.28003783
2.86777885,5.01200425
6.88550749,8.32641174
1.10146319,2.80571895
3.94377186,5.65729104
1.17442286,2.4295661
3.04956214,4.27474842
5.14123752,5.281679
8.18406027,11.1450816
2.94780079,4.01882144
5.41587463,10.7771977
6.96182455,8.28934345
8.9823312,10.6489868
3.49399689,5.12975643
7.23398686,9.75739721
6.11463596,8.19408766
7.2174322,9.15670632
4.27926308,6.56889054
4.82286405,5.64321904
5.02851685,6.17130198
3.54920089,5.04457512
5.38377411,7.5043441
5.44547707,8.32447091
5.15579524,6.69563041
5.21647376,7.60356191
8.62510513,10.9561318
5.6129126,6.37774152
0.190760873,0.873130269
5.1595691,6.3713482
3.89157284,5.69961646
9.28295621,11.6028803
8.24361074,10.8150927
9.3486154,10.8782238
9.50718257,11.2598656
1.08887423,2.50672312
3.70551121,5.4869965
7.64894236,8.52815276
1.91588583,2.84351923
2.69016999,3.67229174
6.09859438,7.56127247
1.6491021,2.48557793
9.11488201,10.1035699
6.05833918,7.38499409
2.37828992,2.18799882
4.11574207,5.343106
7.92447876,10.2859101
5.20636036,6.98066097
2.72582572,3.11924014
7.02220302,8.71028184
3.7200752,5.77860947
3.5696022,4.84712742
1.61810769,2.40257956
5.37125834,7.8261304
7.75267882,9.66990661
4.82302846,5.4988158
0.583939615,0.777469806
2.9836787,3.65853306
5.07433141,6.34139893
8.27569264,8.97735153
1.92208449,2.49885203
2.56521715,3.25177161
5.15487573,6.04022874
0.401856378,1.7492822
4.19022081,5.31104181
3.03644832,4.16231541
9.93332057,12.2460335
3.19300788,5.36859314
0.745289043,0.948460483
0.727760933,1.72415567
4.69364368,6.36624553
2.43978107,2.89269329
2.16493157,3.33092664
4.66499324,6.00504825
6.47746116,8.25199403
1.8591755,1.43449764
3.78925682,4.32606196
8.60893391,11.2726921
4.26897267,5.8312425
9.36633364,11.0053544
7.27431256,9.26225173
0.376087991,1.14633989
3.13691725,3.17391233
3.10754339,5.31632463
0.815365861,1.38730073
2.8576916,3.78696489
7.40806029,9.28352016
8.5106677,11.5531428
9.7289209,11.6681044
0.636286669,1.48192187
2.64917928,2.44463894
0.361833289,1.0428869
6.96409458,8.88184065
8.23791168,10.8670368
5.40789868,7.62920599
2.92443853,5.49491634
4.18946909,5.93339434
0.833606207,0.405946917
3.45624303,5.01821255
3.29054973,4.25828672
9.10811647,11.4213086
5.25523688,7.25334796
1.29742855,0.534311844
4.49388893,6.77083242
8.26573268,11.2175527
7.435227,9.32371313
5.4764313,7.97422113
6.42438143,8.02126646
4.42202955,6.34869091
7.23900591,8.46327206
1.68566128,1.52050644
2.2402415,2.68652403
7.85689396,9.28738564
2.78610777,5.23834661
0.193639017,1.02479087
2.04802261,3.09966471
0.882554733,1.06944367
2.10511441,2.38490358
8.42186931,11.1785922
4.57901912,7.15631294
8.84018096,11.3776945
5.02384077,7.87888295
9.99355977,13.3970727
9.39857786,11.6196369
6.08757461,7.14840837
5.8217102,7.73025235
0.9594129,1.70766115
0.650343994,1.3728287
0.1798707,1.99166155
3.48416295,4.7380064
6.31191796,7.7981077
0.667499777,1.48228009
8.38355431,9.88762594
6.67628848,8.80805675
5.47443714,5.92148437
1.62143881,1.53143679
5.86682473,8.07594573
7.16125382,7.9579091
6.61141512,7.99852218
5.65656536,7.1456372
6.08570742,8.23765531
1.32976233,2.88038337
6.75732547,8.80948884
"""]
if __name__ == "__main__":
    main()
