"""回归影响诊断四联图  /  Influence diagnostics   ·   residual_board
核对残差、杠杆值和 Cook 距离，定位高影响点
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_residual_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  同方差噪声   /   ember   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  02  随输入增加的噪声   /   mineral   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  03  少量异常值   /   thermal   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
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
        "name": "同方差噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "ember",
        "rows": 125,
        "cols": 2,
        "seed": 2045819719,
    },
    {
        "name": "随输入增加的噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "mineral",
        "rows": 180,
        "cols": 2,
        "seed": 1626991357,
    },
    {
        "name": "少量异常值",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "thermal",
        "rows": 150,
        "cols": 2,
        "seed": 402578027,
    },
]
KEY = "residual_board"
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
    figsize=(9.05, 6.3),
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
3.65469809,4.46380223
4.8676926,6.61255059
2.26000151,4.08003652
2.1707603,3.50045562
9.15188917,11.6009964
7.07864564,8.70693061
2.35215741,3.73145688
2.76378531,3.44339905
8.330594,11.3312742
6.45289222,7.52399105
8.59079328,10.6809031
8.75624609,11.2366174
5.1698937,6.96832073
6.45945392,7.6620058
6.134891,7.70386898
6.08758697,7.64651826
8.93893388,11.4925683
6.320642,8.47439288
9.9951292,13.0529341
9.51691673,11.69365
8.05111046,9.98434293
2.96002711,3.41163667
1.38516502,2.4763496
8.49625994,10.582944
2.47415132,3.78019568
6.80006214,8.50190387
6.99454659,9.67430123
0.990275553,2.25600217
8.81363568,11.2657455
1.64295509,2.39657461
0.938820363,1.18763009
6.3901858,8.48551746
5.76468197,6.0036142
3.67209839,4.76216992
0.236070954,1.45055252
3.11924352,5.31808591
9.3881046,10.7130931
8.45199126,9.56653423
9.3386447,12.3711434
7.66582953,9.49579821
6.19791433,6.72090559
7.10425432,8.84051714
5.05737846,6.45538666
7.82166828,8.34583341
3.54382233,3.61245462
6.87171616,7.43876147
5.18601924,7.45121096
1.50810324,2.6572702
8.03169537,8.88336407
1.7996451,2.05132664
2.93472855,4.72582515
9.0374952,10.8477672
5.67411725,6.82116887
3.51180967,4.27956621
7.74754748,8.97828203
7.55199945,10.6402864
5.01612831,5.87846453
6.74756023,8.85933262
3.77773859,4.87304708
8.27955721,10.0448195
4.64311061,6.26304493
8.78301063,10.3761406
4.06344915,5.93166881
0.737198907,1.38046488
1.43094238,2.65145786
6.33981988,8.78637499
5.15615925,7.12454336
3.27458245,4.70449116
8.53309936,8.37814599
5.1031595,6.5107302
5.90564138,8.38626206
6.72234516,8.87842949
8.7226935,11.3570392
1.6975169,3.05037566
9.53219885,13.1176185
7.16018404,9.34594973
4.02443151,5.41256514
9.05082543,10.618845
8.26838261,10.6860999
2.18478281,2.21617713
6.84212795,8.85006123
7.12297476,8.64523164
3.26225743,5.29614514
3.07429559,3.72775062
9.01054299,11.0746428
7.1150136,10.0415533
7.50935706,9.52851819
9.18474817,11.2690338
3.8091453,6.0620162
4.51094361,6.64052895
4.26292959,6.71892154
2.03810187,3.0589391
8.57715451,10.9161825
1.29953965,3.03320388
1.8536555,3.83535526
2.33150695,3.44034282
8.78644515,10.7903421
6.9935011,8.82853586
5.80815864,7.64230832
6.95040175,8.98304033
9.91920757,11.6615007
0.30309282,0.64960157
9.14472697,11.5691979
5.31672536,6.0297432
5.67159805,6.88648888
9.48990844,10.7590857
7.39528654,10.0290016
0.700875558,2.49386664
6.78480561,8.64855962
0.333014311,0.972662096
6.00394652,8.45334829
1.18295045,1.05920516
3.5988617,5.28072524
5.43497868,6.66686621
2.18214141,2.23752134
7.17595906,9.33769494
7.14539856,10.0568559
5.25605324,6.07093425
3.1549273,6.03791813
3.28282136,4.70331904
5.08860031,5.94918086
0.615759357,2.55894055
3.60055706,4.0098501
9.94494191,12.4468496
3.55178373,5.50466669
""",
"""Input,Response
0.753252627,2.12946354
8.28764009,10.452014
3.67790837,4.37222088
9.05934501,13.0090711
7.54518562,7.96733353
8.77319424,10.6633708
4.92903811,6.15251379
1.56023045,3.12724537
2.03405567,3.0834097
0.360033149,1.40854868
4.707494,8.603848
8.50036802,8.64622774
3.53377426,4.36191736
3.2407967,5.45544486
2.35347757,3.71729516
9.98898603,10.8564583
7.09036594,6.37430406
3.24773066,4.7752483
5.6121676,6.78131781
6.14713262,7.04970122
3.29662548,3.16078209
6.26361229,8.22366872
2.62598436,3.41052696
6.91246512,8.44523698
3.63123291,5.07071144
2.32414388,2.96654322
1.19241249,2.49705384
4.90409401,6.86746317
0.446403186,0.746257622
3.57613689,4.14716129
6.19901709,8.40075542
0.360873827,1.24187885
1.97299666,3.04443176
5.1355689,4.91773954
1.53466638,2.0930798
1.34105067,2.49787829
3.8882332,5.53065284
5.69883651,7.59079943
8.69395549,10.8366158
6.11403783,8.09503048
5.39839437,8.55933909
6.78374095,8.6921376
5.33968963,6.75583946
8.9118802,12.1188615
9.20695133,12.7690271
5.9479913,6.39002221
0.255859306,0.765908171
3.53785068,5.75104452
2.71892405,3.86363282
7.79260801,8.08700585
8.55021582,9.08352387
9.24472698,11.6763076
9.91664257,10.2088543
6.72570549,7.24884028
3.12609443,4.70043956
5.14138228,6.57521645
5.25600715,5.90252584
7.74916626,8.6248843
2.69707938,4.09324629
1.68815973,2.71244924
1.98377921,2.28538331
1.97617539,2.61321289
2.8650658,5.05766829
7.12454367,7.62423916
2.22171374,3.58610007
6.45527454,7.97770884
4.30003069,6.46140034
4.88913691,5.71579377
1.80664862,3.54940013
6.44412381,8.25743783
8.79431715,9.29723308
2.4398506,3.98911277
7.15326381,9.72178643
0.101087286,0.677107316
8.39355064,11.2282731
1.63011298,3.22026244
8.1250598,10.1691046
8.00545675,8.88494116
2.59439177,3.81161626
1.35975533,2.87421829
8.9323725,9.85411133
5.44723949,7.63436294
8.81951769,8.23475442
7.06745603,8.46171924
6.01081086,7.18315947
3.39673437,4.63977813
9.12722077,13.150886
8.55441086,9.60982217
2.71716108,4.71210156
1.56173241,2.79787883
5.73513926,5.44866459
0.794349794,1.73999678
2.31669572,4.09075656
9.04751678,11.4490983
5.67188869,6.29149047
5.78208714,7.2447721
3.51997686,5.01393059
6.21544239,5.7438473
7.36273482,9.90604924
0.457938191,1.37117482
3.25762742,4.79895698
2.15802051,2.99558807
7.58184969,8.48041803
3.72594865,3.67536163
7.17608518,8.69984472
6.81303825,8.67259214
6.79060087,6.96336564
8.40847687,12.1182273
9.32826292,12.6455206
6.51032249,9.31016295
8.10482721,9.44379029
8.4673494,12.3153038
1.0945752,1.79261385
4.21397515,5.53077779
2.21554117,2.82773794
9.66999782,12.845721
4.54714301,5.67697125
1.67053821,2.70344933
1.810468,2.74832097
5.19599656,6.12505045
6.64530154,6.57415666
5.14210841,7.31974458
2.53395315,3.99278461
4.5681334,5.24719164
3.11235161,3.94514042
8.71612977,9.03421258
4.43083018,6.57124617
5.17334287,5.67852404
9.0624215,10.8935305
1.55074128,2.75708666
3.62551088,4.73555712
0.632653445,1.40114652
9.74084711,10.4839278
6.46067252,9.50256777
8.35427078,10.5604054
9.33974163,10.0180224
3.81719434,6.98172191
0.204366125,0.86315906
0.886818641,1.51630306
8.36121507,10.2445655
8.85035555,9.89633313
7.86339998,10.8016769
4.33558395,5.90298231
6.24660949,6.63031673
5.00415277,7.03964071
2.2508797,3.75073563
0.905288166,1.61965697
2.50309964,3.38669506
9.82631995,13.3489123
0.146411209,1.07514138
0.995706347,2.06210789
3.07052907,4.51745771
1.63602114,2.55559228
7.37044697,8.14504254
4.97962732,5.89731132
1.62340996,2.80751225
1.50035857,2.30347234
2.38418986,3.14409698
4.64517968,6.01256221
4.73306252,5.87151914
9.92443787,8.28973616
6.59665609,8.56053267
5.36360255,5.08837034
5.60840795,7.62669133
9.45574242,13.4483727
9.38373805,11.1179646
2.85786687,3.97907263
9.139663,11.924365
5.43838059,7.75452293
1.24885034,2.28014511
7.80895265,10.6904377
0.411210099,0.880005121
4.66524092,6.05448322
6.51620143,7.57578095
9.30008129,11.6463387
0.777093386,1.26745488
5.34794354,6.83844507
2.58719542,3.51868175
6.1045988,6.96696125
3.42673315,4.66404185
""",
"""Input,Response
1.2873204,2.68130073
2.12473845,2.31311461
5.5067107,8.50454054
7.72815734,8.06539556
7.57616091,13.0241718
7.11282551,10.1841529
2.01779346,3.16383803
9.92966302,12.7334568
7.78799847,6.38540628
7.34034425,7.81959796
3.90418621,5.28666331
8.5690961,10.1932226
6.6036944,8.26981597
4.72685496,7.01114103
0.751660211,1.68060617
8.87598423,11.1163436
8.90898199,10.8399167
1.6344774,2.4002337
2.39818512,6.48336474
4.50057913,5.69673175
2.49871781,5.07548818
1.00212309,1.4927466
7.86278671,10.3362573
8.87790937,10.9790013
7.87303278,8.85430051
0.208988582,1.41361476
1.81315672,3.3372443
5.92643533,6.68557208
1.84565955,2.71938604
4.31331285,5.42169585
3.83107037,5.38859567
3.74057791,5.37722538
8.73866364,10.3372809
9.86895422,12.2620489
6.80732629,8.94634694
6.0445917,7.90196067
4.71699787,6.54092558
3.24611489,4.51930584
4.69831935,5.90691592
2.5887197,3.94080645
4.69973185,7.0647813
8.95640314,9.40765475
2.7281223,4.37583832
8.32805424,10.703078
5.25590536,6.42337901
4.93126068,6.70576338
5.95178929,7.39289728
9.77059916,11.5535903
0.115751596,-0.0951146393
5.77800245,6.60692335
4.23890432,6.14650872
7.88408298,9.96556485
5.1962728,6.3774517
4.97045895,5.71807994
9.68628275,12.000397
3.751411,3.73654008
6.4040432,7.54603436
8.10920451,11.0152867
4.62356256,6.00887072
9.98400683,12.7317139
1.19308165,3.27889238
0.398517253,1.34114718
4.16752976,5.04218213
9.85982806,11.9666372
3.24651719,4.5626875
7.06426131,8.08323381
4.47783876,6.1417659
3.63354349,4.84903807
6.45607862,6.31131342
0.526314247,2.65430547
9.13135017,11.4051824
8.00034244,10.0870029
3.53336684,4.38371091
4.81186978,6.09799714
4.90575593,6.34810668
1.33623774,2.89373419
6.39203536,8.30009903
4.80040794,6.43589961
4.78438782,7.5295969
1.2616143,2.19753234
8.00266137,10.1959221
6.01998235,6.72404438
9.0658292,11.7416711
0.243311957,1.74600774
1.2069124,2.48694838
4.28936609,4.59662135
2.97470938,4.27856592
6.45383654,8.65853702
6.7430551,7.3552172
7.56936255,8.0476627
0.996381676,2.55760821
3.47833877,4.74852205
2.70824655,3.6145228
4.0273789,6.5416543
9.88016193,11.9783664
2.49044132,4.71113256
2.27109338,3.38608815
9.46645969,10.9784834
9.91654978,12.060234
4.91403258,5.82982849
5.4466059,7.16383657
4.61510673,6.08063811
0.264165456,0.856188432
7.63936211,9.12808073
9.65669818,10.8825911
9.81680017,11.756902
1.87797263,2.62981675
2.02863032,2.81427557
0.892706815,1.83080602
9.93831868,12.214353
3.41764799,5.04733621
4.33176978,7.31507352
3.78891462,5.03055927
5.818252,7.57833794
7.77012796,9.45363369
1.28020867,1.65060591
0.234207123,1.41392564
8.76872335,10.1257138
6.66876417,7.85315208
9.3332988,11.8030968
6.06332668,6.75396619
2.09399325,3.18146334
0.418433692,2.18708315
8.43217481,10.705188
0.745353184,0.909817198
5.98299596,7.08365467
9.74707785,11.3382951
2.59042994,3.40612745
9.93771665,11.3517399
8.50702599,11.4529949
2.36637667,3.36616901
1.59898501,2.3577816
2.8744748,3.84471204
7.57803543,8.98581239
6.95805066,10.0559695
6.39284973,8.7511769
2.83761898,3.41125573
9.87277406,12.8187759
0.337773121,0.642770748
0.486431282,0.569746007
9.06221955,11.1890761
7.71733836,8.81593728
9.00761015,11.509151
5.58968562,5.84890633
4.12643067,6.15871453
7.48663019,9.26381378
3.08914715,3.87929827
5.88363462,7.18453227
5.51223943,7.57335588
6.99440133,9.08084343
"""]
if __name__ == "__main__":
    main()
