"""回归区间与残差诊断  /  Regression and residual checks   ·   regression
回归直线与均值 95% 置信带，另列残差和样本量，检查趋势与拟合偏离
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_regression.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  同方差噪声   /   tide   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  02  随输入增加的噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  03  少量异常值   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
参考入口  https://www.statsmodels.org/stable/examples/notebooks/generated/linear_regression_diagnostics_plots.html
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
        "seed": 1103762786,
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
        "seed": 1489192152,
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
        "seed": 801403982,
    },
]
KEY = "regression"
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
    figsize=(9.5, 4.8),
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
        n = len(x)
        if n < 4 or np.ptp(x) <= 0 or np.ptp(y) <= 0:
            raise ValueError("Use at least four varying pairs")
        fit, e, lev, sigma, q, pred, se = regressFit(x, y)
        rmse = np.sqrt(np.mean(e**2))
        rsq = 1 - np.dot(e, e) / np.sum((y - y.mean()) ** 2)
        side = KEY == "regression"
        if side:
            a.set_position([0.094, 0.155, 0.431, 0.711])
            b = f.add_axes([0.644, 0.155, 0.325, 0.711])
            delta = tcrit(n - 1) * sigma * se
            a.fill_between(q, pred - delta, pred + delta, color=tint(P[1], 0.71), lw=0, zorder=1)
            a.scatter(x, y, s=18, fc=tint(P[0], 0.44), ec=tint(P[0], -0.08), lw=0.42, zorder=2)
            a.plot(q, pred, c=P[1], lw=1.8, zorder=3)
            axes_label(a, xl, yl)
            a.set_xlim(spanPad(x, 0.05))
            panelName(a, f"OLS and 95% mean CI    /    R² = {rsq:.3f}")
        else:
            a.set_position([0.103, 0.16, 0.582, 0.706])
            b = f.add_axes([0.723, 0.16, 0.243, 0.706])
        u = b if side else a
        u.scatter(fit, e, s=19, fc=tint(P[0], 0.38), ec=tint(P[0], -0.16), lw=0.5, zorder=2)
        u.axhline(0, c="#202530", lw=1.2, ls="--")
        bound = max(1e-10, max(abs(e))) * 1.07
        u.set_ylim(-bound, bound)
        axes_label(u, "Fitted " + yl, "Residual")
        panelName(u, f"RMSE = {rmse:.3g}    /    n = {n}")
        if not side:
            bins = np.linspace(-bound, bound, 18)
            b.hist(
                e, bins=bins, orientation="horizontal", color=tint(P[1], 0.39), ec="white", lw=1
            )
            b.set(ylim=(-bound, bound), yticks=[])
            b.axhline(0, c="#202530", ls="--", lw=1)
            b.set_xlabel("Count")
            panelName(b, "Residuals")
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


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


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


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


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
8.14268176,9.73818889
1.53930581,2.48294099
2.90981874,4.94198581
0.871501274,0.573392161
8.33801094,9.54074576
6.69359217,9.26930108
2.32324656,3.90012067
6.41471282,9.16678431
2.56056997,3.38286325
0.828060066,2.4701413
4.61453504,6.72372144
0.534118063,1.94343708
5.60106774,8.63840656
3.96005873,5.09558031
5.72777554,8.29071123
2.63978272,3.03385587
0.925011114,0.333528321
0.586638494,0.780891296
7.44692144,8.81547109
5.21749583,6.97180942
1.09497045,1.54388952
8.44467691,10.1904229
5.74576804,8.55947618
9.74169537,13.029783
0.00302976941,0.383858432
5.31487035,7.63922625
6.22782495,7.43625015
8.28036036,10.0868225
2.62934568,3.86671624
9.34584284,10.4439523
3.9238,4.99532408
8.10486145,10.2989542
9.5616106,11.9237441
1.26656565,2.45450444
9.88125954,12.929962
8.79907788,11.2803777
5.04751994,6.46179566
2.16355099,4.64228758
4.58953217,6.14325716
6.76430914,8.20542212
6.49784246,9.99534421
8.10514742,9.95502368
2.40010959,3.27083324
1.66798704,2.02247646
7.48742336,9.63652448
5.77890467,8.98628646
0.381128625,1.79414633
0.941102449,2.57935323
9.34629992,11.556849
1.55698272,3.91175943
1.15291482,1.42464947
2.81853628,4.16601622
3.63199475,5.06496331
5.5993382,7.17115429
7.92472833,9.96147423
2.62276779,2.86331647
3.90196419,5.03877751
0.778834677,1.89103433
5.99007371,7.10322958
7.12254228,10.1965548
2.97923071,4.77410091
2.7160232,2.24780667
2.3563179,3.18829707
9.10753446,10.7460811
1.84291886,2.51672493
1.91883992,3.4111575
8.59966392,10.5100495
8.65036534,9.69633377
4.6382364,6.78135962
8.80803862,10.2985059
3.07065758,6.06615251
6.02269839,8.27824881
6.8704094,9.00510936
4.88063931,5.14867583
2.77645011,4.49487706
8.28112026,10.8677656
8.7934531,9.47906436
4.85665368,5.620183
5.84506711,7.65606559
8.03925639,9.847606
8.04853465,9.97445908
8.46409607,10.1621791
0.420716298,0.938125779
2.50881882,2.63158048
4.18072898,5.08847222
6.34180787,8.10969426
3.57852874,5.1050187
1.77119591,3.37942159
0.062100328,0.364210315
4.80356081,6.53153888
5.31760548,7.24384819
9.99289512,12.6400106
2.94099591,4.0335362
2.40500458,3.41215498
9.42228736,11.5309884
1.95894063,3.70785304
7.90128239,9.35183032
2.37551249,4.06820085
5.40826795,6.73468615
6.25299191,7.17552072
4.629577,6.56871134
4.42745002,5.69637036
6.55845577,9.23160109
9.46249918,12.0866187
5.13253626,5.86548006
5.23918461,7.24276317
3.73087032,4.08180283
2.87190134,2.67808522
9.81599795,13.0500486
3.24784143,4.20632014
8.210906,10.6875659
2.81965163,3.25218832
0.111862004,1.40254183
8.15284233,10.7140499
9.36259424,13.420726
9.17468304,10.3160371
4.45633859,6.76620929
9.50374223,12.9140589
0.586381381,1.2303154
5.7674516,6.56287376
2.65660418,2.73578261
5.87901981,7.87966259
4.91242513,6.67810377
0.955085555,1.14847305
6.95097936,8.03655103
""",
"""Input,Response
2.94129452,4.20700803
8.76808649,9.09334238
5.07924891,7.05970364
6.07541585,6.673446
2.24877629,3.177761
4.95439621,7.16830191
1.9705459,1.99922157
0.132828869,0.74826252
2.45408067,3.45196298
6.4056503,8.00583405
5.32137916,3.77898626
5.63111415,8.06109078
8.20096342,13.0916484
3.25601691,4.44027085
2.50162536,3.44487464
4.92042166,6.33604573
4.24992951,4.97587597
6.96263875,9.24139057
6.88181984,8.16139468
8.28258438,11.7319206
8.37722388,10.0696358
5.2148782,6.29232467
4.86843711,5.49500667
9.25654264,12.243237
1.20375124,2.05138745
5.65887927,6.83462815
2.84097523,4.11066288
3.38135065,5.72115775
3.88421934,5.53821008
1.34447204,2.00754448
1.39750635,2.12194597
1.64340762,2.12950876
5.62120869,6.34316661
3.18185113,5.09608134
2.37009781,3.11534782
7.42667775,9.38923289
5.47357552,7.59919874
0.35330815,0.797036967
0.289516601,1.03085197
6.99006811,6.37363168
5.33929648,7.57546594
6.4143341,7.3666156
0.766847545,1.74494589
6.8354225,5.95230946
6.20615582,8.70916395
2.5436119,3.30673905
5.9888697,9.5515263
2.07350192,3.38818
3.10018254,3.29568973
7.78012208,9.73032642
8.25880005,11.2431732
2.96416906,3.48462751
7.84921472,9.3952863
0.272671953,0.817329432
5.27698291,6.16554676
7.48494641,9.94719688
5.83425478,7.83029711
6.21046705,6.00061533
2.74639652,3.88375013
2.45890894,3.62818475
7.12733859,9.49241183
6.46828806,6.59116964
4.77804827,6.32230866
0.704619283,1.51693319
1.63300141,2.68991857
1.84398802,2.96953662
7.01866429,8.61383169
8.76612283,12.0790233
1.87437458,2.98473913
0.393307042,0.936861963
7.75820072,9.84665504
8.0377417,12.0221554
3.91015899,5.82923107
9.9149384,12.6664821
5.68040732,6.24171515
4.88774637,6.73742265
1.53447268,1.99067859
0.707233156,1.34505675
8.10979449,8.01501507
2.74155586,3.84719552
2.83083913,2.66577605
1.01759828,2.24172526
3.59402173,4.66158114
5.32611529,6.60871837
5.06459044,6.07102809
6.41119995,8.54254334
9.30746105,13.0238121
9.22354993,12.8560161
8.6929783,9.45137866
2.49664213,3.72207978
3.90565191,3.84357862
4.41629666,6.53566685
7.04680507,10.8485891
3.21194188,4.60750787
7.90978499,9.78854827
4.80045447,6.52940021
0.190990082,1.03104702
4.02296907,3.77286881
3.11369338,4.53322765
7.4426844,10.7461865
7.16396269,9.29288313
3.43610149,4.41322686
7.31220277,8.60167866
8.6308268,10.5151088
9.8520061,12.6305826
6.78541818,7.9426462
8.23135784,9.61975793
7.73285672,10.1328956
2.92366162,5.30143788
6.39215375,8.73765346
1.47874059,1.94517878
2.43640044,3.52687541
8.7442876,9.90919412
2.16004742,2.05586172
2.73458484,3.42397356
2.52090261,3.15698965
2.35625321,3.70657714
8.39143641,9.86982203
1.09630541,1.25501786
7.21491865,8.79399658
6.54358757,9.00297875
1.5328047,1.94620154
5.50232619,6.93002164
4.95484341,6.2537516
8.28703373,9.28060467
1.94044901,3.1160271
3.77547229,6.20032956
6.61139426,7.55730289
4.26638478,7.00504476
1.2851673,1.58547671
3.45930787,5.65873936
1.21422277,1.50031326
2.39228826,3.54507623
2.84084128,4.29296597
6.07788413,7.66928362
1.334032,2.15949718
2.58347816,3.63423664
6.98272473,7.65882606
0.303631903,1.20023042
2.96774375,3.20029093
8.46277775,11.6467703
7.09044932,8.86607657
5.57659171,6.71575611
6.08715571,8.37725487
5.95692596,7.35719803
1.64827628,2.59748522
3.42363303,4.04667032
0.709154578,1.55088289
0.529164427,1.46926733
0.251784647,1.01103677
1.00908921,2.06317877
2.87754573,3.78202363
6.35135453,7.31742548
9.50983521,7.10314521
8.75302303,11.0183297
9.83739572,10.9095709
7.3600897,8.25383253
6.50458652,8.35339363
4.08117064,6.06065904
5.13517391,5.61711426
8.70894277,12.7795008
2.59034845,4.83415738
5.41389332,5.65740132
2.94871383,4.73019242
0.387784976,1.44884507
1.42057291,2.42899287
8.42122976,11.1865953
8.22272736,10.3339596
6.92402397,10.4711966
4.3737475,4.41434421
7.74232653,10.763107
8.67589343,12.6358948
9.36647934,14.1799304
1.29627806,1.87447884
3.28547574,4.7590085
2.70109176,2.62944332
0.413498129,1.31932373
8.69955994,8.67886379
2.3517552,3.29433471
4.66566618,5.65858628
""",
"""Input,Response
5.85382759,7.91144493
0.757000747,1.61784176
9.13600673,11.3032244
3.46378081,4.65726411
3.57091377,8.41986323
5.05180178,6.2360118
6.51204687,8.33700638
2.44651186,3.3046728
0.443993213,-3.67576652
3.87232505,5.47140316
0.116960993,2.03129706
4.36041682,6.08617202
8.18477846,10.2984897
5.30861729,6.62419386
0.465830438,1.37402549
7.77325414,10.0340071
5.34006471,5.84443825
3.45386383,4.47891202
9.18326258,15.5434003
4.32393352,5.29314831
3.7438002,5.7252829
3.59975185,5.57522638
1.55114592,1.81021862
5.57645679,6.31955922
2.34844576,2.92781792
6.68982321,6.24028063
8.87891762,11.8894598
7.6719985,9.10957313
9.07996687,11.8446857
6.3229679,7.93448598
1.88347503,3.14179591
5.06574681,7.81551844
2.15981085,3.47471866
0.254431584,1.44807344
1.18177291,2.13833212
7.03567706,8.85815193
5.40242747,8.20400265
4.22845422,5.69584842
1.37528018,0.679598043
3.59063982,5.97768379
4.34504097,5.68448412
0.154864115,0.883429252
2.69103216,4.37532537
0.490073543,0.471511132
7.24968936,9.33274328
9.95498223,12.3772707
8.96734274,11.3867074
7.51712039,9.88577849
9.70748459,12.0109625
5.20345319,5.88454797
3.73565657,4.41807252
5.75582366,7.59699183
2.86243961,4.0042097
6.75330398,8.23960667
4.69395978,7.58861446
6.59557992,8.61567796
3.64455755,5.52987548
7.77560432,9.55492569
3.93814026,5.62556152
4.80139558,7.41745752
8.18629602,10.3553443
1.28812184,0.765405344
6.14216562,7.7875567
9.63626888,11.6543987
0.68795746,2.69355761
0.14752566,0.769595848
9.98562044,12.095607
0.771445128,1.60481692
5.185679,7.70570394
1.27795119,2.40092188
1.28982441,2.76818631
4.56605971,6.47010341
9.9403123,12.842513
1.25113337,1.9530978
3.96150442,4.55442575
4.34013359,5.54169083
3.53226567,6.40482732
1.07215862,2.1767304
0.354733607,1.51340082
1.79045697,2.32287097
6.22380753,8.03226829
2.25804178,3.1538417
1.87291804,2.56742488
9.67539388,12.4193292
7.52704639,8.63783632
2.72508781,3.84864414
5.72448674,6.19329472
8.66422678,10.1060438
6.95261577,9.08386149
9.48985358,12.3286977
2.58716397,4.00012889
1.54047864,1.96447462
3.3560205,4.46036192
6.85090643,8.84886094
2.5472169,4.57081323
1.37231995,2.79677801
2.39819786,4.7831433
9.69664672,11.9124717
9.60327979,12.0503784
9.57568274,11.4153429
5.24475262,7.58575738
4.12794925,5.8997154
6.47228923,8.3072823
8.74088325,10.9306669
8.35426299,11.0604031
1.34809301,2.74671609
1.74862968,2.77690005
9.0562017,11.1713642
2.94419108,4.89469056
2.47631895,4.2061347
0.422540257,0.91488551
5.16496865,6.48448046
8.84306816,10.4496928
0.61506387,1.4254965
8.45700017,9.83905293
4.89113596,6.37705899
0.531000489,2.61224306
7.61917511,9.72409954
9.86603813,12.7570357
3.46573522,5.03272939
6.93393625,7.92727819
2.34739207,3.02697437
9.89644276,11.9629269
0.892134652,1.86507191
0.00513638826,1.97702282
7.15699498,9.47205294
2.76705116,3.45749912
9.07454624,10.5490062
0.445752471,0.928907444
0.651727352,1.57743062
4.54855873,6.22443658
5.84790431,6.95681148
7.24412778,8.41698912
2.79134139,3.88158959
3.01669925,4.34149685
9.67799865,11.0401888
9.68761068,12.1030471
1.47190545,2.72697206
6.28079288,8.58605867
6.44888051,8.12386646
1.25963866,1.76988964
8.33330636,9.84526553
1.90930745,4.26499579
7.6648724,10.6411707
2.89077405,3.96097626
2.30021149,2.66311641
2.81754993,4.55485323
2.93917783,4.57423471
6.35058206,8.51530188
3.12137359,4.31172972
"""]
if __name__ == "__main__":
    main()
