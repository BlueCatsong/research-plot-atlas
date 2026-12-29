"""回归残差与边际分布  /  Residuals with a marginal histogram   ·   residual_model
用共同纵轴对齐拟合残差与样本直方图，标出零线和均方根误差
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_residual_model.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  同方差噪声   /   fusion   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  02  随输入增加的噪声   /   bloom   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
  03  少量异常值   /   coral   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
参考入口  https://www.statsmodels.org/stable/examples/notebooks/generated/linear_regression_diagnostics_plots.html  ·  https://seaborn.pydata.org/generated/seaborn.rugplot.html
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
        "palette": "fusion",
        "rows": 125,
        "cols": 2,
        "seed": 75856448,
    },
    {
        "name": "随输入增加的噪声",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "bloom",
        "rows": 180,
        "cols": 2,
        "seed": 495725562,
    },
    {
        "name": "少量异常值",
        "x": "Input",
        "y": "Response",
        "h": ["Input", "Response"],
        "note": "每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。",
        "palette": "coral",
        "rows": 150,
        "cols": 2,
        "seed": 1787501420,
    },
]
KEY = "residual_model"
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
    figsize=(8.8, 4.65),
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
6.81214746,8.30601162
6.24859017,8.03248006
9.42745297,11.2298079
2.52335234,3.30868239
3.93836061,5.59180151
8.82703706,11.4284617
7.97369857,8.54736936
8.61071616,10.4598671
0.809910945,1.64959876
8.43814909,10.959284
0.177868461,-0.0944832173
6.36091622,7.9125401
6.76391957,8.66610858
4.52884743,5.25048018
7.97629154,10.9366548
1.10155592,1.76903529
5.48083594,6.69638634
8.79887948,11.3404348
6.82341631,9.38854755
1.65633945,2.84442571
6.22001953,7.22449372
8.50206342,9.74757566
5.67988242,6.69329696
5.43862444,6.45139505
2.31700472,3.90034919
3.11496193,3.90725513
0.133224377,0.615710843
5.33104034,6.4904807
8.97065826,10.3003554
3.23854705,5.13028423
0.863628918,1.20837767
2.20667541,3.85308385
2.11196299,3.71859841
7.18344212,9.30418606
6.20534487,7.23507485
2.42811973,3.74580887
9.62194038,12.4825691
2.00825188,2.97205657
2.65407399,4.53581816
5.30004236,6.85325895
7.54361702,8.96362107
5.12681306,6.42798529
9.1147633,10.5459246
4.36627762,4.74785928
7.31930789,9.44874763
3.95967765,4.30885891
9.69133088,13.3923345
0.035915831,0.0944803677
2.54302546,2.40524324
0.241838829,1.57257021
0.0602845408,1.4694404
6.31115538,8.1197622
5.97707309,7.21054508
2.68420532,4.85964252
1.40303566,1.09935148
8.87318795,11.5382024
8.60130319,10.8305744
9.63466751,10.7614021
9.44304054,10.7468843
1.36143483,3.14785307
6.37711749,7.68530683
6.53783477,8.43773415
2.44906015,3.36220568
0.507927255,0.608861522
9.22749162,11.3594568
9.20666024,11.2431801
2.51991698,4.18274188
6.79803303,7.99056652
8.81629288,10.5408944
0.551653247,0.788502044
5.92688993,8.31204088
0.181864471,1.10148439
0.87876857,1.58045529
8.94662095,11.6022521
5.95763594,7.61213585
6.02173002,8.79208907
5.65805092,7.24072307
2.72593739,3.62900843
6.28262981,6.97785173
0.159653778,0.00326846231
5.93245505,7.19708432
8.51409399,9.70636148
2.34709172,3.38613533
2.92596568,4.31249055
4.66939087,5.97871024
2.29570292,3.76959855
7.42896675,8.89986902
7.87748069,8.52088203
3.5756668,4.89963931
4.80775546,6.3991101
9.95556345,11.340985
5.78367221,8.14097977
0.10212546,0.989859234
2.91156439,3.7766539
7.24068801,9.54026735
2.32388399,3.65240092
5.82464158,7.74554079
3.09171561,3.79335513
0.475530612,2.38456667
8.03545283,9.58903322
3.03009091,3.41748319
5.32944586,6.46492299
4.38809547,5.47795635
2.21584735,2.01229332
2.32358323,2.16898736
5.85944326,7.96850686
0.407496864,0.623322387
1.14482493,2.54168892
8.21857176,9.99886961
0.220585703,1.17716362
5.72165744,6.49885248
5.23842436,6.10477025
0.635895863,1.42669492
5.68428638,6.78864972
7.29076398,9.00096781
8.56980531,10.7620922
5.4643857,6.60817718
9.1082954,11.33888
4.68932227,7.51144078
7.23313187,9.00264543
6.16907174,7.86287648
3.49196215,4.2280865
7.0786234,9.08561242
8.99667391,10.9802228
1.9730433,2.65247188
""",
"""Input,Response
6.09827099,7.19983019
4.03280494,5.50401308
8.2238696,8.6352465
5.24939756,7.30438985
8.47207301,9.82195848
8.89409398,11.5835077
1.75178776,2.38002962
3.59401205,4.26078023
7.20242685,9.29042738
5.55418271,6.79669615
5.78356761,8.05609664
7.36105223,7.90400012
0.00266417904,0.793379485
5.61686945,6.90228296
4.56646388,5.23571647
5.51652015,5.84153319
9.17339119,11.1486426
8.4968746,10.4360328
2.34741117,3.29416333
8.98836597,11.2294028
5.87236992,7.73526903
9.20474641,10.7712243
2.37444998,3.50820679
9.53319239,12.5149918
8.69511666,10.7666861
0.119644612,0.681744395
9.29095885,14.0308796
6.42493259,9.51513037
5.89715776,7.06425848
8.70531042,10.6021131
5.06509502,7.9874933
8.32455979,9.79440174
8.85797889,9.99453055
3.64650242,4.66389973
0.841342349,1.48870597
2.54247801,3.92827132
4.19539491,4.96478737
2.107098,2.91648047
5.18519467,7.41483712
6.55775027,7.97271584
5.64158916,7.72797289
5.36723596,6.15548586
2.71612355,3.6016002
2.17614351,3.15555474
4.10198849,6.03005301
5.68094894,5.81763227
7.77717242,7.22786111
5.0966638,6.63723744
3.95618274,5.70621783
1.88720823,2.579846
4.97010427,5.04304137
4.62940051,5.86544429
6.86687736,8.87476155
6.21528981,8.36097988
9.42219982,12.3656032
1.78798704,1.57858077
3.34291627,4.13174898
1.66004759,2.40599161
1.26130968,1.88559796
0.370034511,1.02372505
6.73023634,9.95262168
2.06847501,3.28826549
7.10697155,8.36432682
6.25545427,8.27429911
2.6352492,4.0311307
0.619767116,1.58974534
5.52782346,6.03789003
0.576195458,1.5682619
8.17903129,10.977563
9.19540731,12.3322847
2.97493431,5.64544504
8.16705157,9.27545716
3.56530775,5.25216057
8.39963884,11.161183
8.66221845,9.03206404
3.52018561,5.3876002
1.43743452,1.96907168
2.59351451,3.45915058
6.81020066,7.80451462
5.00739975,7.17345569
6.66388958,8.76523065
6.09411424,8.10067193
1.77675626,2.9760986
4.1088152,5.32023828
7.65860194,10.063967
4.74844791,6.60712892
3.59913177,5.28075274
8.27166049,8.88232316
8.84001907,8.97713573
8.06593017,10.0833333
6.44625984,10.1823603
1.4598327,2.22174118
9.17682787,11.0025604
4.5671624,6.45787731
1.27052183,2.04497814
7.08056303,9.12956611
2.84894559,4.0528489
5.06908685,4.90859761
1.73217548,3.04033026
0.0358684066,0.909117172
0.489208628,1.47888986
7.67627279,10.6581849
8.50578549,10.7820797
0.980712815,2.15402236
4.27735446,5.95011247
1.98688407,3.13732866
6.72729635,9.7070751
6.51964958,8.74219588
8.65006053,10.7618935
7.57427609,9.11725895
2.88734984,4.06009017
6.84106111,6.54198722
1.26535136,2.23388869
4.52269136,6.56350521
6.90960271,8.12071606
3.12477202,4.57153724
1.64831396,2.57651751
6.98718312,8.69558895
3.18164216,4.81925305
0.613442518,1.44120121
7.16335706,11.0829827
9.94548718,12.627312
7.14670963,10.4716882
2.28762752,3.09592329
1.97809398,3.23276438
7.21355642,11.5874949
7.45318135,6.37728665
3.45571741,4.81507442
2.07412712,3.35022923
6.49850888,6.3996604
3.83973171,4.93139323
6.32410221,8.32813741
0.678995963,1.91454333
6.83311458,10.867889
3.14073112,5.14711702
6.66150593,8.40615064
8.92100778,8.98387407
1.62034052,2.66307234
6.87844669,8.05053701
9.54008741,11.3573321
6.09562087,8.58223277
1.01526155,1.77214254
8.92457051,12.7939057
9.85039314,9.80723752
6.48751903,7.8781993
6.30763523,8.22564813
4.79349288,6.47795867
7.65154836,8.27244473
2.05446577,3.16243784
5.64479781,7.57963576
5.78893905,7.95206276
6.60842011,9.78297898
3.527225,4.15844175
9.24827562,11.266581
6.96092686,8.87033333
6.43392736,8.81144308
5.0552738,7.42132775
0.587677354,1.26537874
3.84870136,5.23420475
2.83738961,4.90301839
9.95465311,11.9187944
2.51859331,2.93384512
3.31090626,4.46846122
1.82702942,1.98100829
8.51012509,10.2559551
7.28223425,8.9757332
3.52552091,4.53996568
9.28886765,10.1649196
8.14174964,7.46386675
1.19312563,1.60644393
7.7635194,9.1214819
8.14087337,10.5712696
4.95250583,5.57788191
4.932551,7.3556801
6.2303541,8.25428363
0.194477593,0.996680337
4.08209525,6.32073773
0.489689747,1.11244747
5.1730602,6.15436168
8.85288206,10.7878358
""",
"""Input,Response
7.30588486,8.94574661
6.27472121,8.66013759
3.08305057,4.92288147
1.63005239,2.91572875
2.59675848,6.81603651
7.50917232,8.36406715
5.30345996,6.35398019
0.948717294,1.71474701
9.65476469,7.21462018
1.47820327,2.03093379
8.56670938,10.0954174
7.40288671,9.20804326
2.61327273,4.05758075
4.41008339,5.56172627
3.91533019,4.22409654
9.72551128,11.3489909
0.477310356,0.939134048
5.45540365,7.69230807
1.01471434,6.04394458
6.02536483,7.95176465
4.85535358,6.43989373
7.61418734,10.5153406
4.22693212,6.15061558
4.50306011,5.92627784
7.62376807,10.3580405
4.4781699,6.54100923
5.26753267,7.07408357
8.74660873,10.4701564
9.9984249,12.5836449
8.98388945,11.7059577
9.3757804,12.0371916
8.14645196,10.154206
1.07562042,2.05197169
0.325411789,1.02135309
9.57640075,12.0280975
1.440914,1.73534032
6.77585811,7.68444371
9.79296129,11.1405389
6.88275717,9.43367469
1.91817069,3.11514732
5.11591865,6.91028761
9.45896085,12.1137321
1.92788185,2.79661622
0.188187971,2.12225352
4.13629232,4.11065155
9.17656617,11.3230786
9.57262251,11.4551881
3.0640128,4.99680352
2.25450204,2.55471487
5.23828614,7.76642273
3.71940083,4.90833747
3.55615995,5.14271604
1.62370783,2.42618269
2.59753784,3.87020198
7.01010826,9.14345337
3.52631246,4.05469642
2.19388307,2.1616666
4.86219601,6.28715606
8.03817793,11.4687464
4.7332469,5.84142698
2.58414073,3.50846187
4.53244949,5.7153012
3.97921698,5.2829299
2.58959079,4.26431333
9.19750879,10.7519749
6.0839835,6.79445019
5.55003831,8.97744578
6.43347824,7.78915044
0.282226011,1.14800716
7.24329829,9.93877186
2.62091268,3.69007042
6.99305316,8.8543218
4.55440218,5.87935749
1.8533736,2.93007929
7.03823152,8.7829817
4.22588667,6.35420906
0.891884131,1.71505513
9.70202249,11.2583706
0.584877404,1.92113032
1.48468024,2.28137394
3.31694953,5.02019849
3.44934086,4.7723153
4.12587845,5.15292814
5.39916746,7.25228726
4.5711189,5.85008023
4.10807317,4.98456397
3.75699835,5.9201784
7.5361872,10.1760519
8.18457499,10.1361646
3.71489487,4.26531888
8.56978774,9.35827652
5.85793018,7.81189262
6.13634094,6.46537027
2.97235282,3.77623735
1.8971021,2.68676609
8.43986331,11.2383799
3.85133019,5.6931981
2.8578397,4.59703676
3.51722947,5.33165577
8.65961744,10.2498179
7.21660823,8.68316621
2.22361343,2.85447686
6.48252614,8.46369611
5.53550292,8.64761502
8.94482845,10.5172279
5.13036092,6.9932166
0.535652826,2.7832731
6.5423989,8.50048339
7.41524024,8.62468903
6.20157827,8.54006508
5.75993732,7.21680721
8.3106988,10.0908275
7.68957911,10.0573847
1.15720223,2.74059962
1.68330519,2.9354956
8.35844676,11.2660391
2.80007444,3.72559969
7.17076289,8.67873064
4.05323641,4.82845889
3.52727267,4.71066604
5.42222557,8.85941519
5.79799784,7.20508354
9.54545218,11.2328918
6.07789403,7.18947808
8.65252073,11.2014329
9.0123659,10.3800462
7.59750183,8.68788457
6.62791551,7.09124412
1.22035912,2.03121132
4.26846239,4.76589753
7.99303543,9.60243678
9.20047929,11.1954339
4.744995,6.68607157
8.8004773,11.8374313
6.42338897,7.97142602
0.126592451,1.24547052
0.334608074,1.66277695
4.74359405,6.82888513
9.87596953,11.9044101
3.04607715,3.85422109
5.46460476,6.55139424
1.43542303,3.01450128
8.10902646,9.91664056
9.24724126,11.6333756
2.86493152,3.74979531
6.64359249,9.68314448
3.97973544,5.16161562
2.79351631,3.65947469
9.21395883,11.0285471
6.04586862,8.5321087
"""]
if __name__ == "__main__":
    main()
