"""基准偏差与达标比例  /  Diverging bars and target attainment   ·   diverging_bar
差值围绕指定阈值，附均值 95% t 区间和达标次数
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_diverging_bar.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  准确率评测   /   balance   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
  02  工艺良品率   /   tide   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
  03  任务完成率   /   spectrum   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
  04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
  05  多站点检出率   /   ember   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
  06  抗扰任务完成率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
参考入口  https://github.com/mjskay/ggdist  ·  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html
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
        "name": "准确率评测",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["CNN", "SVM", "LSTM", "Fusion"],
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "balance",
        "rows": 12,
        "cols": 4,
        "seed": 1020860139,
    },
    {
        "name": "工艺良品率",
        "x": "Method",
        "y": "Yield (%)",
        "h": ["Line1", "Line2", "Line3", "Line4"],
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "tide",
        "rows": 18,
        "cols": 4,
        "seed": 634406737,
    },
    {
        "name": "任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["Arm1", "Arm2", "Arm3", "Arm4"],
        "note": "每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "palette": "spectrum",
        "rows": 24,
        "cols": 4,
        "seed": 1389852615,
    },
    {
        "name": "多模型识别率",
        "x": "Method",
        "y": "Accuracy (%)",
        "h": ["SVM", "RF", "KNN", "LSTM", "GRU", "CNN", "TCN", "Fusion"],
        "palette": "fusion",
        "rows": 22,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650903,
    },
    {
        "name": "多站点检出率",
        "x": "Method",
        "y": "Recall (%)",
        "h": ["North", "West", "South", "East", "Coast", "Hills", "Lake", "City"],
        "palette": "ember",
        "rows": 26,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650904,
    },
    {
        "name": "抗扰任务完成率",
        "x": "Method",
        "y": "Success rate (%)",
        "h": ["PID", "MPC", "LQR", "SMC", "TD3", "PPO", "SAC", "Hybrid"],
        "palette": "bloom",
        "rows": 30,
        "cols": 8,
        "note": "每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。",
        "seed": 650905,
    },
]
KEY = "diverging_bar"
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
    figsize=(8.95, 4.65),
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
        ref = o["reference"]
        if ref is None:
            if source is not None:
                raise ValueError("Set reference to the target in your measurement units")
            ref = 85.0
        mu = D.mean(0)
        n = len(h)
        diff = mu - ref
        err = intervalWidth(D)
        idx = np.argsort(-diff, kind="stable")
        b = rowPair(f, a, n, 0.108, 0.52, 0.047)
        lim = max(np.max(np.abs(diff) + err), 1e-6)
        a.set_xlim(-lim * 1.29, lim * 1.29)
        rowFrame(a, [h[j] for j in idx], n)
        a.axvline(0, color="#263040", lw=1.1)
        b.set(xlim=(0, 1), xticks=[])
        rowFrame(b, None, n)
        for i, j in enumerate(idx, 1):
            c = P[int(diff[j] < 0)]
            v = diff[j]
            right = v >= 0
            a.barh(i, v, height=0.53, ec=c, fc=tint(c, 0.28), lw=0.9)
            a.errorbar(
                v, i, xerr=err[j], fmt="o", color="#172536", lw=1.25, capsize=3, ms=4.25, zorder=4
            )
            centerLabel(
                a,
                v + (1 if right else -1) * (err[j] + 0.055 * lim),
                i,
                f"{v:+.1f}",
                9,
                "left" if right else "right",
                True,
            )
            hit = np.sum(D[:, j] >= ref)
            prop = hit / len(D)
            b.barh(i, 0.49, 0.4, left=0.045, fc="#dfe4e9")
            b.barh(i, 0.49 * prop, 0.4, left=0.045, fc=c)
            centerLabel(b, 0.678, i, f"{hit}/{len(D)}", 9)
            centerLabel(b, 0.895, i, f"{prop:.0%}", 9.3, "center", True)
        panelName(a, f"Mean minus target {ref:g}   /   95% CI")
        panelName(b, "At or above target")
        a.set_xlabel(deltaUnit(yl))
        b.set_xlabel(yl)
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


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def rowPair(f, a, n, left=0.115, width=0.535, space=0.043):
    if n <= 5:
        h = f.get_figheight() * (0.78 if n >= 4 else 0.69)
        f.set_figheight(h)
    base = 0.189 if n <= 5 else 0.148
    top = 0.85 if n <= 5 else 0.885
    a.set_position([left, base, width, top - base])
    cut = left + width + space
    return f.add_axes([cut, base, 0.968 - cut, top - base])


def panelName(ax, title):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=9)


def centerLabel(ax, x, y, text, sz=9.4, ha="center", bold=False):
    return ax.text(
        x,
        y,
        text,
        va="center",
        ha=ha,
        color="k",
        fontsize=sz,
        fontweight="bold" if bold else "normal",
        zorder=9,
    )


def intervalWidth(D):
    n = D.shape[0]
    if n < 2:
        raise ValueError("At least two independent observations per group.")
    return tcrit(n) * D.std(axis=0, ddof=1) / np.sqrt(n)


def deltaUnit(yl):
    return "Difference (percentage points)" if "%" in yl else "Difference in " + yl


def tcrit(n):
    return stats.t.ppf(0.975, n - 1)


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
SAMPLES = ["""CNN,SVM,LSTM,Fusion
79.6675733,83.1903049,85.5012272,95.6671986
77.062834,84.967842,88.3214333,92.1473491
80.0937077,84.9501597,86.6465893,99.0728413
75.9674913,85.6048178,89.142584,91.946483
77.5746039,85.5018602,85.9664182,95.8944233
79.2181882,86.8663077,87.3956987,91.7158967
77.1990647,83.5075628,85.3196434,91.3691853
79.4229712,84.9511461,84.9178267,95.0511526
73.8407913,83.8191976,83.95863,91.657257
79.8557479,83.6502527,87.3002266,92.3647158
76.5607849,83.7476401,87.8880137,90.6059304
82.7737047,82.2314835,85.9917716,92.3193099
""",
"""Line1,Line2,Line3,Line4
88.3759049,83.8282233,93.8017101,84.001807
89.592287,84.4780342,90.9412751,85.73763
89.546163,84.7134741,93.4540798,86.2385941
89.3002053,85.9138236,91.0708273,82.0266448
93.826081,86.1625387,91.9833801,84.3931567
84.6847061,85.276384,93.4020856,85.0725821
91.8378859,85.1509462,92.1182897,82.5222305
92.0504471,88.1948502,92.8185378,84.8385721
90.1910565,86.4750536,93.9800143,84.189699
92.466336,83.3679818,91.0904784,81.3470521
91.963442,83.2911201,92.6224192,85.661126
90.2116626,85.1507866,90.4207669,84.3427396
90.011755,87.5445294,91.1897976,84.3460802
92.9395428,86.3491282,94.6055488,86.7330039
90.9549788,86.0711182,92.8313407,82.4243695
91.3846642,89.5055734,93.979828,86.3776336
90.8501638,85.2032409,94.1680332,85.3854133
92.2381256,82.6997511,91.0221392,84.8667124
""",
"""Arm1,Arm2,Arm3,Arm4
68.0236476,82.4451717,95.172073,85.4573685
68.6589953,82.4312315,92.4803976,91.3861595
70.4910261,80.8377458,93.5356048,86.5963734
70.3176501,82.8302142,91.4457776,88.7097406
69.4079027,84.4334982,92.1100689,85.4816216
66.2603492,81.8189406,92.2958821,89.0493615
71.5308169,85.107157,92.9340843,89.4664979
69.1859794,81.9806638,90.59021,86.8625088
69.8313974,81.88492,92.4869379,87.7153178
69.4963661,84.6868335,92.3261259,86.3485892
71.7018196,82.2421642,95.31474,85.407543
69.4270389,79.6854056,91.8920081,89.1058637
70.4314079,80.8851832,94.586752,88.9587801
69.4757398,82.6373045,94.7147911,85.6275305
70.5173019,79.1311536,95.0138628,90.6900167
70.2263412,82.5182501,93.7051127,89.4069126
71.5686403,79.7879274,90.7143887,89.3470044
72.6300977,81.6639528,94.4802509,86.5313348
71.7595643,82.8568643,92.8024299,87.5539595
68.9511049,82.4137699,93.0636349,87.6116991
66.1379628,81.0539054,94.2766935,85.3541007
70.4204433,81.7987924,92.8186728,88.077293
73.1820825,83.7556439,90.3212536,89.2756653
68.0576935,81.433034,94.4405031,89.5529227
""",
"""SVM,RF,KNN,LSTM,GRU,CNN,TCN,Fusion
75.5988181,81.7455889,70.1952637,85.0843268,83.8525327,83.9556012,91.933351,94.5551748
76.2429919,81.472559,72.5690307,86.3495146,88.4740291,80.2589668,92.0285066,95.2760516
73.1772328,84.1908536,70.1403595,83.3409262,86.8960724,76.3980132,91.83769,93.9923145
76.2857457,86.8948098,76.3412935,83.0262757,89.6216042,81.2231965,89.2474248,92.0160387
70.1524944,84.7229716,73.2008549,81.5161947,94.897147,84.2372065,91.4031923,92.4849116
80.9093713,87.3440723,72.8286943,82.2721979,92.2963675,78.3244445,88.9910974,96.5326837
72.290804,79.3390575,72.9533405,84.8734487,86.8259213,81.7115886,92.2827664,92.2972546
76.3439723,81.9968348,83.3227997,84.2684243,88.7104156,76.8911042,91.2993604,96.0547321
82.6485377,82.2301654,71.763236,87.0405227,88.2801913,80.1445582,89.7117308,94.0963551
78.1898215,80.6623949,72.8134283,82.6505579,89.3449029,78.7703504,90.9344613,95.7109375
73.1516262,80.0331956,68.4829245,83.2777101,91.2130394,83.2139642,89.4473983,94.4892543
75.1252446,82.7575214,71.8360599,85.6674179,94.298346,82.2469521,87.0101305,95.8490306
78.3013552,81.1048373,72.6633364,84.1753679,84.318994,80.5053786,92.8329392,92.2733583
83.2812948,87.7216396,69.7286983,82.5308397,86.4689941,77.4043986,88.5801018,94.9919619
77.6755329,85.4505135,74.6168899,83.1822812,89.7271875,83.1770897,89.7590487,96.4850467
72.4017201,83.0830941,70.3643044,84.4973343,92.04774,78.2009974,92.6918833,90.3304493
74.2737593,80.7872815,72.8917495,84.9347414,90.1736501,79.2407569,88.8976774,92.8602952
76.1075702,83.3247813,74.7449466,82.5819391,85.9964233,75.0185587,92.5245004,94.1002109
76.7280443,80.6183032,69.5957888,82.2078369,89.5539814,77.3049298,89.3354781,94.2969133
78.088918,80.5428892,72.9814152,85.0787497,90.2672321,80.555934,88.355751,91.441725
75.5563692,88.0493688,69.2100663,84.2529254,90.4213458,80.4205815,89.4695782,90.9526498
72.3723625,82.5750735,71.4766447,83.8665312,89.182578,80.2125567,90.5344099,94.2191065
""",
"""North,West,South,East,Coast,Hills,Lake,City
77.3947182,81.59264,77.027376,85.2768146,86.6780905,77.9134406,90.5064051,92.3078436
80.8275628,84.8521055,66.7101683,86.8518404,83.5147349,74.1708983,90.930888,90.6977746
75.4592792,82.3758552,71.0561941,89.4626224,85.6775452,81.3883447,90.7913473,95.0585992
77.8071621,86.4780417,70.502143,86.1373848,85.6704956,84.9376518,93.4772611,91.0927398
75.8003117,82.2925037,67.3454688,86.6013401,83.1648055,83.0189055,92.7799399,94.5935045
74.543844,84.2626628,80.7540673,84.4449257,82.930162,82.6100513,90.6862525,92.6518418
80.7825463,81.9413338,77.8942211,84.9290258,84.2969232,81.0129071,92.795515,90.6349878
80.9381527,86.1614443,71.835039,84.8165659,89.2600478,82.2667614,92.2768419,92.9489227
74.9915568,83.9827534,69.8269471,85.4151788,92.1912758,81.2925467,91.3043738,93.9484386
81.7415924,86.1465245,70.8855144,87.2511615,88.9707847,84.6399703,90.9555104,97.1322737
76.8051548,83.8613493,74.6018813,84.9948694,85.0250776,81.7495375,91.9664582,90.6401994
75.4510009,80.4969909,73.4061699,85.5862552,87.7312944,85.746188,90.9464563,92.4861314
76.4553943,85.6876343,72.3575044,86.2769732,86.8460732,80.590461,90.349624,94.6515121
83.903206,85.5354154,75.6546268,84.5232208,87.7205078,82.6688839,90.3422681,97.3783169
82.827752,83.7177328,72.5307519,85.137665,80.3015403,80.0189652,92.458739,93.1036913
76.4268874,78.6085912,68.579743,85.2309078,85.5147922,86.2431685,93.8164045,92.3804525
75.5902286,87.353726,72.8993483,88.8536781,85.0595693,79.8511826,89.7864467,90.1162879
75.9235388,85.7079853,71.7493608,86.0586226,91.2526814,77.0929095,91.5662739,90.6555685
77.3670545,82.5955202,72.1867831,84.2875756,86.4499553,79.4960432,91.2460229,93.1708795
77.8216423,83.6494127,77.8569339,81.5540854,87.3421762,76.5835907,90.510382,95.9630244
76.0753489,83.2718914,72.4211558,85.3401274,86.9628244,83.0587209,93.4763509,94.9913373
78.2695059,87.4257861,76.4547238,86.5450198,90.4798511,84.4028343,90.6311152,92.3551998
78.2960953,88.2616372,77.387152,88.7611527,84.5465941,78.2433454,91.4378983,99.4516862
76.1810999,82.5057653,69.6946291,84.4078782,84.3851346,84.2464487,93.340125,94.9267417
78.6111134,80.7066992,75.0801999,88.6720423,85.919608,82.8601765,90.8074745,93.1438495
80.3261119,85.0642704,75.2425131,88.8349495,86.0036792,83.1060891,91.0166042,94.6025076
""",
"""PID,MPC,LQR,SMC,TD3,PPO,SAC,Hybrid
72.817217,86.4750305,75.7001279,86.6083235,86.907406,83.5151978,91.9266008,93.4078009
88.8521465,81.9136276,73.1879392,85.1213363,91.4131532,81.2311696,90.3948664,90.1266727
85.9597262,87.3450969,76.6295786,80.3324008,89.0475558,80.9513497,91.0791685,94.6414329
80.4922903,85.6546214,70.2815347,80.5891836,88.1428492,82.166002,90.0714191,94.1364083
77.947477,81.8556617,75.3732615,84.1351312,92.9271904,78.2852152,91.5674504,93.012149
79.6799869,84.7223367,75.1193516,81.8681315,88.5354268,82.688218,89.8099761,92.0291918
82.4294346,80.7207008,67.9132112,84.1054691,91.8580804,77.7851851,90.9467658,90.6311556
82.0110934,79.3754253,76.2288433,81.3451403,88.4329908,76.2596284,89.9375332,89.8273765
79.5325716,85.9301015,67.555796,85.9422258,88.5944009,83.3290045,90.5995635,94.5875577
81.1864761,81.4597003,72.9502202,84.1052439,85.817124,80.2693527,87.7776508,94.5613499
85.075119,84.9866894,77.5388457,85.4257966,93.4974335,78.838058,89.0029812,92.3798576
82.0219731,86.6235137,70.8416094,83.4830534,91.6968821,84.5851512,92.1507411,91.8037414
73.7789057,82.320126,80.2895623,84.9505944,89.2834737,80.7296314,89.9555527,89.1069992
74.6287744,80.9407916,65.2828927,85.036387,92.2762569,84.0347312,90.6923907,88.3903009
76.5405454,86.3831669,67.7520479,85.8881006,94.656419,81.6865982,89.588298,89.4658163
79.436616,82.0273321,75.9861511,84.7437965,86.2049478,81.2193814,93.0389524,93.3976347
76.2343402,81.7747912,83.4229808,85.2535056,91.2749035,79.7426565,92.5603788,90.954654
74.8499525,85.7945505,70.7681716,83.0457669,90.5969912,81.9569259,90.3512176,93.1528364
81.3252929,84.9747538,80.3958434,84.5402606,84.6108831,81.1453221,90.6086692,95.4539323
76.9482301,86.1142904,72.1505055,86.1772057,87.7560213,81.8269333,90.2072699,91.058494
75.2754233,83.7006502,73.8854449,87.4880087,88.5778154,83.0062802,93.793195,91.4657468
71.6578249,79.2746072,73.9768826,84.3777413,89.3865001,83.4019924,94.1717446,91.2491353
75.0021074,85.6881459,72.1078088,85.4493881,87.6555133,76.9331328,92.9657746,91.3413365
84.959821,83.0017064,79.7761513,81.0068866,90.2546082,78.2439031,91.8829144,91.9138653
78.6362799,79.7564524,73.0308959,85.4698778,86.3286514,83.8039615,88.2483867,93.0947397
84.4239659,82.6838022,65.1985355,81.5199561,89.5055282,77.9354133,92.1930389,93.5726193
83.9822044,85.0296945,74.5314482,85.3905287,91.560639,85.2400126,93.2980988,93.8288536
78.223838,79.1286898,72.9078144,87.0289928,88.0112447,83.0298259,91.0345173,93.6628952
77.8611755,88.3810578,72.3305293,86.5964542,84.8540808,78.1048221,88.2686651,89.5959752
80.6275031,88.3463808,79.4412563,86.7393574,91.0872843,83.9689039,90.652524,92.9818387
"""]
if __name__ == "__main__":
    main()
