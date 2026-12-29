"""双条件分组气泡回归  /  Paired condition bubble regressions   ·   bubble_pairs
对照两个工况中分组测量的线性关系和样本权重，实线为普通最小二乘拟合
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_bubble_pairs.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  紧密一致   /   prism   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
  02  负偏差   /   duo   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
  03  正偏差   /   tide   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
  04  异方差   /   spectrum   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
  05  非线性偏差   /   thermal   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
  06  离群点   /   balance   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。
参考入口  https://matplotlib.org/stable/users/explain/colors/colormaps.html  ·  https://www.mathworks.com/help/matlab/ref/tiledlayout.html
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
        "name": "紧密一致",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "prism",
        "rows": 90,
        "cols": 5,
        "seed": 1643029061,
    },
    {
        "name": "负偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "duo",
        "rows": 104,
        "cols": 5,
        "seed": 2028467199,
    },
    {
        "name": "正偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "tide",
        "rows": 112,
        "cols": 5,
        "seed": 266388329,
    },
    {
        "name": "异方差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "spectrum",
        "rows": 120,
        "cols": 5,
        "seed": 293885642,
    },
    {
        "name": "非线性偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "thermal",
        "rows": 144,
        "cols": 5,
        "seed": 1719887452,
    },
    {
        "name": "离群点",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count", "Measured_B"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。",
        "palette": "balance",
        "rows": 128,
        "cols": 5,
        "seed": 2139764710,
    },
]
KEY = "bubble_pairs"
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
    figsize=(9.65, 7.24),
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
        pair = KEY == "bubble_pairs"
        x = D[:, 0]
        group = D[:, 2].astype(int)
        count = D[:, 3]
        if not np.array_equal(group, D[:, 2]):
            raise ValueError("Group labels must be integers")
        if (count <= 0).any() or (group < 1).any() or (group > 8).any():
            raise ValueError("Use groups 1 to 8 and positive counts")
        ys = [D[:, 1], D[:, 4]] if pair else [D[:, 1]]
        if pair:
            f.clear()
            aa = [f.add_axes([0.088 + i * 0.466, 0.26, 0.395, 0.595]) for i in range(2)]
        else:
            aa = [a]
            a.set_position([0.119, 0.212, 0.822, 0.648])
        rng = withPadding(np.column_stack([x, *ys]), 0.06, 0.07)
        groups = np.unique(group)
        keys = sorted(set([count.min(), np.median(count), count.max()]))
        scale = (134 if pair else 196) / count.max()
        for j, (b, y) in enumerate(zip(aa, ys)):
            for g in groups:
                mask = group == g
                b.scatter(
                    x[mask],
                    y[mask],
                    s=scale * count[mask],
                    c=[P[g - 1]],
                    ec="#535353",
                    lw=0.36,
                    alpha=0.85,
                    label=f"G{g}",
                )
            b.plot(rng, rng, "k--", lw=1.16)
            b.set(xlim=rng, ylim=rng)
            if pair:
                fit, e, lev, sd, q, mu, se = regressFit(x, y)
                half = tcrit(len(x) - 1) * sd * se
                band(b, q, mu - half, mu + half, ink, 0.17)
                b.plot(q, mu, c=ink, lw=1.55)
                slope, intercept = np.polyfit(x, y, 1)
                b.text(
                    0.045,
                    0.936,
                    f"OLS  {slope:.2f}x {intercept:+.2f}",
                    va="top",
                    transform=b.transAxes,
                    weight="bold",
                    fontsize=9.5,
                )
            axes_label(
                b,
                xl,
                yl if j == 0 else None,
                (["a)  Condition A", "b)  Condition B"][j] if pair else None),
            )
        handles = [
            mpl.lines.Line2D(
                [],
                [],
                ls="none",
                marker="o",
                ms=7.3,
                mfc=P[g - 1],
                mec=ink,
                mew=0.5,
                label=f"G{g}",
            )
            for g in groups
        ]
        f.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=min(8, len(groups)),
            fontsize=9.5,
            handletextpad=0.25,
            columnspacing=1.35,
        )
        sizes = [
            mpl.lines.Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=ink,
                ms=np.sqrt(t * scale),
                label=f"{t:g}",
            )
            for t in keys
        ]
        f.legend(
            handles=sizes,
            title="Sample count",
            loc="lower center",
            bbox_to_anchor=(0.50, 0.015),
            ncol=len(keys),
            fontsize=9,
            handletextpad=0.25,
            title_fontsize=9.3,
        )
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
SAMPLES = ["""Reference,Measured,Group,Count,Measured_B
76.3902058,75.4395427,3,100,73.3130998
20.6944836,23.8128987,7,50,20.8082025
27.9556615,28.687835,6,50,25.4282706
55.9484716,52.8202257,6,100,52.6077921
20.1534616,18.8418999,6,10,19.0636867
13.6295801,12.717293,5,100,17.6289301
39.6381838,41.2274557,8,10,40.7874766
19.2068419,15.9760933,4,25,19.7757002
66.3562453,67.3517049,7,100,62.6742882
45.1721951,43.7634982,2,25,47.1616245
81.1483523,81.7748617,3,25,73.5468813
14.6026384,15.6078962,6,25,13.0571685
51.976985,52.4553277,7,100,54.4990942
20.2171641,20.1828505,4,25,20.8537087
20.138349,21.702818,3,100,18.2011739
25.0200667,25.7233774,8,50,21.2737244
26.697872,24.2496699,1,10,24.469519
26.4418197,29.2365483,8,100,32.5812063
58.2947388,57.4883942,4,25,55.8853381
53.6882973,49.2488314,3,25,46.5535908
14.8622969,17.7168275,5,50,14.5271561
51.5394561,48.7614913,1,25,47.0715561
63.7437494,61.6204532,1,50,61.391416
35.6623608,35.4015115,5,100,31.3360899
46.934279,42.2293967,3,10,36.8898314
84.0914859,81.7952547,5,50,77.0581861
52.1011619,55.907476,8,10,51.819379
20.1454696,20.9817185,2,25,26.2312752
51.1038667,48.372796,3,10,47.4746111
59.2747606,59.5978238,7,10,57.9325697
14.6153164,17.4359336,5,25,13.9631392
60.4094301,56.8923065,5,25,58.9666254
59.7605222,57.3379867,5,50,57.511225
44.1525041,43.0096149,1,50,42.140403
28.9036159,27.8155548,4,10,26.4440351
81.4199473,79.4283389,2,10,78.6826131
27.6725233,30.0068099,5,50,24.5544413
33.995442,35.3766898,3,10,36.0935648
66.6668761,65.1602296,4,25,64.3233086
36.307584,38.5501814,5,25,31.5682531
59.5115909,59.0810926,7,10,59.397129
5.55387816,6.02295183,4,25,9.11066545
26.6398032,22.6729085,1,25,21.8230539
62.5699642,60.3398137,5,10,59.6455525
23.5563659,19.0293299,2,50,20.974406
26.1770758,21.7094682,2,10,27.0223192
62.3837054,62.9531966,6,10,61.8999205
25.9894287,25.4409603,5,25,26.4254107
23.3422384,23.1616303,3,100,17.63055
21.1459735,19.6415967,4,25,18.935319
67.8583518,68.2959503,7,50,64.4452341
19.7179446,20.3556211,7,50,25.517739
60.7408976,58.0958327,3,25,57.7612116
22.7187255,19.3811956,3,50,23.8760753
26.1984071,30.3471832,8,100,29.2556206
35.0536075,35.8302436,4,100,34.5328376
38.2969752,41.663158,5,100,34.3785691
18.9128075,25.5192057,7,100,25.4212086
54.1986289,53.0415984,3,50,50.1090767
47.2939626,42.9903762,2,100,47.7066644
55.265149,58.8495569,5,25,57.6266863
35.7980844,33.5777153,4,100,28.921692
34.6731584,33.441,5,100,34.2000475
41.9604376,41.1256978,1,10,39.5291454
19.5248317,23.3485775,7,50,21.1147453
31.5532009,28.0508976,1,50,32.0712282
66.9909588,66.475777,4,100,62.9406227
42.0418813,41.9470095,6,25,41.0664486
37.3913061,36.8578032,6,10,37.4734892
17.3921862,15.7225494,4,50,17.752848
30.4110492,27.2987891,8,10,32.0540319
52.3580134,53.9737349,8,25,50.1336149
49.7489066,46.0104833,1,25,46.7439235
40.137576,44.0975599,6,25,40.5984582
50.3955685,53.4383344,4,100,48.1486657
29.2274959,28.0855611,4,10,30.0614249
24.5492827,23.778906,2,25,25.6230506
59.7253639,62.0747442,5,50,54.2988179
33.3030564,34.9379466,7,10,35.2461686
39.3563757,38.7895296,6,10,39.8982682
24.4318919,25.0720167,2,25,24.7512808
30.907369,29.9461126,3,100,24.1172351
34.6032882,35.3464449,1,25,31.104036
43.8180909,42.9140455,6,10,39.0838761
15.8757958,13.7922654,1,50,16.240245
21.9291669,19.7891812,2,100,11.6897352
36.8295662,36.4377309,5,25,40.1411761
33.9076194,30.7522473,3,10,34.8393099
33.4053994,34.9856946,5,50,32.3177872
41.0948895,45.2367659,7,10,38.8267186
""",
"""Reference,Measured,Group,Count,Measured_B
36.548575,27.6778252,1,100,28.0459643
27.54332,25.2685331,7,10,28.4896209
53.8286151,50.2797108,3,50,48.0842318
62.3254165,55.674546,4,100,51.6944156
41.6880822,40.0109603,5,50,34.9694007
34.1343054,35.2685524,8,25,31.6268735
32.0134274,20.0809074,1,10,15.2977748
42.1217477,34.9499778,4,100,28.6358498
9.93377687,-0.669277751,3,10,16.7192699
34.1573877,27.5889758,6,50,42.2033779
30.6078592,24.26861,4,100,37.5579227
39.2063405,40.4831092,2,25,35.8115213
25.9558897,15.2615393,1,50,22.0377172
54.9321831,49.6337017,2,25,42.2385443
28.9907872,25.0929638,5,10,29.4757666
46.4385474,41.6868048,6,50,33.4260543
48.3048224,46.5944609,8,100,60.2476467
46.4374247,42.5814577,2,50,34.1754049
36.2529673,31.263844,2,25,23.0964729
76.4815088,72.5817755,2,10,64.9966946
16.3541737,14.4318584,8,10,8.16247055
15.54767,8.9078627,1,100,5.2178101
36.5086096,31.6536537,4,100,32.7416924
19.5915079,14.7396951,5,25,23.5208425
24.3874401,18.7035668,2,25,25.4293656
56.578086,51.1173049,8,25,51.1941875
44.4564328,37.3367193,5,10,31.1847422
41.9389571,34.3148884,4,100,36.7827217
4.12354667,1.79273215,8,10,5.88432373
22.8302601,20.5904672,8,25,28.1900146
60.9410998,61.5386965,4,25,50.9700797
29.0160188,29.2536356,3,100,23.6205737
28.8731949,21.4614813,6,25,28.7057982
33.0456315,28.2961418,6,50,32.4788873
29.6386035,25.905353,2,50,21.0681403
63.7704952,55.4593715,2,10,59.9673009
62.932135,58.1699887,2,25,55.7955384
41.5146291,37.8404209,6,100,42.6274187
37.6794111,30.5446877,6,100,34.9981014
53.2214091,44.3571602,4,25,49.0945435
32.2897074,27.8605326,3,25,25.112219
52.5887005,48.4140638,3,10,51.5311062
77.1485403,73.8913077,7,50,64.1609222
10.472661,11.5860453,4,10,12.2300854
46.6386691,44.7432366,5,10,52.2238458
36.6106024,30.2768474,5,10,37.4440378
60.1067637,58.1042352,3,50,46.7394185
71.3631374,57.718692,5,50,63.5455044
14.7138655,16.8374174,3,100,12.3299037
61.8526654,50.0162694,8,100,58.9362151
31.7530999,22.363746,2,50,27.8641935
75.5651231,76.8215,4,25,71.1887929
35.3327423,30.7269375,3,25,25.537227
12.4851526,4.90941959,5,25,18.7168568
31.0953777,28.6057385,6,10,35.9970283
34.1503393,29.3777786,6,25,33.8925117
40.8268101,36.3410442,1,25,36.6615514
20.6925728,12.5919451,5,100,13.8169297
10.61278,5.8475754,3,100,3.60119508
27.2387739,23.8845844,3,100,16.1115683
34.639358,30.4599475,7,25,31.3348312
22.7399275,25.4539429,4,10,25.1100676
11.19146,9.07658939,3,10,12.1689383
38.270394,36.7610845,7,100,42.2706377
47.3476128,37.2459244,6,100,37.4133317
17.5316642,14.8099532,7,100,9.02010188
49.9531365,43.4817962,2,10,39.7553824
16.2391701,20.2117954,6,100,9.46796656
68.5104033,62.2339462,7,10,59.0083435
22.7312697,25.1418108,7,25,15.3824607
28.9349125,18.3847482,2,25,20.8983423
24.2658217,18.8110403,2,25,20.0757374
39.9452392,36.4964023,1,25,34.4034363
10.4848505,-0.931250838,1,10,11.077369
10.9686078,9.57273621,7,50,4.73482155
40.8209199,32.3572918,3,10,28.7772597
37.2289794,34.7778216,6,50,40.3225485
22.5603271,23.7185953,7,100,39.3617872
28.1842722,30.9432698,6,100,20.6404011
44.3696909,45.270734,5,25,42.8198178
36.6602982,32.785424,3,25,22.921457
40.3668139,34.487173,2,25,25.6093397
28.5439671,24.2447716,4,10,23.1776604
45.3470884,39.0681372,2,25,33.9402441
38.9521704,35.5089637,6,100,30.9173902
59.6682981,52.7940507,3,10,45.6657142
61.5539629,58.198857,1,100,49.8607707
51.9711279,45.08889,1,100,50.2025488
26.3018843,18.1622893,1,50,18.751531
42.4629159,32.4895031,2,50,34.2944089
76.1772251,71.5563176,7,10,72.4869775
36.6098409,30.7849871,8,10,38.7266773
39.9769691,34.6686504,7,50,38.0230741
64.5091403,61.4021464,5,25,59.8269837
69.0183797,62.6266258,4,10,63.5522593
55.0846319,46.2895827,4,50,52.9260945
57.3594629,50.9942664,1,25,46.6421094
43.304605,36.0984815,7,100,29.4970157
46.3352459,34.7204223,3,50,34.8395361
37.1138053,35.3724377,3,10,40.7734697
36.4610252,33.4587991,6,10,34.9664591
44.3254453,34.5014467,1,10,32.8766173
22.4617851,16.018254,6,100,19.6510309
15.6149958,11.1460158,8,25,18.8938216
""",
"""Reference,Measured,Group,Count,Measured_B
51.214557,60.3338663,6,100,55.2848752
24.0622107,30.9258164,8,50,28.4427047
43.7040632,51.5004208,1,25,49.1063395
47.3670658,48.7708128,5,25,55.1244589
67.5442199,72.629548,7,25,76.0776607
64.5842927,71.4292281,2,10,69.7271345
23.2834931,30.5756274,7,100,26.7119804
63.8378356,74.5894859,8,10,72.6728762
50.5990558,55.4101174,7,50,58.2171193
30.6535378,36.8795817,7,10,40.7302588
20.1696122,18.5439541,1,50,24.0759028
56.5769724,67.8082878,3,100,65.1233394
47.4299783,57.8298906,7,50,56.6187514
50.2919431,60.3258537,8,50,58.7465992
20.9467978,25.6355461,2,100,27.3560194
87.7301893,93.8336643,5,10,93.3849158
48.8261247,53.8266232,4,100,57.0631509
31.2166199,36.6826455,8,10,36.0612572
50.6311413,61.6722719,3,25,56.9228226
44.75985,48.8546428,7,50,55.5897232
67.3660929,76.7146557,6,100,74.4417616
69.5526157,73.140999,4,100,76.5847662
73.3592462,77.0629382,2,10,74.9368469
43.1946437,51.5625132,4,100,53.8914472
59.1815758,70.4479883,3,50,61.7650291
28.4878684,32.5982144,8,25,38.6217175
31.5635469,34.7058484,3,25,38.0654529
46.8497613,57.5712476,5,10,54.3030276
27.0903183,28.3266064,5,50,32.8579892
26.0179968,26.3516129,2,50,25.2002533
17.7596206,20.5613747,1,10,27.1663889
21.1979353,30.4152448,8,25,30.9781785
53.9081173,65.5259369,8,25,65.5038541
41.8692932,51.7266079,6,25,49.5500324
41.8267326,46.2263628,4,25,45.2079103
57.5878227,69.1333478,6,50,65.8504059
40.039293,44.7375939,2,10,49.0173792
19.1975219,27.3460272,8,10,29.5706485
54.52173,65.0970965,5,25,56.7546101
62.9928774,68.9339387,1,10,66.4314055
54.3109248,61.1758578,3,100,58.6102085
25.3223738,30.9064223,2,25,21.7554331
30.3996807,34.8832661,7,100,43.5689282
67.122878,71.2083473,4,25,71.7130946
35.061826,41.5385676,2,50,38.6750578
21.4759419,27.8074437,3,10,26.4845051
44.9289723,45.196336,3,50,49.9921958
49.4072237,58.7386624,7,50,54.126015
27.6003647,27.1726942,1,50,29.0045956
77.9066582,88.0819822,8,10,86.5251349
43.4163618,52.7592035,3,10,47.2129338
39.7886752,47.8477827,6,50,49.9634062
57.0761723,62.0834431,2,25,65.3435318
11.5747809,14.7022217,4,25,15.4590162
45.9252702,47.9867561,8,10,54.8826531
54.6130593,66.7633076,5,25,65.2509784
62.3028742,68.8428784,8,50,72.8440203
46.9119387,56.4056071,4,100,54.9981924
27.4378126,33.37825,4,10,30.2646326
37.7494464,42.4198231,4,50,39.1482263
40.0163671,50.34452,7,10,51.0147493
44.4289707,50.1774148,3,50,43.5658978
22.6691017,27.6576245,6,100,24.9823989
80.5714339,87.3124039,1,10,84.5268601
57.3719137,62.3913267,2,25,55.5008983
38.8002773,46.5019721,3,25,40.9745803
28.2692588,27.8496143,2,25,32.072656
36.776911,45.2968511,8,50,41.7227966
20.9241804,23.7673495,7,10,31.8318703
27.3352629,33.2344004,4,100,32.4811311
48.6997936,54.2237248,4,25,55.9511386
35.3321303,42.1799071,7,25,42.3695936
13.8448232,17.5919862,5,100,26.9253816
26.1600031,32.7934022,6,100,31.5439928
27.1081466,31.6114061,2,10,33.0186095
50.1837241,57.9274004,2,50,47.3664023
48.7951311,55.1299798,5,100,52.1589178
32.3625474,41.4825852,7,25,47.0679802
14.8557234,21.7273047,5,50,18.8300635
34.1795089,41.6751431,5,50,43.8866004
40.3804882,45.6727189,2,50,45.1050101
19.3303695,31.3214804,8,50,27.1915575
85.8336021,90.2500068,1,25,88.5022062
60.0115952,70.2326829,7,100,68.4078919
44.169412,50.6378842,5,25,51.0586563
20.3835386,21.6936259,2,25,21.9419023
38.0448547,44.0193436,2,50,41.8803259
22.8473451,23.4775619,1,50,27.7911966
16.1197206,19.3709636,5,25,25.901103
23.8097046,28.9975244,5,100,23.8962203
60.7655598,71.2049145,8,25,69.899462
37.6472478,44.8223477,6,25,43.2541591
56.8243679,62.7378643,8,100,66.4590254
13.8514061,18.8433044,3,50,19.982096
15.1700773,25.6167763,7,100,21.772157
72.8664009,78.7372416,5,50,77.5571124
43.3215355,47.3182304,6,10,49.0670941
7.84818233,10.0227195,5,50,15.3648876
58.3919838,59.5156299,4,25,64.5155877
48.4885806,51.0779592,3,10,54.0277858
19.7442247,25.9167736,3,25,24.1553073
46.2639389,52.2850732,2,100,49.4024369
25.1085453,28.7819755,3,25,29.5409197
41.1243559,41.0277634,1,10,44.5000054
82.0834975,92.3660633,3,50,81.1177557
26.4810885,31.6508905,5,10,36.2760376
32.495297,40.0948725,5,50,38.7583395
18.3894651,22.4385346,3,25,23.6684426
31.3481327,38.7650268,7,10,40.8999325
44.7931518,53.6554377,3,50,44.4658215
34.1701476,40.4268492,4,25,38.8600842
25.5675166,28.1602569,4,25,35.1935145
""",
"""Reference,Measured,Group,Count,Measured_B
44.352674,43.9030022,6,100,60.3436083
26.0442434,19.4783556,3,100,31.664971
32.2252036,37.8772396,1,10,42.9442974
26.1386678,13.6972311,3,50,27.5283993
52.0617528,55.6647445,3,10,55.6815222
22.4931996,19.2002018,2,25,19.1961982
53.7106543,51.621818,4,25,54.1835513
58.6916282,65.290589,4,100,64.3440123
62.1562961,58.8722206,6,25,80.1564585
34.0284641,24.8884344,2,25,36.0933247
34.2518176,27.5207615,1,50,39.6776402
54.6978651,41.8187672,3,10,54.9519058
46.8536678,41.8713441,2,50,50.7538166
19.5024422,19.7448469,6,10,23.1347122
26.7370181,26.9225757,3,25,33.2188676
64.2955886,55.3968002,4,100,52.573337
60.554564,62.4144626,1,50,45.6924504
22.5451599,24.9689758,4,100,31.5640762
22.4890804,14.8227572,6,100,30.7477099
9.3487859,7.67130564,2,100,9.41138427
68.1050385,76.8318393,4,10,77.2726773
60.5445558,61.5763372,7,10,56.5852038
37.9350998,31.9199468,1,10,38.4517918
47.013867,46.2151078,6,50,39.5714655
21.3593208,20.2739748,7,100,26.8974914
58.4955334,70.6524973,5,10,56.1309851
43.7600454,49.6887391,7,25,38.1606559
76.0072968,84.4464631,7,50,80.6934147
41.0087758,42.947605,7,50,40.0588444
45.1527091,35.9215781,4,25,40.7277178
48.7431396,45.2453165,7,25,60.1683374
50.7145768,50.5376358,6,25,68.4431596
59.9274359,66.3449343,6,10,68.6134393
45.8536305,61.1074688,8,100,59.8235973
57.2978868,56.1326954,6,100,59.3910638
33.1398208,27.7040208,1,100,38.2043112
32.5546228,34.0045093,6,50,24.9193791
64.4823023,61.5279819,3,50,49.9586057
39.9408037,31.5147427,3,10,28.9146404
64.9178144,74.1799663,1,100,81.9111246
19.693649,16.2027421,1,25,15.4723925
56.300856,55.7847804,3,10,57.8433633
28.2065033,28.0458273,1,10,30.5844957
21.0534649,20.9679195,5,10,20.1659468
45.8032692,40.1187835,2,50,21.7051891
64.4435708,66.9866548,1,10,67.0111802
23.6125803,26.7340524,7,10,29.8189704
31.0104583,26.5143761,4,50,46.0773903
24.136949,21.7666148,7,25,17.1374034
69.5425793,62.422471,5,10,64.3897906
18.9949912,18.3765668,4,100,25.2202273
50.5082777,48.5947986,5,25,46.887107
36.2591579,33.9380377,1,100,25.8176277
21.444112,24.0507202,7,100,16.7114742
40.978778,37.517153,1,10,38.894977
24.5413796,31.3082328,8,50,30.3872178
50.3429697,41.5004868,1,100,36.4600797
32.8938197,29.9498212,6,25,24.2421466
59.9526159,57.7608421,4,10,54.6526295
49.5673444,54.0914894,3,50,53.5445828
36.5215983,41.4512836,2,25,40.354718
15.4320392,12.0117452,1,10,22.3293551
13.6227473,16.2321476,7,100,11.5406297
29.7833029,34.748619,2,50,36.1950939
32.5726053,36.8361918,2,50,25.8559749
30.3628649,30.5180542,4,10,25.9508179
9.8699942,8.56683088,8,10,15.2371856
26.2171417,20.31231,7,100,23.4682272
57.9684669,58.8608562,8,50,59.8419777
11.9718846,5.94872102,3,10,1.5858234
80.4582386,74.7554854,6,100,85.573297
20.5104626,24.9866568,8,25,14.9040282
62.4472669,65.9275186,3,25,44.5097912
36.2932018,26.8857589,2,10,49.8255126
31.7642772,37.6528068,6,10,45.4541341
33.087592,33.6858357,7,10,35.3396607
53.8464821,49.6656643,8,50,51.453631
73.293105,75.7347898,3,100,77.4105235
16.8066208,11.6238498,1,50,6.79022788
57.6391715,66.5365224,5,10,52.9793206
57.6773822,53.7784661,3,100,47.3597466
31.3227443,34.0668572,6,25,28.14926
73.8137293,56.8900541,3,50,58.3098309
13.7977628,12.6282741,1,50,18.3359677
34.7459662,32.6849926,3,25,26.9521356
54.9851683,56.6318472,8,50,65.2399786
22.3475388,26.9927197,6,100,30.4941646
44.7283429,47.8763127,2,100,32.3849827
27.2540971,24.3029441,8,25,20.4370079
51.6342111,58.2823277,6,25,63.5824655
16.0952048,22.3228314,3,100,11.7400984
45.6604403,52.7761081,8,10,45.038904
49.0688563,51.7326301,2,10,51.0283044
40.6221189,37.0092274,2,25,51.6184965
20.0283337,22.2930364,4,50,12.3678262
35.9303387,40.2846505,3,25,31.9153972
45.7529735,37.592934,6,100,33.160612
24.2196018,30.5437491,8,100,39.615285
15.8340187,17.1191312,4,25,15.7282751
20.4541165,17.9615229,6,10,16.7067169
43.8373691,49.2629569,7,25,47.5417399
34.9911958,32.0609757,3,50,34.2639057
46.511194,41.346061,5,50,34.9047857
47.0257984,48.4627604,2,25,36.0030153
83.6896814,87.4295096,8,100,99.537864
83.1556762,78.5484913,8,50,87.0019642
42.0605747,44.4665835,7,50,51.6184755
20.2984672,24.3475759,2,25,16.9084038
69.0472734,71.1348586,7,10,64.2441472
21.8219365,16.6936393,2,10,13.6987889
40.4582023,48.1771314,8,25,41.0607584
20.2730012,17.9274445,2,10,25.2291576
49.7359945,52.4792533,2,50,61.5715592
44.171782,51.9650165,8,25,49.3823335
15.6674152,16.8650015,4,10,0.836778935
39.6861395,37.0197087,8,25,48.2226475
83.3088244,76.7079276,4,100,72.2589953
30.2264019,25.367374,4,50,26.1745758
55.3163871,45.6028119,4,10,68.1448715
64.7986938,71.5072566,2,100,51.5307226
""",
"""Reference,Measured,Group,Count,Measured_B
21.1190944,22.3585847,5,100,23.2336423
44.7934032,38.390957,7,10,42.5506557
59.849305,57.512184,5,100,58.9630742
7.13975903,11.5358032,2,50,8.83288913
43.0321075,36.8971442,4,100,37.6768599
74.529282,68.6606817,2,10,62.2219321
19.6185493,19.9405809,3,25,22.6263346
55.1469366,53.2482643,8,100,49.5732257
48.1834655,45.3548471,5,100,53.1407695
62.2309215,57.6126075,5,100,56.1596828
27.8735149,19.7908827,5,100,31.1939496
34.4720727,30.9315967,6,25,35.7453271
34.1526487,28.8076353,4,100,33.2754843
65.7906544,64.9221484,4,100,62.9050114
44.4869832,36.4075045,3,10,41.4889885
44.4149074,44.081692,8,100,47.5300843
32.5597913,33.6933873,7,10,33.9672958
54.8833418,55.3110087,5,25,55.1276449
47.9001327,49.349537,6,100,53.3287868
40.4713337,40.1348437,4,50,36.8933419
40.5417453,35.0560967,2,10,34.2919532
41.6581624,48.5426167,8,50,38.8747787
46.2969086,44.4185955,7,100,43.0247862
34.0830775,26.8343576,1,100,30.658481
43.2667605,40.6027566,2,25,33.5406478
29.5357716,29.9921544,3,100,25.0768922
29.3382068,25.3128776,7,25,25.6706701
45.0890974,41.4474018,1,100,39.2973269
6.21609393,4.92048681,2,10,14.101305
29.5322532,24.3761319,1,10,25.1218127
38.7090193,35.2138446,6,10,36.4540575
86.3228304,96.0126158,8,10,89.5658088
66.3492865,63.626376,3,100,63.4115298
52.7719615,56.1608406,7,50,53.9696157
35.6200082,30.3136723,3,50,37.9940842
79.8448181,83.3251254,7,25,92.8822995
38.729095,36.1275592,4,50,39.0427106
26.9994749,21.6373344,1,25,22.0927093
23.4390455,23.1090092,7,100,24.3979997
12.9290945,11.5369808,2,10,15.4749175
23.265375,23.3226045,8,50,19.7026278
3.70281033,6.76970544,7,10,12.8706344
38.9659807,36.6295125,6,10,38.7016873
59.5519548,58.5835488,7,10,56.9700301
19.5604597,20.2954485,7,10,21.3233758
21.9965401,20.0949999,3,10,18.506766
28.60662,26.2133461,4,100,20.0791962
36.9078987,32.8434975,3,50,27.2764093
48.3065365,42.7897079,3,100,36.4862492
20.6207772,18.9294398,4,25,17.5504159
53.156664,53.870531,1,50,45.9146076
40.0115598,33.5394053,3,100,38.0852701
23.3261829,18.1563392,3,10,14.8363161
16.7489186,20.1545426,2,100,13.292681
29.679898,28.0820379,8,25,30.1075357
14.7326048,12.5649178,3,25,18.5089219
53.4709062,51.697661,8,50,54.5436954
57.0414314,54.9381343,8,25,57.6440065
39.7224274,34.0121185,2,100,31.1807617
46.6156276,46.5989658,7,50,36.6993426
21.9578163,17.9418016,3,100,23.2415799
40.3714633,37.4149069,8,50,38.893077
5.13860754,10.1105355,6,10,12.1623202
44.7130325,39.8583374,2,50,47.2447038
67.4321599,66.2549385,3,25,61.929207
45.0442361,37.5055129,1,10,35.5521081
19.4791472,17.4171822,4,100,17.512792
45.6712328,38.510394,6,50,38.780232
19.0218035,18.2360812,3,100,22.1660602
79.6586749,82.4395714,6,50,80.4466261
67.7912333,69.3647354,5,10,68.4003875
39.9342383,37.1570902,6,25,34.6088629
57.4340163,55.7064294,5,100,54.7897685
55.7989903,59.0628633,8,10,55.3548761
7.61203505,9.90895199,4,25,15.5774652
34.5136315,28.7920703,2,50,23.7691614
35.3796305,33.66092,2,100,31.3853182
29.8544622,23.3540903,3,25,25.744289
38.871189,29.3524566,2,50,32.8473583
34.1936812,32.180304,7,50,32.7552687
22.7097142,21.530271,5,10,18.2425629
84.0383807,84.6303896,8,100,88.4148064
27.2890929,30.8888036,5,25,23.5548817
46.4076705,41.1942322,5,10,44.6023198
15.2001305,13.6046677,2,100,14.4092992
48.6042047,49.4842182,7,10,49.1027133
31.2774,24.5756325,2,50,24.1043359
40.0189288,40.0375654,6,10,31.7655099
33.7040232,32.9301506,8,100,34.1988493
30.1822995,29.1372865,4,10,35.6715998
15.1620651,18.9268596,7,25,18.7987683
36.2462675,30.4669846,4,100,35.6979428
13.4666884,14.3808338,4,100,20.1753389
43.765959,38.3421076,5,100,37.6053155
62.0850481,62.2206278,8,10,63.9132292
72.3259504,72.4999894,6,10,68.6695685
33.9123046,35.8060803,7,100,30.8227764
63.8767458,59.9677866,3,50,65.2486762
53.7388642,53.5303035,7,25,51.137364
8.81964466,4.8810771,2,50,9.86680978
24.515314,22.4032596,7,50,19.2856694
47.5024757,46.4396768,6,50,44.1251029
18.5910338,20.8011686,5,100,12.3660554
54.538309,50.0968592,6,50,55.2618687
24.4368698,23.1533529,4,50,19.3344714
27.8069675,27.463928,6,100,26.8860454
42.5891634,42.4851939,7,100,39.5316787
25.4577833,31.3047757,8,50,31.8407177
69.7224415,71.0958347,5,50,66.8107703
18.1439043,17.0179198,7,10,12.5436075
30.220662,28.2071958,4,100,23.7281365
17.6274301,16.2639106,5,25,11.2373963
41.9008089,38.918179,3,50,42.3277055
16.4981403,12.7879291,2,50,13.6281757
66.523355,62.1244679,3,25,68.1465884
43.2344509,41.3306192,2,100,34.1355689
54.1575965,51.3783992,2,50,48.5066178
49.1405409,47.4220968,7,100,43.6249646
44.8362262,46.8345896,7,100,44.5537397
21.9966402,21.5576227,4,50,24.6743939
69.2576088,72.0188189,7,10,71.5476779
55.0422369,48.8189133,3,50,50.1035485
31.5868337,29.7470753,7,25,34.5463423
56.8114374,57.3236187,7,100,53.8894715
8.95092295,10.3633412,8,50,19.0657208
25.1780675,26.7271793,5,25,25.864381
67.6729536,67.3957303,4,50,66.5538059
21.8318583,19.8756515,2,10,12.3808123
29.9022372,29.1306056,2,10,33.0927867
22.2967976,20.2061328,5,25,24.2250794
38.2795753,35.8814925,3,10,33.1363661
49.1508347,51.054312,7,25,50.7790565
42.6220447,37.5636989,2,10,34.278724
46.0169197,41.8381704,2,50,42.6593007
71.3369366,74.1617503,8,10,70.5735628
17.0204255,15.7527128,5,50,13.9725441
56.0109398,58.0679357,5,25,56.9194674
41.7274887,35.8123571,4,25,33.4526829
37.4006279,38.0407804,8,25,38.9681278
42.2820407,39.5165561,4,100,39.8503155
60.0034129,60.7178912,6,25,61.7466751
31.0243399,24.2406981,5,100,32.1661945
47.7520291,43.5385375,5,50,47.2401793
22.7049797,18.3647371,8,25,26.5107064
""",
"""Reference,Measured,Group,Count,Measured_B
55.8879388,57.4700651,4,25,30.3817538
35.8589381,40.3826668,4,50,42.2064003
32.4172526,39.3770675,6,25,30.2925235
62.3374177,63.3759227,3,100,65.1870119
7.53604693,15.1150847,7,100,15.8905954
56.0259247,54.9909933,1,100,54.3424502
47.9931452,49.9049964,1,10,40.0554785
4.95848761,5.56573039,7,10,12.1667162
4.45075925,4.23685238,4,50,5.36635848
50.0144991,54.2813621,6,100,48.0657963
48.4987441,48.4889901,7,100,56.722707
27.9291202,31.3701043,8,10,32.6219856
41.5689513,44.0240495,2,25,39.3648937
54.1577601,63.1850798,8,25,57.5249477
43.7196609,45.1792958,4,25,44.9924193
17.8727893,17.5772472,3,25,20.5717236
18.2002288,14.6840108,1,100,19.5189561
47.3007669,46.8320111,1,100,44.353168
40.7847972,41.9382781,4,50,42.0785533
25.6549406,27.8559605,2,25,23.0778026
18.9411971,18.8459404,1,50,15.6461438
27.0693208,27.5502539,1,25,24.3615473
29.8311885,32.792831,5,100,39.779128
55.0102625,55.4544577,2,50,57.8600328
31.712862,31.9734388,4,100,34.2542314
64.0695213,66.9474808,6,50,65.8303927
51.8956463,47.3673673,5,100,67.9331713
12.2155847,12.8687137,4,25,8.10384718
29.559559,33.1968109,2,50,32.7104792
28.9367649,29.8801255,2,25,31.0523336
48.2167824,45.709031,1,50,44.3958956
43.5242341,40.4321691,2,10,45.4013181
49.194393,48.4554935,5,50,48.6008053
15.4732914,19.5940448,7,50,28.4903635
61.4173834,64.9534016,6,100,61.5994493
57.0102719,58.6056784,2,50,57.4824532
35.3828943,34.1824051,4,10,34.5699525
52.4766441,50.852378,1,100,49.6094511
32.3124542,33.5277933,2,25,35.7353215
78.7945957,80.2194583,5,10,78.8390025
14.4533771,13.1536855,4,100,12.5906219
26.7315444,35.7200754,7,100,30.7122859
64.5176828,64.8613784,4,25,63.088813
20.7525357,17.7881031,4,10,19.8850724
37.6028764,40.0746707,4,100,32.7311286
27.1892498,33.3037004,8,25,28.2287514
53.0087724,54.0744427,3,25,59.3120363
30.7065926,29.3134435,1,50,25.1510798
58.796386,60.6511341,2,25,57.3795753
8.87017775,12.7836744,4,50,14.5775158
10.5871164,7.10706236,6,50,15.8600482
14.1041429,11.2755875,1,100,20.9722748
36.4205355,73.7671676,8,10,41.5848784
40.3377602,44.3017863,6,50,41.298586
37.8523308,39.1137786,6,50,39.0977536
28.1469171,33.5388517,6,50,31.4478188
63.5784318,66.8728223,3,25,62.9813193
58.3978076,59.5342073,3,50,53.41273
63.3851609,67.5973047,4,50,69.4139241
45.5842574,47.2818386,1,100,47.9379325
38.3015141,39.9946625,3,50,35.4437226
32.8539827,31.374699,3,100,35.9917338
40.0700324,43.5515511,8,25,49.8049798
48.7542077,49.4325051,1,10,50.4099567
35.6736455,35.1358203,3,25,36.4078164
71.602482,66.2771513,2,25,66.3359603
54.0488341,55.8140205,1,100,50.2867454
53.0575515,59.1475202,7,100,57.2062506
54.7625928,53.6542203,4,50,59.5586559
20.5621534,21.4910523,2,100,25.1669748
41.0999538,39.7546911,1,10,41.4827479
56.266944,61.4049266,7,50,72.6693053
56.5427339,58.1816237,6,100,58.7988734
9.77703024,12.4099751,5,25,18.7529755
35.5284399,36.9780392,7,10,46.0035913
25.9497146,25.823011,6,25,39.2382827
51.0963765,55.6888662,6,50,52.817964
50.7332993,55.4773713,7,25,59.7259626
51.932879,39.6613374,3,10,42.9392787
56.1387238,55.5885909,2,50,49.1609889
33.197813,38.6584654,7,100,32.7063786
61.1741459,64.866109,5,50,67.3648782
42.9360813,47.0596514,8,50,48.0441374
28.3241532,33.82289,7,100,26.3074517
26.6161201,28.0100211,3,50,31.0041782
78.1576762,82.4367111,2,100,68.6460687
52.1375399,55.1603613,8,10,61.3642735
28.0238177,27.7565966,2,25,28.3039983
31.0537868,32.5345424,4,50,42.3825951
21.4833589,20.0103041,5,50,21.7715547
21.1785012,24.931588,7,10,25.2360509
39.0766666,46.199918,7,25,48.948303
29.4032491,24.6422778,2,10,31.7671692
32.9585247,37.4110647,5,100,34.7760875
32.969151,32.0487632,1,100,27.1994088
47.2769025,46.4503755,1,100,42.4283141
47.176042,51.2275802,3,50,42.9607307
32.8636857,36.8548833,8,50,43.9138113
47.043051,49.3592781,5,50,45.6857505
50.8945374,55.1765084,6,25,56.7270573
39.7019529,46.0061115,8,50,50.9555511
43.7061989,47.3213733,8,100,42.0617092
30.1042783,36.7393941,8,10,31.1455691
46.7626284,47.4641547,3,50,43.0559145
38.5620419,49.6324117,8,10,49.727092
34.8587764,37.006655,2,25,27.7687495
7.64873685,8.01748344,6,10,10.7171884
31.0696121,33.2638623,6,100,40.9254176
30.4997272,33.6028708,8,100,28.7441127
31.7253108,33.9389644,3,25,27.7784943
27.2867302,24.9802427,3,100,27.9542616
25.4317146,29.2608234,6,10,23.9344517
19.2321858,18.6142029,1,50,21.7872349
39.3992887,47.7242344,8,100,50.3245743
30.4028362,31.5206058,2,100,29.7368673
29.4476852,29.443896,4,50,32.830716
58.3578544,56.23412,1,100,62.275228
23.0394989,29.7759214,8,25,27.7216846
24.2248642,21.3863304,1,10,33.6385827
37.7373258,40.7202083,4,50,39.9556649
21.4606075,25.4175022,2,100,22.3390249
26.5267769,24.9414795,1,50,28.0463228
13.631166,11.8207932,1,25,16.8478278
49.6907754,51.7894157,3,100,55.0419318
54.0761,54.6862709,3,50,53.8539056
28.7732983,28.0324698,2,100,27.5940639
68.8008901,75.9815122,6,100,75.5318282
50.8619433,57.7992652,6,25,47.6086794
"""]
if __name__ == "__main__":
    main()
