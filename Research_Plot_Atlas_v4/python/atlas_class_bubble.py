"""分组气泡与双图例  /  Categorical bubbles with a size key   ·   class_bubble
用色相区分组别、点面积对应样本量，给出可核对的两套图例
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_class_bubble.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  紧密一致   /   prism   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
  02  负偏差   /   duo   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
  03  正偏差   /   tide   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
  04  异方差   /   spectrum   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
  05  非线性偏差   /   thermal   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
  06  离群点   /   balance   ·   依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。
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
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "prism",
        "rows": 90,
        "cols": 4,
        "seed": 804676361,
    },
    {
        "name": "负偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "duo",
        "rows": 104,
        "cols": 4,
        "seed": 922694323,
    },
    {
        "name": "正偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "tide",
        "rows": 112,
        "cols": 4,
        "seed": 1106772517,
    },
    {
        "name": "异方差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "spectrum",
        "rows": 120,
        "cols": 4,
        "seed": 1604097926,
    },
    {
        "name": "非线性偏差",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "thermal",
        "rows": 144,
        "cols": 4,
        "seed": 681289488,
    },
    {
        "name": "离群点",
        "x": "Reference (a.u.)",
        "y": "Measured (a.u.)",
        "h": ["Reference", "Measured", "Group", "Count"],
        "note": "依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。",
        "palette": "balance",
        "rows": 128,
        "cols": 4,
        "seed": 831714986,
    },
]
KEY = "class_bubble"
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
SAMPLES = ["""Reference,Measured,Group,Count
39.5395352,41.8271611,6,10
32.784536,32.5562772,7,25
36.3132702,37.2907003,5,25
26.6324779,27.6246762,7,25
57.1250333,59.3178523,7,50
19.4899501,18.920288,2,10
53.4251778,51.3786026,2,25
41.2637519,37.1729031,1,100
48.4689891,51.4142988,6,100
37.4476856,36.5037303,3,100
21.6326773,18.7754835,2,25
45.1897266,44.3800203,3,100
64.0888042,66.8909887,6,100
32.7279348,32.3084479,4,25
65.3591483,64.6904599,8,25
66.1394803,65.282644,6,50
58.8280204,58.4639532,4,10
41.8446614,44.6741061,7,50
16.1916075,17.2761236,8,10
31.5251142,30.6807943,4,10
17.0840237,20.1345659,8,10
24.5782889,22.9392123,2,50
15.9681988,20.1230767,8,25
50.6371773,47.2272024,1,100
15.0335441,16.7629249,3,50
31.7338952,35.6110611,6,100
35.2425363,31.054831,1,100
15.6984793,14.1571909,6,25
68.4051912,60.9400267,1,100
51.4877367,52.9815131,8,100
34.7908352,31.9782278,3,10
42.4176303,41.3458462,6,100
43.4413008,40.9755018,1,25
26.903395,23.4162514,4,10
40.8690612,38.6580017,1,25
27.6187477,22.7310367,4,50
35.3105685,35.7178218,8,50
37.8873614,35.3613162,3,10
38.0856344,34.5884499,7,10
21.3147436,21.1276131,6,50
29.552724,33.5143924,7,25
44.1651067,42.2909858,3,50
30.0709164,30.5023783,5,100
45.8260607,49.4315158,7,50
43.3238578,41.2781675,2,50
29.7057321,23.4157635,1,50
32.3807741,30.8351156,4,25
25.7700954,28.7450033,7,100
26.575152,27.137146,7,10
17.1911213,16.5450117,2,10
54.6746236,57.3773767,8,50
66.9874245,67.6411316,8,10
27.0638197,26.8782424,6,50
47.3472133,46.331934,8,100
65.1055735,64.6957265,3,10
51.7552663,48.9489854,3,50
57.7790791,54.33625,2,100
25.3615407,27.3404942,7,100
26.94075,22.0105818,1,10
46.0606768,43.4713063,4,25
45.8687473,41.5765589,4,50
60.4046661,55.8495494,1,10
16.4385319,17.093285,3,50
65.4966803,65.7127916,3,50
11.0339115,12.0968915,2,100
26.3911402,29.2046456,7,10
36.9594369,39.381808,8,10
40.7862101,37.7907085,2,25
27.7749098,24.3360203,5,100
53.8057143,51.733748,5,25
15.2819212,11.3580643,1,25
34.9754265,30.9997086,4,50
18.9364758,16.9049889,1,25
78.5635537,78.4457649,5,100
56.0055688,53.6907679,3,10
60.7369871,58.7354773,2,50
29.1122669,29.819136,7,100
37.1293446,33.6686974,3,50
12.8199435,9.13808886,1,50
9.34232848,10.4622684,3,10
27.3829008,24.7479466,2,50
14.8792291,14.7844898,6,100
35.8867512,36.2937183,6,50
29.4130307,29.8574364,6,25
51.4486216,50.899626,5,50
81.3035936,79.3959393,3,50
47.1397263,47.8698381,7,25
9.76141524,9.56615091,4,25
55.1780424,56.3914831,7,50
56.0122667,52.2504582,3,10
""",
"""Reference,Measured,Group,Count
12.1738304,5.02753683,3,25
49.0995074,47.4937818,5,50
38.9016439,31.5338049,1,10
36.2770357,30.0999821,4,25
40.9282888,36.1677009,4,10
17.8953661,8.23515262,3,10
67.5474446,58.4236987,7,100
17.8239401,12.7299802,7,25
43.4362156,44.9573707,2,100
62.0930358,62.1454289,2,100
28.0770499,25.7794317,5,50
21.0247485,15.8319155,1,25
27.4279013,19.0663268,3,50
43.4486163,41.5165733,6,10
10.9230057,2.86357983,6,10
9.87447644,4.75946113,7,100
59.9098585,54.8881681,8,50
42.0497171,41.3887734,4,10
25.3726616,21.3361766,3,50
23.7470452,13.4231354,3,25
68.9740354,61.9210843,3,50
34.4647018,32.9549446,5,25
40.1624876,32.9562209,5,100
10.1788495,11.2876639,7,100
33.756405,28.9194369,6,50
29.383396,24.8847959,4,50
54.725453,46.8335511,7,25
34.3536102,25.7457429,3,25
60.1814806,55.5177162,4,50
40.9263837,39.9894294,3,10
49.1987753,45.6155871,6,50
49.0641846,36.5555006,6,100
54.0774281,49.9560827,4,100
36.8500147,34.5154698,1,100
33.9963229,34.6772978,6,10
41.167912,42.907331,6,10
55.0892538,49.7946064,2,50
54.2624515,44.4400358,5,100
25.6123573,25.4404038,7,100
24.8457364,18.5123773,6,100
15.8921973,12.3274644,3,10
55.7247063,42.3659801,5,100
50.8421217,47.6679228,5,100
20.5338907,14.6726196,3,100
35.1385224,25.1652724,8,25
65.1723102,57.244599,1,100
36.9269363,38.7742973,6,50
17.3339798,12.3447556,1,25
23.7162011,10.9015241,3,10
16.707801,12.2967636,7,100
54.9295527,56.0589062,4,50
16.2512726,12.5590256,4,25
23.6653101,20.938997,4,100
32.7207666,30.0348144,3,25
42.2667808,35.856506,2,100
55.0453789,56.8424767,8,10
41.3085203,35.4132576,4,25
33.3194675,31.5665249,1,50
31.2711664,24.7191935,5,25
50.1232591,45.5288439,6,100
14.6562126,11.6606674,5,10
33.9492184,27.1895763,4,50
16.1216073,19.2503126,7,100
51.9613921,46.4860097,2,25
42.892148,30.4479933,5,50
6.80400604,4.72175206,6,100
53.821316,45.0990352,1,50
76.4885367,71.1343219,3,50
21.3830572,22.2384625,1,25
56.2799763,51.1299878,1,100
40.6676632,31.7491776,3,25
17.7784768,23.3006773,8,100
40.9426299,29.5110661,5,10
12.5612282,10.3733527,1,50
58.3479144,55.0447689,6,25
49.8167602,49.5906307,6,25
14.4146051,14.4975792,3,100
44.2694883,36.724949,1,10
27.7302372,22.0468286,1,10
29.3491817,27.1658654,8,25
69.9490028,61.9956549,2,10
15.437884,12.1159885,1,25
13.7639827,5.94824289,8,10
28.4631121,26.4142213,6,100
49.7795967,42.0829668,1,25
11.8864306,10.039225,8,50
11.8545014,10.1345962,5,50
22.8311503,19.7215651,2,25
65.8507011,60.493196,2,100
73.9486446,64.9098968,1,10
27.5648434,25.1794014,5,10
37.25768,28.7225482,4,50
16.7222975,15.233813,5,50
21.9879986,15.160695,8,10
44.972431,37.4909746,3,50
45.3325013,40.50545,1,50
9.85868324,3.07674297,5,100
47.3276317,39.5783059,3,100
18.1587855,19.8435538,8,100
15.5426616,15.4698334,4,50
43.0020431,35.034853,1,50
68.7174411,55.1282353,1,100
8.29902352,13.534735,5,100
61.7439823,51.1550179,3,50
""",
"""Reference,Measured,Group,Count
39.2137295,46.5383601,2,100
14.9584126,15.146232,5,10
65.5514108,69.2646236,4,100
23.3546726,28.5483099,3,10
18.344279,25.212001,5,100
30.5366561,37.8585554,6,100
16.6253113,14.8760366,1,10
11.6989855,19.6242939,4,50
66.0372505,75.2816639,6,50
47.5370705,53.7263071,4,100
37.3668054,42.43399,5,100
79.6316034,85.4324275,1,100
59.5171306,64.838229,5,25
38.717665,46.0457241,8,50
31.5513826,35.0625873,8,10
28.1541544,35.794314,4,50
18.2233229,20.4026121,5,50
15.0450653,22.2451414,7,10
29.9660215,39.5269834,2,10
63.2484414,69.0925453,1,100
61.0377108,65.8022683,5,10
29.8380394,34.3511514,2,10
69.702175,80.1240318,8,100
30.297698,37.1638574,3,25
22.1541793,29.1976094,5,100
57.341546,61.4989188,1,25
14.0002735,17.8594113,1,25
32.8229512,38.1788564,2,25
53.9791814,60.1103933,6,100
16.4698031,22.2087362,2,100
29.7862836,32.2668658,2,100
49.867468,53.6462375,4,50
56.8042253,60.2779953,2,50
40.1596611,46.0347319,7,50
27.3963144,31.7945441,4,50
18.5302141,28.9005834,7,50
54.4839136,59.556894,3,10
21.1650946,24.3645118,5,10
49.1431047,53.2200638,5,10
22.855941,27.7176709,4,25
55.1067256,57.8945918,3,50
58.014836,62.6661926,4,25
70.7388154,79.9086031,3,100
21.7775869,26.1757492,2,10
24.1774036,31.2845521,7,10
35.9480773,36.5676051,1,50
18.7893596,21.6707352,8,25
59.1687149,64.2350336,7,100
36.4624161,44.2184743,7,25
24.6988866,27.4239717,3,10
45.2872053,46.2481439,4,100
32.7107257,37.5779579,5,100
78.17317,88.178188,5,100
20.6387413,23.7741352,3,10
37.590711,44.4705632,4,100
38.3831302,41.372565,4,100
25.6064386,33.9734678,4,25
50.0647024,53.6986595,3,100
21.3639523,29.3084361,3,50
77.6461508,84.5217839,7,100
39.994855,43.1877371,1,25
55.0487187,65.9166007,7,10
32.7868984,42.1072749,7,10
71.7568367,80.5758458,7,50
20.7078015,21.9439191,7,50
47.964648,52.4208875,5,25
41.6342287,46.9254724,4,10
35.7808361,37.3308697,3,50
17.5419231,21.7872256,6,10
20.352649,20.924832,4,25
49.0816041,49.2334597,1,10
5.33742122,11.3941123,5,50
50.5762576,55.3557761,2,100
63.5077025,74.162598,8,10
50.5275826,56.0990825,2,100
69.8555276,82.9325002,8,10
35.8484928,39.9382468,2,50
36.584037,40.3074837,8,25
20.1467348,29.4394147,5,50
65.9972497,71.8976396,6,25
19.1672945,26.9357401,8,50
36.8463979,45.7618088,7,25
62.1244513,69.2412036,7,50
50.4522836,53.7287366,7,50
29.3023608,32.3692283,5,10
53.9166619,59.1402122,1,25
33.6716518,43.9169019,7,100
88.7539258,95.6569595,6,50
29.7275618,40.8276749,2,100
63.0560172,63.0831417,1,10
75.5105981,86.1475551,7,100
40.7009185,48.0911884,2,100
9.80263436,22.6813067,7,25
27.8698153,31.1744335,4,10
47.280885,53.0034087,5,10
39.709759,48.8293691,8,50
64.9696482,72.9338414,8,50
42.989658,48.8615473,2,25
37.8264987,44.9897025,6,50
41.6845506,43.2275565,3,10
36.1829754,39.6910396,2,50
27.79965,36.0821075,8,50
21.4095603,20.9968141,1,100
23.8576795,29.9149969,1,10
61.0910277,71.4241956,5,100
29.7964381,34.4872474,4,25
26.8457949,31.5322702,2,100
58.2435932,62.9433243,6,50
20.2914567,28.5353119,4,100
22.2178951,41.2156767,8,25
46.8336985,49.5023596,5,25
16.2663479,19.0915882,5,10
""",
"""Reference,Measured,Group,Count
47.2189756,43.451193,6,100
17.5909839,18.0641711,6,10
49.825694,40.5537062,1,50
20.4397846,19.658842,2,100
20.0846917,24.2618904,7,100
51.7360791,51.4631846,2,100
38.4277563,49.8167441,5,100
61.9967261,68.7208664,1,50
48.191555,45.4630804,6,100
50.4397466,63.1500292,7,50
69.1078887,78.070787,7,25
25.693583,30.9634803,1,50
46.3294891,46.5999108,6,100
48.0589387,48.5900695,4,10
76.7048548,93.7264122,8,50
16.0451747,20.8232457,6,50
56.765074,57.9378912,4,100
9.4368092,8.60063678,2,25
35.8945446,45.0558784,4,50
62.9685536,54.5523701,4,50
48.0599202,59.2344293,8,25
55.4324282,55.6049256,5,10
46.5433214,44.5931253,5,25
69.6292591,65.856826,8,100
41.6520769,37.1893923,2,50
56.6083029,60.635873,7,10
31.9091545,35.0916186,4,25
24.0758905,14.0576749,3,10
11.3017375,7.58524978,2,10
26.8836793,32.3407415,8,10
34.2785312,31.4554854,1,10
70.7269997,85.0399118,7,25
55.6861585,64.3853479,6,100
20.8907518,18.5338215,1,50
42.6032543,39.7673681,4,50
29.3792428,31.7974829,4,10
9.27777837,6.8234106,1,25
43.8655465,35.6956949,6,50
17.368331,18.437988,1,50
38.4186296,37.3101557,1,50
23.7042889,18.4145377,4,10
24.6096607,23.3457693,3,25
81.1231545,85.6622738,1,50
25.4470444,27.1007685,7,25
42.8386588,41.438947,3,100
54.4401397,54.9923982,5,50
24.8653813,25.1501196,2,100
35.8306403,40.7538798,3,25
53.8434218,56.9916671,7,50
23.9076102,31.9173634,6,10
39.3374208,38.6623762,2,25
28.4460466,35.2165604,4,25
60.1548898,63.8032796,1,10
58.0018421,59.7369253,1,25
44.2759773,44.4478675,1,100
28.049202,22.6432209,7,100
70.0337218,67.9651853,3,25
49.1417567,46.765569,7,50
32.580054,30.5128559,3,10
7.18733623,10.8050514,5,25
30.6009502,17.5098541,2,10
42.3625115,32.2165194,5,100
41.2999204,33.4623456,6,25
33.7655607,23.6737545,1,100
41.2776226,40.674528,4,25
60.9330035,64.0214909,1,25
56.5230786,50.4919354,4,10
21.7961677,24.7562621,3,10
50.2493949,60.5483241,2,50
40.1790204,42.0537356,3,100
41.9232777,41.0955034,4,50
24.5176678,24.4907815,1,50
15.5293364,9.93120289,2,50
62.5740621,75.2060555,7,25
25.0518645,29.8616378,8,25
53.3255942,55.672022,8,25
42.495253,44.0468909,5,10
55.783409,66.3435166,4,10
36.8541048,35.4142642,5,10
64.3227563,63.8200188,6,50
64.8040231,57.9498246,2,100
36.1289263,35.7581198,6,100
54.4211945,52.262261,8,100
35.7036823,33.6719101,5,100
58.8987942,50.5996984,1,50
39.4221314,49.7570445,1,10
35.4243385,38.8343968,5,25
31.8890383,34.8628074,4,100
15.7557181,11.5554626,2,25
49.6328578,49.4435625,5,100
44.8259793,38.8641337,4,10
27.7621298,23.856705,1,25
42.0120494,43.0650495,3,50
25.0918157,21.652473,4,50
51.1949617,56.0683619,2,100
41.6445064,43.7756362,1,10
65.4414035,52.5548172,7,10
44.8884856,49.6635194,5,100
13.6864118,18.9490718,5,100
46.2109831,49.3868507,3,10
14.1902944,11.2157095,5,25
30.9487879,41.4401348,6,50
16.6910829,13.7411657,8,25
35.3823705,36.473693,4,10
41.1621749,44.1047579,6,10
5.55756039,8.89648702,6,25
43.1771098,39.1707336,2,25
33.2363448,27.4437506,1,25
55.3238587,57.3506914,2,10
51.9554888,51.1720346,4,25
31.3347481,29.1052881,3,50
52.8723661,46.91686,2,50
38.2912841,37.2927903,2,100
40.2501071,36.6251034,7,10
25.6052799,14.9402021,5,10
27.0108209,20.8308219,3,10
32.5848948,33.60828,4,25
15.841145,20.6740847,7,100
57.9919893,47.4808009,1,10
38.2809882,42.2112269,7,25
""",
"""Reference,Measured,Group,Count
25.6286222,17.8002303,2,25
21.4361667,20.0610203,6,50
51.0929221,48.6421789,1,50
13.7907871,10.5220627,1,100
32.313861,26.4774773,2,25
24.4195754,21.4952695,5,50
27.4554019,28.6076733,3,25
45.1873471,42.0493212,1,10
22.6867567,24.6765318,7,10
39.4334862,37.4481735,3,50
34.167189,37.1228176,7,50
25.4458536,28.0116815,4,100
54.371877,49.2463547,4,25
70.5971082,68.8331806,1,100
37.4812196,35.2982395,8,100
63.4033137,67.3600671,6,100
59.2783531,58.1886749,7,100
30.0453118,29.4597681,4,100
45.1369744,40.3635038,2,10
42.7657821,34.3837605,1,25
49.1739764,50.8656154,5,10
42.9242102,42.9255167,7,100
52.7110703,54.0604393,3,10
65.4175413,62.9707593,4,10
31.7455355,27.6497432,5,25
50.8354671,54.0500517,6,25
67.0292768,68.977114,7,50
33.2843938,33.1824499,6,10
69.7610536,68.561912,7,50
12.2615378,8.62895168,2,50
26.5564726,25.138291,7,25
17.5944129,17.3891521,6,100
41.6877441,42.366268,8,50
47.3455554,50.6907246,7,25
37.2913071,39.2079153,7,50
25.1362917,25.5798541,7,25
42.5616804,41.2469453,8,25
38.2192074,35.1327696,1,50
51.2385244,52.6892475,3,50
51.2129563,48.0170808,8,25
22.5810916,17.7798401,1,100
11.5772978,11.7000669,4,50
83.4109777,84.1178138,1,25
33.8085833,29.4733288,5,10
49.3067676,44.1877568,5,25
26.9215809,24.2622821,4,50
65.8996858,64.3619054,4,10
37.1825193,38.1739763,8,10
33.6580887,26.9515436,3,25
29.00271,29.0315074,8,100
41.3986703,37.5572883,2,10
58.6154727,59.3870372,7,100
22.3184378,22.533136,8,10
68.6697711,71.9941176,8,10
43.0151916,40.416091,6,10
50.9245608,46.6285141,8,25
51.4221579,50.2044307,6,25
59.4303345,57.9754887,5,25
45.6502881,38.7374885,4,25
25.23754,21.533019,1,25
27.2006297,25.6698115,2,10
44.5499029,42.3463445,7,25
45.1403191,40.6904389,3,25
34.9355699,27.830651,2,25
34.4227045,33.0747546,3,10
32.3905232,26.9154366,1,100
26.3085165,21.6070198,7,10
50.612997,46.7896855,3,50
16.5722904,15.3610887,1,10
52.3706838,53.4389207,7,50
35.6012368,37.3688313,8,100
27.247517,26.3442249,2,100
20.9413037,19.3717532,1,100
73.210385,72.7857327,1,50
22.9423745,21.8289032,6,25
40.502552,32.2268976,3,50
40.2813807,36.2316976,3,10
46.6326717,42.6439123,4,10
75.0652673,74.4025329,2,10
39.2781836,43.5641036,6,25
61.500185,56.9464727,1,100
55.7349297,55.143441,8,10
25.4325457,24.6198405,6,100
51.7626058,47.8496686,4,25
19.5365704,18.0621916,5,100
33.9456935,36.5226015,8,25
34.8121322,41.2127563,8,10
32.0639096,29.0506951,3,25
82.3196055,84.9166332,2,10
28.1371096,26.750519,2,100
15.2728346,15.497253,3,100
57.6545227,55.6875314,7,100
40.8028497,38.03681,2,10
40.4189692,35.326615,4,100
39.5102293,35.2032823,2,10
38.3924661,38.3173684,2,10
36.127305,34.9746949,6,100
33.3363855,39.215705,7,10
11.6086191,15.4029383,8,50
55.400936,52.6178996,2,25
60.1270877,63.53446,8,50
24.2291295,23.7173696,5,10
8.34678182,12.8607905,5,100
43.2692013,35.6366035,1,50
27.6505856,26.188223,8,25
42.9203751,39.7918246,7,50
14.1000303,18.2760528,8,10
37.4759837,39.2793144,7,25
18.9947258,14.1903469,1,50
18.2376066,16.270506,3,25
7.48704458,12.5219087,5,25
32.8023102,27.3916665,3,10
36.6353681,31.6773655,1,100
22.8276413,23.2233194,4,50
31.1210461,32.8883049,6,50
18.4185972,15.7605407,8,100
32.1704616,26.590659,2,50
71.9918563,71.8726012,6,50
25.0348471,22.1744423,7,10
54.6888699,56.2085518,5,25
58.5754098,59.8892949,5,50
15.2586666,15.7903667,5,25
52.7071147,52.9556486,6,25
45.8936324,42.2084749,6,10
50.3302981,50.190988,3,10
33.2440432,29.0455294,1,10
33.7801215,28.2163096,4,50
61.8506462,60.7036805,8,100
44.3949026,41.8146967,7,100
48.3466167,46.2249327,3,25
20.5373685,20.0173529,4,50
22.5440533,22.2224959,2,100
40.0660849,37.2662871,8,10
68.777645,67.9048869,2,100
68.753351,69.1495396,7,100
29.2993288,23.0294778,2,10
5.78068825,8.234159,3,50
43.708132,47.0341348,5,25
68.3648488,68.7151177,3,100
76.1253671,78.7130247,7,10
25.807283,25.845151,7,50
31.1033368,26.4436034,3,100
35.3600322,30.6813787,2,50
39.5959603,33.0751042,1,10
""",
"""Reference,Measured,Group,Count
54.2700368,47.7460722,1,50
74.1688438,78.6792878,6,25
24.1410725,27.4901946,7,10
24.8643785,31.671182,8,50
34.3316233,37.860076,7,25
59.0516229,61.3717429,6,50
35.5775347,37.2914045,5,50
65.7349837,72.5941502,6,100
25.2679759,31.0138866,7,10
41.7597756,43.2801987,6,10
18.6420263,22.6698331,3,50
42.0890036,44.8329872,3,10
48.5621636,54.1127818,8,25
45.4056363,43.8666696,5,25
64.6101448,68.0011958,4,25
40.0833017,44.2002941,6,10
17.8756025,18.2612445,4,25
45.5368203,54.657348,6,100
12.322344,13.3682771,7,100
44.0796485,47.6409177,7,100
30.9948959,34.8768968,8,25
41.9728643,44.4013938,1,50
61.4483852,64.9793082,6,100
50.2435396,51.7005475,3,25
31.1532952,34.9527846,2,100
33.8565754,35.1062767,2,10
13.3164764,30.3968371,8,100
46.7035401,49.7000119,6,50
27.9740566,35.883084,6,25
37.6549412,42.8000558,5,25
44.3162704,47.3388208,3,10
23.0946969,28.3244406,5,25
54.3359362,58.5587913,8,100
41.2941561,44.6502235,4,25
31.6915644,32.3477706,1,100
30.2482273,31.2315243,3,25
33.4919824,37.8577442,8,10
43.9845744,46.6189984,6,25
41.9439521,52.9851221,8,100
42.6940179,43.3004128,2,10
56.4910209,52.8442677,1,25
35.5007983,35.0621239,2,100
46.5732985,49.3169959,3,25
47.5139709,53.8694516,8,50
32.1578173,35.4672057,5,10
41.5541664,43.6698477,8,50
51.7153563,56.3018466,5,10
46.454821,43.5231811,2,10
61.0862383,62.3714178,8,25
70.6071936,73.1556105,4,50
32.8767255,36.6604201,5,25
12.3651355,9.50214279,1,25
50.5047441,63.1727981,4,10
50.541248,55.8583708,8,25
31.1908519,32.4899114,7,100
29.2213329,33.1840401,8,50
30.8569175,31.175873,4,10
24.0887544,23.262674,2,100
38.2526877,44.1296897,8,100
48.7802337,48.0286016,3,100
48.9582159,54.316142,6,25
34.7142631,35.6517962,4,10
53.8289288,59.7714027,4,50
42.4975897,45.1461152,4,10
47.1767409,48.6008583,5,25
23.9899397,25.4697649,6,10
60.3768592,63.995741,6,50
26.096766,28.3951495,7,25
64.1737379,67.5982677,3,50
50.7163444,49.3375856,1,10
47.4654473,51.7425413,5,25
40.052795,42.884296,4,50
9.3759259,10.6890451,8,10
43.6794897,46.3555551,2,100
43.808517,48.8836392,7,25
48.3906269,49.3737378,4,25
13.5366574,16.4012366,8,25
43.7326699,39.706724,2,50
44.5569379,65.4343749,7,25
60.4426691,65.161911,5,10
12.6001238,10.0840634,2,100
23.8593607,27.0176744,5,50
7.436036,7.49382824,6,50
20.1683144,18.3157995,1,10
33.4657478,35.1435777,7,100
25.6967888,31.1916033,6,100
18.4911954,19.2946455,4,50
36.4631322,38.7566512,7,25
16.343718,14.6943301,1,10
10.2965749,10.2037997,5,50
72.2989248,72.104116,3,25
72.6631873,81.6516657,8,10
68.2247416,70.9309764,3,25
59.939267,68.5497086,4,10
59.7192076,58.5635502,1,10
24.4975893,30.1464852,6,10
49.0048568,47.993931,3,50
10.8234179,16.5061917,1,10
50.7379617,53.1356368,7,10
40.3391596,43.3535287,8,100
44.7165833,45.3412984,5,100
57.9336416,64.7377309,7,25
52.359107,57.3510437,6,25
30.7421732,35.2661733,6,50
21.4249658,38.8150552,7,50
71.9136321,82.5301816,8,50
12.5359193,13.2622196,3,10
21.1919622,23.015054,7,25
45.3394168,47.6599525,3,25
28.9896863,33.8809197,2,25
32.082191,38.0589888,6,100
21.3753935,24.4648407,8,50
19.7890102,19.2635491,3,10
41.897359,42.6102674,3,25
29.5711564,29.16621,3,100
65.2877442,69.0597796,6,100
67.6117432,73.6965743,4,50
47.9355534,53.8625625,6,25
30.7123992,35.2034952,7,100
31.263357,31.1428349,2,50
26.1037408,24.0814249,4,100
62.5571652,65.3929725,3,10
24.2723228,30.2407766,6,25
36.4302332,36.8467956,2,100
19.6638629,24.2462941,7,25
30.3528745,28.5518073,4,100
24.7986012,28.3548836,6,100
51.7733233,55.5119655,4,10
"""]
if __name__ == "__main__":
    main()
