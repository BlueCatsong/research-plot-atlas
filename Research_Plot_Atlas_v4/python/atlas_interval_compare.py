"""标准差与不确定性对照  /  Range, SD, SE and confidence intervals   ·   interval_compare
同一批观测上对照极差、标准差、标准误和均值置信区间
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_interval_compare.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  递减组   /   balance   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
  02  递增组   /   fusion   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
  03  非线性趋势   /   ember   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
  04  周期组   /   tide   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
  05  两侧升高   /   bloom   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
  06  尾部分化   /   thermal   ·   每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。
参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/LSYS/forestplot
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
        "name": "递减组",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "balance",
        "rows": 45,
        "cols": 4,
        "seed": 469307432,
    },
    {
        "name": "递增组",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "fusion",
        "rows": 62,
        "cols": 4,
        "seed": 49299858,
    },
    {
        "name": "非线性趋势",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "ember",
        "rows": 48,
        "cols": 4,
        "seed": 1979150596,
    },
    {
        "name": "周期组",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "tide",
        "rows": 40,
        "cols": 4,
        "seed": 1804854439,
    },
    {
        "name": "两侧升高",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "bloom",
        "rows": 76,
        "cols": 4,
        "seed": 479515697,
    },
    {
        "name": "尾部分化",
        "x": "Group",
        "y": "Response (a.u.)",
        "h": ["G1", "G2", "G3", "G4"],
        "note": "每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。",
        "palette": "thermal",
        "rows": 53,
        "cols": 4,
        "seed": 94209419,
    },
]
KEY = "interval_compare"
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
    figsize=(9.8, 4.55),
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
        n, m = D.shape
        mu = D.mean(0)
        sd = D.std(0, ddof=1)
        se = sd / np.sqrt(n)
        ci = intervalWidth(D)
        b = rowPair(f, a, m, 0.079, 0.492, 0.048)
        a.set_xlim(spanPad(np.r_[D.ravel(), mu - sd, mu + sd, mu - ci, mu + ci], 0.076))
        rowFrame(a, h, m)
        b.set(xlim=(0.5, 4.5), xticks=[])
        rowFrame(b, None, m)
        for i, z in enumerate(D.T):
            c = P[i]
            mid = mu[i]
            a.scatter(
                z,
                i + 1 + 0.242 + swarm(z, 0.113),
                fc=tint(c, 0.59),
                ec=tint(c, 0.02),
                lw=0.4,
                s=10,
            )
            a.plot([z.min(), z.max()], [i + 1 - 0.096] * 2, lw=1, color=tint(c, -0.02))
            a.plot(
                [mid - sd[i], mid + sd[i]],
                [i + 1 - 0.096] * 2,
                lw=9.8,
                color=tint(c, 0.57),
                solid_capstyle="butt",
            )
            a.plot(
                [mid - ci[i], mid + ci[i]],
                [i + 1 - 0.096] * 2,
                lw=4.6,
                color=c,
                solid_capstyle="butt",
            )
            a.plot([mid - se[i], mid + se[i]], [i + 1 - 0.096] * 2, lw=1.35, color="black")
            a.plot(mid, i + 1 - 0.096, "D", mfc="white", mec="black", ms=4.9)
            for j, v in enumerate([sd[i], se[i], ci[i], np.ptp(z)]):
                centerLabel(b, j + 1, i + 1, f"{v:.3g}", 9.5)
        for x0 in [1.5, 2.5, 3.5]:
            b.axvline(x0, lw=0.64, c="#bdcbd9")
        panelName(a, "Range, SD and 95% CI   /   raw trials")
        panelName(b, "SD           SE         CI half     Range")
        a.set_xlabel(yl)
        b.set_xlabel(f"n = {n} per group   /   half-width of 95% CI", fontsize=9.65)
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


def swarm(v, amp=0.18):
    # Deterministic alternating slots in sorted order; never change measured values.
    k = np.argsort(v, kind="stable")
    z = np.zeros(len(k))
    z[k] = amp * (2 * ((np.arange(len(k)) * 0.61803398875 + 0.5) % 1) - 1)
    return z


def rowFrame(ax, labels, n, bands=True):
    ax.set(ylim=(n + 0.5, 0.5), yticks=range(1, n + 1) if labels else [], yticklabels=labels or [])
    ax.tick_params(axis="y", length=0, pad=6)
    if bands:
        for j in range(2, n + 1, 2):
            ax.axhspan(j - 0.49, j + 0.49, fc="#f1f4f8", ec="none", zorder=-6)
    ax.grid(False)
    ax.grid(axis="x", color="#D7DFE7", lw=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def spanPad(v, pad=0.08):
    lo, hi = np.min(v), np.max(v)
    d = (hi - lo) if hi > lo else max(0.1, abs(lo) * 0.1)
    return lo - pad * d, hi + pad * d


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
SAMPLES = ["""G1,G2,G3,G4
8.66888658,5.83783245,6.24391283,4.70402633
8.24608934,6.61358165,5.92993192,5.58150334
9.11304996,7.13214214,5.84413845,6.13925951
8.27491923,5.97661344,5.58367366,4.29619876
7.60057136,7.58235658,6.52620364,5.05904265
7.77812001,7.34799537,5.84028785,3.29875818
8.25897558,7.13322811,6.40188133,5.21354492
7.94245277,6.43295309,4.56521197,4.31919931
7.68482075,7.56008773,4.13114732,5.99384388
7.90012717,7.48429313,6.30436472,5.21463251
7.72467185,7.62950269,4.86809192,3.98136931
7.22764836,6.81717423,6.03112611,4.80929876
7.04450637,7.87994388,5.48696276,5.39208287
8.26626449,7.02770955,7.35433609,4.16441863
7.14336531,6.6105679,5.82400513,6.17411537
8.34881572,8.00958929,6.28210518,4.26517803
8.00764239,7.0335637,7.21052957,4.19201495
8.58447937,6.29423492,6.75995711,5.14857526
8.42286098,6.74261698,6.04116076,4.50465791
7.37943195,7.36024459,5.26626038,5.87040173
7.19606158,6.63079892,5.69399793,4.29139945
8.64863733,6.12154328,6.31555033,5.7808388
7.62581473,6.16005929,5.92150754,6.5479996
7.15846839,7.36098783,5.51708722,3.66912997
7.83728136,7.53097751,6.27569964,4.03511021
8.59500218,6.63916667,5.91513104,5.67154406
7.77442916,6.90460132,5.97309199,4.8924603
8.18676319,7.05749047,6.14703381,4.90035591
9.27043015,7.2072328,5.28250077,4.34106539
7.87447424,6.78670331,6.17208448,5.37074992
7.74383767,8.04937795,5.9409376,4.95323545
8.43042502,6.85732946,7.03013134,4.29277359
7.48357253,6.12080459,4.72671116,4.10580936
8.04284989,6.51510699,6.29837667,5.46146135
8.23952242,6.50108775,5.85457134,6.85579494
7.9666492,7.19336472,5.91525886,4.56677152
8.35614723,6.85820101,5.88922205,4.39203085
7.65805478,7.25112272,6.24815436,4.9915199
7.62150004,7.12995309,8.01719917,7.00289171
7.64965488,6.64554401,6.61153549,4.50436083
8.464078,7.36693583,6.2745468,7.86511419
7.09834184,7.21958568,6.39972091,4.75068153
7.84312822,7.70307549,5.67319048,4.36098153
8.23464704,8.1176093,6.2911877,6.59916976
8.33934483,7.72281931,6.13741828,6.19464122
""",
"""G1,G2,G3,G4
4.42332359,6.14288281,7.93033541,9.93425433
5.79930912,4.86535965,6.80584872,7.7781925
5.18246971,6.20731071,6.79590149,9.35587681
4.93320348,6.08621962,5.88144781,7.60660819
4.46776696,6.56393943,6.43630986,5.73633741
4.07046611,5.48142186,6.59405362,8.68190523
4.79538318,6.35246181,5.82236079,8.57233788
5.09071473,7.10226879,6.93224587,9.79168298
6.22492868,6.69746357,6.43251451,8.60254261
5.10447416,5.74413855,6.26890592,8.15075123
5.03258643,6.3787529,6.73156658,8.13204947
5.40244783,5.09662767,8.27466017,7.67460894
4.02587228,6.26560672,7.85666499,8.10461313
5.77202025,5.04664455,7.77742025,7.77187675
5.65128721,7.28973294,6.32616984,8.33227039
4.45024356,5.33550797,6.52618761,6.34664292
4.72648058,6.77481776,8.07428724,8.25282257
5.17459474,7.11498282,7.18677351,8.06587517
4.47879622,5.53367756,7.67587919,8.24186033
4.60822658,6.59938146,6.2970929,7.44730735
4.58837169,5.06557331,7.28201657,9.07403554
5.84282529,5.97083558,7.08691818,7.72384709
4.47519466,4.66096746,8.02566544,9.03108592
4.70318419,6.37578214,7.81432315,8.62018214
4.42982741,6.03959547,6.2154793,7.96259935
5.19611108,6.05333769,6.01745509,8.41538873
5.81561174,5.06072826,7.56869178,7.20407336
4.98807342,6.0509714,6.43637685,6.53762558
4.39418792,6.52920497,7.69038997,8.25197172
6.09782294,4.94790581,7.82141457,8.00327297
5.84232838,5.18026034,6.65472052,9.87735859
5.3807854,5.02381508,6.9712466,9.39214623
4.57185102,5.62635823,6.22894633,7.40556261
5.34841935,4.61682989,5.77235821,6.11985131
5.23188393,5.49553684,6.56234924,7.40185984
4.96670203,5.33167716,7.43096489,8.18366979
5.70255801,6.16735756,7.05684687,9.59957467
4.79172311,6.27255846,8.33292861,8.29311285
4.93698862,6.11350053,7.00141888,9.53194323
5.07667726,5.57232412,7.20218411,7.16173856
5.15693993,5.80317448,6.93041059,8.78020236
5.53974843,6.75431284,7.12397941,8.75995328
4.80906539,6.02041926,7.40046723,7.82138941
4.54767335,6.01385653,4.73208357,8.8662816
4.725998,5.45654772,6.77733063,7.25017797
5.69076,6.890915,7.09173242,7.89478264
5.22429863,5.79093668,6.64895582,7.41251697
4.69427596,5.53190694,7.2822879,7.90026086
4.86841428,5.569668,7.00243499,8.84074003
4.60302585,6.43953164,6.67502616,8.9390047
5.22199192,6.27044617,7.624581,7.51147385
4.57997202,6.87915225,7.52990669,9.0195397
4.88782827,5.57176369,6.75653015,7.45955792
4.04346513,6.02516449,7.33240924,7.25352769
4.57621651,5.17848528,7.56083156,8.68693197
5.36934193,6.74732202,6.80272741,5.67608575
5.34569278,5.68283856,7.34543011,9.22727031
4.52878442,6.14504293,7.37086037,7.71028833
5.15240435,5.85927092,6.78168563,6.41038692
5.21763615,6.60004239,7.84314984,7.84255157
5.18470516,7.15798451,7.46358364,7.53250868
4.71698766,5.80727443,7.87114957,8.13142527
""",
"""G1,G2,G3,G4
4.61256005,5.60797924,6.77106438,6.79641477
4.17853237,4.94913774,6.05349054,8.22848792
4.9675277,5.40176396,5.59412781,7.91833431
4.87643128,5.4094003,5.52630215,7.36454117
4.85332084,5.17856255,5.42349105,9.42161447
4.98320854,6.30400776,6.57153641,8.81241049
4.3108223,5.97187821,5.36566225,7.79153268
4.74155197,5.78819254,6.77324537,8.25950423
4.89729047,5.02445629,6.7070785,8.70852733
4.24159833,5.64189188,5.65138358,6.6765625
4.46857636,5.14243837,5.13036718,7.80251346
5.58388317,5.03425995,4.63153738,8.84024287
4.87682384,4.45606873,7.30777222,7.35556919
4.81985454,4.03394338,6.49857066,10.485268
4.63264513,6.01589138,6.60850569,7.59218441
4.6269459,5.1917482,6.06245664,9.49161573
4.81231602,4.70566026,6.80281795,7.04037825
4.4435532,4.53522875,6.25065178,7.85744621
4.89345264,5.13458835,7.29266541,7.27901592
5.64029104,4.84587961,6.96350985,6.95595059
5.28585739,5.27201961,7.40012882,9.19065218
5.7566388,4.00794869,5.72725922,8.4724255
4.41806056,5.64644989,6.57090132,7.45526095
4.43510607,5.24478065,7.56013658,8.65683142
4.47674544,5.13514786,7.46616319,8.11246185
4.80810975,6.04022959,6.78434279,8.66800197
5.1809134,6.93539342,6.31861931,7.76645102
5.34965251,4.34954606,6.10011155,8.41208154
5.28381051,3.72644768,6.90802281,7.71224952
5.38226902,5.37099679,5.66414699,9.52000186
5.031117,6.07805617,5.36780996,7.54895464
5.435553,5.20313564,6.7488812,8.11576785
4.50373701,4.88190632,6.11460012,8.90818064
5.0145524,4.95752394,6.35725385,8.00044124
4.92343866,5.41779832,7.02050952,8.26906425
4.94587997,6.41049367,5.44864058,8.75330549
4.93163208,5.34881702,6.24915601,8.55260688
4.88370126,5.09283997,6.55654921,9.03413327
5.00681171,5.8573073,7.31988502,8.18765871
4.33728664,6.11068256,6.85936865,8.57589422
4.70410609,4.74292727,5.39060405,8.10365543
5.24821372,4.11018092,7.12223659,6.90136893
4.90811337,5.31989927,5.50752329,7.75210028
4.83445148,5.7574167,5.5574572,9.16849014
4.56581997,5.12635217,6.19127391,7.85198636
4.73525166,6.07289989,6.58147175,7.60262049
5.47650653,5.72010183,6.79168889,7.84344635
5.3806197,4.91797467,5.56346038,8.69231934
""",
"""G1,G2,G3,G4
5.12565762,8.96816701,1.6555239,6.45111421
4.75732756,8.28954293,3.18013138,3.56457342
4.63541764,7.55918067,2.74558299,4.70196741
4.86501303,8.86885346,2.87116825,3.66726783
4.89335235,7.69369575,0.286584157,4.10578312
4.59986583,8.51532593,2.36444952,3.31302586
5.01638338,8.09856489,2.44904456,4.30156307
3.83090261,6.97336506,1.83064752,4.57481563
5.01565373,7.97052223,2.00818332,4.66989786
5.55156152,7.39430268,1.39597286,5.83859454
4.18871675,8.32707319,1.93110104,4.56834309
5.22337853,8.68124721,3.20464999,5.70241718
4.46627973,7.10937104,3.60079649,6.13192813
4.51857752,6.90856645,1.95763358,5.24555008
4.75597453,6.78569696,1.58700832,4.90213323
5.55548967,5.56484589,2.1867378,5.02398323
4.92039268,8.53305711,1.55156058,3.84652465
4.92729646,6.45679086,2.58129065,4.43151045
5.92336511,7.07145106,1.95847773,3.02758221
4.6728235,7.06741478,3.64953654,4.00898096
5.14380953,8.54265352,1.70833078,4.49845378
5.4015863,7.27161496,2.63450393,5.70509926
5.63009399,6.75396504,2.06995352,5.22853581
5.26783142,7.0709617,2.03212064,5.4222504
4.60487798,7.06535885,2.2636501,5.7814253
4.72753211,7.89613113,1.81255795,4.98628388
5.45753081,8.18197509,2.59373684,5.91304776
5.03381489,7.3785241,2.57326718,3.81349045
5.52590203,8.20668343,3.0215581,5.39352881
4.91468769,6.83472922,2.92901721,4.58130578
4.89835931,6.7428807,2.7527445,6.21941388
4.79372282,7.16599726,2.80430512,5.22968902
5.72109808,6.95867837,2.23255285,3.5443108
5.36632604,8.03963788,3.97054004,4.76025419
4.51428464,8.12712786,2.24528341,5.13978291
5.14654954,7.87275682,3.69058869,5.67656476
4.9752576,8.06232422,3.31774028,6.00980865
5.22922376,7.00448771,1.85749391,4.5608808
4.89505021,8.0993383,3.24490032,5.38262579
5.22357962,7.59634723,1.69497771,5.4776938
""",
"""G1,G2,G3,G4
7.4653722,6.00508768,6.2447263,8.02277499
7.80143147,5.38377091,5.3376503,8.39277689
7.69565765,5.61504667,5.66733665,9.51571002
7.71401182,5.38621862,6.40581935,6.40142199
8.11484038,6.06378612,7.13315487,7.59432393
8.33114359,6.48251312,6.30681699,8.52115594
8.30870821,5.79009649,6.0430316,9.38924375
7.70519923,4.82582107,5.98906373,7.20302945
7.94796423,6.2483284,6.41280816,7.65949351
8.35753278,5.48466844,7.41791157,8.41704508
8.14937696,6.99519145,6.40246219,7.550217
8.1036918,5.63664117,6.74394322,8.73445683
8.46418725,5.90269599,6.8545451,10.4630291
8.53650649,6.57116985,5.2508723,8.31253401
8.934484,5.26531254,6.14349978,8.15732423
7.98223825,4.49166121,5.09951869,6.96469772
8.1913852,5.75830564,5.45754502,7.62263453
8.3758255,6.69291306,6.3466627,8.38159944
8.5195983,4.89255572,6.38699338,8.12364952
7.67168209,6.23721184,5.85789755,8.00668987
7.7557723,5.53699038,4.86496761,7.4811157
6.85174449,6.48025523,6.32880659,7.89822656
8.0189261,6.97026915,5.91811437,7.18221531
7.77838338,5.93702376,6.57782698,8.46969611
8.31703677,5.93908657,6.81796775,7.53825545
7.76608097,5.34957808,5.94880921,9.52767121
8.05418249,6.27632779,6.49384335,6.75710689
7.75804067,5.48221947,7.62860799,7.90216608
7.90055519,5.10363608,5.76377501,8.18627062
7.8124601,6.59437747,6.14014509,6.21072247
8.91377014,6.87202232,6.49561099,8.1850199
8.34621661,6.43367338,5.83916297,7.5415695
8.60000894,5.85737691,5.5978696,8.39546615
7.22497618,6.06237934,6.60637535,8.00185692
8.02956039,6.36094181,5.00280656,6.30557713
7.16884986,5.89798508,6.16499705,6.80123358
7.95185849,5.54371622,7.80990076,7.81403241
7.03333847,6.04808404,5.56461496,9.11374543
7.74982436,5.87731246,5.16260763,8.20472407
8.30517829,5.90593706,5.75539845,6.95443023
8.65571662,6.27731061,5.13941505,7.48314726
7.36172924,5.91766997,5.27065259,7.33634112
7.52617667,5.77516646,5.38780946,8.89620644
7.99114371,6.28417708,5.87057083,8.25631819
8.62190173,6.43015575,5.46706314,9.2280056
7.7571573,5.14904899,7.5713835,6.48727427
8.12979573,6.43630777,6.13854187,7.8923273
8.18633322,5.70109393,6.2673339,8.5091096
8.11168197,5.95167275,5.30684955,8.38969721
7.88435441,6.88893265,6.63953728,6.68502652
7.56328655,7.33533897,6.36601208,6.77597967
7.43343127,5.84782945,6.74113552,7.60925402
8.43183428,6.10452448,6.46926456,7.627001
8.257385,5.86301854,5.85519954,8.46047757
7.61205559,6.93158793,6.29615819,7.92792123
7.57116877,6.33241185,5.75174018,6.82406553
8.34072672,6.59317566,5.16446342,6.95583522
7.90395535,7.31057911,4.77105706,7.03504439
8.10424824,5.95426996,4.85867698,6.90297238
7.83657164,6.21608755,6.03866193,7.58146829
7.63221462,6.03280992,6.29552989,8.1297324
7.72988407,5.6055383,5.75846541,6.96888201
7.92469562,5.98845839,6.32828058,7.83058316
8.07510655,4.1707677,4.69296367,8.13834188
8.0846023,6.18577338,5.46426947,8.82444456
7.34705762,6.20240476,7.55553765,7.76405743
7.98493904,7.41783039,6.83688883,9.93556745
8.0579225,6.33779467,6.7647018,7.6096581
8.14112366,6.25821201,6.68912871,6.32757122
7.35944634,5.95699126,6.56311946,7.65410579
8.24113935,5.51012956,4.84112877,9.30175209
7.94356307,5.18824449,6.64275618,8.44571351
8.47234379,6.92619544,6.49480417,8.23049772
7.5276759,5.61931733,4.24700416,8.90311143
8.48860009,6.06757668,5.22594972,7.84616434
7.40893078,5.43307029,5.85760957,7.18595578
""",
"""G1,G2,G3,G4
5.7053045,5.69492969,5.59495026,6.96399709
5.82421056,6.53703828,4.73057323,4.38094899
6.76544987,7.24177408,5.99966007,8.61585322
6.08479764,6.79107686,7.41038797,6.61546886
5.57273591,7.58965591,7.73552923,7.52998319
6.27545938,7.52445251,4.70101102,10.0229145
5.78305161,6.13315107,5.37382793,7.63361457
5.52842877,7.14787683,6.24535209,5.73395348
5.30530301,6.1266124,5.51231731,5.47043755
6.97162928,5.87483751,6.64989522,7.82845999
5.81850964,6.26791669,5.69601994,7.32191951
6.68996,4.87676987,8.17400602,7.07012626
6.20284951,6.68558003,5.88183232,6.43925748
6.37071187,4.89950713,5.49841856,6.14695525
7.37499527,7.80578017,5.51360567,6.74889006
6.34633233,6.77623402,6.16483798,6.18920492
6.02323985,5.93893729,7.4913157,6.37093356
6.34770146,7.24151788,6.25096493,5.40368462
6.20030878,6.62746679,6.64719976,4.45899615
5.02612665,5.31924548,6.73507221,5.42380928
5.06474514,6.39803637,7.95458758,8.32150125
6.34154791,7.49155446,6.49677129,6.05515813
6.73424097,5.85173775,5.92317664,7.4190083
6.19333753,5.13516373,5.77664958,5.73980136
5.93343831,6.36240151,5.51964794,6.332106
6.09278546,6.09004931,7.67380758,6.72087431
6.67623375,7.13331641,6.4192224,5.37542049
6.45029435,7.5789432,6.14412849,6.61118784
7.33520445,5.54750096,6.72189656,7.30430115
6.6539804,7.27791384,7.54339877,6.53325349
5.70448313,6.26265667,6.54251861,6.19837498
6.74805634,5.7877539,6.8981859,6.82296027
6.20460727,6.49807652,6.77253821,6.33841115
6.16833059,6.68697352,5.85844932,5.72017556
6.80545441,5.94847066,5.15162722,7.60259042
7.24822454,6.38455399,5.97723714,6.64516105
5.19558378,5.95176619,5.39248091,4.71147272
6.21139699,6.16708211,7.258897,8.26711776
6.3233919,5.58703461,7.11497057,9.0461666
6.89637453,6.16878689,6.41243995,7.20456414
6.11583289,6.03801689,8.14473236,5.64495831
7.16551689,6.51432764,5.4094548,8.94613267
6.39784664,7.23198438,7.70682685,7.64154616
5.62992654,6.65801341,5.75835228,8.6137565
6.00529688,5.89143807,6.66056688,8.14568366
6.76373586,5.6219502,5.24345523,10.6545997
6.44963717,5.9924155,7.34840988,6.65453232
6.33368288,5.60388984,6.86444408,6.11510398
6.06972526,6.17804325,6.41361293,5.79046581
6.16676175,5.92686453,6.71888813,7.84670592
5.99472091,5.83129444,5.44312842,4.94822254
5.88567027,6.47364159,6.82223226,9.18962468
5.43289037,5.72258326,5.30704849,5.20911051
"""]
if __name__ == "__main__":
    main()
