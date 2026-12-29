"""事件分区与纵深剖面  /  Events and depth profiles   ·   profile_events
把越界时段、深度异常和阈值等值线按同一时间轴对齐
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_profile_events.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  窄带正异常   /   tide   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
  02  窄带负异常   /   balance   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
  03  下传正异常   /   thermal   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
  04  下传负异常   /   wash   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
  05  宽带正异常   /   spectrum   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
  06  宽带负异常   /   coral   ·   首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。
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
        "name": "窄带正异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "tide",
        "rows": 121,
        "cols": 34,
        "seed": 118650942,
    },
    {
        "name": "窄带负异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "balance",
        "rows": 121,
        "cols": 34,
        "seed": 505096580,
    },
    {
        "name": "下传正异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "thermal",
        "rows": 121,
        "cols": 34,
        "seed": 1763449106,
    },
    {
        "name": "下传负异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "wash",
        "rows": 121,
        "cols": 34,
        "seed": 2004389041,
    },
    {
        "name": "宽带正异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "spectrum",
        "rows": 121,
        "cols": 34,
        "seed": 8371239,
    },
    {
        "name": "宽带负异常",
        "x": "Time (day)",
        "y": "Depth (m)",
        "h": [
            "Day",
            "Z0",
            "Z5",
            "Z10",
            "Z15",
            "Z20",
            "Z25",
            "Z30",
            "Z35",
            "Z40",
            "Z45",
            "Z50",
            "Z55",
            "Z60",
            "Z65",
            "Z70",
            "Z75",
            "Z80",
            "Z85",
            "Z90",
            "Z95",
            "Z100",
            "Z105",
            "Z110",
            "Z115",
            "Z120",
            "Z125",
            "Z130",
            "Z135",
            "Z140",
            "Z145",
            "Z150",
            "Z155",
            "Z160",
        ],
        "note": "首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。",
        "palette": "coral",
        "rows": 121,
        "cols": 34,
        "seed": 427224477,
    },
]
KEY = "profile_events"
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
        t = D[:, 0]
        z = np.array([float(k[1:]) for k in h[1:]])
        Z = D[:, 1:].T
        if any(len(s) < 2 or not np.isfinite(s).all() or np.any(np.diff(s) <= 0) for s in [t, z]):
            raise ValueError("Increasing time and depth columns Z0, Z5, ... required")
        events = KEY == "profile_events"
        if events:
            a.set_position([0.101, 0.108, 0.740, 0.475])
            top = f.add_axes([0.101, 0.700, 0.740, 0.215], sharex=a)
            v = Z[0]
            ref = 0.6
            edges = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
            for side, c in [(1, div(1.0)), (-1, div(0.0))]:
                mask = side * v >= ref
                starts = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]) == 1)
                ends = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]) == -1)
                for j, k in zip(starts, ends):
                    top.axvspan(edges[j], edges[k], facecolor=c, alpha=0.19, ec="none")
                top.axhline(side * ref, lw=1.0, ls="--", color=c)
            top.plot(t, v, c=ink, lw=1.24)
            top.set_ylim(*withPadding(np.r_[v, -ref, ref], 0.08, 0.10))
            top.tick_params(labelbottom=False)
            axes_label(top, None, "ΔT (°C)", "a)  Surface anomaly   /   shading at ±0.6 °C")
        else:
            a.set_position([0.12, 0.155, 0.695, 0.73])
        L = max(abs(Z).max(), 1e-12)
        i, k = np.unravel_index(abs(Z).argmax(), Z.shape)
        im = a.pcolormesh(t, z, Z, cmap=div, vmin=-L, vmax=L, shading="nearest", rasterized=True)
        for val, ls in [(-1, "--"), (1, "-")]:
            if Z.min() < val < Z.max():
                a.contour(
                    t, z, Z, levels=[val], colors=["black"], linestyles=[ls], linewidths=0.94
                )
        a.set(xlim=(t[0], t[-1]), ylim=(z[-1], z[0]))
        a.plot(t[k], z[i], marker="o", ms=6, mfc="white", mec=ink, mew=1.33)
        sign = 1 if t[k] < (t[0] + t[-1]) / 2 else -1
        a.annotate(
            f"{Z[i,k]:+.2f} °C",
            (t[k], z[i]),
            xytext=(sign * 52, 29 if i > len(z) // 2 else -29),
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            textcoords="offset points",
            bbox=dict(fc="white", ec="black", lw=0.66, pad=3),
            arrowprops=dict(arrowstyle="-", lw=1.12, color="black"),
        )
        pos = a.get_position()
        f.colorbar(
            im,
            cax=f.add_axes([pos.x1 + 0.026, pos.y0, 0.018, pos.height]),
            label="Temperature anomaly (°C)",
        )
        axes_label(
            a, xl, yl, ("b)  " if events else "") + "Depth section   /   solid +1 °C, dashed −1 °C"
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


def withPadding(arr, lo=0.06, hi=0.12):
    y0, y1 = np.nanmin(arr), np.nanmax(arr)
    span = max(y1 - y0, 1e-8)
    return y0 - lo * span, y1 + hi * span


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
SAMPLES = ["""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,0.167225256,0.321002791,-0.307156771,-0.318495476,-0.0621558121,0.0293554771,-0.270256062,-0.0718412722,0.236488367,0.00652999373,-0.179673377,-0.276112127,-0.28712623,-0.319148749,-0.398669489,-0.266052268,-0.43375092,-0.407335229,-0.404462681,-0.457015701,-0.237174264,-0.610957597,-0.296320841,-0.324629724,-0.33789946,-0.221224869,0.101833741,0.00837674772,-0.0516085313,-0.231659372,0.280159731,0.0690294287,-0.0586021204
1,-0.0490734529,-0.1802565,0.00330058036,-0.306101483,-0.175627835,-0.269638933,-0.271547201,0.158494348,-0.128968225,-0.0914239661,-0.251488272,0.102692961,-0.241783129,-0.633712402,-0.364693073,-0.414455828,-0.602737195,-0.452523946,-0.172704449,-0.469205064,-0.504675964,-0.387155772,-0.48500903,-0.23485973,-0.158540486,-0.223715851,-0.0247629653,-0.000118915331,-0.345494267,-0.183562715,-0.107754713,-0.261676155,-0.120523308
2,0.207956045,0.278759568,0.00931531139,-0.107313259,-0.150711865,0.382148951,-0.00712469369,-0.277847257,-0.270606562,0.0401836258,-0.10799391,-0.181294618,-0.236653131,-0.0914272007,-0.232648177,-0.431592996,-0.469366394,-0.516698124,-0.519634638,-0.352042556,-0.432525443,-0.452862069,-0.322411689,-0.02721473,-0.347415801,-0.198381416,-0.131488876,0.0929027796,-0.276398374,-0.262049392,0.309050011,-0.24638047,-0.333378815
3,0.287828379,0.229036241,-0.0597844997,-0.191232539,-0.139042457,-0.117892087,-0.217443685,0.0205109637,0.232849118,-0.0952732486,-0.101824933,-0.235162067,-0.199930254,-0.0566069745,-0.346383144,-0.0584098866,-0.36111256,-0.520820917,-0.483137495,-0.631231607,-0.459541459,-0.434244312,-0.464550317,-0.327879426,-0.386300718,-0.114230935,-0.241659449,-0.256338717,-0.0342789672,-0.289490097,-0.247147707,-0.145791742,-0.07612652
4,-0.0456054349,0.144507328,0.0819674843,0.0708264886,-0.123460567,0.0730203192,0.210709439,-0.119861919,0.0651464925,0.045525294,-0.00929884473,-0.147022131,0.25137092,-0.0827372384,-0.36315795,-0.48768963,-0.247210457,-0.311492412,-0.259426732,-0.186244954,-0.476591217,-0.421614185,-0.317024822,-0.0444665706,-0.148691066,-0.032473747,0.127686825,-0.23202558,-0.304947168,-0.161825076,-0.325082314,-0.35620235,-0.019281326
5,0.144196949,0.219279734,-0.058375768,0.246790606,0.123738467,0.223108642,0.113478144,0.00779162377,0.0521349553,-0.130221424,-0.0529801434,-0.0698779306,-0.099934276,-0.0612391656,-0.0856352044,-0.40998316,-0.137759941,-0.60516943,-0.33774413,-0.607688539,-0.618479585,-0.554189332,-0.0448743428,-0.117326293,-0.0213755636,-0.0281051456,-0.107339001,0.00333711575,-0.0151995978,-0.2320901,-0.18078841,-0.282112425,-0.0953292178
6,0.316018889,0.212538374,0.246518538,0.0311738128,0.0923274986,0.224733417,0.111903256,-0.366472801,-0.0171266433,-0.106584963,-0.160938608,-0.1428917,-0.0280269324,-0.256953233,-0.563919398,-0.242640054,-0.445270752,-0.332651353,-0.233556721,-0.656163754,-0.412442057,-0.166621168,-0.277874419,-0.335088387,-0.477138246,-0.429924119,-0.0945898006,-0.126954438,-0.176858195,-0.199465498,-0.339472438,-0.0339041145,-0.0866651143
7,0.349616628,-0.0160648704,0.392410186,0.108411389,0.043557752,0.187316924,0.229163939,-0.0147365114,-0.0710034156,0.175339673,-0.162342846,-0.0737980203,0.0549923334,-0.167659472,-0.449106098,-0.387872577,-0.547002063,-0.445457215,-0.254457151,-0.505883427,-0.313219898,-0.571236925,-0.531395679,-0.210731667,-0.212410847,-0.347335756,-0.321610578,-0.250008045,-0.275989406,-0.491167044,0.0551346539,-0.292091396,-0.661137854
8,0.554329098,0.42059308,0.0497456518,0.202606563,0.115503287,-0.00360361227,-0.0267718514,-0.0445396235,-0.223686806,-0.161273923,0.0739124024,0.0867180359,-0.046176835,-0.303349108,-0.150223252,-0.300422352,-0.418141042,-0.116782096,-0.328763714,-0.461535995,-0.369381488,-0.272764773,-0.307452148,0.145141179,-0.352546924,-0.101836252,-0.164226579,-0.177697237,-0.31320283,-0.00954791756,-0.250787091,-0.25237925,-0.340385664
9,0.396288144,0.200806914,0.112767912,0.306736941,0.126408134,0.277564053,0.159151936,0.0503334622,0.226511727,0.125497761,-0.0404634731,0.0315021994,-0.19253625,0.119727429,-0.0393552864,-0.271901547,-0.185753361,-0.531632327,-0.525337483,-0.221393964,-0.353861568,-0.285055787,-0.303208739,-0.157658825,-0.0732880884,0.0294961966,-0.301747753,-0.206850501,-0.22562186,-0.394408033,-0.176325645,-0.24375892,-0.226181669
10,0.692796648,0.500543271,0.240249324,0.172257087,0.42870567,0.273838645,0.115171049,-0.0684329592,0.0967276649,0.207193838,0.0257066912,0.0969705762,0.0189934161,-0.0745751572,-0.0924384737,0.0861786581,-0.327597213,-0.238140268,-0.188149856,-0.308261133,0.0107179709,-0.219289406,-0.243311397,-0.148430396,-0.210629628,-0.282734976,-0.125667407,-0.0199123607,-0.103040019,-0.385642514,-0.30760407,-0.159510203,-0.150056735
11,0.462465099,0.276867849,0.190627189,0.429619677,0.0708224713,0.196375563,0.188975415,0.210745665,-0.121997249,0.0245497815,0.0659665361,-0.0505862311,-0.0852315898,0.0466599653,-0.253812123,-0.328632893,-0.146515694,-0.326082316,-0.36002398,-0.277692778,-0.196006967,-0.46828945,-0.154014699,-0.217661077,-0.165209913,-0.199812903,-0.245333772,-0.351081988,-0.233655273,0.0410326508,-0.757557223,-0.169405986,-0.417521645
12,0.419236959,0.509822897,0.475817822,0.473780332,0.278057134,0.148492042,0.284840362,0.0162591635,0.133290244,0.283478276,-0.0651338191,0.096810983,0.0324080369,-0.0254340674,0.0912774708,-0.0112838481,-0.153798744,-0.364387329,-0.111163885,0.136865186,-0.143945999,-0.232999494,-0.324509164,-0.462717886,-0.164214945,0.089235046,-0.54889818,-0.0394120228,0.0478990381,-0.00482108334,-0.20143561,-0.442187897,-0.562488379
13,0.423853682,0.298692586,0.449759429,0.262311198,0.227551968,0.401540743,0.0585466598,0.0980495218,-0.150882331,0.21225566,0.254437208,0.296830551,0.146658276,0.0962245629,0.0992013049,0.0170546247,0.0162404161,-0.309693786,-0.0959180464,-0.123197042,-0.335473752,-0.11957603,-0.105920659,-0.120928023,-0.24448627,-0.263718611,-0.091408226,-0.122536828,-0.17557815,-0.166745994,-0.488721718,-0.216169569,-0.327467877
14,0.678528666,0.357396667,0.540981229,0.172407028,0.177683408,0.379078589,0.331878585,0.0666057288,0.196119615,0.166359702,0.131389995,0.0301633828,0.328188377,0.148638091,0.265575228,0.0780210038,-0.058067175,0.115362559,-0.297477319,-0.205005313,-0.240550885,-0.0346314344,0.14909167,-0.318625942,-0.181433858,-0.190551788,-0.294519738,0.0757068777,-0.135842085,-0.166673773,-0.212111057,-0.281386108,-0.426630161
15,0.398501842,0.403544719,0.386472797,0.575444487,0.437529496,0.464107927,0.430994866,0.0927267588,0.288749427,0.139842926,0.0886525344,0.169239996,0.107800967,0.239763245,0.107802383,-0.0598973063,0.034388097,0.106593589,-0.0217025521,-0.0838592528,-0.299985865,-0.128091515,-0.063967066,-0.320794287,-0.283388365,-0.219139736,-0.0627291538,0.0415146783,-0.124114393,-0.0500652172,-0.204428021,-0.305217108,-0.38658858
16,0.477436145,0.516995777,0.233203497,0.426512636,0.419748998,0.308625154,0.186617218,0.194237148,0.321079933,0.168703517,0.00451364051,0.344948038,0.287375771,0.108392843,0.184506267,0.0451687623,-0.099745584,-0.0985971687,0.059887468,0.0176490167,-0.0969596683,-0.102331765,-0.0356405386,0.0927376058,-0.287627212,-0.172503037,-0.2608469,-0.129800098,-0.352166496,-0.207692787,-0.226975264,-0.521585295,-0.119783812
17,0.612481666,0.456839268,0.669964833,0.550597253,0.338817562,0.320159956,0.193840852,0.118956388,0.384524389,0.14566302,-0.0304338089,0.269496964,0.0838215259,0.164632859,0.251563902,0.16490059,0.00504016809,0.0294327021,-0.237392285,0.0863012439,-0.0320609638,-0.0891365251,-0.0610877248,0.134506828,0.0623582401,-0.205401902,-0.111318785,-0.242739823,-0.0320166297,0.040757923,0.0505019901,-0.394807684,-0.390359347
18,0.586332701,0.649930187,0.706555114,0.455644314,0.312290244,0.469416518,0.210938874,-0.271889899,0.0555156425,0.290379269,0.054331939,-0.0371650199,0.273406824,0.213781451,0.230121511,0.280214277,0.159617772,-0.0811243729,0.218806154,0.0474121334,0.00162615523,0.261184431,-0.09296753,-0.124048368,-0.0594488017,-0.0291435311,-0.441035801,-0.268979415,0.0058532245,0.0730192257,-0.187232462,-0.0788010713,-0.390664787
19,0.471462144,0.600045452,0.486108615,0.542722779,0.451871545,0.256154735,0.363823379,0.113569102,-0.00739361718,0.289759772,0.210470302,0.0362472365,0.162035743,0.227762582,0.05320666,-0.0272394889,0.336638235,0.119383798,0.251725162,0.201682929,-0.0425965086,-0.0669118148,0.00187731377,0.0858018998,-0.137409531,0.0669759895,-0.0822341431,-0.0799974159,-0.195650163,-0.1271606,-0.166736052,-0.25323547,-0.472349474
20,0.668844666,0.407808185,0.190726217,0.592921023,0.557802536,0.204625282,0.389109992,0.0627006781,0.333963934,0.126678827,0.289266037,0.211832512,0.366010097,0.332037389,0.243868824,0.402123111,0.286129117,0.468456503,0.160882068,-0.0823632935,0.0714235403,0.0284812339,0.0310396624,-0.241005855,0.119119689,0.154856587,-0.0496921182,-0.00459338486,-0.117627874,-0.0295058303,-0.0473440064,-0.242714041,-0.0908590364
21,0.784019372,0.425604886,0.791673673,0.651558825,0.745963685,0.547083902,0.457640843,0.216038594,0.129849795,0.208495058,-0.0329270207,0.240748458,0.413329668,0.0107307918,0.108189365,0.506273783,0.245549483,0.464199073,0.307523702,-0.0734708066,0.218248692,0.045703596,-0.065658042,0.114511032,-0.125651267,0.0176079142,-0.0820280032,0.0275745945,-0.0920473404,-0.279935402,-0.125142936,-0.0268527564,-0.0720246849
22,0.721884381,0.558422583,0.703717166,0.770311465,0.49621995,0.687377977,0.587002609,0.599461679,0.387565549,0.334630158,0.311287055,0.491976573,0.160980057,0.241743289,0.396950828,0.134031682,0.22872491,-0.000364898516,0.324864538,0.199911436,0.204095324,-0.00572259682,0.0847268792,-0.00344611074,-0.259638958,-0.10182525,0.00689542415,-0.0771744469,-0.0485821641,0.00179999698,-0.0933444735,-0.182912744,-0.53783712
23,0.820670716,0.821485226,0.850693394,0.679220076,0.650329979,0.858862992,0.505859732,0.600220151,0.453050385,0.065174497,0.137801805,0.423389593,0.131582516,0.308264609,0.0743060402,0.215828977,0.276553433,0.281345185,0.13350148,0.505145675,0.0332899464,0.261049145,-0.105883794,0.144990846,0.163045438,0.307186654,-0.0559797984,0.218451367,0.270460942,-0.191419905,-0.113518468,-0.107931143,-0.280739334
24,0.878827584,1.03098903,1.05591862,0.780182358,0.824664735,0.704435164,0.667551376,0.66872645,0.313911316,0.347520998,0.534092071,0.33378031,0.421365294,0.267220853,0.346983041,0.332155693,0.199592602,0.357364413,0.348009914,0.195169759,0.237637706,-0.0311768786,0.285721304,0.357175283,-0.0522068509,0.104313571,-0.0044484437,-0.0340631871,0.429177295,-0.0845227989,-0.233405054,-0.451388181,-0.0783179005
25,1.14884758,1.09310426,1.23541665,0.909484766,1.00334572,1.24148378,0.947479101,0.531718456,0.760228368,0.609026587,0.386218932,0.516637228,0.335832288,0.479728954,0.316264714,0.624419832,0.516359872,0.45836549,0.466789238,0.292630411,0.166304043,0.265707843,0.227035834,0.11569513,0.167116483,0.280186656,0.134363185,0.0342830957,0.0115149872,-0.109348194,-0.00960630047,-0.0869867274,-0.276606128
26,1.08018774,0.901811182,1.19832243,1.22364698,1.25099261,1.28902152,1.35498999,1.20832365,0.893097843,0.946240493,0.818999739,0.531786408,0.589241782,0.485928496,0.536705763,0.587955888,0.593972066,0.540335942,0.411028428,0.408340485,0.419292985,0.0701637272,0.205231042,0.0622705267,-0.0113009289,0.114879242,0.00806356697,-0.0390548745,-0.0286705695,0.140595626,0.0473763492,-0.223519498,0.0254935902
27,1.04271704,1.33908904,1.69790622,1.5693107,1.62078012,1.55274261,1.55149781,1.12387098,1.27366283,1.33971343,1.03390701,0.87790648,0.697355057,0.504787504,0.77296205,0.772671029,0.819716883,0.443684918,0.257054709,0.481510597,0.188137307,0.15787526,0.433289833,0.0361960887,0.238770661,-0.00177976184,0.233226084,0.0767193121,-0.0252803717,0.250971624,0.108567251,0.189491361,-0.278012584
28,1.01080436,1.28100727,1.63914642,1.82049266,1.81636983,1.79343322,1.79271813,1.59482906,1.55339991,1.25534585,1.20357247,1.0300878,1.07078279,0.892590843,0.564950965,0.669043603,0.539618194,0.742050822,0.581690191,0.697178315,0.376697712,0.45236074,0.316731322,0.0964253258,0.147685871,-0.0195966607,0.140220051,-0.034188204,0.0532534241,0.0241276865,0.0373140273,-0.268754561,-0.00779701013
29,0.904427211,1.4137909,1.4095541,1.75398566,2.00550903,1.89367143,2.22021583,1.88931066,2.09967198,1.66416947,1.55004205,1.59023321,1.32593182,1.16155964,0.784669284,1.07835591,0.972719873,0.964091445,0.573593816,0.516444497,0.281442667,0.600625495,0.262688045,0.313699846,0.434771909,0.0700712848,0.0517667611,-0.0593560832,0.150756593,0.20116258,0.359126711,0.198955987,0.104488535
30,1.0885994,1.31223072,1.58684843,1.6361546,1.93181506,2.24089925,2.31419225,2.29995862,2.09008942,2.33544722,2.12140649,1.80701086,1.54202225,1.65624009,1.33574055,1.27090247,1.17113223,0.811127387,0.580080648,0.648335462,0.770847847,0.35907902,0.641740534,0.203261067,0.214825987,0.0678582287,-0.11897238,0.0932460273,-0.0116567836,0.210605703,-0.21660713,0.305188998,0.245762054
31,0.884928461,1.11755302,1.54618756,1.7943569,2.05973204,2.22423216,2.44697173,2.74051675,2.29357823,2.23032805,2.2595961,2.17822985,1.72148008,1.61559438,1.58764115,1.25020653,1.46951066,1.0966871,0.796243528,0.690600161,0.560717886,0.514893387,0.291994654,0.527135837,0.379640906,0.207025922,-0.174761847,0.321382321,0.251061472,0.322696065,0.262002057,0.143947387,-0.102608163
32,0.562385515,1.20523331,1.03304018,1.94751462,1.70605784,2.11921294,2.49399159,2.45536878,2.64578916,2.60133054,2.60892862,2.2586059,2.11111281,1.85796524,1.59777894,1.57355058,1.41572409,1.11537433,1.07772827,0.87765642,0.675917647,0.699721204,0.317089819,0.209038362,0.410894399,0.107742535,0.0158903994,0.0487418619,0.0992358421,0.105443037,0.176980702,0.19891767,0.0908717435
33,0.581247821,1.00264491,1.18982122,1.08461814,1.64566134,2.18751986,2.20798728,2.59993274,2.63146629,2.34835291,2.65099534,2.69398116,2.33055113,2.3142935,2.17014618,1.8060828,1.47937387,1.55232312,1.34814579,1.04361014,0.646921852,0.687934096,0.551646237,0.502805429,-0.0963805632,0.348908586,0.210571646,0.0997308211,0.193201696,0.38682776,0.431302441,0.048126355,-0.242649058
34,0.481560987,0.373620267,0.74210305,1.1305562,1.90367539,1.93388248,1.78525211,2.27523041,2.52452184,2.57945393,2.79714697,2.68014938,2.61030801,2.34080247,2.21312424,2.15083263,1.71365166,1.37081628,1.38249054,1.03151827,0.776555629,0.671054145,0.452222952,0.376352487,0.462293678,0.400376561,0.27842756,0.0352102213,-0.0430518395,0.139910803,0.0421293707,0.302370105,0.218388677
35,0.28247278,0.30701429,0.564188929,0.913890674,1.24881761,1.53789519,2.01212506,1.96423915,2.02477077,2.44518224,2.73617305,2.40645468,2.5836361,2.38765959,1.81435389,2.10750212,2.10532891,1.61825179,1.22763231,1.1557048,0.879778083,0.884608981,0.706823804,0.445922283,0.320207755,0.332542992,0.432352481,0.172901728,0.259579342,0.0772643431,0.178468836,-0.00753316623,0.151492804
36,-0.00267803406,0.225357781,0.208293774,0.596033238,0.753456397,0.931449344,1.2996673,1.20368214,1.85823774,2.00679364,2.38929297,2.19669138,2.50152742,2.31692249,2.08630776,1.92230866,1.75402494,1.81281153,1.68372419,1.28029139,1.11346703,0.818736872,0.831145055,0.445353756,0.318676384,0.242114398,0.236025313,0.346185488,0.265923993,0.187621081,0.172961719,0.23544577,0.28287153
37,-0.399301938,-0.108970793,0.315032378,0.545976676,0.545059123,1.27642535,1.1366215,1.43214619,1.50833405,1.7148273,1.95272365,2.08723923,2.15513784,2.103743,2.26160731,1.92627456,2.0298737,1.49517523,1.78694394,1.54208893,0.947082094,0.706038562,0.64591648,0.599035798,0.351635839,0.365968553,0.214482436,0.187039262,0.411834599,0.468512977,0.417672529,0.0340885904,0.116262184
38,-0.126391397,-0.255009835,-0.0212226681,0.102904872,0.403931788,0.314915983,0.656692827,0.633167272,1.14109091,1.20107882,1.34191623,1.67449712,1.47271977,1.83459714,1.87992218,1.85953301,1.63041989,1.51253055,1.60120502,1.2656726,1.11982505,1.04070911,0.497577598,0.762658669,0.682738091,0.136306025,0.410803438,0.268153758,0.143457399,0.119476141,0.341670461,0.487141876,0.38272785
39,-0.218457519,-0.0248853534,-0.374376009,0.0150841794,0.198370202,0.32889071,0.379177147,0.810663396,0.475422212,1.06664804,1.19619206,1.40783952,1.40361294,1.47903829,1.59976738,1.44092246,1.61375724,1.52137469,1.26901367,1.33310262,0.988093912,0.760425036,0.740535155,0.638335563,0.380941585,0.407185027,0.446495682,0.318530941,0.440416706,0.0925203216,0.107488239,0.114622651,0.28012775
40,-0.395512579,-0.344219922,-0.182093063,-0.00608398019,-0.119797727,-0.0269444832,0.351021453,0.17845493,0.660467647,0.338558871,0.904490945,0.898546736,1.04394437,1.1307412,1.29768623,1.65828078,1.3802465,1.22626296,1.35195488,1.2841139,1.03845253,0.873049124,0.568516918,0.656269856,0.473603718,0.222624865,0.430378168,-0.0105147506,0.2331389,-0.0421017701,0.150717786,0.200851844,0.437332188
41,-0.449484422,-0.351059885,-0.306650429,-0.327947206,0.0317663886,-0.201782955,0.107432925,0.0695570048,0.372484886,0.23812288,0.548324039,0.631394931,0.665122104,0.751782462,0.896062573,0.934651749,0.991614525,1.12943164,0.908875062,0.78916834,0.890771824,0.745914865,0.513789001,0.616956898,0.556466893,0.301576684,0.0251429674,0.221551796,0.167072296,0.356029095,0.164225985,0.380192266,0.378013581
42,-0.46459197,-0.40181072,-0.442358256,-0.397524892,-0.189765781,-0.275218721,-0.247140739,-0.0898791709,0.202023016,0.230102756,0.306950064,0.521244177,0.552651351,0.46086289,0.54841217,0.630187466,0.834173467,0.745563681,0.588252603,0.805913129,0.816440678,0.566367084,0.814688653,0.439287864,0.463877968,0.151018652,0.126094915,0.166896713,0.0157454455,0.0913070179,0.334506824,0.337641721,0.413640226
43,-0.344215505,-0.581311446,-0.37168776,-0.317595529,-0.250728281,-0.123627583,-0.184642021,-0.0330675161,0.135673778,0.0416486147,0.229698138,0.354559654,0.161151383,0.507707847,0.367455954,0.433727148,0.527723156,0.61862322,0.851315721,0.664638373,0.5260937,0.491708791,0.608249595,0.335419684,0.581599946,0.21518985,0.372856451,0.204691002,0.29253979,0.214347919,0.256493298,0.358595835,0.205680238
44,-0.389035836,-0.507476171,-0.695541386,-0.260514387,-0.266432072,-0.304439535,-0.147163274,-0.11965391,-0.0180205639,-0.214637419,0.0286397278,0.236112039,-0.120852636,0.0795864538,0.425032841,0.344591808,0.649933646,0.349277025,0.38069226,0.546609555,0.420586822,0.53716606,0.306253751,0.427645901,0.495982698,0.403302296,0.200403575,0.267060309,0.444347985,0.333366028,0.0855265873,0.284817713,0.179974684
45,-0.550784075,-0.424164685,-0.523985421,-0.227663619,-0.79355539,-0.16700958,-0.122223035,0.215183044,-0.328986206,-0.0708111062,-0.0160767017,0.0836814862,-0.0130527332,-0.0842833499,-0.142399432,0.236475667,0.131546075,0.475867781,0.110242635,0.563347616,0.130367132,0.273170364,0.485273943,0.527593665,0.318204775,0.492740339,0.212129996,0.168763398,0.0688106563,0.267695387,0.195913277,0.255896519,0.446211583
46,-0.59155914,-0.502280634,-0.100261504,-0.366454896,-0.411476377,-0.167970052,-0.406049913,-0.0476127287,-0.113383225,-0.200432564,-0.213875657,-0.28599064,-0.159339123,-0.125070206,0.139705963,-0.173855989,-0.0478742444,0.218893144,0.186567561,0.0624444066,0.10188578,-0.00883199134,0.476956858,0.203183154,-0.0266662559,0.205250652,0.201406323,-0.0104015394,0.0722631613,0.185478105,0.394378045,0.276391165,0.562030544
47,-0.367447414,-0.466345171,-0.468819575,-0.214311033,-0.436577243,-0.360295349,-0.149377891,0.0314646359,-0.10348062,-0.206401313,-0.114498214,-0.00316986187,-0.161539481,-0.0592406759,0.0640040406,0.0265039642,-0.0219749369,0.0542615999,-0.0431501286,0.0989416264,0.227857758,0.157690479,0.130001473,0.120391836,0.326899209,0.0264001657,0.15835209,0.100276521,-0.0919545863,0.281337194,0.462384744,0.425532098,0.342647358
48,-0.508748056,-0.583729753,-0.364149333,-0.288706843,-0.344148795,-0.34893996,-0.186397639,-0.171927778,-0.369310811,-0.177224345,-0.0937552103,-0.340941783,-0.252278871,-0.33988334,-0.32714086,-0.196062278,-0.222618954,-0.066073536,0.0648163858,0.137294084,0.173073011,-0.000398469319,-0.161021097,0.202872561,0.268094441,0.0871603079,0.0118457995,-0.054289969,0.0981915283,0.159942293,0.0995569827,0.570720978,0.493191846
49,-0.368004941,-0.452324828,-0.631263522,-0.31333742,-0.48667137,-0.168698842,0.0354638257,0.0418044132,-0.0583773132,0.114042256,-0.332562161,-0.483737407,-0.169278529,-0.0694899552,-0.0293988257,-0.0578560911,-0.132901477,-0.1628328,-0.0773735862,-0.131437743,-0.156542026,0.0244728434,0.221727282,0.24037481,-0.0554987767,-0.0333811648,-0.0614577431,0.214177666,0.123320323,0.112183271,0.26779051,0.31221221,0.544143136
50,-0.264833809,-0.504234111,-0.542593385,-0.345292683,-0.276678504,-0.396037703,-0.160605584,0.143716409,-0.448907801,-0.261981797,-0.336015301,-0.146511071,-0.498948082,-0.337060932,-0.112131463,-0.250843452,-0.369995983,-0.177570472,-0.417376864,0.124852638,0.118622483,0.0599505587,0.0778657138,-0.142160036,0.0131224044,0.0697731682,0.231093005,0.175774681,0.199032881,-0.0200536443,0.268650979,0.318029954,0.259709513
51,-0.184982909,-0.603202498,-0.319312659,-0.29821627,-0.291393153,-0.34590556,-0.170192987,-0.00479163923,-0.305484836,0.0241804184,-0.216777338,-0.181529063,-0.157077259,-0.314195406,-0.146020373,-0.263699723,-0.325085107,-0.433157417,-0.444321594,-0.106243868,-0.270474796,-0.348337569,-0.0940319012,0.219414649,-0.0197941907,0.242539762,-0.0315635446,0.0192142492,-0.142054642,0.291630781,0.0638473506,0.0824148531,0.249397554
52,-0.275908805,-0.359642644,-0.403854258,-0.265101205,-0.326106718,-0.230895688,-0.343324295,-0.214896303,-0.138513993,0.0795411142,-0.0378993115,-0.0356980457,-0.291445871,-0.118320846,-0.295574089,-0.367202303,-0.576666772,-0.216738274,-0.0840165814,0.000434204611,-0.131178121,-0.114940501,-0.0316063415,0.082464324,-0.153906626,-0.0223838934,-0.22757695,-0.000592514659,-0.139035891,0.0875422606,0.135222389,-0.0951217461,0.127615871
53,-0.523674656,-0.508818071,-0.604977351,-0.257681221,-0.232891655,-0.0188075271,-0.315034924,-0.105928719,-0.00141607951,-0.160791019,-0.199647105,-0.136148008,-0.278809931,-0.443980148,-0.35986598,-0.427739538,-0.378609915,-0.354589969,-0.105505066,-0.244440785,-0.390818198,0.0392116042,-0.0924028568,0.0637694135,-0.0275813988,-0.00760032282,-0.134523326,-0.013401315,-0.049511506,0.00876292806,0.149610903,0.00943742514,0.0142466445
54,-0.314286528,-0.418746083,-0.31434294,-0.418497689,-0.205817151,-0.160712598,-0.443881548,-0.218831506,-0.067390098,-0.0964906503,-0.258171149,-0.123750304,-0.139896353,-0.188547167,-0.453309287,-0.295931957,-0.47833418,-0.113519942,-0.438376736,-0.0812789567,-0.213204305,-0.235100336,0.0351693636,-0.237143748,0.120611564,-0.068875024,0.0709918445,-0.234748894,0.30387727,0.0756496136,-0.154053323,0.163811534,0.22619075
55,-0.20427905,-0.209157236,-0.429147846,-0.360113242,-0.171106251,-0.182952441,-0.315836949,-0.392201946,-0.381635103,0.041051688,-0.137154466,0.114164799,-0.305565613,-0.364890723,-0.50079373,-0.556723108,-0.0999002472,-0.109575893,-0.422409288,-0.214768297,-0.469573856,-0.178710375,-0.163481584,-0.271214481,-0.137416756,-0.236270387,-0.0120695457,-0.18453313,0.0330438556,-0.0068443775,0.0369525349,0.111064812,0.174888973
56,-0.183586023,-0.192499908,-0.350957271,-0.393765761,-0.0620328971,-0.32712823,-0.285027228,-0.130177219,-0.224874942,-0.340109729,-0.0269899199,-0.176069446,-0.276070878,-0.418272429,-0.6017332,-0.154424133,-0.428270026,-0.412230818,-0.486122328,-0.291653577,0.136192957,-0.241069859,-0.238624823,-0.450448895,-0.0428079931,-0.236730473,0.0142730675,-0.121686632,-0.0254060419,-0.201287463,0.33266525,0.14137514,-0.0136435868
57,-0.339561179,-0.35188454,-0.0310355609,-0.427338564,-0.20770193,-0.123853777,-0.193290477,-0.162417681,-0.0547489399,-0.121415688,-0.206514501,-0.218285956,-0.185755479,-0.454555969,-0.335740234,-0.613779421,-0.292515464,-0.617720122,-0.425467445,-0.388250712,-0.379724519,-0.500451482,-0.223263237,-0.0695568585,-0.0944536799,-0.0575528375,-0.0289222545,0.0906719082,-0.14559109,-0.0464072149,0.164357893,0.0279370741,0.0272444354
58,-0.156896759,-0.101317802,-0.109311341,-0.238796782,-0.247651686,-0.105069621,-0.172555716,0.0527343584,-0.140308894,-0.210670315,-0.163487216,-0.31146514,-0.163509656,-0.496071599,-0.249922037,-0.493293481,-0.532805438,-0.235703182,-0.725101338,-0.59220638,-0.546586189,-0.600949114,-0.585602425,-0.473078599,-0.233686563,-0.217584612,-0.140608326,-0.0884879453,-0.105440323,-0.250067223,-0.0940501992,-0.192836591,-0.0693600404
59,-0.0998784044,-0.364871002,-0.31377351,-0.0516812245,-0.356179075,0.0168783841,-0.148984821,-0.1002708,-0.180796536,0.159158362,-0.324262677,-0.465815143,-0.305620757,-0.413306267,-0.377653268,-0.412946377,-0.356984859,-0.510069631,-0.806309455,-0.309289747,-0.669026329,-0.548565584,-0.267992282,-0.373572674,-0.152197207,-0.130894129,-0.0930455615,-0.111365912,0.00595733969,0.161874181,-0.176430713,-0.100198586,-0.100120563
60,-0.146634438,-0.278481475,-0.120304748,-0.0663620173,-0.110585202,-0.0566786453,-0.200362442,-0.127884479,-0.146750254,-0.0596012131,-0.293462202,-0.0959384348,-0.0342031589,-0.523495069,-0.22950324,-0.559666235,-0.392983272,-0.58760974,-0.57253886,-0.584151922,-0.51708882,-0.307430942,-0.662714161,-0.507077551,-0.254799743,-0.131202262,-0.152379765,0.0822533879,0.00339079037,0.051659279,-0.262735268,-0.155253345,0.128542543
61,0.0320660936,-0.0389937315,-0.0378495059,-0.0640437202,-0.116021622,-0.14556405,-0.100435986,-0.111446839,-0.0502563573,-0.426564556,-0.240969377,-0.0842051382,-0.238120695,-0.445554293,-0.337378102,-0.599989387,-0.497300127,-0.481695363,-0.83961441,-0.631652449,-0.700282024,-0.382712035,-0.446575385,-0.191995796,-0.447996949,-0.262067336,-0.334413574,-0.229825152,0.0395435985,0.207646661,-0.236423301,-0.232501397,-0.173974205
62,0.0929319649,-0.0432341933,-0.121170405,0.0865331932,-0.0702596291,0.0665658701,-0.25382804,-0.37163046,0.0594004059,0.0991645526,-0.478502966,-0.327209007,-0.238743572,-0.487641481,-0.189234214,-0.611479433,-0.557830815,-0.498313091,-0.69049304,-0.777926985,-0.763579181,-0.552343686,-0.567456941,-0.656917497,-0.466229132,-0.382310566,-0.463519405,-0.439371668,-0.301452321,-0.177654804,-0.141148212,-0.358277954,-0.126993849
63,0.0826989179,-0.0230537274,-0.0416410694,-0.0321082021,-0.0437336587,-0.185261561,-0.249741957,0.0407184239,-0.27510394,-0.112632501,-0.264214927,-0.158748884,-0.20126794,-0.486692744,-0.596312646,-0.261466778,-0.615705195,-0.558506337,-0.773578348,-0.568560295,-0.629292923,-0.859545018,-0.796851222,-0.753510075,-0.311905962,-0.295482322,-0.251482837,-0.395070853,-0.368952363,-0.255860373,-0.458972677,-0.595233731,-0.208217516
64,0.073371087,-0.122010203,-0.0307958943,-0.242088479,0.0471702655,-0.10847091,0.0176045709,-0.12825102,0.0340656361,-0.272864068,-0.217507451,-0.440200535,-0.268987501,-0.470177082,-0.744714158,-0.508738371,-0.754900276,-0.839376316,-0.934618167,-0.629240213,-0.993769914,-0.780700515,-0.304595842,-0.611526038,-0.434467047,-0.67816277,-0.495859637,-0.340728695,-0.205085281,-0.357221634,-0.38845337,-0.246650869,-0.405352371
65,0.352574507,0.16652029,0.231591091,-0.145606119,0.0155946931,-0.0574029321,0.0944961403,-0.023891812,-0.0636735986,-0.136872528,-0.305921241,-0.331718406,-0.561792891,-0.597608367,-0.429159418,-0.760365071,-0.695576812,-0.858630492,-0.765141679,-0.942283448,-1.01318093,-0.932403048,-0.801257686,-0.671146933,-0.54555312,-0.668877413,-0.519427332,-0.365253041,-0.66432122,-0.600654656,-0.281894028,-0.490033397,-0.297900244
66,-0.0311267816,0.165530963,0.231204173,-0.119312728,-0.419749879,-0.1551544,-0.316869384,-0.262788352,-0.347400883,-0.27810289,-0.258667531,-0.612144206,-0.479923867,-0.356098042,-0.650480071,-0.762985746,-0.916472649,-0.967772358,-1.15841641,-1.02317058,-1.07476997,-0.661013912,-0.958827368,-1.07809363,-1.12541906,-0.607300594,-0.694368775,-0.679658378,-0.493534569,-0.425177779,-0.490069955,-0.730684291,-0.385631038
67,0.0249834725,0.196600183,0.158946936,0.250557537,0.197267859,0.148694633,-0.374773978,-0.159537428,-0.265038924,-0.410250121,-0.388627567,-0.69335525,-0.628595471,-0.466288633,-0.477179,-0.67514299,-0.855025103,-0.657945034,-1.39611839,-1.17013069,-0.939538924,-1.2250041,-0.848662462,-1.00092393,-0.748630266,-0.985546515,-0.501479305,-1.0274401,-0.601518477,-0.493447221,-0.562613144,-0.592975292,-0.46773184
68,0.102831646,0.113950429,0.0594336972,0.169133429,-0.0656308614,-0.00999383482,-0.122881407,-0.216091121,-0.449046758,-0.339930796,-0.421014542,-0.588594038,-0.753587704,-0.711622323,-0.859090038,-1.24830276,-1.02300782,-1.28265435,-1.30619487,-1.24005649,-1.53031476,-1.05126853,-1.02199104,-0.993789109,-0.885128348,-0.590036431,-0.753608493,-0.531696808,-0.585453342,-0.504008769,-0.598264067,-0.505213337,-0.554482059
69,0.162930082,0.439399794,0.0880194603,0.135895646,-0.217578359,-0.167336951,-0.0306771732,-0.218994862,-0.494771694,-0.390552122,-0.521535237,-0.413147314,-0.719321368,-0.60661772,-0.924915997,-1.00312982,-1.14852142,-0.890923143,-1.34732027,-1.26386216,-1.22528458,-1.40471843,-1.05566872,-1.18084905,-0.876042145,-0.840648469,-1.07502643,-0.399577805,-0.710725403,-0.478129539,-0.727881015,-0.787769697,-0.607357075
70,0.336237952,0.389538309,0.231671393,0.098242088,-0.128803366,-0.0701751096,-0.707580345,-0.466995665,-0.321037751,-0.583643007,-0.75301697,-1.03790402,-0.958218296,-0.752095691,-1.09035135,-1.27679308,-0.969775031,-1.34760121,-1.44725026,-1.69458909,-1.21307129,-1.13437764,-1.37468601,-1.05124474,-1.29470437,-0.754653903,-1.01191296,-1.04225926,-0.794258326,-0.741133846,-0.821116885,-0.597517434,-0.328502267
71,0.377727459,0.56105837,-0.00881611856,-0.00368507788,-0.189607894,-0.307622415,-0.246063353,-0.438183981,-0.405887344,-0.780204801,-0.572724684,-0.750889939,-1.17780971,-1.08495888,-1.15823259,-1.3390434,-1.41455808,-1.25224937,-1.20838377,-1.47437019,-1.76310869,-1.20624732,-1.34144396,-1.27816118,-1.30538347,-1.03297075,-1.00184136,-0.703866105,-0.680780214,-0.818655951,-0.743667618,-0.532747554,-0.660889797
72,0.223754913,0.177310078,0.406821526,-0.0626716339,-0.0962224682,-0.0960701278,-0.26051487,-0.346224202,-0.602165619,-0.915557028,-0.988674428,-1.02496468,-1.31968096,-1.5215095,-1.37661768,-1.43654883,-1.29694845,-1.78403267,-1.69428587,-1.61148101,-1.6233065,-1.67199325,-1.40059548,-1.45280246,-1.31114601,-1.16456035,-0.936308467,-1.16748045,-0.949253253,-0.678433836,-0.72197486,-0.576072245,-1.11049367
73,0.11732521,0.127447765,-0.253542174,0.00613962984,-0.370005291,-0.286398833,-0.64577617,-0.569079827,-0.681565312,-1.22419351,-1.15929157,-1.22013632,-0.983089339,-1.65182671,-1.40614358,-1.52765946,-1.64078924,-1.51466455,-1.86754551,-1.48524644,-1.8379279,-1.98403424,-1.8652866,-1.36431446,-1.41787485,-1.38450672,-1.0511907,-0.940340218,-0.706179572,-0.625609071,-0.749690085,-0.67750945,-0.92526237
74,0.0564399633,0.229548393,0.104331492,0.163725376,-0.309923046,-0.289507831,-0.690642933,-0.861173391,-0.879153647,-1.05069966,-1.22304329,-1.4484173,-1.55446079,-1.66467688,-1.58858936,-1.72683099,-1.87187209,-2.18101904,-1.74326873,-1.908974,-1.65487135,-1.69940157,-1.73652151,-1.45019507,-1.1739436,-1.43080485,-1.20719378,-1.19187153,-0.913701524,-0.783783806,-0.793154407,-0.718134595,-0.651735254
75,0.0194636859,0.00134687276,-0.209327939,-0.0503043955,-0.278210481,-0.640612504,-0.805621867,-0.722132958,-1.1419905,-1.13963176,-1.33106848,-1.45668929,-1.77886347,-1.65603536,-1.92766291,-1.85847713,-1.93550416,-1.8902612,-1.75142777,-1.98094634,-1.89114268,-1.7261494,-1.67836839,-1.49269316,-1.51674091,-1.07618034,-1.04520833,-0.822646587,-0.760084243,-0.73977135,-0.886448968,-0.466900405,-0.68285163
76,0.00896786977,0.124889287,-0.0919087469,-0.163199054,-0.425086103,-0.54931579,-0.52770276,-0.892273732,-1.20038576,-1.30152428,-1.52113744,-1.84711027,-1.81525743,-2.13421022,-1.80112702,-1.98077898,-2.02491757,-2.15939733,-1.83312562,-2.11784449,-2.02083411,-1.89941755,-1.45064065,-1.53273828,-1.50794559,-1.17028438,-1.10958283,-1.11729896,-0.712585589,-0.89634012,-0.935382181,-0.760393217,-0.830968671
77,0.216361238,-0.0568276562,-0.0469417244,-0.342136049,-0.38887351,-0.5858823,-0.730381089,-1.16896379,-1.20553662,-1.367704,-1.7008504,-1.7172857,-1.77620931,-1.92444198,-1.99521053,-1.92205697,-2.06665915,-2.14652982,-1.94040914,-1.84054935,-2.12836412,-1.74814782,-1.72563662,-1.52828706,-1.10251485,-1.2158996,-0.998442291,-1.02350976,-0.862721443,-0.563915951,-0.621046935,-0.67359502,-0.634600869
78,0.151525989,0.116809477,-0.18293166,-0.209161652,-0.467075257,-0.680624656,-0.991748052,-1.09711145,-1.44683008,-1.50542539,-1.88914559,-1.86821859,-2.13548692,-1.95403007,-1.98856509,-1.86564335,-1.98567492,-1.97590398,-1.89569684,-2.18050554,-1.77528863,-1.77462732,-1.60856265,-1.44042317,-1.27156982,-1.08429976,-0.80347452,-0.787917182,-1.01602579,-0.844820726,-0.566243719,-0.678822252,-0.592165147
79,-0.0889062044,0.028641956,-0.310661899,-0.352520151,-0.490695509,-0.896285468,-0.846488765,-1.33869693,-1.30667005,-1.47733592,-1.89352612,-1.88362347,-1.99342852,-1.86499788,-1.98215848,-2.29721711,-2.10344213,-2.18714119,-2.10918525,-1.70988369,-1.71729508,-1.70799457,-1.69346895,-1.2405988,-1.17290006,-1.22395715,-0.923263517,-0.837713036,-0.569875523,-0.612323567,-0.622344706,-0.68114506,-0.64802065
80,0.107899409,0.196112746,-0.362539373,-0.272677684,-0.540288121,-0.697330844,-1.02656427,-1.51097732,-1.42820457,-1.57317124,-1.79927833,-1.71201203,-2.00241329,-2.13664718,-2.02343476,-1.93258611,-2.20300125,-2.14385756,-1.74830423,-1.88952609,-1.70385726,-1.51290039,-1.4437966,-1.27664345,-1.11078338,-0.922951734,-0.864512822,-0.918918582,-0.643934793,-0.60164494,-0.651667198,-0.462041177,-0.701084813
81,-0.363081229,-0.036345257,-0.443146372,-0.697195353,-0.714273388,-1.05918168,-1.62912718,-1.20369709,-1.62649722,-1.77473669,-1.81206615,-1.77008341,-2.02826617,-2.07327737,-1.87712123,-2.1125982,-1.92770107,-1.9292652,-1.68710609,-1.8200651,-1.28479202,-1.4596396,-1.40982581,-1.18521792,-1.2802207,-1.22388405,-0.555056522,-0.449284345,-0.606235396,-0.643902695,-0.462847465,-0.479297889,-0.27597291
82,-0.0835618012,-0.481175451,-0.343752838,-0.411587631,-0.594945117,-1.13203797,-1.30617502,-1.3527285,-1.48029374,-1.67762964,-1.78062376,-2.06534694,-1.78866757,-1.93610806,-2.21687677,-1.80501075,-1.71566333,-1.85911858,-1.78890878,-1.82115612,-1.54378005,-1.18407599,-1.33292921,-1.4292264,-1.0579668,-0.766484061,-0.431913551,-0.722097479,-0.852432989,-0.605145207,-0.594397142,-0.443421472,-0.225923752
83,-0.155193302,-0.169567209,-0.453030873,-0.732145268,-0.68667582,-1.08017193,-1.21147869,-1.60911689,-1.67999077,-1.8799586,-1.71577072,-1.7767643,-1.71707707,-1.81848837,-1.78239441,-1.63991444,-1.67955603,-1.67867089,-1.27462058,-1.35638463,-1.41060467,-1.09687222,-1.02777509,-0.94246473,-0.781180713,-0.547195759,-0.6662842,-0.557159675,-0.389362445,-0.562936866,-0.442335018,-0.326623818,-0.527714148
84,-0.294345034,-0.277496889,-0.42865583,-0.780565618,-0.586410161,-1.18573783,-1.1398652,-1.4101295,-1.36495688,-1.7042392,-1.72598983,-1.68846564,-1.69677102,-1.77882408,-1.78990933,-1.82984375,-1.45595661,-1.63985985,-1.33091939,-1.38588556,-1.16412866,-1.06023515,-0.995681969,-0.98931745,-0.689654379,-0.809932509,-0.809298445,-0.336778434,-0.363704016,-0.479901998,-0.410411055,-0.480471941,-0.210554716
85,-0.0866876522,-0.510848154,-0.742326723,-0.873005297,-0.649537472,-0.798580828,-1.21373369,-1.16061862,-1.42995922,-1.63025632,-1.38019723,-1.53270918,-1.79878188,-1.68996684,-1.41958809,-1.40447453,-1.16720442,-1.4707346,-1.26461195,-1.11031765,-1.02387103,-0.852382363,-0.749567187,-0.855412046,-0.47985788,-0.394785341,-0.491024998,-0.053404166,-0.301260123,-0.492052515,-0.30115415,-0.123064773,-0.122293498
86,-0.394804792,-0.248389979,-0.404822189,-0.736544749,-0.832124506,-1.03170551,-1.06285036,-1.48873023,-1.29231409,-1.22294248,-1.59252687,-1.75949431,-1.64216028,-1.2828139,-1.31844381,-1.1979172,-0.973293989,-1.05462519,-0.870503186,-0.993021191,-0.668422123,-0.718893001,-0.705221322,-0.789301768,-0.507904856,-0.329982058,-0.381567233,-0.408980375,-0.221640072,-0.373071591,-0.332711664,-0.235907009,-0.193483928
87,-0.247723013,-0.394889415,-0.531957995,-0.650607482,-0.669038036,-1.01390113,-1.23769506,-1.34730145,-1.36850582,-1.72718332,-1.51100482,-1.37649219,-1.29410175,-1.10440264,-1.16318327,-0.916513277,-0.952950301,-0.842195583,-0.666027801,-0.660868435,-0.696811299,-0.497639971,-0.783671525,-0.419695647,-0.23298364,-0.505718666,-0.332473861,-0.169193722,-0.157812649,-0.113016149,-0.443297477,-0.338109075,-0.14423092
88,-0.278032416,-0.756499564,-0.52611661,-0.610952758,-1.02968575,-1.01933607,-0.855636187,-0.984491326,-1.13291951,-1.33296407,-1.11461003,-1.42252011,-1.20530966,-1.17462843,-0.956247371,-0.816136427,-0.886111087,-0.50614678,-0.566801754,-0.574921169,-0.322970108,-0.317927001,-0.363182617,-0.369557658,-0.233299323,-0.281837597,-0.169236322,-0.318348478,0.0299077022,-0.285742773,-0.233831278,-0.0223820577,-0.0901488955
89,-0.773086837,-0.475299513,-0.474180809,-0.615110504,-0.833308526,-0.631357417,-0.797868256,-0.907977177,-1.01352765,-0.965316804,-1.07991484,-0.911876645,-1.10004307,-0.782131653,-1.00140982,-0.577228883,-0.425367411,-0.373311697,-0.355322493,-0.4486833,-0.269727856,-0.398085772,-0.120100796,-0.171755488,-0.01030341,-0.088741192,-0.181163871,-0.103507042,-0.105209869,0.101281339,-0.0443176318,0.0225727242,0.0770149544
90,-0.420379958,-0.311744458,-0.548783528,-0.497945053,-0.7400959,-0.515939859,-0.847629269,-0.828573252,-0.726877923,-1.07645121,-1.16186488,-0.987910456,-0.650165513,-0.766518019,-0.562458471,-0.589767962,-0.563447144,-0.326997624,-0.103278592,-0.380153672,-0.383875645,-0.0116244665,-0.246334833,-0.0201641193,-0.050021386,-0.112821376,-0.0515140761,-0.0531692067,0.20073422,-0.0418498172,0.0937531373,0.168665933,-0.121285366
91,-0.249953606,-0.265808453,-0.457548897,-0.523212689,-0.752986225,-0.470009717,-0.8279825,-1.06971732,-1.01078261,-0.556729748,-0.712921243,-0.880543666,-0.789832047,-0.759165435,-0.791405755,-0.308518437,-0.0552240169,-0.209099872,-0.171376654,0.156115858,0.0177663198,-0.0446826574,0.0482253832,0.191345201,-0.0888269391,-0.105492308,-0.261045125,0.0429438936,-0.12106941,0.278472834,0.0306356494,0.0223465707,0.138075435
92,-0.468566855,-0.36522616,-0.34512354,-0.369405567,-0.555127086,-0.470117987,-0.367588517,-0.878426997,-0.746250085,-0.841014438,-0.625917665,-0.585343073,-0.472344816,-0.340030078,-0.294283572,-0.148786005,-0.114687606,-0.140134203,-0.135427489,0.038399636,0.13016578,0.16851774,0.0843477125,0.248211293,-0.155231961,0.200982333,-0.110442512,0.0310655724,0.0768378519,-0.113490569,0.03780898,0.0274806987,0.145528031
93,-0.462324015,-0.186585898,-0.354310822,-0.557575842,-0.609242262,-0.581011879,-0.716131118,-0.288001716,-0.477722628,-0.399824944,-0.317702722,-0.359555748,-0.397617606,-0.390626962,0.0448587292,-0.232438403,-0.174542208,0.0695770215,-0.0681339859,0.197960957,0.0951953465,0.021548924,0.48797104,-0.0108820011,0.39980285,0.13765434,0.0148501533,0.0403494495,0.059373999,0.0486674005,0.165756725,0.0956277059,0.281689532
94,-0.458156529,-0.388570386,-0.720276903,-0.649418971,-0.33225672,-0.57216161,-0.414174042,-0.56123632,-0.417131395,-0.687606054,-0.495422778,-0.534904884,-0.354180672,-0.15632106,-0.129978516,-0.0504917206,-0.0350670037,0.117852025,0.154896696,0.313272133,0.321041646,0.298583627,0.258293618,-0.0932503075,0.0897126082,0.0961357475,0.0141632152,-0.018382148,-0.0811727818,0.207068804,-0.0522379404,0.227230268,0.40252937
95,-0.484224785,-0.348746529,-0.279804327,-0.591085578,-0.491228565,-0.274702878,-0.930420449,-0.312839715,-0.403648326,-0.309399427,-0.322754354,-0.192694445,-0.437057259,-0.26465377,0.17996567,-0.00645669637,0.218905615,-0.00114168007,0.135036777,0.235964883,0.225272999,0.259267873,0.205218268,0.212755129,0.268852084,0.199080304,0.39913158,-0.146036956,0.0321104547,0.0912530412,-0.056232729,0.234348419,0.0691578821
96,-0.260403774,-0.367855145,-0.567266294,-0.656667526,-0.50745723,-0.132211238,-0.403717554,-0.500857176,-0.158168937,-0.0984918615,-0.163658381,-0.260645857,-0.280660811,-0.249103128,0.0242123637,-0.140069355,0.115766432,0.212406829,0.119534361,0.480514035,0.0909909447,0.22245964,0.343555931,0.229497694,0.280942469,0.227550802,0.322642097,-0.0727352991,0.216469417,-0.250501647,0.274627845,0.0383573193,0.439901621
97,-0.31207728,-0.488488787,-0.435128868,-0.0958432677,-0.370400858,-0.209115349,-0.278305299,-0.318663756,-0.286472328,-0.0198663688,-0.109798017,-0.19827277,-0.39359355,-0.0965235727,0.0845426887,-0.119436966,0.291008922,-0.0617927264,0.46046838,0.112057116,0.393648243,0.154541176,0.285284657,0.205191781,0.53389157,0.451064113,0.141708775,0.0614408151,0.156037857,0.24691079,0.263523129,0.213105306,0.0150919451
98,-0.393600767,-0.467418511,-0.447085937,-0.464877085,-0.463104602,-0.290179717,-0.224230997,-0.178468406,-0.255109671,-0.331364662,0.0423901079,-0.0322283791,-0.0135705477,-0.217934394,0.239192931,0.0239515205,-0.0116935694,0.00757232239,0.462837073,0.313229846,0.482049019,0.0485133937,-0.0267085575,0.155952874,0.259986918,0.105884927,0.0776328363,0.208869222,0.0444633922,0.332277548,0.256691164,0.336665919,0.374482577
99,-0.573657106,-0.416178445,-0.477071344,-0.139649847,-0.147580847,-0.445849603,-0.26125287,-0.450656212,-0.432270274,-0.0545039544,0.0547462222,-0.392223662,-0.198858995,0.090918686,0.16134896,0.155971099,0.336154496,0.120481741,0.352624598,0.161779454,0.342182094,0.206035244,0.336875142,0.102517881,0.143510662,0.117631886,0.0576760708,0.263122451,0.0996731168,0.483344662,0.405435774,0.377550772,0.444500843
100,-0.417665371,-0.233221994,-0.496321026,-0.413172925,-0.510079981,-0.213640105,-0.249173366,-0.233852557,-0.101485318,-0.343212676,-0.0744414794,-0.0557975819,-0.327466505,0.0927590387,0.0973102933,0.159966152,-0.0900168076,0.0243506041,0.262343344,0.326286679,0.430050026,0.373478059,0.287378307,0.386504975,0.156330597,0.50183841,0.0624702268,0.439777301,0.178487789,0.409269975,0.252468579,0.149318912,0.134884627
101,-0.658736975,-0.500269965,-0.481733328,-0.292382099,-0.168534063,-0.385834104,-0.32542096,-0.390046977,-0.0642671646,0.144844466,0.106648011,-0.22167278,-0.267693623,-0.0822086404,0.0349542065,0.0162286348,0.150903226,0.0775945741,0.335599932,0.237613851,0.251073976,0.149068432,0.325534924,0.294294943,0.332913672,0.019366653,0.204556361,0.06234545,0.285067242,0.441615313,0.163183256,0.252032113,-0.110316147
102,-0.547308484,-0.43349986,-0.527318191,-0.511931651,-0.4287243,-0.509786338,-0.0504216379,0.0162513689,-0.0323739541,-0.30242216,-0.0977581347,0.120316807,-0.0493170192,-0.123984164,0.00556894278,0.146382825,0.31793266,0.200343753,0.31048406,0.0849680597,0.411420963,0.042942195,0.247508389,0.257356148,0.41329373,0.149134614,0.299406554,0.27324206,0.313470952,0.185107183,-0.0279131271,0.523153373,0.237394806
103,-0.48833097,-0.589114134,-0.456684395,-0.270558191,-0.398366047,-0.296845689,-0.0961581107,-0.0320722118,-0.0217010312,0.055160287,0.139913078,-0.146408816,0.0892065152,0.156212714,0.046998908,-0.115468813,-0.409631824,0.0794891597,0.371910451,0.29344602,0.283093533,0.0252580114,0.123843974,0.116751404,0.368634682,0.462958525,0.0273360453,-0.0459744593,0.468657614,0.0953619283,0.150919988,0.363694552,0.279131499
104,-0.422774531,-0.624986237,-0.47243557,-0.407242143,-0.563554749,-0.491080235,-0.244880183,-0.167760932,-0.234051739,-0.102736874,-0.238225348,-0.101939405,-0.275122354,-5.4567383e-05,0.251131523,0.0350178962,0.227529279,0.0313022945,0.106960749,0.480417632,0.103525272,0.221760286,0.232831662,0.0867863213,0.254748638,0.212392632,-0.0573577481,0.304449503,0.242451013,0.0976558662,0.419156259,0.191999461,0.262236457
105,-0.323296594,-0.60182349,-0.291704863,-0.487323009,-0.308079887,-0.314453829,-0.25837598,-0.278202568,-0.131915583,0.123665536,-0.386078448,-0.125445829,0.034446907,-0.0792063652,-0.187044818,-0.0592727388,-0.195578293,-0.0136249681,0.294969312,0.200533655,0.13116949,0.191131693,0.124979729,0.115373304,0.117464262,0.184990524,0.0469337796,0.11012045,0.127001901,0.175899363,0.258625168,0.463045687,0.6404952
106,-0.428257735,-0.160929764,-0.392364529,-0.4253689,-0.354816967,-0.0557685828,-0.164772178,0.0293148506,-0.22049797,0.0449379583,-0.0180658629,0.0451435035,0.0023973622,0.0107460924,-0.221840523,-0.222786689,0.127491946,-0.0382104137,0.0971354552,0.0349027257,0.21255455,0.185307079,-0.0611384747,0.32782791,-0.0166100277,-0.0380768251,0.0930186553,0.125396736,0.544702904,0.0938047339,0.223988919,0.315447293,0.0464965756
107,-0.496574507,-0.456225832,-0.534350373,-0.0843328989,-0.603000208,-0.33198592,-0.0900502212,-0.123180531,-0.114578876,-0.0914133518,0.0593520771,-0.18979627,-0.0885620565,-0.079228355,-0.0241948362,0.025043894,-0.308221621,0.0240707465,0.162390226,0.193747692,-0.0251512963,0.118521801,-0.0011891733,0.39968735,0.0490500222,-0.0183640678,0.000951489903,0.347009398,0.00576394838,0.308746833,0.242466634,0.0756370456,0.387965719
108,-0.564125745,-0.501809246,-0.409047346,-0.440976507,-0.488549292,-0.495414236,-0.447891144,-0.449416439,-0.276789465,-0.0207567663,-0.189305437,-0.594488895,-0.0874343663,-0.00878014745,-0.174713102,-0.133113615,-0.145887818,-0.0951679045,-0.0279295846,0.0843629254,0.0473309832,0.273403447,0.133768986,0.0519749979,0.11797234,0.284083602,0.147643764,0.266840119,0.0100730131,0.383793692,0.211506761,0.264771758,0.278808444
109,-0.496811812,-0.560493262,-0.520730361,-0.236138087,-0.443389026,-0.152052929,-0.1822213,-0.0909324421,-0.159504049,-0.061101838,-0.23593002,0.149001825,-0.118291372,-0.0614032644,-0.211313445,-0.157545986,-0.168040312,-0.0737047321,-0.243109385,0.162341184,0.150454825,0.0558711727,0.283904609,-0.0140157087,0.363810744,0.0779142607,0.0488765634,0.194419192,0.0269103269,0.273095695,0.0760952231,0.453852957,0.298990568
110,-0.599016643,-0.384811292,-0.392657875,-0.7855852,-0.314929072,-0.273911081,-0.426097629,-0.330248991,-0.425392934,-0.252591947,-0.240542544,-0.00373213578,-0.160723781,-0.398525773,-0.206294694,-0.35630425,-0.285367486,-0.117142502,-0.133720582,-0.0781065274,-0.00289865592,0.0780980606,-0.119412271,-0.152298439,-0.100220951,0.13647092,0.162112779,0.23072,0.0549126238,0.0691624762,0.190522242,0.202839888,0.318535456
111,-0.417782423,-0.321149237,-0.370782292,-0.441812562,-0.148870852,-0.320184916,-0.436647345,-0.149857192,-0.398203548,0.0199901286,0.0154555538,-0.203671226,-0.311284265,-0.246154675,-0.215698312,-0.328706098,-0.454997967,0.269554037,-0.291806433,-0.140600018,-0.125693022,-0.345081516,0.0919871408,0.0248726061,-0.00281552719,-0.151059234,0.154771148,0.0983273707,-0.0191585435,0.28316582,0.307702701,0.0232501714,0.151292126
112,-0.251656272,-0.362878682,-0.436763013,-0.656242974,-0.246688109,-0.529387345,-0.209042687,-0.314986105,-0.153817993,0.0863613474,-0.280232885,-0.212419407,-0.447464104,-0.194090036,-0.402563961,-0.25823995,-0.356246863,-0.243323543,-0.292073901,0.0848203699,-0.0975833891,0.0415677804,-0.149114128,0.0620149819,-0.0151021256,0.0982943795,0.0487148529,0.151481914,0.0360808375,0.259522922,0.140453057,0.368506729,0.270342229
113,-0.351828328,-0.308106227,-0.635704244,-0.461931,-0.324051858,-0.303137208,-0.154297769,-0.125271419,-0.287096994,-0.294959789,0.0827950993,-0.372762796,-0.101268692,-0.0660167311,-0.238672509,-0.120308904,-0.232216895,-0.152846187,-0.268512297,-0.239994629,-0.311519588,-0.243014728,0.064533242,-0.166374817,0.0992302128,-0.0420613298,-0.286611431,0.0648307733,0.0794421101,-0.0477040464,0.122087472,0.084359801,0.0306799713
114,-0.526390668,-0.250212576,-0.195906354,-0.241705412,-0.503772635,-0.352677387,-0.392274332,-0.0957676055,-0.0870372362,-0.240082036,-0.0418013863,-0.297047276,-0.28509075,-0.321288114,-0.349582746,-0.524411311,-0.425985949,-0.420168027,-0.378422685,-0.0959660196,-0.419819972,-0.275361244,-0.36994249,-0.182107973,-0.376032119,-0.0813251509,-0.178405548,0.0722557745,-0.00657289613,0.0897907082,0.274510861,-0.345541343,0.367795945
115,-0.328307595,-0.228632305,-0.519090493,-0.175812226,-0.300596571,-0.194205916,-0.416063267,-0.18473695,-0.0893823234,-0.121654607,-0.0177489045,0.0487986616,-0.222906859,-0.601251905,-0.214276803,-0.382034819,-0.55195083,-0.217438527,-0.203083829,-0.161942041,-0.534358037,0.0299906201,-0.295038734,0.0362471343,-0.0399690149,0.1285032,0.0380822457,0.0406909303,0.0579796503,-0.0889342983,-0.0963103085,-0.221275087,0.322287371
116,-0.183146772,-0.447118435,-0.410800083,-0.305463051,-0.364258724,-0.252286456,-0.138989041,-0.116505205,-0.0971775408,-0.200774922,-0.0565546092,-0.150097662,-0.0948178112,-0.162348104,-0.0781358853,-0.148545365,-0.26173748,-0.20495768,-0.276434125,-0.328427923,-0.369480887,-0.332050019,-0.160493707,-0.249090603,-0.386735113,0.368178223,0.070215002,0.0836245429,-0.0272223185,0.0935024727,-0.0435093437,0.386950034,0.03403527
117,-0.423263431,-0.0697722866,-0.412445219,-0.032905453,-0.499018463,-0.472465748,-0.249579787,-0.285473853,-0.114940404,-0.134603806,-0.183680399,-0.158746148,-0.242102188,-0.337932476,-0.292435039,-0.53742945,-0.170805336,-0.31324328,-0.497446624,-0.514528673,-0.280951622,-0.331448597,-0.242750092,-0.180548416,0.118812635,-0.295239192,0.157283362,-0.0105953824,-0.137169681,-0.222264817,0.0945189837,-0.136673746,-0.0296611847
118,-0.0853393495,-0.449558325,-0.0840689784,-0.401152922,0.0417080447,-0.259822732,-0.409805674,-0.127078834,0.0599045996,0.018995518,-0.076421725,-0.0567820071,-0.141306223,-0.174217356,-0.110835573,-0.224554555,-0.362983449,-0.464973578,-0.381279412,-0.515268189,-0.498017024,-0.371777217,0.00289012646,-0.371914517,0.00379477524,-0.142837109,-0.0630322356,-0.276805318,-0.0902584341,0.0639272648,0.0198207718,0.22739811,0.220855159
119,-0.137146289,-0.254476251,-0.115892267,-0.339869555,-0.22453176,-0.149693064,-0.211013149,-0.251523774,-0.168707111,-0.211728258,0.0256108028,-0.28946176,-0.472585465,-0.356888731,-0.370131765,-0.241132353,-0.497976111,-0.474358787,-0.492775549,-0.409010583,-0.380934752,-0.415895503,-0.149360856,-0.152337428,0.0285401997,-0.135277332,0.125963697,-0.321461704,-0.0927568616,-0.0805512665,0.046638694,0.112174377,0.0638178025
120,-0.0833383831,-0.23980281,-0.398747237,-0.166262908,-0.37664833,-0.331164113,-0.224612929,-0.0430794617,0.0441622961,-0.115725991,-0.15699924,-0.299429898,-0.168993105,-0.307840102,-0.291580264,-0.607173213,-0.601363695,-0.256094551,-0.520540695,-0.510746259,-0.704558232,-0.607218318,-0.261016913,-0.521345912,-0.216695696,-0.00998800796,0.159614117,-0.129659507,-0.263705939,-0.0916361024,-0.0560090221,-0.0682757835,0.0257556803
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.750413697,-0.221881177,-0.187066209,-0.211749902,0.215922855,0.0948659574,-0.154711596,-0.13609314,0.0240804134,0.123378799,0.047757179,-0.078960514,0.0738733648,-0.0925068309,0.0402823775,0.212264503,0.326300802,0.482036798,0.595573144,0.485206588,0.315877137,0.391355926,0.375220092,0.0699018419,0.350757444,0.182234701,0.352168674,0.242683383,0.304609736,0.38656881,0.0764374531,0.089456347,0.277568325
1,-0.331400598,-0.255266812,-0.320936814,-0.391946472,-0.295915877,-0.147805968,-0.00731853016,0.0607567802,0.148767531,0.0571436427,0.048495552,0.0627444982,-0.0832534774,0.31699296,0.223782905,0.286366572,0.359573022,0.0012049354,0.371373742,0.535009679,0.366839466,0.360439851,0.381161605,0.42181751,-0.00206166581,-0.031468239,0.195997306,0.263755584,0.0911224176,0.0280161682,0.318081925,0.0655226542,0.252682622
2,-0.435766549,-0.680301879,-0.22972112,0.0480214123,-0.250178924,-0.282240535,-0.0903349031,-0.366848693,0.0597169919,-0.0578407937,0.401425975,0.0308831426,0.0701485003,0.119559812,0.0507431455,0.490341866,0.214876318,0.112802684,0.482030638,0.255761334,0.373513164,0.292176998,0.591542595,0.47031959,0.308460903,0.394644631,0.281381351,0.35533335,0.107439793,0.315738557,0.376645651,0.475600286,0.0895253094
3,-0.201282507,-0.370706661,-0.322162897,-0.306201579,-0.318147842,-0.0922295217,-0.0950834449,0.0897478008,-0.263989185,0.248887619,-0.0576979449,-0.118559844,-0.110770336,0.100720278,-0.268415941,0.231535072,0.238183119,0.169627108,0.285898943,0.35853372,0.320979643,0.235447916,0.417767057,0.360585752,0.148258255,0.201462228,0.163397935,0.0340988197,0.13656664,0.244512614,0.128492138,0.276352805,0.270411642
4,-0.333820512,-0.0323046756,-0.20011006,-0.314403407,-0.458913749,-0.111271056,0.00829887134,0.0683595127,-0.0450626582,0.173068854,-0.0365603618,-0.0244247927,-0.0437839151,0.122161345,0.137949266,-0.189737941,0.0950473957,0.329528713,0.484134975,0.420915107,0.225854519,0.529053099,0.160287802,0.507348916,0.143266323,0.27609474,0.100846912,0.355753006,0.354499362,0.301156609,0.356862893,0.224199263,0.461083839
5,-0.312535246,-0.400416266,-0.278517125,-0.389483462,-0.132355614,0.153545098,-0.0862496084,-0.102765207,-0.281294251,-0.0527433324,-0.073272976,0.0159544696,0.140321629,0.121508652,0.113078335,0.139773622,0.0577009474,0.264210057,0.0675512727,0.245106744,0.321039166,0.0877816202,0.229355523,0.17467053,-0.000362163964,0.375559309,0.131378144,0.0637447499,0.329274654,0.316915071,0.281965891,0.469978989,0.676437926
6,-0.547406443,-0.487105559,-0.323520971,-0.392371531,-0.24425379,-0.252361895,0.0713889901,-0.0401411435,-0.345937426,-0.200415731,-0.100232655,-0.365240581,-0.0540439428,0.000562573688,0.221892096,0.185657571,0.112057568,0.31625946,0.329961273,0.380195476,0.205708151,0.296888778,0.213800859,0.292010265,0.230148328,0.0526384696,0.2545358,0.171050109,0.169774508,0.403634103,0.408668341,0.257022143,0.366073213
7,-0.531014041,-0.63096908,-0.425190964,-0.189027419,-0.29175693,-0.131865383,-0.109916307,-0.0171968132,-0.00332742549,-0.0710485287,-0.152312956,-0.0943021692,-0.270881436,-0.034196011,-0.0865319416,0.253603043,0.199021942,-0.0921747228,-0.0671635414,0.32999849,0.108296874,0.195759601,0.178261617,0.337490764,-0.0590856995,0.152325544,0.502057853,0.0926567067,0.0957369721,0.226907036,0.274651022,0.132501917,0.0571073309
8,-0.31263967,-0.764984235,-0.346922642,-0.291441035,-0.0978911085,-0.282220512,-0.286922619,0.0537772722,-0.127455461,-0.176915034,0.0311362393,0.0249457136,-0.187130326,-0.0580111686,0.176167982,0.0248807678,0.127792497,-0.0790355907,0.273667291,0.25842464,-0.138421909,0.188208602,0.0817623581,0.0329277436,0.344935414,0.212441351,0.0274289351,0.302184434,0.259208917,0.155178983,0.277475179,0.284435262,0.416001205
9,-0.259606407,-0.0664672874,-0.484577473,-0.602120786,-0.236841181,-0.111585794,-0.277621699,-0.0157559903,-0.248205622,-0.103481946,-0.291945296,-0.193202747,0.183168502,-0.101888577,-0.391740253,-0.192974803,-0.0851275215,0.225460615,-0.204713871,0.135025896,0.128187907,0.0168303268,0.166639705,0.329640059,0.054263729,0.0287133722,0.046991434,-0.00165589951,0.274864665,0.117103628,0.202637642,0.0156442029,0.274330858
10,-0.670731956,-0.769968736,-0.417921847,-0.348342195,-0.256349193,-0.259967131,-0.475352752,-0.356216902,-0.212921667,-0.263392324,-0.093878078,-0.323364793,-0.166238587,-0.256703827,0.079271472,-0.337020666,0.15067196,0.000155811798,-0.0340440181,0.0121202229,-0.143618668,0.0172808274,-0.101812158,0.135960685,0.188237766,0.0797004311,0.034805195,0.075628499,0.0456027848,0.18736474,0.643845423,0.587469933,0.290087157
11,-0.623244443,-0.446657841,-0.490816685,-0.46895527,-0.507130206,-0.23732087,-0.224252062,-0.107005436,0.0735097677,-0.250580549,-0.0249804839,-0.180171797,-0.13337673,-0.0326476934,-0.13620218,-0.181338828,-0.156581186,-0.0872216999,0.136769942,-0.0848448923,-0.0195948404,0.170615444,-0.116915415,-0.0360438886,0.0415077673,0.247556835,0.152836805,0.162354699,0.113972129,0.139045002,0.191926916,0.257355616,0.35888708
12,-0.477308466,-0.554007765,-0.629061939,-0.115849377,-0.427366493,-0.397575173,-0.211461691,-0.283611746,-0.210777151,-0.0768427632,0.0131608369,-0.203058046,-0.256096877,-0.295586453,-0.185174948,-0.33855812,-0.127166998,-0.0995553174,-0.319539792,-0.138419978,0.0748291861,-0.159449943,0.0828006303,0.0416692515,0.229512287,0.0846976165,-0.0102964893,-0.151715207,-0.0148646108,0.0308558085,0.241797519,0.127928669,0.233611164
13,-0.373865359,-0.486245515,-0.49772692,-0.506076004,-0.295888393,-0.0903509275,-0.119769957,-0.227009542,-0.279973893,0.0165048441,-0.0606552149,-0.26872881,-0.427439745,-0.174348593,-0.316352821,-0.35522685,0.176377811,-0.622414982,-0.114526608,-0.519494724,-0.0569273236,0.0819166797,0.0381941022,-0.0116576937,0.0083246604,-0.108356018,0.103921462,0.0232061348,-0.0913529569,-0.0236945534,0.114998913,0.138235408,0.108422104
14,-0.433854548,-0.500338244,-0.232120591,-0.463537295,-0.282708547,-0.308395388,-0.2753344,-0.174308856,-0.170983116,-0.121585208,-0.199321979,-0.275146831,0.0471038671,-0.0651353978,-0.184479218,-0.282692912,-0.215224205,-0.0108517276,-0.0562191157,-0.356079178,-0.30678004,-0.137719663,0.144266158,-0.163782476,-0.0411703654,-0.196126555,0.00519607371,0.152209516,0.296278639,-0.110927066,0.0282989602,0.0671641333,0.464110934
15,-0.348495288,-0.298440851,-0.206575658,-0.367657795,-0.420215574,-0.506709716,-0.0415883699,-0.118403492,-0.127298265,-0.0690440323,-0.109146293,-0.280965595,-0.331717313,-0.0293692198,-0.440471966,-0.384001224,-0.153083841,-0.256491392,-0.198153281,-0.242581832,-0.273702886,-0.153514236,0.0266904408,0.134872026,-0.153011537,0.189152086,0.14244876,0.23071233,-0.118843319,0.241417103,-0.0678318517,0.0711493787,0.0913601638
16,-0.388977743,-0.326414375,-0.61600666,-0.573760084,-0.528304944,-0.0901704608,-0.224313737,-0.276413383,0.066466349,-0.208220755,-0.431619976,-0.387080237,-0.257878223,-0.153255924,-0.123822389,-0.289705724,-0.20649512,-0.363607487,-0.357250142,-0.279631867,-0.323836002,-0.138813402,-0.185726415,-0.219226796,0.0944840001,0.0613095376,-0.0577775439,0.204360628,0.138032145,-0.0237003778,0.516314943,0.294578291,0.0297243238
17,-0.389421779,-0.607268579,-0.212772507,-0.592389706,-0.463032812,-0.0497311033,-0.324192521,-0.136546575,0.0663043586,-0.327744131,-0.118476807,-0.0184636117,-0.00346363124,-0.401469517,-0.277101072,-0.717907805,-0.129733307,-0.445827444,-0.149149182,-0.42569847,-0.398757874,-0.0226772117,-0.163589379,-0.142736431,-0.171534788,0.0675608384,0.0294438006,-0.023308097,-0.0191432133,0.254838818,-0.0714768834,0.396949498,0.169755435
18,-0.498936831,-0.460635715,-0.123814672,-0.551432831,-0.510668279,-0.296758383,0.0370256952,-0.0603586029,-0.22095454,-0.133596227,-0.159864041,-0.266328757,-0.272199078,-0.387126482,-0.181414101,-0.478354945,-0.504390609,-0.391292618,-0.421821515,-0.162711714,-0.205321472,-0.0188866937,-0.255935514,0.22673645,0.111321021,-0.146207165,0.148012121,0.0291937964,0.197093137,0.0426924622,-0.045227478,0.116872616,0.11006089
19,0.0123279769,-0.276548509,-0.332262797,-0.311669734,-0.197643361,-0.0631745545,-0.492819893,-0.236632214,-0.271125908,-0.180913143,-0.0568737142,-0.109118063,-0.105095866,-0.277274897,-0.368893368,-0.328910139,-0.246711551,-0.388901835,-0.379284854,-0.357918449,-0.346878719,-0.295354401,-0.317090442,-0.0675593165,-0.0486301171,-0.00188340103,0.14703469,-0.070526808,-0.0267387013,-0.0176113522,0.00325493682,0.264807089,0.253556791
20,-0.377332649,-0.261375551,-0.379029803,-0.391076381,-0.458645322,-0.250538102,-0.275122459,-0.410058243,-0.0756353157,-0.117504044,-0.170890992,-0.296738058,-0.300878395,-0.283758534,-0.445258216,-0.772043802,-0.343666087,-0.292190382,-0.186762362,-0.599913815,-0.396955989,-0.455688903,-0.226652155,-0.271323338,-0.104803718,0.0141784331,-0.15823842,-0.120981407,-0.095403682,0.0170351591,-0.0754075883,0.0992833961,0.134376148
21,0.0718737112,0.0158359605,-0.274911,-0.222527243,-0.307696233,-0.041598791,-0.274545358,-0.351458403,-0.344550499,-0.264026965,-0.432717753,-0.260233311,-0.309921135,-0.35298845,-0.25481971,-0.370268688,-0.323444798,-0.448319218,-0.305446626,-0.357633292,-0.565087908,-0.36188973,-0.260480779,-0.18291408,-0.268724029,0.108578988,-0.140583517,0.145916746,0.0426475371,-0.101847922,-0.232215824,-0.26818179,0.18499552
22,-0.561628139,-0.393542958,-0.642006572,-0.392130173,-0.359931996,-0.273298264,-0.358350916,-0.322663485,-0.155965863,0.0863960804,-0.196981902,-0.26661479,-0.34890551,-0.329299766,-0.253835071,-0.644911731,-0.552334632,-0.420945889,-0.686523226,-0.399654716,-0.336518129,-0.321966944,-0.430378447,-0.341043358,-0.0218424311,-0.0200205526,-3.963325e-05,-0.165593341,-0.137066952,-0.105627471,0.219432421,0.0710195331,0.0995618226
23,-0.395334941,-0.37355847,-0.537665069,-0.397555676,-0.36845053,-0.663574075,-0.145778472,-0.240179519,-0.0836862964,-0.200538803,-0.305381041,-0.247901588,-0.331978829,0.0830003,-0.458613074,-0.353086257,-0.638741916,-0.53337235,-0.244846528,-0.862436726,-0.267591045,-0.654344098,-0.382742899,-0.270669787,-0.198079436,-0.179495708,-0.244050485,-0.0116589117,0.0252103826,0.126986531,-0.0648399339,-0.0332019889,0.0290489362
24,-0.313790182,-0.337992482,-0.300310657,-0.540867014,-0.427195979,-0.529097347,-0.55041786,-0.0822881536,-0.460633392,-0.266159903,-0.400842067,-0.391295611,-0.428274974,-0.170699746,-0.244313224,-0.338987508,-0.514661148,-0.394479376,-0.429750795,-0.578909215,-0.272790436,-0.572213355,-0.355827954,-0.353976143,-0.332282694,-0.232499083,-0.219238294,-0.0680949828,0.112706263,0.0152898711,-0.0154500623,0.0874418296,0.0907579854
25,-0.582085086,-0.534785762,-0.580581856,-0.570386978,-0.600679305,-0.597906413,-0.650251717,-0.827609541,-0.596086353,-0.289732671,-0.428840082,-0.409190462,-0.657368343,-0.546307882,-0.72552546,-0.124252722,-0.53481125,-0.340947983,-0.397713739,-0.373524283,-0.272531768,-0.506704802,-0.353699925,-0.233320242,-0.0960601863,-0.215644502,-0.135480185,-0.0506085597,-0.0416643961,0.0832142786,-0.237339938,-0.242410577,-0.0580439984
26,-0.409736723,-0.632673021,-0.742920477,-0.777829234,-0.883297191,-0.791535279,-0.95187468,-0.6034585,-0.588548542,-0.475724184,-0.308047812,-0.629141431,-0.299716324,-0.455306444,-0.456572884,-0.475137921,-0.46954898,-0.373267386,-0.611285817,-0.425396944,-0.395898759,-0.241175238,0.0383733161,-0.499098544,-0.159324042,-0.286992163,0.0106831339,-0.0599018037,0.0348569076,-0.248769649,-0.0669937902,-0.0355452321,0.0241228154
27,-0.70775193,-0.899153076,-0.725427295,-0.731479433,-0.76740958,-1.0978796,-0.941940878,-0.907162204,-0.828995353,-0.851791618,-0.739056702,-0.328139384,-0.441913478,-0.533143125,-0.445289447,-0.54024406,-0.663978234,-0.459213845,-0.479182535,-0.58883177,-0.185106244,-0.2036743,-0.195570252,-0.340428647,-0.0186180559,-0.0522387325,0.0315012623,-0.188342233,-0.361814878,0.0646479841,0.0868896531,-0.568129117,-0.201017135
28,-0.720957521,-0.762206818,-1.1547365,-0.908001633,-0.960644927,-0.987679013,-1.28470976,-1.09403954,-1.08367921,-1.04327852,-0.749668946,-0.701275457,-0.646180669,-0.860282329,-0.600059111,-0.622295961,-0.64335574,-0.26443302,-0.708333477,-0.567097349,-0.469994913,-0.332093926,-0.419429667,-0.368216741,-0.282228275,-0.0842938785,-0.191810379,-0.0457557967,-0.123830495,0.0736944949,-0.0586858097,0.00380413391,-0.249240183
29,-0.929120499,-0.889448261,-1.0594806,-1.28250494,-1.4818033,-1.06298071,-1.38627852,-1.04346132,-1.23167217,-1.15200084,-0.948303901,-0.948890407,-0.927294798,-0.57367186,-0.626383674,-0.436358687,-0.669099518,-0.592165861,-0.487280911,-0.516267234,-0.500358232,-0.443711878,-0.442964958,-0.0405305074,0.17224371,-0.323359545,-0.204413228,0.130166545,-0.0494660785,-0.15062359,-0.164801627,-0.195613853,-0.262264024
30,-0.602339588,-1.01496426,-1.15625346,-1.23270161,-1.42892535,-1.38222128,-1.66474077,-1.19453066,-1.68139038,-1.27418003,-1.17550538,-0.999418753,-1.04287659,-1.06319137,-0.704104906,-1.19448258,-0.770699842,-0.454643462,-0.798353443,-0.430937729,-0.39206495,-0.425273718,-0.516402462,-0.325047359,-0.22660827,-0.054410929,-0.204872698,-0.228389171,-0.292851508,-0.0633744298,-0.182119586,-0.522745818,-0.00346932051
31,-0.793355429,-0.90827251,-1.05327254,-1.5553153,-1.60523338,-1.74532314,-1.75227997,-1.77803724,-1.63949126,-1.60692136,-1.46559883,-1.32248073,-1.39871561,-1.31021292,-0.820872533,-1.07451681,-0.742933348,-0.826706852,-0.780655686,-0.442733181,-0.593351594,-0.345665345,-0.536789265,-0.051234405,-0.0280476562,-0.131533677,-0.0306860128,-0.159529696,-0.278034526,-0.305893204,-0.233154766,-0.233874385,-0.572772602
32,-0.724421603,-0.880521967,-1.14014383,-1.33762034,-1.63556717,-1.7989148,-2.04549671,-1.85262394,-1.77710241,-2.0077647,-1.71628469,-1.59525632,-1.46636128,-1.13821979,-1.37829264,-1.17932853,-0.769626057,-0.633878306,-0.63417512,-0.693286772,-0.269255585,-0.420411635,-0.214250744,-0.351265008,-0.329114987,-0.187571932,-0.161636518,-0.255186085,0.00360593542,-0.0326088675,-0.106459153,-0.292633147,-0.679253685
33,-0.581784292,-0.876001641,-1.13708176,-1.45848265,-1.62234831,-1.77553317,-1.9597163,-2.04246472,-2.3323859,-2.18856706,-2.15423889,-2.12619045,-1.59210508,-1.90935707,-1.46033241,-1.22355463,-1.01301028,-0.54660814,-0.613352842,-0.444132626,-0.643892566,-0.5991123,-0.354698155,-0.463307804,-0.26598097,-0.488836047,-0.342411143,-0.215995667,-0.0776810538,-0.158952816,-0.123749503,-0.36804092,-0.475300761
34,-0.666456311,-0.874249346,-1.15290761,-1.39156335,-1.62692784,-1.9709823,-2.24191974,-2.43743659,-2.51890788,-2.69022346,-2.34959919,-2.15517045,-2.05518184,-1.49229573,-1.625694,-1.32054979,-0.961792116,-0.905958967,-0.825181454,-0.618540144,-0.912506169,-0.770307466,-0.431486831,-0.530428461,-0.232997701,-0.190791483,-0.0475096491,-0.162224293,-0.271984377,-0.129617892,-0.406776988,-0.249972981,-0.446919915
35,-0.339595117,-0.680776559,-0.748151253,-1.21616611,-1.438989,-2.0924644,-2.1655625,-2.40161366,-2.46809858,-2.30508484,-2.65414586,-2.28216517,-2.17111306,-2.158892,-1.91485409,-1.48127595,-1.30652848,-0.974963006,-1.03562813,-0.75967157,-0.54537743,-0.396042929,-0.162461633,-0.388899346,-0.0145247939,-0.33844302,-0.372072307,-0.264145809,-0.0718227145,-0.512455209,-0.58937949,-0.148405312,-0.357367495
36,-0.154115472,-0.648935865,-0.839190916,-1.21010702,-1.43252619,-1.81005015,-2.056964,-2.23705726,-2.35792568,-2.41883997,-2.37480305,-2.60690834,-2.58495119,-1.89016299,-1.91718758,-1.67777942,-1.36584901,-1.21927018,-1.28298713,-0.577885577,-0.846545103,-0.519073413,-0.646589802,-0.261856983,-0.543138636,0.000861068331,-0.184364017,-0.0704838775,-0.0464715668,-0.0749423341,-0.277264875,-0.243313871,-0.568956483
37,-0.0982842989,-0.330385868,-0.487680385,-0.714342746,-1.49211599,-1.39469639,-1.95553623,-2.06258741,-2.33758771,-2.38393212,-2.6596859,-2.31787253,-2.39155262,-2.10014322,-1.8574421,-1.75240411,-1.49521038,-1.26815492,-1.00526014,-0.832568482,-0.691268508,-0.718910141,-0.624657294,-0.298071755,-0.221586006,-0.0824582847,-0.0737201956,0.0188954782,-0.00633781948,-0.471850256,-0.276434403,-0.30041383,-0.276608125
38,-0.0767863154,-0.101765819,-0.372005411,-0.584297685,-0.815061527,-1.67733302,-1.60109456,-2.28482956,-2.08761845,-2.65412482,-2.26775594,-2.50141486,-2.27103827,-2.29167602,-2.07792625,-1.52969376,-1.64750695,-1.28801256,-0.884758591,-0.858334152,-0.767844426,-0.578576551,-0.48077041,-0.292716046,-0.419341898,-0.418321409,-0.0451426584,-0.0812714637,-0.364436128,-0.352961724,-0.493880988,-0.468456049,-0.368044098
39,0.126609786,-0.104559182,-0.068087798,-0.716439306,-1.0280738,-1.14183852,-1.81304642,-1.64620498,-2.05321057,-2.25051354,-2.25337259,-2.23066006,-2.21221693,-2.25809149,-1.85261996,-1.71591202,-1.5905361,-1.58329959,-1.49041595,-0.867221237,-0.730886375,-0.685358975,-0.336490901,-0.518545653,-0.384319924,-0.410717054,-0.0606718185,0.0681077248,-0.249579648,-0.0276644766,-0.155951899,-0.3839357,-0.433825397
40,0.395216739,0.184025835,-0.168048074,-0.287208524,-0.538801578,-0.776472151,-1.28949453,-1.63326451,-1.84201321,-1.7118012,-1.90943652,-2.03302202,-2.06204152,-2.04948271,-2.05801953,-1.64316412,-1.44331096,-1.48212061,-0.910672113,-1.01687427,-1.13730365,-0.747421004,-0.520339417,-0.35413828,-0.249604252,-0.532044506,-0.162242518,-0.094543943,-0.168871951,-0.0427679475,-0.157386569,-0.32464287,-0.386215634
41,0.403882228,0.145276983,0.0481430296,-0.141775031,-0.320822742,-0.783735845,-0.839448491,-0.888576813,-1.30931515,-1.36645538,-1.66699261,-1.89144896,-1.7159242,-1.64898551,-1.64307055,-1.64711729,-1.36765712,-1.31744963,-1.3594818,-0.649302362,-0.731515694,-0.679137261,-0.476976814,-0.678735413,-0.173951694,-0.305425829,-0.16797809,-0.274751764,-0.202677909,-0.105895142,-0.0308270591,-0.0784353981,-0.234302736
42,0.107869897,0.564203848,0.376149254,-0.0703103036,-0.160051392,-0.373596825,-0.554174082,-0.904553842,-0.927719849,-1.2919449,-1.28712477,-1.53214573,-1.52439759,-1.46367478,-1.42296408,-1.11465152,-1.22494569,-1.19861768,-1.11261003,-1.00886491,-0.915484531,-0.70249769,-0.452423887,-0.402104579,-0.181819394,0.0603913875,-0.260541455,0.0856814559,-0.136739004,-0.350067815,-0.292901587,-0.172037904,-0.566106493
43,0.439632776,0.406489701,0.280901583,0.100774892,-0.0466605606,-0.15346673,-0.370640757,-0.604137819,-0.796234331,-1.00721687,-1.06361547,-1.08031013,-1.2495795,-1.28949205,-1.46513901,-1.05493052,-1.28783674,-1.14348539,-0.762679381,-1.07849696,-0.744097889,-0.679912838,-0.621740493,-0.451963044,-0.255162635,-0.367002384,-0.210920137,-0.290042925,0.0793872936,-0.239223434,-0.226706952,-0.194140133,-0.12309594
44,0.42581097,0.119388515,0.184136955,-0.0562021185,0.0555496629,-0.0135088316,-0.26391131,-0.279870685,-0.658703203,-0.403450441,-0.960596842,-1.02185423,-0.679150974,-0.914955318,-0.843158749,-0.781896551,-0.665443753,-0.910866908,-0.814883686,-0.466045981,-0.583951476,-0.705274473,-0.534893841,-0.385990061,-0.299948058,-0.166805549,-0.185824109,-0.134401974,-0.163656243,-0.16865818,-0.15174273,-0.142755568,-0.358719095
45,0.459669003,0.367527693,0.354461743,0.108473222,0.0137414683,0.109455489,0.248868662,-0.333543848,-0.335213591,-0.754570376,-0.55116816,-0.736554589,-0.41798149,-0.978642131,-0.827296359,-0.552382106,-0.393349002,-0.528146056,-0.269151708,-0.549191777,-0.663326477,-0.313219084,-0.15559047,-0.177392248,-0.342099367,-0.0127364333,-0.324059294,-0.133566917,-0.163374815,-0.206658906,-0.196790411,-0.155518322,-0.400366607
46,0.419159126,0.37791602,0.283578201,0.381744808,-0.0816819746,0.259917669,0.16187619,-0.263417574,-0.370882414,-0.120274353,-0.252935342,-0.457338574,-0.583700462,-0.293800218,-0.364466114,-0.471071449,-0.536641858,-0.408598808,-0.508473479,-0.676589585,-0.485782927,-0.26283154,-0.412867477,-0.383014067,-0.188018952,-0.287581213,-0.151484918,-0.185981911,-0.178271215,-0.0682912418,-0.145385736,-0.09916412,0.133263472
47,0.140300646,0.243056533,0.227386961,0.141983791,0.217127254,0.128078774,0.300355192,-0.0980824427,-0.0297362304,-0.163635438,-0.247673002,-0.112858747,-0.0934087721,-0.414041401,-0.254015265,-0.0274011911,-0.363722864,-0.149656046,0.0435443193,-0.280921324,-0.164504606,-0.106346859,-0.133185944,-0.269111321,-0.215539538,-0.320616511,-0.327018219,-0.0687631315,-0.149097871,-0.0894917221,-0.0320205435,-0.200003654,-0.235813155
48,0.307884765,0.27002264,0.170890734,0.356977625,0.462868724,0.269389434,0.216145274,-0.105036876,-0.0771420292,-0.336763137,-0.16110814,-0.235232049,-0.19314124,-0.214160998,0.0244483713,-0.204167909,-0.143581529,0.245281109,-0.0334770612,0.0735561047,-0.150007904,0.133601551,-0.161303092,-0.333517467,-0.117721948,-0.127140337,-0.233273875,-0.0461392323,0.0799581373,-0.137685944,-0.15324725,0.0176292265,-0.252760101
49,0.35713335,0.165105433,0.450855744,0.421314239,0.515903866,0.238105713,0.378905079,0.0136492408,0.0167356465,0.0150739446,0.0461820009,-0.0128733004,0.0942163837,0.0268573275,0.20244487,0.0786857343,0.200455104,0.0905282955,0.228434262,0.137487234,-0.054480911,0.126288431,-0.099526057,-0.168534718,0.0385473897,0.13954261,0.11301649,-0.0365293943,-0.119935097,-0.0111728746,0.0582658622,0.152483884,-0.117441927
50,0.370395858,0.291500534,0.352589862,0.388753386,0.163728453,0.387575905,0.222762443,0.0442484147,0.17495156,0.0267725573,0.128552817,0.136802904,0.155984045,0.234265701,0.116296191,0.142270434,0.245415306,0.0398826121,0.226851325,0.259953565,0.13000581,-0.0382089351,-0.141108447,-0.106558447,-0.0471570713,-0.0736643627,-0.252616852,-0.425920977,0.0309663591,-0.172777448,-0.0948700328,0.15898376,-0.202973202
51,0.104598099,0.548551085,0.342506288,0.21866171,0.444207563,0.15566442,0.00931198532,0.266399345,0.226502472,0.0523778683,0.302555168,0.132439231,0.257420444,0.266195856,0.0461910188,0.0142481997,0.563620141,0.511577303,0.215340504,0.00243987212,0.412347749,-0.0132486623,0.223500394,0.0184871607,-0.197597569,-0.0641718459,0.225330072,-0.191180076,-0.088371397,0.11588509,-0.0941721648,-0.180424779,-0.0147998247
52,0.101670276,0.217887942,0.373745183,0.50202948,0.172632261,0.186062597,0.0190349607,0.157188878,0.121111703,0.0795995078,0.369778269,0.186604575,0.270306723,0.245754087,0.310412928,0.375779853,0.445211704,0.173716191,0.238829236,0.310177216,0.137268777,0.306992049,0.24062625,0.05145415,0.114465888,0.106321278,0.0459089312,0.0953634717,-0.0900617988,-0.00547628944,-0.0481440039,0.0135655681,0.313902771
53,0.175859514,0.434302452,0.234543684,0.303241448,0.252969308,0.100400644,-0.0723478005,0.0970537883,0.0606643166,-0.0422696379,0.148353428,-0.00407917384,0.308380072,0.161128745,0.478301798,0.325299264,0.457776603,0.402776002,0.614874712,0.533733478,0.358976106,0.195771129,0.453998134,0.146691463,0.160713333,0.227046669,0.0414451419,0.0602409274,0.128964354,0.300643109,0.25691903,0.0192945578,-0.0357359656
54,0.323035111,0.131420703,0.148077804,-0.0536631076,0.135971353,0.210795974,0.27496827,0.0746293191,0.290459496,0.290906756,0.112837973,0.269918717,0.155042127,0.437700032,0.300735181,0.300126254,0.265422325,0.443310918,0.578088597,0.396628141,0.329635257,0.361416098,0.379022992,0.237015936,0.253455049,0.118080675,0.0422677173,0.194785822,-0.203601848,0.131135217,0.29174815,-0.0157038267,0.0642250902
55,-0.00815092017,0.180240203,0.411539554,0.190790737,0.229993059,0.164935716,-0.0117567394,0.0228682719,0.365204249,0.346676199,0.1525962,0.175562305,0.359605036,0.514385232,0.189511653,0.612881005,0.515412488,0.632318112,0.354388394,0.592821087,0.514819825,0.415475735,0.194074023,0.286950286,0.266016581,0.0170287644,0.170459409,0.229456201,-0.258427523,0.0877888288,-0.208779323,0.214982525,-0.0918020013
56,-0.0529949052,-0.177235253,-0.329163336,0.0048845663,0.0375560988,0.094846203,0.313340842,0.234396048,-0.209242728,0.0656388232,0.43855794,-0.106047043,0.198868982,0.118561505,0.348606297,0.547840274,0.370137767,0.202411776,0.541166751,0.358467445,0.35940939,0.527112984,0.160785917,0.344758001,0.298988953,0.396727726,0.339264513,-0.111356595,0.00857431854,-0.0408470033,0.180545482,-0.023549354,0.29041762
57,-0.048746542,-0.311573501,0.105557505,-0.0164106997,0.258056597,0.0816880474,0.284920719,-0.0738656646,0.24299095,0.0573195115,0.165484179,0.0642506876,0.259150109,0.0294759708,0.337946803,0.197290828,0.288731662,0.653750244,0.471901091,0.593662862,0.677717348,0.368869687,0.405033287,0.626875967,0.342872953,0.0183311265,0.366980363,0.194805267,0.102954783,-0.0633395655,0.0564007231,0.143463951,0.418012745
58,-0.0621765925,-0.172627149,-0.0595348748,-0.233844675,-0.000613070437,0.388027951,0.10561012,0.107447505,0.311769089,0.303812896,0.0854696094,0.657312702,0.302754553,0.461838274,0.364537346,0.181622976,0.168474402,0.536074114,0.354300716,0.571131946,0.49345165,0.371690319,0.492670849,0.254909889,0.429872721,0.323086964,0.130323852,0.211947696,0.0831949344,0.111568196,0.0859396361,0.163935744,0.129731224
59,-0.587495338,-0.141237081,-0.153726135,-0.0581953667,-0.0293558317,0.0436717176,-0.138439662,0.0850299627,0.181915211,-0.133076918,0.265106374,0.172273353,0.333947057,0.437527858,0.399876754,0.622508444,0.446560689,0.346212429,0.396505015,0.81578399,0.661881497,0.480816394,0.369418385,0.369869439,0.375699879,0.160598288,0.353409208,0.179294461,0.294437082,0.0628726348,0.393745832,0.336578935,0.33843068
60,-0.299963619,-0.0873080763,-0.112511648,0.114054079,0.35124104,-0.173747461,-0.0627733891,0.0904118677,0.33987967,0.0728793927,-0.0203107155,0.102965012,0.331586547,0.389498596,0.566859935,0.325864565,0.621241556,0.50672205,0.593975822,0.691689643,0.406432504,0.440340926,0.464677687,0.241311366,0.411761329,0.211847741,0.441658774,0.0225717179,0.357012824,0.233528678,-0.0415684705,0.382650439,0.52625715
61,-0.169804404,-0.228748489,-0.221653914,-0.0368576699,-0.344112786,-0.186754118,-0.148490156,-0.0562590694,0.23311468,0.148487704,0.0747556924,0.152151329,0.344493842,0.179450405,0.228262664,0.194402478,0.405967633,0.684031978,0.705748291,0.762418472,0.356538329,0.643254606,0.490793542,0.518813965,0.40123664,0.506778133,0.302626208,0.242006893,0.170775366,0.112791975,0.483123237,0.231336662,0.516005955
62,-0.161286173,-0.224685178,-0.309270159,-0.201973013,0.199324074,-0.1770658,0.0999303076,-0.266776232,0.186159144,0.214968713,0.157617405,0.172222836,0.464709335,0.342706083,0.291786737,0.378876304,0.593268917,0.715719861,0.601085305,0.604373199,0.533349607,0.614180321,0.675457952,0.682781027,0.448485754,0.387162434,0.264929386,0.161897248,0.299443856,0.427586831,0.267573446,0.430689754,0.37091818
63,-0.407937338,-0.178982778,-0.260894315,-0.0265202998,-0.235795352,-0.0896265242,-0.0339176577,0.0125679575,-0.328053386,0.0530943107,0.132526544,0.540978208,0.174321718,0.182999769,0.591131813,0.456679384,0.832647382,0.56408923,0.675799787,0.6043855,0.637420833,0.815191823,0.838836262,0.532871822,0.514297539,0.520601211,0.345946824,0.396962245,0.460824853,0.530078921,0.415170555,0.23429768,0.409101237
64,-0.282194366,-0.359289731,-0.171556057,-0.516820922,-0.313501224,-0.101675696,0.135369996,0.0140789161,0.435785752,0.24692,0.335640376,0.286339544,0.336111577,0.528452965,0.423957532,0.629148561,0.366372412,0.585247969,0.930080639,0.607667618,0.726840072,0.80588651,0.629551087,0.452924943,0.801710286,0.538953421,0.531229827,0.454127894,0.55945119,0.504486719,0.215083167,0.384093995,0.445402475
65,-0.530216157,-0.112429604,-0.46455426,-0.206061625,0.0765640397,0.130713405,0.278517826,-0.154386263,0.0924729483,0.39584553,0.323349964,0.300881326,0.31414258,0.60057434,0.713978056,0.619687387,0.744849419,0.76145646,0.671508932,0.73569964,0.736589598,0.892120126,0.9829847,0.401986167,0.622615636,0.617165037,0.352487008,0.468961486,0.557213092,0.375619765,0.568743556,0.601043346,0.498140035
66,-0.30640011,-0.422755612,-0.593403095,-0.327316545,-0.14863962,-0.0764627127,-0.0429130604,-0.0518806514,0.229969859,0.4555153,0.274043096,0.324735921,0.659192247,0.57118259,0.608095134,0.704852183,0.800360318,0.824673726,0.85403619,0.850919954,0.701635607,0.725644314,0.999509909,0.686592746,0.794011216,0.620524656,0.456357336,0.668201358,0.453167426,0.736678272,0.361615245,0.42481683,0.450263412
67,-0.299623887,-0.280394106,-0.131528468,-0.182228147,-0.0870445181,-0.148905114,0.0334351821,0.230826316,0.0235821936,0.162082574,0.323072376,0.341755448,0.292158894,0.377596935,0.406108234,0.632506375,0.74174728,1.10551256,0.751564956,0.991545707,1.0063993,0.850864756,0.737366286,0.674797091,0.72742308,0.536084069,0.573086767,0.415610518,0.494022835,0.52875971,0.71299327,0.270603493,0.412993165
68,-0.261698124,-0.426480336,-0.0980927846,-0.122574245,0.0910826397,-0.138632582,0.244363843,0.163755088,0.421553701,0.210993787,0.315210495,0.274651523,0.433696658,0.797654787,0.88385453,0.921443806,0.872833673,0.987539719,0.969668354,0.935108038,0.919390379,0.927914947,0.938440681,0.946294205,0.676946046,0.806037092,0.676405253,0.490056239,0.52898351,0.426348364,0.649768489,0.471828108,0.755240569
69,-0.407856509,-0.406203572,-0.34692479,-0.0306818035,-0.211714965,0.326959476,0.0488693637,0.559299915,0.531442971,0.350328288,0.279399013,0.512300578,0.695423838,0.794515816,0.606150213,0.92074262,1.07403709,0.972962183,1.10345051,1.27344273,1.42889676,1.08674595,1.01695612,1.21872512,0.910014019,1.02631473,0.734954882,0.638438675,0.64374012,0.73721255,0.62713954,0.575169463,0.358102717
70,-0.214916736,-0.56375844,-0.23432329,-0.068042996,-0.162743826,0.102165508,0.422012462,0.304257273,0.459843384,0.596162685,0.636363939,0.743646602,0.718897273,1.02913238,0.994512367,1.07751065,0.677387497,0.981701696,1.29653316,1.10480495,1.09243591,1.2422461,1.36251078,0.785766914,0.966701246,0.761618084,0.769905912,0.577845679,0.504265556,0.753245531,0.753722489,0.64980439,0.928334651
71,-0.250833442,-0.292560891,-0.371656865,-0.0189906293,-0.151238114,0.0960678472,0.159989289,0.184186405,0.559067728,0.584541854,0.982790231,0.813828931,0.847430552,0.983676654,1.13865004,0.974790276,1.47902052,1.32480408,1.41704932,1.36995921,1.21650955,1.26042744,1.20515404,0.959192715,1.15391147,0.8586588,0.760962233,0.65439847,0.785224644,0.677225931,0.650158627,0.646141755,0.688040248
72,-0.175184124,-0.258318241,0.0902218306,0.113937304,-0.0443432158,0.379547901,0.44637722,0.433542335,0.742344431,0.942235289,0.994209313,0.860175464,0.956987275,1.03156569,1.36257485,1.25694166,1.60285804,1.18380253,1.41592436,1.26785081,1.23926999,1.19772092,1.04426083,1.29300799,0.931653761,1.12316585,0.845457319,1.02482872,0.856379623,0.49214464,0.478491824,0.65220721,0.398961472
73,-0.30236712,-0.122051445,0.47539213,0.0977534412,0.170623475,0.185347703,0.205352368,0.582758436,0.738836936,0.814424826,1.04545997,1.07720429,1.26240372,1.39170192,1.31174706,1.38543239,1.45953997,1.23996483,1.45168041,1.2318895,1.23574683,1.17195985,1.34882762,1.43141608,1.10047913,1.20246864,0.967962203,0.780389025,0.730042008,0.547942508,0.54021466,0.468902255,0.420168865
74,-0.00826754936,-0.23458561,0.100868675,-0.124727735,0.424618759,0.51137252,0.544172993,0.958511381,0.811448028,1.13406653,1.25743599,1.04516876,1.37015724,1.41006686,1.60078533,1.56867952,1.56862651,1.51416376,1.46566252,1.42132766,1.22016673,1.44780044,1.04344801,1.28357628,1.23957191,1.0464874,0.869042259,0.71617309,0.781947443,0.720713561,0.630075688,0.769926876,0.873734363
75,-0.0488765079,0.289370803,-0.126617952,-0.00171206792,0.238768972,0.470583784,0.863193786,0.79742372,0.846756066,1.24884098,1.22242952,1.29585603,1.38357282,1.56926985,1.67774762,1.44139259,1.57265993,1.4860473,1.71114791,1.37619425,1.57275365,1.46690389,1.41878169,1.28137936,1.04201646,0.873382437,0.937462014,0.701409163,0.588567685,0.508565182,0.828639072,0.579328172,0.549525481
76,0.157494901,0.00799623653,0.270743053,0.238540267,0.525101756,0.886162577,0.585015297,1.08011825,1.48403502,1.52694544,1.46252209,1.37909385,1.71645702,1.62245813,1.79120725,1.66642773,1.99650157,1.37433283,1.6893656,1.5791756,1.44958098,1.55618239,1.28102236,1.14200526,1.06875518,0.752839253,0.910195735,0.883108473,0.754941853,0.539407969,0.425096751,0.402757661,0.653955475
77,0.0183774915,0.239342633,0.45840285,0.48823788,0.308603443,0.425565285,0.85461612,1.12350084,1.34103734,1.49434371,1.69013803,2.01678901,1.92155349,1.60007629,1.89175388,1.80795054,1.58846258,1.8621884,1.86184619,1.72310181,1.80883958,1.50311722,1.29662354,1.45902624,0.917444614,1.17663469,0.730510446,0.68489657,0.895186555,0.540919044,0.437405034,0.0559135025,0.416759874
78,0.0096584593,0.293032037,0.168069327,0.380666099,0.728842754,0.900065588,1.14106005,1.20446004,1.68002679,1.52443529,1.86439703,1.83219839,1.64533475,1.72760139,1.66692638,1.81983146,1.59325811,1.98775829,1.73283389,1.38601758,1.36114048,1.4206022,1.41451229,1.44764524,1.02054258,1.05801363,0.897781996,0.68115755,0.433402592,0.354269707,0.514039979,0.58778385,0.415082129
79,0.386160318,0.530704548,0.575022346,0.299253999,0.925217427,1.22989968,1.25305189,1.55833329,1.47812979,1.50891376,1.8722793,2.24399765,1.94324575,1.9070671,1.70364794,1.81681757,2.07266656,1.89325839,1.41296374,1.61374604,1.35567767,1.22598681,1.32431134,0.980265035,0.793493638,0.859490306,0.752513951,0.538580461,0.506872759,0.460555074,0.423926605,0.403422532,0.207887641
80,0.103267453,0.32298574,0.462832792,0.891144334,0.761661686,1.10501005,0.879460287,1.41126432,1.99183599,1.65177254,1.9361657,1.79608475,1.78485529,1.95622235,1.78597756,1.85059571,1.94845662,1.93654379,1.51815134,1.29107383,1.20219747,1.07412621,1.25098559,1.15048091,0.859630971,0.670033808,0.552782042,0.522269495,0.566108874,0.748562285,0.453302595,0.44172835,0.426223509
81,0.366567974,0.435318802,0.757859198,0.8775683,0.700401423,1.05541114,1.29032885,1.68192556,1.4456825,1.92023643,1.82401681,1.99687673,2.05781226,1.96697191,1.71606378,1.69982754,1.76779566,1.89550663,1.31701736,1.29821802,1.25420049,1.34791773,0.991525267,1.01003949,1.10893819,0.654671326,0.82642624,0.699545024,0.464907277,0.516538985,0.467776456,0.314408008,0.426795803
82,0.211982199,0.689579879,0.557362931,0.66802235,0.957488691,1.16976637,1.39691161,1.50522461,1.79273882,1.76651924,1.82890271,1.97934974,1.6644961,1.70746561,1.8306894,1.85348619,1.71153802,1.37782311,1.29367457,1.0778068,1.16292952,1.10170894,0.91637734,0.77897941,0.877436994,0.59519794,0.509160249,0.49329438,0.270098245,0.312009705,0.183554954,0.243724631,0.255281937
83,0.654947695,0.732478769,0.566875579,0.704722559,1.14551642,1.13437274,1.53621533,1.88588304,1.4892999,1.91731303,1.87572166,2.07161708,1.66605668,1.85095943,1.94632919,1.56033273,1.41655511,1.34373531,1.20610131,1.21538918,0.994644638,0.934985017,1.07066689,0.965281909,0.990951374,0.796929948,0.338346177,0.402895337,0.632160487,0.0923355645,-0.0368308716,0.0590725826,0.191556637
84,0.710315679,0.798326545,0.590648089,0.880128701,0.99052333,1.08246895,1.41425306,1.54046522,1.84661303,1.59933109,1.83130147,1.76052663,1.84866639,1.81175057,1.90234005,1.58833338,1.42392561,1.07926528,1.19294292,0.87657152,0.855602809,0.710544045,0.767289503,0.602435211,0.314941466,0.617726239,0.614013087,0.314811202,0.418807754,0.334805374,0.067922024,0.263760753,0.0792237715
85,0.798335239,0.901222978,0.880797078,0.695922112,1.16760026,1.18394529,1.55375296,1.2934529,1.39723633,2.01770184,1.81180752,1.98235476,1.46084136,1.75121659,1.54515994,1.50795007,1.37913063,1.007212,1.03369945,0.989705567,0.853083048,0.708058233,0.46834592,0.478725763,0.563110971,0.54526127,0.250851053,0.309194958,0.18774813,-0.0615231094,0.152919508,0.256249897,-0.0293333384
86,0.632996675,0.617873963,1.00355623,1.01514008,1.45452532,1.21370643,1.53596758,1.34210921,1.63670026,1.79657938,1.64185281,1.60165689,1.54528086,1.51945341,1.55417795,1.45367505,1.28636322,1.0065416,0.904949607,0.891313133,0.767695073,0.579295264,0.38011768,0.421866097,0.344801869,0.313806662,0.133651552,0.244412338,0.311868341,-0.0172460217,0.000965296534,-0.159545858,-0.165535989
87,0.778927602,0.721511929,0.689936135,0.992496537,1.01942119,0.946269588,1.39606579,1.3963281,1.31602785,1.46376052,1.40038065,1.57926676,1.65469857,1.08699969,1.43686795,1.34442157,0.937622564,0.808878564,0.480893274,0.771665388,0.379438399,0.406591812,0.500054418,0.439735483,0.285650501,0.39350635,0.246176032,0.250480338,0.195724173,0.241048248,-0.177077778,-0.0209931117,0.128199338
88,0.803161633,0.790771704,0.986545944,0.899693179,1.1987056,1.32113441,1.23260329,1.23027882,1.34028371,1.42636382,1.29850536,1.41735383,1.36240156,0.940255278,1.19889825,1.15825959,0.578261277,0.631978186,0.641402295,0.342329201,0.473967858,0.351859334,0.198860972,0.326617889,0.508907002,0.22566146,0.0197027575,-0.00737640908,0.0131482335,0.147489734,-0.00188176764,-0.0629199785,-0.0749839856
89,0.883511582,0.60738679,0.844525681,0.956067395,0.888575951,0.918334253,1.19167682,1.17354059,0.989926744,1.1471297,1.09793818,1.27292154,1.36333987,1.05298595,0.953719149,0.84869691,0.762655541,0.701896017,0.359195493,0.162051058,0.258944761,0.0543470564,0.173426436,0.0342393973,0.13363802,0.216809679,0.122998972,0.0306369935,0.0599340285,-0.107056154,-0.282913029,0.100986698,-0.191386528
90,0.739872539,0.571859096,0.813664569,0.644058399,0.803298566,1.03034211,1.24490382,0.951968049,1.0264284,1.02128532,1.06102533,1.00236694,1.14072222,0.912463888,0.928193646,0.877739167,0.718624979,0.452067942,0.41024405,0.333523029,0.17575289,-0.122456865,0.283117499,-0.164233962,0.14981525,0.353793385,0.0973719472,0.120959126,0.103012325,-0.224309238,-0.0839285672,-0.188072273,-0.0523339668
91,1.08691821,0.76084341,0.880833371,0.806018581,0.596107593,0.762174032,0.917809996,0.906791238,0.846112104,0.986973474,1.1536079,0.898018056,0.841105908,0.841372519,0.608755766,0.606436299,0.39464362,0.611490714,0.579862339,0.151559127,-0.0830998129,0.0202869151,0.00157156693,-0.31987631,0.0486608466,0.127574004,0.0958453844,0.280081369,-0.0431971084,-0.061349491,-0.199649387,-0.476365202,-0.239678443
92,0.855450659,0.520844025,0.848425402,0.787549982,0.695529298,0.962017918,0.998718868,0.890549034,0.96308674,1.01929028,0.916004358,0.913043688,1.07697044,0.75613868,0.413253104,0.2629206,0.361422643,0.357078507,0.164377773,0.146732491,-0.0744383163,-0.256460492,-0.0725098783,-0.0476969132,-0.245761476,-0.0142153837,0.00944037457,-0.112169108,-0.41468879,-0.210208236,-0.148414908,-0.113741711,-0.498778884
93,1.01528906,0.815739579,0.68556054,0.579685983,0.354508977,0.804828078,0.735215662,1.11369097,0.641273135,0.802459088,0.714403286,0.631201176,0.738468122,0.608677429,0.272628314,0.2855449,0.281290409,0.190269065,0.0192379631,0.00804183203,-0.0818250791,-0.0606885294,-0.0452285619,-0.129127194,-0.214736211,-0.072268172,-0.202060391,-0.210335208,-0.416902595,-0.352025975,-0.295450168,-0.327643651,-0.338637925
94,0.735379001,0.950082769,0.527252331,0.651944261,0.676086766,0.899365548,0.473014294,0.572139985,0.215775227,0.817615883,0.438569011,0.599750527,0.44596572,0.461091665,0.603935813,0.316313216,0.269007852,0.0872147803,0.088548458,-0.182140918,-0.0502839412,-0.0201623912,-0.169429764,-0.137268704,-0.170133208,-0.347257203,-0.240216261,0.0207207368,0.172431931,-0.234240014,-0.173153527,-0.069995287,-0.120617495
95,0.588408802,0.725110213,0.506302188,0.705898678,0.80208691,0.599252586,0.441296903,0.427888737,0.550239339,0.693324613,0.448522262,0.630004546,0.353954139,0.26536065,0.477097524,0.00824436752,0.0386874684,0.280497848,-0.402065763,-0.295969417,-0.182693036,0.0610430956,-0.22366832,-0.260840083,-0.34470366,-0.0312235867,-0.149456944,-0.244741426,-0.0860464518,-0.00928492158,-0.180033762,-0.275719694,-0.440473349
96,0.548756159,0.73511858,0.723644602,0.395650159,0.525417235,0.629803853,0.554575242,0.627434092,0.713369626,0.133588481,0.410449805,-0.0287363851,0.607276249,0.447506446,0.144870599,0.218884613,-0.0609165777,-0.0396051605,0.0016821847,-0.0302411901,-0.0280926323,-0.238918016,-0.0455594499,-0.188925576,-0.363289559,-0.190933609,-0.0408097864,-0.241733199,-0.176502334,-0.286858902,-0.403949785,-0.355537118,-0.421122364
97,0.841799271,0.666198213,0.698742051,0.677744895,0.704592539,0.431449815,0.458874448,0.28522198,0.308380397,0.277505693,0.418451177,0.389244803,0.498776766,0.206489959,0.239049905,0.0482667866,-0.0153823048,-0.0669320414,-0.0869128592,0.0866014909,-0.133035495,-0.100575829,-0.397468779,-0.191775957,0.0635135516,-0.240533738,-0.175638727,-0.212534904,-0.0900479847,-0.16567768,-0.279667131,-0.319858155,-0.210650427
98,0.476791711,0.675184979,0.784510317,0.539010834,0.713788938,0.459140227,0.59004723,0.309518438,0.266396615,0.456839049,0.333264326,0.111925816,0.515070142,0.305098666,0.250765477,0.195650552,-0.142316209,0.0820503469,-0.178177772,-0.0336944531,-0.26752843,-0.29867554,-0.144063947,-0.125657931,-0.0852184016,-0.0305867589,-0.168352934,-0.145032989,-0.293991357,-0.0589404928,-0.141279243,-0.445649381,-0.304700025
99,0.829110043,0.65453848,0.592362479,0.581146613,0.469684127,0.472494485,0.383005141,0.279286881,0.370893924,0.319576001,0.103704947,0.430970171,0.212065133,0.0720500676,0.195705012,0.182501369,0.169001785,-0.096943839,0.040336445,0.00394415099,-0.138894363,0.0890178018,-0.143142997,-0.267926356,-0.177200004,0.00193082952,0.233278316,-0.150824733,-0.152302987,-0.384495066,-0.0441721642,-0.162892967,-0.183218943
100,0.36248667,0.549362926,0.759288764,0.543849469,0.522431221,0.332359175,0.299098728,0.277919949,0.307379682,0.162874008,0.367764503,0.285148502,0.314432167,0.256076433,0.356384172,-0.0223575679,-0.214828603,0.00711035572,-0.107915054,-0.24447379,-0.326240641,-0.110861215,-0.087473029,-0.150720862,0.126538522,0.0534134299,-0.118391755,-0.257934665,-0.210342691,-0.169263639,-0.225881713,-0.231558433,-0.245013542
101,0.79874715,0.513433543,0.559323176,0.402449259,0.150726988,0.119094289,0.0105327612,0.353573188,0.21543201,0.0351326719,0.325695681,0.057847601,0.173969495,0.179708602,0.126458997,0.309248733,-0.396777025,0.114966728,-0.139133344,0.176911705,-0.279147825,-0.152217809,0.0352093145,-0.0219402381,-0.0715386832,-0.0864782582,0.0098887748,-0.26600801,-0.159127697,-0.171862496,-0.272412425,-0.205680302,-0.147082261
102,0.627513755,0.294263762,0.435758871,0.490359408,0.502602267,0.293643415,0.496954474,0.517564097,0.12528745,0.357808836,0.592807072,0.204763104,0.270505311,0.05877243,0.263494845,0.26128636,0.237586962,-0.0585948542,-0.0378271233,-0.103955479,0.0337698552,-0.13319023,-0.126363789,0.057645214,-0.202611255,-0.0873785842,-0.244957806,-0.273462284,-0.150365641,-0.189651319,-0.290718267,-0.0786004592,-0.318091751
103,0.416930845,0.608060829,0.390399298,0.405513049,0.495041916,0.344423874,0.29061555,0.293614855,0.0479883343,0.369674846,0.0148026956,0.195027296,0.0846020445,0.320567343,0.397652934,0.441954419,0.0716146769,0.293372727,0.225912355,0.0559567563,-0.00185531858,-0.0472168529,0.0656308555,-0.236302325,-0.162093988,0.216373943,-0.238909693,-0.124290258,-0.394324516,-0.0784336749,-0.24685328,-0.611035957,-0.367549528
104,0.530069263,0.295844168,0.621582622,0.505230422,0.325997855,0.223217495,0.271027902,0.0879517929,0.192273047,0.269686417,0.0689016105,0.114818743,0.103269194,0.344767347,0.179171583,0.515810946,0.13935742,0.210030641,0.148612052,0.214921226,0.195115902,0.093072922,-0.0978945644,0.125252291,0.0901270715,-0.258967957,-0.312534436,-0.0403131326,-0.12485373,-0.106948448,-0.14719163,-0.225923064,-0.359447509
105,0.488375663,0.376342913,0.411511583,0.428129861,0.377135524,0.29964457,0.343583973,0.0113967528,0.0468446031,0.275013762,0.235694407,0.356522782,0.36943588,0.179769921,0.382721417,0.0990485594,0.403523769,0.117084805,0.33924649,0.16707871,0.120173109,-0.0432690402,-0.234355629,-0.136182171,-0.0667548423,-0.0502469617,0.0243809668,-0.0942792526,-0.00861409726,-0.209001122,-0.169367911,-0.570551108,-0.271595178
106,0.447789651,0.421614016,0.20701402,0.492929215,0.47745311,0.260563487,0.319813299,0.0226222592,-0.00026200502,0.242622999,0.288134907,0.0831864019,0.204588937,0.180252791,0.125827617,0.116370296,0.0492377611,0.392081218,0.162862301,0.304458058,0.180254401,0.184923792,0.198095753,0.23381661,0.152098831,0.140266944,-0.142189123,0.029596014,0.0898260506,-0.319835663,0.0658421294,-0.319266324,-0.223113927
107,0.325404646,0.724175513,0.443786048,0.481980378,0.530646601,0.156967658,0.35932467,0.0612270978,0.330999629,0.169706509,-0.0098216387,0.0490181131,0.368018826,0.297561651,0.479928565,0.352499908,0.2763249,0.294573431,0.495835665,0.187618196,0.276027799,-0.087777357,0.105227799,0.317669947,0.0953699463,-0.0137468471,0.0241214791,-0.326622725,-0.149447587,-0.13531105,-0.273200336,-0.0426444409,-0.268957461
108,0.39493277,0.680107128,0.435285191,0.345862536,0.184740942,0.356002604,0.324077009,0.238066749,0.194338597,0.0245733451,0.495831535,0.228955724,0.496667969,0.245870942,-0.106034501,0.179075213,0.225498253,0.21955927,0.233177629,0.168974452,0.176170481,0.333523093,0.057092151,0.29483502,0.139464129,-0.00959557256,0.0479934305,-0.115830418,0.198958331,-0.23882945,0.107603766,-0.270470257,-0.314516537
109,0.104571246,0.353969369,0.430593718,0.151765565,0.225116603,0.409187667,0.180849669,0.351227566,0.111994231,0.00629368352,-0.00528405429,0.257548085,0.13533736,0.468399326,0.321655805,0.360453367,0.49848501,0.365956454,0.227175838,0.304461412,0.215403666,0.166098006,0.351888619,0.173709332,-0.0979713047,0.0135659863,0.168010435,-0.0160587079,-0.0440375809,-0.0800725554,-0.00348830655,-0.0293214639,-0.171829111
110,0.471798469,0.256613769,0.504403841,0.354244656,0.320444592,0.268138761,0.365317825,0.141576807,-0.153192825,0.461749125,0.217200904,-0.0143133394,0.455805068,0.340986308,0.360112268,0.392964311,0.601132824,0.288177112,0.295141452,0.254123638,0.304052834,0.65836949,0.203656333,0.100786445,-0.112888174,0.168170517,0.0341282173,-0.0444200349,-0.162129861,-0.0308131182,-0.156698872,-0.0283538191,-0.0994662988
111,0.239832392,0.264055733,0.135063302,0.299441899,0.304339057,0.131363896,0.347965906,0.0256635455,0.268159755,-0.124461541,-0.158518617,0.343425507,0.039818688,0.0972812342,0.225803783,0.422521621,0.473831506,0.549078384,0.358187907,0.0690849425,0.379495443,0.400982216,0.413324075,0.259639381,0.099411036,0.324783928,0.0318108688,0.172638293,0.262717326,0.00537767162,-0.0671845508,0.0503573452,-0.066145027
112,0.26310943,0.108537974,0.460298391,0.0850331523,0.0853704208,0.110528578,0.451842816,0.293505316,0.455550326,0.186587795,0.0865162131,0.427406549,0.304353471,0.464537487,0.466827588,0.182570324,0.258042071,0.134907627,0.321601353,0.182676676,0.357916201,0.380060981,0.252098224,0.296083639,-0.14847269,0.02707629,-0.0175700425,0.109717909,-0.062298141,-0.0578066231,0.00616594526,0.228543139,0.0935251117
113,0.0578302709,0.139934087,0.34777634,0.125326118,0.244007466,0.300884348,-0.0974955891,0.108227472,0.147971284,0.216302338,0.325348632,0.236146784,0.143367071,0.473396116,0.382918601,0.459773019,0.400574791,0.193870647,0.398994247,0.336687275,0.186334284,0.118687229,0.435948021,0.167644614,0.269130364,0.11606967,0.00300767676,-0.109595311,0.28206999,0.130200819,0.056009181,0.0275806505,0.222221168
114,-0.134798677,0.373752583,0.137927793,0.298694872,0.18827137,-0.011910946,0.150243442,0.153433066,0.249715631,-0.00772411275,-0.142691169,0.323513603,0.206609054,0.263437588,0.405028727,0.633865899,0.365705397,0.506898993,0.509164006,0.328226559,0.608167731,0.580173942,0.2206488,0.0502449521,0.341244455,-0.0835047236,0.0735908123,0.0503495332,-0.189332172,0.0260715035,0.0978352005,0.102600162,-0.00296726552
115,-0.0306750148,-0.051972237,0.297369961,0.197670914,0.142845463,0.294309434,0.0297701632,0.20814198,-0.0237282304,0.0167187473,0.192882979,0.0509880938,0.160298657,0.20358728,0.323672283,0.663931977,0.213363513,0.59450868,0.420464634,0.662298304,0.399547468,0.17268712,0.155177771,0.266312489,0.0930788899,0.0825345962,0.180224024,-0.20880348,0.292669421,0.316768519,0.239952941,0.122894485,0.106558965
116,-0.116550448,0.118857302,0.0613887922,0.120591959,0.272424614,0.135476652,0.124024728,0.162161843,0.275901355,0.0197218222,0.117953597,0.297194573,0.291602464,0.436018163,0.325892556,0.35287293,0.479941252,0.40510522,0.691674527,0.62114802,0.477287831,0.231429624,0.173166438,0.240976524,0.259536777,0.0937121996,0.182565652,0.01354319,-0.206094266,0.304692662,-0.122355103,0.16397976,0.238757747
117,-0.193964272,0.129681164,0.102361923,-0.0179983459,0.0403009084,0.205077433,0.122215534,0.0125216984,0.299220551,-0.0261104583,0.052384817,0.133364624,0.110961281,0.255024142,0.473621777,0.383294031,0.333413871,0.444705473,0.305989536,0.694995826,0.272392835,0.445060702,0.238091899,0.0557945438,0.0745389906,0.194802354,0.180891895,0.0199342854,0.0738183088,-0.0103975824,0.0994261393,0.153388088,0.462106239
118,-0.14670605,-0.00199064211,0.107771914,0.0413728464,0.182791862,0.0191675639,0.356761691,-0.151788231,0.15175084,0.084610245,0.0250586339,0.314756881,0.209789047,0.451817071,0.541636934,0.568892517,0.288939064,0.476353769,0.318713218,0.370287646,0.212687208,0.259060151,0.384434371,0.360800125,0.175715697,0.0416074908,0.164821332,0.506706246,0.124536351,0.501343387,0.0937845437,0.308854902,0.161628024
119,-0.0451093205,-0.142099982,-0.0570726838,-0.0372475373,0.100997906,0.044350981,-0.114758693,0.0277739634,-0.065609942,0.134562593,0.0513274833,0.0841061535,0.00572232093,0.24920164,0.355109901,0.150300268,0.479890378,0.26880277,0.465694969,0.432141007,0.660194513,0.59141103,0.547623174,0.461148408,0.132081223,0.186571365,0.215480865,0.241589142,0.0822169259,0.299957036,0.223491564,0.476259407,0.271114534
120,-0.268440403,-0.217962349,-0.0736854541,0.0988761052,0.166757146,-0.0604908618,0.07837149,0.160837589,0.0358293771,0.197110096,-0.0110246807,0.0593295934,0.127277385,0.0376283904,0.200447962,0.0388082669,0.530571302,0.334088257,0.534976441,0.44865642,0.424471172,0.280267678,0.422212809,0.26866694,0.0726040003,0.24715313,0.282441601,0.127478281,0.020076986,0.194052655,0.127174253,0.0709174715,0.129154148
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,0.411307848,0.529665781,0.617116616,0.208222719,0.0371754679,0.431795003,0.309265127,0.123297765,0.0254251695,-0.0576489078,0.0405365713,0.136870125,0.0170483674,0.187710197,-0.0553685614,0.141062028,-0.139282738,-0.305908359,-0.0543415421,-0.169366899,-0.221103708,-0.12709614,-0.222246304,-0.118936855,-0.043138378,0.0613458918,-0.161280345,-0.166712585,-0.0869381426,-0.303048524,-0.111258572,-0.34582089,-0.433009873
1,0.556235321,0.73788218,0.436454423,0.229269943,0.263020542,0.362746556,0.2809303,-0.132122831,0.10890313,0.237446485,-0.0169898798,-0.158476911,-0.0624343435,0.124342719,0.0206016481,0.0196609686,0.313644935,-0.0928285779,0.0823043401,-0.126349932,-0.498888458,-0.193739683,-0.358399952,-0.339145392,-0.170772776,-0.0718049299,-0.0474549621,-0.424629114,-0.0514794313,-0.357456122,-0.229093795,-0.257783786,-0.216158698
2,0.602955039,0.602029883,0.162481353,0.257147441,0.156271195,0.121253892,0.150001962,0.0252037777,0.107387394,0.189942637,0.239241978,-0.0321679088,0.00344790168,0.220461276,0.14026177,0.0774826931,0.163768672,-0.0621537783,0.00374272425,-0.149268632,-0.146982722,-0.141251657,-0.215100444,-0.183731654,-0.215829553,-0.205777525,-0.269185348,-0.0348706598,-0.388560207,0.0326219788,-0.0660853563,-0.332531201,-0.149909879
3,0.329040808,0.348110884,0.473230888,0.632377921,0.355422823,0.258202072,-0.132744346,0.258414575,0.0143059291,-0.0349413762,0.0864742358,-0.0358945307,-0.085794185,0.136890264,0.151733186,0.164225265,0.265447387,0.148801076,0.192292888,0.15089666,0.119089642,-0.104902314,0.267136113,-0.0362525171,-0.27224143,-0.342734468,-0.0791496986,-0.249860372,0.00892643535,-0.101757683,-0.219240048,-0.38409675,-0.16698361
4,0.56998988,0.270227004,0.36410241,0.261079187,0.101113436,0.0591515653,0.269985782,0.202653409,0.411032568,-0.08368267,0.376880995,0.135284276,0.0288520175,0.135504197,0.0673244189,-0.117475526,0.315356448,0.258204837,-0.124521221,0.0105589887,-0.0732328223,-0.127462746,0.0138646382,0.118480592,-0.116021988,-0.0963392839,0.00136184545,-0.0719759912,-0.0123255329,-0.124922831,-0.388828822,-0.534238996,-0.240941472
5,0.606388543,0.614444572,0.475366824,0.312543683,0.287495403,0.332573995,0.291922918,0.0430297808,0.299593445,-0.0556556597,0.199237252,0.486732562,0.0148832258,0.0960607232,0.127452642,-0.0331296976,0.0416747991,0.296323377,-0.0319698133,-0.0296815525,-0.482703674,0.087299962,0.111276715,0.0115977832,-0.253741385,-0.225228957,-0.102586461,-0.0425717394,-0.10187681,-0.269929802,-0.365480801,-0.231735419,-0.37903144
6,0.60217525,0.657242226,0.459110453,0.316116509,0.513070413,0.0548306055,-0.00885814229,0.182139288,0.265379064,0.0975301579,0.142636536,-0.0990984202,-0.0292607975,0.0653797797,-0.122018867,0.173627238,0.0519243243,0.0890366856,0.0594815213,0.0147416471,0.245129144,-0.138191546,-0.0680289908,-0.0129216971,-0.0310979909,-0.0766512126,-0.061746441,-0.0559201606,-0.132908901,0.0963137972,-0.246433898,-0.110436666,-0.0494312861
7,0.390884112,0.551324144,0.475535965,0.378033191,0.320456002,0.361411172,0.268926501,0.402195645,0.296080773,-0.0509080271,0.295716228,-0.0330307555,0.113824403,0.0663451252,0.432426002,0.174934869,0.26169083,0.240732294,0.0594652649,0.279599729,0.02180324,-0.178672229,-0.106881203,-0.00730493774,-0.126734612,-0.23238567,0.0338771634,0.0922779312,-0.2544154,-0.296769903,-0.0989304957,-0.300775064,-0.426037732
8,0.425407823,0.492439949,0.65197527,0.297679803,0.565257474,0.606322961,0.0949502402,0.277221407,0.500893365,0.0982008259,0.292929274,0.110421074,0.4385794,0.228466821,0.202350466,0.0595324255,0.087831543,0.165183223,0.318719046,0.117859513,0.324466824,0.100613459,0.0382298975,-0.203257876,-0.0125268146,0.197101608,-0.0422968061,-0.242880085,-0.128670642,-0.107574109,-0.231897642,0.0316449494,0.00814290393
9,0.346915087,0.507088166,0.594221929,0.679285687,0.194189087,0.534179572,0.109739875,0.163676126,0.153846577,0.151893086,0.316940685,0.348630661,0.209965913,0.0158022911,0.429011568,0.400853754,0.577460556,0.116772624,0.307526712,0.208949292,0.179472038,0.0586994306,0.0522474598,-0.0168223684,-0.10236169,0.0887362778,0.0251439038,-0.276116517,-0.243035178,-0.083959758,-0.00955243271,-0.0783808283,-0.198126735
10,0.670928793,0.425806281,0.468575349,0.345714647,0.374401245,0.338042007,0.289577321,0.112236787,0.340968371,0.0425494179,0.169325559,0.0531808613,0.306630948,0.1066144,0.334832951,0.541916093,0.198870917,0.443778732,0.503050479,0.291170521,0.10533695,0.265870391,0.269333223,0.0597334691,0.110718189,-0.0508725466,-0.0337077935,0.193221697,-0.165354505,-0.319334728,-0.114697857,-0.243416304,-0.314322326
11,0.458987812,0.214643148,0.312868611,0.301538465,0.341588456,0.18083569,0.15443946,0.299777968,0.333136282,0.107908957,0.340182763,0.359243063,0.104292522,0.237889389,0.209284551,0.172819255,0.43636988,0.382199119,0.405320551,0.289228665,0.231367043,0.236479636,0.080785314,0.183649221,0.121503566,-0.113913109,0.0482867026,-0.0787134575,-0.141712622,-0.0550927787,-0.286855194,0.019749582,-0.278419329
12,0.415479461,0.36402609,0.308191668,0.418823014,0.244247329,0.171277492,0.24904776,0.249546029,0.331667555,0.172139321,0.00791757338,0.110686622,0.353205719,0.397574836,0.348373805,0.411475186,0.261542907,0.217900602,0.247935906,0.384679846,0.260497959,0.281658693,0.166753153,0.28632617,0.130396489,0.183752747,0.0137127151,-0.070933676,-0.171956037,-0.22497462,-0.0392577713,0.136287223,0.0256415208
13,0.0773127708,0.303596846,0.426948816,0.254796817,0.210978731,0.0518430733,0.116010278,0.367732862,-0.00898965934,0.0528135413,0.246924467,0.384693017,0.343934351,0.444458491,0.164175903,0.460550653,0.3991514,0.121269185,0.572141986,0.183333548,0.114369975,0.368853202,0.156279611,0.0538159432,0.190487936,0.115680099,0.0522599182,-0.03040649,-0.0115360923,0.0792759658,-0.074076394,0.0838871862,-0.302573805
14,0.378715699,0.110016229,0.376154852,0.493413266,-0.0492713828,0.278144529,0.17658936,0.251050054,0.03676894,0.317788693,0.115820504,0.219756409,-0.0110295696,0.404823001,0.556563764,0.713754056,0.244836016,0.30310314,0.432324983,0.479486028,0.482220135,0.259358964,0.0191092776,0.223216981,0.222966756,-0.032173421,-0.0640175921,-0.0529692317,-0.20170196,0.139751619,0.0407009892,-0.147571849,-0.0952033552
15,0.0937392726,0.255879619,0.149695726,0.436235578,0.122122851,0.387435768,0.186032654,0.248919204,0.0589245097,0.160137795,0.223519171,0.51556065,0.261077285,0.059915656,0.69451157,0.250458613,0.333703717,0.38935273,0.604977513,0.438638004,0.388547071,-0.0185838414,0.271686707,0.170249052,0.232460231,0.206416555,0.00793506011,-0.138048281,0.10201127,0.0724531043,0.0645263462,-0.322721257,0.0978659553
16,0.34299537,0.374931656,0.0365710201,0.0946336082,0.293117399,0.329781915,0.137972017,0.174433869,-0.0245088285,-0.0505094672,0.0130033265,0.223800197,0.213078796,0.457412072,0.403063043,0.344942665,0.811575609,0.440767422,0.398880251,0.358303955,0.263322575,0.480015028,0.208193885,0.17547582,-0.00288789793,0.353298222,0.234639277,-0.0399344467,-0.176090278,0.0832259791,0.193261962,0.0561491037,0.0847006699
17,0.156973955,0.294364686,0.333380068,0.233106136,0.0404368682,0.205700016,0.178325929,0.293021191,-0.0937985605,0.0118076552,0.146217988,0.117802508,0.256568847,0.558248626,0.292477754,0.421838553,0.312155833,0.62332231,0.692765002,0.157319404,0.50338383,0.357356356,0.378174051,0.080787638,0.297382101,0.00600149769,-0.0760795317,0.134469334,0.0597640011,0.0714480666,0.224881468,-0.157025252,-0.0640217656
18,0.0837074344,-0.0777482224,0.0489687687,0.229390084,0.339241345,0.210636591,-0.0424244837,0.260154702,-0.113843527,0.0164660984,0.112128268,0.181125049,0.107829886,0.283341506,0.255073549,0.309758878,0.593110226,0.139067366,0.392160697,0.427291517,0.30958403,0.107276507,0.352760104,-0.0053231575,0.208183131,0.0721064055,0.272655049,0.229241508,0.265541804,0.0980753895,0.292915876,-0.0960577116,0.0616194268
19,0.407378357,-0.178937361,0.0768698097,0.07761023,0.0120217891,0.234488851,0.121590689,0.131599161,0.0518509346,0.251875921,-0.0360277304,0.286587807,0.102649438,0.420823016,0.388440207,0.306731027,0.494076751,0.719784433,0.48085004,0.588811575,0.347535146,0.244944695,-0.00853203134,0.354672065,0.196689874,0.098401699,0.160802932,-0.0028282908,0.104693643,0.0997536767,0.110833176,0.110256846,0.267126122
20,-0.0834718139,0.0363124624,0.0885932862,0.248898526,0.118727673,-0.0619466543,-0.215434935,0.105592897,0.158486142,0.0643201148,-0.0280993397,0.212318511,0.324745018,0.296203212,0.447883024,0.178027478,0.62755763,0.146327453,0.34656987,0.546293952,0.606484455,0.469843917,0.33705102,0.345416316,0.33809898,0.232500227,0.176824632,0.155498725,0.260043742,0.31230548,0.206540958,0.104358275,0.207809699
21,-0.051897894,0.186332716,0.284851048,0.164119663,0.0254193035,0.160094446,0.203171861,0.0582036601,0.0733274433,0.122199472,0.155904301,0.3245979,0.555600762,0.385552335,-0.0559324133,0.388959239,0.315034549,0.395772917,0.592941462,0.259081742,0.310851111,0.209841614,0.0932901386,0.485325782,0.182962312,0.202452627,-0.00118092548,0.0109231362,0.284776724,0.0243699991,0.0150577557,0.202035133,0.0530780946
22,-0.239584113,0.279983519,0.131295092,0.185964597,0.215647882,0.00632072624,0.171820158,-0.118727314,0.31397541,0.338815397,-0.032000243,0.0889435744,0.241349195,0.420705497,0.285145207,0.271136154,0.496595473,0.442462335,0.526985665,0.382209102,0.411189611,0.430525741,0.240025761,0.252775332,0.245640887,0.289625773,-0.0192843306,0.203740053,0.143340332,0.338620483,0.374973432,0.247760772,0.25294224
23,0.0474382527,-0.0234694016,0.187563113,0.268104456,0.226400338,0.274060839,0.138652969,0.370666855,0.00290558709,0.268394684,-0.0512401885,0.204448615,-0.0377919902,0.288878712,0.187732247,0.13934386,0.60697391,0.227948604,0.282664229,0.748625489,0.596173333,0.280046234,0.479563454,0.181473784,0.0687396786,0.405183105,0.153557584,0.310350016,0.105939677,0.260349195,0.000630904524,0.155681894,-0.160086923
24,0.00767737501,-0.0618313925,0.283851262,0.0915519366,0.362740691,0.0569364494,0.236703345,0.106213366,0.187499316,0.0995529388,0.165708738,0.279342195,0.159467335,0.244117979,0.29754062,0.381402671,0.557578059,0.678665757,0.328934692,0.456508371,0.443610183,0.263268653,0.1665023,0.451687735,0.147279889,0.309930629,0.266219768,0.0881206754,0.0287614612,0.468848371,0.0171538329,0.372363653,-0.00744004813
25,0.0123486217,0.0908969998,0.0299357464,0.601097306,0.25132676,0.510746956,0.246159668,-0.0940604452,0.231065025,0.311349304,0.263867717,0.0374314949,0.156785543,0.204619697,0.210438818,0.271648704,0.385048652,0.280545196,0.257945306,0.687294169,0.497180786,0.482371581,0.203302246,0.176687009,0.0816231821,0.140971739,0.156758794,-0.242501324,0.379406457,0.214301342,0.175231389,-0.00841502005,0.308715676
26,0.210047414,0.0512886696,0.251271037,0.107431974,0.238253359,0.480286583,0.338557599,0.232831389,0.292375747,0.415105067,0.210906395,0.112651215,0.3142523,0.320419831,0.474096759,0.164366084,0.2835792,0.0934928607,0.455212155,0.185263226,0.526583033,0.466501984,0.565989048,0.455127954,0.339373222,0.265809391,0.128431091,0.165873784,0.0583084653,0.148636954,0.188488881,0.373281503,0.348674153
27,-0.00171605929,0.438200487,0.429111623,0.182421265,0.479724029,0.432373935,0.724249091,0.237846837,0.399832859,0.339674468,0.412656093,0.360046077,0.0641229559,-0.057952541,0.198336853,0.22820516,0.177797145,0.539881598,0.369546812,0.330211077,0.279312459,0.390554915,0.155225744,0.236754399,0.240650453,0.290794592,0.250126349,0.312201162,0.186413009,0.0309956201,0.132418063,0.427435546,0.481499013
28,0.248423576,0.0851885583,0.627290448,0.629944352,0.64556729,0.814212729,0.645007335,0.688020018,0.967304601,0.445352187,0.512820406,0.413756685,0.428588736,0.499318281,0.466760435,0.456961705,0.237570953,0.352280548,0.449639061,0.362674757,0.538660525,0.069216814,0.30121197,0.331611077,0.263006641,0.250212435,-0.0281786984,-0.0240983875,0.278053223,0.166497189,0.342596886,0.23928273,0.346830166
29,0.0381294452,-0.0378765226,0.754853685,0.61760388,0.816403083,0.778383327,0.785166494,0.751839628,0.51003921,0.601846798,0.507387229,0.480554459,0.345726378,0.40582005,0.116207838,0.222596672,0.257122313,0.217921169,0.352699295,0.281887286,0.230175269,0.0888393475,0.191981129,0.202305902,0.430641136,0.083923991,0.0193347919,0.16286422,0.0544042642,0.0145248823,0.569825451,0.167732507,0.116675539
30,0.242125394,0.544232898,0.778020365,0.87320601,0.886907471,1.01612745,0.845308205,0.945886126,0.915005573,1.06290107,0.680675362,0.597008361,0.759443821,0.375424349,0.341722251,0.498593055,0.428554104,0.242012295,0.18688375,0.351658895,0.360914193,0.530548509,-0.00413424554,0.40351021,0.191034067,0.301631865,0.112154782,0.178297487,0.235221003,0.193028816,0.38740639,0.42217414,0.342896874
31,0.250880668,0.667231275,0.876898565,0.889776965,1.08371062,1.17365191,1.1453326,1.05230233,1.00908548,1.18733404,1.07238576,0.949125387,0.79532121,0.79758753,0.708302632,0.332207673,0.392548582,0.426122306,0.429607927,0.281776181,0.482230486,0.0369251575,0.096942457,0.390419363,0.257338497,0.382088236,0.206791675,0.275962729,0.215470018,-0.0594079623,0.142181185,0.0856482937,0.407570173
32,0.365691239,0.660197891,0.56306253,0.822325377,1.06272147,1.18951658,1.3275223,1.31380718,1.38260923,1.29634818,1.40865904,1.07075286,0.826233657,0.868097834,0.5420791,0.41594319,0.373269955,0.563091123,0.0376197052,0.327996663,0.336978774,0.307829394,0.118594751,0.102741649,0.310203953,0.337191788,0.0205358077,0.131204973,0.165192352,0.223100539,0.0435850739,0.338575759,0.352681724
33,0.444987155,0.635191749,0.739285608,1.15721233,1.2662649,1.33821674,1.4376308,1.62910431,1.37079954,1.59631617,1.40401814,1.29020263,0.964244944,1.08162211,0.605928673,0.483700705,0.621525652,0.389009466,0.466763312,0.0284969247,0.491715885,0.0741615369,0.545198328,0.180869806,0.20864664,0.04035225,0.123719356,0.292427999,0.033776999,0.265851952,0.232748196,0.289370539,0.488071633
34,0.515778416,0.663670625,1.09475755,1.2396084,1.58595191,1.76605544,1.87750345,1.92126151,2.04961091,1.61086557,1.6168935,1.49664518,1.27898302,0.984273351,0.910636545,0.908236443,0.72128245,0.651985335,0.374592055,0.758974468,0.276152618,0.341877319,0.282855841,0.328834185,-0.125051832,0.199342502,0.2939005,0.123370296,0.206555403,0.0581664067,0.32561365,0.309191893,0.177794887
35,0.398672568,0.670916309,0.88526346,1.12547586,1.39264788,1.69508278,2.08234103,2.15274392,1.87935085,1.83751979,1.77847588,1.56645885,1.40087931,1.16070267,0.875996266,0.851298477,0.776148947,0.450933699,0.747930972,0.458381439,0.336126322,0.0951773749,0.278485462,-0.022244497,0.224148249,-0.0279953489,-0.118145254,-0.165154427,0.185462726,0.175028651,0.136426725,0.235749351,0.356594035
36,0.349515083,0.553676584,1.07234997,1.41970714,1.39548265,1.77148252,2.08941272,2.08934446,2.32251137,2.22990142,1.88354221,1.97528717,1.38266071,1.5853126,1.31699197,0.91113835,0.831417634,0.720255634,0.481839584,0.413419206,0.567470804,0.295757904,0.188613293,0.272049846,0.325084637,0.241716558,-0.101841549,0.310284148,0.111557522,0.0338935225,-0.052402474,0.201574199,0.431594815
37,0.232138226,0.630622445,0.828433916,1.28674815,1.51468149,1.82008937,2.21293963,2.3470826,2.20627747,2.43370629,2.17229236,2.15130722,1.94325052,1.74085718,1.45614644,1.13876429,0.865810474,0.510140614,0.564399607,0.417001702,0.463313086,0.353007165,0.0805287843,0.23530572,0.184413211,-0.0935119033,0.0696690712,0.310361541,0.225107559,0.186191647,0.0798142586,0.283871317,0.0859830062
38,0.265400444,0.514773082,0.921828399,1.21203078,1.57710341,1.82533095,2.36505946,2.24660019,2.44316012,2.14767614,2.2448529,2.06774146,2.29794302,1.6819741,1.44096694,1.19472409,1.09214028,0.894342094,0.569921367,0.675928967,0.369904245,0.526300259,0.0934076739,0.125903634,0.239356327,0.0485871687,0.147443455,0.133013445,0.201960491,0.0295606139,-0.0367720157,0.135974603,0.245042059
39,0.286676233,0.729748213,0.776615373,1.12861069,1.39717705,1.49651247,2.01354767,2.33214329,2.21556267,2.42026138,2.35728515,2.09636605,2.29848976,2.06053958,1.50188099,1.27525214,1.3500916,0.891144175,0.508619234,0.680802294,0.40755788,0.496612232,0.220550753,0.20254097,0.10818732,0.177193126,-0.167054499,0.152634562,0.203960536,-0.0335398074,0.0969161022,0.352141647,0.458040548
40,0.168971582,0.548764873,0.7750913,0.882779305,1.43685259,1.59871704,1.77158183,1.92557922,2.29189162,2.50160967,2.46507166,2.39947025,2.36610128,2.18194919,1.85299647,1.66690268,1.2636782,1.01262568,0.781915064,0.655429395,0.553352617,0.409095929,0.298716391,0.161922377,0.312116361,-0.141770996,0.292388953,0.114112587,-0.134801505,0.144356537,0.133518273,0.221879519,0.38804798
41,0.0298599351,0.612249132,0.357750932,0.735961339,1.36829717,1.48072967,1.66388572,1.95654413,2.10636505,2.35583698,2.63531626,2.26271325,2.01053055,2.11194106,1.56102752,1.67093572,1.26461198,0.824552328,0.759859815,0.848272514,0.631138925,0.430984105,0.310861872,0.136182488,0.0954670025,0.0126433932,0.142360963,0.124576864,0.257251642,0.317182256,0.143424558,0.0881664097,0.292114918
42,0.0459406184,0.315916532,0.569249774,0.856093764,0.933118268,1.43639733,1.74754592,1.8133324,2.00314445,2.43433926,2.10899604,2.29509691,2.04371866,2.20360932,1.94010502,1.56421137,1.2368016,1.01235335,0.668098097,0.45185164,0.272682875,0.199541081,0.259037196,0.179960387,0.0814687,0.152860506,-0.107368709,-0.398931509,0.0677293031,0.113928078,0.0203665062,0.0457502405,0.22903347
43,0.246545176,0.0317471949,0.424576865,0.477880754,0.837302905,0.955105971,1.53954319,1.58993312,1.77051404,2.09039515,2.08554733,2.07666488,1.78122246,1.92679375,1.93489064,1.51785539,1.15353945,1.33968759,0.727258662,0.37751318,0.326100786,0.486644298,0.228940942,0.187666809,0.166198646,0.0582871427,0.0365968247,0.06716554,0.0209028283,0.0953030792,0.120796316,-0.0715737121,-0.0576992742
44,-0.100623473,0.242937753,0.178224598,0.407752146,0.610028822,1.07047601,1.18964151,1.26831087,1.58926621,1.82175887,1.71577649,1.74508118,1.61069269,1.53594649,1.89436934,1.19891118,1.34413426,1.04227981,0.869020968,0.62834528,0.392218005,0.296316905,0.24847564,0.200690659,0.0838953413,0.156270317,0.14976926,-0.150076252,0.130514398,0.138480402,0.113758587,0.0566570846,0.132843847
45,0.191019478,0.284229498,-0.0338051503,0.44665527,0.491206981,1.02497959,0.852197038,1.13387573,1.27668365,1.68908111,1.50681703,1.59446916,1.58247348,1.66989203,1.48050101,1.27396762,1.17125556,0.849841854,0.879740504,0.420064738,0.288698825,0.447618448,0.208721832,0.369131675,0.256504479,0.114909454,0.290862587,-0.115801531,0.00623302656,-0.00899273962,-0.106332573,0.111439659,0.311885186
46,0.249453653,0.139723134,0.141468072,0.171043944,0.429952464,0.455706278,0.975468067,0.848627713,1.13563835,1.35222465,1.64567731,1.71377346,1.68041883,1.22592345,1.55375136,0.89195245,1.04343071,0.894060122,0.665866991,0.463481378,0.37153759,0.459033458,0.267700809,0.193628298,-0.0234460279,0.278768609,0.167783531,0.234944774,-0.00819111743,0.0869606109,0.159779356,0.0213338924,0.0267526786
47,-0.0862298237,-0.02334789,-0.181959014,0.110043337,0.309407246,0.375872141,0.570373434,0.944538643,1.01013461,1.18252758,1.08004952,1.04864135,1.18126235,1.03822786,1.38345824,0.772347122,0.547908066,0.76362166,0.496514384,0.436632749,-0.0268221821,0.263916919,0.198108983,0.00634855592,0.325814281,0.371931063,-0.177119532,0.00909773046,-0.0784274477,-0.0185438661,-0.163964939,-0.144226853,-0.0474804562
48,0.330363833,-0.0775967263,0.111144533,0.124621008,0.140609667,0.145002728,0.359918715,0.498337452,0.695848739,1.01267549,0.918385204,0.831260861,1.02957655,0.900303412,0.61071432,0.644604054,0.863907445,0.384364537,0.535568944,0.596045265,0.438074103,0.214315373,0.158351087,0.164214083,0.189984114,-0.020488676,-0.185990262,-0.332549422,-0.153026834,-0.0784454635,-0.426769931,-0.143998938,-0.265549147
49,0.230333815,-0.0723592477,-0.0650893288,0.182274507,-0.0461197138,0.0560203238,0.206976797,0.387716456,0.574628097,0.673394645,0.594658838,0.730941577,0.542086319,0.696524895,0.535353845,0.470561347,0.438970484,0.536685853,0.0963871973,0.278226099,0.131303755,-0.0598966299,0.171996818,0.173090058,0.086051499,-0.0707097091,0.0777140272,0.0541070213,-0.156931141,0.0881582687,0.000764759348,-0.105377046,-0.145365234
50,0.409100723,-0.126770366,0.201935719,0.00825966554,0.181159258,-0.193981493,0.277257724,0.467779671,0.241302316,0.392241527,0.575261726,0.617506349,0.487097974,0.544792223,0.281552155,0.641551047,0.404242277,0.319496562,0.415803345,0.164624591,-0.284911983,-0.0905553099,0.0599833193,0.259263416,0.0969650947,-0.09730628,-0.0789906608,-0.26977112,-0.0111241049,-0.266754916,-0.229617814,-0.304558629,-0.31028652
51,0.160660602,-0.141301231,0.317699975,0.221664792,0.0202072274,0.223501353,-0.0482883575,0.175101328,0.282020092,0.364615216,0.193425648,0.242991034,0.344607687,0.3511111,0.0606563321,0.501708803,0.161706587,0.248593563,0.251403084,-0.0778940611,0.0351342985,0.093959196,-0.247884602,0.0279597394,-0.231112756,-0.0636469436,-0.239849005,0.0200947399,-0.21519215,-0.124352843,-0.0466556877,0.145442952,-0.218481174
52,0.00454675716,0.215787157,0.266955957,0.201306957,0.33998234,-0.217931686,0.109326302,0.243759244,0.229921113,0.0533821442,0.204785151,0.32194447,0.294323393,0.516614943,0.117315219,0.191695553,0.112207645,0.106732303,0.102865658,-0.022009492,-0.0932844334,-0.130563723,-0.0187352252,-0.188967611,-0.308617515,-0.0931133008,0.0266402829,-0.0377303444,-0.598184244,0.0459294136,-0.302157418,-0.397683278,-0.265515865
53,0.1646594,-0.0847310036,0.236244445,0.224843637,-0.0416900906,0.10990321,-0.0862099165,0.249637682,-0.0153915287,0.225237184,0.130450668,-0.00583944018,0.324647072,0.167482634,0.085738218,0.170163871,0.106175042,-0.0217815783,-0.0852383259,-0.175573044,0.212674695,-0.119232491,-0.113444073,-0.19637995,-0.168182891,-0.0480626231,0.0606410005,0.209134748,-0.248531706,-0.131185539,-0.254755635,-0.0791291632,-0.181305933
54,0.509059081,0.217906155,0.292151209,0.29291576,-0.0578351411,-0.00321558105,-0.0124572634,0.163911704,0.00574229989,0.00431688586,0.0223015103,0.0726089369,0.0987356283,-0.0123197852,0.125874678,-0.112302564,0.0743453187,-0.148500114,-0.00434560231,-0.115921636,-0.223887107,-0.161550548,0.0442404353,0.00978132822,-0.28201546,-0.152849908,0.170582059,-0.127278611,-0.197851558,-0.310564439,-0.212280795,0.00480782876,-0.47883972
55,0.222106586,0.512248253,0.179602302,0.102734263,-0.257215808,0.28558571,-0.166775813,0.153217543,0.111890243,0.114822032,-0.0768759846,-0.0139499658,0.158951614,0.196549519,-0.121267372,-0.156920496,-0.154723427,-0.189995343,-0.176776254,-0.280061035,-0.178372565,-0.163889074,-0.260875447,-0.229920794,-0.094877845,-0.106806555,-0.0922323553,-0.0690010522,-0.135354439,-0.0420375617,-0.210646896,-0.162830923,-0.340337984
56,0.243794533,0.225235255,-0.0358968517,0.31122831,-0.215745727,0.178479973,0.218188366,-0.116226803,0.162783105,-0.189271017,0.0258473588,-0.0973742313,0.142779756,-0.0854128848,-0.222640855,-0.100501014,-0.232081612,-0.251131182,-0.344115769,-0.460737341,-0.272032356,-0.332521083,0.0134684725,-0.348055236,-0.100805649,-0.208430795,-0.314008642,-0.231634193,-0.374605003,-0.228699802,-0.320737898,-0.165834184,-0.260902612
57,0.232210107,0.397828588,0.288308094,0.0997729849,0.185216002,-0.00523775355,-0.0651899175,-0.026446346,-0.111576969,0.125798916,-0.0572020008,0.00376415234,-0.11398237,0.0800764217,-0.105473821,0.0955183393,-0.151478655,-0.401321045,-0.256400473,-0.302777617,-0.403797001,-0.265998129,-0.337324186,-0.302301687,-0.058603607,-0.316681042,-0.0705512504,-0.19826702,-0.348438908,-0.218436565,-0.235324212,-0.329237448,-0.364913351
58,0.499929798,0.32825309,0.23533,0.382854343,0.0954656159,0.0375304637,-0.143795527,-0.0209153794,-0.0610044748,0.114353229,-0.160608897,-0.147724268,-0.201488374,-0.0678913529,-0.141183896,-0.25235877,-0.288411008,-0.500114879,-0.365710859,-0.36634841,-0.523269921,-0.339539481,-0.290921662,-0.339983372,-0.327800303,-0.333429734,-0.301172624,-0.298828831,-0.509922504,-0.0501443499,-0.198944275,-0.530375166,-0.0554929208
59,0.208155585,0.472705521,0.124873837,0.334966983,0.0304866267,0.164655538,0.120755814,0.156036734,0.155536905,0.00359731605,-0.140134215,0.0121192419,0.117562147,-0.205416823,-0.20884789,-0.311635362,-0.153881144,-0.279766611,-0.361055943,-0.153027698,-0.496094924,-0.427527393,-0.195148216,-0.302111411,-0.273662687,-0.124560335,-0.396098855,-0.164994075,-0.148433517,-0.221729646,-0.39452499,-0.383953781,-0.486369996
60,0.564411753,0.556062894,0.457965806,0.209532494,0.0931198319,0.114366995,0.0675037522,-0.122921903,-0.191590734,-0.437352278,-0.249143085,-0.0512180214,-0.104859423,-0.227796583,-0.10312841,-0.0116689141,-0.366976073,-0.12991731,-0.51338484,-0.358431959,-0.397106039,-0.51388909,-0.479710321,-0.342235776,-0.5714202,-0.346518725,-0.415876486,-0.151036355,-0.235501319,-0.192611386,-0.434550539,-0.486660732,-0.356466977
61,0.468492781,0.639986844,0.175885033,0.305651666,-3.87654104e-05,0.0184138499,0.220552949,-0.0876688346,0.0788494245,-0.0496593406,0.0235677375,0.203299524,-0.277276695,-0.0778353329,-0.0836579145,-0.118506719,-0.218320794,-0.57094495,-0.269976461,-0.318839759,-0.485083566,-0.417342397,-0.472629161,-0.264235814,-0.297552819,-0.237248656,-0.308637476,-0.155222272,-0.342926057,-0.22899446,-0.187874946,-0.134840767,-0.42079164
62,0.35063752,0.17839002,0.405578672,0.314149131,0.352926959,0.394733784,0.459329475,-0.0670890093,0.144908797,-0.229726694,0.132707123,0.0581254308,-0.126654353,-0.187189662,0.0431763743,0.120381625,-0.453448868,-0.439846,-0.259492531,-0.373194298,-0.389223798,-0.60403265,-0.403596663,-0.560147926,-0.564787184,-0.516227457,-0.290462097,-0.442718833,-0.26190625,-0.0203592837,-0.378737553,-0.594228436,-0.594474687
63,0.605167089,0.700219434,0.243692324,0.265194011,0.379544989,0.142803274,0.122751651,-0.0150922398,-0.0592688022,0.0458208176,0.0984942969,-0.101977209,-0.0641190719,-0.202814798,-0.143440625,-0.175156176,-0.206604035,-0.403017912,-0.554790519,-0.579335658,-0.517739054,-0.46794776,-0.494518028,-0.479472349,-0.153601029,-0.453980594,-0.260431322,-0.351860922,-0.347479198,-0.386930034,-0.453402807,-0.58597857,-0.419667574
64,0.422460104,0.33446574,0.210467667,0.139451411,0.300568162,0.413789613,-0.0472826275,0.0642021858,0.168094051,0.0215891781,-0.0227883092,0.267025413,-0.197038363,-0.316202793,-0.330542615,-0.273739475,-0.380466908,-0.347975788,-0.515553745,-0.175929428,-0.525515081,-0.784031421,-0.707551099,-0.603406779,-0.245169415,-0.466577941,-0.682372577,-0.45920219,-0.41504519,-0.0771203498,-0.462275663,-0.435449855,-0.519365526
65,0.575987372,0.46909116,0.250781279,0.248172597,0.336203399,0.101780698,-0.0112597055,-0.170757303,-0.135910364,-0.0257800718,-0.231828004,-0.122795361,-0.239917283,-0.363204051,-0.268805312,-0.183062254,-0.269902776,-0.411698219,-0.697766479,-0.463875224,-0.603799216,-0.441809385,-0.454870146,-0.763211811,-0.444224823,-0.393978024,-0.338710871,-0.39682427,-0.393003558,-0.214166875,-0.410378572,-0.520461768,-0.345752787
66,0.297121064,0.531390264,0.363812503,0.0950643649,0.0254289508,0.177909642,0.164140785,-0.18490272,-0.238493486,-0.17056316,-0.269468098,-0.376707542,-0.670978052,-0.426033511,-0.389045491,-0.522170931,-0.610745269,-0.499538737,-0.30393067,-0.705845603,-0.713209418,-0.621228388,-0.733167667,-0.588190489,-0.48526029,-0.567430043,-0.384471684,-0.550436709,-0.383185967,-0.280727035,-0.663668835,-0.483273177,-0.582353605
67,0.515493574,0.313503528,0.260846861,0.381886129,0.148753502,0.190664002,-0.00829207725,-0.273868104,-0.236007584,-0.152174718,-0.191256089,-0.460346128,-0.279398032,-0.552440122,-0.506486494,-0.434956229,-0.644962692,-0.52763167,-0.628769177,-0.393931237,-0.915649601,-0.873739826,-0.590584234,-0.589233138,-0.715275186,-0.559408196,-0.299169351,-0.296979115,-0.740675157,-0.687305316,-0.546750495,-0.25810599,-0.397622849
68,0.435961612,0.373433004,0.326010932,0.243989887,0.0506211428,0.0287710071,-0.0428272227,-0.0561582893,-0.466081094,-0.454701147,-0.408736556,-0.766748702,-0.386455333,-0.550729835,-0.584014874,-0.423238623,-0.864669499,-0.637546018,-0.840810674,-0.829413361,-0.63588007,-0.869610372,-0.675732619,-0.701119452,-0.511494976,-0.801944381,-0.617569765,-0.671224679,-0.368258268,-0.614186296,-0.39674305,-0.619885533,-0.559675017
69,0.36112226,0.433013411,0.0940608513,-0.0120732546,0.181050909,-0.143514586,-0.279892121,-0.336701,-0.256404895,-0.641909425,-0.526495547,-0.702289831,-0.493632562,-0.702260179,-0.602295033,-0.87414633,-0.495956845,-0.805292149,-0.793136539,-0.697800519,-0.878440617,-0.970666094,-0.769475334,-0.675430241,-0.752893605,-0.625491413,-0.316423063,-0.684682488,-0.525598278,-0.37846617,-0.587989869,-0.279893932,-0.486196079
70,0.299914321,0.469740571,0.200207155,0.107571493,0.11062156,-0.0418169883,-0.396576415,-0.449494293,-0.512932322,-0.559855103,-0.642076931,-0.602791398,-0.705219462,-0.851123623,-0.961009932,-0.705699791,-0.867747363,-0.851072946,-0.929317853,-1.0069448,-0.904596953,-0.890571216,-1.01204281,-0.648454881,-0.738706065,-0.763818874,-0.368841911,-0.252624436,-0.604794341,-0.437322094,-0.634148621,-0.52054671,-0.615922322
71,0.146815478,-0.0499040717,0.189978046,0.050729217,0.162104332,-0.186484244,-0.393417988,-0.497038062,-0.927151777,-0.577511143,-0.677368126,-1.1158743,-0.887668243,-0.794388769,-1.17737503,-1.0841143,-1.10565117,-0.971596666,-0.824268805,-0.818318363,-1.06243586,-0.94515703,-0.9455215,-1.0782388,-0.595739478,-0.822872596,-0.553453887,-0.728209737,-0.316448095,-0.419923393,-0.440874946,-0.462159151,-0.346575296
72,0.172497225,0.087971637,0.106375689,-0.380407539,-0.342480942,-0.324137177,-0.447240863,-0.521726192,-0.746175147,-1.03142855,-0.878981972,-1.22133277,-1.2484991,-1.15928255,-1.14062143,-1.01088083,-1.26279322,-1.14112895,-0.803144764,-0.949379093,-1.20250515,-1.14708663,-0.903176446,-0.776285476,-1.24848236,-0.763153543,-0.550807735,-0.482682438,-0.589164565,-0.342849974,-0.633207968,-0.39259901,-0.528703731
73,0.0335970652,0.0616921391,-0.0698487976,-0.159839244,-0.440702916,-0.24828061,-0.691215132,-0.609855218,-0.763351899,-0.997985313,-1.31084846,-1.20761735,-1.16974723,-1.31794563,-0.9330331,-1.30248875,-1.42300373,-1.17041841,-1.22142875,-1.26627044,-0.817286127,-1.00024103,-0.951517914,-1.20864104,-0.85710076,-0.781695386,-0.858956102,-0.38331621,-0.384840688,-0.372995573,-0.631671429,-0.40815545,-0.437592652
74,-0.0738215706,-0.0775661277,-0.426006591,-0.317773676,-0.329876159,-0.360817801,-0.767736318,-0.693282745,-1.3059468,-1.22408023,-1.40456123,-1.10209255,-1.44094031,-1.58783467,-1.50646465,-1.30939636,-1.31159416,-1.17035685,-1.53472688,-0.830423339,-1.08168345,-1.10519061,-1.15094449,-0.713125667,-0.846959406,-1.0382162,-0.59695516,-0.768612053,-0.849678134,-0.333455664,-0.670251274,-0.290716648,-0.160078547
75,-0.225963526,-0.292353662,-0.228307244,-0.189503857,-0.556568758,-0.493507475,-0.913755695,-1.01779784,-1.29675771,-1.08899961,-1.57200499,-1.67286554,-1.51819728,-1.59501977,-1.66441317,-1.36652738,-1.33045808,-1.46710636,-1.48980278,-1.22471129,-1.28394123,-1.10613756,-1.22732114,-0.860068962,-0.594749995,-0.918846557,-0.670588789,-0.376430267,-0.391487065,-0.278489512,-0.560657311,-0.268581972,-0.285172068
76,-0.052967839,-0.234670861,-0.46461323,-0.362529237,-0.586891212,-1.04012414,-1.011116,-0.914110012,-1.18531195,-1.61404946,-1.4996146,-1.54984238,-1.73514684,-1.95413994,-1.58515396,-1.75315717,-1.37600447,-1.31029826,-1.37791823,-1.49095715,-1.29914623,-1.58302499,-1.02460511,-0.894417842,-1.10918227,-0.607210166,-0.682768652,-0.536373849,-0.709460313,-0.523726686,-0.432841377,-0.250258849,-0.160782597
77,-0.241657214,-0.423254761,-0.533233169,-0.51635498,-0.786877187,-1.23930346,-1.2503119,-1.37136851,-1.45402433,-1.57107361,-1.45758947,-1.58755887,-1.44370312,-1.83118757,-1.67495186,-1.83336672,-1.665898,-1.30393912,-1.30448993,-1.47251397,-1.09391641,-0.897471527,-1.11977675,-0.88985541,-1.04473252,-0.625084356,-0.705478564,-0.335714269,-0.597006147,-0.616463608,-0.152277374,-0.503556533,-0.202936771
78,-0.45658534,-0.555115794,-0.63197817,-0.810471778,-0.873459884,-1.185087,-1.27794118,-1.36599306,-1.44347978,-1.68144989,-1.60489738,-1.8865366,-1.7388678,-1.90402978,-2.02249811,-1.91400293,-1.6783621,-1.85904273,-1.32510399,-1.26554723,-1.12979985,-1.03034941,-1.05784709,-1.10781273,-0.541980098,-0.666060492,-0.558348445,-0.347791276,-0.319228335,-0.402212297,-0.121268943,-0.0604546525,-0.208865672
79,-0.706049625,-0.685101355,-0.690069166,-1.06451648,-1.28667724,-1.13931306,-1.3897713,-1.30495399,-1.55840356,-2.07345187,-1.88459729,-1.89267543,-1.67161678,-2.04132235,-1.82069509,-1.66659982,-1.66374718,-1.53846297,-1.49063538,-1.49741701,-1.03213233,-1.20176527,-0.989847294,-0.859951711,-0.655129361,-0.9627553,-0.610331838,-0.291268636,-0.435793632,-0.507454277,-0.111484866,-0.28666639,-0.0682316835
80,-1.00040817,-0.84880518,-0.789108196,-1.088093,-1.1898513,-1.28412747,-1.44699928,-1.58154729,-1.765751,-1.67938049,-1.91074659,-1.80660268,-2.13638229,-1.80866221,-1.96284095,-1.71202803,-1.62591672,-1.52377556,-1.43639037,-1.31537777,-1.12019257,-0.992951541,-0.900643866,-0.956013578,-0.490029976,-0.572061061,-0.490303359,-0.521794537,-0.421696534,-0.111045685,-0.0407833202,-0.19187613,-0.239410926
81,-0.809758646,-0.985858209,-1.01595428,-1.19669531,-1.22137394,-1.35680084,-1.26896272,-1.83499082,-1.67146441,-2.01428047,-2.05165843,-2.00632294,-1.9325256,-2.01179287,-1.99957965,-1.70142369,-1.54498633,-1.78976854,-1.28918913,-1.11742047,-1.1372213,-0.853610467,-1.03224575,-1.04860853,-0.663597476,-0.82094337,-0.709473382,-0.220551712,0.0570051562,-0.139921667,-0.347370274,0.147473414,-0.157418509
82,-0.749316018,-0.826750369,-1.14685361,-1.16614191,-1.3236382,-1.29909699,-1.32947409,-1.68053563,-1.87950151,-2.18895932,-2.04222561,-2.11707873,-2.34869965,-1.97191221,-2.05233912,-1.60724532,-1.38885585,-1.2467856,-1.33801597,-1.23743332,-0.967384093,-0.823648105,-1.06547508,-0.533695674,-0.816825293,-0.793169548,-0.325899064,-0.175181664,-0.144943988,-0.212707733,-0.102339328,-0.177260904,0.0470878255
83,-1.13581584,-0.946527462,-1.23324233,-1.08866311,-1.21634573,-1.61832414,-1.37461265,-1.58518512,-1.78940839,-1.77440409,-1.90581469,-2.05174811,-1.92745271,-1.8546322,-1.86022112,-1.68747935,-1.56661582,-1.63517237,-1.26992445,-0.914642701,-0.792360152,-0.943073511,-0.60659299,-0.737109554,-0.340706947,-0.222663962,-0.254541615,-0.399950363,-0.0625514459,-0.220719343,-0.219339782,-0.0841735214,-0.0391485977
84,-0.973901012,-1.1194327,-1.07980218,-1.36773522,-1.28723208,-1.56936586,-1.92355829,-1.82613594,-1.85190988,-1.87493194,-1.94776696,-2.03070351,-1.95082823,-1.89719828,-1.70734065,-1.78492653,-1.38731658,-1.06984689,-0.997256359,-1.1060044,-0.529259483,-0.716876864,-0.623967847,-0.557249086,-0.666838392,-0.469859395,-0.418521733,-0.125754639,-0.255553323,-0.0531850917,0.101459084,-0.0215995625,0.113753938
85,-1.0283139,-1.17217939,-1.10160593,-1.24489435,-1.40043175,-1.39039416,-1.45544235,-1.94626428,-1.83203975,-1.73570995,-1.79664014,-1.88818695,-1.79138499,-1.84174165,-1.96558395,-1.45676208,-1.48219593,-1.05857489,-1.33719326,-0.957065899,-0.774550609,-0.780640333,-0.833468459,-0.285807093,-0.316499867,-0.237643239,-0.306187877,-0.197891961,-0.0692389295,-0.170071662,-0.0289907727,0.119388336,0.102384632
86,-1.22908765,-1.21939471,-1.33287844,-1.50942955,-1.27219017,-1.74118173,-1.6569799,-1.65676724,-1.75783175,-1.72950998,-1.86321357,-1.786601,-1.84827368,-1.67526148,-1.58716466,-1.29574267,-1.21030379,-1.22265743,-0.978138694,-0.994365483,-0.415392881,-0.512177945,-0.319566273,-0.449211066,-0.304742126,-0.278392607,-0.217478003,-0.0320176701,-0.134995023,0.140283665,0.214899043,0.21834821,0.173616493
87,-1.47017907,-1.13801554,-1.11854312,-1.31579139,-1.40143558,-1.61194003,-1.56189389,-1.47932077,-1.57827033,-1.71599332,-1.5847308,-1.69517231,-1.73866544,-1.59875232,-1.30613921,-1.45886423,-1.1000203,-1.10084177,-0.831457913,-0.747052757,-0.712213054,-0.287102355,-0.452895141,-0.285528778,-0.156781651,-0.178368022,0.0331527788,-0.179400811,0.0651346301,0.0900095353,-0.0534666715,0.107221764,0.315458483
88,-1.21743609,-1.37909545,-1.30786336,-1.49230146,-1.29913562,-1.44455122,-1.51217572,-1.44118723,-1.73954979,-1.40850858,-1.43734374,-1.52241389,-1.39941811,-1.5483318,-1.39135769,-1.25756234,-1.08008358,-1.08827016,-0.615904155,-0.41018807,-0.358258897,-0.30580492,-0.327947868,0.139605445,0.150320243,-0.318913735,0.0622087395,-0.146036692,0.185661099,0.0993437767,-0.0984257451,0.11926704,0.0332360313
89,-1.01028568,-1.20015117,-1.24518229,-1.38110369,-1.23001196,-1.22323131,-1.40052364,-1.53306425,-1.515419,-1.47004566,-1.37853002,-1.59795479,-1.24874339,-1.11355715,-1.14510638,-1.0730395,-0.802188403,-0.815781671,-0.510894696,-0.506036449,-0.549499298,-0.138833087,-0.355009746,-0.218700691,-0.161340873,-0.0403164594,-0.0817483986,0.0420582565,-0.0633079851,0.0207016999,0.0201348176,0.240163383,0.245349801
90,-1.14826487,-1.14509809,-1.03514558,-1.380952,-1.15412931,-1.21578947,-1.33651994,-1.13711268,-1.29807078,-1.40128413,-1.20820776,-1.26330315,-1.01474883,-1.21846229,-0.881826703,-1.08220982,-0.373271535,-0.883623061,-0.3211689,-0.17192301,-0.429311602,-0.145581784,0.0748385065,-0.187797516,-0.141328281,0.0925828579,-0.189122941,0.228228733,-0.171783066,-0.165983044,-0.0420137744,0.34058956,0.442910253
91,-1.31697048,-0.853989019,-1.06945564,-1.02099687,-1.04470977,-0.960845652,-1.0395375,-1.15570761,-1.07864818,-1.03949589,-0.900588897,-1.16685803,-1.05932031,-0.90293972,-0.985682305,-0.634457717,-0.6681287,-0.407390592,-0.308596654,-0.225426394,-0.183304083,-0.0165249996,-0.10884506,-0.0701219075,0.0399258365,-0.184771638,0.0538537932,0.0216200038,0.188833545,0.175799192,0.0537372912,0.153166153,0.164917259
92,-1.16013618,-0.946999812,-1.15903321,-1.24652431,-0.955676258,-1.0969268,-1.04786332,-1.09425486,-0.934728586,-1.13583039,-1.07105603,-0.944054111,-0.960058818,-0.970519921,-0.859711474,-0.685602755,-0.500954484,-0.427848346,-0.181470373,-0.229586877,-0.208598904,-0.169455895,-0.0355538628,0.237316364,0.381639389,0.322288006,0.0513682417,0.0393181832,0.185683919,0.137235408,0.295249102,0.511979074,0.332728529
93,-1.01039515,-1.23323928,-0.941409117,-1.04872734,-0.919882099,-1.33015444,-0.912564792,-1.06461249,-0.996358803,-1.02284344,-1.0708239,-0.964524224,-0.832007189,-1.03236952,-0.612481136,-0.565938232,-0.597530894,-0.445630975,-0.221819982,-0.0927967678,-0.0876071769,-0.0820134333,0.0129437748,0.00990226301,-0.115639706,0.106461492,-0.102932257,0.417442172,0.0392906217,0.0855942419,0.04412077,0.414961919,0.374944476
94,-0.752532291,-0.911565194,-0.692485484,-1.2745738,-1.02907245,-0.96830159,-0.868236009,-0.960084447,-0.97612638,-0.756041201,-0.718587121,-0.658044273,-0.711843242,-0.737793758,-0.592879777,-0.541186456,-0.322688354,-0.384597569,-0.300728892,-0.140355179,-0.0159626701,-0.0785855443,0.209644142,-0.311840455,0.173357296,-0.0208864997,0.18569462,0.12762037,0.184599116,0.177823543,0.0894010712,-0.057725531,0.271052538
95,-1.05896301,-0.937918704,-0.949391487,-0.735795018,-0.500086574,-0.732490351,-0.766998864,-0.757569584,-0.600907588,-0.673288602,-0.649600545,-0.546991098,-0.653378189,-0.535599937,-0.314244507,-0.284935403,-0.661130061,-0.256292194,-0.650549261,-0.23454537,-0.34412478,0.123279862,-0.19813767,-0.0195018039,-0.123487255,0.0424675786,0.294186736,-0.0414767918,-0.161009881,0.23137754,0.257389689,0.231145891,0.390856947
96,-0.800630179,-0.635654397,-0.941253368,-0.947415937,-0.507944031,-0.849824988,-0.656588604,-0.617001761,-0.675550466,-0.520371633,-0.651648441,-0.775134125,-0.596286287,-0.418280868,-0.487779953,-0.266893389,-0.285380782,-0.582432321,-0.029439839,-0.199948453,-0.0531531978,-0.0732197624,0.0890623289,0.0536708244,-0.0543047923,0.475195077,-0.0575711818,0.233312878,-0.0615726123,0.263163636,0.211088474,0.311979707,0.18800662
97,-0.576138063,-0.955996989,-1.01447304,-0.787610258,-0.699387113,-0.82666239,-0.476434957,-0.744148684,-0.526396451,-0.677250159,-0.287099261,-0.444624314,-0.297679347,-0.235535001,-0.433998635,-0.325708777,-0.513046979,-0.365743242,-0.360571974,-0.190930855,0.0252785321,-0.0372538002,-0.0327596282,0.120578178,0.208647829,0.189551798,-0.0492344745,-0.00314672086,0.163224549,0.135883359,0.475362171,0.0990558712,0.245190132
98,-0.697272295,-0.852500169,-0.653475282,-0.836942564,-0.619203463,-0.53363338,-0.37034694,-0.438726549,-0.816511183,-0.761154117,-0.250992973,-0.227375957,-0.567737368,-0.349059298,-0.266378011,-0.255843176,-0.404064438,-0.189882768,-0.203130121,-0.383617053,0.0679492641,-0.192799939,-0.0207001736,0.0287388864,-0.22662703,0.333799198,0.120575433,0.138214217,0.0184706526,0.215363856,0.117044483,0.322924668,0.235343401
99,-0.458090728,-0.521836939,-0.445017348,-0.853430922,-0.630264236,-0.37063466,-0.35141594,-0.725731797,-0.444743026,-0.621404625,-0.33738694,-0.228149141,-0.441488606,-0.593889395,-0.338390866,-0.376195823,-0.354237359,-0.298359164,-0.156278994,-0.31096394,-0.31369176,0.177040732,0.0200245318,-0.123432711,0.0173263211,0.111962557,-0.0217992936,0.168082109,0.127664351,0.240415731,-0.063369102,-0.157962939,0.190884109
100,-0.742453438,-0.840591442,-0.585169756,-0.533536128,-0.611584221,-0.640054616,-0.6374076,-0.348389961,-0.239383693,-0.143883645,0.0348386409,-0.468063931,-0.322260983,-0.504045247,-0.311255682,-0.493884666,-0.357001212,-0.361700719,-0.332258312,-0.065277558,-0.168199607,-0.132369916,0.0440649649,0.107064362,0.00948462622,-0.211181006,-0.0936882535,0.185272885,0.0785826982,-0.251292433,-0.0285990364,0.354771388,0.150293003
101,-0.306909483,-0.645822954,-0.478956274,-0.487658367,-0.378408015,-0.564195394,-0.322045556,-0.550845593,-0.402076078,-0.265395854,-0.0675826554,-0.217603532,-0.460398131,-0.321402596,-0.32962781,-0.0613767053,-0.349463658,-0.391214845,-0.216355144,-0.386564428,-0.35611078,-0.0498278466,-0.0776477291,0.0914902284,-0.259673415,0.132016741,0.0810810042,0.305469369,0.198834221,0.0318275395,0.184797925,0.163713623,0.251899076
102,-0.221796053,-0.561175325,-0.342233919,-0.608597124,-0.463925512,-0.424888804,-0.213803083,0.025076553,0.157298714,-0.346469325,-0.257599993,-0.343563322,-0.517620586,-0.224020631,-0.382587145,-0.510968251,-0.306517718,-0.274726584,-0.156508823,-0.174443479,-0.180825582,-0.0287173872,-0.00530273118,-0.142615484,0.127491872,0.177348748,-2.82167517e-05,0.163668939,0.0903856988,0.0532106562,0.102672809,0.174760515,0.2786948
103,-0.548634003,-0.449021665,-0.436103026,-0.630028356,-0.170747747,-0.343677865,-0.0835778947,-0.282031508,-0.16106849,-0.116731112,-0.114836794,-0.48829708,-0.358196396,-0.451378215,-0.457011437,-0.0424814446,-0.518144017,-0.574444864,-0.812391811,-0.456796325,-0.360438546,-0.0863379658,-0.200157787,-0.0325821393,0.0610018533,0.0667349872,-0.0636395694,0.271784428,-0.209783634,0.241355958,0.150325745,0.0731987413,0.177073103
104,-0.330607197,-0.466957231,-0.307903672,-0.172489442,-0.209438548,-0.482104699,-0.0933634826,-0.146137922,-0.250663739,-0.00444551768,-0.315879701,-0.313030201,-0.34092845,-0.421715271,-0.439792814,-0.426907812,-0.418584625,-0.391593909,-0.408200593,-0.367171425,-0.404371636,-0.388112652,-0.0708626322,-0.194789656,-0.160025068,-0.248146557,-0.0966887891,-0.0476971482,0.185607018,-0.21228891,-0.0899422468,0.199011203,0.197010266
105,-0.515994483,-0.334641903,-0.435248938,-0.31315602,-0.133761281,-0.283117079,-0.0830052225,-0.125359155,-0.197138519,-0.410931159,-0.159606611,-0.387420608,-0.291095937,-0.19419292,-0.589389464,-0.59282321,-0.546137071,-0.431856143,-0.37683022,-0.329082212,-0.276915754,-0.261599523,-0.374307624,-0.258318895,-0.035726955,-0.155196036,-0.117264276,-0.204356776,-0.144243125,-0.156030188,-0.0787205291,-0.0888477591,0.0437995539
106,-0.219879045,-0.368160104,-0.125943715,-0.685802657,-0.194027098,-0.504839685,-0.0271262574,-0.245497535,-0.220697889,-0.0804626032,-0.208694382,-0.357429555,-0.316042418,-0.232171872,-0.344045917,-0.595513182,-0.458852965,-0.380938069,-0.360668317,-0.329934525,-0.268179882,-0.408652775,-0.184601835,-0.189666202,-0.255444692,0.107311505,-0.116633683,-0.140104402,-0.0406357431,0.0364468607,-0.0613869417,-0.257443122,-0.0205667422
107,-0.125527928,-0.11230412,-0.00473767141,-0.391754324,-0.238254584,-0.448468767,-0.191783259,-0.0590931273,0.0930624899,-0.0665731277,-0.335815482,-0.153940584,-0.401080296,-0.132797199,-0.486767041,-0.189787692,-0.279955245,-0.415930123,-0.700698493,-0.474735392,-0.470263867,-0.299980684,-0.408091026,-0.123207053,-0.168576553,-0.0954843698,-0.232218495,-0.0900988459,0.108183721,-0.148982041,-0.218353729,-0.159977684,0.195850414
108,-0.15731083,-0.0561841674,-0.30724513,-0.165457063,-0.122507745,-0.043050992,-0.240386679,-0.222394912,-0.172271831,-0.299291759,0.032416692,0.0738903167,-0.176314859,-0.348626425,-0.0040909574,-0.3420868,-0.187725909,-0.481447803,-0.580818572,-0.547635386,-0.467759429,-0.248999196,-0.275758098,-0.195372813,-0.320801428,-0.238890403,-0.122169735,-0.335793873,-0.0250137921,-0.412176978,0.115648374,0.075823928,-0.0597789761
109,-0.116614915,-0.366842917,0.0191776836,-0.196267484,-0.337800522,-0.117682507,-0.0537605434,-0.270280862,-0.0566907103,-0.307878801,-0.059934713,-0.559303623,-0.327655214,-0.345151165,-0.590349136,-0.175383512,-0.591965874,-0.71611659,-0.691937521,-0.424652972,-0.426913259,-0.336379333,-0.43651437,0.113381848,0.278634558,-0.321977294,-0.00422620966,-0.22231843,0.285645683,-0.118737981,-0.0372900477,-0.210591001,-0.0734134812
110,0.0656219338,-0.295622368,0.0154011596,-0.136910671,-0.27753819,0.073725026,-0.0942455901,0.0554861167,-0.0280924593,-0.0915606184,-0.276004947,-0.0700015886,-0.355243508,-0.244323586,-0.253243267,-0.248112175,-0.431645254,-0.433796464,-0.302613544,-0.557234874,-0.388316409,-0.252563936,-0.273191338,-0.3420559,-0.0416643396,-0.365400341,-0.113973354,-0.154801384,-0.0272559641,-0.13318103,-0.117469322,-0.107864124,0.368690029
111,-0.153053375,0.307750605,-0.179510105,-0.118987408,-0.300792629,-0.225581323,-0.339044953,-0.392209617,0.0980316265,-0.0894158023,-0.179274038,-0.0219565306,-0.14055833,-0.161813054,-0.141662904,-0.420126274,-0.299996976,-0.558618847,-0.615368554,-0.454610611,-0.5623457,-0.401555323,-0.491833852,-0.405685292,-0.354262604,-0.288047792,-0.346524126,-0.15930288,-0.204676156,-0.0718801532,-0.280658236,0.20290377,-0.370822528
112,0.0796540688,-0.15297547,-0.0331507205,-0.266560131,0.0437550071,-0.137293854,-0.20148349,-0.149648475,-0.172787783,0.139209193,-0.339879905,-0.24534403,-0.14366434,-0.120211411,-0.29041787,-0.328286893,-0.616408804,-0.477319521,-0.523101014,-0.469862508,-0.3080092,-0.474334112,-0.174366519,-0.352931382,-0.15789219,-0.329989771,-0.13825832,-0.290484987,0.00218410212,-0.021890919,0.0217401014,-0.0515244793,-0.0191324892
113,0.265036551,0.00222194063,0.148487751,-0.114690954,-0.0262456228,-0.202013976,0.0215889501,-0.0497956644,-0.220217806,0.0101727602,-0.102339282,-0.0456477,-0.17808547,-0.138416645,-0.404625806,-0.102551001,-0.393434127,-0.318633765,-0.508335061,-0.514021822,-0.283861904,-0.350249687,-0.400850006,-0.294990906,-0.375097509,-0.275596218,-0.18623298,-0.11865029,-0.0633551853,-0.0023466208,-0.149633813,0.099486194,0.000774295732
114,0.288203476,0.0047655551,0.171602696,0.0406440548,-0.173923955,-0.089055262,-0.248028662,-0.0486400068,-0.122824258,0.20337157,-0.377887336,-0.0598551369,-0.179899847,0.0205915197,-0.263577298,-0.300662158,-0.377839491,-0.168240031,-0.428653804,-0.314050604,-0.419805043,-0.360028092,-0.220870383,-0.32862845,-0.454152283,-0.23756821,-0.180915099,-0.307733509,-0.254328315,-0.321350548,-0.0668143554,-0.281652437,0.148216666
115,0.478442268,0.345167569,0.184329887,0.313009693,0.274134002,-0.275193667,-0.15257928,-0.177825826,0.092163929,0.0553094876,-0.128041372,0.123757387,-0.0934669269,-0.313666745,-0.131519077,-0.327060034,-0.337524819,-0.0849747712,-0.503978887,-0.403741295,-0.323245835,-0.542402146,-0.250093047,-0.299001936,-0.322405417,-0.0175842455,-0.254337098,0.0239968188,-0.13229685,0.116346299,-0.34335542,-0.315815705,-0.152070457
116,0.0442142255,0.198492314,-0.158569226,0.0912273424,-0.0891961127,-0.00627070076,-0.0653343331,0.379370116,-0.0492688948,0.119179353,-0.372876143,-0.220805666,-0.120105238,-0.227431429,-0.160905156,-0.0477380431,-0.251404125,-0.192884849,-0.369054589,-0.377171921,-0.364123011,-0.215003858,-0.274465243,-0.299722809,-0.290738289,-0.14048687,-0.133168937,-0.30856292,-0.187954461,-0.407384142,-0.327393559,-0.372913421,-0.25799044
117,0.267753301,0.266222068,0.303315242,0.328474443,0.100626418,0.0312425169,0.0939728413,-0.00320618958,0.0217227955,-0.129520401,0.0155721115,0.130381164,-0.0266899345,-0.27455871,-0.250919596,-0.332053331,-0.544419629,-0.551413295,-0.151652674,-0.436045576,-0.404017613,-0.348787586,-0.43197148,-0.257441492,-0.0935689751,-0.312892866,-0.136787986,-0.292291365,-0.194633991,-0.183931195,-0.415691437,-0.48031206,-0.067784363
118,0.281067156,0.157975288,0.478243233,0.367578835,0.278450413,-0.0064183303,0.238130249,-0.113546823,0.0320886065,-0.251497493,0.0157002869,-0.14911182,-0.0519490476,0.108263553,-0.302495687,-0.314382447,-0.362323984,-0.418453162,-0.27382799,-0.573943452,-0.244875908,-0.39172251,-0.334200025,-0.201704899,-0.21105685,-0.0517531776,0.00409395339,-0.0570342134,-0.0309554557,-0.384409687,-0.0476570099,-0.103183552,-0.471150404
119,0.413273373,0.356845618,0.209551586,0.36103252,0.180084776,0.00268444176,0.274385991,0.170294579,-0.386175678,0.0369325107,0.164895524,0.14808378,-0.325872375,0.266311837,-0.35281281,-0.416892581,-0.304553544,-0.449668114,-0.431159797,-0.294381431,-0.345075749,-0.37373007,-0.276592294,-0.164411774,-0.0350639625,-0.165224356,-0.0978138084,0.028513534,-0.128994055,-0.340308522,-0.368567688,-0.349216699,-0.303304719
120,0.418719099,0.357302563,0.235983846,0.370367537,0.121833149,0.352544062,0.226210379,0.0216154834,0.0267655553,-0.0325181461,0.0470491239,0.0763317289,0.050075157,-0.16304759,0.186992431,-0.0199579652,-0.195382277,0.022947848,-0.235771163,-0.269067994,-0.358254473,-0.255705993,-0.167989065,-0.344273489,-0.209739559,0.0731278366,-0.122831425,-0.111528713,-0.0608173553,-0.313425424,-0.228210742,-0.259387587,-0.378295126
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.337841262,-0.442430534,-0.210837216,-0.601915109,-0.0998108178,-0.32592688,-0.105908705,-0.215979606,-0.439180482,-0.139637728,-0.0221595833,-0.169860835,-0.172146885,-0.132711036,-0.207818434,-0.158891044,-0.0762293907,-0.336724932,-0.0181888457,-0.106106808,-0.307892663,0.227869005,-0.113125394,-0.159106031,-0.0158656656,0.17921649,-0.1381721,-0.0139269025,0.0939101298,0.210898236,0.100277761,0.410135002,0.380960792
1,-0.132023619,-0.318075086,-0.443229123,-0.166400667,-0.142033424,-0.439739689,-0.0198406351,-0.34158177,-0.0495941888,-0.221862637,0.0186899997,0.0360699404,-0.242006333,-0.259614046,-0.269290563,-0.121994659,-0.227949596,-0.157043995,0.0776918648,-0.240310869,-0.117067296,0.0100901352,-0.0428417755,0.0039112251,0.0543852841,0.155419456,-0.218470471,0.15345669,0.309963176,0.0776777839,0.18268953,0.138457083,0.485839464
2,-0.561649245,-0.634326849,-0.277945125,-0.461358167,-0.319212911,-0.453718034,-0.233791894,-0.441046034,-0.0201945422,-0.267574919,-0.187880593,-0.305422953,0.0479999775,-0.467870417,-0.146809453,-0.269255108,-0.110680799,-0.246766775,0.107154473,-0.280500208,-0.0516500364,-0.137002269,0.0160895083,-0.196536438,-0.159546041,-0.143505255,-0.0341711615,0.0147444851,0.180818068,0.264109142,0.224761036,0.00551249201,0.395726306
3,-0.569471894,-0.449580094,-0.407799122,-0.346987269,-0.536873083,-0.480699295,-0.348879284,-0.155527011,0.0213113814,-0.177229003,-0.0487072489,-0.175282541,-0.336873354,-0.144365291,-0.111878322,-0.240385391,-0.590921291,-0.130026199,-0.111272732,-0.397189471,-0.153185336,-0.217654855,-0.0440050952,0.0445101229,-0.149538635,-0.130847088,-0.116208841,0.00846504839,0.156851765,0.0684430824,-0.331051439,0.16342166,0.377996163
4,-0.278378538,-0.254175189,-0.295527673,-0.341046863,-0.221582773,-0.450460011,-0.241493142,-0.16668099,-0.196413389,-0.246543544,-0.129254432,-0.0980191044,-0.0786704998,-0.399720338,-0.105332245,-0.299199242,-0.387951607,-0.373786971,-0.224977243,-0.362012848,0.118550479,-0.557370111,-0.091704917,-0.101406842,-0.0454320316,-0.0759595586,0.0327312636,0.218264399,0.122132313,0.00529056126,0.0976080592,0.162464375,0.098330376
5,-0.36437115,-0.364389729,-0.244884503,-0.201865448,-0.116497728,-0.0653766505,-0.459012885,-0.216206486,-0.293347764,-0.00144916438,-0.157890605,-0.0744582283,-0.0903331476,-0.210371353,0.0134865557,-0.467414201,-0.399270034,-0.228309465,-0.476863483,-0.46425114,-0.199572567,-0.0272013903,-0.13308981,0.112771918,-0.0689079678,-0.0777266249,-0.0315945264,0.0960589831,-0.201548702,0.124083739,0.417726191,0.0981118835,0.408393155
6,-0.282652278,-0.387548413,-0.37625348,-0.252728541,-0.421335775,-0.25960096,-0.129016294,-0.389258148,0.133894555,-0.238868713,-0.317769511,-0.0955446595,-0.234234425,-0.103383262,-0.567214628,-0.292914311,-0.419721166,-0.662766444,-0.292521998,-0.213716395,-0.387407966,-0.238418563,-0.182302931,0.0244129682,-0.137119757,-0.0526654147,-0.0290498157,0.0760157435,-0.111129757,0.128464254,-0.161432131,0.232314701,0.0454492797
7,-0.235754253,-0.0640492293,-0.302788664,-0.286091977,-0.148166771,-0.479912315,-0.251193466,0.110159606,-0.280414568,-0.315298069,-0.0484092994,-0.151804551,-0.253493416,-0.18039861,-0.27428295,-0.665283509,-0.125248914,-0.394780936,-0.505998374,-0.438865094,-0.231020701,-0.151477128,-0.465658687,-0.159750735,0.127435663,0.158728577,0.31141613,-0.20571263,0.275218863,0.0496559929,-0.0791559045,0.129191182,0.234531441
8,-0.269305982,-0.565103113,-0.229782149,-0.431805722,-0.338557507,-0.383104702,-0.378898316,0.0194631272,0.011674539,-0.424836554,0.00690349206,-0.206966267,-0.169411777,-0.426485354,-0.166128455,-0.405832259,-0.585085284,-0.495952255,-0.336457048,-0.290008391,-0.341747114,-0.153488906,-0.26157391,-0.173794882,-0.39966833,0.185448464,0.182286155,-0.0245206541,-0.00327515161,0.0773117482,0.0346368474,0.119256531,0.0169945781
9,0.0665033173,-0.5199195,-0.157303739,-0.201340776,-0.0839062866,-0.137477471,-0.271078012,-0.115287293,-0.00215223311,-0.106154648,-0.137993928,-0.377089913,-0.244406265,-0.151707643,-0.504798957,-0.230976312,-0.291831792,-0.393049668,-0.389526536,-0.543777186,-0.0293706943,-0.20433328,-0.164692343,-0.208103662,-0.156621381,0.118664148,0.238749298,-0.00740471197,0.032572229,-0.00849019545,0.0781678384,-0.0154974634,-0.193672316
10,-0.0984622029,-0.113815555,-0.0246146068,-0.161511142,-0.147641907,-0.218420355,-0.236279882,-0.15230777,-0.400570496,-0.333498529,-0.186166481,-0.449090479,0.0249402041,-0.326914426,-0.524594728,-0.610501731,-0.421277729,-0.395077806,-0.403045764,-0.56402924,-0.484379922,-0.0762087856,-0.146816653,-0.438057542,0.0591413395,-0.235216273,0.0181179663,-0.395434243,-0.0450502274,-0.200026436,0.206363183,-0.210760974,0.0840058821
11,-0.159976813,-0.0199543028,-0.379853222,-0.329288913,-0.194568339,-0.252261849,-0.0448480466,-0.187478293,0.0552623724,-0.253876979,-0.0689988209,-0.0704750637,-0.124766085,-0.275045927,-0.249480577,-0.459385696,-0.493281129,-0.240119099,-0.584900448,-0.506577909,-0.16125445,-0.627704496,-0.137901881,-0.345842343,0.0320092729,-0.102119326,0.0513517521,-0.00130303594,0.259375432,-0.0990799808,0.0229519234,0.142655672,-0.236678493
12,-0.126790436,-0.199691506,-0.0954989152,-0.139076414,-0.0587267182,-0.254937153,-0.276811892,-0.136693802,-0.176623314,-0.337822151,0.0390766852,-0.250128123,-0.483625873,-0.053434459,-0.173762691,-0.329808326,-0.259720348,-0.430677873,-0.590838344,-0.62393994,-0.244603496,-0.290350602,-0.296648981,-0.120356588,-0.150768883,-0.172887263,-0.282150544,0.026417655,-0.0288076784,0.0654403698,-0.209732348,-0.0692447921,-0.129178296
13,-0.11840463,-0.122773138,0.176231771,-0.277845863,-0.0989324728,-0.261153315,-0.351903567,0.0389534553,-0.172262336,0.0697485896,-0.404664363,-0.177169044,-0.12910223,-0.398758334,-0.17473062,-0.492992494,-0.442721005,-0.516757541,-0.187877098,-0.316472365,-0.504569361,-0.320910549,-0.451185474,-0.341130589,-0.22599603,-0.13163505,-0.0162643474,-0.0237488938,-0.252424711,-0.179753906,-0.0088219103,0.00649168092,-0.170056414
14,0.114298151,0.302356765,0.0534366559,-0.0684022081,0.0190332081,-0.362901699,-0.279193335,0.0588922996,0.0179458387,0.0417440387,-0.10118001,-0.132799836,-0.0799083248,-0.243474395,-0.17381615,-0.0674083703,-0.374573961,-0.546062876,-0.302080262,-0.19473977,-0.619292254,-0.221107551,-0.206093901,-0.114800958,-0.312243297,-0.0531233007,-0.0829520044,0.0121724051,-0.074786848,-0.323725259,-0.0952037938,-0.0140094432,-0.113885931
15,0.135678312,-0.151683102,0.0862088799,0.223529437,-0.225591258,0.223944142,-0.137109899,-0.389259052,-0.0391502791,-0.000189366808,-0.089114673,0.018316435,-0.26025295,-0.125687049,-0.230903448,-0.415128239,-0.592662346,-0.629753795,-0.599292761,-0.634806735,-0.435883699,-0.259087441,-0.135325191,-0.349018902,-0.0946509565,-0.0437428017,-0.0886563843,-0.251217797,-0.204847391,-0.0624893008,-0.121751021,0.16976663,-0.317430752
16,0.292589524,-0.0226982712,-0.100268907,-0.0666338831,-0.105900515,0.270360219,-0.46752276,0.134556518,-0.124513834,-0.188493474,-0.153899643,-0.201583251,-0.159028958,-0.321279988,-0.213997611,-0.355437086,-0.079183383,-0.606906967,-0.508896844,-0.712791677,-0.323194974,-0.385005491,-0.197514448,-0.250508972,-0.327673657,-0.0963318166,-0.132794901,-0.014414494,-0.0680250117,-0.284503677,-0.204923346,-0.279562406,-0.337707952
17,0.0182021714,0.326683833,-0.0556564851,-0.0729388612,-0.0875601636,-0.168825048,-0.00200009589,-0.151749989,0.172021541,0.0154386949,0.0508894622,-0.15973582,-0.241730175,-0.129736393,-0.242220443,-0.281293895,-0.620409042,-0.584694786,-0.460855131,-0.486597989,-0.61713436,-0.24229908,-0.3632804,-0.396900819,-0.121355477,-0.332719361,-0.0599970721,-0.136668172,-0.0633710035,-0.0828684368,-0.0126346358,-0.250345388,-0.218924084
18,0.419909489,-0.027028464,0.0672162632,0.0508420855,-0.11142723,0.133349316,-0.204888486,-0.12104134,0.0603916633,-0.282903945,-0.412237551,-0.139976892,-0.255715643,-0.314317185,-0.0449478389,-0.420410587,-0.429127911,-0.560747304,-0.433390362,-0.298040482,-0.270419185,-0.637616335,-0.334143956,-0.271393461,-0.0651886013,0.11556701,-0.422604474,-0.035381033,0.00299562064,-0.264980099,-0.254395525,-0.123418367,-0.121050844
19,-0.0361607497,0.238305049,0.157353033,-0.0393833742,0.40082209,0.0460848206,0.16558029,0.185099498,-0.0478883047,0.0450392031,-0.239568263,-0.391755617,-0.335814656,-0.324601588,-0.181115047,-0.228112413,-0.194829073,-0.400830634,-0.345677236,-0.264118256,-0.225287454,-0.240668681,-0.255000707,-0.307931912,-0.310524393,-0.126797521,-0.241360099,-0.10446819,-0.358759836,-0.211312287,-0.127948739,-0.350289431,-0.379744791
20,0.096666227,0.259546642,0.36077326,0.0788171026,-0.0904712067,0.0142857818,-0.254277774,-0.0210363581,-0.0696261308,0.28072804,-0.0811428136,-0.419061371,0.317909095,-0.342246198,-0.287529895,-0.246521069,-0.0550605507,-0.28184461,-0.0602656571,-0.288656161,-0.336228513,-0.303791403,-0.414552081,-0.196196581,-0.213630236,0.0254521497,0.181176345,-0.14842704,-0.106963125,-0.0769166623,-0.337407698,-0.092731385,-0.130735612
21,0.624114246,0.229836509,-0.0951031821,0.195280016,-0.131895593,0.0346130821,-0.0270208335,0.0453897158,0.162170631,0.12605761,-0.271905432,-0.065170483,-0.17955297,-0.0653388209,-0.134089823,-0.314999791,-0.215227737,-0.199467945,-0.158383543,-0.455656411,-0.553920411,-0.335776903,-0.156128475,-0.175412437,-0.217800349,-0.235509065,-0.335388356,-0.227471703,-0.0446385631,-0.262908462,-0.276910506,-0.16200802,-0.380985201
22,0.107205133,0.181245455,0.238234638,0.226471896,0.315215762,4.95761278e-05,0.0216910084,0.0834580492,-0.0948558781,0.0206384322,-0.112627231,-0.257451177,-0.0587398495,-0.246127503,0.0320109462,-0.292360599,0.0913803873,-0.451645839,-0.519345616,-0.314510453,-0.30772477,-0.169718796,-0.26003009,-0.144775409,-0.0733633957,-0.204404762,0.00272518553,-0.177831711,-0.0481586917,-0.299593269,-0.153111949,-0.289163566,-0.314891386
23,0.297522934,0.135291249,0.200010637,0.0886452739,0.166073047,-0.162004221,-0.0221504233,-0.0764018762,0.0751126406,-0.228672272,0.111245968,0.0196734413,0.0520205432,-0.188174822,-0.180664574,-0.186535502,-0.433183385,-0.209509508,-0.23166902,-0.321000902,-0.683555026,-0.155021626,0.142536502,-0.238448474,-0.318500685,-0.279179879,-0.127744151,-0.296929139,-0.1413373,-0.29045072,-0.474160204,-0.392039484,-0.470735214
24,0.391497199,0.402779357,0.221253895,0.157850399,-0.0163584043,-0.0567463422,-0.058669822,0.0580662467,-0.169775392,-0.0425397052,-0.0282816511,0.144072297,-0.0508569589,-0.214491638,0.016041314,0.0373780962,-0.0649974462,-0.238453565,-0.407394239,-0.368376865,-0.500883014,-0.19096051,-0.334588914,-0.256538139,-0.228970657,-0.109246646,-0.22768424,-0.130501166,-0.274146754,-0.0904104094,-0.0622024596,-0.267142245,-0.151028978
25,0.0838297248,0.393581658,0.200511672,-0.0500929148,-0.136202736,-0.0821524518,-0.254823338,-0.159376561,0.0924033321,-0.124342143,-0.195619185,-0.233901374,-0.173445186,0.11621836,0.112970656,-0.161320343,-0.018504323,-0.409288722,-0.0910595291,-0.210223939,-0.247427587,-0.307738272,-0.277398412,-0.324292805,-0.336325858,-0.0973955827,-0.11415695,-0.12531482,-0.277818059,0.0171050619,-0.301951022,-0.4774726,-0.279709642
26,0.3909743,0.389499458,-0.0613052152,-0.390941021,-0.357356877,-0.15671622,-0.0131584621,-0.21900232,-0.139341605,-0.113858429,-0.229136178,-0.30767218,-0.284993035,-0.153115079,-0.25986156,0.00131937164,-0.0637835524,-0.191149925,-0.239765713,0.0264149544,-0.24545741,-0.0785411407,-0.423953018,-0.240470158,-0.365649851,0.143443,-0.170457175,-0.325904065,-0.11279599,-0.409092352,-0.264564099,-0.156934539,-0.311856391
27,0.0490886889,0.0574365772,-0.00832191325,-0.046181954,-0.282619211,-0.340404102,-0.0942223028,0.038572543,-0.00639752751,0.0646968076,0.0448262964,-0.100715154,-0.135637942,-0.0198984243,-0.114464964,-0.0608631051,0.0218876199,0.227452692,-0.256711167,0.0281513521,-0.249528691,-0.282184689,-0.155249068,-0.129124611,-0.151433616,-0.170242765,-0.109178455,0.00461059595,-0.223336898,-0.0491566507,-0.0438330224,-0.290370687,-0.502927473
28,-0.117250169,-0.137634606,0.0480374304,-0.08810757,-0.280343778,-0.250991623,-0.318517734,-0.484780528,-0.224831337,-0.240312627,-0.495427255,-0.067323729,-0.170525595,-0.254070564,-0.265201166,0.142730833,-0.13657887,-0.132095151,0.0687934148,-0.0239548092,-0.19666378,-0.206257883,-0.0420643053,-0.207008032,-0.0987410788,0.024410536,-0.00416334398,-0.00928754519,-0.190737833,-0.149859508,-0.255497131,0.00170194753,-0.557155282
29,-0.0865203714,-0.207099304,-0.0727978319,-0.135812862,-0.156959417,-0.544378919,-0.404248964,-0.373136119,-0.468189632,-0.45304872,-0.386637699,-0.496400129,-0.171969027,0.0104737133,-0.214916983,-0.0650983972,-0.219400826,-0.0346381941,-0.203580483,-0.290729464,0.15462187,-0.171250187,-0.0362563473,-0.227373243,0.0649229174,-0.0630589868,-0.236995404,-0.287247679,-0.054973366,-0.051298765,-0.394584521,-0.282351836,-0.207369455
30,0.00791274974,-0.253249529,-0.122478513,-0.383551042,-0.446452548,-0.43770736,-0.721302082,-0.567185313,-0.663550392,-0.331009985,-0.423290526,-0.179275476,0.0740119963,0.0698345633,-0.0958500997,-0.254112521,-0.205521258,-0.0908257594,0.0553752868,0.0561563386,-0.00849927743,0.0518511041,0.10328724,0.0315431277,-0.150451524,-0.0310545654,0.0666559479,-0.159202962,-0.0969447329,0.0526791867,-0.431494347,-0.401851519,-0.190637207
31,-0.21493445,-0.0727555011,-0.248390746,-0.471523241,-0.805011158,-0.743316097,-0.918388003,-0.987305234,-0.916468053,-0.622970492,-0.561154219,-0.446141133,-0.298631677,-0.261628324,-0.31112113,-0.48209291,0.0323834807,-0.206253709,0.135525279,0.0703663373,-0.0332904872,-0.00901197491,-0.155196381,-0.186557599,0.0331027141,-0.197855129,0.00278396126,0.111715313,0.23158497,-0.273305456,-0.110747916,-0.269113102,-0.167419102
32,-0.108484455,-0.407566628,-0.282447815,-0.644283449,-0.745664189,-0.708706669,-0.92737812,-0.877149704,-1.10345775,-0.85336377,-0.61065174,-0.785363125,-0.573671797,-0.256197451,-0.431119304,0.0556770705,0.0577005999,0.083215983,-0.012894852,-0.220401054,-0.234265909,0.110311623,-0.276471294,-0.158129019,-0.0776676321,-0.175585299,0.0468539055,-0.243088226,-0.156755879,-0.204964747,-0.594838249,-0.0287401265,-0.466796585
33,-0.497234644,-0.288540745,-0.706782112,-0.729005735,-0.900893235,-1.10251407,-1.37337446,-1.06976447,-0.986677684,-1.00972871,-1.1809995,-0.807492067,-0.538613809,-0.501037758,-0.10496198,-0.272285463,-0.130242021,0.143981457,0.191860752,-0.185577048,-0.0931757252,-0.0267305922,-0.0146012488,-0.189806895,0.0213111026,0.231614374,-0.0701580701,-0.0963943557,-0.312614314,0.0488086351,-0.229588248,-0.372559631,-0.0325045848
34,-0.458833137,-0.565912643,-0.548343621,-0.826313442,-1.25619498,-1.16740187,-1.29353221,-1.20297305,-1.1206096,-1.27755667,-1.25161348,-0.836610222,-0.884128947,-0.67947944,-0.650685688,-0.527921482,-0.282401031,-0.24907243,-0.267542089,0.286136481,0.146385593,-0.0743162307,-0.0292221146,-0.249356536,0.00530642134,-0.203740257,-0.247929876,0.0489113962,-0.172901932,0.0578798608,-0.123365142,-0.0383333965,-0.234273589
35,-0.577225308,-0.927208264,-0.536489406,-0.82434868,-1.24898584,-1.29884342,-1.70049989,-1.34494134,-1.41485271,-1.46699574,-1.3090855,-1.40236249,-1.00617484,-0.956289527,-0.603552759,-0.204189311,-0.422751475,-0.0424627974,0.0224827953,0.119781445,-0.00370701663,0.125611626,-0.0419923666,0.122577678,0.274317646,0.0368251921,-0.160919156,0.191146252,-0.160054704,-0.0324027348,-0.334686823,-0.213912062,-0.299772627
36,-0.576033517,-0.974402596,-1.14214092,-1.36876756,-1.53764658,-1.56183728,-1.62247091,-1.73831048,-1.65110597,-1.56270061,-1.5849218,-1.35686693,-1.06165309,-1.13226223,-0.984605837,-0.55706157,-0.335192815,-0.40496944,-0.0969814991,-0.155007304,0.0776953424,0.526032653,-0.111534132,0.0642027623,-0.0682820745,-0.0302201838,0.0207822947,-0.0750377715,-0.199517592,-0.0528946432,-0.0593424446,0.0392256123,-0.0146911236
37,-0.900025837,-1.047862,-0.949790036,-1.35305157,-1.12542198,-1.59127282,-1.56809941,-1.96694366,-1.99709738,-1.81172215,-1.79767441,-1.61812016,-1.17664165,-1.2159159,-0.865484402,-0.489263877,-0.733725914,-0.116555136,-0.0748242915,0.00529484918,0.0597808139,0.257375937,0.101475254,0.0130943682,0.0432418286,0.186462115,-0.160004289,0.154304375,0.0173505059,0.00125453858,0.148087754,0.0382385317,0.213209902
38,-0.659260526,-0.79893706,-1.10892245,-1.20094972,-1.48165884,-1.73755601,-1.96308879,-1.92770347,-2.10703738,-2.15089662,-1.86614047,-1.79194194,-1.69118711,-1.39767268,-1.26999509,-1.01928417,-0.540792219,-0.349798904,-0.30913019,-0.351697748,-0.081402625,0.18487039,-0.0024552102,-0.0523570331,0.0301743277,0.0743490694,0.320244846,0.0956008112,0.157951618,-0.0887417783,-0.0806348492,-0.303084351,0.10963219
39,-0.851049674,-0.786464088,-1.17468152,-1.31555271,-1.60642498,-1.61546477,-1.92756924,-2.0441921,-2.19023718,-1.89173085,-2.31650603,-1.8658173,-1.89106272,-1.68113505,-1.10401859,-0.984197724,-0.850126685,-0.599645482,-0.244928503,-0.417972657,-0.101035146,-0.139092799,0.0174472127,-0.0440708058,-0.0986140579,0.145161107,0.171408177,0.0535781371,0.0199841404,-0.0525570126,0.130585607,-0.274199085,0.0991943669
40,-0.654202287,-1.05146892,-1.17240527,-1.27191083,-1.9289276,-2.14298467,-2.02594457,-2.28514232,-2.40131679,-2.3013654,-2.50846385,-1.8473691,-1.88043157,-1.57349243,-1.43859516,-1.13472973,-0.581013752,-0.646336078,-0.34188643,-0.341831874,-0.068735405,-0.0738126209,0.038079204,0.163718908,0.0381354823,0.0551717048,0.0287186908,-0.0634994153,-0.0985756339,0.0304035536,-0.124825489,0.180622264,-0.100737987
41,-0.812919074,-1.09506125,-1.18305517,-1.38521589,-1.63508949,-1.79059172,-2.160989,-2.31913736,-2.51310368,-2.19868655,-2.50304321,-2.22109462,-2.06745313,-2.04330054,-1.48776019,-1.32749312,-0.880803279,-0.767470572,-0.323876914,-0.23015198,-0.612064119,-0.0802979467,-0.0129043252,0.0922791099,-0.202219575,0.176869007,-0.335219297,0.199607073,-0.151007866,-0.263581681,0.0370076686,0.0977430526,0.100916537
42,-0.827188585,-0.932120455,-0.928179591,-1.33324505,-1.52519688,-1.74117162,-2.05019878,-2.11933316,-2.21577754,-2.52371405,-2.27955061,-2.22556753,-2.01216422,-1.81642077,-1.67987178,-1.35296848,-0.841800695,-0.739450739,-0.584051064,-0.408865239,-0.0722896549,-0.0784274251,0.0900868033,-0.173451952,0.0532831436,-0.136641411,0.063811709,0.229348128,0.0115739067,-0.115752702,0.147891466,-0.264399665,-0.160225623
43,-0.872808073,-0.761376348,-1.24633585,-1.13066561,-1.45918089,-1.76732618,-2.01744994,-2.44995605,-2.51197975,-2.31171567,-2.41586572,-2.33050368,-2.1869491,-1.96848023,-1.77216548,-1.61921984,-1.21393648,-0.860649114,-0.651654754,-0.477080814,-0.0028629382,-0.0973629427,-0.09649172,0.0895540528,0.0488439859,-0.0967236863,0.0135677102,-0.0438114001,0.0276734111,-0.0762195138,0.0583997422,-0.0547061118,0.139223877
44,-0.532360046,-0.773544042,-0.885229545,-1.05971473,-1.23070713,-1.73493491,-1.94686811,-2.03949349,-2.16778852,-2.72052209,-2.34696606,-2.43437662,-2.33262567,-2.02284357,-1.96324723,-1.64025024,-1.55524794,-0.909971163,-0.589469832,-0.656642598,-0.321608867,-0.286385067,-0.010883626,-0.294859554,-0.0445149598,0.00345564359,-0.0329247268,0.0501229478,0.0858370179,0.153362014,-0.0565205008,-0.107405012,0.0107803105
45,-0.442941535,-0.60997425,-0.925104859,-0.983812717,-1.32366419,-1.77442644,-1.73401551,-2.01219457,-2.31272297,-2.19750906,-2.76077443,-2.47210669,-2.33603167,-1.87949059,-1.86127733,-1.33234743,-1.50499493,-0.862243394,-0.628932847,-0.589146821,-0.350752836,-0.572771695,-0.194385679,-0.156989137,-0.052548906,-0.202154273,-0.0987194456,-0.0677186329,0.064264749,0.230097754,0.248386042,0.0119053526,0.184244802
46,-0.530295188,-0.756815302,-0.852900856,-1.15402294,-1.27418127,-1.69238764,-1.665831,-1.93734043,-2.08486578,-2.10007416,-2.16573679,-2.25012454,-2.18566551,-2.04817622,-1.71487919,-1.57288326,-1.30482349,-1.09164229,-0.985260786,-0.490741804,-0.236614027,-0.101339754,-0.0278733973,-0.165936161,-0.131159349,0.0495995538,-0.190915979,0.169144442,0.175517679,-0.00469862436,0.283168175,-0.00206327424,-0.0274097581
47,-0.679720559,-0.783485216,-0.739424209,-0.857764912,-1.28769335,-1.29054689,-1.38424626,-1.95857607,-1.83168593,-1.76376912,-1.98006649,-2.20755535,-1.98102245,-1.84585993,-1.64965294,-1.62424686,-1.10847261,-0.942436073,-0.884239787,-0.693796594,-0.386952208,-0.103243585,0.0290933253,-0.131572068,0.0181025437,0.00666641211,0.251071979,-0.024055209,0.0329493248,-0.00415110083,0.36402773,0.0447346955,0.144162241
48,-0.579825102,-0.740208673,-0.784124,-0.780597649,-1.11784954,-1.10929928,-1.40462067,-1.70271388,-1.48030648,-1.78520732,-1.92491056,-1.91272745,-2.02934533,-1.87268003,-1.41144531,-1.39476577,-1.07670346,-0.93895165,-0.765919517,-0.568715324,-0.308535992,-0.15303538,-0.143164045,-0.119743621,0.0779746005,0.122836724,0.203936856,0.297405752,-0.0822432275,0.0620044437,0.0998442576,0.430789619,0.0939009126
49,-0.65262174,-0.413348308,-0.673660539,-0.686877603,-0.908595355,-0.849069285,-1.17839788,-1.44991964,-1.23537402,-1.55704903,-1.67320085,-1.59972147,-1.93015103,-1.69648664,-1.64649364,-1.41532779,-1.29774378,-0.880980744,-1.08786155,-0.757049773,-0.124348357,-0.0958558653,-0.216805173,-0.12000187,-0.0403384275,-0.171004028,-0.0450174799,0.0183746781,0.181701812,0.283542644,0.341088687,0.324008888,-0.0721572498
50,-0.486580588,-0.533130919,-0.689979246,-0.58121338,-0.545753896,-0.896720503,-1.1368654,-0.998031073,-1.13180583,-1.32667074,-1.41937699,-1.65288666,-1.56819311,-1.48457175,-1.3603444,-1.22616174,-1.12813513,-0.903573863,-0.632782596,-0.685083771,-0.165442104,-0.275529405,-0.198075229,-0.216170054,0.134534659,-0.038592062,0.0885791519,0.0892744439,0.137859243,0.263997752,0.251420965,0.222981591,0.320297629
51,-0.271321271,-0.734219057,-0.446083892,-0.502801011,-0.407683313,-0.888748452,-0.844506976,-0.998837445,-1.09319982,-1.27635122,-1.35007345,-1.44014247,-1.47165872,-1.24982681,-1.37513105,-1.28258736,-1.29115091,-0.923319701,-0.596281265,-0.196294046,-0.55038851,-0.29492079,-0.486040346,0.016276138,-0.124123483,-0.0422014349,-0.166094109,0.0168603394,0.13845151,-0.0467271077,0.404369636,0.385368084,0.298417927
52,-0.737283394,-0.653293467,-0.443255396,-0.696674153,-0.569814639,-0.500361964,-0.525156473,-0.751438977,-0.775729514,-0.977508286,-1.20356066,-1.28669426,-1.09949479,-1.16901627,-1.09517797,-0.961762483,-0.880866785,-1.0180788,-0.480706197,-0.0989735455,-0.360227037,-0.10304304,0.12755384,0.0157602274,0.0279605677,0.0403633653,0.00787471132,0.197763818,0.129571076,0.427393932,0.0935752123,0.0979881043,0.244221221
53,-0.49228729,-0.755978238,-0.41613165,-0.510346429,-0.689775686,-0.462273207,-0.627862578,-0.676750714,-0.750227886,-0.754978094,-1.10931817,-1.12535608,-1.07505599,-1.12398347,-1.17423974,-0.990522967,-0.889263499,-0.475984896,-0.555777735,-0.288306158,-0.352530431,-0.413218685,-0.0923744243,-0.0472268302,0.12238412,0.0758081862,-0.196527204,0.0675064786,0.1628552,0.0372825333,0.102421367,0.300698818,0.511802692
54,-0.718325816,-0.499366242,-0.649085296,-0.516155443,-0.504168258,-0.666567485,-0.58672265,-0.68674072,-0.799784257,-0.674473597,-0.858395076,-0.84351676,-0.703461069,-0.627943939,-0.841141547,-0.626966126,-0.455724109,-0.449971778,-0.342949284,-0.376131939,-0.189039789,-0.0441755975,-0.0541396713,0.0832100693,-0.0299960075,0.00353466677,-0.0946541019,0.0805342162,-0.210119676,0.251786451,0.17852736,0.17661954,0.217794642
55,-0.483564298,-0.617147179,-0.371335244,-0.389013234,-0.474409531,-0.658930063,-0.176538203,-0.456647002,-0.666239124,-0.534658043,-0.619702704,-0.474890763,-0.690965695,-0.95058777,-0.507375838,-0.633550896,-0.702476033,-0.53651596,-0.353624785,-0.286843827,-0.201143245,-0.0147836383,0.260648328,0.142373573,-0.298081534,-0.22034149,-0.165887899,-0.056374411,0.153952161,0.597944199,0.369774374,0.224020621,0.43624704
56,-0.518815726,-0.419117452,-0.74159195,-0.303321295,-0.451193664,-0.509064619,-0.502177196,-0.217803001,-0.542185476,-0.287584447,-0.802567108,-0.447288592,-0.490532878,-0.629341231,-0.703658621,-0.190269236,-0.235121751,-0.260564357,-0.232464543,-0.359205081,-0.282769854,-0.139626765,0.0786428941,0.104375239,-0.210249734,-0.048188011,-0.138691793,0.121995466,0.12660504,-0.158151992,0.179702452,0.372085949,0.415274958
57,-0.636917142,-0.724768634,-0.614621186,-0.516206775,-0.219067681,-0.275646122,-0.545886846,-0.408121736,-0.281840395,-0.536284702,-0.364395017,-0.351483144,-0.613868042,-0.381688632,-0.468224695,-0.432041361,-0.76059311,-0.192140011,-0.417296829,-0.438759554,-0.244792624,-0.218715965,0.16059819,-0.0904214919,0.119793708,0.0617335219,0.0674781752,0.10200719,0.155948118,0.502480506,0.0792303104,0.218098522,0.476356365
58,-0.637795525,-0.414841659,-0.473711195,-0.572218615,-0.371590986,-0.349970249,-0.431837309,-0.350591514,-0.41192298,-0.277566488,-0.377148794,-0.527374222,-0.252169817,-0.565470408,-0.561815685,-0.117607577,-0.283347309,-0.357728255,-0.136524933,-0.180570663,0.105312054,0.181781781,0.154227536,0.302529382,0.0294540033,0.0897946845,0.174196521,0.00468490905,-0.0967572186,-0.0589752624,0.201183097,0.314730981,0.307190593
59,-0.43922405,-0.690661905,-0.513811669,-0.335230179,-0.269980295,-0.239002846,-0.38331546,-0.370757169,-0.208130528,-0.268511874,-0.108425851,-0.434391606,-0.0406659525,-0.296589934,-0.251034021,-0.331951418,-0.391109984,-0.571157113,-0.0494963162,-0.143291447,-0.0100719311,0.132558598,0.0390520077,0.0829240285,0.422055663,0.0181514515,0.216773045,0.129173134,0.100192103,0.254166078,0.137603777,0.532675876,0.37583075
60,-0.439167182,-0.264850181,-0.468402063,-0.485821811,-0.299490677,-0.472279484,-0.152784928,-0.193301112,-0.0423526712,-0.14884808,-0.311762315,-0.00294035264,-0.21017729,-0.455343603,0.0646907547,-0.385919996,-0.188285334,0.0469548078,0.345191242,0.0726304003,0.238958507,0.15965101,0.181538491,0.0904682935,0.108307719,0.37085888,0.464465209,0.0602298979,0.0177241512,0.158947124,0.3796636,0.0523976304,0.178278951
61,-0.443251454,-0.342008705,-0.547967951,-0.0196481563,-0.464747679,-0.189860459,-0.299804268,-0.236775857,0.241263473,-0.0987388287,-0.0749453511,0.0750393645,-0.285623609,-0.175648837,-0.0866033519,-0.396698365,-0.329413202,-0.139441306,-0.101119601,-0.000259493289,-0.0132231492,0.00642460622,0.319135572,0.171175795,0.291835033,0.100419232,0.0896895521,0.229867725,0.0898569186,0.0365345227,0.196415769,0.327285237,0.210182963
62,-0.20814008,-0.424098969,-0.318392082,-0.329800779,-0.262630029,-0.348947587,0.0702361449,-0.248903573,-0.0620202119,-0.36520496,-0.135631773,0.00933644899,0.0889778811,-0.113568518,0.0535004615,-0.166508766,0.0215620071,0.0165302607,-0.117426473,0.171229552,0.0312619002,-0.00945194056,0.19593013,0.112087003,0.308385042,0.0385430296,0.404496043,0.0792017758,0.109555928,0.245399952,0.201621939,0.318528974,0.348007122
63,-0.406837298,-0.386865526,-0.347424672,-0.265708291,-0.261221749,-0.247925721,-0.13616344,-0.0804179186,0.128490656,0.140003557,-0.0278856217,0.136580039,-0.0097334086,0.132673689,0.156945567,0.0680530483,-0.0424491955,-0.0763305822,0.024869309,0.0667806867,0.149141935,0.207202076,0.55146466,0.257218704,0.107230972,0.330856592,0.230300703,0.207881903,0.0632704785,0.237031688,0.310237,0.287086993,0.473563815
64,-0.137252502,-0.452075129,-0.282456399,-0.37810322,-0.154486957,0.0242121038,0.0246719573,0.0508895868,-0.0618348905,0.0668019799,-0.0230216473,-0.075169469,0.0766256735,0.144066118,-0.0341043439,-0.00200563349,0.0448201602,-0.129360567,0.355420901,0.259142094,0.191627864,0.415150011,0.216137555,0.553176876,0.499163446,-0.146234005,0.321427483,0.368582298,0.30263536,0.335185996,0.253964143,0.154607398,0.397454441
65,-0.400898047,-0.480941682,-0.266507487,-0.290695313,-0.176914236,-0.0587608505,-0.106219159,-0.0305874131,-0.0654095886,0.211871898,0.181429234,0.254448006,0.33677787,0.107515941,0.108056476,0.534433219,0.107738062,0.14186339,0.214527511,0.43546264,0.332612616,0.598010247,0.403459019,0.444114019,0.302449161,0.316758059,0.343275172,0.376342493,0.443251653,0.158117738,0.1767829,0.339443538,0.0299974856
66,-0.2132494,-0.394872207,-0.323395026,-0.258880554,0.000348952513,-0.0927456355,-0.0196949515,-0.0973999505,0.119894123,0.208721628,0.281381847,0.330643638,0.154797512,0.0697076669,0.271456518,0.11212167,0.285935359,0.22341268,0.3396765,0.391413783,0.308885522,0.591079837,0.326729649,0.330704044,0.376483936,0.162151641,0.125281432,0.386745006,0.202018367,0.41424112,0.120245902,0.421059079,0.170153958
67,-0.143085791,-0.178193664,-0.237519585,-0.0887147352,-0.0285189338,-0.0790458418,0.285529064,0.172819446,0.366971672,0.300916275,0.347188626,0.36820828,0.316774428,0.505957003,0.226456612,0.479081006,0.492097949,0.296505857,0.264941674,0.515092429,0.2748673,0.260149881,0.58469741,0.429233671,0.667088346,0.464973986,0.30373065,0.174234121,0.580351362,0.222092858,0.209465976,0.382747441,0.174132057
68,-0.0551916293,-0.462765826,-0.196936712,-0.0799704999,0.0252521331,0.142019672,0.31246805,0.256225845,0.400865598,0.426659467,0.717979355,0.23825743,0.502724855,0.604968169,0.43934694,0.238323639,0.436781331,0.405584394,0.379510974,0.606599417,0.54221016,0.591370998,0.358758522,0.664818849,0.369439078,0.493744259,0.302679227,0.200047698,0.16687908,0.165252613,0.453315329,0.334624323,0.23571897
69,-0.113532154,-0.0274594642,-0.134399114,0.0309860953,0.261629807,0.187867061,0.0842858928,0.286617846,0.497551623,0.306205343,0.351781051,0.524908393,0.782945826,0.568247302,0.768169548,0.771079464,0.737688836,0.521326978,0.403102406,0.322727012,0.496856995,0.519485111,0.68769268,0.500081603,0.196779783,0.494801095,0.186931,0.365027833,0.391390062,0.387949936,0.209588356,0.0609198069,0.0543998094
70,0.0559725988,0.0216565818,-0.0693182778,-0.133499035,0.353117563,0.222249125,0.259759546,0.752362865,0.768999883,0.617734651,0.480294807,0.835536692,0.931427463,0.588149569,0.906181082,0.835610375,0.698086948,0.73568845,0.691291725,0.730562921,0.587013872,0.743697088,0.600544915,0.459077583,0.370479225,0.625645137,0.324468791,0.619056157,0.295612875,0.276563393,0.227530047,0.118311956,0.132359415
71,0.140547903,0.143723241,0.194340809,0.0638850664,0.35108609,0.546816656,0.361693524,0.733926722,0.876384389,1.14162703,0.902337297,0.827261588,0.715537371,1.04821565,1.02236026,0.884147002,0.903864943,0.935619011,0.732237157,0.712584253,0.797882966,0.807370361,0.79499576,0.801244592,0.581080251,0.642950591,0.637978862,0.462961475,0.360526334,0.347263886,0.216941139,0.265299058,0.0900408081
72,0.576366799,0.0853048007,0.262345123,0.262963416,0.58351095,0.416728938,0.733020892,0.901852389,0.912324416,0.976334056,0.876564676,1.07262579,1.08924982,1.0030497,1.11556071,0.79637578,0.869527295,1.03313294,0.830978865,0.813936549,0.861632347,0.601920197,0.515310521,0.441070897,0.722575091,0.563979598,0.679250261,0.249426402,0.299226664,0.098059949,0.157446305,-0.150264049,-0.0289057158
73,0.258599618,0.295438139,0.485121206,0.399162156,0.446506407,0.422731448,0.709502916,0.864594173,0.763562232,1.04700648,1.01881469,1.16282423,1.13259429,1.3726446,1.319262,1.09239193,1.11257341,1.09585526,0.957476882,0.915641782,0.812915039,1.01340688,0.618476507,0.864995862,0.659510411,0.550802937,0.441027274,0.215907566,0.364215746,0.345413532,0.051090842,-0.0672874436,-0.155312783
74,0.387041346,0.522985711,0.608950672,0.650649532,0.725706428,0.972477832,1.01666988,1.29718679,1.24829791,1.26002857,1.13400568,1.4127127,1.44073882,1.18835584,1.54277687,1.35020947,1.44919125,1.09158636,1.16093158,0.957028523,0.757741419,1.07447819,0.74601312,0.726007083,0.680478998,0.535052397,0.51115114,0.535134568,0.427556273,0.11269657,-0.0260347264,0.091269791,0.226890525
75,0.400159308,0.513705232,0.711514579,0.957868736,0.638630258,1.03117481,0.986010593,1.23729203,1.22576705,1.51272261,1.55589447,1.64606231,1.5838282,1.42449411,1.55182486,1.4782673,1.32505426,1.46962136,0.959359154,1.27300068,1.17164041,0.771989129,0.579781007,0.806243442,0.535502954,0.533471259,0.626411105,0.425519907,0.597450769,0.367110871,0.123515031,0.301283673,-0.0969931313
76,0.535288814,0.831074568,0.811269537,0.944741505,1.06705697,0.980015537,0.950508566,1.44417459,1.45137246,1.43162911,1.74645419,1.80058234,1.6133058,1.46987107,1.90860222,1.7751398,1.48251428,1.37874467,1.46013979,1.27673567,1.11461572,1.10768668,0.882177631,0.445768255,0.491261975,0.697582395,0.310038886,0.545877621,0.324019292,0.0208458619,0.135984347,0.165522256,-0.199056153
77,0.946956492,0.978271223,0.841655246,0.978871921,1.07586423,1.14976474,1.48824911,1.45648793,1.34919065,1.85987058,1.90870639,1.8055159,1.7992546,1.88859236,1.74087551,1.73400438,1.8484388,1.57679866,1.54410254,1.15928888,0.854114688,0.95370328,0.926180501,0.746571179,0.592998659,0.497465927,0.310122858,0.356400332,0.19765864,0.167238157,0.0728462935,0.10970709,-0.00548910366
78,0.640039183,0.778285165,1.30851061,1.16446858,1.16265014,1.462154,1.69404908,1.64052211,1.82305754,1.91362545,1.54428616,1.84231956,1.975446,2.01842682,1.71388677,1.76113384,1.62680455,1.36100401,1.34551369,1.33507276,1.21685373,1.02768045,1.21176407,0.90177492,0.603286996,0.532505797,0.334850724,0.554354652,0.13144443,0.0730068324,-0.0671783231,-0.0303461033,0.304302416
79,0.917992591,0.66090258,1.08564916,1.54534243,1.25623412,1.33551465,1.43167541,1.6267918,1.88981035,1.78365572,2.07999553,2.42197973,1.84062249,2.11026171,1.75151256,1.95510208,1.56385038,1.50215812,1.31861883,1.3424569,1.14589488,0.89717196,0.982738619,0.774729568,0.712161173,0.602217439,0.551629605,0.300332356,0.31958782,0.251508852,0.328704258,-0.288683513,-0.128216064
80,1.0230859,0.995734346,1.11327644,1.57028818,1.40666873,1.57973283,1.51008203,1.6029645,1.66448915,1.96812582,2.05050722,2.18762016,2.08812033,2.14236594,2.06073931,1.94225902,1.6227238,1.34033236,1.16337355,1.47691459,1.32939907,1.05750225,0.838164015,0.824695857,0.690369554,0.635163106,0.180895891,0.212763907,0.302428491,0.354233558,-0.018214164,-0.0992070526,-0.305480203
81,0.997806526,1.2107229,1.53133527,1.4644329,1.88801942,1.75944132,1.70942113,1.94127825,1.89765766,2.06562975,2.20711234,2.09253829,2.2460653,2.06899678,1.95055465,1.95789829,1.87149255,1.63518059,1.18193981,1.24170337,1.04658973,1.09100663,0.648483428,0.79456136,0.375350681,0.497152039,0.33728673,0.647426034,0.389978948,0.100082343,-0.101540935,-0.106329899,-0.00373644704
82,1.184714,1.38496461,1.44998071,1.36167747,1.70126097,1.51127209,1.77016892,1.99058518,2.07434105,2.07967357,2.13535621,2.2892018,2.25688029,2.09984343,1.65782085,1.81453047,1.8555479,1.65234992,1.41863754,1.23759937,1.02911512,0.868022143,0.828630548,0.428679025,0.507540177,0.485890354,0.325884183,0.288084309,0.269058343,0.122044727,-0.00371932764,-0.0157594667,-0.0999200948
83,1.2275294,1.4973821,1.61209278,1.48632077,1.76008148,1.5595908,1.9480044,2.06618198,2.08042364,2.07153774,2.23858409,2.37960403,2.30656249,2.13033003,2.00981936,1.81595274,1.68080681,1.72314165,1.13374015,1.20938386,0.995111768,1.01388106,0.328895049,0.631235925,0.336361853,0.232932683,0.30194555,0.30820411,0.000397291174,0.0196847683,-0.106189663,-0.0623692643,0.0396668861
84,1.4006889,1.45075755,1.46998025,1.40585649,1.72555265,1.63983694,1.91710135,1.87373396,1.85108689,2.06336235,2.29936924,2.31312132,2.03425368,1.99449649,1.75479013,1.54131981,1.55038929,1.48032965,1.28976721,0.899734284,0.750947905,0.640502052,0.659808228,0.501735614,0.524800384,0.35169156,-0.112872772,0.03072679,-0.119756456,-0.190579893,-0.106715999,-0.106527879,-0.122768667
85,1.43133034,1.54480865,1.42071373,1.77347877,1.698025,1.6267443,1.77073182,1.93957199,2.1337826,2.01527499,2.03798392,2.03708105,2.1248207,1.86719581,1.57277588,1.68373991,1.61821193,1.45881447,0.93995168,1.07746782,0.857980251,0.73728816,0.557908029,0.340817196,0.374883781,0.284758823,0.333402621,0.132589665,0.0703035654,0.106091507,-0.134197723,-0.297331852,-0.190468793
86,1.42121783,1.38911832,1.47824708,1.63027981,1.53220626,1.83352718,1.78368876,1.74232731,2.08533593,1.99124929,2.08421472,2.0486918,2.11907661,1.81966105,1.65005044,1.4833232,1.43355355,1.38833051,1.10620567,0.809569841,0.829120553,0.420730964,0.576202871,0.436185156,0.555083041,0.2536957,0.210995888,-0.045308548,0.243576768,0.0164826136,-0.210285261,-0.430372896,-0.30229398
87,1.27245574,1.57875334,1.55335261,1.54085776,1.20505165,1.82534004,1.69239853,1.87555328,1.89017202,2.0442401,1.94536946,2.00778982,1.90285168,2.18015406,1.5325762,1.34983635,1.26235873,1.16040306,1.12459748,0.922483769,0.560383293,0.34623544,0.511821145,0.315800313,0.275407957,0.320289713,0.135304242,0.013788004,-0.111115749,-0.0118139379,-0.205941125,-0.447341533,-0.303891405
88,1.27883137,1.54897122,1.59272827,1.58557864,1.80555064,1.37308479,1.56920501,1.83625339,1.63338528,2.04352272,1.61765839,1.62538961,1.78776378,1.79441341,1.42857346,1.57131251,1.26061894,1.1654176,0.860975428,0.677356596,0.681489648,0.41743196,0.571077031,0.458228621,0.194429147,0.221312192,-0.0531903902,0.00179145299,0.0933379714,-0.190580376,-0.0588302158,-0.186535492,-0.122119777
89,1.32971956,1.54674493,1.3294797,1.62193441,1.48860945,1.54851357,1.75578891,1.30499126,1.86713014,1.56956298,1.2724377,1.64145353,1.29183758,1.40242809,1.08687999,1.26670479,1.32199583,0.785640887,0.952911614,0.771433241,0.617587865,0.541617712,0.306546863,0.604972001,0.139638407,0.291330558,0.270223489,0.0213088804,-0.225872892,0.0180137667,-0.213852413,-0.277391805,-0.59532956
90,1.26050462,1.32267068,1.64308106,1.44504754,1.39662288,1.254816,1.63856276,1.51544262,1.57335678,1.43634278,1.56666721,1.62905826,1.29737101,1.47705573,1.38492676,1.25921016,1.11457009,0.735423385,0.831049906,0.709441383,0.56009388,0.434377416,0.339271092,0.348403065,0.0278940643,0.120062913,0.154891176,0.378285595,-0.00904600908,-0.139838466,-0.160140572,-0.120265275,-0.179126574
91,1.24199459,0.879115223,1.45413444,1.16380814,1.27939505,1.44203514,1.43882862,1.28518959,1.55162099,1.36522829,1.61119955,1.19489298,1.3069189,1.22584361,1.14566877,0.880108504,0.957982335,0.805733012,0.679679951,0.712473642,0.478559408,0.364446696,0.210232474,0.345127539,0.122337518,0.00486702364,0.0849630886,0.148317865,-0.0533443898,-0.247548343,-0.0211803904,-0.217198455,-0.124889926
92,1.44785648,1.12313649,1.35594939,1.21837144,1.31502506,1.2727675,0.981799337,1.19619062,1.15316852,1.17797891,1.15296133,1.18774244,1.29302725,1.02398824,1.06731199,1.00026512,1.14390319,0.941265581,0.575115835,0.519252085,0.351604792,0.411889802,0.28532301,0.251359314,0.0923658548,0.168843654,0.155941895,-0.133972424,-0.121095516,-0.120654331,-0.14361302,-0.287805981,-0.37907547
93,0.780790119,1.07040751,1.19152405,1.17715349,1.32228355,0.961379272,1.06747377,1.17750905,1.2887711,1.19607984,0.852009767,1.0394585,0.934538112,1.02900252,0.775032276,0.994054331,0.757810011,0.50840308,0.797136286,0.435416621,0.421585681,0.470873671,0.447137965,0.250900181,0.111974503,-0.14314063,-0.0117136972,-0.018064591,0.125055167,-0.174341777,0.050505572,-0.142933067,-0.396796027
94,0.888769818,0.795345233,1.29536287,1.15893533,1.12759835,1.07087916,0.829683128,1.08590567,0.979726454,1.03720895,1.00355963,0.912938952,1.03810921,0.946940546,0.852425426,0.965467121,0.627895839,0.486554625,0.551904164,0.618146573,0.351177531,0.0183759432,0.380777646,0.000935195339,0.2478425,-0.0652465355,0.0454285033,0.208397718,-0.047054175,-0.133305663,-0.387932404,-0.216497638,-0.249827778
95,0.867290271,0.794898259,0.780088535,0.974119991,1.05179043,0.910580843,1.20201252,0.935429352,0.57287176,0.794069364,0.721525997,1.05504048,0.62042289,0.721059838,0.936643195,0.598849255,0.84307292,0.667121083,0.53025446,0.319961464,0.331387638,0.400382454,0.246739597,-0.00699870115,0.460453753,0.0331178226,0.213919486,0.0433243448,0.0533306309,-0.249716288,0.061144582,-0.268797006,-0.122436877
96,0.728611886,0.953025311,0.819356001,1.05350434,0.926368916,0.679810437,0.72183638,1.08154202,0.88431245,0.627378373,0.743009127,0.835205524,0.843524204,0.530733259,0.724169045,0.597017366,0.671736218,0.687570716,0.387829282,0.431855567,0.397479753,0.168603499,0.20364624,0.589184959,0.0123237972,0.164957019,-0.343390379,0.041680858,0.134037119,0.00824117769,-0.0725447123,-0.287410914,-0.220588276
97,0.769370187,0.706751342,0.827189955,0.603966254,0.566674243,0.603151734,0.859516379,0.53821012,0.694028297,0.574352185,0.590779878,0.684637674,0.541199107,0.602089787,0.591701841,0.713910011,0.527841424,0.288268309,0.552148539,0.257735635,0.556966538,0.24012107,0.155770636,0.310026539,0.0737780694,0.0357736546,-0.0862580714,0.0424377077,-0.0327576224,-0.113286711,-0.160988461,-0.222860952,-0.169333426
98,0.232301092,0.606400376,0.707984979,0.836678262,0.769785601,0.748257889,0.594521971,0.563035319,0.355621535,0.920618337,0.640430338,0.493257995,0.406075764,0.666361387,0.511077936,0.651010146,0.548506965,0.688221293,0.648856932,0.50059349,0.458984982,0.272098018,0.35332333,0.304308012,0.124421507,0.238063058,-0.0941692861,0.0929205604,0.0099429462,-0.176975359,-0.0595131457,-0.0835554539,0.00609317939
99,0.576533396,0.565095498,0.432298507,0.678485579,0.539609659,0.258998835,0.661106179,0.698307202,0.558326909,0.4826151,0.463134614,0.486035444,0.457502339,0.404210845,0.365802781,0.371993461,0.43478823,0.472017106,0.522426056,0.507322269,0.384238187,0.303558641,0.574087618,0.10248023,-0.170771408,0.142703095,-0.175872696,-0.0976112327,0.192640995,0.146741477,0.0689944256,0.121333609,0.0565247443
100,0.40207935,0.594582044,0.404957497,0.508569122,0.523672085,0.511463679,0.337820307,0.381523423,0.315987003,0.340308874,0.0843159464,0.573900172,0.476874373,0.450911456,0.351710061,0.622135597,0.446337773,0.279727022,0.409588395,0.472133896,0.414370556,0.318371104,0.217920041,0.113284091,0.0844504931,0.266326164,-0.0963205307,0.0103210779,-0.267372793,-0.0694647009,-0.122420006,-0.142641451,-0.201543121
101,0.255571564,0.573163913,0.679220787,0.0972846136,0.496611164,0.564771419,0.28614837,0.298123693,0.41099828,0.451360714,0.113111908,0.55765539,0.517040894,0.382332511,0.685861803,0.401557698,0.637866183,0.624712066,0.728175038,0.319374381,0.258473705,0.453228175,0.451188217,0.244343142,0.247960686,0.219581906,0.200020199,0.166973656,0.116486918,-0.234273202,0.211232721,0.00524781885,-0.216354781
102,0.247427847,0.387576132,0.321744141,0.375656992,0.216298363,0.512423352,0.182860857,0.366900681,0.560179168,-0.033101522,0.347454802,0.414291039,0.209738462,0.429027815,0.459549769,0.281646954,0.739002178,0.377010332,0.719922126,0.226798479,0.653224308,0.164452595,0.353730942,0.220671417,0.168271033,0.108019846,-0.0952081886,0.0906414583,0.251913943,0.00643250435,0.108031096,0.298204076,0.142877231
103,0.324566161,0.385736054,0.252138448,0.492946478,0.327594854,0.184356965,0.283810749,0.306719506,0.33280721,0.15453308,0.398345275,0.272524364,0.410963658,0.558938654,0.581433819,0.644251227,0.503800255,0.490045662,0.687923995,0.597022587,0.463710574,0.640528254,0.364490818,0.0875099526,0.257290319,0.395906811,0.0973793065,0.0244094543,0.0928450718,0.122823289,-0.118049239,-0.313814056,0.00216762442
104,-0.210135082,0.259858814,0.287329689,-0.0328283885,0.283172872,0.12283521,0.272713016,0.14689882,0.319112996,0.334987725,0.425771174,0.686301838,0.368578563,0.3057997,0.366257008,0.392930648,0.209025374,0.471741367,0.519595074,0.684635187,0.645048315,0.355322033,0.473388065,0.386089364,0.282122562,0.252987139,0.082778596,0.0210281718,0.0609341561,-0.0681431443,0.159912509,0.00155900117,0.045971335
105,-0.0086176124,0.00113905491,0.255036148,0.26466226,-0.00627593403,0.423575806,0.366597478,0.0634483454,0.0148513775,0.302251899,0.178819849,0.538696232,0.306388272,0.324574955,0.380764525,0.458173273,0.358928664,0.429506559,0.348856115,0.381447001,0.34161887,0.405233757,0.334544494,0.299273094,0.227558207,0.0247459118,0.18023735,-0.140443799,0.26187881,0.0979778653,0.297552816,-0.0491750059,0.173794835
106,0.0741741097,-0.117559724,0.0196320975,0.0378731041,0.091580021,-0.121041506,-0.00752416603,0.0427744621,0.00589079408,0.0368183248,0.110748275,0.209690236,0.183142914,0.521885003,0.471508817,0.504679175,0.706891579,0.718195679,0.356021768,0.719976328,0.612440572,0.19954476,0.413961882,0.401804061,0.00834194779,-0.184364828,0.254297977,0.0786937491,0.237915675,0.14590684,0.00819311731,-0.0879637142,0.192949103
107,-0.132427045,-0.101382191,-0.247388037,-0.144908631,-0.125879841,-0.00722394067,0.22898056,0.202343503,0.0561387225,0.0642587715,0.0133556885,0.267431351,0.00639746612,0.301623821,0.302811447,0.663426201,0.576376255,0.477683515,0.59395725,0.281058713,0.388135809,0.403094704,0.189535638,0.588004642,0.196240772,-0.0820464546,0.136475439,0.169504979,0.359571378,0.184501535,0.12519305,0.0240141397,0.232094655
108,-0.0502318476,-0.0623234172,-0.138644301,0.159076616,0.124793863,0.000308251921,0.136660062,0.0731104812,0.410599461,0.059483577,0.305415794,0.0353823172,0.227402714,0.389938914,0.00590668832,0.568885279,0.411979094,0.60673018,0.12589157,0.542385486,0.413515376,0.488744934,0.376919316,0.428545568,0.189947544,0.202326949,-0.017599197,-0.06861044,0.00620511634,-0.0700233869,-0.0765845185,0.260476409,0.233912373
109,-0.190547045,-0.131383588,-0.202307774,0.00804640712,-0.231449106,-0.0077405583,0.0817383627,0.073867436,0.182463927,0.226491448,0.279246932,0.345665344,0.27851856,0.282352876,0.24695924,0.35640444,0.369475893,0.642679815,0.478551247,0.499272644,0.495618918,0.374595759,0.260410469,0.341447006,0.148748235,0.246501664,0.241771666,0.310151775,0.135853074,0.204501099,0.194314128,0.134679486,0.106318259
110,-0.420498966,-0.221495588,-0.37352533,0.162965399,-0.0381894695,-0.0143095766,0.0506961466,-0.118392061,-0.024704071,0.0727702011,0.15094063,0.279916897,-0.0131891493,0.312685985,0.377891066,0.301643358,0.585794495,0.424854441,0.323415909,0.534218746,0.519142337,0.451317936,0.454555719,0.525901031,0.318511195,0.168361718,0.268055359,0.283147097,-0.0116162519,0.429941175,-0.0160260308,0.18422328,-0.00603710947
111,-0.409742795,-0.366866856,-0.242947876,-0.192941989,-0.0490759685,0.109697931,-0.150011989,-0.132707026,0.184852067,-0.151893892,0.173843899,-0.00316052193,-0.000317640692,0.142887351,0.289341606,0.277998253,0.486822667,0.399117945,0.444719666,0.708487059,0.15508674,0.507373411,0.350438432,0.42191102,0.181509032,0.432965704,-0.152704014,0.253671664,0.23154257,0.123238678,0.180612524,0.040058384,0.380399136
112,-0.457798223,-0.223889467,-0.0608020702,-0.175574398,-0.294607725,-0.0748990227,-0.0725276745,-0.0208761602,0.315960895,0.104595985,-0.237830935,0.0142550907,0.0456960656,0.154298756,0.16638522,0.260652182,0.434245398,0.143251959,0.0852076319,0.26248834,0.250616912,0.331013827,0.330433946,0.103711438,0.14657228,0.358636285,0.356337108,0.203115673,0.200131819,0.182236366,0.207332134,0.556394714,0.483861198
113,-0.331799443,-0.50771392,-0.028794316,-0.258511297,-0.0630740004,-0.215040759,-0.159733539,-0.0696562872,-0.0190644901,0.148642551,0.069106485,-0.0930949495,0.319869831,0.0289703366,0.210211515,0.246234181,0.255178612,0.411924438,0.514948496,0.399074366,0.379017607,0.456370201,0.468308988,0.244096201,0.468897963,0.281198452,0.0285020661,0.086687249,0.174217825,0.0910166513,0.258241635,0.314465919,0.497259856
114,-0.702723224,-0.456370457,-0.0874203575,-0.144419875,-0.0576019508,-0.278653413,0.0363019731,-0.356126234,-0.109893917,-0.239609469,0.0897167963,0.0189986443,0.0486132474,0.302482814,0.174547435,0.0495767307,0.105953444,0.232070326,0.326193347,0.0905269851,0.311564815,0.0435324692,0.236586773,0.427646602,0.254108398,0.112596827,0.415412658,0.00587806503,0.182496862,0.315127924,0.324831311,0.23748498,0.524273764
115,-0.400173525,-0.0236900066,-0.205159373,-0.443268983,-0.285372708,-0.295102165,-0.273007863,-0.149417153,-0.422595505,0.0891349875,0.0178537843,-0.129167931,-0.192717906,-0.0328017628,0.323178828,-0.0601724595,0.129476144,0.182502815,0.209500307,0.254062453,0.0938997151,0.282281446,0.305219592,0.50616653,0.370910829,0.220128881,-0.0627281877,0.180397968,0.438674891,0.0723258832,0.178345023,0.259012451,0.262804814
116,-0.765375649,-0.501305843,-0.300632543,-0.380465081,-0.248961984,-0.2679496,-0.118382262,0.00807444106,-0.111326814,-0.397054526,-0.0904710013,0.0739227194,-0.058096779,0.0861862227,-0.154925427,0.439934958,0.160279573,0.262809565,0.0550449642,0.174209435,0.0118959172,0.108107554,0.106055314,0.269448192,0.286214225,0.145702057,0.183546093,-0.0403744745,0.220312436,0.0380083314,0.0781498896,0.248059191,0.334612531
117,-0.711988471,-0.402354613,-0.282920478,-0.444839389,-0.220933532,-0.258263668,-0.405981629,-0.00642993676,-0.008915375,-0.0253225516,-0.0359705365,-0.0919395391,-0.0073126683,-0.192741494,0.307111067,0.0418754547,0.126744396,0.13135941,0.275116297,0.278923833,0.059499464,0.210487005,0.0573021427,0.383743103,0.126178715,-0.00557146701,0.476830722,0.0680722708,-0.0907536033,0.348917071,0.00278572003,0.219396494,0.224420835
118,-0.555686064,-0.2334985,-0.541791901,-0.194104996,-0.275900254,-0.231780294,-0.174968874,0.0266933747,-0.334495307,-0.25105874,0.154299983,-0.25708269,-0.12897766,-0.198269078,-0.178609651,0.111091211,-0.0510229411,0.283539611,0.124766195,-0.109193348,0.317401705,0.365494095,0.0972494204,0.219021716,0.351347588,-0.00339509228,0.00692260821,0.292394973,0.378389344,-0.228682081,0.29654462,0.188869734,0.334947913
119,-0.588380586,-0.540925631,-0.539915066,-0.307559313,-0.324347326,-0.313443522,-0.0839663134,0.0903798061,-0.321442618,0.110634142,-0.361260683,-0.0536664398,-0.173285997,-0.0464742243,-0.255201024,0.0573999861,-0.0839630164,-0.122465284,0.0500378814,0.164545898,-0.0817191377,0.263145781,0.182293006,0.162616752,-0.0143288809,0.0713636345,0.0418417284,0.242914204,0.247459232,0.0958278671,0.330479178,0.290752331,0.270332411
120,-0.361327798,-0.343605326,-0.305967813,-0.271457763,-0.310044896,-0.281478452,-0.133455408,-0.153327192,-0.295821667,-0.130693204,-0.267900874,0.178623546,-0.0842465094,-0.062173461,0.140641798,-0.0924411652,-0.0587967591,-0.201982047,0.089410989,0.106269711,0.125567798,0.119092607,0.214790232,0.281430991,-0.146724343,-0.214224579,0.211646788,-0.0112033786,0.134385902,0.256087903,0.422843349,0.235541488,0.271869717
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,0.304608783,0.447245558,0.182405451,0.356305908,0.506333549,0.0491656379,0.0105654937,0.0838553479,0.0220774518,0.156573099,0.26774303,0.369276969,0.178206907,0.345033098,0.522829249,0.422357321,0.400034692,0.320233534,0.436106068,0.373467998,0.212891401,0.240943812,-0.0500629165,0.187101725,-0.036430241,-0.0516818845,0.0673314695,-0.122194824,0.0829708766,-0.104256546,-0.0281681218,-0.0442921018,0.0660533133
1,0.459268497,0.187424434,0.49704772,0.443686782,0.20664223,0.276221802,0.202481042,0.209039199,0.134646585,0.31493471,-0.0662397315,0.308161289,0.214754546,-0.0532181414,0.320980214,0.181326913,0.31756185,0.216488974,0.453191003,0.139283065,0.255447847,0.428684494,0.167088397,0.280287024,-0.0190524731,0.11649049,-0.243943226,1.01329257e-05,-0.0840647393,-0.0328769944,0.077743593,-0.0968853004,-0.218096771
2,0.271269761,0.369695031,0.553290235,0.233232253,0.557136708,0.0990598604,0.321169218,0.213727802,0.358685554,0.0809611216,0.17203557,0.126003732,0.22044919,0.241333522,0.227425182,0.219051814,0.339330806,0.196408263,0.472879621,0.280425327,0.544216282,0.363304326,0.00460769896,0.208108001,0.117940135,-0.0300097885,0.0748145509,-0.139342843,0.214724508,0.0522901862,-0.157753185,0.00787131825,-0.144726419
3,0.163190087,0.450047295,0.3776135,0.437976424,0.151777702,0.103306818,0.35893605,0.0631019357,-0.0174582837,0.259228841,-0.174311119,0.144558493,0.487659382,0.162146968,0.306269118,0.272905905,0.716476024,0.649585713,0.271690277,0.475752276,0.234368927,0.208671881,0.199929188,0.127300746,0.101050995,0.137875853,0.072346206,0.133796106,-0.184733032,0.104641338,-0.0251186191,0.211412907,-0.268509655
4,0.00968538162,0.132064452,0.324420034,0.207228981,0.269433477,0.439905696,0.10109431,0.0173788403,0.276440545,0.104864374,0.107653807,0.283142282,0.427737437,0.515576335,0.315720975,0.301162577,0.389302762,0.42774616,-0.0356320365,0.310488426,0.787751568,0.458209652,-0.122460569,0.524072216,0.220253634,0.0358426436,-0.0957317654,0.0359591385,0.0975031704,-0.0152354445,-0.229758619,-0.327792995,-0.0540002625
5,-0.176991466,0.113272595,0.210913168,0.124592699,0.192752482,0.150938025,0.546030471,0.156405621,0.0470815489,0.0543607809,0.147607885,0.214420192,0.117363843,0.504913093,0.324827658,0.272618003,0.599552096,0.43172715,0.628451052,0.414456251,0.357437608,0.524391896,0.231293285,0.123294401,-0.129874335,0.0365182275,-0.0119285283,0.0658413287,-0.155266611,0.0366603885,0.00419640591,-0.0268213214,-0.152414864
6,0.208355584,0.221107389,0.108176013,-0.106984297,0.0520459975,0.148016328,0.155565323,0.269939007,0.431387364,0.406854493,0.0423309168,-0.0542235155,0.0840558731,0.147795867,0.628118944,0.504450356,0.411745309,0.589960027,0.222566142,0.395300476,0.494265698,0.669656585,0.34399521,0.208149219,0.0140355606,0.0987058021,0.0929865661,0.266660928,-0.232033652,-0.138495862,-0.230160265,0.0466944182,0.179069723
7,0.0705437166,0.21852373,0.167003347,0.256165809,0.195222783,0.149420332,0.178121766,0.252029522,0.368513743,0.183798091,0.0796991502,0.125247006,0.270824648,0.179297448,0.424467371,0.427983307,0.573122781,0.441242728,0.537297607,0.179221476,0.505675961,0.363997358,0.188285068,0.254808079,0.216377787,0.442604494,-0.0381781411,0.0284700564,-0.0841592294,-0.1071894,-0.0551286783,0.040659939,-0.104742345
8,0.0877844289,-0.0339555535,-0.200727826,-0.154378157,0.152839621,0.00702849909,0.364089833,0.0759030262,0.0503879658,-0.0773844978,0.202459281,0.112213829,0.16034597,0.430692594,0.653999631,0.216655541,0.560482902,0.323980325,0.393935836,0.476386981,0.299133535,0.0962345392,0.36284842,0.162641671,0.173290239,0.257253415,0.213811404,0.276990227,0.176404023,0.114324615,0.141794121,0.21937507,0.154376533
9,-0.13655803,-0.0949923284,-0.0384858272,-0.145216304,0.167161239,0.0512231562,0.0653068526,0.195270514,-0.0933898405,0.00246600055,-0.0207139007,-0.0365180075,0.0128461796,0.373444244,0.189597113,0.291957466,0.469897783,0.565854026,0.463024431,0.484546186,0.458470511,0.338690634,0.158401371,0.419401255,0.368660611,0.11364421,0.104306313,0.296940001,-0.0435378596,-0.0654785799,0.194632148,0.346650046,0.344526548
10,-0.218932212,0.135331713,-0.206923738,-0.100651681,0.256663396,0.122270509,-0.0456704347,-0.0261074319,0.162091327,0.1810347,0.083176048,-0.223718826,0.119988282,0.149124597,0.345649392,0.292781615,0.682162646,0.36248019,0.684431843,0.49783323,0.394315576,0.341863625,0.19084247,0.281659718,-0.00553190338,0.2937607,0.135360071,0.154223813,0.335114249,-0.051599866,0.354005854,0.296832686,-0.00265954771
11,0.0710031585,-0.110343621,0.0189391894,-0.105677295,-0.0717843893,0.228324463,0.0921990756,0.0850416421,0.100906037,0.117319542,0.249526726,0.160962741,0.0300472322,0.254138094,0.3085144,0.302038959,0.411349664,0.449194147,0.609708405,0.261732395,0.707548092,0.523428113,0.310273392,0.13512202,0.301138532,0.403179338,-0.0467350037,0.210051408,0.0135221648,-0.106157121,0.126344712,0.0178384815,0.301005074
12,-0.193818855,-0.143994651,-0.116885467,-0.106022288,-0.0657952246,0.164876276,0.0540843957,0.158257885,-0.0595730537,0.197783342,0.0319043407,0.0857681247,-0.0696025084,0.209822887,0.20186083,0.335551323,0.222522545,0.401166168,0.260166889,0.166169098,0.315821111,0.464629104,0.288254664,0.547016179,0.117596456,0.386641008,0.577258464,0.38193258,0.113702796,0.258810642,0.197211221,0.355209944,0.11451961
13,-0.463525006,-0.31844378,-0.263835098,0.0805522481,0.0448876695,-0.118725706,0.0937572658,0.265972023,-0.199221053,0.224627344,0.105566385,-0.0857327861,0.123670813,0.201642198,0.18707466,0.272530863,0.187263265,0.255361334,0.445884682,0.302664545,0.594467329,0.440277198,0.194470477,0.202535648,0.192750766,0.0179372061,0.099109507,0.091548227,-0.113718228,0.228056418,0.293332967,-0.0605781052,0.184080832
14,-0.354252008,-0.376092626,-0.247024839,-0.246801796,0.0944999589,0.0797436403,-0.112842532,-0.00233740215,-0.126842042,-0.217408647,0.0546108039,0.0518937689,-0.00633537331,-0.0228624558,0.0577713179,0.287292183,0.124196221,0.512612157,0.361818308,0.288006148,0.336772494,0.396310281,0.280943194,0.234695661,0.251056035,0.244959638,0.130477632,0.173683896,0.415478672,0.105257755,0.291258604,0.513010454,0.145078245
15,-0.316684582,-0.420309562,-0.429221231,-0.154469044,-0.206899589,-0.0139666009,0.0861918029,-0.134449967,0.192709259,0.297448695,0.0324923194,0.0448783574,0.200815925,0.130448474,0.151288511,0.184366921,0.513113994,0.463987039,0.295264821,0.437432757,0.305959242,0.14920574,0.495020443,0.0935027371,0.229003089,0.148774428,0.270190124,0.335788732,0.388641021,0.168004136,0.194377632,0.199627262,0.466852491
16,-0.410019184,-0.369344142,-0.357786184,-0.167499431,-0.120057537,0.097455234,0.0183775033,0.0470903434,0.0639140476,-0.0777671172,-0.092396592,-0.0371556989,0.00185062713,0.0303397994,0.0785020546,0.0401668323,0.297626354,0.25399913,0.452636646,0.414097721,0.367336019,0.332184596,0.0888835075,0.308953232,0.12936036,0.118829886,0.48071206,0.154063577,0.109115818,0.431700869,0.217308981,0.359480091,0.406587978
17,-0.435903179,-0.450329304,-0.130940402,-0.514937552,-0.195014683,0.0393481279,-0.234562079,0.0413375423,-0.114821843,0.367674334,-0.0452506223,-0.0687257868,-0.157517657,-0.0310159383,0.0918640069,0.273542092,0.311052489,0.326471292,0.600262389,0.469626794,0.256762855,0.389688637,0.281081303,-0.0849376963,0.168817895,-0.047370832,-0.0338094358,0.251838734,0.257222637,0.319265334,0.152761943,0.329475103,-0.0566142193
18,-0.502933048,-0.249318652,-0.382781984,-0.206675615,-0.0589412142,-0.211643335,-0.0747361501,0.147809056,0.106346456,-0.257634951,-0.107208191,-0.0666526205,0.0552929003,0.0547159131,0.0697298124,0.296920298,0.190921463,0.46537386,0.299975561,0.189778985,0.349544536,0.18927046,0.403948765,0.364970306,0.322147461,0.112011559,0.122464684,0.153956611,-0.0735823813,0.043877093,-0.0569689077,0.404218238,0.327204833
19,-0.363532307,-0.341233525,-0.463683768,-0.46671892,-0.0619320371,-0.238014001,-0.252429778,-0.214930204,-0.0634298501,0.0393083738,-0.0862136904,0.0368865975,0.27567669,-0.0352149544,-0.262936533,-0.0263326402,-0.0125195881,0.182266846,0.102283332,0.261836477,0.350227578,0.0571124517,0.470860731,0.0600284147,0.0499445426,0.184242308,0.122646505,0.292300883,0.0910636555,0.277121655,0.594957178,0.358125084,0.412956168
20,-0.36516297,-0.313239683,-0.621789023,-0.325533618,-0.252456149,-0.0341920269,-0.200880568,0.183260343,-0.0238499652,0.0612401882,-0.0107374114,-0.0967388659,-0.0675788687,0.0364963944,-0.0467149969,0.143193393,0.288530282,0.0864168612,0.358288123,0.175641975,0.0143997457,0.0173232307,0.135437943,0.105732055,0.0226111429,0.0712685357,0.00254779,-0.00861062192,0.179975143,0.210043422,0.239026556,0.151668709,0.285375731
21,-0.661118743,-0.365048627,-0.120471522,-0.453865248,-0.336162821,-0.308731775,0.0682013582,-0.161735814,0.169039667,-0.0658980039,-0.10444796,0.045285117,-0.0975444619,-0.238750941,-0.0164989111,-0.0751644341,0.0721233233,0.0596734063,0.181729717,0.239222229,0.121330696,0.257449573,0.403459255,0.13228519,0.230719053,-0.1055304,0.280209111,0.00755700654,0.153388001,0.0478079911,0.40464591,0.0477210501,0.100129841
22,-0.246324479,-0.482512587,-0.273722198,-0.257631878,-0.263597946,-0.230566335,-0.320564787,-0.225980226,-0.0188798879,-0.184434445,0.0412213191,-0.0515218933,0.140010883,-0.00212674556,-0.181433528,0.197881938,-0.229824029,-0.0379384454,0.00550344678,0.0958673093,0.166155562,-0.0166685472,0.119453453,0.173604803,0.13961716,0.0859251743,0.305302263,0.18326367,0.0091514308,0.309936843,0.340617791,0.527119119,0.351928425
23,-0.316762396,-0.263038242,-0.547439119,-0.30062259,-0.229608412,0.180021019,-0.199675013,0.00386754404,-0.035530209,-0.0742993502,-0.028523588,-0.0569884629,-0.00768997485,-0.0752626481,-0.0623469232,-0.0616447692,0.0777583217,0.148515357,0.0635810243,0.23355228,0.0394271211,-0.139358983,0.0609877625,0.391701788,0.353422539,0.121569324,0.509383253,0.244281326,0.00553390076,0.195244247,-0.207970984,0.152762578,0.0122024473
24,-0.47634293,-0.226648129,-0.241760537,-0.0584789683,-0.269410402,0.0317226916,0.0773022951,-0.0402235252,0.0216405476,0.0168761564,-0.125075579,-0.150197848,0.141868717,-0.0292311976,0.0425530084,0.0150945649,-0.00021413462,0.0340723711,-0.0139814881,-0.100813347,0.208148906,0.155830671,0.111073746,-0.0920067467,-0.168168916,-0.000384489236,0.0345281265,0.173929485,0.261701108,0.20330711,0.176427486,0.41769391,0.428280524
25,-0.130917891,-0.212256265,-0.0855763837,-0.0797738812,-0.146981741,-0.12850652,-0.252273616,-0.0423040193,-0.230687721,-0.138342844,-0.0842106996,-0.0524839398,0.0628582051,0.00148020312,0.195047884,0.0469151182,-0.347911552,-0.141661077,0.168424357,-0.109917954,0.0051955391,-0.00555072227,0.129760171,0.0243823337,0.100292011,0.268335384,0.105985079,-0.169515445,0.0184855428,0.0886599222,0.355230712,0.349582848,0.321703224
26,-0.284251573,-0.291564846,-0.193671579,-0.233035811,-0.0769810078,-0.172780754,0.0356426515,0.277338118,-0.0606722665,-0.00695197834,0.262567801,-0.144924474,-0.0647143983,-0.00365430332,0.0518961005,-0.238045153,-0.418950858,-0.214243961,-0.168296239,-0.166107628,0.0650927923,-0.120310626,-0.0033704225,0.0995222199,-0.125338606,0.0588766336,-0.0158669102,0.138467985,0.0672115313,0.211671735,0.239725835,0.1268946,0.342652009
27,-0.204582001,0.00260119435,0.173933326,0.0801685456,0.238384623,0.107427189,-0.0875281687,-0.0431516959,0.116866923,0.216544885,0.46816876,0.332340503,-0.190546402,0.116249352,-0.00597244215,-0.255117343,-0.0604771071,-0.16679936,0.0770510136,0.0265867634,-0.0812220525,0.320536187,-0.0778026079,-0.00353131632,-0.0343908268,-0.0127571055,0.0848012563,0.175206328,0.0645790009,0.0412916166,0.193448941,0.29157508,0.314668138
28,-0.0480234947,-0.212575171,-0.262857319,-0.081161637,0.118254137,0.142976117,0.117166474,0.0473479752,0.232818415,0.184773505,0.0325621408,-0.0645208571,0.0170585583,-0.151852708,-0.0478477089,0.0713872475,-0.30923463,-0.242391939,-0.0833318296,-0.253015893,-0.183205067,-0.300099025,-0.0842271389,0.143922192,-0.055827117,0.0885917662,0.154983882,0.110823958,0.0987521501,0.00507348629,0.108152633,0.0567780373,0.353759255
29,0.0430566764,-0.146982901,-0.0166225606,0.0682337547,0.218929533,0.0814438365,0.247142678,0.205422974,0.190662095,0.356854625,0.287263645,0.0578806834,0.265227533,0.281882087,-0.350880888,-0.0890393437,-0.317242435,-0.595951024,-0.199004557,-0.0811343085,-0.181958144,-0.199475977,-0.0792969699,0.0224496214,-0.19978669,-0.0993305957,-0.131334215,-0.0525591917,0.1411145,0.179195727,-0.0123459805,0.0967434018,0.00967265326
30,0.0939561058,0.122168538,0.0713521637,0.542137532,0.311731106,0.30109574,0.324966019,0.438638153,-0.176564978,0.358146739,0.298827827,0.206403902,-0.0358656716,0.0636962269,-0.0215745618,-0.11166044,-0.23542291,-0.293047393,-0.121487965,-0.193169887,-0.187003526,-0.202153707,-0.144965208,0.193803921,-0.113426857,-0.0513493547,0.211199387,0.193993464,0.0749400406,-0.0705013653,0.0600112209,0.10492636,0.257476195
31,0.0800222323,0.3951339,0.616078641,0.50008095,0.482524745,0.519292065,0.661315255,0.506982805,0.502791753,0.530758797,0.228728401,0.266060023,0.254904484,-0.0160544984,-0.142072722,-0.00567402042,0.0273719651,-0.0895243339,-0.326991997,-0.249328029,-0.253386783,-0.310280644,-0.0851872796,-0.240988777,-0.21066998,-0.114570369,-0.29406065,-0.106898161,-0.107916842,0.0352186707,0.0323610703,0.0794600771,-0.00931984162
32,0.238761157,0.588561414,0.407973903,0.547872402,0.50488756,0.642700847,0.73168379,0.803122903,0.623906898,0.511860302,0.268274813,0.458035566,0.239993702,0.139843817,-0.169839955,-0.0887621006,-0.00518984412,-0.368507935,-0.0935788102,-0.394851406,-0.142150493,0.113497454,-0.0964344982,-0.0416397832,-0.0555231242,-0.146908805,0.0768851035,-0.369392741,0.125413875,-0.0409359793,0.165563548,0.0285859327,-0.0633852136
33,0.606655338,0.573446003,0.696057879,0.604717586,0.760656242,0.742371257,0.740194826,1.02867189,0.758258856,0.770642309,0.479284554,0.63121207,0.310178277,0.0182043176,0.165141221,-0.249261384,-0.216896101,-0.152140838,-0.356033588,-0.00499561459,-0.493494265,0.0897341355,-0.247050448,-0.137937878,-0.262711042,0.138421785,-0.137059093,-0.102607001,-0.123990935,0.175353088,-0.00975922706,-0.129422814,-0.0648303087
34,0.280063219,0.673598558,0.721222905,0.469519418,0.707006448,0.735010469,1.11256852,1.03470728,0.957127734,1.13590123,0.918764054,0.501616668,0.588145514,0.372717148,0.215204233,-0.0344097339,0.000581705174,-0.472731624,-0.467912742,-0.418805541,-0.0056038113,-0.287969757,-0.23675763,-0.0321211871,0.208418219,0.0105048696,0.0671438796,0.0179475157,0.0616263092,-0.0425145467,0.167247457,0.0802744976,-0.0113697365
35,0.848473726,0.739805477,1.05279725,0.811770143,1.01845687,0.929098454,0.909666605,1.20194526,1.17320261,1.1655452,1.05652748,1.10270128,0.95047168,0.451477792,0.0709824261,0.182166274,-0.143147999,-0.122886268,0.121618287,-0.365934779,-0.225553842,-0.443132719,-0.192495876,0.0610704714,-0.49868155,-0.0459457722,-0.0673186185,-0.0805938574,-0.00748217592,-0.0973297138,-0.0405278757,0.0986542468,0.0296493089
36,0.49578016,0.684270941,0.956657064,0.867382497,1.51094459,1.14851875,1.67759279,1.29263535,1.24125082,1.28760183,1.24245518,0.887115829,0.921274493,0.709095635,0.592202742,0.416149505,0.293152396,-0.179372687,-0.0935940763,-0.403767474,-0.272869211,-0.335673718,-0.173739728,0.123287715,-0.490235715,-0.212114577,0.0436070618,-0.301228084,-0.0797081925,-0.217257975,0.34459717,-0.00467767763,-0.215904697
37,0.77690482,0.828573884,0.889820907,1.26567112,1.44731746,1.5006439,1.54553297,1.60626717,1.28875832,1.54838004,1.49373774,1.15545697,1.22175707,1.01294643,0.426998877,0.294211819,0.131983846,-0.0386327688,0.0865994089,-0.166796598,-0.0898630006,-0.104122966,-0.123821937,-0.236806233,-0.0959789338,-0.229851616,-0.0818842214,0.0521620464,-0.038265046,-0.0488165931,-0.161964066,7.99484965e-05,0.0556493478
38,1.02145048,0.869082469,1.13271818,1.50789162,1.47798559,1.64373543,1.66788262,1.69100913,1.67870468,1.66429565,1.7388962,1.48806003,1.22987238,0.978069777,0.509679686,0.623748159,0.447735036,-0.0343038081,0.077898609,-0.065854757,-0.0981056038,-0.252736704,-0.275543718,-0.284848706,-0.0199497032,-0.191588293,-0.36908643,-0.162134606,0.0701264365,-0.144501009,0.185876118,-0.0311287328,-0.249621727
39,1.17065496,1.07293924,1.12362544,1.70743794,1.60275392,1.73939975,1.86581751,1.79489413,1.89435911,1.88323603,1.9315078,1.73245766,1.40891679,1.06755924,1.01833684,0.871269374,0.619663591,0.450059078,-0.0595804532,-0.221533555,-0.206237832,-0.221242005,-0.22822121,-0.0572755247,0.0178171063,-0.10378529,-0.113567467,-0.203704579,-0.122033588,-0.0292945369,-0.16376186,-0.205829679,0.192141637
40,0.914165953,1.25450246,1.38124056,1.608833,1.54772299,2.02868838,1.78483249,2.23461641,1.96781267,2.0161119,1.63264108,1.86602851,1.78638662,1.34603104,1.33948455,1.05482075,0.671052256,0.289651149,0.171292321,0.0337792966,0.128042412,-0.339560943,-0.227964907,-0.148528793,-0.149509229,-0.469001169,-0.0675750428,0.2182123,-0.0891713544,-0.0633279441,-0.345802646,-0.25843665,-0.182363957
41,1.1519536,1.24455593,1.2786884,1.55718056,1.88994519,2.39920295,2.09342912,2.08087862,2.26129107,2.1593408,2.22228992,1.82455708,1.91916716,1.37461566,1.33409812,0.994976625,0.835056491,0.473122615,0.289656785,0.0435144832,0.0312724414,-0.0482666551,0.029842497,-0.0995683792,-0.0709553323,-0.239195538,0.00408688608,-0.145573777,-0.0686921082,0.017987574,-0.300783361,-0.315057973,-0.191699205
42,1.39941166,1.53720953,1.57059677,1.63944189,1.97170389,1.79718301,2.10932698,2.16668727,2.36066969,2.52475719,2.34447773,2.05621381,1.67261143,1.90902526,1.35972307,1.14329005,0.973415841,0.268437079,0.245092186,-0.10314256,0.143784165,-0.294720928,-0.197284699,0.175067603,0.0858298415,-0.0302207034,-0.113944208,-0.0769572391,-0.063060252,0.0250655143,-0.312047906,-0.250294119,-0.301115917
43,1.14234644,1.2335012,1.46009995,1.58947041,2.17860861,2.09507018,2.17719563,2.51061787,2.19806576,2.41655695,2.45225961,2.34402339,2.18312331,2.20092114,1.60544421,1.16164372,1.08231201,0.567611762,0.619485842,0.225187304,-0.124009333,0.113064697,0.0105089688,-0.289004102,-0.311321662,-0.392744351,-0.218653289,-0.144406027,-0.0979750764,-0.0787844881,-0.150485102,-0.255696972,-0.440751101
44,1.06337676,1.42810746,1.31890028,1.46755926,1.83389578,1.92762146,2.33554071,2.41832835,2.41748688,2.84147521,2.55554391,2.37396569,2.31369704,2.00699704,1.75286034,1.39691198,0.995087972,0.945491175,0.630173741,0.460172275,0.256353128,0.00721423508,0.0463729921,-0.321265816,0.108738338,-0.0975853056,-0.0807100306,0.212505624,-0.133601775,-0.158614675,-0.302501174,-0.211744583,-0.375895565
45,1.21851126,1.30782497,1.30582189,1.64857567,1.94175164,2.36254598,2.08950193,2.53768037,2.33199129,2.65911667,2.83320735,2.49279948,2.36539461,2.29815608,1.63662767,1.62849513,1.26853491,1.1563246,0.693726964,0.620818067,0.0788226809,0.10569385,0.0834476261,-0.0928458949,-0.249085139,0.0920260687,0.0758169659,0.00276863321,-0.0786079091,-0.185440306,-0.516854659,-0.20383152,-0.3486275
46,1.12918196,1.35049186,1.43764356,1.62906822,1.83861594,1.91257651,2.19400898,2.34817054,2.28006272,2.61013045,2.6047378,2.44273841,2.22216307,2.21874914,1.94782738,1.74697468,1.45540657,1.19817897,1.14367611,0.646839082,0.363125717,0.339338377,0.012618084,0.0604844587,0.140336809,-0.208219303,-0.0243148851,0.207150166,-0.143511602,-0.146473495,-0.320014079,-0.399036107,-0.343577555
47,1.01489479,1.05598316,1.36508904,1.42347927,1.79023457,1.90003958,2.12765312,2.26836021,2.38639399,2.45663685,2.74303739,2.78143261,2.41644251,1.83758586,1.76352794,1.73105243,1.50691039,1.08125262,0.776878792,0.70888448,0.419586227,0.163811589,0.162918536,-0.00569256735,0.104921545,0.0788940235,-0.0258313117,-0.100405167,-0.166836728,-0.146131344,-0.207489105,-0.280625224,-0.192570026
48,1.10758735,1.41674867,1.12264417,1.47896383,1.85673664,2.02315618,1.85487973,2.03288347,2.32161394,2.45355298,2.49295911,2.30814001,2.41745134,2.21737205,2.06604667,2.04623366,1.49475091,1.2572441,0.879186762,0.634067978,0.469114957,0.286008756,-0.00540608401,0.223968506,-0.125768964,0.185202591,0.0522160209,-0.262846155,0.0340602878,-0.198589636,-0.19757362,-0.292172694,-0.16228619
49,0.937128367,1.20450066,1.09544338,1.19999669,1.53680647,1.93154715,1.63488396,2.18172268,2.3309245,2.43505654,2.39261208,2.46216349,2.35299018,2.10830569,2.10104257,1.59624731,1.47201913,1.28172903,1.21268846,0.868011209,0.641704,0.322250465,0.258138124,-0.0274344082,0.0493172011,-0.0120459089,-0.23942376,-0.156517152,-0.18326005,-0.238567169,-0.106031662,-0.209452661,-0.529279528
50,0.717405046,1.00850327,1.30300769,1.21492145,1.52999447,1.32284888,1.70884692,2.12299723,2.40746373,2.184613,2.28954073,2.3105045,2.41927404,2.13390492,2.23776446,2.0157691,1.81398813,1.37479832,1.08519019,0.937654801,0.731874364,0.500088715,0.310089613,0.301988422,-0.162003625,0.121350528,0.0769566319,0.214044408,-0.0167416369,-0.269410173,-0.188951673,-0.315251293,-0.284387124
51,1.12922168,1.19526532,1.05056283,1.10252471,1.16470978,1.25025392,1.60954762,1.60822651,1.76538849,2.26248096,2.07476816,2.41094046,2.10022493,2.18967284,2.05592333,1.8481831,1.53900206,1.34540457,0.9594179,0.866602809,0.610692423,0.464624899,0.25860546,0.39530746,-0.0361112996,0.106555863,0.0744388644,-0.195369931,-0.199562348,-0.0508857874,-0.114978486,-0.530375127,-0.526895596
52,0.730659637,0.894171391,1.05673964,1.01256825,1.1699521,1.56207156,1.66627806,1.63112518,1.90099282,1.89170689,2.20113678,1.9612607,2.14967946,1.98958704,1.90103816,1.83685348,1.62140634,1.49383671,1.2021557,0.814604508,0.802690569,0.38632287,0.425193056,0.353249501,0.185659373,-0.167715255,-0.210979262,0.188325366,-0.166956793,0.0467737394,-0.210394889,-0.403817024,-0.24456459
53,0.782332997,1.05833408,0.950888101,0.943924902,1.14580105,1.48394783,1.15668297,1.46478355,1.59836529,1.41316624,1.91880117,1.59359285,1.94600813,2.06383306,1.7892027,1.84292,1.74038594,1.37752989,1.13748393,0.729261871,0.546158034,0.174174839,0.143645299,0.0277767384,0.145402426,-0.0212539974,0.0294442056,0.26261738,-0.0135450462,-0.242274673,-0.187589036,-0.252578563,-0.273431401
54,0.748962325,0.936562795,0.85119136,0.835734566,1.35394677,1.40843758,1.39191428,1.17784231,1.28227512,1.57976875,1.38577041,1.63643828,1.61156836,1.4306211,1.63503496,1.58179295,1.50675782,1.27368333,1.05964344,0.919125431,0.571802521,0.581404769,0.304086634,0.23087831,-0.131051079,0.312444059,-0.0655672363,-0.0864846001,0.0170494325,-0.0541024545,0.0847003029,-0.3338912,-0.304836875
55,0.873085298,0.958256256,0.718098359,0.816103071,0.761882473,0.678973295,0.580793047,0.986849238,1.10241561,1.53324061,1.20050166,1.51524883,1.64073153,1.77756769,1.68933624,1.59230648,1.49017072,1.2223789,1.06756709,0.561362504,0.421282626,0.726686039,0.523610794,0.490188432,-0.190274456,0.107886364,-0.0962491656,-0.0862258722,-0.180975977,0.0350437395,-0.230661824,-0.478361186,-0.334274268
56,0.467006947,0.418547316,0.548018094,0.7059487,0.754742766,0.693519851,0.629381166,0.852070194,1.03968362,1.09501584,1.25530431,1.17704492,1.26084536,1.36214427,1.31447425,1.4159487,1.37061525,1.12012179,1.18061559,0.85979945,0.720097138,0.420367803,0.187579636,0.250769228,0.179427243,-0.0238174233,-0.122704251,0.0930419912,-0.202573348,-0.0112591734,0.0973055866,-0.365584702,-0.260045276
57,0.539023024,0.634172705,0.55423634,0.334636167,0.757096609,0.877841588,0.661454341,1.15828265,1.12041946,0.850022553,1.0584555,1.31157818,1.33047282,1.23900538,1.24425216,1.18824727,1.17539246,1.03840716,1.32707813,0.775123252,0.702674138,0.254628065,0.356021262,0.153584353,-0.0504158917,-0.0875225891,0.0368031627,-0.0431185481,-0.142346348,-0.35551772,-0.120504452,-0.601974963,-0.15675996
58,0.523492477,0.594122899,0.341880285,0.7293402,0.767909667,0.541225121,0.952336978,0.764315417,0.737247812,0.96908078,0.694321923,1.05590999,1.21897174,1.31320687,1.08763505,0.955506733,1.02624613,1.05705558,1.00373549,0.657258344,0.47098872,0.69236606,0.335613422,0.0425386725,0.303602748,0.00495242674,0.0543733488,-0.288076419,-0.0182129708,-0.0490316517,-0.190640006,-0.103499462,-0.330325438
59,0.400624666,0.416908295,0.432944794,0.307284617,0.587593447,0.647967724,0.483842138,0.888318943,0.581828808,0.529423121,0.83788979,0.852192904,0.911574031,1.02695637,0.861196474,0.93878208,0.90270171,0.818502263,0.756489517,0.56743743,0.385762194,0.251777268,0.214814786,0.134454657,0.328799465,0.0500842087,0.0375682824,0.00208265355,-0.0329586846,-0.00114410938,-0.0536068369,-0.298034537,-0.181978748
60,0.493004005,0.626904443,0.321428593,0.382432512,0.305602688,0.39339327,0.463043632,0.446942267,0.614731149,0.495937953,0.654276498,0.571533294,0.879073008,0.703584433,0.890741169,0.779639648,0.876956926,0.855476506,0.397559911,0.561173443,0.690899653,0.139673596,0.344420641,-0.0256972686,0.0424561631,-0.143402108,-0.145406351,-0.0670451396,-0.141545669,-0.188515178,-0.244664578,-0.0725005783,-0.257100802
61,0.421504983,0.39895918,0.434371003,0.722270531,0.31838692,0.185248926,0.691137454,0.417933249,0.289882142,0.336457306,0.482202102,0.32051085,0.588728807,0.413873888,0.636939164,0.732709956,0.684363946,0.767724194,0.654554823,0.389176317,0.391456265,0.393972584,0.3417868,0.147651459,0.244860246,0.0154003083,-0.190415598,0.00692834046,-0.440942754,-0.342568815,-0.0870680931,0.168950551,-0.4238781
62,0.409094955,0.237053981,0.578981715,0.376307038,0.316545775,0.394724703,0.239271692,-0.107727214,-0.00974936441,0.339162805,0.213967738,0.297595161,0.598959871,0.209124951,0.663521303,0.821201418,0.668726822,0.270877979,0.479189241,0.402368755,0.461606497,0.283301817,0.210087689,0.102670503,0.00330845823,-0.359144891,0.0894526058,0.0121246731,-0.0667133333,0.084368522,-0.109145231,-0.260423712,-0.0632697559
63,0.430314723,0.308483849,0.484480211,0.352810429,0.124211135,0.100177035,0.147258311,0.197406626,0.219637018,0.0432079474,0.140079042,0.280407904,0.226694548,0.350613465,0.521180672,0.376667607,0.496116484,0.412330366,0.584030734,0.0789603587,0.35354495,-0.0401647051,0.0793416436,0.111019414,0.159923717,-0.0752162084,0.030625764,0.0138321961,-0.203039788,0.0113031699,-0.10476934,-0.000587116538,-0.0853115872
64,0.0846743835,0.200847285,-0.0432762636,0.322038194,0.211913774,0.151908155,-0.117656417,0.16468011,-0.0111757448,-0.166519395,-0.259370981,0.0523143572,0.157652331,0.125733762,0.566812152,0.234782408,0.283596366,0.197704281,0.118814973,0.236497654,0.445445983,0.332664369,0.15851044,-0.131913488,-0.131440827,-0.0729487675,-0.0501804824,-0.191863803,0.035860329,-0.286757512,-0.0580342886,-0.307783148,-0.263847663
65,0.0572564191,0.00491418312,0.148679339,-0.0810287413,-0.0235052917,-0.13587658,-0.26542196,-0.358084354,0.209667231,-0.45048442,0.0260259238,-0.0665424282,-0.0906040037,-0.0644799623,-0.171273308,0.119058184,0.205939039,0.263064212,0.556349756,0.167478018,0.0592346924,0.0800445656,0.0568125933,0.139811313,-0.0864160301,-0.0657629143,-0.0998895498,-0.143011636,-0.0707481799,-0.050481909,-0.0896628367,0.183652762,-0.014992383
66,-0.0605263546,0.108141415,0.0900744488,0.0986480373,-0.231248107,-0.306535205,-0.338487614,-0.0709749574,-0.091727485,-0.122544039,-0.33108677,-0.164516802,-0.0432353129,-0.183944763,-0.170815683,-0.204501267,-0.0682705517,-0.03956103,-0.0707575357,0.0223972101,-0.0265337272,0.0477494274,-0.161095087,-0.389394208,0.0144698933,-0.189644042,-0.195264322,-0.187233403,-0.15017928,-0.130905608,-0.103963803,-0.180995601,0.105570262
67,-0.383031089,0.171532492,-0.128558805,-0.20457626,-0.0327896947,-0.185860349,-0.124138079,-0.259708712,-0.544067557,-0.412307165,-0.356153996,-0.0289940873,-0.42967518,-0.543643045,-0.247940471,0.0853343993,-0.211514962,0.000425059895,-0.330641535,-0.0701497622,-0.221525232,0.067391536,-0.118485891,-0.248361204,0.0429017434,-0.200429209,-0.224688865,-0.341145642,-0.112041354,0.0085841449,0.0799252931,-0.113723161,-0.178028336
68,-0.247231421,-0.11410658,-0.0486196319,-0.110824581,-0.111443814,-0.244197566,-0.285345983,-0.458613552,-0.510893645,-0.701983515,-0.236832366,-0.471170887,-0.519062073,-0.506541615,-0.736038914,-0.254128057,0.0611306479,-0.252115132,-0.269295945,-0.119697087,-0.320553638,-0.422024665,-0.382364652,-0.0827652543,-0.0305533715,-0.441770907,-0.46793149,-0.179274855,-0.19814741,-0.166307817,0.0680485929,-0.0616246817,0.0816440536
69,-0.412271601,-0.249672631,-0.305308735,-0.319349422,-0.285029292,-0.567743592,-0.560327242,-0.664183879,-0.473271315,-0.553877396,-0.614341246,-0.25618991,-0.870880433,-0.582925975,-0.809866739,-0.583592705,-0.453586591,-0.287919351,-0.473821125,-0.266999558,-0.464059276,-0.286275731,-0.229209453,-0.280425783,-0.186966012,-0.437367331,-0.375348026,-0.176663931,-0.132840068,-0.281224565,-0.258268548,-0.0552754465,-0.125908491
70,-0.331576165,-0.275236659,-0.514061978,-0.361750095,-0.521908486,-0.412577333,-0.768126981,-0.565244781,-0.928601084,-0.697962838,-1.07865117,-0.854026967,-0.918498568,-0.735020939,-0.906525959,-0.598276341,-0.693218673,-0.761850658,-0.664346998,-0.382995769,-0.385103236,-0.432808611,-0.303556939,-0.0926615409,-0.434802589,-0.222480154,-0.409311283,-0.175209536,-0.173625853,0.0627234822,-0.311167669,-0.17960135,-0.142465165
71,-0.217863874,-0.375741239,-0.326488961,-0.627620217,-0.492326869,-0.63525433,-0.878399719,-0.894926832,-0.953513915,-0.894655942,-1.0358215,-1.00777722,-1.06912752,-0.694797869,-0.781240005,-0.88165269,-0.798945463,-0.410999692,-0.710671121,-0.439677772,-0.44982002,-0.41010775,-0.350795819,-0.638971096,-0.585133801,-0.637445184,-0.659271602,-0.344978021,0.00852493618,-0.0886249289,-0.229230245,0.31957128,-0.00381924862
72,-0.781945501,-0.544524701,-0.66616955,-0.417039647,-0.755127615,-0.857835268,-1.09807096,-0.823282068,-1.05333518,-0.963543226,-1.18859244,-1.19511812,-0.875801816,-1.15247285,-1.29038611,-1.08440801,-0.754543912,-1.03151412,-0.742770325,-0.720808373,-0.440688605,-0.380965445,-0.287405401,-0.602447753,-0.413148285,-0.30154621,-0.200057159,-0.52295947,-0.177584219,-0.254483815,0.0111630805,-0.249754693,0.119061685
73,-0.654624068,-0.628880918,-0.599938409,-0.708674183,-0.826668621,-0.904458614,-1.00786196,-1.20641426,-1.21052306,-1.31024418,-1.22821518,-1.18339226,-1.49901036,-1.57602149,-1.39146318,-1.34930619,-1.13861539,-0.827799944,-1.08017338,-0.679155011,-0.73359952,-0.943487935,-0.587321401,-0.43252655,-0.296617581,-0.455346716,-0.368919523,-0.0907545004,-0.336621364,0.0432426576,0.10000921,-0.0897707477,0.297316549
74,-0.637197291,-0.764048029,-0.713049377,-0.99336117,-1.00441576,-0.782143401,-1.05278399,-1.20653225,-1.3657316,-1.55330982,-1.49972579,-1.46057926,-1.52216544,-1.70790288,-1.47182513,-1.25076495,-1.19739363,-1.05117615,-0.831675337,-0.802927188,-1.0164153,-0.802958623,-0.623681325,-0.486347965,-0.597478194,-0.245652867,-0.0771659586,-0.355953973,-0.347720338,0.0791543634,-0.0621132751,0.261338281,0.1056561
75,-0.888449561,-0.575907637,-1.04162228,-0.825203497,-0.958300696,-1.1799809,-1.36648634,-1.27760224,-1.38555202,-1.65350383,-1.86793943,-1.79258188,-1.8913264,-1.71622296,-1.6025408,-1.61682316,-1.18468341,-1.00319127,-1.2232032,-0.843943496,-1.04904561,-0.699090201,-0.851602069,-0.857144642,-0.592466852,-0.475752742,-0.511592244,-0.429519931,0.000522137839,-0.233430862,0.0576726652,0.236020272,0.144731747
76,-0.981803068,-1.17327269,-1.16763598,-0.959445027,-1.02493735,-1.0861017,-1.50615069,-1.41691869,-1.61271384,-1.72827025,-2.07389555,-1.91770093,-1.96360246,-1.86060377,-1.76848767,-1.5916426,-1.28660448,-1.50036747,-1.31265394,-0.89732163,-1.17965447,-0.940775254,-0.886325837,-0.407302173,-0.365106262,-0.418299087,-0.578406755,-0.170350188,0.0747159421,-0.169173534,0.318876211,0.249922117,0.309710546
77,-1.24829232,-1.16934697,-1.18717129,-1.09598375,-1.15659704,-1.56348899,-1.73509159,-1.74784859,-1.81087776,-1.99289271,-2.03035166,-2.23214859,-1.88345275,-1.81311725,-1.89502924,-1.88526712,-1.34250838,-1.3540174,-1.22223846,-1.41569702,-0.994238446,-0.96702154,-0.741863902,-0.614457546,-0.84810592,-0.453094994,-0.502219044,-0.186306124,-0.27626969,-0.223645248,-0.0369506285,0.121030772,0.424314714
78,-1.09106576,-1.28140582,-1.28047591,-1.41751783,-1.69471053,-1.70425865,-1.66153814,-2.0850397,-2.06226656,-1.99080508,-2.02295488,-2.18634196,-2.12339141,-2.07835759,-2.24744744,-1.85282134,-1.85400761,-1.33991699,-1.11116839,-1.2825936,-1.23698894,-1.06093446,-0.899520012,-0.882069601,-0.685527374,-0.38102865,-0.452309575,-0.186095121,-0.0773413276,-0.181772029,-0.0539399778,-0.0846116705,0.302132961
79,-1.23993705,-1.45961326,-1.55849986,-1.40746972,-1.4912828,-1.7740489,-1.90143151,-1.94140988,-2.03648235,-2.06916625,-2.24123721,-2.27390132,-2.18885277,-2.24581529,-1.94202506,-1.99950357,-1.88596403,-1.64608933,-1.4323873,-1.11374699,-1.07330244,-0.931142991,-0.759083911,-0.813864713,-0.528620575,-0.258179003,-0.315922858,-0.383411659,-0.169890676,-0.0848861027,-0.149760793,0.24334075,0.194794414
80,-1.24662938,-1.38454453,-1.45977616,-1.59934595,-1.72859205,-1.80961977,-1.94619491,-2.10252038,-2.24474398,-2.21807588,-2.34705487,-2.22791846,-2.08376648,-2.02741925,-2.18882001,-2.01718592,-2.08955806,-1.69024838,-1.38234107,-1.22329358,-1.09562794,-0.711672799,-0.937069951,-0.611638992,-0.650462548,-0.492524417,-0.166324891,-0.254685885,-0.143964839,-0.129168546,0.145364117,0.259312579,0.07341418
81,-1.32892483,-1.72276283,-1.88268196,-1.92367454,-1.83934656,-1.83941132,-2.03903391,-2.01104315,-2.3597873,-2.41184276,-2.30778206,-2.27527697,-2.24884861,-2.36229797,-2.22740853,-1.91463887,-1.97436035,-1.51079149,-1.52581596,-1.44748721,-1.31468384,-1.0686015,-0.844497546,-0.696784878,-0.436083639,-0.519755036,-0.560363448,-0.33541489,-0.206099726,-0.169012726,0.0673819011,-0.0865906547,0.119189103
82,-1.53352988,-1.89899803,-1.69793586,-1.71766367,-2.05766771,-1.9490625,-1.95754348,-2.40210403,-2.34424198,-2.24207496,-2.44932448,-2.37557881,-2.27791878,-2.11520459,-2.09341408,-2.03359629,-1.80015191,-1.60196744,-1.6751031,-1.26290756,-0.99832444,-1.04184253,-0.569385287,-0.581464894,-0.348861771,-0.582253577,-0.550170829,-0.291467299,-0.182303081,0.0986924681,0.136592085,-0.172426144,0.418980646
83,-1.39765634,-1.69008154,-1.80542956,-1.74208666,-1.85610526,-1.93015999,-2.32071531,-2.03101241,-2.23548872,-2.20838018,-2.46912722,-2.29108614,-2.11150052,-2.06906029,-2.14877282,-1.88765836,-1.99633958,-1.79951538,-1.51351899,-1.32570196,-1.06530067,-0.865071265,-0.90096012,-0.786173412,-0.248499816,-0.32941264,-0.234939647,-0.23623717,-0.0619367745,0.124379298,0.0628686278,0.102328823,0.208677676
84,-1.68035152,-1.65995563,-1.97880626,-1.8459736,-1.9793141,-2.1853213,-1.9828972,-2.10827505,-2.06337347,-2.53557111,-2.44783487,-2.52179248,-2.41325838,-2.29604392,-2.07281379,-2.10950411,-1.39236328,-1.46824362,-1.24707477,-1.11664164,-1.18957371,-1.14112299,-0.527923768,-0.729671798,-0.696130339,-0.364495575,-0.331705042,-0.0832751751,-0.0859407913,0.0372450072,0.153884077,0.166089046,0.335278432
85,-1.52697048,-1.63538409,-2.09913822,-1.83964557,-2.00371013,-1.84181955,-1.99524267,-1.98943758,-2.34002503,-2.17313754,-2.07779309,-2.22420456,-2.11826209,-2.20481854,-1.97037891,-1.74376285,-1.65549517,-1.36659783,-1.60665874,-1.33267744,-1.18197521,-0.859506675,-0.636870736,-0.557345234,-0.403442664,-0.516510288,-0.382941138,0.0220786045,-0.102703981,0.0295484417,0.21914464,0.0184856462,0.0917750743
86,-1.71449127,-1.6605456,-1.81974402,-1.80808222,-1.84946141,-2.11421136,-2.00346978,-1.9020946,-2.20629428,-2.22343069,-1.97668891,-2.01910835,-2.03796162,-1.8073534,-1.70189781,-1.75626827,-1.97854775,-1.75224734,-1.54243271,-1.00137406,-0.93185122,-0.845393352,-0.995557951,-0.256288319,-0.450209839,-0.403757178,-0.246810854,-0.122327651,0.113023063,-0.000180244533,-0.0647299734,0.261685179,0.178220682
87,-1.52990001,-1.59878515,-1.61475257,-1.91498352,-1.35542404,-1.96242133,-2.07503685,-1.93702942,-1.96780317,-2.14589967,-1.99195457,-2.11098318,-2.09558326,-1.87133983,-1.72683191,-1.89077028,-1.4365219,-1.40197292,-1.26050371,-0.956189958,-0.941334247,-0.5769094,-0.570050757,-0.46345442,-0.426240631,-0.192027703,-0.251582067,-0.092985411,0.141778576,-0.185167696,0.262653335,0.144539199,0.160407322
88,-1.38134002,-1.64088705,-1.55678087,-1.77090938,-1.86521573,-1.98968236,-1.87368861,-1.88700315,-1.98300136,-1.88737645,-1.76495913,-1.66684377,-1.92450145,-1.99057204,-1.50843783,-1.74936925,-1.73194114,-1.24010925,-0.990484607,-1.00383126,-0.802320538,-0.686666433,-0.447627379,-0.635014729,-0.519694761,-0.119409204,0.0178647815,-0.198500873,-0.00364128068,-0.0253663342,0.0861183036,0.269536873,0.111577039
89,-1.27304794,-1.53765799,-1.47669789,-1.74459528,-1.63421553,-1.83959932,-1.71104636,-1.77386793,-1.59002363,-1.55957238,-2.05268569,-2.01900712,-1.60587384,-1.49568675,-1.52324499,-1.29503247,-1.48709975,-1.13765732,-1.23847288,-0.91106511,-0.736700635,-0.622541214,-0.364773861,-0.489669824,-0.160284333,-0.289262789,-0.49260501,-0.125906237,-0.192970662,-0.0554975407,0.122197574,0.162434907,-0.038930919
90,-1.60290529,-1.39576223,-1.33808266,-1.63256997,-1.40176701,-1.69934552,-1.67185444,-1.75446731,-1.5388511,-1.38603645,-1.62447806,-1.45737733,-1.60650978,-1.37750136,-1.3487806,-1.51266428,-1.44053029,-1.13587341,-1.15971866,-0.728676246,-0.786026621,-0.461379296,-0.342788618,-0.491338182,-0.198933372,-0.236820156,-0.197944893,0.00740844517,0.0558746723,-0.0486149102,0.0288629925,0.0801287908,0.257143806
91,-1.03466014,-1.40640177,-1.29113451,-1.19912384,-1.4472772,-1.68476551,-1.5530563,-1.39863948,-1.48728903,-1.71276604,-1.48311179,-1.29348004,-1.41068045,-1.54158075,-1.43951109,-1.0280116,-1.28900295,-1.2474288,-1.24156213,-0.643181504,-0.752101812,-0.571106885,-0.291208701,-0.275166817,-0.505976025,-0.0628356971,0.0699527047,-0.199164746,-0.0271050853,-0.0978946359,0.0504872677,-0.0425158729,0.109076497
92,-0.820579485,-0.713273837,-1.37363138,-1.1480892,-1.63128601,-1.43927655,-1.30362335,-1.30958761,-1.68412936,-1.37121498,-1.2426854,-1.29572371,-1.53376581,-1.29667506,-1.29801443,-1.24520697,-1.13271135,-1.25453892,-0.87509558,-0.655828792,-0.58841691,-0.497360597,-0.375010013,-0.403593694,-0.245579106,-0.0987671663,0.0144307191,-0.183165421,0.106429456,-0.119331617,0.140923754,0.13351206,0.0734092239
93,-1.15617065,-1.07627489,-1.22560616,-1.41292248,-1.00523344,-1.32043076,-1.15296567,-1.21396718,-1.09562878,-1.21780909,-1.22289042,-1.15093577,-1.07314989,-0.61047191,-0.865756304,-1.28283291,-1.00710511,-1.17505172,-0.800432875,-0.953739753,-0.553200149,-0.836989429,-0.523888438,-0.321565359,-0.303352896,0.104763421,0.0277373853,-0.020967935,-0.136524738,-0.162952955,0.255318191,0.135459387,0.0658689649
94,-0.811268578,-1.08656103,-1.04381268,-1.08382945,-1.10549826,-1.23552232,-0.977504714,-0.929593459,-1.11629907,-1.12008957,-0.781073888,-1.21466834,-1.25782876,-0.915343849,-1.12205505,-0.989457902,-1.18486002,-0.692554074,-0.632711092,-0.445589122,-0.657419976,-0.188669906,-0.190951486,-0.0934837258,-0.337430839,-0.188288088,-0.103703362,-0.101640938,-0.147983728,0.260018384,0.305283869,0.100864264,0.0436567302
95,-0.799733083,-0.92414591,-0.830972256,-1.10386338,-0.977402919,-1.12514953,-1.06450632,-0.964788931,-1.07317103,-1.05830299,-0.639091123,-0.710743958,-1.0630055,-0.934429598,-0.87184541,-0.901720896,-0.798520284,-0.864428881,-0.861972482,-0.737964401,-0.549674818,-0.623965386,-0.261550895,-0.245242266,0.0873344066,-0.0664412008,-0.164803401,-0.217313161,0.0416738718,0.0579285782,-0.211058773,-0.172865512,0.0964054806
96,-0.712221648,-0.859656152,-0.598135741,-1.01665897,-1.05515442,-1.06181942,-0.778075142,-0.98319585,-1.07527789,-0.776471154,-0.62067688,-0.743505799,-0.717957704,-0.773041483,-0.930121988,-0.835673413,-0.969543015,-0.773045361,-0.618492574,-0.65637631,-0.307186837,-0.678911095,-0.202176855,-0.119986872,-0.175523756,-0.164163594,-0.0425655655,-0.191749786,-0.0250927676,0.0142901062,0.00312593131,-0.166954254,0.0598213874
97,-0.575667964,-0.637518143,-0.743693575,-0.780740505,-0.627560681,-0.723541566,-0.818977241,-0.62024964,-0.509403427,-0.427818503,-0.553469572,-0.752762019,-0.905780672,-0.698026076,-0.816103869,-0.777021533,-0.583041016,-1.02963327,-0.712333648,-0.61889673,-0.625263851,-0.358368921,-0.707453666,-0.361233359,-0.459018364,-0.0436899439,-0.0948447243,-0.0216177765,0.0574190565,-0.0304360157,-0.146327661,-0.198730767,-0.115556923
98,-0.474921149,-0.42501263,-0.418105356,-0.611278271,-0.561868411,-0.492081277,-0.470660858,-0.515862808,-0.458219932,-0.630814329,-0.731527899,-0.631732505,-0.628948408,-0.704066532,-0.654811261,-0.705181259,-0.414040593,-0.457377371,-0.497554169,-0.575327681,-0.845723267,-0.430825925,-0.313396129,-0.345513365,-0.286858195,-0.178161236,-0.00874249774,0.0771002074,-0.509405794,-0.469927152,-0.184233075,0.0294263755,-0.181474864
99,-0.316165869,-0.206536635,-0.440575441,-0.405972501,-0.477290888,-0.433893722,-0.392508009,-0.371144816,-0.263261834,-0.414896914,-0.384021218,-0.448199251,-0.408657597,-0.457010779,-0.443444518,-0.459091914,-0.855281886,-0.624237205,-0.717125857,-0.503802401,-0.501019775,-0.593246031,-0.453439563,-0.382788841,-0.231914563,-0.282157042,-0.206488195,-0.0103723902,-0.0925725497,-0.138329334,-0.186536925,-0.12735904,-0.0787666344
100,-0.131698183,-0.316884159,-0.170225242,-0.506699203,-0.499478058,-0.33551823,-0.318870987,-0.413011067,-0.568020472,-0.425704952,-0.298731912,-0.0977528394,-0.390053619,-0.431941378,-0.337094097,-0.360985563,-0.67538058,-0.458133663,-0.460998522,-0.557752554,-0.269341493,-0.362187673,-0.306863936,-0.466332863,-0.372472528,-0.524835062,-0.111346669,-0.189590445,-0.191864479,0.170323009,-0.296077576,-0.176813191,-0.2604466
101,-0.0861791833,-0.160027667,-0.29678009,-0.260860405,0.0497129377,-0.319140913,-0.135687555,-0.619350878,-0.464366032,-0.209548775,-0.243976809,-0.430990982,-0.142553277,-0.294638432,-0.535121004,-0.431904933,-0.577654903,-0.353112343,-0.403009008,-0.616378368,-0.367106565,-0.243063775,-0.639735665,-0.400304778,-0.333503126,-0.261825302,-0.00976150927,-0.13889831,-0.0129419623,-0.197497896,-0.324582985,-0.149437812,-0.305085381
102,-0.0629454601,-0.042695491,-0.259075097,-0.200536833,-0.398377693,-0.0253510167,-0.41850391,-0.119469332,-0.246021767,-0.443935418,-0.260716102,-0.207774767,-0.332063743,-0.597937057,-0.576504302,-0.384948998,-0.45942146,-0.724815313,-0.552488556,-0.534981657,-0.201064698,-0.443841854,-0.501430821,-0.539931341,-0.504578229,-0.244031338,-0.251456763,-0.111610041,-0.229162333,0.00856226426,-0.166652118,-0.134938741,-0.204500012
103,-0.0206185354,0.0755406995,-0.349703781,0.0925973347,-0.0586022606,-0.301644052,-0.327707446,-0.00289178018,0.298041769,-0.228290258,-0.2098031,-0.327873673,-0.271651808,-0.223411113,-0.41170354,-0.40055854,-0.286534894,-0.46637326,-0.47790284,-0.586766163,-0.447114621,-0.510033653,-0.468225368,-0.193629326,-0.00751843881,-0.38509771,-0.209075686,-0.395189695,-0.217561773,-0.321246471,-0.309753066,-0.0953261786,-0.239598248
104,-0.134579327,0.40249624,0.0338128318,0.0213120659,0.0505892629,-0.078955163,-0.225941135,-0.267639337,-0.0986457104,0.106655091,-0.127536348,-0.383672122,-0.165357047,-0.219450242,-0.138581861,-0.484590127,-0.487084378,-0.394845015,-0.430111753,-0.563443746,-0.40090024,-0.491340824,-0.390216232,-0.279036309,-0.468591731,-0.344528795,0.101812564,-0.153596073,-0.179830052,0.00223978959,-0.0631764011,0.0214298557,-0.13488921
105,0.237472808,0.401426391,0.0174295169,0.13875044,0.100372437,-0.105080536,0.208620341,-0.0763738869,0.0123942453,-0.139516816,-0.27524578,-0.216981952,-0.145321739,-0.0966271857,-0.251258322,-0.475907467,-0.657639426,-0.428279914,-0.314316785,-0.51431169,-0.312972516,-0.611311704,-0.189789534,-0.211220088,-0.441281612,-0.31000742,0.054604079,-0.230050701,-0.208026927,-0.448467996,-0.0389823463,-0.0431724596,-0.314613819
106,0.231836499,0.163689828,0.159342517,0.120439392,-0.00787611657,0.0464982203,0.111771716,-0.12544188,-0.124730712,-0.193038765,-0.00435331524,-0.179212096,-0.451620825,-0.332274021,-0.10494905,-0.305951009,-0.385071172,-0.20676063,-0.332216076,-0.652032726,-0.544875991,-0.407732696,-0.586577644,-0.106303758,-0.287881388,-0.104692871,-0.203428767,-0.13418005,0.0945235834,-0.160643346,-0.211483954,-0.185943379,-0.160796574
107,0.356857025,0.475553937,0.164697454,0.113478983,0.0328613496,0.188360498,-0.0475324647,0.0339127956,0.0244313217,0.0176698267,0.0903767124,0.208337817,0.0281710248,-0.252078722,0.0492003794,-0.143418643,0.0326028335,-0.413056741,-0.373116178,-0.402655694,-0.318599068,-0.314216357,-0.15019773,-0.268012689,-0.232751419,-0.285757347,-0.0395602452,-0.104984322,-0.245675551,-0.211218487,-0.400104837,-0.399958651,-0.237406456
108,0.137206358,0.256483827,-0.00395504015,0.357868963,0.171458379,0.112725189,0.31765253,0.0210872591,0.0704405172,0.291137858,0.049816888,0.0607327631,-0.217426057,-0.161377883,-0.123395308,-0.0152736296,-0.189436392,-0.189620587,-0.340336412,-0.500919644,-0.306708443,-0.478616569,-0.446790364,-0.17114764,-0.226880851,-0.0743735224,0.0723602933,-0.0138880003,-0.192466259,0.0480847471,-0.287475174,-0.58270302,-0.281124101
109,0.455617861,0.378165357,0.30900415,0.337652036,0.0582743806,0.0647023112,0.0418482836,0.33855601,0.130957015,0.084814323,-0.0817838464,-0.0960656583,0.00153659273,-0.0308903005,0.147573736,-0.253087606,-0.172936197,-0.419986696,-0.362458911,-0.0690152478,-0.404565235,-0.172094831,-0.329075943,-0.313361894,-0.291952846,0.00603176163,0.0449484919,-0.258908022,-0.147852989,-0.115757747,-0.265328969,-0.0803423858,-0.117168368
110,0.52519949,0.427454639,0.406925792,0.27566928,0.265242043,0.400832114,0.510112342,-0.0335148679,-0.0506225704,-0.166248104,0.121805962,-0.0774407194,-0.228089296,-0.271997518,0.0276488224,-0.283165693,-0.264502177,-0.392118993,-0.153287623,-0.0966762918,-0.277745179,-0.300814962,-0.134562002,-0.363067744,-0.0511590016,-0.0466635465,-0.184873186,-0.190273848,-0.154258671,-0.119052544,-0.355670282,-0.200372403,-0.136103558
111,0.54351004,0.312083589,0.451090483,0.418170965,0.343574531,0.1220953,0.164134731,0.0727714598,-0.00439198698,-0.0121311793,0.00545097094,0.113778042,-0.0644735634,0.126645493,-0.030910571,-0.0770732896,0.0868145532,-0.0103031126,-0.0511371188,-0.282204067,-0.199033884,-0.0940460248,-0.428808936,-0.422639911,-0.156932468,-0.220513858,-0.170991281,-0.206071464,-0.183797017,-0.209272593,-0.464991989,-0.375224861,-0.340381423
112,0.449966191,0.313479626,-0.0103978294,0.0419650276,0.321283295,0.21306797,0.0652273363,0.0597891815,0.0360957417,0.142532124,-0.0214590563,0.044589248,-0.0759768985,-0.0338618574,0.240675233,-0.260893019,0.0362851164,0.125865672,-0.259001867,-0.0481307834,0.0852778711,-0.213136511,0.0309368691,-0.177046006,0.00326025961,-0.133709936,-0.1782842,0.00340448954,-0.405125749,-0.332105472,-0.142792881,-0.200179868,-0.367018403
113,0.879714582,0.551155802,0.482765351,0.397436308,0.211154322,0.138918449,0.118702491,0.305853746,0.106038034,-0.086831015,-0.163399345,0.273638372,0.0528378098,0.0286809448,0.26480488,0.0363894796,0.149383369,-0.0757567257,-0.271202025,0.0433673662,-0.181848893,-0.108563339,-0.0255602275,-0.316039345,-0.574414169,-0.452046822,-0.168476094,0.118757923,-0.366676709,-0.224646692,-0.184170387,-0.0643477579,-0.492500128
114,0.320227152,0.220701751,0.225880464,0.433207061,0.222965975,0.390873069,0.228669157,0.086056622,0.385467378,0.207736951,-0.0363608917,0.225629941,0.263306039,0.191939941,-0.0406803235,0.273348463,-0.0222271178,0.0745127809,0.0450963074,-0.0874389088,-0.136355627,0.0870829405,-0.064633675,0.12032918,-0.0776174146,-0.0236183738,0.0847504478,0.0424694451,-0.141590866,-0.560216414,-0.316548468,-0.349700404,-0.166609561
115,0.409247997,0.410567215,0.495630564,0.165449282,0.432016896,0.209592298,0.0485471718,0.39402402,0.211361797,0.131805198,0.281336196,0.0693429686,-0.0647548954,0.129998392,0.23819065,0.0339492146,-0.106895299,-0.0852463022,0.208986062,0.093109128,0.19606993,-0.0419264045,-0.173757001,-0.173392843,-0.305168644,-0.163627121,0.0959142404,-0.266614734,-0.333782857,0.02221499,-0.108781108,-0.468544905,-0.461675896
116,0.595151353,0.632970962,0.340418223,0.428285647,0.155680005,0.37688016,-0.00984834671,0.140073294,0.274241059,0.117076694,0.124390445,0.233927735,0.401878013,0.214248142,0.0487943121,0.164186959,0.224165353,0.328438428,0.273456071,-0.151021144,-0.053674098,-0.138395585,-0.093760201,-0.0907887284,-0.255723549,-0.131517937,0.0134080397,-0.224831194,-0.150595934,-0.437209092,-0.227708188,-0.365710492,-0.335320394
117,0.463997263,0.273204458,0.453093304,0.440428605,0.0501673838,0.0830992802,0.183738393,0.186747438,0.0238436998,0.127465884,-0.109347013,0.153414991,0.214069073,0.0174256825,0.0719105523,0.280853882,0.0271534877,0.194017165,0.171963974,0.0956430656,-0.138315619,-0.164284414,-0.0706038727,-0.350405826,0.0101028187,-0.226118809,-0.135816379,-0.33941007,-0.20732219,-0.117599246,-0.135702694,-0.284380016,-0.286672006
118,0.134515332,0.522624574,0.267898771,0.296698848,0.256746146,0.260486696,0.249686574,0.126089125,0.181615256,0.154648727,0.0366530299,-0.132189064,-0.0439143757,0.293161275,0.279656049,0.0980844463,0.0514310244,0.0956266172,0.287966602,0.0847510631,0.0508219461,-0.0579514309,0.192417261,0.0413054243,-0.0904548993,-0.172288218,-0.309564551,-0.0910429694,-0.144345683,-0.0257412711,-0.228092083,-0.319886032,-0.465271738
119,0.43556124,0.483006012,0.249797119,0.400630998,0.374991207,0.363865393,0.470316416,0.0371000512,0.339325442,0.401940005,0.129043916,0.296524991,0.325297693,0.343837577,0.383159073,0.476901077,0.298021739,0.340624866,0.449615107,0.0975240744,0.024517823,0.287742689,0.0761808314,-0.0399934595,-0.0556912092,-0.117182872,-0.182718013,-0.0714559192,0.139981432,-0.143975552,-0.367664478,-0.26349516,-0.540868553
120,0.387953259,0.475901444,0.4474944,0.468658912,0.451053194,0.152800473,0.384669216,0.28123054,0.176919882,0.144710625,-0.104921606,0.106186448,0.137312105,0.375144332,0.170537282,-0.093097976,0.19337563,0.38339037,0.22564121,0.303089319,-0.081251505,0.12334191,0.129526716,-0.123053694,-0.351469212,0.0469740703,0.112031544,-0.0673115962,-0.175001642,0.00575767231,-0.255798859,-0.0176786964,-0.478876548
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.0966842718,-0.295198487,-0.276381481,-0.35149327,-0.330036559,-0.221095617,0.033651247,-0.245242136,-0.13018979,-0.113217323,-0.032032232,-0.0591118639,-0.146073882,-0.0159890483,-0.324595758,-0.492344398,-0.191708438,-0.544077365,-0.59216269,-0.244916949,-0.48165873,-0.215711239,-0.229182985,-0.159396843,-0.032044173,0.14534136,-0.0574709639,-0.0475025452,-0.16712436,-0.357255669,0.0182094945,0.132396932,-0.205769389
1,-0.0892401601,-0.136886969,0.0229565798,-0.0978189071,0.159639695,-0.00882099599,-0.0245208835,-0.317720213,-0.0391001311,-0.451100342,-0.0337031826,-0.259330555,-0.00135611202,-0.308352883,-0.424191385,-0.489265161,0.003842142,-0.521639709,-0.579964136,-0.65618522,-0.412658446,-0.211199939,-0.4024267,-0.494639429,-0.403918465,-0.344421421,-0.20661796,0.0290455508,-0.114973285,0.0300661084,-0.0106462493,-0.0486169398,0.0870275292
2,-0.256941054,-0.1464666,0.0761501857,-0.0852381092,0.0159966291,-0.114084282,-0.208938729,-0.0124638397,-0.215618304,-0.331545788,-0.319590671,-0.191135006,-0.247452282,-0.274884932,-0.384596559,-0.2308131,-0.600224666,-0.462577316,-0.476606452,-0.424837061,-0.366392321,-0.401961297,-0.293170332,-0.100049734,-0.305953288,0.0553199449,-0.0904365281,-0.183282503,0.0335740202,-0.0837737006,-0.0788884485,-0.13379658,-0.0458310855
3,0.378147673,0.184102263,0.0526681059,-0.0787757955,-0.145112344,-0.262585312,0.0966783135,0.121688358,-0.151760055,0.162791918,-0.239232906,-0.132047782,-0.0319828628,-0.447681392,-0.257274942,-0.438680022,-0.504850946,-0.658234548,-0.325097621,-0.438747099,-0.597643424,-0.324530571,-0.352958853,-0.172599627,-0.144692592,-0.0647551903,-0.0505720182,0.0314560576,0.0393307679,-0.212751336,-0.0671157278,-0.176690212,-0.00674065457
4,0.148289635,0.261685084,0.018012285,0.301036645,0.220227337,0.0711105218,0.149524718,-0.0535244112,-0.196157397,0.068107581,0.257413269,-0.334971617,-0.238710008,-0.474069377,-0.285171826,-0.51244979,-0.292293132,-0.334099156,-0.611695508,-0.430024476,-0.339180009,-0.387522436,-0.441517063,-0.228722836,-0.325072136,-0.0743035535,0.0522384842,-0.36032883,-0.00128502688,-0.451036644,-0.128594325,-0.210366936,-0.311201817
5,0.306284408,0.0634539702,0.24331544,0.285877204,-0.069662327,-0.208056918,0.140171368,-0.218660768,-0.0888165489,-0.115037251,-0.0230469469,-0.0366653076,-0.155145218,-0.313844539,-0.0138350169,-0.622207865,-0.28317126,-0.649882453,-0.570182403,-0.45384427,-0.453336508,-0.585723299,-0.48445315,-0.14585177,-0.094758755,-0.0471302861,0.0104166805,-0.320064164,-0.173675701,-0.110593167,-0.370278391,-0.0729949441,-0.202584084
6,0.173279858,0.206365905,0.187310775,0.0408123483,0.0810053241,-0.0697193858,-0.201432739,0.0161486196,-0.152397662,0.253870631,-0.00749846358,-0.205474313,-0.0938865695,-0.0436231164,-0.14042855,-0.453639422,-0.331662645,-0.298134534,-0.471644705,-0.328844691,-0.370052391,-0.174323235,-0.505880404,-0.535969055,-0.14968059,-0.251077535,-0.259857556,-0.118522655,-0.0745792839,-0.185401678,-0.00731051361,-0.183893726,-0.269457149
7,-0.00138072744,0.472549958,-0.00740680312,-0.0519190564,0.221141878,0.327942334,-0.0324028243,0.195319024,0.0441375339,0.0803866129,-0.0134605625,-0.165835741,-0.241226691,-0.253091206,-0.227155297,-0.346329712,-0.293738385,-0.334184547,-0.398104722,-0.720537396,-0.494061638,-0.57635884,-0.1362695,-0.329829011,-0.0920383534,-0.123650345,-0.136065221,-0.220457335,-0.265116543,0.0220093052,-0.514580869,-0.303900504,0.0308185181
8,0.463986062,0.222402945,0.0542662648,0.115332125,0.04240626,-0.0721620043,-0.074461822,0.0602334791,0.194892667,0.0873677122,-0.142740273,-0.231265816,-0.305905597,-0.248832295,-0.198191095,-0.189741423,-0.492783433,-0.297570547,-0.295113538,-0.194907105,-0.586821781,-0.423724377,-0.251213183,-0.343099771,-0.251046508,-0.0570122411,-0.148293805,-0.22892279,-0.308904626,-0.434915921,-0.339095149,-0.0511386606,-0.52020889
9,0.515099609,0.298499715,0.372088991,0.256481916,0.311995133,-0.13335662,0.056732953,-0.0758118756,-0.257778942,0.082863921,-0.287267955,-0.109151938,-0.311384588,-0.252720681,-0.0731813511,-0.151532538,-0.222251673,-0.388395397,-0.370235563,-0.433464507,-0.274239468,-0.343091998,-0.470568098,-0.314708351,-0.122607924,-0.0903510165,-0.179163731,-0.177241676,-0.15852485,0.0231253355,-0.400497841,-0.544729555,-0.239987637
10,0.496847631,0.413667165,0.343302077,0.226007204,0.277544357,0.20570093,-0.16165878,0.116303032,0.279780552,0.157111392,0.126938527,0.00973479224,-0.139755879,-0.047000238,-0.269472056,-0.0915572488,-0.308999437,-0.0667428877,-0.370790191,-0.468072986,-0.308629451,-0.314450862,-0.313428308,-0.400073922,-0.292754924,-0.519152857,-0.30721113,-0.127639485,-0.195345053,-0.220172178,-0.329935466,-0.21688741,-0.224376223
11,0.209061483,0.447621647,0.245236495,0.473673443,0.238302863,-0.0341786688,0.396173029,0.32641097,-0.0327549388,0.254349814,-0.111656446,-0.145113697,0.190349322,0.0659004519,-0.283445263,0.0769449344,-0.108493382,-0.45056606,-0.263817141,-0.119229914,-0.508049562,-0.168711603,-0.0887460941,-0.350721733,-0.202703931,-0.0964963485,-0.181106753,-0.312782508,-0.311126285,-0.08383178,-0.270944716,-0.337881618,-0.332129459
12,0.393561919,0.354607837,0.290957455,0.0271746856,-0.0800146382,0.0210532484,0.157619854,0.0984263862,0.084699389,-0.187554285,0.0348462656,0.122307437,-0.107371042,-0.00905838633,0.0295318344,-0.00092437215,-0.199725524,0.132466277,-0.367022747,-0.262610738,-0.587140549,-0.199182141,-0.095577165,-0.257478153,-0.0353220866,-0.304047226,-0.293810353,-0.215386923,0.00313062134,-0.150566767,-0.302561032,-0.388838256,-0.408989369
13,0.611196766,0.585608448,0.194336429,0.333531775,0.0482845629,0.263043391,-0.0619178225,0.217145987,-0.0783521602,-0.0967696598,0.0978174597,0.14139547,0.0150513397,-0.132064955,-0.0653020949,0.0403494922,-0.20998639,-0.17217688,-0.192333386,-0.25459489,-0.281366777,-0.222164544,-0.107026244,-0.363915906,-0.100682326,0.266238679,-0.360797934,0.0621682109,-0.257666735,-0.181479836,-0.182551971,-0.149301585,-0.323664323
14,0.600983172,0.475905447,0.539837343,0.311906018,0.263664264,0.472587697,-0.110255046,0.0416464926,0.00414943217,0.10146985,0.290059254,0.129666376,0.149108953,0.0709776485,-0.066001143,-0.139193148,-0.0923391635,-0.11939004,-0.246370448,-0.333513448,-0.468485842,-0.295908731,-0.262283606,-0.236568567,-0.26219427,-0.185212798,-0.114804581,-0.230304566,-0.0574680922,-0.0962055432,-0.315274679,-0.36086952,-0.458156589
15,0.493054519,0.512694268,0.493647825,0.698097648,0.281230384,0.187105951,0.402372889,0.118110122,0.0824952332,0.139136078,0.091099656,-0.0774087901,-0.134350163,-0.0165674273,0.129453475,0.0475597157,-0.111027229,0.174404082,-0.0897086158,0.0458493864,-0.36740526,-0.19051804,-0.177625143,-0.180949424,0.00922150627,-0.150355534,-0.189417652,-0.481074839,-0.100737766,-0.157642891,-0.140265536,-0.0877174762,-0.448729009
16,0.503056748,0.684743031,0.335524089,0.48729922,0.305335496,0.27077175,0.0255735455,0.0736416248,-0.169855877,-0.138191955,0.0250658302,0.0474814069,0.0639014917,-0.0362772645,-0.140786179,0.0591388655,-0.00936278859,-0.0126032302,0.0812393801,-0.0145619894,-0.249261442,-0.10104373,0.0308261298,-0.0967696603,-0.0743452039,-0.221354778,-0.111881116,-0.0421289701,-0.248099234,-0.391598416,-0.366485424,-0.447027908,-0.107442861
17,0.430330552,0.26468116,0.52444623,0.399061584,0.434296852,0.270977025,0.253099906,0.281282533,0.341395575,-0.0413021549,-0.25427817,0.190610134,0.206857848,0.147748206,0.253128687,-0.0519728516,0.0240193167,0.130156954,-0.0459295679,-0.08920913,-0.0915550944,-0.305717445,-0.00496498193,-0.167394454,-0.116538079,-0.0550656305,-0.235147672,-0.123725524,-0.160739724,-0.119664746,-0.108913686,-0.266639513,-0.286271348
18,0.383540702,0.411327018,0.351102266,0.463293304,0.337026885,0.221256671,0.487426099,0.55663784,0.137723614,0.185164087,0.231335417,0.152112417,0.144879419,0.027268247,0.0454056505,0.0986049407,0.174136202,0.28876966,-0.193050042,0.210805844,0.140878535,-0.134236701,0.0325234616,-0.172280633,-0.131317569,-0.169348719,-0.413780935,-0.0825661054,-0.082444893,-0.126241711,-0.101684008,-0.227318097,-0.346485039
19,0.471475094,0.610068512,0.416555548,0.374346342,0.266478427,0.362516448,0.136569683,0.229896389,-0.0480076137,0.223768792,0.299341696,0.188101682,0.223204753,0.0162150351,0.185812241,0.193652996,0.316772771,0.150466619,0.11097969,0.0657797865,-0.064653383,0.148528902,-0.113943377,-0.0448389691,-0.228187323,-0.176926872,0.00207567388,0.134595554,-0.126396005,-0.263540239,-0.150690314,-0.168520046,-0.347957719
20,0.336139558,0.487636647,0.452350564,0.203104021,0.376585931,0.16166894,0.354057954,0.513718403,0.0820094477,0.231955285,-0.0119537176,-0.0424214229,0.233116358,0.295783813,0.102664421,0.220682448,0.199557186,0.206793252,0.30829023,0.1023492,0.080981872,-0.01381403,0.0888309847,-0.0667545617,0.0773605632,0.214267533,-0.0351174366,0.0414975121,0.094627413,-0.16571668,-0.198391177,-0.197519753,-0.384416084
21,0.216098107,0.644719524,0.312809591,0.354763343,0.246255674,0.175181566,-0.045181552,0.243029611,-0.048155749,0.150153335,0.215021814,0.522348245,0.128305879,0.281342356,0.248154848,0.411859268,0.322659621,0.237679153,0.139529318,0.15354235,0.221564249,-0.160055401,-0.0329116084,-0.0872431528,-0.0571750746,-0.0759043813,-0.0914664349,0.0855499826,-0.282100485,-0.0599244948,-0.0570231442,-0.387529691,-0.341707268
22,0.564909997,0.417166752,0.25053985,0.396006236,0.255298801,0.168818554,0.369159748,0.390047961,0.322705601,0.106499023,0.176963775,0.246505796,0.14158779,0.309788004,0.104468541,0.476484848,0.274706242,0.314486037,0.393742036,0.305773908,0.15281763,0.132126327,0.0748083234,-0.0739356297,0.285740098,-0.127257151,-0.0477468776,-0.0475088441,-0.107057794,0.0733574841,-0.0479800562,-0.416223785,-0.305355776
23,-0.0272615623,0.313392179,0.414096503,0.253026947,0.209869729,0.398966668,-0.0301767927,-0.00762096086,0.0665385543,-0.121417958,0.0260015846,0.128220901,0.145627239,0.212149324,0.101804257,0.196257521,0.0380112841,0.268076056,0.337628993,0.0845063621,0.281085001,0.00405689256,0.0184667128,0.109151395,-0.0746569485,-0.190584193,0.183382367,-0.22367136,0.0531901216,0.180550508,-0.225350531,-0.0314174592,-0.043559728
24,0.16037357,0.348649641,0.147301788,0.0679025084,0.255191872,-0.0514156148,0.109964007,-0.0603253415,0.234065283,-0.0522970208,0.116464553,0.192766318,0.190247345,0.0284932096,0.260734118,0.483294561,0.311339908,0.124013888,0.345199026,0.340756142,0.23759384,0.170974523,0.037363358,0.19328242,0.000578377747,0.0324449857,-0.0719180009,0.0819599147,-0.0943588668,-0.0677535008,-0.20312414,-0.0551928191,-0.214531756
25,0.0625565141,0.180072154,0.422266025,0.162583802,-0.0947387016,0.253197571,0.0197282358,0.0842775453,-0.018993114,-0.179491329,0.180006007,-0.0916645348,0.195647456,0.251132983,0.268533907,0.362729186,0.258344429,0.17844657,0.376833492,0.496097171,0.313457508,0.234968878,0.43204817,0.199653143,-0.268324228,0.0303956474,0.0553397431,0.152550069,-0.1650989,-0.0305082217,-0.12911994,0.0270165604,-0.0431502095
26,0.315042497,0.140335656,0.0420852764,0.0597805974,-0.188620499,0.0129198883,0.0343764392,-0.185996255,-0.289927474,0.109701131,0.0140549944,0.109899444,0.422435816,0.112038189,0.226919399,0.320955498,0.386613528,0.329782783,0.41401385,0.336217353,0.277285331,0.0821391046,0.0164284036,0.311661931,-0.0908360221,0.0679816676,0.10349313,-0.00283445616,-0.12836458,0.029992194,0.09596063,-0.0870156517,-0.207331932
27,0.105564411,-0.0366792716,0.0489417211,-0.0581870264,0.212061564,-0.0988329648,-0.161735211,-0.0454136542,0.241554859,0.165133025,0.197172511,0.200531132,0.317676881,0.396981166,0.335147411,0.415273428,0.421248756,0.390937283,0.227154369,0.371449861,0.343843146,0.303864853,0.215356229,-0.0394790634,0.0919242476,0.148469897,0.0289711738,0.286601876,0.190017789,0.0921441839,-0.0347362383,-0.0731671443,-0.299840653
28,0.0842548462,0.0197582452,-0.162423857,-0.285833734,-0.173749144,-0.113389168,0.073297718,-0.14283757,-0.210986209,-0.200092522,-0.115000307,0.306952283,0.164085176,0.104306808,0.209186768,0.350075706,0.330344115,0.538713096,0.162821726,0.329407431,0.0915416275,0.534010031,0.34420758,0.176028012,0.0991104599,0.0142623423,-0.0286101009,-0.166727377,0.271715693,-0.0163307247,-0.13147381,-0.177298464,0.279438831
29,-0.15361493,-0.220645526,-0.160192789,-0.180265861,-0.218176266,-0.346614555,-0.171732421,-0.335463453,-0.35319966,-0.100522184,-0.11786084,0.147457791,-0.173802735,0.0775745989,0.168440237,0.380468548,0.377990783,0.402272952,0.370623531,0.325950008,0.583906208,0.402035473,0.32789156,0.145471684,0.0339849379,0.0581268062,-0.0219912323,0.174014284,-0.0336096838,0.134086606,0.044279716,0.0505024973,0.082936249
30,-0.184273181,-0.309693616,-0.622471276,-0.415188084,-0.314806414,-0.600210117,-0.447830804,-0.40116226,-0.158699029,-0.545308297,-0.0434543397,-0.430147801,-0.00469627899,-0.109650537,0.0063307199,0.132989949,0.181360502,0.313352251,0.50320883,0.564901924,0.568707574,0.361949221,0.194978017,0.36282017,0.283795855,0.0785749407,0.180172328,0.29668235,-0.157562766,0.00381472913,-0.0514312843,0.233386818,0.195471649
31,-0.454379883,-0.590816516,-0.63281689,-0.4147047,-0.407328112,-0.412053613,-0.266196844,-0.725239171,-0.383028908,-0.331213528,-0.0648808223,-0.246382341,0.0434832249,-0.147890068,0.269524951,0.614105696,0.173566396,0.403234973,0.694848465,0.603788229,0.347723099,0.203337352,0.279209145,0.0276034936,-0.0475088195,0.121084792,0.183440363,0.127610546,0.112801328,0.256804486,0.125638348,-0.139350179,0.146159157
32,-0.506792127,-0.310936223,-0.592661472,-0.397593532,-0.633718451,-0.462290157,-0.48845959,-0.65613858,-0.476450814,-0.621978208,-0.194254665,-0.272573962,-0.272355497,-0.179283036,0.0660507781,0.00764068544,0.103875622,0.211052128,0.195182784,0.40421485,0.468800687,0.335362199,0.529636204,0.214745218,0.0931497357,0.130421538,0.301993546,0.400792105,0.169370564,0.217521808,0.287170164,0.101646285,0.0741493103
33,-0.215863016,-0.66686673,-0.840310705,-0.680875534,-0.695546532,-0.665617598,-0.852972289,-0.284691048,-0.756917669,-0.826320905,-0.594152629,-0.481406374,-0.261973954,-0.0605744257,0.213528091,-0.148397737,0.275560565,0.411546041,0.414458511,0.376159894,0.218771549,0.126614637,0.244680408,0.142040084,0.076747268,0.325309095,0.223926487,0.0560399318,0.0758690489,0.227384717,-0.0478034182,0.164721671,0.191783802
34,-0.847288591,-0.496044505,-0.731446748,-0.720695031,-0.952170465,-0.838497613,-0.75547275,-0.690385835,-1.02108864,-0.831237929,-0.819208056,-0.654635173,-0.547388173,-0.373473124,0.00977170326,0.021351854,0.249476416,0.398951239,0.203133628,0.367754924,0.312908766,0.527199984,0.397029364,0.457787178,0.231912308,0.0926154057,0.265259488,0.175456009,0.241365437,0.187587156,0.174291212,0.185617358,0.0478675284
35,-0.834643771,-0.994393841,-0.613521566,-0.912617887,-1.06959962,-1.0566659,-1.07782687,-1.27496416,-0.903480323,-0.936133137,-0.626722449,-0.71456273,-0.614657329,-0.380064533,-0.00398508705,-0.0462288303,0.121876259,0.216394384,0.32445847,0.411285615,0.371368491,0.290404646,0.242190792,0.101264864,0.215782438,0.234423743,0.318841096,0.193969036,0.28545293,0.0448781506,-0.0715573483,0.203517341,0.240401253
36,-0.845852828,-1.07364223,-0.798811263,-0.888914037,-1.34084724,-1.10193538,-0.94170594,-1.02018986,-1.02087475,-1.21859893,-0.862033542,-0.92774676,-0.787940222,-0.665832053,-0.35693841,-0.440567611,0.0950211948,0.0106916591,0.112275154,0.22112943,0.375811575,0.29938573,0.334975912,0.115419206,0.199235592,0.465304203,0.354575546,0.025112456,-0.204007087,0.334371699,0.104805829,0.248506569,0.104831017
37,-0.995836207,-0.811838995,-1.32909715,-1.15172479,-1.38090615,-1.13713983,-1.14343288,-1.40742289,-1.47065392,-1.25075946,-1.17715749,-1.01390146,-0.837786725,-0.505101632,-0.304228304,-0.222858802,-0.319575103,0.00842102768,0.184046647,0.224512716,0.0583655207,0.543311701,0.517951503,0.218473344,0.155562618,0.112546404,0.168596541,0.199824346,0.051830905,0.273708848,0.15907905,0.434947147,0.12301149
38,-1.02016528,-1.03711771,-1.41757546,-1.1195075,-1.38589244,-1.38801691,-1.82139949,-1.67616145,-1.45569578,-1.57680264,-1.25138983,-1.33259868,-0.864740263,-0.971879234,-0.587347657,-0.484794522,-0.303705224,0.0174635585,0.0140985677,0.215972232,0.359348525,0.333532977,0.391199451,0.0800399938,0.193239473,0.369353061,0.134832714,0.175459203,0.123463569,0.312429503,0.351971561,0.142537331,0.194576945
39,-1.11354903,-1.39425157,-1.41292649,-1.35072962,-1.53910519,-1.50682198,-1.80986453,-1.53631435,-1.71351211,-1.73833097,-1.77776685,-1.33167129,-1.23993981,-1.03375457,-0.930519231,-0.724454069,-0.233303357,-0.392243037,-0.275968414,0.0436579842,0.198586601,0.396349246,0.02187041,0.203198831,0.0722676978,0.19701933,0.133211892,0.373131521,0.0864800396,0.00505280267,0.217425332,0.153370194,0.287277905
40,-1.2476303,-1.4341988,-1.51861493,-1.67843428,-1.49743779,-1.49094595,-1.52596621,-1.88345521,-2.15231941,-1.62902048,-1.79390355,-1.51962227,-1.42478319,-1.18257446,-1.39919618,-0.852306484,-0.738622455,-0.584245348,-0.188742941,-0.193212754,0.202725851,0.167228702,0.132590439,-0.0335702346,0.138240579,0.206441083,0.192813687,-0.0905141434,0.199815699,0.0975787975,0.280725601,0.243722188,0.336143366
41,-1.49751056,-1.03913765,-1.66972056,-1.60399228,-1.64806307,-2.01476115,-2.03971462,-1.95150514,-1.9091073,-1.99524852,-1.93663083,-1.78128913,-1.76549929,-1.85942468,-1.07972091,-0.794468012,-0.729642855,-0.435717448,-0.335759831,-0.201552911,0.0196840502,0.0941952957,0.155490431,0.294623733,-0.0445490948,-0.119312483,-0.0340489969,-0.0760572668,0.34630114,0.00228318198,-0.0910401843,0.475003373,0.281276646
42,-1.09362781,-1.6549299,-1.77219078,-2.01726632,-1.70926624,-1.86321214,-2.21466539,-2.12958262,-1.94394396,-1.87421888,-2.1054582,-1.94352281,-1.70546194,-1.56441237,-1.25485127,-0.953584684,-0.896070021,-0.451901219,-0.441201718,-0.397325202,-0.145374224,-0.00031323251,0.261945939,0.0157024895,0.316546327,0.0246653594,0.309462909,0.166239473,0.0465147269,0.14717528,0.063099034,0.241337615,0.499891028
43,-1.56490591,-1.46922124,-1.83203729,-1.81855944,-1.88490109,-2.29215516,-2.32615396,-2.2515848,-2.13246033,-2.45968572,-2.23654297,-2.02485809,-1.76237515,-1.90325844,-1.7179333,-1.42467188,-1.11202792,-0.599714411,-0.675638592,-0.236238101,-0.241710147,-0.0724373655,0.0712956053,-0.123223228,0.0689261137,0.109426371,0.166094795,0.181199769,0.113195608,0.159490082,0.0836704281,0.336515207,0.578757702
44,-1.15457088,-1.49281515,-1.68127482,-1.9300194,-2.04752599,-2.24010911,-2.11564988,-2.70495006,-2.34080563,-2.41425201,-2.42636313,-2.18884872,-2.16877637,-1.88091527,-1.75541838,-1.32822944,-0.950528558,-1.02539758,-0.784450583,-0.370239538,-0.388652202,-0.0392045547,-0.215990016,0.212456197,0.226058768,0.100033292,0.130217611,-0.00446941221,0.126921078,-0.066398559,0.147190143,0.191148922,0.212085964
45,-1.66280834,-1.34023606,-1.67786734,-2.15254262,-2.09563042,-2.19531928,-2.20250609,-2.559254,-2.7086823,-2.70673167,-2.56204028,-2.49905769,-2.25347588,-2.33375223,-1.87977096,-1.52794501,-1.06380169,-1.04487928,-0.711125466,-0.656214236,-0.534214532,-0.317586626,-0.0191279505,0.12567009,0.0248232513,-0.0988158397,-0.0431749134,0.0351918127,0.296347062,-0.0179550057,0.429393361,0.0567924115,0.351233386
46,-1.40212955,-1.45620548,-1.98285004,-1.84135973,-1.99147159,-2.47544277,-2.39583185,-2.49861887,-2.75340982,-2.67837363,-2.76649862,-2.57425415,-2.18479462,-2.16144751,-1.98228595,-1.75682279,-1.17769753,-1.19860439,-0.904591651,-0.395345565,-0.532507514,-0.476897781,-0.233312438,-0.13787931,0.0762871894,-0.0920653889,0.142994587,0.102018366,0.287938194,-0.043714089,0.240160151,0.315815101,0.510426652
47,-1.31985236,-1.49440795,-1.77443127,-1.97535017,-1.85317465,-2.31695658,-2.4473298,-2.20264266,-2.54568933,-2.53674418,-2.68834195,-2.47737428,-2.5428729,-2.28764949,-2.1242335,-2.00704231,-1.64531908,-1.250724,-0.812062313,-0.58553303,-0.410945928,-0.315991433,-0.0882295407,0.0976608963,-0.425799424,-0.092184959,-0.141507403,-0.0950984921,-0.0538019578,-0.063604257,0.0207557658,0.211780674,0.152650545
48,-1.14568265,-1.67530787,-1.76944305,-1.69242947,-2.09495298,-2.02898972,-2.43448524,-2.66207175,-2.45088448,-2.48415792,-2.60474394,-2.69051526,-2.71698655,-2.44445143,-2.12851577,-1.76267349,-1.41986434,-1.49840608,-0.805411563,-0.696840296,-0.530914792,-0.524269921,-0.258713303,-0.253102262,-0.279799472,-0.0866012031,0.0311172952,0.0168556235,0.191210859,0.16229607,0.284109962,0.404656116,0.444818016
49,-1.38719453,-1.24865809,-1.47670245,-2.05158837,-2.15199788,-2.31733858,-2.24369901,-2.23632248,-2.70371343,-2.59836039,-2.82818855,-2.74610388,-2.73692192,-2.55006283,-2.38426276,-2.25906408,-1.52734156,-1.45506059,-1.21885404,-0.781851174,-0.573312168,-0.206835646,0.00426270654,-0.144168637,-0.229031054,0.0656447984,0.183686648,0.036995036,-0.0814600248,0.0407158365,0.244698629,0.200972155,0.299561638
50,-1.1890386,-1.36349651,-1.55160838,-1.73985694,-1.75676119,-2.09080084,-2.29536298,-2.37929414,-2.57993069,-2.60456212,-2.5203003,-2.60623201,-2.46820594,-2.44894963,-2.50660485,-2.16281391,-1.85059688,-1.72218637,-1.4418431,-0.942285478,-0.702884016,-0.47080846,-0.333892306,-0.296814581,-0.152470825,0.0217682896,-0.0210740956,0.00014366097,0.44509079,0.243446635,0.23826317,0.304626908,0.209707043
51,-1.10087915,-1.17094695,-1.66907907,-1.52945418,-1.68443675,-1.81695785,-2.05386479,-2.38039579,-2.41553668,-2.55140006,-2.55510826,-2.65794685,-2.84453403,-2.53266075,-2.58150534,-2.32079915,-1.90966597,-1.6817169,-1.37518183,-1.20298942,-1.06989112,-0.616228348,-0.716634264,-0.234653777,-0.1447141,-0.065469668,-0.0520417803,-0.158158843,-0.0472527835,0.114436902,-0.0151065823,0.100505268,0.165981638
52,-0.906337195,-0.975385874,-1.45480092,-1.33792695,-1.83248291,-1.81673235,-2.08132865,-2.29450346,-2.49771963,-2.49111673,-2.57921841,-2.77708275,-2.75886914,-2.50698276,-2.40536668,-2.24195305,-2.12154937,-2.11098212,-1.3975292,-1.2874081,-0.807909011,-0.566166118,-0.819244315,-0.471757899,-0.223598568,-0.246865342,-0.0912807168,-0.0790244777,-0.0403352558,-0.000767874587,0.0799843509,-0.0021841041,0.341961883
53,-0.72172342,-0.912227012,-1.30631092,-1.40320691,-1.29892688,-1.90148438,-2.01909037,-1.76456833,-2.2405518,-2.48140753,-2.32212559,-2.46448935,-2.30444248,-2.38392042,-2.21241446,-2.29024705,-1.83666821,-1.76688357,-1.5204565,-1.37555088,-1.0890884,-0.548319916,-0.885919564,-0.44511301,-0.414849898,-0.110141349,-0.0599102495,-0.340639584,0.20602677,0.202586563,0.0281605315,0.227232787,0.388987856
54,-0.434103992,-0.794328707,-1.10896622,-1.25363795,-1.54105367,-1.73676958,-1.41451273,-2.16556423,-2.02225394,-2.25370828,-2.14511536,-2.52388611,-2.68222729,-2.44425393,-2.48377763,-2.14339116,-1.71986683,-1.74585349,-1.50681393,-1.27069876,-1.30058455,-0.994030673,-0.487893596,-0.258140178,-0.129949684,-0.316029024,-0.253537583,-0.206357813,0.032319292,-0.149656614,0.360090903,0.340645128,0.167311972
55,-0.54517569,-0.854119972,-0.946989401,-1.13083736,-1.27152551,-1.6753022,-1.83779777,-1.79044245,-1.67936588,-2.19226354,-1.96720528,-2.13475965,-1.9842738,-2.37349788,-2.32993007,-2.07162476,-2.25274534,-1.77130783,-1.32302432,-1.16277002,-0.955731139,-0.874516507,-0.808651376,-0.396316644,-0.548689137,-0.246617863,0.0139140623,-0.0193281113,-0.342748764,0.301145435,-0.0255126547,0.40505924,0.189971562
56,-0.795048432,-0.989599892,-0.864618286,-1.17636962,-1.36551416,-1.21213467,-1.67236878,-1.81107739,-1.85780928,-1.71198832,-1.89023691,-2.08517217,-2.37278329,-1.99249973,-2.07013929,-2.02376984,-1.97744071,-1.43237691,-1.55804211,-1.14550108,-0.924763835,-0.757379273,-0.495653944,-0.47132999,-0.340780819,-0.323134782,-0.249532888,-0.289239289,-0.262654784,-0.147065367,0.086367624,0.100407859,0.316937743
57,-0.379933616,-0.724304114,-0.745937142,-1.15333869,-1.06402168,-1.16318714,-1.18506948,-1.21715169,-1.80025828,-1.91152985,-1.82006558,-1.94250134,-1.93602237,-1.99140904,-1.98825466,-1.67649917,-1.89173516,-1.51593772,-1.58069926,-1.51664814,-0.85356517,-0.678664662,-0.89661877,-0.480636078,-0.455821054,0.066018836,-0.246831597,0.0147049777,-0.132465425,0.357963196,0.178303896,0.337337581,-0.120228134
58,-0.35253243,-0.329059066,-0.783480005,-0.841582109,-0.866912579,-1.20596381,-1.19015933,-1.05291355,-1.32313006,-1.73423907,-1.5776255,-1.81718509,-1.94485075,-1.81613021,-1.63728715,-1.67001479,-1.79660001,-1.59607584,-1.09460263,-1.17727577,-0.793634569,-0.774532695,-0.70781792,-0.418240101,-0.476972362,-0.0991421698,-0.146722463,-0.0761354909,-0.109629649,-0.20100072,-0.166185466,-0.0312459722,0.0658117063
59,-0.158371563,-0.515246542,-0.668986111,-0.671044264,-0.297981681,-0.721635277,-0.740432273,-1.12260782,-1.25957787,-1.34014381,-1.57862004,-1.23937856,-1.54936201,-1.76767085,-1.75587298,-1.41217301,-1.56244509,-1.40376432,-1.40135953,-1.30831125,-0.865853381,-0.790603737,-0.752018417,-0.549175084,-0.418108689,-0.234227344,-0.18402903,-0.0555008916,-0.183345429,-0.107729059,0.0447692278,-0.182068052,0.104192014
60,-0.0888439472,-0.439441528,-0.498584081,-0.677791514,-0.724117307,-0.554706229,-0.959918475,-1.1812249,-0.851411368,-1.39886768,-1.24588261,-1.25651829,-1.37941858,-1.4528388,-1.87513563,-1.56883969,-1.3065297,-1.2884055,-0.986913341,-1.01958836,-0.89771655,-0.756854629,-0.41374798,-0.35482857,-0.0989840782,0.0481567121,0.0554375153,0.151995708,-0.0568777569,0.0146489228,0.140972897,-0.0241430752,-0.171781092
61,-0.30137019,-0.324853993,-0.200075073,-0.45792906,-0.476770907,-0.490184816,-0.672275657,-0.533989179,-1.00166246,-0.907004025,-1.05867756,-0.977693319,-1.20130645,-1.15234122,-1.31734016,-1.30399702,-1.31618419,-1.13714571,-1.18652803,-0.725293995,-0.932555576,-0.834584743,-0.372813209,-0.18698655,-0.498573419,-0.0559033125,-0.191578264,-0.2350473,-0.212858355,0.0917985583,-0.23035436,0.0390632787,-0.0319183248
62,0.0557521647,-0.329709608,-0.432955973,-0.458332417,-0.123245316,-0.293290195,-0.456907114,-0.605529583,-0.566718947,-0.745931471,-0.804382672,-0.808739229,-0.88995711,-0.952861221,-1.12473487,-1.27365252,-0.934773915,-1.13274538,-0.997006661,-0.948853906,-0.905238077,-0.695177499,-0.305675429,-0.156131351,0.041149,-0.0799171782,-0.237800026,0.0231124399,0.0358549008,0.198477141,0.127129302,0.0182091172,-0.185610124
63,-0.0524134413,0.0441159576,0.107849094,-0.079548731,-0.26897367,-0.14996661,-0.149120448,-0.318580448,-0.440405704,-0.487669386,-0.488518687,-0.474115077,-0.74475756,-0.778221129,-0.828919387,-0.97506831,-0.82401094,-1.16086218,-0.535994474,-0.888484835,-0.850626114,-0.691915905,-0.289691453,-0.225489574,-0.224943019,0.135434297,-0.0507333116,0.0853922682,-0.0069335464,-0.228890473,-0.0941998325,-0.150058721,0.168100713
64,-0.0911387209,0.00241865837,-0.00025627029,-0.0791703255,-0.0566810676,-0.10432528,-0.35441986,-0.0835115009,-0.0262986612,-0.418662856,-0.399852643,-0.190857819,-0.486394438,-0.574464078,-0.624759869,-0.761413304,-0.671442408,-0.658941057,-0.660492574,-0.349444013,-0.380671154,-0.540009392,-0.531199118,-0.261613107,-0.230150517,-0.174594875,-0.134159002,0.139047608,-0.0835558461,-0.136104106,-0.136304657,0.0207640591,-0.109678942
65,0.383068684,0.167221128,0.125624798,0.0717378607,-0.167999273,-0.0943113924,0.0115386289,0.0548705403,0.0275588578,-0.384012778,-0.379073498,-0.302129642,-0.218919538,-0.311868566,-0.389525563,-0.223286031,-0.557454433,-0.449685174,-0.293464498,-0.46243123,-0.420513903,-0.242966478,-0.0627499397,-0.292514927,0.0192058373,0.00543663699,0.0660929965,-0.0494333755,0.124288478,0.155402666,-0.0773057757,-0.126742945,0.057702933
66,0.264528809,0.198476148,0.247669613,0.350552402,-0.122620456,0.229377308,-0.00790288772,-0.0516912467,0.213453252,-0.157014475,0.0913745563,0.0276283837,-0.17238344,-0.16380638,-0.19332096,-0.318257141,-0.26026469,-0.0850028268,-0.343570141,-0.118127424,0.0123951683,-0.226964911,-0.312997746,0.0184959028,-0.0296432897,-0.142393396,0.137222663,-0.0121122324,-0.0567884309,-0.00197771591,-0.0654429823,-0.344916167,-0.0057354822
67,0.561443041,0.435274143,0.296173978,0.348954621,0.313637926,0.340024368,0.504502465,0.300764152,0.334684458,0.323692873,0.144322932,-0.148553812,0.148043692,0.145967499,0.0999240287,0.339446078,-0.0362273897,-0.161506278,0.00317806731,-0.169418046,-0.289694757,0.0166289069,-0.0439514901,-0.0285718637,0.1750231,-0.1080443,-0.222447583,0.219161249,0.0650717972,-0.0198244526,0.0391971979,-0.124905547,-0.201876414
68,0.318219917,0.432040564,0.516057703,0.291591793,0.446947154,0.488781945,0.667507323,0.408102338,0.177370206,0.432560972,0.308169695,0.308550853,-0.0145056621,0.137483193,0.211430591,0.24414013,0.150038864,-0.0887076924,-0.303334929,0.196740246,-0.369637974,-0.0140748414,-0.0835479862,0.0471872437,0.128095444,0.0139255066,0.492145212,0.00317852152,0.160183239,-0.0935208464,-0.119406668,-0.260313564,-0.183511026
69,0.562676468,0.603991275,0.617511605,0.418484209,0.454439546,0.429751255,0.800287673,0.36868258,0.463218456,0.591938649,0.695405086,0.385030888,0.385307739,0.637385063,0.551436498,0.618667931,0.473025899,0.38022634,0.199648424,0.0595364428,0.0275477344,0.19707832,0.288003077,0.1631762,0.216148518,0.198978248,0.18876894,0.144470496,0.182019515,-0.0460646853,0.0340138423,-0.0714236246,-0.0555306314
70,0.82413778,0.782688546,0.641093389,0.781602993,0.497149477,0.927576715,0.714056562,0.767319359,0.802210386,0.913119797,0.783767537,0.60072852,0.866613443,0.75011076,0.712802847,0.412244444,0.581955165,0.521694111,0.575574338,0.413834782,0.252032035,0.360631256,0.395155486,0.188339075,0.177637434,0.11443715,0.316932328,0.0714142331,0.0315326551,0.0772103163,-0.10899571,-0.3181602,0.0533034346
71,0.70921823,0.766269412,0.553085664,0.97394941,0.819079819,0.720971385,1.23430455,0.769125986,0.959051576,1.09533751,1.01093359,1.38227826,0.966370419,0.814252524,0.912834823,0.957530328,0.811182344,0.538423823,0.57001783,0.552869759,0.552636892,0.474335536,0.399320849,0.286803583,0.519563126,0.375291266,0.355212662,0.117898195,0.109758804,-0.0103706895,-0.221385478,-0.252789995,-0.190623331
72,0.757436377,0.854452103,1.10265981,1.00460777,0.762359719,0.750136388,0.991028464,0.969926454,1.33136006,1.48749458,1.38417989,1.48871757,1.20876024,1.09244891,1.14021143,0.896031605,0.79223307,0.821687016,0.694017181,0.605873691,0.513592253,0.241013635,0.25322179,0.274785484,0.260042726,0.121589205,0.298377284,0.239366809,0.18001302,-0.0041749624,0.172076878,0.0185330467,-0.101857994
73,0.862377877,1.1627435,1.06491521,1.17361455,1.04197879,1.25547452,1.16185669,1.21789923,1.39033388,1.54683338,1.5733338,1.52340895,1.49549148,1.63704171,1.47545013,0.981772998,0.934369228,1.05984309,0.909687611,0.799207791,0.669707878,0.836848434,0.490292576,0.374941508,0.570215061,0.25147108,0.0673259682,0.12258534,0.137345724,0.0282572872,0.1335679,-0.126719885,-0.216651632
74,1.04097492,1.14110206,1.21526578,1.24645685,1.09860038,1.48035921,1.56051368,1.68320284,1.32582213,1.50078354,1.75131257,1.64378443,1.55635231,1.82291305,1.4530998,1.51281898,1.40473578,0.801018494,1.15049415,0.911926886,0.720973171,0.686667174,0.671887267,0.330142279,0.364141877,0.423029316,0.142459477,0.218986638,0.0912017622,-0.123002617,0.0471840934,-0.0827554683,-0.488168148
75,1.09284029,1.30530675,1.34066964,1.50083349,1.42136931,1.42295535,1.59881088,1.58970659,1.81702998,1.66964944,1.91310301,1.95194148,1.93069797,1.69731094,1.71755613,1.69113276,1.36047147,1.5520725,1.16733577,1.09776539,0.776377509,0.597601615,0.741882651,0.458594952,0.530433263,0.154981135,0.318648515,0.122784203,0.204791287,0.200552064,0.0349737369,-0.229367591,-0.0223681979
76,0.867479634,1.14017328,1.06888127,1.47118404,1.52911688,1.64146063,1.73064928,1.84853871,1.88991799,1.79573612,2.03448092,2.29281766,1.8094325,1.97715451,1.87846502,1.66430691,1.60964286,1.44817963,1.19656974,1.21951043,1.09602717,0.708935529,0.626303388,0.561292406,0.513359783,0.156905782,0.417852203,0.186067617,0.425936018,-0.0124930817,0.18654426,-0.122672217,-0.43646348
77,1.26112995,1.44710006,1.60592519,1.73219133,1.67792196,1.44540298,1.87810912,1.76795179,1.82094238,1.9548956,2.02578406,1.90999974,2.02940735,2.00914787,2.13568902,1.9263742,1.6982055,1.54182649,1.49735933,1.12340097,1.24034743,0.685916209,0.530771397,0.525079763,0.318571902,0.374692094,0.310428742,0.273652082,-0.0504238478,-0.0233743571,0.0133838756,-0.181201962,-0.215746698
78,1.46287552,1.76701235,1.72127728,1.39939479,1.80589432,1.75283374,1.63758112,1.92082416,1.91662251,2.30430369,2.05082728,2.25985456,2.20052887,2.2403518,1.85749005,1.89267378,1.85614253,1.52965533,1.69688812,1.13871744,1.10570411,0.831145436,0.532056323,0.581650026,0.515988385,0.612822026,0.230535739,0.407838063,0.0719711583,-0.0239117207,-0.21824816,-0.151234304,-0.225388716
79,1.41605399,1.65096743,1.69625341,2.02933152,1.86258749,2.1249013,1.97089919,2.21276834,2.23601581,2.24311841,2.31469874,2.01523385,2.0860037,2.04939668,1.95999293,2.05617341,1.81737476,1.48829262,1.81627948,1.26888563,0.973183054,1.00108563,0.593959225,0.704533825,0.403160271,0.538920451,0.35327878,0.097486578,0.00100761393,0.251337038,-0.278263253,-0.0487014357,-0.327526039
80,1.5517299,1.76111403,1.91535581,1.82379211,1.87734773,2.0976008,2.51814009,2.11242956,2.26776913,2.39221976,2.4752977,2.17397788,2.30975777,2.25704517,2.15326795,2.17559569,2.38996359,1.59857617,1.57888502,1.58014292,1.11686384,1.00924003,0.786482148,0.795484001,0.671959506,0.422533952,0.18863829,0.195313223,0.0291578675,0.07326036,-0.373672924,-0.171403845,-0.171885133
81,1.63256501,1.77960231,1.78041519,1.98243057,1.9917634,2.09956016,2.18807344,2.40188189,2.43596412,2.45808514,2.13322529,2.36927211,2.27893078,2.29103455,2.3142834,1.95660557,1.98921948,1.76458515,1.68894131,1.36805419,1.14646248,1.04126569,0.882897496,0.645805375,0.691748717,0.596506958,0.320694588,0.0735900532,0.0410412962,-0.152842595,-0.0348798861,-0.0496959101,-0.226217064
82,1.55694705,1.87333553,1.83554834,2.01289762,2.10483904,2.22459962,2.52982456,2.44970287,2.43485363,2.34914467,2.28572848,2.49857586,2.14735647,2.45048673,2.18820715,1.96712572,2.10094575,1.83369214,1.7124851,1.27103449,1.16887978,0.774462784,0.837087929,0.763647793,0.410305275,0.457791494,0.116166957,0.0667095016,0.337487535,0.00854555637,-0.0733885175,0.0219151871,-0.25047838
83,1.60890024,1.59446388,1.807697,1.81698037,2.21840992,2.38507206,2.33025378,2.34378692,2.26170848,2.50854768,2.44939862,2.47271921,2.31076725,2.33475106,2.33405638,2.40371069,1.96941063,1.91420941,1.84347726,1.18927206,1.3834857,0.973411737,0.90708419,0.601550519,0.797023959,0.425856557,0.257793519,-0.0634913952,0.128125664,0.209525355,-0.0152905016,-0.13349257,-0.131622339
84,1.52428179,1.59157138,1.80317143,1.89229523,2.13795156,2.19050004,2.09033353,2.16937369,2.21236024,2.13311843,2.15555367,2.36674157,2.26059759,2.10331623,2.06045951,2.14644534,1.85438742,1.59878213,1.32918883,1.44506767,1.35234776,0.607102675,0.759012155,0.679281971,0.683180755,0.589889502,0.493609533,0.248686801,-0.0864667026,-0.158771564,-0.162733749,-0.252902152,0.173604606
85,1.67238826,1.75515297,1.77737079,1.96629203,2.03153515,1.84551821,2.10900292,2.17456371,2.18192733,2.19715424,2.36057556,2.09715159,2.41986473,2.40244722,2.09382113,2.08930619,1.98233585,1.65264925,1.64558399,1.19694467,1.25260851,0.94012188,0.719699362,0.595278882,0.589147529,0.230024948,0.0838907911,0.451706141,0.135973866,0.130502396,0.282752828,-0.331859126,-0.0872161599
86,1.0725028,1.5871815,1.91294162,1.7217885,1.73428392,1.88938657,2.40999027,2.29892864,2.08677225,2.2246191,2.18990658,2.13795982,1.96254109,2.17730089,2.25157826,2.08197436,1.84632451,1.88045101,1.75563409,1.51801206,1.34955593,0.979105373,0.552114689,0.764640874,0.516780867,0.42067777,0.329872243,-0.0271305964,0.491345697,-0.0759099797,0.0302741511,0.175208806,-0.20378572
87,1.50669784,1.53011505,1.44669003,1.97033856,1.84637137,1.86890795,2.09553174,2.33273806,2.26340316,2.15189843,1.94388577,1.91741166,2.1519319,1.85026038,2.15950792,1.76045314,1.63722725,1.64297583,1.28477366,1.15854004,1.04714796,0.651389216,0.880205755,0.552326418,0.332880353,0.335218245,-0.00872348494,0.0318944512,0.290967064,0.169719242,-0.234751032,-0.0817831371,-0.16579865
88,1.48240948,1.66254296,1.64797871,1.77855687,1.86879908,1.8634943,1.84728875,2.06883322,1.96666005,1.97758266,1.98191853,1.91928102,1.88729244,1.74255177,1.66225603,1.62306006,1.81749171,1.44440047,1.43920315,1.34391007,0.85154364,0.812975263,0.77828229,0.709794179,0.670071574,0.206961306,0.356869169,0.179830328,0.13963784,0.377672565,0.216088096,0.124572541,-0.199853546
89,1.07379848,1.27804618,1.3708186,1.70247157,1.61854921,1.62020669,1.99793536,2.00193827,1.51802857,1.74168394,1.7746543,1.61796944,1.82005458,1.90892693,1.59485848,1.61407079,1.52216594,1.34237286,1.23466511,1.08836951,1.3420964,0.783566148,0.664046536,0.552224689,0.585402124,0.284673356,0.329182261,0.148906963,-0.104322198,0.0476714915,0.0905982143,0.183696253,-0.114955814
90,0.887781881,1.50516277,1.49459866,1.30874135,1.6314967,1.78488103,1.80287395,1.67738219,1.7010935,1.59549484,1.51704283,1.31594804,1.62629193,1.65789687,1.31935269,1.42623811,1.31268309,1.30908215,1.03145483,1.09361607,0.730261858,0.699824622,0.544720495,0.32546392,0.4249876,0.0122851143,0.301732084,0.110619193,0.123367148,0.0624781296,-0.0830125728,0.140960916,0.1759962
91,1.17319406,1.1756046,1.30259964,1.46743676,1.47181925,1.44313345,1.45164021,1.49453848,1.59602876,1.61475118,1.39612632,1.43664004,1.42173503,1.343959,1.35443902,1.34424286,1.49417633,1.31011164,0.932859062,0.833556554,1.0110836,0.536703074,0.574999835,0.659020385,0.411215923,0.451485741,0.264738696,0.24805987,0.219646663,0.132989822,0.197608722,-0.033313276,0.116661699
92,1.06417299,1.19962409,1.05577531,1.16215251,1.28150445,1.33523081,1.2838374,1.19140051,1.39315474,1.42367433,1.17046823,1.41987837,1.08031851,1.04352548,1.33556587,1.21192217,1.0280082,1.04269573,1.13032056,0.690893315,0.742644483,0.573733488,0.557093515,0.297583408,0.17271811,0.31001222,0.295501856,0.189737832,0.116781102,0.0587137407,0.357920309,-0.0259209568,0.228018653
93,0.834411777,0.847746919,1.09835804,1.09704275,1.08483435,0.995059549,1.17149773,1.11371252,1.31373706,1.41206569,1.00048211,0.855362142,1.08374762,1.44360372,1.26151071,0.717137121,0.841678733,0.968108203,0.981368379,0.943329236,0.830120338,0.541225996,0.745384308,0.483270354,0.432477244,0.211857174,0.344479886,0.330800807,0.289557499,0.12623121,0.32060152,0.136154657,-0.023643432
94,0.633207159,0.56888344,0.865614373,0.935786774,0.987194253,1.00272353,1.15869559,1.01695793,1.14890617,0.952620864,1.15059684,0.990867941,1.06615594,1.09078359,0.988115812,1.1793101,1.00040385,0.84358941,0.811602534,0.652844499,0.753983462,0.6668789,0.681868426,0.278974861,0.0981989872,0.196673739,0.36070977,0.118250412,-0.0448497899,0.126626651,0.205909794,0.393996393,0.215990159
95,0.447669725,0.632988072,0.513825215,0.726086722,0.905540863,0.892902988,0.731329176,0.809503794,0.962646454,0.886678522,1.0837141,1.1206377,0.778313871,0.640517422,0.873711121,0.86130102,0.901378135,0.880389421,0.713119909,0.704448317,0.593743105,0.598180949,0.341567182,0.532923983,0.29990252,0.191578032,0.268659765,0.176803711,0.317092906,0.267689945,0.300740709,-0.0218039229,0.0821735913
96,0.1828616,0.587060463,0.428637338,0.786725116,1.01315395,0.85565519,0.942334255,0.835064707,0.775602897,0.865070953,0.440769431,1.02469281,0.819938155,0.729575231,0.861657306,0.807576799,0.867453489,0.790436153,0.726021308,0.803404108,0.704042963,0.504662575,0.363215199,0.392901482,0.259165249,0.232868835,0.148903272,0.210914077,0.11420357,0.057214952,0.118752917,0.000628005673,-0.137767339
97,0.143259427,0.569281088,0.815305904,0.356822218,0.443985441,0.533903436,0.592628546,0.602074899,0.573097762,0.666089938,0.478334235,0.831942172,0.582850591,0.641785335,0.479080062,0.281140075,0.868033577,0.579322497,0.982201018,0.465854421,0.584917728,0.613261352,0.551855234,0.238250509,0.445944349,0.185722976,0.138285297,0.243637118,0.122909978,0.184623839,0.314115087,0.179264503,0.0209921256
98,-0.0543389881,0.184218522,0.656787566,0.488236729,0.440814158,0.557508431,0.550264382,0.883550575,0.514431412,0.844268681,0.457392653,0.485581359,0.706918899,0.538405544,0.440779383,0.629682943,0.578749083,0.414064563,0.702971746,0.390306543,0.543794866,0.317340932,0.324597276,0.339519628,0.429707956,0.0349126067,-0.00709629986,0.275289982,0.276776682,0.222397785,-0.131432983,-0.261254228,0.269476519
99,0.0729025113,0.017372772,0.213126616,0.369303862,0.316708343,0.466208784,0.384202395,0.491937042,0.518957925,0.151006784,0.53124965,0.342756682,0.417424092,0.418633673,0.378699905,0.543062554,0.670085218,0.227289923,0.584949253,0.142637137,0.302855992,0.387738353,0.112449358,0.208031847,0.385597457,0.36787108,0.492476204,0.166355336,0.425101461,0.447863029,0.31860997,0.279894546,0.303973943
100,0.176962376,-0.0724547007,0.11199472,0.383864058,0.196921011,0.345855078,0.585354306,0.448723219,0.348493399,0.207328633,0.350081711,0.391353395,0.333199467,0.507527446,0.307345787,0.283338569,0.604352793,0.469831105,0.258929102,0.722151552,0.233892208,0.639667048,0.100749066,0.283258598,0.0600476579,0.144351994,-0.0230878487,0.476890664,-0.0491998505,0.531040258,0.178093759,0.0134388668,0.176159075
101,-0.0121447866,-0.100739962,0.148739545,0.19527063,0.0705475765,0.445905487,0.249648779,0.113932645,0.277076249,0.0269330125,0.368278295,0.170327839,0.30396707,0.116300601,0.191418673,0.434304181,0.607362576,0.440475111,0.282322586,0.404260464,0.40352538,0.336492214,0.375974779,0.48850235,0.57135427,0.0868501923,0.296333608,0.10589951,0.35165317,0.27776881,-0.0230344794,0.0849849211,0.0883474828
102,-0.0621729241,-0.122211123,0.14263193,0.107553745,0.182992128,-0.126940118,0.0472779575,0.492843968,0.177113533,0.402004876,0.228501401,-0.0310429066,0.483625948,0.170487466,0.106199168,0.348804618,0.381157608,0.47335408,0.50554607,0.378603429,0.121143228,0.0442057059,0.588407054,0.50463493,0.263156349,0.00893474208,0.189499583,0.4224454,0.430935114,0.0309860169,0.103054392,0.308900858,0.0630429489
103,-0.324675108,-0.0103930787,-0.150382471,0.2153348,-0.295485042,-0.0594777437,0.014196092,-0.153639357,-0.00793198473,0.375579709,0.125348914,0.0153558073,-0.137165348,0.232782828,0.0845663215,-0.0117602974,0.1594165,0.0436660222,0.680424893,0.343154105,0.530152812,0.188670414,0.26960881,0.419440339,0.3139487,0.152900814,0.174971284,0.104388663,0.410747936,0.0944934863,0.0555717752,0.448436919,0.468391252
104,-0.514128408,-0.255553899,-0.0886384028,0.0254355507,-0.260484742,-0.0892556351,-0.150433214,-0.264664555,-0.00147215938,0.0701449209,0.0841309172,-0.257522703,-0.0345809938,0.113321915,-0.0247706277,0.149649068,0.208926013,0.166634113,0.179239692,0.152795702,0.122197394,0.22881817,0.330959136,0.0119503922,0.303680378,-0.0584188941,0.0319336062,0.133344249,0.537377355,0.156887823,0.338437154,0.189620225,0.136850414
105,-0.119663546,-0.284524577,-0.331092871,-0.158095453,-0.121447067,0.175624465,0.104816633,-0.00736943574,-0.136024199,-0.176457875,-0.0472570209,-0.0794653008,0.0779683183,0.261501493,0.256230917,0.10569528,-0.0551129098,0.148211326,-0.0020209961,0.285046946,0.251469267,0.113008551,0.317050024,0.169376724,0.354810188,0.196813081,0.0954692123,0.0573302246,0.311554545,0.0261325661,0.510102017,0.316849551,0.255733305
106,-0.314127431,-0.359173727,-0.556585575,-0.511998101,-0.0954902821,-0.0402611693,-0.327989562,0.157254789,0.0758265288,-0.0653544842,0.0586225088,-0.182705347,-0.083592763,0.0335535188,0.0715398523,0.233653336,-0.0526997723,0.049165545,0.132907799,0.0606789405,0.415542524,0.0130986368,0.260666644,0.0457999867,-0.15471949,0.171146625,0.0429483764,0.425288932,0.35467684,0.359248323,0.10194504,0.141753703,0.324876331
107,-0.354611381,-0.321442756,-0.378521892,-0.362632523,-0.234047466,-0.33638985,-0.101499843,-0.064560656,-0.138383423,-0.157321556,0.0026236364,0.297015998,-0.0288729608,-0.0459919619,-0.0511732053,-0.0129668715,0.0414747526,0.22570865,0.136461127,0.0273246941,0.0938273407,0.160848318,0.170291623,0.323938235,0.272559089,0.00770897958,0.364000538,0.108032605,0.0122955519,0.343626404,0.0787096831,0.103208294,0.426061104
108,-0.565562734,-0.538431194,-0.368724971,-0.215497077,-0.238342672,0.0739200657,-0.214846987,0.0652126513,-0.126272793,-0.26143757,0.0741003284,-0.276097107,-0.172758737,0.0519507774,-0.187022596,0.0104907477,-0.0893802743,0.163172231,0.0268288906,0.0694142539,-0.097368201,0.212063806,0.0418551924,0.180878089,-0.0565940204,0.0293789776,0.0298870253,0.0753354251,0.219975284,-0.02844949,0.205324801,-0.012827734,0.446856834
109,-0.435193888,-0.47966933,-0.499266747,-0.487418767,-0.26616464,-0.334829305,0.0534035412,-0.275591529,0.100433308,-0.460212439,-0.0899455904,-0.0266985126,0.248837711,0.0821810647,-0.17349901,-0.0878319601,-0.1060389,0.0247398168,0.286394618,-0.0681688272,-0.180607711,0.0113680332,-0.0389456435,0.683006206,-0.134350115,0.101498693,0.195798322,0.0977718704,0.2147093,0.332563126,0.394371811,0.451100311,0.142656734
110,-0.699618467,-0.220440796,-0.80072679,-0.14837545,-0.316081666,-0.30703174,-0.0777094315,-0.108850147,0.0908715362,0.0627790335,-0.168280171,-0.0922301616,0.117467836,-0.13648486,-0.297574124,-0.179424409,-0.0238063366,0.0565627779,-0.155970957,-0.158333487,0.00283821454,0.0267860611,0.0558498372,0.418576743,0.168148839,0.222972034,0.124641865,0.197259571,0.138688955,0.215366062,0.270881902,0.414588135,0.375909776
111,-0.486397334,-0.587555139,-0.0858596559,-0.286352681,-0.264907679,-0.455838028,-0.182573849,-0.249636402,-0.194128343,0.0149055717,-0.303267687,-0.00113919832,0.217345146,-0.15770502,-0.2665444,-0.239852722,-0.125440613,-0.184519703,-0.326418117,-0.279871828,0.00384084731,0.120219726,-0.0633030963,-0.081470082,-0.077776268,0.446171226,0.00247057782,-0.0721729069,0.11954391,-0.0646135181,0.157814154,0.174511989,0.362644859
112,-0.614782997,-0.56500999,-0.360788623,-0.367797401,-0.352872437,-0.116372454,-0.460462493,-0.15797612,-0.0843148347,-0.0927656307,-0.161076097,-0.311485833,0.107383402,-0.147389642,-0.186647963,-0.118232019,0.0363499221,-0.168550161,-0.278559325,-0.47535104,-0.150228509,0.086442325,0.0117015799,0.0633999987,0.0483346668,-0.20475102,-0.0834913094,0.0625547714,0.199516697,0.0457909134,0.463726241,0.319994038,0.391639079
113,-0.22929089,-0.262113202,-0.143483447,-0.548951742,-0.241926045,-0.218104239,-0.188088227,-0.194815406,-0.220793556,-0.189130848,-0.205841324,-0.202531433,-0.294525533,-0.233272204,-0.261487222,-0.314438925,-0.231394658,-0.125454556,-0.521302215,-0.222477905,-0.120149386,-0.0507113234,-0.132184339,0.093895392,-0.110790129,0.0950013736,0.110617159,0.0441313651,0.112466277,0.0672435108,0.231439951,0.279375593,0.278493844
114,-0.475961134,-0.350019011,-0.500197677,-0.286123487,-0.317147455,-0.30896292,-0.409125253,-0.259376637,-0.260877952,0.0129888883,-0.0659106638,-0.331194829,0.0392434708,-0.321931388,-0.452309323,-0.278848077,-0.443795569,-0.289978656,-0.323419421,-0.478265264,-0.429048296,-0.354453138,-0.325909243,0.00150323999,-0.332016451,0.124258125,0.121102132,-0.220714732,0.0689736844,0.150820613,-0.127236311,0.199830318,0.261435399
115,-0.103989058,-0.420883237,-0.358714481,-0.210398878,-0.0944448028,-0.34605347,-0.20546927,-0.0486237635,-0.162043229,-0.0635441193,-0.0552597065,-0.204081336,-0.0413979109,-0.400914431,-0.331822635,-0.571260668,-0.335583557,-0.307969139,-0.204561451,-0.36455231,-0.282419297,-0.114146542,-0.221279532,0.0735475891,-0.00615831713,0.0657908528,-0.116660723,-0.0656537838,0.546674605,-0.0731959535,0.12937495,0.0142201563,0.187673015
116,-0.332309617,-0.268963177,-0.526757077,-0.243901458,-0.273957718,-0.0797322099,0.0934508119,0.0630496747,-0.334818278,-0.40296205,-0.266810642,-0.365539666,-0.349393132,-0.26044555,-0.261787863,-0.403941192,-0.442300199,-0.277676162,-0.428469783,-0.441057283,-0.255999771,-0.166773881,-0.405473635,-0.014345351,-0.053756894,-0.004343253,-0.107045586,0.0355483192,-0.0616754071,0.0519061455,0.346628786,0.435040262,0.220909443
117,-0.603312825,-0.455938029,-0.416554405,-0.722186251,-0.220243579,-0.178240824,-0.347865358,-0.0385325171,-0.0206189169,-0.351510174,-0.00470463945,-0.239181735,-0.0606220511,-0.440885655,-0.258751564,-0.694674758,-0.394408727,-0.524453743,-0.326135668,-0.324523533,-0.0436815129,-0.444114501,-0.137290417,-0.0684559693,0.0577802226,-0.243937787,0.0307609196,0.0233721927,0.0400167366,-0.0513594616,0.117611475,0.325982902,0.222685165
118,0.0167294868,-0.377799657,-0.197071326,-0.226570737,-0.290812907,-0.129163961,-0.395478455,-0.103687192,-0.0973968307,-0.248033268,-0.156622576,-0.181019649,0.0710007149,-0.566637169,-0.0681169021,-0.58622526,-0.231471858,-0.376464351,-0.41914205,-0.593704579,-0.268861546,-0.296981923,-0.00893532751,-0.234285604,-0.0626265927,-0.182011918,-0.0291167901,0.119554642,0.098558381,0.215214176,0.0212130392,-0.0768308506,0.14130886
119,-0.228680415,-0.107010449,-0.140830513,-0.276321491,-0.336230807,-0.110261509,-0.380841063,-0.318336183,-0.0756014321,0.0743378854,0.0797168398,-0.230838928,-0.401612505,-0.425867822,-0.475978201,-0.585262384,-0.0835409763,-0.61865341,-0.501444765,-0.479961041,-0.230685787,-0.394592862,-0.167437046,-0.364054839,-0.0663290667,-0.0312492244,-0.240815537,-0.107961748,0.190425901,0.130737558,0.0015615863,0.0395838069,0.127331589
120,0.0562090098,-0.184700214,-0.0843799977,-0.135796636,-0.0711127175,-0.155639035,-0.135933776,-0.243798248,-0.107378047,-0.126817297,-0.221756283,-0.231736277,-0.292321288,-0.375362319,-0.452684175,-0.42024104,-0.473266236,-0.288126181,-0.334882398,-0.324914131,-0.493258243,-0.507238078,-0.148330397,-0.321031647,-0.150771031,-0.0472093071,-0.0694001502,0.0689952993,-0.0403004233,-0.163951399,0.170827911,-0.0373308009,0.14412498
"""]
if __name__ == "__main__":
    main()
