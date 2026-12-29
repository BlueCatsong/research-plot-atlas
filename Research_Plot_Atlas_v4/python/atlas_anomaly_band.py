"""正负异常剖面与阈值轮廓  /  Signed anomaly section   ·   anomaly_band
使用以零为中心的发散色带区分正负异常，叠加正负等值线和极值定位
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_anomaly_band.py --case 2 --palette balance -o myplot.pdf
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
        "seed": 702877757,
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
        "seed": 820789639,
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
        "seed": 1206612241,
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
        "seed": 1502602418,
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
        "seed": 780719140,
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
        "seed": 931235230,
    },
]
KEY = "anomaly_band"
OPTIONS = dict(
    width=1.75,
    size=5.4,
    marks=10,
    markers="os^Dv<>phX*+",
    styles=["-", "--", "-.", ":", "-", "--", ":", "-.", "-", "--", "-.", ":"],
    fill=False,
    font="Times New Roman",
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
0,0.0472112294,-0.0606125685,-0.0184677808,0.0472391421,-0.307488705,-0.11269697,-0.0910779256,0.0103748365,-0.0777878604,-0.282787371,-0.0593337712,-0.0847846041,-0.283676204,-0.398141444,-0.572539027,-0.512427747,-0.229635717,-0.654953822,-0.566107908,-0.390343452,-0.598439504,-0.325526167,-0.265585072,-0.357181104,-0.132233002,-0.148121809,-0.0212408017,-0.112576778,-0.247463396,-0.269561537,-0.35827288,0.0846066947,-0.0763975665
1,-0.0254082198,-0.0785385951,0.0330918588,-0.316887893,-0.100578312,-0.0200358077,0.166745659,-0.302009739,-0.110165703,-0.0660754346,-0.182946583,-0.159781877,-0.168065775,-0.181337514,-0.162947727,-0.417397075,-0.235346931,-0.340134588,-0.529575474,-0.50426324,-0.492827755,-0.249865713,-0.266064961,-0.181158359,-0.219703036,-0.0941006751,0.105259989,-0.152162609,-0.142296026,-0.121540592,-0.111267652,-0.204306952,0.0227839558
2,0.0502481142,0.0501495126,-0.268763193,0.102522772,-0.139597286,0.0998834693,-0.101124766,-0.403570599,-0.127072025,-0.209995912,-0.221229151,-0.410028283,0.107255792,-0.373546863,-0.15811725,-0.306142243,-0.343500526,-0.390694049,-0.453005121,-0.69618541,-0.481235546,-0.357771745,-0.203149086,-0.399973964,0.027724538,-0.134171331,0.0328987099,-0.1800795,-0.293827478,-0.370050436,-0.139828816,-0.321686363,-0.049178825
3,0.0168048886,0.216354393,-0.00982451805,0.0980877666,0.0888851956,-0.156158488,-0.0691446737,0.0828030308,0.0884900469,-0.281963987,-0.0111252864,-0.15763401,-0.218915656,-0.367083514,-0.254205476,-0.525651927,-0.541109273,-0.154364903,-0.510588818,-0.601302281,-0.52230138,-0.328776829,-0.394534973,-0.0502134027,-0.0986029067,-0.0942925156,-0.146440051,-0.173200369,-0.159789259,0.0342999358,-0.19180343,-0.40473,-0.124991978
4,0.1387097,0.274191312,0.199538611,0.0795681725,-0.193310117,-0.0712602102,-0.155824312,-0.249162749,0.00347731425,-0.0391075898,-0.0978196746,-0.273443923,-0.134530042,-0.159189297,-0.156857417,-0.230210662,-0.188471173,-0.526140387,-0.626604497,-0.472033055,-0.431515209,-0.323808432,-0.519011205,-0.263210589,-0.11996568,-0.24078242,-0.0409781826,-0.083743363,-0.149332681,-0.245985084,-0.309728497,-0.243602708,-0.355596365
5,0.40693552,0.157496841,0.202755969,0.0935802862,-0.00798164055,0.0584846132,-0.124812959,-0.181118746,-0.0955413542,-0.0737066056,0.0576841693,0.00313800404,-0.276523167,-0.222623718,-0.1217995,-0.49426484,-0.354027658,-0.620105884,-0.187336998,-0.481962765,-0.577731114,-0.678767694,-0.268887492,-0.55501076,-0.335561427,-0.154204066,-0.0981492435,-0.0980915057,-0.144505631,-0.0836708022,-0.0237336996,-0.213065433,-0.352891421
6,0.565891151,0.0846430268,0.0764344592,0.148126516,0.0811525994,0.295027626,0.108244804,0.0498383342,0.0154289167,-0.033604364,-0.10149474,-0.0877079958,0.107960652,0.0660259395,-0.352579537,-0.306438436,-0.37868614,-0.424211567,-0.379949947,-0.215026245,-0.306559839,-0.417745965,-0.47777248,-0.221825041,-0.448168332,-0.13881161,0.0145133517,-0.0929758183,-0.428924319,-0.154934532,-0.239885086,-0.253262589,-0.24697123
7,0.269379517,0.159136943,0.36538416,0.335062548,0.138056521,-0.0458402018,0.209173278,-0.259372003,-0.123528427,0.239233034,0.0877572456,0.251995946,-0.105104084,-0.197957627,-0.0852293514,-0.0921921664,-0.367508159,-0.332556846,-0.23346873,-0.5653873,-0.518841382,-0.279960643,-0.342973518,-0.0313858619,-0.288685168,-0.307385736,-0.140929798,-0.0486495147,-0.074759145,-0.187303554,-0.277144494,-0.215723407,-0.392179904
8,0.581126275,0.45630565,0.398863763,0.202437212,0.181062696,0.104628452,0.0143497131,0.0887505576,-0.0922565305,-0.116268659,0.0208249033,-0.164520118,-0.021427258,-0.208407145,-0.355237273,-0.110880766,-0.527376539,-0.392014815,-0.654005016,-0.402225589,-0.237710775,-0.305770721,-0.298367128,-0.150075432,-0.0607230359,-0.0391053565,-0.174406747,-0.363952904,-0.0732927754,-0.167242212,-0.0682479982,-0.410414135,-0.209700231
9,0.390225242,0.431069594,0.224238599,0.247130392,-0.0178265127,0.174599396,0.136637629,0.203623106,-0.00212843927,-0.238894685,0.0891594461,0.217524433,-0.133709316,-0.158142794,-0.273492422,0.078329306,-0.115877615,-0.4223562,-0.166527661,-0.236520488,-0.347652299,-0.359860286,-0.21425756,-0.173852911,-0.163742536,-0.0434828113,-0.26130712,-0.170208121,-0.32664251,-0.162887871,-0.599039869,-0.258724009,-0.363016915
10,0.72086685,0.388053872,0.284613238,0.455996929,0.289145895,0.0941842701,0.0586472184,-0.0901073912,-0.0495923584,0.492801699,-0.0402196064,0.0481878716,0.139563274,0.229813484,-0.12805973,-0.266109684,-0.179918101,-0.13027135,-0.161896005,-0.289281538,-0.375503251,-0.295695486,-0.278176932,-0.184808817,-0.152322029,-0.171035891,-0.123815603,-0.319464876,-0.239516263,-0.122824555,-0.372129052,-0.294877561,-0.20799115
11,0.236834551,0.294991448,0.282176664,0.510985282,0.422697661,-0.120158361,-0.0249679941,0.0432441032,-0.154562681,0.0539620629,-0.0655769877,0.103593257,0.134103525,-0.183250352,-0.135775333,0.0039292214,-0.162059754,-0.257429638,-0.298480336,-0.243654019,-0.228887604,-0.158770248,-0.28566348,-0.195920756,-0.191237485,-0.45208728,-0.191896027,-0.232828259,-0.126808754,-0.0997690419,-0.170172793,-0.383708943,-0.287719774
12,0.371748794,0.374263107,0.129296057,0.565104753,0.620508727,0.258788705,0.137955763,0.0223422431,0.28560225,0.181852431,0.0370981214,0.0276242829,0.0950074977,0.0478805871,-0.245599411,-0.0764071057,-0.117459097,0.0279110925,-0.46050534,-0.348535361,-0.119443259,-0.419690962,-0.414505063,-0.372767188,-0.330790421,0.131489895,-0.165902151,-0.0369648096,-0.120013933,0.00500220377,-0.167783044,-0.328693978,-0.285206475
13,0.419358503,0.43695572,0.448102762,0.232998967,0.374599346,0.318398748,0.259908096,0.14059483,0.194685282,-0.0179047927,-0.0299088215,0.163170171,-0.104403147,0.141787152,0.231436339,0.173507357,0.148496276,-0.0735036092,-0.125546004,-0.113798365,0.0337142596,-0.282013748,-0.0507961763,-0.28815684,-0.163977155,-0.18540879,-0.120908196,0.124227128,0.0654493733,-0.0814693688,-0.20903233,-0.344296439,-0.404901304
14,0.831648974,0.436559186,0.55496932,0.334783914,0.242163506,0.297969516,0.0936445235,0.263716088,0.405556614,0.23226552,0.0286040196,0.483959425,-0.0795630401,0.424286839,0.298860848,0.00487361355,-0.110116714,-0.204138147,-0.16743958,-0.0480280176,-0.244344499,-0.188608652,-0.403773876,-0.180488742,-0.0862062283,0.0802069866,-0.18327831,-0.148875646,-0.0895134736,-0.314873029,-0.34790972,-0.055400381,-0.447162141
15,0.699280277,0.416503462,0.453036437,0.383086519,0.386407578,0.13389684,0.383763453,0.1326406,0.0714716599,0.370204788,0.122556294,0.143931005,0.060141776,0.339166565,0.255495481,-0.0554863092,0.180992631,-0.172817683,-0.0276486393,-0.113326641,-0.0796591622,0.104002607,-0.155223462,-0.057405358,-0.099174957,-0.254438287,-0.210158549,-0.224407452,-0.0465011345,0.0221788925,-0.09875177,-0.281989403,-0.26373375
16,0.482844466,0.517783935,0.694608041,0.512490014,0.3988796,0.655586085,0.368754366,0.00861848813,0.209757951,0.280766226,0.130092789,-0.141086386,0.199811578,0.278971044,-0.0484825253,-0.0169053845,0.375988991,0.0967151075,-0.0963580224,-0.191439806,-0.124628229,-0.0939563055,0.226548611,0.0689496694,-0.320715176,-0.165948914,-0.0346101438,-0.00866996816,-0.135341794,-0.482653464,-0.266488182,-0.114521455,-0.377126222
17,0.458421657,0.390588179,0.396746121,0.506812549,0.161618652,0.275142135,0.317457898,0.134454366,-0.0173270047,0.147191397,0.393325481,-0.00140950067,0.165105511,0.0980629181,0.391386775,0.041530657,-0.00800084235,0.422066537,0.134381004,0.133590906,0.0854340037,-0.0565385639,-0.0631138394,-0.392734449,-0.185563476,-0.24577718,0.0558281541,0.0547160381,-0.150536445,-0.233412131,-0.206828611,-0.112593634,-0.501718367
18,0.698320471,0.462220906,0.684086961,0.572636894,0.320928198,0.190435303,0.243417044,0.192112649,-0.145763845,0.00780337913,0.0862306462,0.123316581,-0.100795237,0.17046563,0.218007607,0.398402108,0.226864709,0.334890174,0.0795590009,0.116150297,-0.120132198,-0.112375263,-0.180403363,-0.133909202,0.197022014,-0.0766406152,-0.0693832611,-0.28338337,-0.411867486,0.0209645926,-0.0533437857,-0.350596907,-0.334305213
19,0.736473489,0.440707197,0.298838612,0.482907896,0.559765664,0.368024092,0.204930922,0.252957791,0.155789043,0.180352505,0.0970472455,0.341846717,0.196073599,0.191535189,0.166642159,0.135788417,0.171144795,0.396951729,0.090165536,0.0705017269,0.0606541463,-0.176210716,0.115731546,0.235028418,0.0732537732,-0.0407862223,-0.25585284,-0.271101622,-0.0680882356,0.0202215645,-0.287774145,-0.48943404,-0.160697128
20,0.397239619,0.39520039,0.788921108,0.536927782,0.763017342,0.252398609,0.0874213041,0.303304157,0.36621151,0.0672824446,0.397681592,0.172596901,-0.0628146411,0.279127758,0.503297337,0.327998109,0.036324304,0.403324541,0.0620831284,0.222264988,0.0951972391,0.233341123,0.133996272,0.0313600383,-0.191636475,0.0726089525,-0.212483504,-0.0237744592,0.096779464,-0.0136309882,-0.139548807,-0.0495928873,-0.349878574
21,0.561503791,0.521876963,0.557805447,0.701306239,0.432450877,0.611190227,0.168126875,0.247754913,0.420119592,-0.037781113,0.351389938,0.103259925,0.219598968,0.448729751,0.142565662,0.351072018,0.482225728,0.399305317,0.0448156646,0.161902192,0.203423137,0.237639951,0.206273703,0.0561486562,0.18980545,-0.0568844161,-0.0912298794,-0.0192782605,0.0207297331,-0.350962861,-0.286449354,-0.215653461,-0.207029336
22,0.584349355,0.490773419,0.597567492,0.510145404,0.572531958,0.44504529,0.219273609,0.43731046,0.203732622,0.0427625296,0.136294918,0.174217774,0.202444056,0.332772267,0.311910871,0.426580157,0.362149764,0.150417193,0.221626921,0.30369315,0.0101605625,0.0115406387,0.264648691,0.23123776,-0.212489888,-0.0868375932,-0.1480145,-0.153056142,-0.086920418,-0.132102474,0.121145396,-0.11860511,-0.353357643
23,0.760444318,0.72799284,0.82418991,0.487555306,0.643631057,0.500436307,0.48235264,0.622566094,0.373780676,0.201758767,0.409472672,0.323761405,0.220102142,0.251606353,0.463612128,0.544269049,0.341955724,0.403657643,0.0814973513,0.349829667,-0.0372523415,0.18769203,0.234521535,0.130170517,-0.101188457,-0.102744385,-0.0327064239,0.00851401018,0.100967206,0.241253064,-0.143157049,-0.147679855,0.112674968
24,0.894046493,0.857141714,0.905114527,1.09446947,0.841980706,0.764685453,0.747489489,0.648723329,0.303916032,0.463612653,0.332947667,0.385929458,0.338656332,0.326761421,0.371909915,0.323595491,0.387248162,0.460333046,0.181482513,0.201044602,0.310535559,0.226413978,0.40338269,0.180717708,0.0474339435,0.062238861,-0.075899329,-0.173768935,-0.0288283188,-0.0589426598,-0.211721206,-0.0532463611,-0.261188718
25,1.03054624,0.977528218,1.15260739,1.17357874,1.02284648,1.145964,1.0892357,0.699922871,0.64438381,0.581627488,0.35465436,0.521328645,0.35336115,0.498692067,0.579472607,0.580631374,0.635649671,0.407332729,0.364487623,0.25942354,0.296545407,0.0926838947,0.0948806318,0.232501659,0.486961825,0.0352345656,0.0491027918,-0.0260403948,0.0313512155,0.0496657109,0.0487998505,-0.428588459,-0.209710836
26,1.13509663,1.12522592,1.2679238,1.1344145,1.35138285,1.07801613,1.38669736,0.896974308,0.882653532,1.17692255,0.545826039,0.885803335,0.450668729,0.762728332,0.540104416,0.188997231,0.298078096,0.467231186,0.430411235,0.474133024,0.658288501,0.258307122,0.171040133,0.0416828771,0.109823772,0.176601225,0.0880709983,-0.116786947,0.0890814832,0.142215757,0.063715198,-0.110574592,0.16637584
27,0.884211358,0.915385158,1.57879934,1.418387,1.50301562,1.54046968,1.25225959,1.45869714,1.21988417,1.19649296,1.2472673,1.00321687,0.89663626,0.469176595,0.685276082,0.687021175,0.723864947,0.607318341,0.332319604,0.363794003,0.507267071,0.509707512,0.22411501,0.26857946,0.207140684,0.298229782,0.133302906,0.171557485,-0.189533833,0.0362953008,0.0165388685,-0.129521101,0.0793860485
28,1.02183007,1.25207948,1.63923989,1.77092428,1.66199387,1.52375117,1.763873,1.94533125,1.39492581,1.27736052,1.27606006,0.964570327,0.961838533,0.989819041,0.690625535,0.974008762,0.613834329,0.579776693,0.670419847,0.731040897,0.368075552,0.44595523,0.370701338,0.11524351,0.0231105412,0.184344218,0.13836646,0.126384557,-0.0283413957,0.0897400204,0.0640644702,0.0460533802,0.110406347
29,1.09632498,1.30941854,1.61456825,1.96320094,1.95813789,2.04073383,1.9672103,2.11204822,2.04556876,1.82354658,1.78736183,1.24636426,1.35976412,1.27466552,0.794485246,0.855668621,0.790529376,0.755533209,0.778080808,0.529809622,0.288169781,0.578303108,0.295723713,0.176578794,0.0869602904,0.0626994532,0.355892708,0.161947006,0.0492559733,0.131353661,0.151425002,0.130202732,0.0730791021
30,0.989858839,1.53854515,1.59064843,1.61547362,2.1605624,2.00206998,2.20203558,2.22364506,2.51521432,2.1635475,2.15069442,1.82185321,1.57997389,1.42947771,1.07930956,1.09948085,1.12023777,0.695548264,0.687600184,0.605974782,0.493683542,0.46420107,0.189576973,0.052862088,0.568788862,0.147267161,0.0219525696,0.135281126,0.179715558,-0.212008543,0.0537012364,0.0739801587,0.245872936
31,0.915704749,1.22192153,1.53364048,1.64429561,2.01477209,2.3386103,2.5218723,2.46619389,2.70584368,2.25260347,2.49299987,2.05794805,1.89156805,1.96232056,1.75959254,1.42930457,1.51529429,0.889449875,0.778134724,0.733787043,0.77049209,0.521773415,0.401804032,0.315572495,0.402395285,0.239741086,0.0379259787,0.0253548107,0.228992159,0.074067394,0.0799325521,0.391139836,0.0395957939
32,0.633360397,1.08271275,1.61293738,1.58429801,1.7501717,2.23345803,2.23596484,2.65012865,2.42320283,2.48870616,2.72069898,2.49103172,2.11814085,2.09755581,1.88471152,1.82473958,1.35128423,1.13444218,0.769367257,0.708088414,0.601651368,0.627420428,0.508800878,0.248666509,0.455112606,-0.0177170222,0.314950107,-0.240914487,0.117861318,0.0531108674,0.293508305,0.447085063,0.409412537
33,0.554000906,0.872170218,1.11066946,1.41872831,1.75925784,1.72704503,2.49978521,2.31884393,2.61285397,2.74397955,2.55990123,2.53031919,2.1669465,2.21742411,1.98240222,1.66616635,1.79706898,1.02261036,1.07745958,1.10127515,0.7917277,0.633896037,0.57617185,0.181079529,0.382366594,0.264632306,0.0342146911,0.142222485,0.159920996,0.16930071,-0.00214994706,0.221432818,0.280232188
34,0.233168559,0.435420653,0.719715729,1.14720832,1.4841315,1.96104094,1.95074676,2.40054792,2.36536457,2.69614644,2.55456238,2.56096083,2.37839197,2.28793558,2.59061855,1.98005899,1.66188941,1.60846333,1.19551856,1.04031844,0.897290267,0.560850104,0.51387329,0.487531041,0.369968156,0.0920107212,0.157746227,0.195138352,0.297188229,0.22124608,0.373666799,-0.0875563621,0.332593531
35,0.184294351,0.429180263,0.620172474,0.551693001,1.25007518,1.38141092,1.8061162,1.96741555,2.05400158,2.47723485,2.54828935,2.70730026,2.66043509,2.47341825,2.05747214,2.00231727,1.77686421,1.95274231,1.32837173,1.22377206,0.914361234,0.882159704,0.792847109,0.177394624,0.218522397,0.464840744,0.0102741917,0.149586693,0.452251394,0.0913282799,0.383752286,0.135488628,0.114529186
36,0.0460840727,0.157016528,0.0649062948,0.386795563,0.730864169,0.999840568,1.36599212,1.43275145,1.90708135,2.0867865,2.26763646,2.27811568,2.27402263,2.14590688,2.23744904,2.21049028,1.79273683,1.78823399,1.56286372,1.31311219,1.24570062,0.93111113,0.743229587,0.502095282,0.193306994,0.543030056,0.304882067,0.303610864,-0.0257608076,0.204074916,0.145484986,0.148040395,0.40924644
37,-0.192809799,-0.242818272,0.127896413,0.12691335,0.509928233,0.652096848,1.22843897,1.1553565,1.3341592,1.84753322,1.93347173,2.15317245,2.18879244,2.03735125,1.90180442,1.9966382,1.79362466,1.80243324,1.30540499,1.38043858,1.13629034,0.82582478,0.670867114,0.560487244,0.374213982,0.477393661,0.453674781,0.308235417,0.464006692,0.0330859374,-0.017852635,0.422749038,0.52145339
38,-0.337825659,-0.376668942,-0.0523954724,0.0450397907,-0.0645207658,0.448740444,0.553072908,0.716424981,1.08555396,1.33284171,1.30967073,1.73672724,1.83203309,1.5689763,1.86010689,1.71468188,1.90276216,1.52351591,1.36768431,1.16064304,1.18892693,1.00528485,0.63408661,0.605973852,0.474671408,0.415794955,0.276875715,0.00194350603,0.326581162,0.073435491,0.506980676,0.54608734,0.292971963
39,-0.333087834,-0.218045985,-0.129716814,-0.184309799,0.185345263,0.311572796,0.558472101,0.807252647,0.629761863,0.96269452,1.16240454,1.20953062,1.39209041,1.43353772,1.46163886,1.75611078,1.79561869,1.62800848,1.29163287,0.992823364,1.12467408,0.8335513,0.98855337,0.534576704,0.536840058,0.433164187,0.452557052,0.245519193,0.287841951,0.170684353,0.322843009,0.0283973696,0.275805207
40,-0.361722032,-0.425161644,-0.260283672,-0.0899587595,-0.12442102,-0.0137506217,0.303116472,0.477285591,0.628197381,0.615353302,0.717441572,0.704491529,1.10293468,1.15640996,1.15109986,1.59389902,1.39281027,1.32278836,1.1174808,1.06988338,1.04641949,1.09974354,0.779003179,0.649226864,0.482103479,0.404981838,0.188845885,0.0303004638,0.0718337913,0.227285646,0.292314295,0.43672613,0.448929273
41,-0.517531768,-0.317023552,0.0914595337,-0.325697272,-0.1217459,-0.136349428,-0.12226961,0.0951616885,0.429230856,0.494952216,0.489696124,0.496635269,0.850612442,0.775111118,0.500113982,1.09630405,1.0239971,0.937005189,0.978976243,0.844004535,0.797286966,0.78022188,0.649398131,0.506538166,0.438373277,0.277187642,0.192447854,0.185085968,0.24620855,0.147850409,0.172792606,0.174189469,0.48762209
42,-0.241185553,-0.398070886,-0.3343325,-0.274156244,-0.0639847758,0.121508475,-0.025853374,0.29268046,-0.23093846,0.14487802,0.32484894,0.333203084,0.294635763,0.626534255,0.542199678,0.614223439,0.844261957,0.801489816,0.851017544,0.723783094,0.685089737,0.59382193,0.496641288,0.286201845,0.452810416,0.176780415,0.0750088796,0.173425762,0.289896804,0.194039917,0.303542409,0.232404558,0.305950057
43,-0.612711681,-0.605993496,-0.166564182,0.0103589591,-0.186200802,-0.3952021,0.0147145847,-0.191862056,0.0631038899,0.0791441593,0.0238239123,0.41094947,0.259501889,0.313113211,0.240596752,0.744560942,0.475291968,0.606614721,0.69883789,0.484140887,0.453678377,0.481332709,0.202001127,0.518026404,0.671813927,0.213419569,0.56277557,0.308983514,0.145240329,0.235416193,0.241789301,0.31525501,0.612041285
44,-0.590614241,-0.322396427,-0.24181205,-0.176749927,-0.322290736,-0.131580202,-0.356794171,-0.0360953317,0.0977204089,-0.0628907241,-0.0176820441,0.266030674,0.122779214,0.191117832,0.213304072,0.258274723,0.370695285,0.445665855,0.574417283,0.459193225,0.406169068,0.434978242,0.416285057,0.538748063,0.345031005,-0.00514792146,0.102447678,0.334576802,0.11516208,0.303326505,0.19749531,0.364289683,0.093907722
45,-0.579348339,-0.589207095,-0.46234663,-0.424327516,-0.264358589,-0.196981291,-0.219131545,-0.000291741545,-0.0834842304,-0.214560457,0.12211221,-0.0517008842,0.0944496623,0.150257842,0.0948866191,0.0202495023,0.242937096,0.00966851773,0.026005314,0.33911758,0.376291818,0.38084587,0.352394245,0.0238568291,0.240980499,-0.0585968644,0.116143792,0.32162931,-0.0316827908,0.275518505,0.238299976,0.445716616,0.200710281
46,-0.266263735,-0.632863502,-0.471997131,-0.427994062,-0.499948354,0.0259654085,-0.360354782,-0.150516195,-0.0242921884,0.0532877021,0.0290052045,-0.217176223,-0.085221168,0.0383790563,0.0564252615,-0.206785443,0.190851726,0.248124854,0.309540362,0.342901541,0.382198941,0.228834459,0.241888847,0.229018973,0.191543509,0.0828618375,0.319799784,0.188252454,0.132151038,0.216133588,0.19613623,0.279546025,0.290303069
47,-0.458815124,-0.255283663,-0.376648251,-0.331713564,-0.316566128,0.125269624,-0.281001355,-0.295164806,0.0186165325,-0.233493277,-0.0788556795,0.0964621034,0.106705753,-0.139516465,-0.0964729117,-0.11211865,-0.0351648662,0.0548836758,0.0740529592,0.17548058,-0.0673023233,0.223390053,0.223053926,0.0484181493,0.190064989,0.33330807,0.201351319,0.0837771028,0.208022279,0.258763065,0.198402916,0.182573072,0.2083247
48,-0.326531895,-0.41448788,-0.56124488,-0.263562167,0.0511244618,-0.199478546,-0.206965923,-0.293885909,-0.0942142701,-0.0389133587,-0.220241108,0.0762393437,0.148578718,-0.110586952,-0.0821627144,0.0143197172,-0.119344066,-0.167510217,0.0767004353,0.101266977,-0.188604549,-0.0439553493,0.200834696,0.369819421,0.0819378994,-0.00762958212,0.0241811515,-0.0169354407,-0.0211027933,0.334429065,0.342255171,-0.0205948556,0.338405217
49,-0.254164942,-0.361315386,-0.44389195,-0.246525576,-0.305721562,-0.28744177,-0.347887641,-0.154344067,-0.10282941,-0.124986574,-0.0905912152,-0.356728432,-0.246795661,0.0085395651,-0.146958062,-0.223907671,-0.133430438,-0.0616862671,-0.14872893,-0.121544893,-0.025042043,-0.0172150058,0.100160498,0.104949393,0.00599428656,0.197137844,0.0603919055,0.0896334571,0.0687934099,0.267609301,0.321472534,-0.0598974737,0.216734315
50,-0.374897089,-0.412493324,-0.451307126,-0.270895019,-0.46154189,-0.37274292,-0.0849582844,-0.209163804,-0.201117815,0.0983024694,0.155324545,-0.0162780398,-0.277260871,-0.203965609,-0.30079068,-0.190439876,-0.166720651,-0.1212461,-0.31003593,0.0526753242,-0.0567325747,-0.192382874,-0.0371636373,-0.134186081,-0.146155272,0.118454941,0.145784309,-0.0521162316,-0.0616212663,0.290595962,0.26829189,0.264658178,0.322781132
51,-0.503412312,-0.589531673,-0.326887932,-0.235981766,-0.314607226,-0.297796683,-0.227257152,-0.269381411,-0.265974946,-0.162109181,-0.0234178066,-0.153209833,-0.483245527,-0.266684522,0.0621649735,-0.27148992,-0.293741497,-0.326520821,-0.219172056,-0.180796368,-0.199161668,-0.0882393419,0.11543113,-0.0959060163,0.00321952483,-0.0473828068,0.0669114513,-0.10643403,0.448371984,-0.109245467,0.0327788928,-0.00526863284,0.387579524
52,-0.4942144,-0.547719211,-0.163736836,-0.359833476,-0.410879174,-0.0195188251,-0.0812475124,-0.269840797,0.136837035,0.121705971,-0.161724678,-0.198804196,-0.0962652025,-0.293083862,-0.203758,-0.1942783,-0.441727563,-0.250928165,-0.347577428,-0.353591339,-0.236986423,-0.105120627,-0.0955581555,-0.0123543577,-0.157382097,0.0310679612,0.0577484024,-0.157406665,-0.00423092882,0.170088681,0.292091439,0.154149874,0.251546125
53,-0.277707773,-0.419127097,-0.383344527,-0.286190012,-0.269143598,-0.0857685394,-0.390288475,-0.207029383,-0.127867619,-0.116363696,-0.142650056,-0.240355324,0.0432165199,0.0632230696,-0.589488126,-0.362215825,-0.10340635,-0.446591837,-0.270058582,-0.18545635,-0.343386904,0.024446255,-0.119887074,-0.450274905,0.161896269,-0.0527681567,-0.000195302278,0.247322833,0.0575591742,0.129739556,0.399709137,-0.379294815,-0.0207259902
54,-0.34293128,-0.129578277,-0.338544032,-0.375796077,-0.459531578,-0.268782256,-0.320792618,-0.305517188,-0.297571747,-0.258747765,-0.136659237,0.0434761739,-0.375921319,-0.371413844,-0.264735102,-0.262967232,-0.328414793,-0.363869163,-0.407281138,-0.276941315,-0.198853071,-0.34604362,-0.196476213,-0.361300424,-0.335419533,-0.103842913,-0.105670991,0.0247758755,-0.0223514086,0.17122466,0.0254373891,0.117060109,0.309789583
55,-0.365834337,-0.249922389,-0.270131177,-0.28804655,-0.2365844,-0.0333096186,-0.317822931,-0.1236542,-0.526152756,-0.18641673,-0.0454831227,-0.264144242,-0.475680473,-0.23722586,-0.314419634,-0.493836053,-0.342819667,-0.206680403,-0.528700932,-0.124415534,-0.652640592,0.0283641148,-0.437425436,0.0607701935,0.252790313,-0.0850219883,-0.1818068,0.123489155,0.0972580909,0.120473574,-0.0664756292,0.0954649821,-0.0460432059
56,-0.127593292,-0.379711331,-0.150747632,-0.406012077,-0.331803202,-0.368768654,-0.0942056473,-0.168660926,-0.123690127,-0.425020208,-0.183974953,-0.0924532467,-0.119690649,-0.273636675,-0.343450171,-0.631111851,-0.220492291,-0.172236041,-0.535350809,-0.493059291,-0.516778698,-0.340606904,-0.224604497,-0.307712714,0.154649238,-0.26238054,0.0743003288,-0.149002136,0.0366243936,0.114246651,0.201951313,0.0664231803,-0.0323281644
57,-0.26749102,-0.25928544,-0.0959207678,-0.517392332,-0.327346145,0.0190294034,-0.0203198729,-0.0464482697,-0.305279072,0.0774811201,-0.385761541,-0.228179545,-0.153483462,-0.218129004,-0.513887549,-0.643692076,-0.496466514,-0.415566805,-0.341795971,-0.436407408,-0.14448683,-0.419133089,-0.217584919,-0.19932867,-0.289956472,-0.180376778,-0.184502213,-0.0869250276,-0.22104036,-0.106159859,-0.191559995,-0.0786700313,-0.0818179876
58,-0.0580186288,-0.337349183,-0.203176279,-0.402835094,-0.34994673,-0.126377512,-0.436793446,-0.147150881,0.0143322536,-0.0879729207,-0.0083559327,-0.0538448947,-0.375825711,-0.244438367,-0.440140822,-0.483749862,-0.283692563,-0.449137556,-0.289051419,-0.526691021,-0.560451212,-0.64117294,-0.296327251,-0.0804585682,-0.00933295563,-0.154981733,-0.122435952,-0.120454574,-0.161620902,-0.0629632405,-0.0184829068,0.030203055,0.248162225
59,0.104608699,-0.177890241,-0.074617325,-0.376806307,-0.339166213,0.088673693,-0.259551309,-0.173786791,-0.11623418,-0.149808217,-0.101902924,-0.276405627,-0.220782622,-0.606893348,-0.256566213,-0.570977099,-0.559935175,-0.60798146,-0.532998945,-0.491075538,-0.45868242,-0.338307656,-0.246977895,-0.42322345,-0.646633451,-0.112695512,-0.551769536,0.239317604,-0.181243918,-0.132436265,-0.169157552,0.0441885053,-0.333125937
60,-0.160739226,-0.0702116999,-0.0761427256,-0.353901879,-0.295761805,-0.0956102839,-0.113568332,-0.40668873,-0.0218858332,-0.188393241,-0.334358383,-0.21785161,-0.0095510104,-0.327637933,-0.10631943,-0.542848034,-0.75557339,-0.486090268,-0.721884379,-0.323558299,-0.617266696,-0.604782776,-0.373095242,-0.662290567,-0.530420282,-0.006636903,-0.0956926268,-0.00316711172,-0.126521941,-0.120133724,-0.222937059,-0.0831316492,-0.0285898844
61,0.0819321453,0.0100267291,0.0652320234,-0.481197801,-0.0553401613,-0.123427579,-0.0701180806,-0.128709177,-0.14684566,-0.210027029,-0.167626682,-0.288880464,-0.154550714,-0.204324237,-0.483214533,-0.28730417,-0.715369815,-0.635364241,-0.59501789,-0.645185503,-0.571679273,-0.916284618,-0.501014146,-0.452058618,-0.343172716,-0.411249051,-0.482762207,-0.367792961,-0.229006921,-0.19709139,-0.402649166,-0.036735835,-0.33826849
62,-0.184895531,-0.258730154,0.106063403,0.0223452484,-0.179026445,0.0469788571,-0.144881775,-0.188522911,-0.177074669,-0.101196824,-0.313654226,-0.285028415,-0.20003948,-0.394193688,-0.25804635,-0.380570512,-0.580550986,-0.500065981,-0.802245424,-0.623272083,-0.398951131,-0.584523626,-0.459431856,-0.41922138,-0.492808845,-0.493273533,-0.325740609,-0.303716202,-0.273525061,-0.124367625,-0.059032716,-0.335712476,-0.257872231
63,-0.0655450404,0.194333579,0.237688569,-0.0049005886,-0.194947527,-0.292606324,-0.193241525,-0.275350632,-0.0685015129,-0.358392788,-0.181466257,-0.366274209,-0.300327367,-0.438492997,-0.478564045,-0.578064371,-1.08388971,-0.708086224,-0.605594047,-0.702092164,-0.763339129,-0.752769927,-0.851557777,-0.555161029,-0.730158139,-0.336391975,-0.264587494,-0.0868152476,-0.442537851,-0.183454668,-0.362370092,-0.378090137,-0.252134099
64,0.0405469341,-0.127735194,0.0646722296,-0.0403272751,0.115616845,0.0205272524,0.0601649459,0.191360489,-0.0845400067,0.0079467538,-0.236619724,-0.387974307,-0.384274308,-0.716519136,-0.879119389,-0.572044298,-0.74250127,-0.866786526,-0.939540477,-0.842523802,-0.801472848,-0.993142843,-0.859534875,-0.622593977,-0.502224002,-0.709322702,-0.525548152,-0.545700211,-0.138979086,-0.390947484,-0.266779107,-0.148665466,-0.255609506
65,0.0253535508,0.186301063,0.206770205,0.355733846,-0.259062088,0.00894378765,-0.0920134438,-0.235972363,-0.122893426,-0.465876878,-0.159873035,-0.356704904,-0.246552465,-0.521941772,-0.656978012,-0.789286198,-0.716688047,-0.772650746,-0.855920951,-0.779705796,-0.727980586,-0.894995302,-0.872549031,-0.65281747,-0.611675538,-0.787946549,-0.506724099,-0.69350985,-0.454763617,-0.420453033,-0.3271658,-0.533538051,-0.464796398
66,0.0332853603,0.104070612,-0.0175588858,0.249491701,-0.186312072,-0.268181276,-0.0299809545,-0.194689215,-0.424381844,-0.288241961,-0.183861101,-0.0122857935,-0.751054574,-0.474762835,-0.619597475,-0.709154855,-0.803133881,-1.24501145,-0.843852204,-0.840102851,-1.02003787,-0.873886975,-0.627936683,-0.945625778,-0.69190202,-0.544221552,-0.760094315,-0.419228415,-0.92525492,-0.285910947,-0.610656031,-0.41857795,-0.594150245
67,0.180067364,0.265320785,0.203253465,0.243026229,0.117184707,-0.305165066,-0.180573324,-0.245710866,-0.403601892,-0.332126466,-0.651769877,-0.57796668,-0.438444271,-0.808090109,-0.83682852,-0.912692674,-0.686796125,-1.13676829,-1.3410814,-1.05099503,-1.04229851,-1.05882303,-0.899288929,-0.857104803,-0.689938363,-0.783383971,-0.583549196,-0.59715236,-0.542855021,-0.440068289,-0.524276182,-0.588955368,-0.411956927
68,0.331077166,0.16240589,0.158987711,0.0380186471,-0.180536207,-0.12873407,-0.0640478195,-0.560074556,-0.164347721,-0.250063156,-0.822138551,-0.564580066,-0.639891592,-0.42682992,-0.805271863,-1.10800967,-1.25060312,-1.28296837,-1.20391868,-1.05782781,-1.40258043,-1.18932003,-1.09642765,-0.710304447,-0.986325014,-0.683131068,-0.621319856,-0.305782595,-0.697715386,-0.634627182,-0.518248945,-0.391759777,-0.499609315
69,0.361073572,0.161272933,0.169318849,0.0624752193,0.101717803,0.0157667371,-0.206330714,-0.222365901,-0.286992067,-0.453949779,-0.454235274,-0.681546458,-0.779339682,-0.945550219,-1.14089652,-1.22414845,-1.27476158,-1.2747333,-1.2145387,-1.45830689,-1.25121156,-1.26128802,-1.3741182,-1.14959188,-1.09506746,-0.829832549,-1.04376738,-0.729908662,-0.788076656,-0.735308719,-0.457032367,-0.501595564,-0.743900307
70,0.216656207,0.439766291,0.395718571,0.0168512444,-0.025075343,-0.00324718343,-0.131424252,-0.340198567,-0.502449588,-0.861443313,-0.897863756,-0.592799325,-0.989756509,-1.01824592,-1.02977226,-1.16940068,-1.19687062,-1.26477424,-1.17279145,-1.06643819,-1.33261951,-1.51223281,-1.32559837,-1.2113767,-1.04071678,-0.91788157,-0.790871636,-0.8424486,-0.83687534,-1.04515169,-0.831787539,-0.85615555,-0.826700026
71,0.261641119,0.362131885,0.218547731,0.112671996,-0.0373554535,-0.392109454,-0.591751006,-0.691887634,-0.493157716,-0.996871979,-0.655277532,-0.863129323,-0.999300768,-1.31614655,-1.35268652,-1.25738357,-1.39025406,-1.35817293,-1.76341587,-1.62780327,-1.50928408,-1.50300509,-1.51105573,-1.15736132,-1.11976469,-1.18234273,-0.980419879,-0.805937258,-0.935368699,-0.596414572,-0.543125427,-0.677291378,-0.662783486
72,0.345121806,0.154472089,0.304970716,0.177396688,-0.216100978,-0.706591425,-0.420176098,-0.503936106,-0.684691218,-0.843667747,-0.587853264,-1.00983789,-1.15406228,-1.15173592,-1.35510487,-1.22648853,-1.72868824,-1.46801271,-1.74600874,-1.48853187,-1.89864131,-1.47761275,-1.16835952,-1.52539993,-1.18655229,-1.05137339,-0.92794179,-1.09186801,-0.945102096,-0.788503127,-0.68125167,-0.865903526,-0.623469931
73,0.161658568,0.186362302,-0.0202887765,-0.10166829,-0.18552017,-0.497479238,-0.423312655,-0.593351851,-0.568520617,-1.04963936,-1.07303413,-1.23719535,-1.10219018,-1.54988355,-1.51190283,-1.62424329,-1.49222325,-1.66233479,-1.98082406,-1.83525284,-1.97021969,-1.63030629,-1.49409193,-1.42886329,-1.43375581,-1.34676111,-0.942030396,-0.742101175,-0.875302374,-0.813789273,-0.685853366,-0.651030684,-0.620679607
74,0.249801755,0.0888311198,0.178160242,-0.171017762,-0.353111256,-0.387059786,-0.305208622,-0.829406214,-1.04509609,-0.9453659,-1.2539983,-1.20583995,-1.44407988,-1.32940985,-1.67022773,-1.74687119,-1.64726989,-1.93442915,-1.75226982,-1.77132236,-1.85148924,-1.74288138,-1.53656889,-1.51100347,-1.51391727,-1.3250863,-0.94275822,-1.12219423,-0.949805266,-0.826537672,-0.667466528,-0.725347252,-0.781236552
75,0.0443119445,0.11171761,-0.0101464112,-0.033699653,-0.319524849,-0.487565988,-0.481228615,-0.990896997,-1.03229983,-1.0996264,-1.28300343,-1.54385568,-1.27883197,-1.91409621,-1.68733604,-2.10008545,-1.66550806,-1.95396946,-1.94555669,-2.11222296,-1.78291457,-1.82426221,-1.6314093,-1.66659347,-1.51704975,-1.36125924,-1.09534287,-1.18416632,-0.616746487,-0.830813675,-0.550074294,-0.879600723,-0.843818386
76,0.131963776,0.426379924,-0.0327450298,-0.20186564,-0.360385544,-0.321314986,-1.02492346,-1.2511404,-1.13099433,-1.07477188,-1.36150863,-1.76137473,-1.85056522,-1.67113962,-1.85200267,-2.04202986,-1.90094907,-2.05573502,-1.77218797,-2.02817478,-1.90942758,-2.01231159,-1.68122091,-1.58240284,-1.22291149,-1.24598796,-1.46153177,-0.809622103,-0.732342232,-0.686940277,-0.721034458,-0.757589794,-0.666934182
77,0.185962889,-0.146646233,-0.215465315,-0.319199391,-0.520653305,-0.713069107,-1.05543513,-1.28057303,-1.3170823,-1.52855494,-1.40840063,-1.6710192,-1.87110113,-1.71025258,-1.84169031,-2.06666585,-2.06669426,-1.9827092,-1.9295018,-1.79814786,-1.79195349,-1.63129662,-1.73730952,-1.55395299,-1.44830283,-0.86795512,-1.30740758,-0.778189484,-0.892999824,-0.659716121,-0.620385743,-0.635072644,-0.39074825
78,0.215410257,-0.14822229,-0.0747367249,-0.27929153,-0.635639727,-0.587411627,-1.12670956,-1.27919335,-1.47638717,-1.25857509,-1.74630268,-1.63563263,-1.87464848,-1.82934685,-2.1965944,-2.25636472,-1.91002374,-1.87220307,-2.06935106,-1.71663538,-1.96389743,-1.70328192,-1.6076711,-1.4476544,-1.22153757,-1.05810535,-1.0078812,-0.885148101,-0.716858522,-0.756133498,-0.734486641,-0.514225035,-0.400033668
79,-0.10842464,0.0341968108,-0.107562101,-0.189995444,-0.575559072,-0.686317451,-1.20522406,-0.954036839,-1.54396723,-1.68872196,-1.76336233,-1.74175093,-2.07831357,-2.07657961,-2.07788936,-1.97173046,-2.04336344,-2.06207945,-1.98057435,-1.86346987,-1.82956045,-1.82181425,-1.52496553,-1.39762485,-1.31396861,-1.22674754,-0.78967667,-0.826995509,-0.616032423,-0.672048109,-0.675840081,-0.627528079,-0.646187039
80,-0.10390694,-0.0910045827,-0.252953866,-0.555060498,-0.816271284,-0.753116957,-1.19917136,-1.40305703,-1.48430028,-1.62693021,-1.88293117,-1.8992921,-1.96503989,-1.96203218,-2.14478225,-1.78414916,-1.74065846,-2.00059644,-1.84296172,-2.10782416,-1.81195239,-1.54948819,-1.47489493,-1.36803677,-1.08323124,-1.11686027,-0.934561862,-0.942937806,-0.443553555,-0.481025226,-0.360949298,-0.642655807,-0.322925389
81,-0.140043998,-0.453425703,-0.470011047,-0.687722545,-0.757376594,-0.812943191,-1.17028553,-1.54543117,-1.57149589,-1.6363412,-1.86485353,-1.97332122,-2.07493596,-1.83214649,-1.69449069,-2.08974906,-1.7855579,-1.85107264,-1.76326701,-1.71876669,-1.63593358,-1.51713588,-1.53904194,-1.50271202,-0.698758383,-0.788014136,-0.67200489,-0.665068988,-0.660880691,-0.528140807,-0.606408582,-0.446091505,-0.133654981
82,-0.0886908593,-0.212179596,-0.532769115,-0.687835597,-0.680113738,-1.29153718,-1.11708775,-1.43981935,-1.64771568,-1.79267341,-1.95872898,-1.97521928,-2.08687499,-1.6514335,-1.89981574,-1.87822279,-1.62283289,-1.74749908,-1.57854175,-1.51216079,-1.35750581,-1.22458064,-1.27435491,-1.23518082,-0.808064554,-0.691140236,-0.753748798,-0.480249429,-0.711213717,-0.448877344,-0.404089804,-0.32017876,-0.468862168
83,-0.195624612,-0.376036584,-0.394692383,-0.437889367,-0.831501889,-1.07148261,-1.27755705,-1.12581851,-1.38951751,-1.75656582,-1.74829158,-1.86396691,-1.99194948,-1.91005499,-1.60502751,-1.62913034,-1.66296138,-1.47016836,-1.46298835,-1.62751252,-1.33071281,-1.07780806,-1.0805093,-1.03006602,-0.890114845,-1.01267436,-0.421429038,-0.473041359,-0.396063176,-0.392020887,-0.547357023,-0.266946444,-0.23149038
84,-0.354606769,-0.294199427,-0.256778765,-0.681691239,-0.702268451,-1.10652541,-1.02556112,-1.26589961,-1.60526725,-1.45312146,-1.64892987,-1.81619711,-1.6131136,-1.65662368,-1.63147444,-1.57660311,-1.31475556,-1.50118952,-1.06252255,-1.2682605,-1.09808666,-1.14664502,-0.927079334,-1.00313589,-0.870209557,-0.924736226,-0.408332417,-0.544584979,-0.269443578,-0.392733653,-0.510991465,-0.421972812,-0.32706948
85,-0.510593345,-0.389569314,-0.185315973,-0.79056394,-0.813743518,-0.981281434,-1.02878662,-1.275469,-1.38164867,-1.58134822,-1.64479049,-1.77514832,-1.76651717,-1.45576839,-1.27517805,-1.4856027,-1.38693575,-1.02500414,-1.18459273,-0.956186207,-0.937041301,-1.05499156,-0.608474561,-0.658837412,-0.59813851,-0.272935817,-0.405208914,-0.390062899,-0.586070579,-0.502718215,-0.2959346,-0.403426475,-0.335372127
86,-0.465970363,-0.481601849,-0.488479391,-0.564247163,-0.885949772,-0.868002806,-0.696778279,-1.41449522,-1.58095504,-1.22411614,-1.57504052,-1.57016909,-1.26525982,-1.31336199,-1.00777825,-1.18734052,-0.993869641,-0.820192679,-0.839876057,-0.836357341,-1.03325695,-0.620748026,-0.676448405,-0.626067215,-0.667690702,-0.575659286,-0.537677017,-0.196221687,-0.386005557,-0.164409853,-0.167958399,-0.0585437602,-0.337050057
87,-0.374388882,-0.604452035,-0.466961377,-0.638961818,-1.02751324,-1.05402296,-0.964139291,-1.29837558,-1.41529579,-1.27957879,-1.47911211,-1.35837355,-1.25624978,-1.13958887,-1.16072935,-0.854969092,-1.08735069,-1.07071868,-1.07602696,-0.696564446,-0.553331612,-0.770005669,-0.361655143,-0.166436388,-0.13209056,-0.336710872,-0.433154499,-0.0450414848,-0.32667246,-0.193848343,-0.097177587,-0.247230603,-0.313251122
88,-0.0845846587,-0.451232747,-0.535630379,-0.555864128,-0.646770922,-1.26713524,-1.04911635,-1.04016324,-1.13180057,-1.16349021,-1.19569773,-1.33617246,-1.19412115,-0.917066382,-1.00317607,-1.2036591,-0.790321539,-0.596376427,-0.347714009,-0.585408142,-0.531867956,-0.181650177,-0.69440833,-0.478401281,-0.248705187,-0.177770639,-0.331787368,-0.359753928,-0.255815708,-0.2386675,-0.020180507,0.0191659509,-0.227380952
89,-0.400556613,-0.447906932,-0.642598877,-0.548756226,-0.638821184,-0.967354739,-1.08464752,-0.992677281,-0.963221607,-1.03088282,-1.09724745,-1.02330366,-0.753203179,-1.06015446,-0.770173314,-0.69258317,-0.632993909,-0.376667582,-0.464056162,-0.396139625,-0.323662789,-0.363360611,-0.330702952,-0.328147005,-0.390597974,-0.178676002,-0.0797002705,-0.0571518695,-0.183706342,-0.163470818,0.140107658,-0.185332458,-0.0401886308
90,-0.126016468,-0.322805924,-0.302336558,-0.661526189,-0.64211738,-0.837307406,-0.705313932,-0.970061238,-0.826527567,-0.712692526,-1.05823169,-0.927059039,-0.892763732,-0.434977786,-0.660026186,-0.572958473,-0.541081108,-0.297175081,-0.247181837,-0.441360967,-0.121899219,-0.257181853,0.0545646876,-0.056396963,-0.140864923,-0.124165532,-0.0610284143,-0.00459325136,0.0909662082,0.078242709,-0.159918256,0.0908467878,0.174389166
91,-0.681427659,-0.433301432,-0.59591375,-0.695038674,-0.731434192,-0.709570732,-0.812088006,-0.767239524,-0.963912081,-0.708343441,-0.883911715,-0.889790389,-0.871036442,-0.441010718,-0.56621793,-0.392738578,-0.384348022,-0.109017742,-0.122381443,-0.0660939025,-0.000541018666,0.137656802,-0.131783198,-0.195099156,-0.173865912,0.00911611771,0.106848068,0.122748481,-0.277504895,0.0852585231,0.210741529,0.384891362,0.0320155359
92,-0.465700278,-0.685581533,-0.499168411,-0.656803394,-0.444437131,-0.396177556,-0.664063625,-0.372765408,-0.731938979,-0.541875918,-0.695640327,-0.463150382,-0.575267417,-0.531115083,-0.165440867,-0.151963504,-0.308943314,-0.341687738,0.111663364,-0.0509109612,-0.35143249,-0.0387833139,0.169557443,0.013161374,0.0829464143,0.135414138,-0.0685571772,0.0860297653,-0.204311159,-0.106630129,0.172456495,0.166027426,-0.174387613
93,-0.353873114,-0.381371731,-0.451815341,-0.231805291,-0.568425802,-0.315014845,-0.64257301,-0.540111506,-0.554295881,-0.514445342,-0.494055356,-0.460490313,-0.371181878,-0.198764424,-0.50646839,-0.0871351719,-0.0537706286,0.0434963664,0.0819569613,0.167996372,0.316000744,0.271086885,0.0615822708,0.149075098,0.0766744639,0.0372145364,-0.00235799483,-0.205749018,-0.0611870655,-0.11580922,0.139598884,0.259658473,0.106702453
94,-0.711278236,-0.316616251,-0.506941458,-0.405345239,-0.0993544161,-0.34900767,-0.485618028,-0.744033137,-0.396325317,-0.588510621,-0.673056085,-0.287544162,-0.451510905,-0.171689542,-0.397309267,0.0557669379,-0.100969083,0.350203796,0.101065278,0.340408415,0.396124244,0.230889149,0.35610306,0.385711393,0.0634253164,0.033090901,0.133868559,0.148648051,0.0480848783,-0.214182707,0.278285011,0.136997538,0.420424208
95,-0.61440449,-0.841130921,-0.420773854,-0.469434603,-0.247585016,-0.731103329,-0.419015687,-0.475949174,-0.327772796,-0.261783076,-0.158402487,-0.221838548,-0.209105537,-0.176409304,0.127839197,-0.194459955,0.247903094,-0.0895684658,0.19218159,0.349384293,0.34677535,0.383475352,0.539811603,0.0420727185,0.486660185,0.0983491051,-0.00640561946,0.20032653,0.127251132,0.0410999128,0.202199203,0.142103626,0.275168359
96,-0.572368045,-0.296515913,-0.404656213,-0.568056858,-0.588284437,-0.43390913,0.00531481277,-0.413469068,-0.369424344,-0.179045319,-0.352760854,-0.228425257,-0.0873775917,-0.072844704,-0.162788564,0.315655107,-0.0563573657,0.220737698,0.330668584,0.283735023,0.31436275,0.450493117,0.204827923,0.296671305,0.200186382,0.276173021,0.181213146,0.0250953499,0.0717345857,0.331991949,-0.0743440895,0.209150457,0.238800109
97,-0.40508015,-0.439432059,-0.161740314,-0.4126324,-0.214683271,-0.32239617,-0.487533165,-0.190807968,-0.0757448807,-0.485716472,-0.362880418,-0.0788887339,-0.131591993,-0.172396174,-0.303373586,0.215283142,0.0924712883,0.253202596,0.0983324461,0.19699506,0.383742908,0.224701493,0.126844969,0.117683054,0.153175503,0.315493318,0.130083766,0.133385446,0.19956326,0.433813353,-0.0175673625,0.092657036,-0.0199529283
98,-0.815587504,-0.223802343,-0.168263195,-0.439132877,-0.484849215,-0.455430219,-0.263094497,-0.352761808,-0.116614636,-0.203461971,-0.178350959,0.0323001429,-0.108802519,0.0484388969,-0.0195127926,0.416969802,0.0628866668,-0.119079003,0.327983236,0.411732597,0.229385694,0.218158753,0.269808711,0.462260972,0.0100373042,0.109857392,0.0760269863,0.279662742,0.200916519,0.186727923,0.299484896,-0.0669546948,0.206524861
99,-0.466758035,-0.370892534,-0.388966697,-0.339461722,-0.222206871,-0.189957604,-0.32867552,-0.322636754,-0.0930497084,-0.12867886,-0.228663794,-0.0917142209,-0.202760082,-0.0544814663,0.129502978,0.0562166776,0.271828923,0.125300488,0.1566327,0.36752869,0.18164161,0.18878842,0.305331837,0.126600119,0.252763331,0.405864696,0.346241483,0.0622878475,-0.0339544493,0.0855454512,0.402241805,0.424971524,0.161312516
100,-0.598937019,-0.0635199623,-0.367275905,-0.0330768446,-0.406482394,-0.120337807,-0.0282679897,-0.0803216207,-0.0130723248,-0.320324222,-0.158520013,-0.348999958,-0.0861532043,0.0468208324,0.153073506,0.275409585,0.245158836,0.117170139,0.255491214,0.0268115106,0.0506404332,0.208664453,0.206300375,0.109239309,0.113536289,0.0202214093,0.271441642,0.0975464443,0.0540941519,-0.0419080367,0.295412679,0.134365916,0.180634217
101,-0.284268055,-0.257172206,-0.453067816,-0.518427157,-0.295728425,-0.2246737,-0.248580802,-0.238911349,0.156687574,-0.223969282,-0.336757613,0.124913091,-0.0874537878,0.162793584,-0.104869066,0.130027613,-0.0536550449,-0.0150514611,0.137963704,0.306755518,0.299917057,0.182525415,0.0613157026,0.0803489402,0.121496724,0.0684502192,0.335410752,0.351424814,0.10678624,0.289914618,0.336682712,0.343478746,0.409385713
102,-0.326147427,-0.576045911,-0.349246387,-0.49537838,-0.285851288,-0.282766988,-0.193600453,0.136378928,-0.228801729,-0.152732364,-0.138609292,-0.159538977,-0.058529799,0.160903854,-0.0480263311,0.215409703,0.354836918,0.368820059,0.326855677,0.415108158,0.428022718,0.209992514,0.225807249,0.241435753,0.403667395,0.0134129498,0.025109159,0.110266821,-0.213093184,0.220022309,0.175944846,0.434825363,0.264240002
103,-0.681480738,-0.286038005,-0.507365204,-0.42879085,-0.375053321,-0.307737691,-0.319868639,-0.0386090351,0.0125878362,-0.242207833,-0.0780217906,0.069800444,-0.144551632,-0.165915822,-0.0586903573,0.056956785,0.244125745,-0.0146104086,0.112204548,0.0821330755,0.190107303,0.201371476,0.185469454,0.16483339,0.00643225996,0.333147741,0.236354156,0.0414533761,0.00999713331,0.132098252,0.148417305,0.22822055,0.682269466
104,-0.640007314,-0.496326261,-0.649683125,-0.324749987,-0.34423348,-0.172398047,-0.0797080436,-0.110014452,-0.225619093,-0.0198153716,0.00577431964,-0.35772196,-0.146455983,-0.0224132782,0.0378932703,-0.106196761,0.121293212,0.0887506476,0.1169606,0.527122765,0.150133141,0.406002421,0.276547249,0.0620031962,0.328551007,-0.0988582349,0.175695222,0.191250851,0.160853172,0.279274018,0.373425808,0.570611136,0.188419011
105,-0.291949882,-0.621146383,-0.449184413,-0.632227103,-0.297537873,-0.23149399,-0.200078723,-0.0699912522,0.068850743,-0.139394908,-0.0472590287,-0.131340026,-0.149636783,-0.145831047,0.105384844,0.0887700203,-0.124979961,-0.161296234,0.215928675,0.00746325469,0.143213394,0.153463227,0.331113757,0.353502357,0.172648049,0.173301319,0.337475707,-0.0817968302,-0.0231208687,0.274701917,0.486632592,0.185563614,0.124726749
106,-0.510485752,-0.583690682,-0.464120143,-0.319092238,-0.259380323,-0.148081846,-0.249184116,0.0233482448,-0.310568412,-0.0587009631,0.149320457,-0.151147222,-0.134168712,-0.21673101,0.0156336013,-0.0748993527,0.0327495081,0.00891832471,-0.264395775,0.0950600152,0.278592646,0.0260367473,0.0722008398,-0.0318989182,0.157212502,0.0406723834,0.152570938,0.0145182434,0.1911165,0.116415927,0.298553273,0.530962531,0.0440701421
107,-0.587315397,-0.638761785,-0.435942195,-0.556497323,-0.314950097,-0.458919515,-0.28538628,0.212682295,-0.0952934054,0.0733667398,-0.156467206,-0.441978237,-0.0255793091,-0.103245141,-0.170473239,0.209855393,-0.145223648,-0.103007693,-0.0448764359,-0.027488452,0.0955130398,0.257010976,0.0382126343,0.118537731,0.0823787798,0.224117918,0.138170772,-0.00370363539,0.218138006,0.42723569,0.25897418,0.330910938,0.359634635
108,-0.574481167,-0.412258178,-0.401916555,-0.636539792,-0.185339042,-0.319610145,-0.444653859,-0.0867648846,0.0373218893,-0.100027358,-0.300207853,-0.260940633,-0.0288989858,-0.0671202265,-0.284674737,-0.0833475865,-0.126496661,-0.0165171502,0.098038972,-0.0633155794,-0.0255203339,0.00367102414,-0.0496058031,-0.0513136539,0.188166854,0.0433639302,0.165189595,0.216793645,0.171701199,0.222037826,0.105695644,0.178364991,0.198849471
109,-0.392739331,-0.286808253,-0.590170877,-0.395892761,-0.388611062,-0.306478054,-0.0138677795,-0.0994030076,-0.104299896,-0.232898705,-0.115422873,-0.148102877,-0.0395117122,0.216747493,-0.390283027,-0.175833705,-0.292631574,-0.146072782,-0.00459378017,-0.000849015356,-0.0356240501,0.0113120696,0.162764108,-0.0531276199,0.337526352,0.159142261,-0.0869305812,-0.107664022,0.0605460006,0.241056374,0.321346001,0.142753476,0.300635389
110,-0.353953551,-0.233894396,-0.302740208,-0.748671328,-0.367693742,-0.214825907,-0.252830384,-0.035590607,-0.161475875,0.135504751,-0.611924197,-0.142273134,0.129715222,-0.285336987,-0.556337075,-0.45320384,-0.424959435,-0.12556468,0.0174481913,-0.0762322282,-0.191038927,0.268537619,0.0427801153,0.113815441,-0.0641583546,0.0162187146,-0.175540257,0.157067354,0.169637391,0.061782998,0.0468843898,0.137138719,0.467592303
111,-0.294850803,-0.584950055,-0.595710453,-0.346536924,-0.329458475,-0.231438517,-0.351713775,-0.101032642,0.0164123481,-0.0978227171,-0.30972512,-0.0619180558,-0.0823000276,-0.0522979121,-0.456279134,-0.507814649,-0.181836947,-0.109837645,-0.0616947371,-0.21203832,0.0616655106,0.0918085516,-0.0403137645,-0.0263959843,0.0260056436,0.105277679,0.0196378517,0.184956275,0.101004829,0.236257211,0.249957141,-0.00451542718,0.348748868
112,-0.510898395,-0.526752223,-0.477095852,-0.262280171,-0.368835941,-0.230225727,-0.406766945,-0.0326790151,-0.178129577,-0.30089114,-0.24369261,-0.275226878,-0.117933162,-0.362068833,-0.109641765,-0.246998219,-0.20245099,-0.254780257,-0.0717172807,-0.118852989,-0.0520285927,-0.125488152,0.0169306242,0.181816224,-0.160845373,-0.0161611264,0.0235132623,0.0918761422,-0.00603424903,0.152876371,0.277823158,0.159848234,0.0248321534
113,-0.506413275,-0.405440687,-0.274437511,-0.788151527,-0.275814668,-0.130383256,-0.213068784,0.0937537995,0.00380186602,-0.0953778413,-0.108998651,-0.221331074,-0.0123139047,-0.273247997,-0.355084734,-0.414694896,-0.314765364,-0.24301639,-0.0184476984,-0.310144342,-0.291055371,-0.0215078633,0.0207851341,0.114424362,0.136221698,-0.281817764,-0.044377077,0.270455355,-0.0737801411,0.0219168497,0.145416607,0.420141963,0.177251095
114,-0.216943341,-0.357264798,-0.363956785,-0.346007061,-0.334314727,-0.362026839,-0.366076764,-0.0712166616,-0.0411323618,-0.0741535201,-0.25621161,-0.101761154,-0.313911266,-0.166199568,-0.399044443,-0.403078441,-0.394347378,-0.235547765,-0.276378837,-0.177383526,-0.233610217,-0.185621303,0.115307714,0.279965652,-0.0876118518,-0.0327567735,-0.0607932394,0.00543291139,0.253546095,0.275668543,0.00920737458,0.122786794,0.233302093
115,-0.18324015,-0.454327181,-0.329799531,-0.557172682,-0.250291413,-0.248515006,-0.23897686,-0.213811788,-0.129471356,-0.147968863,-0.0688600797,-0.284238402,0.00650616692,-0.277658518,-0.183572093,-0.362656119,-0.558461731,-0.273212759,-0.401326531,-0.423798913,-0.425433365,-0.297740799,-0.20457787,-0.317911719,-0.223507771,0.141915127,-0.07848886,0.184165886,0.0649891553,0.134144914,-0.198348823,-0.18885958,0.0819129637
116,-0.142870214,-0.0899351705,-0.308895301,-0.25943988,-0.419599548,-0.167511887,-0.175577929,-0.160837727,-0.0430934313,-0.0300138103,-0.058494446,-0.555710909,-0.170698468,-0.372009248,-0.383862307,-0.269554123,-0.539376364,-0.31851774,-0.50734274,-0.30522814,-0.385954928,-0.38665509,-0.188263565,-0.175194254,-0.149542793,0.0912226911,-0.110474756,-0.0726767317,0.0288456324,0.0386921376,0.378414054,0.088176178,-0.0901817757
117,-0.204350363,-0.269521475,-0.408096296,-0.596901365,-0.116290805,-0.295872167,-0.22899511,0.0320808416,0.0827774483,-0.014324178,-0.241769861,-0.286529899,-0.452721334,-0.19527265,-0.481604357,-0.110011027,-0.302613902,-0.463736511,-0.396222463,-0.257773648,-0.386327927,-0.379995186,-0.0319169426,-0.340446683,-0.135371391,0.0309149255,-0.179710871,0.113769034,-0.200874002,-0.124641057,-0.0879376523,0.110436285,-0.0152388331
118,-0.152104044,-0.460640582,-0.268282256,-0.544407513,-0.317481857,-0.262185975,-0.116593457,-0.362870944,-0.022393513,-0.138821078,0.118305379,-0.17228988,-0.10718437,-0.0644928202,-0.510496756,-0.47301853,-0.41546871,-0.0768500022,-0.202147992,-0.23661725,-0.501384961,-0.377023048,-0.15907378,-0.00726371025,-0.356664833,-0.175940754,-0.158084144,-0.251464043,-0.0530194383,-0.133633077,0.197529537,0.0801575749,0.0624061106
119,0.0132016173,-0.202484212,0.0374650828,-0.106876212,-0.0145206868,-0.280952619,-0.0811105358,-0.12604103,-0.138217659,0.00684495981,-0.354837816,-0.186355706,-0.0834710886,-0.494416364,-0.166726907,-0.425962386,-0.388221137,-0.684242065,-0.648368055,-0.284387485,-0.0663697732,-0.358022164,-0.206124758,-0.379316928,-0.0894772835,-0.0180221623,0.00456551817,-0.0350544685,-0.0640359296,0.00419480808,-0.0642661072,0.0556647208,0.00392489462
120,-0.126926126,-0.118456645,-0.0205589955,-0.242175205,-0.238913357,-0.21995059,-0.314733832,-0.237156809,-0.236599329,-0.0958411997,-0.185570448,-0.32330076,-0.169134642,-0.194348359,-0.190964201,-0.487998544,-0.449175585,-0.798538194,-0.584295891,-0.535256374,-0.639546356,-0.28073538,-0.252216971,-0.369423096,-0.073787143,0.329670036,-0.084904981,-0.269497847,-0.0169956327,-0.153240761,-0.130119835,0.140221649,0.0947859396
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.45711478,-0.1566952,-0.0261046227,-0.221733721,0.00420389571,-0.0387446672,-0.146791655,-0.19398214,0.118074743,0.0368483522,-0.0222223701,-0.199576543,0.183768313,0.271712836,0.390903825,0.226892743,0.360950961,0.341206108,0.23317094,0.174943615,0.291508993,0.582193475,0.292391432,0.24656073,0.315021818,0.294868105,0.0824410723,0.120717036,0.227442675,0.193498981,0.0856503896,0.154120029,0.437343193
1,-0.40580541,-0.353531521,-0.479205809,-0.0608121994,0.0569115855,0.0552423905,-0.278348334,0.132830152,0.112555351,0.0621444158,0.0416213922,0.151234964,0.140694385,0.292193674,-0.216030724,0.0588441842,0.555079646,0.299572371,0.15222249,0.393909784,0.508966612,0.57275181,0.385233009,0.308343587,0.237326108,0.0712134891,-0.0167295011,0.0935461235,0.097360458,0.443201009,0.148119701,-0.0763670535,0.23221594
2,-0.365502382,-0.334907435,-0.310739818,-0.123358446,-0.201337564,0.0849749097,0.0741219251,0.0788218273,-0.0634199297,0.048724033,0.16864589,0.0944591555,-0.0688192167,0.11425138,0.376687448,0.296365779,0.166015022,0.377455183,0.294527048,0.313330393,0.0921172622,0.496446347,0.271382345,0.410138366,0.37875638,0.352536684,0.117184628,0.0543475525,0.0506160737,0.386908977,0.181286067,0.107547959,0.2354483
3,-0.506993437,-0.0476753737,-0.482738277,-0.222247311,-0.168732834,-0.141901132,-0.196262867,-0.195343351,0.116092759,-0.143851174,0.00502895431,0.03492512,0.091673463,0.0679873079,0.307272044,0.148000641,0.237584698,0.246955312,0.222128079,0.285753765,0.432677082,0.511220515,0.237803363,0.122560676,0.357224094,-0.0132082003,0.344277473,0.189265918,0.172322676,0.0663257098,0.163270033,0.574761473,0.662754322
4,-0.500232008,-0.135032149,-0.305606526,-0.264028168,-0.152979483,-0.20400151,0.0372887012,-0.0456982611,-0.172621738,0.0353792851,-0.0514898263,0.0809844528,-0.0599943253,-0.0609345949,0.0730822237,0.114837054,0.236720747,0.297060795,0.279972995,0.408570984,0.212976671,0.294479796,0.185363221,0.195059976,0.403114432,0.384725192,-0.0743068017,0.197374598,0.0653825783,0.289634548,0.122067091,0.287003594,0.34368789
5,-0.535717469,-0.34126623,-0.26511936,-0.299004876,-0.378435637,0.00450483101,0.115308922,-0.0867757855,-0.203154931,0.0431426171,-0.0315761353,0.0732158642,0.0640353525,0.00820745548,0.188116982,0.0911930368,0.282258961,0.373882381,0.32943104,0.0479828786,0.340903735,0.231980942,0.291522676,0.303452252,0.525702559,0.220864766,0.257453243,-0.0685748683,-0.00625723834,0.21151087,0.363109112,0.436513455,0.625242478
6,-0.519960147,-0.440726353,-0.280680244,-0.1845333,-0.437550858,-0.332867415,-0.0614293483,-0.169228135,-0.0809497561,-0.0201610147,-0.00303202414,0.189558759,-0.129236055,-0.000926467986,0.0710847194,0.187257502,0.288067751,0.121251705,0.275165043,0.440981818,0.0989164268,0.184930288,0.214860349,0.225283289,0.188355917,0.123116397,0.0205958921,0.110239122,-0.060910502,0.2053051,0.546094627,0.36233714,0.179261369
7,-0.49967944,-0.411463946,-0.541654846,-0.215502713,-0.406071976,-0.291769025,-0.0299794503,0.0570288043,-0.0830348476,-0.084579922,0.0509373583,-0.0363925799,-0.0801482899,-0.0943515316,0.0468188025,-0.0576524564,0.274995165,-0.043635433,0.0359501501,0.185227771,0.322819229,0.0443173022,0.292808341,0.242813752,-0.0104408398,0.220586154,0.21769341,0.234998433,0.318711611,0.128780303,0.240004232,0.266729595,0.254324374
8,-0.264339274,-0.619641041,-0.438312416,-0.193512086,-0.489649814,-0.157752243,-0.0156783438,0.0116616469,-0.203359159,-0.158320428,-0.277117632,-0.0646636326,-0.230159856,-0.00211211162,-0.0260722016,-0.105453702,0.124569776,-0.0128591061,0.347514798,0.0326577924,0.166362758,0.178168066,-0.0592396747,0.0701685121,0.351080209,0.197683372,-0.108679941,0.439400259,0.339055118,0.312300579,0.0698004173,0.260349787,0.241373437
9,-0.568403188,-0.526452455,-0.484830953,-0.0933886349,-0.402570843,-0.298838205,-0.314644501,-0.264625006,0.121343103,0.0048448326,-0.12321362,-0.14845664,-0.0511092053,-0.285332288,0.132915079,-0.241002658,-0.142119437,-0.143149419,-0.218561016,-0.159066146,0.148379356,-0.156124443,0.0546544253,0.0641438551,0.315418409,-0.0637092983,0.210549421,0.0117473864,-0.0615537306,0.173949996,0.253995363,0.276654176,0.36389024
10,-0.508733436,-0.525374561,-0.307186718,-0.192611249,-0.232040186,-0.0715666853,-0.402433375,-0.0832768602,-0.338327415,-0.360153345,0.0742190547,0.0384272204,-0.0961729279,-0.211198806,-0.178990258,-0.256051699,0.0775006852,0.171320006,-0.0864649491,0.307232799,0.230420424,0.231149671,0.09885228,0.398283617,0.309050053,0.350188747,-0.0715745413,0.181128767,-0.0872163033,0.24645249,0.370353501,0.480978953,0.253410617
11,-0.408756895,-0.413389122,-0.576238131,0.00192209208,-0.308961268,-0.310875548,-0.0816825564,-0.320541971,-0.3127605,-0.100556944,-0.137048732,-0.171524371,-0.00470761974,-0.172064332,-0.356530832,-0.0286479643,-0.31333348,-0.295149566,-0.0523935462,-0.117010758,0.137539799,0.137090569,0.299808975,-0.135216209,0.0547833633,0.132612153,-0.0200866713,0.0139398191,0.241072875,0.0731579613,0.402541401,0.284605531,0.340211361
12,-0.56089948,-0.454502101,-0.614319845,-0.387549031,-0.117876496,-0.209124971,-0.0211380317,-0.389106965,-0.243081279,0.00861703551,-0.211395494,-0.151534603,-0.0470581703,-0.258000044,-0.175466795,-0.222555823,-0.175755505,0.0693003118,-0.0696252534,-0.258476777,-0.22415721,0.126773979,0.100734012,-0.00699966363,0.0606566667,-0.0288620056,0.264072362,0.182070599,0.159307099,-0.0397035393,-0.0548407436,0.294328598,0.261982348
13,-0.411800312,-0.411726973,-0.420208991,-0.327834086,-0.403613315,-0.364382682,-0.3830074,0.0379597295,-0.00996502132,-0.179534761,-0.05141249,-0.0436678898,-0.169115687,-0.197340709,-0.405576697,-0.349462702,-0.153055462,-0.291910226,-0.142678844,-0.244235171,-0.0719127007,-0.264031699,-0.035037865,0.00292485682,-0.0736991534,0.110004365,0.00760912312,0.120456704,0.306774843,0.191047794,0.0929271047,0.158222255,0.397183676
14,-0.54543642,-0.350522148,-0.463304459,-0.355623328,-0.232992896,-0.235220677,-0.094180948,-0.0744929411,-0.287251194,-0.115841467,-0.233516312,-0.278207684,-0.0599154929,-0.296655166,-0.299356891,-0.396371263,-0.388854615,-0.365060719,-0.127613922,-0.0115078567,0.0507752194,0.110006543,-0.226474658,-0.00595250297,-0.085896491,0.16516524,-0.00965449564,0.144127931,0.149683717,0.0724091692,0.313814854,0.292644211,0.0495399021
15,-0.448227658,-0.438758625,-0.222604505,-0.518408986,-0.297152632,-0.0741093662,-0.340834089,-0.197373498,-0.390497612,-0.0365573269,-0.399985743,-0.30391278,-0.287660303,-0.4199183,-0.053642431,-0.163764128,-0.29091189,-0.292196266,-0.32802776,-0.313879191,-0.347681343,-0.174184368,-0.364479374,-0.276604826,0.162267594,0.229795467,0.0257875883,0.0899399814,0.129962079,0.201462679,0.219332621,0.237865406,0.180376962
16,-0.454653759,-0.212341261,-0.530250627,-0.302764683,-0.277698534,-0.279482083,-0.352963091,-0.37573932,-0.129531185,0.106236586,-0.193556339,-0.0397324872,-0.298332569,-0.263462628,-0.511012424,-0.073020249,-0.274060308,-0.370163844,0.0219692344,-0.0970269368,-0.401212948,-0.18962855,-0.230373031,-0.356285267,0.00923998398,-0.057786907,0.291873435,0.1344209,0.105221136,0.0321495879,0.191751177,0.0577444577,0.392968715
17,-0.214574635,-0.502889833,-0.412571481,-0.35624255,-0.514316531,-0.314615338,-0.200985899,-0.214824505,0.0137667308,-0.153650095,-0.168153623,-0.328355669,-0.117967003,-0.199547323,-0.365179776,-0.244600087,-0.394875289,-0.221528393,-0.396600208,-0.32979873,-0.277362006,-0.287507637,-0.421550974,-0.120193256,-0.0584663131,-0.0487584211,0.115573329,-0.153898314,-0.305926668,0.0782330713,0.00342678211,0.151102725,0.187240783
18,-0.387268923,-0.39326614,-0.437598237,-0.417623186,-0.479630412,-0.424518709,-0.0106245186,0.0223585609,-0.0815124078,-0.174078631,-0.174970887,-0.0814823876,-0.140843215,-0.186075231,-0.338419858,-0.260075928,-0.513970883,-0.350264099,-0.336921336,-0.161343895,-0.0959721435,-0.350616106,-0.191980008,-0.127599268,-0.283594046,-0.15895757,0.059414376,0.0790901093,0.134007005,-0.071083923,-0.140589342,0.128167836,0.0212658166
19,-0.0562992797,-0.337106359,-0.44757453,-0.423534699,-0.435569533,-0.257055563,-0.411537946,-0.382233604,-0.142411032,-0.374026411,-0.057888102,-0.0893171457,-0.31158572,-0.160870967,-0.562408357,-0.32220388,-0.340996318,-0.440548366,-0.502209167,-0.431417683,-0.0236221505,-0.31681315,-0.0542502552,0.0449455003,-0.180606115,-0.0867610138,-0.126446024,-0.235035474,0.0118780742,-0.225498806,-0.10203921,-0.132070071,-0.0331218432
20,-0.425527446,-0.502539135,-0.351536767,-0.44423687,-0.601811571,-0.620381866,-0.291982367,-0.413222842,-0.00514751451,-0.177303853,-0.145741902,-0.13377856,-0.471768399,-0.361286976,-0.573947602,-0.440264118,-0.375615118,-0.289204299,-0.386175148,-0.48648937,-0.372136329,-0.112740832,-0.353514295,-0.230809139,-0.0972853582,0.157495315,0.0871904162,-0.0016115681,-0.00654422784,-0.124332702,-0.154729893,0.0325778601,0.123733725
21,-0.480000633,-0.359040945,-0.45211418,-0.341721486,-0.199297416,-0.211281486,-0.24601089,-0.259058488,-0.304337555,-0.175196433,-0.348201831,-0.245877774,-0.438062522,-0.146355054,-0.22298255,-0.584922499,-0.525563982,-0.464313625,-0.328857533,-0.331212144,-0.145849906,-0.30659823,-0.235648899,-0.133910581,-0.0734370347,-0.297752284,0.0375323576,-0.143888884,-0.283802819,0.0180100721,-0.0847433279,-0.095138942,-0.0483921892
22,-0.150170002,-0.177649583,-0.133929459,-0.513112891,-0.213627709,-0.532050086,-0.315255427,-0.426871129,-0.0169585746,-0.322744134,-0.319851016,-0.23960579,-0.349763073,-0.40461948,-0.2534555,-0.476138686,-0.353091609,-0.456855543,-0.360273664,-0.432384732,-0.426763892,-0.18041638,-0.38760804,-0.16964785,-0.134943084,-0.0236271352,-0.214580671,0.046262227,-0.194364632,-0.117394668,-0.07779721,-0.197883479,-0.0668344304
23,-0.29204419,-0.191339607,-0.435124952,-0.497015743,-0.48752239,-0.336436589,-0.337594285,-0.422532553,-0.57539911,-0.274625665,-0.309945513,-0.282768834,-0.363937082,-0.189443677,-0.430245655,-0.388955749,-0.40260755,-0.328746012,-0.573019493,-0.5025709,-0.243583603,-0.441958317,-0.312121038,-0.136921354,-0.367312099,0.278292223,-0.105231703,0.00258920397,-0.0218477568,0.0263910668,-0.257737957,-0.0224007956,-0.0552210659
24,-0.126708538,-0.525636678,-0.440442187,-0.509035527,-0.259831046,-0.460926188,-0.383495826,-0.441523325,-0.101597035,-0.457452493,-0.151182238,-0.40717302,-0.166341825,-0.246754751,-0.277893597,-0.328215786,-0.100736902,-0.341233971,-0.2528274,-0.156826185,-0.653424975,-0.494595103,-0.0367416752,-0.247201261,-0.0676045331,-0.0666635084,-0.180443754,-0.0439484841,0.060928111,-0.390521544,-0.0818705579,-0.20791123,-0.0379253637
25,-0.403886649,-0.405875504,-0.530898393,-0.723805918,-0.760061426,-0.563206912,-0.385183708,-0.529483512,-0.689473995,-0.365999361,-0.460716227,-0.439060801,-0.387020189,-0.340358194,-0.555989254,-0.429258672,-0.454432238,-0.559217921,-0.591032327,-0.418203336,-0.674611646,-0.34927026,-0.186373074,-0.278910199,-0.0844551445,0.0356981356,-0.104531991,0.140551293,-0.129494542,0.17380158,-0.255344,-0.00570642356,-0.155570133
26,-0.261930146,-0.383991498,-0.690114708,-0.568885631,-0.665190576,-0.497664288,-0.831758763,-0.83928135,-0.515682952,-0.411871922,-0.293151017,-0.207052934,-0.435640761,-0.415949726,-0.433119052,-0.322645345,-0.629153529,-0.355899891,-0.282271497,-0.413543712,-0.487001611,-0.376067322,-0.572567251,-0.196141668,0.0554165165,-0.177323801,-0.183859196,-0.139421912,0.0997487977,-0.0883300935,-0.303418043,-0.117616645,-0.041057544
27,-0.471311818,-0.734293986,-0.832686448,-0.758137032,-0.744437986,-0.869772585,-0.682701612,-0.888446905,-0.755645115,-0.734877287,-0.562000739,-0.378055269,-0.739747149,-0.684542733,-0.317248683,-0.565590116,-0.624336928,-0.317033994,-0.60009841,-0.603898702,-0.235039391,-0.477616768,-0.418759239,-0.373931875,0.169765634,-0.355592386,-0.110504566,-0.266080017,-0.141403028,-0.067483745,-0.189327654,-0.0918148865,-0.228240833
28,-0.486857904,-1.01514104,-0.785771925,-1.01341167,-0.946863759,-0.90083278,-0.920590942,-0.886915356,-1.06421793,-0.828758898,-0.816068706,-0.489156712,-0.563418711,-0.446138269,-0.541364051,-0.607644581,-0.609911839,-0.48120735,-0.491653337,-0.630875955,-0.493779866,-0.443374662,-0.194796105,-0.437481551,-0.156468479,-0.265618648,0.0795598189,0.076292726,0.175205416,-0.161724443,-0.108326079,-0.198494908,-0.380040595
29,-0.716770328,-0.759627291,-0.981770945,-1.15351776,-1.36516733,-1.32799041,-1.55564853,-1.21617716,-1.20207973,-1.09176428,-0.931676355,-0.736466305,-0.573136494,-0.811973121,-0.657858087,-0.656016048,-0.739318539,-0.608372301,-0.471773503,-0.496578503,-0.431749557,-0.462684363,-0.111813609,-0.321178896,-0.272318193,-0.218582345,-0.0120940311,-0.0395884885,-0.186831385,-0.361094275,-0.227151833,-0.425957151,-0.218706739
30,-0.572024461,-0.682652129,-1.38003772,-1.26978128,-1.48737016,-1.72419914,-1.64475413,-1.62956325,-1.42604276,-1.18233671,-1.15875862,-1.20222232,-0.887345272,-0.748843318,-0.76192907,-0.778844883,-0.640958032,-0.575620592,-0.777710193,-0.118086894,-0.374435085,-0.40837257,-0.538778087,-0.104550281,-0.593378108,-0.414163721,-0.101119898,-0.152796774,-0.134363117,-0.363988018,-0.307121482,-0.345626114,-0.245463919
31,-0.732540582,-0.901651322,-1.01140656,-1.19332992,-1.68817622,-1.72996127,-1.59227829,-1.67447866,-1.89254412,-1.71144818,-1.63217099,-1.32863838,-1.26330684,-1.09618326,-1.08118206,-0.6924078,-0.727040444,-0.745029662,-0.657038434,-0.647142883,-0.521781987,-0.300311892,-0.446154282,-0.493504257,-0.383371181,-0.195054079,-0.198919195,-0.193450651,-0.389900338,-0.286736663,-0.211431572,-0.356486644,-0.310576211
32,-0.566824885,-0.7824552,-1.21057775,-1.36997648,-1.45696428,-1.78450643,-1.99266913,-2.136663,-2.10504139,-2.11696011,-1.94640857,-1.71347717,-1.41515312,-1.51950602,-1.07696219,-0.84087028,-1.01444554,-0.985300483,-0.601008945,-0.75883111,-0.724503157,-0.311708651,-0.396772977,-0.403703711,-0.295499971,-0.0348176499,-0.181962941,-0.0366043925,-0.336225044,0.225055595,-0.32070994,-0.125150532,-0.136952627
33,-0.814354028,-1.01379903,-1.22986662,-1.3621725,-1.76168772,-2.02390298,-2.19968185,-2.22165694,-2.18663612,-1.99118286,-1.91966319,-1.90507355,-1.71345078,-1.38268382,-1.4655753,-1.10429964,-1.05722429,-0.886124487,-0.783653397,-0.586937139,-0.490198236,-0.560570125,-0.579291583,-0.365343892,-0.0707155463,-0.00360804155,-0.0759364805,-0.0578101654,-0.27235717,-0.107204223,-0.365059271,-0.483677402,-0.180006791
34,-0.536976914,-0.662582171,-1.24043235,-1.27992043,-1.45669064,-1.94285979,-2.07797519,-2.45378076,-2.45210989,-2.29267807,-2.2317888,-2.30309863,-2.0656681,-1.80956912,-1.49073972,-1.13502772,-1.41735845,-1.03514958,-0.951487926,-0.759701386,-0.677215131,-0.410105639,-0.158859255,-0.325000291,-0.624871354,-0.114952937,-0.373667558,-0.0431017565,-0.102275115,-0.183857382,-0.0226162394,-0.360074971,0.0784987774
35,-0.453076091,-0.682684726,-1.06282599,-1.47794796,-1.87781065,-1.76849986,-2.04571366,-2.39786765,-2.46727691,-2.64924477,-2.50250957,-2.40999807,-2.0878287,-1.90510956,-1.64034176,-1.49515236,-1.36984985,-1.02971572,-0.99795292,-0.867272393,-0.74921085,-0.539130249,-0.586572584,-0.480290682,-0.190648128,-0.270351137,-0.0989474055,-0.425018459,-0.0451697374,-0.18423015,-0.227406974,-0.158519888,-0.414969531
36,-0.362554766,-0.670886101,-0.870545387,-1.10211002,-1.34940715,-1.97434066,-1.92519854,-2.24211441,-2.65154252,-2.47622351,-2.58671451,-2.56025876,-2.61177931,-2.26851457,-1.81689727,-1.55884094,-1.54422664,-1.23898305,-1.0394616,-0.860424019,-0.438497614,-0.707460924,-0.505866846,-0.30078443,-0.697016717,-0.308136667,-0.257009747,-0.0330168645,-0.177114249,-0.209053236,-0.332719897,-0.422949003,-0.412038374
37,0.0443008061,-0.390855719,-0.536090492,-0.990223528,-1.29673375,-1.73287223,-2.00016302,-2.2291451,-2.2482341,-2.79528258,-2.38017539,-2.43523377,-2.58979821,-2.00365545,-1.60712938,-1.88571776,-1.70826785,-1.03819446,-1.20157221,-0.940322773,-0.854664304,-0.686107476,-0.692125396,-0.235133181,-0.351616991,-0.191186509,-0.404220797,-0.0737955144,-0.0684089608,-0.0534568409,-0.504205203,-0.283157552,-0.425631039
38,-0.102350335,-0.346861528,-0.669680646,-0.739441136,-1.16518309,-1.35417178,-1.53134137,-2.21949198,-2.28407289,-2.26689841,-2.41740758,-2.49603087,-2.42340402,-2.2222928,-2.18967118,-1.90690724,-1.50509931,-1.32736312,-1.22972491,-1.07454923,-0.80050344,-0.797369294,-0.705691095,-0.687869218,-0.217522629,-0.29243952,-0.240557483,-0.157124986,-0.199208392,-0.2744944,-0.405206505,-0.166269041,-0.0589028867
39,0.0648760002,-0.081834939,0.0460929595,-0.304887484,-0.871811606,-1.24085196,-1.41414783,-1.71077928,-1.75644118,-1.98026079,-2.31622315,-2.3105256,-2.10880178,-2.19617012,-1.96297689,-1.62346803,-1.54255349,-1.44808619,-1.4471416,-1.09043957,-0.591810747,-0.841189539,-0.581155222,-0.707064452,-0.320723695,-0.210936312,-0.402564778,-0.0946813099,-0.279356387,-0.0172021486,-0.244396758,-0.265219475,-0.550952978
40,0.462006204,0.0191664115,-0.11738369,-0.0501524498,-0.506452351,-0.664802842,-1.49490181,-1.39825512,-1.4740013,-1.92013253,-2.02018527,-1.81058436,-2.07567824,-2.12136007,-1.79344704,-1.68855294,-1.37138128,-1.14662493,-1.23233651,-0.95430882,-0.94369213,-0.557326731,-0.674236484,-0.427721434,-0.12918045,-0.339264508,-0.0983832245,-0.338148377,-0.310490248,-0.0583865235,-0.112770496,-0.512350764,-0.470973317
41,0.546336511,0.20009027,0.333112133,-0.0997623651,-0.555517392,-0.553733912,-0.833458692,-1.0755158,-1.13225043,-1.28312319,-1.66895057,-1.72839268,-1.56012577,-1.64559971,-1.90427208,-1.66192012,-1.39940464,-1.088105,-1.2447794,-0.774068961,-0.988826604,-0.468437481,-0.479999148,-0.453638487,-0.251888774,-0.32915457,-0.236609536,-0.126914833,-0.349198655,-0.211922998,-0.350426181,-0.422219959,-0.657054051
42,0.318546547,0.270308755,-0.0915509162,0.000266346054,-0.272368697,-0.302363187,-0.526924952,-0.763169313,-0.846319402,-1.51684522,-1.52796462,-1.43248841,-1.49741746,-1.67941739,-1.43393305,-1.31997753,-1.4305184,-1.10522954,-1.05336209,-0.75907689,-0.721932853,-0.609971776,-0.944988333,-0.589895944,-0.18322773,-0.221909702,-0.0632936343,-0.162989783,-0.112490058,-0.287754923,-0.2007672,-0.294807917,-0.218488821
43,0.473620298,0.25951205,0.0481770153,0.273950638,0.000778419028,-0.181801209,-0.55934094,-0.850429825,-1.03400749,-0.897029953,-0.84030922,-1.12474697,-1.25120792,-1.2599746,-1.30922386,-1.27525959,-1.18423387,-0.975387823,-0.600412178,-0.603215887,-0.754654706,-0.589459883,-0.548272027,-0.242712919,-0.31434952,-0.115933738,-0.199144142,-0.332687457,-0.269287404,-0.173735715,-0.496506309,-0.197028792,-0.366846542
44,0.185719819,0.446977507,0.369910356,0.119797666,-0.0685485708,-0.174951271,-0.199107204,-0.481859457,-0.534067322,-0.713710124,-0.870852586,-0.941311256,-0.926591673,-1.26633816,-0.781983331,-0.897278899,-0.840758892,-0.880327157,-0.836930265,-0.851567923,-0.646617089,-0.668279429,-0.342250788,-0.158482129,-0.0638655577,-0.181397637,-0.42066084,-0.0241834862,0.00252884027,-0.154950082,-0.155763313,-0.483568858,-0.242347239
45,0.58087733,0.504497592,0.274577107,-0.0571278354,0.212575743,-0.0964405758,-0.449868371,0.10083174,-0.313839926,-0.438963146,-0.615694052,-0.393960123,-0.685958278,-0.884923188,-0.557759431,-0.813909105,-0.706989053,-0.464868126,-0.680511735,-0.455598268,-0.433218019,-0.607415286,-0.359965437,-0.762084102,-0.344730823,-0.273974661,-0.294476966,-0.301051354,0.221352964,-0.0700000121,0.141361321,-0.384819451,-0.312578637
46,0.353906389,0.396469798,0.406368132,0.41314273,0.219530523,-0.00100250228,-0.0464598542,0.101723888,-0.11507319,-0.111641123,-0.191473874,-0.477894799,-0.248417127,-0.510669304,-0.413042748,-0.230172887,-0.548185677,-0.234898224,-0.445036231,-0.374866915,-0.478612414,-0.528356381,-0.324143765,-0.0138497933,-0.546300502,-0.0912861115,-0.0731844499,-0.194653776,0.0836758333,0.00143661258,-0.169170439,-0.127027643,-0.127669007
47,0.147340214,0.584466542,0.459048952,0.38421646,0.234505308,0.0633371901,-0.0510089853,-0.142226448,0.0675829661,-0.401645938,-0.302326269,-0.133308228,-0.281626126,-0.250238908,-0.538725214,0.0231256385,-0.315203757,-0.249478636,-0.0875937578,-0.429658284,-0.22099581,0.141661951,0.0311959192,-0.27126767,0.0956313056,0.0300227271,0.0571042263,-0.140244841,-0.0113127138,-0.0978394638,-0.134038704,-0.146984251,-0.410827706
48,0.602919803,0.155223505,0.426422679,0.295108647,0.194719761,0.346266738,-0.0621426461,-0.228884893,0.0515676893,0.0658859226,-0.334547881,0.000991713987,-0.187936038,-0.221355098,0.0433708453,-0.321181387,-0.0190763833,0.0612828082,-0.163580572,-0.0499063029,-0.22066276,-0.243702036,-0.31618895,-0.409366485,0.0163954282,-0.0779412335,0.0735194035,-0.224845343,-0.149310331,-0.376996575,-0.0268819255,-0.0910225842,-0.198688828
49,0.155404037,0.309900143,0.403760712,0.319512992,0.250012937,0.375019789,0.0513125821,0.073480105,0.0607755825,0.312406478,-0.0405853107,-0.11095076,0.0655733184,-0.0189999215,0.12212276,0.211791912,0.309532094,0.15472276,-0.115342871,-0.120701521,-0.153998543,-0.0137844235,-0.30084466,-0.0783418896,-0.093478631,-0.0620183591,-0.0397824363,-0.188238234,-0.19838258,-0.15215366,0.00573366595,0.0102532921,-0.24265245
50,0.0537632045,0.23960347,0.294412254,-0.115265138,0.373838574,0.0259421197,0.160454042,0.236529621,-0.0615413189,0.0991078481,0.100507483,0.30804694,0.256794717,0.0909111244,0.332424991,0.508440723,0.13424035,0.26301243,0.347645385,0.0887482635,0.216335824,-0.111627306,0.187199964,0.0232702279,0.0718592135,0.0586193549,-0.129146495,-0.0176078504,-0.093959957,0.107757087,0.108407967,-0.220244852,-0.149884206
51,-0.0122548609,0.246716356,0.301261212,0.346582778,0.328616987,0.423681269,0.168456867,0.184352937,0.0179715505,0.290365752,-0.0585377812,3.43756954e-05,0.211585413,0.165155961,0.34084509,0.147972415,0.5449131,0.183872394,0.412709243,0.268200476,0.0868776391,0.35724923,0.434391547,-0.0096802994,0.0969405766,0.300121591,-0.0559374907,0.303374201,0.254173392,-0.124020605,-0.174209019,-0.0583648711,0.0934946583
52,0.0937511495,0.176000735,0.34542308,0.23811654,0.286683205,0.49220017,0.281102953,0.256560219,0.232207767,0.0181711241,0.247285804,0.232965605,0.0730049412,0.289337501,0.679822991,0.460089254,0.251548632,0.475624996,0.546276897,0.375810728,0.365672049,0.326579146,0.318129427,0.188589333,0.14027986,0.107620225,-0.0124986539,0.0117721904,0.0822240611,-0.10372908,0.079238213,-0.27864353,0.01696031
53,0.119588031,0.114070538,0.139943251,0.142854909,0.0819308634,0.13412916,0.33612498,0.258880955,0.224575685,0.00854005775,0.169511099,0.370729106,0.282275984,0.215298909,0.489207894,0.23097455,0.502989023,0.020800012,0.415534361,0.51813776,0.218698809,0.139747718,0.298392325,0.166054186,0.0879281066,-0.0265749754,0.126645656,0.0990174668,0.398012104,0.155593151,-0.022877929,-0.0671145542,0.323933007
54,-0.0246095795,0.0223342949,0.133865861,0.230504601,0.0607973094,0.368482664,-0.051047159,0.0218302397,-0.049656027,0.0889341261,0.182435648,-0.0170409267,0.0979872851,0.504534222,0.0946225708,0.395606679,0.381028074,0.567554889,0.56662196,0.464529932,0.423371182,0.392492071,0.374192557,0.0616527725,0.095092842,0.153909467,0.328163318,0.0242131456,0.205687417,0.190540073,0.0787885111,-0.00399874021,0.191812778
55,0.0610984221,0.0496227536,0.107476416,0.301658018,0.48611924,0.255836793,0.289404498,0.271082984,-0.00322008811,-0.0130514798,-0.00356071544,0.256817972,0.266487779,0.298455516,0.386511745,0.289838438,0.211165691,0.46487407,0.375312663,0.562602937,0.213335725,0.386121577,0.388171119,0.312836408,0.109153361,0.21681893,0.181202009,-0.0104360599,0.0445972763,-0.0260432658,0.203521409,0.318476127,-0.0481730976
56,-0.0781694084,0.189957121,0.184537936,-0.00440813558,0.0555623885,0.0769607124,0.225144401,0.102222519,0.0916723701,-0.0614656979,-0.0550677564,0.231700898,0.0552721003,0.113153165,0.475719148,0.448807571,0.540214875,0.322450227,0.388845848,0.587254706,0.226696777,0.539013857,0.34851536,0.057942603,0.266096206,0.0989600136,0.304280919,0.158549792,0.181214538,0.129379576,0.51746513,0.314271514,0.0517159753
57,-0.234985403,0.0695361754,0.194769073,0.100133947,0.120999776,0.152021008,0.16506374,0.187417201,-0.0360083846,0.0995807703,0.125027563,0.160334205,0.28720782,0.0648368108,0.541424446,0.388155299,0.539698739,0.395205985,0.573821586,0.437163362,0.654170201,0.567812487,0.460048721,0.138774551,0.0885098975,0.122966787,0.0141235198,0.104232698,0.0792995683,0.143319702,0.225801913,-0.0911895236,0.091923292
58,-0.112238277,-0.137131945,-0.29373018,-0.0129520664,-0.0157341257,-0.00159806188,0.251121896,0.145961081,-0.0893864224,-0.110117549,0.127882914,0.257988185,0.0324773392,0.148317626,0.267693089,0.484777908,0.467718375,0.661562064,0.583627239,0.666233846,0.296555119,0.411205699,0.454260486,0.519773589,0.181539398,0.345608922,0.125037407,0.235217851,0.0411463791,-0.0331353199,0.328247135,0.432972853,0.186625626
59,-0.250520978,-0.143263773,-0.111795242,-0.0311541279,0.170874818,0.0184489118,0.0898742929,-0.0168805985,0.00826493421,-0.0731192462,0.0513069558,0.0773850374,0.236509141,0.197599746,0.314721175,0.604628066,0.461456418,0.26933266,0.642315329,0.865233238,0.340090141,0.288944531,0.698210507,0.470491674,0.246079324,0.406458927,0.0230181639,0.473478664,0.368728607,0.155207566,0.250977385,0.23392385,0.299519332
60,-0.239980232,-0.0365590593,-0.170750652,0.0479164847,0.0912989592,0.0929817844,0.390051773,0.206103382,0.198045165,-0.0798970614,0.298001418,0.106758681,0.254080323,0.165901033,0.206874509,0.478657785,0.368693972,0.53630908,0.51531194,0.476419458,0.729485238,0.6755376,0.450905456,0.364438587,0.4491385,0.429765546,0.154057246,0.372730522,0.165978291,0.100033891,0.091140045,0.222369201,0.271137023
61,-0.334588421,-0.204786653,0.00499018151,-0.198453311,-0.274607587,0.107544501,0.185282228,0.0417979925,0.0414044758,0.0844510791,0.25376489,0.0565683266,0.178649297,0.252085315,0.546815084,0.355614516,0.351881379,0.546382313,0.512117061,0.560646718,0.706470677,0.737796354,0.4203805,0.162316744,0.341909648,0.500803502,0.288160971,0.21284113,0.203921003,0.350993059,0.0733210751,0.50701852,0.391857375
62,-0.24268757,-0.10384182,-0.0460976151,-0.0962157821,-0.0998412437,0.213355837,0.0713839258,0.132495947,0.0743400806,-0.0475492745,0.298047114,0.258942884,0.25038337,0.309114741,0.193061669,0.760689819,0.615716732,0.6436067,0.588624833,0.774375307,0.363529491,0.65378135,0.445673655,0.735230454,0.39368348,0.324668295,0.518535796,0.471218222,0.313247697,0.351317485,0.177161322,0.574936183,0.287096316
63,-0.364086221,-0.343546986,-0.0858632489,0.0978191802,-0.0276089744,0.0838628427,0.248626694,-0.0102812035,0.0354138958,0.0247426151,0.278625196,0.499003738,0.256613653,0.363574598,0.486426397,0.235702885,0.540761809,0.589061298,0.705622826,0.425368364,0.629867136,0.432857122,0.740714278,0.707227046,0.570701002,0.492936375,0.312830109,0.128164911,0.324821091,0.312137043,0.565201133,0.587235946,0.404439935
64,-0.377897576,-0.461129944,-0.276197871,-0.272592059,-0.154117914,-0.279226389,-0.0574921285,0.0259782494,0.200646115,-0.00146888822,0.098332663,0.214756611,0.46862355,0.319488806,0.626546836,0.446367195,0.523112392,0.67121944,0.776671507,0.749588421,0.891219107,0.517241784,0.455772523,0.465424679,0.451628042,0.513343029,0.426213746,0.189643078,0.373801977,0.136150228,0.303814896,0.153326994,0.3733722
65,-0.484912181,-0.135244331,-0.292897278,-0.285939861,-0.186263502,0.252749526,0.0691773335,-0.0145879369,0.41276591,0.141384632,0.225658973,0.260683301,0.291406949,0.322852505,0.344899671,0.425079702,0.699403486,0.670293855,0.570545001,0.938311035,0.820636165,0.85644229,0.580282728,0.525690663,0.632063663,0.341617411,0.68354272,0.37645836,0.0744364706,0.371551961,0.147186041,0.197673153,0.538960111
66,-0.26700404,-0.340798465,-0.370695433,-0.102078044,-0.0407904843,-0.217747448,0.00247244116,0.250238345,0.244707849,0.0969969395,0.0784917768,0.309458843,0.361371933,0.560179486,0.567550952,0.486587003,0.665203983,0.75910851,0.932922058,0.67185035,0.882220187,0.924098214,0.801142262,0.64788499,0.628626158,0.816333626,0.515604801,0.311429747,0.449698254,0.536893106,0.552734327,0.343772875,0.517493311
67,-0.338248559,-0.472535623,-0.0446229566,-0.169241688,-0.281836421,0.112987343,0.153907073,-0.0149346387,0.282891435,0.329998003,0.535723964,0.614946721,0.294839908,0.696373795,0.477453085,0.731714933,0.85524907,0.812085412,0.821767631,1.05105241,1.02545744,1.06704503,0.898372404,0.663748139,0.830644465,0.660625664,0.564463122,0.631046602,0.377419846,0.185570448,0.609751436,0.662819589,0.462297798
68,-0.238702622,-0.442275976,0.152721483,-0.0517984677,-0.142659663,-0.011084805,0.0326465382,0.249003739,0.423413342,0.391455742,0.423014721,0.249887737,0.595696799,0.55736006,0.713129238,0.73266009,0.890970831,1.34482755,1.07191393,1.10133069,0.897171659,1.21499803,1.0059987,1.10376775,0.673810633,0.85452685,0.74880191,0.896768829,0.650985745,0.45882278,0.672893419,0.381805388,0.552085681
69,-0.271490815,-0.343008068,-0.264900343,-0.0888712882,-0.177484108,0.165144346,0.150303807,0.563234353,0.23607068,0.509693525,0.701232008,0.566634874,0.644088199,0.826078699,0.747024945,0.856816092,0.92133395,0.992591269,1.17181633,0.900910825,1.20168874,1.11738173,1.1427834,1.17682157,1.03203834,0.87315386,0.609431431,0.600195403,0.619709064,0.594595644,0.876261047,0.690036585,0.490186248
70,-0.229688147,-0.37759945,-0.406164662,-0.0872651308,0.0482993334,0.128180832,0.210559792,0.321738892,0.428621087,0.395453386,0.514381747,0.647535046,0.898313717,1.03598864,0.845756486,0.851974359,0.794947442,0.95098254,0.889664361,1.22077501,1.34562943,1.24725424,1.08012161,1.02367489,0.965592843,0.773111864,0.82662319,0.583076027,0.756947523,0.412589176,0.840820277,0.756680128,0.773158509
71,-0.388570865,-0.379516547,-0.401540925,0.0572775637,-0.123936258,0.120862123,0.209248614,0.654206273,0.644858889,0.846376775,0.857236141,0.689039802,0.867274062,1.02511364,0.999770959,1.18339365,0.971635747,1.13616779,1.33546169,1.21832695,1.30368384,1.14232831,1.12761545,0.985072274,1.01742115,0.924628897,0.94089217,0.940877001,0.408392253,0.52942316,0.736181001,0.590541073,0.677263161
72,-0.0683619075,-0.0901271919,-0.276225346,0.228980405,0.0268037851,0.162425843,0.29671776,0.591769501,0.716021866,0.892587039,0.877407406,1.13815099,1.01808233,1.04822169,1.26564672,1.45950057,1.43029148,1.35219054,1.30309567,1.37637168,1.2778648,1.54467656,1.29293931,1.13087958,1.13479169,0.975980941,0.784168869,0.589235088,0.582800398,0.4465401,0.657889439,0.327298252,0.692760949
73,-0.391321187,-0.260014115,-0.0814293825,-0.175056358,0.0729838719,0.319152746,0.602305734,0.753493106,0.930827397,1.22280941,1.25590025,0.954685016,1.23934955,1.20349425,1.44019563,1.32139701,1.30503843,1.44294577,1.26261841,1.56125889,1.3276499,1.29941122,1.02056364,1.11560264,1.21889574,1.22477139,0.855916639,0.826229687,0.486963476,0.626585057,0.549418881,0.702851034,0.443299681
74,-0.403032203,-0.13842815,-0.07360686,0.125387239,0.433936247,0.243500737,0.545203421,0.798807677,0.737635966,0.686464403,1.07662011,1.38738668,1.3094108,1.419576,1.16818492,1.53715834,1.57466928,1.6763736,1.52541266,1.83832113,1.78514301,1.60285694,1.28899104,1.18249278,1.01838805,1.18759262,1.1251968,0.580752186,0.724561075,0.523439022,0.60540889,0.556800685,0.408266998
75,-0.0587369027,-0.294662081,0.244353228,0.112518707,0.520534701,0.422760058,0.626121602,0.851456956,0.937963649,1.09974401,1.37222431,1.29181941,1.49531239,1.45850707,1.68776149,1.69438831,1.80633448,1.51445246,1.67434627,1.82592181,1.48070711,1.43001259,1.13500754,1.29858643,0.987841865,0.879696665,0.905210571,0.837941635,0.591506709,0.771927112,0.656954425,0.837001173,0.453083213
76,0.0389463312,0.00756208096,0.176402715,0.27059613,0.41155275,0.581644466,0.735509647,0.944431493,1.40073883,1.367622,1.25992514,1.76063983,1.51281209,1.74911747,1.74556382,1.73067082,1.86486932,1.51869119,1.59032513,1.45942518,1.44406059,1.38437761,1.44211222,1.20504764,0.926779635,1.06054792,1.08715706,0.852689804,0.67160349,0.709069948,0.626943239,0.556797299,0.753765738
77,-0.0434956073,0.179194995,0.530581989,0.58210828,0.70532386,0.549817492,0.901080531,1.21247194,1.15855902,1.63392467,1.61481758,1.70239988,1.81492394,1.66196891,1.66329611,1.40939965,1.84695922,1.63727601,1.70308723,1.68583332,1.44966086,1.41043063,1.41256584,1.11077911,0.798452733,1.11133734,0.838556238,0.691773269,0.918380409,0.621677633,0.372821982,0.305362415,0.378548953
78,0.10618806,0.303469782,0.567519143,0.520488265,0.85269128,0.965208466,1.01466319,1.3939472,1.38185224,1.60090647,1.7434659,1.80096273,1.97890652,2.05168485,1.87461711,1.79418589,1.89208801,1.87345431,1.70904703,1.54231687,1.46120321,1.4261365,1.08861621,1.38661713,1.13009934,1.04628042,0.600125174,0.638854855,0.517284403,0.416195856,0.506765153,0.416620127,0.37923976
79,0.140723767,0.120774855,0.200186552,0.687430339,0.784834709,1.01257567,0.810090781,1.41442388,1.43035238,1.4364221,1.73481862,1.92293014,1.80988185,1.87914078,1.99329815,1.68679338,1.8590331,1.6448063,1.65502899,1.53097061,1.41459674,1.33966665,1.51845386,1.11189672,1.00918381,0.796894607,0.643830414,0.954027713,0.691769514,0.394001389,0.550833493,0.394645288,0.306959291
80,0.589977891,0.39541353,0.585734032,0.792184622,0.683691412,1.16208664,1.22899642,1.78626524,1.65845201,1.82694836,1.90687677,1.85665445,1.79930338,1.68971606,1.83514723,1.84864192,1.959551,1.70644271,1.68848112,1.49111233,1.23920156,1.3100921,1.05766637,1.04495769,1.06990108,0.833823737,0.62974613,0.578551049,0.498365957,0.662323874,0.309398446,0.283412681,0.470581439
81,0.543020553,0.256155214,0.599950122,0.8374658,0.769774139,1.03020576,1.38230481,1.2689893,1.61143262,1.94859837,1.77816479,1.80036334,2.2235652,1.74244604,2.06370944,1.85442156,1.83679858,1.82428941,1.36629415,1.38771558,1.27302947,1.09571455,1.39867271,1.23887177,0.996693803,0.785778009,0.761792309,0.450388557,0.49257103,0.379326799,0.339576357,0.352527197,0.25892395
82,0.289796035,1.02753049,0.714096013,0.737104772,1.07881974,1.10392274,1.26064918,1.73498009,1.68355462,1.87272918,1.87772604,1.97937284,2.01771688,1.90909167,1.73476354,1.84222699,1.62154453,1.63600398,1.30050526,1.04099457,1.06777744,0.997505909,1.0123077,1.03538136,0.836536222,0.774224617,0.258792309,0.621776065,0.435139235,0.406197478,0.027599573,0.107593982,0.172603714
83,0.547864464,0.613839389,0.933157652,0.922205413,1.25800727,1.30977968,1.38939155,1.41656331,1.73237218,2.01140157,1.75357864,1.64545739,1.96861679,1.87994788,1.96253765,1.58036673,1.35326626,1.41154046,1.26276402,0.951709357,0.865103201,0.802378104,0.847030806,0.529712642,0.611511657,0.514217457,0.237577565,0.371982314,0.469994748,0.331255658,0.262314356,0.0226603857,-0.0352113919
84,0.337130621,0.738407461,0.894839161,1.00108547,1.08880349,0.985738298,1.31063396,1.4051654,1.37017261,1.52737542,1.72240943,1.93623742,1.58513855,1.86027332,1.86151877,1.45739708,1.3434305,1.21106171,1.04880411,0.897207883,0.977464808,1.10922042,0.838700807,0.586598844,0.45174041,0.585804838,0.413955154,0.434826781,0.34749955,0.244191111,0.0784951444,0.0834303768,0.0288547872
85,0.264117805,0.914335978,0.844292749,1.14951997,0.999183094,1.44110661,1.62102513,1.35740245,1.54646522,1.66189959,1.74269308,1.5113363,1.47846929,1.57919615,1.62269662,1.46381148,1.09624707,1.29159712,1.26190864,0.970498945,0.762200703,0.55039673,0.6143294,0.693795856,0.486411165,0.316267059,0.421630356,0.199348653,-0.0578638805,0.247609473,0.226475457,0.210021566,0.0265572674
86,0.600070885,0.627204823,0.736675611,0.874203531,1.20739467,1.10195085,1.23349484,1.4775889,1.50661314,1.66826705,1.85597767,1.66070521,1.3647397,1.59294024,1.33648056,1.28576734,1.0559176,0.654713306,0.773983103,0.91888638,0.587442569,0.51405119,0.32516878,0.333136467,0.350045887,0.131969344,0.335558234,0.345823838,0.0324554517,0.214084408,0.380040736,0.121434387,-0.0579108939
87,0.786353753,0.8875321,0.700076843,1.21055404,1.14592144,1.32055854,1.21361713,1.49760872,1.39286466,1.55312582,1.49993207,1.25903397,1.46367912,1.40046724,1.04000619,1.04176199,0.787960216,0.931818244,0.917824473,0.665634985,0.688559684,0.350691319,0.249986074,0.32795481,0.187714444,0.226733998,0.176404617,0.13423478,-0.0628121779,0.123045445,-0.0235732041,-0.104141549,0.12868455
88,0.705111139,0.910094563,0.923017292,1.1429707,0.910321897,1.0440934,1.27850918,1.1885491,1.4177871,1.30792559,1.47722532,1.61297379,1.41891896,1.24409939,1.25213492,0.93282243,0.5938302,0.630367821,0.433734439,0.561046976,0.426685829,0.355998054,0.285665791,0.32736695,0.176764826,0.147993357,0.130878024,0.0422889396,0.053266648,-0.128384554,-0.0895661748,-0.335841718,-0.127867413
89,0.945093268,1.04255961,0.781913725,0.835803019,1.13657115,1.12132729,1.09549821,0.951199049,1.45466949,1.25168113,1.21346522,1.21182427,0.99101768,1.00289394,1.10228764,1.02459615,0.577394968,0.640004022,0.430710033,0.473259013,0.267992209,0.221208229,0.165209436,0.507993267,0.0302015951,0.206084241,0.155873959,-0.0287860296,0.00756432664,-0.0596362824,-0.281164556,-0.297229943,-0.368679701
90,0.977045416,0.717552983,0.640017997,0.561331373,0.945165019,0.878827029,0.975308605,1.13902017,1.20670418,1.21364487,0.988570943,1.16216555,1.09716045,0.705801502,0.616031302,0.549136215,0.598805308,0.160486742,0.369900753,0.226620403,-0.170687524,-0.0749616033,0.097474401,0.0277475093,0.286560712,0.0494403695,-0.0363114953,0.184925656,-0.00873117823,-0.143152308,-0.0559850016,-0.148837571,-0.270570866
91,0.805260863,0.732990699,0.831162508,1.10285066,1.0010389,1.04438958,0.701577549,1.04667176,0.799289951,0.883105827,0.990814397,0.663835423,0.801095391,0.565188646,0.453033653,0.458804971,0.542860186,0.542933638,0.0961481407,0.0464370886,-0.0222313728,0.0133907632,0.0279461776,0.182386065,-0.108743399,0.233271892,-0.224029357,0.0587939822,0.138179581,-0.120030525,-0.283477102,-0.0478972015,-0.445137054
92,0.593401541,0.824214899,0.780947224,1.0126393,0.931034878,0.702740636,0.727606409,0.994362823,1.03878649,0.89181475,0.810767807,0.841447182,0.850182083,0.708173866,0.784077749,0.474847616,0.203286728,0.000938939513,-0.0349600225,0.0479703304,0.130924144,0.199030695,-0.0992952238,0.15070799,0.109574038,0.0150445075,-0.00741172916,0.0902213617,-0.319381583,-0.131910622,-0.24872674,-0.0798261513,-0.228873697
93,0.878376363,0.86642643,0.914836118,0.475619219,0.851623063,0.61901036,0.625228305,0.849748164,1.03949603,0.493060031,0.439404561,0.681646513,0.590326131,0.468459352,0.397127368,0.389071776,0.316963522,0.154933198,0.132513143,0.17491205,-0.00711179081,-0.0410643769,0.0314446486,0.0736153575,-0.185847925,-0.439250222,-0.259260746,0.0646153059,0.0852485548,-0.365508647,-0.393944779,-0.262702035,-0.282700301
94,0.537832204,0.803221056,0.66515263,0.616371618,0.890917531,0.513505302,0.662004886,0.569139455,0.612698305,0.66400017,0.574875245,0.460308975,0.672736504,0.426698745,0.257494176,0.0686559314,0.217329212,0.198719224,-0.0591700944,-0.188985948,-0.0624677945,0.00302074029,-0.300220501,-0.0171246935,-0.15512501,-0.0396791553,-0.0828726707,-0.0552955167,-0.0205172019,-0.221178943,-0.210058511,-0.197551121,-0.30083657
95,0.65626666,0.657098019,0.72458522,0.533911954,0.710496301,0.456623405,0.664174248,0.728926235,0.574870256,0.724468665,0.305165157,0.43719721,0.466706557,0.587230381,0.278380805,-0.0783112849,0.0485493575,0.228670563,-0.0317497884,-0.171107376,-0.0696500525,-0.0370401915,-0.00985570204,-0.139814977,-0.0856841129,0.0719167787,-0.0449625497,-0.311297059,-0.142699744,-0.0962928615,-0.0282673492,-0.444334241,-0.284884843
96,0.536551889,0.462100414,0.531194524,0.673960376,0.638197192,0.587393583,0.474399479,0.467040177,0.268305969,0.345415021,0.371807448,0.0797341362,0.402838008,0.65591761,0.192758097,0.124308984,-0.0322461128,-0.0736015634,-0.168407038,0.0658978897,0.00982401308,-0.299680022,-0.0186515352,0.0256648402,0.0603308043,-0.147120507,-0.103381754,0.154504865,-0.281849259,-0.350506795,0.183772217,-0.313903395,-0.130723098
97,0.487310541,0.748073131,0.707627888,0.688756179,0.626827832,0.579877648,0.656308687,0.513540157,0.520267855,0.327057325,0.160498241,0.390629633,0.272592567,0.270958394,0.243873353,0.297207018,0.0461308957,0.0674061821,-0.216259748,-0.252382548,-0.152668661,-0.281159173,-0.28637817,-0.187346712,0.116800234,-0.0867069714,-0.45190698,-0.121487155,-0.218540217,-0.189767843,0.0152286621,-0.283970365,-0.584404589
98,0.501543321,0.654451913,0.510497819,0.383824107,0.475953347,0.320476005,0.286295829,0.227503827,0.205462389,0.415559834,0.279595291,0.190966908,0.185602379,0.290558333,0.248673105,-0.00286559632,-0.0160156737,0.133500177,0.126505318,-0.319868917,-0.304115535,-0.116297512,-0.00552852533,-0.0408834517,-0.267066792,-0.0146280992,-0.00144459703,0.0258325367,-0.14530048,-0.149895821,-0.223501663,-0.286934409,-0.382564389
99,0.79016199,0.970713569,0.479952796,0.627182049,0.555995957,0.453259565,0.340622918,0.53920163,0.427379327,0.575030598,0.438931186,0.156054596,0.131803684,0.54024978,0.238312064,-0.176327626,0.151805506,0.027161826,0.0102445441,0.0140139722,-0.0494874791,-0.119870954,0.0421057176,0.0207278363,-0.124877195,-0.303901525,-0.207717088,-0.115088349,-0.334642327,-0.109542436,-0.235874212,-0.225243588,-0.198512817
100,0.523313008,0.747822703,0.537225697,0.703306353,0.68987371,0.434011299,0.220191936,0.25316734,0.290385481,0.641254179,0.294418421,0.234575364,0.241877647,0.152776583,0.186121581,-0.142626629,0.313109551,0.239754368,0.0859363776,-0.339460409,0.0116193119,0.0133403918,-0.0244505313,-0.140656616,-0.192509393,-0.0940284306,-0.03338936,-0.0592857366,-0.221492041,-0.0159099122,-0.191039594,-0.236950856,-0.334217646
101,0.413767847,0.538373525,0.500899449,0.43247906,0.552394347,0.447175926,0.214278073,0.0175930048,0.252686283,0.166979754,0.408484566,0.0869755178,0.306182147,0.0431454238,0.45019179,0.315090495,-0.170655147,0.343105403,0.17564394,-0.0850470677,-0.0501073668,-0.072011643,-0.00243178861,-0.0777205598,-0.0174556453,-0.132245689,-0.257203687,-0.132452101,-0.177860116,-0.325842359,-0.098073817,-0.0356153244,-0.138539356
102,0.686526688,0.508663453,0.598762611,0.262008383,0.393696785,0.345863749,0.36620812,0.137096326,0.427371379,-0.0894041261,0.413846534,0.336856143,-0.0542125367,0.0142453165,0.0141735197,0.241762238,0.222401982,-0.0217811058,0.306132156,0.159761049,-0.0271048005,-0.05929245,-0.132362228,-0.366128741,-0.0389117601,0.0163561418,0.101054997,0.0432173425,-0.0386925546,-0.22885482,-0.0798354721,-0.281644305,-0.45409124
103,0.456787271,0.469269891,0.537944675,0.34234619,0.509675437,0.222802926,0.123191672,0.378761016,0.205557453,0.370307605,0.316346786,0.126351261,0.279171536,-0.104607579,0.298718206,0.136543027,0.334849208,-0.0327978982,-0.0401316058,0.138491717,0.0679587494,0.145678964,0.181065992,0.0377081149,-0.104566634,-0.306671559,-0.084198641,-0.300595067,-0.226928647,0.0145958593,0.0491860925,-0.311448831,-0.490589815
104,0.477063047,0.380937014,0.38188243,0.514518477,0.506138893,0.424472237,0.249500505,0.234071267,0.132614844,-0.0183295686,0.296283562,0.206013881,0.103008153,0.249440267,0.147380166,0.172290473,0.284413662,0.0482932122,0.166198944,0.0158285438,0.0657959969,0.0745838672,0.205961078,0.116368449,0.0455581733,-0.137037642,-0.199759135,-0.00334189741,-0.166167754,-0.273240299,-0.314272565,-0.0261468495,-0.419040765
105,0.612519324,0.468218128,0.401425726,0.571210909,0.417558971,0.392632337,0.227165273,0.370303444,0.27681191,0.0215834454,0.1051825,0.353756434,0.138534394,0.161699373,0.272414684,0.0848438765,0.191527536,0.406232926,0.347739548,0.339834017,0.143707136,-0.0133240811,-0.102317818,0.0615342156,0.0456576349,-0.0575932131,-0.0522040599,0.175204941,-0.198061961,-0.250037514,-0.30992047,-0.323154727,-0.41633537
106,0.259874796,0.302261737,0.617566241,0.21281054,0.427091431,0.268586876,0.302006559,0.367607421,-0.0700191563,0.537392591,0.345465621,-0.044056136,0.0482401725,0.0040973931,0.260415965,0.153400492,0.34073608,0.22747216,0.056774769,-0.0157051124,0.175260235,0.0690744096,0.185352561,0.00575044668,-0.0437149869,0.00015467028,8.85293439e-05,0.0220815323,-0.0634576019,0.118158467,-0.132376755,-0.379452457,-0.669722623
107,0.448897874,0.327194749,0.417008383,0.381868262,0.417155362,0.0325398576,0.16465274,0.425278317,0.114243907,0.264099735,0.224405569,0.288741224,0.252728963,0.299699709,0.226429387,0.312153678,0.12485356,0.238020921,0.322416651,0.281036768,0.148165909,0.182836318,-0.0930433967,0.147580752,0.130774102,0.189661585,-0.102006884,0.0413055677,-0.157310484,-0.207962099,-0.0449248777,-0.142660729,-0.188179359
108,0.246710681,0.25926535,0.368116701,0.727980186,0.239548893,0.3214561,0.45289516,0.112463501,0.0222053479,0.302641178,0.204304203,0.0482419451,0.391657556,0.261442401,0.484287432,0.189577508,0.235526166,0.450349771,0.237533193,-0.0433142256,0.183943378,0.136471304,0.0102903622,0.119881756,0.165141734,-0.0436285844,0.156195323,-0.0829109306,-0.157284816,0.0607693641,-0.0499683595,-0.279433673,0.0100267352
109,0.293805845,0.312524313,0.351604792,0.387102107,0.465135787,0.157470036,0.437403111,0.154138935,0.235755642,-0.0327624045,0.303427078,0.351289107,0.030238761,0.22607723,0.162326147,0.219634608,0.135187255,0.336025897,0.32810731,0.0900847802,0.256621035,0.17601883,0.0756035415,-0.0196539371,0.150299841,0.148308686,-0.0209925359,-0.0378443134,-0.0673181337,0.288196232,-0.161352162,-0.0366560311,-0.0806085256
110,0.0328900132,0.318991023,0.28759843,0.538300828,0.110191474,0.175422179,0.329688931,0.160809516,0.42156314,0.291001854,0.000713797754,0.273400845,0.17755878,0.377588297,0.397441872,0.60807493,0.430236027,0.248354497,0.532156267,0.448638318,0.458820932,0.276627848,0.178316714,0.267393482,0.183615963,0.31169088,0.039490902,-0.0149418782,-0.175401222,-0.00212512325,0.0187912061,0.171941096,-0.118559095
111,0.431550327,0.233725703,0.297665894,0.114873408,0.225748745,0.417101617,0.200001836,0.0669650226,0.211493863,0.408313972,0.0533140263,0.444448365,0.156008138,0.358017589,0.353702773,0.406299761,0.425254948,0.515005149,0.294759581,0.57131902,0.246890304,0.196796483,-0.127105495,0.111632607,0.30531596,0.254956512,0.279401664,0.136271127,-0.240973011,0.15874132,-0.0777599267,0.0949986241,-0.381887368
112,0.302512871,0.206120341,0.398905654,-0.0105172884,0.382837028,0.122029055,0.295967515,0.105351547,0.261539511,-0.0181952938,0.108455472,0.07825379,0.290664778,0.389863519,0.342538324,0.709146464,0.412860319,0.25202927,0.371610862,0.551530036,0.185497987,0.258524166,0.330837736,0.108556343,0.394849556,0.0440166,0.0349122146,0.264077008,-0.129047325,-0.017004707,0.0466021825,-0.128886557,-0.224262748
113,0.200412987,0.22705706,0.332577328,-0.082720298,0.266094924,0.26142744,0.250064444,0.0624361846,0.199150906,0.375626776,-0.0575340993,0.284349083,0.28223163,0.139977115,0.499261519,0.476888645,0.438337061,0.467528548,0.381348263,0.15131486,0.316801461,0.341067264,0.166010265,0.130790376,0.242261959,0.0696598786,-0.0427606589,0.311738792,0.199342211,0.00785547641,0.016002881,-0.23861567,-0.135223362
114,0.155909945,0.0118608723,0.0623377403,-0.0362142371,0.265641201,0.209689537,-0.0575474897,0.284443265,0.17466908,0.10856593,0.168091783,-0.0118272744,-0.0279588759,0.401936444,0.489499723,0.28308597,0.521453114,0.294461854,0.607789416,0.783795382,0.469207504,0.200123666,0.224032569,0.171087165,-0.0432763542,-0.058609436,0.179832824,0.00578015939,0.142464092,0.295250765,0.0228660532,0.0622979964,0.0325470259
115,0.118518714,0.0805443119,0.293736606,0.349759769,0.369375995,0.341795101,0.222474587,0.247160105,0.0964267646,-0.128154872,0.409471594,-0.0625495545,0.341121652,0.455562652,0.567221003,0.460804533,0.340463858,0.429151189,0.401025668,0.211386968,0.529703029,0.271853096,0.382806438,0.25451895,0.0636399093,0.262581774,-0.0812035366,0.315950054,-0.0214535148,-0.136134742,0.0039859291,-0.00145332324,0.166624532
116,-0.101373342,0.0897691544,0.121825028,0.0510706939,0.147932193,-0.0283971005,0.16123716,0.0545425024,0.163549162,0.143474219,0.154227696,0.146522827,0.269271944,0.190792184,0.6033374,0.533249691,0.451470565,0.727096426,0.368916372,0.686615409,0.434460769,0.298698768,0.491561748,0.140210237,0.196798063,0.2561665,-0.0143462787,0.298345128,0.269690839,0.334931883,0.277212546,0.263939392,0.130565272
117,0.232977631,0.223359003,0.109438563,0.119962267,0.14139356,0.38249572,0.171161902,0.0276928896,0.252307565,0.209720874,0.162732373,0.36072255,0.268916655,0.287612755,0.353697379,0.590513283,0.548886876,0.650851562,0.544104503,0.451811389,0.361240862,0.473081197,0.294770371,0.175869129,0.280616276,0.0828009252,0.160298498,0.333284134,0.146378093,0.0384845502,-0.159249247,0.118874592,0.217020038
118,-0.139844942,-0.164656088,0.0641398652,0.00290335216,-0.0596479691,0.00504381557,0.0180560263,0.194031049,0.0178288639,0.0994352884,0.124844555,0.149620465,0.212884303,0.357895763,0.417689889,0.342173383,0.403427455,0.583193591,0.366878478,0.677595116,0.440543007,0.252786575,0.416734836,0.517296684,0.298699736,0.00798084977,0.141006557,0.00910234673,0.14452511,0.324401078,0.272110383,0.0480174979,0.170003234
119,-0.0678080911,-0.0896496724,-0.217276303,0.0607151038,0.0539841627,-0.090725198,0.137317821,-0.00296616389,0.123499204,-0.00575275706,-0.0467631891,0.0555640969,0.209425389,0.162241123,0.0741985117,0.562700298,0.472084764,0.459166548,0.379261718,0.194810353,0.651753582,0.43320946,0.378159323,0.458414301,0.202007486,0.0671245246,0.0323790225,0.121660274,0.129409409,0.0546976115,-0.0637382724,-0.0744547173,0.174377062
120,-0.323728933,-0.30936968,0.0812901012,-0.0656296659,-0.161256374,-0.00391886842,-0.103209828,0.0782204568,-0.0899964657,0.237037063,0.197848555,0.341464928,0.190792148,-0.0676476244,0.15194861,0.403555218,0.334178301,0.612415659,0.35457557,0.681366727,0.478613322,0.000824687186,0.222898835,0.402455583,0.181459692,0.232321465,0.0764262869,0.59390746,0.224265583,0.448626079,0.232187863,0.114771096,-0.115225235
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,0.264353725,0.470539258,0.235402944,0.415624536,0.0468468205,0.394188522,0.0414959103,-0.0813142576,0.17178971,0.183523265,0.0664981013,-0.0416579391,-0.0189907122,0.0369104815,0.0555641254,0.0952997069,-0.0622588762,-0.0914280561,0.0494062486,-0.288383967,-0.254792842,-0.0347206693,-0.235851373,0.0614504201,-0.274313771,-0.0960048156,-0.0740062027,-0.0734314176,-0.24748102,-0.22733744,-0.453367863,-0.593807936,-0.416504884
1,0.527493379,0.419027809,0.609827961,0.41219468,0.117700567,0.209329147,0.265193416,0.161104977,0.163248179,0.0155608114,-0.0425380627,0.0940278521,-0.0716378424,-0.0892125241,-0.0583790752,-0.00839348987,-0.265468614,-0.239908396,-0.226848406,-0.0151560467,-0.346603743,-0.0287588205,-0.229051128,-0.0582903252,-0.12702641,0.0227259728,-0.0350725347,-0.400363671,0.0779951272,-0.199917526,-0.10556685,-0.180967208,-0.380391058
2,0.31696824,0.501318774,0.374390213,0.00821305482,0.343648149,0.26294818,0.190617479,0.27815851,0.278367626,0.0620567727,0.315996665,0.0876622,0.169563492,0.174180258,0.139678274,-0.0376069493,-0.252157239,-0.0146059572,0.0282069397,-0.13948411,0.181054832,-0.10175706,-0.00691593799,-0.45699922,-0.241760001,-0.132315465,-0.22963984,-0.172781216,-0.213738516,-0.336320472,-0.425885809,-0.0443191254,-0.328060964
3,0.393412968,0.763502048,0.576146718,0.355292286,0.30548021,0.0386317483,0.207931141,0.00445445059,0.2427801,0.0564754316,-0.200442585,0.168531305,0.0978869763,0.23670698,0.131118951,0.0028686298,0.117743732,-0.0817580441,-0.148183861,-0.14944606,-0.446187579,0.0886350268,-0.216212139,-0.0784045817,-0.0949070434,-0.110516317,-0.222425175,0.0101699379,-0.15808984,-0.329054406,-0.426617223,-0.378477596,-0.214781946
4,0.600044203,0.478995773,0.274513741,0.387851134,0.600727394,0.27223795,0.53918533,-0.0768676539,0.14368663,-0.0826540355,0.0514614159,0.116477824,0.0301265389,-0.0688765938,0.131050397,0.192155241,-0.0417340547,0.0130419478,0.0354664762,0.0304500154,-0.00315523048,-0.0451943933,-0.0901862263,-0.396968826,-0.254258296,-0.139405231,-0.1741241,0.00474842365,-0.101739446,-0.033708118,-0.155529419,-0.282777567,-0.388112186
5,0.113127689,0.512743446,0.317288694,0.367579799,0.156332823,0.100521375,0.310734427,0.189245642,0.052575478,-0.0713575366,-0.112229489,0.162675881,0.532167497,0.188707045,0.111769482,0.0920309335,0.0381670211,-0.0934213481,0.135872911,-0.149095576,-0.0261310687,-0.145600595,-0.0417096802,-0.307134623,-0.16014375,0.0433423579,0.116918891,-0.027537138,-0.0379628953,-0.201384669,-0.399285128,-0.269181099,-0.441700862
6,0.513105788,0.225821187,0.550095294,0.447034827,0.234038773,0.351360602,0.130458574,0.395774328,-0.0429826683,0.223148727,0.123898581,0.152512803,0.0393494205,0.28760167,0.371624202,0.197366445,0.239899649,0.251825933,9.47096886e-05,0.0588418214,0.0739626937,-0.186644205,-0.122389671,-0.299806217,-0.241750791,-0.060648716,-0.328822808,-0.213429227,-0.221946736,-0.267593125,-0.103816546,-0.259560849,0.101990138
7,0.443830016,0.370729133,0.57109576,0.359358852,0.291135527,0.252173112,0.0637598866,0.444757394,0.373258306,0.029662542,0.00545803041,0.23956334,-0.0463668205,0.359951561,0.245866946,0.298676589,0.362630712,0.233546183,0.259503634,0.13644787,0.144663365,0.177775205,0.329285327,0.127973268,0.210378768,-0.14426489,0.0862768005,-0.193311156,0.127244989,-0.142934351,-0.19784934,-0.369293855,-0.397954905
8,0.339922209,0.380932392,0.403321945,0.404278454,0.242548128,0.258520517,0.240686395,0.114179422,0.0108262434,0.0519186714,-0.102938848,0.133989671,0.32221897,0.186709788,0.00388549005,0.341039595,0.0632351745,0.129590472,0.385903492,0.205961317,-0.067242465,0.0473842163,-0.093750691,-0.0679853423,-0.0578031251,-0.0987676052,-0.208916082,-0.0791263327,-0.196562386,-0.27332285,-0.115317746,0.0394125278,-0.136835667
9,0.431680676,0.246857674,0.400551825,0.248142372,0.130701851,0.24961077,0.200143169,0.277768687,0.406635954,0.282909669,0.104522035,0.280050139,0.20770756,0.19517647,0.164843043,0.274026569,0.143439722,0.437028463,0.00784676096,0.150623831,-0.0252004307,0.121244975,0.326917031,0.138697667,0.0967330451,-0.00469560834,-0.135652752,0.0814384113,-0.172666765,-0.0497331262,-0.0657129587,-0.0971308773,-0.375117483
10,0.235801513,0.479139024,0.567601723,0.303075873,0.360305934,0.479449141,0.0266006263,0.244794975,0.280704896,0.163181995,0.244652212,0.0412497007,0.338646172,0.290635162,0.150564928,0.434154399,0.417318967,0.399947909,0.358083491,0.30656867,0.121748105,-0.037422846,-0.00446526686,-0.0412406136,0.0142994312,0.00705990117,-0.0581526156,0.202966215,0.0979050552,0.0162910866,-0.145480365,-0.317996778,-0.318073525
11,0.290349962,0.289342963,0.490372379,0.479187654,0.499403411,0.0937787238,0.088866913,0.301370751,0.0398771479,0.250585966,0.443912547,0.31921242,0.377768865,0.212203565,0.243558502,0.244625455,0.402307214,0.5397452,0.0522793884,0.200643548,0.346372289,0.106971846,0.304375319,0.252856486,-0.27853556,-0.0688044705,-0.147184356,0.0155556024,-0.0996921626,-0.148017966,-0.158882467,-0.133730616,-0.33750963
12,0.197688622,0.517811159,0.0240493604,0.454793406,0.159348941,0.545895115,0.571964481,0.272620255,0.289029894,0.225224047,0.0862570996,0.265114982,0.243827921,0.220009334,0.720991455,0.156985514,0.364260514,0.476155067,0.398053119,0.341833727,0.351715,0.260144688,-0.0689992312,0.0915195092,0.108511224,-0.0430830064,0.030151562,-0.10752248,0.0283332995,-0.0645311287,0.148700015,-0.130516398,-0.188307921
13,0.242401595,0.450435899,0.42860356,0.301828113,0.29534997,0.299251146,0.2093919,0.177036623,0.228836172,0.0407694174,0.357004924,0.298880856,0.415942467,0.2171714,0.314544571,0.114375204,0.302622245,0.275585928,0.26233208,0.0832251441,0.589808838,0.298635426,0.160804701,-0.0212087216,0.154910171,0.178744339,-0.102016416,-0.116056009,0.107852189,0.0335428861,-0.19415343,-0.0384506192,0.245586591
14,0.406624746,0.21501233,0.325346906,0.144307987,-0.0263684864,0.267107034,0.211469268,0.329946922,0.104941234,0.221000246,0.136299862,0.214363119,0.282404493,0.283263447,0.264768461,0.263587983,0.570775325,0.40063264,0.499250712,0.634809853,0.0281278167,0.181462058,0.415636783,-0.0250901709,-0.288006374,0.159804824,0.269301601,0.219345806,0.107344124,-0.331453678,-0.0933533191,-0.35384785,-0.169769131
15,-0.186426973,0.204580745,0.457795043,0.119997941,0.370253644,0.21438993,0.283226934,0.0858859478,0.0768740678,0.309012516,0.358350786,0.198665854,0.422849923,0.446386234,0.535150555,0.309745992,0.456439674,0.437404745,0.443618508,0.632954964,0.263951658,0.496660818,0.342899925,-0.123277356,-0.00673754822,0.164367394,-0.0807276584,0.113612464,-0.000272341803,0.211682966,-0.0191032344,0.0528334118,-0.0873852376
16,0.252723898,0.339184151,0.185869416,0.207311567,0.22063968,0.421209328,0.206326362,0.15207738,0.0427562945,0.264761483,0.0186046497,0.166082311,0.209280509,0.399952085,0.381766317,0.330602758,0.656166568,0.508818389,0.545159797,0.317155234,0.362028133,0.365750345,0.531569569,0.19995719,0.127943488,0.289547735,0.0549231768,0.0523160783,-0.138935035,-0.18639383,-0.172649441,0.0136717214,-0.188643043
17,0.247113303,0.272901879,0.0761805052,-0.0506984385,0.0893935031,-0.0483298352,0.00282871795,0.211514215,0.173273374,0.127786624,0.186294232,0.38620737,0.216702308,0.056251586,0.00358553962,0.413041158,0.491317148,0.447893681,0.356232457,0.264635891,0.414957872,0.160248604,0.38015193,0.00173836444,0.0814015957,-0.0208911894,0.153154479,0.0603718,0.276219896,-0.0487126764,0.0859654351,0.304580236,0.209590816
18,0.118926157,-0.186372416,0.223633419,0.241835619,0.324271028,-0.0890198013,0.234321974,0.112974288,0.256797338,0.0947936773,0.120028013,0.00706293075,0.211168557,0.284496257,0.204519771,0.309045521,0.426081466,0.674461145,0.852130946,0.517272286,0.457878648,0.202704024,0.434979622,0.312465013,0.0636181983,0.107369031,0.0282152809,0.137892484,0.0951784362,0.0315214215,0.0283600063,0.0977483135,0.154059459
19,0.093874187,0.365584593,0.159514229,0.273499739,0.230411172,0.262343266,0.241849417,0.049806555,-0.149023593,0.266247969,0.159181302,-0.0739508957,0.249079078,0.216818665,0.528109007,0.457526455,0.407651138,0.412036643,0.374313721,0.639452217,0.507665938,0.580886338,-0.0320961273,0.157413458,0.415650537,0.0313281198,0.122625945,-0.00289321624,0.223867947,0.221808123,0.146739467,0.181048001,0.288486248
20,-0.0108460093,0.106605824,0.0306473584,0.281375432,0.154083071,0.156084905,-0.0383567829,-0.0165481654,0.0349081938,0.205695763,0.424315758,-0.0520995697,0.12691457,0.405698536,0.24392111,0.418250123,0.594447561,0.659476037,0.23795978,0.417608166,0.451692741,0.277240794,0.441522678,0.271402632,0.298065934,0.0442890855,0.197385908,0.173466358,0.214029769,0.0699546254,0.169242204,-0.330618282,0.175004205
21,0.0641643957,0.250787568,0.113004124,0.318749416,0.13640271,0.0978270348,-0.121157434,0.0803562641,0.0343585142,0.104602298,0.137316626,0.174935181,0.00720388418,0.233291351,0.35780161,0.397043866,0.288869156,0.431597156,0.169911013,0.209705542,0.32699979,0.283605379,0.427335239,0.224953812,0.183837179,0.291858798,0.294600418,0.163240036,0.0682979592,0.244421049,0.264610538,0.0789809439,0.195066185
22,-0.0703938518,0.0443558019,0.136233267,0.247482859,0.0415855915,0.0658842851,0.283341548,0.010919892,0.134348045,0.28653843,0.28397127,0.226688193,-0.00256016276,0.23623582,0.213647307,0.448836576,0.479402696,0.333115126,0.50807809,0.48357493,0.276607802,0.424983932,0.647991242,0.361812422,0.150011965,0.41325862,0.237122075,0.026931607,0.243228673,0.140312874,0.17836684,-0.102646751,0.00466480977
23,0.0201287678,0.037663818,0.116767727,-0.122314424,0.250186215,0.133555311,0.196169297,0.275096991,0.112286356,0.0262726081,0.193387222,0.361778417,0.0747429819,0.144586662,0.236309292,0.490850719,0.326833564,0.409243972,0.636140927,0.530692203,0.417923139,0.383842825,0.225759704,0.354651803,0.35557692,0.271659539,0.209928309,-0.0283796067,0.0715916569,0.00973579163,0.255993223,0.282256571,0.221734279
24,0.154484249,-0.0855542858,0.288565777,0.0695444689,0.117552986,0.0998864926,0.0875326842,0.330541421,0.331538337,0.252493466,-0.00254320202,0.108857139,0.436594855,0.178051775,0.398122085,0.343869862,0.460968256,0.236149829,0.303805032,0.314994115,0.203993436,0.425264897,0.0342787193,0.270565835,0.273509657,0.421038092,0.25582944,0.194580175,0.226522867,0.0999429484,0.0486442176,0.136827414,0.306134918
25,-0.19524016,0.0176098313,-0.00707720183,0.262413124,0.112567078,0.265215257,0.367948944,0.460145531,0.350745767,0.208875136,0.281627414,0.325205943,0.1304239,0.186504054,0.170997232,0.302562528,0.301681203,0.300613903,0.36932784,0.400022748,0.305458316,0.457535778,0.481926348,0.176275809,0.169605562,0.42956667,0.456679947,0.0337761455,0.122621021,0.176165359,0.268569871,0.0559297829,0.30808945
26,-0.329617546,0.241078239,0.304650302,0.267944202,0.365073854,0.452380884,0.271060193,0.211081668,0.432554953,0.388860934,0.200831668,0.418170564,0.18386044,0.381414165,-0.105975566,0.233744005,0.365131206,0.285645355,0.511393191,0.334461905,0.444217059,0.458585857,0.62157168,0.218039602,0.136705282,-0.0774441869,0.472959541,0.0521070935,0.275714052,0.359258618,0.133376091,0.0236387142,0.153942653
27,0.553243268,0.490061632,0.404684328,0.105873934,0.584263648,0.43028577,0.257278581,0.417389404,0.283276222,0.171405029,0.524410624,0.18245538,0.559314091,0.604614477,0.199756108,0.175051049,0.422563629,0.169885685,0.366586464,0.47562836,0.23838717,0.0379916783,0.352605178,0.242630683,0.11697149,0.126116426,0.123752388,0.0259480461,0.206232268,0.469582312,0.116871831,0.304796872,0.539097244
28,0.346880856,0.340129747,0.412693632,0.685343284,0.744032123,0.60877862,0.650128308,0.643655848,0.692205583,0.869781748,0.594738748,0.362696189,0.619243917,0.279482844,0.315165468,0.195735637,0.168804872,0.490032238,0.36965778,0.420258265,0.283127078,0.185714818,0.401865734,0.032351222,-0.0336999132,0.026786206,0.114242651,0.14900057,0.268742085,0.316329742,0.292004835,0.261112839,0.449299772
29,0.218013162,0.215033296,0.694334419,1.06336223,0.705899229,0.872657905,0.775436246,0.967864353,0.675163249,0.568176373,0.293035648,0.706321803,0.621189795,0.193178233,0.394439786,0.420181367,0.213509892,0.40199744,0.388250468,0.326835714,0.337603627,0.463404015,0.272175617,0.197813588,0.223774442,0.111449512,0.138076356,0.166627396,0.324460248,0.377386206,0.280353815,0.374951389,0.427658727
30,0.295830413,0.443504788,0.558951952,0.92811077,0.909762463,1.1304237,1.01882822,0.929355756,0.909046466,0.953296381,0.910112509,0.374461055,0.591012629,0.549808304,0.418218446,0.128766131,0.269676466,0.328287435,0.247213339,0.329497897,0.351006006,0.25501929,0.348389108,0.447542832,0.230033406,0.268320149,0.110156045,0.307479919,0.162113044,0.409616495,0.14904791,0.248789422,0.339550154
31,0.228723228,0.305215431,0.701147953,0.729154295,0.955252021,1.11794354,1.16253078,1.49062025,1.22253597,1.17696377,0.957274373,0.804875092,0.539670194,0.603653474,0.767221831,0.404074945,0.438306636,0.295348738,0.164460667,0.339974634,0.301781651,0.1764118,0.169127153,0.226991902,0.189557902,0.0962340175,0.204807054,0.218381706,0.25160071,-0.0036733088,0.0218315592,0.163709202,0.394663957
32,0.426906048,0.639233315,0.90602533,0.828605297,1.17017532,1.17686975,1.37937268,1.47060161,1.39843309,1.21790177,1.32328919,1.16945291,0.925323038,0.869614778,0.492888607,0.403207248,0.408505328,0.22483478,0.578223981,0.387600063,0.37175894,0.0353882316,0.327221108,0.381509161,0.163657939,0.347870622,0.207183407,-0.124368612,0.453878048,0.411203872,0.0202981559,0.226440723,0.512191182
33,0.66405883,0.658816749,0.876332744,1.23885883,1.30260219,1.53149302,1.24404135,1.67275222,1.51714184,1.48862788,1.31536952,1.17711512,1.13024354,1.10636467,0.756046306,0.611624319,0.588444313,0.464711574,0.35301937,0.352949143,0.30696957,0.347825914,0.343990786,0.123121184,0.11371733,0.17145391,0.27445291,0.171794829,0.374692706,0.183349075,0.265686028,0.194200373,0.184047927
34,0.423374153,0.847047959,0.93718634,1.22949659,1.40219337,1.40691094,1.89083919,1.96133721,1.89978314,1.95217622,1.70077056,1.66735645,1.20278628,0.993649203,0.930076117,0.610176168,0.762888914,0.595777945,0.580783097,0.14614354,0.128562896,0.237682795,0.281007485,0.365825475,0.149874692,0.327001226,0.196173811,0.0319702656,-0.0836589464,0.342113588,0.0546891459,0.308405962,0.319201312
35,0.294024889,0.918024815,1.02330435,1.15755588,1.37169991,1.5397996,2.1149523,2.00754412,2.16723738,2.11891869,1.85515335,1.60330359,1.29209771,1.51665612,1.00652184,0.623317557,0.484464137,0.515573559,0.510392447,0.611917051,0.348403847,0.369377952,0.392119177,0.0411490507,0.248504171,0.0531137987,0.13323778,0.350748764,0.202091264,-0.00797076516,0.0383733176,0.249322296,0.229675424
36,0.631930579,0.620091902,0.903184006,1.28319305,1.40940195,1.75783499,1.86928093,2.16867391,2.06379213,2.06599346,2.09643564,2.02752184,1.59870121,1.29504482,1.26196227,1.12249343,1.02226245,0.656291741,0.387644647,0.390631199,0.291379836,0.170405874,0.161507842,0.116189129,0.0299462758,0.157639221,0.27403772,0.0523704958,0.201564388,-0.0779071563,0.215169005,0.208716172,0.372447348
37,0.426038453,0.490486061,1.06365775,1.31608902,1.68148008,1.87724807,2.12694681,1.96746453,2.33541224,2.3495394,2.69309774,2.12640392,1.95340438,1.77348499,1.21531551,1.08434427,1.05619615,0.512090748,0.433546754,0.57026379,0.444979021,0.469111486,0.21836502,0.268558406,0.0421298798,0.173060645,0.205110052,0.0686952919,0.114285397,0.0632778124,-0.0807006712,0.230083608,0.346464765
38,0.542006116,0.816873742,1.03800858,0.932618891,1.66548247,1.69923174,2.18133568,2.41357505,2.46426173,2.30067604,2.3206778,2.0045221,1.92189023,1.72981373,1.62873386,1.26922375,1.21665034,0.778084455,0.533350913,0.769828215,0.440655043,-0.0179715369,0.0582519343,-0.0111594419,0.23031491,0.0131926162,0.0257851488,0.240044313,0.354211791,-0.103865118,-0.0159558795,0.269880623,0.290540199
39,0.217924082,0.619322728,0.495381475,0.884105508,1.17158367,1.91914704,2.28517092,2.13321515,2.26788569,2.52376887,2.46618559,2.12233592,1.96925859,2.23012396,1.66839425,1.63385818,1.10152338,0.803439443,0.541399623,0.520605472,0.505473142,0.387400158,0.117229181,0.167282882,0.033785578,-0.0446167951,0.112672298,0.311470961,0.237503613,0.25437263,-0.00892138893,0.296453268,0.0996485176
40,0.301795223,0.552215793,0.804016794,0.898159174,1.39138782,1.69493692,1.6873249,2.24384437,2.41592825,2.00729914,2.45091629,2.32899903,2.32060487,1.85983199,1.72886063,1.45674393,1.41163102,0.80622539,0.914185777,0.374547841,0.248769494,0.293425447,0.182862954,0.438276982,0.231735803,0.0634919308,-0.2817138,0.233753249,-0.0470331965,0.0946468418,-0.0747453355,0.0235309599,0.404282803
41,0.117859732,0.139502829,0.716501323,0.906012128,0.796939183,1.56738198,1.66434958,2.0790816,2.07467774,2.25773789,2.31575816,2.08219726,2.24393827,2.12668055,2.05285059,1.3702731,1.20726477,1.16378698,0.778986044,0.651590354,0.438940441,0.326096066,0.503751847,0.186928216,0.321992147,-0.143318089,-0.202960919,0.07080556,-0.00550530621,-0.00671841962,0.0208600724,0.0437542481,0.155676061
42,-0.069641059,0.120664285,0.565455573,1.10492338,0.976600706,1.51091318,1.48797589,2.16663798,2.05142407,2.17140482,2.15179376,2.33930286,2.20839453,1.87801305,1.41206752,1.57667314,1.23891179,1.11476992,0.736648646,0.7488266,0.531153397,0.401861091,0.0778705461,0.424572042,0.0479083665,-0.0436523149,0.261956134,0.286471713,0.358144832,0.218565253,0.12896216,0.055099797,0.202709487
43,0.307143122,0.261634358,0.127152352,0.787640612,0.681418778,1.34348221,1.3723572,1.77482175,2.00157768,1.79412485,2.07061103,2.30272664,2.18927966,1.61799293,1.74285201,1.13715313,1.36078624,0.988942923,0.946969311,0.800240118,0.653041949,0.507548011,0.497333361,0.191125292,0.0228828713,0.176584145,0.0153252136,-0.0215020103,0.193503307,-0.0467507526,-0.0145076574,0.120420577,0.137961606
44,0.201259909,0.403034599,0.150150649,0.623283026,0.586317527,0.850968155,1.20370058,1.49393092,1.50827223,1.66304997,1.80466285,1.93678537,1.85370692,1.52084049,1.44738147,1.52636736,1.18084419,1.21673614,0.630008401,0.618121661,0.637031309,0.405840466,-0.0219079832,0.0849387812,0.182985585,0.193673542,0.0968703323,-0.00983145017,-0.0713640056,-0.188842943,0.259162678,0.138000582,0.194308582
45,-0.0071077328,0.271155559,0.0510673252,0.35258394,0.841323308,0.606946344,1.00485551,1.11398771,1.41418362,1.66004994,1.35760655,1.74525845,1.62808019,1.38177444,1.2792342,1.35694692,0.895531341,0.96805333,0.834282606,0.800882141,0.799586234,0.253314371,0.280740636,0.0960353838,0.0934071045,0.165427622,0.0812036729,0.0575322818,0.22519494,-0.0639505214,0.10830654,0.142319749,-0.142815699
46,0.245113402,-0.0813343209,0.301002338,0.239570956,0.498337418,0.644730862,0.894799971,0.760508843,1.05270294,1.25661941,1.31769238,1.49592051,1.47017513,1.37533207,1.35121549,1.21271994,1.03640079,0.445088643,0.754694876,0.311565824,0.493807613,0.385644288,0.458163698,0.365807219,-0.0527392943,0.0469826507,-0.0552955549,0.205193595,-0.0868781117,0.268911476,0.295991586,-0.107188423,0.177524222
47,-0.126306529,0.310694965,0.0396479897,-0.0353655995,0.357290564,0.428504166,0.620099309,0.65954824,0.89265319,1.1219278,0.96823334,1.04733914,1.23440452,1.21800431,1.1690024,0.831403908,0.675321878,0.746102165,0.651679209,0.58762515,0.418579663,0.0369910369,0.403617644,0.181123691,0.291271526,0.0907176776,-0.217776426,-0.124745491,0.153000131,0.174977567,-0.0753908539,-0.0870012825,-0.1513204
48,-0.0775329683,0.307740615,0.317218558,0.244828993,-0.00876392876,0.123939231,0.239930988,0.729809933,0.678536324,0.522993992,0.622355602,0.840798332,0.804659561,1.20238032,0.907516818,0.762025905,0.608966961,0.432702542,0.367376699,0.0850424503,0.266061086,0.0108114421,0.0116312401,0.116677698,0.0126303908,0.229877384,-0.061880335,-0.439565528,0.160800175,0.0480635135,0.132729929,-0.0083972417,0.315810559
49,-0.191860517,0.0938248017,0.0194750116,0.0498382382,0.129847692,0.390636132,0.462998131,0.568505035,0.881743993,0.318406889,0.792003378,0.880062066,0.769528373,0.821909491,0.654741773,0.574558678,0.733435611,0.292864535,0.409227513,0.30150746,0.344799874,0.132739377,0.0864328834,0.238896391,0.233910199,-0.0563308566,0.0136466983,0.159809887,0.284953543,0.203202308,-0.0866082356,0.0519768119,-0.20608158
50,-0.000359523433,0.205449638,-0.10552493,0.28569737,0.454936605,0.000939513227,0.359199545,0.383730238,0.324390528,0.429552795,0.757786741,0.565793725,0.728856119,0.482106766,0.713469675,0.200531317,0.369377772,0.318691241,0.204328212,-0.129184572,0.0933520466,-0.0605472169,0.0935731591,-0.0159418656,-0.339897413,-0.211894397,0.128211322,-0.0551981129,0.0482477947,0.0861860875,0.0493048452,-0.245213676,-0.107927962
51,0.311759835,0.0191282081,0.0520833149,-0.0392343299,-0.0838983207,0.239588591,0.235324883,0.0736130651,0.0772156756,0.417877339,0.570297281,0.324050543,0.274281288,0.425471943,0.328304842,0.216328718,0.198168014,0.209015106,0.202058147,-0.0239999807,-0.101283952,-0.150871721,-0.16408203,-0.18978427,0.235009876,-0.0593610281,-0.202214546,0.0266141134,-0.0820713481,-0.312756442,-0.156321992,-0.1175186,0.0807145646
52,0.146505065,0.402112195,0.193909077,0.170680252,0.147419451,0.0105877558,0.069544034,0.154613529,0.0662476635,0.400720881,0.204382975,0.297948553,0.148106795,0.449213389,-0.063936983,0.0207674162,0.147992804,0.0970519261,-0.114330011,0.0687206697,0.0166171846,-0.12197318,-0.0653023141,-0.0932021759,0.0893911157,0.163352203,0.0998269469,-0.192611562,-0.131677722,0.0489300994,-0.2494523,-0.166070007,-0.169964441
53,0.184522685,0.148005628,0.251737483,0.124573089,-0.132428332,0.172370504,0.115413475,-0.070220479,0.111650134,0.108514063,0.257633024,0.148158248,0.395853848,0.352011297,0.509309269,0.0111176942,-0.176581268,-0.0058247932,0.0860173789,-0.224478602,-0.304259955,-0.149042818,-0.0428784908,-0.0819769101,-0.256439068,0.122688262,-0.0411962345,-0.255975178,-0.00739793479,-0.18222369,0.00934094839,0.0680809542,-0.272629245
54,0.324984954,0.446312518,0.244264488,0.0554383833,0.0725242264,0.00600745172,0.320927319,0.19576477,0.0963047974,-0.133901415,0.236784993,0.518036465,0.212719403,0.0182160386,-0.0625996688,0.02335863,-0.191907439,-0.321586811,-0.130389376,-0.303082655,-0.12154223,-0.146448043,-0.0892220619,-0.0174280834,-0.155635473,-0.222342392,-0.132134389,-0.160892598,-0.131687666,0.0198260323,-0.0643144699,-0.0849926377,-0.170397141
55,0.321589302,0.0301596222,-0.0478591158,0.174054505,0.189169246,-0.0749669465,0.100510523,0.0523086528,0.23735427,-0.145026408,-0.0766513237,0.0706468987,-0.113415672,-0.374814503,-0.0272611746,-0.25195355,-0.183470971,-0.152479783,-0.13482372,-0.200742205,-0.112126619,-0.0342875844,-0.139289572,-0.229399955,-0.0324342398,-0.257317976,0.0299401826,-0.161634563,-0.0455848655,-0.036304589,-0.169730527,-0.33232781,-0.392623364
56,0.0328873959,0.412663889,0.261404714,0.31687028,-0.00649876409,0.0951865843,0.150486416,-0.0694373645,0.0197771765,0.0737296095,-0.0681806842,-0.0341338305,-0.334053034,-0.0642699728,0.147882678,-0.0402862752,-0.369870534,-0.19650652,-0.337517365,-0.262818026,-0.501300019,-0.397707272,-0.522429428,-0.143587524,-0.257162628,-0.0568709825,-0.494073,-0.15024682,0.0766024219,-0.307581796,-0.175657181,-0.423563836,-0.447655615
57,0.39200306,0.357891682,0.115932024,0.0696605172,0.141381227,0.14493798,0.00326504313,0.167724449,0.166069746,-0.107961882,-0.171262707,0.173170446,-0.0327225287,-0.0107328597,-0.0131813718,-0.0105960635,-0.0694172719,-0.219779465,-0.0576767123,-0.571493346,-0.591501503,-0.425703326,-0.482251443,-0.219344683,-0.431016736,-0.0740083125,-0.0179751126,-0.308690794,-0.130033648,-0.184424966,-0.161955573,-0.226425322,-0.372148007
58,0.323315861,0.278480833,0.483189713,0.392920491,0.373643148,0.304439225,0.0906231536,0.201647481,-0.164265915,0.160198789,-0.0487758928,-0.0668573139,-0.297635184,-0.378178798,0.0474035443,-0.198239905,-0.440411427,-0.124362489,-0.597680138,-0.44477241,-0.306295369,-0.257055164,-0.467541482,-0.378954865,-0.221725117,-0.334314091,-0.529528489,-0.162896943,-0.0420775518,-0.402840126,-0.264732014,-0.355881804,-0.590751566
59,0.220901271,0.239697295,0.230081485,0.413066372,0.168403427,-0.0514305946,0.0358869146,-0.109168417,0.131191612,0.267353339,-0.0434671273,-0.0967471458,-0.131386536,-0.216231309,0.0210606164,-0.0788133995,-0.394474165,-0.173475455,-0.25446266,-0.35078127,-0.494916876,-0.388503354,-0.325214953,-0.277741328,-0.128174011,-0.153530724,-0.209252816,-0.0608006334,-0.265268759,-0.503496841,-0.366424723,-0.591241436,-0.363930543
60,0.491716406,0.464597572,0.457026481,0.278127709,0.0397053731,0.415155504,0.171005195,0.0952978084,0.0944836777,-0.00297859799,-0.0652107043,0.105604782,-0.0799585632,-0.0677011338,-0.229477237,-0.161767773,-0.137951938,-0.21567561,-0.307051203,-0.500165927,-0.42458597,-0.0110990447,-0.484734133,-0.156890737,-0.550428081,-0.0698391825,-0.167644634,-0.337433702,-0.350629641,-0.471046614,-0.29192261,-0.357515226,-0.428015142
61,0.66349651,0.724284718,0.464787151,0.164843688,0.189526321,0.172507111,0.0788111994,0.111312015,0.203762519,-0.11547321,-0.192333701,-0.235756346,-0.201656852,-0.133254058,-0.179547137,-0.132758319,-0.273735946,-0.233294015,-0.357441462,-0.577549025,-0.447338367,-0.301806703,-0.558432396,-0.582466146,-0.371121709,-0.175737318,-0.209261141,-0.30419983,-0.238383062,-0.271044074,-0.398401883,-0.51574397,-0.321124656
62,0.548511651,0.33006798,0.436654766,0.53649587,-0.190877052,-0.0859071196,-0.0737801275,0.304561754,0.0956031847,0.0490235956,-0.193590363,-0.0877125643,-0.177977164,-0.184907866,-0.356863289,-0.211814973,-0.363569339,-0.42093686,-0.541627915,-0.415168694,-0.577046295,-0.729107411,-0.691980277,-0.266313136,-0.526415453,-0.212293985,-0.498681977,-0.427222003,-0.517824259,-0.276922351,-0.313990182,-0.353276327,-0.453951328
63,0.508273009,0.302185442,0.445871203,0.400010441,0.282454152,0.154728947,0.185254796,-0.0491178102,-0.119044216,-0.132380727,-0.290675329,-0.0439543796,-0.376879083,-0.152379363,-0.289930268,0.0461433047,-0.430813055,-0.39257771,-0.474181267,-0.351300488,-0.548461436,-0.299380801,-0.0954948197,-0.541429059,-0.328829936,-0.567307911,-0.450388873,-0.368983677,-0.451682271,-0.346436864,-0.143179268,-0.335302412,-0.167289376
64,0.559651987,0.267910187,0.337813932,0.151127492,0.187123749,0.0412893334,0.144003964,-0.0777419947,-0.059745892,-0.137563647,-0.0835525989,0.0999322591,-0.181191057,-0.32451132,-0.342878562,-0.268963909,-0.366243714,-0.432664485,-0.656353594,-0.580361791,-0.650011873,-0.422642837,-0.704498499,-0.571104836,-0.23337615,-0.311511771,-0.737060301,-0.0280026621,-0.432298048,-0.365820684,-0.543134315,-0.351192112,-0.732472729
65,0.528049569,0.576860052,0.579069734,0.150252214,0.00827916934,0.226206652,-0.0253177258,0.132228832,-0.0882986021,-0.472597688,-0.234409072,-0.285012598,-0.0501439973,0.0298715594,-0.61638354,-0.651892614,-0.400212505,-0.243699312,-0.659833308,-0.611585531,-0.508620611,-0.457550676,-0.496877338,-0.4022039,-0.462044694,-0.362698634,-0.469751386,-0.56169594,-0.0565852851,-0.172521464,-0.226523439,-0.372570834,-0.546252508
66,0.52719527,0.531635932,0.25836931,0.346440727,0.213425792,0.0189411503,-5.26813902e-05,-0.0100873368,-0.106487736,-0.361277445,-0.0519157236,-0.164877858,-0.322183979,-0.321922462,-0.359616608,-0.524717953,-0.36130639,-0.443401698,-0.632299285,-0.593615911,-0.69019473,-0.855653282,-0.346810947,-0.432153304,-0.685662335,-0.563016644,-0.689276175,-0.285234203,-0.259814456,-0.457832253,-0.287949983,-0.230158369,-0.381054372
67,0.427980467,0.190595877,0.303968368,0.438674735,-0.037977415,0.284145291,-0.22153961,-0.13032073,0.0352316969,-0.306741734,-0.407339967,-0.165816322,-0.415582727,-0.175839417,-0.223173308,-0.399756971,-0.573034725,-0.535569708,-0.588750339,-0.72073476,-0.520174117,-0.763263263,-0.743857065,-0.598744048,-0.653818426,-0.480008947,-0.257510929,-0.612339114,-0.305495967,-0.561208194,-0.680207067,-0.463923422,-0.552042152
68,0.356831681,0.224390349,0.174048968,0.344956408,0.258179164,-0.107231703,-0.353520752,-0.0237692326,-0.291558555,-0.350230034,-0.449951716,-0.321463123,-0.588617496,-0.653734155,-0.551567244,-0.824776592,-0.694715673,-0.757831755,-0.813703967,-0.821570919,-0.539036951,-0.914589964,-0.756796282,-0.757667168,-0.514926918,-0.605506724,-0.789201246,-0.562535292,-0.275728608,-0.456322689,-0.427327254,-0.45931067,-0.616746622
69,0.404774859,0.420148553,0.521552472,0.0726223702,-0.00722841177,-0.114673267,-0.139445696,-0.217988167,-0.322449393,-0.720841121,-0.744836989,-0.686463618,-0.558045328,-0.394642603,-0.751429035,-0.565150446,-0.65085206,-0.758380732,-0.769714093,-0.875605967,-0.760706808,-0.742132884,-0.736400484,-0.730794442,-0.912853626,-0.575981556,-0.714727684,-0.586691305,-0.449963169,-0.41808939,-0.229714429,-0.501802179,-0.708807659
70,0.125026358,0.0475993797,0.0914825292,0.0389330378,-0.0387181736,-0.385023764,-0.350381556,-0.250921894,-0.286962664,-0.593425104,-0.923443585,-0.518660998,-0.814164639,-0.942975166,-0.712710814,-0.70353389,-0.830987419,-1.05855319,-0.883733907,-1.03793454,-0.895832437,-0.726465939,-0.95206998,-0.619939779,-0.657008498,-0.804221603,-0.753184756,-0.690389379,-0.490021624,-0.473783932,-0.320488214,-0.210360067,-0.338009504
71,0.0155557548,0.0892215008,0.0451101179,-0.140666829,-0.2653099,-0.365885047,-0.349683534,-0.300472772,-0.712329591,-0.90118213,-0.664047114,-0.72868727,-0.706545581,-0.755405569,-1.09228537,-0.856066432,-1.1061025,-0.781432155,-1.08598127,-0.964339167,-0.810216326,-0.897002993,-0.962100457,-0.835557198,-0.725700798,-0.745103643,-0.493840983,-0.500740308,-0.744841308,-0.656746395,-0.409011816,-0.331844658,-0.344702346
72,-0.0489455829,0.13277752,-0.128499178,-0.323770357,-0.0385124962,-0.43021905,-0.357877374,-0.631581183,-0.667781221,-0.965456478,-1.19187828,-0.885995443,-1.22059953,-1.25558629,-1.15138192,-0.955293289,-1.08293595,-1.06767547,-1.12052515,-1.35996482,-1.03396862,-0.965175604,-0.972834865,-0.963075278,-0.702109243,-0.765872406,-0.968435814,-0.55652381,-0.561721469,-0.509031196,-0.428873431,-0.309989136,-0.380335177
73,0.0979035093,0.0923802334,-0.0925939646,0.0290160789,-0.106674193,-0.545139873,-0.733654108,-0.882930201,-1.11929504,-1.12117363,-1.02406895,-1.29626452,-0.94706752,-1.2142953,-1.08350589,-1.22045944,-1.26390816,-0.936697594,-1.09008616,-1.2130199,-1.08532619,-1.03258911,-0.867008796,-0.595068871,-0.644967157,-0.750563332,-0.810725917,-0.459741123,-0.602789765,-0.445628836,-0.256105752,-0.197521239,-0.380930014
74,-0.157804067,-0.239435733,-0.385757117,-0.334638395,-0.631552686,-0.699052417,-0.459778308,-0.752733882,-1.2032662,-1.22031832,-1.08323849,-1.37990474,-1.52877294,-1.27333402,-1.20811361,-1.39595737,-1.36407352,-1.20921474,-1.07917229,-1.13314288,-1.2191875,-0.839070156,-0.944379681,-0.885454432,-0.999500791,-0.681895705,-0.465438734,-0.395875283,-0.671063249,-0.302794282,-0.725474132,-0.369326619,-0.548944573
75,-0.0829466196,-0.360678586,-0.265063626,-0.376853021,-0.817483615,-0.801313479,-0.741637894,-1.28755862,-1.10349832,-1.13256995,-1.26644804,-1.33756317,-1.48511382,-1.4151019,-1.5161251,-1.47896721,-1.25469807,-1.41377115,-1.40821625,-1.24338516,-1.41409304,-1.2595538,-1.23783311,-1.18755505,-0.904021463,-0.411093652,-0.809085986,-0.613129649,-0.502612395,-0.558207031,-0.582096898,-0.409723754,-0.208058374
76,-0.236546051,-0.417306985,-0.202570523,-0.576794143,-0.935980002,-0.795156406,-1.05252895,-1.33517208,-1.31746741,-1.40452737,-1.53610922,-1.76101973,-1.60225868,-1.7036118,-1.46152768,-1.48653578,-1.39396904,-1.37071244,-1.29207991,-1.19833689,-1.27462838,-1.09065348,-1.17677752,-0.851159672,-0.965855128,-0.868079119,-0.517478559,-0.476232717,-0.404437172,-0.287934897,-0.392558855,-0.450098702,-0.395741033
77,-0.240073036,-0.702003147,-0.633351849,-0.585476522,-0.847439255,-0.718067824,-1.05851089,-1.12354649,-1.24523492,-1.37992784,-1.81673576,-1.39604819,-1.77031533,-1.86309622,-1.7798791,-1.55443244,-1.54724486,-1.55608555,-1.58474178,-1.2789819,-1.06638726,-1.11909528,-1.12734729,-1.02753678,-1.0466746,-0.770852088,-0.403488026,-0.241746623,-0.625406674,-0.400125604,-0.0823202975,-0.260421056,-0.192876376
78,-0.304661563,-0.447795877,-0.639191461,-0.580365368,-0.791177493,-1.03509071,-1.16785096,-1.35119036,-1.47456868,-1.84011881,-1.71509389,-1.65769876,-2.0020095,-1.8254101,-1.76967744,-1.65355156,-1.76075475,-1.49797424,-1.28062741,-1.30998465,-1.17767909,-1.23677084,-0.99714396,-1.07252876,-0.864156867,-0.604682577,-0.842944503,-0.619425781,-0.682863968,-0.337008065,-0.179313733,0.0797592182,-0.0382543692
79,-0.491695413,-0.591495401,-0.72522386,-1.10014511,-1.27460239,-1.33831205,-1.29155862,-1.54492756,-1.66740991,-1.77502603,-2.10181955,-2.03151313,-1.65269364,-1.87450386,-1.91822875,-1.52554527,-1.8602883,-1.55427076,-1.68288956,-1.05172969,-1.21636402,-1.12225924,-1.06570027,-0.754449334,-0.761919165,-0.727973719,-0.548945696,-0.245716534,-0.316928132,-0.389038102,-0.124901382,-0.0676137925,-0.0974356505
80,-0.888275211,-0.757661594,-1.01808698,-1.13963094,-1.00934672,-1.04813347,-1.33044358,-1.54978476,-1.76833735,-2.04823021,-1.96966272,-2.17603669,-2.0486498,-2.21313619,-2.00650275,-1.75690376,-1.48960158,-1.54182511,-1.36122277,-1.37356068,-1.05681484,-1.12414758,-0.886706342,-0.871895099,-0.719377063,-0.672557665,-0.415911244,-0.437567044,-0.255218546,-0.163691485,-0.0484985005,-0.339260381,0.0556550975
81,-0.70571287,-0.914357056,-0.903413459,-0.741905775,-1.18853004,-1.31916796,-1.48136862,-1.65647876,-1.58384019,-1.74920069,-1.89891513,-2.29400438,-2.094023,-2.19414554,-1.7846198,-1.73851148,-1.34857689,-1.52740971,-1.2525648,-1.38784514,-1.08504905,-0.606293334,-0.894781911,-0.603436153,-0.727403142,-0.647227576,-0.419772899,-0.430411351,-0.225769668,-0.343750916,-0.112305896,-0.0923026348,-0.0694139966
82,-0.886788642,-0.762563513,-1.06174371,-1.25529724,-1.06925641,-1.75923239,-1.78581498,-1.51013832,-1.95011321,-2.0121609,-2.1505059,-1.87850271,-2.05716553,-2.0046584,-1.79210058,-1.7320926,-1.58144265,-1.27998717,-1.30254443,-1.35755254,-1.0382155,-0.918078728,-0.725573827,-0.600707199,-0.702651486,-0.618180069,-0.21988256,-0.447842869,-0.0926844471,-0.0659788621,-0.20086434,-0.0733661281,0.138589206
83,-0.882387311,-1.17362689,-1.0394005,-1.16825579,-1.47827616,-1.71523054,-1.4852108,-1.81531332,-2.03580266,-2.00536988,-2.14694551,-2.01324118,-2.09206072,-1.87500805,-1.60318731,-1.66789337,-1.68249095,-1.38981717,-1.55869046,-1.33982981,-1.1169559,-1.00053785,-0.847183347,-0.751997544,-0.779878838,-0.683324405,-0.156897126,-0.269171341,-0.424921962,-0.106554681,-0.190994032,-0.0452248614,0.0797729237
84,-1.02487444,-1.16228375,-1.2269087,-1.25484704,-1.64865342,-1.36473907,-1.71449477,-1.7103738,-1.84777578,-1.96422336,-2.01849274,-1.78281545,-2.17895356,-2.14960788,-1.70917249,-1.6812852,-1.48305023,-1.16573836,-1.18373684,-0.756151622,-1.01888096,-0.896058488,-0.68310368,-0.443513135,-0.644705412,-0.258078587,-0.542802551,-0.258540241,-0.121193835,-0.00375098511,0.247772527,0.0721707239,0.428876351
85,-0.920536786,-1.11291496,-1.40934587,-1.46727571,-1.36213155,-1.68994159,-1.7704722,-1.72214704,-1.67879826,-2.03921539,-1.80866243,-1.72469459,-1.69108248,-1.70614382,-1.83806086,-1.43860778,-1.32326466,-1.21206633,-0.966082427,-0.958992008,-0.910206399,-0.760467753,-0.423447401,-0.245106936,-0.550648985,-0.420813126,-0.375347167,0.198657728,-0.143523504,0.138270802,0.0348774438,0.248358739,0.202368158
86,-0.996473359,-1.06502355,-1.3260567,-1.07059779,-1.43875844,-1.28302258,-1.63976592,-1.62839211,-1.85168683,-1.55905798,-1.72842592,-1.70894884,-1.60133821,-1.53750674,-1.46470126,-1.40510329,-1.39918665,-1.16318392,-1.0785675,-0.80823622,-0.551351382,-0.605513782,-0.38367022,-0.187909743,-0.253670292,-0.487384293,-0.297570475,-0.242621866,0.0485643733,-0.0355737585,-0.117372342,0.126961977,0.354195969
87,-1.16115416,-1.28679063,-1.35972729,-1.12563461,-1.28386303,-1.4733567,-1.7857729,-1.55808258,-1.82957898,-1.6808262,-1.77478111,-1.74597567,-1.66264089,-1.54217528,-1.46772597,-0.989920229,-1.25290936,-1.1605996,-0.751949424,-0.833562462,-0.711097108,-0.375139337,-0.438211862,-0.221771587,-0.445049137,-0.261722794,-0.0838360846,-0.0366776528,-0.0273743651,0.229687746,0.0431818935,0.257189566,0.226370481
88,-1.05978549,-1.26753487,-1.2671977,-1.52348087,-1.26469322,-1.12778767,-1.41892237,-1.52291233,-1.46141498,-1.58038414,-1.6438215,-1.652634,-1.64363485,-1.39011867,-1.40430265,-1.20464299,-0.7440193,-0.791461311,-0.976972026,-0.575808394,-0.0718911035,-0.116135577,-0.532215265,-0.250121965,-0.0435579734,-0.39397537,-0.427313552,-0.124330952,-0.125106417,0.193687597,0.256899047,0.0478761042,0.234872819
89,-0.997541981,-1.27853326,-1.42546788,-1.25028726,-1.33197509,-1.44462623,-1.57584635,-1.35042518,-1.33738518,-1.41647725,-1.47595935,-1.37817225,-1.26185867,-1.04817902,-1.02739924,-1.14648409,-1.01753818,-1.03962229,-0.887260918,-0.409293233,-0.534742976,-0.274214093,-0.170474663,-0.172705457,-0.055985752,-0.142076015,0.0797124424,-0.0880703635,-0.0992793541,0.102809168,0.162013843,-0.00115445422,0.391750103
90,-1.17345908,-0.883809907,-1.04464903,-1.36764064,-1.49408155,-0.870501391,-1.04480411,-1.50731877,-1.34886386,-1.4739727,-1.42941349,-1.28464289,-1.42280823,-1.15243075,-0.843148905,-1.21086589,-0.694004871,-0.773956883,-0.601055939,-0.301073555,-0.303060867,-0.0526958393,-0.296825364,-0.0244338409,0.0370569955,-0.226147895,0.208728692,-0.289010383,-0.127758058,-0.00853382975,0.184225909,0.127544189,0.0975922274
91,-0.851956249,-1.22273754,-1.03080519,-1.14517722,-1.11763878,-1.10997828,-1.18424793,-1.18031687,-1.20575794,-1.2503351,-1.18835581,-1.14071161,-1.35530706,-1.06574547,-0.729787908,-0.627069771,-0.558612977,-0.604875544,-0.713433958,-0.311509209,-0.123683563,-0.0725846258,-0.113563695,0.0945280327,-0.00492218657,0.160506987,0.127130641,0.033052048,0.147191505,0.343353018,0.197504591,-0.00860547991,0.430523663
92,-0.887908159,-1.19091412,-0.833722743,-0.966740323,-1.17680225,-1.07604571,-1.13322428,-1.07222272,-1.1235186,-1.02129943,-0.704504835,-0.829181641,-0.963634213,-1.15399158,-0.884572811,-0.642711237,-0.627056339,-0.582725414,-0.541851881,-0.317822955,-0.332956785,-0.00365196393,-0.0566347015,-0.020622714,-0.0403966727,-0.0254521648,0.169169788,0.045969129,0.106739403,0.202444719,0.10259162,0.274919929,0.398803794
93,-0.774381693,-1.08354335,-1.00043349,-0.908354178,-1.39846072,-1.04049735,-0.779471445,-0.984870519,-0.918446944,-0.804844189,-1.07303702,-0.785741771,-0.584669225,-0.756230799,-0.513591089,-0.754836804,-0.660503748,-0.338645786,-0.265582234,-0.309705916,-0.213026906,-0.00624698735,0.0796238254,0.0338720122,0.142501169,-0.15257885,0.0238227094,-0.0420489079,0.139231497,-0.0461054374,0.0732219908,0.0417437574,0.199176869
94,-1.01269595,-0.973249763,-0.994548095,-0.670514194,-1.06722266,-0.885375531,-0.97348014,-0.94037275,-0.756406045,-1.07337679,-0.636077732,-0.769367448,-0.556370088,-0.696652867,-0.714307738,-0.367752614,-0.373214298,-0.463861847,-0.260440716,-0.49912441,0.0920779197,-0.327871354,-0.0102086834,-0.0566627381,0.191693159,0.141288703,0.238662803,0.227924331,0.223533997,0.163555632,0.29685715,0.359275948,0.315125819
95,-0.795884535,-0.900615997,-0.683004576,-0.887397017,-0.870438889,-0.813344367,-0.85139058,-0.808910933,-0.765159369,-0.696189821,-0.769721587,-0.771922458,-0.564678914,-0.524102315,-0.613718246,-0.691613795,-0.319827302,-0.355229057,-0.0366847488,-0.51096488,-0.334155406,0.0438632329,0.0768651824,-0.110157295,-0.0967946764,0.0449801841,0.342849358,0.192781362,0.0641900882,0.129828198,0.534428732,0.523327489,0.271869533
96,-0.855583524,-0.654329191,-0.731280424,-0.878281755,-0.919510589,-0.702492965,-0.848478991,-0.60816832,-0.755169896,-0.437359475,-0.636359562,-0.773172748,-0.377162001,-0.594340445,-0.554157604,-0.286951947,-0.140470165,-0.354400784,-0.413684354,-0.0368630735,-0.0689314529,-0.00161078624,0.031559352,-0.033627364,0.0822681605,0.194854327,-0.046396448,-0.00483909643,0.10284604,-0.0670991653,0.111806243,0.3176547,0.382294073
97,-0.753783274,-0.847358027,-0.87384142,-0.85785051,-0.573440479,-0.708439416,-0.492444337,-0.499079569,-0.68174198,-0.434916467,-0.34129707,-0.512137981,-0.548980931,-0.438727275,-0.483563897,-0.475190041,-0.441634662,-0.30128306,-0.294469795,-0.26687291,0.0974966704,0.0232983336,-0.0694663671,0.0493799568,0.133636073,0.0538269884,0.0034925574,-0.04289324,0.180546155,0.0637472067,0.239208577,0.32943493,0.256112324
98,-0.771872437,-0.650546758,-0.800207216,-0.711312476,-0.636031286,-0.792369959,-0.7102259,-0.566527622,-0.42290439,-0.429473477,-0.387798768,-0.179789081,-0.370291958,-0.443062224,-0.268486717,-0.665351291,-0.385767782,-0.278361188,-0.264179689,-0.0947102138,-0.106345634,0.0538099779,0.0570695708,-0.0960522845,0.115137511,0.0291677856,0.0687958764,0.347252891,0.0164222945,0.00914700393,0.0422642879,0.406410961,0.151921315
99,-0.46753971,-0.597253734,-0.603430868,-0.489370001,-0.819717337,-0.285060521,-0.343124329,-0.609853752,-0.425930671,-0.344664674,-0.259254033,-0.386402431,-0.134349683,-0.236355915,-0.371157731,-0.337391659,-0.610489444,-0.0237911376,-0.126116011,-0.322851623,-0.18482816,-0.154760747,-0.304709773,0.152205593,0.0675001559,0.139767352,0.145261597,0.0397641505,-0.0863258424,0.0606297575,0.10689503,0.450242366,0.251136119
100,-0.851581707,-0.923846456,-0.50704036,-0.569589577,-0.520485118,-0.693902842,-0.42764976,-0.593303893,-0.375472099,-0.334826103,-0.356535489,-0.38358686,-0.160013285,-0.47606702,-0.423823526,-0.383604502,-0.421369795,-0.362347469,-0.283764878,0.0568292314,-0.297594154,-0.171026224,-0.122085067,0.336644543,-0.271853221,-0.102316622,0.00747052946,0.0965086369,-0.0584715861,-0.131861244,0.122992725,0.0943352826,0.18296389
101,-0.439830358,-0.557096422,-0.630084997,-0.397778445,-0.68207774,-0.224616976,-0.496268422,-0.458960631,-0.435596829,-0.458815995,-0.262162611,-0.197153535,-0.509373045,-0.429257699,-0.394618884,-0.321504634,-0.481181312,-0.278719506,-0.263985395,-0.383883411,-0.25756473,-0.10461355,-0.2081006,-0.0725937434,-0.0887233834,0.206151721,-0.00943903857,-0.0455900141,0.0238714862,0.202102036,0.136460701,0.584429298,0.203184959
102,-0.446784006,-0.589478301,-0.388999473,-0.466774204,-0.438164412,-0.393213949,-0.285792228,-0.27198961,-0.173045975,-0.354477234,-0.270299396,-0.341409057,-0.398466055,-0.306395578,-0.497425058,-0.353747907,-0.217471508,-0.437072538,-0.0286283955,-0.232269485,-0.176340573,-0.0340287758,0.130400385,-0.0986646895,0.0781730475,-0.00545073398,0.197025289,0.234234367,-0.180804939,0.0368769288,0.0429533484,-0.0372681278,0.232996429
103,-0.446843554,-0.362898406,-0.403761514,-0.346028994,-0.31834214,-0.488199227,-0.419880756,-0.187906053,-0.312819575,-0.504812362,-0.132988293,-0.0183847201,-0.271348443,-0.401339573,-0.464946348,-0.293482042,-0.426498692,-0.441606801,-0.0780375776,-0.239827512,-0.179131288,-0.0427248797,0.0508373131,-0.0757305733,-0.166462047,0.0376721327,-0.280722961,0.187672921,-0.0486832355,0.10302184,-0.00230560023,0.0864082312,0.315784032
104,-0.0431452554,-0.0950896667,-0.310047134,-0.482721699,-0.342567244,-0.400598723,-0.223626122,-0.578864786,-0.370239239,-0.232576864,-0.0679381403,-0.210906851,-0.39660524,-0.184327056,-0.762229294,-0.205810594,-0.181191701,-0.239811597,-0.369703958,-0.408768591,-0.494545021,-0.0289385763,-0.156172464,-0.368885998,0.00985027087,-0.0399979784,-0.068692102,-0.164361326,-0.024486104,0.267801423,0.180081876,-0.138494606,0.181951006
105,-0.317606173,-0.464541789,-0.554454388,-0.621528443,-0.229274391,-0.400893496,-0.190656485,-0.414437207,-0.17805084,-0.128694377,-0.240789918,-0.581399303,-0.198932593,-0.063982441,-0.571491776,-0.570301972,-0.392258825,-0.553573305,-0.345318885,-0.479152716,-0.413528709,-0.422621498,-0.0579387125,-0.232961524,0.0210823616,0.0450637326,0.124418155,-0.181304636,-0.130729336,0.0732832059,-0.0164865295,0.0125105362,0.110256669
106,0.0286560367,-0.359365619,-0.233542731,-0.291452253,-0.469593833,-0.161516716,0.0548283834,-0.169424215,-0.112244088,0.138547134,-0.0209380089,-0.15013135,-0.190025969,-0.337733856,-0.21389519,-0.360752258,-0.304714077,-0.292444492,-0.225594829,-0.289420527,-0.31012734,-0.243202801,-0.439147344,-0.161918386,-0.243840718,-0.14182587,-0.149604623,-0.158350581,-0.0256724738,0.183120211,0.0278773374,0.0248081474,-0.180935047
107,-0.0161760606,-0.461600608,-0.185111371,-0.205618541,-0.310642583,0.180977026,-0.125098629,-0.249277699,0.201184501,-0.39380231,-0.348066031,-0.1598758,-0.310243656,-0.348718418,-0.215732498,-0.417724225,-0.38666959,-0.339165089,-0.555041941,-0.384842198,-0.362870341,-0.207275311,-0.295558094,-0.0517518078,-0.0736697264,-0.0605866572,-0.15379588,-0.260336692,-0.00558906319,-0.0883118902,-0.188306327,-0.148852721,-0.162919049
108,-0.246634148,0.0928166184,-0.103810583,-0.198271556,-0.129467445,-0.0654176919,-0.0134826974,-0.447524997,-0.391136379,-0.309509911,-0.401645273,-0.355705012,-0.106885566,-0.41190367,-0.256814322,-0.47526674,-0.750028366,-0.630678665,-0.543184876,-0.353228407,-0.181280389,-0.31078206,-0.0707728619,-0.296794526,-0.0789558622,-0.0389541292,-0.228770055,-0.107731943,-0.2057302,-0.191378707,-0.199462493,0.0395204318,-0.149224964
109,-0.185493204,-0.0578707072,-0.175741546,-0.206078108,0.0521922666,-0.220063574,-0.136839231,-0.0847010201,-0.203574124,0.236409773,-0.379574728,-0.0791226732,-0.251911671,-0.301923715,-0.453198549,-0.637500431,-0.447462055,-0.374894052,-0.485959746,-0.26217001,-0.471086451,-0.25513291,-0.515562422,-0.393183568,-0.0371110131,-0.163124695,0.0180544832,-0.111376355,-0.0503831111,-0.268158977,-0.0903296155,0.129642265,0.00565925061
110,0.0586839358,-0.346280462,-0.390305119,-0.0755581564,-0.142044565,-0.0793378433,-0.076786178,-0.121467629,-0.015754723,-0.21822713,-0.0010304716,-0.354891762,-0.348295352,-0.113506363,-0.267380369,-0.240637007,-0.445688825,-0.573386389,-0.490338016,-0.225857547,-0.349595194,-0.320571853,-0.512584918,-0.187016509,0.0387091572,-0.206509,-0.036882827,0.103645999,-0.0849811621,-0.0158296692,-0.162246211,-0.278488452,-0.180368887
111,0.375777457,-0.217471052,-0.0388137983,0.0102395103,-0.0261292473,-0.154048357,0.259717827,-0.00842958461,-0.280146785,0.0333520448,-0.139122825,0.0744180816,-0.239481121,-0.211699554,-0.433692672,-0.324744886,-0.393441307,-0.66107259,-0.579195173,-0.561712659,-0.335886004,-0.352666263,-0.402490254,-0.540094782,-0.18591894,0.00390577111,-0.131235777,-0.219661364,-0.339585517,-0.194965735,-0.12519393,-0.311965187,0.0491977939
112,-0.0177992296,0.0459782753,0.130106532,-0.114996356,-0.130203315,-0.0761271107,0.115491865,-0.309380646,-0.0491342215,-0.214015353,-0.299364167,-0.140589763,-0.333109208,-0.185843069,-0.438421569,-0.333783827,-0.416539619,-0.689769779,-0.591939325,-0.536019898,-0.54695365,-0.602395019,-0.460805606,-0.253217653,-0.0341286536,-0.118436606,-0.156381356,-0.0132417683,-0.259396454,-0.170839334,-0.171700197,-0.103436945,-0.215251975
113,0.165451722,-0.115883873,-0.0023455881,-0.118915127,0.15286378,-0.245270897,-0.225622641,-0.00425229605,-0.0941258068,-0.109753417,-0.00730737596,-0.147232124,-0.271429758,-0.231211651,-0.530664897,-0.456701498,-0.549040874,-0.461753972,-0.380887133,-0.611232617,-0.490483948,-0.096625312,-0.136025569,-0.318948084,-0.126295372,-0.339095233,0.200974305,-0.279955245,-0.293974871,-0.165128594,-0.101447187,-0.0967719155,0.237516112
114,0.124869248,0.255252609,-0.0964837971,0.0669434085,-0.0358571892,0.0113810663,0.00352838804,-0.0752393178,-0.184757836,-0.0548296517,-0.41891595,-0.0514054918,-0.136990282,-0.226318873,-0.194183803,-0.29948353,-0.469220941,-0.47841726,-0.582900652,-0.562594143,-0.44529321,-0.337731299,-0.453562926,-0.185920693,-0.478097452,-0.382741156,-0.273363345,-0.0379585127,-0.148691536,-0.0330845534,-0.233555474,-0.0764530026,-0.175921714
115,0.0527445536,0.262154249,0.0397070829,0.0108743033,0.0885579409,-0.0884346688,0.0927416159,0.00507201447,-0.06289654,-0.00608280356,-0.0233778362,-0.0884733918,-0.295152412,-0.0778698799,-0.0656895597,-0.468588582,-0.130576968,-0.458848009,-0.354507623,-0.410851633,-0.196894642,-0.242090921,-0.122445745,-0.241030794,-0.356836172,-0.160200112,-0.285763644,0.00426082727,-0.0186814647,-0.162188141,-0.0546580435,-0.320633609,-0.463616485
116,0.123099527,0.510766918,0.207806147,0.192485178,0.146920115,0.108434701,0.0316279605,-0.00437603851,0.0941360577,-0.235432458,-0.0480883596,-0.0832153279,0.0615609157,-0.1842182,-0.231865284,-0.168302437,-0.286130998,-0.319663299,-0.250162309,-0.572634553,-0.640761458,-0.450123141,-0.23622709,-0.346776477,-0.343370415,-0.350332936,-0.136505503,-0.0454275096,-0.303418835,-0.0869119072,-0.193675255,-0.179850378,-0.0353899254
117,0.283683478,0.217104899,0.243787491,0.361336761,0.163514724,-0.118872126,0.261548503,0.368727452,-0.0553198648,0.0613744634,-0.0795327126,0.331872432,-0.178188277,0.092011432,-0.292163371,-0.304340414,-0.390840465,-0.244864743,-0.446840406,-0.710476354,-0.564333075,-0.216283042,-0.601995689,-0.349098013,-0.397306144,0.129224964,-0.38292174,-0.101682345,-0.122673884,-0.16298489,-0.419849341,-0.489476905,-0.287498668
118,0.389487163,0.569355955,0.390037949,0.138610045,-0.0242493398,0.196569108,-0.187081153,0.0367791737,0.143064267,0.067809168,0.216949851,-0.106945662,-0.0841122371,-0.200182089,-0.0276410812,-0.12473414,-0.301350225,-0.254312141,-0.55710216,-0.601951752,-0.228555466,-0.209005489,-0.408588843,-0.334506404,-0.0558893227,0.055749982,-0.0950620958,-0.0708487988,0.00955252396,-0.0822457856,-0.353025009,-0.16502496,-0.455271703
119,0.361039251,0.0993801012,0.278127033,0.226331726,0.178020428,0.0276376783,-0.208808249,0.0859852155,-0.201613228,0.0933087803,0.113477357,0.154438822,0.0462571838,-0.00371124513,0.0474546087,0.14832657,-0.307999008,-0.398816209,-0.440783405,-0.358190585,-0.172743841,-0.366292059,-0.420318811,-0.0927869858,-0.275718366,-0.255006835,0.0336455414,-0.100094658,-0.182162875,-0.207858682,-0.138729271,-0.0575007835,-0.545240834
120,0.293150469,0.24358757,0.399825291,0.281842228,0.235586057,0.319236165,-0.0281078575,0.0240561317,0.208700766,0.0948377729,0.160928312,-0.0594588832,-0.381334189,0.0424510158,-0.114986163,-0.342968527,-0.477208378,-0.326421979,-0.158862537,-0.44753734,-0.301660028,-0.467543234,-0.414591248,-0.291765171,-0.264055237,-0.00796072834,-0.238789977,-0.0489871545,-0.175034573,-0.330638293,-0.195265355,-0.22534704,-0.325539015
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.354652527,-0.337800851,-0.237936962,-0.657408024,-0.234076174,-0.267342051,0.040883939,-0.221038837,-0.204197068,-0.198691971,-0.106175604,-0.191712065,-0.557878185,-0.342463656,-0.145511261,-0.111449123,-0.172577559,-0.171822407,-0.20814172,-0.0164003633,-0.0244370436,0.198116309,-0.315738042,0.027211027,0.25781542,0.396323336,0.0763866308,0.0330120612,0.215743519,0.0373572062,0.311080538,0.525268748,0.021946065
1,-0.182295744,-0.409814258,-0.594157433,-0.415217452,-0.369120754,-0.201807727,-0.136516889,-0.22613044,0.0111641604,-0.117461597,-0.0932028331,0.00766938087,-0.210428419,-0.375186643,-0.047248821,-0.322824841,-0.448148451,-0.207339142,-0.204124493,-0.0228001436,-0.269518255,-0.0270036563,0.132611505,0.241764938,0.0651781526,0.206919348,0.21328115,0.184162858,0.089267163,0.195591931,0.0404328503,0.0774110062,0.41554002
2,-0.348496808,-0.612971524,-0.620014123,-0.495358259,-0.210795445,-0.215458654,-0.230887789,-0.641631477,-0.201086659,-0.214759544,-0.0970134653,-0.0669012841,-0.073961727,-0.319223997,-0.283923026,-0.441713952,-0.101882621,-0.378207716,-0.170300038,-0.0765681571,-0.270779177,0.00542601961,0.0716192726,-0.00760698809,-0.0530383427,0.314485202,-0.0436441268,0.220071074,0.203699574,0.348296419,0.317368782,-0.0324649136,0.264518706
3,-0.0796860442,-0.398310954,-0.315077397,-0.32876971,-0.440592011,-0.575018014,-0.37581067,-0.213232362,-0.196171312,-0.0233216649,0.04111427,-0.192440516,-0.416800687,-0.258574592,-0.484725523,-0.477758798,-0.182859162,-0.140839102,-0.231170728,0.00517966668,-0.170604105,-0.15298251,0.0543214206,0.112789513,0.277720028,0.289135347,0.144313499,0.15508394,0.00382333326,-0.147012324,0.168691335,0.0701853262,0.0631393452
4,-0.434069793,-0.601141336,-0.387999532,-0.639484708,-0.583581776,-0.335827822,-0.214564284,-0.122816563,-0.280983747,-0.000660961381,-0.349808049,-0.133452443,-0.362208491,0.00677278254,-0.32233445,-0.356077992,-0.245350241,-0.177479594,-0.376164981,-0.275025582,-0.153175931,-0.0578755356,-0.300184591,0.150180662,0.200988207,-0.119589131,-0.182798227,0.26029725,0.531724703,-0.123075622,0.324005698,0.119861743,0.27200238
5,-0.16022813,-0.230697496,-0.396889927,-0.0412571339,-0.164555276,-0.419741788,-0.223306749,-0.0388809404,-0.414637314,0.0873314775,-0.409570521,-0.415585013,-0.471040739,-0.0771381774,-0.188390729,-0.51689693,-0.456438862,0.0831273846,-0.335111619,-0.0796947448,-0.0212338759,-0.240348367,-0.293584055,-0.0587713299,-0.0249062118,-0.0831158298,0.0290909727,-0.0408271473,0.0427187771,-0.0339131962,0.18170279,0.0748273211,0.211022395
6,-0.329790055,-0.306886966,-0.285490096,-0.420361814,-0.3019574,-0.345986326,-0.161273289,-0.0882527397,-0.293230405,0.0301136381,0.0401989883,-0.139434852,-0.275143977,-0.328228486,-0.289204197,-0.592944047,-0.0792798874,-0.490295834,-0.295037258,-0.464630217,-0.328081685,-0.196657788,-0.243176153,-0.0349263816,0.146883707,-0.0660698431,-0.16146255,-0.053341761,0.116420516,0.0365641977,-0.0414411072,0.206308348,0.185742711
7,-0.0553957153,-0.471764042,-0.377711646,-0.334646919,-0.564932564,-0.413998078,-0.145528365,-0.365223208,-0.34134994,-0.0994663305,-0.403638998,-0.312460471,-0.229867797,-0.299815551,-0.483306014,-0.360002725,-0.327068793,-0.218975357,-0.360475837,-0.219333917,-0.00567225805,-0.126824332,-0.35308692,-0.219562208,-0.0599189649,-0.18482348,-0.0122164134,0.15526728,0.0995343195,-0.0970398259,0.0208242728,0.0576932228,0.434978301
8,-0.250626771,-0.197337976,-0.217514404,-0.548926058,-0.310154194,-0.153264922,-0.252203656,-0.0087788836,-0.0941435497,-0.0201809547,-0.21544184,-0.0162913857,-0.16735362,-0.273661646,-0.489412293,-0.592402212,-0.674316952,-0.587263657,-0.425309641,-0.574025496,-0.57912023,-0.380817171,-0.536274212,-0.210084915,-0.0345129409,-0.290486081,-0.100135339,-0.0476514673,-0.16550733,-0.199141056,-0.0538743881,0.0877454994,0.16801454
9,-0.37977651,-0.24549863,-0.119073696,-0.281014927,-0.276706048,-0.251122081,-0.242325124,-0.30476578,0.00137585274,-0.137893626,-0.378605694,-0.168151228,-0.17349304,-0.396143935,-0.361975914,-0.305581827,-0.547833285,-0.34215397,-0.743044282,-0.262556972,-0.470238351,-0.266648152,-0.238058775,-0.160293587,0.0130579662,-0.008209408,-0.144083293,-0.196229604,-0.195871202,-0.0928545722,0.16059468,0.156371133,0.264611957
10,-0.0529521321,-0.0866724672,-0.153300243,-0.261535389,-0.44309926,-0.431356182,-0.336601533,-0.0322178611,0.117119904,-0.436229234,-0.2952698,-0.278584215,-0.243705136,-0.223234798,-0.295902287,-0.45246113,-0.526047707,-0.593690603,-0.407465005,-0.44059286,-0.483719474,-0.591598473,-0.43882569,0.0187676265,-0.292332607,0.0117181964,0.141167761,-0.115334925,0.0413489985,-0.0164531559,-0.235932327,-0.118629256,0.120087858
11,0.070348074,-0.202751412,-0.104365683,0.171890065,0.0629194345,-0.0470222905,-0.200746304,0.131635499,-0.184923041,-0.0590337326,-0.235828112,-0.161506246,-0.294097123,-0.310410509,-0.547866758,-0.292860946,-0.426290109,-0.565749087,-0.265124344,-0.322966634,-0.605179159,-0.345616518,-0.358884848,-0.137721151,-0.0172563384,-0.00247167019,-0.25167922,-0.173101527,-0.185051082,-0.0190229898,-0.19197528,-0.168857269,0.0617904894
12,-0.0995045409,-0.09561868,-0.120460097,-0.184168314,-0.195558043,-0.148482712,-0.00633049889,-0.157613975,-0.047951772,0.0868475498,-0.0573004819,-0.207434113,-0.40129133,-0.431990374,-0.0609528309,-0.51707702,-0.400613999,-0.622657606,-0.499565094,-0.392718365,-0.291663461,-0.344170699,-0.29987708,-0.453885482,-0.0892362819,-0.199213413,0.0261362155,-0.115844227,-0.176864015,0.176519526,-0.220753605,-0.0931477866,-0.0241265218
13,0.148027129,-0.0259301361,-0.0845220481,-0.136171935,-0.0269157531,-0.120576112,0.0839878899,0.0184534912,-0.0609960686,-0.1366685,-0.0898530045,-0.0157215923,-0.182585357,-0.359431896,-0.205338033,-0.269337157,-0.362320252,-0.261787765,-0.186032054,-0.244235321,-0.564875607,-0.401141643,-0.239003858,-0.272283647,-0.155455423,-0.255828105,-0.187933334,-0.0605143625,0.0906301921,-0.287980803,0.0940580076,-0.075946004,-0.135137098
14,-0.0798280125,0.0520288282,0.0331702258,-0.109602959,0.0954503593,-0.0145561725,-0.189464562,-0.116102583,0.104560922,-0.0252085538,-0.0846796539,-0.447216312,-0.171305997,0.0767204514,-0.411582031,-0.470071237,-0.529113443,-0.517052773,-0.54903045,-0.392232561,-0.296706359,-0.27619305,-0.285431435,-0.217707762,-0.124014914,-0.109725769,-0.0230545644,-0.0862603302,-0.218144885,0.172182011,-0.18229275,-0.0452513751,-0.182722187
15,0.212069535,0.251937603,0.0816959909,0.225513013,-0.301154663,0.0946900812,0.134923517,-0.235827764,-0.206594841,-0.344071964,-0.0480380755,-0.1885251,-0.150664731,-0.256575681,-0.267694216,-0.262613037,-0.484924888,-0.275455422,-0.437038467,-0.544980378,-0.385999039,-0.347884287,-0.332565742,-0.417384102,-0.235657467,-0.00241856114,-0.286735952,-0.12922217,-0.250181804,-0.247273619,-0.174476841,0.176936019,-0.137545868
16,0.186210796,0.152494858,0.0461758793,-0.172845778,0.172548199,-0.030107308,0.118255335,-0.245541046,-0.186985998,-0.181633531,0.0359031326,-0.183575152,-0.420230239,-0.466055834,-0.292224417,-0.244542313,-0.341945084,-0.527009897,-0.336782522,-0.351674014,-0.377648978,-0.14021314,-0.062858499,-0.374666656,-0.292366054,-0.315684945,-0.220381499,0.0102922531,-0.330672181,-0.273318099,-0.304334489,0.0673673283,-0.397945828
17,0.324406633,0.307694715,0.250611236,-0.106070118,0.0099199252,0.159348311,-0.0230185139,-0.114349823,-0.0880677858,-0.210402642,0.104999933,-0.16032479,-0.0696210918,-0.210541233,-0.401791454,-0.100099811,-0.542271743,-0.342965303,-0.37229342,-0.423039328,-0.474831683,-0.185533789,-0.189589703,-0.464025043,-0.0369980654,-0.137244727,-0.0302380771,0.0276413518,-0.106677691,-0.18373323,-0.158167187,0.000462603974,-0.272041739
18,0.279284373,-0.0667725086,0.109484993,0.178940701,0.0862331407,0.0450741935,-0.210203195,0.131171855,-0.0605516313,0.024034725,0.197727638,0.231261297,-0.252374831,-0.191899024,-0.0550364056,-0.0688425859,-0.339812378,-0.574213169,-0.457958081,-0.505057032,-0.466448729,-0.656433536,-0.437894062,-0.288148459,-0.284824452,-0.162865675,-0.333668253,0.0502887159,-0.537836649,-0.152816781,-0.0517239739,-0.275766335,-0.290469999
19,0.352679574,0.36658836,0.077721374,0.0396766006,0.254745609,-0.0876439194,-0.0487451293,-0.173752048,-0.220232269,-0.0336699019,0.0850396683,-0.156226025,-0.00531516909,-0.132516805,-0.218800009,-0.34487747,-0.435329116,-0.432707505,-0.226326857,-0.336992902,-0.240564998,-0.0956867662,-0.496595389,-0.195237864,-0.304596865,-0.109691235,-0.119778818,-0.216345681,-0.152826475,-0.425217842,-0.192910805,-0.333132252,-0.101769474
20,0.0587494733,0.199953446,-0.001352653,0.284854222,0.250093195,0.153693112,-0.252609501,-0.00993110284,0.0383736223,0.151005081,-0.214393713,0.0409883834,-0.387954286,-0.127455914,0.00782083217,-0.231943972,-0.256799343,-0.459052786,-0.205823981,-0.385194409,-0.487372679,-0.484191556,-0.309280744,-0.200957354,-0.47191051,-0.218609058,-0.146301075,-0.158392958,-0.190061524,-0.294015767,-0.271773255,-0.151803858,-0.297522257
21,0.0961130311,0.256234377,0.281914179,0.118891168,0.211362997,-0.106260884,-0.20228273,0.0237046221,0.0701902753,-0.0879295056,0.0314969203,-0.117351309,-0.0387340367,-0.152255878,-0.297097632,-0.137760819,-0.346956258,-0.364216483,-0.435171416,-0.276933387,-0.268159451,-0.294757652,-0.430115806,-0.133918689,-0.370988762,-0.135371009,-0.0954676001,-0.208330351,-0.07829774,-0.241370673,-0.245959893,-0.556691221,-0.196797275
22,-0.116154223,0.359210087,0.229074855,-0.0208856884,0.128906243,-0.0224216082,0.14006375,-0.192030955,-0.019683521,-0.149180143,-0.160900061,-0.049186267,-0.0698703271,-0.0649543964,-0.188267078,-0.206442217,-0.235700208,0.0153914712,-0.367403944,-0.514803327,-0.497819944,-0.337005761,-0.347204745,-0.137336297,-0.170055886,-0.511530055,-0.217876384,-0.0616399732,-0.166729665,-0.449250787,-0.113995523,-0.411139806,-0.344711572
23,0.149297738,0.151866218,-0.0696394236,0.1554381,-0.0637347146,0.133929792,-0.030966081,0.0582213062,-0.326709465,-0.2443841,0.0645114393,0.151787899,-0.033979571,-0.0856515523,-0.25219024,-0.13408339,-0.285628687,-0.12226792,-0.339379938,-0.496906832,-0.332778054,-0.336350893,-0.320969218,-0.382606112,-0.276887442,0.0353266677,0.10389625,-0.262909004,-0.157120164,-0.139470542,-0.329817747,-0.256365644,-0.351452
24,0.140599184,0.416358223,0.227672806,-0.0745904122,0.118822777,0.0440432095,0.0258247247,-0.153306569,0.0319063358,0.0225662863,-0.201615129,-0.0134806192,-0.0542197409,-0.123714206,-0.20206966,-0.250447709,-0.156441309,-0.292419901,-0.303185548,-0.468568012,-0.263444132,-0.288178505,-0.291370456,-0.191881107,-0.22064903,-0.247321368,-0.314948149,-0.327644576,-0.230454081,-0.176821763,0.112075576,-0.36537654,-0.275520837
25,0.389517816,0.167331048,-0.154710064,-0.0193260891,-0.0388899617,-0.401019438,-0.129660989,-0.13840503,0.0697015625,-0.149433083,-0.0538245793,0.0713655747,-0.19795736,-0.350934686,-0.195385004,-0.264803864,-0.208295859,-0.163552008,-0.129668496,0.0219594023,-0.169408832,-0.313324111,-0.393218529,0.01599487,-0.040434895,-0.221530692,0.156551147,-0.148768243,-0.455104959,-0.267623768,-0.356547409,-0.222540258,-0.394653463
26,0.229954466,0.0562202045,0.344065459,0.26667632,-0.105959996,-0.271541306,-0.196763821,-0.306026965,-0.0902012401,-0.0736281319,-0.159665319,0.0335283859,-0.208703505,-0.0996268526,0.0240521358,0.112594442,-0.182347796,-0.0727773156,-0.142318173,-0.220304457,-0.209606035,-0.293411378,-0.0789374136,-0.206412402,-0.173478133,-0.284742195,-0.0346487288,-0.0139138514,-0.182289452,-0.495899223,-0.125399884,-0.302972458,-0.167167829
27,0.214464937,-0.161624219,-0.0357691212,-0.0538082431,0.0800530536,-0.0698751816,-0.307932531,-0.262808983,-0.161948417,-0.26420397,-0.0814520473,-0.256370199,-0.196522819,-0.17026256,-0.223178572,-0.0521583335,-0.252016083,-0.103188659,-0.171822156,-0.0734092295,-0.169476866,-0.060550289,0.0786270914,-0.390422137,-0.138473171,-0.297878332,0.0254219576,-0.244434785,-0.233749679,-0.219865127,-0.241900146,-0.484575631,-0.384109108
28,0.110409738,0.227025439,-0.00157561333,-0.177847917,0.0657035248,-0.369455799,-0.224176078,-0.446137326,-0.354403573,-0.592410937,-0.382325721,-0.237585323,0.19495748,-0.112027117,-0.241255176,-0.172471211,-0.0929611888,0.0259585551,0.105760407,-0.0476036629,-0.304929962,-0.0877769797,-0.115456143,-0.147946675,-0.0133199696,-0.185200925,-0.112304814,-0.223976202,0.00870295559,-0.13389522,-0.050785584,-0.203873441,-0.207370658
29,-0.16375005,-0.194022979,-0.360286701,-0.243701337,-0.343884572,-0.458826779,-0.37291272,-0.547591772,-0.163211312,-0.416574219,-0.385151929,-0.274966196,-0.439500541,-0.204465767,-0.127491464,0.0821971009,-0.0140466106,-0.168884137,-0.331993953,0.00727685974,-0.233844946,-0.0865370426,-0.145889962,-0.0519891109,-0.186621198,0.00786200278,-0.156061641,-0.224478516,-0.12224681,-0.315831044,-0.208083901,-0.104692689,-0.598794406
30,-0.198982795,-0.324475127,-0.129911327,-0.510052907,-0.304677017,-0.448125566,-0.671766169,-0.400716942,-0.380951653,-0.461422532,-0.567889656,-0.433178855,-0.273512765,-0.114786165,0.0172929953,-0.0103471317,-0.140697734,-0.0255110743,-0.239636887,-0.107598495,-0.0222042699,-0.0230569867,0.110678636,-0.286659283,-0.106088795,-0.28518428,0.0020069339,0.0302845081,0.0764692948,-0.154361354,-0.385472324,-0.343123229,-0.111469835
31,0.0538288225,-0.113325885,-0.504943528,-0.472783162,-0.439546225,-0.811256171,-0.781330841,-0.816816973,-0.695115818,-0.653829987,-0.770488994,-0.545759344,-0.418131279,-0.284403192,-0.00825572792,-0.0228530847,-0.0143763131,-0.0689845887,-0.157998965,0.118944,0.0386073711,0.138307516,0.0255783447,-0.105051547,-0.2125032,-0.173551557,-0.118874986,-0.0950653283,-0.28832653,-0.13971044,-0.292451619,-0.307757764,-0.568845004
32,-0.5827887,-0.717211309,-0.526486022,-0.754746662,-0.539157063,-0.86931453,-0.865493732,-0.991290214,-0.94517512,-0.943880558,-0.906022959,-0.650728556,-0.502990869,-0.283715859,-0.520761854,-0.224563928,-0.185865758,-0.0297527771,-0.0479082826,0.0617603265,0.00103699097,0.170552831,-0.125422119,-0.0246689365,0.0461630322,-0.101168105,0.0252590771,-0.0182335685,-0.00465845387,-0.266695069,-0.0897491104,-0.17410294,-0.488872846
33,-0.390132016,-0.439676499,-0.485953119,-0.795581579,-1.23231183,-1.06977345,-1.10560111,-1.15068501,-0.987434452,-1.10630021,-0.968041528,-0.777276322,-0.670803986,-0.612122393,-0.531271034,-0.349494341,0.0757759102,-0.013537088,-0.054464408,0.0953623431,-0.0230437549,0.0334017633,-0.0255703783,0.0540589963,0.3532575,-0.0856251087,0.0783188993,0.101739279,-0.339993507,-0.0892925449,-0.104146596,-0.161571167,-0.472282386
34,-0.426801021,-0.557545665,-0.703069878,-1.01694841,-1.05034122,-1.41645561,-1.41046478,-1.29341972,-1.32057328,-1.3323025,-1.14244323,-0.93713969,-0.689840445,-0.718675496,-0.383485827,-0.253014436,-0.160057811,-0.161304885,-0.00647537437,0.0404259939,0.111215915,-0.138791619,0.263953146,-0.16758249,0.0123334518,-0.0559096236,-0.214180503,0.0741335305,0.103438715,-0.16259685,-0.365563156,-0.16736311,-0.351190364
35,-0.581988078,-0.524083803,-0.641873222,-0.764778738,-1.18273109,-1.14009636,-1.44285807,-1.49729794,-1.37924208,-1.54419001,-1.41874363,-1.26442558,-0.915684416,-0.866706039,-0.553170139,-0.43180728,-0.277074839,-0.112669082,0.0108370146,-0.257279024,-0.00628994537,0.0520645298,0.0997345995,-0.0328762503,0.170061612,0.122893673,-0.064255721,-0.158252629,-0.383702869,-0.0056009186,-0.152670597,-0.310428279,-0.18443382
36,-0.608149663,-0.808401306,-0.751708648,-1.07792038,-1.15961952,-1.69946349,-1.8473442,-1.91585423,-1.43972897,-1.65505368,-1.66593843,-1.37173789,-1.11014081,-0.94972083,-0.885570678,-0.340371731,-0.344713358,-0.0197160585,-0.0472805503,-0.0531520381,-0.113451527,0.268342452,0.28128666,-0.154865244,0.00221870609,0.116532828,-0.147122527,-0.0667194586,-0.0731746581,-0.0877514973,-0.204513528,-0.194535149,-0.0541137236
37,-0.466863107,-0.886304353,-0.942857721,-1.27435918,-1.4335327,-1.85288546,-1.69158609,-1.8775457,-1.77095749,-1.84037548,-1.56194038,-1.62363494,-1.51003106,-1.11747399,-0.7807375,-0.892416781,-0.411450489,0.124157001,-0.087751361,-0.189371626,0.0359098307,0.206160049,0.168635023,0.0556744155,0.0403509455,-0.118283485,-0.126225876,-0.311969889,-0.0152696493,-0.024893029,0.290825502,0.00520446141,0.0340950069
38,-0.853921196,-0.769832344,-0.897504399,-1.28084006,-1.46877733,-1.6707257,-1.90064079,-1.98892179,-2.5236952,-2.04848177,-2.00446216,-1.59917612,-1.60668536,-1.31168796,-0.965113101,-0.945780015,-0.813757011,-0.263255894,-0.187540087,-0.0742365013,-0.110480933,-0.136905035,0.135008064,-0.106879689,-0.160102815,0.00150193157,-0.0190703564,0.193079852,-0.142263933,0.196755792,-0.123713758,-0.0726785935,-0.0891842342
39,-0.586215719,-0.92413228,-1.04764872,-1.45395252,-1.6740317,-1.77785802,-2.27943663,-2.12919511,-2.56444625,-2.21101066,-2.32372189,-1.89198832,-1.68929518,-1.60008805,-1.11776235,-1.07805864,-0.762773246,-0.347324823,-0.203636178,0.127181829,-0.144702643,-0.348666947,0.0772464249,0.079563005,-0.252770282,0.0284305361,0.121683444,0.118500098,-0.0444915334,-0.171076737,0.106023492,-0.0954604843,0.0591020794
40,-0.950676765,-0.935449322,-1.19918749,-1.27068968,-1.67472247,-1.85814171,-1.83927801,-2.17579073,-2.03907904,-2.61000636,-2.24729025,-2.08674477,-1.94727862,-1.55127943,-1.48106731,-1.04090305,-0.934922946,-0.63389648,-0.481172894,-0.0936057173,-0.0735812485,-0.0419880189,-0.0693244693,0.122609259,-0.18369768,0.177468156,0.18762094,-0.0717356819,0.0772280495,-0.00603228781,0.0312257715,-0.0660382032,-0.0854613685
41,-0.760466786,-0.891384614,-1.34088486,-1.43361855,-1.8499765,-1.87366003,-2.25172709,-2.11213901,-2.23578516,-2.37803197,-2.24418243,-2.34888327,-1.99265486,-1.75061344,-1.45475672,-1.24801344,-1.06821113,-0.608875469,-0.708329859,-0.407327617,-0.286130785,-0.00234570982,-0.183796947,-0.145986197,0.12743963,0.223193768,-0.113946048,0.0950137416,0.0307001922,0.0480544593,-0.399437825,0.0784671629,-0.212588121
42,-0.58336901,-0.815718557,-1.36985677,-1.15161928,-1.70217278,-2.03175454,-2.14798589,-2.38655316,-2.49758064,-2.3616648,-2.55210963,-2.35813828,-2.35628472,-2.07710982,-1.70873743,-1.49898168,-1.2990423,-0.874611789,-0.522293978,-0.307330994,-0.14593453,0.273618872,-0.183682634,-0.150371107,0.0545183528,-0.0474489222,0.147022257,0.1566495,0.0458904515,0.00447644383,0.155858437,-0.106374594,0.158041213
43,-0.554942965,-0.788939189,-1.17562591,-1.15750121,-1.50882455,-1.72373906,-1.8094032,-2.29879138,-2.38311064,-2.50307646,-2.42926266,-2.48568981,-2.37186978,-1.94784743,-1.78232702,-1.32611316,-1.13511592,-0.840470193,-0.495828639,-0.659560916,-0.218100375,-0.00125549242,-0.0661228103,0.0675809588,0.167396558,-0.0199968451,0.0304438346,-0.0145702853,0.0877897832,0.271491162,0.00990026644,0.0767841743,0.208078098
44,-0.674749353,-0.690637271,-1.0638462,-1.39539628,-1.35906375,-1.58549955,-2.11774315,-2.075405,-2.33524162,-2.44290953,-2.46420285,-2.26653892,-2.32508489,-2.18509182,-1.90929238,-1.83074336,-1.1759858,-0.886818062,-0.795625494,-0.353246708,-0.147090367,-0.0979492533,0.0707045769,0.0944032929,-0.00889411463,-0.0175227374,0.0318378471,-0.102200124,0.286301091,0.0584337252,0.0496826823,0.0789329405,0.0448950984
45,-0.614522615,-1.00792274,-0.624574233,-1.2915199,-1.17245438,-1.38758644,-1.64015286,-1.94089189,-2.11386891,-2.22912717,-2.26789507,-2.20574074,-2.38523398,-2.21349057,-2.14999131,-1.63160032,-1.43788811,-1.03426679,-0.853317278,-0.614264333,-0.17116023,-0.148396309,-0.321559559,-0.0396783503,0.235596796,0.148370577,-0.00405750889,0.21566792,0.177688619,0.177586671,0.0425149558,0.201084536,0.198812327
46,-0.35974581,-0.636171511,-0.929535327,-1.07990358,-1.17392739,-1.49823326,-1.59911228,-1.70721133,-2.08172686,-2.3678114,-2.09212483,-2.34640814,-2.16399295,-2.14852625,-1.7369572,-1.50309009,-1.19672226,-1.04405102,-0.453494901,-0.623275895,-0.394586459,-0.262732174,-0.225992354,-0.150844586,0.192648183,-0.180979397,-0.264938486,0.263282809,0.303212336,0.1873473,0.0511735662,0.127801887,0.100609033
47,-0.543030402,-0.449082438,-0.869338054,-0.746093855,-1.12447494,-1.38227655,-1.42470076,-1.60629994,-1.81620082,-2.10915204,-2.07948956,-2.0212526,-1.90624853,-1.88470381,-1.94248626,-1.43326206,-1.29714724,-0.752691644,-0.786572458,-0.523718237,-0.204564397,-0.185785121,-0.337604375,-0.00380948465,0.309591639,0.0737067401,0.0366227044,-0.106946076,0.244517551,0.308281538,-0.0776628307,0.307136103,0.118809006
48,-0.655173815,-0.857222487,-0.731170259,-0.87071057,-1.06535081,-1.18955276,-1.14425388,-1.15304185,-1.62874821,-1.80888529,-1.72267869,-2.03929655,-2.125278,-1.76556643,-1.40534201,-1.33790998,-1.42475982,-0.915440171,-0.732626962,-0.320070558,-0.583075056,-0.269820965,-0.186526283,-0.102795168,0.0166570647,-0.225149475,-0.119761284,0.0936166481,0.355110786,0.181223558,0.39470903,0.175592008,0.0654180014
49,-0.215513856,-0.415391389,-0.538266241,-0.655706448,-0.810840146,-0.764402359,-1.18242022,-1.52462078,-1.4665479,-1.69671445,-1.66726258,-1.61949981,-1.49768452,-1.85638785,-1.64532489,-1.29053997,-1.1919213,-1.11750852,-0.996739991,-0.317828788,-0.318598206,-0.176151349,-0.0268380408,-0.0547806817,-0.0916419948,0.111877975,0.18800699,-0.0685734834,0.103587609,-0.0663331697,0.258931209,0.214310613,0.379726446
50,-0.655574356,-0.753253642,-0.797050719,-0.809012226,-0.812267941,-0.692563785,-0.814352584,-1.06571455,-0.967211813,-1.57440616,-1.72778566,-1.53459733,-1.67418716,-1.57216848,-1.21584724,-1.14772028,-1.18653966,-0.713123677,-0.585083936,-0.473377451,-0.286058942,-0.147402467,-0.114510088,-0.132362246,-0.0432937954,0.11930507,0.0212258789,-0.00263745554,0.0116713593,-0.216231906,0.191371552,0.381686591,0.297665462
51,-0.277721701,-0.347952341,-0.457884765,-0.396087071,-0.394127648,-0.671930356,-0.746007142,-0.974669977,-1.27911003,-0.898780868,-1.50658718,-1.5305044,-1.39664546,-1.68994646,-1.20282198,-1.14246817,-1.05699985,-1.04279236,-0.665392069,-0.665714663,-0.505763162,-0.183546538,0.0234587295,0.161559387,-0.217605756,-0.0232214857,-0.0369467252,0.0255276258,0.0799801896,0.273201384,0.34272321,0.41746533,0.195438043
52,-0.700869803,-0.606358228,-0.677742235,-0.679417011,-0.638583776,-0.365615362,-0.795426982,-0.933307344,-0.983782967,-1.0506927,-1.117371,-1.01406799,-1.08344842,-0.931768376,-1.0924197,-0.778117749,-1.05205546,-0.635736553,-0.704644143,-0.280451011,-0.277908852,-0.15263608,-0.204899191,-0.0604631292,0.0467079114,-0.0662508678,0.0679830668,0.293907635,0.129481707,0.104088405,0.359207425,0.236024071,0.44005306
53,-0.567492582,-0.543836526,-0.434525493,-0.486361007,-0.491229193,-0.765656924,-0.704498153,-0.598225101,-0.692397847,-0.773695041,-0.808285243,-1.00235404,-0.936256389,-1.14583391,-1.20347479,-0.860757846,-0.664358639,-0.718058402,-0.570274758,-0.700808938,-0.281033483,0.0344129775,0.15799838,-0.0320001358,-0.0372783355,-0.0260272741,-0.0403577537,0.0129984433,0.291877542,0.0279908506,0.208481216,0.0547511139,0.0469440164
54,-0.46044909,-0.535585985,-0.498790041,-0.393867101,-0.738004881,-0.690432247,-0.4538304,-0.54312457,-0.644654447,-0.6691899,-0.560591142,-0.753855069,-0.798149927,-0.702710227,-0.773588511,-0.708958668,-0.519506247,-0.411329284,-0.258610289,-0.129587163,0.135595837,-0.171602028,0.153015742,0.100058681,0.0325912706,0.217826937,-0.143811215,-0.0311652142,0.150499204,0.0972768629,0.38651433,0.375290023,0.238627864
55,-0.45043364,-0.943787877,-0.555927103,-0.807088011,-0.261052884,-0.572066885,-0.625071943,-0.429801239,-0.536110703,-0.339811029,-0.303376317,-0.529092502,-0.790260715,-0.552045703,-0.50812875,-0.650754545,-0.679216459,-0.43066385,-0.0753259923,-0.208271035,-0.0470279895,-0.0331644445,-0.11277003,-0.108154733,-0.0111780041,-0.0328487903,-0.138205999,0.223726342,0.249789172,0.202521029,0.157420797,0.209835635,0.421619397
56,-0.554371556,-0.269333174,-0.433737796,-0.379447539,-0.379007832,-0.508436933,-0.212065308,-0.27606123,-0.402048132,-0.474783592,-0.568234703,-0.444794354,-0.529458598,-0.808383743,-0.547424997,-0.547392412,-0.509246605,-0.425360896,-0.278147203,-0.000366510194,-0.108114783,0.00659385327,-0.18973928,-0.119650964,0.130375231,0.133955923,0.344166582,0.143065478,0.0658175095,0.13666649,0.243365752,0.365189626,0.48282731
57,-0.60793364,-0.446470737,-0.447474586,-0.517068265,-0.59161802,-0.496947585,-0.381789155,-0.460460837,-0.177702149,-0.317822925,-0.117500176,-0.434086642,-0.460534715,-0.602340783,-0.56488815,-0.509227878,-0.314530076,-0.191212652,-0.401725102,-0.246462144,-0.169170976,-0.12402612,0.18824031,-0.0553419049,0.214011599,0.0233253981,0.139714155,-0.0783959329,0.236137237,0.253532105,0.507829239,0.341268308,0.607011339
58,-0.443786384,-0.32870004,-0.284881271,-0.499379326,-0.680466187,-0.255458169,-0.134096984,-0.125250941,0.0414616595,-0.314939148,-0.0656562544,-0.366862904,-0.248505093,-0.274162578,-0.404536777,-0.319602114,-0.466894435,-0.102611667,-0.475122767,0.112229551,0.0318323551,0.0594492908,-0.26365751,0.207169144,-0.0933438977,-0.150675387,0.191952723,0.468196147,0.331796289,0.184714749,0.146382492,0.181094067,0.27371843
59,-0.387132209,-0.712347111,-0.512235909,-0.476388898,-0.247739765,-0.380678411,-0.136477487,-0.219718308,0.0860462295,-0.446476855,-0.194688844,-0.268264979,-0.280165005,-0.360940673,-0.309276494,-0.318221989,-0.424046289,0.00744837278,-0.0549216015,-0.280205409,0.129707002,-0.0445563899,0.140100297,-0.0803430745,0.0309273523,-0.0987989106,-0.0980909252,-0.036372982,-0.115626797,0.421679287,0.311200715,0.206839999,0.404867515
60,-0.529852813,-0.484234199,-0.387406048,-0.355110753,-0.375000989,-0.153250742,-0.176934733,-0.24826875,-0.0788029604,-0.0402346746,-0.158430194,0.273111302,-0.185557381,-0.274528001,0.0407323116,-0.112016241,-0.0294289131,-0.512603271,-0.387825786,-0.0837459282,0.0796276776,0.0181342269,-0.0741120436,0.196381202,0.119107579,-0.116351722,0.0115243547,0.270136759,0.4093169,0.439493583,0.158337943,0.13496929,0.397809731
61,-0.590049565,-0.463342959,-0.491385613,-0.422851223,-0.432545971,-0.265883274,-0.0904034279,-0.0145286005,0.0354721973,-0.13552088,-0.111717836,0.0514762345,-0.000459174242,0.116199536,0.216863797,-0.119719486,-0.156855483,-0.129092535,0.0747060091,0.0136971037,0.283272421,0.249953729,0.308935158,0.266295839,0.121172069,0.256144538,0.142505783,0.0509895504,0.43807034,0.249689745,0.433318256,0.409129166,0.264717169
62,-0.66109078,-0.658983191,-0.526209841,-0.282440797,-0.547010038,-0.433378354,-0.191906912,-0.0281022055,0.0323372241,-0.178264065,-0.0177546846,-0.14543143,0.162815141,0.223926498,0.0185592378,-0.033633632,-0.0280394057,-0.0864838308,0.408307611,0.136999688,0.0158565673,0.297431004,0.323341748,0.132907574,0.146593074,0.144727689,0.339829509,0.284511292,0.152084142,0.177666473,0.360304926,0.779930644,0.308600787
63,-0.262075979,-0.283861327,-0.33499705,-0.265222691,-0.411701099,-0.0652742869,0.125540208,0.119302065,-0.208193166,-0.0428252321,0.136068303,-0.117641952,0.156574822,0.026141299,-0.103212287,-0.104047927,-0.227693367,0.243031207,0.00310320413,0.0541467652,0.0934947642,0.0202680663,0.0570217818,0.0145024421,0.344960072,0.374052505,0.0516770698,0.440465749,0.165428238,0.286407716,0.0455851271,0.375266935,0.31241074
64,-0.506139658,-0.460822018,-0.653750575,-0.275068557,-0.261798368,-0.322322028,-0.0570218721,0.0223216672,-0.0977476521,-0.178475516,0.084299737,0.024303512,0.254252238,0.279751211,0.291866197,-0.0492334879,0.0759291683,0.230157094,0.142906187,0.270538151,0.155628516,0.271449768,0.144592646,-0.132967667,0.153448836,0.242479924,0.253038301,-0.0251216978,0.147811426,0.213901779,0.415327621,0.335207206,0.681925381
65,-0.567231635,-0.497994452,-0.299633138,-0.179186003,-0.124681027,-0.16398427,0.0534544626,-0.0305031623,0.102811386,0.143535487,0.0556308533,0.177348487,0.123832974,0.0083240436,0.126696487,0.336636809,0.0172975667,0.167676839,0.277190351,0.141833203,0.257819602,0.300327464,0.368447789,0.239699855,0.393429856,0.430621065,0.263379216,0.0420151723,0.282327234,0.148426363,0.0666905564,0.554681241,0.190998083
66,-0.230469198,-0.270660522,-0.313646549,-0.168102417,-0.289837383,-0.0863690527,0.179398164,0.409834024,0.162163113,0.266126048,0.348544452,0.296269842,0.196552292,0.416695361,0.121098281,0.260707827,0.299266966,0.309783297,0.191498226,0.470507488,0.0994936297,0.0620953021,0.352017174,0.355789842,0.705162733,0.273912284,0.453333579,0.270476523,0.326125504,0.329162991,0.217532898,0.221185576,0.458331552
67,-0.484540833,-0.166135106,0.179638018,0.076448385,-0.0831815434,-0.0895718402,0.341546771,0.165907694,0.36319285,0.34078946,0.365925236,0.090885059,0.427899261,0.451986983,0.325217636,-0.0460540075,0.374796405,0.332427163,0.686203581,0.215779271,0.609381157,0.383137944,0.366208348,0.337353722,0.404552876,0.499527897,0.267238771,0.243647242,-0.01100079,0.221695704,0.157762334,0.163986302,0.392578019
68,-0.385466835,-0.191769365,0.0618445372,-0.00774038716,-0.0680391958,-0.0373373669,0.0368539307,0.226788573,0.577241713,0.34958157,0.399888882,0.408034284,0.60237334,0.434733191,0.53995906,0.618573812,0.493025393,0.542785065,0.513897863,0.290483082,0.590365517,0.669358723,0.564902194,0.725115388,0.670071001,0.590753751,0.445318713,0.333395136,0.23853112,0.307302822,0.182094446,0.0683902358,0.0613351363
69,-0.238355716,-0.0489027306,0.0583274725,0.0542861644,-0.0319191665,-0.0814028595,0.44328901,0.289592851,0.42473207,0.694850853,0.667435595,0.609218043,0.827444099,0.888016711,0.513915349,0.701303483,0.762702539,0.309200754,0.257306036,0.433011536,0.586151593,0.477712473,0.563587011,0.648954538,0.45313804,0.625625073,0.20027966,0.397576357,0.484703228,0.377920966,0.194176831,0.481520922,0.0409766542
70,-0.154578124,0.027956565,-0.0144074003,0.0735801597,0.258361867,0.444967626,0.466665656,0.603577796,0.586715032,0.721165762,0.643589186,0.862324671,0.866547972,0.672786494,0.641622745,0.683378673,0.577941318,0.670490246,0.838375372,0.664203968,0.656227585,0.772716497,0.64030973,0.537085945,0.551694855,0.576647865,0.396793164,0.350000289,0.296397162,0.179138957,0.305444874,0.0193616461,0.481417377
71,0.125841724,0.237976247,0.285934006,0.137489866,0.572276055,0.499434008,0.571580995,0.737727987,0.866111472,0.796347288,0.984722419,0.906146677,0.952461097,1.22088257,0.572336848,0.760379414,0.80306626,1.01741493,0.781331009,0.718930691,0.637224381,0.731594149,0.604558337,0.595333307,0.456655957,0.568138302,0.338376431,0.553824712,0.687196565,0.317561169,0.513759438,0.25353122,-0.0568510236
72,0.355272469,0.470758675,0.674784369,0.28713369,0.451354252,0.347763936,0.717267468,0.640650174,0.688466692,1.10647103,0.967151032,1.0340953,0.929864681,0.965924771,1.32580584,0.712248645,0.90671514,0.826349071,0.791432413,0.671784692,0.923859487,0.953466319,0.732962197,0.581518641,0.659613953,0.549580301,0.963344372,0.663313177,0.291569348,0.241242273,-0.0190797508,0.350147988,0.268012588
73,0.458026992,0.574177465,0.158165086,0.569002088,0.435196456,0.647285522,0.805466841,1.2573756,1.06345932,1.0962466,1.21939783,1.15550545,1.17543216,1.03850557,1.4494862,1.15412617,0.941436193,0.804542121,0.689622099,0.955701667,0.942499484,0.673758159,0.867593084,0.465693034,0.706049142,0.811169565,0.488875844,0.24455682,0.512828677,0.394140917,0.0743308314,0.0830399415,-0.0937336615
74,0.422994831,0.232690422,0.7253705,0.264073645,0.733532817,1.07411565,0.997310092,1.15459426,1.25218713,1.23970206,1.61257233,1.28267657,1.4225374,1.19726459,1.45812582,1.44372449,1.30238669,1.26727178,1.40878689,1.33248706,0.798152739,0.697994729,0.787336097,0.928991134,0.741021679,0.647082004,0.4465311,0.368975294,0.128919916,0.361745259,0.189525384,0.0489458991,0.192939355
75,0.500306899,0.638216782,0.511089372,0.545315452,0.97032289,0.755845681,0.955313198,1.08550191,1.17285813,1.59357213,1.54393808,1.5118486,1.65358859,1.64830799,1.43650576,1.50287009,1.53263348,1.14029596,1.08739232,1.11035032,1.09882153,0.928779403,0.621764583,0.914762302,0.85334029,0.878337217,0.511214596,0.383834704,0.39424799,0.321049119,0.458246079,-0.0131486504,-0.142199546
76,0.662046641,0.710945449,0.530350922,0.732730963,0.966984187,1.03227193,1.35668855,1.35531397,1.62244915,1.44657286,1.63238293,1.62668906,1.63485271,1.62512294,1.69422379,1.71692066,1.79741075,1.46258484,1.19181526,1.32763314,1.02635745,0.865493646,0.856034101,1.02889838,0.749617132,0.692283415,0.561995629,0.535903183,0.0944536388,0.242202364,0.239572823,-0.109009458,0.0192317581
77,0.592844147,0.842199422,0.699579686,0.810125143,0.944867841,1.21247105,1.22925874,1.67438046,1.6337672,1.59422795,1.69680343,1.76213418,2.08539748,1.84487353,1.85679199,1.44375551,1.65558745,1.56414941,1.39808967,1.41681539,0.890602736,0.890054482,0.856771187,0.661003911,0.551909667,0.725795825,0.515598021,0.112019466,0.232301568,0.165946152,0.336955555,-0.0338348231,-0.041764259
78,0.819181565,0.950315288,0.97474941,0.837586022,1.62223489,1.33490615,1.44985192,1.67757952,1.56355894,1.96428679,2.06860469,2.17540921,1.9232984,2.00347787,1.94247592,1.79566244,1.58894069,1.3938875,1.13599507,1.5435151,0.714269259,1.01378457,0.925604224,0.710923305,0.708741278,0.84562352,0.596650377,0.414524271,0.369391472,0.234839101,0.17256988,0.0216621884,0.308107507
79,0.858299756,0.926020841,1.29745799,1.31281959,1.40119604,1.67092901,1.71465302,1.79841294,1.79112772,2.06622992,2.05307914,2.15269598,2.30167486,2.17017208,2.30485917,1.71762325,1.4362511,1.39015403,1.34776576,1.35708852,0.735842346,0.619893071,0.878761228,0.978086727,0.51055424,0.446840563,0.685451608,0.257073564,0.300735546,0.218387288,0.162744371,-0.0503212164,-0.226274752
80,0.990455378,0.818819686,1.09230134,1.14924023,1.65298023,1.62507141,1.62899531,1.72780076,2.0132814,1.72582166,2.14910019,2.21178682,2.16668424,2.25955123,1.91960677,1.80326265,1.73623819,1.70318035,1.27414781,1.16499163,0.70412605,1.00708121,0.87579813,0.734444698,0.563459297,0.312462033,0.2967464,0.0992702385,0.224082415,0.250988193,-0.104171181,-0.0910938897,-0.516754591
81,1.14636456,1.28501489,1.62708292,1.52676195,1.37755579,1.44315256,1.826247,1.9452248,1.81483226,2.16344631,2.35082205,2.36720267,2.38530339,2.30460308,2.03311568,1.90762081,1.76338856,1.24539172,1.39574166,1.14290769,0.786874492,1.01465514,0.561303648,0.865827545,0.445032149,0.319528341,0.404731656,0.336597031,0.237950815,0.147508192,0.0112980159,-0.124366431,0.0356061939
82,1.16634592,1.21823965,1.59606848,1.65883971,1.77201064,1.65724642,1.73517092,1.97155495,2.19918015,2.13910762,2.07916413,2.31802693,2.22157103,2.06294708,2.07259202,1.89210797,1.63384124,1.63435458,1.38084809,1.17828845,0.772639584,0.668766562,0.69850407,0.874121525,0.423976667,0.402604176,0.336979319,0.207997058,0.243666493,0.279588518,-0.0782987993,-0.306602705,-0.20176226
83,1.35776792,1.34995588,1.47245054,1.52455825,1.8006073,1.91801705,1.87307003,2.23537326,1.938418,2.19183269,2.05573925,2.38755846,2.2553576,1.92284143,1.59455059,1.69512998,1.7958696,1.56615363,1.36699667,0.942052831,1.01308374,0.686173408,0.705970303,0.784228504,0.663738039,0.471097842,0.510494338,0.320551617,-0.0690004363,0.159102519,0.082419961,0.00990095704,-0.0411165073
84,1.08327831,1.33365854,1.28844122,1.52169278,1.77469851,1.89702562,1.78035197,1.98468223,2.01655449,2.2219231,2.15429437,1.82005728,2.05893392,2.05030578,2.0834053,1.81872269,1.69056023,1.63836299,1.27096436,1.20486617,0.845219135,0.826097324,0.671640344,0.673942784,0.604642731,0.45394391,0.454276159,0.18365817,0.0104775377,-0.046948568,0.0678516969,-0.294863374,-0.358968924
85,1.44868618,1.37141393,1.59410177,1.73208962,1.82937855,1.63919223,2.03506325,1.92788556,1.91432623,1.79519166,2.16066449,2.15514304,2.27735942,1.72216961,1.98993325,1.86005042,1.24276642,1.40065978,1.22778336,1.08737587,0.856068203,0.731836398,0.679460711,0.548091824,0.424666669,0.578158634,0.111351368,0.219922529,0.262285107,0.0942313108,0.0788260943,-0.19795714,-0.265292137
86,1.38421567,1.52518156,1.63535901,1.41387406,1.50654104,1.92033578,1.8399647,1.9054182,2.11099407,1.98944497,1.81071805,2.04969558,2.00577676,1.83688386,1.5399925,1.71075064,1.30824558,1.21302798,0.940349057,0.757365604,0.804760526,0.310607488,0.696417411,0.550877483,0.373046645,0.235426333,0.446745519,0.096789906,-0.0670170056,-0.262570832,-0.0159513725,-0.284926433,-0.135201888
87,1.51796961,1.43640012,1.59079176,1.3572599,1.60951884,1.66488857,1.63867477,1.86944215,2.08451058,1.76569583,1.71448499,2.03787458,1.62211418,1.81936291,1.46272046,1.47439984,1.46513793,1.0818908,0.930883504,1.01942819,0.581091953,0.277387358,0.454352023,0.227593209,0.401196098,0.196276106,0.248815925,0.0309282448,0.0514081809,-0.218864884,-0.116391376,-0.127595208,-0.346079619
88,1.30721144,1.38895749,1.46153178,1.28109472,1.39772095,1.67085905,1.6981863,1.6707618,1.65438149,1.84947977,1.87062883,1.84472177,1.81707898,1.43152428,1.19272192,1.41027959,1.06559244,1.18185379,1.01133382,1.0987155,0.603684646,0.729105182,0.396225972,0.11637716,-0.0451492045,0.363184047,0.129440395,0.214067659,0.270677746,-0.182081133,-0.207821238,-0.130586415,-0.300592839
89,1.51912015,1.49791948,1.35775446,1.51978609,1.30523202,1.52406426,1.57792833,1.47376769,1.46589593,1.84929483,1.64562179,1.39449003,1.57885411,1.58565785,1.07787507,1.37443279,1.08147451,1.11153004,1.06078444,0.823269467,0.684636141,0.472694774,0.485937917,0.194183334,0.179610619,0.0240664512,0.231005417,-0.0363984886,-0.0387367029,-0.185852995,-0.175827539,-0.0508657157,-0.387375092
90,1.01705433,1.48443439,1.56154632,1.47980246,1.55382227,1.28715178,1.46818093,1.44013205,1.37150063,1.60000717,1.43760203,1.61312181,1.44665915,1.26881384,1.29374016,1.33852682,1.02379042,1.02645068,0.91398972,0.177792666,0.75868822,0.588747322,0.52808542,0.366112679,0.435597144,0.363543835,0.174820474,0.245246093,0.00389166685,-0.00111108462,0.180513247,-0.225450184,-0.150409965
91,1.36105197,1.31517262,1.17896114,1.27911847,1.39617386,1.32556652,1.43491938,1.46339756,1.65728672,1.26536311,1.33909595,1.19883595,1.31786063,1.02372349,0.994023559,0.998231624,0.943354605,0.626718329,0.68133682,0.895099826,0.236507741,0.287808758,0.232307954,0.200061665,0.289839845,-0.0861804503,0.133342939,0.125952348,0.176159291,-0.182962748,-0.168913668,-0.392456212,-0.10123876
92,1.25839753,1.43306233,1.27732823,1.23690576,1.57133176,1.21531967,1.1263265,1.26660545,1.22722073,1.20044895,1.31099308,1.08088517,1.33384116,1.27066283,0.953992537,0.887059459,1.02360514,0.818165604,0.749869519,0.839623531,0.702175793,0.218367512,0.254344292,0.292463913,-0.105671617,-0.0814339438,0.154390715,0.342566571,0.0662486369,-0.0798808128,-0.0332937685,-0.191847126,-0.261217377
93,1.23068608,1.25313484,1.19437868,1.34865917,1.24340131,0.987668388,1.37848075,1.13649096,0.985085763,1.13053202,0.741269565,1.25311999,1.24611721,1.18267182,1.06587776,0.885811954,0.533080478,0.667851247,0.751431502,0.762632977,0.401586282,0.165561083,0.36141892,0.256365723,0.00343957204,-0.139411304,0.133554651,-0.00179550546,0.110094898,-0.172380364,0.0444041881,-0.211771661,-0.351894819
94,1.14124162,1.16877903,0.878320315,1.03357763,1.02623581,1.02761026,1.07992195,1.10111274,1.11595158,1.0870284,0.96961752,0.885014269,0.912922472,0.777847208,0.782650878,0.741260618,0.894292531,0.567391055,0.900389294,0.572074732,0.294512205,0.445063666,0.00189027287,0.0367954201,0.0838961783,0.030754604,0.0442554623,-0.0962124293,0.0353618715,-0.0715164147,-0.193547786,0.13606649,0.112478593
95,0.985305754,1.06137209,1.16543703,0.905963401,0.724080195,0.977133403,0.77593581,0.759470857,0.901109646,0.718245621,0.854808609,0.77359077,0.701927101,0.627337999,0.930784421,0.855195313,0.868284157,0.474460744,0.369894334,0.547969103,0.28210722,0.337430282,0.120003999,-0.0702651213,0.138611461,0.0946991851,0.139430433,0.040302773,-0.0275441464,0.01786755,-0.10040293,-0.0493967174,-0.194272276
96,0.708835964,0.841149438,0.807098251,0.860285053,0.871423845,0.880917403,0.882298676,0.710659136,0.698773589,0.855443794,0.627311312,0.700024903,0.734790116,0.930424339,0.718640037,0.668238132,0.697785454,0.531486242,0.455391671,0.755368008,0.460731718,0.162092234,0.288968674,0.129249983,-0.0445559556,-0.0760164808,0.0709083967,-0.0379121813,-0.193795882,-0.0235375849,-0.333665564,0.0985136512,-0.104634075
97,0.662509431,0.822890368,0.703478506,0.598380148,0.746930984,0.66534224,0.766048915,0.525901681,0.498984321,0.55539338,0.513710208,0.755173137,0.641442483,0.53123892,0.430637445,0.502626434,0.608072393,0.638371534,0.515083608,0.279679824,0.592515162,0.0681065656,0.206857807,0.06745571,0.130893262,0.163363626,0.00883234195,0.213694826,-0.0284402145,-0.479521692,-0.0721382206,-0.206778216,-0.107987864
98,0.511009004,0.541161689,0.617737222,0.641024434,0.718998686,0.445203244,0.536051824,0.67377865,0.678551055,0.603025196,0.558033247,0.394612526,0.696496896,0.634622582,0.276996698,0.483445427,0.665273657,0.758351924,0.489893498,0.219952289,0.624064303,0.366728309,0.0789496851,0.332786951,-0.234895051,-0.111948671,0.0866381049,0.103308029,0.119569032,-0.0537011344,-0.175769133,-0.23926818,-0.047370565
99,0.391507244,0.457142784,0.574905251,0.662672741,0.631711833,0.685563568,0.596282196,0.412756933,0.31397421,0.41913105,0.552544649,0.51582269,0.27703497,0.511518214,0.578669376,0.581773769,0.544777951,0.715136999,0.528532408,0.325608404,0.28806178,-0.0245037361,0.220750681,0.148325749,0.29478423,0.0337421282,0.0942699877,0.0617981492,0.0431530728,0.101465295,-0.0582082774,-0.177140637,-0.0801083386
100,0.433575184,0.373012921,0.667525818,0.200133696,0.515907933,0.653771798,0.668319554,0.451250358,0.314858536,0.30899657,0.531852662,0.382958625,0.528728144,0.680376414,0.489961233,0.498840447,0.681414982,0.465217184,0.489524963,0.679184777,0.139860066,0.235243674,0.223945218,0.233207079,0.10610364,0.0900802348,-0.0052635554,0.0344070106,-0.0872927303,0.194545709,0.241260921,-0.078330822,-0.0966115227
101,0.427526046,0.36979327,0.51196294,0.442902995,0.439364355,0.474356571,0.423584298,0.584114943,0.523007984,0.217695841,0.311218915,0.388204848,0.502692222,0.649173604,0.545123548,0.377665014,0.362392322,0.727021633,0.427341216,0.732461514,0.281710252,0.198086818,0.35351561,0.149247605,0.352433839,0.215758094,0.325063859,-0.0859543638,0.0461399393,0.153191203,-0.0669319161,-0.0526800892,0.0439331881
102,0.0273925483,0.34452695,0.416967229,0.253982337,0.237141515,0.196129065,0.342314321,0.410197254,0.158084553,0.298600618,0.380635442,0.21599586,0.291656892,0.458218894,0.617677846,0.428685339,0.54250044,0.311369896,0.391324684,0.289646104,0.708777996,0.557853408,0.34373008,-0.00402398457,0.0391500619,-0.00566649391,0.0353690651,-0.038882741,0.11060833,-0.0543259938,0.138497601,0.155069803,-0.0235267481
103,0.0615624244,0.167958153,0.3170015,0.17184161,0.275959866,0.136882421,0.386016746,0.176246936,0.269876168,0.153775573,0.277086676,0.182628381,0.176838851,0.315257682,0.463593568,0.336139871,0.261503521,0.610596344,0.521884411,0.63921826,0.375719699,0.611313964,0.389040673,0.0205846384,0.0487995154,0.18593553,0.164768203,0.0195664448,0.0360482684,0.082064159,-0.0766441289,0.0230711861,0.120248078
104,0.165914704,0.194766845,0.267586658,0.361757488,0.536077038,0.194685345,0.21057939,0.0167155735,0.158501992,0.156162308,0.254135953,0.104787544,0.139746886,0.291096581,0.275613388,0.495022193,0.675541117,0.426470644,0.197099744,0.480953436,0.311531348,0.449696698,0.360426295,0.370722183,0.30671643,0.153146776,-0.0121282434,-0.0771771067,0.157958781,0.354800716,0.0625971906,0.262810506,0.167966234
105,0.0161713846,0.0143592472,0.262982898,0.0370692773,0.12003342,0.101844538,0.253541807,0.245908848,0.0368939918,-0.0331487366,0.020903721,0.374805913,0.300510207,0.28433296,0.235331713,0.511599236,0.331859374,0.372521897,0.572717721,0.721947738,0.503673733,0.175372499,0.235358135,0.127064649,0.236422557,0.262453888,0.276567021,0.289213483,-0.0813876949,0.0594376527,0.172896595,0.12476597,0.0331745472
106,-0.261953993,-0.0698296371,-0.0047706657,0.0836449444,0.116989219,0.0794110143,0.472282659,0.206224393,0.444452664,0.0019781201,0.00689223107,0.105989604,0.156335472,0.184126004,0.381410254,0.672797732,0.35904825,0.309863028,0.538669856,0.4522589,0.434534238,0.477650909,0.289624657,0.137751493,0.366785796,0.193080995,0.139855254,0.186749295,0.34246693,0.387883257,0.00194876617,0.263221754,0.252881611
107,0.185311798,0.00410232668,0.325534794,-0.0459173171,0.142152125,-0.00287681247,-0.119642141,0.210921416,0.256556371,-0.031827707,0.316560478,0.060724491,0.387344063,0.167328316,0.409243336,0.457075832,0.512629687,0.430501051,0.537080263,0.513237105,0.393198581,0.628466392,0.333107251,0.443881461,0.204788357,0.124380981,0.440441056,0.0993096998,0.304336281,0.175214786,0.196061534,0.222580761,0.373509111
108,-0.22313692,-0.0876862139,-0.050839035,0.0124284474,0.0424821149,0.11199494,-0.146066395,-0.11810297,0.0547098444,0.300982012,0.0704601013,-0.0685855618,0.276685147,-0.0733901423,0.380060068,0.0817820679,0.455015814,0.321546489,0.408086214,0.38852329,0.491039826,0.334886751,0.494417964,0.26918998,0.278423763,0.0386169958,0.039231562,0.264388339,0.251098261,0.296149673,0.215332556,0.0387145238,0.371684477
109,-0.335530234,-0.184969971,-0.367566838,-0.0965542587,-0.0180164469,0.250354801,-0.118216679,0.00888808092,0.217687929,0.110165187,0.0793955611,0.166241079,0.355073413,0.30795121,0.426892123,0.350384359,0.288234743,0.325374911,0.349251742,0.634358797,0.486486977,0.252574816,0.300742519,0.348685308,0.477230615,0.159914979,0.385771766,-0.0420888711,0.154495601,0.0963030502,0.35296,-0.0529790319,0.104815944
110,-0.254809165,0.0275484561,-0.249262739,0.109699972,0.0172305673,-0.245819235,-0.0560747851,0.0506779201,0.247680716,0.154420611,-0.19962543,-0.0650774282,0.125992414,0.0825827965,0.0824073806,0.111486061,0.240703758,0.533572314,0.608257319,0.257663002,0.325072899,0.549417501,0.459155834,0.263023629,0.226766493,0.247578879,0.161575128,0.0289265391,0.330991772,0.272160085,0.300827835,0.386931797,0.178702407
111,-0.133394511,-0.065236462,-0.130320424,-0.484670639,0.00269731813,0.0471848206,-0.10469473,-0.146323801,0.0266549752,-0.333086063,0.0308656772,0.0901264058,0.0927207332,0.23271664,-0.0313545335,0.109508709,0.439385317,0.313559503,0.38276405,0.417234349,0.537652395,0.430832283,0.311310716,0.49450658,0.489447571,0.30346877,-0.00501511411,0.163169923,0.23497228,0.31950628,0.362351414,0.278222425,0.27813645
112,-0.354124032,-0.341158679,-0.166600486,-0.299241659,-0.0245905171,-0.258747661,-0.172578893,0.0488518995,-0.0652883053,-0.15301167,0.170750675,0.011925221,0.103641238,0.0635799519,-0.184595472,0.184146578,0.198801751,0.12049663,0.349823431,0.159113989,0.216920207,0.29956787,0.349473309,0.23874657,0.454892208,0.229964378,-0.0238954233,0.436494628,0.0347394904,0.0143316726,0.39174008,0.0928818724,0.214840423
113,-0.419349449,-0.13226423,-0.118901183,-0.244131956,-0.226633265,-0.276873284,-0.101958171,-0.04425217,0.222730873,0.101245502,0.0919525963,-0.146349349,0.203721046,0.0653523503,-0.00622050124,0.0619971031,0.317930108,0.455179712,0.518291229,0.266332112,0.294439868,0.154724906,0.0080455242,0.437854887,0.707652193,0.0704255202,0.0386226251,0.52821945,0.161303592,0.316834579,0.213029583,0.422866022,0.133005138
114,-0.252587575,-0.173422888,-0.390885757,-0.285141862,-0.127710945,-0.0359701214,-0.182246979,-0.338616559,0.213190733,0.0393206283,-0.000494621101,0.146690993,0.0242175287,0.1415691,0.00130554543,0.0747722585,0.625123993,0.145867925,0.393124792,0.207646616,0.513012773,0.391642227,0.178480407,0.394157897,0.259862737,0.246723123,-0.0317446227,0.109396581,0.158053891,0.219208194,0.0954020785,0.177777454,0.393199295
115,-0.581802044,-0.593376124,-0.318539561,-0.646682357,-0.502853289,-0.320705878,0.123138902,0.136325555,-0.200791959,-0.012644249,0.0879626752,-0.0882829367,-0.00388301775,0.0951868165,-0.075351033,0.177224014,0.261313934,-0.0853697009,0.149641858,-0.117483443,0.170435007,0.268528222,0.187581858,0.251391386,0.156979908,0.0919031279,0.28471231,0.0249518989,0.30396099,0.111712814,0.176010077,0.342661079,0.377200447
116,-0.358636232,-0.49770404,-0.41159314,-0.348726035,-0.139571336,-0.159209455,-0.340353002,-0.270394314,-0.0493859685,0.185372884,-0.175892258,-0.058859375,-0.242526689,0.138231771,0.11145702,0.0863971981,0.00538322435,0.0662237098,0.438582242,0.202663122,0.0677195531,0.255730723,0.152872562,0.176670367,0.0177484348,0.17218539,-0.0516086173,-0.0663925824,0.119580882,-0.159221492,0.187325481,0.331716023,0.459137939
117,-0.516895681,-0.332380636,-0.355479165,-0.30870608,-0.434125721,-0.256038642,-0.251656737,-0.19942093,-0.167924858,-0.186354525,0.12557154,-0.428890296,0.0594395924,-0.189948364,-0.0690238275,-0.0891065818,-0.0888405133,0.242778191,0.198678974,0.22040917,0.392575511,-0.0581051105,0.223381929,0.164859243,-0.0218724359,0.12108932,0.1379239,0.016415165,0.217373747,0.214454739,0.0141711915,0.270426158,0.642274645
118,-0.494897581,-0.618745474,-0.484726066,-0.576214825,-0.280923599,0.0310569196,-0.294802953,-0.288981082,-0.107281387,-0.0594458689,-0.15269101,-0.268753993,0.0312213396,-0.161816064,0.33280272,-0.288574244,0.0900002689,-0.177692926,0.187462101,-0.0587197747,-0.0743375944,0.0356617377,0.174182218,0.171549141,-0.0369307113,0.379885151,0.0891428216,0.224251978,0.0761660738,0.0126478711,0.177879084,0.115034875,0.368205644
119,-0.525760286,-0.572271374,-0.691530608,-0.48032703,-0.301863109,-0.296261895,-0.22933596,-0.13217591,-0.165333091,-0.0968159912,-0.127349041,0.0593986993,-0.243802523,0.0177106525,-0.0677917635,-0.131020774,0.00930872815,0.161230397,0.081758001,0.0720409996,0.328044649,0.122874793,0.222871544,0.113550623,0.221333539,-0.0423968659,0.0506254121,0.161973275,-0.140915922,0.28552781,0.156865559,0.123249991,0.436543954
120,-0.326582713,-0.427985958,-0.423610694,-0.461722385,-0.216613482,-0.102217784,-0.34255174,-0.298884082,-0.140094808,-0.0181210308,0.120605906,0.0383732387,-0.227532234,-0.107858987,-0.194945782,-0.343930166,0.0572342283,0.149617955,-0.0348937538,-0.0111877813,-0.0398553223,0.0036876256,0.294616817,0.111424432,0.157675978,0.0148642244,0.0930932285,-0.0991694113,0.132543233,0.490768476,0.239220809,0.330080175,0.192943709
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,0.268265928,0.00368624546,0.298885857,0.477162232,0.142343139,0.479331894,0.209605549,0.180699561,0.136484256,0.167602503,0.237817469,0.350859258,0.380748101,0.0617048846,0.360305605,0.245967558,0.445228856,0.52188041,0.362314472,0.429701442,0.00522426527,0.432600317,0.326149499,-0.0500758502,0.148075732,-0.0380685917,-0.00764385917,0.106057332,0.0174321031,-0.0528861754,-0.0821489544,-0.168413625,-0.359306635
1,0.296386044,0.387662088,0.333626765,0.364607305,0.651458528,0.193762162,0.112847767,0.0846320493,-0.153782913,0.0236081539,0.350399848,0.393496966,0.291507698,0.353830004,0.222982558,0.51541715,0.266265481,0.34065542,0.60375273,0.166690652,0.316596871,0.413246015,0.155388075,0.0718137511,0.206595604,0.0617018628,-0.0918055475,-0.136270365,0.267987788,-0.252011288,-0.128711152,-0.11837324,-0.00449048697
2,0.00791431567,0.343141803,0.34338927,0.513865125,0.289945755,0.151012197,0.114087025,0.237963922,0.459715922,0.197487559,0.0335725374,0.328961704,0.194642611,0.0097845646,-0.00998484392,0.496988094,0.485168443,0.440713009,0.224127108,0.541740705,0.494568847,0.378569952,0.0376758339,0.380134158,0.21084686,-0.0699694773,-0.00297664643,-0.13333648,0.0194152107,-0.060705289,-0.0864267614,0.0273079419,-0.106198925
3,0.288363025,0.0107705836,0.152631043,0.0767998131,0.0681764958,0.00352848247,0.250910962,0.174783708,0.0842566862,0.0909837494,0.125711356,0.0970760154,0.281524141,0.325541131,0.42654957,0.409462787,0.453612851,0.547386692,0.564635424,0.532174826,0.180687132,0.143083508,0.0974903016,0.030908088,0.176478355,0.233602666,0.0981839068,0.00449989411,0.327382421,0.0843984429,-0.139267862,-0.097966206,-0.0918101549
4,0.0325673632,0.145019304,0.252747183,0.542413892,0.212359083,0.275864443,0.132962585,0.0218039031,0.28995104,0.22743096,0.0792698883,0.256540961,0.276602866,-0.00620586207,0.203599488,0.319103348,0.380860748,0.750374201,0.281184231,0.415872829,0.503590751,0.127345699,0.159495156,0.228873567,0.389476973,0.0999107146,-4.92999952e-05,0.121018077,0.195296923,-0.124492694,0.277853124,0.0831240771,0.0486040811
5,0.175869288,0.357158092,0.0946548506,0.444783499,0.194728318,-0.209893546,0.103611028,0.252516321,0.120205404,0.0522307292,0.373704138,0.40175352,0.397488042,0.485309246,0.308950031,0.418059682,0.428195086,0.533940535,0.321057114,0.311601883,0.358524026,0.401701576,0.0629209431,0.197160198,0.107020446,-0.00697509409,-0.0177162839,0.0456001659,-0.0112483311,0.164955734,0.0564163668,0.440646876,-0.0479782503
6,0.152120568,-0.0919059209,0.181161922,0.0347081742,0.020366804,-0.0342879619,0.289677886,-0.0956262613,0.0888466898,0.197389535,-0.172112528,0.0612702119,0.3014085,0.424793344,0.0588168077,0.189271244,0.173922571,0.557071693,0.477719945,0.587753406,0.456435735,0.206692268,0.0585151496,0.219904588,0.196928964,-0.00217244128,-0.0432736628,0.20236985,0.124770973,0.304923407,-0.146912022,0.128181993,0.0443180432
7,0.070092516,0.0415661146,0.275630042,0.289411164,0.277630127,-0.0139709011,0.115894538,0.0977283262,0.0175013664,0.349210935,0.276688089,0.179204433,0.316410426,0.349590586,0.253287023,0.657025245,0.455595181,0.408068379,0.265170831,0.397811978,0.51200604,0.47307047,0.367032349,0.29040374,0.170493221,0.207073898,0.15721715,0.167813039,0.152008157,0.0865434943,0.388933195,0.103080338,0.200929899
8,0.0230998543,-0.0255090598,0.0263608622,0.354787964,0.00205330026,0.11257962,0.323380751,0.0886134887,0.0748271132,-0.0796404136,0.178880621,0.489351594,0.353861512,0.320021139,0.260816043,0.488559932,0.76572737,0.539863002,0.477914026,0.851342071,0.606534464,0.520850615,0.559743785,0.150068088,0.277836467,0.208215922,0.272694784,0.165320637,0.0356594407,0.143319005,0.119158352,0.0148428166,0.00440535427
9,0.013202396,0.0203687041,-0.102875471,0.114186629,0.163760494,0.184946838,0.233644491,0.195991195,0.109138827,0.247792139,0.0578627807,0.0975553526,0.379294255,0.0388144965,0.318213485,0.286913522,0.493605264,0.609441985,0.453656357,0.302931164,0.223978654,0.282375522,0.359378349,0.126785613,0.423856113,0.296338002,0.332819423,0.349013159,0.162535619,0.165119734,0.29144788,0.135333412,0.0506722816
10,0.0691870984,0.0703404546,-0.178296542,0.0201263132,0.131923359,0.125422198,0.10791808,0.230821239,0.0357662854,0.0713479983,0.0834026532,0.172481885,-0.0576029759,0.324498142,-0.0400971846,0.545351555,0.38413499,0.549489594,0.330256511,0.558850607,0.018451038,0.377684966,0.163048241,0.420376878,0.115505953,0.274439884,-0.0730335755,0.098870642,0.256152893,0.0347026724,-0.00257875091,0.0714854992,0.0658431162
11,-0.216761711,-0.415155125,0.0639380418,0.0986360267,-0.102535792,0.183360695,-0.109437403,0.0396962948,0.196669717,0.308137058,0.102834965,0.268750805,0.346268614,0.379703992,0.302507838,0.385691485,0.548476357,0.461192394,0.361040383,0.50318666,0.561268882,0.633792557,0.21511485,0.41195985,0.320969099,0.216589491,-0.014010753,0.288899416,0.304292067,0.326854704,0.386684025,0.0265371962,0.00684009895
12,-0.116764443,0.0382599353,-0.222530885,0.0402602853,-0.204556388,0.109619596,0.0981659962,-0.0082176992,0.112555654,0.226244862,0.300261987,0.148414614,0.061798906,0.305998677,0.454922133,-0.00175677559,0.667396447,0.257590963,0.592440562,0.48866607,0.294067019,0.300435016,0.393482999,0.200875646,0.249361896,0.140100153,0.425883658,0.115149346,0.115667315,0.304969744,0.256742767,0.380097617,0.147879676
13,-0.368599276,-0.128046,0.0886086354,-0.408656026,0.00363098998,-0.0598093382,-0.171793711,0.0719311439,-0.0941755716,0.143668845,0.0644919086,0.197683177,0.167380282,0.195391195,0.296578701,0.180409672,0.517509846,0.379552556,0.267750933,0.460775527,0.511616305,0.353049565,0.207845353,0.391022895,0.238455908,0.305945397,0.269004802,0.107381996,0.290340213,0.139350514,0.0460606925,0.421047604,0.164809522
14,-0.349082611,-0.156337743,-0.588871174,-0.441904982,0.0695388728,-0.0743359842,0.0204850027,-0.0025679129,-0.0340770112,-0.00802242831,-0.0768841826,0.168674418,0.124635154,0.362417268,0.4268479,0.260203258,0.489610158,0.452151668,0.383727821,0.581657793,0.47169436,0.271091049,0.543521308,0.275672658,-0.0900852857,0.12705398,0.329428046,0.0793374367,-0.0111868543,0.0286032117,0.383347694,0.453179893,0.519770007
15,-0.397432815,-0.295270755,-0.327488005,-0.382499424,0.0596499239,-0.098941829,-0.199463382,-0.0944545302,0.0726667473,-0.029768772,0.0816530197,0.199625126,-0.0690230257,0.354584568,0.109237476,0.220160439,0.155851117,0.0797737378,0.329678074,0.524917074,0.36280935,0.43001823,0.257369295,0.269916605,0.063812064,0.364288881,0.303861641,0.142728874,0.173065593,0.227281981,0.142656457,-0.0945417704,0.600953883
16,-0.138536616,0.0763466762,-0.114083199,-0.196017965,-0.222574002,-0.175384242,-0.101154654,0.0613027916,-0.0881989518,-0.23920696,-0.079434354,0.0868208303,0.505404965,0.156898711,0.0862363319,0.208358489,0.168280142,0.464331313,0.252025077,0.493843505,0.373230162,0.248974372,0.354556245,0.240226688,0.24685978,0.482688904,0.160385686,0.142392856,0.15076471,0.17550417,0.469674173,0.451979117,0.217342941
17,-0.398539542,-0.356684405,-0.298136096,-0.479251193,-0.297004611,-0.186354273,-0.025967993,-0.0752942338,-0.123202083,-0.101424129,-0.0777486557,0.0184023524,-0.261672889,-0.0822665181,0.0122846943,0.175620633,-0.0100029693,0.102289815,0.435403135,0.460829525,0.178975232,0.443070492,0.235369579,0.161092135,0.283902195,0.0458875718,0.126697087,-0.104072333,0.140646837,0.177073624,0.292881619,0.364558093,0.584027198
18,-0.55642824,-0.336226068,-0.169361864,-0.297566072,-0.126006331,-0.030389303,-0.161979996,-0.118861366,-0.150749571,-0.324579711,0.105761342,-0.0931819361,0.190634849,0.245401297,0.143588193,0.314761976,0.514470675,0.288675218,0.277491147,0.214033927,0.35308917,0.444506617,0.0635336751,0.50438295,0.0854835057,0.279539894,0.209351345,0.171056617,0.101152701,0.3565004,0.116667398,0.553165626,0.40473385
19,-0.473830633,-0.410076202,-0.282640488,-0.289933997,-0.3275254,-0.250549598,-0.110856992,0.00955366935,0.274745283,0.0515638224,-0.136905797,-0.0822690124,-0.0770294718,-0.0281879497,-0.207093101,-0.0269565428,-0.170830163,0.0693347131,0.0944295055,0.242390096,0.221435225,0.0753995674,0.290737681,0.323090125,0.320761265,-0.0124977959,0.433006035,0.149775008,0.375028318,0.14966761,0.0637814121,0.204661269,0.40385275
20,-0.532221254,-0.467106102,-0.197477385,-0.386352748,-0.27299349,-0.322347784,-0.140392871,-0.123752692,-0.058282738,-0.103921239,-0.105202514,-0.0570856382,-0.0895519605,-0.291998864,0.0379242518,0.251444963,-0.01303925,-0.091477384,0.136364757,0.0973421523,0.245117985,0.160930634,0.0975178518,0.115430065,0.384159963,0.25063216,-0.0206343265,0.246711575,0.112796706,0.108265382,0.390774478,0.448364994,0.373968829
21,-0.480339433,-0.3449486,-0.224729539,-0.158188372,-0.0589476891,-0.105460977,-0.370097656,-0.116599584,-0.178079341,0.0235491987,0.0388316219,-0.110812113,-0.167057493,-0.119455904,0.102153576,0.141101687,-0.0414492772,0.0964193666,0.210841221,-0.00131461548,0.22928704,-0.0262122103,0.28490957,0.220790531,-0.185528185,0.184151418,0.29524541,0.258696283,0.0890804331,0.344920646,0.142584272,0.234221076,0.249420705
22,-0.27511302,-0.448296806,-0.5004114,-0.307710192,-0.303161811,-0.0270617774,-0.0117468308,-0.239691879,0.00503610297,-0.352397607,0.0973574485,-0.18309173,-0.103050579,-0.326516273,0.00180894429,-0.276949355,-0.00687887256,-0.141844015,-0.0459822685,0.123658006,0.236847701,-0.00392035449,0.040219033,0.0708856534,0.169045119,0.121502331,0.107365122,-0.186046728,-0.0207620624,0.385896546,0.274229483,0.114957978,0.285439381
23,-0.574938567,-0.62274508,-0.765815186,0.147322654,-0.220073839,-0.474042859,-0.00649506148,0.049551574,-0.0221545472,-0.0079408411,0.023810129,-0.309946824,-0.0871864418,-0.00858002269,0.163544313,-0.0785921751,-0.0709175422,-0.130020375,-0.168526945,0.141367051,0.137856067,0.175636089,-0.0469201013,0.185572763,-0.0827225701,0.203084696,0.169803553,0.10440984,0.21720643,0.199147266,0.436561674,0.417821171,0.270533715
24,-0.516294201,-0.232984437,-0.536327265,-0.246103143,-0.30100615,-0.101582174,0.0154333501,0.0808880398,-0.0415960731,0.117597587,-0.0411153319,-0.213156249,-0.0882192212,-0.0318077525,-0.0592218185,0.015294239,-0.0642777843,-0.142216116,-0.172997322,-0.0170669242,-0.0762331098,0.180059202,0.399484162,0.230437518,0.0670742566,-0.0271930151,0.218437957,0.1208969,0.0424972344,0.109616626,0.254281502,0.492120377,0.253658412
25,-0.14783753,-0.236301536,-0.112350121,-0.25762551,-0.0961380536,-0.133244731,-0.0881815792,-0.108265195,-0.0859101076,0.0440456294,0.0120513126,-0.155623015,0.132344052,-0.138338378,-0.202650656,-0.0452779821,-0.116386511,-0.120981993,0.0203688945,0.0365707673,-0.189336702,-0.260671393,0.0335336012,0.113487254,0.0377166635,0.0499524392,0.166780051,0.179193465,0.143037168,0.233490471,0.368464537,0.150802594,0.492067832
26,-0.159737019,-0.457948938,-0.260851415,-0.379679829,-0.233551392,0.087539908,0.130158639,0.132708229,0.263728119,0.00708545617,0.160198317,-0.0971586295,0.10304061,-0.248986058,-0.171246245,0.0125978034,-0.0596010081,-0.20162094,-0.00536336356,-0.236020514,0.113463366,-0.0491004372,0.145561953,-0.355484871,0.272319814,0.0245933016,0.120407681,-0.000245193907,0.28130128,0.0464665757,0.215271818,0.18914578,0.184036846
27,-0.167316891,-0.104364918,0.0884812099,0.13064534,0.0395105345,-0.200839772,0.0245360671,0.0114061959,-0.111479418,0.233009757,0.247295258,0.0943743495,-0.239513535,-0.087079468,-0.331166944,-0.0371623134,-0.0709435669,0.082979752,-0.214515514,-0.221750906,0.238472327,0.0157864681,-0.154161084,0.0576031215,0.0390316877,0.136830893,0.0930121441,0.219638104,0.137405721,0.269090588,-0.0226810309,-0.0184896536,0.180548233
28,-0.159079725,-0.189853331,0.0218783189,0.0106623746,0.14742369,-0.0755178422,0.00496607057,0.308323056,0.238641328,0.125060652,-0.0245845842,0.100749139,0.0806039638,-0.207089384,-0.00425666208,-0.367125272,-0.251402939,-0.243529633,0.112227537,-0.142012311,-0.175136382,-0.249913529,-0.198933169,0.0449682618,-0.0509439747,0.049533151,0.139647047,0.0868148541,0.00206008087,-0.0664153467,0.138040863,0.178759202,0.206275465
29,-0.0895788107,0.0594917435,-0.106069674,0.206691909,-0.0844263869,0.182209021,0.290406222,0.391515528,0.430048564,0.158144875,0.147866464,-0.150710702,-0.232159277,-0.0964061492,-0.0490627877,-0.301951285,-0.368709774,-0.371055134,-0.0935896773,-0.326275148,-0.013723658,0.0521117629,0.0610327952,0.0485687865,0.00842082422,0.163693277,-0.025398929,0.303638906,-0.12772788,-0.037085734,0.213552856,0.303016919,0.305323699
30,0.163280734,0.113445004,0.169068885,0.395567719,0.210657404,0.228541571,0.167059308,0.766502246,0.221987643,0.360671042,0.15748754,0.0556573806,0.134061132,-0.180921827,-0.103964941,-0.00524470911,0.0509825301,-0.323292734,-0.120638943,-0.446737862,0.0404528763,0.0903392684,-0.397015631,0.205465327,-0.0421282394,0.0610613286,0.210649815,-0.0370541029,0.263202403,0.102927179,0.0239320465,0.207400238,0.0326628431
31,0.203128838,0.120068095,0.587476017,0.00374128676,0.605638622,0.692041645,0.359628682,0.624339822,0.425314019,0.475005779,0.13546802,0.521455007,0.0666321141,0.289225218,-0.0862302707,-0.0610561019,-0.405185231,-0.257171402,-0.412227087,-0.557617771,-0.21823495,0.0751507561,-0.313644225,0.152976452,-0.126416744,0.0924873535,0.0307743222,-0.141544283,0.356599143,-0.176684351,-0.0773712001,0.187365507,0.341030829
32,0.301804739,0.340583412,0.551580124,0.689686325,0.344318418,0.422050359,0.77712788,0.669701993,0.516072256,0.653331216,0.526296982,0.154300671,0.0854660141,0.120135971,-0.0502470455,0.164760061,-0.335040719,-0.100721486,-0.210872713,0.0145021958,-0.115904709,-0.203613514,-0.176263136,-0.112739464,0.0937758785,0.112421602,-0.263063728,0.0960523637,-0.144540299,-0.112299455,0.016519044,0.091677696,-0.00909700422
33,0.443290825,0.449095326,0.16645526,0.612984819,0.728082107,0.800488083,0.838288757,0.803437789,0.88856705,0.693092873,0.586456931,0.417339262,0.512911052,0.174435008,0.147031403,-0.140708006,-0.37364438,-0.254266693,-0.243491687,-0.276960886,-0.25210981,-0.179610058,-0.157259864,-0.18937973,0.0824676099,-0.166605826,0.12610744,-0.0178585485,-0.0928348296,0.00168017135,0.0295603341,0.200577245,0.114122274
34,0.533899339,0.719317259,0.648488958,0.771463825,1.03351814,0.79409201,1.07243839,1.13387767,0.93134239,1.08550988,0.596884111,0.717839401,0.526194373,0.325276368,0.144624439,-0.0716800526,-0.162965832,-0.308488475,-0.312535926,0.0559230219,-0.215542144,-0.19934465,-0.0368041518,-0.273756734,-0.145810441,-0.0168045302,-0.0581769824,-0.297337958,-0.00661890236,0.0719567523,-0.114074625,-0.134461809,0.0179328024
35,0.748639967,0.67062768,0.940747789,0.942915663,1.08078445,1.11671593,1.18574361,1.04262234,1.09784531,1.07250831,1.11984205,0.907867631,0.776225187,0.537413957,0.401001708,0.175111699,0.106287053,-0.0893870971,-0.0389525794,-0.156920868,-0.270259729,-0.325357295,-0.301764812,-0.0303061415,-0.260372135,-0.0683881431,-0.0501988608,-0.230769536,-0.0935297811,0.101902923,-0.380112028,0.0978152748,-0.0145326244
36,0.759378833,0.697184794,0.983580404,1.10235269,1.10403441,1.27264253,1.42229348,1.45164794,1.47035292,1.5160023,1.25665862,0.989833193,0.818636433,0.673759254,0.378088757,0.279627351,0.012313267,-0.377615576,-0.1961024,-0.305105609,-0.0541665301,-0.106127806,-0.309610074,-0.355527768,-0.07761194,-0.144047162,-0.0140295302,-0.166328486,-0.0503308674,0.112855498,-0.105351374,-0.0713477717,-0.155576325
37,0.894731619,1.07191021,1.21607694,1.23041498,1.40067274,1.64464538,1.5004312,1.54844947,1.61734807,1.04336244,1.56913335,0.992462625,1.29489463,0.769838557,0.649460576,0.481336293,0.231292884,-0.124379754,-0.049673332,-0.198482323,0.0502272464,-0.271853264,-0.0383824173,-0.280036063,0.00764500066,-0.0393813814,-0.125537487,-0.10436397,0.224376313,-0.187610724,-0.114413914,0.0810049348,-0.209425818
38,0.829797311,1.22956737,1.08385706,1.29796032,1.3817679,1.80076612,1.95866424,1.73232582,1.75076727,1.67870446,1.48196943,1.4509569,1.08931246,0.976697531,0.820404263,0.598073093,0.0620587212,0.134439699,0.0417767881,-0.152005634,-0.169571186,0.0450476827,0.0822507443,0.0693789087,-0.0726421226,0.112280066,-0.313459587,0.0300709247,0.0543440113,-0.203802297,-0.264417527,-0.174870619,-0.0424457242
39,1.10862813,1.27717307,1.32080511,1.65577821,1.48331765,1.76319811,1.84724737,1.85749331,1.88798523,1.78789426,1.71741728,1.65368326,1.36179553,1.34553244,0.881939013,0.722102146,0.501648865,-0.0415482735,0.115444168,-0.0706598146,-0.279651892,-0.166162134,-0.167029172,-0.112961484,-0.127076225,0.190011755,-0.0760462451,-0.00818006824,-0.0791928862,0.000815738103,-0.0313499643,-0.0394284038,-0.143031472
40,1.30372114,1.32918711,1.39419979,1.45955973,1.63765312,1.89150228,1.95595515,2.24900376,1.81244335,2.14804809,1.97832841,2.10321396,1.39241752,1.41250378,0.956351916,0.690332892,0.719095698,0.358019385,0.16099166,0.105745468,-0.0220390624,-0.403615779,-0.356022113,-0.101509575,0.229061711,-0.157150931,-0.060820288,-0.0610367276,-0.120117349,0.0136394047,-0.445307622,0.16897462,-0.106425711
41,0.965043179,1.19588137,1.33549982,1.66417706,1.78921325,2.06478111,1.68274049,2.0651918,2.48746404,2.48633494,2.25295704,1.79382291,1.87156474,1.57553935,1.14711273,1.00785092,0.798366603,0.753756915,0.200984772,0.122515052,-0.0958673833,-0.160144168,-0.20949791,-0.130750977,-0.101447572,-0.0468182413,-0.0817730649,-0.186832728,-0.256837308,-0.204416566,-0.134062247,0.0413915873,-0.421199939
42,1.18381638,0.99194556,1.47788591,1.50315507,1.77499992,2.11947879,2.42497425,2.41853763,2.45700864,2.49215575,2.40526103,2.21878056,2.15421856,1.91305686,1.4327846,1.12310505,0.935317968,0.489325277,0.220312287,0.0561116829,0.147793133,0.0910828392,0.0302899697,-0.103605839,-0.235311389,-0.178116184,-0.171212474,-0.0327447749,-0.0573080085,-0.293289783,-0.154764384,-0.189611141,-0.316316708
43,1.05891718,1.3917754,1.33366052,1.54163003,1.48690753,1.95161269,2.33822802,2.56807335,2.72489173,2.39699939,2.34957682,2.26770789,2.20890797,1.88660928,1.47863987,1.02158965,0.872608383,0.794957565,0.535452989,0.197071059,0.290398279,-0.149137643,-0.306862324,-0.0131701713,-0.235957333,0.207222953,-0.153799771,-0.0565225841,0.107809014,-0.316898235,-0.0632915128,-0.0451611666,-0.403819646
44,1.11417256,1.15620961,1.60206948,1.66522228,1.84633013,1.88487458,2.34386448,2.2604716,2.5010452,2.51431606,2.74795566,2.41632399,2.18026995,1.91801917,1.81577486,1.45194269,1.16045424,0.67056918,0.433430517,0.72995248,0.212082203,0.322313665,-0.0652616424,-0.310476651,-0.145804103,0.131646974,-0.351335577,-0.0266467531,-0.110848574,0.0385104667,-0.0892145494,-0.0674133698,-0.355962259
45,1.06428493,1.58284932,1.49897811,1.88272767,1.81768374,2.09931751,2.08736063,2.37198416,2.39957676,2.41144302,2.41751941,2.39421948,2.31307576,1.99398706,2.06802741,1.57815026,1.39549407,1.07797045,0.355066062,0.426187656,0.178501397,0.166555246,0.254000819,-0.0913968585,-0.0422115204,0.026672298,0.139784249,-0.0800937505,-0.279107911,0.0891469611,-0.106089075,-0.198071024,-0.445538976
46,0.99099367,1.3127089,1.33438836,1.54501257,1.80083751,1.96178831,2.06761497,2.37653071,2.34704354,2.49014574,2.70061364,2.62414229,2.26234966,2.28236591,2.08112741,1.73697185,1.07572642,1.26927481,1.02960616,0.339569074,0.448561945,0.26649875,-0.0291408976,0.207602097,0.00485603205,0.191703526,-0.253342771,-0.142644261,-0.291827505,-0.257005937,-0.208800334,-0.290539858,-0.241139464
47,0.969598458,1.17452418,1.35120155,1.56333653,1.75982639,1.88963372,2.37500136,2.56800416,2.3770521,2.8476023,2.82004478,2.36591028,2.41852612,2.24958387,2.09665823,1.72424562,1.41927124,1.0451039,0.98853748,0.579816326,0.311509349,0.551768022,0.26268815,-0.103266843,0.00403850171,-0.0878304369,-0.143911657,-0.150719899,-0.101506984,-0.030630832,-0.2897858,-0.211887927,-0.431664315
48,1.06919382,1.29967106,1.06650874,1.71879795,1.58838444,1.92702559,2.00320565,2.1451642,2.24323253,2.39475718,2.32540267,2.4404782,2.53020682,2.28115604,2.14498215,1.87978141,1.63388746,1.12132628,1.11787648,0.796409346,0.505404353,0.422326644,0.275150804,0.13421203,-0.248063785,0.0565346708,0.182947828,-0.0133464211,-0.145542142,0.0341333646,-0.313976343,-0.513754965,-0.298862014
49,0.958393882,0.879874582,1.29048185,1.6027572,1.57227395,1.70223827,1.68954164,2.09145204,2.29698047,2.35491329,2.59389315,2.57106362,2.36467482,2.1623722,2.03896882,2.08005355,1.62596721,1.42839764,1.14313584,0.830901474,0.455141282,0.33727014,0.179185903,0.0211299223,0.213398225,-0.209199222,-0.251051919,-0.0691169574,-0.322178552,-0.0364221695,0.00222244286,-0.505541993,-0.144229648
50,0.800319159,0.911460023,1.20647722,1.31177606,1.44030096,1.57033784,1.75416042,2.03991188,2.15344195,2.1920956,2.47771511,2.51777067,2.35189179,2.22040463,2.10196886,1.89629461,1.47050661,1.36157602,1.0175537,0.892439991,0.691359995,0.510450755,0.437005523,0.171228328,0.13440406,-0.0455432845,0.167601005,-0.100217739,-0.134352317,-0.17501153,-0.162136425,-0.287678399,-0.288938988
51,0.589824905,0.751294358,1.2376906,1.07711161,1.63325624,1.47603736,1.76195089,1.57134668,1.96692973,1.88328706,2.17632415,2.13811374,2.51631121,2.32074055,1.83244429,1.69000446,1.65946565,1.24398119,0.954787571,0.919558524,0.671387499,0.475694262,0.347729791,0.201022833,-0.115304299,0.160493067,-0.0606235636,-0.00842788932,-0.230030406,0.0418427111,-0.067823608,-0.171217193,-0.345502615
52,0.889938568,0.866083372,0.793742367,0.935912609,1.14236235,1.01241184,1.55239621,1.55176321,2.12660939,1.92525445,2.08537106,1.86397393,2.17580473,1.88737452,2.06600489,1.84156264,1.73850367,1.25152504,0.908345961,1.01130069,0.590421398,0.48753947,0.229483722,0.395238069,0.0638764626,0.0323180865,0.115851445,-0.0384149989,-0.356514588,-0.155363907,-0.347112107,-0.432795778,-0.492234179
53,0.860605642,0.916764097,0.988907848,1.04309847,1.2051891,1.33535758,1.28897776,1.40603927,1.45197859,1.69596531,2.06565002,1.75993685,2.12491268,1.79119044,2.00129075,1.58232208,1.71114778,1.34201634,0.884934858,0.945981385,0.674044395,0.447823613,0.324347129,0.170919851,0.044343842,0.200663077,-0.133685898,-0.0149071207,0.041786173,-0.224225044,-0.372751259,-0.115941473,-0.478928548
54,0.723504016,1.11380316,1.04288261,0.961443609,0.927454241,0.870523528,1.16793639,1.32705037,1.162947,1.61032238,1.35561062,1.71349479,1.63586975,1.97786969,1.74533648,1.5392696,1.48408687,1.15900654,0.853079563,0.879940811,0.564430497,0.206898685,0.330898314,0.445147647,0.185186695,0.0391442439,0.112455176,0.0365767591,-0.191240161,-0.0934661632,0.0534034252,-0.530593157,-0.121474044
55,0.829601898,0.607772617,0.672168836,0.884332137,0.772658567,0.599225798,1.24896007,1.11851429,1.37723626,1.32229645,1.3848717,1.54968906,1.50680023,1.73163364,1.6102688,1.72677018,1.41012579,1.14366397,1.0810899,0.727116295,0.585510568,0.489468532,0.729801154,0.158967351,-0.0600183234,0.00047701098,0.0574258074,-0.269457285,0.151407009,-0.118829203,-0.171331333,-0.301489525,-0.0779134697
56,0.482280115,0.629487455,0.614963963,0.844667317,1.02569513,0.786178783,0.881510453,1.08767428,0.966264351,1.08942327,1.10040418,1.52123076,1.39117565,1.50267895,1.5814339,1.45080306,1.28471207,1.30840449,1.03142813,0.786586721,0.543795007,0.557699499,0.139162091,0.262690934,0.272960758,0.175881058,0.140251742,0.0301885972,-0.13510509,-0.0853832275,-0.0239255568,-0.115057812,0.0117371656
57,0.102532132,0.772011217,0.718337987,0.636299691,0.767949124,0.85470332,0.743131354,0.798954043,0.777592783,1.0304491,1.20165934,1.40296103,1.23963834,1.32276672,1.15740992,1.32538204,0.991435189,1.05972823,0.981869886,0.699600201,0.773849733,0.453985122,0.328202151,0.240016443,0.0814678148,0.24454465,0.32755001,-0.117061874,-0.0592242445,-0.0393322143,-0.125868305,-0.326437323,-0.513463558
58,0.339459826,0.368964685,0.55843039,0.387990611,0.62070426,0.456811497,0.648241091,0.615570155,0.731528544,0.817730103,0.778541381,0.896076735,0.939272179,1.3136379,1.08227217,1.24565085,0.982309218,1.10455962,0.921992652,0.596502665,0.542964488,0.557115528,0.234609763,0.549338005,0.133682626,-0.0826469815,0.0240112538,-0.00221364323,0.145604527,-0.527166093,-0.292406862,-0.0487032498,-0.26771824
59,0.842830997,0.519946408,0.484528988,0.488273523,0.423345244,0.545114172,0.614512254,0.443841768,0.539099443,0.738192031,0.966073029,0.69094748,0.51810015,1.04931824,0.90000269,1.00527626,0.931109367,0.888211135,0.956008043,0.733353212,0.505931246,0.439212058,0.506272651,0.297379502,-0.2388768,-0.0340565733,-0.0909096922,-0.17655754,0.153694502,-0.208221214,-0.292822602,0.262515715,-0.232785571
60,0.583935718,0.135339294,0.432541195,0.52187262,0.668509707,0.610612915,0.45189706,0.647147453,0.609682549,0.409382396,0.676681382,0.575351851,0.683646737,1.05778264,1.04714772,0.55459502,0.682794623,1.09932089,0.816046295,0.373732911,0.222186594,0.314165295,0.10497957,-0.149131885,-0.0156319884,0.100638525,-0.131826162,-0.0587570142,-0.0204688464,-0.231305015,-0.105176836,0.0459276791,-0.454379285
61,0.266545387,0.314046061,0.333379163,0.305779981,0.376080609,0.457026106,0.548374233,0.445332166,0.407906406,0.316207305,0.487108352,0.725448954,0.7160939,0.664930498,0.63969892,0.636950093,0.432682452,0.668756178,0.406970766,0.431513633,0.325360999,0.418627514,0.314850578,0.479705994,0.176413942,0.0987585427,-0.107809835,-0.0833819662,-0.109598475,-0.0553758964,-0.060143215,-0.178076123,-0.230737359
62,0.661984578,0.536229403,0.249546959,0.469057475,0.0924791193,0.4488393,0.373525164,0.645278213,0.186186556,0.430689534,0.389935478,0.540251611,0.375169422,0.687268845,0.418821258,0.859452496,0.769101053,0.120181099,0.617387962,0.650775666,0.452430904,0.200792667,0.497650487,0.0984749089,0.130263787,0.107658763,-0.151635813,-0.194265024,-0.103942767,-0.0673218655,0.0293710918,0.0526272761,-0.223848928
63,0.244288838,0.259860181,0.128947612,0.360492674,0.00362883925,0.204856985,0.287042502,0.319213839,0.0322170991,0.245344622,0.185148963,0.179248443,0.428758906,0.0932910085,0.300351875,0.448837108,0.710014043,0.488418027,0.516196112,0.0916051985,0.360485488,0.155152162,0.206207634,-0.000733102775,0.185145407,0.395697279,-0.0696683505,-0.0278734655,-0.0816505195,-0.284140772,-0.268297703,-0.246010811,-0.0567465725
64,0.195003721,-0.163586102,0.430875411,0.00142224689,0.036695182,-0.0537195968,0.221941088,0.00115305522,-0.0516090756,-0.0948861808,0.153626899,0.135474682,0.162142132,0.226601782,0.309749741,0.321264441,0.464579977,0.373917176,0.174665497,0.285368312,0.205472164,0.22480178,-0.0584684431,-0.0711013981,0.0141886649,-0.104038507,0.0185783106,-0.241356313,-0.145580363,-0.144939859,-0.298143136,-0.114042604,0.02152566
65,0.150659834,-0.0894132316,0.182150779,-0.0120914175,-0.0356007182,0.0754114365,0.0920765918,0.344270834,-0.100773514,-0.000665268732,-0.121866325,-0.201709756,0.0285325752,-0.111764117,-0.00591429823,0.155313761,0.132716097,0.164305709,0.347326412,0.213075637,0.206203838,0.0843424895,-0.0382264701,-0.0405671516,-0.151638853,-0.261064832,-0.0557256098,-0.248390701,0.0377593319,-0.0192655499,0.223407348,-0.149280258,-0.228290414
66,-0.160927024,-0.164477276,0.131745072,-0.195988875,0.0453796017,-0.0404570119,-0.294083396,-0.153865004,0.159449685,-0.208592286,-0.300693891,-0.288754848,-0.365089764,-0.473946835,0.0666462358,-0.341639764,-0.278725887,0.280343265,-0.0469156418,0.0265312621,-0.060724966,0.139480652,-0.112033656,-0.169640147,-0.247516165,-0.39051365,-0.115934365,-0.279001312,-0.34930525,-0.452354704,0.0474223797,0.00715153405,-0.0278037601
67,0.134868951,0.115766501,-0.00684101183,0.103196815,0.189299199,-0.139648493,-0.312652958,-0.257696555,-0.301979454,-0.295605428,-0.534106154,-0.602642033,-0.487008581,-0.235907999,-0.317234521,-0.254658749,-0.250834906,-0.17419476,-0.311077555,-0.132356634,-0.0523192157,-0.222266246,-0.0596431041,-0.270194165,-0.13427214,-0.138891883,-0.252304676,-0.377249314,-0.356492194,-0.00655623285,0.164349682,-0.177358899,-0.0264742051
68,-0.160542478,-0.230107325,-0.242082169,-0.346149935,-0.0649711706,-0.0310227744,-0.266574761,-0.308868536,-0.317571619,-0.387483192,-0.596636156,-0.503872004,-0.492410815,-0.367036653,-0.397213403,-0.4600014,-0.200242223,-0.136575038,-0.502145667,-0.201994652,-0.338322389,-0.213022209,-0.173430155,-0.303970874,-0.0409425213,-0.376531166,-0.406760144,-0.159402569,-0.00113207707,-0.286543759,-0.0620601376,0.0271770519,0.143340643
69,-0.303330896,-0.110846828,-0.331169918,-0.275570856,-0.170268397,-0.492677196,-0.622242086,-0.602609825,-0.742724437,-0.775969629,-1.05638688,-0.46600726,-0.442285543,-0.770586739,-0.804364715,-0.432954766,-0.44964299,-0.273217861,-0.356793815,-0.159037737,-0.223520029,-0.361122752,-0.392683012,-0.514724021,-0.411797087,-0.106469792,-0.379589685,-0.419877339,-0.106815252,-0.210144126,-0.113475183,-0.0546379878,0.294610407
70,-0.31211305,-0.315047986,-0.273993799,-0.353656572,-0.299069038,-0.6419843,-0.649467187,-0.608737943,-0.647138028,-0.938262612,-0.983798884,-0.95056898,-0.706689362,-0.853601043,-0.563543211,-0.919273705,-0.60505731,-0.720564928,-0.479297147,-0.479619783,-0.598839315,-0.668913017,-0.326297162,-0.479033635,-0.454031259,-0.493975007,-0.278871182,-0.161635904,-0.0138771413,-0.216568078,0.209333272,0.0311835674,0.169215543
71,-0.24074916,-0.652000625,-0.277010902,-0.608088804,-0.688707594,-0.741795047,-0.632274478,-0.791640467,-0.959395368,-0.905472668,-0.990392799,-1.14156076,-1.00556086,-0.747702288,-1.16729257,-0.604760615,-0.587974783,-0.447242375,-0.657227437,-0.778525492,-0.460126507,-0.2562483,-0.518134823,-0.632500264,-0.505412014,-0.357524857,-0.0928686861,-0.155144619,-0.199274241,0.146855466,-0.119820366,0.196298758,0.0573996034
72,-0.629912783,-0.439028999,-0.485474391,-0.758455577,-0.624807394,-0.802373154,-0.621933804,-0.9717515,-0.874664008,-1.13576885,-1.41942994,-1.20325631,-0.985118636,-1.25381005,-1.17695492,-1.01076251,-0.967471366,-0.770171649,-0.712646408,-0.601264446,-0.773254535,-0.3614296,-0.447985526,-0.458729063,-0.149985893,-0.302903871,-0.148801592,-0.25331005,-0.0885845958,-0.196901475,0.0921824845,-0.231861677,-0.114265187
73,-0.729552976,-0.683168081,-0.697453684,-0.688907461,-1.011438,-1.07837149,-0.930782235,-0.956017647,-1.02596697,-1.25267233,-1.46108209,-1.26328283,-1.426354,-1.30563242,-1.57260301,-1.36950944,-1.53949392,-1.00169746,-0.94116426,-0.725986573,-0.772193906,-0.869208348,-0.39122617,-0.674183905,-0.588753921,-0.282392676,-0.511315812,-0.325431632,-0.218772634,0.223075144,-0.0470789159,-0.232029783,0.0917352336
74,-0.915855718,-0.763172674,-1.03270738,-0.913267363,-0.943084959,-0.850907061,-1.18240294,-1.26099108,-1.39491634,-1.32385743,-1.59834586,-1.6439367,-1.46689612,-1.63878451,-1.62124542,-1.39351896,-1.4852096,-1.07479958,-1.12178178,-1.01868611,-1.040497,-0.848291023,-0.513652173,-0.684957932,-0.534990598,-0.476669208,-0.316487724,-0.223977698,-0.278493963,-0.116925845,-0.0265644544,0.00176721439,0.214531976
75,-0.752454627,-0.774534607,-0.864991454,-0.983874065,-1.0452678,-1.05554613,-1.41099681,-1.44827781,-1.56363001,-1.80571286,-1.72521013,-1.80858725,-1.76713121,-1.80145168,-1.69962782,-1.38896828,-1.36641447,-1.16026669,-1.18243296,-1.15470696,-0.753130817,-0.708193757,-0.603191324,-0.71866898,-0.642101322,-0.415280282,-0.207182721,-0.399305784,-0.205871765,0.018962809,0.104288134,0.129338431,0.149491153
76,-0.706415702,-1.11710847,-1.16421152,-1.29235538,-1.20475325,-1.37144378,-1.44938218,-1.70767304,-1.62464979,-1.59799081,-2.05786215,-2.07628591,-2.19765589,-1.84080774,-1.84175696,-1.88432836,-1.58514812,-1.37059201,-1.46879693,-1.14527638,-0.966125245,-0.813725406,-0.514906128,-0.5376778,-0.530489575,-0.728875933,-0.195679168,-0.189960763,-0.32838612,-0.0332690123,-0.0933685533,0.301520596,0.00522715491
77,-1.2681228,-1.25393776,-1.11616497,-1.25003933,-1.40443625,-1.43734289,-1.63026871,-1.93177177,-2.05333222,-1.91795422,-1.8636123,-2.08011337,-1.94495361,-1.89969822,-1.97342396,-1.83319269,-1.87130523,-1.58386526,-1.18591567,-1.16009748,-1.12467578,-0.771830236,-0.815818514,-0.772727298,-0.605810422,-0.405886847,-0.240241633,-0.13665225,-0.0540178283,-0.263384364,-0.0174619366,0.200615025,0.226880651
78,-1.15471369,-1.43138547,-1.26154511,-1.46792837,-1.43441551,-1.89913806,-1.86529469,-2.17162292,-1.67757525,-1.91065982,-1.9936992,-1.94824396,-1.93281735,-2.22454644,-2.02903345,-2.01651698,-1.66400092,-1.31333323,-1.42780364,-1.33271953,-0.850832295,-0.859188239,-1.03112097,-0.801093462,-0.532266767,-0.244146203,-0.610152859,-0.283418392,-0.131913316,-0.125119643,-0.12629772,0.225192481,0.304316094
79,-1.19670739,-1.40652043,-1.3165729,-1.63942734,-1.72766914,-1.9222203,-1.67126719,-1.6943219,-1.86820336,-1.95150332,-2.18485379,-2.24146532,-2.25529033,-2.18966279,-2.06002005,-1.57460891,-1.90789318,-1.8076531,-1.72320407,-1.09970552,-1.19138667,-0.666300137,-0.699435703,-0.483828618,-0.664898279,-0.521272618,-0.365638968,-0.504559221,-0.208412075,-0.16656609,0.0533711368,0.332027255,0.319427527
80,-1.33438408,-1.51823875,-1.44173662,-1.52544448,-1.9071328,-1.55728488,-1.92070557,-2.10237974,-2.08856959,-2.0173932,-2.0890032,-2.44534711,-2.28463237,-2.22652752,-2.37766035,-1.98677518,-1.85139968,-1.84749731,-1.25780227,-1.30985915,-1.09350692,-1.07491437,-0.837871092,-0.6094377,-0.786567563,-0.523925943,-0.262829529,-0.483503443,-0.0477474761,0.136355627,0.126251681,0.019256513,-0.0326256251
81,-1.42615784,-1.54001499,-1.78381254,-1.99763248,-1.8771494,-1.748232,-2.03952003,-2.26290902,-2.11622983,-2.06250947,-2.32061752,-2.24021752,-2.20292443,-2.30527739,-1.77470847,-2.22423208,-1.91461197,-1.5235731,-1.38998349,-1.39072947,-1.05239863,-0.62464044,-0.869710909,-0.379893992,-0.889783013,-0.259129192,-0.276662214,-0.234448652,0.0490697762,-0.0138465284,-0.177776654,0.23466503,0.496720673
82,-1.38807992,-1.6504951,-1.81257703,-1.81780506,-1.8178651,-2.13162201,-2.09072816,-2.29652498,-2.1063107,-2.31442777,-2.20636124,-2.2315648,-2.25587463,-2.24708407,-2.04226336,-2.24312764,-1.94379153,-1.81181737,-1.59369681,-1.3053609,-0.996999913,-1.01350959,-0.658694021,-0.631128567,-0.362548568,-0.693170196,-0.149026152,-0.268423027,-0.307276918,0.0858089534,0.372817805,0.0278792613,0.305895731
83,-1.31651801,-1.58926765,-1.60437326,-1.70198873,-2.15219465,-1.81496099,-2.20308591,-2.09204262,-2.17777507,-2.29607375,-2.61556562,-2.28989129,-2.33961624,-2.29372818,-2.10874844,-1.75011005,-2.0659206,-1.72594455,-1.41967127,-1.2102511,-0.92570336,-0.975351334,-0.578628115,-0.672827232,-0.553096525,-0.0885413878,-0.146589227,-0.19849757,0.112476704,-0.444571003,0.0612636916,0.0812988267,0.286855437
84,-1.48252691,-1.53898967,-1.59409226,-1.85918526,-1.73952818,-2.08751162,-2.23928432,-2.17081163,-2.0597619,-2.23386806,-2.22161704,-2.23648732,-2.37267087,-2.2214294,-2.35242614,-1.85691177,-1.83997037,-1.53065792,-1.4582406,-1.07059714,-1.11190321,-0.97147276,-0.72193635,-0.685872058,-0.402461164,-0.256711691,-0.195805303,-0.0756457955,-0.164271008,0.26776397,-0.00378117883,-0.116405653,0.108011053
85,-1.53220618,-1.87724353,-2.03891135,-1.67909521,-1.771054,-2.14620945,-2.2235477,-2.04417898,-2.18865855,-2.07203115,-2.2061986,-2.178066,-2.25059104,-2.05426933,-2.05290071,-1.76448254,-1.7222047,-1.45274435,-1.35960667,-1.34395724,-0.84630303,-0.682827043,-0.667769206,-0.659984686,-0.638918796,-0.378805599,-0.213579709,-0.138507671,-0.056170321,-0.1211273,-0.208608294,0.333767321,0.0890026787
86,-1.62239601,-1.51790554,-1.55969328,-1.55032187,-1.74513675,-1.89893114,-2.1834625,-1.87693038,-2.37225008,-2.12329675,-2.25529725,-2.15328725,-2.26182492,-2.13549124,-1.98761342,-2.00735639,-1.76074315,-1.34915213,-1.10371495,-0.998078038,-0.894053715,-0.709364072,-0.730060906,-0.367957796,-0.231211681,-0.0255438349,-0.360959581,-0.150521793,-0.1560648,-0.13671965,-0.138558658,0.273400851,0.109647513
87,-1.31362389,-1.77088002,-1.86238792,-1.69288655,-2.00262328,-1.83568232,-1.90409586,-1.95353864,-1.8566091,-2.07974811,-1.93361888,-2.01225839,-1.93793471,-1.83693956,-1.97694402,-1.76578458,-1.6472602,-1.16343778,-1.15181198,-1.21984004,-0.967094532,-0.559158453,-0.636332529,-0.506590431,-0.413539127,-0.307171229,-0.18360916,-0.082082535,0.122108806,0.0752092746,0.0776292794,0.198959186,0.342790687
88,-1.16009979,-1.34726485,-1.70308351,-1.63685528,-1.41456688,-1.70307708,-1.93550104,-1.956967,-1.65168665,-1.8432583,-1.92894556,-1.8578879,-1.71712608,-1.7775812,-1.8207594,-1.4809169,-1.36906604,-1.42422357,-1.30087117,-1.199663,-0.744982222,-0.590543241,-0.535712462,-0.440933595,-0.275458229,-0.311513815,-0.0523546199,0.0782417684,-0.0109049028,0.0175530943,0.154570865,0.294147657,-0.00114702212
89,-1.34745095,-1.4046084,-1.37964985,-1.47812666,-1.51764947,-1.73509621,-2.00560013,-1.87247406,-1.74777955,-1.69005586,-1.68923642,-2.08502358,-1.93012363,-1.48721315,-1.57054382,-1.37189068,-1.66174084,-1.1532921,-1.37423805,-1.05052002,-0.817636019,-0.607748328,-0.529896406,-0.285665084,-0.0692602025,-0.0953554973,-0.196335523,-0.0895910095,0.269645958,-0.128332368,0.0760967564,0.0771926535,0.366981795
90,-1.37626748,-1.15473855,-1.43880162,-1.69545464,-1.66292376,-1.47414846,-1.75644672,-1.40982462,-1.59878915,-1.43481304,-1.64362945,-1.67348864,-1.54949091,-1.60707824,-1.31016798,-1.47990088,-1.28606073,-1.24079729,-0.96405111,-0.862936399,-0.927736876,-0.658410291,-0.375076804,-0.361805049,-0.0727417565,0.12645169,0.122436625,0.0111697585,-0.149763683,-0.103441145,0.0535960413,0.251345797,0.185991974
91,-1.21009182,-1.17307829,-1.54649112,-1.61649276,-1.41538337,-1.4114981,-1.45033483,-1.60685513,-1.67695082,-1.23544944,-1.52460521,-1.59157692,-1.50124443,-1.29449546,-1.20345988,-1.24930827,-1.21690812,-1.32624433,-1.07367661,-0.680466663,-0.671164723,-0.562445725,-0.306285022,-0.2309505,-0.491474221,-0.0842903326,-0.297887237,-0.198482821,-0.254175945,-0.0911737437,-0.0918769994,-0.0467577345,0.0764987453
92,-1.13615321,-1.18678516,-1.16076384,-1.21445656,-1.43465493,-1.23308214,-1.37804286,-1.62646667,-1.12946496,-1.48113902,-1.29142869,-1.35073936,-1.49356818,-1.12285816,-1.31386057,-1.24713522,-1.12175579,-1.18533475,-0.857290358,-0.775379117,-0.690270317,-0.544654022,-0.634996294,-0.162446492,0.0250049989,-0.253428472,-0.0874176905,-0.220036205,-0.241958178,-0.171564885,-0.0316638734,0.14805865,0.111138633
93,-0.909522267,-1.20056012,-1.24994722,-1.17313837,-1.19047208,-1.05273462,-1.14709605,-1.23133988,-1.33191671,-1.1618058,-0.931358219,-1.14898008,-1.35859806,-1.01872304,-1.2011069,-1.10852772,-1.36473552,-0.625215558,-0.639578624,-0.992682894,-0.370071074,-0.796536878,-0.260083314,-0.509127281,-0.339774675,-0.0839188877,-0.270274626,-0.150641805,-0.0470592852,-0.145689151,-0.0609026781,-0.179459986,0.287145448
94,-0.939673134,-0.874858469,-0.927854559,-1.01996012,-1.12942962,-1.2201255,-0.845687893,-1.02160631,-1.03073466,-0.921379319,-1.05162607,-1.07753119,-1.13677076,-0.919873022,-1.00550507,-0.97208357,-1.0531539,-0.809022255,-0.829501856,-0.489842755,-0.473195602,-0.534461242,-0.387185345,-0.448718925,-0.363598275,-0.214446429,-0.00322805335,-0.373487792,-0.22767885,0.0114481506,0.0487933221,0.000426832774,0.0742602368
95,-0.699532447,-0.83727031,-0.841445184,-1.14526913,-1.02056237,-0.683479935,-0.933584488,-0.731628423,-0.731965343,-1.1070952,-1.01243177,-1.03718159,-0.908475915,-0.975583386,-1.11736768,-1.0401815,-0.897426385,-0.900385163,-0.858459483,-0.54325031,-0.466997595,-0.647043609,-0.641257589,-0.318778879,-0.365946396,-0.39995786,-0.0777836609,-0.0665617908,0.0804233709,-0.105555206,-0.0423241214,0.24428849,-0.0987962607
96,-0.653263447,-0.810684035,-0.818680735,-0.661070428,-0.653013892,-0.778963016,-0.720757798,-0.727218655,-0.712200721,-0.861105759,-0.907649594,-0.76209635,-0.755621704,-0.846868262,-0.793938442,-0.743831079,-0.821411475,-0.756070248,-0.9148704,-0.557980588,-0.578275117,-0.418610143,-0.337339139,-0.417860363,-0.333206176,-0.172454729,-0.0469319509,-0.173284153,0.172873721,-0.0491213548,0.130680398,0.00338596231,0.0470393172
97,-0.47503855,-0.577981547,-0.709318308,-0.883968189,-0.839395215,-0.72581141,-0.550167007,-0.665699338,-0.56541391,-0.852178147,-0.679800495,-0.804111305,-0.496182395,-0.852104593,-0.796200312,-0.800295531,-0.618022799,-0.782909887,-0.760889444,-0.52431419,-0.714555328,-0.133052357,-0.634474639,-0.266015273,-0.24823964,-0.0781280171,0.00563429796,-0.0671535278,-0.0748770463,-0.212450678,0.0141961462,0.0511213364,-0.100684538
98,-0.484676359,-0.322762906,-0.618954394,-0.495129641,-0.782392227,-0.680604892,-0.596686811,-0.476170779,-0.63580484,-0.484666972,-0.503958285,-0.475205867,-0.589522339,-0.450165629,-0.656421031,-0.619865979,-0.731085124,-0.863937586,-0.391748469,-0.50730604,-0.516071268,-0.465314019,-0.527533422,-0.222929749,-0.440033688,-0.125340725,-0.221498977,0.03545784,-0.272916738,-0.221953093,-0.179662693,-0.279864754,-0.143718691
99,-0.164432688,-0.522138113,-0.404949572,-0.349482582,-0.436135328,-0.315946364,-0.405306856,-0.219635436,-0.583776226,-0.338659823,-0.556250929,-0.388389565,-0.504576178,-0.318392052,-0.500799512,-0.536067558,-0.552869286,-0.567902669,-0.374113936,-0.650346187,-0.460011161,-0.33281607,-0.57272979,-0.15599331,-0.0589888832,-0.263145695,-0.249796263,-0.384933439,-0.00229683381,-0.0550505825,-0.159311447,-0.144961826,-0.264722072
100,-0.171220698,-0.422137875,-0.297729522,-0.104023743,-0.464141758,-0.364874049,-0.448616487,-0.462872828,-0.398115728,-0.386169462,-0.130038833,-0.172746915,-0.414036582,-0.49334343,-0.320856932,-0.607884571,-0.624371795,-0.504146573,-0.512704446,-0.641990278,-0.562948771,-0.750581022,-0.161894051,-0.351092258,-0.193513127,-0.0352992398,-0.106713662,-0.372016598,0.183310022,-0.192564041,-0.164207752,-0.0946773757,-0.256870167
101,-0.188099077,-0.273747042,-0.202031477,-0.348070406,-0.348558059,-0.11762553,-0.472502403,-0.284997041,-0.562749806,-0.247030439,-0.388817096,-0.0246327927,-0.487091125,-0.106109758,-0.360014344,-0.374523036,-0.406077763,-0.415792604,-0.461038408,-0.667543781,-0.622229764,-0.435324625,-0.451926478,-0.38709436,-0.346165829,-0.254448664,-0.224210371,0.21204878,0.0221404843,-0.0598393398,-0.124381178,-0.0918179298,0.0260458715
102,-0.0905369221,-0.0592554965,-0.0526200821,-0.437775738,-0.0929316677,-0.397893759,-0.357521212,-0.322149397,-0.474286034,-0.196774585,-0.657226762,-0.0622615241,-0.311426615,-0.389572792,-0.350665281,-0.449608418,-0.558997173,-0.473435234,-0.362961416,-0.390834021,-0.630982107,-0.896875292,-0.0804344841,-0.254615333,-0.317382017,-0.0678042128,-0.0992617808,-0.157803609,-0.0345754239,-0.0637874677,-0.201661327,-0.104475479,-0.118422393
103,-0.0759234541,-0.168112293,-0.176293654,-0.252411046,-0.0276159343,-0.0649915247,-0.211651869,-0.0599042743,-0.0740712158,-0.165177314,-0.0726728583,-0.229246696,-0.21876997,-0.278214415,-0.632405949,-0.485456412,-0.384079485,-0.0623853207,-0.395568237,-0.395578455,-0.430449214,-0.312129241,-0.259458649,-0.293341619,-0.257028137,0.0795528057,-0.304379758,-0.268810365,-0.0894174971,0.0861396197,-0.404227924,-0.297821486,-0.0822870669
104,0.0221705008,-0.0185024894,0.209687699,0.0678277951,-0.140621901,0.0969208608,0.0565277746,-0.243574536,-0.247173897,-0.208222136,-0.110676722,-0.331577311,-0.117782058,-0.441783017,-0.308289348,-0.679903996,-0.645663922,-0.529278758,-0.453941142,-0.328471998,-0.499669243,-0.200591078,-0.153322327,-0.372942402,-0.0582986526,-0.274095458,0.0673313569,-0.181370661,-0.190211673,-0.264656231,-0.290349253,-0.122464552,-0.267735737
105,0.450644014,0.195272885,0.0448679852,0.0881986618,0.217210603,-0.116923364,-0.155163032,-0.0514229955,-0.262113453,-0.126408654,-0.0459279834,0.0202799565,-0.112416572,-0.120624558,-0.0965751538,-0.721118143,-0.237118182,-0.449777387,-0.287753296,-0.356129699,-0.364621338,-0.284443299,-0.202776131,-0.243492192,-0.259999094,-0.0560818381,-0.270023392,-0.0925557819,0.0152133221,0.0255208406,-0.269688503,-0.289686982,-0.414568479
106,0.278253773,0.250935019,0.202091431,0.0398460371,0.322149346,0.219237048,-0.0299214688,0.111054317,-0.225544755,0.0989208427,-0.0471725722,-0.0855808296,-0.0885746338,-0.181747615,-0.35963049,-0.318490882,-0.289847985,-0.357006033,-0.47505762,-0.388600292,-0.479620305,-0.37044769,-0.352685721,-0.154283501,-0.0879244734,-0.266729926,-0.221530733,-0.172587057,-0.335566368,0.0426505572,-0.153588005,-0.391457702,-0.453316307
107,0.335705646,0.309096857,0.24684893,0.198543975,-0.00314683038,-0.0767387515,0.123748532,-0.0658703772,0.105840833,0.0972485181,-0.164741388,-0.0646499026,-0.0888852702,0.124045258,-0.354397981,-0.302853648,-0.105551115,-0.580428314,-0.481816014,-0.484756637,-0.330921167,-0.483907733,-0.518720708,-0.337620234,-0.580025484,-0.174274802,-0.166702821,-0.249716989,-0.10258892,-0.228809264,-0.454883291,-0.307747384,-0.352285477
108,0.245530394,0.21629024,0.0966001294,0.0539401725,0.0462848211,-0.0980605527,0.03251539,0.269237282,0.122633626,-0.172101018,0.144904738,0.00110601292,-0.228348213,-0.119868012,-0.250445608,-0.221229879,-0.427141472,-0.354300051,-0.584339966,-0.301093071,-0.459451851,-0.537832574,-0.168625306,0.0205704098,-0.294045075,-0.18075246,-0.0957155439,-0.255325948,-0.117671619,-0.184602462,0.123321473,0.0354534194,-0.451601463
109,0.128217674,0.464911367,0.157017497,0.363810518,0.136691497,-0.172665209,0.116166298,-0.0386988549,-0.141382281,0.0999971885,0.0127073114,0.191564614,0.0118446131,0.0782756054,0.163649895,-0.237650646,-0.0806584454,-0.223463641,-0.431511214,-0.32636221,-0.535816836,-0.160785158,-0.285081913,-0.209887251,-0.240326732,-0.0118270371,0.0318984849,-0.00783517542,-0.405790918,-0.298567672,0.0599858258,-0.260542726,-0.295828199
110,0.123721271,0.630006874,0.205940791,0.333687357,0.177439702,-0.148797455,-0.0550312314,0.1134999,0.0111898502,0.0563667026,0.276204766,-0.0248938678,-0.0632133446,0.152667022,-0.0402099176,0.0167365032,-0.115899512,-0.268331514,-0.41050933,-0.183666104,-0.368225386,-0.329514774,-0.363019907,-0.283552614,-0.382409126,-0.113982061,-0.202058497,-0.230590152,-0.0397902711,-0.293398658,-0.217843661,-0.354525962,-0.208701672
111,0.470426462,0.65904549,0.550293787,0.110408717,0.205976927,0.412957608,0.0544729074,0.121394137,0.306803877,0.109345589,-0.117895008,0.162003329,0.151467285,-0.00960600031,0.0941190277,-0.264922392,-0.0661796697,-0.205075499,-0.0789310943,-0.24662022,-0.33349505,-0.184994149,-0.317149552,-0.515999613,-0.281931517,-0.315523039,-0.0929088063,-0.298717204,-0.177840609,-0.31362461,0.130770682,-0.280165671,-0.240925081
112,0.509555745,0.40980773,0.43678136,0.372577871,0.122978315,0.179903938,0.278789406,0.206676148,-0.135194344,-0.206202966,0.289324821,0.0509405192,-0.097606813,-0.0428702038,0.11686626,0.0250051436,-0.0429269013,-0.0255045197,-0.419846026,-0.176507109,-0.165454629,-0.11176652,-0.270621607,-0.345946815,-0.239064044,-0.215140444,-0.200785577,-0.337235402,-0.170709896,-0.108279631,-0.426636613,-0.617943175,-0.502833282
113,0.612739879,0.486557821,0.465925623,0.413348156,0.175705355,0.489626987,0.304585297,0.177221752,-0.0995784803,0.0352730733,0.100153485,0.0814047004,0.162846715,0.106000397,0.0563778859,0.25002493,0.15478381,0.010938209,-0.152698377,-0.169508256,-0.215414032,-0.294268828,-0.138437376,-0.295583734,-0.249465616,0.117099962,-0.23881186,-0.110818787,-0.219003663,-0.156197289,-0.208925579,-0.365541219,-0.290778414
114,0.59221691,0.352038584,0.33375514,0.217214741,0.298065648,0.381850686,0.324412079,0.121682533,-0.0319589808,0.223701933,-0.106350283,0.0632784095,0.0605099172,-0.207624391,0.042084462,0.225656497,-0.0490401743,0.00490690547,0.0110067719,-0.11696994,-0.041493261,-0.0433314663,-0.250748706,0.0232280163,-0.0203981974,-0.461975818,-0.35848636,-0.17179061,-0.192588063,-0.401666184,-0.269600159,-0.15904838,-0.285954104
115,0.425434987,0.609439283,0.153156069,0.579770499,0.390254327,0.27291764,0.059027861,0.116210108,0.123280323,0.0128490032,0.109570398,0.287365719,0.234775415,0.222937101,-0.194986465,0.120114074,0.27695987,0.344826871,-0.0368716292,0.00694750172,-0.0949443211,-0.13252029,0.111296917,-0.0735428231,0.105278836,-0.0124992065,-0.0506286754,-0.0970691682,-0.0651546314,-0.0723094146,-0.341099635,-0.273462283,-0.411908034
116,0.411024737,0.557497029,0.418377272,0.363703968,0.201499202,0.292481628,0.267055027,0.131631281,0.224548823,-0.0109537151,-0.085295341,0.48441298,0.238916412,-0.0546711193,0.272410574,0.256962503,0.202361617,0.407095073,0.0312728365,-0.177272388,-0.053390785,0.0928875974,0.122327133,-0.205768476,0.0405788784,-0.0363004983,-0.101311248,0.0528531651,-0.278450114,-0.394075053,-0.0429435399,-0.207335719,-0.251512063
117,0.280285267,0.341632707,0.488749054,0.457480788,0.2917343,0.366345218,0.266718703,0.270839994,0.244735701,0.167428986,0.00146821669,0.0162825136,0.39052764,0.341177829,-0.100546351,0.402225069,0.315991287,0.203850118,0.156967653,0.148781238,0.0538015383,-0.192689981,-0.00221492698,-0.0137913312,-0.0302367286,-0.140601573,-0.116923691,-0.155603526,-0.297418778,-0.0833826881,-0.0172481396,-0.195141804,-0.508155646
118,0.398876187,0.620688115,0.324049591,0.566460776,0.0543606247,0.240029359,0.0476992832,0.172216444,0.30049489,0.162104575,-0.0810125291,0.17868658,0.362846106,0.0497887046,0.276724151,0.352290553,0.286206754,0.042555655,0.0590689006,0.0949397726,0.13459774,-0.240843236,-0.0295076269,0.153808598,0.0755676061,-0.274149359,-0.238976652,-0.0838579598,-0.139359429,-0.0192542992,-0.172332294,-0.256892532,-0.158001387
119,0.452829922,0.410586529,0.0279889561,0.369165906,0.431856549,0.308872964,0.10689802,-0.113117935,0.225753379,-0.0373443578,0.258245017,0.076412755,0.291769337,0.22841424,0.181397126,0.130124769,0.296225063,0.0387164976,-0.00160671903,0.183276002,0.446092319,-0.0967140457,0.00295246349,0.0619644685,-0.0576124024,-0.141015097,0.0209532674,-0.141326271,-0.320354904,-0.0565700374,0.0154403112,-0.0943120016,-0.283416353
120,0.259354474,0.530787374,0.203811716,0.454416358,0.327352409,0.0872247956,0.303512447,0.265879864,0.184879225,0.231471907,-0.0213937049,0.322638112,0.410197656,0.24407955,0.368429876,0.368332369,0.429462318,0.147167935,0.186139267,0.0730540152,0.243638478,0.356394476,0.181496525,0.24133573,-0.0263552995,-0.014612228,0.0124054553,-0.0491292634,-0.0246397221,-0.193528627,-0.0980407066,-0.125349313,-0.234260091
""",
"""Day,Z0,Z5,Z10,Z15,Z20,Z25,Z30,Z35,Z40,Z45,Z50,Z55,Z60,Z65,Z70,Z75,Z80,Z85,Z90,Z95,Z100,Z105,Z110,Z115,Z120,Z125,Z130,Z135,Z140,Z145,Z150,Z155,Z160
0,-0.0618198112,-0.163660586,-0.275352243,-0.344221578,-0.3133494,-0.354998748,-0.138315728,-0.0956366136,-0.161843513,-0.243010827,-0.27472328,0.113942686,-0.307302026,-0.205257322,-0.44522407,-0.550455696,-0.501322122,-0.663393276,-0.335017518,-0.558275634,-0.419202219,-0.325061336,-0.287207154,-0.176515927,-0.196178908,-0.0326951615,-0.119340611,-0.292725333,-0.277344426,-0.0506294444,-0.0982253531,-0.0194300693,-0.0455319401
1,0.0948321483,0.261865187,0.0553772105,-0.400492933,-0.0550114617,-0.254106457,0.0772791151,-0.102350844,-0.18624467,-0.103150094,-0.309865971,-0.0484241309,-0.229548219,-0.289993207,-0.505938338,-0.51115277,-0.530877127,-0.466435308,-0.549626745,-0.474179664,-0.507396329,-0.403412901,-0.135688775,-0.197288619,-0.111268371,-0.126485432,-0.158895927,-0.151617885,0.161969667,-0.152056956,-0.124916955,-0.143182405,0.0902134793
2,-0.258023682,-0.254722672,-0.0633509818,0.0158983332,0.0156781788,-0.376995304,-0.145475716,-0.0220779526,-0.180375981,-0.222192612,-0.166596458,-0.14462639,-0.186663178,-0.325396735,-0.710840371,-0.47076959,-0.737494451,-0.397355015,-0.641363994,-0.396491901,-0.422336223,-0.424328596,-0.31561061,-0.37089152,-0.482276757,-0.236334437,-0.0714092355,0.051787507,-0.112771613,-0.0583443664,-0.0912543991,-0.179852919,0.151918205
3,0.102542351,-0.0908120296,0.196080597,-0.0718212949,-0.123420548,-0.190756867,0.00284689842,0.117260859,-0.0551928932,-0.144251007,-0.0889031434,-0.0779135242,-0.331453201,-0.300829598,-0.381762309,-0.469584804,-0.251064568,-0.431465903,-0.596802221,-0.393405958,-0.511956484,-0.261025372,-0.385596978,-0.319257505,-0.263208518,0.0136742146,-0.19052505,-0.337259413,-0.0412668844,-0.452290524,-0.258806961,-0.329646692,-0.249693982
4,0.308658715,0.116765466,-0.0281333445,-0.100657359,-0.15200192,0.170415067,-0.0586023887,-0.320775858,0.0208678211,-0.165713225,-0.313978172,0.00913750705,-0.180647141,-0.0224790186,-0.0514614583,-0.0899088962,-0.738033996,-0.486587612,-0.379088824,-0.187057689,-0.456353666,-0.376858378,-0.386315931,-0.292781866,-0.157249823,-0.270301878,-0.16419334,-0.211556909,-0.250648462,0.128744508,-0.309813718,-0.428140196,-0.188629404
5,0.231067542,-0.0679513299,0.0689614251,0.117146345,-0.101624824,-0.0786803963,-0.0986964263,-0.260569151,0.0868356659,-0.0461100714,0.0164835654,-0.18985176,-0.142567205,-0.222418848,-0.0707215994,-0.363332374,-0.327476919,-0.421668848,-0.480663785,-0.483430854,-0.361228348,-0.292227825,-0.189329849,-0.381503713,-0.450891717,-0.0943710067,-0.316807655,-0.130911164,-0.0178923944,-0.354312506,0.0353802438,0.0691325555,-0.0394040072
6,0.542277537,0.0951937829,0.215118897,0.105213513,0.092842411,-0.101375793,0.069826042,-0.199982817,0.0551124137,-0.287203729,-0.152428789,-0.074244063,-0.0916267912,-0.0676925754,-0.282265649,-0.155286085,-0.208965958,-0.375919861,-0.18440707,-0.304552801,-0.562350214,-0.342180688,-0.379722394,-0.130211917,-0.152783125,-0.221665359,-0.205512296,-0.293985522,-0.0841285427,-0.135422919,-0.0240035622,-0.236869005,-0.287016988
7,0.306895724,0.397175208,0.136423889,0.030371501,-0.159980003,-0.14561417,0.0490529261,0.017495318,0.0493757319,0.0100307492,-0.00734275196,-0.193455309,-0.0908218841,-0.394944463,-0.282041586,-0.233472499,-0.326305609,-0.481197231,-0.275056111,-0.392105361,-0.696890254,-0.340139899,-0.339155742,0.0288540995,-0.316002688,-0.0225822371,-0.133645768,-0.0382182275,-0.228047937,-0.0209657391,-0.247038792,-0.0351284081,-0.341843526
8,0.357803314,0.25541498,0.275910617,-0.113454596,0.256154664,0.0295260133,0.210436812,-0.113662391,0.120073139,0.11568509,-0.158865045,-0.181369103,0.130020189,-0.110281301,-0.0188221126,-0.316467431,-0.177749274,-0.436673719,-0.339069353,-0.497601079,-0.156454823,-0.415203232,-0.409265673,-0.389976809,-0.205736801,-0.00155463636,-0.239484651,-0.140216983,-0.128666019,-0.0555967395,-0.249652555,-0.263310118,-0.224961133
9,0.32007418,0.225498558,0.130479784,0.163918659,0.0619860796,-0.0363486168,-0.19364936,0.0848222168,-0.0366806363,-0.0770770586,0.0296934145,-0.0288318907,-0.118962261,-0.239445296,-0.2790506,-0.463565359,-0.117720228,-0.230556462,-0.42546406,-0.464269526,-0.248703154,-0.365474092,-0.276765116,-0.268276095,-0.285472788,-0.426199625,-0.2056599,-0.277376131,-0.306388407,-0.29498052,-0.00602742945,-0.361674944,-0.311949915
10,0.368556332,0.117691256,0.554929468,0.386676319,0.331476072,0.268519021,-0.115711329,0.101254786,-0.104053578,0.185328467,0.194168991,-0.0861248104,0.130780401,0.0894917187,0.0572198949,-0.010252868,-0.340283082,-0.638747919,-0.29836461,-0.405636293,-0.482212589,-0.180225505,-0.183448504,-0.194844556,-0.152066289,-0.416308676,-0.127674364,-0.16406623,-0.0098671021,-0.304652106,-0.240824445,-0.283287551,-0.189712417
11,0.332214994,0.242621466,0.343490517,0.286042663,0.179123226,0.0217528045,-0.0554077161,0.0673177746,-0.000189211771,0.134473473,-0.15983468,-0.00683312015,-0.0849964702,0.31079155,0.0169161435,-0.332920659,-0.197857004,0.041859946,-0.194720491,-0.20595112,-0.413862125,-0.272941731,-0.2970736,-0.324856496,0.024124174,-0.258214095,-0.199325236,-0.0827580652,-0.0178109617,-0.0385965394,-0.423005096,-0.547791325,-0.543428075
12,0.448124392,0.494866337,0.584824109,0.633163577,-0.014547247,0.238823107,0.0496769089,0.0073074394,-0.0949416519,-0.0963262212,0.191398349,-0.0512319036,-0.125192614,0.044171893,-0.371982541,-0.26952619,-0.353601737,-0.385297268,-0.602186931,-0.248965671,-0.355036036,-0.121537036,-0.350020491,-0.20577519,-0.195669116,-0.291535429,-0.228683031,0.081179422,-0.29082801,-0.237724798,-0.0437250861,-0.376735169,-0.288873309
13,0.107764096,0.474015319,0.270334785,0.318118329,0.18406683,0.171538441,0.194552674,0.0902622338,0.0618813598,-0.236213913,0.0506004719,-0.0668447249,0.0387050385,0.162761718,0.187983862,0.0456299127,-0.0902485516,-0.28459746,0.00992403174,-0.26380663,-0.148031085,-0.321874133,-0.396405124,-0.145317479,-0.297937217,-0.075409618,-0.00419727082,-0.185835916,-0.374993793,-0.234843006,-0.269386128,-0.247742016,-0.355544329
14,0.537098121,0.444888546,0.28940549,0.477391909,0.30386077,0.201371757,0.377402989,0.308465254,0.100248632,-0.0635887061,-0.148958305,-0.0560802272,0.146319222,0.138248593,-0.150514097,0.0378465479,0.0168906498,-0.183976105,-0.162614251,-0.0413105464,0.0764343066,-0.0540365935,-0.16844128,-0.182623344,-0.29563884,-0.357049406,-0.224271759,-0.0414670876,-0.2154413,-0.20245946,-0.35331224,-0.412407655,-0.18958989
15,0.540424744,0.541994618,0.589339775,0.445988316,0.406428207,0.21683696,0.160973142,0.207110073,0.0858554993,0.138543022,0.0972184932,0.0881598847,0.0731473682,0.0277771092,-0.190929405,-0.185880595,-0.18906089,-0.102257544,-0.263770994,-0.254423214,0.0605552675,-0.173942244,-0.303158265,-0.0835395889,-0.161432413,-0.197862589,-0.119409686,0.0113490081,-0.0867850402,-0.41867365,-0.41810584,-0.445215689,-0.242305446
16,0.286461671,0.286421342,0.372338628,0.383591863,0.621556205,0.33946233,0.288514169,0.0719497877,-0.0529446036,0.0254430538,0.0692175345,0.241179512,0.0655630325,-0.0105383041,0.0664099265,-0.0309741582,0.0321749208,-0.157676175,-0.451243138,0.0163016203,-0.262447712,-0.0471274477,-0.057761966,-0.274086215,-0.102844931,-0.074444085,-0.275362789,-0.326782716,-0.276477766,-0.295730268,-0.176207895,-0.420608949,-0.513914903
17,0.48384005,0.52900411,0.395572946,0.454123726,0.505880657,-0.014108468,0.345683551,0.16933784,0.0892477035,0.120295381,0.110966887,0.107183188,0.0220356844,-0.0998311326,0.0163168547,0.165656493,-0.0565801268,0.13259077,0.0632249308,-0.195471835,-0.00284789292,-0.113431098,-0.299766485,-0.0379226247,-0.134949444,-0.239615994,-0.449703795,-0.0473355485,0.0579376525,-0.0306600385,-0.123565639,-0.222898832,-0.334690748
18,0.153918291,0.259085529,0.322262066,0.272237336,0.439519088,0.190245245,0.305511573,0.318714873,0.272320202,0.102457185,0.0357653032,0.102720735,0.0917462916,0.0206904348,0.106835282,0.0990192555,-0.0884780251,0.0590324664,0.245546712,0.142097381,-0.279731197,0.0312423357,0.060046379,-0.00241288022,0.0392585102,-0.106002714,0.0395594828,0.0719504018,-0.0256626108,-0.380517836,0.039553759,0.0357231103,-0.228057323
19,0.411240565,0.516723453,0.585735272,0.293981768,0.362228844,0.441809471,0.0283685955,0.355252159,0.0698951381,0.197906343,0.0386114428,-0.0815140131,0.0206832816,0.230063469,0.0754566785,0.0730656528,0.220630625,0.00780536876,-0.216765664,-0.179214476,0.192157882,-0.0775830243,-0.081383107,-0.0944760718,-0.207127441,-0.172337339,-0.100336472,-0.195082887,0.0337212391,0.00142027884,-0.430113676,-0.354152372,-0.454989985
20,0.426214387,0.598426466,0.346353545,0.457031692,0.229814958,0.251905103,-0.0137620981,0.210443198,0.168693342,0.0293747447,0.0968434503,0.460327928,-0.0349232145,0.337310181,0.0444593867,0.484221152,0.173547957,0.25965069,0.167495189,0.14081994,0.155748181,-0.00061940296,0.233461948,-0.0945515359,-0.20100616,0.120934533,0.110717452,-0.124018782,-0.2730343,-0.148737882,-0.0994359064,-0.204467176,-0.116948618
21,0.234186673,0.307339149,0.348867865,0.315388917,0.228373558,0.255306808,0.221090972,-0.073985516,0.0689673593,-0.0550770917,0.11178037,0.280684724,0.326749772,0.184752849,0.248286678,0.554696339,0.417391628,-0.0790637179,-0.0601257577,0.00212656619,0.271624917,0.0164555675,-0.138574855,0.0602609652,-0.128903519,-0.0267991888,-0.111578117,-0.286736506,-0.31691789,-0.190051593,-0.334631195,-0.0340727411,-0.182615831
22,0.375676069,0.0980649602,0.000445625183,0.375192296,0.126887523,0.205006776,0.0787011672,-0.00275403282,0.2351262,0.193869863,0.220671229,0.118092236,0.109890451,0.0647668668,0.244531397,0.414600483,0.0974726329,0.279457491,-0.327136058,0.349364979,0.0238271147,-0.152728749,0.0303414164,-0.291856702,-0.0120856758,-0.3481253,-0.0256806505,-0.138921215,-0.125996363,-0.0434614529,-0.0215698714,0.0376706583,-0.25111128
23,0.413348218,0.248609499,0.421835924,0.254502484,0.298655769,0.19106343,0.0246881373,0.0722323053,-0.046069944,0.0816628464,0.0421147212,0.0816819564,0.095484274,-0.0556232242,0.315058573,0.152099567,0.378896184,0.300585011,0.140332631,0.100926496,0.312595445,0.296567595,0.318006154,-0.0354992736,-0.0176092154,0.099192907,-0.239224279,-0.272496644,-0.0824007431,-0.130266442,0.0720430525,-0.0692515684,-0.279532079
24,0.263362561,0.587161917,0.110875213,0.324687064,0.0590390209,0.324441324,0.0696242325,-0.0217504808,-0.0911355216,0.2331445,0.208879591,0.0470493306,0.464427871,0.212726185,0.46528143,0.426221766,0.232870575,0.393627068,0.339365705,0.253427777,0.116111055,0.21691232,0.199851936,0.169309482,0.00473082814,0.00887536318,-0.0966976696,-0.288150402,-0.0659250591,0.166786591,-0.253719962,0.0305489183,0.0794102887
25,-0.0623794515,0.0380729608,0.137394769,0.122877389,0.101762116,-0.01743962,0.0542161565,0.191372263,0.044534198,-0.00509695239,0.368951911,0.0475361409,-0.0153221466,0.243604327,0.222185723,0.489493719,0.424604946,0.328584409,0.290559664,0.388484739,-0.000453987887,0.239419131,0.100018752,0.134620839,-0.0996292666,0.162163506,-0.232612227,-0.151856709,-0.00718450735,-0.0580502096,-0.0768380519,-0.17635203,-0.284905528
26,0.0741281083,0.183411881,0.0123224263,0.237207962,0.121424484,0.0377887971,0.0691448568,-0.0850525978,0.130527847,0.106071014,-0.0108247737,0.0746491034,0.0671230417,0.137228362,0.352924395,0.160086396,0.174820781,0.249485988,0.440925002,0.300875371,0.590194852,-0.0679007742,-0.0808360236,0.228149997,0.233770714,0.02892238,0.13919847,0.0334895518,0.0282549897,0.0380095925,-0.057003243,0.0867897501,-0.0437440645
27,-0.0869172557,-0.0177455198,0.0724430432,0.0841129035,0.0980285859,-0.0358102192,-0.175163886,-0.021377571,-0.07997476,-0.0246238649,0.134426618,0.0109599801,0.457123538,0.301857182,0.387795732,0.368610186,0.453636801,0.542296095,0.56264211,0.55126052,0.180368817,0.308585506,0.178292469,0.0826427624,0.243067225,0.16229874,0.142016349,-0.0744894495,0.0881564317,-0.286241599,-0.0800152623,-0.191303965,-0.283049842
28,-0.0688213044,-0.00227603262,-0.18355026,-0.152963219,-0.0121784096,-0.0416617726,0.102833147,-0.0788491096,-0.157150978,-0.246450416,0.052946121,-0.153480654,0.100278318,0.208740312,0.171223239,0.388484035,0.400845953,0.413485619,0.431009446,0.30871983,0.0965051435,0.298193612,0.344657087,0.200921881,0.112175546,-0.0373822807,0.114819452,-0.116515958,-0.250973841,0.0872137673,-0.0648504271,-0.120811545,0.0924801401
29,-0.136592927,-0.141694484,-0.148782388,-0.257873744,-0.0181119676,-0.232316908,-0.347972783,-0.0896401905,-0.331383992,-0.507168087,-0.196359494,0.0817748296,0.0500967192,0.133625729,-0.000295585038,0.324739352,0.152760734,0.451741276,0.11438542,0.598879554,0.441972658,0.0715246063,0.138519162,0.266921758,0.244302456,-0.00417387408,0.153927905,-0.00249808539,0.168576301,0.305326201,-0.0434257794,-0.101484783,0.00730986002
30,-0.40977444,-0.227960906,-0.413263845,-0.123788081,-0.342316392,-0.33145401,-0.294048346,-0.148787799,-0.273657457,-0.663388535,-0.156166435,-0.0782012575,0.230300546,0.117277058,0.0144194086,0.312357304,0.252523628,0.174569934,0.510104646,0.341944551,0.124942626,0.346215296,0.29991585,0.178363148,0.149130272,0.0973377819,-0.0921650543,0.166264722,0.0872521462,0.0202118419,0.00588055226,0.161914147,-0.0310935094
31,-0.163465048,-0.399096431,-0.4080286,-0.416930692,-0.264154606,-0.355341899,-0.322425752,-0.314146501,-0.457769897,-0.503903343,-0.467898713,-0.13286507,0.148231827,0.125560515,-0.0920042718,0.0892612137,0.293043832,0.412373936,0.447312759,0.330832392,0.263090929,0.258705534,0.371695611,0.177588204,0.365640931,0.387382393,0.0176801207,0.0548770813,0.0926325149,0.0114114203,-0.0343850358,-0.0947611468,0.103772323
32,-0.303395655,-0.314389649,-0.538143709,-0.442921847,-0.52690455,-0.391188953,-0.360516089,-0.39292455,-0.395011934,-0.493936152,-0.569815098,-0.219458996,-0.1088494,0.00195493208,-0.21181314,0.176206276,0.231786137,0.36048299,0.536054258,0.405155727,0.231752415,0.281892337,0.222790958,0.140845096,0.140974515,0.20259557,0.359237286,0.0390549734,0.0368274494,0.118810261,0.187944688,-0.0525107036,-0.0128767434
33,-0.65352182,-0.796905142,-0.872966148,-0.706280835,-0.815743072,-0.677558387,-0.82959971,-0.808511054,-0.619325679,-0.582558872,-0.367351255,-0.595478986,-0.236873949,-0.203138696,-0.0141836031,0.0585463112,0.40019024,0.133531135,0.426579782,0.404742808,0.276908264,0.49353381,0.406564628,0.304729406,0.0473750166,0.286187321,0.164057829,0.0684401456,0.021885122,0.0349743763,0.0583842804,0.26139544,0.0419937148
34,-0.747053006,-0.642385948,-0.626601539,-0.661958106,-0.756973538,-0.793763632,-0.948145393,-0.723839732,-0.793327994,-0.797728768,-0.821579428,-0.451631582,-0.489167778,-0.454400287,0.0975822397,0.0200540116,0.153344477,0.139896742,0.186611587,0.369948927,0.350600045,0.359272845,0.439374385,0.137191084,0.429567031,0.0235163427,0.117732881,0.051817591,0.178820951,0.162643031,0.108049556,0.41801379,0.015604969
35,-0.878129997,-1.11429984,-0.845385116,-1.03933599,-1.08713143,-0.85826305,-0.772490655,-0.97958947,-1.22102261,-0.737391798,-1.20771408,-0.663962525,-0.748488775,-0.571317688,-0.244251237,0.0308982785,0.192052502,0.211405187,0.204769315,0.324812668,0.112601464,0.350334572,0.0816581628,0.232711547,0.308180715,0.145009584,0.295792092,-0.151639355,0.23885049,-0.0774075654,0.100836464,0.286722622,0.11354852
36,-0.913619637,-1.14573164,-0.711465641,-1.14225466,-1.19897868,-1.00885406,-1.1327927,-1.18865169,-1.29101597,-1.09898042,-0.971997606,-0.774728112,-0.786934518,-0.742768118,-0.293833997,-0.355502553,0.02750716,0.00931817582,0.295493946,-0.0193867189,0.32982381,0.287937316,0.278721751,-0.0302152795,0.177418891,0.208840334,0.0484930637,0.00529913758,0.114121297,0.233196688,0.233889474,0.14780653,0.374204723
37,-0.907226395,-1.10762549,-1.12453124,-1.32779433,-1.16860012,-1.33767256,-1.23812865,-1.25992333,-1.39686523,-1.31425405,-1.15821892,-0.939422244,-0.948614908,-0.404572844,-0.59075093,-0.372956709,-0.154482242,0.176809201,0.228482833,0.477175225,0.157844823,0.400803237,0.237592976,0.311785469,0.0201004112,0.284716884,0.271821151,-0.0869228779,0.146178355,0.0769369022,0.0818429004,0.339356734,0.270626771
38,-1.25471203,-1.11157233,-1.48864818,-1.34856619,-1.45556473,-1.48672613,-1.47874789,-1.46084736,-1.5276333,-1.33573771,-1.17333125,-1.14840581,-1.02906126,-0.90108062,-0.647583223,-0.452612631,-0.153677772,-0.212514595,-0.0396583934,0.0225912369,0.0315170387,0.300172005,0.382363946,0.258445631,0.309703576,0.136005857,0.198006907,0.16769583,0.0304403664,0.155413067,0.0213008194,0.325551423,0.170263414
39,-1.05334801,-1.19001773,-1.42498931,-1.30985437,-1.43522548,-1.82048311,-1.726206,-1.82323783,-1.66428755,-1.64892638,-1.57496059,-1.58204384,-1.26828857,-0.860599283,-0.665867184,-0.573757355,-0.409781991,-0.176946359,-0.128793853,-0.0739374239,0.355479747,0.3050981,-0.00935013088,0.323084025,0.0512635887,0.448037256,0.284710355,0.210953689,0.128806822,0.205875054,0.365827128,0.403920785,0.195456099
40,-1.26081748,-1.35683413,-1.33869259,-1.51025517,-1.82353937,-1.65953665,-1.72753264,-1.72788072,-1.87392424,-1.94808245,-1.90829299,-1.67320349,-1.46598598,-1.32066804,-1.17184303,-0.718587535,-0.385482533,-0.482218982,-0.15693109,-0.0310767406,0.106833559,0.111306615,-0.162176681,0.239809011,0.555278868,0.297866886,0.0566684428,0.231858632,0.0635958314,0.42852709,0.427205701,0.243756826,0.362882728
41,-1.2623463,-1.39683008,-1.83483862,-1.5884208,-1.89420217,-1.91787886,-1.9472309,-2.08815087,-1.84094965,-1.9386871,-2.1283845,-1.86887081,-1.85737642,-1.35400098,-1.39667741,-0.875387675,-0.741706984,-0.374053251,-0.315311238,-0.099977628,0.178852006,0.0666271546,0.0449963978,0.0952078588,0.0702158814,0.241884021,0.0946625001,-0.0910546148,0.0680164719,0.313483713,0.348863075,0.0704666058,0.312730961
42,-1.5197073,-1.69994001,-1.49478764,-1.71027828,-1.82803935,-2.0286851,-1.93814638,-2.15909132,-2.18006193,-2.07369384,-1.93987939,-1.74301381,-1.73203943,-1.63341201,-1.46444041,-1.07308263,-0.91765165,-0.440893951,-0.406283378,-0.306705717,0.0937110257,-0.054573508,0.0713575094,0.172083406,0.209670029,0.0161535421,0.32684624,0.126825731,0.438940291,0.195635172,0.0283048632,0.188783103,0.395037853
43,-1.27874487,-1.52075607,-1.67736927,-1.91806979,-1.92945119,-2.13050389,-2.33408774,-1.97673921,-2.34382488,-2.21969796,-2.1973595,-2.02874998,-1.70369173,-1.64545806,-1.46943127,-1.07980248,-1.04528023,-0.760695375,-0.494869488,-0.217899238,0.0195897039,-0.347632151,0.136577942,-0.083246211,0.145476221,-0.101548103,-0.147008129,0.182591768,0.0099097959,0.113239484,0.303161493,0.407707989,0.257765991
44,-1.20496767,-1.58004851,-1.67566037,-1.8447442,-2.0812224,-1.94117194,-2.22407791,-2.6496365,-2.59694241,-2.43596154,-2.41905443,-2.32390665,-2.0137021,-1.76050054,-2.00101918,-1.21353869,-1.15247899,-0.680894828,-0.408119986,-0.505538035,-0.22493847,-0.22492374,0.161992488,-0.00573417798,0.0944819459,0.334560461,-0.262478199,0.679860261,0.241763275,0.227322815,0.206356154,0.24862547,0.494036812
45,-1.604777,-1.52564537,-1.83150226,-2.00919487,-2.02368428,-2.28043518,-2.43697245,-2.47336661,-2.54345302,-2.44447736,-2.39539367,-2.37100659,-2.30615474,-1.9512809,-1.84331324,-1.66981044,-1.34579786,-1.21094975,-0.82595148,-0.58930672,-0.0685060791,-0.190585095,-0.206819239,0.0916127859,0.0388834363,0.184360816,0.0632543096,0.394680523,0.266500854,-0.228764057,0.333873289,0.367508679,0.39061229
46,-1.12619985,-1.53991713,-1.8825725,-2.01070192,-2.17043175,-2.12903678,-2.37899646,-2.75823906,-2.66711773,-2.52544616,-2.71973781,-2.69682738,-2.23617343,-1.91092871,-1.948682,-1.87982394,-1.51062008,-1.12019127,-0.933926986,-0.742485469,-0.186298339,-0.361791373,-0.241203721,-0.213444279,-0.000892200751,-0.0530659514,0.171622629,0.247372278,0.097960197,0.216644213,0.334038254,0.290831004,0.447738758
47,-1.33198163,-1.43944946,-1.61775558,-1.94777969,-2.04355446,-2.16485466,-2.34676895,-2.60965451,-2.62206534,-2.69373193,-2.75587139,-2.51476286,-2.54542456,-2.31632191,-2.18854402,-1.69901749,-1.6658356,-1.1107128,-1.02558165,-0.788991007,-0.393023845,-0.449841799,-0.451465164,0.0104751059,-0.114223045,-0.0395544685,-0.200893141,-0.00395614335,0.111490992,0.0203526093,0.211233369,0.702293484,0.19963111
48,-0.966508722,-1.33952584,-1.55681331,-1.93831412,-2.08439279,-2.11035669,-2.41516814,-2.45426443,-2.56931947,-2.77397227,-2.78600594,-2.79701854,-2.659335,-2.24468959,-2.30980961,-2.10350263,-2.01797513,-1.23839394,-1.21570365,-0.865893004,-0.765355272,-0.295355034,-0.345424104,-0.0693314492,0.073813793,-0.20847513,0.149508921,-0.330957881,0.121263348,0.280746252,0.274725251,0.47996773,0.299277265
49,-0.995130788,-1.44574886,-1.40228592,-1.77466082,-2.05725349,-2.08704041,-2.41768424,-2.56797112,-2.56971288,-2.44865358,-2.70523833,-2.80602437,-2.7448724,-2.49811405,-2.1228908,-1.79564565,-1.86545703,-1.34047585,-1.40516444,-0.983436238,-0.734880334,-0.991923723,-0.288089883,-0.193790249,-0.203615005,-0.0625289128,-0.0795703376,-0.0530369113,0.0785001515,-0.164491465,0.0444114925,0.194223416,0.399140725
50,-1.29746164,-1.50599863,-1.61112028,-1.69707276,-1.84103173,-1.98668413,-2.22652233,-2.46525484,-2.30555527,-2.74103119,-2.62947941,-2.53973217,-2.80940839,-2.85743409,-2.3550914,-2.47375374,-2.10439911,-1.60611944,-1.49100648,-0.929769887,-0.697160473,-0.497219525,-0.363468542,-0.165758036,-0.26590884,-0.201239264,0.0866022233,0.0348588888,0.111186,0.00183690689,0.0865715341,0.196592421,0.303313265
51,-0.974134291,-1.15686212,-1.50797412,-1.7575286,-1.79778726,-2.07208947,-2.27177836,-2.30213496,-2.55374743,-2.4292003,-2.65033721,-2.69995794,-2.52388456,-2.60000433,-2.20374538,-2.33255819,-1.83172772,-1.80885574,-1.40829182,-1.15297455,-0.964231145,-0.794099911,-0.705127065,-0.373914009,-0.270573037,-0.0944809205,0.125101109,-0.0128809257,0.265763538,0.0649548795,0.0566319298,0.301839821,-0.164490516
52,-0.776874749,-1.07132702,-1.32132505,-1.59488837,-1.79686924,-1.75428843,-2.06495893,-2.36976344,-2.5543622,-2.37853766,-2.49407132,-2.3345982,-2.53962392,-2.46946702,-2.63530886,-2.27367823,-1.97425287,-1.71882296,-1.73852963,-0.938014358,-0.857115034,-0.867874667,-0.381586577,-0.424789302,-0.369653661,-0.258264753,-0.166455544,-0.170030112,-0.0722846521,0.187890761,0.07420252,0.0344139852,0.316580864
53,-0.873643402,-1.48669223,-1.20397075,-1.45251635,-1.60184285,-1.94897324,-2.00285234,-2.06201248,-2.15252461,-2.20462294,-2.38187117,-2.46844669,-2.54050825,-2.61105927,-2.3147218,-2.07383532,-1.81661108,-1.73699981,-1.37370167,-1.23108344,-1.06830945,-0.802830471,-0.405420755,-0.142260307,-0.0121991909,-0.303882098,-0.440858424,0.0196126963,0.0517791953,0.183778494,0.0785265599,0.453083615,0.264473117
54,-0.935000318,-1.07252093,-1.26470968,-1.0601705,-1.60333473,-1.72983202,-1.8993,-1.82095186,-2.05937729,-2.36883456,-2.4027014,-2.50349982,-2.21138835,-2.33380372,-2.06612886,-2.05088646,-2.00868769,-1.5858885,-1.47380427,-1.43231412,-0.920564217,-0.80262874,-0.423739277,-0.358397689,-0.228015907,-0.112405385,0.0388075946,-0.143428244,0.0136296818,-0.350282716,-0.161400327,0.198770604,0.0580883901
55,-0.753370415,-0.679342352,-1.13083066,-1.31603072,-1.22539818,-1.4748906,-1.78065926,-1.52952237,-2.08009352,-2.32549639,-2.41249245,-2.3607449,-2.43573079,-2.5190372,-2.19776221,-2.08654838,-1.83332916,-1.74322957,-1.59202924,-1.29103063,-1.10362292,-0.966057879,-0.608489603,-0.114891874,-0.0136831311,-0.326782349,-0.126166041,0.109552383,-0.199904498,0.0555009001,-0.0699554325,0.277633363,0.152865492
56,-0.583365957,-0.985422173,-0.727489449,-0.953412353,-1.12077488,-1.32871439,-1.43928703,-1.56004352,-1.76768215,-1.92519079,-1.82458168,-2.3489101,-2.1069602,-2.14430614,-2.12079594,-2.26326,-2.00192301,-1.78754849,-1.4132887,-1.21225061,-1.17593382,-0.936786768,-0.666605783,-0.389068533,-0.244174457,-0.245807982,-0.227186585,-0.0602627597,0.0336881468,-0.00689759991,-0.083440851,-0.0537612163,-0.059721079
57,-0.614643339,-0.680623392,-0.693290773,-0.878935665,-0.976875394,-1.08287821,-1.25412883,-1.43838708,-1.70795521,-1.61461298,-2.06225764,-1.83955436,-1.82051202,-1.8559122,-1.82778638,-2.13561054,-1.6416045,-1.74558035,-1.36744568,-1.40012193,-0.940535445,-0.955276683,-0.549306231,-0.643712402,-0.42681711,-0.261901504,0.148571941,0.181528203,-0.157693287,-0.0280141696,-0.0816553705,0.0579429917,0.265518676
58,-0.323291624,-0.490699823,-0.422675843,-0.750103286,-0.963717872,-1.45389489,-1.30621324,-1.28782233,-1.52999313,-1.35848086,-1.65195278,-1.65755739,-1.76761873,-1.81255522,-1.81379126,-1.86335227,-1.7527632,-1.52200567,-1.52975598,-1.33569585,-1.06431683,-0.789284934,-0.494221641,-0.360148864,-0.361530008,-0.161252878,-0.324013212,0.0745888625,0.0485581886,0.0177688775,0.0857604784,0.0423675436,0.0821853931
59,-0.252336035,-0.450829688,-0.680640718,-0.447461315,-0.690352782,-0.726041246,-1.05533277,-1.15010766,-1.34958868,-1.38556427,-1.69006823,-1.53510187,-1.48731703,-1.72374346,-1.61405199,-1.5859231,-1.65170557,-1.35287693,-1.29840674,-1.17206419,-0.978472653,-0.737084432,-0.855996199,-0.42325688,-0.158273233,-0.293768217,-0.0911758317,-0.0828582877,0.185691945,-0.0917108909,0.105079354,0.151794736,-0.0372344366
60,-0.308944011,-0.55566647,-0.393867097,-0.642020687,-0.720851465,-0.817328355,-0.813350401,-1.0997555,-1.15644489,-1.0531326,-1.31132208,-1.51708722,-1.26930526,-1.29500778,-1.60888604,-1.66503942,-1.47201916,-1.40528525,-1.07105828,-1.3702528,-0.838672922,-0.69318853,-0.478861236,-0.470840484,-0.238152905,-0.275282992,-0.190472275,-0.0285351011,-0.104953396,-0.111988399,0.152634708,-0.0713196407,0.0126394838
61,-0.297361299,-0.196173548,-0.209361746,-0.438420172,-0.514444732,-0.625831837,-0.478960343,-0.794872625,-0.803250835,-0.963498906,-1.05283734,-1.01883654,-1.25152514,-1.16881251,-1.35000992,-1.16415282,-1.55215724,-1.21481144,-1.06828423,-0.967808889,-0.771765212,-0.719951751,-0.201373772,-0.418763183,-0.212052978,-0.409114159,-0.134583699,-0.174027357,0.135863845,0.153604648,0.0304591408,0.130164535,-0.148323691
62,0.0119500329,-0.148367489,-0.0542400035,-0.217520401,-0.329052465,-0.567874426,-0.556792979,-0.595677055,-0.745731727,-0.830258429,-0.795607938,-0.699051613,-0.992714903,-1.10856479,-1.02457258,-1.12860502,-0.850536122,-1.03756622,-1.08633056,-0.763586702,-0.816969549,-0.580213691,-0.499522103,-0.448147571,-0.194226109,-0.105521508,0.0947951003,-0.00282563304,0.150580099,-0.19391874,-0.0590797862,-0.10201043,0.095805305
63,0.235324112,-0.14725595,0.0156950947,-0.345312426,-0.360673977,-0.400285664,-0.450706372,-0.479940115,-0.57169086,-0.482967509,-0.346362774,-0.51614837,-0.788146,-0.904511472,-1.11353438,-0.897463686,-0.993157365,-0.738971799,-0.662394044,-0.877951296,-0.555452228,-0.604426068,-0.324574132,0.0196313658,-0.219848123,-0.144005756,-0.0558684816,0.0354811958,-0.0887295999,0.227081595,0.0776502503,-0.187131338,-0.06453943
64,-0.0802392304,-0.0199370299,0.0255417754,-0.0990699286,-0.488529919,-0.115148634,-0.18991415,-0.308354723,-0.348010123,-0.211528309,-0.144590535,-0.427726371,-0.575610919,-0.564777034,-0.989408956,-0.669671438,-0.896110962,-0.830808471,-0.824137947,-0.437447616,-0.463241999,-0.089460504,-0.319831547,-0.538485705,-0.237597837,-0.106124423,-0.288525352,-0.0371280776,0.0846408948,-0.00120837375,-0.280160908,0.0319474464,-0.223679604
65,0.227111973,0.0893138996,0.0242968523,-0.214663649,0.167387431,-0.000348352488,0.0394342182,-0.217004143,0.137786294,-0.3657225,-0.354793564,-0.299739534,-0.381772794,-0.566724258,-0.471307061,-0.447191233,-0.650781038,-0.279693859,-0.221674344,-0.197691951,-0.263980435,0.0536647286,-0.376007022,-0.0986813322,-0.110762792,0.247711556,-0.0399349011,-0.17321878,-0.119537507,-0.0499251061,-0.0114113394,-0.0156068707,-0.105021202
66,0.296869987,0.237433198,0.204318506,0.277311655,0.199920726,0.301692385,0.0283433626,0.110842509,-0.130126298,0.0787052038,-0.0334136536,0.241821382,-0.0104387379,0.0894720669,-0.192900995,-0.318174429,-0.45772362,-0.150909782,-0.376110457,-0.381955221,-0.265133296,-0.0557606679,-0.22557911,-0.306000069,-0.0633355444,0.103114107,0.0473478554,0.14373838,0.0344284479,-0.066592995,-0.0939589805,-0.159807765,-0.292824113
67,0.208135945,0.38216743,0.274905697,0.388568359,0.0673241263,0.3463074,0.258109867,0.426131986,0.436553031,0.183060422,0.0599001825,0.16802709,0.100690667,0.084576953,0.201245283,-0.0766901258,-0.084006188,-0.219342648,-0.154025116,-0.33003904,0.146747744,-0.0538424049,-0.283819506,-0.308160335,0.0981080003,0.117589523,0.0356504756,0.13878199,0.201324354,-0.0120765079,-0.123552437,-0.254034348,-0.0197899225
68,0.471701725,0.605893933,0.356170085,0.471067424,0.166172633,0.44333939,0.279751033,0.520633435,0.607328479,0.62647247,0.374596529,0.60519462,0.487915845,0.439708868,0.37349904,0.2164085,0.162739273,0.0445033721,0.182226088,-0.17407457,0.0563625889,0.0143675201,-0.0941860505,0.251142647,-0.00840032844,0.10518168,0.0488187455,-0.00675574544,-0.103842883,-0.204731757,0.0210653458,-0.0188860974,-0.307829855
69,0.480463147,0.751238958,0.75172122,0.672966553,0.715399064,0.432364077,0.476670801,0.676582472,0.555895332,0.441011166,0.659043726,0.472338568,0.496908821,0.126646194,0.578777425,0.435911965,0.499503588,0.227464738,0.102332605,0.375783715,0.342138701,0.331423036,0.0821538321,-0.00358756282,0.284546966,0.144540648,0.0756896151,0.216528937,0.0932278402,0.128452214,-0.13264473,-0.240749869,-0.252268322
70,0.618575682,0.505620189,0.772074851,0.595044402,0.758164203,0.947832507,0.979293505,1.02532639,0.753084203,0.524650182,0.775992177,0.968723344,0.614080927,0.606146308,0.937268884,0.567382438,0.423614587,0.559730785,0.453625062,0.402199513,0.382387899,0.143658908,0.139991389,0.420622389,0.172192829,0.10947259,0.250603971,0.090622881,0.271796365,0.12970013,-0.230510714,-0.328288773,-0.284638085
71,0.784752357,0.724758185,0.688506622,1.04559467,0.881031334,0.963353761,0.380831549,1.17577534,0.808278936,0.996046755,0.933134078,1.12961609,1.16379117,0.855669761,0.837255065,0.894762961,0.732199948,0.85723666,0.484517076,0.231012441,0.448311195,0.47632832,0.176590525,0.373695168,0.34459891,0.487492013,-0.0306911665,0.191042852,0.121142244,0.12693604,-0.206484406,-0.227366072,-0.0339303484
72,0.742703494,1.16089148,1.11822942,1.2453325,1.1434703,0.926237168,1.06428294,0.981162307,1.40850817,1.39325918,1.37765813,1.44504618,1.07893497,1.31680959,1.17714592,1.2123989,1.17752672,0.85927029,0.697792542,0.85352764,0.44343429,0.5224033,0.407481082,0.179506353,0.320053209,0.0543239137,0.239539389,0.160264465,0.344205121,0.0525137037,0.0143936958,-0.259026472,-0.539835814
73,1.07234931,1.18445094,1.13866551,1.01498822,1.13445167,1.02888451,1.60622317,1.431429,1.03665669,1.54458299,1.48901459,1.35058365,1.38168807,1.35091956,1.34348345,1.21493626,1.06199265,1.23113369,0.912080899,0.733340657,0.764782346,0.624920111,0.777756276,0.23813705,0.653806104,0.191209681,0.292357482,0.0220135962,-0.133715256,0.115944847,0.116287003,-0.179937722,-0.310868293
74,0.954352047,1.02478185,1.13456478,1.27771679,1.13966454,1.46084397,1.32155154,1.43708558,1.55905994,1.69005482,1.79987163,1.51704758,1.68908543,1.62885453,1.46280787,1.43795003,1.15933935,1.27695663,1.0983247,1.1356437,0.928453455,0.945329824,0.616810703,0.346494323,0.511374332,0.454928829,0.180494061,0.287686229,0.210142406,0.202575623,0.0656669202,0.0910177279,-0.0800980273
75,1.12258824,1.29958128,1.39375772,1.20184849,1.68175675,1.33131448,1.60483247,1.73356209,1.88336853,1.65389654,1.90921537,1.66906989,1.87228006,1.80885088,1.63806344,1.83494765,1.53953166,1.20355611,1.23782194,1.32420493,0.891436975,0.787798509,0.30091935,0.833137301,0.539918843,0.44935298,0.357822648,0.153862254,0.132756341,-0.00723787715,-0.0861267704,-0.313444443,-0.0865518872
76,1.17653232,1.57482915,1.33531463,1.58165484,1.61279005,1.59156787,1.71915327,1.7226169,1.61211054,1.87270417,1.83679166,1.86906661,2.08583562,1.97215486,2.02788429,2.15727193,1.62537073,1.34151206,1.31494105,1.36810393,0.950126342,0.982561729,0.723615919,0.814168742,0.464521953,0.302695525,0.206437204,0.299126852,0.100325726,0.018367723,0.0269347884,-0.0635704425,0.0233589942
77,1.13712388,1.35714766,1.22113911,1.64241423,1.8392408,1.61696112,2.25496507,2.01545808,1.99119457,2.09095649,2.16467505,2.14099671,1.86880875,2.0905072,2.0044413,1.66752588,1.99202544,1.54226259,1.36801319,1.25470239,0.913420225,0.960574904,1.13660537,0.542675644,0.491031111,0.463221275,0.377129542,0.34913501,0.12893038,0.062199112,0.212350287,-0.0164833747,-0.18305953
78,1.20467606,1.44937875,1.46719066,1.69376531,1.70187965,1.72503126,1.83751307,1.85829532,1.86641106,2.56167401,2.11039942,2.19330129,2.28002158,2.25855147,2.36052718,1.99097201,1.78830292,1.7803098,1.55804693,1.50171363,1.04890237,0.89821328,0.590789903,0.968724009,0.748526295,0.469820459,0.0661330131,0.454708125,0.308827407,0.0191043409,0.160190038,-0.00212533342,-0.0533103649
79,1.50450141,1.42120612,1.65523996,1.86520049,1.95892959,1.93394291,1.98955649,2.23686589,2.26950844,2.387455,1.95935816,2.25802737,2.26665635,2.2393634,2.22846946,1.91003415,2.1115412,1.61475096,1.61497277,1.51244107,1.15317807,1.03432012,0.899762018,0.512994685,0.619922087,0.476938435,0.452879055,0.0577691688,-0.0590805049,0.0544147817,-0.148050071,-0.306044026,-0.222610217
80,1.37549889,1.43237464,1.75224079,2.10472123,2.09652161,2.11173796,1.86603852,2.15546363,2.41330926,2.20410052,2.29399081,2.59389566,2.34191777,2.35670879,2.20449076,2.00626166,2.01234496,1.77960882,1.63407592,1.56505172,1.29190273,1.00115749,0.91578688,0.705305643,0.537689768,0.412195972,0.478352596,-0.0146918162,-0.191472291,0.000595083766,-0.166632869,-0.168616375,-0.175031776
81,1.63566817,1.73394508,1.63133748,1.81025661,2.0182966,1.99024328,2.12323991,2.50247567,2.23373193,2.21411635,2.53597269,2.66391058,2.46093491,2.21933525,2.28063542,2.1021484,1.84178992,1.87133532,1.92090023,1.12814256,1.34809195,1.14242604,0.782232269,0.51277378,0.776434676,0.811733143,0.190066571,0.470019096,0.229413482,0.0937545811,-0.218106477,-0.139757649,-0.197882732
82,1.60393184,1.45030462,1.80301321,1.84935421,1.99618219,2.36721644,2.2854374,2.21986118,2.39411589,2.12761478,2.48337,2.46766248,2.40694404,2.48200977,2.0965465,2.19997813,2.12344032,1.71059729,1.90214682,1.3792167,1.45949332,1.1770955,0.942842717,0.566577526,0.368179162,0.709362556,0.529868423,0.127521485,0.104716342,-0.0365068158,0.054353777,-0.0479826488,-0.136096715
83,1.53328882,1.57685463,1.48453971,2.00762826,1.96799005,1.97867053,2.35582951,2.32562452,2.4826182,2.23211082,2.32329283,2.37376751,2.38250989,2.23291506,2.26794156,2.09919418,2.02905993,1.48449743,1.71235195,1.47863229,1.2078453,1.094117,0.849106783,0.462102248,0.662726409,0.442867249,0.282269576,0.174689992,0.263045748,0.0576711812,0.158228516,-0.10901827,-0.119623262
84,1.5342927,1.68449986,1.89030741,2.0880234,1.99577295,2.09964379,2.34313022,2.31939392,2.27194883,2.40221973,2.5672809,2.40914878,2.44102875,2.27534135,2.11371404,2.1962041,1.95502625,1.72651328,1.56894473,1.53818637,1.22791504,0.96534001,0.823734379,0.654679024,0.562347324,0.321284258,0.467866988,0.276440404,-0.063204262,0.169607257,-0.0279764804,0.00517937949,-0.250838808
85,1.85465351,1.71401081,1.82605647,2.00372689,2.20767401,1.94895478,2.24189538,2.06869835,2.01171895,2.27021026,2.27769572,2.1743946,2.31955591,2.31907792,2.13927944,2.06342711,1.86705862,1.60143719,1.70050929,1.27123299,1.2528684,1.12419061,0.633530056,0.722324099,0.685535305,0.499912232,0.514664907,0.214848476,0.21389484,0.0498921757,0.158347338,0.157316767,0.0473255592
86,1.55282102,1.78828767,1.95025443,1.83975311,1.9285287,2.33982306,2.20784093,2.34837124,2.29193057,2.31551007,2.10216168,2.17686518,2.15543541,2.07975924,2.09542767,1.96970642,1.77357911,1.72098522,1.47645751,1.23095796,0.899080976,0.943261955,0.76933198,0.663906549,0.528304874,0.204429783,0.186457981,0.340618492,0.04958705,0.371168724,-0.116745558,0.0149049417,0.0435987338
87,1.65476748,1.4198764,2.01287151,1.72161039,2.05261755,2.00459331,1.81226828,2.10662749,2.23348951,2.12788085,1.98706858,2.1130792,1.9354828,1.7146319,1.72192398,1.77408218,1.56012646,1.52054505,1.36676611,1.37565868,1.06182611,0.989803891,0.771285702,0.278276833,0.247782731,0.469512767,0.144809011,0.180644179,0.344665461,0.323398813,0.00694240242,0.259620757,0.0112524826
88,1.31564503,1.63789786,1.92935491,1.68868791,1.81973285,1.90303907,2.02173142,1.74157415,1.99978903,2.15427162,2.14213636,2.01523594,2.05698686,1.91230005,1.96833844,1.68891043,1.58921577,1.55676112,1.31056478,1.18297662,0.934832984,1.04130132,0.618122428,0.426944949,0.359318374,0.251709243,0.162091078,0.257473971,0.034334113,0.127174953,0.0160159489,0.0310651326,-0.00212501714
89,1.32014604,1.26544098,1.68029384,1.49831501,1.67327873,1.77121323,1.91525268,1.82098568,1.87564759,1.59745746,1.7315748,1.92280021,1.70900325,1.8148998,1.77727579,1.55147698,1.68602239,1.3315652,1.443415,1.14424827,0.966223639,0.846916042,0.73738242,0.549652975,0.719983141,0.342894644,0.0545918506,0.156956377,0.278302669,0.0328308223,0.189486884,0.10032244,-0.129193665
90,1.15956375,1.09773841,1.26119752,1.45457514,1.59657824,1.59602207,1.76695645,1.67349905,1.85578894,1.66088574,1.59515954,1.60215825,1.38534043,1.55569219,1.41521118,1.44625132,1.44749417,1.300755,0.956611691,0.958732676,0.834953169,0.731401269,0.677945067,0.526037171,0.323688598,0.421801732,0.319199927,0.208314219,0.273065278,0.401796258,0.358698854,-0.0187564224,0.226834107
91,0.865831148,1.40520882,1.29959938,1.63212188,1.61214764,1.52129402,1.47478006,1.5754309,1.38246305,1.40700311,1.31887063,1.57882501,1.4949902,1.44812681,1.28565643,1.21266436,1.07698141,1.33033307,1.40051496,1.10465096,0.931006844,1.02539777,0.61367808,0.440147698,0.360896278,0.0792452838,-0.274388116,0.291908356,0.185693124,0.0172614684,0.0775633006,-0.140568212,0.139200155
92,0.920116434,0.930057499,1.10471556,1.38616886,1.18068836,1.29383797,1.36663782,1.60049727,1.37477552,1.42724842,1.17252449,1.38072976,1.38250942,1.16554335,1.2755513,1.15884337,1.2229931,1.00826477,1.00080954,0.902191641,1.02666574,0.649658317,0.38136704,0.582148678,0.546515534,0.303873087,0.130826259,0.172300943,0.223368169,0.15301098,0.124561862,0.0930788139,0.279095656
93,0.798587795,0.905137282,1.09874532,0.873307665,1.52957668,1.31541859,1.36136182,1.09926177,1.01010296,1.35846485,1.09605821,0.97415969,1.22475103,1.04348384,1.22768774,1.08583573,1.16504886,0.890093428,1.07789312,0.819855656,0.854223446,0.453053218,0.463989638,0.790424558,0.733770686,0.166238638,0.304458082,-0.00892414982,0.127358104,0.0561037726,0.173998177,-0.157096801,-0.0841625527
94,0.488807294,0.73872637,0.714264164,0.941762134,0.897340089,1.02669109,0.99858713,1.2244263,0.986086073,1.0171203,0.891690664,1.00323831,0.900447777,1.24464265,1.30794671,0.978309689,0.970623319,0.893841129,0.766036199,0.895169261,0.956979429,0.908147788,0.837314526,0.296428137,0.252176655,0.14682883,0.378700342,0.164704649,0.196119904,-0.167347587,0.0817535846,0.372587549,-0.163126797
95,0.443775049,0.699829956,0.673449489,0.699193742,1.05404552,1.13861291,1.01071289,0.858432124,0.957745529,0.866049739,0.996881073,1.01316842,0.976140362,0.711470227,0.988315397,0.666658984,0.718895455,0.548947749,0.843047149,0.655291706,0.643807235,0.645125761,0.436947762,0.27010763,0.426792774,0.355926648,0.194950723,0.135674799,0.277625091,0.472040272,0.226872858,0.440054656,0.236134218
96,0.516905901,0.673818228,0.460676735,0.656581627,0.863549627,0.636898151,0.786432784,0.638365108,0.807949186,0.724132589,0.759521052,0.630131572,0.771420996,0.637484464,0.7276353,0.790704964,0.719761949,0.826091646,0.821535792,0.505686786,0.564654164,0.664812719,0.21853914,0.430172949,0.260221482,-0.0281105755,0.293610538,0.370942045,0.421816252,-0.00931400036,0.35411683,0.0820583739,0.205305174
97,0.0691552856,0.0683336591,0.326816292,0.463963224,0.486447545,0.605043668,0.762845172,0.887659534,0.95789245,0.74250436,0.585929451,0.804057813,0.780622452,0.618798091,0.583319457,0.676695752,0.697229964,0.578964818,0.664229584,0.423943813,0.550061116,0.564769247,0.439946064,0.817733213,0.0693899866,0.37104893,0.301142832,0.198976623,0.306274851,-0.122336233,0.383991936,0.0870448272,0.306258853
98,-0.093093406,0.19164302,0.310858084,0.173713971,0.398501782,0.47910274,0.426545714,0.528732817,0.733118956,0.452672627,0.370198955,0.63699767,0.523613693,0.378914788,0.317917446,0.643976016,0.743245239,0.524077993,0.616985265,0.717660176,0.504788464,0.178268937,0.539718826,-0.0139439063,0.380826478,0.376087407,-0.019430761,0.143820682,0.346004446,0.178881708,0.296565748,0.317587237,0.425890883
99,0.0817762504,0.38502367,0.184331447,0.114500717,0.36214268,0.58655855,0.404895392,0.54733037,0.363505295,0.393182946,0.639467122,0.280298818,0.65748646,0.445600641,0.564537075,0.461091587,0.206688918,0.50378645,0.56626518,0.725598604,0.497236504,0.465526234,0.620986561,0.419511541,0.0611429676,-0.0905915143,0.268458027,0.28412058,0.323713972,-0.0845980522,0.123708147,-0.0482504189,-0.0219050443
100,0.0416596265,0.101589387,0.0295733249,-0.218602706,0.0319839638,0.351729508,0.163173395,0.395263657,0.267020836,0.521588786,0.289562259,0.617267287,0.206941289,0.153242983,0.251987751,0.356903993,0.604345389,0.430949737,0.494288839,0.507956637,0.368744053,0.525730688,0.36985062,0.17826799,0.394143022,-0.0626040815,0.333242233,0.475880595,0.0820540795,0.196712344,0.18603104,0.391000309,0.348518498
101,-0.00638416581,-0.127244694,0.366088671,-0.0112695842,0.364937853,0.400826979,0.179722011,0.452628134,0.288315634,0.243791098,0.243483172,0.376136309,0.301084787,0.208291118,0.149739429,0.32834401,0.125968847,0.51749876,0.406321303,0.46526827,0.474220577,0.488248725,0.299160831,0.15220246,0.274479711,0.236448704,0.447850962,0.175484079,0.150719664,0.13043635,0.291833864,0.25867173,0.503362048
102,-0.410507931,-0.0348629176,-0.253914852,0.0380712173,0.143222447,0.513582195,0.141468073,0.0123106375,0.316841229,0.327945566,-0.05104422,0.231303579,0.0510456056,0.269840573,0.251291878,0.290811599,0.402031811,0.231331649,0.475433776,0.419412542,0.332905379,0.407769001,0.407391315,0.363792655,0.388888478,0.0908717688,0.0419411449,0.145494582,0.112610766,0.295033573,0.222195071,0.399786731,0.284246749
103,-0.309792377,-0.119062655,-0.0843517685,0.162343992,0.187629922,0.120684313,0.0164660687,0.146134774,0.0337401285,0.258420916,0.233619466,0.0296956802,0.0286922331,0.106990319,0.0997400462,0.200361166,0.046993165,0.140334857,0.19220482,0.488935557,0.170678115,0.436282537,0.69345749,0.270312778,0.306740291,0.109780988,0.200322876,-0.00926230673,0.0192029787,0.252257412,0.214039661,0.482303914,0.237029523
104,-0.718125465,-0.314651706,-0.0775245954,-0.448703848,-0.0541008033,-0.0231327204,0.0158463082,-0.0613602151,-0.252405277,0.21443535,-0.184892771,0.105724817,0.104994479,0.00410278635,-0.000210566042,0.219341017,0.252284207,0.34738276,0.355276532,0.568844032,0.464216158,0.207536098,0.319465156,0.22444073,0.385570491,0.0718502769,-0.0191944534,0.192141753,0.0383705469,0.0717698276,0.282444701,0.246307029,0.150654204
105,-0.479012995,-0.392705411,-0.21984935,-0.126150885,-0.163487396,-0.0972478018,-0.059797083,-0.0588541733,-0.255826813,0.236294502,0.251224879,0.128783674,0.138559842,-0.0946054143,-0.0030991865,0.246442529,0.0769561268,0.228364133,0.146595969,0.0607481806,0.0867816138,0.16918923,0.237660029,0.26115536,-0.00178695957,0.204998108,0.127728548,0.113539932,-0.0378064271,0.199063736,0.217427395,0.352620078,0.291254555
106,-0.492020975,-0.493443678,-0.515325302,-0.368622743,-0.0143324621,-0.0382458078,-0.0249745699,0.167319862,0.139142467,-0.302758897,0.153281822,0.024413874,-0.225693183,0.0615024536,-0.270213799,0.0665016768,0.166762666,0.135702424,0.142236232,0.432646221,0.151462355,0.260182783,0.28951069,0.157305313,0.482166408,0.21582741,0.188270366,0.216565962,0.27258033,0.277531571,0.235885207,0.336625022,0.325662138
107,-0.412789095,-0.267412117,-0.211740663,-0.101967056,-0.237147469,-0.280917635,0.143655877,0.107605284,0.239565631,0.0704098046,-0.202167647,-0.0880422706,0.282654529,0.000342088154,-0.300858298,-0.0243323892,-0.0694381799,0.292611282,0.159205484,0.127994916,0.328455676,0.151089314,0.228093214,0.166796047,0.272065923,-0.143486595,0.214124482,0.235084002,0.238249803,0.161864107,0.461496174,0.488512974,0.262553379
108,-0.425792586,-0.426408163,-0.56563705,-0.349813853,-0.389777861,-0.0254559091,0.0752502117,-0.0630616585,0.0968501866,0.0164966272,-0.132822709,0.00597213897,-0.060887815,-0.29725748,-0.342223069,-0.348307145,-0.0928274883,-0.0123767271,-0.00420397634,-0.000383940812,0.0542767327,0.352871262,0.120460431,0.123907386,0.473494892,0.208980869,0.0431289206,0.204985987,-0.0598481238,0.178808134,0.033786096,0.416532621,0.428294882
109,-0.362148427,-0.394034952,-0.403952864,-0.306714253,-0.665070099,-0.164123361,0.135556627,-0.145747755,0.166934535,-0.107915394,-0.14013394,0.0677481028,-0.273152865,-0.108540866,-0.0685251422,0.0129807623,-0.000858547845,-0.0684273783,-0.0709574911,-0.113547081,-0.0258527044,-0.0571830587,0.318416866,0.0107624526,0.104386123,0.321632699,0.0620439281,0.284370292,0.0558416996,0.0952020011,0.491898858,0.352139361,0.496433925
110,-0.641769179,-0.33809459,-0.295109335,-0.241251781,-0.29983745,-0.298334388,-0.121300039,-0.158201847,-0.379337762,-0.0691792665,-0.148119719,-0.101315942,0.0481083959,-0.160705843,-0.121257143,-0.270802224,-0.102463996,-0.0388003173,-0.366032051,-0.117947107,-0.0109254779,0.0882723042,0.0966985144,-0.0450193362,0.133724114,0.0685435334,0.103912857,0.139370817,0.195799828,0.111150903,0.200412916,0.310258033,0.340726402
111,-0.472050348,-0.361737333,-0.341012944,-0.46103225,-0.277395639,-0.213369251,-0.0473683258,-0.241230237,-0.184848043,0.111164618,-0.293139519,-0.11973559,-0.160308963,-0.252081473,-0.107935772,-0.260906761,-0.000271186458,-0.423771096,-0.255642769,-0.176484947,0.082430134,0.346106511,-0.0767530755,-0.0788569557,0.158321874,0.241393159,0.167483942,0.00378633005,0.187727506,-0.0225144621,0.0140948727,0.134402263,0.0645499248
112,-0.454280126,-0.335659061,-0.405047467,-0.489979745,-0.333769484,-0.269428024,-0.300061725,-0.0612185532,-0.398022632,-0.229175824,-0.0837693147,-0.336362008,-0.261147526,-0.238828312,-0.471901491,-0.320808386,-0.243162912,-0.063609881,-0.0907750797,-0.032964453,0.100662839,-0.0803633046,-0.0310220449,0.0143466542,0.0490258202,0.00932885823,0.0325994959,-0.154662461,0.230394882,-0.00430537349,0.185188586,0.152500205,0.363387183
113,-0.413314724,-0.478582888,-0.372325016,-0.437011286,-0.343654755,-0.333325168,-0.353337856,-0.344276834,0.00276981564,-0.209886903,0.0484029588,-0.228178298,-0.119036621,0.0289891634,-0.250131272,-0.314311225,-0.20315337,-0.284763623,-0.052934628,-0.201895654,0.0265157055,-0.120825834,-0.205447505,-0.0454347911,-0.00846238409,-0.0974380258,0.0470765115,-0.170096995,0.157214678,0.284670117,0.202031521,0.0303976361,0.0324532968
114,-0.434991227,-0.456897854,-0.377525419,-0.244700032,-0.354079231,-0.223342942,-0.508925708,-0.307439933,-0.0239298232,-0.122313638,-0.130524763,-0.532445793,-0.131180472,-0.140928383,-0.142938383,-0.236315046,-0.0526170195,-0.482582948,-0.0632513101,-0.155700898,-0.0271104136,-0.299660738,0.0548248516,-0.0802414726,-0.518923507,-0.27114392,0.222763097,0.0149168104,0.188079737,0.1779822,-0.0535731293,0.34268068,0.360174325
115,-0.290988526,-0.212651078,-0.187149183,-0.536680619,-0.413557326,-0.398805277,-0.162340426,-0.326777395,-0.213834206,-0.0604504656,-0.225774247,-0.334227719,-0.515003929,-0.154378924,-0.451122718,-0.33450154,-0.637358339,-0.19581348,-0.12910266,-0.266019237,-0.175946418,-0.0857068923,-0.116062098,0.142632949,0.168863257,0.0132759042,0.0457078693,0.202395431,0.146160528,0.193671678,0.390221173,0.0743365648,0.103699314
116,0.0183755709,-0.373644942,-0.388245354,-0.471483117,-0.312434748,-0.133040072,-0.147521363,0.010908379,-0.229821562,-0.252848365,-0.187613899,0.276423495,-0.387820822,-0.383023972,-0.15780292,-0.591565264,-0.587747122,-0.504476089,-0.114619408,-0.260548761,-0.393967449,-0.154756143,-0.103345569,-0.115991717,-0.219309107,-0.142035303,0.180698269,-0.162560794,-0.00409941513,0.0952738106,-0.000215609774,0.372740137,0.000829555247
117,-0.29638441,-0.606742186,-0.166161572,-0.333717601,-0.215100388,0.0880359707,-0.259388702,-0.247607787,-0.106109716,-0.283066165,-0.120306901,-0.347708883,-0.287217514,-0.345148553,-0.177082378,-0.269134051,-0.337633901,-0.37651903,-0.28660345,-0.499549744,-0.210180962,-0.340080787,-0.0998992144,-0.145026258,-0.0738645764,0.231363976,-0.0697227693,-0.118148979,-0.105686983,0.0867557691,-0.199240004,0.141030457,0.00991558776
118,-0.231382694,-0.224587982,-0.119448994,-0.369918667,-0.338437185,-0.159433745,-0.304041842,-0.269727494,0.00749688627,-0.0333155906,-0.146814523,0.155881051,-0.337257032,-0.423713826,-0.315260486,-0.447250907,-0.336819693,-0.258418564,-0.337328628,-0.163602632,-0.263462081,-0.263578799,-0.125916915,-0.146116031,-0.120033354,0.0711031261,0.0491133217,0.202819747,0.020469562,-0.09185334,-0.00231710138,0.0774136445,0.142049696
119,-0.0958152609,0.136745638,-0.235865764,-0.227607307,-0.407497038,-0.133110828,-0.166693946,-0.0537277288,-0.236316242,0.148128764,-0.365444659,0.203187659,-0.31864753,-0.290807993,-0.3341463,-0.331639572,-0.250837403,-0.522486918,-0.278592888,-0.618137199,-0.119555597,-0.310592258,-0.205354776,-0.384483791,-0.194542636,-0.150388446,-0.0606695874,0.199861846,0.0121409622,0.0119279298,-0.223402201,-0.0726989715,0.138040433
120,-0.143334558,-0.399173576,-0.318278269,-0.322342008,-0.279773926,-0.0694266801,-0.226568909,-0.0930891859,0.0569891639,-0.0833707792,-0.252304181,-0.265164633,-0.180172572,-0.24273985,-0.481765333,-0.349261427,-0.374860801,-0.442440058,-0.465497083,-0.349881738,-0.0766893713,-0.119849345,-0.296428268,-0.124603849,-0.334031637,-0.263717061,0.169310732,-0.0700371271,0.0809129292,-0.00821869371,-0.113844151,0.0405876245,0.0980806489
"""]
if __name__ == "__main__":
    main()
