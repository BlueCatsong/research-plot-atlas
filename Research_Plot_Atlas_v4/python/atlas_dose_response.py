"""对数剂量响应与区间  /  Log-dose response with intervals   ·   dose_response
在对数浓度轴比较四组重复试验，标示共同的 50% 响应水平
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_dose_response.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  正向响应   /   balance   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
  02  反向响应   /   fusion   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
  03  次序反转   /   ember   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
  04  缓慢变化   /   tide   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
  05  局部平台   /   bloom   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
  06  局部波动   /   thermal   ·   首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://www.mathworks.com/help/matlab/ref/tiledlayout.html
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
        "name": "正向响应",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "balance",
        "rows": 17,
        "cols": 33,
        "seed": 1421595601,
    },
    {
        "name": "反向响应",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "fusion",
        "rows": 17,
        "cols": 33,
        "seed": 1303544427,
    },
    {
        "name": "次序反转",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "ember",
        "rows": 17,
        "cols": 33,
        "seed": 984986365,
    },
    {
        "name": "缓慢变化",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "tide",
        "rows": 17,
        "cols": 33,
        "seed": 617686878,
    },
    {
        "name": "局部平台",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "bloom",
        "rows": 17,
        "cols": 33,
        "seed": 1406539720,
    },
    {
        "name": "局部波动",
        "x": "Dose (a.u.)",
        "y": "Response (%)",
        "h": [
            "Dose",
            "G1_R1",
            "G1_R2",
            "G1_R3",
            "G1_R4",
            "G1_R5",
            "G1_R6",
            "G1_R7",
            "G1_R8",
            "G2_R1",
            "G2_R2",
            "G2_R3",
            "G2_R4",
            "G2_R5",
            "G2_R6",
            "G2_R7",
            "G2_R8",
            "G3_R1",
            "G3_R2",
            "G3_R3",
            "G3_R4",
            "G3_R5",
            "G3_R6",
            "G3_R7",
            "G3_R8",
            "G4_R1",
            "G4_R2",
            "G4_R3",
            "G4_R4",
            "G4_R5",
            "G4_R6",
            "G4_R7",
            "G4_R8",
        ],
        "note": "首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。",
        "palette": "thermal",
        "rows": 17,
        "cols": 33,
        "seed": 1256146546,
    },
]
KEY = "dose_response"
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
    figsize=(8.55, 5.5),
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
        x = D[:, 0]
        islog = KEY == "dose_response"
        if D.shape[1] != 33 or np.any(np.diff(x) <= 0) or (islog and x.min() <= 0):
            raise ValueError("Expected ascending x and 4 groups of 8 replicates")
        if islog:
            a.set_xscale("log")
        a.axhline(50, c=ink, lw=0.94, ls=(0, (4, 3)), zorder=1)
        a.text(
            0.014,
            50,
            "50%",
            transform=a.get_yaxis_transform(),
            va="bottom",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
        for j in range(4):
            R = D[:, 1 + 8 * j : 9 + 8 * j]
            mu = R.mean(1)
            delta = tcrit(8) * stats.sem(R, axis=1)
            band(a, x, mu - delta, mu + delta, P[j], 0.22)
            trace(a, x, mu, j, f"Group {j+1}", True, lw=o["width"])
        a.set_xlim(x[0], x[-1])
        a.set_ylim(*withPadding(np.r_[0, 100, D[:, 1:].ravel()], 0.025, 0.04))
        axes_label(a, xl, yl + "  /  pointwise 95% CI")
        legend(a, 4)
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
SAMPLES = ["""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,19.8555319,10.115705,12.2320403,17.5687461,18.1220887,14.7598401,15.3202864,11.4434521,8.6270458,11.9648971,-0.0266912166,16.0026496,12.2623489,11.3202944,5.06716446,11.1764329,10.7996859,2.60922921,10.5816146,-1.20357773,5.9277447,11.5831646,17.5548543,11.6847945,11.9103177,2.07980809,10.2562491,16.2678352,-3.98633254,-0.0865917432,16.6459741,12.9341126
0.0177827941,18.4305875,20.7133019,20.4618077,22.2147921,25.3494932,12.4352129,20.9089912,23.801869,12.2000538,15.7192268,15.8812947,7.70604899,15.0706871,10.4480718,19.1270828,14.714404,16.3830331,9.60643019,9.74042551,15.261034,9.81267827,17.7538277,19.3895813,4.71258577,3.79814693,6.52883222,20.1902106,20.2183771,14.749243,1.43563229,9.64093037,8.27729339
0.0316227766,20.0063773,20.7999599,27.6441784,24.2486722,31.7512005,19.7422525,26.4651075,23.5557385,26.6738925,12.5846516,15.4054224,17.0098121,25.5426144,7.07932454,22.8168947,11.986214,-3.31459532,14.9516386,19.6025709,25.1171132,20.0278561,8.68972286,17.9908596,-2.95777063,21.3480994,24.9909818,12.4702907,0.826066831,4.0384735,11.5788301,15.8448487,0.658286263
0.0562341325,31.5280402,33.3414123,28.7832375,33.2017014,34.5491019,29.1095548,30.7877767,31.5378633,29.7838354,13.0344823,22.7014125,26.9970126,29.3011557,20.4462857,17.3268494,16.8546713,9.79485588,12.6617326,21.8402204,11.9951101,22.6650684,16.9999205,9.78520139,24.601822,22.1330766,27.6179575,5.63219848,11.465173,19.620769,13.2225354,11.837606,0.0632917103
0.1,38.6573893,38.4466124,28.5970035,42.0445373,42.4594219,37.3125156,39.2109338,43.4212605,17.7665273,23.6057227,22.284601,26.3187071,28.8889032,27.6599089,23.5404096,33.5027397,9.80773666,16.3601354,10.1867027,12.2022299,21.2099244,17.3132779,26.2205666,3.97571167,10.8464645,9.63228725,16.6931345,5.51582949,13.7088493,8.28692019,31.0384111,26.0854209
0.177827941,43.5399687,47.0073338,46.878125,41.6411636,43.6468166,48.9461258,49.3438509,50.2850903,27.6852793,37.1211261,37.1138656,29.0281289,29.0659251,37.242737,33.8598113,33.9470452,18.3820774,17.7003494,22.6080588,29.2551681,25.9151312,18.7236431,26.1076376,20.2590534,14.7960916,24.4201262,24.3427202,17.13726,27.2025406,16.6489172,23.9633741,11.027197
0.316227766,51.0185196,51.7700425,50.7093897,51.683094,61.1117093,49.3282184,55.7180855,57.3160343,38.3319555,46.5292668,35.6335682,44.1220045,52.6974343,47.1489151,51.1087069,34.7178098,37.4250779,24.1770665,21.1793363,25.8828905,25.9116647,25.9856063,28.9600836,34.5108704,30.9759604,27.5553325,14.7649236,11.3689062,32.7280803,24.6633938,17.9058134,22.2564868
0.562341325,67.0744906,58.7639527,60.270279,60.589042,63.430722,63.550708,63.8967127,64.0306297,56.2997067,46.3271783,55.5866956,48.2305367,41.9422916,48.9951819,51.5824412,50.0758039,23.9544616,28.8694806,48.2870688,35.6981245,44.921582,55.7165125,32.3119041,35.9638616,32.0611468,57.0645465,32.6457765,26.25548,15.7783429,37.4321984,21.905768,13.510295
1,70.6125502,66.0882774,71.7119442,78.0118626,70.9284314,68.991203,73.9595489,69.9766358,48.5758451,58.8205864,71.4038475,56.5036727,56.0825397,49.9872655,59.6616246,50.0423092,37.940959,47.5840355,37.2988837,51.3045864,41.4235327,44.2671317,36.2898132,55.7189259,13.4611851,33.3365058,24.5478318,22.8391532,20.67894,40.1827789,37.2308411,23.5835358
1.77827941,72.1161447,70.4336436,76.4558175,74.8955439,76.6647709,75.3324057,82.9438983,77.2104274,58.5576975,71.3872619,63.016432,61.8471107,64.1742482,61.2883167,66.5075539,70.96189,59.7130106,54.4084006,44.6991415,42.3034752,52.4728282,59.8262743,47.3251284,47.6761135,49.6478402,31.3928798,29.1194148,38.3845399,45.4267407,51.1097613,47.758163,18.8805773
3.16227766,78.1114269,80.4567942,75.4663482,78.507761,87.9930753,80.1281188,82.5533323,83.3359224,85.1944524,68.5676654,74.2077667,67.9141132,68.7630047,68.1876575,72.2059119,64.3682113,55.4611522,54.7688053,58.2413711,63.3650001,72.0807891,57.3447269,66.2324011,43.4801556,45.6040866,52.7068994,44.1658556,60.595085,54.3867142,51.2499492,45.5491384,33.0794507
5.62341325,81.6934447,80.9584553,88.6832288,84.2625202,85.0406724,86.1086869,85.8847895,81.1471691,79.291179,66.0602885,87.503395,72.6665925,74.6059166,77.6011116,68.3905423,77.7558695,65.2725577,66.2549521,70.0340172,68.128481,60.1784324,74.4474542,67.7961414,68.5173204,50.6071482,48.2423462,55.4298535,60.6003929,37.7184149,52.8391426,51.7186763,50.7373276
10,88.7192746,83.1474609,88.910521,84.2888254,84.7648324,85.4232076,85.2037284,87.2437851,81.1417737,86.9965789,77.61703,77.1187001,81.3467399,77.6669812,75.7387859,72.6869801,67.8146518,67.3527782,75.802883,65.0822913,63.0612162,64.877427,57.5768937,61.731586,76.5919349,50.7532114,60.4299645,63.27695,63.2812563,70.781524,63.89534,48.8294427
17.7827941,85.7653494,84.4171675,82.4715296,87.5452499,91.917888,89.4002435,86.026592,92.5846778,83.3637544,85.4786117,74.7918976,80.346738,78.7440532,80.2088804,87.5844383,80.0568805,76.2668197,76.0259922,63.3185426,68.5192574,73.7395324,68.4968773,77.4299294,72.7830116,55.4437261,69.0810857,65.1603978,63.7476707,77.566925,61.0684924,63.3076548,63.2600265
31.6227766,88.8108705,90.7261646,85.7442752,90.8051378,93.1351227,85.3854448,90.0980783,94.0440328,95.9622497,85.3515357,86.6727432,79.1101327,86.3272485,83.9001213,78.7478298,75.9077841,79.1030975,84.2802476,75.3669062,67.4064278,86.2628225,82.6162918,78.6036941,67.4977931,83.3940816,88.3920082,83.4149556,61.4598735,73.0098751,72.193576,64.7849858,56.3355037
56.2341325,89.4767018,91.8926569,90.1304038,90.7026587,97.2570272,85.870437,101.046051,92.5808476,85.4452742,85.5073973,83.3508922,78.9719374,98.372463,80.3410574,82.425881,85.0717504,75.9268815,83.4593269,79.3038166,87.4630638,75.7904376,85.0533426,87.5248295,79.6999362,86.2336394,75.3547866,77.2568941,74.9286298,85.77921,81.8796395,75.708124,82.0045707
100,89.7865303,90.2470106,92.6250297,95.0259486,92.5315873,87.3808293,90.136126,93.3483595,92.352599,90.9441764,90.8551947,85.7110435,100.25221,76.9003604,87.4600379,90.4424772,76.7807287,85.4905728,88.0437417,81.3989583,78.0432666,78.9336485,84.3433062,84.2853699,68.5561133,82.8705402,87.9017082,74.0086666,93.0823746,83.3687566,99.467429,76.3599077
""",
"""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,87.7552611,92.9228456,87.3770754,88.4201923,84.3219477,80.6303566,88.4215575,80.7519884,89.7896953,85.3552317,85.297242,93.16582,97.538354,84.7194775,92.1633281,87.6308798,79.9430813,78.8481353,80.9285134,85.8412773,97.8730867,75.0888056,89.9938946,81.257534,105.189457,93.2008903,70.8866768,90.1008617,89.0825248,97.4161554,92.9178276,89.2912734
0.0177827941,87.2163294,82.3360936,89.2943583,87.6697914,84.7695676,88.4739647,84.8434838,89.2856694,85.840627,83.5224911,87.6694454,88.7393181,88.5957997,76.7291125,78.8019907,87.05595,91.6456991,92.3239534,90.4650034,83.7964254,87.2094996,88.3590852,90.102766,83.8955112,89.0195751,76.3517449,80.1600841,65.6544276,103.541984,79.5798652,82.8747821,97.087953
0.0316227766,83.1016967,79.6614043,77.1725587,83.2697687,78.3123736,78.8081627,86.6176673,79.0962551,90.1705205,86.4299032,89.6910314,87.673444,84.8946082,84.2557055,80.0288182,79.6777153,87.0556907,79.5596167,95.9074947,89.9417425,87.0808121,77.3150536,83.1723583,78.9478038,90.564448,82.357325,92.5449855,78.5490981,73.8044431,87.9607757,90.1844061,76.6272193
0.0562341325,79.6819257,72.6508417,73.1531955,79.6608852,72.0487552,78.888414,71.4108058,72.9942968,82.6607559,74.2060269,81.9071406,72.2614445,71.6005268,79.3986748,79.8423726,79.2427416,70.8694786,82.0246985,78.4482406,79.9061981,87.1107997,79.2108304,86.0404091,78.2101187,97.7160512,83.6215642,74.7051128,88.1998575,67.7653575,69.356293,75.4252732,85.5369309
0.1,67.5698858,64.1934436,66.6747252,69.5519253,65.7588765,66.0004249,67.1770867,65.1131002,80.7326741,73.3573534,83.3790612,74.0399086,75.3776097,75.5163152,76.338205,84.2114236,73.5330491,83.5768872,82.6504666,78.7630412,80.4023305,81.1812561,81.5814145,73.2509681,80.2690948,84.7132815,69.9154473,82.5113111,77.9676119,88.1220258,80.1638454,76.8576823
0.177827941,58.36149,60.67175,56.0797117,58.4882883,60.1375005,59.5038327,54.9662887,58.5494592,66.1214859,75.422976,61.7429087,68.9225231,67.8174811,56.2489239,73.9409977,74.2689849,68.5946837,58.7577521,76.2170722,75.2672076,78.0055398,68.9621408,76.6417686,86.2126668,81.0726708,88.2871346,72.823468,79.2217156,83.2616719,75.4314811,77.7590294,65.5354706
0.316227766,41.2423056,46.669131,48.3214037,45.9293215,49.0315724,46.9547277,53.7954144,47.7046634,60.0783229,61.4100065,62.5222213,58.5008468,60.9135295,58.6502855,55.7879448,56.1423199,68.3315031,61.8227668,76.6940394,71.4184513,72.2634581,72.5184962,55.4127418,69.6990714,60.5883951,84.6888652,63.8258533,67.568482,59.715115,66.2416089,73.9025154,90.7626368
0.562341325,37.0930368,41.5041573,40.7641566,35.6839848,41.8607679,40.2255851,37.1078228,43.379148,49.5072074,53.5963095,50.7420545,53.8124376,43.7143427,51.4023256,40.3585543,48.9392557,79.9576882,63.0788251,60.9616615,56.7938592,72.3052176,66.1480829,67.2541025,58.0004013,62.4068648,72.7382087,74.7228582,53.6895419,75.2944444,88.6012567,72.6238707,48.5361013
1,30.6609166,33.5284197,30.3288884,28.5152166,35.5221784,32.4940181,35.055301,31.7237605,48.2788188,44.3667902,45.5488055,42.6103955,34.0577685,37.7509181,38.4003147,47.9949014,51.6149493,51.4443772,53.9215215,50.348,51.610973,44.6174199,56.6925988,49.8074902,60.1213038,68.1159714,59.7688694,80.3319223,64.491953,67.3432531,64.2776402,60.5728983
1.77827941,20.1545508,28.0110197,25.8871153,21.7031908,24.7257588,23.2696149,25.4202772,21.4491719,35.7431117,40.1330197,40.1150893,31.7377519,37.482466,24.7824456,32.0786919,31.9123527,36.894655,53.5556437,39.8100141,50.0440582,50.6703254,48.1762895,41.0789512,44.2464723,55.8252443,66.7484858,65.9380868,62.2760492,46.0090285,57.2374799,55.3002405,42.8800766
3.16227766,21.8994754,22.3192068,17.1186159,19.4751373,19.4108414,12.2954072,19.529841,19.4416293,17.6285853,19.9201958,32.5270977,27.960123,31.8858774,22.7434937,26.0852736,31.7497995,33.3664727,45.4829249,32.4520511,47.5780776,39.5824681,35.2031185,37.0233259,29.8153343,50.2772498,56.1576197,47.6030139,33.490172,62.2373581,50.2818661,43.5505513,47.7884123
5.62341325,15.2203663,20.3051274,15.6792694,21.7846937,13.6224423,9.84157799,12.9749739,9.89987354,21.3430346,11.7117045,14.5968758,27.2948224,19.3783774,14.4585997,13.1106641,32.7270957,24.6984051,26.8644926,30.1417143,22.2319317,30.339516,26.7669285,32.6531952,13.4562033,29.1000649,44.9487375,40.3426149,42.7218368,33.5828893,45.5014756,42.396398,45.0925348
10,15.1600606,11.9003507,10.8985074,16.2373438,14.7990372,18.1109663,8.52810659,12.6020331,13.6435128,26.389289,22.8031246,16.0869653,20.5648755,17.117777,22.6918857,12.2335418,22.4321215,34.0828734,12.0065406,25.8412995,21.1863318,12.2624585,17.7977027,23.4444645,36.8226711,44.4852824,22.4409172,42.161732,29.4020467,25.6197004,35.0527105,25.3994756
17.7827941,9.94075607,10.2491446,13.6077374,17.6172695,14.5867079,3.74098248,10.8228237,12.8446887,12.4355102,9.85692459,9.54115952,18.333758,11.3001885,14.6830771,12.0480703,18.2328833,14.6513753,6.66828898,6.82096281,21.1319352,25.0077117,28.2730795,13.2073167,19.1952959,20.4077971,20.7408885,30.5171756,19.7521737,14.8288156,34.4097215,28.3136511,20.0823163
31.6227766,10.9704922,9.94142146,6.83709323,5.28152269,8.39442427,13.3087643,8.07973948,4.73469786,9.54227789,11.8554414,5.79189685,11.9492733,7.06703518,13.4725473,14.4530995,21.9809572,12.062408,1.28815081,9.89960798,10.9533499,17.6110596,25.8490314,4.38565053,18.5823207,36.8499747,6.51646316,-1.25131989,30.4867732,35.6874372,6.24769028,31.12133,12.8333909
56.2341325,7.26387163,7.00336297,12.627946,9.54048084,11.7746896,3.5280916,11.2544686,7.0541685,14.7786671,13.6681692,2.14631395,1.9468287,7.44285661,7.00110766,15.606099,18.8903101,5.6369243,25.2339712,1.87384463,19.1235688,27.2633395,14.2727213,23.8139561,20.2596609,21.5915864,15.2926415,25.5647806,8.95847855,29.0297895,30.6071301,24.7922757,18.156529
100,8.52340132,10.9290123,12.1570588,11.7133146,9.65453658,6.37836351,8.93017897,4.61084436,9.42071564,12.8365589,4.35741561,8.85597422,2.13516792,17.5098823,1.73544555,14.1176696,9.3736536,4.50520361,1.9469744,10.6174048,9.69462247,22.648342,6.43566952,12.2373149,13.4714951,9.46870943,20.9110046,14.4825783,12.6803985,11.5742632,24.5083679,1.10142173
""",
"""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,13.6744583,6.1164708,4.8088878,10.3818594,5.34814432,10.999023,10.3992192,13.9200848,11.2914241,15.3290319,11.4798847,4.85463988,18.516315,20.499499,3.24268167,3.02331641,14.8151591,14.1706801,4.11633554,10.8276597,16.5398791,4.79229487,5.27062905,23.3400312,3.86265351,4.54226463,9.08285171,3.01348417,22.1310366,13.3931267,-0.998662354,7.05725638
0.0177827941,11.0884691,11.8032366,8.99405659,10.5546147,4.16583236,11.6131742,7.65847718,11.0569323,14.2384542,20.1902295,7.72079876,15.6860916,8.44507144,17.1802696,16.1814413,2.21168187,11.8486276,8.42519704,12.7467556,14.1019053,2.04046491,18.4632342,3.1560517,4.20746201,17.0849599,8.55498219,7.49652595,6.46852199,24.5097516,14.4469324,8.03295386,28.2937597
0.0316227766,7.77040989,11.7093515,12.20237,15.6830166,2.73805651,12.4181545,14.4891158,12.2361509,14.0613054,23.1284185,12.0989565,4.96544031,4.81563214,18.8343468,11.8458874,9.26809174,1.931914,16.1070331,-5.18734405,12.7336696,4.77412054,22.8087709,-10.0712681,10.7641145,22.840404,22.8099095,20.577134,-0.33231711,14.5547987,12.9231317,20.460662,16.8007711
0.0562341325,11.6259453,7.83388005,12.2030206,9.58856376,9.56492799,11.4765065,15.1828456,8.06240894,10.7994576,6.11543227,12.2500703,4.3426034,11.9478259,15.3968463,14.3838677,17.4375145,25.1838503,12.9960567,2.01126917,13.1610018,13.8871688,11.1934706,17.0542895,14.5090883,10.532869,4.06791803,1.43455445,3.80711035,27.5243092,12.9611594,11.4932866,19.923489
0.1,13.5913697,14.4358453,12.8864547,10.1690738,13.6426705,15.0362512,14.4882077,14.3814274,9.72213145,24.2018932,8.54713242,13.8940179,13.8808799,12.7640651,15.2753541,10.8898835,21.3293967,20.2424242,20.5347916,20.3589397,22.9516108,10.0323259,18.0290821,19.7763591,18.4157785,23.3906838,22.8736312,30.3136574,9.37674229,27.4459022,33.6934655,29.4778729
0.177827941,15.8915471,18.0738008,13.8575942,15.6803152,18.0030301,14.1144031,13.9969468,14.1143409,17.4185969,19.1744162,27.3535317,23.5411,28.3949559,18.5435133,13.7979243,12.3512602,29.7289591,22.990788,17.7181382,24.3706827,30.7330065,24.528683,27.1282219,21.3947159,36.9055395,34.0989141,42.3491553,18.7424956,24.1986427,42.3255114,24.3143067,44.1903449
0.316227766,25.9729046,17.9578813,21.1388525,22.9014903,19.6049841,15.9312868,15.5160962,15.8287403,23.2782387,31.8626923,16.7982163,24.0154765,29.1836614,33.0659158,40.3006748,33.4717718,47.4019587,27.745794,29.6246919,30.8448097,30.7247828,34.4424745,28.8697613,38.7473826,34.2853812,47.6347087,37.3721251,42.3435333,32.0796495,38.5629299,46.5708403,57.8125699
0.562341325,21.9706124,28.3499525,30.8070681,29.1814084,26.3617619,27.8268441,25.7100521,20.1090548,35.2404635,33.6873677,40.1104671,42.0654662,38.4730921,31.1755204,43.9404096,31.0663444,40.1419257,37.347765,36.5495375,45.2955787,36.0939446,38.768862,25.7926955,49.280344,52.7565,58.8512074,57.5693885,34.7909109,56.951558,39.296279,55.3449579,48.9616041
1,36.0559973,34.668424,34.6997843,38.5004948,36.1984083,40.7963146,38.0944794,31.4556474,47.5656409,43.1169951,38.1090498,46.6977417,43.0286487,46.6810621,52.6414629,47.9640188,52.5236792,40.8273949,52.4257732,56.2165564,50.0438929,52.1094812,57.9765673,55.9851795,45.3594855,59.4339571,62.4667042,52.8295725,61.274494,63.0366104,66.2957864,55.7063757
1.77827941,45.5674817,49.6004768,45.1690225,47.6665769,46.5173625,47.3674029,47.8290965,43.4919091,59.2934237,57.9007264,61.3929783,52.7598132,46.3874141,60.0103466,60.2660656,53.6743506,60.099755,47.8044002,67.1812446,64.1293239,53.0136588,57.7015429,63.0849738,62.6286929,57.0230577,78.0172355,58.0632365,72.1081143,51.8500332,76.2576535,68.4923757,60.5326394
3.16227766,57.6455268,56.9009455,57.1157386,57.2624046,60.7707091,56.2863993,57.2964527,62.5355215,60.4012875,66.2760886,63.6906101,72.1737201,66.3854597,71.3790087,62.0234578,62.6924522,82.7987885,70.4349965,73.0405847,61.2024001,69.9917562,65.979829,77.2912753,73.1746471,71.5143276,84.2044667,67.8197783,69.2844766,70.3114253,67.499303,68.1073732,72.678536
5.62341325,64.9453303,63.0791499,69.5183947,67.5307849,67.3079169,67.7490091,71.4009091,66.3387681,66.7084941,71.4815156,72.7894262,71.8564261,69.542593,68.8788721,76.2564487,66.7159497,80.31647,68.2731885,76.737896,86.049079,71.1324278,74.2503809,71.6994303,76.6514617,83.083154,86.5193115,84.6144098,72.5300908,49.4088272,86.4060391,77.8010795,93.8048708
10,73.6816297,77.0836423,73.7851305,72.8871941,65.9188526,69.4746611,74.8817277,74.9863281,84.8190953,77.0356146,81.0764657,79.1614508,78.9543533,71.6335829,76.8948718,74.6945986,83.3264595,73.1809135,81.0368148,60.5609648,66.3753102,93.605024,79.8367195,85.0286864,65.3494388,78.8957164,77.8337943,90.6914201,93.4906894,74.0888298,76.1846742,79.0763265
17.7827941,80.8234411,81.8814466,75.4807835,81.4920524,81.6461241,74.7563894,84.5520672,75.3778958,76.2017154,79.1767566,84.6604769,76.0931827,85.9264905,74.5339684,84.431389,72.4987279,85.7537443,88.5439123,87.2808153,86.2051769,72.9948652,93.8526238,84.0881029,93.246393,80.0835953,76.8619728,86.355312,89.9165707,81.6909476,79.0443079,83.8540492,77.858926
31.6227766,85.6526115,83.7907616,86.785205,83.8713463,86.1414003,88.1896779,84.812518,88.9872886,84.7857787,95.7159178,87.4513713,82.7134732,84.7418737,90.1739609,82.7209393,88.8199722,76.0664318,74.2238914,84.1154635,78.1862499,83.1233773,90.1056378,85.1178402,82.6066009,79.9796826,65.7809596,84.8126389,75.2572498,81.3630456,67.3303776,86.9654718,82.4800397
56.2341325,89.3200548,88.4487195,92.688464,85.6132413,78.7999161,85.0875362,90.351147,88.0949505,93.1974856,86.6226855,81.5418619,88.3056155,93.9544567,80.2990765,95.596961,80.9911355,88.2527515,87.7908973,90.2806851,82.614304,83.8260775,89.7417576,66.767423,96.635088,98.7650741,68.4999338,69.9256985,91.5021239,83.3032896,97.441201,78.1986244,90.2961135
100,83.7211127,93.977741,86.4633174,88.9945564,94.6918373,87.2803572,91.2727261,93.1313069,94.0826877,89.8906556,96.3243462,85.5751769,88.1213089,96.8420892,86.5437223,75.8559663,76.2920701,88.6565223,77.8968666,79.2012495,85.264145,88.1821138,92.3345144,81.2929761,78.2176819,72.3802179,79.2319309,83.3619202,84.6103799,75.064665,76.5635417,82.3187153
""",
"""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,27.1627277,13.9794568,17.9447405,24.6880273,18.0521126,17.0028446,27.0107422,20.8949452,18.6930161,18.6002644,12.718643,19.5147603,21.4317398,25.4568235,24.5033409,22.4916655,3.57299557,22.4635484,6.79759461,10.0241378,11.031241,3.0953515,19.6278959,22.5843063,21.1513831,27.2425002,12.6959466,1.94303635,27.6047435,8.64357364,6.96163752,12.0431648
0.0177827941,28.1045595,19.2185399,26.6314966,25.4857193,24.3506088,22.9374662,26.9222,26.9873198,28.5589711,17.1718076,18.8061188,25.7851575,14.0486859,17.6113216,24.0368437,15.2012707,16.733654,12.4144869,25.5820734,30.6488298,9.35564304,13.6189423,23.6158716,21.9985682,5.51440666,13.1198546,18.1566319,22.494788,13.7512495,27.31122,21.735227,9.05361571
0.0316227766,26.6007741,24.224444,27.070997,28.107866,28.3007263,25.5551685,24.4851433,27.3537801,22.4244294,18.8596396,22.1598326,22.6831981,23.5486109,24.5563518,31.7714675,30.4297875,22.8489757,24.4793742,22.1753519,19.1837789,22.7489472,28.8572957,24.6190838,22.2504767,22.8212587,16.8858073,17.8598933,22.6063183,16.0374921,21.6311104,10.5608476,20.9773454
0.0562341325,33.9559266,33.310891,29.2113588,37.3264229,29.2764717,28.7711178,26.869089,32.7864333,25.9217323,27.4004111,30.295733,28.4842414,31.5851881,19.1233267,23.3727424,27.915262,16.9339281,22.5558236,22.92504,33.2548377,22.1122978,21.9181223,14.2767758,30.886027,16.003995,14.059174,27.8277551,22.580803,14.8459255,18.3644329,-1.56351182,25.8615505
0.1,45.6977145,38.0168876,35.7295936,41.3915818,38.5910468,35.6949121,33.7139176,43.0319652,31.7149401,24.8139251,23.4212911,34.1350262,35.6621239,27.950976,31.3131217,29.9215961,36.7878225,30.8750515,23.4761756,31.9661656,27.2187503,27.5299111,23.4003816,29.5090052,9.18457955,14.1479747,18.4977894,11.1682862,25.7558877,14.9947737,32.185604,9.92348362
0.177827941,51.323041,43.0099826,36.7697916,45.5102076,42.9790398,45.9367969,41.1616225,43.0125786,36.55279,27.6599914,34.6806145,45.082712,34.7442928,34.9761491,32.3277692,34.9642369,29.3952609,34.4000255,27.6840992,26.387654,8.57271301,25.0581919,38.1455718,32.7422626,22.167871,23.2579014,26.2235755,22.4061928,23.5297545,20.2539342,37.3451394,42.2062429
0.316227766,53.6978079,47.3326427,45.6133847,53.1753533,47.0474307,50.7639237,52.1374491,47.6489964,51.8625217,54.3487513,37.2915839,40.6686402,36.9305564,38.3621289,48.7372536,41.2899026,31.5440686,28.9490783,38.4734465,27.1972366,39.2954415,23.8498706,29.4784821,38.1075554,20.7609172,46.4235402,31.2777538,35.0833757,26.3889194,33.6312481,26.4879204,19.437258
0.562341325,57.1606455,54.5745125,50.8193528,60.4194598,50.6994541,52.3272059,56.2489648,56.7547921,53.5266593,50.8629622,47.4836359,48.4920797,38.3188523,43.65034,61.8889802,56.7798096,55.0857182,33.8729845,40.8431996,26.6649627,45.5520481,37.3354197,41.4102874,44.2811153,36.8296675,33.6490348,22.1376624,32.5757926,29.4596913,37.5955403,41.3998391,30.9222916
1,71.3085161,59.5776454,60.8187971,58.7613757,55.9499575,56.9447003,64.6521652,64.4538131,55.3679865,50.3905184,58.4932326,52.5415475,53.6038676,58.7279134,52.2450265,59.3087493,46.9038203,43.2295256,39.9451793,45.3234361,44.7992126,44.1061698,41.5805625,46.2220549,45.8293,24.3551238,37.7302885,49.3444241,42.2214184,41.9113355,43.3724287,21.877344
1.77827941,74.0495073,65.296423,63.0298891,64.069836,62.4738023,67.4911027,67.6437214,65.8346654,63.1013193,68.0049972,54.763534,57.378446,56.5485022,65.7840942,60.9060401,52.3946447,47.0002667,49.3399944,53.185505,52.3806635,61.0517616,56.1115849,46.5746999,55.7616583,42.8107634,48.2463081,50.5982854,52.927493,44.9744975,37.0045064,59.8080297,50.7250564
3.16227766,74.1550148,67.5654213,69.407227,77.5094255,67.8513912,69.1972075,69.4233726,72.113805,66.849566,61.4299431,57.7153877,56.6916891,61.5228562,57.6685267,71.5972993,63.8980383,62.5148204,63.0921604,48.4989851,47.659071,64.1727241,53.5996608,42.5906125,46.8904904,44.7767888,48.8488044,40.9034671,46.41132,56.9781285,49.1952202,35.7271713,42.4858297
5.62341325,79.2615114,70.5951044,69.9737757,75.4001249,69.9950096,73.2794163,73.2172152,74.2072206,73.3141003,78.5837922,70.6079306,70.5451276,61.0339532,68.7377752,78.3105411,74.4734989,60.0699076,67.5036516,60.2791749,61.4677289,77.4271308,63.8230381,57.2181525,64.2100504,61.0728729,60.6388037,44.1134348,62.6974024,45.6492561,63.4517592,59.408433,62.141135
10,79.8216543,75.9111209,74.4093045,79.4885257,72.9699554,72.5129779,75.5538126,78.8374196,78.1082626,67.4289202,77.7184519,66.2832122,67.4715989,82.3230574,75.7215483,69.6044096,57.8054702,64.01352,58.2201554,69.9199887,66.0668702,57.1562889,66.3742472,58.978884,43.6908469,72.5263099,65.5600618,69.0471091,44.2369768,48.5748924,62.101265,60.7476908
17.7827941,82.7618329,78.8479837,77.9772215,79.4047427,81.7094163,83.3125666,82.027255,82.8116197,72.7994269,83.2522586,67.8810115,81.1849705,70.7933032,75.8651605,83.5162566,82.6425758,82.8604923,80.2210316,67.4973915,62.9743596,64.8106637,63.6772547,76.0931389,74.3077759,60.8567797,65.0680219,81.6147114,62.919426,63.678421,53.7797411,74.0429294,69.873308
31.6227766,88.2501439,82.2648518,76.6342534,83.8123161,76.976259,89.4662492,85.976277,80.1347041,80.1195468,75.4657527,72.3373692,85.3049389,68.2668253,85.5388765,84.3182784,78.6281384,63.5935863,70.2371096,81.7855813,61.4601283,84.1074849,71.4941416,54.9789577,67.4239373,69.583476,76.9024415,70.9171128,62.3655266,70.8599912,58.055907,60.452677,59.4086505
56.2341325,89.9345886,83.755671,83.0728311,89.0669851,89.9358094,83.6025594,86.123242,93.2070625,87.9611996,81.8512674,86.8944761,86.965029,79.0138119,81.4284245,85.2375213,83.3670238,86.9638471,79.1843043,77.8919427,70.8664421,72.1746947,80.8393737,71.2479049,81.7911321,60.1613441,71.6685896,68.9109178,81.0789823,69.2316344,69.7556631,69.3236275,73.4688118
100,83.9002681,87.5665144,88.0698211,89.1527725,91.4933697,82.1324907,89.969532,89.0367411,76.7833992,77.7193919,80.4876999,86.7588195,80.0026726,78.9374703,82.831278,80.3890187,80.1058565,77.6767653,76.8067784,79.2845123,87.7131306,76.9497974,76.1156715,77.7633542,91.0511576,82.9226481,65.7633036,85.1836935,76.2098012,67.9869776,76.7833413,81.5271998
""",
"""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,11.7764968,6.55367393,14.1941048,9.00934328,11.206611,9.4675784,4.46728291,12.0997661,10.4830614,8.05059759,2.27764954,13.4468384,5.99526427,15.8936974,3.47821435,7.2550625,4.83372915,8.54319531,0.786216294,-0.359096618,14.1335329,23.2903826,5.50171554,10.4214991,1.60392194,30.5057215,13.3799418,11.6375791,3.39413731,15.9180162,0.0577083031,25.1735288
0.0177827941,20.4235145,5.46570625,12.422807,7.02915031,12.7798027,11.9130363,7.16620118,8.79166475,0.0641424728,10.0024689,16.2560097,6.9500412,11.5796317,21.0761459,13.0316899,9.83626237,8.88136894,17.1361227,6.41209801,18.4967079,10.7596798,11.8486491,9.18976445,19.3454601,13.9260679,18.9621582,2.44380105,19.2373242,17.985442,2.70322527,15.7691758,-7.50732409
0.0316227766,16.3991141,11.4716036,12.3878693,12.5669861,13.8063206,15.9888569,9.82241208,16.2310669,14.4819375,23.8740117,24.8267874,9.85770698,4.6409211,17.7797119,12.4279594,17.3248832,12.0681456,-3.5929321,2.61042501,13.2818411,1.26348071,6.37969174,3.34281853,17.4135458,14.7823703,10.5253613,3.12193804,-1.40097731,17.2584945,19.5974976,17.6565363,11.8882474
0.0562341325,18.7595882,15.8917311,12.8756175,16.9478641,17.1646197,13.7814688,18.7194839,16.5573463,15.3880786,17.0919805,14.0824958,22.284818,14.5888665,10.3308037,20.9338337,16.4340334,13.2034142,7.1611581,-2.79563089,13.9164045,5.91987778,11.406282,2.47955903,6.74614488,7.28009216,22.1232004,10.9306148,8.29904195,17.7492481,8.73822347,20.8802012,5.04994256
0.1,21.9911141,19.8151793,19.7834843,12.2323336,22.2477905,20.7709145,16.1349894,22.1607262,13.4999154,15.5336364,20.9953259,22.952617,18.8923035,19.7059416,14.5268469,16.3982499,17.5768846,5.5839012,6.19645751,23.2225141,20.8343183,6.70237152,9.48342783,7.05480851,2.92447494,4.27854893,12.1099066,5.57650049,12.2269484,16.8924834,13.3394381,10.7900521
0.177827941,22.7485816,23.0206666,23.8044116,26.3859762,24.5974166,26.6689362,23.8402757,26.0431391,16.6334561,17.760069,21.5428792,19.647674,12.8977357,19.714345,16.716383,25.4820232,13.2861477,21.4971472,18.8835266,24.7034247,18.5810367,-0.902480596,13.7664058,11.5286434,14.3612065,12.283169,7.11096914,24.6395939,32.8389949,16.443324,5.17697394,18.9209675
0.316227766,42.1191565,36.7969029,32.6629616,35.8975284,35.8284182,35.020571,37.9148402,40.014878,27.4630535,41.3287162,30.6416462,25.1535289,31.008298,32.7065975,22.4506555,23.2071401,33.9296478,23.5642228,9.96310304,22.9537267,15.1904645,9.65734669,26.3986543,15.9470696,16.0975691,6.44718552,9.57840997,18.2008858,27.529075,12.1046556,9.55721197,27.6950979
0.562341325,55.3218833,61.4600589,50.9791888,50.2198393,58.7890355,57.6683994,55.7812783,51.8624361,38.8236067,45.4609618,34.7323837,41.1359058,34.0342517,42.539888,38.6453284,34.492704,33.1955319,24.7551669,36.6113578,27.5270225,31.6893193,24.4450548,27.0555817,27.7126279,20.5416007,20.1340695,36.7367156,20.3695533,18.0059108,15.1334592,31.8833584,23.1105338
1,73.6871949,68.5623382,64.2694298,72.7883905,74.1299814,76.6385993,66.827014,70.1687988,61.6027565,62.466473,57.5236772,48.5982841,55.0370457,68.2897658,57.6432436,54.6825994,52.6517828,40.795356,34.2690375,28.2737057,36.8048589,44.062247,23.3964785,36.1856862,21.5014782,26.7048261,35.1231359,19.3591516,36.135533,29.8267174,27.5991851,31.6072018
1.77827941,84.2229966,77.018633,81.5421036,83.9315501,83.0817169,78.787224,79.7616861,79.9590833,69.2168692,74.8336684,69.3338379,77.3831814,72.247958,70.1276009,59.0476827,65.3862226,57.6961681,53.9650211,51.3634474,55.7389428,64.355105,53.3264216,61.5607354,52.2855861,47.7391243,33.2124998,53.2938833,44.3627114,36.1802259,43.9178818,40.9444821,37.0399698
3.16227766,85.4693728,83.0500466,91.81289,91.0325778,89.9915902,83.1351482,82.5108524,89.6776468,75.9158486,92.8876769,75.4458459,82.3193194,85.9475935,83.3869666,79.0885169,77.2748321,74.9364575,68.8683716,75.7189989,69.4717553,67.361641,62.7586079,71.3256137,69.3017168,60.2720267,61.9885777,68.5820842,73.7527506,62.3307347,60.7424083,69.1676968,65.591348
5.62341325,90.4425456,86.4697112,87.5906502,87.1438692,90.9444883,85.3119338,89.3378683,86.1259855,89.9208908,97.185275,88.6413244,85.5219607,78.6111789,70.0587554,75.7533532,92.5518716,79.8407224,88.0839846,71.0913725,80.0462521,70.419871,75.8062411,81.8304758,66.2431021,69.3470086,64.9563844,60.6959519,70.1150617,76.3655563,70.8987711,81.7174898,79.5417516
10,93.7340011,87.541001,89.7000849,93.9127125,91.7047436,90.2416991,90.1911344,91.2907476,92.9831602,86.7463279,90.6043025,89.6451273,79.3695303,96.3879911,92.3928312,89.1029499,87.4764187,82.0488781,84.0765168,87.721834,83.2739434,74.8127155,88.6736921,81.1932472,63.8604665,91.9135253,65.7868296,83.4448822,63.5160477,78.4079654,66.591985,55.737457
17.7827941,97.5421755,86.7914013,90.30425,94.8252121,94.2712066,93.9420792,85.3795352,95.9651443,96.443777,92.3737275,80.3206487,83.5792952,98.7908614,89.6043929,80.504721,87.5717967,83.387227,91.9415825,77.2255697,84.4304974,82.6056062,73.9878252,77.403011,91.6552525,85.2461871,87.8206252,65.7389196,86.4029739,86.9552764,85.9212985,76.9358678,73.5048368
31.6227766,97.2450861,85.032555,91.8709892,87.7554538,86.8838983,87.9422281,88.2848296,94.496227,89.5067713,94.8381382,85.491545,98.8640122,85.4613235,90.6214663,88.9208345,91.1127164,96.1499669,87.4301534,86.2357033,86.7843906,92.5232093,77.5884002,88.935693,84.4161331,72.58722,70.8648391,89.7140096,67.2505101,92.5370809,77.7577652,88.5645167,83.4658938
56.2341325,96.2929618,92.0489164,85.4834139,89.9539122,93.5690747,93.0060118,90.7748005,91.8470621,94.9436182,86.0941599,85.7000989,85.7691285,93.6857011,90.5449212,80.2209347,95.2689169,89.0227825,85.4116722,76.878239,84.4669563,95.6427987,69.8424365,76.1026569,83.2686037,78.0913512,69.6867062,77.4539845,75.3884785,73.9049712,87.0474368,71.4171766,83.1275703
100,95.5284659,87.7725184,90.4321419,81.4784482,89.8161786,90.3538535,83.6745878,99.6722175,104.037453,87.5004151,92.7561953,91.7419545,93.5640325,88.011662,88.7741376,91.211372,85.7081183,77.9848285,79.4089568,76.5868435,80.9448625,96.218325,82.3274907,83.1511485,78.9583529,95.8456943,87.1204997,88.4458354,87.4567077,92.7222551,76.804651,81.6007524
""",
"""Dose,G1_R1,G1_R2,G1_R3,G1_R4,G1_R5,G1_R6,G1_R7,G1_R8,G2_R1,G2_R2,G2_R3,G2_R4,G2_R5,G2_R6,G2_R7,G2_R8,G3_R1,G3_R2,G3_R3,G3_R4,G3_R5,G3_R6,G3_R7,G3_R8,G4_R1,G4_R2,G4_R3,G4_R4,G4_R5,G4_R6,G4_R7,G4_R8
0.01,10.0560275,13.0847087,9.09557785,9.60243248,8.50121369,10.9850825,2.86540124,7.82114764,-7.42817945,4.04957227,5.09766232,7.08299592,19.3739599,4.83850706,11.7638453,4.52139338,6.85426849,11.4576981,-2.26037062,15.7411942,7.98893128,11.7704584,9.67291925,9.52984287,14.2826013,1.48505889,14.2979114,1.34435325,8.11186762,5.51564309,-10.9522652,15.4454761
0.0177827941,12.2427751,12.7466691,14.801749,6.35216416,11.6316924,10.9128155,6.74717232,10.4534457,7.28308924,8.11302663,12.272315,15.0037093,10.9976926,10.2054218,8.00206251,8.00142465,17.0920008,17.1385179,6.55140276,2.74879025,4.45064251,4.19124831,6.53294609,3.15287838,20.7330009,17.8122816,6.76159037,0.284693405,19.0424899,11.3353762,6.07510347,12.2851301
0.0316227766,10.0547156,12.3627797,12.0681121,15.9938033,9.91289897,15.9621561,6.03987982,8.77803352,13.5594289,-0.0378231247,7.2392878,2.45735651,12.6766337,13.9960076,11.0368634,11.754179,1.92233807,14.6026256,6.92211095,20.704425,-0.182584918,17.7691726,8.55198012,14.3345613,3.48968904,8.44176019,-1.47973282,11.9529194,19.3339688,7.95001159,16.9246199,14.0765457
0.0562341325,18.6054817,19.7580412,13.9096678,14.18985,17.21092,16.9513794,14.8414986,15.7705186,9.40810518,11.7588265,18.0367472,8.24844146,14.3643269,27.3116937,12.1230864,10.8883071,11.7214762,6.97481813,5.93948148,12.001706,7.56856226,12.5973637,8.18555443,18.6797761,12.5981856,10.5753609,1.71503262,18.3577274,12.0745255,15.2590101,11.7688473,7.63598145
0.1,29.6802061,34.4718816,27.9572765,25.578242,26.5399319,26.9056303,29.4595656,29.6141572,17.6771908,22.4209835,22.4750327,12.3277238,19.7614318,12.789928,12.3808389,10.9543678,16.4137508,11.4859351,10.7030041,2.42401508,9.89626168,16.9676677,18.4777264,5.25150829,9.94480379,17.2815361,8.04873666,16.3495878,5.20662603,9.47382144,2.99945715,6.90940326
0.177827941,31.5498582,40.2313058,33.6040907,36.4514223,39.5786722,40.6080599,31.0575447,34.8124342,21.9664915,26.7231443,31.8299822,27.5389941,12.8210238,21.0878,26.8633353,14.460938,10.6369333,15.3049241,8.9057337,17.8358387,9.88084988,4.66224316,-0.752009324,25.5117085,20.9456114,-1.85957225,-7.06428702,9.39247681,-0.184604515,5.38705569,10.6609724,10.7315573
0.316227766,39.8182436,43.9066507,37.9735594,40.1174533,39.4730617,37.5819733,35.8272077,41.2999914,30.1576311,24.3661859,16.5648022,32.728088,30.1085945,18.7628842,30.7158082,22.499182,18.1302954,25.860772,15.441045,17.1107461,18.7186881,6.18025857,33.6408979,17.858058,29.4088363,21.2870735,17.7388305,16.9967872,6.48641996,29.0233003,3.59350025,25.3483983
0.562341325,52.2241083,51.1849564,50.1955996,50.6854262,51.7569198,51.3630115,52.0692339,49.5522496,45.2436394,44.9150303,38.6050036,58.9617011,33.6069701,35.2188901,41.5694105,40.7626823,40.998613,35.3825607,43.5018655,43.5993432,34.2993191,33.2772803,34.1289547,35.6329046,22.0164209,13.5316284,24.6195799,18.8756723,28.6327701,37.3367427,23.2408116,12.0098381
1,69.9578336,69.2260023,71.8158394,71.0295766,73.7193508,72.9803722,65.9015407,65.358013,66.3636448,61.5992881,61.7025227,65.5661579,59.1769299,69.8327567,63.3032594,67.6443437,60.593161,40.7069951,51.2144577,50.0660877,44.0720185,58.3569466,51.7712739,49.4228189,24.2406827,18.8399551,28.6362411,35.5853469,43.3388181,33.7544216,38.8787729,27.5107582
1.77827941,82.2521328,80.6672517,82.1384362,76.9552909,78.7899005,81.6486575,81.4063166,82.9556099,72.6796525,72.408242,75.9081337,69.9994113,69.8896617,73.7707733,87.7859393,75.2241183,59.7185317,39.1878972,54.1830673,50.2062966,48.6984984,56.011731,59.9791378,52.4929318,21.9749336,38.2582345,26.164918,35.9119052,18.369955,15.8072214,49.2974874,33.9170334
3.16227766,82.4693269,88.7622199,82.024725,86.4218913,89.9608113,91.6216009,84.4037768,78.7325655,74.4686809,77.8221885,73.7805112,76.6406832,77.8178532,76.9199011,80.5450645,79.4328274,51.1799892,63.9409922,61.0686336,62.8270664,58.0580241,63.4605745,62.6474911,58.6690901,51.3422112,52.9824956,39.7500664,51.5693526,65.103313,51.6504016,36.6009843,38.5764515
5.62341325,86.8262608,90.7587819,91.2124624,89.5615613,89.4864577,89.1824618,81.8396008,86.0229798,83.1451784,76.1016433,77.3874765,81.4083883,78.9825121,76.3252472,80.211465,78.8425335,69.295668,68.0494218,84.8693916,73.0106294,71.3361682,78.2576986,73.1031158,78.4890892,68.8819083,56.2913753,68.6108444,63.1813651,63.1834941,73.5331077,68.9142328,75.205043
10,88.1272259,87.2196119,96.8412284,81.8714398,91.7892182,94.1307057,89.7514248,91.890029,77.1184137,85.9862893,76.2906338,82.9730469,80.9953176,84.0364908,86.0598429,86.3736215,83.611118,83.6965423,83.2177926,69.291297,74.4600648,99.9137233,75.7716351,93.7310987,87.8989269,67.9467636,75.7239252,81.9087274,73.9821474,92.8315335,70.2695433,61.9967713
17.7827941,93.2412487,90.4831761,96.5017622,90.2021917,90.4397113,95.0447148,86.5961467,88.4858022,85.0819068,89.9793758,90.21668,84.8375196,83.6288205,85.7658525,98.3300326,84.8498858,85.0201027,78.5378206,79.4283027,85.6075438,82.5770985,87.1558998,95.6091688,88.9505498,71.1849375,71.7459447,71.9792895,92.7460383,78.2371968,90.6798157,69.0740719,77.365741
31.6227766,89.3189083,96.0971884,94.0521136,93.9124763,91.7609573,89.2876244,84.985124,90.4128195,85.4452279,87.3091278,95.023289,80.9233228,81.0454566,86.4052048,94.6410138,85.0585913,83.7483951,82.2453515,83.5787601,81.0329972,83.4500706,77.2713967,85.2822529,83.4945192,90.5921958,81.8309051,77.7395001,66.8987624,60.3907534,79.0269169,81.2202206,94.2407418
56.2341325,95.0461471,88.5069631,97.247659,92.1329955,94.2586006,91.3500706,83.7669965,87.5691277,88.0882097,86.8835502,88.9195425,84.6236334,94.2837048,82.4673518,91.0071411,94.6219927,81.2103398,87.5699868,88.2133976,80.9209481,82.1710888,82.1973827,84.9765595,77.314403,79.663154,83.7931252,77.369037,80.0061262,86.7422675,77.1645318,89.4014485,80.3007676
100,96.6286963,95.4648306,95.4990894,92.6473885,94.9618158,90.5494636,85.3922217,92.7594743,84.3994258,88.2080129,91.9588588,91.1655784,83.6248849,91.4687124,96.5379981,93.3748419,94.6988525,87.0629772,84.0977526,82.4054818,89.6070552,93.5066555,69.4229346,86.7715741,71.3667802,68.674747,99.5093593,81.0535718,75.8967347,103.061063,77.9050366,68.848915
"""]
if __name__ == "__main__":
    main()
