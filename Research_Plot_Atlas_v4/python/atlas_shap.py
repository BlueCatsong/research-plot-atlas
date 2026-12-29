"""SHAP 特征贡献蜂群图  /  SHAP beeswarm   ·   shap
独立均值基线下线性模型的加性归因
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_shap.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   prism   ·   首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。
  02  重叠类别   /   ember   ·   首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。
  03  非线性环簇   /   mineral   ·   首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。
参考入口  https://github.com/shap/shap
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
        "name": "清晰分群",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。",
        "palette": "prism",
        "rows": 264,
        "cols": 7,
        "seed": 1614038228,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。",
        "palette": "ember",
        "rows": 324,
        "cols": 7,
        "seed": 2034046318,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。",
        "palette": "mineral",
        "rows": 360,
        "cols": 7,
        "seed": 238691832,
    },
]
KEY = "shap"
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
        g = D[:, 0].astype(int)
        F = D[:, 1:7]
        labs = h[1:7]
        if KEY in ("tsne", "umap", "pca", "pca_biplot"):
            if KEY in ("pca", "pca_biplot"):
                Z, U, frac = pcaCalc(F)
                xl = f"PC 1   ({frac[0]*100:.1f}%)"
                yl = f"PC 2   ({frac[1]*100:.1f}%)"
            else:
                Z = D[:, -2:]
                pref = "UMAP" if KEY == "umap" else "t-SNE"
                xl = pref + " 1"
                yl = pref + " 2"
            for i, grp in enumerate(np.unique(g)):
                a.scatter(
                    *Z[g == grp].T,
                    marker=o["markers"][i],
                    s=26,
                    c=[P[i]],
                    ec="white",
                    lw=0.4,
                    alpha=0.67,
                    label="Class " + str(grp),
                )
            if KEY == "pca_biplot":
                arrows = U * 3.1
                sides = np.where(arrows[:, 0] < 0, -1, 1)
                ly = arrows[:, 1] * 1.08
                for side in np.unique(sides):
                    pick = sides == side
                    ly[pick] = avoidOverlap(ly[pick], 0.5)
                for i, (u, v) in enumerate(arrows):
                    a.annotate(
                        "",
                        xy=(u, v),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=ink, lw=1.3, shrinkB=0),
                    )
                    tx = u + sides[i] * 0.32
                    a.plot([u, tx], [v, ly[i]], lw=0.65, c="black", ls=":", zorder=3)
                    a.text(
                        tx,
                        ly[i],
                        labs[i],
                        ha="left" if sides[i] > 0 else "right",
                        va="center",
                        fontsize=8.4,
                        weight="bold",
                        bbox=dict(fc="white", alpha=0.88, pad=1.2, ec="none"),
                        zorder=5,
                    )
                a.set_aspect("equal", adjustable="datalim")
                a.margins(0.16, 0.14)
            legend(a)
            axes_label(a, xl, yl)
        elif KEY == "silhouette":
            sv = clusterSilhouette(F, g)
            offset = 0
            yt = []
            for i, grp in enumerate(np.unique(g)):
                z = np.sort(sv[g == grp])
                rows = np.arange(len(z)) + offset
                a.fill_betweenx(rows, 0, z, color=P[i], alpha=0.77)
                yt.append(rows.mean())
                offset += len(z) + 9
            a.axvline(sv.mean(), c=ink, lw=1.4, ls="--", label=f"Mean = {sv.mean():.2f}")
            a.set_yticks(yt, ["Class " + str(v) for v in np.unique(g)])
            axes_label(a, "Silhouette coefficient")
            legend(a)
        else:
            coeff = np.array([0.65, -0.40, 0.32, 0.22, -0.12, 0.08])
            phi = (F - F.mean(0)) * coeff
            imp = np.mean(abs(phi), axis=0)
            rank = np.argsort(-imp)
            for i, j in enumerate(rank):
                if KEY == "shap":
                    c = (F[:, j] - F[:, j].min()) / max(np.ptp(F[:, j]), 1e-12)
                    z = phi[:, j]
                    edges = np.linspace(z.min(), z.max(), 24)
                    bins = np.digitize(z, edges)
                    u = np.zeros(len(z))
                    for v in np.unique(bins):
                        pick = np.flatnonzero(bins == v)
                        u[pick] = (r.permutation(len(pick)) - (len(pick) - 1) / 2) * 0.026
                    im = a.scatter(
                        z, i + 1 + u, c=c, s=13, cmap=div, vmin=0, vmax=1, ec="none", alpha=0.82
                    )
                else:
                    a.barh(i + 1, imp[j], height=0.59, color=P[i])
                    a.text(
                        imp[j] + 0.013 * imp.max(), i + 1, f"{imp[j]:.3f}", va="center", fontsize=9
                    )
            if KEY == "shap":
                f.colorbar(im, ax=a, label="Feature value (scaled)")
                a.axvline(0, color=grey, lw=0.85)
                xl = "Linear SHAP value"
            else:
                a.set_xlim(0, 1.17 * imp.max())
                xl = "Mean absolute linear contribution"
            tickText(a, [labs[i] for i in rank], True)
            a.set_ylim(len(rank) + 0.63, 0.37)
            a.grid(False, axis="y")
            axes_label(a, xl)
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


def tickText(ax, lab, y=False):
    (ax.set_yticks if y else ax.set_xticks)(np.arange(1, len(lab) + 1), lab)


def avoidOverlap(y, gap):
    order = np.argsort(y)
    z = y[order].copy()
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] + gap)
    z -= np.mean(z - y[order])
    return z[np.argsort(order)]


def pcaCalc(F):
    X = (F - F.mean(0)) / F.std(0, ddof=1)
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    U = vt.T[:, :2]
    U *= np.sign(U[abs(U).argmax(axis=0), np.arange(2)])
    return X @ U, U, s[:2] ** 2 / (s @ s)


def clusterSilhouette(F, g):
    from scipy.spatial.distance import cdist

    M = cdist(F, F)
    u = np.unique(g)
    S = np.zeros(len(g))
    for i, row in enumerate(M):
        same = g == g[i]
        if sum(same) <= 1:
            continue
        within = row[same].sum() / (same.sum() - 1)
        other = min(row[g == c].mean() for c in u if c != g[i])
        S[i] = (other - within) / max(other, within, 1e-12)
    return S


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
SAMPLES = ["""Class,Speed,Load,Current,Motion,Force,Torque
1,-2.78899973,-0.307537384,1.67010248,0.781649808,1.03917133,-0.801857075
3,-0.276030175,2.41813354,1.32489417,-0.97281969,0.30687862,-0.963356435
3,-0.4570913,1.28149682,-1.45671435,-0.877986739,1.57067074,-0.0734730917
1,-1.95354113,-1.21878505,2.67189376,-0.755425205,1.8030129,0.429680388
2,3.65144184,-0.243376303,-2.35179822,0.619197675,-0.0434718706,0.304034727
2,1.67507026,-1.35585899,-2.08122628,1.9748209,-1.17246153,1.57641719
2,1.91158482,-0.257844426,-2.07021324,0.834321278,0.500795729,1.06823953
2,4.00342956,-0.902739423,-0.990505726,1.46406249,-1.79739142,1.23785994
2,3.08711642,-0.216609825,-1.85237185,1.8736878,0.288079468,1.60237421
2,1.22482737,0.135925976,-1.99613723,0.997052149,0.399982744,1.52864993
1,-2.40368234,-0.847930667,2.30111318,-0.205397448,1.25151707,0.433027826
2,2.519831,-1.23180543,-1.42504439,-1.19961018,-1.4283478,0.800199791
3,0.532314725,1.81929201,-1.94234456,-1.10031783,1.69970067,-1.23049327
3,0.670929383,2.11307193,-0.149364211,-1.22094505,0.314407451,-0.707839117
1,-3.30116632,-1.67713816,1.21271306,0.549808906,2.66819755,0.781438506
1,-1.96658263,0.257942237,3.5372445,0.0999741704,1.1193564,-0.0856695945
2,1.96935194,-0.513949971,-1.73755082,3.34736965,0.566318463,0.717805265
2,1.33937972,-0.636205927,-2.22331988,2.37048864,-0.287436697,0.659904344
2,0.446114591,-1.33426441,-2.58543804,0.395205798,0.541193062,0.256010151
1,-0.997460995,-2.81928897,1.77900355,0.915970726,0.658463077,0.776954679
1,-2.2734626,-1.56489855,2.10712437,0.887160269,0.878901074,-0.446521355
3,-0.697112595,2.06233838,0.0860578994,-0.0350218517,1.75267271,-0.802395617
2,2.98212427,0.293109596,-2.65743829,0.331579093,0.0770909674,2.06281727
2,1.60570306,-1.0246589,-1.24001902,1.7823377,0.319574839,1.982769
2,1.97054968,-0.108865578,-2.12896602,1.15682866,0.255963062,0.758567347
1,-2.72920855,-1.83187872,1.92020816,-0.464182279,2.0623833,0.119266557
3,0.0895167206,0.739351654,-0.0721850726,0.273925895,0.585400943,-1.44928294
2,3.08748588,-2.59949083,-1.29793156,1.08172552,0.161347713,1.14940551
3,-0.304003573,3.14851878,-0.805938432,-0.652885997,0.616949113,-1.92853973
3,0.933158009,2.50177135,0.764581098,-0.251956023,0.56299872,-1.3290555
2,2.11289359,-0.605317433,-1.2704344,0.893383585,-0.534806062,1.5613304
3,-0.0942397752,1.35023641,0.314550852,-1.35189616,0.985989826,-1.62584703
3,-0.843872787,2.27021389,-0.350939369,-0.732091021,-0.984301552,-0.962619036
1,-2.83593684,-2.39469662,3.54728859,-0.751151639,1.86125063,-0.24418901
2,2.31675074,-1.04033716,-1.23905135,0.200140317,-0.468977415,0.794727044
3,-1.07157474,1.90488334,-0.0256182682,-1.82698764,1.52868736,-1.19797044
3,0.602174878,0.652903266,-7.18320361e-06,-1.81930911,1.31924554,0.036691036
1,-2.97362333,0.29729949,2.59002175,0.277491186,1.55146056,-0.19632522
3,1.06231315,1.09988159,-1.04139506,-1.44740719,0.648269928,-0.18550017
3,0.383230678,1.96698106,-0.498365069,-0.944649739,1.43518904,-1.61430797
2,1.59773659,-1.26175696,-2.71910249,1.0601655,0.0209625715,1.78272313
2,0.790741638,-0.461255317,-1.54351659,0.749906873,-0.509072555,1.15468985
2,2.58378242,-0.350580487,-1.29994072,1.07179216,0.285232418,0.909598431
2,2.99022754,-0.549259991,-1.62683057,0.321159505,-0.853820803,1.90926988
1,-1.99456174,-0.728355418,1.68087698,-0.64897488,1.28145575,-0.587030175
1,-1.53347961,-2.596013,2.33540802,0.928616165,1.23976362,0.768945369
2,1.08067033,-1.94457947,-0.937073097,0.699605916,1.59647875,1.48558421
1,-1.86545799,-2.02002942,1.6235971,0.882457231,0.823323416,-0.180118284
3,1.1118775,3.53775248,0.530816621,-1.70676488,1.03440432,-0.526612643
1,-1.96257543,-0.839980987,1.29168517,-0.0962808716,1.23868404,-0.831754791
3,0.163573814,1.94369343,-0.992921268,-2.21670484,-0.720876404,-2.36651497
3,0.93046611,2.5852656,-0.144450244,-1.13131138,0.576845127,-1.43134833
3,0.166519595,2.47043581,-0.570911428,-1.50002412,0.652965361,-1.15692423
1,-3.36706211,-2.48990901,2.22565273,-1.65466883,1.23946073,-0.362301752
1,-1.92732207,-1.69676986,2.07316767,-0.048557079,0.887504333,0.594383825
3,-0.585850019,1.76820775,0.0505443175,-0.686548494,2.01836812,-0.414188437
1,-1.07112354,-1.46318506,2.59909071,0.135406623,1.50461538,0.671349071
1,-2.28917911,-1.76274186,2.82747494,-0.670501032,1.41604846,0.231405317
3,0.373161157,3.07422304,-0.584830616,-1.54355836,0.0364999414,-1.23615868
1,-1.23426041,0.457736944,2.55005141,0.720701319,2.71492793,-1.30239364
2,1.34752426,-0.931698713,-2.42046623,0.263682994,0.0157936144,2.29887722
2,3.02816819,-1.38198755,-1.65281478,-0.609414964,0.763420507,1.15543151
2,2.20731425,-1.03128399,-2.35804508,0.436068583,1.46116704,0.74219586
2,2.06069547,-0.207468721,-2.64855339,0.228522587,-0.104748043,2.02028184
2,1.9647199,-0.778513391,-2.63374333,1.69797757,-0.709106656,-0.893247602
3,0.26630969,1.07580351,0.18692139,-1.56843091,0.589251114,-0.0149314282
2,1.74566153,-1.48064851,-1.4023961,0.829738685,0.21123208,2.40611479
3,-0.260982025,2.67622321,0.386486664,-0.886844104,0.795106103,-0.803372056
3,0.274280114,1.26187746,-0.589700108,-1.98874868,1.13207344,0.302320085
1,-1.912838,-0.288918715,2.38945948,-0.521132071,1.64338503,-0.135036127
1,-2.95777007,-0.436131326,2.70301759,1.29927499,0.782706135,0.422119733
2,1.02253837,-0.578808198,-3.03204692,0.934315213,1.02742397,1.2116226
3,0.342933094,1.61963528,-0.56073532,-1.51538928,0.332921953,-1.52142466
3,-0.995654534,2.47174959,0.507566186,-1.96072847,1.39859588,0.313761178
2,2.73656498,1.1812656,-1.86742526,0.348506268,1.09034092,0.529400863
1,-1.61501408,-2.09249877,3.17855416,0.70573271,0.99888569,0.44219236
1,-2.76740527,0.476716512,1.78246476,-0.883153162,1.81800614,-0.109201907
2,1.5486957,-3.10856982,-3.72197665,0.495572233,-0.41435402,0.77278309
2,1.06745957,-1.23029199,-2.92992053,1.59329328,-0.740532647,0.700023053
3,-0.557250263,0.742274476,0.228861065,-1.1622842,0.971872985,0.424412513
3,0.0942846033,1.09396,-0.42772185,-0.900601112,-0.0663899152,-1.2436325
3,-0.271683038,1.68274018,0.185529895,0.657062246,0.839737115,-0.478738419
3,-0.809076678,2.53722194,0.765518978,-1.19077084,1.00992803,-0.44932117
3,-0.0804794846,4.0469292,0.268807546,-1.55069602,1.11448179,-1.45911285
1,-2.6122287,-0.785465791,1.07829989,-1.28323966,2.17164716,-1.24265058
2,2.59949812,0.0448962421,-1.65862749,-0.358618284,0.189263218,-0.416290939
3,0.517281308,3.78278119,-0.902594287,0.262303003,1.84189156,-0.850849406
3,0.484617957,1.4041135,0.157363714,-1.70138849,-0.679383335,-3.01913807
2,2.05379903,0.687308615,-1.2170726,1.93693837,-0.155708355,3.32315539
2,1.41970812,-0.67940169,-2.75187479,1.01701582,-1.79556638,1.15188444
1,-1.86989469,-1.4382695,1.69692285,-0.492637655,1.05732953,0.905371637
1,-1.40350873,0.311110923,2.71241958,0.199277056,1.3182441,0.29979118
3,-2.04745036,2.35007665,-1.09145562,-0.491827473,1.14071486,-1.34071839
1,-3.06950083,-0.580826221,1.59341571,0.995558329,2.39432519,-0.202750314
3,-0.174386403,2.87092886,-0.837037597,-1.36527079,1.14261475,-1.68953408
2,3.60557667,-1.99888914,-1.44897036,0.673597506,0.812832648,1.35348207
1,-2.84620791,-0.695319966,2.4822072,1.07073103,0.645039437,0.469882816
2,2.40289518,-1.74689989,-1.71116956,1.05955765,-0.494664346,0.760638981
3,1.3147094,1.47778673,0.0083205045,-1.82485021,0.994496942,-0.780026579
1,-3.7964016,-2.03114593,1.07951857,0.471584531,0.424606293,0.637045312
1,-2.45586561,-0.713350503,2.37223065,-0.542669439,0.922844441,1.8972169
1,-2.29411982,-0.566683401,1.87203645,0.551601853,1.47615864,0.151211428
3,0.885880396,2.03109231,-0.509504274,-0.779843661,0.791948883,-1.05114312
3,0.95006794,2.87315374,0.145915582,-1.86317456,-0.493738111,-0.142642856
3,0.0284825735,1.58081672,-0.306862401,-1.98864058,1.10312326,0.0749001327
2,0.744888098,-1.95832094,-0.281028922,0.44664172,-0.378386887,2.21127014
3,0.680389014,2.27795553,-0.215386062,-0.969900006,1.35356818,-0.730810107
3,-0.450113194,2.57600556,-0.555865535,-0.485280783,0.604437976,-1.11858621
1,-2.22710936,-0.22486748,2.04773247,0.267819671,1.7507166,-0.250348889
3,0.110690604,2.4660854,-0.0996946444,0.283478922,1.86829172,-1.50659302
3,-0.352302037,0.542503335,0.067592503,-1.33920777,0.694210973,-2.71933926
2,2.26200161,-1.52215556,-1.93884836,1.60749976,-0.0083237769,1.90964272
1,-3.37154169,-0.433569738,3.40223457,-0.0184325255,-0.683905916,1.92912756
1,-2.93851229,-2.29559305,0.786891123,-0.173383635,0.229405738,0.442391983
1,-1.95213627,-1.01746016,2.46976772,-0.217536602,2.70994436,-0.802365594
1,-3.10676186,0.222224968,2.17533943,-0.82344434,0.376053054,-1.04040197
2,2.00081223,-0.91916838,-2.11965725,-0.356072173,0.259533874,1.79998105
1,-0.53741799,-0.634557041,2.25296592,-0.729218589,0.792622866,-0.787552494
2,2.8268219,-0.326479812,-2.19407032,1.56488282,0.421165459,1.02901782
1,-1.97716103,0.092900401,2.14640356,1.37782042,0.300578843,-0.132348149
1,-2.19490491,-0.823157445,2.12788727,-0.0626658998,-0.206514697,-0.0202332543
2,-0.146541012,-0.55991068,-3.28975218,2.23415533,-1.09971373,0.25670938
3,-0.698405317,1.56737756,-0.886987317,-0.163552883,1.6789212,-0.756421856
1,-0.577579965,-1.21299189,2.43287242,0.898127072,-0.913354353,-0.76532126
3,0.0161511521,2.75351275,0.620956469,-0.771394698,1.71935405,-0.0444124168
1,-1.93586923,-0.0668936662,2.57219365,-0.704596983,2.02414131,0.773165466
2,2.63491093,-0.866136414,-1.5182515,-0.80103893,0.550604533,-0.133462255
2,2.15735659,0.115724039,-1.91034573,1.00039382,0.234521367,0.725726858
3,-0.548282399,1.29667698,0.37435096,-0.996963275,1.73417932,-1.18528776
3,1.12723229,1.96931324,0.806466579,-0.649231114,0.953921001,0.24846934
3,0.467723962,1.7927371,-0.75420664,-1.48753614,0.594382227,-0.040106762
2,2.7415031,-0.056420468,-1.4492223,1.02403874,-0.054104574,0.373497878
1,-2.8352347,0.375714145,1.12630289,1.05860745,-0.0355981657,-0.37602102
3,-0.9867618,1.33453421,0.080002705,-0.859798718,2.14139107,-1.1136744
1,-2.51023816,-1.64729951,3.01839727,-0.434458099,1.83078653,-0.483229788
3,1.43220581,0.802528025,-0.183714444,-1.19692552,1.17504028,-1.68561346
2,2.17052474,-1.08501988,-1.74542417,0.295326634,-1.18205359,0.987416649
1,-2.31769621,-1.08566737,0.981333767,0.666714935,1.57088128,-0.837235911
1,-3.03440655,-0.698081998,2.87389104,-0.28901426,-0.0259866673,0.0354878663
3,0.700008058,2.48882367,-0.246454958,-0.72084945,-0.189258176,-2.18805106
2,1.9091462,-0.710274054,-2.13917334,0.762767481,0.375799048,0.473954643
1,-2.68337114,-0.499740638,1.17250738,-0.25515811,1.49067835,1.77546268
2,2.06762592,0.925528155,-3.03758572,1.74550025,-0.178548594,1.27826371
3,1.33141089,1.42464212,0.921993255,0.695249405,1.32192091,-0.261098064
2,2.16211821,-1.61790515,-1.34880063,1.75579586,-0.576996207,1.54268866
3,0.247201821,1.44953505,0.0654346615,0.754265659,1.27864748,-0.375542764
1,-2.34354194,-0.298303857,1.34189541,1.1437161,0.363831894,-1.4540398
1,-3.8215827,-1.57387914,1.83267187,-0.193257721,0.867903511,-1.06296323
2,0.944876935,-1.17221631,-2.88931252,1.3184761,0.529604577,0.867895942
2,2.11822877,-0.772697465,-1.74474996,0.826584614,-0.488727948,1.45580996
1,-1.73476802,-0.593572096,1.53534256,-0.199573874,1.60917136,-1.25858999
1,-1.40722,-1.50926609,2.20484326,-0.284062093,1.38701094,0.78446295
2,1.93162383,-1.92244741,-1.71917235,0.885259796,-0.0940339892,0.380192512
3,-0.725828809,2.25395474,0.65647983,-0.254193707,0.654002582,-2.21617096
1,-0.520539205,-1.5035732,1.52836291,0.867363622,0.963650189,-0.0400800318
1,-1.88092137,-0.81663767,2.21606451,0.741331379,1.53227117,0.910811512
2,2.35644362,-0.879249401,-1.80115368,1.43653554,0.673782005,-0.104127537
1,-2.52002896,-0.0822367245,2.44335077,-0.0301329819,1.1640844,-0.259562338
2,1.75514746,-1.57038462,-2.68002532,1.08930836,0.13446015,-0.432915531
3,-0.337783118,2.02081701,1.26052833,-1.38534055,2.3433005,-0.674501172
2,3.18425081,-1.08775613,-1.45116805,1.10848745,0.250303019,1.34998679
1,-1.04889224,-0.298066963,2.94208884,-0.291067438,1.80539158,1.77184847
3,0.78658664,1.90983706,-0.569966848,-0.77020777,1.54742019,0.204774254
2,2.08976905,-1.05580218,-2.67266689,1.22959122,1.12813653,0.796731079
2,2.21179341,-0.380792844,-2.02584561,0.955330605,-0.632989436,0.341262583
1,-1.68081894,0.438712224,2.21302207,0.257495264,1.58838685,1.68809732
2,2.56218906,-1.31411272,-2.43196666,1.31800379,1.08954499,1.60178986
3,-0.326125489,1.48271858,0.944258047,0.182632472,2.01779699,-1.24156378
3,-1.14806627,1.82146106,0.376796274,-1.63885999,0.285468486,-0.873784134
1,-2.88718354,-1.76797812,0.0669195532,-0.813443512,-0.0843351405,-1.13503652
1,-0.861849719,-0.845401841,2.45493504,0.0650812073,0.50954143,-1.11106488
3,1.28008633,2.02313558,-0.332175824,-0.578656409,1.28206988,-1.66040935
2,1.61159049,-0.693418941,-1.79906014,1.98830672,0.0726858642,1.73526017
1,-0.838099341,0.377056174,2.24935664,0.257144359,0.158012245,0.183417967
3,-0.0564243339,2.66764939,0.359321256,-0.578687166,1.10137553,-0.304251351
3,-0.0665520106,1.46452284,0.451807946,-1.13060395,1.61126549,-1.70969987
2,2.61599437,-0.662070251,-2.9099409,0.316635373,1.39609736,1.03179195
2,2.45386781,-2.04812478,-2.52843111,-0.818731185,-0.705491613,1.33117495
2,1.63065206,-1.87679038,-2.58033115,0.930387324,0.615991012,1.04529823
1,-1.51738465,-0.278999136,0.90308946,0.663290049,2.08747906,-0.825815915
3,-0.325988938,3.1282955,-1.12067974,-1.07593249,1.21864524,-0.076295623
1,-2.33902762,-1.48006294,1.87351227,0.0661180664,2.34077567,-0.526911908
3,-1.17570656,2.55611046,-0.3761788,-0.473153671,1.34340162,-2.23213727
3,-0.662074857,3.16617113,0.388222438,-0.575206288,1.28499337,-1.35884997
3,0.330699551,1.48536448,-0.000362254873,-0.639751088,0.0248774727,0.320651694
2,1.2281195,-1.06100253,-2.86476694,1.39823981,0.0965417114,1.03170379
2,2.81023396,-0.597924489,-2.30790922,1.0382154,0.338328633,2.21196246
1,-1.76243736,-1.97072262,3.38389257,-0.270510297,0.708830139,-0.0590244399
2,1.13665699,-1.56589087,-1.27898199,0.935376998,-0.372084531,1.83639998
1,-1.2753521,0.165842352,2.51527672,0.164642631,0.814442393,0.738880367
3,0.413251482,0.890858708,-0.107010894,-1.49485368,1.65491372,-0.839110902
3,-0.786593211,0.0621961859,0.0612005847,0.115251971,1.39405108,-1.70518133
3,-1.59827486,3.2248882,0.513880914,-1.71937321,0.958794125,-1.72375409
1,-2.10096672,-1.33892243,2.25076866,1.22698548,1.0467523,0.120347164
3,0.252230045,2.71776408,0.632697668,0.118695517,1.65376157,-1.46525798
1,-1.46769246,-2.04728473,1.94482138,0.23159671,1.04124034,-0.00532093413
1,-0.554542072,-0.920433284,2.02636216,0.613829351,0.857506039,-0.000171859059
3,-0.790120978,1.06460395,-0.585375573,-0.425985777,1.30443545,-0.862762941
2,3.0369177,0.660605484,-3.5885248,0.924517438,-0.864495689,0.39579123
3,-0.213848732,2.35374826,0.0481721662,-0.178782504,1.22171191,0.249124318
2,0.613749322,-1.51361349,-2.23468212,0.516296846,1.12433635,1.09809736
1,-2.68473132,-2.32803551,1.69283889,-0.635680913,1.12781665,0.150860356
1,-2.43283786,-0.553854497,3.24167117,-1.79752445,1.25357468,-1.41668914
2,1.88423926,0.0862690126,-2.18254693,0.351567779,-0.175377824,1.44486443
3,0.01205637,1.90744596,-0.576220277,-1.95896946,0.303703308,-1.24617183
2,1.1465729,-0.594281225,-2.53656764,0.852366837,-0.137175229,1.51586505
2,1.19557744,-2.35991505,-1.9889851,0.641312534,0.0164482523,1.0705553
2,1.92111895,-1.28789683,-2.29750578,1.99594525,-0.314540002,0.254797146
1,-1.30860057,-0.210197353,2.70498248,-0.266429671,0.640109421,0.159243091
2,1.47971688,-0.337839134,-2.62856307,0.0314575805,-0.719097658,0.0831681673
2,2.31578768,-1.13335344,-1.08935949,-0.305162987,-0.805835118,1.9193133
3,0.244208065,1.79992196,0.609567545,-0.398396225,1.31307668,-0.268456526
2,3.04162036,0.636259438,-2.22297073,1.06061331,0.512602415,0.901333235
2,1.79327557,-1.95542319,-1.04817778,0.519425545,-0.0103857474,0.755013735
1,-1.14411273,-2.29399092,3.19366815,-0.452336743,0.753286886,-0.661460906
2,2.57343216,-0.874106509,-2.73736793,1.3112156,-0.23779996,2.88356391
2,1.37871515,-0.593668393,-2.6791861,0.468239719,-0.101490132,1.29851089
1,-1.90621636,-0.450842844,1.71559628,0.821579839,0.89752102,0.206726404
2,2.35569234,-1.03708743,-2.66056237,-0.50851708,0.621288477,0.560694184
3,-1.19808287,1.93615641,-0.975159966,-0.856374736,1.75518635,-0.867545929
2,2.07797436,-0.078572036,-2.01155827,1.20546758,-0.332242851,0.181568064
3,-1.37731169,3.27968119,-0.497794889,-1.58544243,1.10835465,-2.37862187
3,0.844810126,2.30151673,-0.00195919548,-2.29466954,1.02430382,-0.99847851
1,-1.00623106,-0.983196522,2.62963281,-0.23008888,1.42037202,-0.260347454
3,-0.548103641,2.05515048,0.246896144,-1.58204385,1.01039456,-1.79711228
2,0.0624317984,-0.72641685,-1.72133527,1.60802598,0.806611485,-0.452499528
1,-3.106572,-1.5679764,0.725369497,-0.770929511,0.213227707,-0.525148865
3,-0.691826765,1.6842852,0.873643455,-2.11493325,0.564541933,0.0872840535
3,-0.939738851,2.27238735,0.609708782,-2.51098094,0.826791307,-0.498137404
1,-1.92814876,-1.27430054,1.65539374,1.92537512,0.712043175,-1.84156176
3,0.261684011,2.12425015,-0.474284673,-1.30469423,1.47772915,-1.12091494
3,0.489876404,3.23466093,1.06490648,-0.381067982,2.42650741,-1.00880564
1,-0.677115264,-1.08374832,1.85418016,-0.792279798,0.251427196,-0.46875848
3,0.0469713373,2.63865959,-1.33975631,-0.464426334,0.667377709,-0.597619161
3,-0.128897893,1.93110375,-0.594047678,-1.108,0.776012022,-1.31358186
2,3.35532173,-1.5790815,-2.45423428,-1.47794063,-0.036675525,1.86136351
3,-0.106931712,2.31827425,-1.07680472,-1.43191707,1.91815879,0.213845446
1,-1.67021285,-1.51412759,2.11790833,-0.0195140025,1.55826711,0.302494054
2,0.894942535,-0.241389878,-2.78812055,2.2231089,-0.983161807,0.795036374
1,-1.7803631,-1.7073006,1.28100951,-0.0105662317,0.998058366,-0.856745114
1,-0.683152482,-0.791445504,1.0544397,0.822914566,1.05173301,-0.384353454
1,-0.848063651,-0.490779864,2.24930887,-0.228914512,0.929707458,-0.602011079
1,-2.63590238,-1.78468063,0.661076014,-0.168058657,1.93998992,0.405920263
1,-0.434460906,-1.60230958,2.72862888,0.925843091,-0.550519859,1.57933621
1,-1.51698184,-0.290364472,2.44198734,0.43550032,0.88532207,0.518643537
2,2.66299611,-1.87594595,-2.11819636,1.03538865,-0.232515501,1.64069831
1,-2.47559112,-1.34937134,2.20569201,-0.429553851,2.16777951,0.606861709
2,2.54676911,0.322132569,-3.48178709,1.0698414,-0.307649677,1.14415596
3,1.06541106,2.75979248,-0.5180352,-0.399015589,0.843691258,-1.48998547
3,-1.37391244,2.46004349,1.73562367,0.313348394,0.882152599,-1.55613681
1,-2.04689663,-0.975747729,2.6606884,-0.514123391,2.98294211,1.31322429
2,0.583469768,-1.54214095,-1.40002366,0.144132096,0.251666897,1.43290852
1,-1.20161739,-0.952362022,2.28316083,-0.554720701,2.077806,-0.059481325
3,-0.704512048,0.827247387,0.895438891,-1.38766942,1.65071626,-1.94208874
2,2.48056262,-0.737270652,-1.89587559,1.80342944,-1.15378274,2.07099183
1,-1.19262307,-0.451570901,1.93713916,1.00544012,1.33557834,-0.766673071
1,-1.89330013,-0.585445776,2.01643151,-0.23271889,1.60874019,-0.42574998
1,-2.07071065,-0.721334135,1.58701763,-0.366271877,0.550069463,0.623838129
2,2.06285147,-1.45009234,-2.72053719,0.979487135,-0.134604219,0.695529505
2,2.27049707,0.0115535904,-2.11407738,0.179021135,0.810869282,-0.177298101
2,1.61864509,-1.49964133,-2.53262406,1.9121449,-0.066283914,0.308856937
3,0.545107544,2.30459636,-1.28489831,-0.201674573,1.91580851,-1.76956618
3,1.02896281,1.29639099,0.484922526,-1.15584407,1.39950688,-1.5147823
1,-0.901594213,-1.26904091,1.52029206,-1.02719618,0.2170996,-0.609893001
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
3,0.903556088,2.24543916,-0.0562956272,-0.627633726,-0.98057421,-1.87042684
1,-0.871459637,-0.765787513,-0.0236217312,-0.259081604,0.364721608,-1.53466332
3,0.570902467,0.311088869,1.31687967,-0.956422509,1.53441468,-0.253186714
2,1.1122361,-0.315848605,1.56578656,0.49662518,0.236699993,-0.47443467
3,0.790926856,-0.280249286,2.05657107,0.0742270412,-0.93815076,-1.15811059
2,1.0502212,1.88518521,0.927453129,0.424641618,1.67254599,2.12040882
2,0.1437366,1.20317192,-2.38117769,0.151855892,0.154469318,1.27320752
1,-1.64685644,-1.57804995,1.46190448,0.403180076,1.08721937,1.27274966
1,-0.818131272,-0.511654006,0.44471847,-0.0694378812,0.872348832,-0.81879791
2,0.61321208,-1.74396536,-2.69759294,1.08691667,-0.458407952,-0.648736044
3,-0.562828575,1.12308488,-3.39683964,0.212019666,0.824460727,-1.59199119
3,-0.759932145,3.62336746,0.644939729,-0.776408984,1.11873633,-0.16581139
3,-0.445872009,2.08159664,0.547247845,-1.18245218,0.573178495,-2.00303075
2,2.00676081,-1.00877786,-1.69256537,1.02376648,0.603168868,0.507912484
3,-0.168115448,-0.885924678,0.328901121,-0.371330401,0.37831007,-0.789823289
2,0.270695062,-0.753308832,-2.02818939,0.235023249,0.319090095,0.396358509
1,-1.27391248,0.211872084,0.899168049,-1.26849262,0.0357647864,0.074943731
1,-0.196897638,-1.20542943,2.2884959,-0.117787269,-0.697177182,1.19393956
2,1.39990932,-1.28453603,-4.05354761,0.0957796945,0.365403965,0.663988754
1,-0.96955581,0.718131315,1.21811342,0.00300551641,0.22895037,-0.753940772
1,-1.32739884,-0.599564103,0.766255833,0.321879157,0.0456943769,-0.437265084
2,1.01910328,0.26180902,-0.0912965746,0.429979649,-0.52872765,0.342703984
1,-2.28365935,1.24890587,1.82069474,1.12878519,0.733538362,0.934132907
1,-1.0906039,-1.15903843,0.189441681,-0.00647492644,0.467913923,1.55540851
2,1.58280422,2.06580008,-1.65992249,0.764917126,-0.679756693,0.876163684
3,-0.261763638,1.80788392,-0.738570443,-1.02625058,1.5663614,-0.660443643
1,-0.536715158,-0.0084504099,1.53917438,-0.495263471,2.28140691,0.433187096
2,1.62845796,-1.09576461,-0.584948663,0.343857036,-1.77107923,0.369294592
2,1.35505879,-0.902920708,-0.221707391,0.465428922,0.430907912,-0.629932538
1,-1.36073618,-0.425522264,1.23920085,-0.661197282,0.368348965,0.119245053
1,-1.46302772,0.303130788,1.67259651,-0.598920902,1.16154218,-1.98473327
2,0.301938886,-0.362124283,-1.57703759,0.199302021,-0.652577136,-0.312797168
2,0.335409891,-2.06417336,0.0143809043,1.25680402,0.158096329,-0.357949673
3,-0.850433311,0.946827402,-3.06000627,-0.287098774,0.522941713,-1.12468906
3,0.908496572,2.60920524,-0.466788636,-0.451345252,0.711931882,-0.61498246
3,-0.287027142,1.45319683,0.543714586,0.352950176,-0.581498587,0.283948184
1,-1.6276655,-0.547921678,1.83743214,0.41552657,1.03809882,0.627887478
1,0.492058118,1.97050362,1.3942449,0.148966501,0.884652705,-0.185004481
2,4.10847103,0.419352562,-0.573333916,0.78646514,-0.709230009,-1.03798771
3,0.510564344,2.51685286,-1.0816009,-0.844681003,-1.70927241,-0.684655623
3,-1.73972266,-0.618528142,-3.33447708,-0.403653855,0.658268122,-2.72305912
2,1.66751662,0.130082238,-1.50992413,1.05578445,1.39326344,-1.043109
1,-0.375053055,0.598664831,1.51868129,-0.0575016331,0.327759948,0.917801326
1,-1.59686345,-0.905973201,1.72604529,0.803714611,-0.381532787,-1.57823065
2,1.37224961,-2.57775393,-2.65681366,0.597979366,-0.888308155,-0.443770326
2,1.48337817,-0.288547506,-1.5595806,1.32506941,-0.832292226,0.33898229
2,2.02276943,0.620365119,1.18521591,0.854315985,-0.936030005,1.7466838
3,1.02952663,2.37070044,1.68178642,-0.275267508,0.28040802,-0.567589115
3,0.657718962,-0.482868748,2.66743663,-0.604188954,0.49416409,-1.00406282
1,0.94810213,-1.17507541,2.55983499,0.390306074,1.05819101,0.796622001
2,0.862828936,-3.24295474,-4.3341515,1.11809134,1.46285872,0.386704654
1,-3.52331646,2.0761277,0.37749872,-0.31481619,1.41109597,2.21656596
2,0.984193039,-1.55082794,-1.92182738,0.756066075,-0.379030262,-1.24011336
3,0.297038834,-0.101080255,0.269540016,-0.547203213,0.00313007748,-0.0157370641
2,1.0727592,-1.28358629,-0.436452613,0.0784526918,0.305675774,1.26356664
1,-1.74802815,1.37203992,2.60082285,0.473417494,-0.326649536,1.34006282
1,0.0388870936,-1.72487871,0.3617912,0.689324213,0.250743593,-1.41764326
2,3.31763287,-0.177673568,-1.24202946,1.87303172,-0.342247981,1.74379089
2,1.09473655,1.84218948,-2.30712026,1.47935388,0.378849661,-0.496514191
3,-0.633233726,0.545499985,0.869491499,-0.759305453,-0.35320684,-0.951679168
3,-0.753360159,-0.272972805,-0.111703018,-0.777304198,0.0671424345,-2.20720369
1,-4.18823002,2.04710579,2.17675197,0.526779928,-0.371233879,0.19135926
3,-0.805290653,-0.603858406,1.11462565,-0.56901338,0.619921414,1.37473765
1,-0.167944123,-2.91393729,1.50906301,0.0421057138,1.17925952,-1.74141379
3,0.278641222,4.69027804,1.82251525,-0.47530373,0.811198385,-1.95500709
1,-0.81719299,-1.37889454,1.41911156,0.521312876,-0.184038632,-0.479002981
1,0.118733485,-1.57205551,-0.482320286,-1.24628756,1.14557036,0.891549203
2,0.99769977,-0.631160757,0.807200682,0.71153225,1.16777379,0.973691116
1,-1.45016719,-0.131307182,0.271054183,0.0158126074,1.30941699,0.18298792
3,-0.287316802,-0.875442115,1.23131626,-0.916606786,1.78450958,-1.28425169
3,0.262452974,1.40950818,1.22065307,-0.232020003,1.43606672,-2.00716462
3,0.28049827,0.581758312,0.0844618524,0.32805554,-0.933012211,-1.26371648
3,-1.6327869,0.275584035,-0.300641545,-0.207611933,0.00224509369,-1.22675917
1,-1.09939855,0.955206559,4.04316768,-0.156655019,-0.108221286,-1.24595371
1,-1.07103701,1.3106366,3.86946017,1.00165083,1.83938283,-1.20716767
2,1.62205026,-0.244166023,-3.22204365,0.00103907029,-0.395671277,1.22512835
1,-1.38954617,-1.97775726,1.25232576,0.602427877,-0.25810702,-1.69517836
2,0.33954503,-1.99409683,-0.768243818,0.0225331293,0.223843067,0.330292381
3,-0.0109758129,0.924923478,-0.263633062,-0.577679494,0.133567552,0.199977388
3,0.164448561,1.27417618,-1.18773366,-0.501775569,0.690461779,-0.575750906
2,1.58913345,-0.774764588,-0.350866499,1.54014461,0.156531434,0.448828936
2,0.764260567,-1.64821644,-1.53746225,0.792333822,-0.337472813,0.367830992
2,1.92527786,1.48426145,1.05077653,0.428134985,0.412959601,2.05171655
2,0.957400306,0.460845167,-0.749307198,0.258952516,1.09886825,1.5235334
1,-1.83986798,1.50503624,2.32242823,0.125777034,0.842453719,-0.476872865
2,0.621632801,0.734721773,-0.769075158,0.390117812,1.2595511,2.86306289
2,0.10311719,1.20744462,2.12020076,1.58447924,-0.906128599,0.651827514
3,0.118229609,2.53047456,-0.423647177,0.0958795426,0.254161616,0.182994342
2,1.26551006,-1.42226782,-0.305559408,0.937521086,0.618705395,0.98627796
1,-0.773108892,1.02362673,1.5567097,0.378268328,1.05683051,-0.0543294766
1,-0.498730404,-1.05160157,0.0801681261,-0.0968749677,0.665265064,-0.418199099
2,0.472517279,-1.32795152,-1.98119856,0.382335189,-0.858565121,-0.762378955
3,-0.392221172,3.06158626,-0.444211619,0.145756716,0.661252775,-0.861275084
1,-3.10100929,0.0973635826,0.296269938,-0.949679701,-1.3240052,0.814359427
3,0.217275501,2.0154351,0.228359674,-0.722397899,-1.03508448,0.734992145
3,-0.848141538,-0.065404284,0.876083328,0.179761702,0.437990895,-0.451694093
2,0.294021671,-0.806107665,1.00047799,0.786129537,-1.42366492,1.10467579
1,-2.56243084,-0.929013969,0.373604599,1.3752713,-0.0102580043,-0.635414878
2,2.61421151,-1.46412382,-0.945856412,0.18264468,0.334114228,1.57669072
1,1.22902435,-1.98951522,1.28805798,0.55529418,0.103686935,1.75236885
2,0.911335326,0.71392853,-1.24190856,-0.197653459,0.381993944,-0.838311561
1,-1.15028211,-2.83272122,0.919669611,-0.425295164,-0.259370537,-0.724537711
1,-2.20424407,-1.48730668,2.17163927,0.0357180337,-0.637835709,0.908856748
1,-1.67261784,0.571706635,3.63379733,0.498617069,0.678908318,-1.62534582
2,-0.45123651,-2.54708592,-2.22507841,0.428983387,-1.79219844,2.12500039
2,0.842029951,-0.949181617,1.36347289,0.0794859654,0.0850399005,-1.10041506
1,-1.57948101,-2.50045611,2.01003477,0.358848833,-0.52474517,0.496030515
3,0.726972133,-1.0816991,-1.53514741,-0.612154045,-0.0430263032,-0.106633823
2,1.40815328,0.344627112,-3.94164428,0.515078534,-0.431940715,1.62313196
2,1.23617114,-1.73509403,-2.10110099,1.22914036,-0.0700024426,-0.47715308
1,-1.84451721,-2.11475533,-1.00345502,-0.224170866,0.394194888,-0.179149686
2,-0.00655463935,-0.288938957,-1.5860698,0.0979891537,-0.465115871,0.367295328
3,1.28070446,0.0179467482,0.352362832,-0.506988931,-0.3213307,-0.836776468
1,-0.463103747,0.836202351,-2.41350975,-0.615749315,-0.552835333,-0.847693796
1,-1.86490973,-4.50711203,1.69253442,0.442682866,1.86633832,0.414135162
2,1.67427681,-0.686715328,-1.41359776,0.952135092,-0.456193383,0.473241435
3,-2.19929954,2.20238899,1.23934725,-0.697719308,0.282572005,0.0738866818
1,-1.72450454,1.1815126,1.22460656,0.7669924,0.854555066,-0.948280195
2,2.87099242,-2.20243874,0.100566198,1.29423694,0.432364767,-0.645493554
2,0.924338021,-1.95608797,1.5103302,0.581348096,0.0469760705,-0.401401246
2,1.2191536,-0.159796283,-0.63087056,1.66912551,-0.352487204,1.41445145
1,-0.848070128,-0.64892811,0.983774957,-0.175082528,-0.568926173,0.685735882
1,-2.18612943,0.00213813632,-0.035081701,0.194546731,0.201454886,0.200663484
3,-1.17411566,0.336475331,-0.31108333,-0.646829112,0.339348306,-1.46934346
2,1.21744249,0.926492325,-3.83818983,0.474522982,0.894063286,-0.0409412255
1,-2.65768064,0.235358345,1.53887231,-0.533312976,-0.260093047,-1.91439076
3,-1.70024796,3.64860321,-0.434051289,-0.398913408,0.564731639,0.520530217
3,-0.510499545,-0.962372882,1.10085697,-0.692174956,1.49624916,0.268219063
3,0.181521423,3.85621969,1.38320158,-0.482364147,1.9303281,-0.838374752
1,0.773691449,-0.0446166703,-0.458552862,0.0567681315,-0.727334332,0.0139084633
2,2.95433032,0.000759450959,-1.03083902,0.937642734,-0.0425087945,1.0071228
1,-2.16463365,4.15316839,1.0046348,0.545630436,-0.52509978,-0.825031362
2,1.81359544,1.43600733,-0.796867617,0.216870818,0.403338132,-0.3061069
3,-1.56785417,2.86466387,0.0401929453,0.790523733,0.50778673,-0.0631533084
2,1.18429674,0.776125063,-2.12556232,1.1362715,-0.0649167527,0.0419631354
1,-1.84646997,-0.403186091,0.616263283,0.241372719,2.08873617,-1.51211691
3,-0.552011698,1.79014907,1.28880047,-0.75518304,1.65957765,-1.7738941
1,-2.5312849,-2.74726478,2.76885586,-0.223156342,-0.867277903,-0.817611099
2,0.0881508057,-3.50207638,0.170184066,0.479727326,0.0683542687,0.855602927
3,0.376344404,3.00269036,0.461592928,0.618092554,0.87350767,0.357560567
3,-1.16699792,1.35153485,-0.79618514,-0.494884288,1.08531654,-2.35252327
2,1.54467921,-1.30639436,-1.00616531,0.12648214,-1.17145833,1.90744831
1,-1.31980981,0.814224857,0.0697582412,0.382369552,1.28746513,-0.841001876
3,1.12301649,2.676844,-0.407012417,-0.797919023,0.811976448,-0.30246419
3,2.20508931,3.32754774,-0.109798629,-0.500311665,1.64993605,-0.0113943544
3,-0.991068242,1.61096592,-2.59607797,-1.05589615,-0.299962541,-0.398049029
3,0.86316836,-0.531980206,0.0712653062,0.145897486,0.525814216,-0.500297298
2,-0.315510477,1.5794374,0.517173404,0.701984962,-0.33429474,1.19884324
2,0.52320814,0.362250489,-1.36125106,0.296066537,-0.627561005,1.70068126
3,-0.495261911,0.487274887,0.10828715,-1.15250814,0.575400554,-0.821983681
3,0.011176601,1.58037998,0.922948663,-0.597204604,0.423452853,0.380317212
2,2.52872051,0.0442723212,-1.34750469,0.124508983,2.06927324,0.958875761
1,-1.32600447,-1.30051374,2.20847113,-0.384352741,-0.236324564,-0.632248386
2,0.0296039716,-2.19880667,-0.530695208,0.888890632,-1.04463048,0.82693435
2,0.347296846,1.07346163,0.265758265,0.0988224232,-0.915058673,-0.728440355
2,1.7398112,-0.0237117463,-2.54460059,0.383248446,-0.298193499,-0.392918368
2,0.152864407,0.16901834,0.348866384,0.497042106,-0.448344799,0.344397229
1,-1.88581784,-1.17995994,0.273865068,0.633164679,0.41485729,-0.0802556098
3,0.15139236,-0.399166675,-1.53579239,-0.323517635,1.1796546,-1.4437312
2,1.24906597,-1.61792806,-0.650191209,0.876092525,-0.458077244,-0.688143111
1,-0.526124612,-1.0065674,0.142007713,0.542494116,0.481938019,-1.23900097
2,-0.74385319,-2.40731531,0.144104948,-0.0545130096,0.404475021,-0.20882865
3,0.610557787,1.61006766,-0.598761201,-1.65305812,0.990910184,-0.767707749
2,0.50678043,-1.53004774,-1.36257,0.353843164,0.946113455,-0.0403141579
3,0.735047059,-0.556179993,-0.101890943,-0.230065471,-0.278787293,0.904980815
3,-0.937626502,-0.802293988,-0.291261789,0.238191103,-0.447297482,-0.668192619
1,-1.52198692,0.267167299,1.87016604,-0.126585814,0.703549833,-0.0538126006
3,-1.10215127,1.38999566,-1.12517711,-0.309651593,0.400649508,-1.58194947
3,0.656181348,1.69502314,-0.547029682,-0.595494358,-1.06867309,-0.273713305
3,0.732865268,0.758317842,-1.00482958,-0.346719965,-0.400100638,-0.631431661
2,1.6194337,-0.772162332,0.600796535,1.31401915,-0.242340401,2.35115229
2,2.45611628,0.491320075,-1.15793108,0.582456288,0.128051241,1.04373098
2,0.554596738,-3.44695882,-2.18756613,0.258787856,-0.379245852,1.20947219
1,-1.6987021,1.26583068,1.07769202,0.412865382,-0.341111474,-0.545687732
3,-1.32306727,0.789303601,-0.725972475,-0.0779768848,0.469779092,-0.193399945
3,-0.0987650737,-0.718888731,1.44956147,-1.07031609,0.277726683,-0.553815437
1,-0.623713567,-0.0808476138,0.403451634,-0.580900848,-0.180221147,0.00833384408
3,-0.357363453,1.22526981,0.0146036215,-2.03092514,0.304363746,-1.19253566
1,-2.56069463,-0.247627117,1.89801095,-0.216718797,-0.707868074,0.474842186
1,-0.168048,-0.842976777,0.653581593,-0.324263707,1.24042033,1.80814976
3,-0.763996456,2.03969213,-0.725354682,-1.1978875,0.774778992,0.0607014414
1,1.47356457,0.494737831,3.41658813,-1.02376808,1.39197757,2.24699313
3,-0.651651606,0.0382777525,0.19692671,-0.659339393,-0.543456214,0.736537309
1,-1.95789419,-1.15896005,-0.794243783,-0.483476363,0.00969242445,1.94961962
1,0.400900383,-1.91569438,-0.61423973,0.754733775,0.0124513576,-1.53745716
3,-0.22072137,-1.12139972,0.133477011,-0.376063968,1.7527177,-0.317180443
2,1.06459497,-0.947337236,-1.2101482,0.392218952,-0.0761003137,0.16276313
1,0.702906398,1.30534598,-0.428604916,0.138003479,1.01992156,2.14786268
2,1.04310675,0.68409042,-0.541374723,0.672591864,1.40117492,0.883659956
1,-1.63834636,1.18154049,2.03379149,0.0360163512,2.00332003,-1.83957353
1,-0.567446445,-1.40370244,0.840179262,-0.16181701,1.19969825,0.607541831
2,0.176636633,0.280559044,-1.0975621,-0.568544715,0.297405458,-0.175270062
3,-0.659207169,-1.1901272,-1.67730253,-0.466893533,0.801253159,-0.466218805
3,0.297833256,3.71159084,-0.672091191,-1.32764941,-0.307837871,1.61612944
2,0.311327046,-1.03391467,-1.55137723,0.459270695,0.652137593,2.53437599
3,0.458074874,1.69036311,2.69492069,-1.00410289,1.64425159,2.06640287
1,-0.425351609,-0.278671887,-0.883863111,0.371082146,0.126217115,0.585129719
3,-1.0210388,1.29943973,2.57617294,-0.05790448,2.05131832,-0.794021726
2,1.78594465,-3.64860495,-2.75159457,-0.173930756,-0.000450385608,1.13929492
3,1.01095462,3.96278485,1.7646938,-0.624492242,1.42947958,0.359120737
1,-1.23011177,-0.287473855,0.801540102,-0.38062969,-0.0980618312,0.738890282
1,-1.79941164,-0.790856352,2.73886963,0.271035526,2.31396286,-0.142244482
1,0.00553798084,0.17126643,1.00495675,0.744194854,0.466003417,-0.619281544
3,-0.435315043,2.01720311,-0.0224943553,-1.01007418,0.256419992,-1.77003341
3,0.641155783,1.10991365,-0.0642352881,-0.611633438,-0.438572901,-1.17164083
3,-1.09213674,2.00938701,0.476730955,-0.539498259,0.884180925,-1.62771715
1,-2.89709395,0.397465006,-0.0634217278,-0.0550896941,-0.186740163,-1.28636415
3,0.176913934,1.29031235,-0.327832044,-0.159527696,0.226983619,1.07076496
2,0.153976752,-2.99463903,-3.18789057,0.286905229,-1.12452915,0.547081117
3,0.348941087,0.947786982,-0.607398891,-0.285928367,2.35524436,-0.0427290505
2,0.26000122,0.755089201,2.08760812,0.712878627,1.722636,-0.454914567
2,0.990175951,-0.858159414,0.171390282,1.06146116,-0.0873765884,0.208064328
2,1.71710535,-2.64730329,-2.48176487,-0.10504011,-2.07066837,1.43224408
2,2.01240001,1.77024089,1.00799226,1.06606925,-0.661290779,1.25025915
1,-0.775622913,0.287280138,2.55596253,-0.580727016,0.723504373,-0.834271053
1,-1.3480836,0.0224563277,0.146339323,-0.29119481,0.596021033,-1.19503096
3,1.0018783,0.321788574,0.154483907,-0.511994396,0.665621743,-2.86524155
3,0.0528729995,0.690338014,-1.48599878,-0.585520764,0.855523222,-1.68846096
2,0.409086388,-0.506866243,-1.86887996,-0.252246229,0.784831806,2.95312607
2,1.94920492,0.156481133,-0.437699164,0.847821358,-0.164789698,-0.812366945
2,0.352055341,0.1332048,-0.240560665,1.64086366,1.01675842,0.481959552
1,-1.1805037,0.0329831449,0.0231236403,-0.0308082522,0.802748267,1.33051782
2,0.661295527,1.26268472,-3.00914373,0.2383116,-0.917760414,0.916262518
2,1.76403045,-0.00595290541,0.158955441,0.462214234,0.786103726,-0.650705841
3,-0.944074894,-1.14416081,-0.222596374,0.0127208151,0.739051926,0.36918986
1,-0.700373542,0.359057075,0.641954765,0.755838655,-0.758780889,0.46103794
2,0.976273457,0.115415761,-1.35602633,0.703505953,0.315406313,-0.822682572
2,1.74273023,-2.28909658,0.0425357015,0.332033464,-0.871433415,1.90971641
1,0.198628107,-2.4922473,0.79949056,-0.231865059,1.77557792,0.141757045
3,-1.30204313,-0.284819117,1.31467906,-1.7011061,0.752049652,-1.75137989
2,1.24456689,-1.50245538,-2.87199331,1.91517018,0.115799138,1.27048262
2,1.32559631,0.317870128,-0.324183408,-0.166459029,-0.198012157,-1.55739237
1,-1.90905178,1.21311688,-0.436191638,0.308022142,0.235764424,0.619893328
3,0.0543893733,0.942723302,-0.123297217,-1.03671999,0.632625539,0.417390709
3,0.582961589,-1.58795017,0.676692143,-0.658331322,-0.625172006,-2.31718451
3,0.493539357,0.80932191,1.33971481,0.331068539,-0.195694293,-0.673660359
3,-0.091962938,1.21289558,-1.6314504,0.419895107,0.914487284,-0.386514296
1,0.245253883,-2.56558458,2.37727028,0.630219248,0.851026296,1.09816823
3,0.8980962,1.35302654,-0.763218862,-0.421888782,-0.483753316,0.0889756029
3,-0.171851253,2.73836082,0.82341931,-1.41217342,0.794324104,-0.89588387
2,3.04967287,-1.82970595,-3.50676216,1.1909893,0.217251052,-1.98500189
1,-0.775814759,0.146273745,-0.423360341,0.464388817,1.42266647,2.28684463
2,1.8817929,0.865052397,0.603109358,0.875982538,1.80958229,2.02934235
3,0.862294334,-0.527056575,0.27253529,-0.343630216,-0.244259818,0.13062015
3,0.534941171,2.30994227,1.98682043,-1.04359301,-1.20833668,-1.15726897
3,-0.1733731,1.81576836,-1.77613455,-0.19780315,1.39005507,-2.5667488
1,-3.33517808,1.21414693,-1.78841677,0.235919219,0.213741274,0.0608250576
2,0.187481094,-2.78036112,0.0963601565,0.897799463,-0.245786492,1.2232954
2,0.413454898,-2.52034801,-2.10377291,1.0026388,0.222563814,0.270265183
3,0.136830841,2.49592499,-1.02232262,-0.937626489,0.0899971441,-2.24067154
2,0.830073764,-2.13838418,-2.03862838,0.0626814456,0.687745288,0.904732983
3,-0.705335801,0.213363469,0.020655482,-1.43176585,1.08680634,-0.555067996
1,-1.15844694,-1.08175554,1.76256776,-0.551769764,2.32819512,0.539528235
1,-0.251804394,-1.58774159,1.7697885,0.290633137,1.6234468,1.30762282
1,-0.723637221,0.355931535,1.36305936,-0.971711878,-0.547820578,0.110837687
3,0.851890649,0.556308627,0.322785014,-1.0040796,1.93283486,-0.415854926
1,-1.7924838,1.1006337,3.66344286,-0.327615711,2.23344104,1.61064738
1,-0.172227727,-2.2610141,1.33670619,0.577711881,0.647868778,-1.34767706
1,-2.15295001,-0.218390635,0.764542323,0.0175157398,0.752580647,1.02833815
2,1.14436447,1.13091031,0.127456938,0.897417647,1.8434454,0.819418643
3,0.14453151,2.01203077,0.686913096,-1.35007129,-0.22114295,-0.0295836843
2,1.17647484,-0.776909805,-2.5219138,0.686416421,-1.32179267,0.34225271
2,0.142096472,-1.86735538,-1.07309972,0.634445313,3.03812317,0.306404268
2,1.97083286,-1.84915118,-0.248670162,0.580460798,-0.087099829,2.50004989
3,-0.611560929,-1.28512712,2.01059773,-0.235848009,2.75050048,-0.388950771
2,0.315851919,-0.414357865,-0.56225514,0.320012759,0.15129343,2.24269326
1,-0.349297627,-2.98150668,2.36322141,1.30672586,1.67331776,-0.311752804
2,1.07005646,0.778437274,-0.0483935769,0.576732722,1.70333804,-0.208992326
1,-0.652153921,0.117778264,-1.41138329,0.651400257,0.296464602,0.283392474
3,-1.33320211,3.0157165,2.52273809,-0.463205687,-0.527277889,-0.345446792
2,1.54493314,0.601880281,-1.16276611,0.515467528,-0.331489208,-0.568054844
2,0.435704664,0.525043197,1.69876018,0.722597344,-0.949120274,2.87462447
3,-0.3896817,-1.04065648,1.70344254,0.128000194,0.963382864,-0.646997949
1,-2.10314999,1.13912715,1.01965324,0.115751639,0.452605756,-0.456299906
1,-0.850453588,-3.0244358,-0.184628509,0.609616061,0.746777291,-0.974256756
1,-2.22098809,1.10288834,1.38871314,-0.477810907,1.44830367,0.184599683
2,1.46824033,-0.233390655,-1.83752189,0.986510909,0.504599136,0.0226530494
2,1.87363579,-3.25757913,-0.559228271,0.208982578,1.49346204,-1.37865209
1,-1.24587786,1.60479662,0.27719735,-0.401855092,1.94787732,0.579422658
3,-1.68862685,1.88408452,1.06573593,0.237941744,0.868169771,-1.20238571
1,-2.74160855,-1.64666426,1.98180675,0.894389086,-1.23435381,-1.56219332
1,-0.042500296,-1.07758943,-0.218821141,-0.173940473,-1.00052836,0.116409742
3,-0.979663889,2.21401813,-1.14476215,-0.536844063,-1.65774074,0.695150351
2,2.51805919,0.662148356,-0.528660091,0.726088143,-1.02929331,2.01041316
1,-0.9447183,-2.51595048,1.2631598,-0.0494182118,1.42879132,-0.777000572
2,1.26279684,-1.35300899,1.02323003,0.0366120143,-0.606496207,1.91940318
3,1.06523661,0.974246884,1.28742017,-0.454569639,-0.710285319,-0.837015812
3,-0.0424163493,-1.59579891,-3.37546377,-0.00162738001,0.841520363,-1.53765569
1,-1.72189603,-0.409352429,2.45096059,-0.335791186,0.130987925,-1.81985174
3,-0.00789768851,-0.439582845,-0.802939968,-1.28106403,0.999768094,-1.39907576
1,-0.83632176,-3.28002694,2.77496319,-0.674832833,1.00262535,-1.01714323
1,-2.50020773,0.122892777,0.561537359,-0.561702668,1.04948427,-1.25376391
2,1.79497147,0.845779895,-3.99037912,0.214548106,-0.892451506,-1.03813442
1,-2.98888434,-2.08865386,0.447540889,-0.103147861,1.59703837,1.27469476
3,0.171500852,0.412971497,2.21086119,-0.0316638328,0.205001264,0.56098177
1,-1.68078904,1.68344199,3.17647435,-0.0510500382,0.837478314,-1.50083855
1,-0.818546275,1.15982529,1.53234768,0.605676502,1.43146798,0.820573302
3,2.24620345,3.04996073,-0.012478887,-0.462273012,1.15693551,-2.36264297
1,0.386928743,-2.35061671,1.74224867,-0.983295781,0.764042424,0.630201774
1,-1.98513096,-1.87968833,3.03635098,-0.651166489,0.528958393,0.300322499
2,2.19417208,-1.9224622,-1.26077242,0.556642097,-0.298087177,0.0991040128
3,0.78819081,1.14352346,0.380369628,0.222882339,1.16523649,-3.15633593
3,1.32808727,0.295896387,-0.245106288,-0.321651436,0.947522831,0.713192817
1,-1.32884466,-0.463320339,1.75232354,-0.704492557,-0.241021536,-1.10230174
2,-0.42705669,1.96573384,-2.33569592,1.04169126,-1.79756367,2.16456186
1,-0.424708917,2.77876812,0.29934926,0.0232332933,0.0685247759,-1.48748561
2,2.8655554,2.11424213,-1.38225426,0.685035042,0.149895441,-0.471107708
2,1.11604056,-1.95170149,0.795788951,0.966999268,-0.134044761,-0.0866567922
2,1.40076062,-1.39483872,-0.297392923,0.461838378,0.826428237,1.20177581
1,-0.247006667,2.151443,1.91864882,0.507062937,1.88318029,0.564457121
3,1.03412101,2.10065166,0.264834541,-0.264443032,0.0479368004,-2.28725101
3,-0.381604647,0.669157137,-0.257649716,0.00855156725,1.4201135,-2.24486475
3,-1.89271367,1.97746949,-0.331007057,-0.814658675,-0.909629704,1.31940271
3,2.6403476,0.848897406,-0.215071998,-0.745475137,1.35614784,-1.15361646
3,0.395953157,-0.00207502538,0.629063402,-0.558979556,1.27793637,-1.16285207
1,-1.2413089,1.31321883,0.680883358,0.746308194,-0.596630602,0.231847802
2,0.715715199,-0.89016813,-5.00192207,-0.0217171258,0.439098988,-2.42576395
3,-1.62127416,0.870589396,1.25509115,-0.881386075,-0.328141658,-2.8126937
3,1.4523257,-0.0632229977,0.161386618,-0.651387561,0.759477341,-2.16853493
1,0.209382718,-1.12306562,0.115864299,-0.397485257,-0.209714187,-0.0641021206
1,-0.54661698,-2.33863852,0.697085999,0.12724173,1.14628494,-0.109407012
3,0.248714523,1.95415397,0.7708133,-0.909627749,-0.314899471,-1.94039564
1,-1.90402111,-0.611338339,-0.837246478,-0.227176224,1.0049167,1.2570846
3,-1.66646819,0.110762896,0.910168178,-0.498767603,0.4076552,-0.793645342
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
1,0.581150831,-0.785735434,-1.31155897,0.180752506,1.05284823,-0.223510319
2,-1.89019222,0.842918237,-0.83364676,-0.386253273,2.30615631,1.12272481
2,-1.74687494,1.16118138,-0.605089367,-0.636352724,1.87589648,0.953430512
1,-0.816234041,-0.873161414,1.16241984,-0.660033015,1.35611243,-0.0701298082
1,0.882705227,-0.155353138,0.193612862,-1.08554115,0.78756078,0.37643625
3,2.32278795,-1.65737849,-0.919465762,-0.333411488,0.73258164,2.13297961
1,1.27922856,-0.229302554,-0.562417186,-0.946071452,0.591360282,-0.323077812
1,-0.436339844,0.703541588,-0.648307613,0.0931727786,2.23460325,0.0649822165
3,-1.584746,-2.49165124,0.920530517,0.533940625,1.81568055,2.26008678
1,-0.897905565,0.316667003,-0.657709096,-0.632423707,2.17395512,-0.318832664
1,0.955916804,-0.129522139,-0.605402417,-0.910080683,0.530695734,0.126472931
3,2.85367298,-0.62712758,-0.646464748,-0.870268034,0.600238445,2.13074666
3,2.73724989,-0.933968344,-0.385563556,-1.02253205,0.635716129,2.39703793
2,1.28138541,-1.12201624,-1.11758768,-0.341239464,1.16611216,1.54370476
2,1.74231949,0.0986032288,-0.126266424,-0.883722834,0.561912168,1.03244781
1,-0.423980682,-0.795956971,0.703267676,0.910454296,1.62642771,0.404551931
2,-1.70846444,0.634543451,-0.590768595,-0.709340759,2.08126449,1.16004349
3,-0.230999397,-3.17921921,0.150698891,1.16300486,1.46595089,2.35970016
2,-1.05047543,-1.31960077,1.00873038,0.422831789,1.4431534,1.33200294
3,-1.07067125,-2.70386358,1.00234191,0.83255332,1.32568174,2.14945473
3,3.02640997,-1.03200755,-0.281151086,-0.930762089,0.867682404,2.33112529
1,1.02227479,-0.0385584736,-0.687378251,-0.802778657,0.788392188,-0.113273405
2,2.0615523,-0.0245206021,-0.034309503,-0.914157187,0.897350364,1.05131156
1,0.511673067,-0.839043144,-1.12371142,0.253022171,0.989818505,0.0787243274
1,0.12808541,1.09623707,0.265310216,1.08303283,0.203423548,-0.208559797
1,-0.641782225,-0.432788164,0.966846966,-0.505780879,1.5720353,-0.0446787534
2,-0.224522921,-1.88730213,0.355590468,0.75560315,1.41965877,1.27082517
2,1.39482773,-1.37369485,-1.06351204,0.217163184,1.06119563,0.917829069
3,1.92391121,-2.1350809,-0.786719458,-0.0667600236,0.882341553,2.17233096
2,-1.92838856,0.889455924,-0.812379537,-0.379016565,2.19684894,1.15852524
1,0.0896374674,1.14822075,-0.263936384,0.596805476,0.0582090154,-0.0117758013
2,-1.77834034,0.159851391,-0.296411849,-0.976609661,2.35542937,1.26454317
3,2.68878094,0.961251497,0.512289437,-1.16163189,0.476620666,2.00151734
2,1.82297191,-0.775122449,-0.433019365,-0.803385139,0.648863101,1.18684499
2,0.286144548,-1.79081364,-0.152190171,0.928193244,1.10386667,1.34013766
2,-1.37531469,1.20844488,-0.745656398,0.0197390712,2.10889551,1.25517301
3,-2.34163102,-1.95856438,0.808740645,0.114549744,1.85931754,2.1277856
1,1.36004441,0.545886321,1.20046875,-0.134472164,0.511790858,-0.0289282407
2,-1.86777649,-0.760930339,0.764507491,-0.853572762,1.63273769,1.37942853
1,0.23395406,-0.876285875,0.461904875,0.819982017,1.43440478,0.0282591072
3,2.26657791,1.91749868,1.05289116,-0.297631225,0.211515632,2.73178022
2,2.00952864,0.304404487,-0.0704137586,-0.813314293,0.369079004,1.07231777
3,-0.091901586,2.93676188,0.0613838546,1.1952017,-0.166191133,2.07684443
3,0.918076871,-2.92134796,-0.681039983,0.931337096,1.19012712,2.07403875
2,-0.148848686,-1.80084842,0.267732783,1.38509636,1.48334514,1.01243802
3,-2.98576554,-0.835314244,0.542169489,-0.771764794,1.72239206,2.10224693
1,-1.16993271,-0.158082722,0.33147785,-1.06340253,1.55690148,-0.0563940562
3,1.64773506,2.46909875,0.455183755,0.365225053,0.629458524,2.33928554
2,-1.53284853,-1.41189714,0.975518625,-0.480720772,1.7482201,1.24733029
2,1.35332658,1.19403744,0.795524775,0.318733043,0.180938952,0.904273046
2,0.647174456,-2.23980087,-0.290469416,0.74630631,1.0027917,1.21237934
3,2.93219335,0.845735079,0.568964423,-0.70678535,0.570645411,2.1058848
2,-1.50528196,0.561823985,-0.69818963,-0.881906486,2.49049846,1.36988833
1,0.408769283,0.746719208,1.00675125,0.70896087,-0.0118133146,-0.210895035
2,1.05651933,2.03446105,1.03379223,0.410896248,0.108428036,1.23383152
3,-1.63993243,2.28956087,-1.03807443,0.107214871,2.19276828,2.24815902
3,1.8018504,2.00187297,1.1844428,0.313107875,0.608671179,2.21158743
2,-1.62807277,1.13472978,-0.965017075,-0.646067463,1.99284906,1.26804869
1,0.674070896,0.00137283392,0.812061627,-0.299099199,0.173079741,-0.0190864984
1,1.30244836,0.429349416,0.0811547873,-0.800657816,1.17227964,-0.340069958
2,-1.81140666,0.560282074,-0.537842248,-0.441771664,2.08530945,0.95012893
2,-1.89085697,-0.0372170393,0.0801527043,-0.929306894,2.00572077,1.15260815
3,-3.08255073,-1.24866446,0.642814746,-0.209932074,1.73558107,2.08123823
2,1.96832713,0.0380906375,0.873218571,-1.17552984,0.605426983,1.08071596
3,1.80720957,-2.40489838,-1.04593658,0.224365476,1.0560378,2.25139912
3,1.80596474,-2.75867249,-0.846650928,1.00461977,1.05720028,2.39745837
2,-2.01131796,-0.456614461,0.385965846,-0.885140313,1.60260451,1.35039079
3,-2.14257833,-1.81073612,0.760316788,-0.0381957476,1.57675717,2.19135732
2,2.16716775,-0.269895472,-0.348652116,-0.977110644,0.561414293,1.00464611
3,0.376784161,2.7858222,0.265648703,0.88281614,-0.0334203432,2.18823123
1,0.269702207,-0.983034892,-0.571915897,0.501594252,0.939451139,-0.078545298
3,2.72288655,-1.86435235,-0.879912375,-0.324503935,0.785667623,2.18801964
1,0.734793941,-0.531391277,-0.140885997,-0.747744648,0.680989619,-0.116081339
2,-1.9274345,-0.808925942,0.737763409,-1.08569795,1.50555089,0.953653731
3,-0.538907141,-2.75406887,0.195382878,0.856967014,1.41110667,1.62751817
1,0.843373265,0.728258886,0.839430838,0.0402689845,0.418298052,-0.119937052
2,-1.95486356,-0.190221991,0.582609015,-0.811855264,1.84489936,1.30377256
3,-2.03896046,-2.08697587,1.18773805,0.132536613,1.31599748,2.34609169
2,-1.40644507,-1.76352155,1.02919011,0.376097631,1.69763337,0.925309202
1,-0.538119181,0.937089924,-0.69062134,0.416220363,2.37132155,-0.0580705356
3,1.67592417,-2.41589319,-0.939256249,0.266657867,1.31888208,1.95621874
2,0.786762968,2.28599587,1.09019664,0.747130908,0.218627486,0.713452443
2,1.55040073,-1.35098194,-1.11246126,-0.300717199,0.998880991,0.89770661
3,-0.351459933,-3.09633823,-0.0114733594,0.893085482,1.32501982,2.24948769
3,2.55903977,1.55173675,0.833295267,-0.505258265,0.559603211,2.37850301
1,0.282642918,0.965888411,0.71825263,0.792658851,0.0295221555,-0.117643946
3,2.67091457,-2.15772645,-1.03298343,-0.170051089,0.865990371,2.39815292
3,2.42632043,1.74334255,0.775522554,-0.323643182,0.341909889,2.09822336
3,-3.10802237,-0.707450767,0.606717746,-1.04746048,2.10826752,2.53905492
3,2.95144178,1.62375745,0.845543822,-0.561910632,0.478460941,2.17542588
3,-2.41321846,-1.77828544,0.969940857,-0.452913491,1.66716312,2.34122007
3,2.40629642,-1.8331097,-0.957640628,-0.455095787,1.09221803,2.12954292
2,1.32140748,-0.968939339,-0.858290529,-0.502275104,1.16309673,0.791197257
1,0.857109366,0.281652751,0.38134984,-0.823878212,0.677713441,0.11720611
3,-3.01985807,0.0721408763,-0.285505315,-0.786162178,1.9841302,2.37162667
2,-0.0759342292,1.89825528,0.0459542376,1.11727893,-0.0479461759,0.874719404
1,0.615447857,-0.67288458,-0.577515479,0.716198541,0.896626109,-0.0685234188
2,-0.683588433,-1.75692994,0.803274193,0.888693655,1.17714399,0.837439927
2,-1.78851977,-0.347526234,0.496437705,-0.667557961,1.92609492,1.26783858
2,-1.54400335,-1.62166786,1.16782202,0.0341786525,1.77745658,0.656920293
1,-0.817021961,0.882846074,-0.795831476,0.221100942,2.15595711,-0.249537814
2,1.64978977,-1.07953988,-0.556558726,-0.513178176,0.757725959,1.33646194
2,-1.78541913,-0.18391898,-0.211899674,-1.32263919,1.864174,1.04041221
2,1.69247255,1.03282986,0.797520665,-0.476055389,0.591813956,1.25506036
2,0.101774586,-2.17235422,-0.335691318,1.10770771,1.11980004,1.61425112
1,-0.694058301,0.162546995,-0.113106281,-0.936728106,1.95587399,-0.0487496905
1,0.347125463,0.738426955,0.960922082,0.751563519,0.357321479,0.0839150002
3,0.0743239677,2.92945685,-0.0513767759,1.10633476,0.0427216824,2.05702862
3,0.207736638,2.6942172,0.456000101,1.08380241,0.239190155,2.12274396
1,-0.865942034,0.529373978,-0.69963336,-0.522478326,2.12960563,-0.38211834
1,0.451053358,-0.884543133,-1.23426766,0.748576514,0.805499361,0.225931266
2,1.98504747,0.687293986,0.89588086,-0.943506863,0.457841954,1.31042895
3,0.378416137,2.88164705,0.0233110459,0.959605114,0.308450457,2.44418646
3,-2.85363787,0.749755143,-0.203402697,-0.856973628,2.33526503,2.3509488
1,-0.431777227,0.830471527,-1.12608653,-0.0177370135,2.63951811,-0.0915476813
1,0.273444889,-1.15130795,0.0512523702,0.788426887,1.46519417,-0.000187427466
3,-1.41167487,-2.31188548,1.03134787,0.328991707,1.38750266,2.24647173
1,-0.856704451,-0.624563912,1.05269895,-0.539566997,1.77194237,0.0616270184
3,-2.19922388,2.14647498,-1.05737789,0.0184781978,1.865023,2.2875515
1,0.525110684,-0.680484603,-0.513376544,0.697532547,1.29866434,0.240243887
3,2.87306072,0.994369476,1.16488931,-0.721513231,0.312914322,1.88843445
2,-0.46673,-2.28369691,0.400181634,0.91685633,1.14567125,0.963958773
1,-1.19778243,0.638640414,-1.20207098,-0.527144992,2.18603029,-0.0942115679
2,1.13613651,1.36839292,1.56516612,0.0571407274,0.700049786,1.14661965
3,0.509258673,2.67116013,0.126279,1.04677453,-0.0456252307,2.02579287
1,0.87916057,-0.0411522305,-0.308706249,-1.12363258,0.921939257,0.0272874792
3,-2.87293837,-1.15565691,0.679727294,-0.609070234,1.28770889,2.13548147
3,1.14591494,-2.78479389,-0.484277665,0.657060503,0.747258827,2.66313293
3,1.89439466,-2.81449969,-0.654249022,0.207464972,0.818439867,2.0793623
1,-0.621837526,0.900767818,-1.16554051,0.105029116,2.06273642,0.122711145
1,-0.702779196,-0.397824473,0.465882227,-1.16261048,1.67335231,0.0572583868
1,1.20813799,0.205630733,0.338601176,-0.919877077,0.397360775,0.238543808
2,1.54308136,-1.15372207,-0.652899009,-0.356599428,0.817545881,1.33332966
3,-2.68375738,-0.991562223,0.50192691,-0.979571647,2.20793889,2.2253677
1,0.473681143,0.837386323,0.482578475,0.668435297,-0.161441882,-0.243785356
3,0.393025759,2.87383741,0.37428137,1.10589604,-0.0810941586,2.45672936
1,-0.644158152,1.0106087,-1.06821622,0.341700629,1.98787521,-0.0940017501
2,1.84989938,1.24707624,0.981905221,-0.446817186,0.373923999,1.20980941
3,1.91049543,2.01507281,0.917704035,-0.00450267081,0.574961619,2.14170618
2,-1.62757234,-1.09972567,0.908148446,-0.0496674186,1.5853499,1.16144497
1,0.316429286,-0.941757354,0.00917514037,0.902822195,1.07258548,0.134182436
2,1.85188222,0.234377827,0.151492884,-1.22313405,0.704369509,1.48600738
2,-0.156780854,-2.26707874,0.115100467,0.79432777,1.38222592,1.34556119
1,-0.694776769,0.866113126,-0.788552115,0.106778474,2.53832811,0.241316135
2,-2.23918247,-0.0858960885,0.429894533,-0.722702247,1.8436262,1.26426527
3,-2.28537932,-2.1402683,1.27258786,0.0658313627,1.46228304,2.1670444
1,0.900610649,0.072394858,-0.286526053,-0.625475536,0.798436793,0.120631063
1,0.250542261,-1.10130297,-0.800985214,0.426523057,1.14952861,0.0366537276
2,-1.74354412,1.10387814,-1.05023826,-0.771805979,2.04799247,1.19988283
3,-1.31500955,-2.66985739,0.671472388,0.549391574,1.50445693,2.05812894
2,1.96741323,-0.534260403,-0.459235056,-0.81415426,0.991130825,1.19811197
3,0.148857846,2.92242531,0.181745217,1.03518441,-0.085332231,2.21577466
3,2.22366767,-1.47892146,-0.911957248,-0.460395686,0.80548696,2.53823997
1,0.291435859,-0.661251233,-0.567803181,0.211274552,0.892925902,0.354058334
2,0.572648696,1.96152163,0.527236917,0.73136868,-0.0406702951,1.18507772
1,0.414810069,-1.11173263,-0.841149865,0.291060737,0.690414121,-0.0106194874
3,-2.51344534,-1.60556736,0.870185235,-0.121967643,1.61613684,2.2189234
1,-1.22995237,-0.475514104,0.566682739,-0.535979198,1.91833169,0.0902645714
2,-0.809572089,-1.77212701,0.644819343,0.765073259,1.42483663,1.14117298
1,0.313358604,-1.10586609,-0.782735335,1.04624972,1.34559525,-0.0715510243
1,-0.0094194691,1.03456065,0.248340207,0.832300201,0.173844845,0.230203008
2,1.90775037,1.54568241,0.862330961,-0.0267571875,0.238120595,0.918899199
1,0.766199758,0.676817113,1.00002289,-0.254345908,0.331721025,0.0475404283
3,1.37702948,-2.95224155,-0.992085041,0.525768458,0.806754478,2.02738049
1,0.83578682,0.192686701,-0.0495675896,-0.698413745,0.720188225,0.184199889
1,1.0518894,0.53408044,0.752664289,-0.654046737,0.519416505,-0.129421014
2,1.44036561,1.43825202,1.19940908,-0.0857292251,0.269668195,1.02361473
3,1.32069011,-2.4280925,-0.727982763,0.421749905,1.15982515,2.49265962
1,-1.05072059,-0.544277016,0.455524241,-0.356811946,1.7529747,-0.0246555391
2,-1.21143477,0.741913585,-0.901839655,-0.265851593,2.30753325,1.18420321
2,1.72445303,0.555013644,0.4385486,-0.770156976,0.617085789,1.16834452
1,0.504717602,-1.21915054,-0.699244181,0.626873807,0.54610973,0.0564133956
3,-2.91660269,0.971812796,-0.386006431,-0.958932837,2.08255149,2.22754157
3,-2.64071414,-1.55231004,0.843099541,-0.274700996,1.84561684,2.15733543
1,1.1731535,-0.36626683,-0.280562579,-0.887389545,0.69536382,-0.40712403
1,-0.723903347,-0.25074306,0.732361372,-0.937203137,1.73301029,0.307877675
1,0.550760655,-0.584699268,-1.01299494,-0.369938466,1.04656059,-0.0483669574
3,-2.7545997,0.721112768,-0.203087952,-0.882886907,1.66445527,1.91868952
3,-1.4746223,-2.48678736,0.996974625,0.0253933505,1.51290304,2.18329464
1,0.40420599,0.759096997,0.379995575,0.507804666,0.052631583,0.149861352
1,0.66502973,-1.13696165,-0.608220333,0.854764107,1.10248148,-0.132794794
3,-2.94349202,0.380256141,-0.590845866,-1.01530401,2.32090656,2.13940608
1,-0.838134465,0.657689883,-0.696759947,-0.170038085,1.7633155,-0.373717483
3,0.236473498,-3.06378619,-0.034254101,1.10044612,1.49493328,2.26475038
2,-1.46053515,1.50360576,-0.743590011,-0.356497314,2.15802616,1.49027935
3,-0.174338606,-2.74952597,0.345471749,0.958442412,1.29409528,2.41792595
1,-1.13238792,-0.114173892,-0.24986634,-1.15852565,1.78976968,-0.0697482925
1,-0.849750128,-0.388074615,1.28655271,-0.252249599,1.44691483,-0.26428289
2,-0.00437032775,-1.79252567,0.569429917,0.820647443,1.13990431,1.07315453
1,-0.946413226,-0.0170729402,-0.197750591,-1.21056604,1.84394914,-0.322914096
3,-2.07047215,1.77672594,-1.25663086,0.164296883,2.50217877,2.52361925
3,1.87879824,2.04668254,1.20783915,0.118955106,0.035166569,2.24138537
3,2.87035133,0.198815205,0.110123522,-0.928150061,0.706331705,2.48548198
2,0.528386553,-1.84638411,-0.0365539772,0.70516407,1.07944913,1.17012852
2,1.3180646,-1.56681067,-1.22387402,0.476561789,1.08698434,1.07410056
2,1.65677637,1.3589078,1.05685653,-0.332206869,0.358134448,0.895219051
1,-0.653594346,0.908423341,-1.25493654,0.048821177,2.28581758,0.00253872071
2,-0.656568255,-1.73732069,0.609764532,0.852306968,1.44963051,1.15796743
2,1.59013011,1.23956975,0.964018628,-0.169814667,0.504232508,0.600237853
2,1.6597003,1.25216137,1.11458514,-0.441308432,0.0116803392,1.20879352
3,2.03649289,-2.2064241,-1.15111595,0.37513088,1.12461494,2.2131129
3,2.25556511,1.75347975,1.03915317,-0.334328605,0.126086449,2.13743123
1,-0.770255048,-0.915544956,0.82980117,0.472609128,1.38217905,0.0799294352
2,-1.92880109,0.182447568,-0.199518711,-1.32912882,1.68221873,0.570337208
3,2.61044042,-1.80934973,-1.12117119,0.172546706,1.18059364,1.99811953
3,-1.85416875,-2.41251904,0.947664081,0.44989035,1.58040702,2.29226416
1,-0.346789581,-0.912730261,0.115435081,1.08462064,1.44228266,-0.0290047494
2,-0.853532328,-1.75246695,0.651840675,0.560834775,1.41465687,1.16230783
1,0.998449648,-0.696689052,-0.934082019,-0.511666852,0.732052592,-0.106054433
1,0.78427915,0.648630796,0.89582921,-0.122842364,0.521787363,0.298199052
2,-1.96256892,-0.806790981,0.779184597,-0.624162591,1.62950443,1.01879308
3,-2.61687588,1.74632797,-0.559874852,-0.473726921,1.4604087,2.36353105
1,0.0277661586,-1.13050986,0.143522851,0.894755082,1.19026337,0.179629832
1,-1.15338546,-0.403876274,0.759218167,-0.556152364,2.11063933,-0.0615530182
1,-0.429031022,-0.779007021,0.691968441,0.438852784,1.23405335,-0.102103717
1,0.979929893,0.18899326,-0.376759548,-1.11672592,0.837157238,0.0661919257
2,1.50074455,1.0847628,0.891698162,-0.0195044367,0.366692167,1.37881156
3,1.71810574,-2.51560162,-0.819787815,0.13324746,0.848756204,1.99492002
3,-0.7764116,-2.93414577,0.67668514,0.897096175,1.30618688,2.29106558
2,2.13608928,0.282611528,0.382477501,-1.26198848,0.375696599,1.23118631
1,1.16426247,-0.427910086,-0.551366727,-0.589196156,0.809493971,0.117510346
2,1.33779577,-1.77311311,-1.02304717,0.623280615,1.0348979,0.879414509
1,-0.107678109,1.08218894,0.239775989,0.807578042,-0.223976852,0.308367181
1,0.73639412,-0.463720079,-0.812419643,-0.413728661,1.0493807,0.0509859552
3,2.67379847,1.7200553,0.466361507,-0.778850071,0.802937861,2.34346659
1,0.625205013,-0.552204224,-1.13045819,-0.334593059,1.20230446,-0.125039226
3,0.849316615,-3.05064731,-0.842618116,0.80288106,1.34320197,2.29457012
2,0.461847136,-2.05950897,-0.295286069,0.927800281,1.15188016,1.16059162
2,0.298563355,2.00287922,0.182332266,1.15647337,0.23600184,1.01799254
1,-0.782779096,-0.759268404,0.990537298,-0.496311997,1.78156275,0.0805115833
1,-0.0986860331,-0.967235576,0.65266197,0.682454088,1.28228109,0.362300475
3,1.6128361,-1.9693346,-1.36446077,0.187106146,0.858347863,1.97032183
2,1.70329272,-1.21414308,-0.946721078,-0.886218796,1.11468799,0.62378664
1,0.611797842,-0.721706205,-0.973254459,-0.137569808,0.647125469,-0.345466234
3,-2.26551088,-2.60392778,0.891888156,0.0811305049,1.65732643,2.33259133
2,-1.85632753,1.08674861,-1.16691785,-0.383043216,1.8450322,1.15923963
3,-0.208477425,-3.29749101,0.187374462,1.29821332,1.21704166,2.07618705
3,2.77344523,-1.17211147,-0.834806052,-1.10711651,0.780662773,1.97811374
3,-2.0596338,2.45451699,-1.12923122,0.0752253223,2.09601384,2.32918495
1,-0.877673515,0.0648776093,-0.599129595,-0.611728803,1.7673485,-0.377987254
3,-0.746488075,-3.08202836,0.738651681,0.554448125,1.54904033,2.51200534
1,-1.05276455,0.985473434,-0.834539073,0.145195557,1.96091278,0.130684119
1,1.07819738,0.141495766,0.0117222086,-1.04186716,0.466521009,0.320286041
3,2.94318148,0.599379366,0.345039488,-0.884013251,0.605773519,2.53730967
3,2.38386114,-1.28333385,-0.594134653,-0.733910218,0.951888779,2.68645992
2,-1.79922231,0.466015687,-0.510637971,-0.655549862,2.16949211,1.56824336
1,1.02721161,0.646141567,1.0522384,-0.480056338,0.430421992,0.150436367
1,-0.964080673,0.169896154,-0.67585942,-0.808405983,2.10443708,-0.0977700616
1,0.634806098,-0.545045895,-0.700772302,0.290137492,0.931022864,0.0254104646
2,0.423334106,-1.7060281,-0.531599713,0.880424017,1.25104393,1.30528509
1,1.20759585,-0.366745035,-0.208088225,-0.807522076,0.678798754,0.0505568715
3,-2.16255868,1.55592501,-0.966691349,-0.168291507,2.29574307,1.93230838
3,-1.3131218,-2.79147684,0.3263563,0.649670682,1.55845791,2.06974777
3,2.81924974,-0.664838116,-0.138231159,-0.953357676,0.974287225,2.23365833
2,0.863415133,1.66349906,0.93503371,0.440499935,0.392040182,1.09273964
2,-1.24487055,1.49458197,-1.05709197,0.0867380079,2.49405495,1.28269153
3,0.566876393,2.99384614,0.285085376,0.921822726,0.325169251,2.16158438
2,-1.45619155,1.78732574,-1.12673221,0.1654061,2.29024361,1.03677677
3,0.026624634,2.93915108,0.0321171174,1.03094077,0.275218694,2.14614992
1,0.620435503,-0.507616054,-1.45924773,0.166962517,1.0390249,-0.0935405733
2,1.51888054,1.34891979,1.20347696,-0.166141669,0.338513829,1.06363287
3,2.22685342,2.37577385,0.985829662,0.17683834,0.111125543,2.22088553
1,-0.809935037,-0.0418589157,0.0928500592,-1.0540182,1.83586146,-0.034155028
2,-1.2046915,1.75912451,-0.937057637,-0.232916465,2.13441402,0.883528404
1,0.136339106,-1.01102395,-0.324631483,1.04265409,1.09428319,0.0458426433
3,-1.53119243,-2.5857219,1.19378806,0.397899366,1.46259009,2.49825933
3,1.9618119,-2.40503731,-1.04535787,-0.135816694,1.22967225,2.26811382
2,0.678999212,1.99904801,0.467222249,1.08988577,0.0253906873,1.30206507
1,-1.11132895,-0.178105279,0.576846384,-0.565029486,2.05892718,-0.164709292
1,1.16327121,0.34758285,0.173577576,-1.31735282,0.311732418,0.0201460367
3,-2.40642951,-2.05068253,0.758263084,-0.344531859,1.23119717,2.14937336
2,-0.100673628,-2.10306092,0.143715301,1.29978031,1.54438318,1.15817432
3,0.794866391,2.96647262,0.390718996,1.18572043,0.427855913,2.31123929
2,1.83996879,0.718213182,0.831945964,-0.415239662,0.426395353,0.705290319
1,-0.410385729,-0.5646249,0.528472902,0.152061016,1.27976475,0.0152384979
3,-1.13946105,-2.98589894,0.442191586,0.851840275,1.26257848,2.24498565
3,1.26302257,-3.07209626,-0.714157809,0.89374306,1.29958577,1.89990239
1,-1.07930145,0.417838276,-0.667573327,-0.868844465,1.94154569,-0.393522977
2,-1.40632192,-0.935802295,0.363564676,-0.400430409,1.96221223,0.93399515
3,1.65874523,-2.4518632,-0.952636576,0.57732334,1.04330762,2.46761389
2,-0.540372888,-2.14640947,0.337916477,1.15385873,1.23867614,0.910807945
1,0.796828259,-0.732420498,-0.704341769,-0.823412294,0.441043824,-0.329576432
1,1.30554597,-0.212012133,-0.885653632,-0.859730804,1.10460439,-0.0818386986
2,1.9612087,-0.813780497,-0.291271451,-0.634051179,0.964836817,1.20093084
3,-2.46972403,2.00126202,-0.633065167,-0.212617837,2.12043046,1.90569756
1,-0.322430499,-0.849302059,1.40307635,0.33172991,1.52586899,0.0598881959
2,-2.06996454,0.878860472,-0.807879218,-0.874291504,2.06960077,1.07326128
3,-2.88507604,-0.826236789,0.845638645,-0.445171377,1.86963495,2.15604512
1,-0.914894764,0.359439401,-0.175600565,-0.699490859,1.63858814,-0.153137785
3,-1.9606165,-1.81891925,1.26073955,0.34278187,1.30163165,2.03649052
2,0.728780712,-1.66317389,-0.476638416,0.795472361,1.12633799,1.08990168
1,-0.0172670329,0.593427126,0.292507526,0.848374911,0.0357544808,-0.202698613
3,2.37838105,1.80083244,1.05244299,0.0202265923,0.437269425,2.15526459
3,-1.81078363,-2.26373858,1.04176419,0.629614303,1.61594791,2.31523922
1,-0.0811944475,-0.977538098,0.753405583,0.630389814,1.72636087,0.122628654
2,-1.4342975,1.41374755,-0.873316162,-0.00598660165,2.30737498,0.935097222
3,-1.8330303,-2.44094668,1.14038856,-0.00957336304,1.79894607,2.23138297
1,1.09536767,-0.26239101,0.177532348,-1.202333,0.858556368,-0.0492869487
2,0.78514656,1.94651671,0.79218745,0.411146532,0.525650095,1.04554707
2,-2.12113143,0.173854992,0.140512045,-0.844207078,2.05239806,1.02408487
2,-2.01393017,-0.207823638,-0.0585918755,-0.812745498,1.83338519,1.10260726
1,-0.963215245,-0.369704906,1.11808853,-0.857444113,1.47535717,-0.40244354
3,-2.28634234,2.07463606,-0.569997387,-0.452747641,2.11159043,2.22218341
2,-1.57599139,0.996271781,-0.785659401,-0.035908874,2.12220569,1.1459431
1,1.07622007,-0.207338262,-0.760289802,-0.601192758,1.01356867,-0.0447415052
2,1.84610618,-1.27314499,-0.756214337,-0.45949162,0.692669751,0.831457219
3,-2.60693868,-1.61449073,0.842363604,-0.557471753,1.49539897,2.21561225
1,0.207505892,1.0471343,-0.0499773974,0.935525008,-0.0845209314,0.368808089
3,0.893636607,2.65572436,0.415365971,1.01334354,0.259637072,1.85711289
1,-0.9245315,0.582232455,-0.95815849,-0.398238785,2.17437381,-0.440780362
3,-3.03853262,-0.511997191,0.0996474882,-1.09099856,1.6139085,2.06256463
1,-0.853312767,0.547817641,-0.950213162,-0.729787936,2.23935185,0.104685805
1,-1.03261445,0.0183647712,0.141912918,-0.755435955,1.48203064,0.161321969
2,0.954276611,1.52958073,1.27190275,0.647162602,0.143789904,1.08387295
2,-1.7320459,-1.09117888,0.732148131,-0.579966129,1.71615536,0.801196832
1,-0.840660316,-0.413939884,0.71508029,-0.830396882,1.78386738,-0.0642526236
2,-1.56115619,-1.23450453,0.816283457,-0.188125298,1.81303761,1.15250507
1,-0.79766118,-0.462753474,0.616302139,-0.866452173,1.68837901,0.209031712
2,2.10565951,0.0743255749,0.0387424851,-0.909397969,0.648407438,1.15614124
2,1.74980555,-1.04026986,-0.615604897,-0.30619508,0.658917147,0.664921222
3,-3.1161919,-0.0238854678,0.0671101602,-1.39208616,1.84020741,2.01409326
2,-1.99247539,0.13134259,-0.344414701,-0.703363084,1.93309516,1.08576542
2,0.481243536,-1.69649661,-0.41714542,0.897402344,1.0123786,1.1129258
3,-0.267238272,-2.83371134,-0.157370287,0.999633617,1.20163634,2.66912086
2,-1.76590757,0.356548547,-0.697805183,-0.436778347,1.76539869,1.05130866
1,0.912652718,-0.336961727,-0.879394606,-0.557759578,0.894935499,0.112155225
2,-1.58666311,0.798468696,-0.82371472,-0.479886744,2.25750508,1.1935848
1,-1.199151,-0.634480426,1.28856709,-0.503200597,1.66835494,-0.0235840757
2,2.20741731,0.0706458772,-0.0191719843,-0.879093879,0.613082123,1.16340752
3,2.66337688,-1.85778965,-1.15481081,-0.440065416,1.06525429,1.89048187
2,-1.83558605,-1.04102507,0.796560157,-0.620111469,1.69107708,1.32609364
2,1.99928738,-0.387775428,-0.375273601,-0.975061144,0.617266548,1.00793197
3,0.263215786,-3.38645715,-0.613187287,0.72001596,1.03071722,2.29177824
3,1.68323295,-2.40193909,-1.1093442,0.0998515546,1.00219097,2.03940941
2,1.94487443,0.321043627,0.0421750205,-0.765829305,0.71284648,0.825391924
1,-1.06134955,-0.866798521,0.769280888,0.112445763,1.51499344,-0.219828221
1,1.26048173,-0.354538217,-0.30112547,-1.28233642,0.580959827,-0.0176460612
2,1.12782083,-1.81254351,-0.850214463,0.34528033,1.20669243,1.61826515
2,2.17866266,-0.261326736,-0.493402375,-0.871965635,0.692855821,0.89933271
3,2.96905811,-1.46011114,-0.890201459,-0.497866508,1.08465697,2.13918249
3,-2.58971892,1.39235282,-1.05750289,-0.810317116,1.89082822,1.6138381
3,-1.2901307,-2.68465559,1.04878257,0.813280308,1.53565452,2.42269804
3,0.753441833,2.6195954,0.38531883,0.390623594,0.255855884,2.0397935
1,-0.550185052,-0.767590422,0.850054987,-0.271307814,1.70709969,0.481931855
2,2.12393076,0.2113841,-0.103991216,-0.933865933,0.543186506,1.20818771
3,0.917698741,3.03565817,0.575390816,1.31232743,-0.0309677344,2.50516598
3,2.67525982,1.36452187,0.986179833,-0.615414782,0.297781555,1.76841262
1,-0.0697690249,1.0999731,-0.0490651032,1.06555148,0.0438350199,0.14872635
2,1.72381031,-1.132756,-0.923204452,-0.381834876,0.481156937,1.10479989
1,-0.864848388,1.19113834,-0.602208907,-0.199110893,2.27763838,-0.447495031
1,1.18299464,0.114887711,0.196482772,-0.827871234,0.424688974,-0.175957392
2,0.0755432636,-1.82256027,0.0760319767,0.907020108,1.12458556,1.22206801
2,1.22940834,-1.43758863,-1.19377448,0.144686171,0.712956492,0.965285055
3,2.65816677,1.26993861,0.844244214,-0.395903072,0.613845906,2.27099733
2,1.99519372,0.481135303,0.519516642,-1.06204065,0.803246876,0.711673787
2,0.223586717,-1.75600903,-0.559853641,0.861813725,1.20932859,0.706630364
1,0.499832652,0.538787845,0.899963735,-0.35016034,0.298496965,-0.426147874
3,0.125630598,-2.66990888,-0.53878014,0.908914625,1.25529076,1.98548382
2,0.476974989,1.63732992,0.347528034,1.01326231,0.266064158,0.962730576
1,0.3166527,-0.900466951,-0.563129792,0.792981885,0.81948173,-0.299845269
"""]
if __name__ == "__main__":
    main()
