"""轮廓系数图  /  Silhouette plot   ·   silhouette
聚类质量
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_silhouette.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   bloom   ·   首列为类别编号 1–3，随后六列为合成特征。
  02  重叠类别   /   coral   ·   首列为类别编号 1–3，随后六列为合成特征。
  03  非线性环簇   /   wash   ·   首列为类别编号 1–3，随后六列为合成特征。
参考入口  https://scikit-learn.org/stable/auto_examples/index.html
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
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "bloom",
        "rows": 264,
        "cols": 7,
        "seed": 635002090,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "coral",
        "rows": 324,
        "cols": 7,
        "seed": 1020267856,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "wash",
        "rows": 360,
        "cols": 7,
        "seed": 1272397254,
    },
]
KEY = "silhouette"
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
1,-1.38202466,0.150609368,2.61388925,0.829291856,1.38309107,-0.220099323
3,1.04052179,0.970637776,-0.560718967,-2.24628592,0.888452959,0.668911268
2,2.18160902,-0.456361668,-2.60498778,-0.943507364,0.547850623,1.77983712
1,-0.710344584,-0.655244137,1.68341731,1.05722895,1.00664332,-0.476110072
2,1.7489432,-2.38315863,-1.12760364,0.183660786,-0.22481549,0.302940171
3,0.71686594,2.39155378,-0.450397605,-1.54073967,1.38178861,0.486083563
1,-1.48620348,0.548568727,1.58295952,-1.09657402,0.967339327,-0.608886705
3,0.891714174,1.79051936,-0.397679097,-0.722287995,0.851907367,-0.478021666
2,3.20020535,-0.0455943035,-2.11959297,0.817101138,0.251073337,0.252728478
2,1.51463005,-0.838546052,-2.18616347,0.211036587,-1.03806941,0.114040495
2,2.55953317,-1.15596474,-1.68713726,0.535303878,0.696416088,1.6746067
3,0.393280253,2.30515706,0.326292628,-0.313557889,0.82694123,-0.467261027
1,-2.07714867,-1.56360259,1.96680903,-0.594250515,0.295491571,-0.1340047
3,-1.65765733,2.25506051,-1.06503716,0.0509186641,1.62838074,-0.875645699
2,0.766183917,-0.186632028,-1.62374757,1.30880351,0.786855745,2.14911838
2,1.71476732,-2.86572897,-1.05554774,1.99683482,-0.263746176,1.95129543
2,2.21985257,-0.972480782,-1.57631176,0.853850134,-1.07658909,3.47185059
3,0.47554857,2.35440659,0.806765247,-1.58976848,1.45576898,-1.91625474
2,2.81706283,-0.931009423,-3.24360197,0.773783111,-1.28628819,0.820851095
3,-0.448790471,2.25016227,0.0948647983,-1.63278891,0.677167724,-1.38126247
2,1.19479111,-0.662657438,-1.78299186,0.390593077,1.14465105,1.44580072
3,1.31736751,2.40677868,1.32049928,-1.4712672,0.54447057,-1.21340532
1,-1.35080707,-1.74535575,2.06344113,-0.931251413,1.08313175,0.25663797
1,-1.43975236,-0.511682411,2.5609472,0.919264386,1.05389244,-0.194152919
2,1.74900834,-1.18803506,-1.41936,2.22433202,0.106527889,1.76386876
1,-2.73439826,-0.806742109,1.72733075,-1.30052708,0.374522057,-0.0862197213
3,-0.128903575,2.14417084,-0.620412465,-0.384966735,1.28858922,-0.971125434
1,-2.14071902,-0.844816002,1.9953182,0.334837981,0.454345781,0.644690534
3,0.697459149,2.03772455,0.518341526,-0.23407549,0.651395035,-0.764244817
2,2.29267569,-0.745050734,-3.63984276,1.55398649,-0.0250453283,0.295144004
2,1.35167681,-0.233584831,-3.74560292,1.32217634,0.410286003,0.934698041
3,-0.0472955635,2.53070347,-0.447947423,-0.21152518,0.810553898,-0.146597236
3,0.924849166,2.24280872,-0.217401415,-2.3763726,1.36577599,-0.674745869
3,0.124289434,2.13848109,1.74059729,-1.18022449,1.81855958,-1.80216011
1,-1.65643005,-0.00824066634,2.62144996,1.43234462,0.216869212,-0.790651104
1,-2.65149932,-0.612844304,2.57718066,0.399849961,2.71159712,-0.889039008
1,-1.07013907,0.299030284,2.93796713,-0.785307464,1.25951324,-0.680864733
2,3.97470464,-2.03088408,-2.09427976,0.773407282,0.17407205,0.418941833
2,0.895112367,-0.149786622,-2.17022776,0.202528848,0.0554124354,1.19234206
1,-2.24517721,-0.725903694,1.95190307,0.960039076,0.778204281,-0.153864452
2,1.46127374,-0.024969624,-3.51716878,1.48139416,-0.557407712,1.58530991
2,1.45259619,-0.53919118,-2.08259661,1.7639688,-0.47038635,1.48407722
1,-2.53392403,-2.17361878,2.02921892,-1.09428346,1.16449906,0.0148587806
1,-2.08493644,-0.836339191,1.57722843,0.0174927943,0.180616312,0.530085928
1,-1.85491334,-0.252660259,1.3896097,-0.780758994,1.68409735,-0.572976871
3,-0.301537227,2.45662569,-0.381679321,-1.23491171,-0.0176742567,-1.83714199
1,-1.64574429,-1.06334114,2.53850637,0.726806828,2.32884395,0.960685433
3,-0.276792815,2.0591607,0.026221292,0.599862315,1.99887273,-0.465863974
1,-1.63631764,-1.62635909,2.40180074,-0.4492024,0.263362963,0.523575535
2,0.102065102,-1.12390422,-1.30793328,1.54437689,-0.678947751,1.07298706
2,1.17846993,-1.42238001,-1.63482374,0.961545469,1.49658456,1.39954246
1,-3.65164595,-0.382938428,1.67151626,0.929776278,1.89335472,0.416791411
2,1.02438007,-0.720515927,-1.96268403,1.86819213,1.16667486,0.0694740241
1,-2.34076007,-0.262129878,1.49392472,-1.44291684,0.920829516,1.41330079
3,-0.163824077,1.01987509,-1.05009234,-1.78295423,1.42836528,-1.7664669
1,-2.83521974,-1.16232829,0.626882863,0.855150275,1.58540721,-1.22210539
3,0.118440672,2.0207065,0.53308242,-1.80114619,1.8623552,0.158875069
2,1.18571556,-0.9198126,-1.82980485,1.57698122,2.18803667,1.38038628
2,2.47187972,-0.362591996,-0.993236888,1.38976839,-0.54543524,0.932802798
2,1.49937172,0.21086392,-3.00517839,2.50721336,0.540105563,-0.0672531488
3,-0.736416168,1.18548132,0.795525515,-0.327859946,1.37001476,-1.81383688
2,1.66957049,-1.80533044,-1.67092362,1.88085193,0.458716533,1.26934313
3,-0.156644817,0.987026317,0.606765124,-0.0166736506,0.0908999466,-0.480403845
1,-1.7324749,-1.41123324,2.97332849,0.699207928,1.68148057,-0.966159832
2,2.67020149,-0.552035836,-2.31778957,1.1020027,0.604937488,0.892527676
2,1.65230198,-0.795742965,-2.11189082,0.626396153,-0.472815785,1.02435792
3,0.904798754,1.22265703,-1.42456371,-0.8612912,1.34410082,-2.49887913
2,0.726786878,0.117245133,-2.22425957,2.30012229,-0.328530928,0.993913012
2,1.86470213,-1.24124128,-1.85537287,2.970098,-0.277007926,0.120885012
3,-0.270037574,2.22153559,-0.114667916,-1.56391862,1.06041595,-1.11195547
3,0.89190405,0.802515011,-0.504609425,-0.947250231,0.306823641,-0.922580148
3,0.631920497,3.09252471,-0.175216727,0.151096375,2.90665681,-1.6498023
3,0.113221246,1.73078686,0.874922677,-1.07448239,-0.310689783,-0.942137466
2,2.1774148,-1.45236218,-2.02821917,0.730278319,-0.424599719,2.38406988
1,-3.45656801,-0.150180714,1.87180724,0.404819057,1.55839818,-0.325172223
1,-3.78699016,-1.24787553,2.34617067,-0.147196416,2.20736333,1.09844877
3,-1.28309996,2.85540969,0.694944448,0.299769312,1.87086279,-0.135548661
1,-0.956867857,-1.34798876,1.81382822,0.172621082,1.19905414,-0.223667011
2,1.19430015,-1.71081068,-2.37098741,0.725352123,-0.592478403,1.27149818
1,-2.38157616,-1.03080982,2.67290051,1.40148632,0.655307092,0.212167384
3,-0.311756049,2.93562845,0.486719197,-1.43857364,1.59209927,-1.2573725
1,-2.28803017,-0.976657791,1.30722878,-0.146310504,1.48035629,0.893596663
2,2.73673642,-1.35955475,-3.30771968,-0.427298202,-1.09966579,-0.873577236
2,1.95004166,-0.840707667,-2.42519861,-0.313628312,-0.0283037639,1.18487315
2,1.57465271,-0.337023629,-2.14197719,0.16080375,-0.359023864,1.10201688
1,-1.53530417,-2.36815964,0.163028268,0.277571047,-0.204542409,-0.121650202
3,0.667805956,2.43148986,-0.49978942,-0.429204414,2.40901476,-1.05681029
1,-1.2799414,-1.9290844,2.60772782,0.2477203,0.50837876,-0.41678755
3,-0.434177298,2.43244639,-0.326894229,0.0963879457,1.3518454,-1.14006456
3,0.585094442,0.646998735,-0.0201394558,-1.59046373,-0.544327168,-1.28344933
3,-0.23947763,1.82892896,-0.725589065,0.428418135,1.20798645,-1.0764319
1,-2.70670463,-0.370325817,1.60268777,-0.900945797,1.76693226,1.33151323
3,-0.53045818,2.33026596,1.07998284,-1.54360138,1.21868229,-0.00439212002
1,-1.56138519,-0.172592701,1.69293244,-0.0346822972,2.59176249,-0.104799312
2,-0.279450467,-2.25345306,-1.79862317,0.430671816,0.73913401,0.639838315
2,1.9882089,-2.34560979,-2.32388024,1.50832655,-0.138329334,-0.564279908
1,-1.38277714,-0.334635921,1.71066436,-1.95615378,1.44397194,-0.163345504
2,1.23380734,-0.431875555,-2.19369344,1.2914255,-0.858165485,-0.687526058
3,0.265435529,1.89089468,0.0515088684,-0.828073213,0.590321671,-0.513239647
3,0.793762518,0.88565975,0.805164392,-0.944510747,0.321985329,0.459800217
2,1.71951586,-1.48025906,-1.50344777,0.509578354,0.479653402,1.55842174
1,-1.29415802,-1.43169898,1.89372067,-0.25226655,1.66089187,0.489729614
1,-2.932865,-2.04255957,2.35933673,-0.122543294,1.33909565,-1.39154672
3,-0.908946599,1.48614446,-1.493346,-0.766123876,1.50870937,-0.34490567
3,-0.144041569,3.32525308,0.119269344,-2.49578705,1.39206369,-0.749793317
1,-3.01660819,-0.992859634,1.08537939,-0.536885644,1.13946576,1.21820025
2,2.16957864,-0.796361517,-3.86001595,0.629351729,0.122022428,1.6952513
1,-2.38130134,-0.736083224,3.34439221,0.397992732,0.829561262,-0.440394013
2,0.884170394,-1.35189979,-2.56770692,-0.278822559,0.222389297,1.8277085
3,-0.5134251,2.05947685,1.22029363,-0.16366291,0.544030602,-1.178684
3,-0.560595467,1.75774809,0.841053547,-0.620155174,1.03759175,-0.998539579
1,-2.93846985,-1.05465553,3.0673118,0.112294446,1.57738684,0.377972505
1,-0.512653359,0.0961097461,2.86657447,-0.825716353,1.10334994,0.524746893
3,-1.02750472,2.13216885,-1.23089591,0.451951757,2.28217248,-0.337375935
1,-2.4731269,-1.58637496,1.64913791,-0.628535416,1.37724109,0.678893123
2,0.970282209,-0.204658975,-1.85590263,1.20013894,-0.0308901147,2.11736879
1,-0.817701585,-1.06017644,1.61904181,0.474342732,0.618008611,0.279562341
1,-3.66326168,-0.396824422,0.704996355,0.167870486,0.327889557,0.271354473
1,-1.62925491,-0.43914768,1.85569691,0.475444735,1.05688408,-0.335695508
3,0.614229396,1.20702821,-0.0345632518,-1.14143598,0.778659431,-2.13334455
3,-0.208923212,1.32429687,-0.776864775,-1.97256742,2.06400373,0.129019494
1,-1.59541104,0.26751389,1.61544194,0.145390562,0.247465445,0.309739056
1,-0.981395509,-0.903157192,2.5102647,-0.449927802,1.37761075,-0.252637263
3,1.12600345,2.30680198,0.064219405,-0.337351396,1.11631022,-1.1042025
1,-3.31263797,-1.00593671,1.99530185,1.15215054,1.11609807,-0.168829505
1,-2.06373345,-1.03935641,1.2611056,0.623160486,0.978251275,0.238262143
2,1.1046875,-1.27701867,-3.13168955,-0.144113576,-1.57710373,-0.13838901
2,1.47955495,-1.25358362,-2.01732748,0.456138125,-0.0264414349,1.41172886
2,2.59917194,-0.98194729,-0.427083558,0.690668287,1.24977869,0.982444099
1,-1.74456753,-0.573035277,1.96694744,-0.207061459,0.64680075,-0.59693652
3,-0.343281049,1.29953432,0.490025813,-1.1153331,0.00792994701,1.21939166
3,-0.0936387127,2.76404377,0.410504063,-1.34921111,-0.81590665,-0.663751331
2,0.623861241,-1.69067205,-0.67136193,1.27645646,-0.12057968,0.816645383
2,1.37662963,-1.10612656,-2.48394705,0.610709008,-0.314192012,0.943260395
3,-0.405840947,2.21885423,-0.527183888,-0.997846972,2.02574468,-1.4322085
1,-2.58329535,-0.352191435,2.14057001,-1.04168293,0.0741854739,0.384070982
2,1.90521395,-0.132173685,-1.7460413,1.33529045,-0.0501764745,2.1778245
3,0.204426142,2.81715167,-0.597332132,-0.883667768,1.53991973,-1.695718
3,0.121955779,2.44906551,0.801135909,-1.69497516,1.95051479,-1.70988959
1,-1.45243383,-1.02968549,1.09525495,-0.363761259,1.96085435,-0.863634281
1,-2.77025683,-0.0878304968,2.01484372,0.787636125,0.802299155,-0.527065356
1,-1.62681189,-1.69051231,2.39382782,1.44428879,1.64864958,-0.561199848
1,-1.71246528,-1.99540714,1.38790634,0.0466972183,0.791353536,1.04180964
1,-1.42963173,-0.979522651,1.22996006,0.297218072,0.620068408,-0.18737656
3,1.53895929,1.46465934,0.328249291,-0.149172557,1.53461824,-2.23950341
3,-0.535499837,2.72747119,-0.931529283,-1.05347568,2.00036529,0.363040365
2,2.78755217,-1.01723464,-3.10219564,0.677493598,0.217309784,0.604781226
3,1.76418777,2.48012771,0.0271182269,0.843163961,0.49753308,0.449332602
1,-2.19103309,-1.77070051,1.63185282,0.644758942,0.981497107,1.09344801
1,-3.09156233,-0.63734812,2.01221088,1.07307995,0.61278751,-0.165088683
2,1.01739461,-1.74473574,-1.66828707,1.41110894,1.28062348,2.3137485
1,-1.02898844,-0.837457056,1.98094555,-0.496963404,1.18445603,0.155486118
2,0.871952047,0.15801049,-2.19132609,1.23684752,0.309080217,0.67688415
1,-2.43599706,-2.39667469,2.03738324,0.912506522,1.92173686,-1.93462262
2,2.14522759,-0.975424337,-2.05187746,1.31885842,0.333820661,2.34226974
2,2.49945832,-0.673426301,-0.588146829,1.81208496,-0.41311156,0.939614977
1,-2.77689052,-0.257095513,2.16297128,-1.0037168,1.73802763,-0.423491001
3,0.63570841,3.06634815,1.42819301,-1.76602709,-0.389213434,-0.270147005
3,0.409839059,2.5554362,0.374220484,-1.78800218,1.33721251,-1.2504053
2,1.18008053,-1.73832142,-2.38267738,1.19029617,0.221231068,1.66145057
3,-0.0886315707,2.28151228,0.0730169113,-0.303681741,0.502289781,-1.23567188
1,-2.35509234,-0.0712563705,2.13726904,0.620370852,0.0773652537,1.89255981
3,-0.817538461,3.21433888,1.2099776,-1.28436717,1.28011767,-0.395393708
2,1.96125975,-2.01226607,-0.516128421,0.0156443185,-1.59283564,1.44345291
3,0.752434684,1.95790998,0.156420689,-0.636596934,2.10388094,-1.60786332
1,-2.10630389,-1.57327512,1.60775592,-0.992244448,0.377308557,0.0320733976
1,-2.44939286,-1.22842454,1.76579218,0.479933521,0.42499291,-0.202277009
1,-0.980015878,-1.26214222,1.90213921,0.682592541,0.852105892,0.21605469
2,1.5264946,-0.974272791,-3.19312112,1.23229021,0.0916655785,1.13463518
2,2.91252871,-0.872718411,-2.02502366,1.07944464,-0.187717457,0.978342898
1,-1.89660977,-1.33370612,2.57506,1.74635912,1.63869818,-0.050084159
2,1.8144929,-0.602820357,-3.16754652,0.754032971,1.35037165,2.54151129
2,2.98972072,-0.674489902,-2.3247472,1.41914837,-0.361783375,1.84562824
3,-0.0276778826,2.17243282,-0.752398347,-1.10183441,0.93742928,0.0767919886
1,-2.77868404,-0.263863874,2.5308608,-0.318850906,0.475472637,-0.781835773
3,-1.77984411,1.13523163,0.236332374,-1.72796645,0.814263257,-1.59331352
2,2.93473964,-1.0661801,-3.31439251,1.16755963,-0.297193665,-0.386569953
2,1.33045186,-1.23269641,-1.02467534,0.907878285,-0.255556337,1.80646815
2,3.56399992,-1.40647483,-1.9334471,0.766694086,-0.822698402,1.22168929
3,-1.48010505,1.41970291,1.78787816,-1.43722575,-0.0947562044,-1.38027404
3,0.625405421,2.85830816,-1.02987731,-1.98121605,1.60586446,-1.2602124
2,1.10504938,-0.792195692,-2.41117618,0.682809418,1.18346139,2.24992633
1,-1.79525825,-1.95148016,1.1558604,-1.21503454,0.0527688276,0.700956446
3,0.630799566,2.70107459,0.375927402,-1.64062616,1.52581067,-1.51599026
3,-1.26632885,1.79384005,-0.350227287,-0.0693937156,1.39883019,-1.24464726
2,2.5040174,-2.01776035,-2.04142364,1.1113499,0.064920519,1.57359933
1,-3.00629903,-0.961969306,2.15575855,0.368240416,0.587175725,-0.0247228296
3,0.583413513,0.659054052,-0.73458939,-0.274746935,1.1653181,-0.0125670026
3,-0.429809743,2.18014556,-0.889235151,-1.88138011,0.341503228,-1.07231857
1,-2.54901244,-0.836753915,1.48938866,0.679998253,0.435495194,-0.103869542
3,-0.446329701,1.29089547,0.433561871,0.00780370634,1.17323612,-0.588400521
1,-2.00201765,-1.12014118,1.1110962,-0.256244073,0.889518199,1.22196642
1,-3.15036343,-0.486260159,1.33425746,-0.0919019841,1.68957654,-1.05264844
3,0.842599924,0.585747403,0.315208925,-1.59903556,1.77979491,-1.82999153
1,-2.4764262,-1.66362335,1.95926881,-0.619962255,0.948930965,0.0104689891
3,-1.26265875,2.10731831,1.09488552,-1.49971586,-0.10746918,-2.21001455
2,1.31959329,-2.12761934,-1.25642463,1.14594913,0.091407249,1.25260561
2,2.19674285,-0.43919918,-1.65408989,2.67120679,0.714988517,2.7315759
2,1.89984827,-0.971431074,-1.17539949,1.09676101,-0.588842499,1.54412451
1,-0.775317038,-1.40285341,1.48040656,0.0303472013,0.620712285,-1.2623355
1,-1.89378289,-1.7134816,2.52195653,0.0543430124,-0.0369427675,-0.612206307
3,1.13005265,2.02269496,0.00265802192,-2.09624263,2.60786027,-1.7386175
1,-2.9773722,-0.710765373,2.07789889,-0.687764071,1.61721114,0.572789757
3,0.976209113,1.50257114,0.975154957,-1.52796572,0.616212101,-1.58910479
3,0.148625615,1.02584971,-0.739842608,-1.42974396,0.989309483,-1.69374916
1,-3.98369212,-0.818724379,1.20774055,0.821354857,2.68970367,0.614303044
3,0.550468282,3.65276541,0.0825455132,-1.31313384,0.008671198,-0.122022543
1,-2.63796204,-2.05318129,2.58743751,0.212474072,0.449134098,-0.427215237
1,-3.12640838,-0.359490765,1.79283068,-0.424782103,-0.397153397,0.620964971
2,3.23837557,-1.15759268,-0.603866148,1.06445743,-0.244018266,1.48272234
2,1.81184106,-1.04394942,-1.10753824,1.64478697,-0.231042393,1.12168988
3,0.0866527032,1.94572285,0.078509905,-0.686294983,0.396613556,-0.618250215
2,2.79509498,-1.38641145,-2.12378006,1.26986996,-0.00407538555,-0.533375687
1,-1.9455014,-0.943115982,1.89191165,-1.6704254,1.50065276,0.232268015
3,-0.331204977,1.55670585,0.0776541645,-1.21144969,0.875057783,-0.375829796
3,0.471807488,1.41591489,-0.272686254,-1.29744366,0.611992866,-0.907533463
3,0.953563249,1.71549266,-0.0532165061,-0.147676827,0.534132698,-0.44073797
1,-1.64572707,-1.67407467,1.78153376,1.81874205,2.25422526,0.120468195
3,-0.255530391,1.53229347,0.251833717,-0.0995777735,1.10929222,-0.101358755
1,-0.837115614,-0.987243763,2.5597638,0.561201889,1.58884021,-0.83618006
3,0.246011562,1.85468005,-1.23839017,-1.78858905,0.632764409,-1.21486315
1,-2.39879155,-0.226125005,2.59884577,0.562266475,1.5479096,0.286603915
1,-2.39565799,-0.0695434137,4.0147845,-0.0415112713,0.738807971,-0.0900050563
2,1.67576336,0.999598607,-0.931597523,1.10133214,0.223412455,0.362004476
2,-0.0452676745,-0.700728921,-2.0106905,1.01353886,1.05762529,0.494889972
1,-1.25540089,-0.330448371,1.62621059,-0.454853484,1.05427914,0.308511054
2,3.37914421,0.215396754,-1.84471181,1.6732008,-0.298919933,0.407886638
1,-1.13652752,-0.594835565,1.37379748,0.394262526,1.0252872,0.387525877
3,0.0616210715,2.33177303,-0.645872746,-1.08950376,0.650816468,-1.11222028
3,0.264636304,3.32623918,0.725009102,-1.85024458,0.198685255,-0.841006227
1,-1.93802473,-0.852893288,1.92350419,0.499402004,2.59106682,-0.748422266
3,0.26607425,1.90514157,-1.28124745,-2.02587874,0.856789532,-0.646747888
3,0.288085412,1.82043348,0.277876214,-1.0163501,-0.305611026,-0.63819224
2,1.05916527,-1.29053244,-1.25997696,0.550192927,0.841455373,1.93783804
3,-0.891381837,1.18329883,-0.537762821,-1.23206663,1.28954843,-0.585521378
2,2.78668063,-0.872639626,-2.07032055,1.61126312,-1.63245729,0.829574983
1,-0.8757818,-1.54985591,1.41684473,0.0529911768,0.935471492,-1.06767848
2,3.2362986,-2.02019954,-0.740945956,0.65641686,0.913360119,0.967652701
2,1.76974816,-1.26325761,-2.13864705,2.26491453,1.41136216,1.72096235
3,-0.0771538616,2.42070461,-1.03544413,-1.86062563,2.58151687,0.692952364
2,1.85400978,-0.410923535,-3.32882501,1.53775169,0.416895714,0.857965515
2,1.16497901,-2.30488112,-1.69193728,0.870362017,-1.25503828,0.819154968
2,2.44754092,-1.61534028,-1.38459086,-0.0524767458,-0.824410994,0.750695035
2,1.31988799,-0.51640062,-2.29632721,-0.182413353,0.373093224,1.20889821
2,2.01057447,-0.451189265,-3.3617578,1.20483387,0.436388569,0.70377357
3,1.30073863,1.35391669,-0.3286625,-0.718057013,-0.846589648,-1.29124741
3,-0.154209575,2.87461448,1.5853661,-1.02903986,2.0229736,-0.253190303
2,1.74907857,0.204933307,-2.35502871,1.42875904,-0.487122807,0.758102597
3,0.0299875824,2.60104187,-0.583056375,-2.15508662,1.81840111,-1.25665723
3,0.870816719,2.43268653,0.643954826,-1.23776323,1.38122709,-1.61213748
2,2.82715613,-1.42651711,-2.48387581,0.666526729,-0.846334174,1.27050574
1,-3.36474043,0.696577771,0.493733175,0.72465429,1.26891749,0.00946505284
1,-0.274270907,-2.01514573,3.52988391,0.170330752,0.109119203,-0.333693825
1,-1.47650323,-0.135020474,2.28435267,-0.241713645,2.05212995,-0.390571303
2,1.79379525,0.371654068,-2.72719979,1.58995911,-1.61877294,-0.706124481
2,1.15708942,-1.14489914,-2.34040105,0.492550473,-0.114013263,-0.33340673
2,1.39867591,-0.973021077,-2.12355609,0.3775695,-0.760293337,1.26830108
3,-0.190379225,0.589148144,0.585530645,-0.640690144,0.616447658,-0.408281353
2,1.58295596,-1.93053681,-2.31881446,1.79305193,0.139189483,1.66984006
3,-0.692659491,1.4172564,0.38256122,-0.994275455,0.583560827,-1.51835245
2,2.18454397,-1.19008742,-1.56459805,1.42336242,0.621171777,0.330862347
2,2.62553525,-1.6954528,-2.14945863,0.536703798,-0.537019936,0.384734585
1,-2.38411513,-0.892194534,2.17477725,1.22403139,0.266144681,0.171427774
3,-1.36320702,1.97421377,0.346408824,-1.34716851,1.88835418,-1.33705624
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
3,-0.847252534,3.14368263,1.42846097,-0.632024745,2.50824551,0.596244412
1,-1.59237353,-0.0207724917,2.16833461,0.364755601,1.7281232,-0.547653355
1,-1.03102573,-1.19698188,0.150719797,-0.0216381748,-0.172152913,-0.95504431
2,0.938641257,-0.425206122,-1.90462603,0.573760975,0.259183953,1.86854463
1,0.345770245,-1.37909078,1.19826553,0.534994921,-0.630188362,0.22812028
2,1.03028676,-0.972276487,-1.90270971,1.03666325,0.543431157,0.942841837
2,1.59188925,-1.25180979,-2.28697463,1.10634861,0.774979959,1.60766886
1,-1.43586201,1.35760229,2.84583193,-0.116696602,0.435155221,3.21834094
3,-0.177980487,3.19163739,2.56240043,-1.06688666,0.282892487,-0.850307793
1,-1.0876913,-1.88223135,0.740946222,-0.327541245,2.23603534,1.41971515
1,-0.933072656,1.21675628,-0.136645414,0.242809833,0.396546895,-0.132059085
3,1.38597729,-0.577446397,-1.22864596,-1.2498802,0.801430862,-0.38067211
1,-2.33143272,0.178234906,2.18527818,0.465724742,0.638398589,-0.909457322
2,1.06212495,-1.17427103,-1.05367881,1.20968396,0.816134104,1.26618103
1,0.447263697,0.169875296,1.29857006,1.03302776,0.862053803,-1.31087469
1,-0.64127642,-0.735074109,1.40791158,-0.27490012,-0.398132847,-0.344081805
2,1.64683428,-2.80003372,-1.64935027,0.415387458,-0.229939843,0.497199448
2,0.499455995,-0.687637504,-0.114621111,0.505073781,-0.950371571,-0.513627982
3,0.400377129,0.248399071,1.06687604,-0.793235086,1.22375126,-0.286346702
3,-0.28667258,0.44154067,0.532145612,-1.2997852,-0.445085298,-0.471994706
2,2.51719521,-1.04631974,-1.31055198,0.888289798,-0.979789112,2.37348276
1,-1.90032318,-1.25195628,0.016343507,-0.349753343,1.64431425,1.15652647
3,-0.667226005,0.498360936,-1.94653564,-0.379605318,1.07607078,0.619687408
3,-1.80303749,-1.11139477,-0.135980952,0.521673131,1.2556372,-0.189722255
2,3.01895419,-1.25288401,-2.03964904,1.48477098,-1.33648654,1.50381296
2,0.614843523,0.441514926,-0.15798677,0.831181706,-0.87538127,-0.920244853
1,-0.103775137,-0.0900830584,-1.97195865,-0.247369191,0.300934878,-0.444031834
3,-1.92530785,2.64649712,-2.63651478,-0.625648197,-0.203707692,-1.15288704
3,-0.500571316,0.52071649,2.19066544,-0.950534034,0.250566679,0.52424272
3,-1.45800126,-0.585103418,-1.77808372,-0.459021087,0.986978717,-1.1584335
3,-2.07499484,0.35171231,1.39356428,-0.399453787,1.23615127,-0.656254193
3,-0.423795821,0.757215504,2.19691804,-0.708676571,0.450749192,-0.370943336
3,-1.10257421,0.111451363,0.478528373,0.430433654,0.684404941,0.905526654
1,-0.749107528,-2.06489798,0.63265918,0.841413168,0.607081007,-1.10137505
3,0.273912757,4.57101369,-0.00838656692,-0.0713590729,0.308370825,-1.22383802
1,-0.879829158,-3.66862368,-0.477156754,-0.42559237,2.71363816,-2.14974127
1,-1.38584911,-1.34243168,0.580425331,-0.0335039091,-0.86869496,1.86269122
3,-0.506476468,0.0445998034,-0.148455503,-0.87609661,2.87510437,-2.23152311
3,0.749078979,1.05213013,-1.08432609,-1.77847319,0.142041682,-1.64582019
2,0.277310179,2.28476573,-2.33537109,0.574123381,0.951911123,1.37702079
1,0.759127436,-3.88147675,2.21154527,0.0308169086,-0.943803343,0.985573414
3,-1.49230218,3.0477985,-0.432236825,-0.371513974,-0.0546611422,0.253826256
1,-0.0754675703,0.632856265,1.46681035,-0.830716133,-0.101280276,1.36226934
3,1.50831409,-0.657000887,1.37079748,-0.912123428,0.118352538,-0.207215558
1,-1.59681938,0.448149334,2.678135,0.541639657,1.38088469,-2.36461861
1,-0.177595156,-2.610961,0.813260988,0.0954408478,2.04467107,0.21687205
3,-0.824797789,3.225393,-0.472551768,-0.507532456,0.453994109,0.222025039
2,1.41394752,-2.9721804,-0.337781807,1.18603475,-0.474813954,-0.108890239
3,1.47928468,1.81282186,0.0749938673,-1.1012798,0.347243923,-0.0335333151
2,0.449538828,0.32999955,-1.3647486,0.8978696,-0.808744449,-1.50339228
3,-1.44493695,2.91425852,1.07102673,-0.111400493,0.303216111,2.43575082
3,0.113232295,2.43573849,0.797871428,-0.543986193,-0.305071116,-1.00105898
3,0.14580475,1.60992379,0.743078496,-0.744183157,0.0953963969,-1.97134715
1,-2.78777314,2.52190176,1.96701633,-0.0433745621,0.183607434,0.996297693
3,0.189109077,2.92878155,-0.280126511,0.0145133997,-0.145900643,0.218895589
1,-1.7077029,-0.750377857,0.183027233,0.402821624,1.39649503,-1.76325841
3,0.796503744,1.45481093,-1.26459649,-1.04689798,0.0637220872,-0.00677102708
1,-2.7675497,-0.479050756,2.19806679,0.560408824,1.43169923,-1.79030052
1,-0.545522102,-0.73339017,3.22313225,-0.150977207,1.72416134,-1.50124892
2,1.77497513,-0.371841258,-0.0407649143,0.784086339,1.18165816,-1.22924555
3,0.460706633,-1.04277932,-0.188922882,0.67414229,-0.354450851,-1.72056307
1,0.298998677,1.18667135,-1.24168328,0.447363229,0.191522222,0.516377535
1,-2.19584774,-0.45623276,0.573337967,-0.365719156,-0.287647554,0.874681054
2,1.75336421,-0.251209685,0.197564666,0.10253353,0.933608529,-1.03656406
3,0.691887285,1.76622159,0.665803203,-0.72399106,1.61580821,1.19575257
3,-0.297014711,-0.385972997,-1.86255078,-1.11003069,-0.0866088162,0.48423682
3,-0.486132764,-0.400219616,-0.254068507,-0.190812276,0.975304175,-1.35671785
2,0.21379784,-1.45300138,-0.962541198,0.131625291,-0.128558403,0.602750639
2,1.18280694,-0.0765133897,-2.04339928,-0.375150121,0.307137228,0.636649488
2,1.6994018,0.228762734,0.98772398,1.44884528,0.375448371,-1.63346709
2,1.12689489,-1.6207317,-0.361038567,0.124637428,-0.759001443,0.112025467
1,-2.76539016,2.15663798,0.800800763,0.613327193,0.932627788,0.524991229
1,-0.721269142,-0.989923552,0.329133867,0.365075541,0.666786428,-0.353793499
2,0.874998853,-0.836525628,-2.31855111,0.392447104,0.814589212,0.613394368
3,-1.79307718,1.61656652,-0.105177891,0.253309248,0.0361149771,-1.41131846
1,0.58994711,0.314194379,0.930214607,-0.53639557,0.583920128,0.191038771
2,1.06616023,0.752310472,-0.711591433,-0.550487442,-0.368295779,-0.635123158
2,0.183990149,-3.48146332,-0.0585067354,0.678259045,0.325745608,2.05861642
2,0.851567238,-2.49170879,-1.75301129,0.207537996,-0.628915181,0.768149759
3,-0.505748625,-0.197411244,-2.14517651,-1.62646214,1.57187773,-0.0742016831
2,1.91717496,-2.126856,-0.995573516,0.947252413,0.754575505,1.54340928
2,1.31391693,-0.29682942,-0.914366143,0.413329456,-0.150914427,1.67641949
3,0.221803702,-1.96237243,0.776122061,-1.16581801,-0.462719931,0.00901154215
1,-0.887239426,-2.1780581,2.80147267,-0.345433726,1.49228132,-1.30600991
2,3.13250441,-2.87775464,-0.941447871,-0.0105817076,0.69584208,-0.635455957
2,1.5699426,0.154037186,-1.04865792,0.542086274,-0.179430911,0.572379273
3,-0.230908818,1.89604415,1.35554493,-1.02196491,0.880108447,0.809204444
3,0.0084817727,0.264969471,1.01758367,-0.302094732,-0.483943266,-0.697316975
2,0.302176984,-0.639330633,-1.35171085,-0.167394316,-1.26818487,1.9485659
3,0.545464121,1.98176187,0.083460761,0.0101117282,0.47875197,-1.38024859
2,-0.126644001,-0.627012851,-0.0390141873,0.0825359439,-0.256860458,1.13331092
1,-0.124744344,-1.21368239,2.0451334,0.0747211072,0.866687469,0.374651807
3,-0.65183387,0.0619539242,1.80579317,-0.162117481,0.379284205,-0.283378103
2,1.0380503,-0.0765467807,-2.97194919,0.647508026,0.127743862,1.27145789
2,1.06876938,-0.477436927,0.934314493,0.771687182,0.214723221,-0.73232751
3,-1.11020527,3.91408729,0.472531326,-0.131100149,-0.401564896,-1.81316477
1,-1.10667817,-0.854805307,2.46668629,-0.0701288457,0.164913319,0.814599119
2,0.962865871,0.0415315391,0.0584378826,-0.0715775376,-0.134404539,-0.342987964
1,0.263223678,-0.13346416,0.824245876,0.0794708515,-2.05672339,-0.0924004513
3,-0.199436309,1.88103007,-0.849020176,-0.901047714,0.399918131,-0.33068868
3,-0.297280234,1.89753945,0.746759141,-0.367636478,-0.0639652974,-0.549254672
3,0.0317818056,2.13919318,-1.63199679,-0.138636936,0.370376567,0.645841467
2,1.23850095,-0.517511235,-1.20865728,0.963041316,0.0321657408,-0.96734753
1,-1.73931235,-0.656921591,-0.435712495,0.590396827,0.360196495,-1.65993263
1,-0.1660323,0.0793641119,0.274958228,0.067870385,1.80229288,1.50558671
2,0.0894935176,-0.0421689784,-0.381001561,-0.206835783,0.493379396,0.588197972
1,-0.958374788,-2.00763354,1.30448882,-0.0572300612,-0.0195444139,1.57554502
1,-2.25576679,-2.94902626,2.15284199,-0.458035187,0.631166431,-0.786264872
1,-1.33685885,-1.63853816,0.383433652,0.343882182,1.19913222,1.2850915
3,-0.894647038,-1.66680111,-1.61906844,-1.70343388,0.835313568,-1.77272765
1,-1.63468538,-0.789563991,1.53533791,0.682852816,1.40156587,0.0329426104
3,-1.63852878,-0.0572879017,0.0810357189,-1.28608294,1.63764439,-0.187696258
3,0.0347860489,-0.618995463,-2.01552308,0.0284818466,1.65540466,-0.927267533
1,-0.840249297,0.134311308,1.9596492,-0.188274133,-0.0269385575,0.354329019
3,-0.663415863,2.07957454,0.726946896,-1.64602461,0.766579768,-0.201293941
3,-0.0271654393,-0.426728188,-2.05322855,-0.00519021571,0.296559878,-0.867324944
1,0.113598572,-0.722696868,2.48499783,0.100176216,0.747788147,-0.479631838
3,-0.450476276,0.0398474264,-0.285484265,0.595117786,-0.472731643,-2.15703585
2,1.52385085,0.235035823,-1.79141551,-0.293077553,-0.431325767,-0.396107766
3,0.943443281,1.58954029,0.0331083081,0.598886784,-0.18393523,-0.8409187
2,1.79558372,-1.90228071,-3.49675465,0.701531092,-0.254894438,1.43243346
1,-1.33814611,-0.607834241,1.82252776,-0.530601461,-0.627801315,0.0872881054
2,0.436283537,-0.825859255,-0.740395881,0.831646821,0.170441371,1.62899834
3,0.566912731,2.22821558,-1.81189619,0.148484459,1.23265599,-0.0206677734
1,-2.12523556,-0.301542171,2.57191843,0.0811356002,0.811040033,-2.20472711
1,-2.18745997,-1.15278652,1.54795798,-0.297508446,0.937518663,0.221045392
2,1.95947365,0.207868561,-2.31867351,0.226504215,0.45802201,0.368777199
3,-1.10001573,3.16207298,-0.925519901,-1.13362097,-0.7363859,-0.0428115588
2,0.629711097,0.0268594136,-0.812903262,0.603028182,0.492331644,1.91689092
3,-0.0624823139,3.29386433,-1.17211758,-1.12476213,1.25729884,-1.30380257
1,0.519365238,0.903412457,1.69508018,0.101123214,0.912091936,-0.218747152
1,-2.23081514,-0.559154568,2.10806066,-0.451468409,0.425585157,-0.36529347
1,-0.0556457675,0.133253747,0.256479316,-0.257784995,0.982001623,-0.710352332
1,-0.588835398,2.30631135,2.71276916,0.242093329,0.711279851,0.340355533
2,1.53260279,-1.04172695,0.848609871,1.16028661,-0.806459237,-0.290681863
2,0.0913905421,-1.30699071,-0.58118266,-0.522690806,-0.0882765117,1.04823036
2,0.619361477,0.599914584,-1.49530639,-0.0740383897,0.750465408,0.735593573
2,0.50513214,-0.502206143,0.70529902,-0.178545536,-1.4207046,-0.222854855
1,-1.00038192,-0.398371334,1.24513518,-0.0741002582,0.550644086,1.46143238
1,-0.470081963,2.56094643,-1.28595132,0.686155539,-0.801944054,0.0774197523
3,-0.00318273608,0.760454022,2.0952081,-0.0923803214,0.652806615,0.514372403
1,-1.44380093,-3.17184151,0.0108100277,1.71403021,0.725289503,-0.887448498
3,-1.91266792,0.905683624,1.27633514,0.119830983,-0.461465006,0.00536653975
3,-0.0584619516,0.771205977,-0.934289693,0.116638733,1.07956266,-4.43929273
2,0.483383318,0.0335970761,-0.94370526,-0.0399665344,-0.329732127,0.85964479
2,1.06647124,0.698992176,-2.12262892,0.417603319,0.65590178,1.26691034
1,-1.93146433,-0.70684093,0.137642409,0.242128896,0.042997987,-1.1835765
2,0.986325707,-1.69145338,0.730445965,0.144975693,1.36368911,-0.019470925
1,-0.800486018,-1.14539897,1.57370142,-0.694285234,-0.012869448,1.43461282
3,1.67377365,-0.645127969,-0.947925691,-1.01922774,-0.307639828,-0.676451209
3,0.733235331,4.2693993,-0.407325714,-0.714156318,-0.186760105,-0.969893795
3,0.298198776,2.97441187,1.08535895,-0.282630935,1.41084374,-0.884726145
3,0.0544045979,0.831873295,0.731790538,-1.26679073,1.22746282,-0.312105611
3,0.187514,1.32132062,-2.68128251,-1.22393993,-1.25198497,-0.957390788
3,-0.647428862,2.71017525,-0.903695352,-1.03942837,2.30412726,-2.47963544
1,-0.372406154,1.23351965,-0.312530472,0.182800201,1.31894005,-0.631733472
2,0.514368506,-0.597939927,-1.29192329,0.937136237,0.163575017,0.92697173
3,1.1843986,1.05291629,1.28369447,-0.381874976,1.18968927,-1.08756789
3,0.90544073,-2.29156414,0.708241816,-0.684711909,0.0885470675,-0.301497669
1,-0.425187987,0.47901764,1.77543317,-0.496056955,0.775317177,0.258066548
2,0.920702153,-4.74323866,-2.8234006,0.18528038,0.457768583,-0.0333435591
1,0.517435319,-1.08537388,3.09429981,0.296822945,1.98263228,1.83363743
3,0.169522367,2.03898436,1.36428174,-0.378320561,-0.166157055,-2.28957301
2,1.01665579,1.16535634,-0.124536626,-0.269251946,1.458524,1.25805721
3,0.292261469,2.80412378,3.8780338,0.00163415569,1.99803893,0.869942552
2,1.48904389,-0.393967552,-1.16894639,0.466925583,0.441084467,-0.452917468
3,1.1312125,0.943233458,0.818217549,-1.18978101,1.26282044,-0.553278285
2,0.69916196,-1.91985554,0.473061054,0.257679878,0.0678779973,1.95400487
2,1.15748673,-0.00908226923,-0.722658311,1.13864066,-1.25753281,0.93511898
2,1.88346915,0.26075772,-0.225337158,0.57860854,1.85822755,2.43510585
2,1.22474572,-1.83026578,-1.08184289,0.590179444,-0.352035712,1.34269249
1,0.297972121,-0.897571936,0.482971888,-0.0311603449,-0.726852235,0.555744707
2,1.32537315,0.827328721,-0.578585656,1.0186963,1.36087053,-0.253207116
2,1.97347717,-0.642522163,-0.353465628,-0.0133915284,0.824174157,-1.33843988
1,-1.51216641,1.41566405,2.01581357,0.309429699,1.32556778,1.25277283
1,-0.579275872,-1.16656927,0.408886724,-0.0713017871,0.992740058,1.61490416
1,-1.05782526,-0.573794973,4.25837529,-0.732103466,-0.414331154,-1.28767794
2,0.596448238,-0.483695884,-1.88598179,-0.120826878,-0.172512236,0.120959988
2,0.668048016,-0.202935885,0.678546305,0.0499393203,-0.702691179,-1.05596825
2,0.715089891,-1.4348542,-3.22172883,-0.77930717,-0.35605014,1.68945093
2,1.27326877,1.5033798,-2.66719506,0.587964616,-0.0514848521,-1.67776209
1,-2.09799852,0.958245446,-0.07388061,0.211966758,1.57310499,0.906584684
3,0.3064658,0.996485605,-2.21309242,-1.27530502,1.58545273,-1.40676419
2,1.17371204,-2.42881308,-3.38760774,0.132808289,-1.06445578,0.161211134
2,0.80214358,0.59218173,-1.55898545,1.24009737,-2.18958663,0.875860805
1,-2.21056382,-0.282294417,2.86924292,0.58078692,-0.00663674523,1.30325375
3,0.0575387964,-3.05501372,0.695811863,-0.668838037,1.13519768,-0.850791145
3,0.260933912,-0.0615378223,0.885029648,-0.475988253,0.186865576,0.730935904
3,-0.294428476,1.94072413,1.93298696,-0.728758142,0.862464153,-1.69798712
3,-0.540719788,-0.0339326067,0.0269506457,-0.330996852,-0.243910069,2.52276691
1,-1.50884486,1.43518762,-0.0814522774,-0.452612645,1.91144278,-1.30609018
1,-0.551743596,-0.220369723,-0.369885103,-0.633241608,-0.0272474357,-0.146802785
3,0.367253975,-0.793314322,-0.0375956223,-1.37914724,1.64454321,-2.09512226
2,0.603875199,-1.46977796,-2.17947503,0.998683246,-0.445540994,-1.72980493
1,0.766810242,-1.71037378,0.0521356818,-0.143364235,-0.274892839,1.38962208
1,-0.92888039,-1.92882567,0.96407354,-0.226681802,1.12715483,0.914927502
3,-0.425303897,1.12030656,-0.812344465,-0.703034435,1.89069736,-1.40314478
3,-0.725517263,2.89077482,-0.108281383,-0.111851097,2.42557132,-0.757870065
2,1.26376181,-0.761581244,0.00414275286,1.18666748,0.434084822,-0.900945611
3,-0.80640867,2.10856928,-1.89865773,-1.14965106,0.725196714,-0.869933333
1,-0.824896486,-0.672951701,2.47083331,-0.472871226,0.611550881,0.0086388065
1,-1.04953013,-1.0207727,0.302639124,1.32977154,0.258884509,-0.434578476
1,-0.173918184,-0.513784264,2.77803185,-0.465687638,0.284585967,-0.106070751
3,1.13905342,2.5219493,-1.03742739,0.29212716,0.746053873,-1.03501786
3,-0.755193919,2.4000362,-1.71620088,-1.16128835,0.602501909,-0.0102749926
2,2.48263096,1.92179124,-0.703386354,0.576568213,0.575713229,0.250364027
2,0.865028598,-1.44515231,-2.62875133,0.365715802,0.00228080728,0.172368886
1,-2.70589142,-0.366907497,1.44088387,0.749767359,0.548409488,0.521848726
1,0.57763004,-0.367040215,1.09543158,-0.4082276,0.821769508,0.845869281
3,-0.799088454,0.840862759,-1.55201134,-0.854930771,0.0759585032,-1.51555267
1,-1.87927046,-1.46733999,2.67222135,0.105190984,-1.16622542,-0.916119281
2,0.518659928,-4.33845115,1.99976934,0.167556821,0.843533688,0.380203343
2,0.665598418,1.26794652,0.337856385,0.763649669,0.0791010528,-2.16186312
1,-2.49186573,-0.102785724,1.99809954,-0.78187785,-0.706867983,2.56935871
2,1.63152659,-1.16133979,-1.63614733,1.2319488,0.690020602,-0.185957605
1,-1.18054143,-1.93698786,0.849148895,0.0327782028,0.860586754,-1.7337887
2,2.56486227,-3.0113289,-0.773737878,1.45458761,0.337832438,-0.277167084
3,0.728374964,1.18414227,-0.40952121,-0.748171875,-0.88071543,-0.554521887
1,-1.62219999,-0.855840972,0.89228661,-0.660817556,0.129365561,-0.0891799648
2,0.561676221,-0.166893675,-1.55491734,0.56889895,-0.201357376,1.2171451
3,0.975275528,-1.28717647,-0.431092713,-0.288524018,-0.209673918,-0.800393476
2,-0.848205503,-1.40506824,-0.330722435,-0.0355724373,0.197013286,-0.72050965
1,-0.691160148,-0.00248683496,0.67483292,-0.365131839,-1.03858162,-1.1488993
3,-0.345099071,3.56946476,1.58080447,-0.957949892,0.544895199,-2.97866886
1,-0.129645082,0.734391836,1.90377036,0.779536134,0.739723391,-0.817828014
3,-1.21284443,0.590664491,0.766600663,-0.62235659,-1.00649419,-0.197034106
2,0.656189284,-0.265251817,-0.0882320231,0.42353783,0.978449486,0.477714378
2,0.177389655,-2.29488653,-1.57549175,-0.0249588277,-1.10068643,0.346288325
2,1.16537029,-0.495121079,0.0777644703,0.70627386,0.588057551,1.2409055
2,2.18285881,-1.60646587,-1.06917044,0.654789563,-1.16691558,1.27284043
2,2.72892545,-0.067952455,-2.43215779,0.651117686,-0.637203859,1.07830423
3,-0.011427525,0.162623358,0.358730191,-1.92386754,1.18390725,0.475355927
2,2.12154795,0.0861191613,0.176758835,-0.290428232,0.794181958,-0.512393619
3,0.777034315,0.0247539193,2.17738933,-0.230998214,1.18790228,-2.34434446
3,-0.815212055,-0.133062652,1.00821645,-1.34864365,-0.390674753,-0.727265021
2,2.19178121,0.283630831,-1.65554477,0.445779938,-0.425844131,-0.439472293
1,-1.4600003,-2.55708229,0.140058066,0.126795645,0.578900204,0.52647106
2,0.424730784,-0.972092692,-1.17456082,0.786327179,1.3983296,-0.434887456
2,-0.179423408,2.3661951,1.22445259,-0.175129033,1.13893812,-0.890113379
2,0.927351465,0.370763572,-2.09414428,-0.232462954,-0.56880119,2.4145215
2,0.569287755,-1.08063677,-1.82833843,0.172443821,0.82308775,0.757023523
3,0.775195881,0.211742267,-1.29080859,-0.557788632,-1.30691968,-0.523104006
3,-0.425874704,0.284343486,0.241622871,0.085086962,1.39408197,1.70272149
3,-0.235803856,1.3051441,0.648865699,-0.512859874,0.199475731,0.136402838
3,0.821752103,1.50132235,-1.22564213,0.562889501,-0.386028066,0.0937335848
2,0.908834245,-0.530957923,1.17640666,0.676425107,-0.692169769,0.400528201
1,-0.314708092,0.878299677,2.38526538,0.284279827,-0.219611417,0.461442841
1,-2.23986523,1.12133583,1.07126307,0.605471822,0.285071159,-0.0689683136
1,-1.4210868,-1.93017262,0.757350359,-0.880239849,2.08482088,-0.818434834
3,-1.65196011,-0.820880017,1.5268025,-0.515579952,1.82315876,-0.28525575
3,-0.941908427,0.210017095,-0.230598773,-0.671467463,0.0482690062,0.573271062
2,2.10103516,1.89225021,-0.422440169,-0.343060793,0.0572028188,3.43461881
1,0.0100400366,-1.71402302,1.30020793,0.846367998,1.09152833,0.615343854
2,0.38844237,-1.14772787,0.650448213,1.5931207,-0.251620943,2.18955437
2,-0.680092661,-0.245948549,-0.534136142,0.77606131,1.99779767,-1.87300804
1,0.959932973,0.718527812,3.16095486,0.478320778,-0.973100084,0.419182779
1,-2.3104412,1.82368538,1.1986122,-0.821899847,0.0783035226,-0.284354584
2,1.02940628,-2.82211729,-0.441704339,0.53745666,-0.883307843,1.52525695
3,-0.0706747602,-1.97269904,0.312227981,-1.09687789,2.46956865,0.223556821
1,0.17783364,-1.28352719,2.01782204,0.0449370778,1.27856344,-0.128268993
2,2.27885917,-0.255784562,-0.858278383,0.399630182,0.564191002,-0.505042399
3,0.201663873,-0.334142729,0.925134282,-0.659130908,1.20385689,0.177796474
2,2.76144427,-1.73930263,-0.33747375,0.210577773,-0.0817861317,0.926373338
2,0.165759446,-0.538432497,-2.47242649,0.677439643,-1.07637433,-0.389962388
1,-1.6652614,-2.54625709,2.0317426,0.179174464,0.507338756,-2.43362398
3,1.40244615,-0.213259906,0.545931414,-0.121282301,0.752708297,-1.66218446
3,-1.40732477,-0.00275226552,-2.24552462,-0.816564762,0.255757399,0.0460349144
1,-3.16058239,-1.80085701,1.93031553,-0.646274654,1.52388805,1.73336252
1,-1.5157053,-3.08705799,3.50030222,0.237135241,0.817178093,-0.447258112
1,-2.44497239,-4.15099514,0.536809358,0.119772371,1.0038965,0.47628319
1,-0.355455105,-0.984371639,2.21590413,0.538399183,0.352637583,0.382041178
1,0.175508861,0.18313494,1.6955637,0.465815107,1.19528533,-0.875236498
1,-1.17320081,0.833874802,0.361927655,-0.532936546,-0.695252708,-0.500423165
2,0.395405458,-1.4044264,-2.6453916,1.10771981,1.56610511,-2.80306521
1,-1.77333754,-0.735191084,0.82002364,-0.203812566,-0.325562021,-0.888254412
1,-1.33020969,-1.91973696,0.675225918,-0.455791312,0.36232423,0.236287865
3,-0.167316997,0.663516613,-1.39616191,-1.06087675,-0.745633329,-0.408646017
1,0.171583617,-2.55991073,1.18290616,0.161171636,0.651401363,-1.05510383
3,0.650683833,2.05818422,1.71397233,-0.883733187,0.800091192,-1.1809622
2,-1.48806323,0.994522206,-0.0116715091,1.15134548,-0.662965821,-0.510661725
3,-0.189211768,4.1548319,-0.60603458,0.050060798,1.17728247,-0.269075581
3,-0.320038856,1.10456815,0.936510021,-0.951026058,1.40963251,-0.821868815
2,0.451835058,-0.50157763,-2.02480713,0.900210558,-0.690337092,-1.22773237
2,0.14434509,2.28218675,-0.350934061,0.808559488,-0.582404804,2.53820431
1,-1.07466327,1.61404078,1.74506429,0.905699344,0.0141668845,-0.178532335
2,1.54323475,0.625454436,-0.809458652,1.05014378,-1.60409242,0.498779103
3,0.552132301,0.607688279,-1.60408488,-0.537057349,1.4538855,-2.04125229
2,1.46102216,-0.68136492,0.315951303,0.677663837,1.41949954,0.808907038
2,1.35368992,0.0768541116,1.75401413,0.0827186254,1.4676275,1.15344674
2,2.37087001,1.85954915,-1.83197195,-0.878417482,-0.412572834,3.50434947
1,-0.728238904,1.06513988,-0.457293189,0.483823979,2.21475068,1.71421679
3,-0.0387073374,1.67283583,0.135363454,-0.464734941,-0.414011518,-1.59972894
3,-0.240135014,2.56232118,-0.661209756,0.461202988,0.084026109,-1.81174961
1,-0.171313024,-0.828797085,0.211998607,-0.145312674,-0.167968771,-0.469026587
1,-2.08172967,-2.00040976,0.459971227,-0.286302767,0.629642631,0.139724016
2,0.810141757,-1.90046284,-2.86780924,0.922006065,-0.71765259,1.64030788
1,-1.15628892,-2.4298685,2.17852807,0.195958232,0.279798443,0.187646682
1,-1.14674639,0.524929347,0.583498439,0.27113611,0.0767963258,-0.962198822
3,2.20262371,-0.224921438,-0.025939275,-1.3166167,1.08881638,-2.44805446
2,1.39228862,-0.905041541,-2.79795577,0.341863031,-0.865096918,-0.691847017
1,-2.47667106,-0.00104291788,1.63532498,0.270308061,0.13999023,1.05019747
1,-0.767763876,1.84882967,1.77844845,-0.562572969,2.01947541,-0.868781479
2,1.46122884,-0.87159207,-4.11239207,1.52188555,-0.0806417445,0.140987798
2,0.828912834,-1.41872126,-1.14454735,0.809151728,0.498301175,-0.93394774
1,-3.09635178,-0.0790056195,1.75766953,0.712487483,-0.814973341,-2.17936216
3,0.502932666,1.94889018,1.49242668,-1.09662788,1.30617833,-0.102815105
3,-0.791340374,-0.715743726,-2.05100258,-0.600659105,2.74999146,-0.829418463
3,-0.624622569,2.14175643,-2.13486402,-0.961136873,-0.216549622,0.244047598
3,-0.379023187,-0.0555162938,1.01315917,-0.703523334,-0.0912380522,-0.975579832
2,1.13185184,1.51163946,0.718400921,-0.425167889,0.457867813,1.75524194
3,-0.156641376,1.6446662,0.566507734,-0.518791506,1.07190802,-0.0944293684
2,0.952668838,1.35460732,-1.16390846,0.597825485,-0.946948968,-1.82533161
2,-0.6934102,-0.920459853,2.64150052,0.966281712,1.37308576,-0.785466476
2,0.0588189346,-2.66326518,-2.13681845,0.981117648,-0.0091039062,-1.60450531
1,-0.1396453,-1.4371142,2.09423072,-0.646165672,1.71342654,-3.1093834
1,-0.414402881,-0.159901119,0.208486507,-0.70535446,0.527526144,1.01970018
1,0.14694543,0.38000233,-1.71149747,-1.15236022,0.314239971,1.2129877
1,-2.90544065,1.35073135,0.728904227,-0.554442027,0.606654233,-1.03509977
3,0.300466377,2.3844146,-2.2073785,0.130896086,-0.0111312685,-4.31461695
2,2.80684124,-1.03646466,-1.61629634,1.19002889,0.07784395,-0.667505283
1,-0.261581559,-1.73778382,1.09147634,0.195542783,1.55681249,-0.26572533
1,-0.953880729,0.741649464,0.210496511,0.0310588172,0.714553332,-0.490158552
3,0.178854785,0.532336444,0.0887072997,-1.15144396,0.942815137,-0.761097315
2,2.41989796,-1.9199127,-0.741103725,0.61997062,2.25718854,0.820498806
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
3,0.921038138,2.62163289,0.583755208,0.697115831,0.364727351,2.13790871
1,-0.011753533,-0.876885428,-0.178369714,1.00726152,1.37566584,0.372143946
2,-0.0726911506,-1.90817852,0.555713619,0.937633102,0.941820207,1.00888886
2,1.82252475,-0.226057899,-0.528510603,-0.839850979,0.428201392,1.17704663
2,1.0394103,1.64196151,0.568877583,0.319907762,0.158218897,1.25601842
1,-0.148373369,-0.637349907,0.465763301,0.912936724,1.19297206,0.452658736
2,-1.98933859,-0.252155084,0.0193879862,-0.690345641,1.69519719,1.12095909
1,1.16380815,-0.229449368,-0.392341571,-0.93020887,0.555659444,0.177572823
1,-0.884858983,0.214094765,-0.656354785,-0.724738048,2.27448394,0.498799692
3,2.8937661,-0.271847531,-0.218324675,-0.574238379,0.416601252,2.43201688
1,-0.438502615,-0.82301312,0.618857569,0.779869774,1.16768501,-0.151519522
2,-1.47421861,1.21341381,-0.902895402,-0.565216856,2.38123798,1.07743796
3,-2.90515222,-0.172508595,0.300420934,-1.08108812,1.50668003,2.16881576
3,2.50594625,1.25340207,0.817567217,-0.768609249,0.5771978,2.11054685
2,1.66244554,0.621491008,0.360273779,-1.25602979,0.259407968,1.26550817
2,1.93412482,-0.977979381,-0.72784867,-0.300730379,0.470803962,0.853212728
2,0.707555034,1.90389581,0.692365703,0.808522185,0.384304394,1.12204166
2,1.03349291,1.95180044,0.437019193,0.48500685,0.115731391,0.985202908
2,0.0990845384,-1.84056895,-0.0868924672,1.06079629,1.42306778,1.11271867
3,1.64403474,-2.54848938,-0.641828697,0.570892381,1.25113942,2.3182237
2,0.707262762,-2.07152255,-0.800364058,0.152370946,1.22308126,1.16962572
2,0.417088092,-2.12067788,-0.189524614,1.01725914,1.02974876,1.00199036
1,0.645600652,0.175831959,0.91632243,-0.0347183693,0.41415259,-0.202505331
1,0.756366374,-0.0855889434,0.206394581,-1.07957123,0.726506633,0.0635997377
3,-2.61951184,0.685471775,-0.660052178,-0.745339643,2.17457645,2.31217686
2,0.124872249,-1.9268161,-0.462670515,1.25273635,1.32400371,1.14492889
2,-1.70296802,-0.921428675,1.16940684,-0.219750905,1.67406936,1.15159156
2,-1.789264,0.214557078,-0.300545029,-0.862952358,1.81395471,1.38503533
1,0.844181438,-0.552115327,-0.901197532,-0.530037253,1.03322994,-0.190654527
1,-1.22034526,-0.774983255,0.725635579,-0.502994371,1.83695594,0.0980583195
1,-0.293380433,-1.2728254,0.488612666,1.19640637,1.16266466,-0.0584682015
1,0.986195091,0.299548699,0.225890649,-1.10754078,0.355803591,0.0990346083
1,0.21773839,1.07566534,0.467507322,0.484791974,0.00193582848,0.258226254
1,0.614130755,0.806628382,1.03951092,0.397796173,0.302150477,0.205060041
2,1.75160675,0.919506606,0.768673751,-0.289063287,0.410857732,1.28396366
2,1.96521547,-0.808839736,-0.446308589,-0.796686898,0.818782027,1.00166346
3,2.60699099,1.32520788,0.793552011,-0.438639463,0.65609247,2.43945075
3,-1.80649216,-2.46282423,1.08739611,-0.028529356,1.38430363,2.32325562
3,-2.92871408,0.450405414,0.00455315614,-1.58669132,1.77456438,2.07051508
3,-2.6453405,0.85121582,-0.373587404,-0.640704753,1.78711936,2.26520026
3,2.51421951,-1.56819194,-0.957438329,-0.616037317,0.847892552,2.23379319
3,2.40036052,2.11925581,1.09334235,-0.193504016,0.596591645,2.12989092
1,-0.350012871,-1.03913213,0.226603779,0.928534818,1.36494208,-0.250846012
2,0.988977729,1.43798096,1.17044346,0.613929687,-0.0999808061,0.846049955
2,-2.01547442,0.39145601,-0.263508143,-0.939568512,1.61327409,0.950405704
2,1.37054989,1.48055387,0.782090547,0.56145163,0.237207605,0.928018034
3,-2.96351933,0.0588989625,-0.0257784783,-0.616630716,1.76917527,2.01161857
2,-1.80709961,-0.211998043,-0.13072027,-1.13800053,1.74893222,1.16861715
2,0.271688482,-1.76005692,-0.118778961,1.13747767,1.41638885,1.1093532
2,1.22426686,1.65728509,1.06754119,0.479963524,0.0874818891,1.0430331
2,2.05325118,-0.352726509,-0.467221493,-0.843424465,0.818032962,1.03830268
1,-0.526059213,-0.784466235,0.240177772,1.2214251,1.37738101,-0.159896651
2,0.760550441,1.87758405,0.569425417,0.653336813,0.409783584,0.974210517
2,-2.0524077,0.837163035,-0.6628781,-0.852136943,1.81933525,1.06329239
1,-0.02770964,0.905028066,0.382469491,1.18658839,-0.137987881,-0.153299401
3,-2.58115226,1.78723216,-0.864493725,-0.365913429,2.32787417,2.12544504
3,2.67702256,1.10136841,0.746476794,-0.899290022,0.325684487,2.46917507
1,-0.0798583139,0.952524304,-0.228186104,1.22265198,0.0791493834,-0.132844478
3,1.95253963,-2.45032197,-0.797893252,-0.0225497002,1.15190608,1.76860416
2,-1.35997332,-1.0393715,0.763138548,-0.879291026,1.67343494,1.21991343
2,-0.875734213,-1.65625587,0.556887733,1.20638345,1.30327495,1.1025388
2,1.8396687,0.175789781,0.303094894,-0.928685332,0.970318987,1.20839439
1,1.10342385,-0.0279076,-0.319558152,-0.835177756,0.969251394,-0.072673999
3,0.000951554179,-2.79593459,-0.0415210818,1.00346437,1.16430934,2.12789344
3,2.96832817,0.966868947,0.516973414,-1.13955258,0.761006312,2.31918572
3,-0.0581684391,-3.06685289,0.033343712,1.30216577,1.16282328,2.32832772
2,1.93219289,-0.100724855,-0.0616705751,-1.41477376,0.524766473,1.28554113
2,1.98942505,-0.420505267,-0.407155466,-1.06269858,0.798945072,1.04201424
3,1.57235117,2.14781085,1.10685818,0.234271644,-0.0502896474,2.05217584
1,0.253945484,-0.649881107,-0.194822448,1.07428478,1.08434299,-0.336185041
3,2.12000556,1.67158084,0.938520998,-0.196046684,-0.195289798,2.20453357
1,1.06429281,0.134598126,0.643292647,-0.737786627,0.519529757,-0.119344318
2,-1.55876243,-1.59219636,1.04638609,0.471775922,1.31085445,1.21754632
2,-0.299916139,-1.78596172,0.649118187,0.696808349,1.65864747,0.849109848
2,1.64907549,-0.39122591,-0.222953428,-0.955601949,0.746040565,0.807897862
2,-0.37044719,-1.96720766,0.27929248,1.17604272,1.41399021,1.11679037
3,1.1519683,2.67917841,0.928325207,0.722044557,0.495367331,2.26002148
1,-0.835760538,-0.799568281,0.611744584,0.922380842,1.3868559,0.196058731
1,1.11192267,0.395037993,-0.0769306565,-0.95115258,0.362260936,0.333467922
1,-0.699935238,-1.02787177,1.12277777,0.12504966,1.51494002,0.081338998
1,1.30022146,0.298741232,0.416551461,-0.78574984,0.398040684,-0.328300455
3,2.8262533,0.681946993,0.540249981,-0.579510141,0.674543239,2.16999973
3,-1.00877968,-2.66737227,0.882014086,0.660433952,1.60580684,2.29695707
2,-1.89902515,-1.26385997,1.19654656,-0.261505357,2.01791763,0.894704723
3,2.2592589,2.41550201,0.694120111,-0.135027192,0.538450712,2.3767818
2,-1.51025018,0.989662641,-0.970504918,-0.0638798647,1.8433506,1.0974187
3,-2.48829867,1.53160269,-0.643345584,-0.326197839,2.26145029,2.1518861
2,-1.37434857,-0.981648267,1.079946,0.0860371652,1.6817027,0.945956304
2,-1.52266822,1.42649994,-1.21580438,-0.454899596,2.50866738,1.13174314
3,-0.020467997,2.85085293,0.322762155,0.76366089,0.313493799,2.00698695
2,2.21725158,0.543004241,0.917064786,-0.236764456,0.47477902,1.38196986
3,-2.88496217,0.845530911,-0.57118018,-0.593290063,2.26397408,2.36171284
3,-0.901756395,-2.63067438,0.46849056,0.675949254,1.58549811,2.14169943
2,0.581630763,2.12165223,0.4704119,1.13682647,-0.295621634,0.955545926
3,0.133865305,-3.30702393,-0.1100839,0.735067382,0.964456952,2.15347027
2,0.970015462,1.73104121,0.863289067,0.986326714,0.310312961,1.00762941
1,0.259346595,-1.05378443,-0.249495096,1.21701166,1.13851367,0.108851605
3,2.87193893,1.81883429,1.25645326,-0.26962115,0.412151537,2.0710874
1,1.08249785,-0.623653106,-0.584209191,-0.762261022,1.01888791,-0.0938270966
3,-0.823417205,-2.82992792,0.507839177,0.724022993,1.24421126,2.22837948
2,-1.55687378,-0.611842854,0.438270433,-0.9195698,1.91655516,0.974085271
2,-1.2709618,1.34461806,-1.11936333,-0.139570536,2.22475114,1.11825995
1,-1.0105267,0.340020826,-0.702497174,-0.400256494,2.20474866,0.197904197
1,-1.15170052,0.275770647,-0.302245394,-0.937110862,1.9024716,-0.00946724916
3,1.87481624,2.17595899,0.628930353,0.411889709,0.642177085,2.29523264
2,-2.14222901,0.0716246587,-0.2245579,-1.1814115,2.45601353,1.08597702
3,0.261810671,3.03084696,0.105239165,0.782314663,0.168954045,2.31699114
2,0.304078129,-1.93753729,-0.693295979,0.930867488,1.14570756,0.863377706
1,-0.807603685,0.589254115,-0.469132218,-0.387034039,1.88751187,-0.0661889082
1,0.685812305,0.349358913,0.818692854,-0.704015146,0.433634799,-0.021808327
3,2.87401524,1.05681363,0.409836161,-0.610904442,0.547975788,2.32960863
2,0.550183489,-1.77101489,-0.33927891,0.800774317,1.00800092,0.941773112
3,1.04290891,-2.54758595,-0.747876554,0.596436443,1.16223836,2.42848296
1,0.105446682,-1.03886713,-0.00794644808,0.999990024,1.79529305,-0.393525339
3,1.27351752,2.75908765,1.03175885,0.809271601,0.164010496,2.31591791
1,-0.472063218,-0.754191104,0.620506915,0.681455125,1.42151108,-0.0519416417
1,-0.918216053,0.859270719,-0.700500004,-0.867665905,2.12359439,0.0588621992
1,0.387449657,0.837783516,0.734674072,0.0366621466,0.400111705,0.063532291
3,2.79099771,0.789741342,0.731779867,-0.907580138,0.3712847,2.54775522
2,1.04268665,1.63915162,1.09496594,0.416968211,0.138461281,1.01909927
1,0.183063795,-0.9192418,-0.548319351,0.933541483,1.07974041,-0.00318818277
2,-0.920337265,-1.83517452,1.23966349,0.513044963,1.59232415,0.987367714
1,0.592495811,0.552068519,0.811892487,-0.429767544,0.471118299,-0.0411861598
3,-0.84100167,-3.02010781,0.318042294,0.605602429,1.34023215,2.00917875
1,-0.780059628,-0.322331708,0.936767436,-0.50846251,1.77161024,-0.289245798
1,-1.01086449,-0.492242601,1.35109849,-0.0937904625,1.65665808,0.0955034983
2,1.32056456,-1.53978517,-0.684827259,0.310111789,0.707975922,1.2209157
3,-2.9673303,0.775129395,-1.01277602,-0.49417878,2.00976485,2.61329689
3,-2.49380162,1.56597923,-0.939335799,-0.781427752,2.12826292,2.12110793
3,0.812422584,-2.75852695,-0.777368403,0.475517794,1.36240193,2.34423052
1,0.599847088,0.592426068,1.00581869,0.404902708,0.148100935,0.130660391
3,1.58803109,2.49552427,0.811095147,0.462621197,0.254977814,2.13363186
2,-0.289346926,-1.76641664,0.0696141562,1.19081088,1.51208852,1.09942654
2,-1.73837228,0.481558051,-0.565029039,-0.801487032,1.85352452,1.17453953
1,-0.452763755,0.618273126,-1.04054296,0.0405462603,2.22700357,-0.585076161
1,0.223330347,-1.35999976,-0.184427361,0.890212691,1.16165126,-0.153643815
3,-1.28519816,-2.78473748,0.945104636,0.338852731,1.54172594,2.08194784
3,2.28369401,2.16150198,1.08700111,0.19791113,0.40739121,1.87651609
3,-2.59768176,1.29580688,-0.805962646,-0.6238972,2.18900653,2.04887715
3,2.61284268,1.67393929,0.69088784,-0.252191665,0.45368646,2.10608195
3,0.725133503,2.80212304,0.221856601,1.03007903,0.0669988585,2.56942569
1,-0.769439914,0.299778761,-1.02743939,-0.704322173,2.0468753,-0.152381986
2,-1.36757433,1.29316523,-1.1994077,-0.267736177,1.84397872,1.58134535
2,0.976443065,2.26512676,0.816920292,0.940199299,-0.00611164931,1.21151352
1,0.435299285,1.32808133,0.491298161,0.874909906,0.280443343,-0.116551748
3,1.91215463,-1.85307844,-1.25072038,-0.392234406,0.946662401,2.54774399
2,2.01063988,-0.614640492,-0.376747396,-0.991555105,0.50474728,1.20266602
2,0.976271993,-1.39941273,-1.13683719,0.19519923,1.06110113,1.23967344
1,-0.853526899,0.190980858,-0.310913124,-0.680746478,2.04121133,0.177858021
1,0.253940298,-0.806860776,-0.263512507,1.31161264,1.1745439,0.2516649
1,-0.720462672,-0.985013059,0.788059397,-0.720766776,1.73509081,-0.159259881
1,-0.563190388,0.599826541,-0.674326734,0.372364296,2.07549415,0.135477706
1,-0.0442606668,-1.01098158,0.22788639,0.918188956,1.12665426,0.0834305639
2,1.81635754,0.732856341,0.747995763,-1.05426271,0.771171224,1.18206779
1,-1.02698699,-0.574523902,1.04972134,-0.44481332,1.46794125,0.0541770388
2,-1.9327804,0.583871279,-0.344499373,-0.970084069,1.94727698,1.19782529
2,1.81478006,-1.07092023,-0.663113263,-0.269647729,0.971198886,1.29674784
3,1.56407599,-2.62666059,-0.868109694,0.340237902,1.02116268,2.2625885
3,-2.95008827,-0.271791454,0.237110533,-1.14287939,1.80285271,2.65691199
3,-1.68298033,-2.42970286,0.899402499,0.261982106,1.54771677,2.5815364
2,-1.66269833,-0.984856716,0.737034582,-0.3620859,1.43344773,1.1278768
3,-2.41952565,1.30007574,-0.611512988,-0.761223759,2.12461067,2.28045556
1,0.728920521,-0.558199979,-0.740083709,-0.279556322,0.813397879,-0.0141813835
2,1.60864902,-0.898768253,-0.830217796,-0.355727193,0.879246664,0.974148443
1,-0.526315349,-1.06074183,0.830318739,0.33304805,1.80134909,-0.0413280071
1,-1.12758559,-0.149576842,-0.0578466694,-0.864062998,2.16696391,-0.197884835
1,-0.454619692,-0.965317996,0.977172767,0.562894119,1.65451241,0.106222938
3,1.72169322,2.4365617,0.765859343,0.634241492,0.257149739,1.9176786
3,-0.988934152,-3.14900819,-0.0388086964,0.947736471,1.51993158,2.3021446
2,2.20415461,-0.336101911,0.172218038,-1.14241849,0.779449805,0.990393896
3,-3.04112561,0.265428717,-0.0867039539,-1.11347876,2.0989666,2.27281676
3,2.14978759,-1.95625293,-0.858676471,0.0829150658,0.812911802,2.54448308
3,2.84917048,-0.231472363,-0.0468979593,-0.798624695,0.737301611,2.0738172
2,0.936700396,-1.39006809,-1.01307366,0.405978993,1.08438369,1.12461209
3,0.344473578,2.91482657,0.118467258,1.37223881,-0.0732761576,2.08830106
2,-0.698804982,-2.20852172,0.736820218,0.939836301,1.29238477,1.15011455
3,2.7412382,1.24443735,0.593452375,-0.460954435,0.383162972,1.90905391
1,-1.13405945,0.0984274986,-0.610345427,-1.18003414,2.1879738,0.215334182
1,0.530852768,0.945631102,0.939834468,0.288269073,0.246946341,0.202976803
2,1.75308207,-1.04397159,-0.760095389,-0.136013215,0.698059476,1.18662635
3,-2.78046287,0.463836503,-0.350123393,-1.15433307,2.12121807,2.04243957
1,9.39138488e-05,-1.16036581,-0.169644048,0.811409168,1.03228827,-0.0809727294
2,0.827599447,-1.86529251,-0.455257455,0.830484418,1.1574606,0.944244134
2,1.45925743,1.51669489,1.22489619,-0.271645658,0.633696879,0.867288418
3,-1.23524804,-2.77389246,0.709676863,0.507136496,1.28581042,1.95195111
2,0.75458493,1.90951152,0.710716134,0.63863132,-0.0267391368,0.685077042
1,-1.01607366,0.746084693,-1.04919815,-0.0790502719,2.11474432,0.191300908
3,2.78082623,-1.1820183,-1.19420894,-0.0435622495,0.621715874,2.34929443
3,-0.262158542,-2.57234862,0.0979041433,1.0541107,1.00390144,2.03387939
3,2.79148477,-0.317999924,-0.107849406,-0.916616278,0.657796407,2.02822883
1,-1.17472333,-0.183432401,0.515841717,-0.408202721,1.58524636,-0.00874161896
2,-0.940454793,-1.92256638,0.550308134,0.848646231,1.46916133,0.895140494
1,0.525397674,-0.605456127,-1.2065903,0.308969499,0.939725423,0.047595072
1,0.960801521,-0.63453394,-0.688981415,-0.4573901,1.03184389,0.0649844901
3,1.43271315,2.4865328,0.534084063,0.334585012,0.0994875636,2.24962855
3,1.57586844,-2.49642602,-0.491690669,0.502065946,1.14899441,2.11051879
2,1.37993695,-1.65241175,-0.737314041,-0.380796504,0.911336607,1.03010098
3,2.71825444,0.307381419,0.10245564,-0.907617773,0.320878928,2.11888934
1,-1.17784895,-0.282223686,-0.117025042,-1.12733932,2.01174689,-0.444583753
2,0.238568603,-2.02931842,-0.219929495,0.861358352,1.29691593,1.1293982
3,-1.50566992,-2.34218106,0.68730765,0.475277838,1.41972816,1.86552288
3,-0.246361853,3.43354797,0.159572505,1.18400706,0.0689622617,1.63776919
2,1.75245299,0.858942387,0.95237329,-0.876786647,0.659006929,1.14159967
2,1.59621301,-0.900979764,-0.878350853,-0.774495491,1.03499834,1.07446417
1,-0.842422886,-0.392026994,0.48446269,-0.591767534,1.7076806,0.307360343
2,-1.36931102,-1.23720947,0.875058374,-0.115520871,1.19865999,1.0257543
3,-2.32373627,2.00530782,-0.983646033,-0.151130435,2.3716325,2.2735277
1,0.389551546,-0.754153059,-0.913212285,0.729069789,1.19426109,-0.273745377
2,0.82242924,-1.7269885,-0.766647494,0.874701029,1.21774428,1.1409587
1,0.791273809,0.744031411,0.903143724,-0.132858843,0.460474956,-0.279435224
2,1.53485154,-1.48280328,-0.91486809,-0.0850740634,1.1179054,1.32717584
1,-0.0570628548,0.925674862,0.344648378,0.910444385,0.10818829,0.130746176
1,0.842656245,-0.108560163,0.385047015,-0.997788625,0.636317669,0.113791518
1,-1.26481663,-0.273523152,0.330477084,-1.33581411,1.78638159,-0.0250594768
3,2.17522349,1.83787442,1.09876797,-0.107105268,0.549062901,2.23807698
3,-0.81198442,-2.48264453,0.798407164,0.915987944,1.13274873,1.89981239
2,1.73365341,-0.904141211,-0.776202067,-0.564216794,0.682489876,1.05107349
1,1.13292047,-0.52026816,-0.429496842,-0.91244864,0.506441702,-0.108971136
3,-2.45239137,-1.60157175,0.774929038,-0.954107512,1.65607946,1.96000682
3,1.42500724,-2.50783344,-0.917171298,0.557014254,1.25022488,2.1355932
1,0.283041087,-0.990015623,-0.212500218,0.659209978,1.30386185,0.0435325612
2,1.02310578,-1.40186094,-0.805546479,0.598269304,1.07585051,0.973095726
2,-1.53472898,-1.36035019,0.869825197,0.101847098,1.72749584,1.15189373
3,-1.66212854,-2.27258451,0.707097292,0.342021299,1.76920612,2.43846161
1,1.26066743,-0.344718261,-0.816829014,-0.777446877,0.788175318,0.166917409
3,1.83318586,-2.24743541,-1.00021528,-0.0289359654,0.913733805,2.50970202
3,-1.77702456,2.10509757,-0.731502373,0.632255562,1.88594747,1.89516485
2,-1.71168596,-0.842325171,0.903541838,-0.309011772,1.68470194,0.939164635
1,0.746877823,0.207949394,0.236914057,-0.594413974,0.78433017,0.0131310618
2,1.65319778,-1.32537498,-0.794495959,-0.063471739,0.892200095,1.25453561
2,1.59524668,0.373640381,0.602105752,-0.954135516,0.77325993,1.45343651
2,0.533409582,-1.78621063,-0.662861027,0.977311042,1.12848148,0.917402809
2,1.99810336,-0.52605867,-0.59080594,-0.884029765,0.853756633,1.16448919
3,1.07045764,3.006161,0.380081551,1.01562012,0.0392169834,2.46630629
3,1.07724746,-2.70733285,-0.974916966,0.688576174,1.27772738,2.34814232
1,-0.698819349,-0.208860308,1.10127891,-0.249837092,1.89827712,-0.271686983
3,2.87594007,0.331074523,0.279479075,-0.965654877,0.0989230402,2.56550827
3,-2.52478764,-1.40108893,1.22206632,-0.40156521,1.70948688,2.50074948
1,0.348079346,0.672522077,0.831174439,0.345081834,0.414682133,-0.218051356
1,-0.846765866,-0.530457882,0.644987727,-0.516958849,1.85190113,-0.0493317262
1,-0.0499716297,0.813921949,0.0510245631,1.27712173,-0.0514175753,0.0622245538
2,-1.72047958,-1.283739,0.965477899,-0.143341516,1.59992024,1.13182635
3,3.06540615,0.409691868,0.249615211,-1.0936638,0.60893735,2.41512735
3,-1.88836159,-2.64366839,0.969637423,0.346672933,1.62918453,2.2783036
3,-1.07167828,-2.52243491,0.996247785,0.616725031,1.70914195,2.57573703
3,1.56282602,-2.86477731,-1.13735607,0.704737578,1.26730549,2.0827836
1,-0.84727418,-0.819957054,0.978460549,0.215227467,1.8632144,-0.265560233
1,0.137862813,1.12272878,0.429237943,1.25635167,0.284959498,0.346425138
2,0.516127274,-2.07253172,-0.857605248,0.687453945,1.09909545,1.25733781
1,-0.888043247,0.532547237,-1.1080387,-0.722850325,2.46179091,0.361828377
2,1.71283059,-0.955742797,-0.944169576,-0.667703734,0.940949295,1.36460213
1,0.780310225,-0.900937117,-0.782441513,0.109448161,1.24000281,0.140736476
1,-0.0245087419,-0.543956065,0.00893841639,0.886276259,1.07542429,0.0218869876
2,-0.524541059,-1.99543351,0.848980921,1.22263166,1.71453675,1.05167552
1,0.549910088,0.498344911,0.90499304,0.425638728,0.227590539,-0.296275186
1,-1.16929278,0.179991388,-0.0202187526,-1.19724583,2.05097871,0.167778884
2,1.11696857,-1.30554104,-1.08389795,-0.311310064,0.827845683,1.24674252
3,2.03777239,-2.21660049,-1.04675144,-0.21313837,1.27267989,1.72901773
3,-1.54779182,-2.78996365,0.805748801,0.671614706,1.35233477,2.07427374
1,0.669673347,-0.438208689,-0.882369793,0.0674215909,0.723199801,-0.321563033
3,2.93832674,-1.05729009,-0.540944658,-0.77639879,0.392338466,2.2657511
2,0.161128878,-1.79601806,-0.246213422,0.691125982,1.29142085,1.10048029
3,2.41419823,1.69304099,1.07529441,-0.185862785,0.473739329,2.28915699
2,1.01656425,-1.96277554,-0.368425309,1.0083796,1.16244914,1.20544914
1,0.197255087,-1.16214297,-0.581947097,0.86688755,1.24526448,0.138507183
1,-1.11618522,-0.652438574,1.04901016,-0.291500607,1.74262028,0.152831511
1,-0.43476264,-0.991127533,0.384497108,0.515884689,1.46395681,0.232582112
1,0.902351158,-0.477710257,-1.27327054,-0.314566986,0.950072741,0.0208413221
2,0.979266726,-1.52784764,-1.12507287,0.316896144,0.987394453,0.666306652
2,-0.652320138,-1.8696448,0.127428814,0.808532915,1.25303737,1.05266755
3,2.11419467,1.9753804,1.09696385,-0.23038317,0.477758187,2.21433581
2,-1.86100214,1.18014308,-1.30280652,-0.554170795,1.98730105,1.2659215
3,0.328833463,2.92311404,0.0605227415,0.964288518,0.0898277234,2.15030893
1,0.667689832,-0.917074795,-0.663979707,0.379585757,0.75596861,-0.297157341
1,0.972074322,-0.303181814,-0.610431181,-0.787628159,1.04832188,-0.0426943572
3,2.30871263,1.9473682,1.3975464,0.320651969,0.416834835,2.11652935
3,1.47818011,2.79993285,0.760369555,0.870436807,0.0402510611,2.42046121
1,1.27461182,-0.412335308,-0.568061997,-0.747648328,0.913000659,-0.0421077628
1,-0.733280809,-1.04071657,1.07403019,0.297174334,1.48058494,-0.122114709
3,0.344497894,3.03619037,0.500786906,0.993209023,0.24117718,2.14315325
2,0.859876746,-1.99607295,-0.225360233,0.75466798,1.14602077,1.31523984
2,1.48093705,-1.19641357,-0.905307659,-0.325351973,0.516331614,1.06261054
3,-1.29724571,-2.60391387,1.19030509,0.417290781,1.3157307,2.41027357
3,0.71965315,-2.83229523,-0.496730656,0.911202881,1.10032182,2.05505024
3,2.59540838,-1.83185751,-0.950508544,-0.569233132,0.814696507,2.21972194
1,0.44419079,-0.980750621,-0.960443644,0.302384406,1.07247407,-0.288422858
1,-0.136738417,0.923920666,0.109417408,0.958976507,0.0905996802,-0.00835904617
3,-2.61774646,1.25857198,-1.13775199,-1.09222786,2.20281457,2.18099969
1,0.805896936,-0.459816839,-1.1809271,-0.21238246,0.879134181,0.0321215786
2,1.0249745,1.63628814,0.793537764,0.604089939,0.0895764069,1.14987209
1,0.942134938,-0.356438645,-0.817616279,-0.463782166,0.845436971,-0.0633387817
2,1.18138367,1.82562689,0.820553052,0.477967567,0.341905257,1.04330467
1,0.700968637,-0.833584106,-0.571181315,-0.0748256378,0.556602015,-0.0946992662
3,0.455757569,2.87298404,0.549054884,1.06085109,0.327510815,2.46310488
2,0.250745812,1.86011934,0.103577844,1.41665094,-0.0467770811,1.08920663
3,1.61358751,2.20637248,1.0075857,0.455745557,0.181049366,2.25608928
3,2.69779669,-1.53365374,-1.09328425,-0.427405552,0.902956635,2.22745583
1,1.00339922,-0.600180193,-0.843205654,-0.254408203,0.966874661,0.181460766
3,-1.78104885,-2.26115212,0.75289635,-0.0980851749,1.5612612,2.19994229
2,1.36481133,-1.72645532,-1.14269565,-0.479894425,1.0179347,1.12211616
2,2.03610752,-0.0699762336,-0.437594173,-0.780050938,0.758112178,0.940630861
3,-0.496978878,-2.89764024,0.192802208,0.938831847,0.942661215,2.22885243
1,-0.420762323,0.763263167,-1.09915849,0.106282366,2.57947617,-0.239787872
2,0.968985345,1.7618567,0.97901294,0.686598093,0.861261508,1.21782228
1,-1.10365258,-0.864879863,1.16139211,-0.115737458,1.40960829,0.188728489
2,0.235708745,-2.15790057,-0.140654466,0.893800692,1.35364643,0.907812159
3,1.03676794,-2.74176409,-0.749896327,0.665395166,0.808818097,2.05849311
1,0.857944633,-0.684377861,-1.11088093,-0.379374383,1.13236994,-0.0705303852
2,1.07434713,1.8305472,0.575548699,0.998260483,0.141066771,1.18041717
3,-2.79881246,1.39630447,-0.697942545,-1.0632758,2.5950499,2.35063341
3,-2.38920627,2.07805158,-1.12757548,0.341477807,2.13415151,2.11632779
1,0.898878592,0.467623997,0.709289482,-0.344117241,0.503323981,0.098662918
1,-0.916373912,-0.840706176,0.928500307,-0.707557732,1.86859456,-0.002527944
3,2.75938991,-1.12633819,-0.212584796,-0.689298276,1.0864806,1.97254788
2,-0.703227062,-1.80552634,0.809065253,0.846969995,1.34331573,1.43872872
1,-0.809670642,0.0780069914,-0.77675566,-0.370506015,2.49448922,-0.055089008
3,2.63783835,-0.413467235,-0.567687445,-0.818969786,1.18594769,2.2316508
1,-0.808590229,0.100890734,-0.233948604,-1.21328494,1.82286165,0.12299983
1,-0.999798526,0.403582857,-0.459262893,-1.00386112,1.99591908,-0.15640874
1,0.168724847,0.982234491,0.904725864,0.425609593,0.245842354,0.187383549
2,1.99866559,0.335855868,-0.248948384,-1.16211943,0.621599511,0.86810442
3,-2.6558618,1.85707479,-0.77583319,-0.266923313,2.0395062,2.23705544
3,-2.94741492,-0.0876292172,0.15504224,-0.913587705,1.76039658,1.88470538
2,-0.114528103,-2.05677961,-0.0581934945,1.08334851,1.09825209,1.19304596
1,-1.10029779,-0.0982796727,-0.215781634,-0.974512665,1.96391406,0.193215107
1,0.596460941,-1.02059958,-0.38000981,1.00414949,1.36768032,0.0498001693
3,-0.162916318,-2.8585537,-0.0572558544,0.984222562,1.40705377,1.97296071
1,0.918002305,0.187743145,0.351407801,-0.521602812,0.586240237,0.0417059111
3,1.20493875,-2.88278538,-0.638169445,0.437935367,1.1455308,2.39634971
1,0.604115994,-0.345151881,-0.910937282,-0.304985829,0.757590897,-0.175447369
1,0.794835856,0.412724554,0.599836977,-0.952282773,0.798917248,-0.320277024
2,-2.21807525,0.437227555,-0.535666469,-0.607866866,2.02568745,1.0817291
3,2.24898087,2.60288013,0.919673242,0.0250056776,0.13017029,2.07754674
1,1.20777121,0.355512959,0.641483722,-0.749566864,0.420663542,0.195188707
2,1.4157288,-1.59518888,-1.0871832,0.176839279,0.951595341,1.00447284
2,-1.8709438,-1.01902735,0.717988174,-0.398802716,1.94349526,1.3195148
3,2.2583207,-2.07191727,-0.961303255,-0.139225935,1.11552922,2.16248321
2,-1.73518032,0.798564212,-1.02400375,-0.67219647,1.82832985,0.970018075
1,0.71991398,-0.267965776,-1.02479262,-0.0672887502,1.13868751,-0.0129197983
1,1.01107122,0.721998358,0.746414518,-0.755510074,0.145177832,0.286379566
3,1.59921225,-2.64321236,-0.629701855,0.501352713,0.911397698,2.3337225
2,1.7859475,-0.844427652,-0.802370249,-0.871394664,0.893903359,1.51034284
2,0.774560033,-1.77638734,-1.2087374,0.209039369,1.39589487,0.9112051
1,0.989130307,-0.0815871077,-0.282450779,-1.32424208,0.787061023,0.197360342
1,-0.267541389,-0.843220914,0.880577325,1.29353134,1.34938309,0.136878595
3,-2.55771979,-0.222038006,0.364717312,-0.857769705,1.81802856,2.12902927
2,-1.32173072,-1.51334912,0.865147914,0.452056024,1.62058766,0.998317732
2,1.50346651,-1.22410016,-0.908768326,0.0588266337,0.799928657,1.00417901
1,0.755291071,0.711385535,0.805927334,-0.245277812,0.599639083,-0.15021581
1,0.810222135,0.246932344,0.775534812,-0.509221319,0.339532664,0.303619192
3,1.12415328,2.98022841,0.561319849,0.823935443,-0.0605953859,2.24819689
2,-1.7903098,-0.297520956,0.163296157,-0.658783237,1.88639661,1.00688997
2,-1.47535804,1.22165772,-0.804906668,-0.3457041,2.1657378,1.05669182
1,-1.20992195,0.597016066,-0.959846629,-0.180551296,2.13361944,-0.311740559
2,-1.73655522,-0.0552151377,-0.177671397,-1.15911808,1.93492413,1.32059694
2,-0.310820205,-2.27947194,0.398518442,0.871848886,1.49561373,1.1689644
1,-1.0765307,0.234198059,-0.393990361,-1.3734178,1.92190217,-0.0164561518
3,2.91363586,1.14069614,0.137090781,-0.812351973,0.529109325,2.12763572
3,0.469236557,2.69230974,0.0996108271,1.09813984,-0.183448236,2.41487476
2,-1.84707017,-0.469022121,0.407643803,-0.543283223,1.79915718,1.15608953
"""]
if __name__ == "__main__":
    main()
