"""PCA 得分图  /  PCA score plot   ·   pca
线性降维与分布
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pca.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   spectrum   ·   首列为类别编号 1–3，随后六列为合成特征。
  02  重叠类别   /   prism   ·   首列为类别编号 1–3，随后六列为合成特征。
  03  非线性环簇   /   ember   ·   首列为类别编号 1–3，随后六列为合成特征。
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
        "palette": "spectrum",
        "rows": 264,
        "cols": 7,
        "seed": 1546514593,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "prism",
        "rows": 324,
        "cols": 7,
        "seed": 1160028443,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "ember",
        "rows": 360,
        "cols": 7,
        "seed": 841191821,
    },
]
KEY = "pca"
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
1,-2.41333128,-0.699637179,2.78669725,0.383730688,0.670680114,-0.109475464
2,1.63482805,-0.798903314,-2.22757824,1.21691293,0.0192785309,1.05966878
3,0.240380187,1.8765795,1.45385293,-1.22855644,0.318498131,-0.238138138
2,1.39412684,-2.39031394,-2.08260632,2.34610271,-0.917637156,1.3519833
3,0.348687736,0.873802661,-1.03323063,-0.851511979,1.6812547,-1.9010635
3,-0.558753777,3.1036026,0.772566262,-1.15050563,1.6785492,-1.0527037
1,-2.47097685,0.790646783,2.45226637,1.09927636,2.00938368,1.26259759
2,2.3156902,-1.64455321,-0.873528827,-0.631481635,-0.438694775,0.683646656
2,1.63625171,-0.46376146,-2.98800298,1.00601303,-0.150392076,1.5859391
1,-2.21432293,-2.09986103,0.962013056,0.626878632,1.04429465,0.764115495
1,-2.45778434,-0.76535122,1.79314506,0.218807702,0.905468045,-0.583479957
3,0.323308263,1.42078119,0.761630894,-1.38990516,0.496140908,-0.401504357
1,-2.57603363,-0.669368864,1.56374574,-0.111694014,0.607943072,-0.470417064
1,-2.10225725,-0.749139553,-0.00743255255,0.142584314,0.799826704,0.038972604
1,-1.21384121,-0.741226325,3.19703818,0.658452413,2.17846645,0.614980409
3,-0.388346906,1.58870478,0.697458742,0.069598435,1.02808691,-0.56274803
2,1.12186366,-1.78185108,-1.96170736,-0.836145427,-0.369921765,2.23020623
3,0.337411003,1.90909751,0.108620255,-1.03102403,1.10581383,-1.24287851
1,-1.07847052,-0.757900289,1.67418162,-1.48854005,0.94057646,-0.620293916
1,-2.62343756,-2.20364874,0.520791398,-1.10182767,0.893554976,-0.128609941
3,0.554199612,3.10971793,0.841415365,-0.625226444,0.544837492,-1.9263355
1,-1.98812543,-0.799846441,2.05806841,0.647550224,1.0894917,-0.3025029
1,-1.52878858,-0.235568273,1.35606875,0.652143686,0.00439914766,0.24017298
3,0.450740083,1.76521927,-0.131727092,-0.99845058,0.955122356,-1.36227262
1,-1.98119111,-1.12599591,3.1914856,-0.247798444,-0.76801474,-0.570659448
1,-2.4766324,-0.790337497,2.97628067,0.661345135,1.06778343,0.810493141
2,1.92642745,-1.68065009,-1.39798698,0.687482022,-1.39435798,1.02563301
2,1.09661409,-1.38139601,-1.20568586,1.20348544,-0.374565863,0.21276018
2,1.78113003,-1.12509411,-1.1708462,1.3562962,0.885684249,2.30974883
3,0.315505953,0.931167841,-0.153767475,-1.5272236,0.798534036,-1.44752969
2,1.18333584,-0.627571106,-2.62778196,0.868127845,0.569841473,2.29945452
2,2.63190242,-1.37647449,-1.95303166,1.2527731,0.70318241,2.16707494
1,-1.44077157,-1.14555489,1.50997574,-0.226267615,1.38365043,0.74584055
1,-3.6959642,0.277232593,1.65744409,-0.55325622,1.13416503,-0.578229876
3,1.04920886,1.86112731,-0.561006548,-3.12461404,1.4068947,-1.30640135
1,-1.83056265,0.0445503791,1.25220453,0.102388044,0.950428007,-0.521754247
3,0.0470284733,1.9880441,0.389010104,-0.899189117,1.17900479,-1.53082359
3,0.278369555,3.46533471,1.82249271,-0.920260639,-0.244688261,-1.76072793
1,-2.60464685,-0.55097416,1.98261001,-0.331908974,-0.132665072,-0.175548383
1,-2.06499649,-1.43488372,1.97550453,-0.939096778,2.00606392,0.59441778
2,1.73195347,-1.34943502,-1.71473358,1.47144219,-0.517159608,1.25857306
1,-0.85425365,-0.546415858,3.85514595,-0.353711468,1.18334705,0.486808993
3,-0.293255501,2.00053696,-0.0891024105,-0.551646048,0.918945557,-1.26072351
2,1.9417558,-2.74884825,-2.23290242,1.587522,-0.367738902,2.22498083
3,0.418620243,0.56813914,3.24254736,-0.27152808,0.937216044,0.570070916
1,-0.430774827,-0.358834896,1.90679049,-0.63448518,2.12408522,-0.586121701
3,0.276293372,1.99275024,-0.177537679,-0.797520282,0.201238525,-0.640882391
3,-0.406922262,1.96810891,0.362066632,-0.38212046,0.799773696,-1.22710615
1,-2.25108212,-0.4379393,2.0882803,-1.22938486,1.29200689,0.388785218
3,0.0310661965,0.898007423,0.49359818,0.300409024,1.60648097,-0.672148797
2,3.92874906,-1.93728506,-1.15984923,0.804750564,0.892390153,0.346508115
3,-0.509633246,1.70078062,0.0489515791,-1.00467309,1.4379367,-0.175460853
1,-1.03223497,-0.504887935,2.49536594,-0.299523882,0.674580837,-0.31869945
1,-2.40733701,-1.285171,0.602950582,-0.561714862,0.993975582,0.37202355
2,0.934303655,-2.34004013,-1.51649289,1.56418114,-0.832701558,1.57918704
3,0.80914113,1.30877183,0.00383659108,-0.889083162,1.71462491,-0.249606397
2,2.94795536,-0.37173306,-2.31342943,1.05761374,0.11875512,0.846015391
3,0.356833941,2.51031495,1.92937548,-0.818355536,-1.51788684,-0.712195617
2,1.90057258,-0.0552915726,-0.459513405,1.59424912,0.988027011,1.18552278
3,-1.43006882,1.38433129,0.675837658,-1.61197357,1.17687167,-0.683196359
3,0.412631728,2.39161625,1.19471298,-2.22285692,-0.439140376,-0.106514595
2,2.53093384,-0.155412437,-2.3710315,0.363849164,-1.12089523,0.454050665
2,1.08915314,-0.253624845,-3.4781248,-0.0227931956,1.69656515,1.04723468
2,1.80593263,0.0085529871,-1.74338209,1.90162451,0.24953944,1.13009955
3,-0.342116042,2.3278353,-0.331607799,-0.442338781,0.192458937,-1.28219324
2,0.230970498,-1.74037932,-0.269573217,-0.571988456,-0.38707101,1.88227045
2,3.26856618,-0.312748028,-2.00177111,1.19584162,0.611247002,-0.642266423
1,-1.68226773,-0.155840434,1.80198814,1.77825139,1.51305295,-2.13946454
3,-1.26287857,1.9832163,-2.2120377,-0.265128266,0.0590559385,-1.4231484
3,-0.112271271,2.56699768,-0.700465279,0.495435458,0.90947466,-0.573173481
3,0.00335818351,1.8035878,1.29532354,-0.985073951,1.24897481,-2.2803867
1,-1.04544951,-0.658612126,2.73534934,0.29804698,1.17333615,-1.2061995
2,2.42080341,-0.338380739,-2.05933592,0.717346854,-0.579471709,0.583928614
2,1.47510208,-0.222943787,-2.48146322,1.11842638,-0.847175821,0.961684017
1,-2.74933646,-0.668303696,2.38315511,-0.26264711,1.17516786,-0.66903338
1,-2.06687272,-1.37163313,1.71608192,0.247963628,0.029462265,0.935836718
1,-1.59440353,0.455496295,0.858166667,-0.574335306,1.77572057,-0.919490108
1,-1.93580334,-2.07977177,1.62118409,-0.11552329,1.76963597,-0.157690635
3,1.61811467,1.52597588,-0.389437451,-1.01877714,1.20408555,0.986146921
3,-0.102756789,1.59544453,0.409312281,-0.315721085,-0.1613265,-1.36629385
2,2.60271431,0.0490111684,-2.31242148,0.908079426,0.503302272,0.1129832
2,1.99232441,-1.47926135,-1.66003737,0.452513483,-0.606202438,1.45191377
2,2.64445569,-1.83611974,-1.34791013,0.866968592,0.257671949,0.326470964
1,-0.971866901,-0.907184122,1.69963423,1.00834845,0.20753204,1.79152353
3,-0.460519015,1.10657716,1.78162751,-1.40359447,0.114396032,-1.12150144
2,3.28605676,-0.172620305,-2.3402687,2.34674338,-0.506708052,-0.382510715
1,-1.36844988,-0.66476308,2.03928816,0.587413615,1.54413925,0.982271547
1,-1.45118549,-1.39450437,2.58318141,-1.03928585,0.398199006,0.526866173
3,-0.219095995,0.573344133,-0.33973099,-1.13056685,2.19195621,-0.497186947
1,-2.32538295,-0.0872147713,0.640681718,-0.0862495984,1.41687761,-0.107505298
3,1.23347256,1.84344241,0.820326864,-1.02504621,2.13041683,-0.349904179
3,-0.134475123,1.29105661,0.394869412,0.248334835,1.02421589,-1.33756202
2,1.93608311,-0.197328087,-3.09396133,0.678833376,0.243929722,0.744122172
3,0.202267372,2.62907219,-0.332219596,-0.375592244,0.592060375,-1.0120913
1,-2.06290307,-1.2556007,2.41681818,0.305790121,1.47396665,-0.980771658
2,1.29760918,-0.928582517,-3.32738127,2.18280741,-0.461883973,-0.315904837
1,-3.11534771,-1.15583817,3.54936127,-1.41199926,1.29934764,0.0761795234
2,1.42955003,-1.60908185,-0.143424776,1.76278214,-0.105460355,1.2805786
1,-1.95537187,-0.5339333,2.57164131,0.258530935,0.218308544,0.496570515
2,2.22472457,-0.728571833,-1.08393349,-0.1807152,-0.817615145,0.598503773
1,-2.39001167,-2.08249621,1.67238916,0.744306745,1.43584991,0.676420603
2,2.23942709,-1.37703099,-2.9580179,1.99566523,-0.241076849,0.0140469636
2,0.921894538,-1.47470988,-2.9472521,0.985740493,0.392413,0.436550516
1,-2.61662718,-0.325446292,2.87467686,-1.19057094,1.92147111,0.157708898
2,1.8668539,-2.34318032,-2.59942041,1.56523546,-1.11490404,1.55312416
1,-1.10735854,-0.358443286,2.57734402,0.0376160615,0.783058316,-0.496718782
2,0.493404362,-1.7173894,-1.60785666,0.7330499,0.113348584,1.92699524
3,-0.0194184852,1.88881005,-0.268420678,-2.11497238,1.23424034,-0.877844753
2,0.0895259118,-0.703402097,-1.32799033,2.25384071,0.767491784,0.150201072
2,1.97241937,-1.9839676,-1.77100427,0.764832348,1.99154979,-0.101249578
2,1.27783683,-1.7776207,-1.93075641,0.869192454,0.333845363,0.0804193894
3,0.515668134,1.33662389,1.08136848,-2.91556165,1.7393515,-1.74293156
3,-0.747246296,1.99868855,1.30872129,-0.894042508,-0.0290841148,-0.572747258
3,0.0790571451,2.77200032,-0.31280401,-2.05920124,0.462697595,-1.11655798
2,3.16172956,-0.516999266,-2.76483968,0.511798861,-0.283005019,0.828207814
1,-0.828427788,-1.08094337,1.22954277,-0.459911029,-0.212269374,-0.305258948
3,-0.896900243,3.57868111,-0.199189779,-1.73698925,0.979610987,-1.42012582
1,-1.00519268,0.0449148019,2.53674387,-0.429235144,-0.462077931,-0.281363475
1,-1.91918291,-1.3261467,2.91105579,0.0836483089,-0.525098029,0.58849904
1,-1.46556512,-1.36935235,2.58169207,-0.151214495,1.85958954,1.16208392
2,2.83650267,0.255537404,-1.98456332,0.450106852,0.661455617,1.77591997
2,0.990150462,-0.285999162,-2.07470755,1.09137093,-0.721165843,0.953429979
3,-0.655084743,2.38290038,0.768392011,-0.316365928,0.65105396,-0.616917857
2,2.16775529,-1.62145062,-1.4585817,1.12640534,0.121534326,1.06838508
3,-0.315326641,2.24807299,-0.585621483,-0.854412061,0.264416483,-2.21025596
3,-1.03375755,1.61112898,-0.330183405,-0.373062476,-0.8253836,-0.0654753801
2,2.43451533,-0.920728645,-2.06229146,1.31018689,-0.959181175,-0.359350205
1,-0.550041583,-0.944613353,2.61318498,0.790072835,1.07834279,0.0219469408
2,2.20288701,-0.9461391,-1.38218231,1.29004756,0.604425936,1.17438576
3,-0.873005527,1.59415078,1.44627838,-0.59627211,1.855306,-0.578399827
1,-1.67028378,-0.288455836,0.960047278,-0.688847491,0.325825646,-0.383519529
3,0.21716927,2.74788396,-0.195543694,-1.49759464,-0.96637571,-0.331985773
1,-3.22646608,-0.623661982,3.39211733,0.671552146,-0.17533749,-0.886345431
3,-0.998813452,2.39344753,0.0456906388,-1.28451146,0.72097742,-0.321375235
1,-0.93203796,-0.921318708,2.27952726,0.0228385206,1.0552717,-0.278336173
1,-2.2338466,-0.220730101,1.09474314,1.32286082,1.30656981,-0.667231063
1,-1.70590799,-0.439770353,2.1224468,-0.708956117,2.16616527,-0.168425805
2,3.20970661,-0.228849246,-2.1959086,1.9801806,-0.181054367,1.30567649
3,0.562224979,1.92230165,0.883317357,0.454140831,1.48490998,-0.894016967
1,-1.86460966,-0.592790753,1.81636278,0.648168141,-0.21974166,-0.273118699
3,0.504263076,2.2337487,0.148330327,0.162562854,0.240162509,-1.60986014
3,-0.372039793,3.23015015,0.0143306151,-2.02676388,0.871829269,-1.08609407
1,-3.03421204,-1.6683664,1.57629296,0.116403516,0.948948184,-0.849022217
3,0.476912311,1.98702872,-0.525842325,0.829377566,0.891218164,-1.53080133
2,3.84789549,-2.52954456,-2.46121748,1.64630002,-0.0226363306,0.899910675
1,-2.00765969,-0.00112579521,0.528582989,0.302139043,1.34936481,-0.154046048
3,0.734010242,1.94380037,-1.03176711,-1.47776967,0.0473980414,-0.757131529
2,2.15430946,0.0841071349,-1.18192257,1.53284264,-0.14362016,0.69213734
1,-2.59809659,-0.83378034,2.205733,-0.484248078,1.40230576,1.52859577
1,-1.32241242,-1.46015511,3.95050344,0.439082347,0.32824018,-1.71357747
3,0.567670985,1.66463386,1.31265181,-0.212242764,-0.0375760623,-2.03813563
2,2.1531628,-1.97491787,-2.61609044,0.324270998,-0.893489678,0.642471047
3,1.64573918,2.83499528,-0.19509339,-0.493532733,1.02920694,-1.42299276
2,2.22876375,-0.491980379,-2.44238437,1.94524155,-0.303921597,1.69051949
2,2.23335594,-1.52263202,-2.46864121,0.181827584,0.402054341,1.17638881
1,-2.16804896,-1.23564877,2.4743958,-0.28457268,0.859074326,0.165907749
1,-2.26879367,-1.82543074,1.49939288,0.716764957,-0.765174955,0.263549409
3,0.320532882,0.848105007,-0.852493177,-2.29497143,0.309078696,-2.02409923
3,-0.0984802761,2.47021167,0.360622969,-1.15217641,1.65472338,-0.647845003
1,-2.08732159,0.0944554244,2.70806413,-0.0295368465,1.15240448,-1.10250063
3,0.605585441,1.36753607,-0.407021225,-2.11489119,2.26553277,-1.10919963
1,-2.23164775,-0.133339135,0.364204072,-0.399801875,0.158755611,0.218171504
1,-2.65874638,-1.86987032,2.47758904,-0.425455437,2.17365725,0.315453757
3,-0.418721764,1.96587601,-0.208075122,-0.949623994,0.917291776,-0.525250434
3,1.33354294,2.81596223,-1.3135152,-1.46759213,0.426274843,-1.74292537
2,2.5034292,-0.973463956,-3.11503576,0.840366972,-0.665182242,0.0449381919
3,-0.558369197,1.85336394,0.486371996,-1.98563264,-0.0748226586,-0.51011754
1,-1.41750724,-2.0308972,1.9652727,0.305265405,1.3829558,0.323602915
2,0.971508974,-1.86252942,-2.90676006,1.41887698,-0.513670061,2.70669587
3,0.582015444,2.74822521,-0.783967261,-0.548820961,0.48080695,-0.521820176
2,2.10169784,-1.75439671,-1.66551532,1.70828016,0.53265605,1.23864993
2,0.374493621,-0.324372011,-1.17971541,0.642631416,0.604387493,1.10467165
3,1.23124534,2.55809439,0.0648905767,-0.850835944,0.71847577,-0.508638086
3,0.223562184,1.60302368,0.603770956,-0.864415094,0.645957529,-1.21635014
1,-2.88788257,-0.809452536,1.20797347,0.651014774,1.51259286,-0.82493337
2,2.67652524,-1.2965104,-3.99643488,2.05072347,0.158086038,-1.02285013
2,2.0789007,0.150762578,-0.949203974,-0.365856094,-0.225080483,1.89594585
2,2.13888075,-1.21948769,-1.84598995,2.62843292,-0.773043204,0.660927932
2,0.316663811,-0.549860932,-2.43257554,0.730625409,1.22322234,1.15997961
3,0.728009354,2.17580443,-0.893158525,-1.61337399,0.923446087,-0.657146423
2,3.11138337,-1.26033804,-0.927058915,-0.010802329,-0.273756462,0.580927672
2,2.7878882,-1.26754076,-2.69758702,1.39690948,0.1270649,0.376660092
1,-0.352867882,-1.2087597,0.710068921,0.538927454,0.034770048,1.36188854
2,2.4869481,-0.429187971,-1.72062786,1.56494295,1.36084898,1.70084702
2,0.717410108,-1.0440747,-0.462022815,1.27855447,-0.364824434,1.814686
1,-3.26409481,-1.1567927,1.71075375,1.23459373,1.7103819,-1.04477741
1,-2.95953818,0.043784545,2.79783263,-0.149239089,0.514515993,0.636165499
2,1.63596043,-3.08086539,-2.70263827,1.42989941,0.129325692,0.0663880378
2,1.93604134,-2.18713879,-2.38141604,1.00483898,0.218095038,0.485144485
1,-1.57214009,-0.625952554,1.48749055,-0.364646319,0.865886522,-0.391795568
3,-0.47015183,3.15746285,-0.029556388,-1.959549,3.33944911,-0.516947471
2,3.21184333,-1.3464019,-2.61845486,0.470852378,0.712013485,1.48670811
2,2.51674173,-0.817413512,-1.80984797,0.866302848,0.403957771,1.31989672
3,-1.11525272,1.99599139,0.961877261,-0.544465876,1.29449552,-0.117793515
3,0.823957982,1.98541213,-0.520988081,-0.73373738,1.02470299,-1.47518714
2,2.09113549,0.226753809,-1.04061492,0.469818766,-0.926254482,0.239643434
3,0.261797084,2.24891562,-0.944865998,-0.730031997,0.120725738,-1.0236632
1,-2.78573133,-1.64507815,1.20649129,0.213200656,1.98410732,0.593845434
2,2.76907208,0.181487706,-3.10394025,2.12851912,0.341561809,0.437344029
3,-0.341971615,2.20858367,0.804100296,-1.11395626,2.53451164,-0.822621258
1,-1.82119163,-0.75924607,1.31516816,0.416968254,0.917619479,0.982163311
3,0.109632014,2.48222738,-1.82597216,-1.20177959,1.75159017,-1.50168008
1,-2.26232493,-0.473446941,2.2066198,-0.831611825,1.10968827,-0.0159600257
1,-2.90691473,-2.35236426,2.04431514,0.460874446,2.33578149,0.640097452
3,-0.888764148,1.48825951,-0.148264005,-1.13806996,2.13405932,-0.91552141
3,-1.48783112,1.34737105,-0.761710663,-0.738597501,0.191739009,-1.51362535
3,-0.451920193,2.66769521,-0.982414034,-0.823271075,1.99132407,-1.73653808
2,2.32244503,-0.964582017,-2.48252888,1.76248397,-0.630551988,1.99276677
3,-0.337180718,2.1241166,-0.0923048824,-0.830752934,-0.819962764,-1.19041487
3,-0.67644357,2.06453476,-0.00490624191,-1.03012978,0.874264879,-0.524762182
1,-1.31989272,0.0301959927,2.55445272,0.86813571,-1.22424962,0.337781696
3,-0.495232402,1.96044733,0.110179259,-1.35260843,1.182761,-1.0613855
3,-0.290115928,3.54152141,-1.26542005,-1.24037388,0.828626137,-0.762128518
3,0.10246507,1.86770059,0.679894427,0.0483603632,1.5592482,0.0450930417
2,1.74211141,-0.630992873,-1.58291872,1.02142386,0.136284655,2.52793156
2,0.42932488,-0.16411931,-2.69695604,1.32167095,1.39877109,0.729792075
1,-2.82802622,-0.524465938,1.55606839,-1.14369536,1.73339092,0.288424316
2,1.38991364,-1.13360203,-2.92579318,0.972566813,-0.433203536,1.69008001
3,0.468131906,1.97352214,0.103258259,-1.59081375,0.0595098691,-0.645527968
3,0.192482641,1.70631714,0.976146019,-1.25413936,0.897728899,-1.36699808
1,-0.95989399,-1.33614693,2.00327262,-0.919922496,1.71505552,1.10398215
2,1.84626799,-1.23702149,-2.51257732,0.596093067,-0.66834106,-0.327010829
2,1.91504043,-1.55819186,-0.590792568,0.885890384,0.373047644,2.04296993
3,0.941971572,1.97348828,0.76965842,0.0374430235,0.931882672,0.181583007
2,1.08966313,1.54510624,-0.927482243,-0.47587603,0.347382754,1.48204024
2,2.48928252,-1.98451797,-1.81692196,0.589229113,-0.278208186,1.92421114
3,-0.673577334,2.44005604,-0.278935504,-1.79707189,0.900127141,-1.71040466
3,-0.281092199,2.42359508,-0.5181513,-0.681053811,1.16844654,-0.849328598
2,1.51307149,-0.675037531,-1.6699447,0.279475722,-0.283215454,-0.206250064
1,-2.2957833,-1.88199719,2.49812486,0.821793137,0.852690377,-0.731519058
1,-2.13488791,-3.12382559,1.39605131,-0.013082209,1.44775034,-0.47996381
3,-0.185448815,0.658327263,-1.17901614,-0.295289376,1.07537954,-2.01571543
2,1.78631294,-1.82996816,-2.70255366,0.200876944,-0.717140936,0.996405994
2,2.57723711,-1.51172127,-3.04780414,2.72880746,0.107940121,-0.153448275
3,-0.0175822848,2.7457468,0.257807078,-1.61636029,1.93788587,-1.32173798
1,-2.3292849,-0.030255904,2.43015761,-0.903081624,-0.710163835,0.348894095
1,-1.96244328,-1.66457429,1.02679364,-0.802679306,-0.69598733,1.28603718
1,-2.13956852,-1.92262648,1.91011082,-0.749282705,1.30126386,0.433956164
1,-2.78879259,-1.2318806,2.08273878,0.00987103392,0.725430196,-0.748754999
3,1.65194279,0.740491884,-0.137536522,-0.196742407,0.975897281,-1.09723305
1,-0.955963679,-0.302993985,2.84908472,0.377022018,1.747855,-0.342386197
1,-1.62493347,-1.15730298,1.58649355,0.426183907,0.352111953,1.10678211
1,-1.73484239,-1.36276753,1.88104,-0.965879502,1.05509862,-0.346250502
2,2.3073148,-0.647479229,-1.51649019,1.72407442,0.325904372,0.931591598
1,-2.31249949,0.0923475305,0.777353517,-0.825345474,1.20111655,-0.730326732
2,1.47979026,0.827377838,-2.09760423,1.00683664,-0.248318264,0.818208672
1,-2.51518686,-0.432190478,1.50227497,-0.447504469,0.181318951,0.303507889
1,-1.75330744,-0.936168914,3.67549534,0.538679632,1.29147291,-0.143345052
3,-1.31671378,3.48323088,0.734694058,0.207537066,1.87707609,-0.952372731
2,1.97834074,-0.159990629,-2.27514831,2.10974296,-0.870332365,0.533975179
3,-0.577320416,0.846876854,0.664858126,-1.54938269,0.513755082,-1.69887927
2,2.07652876,-0.354997578,-1.61311906,1.20609574,0.254448713,1.51772112
1,-2.20080639,-0.595865594,2.39253077,1.24436687,0.213347642,-0.168396051
3,-0.298169243,1.50960128,0.00776324868,-1.9526053,2.50366243,-0.552271903
3,-0.0446578667,2.87599368,-0.524989839,-1.47919622,1.47055307,-2.46187457
3,-0.835122172,1.04243897,0.609300099,-1.28454975,1.33213241,0.483227835
2,1.99926342,-1.3482558,-2.81101213,0.967945718,1.33037814,1.23201869
1,-2.58928108,-1.45322959,1.86463083,1.52471664,0.598097849,-1.17342174
2,1.13283936,-1.22805515,-2.00615888,1.16087701,-0.628496128,0.619133632
1,-2.37126825,1.1076544,0.545858447,0.0404706907,1.07767055,0.141139436
2,3.13336996,-1.37735693,-0.53245412,1.62715481,-0.0090907316,0.180967252
2,2.01752099,-1.25028428,-2.63847986,1.75687651,0.418640369,1.01794675
2,1.22568614,-1.0083039,-1.7943536,1.4250833,-0.197431438,0.90681691
1,-1.85537185,-1.24266097,1.78114672,-0.355388512,0.0495240988,1.04457382
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
1,-1.86922039,1.03581038,1.4934095,-1.70630354,1.15066773,0.291298677
2,0.955787145,1.35970122,-1.27409745,0.825002737,-2.66117647,-0.220721152
1,-2.2584744,0.703299406,-0.321742886,-0.520851626,0.351372085,0.912805945
1,-1.9685639,0.337435537,0.00382664625,-0.451111818,0.198945661,2.83942468
3,1.42644243,2.59646874,-1.49455208,-0.0376394265,1.51678207,-1.25879253
1,-1.67951968,-2.34545815,2.55013197,0.299444602,-0.0288393503,1.03216275
3,1.8680967,0.076295707,0.81847125,0.224334298,1.2170011,0.611677183
1,-1.45912085,-0.91419313,2.72831162,0.00533870732,1.64005535,0.455144236
1,-2.79650827,1.30398448,1.84459685,0.305769775,0.92749145,-0.22689683
2,0.634960956,-0.845988968,-1.70979788,0.604725536,0.463158872,-1.47222472
1,-1.43038782,-1.72032081,1.65649905,0.471730581,0.272210949,-0.180840945
1,0.651419461,-1.47965095,1.97832809,0.723587863,0.283058341,-0.0481612319
1,0.0932352396,-1.90618185,-0.585010232,-0.113682319,1.45166834,2.03777927
3,-0.441378347,1.30159718,0.734744232,-0.572670145,-0.0307124344,-1.48993601
3,-0.423489729,1.86268467,0.567782485,-0.508684653,0.0546865835,-0.698921166
3,-0.909905764,-0.145767329,-0.413348279,-0.580619216,1.62827687,-1.91057301
1,-1.07021335,1.81197642,0.843775049,0.995451819,1.69912856,-0.150884873
2,1.81179193,-0.793865603,-1.76268428,0.411366336,1.204354,0.194033261
2,0.418930885,-1.60693495,-3.26619767,0.707562873,-1.71899058,1.28931706
2,2.08595217,-1.68478144,-1.45170375,1.26901684,-0.298675473,-0.836447474
2,0.921796048,-0.548889795,0.841266081,0.468452054,1.06512768,1.55723848
3,-0.98130016,1.53350158,0.5174978,-0.407139015,2.43983374,-2.15739654
1,-0.649450875,1.10033253,-1.21774552,-0.195160293,0.403632559,0.167458674
1,-3.82363673,-1.09154658,-0.0274070826,0.0395125734,2.15768638,-1.15994747
3,0.481906097,-0.752306575,-2.04889335,-1.35275693,0.489292939,0.0305637431
3,-1.17908661,-0.450132835,-0.485375219,-1.21643212,1.15776769,-0.467750512
1,-0.625657337,0.135775103,1.92801617,-0.169483786,-0.0494887134,-1.93947131
3,0.088892343,2.07591286,-0.798495193,-0.309291112,-0.281112549,0.0502676892
2,1.1899438,-1.88807573,0.0752959502,0.974179995,-0.0435981182,1.66219978
3,-0.302111844,2.54700052,0.411541136,-0.723896196,0.44808823,-0.0742089257
3,0.705132503,2.06765445,-0.28669589,-0.0641668745,1.54011619,-2.33958843
3,0.62279239,0.00712119198,0.39462444,-0.980956876,0.165456885,-1.17944182
3,-1.9559858,-0.234906,-1.36805809,-0.405600543,0.0607232838,-0.20246267
3,-0.0870988292,2.72608159,-0.387034944,-0.0061094051,-0.619916253,-1.06443876
1,-1.38373502,-1.89110607,1.60989471,-0.889805842,0.0150028958,0.927895963
3,0.46865364,1.30432533,-1.51428042,-4.12780348e-05,0.54584223,-1.11992089
1,-0.421238486,-0.0491367429,1.63506141,-0.434888882,0.298839614,1.04993916
3,0.925940368,-1.56184313,-0.269898176,-0.0351158541,0.640520644,-0.111880628
2,0.898474312,0.45522147,-2.21790131,0.618772755,0.312265673,1.37750733
1,0.957032253,0.220342372,0.250347741,-0.428352775,1.45864785,1.31943061
3,-0.520435503,-1.41533844,-0.480303226,-0.53552065,0.598915513,-1.36674714
3,-0.894451055,3.44582251,-0.304918342,-0.204668317,0.0483662182,-0.837737488
2,0.794075122,-0.195011584,-1.91533563,0.894812095,-0.673942338,-1.41042624
2,1.03918844,1.86041129,-1.86516244,1.04553063,0.0197029836,-1.0632881
2,0.240376264,-1.32490364,-2.81915032,0.92557244,0.217200776,1.33007508
1,-2.33426383,1.30948086,3.49659348,0.510970696,1.3903276,2.03991152
2,0.482373225,-0.249897889,-0.209657775,0.440992097,-0.393120508,-0.420005074
1,0.145181488,-2.26649835,0.281217762,0.305310009,-1.28295609,1.50621049
3,-1.35929091,1.17421579,-0.129505059,-0.457370123,-0.0244486414,-1.37192645
2,1.5126716,-0.682504747,-0.429783004,1.19789627,0.845340564,-0.699914919
3,0.501919465,-0.899695131,-1.7452378,-0.995522011,-0.474529786,0.183267846
2,3.05966162,-1.51796923,-1.44329234,0.793779664,0.627359278,-0.942566284
3,0.440836759,1.1519219,-1.80717855,-0.13533142,-0.176717441,-0.543874206
1,-0.84516327,-1.67474606,0.42552715,-0.874194257,0.808368964,-0.0936905618
3,0.29820222,3.08724937,0.957035365,-0.0905305507,1.63999526,-0.105871923
2,2.26561262,-2.0799553,0.049845163,0.429630163,-0.11764997,-0.25779849
2,1.18748272,-1.27247557,-2.32682244,0.564480007,-0.511545368,1.08793313
3,0.0596486994,3.71119377,0.3212314,-0.0949806196,0.0211907725,-1.67450816
1,-2.35558875,-2.71796407,1.83766197,-0.657773847,1.21461868,-0.708545113
3,-1.44365348,0.626801451,-0.699426072,-0.976322117,0.361789405,-0.966123855
3,-1.6228203,0.0632836268,-0.408910681,-0.44280152,0.0133141557,1.34720651
2,2.82137022,-0.88431788,-1.42615974,1.35823462,-0.0749384675,-0.295630368
2,-0.801420382,-0.0875617935,-2.44199186,0.334090471,1.30503928,2.02975978
1,0.0384358152,0.846750631,2.56851797,1.18313171,-1.13573858,-1.19420635
3,0.780135479,4.21321556,-1.00764476,0.627289149,0.140779969,-2.17426195
1,0.122169789,0.230629108,2.33712125,-0.533958569,1.48831193,0.799421818
2,0.799496112,0.728177973,-2.2731283,-0.0719198519,-0.604433474,2.07503554
3,-0.186840339,3.82595076,1.8441428,-0.434614878,1.42139924,-0.23722585
1,-0.875640579,-2.33700825,0.918260425,0.375902108,1.47254124,-0.154522971
1,-0.900506192,1.51017273,3.6717812,0.253251111,0.302769154,0.199853067
2,1.7803306,-2.81079595,0.927338098,0.998593309,1.76857287,0.206830975
2,-0.0161104586,-1.93756261,-1.76981208,0.985528045,1.22346563,-0.0915008134
1,-1.1623989,-1.07679958,-1.91317958,-0.483551246,-0.00707532554,-0.557635795
2,0.204267599,-1.4245672,-2.11738201,1.40572332,1.38414527,0.356699891
2,-0.00893710352,-2.45726136,0.0739613435,1.1360657,0.283674134,0.291950951
1,-0.568414877,-0.999704174,-0.923438209,0.334953099,-0.204644498,-1.0391531
3,-1.46536661,0.41252732,-1.1309753,0.441999123,1.35591201,-1.31995414
3,-0.832439399,0.576085621,0.853460157,-0.363060873,-0.748007445,-0.0116515334
3,-0.0404730944,0.636625771,0.298108288,-1.65622286,0.198121757,-0.324582017
2,2.2307079,-2.4719465,-1.42265015,0.59904514,-0.748288614,-0.578492225
1,-1.72762924,-0.339462128,-1.62004425,-0.124452856,-0.875053749,-1.74752085
3,0.260632652,3.29926218,1.80680729,-0.873794915,0.599861226,-0.17977177
3,0.681897718,-0.605393768,-0.776109314,-0.34908816,1.34089033,0.51580371
3,-0.50448749,1.9910046,3.00202385,-0.373904944,1.70662622,-0.352177422
2,0.275670828,-1.61526807,-1.35678281,0.464297127,-1.00742022,2.72838637
1,-0.0142614991,0.101502616,2.0670976,-0.62914851,1.23738436,1.10375676
3,-0.681524589,3.69343792,-1.03892188,-0.9101591,1.12668458,-1.29216309
1,-1.44679613,-2.06888841,-1.24665907,-0.891389841,1.63529047,-0.761011978
2,1.88690044,-1.2851591,-0.213823009,-0.105590077,0.0948678897,-1.09909421
1,-0.560747741,1.47960112,-1.46985966,0.289980514,0.682781045,0.681360062
3,0.126479102,0.78967612,-0.570160309,-1.05053569,0.52585434,1.63319558
1,-0.0795663276,-0.229074793,1.91517337,-0.112682733,0.667505971,0.474666427
2,2.08816834,-1.72447997,0.0842325472,0.27383691,0.529281741,-1.23393852
2,2.28063441,-1.63988985,0.880819203,0.15885874,1.67409087,-0.224722267
3,-1.31693583,1.72953776,0.529690531,-0.283330644,0.0345240184,-2.06326669
1,-1.41793126,0.187379677,-2.79456481,1.09512199,0.506352997,-1.31326351
3,1.13930326,3.19716058,-1.36102392,-1.17614926,0.251467206,-1.40061716
3,-0.133575103,0.509658953,0.766007559,-0.718869731,0.0987896123,-1.44271562
3,1.2390602,1.75341651,1.24114929,-0.611982512,-0.266845682,-0.394156337
3,-0.285988907,0.0202188456,0.354253712,-0.0908189226,0.89706701,-0.28807634
3,-0.0335677484,1.41567946,-1.65455705,-0.540272945,0.551758633,-1.96812296
1,-2.65755245,-2.18942938,-0.0767368886,-0.0247262653,1.89490999,-0.0738324209
2,1.44155313,0.244462414,-1.81465793,0.819801122,-0.229633213,0.727363716
3,-0.780895106,3.62085619,-0.408974742,-1.13470782,0.586514721,-0.572493454
3,-0.142880625,1.12570374,1.7123471,-0.188994831,0.728813443,-1.08010284
2,-0.401275536,-2.25607042,-0.982700595,0.748018973,-0.010122187,1.04535373
3,-0.423179556,-0.128213203,0.591890092,-0.165851039,1.81244775,1.26272756
1,0.697555521,-0.961419629,0.0522188901,0.198016302,2.00916965,-0.0136760406
1,-1.78295228,-1.43122943,0.886838214,-0.0257238025,0.269749057,-0.962736005
2,-0.486732892,-0.791718358,-0.605590385,0.648101656,1.17963851,-1.40277238
3,0.568669306,1.84329672,-0.926976733,-1.26420195,-0.125524863,-2.08008349
2,0.106057261,-0.75539228,-4.23779864,0.680015677,1.6031076,1.47421653
3,0.471865883,0.1493461,2.19563368,-0.825071808,-0.137653558,0.650328069
3,-0.386140259,1.05239842,-1.81859328,0.808888181,-0.236187634,0.786510084
3,0.137444991,3.68891631,0.024881072,-0.51167334,0.4031726,-1.33790414
1,-0.959187055,-2.42313069,1.65476913,1.31381817,1.07146635,1.43008315
3,-0.217498547,0.700784059,-1.07602135,-0.879664197,0.0866652871,0.22771842
1,-2.30524167,-1.3606274,0.792001782,0.65793403,0.374872388,0.833332157
2,1.63843693,-1.29777139,-4.17724197,0.194977569,0.709136307,2.25365881
2,-1.09638661,-1.98020233,-1.97646886,0.786392406,0.489962035,0.576845738
1,-1.93560568,-3.05188264,0.100145901,0.714772805,0.54294692,-2.13407418
2,1.28671034,0.970243473,-0.78774631,0.927592641,-0.931207489,0.198674266
2,1.06546486,0.497705999,-0.32219816,0.348352919,0.720837774,-0.998219546
3,-1.08175166,-0.556772314,-0.254096034,-1.38544855,0.796817214,-0.562742279
3,0.594826764,0.599626034,-0.31979194,-0.713958573,1.60471565,-2.23922523
1,-2.00465506,1.78901579,-1.49935168,0.267578129,0.758005084,0.494741563
1,-0.632372008,-0.633674901,1.1071778,-0.381422978,2.00037962,0.678349529
1,-2.0848301,-1.13074924,-1.74905131,0.242652906,0.829914655,-1.71275614
3,0.879816697,-0.843357332,1.64344706,0.230955196,0.14049259,0.430979072
1,-1.3471641,-4.00518363,1.44333671,-0.0316597057,1.40682404,1.16847864
2,-0.57070583,-2.06081715,0.600043052,0.242104279,-0.411528749,1.01115179
3,1.2106073,0.605615658,-0.236561805,-0.388303166,0.258348441,-2.37453995
2,2.65311003,-2.16468009,0.618448431,1.30921794,1.92132988,0.198029873
3,-0.592651088,1.94639377,-2.21175906,-0.759657517,0.977941417,0.72555603
1,-0.141455724,-2.3348306,0.321201326,0.35922272,1.47243955,0.943893225
3,-0.794840584,0.125023933,-0.322084335,-0.418153708,0.508584059,-0.279696707
2,1.45613013,-1.02114362,-0.0298061244,0.0675112084,1.67776847,-0.100425626
1,-1.06500838,0.240918814,2.09690363,0.177576859,0.796079162,0.541631744
2,2.15530516,-2.17237055,-1.35165006,0.984879399,0.127182156,0.836959711
2,1.70850861,-0.278137058,-3.52563802,1.34285825,0.462003307,0.564671661
2,1.63248487,0.163020503,-2.51894064,0.805360009,-0.539124825,0.0114582404
2,-0.620264259,-1.26836309,-2.79474906,0.380866538,-0.274041792,0.846576231
2,0.165465875,2.49799081,-2.26261991,-0.259333425,0.420263303,2.48328273
1,-0.376609255,0.18526432,1.90679064,-0.0419142576,0.406494377,-1.87484796
3,1.00204943,0.714300217,0.612435608,-0.744024575,0.391176994,0.484423409
1,-1.05813093,-1.21341592,1.29370195,0.488051216,1.32871961,-1.41609674
1,-3.61359217,-2.2588737,-0.466532188,-0.415674806,0.241283149,0.885140714
3,-0.139951432,2.77328934,-0.0724261531,-0.704489403,-0.112750937,-1.02554853
2,0.881670158,-0.322691133,-0.00334575197,0.417028931,0.814335268,2.32290472
2,-1.08388932,0.498930028,-2.89489848,0.545996656,0.513147321,0.336221897
1,0.250181678,-1.10257218,0.457359599,0.318488764,2.48026117,1.9640437
2,-1.09228842,-1.01337272,-1.29887829,0.94068462,0.233148231,1.86646677
2,2.23519406,-1.02362428,-1.77832213,0.480523927,-0.539008236,0.259664435
3,-0.362597809,0.598535566,0.156540762,0.200269738,0.245510519,-1.60949414
2,2.3014632,-0.703702119,-1.63787103,0.336674013,-1.52729433,1.74175503
3,1.19548051,2.71026661,0.5532446,-0.997591598,0.768678207,-0.544636236
3,0.938006334,1.50493855,-0.789772907,0.0687566806,3.03354553,-0.361248045
1,-0.575746509,-1.65097921,0.768659098,0.469858909,0.157458514,0.384437022
1,-1.10677344,-1.94391243,0.470538004,0.424764086,0.576460631,0.973218744
1,-0.800763534,-1.77214842,-2.33530337,0.111067308,0.194474941,1.68955818
2,1.21839596,0.0977370714,-1.92590195,0.636544503,-0.589831454,-0.787023956
1,-0.960384366,-2.53122819,0.200681669,-0.869763235,1.72948551,0.535996429
2,1.93504551,0.675597905,0.785136993,1.28305665,-0.632429314,0.680763913
1,-0.233491065,-0.171914592,1.7598471,-0.163776204,1.42237703,0.218209417
2,0.525297406,1.66801786,0.281467798,0.485222038,0.238954297,2.37394742
3,0.870044701,-0.912352145,-1.43569989,-0.535266336,-0.795752621,-0.855582692
1,-1.70072536,-1.13047842,2.10762152,0.428531697,2.31357007,-1.88630792
3,-0.0948617806,-0.997637562,1.31720781,-0.718840986,0.027259298,-0.601339971
3,-0.281990684,0.629027113,-1.10320019,0.201562926,-0.829068949,-0.771419766
1,-0.101446542,-2.2133071,-0.937462024,0.0488622321,1.33255247,-1.03740857
3,-0.359157536,2.38812845,0.994325534,0.0244641875,1.55383546,0.994533226
3,0.417479991,0.281456195,-2.2849809,-0.59516327,0.598075774,-1.89519329
3,0.512707414,2.21212928,0.335344802,-0.164953176,0.678068145,-0.963638671
2,1.35502061,-0.875722375,-2.34631111,0.347301668,1.38536502,-1.02745744
1,0.315856455,-2.9455319,-0.14408136,0.0136046629,-0.71472037,1.51285327
1,-0.165474785,1.01530029,-1.52343455,0.514241599,1.84266309,0.846369315
2,0.61091288,2.18234461,-0.395248533,1.40447967,0.12913149,1.3064809
1,-1.75392955,0.314114385,-1.5685854,0.471084433,1.36728896,-0.756573365
2,2.13739799,0.0989672784,1.89546149,-0.230129344,-0.19629268,0.372297822
2,-0.0491681699,-1.38458928,2.07581766,0.995720426,-0.0304689827,1.58506254
2,1.54229698,0.532806858,0.51026074,0.962406624,-0.528207623,3.18000407
1,-0.833141086,-2.27612142,0.410098556,0.233844585,1.12943298,-0.203062148
3,-1.03840199,0.33700423,-0.325693645,-0.649226492,0.0399823997,2.1451956
2,1.50448725,1.47147499,-1.08141032,0.0351836177,-1.11328861,0.0887883334
2,0.832994068,1.96698325,-1.34039522,1.36716956,1.30837814,-1.76397437
2,1.08117273,1.18465729,0.692623205,0.726770826,-0.269978487,0.213962086
2,0.94899218,-1.0122457,-1.66934273,1.46280955,-0.160202831,0.371893438
2,1.13467409,1.22247522,-1.20850879,1.04173373,0.368935133,0.339398375
3,1.05617838,1.928825,-1.84234551,-1.02545484,0.805522079,-0.254195171
3,0.945625675,0.138839659,2.27811965,-0.214273305,1.52493064,-1.1256225
1,-1.31394191,-1.43577714,2.18184071,0.708334571,-0.317279024,0.541434304
3,-0.34518718,2.06488371,1.56704574,-1.90118649,2.04674991,0.336195278
1,0.174303263,0.237065221,-0.169768993,-0.545971313,0.213059725,-1.08812962
3,1.61807824,1.2300662,-0.312226977,-1.33835341,-0.808493186,-0.422393215
2,0.427219984,-0.73352961,-2.67136491,0.424510366,-1.86206416,1.1003592
2,0.205996498,1.32935206,-1.97492042,-0.137789055,-1.59608231,1.61020329
3,-1.294364,3.42837074,0.271613942,-1.07726049,2.02138257,0.632450782
3,-0.238242165,1.02620972,-0.360147923,-0.739578489,0.00161094741,-2.7793005
1,-0.073574991,1.81938009,4.0098964,0.473193304,0.680227241,-1.72607983
2,1.73453923,1.32054714,-2.02422418,-0.592204088,-0.0641670902,2.44216889
1,0.756992291,0.58374224,-0.224607082,-0.358995226,1.06038647,0.318680107
3,0.290829106,2.22745528,1.75563658,-0.693546837,0.0543948811,-0.68588769
3,-2.05579414,0.803043714,-0.402790039,0.0947436929,1.06627835,-1.90271977
1,0.812231942,-0.886362511,-0.577780557,0.286571788,0.8861196,0.618429386
3,-1.24952804,0.699372212,-2.60016036,-0.801391904,-0.105535842,-0.915350833
2,-0.372954463,-1.66484983,-1.76556987,-0.110935243,0.65474536,-0.342967417
1,-0.504067082,-0.956365434,2.61020998,-0.514710459,0.0124024467,0.24278252
2,0.609085855,-1.06801364,-3.58344094,0.534102877,-1.54244429,0.862860678
1,-1.11235461,2.39553213,0.957931356,0.769497388,1.66759522,0.288261368
1,-1.15368103,-2.0412184,0.386422162,0.821834171,-0.625204301,0.470649623
2,1.02610346,-0.0108064502,-3.80199225,0.217041936,0.156906638,1.4805199
1,-0.952612637,-3.29370995,0.699389617,0.0101394647,0.256147269,1.32031101
2,0.528095886,-1.74222146,-1.18666513,0.163750349,-0.663789217,0.374606258
2,1.41870531,-0.797313206,-0.734818576,0.787649103,-0.495857026,0.557041406
3,-1.32730413,-0.917696749,-0.511528882,-0.159243012,0.839626622,-1.80302311
2,-0.64924289,-2.18461697,-2.10290666,1.43715496,0.407001256,1.74394886
2,1.570067,1.62071587,0.635734331,-0.566505207,-0.344991692,3.74138163
3,-0.385020357,1.42159002,-0.370979985,-0.108268459,-1.66174334,0.754083601
1,-0.269624039,-2.00416954,0.330900281,0.725547739,-1.47067278,-1.21817115
2,1.23849142,-1.2275251,0.0842737178,0.216924445,-0.831698044,0.497198427
2,1.25596901,-0.756938506,-0.337000074,0.882327113,0.139387448,1.67111741
1,0.149901144,0.842336907,2.47200649,0.253386569,0.676532636,1.46681048
1,-1.51124176,-0.26198868,1.24990866,-0.348892163,-0.539840722,0.476756189
3,-0.506061338,0.406492505,1.00867162,0.287988036,-0.625868667,-1.71500013
3,-0.325473719,-0.662667447,0.941251502,-0.476893352,0.047355001,-2.91050289
3,0.513818793,2.60738868,-0.0204174669,-0.355050011,-1.68575013,-2.41711836
3,0.0179246117,-1.17582646,-2.08008986,-0.811585356,0.364532151,-0.971985336
2,1.01223881,-1.18363231,-0.566511996,0.372225638,1.00782179,-0.116248245
1,-0.499959772,-1.74998673,2.66672207,0.0710903552,0.914141133,0.931976869
2,1.18258398,0.232295794,-2.13602645,1.39174606,-0.883199413,-0.937686217
3,-0.851599707,0.906467103,0.284247956,-0.995680377,-0.225321055,0.265226419
3,1.64141084,1.60440194,-0.710252519,-0.363786405,1.28883607,1.34416061
1,0.250920231,-2.70250996,1.87556768,0.247559594,0.380834447,0.876836463
3,0.00850795253,0.514317172,0.130572829,-0.680306153,2.23711227,-1.07554014
1,-2.5475338,0.907817498,1.72772369,-1.11386182,0.348996646,1.28725179
1,-1.1983691,0.382833572,2.56364847,-0.477793505,-1.15320712,1.11505667
2,1.08562925,1.05479536,-1.34526442,0.869676517,-1.62843633,1.06511602
3,-0.143055277,3.0071933,1.41581228,-0.554313135,1.33313043,-1.34877927
3,0.416676908,4.12150757,0.422715657,-0.78322393,2.19111016,-1.34654797
2,-0.64392074,0.101056106,-0.973896949,0.837520972,-0.300268554,1.64157414
2,1.58953459,-0.292382998,-3.33450101,0.645721334,-0.527134209,0.664306775
1,-1.41961578,0.800747682,0.898926202,0.802507025,0.795029813,-0.814163233
3,1.06459388,-3.34072961,-0.916346728,-0.999474389,0.00376958919,-0.0061267486
1,-3.70085795,0.850780685,0.763781436,0.012762436,0.0453859972,-0.399700399
3,-0.383091076,0.689071967,0.991856347,0.231302433,-0.0153290446,0.0578903972
3,1.09193618,2.04115984,1.23426037,-0.687944391,1.95907136,-0.319092255
2,2.29138278,-0.47597314,0.635775846,-0.0102770249,-0.942446886,-0.765272259
3,1.05819235,1.95691961,0.246602355,0.196785157,0.359358907,0.959341465
2,2.38822005,-1.91731324,-1.42006503,0.318565544,-0.475603986,1.19595466
3,-0.119217815,0.516843465,-0.866394601,-1.60314029,1.1645491,-0.585761639
3,0.568176206,2.56851988,0.413824423,-0.222077088,-0.812787951,-2.26658466
1,-0.635326579,-1.09187603,-0.474839175,1.40267931,-0.435982473,-0.0145343858
3,-1.14085328,1.80270262,0.138411741,-0.000136941149,0.93593331,-0.441189062
1,-0.734468681,-1.20381534,2.84894245,0.769449447,-0.167377062,1.08158245
1,-0.341092439,2.25403056,3.77148899,0.0559578068,3.26119386,0.590282656
2,2.02787493,-0.616369717,-0.00446723626,1.11063282,0.0046142507,-0.13095682
1,-0.81320012,0.97813649,1.60657085,0.173847024,0.707449171,0.507118465
1,-0.419297637,-0.540707545,0.47540919,0.793641153,-0.321113264,-0.985447392
2,0.997345804,0.559101402,-2.70389858,0.350754332,-1.43888209,0.444948513
1,-1.62690377,-1.33543603,0.597208254,0.507595135,0.317974993,-1.72763273
1,-0.0785655739,-1.82293989,-2.17229904,-0.112927213,-0.945894768,-0.323481879
1,-2.32299413,0.183554419,1.83013519,0.342325775,1.13115464,2.8070423
2,1.52854847,-2.05063941,-1.4156436,0.34913192,-0.100669843,2.97729568
2,0.935814382,0.504978848,0.756213025,0.715561959,-0.707596869,0.623615198
1,0.506009651,1.28423543,0.960914242,-0.282784935,2.07680576,-1.04891422
1,-1.32674809,0.65182774,1.16786647,-1.22949102,-0.284650327,0.617034806
3,-0.319150043,2.23647816,0.161729607,-0.432663451,-0.232069082,0.861106916
1,-1.35707368,1.07253881,1.49976939,0.469469697,0.965112834,-0.132718824
2,0.457161934,0.74430709,2.69535318,0.945261151,-1.05791183,0.33198765
1,-0.515576893,-0.993673002,1.09392159,-0.158996224,1.61565319,-1.26223021
3,-0.182046848,0.338288873,1.19026081,-0.247069422,0.684267089,0.329484157
3,-0.295355015,1.20599768,2.57582853,-0.538369628,0.852188298,-1.71200267
1,-0.27650599,-1.19890506,-0.981244115,-0.547737425,-0.535064925,0.428361295
2,1.45115474,-1.4465473,-2.80590067,0.499831095,-0.0786157949,0.232417879
2,0.560036983,0.438005946,0.854803014,0.158910078,1.53050383,0.829680308
3,-0.301098257,1.50066783,-1.05253378,-0.24127675,-0.359362804,-1.7695792
2,0.91976688,-0.129011088,-1.58810381,1.0485639,-1.66713088,0.0323115469
1,-1.07008687,1.63182389,1.36643382,-0.63272654,1.73788862,0.569137405
3,-1.53913445,0.522977698,1.04979059,-1.02701607,0.85482777,-0.032189955
2,-0.306340442,-1.02531528,-0.268170544,1.53485582,-0.348068503,-0.178831671
1,-1.36538593,-0.545376958,2.10167133,-1.65376463,-0.0373815887,-1.19778826
2,1.44889274,2.28842465,-1.83880368,-0.0661729441,0.808718976,0.993252477
3,0.439603455,0.581297215,-1.10334104,-0.882214359,-0.531814161,0.637062649
2,1.75211211,-1.79359855,-1.07190252,0.236475233,-0.119465329,2.29148687
2,1.38421915,0.657748224,-0.385674004,0.101903722,-0.111112366,1.68913083
2,1.02948232,0.728484289,0.149029182,1.06769572,-0.672249703,1.52696629
3,-0.779587284,0.0437299568,2.42621291,-0.601336596,-0.106077499,-2.35688928
1,-1.67159175,-2.55058946,0.802596058,0.246863774,0.199391066,-2.04346819
1,-0.732996288,1.57926505,0.631486622,-0.687031668,0.577235848,-0.198115556
1,-0.624297767,-2.27156251,1.59489009,-0.0812273404,1.71154859,-1.05349318
3,0.180562944,1.47237505,0.769033563,-0.0656066117,1.62762556,-1.10652297
2,1.09632319,0.631458109,-1.25693785,0.159911231,-1.36719262,-0.154788023
2,1.16315512,0.313339236,-2.93593213,-0.322879097,0.725776686,0.27423496
1,-1.52125115,-2.37162747,0.973801464,0.543433849,-0.821598598,-0.548270473
2,1.17964439,-1.21398108,-3.75320181,0.195101739,-1.66376759,0.88133564
3,0.0418862096,2.70767769,-0.470611215,-0.760373284,1.24571567,-0.69453516
1,-2.14549777,-1.15065044,2.12028052,0.0906750764,1.66514154,1.3980842
2,2.07315405,-0.218029922,-2.25587042,1.09510143,-0.401681686,1.13280499
1,-0.699914444,0.59761719,0.953939081,-0.519413711,0.429963374,1.09540015
1,-0.062954659,1.59885759,1.44652659,1.08086424,1.12421372,-0.137828185
2,0.596118472,3.19504959,-1.92101529,0.313633971,-1.02522602,2.72041726
1,-0.342817342,0.445223086,2.09305955,-0.690402651,1.70371665,0.0148629535
3,0.7141815,1.70858551,1.92334044,-0.809938582,1.27840829,-0.818862824
2,0.951886638,-0.91707087,-2.38184958,0.383770177,1.69057016,0.773397856
2,1.40268261,-1.31857794,0.224022656,0.0732700655,-0.566009084,1.36896404
2,0.26723172,0.401888274,2.40113461,0.383397548,0.917800614,0.51346331
2,1.2957148,-0.319831114,-1.63841866,0.820708664,0.972226841,1.20389988
3,0.38160068,-1.09076449,0.982425704,-0.169656431,-1.21412973,-0.0456344196
3,-1.69967159,0.30657783,-1.29141004,-0.133253702,-0.135408626,-0.767286454
1,-0.731982103,1.29163652,-0.67609866,0.244323712,-0.658363815,-1.18780512
2,1.74492363,-0.21738352,-1.98030604,0.633040009,0.0957018622,1.82557461
3,1.19344256,-0.168891814,2.5901544,-1.48988827,-1.01155931,-0.452578168
2,1.21980544,-2.84654573,-0.507002075,0.875362871,-0.666697154,0.462698768
2,1.60780402,0.782791847,-1.35539761,1.12726227,0.694163934,4.03219015
3,-0.266384164,0.727953683,-0.749624254,-1.31437156,0.00852837069,-0.0455424923
1,-0.374104012,1.18752686,1.082274,0.204075541,-0.515747217,-0.864231931
1,-0.900546423,0.815051046,3.12554783,-0.269197952,0.715220246,2.66035204
2,1.02572867,-1.0265247,-0.267950967,1.13805693,-0.00177083348,0.107107467
1,-0.653111621,0.308408999,0.418053829,-0.508141838,0.316935977,-1.63858337
1,-0.429581396,-0.974706336,0.504876651,-0.471422117,0.332371516,-2.24664531
1,-0.359490945,-0.629130315,1.82493907,0.265890218,1.87309779,-0.90259898
1,-2.48631686,1.83248942,2.17119689,-0.439762234,0.688429185,-1.61059017
1,-1.30752157,0.169880998,0.407572973,0.0318885929,0.50678929,-0.096495997
2,1.59927827,2.12460461,2.5033346,0.627311136,-1.03723941,0.171598165
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
2,0.206475017,2.04662909,0.133379628,0.912624927,0.0546613181,0.89824804
1,-0.454087255,0.0350479506,-0.500087668,-0.728699539,1.82409946,0.0811760889
1,0.896625802,-0.426429403,-0.477222238,-0.564635881,0.661055636,0.0162806717
1,0.564879057,0.958535996,0.756359824,0.712324406,0.510263413,0.0170921758
3,-1.07807467,-2.76696203,0.752031976,0.733013161,1.0179805,2.2119653
1,-1.05554188,-0.0919792052,-0.0322909275,-1.22751337,1.66748315,0.0610266455
3,1.39845596,2.37378678,0.782910737,0.559642553,-0.184685387,2.10707897
1,0.530640127,1.21105455,0.826473264,0.622289074,0.238882396,0.381158964
2,0.259599479,2.15414182,0.28162618,0.893163208,-0.256536325,1.28341731
1,-0.972606364,-0.884126138,1.10941116,-0.2637986,1.67327777,0.341324938
2,1.99673051,0.148802905,0.0119974252,-0.821778118,0.679544215,0.894967594
3,2.18237099,2.20405813,1.27532375,0.269299374,0.121339744,2.35257349
1,0.951394881,-0.912153591,-0.920158666,-0.242022293,0.972488303,-0.044694091
1,0.709916965,-0.0420406342,-0.158267992,-0.787988514,0.742122309,0.211739789
1,0.525367968,-0.892486199,-0.922959884,0.251843985,0.87642723,-0.27635578
1,0.683917048,0.540359942,0.946769967,0.407788165,0.129238319,0.226133264
1,0.685398322,-0.647016356,-1.20773981,-0.349446814,0.986508379,0.126065591
2,1.68467707,-1.04137279,-0.704469363,-0.533630078,0.861815642,1.38466517
2,0.846612544,-1.81826841,-0.695157235,0.923373309,1.03799428,1.20002678
3,-2.52032043,-1.26041795,0.956797874,-0.679905169,1.99365126,2.09683482
2,1.01434414,1.508095,0.844946096,0.420696887,-0.00173337573,1.44434199
1,0.0526776551,-1.01616703,1.24053529,0.653393269,1.32178399,-0.218156837
3,2.30667534,1.82937977,0.898469715,-0.17375134,0.47121875,2.43498999
1,-0.444102185,-0.109330594,1.10274469,-0.0246627037,1.69239566,0.00233076736
3,-2.42372809,-1.72541036,0.925611244,-0.452773524,1.41363251,2.22636004
1,0.515900927,0.720555357,0.6814338,0.583068255,0.138682207,-0.224200915
2,1.99736833,0.626662891,0.429298533,-1.21085314,0.387868407,1.02676114
1,0.662597311,-0.0714173325,-0.0779062379,-1.49419374,0.437000685,0.204182684
3,2.93230024,0.616951796,0.318742111,-1.06423538,0.272458454,2.1557422
3,-2.56608195,-0.632089065,0.347869332,-0.921722253,1.81074696,1.79329685
1,-0.895485215,0.0232017448,-0.142896472,-0.733168444,1.61713007,-0.120225256
3,2.23161637,-1.95042855,-0.883188533,-0.233705863,0.699396818,2.26392934
3,1.18417021,-2.59033504,-0.444523308,0.666558573,0.96037054,2.26611296
3,2.2024001,-2.25595704,-0.736979446,0.0522630601,0.831998666,1.91854033
3,2.00399465,2.54479105,1.09319912,-0.0324683846,0.457967894,2.36039254
1,-0.0123874079,-0.824957117,-0.0145300273,1.0022534,1.68382352,-0.256489435
2,-1.58340404,-1.35707927,0.988232484,-0.232521967,1.64870543,1.31452572
2,-1.84464114,-1.52748423,0.636799715,-0.207577294,2.0445154,1.42859151
2,0.631512165,2.11470793,-0.0136487677,0.839788198,0.293761968,0.82700402
3,2.96573216,0.319067765,-0.0401673008,-0.93897136,0.392317916,2.36171249
1,-1.19312033,-0.129897374,1.0173789,-0.389218392,1.77666251,-0.0217432041
1,-1.16882072,-0.754719488,0.931800902,0.0332217226,1.44645119,-0.145764219
1,0.626856746,0.691527105,0.743523278,0.362615594,0.317248819,-0.000816148265
1,-0.815196076,-0.627016686,1.18872308,0.00152809263,1.45000945,-0.0401615863
3,1.79980353,-2.23682803,-0.832876445,0.309608663,0.872237106,2.09620537
2,-1.76609877,-1.02127842,1.00960622,-0.17544982,1.38584564,1.10307837
2,1.85801499,-1.02116045,-1.10571067,-1.0221155,0.820260706,0.801505527
2,0.34803982,-1.68522518,0.107136876,1.05258529,1.34889357,0.752286053
2,1.43962438,-1.28271048,-0.83968704,-0.192120574,1.18543855,1.24761618
2,-1.48784258,1.24554843,-0.965868421,0.44569884,2.09447616,1.14848735
2,1.78688111,0.691491731,0.65787343,-0.560735105,0.441880351,1.30241523
2,-1.91415361,-0.710674164,0.199107241,-0.565800713,2.01405071,0.870712725
2,-1.58569926,-1.34428092,0.911450711,-0.0641923867,1.7382257,0.78363783
3,1.72577711,-2.51045655,-0.987487413,0.491331849,1.15023859,1.90702417
2,-2.0668809,-0.0559688597,0.109009346,-1.03222591,1.69304877,0.878397021
2,0.45625518,2.10699258,0.500873949,0.76030928,0.123913922,1.37410221
2,1.91261626,0.83640636,0.769016999,-0.394676727,0.485074461,0.972826242
1,-0.998531516,0.388732261,-0.425567304,-0.703748239,2.09693535,-0.0286583511
3,2.35485639,-2.52626195,-1.13769597,-0.28960657,1.13085996,2.15001705
1,-0.720822552,-0.668863042,0.864196288,-0.516928363,1.45195095,0.125577034
3,2.51998852,1.57190924,0.691999493,-0.586744175,0.8679188,2.25267378
3,-1.47454824,-2.70707371,0.485220402,0.363087584,1.75151469,2.03233217
3,0.490258054,2.57535113,0.128024255,1.03736025,0.121294424,1.99196308
2,-1.72864736,1.19930862,-1.0378167,-0.381009085,2.1348442,1.05732706
2,-1.92316181,-0.101926328,-0.0463107628,-1.06320745,1.87249573,1.0134377
3,2.49531907,-1.79036793,-1.13775253,-0.33154238,0.779187612,2.03099681
1,-0.197061116,-1.15946843,0.70067571,0.76373218,1.51684753,-0.0564135007
3,-0.206053969,2.96369257,0.221783947,0.930439373,-0.0954992204,2.15352609
2,-1.83534638,-1.1209029,0.526475401,-0.754592215,1.56776692,1.22855254
2,2.00042868,-0.181057554,-0.598892356,-0.836086111,0.705148396,1.43045587
1,-0.790231848,0.300934489,-0.784444685,-0.552766454,1.98837795,0.12095616
2,1.82007193,0.811536249,0.525969802,-0.75110236,0.347534359,1.32997472
2,-0.674200671,-2.28827221,0.316930771,0.62822474,1.1836691,1.06259686
3,2.05337021,1.98511611,1.06833945,-0.448552392,0.414602423,2.12582628
2,2.01866016,0.581481772,0.397186309,-1.06620093,0.303637712,0.861871049
3,1.94082588,2.19938726,1.14219721,0.310445644,0.278746922,2.33135616
1,0.951551824,-0.296167734,-0.00431165433,-0.963054025,0.465302285,0.166647629
1,-0.090304996,0.918665006,0.621623114,1.10318769,0.115084379,0.0408704616
3,2.79883194,-0.981961516,-0.441424631,-0.932873263,0.815001606,2.11883128
1,-0.392856392,-0.771053007,0.668060392,1.0317526,1.25598929,0.138706574
3,-2.82781726,0.381207809,-0.0797274333,-1.33700855,2.21243082,2.25097543
2,0.298859912,-1.97527717,-0.485689993,0.811598337,1.03530701,1.31661934
3,1.84548801,-2.54228004,-0.941108895,0.23188654,1.00843469,2.2068966
1,-0.737480342,0.0881973596,0.0146900667,-1.21268437,1.74610449,-0.545749597
1,-0.706084943,-0.409426153,0.23043666,-0.81547993,1.75992164,0.0149438393
2,0.543329758,-1.97628384,-0.181559084,0.82992508,0.937984973,1.04754964
3,2.54710692,-1.52332306,-0.995784679,-0.528027307,0.507568797,2.38812532
2,0.909171965,-1.68300163,-0.914589969,0.266184354,1.40528239,1.00393705
3,1.37748061,-2.97721873,-0.582044065,0.775258129,0.849759883,2.42834739
1,0.614837499,0.883235378,1.03804053,0.0699859702,0.481018663,-0.279054748
2,-1.06976209,-1.86013024,0.793865666,0.347636432,1.90797729,1.28822016
2,0.00397018841,-2.14724925,-1.03573454e-05,0.90592845,1.06077262,0.868755669
3,2.77241137,-0.658435415,-0.555059254,-0.461524119,0.698600796,2.22568516
3,2.73348495,-0.765643947,-0.585460204,-0.893913152,0.832282794,2.40952569
3,2.65241474,1.83529512,0.914237636,-0.351683599,0.470348078,2.09734004
1,-0.654497657,0.434220827,-0.896041335,0.368700606,2.11088712,0.00356752216
3,-2.47702323,-1.6527704,0.834101292,-0.288139048,1.62167982,2.15430437
3,-0.0176195071,-2.94863835,0.152908367,0.744414087,1.38227932,2.2414983
3,1.08437171,2.75468668,0.986374995,0.675677584,0.297557586,2.17275898
1,0.525752668,1.06196804,0.435809623,0.882944383,0.278410041,0.271916473
1,0.685276011,-0.851978761,-1.13779175,0.232776933,1.08449796,-0.152770386
1,0.679332434,0.712493421,1.32089946,-0.16617213,0.282791103,0.131950716
1,0.765972794,0.369785656,0.725737023,-0.263313179,0.368028562,-0.116538931
2,-0.306867152,-1.8390952,0.690190777,0.635695367,1.41132487,1.11860327
1,-0.984673831,-0.396956727,0.509355833,-1.24491283,1.99667426,-0.0984410271
3,1.8913258,-2.81000046,-0.81368947,0.258651102,1.08977088,2.12836507
2,-0.801717689,-1.73734459,0.838190119,0.22874341,1.41526692,1.24350852
1,0.665753946,0.877952689,0.835111967,0.193571353,0.372309606,-0.260517069
1,-0.957319032,-0.259754146,0.158771658,-0.696793372,1.8895776,0.166479648
3,-2.77011663,0.804560171,-0.809907842,-0.842512982,2.29287253,2.14152915
1,-0.392662101,0.666304398,-0.847663499,0.234721604,2.30125586,0.00966756523
2,-1.85852431,-0.609787406,0.441485198,-0.993460651,1.30147073,1.24977915
2,-1.66102866,1.16982819,-0.799232925,-0.168660933,1.94317158,1.03532398
3,-3.3846358,-0.377558088,0.256470258,-0.927542091,1.52586724,2.02196492
3,-1.25640594,-2.82175795,0.440931357,0.613851014,1.65459973,2.38995906
2,1.2706709,-1.35522978,-0.714705105,0.11926289,1.14401332,1.12309052
2,-1.59188073,1.21397201,-1.11908684,-0.60586124,1.94046859,1.14064155
1,-0.767130935,-0.79136403,0.782157915,-0.170465502,1.50030985,0.0257891255
1,0.922134201,-0.432832524,-0.623782088,-0.523110193,1.07393193,0.426096548
1,1.17779402,-0.0631848195,-0.0917072982,-0.786133219,0.632651029,0.0560633452
3,-2.65988167,-1.55701507,0.966507394,-0.478684635,1.52803382,2.19824514
3,-2.44852972,1.64649811,-0.884784109,-0.446373073,1.79725041,2.10675567
3,1.58152517,2.12259404,0.750359868,0.050190046,0.261762657,1.89442425
3,0.565447759,3.18338239,0.333440826,1.01775146,0.0790320034,2.35558019
2,1.59433031,-0.960193528,-0.702366935,-0.298520057,1.11072826,0.895882107
1,-0.129040855,-0.990214869,1.19802872,1.02327131,1.30110555,-0.332365492
1,1.28863895,0.460480126,0.326818705,-0.69979449,0.482375819,0.482624196
2,1.63262145,-0.431076446,-0.0385892328,-0.992250466,0.477358573,1.26371579
2,-2.21462275,-0.0887405673,0.357332356,-1.21841581,1.87716059,0.687640146
1,0.38123032,0.603040136,1.01352449,0.480287145,0.047031833,-0.225610106
2,1.40175327,1.80985125,1.14816173,0.0820893127,-0.149409138,1.19189473
3,2.64551405,1.32065206,0.710191456,-0.580636966,0.396116065,2.3642523
3,2.5948228,-1.35169985,-0.634571031,-0.80602523,0.760077862,2.00863675
3,2.75559314,1.14870309,0.535738149,-1.01463229,0.312198289,2.11370803
3,-0.395831129,-2.90424228,0.421548254,1.00323142,1.35189092,2.02303385
1,1.15169332,0.0415368043,0.238475585,-1.09322881,1.1208463,0.238180333
3,-2.61458312,1.99998164,-0.502606044,-0.349414259,2.37049487,2.12157341
1,-1.14880291,0.133544985,-0.242106868,-0.996352318,1.82674458,0.115981239
3,-1.84533467,-2.39806,0.880925825,0.114153903,1.46650292,2.31184664
1,1.19111274,0.384679087,0.855310351,-0.694386028,0.539535192,0.271868377
2,1.55993184,-1.44574643,-0.284756096,-0.172811043,0.911024153,0.776237023
3,-2.78538737,0.1293668,-0.48891655,-0.970859868,1.97643604,2.25982687
2,0.747890453,1.89399651,0.418556806,0.831339474,0.371545367,1.34182613
3,-0.475512041,-2.9611554,0.476431296,0.819612726,1.19820918,2.18545141
2,1.02240639,1.98369357,0.669271156,0.511097081,0.286353021,1.15044119
1,-0.500940058,-0.71880612,0.717082965,0.545101012,1.33025431,0.197433966
3,-3.1693394,-0.0646795028,0.270781606,-0.938064724,1.96429626,2.20595932
2,0.607054144,-2.3287744,-0.52572606,0.531782284,0.876814071,0.988028627
1,1.11858003,-0.31542769,-0.638288167,-0.539195398,0.625052243,-0.2518998
3,-2.45701646,-2.05393937,1.00068202,-0.451506907,1.33137023,2.20851213
2,1.82952685,1.49796972,1.14288559,0.0227704631,0.29258962,0.6901206
1,0.818563074,0.704725642,0.851529697,0.710689597,0.107048854,0.157388159
3,2.49529264,1.36759992,0.809756598,-0.803403714,0.658320184,1.95928765
3,0.911796866,2.53702438,0.514358452,0.539297872,0.0721238058,2.22327266
2,-1.95250717,0.322483821,-0.181551338,-0.919598101,1.7381116,1.25155207
3,1.01908273,-2.43805313,-0.840467059,1.01009258,0.830620425,2.22454621
2,-1.08784288,-1.16157337,1.03032921,-0.100342353,1.43502058,1.13851238
2,1.67037066,-1.09166174,-0.666803548,-1.1110123,0.831652522,1.19238754
2,-1.68265428,0.722893235,-0.848355289,-0.951288883,2.02698995,1.33987356
2,1.65379931,-1.07872992,-0.751855212,-0.839130624,0.889843582,0.924700963
2,-1.68652085,1.10860207,-0.891329982,-0.478334186,1.62964985,1.27665703
2,1.81384474,-1.47141739,-1.13122998,-0.592500652,1.27050602,1.06749268
1,0.76804986,0.438691643,0.395575999,-0.972475758,0.300604119,0.0691822868
1,-1.01130748,-0.547948237,0.814482618,-0.607656981,1.75625445,0.227303862
3,2.99325498,0.769767045,0.797237253,-0.754238362,0.455076191,2.43612956
3,3.08933691,0.434376477,0.209460015,-0.516360205,0.457441657,2.01407413
3,0.347252143,-2.90489963,-0.171818548,0.885240236,1.07875663,2.05727487
1,0.748196733,-0.714337271,-1.17468839,-0.0893956925,0.773834867,0.0307900515
1,1.17234074,0.186545457,0.308847474,-1.05618849,0.698964093,0.186774968
1,0.906908219,-0.395804359,-0.80025726,-0.918359666,0.977718117,0.450229711
1,-0.888747937,0.157607058,-0.609226221,-0.702704045,1.82062163,-0.318569327
2,-0.397199681,-2.15470049,0.67956136,1.03682182,1.46038561,1.02014672
3,2.70681849,0.0774765505,0.170407029,-1.29198783,0.573091638,2.06651943
1,-0.872393224,-0.0132972109,-0.135590475,-1.03977774,1.63393571,-0.211180863
1,0.697511093,-0.738401381,-1.17070328,0.00845145364,0.812820762,-0.176636445
3,-1.46702574,-2.28902459,0.720152906,0.693043196,1.98118702,2.17381585
2,-0.21418759,2.38801802,-0.11994546,0.913346585,-0.104394267,1.48680461
1,0.637823998,0.972991103,1.12774994,0.476700712,0.0556129159,0.3492924
2,-0.161810502,-2.37639213,0.236166634,1.28060596,1.22295768,1.26389726
2,-0.0696349985,-1.77783168,-0.044504704,0.943240177,1.52914514,0.971968932
1,0.874341387,-1.09746979,-1.16453316,0.142507512,0.904386146,-0.197548584
2,2.28617564,-0.567587827,-0.619682523,-1.1054478,0.70283632,1.01804364
3,-2.72657961,-0.664387726,0.427138046,-1.08742556,2.03016478,2.38918589
1,0.639279479,-0.531778587,-0.814278197,-0.509190429,0.841852811,0.165188471
3,-2.21034117,2.30720086,-1.29410983,0.348524316,2.15998565,2.43836456
2,2.45795555,-0.335670967,-0.397890867,-0.851441742,0.927040558,1.17510964
2,-1.56256019,1.09929893,-0.85934142,0.183618186,1.9950326,1.14554967
3,1.4509542,2.86845181,0.747847232,0.817528099,0.225488645,2.31428662
2,2.16803432,0.419426762,0.884381981,-0.833872107,0.42633684,1.08988545
1,-0.65729606,-0.996458153,0.432012811,0.522768859,1.15299858,-0.238684672
1,-0.553387629,-0.894302188,1.13270912,0.582076813,1.07788682,0.0169439579
1,0.389327395,-0.880231002,-0.417495432,1.1148785,1.24730323,-0.103330807
3,2.76891669,1.56921562,1.08113403,-0.237122139,0.246861431,2.00671399
1,-1.24870382,0.141301412,0.0725117584,-0.692501444,2.24575677,0.296364364
2,1.60637807,-1.73427611,-0.866861734,0.122298791,1.00868561,1.08753067
3,-2.15019342,-1.81860516,1.17997969,-0.103146423,1.89046144,2.29538757
3,2.65738041,0.117539615,0.48407282,-1.27265223,0.842953863,2.43239935
1,-0.86863315,-0.681406029,1.03837835,-0.0609084514,1.56108227,0.288834274
1,0.474262359,-0.838315285,-0.867347343,0.650204843,1.37753485,0.0350666327
1,0.94542702,-0.847775011,-1.05579441,0.697215206,0.827407149,-0.0567086982
3,2.92975018,-1.80890018,-0.757536091,-0.332046108,0.87880738,2.17981354
1,-0.0545068389,-0.575986945,0.165252747,0.985266114,1.26825473,-0.13041975
1,-0.711247228,-0.843352843,0.799305977,0.429477915,1.40860969,-0.102353919
3,-2.97933885,-0.189077921,0.0795232187,-0.950078583,1.89466521,2.08780305
3,-2.35841172,-2.20463007,1.23878252,0.0265706175,1.74146505,2.26112946
1,0.558197325,-0.889176942,-0.894016859,0.698973533,1.27301448,-0.0252247808
3,-3.02066434,0.713534129,-0.582815343,-0.710528474,1.92373763,2.09118994
1,-0.871073271,-0.0130098324,-0.307521361,-0.775688388,1.92596914,0.209889524
2,-1.54685805,1.306741,-0.821324703,0.0603220043,2.04742531,1.4814519
3,2.84871281,-0.233954118,0.0542423852,-1.03734932,0.401590461,2.27485592
1,-0.767686624,-0.222487289,0.391144986,-1.30390996,1.78624664,0.0157090016
3,2.67201397,-1.31722489,-0.798343978,-0.556322593,0.834038173,2.19009268
2,1.45825356,1.2631731,1.20894794,0.173844824,0.266616118,0.898003586
2,1.46218544,-1.63467581,-0.868710415,0.451075666,1.33877989,1.37345134
3,0.305946101,2.87386044,0.172821393,1.03196857,0.264877232,2.31255987
1,0.861745529,0.179099806,0.35390568,-0.773139916,0.55034468,-0.240762454
3,1.7692823,2.76686666,0.671931823,0.424231092,0.224863918,2.36954937
3,2.33780769,-1.57239438,-0.782913448,-0.480161682,0.932603395,2.23144703
3,0.480468794,-3.26681885,0.0884207157,0.980752338,1.19698638,2.49807271
2,-1.74571416,-0.383376083,-0.135695635,-1.22825259,1.84951104,1.18768039
1,0.365724256,0.721630172,0.579570854,0.798509881,0.223428027,-0.484399013
2,0.2202061,-2.10001424,0.10939454,0.8568268,1.05316463,0.89119196
1,0.200005998,-0.63113867,-0.450611918,0.969937727,1.05753526,0.145128592
3,0.701794499,-3.14099105,0.175315134,0.761329053,1.17646637,2.15736709
2,0.693559518,1.99274678,0.972514945,0.779663829,0.0916634181,1.16642543
1,0.256100686,-0.736553219,-0.471296985,0.801294593,0.799445666,0.138739898
3,1.40714981,-2.73334469,-0.676408649,0.201420402,1.1578812,2.25370631
3,-2.14176938,-2.32882836,1.36354049,0.164205135,1.57024924,2.17730752
1,-1.05588325,0.513208111,-1.10032527,-0.487073199,2.01393122,-0.140562217
1,0.398465243,0.81316299,0.594643916,1.02921481,-0.199776762,0.0797865923
1,1.09118482,-0.0762615255,-0.379973013,-1.20713163,0.721673994,0.321021051
3,1.65132713,-2.49492985,-0.707716325,0.862138705,0.978404426,2.09643468
1,1.00707532,0.568297456,0.880134643,0.0198182319,0.438880536,0.0751370581
3,0.232652776,-2.88599815,-0.130872534,0.723575288,1.43710996,2.23786321
3,2.10437916,-2.04494917,-1.16517302,0.123659282,1.2352872,2.22226903
2,1.972677,0.0546807901,0.0249760907,-1.08519738,0.987263049,0.858373201
2,-1.4717105,-1.45097246,0.858508991,-0.0183215907,1.70605217,1.16390721
2,-0.112449359,2.13975991,0.559454141,1.1856576,0.032767496,0.860732167
3,-1.72507466,2.48073033,-1.01406698,0.466774211,2.16753366,2.27525018
2,-1.73664638,0.0500526889,0.116382393,-0.776295747,2.12924114,1.52720067
2,1.42391491,1.21839134,0.979524158,-0.22124843,-0.0444647982,1.17246046
1,-0.901131173,0.145102441,0.166161668,-1.07012541,1.78258959,0.110226586
2,-1.41897712,1.28985032,-0.809742356,-0.254307545,1.94769582,1.00538785
1,-0.862398048,-0.515897052,0.44633348,-0.942975742,1.96898898,-0.534567362
3,-3.09453842,0.93529358,-0.818406267,-0.670004802,1.79906393,2.11053412
3,2.2434855,2.39520465,0.943974416,-0.0406239001,0.656608156,2.12723746
1,0.25065344,-1.14410326,-0.543109539,1.25411043,1.09896877,0.104912959
1,0.790457154,0.86030387,1.32202566,0.000393679236,0.391195528,-0.0798747264
2,1.77597405,0.859200102,0.689538678,-0.347167057,0.305085069,1.33655196
3,-3.19387389,-1.04061655,0.706053519,-1.06971708,1.62871221,2.28558204
3,2.70848407,-1.35255064,-0.933495421,-0.540870212,1.04169617,2.05255179
3,-0.579966655,-2.8396857,0.765380615,1.17224367,1.53968368,2.34748602
1,0.681177648,-0.387356508,-0.919845427,-0.17333145,0.819300644,-0.00263236127
3,1.61568957,-2.68523505,-1.00167259,0.170765322,0.641791024,2.32022449
2,0.56252593,1.99297188,0.388370291,1.05234292,0.178717893,1.37753233
3,2.61749384,1.40555505,0.980900834,-0.675344829,0.574179499,2.02844609
2,0.29551439,-2.29556265,-0.364662966,1.02608776,0.957021578,0.969204376
3,1.99315667,1.90395956,0.88748176,-0.267590418,0.39457568,2.33509144
1,-0.791489537,0.659249122,-0.996841758,-0.943274557,1.8505301,-0.242232114
2,-1.65837375,1.25138271,-1.04706467,-0.118537347,1.80892742,1.13524809
3,2.72151457,1.23655703,0.598120908,-0.731440051,0.297580367,2.44201485
2,-2.23032765,-0.309640569,0.271092672,-1.04622257,1.61067378,1.26449803
1,-0.829469116,0.953657497,-0.82120148,0.439292143,2.02844448,-0.12935798
1,0.832675575,0.471027285,1.21944622,-0.42029172,0.767456535,-0.141008154
2,0.548836362,1.7228258,0.568534153,0.779092146,0.339860449,0.820700245
3,-3.10049602,0.0859807474,-0.174067895,-0.73138814,1.96909035,1.94742248
2,1.96610612,-0.824897971,-0.68453831,-0.778792808,0.648366817,1.44855586
1,0.211494994,-1.09882268,-0.359735294,0.977724113,1.00301564,-0.214765737
2,2.04803108,-0.85847858,-1.03937492,-0.421907992,0.878446759,0.720033916
2,-1.87430317,-0.979698655,0.692897413,-0.584333012,1.91768589,0.881365913
1,-0.948821148,0.265052773,-0.456439326,-0.862529251,1.85022202,0.15217072
2,1.83829279,-0.00659795913,0.36514312,-0.831647482,0.742512838,1.06627604
3,-2.32004168,1.84600589,-0.9397876,-0.038758678,2.20403815,2.28740845
1,-0.111252227,-1.26237825,0.247544443,0.96645838,1.13028541,-0.0403047584
1,0.576292823,-0.954574161,-0.538658644,0.896525,1.16406037,-0.171817078
1,0.904958357,0.481100264,0.904357714,-0.687061279,0.683270854,-0.0198579506
1,-0.953769655,0.191408913,0.040984966,-0.933857825,1.8790614,0.0292495965
1,0.0459906093,1.19097714,0.235588909,1.08839738,0.436454742,0.104201648
2,1.61884323,-0.176267354,-0.312535319,-1.53354486,0.53981763,0.656820938
2,1.0334771,1.86390314,0.853795058,0.21170082,0.553944115,1.08133774
3,-2.60917032,-1.65330192,0.881747891,-0.520766187,1.73637561,2.08045839
1,-1.10843802,-0.446028882,1.19249749,-0.580759897,1.68421389,0.0078214906
3,-3.11412191,-0.010473182,0.119363353,-1.34632701,1.85341543,2.29761169
1,0.657773905,-0.961823755,-0.608083265,0.818267931,1.12932,-0.0873574268
2,-1.41857576,1.58413261,-1.105874,-0.291541449,2.05681264,1.2142693
2,1.29402284,-1.42478748,-0.92107751,0.401440227,1.39743548,1.21605322
3,2.49652309,-1.97773417,-1.05720755,0.112058418,1.22892335,2.39806954
3,2.88465668,0.962059362,0.551161595,-0.856004361,0.398828503,2.19648289
3,2.31192269,1.89878407,1.07451352,-0.10070079,0.263554785,2.31670757
2,1.41781239,1.26781872,1.29117806,-0.151961711,0.513457528,1.34400806
1,1.11491562,-0.262936396,-1.0595192,-0.643828509,0.726193061,-0.131112321
3,-2.15384484,-2.3731618,1.17831907,-0.0932525097,1.64132362,2.12739583
1,0.85903584,-0.653345545,-0.928358832,0.0259400578,1.12201806,0.0480513969
1,1.05294654,0.20462562,0.841730228,-0.824578267,0.0372370976,-0.150213481
2,1.4798849,-0.53148337,-0.720861851,-0.727779992,0.721013034,1.17576706
2,2.03304005,0.0218648145,-0.286457503,-1.11357271,0.922996276,1.46485831
2,0.496503618,-1.92454761,-0.270801347,0.837125338,1.27917107,1.15059043
2,1.36197038,-1.4380071,-0.734311546,-0.254166017,0.790830567,1.01743704
1,0.0909901692,-1.08578035,-0.831403074,0.866669469,1.13041823,0.0102649787
2,-0.117336244,-2.31400321,0.472632118,0.736951654,1.08332586,0.807866868
3,1.29989335,2.52282198,0.735651177,0.617405813,-0.0416538373,2.37300784
1,0.640605416,0.619999841,0.784738851,0.421611009,-0.0957300541,0.0176589887
2,-1.29651498,-1.42367149,1.19696941,-0.0537001719,1.44156243,1.05836524
2,-1.66160031,-1.35543331,0.952104683,-0.299770325,1.68997756,1.10358668
2,-2.26105764,0.000217558996,0.524486692,-1.07952209,1.71182236,1.29719644
2,-1.61513305,-0.586016481,0.517922537,-0.421207246,2.07978977,1.09533244
2,1.75948976,0.579009694,0.927677566,-0.838313148,0.711459004,0.943306592
1,0.620754261,0.978967552,0.804864232,0.11630874,-0.00164636665,-0.151642921
3,-3.02676528,0.599207071,-0.649942335,-0.737015509,2.09279618,1.98246094
1,0.00941263768,-1.04036863,0.0690232433,1.06954751,1.22792273,-0.145903722
3,-2.1328852,2.00398029,-0.95444172,0.0370462126,1.99458058,1.996382
2,0.24118081,2.04472326,0.370371735,0.994983686,-0.00546535294,0.673924144
2,-0.84190241,-1.78744186,1.03187174,0.874271108,1.12156368,0.972528031
3,-1.74652096,-2.58811041,1.00100578,0.688668688,1.96072724,2.21864804
1,0.416103632,-0.692750645,-0.818088886,0.455259058,0.853222686,0.176968482
2,-1.25503287,1.10043337,-0.578337432,0.378199264,2.51320628,1.01386451
2,0.977060971,1.86440208,0.697350013,0.683881505,-0.0760466276,0.640236386
2,0.205997937,1.83828585,0.145051071,1.17608861,-0.00349237271,0.983333406
2,-1.82841689,-1.50258351,1.02993382,-0.124061848,1.20879161,0.903697181
3,2.81895394,0.688503787,0.659760881,-1.09788399,0.365401307,2.17280165
2,-0.559070672,-2.00483334,0.789253698,0.934186676,1.54139675,0.930221169
3,3.15109165,0.495264406,0.779448879,-1.0469864,0.55878995,2.39309448
2,-1.78227726,0.314448744,-0.445459363,-0.81153948,2.02637401,1.27437451
3,1.08141859,-2.61465468,-0.462395865,0.503960798,1.32593366,2.32926716
3,3.17183786,0.137336895,-0.0850741924,-1.05226399,0.755573955,2.02310194
1,0.858520666,0.466043935,0.906358638,-0.406751893,0.00119051345,-0.266484214
2,0.111935862,-2.20675974,-0.176583165,1.08226376,1.15078968,0.981095369
1,0.132563724,-0.669269109,-0.790873734,0.815310865,1.19238699,-0.144539686
1,1.20328248,-0.017070419,-0.230510322,-1.00384739,0.591716278,0.255214986
3,-3.37526392,-0.429229771,0.239545847,-0.860606142,1.97879092,1.76996656
1,0.0330482556,-1.18280245,0.274345306,1.05799969,1.26354407,-0.230719114
1,0.948750507,-0.537947119,-0.786319891,-0.316333738,0.888209473,0.0902917968
3,-2.05209796,2.14794304,-0.754026595,-0.596551544,2.32670236,1.95523258
2,1.00693228,-1.78621784,-0.952803976,0.138035028,0.808130827,0.928868234
3,-2.35466897,-1.93945157,0.886649547,-0.426893736,1.52736416,2.01175623
3,-2.85441099,-0.532248411,0.50169163,-0.779210007,1.84743737,2.18135158
3,2.68494988,-0.884966335,-0.763052309,-0.68581218,0.812977616,2.14240801
2,1.40667866,-1.0050155,-0.80646029,-0.494665356,1.04222217,1.14608375
2,-2.0925787,0.191925757,0.196341918,-1.20665411,1.7384782,1.43630091
3,0.418346027,-2.83112231,-0.216300428,0.607823763,0.737763905,2.00507828
2,0.874024011,1.76970981,0.670903497,0.225326599,0.215067195,1.33044964
1,0.226938889,-1.09880867,-0.492143553,0.606216755,1.29774194,0.00446849517
1,1.31409243,-0.547989377,-0.558687493,-0.712098207,0.711663303,0.462832188
1,0.928444162,0.280678037,0.496965472,-0.824045213,0.633125948,0.0926247375
3,-2.03013739,2.25191007,-0.653199502,0.291119775,2.17948158,1.8144587
2,1.94389138,0.170070539,-0.556757847,-0.905547693,0.64321407,1.28418554
3,2.62929088,-1.2016302,-0.831858987,-0.538542754,0.43382609,2.23339575
2,0.575799645,-1.6311047,-0.811472184,0.675734264,1.15064111,0.941169575
2,-2.18811391,0.616506748,-0.197009091,-0.780696615,2.03247802,1.17533805
2,1.30844153,1.56354016,1.0857114,0.154112469,0.106872556,1.06543295
1,0.785397932,-0.696570172,-1.0159878,0.294158754,0.993140606,0.162299437
1,-0.488919498,-0.743074078,0.80523124,0.449503152,1.28536151,0.242254013
3,-2.59710087,1.89900012,-1.02165636,0.211650429,2.07396459,2.2412492
2,1.41309081,-1.27345691,-0.900830433,-0.0927749318,1.00404149,1.03808296
3,-2.75962493,-1.15457359,0.859674182,-0.795389301,2.09268898,1.97848584
2,-2.10419267,-0.413185602,0.484899543,-1.11662056,1.39776922,1.3344417
1,0.278787862,0.887534185,0.85791189,0.384178238,0.465415337,0.161254655
3,1.18687352,3.01746088,0.897845218,0.712113358,0.164156218,2.25710172
3,-1.55147738,-2.52592942,0.711944039,0.318199815,1.73038762,2.43061688
1,0.583750934,-0.424112484,-1.04841447,-0.450455318,1.25958429,-0.152515997
"""]
if __name__ == "__main__":
    main()
