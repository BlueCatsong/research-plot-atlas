"""t-SNE 特征分布  /  t-SNE embedding   ·   tsne
高维特征可视化
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_tsne.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   spectrum   ·   首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。
  02  重叠类别   /   prism   ·   首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。
  03  非线性环簇   /   ember   ·   首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。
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
        "h": [
            "Class",
            "Speed",
            "Load",
            "Current",
            "Motion",
            "Force",
            "Torque",
            "TSNE_1",
            "TSNE_2",
        ],
        "note": "首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。",
        "palette": "spectrum",
        "rows": 264,
        "cols": 9,
        "seed": 680502066,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": [
            "Class",
            "Speed",
            "Load",
            "Current",
            "Motion",
            "Force",
            "Torque",
            "TSNE_1",
            "TSNE_2",
        ],
        "note": "首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。",
        "palette": "prism",
        "rows": 324,
        "cols": 9,
        "seed": 830927496,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": [
            "Class",
            "Speed",
            "Load",
            "Current",
            "Motion",
            "Force",
            "Torque",
            "TSNE_1",
            "TSNE_2",
        ],
        "note": "首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。",
        "palette": "ember",
        "rows": 360,
        "cols": 9,
        "seed": 1182908958,
    },
]
KEY = "tsne"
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
SAMPLES = ["""Class,Speed,Load,Current,Motion,Force,Torque,TSNE_1,TSNE_2
2,0.599470939,-0.499782475,-1.88082998,0.347446882,0.197749553,1.28752638,19.7883682,13.0151415
2,1.35476812,-0.783972217,-2.27975975,0.629104241,0.0470742186,1.5960075,18.9479866,12.1808958
2,1.54388819,-0.487570676,-2.04495792,-0.683368835,0.269508579,1.06499648,21.5630817,12.2230625
3,0.23152478,0.920093056,-0.278226293,-1.11576546,1.34842719,-0.518426467,2.09965587,-20.8788662
1,-1.1827475,-0.654867725,2.46936699,-0.13734259,1.11684669,-0.533719018,-20.1097488,4.87859964
3,-1.13802225,1.06648617,-0.318638808,-1.73870186,0.0410208858,-1.54052427,6.61121273,-23.0628338
3,0.715183803,2.34252131,0.440593455,-0.915853624,1.05064711,-0.473020507,0.691636503,-24.1404018
3,-0.70374305,1.53078103,0.0427056665,-0.158493186,0.171601333,-0.396139398,-1.03765118,-19.8506527
1,-1.6809448,-2.14499151,1.13395379,-0.470401854,1.28940331,0.701806655,-25.5917358,6.42361784
2,2.62719229,0.347410407,-2.47170541,2.35498547,-0.817160909,1.03344697,16.632803,16.0784302
1,-2.90692877,-1.04701068,2.73970404,1.54537928,0.360138338,-0.581225644,-16.6425037,6.65481329
2,2.7603014,-0.57807203,-2.82228836,1.15007823,1.39548296,1.48841266,20.7885799,7.21243906
2,0.565442526,1.07660109,-1.61403418,1.97687226,-1.20536345,1.5029163,17.8530731,14.5531015
3,-0.509045095,0.856131827,0.536798352,-0.0605138479,0.728393889,-1.08603113,-0.342435241,-19.6974831
1,-2.68137994,0.427882856,2.85196093,0.00801713102,0.947707245,0.967811273,-22.9093475,1.77292788
3,0.581447012,2.0530057,0.598847166,-1.98999033,0.393838422,-2.35201321,5.03042555,-27.4054947
2,1.00818902,-0.0257727059,-2.42363516,0.789387835,0.126253226,0.74879885,20.1217346,12.3531179
1,-2.90572353,-1.58044492,2.96689967,-0.569801615,1.15226526,1.31533235,-23.9971237,4.33884811
3,0.941949064,3.47759794,-0.528350796,-0.546783013,0.911849655,-1.47000133,-1.03432298,-26.996418
1,-1.43020786,0.737065125,3.10629519,0.248507205,0.918567004,0.672510575,-22.4230042,1.22027826
1,-2.99736174,-1.80728208,1.7410429,0.9707572,1.86500922,0.328886924,-17.8696938,1.10386932
1,-2.51375212,-0.645114489,1.63119376,0.825104807,0.915682642,0.648932534,-19.4064064,0.948911428
1,-3.17149672,-1.14104986,2.22297419,-0.693894753,1.11557826,0.803864876,-24.1510868,4.41989946
1,-2.34827404,-1.44218252,2.11486798,1.6093219,0.703368185,-1.48591046,-17.3954296,6.33926725
2,2.24188832,-0.983518698,-1.08177824,1.09572894,-0.207747393,-0.531758711,12.8653955,12.1249304
2,2.14793274,-0.49394248,-1.17411733,0.792192323,0.985524108,0.406458992,14.760828,5.30625916
1,-2.11325565,-1.45655652,1.41105168,1.19450665,1.23093327,1.74799552,-21.6590214,-1.270239
3,-0.365879393,1.48947188,-0.317958428,-1.72718756,1.89385172,-0.400495091,4.18112516,-21.1334038
1,-1.67340761,-2.28707918,1.0239043,-0.340908834,1.0841477,-0.167182934,-25.4917011,6.88520098
2,1.99619005,-0.990217879,-2.14203831,0.605597197,-0.863571645,1.24020108,17.0692787,11.2926121
1,-2.99464974,-0.389232652,3.02282198,0.557588095,1.43948142,1.34491911,-23.3160419,1.90114772
2,2.18632533,-0.58624665,-0.145193855,0.810973397,-1.02422863,1.48678096,11.0474405,9.67585087
1,-1.39488419,-0.745298203,1.73727775,-0.704249568,0.521008621,-0.688536845,-19.9211464,4.07940006
3,-0.711812227,3.34290373,0.513331271,-2.03576061,0.591086864,0.00758481722,1.85362339,-27.9551182
1,-1.26477132,-1.2675884,2.01534403,0.12676557,1.26505451,-1.90360474,-18.5999832,6.29663706
3,1.16151677,1.91585938,-0.000702759619,-0.614829527,0.686018724,-1.50614973,-0.257336289,-24.0349445
2,2.29645671,-0.911960311,-2.61003871,-1.53883981,-1.04530503,1.58324658,23.1329136,11.7334919
2,2.90038159,-0.243764642,-2.83746017,0.0346613675,-0.284155364,1.32480976,19.6504593,8.114151
2,1.72652555,-1.3259792,-2.49055765,0.908213748,0.0477407567,2.00571804,17.6921787,10.6796627
1,-1.76801978,-0.267649942,1.32433806,0.803390279,1.03712326,1.26991538,-20.9051056,-0.631052375
3,-0.384083752,1.60790443,0.304200799,-0.832849475,0.633037631,-0.22613613,-0.766476274,-20.9144287
1,-1.3714211,0.0637272012,1.26396059,-0.528658562,0.673312604,-0.100230527,-19.9609871,2.76870537
3,-1.03010468,1.69885483,-1.25853774,-1.42345841,0.96943481,-1.70197428,5.03421116,-22.7847805
1,-0.349437738,-0.428716237,2.16456491,-1.39254664,-0.0382940835,1.77083023,-24.6313286,0.104918472
2,3.00301312,-0.969243617,-0.688804662,0.385201742,-1.19586201,1.34316298,11.7283592,9.30666161
3,1.21985059,2.43779232,-0.0730522157,-1.63212087,-0.0703708472,-0.859351412,0.334807992,-25.3998375
2,0.976201581,-0.30997348,-2.21765391,-0.651566879,-2.07896323,-0.415978714,23.2078266,13.1738844
1,-1.51467627,-1.3497258,0.532686811,1.10486696,1.77314057,-1.02022384,-15.9332314,5.06263018
2,1.68876554,-1.53465467,-1.70180239,1.0154179,1.39706752,0.316755437,16.3508129,4.82681799
3,1.18461226,2.2118381,-0.32618906,-0.717426768,1.2552601,1.06931762,1.46996617,-22.0898819
2,1.84495224,-0.0910657831,-2.24633412,0.419598214,-0.0448035927,0.467896159,20.251215,11.5692997
1,-1.99633011,-0.965974828,1.99233931,-0.813282865,0.577662441,-0.130823183,-20.9791069,4.16521549
1,-1.20042005,-0.272504691,2.12239454,-0.440811206,1.00842455,1.33510534,-22.4205532,0.324947238
3,0.577408935,3.35076649,-0.336492774,0.329079701,0.0501423993,-0.81476854,-1.58807862,-27.1959229
3,0.111652387,2.13256209,1.16327858,-0.128017813,1.132927,-1.21834386,-2.49846673,-23.8961372
3,0.894590171,2.92996707,-0.757992088,-1.25375512,0.509286854,-0.436459407,0.562722385,-26.5906754
2,2.37223687,-1.5206988,-0.937854956,0.191811175,0.366203827,0.579072808,13.6547289,6.639009
2,1.4164506,-0.970308549,-1.76562025,1.36584022,-0.383579918,1.43908233,17.3053417,12.1676655
2,2.43480787,-1.5425801,-2.07936234,1.09861174,-0.562285832,1.7898855,16.8222466,9.57271099
2,1.83339024,-0.242323651,-1.80049234,0.635398174,2.07782329,0.473805338,15.2711697,4.27189207
2,1.21468344,0.269948419,-2.4017881,1.71920888,-0.16789049,-0.126134263,19.2184486,14.9411068
3,0.412960495,2.82061725,1.21303039,-0.939488645,0.383343038,-1.30137182,-1.90309405,-24.3908882
1,-0.207342169,-0.433918063,1.50003433,0.532375948,1.73686777,0.734952552,-20.9397812,0.326971352
2,2.60359108,-0.336103597,0.117693472,2.07482656,-0.387190495,1.45758065,10.4459677,10.0677681
3,0.836960446,1.27830039,-0.203776361,-1.45769245,1.51104726,0.270107343,2.23773861,-21.6533623
1,-3.20030107,-2.01320766,2.00548736,-0.661490726,1.81055521,-0.0698142698,-24.2659073,5.67327499
1,-1.82322053,-1.0770014,0.347491639,0.748554101,0.629910585,1.38345434,-21.3381081,-1.55274355
2,2.16520973,0.148897701,-1.63189148,0.933911849,-0.122658071,1.39813435,19.0539455,10.7410421
1,-2.83461077,-0.45113494,1.68138436,-0.342136748,3.10095726,0.14225928,-17.4216652,-0.189059094
3,1.28428056,1.89344602,1.04944967,0.128505761,0.236663509,-0.388651115,-1.87506688,-22.7280121
3,-1.17511577,1.68886916,0.788313353,-1.6109958,1.08513336,-1.25074045,6.57719183,-25.0657845
3,0.964826487,1.7570814,-0.0243756014,-2.16268071,0.944892507,-0.0557707574,2.43013954,-22.2788448
3,0.795546656,2.85304368,-0.691999384,0.562639776,0.651216099,-1.10001597,-1.62217999,-26.9891701
3,-0.767940605,2.10211317,0.189610193,-1.70694852,1.23911878,-1.68730622,5.48268414,-24.8461914
3,-0.325521837,2.44311859,-0.281121963,-1.45245431,1.46690566,-0.973893334,3.62681961,-24.4232521
3,0.7655357,1.7427721,-0.58168349,-2.08087548,1.45608011,-0.612567224,2.92733479,-22.2588654
1,-1.25804989,-0.279820843,1.8886289,0.977379624,0.88558893,-0.95571322,-18.8150024,5.39183617
1,-2.0840252,-0.266281082,1.69581546,-0.786074575,0.285412425,-0.926973439,-19.4689617,3.72275805
2,1.56288799,-2.43959977,-1.70645201,0.678689272,0.494885129,0.383075502,16.9797325,4.65348148
1,-2.09740794,0.766888481,1.43343766,0.473454964,1.88077081,0.777286376,-19.3759193,-0.533094525
3,0.493337433,2.13636371,1.14596657,-1.02751322,1.74819962,-1.90448024,3.10483456,-26.7628632
3,2.26741173,2.89705316,0.421283853,-1.77381587,0.684210165,-0.821065999,0.448375195,-25.6476898
3,0.317929235,3.00431477,0.320631454,-0.359217207,2.21155307,-1.15766682,-3.11022735,-25.9747753
3,-1.08059983,2.65915433,0.834303831,-0.349780117,0.930563416,-0.492997006,-3.27626896,-20.3028946
3,1.18777261,0.916125489,1.43461087,0.0589218324,2.78151114,-1.01306195,-4.10097027,-23.5462513
3,0.425736287,1.97049959,-0.577226766,-1.19838005,1.10237022,-0.940453118,2.41356659,-23.7278805
3,0.847678253,1.15210961,0.320648759,-1.04686077,1.07582519,-0.861368506,0.328173965,-22.438385
2,2.55592318,-1.26399516,-1.61170791,1.86709196,0.48196857,1.97211603,16.7748871,7.86028385
1,-3.52091222,-0.184053373,2.19559605,-2.80199585,0.316623748,-0.914057233,-14.9932575,0.163528085
3,-0.037191307,2.496693,-0.501691618,-0.588477835,2.01793148,-1.2882216,2.06442189,-24.9608898
3,-1.54109319,1.65088392,0.633929934,-1.00283531,1.03313668,-1.92892612,7.27643871,-24.8551216
2,2.72907401,-1.0952448,-1.28032863,0.959403188,0.474043028,1.26279436,15.7127705,7.2477088
2,2.8310835,-0.788451402,-2.2403917,0.26908199,0.253224796,1.75479805,19.2225342,7.70716763
1,-2.69057505,-1.4911195,2.65098423,-0.739441513,1.37647364,0.195217022,-23.344305,5.38965368
2,1.56852374,-1.28872306,-2.6131264,-0.866511726,-1.02822063,1.0592779,23.0544472,11.8978062
2,1.25719822,-1.28495883,-1.08846484,1.54244889,-0.133030982,-0.78667494,13.071125,12.8368874
1,-2.929796,0.28834637,0.713800204,0.163680296,1.56155955,-0.982576506,-16.1376801,1.99210131
3,-1.41964445,1.22307937,0.0344445975,-0.280116847,0.90451655,-0.430924426,-1.14334428,-19.0461292
1,-0.873160932,-1.81710055,1.81857068,-1.4268824,0.150081396,1.06825457,-24.9614258,0.350525022
3,0.483458534,2.14875067,0.298993558,-1.27634954,-0.0280174471,-1.22412689,-0.10534846,-24.9187031
1,-2.9083181,-0.578029921,2.63270174,0.212683866,1.00650536,-0.574772978,-17.8686466,4.2802372
2,1.95158786,-0.610398051,-2.05419525,0.618455417,0.242506748,1.80912134,18.6223869,11.2503662
2,1.98620612,-1.37744381,-0.379985103,0.795312831,-1.21327548,1.70616385,11.2015676,9.60234356
1,-1.95695177,-2.15062309,2.6694876,-0.136295451,2.12735086,0.188821864,-22.9172611,7.17819786
1,-1.90887069,-0.20085869,0.749107558,0.357225392,2.23941453,0.366605798,-18.7867432,-0.326393902
2,2.22724699,-1.40972017,-2.58808338,1.07735706,-0.887302864,1.45381287,16.6595268,10.3886757
1,-2.41918442,-0.830949107,1.91844999,-0.965971666,1.16075314,-0.0937621685,-20.8427124,3.87514329
2,1.97565243,-0.45641254,-0.625465716,0.92199301,1.04078274,1.08041776,14.2822113,5.33463526
1,-1.18300714,-1.19472475,1.89282426,0.620805101,0.615550037,-0.23222211,-19.7499294,6.0327034
2,2.31110112,-0.371014513,-1.98810072,1.66800583,-0.0330040778,0.72130438,18.8807487,9.68280315
2,3.42688852,-1.10059695,-1.41696107,1.14658762,-1.8163085,1.1976776,12.2884722,9.2106657
1,-2.26981516,-1.12260215,1.63896151,0.839856921,1.77025193,0.842868744,-19.0976219,0.58142066
2,1.85293076,-0.450510769,-1.43820789,0.751452609,-0.315586914,1.20752175,18.1554832,11.802146
1,-1.21050212,-0.453569528,2.45513405,1.6173522,2.2509942,-0.166304519,-18.4833698,-2.1547184
1,-1.05267422,-2.5380973,2.96463154,-0.113696219,0.220883422,-0.870766461,-19.7759628,8.13683796
2,2.07648929,-1.55921685,-2.62101594,1.05020329,-0.404241477,0.419489916,14.9876471,11.0568581
1,-2.01404468,-0.602504107,2.17495827,0.199301502,0.499578078,0.449000113,-21.8856487,3.14405656
1,-1.25794215,-0.427859633,2.5175345,0.76203264,1.41357785,0.621391898,-21.2813683,0.815064728
1,-1.90755449,-0.667073766,2.22329213,-0.0945889227,0.699960857,-0.0977512135,-21.2628136,3.67322731
3,-1.44004934,1.29724572,-0.690752452,0.500523423,1.43214688,-1.52171737,-0.163190633,-17.9934006
1,-2.10270766,-1.38314772,2.02093493,0.149921378,0.525878187,0.269802707,-22.082407,4.0626545
1,-2.94380127,-1.55716221,1.68363644,-0.221174496,1.04979279,0.968510261,-24.8236141,4.01306486
3,0.234133681,2.03914315,-0.909455035,-1.23683694,0.523120637,-1.42337792,3.0741179,-23.5426216
2,2.26809797,-0.34598986,-3.26732239,1.57388242,-0.981763581,0.815979479,16.3870621,15.7533674
3,0.357923607,2.70417063,-0.0198095592,0.0778033726,1.02236973,-1.21659303,-1.74782145,-26.0695858
3,0.173084695,1.41012198,0.481127819,-0.7199664,0.973993314,-0.295397315,-0.428153157,-21.5279598
1,-3.36323371,-0.993154199,0.764240763,-0.465961207,2.08433139,-1.16851074,-15.2565107,1.91097081
1,-0.493037328,-1.64828339,3.42120859,1.2171545,0.648405926,0.258293054,-20.4523468,8.97550678
1,-1.13994625,-1.8852345,1.84029403,0.634514172,0.494805036,-0.866265375,-19.4343891,6.79769135
1,-1.89635842,-1.87292894,2.42764786,1.21824866,1.15343056,-0.272827472,-20.4605618,7.32211065
3,-1.43894358,2.5044421,0.0115831981,-0.509474775,0.431990455,-0.570864182,-2.36223459,-19.1835823
2,1.54110399,-0.686854758,-2.11708311,0.948225471,0.469169159,-0.00363135348,20.4685192,11.2769585
3,-1.84161552,2.33306166,0.702915216,-2.52014938,1.1435976,-1.34649787,6.87841797,-25.8254547
3,0.183612266,3.12392255,0.0813252669,-1.13831421,0.174864988,0.321811793,1.27657831,-27.5199585
1,-2.65245126,-0.999832747,3.52245623,1.23042335,-0.0252650101,0.208536525,-16.1976871,7.60765219
3,-0.475406324,1.6970364,-0.21729148,-1.44422969,-0.380897309,-1.85155805,7.1222167,-23.0371552
1,-2.58726101,-0.66406099,3.96523883,0.51100749,0.398833869,0.268809191,-16.1028366,7.80203438
2,2.34731656,0.14321739,-2.43401358,2.24788161,1.29626853,0.884004792,21.3849754,6.93397951
2,0.762629973,-1.70082754,-0.186864354,0.0937003372,-0.039275757,-0.741711715,11.682744,6.3902359
3,0.153685038,1.55907832,0.869487274,-0.970641463,0.238115149,-0.267408561,-0.948228478,-21.7389488
2,2.08311367,-2.13529519,-3.07369078,1.3052441,-0.252969269,0.576399953,14.8609123,10.8173847
3,-0.181500978,1.54570374,-0.374312587,0.211100634,0.73940269,-1.21034845,0.618006289,-19.2637119
2,1.07657824,-0.906680219,-0.733056822,1.65587679,0.235472169,1.27291604,16.1111832,13.3055716
1,-2.37254308,-0.339201548,1.74459143,0.737534351,1.43377567,-0.578712849,-17.8848839,2.74672294
1,-2.98442499,-0.212667865,1.23858444,-1.03258191,1.54198825,-1.08636352,-15.6788969,1.58718204
2,0.896428069,-0.580720351,-2.04439152,0.606051803,1.03514637,1.87910803,20.1913433,13.5191383
3,-0.266904905,1.92260434,-0.142000529,-1.50745627,1.42219614,-1.67054282,4.79696894,-24.7102623
1,-2.97654872,-3.0226648,2.9065477,0.356404475,-1.20719619,-1.04366247,-18.2756672,8.68675137
2,1.27364681,-0.940809264,-1.98248021,0.663709857,-0.977215753,0.53204382,16.4867439,12.52878
1,-2.04332053,-1.66972475,1.77082891,-0.0416413317,1.33573487,1.15800764,-24.910017,3.28133416
3,-0.340386284,1.99751587,-1.44297252,-2.12720164,1.94322556,-0.394506722,4.58892298,-21.2716675
1,-1.45669105,-1.3063278,2.37526365,0.927847099,0.406539532,-1.82205204,-18.2936592,6.61523867
1,-3.56850917,0.0651729694,1.21480224,0.252183664,0.0993842346,-0.5829254,-16.3856964,3.06771564
1,-2.32050125,-2.37461685,3.50194702,0.395923021,0.954458961,0.309095433,-21.8871536,7.67423487
2,1.87665373,-1.79128461,-1.63534847,1.30734104,0.00148454364,1.26630908,16.2245312,9.55267906
2,1.15231333,-0.371749431,-2.62353944,0.681884897,-1.00434018,2.28831692,18.5807152,13.3892212
1,-2.51702599,-0.366104435,2.77756975,-0.187199205,1.20920971,0.135478524,-22.0678902,2.73528051
3,0.241034107,1.53282049,-0.197223067,-1.51116852,0.635187586,-2.66593942,5.38540554,-27.2759342
3,-0.581911397,1.50155466,0.608952972,0.186661945,1.66708409,0.227681123,-2.37236118,-20.5977345
1,-3.70354651,-1.28603344,1.28922224,1.07049693,0.515370206,-0.574801818,-16.4373264,3.61703515
2,0.78105259,-0.24862354,-1.08402827,0.898387461,-0.671457573,0.647188723,16.9830456,13.5626574
1,-2.55644375,-1.59850785,1.82763368,0.272090499,1.33683987,-1.13035648,-17.3374271,5.01868248
3,-0.294723518,2.66067617,0.590187406,-0.333843032,1.89236807,-0.113077663,-3.16234803,-21.2263031
3,-2.11416,2.70917987,-1.04593826,-0.612440684,1.98104603,-0.0996529301,-2.22348642,-17.7830715
3,0.38189468,1.90431183,0.271273821,-1.88999224,1.74118147,-1.9640815,4.55043554,-26.2855701
2,2.34356375,-1.60768194,-2.64900144,0.791786854,0.56057368,1.01845638,20.2420483,8.88290882
3,-0.312733892,1.57688435,0.946564361,-1.69366198,1.5735782,-1.37811877,5.65773773,-25.6043797
1,-2.48062964,-1.29104916,3.26360544,-0.958365447,0.984037034,0.25719302,-22.9597912,5.306777
2,1.27283458,-1.62848151,-2.07609985,1.37604218,-0.897434761,-0.316651218,14.1017256,12.6782637
1,-3.65594623,-2.23529119,0.659730819,-0.570161838,2.08784423,-0.617940314,-14.5910101,2.23572135
1,-1.79736347,-1.94384466,2.91843956,-0.90173102,2.04840045,0.204624476,-23.2684097,6.99946117
1,-2.24398801,-2.1817568,2.40209724,-1.24762248,1.29521476,-1.5178906,-23.3092785,8.54049015
2,2.94994725,-1.03578433,-1.35413446,0.736082722,1.37890858,-0.0333274291,15.315587,5.20506859
2,2.57039466,-0.801261075,-2.39716144,1.23904983,-0.551299283,1.51511606,17.7998676,9.48661709
3,0.31763506,2.55350437,0.676881209,-0.476603807,1.02863704,-1.94726629,-2.0343678,-24.900034
2,3.97190008,-1.34961248,-2.29621996,-0.209253059,0.0579283946,2.13943006,18.8180199,6.4461422
2,1.11231876,-1.20663816,-0.726843911,1.84782402,-1.2250446,0.277531232,13.9425154,13.6086855
3,-0.861713386,2.77259037,-0.780853182,-1.33680931,0.941062761,-1.19306343,4.2009902,-23.7682247
3,0.240547034,0.981505054,-1.19983307,-1.5551638,1.37313714,-0.0418000634,3.08787966,-20.9528713
1,-2.07413997,-1.8101267,1.99640305,0.464500129,1.72135477,0.0376199712,-21.2615833,6.89138174
1,-1.64133821,-0.511209641,1.75751463,-0.857367586,1.55180573,-0.285451294,-20.2420959,3.02959108
3,0.943614759,1.41522505,-1.4911215,0.151684523,1.39182709,-0.462630833,2.12382126,-18.8603649
3,-0.343051804,2.55433155,0.0788223944,-1.83663916,1.29061918,-1.17582855,4.20428514,-24.9319878
3,-0.619572801,1.6215528,-0.117665787,-1.99439396,0.625078819,-0.78811701,5.69196177,-23.6798134
3,-0.357354957,1.29523189,-0.16993822,-0.798571375,1.09751506,-0.925412691,0.868890584,-20.386755
3,0.37890698,4.52903248,1.11825687,-1.05819015,2.1697577,-1.50912179,-3.93954444,-26.6456356
3,-1.3964128,2.04604185,-0.254048522,-0.410873656,1.0744354,-0.741636626,-1.71298754,-18.8106518
2,3.64769358,-1.19364832,-1.44093311,1.86058132,0.027823692,0.88380448,14.708849,8.15704536
2,2.67598582,-0.32570591,-2.88703843,2.40018767,-1.18322336,0.69593005,16.4276619,16.0225391
1,-1.03983135,-0.463517292,1.97427264,-0.228178585,1.14760464,0.326888781,-20.9738007,1.86212826
1,-0.828517782,-2.75078303,1.06622236,-0.389950346,1.97778068,-0.724002394,-25.4271736,7.56435394
2,3.05648337,-1.67406286,-2.75849948,0.395439886,-1.16806701,-0.934600952,13.5852928,10.9166126
2,3.24625688,-1.43837026,-1.72652211,1.18668589,0.302214606,0.472229231,14.5352392,8.05665684
3,0.0360498916,2.40631026,0.907561189,-0.544247357,0.393051507,-1.00023565,-2.04360843,-23.9482765
1,-2.58609531,-0.980153445,2.45378722,0.573691373,0.727843694,-0.861994492,-17.6109848,5.14227247
1,-1.01009883,0.201018003,1.43938901,-0.544849649,2.03430105,-0.16840771,-20.100853,1.94476688
2,3.36654128,-2.49736018,-2.67021875,1.77054717,-0.554402803,0.604602477,14.3338633,9.97434521
2,3.25613237,-0.0812390064,-1.82365632,1.00739345,-0.202594129,1.55331586,18.585022,8.43023682
1,-2.39083252,-0.366454417,1.81991825,0.46714343,1.53743088,0.165287452,-18.7360649,1.60450482
3,-0.613820835,1.25929422,0.717785721,-0.924093941,0.616558836,-0.179686106,-0.975087166,-20.8436108
3,0.99610078,1.66357905,-1.19165568,-1.40981126,-0.232760507,0.178900447,1.54259682,-23.0296154
2,1.46300183,-1.17851147,-1.29514924,-0.202866877,0.0770524187,-0.0458937455,12.4821396,6.51008511
2,2.39602975,-1.23950265,-1.38041119,1.56765527,-0.332311694,-0.283626473,13.0597887,12.1452971
3,0.920028537,3.54613653,-0.26881546,-1.19363257,2.42805579,-1.80763231,-3.40306544,-26.860384
3,-0.0864258237,2.28150421,-0.347334959,-1.10215657,1.31047253,-0.721094443,2.685426,-24.2193928
1,-2.36435733,-1.79296882,2.92526195,-0.222630833,0.429595773,-0.170545143,-22.0639915,5.99036407
3,-0.852124041,3.44668584,0.493379271,-0.188385797,1.26392285,-1.33554217,-4.10728407,-21.2501049
1,-1.29246653,-0.639814918,1.77120011,0.489503426,1.30192588,1.74502461,-21.6573296,-0.347540498
2,1.77208453,-1.54972871,-2.03955967,0.567716364,0.11958854,1.70799768,17.5212669,10.430171
2,1.6194363,-1.00431032,-1.42154958,2.04094561,-0.940104837,0.173826909,13.9062233,13.3659687
3,-0.55530702,1.92223971,0.479823306,-0.513446776,-0.234224956,-2.29582034,7.78838348,-23.1889572
3,-0.1110158,0.116555198,-0.72180418,-1.87875494,3.08199765,-0.920020541,4.59113646,-20.0444927
2,1.89597468,-2.90256805,-1.97977839,1.1716547,-0.445450771,2.19079254,15.7121925,9.85201073
1,-3.56411648,-1.73083386,1.44149744,-0.421598659,1.5182456,0.869630089,-25.1117153,4.58455896
1,-2.39251872,-1.5147007,2.39574202,0.0338702295,-0.183200933,-1.05859883,-18.351738,7.67860556
1,-2.20352988,-0.565293299,2.38341735,-0.188696855,0.0482007641,0.636705891,-22.4597454,3.22248077
3,-0.6652152,1.84426045,-0.183488273,-0.558959565,0.971359715,-1.15084806,0.44319737,-20.0556221
2,2.49029597,0.401839229,-1.7403253,0.823489798,-0.618490171,0.997333444,19.3405952,10.434042
1,-2.73226623,-1.26531456,2.63369077,-0.588094225,0.489224598,0.0103927091,-22.4207363,5.05533218
3,0.494259777,3.30268331,-0.172706422,-1.34929381,1.41867763,-0.154532083,1.119012,-26.8229942
2,2.98609631,-1.32076384,-1.33522835,0.712005849,-0.271120839,0.293333598,13.892684,8.19417286
3,-0.89965436,1.61078647,1.30955929,-0.929370617,1.05097229,-2.06167128,7.42297602,-24.9284515
2,1.32059381,-0.198074205,-1.5474473,1.13330878,-0.882320799,1.68325431,17.7894268,13.2567596
3,0.751384097,3.64111383,-1.46869056,-0.741116402,1.1588009,-0.403634953,-0.0749973506,-27.3752365
3,0.663703839,2.33825083,-0.462426485,-0.817530796,1.47575473,-0.789065722,1.67846191,-24.338871
3,0.109950072,-0.00357356325,-1.8902607,-0.715846788,1.14215609,-2.27819675,3.87065434,-18.679224
1,-1.00297292,-1.2679123,2.07490677,-0.263913513,0.902300079,-0.553904872,-20.2082844,5.43738461
1,-2.28724443,-2.00753796,2.11011004,0.2292432,0.860968851,1.41819718,-24.9853401,3.08081365
2,2.53770001,-0.350306064,-1.2673896,0.613785458,0.932784066,0.938219987,14.8399658,5.6215992
3,0.233186703,1.47461218,-0.255485116,-0.103615055,1.02888697,-1.24013269,0.945478201,-19.5867786
2,0.573430629,-0.601370921,-2.52692028,0.499035501,0.246817505,1.30726215,20.1180782,12.9612579
3,-1.05040902,1.83485287,-0.457848467,-2.02910502,2.32941612,-0.349705705,4.7387619,-21.03269
3,1.73199741,1.55683853,0.0588181829,-0.836190937,1.60009832,-1.72837436,-0.220823765,-23.6606026
2,1.13599402,-0.968489154,-1.57727862,0.995471091,0.0851314747,1.10303786,17.6318054,12.4834213
3,0.258125336,2.34905225,0.696194031,-1.834927,1.47743467,-0.894940971,3.65751481,-25.7016811
1,-2.96934613,-0.834011344,1.43743213,0.196764937,1.38177524,-0.254675327,-17.4822636,2.33072066
2,2.76371915,-1.78555881,-1.9653022,1.47305784,0.699484761,2.357758,16.951786,7.6875248
1,-2.04838646,-1.25393222,1.72815629,-0.0717679599,-0.195158294,1.75667958,-24.9368515,1.87037885
3,0.507738908,1.54493089,0.107515989,-2.38058465,1.27174892,-1.68373448,4.70106268,-26.4201775
2,3.44108265,-1.41194106,-2.17370187,0.503099831,-0.406128598,2.12823585,18.4116611,6.86553144
2,1.27009808,-1.12960454,-3.02491896,0.552421946,0.282338124,0.588525791,21.0396461,10.8104658
2,2.60616096,-1.45222897,-1.40104468,0.865401245,-0.00308607257,1.72942115,16.3286495,8.33202839
3,-0.366765213,1.40516891,-0.741533075,-1.09127178,1.29628444,-1.52714613,4.32921743,-22.6637478
2,2.98851799,-0.797627722,-2.41764857,0.360345668,0.606293236,1.12669622,19.7465725,7.7814374
1,-3.06568541,-1.52197076,1.23601461,0.552161485,1.66236154,0.463009146,-17.8830719,1.18663979
1,-1.64995587,-1.61224808,2.45568403,-0.508129955,1.18899774,-0.336195163,-21.4407272,5.77836323
2,2.2510643,-1.44370879,-3.36077558,-0.0553374135,0.755779773,0.604311863,21.1847878,9.28553867
2,2.70491931,-0.74662937,-2.44860065,1.23764098,0.043240233,0.858082813,18.7501717,9.22483635
1,-1.8985466,-2.5663462,2.49228163,-0.743139618,1.54602284,0.0269185156,-23.4064827,7.22307205
3,1.6203189,1.91407465,1.34518195,-0.567297046,0.523959419,-1.94743934,-1.11516356,-24.113678
2,2.406416,-1.5391105,-1.77252446,0.966997067,-0.441026859,1.54965299,16.622757,9.32417679
2,1.33966725,-1.61798312,-1.89696025,1.41350534,-0.516679948,1.99335829,16.5070553,11.08183
2,2.12340287,-1.89915427,-1.85301754,0.715817682,1.45934466,1.19990898,16.7186337,5.30864525
2,3.07490817,-1.46680148,-1.35617929,0.492113655,0.826992544,1.57916442,16.1786785,6.87544775
1,-1.22296123,-2.39781473,3.54404156,0.812826221,1.7953191,-0.851107067,-21.0272503,8.52503109
3,-0.532518187,1.14478385,-0.555490261,0.0955240537,1.22073156,-0.582828092,0.186362445,-18.8850002
2,3.30662488,-0.674322089,-1.73121673,0.319797938,-0.37309096,2.48088942,18.5188789,6.96649933
3,0.0305482467,2.51473509,-0.219970259,-2.27882562,1.43322875,-1.31554571,4.17739725,-25.2460041
2,1.5341207,-0.626575509,0.0738011759,-0.198081616,0.77999862,0.938587655,13.0946493,5.36399269
3,0.410442161,1.46903737,0.746833391,0.207216675,0.468730196,-0.491032758,-1.73161435,-22.1933918
1,-1.40999455,-0.510349369,1.93706268,1.73038646,3.06565202,-0.373038642,-18.4093323,-2.18524408
2,1.2150473,-0.387374517,-3.27565954,0.0869527512,0.615789813,2.02849853,20.9661522,13.5024223
2,1.60423449,-1.13596005,-0.612489721,-0.0319105828,-0.257871617,0.252206971,12.4818697,6.46570206
1,-1.82511301,-0.983957191,2.6039034,-0.483001146,0.909904572,0.320519712,-21.8576069,4.24828148
""",
"""Class,Speed,Load,Current,Motion,Force,Torque,TSNE_1,TSNE_2
3,-0.463181031,3.74305767,-0.975684811,-0.333244116,1.8504538,-1.76499292,4.03405333,19.4989738
3,1.34689733,0.829058178,2.03733256,-1.34447573,1.15960514,-0.260370741,-1.83591902,0.923090577
2,0.562440739,-1.63563182,-0.751927351,-0.505823398,1.14909254,0.67043867,-13.0165319,0.893490672
2,0.112494213,-1.70524172,-1.86963327,0.729943116,0.944000662,-0.595129433,20.8300533,-2.95138431
1,-0.884557612,-1.3456184,2.91907966,0.636896855,-0.36908384,-0.137935505,1.12253416,-19.9852352
1,-2.04322435,-2.05860251,0.431959084,-0.0453329316,0.27552603,-0.673533161,7.35451317,-11.7247601
1,-1.66188504,0.745501051,0.216293923,-0.471539483,0.181257473,1.42719131,-3.87615943,-14.7802362
3,0.0073893982,0.525022551,-0.534305767,-0.592383173,-1.11804035,-0.83997413,1.85491014,-2.91794753
2,0.860193087,-0.0969799863,-1.10230502,-0.224303596,-0.534969934,1.12108525,-12.2769403,9.58670807
1,-0.691323575,-1.82137095,-0.291604382,-0.630665159,0.242453838,0.399612989,6.86162376,-6.60776854
2,1.48402597,1.31144059,-1.36556805,-0.0485943146,0.326630877,-0.817495105,-3.50296211,14.0475998
2,1.99539511,1.31212255,-0.0182361808,0.341272136,-0.318934567,-0.697782693,-3.11726737,15.7218342
1,0.0887536332,-1.18372484,0.820807532,-0.450163558,0.450156333,-2.96556542,10.7108154,-7.79928637
1,-1.04423985,-1.54917583,0.391842752,-0.173026037,0.699031379,1.75270273,9.91518211,-17.2563572
1,-0.780196369,2.52501946,2.83183685,0.517493526,-0.223053062,-1.41959739,-8.11009026,-7.91509867
1,-1.03176679,2.25040592,0.509165715,-0.221662953,1.42720543,0.509240313,9.49064827,15.1448488
3,0.753277474,1.4105412,-0.231350001,-0.48914342,1.75895647,-1.83800774,2.19605446,8.65983772
3,1.57623746,-0.40529168,1.69570525,-0.318640066,-0.381021054,0.204350403,-5.85083675,0.370494723
2,2.53168418,-3.80243387,-0.584627293,0.0871452117,-0.127731855,2.2685066,15.0435658,-3.49576402
3,-1.34523261,1.57809233,2.86576594,-1.16086799,-0.223035289,-0.654603796,-6.9624362,-18.9900322
2,0.98797047,-3.04496416,-1.12588542,0.757553069,-0.473916786,0.505669341,18.2868805,-3.43551493
2,0.127949305,-2.64356416,1.03665644,0.328938076,0.331530195,0.601858947,12.4254923,-14.7393484
3,0.573413415,1.64650447,1.24853094,-0.917327384,0.0593342401,0.502771889,-4.91266298,-2.35709953
2,-0.200745772,1.75684206,-2.16198817,0.196113686,-1.533297,0.29674012,-7.14887571,17.354166
3,-0.499656506,-1.77440511,-0.339455556,-0.788699263,0.296701006,-1.41985909,10.521368,-4.3112874
1,0.121770522,-2.86581938,1.53579566,-0.220407856,0.522773004,-0.626603447,10.5379429,-13.2887783
2,1.40802026,-1.92742986,-0.946428042,0.254419679,-1.04989865,1.60887195,-12.542902,4.88880587
1,-1.68962911,-0.240556794,1.56353628,-0.312552908,0.688111975,1.55597779,-2.26197553,-16.4868107
2,1.53377573,0.198271147,-1.76592967,0.148718806,-1.48556903,2.09271453,-14.0276546,14.5546446
3,-0.657035708,1.73426421,0.348192231,-0.389061559,-0.726341823,-0.411265187,-5.22023106,-5.26407671
1,-1.28061565,1.36755468,1.90118283,0.889660772,1.00090596,-0.623479332,-5.20619202,-8.10443115
2,-0.250776314,-2.33856984,-1.6241831,1.2751495,0.0402719253,-0.161315097,20.8396053,-2.04463434
2,0.925232733,-2.16983916,-3.79498843,0.675627015,-0.91206207,0.406277075,20.2257404,1.26139569
2,-1.49785454,1.59894909,0.501454194,0.319622428,0.972650364,-0.13595485,10.0891075,13.5074739
3,-0.807754879,1.52556889,-0.55371681,-0.534916162,0.515291959,-1.18562722,5.12119865,10.2301617
3,1.76419703,2.2265631,1.08460707,-0.0375382328,-0.0251187378,-1.97664465,-1.26015151,7.68348265
2,1.58695126,1.05627067,0.776148394,-0.0683065752,1.25632776,1.75452895,-18.1314583,12.3032084
1,0.289120817,1.99382498,0.928795131,0.699758083,-0.846853006,-0.293731042,-6.61212969,-5.96964407
3,1.29432629,-0.0731242438,-2.0337667,-0.997110005,1.07219473,0.733504844,-7.94897413,10.8763609
2,1.27479083,-1.19920667,0.917410465,0.571127539,2.50005468,1.0502949,3.65764332,-0.72174108
3,-2.35988876,2.21015007,-0.714091948,-0.596002526,0.734953359,0.990345176,9.97618008,16.5955372
1,-1.47396684,-1.14475497,-0.765927118,-0.0669839646,0.00632019401,-0.0522235824,7.50887442,-3.22423029
2,-0.164497392,-2.46971865,-1.58760647,1.11901415,-0.6486926,1.21279113,22.2137489,-0.498832613
2,0.504664346,-1.30027114,-4.08452416,0.765387299,1.58010438,0.250016246,19.6605396,3.46652317
3,1.7466369,-0.128943064,2.44768875,-0.71584599,0.768799455,1.10185203,-4.22755527,0.387574404
2,-0.162112582,2.81021138,-2.69651681,0.656182166,-0.734933426,2.65845801,-10.918293,15.2019396
1,-1.68859656,-3.70177175,0.915276625,0.267281956,-0.225028938,1.25851663,11.2880964,-18.529356
1,-1.22759946,-2.04900778,0.870525837,0.289648992,-0.43205668,-1.60929328,7.91290522,-10.0381336
3,1.91911392,-0.135041885,0.209169509,-0.90454315,1.78173856,-0.160113365,1.86187148,1.14508617
3,0.143494154,1.25154872,-1.19340282,-1.00891503,1.01617118,-2.94021283,1.93960238,10.3385363
3,-0.211887284,1.00133466,3.00767574,-0.735630034,-0.623365111,-1.39227125,-6.17967939,-20.0825615
2,0.694999545,-3.16844256,-1.30800222,1.48348087,0.683079501,-0.653279562,19.4018478,-2.62222791
1,-2.33812065,-0.841349046,1.16066571,-0.172557298,-0.269922364,0.226080574,2.19569969,-15.0795155
2,0.81959159,0.612933603,-0.923835468,0.498538656,0.162454831,1.56701724,-15.3797054,10.8967247
1,-0.886099599,-0.730476,4.5006126,0.114437475,0.444192734,-0.13779425,-0.512952507,-23.480217
2,2.67642996,-0.116629655,0.978759148,-0.0110490085,-0.0507090762,0.482835064,-6.41835785,1.11990809
2,0.963907093,1.3845275,-3.07314179,0.140802982,0.289177585,2.63747823,-10.8663931,14.1773005
2,2.38440168,1.23081445,0.330002636,1.13968201,0.431866378,1.62692475,-18.5420036,11.3558693
3,-1.39075298,0.0139814436,0.306898114,-0.0787750426,1.14976835,2.04317251,-4.31634474,-16.0013046
2,-0.359906912,0.231515816,-1.57856815,1.38181707,0.0405095404,3.10588742,-13.3894634,12.00529
3,-1.32833878,1.3564377,-1.67667735,-0.991340127,-0.724255889,0.860447349,-6.95442581,6.10542297
2,1.94684663,-0.487334894,-2.02546355,0.0613450412,-1.57215325,-0.158988488,-13.8563099,18.487442
2,1.31958818,-4.25432109,0.438082777,0.138359106,-1.07555865,-0.689738588,16.9933701,-8.21655655
2,1.92294952,1.66102295,-0.914173199,1.00417327,-2.11434442,0.498898019,-10.0012665,19.8098831
1,-0.518319117,2.09168405,1.17125184,0.373466136,-0.299603447,-0.418713423,-5.8731513,-6.40628433
1,-3.39154675,-0.953768805,1.03098541,0.189392527,0.970101273,0.0623631054,2.73014426,-16.2234459
3,0.103032188,-0.784721921,-2.68077425,-1.13255319,1.04705518,-0.520656484,10.8655548,1.04131365
3,-1.31043281,1.29304347,-0.984039482,1.14601619,-0.841550044,-0.714345996,-5.79645252,19.8401184
2,1.24070032,2.64727024,0.0861478457,0.861026184,0.0901121421,0.56583336,-1.36205184,18.7579613
2,1.00860251,1.29862356,0.2158766,-0.143478925,0.461081696,1.97450134,-17.324789,12.0148554
2,2.1527307,-2.17458604,-1.08422151,1.76654709,1.0442938,1.57375596,-17.9628735,3.696347
3,-0.662447871,0.365448663,-0.237945236,-0.686175971,-0.81034131,-1.29603269,1.76460791,-3.39342523
1,-0.543773309,0.138292356,2.13544428,0.151915771,-0.14009441,0.586448301,-0.951804757,-17.7000542
2,2.21150132,-0.524028901,-0.337941178,0.972843521,1.80541148,1.97494718,-18.3518353,5.70336533
3,-1.04201931,1.65562203,-0.686790099,0.748383889,1.01743562,0.602966944,8.12018871,13.4841137
2,0.308350042,-3.47774989,-0.328491133,0.0260968123,-0.279988631,1.30327065,15.0930567,-14.1492548
1,-1.52605273,-2.12988757,-0.834486675,0.42063744,0.123658744,-1.20128336,9.65914249,-6.17010593
1,-0.546330907,-3.82538861,0.415620412,0.864345449,1.89656322,0.0698528598,14.1680956,-17.2428722
2,1.63764117,-0.19494987,-0.798159521,1.09853287,1.69310939,1.19472558,-18.4237976,6.96493196
1,-1.86378363,-2.07852032,0.421329907,0.768791957,-0.719132249,1.46078257,8.30940342,-18.6169014
2,-0.284166047,-0.590626139,-0.436720471,0.692256635,0.299858531,0.809831532,-11.7360601,-0.391394109
2,2.07878992,2.4421892,-0.856486781,0.0819275171,0.320982797,0.755891973,-2.23471308,18.3185482
3,1.1471627,1.87013463,-2.39196041,-0.842294435,-0.236123765,0.868435097,-7.26226711,13.9738626
2,1.15504063,-0.713156686,-1.88937228,-0.475309241,-0.142725206,-1.02325563,12.819623,2.08894801
3,0.522466631,-0.0550838915,-1.72632241,-1.26602174,1.18714803,-0.113103582,-6.7283287,10.6711483
1,-0.762848047,-0.639530898,4.46153592,1.02867565,2.85853303,-0.786044739,-2.00040555,-23.8639908
1,-1.8161989,-0.844598698,0.594131068,-0.281990953,1.03718357,-1.67383583,8.08524418,-8.32693863
3,1.13746743,-0.618315179,-0.791599116,-0.34873477,1.80271735,-0.289122312,3.50398397,1.83730924
1,-1.74547213,1.35522458,1.27920575,-0.227026951,-0.100921173,-0.440562899,-3.87797213,-7.90966272
1,-0.32914986,-0.715800593,-1.30502988,-0.0928607341,0.583536237,-0.364454804,8.65344048,-1.1833173
1,-3.15387078,1.72217565,2.56698386,0.226191275,0.022734058,0.183701875,-8.3560133,-16.4142933
2,0.405502951,0.236961241,0.314586548,0.679901703,-0.441214969,-1.63343033,3.04054379,-4.54886961
3,0.125343909,3.04165487,-1.78935779,-0.0566360267,0.299127225,-0.866617225,1.83428264,16.6580601
1,-1.06459318,-1.04403381,2.89635616,-0.614827262,0.275466289,0.415847055,1.33018196,-21.2858009
2,0.347587979,0.282155153,-1.41962765,1.06973897,-0.828369754,0.288312587,-9.23402119,17.4529114
2,-0.351796399,1.2391968,-1.56712521,1.01102385,-0.886884243,0.956506733,-8.09160042,17.6751366
1,-1.2471469,-0.739783335,-0.307676384,0.479699996,1.19386781,-0.537849515,7.0578742,-4.5332818
2,1.40005647,-0.409617992,-0.111275719,-0.366090634,-0.00368731634,0.137426732,-8.56425667,0.924470067
2,-0.157271373,-2.92668784,0.020973609,0.619408933,0.212855224,1.53420646,14.40448,-14.7645531
2,0.271097479,0.138837149,-1.41493577,0.597720136,1.8439641,1.58229565,-17.2468319,8.61717892
1,0.1118842,-0.84869804,1.0288921,-0.975013351,-0.263761706,-0.693607672,2.33600974,-7.90563536
1,-0.692356696,-1.6622976,1.24225181,0.535867019,-0.39470639,-0.114225043,5.44452429,-13.3024998
3,-1.39340289,-1.45463785,2.54840905,-0.732280984,0.343986935,-0.359622014,1.90024388,-21.6161938
3,0.220661227,2.41868917,0.756533839,-1.2086067,-1.63099199,-1.0627046,-3.01398945,8.92182732
3,-0.169654864,2.42422408,-2.5702172,-0.368316722,0.415712847,-0.146663011,1.53240108,15.7347441
1,-1.39461839,-4.11841417,-0.283929696,0.0388282434,0.658832824,0.323304429,13.3155537,-18.0430527
1,-0.857603577,0.728241943,1.44343784,-0.179895457,1.24846378,-1.53201567,-1.36015892,-6.53536272
3,-0.767272872,0.398083171,-1.17459912,-1.14524437,-0.33908947,0.738650958,-10.9728079,-3.52798867
3,-0.655995258,1.7491146,1.68180678,-0.0295465544,-0.242838224,0.720881728,-5.93773985,-9.62327385
2,-0.333836622,-0.325482921,-0.969964757,0.237965293,-0.131139727,0.343506144,-11.4134464,-1.28541887
1,-0.797113821,0.918301608,1.51378167,0.366928256,-0.982023246,1.50877079,-5.47269583,-12.04181
2,0.320285068,-0.360468952,-0.904514445,0.699845553,1.44813964,1.07915847,-16.9584827,8.00286198
2,0.059220294,-1.92630081,-2.14377409,1.29285076,-1.50229192,-0.217494459,20.9807549,-0.755346894
2,0.42795954,-1.62099387,-0.426621923,0.823070837,0.675371879,0.191017469,-11.3116388,1.52029622
2,2.53995907,-1.39024179,-0.500583378,0.636603804,0.67097883,2.07552091,-17.2397213,4.51039982
2,0.495770376,0.0458679469,-2.54474428,-0.125822808,-0.149452787,0.693000177,-9.43268299,12.4275351
1,0.0429307732,0.308064394,0.471444383,0.174045788,0.0443465813,-0.210906751,-2.20128059,-3.05151844
3,-0.451783375,1.68352629,-0.346488977,-0.545061709,0.623427864,0.139133633,5.52674294,13.4330187
2,-0.402596245,0.513765647,1.43469751,0.94427246,-0.702389206,0.170545956,-2.41273093,-10.6505356
3,-1.31735885,2.91559933,1.1518231,-0.426785696,1.21452787,-1.58359751,-1.78239644,5.58849144
2,2.11628186,-0.877889785,-0.719508042,0.905028624,0.148361668,0.912702689,-15.9860268,5.06411362
2,1.33634841,-0.0442212642,-1.74313152,-0.83418202,-0.00406890181,0.472908619,-8.65415287,11.2477293
3,-1.37300723,1.08470275,-0.605514516,-0.139578539,1.54446702,0.781750791,8.12990379,14.6754112
3,0.862911599,3.2430268,0.351712586,-0.279126207,0.376628517,0.0902932271,-0.168408528,19.0300503
1,-2.11958828,0.331645003,-0.0507674732,0.532007493,1.48837498,1.81063982,-4.89231348,-16.0974369
3,2.02281128,1.38126454,-0.300491066,-0.506920402,1.10488048,-1.87199341,0.769441128,8.41032696
2,1.39626596,-0.547673813,-0.756731636,0.872340837,-0.0135971617,1.98914115,-15.714695,6.0684824
2,2.32218656,-0.981168127,-1.62003781,1.00233706,0.546586946,-1.7360089,14.8897123,2.75317168
3,0.402138036,2.18053867,-0.988113721,-0.582880834,-0.556364198,-2.54598971,-0.684731483,10.1350422
2,1.87448639,-1.58277658,-2.10322314,-0.0930276746,0.758546524,-0.553225023,15.0511713,1.45381141
2,0.245324559,0.168330485,-1.60647215,1.09926358,-0.940859482,0.344190417,-9.28977203,17.4711552
1,-0.349190891,2.13635623,-0.33596252,0.573428777,0.198425411,0.441902862,7.21330929,12.2104788
2,1.36533599,-1.47249074,-1.00649833,0.403005147,-1.66523413,1.35808131,-12.5317249,5.84935093
3,1.1150323,1.95768503,2.08801191,-0.205297736,0.748698736,-0.781638288,-2.19543362,2.89909339
3,0.706295721,0.574969612,-0.16697623,-0.830413543,0.652703642,-1.72346779,2.3666935,7.21968269
1,-1.24596161,1.07441963,2.95466835,-0.655740422,-0.555291516,0.450682133,-6.93338633,-18.3087349
3,0.611855768,-0.674293741,0.0657995394,-0.703193911,-0.667032113,-0.146943658,-8.43730259,-0.158733353
2,-0.454652901,-2.66397117,-3.24771439,0.759548572,-0.382061903,1.96089626,22.0985584,1.39870965
3,-0.85014791,1.36061456,0.859534498,-0.873827119,0.471741174,-0.798703656,-3.28013825,-5.93445873
3,-0.537903106,1.71537888,-0.995338648,-1.2300687,1.37780019,0.433775909,4.83204699,14.8020964
3,-0.310803611,-1.11844065,-3.79812652,-0.541386206,0.257513497,-0.24453118,18.2862225,3.58480048
1,-1.97339126,1.09837239,0.667425846,-0.278958699,1.44482212,0.00709190962,11.1105871,13.9036551
3,0.0848569582,-1.25761737,-0.56190437,-0.380170894,0.18237251,-0.852307252,10.1827631,-2.89321113
2,0.74666916,1.28069412,-1.16348189,0.161240106,0.802704108,-0.131251761,-4.40835667,13.7820215
1,-0.996596865,-1.94445838,0.469538417,0.0568383113,0.320978441,-0.891539914,8.36500168,-10.910984
1,-0.994905277,-2.77271551,0.472606541,-0.241861877,1.01802652,1.26294225,11.4283848,-16.9589405
1,-0.987812685,-1.91439437,1.43834754,0.59313799,-1.37548798,2.20697197,7.57212448,-19.4816437
3,-1.6023663,1.442452,-0.134058318,-0.584773877,1.41027693,-2.09633456,6.24405479,8.01817989
3,-1.38061711,-0.958636883,2.92299793,0.176704757,1.74873095,-0.295761584,-0.926956296,-22.0770512
3,0.395161591,2.26146464,0.700280551,-0.800545504,-0.809868848,-2.1190347,-2.09359074,8.80400276
3,-0.645062245,1.72566483,-0.864792009,-0.335659751,1.36319712,0.0349089857,6.03552341,14.6516132
2,1.73552828,-0.305724235,-2.36293777,-0.0658054799,0.891741983,-0.925012759,14.0109987,2.23765206
3,-0.388720477,-1.69536776,-1.55800348,-1.63159728,-0.103058378,-0.705435221,11.415103,-1.78115463
2,1.36177679,-0.621082738,-1.76065054,-0.345162519,0.486077581,1.34915033,-9.77796841,10.4280195
1,-1.32453669,0.124656862,1.05608057,-0.0560273134,-0.461173236,0.09089992,-0.148833752,-12.7273216
3,0.11153329,-1.18854139,-1.52676602,-0.775023159,0.477703378,-1.00283542,10.5530195,-1.3594228
1,0.10821461,-0.689694952,1.68263546,0.264243747,0.274490189,0.511418714,0.0283045471,-17.5423336
3,-0.628911234,2.42830998,-1.71409577,-0.773103039,0.765760518,-1.67145566,2.12715292,14.1057367
2,1.37680914,-0.876684092,-0.581713512,0.807889381,-2.25737534,0.377393412,-11.3952456,6.56289911
1,-1.62695655,-0.0693980996,0.631072196,0.492812692,-1.62846785,1.57099758,-3.44102573,-12.9893827
3,-0.714496484,-0.305207817,-0.23950983,-1.66919092,0.0404881146,1.370204,-11.1316128,-4.58286476
1,0.609235435,-1.38282798,1.06913797,-0.126410873,0.125869787,-0.411756849,3.97902346,-8.43059158
3,-0.00328136112,-0.251132514,1.85245531,0.0536199815,0.338985982,-0.823032181,0.905322611,-7.98437214
2,-0.813042128,0.728448686,0.961157744,-0.102652878,-1.41061242,2.6066919,-5.96958017,-12.910923
3,-0.173393344,0.477701084,0.764561475,-0.932472642,-0.398889351,-1.43872672,1.15109241,-5.23031092
2,1.27915714,-1.60311462,-0.294578377,0.775518964,0.762077736,1.86097813,-16.5594692,3.53293538
3,1.3379725,0.0209226712,1.15436452,-1.79671048,0.891028668,-0.19126509,-1.0471822,0.511343241
3,-0.984416886,-0.674008704,0.148905053,-0.402540995,-1.59827624,0.394404236,2.02938938,-11.5022764
1,0.625345611,-0.808168331,1.30385448,0.582385171,-1.42012026,1.75376937,-15.756238,-0.502990365
1,-0.447039741,-2.62431338,1.72031814,-0.145352566,0.928801842,1.61914558,11.3033457,-15.9835024
2,0.46496699,0.95043273,-1.33906946,0.0723973203,-0.930474595,2.67459538,-13.6245117,13.2638226
3,0.894045397,-1.36421638,-1.03114098,-1.58999732,-0.0192740753,-0.338128748,11.8002958,-0.867909372
1,-1.35424771,-0.0146162155,3.20954461,0.197574944,1.01501184,-1.42378987,-3.44478631,-22.9136505
2,0.516466344,0.119663885,-0.742009355,0.891527239,-0.235420786,1.16986476,-14.4760466,10.0194149
3,-0.81908585,-1.01159808,-0.182743932,-0.00518843669,1.41165696,-0.609961486,7.59428024,-4.84882641
1,-1.32785939,-0.13206,1.78036868,0.071808026,-0.588762824,1.66642824,-2.13395476,-15.2870817
3,0.289460132,1.96615068,0.706860752,-0.0919374191,1.00918803,-0.431726153,-0.209912911,4.26973724
1,-2.47680504,-0.286847908,0.723606794,-0.07433309,0.119844293,0.68634533,0.97897917,-15.1795816
1,-0.718243696,0.410062513,3.62673216,-0.271254467,0.666299413,-1.36303352,-3.73002625,-22.3510933
1,-2.45352523,-1.00286361,4.17107195,-1.10258741,-0.213907926,-0.607689501,1.25225365,-23.530798
2,2.49691189,-1.47323188,0.897611732,0.781122129,-0.257533256,1.07868334,-7.59121943,2.872051
3,0.0129067545,0.326366882,-0.861121951,-0.505075902,0.750511346,-1.44865045,3.6924727,7.40631485
1,0.244262197,-2.13736235,1.29756864,-0.242653599,1.22036861,0.949751353,11.5429583,-14.9499922
1,-1.62912377,1.72055903,0.622134006,-0.216151242,1.22150928,0.25066711,10.3453426,14.3660183
3,-0.298751504,2.13046503,1.63393236,0.241732239,0.0881302729,-2.27401128,-3.4565537,5.8874259
2,2.42724128,-2.87016208,-2.61090519,0.649455418,-0.0810767486,-0.00703223232,17.4316845,-0.62847352
3,1.29870293,1.0973587,-0.732104376,-0.277161622,0.726768586,-2.54072209,1.27779818,9.18900776
1,-0.697079484,-0.377459455,0.712694595,0.126227814,-0.648563428,0.826397151,-1.42807162,-13.1621885
1,-0.172619402,-0.297241171,1.37900839,0.0827701269,-0.945073567,-0.334181728,-0.31347096,-10.0466995
2,1.77374156,-0.775316088,-0.243365492,0.837092911,-1.54610264,0.247886224,-11.0257816,6.24312592
2,0.735531528,0.100387096,0.590375027,-0.186933521,0.776747761,0.502866856,-2.8087914,-1.32859254
3,-1.00471379,1.83856995,-0.456375072,-0.179640778,0.764435991,-0.505927087,6.40342283,13.511858
1,-0.300140464,-0.0712254584,2.46404658,0.708471695,0.338277887,-2.06282132,-5.07269144,-22.8613567
2,2.28357544,0.464827012,-2.55821793,0.780328539,-0.518843595,-0.472601528,-12.9837055,17.8517361
1,-2.33739308,-1.8666126,0.25922238,1.05918275,0.132098945,-0.252336706,6.98604679,-12.8295822
2,1.75680432,-1.80129706,1.07314718,0.132161715,-0.202141443,0.342322777,-6.99668455,2.50122452
3,1.00842001,3.52814888,-0.272019579,-0.26725119,1.78479214,-0.608558402,2.3470757,19.5193653
2,-0.567780011,-1.21153337,0.746404567,0.0982533847,-0.28457548,0.809901667,3.91436625,-13.7258949
1,-1.78192608,-0.849444905,-2.00900372,-0.264430622,0.19648547,-0.376247875,7.4259243,-1.89066017
1,0.737155464,-0.174906465,3.21417439,-0.588599561,0.206799832,-0.313578625,-3.10102773,-20.414053
1,-2.80230778,-0.973343762,3.10655763,-1.00801353,-0.565757605,2.45085452,4.28860617,-20.2688179
2,1.98524452,1.14357724,-1.06435289,0.236674056,0.4032096,2.00792958,-16.1708431,12.6313763
1,-1.04352118,-1.30185043,-0.844776657,-0.140669262,0.847967076,-0.57747359,8.31708336,-4.03639698
2,1.41955847,0.827963177,-2.24935,-0.212297953,0.0237544145,1.20301186,-8.80982208,13.3868027
3,1.28604069,1.3131832,-0.291592966,-0.496071032,0.58800467,-1.6087227,1.17774689,7.98293257
2,1.36080696,-1.41743459,-0.16760661,0.552753044,-1.46676546,1.70051889,-13.1816273,5.51525211
3,-0.328188083,2.21133357,1.01753346,-0.660976096,1.09379817,-0.867749762,-1.03231943,4.71406412
1,-1.43141167,1.68990153,-1.6774081,0.710636212,1.68575285,-1.31174408,6.62229395,18.0264244
3,0.762579208,1.43678704,-1.81649798,-0.430740705,0.680671632,0.353383879,-5.29666185,13.6912003
1,-0.816505538,-1.14983726,0.488797749,0.5925425,-0.42091519,-0.0875133718,4.62205076,-12.8485126
2,0.889234719,-2.14386483,0.336087834,0.827178792,0.300434588,2.2250772,-16.207634,2.75220656
3,0.414278701,1.68164263,-1.77055941,-0.448478461,1.52018344,-1.54983653,1.60842919,12.3790026
3,-0.912199578,0.0782228002,-1.89731614,-0.29698721,0.0583968323,1.6562086,-8.11254883,7.66858196
3,-0.0213424376,-2.52697206,-1.18344983,-0.524956403,0.0877564988,-2.00957452,11.6401529,-4.53244352
2,0.626205894,-3.99156772,-2.88809952,-0.291300134,-0.502142903,-0.119670463,18.7928123,0.000280743232
1,-1.05492974,-1.61420315,-0.18259672,-0.457852717,1.42263109,-0.276096276,7.95470953,-5.54264593
3,-0.961109674,1.99826831,-0.563813151,0.467190643,0.108679552,0.235561665,7.42501593,12.630723
3,0.638673821,2.14581509,0.131101887,-0.608343873,-0.246529552,-1.70870959,-1.42384183,9.01308441
1,-0.398143548,-0.0332402771,1.43634202,-1.07752762,0.046005773,-0.758684562,0.755481362,-6.85072422
1,-1.74142022,-0.0780680851,3.87547901,-0.575926127,0.922728551,0.421970629,0.104827896,-22.7906094
3,0.102154168,3.26263614,1.71092435,-1.0306205,1.05634525,-1.67353497,-2.44270968,4.80679131
1,-1.57683112,-1.99505421,0.652363731,-0.101699683,0.785925446,-2.40849371,9.23954105,-8.91907883
1,-0.143071387,-1.58877454,3.15984256,-0.20941186,-0.230098241,0.761303899,1.89202154,-20.2842274
3,-0.182576924,1.09274895,-1.98421112,0.040406897,0.810508832,-1.2264605,1.21190476,12.8584356
2,1.18518931,1.2666779,-0.416446151,1.0637012,-0.20315309,-0.739053837,-3.7381134,16.1920223
2,2.03323115,-2.80211572,-2.6961867,0.153686938,0.786906948,0.0012758667,17.1211414,-0.0176494829
3,1.50775108,1.12834875,-0.633667927,-0.534716551,-0.623769242,-0.207694802,-2.94933391,14.9463978
3,-1.07832611,4.47431967,-1.14454948,-1.0216723,2.1853784,-1.96697659,4.48737669,19.9378166
3,-0.669894854,0.527432387,0.504119904,-1.11374541,1.17670448,0.0104102841,-2.28183985,-5.10697269
1,0.478317242,-1.1976795,-0.994969449,0.284914257,0.0240980592,0.62503503,-12.0044537,1.72612631
1,0.00025235238,0.453176332,3.54754855,-0.298916288,1.30043662,0.163859864,-2.46995282,-21.2109451
2,0.61804138,0.263122355,-2.91550027,0.439203531,0.373189923,1.27771106,-10.188282,12.7599964
2,-1.40763501,0.452879287,-1.99385602,0.232051713,0.6368434,0.787718112,-7.47754812,7.72627926
1,0.110627754,1.18657069,-0.208680674,-0.958860997,0.690314315,1.07836559,4.38891649,12.8892117
2,1.27328644,-0.598899042,-0.183442482,0.795852056,0.232304524,0.0322150309,-9.69865322,1.96995425
2,0.152504923,-0.972920757,-0.0301031689,-0.520115901,0.112411354,0.997748796,-10.1995306,-0.67672348
1,-1.44805426,-0.0174350381,0.114416076,0.312190086,-0.557602031,1.46291754,-3.10742259,-13.7699509
3,0.537868459,0.411773056,-0.240742309,-0.769095303,0.505623354,-1.82001249,2.77148438,7.07599354
2,2.6950222,0.102625328,-2.52850243,0.974104528,-0.839409581,0.74961817,-13.5379562,17.2283382
1,-1.53829808,-1.40639885,0.692601373,0.057214762,-0.161323152,0.215799057,4.9444232,-14.2272854
1,-0.990003261,0.616055795,0.464422637,0.301619218,0.0699704983,-0.510537902,-1.09355712,-3.72138071
2,0.145737704,1.91962808,1.23148343,0.997337116,-1.10096162,1.83606375,-7.16624117,-11.3626719
2,-1.3970387,1.58946901,-0.304398648,1.28408116,0.736376321,0.0570602459,8.7762146,12.6205397
3,-0.396780033,2.53910441,-1.56169676,-0.704559389,-0.180777419,-0.000613516955,2.49305654,15.8797436
3,-0.404463464,0.369607114,1.68506778,-0.86607394,0.294676808,-1.00604295,0.149543956,-6.70723009
1,-1.59417263,0.123215878,1.77474552,0.710021036,-2.04640354,-0.103715526,-1.26586652,-11.4693975
3,-0.899289547,0.383061785,0.18490459,-0.301433136,1.52786851,-1.93220066,6.00960636,6.94799852
1,0.825825001,-1.82852691,1.48628555,-0.282798871,0.827331314,-0.945411711,11.258009,-12.1564207
3,-0.582779169,0.410290886,0.00942807912,-1.56636639,-0.216073783,0.280446531,-10.3363152,-4.29972458
2,1.54553162,-1.93837628,-0.54429743,0.733360049,-0.657120851,-0.00859510971,17.0786591,-4.40999651
2,-0.311416594,-0.0106008915,-0.476241486,1.18388502,-0.894136427,2.38178732,-13.4866734,11.2262602
3,1.57256129,-0.474800931,0.0895434077,-0.0882633111,1.48387463,-0.881864441,2.59305644,1.69994473
1,-2.1140468,0.4641269,0.877002194,-0.140611813,0.203953909,0.402649317,0.0698265433,-14.3780766
3,-1.1800833,1.30058698,1.41233474,-0.148869324,0.312362749,-0.380123905,-4.1032939,-7.20854092
1,-0.509178059,0.334847366,1.47794393,-0.640303756,1.53300149,-0.598183321,-1.35405898,-5.82804585
3,1.32405261,1.10106157,1.41012631,0.0256661448,-0.288702148,0.851869816,-5.5336647,-1.77767503
1,-0.714716578,0.603559502,0.238706128,0.669859817,0.667325398,-1.19883618,-0.226465583,-3.12814927
3,0.842645749,0.111171559,0.00112790955,-0.195638586,0.895035684,-0.445885719,1.85315382,2.54956126
3,0.282613528,1.84610975,1.85905913,-0.994901988,1.19802978,-1.66500124,-2.05097103,3.78401899
2,1.28499624,-3.10645576,-1.92633383,1.01929189,-0.250720202,-0.4919916,18.5677128,-1.76502681
3,0.997579934,1.05301842,0.701256919,-0.0740795042,0.926023634,-0.6132392,0.354000628,3.17326069
1,-0.719730882,-4.76330308,0.53258416,-0.117033891,0.92562839,-0.0476680408,13.8785973,-17.8990192
3,-1.74752003,2.69188655,-0.991535017,-0.137537589,1.85837464,-0.30596893,6.58503008,16.7653923
1,-0.866843495,-2.74476476,2.03661514,0.0176549226,0.484277606,-0.402093585,9.17752552,-14.370019
2,0.155770483,2.01761214,-1.81189238,0.776955451,-0.459153953,-0.392307457,-5.96129131,17.9728813
1,-2.51803756,-1.49549557,2.20067729,-0.102402729,0.622246324,0.726541159,3.64068365,-18.0338612
3,-0.441341737,-0.224292988,-0.38524937,-0.42248273,0.169563667,0.214081746,-10.5886126,-2.01244569
1,-1.49592942,-2.72531374,1.18846457,0.237558805,-0.0479397453,0.226392345,8.28077507,-15.2360878
1,-1.88907516,0.138335558,0.648539879,-0.12599898,0.308040316,-0.406110643,0.885399342,-13.5427866
1,-1.10301778,-0.651240032,2.74919934,-0.229903263,1.64734096,0.562839655,-0.53226918,-21.5302086
1,-2.24881997,-0.164968984,1.06064701,0.232949408,0.111012176,-0.548047187,1.46482944,-13.9848976
2,1.64638308,-2.56673975,-0.197238347,-0.0291005258,0.229716866,-1.26231805,15.9183588,-5.91447735
2,0.00539426736,-1.7360038,-3.24802271,0.884513277,0.0716737701,1.06747348,21.1397667,1.79400659
1,-1.61474296,-1.4184136,1.57845958,0.165983018,0.660638223,0.722871702,4.15189886,-17.369585
1,-0.176134659,1.29982223,1.1682844,-0.383882423,-0.635229534,2.04202435,-6.50496244,-12.1145029
2,0.924158961,0.938245973,-0.131201515,0.570045691,0.0574869581,1.45932383,-16.2578697,11.222024
3,0.370345395,0.781477438,1.97233424,0.0188136407,-1.1324751,-0.316207906,-1.96282756,-9.48853588
1,-0.275109445,-0.24429099,2.83554369,1.06289381,0.105012996,0.644098971,-0.422694027,-18.9138107
1,-1.41755642,-2.06853913,2.2586449,0.302001886,1.47880672,-0.944947875,6.76831102,-16.3646965
3,1.89564511,1.12167257,3.1504542,-0.451300541,-1.89753241,1.33801265,-6.8545146,-2.68266249
2,0.79602623,-1.5593747,-2.00567014,1.15315472,-0.393905623,0.0229138704,20.357605,-1.08222532
2,0.574471931,-0.448391321,-1.69207666,0.457423138,0.836791526,0.976352528,-15.8100462,8.34035015
3,0.0720370487,4.36549196,-0.720556959,-0.458713875,0.148100101,-1.19386711,2.31146526,18.3006268
2,1.8195629,-2.24216481,-1.08952065,0.283834999,-0.507424503,0.203622165,17.1783314,-3.77536011
2,-0.190701535,-3.5232137,-2.30076583,0.750890514,0.336421693,1.69967402,22.6856289,0.766711116
2,2.76656071,-0.00641972735,-1.52504211,0.245217873,-1.00109881,1.89740038,-14.4110041,15.4316206
3,1.50204204,0.481453296,2.06853762,-0.838790751,2.30813912,0.396752067,-2.6576674,0.633821011
2,1.08451882,-2.03116179,-0.270474385,-0.36848047,-1.96735151,2.03779212,-13.3758574,4.62891436
3,-0.624721663,-2.16235802,0.272589045,-0.06725367,0.284251966,-2.37300736,10.111865,-8.56589127
2,0.760696499,0.884056128,-2.15978318,1.32946318,-1.05517093,0.48225757,-9.14717865,18.416975
3,-1.0067082,2.83876678,-1.49617873,-0.0238587942,1.25067602,-0.146249337,5.56185627,16.5621414
3,-0.947311623,1.92580147,-1.15098113,-0.056618646,1.050046,0.0249141398,6.47769976,15.0490093
3,-0.732243471,1.09276532,-0.476858726,-0.11644705,0.360313927,-1.28754586,5.00211763,9.57511139
1,-0.499987507,-2.40949772,1.47237763,-0.556871183,0.684799338,-0.484743919,9.73188114,-13.478344
2,0.8574326,0.0853520366,-0.309406309,0.547523187,-1.17317117,1.32065563,-13.4841642,9.18672752
1,0.00743141428,-0.16863968,0.808710375,0.163549526,0.733036677,-1.90103948,3.27645326,-5.8247261
1,-0.903895709,-2.00245084,0.593315983,0.137574203,0.612282083,-0.544289431,8.55919456,-11.532505
1,-1.99892736,-1.29490466,1.4336318,-0.678501105,-1.38579723,-1.6930798,5.02362967,-10.3887959
3,-0.129727874,2.20179809,-1.61704155,-1.55241869,0.964030455,-0.0276977744,3.73389983,15.4336405
2,1.38924331,-2.9544568,-0.10618046,0.222698782,-0.592432678,0.286900416,17.304472,-5.43441534
1,-0.526360408,1.67608476,1.24743519,0.165205108,0.0275350635,-0.393911771,-5.14225578,-6.52673006
3,0.710464894,-2.21442493,1.47786185,-0.166890304,1.02951639,0.33997805,11.6418762,-14.0044012
1,0.0228800498,-3.78687641,0.964015077,0.16082948,-1.39839213,-1.54683147,16.6526203,-8.89475822
3,-0.497877557,2.64729007,0.11668864,-0.497534744,1.98636591,0.0875095393,8.10938931,16.4442844
2,0.158370538,1.10176722,-1.37698342,1.22604707,-0.550307527,-0.672717229,-6.39149857,18.6905041
3,-0.264015875,0.651925187,-0.324154311,0.291336313,1.73233844,-0.385260334,5.06252527,3.58394432
1,0.320185995,-0.136894852,-2.80440411,0.0119292751,1.21297141,1.07225589,-10.5007811,11.85742
1,-1.00793908,-4.13410585,0.57662606,-0.886899556,1.02694948,-2.77002411,11.4265957,-9.63662052
1,1.26498896,-1.83390041,0.36727963,0.75394666,1.86999672,-1.39457188,13.8000631,-7.35836744
1,-1.24966667,-2.68201178,2.65102578,0.00419626339,-0.647143011,1.515517,6.38248825,-19.878067
1,-0.526886344,0.240519315,2.06694365,-0.183673241,0.917393627,1.5572593,-2.18167734,-17.5694809
3,-0.7603221,0.0628172572,-1.67304769,0.211267576,0.174990975,-0.303402487,7.5546093,-0.357640088
2,1.57358595,0.369351512,-1.04101447,1.24303312,0.995418864,0.618766918,-18.9192963,7.73843193
3,1.18383802,-0.206803805,-1.8420879,-0.104623007,-0.33675266,-0.673037034,12.6617765,2.57447529
2,0.349606178,-0.632986765,-1.01251816,0.167780643,-1.31342636,1.49709636,-12.7763052,8.42082787
2,1.02003579,0.45991975,-0.89156788,0.425287857,1.78441869,0.865696968,-18.1346149,8.24884605
1,-1.02768892,-0.970483057,-0.0226785893,-0.237102046,-1.04750313,-0.522573422,2.81997061,-11.0004683
2,0.671113659,-1.83626565,-0.643149458,0.607073771,-0.281621594,0.67369429,-11.8149872,2.44779205
3,0.673998598,0.769624161,1.27854955,-1.02369094,1.13858598,-1.38938252,-0.82901454,2.24437666
1,-0.16813945,0.867213121,0.929756434,0.0829309423,0.476620256,0.214460164,-2.91807723,-3.38194823
3,-1.03034391,-0.284531311,0.844311963,-0.509111207,-1.15071544,-0.807159164,1.6417377,-10.2956295
3,-0.174888955,3.38424358,-0.573073779,-1.04279742,1.50620845,-0.521017695,3.56995511,18.5241623
1,-0.224212298,-0.735505264,0.976595797,0.218889004,0.202152399,-1.34677529,3.25516224,-6.64538622
1,0.143345583,-0.506596166,-0.572900369,0.163699252,1.40140762,-0.381995663,4.7743578,2.19303346
""",
"""Class,Speed,Load,Current,Motion,Force,Torque,TSNE_1,TSNE_2
2,-1.49743631,1.07809973,-1.18494934,-0.128196978,2.26416131,1.29692612,-21.6751881,0.479774773
3,-0.19156388,-3.1382998,0.458116914,0.909173046,1.50228081,2.39398399,-3.09132886,-10.8918552
3,1.33301666,-3.06703306,-0.683165728,0.267506248,0.990050623,2.15549559,5.1888752,-11.5532417
3,2.84142361,1.41597663,0.920266969,-0.485671579,0.435619661,2.31013545,20.2999287,-2.42748165
1,0.327802625,-0.918404024,-1.01826,0.740945249,0.976643593,-0.191767955,0.583758056,10.6742525
3,-2.83055794,0.629447624,-0.292070067,-0.692006923,2.05527555,2.17536355,-22.8965149,-4.89497757
3,-1.26482249,-2.99356097,0.912403258,0.834382621,1.63902657,2.07622581,-5.86271381,-11.1179218
2,0.221606389,-1.72414876,-0.422155328,1.09692896,1.44428246,0.777650519,-0.272756189,-3.95731592
2,1.21882299,1.70867639,0.832063332,0.504123135,0.60590232,1.20645056,20.8135586,2.95965791
1,-0.867344898,-0.472567594,0.519339853,-0.504822959,1.67577246,0.0640614506,-12.2122574,9.5144062
1,-0.924739154,0.00638948257,-0.680646234,-0.72176523,2.33648254,-0.22206757,-18.1618824,7.61713886
3,2.6668164,-1.47907231,-0.53964817,-1.13916448,0.74365471,2.46915533,12.0629597,-8.78555202
2,0.333340202,-2.05908765,-0.205250697,1.02469573,1.21954647,0.869667956,-0.546721637,-4.45123053
3,-3.19106896,0.153155361,-0.153581354,-0.965303398,2.02901891,1.83904661,-22.094326,-5.88745022
3,2.40653759,-1.8530758,-1.07129318,-0.233583088,1.09926742,2.29782111,9.54883575,-9.3039093
2,0.832173642,-1.7307957,-1.39652193,0.604729642,1.12308632,0.890093335,3.83886003,-3.13324881
1,1.04343254,-0.339989807,-0.718845973,-0.999584593,0.619425563,0.20588062,7.76407909,10.4844885
3,3.09818106,-1.2031561,-0.931414221,-0.471658764,0.423243897,2.16067566,11.6147413,-8.14141846
2,1.10573196,-1.69770041,-0.980606092,0.264123021,0.92914332,0.864363171,4.48628235,-3.48370767
1,-0.741555179,-0.823409248,0.939779304,0.709875486,1.42939636,-0.119204484,-6.79512262,9.66588879
2,1.91726228,0.0251592248,0.204736389,-0.828403443,0.342738909,1.0662375,13.2543716,-0.219291449
3,-2.97816602,0.589471561,-0.391501208,-0.774226543,2.11880402,1.83507777,-22.5422058,-4.99019051
3,-1.57687364,-2.94413406,0.863495159,0.83490398,1.45780452,2.22438495,-6.19878817,-11.2515812
1,0.656545194,0.577619933,1.11297392,-0.110156398,0.086370221,-0.0601642157,15.1309509,11.6857214
2,-1.59511356,1.02197102,-0.960730373,-0.13025645,2.28693693,1.09224958,-21.2293739,0.507423878
2,-0.731744238,-2.00590803,1.09647338,0.434832237,1.32721442,0.970371274,-5.70273209,-4.43084383
3,0.412937486,-3.35595662,-0.216576818,0.715714466,1.34777873,2.27931999,-0.925783753,-10.9368
2,-0.93409432,-2.09725969,0.49469676,0.562053611,1.0405213,0.96228053,-4.73216391,-4.76605892
1,-0.892339296,0.292735175,-0.771157651,-0.212462986,1.98636681,0.00982286663,-19.2462616,6.75561953
2,-0.439557328,-2.24428389,0.335312391,0.612008328,1.49954557,1.23692394,-3.44369292,-5.17672205
2,-0.172043961,-2.02189781,-0.0153293225,1.114728,0.916488039,1.06795369,-1.73758411,-4.3904767
3,-3.00711155,0.615222309,0.104474062,-1.04708614,2.04209752,2.12907344,-22.5990257,-5.57676792
2,2.08084145,-0.790210798,-0.938324637,-0.558928774,0.787995873,0.858974277,9.26829147,-2.16682291
2,0.348611214,2.20083424,0.36298408,0.57263705,0.241621861,1.5873091,23.0279961,3.66875196
3,0.602714755,2.8223798,0.567728294,0.692078341,0.315119518,2.13739389,23.6929226,2.07567549
3,-3.1405283,-0.967485634,0.593193489,-0.731784777,1.88828119,2.05818701,-13.8180685,-11.0632324
1,-0.205651278,-1.21261727,-0.263451495,1.16271444,1.03172428,0.195422974,-2.06492877,9.28365231
2,1.67614868,0.748597261,0.595529476,-0.659563407,0.294609959,1.33003775,15.8729019,0.369081467
1,-0.935121103,-0.994953752,0.970844113,-0.0711558581,1.29758788,0.428854272,-9.3767252,8.34218216
2,-1.56016713,1.03803507,-0.987305529,-0.152285189,2.17903206,1.0057669,-21.0847416,0.777657866
1,-0.766660927,-0.167644672,0.919277404,-0.599841114,1.86856085,0.224415508,-12.0574989,8.98532963
2,1.97622729,0.646827489,0.83677522,-0.647092606,0.644972421,0.847697486,15.399622,1.03364217
3,2.2443468,-2.24797692,-1.02598779,0.184897276,0.598295446,2.05430786,8.19306278,-9.67407417
2,-1.70013551,0.492900664,-0.64740967,-1.05825258,1.9644934,1.14599666,-19.0756798,-0.973406017
2,-1.8055836,0.188870771,-0.678333753,-1.11927189,1.75696621,0.869724569,-18.5569401,-1.12446463
1,-0.842830494,0.443648065,-0.700474637,-0.285178283,1.87699904,0.144513233,-19.1870804,6.51139736
2,-0.0368002163,2.03003041,0.156930825,0.735422047,0.0372424065,1.14915202,23.0877476,4.6727128
1,-0.931565537,-0.192209478,0.8240062,-1.21708907,1.92870489,-0.0155481075,-13.8624926,10.628315
2,-1.83041642,-0.956785445,0.862407033,-0.500777415,2.29748115,1.17118978,-12.5766792,-4.35689211
2,1.12000591,1.45847779,0.958844786,0.266698959,0.188706653,1.19002476,20.0424118,3.22959685
1,-0.657435233,-0.487742959,0.479763067,-1.05640301,1.7680482,-0.0691579243,-13.6703854,9.89956379
1,0.980051404,0.356101238,1.07393378,-0.465520853,0.480040987,0.143232721,13.373559,11.4864502
2,-2.18096806,-0.595616504,0.741923081,-0.763734985,1.38532654,0.994875591,-14.0446339,-3.76389766
3,-2.51143931,1.87528368,-1.00117695,-0.0139484783,2.51275262,2.21327586,-24.2097778,-2.4026463
1,1.03243309,0.568743405,0.465228142,-0.212583076,0.257029855,0.191111364,13.6141949,10.7963371
2,-1.44354304,-1.36520036,1.13770986,0.151979462,1.1680479,1.20331397,-9.17759991,-4.09880018
3,2.3709534,2.0109585,1.00061649,-0.23657141,0.533993645,2.34899851,21.2930126,-1.55016351
2,-1.03185337,-2.0269365,0.603586367,0.634048751,1.10792509,1.32644432,-4.88786411,-5.01701355
1,0.647496832,0.533935423,0.884383859,-0.391459664,0.368579781,-0.132577428,14.0603676,11.8070087
2,0.208137569,2.1610326,-0.0606579855,1.34010753,0.247698792,1.15212387,23.5317574,4.60229492
3,0.329680321,-2.76010393,-0.241642179,1.12863123,1.39342592,2.35995708,-0.937348127,-10.2365046
1,-0.428344844,0.813221166,-0.904420844,0.0485169456,2.44110842,-0.240785822,-20.8653126,6.25692368
2,2.33586696,-0.361951674,-0.440397484,-0.903390596,0.8258097,1.01767188,11.2021475,-1.79807842
1,0.26727869,-0.827403596,-0.191937189,1.10211515,1.28828905,-0.338130823,-1.71053708,10.5068102
1,-0.689609894,-0.574262656,0.886282933,-0.394961091,1.73138706,0.0201585119,-11.2587891,9.54787731
1,-0.836269627,-0.54408369,0.590501111,-0.574476982,1.87462028,-0.24879392,-12.1494141,10.2680006
1,1.11041199,0.300837334,0.927357796,-1.14306139,0.684828194,-0.490324765,11.8051929,12.5187845
1,0.541265937,0.457814319,1.09547778,0.0433299805,0.19676436,-0.181318137,15.4408569,12.0303507
3,-2.71316179,-0.708965556,0.384379116,-1.0603548,1.73731131,2.0481956,-14.1649914,-10.0960016
1,-1.18158675,0.194732703,-0.61917626,-0.685989848,2.15824874,-0.0373592747,-18.0513401,7.13166189
3,-2.8377094,0.356920191,-0.277919752,-1.19518827,2.09568481,2.17392092,-22.8858662,-5.88450527
2,0.823732015,-2.01623824,-0.445131609,0.91750722,0.984251573,1.10693536,1.75500846,-4.18808889
2,1.03927608,-1.7398364,-0.663876975,0.602626545,0.963790629,1.46346902,3.38278508,-4.30594587
3,1.37683774,2.42023549,0.38885008,0.826090604,0.409004512,2.10504816,22.9867592,0.908988893
1,1.11164668,0.271978735,0.342067621,-0.842019942,0.579587605,-0.0230622612,11.1011915,11.2993917
1,0.413480995,0.944499044,1.01064194,-0.0211941642,0.154807097,0.288872826,16.1512222,11.1889086
2,1.33940887,1.56730027,1.10445229,-0.251987469,0.0319183699,1.07255892,19.0272713,3.0203352
2,-2.04731653,-0.115682479,-0.280443319,-0.79554683,1.910921,0.79809424,-17.4564762,-1.85908961
2,-1.5668152,-1.63354145,0.81481214,-0.311373703,1.38319356,1.35650721,-10.1292839,-4.65170431
1,0.548156528,-0.761977705,-0.769781474,0.519192622,1.1349147,-0.143604856,1.20757484,10.3292017
1,-0.13161472,-1.07801988,0.422475784,1.17296304,1.30134563,0.134664406,-3.8135221,9.65686035
3,2.29090871,2.3060483,0.97086785,-0.270245617,0.318760627,2.21247567,21.650444,-1.30694377
3,-2.56135588,-1.14186485,0.333487888,-0.587801476,1.95047795,2.25507293,-13.0364571,-10.1846533
3,2.72959034,-0.603418441,-0.144510023,-0.446339686,0.695682535,2.20228336,13.1383419,-6.89200592
2,1.41888813,-1.54834636,-1.13210448,-0.0231233012,0.714500011,1.21297915,5.86888742,-3.42837453
3,2.93538946,0.521377242,0.205062765,-0.897889857,0.486470868,2.19793132,15.7497473,-5.21767569
3,2.96957935,-0.0123520219,0.372334418,-0.919516361,0.529764833,2.36876146,15.1292572,-5.77675962
3,-2.03977198,-2.56433977,1.33201514,-0.0623100459,1.4843766,2.17267032,-8.80359936,-11.5313692
2,0.552011862,1.73862908,0.423524472,0.256814106,0.126273537,1.38776459,22.1245518,3.86813617
3,-2.5585536,-1.65356199,1.11266265,-0.439379038,1.60510655,2.19306494,-11.6901884,-11.2799683
3,-1.68495657,-2.46648175,0.934662617,-0.110896155,1.56455673,2.10735935,-8.14955139,-10.9216728
2,0.289934406,-2.29255524,0.184787437,0.695889004,1.49955855,1.53258534,-1.79602671,-5.85183382
2,1.20192298,-1.76683833,-0.73813329,0.735892584,0.86441063,1.09261363,3.43314695,-3.92228222
1,-0.58439332,-0.200714677,0.626550787,-0.530806604,1.75423393,0.169025124,-12.6185207,8.87114906
1,0.390036192,0.990312247,0.822248702,0.376970916,0.237468315,0.0407646624,17.1547031,11.4369011
1,0.812935006,-0.138191959,0.214797485,-0.631247661,0.795009889,-0.134870388,10.1234407,10.7784109
3,2.98929052,-1.10540218,-0.569877425,-0.934534201,0.712786507,2.0667915,12.573266,-8.0637455
3,-0.507528755,-2.83862979,0.502131462,1.13720536,1.02245833,1.9386833,-3.53729486,-10.11905
2,-1.73544242,-0.36365761,0.573510724,-0.83657703,1.5539928,1.19199849,-14.6078424,-3.139853
2,-1.59336622,0.481673281,-0.64649187,-0.889026336,1.94900357,1.01478058,-19.1557617,-0.590416849
3,2.49949584,-1.78474098,-0.829360555,-0.378540838,0.808836402,2.23932719,10.2425556,-9.02716637
3,-2.13262131,2.81564099,-1.11591589,0.0333648774,2.25483804,2.44345644,-24.6776371,-1.51058841
2,0.879407134,1.95647078,0.938649788,0.229994134,0.552144134,1.02163422,20.8136559,3.57969284
1,0.0709982604,-0.89033475,-0.256241603,1.33552753,1.29948213,0.034327646,-2.04201603,10.2478256
2,-1.33033153,-0.913794106,0.753142298,-0.369074379,1.57890887,1.05965386,-11.4572802,-3.16291189
1,0.403175459,-0.778356343,-1.22546004,-0.212186432,1.26280342,0.246882115,3.42843151,10.1573925
3,1.3200661,-2.48201705,-0.752550549,0.771665818,0.799642604,2.09121861,5.03492641,-10.0222149
3,-2.52216382,1.40497744,-0.781033982,-0.227533905,2.19408346,2.34957463,-24.0226746,-3.10891938
1,-0.720667976,-0.322100863,0.684180278,-0.923965029,2.10437016,-0.192631033,-13.384964,10.4118166
2,0.940802956,1.73450503,1.17968586,0.588669709,0.246787029,1.00857301,20.6722889,4.21095085
2,-1.35340278,-1.00199856,0.869088299,-0.520759365,1.50365437,0.891314427,-11.4960899,-3.06686831
2,0.460668196,-1.58140212,-0.276088526,1.06706858,1.32632945,1.04591857,0.139276594,-4.15633202
1,0.273191713,-0.869497782,-0.633910868,1.11677114,1.21186903,0.0506499557,-0.672574401,10.2720947
2,1.64269934,1.10608906,1.37413231,-0.518640613,0.306560385,1.15509337,17.3011761,1.804932
2,1.37876255,-1.48127327,-1.10265388,-0.00609378683,1.08349111,1.21542586,5.5865407,-3.82435179
2,1.91887336,0.98045432,0.722483017,-0.536247282,0.260301913,1.14720162,16.2983437,0.860617042
2,1.42881314,1.44499693,0.819283435,-0.274552567,0.551428304,0.955110916,18.4788742,2.51880765
1,0.559052496,1.10420634,0.976033688,1.03983742,-0.0622502549,-0.0197321337,18.3976994,10.9802999
3,-2.94158182,-0.958738152,0.723435247,-1.02088451,1.7481792,2.16634954,-13.7660236,-10.7587595
2,-1.65490618,-1.2254677,0.960043394,-0.397680369,1.64639195,1.03488445,-11.2172422,-3.86517286
2,-1.88029521,-0.784747088,0.640141135,-0.757607938,1.5331131,1.09760604,-13.6094408,-3.49077582
1,1.06670285,-0.281692098,-0.0229462042,-0.971757681,0.778411619,0.0796569397,9.29526806,10.788043
1,0.755628398,-0.966397093,-1.17032361,0.399183432,1.11174113,0.268541927,2.28662992,9.82177162
3,-2.7337455,1.0640431,-0.772463015,-0.71502445,2.10131702,2.0014052,-23.5266781,-4.1805439
3,0.846649116,2.94919284,0.387316904,0.693206593,0.18378913,2.1501533,23.4666901,1.7798357
1,0.907817236,0.662928385,0.875345741,-0.831141704,0.0648707152,0.0987771276,13.0310402,12.127883
1,-0.917297336,0.11171129,-0.0132305693,-0.716136214,1.81679523,-0.041499483,-15.5270662,8.55243206
2,1.90617399,0.585811849,0.610108943,-0.649808101,0.653616478,1.25609436,15.201045,0.0616945103
3,0.866597655,2.8460979,0.673757408,1.10493808,0.387642884,2.22162214,23.9762325,1.52966619
1,0.65779497,0.332424064,0.381479514,-0.972169166,0.31923202,-0.0271022614,11.5534563,11.064929
3,1.29703978,-2.74531384,-0.722616688,0.396016277,0.866951357,2.46615663,5.35982323,-11.1297245
1,1.02703405,0.403606921,0.681927926,-0.571586857,0.566413802,-0.0239382592,12.5531092,11.2932053
1,0.338026493,-0.977212831,-0.749034943,0.664619699,1.07023756,-0.0325037996,0.293896675,10.0128002
3,1.8688933,-2.27219643,-0.839673549,0.215945326,1.11580902,2.31398157,7.03984499,-10.2794075
1,-0.102083443,-1.13627158,-0.631375165,0.919129104,1.52963374,-0.264628829,-0.982514977,11.0479088
1,0.371922293,0.80811518,0.963312397,0.114773532,0.244940365,0.340964055,16.343401,11.2459831
2,1.86478589,0.205667771,0.162927724,-0.999131911,0.54659589,1.11652162,13.4695911,-0.526350141
2,2.00909308,0.270592699,0.561548784,-1.08423902,0.686433501,0.961018373,14.128231,-0.172289044
3,2.27648681,-1.85559068,-1.06331752,-0.215923573,1.05571897,2.24011178,9.29338169,-9.18898296
2,-2.12664788,-0.0937132641,0.574032671,-0.903308007,1.98405785,1.25405266,-15.8990221,-3.64579105
1,-0.597131677,-0.222544915,0.475767533,-0.517929251,1.67419261,0.263333621,-12.9791174,8.56726742
2,1.93998281,0.899678754,1.24109734,-0.494737314,0.417304543,0.787827246,16.442955,1.68684375
2,1.20649486,-1.42477278,-0.992219112,0.21291167,1.00527081,0.981205753,4.96508265,-3.44398046
2,1.38128049,-1.27352349,-0.949427382,-0.413341438,0.613040501,1.05057762,6.9204874,-2.75487471
2,2.06593083,0.0598561516,-0.106250779,-0.807224411,0.934412988,1.10567511,12.4304256,-1.14673841
1,0.553759099,-1.02193887,-1.12438672,-0.371498673,1.27038445,0.17378109,3.64266753,10.1092978
2,1.41961542,-1.56191778,-1.00522951,-0.0368080727,0.509037393,1.00491007,5.903543,-2.993325
3,2.95474944,1.35894699,0.955680537,-0.608471976,0.713098967,2.21086495,20.0052929,-2.62854385
1,0.420471271,-0.963418046,-0.565024503,0.254438996,1.30326696,0.230628354,1.53793693,9.39739799
3,1.53436388,-2.7421725,-0.763825687,0.0576041973,1.1612149,2.21624527,6.16219044,-10.9896603
3,1.07205408,-3.04268624,-0.790753913,0.919804886,1.00887009,2.22537307,3.88031268,-11.1541233
3,-2.75121152,1.45729428,-0.697836007,-0.76761105,2.17933936,2.32119821,-23.9022331,-3.82612228
1,1.24641244,-0.0906355591,-0.147174925,-1.00170724,0.683534433,0.0271973842,9.23938847,10.8803043
1,-0.746433279,0.163348839,-1.31848656,-0.360172232,2.00800609,-0.132062165,-19.5469398,7.34671307
3,-2.97697417,1.06642596,-0.932225826,-1.1384112,1.79671738,2.15523146,-24.2091522,-4.88695002
1,1.00853937,0.18849873,0.534127978,-0.784930337,0.183113648,-0.534485309,11.3627729,12.1242752
3,0.0588685953,-2.85668177,-0.0923543351,0.943952913,0.890928456,2.11949368,-1.66694593,-10.3233452
3,1.64617818,2.34236268,0.658692269,0.457087406,0.406428034,2.28849564,22.6760483,0.105860628
2,-2.10811836,-0.567200727,0.42286437,-1.01879232,1.65057656,1.03782788,-14.9154844,-3.46885347
2,-2.00671538,-0.175047353,0.3708611,-1.15298164,1.8351022,1.34505974,-16.1547756,-3.39114165
3,-2.74192523,0.876232142,-0.285231679,-0.955745412,1.88252609,2.18884387,-23.2611008,-4.86861992
1,0.386790526,0.757112523,1.16966914,0.272349442,0.1439464,0.150266011,16.4799671,11.7668686
3,1.2070543,-2.91623231,-0.50509241,0.80799498,1.30385233,1.87956918,3.72254372,-10.6417894
2,2.17914943,0.180244142,-0.00251220975,-0.98766185,0.768345903,1.17804999,13.0421724,-1.17289627
2,-1.6956877,-1.24919705,1.15132583,-0.0384180827,1.59604579,1.01694943,-10.353404,-3.85776687
2,-0.996449573,-1.65878921,1.20438758,-0.354267476,1.23361916,1.33825255,-9.03957653,-4.83629227
1,-0.370769898,-0.558794753,0.660981989,0.730733869,1.29472913,0.122389043,-5.9077158,9.56520748
2,-1.84140026,0.950248213,-0.705332239,-0.213605822,2.13188083,0.938951782,-20.6896629,0.0617726892
3,-1.50864705,-2.43100457,0.735444039,0.555769351,1.6954396,2.32412225,-7.14533997,-11.0690622
2,1.8509515,0.672266917,0.575320279,-1.05976895,0.155494039,0.731237234,14.6568813,0.963784993
3,-3.06698822,-0.995410466,0.995365652,-0.518041617,1.86683121,2.14054122,-13.3479662,-11.3845453
3,1.83292766,1.94258887,0.885528316,-0.0245684213,0.334735637,2.09587599,21.6797504,-0.613184035
1,0.0093235062,0.45765531,0.79040803,0.768239234,0.0724019208,-0.00941477737,17.9301929,12.5691576
2,-1.99602162,-0.805192402,0.943118317,-0.192579253,1.71336106,1.07887398,-12.230381,-3.86605191
2,-1.66998628,0.8941315,-0.825694529,-0.287194987,2.28497046,0.919226898,-20.6146603,0.468257427
1,0.435281521,1.10840742,0.820026458,0.510931646,-0.0914553739,0.0100828942,17.6368732,11.3162956
2,1.24010113,1.4612214,0.899416921,0.0534893794,0.243776058,1.41009233,19.8658981,2.62375832
3,-0.528745948,-3.54068978,-0.192294486,1.03675742,1.3381956,1.99481612,-2.34129214,-11.1654854
3,0.971197782,2.88231496,0.944431452,0.743056113,0.319565799,2.04752449,23.5724049,1.29457426
3,-2.23465237,-2.38369081,0.99088981,0.273068083,1.44914122,2.19084006,-8.35600471,-11.6301165
3,-2.72578854,-1.43818913,0.961471058,-0.350596519,1.60184702,2.39408445,-12.1654873,-11.2524147
3,-2.40547769,-1.65600422,0.919150466,-0.267103678,2.0534107,2.19964364,-11.3086014,-10.9439602
2,1.77602262,0.733352975,0.519836733,-0.654392438,0.499223656,1.03405913,15.339736,0.548186183
3,2.78556623,1.55397985,0.946330774,-0.400918961,0.139117839,2.48116133,20.6494732,-2.3032434
2,-1.19275737,-1.56867402,1.16064524,0.15479619,1.27702959,0.797076412,-8.59038734,-3.76467562
3,-2.76630302,0.87670602,-0.865000727,-0.576364372,1.62234399,2.47694312,-24.3632183,-4.43553066
3,0.139345293,-2.90065644,-0.396325846,0.823402524,0.968615052,1.97457116,-1.26746094,-10.1636028
2,-1.41398379,-1.18349357,0.819952102,0.171023233,1.56708485,1.14159787,-9.74261093,-3.43200946
1,0.687015907,-0.689400508,-0.998103776,0.198773554,1.13029421,0.151077313,2.44014978,10.1679487
3,2.78826231,-1.8527809,-1.20267276,-0.389690267,0.871100232,2.19449962,10.4649029,-9.51161289
2,-1.83987694,0.640174486,-0.567989223,-0.622406591,2.08898787,1.03066872,-19.8245449,-0.461091936
2,-1.95978231,-0.243604192,0.546826276,-0.952898123,1.75732104,1.40188074,-15.4380312,-3.6823771
1,-0.924424006,0.690783549,-1.15632264,-0.26724615,1.92568111,-0.269919168,-19.3773632,5.81977558
2,-0.664661897,-1.83206057,0.686267064,0.809400128,1.30350644,0.924700866,-4.58665228,-4.27902746
2,1.26473321,1.29827255,0.906484,-0.0410889006,0.140573202,1.26746821,19.3903561,2.63744283
1,-1.22368609,-0.131817036,-0.324073404,-1.18914464,1.96672736,-0.10254898,-16.4570656,8.16516209
2,-1.84644914,0.0793227118,0.0278886231,-0.936771913,1.95282304,1.18741449,-16.9807014,-2.5041995
3,3.00939323,-0.0710684993,-0.148502251,-0.920161113,0.635169589,2.43099124,14.4805651,-6.28725958
3,1.0604417,-2.63747004,-0.715874801,0.492486743,0.926708711,2.26787692,4.69036007,-10.6867304
2,-1.6560624,-0.359550484,0.696624186,-0.583097927,1.80560557,0.719486839,-14.0170498,-2.62859797
1,-0.854718357,-0.698117519,0.698987855,-0.939945034,1.98071624,-0.14455585,-12.8227892,10.8208036
2,1.52221256,-1.69054524,-0.987899682,0.0668651093,1.34865916,1.52448941,5.58009911,-4.63917494
2,-0.0704238665,1.90098316,0.19843149,0.777731523,-0.0213742103,1.1822245,23.0481148,4.77043676
3,1.28937253,-2.74863123,-0.701567489,0.511866413,0.986830449,2.3051046,5.062572,-10.8109636
3,-1.13781999,-2.69387757,0.527142267,0.859597542,1.0139268,2.26286925,-5.00585842,-10.7591267
1,-0.858220297,0.54089504,-0.662914159,0.0575069179,2.47045208,-0.0530350715,-20.3974857,7.00895596
1,0.95863063,-0.354717907,-0.94223979,-0.707920867,0.779148437,-0.440345222,6.86420012,10.719182
2,1.9859415,0.0345893054,0.0548733622,-1.06509732,0.688450812,0.962768295,12.7113123,-0.613566339
3,-1.96411821,2.17679824,-1.03559386,0.141329709,2.22037216,2.30330512,-24.2389336,-1.63823652
3,-2.1982551,-1.9859206,1.02934271,-0.335037697,2.10473007,2.24052587,-10.4830456,-11.0991392
2,-1.23679777,1.1247389,-1.31260816,0.319870233,2.28545463,1.37575197,-22.0940075,0.911505759
3,-2.75452079,1.14494263,-0.578757296,-0.249264309,2.58931927,2.26360598,-23.348011,-3.46128511
1,0.198850691,1.24587748,0.823470451,0.672074242,-0.0182971893,-0.243134448,18.0808067,11.4954329
1,-1.29956032,0.364372641,-0.582980083,-0.739411283,2.30852577,-0.198732308,-17.9881992,7.0515995
1,0.71522045,-0.132367667,-0.167064586,-1.07707382,0.489919305,-0.125264238,9.04679585,11.3365116
1,1.06215485,-0.452167084,-0.86698848,-0.595073813,0.779742193,0.0892308568,6.89190292,10.3524532
2,0.289610158,-1.96045358,-0.278448974,1.1320986,1.08798452,0.976488447,-0.476116061,-4.40824366
3,3.06985992,-0.47731593,-0.696900668,-1.12796612,0.384680177,2.09395846,13.6937199,-7.37689209
1,-0.0744707564,0.881802208,-0.179926593,0.934242844,0.324129552,-0.258824816,19.6132984,12.4200182
1,0.690130149,-0.498120771,-1.12783898,-0.416140723,1.24920403,0.0377038983,4.44980717,10.2984934
3,2.91850433,-0.849093415,-0.72645626,-0.475389719,1.05566888,2.12190522,12.1376963,-7.52729559
1,0.140129828,-0.990732806,0.258129073,1.06809529,0.908010199,-0.0524291735,-2.8874352,9.61454868
1,0.223257365,-1.18932633,-0.720296463,0.814774562,1.46864281,-0.228765472,-0.356037408,10.945219
2,1.04453643,1.6278723,1.31171495,0.40204516,0.212160808,0.912217948,20.0888004,4.14736032
1,0.148928802,-0.89852958,-0.153265691,0.55156399,1.13098127,-0.158739506,-1.08632457,9.32707596
3,-0.610235689,-3.08085789,0.479536738,0.477771467,1.2834291,2.33012242,-3.95188689,-10.8865528
3,2.16474439,-2.07894134,-0.957090288,-0.105462639,0.833908087,2.29587823,8.79354,-9.73204136
3,2.72423149,1.74612889,0.958633876,-0.0454058102,0.662007352,2.2208084,20.8817959,-1.92429221
3,2.60957842,-1.07064094,-0.294848847,-0.66916164,0.7884863,2.17372068,12.4977732,-7.72029352
2,1.0614844,1.84089679,0.955981381,0.376670392,0.263724319,0.857198135,20.4672661,3.86973786
2,1.56576474,1.56890274,0.756920577,-0.193891663,0.506619743,0.767957897,18.4152203,2.69420624
2,1.68335652,-0.488741916,-0.687873361,-0.710776641,0.75130432,1.14814559,9.96972084,-1.43051541
3,-1.98201346,-2.18918102,0.949450183,0.203876275,1.39055465,2.10473092,-8.41115475,-11.2625723
1,0.955230784,0.15073772,0.315467164,-0.966836887,0.586422302,0.244360304,10.8403816,10.8701134
3,-2.73943806,-1.2193798,0.837835987,-0.657968114,1.71851741,2.37366503,-12.8087082,-10.9809427
3,-1.44576259,-2.90413993,0.709690498,0.444145914,1.79010084,2.47363457,-6.6299324,-10.7941656
1,0.585726706,-0.0810621327,-0.843796443,-0.65611836,0.756480025,-0.068483107,7.0300293,10.8918753
2,-1.54471895,-1.51074393,0.845072092,0.176347371,1.7378264,1.13719094,-9.69497967,-3.88560319
1,-0.974006257,-0.340357292,0.476226806,-0.761592882,1.57624777,-0.0702696176,-13.4900246,9.24853516
1,-0.240282138,-0.977807044,0.39705567,0.891675048,1.59672989,-0.0919874165,-4.57567549,9.67676163
2,1.67559094,0.230301391,0.507957733,-0.823453788,0.638626009,0.927402176,14.0459652,0.304520935
2,2.1465692,-0.759333983,-0.850665729,-1.00220274,0.635217395,1.09036815,10.0909472,-2.18754292
3,-1.74121977,-2.63601878,0.770831027,0.959676411,1.59967675,1.99971227,-6.61499548,-11.5195093
3,3.04498151,0.315860334,0.398653728,-0.905808779,0.650345184,1.95441571,15.3253946,-5.07205057
1,0.22801729,0.817196158,0.961240488,0.42895722,-0.0549098378,0.10666963,17.2620029,11.9813833
3,2.47993097,-1.83910779,-1.10432879,-0.207561415,0.550259548,2.28819531,9.93012619,-9.68377972
3,-3.03277065,-1.3890189,0.954597431,-0.694466322,1.36642089,2.04520265,-12.8338747,-11.6462803
1,-0.890607952,-0.40251049,1.00423162,-0.530881698,1.41290887,0.0613104403,-11.207839,8.84784412
3,2.01993443,2.4313598,1.04546444,0.192104508,0.149023237,2.26080711,22.2659721,-0.755762458
2,0.82043994,1.90441402,0.747646877,0.58549766,0.0418212207,1.06446476,21.4748688,4.11539698
3,1.24749464,-2.73441533,-0.888493029,0.634748672,1.25609182,2.44196133,4.60010242,-11.2393055
1,-0.714273033,-0.793497182,1.00905486,0.477063292,1.64937533,-0.0390853938,-7.45614386,9.61583996
1,0.232105937,1.17151589,0.0362106497,1.19873759,0.0360537897,-0.22442329,19.5889931,11.8787117
3,-1.6163232,2.53803082,-1.2307227,0.18582717,1.81621974,2.33662535,-24.3360291,-1.14127028
1,-0.73258104,0.369403119,-0.851629281,-0.903576828,2.27852661,-0.0652131462,-18.7033329,7.44482565
1,-0.674784213,-0.736843682,0.993205241,-0.513089428,1.62156133,0.189464382,-10.7504406,9.31838703
1,0.935322416,0.693608222,0.976260505,-0.246469184,0.303979229,-0.124519505,14.3092709,11.5094299
1,0.888774338,0.553445557,1.14116676,-0.532314379,0.467511611,-0.155175205,13.5686903,12.0313892
1,-0.603694513,-0.221864944,0.678818981,-0.593249356,1.87710864,0.153364501,-12.708869,9.21554089
2,1.80736869,0.773152461,1.003731,-0.23025307,0.244684638,1.01545836,16.6757946,1.35701466
1,-0.739822058,-0.489076269,1.16532556,-0.233258934,1.28324983,0.218784282,-10.1936607,8.71157455
3,-3.02856081,-0.701705123,0.545999014,-0.986295211,1.90358152,2.25700661,-14.2098923,-10.5800219
2,0.81665888,-1.78827971,-0.653119821,0.749071583,1.07150382,0.982334185,2.4969604,-3.91940856
2,1.71582442,-0.626279406,-0.693870247,-0.557675372,0.797919506,1.07835658,9.44893837,-1.68892741
2,-0.216951158,-2.01431682,0.139857934,0.713386792,1.56793167,1.05742837,-2.61677885,-4.98028708
2,-1.96542139,0.743552276,-0.497299571,-0.359303737,1.87949425,1.12692268,-20.3079586,-0.565156579
2,-1.60888573,-1.17300998,0.776539756,-0.321715555,1.45833364,1.19738041,-10.9998064,-3.91640282
1,-0.0808761194,0.978738606,0.512241673,0.690763065,0.0484559145,0.165262387,18.4019833,12.2384672
3,-1.42846892,-1.96467957,0.898328598,-0.0977766721,1.43412466,2.46824199,-8.54000473,-10.451395
1,0.307349538,0.999668036,0.357130534,0.862917182,0.055239941,0.0962780042,18.7881565,11.8132524
1,-0.00702845528,-1.04129541,-0.791598978,0.870419919,0.762225691,0.235227942,-0.158936501,9.26546192
1,0.900066989,0.472171202,0.758232058,-0.698552165,0.570959311,0.121966062,12.6543522,11.3576441
1,-0.880148848,-0.226950993,0.598728217,-0.641681228,1.3630275,0.138332203,-12.381176,8.35394478
3,1.52977697,-2.57481527,-0.424366119,0.533508191,1.05777532,2.04219449,5.65083265,-10.4190693
3,-2.6960365,-1.3875224,0.665795506,-0.704349513,1.90704957,2.09128737,-12.6420641,-10.6382151
1,-0.721000487,0.629965034,-0.793394777,-0.105358637,2.29304604,0.294456514,-20.3319912,6.50341368
2,-1.0154359,-1.33424256,1.04254339,0.602310827,1.85000938,1.05644395,-7.7855401,-3.52999234
3,-3.29382354,0.0355335434,-0.256428712,-0.95358779,1.89011596,1.9749863,-22.1199341,-6.12720346
3,-2.92704702,0.507534917,-0.450414733,-1.0994485,2.33926521,2.21521827,-23.2651711,-5.66794062
2,0.891185941,1.58461349,0.874805295,-0.140346217,0.214436836,0.766312734,19.3737984,3.80408001
3,1.42831767,-2.1516568,-0.854932949,0.541086832,1.06258968,2.13250394,5.78624153,-9.737854
3,1.18018855,-2.56775546,-1.23674305,0.622090261,0.998912335,2.07414989,4.65342999,-9.84263992
1,-0.393920367,-0.843935784,1.2526392,0.420448477,1.23142822,-0.0335597124,-7.12622023,9.06235409
3,2.29304002,-1.48571049,-1.06917804,-0.177965015,1.02206156,1.94960946,9.72769833,-8.538867
1,0.0758811236,-0.957387907,0.0756076836,0.958225359,1.27825918,0.00500987433,-2.72306895,9.93554974
2,-2.06659229,0.563052854,-0.512747896,-0.691836999,2.02611096,0.915192001,-19.6610737,-0.982125163
2,-2.10721235,-0.545273555,0.16560526,-1.03366555,1.98182265,1.19542636,-15.6711321,-2.90460229
1,-0.679388726,-0.842943982,0.809412708,0.239614478,1.51455299,-0.290458652,-7.90795803,9.60835838
3,2.71671946,0.662857095,0.426193514,-1.12898398,0.595603359,2.14896137,15.8556538,-4.74217224
2,-0.89115658,-1.57696735,0.451556336,0.946305049,1.36161141,0.743631969,-4.651371,-3.86926007
2,1.84744131,-0.15038915,-0.385147227,-1.05356042,0.703368628,0.923331575,11.5174227,-1.00118852
3,-1.84235331,1.94815894,-1.10667845,-0.133219457,1.97606337,2.32673546,-23.9657288,-1.66900253
3,1.10776514,-2.75545132,-0.862245122,0.632254695,1.02842805,1.95907584,4.31221294,-10.3632851
3,1.09107582,2.85613125,0.936060428,0.765029291,0.283970753,2.27049777,23.7356701,0.943128765
1,0.2071784,-0.918778342,-0.497766938,1.08452105,0.928253057,-0.1774163,-0.892438471,9.97054577
1,-0.880751895,0.631979386,-0.83005397,0.0852756471,2.04897996,-0.0126126214,-19.8668804,6.239429
3,-1.18831673,-3.03647755,0.724757007,0.631690173,1.21610916,2.14499553,-5.36285639,-10.9944258
2,-2.0232276,-0.108740734,0.445518725,-1.10769237,1.8802977,1.0263053,-16.0715714,-3.01463652
1,-0.509632068,-0.795183071,0.953042421,-0.295111905,1.52056946,0.242858348,-10.1136112,9.18320084
3,2.93565296,-0.0577326108,0.123948977,-0.926769621,0.697385375,2.02289553,14.6659727,-5.67201614
1,0.500064172,-0.669402009,-0.993665472,0.428649524,0.905131661,-0.0449954389,1.66874433,10.4200068
2,-0.636425678,-2.01756726,0.47542855,0.537293248,1.4819497,1.13477025,-4.09224415,-4.80573606
2,1.16128271,-1.18525144,-1.19015815,0.427559891,0.5905232,1.02475975,5.0778327,-2.78705359
2,-1.40590117,1.49318802,-1.27231431,0.0961974377,2.36270649,1.07998286,-21.9392776,0.979647756
1,-0.803104578,-0.623630271,0.706072523,-0.823859418,1.99698018,-0.0243380448,-12.6453123,10.4669857
1,-1.1941637,0.739727799,-1.04908081,-0.515981523,1.73083239,-0.0229011736,-18.9056034,5.72915316
1,-0.979424981,-0.780883886,0.846558424,-0.59411242,1.30718825,-0.0842185157,-10.8490305,10.0005455
1,1.46512796,0.0296718507,0.183391228,-1.17947746,0.518655749,-0.243535633,10.1248808,11.8411207
1,0.439771667,-0.866519749,-0.848692243,0.647957121,1.06715707,-0.287496864,0.652833521,10.5893946
1,0.337115516,0.922161001,0.501006506,1.19149441,0.0264650769,-0.0884468999,19.0405121,11.5687895
1,0.0348551152,-0.943045138,-0.228768621,1.09167588,0.917855355,-0.14035464,-1.68079758,9.74531078
2,-0.0422992308,-1.945351,-0.0410728168,0.990610642,1.42717293,1.28430351,-1.69501686,-4.92900181
3,-3.05872253,0.975389503,-0.405810875,-0.976448216,2.43983761,2.33953317,-23.6847935,-5.20222282
3,-0.324539472,-3.24076804,0.246731761,1.06825627,1.18855565,2.37476298,-2.78765869,-10.7754431
3,2.05190374,-2.50453947,-1.03777888,0.113053955,1.21954083,2.21265296,7.50565958,-10.4142971
3,1.9589202,-2.37587544,-0.856682054,0.168959563,0.746854983,1.71793764,7.34025383,-9.52093315
1,-1.06428377,-0.482954824,0.611098345,-0.610527809,1.92086086,-0.118608639,-12.6126041,10.0495901
2,1.57715633,-1.02976348,-0.92562117,-0.501414289,0.655812329,1.28004836,7.88506317,-2.52328205
3,-0.083417455,-2.67956913,-0.361227484,0.954517725,1.47631701,1.99820323,-1.66906404,-9.71452141
3,1.75599779,-2.228712,-0.795957,0.281043282,1.05804022,1.9734745,6.68408346,-9.81898308
3,-2.63805802,1.22603117,-0.795955026,-0.451598233,1.76398763,2.10940828,-24.2535763,-3.81211352
3,2.99216605,-0.100467832,0.497401055,-1.33258859,0.789438053,1.80922458,14.6668568,-5.02368307
2,-1.89207855,-0.340171081,0.217542019,-0.758656652,1.92920762,1.00005929,-15.5270357,-2.56983638
3,2.42391811,-1.49345467,-0.850124356,-0.52566578,0.744191239,2.29161495,10.7318115,-8.66227722
3,2.91246725,-0.481162509,-0.244718571,-0.989449641,0.777831558,2.3253893,13.7882347,-6.7404542
3,-0.344959286,-3.04679524,0.219160866,0.898048069,1.42582725,2.21153475,-2.85277414,-10.4027824
1,-0.956258735,0.0770035553,0.0347480284,-0.82310791,1.76621295,0.14722614,-15.3120337,8.6305809
2,-2.30547243,0.585324267,-0.175620379,-1.41080436,1.87428427,1.06082289,-18.723196,-2.17213273
1,-0.857744752,-0.239118177,-0.146100389,-0.762311637,1.53791662,-0.0234527417,-14.9582787,8.5193367
3,-0.342456105,-2.98639329,-0.120169169,0.787276762,1.24926566,2.01424403,-2.2883265,-10.1951246
1,1.06584579,-0.253560481,0.239689803,-1.09500849,0.366138468,-0.280427834,10.0201635,11.6000967
1,-0.328823178,-1.17233122,0.571720341,0.680820609,1.45732812,0.0616102789,-5.24297523,9.53525162
1,-1.06191345,-0.28964356,0.148144424,-0.919373576,1.87609091,-0.071721851,-14.6389551,9.20084953
1,0.52794898,-0.929073494,-0.701112736,0.53321851,0.799761086,-0.115316779,0.914814115,9.85035896
2,-1.88248714,-0.820658028,0.955738164,-0.799354226,1.48592372,0.921330641,-13.1152201,-3.36391735
2,1.72540549,-1.19226162,-1.23697676,-0.0194109085,0.708317891,1.00413036,6.50254583,-3.04566169
1,-0.602604826,0.545322755,-1.17363171,-0.190591493,2.17716364,0.24780574,-20.2097187,6.01242685
2,-0.535367226,-1.88070701,0.0907019395,0.829135031,0.991880661,1.40579442,-3.07333875,-4.56789398
2,2.23772235,0.353535832,0.588310942,-0.97772912,0.445843748,1.23471252,14.584465,-0.614564061
3,2.63644802,-1.54300478,-0.833888444,-0.642514203,0.803389982,2.10979872,11.1006422,-8.7682457
1,-0.531686901,-0.869524069,1.02968197,0.545210233,1.22534808,-0.129982684,-6.81485271,9.36091709
3,0.72132212,2.82663471,0.850558126,1.24342275,-0.0987789878,2.4467602,24.3606796,1.60816753
2,1.97549407,-0.737309865,-0.678532597,-1.1964169,0.856217095,0.984855281,10.3706017,-1.87872839
3,1.82562889,2.2450107,0.689109462,0.155372548,0.274790613,2.26482948,22.2149258,-0.391183257
1,-0.786636217,0.548790656,-0.831451799,-0.0601718368,2.24289956,0.220778242,-20.0504818,6.63963318
1,-0.9497662,-0.772721073,0.913136057,0.0598055773,1.8812165,-0.355799853,-8.79414749,9.88088894
3,-2.61480647,-0.987021788,0.633386656,-0.799267588,1.99104903,2.42002801,-13.3307123,-10.3596573
1,0.30019491,-0.923680826,-0.683220259,0.481399638,0.898869265,0.000263172232,0.689753115,9.59928608
2,1.06030611,1.83236032,0.784242579,0.482358054,0.400474495,1.30309522,21.2074394,3.21043849
2,-1.7450096,-1.43195811,0.694336242,-0.227409853,1.54151638,0.746191417,-10.5540218,-3.24325466
1,0.418356426,0.861568748,1.05980624,0.258552726,0.192948274,-0.162996235,16.5401268,12.0732603
1,1.12393438,0.328827792,0.786384528,-0.904061503,0.587720962,-0.220925272,11.9813643,11.8709917
2,1.81659092,-0.259517535,-0.331588198,-0.90415747,0.608952246,1.19286251,11.3634996,-1.14998996
3,2.65885987,0.724012236,0.204453878,-0.581470253,0.651327962,1.98801075,16.1429253,-4.55387545
2,-1.24773431,-1.29420788,0.937748145,0.0402699839,1.43763165,0.9072406,-9.33448601,-3.37524199
1,0.963640035,-0.299733373,-0.478253493,-0.966387469,0.907493938,-0.178658189,8.10197449,10.8595867
1,-0.626808432,1.13410538,-1.05582131,-0.315272759,2.02688151,-0.173600814,-20.0703068,5.4062624
1,-0.0259728589,0.79586254,0.323764977,1.20031792,0.107985005,0.0664636645,19.1071682,12.3562918
2,0.511371301,1.72433547,0.482871499,0.80629247,-0.0304022364,0.982861611,22.190218,4.68766308
3,-1.85990958,-2.25303809,0.768533112,-0.0170741966,1.56177908,2.34281153,-8.64046955,-10.9089584
"""]
if __name__ == "__main__":
    main()
