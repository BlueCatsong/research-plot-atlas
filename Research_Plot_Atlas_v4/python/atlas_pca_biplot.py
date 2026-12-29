"""主成分双标图  /  PCA biplot   ·   pca_biplot
同时绘制标准化数据的主成分得分和载荷方向
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_pca_biplot.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  清晰分群   /   prism   ·   首列为类别编号 1–3，随后六列为合成特征。
  02  重叠类别   /   ember   ·   首列为类别编号 1–3，随后六列为合成特征。
  03  非线性环簇   /   mineral   ·   首列为类别编号 1–3，随后六列为合成特征。
参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/users/explain/colors/colormaps.html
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
        "palette": "prism",
        "rows": 264,
        "cols": 7,
        "seed": 759842284,
    },
    {
        "name": "重叠类别",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "ember",
        "rows": 324,
        "cols": 7,
        "seed": 876811350,
    },
    {
        "name": "非线性环簇",
        "x": "Component 1",
        "y": "Component 2",
        "h": ["Class", "Speed", "Load", "Current", "Motion", "Force", "Torque"],
        "note": "首列为类别编号 1–3，随后六列为合成特征。",
        "palette": "mineral",
        "rows": 360,
        "cols": 7,
        "seed": 1128539328,
    },
]
KEY = "pca_biplot"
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
2,2.69670321,1.06785615,-2.10719019,0.742758157,1.07568335,0.275585
3,-0.183133349,1.46227387,-0.413838632,-1.63566534,-0.280619043,-0.986859408
2,2.71233479,-1.25512982,-1.88665547,0.452317614,-0.033081472,1.30401864
3,-0.439361987,2.16502226,-0.173398403,-1.46369548,0.793495616,-1.16378747
3,0.361901103,1.38715256,0.408704345,-1.31765703,0.851427791,-1.35170546
1,-1.47504858,-1.11512633,-0.0345436427,1.26410642,1.65277455,-0.115144107
2,2.14444986,-0.572719759,-2.28239164,1.44872179,-1.3089413,0.202308621
1,-1.51587125,-2.01251518,1.59882834,-0.346649442,0.17001642,0.3914912
1,-2.70397615,0.162438514,2.12949895,-0.533232997,0.961118057,1.27142769
2,2.13693838,-2.2091002,-2.01213587,1.01717242,-0.442499696,0.0799279371
1,-3.46415813,-0.516906532,1.78579717,1.04232442,1.72714914,-0.331945702
1,-2.65206237,-1.11888205,0.938737221,-0.0020924126,-0.497510507,-0.77302832
1,-3.25384479,0.942963275,2.12225378,1.23932928,-0.0870874936,1.14450333
2,2.30973054,-0.266193743,-2.81940702,-0.391270149,-0.178322934,1.42484274
1,-3.23461764,0.275243795,1.70126988,1.33957011,0.626960732,0.104601125
2,1.49320902,-1.52036374,-2.83516377,0.282742649,-1.08477942,1.43624657
3,-0.767391218,1.61541277,0.70749431,-0.830230113,1.64149964,-0.216080679
3,1.2343557,2.47958319,-0.504501041,-0.907259568,-0.28655267,-0.939125564
1,-2.5650689,-0.0248005941,3.13620564,-0.49683417,1.78816447,0.704355368
3,-0.327971879,1.96821802,-0.813699181,-0.259177896,2.6446091,0.00120487972
2,1.36513106,-1.94282238,-2.17979114,1.22063692,-0.248813777,-0.295657346
3,-0.832378217,1.05534116,-1.52315022,-0.436612625,1.0013604,0.0337680076
3,0.783011947,4.07886938,0.184706819,-1.08082755,1.11439347,-0.728253589
1,-0.771897183,-1.77063949,2.48862683,0.0458315827,0.549786622,-0.0859431427
1,-2.50847395,-1.90009286,2.45397378,0.443898293,1.53534983,-1.3123648
1,-1.34267051,-1.03396589,2.15248501,0.706287044,0.861333919,-0.727714418
1,-2.4463652,-0.116649618,1.70410575,-0.818671423,0.956485461,0.398511164
2,2.35617174,0.0604797645,-1.55368538,1.18741763,-0.449292922,0.819479983
1,-2.09375301,0.444504149,2.56211274,-0.405025372,2.22365699,-0.165992389
2,1.61374009,-1.73208632,-1.73227812,2.39641107,-0.634160971,1.44555844
3,-0.233322775,2.57546267,-1.2079912,-2.28891343,2.01576628,-1.15038053
3,0.24677337,1.52862004,-1.08604428,-1.69829047,0.291585136,-1.21355915
2,0.353616278,0.0507160852,-1.72723844,1.06662204,1.57154399,1.55120922
3,1.69743019,2.34011726,0.351910879,-0.0823440518,1.32510559,-2.07987632
2,1.2576891,-1.61536388,-2.4806762,2.84618699,0.42096118,2.030998
3,-0.302691239,1.25317106,0.341048672,-1.01427856,-0.0917620898,-0.518761198
2,2.61028352,-0.843920257,-2.98802389,0.202266365,-0.873325605,1.86950968
3,-1.16539401,1.88998322,-0.221955383,-0.268835617,1.40043958,-0.785002395
2,1.60820176,-0.293792201,-1.52439143,0.104196867,-0.178207632,1.10843691
2,1.30593721,-2.2605529,-2.47056938,0.837488066,-0.727835612,1.37746983
2,2.24417015,-0.948608384,-0.848210149,2.13874917,-0.0212845153,-0.459574838
1,-3.35912165,-0.786831747,2.35963081,0.165524572,-0.151408775,1.18914873
2,1.26607037,-0.386332489,-1.85324027,0.287269653,-0.429398339,0.928801176
1,-2.59097916,-1.24572931,2.07495977,-0.00364273409,1.77159595,-0.0935704282
2,1.16730785,-1.65684463,-1.13274134,-0.601072668,-0.820605228,1.8300431
2,1.07834627,0.107309537,-0.658404882,2.36280026,-0.0256580773,1.15762872
3,0.465715618,1.73942274,-0.154706607,-1.50969769,1.41726841,-1.35743494
1,-1.82873126,-0.716189113,2.68441803,-0.656113507,0.421453772,-0.523278103
2,2.35529277,-0.375155218,-1.78318636,1.53192346,-0.214529402,1.01090534
2,1.95395716,-2.50154899,-1.70059037,1.47696798,-1.42666234,1.46847864
3,-0.115646433,1.69067478,0.861671617,-0.741455613,1.47268151,-0.697431352
1,-1.09848158,-0.321375359,1.83719736,0.0665296078,1.7172895,-0.502005645
1,-2.94018108,-0.0323530413,3.05995746,-1.25970728,2.00423008,0.01677854
3,-0.875482011,2.43433498,-1.23384962,-1.01772182,0.971297248,-0.900227419
3,0.653815866,2.3099164,0.259802744,-1.05578591,2.18480427,-0.519800288
1,-2.81533512,-1.61018124,2.11838093,-1.16518281,0.162740113,0.287943484
3,-1.82451255,0.170260151,0.0374059488,-1.18234462,1.36026844,-1.32808936
1,-1.96293685,-1.41083639,2.64186778,0.267856728,1.16348758,0.980348941
3,-0.119776905,2.1633199,0.882549074,-1.1505738,0.663059245,-1.95063608
3,0.190429717,2.54998238,-0.356073492,-1.65148723,0.857887817,-1.59144441
2,1.63268477,-0.342738532,-2.03775686,1.48571506,0.464491802,-0.0861053147
2,2.73365293,-1.10317272,-1.87948664,1.70304214,-0.34009308,0.915715158
1,-0.947753202,-0.902913405,0.973488996,0.434364911,1.6803946,0.797230399
3,-0.415048197,2.20876767,-0.152512772,0.84395211,0.361534811,-0.732711847
3,0.180580329,1.82221453,-0.973038467,-1.18881608,2.2024545,-1.17739285
3,1.56317534,2.25231193,-0.148709613,-1.30352318,1.43611732,-2.45993388
2,1.5746642,-2.43997541,-2.72947752,2.01141053,-0.802805885,0.791093011
3,0.146373773,3.06925026,0.958074355,-1.58571405,1.78249095,0.756067073
2,1.06084612,-1.1786969,-1.98370983,1.75285741,-0.0748593264,0.521588402
3,0.542014362,2.63713547,-0.13006115,-1.39092852,2.10174213,-2.29762083
3,0.306509176,1.68276361,-0.216666905,-0.473359624,2.06663919,-2.22101219
2,1.72522218,-1.34247253,-1.06507857,1.00729033,0.139023335,0.941950594
2,1.55727506,-0.808779143,-0.84423704,1.43271971,0.392258976,0.683458073
3,1.48372712,2.474915,0.768355846,-1.79315251,0.973084394,-0.474873222
3,-0.361889611,1.12760558,-0.966334233,-2.56513794,0.43861225,-1.45057887
2,1.92943313,-0.691181771,-1.76761043,0.317942128,0.578894388,2.015892
2,1.49293188,-1.09551773,-0.793601569,0.69104588,0.537900782,0.81444997
2,1.97003918,-0.957347662,-1.11009697,0.652540491,-0.62184236,1.29610222
1,-2.5569701,-1.40047306,0.647652559,-0.101101096,0.615419063,0.697422359
1,-1.71265415,-1.56086993,2.95557086,-0.259492192,0.274914462,0.402059202
1,-0.549715989,-3.05253383,2.09812739,-0.539244541,0.920838188,0.813275501
1,-2.12208766,-1.51281322,2.03078018,-0.237177998,2.29214566,1.122382
3,-0.902836212,2.32769985,1.15438544,-1.10706159,0.26244658,-1.60840946
3,0.561796691,1.32138201,-0.266589936,-0.315484754,-0.0336864611,-1.6308548
1,-1.99222236,-1.13828429,1.18918973,-0.427650578,1.43752657,0.405092043
1,-1.62840425,-0.527828265,1.7540449,1.0171354,0.896675898,-0.291907152
2,1.61141649,-0.919294998,-2.45881157,0.347904181,0.351984234,1.10862563
2,2.32200933,-1.80002207,-1.62645681,1.46822012,-1.08860291,0.596535862
2,1.92815628,-0.822439916,-4.25681081,1.02936893,-0.335640801,1.23938745
3,0.533399459,1.69805582,0.135898154,-0.777712779,-0.419020454,-1.40706169
2,2.15832636,-2.78899342,-2.77723931,-0.55432416,-1.50167594,2.14548137
3,-0.272917916,1.96532277,-0.864254542,-0.788751957,1.31787652,-1.45997075
1,-1.98741556,-1.31590129,1.52252116,0.761220771,1.25340617,-0.581063109
1,-2.76445416,-1.32919156,3.82833271,-0.355514313,1.45004975,-0.387455363
2,2.22972123,-0.787907169,-3.11259043,-0.455551183,0.749571738,0.510920565
3,-0.021476864,2.6468212,-0.38329541,-0.598043077,-0.0776499457,0.15477378
2,2.59081758,-1.31611839,-1.88110189,1.69939727,0.704451523,1.66073674
1,-2.7019084,-0.842642906,2.51068242,-0.302504296,0.880356971,-0.202697051
3,-0.573256549,2.48747813,-0.217052749,0.599874255,-0.0217603428,-1.63601488
1,-2.60008618,-0.12878314,2.1882663,0.935770207,0.92097341,-0.878021475
2,2.44625212,-0.311687216,-2.361966,0.931677975,0.362161749,2.17843655
1,-2.26293422,-0.64897388,0.968119899,-1.09133372,1.50385901,0.191002533
3,-0.350883759,1.71545251,-0.341998964,-1.34502677,1.66329247,-0.717983825
1,-1.83418117,-2.02114646,0.407793538,0.365081615,1.13650524,-0.585027798
1,-2.49409504,0.11572578,1.92368216,-0.252117002,1.07119451,0.372341822
2,2.85486313,-0.192478783,-0.924101002,-0.609187937,-0.443753668,2.11108276
3,-0.141017093,1.13839588,-0.309076505,0.297455477,1.13555401,-1.09003335
3,2.26609777,2.51687131,0.452860766,-1.26618221,1.30191843,-1.82285264
2,0.983255225,-1.67752638,-3.06937668,0.939272009,0.727216378,0.764850731
3,-1.04526525,2.80631186,-0.959625996,-0.624266735,2.19149214,-2.88044649
3,1.03550001,2.81493102,-0.872553247,-2.08002884,1.03067285,-1.19170517
1,-0.647521742,-1.08847613,0.870843064,-0.00858035343,0.561998362,0.0640261898
1,-2.07550351,-0.96343745,1.36592506,0.165036218,1.27719349,-0.806297661
3,-0.24615901,2.78859429,0.361497177,-1.35869236,-0.130624983,-0.357473388
3,-1.28562344,2.5041179,-0.501993298,-1.51304734,0.666976486,-2.00118849
3,0.671134671,1.24767182,-0.400419384,0.747449909,0.700357522,-1.5006358
2,2.17611014,-1.16938654,-1.25866638,0.91907432,0.0756340015,0.625362048
2,2.85374756,-1.06953568,-1.91878173,1.03440164,0.142259489,1.29447037
2,1.9559881,-0.737034292,-2.06786507,0.540148899,-0.304075082,0.424634971
3,-0.394191627,1.10597952,-1.37853762,-2.31238719,0.919714964,-0.0587255832
1,-2.05922589,-0.911663991,1.28034318,-0.210687678,1.61242945,-0.791894495
3,1.62590446,2.648723,-1.1763482,-1.69224913,1.11511029,-1.11908133
3,-0.0918397241,2.40419232,-1.37082329,-0.874076015,0.308924319,-1.96788493
1,-1.8055424,-0.938686821,1.26224069,-0.510858142,0.533971174,1.10529275
2,1.50049865,-0.295624673,-2.78688481,0.596487091,-0.712964957,2.55802308
1,-1.46633849,-1.52888577,1.5505706,0.375870495,0.426458074,-0.745759919
2,1.90363027,-0.648922217,-2.85057811,1.99932924,1.08439914,0.283114835
1,-1.43181316,-1.75324062,1.90841369,-0.203383743,0.314823164,1.69994071
3,0.518107474,0.930839515,-0.167900662,-0.391659037,0.120387777,0.0819807131
1,-1.83072861,-0.553346872,2.35335369,0.160761831,1.50260789,-0.608482015
1,-2.15568717,-2.06640066,0.831343837,0.0644331667,1.83135587,-0.607591636
2,2.89715919,-0.730833789,-1.59003609,0.502251203,0.765872494,0.728512838
2,1.8267978,-1.60792521,-3.14644549,1.03311116,0.0698355923,1.2941821
2,1.15104358,-1.18760492,-2.72205022,0.941120406,0.463171399,1.23114182
2,1.43528088,-2.70252633,-2.04788358,0.337417389,-0.51798186,2.16240602
3,-0.484888892,0.810718992,-1.34828286,-0.27315001,0.476006251,-0.297854205
3,-1.21795768,3.57984312,0.841960915,-1.67554409,0.490508351,-0.283620415
2,1.83273818,-2.16264979,-2.02687138,0.409758774,0.528608327,1.39255112
1,-3.27026446,-0.432027375,2.37717918,1.29443157,0.230797818,0.716641312
3,0.244060988,2.08431946,0.357391212,-1.79599467,0.429705041,-0.704055683
3,1.01038337,1.42283682,-0.442944154,-0.920162205,1.64884109,-0.58255481
3,-0.35228505,0.771530233,0.0700997225,-0.623676635,0.766035206,-0.697220742
3,-0.7392416,2.52551129,0.175801296,-1.86169323,1.13605024,-1.16154104
3,-0.989622334,2.20940141,0.299869818,0.281869527,0.732094306,0.476903298
2,2.3223152,-1.58418936,-2.52507084,0.522674842,-1.14565368,0.91452073
1,-3.62654997,0.865788538,1.8977501,1.25561697,1.09151035,1.07180133
2,1.56238552,-1.37693656,-1.15776807,1.20392036,0.231197631,0.632993351
3,1.00418672,3.05986801,-0.490721056,0.285490651,2.87115171,-1.78527656
2,0.833108425,-1.77214739,-1.88980331,1.0184681,-0.711186433,0.444891327
3,0.382717353,1.87810974,0.136338161,-0.85841813,1.79173034,-0.94001676
2,0.879010659,-2.10683064,-1.81713156,1.33525329,-0.479056091,1.75534135
2,1.69294255,-1.38164906,-1.62535813,1.9982504,-0.852683657,0.272614452
3,-0.0104685618,1.66854168,0.245194845,-0.208911134,2.44042807,-1.93575817
3,-0.344624964,3.79583927,0.382431649,-1.35929044,0.514696184,-0.307718577
2,1.9143435,-0.805349638,-1.4170611,0.9336445,-0.643194999,1.29092236
2,2.71667478,-0.419997417,-2.51202167,0.557402085,0.639790209,-0.890866738
2,0.538624767,-0.742246425,-1.38095607,1.17470903,-0.949737986,0.677542047
3,-0.102006906,0.966978485,0.120201689,-1.61747316,0.902347524,-0.885663319
1,-2.11238508,-1.84188084,1.70054041,1.21342405,1.72080063,1.20300899
2,0.879432841,-1.3596793,-1.27144704,0.829198558,-0.233769676,0.188531001
3,-0.922761034,3.19906915,0.7771328,-2.07336158,0.650332605,-0.222618906
3,0.23859677,1.97389476,0.678847334,-1.10305872,1.91466076,0.244142491
3,-0.339509417,2.71115768,-0.255036403,-0.439131507,0.879308064,0.340090619
1,-0.893763723,-1.25804389,1.52798128,0.912283953,0.382412056,1.0774315
3,0.393767122,2.1342701,0.620494574,-1.65548385,-0.0256582135,0.158072135
2,3.35781452,-0.682767176,-2.10816977,1.39666148,0.446186281,0.934671734
2,1.94243231,-0.751177032,-1.34199419,0.803347489,0.860887663,0.881180131
2,1.87429196,-1.2507871,-1.89268495,1.09552916,-0.364787526,1.13180296
3,1.11832337,1.55925813,1.00391125,-0.395530133,0.328648685,-1.12388736
3,0.607029603,3.29094794,0.0335957902,-0.69313256,-0.0306022906,-0.153808561
3,0.0221432852,2.26235749,-0.461347977,-1.83944598,1.13445904,-1.17676769
3,0.0933235493,1.09248495,-0.867674663,-1.16448634,-0.516677349,-2.28600779
1,-3.59619724,-0.869946913,1.53468769,-1.15283137,0.828815507,0.722016004
1,-0.891861933,-0.350965103,2.75658456,-1.00568406,0.862325716,0.147185297
2,0.339194298,-1.27507043,-2.46013248,0.445010022,0.348405751,1.34645407
2,2.24400443,-1.77915958,-1.40357472,2.54381314,0.389387102,-0.421122312
3,-1.03757817,1.83197026,0.933166746,-0.430620529,0.917918002,0.721422863
1,-2.00949464,-0.0895240303,2.35911008,-0.365873532,-0.692849738,0.149683036
2,2.94073451,-1.082874,-1.52338324,0.914409249,-0.273780225,2.75138871
1,-1.8514225,-0.252844,1.17880282,0.375280414,1.60033929,-0.357029032
1,-3.47603224,-0.129741345,2.70606548,-0.791023914,0.420376878,0.224907276
1,-2.15407403,-0.905221059,2.07969228,-1.00662584,0.970727926,1.42699596
2,2.09595837,-0.659190523,-0.437345027,2.43455455,0.761394377,-0.00964262064
1,-2.62170898,-1.65432807,2.13314467,-0.474907438,0.752112264,-0.0552086089
2,2.36467306,-2.1083196,-2.40971659,0.0570077658,-0.294713153,1.00435086
2,1.90920018,-0.751080645,-2.37184892,1.56580383,0.535864517,0.515738805
3,0.296504976,2.25965637,0.899171956,-0.112662727,1.83836919,-1.9251787
1,-1.0013122,-0.939927441,1.68345198,0.265329237,2.06649933,0.240199142
3,0.451578503,1.3807689,-0.892192699,-0.0832195054,1.04593998,-0.120647131
3,1.07815924,1.76869542,1.02834378,-0.691261439,0.635827935,-1.35516955
1,-1.45841193,-0.42106249,2.4850002,0.192154411,1.0361693,0.0214272996
3,1.76419388,2.59270743,-0.544717988,-1.1302421,1.11410131,-1.25100697
1,-2.17715266,-1.41446171,2.99083376,0.698156306,2.42716858,-0.444697505
1,-2.19643241,-1.50880803,1.9838863,0.676374645,1.35864454,1.50662919
1,-2.13854806,-0.566891478,2.14300533,-0.221212995,2.36911612,-0.758047573
1,-3.32482454,-0.756203252,2.78334331,1.01509637,0.406574872,0.667987845
1,-3.47853932,-0.393549153,3.17010705,0.995617145,0.391962674,-0.967881258
2,1.70462075,-2.20631981,-1.91211977,2.22444522,-0.00449285401,2.92262876
1,-2.46884398,-0.274919021,2.59679146,-0.184015323,0.481173193,0.321724327
3,-0.649006362,1.24422452,0.461043168,-1.47588038,-0.800573176,-1.87365192
2,2.78753243,-0.493173147,-1.93118995,0.542979245,1.20806583,0.888742792
2,2.23844631,-1.10748911,-1.3847968,1.33494395,0.0972841352,0.910335807
2,2.23348854,-1.24448852,-1.14178638,1.54519513,-0.584650798,1.46425366
1,-2.91749461,-0.310177375,1.56264386,-0.663166876,1.50918653,-0.104095221
1,-1.79761581,0.0495115271,3.56705409,-0.344801513,-0.168223693,-0.684642941
2,0.374393536,-1.04040196,-2.35178236,1.49612379,1.04461176,-0.615351105
1,-3.27839523,-1.11656821,0.285452051,-0.313369863,0.0888444537,0.0838077089
2,2.05590478,-1.61430079,-2.14297223,0.625200617,-0.485087873,1.60798955
1,-1.46483488,-0.53833223,2.40548438,-0.232901948,2.63274524,-0.869857982
3,-0.0902117052,2.35685455,-0.330903176,-1.60722238,0.508331722,-1.57783664
1,-1.16031456,-1.64915846,1.88353136,0.939890717,1.96903431,0.624810714
3,-0.0491609754,2.26546206,0.459925019,-1.07990653,1.78843394,-0.991973051
3,-0.0918685725,2.55801387,-0.597781905,0.38800788,0.607194102,-0.0924905758
2,2.46837083,-0.888063292,-2.45908683,0.538488552,1.28711877,0.557723149
1,-2.46024122,-1.50945376,1.60859061,-0.867901572,1.00436921,-0.137202624
2,1.19264029,-1.10883923,-2.09398059,1.48875261,-0.273102824,0.686104714
3,0.772043206,1.81103511,-0.240333812,-1.39072009,0.782620519,-0.534164605
2,1.71121786,-1.36776949,-1.59159766,0.507724847,-0.951811251,0.812348125
3,-0.679225101,1.97446864,0.612565518,0.295661191,1.73433831,-2.28386836
3,-0.493877054,1.11934925,-0.47972162,-0.626062991,1.4158582,-1.3076834
2,2.57814793,-0.907920008,-2.12455911,1.58868924,0.298170995,1.23685015
1,-2.38564756,-2.29148648,2.52589619,-0.94915198,2.4870749,-0.536756778
2,2.36073438,-0.826817123,-2.08040142,2.01145222,-0.286817081,2.02816727
2,1.97483187,-0.0662778591,-2.34199416,1.16123526,-1.31792641,1.28536807
1,-1.4216415,-1.17290278,2.28670527,0.281918433,1.47254835,1.10175645
2,1.71847138,-1.32597167,-3.01534572,2.84639286,-0.409332746,0.365202161
2,1.09112258,-1.30555062,-1.77537608,0.271126743,0.912221442,1.45312414
2,2.12667036,-2.49248799,-1.12883262,1.72893443,0.893869999,1.04951733
3,0.125384127,2.13865051,-0.0606394112,-0.974338839,0.29869986,-1.06603552
3,0.0733450285,1.93002188,0.608571664,-1.39861497,1.53057124,-1.07477398
1,-1.38336321,-0.756043125,1.55197957,1.02282955,2.02137684,0.860399503
1,-2.01901213,-0.843134938,0.658123442,-0.166548773,1.0495368,-1.36528062
3,-0.344874568,1.94145881,-0.209125661,-0.352515884,1.17905075,-0.317567622
2,2.77983035,-1.6880279,-2.10901397,0.101723525,0.0311017193,0.604511154
2,0.793164859,-0.954433937,-1.76383832,1.78512937,0.191809229,1.4557284
1,-0.56903442,-1.46200357,3.0486983,1.44753734,0.0387243723,0.47204676
1,-1.38307136,-2.49447492,2.79328469,0.347261895,1.07270278,-0.288403018
1,-2.12788314,-1.67764573,2.46368996,-0.381548942,1.1674932,-1.12465748
2,2.42441211,-1.92840534,-2.24451523,0.167104839,-1.85712255,1.97154438
1,-2.6049285,-0.530186343,2.36916741,-0.739428238,2.48515326,1.05279666
3,0.477880287,2.7958964,-0.955263039,-1.85326999,1.29661038,-0.639314476
3,0.198172227,2.77518997,0.295671946,-1.18602015,0.247256637,-1.32142733
1,-1.02168813,-1.70499918,3.54391774,-1.04993253,0.121131514,-0.434505299
1,-2.55253699,-0.853827117,1.18534361,-1.4227121,1.18155606,0.218853966
3,-1.58291703,1.42109642,-0.34329134,-0.160674618,0.581629593,-0.471658274
1,-1.97185891,-2.74120971,1.68758826,1.26644972,1.34769129,0.0955491395
3,-0.766202648,1.71119928,0.748519363,-0.0540448095,0.800381705,-1.03101004
1,-3.37409067,-1.34587853,2.68522096,-0.165980843,0.255475515,-0.778077922
1,-0.216976184,-1.19760537,2.19638308,0.380018512,1.05219429,-0.441076218
1,-3.31724628,-0.99185498,0.987511928,0.580492173,0.293491393,1.00033616
1,-1.28936379,-1.06255567,1.15543523,0.695459138,0.4774707,-1.38862491
2,2.05450882,-1.02904177,-2.4758589,1.4813141,1.52381265,2.53445355
3,0.630590143,2.26972072,-0.110897747,-3.00396123,1.87232986,0.755584966
3,-0.948524786,2.05051567,0.506216813,-0.688367576,0.923758017,-1.3167387
2,1.28604569,-1.00437174,-1.26952536,0.426391259,-0.936973337,2.27934675
1,-2.64875141,1.07898184,1.06496715,-1.57409868,0.88784248,0.299290273
1,-3.18376678,-1.41957256,1.77020931,-0.862884299,0.467498914,-0.314137769
1,-1.47103435,-1.09998646,1.06075718,0.851596942,0.807238488,-0.114112095
1,-1.16626213,-1.37639274,1.42946176,-0.769080959,0.125080767,-0.0932926634
3,-1.37956546,1.8355154,-1.2106876,-0.904477296,0.912814348,-0.945946943
1,-1.48859081,-0.917913699,2.34191674,0.502301662,0.219036162,0.507877982
1,-2.7102743,-1.0223017,1.93655733,0.435539698,2.14004861,0.0853871421
2,1.32044365,-0.00623901872,-2.12498375,1.15199435,-1.7524521,2.16393176
2,0.711893948,-1.67724871,-1.69283015,2.35253567,-1.08079894,0.970375688
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
2,-0.670406133,0.992017594,-0.812523076,-1.02198654,0.748386884,2.36373686
1,-0.32831941,-1.93030264,0.0472300346,-0.263096647,0.240459029,-0.618977621
3,-1.38750024,1.67163381,1.21336162,0.303591042,1.19544044,-0.857423372
2,0.861537955,-0.215764853,-1.71703442,0.572343182,0.836451134,1.7272565
3,0.549229976,1.5515319,-1.33309632,-0.810466894,0.24118463,-1.80348968
1,-2.3321411,-1.22678633,0.78953027,-0.748062918,0.564953571,1.7867716
1,-1.50805937,-3.63737926,1.4713185,0.104653752,0.971103853,0.537722602
2,0.701332512,-2.55560163,-1.20570861,1.51441409,-0.169749476,1.57070098
3,-0.854075821,1.99660494,0.159491464,-0.932101601,1.0535136,-2.29089844
1,-0.213654918,-0.948027912,2.41335469,0.0224881358,-0.455289799,1.22686774
2,0.62008625,0.520389928,0.141049752,0.582988678,-0.049141537,-0.338228226
1,-2.0537973,0.391227706,4.35060078,0.219484816,1.19791002,-1.10485328
3,1.24502818,4.44197402,1.55712727,-0.33384372,-0.213902537,-1.49091446
1,0.109576397,-2.77633246,2.2217854,-0.896485918,0.571657418,-1.09207755
1,-2.03051684,-1.81982154,0.404665824,-0.0119103593,1.74125019,-1.01251259
3,0.496640679,2.37119405,-1.07131518,0.121732938,1.47867782,0.0192469826
1,0.711791676,-0.727469387,-0.261452797,-0.226971426,0.189840886,1.42869346
2,1.40720503,-0.465323309,-1.46433213,0.896912435,-0.0358050558,-0.56480108
2,0.887802771,-2.65067191,-1.74274417,0.624258559,-0.346636675,0.11669449
2,0.533209245,-0.624089352,-2.46638368,-0.26053269,0.739968474,-0.883622028
2,1.52866264,-1.30625959,-3.30146823,-0.59061066,-2.15065076,1.00525462
1,-0.448244849,-0.915871034,-0.720400657,-0.357510759,2.70211642,0.932098722
1,-0.724993844,1.0945733,0.415644576,0.685545686,0.579272931,2.34507761
2,0.573651822,-2.50163303,-1.1493637,0.576085675,1.43455551,-0.252997299
2,1.22537058,-2.19847479,-2.25626451,0.102965681,-1.14834026,-1.28889738
1,-1.24750913,0.22485916,-0.992729653,-0.879741198,-1.18696059,0.813213294
3,-0.190987526,1.51012822,-0.807046718,-1.14583656,-0.57910832,-0.471419702
2,-0.943734657,-1.91159637,-1.77167299,0.581413137,-1.60671277,0.238576268
2,0.744546495,-0.310580012,0.266392334,0.870697677,0.0771940208,-0.260708474
1,-0.808688004,-2.01823325,0.12971414,-0.475272306,-0.237959868,-2.42483143
3,-1.90615033,2.15276388,1.46584666,0.114860646,1.95557286,-0.262034128
2,0.544797147,-2.82920793,-1.82585551,0.978236584,-1.08825211,2.02958333
1,0.823635059,-0.297572419,2.9809299,0.838013427,-0.146515758,-2.01708853
2,0.422943717,0.147433828,-1.22850657,0.196060712,1.00377777,-2.01977653
3,-0.87748026,2.26870826,-2.38579988,-0.203882714,-0.837642044,-1.62072991
1,-1.11100188,-3.11774815,1.70202902,0.379792744,0.500359978,-0.920012208
3,0.863362559,2.40248684,4.22275987,-0.748952357,1.02965655,-0.773198817
3,-0.0608882137,2.76599655,-0.204684607,-0.693029758,0.72050707,-1.61135901
1,-2.52135563,-0.809441744,-0.977764922,0.446302835,0.908673534,-2.5954325
2,0.25359699,-1.05669454,-0.878873145,0.325832557,-0.740743651,0.399636765
3,0.497415786,-0.859816696,-0.2539682,-0.583013202,-0.278111373,-1.66679123
2,2.92709112,0.387951121,1.26045906,0.247536201,-0.82688174,-2.15757392
3,0.355327054,1.34164543,0.80222937,0.214473171,0.690325706,0.684732197
2,2.02418822,-1.74273673,-1.12600956,0.531242044,0.653041122,-0.138601871
1,0.202650774,1.12368308,1.40608215,-0.0331395619,0.547333908,-1.52469042
1,1.19928838,0.0700413251,-0.993596485,-1.41128549,-0.67612416,2.00682872
1,-0.345701855,0.176562952,2.70099531,0.0343130921,-0.178593527,-0.653962227
3,1.57613711,0.921339369,-1.16127478,-0.78402317,-0.0895513717,-2.71910856
2,0.532898571,0.338048348,-0.104249738,0.284702067,-0.341219765,-0.413466333
2,1.13027971,-1.16387382,-1.46560987,0.443562369,0.361000882,-0.541902278
2,0.774601623,-2.87100747,-0.934857954,1.04734093,-0.269640986,0.378647964
3,-0.601871788,-0.0547959652,1.07196732,0.365802652,1.05394042,1.18210866
2,2.01106627,-0.871676945,-0.828823247,0.109284787,-0.152251657,2.85017571
1,-1.7142104,-0.843962927,2.08232697,0.237380036,0.892485319,0.537412304
1,-1.13122259,-1.90707791,1.12537151,-0.135692103,0.110242036,-1.27376134
3,0.441029986,0.313402631,-0.160439809,-0.419347645,-0.75729634,0.663197836
1,-0.900858063,-1.85732311,3.22415166,0.0462480328,0.676391548,0.128413658
3,-0.998519531,3.32483171,0.481050356,-0.49046341,-0.110305527,0.282850532
1,-0.767164957,-2.48870729,0.109460216,0.0150568157,-1.93071172,-0.835044782
2,1.50903954,-2.52170987,-0.0533562232,0.823495514,-0.491408072,-0.141308117
3,0.294277067,1.29271344,-1.50243293,0.059314124,0.501649323,0.450115221
1,-1.72210947,0.145167233,-1.39089827,-0.947123794,0.501529659,0.969579259
2,1.81952052,-0.0944835216,-1.56794097,0.673610372,0.964388656,0.380886399
3,0.326004049,-0.136521904,4.5379829,-1.00840357,0.646500649,0.760739242
2,1.55881206,-0.919571386,-2.9559267,0.235271441,1.23411919,1.90533118
3,0.0857202057,1.64770251,-1.37248628,-0.595400062,0.60747064,-1.48502731
1,-2.77035707,-0.0289820652,1.61664647,0.443172026,0.145563719,-0.572336857
2,0.857078671,0.592125172,1.2845311,0.771530406,-0.236183686,0.0629438412
1,-0.809949872,0.442536596,0.997568159,0.384419265,0.126001274,-0.418570412
1,1.04811313,-2.34802822,1.00697809,-0.135913856,0.579288125,1.22923905
3,0.790882819,2.09775749,0.646691433,-0.595335117,-0.450787626,0.915559406
2,1.86793558,1.8564889,-3.80060764,0.727640086,0.258456479,1.73671628
3,0.190449691,1.41936966,-3.36723294,-0.191410867,1.71415196,0.553249805
1,-0.666700386,-1.34382866,1.66219827,-0.944194347,-1.12722536,-0.155422427
3,-0.645161979,1.31084566,1.62594104,-1.36671517,-1.19735724,-2.59072583
2,0.554410997,-0.426929178,-1.28640374,0.147454332,-0.730345914,1.3653281
2,2.33773766,1.04450178,-2.35163301,0.09586059,-0.122804962,0.257879203
1,-0.82838757,0.081877418,3.2975701,0.586920782,0.305512177,-0.426764812
3,0.292037738,1.36858269,1.56915258,-0.395552028,0.483476332,-0.526484922
1,-1.72421903,-1.30425369,0.985146232,1.0185887,-0.137221732,-1.73454226
1,-0.930650865,-1.61966989,1.98906704,0.112146233,0.577072638,-0.216777562
3,1.03239801,-0.0999337758,-0.0184675238,-0.786193081,2.36097615,-1.57570778
1,-1.90553239,0.189797785,2.13746442,-0.182670489,-0.0364127898,1.89459746
1,-0.161926569,0.714131209,0.396733947,-0.26200811,0.754609892,0.158179924
2,1.1096812,-0.690334229,0.643630556,0.210676191,-1.14770538,1.534642
2,1.06721282,-0.240105799,-1.55907779,1.02294103,1.02648644,2.11634162
1,-1.62601285,0.775503297,2.6025209,0.2950197,-0.00745335621,0.040999179
2,1.77418486,-1.34303239,-1.24814116,0.00281767022,-0.134322753,-0.400316798
2,0.658328156,-0.311987846,0.908156942,0.153448897,-1.01353273,-0.954819085
1,-0.955026164,-0.617431936,1.1295738,-0.311145903,0.849017643,1.02704499
1,-1.2714528,0.236017418,2.11231389,0.369078821,0.750905846,0.159795056
3,-0.65567597,-0.694694754,0.425635596,-0.498222775,0.648479916,-1.7328121
3,1.04896749,-0.247423736,0.95962553,-0.511746102,0.157395422,-2.29889549
3,0.78017172,0.259677448,1.37160217,-1.65921153,-0.379315819,-1.18461811
1,0.112629623,-3.39156087,2.17732289,0.179160017,0.13922138,0.864389758
3,2.03709019,1.77215131,0.0677470142,-0.565949063,1.3022165,-1.78533316
2,0.179992214,2.15045067,-1.96094818,0.919697018,0.732960501,0.962886658
3,-1.07567417,1.4065383,0.946666811,-0.740164608,-0.053067248,-1.49191916
3,-1.15229612,1.99996233,2.16266724,-1.21575445,-0.402873346,-1.48933098
1,-2.09794574,0.0816579141,0.592871261,0.41186804,0.960438092,-0.14382148
3,-0.682411975,-0.809661358,-0.621588518,-0.808982899,0.848276173,-0.0358635047
3,-0.175333,1.65494415,1.02547097,-1.20016431,0.42601275,-0.503909456
2,2.19056363,-1.54010142,-3.34273209,0.647749414,0.616086022,0.972492695
3,-0.915354411,0.634162199,0.326000624,-0.876993421,-0.343189751,-2.22778138
3,0.818391718,-1.37725759,1.35820539,-1.33252233,-0.374365743,-0.840018576
3,-1.07285791,5.79498438,1.24352798,-0.602263756,1.0662801,-0.318613152
3,-1.09121222,-0.689897938,-0.577441395,-0.706518457,1.6319343,-2.29546264
1,0.519145609,-2.97049729,0.325103042,0.608204599,0.327908594,-0.675290631
1,-1.62182967,0.485240213,-0.915391675,-0.493176273,0.836039372,0.0111525983
1,-1.63470826,-0.564249761,1.63809976,-0.673660699,0.0122137745,-0.754315829
1,-0.601462786,0.240170706,1.05867431,-0.843689715,-0.00427515196,-0.225011241
1,-0.129896295,-1.41862737,1.28759529,-0.103586977,0.814936953,0.953958312
1,-1.56679158,0.832708203,1.24244108,-0.261829479,0.10519707,-0.32819185
1,-2.27441169,-0.45234969,-1.24662792,-0.0534602198,1.38232358,2.66788609
2,0.187267101,-1.3486339,0.615257762,-0.0321742674,1.15505157,2.5756888
1,1.33128546,1.60784203,-0.730335588,-0.281569003,1.26298765,0.538688414
1,-1.49725272,0.398917564,2.15492054,-0.547890134,0.385038615,-0.265199343
3,0.678281935,2.27822784,-1.81434387,-0.581457444,1.08919422,-0.537687661
1,1.21410312,-2.48146734,3.684358,0.359276572,0.0955643221,-0.157765714
1,-0.976050387,1.06673094,1.12411921,-0.228973296,-1.03424945,1.10531084
3,0.984429181,0.257381242,-0.179054024,-0.246036766,1.25470489,-0.757965063
3,1.19568185,1.03085031,0.0731507711,-1.09903585,0.0557609309,1.70488993
1,-0.0549660096,-2.26104911,2.96579949,0.092706236,-0.195969024,-0.444561865
3,-0.277806295,1.43982936,2.2489804,-1.03016121,-0.319824727,-1.02116434
1,-1.47126047,-1.22709417,0.106772044,0.166368306,-0.266540579,-0.357088672
1,-2.03835589,-1.62434884,1.29149502,-0.6707226,1.02920639,-0.475358445
3,0.888242836,-0.328162524,-0.572893162,-0.644964827,2.69636588,-1.41589036
2,0.0698894602,2.05217699,0.463280861,0.371307375,-1.4478654,0.255473937
2,1.03698261,-0.519691789,-1.13056939,0.520784457,-0.59186579,3.17683916
1,-1.34869719,0.781329528,1.46505401,0.0431777462,-0.900869,0.0216801209
2,-0.332210261,-0.0504271829,-0.768087033,-0.23712444,-0.498681254,1.24340049
2,0.246065164,-3.03725591,-2.02292501,0.189459668,0.372096617,0.504021583
3,-1.85064911,1.26096773,1.70881811,-0.574232325,0.504529236,-1.65938752
2,1.37516224,-1.0893663,-3.57909863,1.53738538,2.45011413,1.098264
1,-1.61526433,-0.782858759,-0.681394452,-0.576614172,1.90751361,1.19633575
3,0.155533344,2.14440087,-1.82177442,-0.86526889,0.457589664,-1.31021188
2,0.13955457,-0.2343839,-0.11742438,-0.210669341,-0.78948412,1.89064247
2,1.58584492,0.249662916,-2.07450133,0.596293023,-0.378619119,-0.608198303
3,0.0855143608,4.12650802,0.264208974,-1.11878332,-0.563581723,0.87283358
1,-0.277564141,-1.83843752,1.55076681,0.126068516,1.32628144,-0.160927671
2,0.990878723,-3.74301076,-0.642034822,0.956710536,-0.351756475,0.779885257
3,0.167782924,1.88454265,-0.198676387,0.209679652,-0.27037401,-1.93185925
1,-0.0994843553,1.28268952,-1.55102879,-0.775468633,1.3006927,1.08628405
1,-0.0372912477,0.555304182,0.995421535,0.274434033,1.57707822,-0.1089951
3,0.118800912,1.1413888,1.00362137,-0.436542007,-0.32722315,-0.102285747
2,1.42468044,-0.152917916,-1.87266224,1.02275166,-1.13517534,1.05702193
1,-0.864067989,0.18078807,1.69699078,0.436955282,1.23195711,0.710732861
2,1.10468448,-1.92981292,-0.354059871,0.544687667,-0.46673479,-0.325521839
1,-0.490609177,1.23373919,-1.1267159,-0.541422744,-1.01431777,-0.572499757
3,0.334573236,2.54649139,-2.61593282,-1.52864824,1.42272003,-0.0629092268
2,-0.0615802575,0.585327201,-0.0282459503,0.172734604,-0.517971547,1.97207999
1,0.587635942,0.639084368,0.67588767,1.20058044,-0.0555731643,1.76895009
3,0.802810563,1.84011635,1.08992233,-0.991506178,0.920429959,-0.960082091
3,-0.737282132,2.89631273,0.00315894458,-0.297844222,-0.859870306,-1.29417851
2,3.29518704,-1.19968441,0.9136981,0.184066428,-0.161539764,0.96117133
1,-0.388347522,-0.189771769,2.38597757,0.154297138,-1.17504944,0.451535088
2,-0.638830137,0.542690348,-1.20563305,0.932759077,-0.687310581,0.519247832
2,1.20721471,-0.391916543,0.28203945,1.84284155,-0.413096815,1.66449315
3,1.12268499,2.69931129,-0.172005227,-1.08726982,1.79447776,1.18154047
1,-1.9866225,-2.69270908,1.22053522,-0.180485178,0.979960631,-0.252709621
2,1.53856973,-1.29993223,-2.91624741,0.216215482,-1.04749757,1.2919822
2,0.553842354,-0.00181673763,-1.56293754,0.842577171,0.0638576663,-0.272370067
2,1.12951676,-1.11882339,-0.846400775,0.195736846,-0.520138915,1.31280881
3,-0.416772081,0.535971611,0.0604534971,0.0480426568,-0.114856029,-0.476397894
2,2.90129903,-0.144771896,1.3948209,0.16236344,-1.72132369,-0.474064905
1,-0.305591435,-1.74941205,0.234815808,-0.491554231,0.904148037,1.14907736
3,1.38421203,-1.47340196,-1.93975918,-0.39568337,1.32621963,-1.58463342
3,-0.86940549,1.75244121,0.636556349,-0.022402818,2.01967469,-1.64934673
3,-1.11345957,-0.685501401,0.118366025,-0.526214394,1.91202768,-0.142913022
1,0.0202827706,-2.6386669,1.25904045,0.397658579,0.36829035,-0.235740309
1,-1.17554044,-0.879456736,1.49443319,-0.500537779,1.43052073,0.441994377
2,1.48049882,-0.20098562,-1.91965852,-0.35429249,1.25097593,-1.87788401
3,0.380745661,0.940257789,-1.78020325,-0.518617088,0.989186212,0.0560349423
2,0.746388941,0.256065115,-0.377711871,0.365144656,-0.440719958,0.425360072
1,-2.50605628,0.742242342,-1.06171691,0.421838202,0.768266182,-1.98685343
1,-0.427274878,-0.0106636459,0.773201009,0.43139093,-0.222995236,-0.433448999
1,-0.941132337,-3.43708205,1.6192738,-0.15184751,1.26498573,0.0916661548
1,-0.0737248468,1.0408482,1.28959013,0.418808994,1.48402789,0.691026376
1,-2.14861905,0.185108767,4.19374149,-0.383616479,0.213444979,-0.683542238
3,-0.890438283,0.954337192,0.336809332,-0.633846208,0.759097247,0.182463495
3,-1.63582932,1.72547,-0.56850429,-0.0452273628,0.768687619,-0.28880499
2,1.46289061,-0.792341802,1.04297323,0.469399226,0.120379243,0.724497759
2,1.40533227,-1.35458017,-1.91953025,0.87311245,0.89403799,0.654207465
1,-0.209181729,-4.16996154,-1.97569199,0.667011121,-1.15911992,-0.546652435
2,1.83765893,1.01728512,-2.41929035,1.20761702,-0.77132891,1.52503423
2,2.17279282,-1.79999743,-0.376172247,0.841970269,-0.653831351,1.06428977
1,-0.98090818,-0.848212877,-0.0879211582,-0.357868347,1.42386784,0.201205738
2,1.84664273,2.20156187,-2.5425458,0.518446728,-1.85846311,-0.887061989
2,1.91036137,-2.8438678,-1.42347499,0.831352052,-0.160570032,1.3937173
1,-1.34194747,-2.14480686,-0.408482586,1.01486075,1.43360312,0.86634571
3,-0.622248759,0.705706121,1.08079069,-0.564856218,0.0183290339,-1.65475529
3,-0.692296145,2.45943566,0.0818879467,-0.525675874,0.56271472,0.97273758
3,0.722547633,1.21463747,2.05793705,0.217385377,0.00317516439,-0.842368937
1,-2.04644753,-0.842355875,2.62792265,-0.373203096,0.0218168447,1.54183122
2,1.1573909,0.965720329,-0.156579701,0.258359675,1.96137611,0.141402556
1,-1.05105944,-0.121610964,1.45489447,-0.181340412,-1.92693993,-1.25405663
3,-0.801556436,0.0690864441,1.90372711,-0.978631843,0.37965352,-2.36753733
2,2.24047814,-1.28472557,-0.355707393,0.148764896,0.558090266,-0.117296942
3,0.102850928,3.21143591,0.469455394,-0.95506274,0.44253679,-1.34844032
3,0.872792123,2.00149177,-1.57836074,-0.242101474,-0.109698169,-0.713543818
2,1.49730671,-2.45390948,-1.86078689,0.0987294685,-0.329370152,-0.433826545
1,-1.14404911,-1.02355883,-1.0742099,-0.680636166,0.564556522,1.23809535
3,0.05607997,-0.452325553,-1.17628757,-1.4062492,1.92512535,-0.390816227
2,2.23628875,-1.42891446,-1.53808862,-0.484138782,1.59954421,0.973134336
3,-1.43228265,3.44776656,0.133338452,-0.20193085,-0.460977787,0.666823608
2,1.24325092,-0.127459776,-2.65626667,1.63301225,0.135654239,0.328086222
1,-2.05504397,0.0921532847,-0.403075018,-0.514711609,0.962315045,-0.788805884
2,1.63142372,-1.06380771,-1.90098553,1.00903342,-1.57389565,-0.746809899
2,1.41846714,-2.50944119,-3.05890518,-0.0407081175,1.59907852,-0.0622199714
2,-0.092955784,-1.49770276,-3.07980291,-1.28051041,0.226197121,0.479322211
2,2.69422975,1.0141537,-0.815562718,0.767239763,0.499631808,-0.659471614
3,-0.818926293,-1.32257243,-2.29808255,-0.739845764,0.679895086,-0.472691967
2,1.49800341,1.26520027,-1.26569692,0.573250415,-2.36410379,2.99192484
1,-2.44078336,-1.49262832,2.03200483,-0.184617093,0.485586684,-0.729923754
2,0.75562888,-2.11513892,-0.204110376,0.27235815,-0.319819782,0.876542377
3,-0.949942206,0.674979973,0.585142426,-0.313119586,1.01103818,-0.996987747
2,0.396763642,-3.24136016,1.08357589,0.31823451,0.331516762,1.59101612
3,-0.452815983,1.36287285,2.42732981,-0.635409738,0.530644329,-0.282297994
2,1.20536475,-1.28572314,-2.8441754,0.0850795244,-1.52483145,0.91146743
2,0.575349129,-0.233478934,-1.31656772,1.51555324,-1.14137628,0.623700321
2,0.385752131,-2.83999264,-2.05407733,1.18005621,-0.763012782,0.297256873
1,-1.1494036,0.995120868,-0.179935132,0.00147173583,0.302488314,-1.15864956
3,-0.267769961,2.81916948,0.00641497726,-0.0804059045,1.5629271,-1.04414984
2,0.319399118,-1.06901612,0.698182417,0.792095312,-1.46401792,1.03511196
1,-1.50381626,-1.71945937,-0.0251068168,-0.143153571,0.0656645026,0.531042901
1,-2.32343154,0.357810594,0.51834738,0.100092753,0.771514441,0.681563033
1,-1.47709678,0.941260062,2.16273752,0.154620319,0.0300160221,-0.563644938
3,0.797400343,-0.100139949,1.09322379,-0.293404236,0.420375413,0.218388306
1,-1.82939401,0.564844389,0.474078925,-0.700797372,-0.834833832,-0.930616587
3,-0.235506335,2.75530926,1.82170087,-0.652070918,1.27154668,0.313425565
1,-0.721778916,1.34798331,2.41583662,0.0830244445,-0.885312368,-1.12775267
1,-1.96365633,-1.7858903,5.21048665,0.27802828,1.83386551,0.166678419
3,1.36983451,0.192569461,-2.15839236,0.0222656392,0.355091542,-0.687647793
2,-0.787174846,-0.732605464,-2.10768694,-0.110153138,-0.110456083,-0.864492198
3,-1.20467756,2.70961835,1.71340921,-0.847579559,1.43269522,1.10696611
2,1.23902888,-0.884207013,-3.35480834,0.94358616,0.844739201,0.457596984
3,-0.386183167,0.309266382,0.736850982,-0.995338149,1.5870714,2.201812
2,-0.547325786,-0.311698058,-0.824453949,0.642691931,-1.02247311,0.608715286
1,-1.14078994,0.0831204954,0.682673678,0.786895184,1.0075654,1.529368
1,-1.80473311,0.595272627,2.93411474,0.0254283791,-0.243764888,0.856502934
2,0.930359498,1.38891962,-1.50391457,-0.143740254,-0.752707355,-0.199574808
3,2.10018719,0.624504127,0.0317262649,-0.486472246,-0.52153072,0.540022607
1,-1.46025229,-0.623267393,0.774291717,-0.104149999,1.21646046,1.35252288
1,-1.64922961,-1.19002757,-0.781132695,0.0412271288,-1.03631784,0.828470956
3,0.382454509,0.819379276,0.0733302153,-0.164388138,0.0428964154,-0.940601702
1,-1.35938333,-0.0529364417,0.33802726,-0.167599538,2.31960199,-0.458813462
2,2.16593611,1.18406816,-0.00910058332,1.19861874,0.109470218,0.11455107
3,0.00372035427,1.14285165,-2.52536752,-0.622841005,-0.466551555,-1.61007747
2,0.546186195,-1.22750889,-2.50552003,0.134031799,0.451944816,1.20836354
3,-0.558254897,2.56269093,-0.344001805,-0.259149906,0.702089384,-0.837242931
1,0.677301762,-1.76333538,-0.571427337,-0.169452123,-0.736439995,-0.611561711
1,0.840216438,-0.338320873,1.1316431,0.516401042,0.440857637,0.410708755
1,-1.07718175,-1.99683465,1.59143631,-0.191110431,-0.588740014,0.638184973
2,2.78916281,-0.527803242,-1.73453228,0.329602263,-2.93501373,2.141738
1,-1.701589,-1.75926279,0.261007231,-0.879620182,0.463553276,1.29176982
2,0.305558434,-2.19316638,2.25914453,0.130406255,0.193871918,0.74405462
3,0.457760157,1.50414711,0.986085322,-0.117140914,0.599598386,0.2255476
2,0.306470839,-2.34229153,-3.13309621,1.18885526,-1.10400774,0.962267161
3,-0.535241678,1.70635775,0.0708161039,-1.17118608,0.134890378,-1.70525264
3,-1.33687017,1.87952749,0.416672029,-0.611814097,0.77345496,-0.980185252
1,-1.60310529,1.06682987,-0.292571117,-0.0461672718,0.503312048,-0.551214029
3,-0.662590557,-1.50647229,-0.977432151,-0.940571916,0.927075565,0.451055803
3,-1.35404283,1.16380017,0.0986366346,-0.816583434,0.105109761,-2.22186627
3,0.840480382,0.13289975,1.76369702,-1.71192586,0.932340003,-0.195374577
3,-0.629655714,2.08881613,-2.15793232,-1.08438713,-0.613139999,-1.15976218
3,1.40833111,0.0197718042,-0.237535602,-0.401644313,0.618184077,-2.5037161
3,0.907724634,1.12943609,0.63684168,-0.260936177,0.533873264,-1.01562284
1,-1.76670804,-0.285658963,3.02641276,0.727646185,1.99720925,2.05210244
2,-0.430960506,-2.3675196,1.42900538,-0.436385157,0.583864923,1.84750124
3,0.86720932,1.70493824,0.0537689176,-0.0916644844,1.39466289,-1.44268462
2,3.16932213,1.59085083,-0.321357108,-0.313749055,-0.730737302,0.590985315
2,0.598274661,-0.544693729,-2.39772574,0.692508424,0.424292877,0.109208857
3,0.146356716,1.0388126,1.80406597,0.400630477,0.396595141,-0.77620736
2,0.474136491,0.511206809,-0.640521585,-0.0540914616,-0.649148892,1.74286918
3,-0.846509518,0.595892542,-1.22967236,-0.588188504,0.945286957,-0.610836035
3,-0.959157055,-1.44775396,-3.02032807,-1.26051668,1.09131105,-1.60658117
2,1.8112706,-2.8521736,-1.66630055,0.939585222,1.41530853,0.478523169
2,0.966297059,-0.271044875,0.635365237,0.416287624,-0.139120666,0.147563569
3,1.65923857,-0.149661396,1.1041599,-1.05868475,1.65815011,-0.48668223
3,-1.61410171,1.90855826,0.34017879,-0.287435722,-0.118510402,0.871377673
3,-0.946013081,1.77029655,1.2355589,-0.598353456,1.74490049,0.113053891
1,-2.18764029,-0.0761803625,0.415088855,0.946002368,-0.345168118,-1.1184514
1,-0.00247530811,2.73414405,0.765281837,-0.171857512,-0.274744725,-0.477397993
2,1.78778138,-0.993086246,-2.94489649,0.897076015,-0.635102511,0.678327598
2,2.83400668,-0.465289723,1.08530243,0.760358737,1.64009947,-1.43774452
1,-2.93948908,-2.8224491,-1.19047408,-0.69753676,1.10280471,-1.15893739
2,0.299387754,-2.6720456,-3.67367602,0.560645485,-0.721905575,0.247053011
1,0.32474619,-0.765293273,-1.32512147,-0.591662282,2.36544776,1.9026345
1,-0.949308511,2.58231792,1.18409467,1.09862512,-0.0525186695,0.379177745
1,-2.68347059,2.32546616,1.47512743,-0.556677419,1.4391957,-1.30484568
2,-0.491931968,1.10246295,-4.43946482,0.0996244856,2.08087402,0.697569137
3,-1.19477524,1.41062237,-3.25418535,-0.948117384,1.34348069,1.72211562
1,-1.08315083,-0.373563734,-0.091745892,0.0837238372,-0.033224817,0.707958337
2,-0.359355655,-2.74121616,0.537740904,0.672184994,-1.72981152,0.859823525
3,1.27449013,1.84054751,-1.5614736,-1.10147531,1.63610315,-0.622954025
2,0.945507724,0.873205349,-2.30946497,-0.201727807,0.686113071,1.34191747
1,-2.37473274,-1.60637012,-0.568308187,-0.484390239,-1.01650631,0.463178414
3,1.18612202,2.12708544,0.310250836,-0.326129079,-0.296417645,-2.51667853
2,1.22149187,-0.61927255,-1.63995199,0.497103253,-0.232216163,-0.764625162
3,0.878447892,2.86285115,-2.06172081,-0.844057191,0.720763558,0.608675393
1,-1.01618246,0.153487072,3.16593672,-0.207272266,0.554173039,-0.421000492
2,0.548758218,-1.07848051,-1.75868283,0.429475575,0.8299624,2.07685507
2,0.232448259,0.0250343691,-1.22885791,-0.0478031066,-0.217941297,0.645213657
3,-1.52409172,1.14320258,-2.74655895,-0.462996366,-0.239604743,2.19260741
3,0.325054393,2.01181766,1.0456057,0.0306320049,1.29486896,-2.25696642
2,1.32710609,0.0949550045,-1.93403629,1.11238127,0.443646225,-0.598307836
2,0.840980324,-1.57371205,-0.409209193,-0.321369394,0.431250998,0.981758338
2,0.35689454,1.10565652,-0.794127703,0.506214577,1.54475008,0.70279062
1,-0.0212391415,-0.613133936,0.414238859,-0.754626212,-0.314953538,-0.111348353
2,2.39783481,-1.27691781,0.2256295,0.420657836,0.474753892,1.64815139
1,0.142099183,-0.849380293,2.40512553,-0.733233429,0.201511708,-0.205601204
1,-1.63746005,0.0393895624,0.651924868,0.527111066,0.150419488,-0.891112864
1,-0.235972186,-0.157440675,0.366834909,0.84331322,-0.0665959485,-0.725312938
3,0.00224197476,2.61976126,-2.85591523,0.244279637,1.3227992,2.02209105
3,0.147728472,-0.0899082898,0.337003068,-1.04960809,1.45938482,0.122003373
3,-1.14164257,0.965295566,0.363234694,-0.902807172,1.23685854,-0.906559896
3,0.623059625,1.5156636,-0.768113004,-0.458069128,0.293150485,-0.931389629
3,-0.107206096,3.16151645,-0.667331434,-0.483249751,0.508613762,-0.721028135
3,0.0231546016,-0.898416271,1.21924112,-0.696007706,1.78708649,0.608986333
3,0.996473247,2.25185648,0.323442673,0.039828272,-0.0931433767,-0.878632837
2,1.31172686,0.560820116,-0.497320888,0.592667747,-1.37927718,-0.331670286
3,-1.66994819,1.9944662,0.97354359,-1.03363593,-0.556376219,-1.59841211
2,0.247173438,1.34966396,-0.197362031,0.642775552,0.414270182,0.668467328
2,2.69638638,-0.58806797,0.620829171,0.49022671,0.213917331,-0.601083479
""",
"""Class,Speed,Load,Current,Motion,Force,Torque
1,1.03364144,0.103003122,0.430936467,-1.19084816,0.284009646,0.0526634437
2,1.72969599,0.502887105,0.597803397,-0.710621885,0.590340523,1.02229501
3,0.724788719,-2.70026685,-0.254204033,0.746464826,1.23224427,2.35542393
3,2.37275034,1.32185549,1.08421197,-0.755986283,0.504097359,1.8743241
3,1.89121175,2.68672962,0.470765733,0.427758197,0.48164675,2.45380921
1,-1.11885427,-0.219961397,0.0804752453,-1.03639625,2.29526242,-0.364080395
2,1.06892698,-1.30796071,-0.773067726,0.231231769,1.05163971,1.04949309
2,-1.76191167,-1.02501639,0.803770038,-0.560235233,1.47457544,1.21868082
2,1.59867531,-1.17351757,-0.82510437,-0.443417851,1.16074774,1.06407701
2,-1.84057762,-1.11876748,0.913569248,-0.207111529,1.62198125,1.13969234
1,-0.574185696,-0.767612977,0.724512619,0.618143182,1.53493715,0.0498438854
3,1.36357461,-2.37668259,-1.01162013,0.20929983,0.744113962,2.42440672
3,2.92536006,1.02391026,0.29009639,-0.97224854,0.760589668,2.38109808
1,0.948644475,0.428876497,0.517619598,-0.549599476,0.518741753,0.399720823
2,-1.78283039,1.21584884,-0.706006995,-0.234238619,1.99166864,0.895430637
2,-1.89792097,-1.00852842,1.04330416,-0.626506026,1.82824727,1.50567116
1,1.33628933,0.263080169,-0.121007093,-1.21971129,0.29231345,-0.00382108032
1,0.728173132,-0.568580523,-1.21197312,0.238052159,0.944094927,0.157689315
2,0.0982396683,-2.23656058,0.0452470782,1.2773819,0.969561824,0.768199086
1,0.615393927,-0.000461079024,-0.432660513,-0.849725184,0.780869359,-0.145057742
3,1.36139719,-2.1661441,-0.699035571,0.495126166,1.21463224,2.23213403
1,0.599914713,-0.553215269,-0.798572854,0.496959925,1.33898378,0.238149539
2,-1.68003209,-0.946579117,0.571299596,-0.621926895,1.84255206,0.834211077
1,0.390176228,1.06936597,0.85576459,0.473283832,0.423118688,-0.301217034
1,0.218388778,-0.925127191,0.0914920969,0.956193153,1.24205458,-0.255816568
3,-2.13701974,-2.61338513,0.996218123,0.59048889,1.53535414,2.28275132
1,0.82456779,-0.241423764,-0.397914179,-0.74694991,0.825445528,-0.0169581174
1,0.472492761,-1.24059557,-0.792945707,0.657235856,0.74267769,0.0270979652
3,-2.84827232,1.23188902,-0.879009072,-0.757663292,2.17403348,2.31633602
1,-0.521882437,0.306162935,-0.755860187,-0.512786478,1.83987216,0.0987353097
2,1.35921415,-1.45270387,-0.831249078,0.256527847,0.805375749,1.26373154
1,1.05339349,0.234742609,0.560142987,-0.633020477,0.532020527,0.189985822
3,1.54511421,2.38045411,0.877136442,0.423972884,0.23751491,1.97210825
3,0.496937799,2.47070132,0.676338783,0.942088471,0.61367737,2.17365118
2,0.224564265,1.75432672,0.205656693,0.915374939,0.0164657341,1.13306101
3,-2.31533653,1.95028734,-0.995193191,-0.0939964712,2.45320865,2.31908474
2,1.32031341,1.55534557,1.11483018,-0.220674349,0.51621098,1.00623996
1,-0.0805779432,-0.88795703,-0.117368019,0.72800611,1.21403484,-0.125701614
3,-2.78525554,-0.240273758,0.387845495,-1.07222062,1.64965073,2.52371052
3,-1.1010104,-2.69568994,0.745902933,0.734053526,1.53617755,1.88996976
2,1.85079536,-0.241262872,0.377615126,-1.15963753,0.365537318,1.01585199
3,3.02336638,-0.852241491,-0.704339241,-1.06583721,0.993711809,2.57248984
2,2.07741944,-0.711884802,-0.70583803,-0.794353119,0.600887725,1.23707788
2,-2.18439582,-0.481875705,0.553217029,-0.99284198,1.74226579,1.15676484
3,0.356886224,-3.18834913,-0.158747242,0.864292901,1.29035949,2.15387162
1,0.196313641,-0.812592291,-0.668738797,0.862061959,1.39370473,0.032890343
2,-1.69068381,-1.13288907,1.02189428,0.0329268592,1.69019065,1.35454113
3,3.08096575,-0.406558442,-0.184707415,-0.893023789,0.519395971,2.43713249
2,1.88074141,0.0722577965,-0.0374435161,-0.975751646,0.451427158,0.777600928
1,-0.511895086,-1.07796466,0.282446813,0.615086967,1.37679567,0.012316678
3,2.24345734,1.59862358,0.992955408,-0.239739602,0.282220819,2.17783577
1,-0.893593806,-0.0977452626,0.149938778,-1.11940858,1.82013927,-0.227878437
1,0.951497704,-0.826215389,-0.316001546,0.535503402,1.06423853,-0.144355411
2,0.698996885,1.87195401,0.677229292,1.08996707,0.155933058,1.2477143
2,-0.043685631,-1.96457972,0.194658174,0.937758044,1.16558865,1.01311629
3,2.4053094,-1.71880864,-0.95356053,-0.489976709,0.554565151,2.35600133
2,-1.52657393,1.35543675,-0.906995814,-0.493482871,1.91437173,1.34822939
3,-2.1794134,-2.10422514,0.795988489,-0.319249926,1.41345594,2.11870351
3,-0.105240569,-3.3389012,-0.0745968669,0.940918602,1.18779874,2.19083853
3,0.938043607,2.9111809,0.717112103,0.35805452,0.173134411,2.53330814
3,-1.30076395,-2.47472193,0.711929389,0.704702052,1.36082619,1.98933178
1,0.691694662,0.509899285,1.11896388,0.0126309626,0.426035709,0.126170903
2,2.01113459,0.909893462,1.05396485,-0.614388296,0.289180269,1.24950191
3,-2.45839479,-1.63547627,1.03366313,0.206010136,1.70469969,2.26620301
1,0.00418979162,-0.890750424,-0.230327776,1.16570795,1.4577643,0.226518296
1,-1.02788109,0.361500794,-0.868301103,-0.496057219,1.80504265,-0.0517016537
1,-0.974681918,-0.102888799,0.266778362,-0.736597732,1.96447973,-0.400609488
3,2.91892843,0.652263497,0.460576739,-1.0200108,0.349053038,2.48121521
1,0.271647057,0.934026782,0.334750063,0.707120595,0.133639485,-0.143040679
3,2.53097091,-1.37690538,-0.588984994,-0.492924498,0.740376454,2.10809476
3,3.11116848,-1.2739457,-0.297583248,-1.04743817,0.86110765,2.14059337
3,0.808328127,-2.86422284,-0.703723812,0.904465098,0.922146567,2.30329319
2,0.680589698,2.25148875,0.63523425,0.84545089,0.0226366108,0.871290451
1,0.922941685,-0.333478814,-0.823406905,-0.388408112,0.762513086,0.15160833
2,-0.469007672,-2.07197325,0.349614722,1.03530079,1.30805875,1.04346619
2,1.5382519,1.23476099,1.17151611,-0.178897886,0.147336197,1.13271101
1,-0.899953455,-0.630346578,0.586632293,-0.717723947,1.37093043,-0.0337147564
1,0.718895318,0.515761282,0.88591832,-0.147137384,0.695556858,-0.0768088688
3,2.10880995,-2.40727423,-0.984356694,0.442203643,1.01646568,2.18676989
1,-0.309438618,-0.71739268,0.213458767,0.736745446,1.5311501,0.110552586
3,2.05649892,2.41948184,1.11068417,0.392888271,0.184832862,2.06449048
1,0.733345353,0.427924984,1.05410976,-0.241895237,0.45252147,0.0723613686
3,-0.830287795,-2.6172261,0.499066462,1.06706352,1.52144798,2.29229907
1,-0.813837264,0.619328153,-0.987975131,-0.499259879,2.08111865,-0.333007839
3,1.74302004,-1.91529678,-1.15815678,0.679985594,1.23909374,2.22013433
1,0.924181029,-0.0267791994,-0.797041836,-0.637224101,0.602089889,0.220768998
3,2.09110436,2.60513228,1.00083162,-0.099809169,0.704667304,2.09904199
2,-0.865241198,-1.48726648,0.621125057,1.00480854,1.34686274,1.19364364
3,-1.75220247,2.44220493,-0.911216329,0.324269235,2.36836317,2.15291064
3,2.12145296,2.5121155,1.03726881,0.0620001216,0.283652032,2.12903377
2,1.01826304,-1.75397828,-0.900312933,0.373650829,0.833747408,1.2012102
2,-0.597104009,-1.79342036,0.508642903,1.02857304,1.01570845,1.0073967
3,1.0072502,3.25951743,0.831644492,0.690830958,0.0881408703,2.57684539
3,0.267470926,-3.13412403,0.301245077,0.959852602,1.50720146,1.92543463
3,-0.00221252572,2.96707387,0.240228696,0.792399923,0.107644761,2.15651571
1,0.714398151,0.19277643,-0.0389231999,-1.14375792,0.553969585,0.0910650849
3,1.13116875,-2.77236891,-0.974586966,0.177565755,1.18397226,2.0853966
3,-3.05344769,0.221530423,-0.136546372,-1.41246899,1.95685089,2.20690094
2,1.00288892,-1.37508797,-0.702836668,0.416203321,0.695894746,1.26283821
2,1.36965309,1.7515033,0.795443432,0.364144317,0.558418522,1.1876151
1,0.463935248,1.10289259,0.67684824,0.512140063,0.341160049,0.0808282888
3,-2.39717504,1.90240388,-1.18063982,-0.453283741,1.98478509,2.21563263
3,-3.00400796,-0.859553743,0.745420216,-0.827134038,2.04068513,2.07265403
3,0.138892878,3.145242,0.152377577,0.901090787,0.0271147184,2.18088298
2,-1.68973848,-0.544427301,0.806378083,-0.423777688,1.62684331,1.1388454
1,-0.923689956,-0.0269603206,0.730718622,-0.741637342,1.57216474,-0.128505426
1,-0.892755613,0.156513056,-0.116299948,-1.20235994,1.94675565,-0.169333854
2,-0.56688976,-1.99982666,0.396491721,0.845911958,1.15995703,0.900713928
1,0.237081223,1.31374206,0.635677475,0.762866116,-0.03677928,-0.409629709
3,3.14966329,-0.606464263,-0.0723199289,-1.13659136,0.490195408,2.16828289
3,-2.67634357,-1.62299234,1.22172962,-0.424013899,1.62628119,2.04252879
3,0.139621683,-2.69128891,-0.0310194173,0.564814682,1.58178312,2.0680433
3,2.47347567,1.5168171,0.618594442,-0.665789455,0.39407962,2.33346819
2,-0.0578904336,1.99637102,0.290501035,0.960005454,0.203897961,1.1376765
1,-0.492809704,-1.04597574,0.641762062,0.895118903,1.38742553,0.0445366307
2,0.623216566,-1.59828918,-0.634137302,0.823995739,1.06322101,1.38158014
1,-0.475638672,1.11188218,-0.18007653,0.801556677,-0.381968941,-0.337965844
3,-3.05057564,-1.12860175,0.824435674,-0.922519689,1.81628595,2.17816449
3,-2.14949268,2.01600876,-1.03630937,0.135675266,2.61993815,1.77913818
1,-0.5772272,-0.886433213,0.876905639,-0.269510199,1.52446607,-0.27661591
3,2.52701588,-1.56896659,-0.599158217,-0.491241029,0.685637475,2.09325376
2,0.146218844,2.11298145,-0.120325133,1.00166896,0.0583467517,1.1276608
2,0.274481392,2.14303892,0.973195316,1.10474887,-0.154258523,0.671257133
3,-2.21581109,-1.66794259,1.00787955,-0.417886885,1.67027219,2.06459475
3,-2.58159542,2.06814456,-1.09233849,-0.283040197,2.29333644,1.9654311
2,-1.93880243,-0.83501191,0.683964089,-0.639451956,1.70957533,1.18881431
3,-2.72040598,1.12237107,-0.621259755,-0.876431059,2.13047551,2.3227826
1,0.799102273,0.681954075,1.16031862,0.0437839588,0.183824355,-0.051348332
2,2.02432518,-0.617800407,-0.548038065,-0.977008763,0.575386524,1.19881966
2,-1.9281183,-0.145037988,0.386864741,-0.753839018,1.88162802,0.88959673
1,-0.938119691,-0.320408721,-0.0943094819,-0.991409004,1.86301793,-0.0698424839
1,-0.991576748,-0.0218734895,0.167229355,-0.799774444,1.85492094,-0.00967829457
2,-1.85548016,-0.467218873,0.286493345,-0.974496888,1.61724313,1.25440681
1,0.213661712,0.968767909,0.829331481,0.62180345,0.125467196,0.227518515
3,2.87823317,-0.900788248,-0.889899879,-0.645075909,1.04007243,2.17590657
1,0.93610344,0.0643704523,0.713998325,-0.495721244,0.488939717,-0.245979393
2,-2.00047164,0.837114083,-1.01102159,-0.46285066,1.80888868,0.829996239
1,-0.990689941,0.473915391,-0.836293327,-0.668797729,1.73634107,-0.302115327
1,-0.708891558,-0.333737909,0.59803788,-0.604035687,1.93873088,0.0259550153
1,0.538798435,-0.931520506,-1.32425673,0.0562791842,0.779423567,0.0730299599
1,-0.74251552,-0.574399775,0.114001194,-0.992127443,2.07509204,-0.131084195
1,-0.843756092,-0.118393308,0.101299628,-1.17885286,2.01698843,0.0656491614
2,1.87233503,-0.576769124,-0.631414984,-0.803242978,1.00304947,0.865214539
2,2.13107392,-0.125252904,0.328242488,-0.968760003,0.559934255,0.91875243
2,0.427873445,1.78257211,0.17016015,0.67475193,0.0166782503,0.876698748
2,-1.18223159,1.20714186,-1.05849959,-0.253215779,2.22065537,1.39733462
2,0.758294998,1.94345044,0.735322425,0.538892103,0.228730117,1.35846018
2,-0.0787578171,2.14805068,0.503793136,1.11952112,-0.022127675,1.00293787
1,-0.760851677,0.629113598,-0.749889352,-0.229361569,1.8287614,0.582765064
2,-0.945222075,-1.46111004,1.0328244,0.562703709,1.80734642,1.11252651
2,1.04624634,-1.97847435,-0.647435161,0.901319342,0.929660831,1.26547695
1,1.03993178,0.00825011902,0.120715402,-0.967375597,0.746547713,-0.0683626159
1,1.17854449,0.236066746,0.937790946,-0.718527793,0.574304234,-0.0202424002
3,-0.8108516,-2.84101064,0.627091609,0.867099248,1.58066478,2.48596787
3,2.01681164,2.20321769,0.992788613,0.215334061,0.0213217145,2.27663248
1,-0.807589998,0.811841851,-1.03539774,-0.350571097,1.7132269,0.194253451
2,1.85239026,0.0565109167,0.0836247905,-1.04401031,1.06698845,1.06796163
3,2.27106801,2.05180193,0.970221878,-0.0362058842,0.265908611,2.24334949
3,-1.81760467,2.65373481,-0.570004184,0.0636132179,2.47943997,2.15905441
2,0.539281573,1.46661164,0.634007537,0.548091019,0.535807355,1.12263839
1,-0.0678695808,-0.964478693,0.134314251,0.695426101,1.3997166,0.234067721
2,1.41428105,-1.41814735,-0.629580667,0.0218223404,0.999649329,0.783813489
1,0.304005718,-0.978020306,-0.828344208,0.626304433,1.39525771,-0.0338413417
3,-1.33133278,-2.31615362,0.792876182,0.525878182,1.83299914,2.08197818
2,1.8882683,-0.676612157,-0.519454197,-0.923063347,1.12484306,1.16735247
2,1.70795785,0.582776847,0.362263416,-0.767986988,0.59316682,1.13510991
1,0.262424054,-0.760275178,-0.837168626,0.191099626,0.877795694,0.127691131
2,0.101311331,-1.88414617,0.345293234,0.859065739,1.40592887,1.11956319
2,2.19016803,-0.0364501435,0.130260702,-1.33883415,0.431056629,1.22567506
3,2.37300535,1.3168656,0.970569743,-0.635432551,0.36927654,2.22225987
3,2.36137523,-2.21209775,-1.26001212,-0.11924613,0.698411032,2.06840839
2,-1.50924938,0.681859119,-0.465245563,-1.06520245,1.91725654,1.18020469
2,1.4337921,-1.35868921,-0.91789355,-0.278988455,0.725001803,0.998177614
1,-1.14642551,-0.525639065,0.407867777,-0.893675642,1.7121758,0.0217322968
1,-0.139004973,-1.11640366,-0.157413211,0.814814147,1.15132915,-0.131572364
1,-0.623010107,0.786700958,-0.855596982,0.187176426,2.24033073,-0.240428692
1,-0.980302921,0.277872829,-0.231164968,-0.841969681,1.70965951,0.111236581
2,0.392119044,2.13369989,0.398912976,1.03734768,0.10669358,1.06367898
2,1.84110876,0.442761984,0.316201193,-0.86681359,0.485584301,0.930782363
2,-1.39620581,-1.56870727,1.37380708,-0.0965226108,1.29111869,1.2943556
3,-0.768846591,-3.16984879,0.467327089,0.744718127,1.41179571,2.43268118
3,-1.50910942,-2.87817547,1.05381938,0.409765837,1.28401952,2.14309234
2,-1.27590368,-1.73388749,0.664141236,0.409864334,1.58613128,1.22151176
1,0.763067829,0.770752285,0.862801737,-0.871703339,0.639918536,0.0816309157
1,-0.98438241,0.402812113,-0.970566612,-0.637966966,2.07944192,-0.416721762
3,2.84966523,0.154794638,0.219299705,-0.947649223,0.720775146,2.09057858
3,1.42203577,-2.68360769,-0.575650415,0.574453458,0.998206406,2.34008203
1,-0.327815349,-0.785550324,0.606680345,0.752719841,1.5323127,-0.0730443234
3,-2.81103492,-0.902380795,0.859262292,-0.812351342,1.71259922,1.85785488
1,0.893659301,0.334505355,0.726575082,-0.539317491,0.672816567,0.22861191
2,1.69782436,-1.07079465,-1.18531602,-0.611426789,0.934950851,1.56471643
3,2.78039807,1.09182843,0.765677196,-0.921095482,0.341849948,2.20255848
1,0.387932915,-0.568447882,-0.990148995,0.46133149,0.896387675,0.0682455015
2,1.3201076,1.6238905,0.881427129,-0.0280366724,0.196155724,1.19204549
3,-2.57809846,1.90457985,-0.962834704,0.16569802,2.00495283,2.37357013
2,1.29564735,0.761409614,0.8169599,-0.641176087,0.356014182,0.967265453
2,-0.573743046,-2.0276242,-0.175320961,0.867201801,1.07960602,0.922929396
2,1.60787676,-1.33797841,-1.1434992,-0.0386366821,0.871646061,1.2799185
1,0.862501495,-0.563700667,-1.20372102,0.233672073,0.455166694,-0.0364191662
1,0.883142289,0.549179204,0.714025699,-0.476866175,0.592236012,-0.0144423845
2,0.434583111,-1.85294888,-0.39366061,0.987345414,1.49386025,0.876882427
2,1.23761757,-1.57281566,-1.00139616,0.422663715,0.617767349,1.18894747
3,2.70117759,0.712076651,0.357826521,-0.811953477,0.527903413,1.9786012
1,0.607500789,0.396089894,1.06299204,0.0538076806,0.238965123,-0.0108024066
1,0.30252514,0.493713963,0.575741197,0.361614629,0.34811759,-0.179690168
1,0.719648379,0.159369596,0.564252428,-0.784628887,0.375630759,0.164331637
2,1.71967907,-0.873544792,-0.528118495,-0.792275013,0.857329973,1.27243014
2,1.2546622,2.13837265,0.870167453,0.380985922,-0.34909785,0.924414711
2,-2.0160524,-0.173561185,0.118514616,-0.891520283,1.41128593,1.28696293
3,-2.67167528,-0.159937164,-0.0140437994,-1.15455605,1.76533469,1.93356352
3,2.2396222,-1.72849031,-0.837205929,-0.220599772,0.607015801,2.18920118
3,-3.37807479,0.495744474,0.286928937,-0.836267838,1.95600326,2.39775686
2,1.97855392,0.341330552,0.438361461,-0.881597333,0.60602788,1.18513448
2,2.12626465,-0.480289826,-0.677719693,-1.07172759,1.12128373,0.822221185
2,0.699714654,-1.76102391,-0.529664284,0.609243335,1.17007099,1.13009237
1,-0.842706309,-0.312123726,0.702243236,-0.866254286,1.59250403,0.184496706
2,1.09241257,-1.686487,-0.701026133,0.666834404,0.943812941,1.17837705
2,1.88891936,-0.664111673,-0.752317198,-0.60409252,0.631287242,0.996863992
2,-1.55504007,-0.99113893,0.759527166,0.168094893,1.42737278,1.30267878
3,1.34572688,-2.64811615,-0.522749,0.890099355,1.15301208,2.18459565
2,1.52060265,1.70267276,1.47098018,-0.131508602,0.491177238,0.747937854
2,-1.8380117,-0.636387403,0.450223454,-0.654897221,1.80115118,1.0260181
2,-1.72109547,-1.19858162,1.01827322,-0.267404153,1.91027041,0.910400981
2,1.13568166,-1.87360813,-0.531035036,0.963928693,1.1108859,0.896497022
3,-1.96532821,-2.29511832,0.919083521,-0.171001034,1.33811723,2.39014426
1,-1.09609571,-0.632881022,1.15460134,-0.234444195,1.80173961,0.0801117004
1,0.467625257,0.975227744,0.967858159,-0.110607234,0.506203729,-0.31382597
1,0.680122511,0.487348589,0.415084274,-0.911316331,0.402297213,0.205763339
1,-0.389586952,-0.983370604,0.677237865,0.853004916,1.6198213,0.188412814
3,-2.51567832,1.44454267,-0.676671749,-0.175272404,2.22280763,1.9135475
1,-0.432525966,-1.23330781,0.557271566,0.824786676,1.06744002,0.187249684
1,0.985743167,0.372828848,0.906132067,-0.393676804,0.353973677,-0.0139195128
1,-1.17139026,0.865736747,-1.15276997,-0.155478497,2.39329426,0.179378243
1,-0.00783070163,-1.04591394,0.423358205,0.973434027,1.26648979,0.383698322
2,-1.70224377,0.903038721,-0.910535883,-0.920315448,2.21687523,0.830116745
1,0.66456315,0.854337479,0.933080279,0.0611849461,0.338774999,0.0507889603
3,-2.25173886,-1.95459561,0.823537724,-0.257313581,1.57490957,2.21683726
2,1.61222583,1.38306954,1.27529911,-0.556198235,0.502588138,1.43861249
3,-2.08272275,2.02251753,-0.926968144,-0.00316506172,2.1456798,1.73375484
3,0.92264307,-2.74383636,-0.564112919,0.790714257,1.14273125,2.38175775
3,1.74324223,2.34448077,1.10035115,0.134630257,-0.141951294,2.42393939
2,-2.05983711,-0.321687122,0.0304467853,-1.02227571,2.01430545,1.1094447
2,-2.01902983,0.894244933,-0.611792931,-0.632837255,1.88851547,1.03459974
2,0.940449894,1.78703253,0.755645879,0.881638653,0.0987174938,0.972082468
1,-0.937036332,0.452137796,-0.737678776,0.0248655156,2.11522096,0.153618042
3,-3.03354811,0.402231565,-0.413633784,-1.11283091,1.66924646,2.26721915
1,-1.03685887,-0.0889531888,0.246640945,-0.725276163,1.79262506,0.413163184
2,-2.10362073,0.314112753,0.122635628,-0.589736924,1.81028389,1.01186752
1,0.23398403,0.885812668,0.456315262,1.1051804,0.0792785773,-0.132439152
2,0.82867866,1.34184831,0.9050037,0.421896548,0.105178502,1.19959844
3,0.72111094,-2.89393422,-0.332660888,1.17447205,1.15520992,2.54476181
2,1.56106246,-1.25313253,-0.996125694,-0.373350647,0.802306122,1.03567769
1,-1.05928028,0.243629031,-0.238734154,-1.20002573,1.95654136,-0.0990629097
1,0.799137215,0.827645284,0.955733664,-0.347968065,0.732496982,0.0322421895
3,-2.54328833,-1.25515273,0.209034057,-0.506831696,1.81557199,2.36792044
3,-2.81740542,-1.60753803,0.747874135,-0.557960245,1.75047445,2.19522415
1,-0.941977552,-0.164271856,-0.581844373,-1.01239357,1.80520504,0.0304508268
2,1.62714283,-1.08522742,-0.985458621,-0.646637278,0.605134086,1.02904692
3,2.21984471,2.21471846,0.834388442,0.0896825014,0.183277777,2.23728437
3,0.183779801,-3.46796482,-0.0294209904,1.06486092,1.29252543,2.26649457
1,0.379748802,0.60989302,0.719015343,0.930454213,0.183757207,-0.084509205
1,0.720733983,-0.202474849,-0.474952574,-0.761147621,0.521599865,-0.268431046
2,0.362112426,1.85850088,0.322676387,1.13134517,0.13967336,0.9767711
1,-0.140234467,-1.0629775,0.354863713,1.36613714,1.33962994,0.112990929
3,-2.10191851,1.87888891,-1.06485095,-0.0535695017,2.49688747,2.19490661
1,-0.547877174,-0.98911795,0.310611829,1.16779304,1.44122247,0.180945323
1,0.784959478,0.632335056,0.781734842,-0.0413524678,0.153571169,-0.00481724612
1,-0.102510381,-0.952554475,0.547065767,0.799671596,1.39418934,0.169831072
3,2.66714269,-1.66883601,-0.723726969,-0.83531038,0.844500581,2.53658832
2,-1.56431888,-1.36048834,1.14184616,0.0299015211,1.41152666,0.950424378
2,-1.00957866,-1.78071301,0.256756391,0.758968851,1.37199503,1.24831316
3,-0.0372911358,-3.10426076,0.148592955,0.875950209,0.948094105,2.20211026
2,-1.02545504,-1.8942325,0.914439957,0.662291098,1.10742894,0.959806788
1,-0.940102142,0.488126273,-0.815889759,-0.260749854,2.07819077,0.0285365549
3,0.647150227,2.51247753,0.417317928,0.945844342,0.166618295,2.36298897
3,1.50189614,-2.55046336,-1.15324257,0.352706363,1.06725168,2.18299921
3,-1.69816888,-2.46792618,1.12137799,0.276596908,1.71774217,2.12687775
2,1.90874652,0.528046921,0.873462116,-0.602511426,0.651058358,0.992790642
3,0.969130652,-2.6728642,-0.363204519,0.795567514,0.994777062,2.15689864
3,-2.62591806,-0.999775717,0.67226895,-1.09847686,1.38428622,2.10294572
1,-0.396308644,-1.3217826,0.511510355,0.615708836,1.38524719,0.0156481455
1,1.30892899,0.240488769,0.373028454,-0.946088171,0.340316504,0.075944072
3,2.62255852,-1.6445124,-1.06313162,-0.21737175,0.845199087,2.10982601
3,-2.60737268,-0.560339502,0.0644245468,-0.875512549,2.00381018,2.05258699
3,-2.9507173,0.857847632,-0.540960463,-0.809192725,2.2076936,2.11170007
2,2.03049264,-0.285289925,-0.300062498,-0.776248123,0.877542775,1.13545414
1,-0.64724826,-0.891687773,1.31001491,0.107636272,1.23818611,0.0698814181
2,-1.40067784,1.38300252,-0.806093554,-0.0605839132,2.46784157,1.020317
3,2.4940431,1.54371257,0.780026817,-0.268476371,0.519099577,2.29570157
2,-0.343330991,-1.7965077,0.339070179,0.972035772,1.11584602,0.932804047
1,0.0512145486,-0.921277002,-0.064357325,1.10862986,0.995010043,-0.218942035
3,2.9656762,1.44572697,0.792953578,-0.246528647,0.477885986,2.21014118
3,-2.81473117,0.507601071,-0.387820092,-1.30235466,1.79095783,1.95685012
3,1.4477363,-3.04913529,-0.480023355,0.330345073,0.906125518,2.2154475
1,0.665528982,0.124920589,0.778369113,-0.576243549,0.29677413,0.04433157
3,-2.67724799,-1.07291701,0.530014949,-0.914402843,1.69538146,2.21583431
3,-1.41525307,-3.07368644,0.803494541,0.796971644,1.68519908,2.18253215
3,2.86007782,-0.895571996,-0.653928578,-0.597411342,0.899310738,2.62750001
3,-3.18206606,0.39061546,-0.261734699,-1.06574748,2.17636444,2.23957489
2,-1.58961304,-1.17076395,1.48763374,-0.134694894,1.18162303,1.15815561
3,-0.658293296,-2.86407006,0.136715026,0.51073225,1.53403556,2.4562232
2,0.513404481,-2.02832054,-0.39565214,0.98906745,0.975940194,1.13527128
2,-0.601371443,-1.44004976,0.575290373,0.665854132,1.2774713,1.11619548
2,-0.839143344,-1.5045953,0.928637904,0.236560051,1.52334515,1.12672262
3,-0.546867292,-3.19437715,0.167328299,0.881155276,1.13893897,2.44493262
2,2.27291946,-0.0212484445,-0.225551991,-0.857897325,0.530922941,1.05822546
2,0.444855131,1.97318374,-0.110444397,1.13156748,0.251505036,1.22201639
3,2.4383116,1.89422924,1.14197402,-0.359208153,0.415912849,2.16480509
1,-1.0763577,-0.216428795,0.388295779,-1.27222791,1.74025482,-0.242329493
2,-0.182982032,-1.97721225,-0.0326909733,1.00176478,1.5383304,1.08891729
3,-2.11199247,2.05657415,-0.999948212,-0.13362313,1.98097712,2.20468944
1,0.821173264,-0.82441352,-1.21358894,0.129968736,1.13633144,0.114755681
3,1.42278546,2.77241072,0.716634164,0.544447452,0.268677866,2.37237449
1,1.04745053,0.212842156,0.622691727,-0.162278798,0.376920535,0.0369849255
3,2.3713843,-1.97535859,-1.02523526,0.040236458,0.654942036,1.95042974
3,0.522748067,-2.83242215,-0.659925954,0.791876971,1.27522326,2.08751536
1,-0.603125935,-0.620817334,1.00480449,-0.317754547,1.56534762,-0.0835385565
2,1.66333734,0.677814896,0.389370471,-0.798507952,0.432493823,0.45478446
1,-0.272547858,-0.751272696,0.920400752,0.316213526,1.42075126,-0.201136979
2,1.0634668,-2.14290697,-1.0814834,0.88075448,1.11941463,0.885568703
2,-1.4583392,-1.5096876,0.848951372,-0.136397602,1.76064391,1.03485839
3,-3.52975218,-0.0124990774,0.397621055,-1.20202009,2.05438255,1.83432389
3,2.63776475,-1.38571248,-0.975712774,-0.451780653,0.662756212,2.30421587
1,-1.02871332,-0.495094584,0.909414117,-0.443742037,1.77098748,-0.0518098417
3,-2.47874684,2.21255056,-0.898380563,-0.355017633,1.86920446,2.42072389
2,-1.20381807,-1.32523318,0.914167787,0.248528229,1.54599144,1.00152757
3,2.74802359,-1.55906175,-1.03000731,-0.83565491,0.908421203,2.07149548
1,0.112446037,-1.1341392,-0.672982406,0.516400116,1.15184686,-0.19885066
3,0.685044987,-2.72973345,-0.203720925,0.936734266,1.57249606,2.26669383
2,0.226882186,-2.18895665,-0.320378158,1.15700846,1.21996893,1.08333581
1,-0.905051649,0.158353098,-0.535323492,-0.673806007,2.11084385,-0.027255305
2,1.33083008,1.77980569,0.903005108,0.264224311,0.217602449,1.42421713
3,0.0331786835,-2.94389914,-0.278443147,0.958352339,1.19062284,2.52152794
1,0.710900519,0.972667907,0.753958493,0.00689880477,0.318300759,0.332442661
1,0.315108737,1.06795243,0.279395364,0.797067479,-0.0744978256,-0.155895054
1,0.062775451,-1.13515243,-0.0170565692,1.07153102,1.25316461,0.140590454
2,2.13835656,-0.474425123,-0.630179534,-1.37354724,0.74412037,1.07395752
1,0.366192672,1.03120382,0.202519371,1.21391895,-0.0281290091,0.368548227
2,-2.15223481,-0.480501332,0.751224359,-0.939664107,1.78914013,1.08752912
2,1.92186672,0.50004232,0.865468948,-1.03166352,0.686094046,1.43943606
1,-0.804474647,0.111691547,0.379873833,-0.69855795,1.77049862,-0.0121315481
2,-1.46178922,1.28316392,-1.07734696,-0.391076762,2.29172907,1.25707168
1,0.0950848842,-1.18141753,-0.142959638,0.983078251,1.37491238,0.00964010066
2,0.550132121,1.86488367,0.339255151,1.06565092,0.366274873,1.24476922
1,0.752312832,0.798940785,0.840696409,0.720657501,0.339078392,0.197715415
1,1.18754464,0.611973912,0.315117096,-0.856770206,0.540450583,0.0507011523
3,2.14845228,2.0145659,1.05126257,-0.30930288,0.473467722,2.50407379
1,0.67096905,-0.741993398,-1.2071857,-0.622880184,0.808933928,-0.0577725608
3,0.935279987,-2.66093113,-0.563873919,0.327278378,1.49206888,2.11271902
2,0.450975728,-2.28496191,-0.336791238,1.08763491,1.09146321,1.41822012
1,0.277328218,1.24742747,0.228896218,1.00759013,-0.172868764,0.13522249
1,1.15342366,0.239935238,0.808470209,-0.848118267,0.716617686,-0.0857164701
1,0.527092269,0.38566104,0.942216676,0.299397899,0.454284317,-0.0643359788
2,0.243988242,-2.21954102,-0.119825107,1.0199071,1.15454699,1.14123981
1,-1.12184704,0.494805245,-0.797556393,-0.475631193,2.13672824,-0.0863918291
2,1.29942596,1.42016233,1.20771824,-0.392314832,0.330617183,1.25217508
3,-2.31199179,-1.98959171,0.911418272,0.00249741691,1.70743067,2.31618555
1,0.0982982653,-0.943079111,-0.720505819,0.744457818,1.06691516,0.0107177845
3,0.997393359,2.60155129,0.553826426,0.896854178,0.19680769,2.3771671
2,0.436055731,2.13042403,0.589275706,1.09262558,-0.0131405919,1.06276915
"""]
if __name__ == "__main__":
    main()
