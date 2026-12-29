"""频谱多峰与频段放大  /  Spectral peak details   ·   spectrum_peaks
标出主要频率，展开最强峰附近频段与低频范围
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_spectrum_peaks.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   fusion   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   bloom   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   coral   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/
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
        "name": "低频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "fusion",
        "rows": 1000,
        "cols": 3,
        "seed": 2112738337,
    },
    {
        "name": "中频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "bloom",
        "rows": 1000,
        "cols": 3,
        "seed": 1692698011,
    },
    {
        "name": "高频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "coral",
        "rows": 1000,
        "cols": 3,
        "seed": 333690125,
    },
]
KEY = "spectrum_peaks"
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
    figsize=(8.45, 5.85),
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
        t, x, y = D[:, :3].T
        fs = signalTime(t)
        if KEY in ("psd", "spectrum_time_combo"):
            if KEY == "spectrum_time_combo":
                b, a = panel(f, 2, 1)
                f.subplots_adjust(hspace=0.52, bottom=0.118, top=0.943)
                b.plot(t, x, lw=0.8, c=P[0])
                axes_label(b, "Time (s)", "Signal (a.u.)")
                b.set_xlim(t[0], t[-1])
            freq, z = psdCurve(x, fs)
            a.semilogy(freq, z, c=P[1] if KEY == "spectrum_time_combo" else P[0], lw=1.55)
            axes_label(a, "Frequency (Hz)", "PSD (a.u.²/Hz)")
        elif KEY == "coherence":
            freq, ct, U, w = windowFFT(x, fs, 160, 80)
            V = windowFFT(y, fs, 160, 80)[2]
            coh = np.abs(np.mean(U * np.conj(V), axis=1)) ** 2 / (
                np.mean(abs(U) ** 2, axis=1) * np.mean(abs(V) ** 2, axis=1)
            )
            a.plot(freq, coh, color=P[0], lw=1.7)
            a.set_ylim(-0.02, 1.03)
            axes_label(a, "Frequency (Hz)", "Magnitude-squared coherence")
        elif KEY in ("stft", "cwt", "spectrogram_ridge", "spectral_board"):
            if KEY == "cwt":
                freq = np.geomspace(7, min(165, fs * 0.48), 64)
                sec = t
                A = morletMap(x, fs, freq)
                m = a.pcolormesh(sec, freq, A, shading="auto", cmap=cm, vmin=-36, vmax=A.max())
                a.set_yscale("log")
                unit = "Morlet power (dB)"
            else:
                if KEY == "spectral_board":
                    f.clear()
                    b = f.add_axes([0.115, 0.695, 0.77, 0.215])
                    a = f.add_axes([0.115, 0.131, 0.54, 0.435])
                    c = f.add_axes([0.722, 0.131, 0.22, 0.435], sharey=a)
                    b.plot(t, x, lw=0.8, c=P[0])
                    b.set_xlim(t[0], t[-1])
                    axes_label(b, None, "Signal", "a)  Time domain")
                    fr, mag = spectrum1(x, fs)
                    c.plot(mag, fr, c=P[1], lw=1.1)
                    c.set_ylim(0, min(150, fs / 2))
                    axes_label(c, "Amplitude", None, "c)  FFT")
                    c.tick_params(labelleft=False)
                    a.set_title("b)  STFT", loc="left")
                freq, sec, V, w = windowFFT(x, fs)
                sec += t[0]
                A = 20 * np.log10(np.maximum(abs(V) * 2 / w.sum(), 1e-9))
                unit = "Amplitude (dB)"
                m = a.pcolormesh(sec, freq, A, cmap=cm, vmin=-43, vmax=0, shading="auto")
                if KEY == "spectrogram_ridge":
                    idx = A.argmax(0)
                    a.plot(sec, freq[idx], lw=1.3, c="white", marker=".", ms=4.2)
                a.set_ylim(0, min(150, fs / 2))
            a.grid(False)
            if KEY == "spectral_board":
                cb = f.add_axes([0.963, 0.131, 0.013, 0.435])
                f.colorbar(m, cax=cb)
                cb.set_title("dB", fontsize=9)
            else:
                f.colorbar(m, ax=a, label=unit)
            axes_label(a, "Time (s)", "Frequency (Hz)")
        elif KEY == "crosscorrelation":
            x = x - x.mean()
            y = y - y.mean()
            cor = signal.correlate(y, x, "full") / np.sqrt((x @ x) * (y @ y))
            lag = signal.correlation_lags(len(y), len(x)) * 1000 / fs
            mask = abs(lag) <= 200
            peak = lag[cor.argmax()]
            a.plot(lag[mask], cor[mask], color=P[0], lw=1.5)
            a.axvline(peak, color=P[1], ls="--", lw=1.4, label=f"Peak at {peak:.1f} ms")
            legend(a)
            axes_label(a, "Lag (ms)", "Normalized correlation")
        else:
            freq, z = spectrum1(x, fs)
            a.plot(freq, z, color=P[0], lw=1.15)
            a.set_xlim(0, min(fs / 2, 150))
            axes_label(a, "Frequency (Hz)", "Amplitude (a.u.)")
            if KEY == "spectrum_peaks":
                a.set_position([0.112, 0.583, 0.836, 0.322])
                peaks = signal.find_peaks(z)[0]
                idx = peaks[np.argsort(-z[peaks])[:2]]
                a.set_ylim(0, z.max() * 1.37)
                for j, i in enumerate(idx):
                    a.scatter(freq[i], z[i], s=37, ec="white", fc=[P[j + 1]], zorder=4)
                    a.annotate(
                        f"{freq[i]:.1f} Hz",
                        (freq[i], z[i]),
                        xytext=(33, 10),
                        textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color=P[j + 1]),
                        fontsize=9,
                        weight="bold",
                    )
                    b = f.add_axes([0.112 + j * 0.46, 0.123, 0.366, 0.246])
                    lim = o["zoom"] if j == 0 else o["zoom2"]
                    if lim is None:
                        lim = [freq[i] - 4, freq[i] + 4] if j == 0 else [2, 24]
                    b.plot(freq, z, c=P[j + 1], lw=1.4)
                    b.set_xlim(lim[:2])
                    peak = z[(freq >= lim[0]) & (freq <= lim[1])].max()
                    b.set_ylim(0, peak * 1.14)
                    a.axvspan(*lim[:2], alpha=0.108, color=P[j + 1])
                    axes_label(
                        b,
                        "Frequency (Hz)",
                        None,
                        "Peak detail" if j == 0 else "Low-frequency band",
                    )
        # Allow for the two adjacent tick labels at the lower-left corner.
        for axis in f.axes:
            if not hasattr(axis, "_colorbar"):
                axis.tick_params(axis="x", which="major", pad=6.5)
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


def windowFFT(x, fs, n=128, step=16):
    if len(x) < n:
        raise ValueError("Not enough samples")
    t = np.arange(0, len(x) - n + 1, step)
    w = np.hanning(n)
    frame = x[t[:, None] + np.arange(n)]
    spec = np.fft.rfft(frame * w, n=n, axis=1).T
    return np.arange(n // 2 + 1) * fs / n, (t + (n - 1) / 2) / fs, spec, w


def spectrum1(x, fs):
    n = len(x)
    freq = np.fft.rfftfreq(n, 1 / fs)
    mag = np.abs(np.fft.rfft(x)) / n
    mag[1 : (n + 1) // 2] *= 2
    return freq, mag


def psdCurve(x, fs):
    freq, t, S, w = windowFFT(x - np.mean(x), fs, 256, 128)
    p = np.mean(abs(S) ** 2, axis=1) / (fs * np.sum(w**2))
    p[1:-1] *= 2
    return freq, p


def morletMap(x, fs, freq):
    power = []
    for v in freq:
        scale = 6 * fs / (2 * np.pi * v)
        k = int(np.ceil(5 * scale))
        q = np.arange(-k, k + 1) / scale
        wave = np.exp(6j * q - 0.5 * q * q) / np.sqrt(scale)
        power.append(abs(signal.fftconvolve(x, wave, "same")) ** 2)
    return 10 * np.log10(np.array(power) + 1e-12)


def signalTime(x):
    dt = np.diff(x)
    if np.any(dt <= 0) or np.ptp(dt) > 1e-5 * np.mean(dt):
        raise ValueError("Uniform, increasing sampling times required")
    return 1 / np.mean(dt)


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
SAMPLES = ["""Time,Input,Output
0,0.00486100708,-1.39394482
0.0025,0.68922138,-1.32512115
0.005,1.6356892,-0.553178056
0.0075,1.92206902,-0.268183077
0.01,1.80576587,-0.289803339
0.0125,1.5451208,-0.811480836
0.015,0.814262025,-0.348718916
0.0175,0.181804702,-0.48848166
0.02,-0.249486756,1.26452262
0.0225,-0.55318255,1.31745027
0.025,-0.442732271,1.81385034
0.0275,-0.406615076,2.04200692
0.03,-0.0713525754,1.97893637
0.0325,0.16663845,0.765692102
0.035,0.190408093,0.455259813
0.0375,0.267202861,-0.497292048
0.04,0.262228428,-0.795038049
0.0425,0.24986606,-0.174514206
0.045,0.17463489,-0.402725649
0.0475,0.100897237,0.0295419513
0.05,0.0815275537,0.0972326302
0.0525,0.00447116062,-0.210646585
0.055,0.0069880476,-0.00613060703
0.0575,0.072376343,0.320532665
0.06,-0.236692378,0.256154717
0.0625,-0.453784237,0.658091836
0.065,-1.08372845,-0.515972581
0.0675,-1.34502571,-0.362906779
0.07,-1.5595979,-0.231574686
0.0725,-1.46605953,0.234982041
0.075,-1.12805366,0.509409666
0.0775,-0.484274564,0.0141813677
0.08,0.534272135,-0.253939554
0.0825,1.28246234,-0.779219047
0.085,1.65824409,-1.53087838
0.0875,2.09867418,-1.8604084
0.09,1.83782636,-1.46991208
0.0925,1.42281331,-1.08423643
0.095,0.692595305,-0.40532035
0.0975,-0.0639026935,0.690023246
0.1,-0.658508914,1.62962601
0.1025,-1.07635005,1.70141719
0.105,-1.02294813,2.23825157
0.1075,-0.813437365,1.41060522
0.11,-0.386509124,1.70212418
0.1125,0.147775367,1.18749925
0.115,0.238363102,-0.2320418
0.1175,0.609029611,-0.342705426
0.12,0.561087094,-1.14533635
0.1225,0.250646213,-0.699226536
0.125,0.0353188184,-1.23720644
0.1275,-0.293602023,-0.147595231
0.13,-0.489779572,0.211517193
0.1325,-0.513458964,0.553258545
0.135,-0.503113051,0.589043511
0.1375,-0.639416437,0.508217081
0.14,-0.364920599,0.199875335
0.1425,-0.483366853,-0.111294005
0.145,-0.383780467,-0.196782287
0.1475,-0.700264779,-0.722280278
0.15,-0.467284303,-0.628295949
0.1525,-0.401274055,-0.545393038
0.155,-0.0551062066,-0.985823432
0.1575,0.64466939,-0.443582125
0.16,0.999410799,-0.545629902
0.1625,1.66579261,-0.383781761
0.165,1.76470277,-0.37606891
0.1675,1.93523547,-0.741496652
0.17,1.47759715,-0.541792746
0.1725,0.737818249,-0.0983417573
0.175,-0.114940509,0.646233766
0.1775,-1.00282909,0.981236319
0.18,-1.64022318,2.04818755
0.1825,-1.92090321,2.04642444
0.185,-1.80224336,1.82297282
0.1875,-1.52675154,1.91317909
0.19,-0.80705525,0.838181865
0.1925,-0.0384665922,0.0697341804
0.195,0.672852039,-1.59771921
0.1975,0.850402548,-1.27991361
0.2,0.959467017,-1.93180778
0.2025,0.6322301,-2.20776409
0.205,0.435231882,-1.50325208
0.2075,0.120461758,-0.564151831
0.21,-0.187546619,-0.04291676
0.2125,-0.382336507,0.380217025
0.215,-0.25147778,1.01993289
0.2175,-0.107849998,0.478799679
0.22,-0.0301696328,0.539688805
0.2225,0.272762908,0.404427181
0.225,0.399067147,0.284360964
0.2275,0.153391995,-0.290725252
0.23,0.1127634,-0.281580647
0.2325,0.0129606301,-0.226381784
0.235,0.0256895237,-0.131905505
0.2375,0.0949860754,-0.0542513299
0.24,0.379592884,0.421697469
0.2425,0.448089353,0.520833505
0.245,0.570027348,-0.286384859
0.2475,0.122983313,-0.173230269
0.25,0.251521298,0.00699431273
0.2525,-0.328467603,-0.213063003
0.255,-0.864757725,0.560192645
0.2575,-1.41179659,0.94313806
0.26,-1.59747303,0.36147764
0.2625,-1.52314911,0.273165174
0.265,-1.11402042,0.0710875068
0.2675,-0.431172109,-0.381405255
0.27,0.507751486,-0.17193951
0.2725,1.38533159,-0.927759808
0.275,1.96346643,-1.4065328
0.2775,2.25423965,-1.34001996
0.28,2.12527768,-1.39364436
0.2825,1.28045194,-0.907095482
0.285,0.779478384,-0.450549636
0.2875,-0.0613440016,0.396966094
0.29,-0.836144266,1.28394711
0.2925,-1.21661353,1.63475733
0.295,-1.60322628,2.28502745
0.2975,-1.48700785,2.13790839
0.3,-0.962598264,1.26030633
0.3025,-0.670093506,0.753271018
0.305,-0.289708076,-0.0524325185
0.3075,-0.00306881116,-1.16655276
0.31,0.281056978,-1.65674937
0.3125,0.159199735,-1.60138192
0.315,0.486227811,-1.83916864
0.3175,0.420066866,-1.46702731
0.32,0.735679607,-0.876637335
0.3225,0.928004611,-0.1484555
0.325,0.755718119,0.402947719
0.3275,0.884932771,0.19450135
0.33,0.682810541,0.053353344
0.3325,0.475523954,0.540374035
0.335,-0.168067097,-0.0179121445
0.3375,-0.56511726,0.935111198
0.34,-0.948461729,1.21806751
0.3425,-1.19075564,0.460670357
0.345,-1.23669694,0.92663441
0.3475,-0.645011827,0.6855488
0.35,-0.0574665619,0.251368534
0.3525,0.569851323,-0.281231179
0.355,0.90394967,-0.428423608
0.3575,1.05680633,-1.28308435
0.36,1.04357232,-1.61663197
0.3625,0.550713697,-1.16919805
0.365,0.0879337634,-0.576879555
0.3675,-0.6763114,0.609957069
0.37,-0.926918709,0.493470149
0.3725,-1.10280217,0.811565371
0.375,-0.832767073,0.895176197
0.3775,-0.468428018,1.30843934
0.38,0.0875226572,0.864537462
0.3825,0.502166049,0.514537362
0.385,0.846894645,-0.638789368
0.3875,1.28242424,-0.927287387
0.39,1.04011092,-1.49192737
0.3925,0.696841495,-0.45877703
0.395,0.189218409,-0.717815581
0.3975,-0.321065312,-0.0209017188
0.4,-0.681704199,0.119249455
0.4025,-0.736966727,0.685886145
0.405,-0.707844591,1.31847938
0.4075,-0.648327934,1.30259268
0.41,-0.651169505,0.766223159
0.4125,-0.457496014,0.155360146
0.415,-0.203079686,-0.331528244
0.4175,-0.184211614,-0.956706099
0.42,-0.125069513,-0.714183922
0.4225,0.00817604758,-1.12861835
0.425,0.233014027,-0.694965725
0.4275,0.657168198,-1.01693986
0.43,0.973340433,-0.19861499
0.4325,1.37586067,-0.105111017
0.435,1.31048175,0.0599620807
0.4375,1.08517394,-0.236970806
0.44,0.693588458,0.0134517855
0.4425,-0.117242244,0.74960036
0.445,-0.742308068,0.623824711
0.4475,-1.56463801,0.670118188
0.45,-1.84740157,0.887378708
0.4525,-1.98418067,0.818384806
0.455,-1.45625327,1.79809014
0.4575,-0.777465332,0.680833418
0.46,-0.0140092688,0.270333115
0.4625,0.801271873,-0.606002431
0.465,1.65638705,-1.85308622
0.4675,1.96659265,-1.60144066
0.47,2.09578816,-2.30794048
0.4725,1.58681227,-1.1380889
0.475,0.725312079,-0.461322488
0.4775,-0.153688976,-0.332325351
0.48,-0.593251728,0.163147128
0.4825,-0.983226857,1.71940725
0.485,-1.26371849,1.89605317
0.4875,-1.23955832,2.09035502
0.49,-1.12468143,1.31002973
0.4925,-0.670473401,1.15923067
0.495,-0.579270354,-0.646711516
0.4975,-0.289805393,-0.590609451
0.5,0.0832984923,-0.676350552
0.5025,0.332262254,-1.1044626
0.505,0.673990404,-1.14000281
0.5075,0.784674086,-1.07304562
0.51,0.968092984,-0.533281155
0.5125,1.21576724,-0.897293725
0.515,1.28634167,-0.0889694975
0.5175,1.00686798,0.556004621
0.52,0.530608078,-0.0655384717
0.5225,-0.00704059718,1.10441315
0.525,-0.9218211,0.847424713
0.5275,-1.56200043,1.01544986
0.53,-1.98698905,1.23348622
0.5325,-1.9277769,1.35460663
0.535,-1.41761815,0.880017883
0.5375,-0.966661318,0.350585167
0.54,0.0570295102,-0.3338187
0.5425,1.00257598,-1.36846149
0.545,1.75805475,-1.34219096
0.5475,2.25992836,-2.18394677
0.55,1.99737948,-1.67306823
0.5525,1.35783463,-1.58199684
0.555,0.773120703,-0.911138705
0.5575,-0.0411519201,0.0115745991
0.56,-1.11494166,1.04399236
0.5625,-1.38641456,1.54716693
0.565,-1.56892039,2.63164225
0.5675,-1.48480607,2.7428396
0.57,-1.16974815,1.08879653
0.5725,-0.581533525,0.96448274
0.575,-0.110836971,0.0888274938
0.5775,0.250769646,-0.891116524
0.58,0.571843063,-1.77014439
0.5825,0.715998407,-1.41710341
0.585,0.822705694,-2.09504616
0.5875,0.812131586,-0.992122052
0.59,0.855103383,-0.422889192
0.5925,0.738556433,0.0629377605
0.595,0.612207869,0.209574188
0.5975,0.231690504,0.71600167
0.6,-0.0638907205,0.848156008
0.6025,-0.579070892,1.34317514
0.605,-1.03156023,1.1529633
0.6075,-1.39079673,0.583718866
0.61,-1.50458422,0.997249841
0.6125,-1.50315676,0.940078107
0.615,-0.962659819,-0.318247455
0.6175,-0.053581939,-0.439668759
0.62,0.566283256,-0.574874578
0.6225,1.24370028,-0.90434339
0.625,1.98257398,-1.28950752
0.6275,1.9104384,-1.78798852
0.63,2.00910121,-1.07458444
0.6325,0.833540561,-1.43451288
0.635,0.297826504,-0.29877394
0.6375,-0.7587276,1.09637922
0.64,-1.68479717,0.730782141
0.6425,-2.15047228,1.58560246
0.645,-2.0224855,1.85383702
0.6475,-1.56567362,1.74346785
0.65,-0.893778712,0.864597059
0.6525,0.15428436,0.341415327
0.655,0.856347643,-0.975235701
0.6575,1.3429087,-1.76186071
0.66,1.56076027,-1.8447975
0.6625,1.63403636,-1.91724713
0.665,1.08318193,-1.06994818
0.6675,0.583621768,-0.852173481
0.67,0.165104633,0.36435348
0.6725,-0.292182776,0.997769633
0.675,-0.604391936,1.02646192
0.6775,-0.883591786,1.4917906
0.68,-0.810090198,1.69654323
0.6825,-1.03662468,0.314408121
0.685,-0.9167196,0.784554077
0.6875,-0.776245309,0.27709842
0.69,-0.574805034,-0.0771247901
0.6925,-0.218080405,-0.516311824
0.695,0.291644082,-0.777551084
0.6975,0.653017741,-1.2509201
0.7,1.23086713,-1.10662363
0.7025,1.35869068,-0.117324827
0.705,1.41371878,-0.958319273
0.7075,1.13813568,-0.390736834
0.71,0.63178163,-0.0774613019
0.7125,-0.112503911,0.385403097
0.715,-0.829526958,0.953236417
0.7175,-1.61949945,1.03795244
0.72,-2.00776371,2.0385282
0.7225,-1.69608119,1.40125062
0.725,-1.40585992,0.892253655
0.7275,-0.70732955,0.625225153
0.73,0.348282578,0.088884992
0.7325,1.08088842,-0.596075729
0.735,1.6937207,-1.82821855
0.7375,1.79925096,-2.05826936
0.74,1.62968967,-1.52447102
0.7425,1.0084195,-1.18653795
0.745,0.0966022082,-0.323562544
0.7475,-0.530782602,0.273712274
0.75,-1.2249174,1.16797282
0.7525,-1.39318442,1.96732756
0.755,-1.20906247,1.74888841
0.7575,-0.97240008,1.91858344
0.76,-0.418409515,0.847420465
0.7625,0.0998836184,0.279896283
0.765,0.501240157,-0.213114268
0.7675,0.663374435,-1.83208765
0.77,0.385466642,-1.05282938
0.7725,0.652908082,-1.3285567
0.775,0.184688461,-1.30766259
0.7775,0.0963081059,-0.441345503
0.78,0.0130158741,0.157708895
0.7825,0.127356574,0.224340125
0.785,0.249833509,0.798589707
0.7875,0.206387725,0.331712991
0.79,0.312891926,0.450074045
0.7925,0.139117161,0.102769695
0.795,-0.118733483,-0.176410777
0.7975,-0.485043461,0.312979771
0.8,-0.735449347,0.254766108
0.8025,-0.919675031,0.360016594
0.805,-0.770524769,0.226646987
0.8075,-0.56499393,0.37455878
0.81,-0.0103785741,0.511926224
0.8125,0.404393755,0.00958643646
0.815,0.909198974,-0.893981602
0.8175,1.07006902,-1.1792246
0.82,1.21884857,-0.259589096
0.8225,0.945697241,-0.57216581
0.825,0.463442057,-0.749899908
0.8275,0.07355309,-0.047772017
0.83,-0.53545276,0.635262389
0.8325,-0.842201549,0.974892351
0.835,-1.17921609,1.41004285
0.8375,-0.751133581,1.67609213
0.84,-0.721376811,1.15773655
0.8425,-0.310279446,0.683855877
0.845,-0.0634310426,-0.146552303
0.8475,0.123947943,-0.557895915
0.85,0.418674873,-0.692372458
0.8525,0.374890591,-0.888474642
0.855,0.65864152,-0.301852675
0.8575,0.707992907,-0.76960236
0.86,0.666899653,-0.0760210628
0.8625,0.729518172,-0.356726117
0.865,0.379036774,1.17917245
0.8675,0.0249172899,0.5271114
0.87,-0.138007013,0.117110322
0.8725,-0.660081233,0.936540527
0.875,-1.16367881,1.09684741
0.8775,-1.41717906,0.72619048
0.88,-1.43011668,0.617731216
0.8825,-1.19225993,0.99499107
0.885,-0.536687296,-0.121092902
0.8875,0.262302915,-0.299201488
0.89,1.02104944,-0.864270402
0.8925,1.60824222,-0.949890129
0.895,1.73313594,-1.26692621
0.8975,1.48203689,-1.4398787
0.9,1.24587553,-0.913634855
0.9025,0.294698794,-0.0997520697
0.905,-0.574409316,0.158593414
0.9075,-1.53058849,1.18665834
0.91,-1.91114081,1.3379192
0.9125,-1.71785009,1.66892655
0.915,-1.18009429,1.73137815
0.9175,-0.508760576,1.29064546
0.92,0.081875108,0.438809816
0.9225,0.927780836,-0.823629529
0.925,1.2594744,-1.7366323
0.9275,1.28030977,-2.10231087
0.93,1.26817619,-1.46594569
0.9325,0.485346208,-1.2357691
0.935,0.137443027,-0.00971235259
0.9375,-0.275571751,-0.260939797
0.94,-0.497104088,1.24519017
0.9425,-0.699328221,1.26813907
0.945,-0.267313253,1.07254967
0.9475,-0.274108215,0.985130905
0.95,0.00698552129,0.357960192
0.9525,0.0540366418,0.21164942
0.955,0.0901116109,-0.258734727
0.9575,-0.275112733,-0.682444545
0.96,-0.616963686,-0.33773911
0.9625,-0.781009263,-0.0934883243
0.965,-0.676756133,0.48957918
0.9675,-0.187484581,0.290771646
0.97,0.306303941,0.624729356
0.9725,1.09586438,0.181083675
0.975,1.48652391,-0.0243035932
0.9775,1.39702551,-0.904033807
0.98,1.10715264,-0.940465826
0.9825,0.650582851,-0.923489495
0.985,-0.348728416,-0.266121033
0.9875,-1.12173698,0.460063455
0.99,-1.88222987,1.22146812
0.9925,-2.12979902,1.60031387
0.995,-1.75153357,1.02526396
0.9975,-1.10064508,0.830145163
1,-0.0476791318,0.803740268
1.0025,0.96506565,-0.320089807
1.005,1.84149357,-1.73783376
1.0075,2.0945862,-2.05191143
1.01,1.89469935,-2.02852026
1.0125,1.24233288,-1.37601405
1.015,0.28506455,-0.952035975
1.0175,-0.577044895,0.256840742
1.02,-1.39036373,0.880560599
1.0225,-1.61105664,1.6109748
1.025,-1.37074041,2.20890699
1.0275,-0.823817313,1.68051619
1.03,-0.336506706,1.03336496
1.0325,0.256452688,0.503381618
1.035,0.715985582,-0.86166171
1.0375,0.660770197,-1.53688881
1.04,0.352243187,-1.93448127
1.0425,0.116921437,-1.24179128
1.045,-0.186561821,-0.743770831
1.0475,-0.164249014,-0.504906189
1.05,-0.133170423,0.730169606
1.0525,0.319790094,0.519170218
1.055,0.774780832,0.375247923
1.0575,0.850513633,-0.136834091
1.06,0.728329997,0.255940475
1.0625,0.425914347,-0.0394553579
1.065,-0.518006691,-0.15668312
1.0675,-0.746477247,0.0470469368
1.07,-1.40584834,-0.391708362
1.0725,-1.84205766,0.153523035
1.075,-1.51833197,1.24343694
1.0775,-0.765707935,0.598149042
1.08,0.100579509,0.520220224
1.0825,1.15528078,-0.399717757
1.085,2.01685062,-1.07549883
1.0875,2.30451675,-1.49583183
1.09,1.90181789,-1.91759932
1.0925,1.03545615,-1.61221941
1.095,0.114344618,-1.05591817
1.0975,-0.890693508,0.252413991
1.1,-1.7609457,0.900547012
1.1025,-1.87598797,2.1498992
1.105,-1.67686671,2.23136393
1.1075,-0.841589675,2.09712668
1.11,-0.141660665,1.04085143
1.1125,0.636808463,0.28635202
1.115,1.10924254,-1.21004779
1.1175,1.2421693,-1.10700503
1.12,1.064694,-0.969694737
1.1225,0.514248606,-1.24197884
1.125,0.100931309,-0.807329563
1.1275,-0.362622215,-0.0856991195
1.13,-0.240629329,0.185497443
1.1325,-0.132417416,0.756095858
1.135,0.0426004548,1.02493547
1.1375,0.346019299,1.27510936
1.14,0.408768894,0.0251123526
1.1425,0.0784851071,0.445224384
1.145,-0.344230759,-0.220708693
1.1475,-0.839612677,-0.0873081079
1.15,-1.25304291,-0.369943358
1.1525,-1.20861959,0.133431167
1.155,-0.883600454,0.310410391
1.1575,-0.208436148,0.355604168
1.16,0.744259236,0.331610765
1.1625,1.63122602,-0.168054483
1.165,1.88403074,-0.656252302
1.1675,1.74490015,-0.534769698
1.17,1.2682678,-1.09532794
1.1725,0.192211492,-0.601287863
1.175,-0.64755696,0.315257799
1.1775,-1.23846401,1.05847467
1.18,-1.81332848,1.91453822
1.1825,-1.72811899,1.96841914
1.185,-1.29821657,2.17325234
1.1875,-0.473249368,1.58952384
1.19,0.330662361,0.0573969273
1.1925,0.941212895,-0.332291184
1.195,1.0982754,-1.27214588
1.1975,0.859418002,-1.42023151
1.2,0.747941065,-1.2869866
1.2025,0.448468438,-0.829326879
1.205,0.292322027,-0.264247083
1.2075,-0.120565274,0.540878594
1.21,-0.195645777,1.32340854
1.2125,-0.191479209,0.996248395
1.215,-0.307953395,0.540987431
1.2175,-0.2856514,0.52356311
1.22,-0.454305155,0.36282013
1.2225,-0.78477467,-0.509009743
1.225,-0.746699387,0.0148628777
1.2275,-0.630622933,-0.17744484
1.23,-0.41710619,-0.548284464
1.2325,0.0378859654,0.0587135571
1.235,0.551494984,-0.655575112
1.2375,0.853257996,-0.254659814
1.24,1.11094741,-0.54708549
1.2425,1.02949448,-0.724058396
1.245,0.828055241,-0.903368306
1.2475,0.292053641,-0.455667136
1.25,0.0325192872,0.330287772
1.2525,-0.370424527,0.288537875
1.255,-0.745773166,0.955608655
1.2575,-0.730915018,1.44523363
1.26,-1.0499553,0.914595987
1.2625,-0.8246097,0.657953384
1.265,-0.92110755,0.321402414
1.2675,-0.765991852,0.292179361
1.27,-0.200784677,-0.14846018
1.2725,0.33226545,-0.831487598
1.275,0.724690003,-0.492514554
1.2775,1.36873726,-1.29836239
1.28,1.49140957,-0.368975491
1.2825,1.24229565,-0.464075095
1.285,0.880817047,-0.489742523
1.2875,0.058136663,-0.0274284277
1.29,-0.648606962,0.316848066
1.2925,-1.32995841,0.807616825
1.295,-1.83756263,1.15375764
1.2975,-1.56733462,1.89861996
1.3,-1.12296231,1.34120518
1.3025,-0.125280601,0.929890813
1.305,0.377306327,-0.107725332
1.3075,0.786010585,-1.23116983
1.31,0.913315886,-1.5124386
1.3125,0.71406592,-2.21728184
1.315,0.309110787,-1.52166132
1.3175,-0.0517579502,-1.4384904
1.32,-0.215779738,-0.78181569
1.3225,-0.109364355,0.271777692
1.325,0.273287768,1.58178484
1.3275,0.52613879,0.667562079
1.33,0.583249673,0.617102035
1.3325,0.284096697,0.367944631
1.335,-0.317658963,-0.379144042
1.3375,-1.14407074,-0.563433404
1.34,-1.38672864,-0.250613844
1.3425,-1.55920105,-0.533402115
1.345,-1.23425687,0.471120286
1.3475,-0.52685276,0.433132888
1.35,0.555276574,-0.121275728
1.3525,1.55369372,-0.375761551
1.355,1.90022286,-1.56744235
1.3575,2.0167636,-0.932583021
1.36,1.14490407,-1.24079645
1.3625,0.254391937,-1.41670193
1.365,-0.403136687,-1.02935295
1.3675,-1.09449587,0.896166975
1.37,-1.46640435,1.42024516
1.3725,-1.20880065,1.97567455
1.375,-0.860736323,1.96234708
1.3775,-0.62081347,1.1883291
1.38,-0.0222881962,0.505365375
1.3825,0.0574924331,-0.71053219
1.385,0.270351163,-1.26158106
1.3875,0.470950366,-1.1349947
1.39,0.768587265,-1.42418121
1.3925,0.765027875,-0.249980596
1.395,0.909252948,-0.714128323
1.3975,0.748269114,-0.0115899808
1.4,0.48534169,0.295017858
1.4025,-0.0770209967,-0.0116264806
1.405,-0.507393065,0.286157972
1.4075,-0.542546438,0.902144027
1.41,-0.763282464,0.34938168
1.4125,-0.660469035,0.511342682
1.415,-0.448014963,0.816769346
1.4175,-0.172931843,0.496073784
1.42,-0.0335423437,0.353090454
1.4225,-0.157989828,-0.555171257
1.425,-0.154966763,-0.324132931
1.4275,-0.260976197,-0.537127112
1.43,-0.0340275207,-0.799545056
1.4325,0.562230706,-0.151064122
1.435,0.977466456,-0.521896731
1.4375,1.34197338,-0.173065764
1.44,1.48978588,-0.266030257
1.4425,0.945837735,-0.147278416
1.445,-0.010392824,-0.244343998
1.4475,-1.24571567,-0.323880205
1.45,-2.09883009,0.42201732
1.4525,-2.10183119,0.897762835
1.455,-1.83438771,1.73714524
1.4575,-1.00408023,1.33709082
1.46,0.127899687,1.31690749
1.4625,1.14542383,-0.43945564
1.465,1.44427486,-1.64163657
1.4675,1.52200106,-2.29099629
1.47,1.27248762,-2.6923888
1.4725,0.391480763,-1.56074806
1.475,-0.06285823,-0.999554545
1.4775,-0.237268139,0.0753884175
1.48,-0.459082914,1.15898087
1.4825,-0.201288354,1.48302938
1.485,-0.221332338,1.97712519
1.4875,-0.30337348,1.20093522
1.49,-0.763139667,0.441312577
1.4925,-0.728125112,0.164028839
1.495,-0.741326322,-0.188045936
1.4975,-0.444025305,-0.283220705
1.5,-0.145764672,-0.510473449
1.5025,0.37282303,-0.440471056
1.505,0.667978966,0.125958544
1.5075,0.758058168,-0.610926319
1.51,0.645983658,-0.640745419
1.5125,0.490509529,-1.16606877
1.515,0.342375824,-0.843931415
1.5175,0.428100858,-0.524124683
1.52,0.354224137,0.315392173
1.5225,0.360176386,0.769064355
1.525,0.0619828115,0.987015282
1.5275,-0.502722522,-0.180881819
1.53,-1.30218189,0.296911343
1.5325,-1.55318178,0.595867116
1.535,-1.60525479,0.165457652
1.5375,-1.22710758,0.443432851
1.54,0.18254847,0.431867147
1.5425,1.15578216,0.663233153
1.545,1.8203736,-0.336436399
1.5475,2.1206648,-1.7633591
1.55,1.84739873,-1.40317025
1.5525,0.725233773,-1.51400128
1.555,-0.267787072,-1.44695628
1.5575,-1.01870489,-0.187424472
1.56,-1.25726862,1.51348935
1.5625,-0.997517301,2.4435484
1.565,-0.865392361,1.90882641
1.5675,-0.66853593,2.0858596
1.57,-0.354821352,0.806615952
1.5725,-0.26058976,-0.229031642
1.575,-0.0947848802,-0.976964387
1.5775,-0.231482409,-1.53248158
1.58,0.387268696,-1.00309566
1.5825,0.717050266,-0.901960118
1.585,1.020408,-0.289685143
1.5875,0.868333366,-0.174772388
1.59,0.334365431,-0.492816699
1.5925,0.124896799,0.321656669
1.595,-0.128575396,-0.0398953824
1.5975,-0.200979866,0.525105291
1.6,-0.311854122,0.785627058
1.6025,-0.187620174,1.06104097
1.605,-0.0463894652,1.62786436
1.6075,-0.431757003,0.292087141
1.61,-0.853716447,0.0094695355
1.6125,-1.18543398,-0.0588815398
1.615,-1.1567868,-0.902567425
1.6175,-0.770766828,-0.37520411
1.62,0.237487023,-1.06674245
1.6225,0.993518194,0.212914413
1.625,1.83524055,-0.86248278
1.6275,2.10745637,-0.516030736
1.63,1.44279896,-1.25693455
1.6325,0.513545597,-0.815302017
1.635,-0.651347483,-0.177322198
1.6375,-1.19371881,0.470085932
1.64,-1.50694846,1.34414178
1.6425,-1.24365177,1.25884704
1.645,-1.01793667,1.63875265
1.6475,-0.43905974,1.72432334
1.65,-0.287738943,0.810479887
1.6525,-0.12653636,-0.870883968
1.655,0.136567924,-0.915422871
1.6575,0.768836625,-1.46863131
1.66,1.02107739,-1.84639183
1.6625,1.34232101,-0.60753499
1.665,1.0744206,-0.441535733
1.6675,0.606081292,-0.491850238
1.67,-0.191050243,-0.224803492
1.6725,-0.67513777,-0.00506239276
1.675,-0.928415672,0.699641452
1.6775,-0.778789294,0.97952926
1.68,-0.203980726,1.5054241
1.6825,0.0911494112,0.654601005
1.685,0.113049787,0.56601683
1.6875,-0.182103627,-0.719450246
1.69,-0.633737241,-0.569372494
1.6925,-0.890561985,-1.24329893
1.695,-0.714752857,-0.589921632
1.6975,0.0592660921,-0.211777386
1.7,0.862486328,-0.330379575
1.7025,1.41660508,1.0052134
1.705,1.64064123,-0.651919761
1.7075,1.10730832,-0.630068916
1.71,0.473964422,-0.261755809
1.7125,-0.20863293,-0.870169589
1.715,-0.639212253,0.150738062
1.7175,-0.919661963,0.661150471
1.72,-0.947333681,1.52336198
1.7225,-0.878037742,1.76709086
1.725,-1.03546986,1.77798687
1.7275,-0.950129158,-0.234353079
1.73,-0.554805741,-0.336218865
1.7325,0.0387604462,-0.687691441
1.735,1.15809228,-1.24036442
1.7375,1.69172112,-1.13777402
1.74,1.93823402,-0.907374695
1.7425,1.3675605,-1.53277562
1.745,0.580908905,-1.05555891
1.7475,-0.45351772,-0.245539555
1.75,-1.15420777,0.511854198
1.7525,-1.24448512,1.19482559
1.755,-0.935507912,2.0417569
1.7575,-0.150934672,1.45504693
1.76,-0.0948060548,1.54469823
1.7625,-0.0198741613,0.228814041
1.765,-0.434926203,-0.313531494
1.7675,-0.468457847,-1.10949818
1.77,-0.251285497,-1.15405746
1.7725,0.149697109,-0.852603367
1.775,0.643836134,-0.446227722
1.7775,0.887497442,-0.303597353
1.78,0.976493542,-0.177568051
1.7825,0.703207704,-0.203802759
1.785,0.170695167,-0.579553817
1.7875,0.057414041,-0.289665678
1.79,0.195895847,-0.344749536
1.7925,0.0736155602,0.546918439
1.795,-0.0453672226,0.34442754
1.7975,-0.441360093,1.22365521
1.8,-1.15305189,0.155820457
1.8025,-1.64257039,-0.412231223
1.805,-1.42745049,0.187445124
1.8075,-0.814675925,0.11797933
1.81,0.308005034,0.219597261
1.8125,1.38664491,-0.239386603
1.815,1.85495936,-0.27291938
1.8175,1.99897819,-1.27464925
1.82,1.18829099,-1.73509195
1.8225,0.310881382,-1.47515848
1.825,-0.208987875,-0.988543333
1.8275,-0.546197192,0.476320171
1.83,-0.565205095,1.35022433
1.8325,-0.804829049,2.14293291
1.835,-1.09752561,1.54127497
1.8375,-1.16741465,1.39051402
1.84,-1.27354902,0.341946314
1.8425,-0.54029784,-0.384252363
1.845,0.344768037,-0.307738134
1.8475,1.08375497,-0.54642734
1.85,1.24115082,-0.859684893
1.8525,1.00676206,-1.06825774
1.855,0.3690661,-1.15397648
1.8575,0.0643305228,-1.50906733
1.86,-0.15894632,-0.472183768
1.8625,0.16545753,0.18136378
1.865,0.589670851,0.980675942
1.8675,0.535466167,1.31466722
1.87,0.185650232,0.482094826
1.8725,-0.419805115,0.327551961
1.875,-1.09036441,-0.176691692
1.8775,-1.33416401,-0.33041564
1.88,-0.930820119,0.235968699
1.8825,-0.618294172,0.434769716
1.885,-0.00210797641,0.462647597
1.8875,0.169580833,0.0719985396
1.89,0.373580262,-0.76440362
1.8925,0.655986579,-0.288030084
1.895,0.917901555,-1.16980421
1.8975,1.36019246,-1.32148579
1.9,1.54220369,-0.859302794
1.9025,1.21140864,-0.174448216
1.905,0.242990902,0.129483858
1.9075,-1.22822962,0.404221739
1.91,-1.92158976,0.461788532
1.9125,-2.04673624,0.687893246
1.915,-1.74910433,1.56860377
1.9175,-0.435683044,1.16284997
1.92,0.327600222,0.855436565
1.9225,0.741903504,0.0823058042
1.925,0.681153772,-1.55431434
1.9275,0.778919445,-2.1909109
1.93,0.69396442,-2.0602522
1.9325,1.00653857,-1.63195825
1.935,1.11594935,-0.719982882
1.9375,0.586478886,-0.252247635
1.94,-0.140581083,0.995543722
1.9425,-0.829077081,0.600302305
1.945,-1.05966803,1.6347901
1.9475,-0.775406145,0.95484875
1.95,-0.249009286,0.910693213
1.9525,0.103619555,0.851256958
1.955,0.239805928,0.647574693
1.9575,-0.167216772,0.392534641
1.96,-0.588259983,-0.235610845
1.9625,-0.749798809,-1.03300712
1.965,-0.413817507,-0.83041391
1.9675,0.648582247,0.0733962825
1.97,1.09779713,0.224219507
1.9725,1.4026533,-0.150952244
1.975,1.06751045,-0.137571418
1.9775,0.706935113,-0.894257395
1.98,0.0814502478,-0.874356514
1.9825,0.130567073,-0.0583765028
1.985,-0.113221681,0.855669252
1.9875,-0.528361635,0.777933274
1.99,-1.06311704,0.931302212
1.9925,-1.92983386,1.08265559
1.995,-1.66739971,0.738507218
1.9975,-1.15077744,-0.482890332
2,-0.0659883404,0.216538896
2.0025,1.18295964,0.142379392
2.005,1.80149621,-0.644732095
2.0075,1.71159422,-0.956473555
2.01,1.09065975,-1.74570423
2.0125,0.512824467,-1.66228815
2.015,0.16596495,-0.845369751
2.0175,0.0109790901,-0.263048302
2.02,-0.187327961,1.35693241
2.0225,-0.598888119,1.25950343
2.025,-1.14320701,1.99226267
2.0275,-1.28985545,1.07184409
2.03,-1.19572204,0.489936011
2.0325,-0.37857074,0.788411158
2.035,0.512875936,0.252785718
2.0375,0.841254291,-0.208302491
2.04,0.734759228,-0.159900867
2.0425,0.0282975515,-1.72464428
2.045,-0.09535048,-1.09485363
2.0475,0.0262956378,-1.25870577
2.05,0.641861316,0.0506584306
2.0525,0.942819377,0.908060841
2.055,0.856147204,1.39220997
2.0575,0.539134917,1.02804564
2.06,-0.0863482811,0.0324590522
2.0625,-0.668184131,-0.10145618
2.065,-0.714045424,0.164577249
2.0675,-0.557753915,0.1579655
2.07,-0.72751659,1.13038372
2.0725,-1.02610961,0.404650757
2.075,-1.158319,0.643414715
2.0775,-0.814980898,-0.1530476
2.08,-0.134691972,-0.756722712
2.0825,1.10777227,-0.970070117
2.085,2.11031154,-0.437788017
2.0875,1.94581557,-0.378437767
2.09,1.2825118,-0.456337067
2.0925,0.494690288,-0.967659214
2.095,-0.41086653,-1.09914241
2.0975,-0.665236915,0.310203348
2.1,-0.840730733,1.1073374
2.1025,-0.969353462,2.25864751
2.105,-1.14970049,1.62669713
2.1075,-1.28096269,1.69277793
2.11,-0.966099913,0.618459631
2.1125,-0.187636771,-0.515014257
2.115,0.667793919,-0.960469186
2.1175,1.38626485,-1.04542394
2.12,1.33182291,-1.06569652
2.1225,0.629975434,-1.10509393
2.125,-0.0295610555,-1.56661975
2.1275,-0.175636593,-1.18415895
2.13,0.0334461231,0.209720828
2.1325,0.405758537,1.02521554
2.135,0.401829432,1.78016169
2.1375,0.0318888082,2.1386777
2.14,-0.61701001,-0.0377825053
2.1425,-0.889418108,-0.119752326
2.145,-0.629573675,0.279818304
2.1475,-0.403689218,0.187305376
2.15,-0.178178005,0.197765416
2.1525,-0.468159189,-0.131408077
2.155,-0.838400018,0.0547094985
2.1575,-0.501871281,-0.160836231
2.16,0.347201924,-0.768458857
2.1625,1.26041941,-0.594375871
2.165,1.80483165,-0.0584433646
2.1675,1.63058666,-0.265238599
2.17,0.920080616,-0.520031984
2.1725,0.0571891723,-0.933911985
2.175,-0.583336141,-0.587834467
2.1775,-0.838542743,0.341716034
2.18,-0.977800568,0.683295445
2.1825,-1.23149165,2.06673934
2.185,-1.41671299,1.61372472
2.1875,-1.56899566,0.990176753
2.19,-0.745354739,-0.121453752
2.1925,0.577191247,-1.16769253
2.195,1.36164541,-1.21190497
2.1975,1.97206982,-0.94385079
2.2,1.58129249,-0.859142976
2.2025,0.423273987,-1.08133234
2.205,-0.00334979353,-2.20275424
2.2075,-0.12282864,-0.488526602
2.21,0.0864075327,0.530048213
2.2125,-0.125388921,1.22979524
2.215,-0.528045139,1.89643699
2.2175,-1.18159691,1.37371324
2.22,-1.02298101,0.63262822
2.2225,-0.573857414,-0.121251335
2.225,0.0342810933,-0.431169758
2.2275,0.284062809,-0.315485558
2.23,-0.00596584045,0.211796324
2.2325,-0.380339887,-0.323876348
2.235,-0.516141984,-1.10367317
2.2375,0.0839164612,-1.03591534
2.24,0.947674747,-0.0359225882
2.2425,1.43331116,-0.0387643131
2.245,1.26130758,0.184507375
2.2475,0.767986615,-0.109135478
2.25,0.146829475,-0.270456956
2.2525,-0.158813456,-0.884233011
2.255,-0.376561676,-0.143632808
2.2575,-0.378388402,0.762164841
2.26,-1.08742378,0.983154362
2.2625,-1.74429017,1.07642277
2.265,-1.68995344,0.39017143
2.2675,-0.921507387,0.179380225
2.27,0.176775298,0.223148967
2.2725,1.5428409,-0.358975043
2.275,1.61908105,-0.477558549
2.2775,1.20267194,-0.566096906
2.28,1.18286138,-1.68791034
2.2825,0.682601043,-2.00507252
2.285,0.704581123,-0.114804802
2.2875,0.397545795,0.0525512174
2.29,-0.605620359,1.47145478
2.2925,-1.46786446,0.967807782
2.295,-1.75943036,1.28561316
2.2975,-1.13182781,1.54298361
2.3,-0.250631643,0.17808381
2.3025,0.311279763,0.477300589
2.305,0.474498519,0.366534185
2.3075,0.236544299,-0.616006172
2.31,-0.0484928672,-1.61253577
2.3125,0.326719779,-0.922993855
2.315,0.630363893,-1.03266155
2.3175,0.846870311,-0.636745666
2.32,0.585847327,0.290945366
2.3225,0.0998142367,0.488931802
2.325,-0.067196555,0.408529
2.3275,0.0630707701,0.280028246
2.33,0.565314689,0.650324701
2.3325,0.390370308,0.311724318
2.335,-0.456145596,0.0435426961
2.3375,-1.44747326,0.605833958
2.34,-1.66621588,-0.069313896
2.3425,-1.19287401,0.327095015
2.345,-0.505945739,0.07319137
2.3475,0.168014898,0.997086912
2.35,0.541290969,0.511552642
2.3525,0.585801002,-0.15535067
2.355,0.979679426,-1.80603278
2.3575,1.44292576,-1.34872134
2.36,1.92575077,-0.717148923
2.3625,1.25268159,-0.555911607
2.365,0.133570459,0.242507848
2.3675,-1.11880914,0.0499178594
2.37,-1.50056834,0.498400818
2.3725,-1.42640341,0.863035544
2.375,-0.992891895,1.09171722
2.3775,-0.437640671,1.75740857
2.38,-0.431997208,1.67070651
2.3825,-0.284492263,-0.191324205
2.385,0.327905679,-1.03261216
2.3875,1.02953402,-1.62211391
2.39,1.46879338,-1.14446023
2.3925,1.2758681,-1.31792483
2.395,0.398901359,-0.770861587
2.3975,-0.293176288,0.141987252
2.4,-0.341265166,-0.17079565
2.4025,0.228686182,0.900998732
2.405,0.285722233,0.97576073
2.4075,0.0317623942,1.18600557
2.41,-0.698267131,1.61623665
2.4125,-1.01972267,0.608413044
2.415,-0.801881263,-0.0491750252
2.4175,-0.131389091,-0.00688408583
2.42,-0.212159311,0.161752635
2.4225,-0.502144094,0.459782574
2.425,-0.854537528,0.0254002094
2.4275,-0.292979489,-0.393308829
2.43,0.618062688,-0.526602064
2.4325,1.44406119,-0.831943834
2.435,1.63410945,-0.122046537
2.4375,1.24354584,-0.0858696296
2.44,0.422434842,-0.680528389
2.4425,0.00803205177,-0.687170779
2.445,-0.127834096,0.396865846
2.4475,-0.455831521,0.536213775
2.45,-1.27047627,1.94328461
2.4525,-1.89562059,1.27175869
2.455,-2.01542578,1.49444626
2.4575,-1.04221531,0.507568959
2.46,0.284298433,-0.168929378
2.4625,1.20649829,-0.30400419
2.465,1.13278051,-0.528993831
2.4675,0.989146031,-1.54969974
2.47,0.969899905,-2.48771469
2.4725,1.26815928,-1.96714658
2.475,1.09611551,-1.07955298
2.4775,0.0887504709,0.66870491
2.48,-0.604013209,1.9690054
2.4825,-1.24451753,0.764361311
2.485,-1.27055128,0.579323788
2.4875,-0.385867502,0.39725973
2.49,-0.0388352702,0.633812692
2.4925,-0.232805265,1.14508433
2.495,-0.717509298,0.0423496536
2.4975,-0.432334153,-0.454033887
""",
"""Time,Input,Output
0,0.116096785,-0.18414782
0.0025,1.20541483,-1.22602478
0.005,1.88490187,-0.249941764
0.0075,1.18162846,-0.241366796
0.01,0.302689417,0.134633082
0.0125,-0.604748956,0.954805563
0.015,-1.17565929,1.2178619
0.0175,-0.390553039,0.522494128
0.02,0.497125609,-0.967445102
0.0225,1.53939624,-1.69073703
0.025,1.96050845,-2.30728883
0.0275,1.52384628,0.00359817968
0.03,0.370470602,1.00534729
0.0325,-0.708988767,2.10584488
0.035,-0.645015154,1.3481909
0.0375,-0.709074001,0.189855814
0.04,0.0392372153,-0.547429046
0.0425,1.0131084,-1.82353073
0.045,0.813632557,0.22586766
0.0475,0.524197542,0.503103323
0.05,-0.712399204,1.09152228
0.0525,-1.15343968,2.25196395
0.055,-1.56960662,1.41652311
0.0575,-1.00707188,0.462238258
0.06,-0.173640888,0.0551381617
0.0625,-0.208162132,-0.127280969
0.065,0.185038748,-0.635889341
0.0675,0.0140490928,0.298888934
0.07,-0.273154602,0.972427028
0.0725,-0.568274986,0.895590434
0.075,-0.737782246,0.276739889
0.0775,-0.406670293,-0.847614663
0.08,0.0126326936,-0.981772599
0.0825,0.411442624,-1.50121688
0.085,0.904412624,-0.609354249
0.0875,0.947485286,0.0499200143
0.09,0.959921312,-0.156355607
0.0925,0.946408978,0.189943649
0.095,0.784618151,0.00892379977
0.0975,0.16136077,-0.171780242
0.1,-0.315893794,-0.90649361
0.1025,-0.291232811,-0.250007341
0.105,0.0281641898,-1.15025374
0.1075,0.442066001,-0.375586317
0.11,0.900402075,0.725683158
0.1125,0.880013064,1.06302224
0.115,0.313599341,0.72323627
0.1175,-0.226142485,1.03547278
0.12,-1.18931614,0.983175851
0.1225,-1.47211656,0.728881474
0.125,-1.24473289,0.638633665
0.1275,-0.244174414,-0.388905732
0.13,0.818104717,-0.758543758
0.1325,0.581949398,0.208025643
0.135,0.0261661503,0.658127819
0.1375,-0.531670115,0.650397114
0.14,-1.33636955,1.27793793
0.1425,-1.74828648,0.207619344
0.145,-0.730779861,-0.506985358
0.1475,0.237964867,-0.717327113
0.15,1.68540178,-1.12192328
0.1525,1.68738039,-0.628539898
0.155,1.54968953,-0.226737915
0.1575,-0.0801912127,0.417091826
0.16,-0.69030348,0.951253254
0.1625,-1.38771171,-0.270642522
0.165,-0.282080154,-0.388778725
0.1675,0.798003532,-1.15545973
0.17,1.54800055,-1.0143195
0.1725,1.93274829,-1.02113859
0.175,1.05210025,0.288474262
0.1775,-0.414079455,1.87826657
0.18,-1.42593975,1.42283777
0.1825,-1.82081921,1.50416734
0.185,-1.03028347,0.415704686
0.1875,0.152602035,-0.844467408
0.19,0.581309177,-1.26181697
0.1925,0.780416971,-0.294154487
0.195,0.255688604,0.414740948
0.1975,-0.690148195,1.59422528
0.2,-1.5661468,1.56745168
0.2025,-1.39641981,1.04251273
0.205,-0.878756542,-0.581268758
0.2075,0.181266771,-1.76771503
0.21,1.30889162,-1.91132168
0.2125,1.44224167,-0.951488412
0.215,0.849116611,0.103936381
0.2175,0.226617953,0.896327814
0.22,-0.131452497,0.939141596
0.2225,-0.134115728,0.550195367
0.225,0.0194477593,-1.23298782
0.2275,0.655900978,-2.242485
0.23,1.00043781,-1.6514386
0.2325,0.857288291,-0.197501208
0.235,0.289045678,0.205572332
0.2375,-0.185805807,1.38675629
0.24,-0.5667062,1.88765777
0.2425,-0.732674481,0.741252051
0.245,-1.04783555,0.688678618
0.2475,-0.543737047,0.36743186
0.25,-0.404957865,0.0923623213
0.2525,-0.428161294,0.340916436
0.255,-0.0624103114,0.295332167
0.2575,0.173607817,0.901681548
0.26,-0.0298476044,1.06043343
0.2625,0.0268539774,0.0554609896
0.265,-0.46290014,0.00630746184
0.2675,-0.250836878,-0.585724492
0.27,-0.157645061,-0.367287728
0.2725,0.180759156,-1.15777556
0.275,1.24414723,-1.18940339
0.2775,1.41089881,-0.630438471
0.28,1.35513779,-0.406871995
0.2825,0.619986597,0.831604554
0.285,0.135496066,-0.0407323679
0.2875,-1.0946204,0.371053525
0.29,-0.695494489,-0.0812295866
0.2925,-0.748521313,-0.0932933723
0.295,0.489629726,-0.396508428
0.2975,0.53017794,-0.84960902
0.3,0.521421422,-0.0513153574
0.3025,-0.244787626,1.24079312
0.305,-1.30619692,1.97671178
0.3075,-1.99024122,0.89457866
0.31,-1.70765429,0.37881506
0.3125,-0.615018985,-0.0122850084
0.315,0.45773188,-1.20589277
0.3175,1.62018916,-0.0224117803
0.32,1.65499225,-1.07490058
0.3225,0.849327734,0.438214849
0.325,-0.238974483,0.314845711
0.3275,-1.25567404,0.720172816
0.33,-0.536743657,0.0459574644
0.3325,0.111538323,-0.911501696
0.335,1.37082406,-2.12643311
0.3375,1.72448792,-1.30605295
0.34,1.49209481,-0.354593249
0.3425,0.0603050123,0.191263462
0.345,-1.14801158,1.55726562
0.3475,-2.18348314,1.3756092
0.35,-1.68038865,0.189732845
0.3525,-0.741195526,-0.104000883
0.355,0.143909361,-1.0506314
0.3575,0.776742837,-0.718958972
0.36,0.808700715,0.586877805
0.3625,0.198956657,1.5672186
0.365,-0.918865812,1.72024758
0.3675,-1.16881261,0.955982251
0.37,-0.521964123,-0.27328477
0.3725,0.283293379,-0.929733105
0.375,1.19353248,-2.14984714
0.3775,1.3050103,-1.93686119
0.38,1.5447391,-0.747206355
0.3825,0.627891661,0.552986487
0.385,-0.350763364,0.656652591
0.3875,-0.519696665,0.783364944
0.39,-0.810584576,-0.445723512
0.3925,-0.235400913,-0.445658927
0.395,0.0434755257,-0.491460892
0.3975,-0.162699755,-0.205456783
0.4,0.0484846776,0.289376499
0.4025,-0.174479236,1.5399728
0.405,-0.77068469,0.881167569
0.4075,-0.891781629,2.01434848
0.41,-0.691316085,0.445032981
0.4125,-0.415024732,-0.223027173
0.415,-0.0843158794,-1.07053544
0.4175,0.537213997,-0.87468787
0.42,0.844538312,-0.0669892233
0.4225,0.872533096,0.0796597467
0.425,0.562127329,-0.456239263
0.4275,0.919234058,-0.0667392052
0.43,-0.0541948305,0.187437618
0.4325,-0.333921601,-1.06044984
0.435,-0.417431455,-0.84719567
0.4375,-0.835818421,-0.242374054
0.44,-0.442457607,-0.27760126
0.4425,0.00451270618,-0.381636119
0.445,0.173400954,0.23350944
0.4475,0.217841701,1.13472819
0.45,-0.286641568,1.02741418
0.4525,-0.985819543,0.779117038
0.455,-1.11378371,1.37476229
0.4575,-0.670684664,-0.135761239
0.46,-0.115728834,-0.605799718
0.4625,1.09939256,0.378744473
0.465,1.94681712,-1.28084159
0.4675,1.7874526,-0.374945956
0.47,0.533848391,-0.165375614
0.4725,-0.573563076,0.219909629
0.475,-1.24899253,0.503235512
0.4775,-0.916278761,0.279644039
0.48,0.18606335,-1.51472083
0.4825,0.996705323,-1.06754487
0.485,1.17724407,-0.867275602
0.4875,0.517320637,-0.454510659
0.49,-0.468254037,1.12807722
0.4925,-1.31048355,1.52967762
0.495,-2.06955444,2.04494887
0.4975,-1.36984325,0.772865892
0.5,-0.219932668,-0.194559015
0.5025,1.10236219,-1.20813499
0.505,1.98541812,-0.979541637
0.5075,1.73356601,-0.0367878168
0.51,0.809690045,1.18091176
0.5125,-0.82598247,1.51985897
0.515,-0.930648435,0.689425049
0.5175,-1.13769579,-0.164321169
0.52,0.284005215,-1.07380813
0.5225,1.10454019,-2.32172865
0.525,0.801296746,-1.25933132
0.5275,0.453497995,-0.573967356
0.53,-0.814016137,1.05598557
0.5325,-1.48482161,1.5264194
0.535,-1.85773739,1.94746194
0.5375,-0.929677567,0.854531473
0.54,0.0377890713,-1.16096442
0.5425,0.993264081,-1.40622791
0.545,1.39319211,-1.2998272
0.5475,1.29173094,0.528405826
0.55,0.624092367,0.862634157
0.5525,-0.0225326851,0.0221090994
0.555,-0.428439976,0.841806996
0.5575,-0.206373449,-0.432174764
0.56,-0.3517933,-1.70530233
0.5625,0.205360179,-2.40631883
0.565,0.0609798838,-0.583153629
0.5675,0.0502148279,0.150764782
0.57,-0.572556771,0.976727117
0.5725,-0.699035333,1.35663642
0.575,-0.475416643,1.20867344
0.5775,-0.471083675,0.0525440092
0.58,-0.484010026,-0.279032893
0.5825,-0.00294902041,-0.475412431
0.585,0.505329063,0.143797497
0.5875,1.02692204,-0.438714148
0.59,1.29890598,0.244712759
0.5925,0.752027486,0.186068108
0.595,0.296137357,0.00494875637
0.5975,-0.229647154,-0.950738606
0.6,-0.921625428,-0.635961984
0.6025,-1.03569266,-0.0583969929
0.605,-0.883060934,-0.277601794
0.6075,-0.212383869,-0.361775668
0.61,0.191450062,-0.10592144
0.6125,0.696143142,0.488953365
0.615,-0.0482075105,1.08545525
0.6175,-0.398621722,1.74243015
0.62,-0.679898333,1.01178091
0.6225,-0.439817418,0.411361471
0.625,-0.0389281948,-0.589267622
0.6275,1.00465941,-0.789601457
0.63,1.67127858,-0.672804896
0.6325,1.60341856,-1.35747858
0.635,0.748437579,-0.00181113794
0.6375,-0.640428338,0.131008256
0.64,-1.41013728,0.870872704
0.6425,-1.4570374,0.225887684
0.645,-1.32188472,-1.01424579
0.6475,-0.333758248,-0.456717087
0.65,1.18100106,-0.273836208
0.6525,1.21491138,-0.00829746086
0.655,0.322614198,0.876269401
0.6575,0.045337197,2.05321618
0.66,-1.06891895,1.87062752
0.6625,-0.985391309,0.905075724
0.665,-0.483941851,-0.611493121
0.6675,0.712673919,-1.73471211
0.67,1.42342752,-1.7276538
0.6725,1.37642534,-1.86168029
0.675,0.590963325,-0.610596434
0.6775,-1.01054564,1.03871209
0.68,-1.80609181,1.48994888
0.6825,-2.3481957,-0.0175334789
0.685,-1.14789066,0.589149482
0.6875,0.370775323,-1.07323174
0.69,0.87033281,-0.886858882
0.6925,1.71908931,-0.244827981
0.695,1.14994605,0.889354683
0.6975,0.137950469,1.30768552
0.7,-0.968122735,1.44737131
0.7025,-0.539808025,0.209384786
0.705,-0.415908101,-0.98166628
0.7075,0.196833977,-1.47519777
0.71,0.856947054,-2.67494698
0.7125,0.512469412,-1.14208406
0.715,-0.322119345,0.719191631
0.7175,-0.82519211,0.779835129
0.72,-1.31283713,1.51292132
0.7225,-1.15987351,1.03541523
0.725,-0.529945594,0.462149137
0.7275,0.49748269,-0.94499168
0.73,1.00660531,0.326027357
0.7325,1.06494758,-0.197411453
0.735,1.27924871,0.132120908
0.7375,0.705883478,0.907625784
0.74,-0.336315263,0.757296809
0.7425,-0.175944517,-0.0858107302
0.745,-0.588007624,-0.429754799
0.7475,-0.86988703,-1.17776913
0.75,-0.391324104,-1.06797619
0.7525,-0.387108301,-0.685709985
0.755,-0.344782919,0.134712635
0.7575,0.270452565,1.40201954
0.76,0.430020987,0.891980233
0.7625,0.459224747,1.13956833
0.765,0.0820064856,0.567517518
0.7675,-0.185526708,-0.110439786
0.77,-0.110080178,-0.239804906
0.7725,0.036496053,-0.319036411
0.775,0.216445124,-0.856368025
0.7775,0.616367593,-0.550969222
0.78,0.480536123,-0.333827381
0.7825,-0.524943281,-0.287667681
0.785,-1.07204125,0.109671579
0.7875,-1.72519321,0.109213709
0.79,-1.07982601,0.060263498
0.7925,-0.0477322483,0.181212835
0.795,0.915205289,-0.450571075
0.7975,1.7573423,-0.0339178797
0.8,1.87806225,0.180219044
0.8025,0.935611929,0.106601245
0.805,-0.42019708,0.602431823
0.8075,-1.37096708,0.605691966
0.81,-1.66193105,-1.1277856
0.8125,-0.642667271,-1.00679189
0.815,0.0389839758,-1.62044839
0.8175,0.767809078,-1.13382906
0.82,1.32113604,-0.284632953
0.8225,0.247911896,0.973149961
0.825,-0.325838789,2.13088199
0.8275,-0.727071687,2.22467443
0.83,-0.964652143,1.04065067
0.8325,0.133659761,-0.333683294
0.835,1.02779475,-1.10094537
0.8375,1.63609609,-1.6948387
0.84,1.38501215,-0.599890684
0.8425,-0.111797237,0.0815950629
0.845,-1.36694012,0.548074595
0.8475,-2.26803737,0.722690399
0.85,-1.62020068,0.349363657
0.8525,-0.522882585,-0.127952945
0.855,1.03826569,-0.449581469
0.8575,1.84941297,-1.40146894
0.86,1.88571415,-0.309476885
0.8625,1.08071994,1.10866516
0.865,-0.0532034014,1.83598421
0.8675,-0.731949147,1.63073996
0.87,-0.986811324,-0.0876639097
0.8725,-0.602450345,-0.997640211
0.875,0.276254242,-1.58925098
0.8775,0.652657264,-1.12158108
0.88,0.357844487,0.310809368
0.8825,-0.0443004491,1.2346421
0.885,-0.396125229,2.40492803
0.8875,-0.89678123,1.97359221
0.89,-0.402592626,0.679010713
0.8925,0.225051307,-0.262023311
0.895,0.540790992,-1.08149454
0.8975,1.00578783,-1.39741263
0.9,0.500820486,-0.333877518
0.9025,0.239110078,0.157898243
0.905,-0.333797051,0.239090758
0.9075,-0.70066495,-0.153537107
0.91,-0.932445311,0.199299042
0.9125,-0.451737956,-0.0272545145
0.915,0.251988819,-0.525252342
0.9175,0.547895655,-0.471536225
0.92,1.07843213,0.121168297
0.9225,0.898006019,0.534958391
0.925,0.800823231,0.673964371
0.9275,0.0939698512,0.522979546
0.93,-0.410407557,0.148133024
0.9325,-0.785386071,-0.179271909
0.935,-1.05413724,-0.868889982
0.9375,-0.945211477,-0.578103212
0.94,-0.551444927,-0.486638185
0.9425,0.657538171,0.305748524
0.945,1.18868393,0.380703736
0.9475,0.848914635,1.64421951
0.95,0.65695299,1.07650167
0.9525,0.0666764878,0.750729407
0.955,-0.91630336,0.257833337
0.9575,-0.852351852,0.341794409
0.96,-0.523279631,-0.34725373
0.9625,0.157526355,-1.25915342
0.965,0.821568805,-1.0579258
0.9675,0.584836529,-0.370495839
0.97,0.133159508,0.757712523
0.9725,-0.986894027,1.06097244
0.975,-1.01263941,1.31276898
0.9775,-0.334745827,0.69956795
0.98,0.499978639,0.107931568
0.9825,1.34526429,-0.925814583
0.985,1.76615051,-0.809122326
0.9875,0.606964284,-1.18229595
0.99,-0.345232558,0.484969608
0.9925,-1.77267427,0.984103934
0.995,-1.86210842,0.916323532
0.9975,-1.63914375,0.572909006
1,-0.0511758656,-1.15754368
1.0025,1.70706476,-1.20895338
1.005,2.1125483,-0.0926792675
1.0075,1.45553148,0.197327107
1.01,0.540186966,1.61356615
1.0125,-0.861611072,1.29825102
1.015,-1.6277839,0.68186832
1.0175,-1.82513042,-0.310486955
1.02,-0.458589702,-1.61699609
1.0225,0.63758805,-1.59568142
1.025,1.16258351,-1.93983593
1.0275,1.16506936,-0.341892389
1.03,-0.0450993044,1.96200606
1.0325,-0.721557193,1.67123914
1.035,-0.582393473,1.20081772
1.0375,-0.456718997,0.507527252
1.04,0.144484975,-0.887831523
1.0425,0.668733753,-1.84664698
1.045,0.63358123,-1.33683025
1.0475,0.0767827992,-0.12135325
1.05,-0.5618136,0.231474844
1.0525,-0.968086936,1.08677545
1.055,-0.7926807,1.45624794
1.0575,-0.440994385,-0.288614673
1.06,0.578637752,-0.991203981
1.0625,1.19267687,-0.516540398
1.065,1.05950275,-0.30545505
1.0675,0.639338067,-0.217462486
1.07,0.0189247112,0.817056789
1.0725,-0.697940287,0.084974147
1.075,-0.772091719,0.156742279
1.0775,-0.73721061,-0.682142683
1.08,-0.289129648,-1.02068478
1.0825,0.0696130326,-1.16216495
1.085,0.805564066,-0.991227931
1.0875,0.983933274,0.995938251
1.09,0.952618851,1.24416017
1.0925,0.245297407,1.56464
1.095,-0.122215341,0.608272668
1.0975,-0.85678967,-0.0764413722
1.1,-1.53248359,-0.831509569
1.1025,-0.831404784,-0.928701147
1.105,-0.254952193,-0.932989375
1.1075,0.623728185,0.300017297
1.11,1.10838323,0.304231903
1.1125,1.26936139,0.263517314
1.115,1.21987222,0.913025512
1.1175,-0.291082488,0.911112568
1.12,-0.963459453,0.487509674
1.1225,-1.43832502,-0.107662337
1.125,-1.08365923,-1.08423435
1.1275,-0.420955141,-1.21195013
1.13,0.765610271,-0.636741015
1.1325,1.20062635,-0.440698893
1.135,0.781829043,0.357331928
1.1375,0.340298913,1.61309922
1.14,-0.736792628,1.50208214
1.1425,-0.973661832,1.63771455
1.145,-0.610775031,-0.175931931
1.1475,0.107369406,-1.42438541
1.15,0.997467561,-1.46813055
1.1525,0.854713092,-0.790554226
1.155,0.609227318,-0.0601618
1.1575,-0.0436623363,1.30539527
1.16,-1.0773773,1.13843536
1.1625,-1.15656615,0.276146321
1.165,-0.613291921,1.18625136
1.1675,1.02716704,-0.792738087
1.17,1.64982327,-1.19127048
1.1725,1.57330789,-0.279137822
1.175,0.37039533,-0.102902116
1.1775,-1.2620256,1.07091235
1.18,-1.74432525,0.748647132
1.1825,-1.83936746,0.178812696
1.185,-0.550967703,-0.187336227
1.1875,1.18204503,-0.578957116
1.19,1.51758891,-0.600647104
1.1925,1.71900128,-0.924164864
1.195,0.932336777,1.52314147
1.1975,-0.357861707,2.26443764
1.2,-1.93822714,1.70260431
1.2025,-2.04372044,0.0724988558
1.205,-0.92752372,-0.525855887
1.2075,0.232123378,-2.04679275
1.21,1.18060677,-1.85193593
1.2125,1.50806637,-0.102126958
1.215,1.14805569,1.06854738
1.2175,0.219961333,1.49821775
1.22,-0.808594861,1.62597002
1.2225,-1.05824818,0.97909582
1.225,-0.871157496,-0.401446031
1.2275,-0.263935342,-1.45721416
1.23,0.287665274,-1.96895977
1.2325,0.761705109,-1.18258575
1.235,0.918157361,0.143245035
1.2375,0.605245104,1.16799101
1.24,0.438461314,1.7025312
1.2425,-0.198625709,1.10256777
1.245,-0.152902466,0.165942162
1.2475,-0.761580257,0.240016675
1.25,-0.264502672,-0.572011715
1.2525,-0.38901823,-0.247415603
1.255,0.302355833,-0.352304925
1.2575,0.807077421,-0.22199896
1.26,0.81065608,1.07334533
1.2625,0.769009991,0.844211643
1.265,-0.213868174,1.08586796
1.2675,-0.779309608,0.429490178
1.27,-1.01860758,0.876812919
1.2725,-1.06947779,-0.311609119
1.275,0.00647164436,-0.675160908
1.2775,0.830144542,0.261889618
1.28,0.942512928,0.0975396708
1.2825,0.983522202,-0.36866747
1.285,0.103717129,1.27825061
1.2875,-0.502924362,0.522334265
1.29,-0.678776491,0.7464569
1.2925,-0.470279774,-0.427967221
1.295,0.352638747,-1.43321133
1.2975,0.909019447,-0.826018586
1.3,0.821125402,-1.17614397
1.3025,0.372612522,-0.259471149
1.305,-0.183083878,1.10188373
1.3075,-1.07550798,0.714866532
1.31,-0.72509304,1.04511593
1.3125,-0.0451688453,-0.348940279
1.315,0.643756765,-0.0987807797
1.3175,1.16177938,-1.01054955
1.32,0.445642091,-0.634979798
1.3225,0.120292325,0.344924924
1.325,-0.997074428,1.09545657
1.3275,-1.3944871,0.912272259
1.33,-0.850084847,0.361643875
1.3325,-0.059600578,0.114041618
1.335,1.34665295,-1.26436239
1.3375,1.63281929,-0.995735228
1.34,1.31506771,0.00413942442
1.3425,-0.0955395832,0.671724762
1.345,-1.07316169,0.645982127
1.3475,-1.48128523,0.360038707
1.35,-1.42110299,0.850470379
1.3525,0.0188619376,-1.32037877
1.355,1.46596843,-1.37912935
1.3575,1.73384264,-0.793586664
1.36,1.31103833,0.315895257
1.3625,-0.111157176,1.80683417
1.365,-0.823632643,2.02634527
1.3675,-1.64750021,1.02480779
1.37,-1.25780475,0.100872143
1.3725,-0.137915287,-1.31734454
1.375,1.27131785,-1.39976892
1.3775,1.80798332,-1.28932659
1.38,1.15526069,-0.277948989
1.3825,-0.0735348742,1.57863284
1.385,-0.767142777,1.66258979
1.3875,-1.41837506,0.860414121
1.39,-1.259652,0.194029331
1.3925,-0.29851777,-0.342112847
1.395,0.688272092,-1.57885867
1.3975,1.3689806,-1.73643728
1.4,1.15845,0.439158003
1.4025,0.443825192,1.49160722
1.405,-0.221399957,1.59248416
1.4075,-0.775555954,0.926429447
1.41,-1.10710983,0.182354909
1.4125,-0.605144876,-0.331943489
1.415,-0.587698931,-1.26652932
1.4175,0.553591149,-1.23224972
1.42,0.93141583,-0.533665303
1.4225,0.823578682,0.750675644
1.425,0.4037869,0.562352672
1.4275,-0.000140259157,1.13469395
1.43,-0.651340997,0.464052366
1.4325,-1.08172318,-0.549600994
1.435,-1.03712047,-0.597521637
1.4375,0.0269777107,-1.35150826
1.44,0.478505402,-0.450358771
1.4425,1.08759066,-0.902133734
1.445,1.2508903,0.287850265
1.4475,0.595575713,1.1762074
1.45,-0.367714437,0.460108592
1.4525,-1.32918331,-0.000829378678
1.455,-1.65491746,-0.318215052
1.4575,-1.06299224,-0.786187573
1.46,0.059258361,-1.06826123
1.4625,0.974779737,-0.855051665
1.465,1.77673181,-0.372094814
1.4675,1.20448249,0.337327658
1.47,0.0184769523,0.906649633
1.4725,-1.68295416,1.07947012
1.475,-1.64425274,-0.374522601
1.4775,-1.34183538,-0.16635844
1.48,0.0386059216,-1.57369792
1.4825,1.56132591,-1.58298439
1.485,1.97229426,-1.21575648
1.4875,1.47956801,-0.29654029
1.49,0.0738991837,1.07157638
1.4925,-1.52223303,1.78653223
1.495,-2.19666115,1.38075469
1.4975,-1.55357876,-0.130912015
1.5,0.200607455,-1.70467251
1.5025,1.70757559,-1.34719197
1.505,2.06878102,-1.25793488
1.5075,1.73550735,0.1812614
1.51,-0.272516857,1.52973051
1.5125,-1.63257443,2.1778439
1.515,-2.04445914,1.54378871
1.5175,-1.56730041,-0.115807278
1.52,-0.183540372,-1.54877748
1.5225,1.47713832,-2.77573119
1.525,2.01732596,-1.08441923
1.5275,1.40933058,-0.0702624841
1.53,0.346755915,1.7531229
1.5325,-1.19373353,1.80060835
1.535,-2.10496977,1.71819394
1.5375,-1.30882903,0.0566906925
1.54,-0.338657332,-1.34216801
1.5425,1.33342153,-2.13586173
1.545,1.48885279,-2.10002929
1.5475,1.29159545,-0.129742575
1.55,0.337495651,0.926669967
1.5525,-0.902077062,1.60000932
1.555,-1.43223297,1.72221843
1.5575,-1.1360144,1.23401088
1.56,-0.272054561,-1.5355271
1.5625,0.303868762,-1.77751554
1.565,1.10483647,-1.1057136
1.5675,0.683752595,-0.0160312891
1.57,0.375419692,1.36015687
1.5725,-0.31081269,1.39296843
1.575,-0.866390408,0.787196721
1.5775,-0.821109902,0.733561349
1.58,-0.728356266,-0.942756254
1.5825,0.128694169,-1.15169725
1.585,0.684672849,-1.28522788
1.5875,0.827565404,-0.368707558
1.59,0.491154983,0.0972988402
1.5925,0.178583538,1.43742441
1.595,-0.583303233,0.910887702
1.5975,-0.937948472,0.250639891
1.6,-0.744295057,0.00484706484
1.6025,-0.326295148,-0.553128867
1.605,0.437584366,-0.0293793481
1.6075,0.465881136,-1.00091627
1.61,0.871595334,0.272885398
1.6125,0.593437157,0.634381648
1.615,-0.0271498725,1.39684725
1.6175,-0.606943151,0.727340465
1.62,-1.32842082,0.19760205
1.6225,-0.716675479,-0.425915737
1.625,-0.111586869,-0.730150655
1.6275,0.738927205,-1.08882844
1.63,1.70715141,-0.598152576
1.6325,0.943225814,-0.0102780906
1.635,0.286571096,0.571913555
1.6375,-0.525085518,1.17904914
1.64,-1.53391593,0.484018837
1.6425,-1.48440626,-0.409033271
1.645,-0.0501126949,-0.683818567
1.6475,0.58992287,-1.21438809
1.65,1.48131422,-0.385521304
1.6525,1.34729914,0.00923085508
1.655,0.166775091,0.54963527
1.6575,-0.781628998,2.26905839
1.66,-1.30770457,1.36749692
1.6625,-1.26631304,0.534577776
1.665,-0.234583109,-0.337968853
1.6675,0.559927403,-1.26110531
1.67,1.82834612,-1.37571714
1.6725,1.30780903,-0.00333325037
1.675,0.0210874639,0.755084662
1.6775,-1.0462856,1.16282771
1.68,-0.866358135,1.54198793
1.6825,-0.847492983,0.473078823
1.685,-0.20343873,-0.745748142
1.6875,0.598704103,-1.73935284
1.69,0.870954458,-1.59797504
1.6925,0.725390062,-0.202328633
1.695,0.171615094,0.734610323
1.6975,-0.584959791,2.03695594
1.7,-1.17692345,1.29435475
1.7025,-0.480356095,0.109804361
1.705,-0.213706505,-0.712013961
1.7075,0.47708459,-0.597848946
1.71,0.783899416,-1.17486467
1.7125,0.293227443,-0.404525224
1.715,0.230388917,0.322543311
1.7175,-0.0169536818,1.4137656
1.72,-0.410305225,0.291048906
1.7225,-0.0253154023,0.171501297
1.725,0.0298432196,0.0473235292
1.7275,-0.0498727354,-0.751630419
1.73,-0.12646987,-0.364157501
1.7325,0.250795587,-0.615014579
1.735,0.157147141,0.574751023
1.7375,0.15738863,1.34485683
1.74,0.08151745,0.386201169
1.7425,0.0830832407,-0.0315717136
1.745,-0.172289679,-0.25188837
1.7475,-0.341661826,-0.205731883
1.75,-0.514511039,-0.556309416
1.7525,0.127843298,0.361084495
1.755,0.481255486,0.0813917479
1.7575,1.1492543,-0.0575565383
1.76,0.936807992,0.541694898
1.7625,0.41206674,-0.463174789
1.765,-0.684448426,0.700016898
1.7675,-1.0749871,0.118311468
1.77,-1.01267812,0.236610557
1.7725,0.0262933541,0.0666281875
1.775,0.670353086,-0.838592627
1.7775,1.229451,-1.03028142
1.78,0.888768339,0.192681529
1.7825,0.278902077,0.543045053
1.785,-0.90841729,1.30930394
1.7875,-1.26195714,0.79778495
1.79,-1.38338874,0.702517293
1.7925,-0.156890481,-0.489731094
1.795,1.09102701,-1.52554315
1.7975,1.59434959,-1.20067064
1.8,1.43858284,0.557411134
1.8025,0.205367465,0.530485439
1.805,-1.17975074,1.38271356
1.8075,-1.63826249,1.00673363
1.81,-1.01659783,0.291307516
1.8125,0.287944837,-1.32389509
1.815,1.31086713,-1.53255571
1.8175,1.57868923,-1.77752129
1.82,1.00417974,0.0711083665
1.8225,-0.0144734533,1.4804987
1.825,-1.07437678,1.26558765
1.8275,-1.53915907,1.30701328
1.83,-0.99354753,-0.0247450032
1.8325,-0.0374629473,-1.17283696
1.835,0.81834178,-1.99211961
1.8375,1.41877043,-0.62703845
1.84,1.03647418,0.419858274
1.8425,-0.291990636,0.869136046
1.845,-0.99568641,1.48736292
1.8475,-0.887941797,0.879770749
1.85,-0.753753475,0.141509749
1.8525,-0.224055277,-1.63681787
1.855,0.468696184,-1.90848119
1.8575,0.976994287,-1.03572815
1.86,0.808905951,0.06603709
1.8625,0.350652632,1.16766953
1.865,-0.290714348,1.29507704
1.8675,-0.60489163,0.951723837
1.87,-0.519834504,-0.812597366
1.8725,-0.324679707,-1.36327536
1.875,0.125856198,-0.667240882
1.8775,0.680212691,-0.814982529
1.88,0.625816568,-0.234378417
1.8825,0.674942142,0.183537467
1.885,0.256038454,1.05970447
1.8875,-0.656884855,1.02004528
1.89,-0.917899545,0.498360633
1.8925,-0.908567374,0.0470626484
1.895,-0.274679861,-0.405018433
1.8975,0.429209851,-0.954369492
1.9,0.842517195,-0.587922198
1.9025,0.878924753,0.455044831
1.905,0.393440861,0.618616775
1.9075,-0.667803234,0.419497929
1.91,-0.978582135,1.33002604
1.9125,-1.07233775,0.358190534
1.915,-0.185641101,-0.831578903
1.9175,0.764400935,-0.48396258
1.92,0.723014858,-0.709708306
1.9225,0.665564207,-0.42485284
1.925,0.356082161,0.884623669
1.9275,-0.349097523,0.917711608
1.93,-0.847870401,1.15163252
1.9325,-0.341599396,0.0518970349
1.935,-0.157370095,-0.574358176
1.9375,0.265423378,-1.01601549
1.94,0.462833269,-1.11752605
1.9425,0.49011326,-0.361035481
1.945,0.650918994,1.43511716
1.9475,0.454363642,0.708066742
1.95,0.414384088,1.07727517
1.9525,-0.205248342,0.547797888
1.955,-0.681577586,-0.326436475
1.9575,-0.572705556,-1.00831086
1.96,-0.576670444,0.374763827
1.9625,0.192799419,-0.0204875873
1.965,0.813792172,0.418916507
1.9675,1.26362669,0.572124165
1.97,0.25282079,0.466010235
1.9725,-0.575219289,1.16667675
1.975,-1.1922683,0.171765601
1.9775,-1.47190387,0.546233919
1.98,-0.648527252,-0.145588628
1.9825,0.903213723,-1.08360234
1.985,1.88753425,-0.279454676
1.9875,1.83145911,-0.590080003
1.99,0.352879839,-0.333877842
1.9925,-1.11215714,0.373906109
1.995,-2.25047082,1.67796664
1.9975,-1.45232983,-0.347092896
2,-0.10217225,-0.838034004
2.0025,1.84305084,-1.37199463
2.005,1.97632237,-2.08816399
2.0075,1.2612239,-0.913134219
2.01,-0.272954015,1.22428827
2.0125,-1.73667883,1.48150655
2.015,-2.06401583,2.28236605
2.0175,-1.02638212,0.32726121
2.02,0.819546553,-0.653817962
2.0225,1.88383982,-2.29425862
2.025,1.74617406,-1.38097381
2.0275,0.547420403,0.0864124109
2.03,-0.732943383,1.94653977
2.0325,-1.05563696,2.14509574
2.035,-1.22740869,1.25495807
2.0375,-0.389898988,-0.390495014
2.04,0.357456653,-1.56187922
2.0425,0.71783129,-2.45580519
2.045,0.354664774,-0.458706402
2.0475,0.481081074,1.04060162
2.05,0.229023025,2.12463572
2.0525,-0.338823139,1.89560674
2.055,-0.388826902,1.06814765
2.0575,-0.276660371,-1.00267666
2.06,-0.724659583,-0.362592265
2.0625,-0.184030936,-1.44976377
2.065,0.468898425,-0.270726918
2.0675,1.09074017,0.481995216
2.07,0.725816945,0.836392788
2.0725,0.08504191,0.408756644
2.075,-0.590297222,0.631252762
2.0775,-0.815558283,0.245256829
2.08,-0.645446851,-0.314387415
2.0825,0.107603207,-0.331978976
2.085,0.295098362,-0.51646352
2.0875,1.20735282,-0.906460362
2.09,0.309712922,-0.410949537
2.0925,-0.026915191,0.760217331
2.095,-0.329156952,1.12834202
2.0975,-0.220916813,0.641077851
2.1,-0.413983451,0.0863783951
2.1025,-0.0929404059,-0.142004654
2.105,-0.209185103,-0.955685374
2.1075,-0.578106799,-0.630351393
2.11,0.120419185,-0.27909716
2.1125,0.458970331,0.457309082
2.115,0.808506433,1.43919898
2.1175,0.148120676,0.627722761
2.12,-0.476326191,0.0613527847
2.1225,-0.975374784,-0.612703984
2.125,-1.07822519,-0.294965223
2.1275,-0.111504547,-0.626568522
2.13,1.22721968,0.138398684
2.1325,2.07515075,-0.0239069457
2.135,1.21983727,-0.902001461
2.1375,-0.581434607,0.185012947
2.14,-1.58070622,-0.206183942
2.1425,-2.20818365,0.366221638
2.145,-0.911959383,-0.159598522
2.1475,0.793780568,-0.46663262
2.15,1.6336032,-1.37728965
2.1525,1.53363192,-1.48347842
2.155,0.721996085,0.196503483
2.1575,-1.02435197,1.73658052
2.16,-1.84166375,2.27858776
2.1625,-1.3393033,1.37542175
2.165,-0.183682953,-0.590522756
2.1675,0.843695747,-1.9059291
2.17,1.11790544,-2.67189216
2.1725,1.15809854,-1.12053748
2.175,0.544376732,0.0217757109
2.1775,-0.214591096,1.66131914
2.18,-0.613697303,1.89030813
2.1825,-0.935550098,0.804649443
2.185,-0.700990974,-1.11147289
2.1875,0.320658937,-2.46037881
2.19,1.13251574,-1.30344793
2.1925,1.44639761,-0.12502158
2.195,1.10866721,1.00359417
2.1975,0.0236079501,1.03560421
2.2,-0.793625506,0.820307919
2.2025,-1.44410429,0.632823403
2.205,-0.801399347,0.287390344
2.2075,0.247026941,-0.318488278
2.21,1.45232509,-1.17080084
2.2125,1.55923986,-0.426912987
2.215,0.614302212,0.399356768
2.2175,-0.652296545,1.12660112
2.22,-1.19456867,1.35972736
2.2225,-1.05174987,1.24720248
2.225,-0.0307719947,0.231021081
2.2275,0.483283964,-0.629002761
2.23,0.644679764,-1.20996913
2.2325,0.22723378,-1.24151001
2.235,-0.154054459,0.612576961
2.2375,-0.0726599961,0.923284586
2.24,0.292144754,0.981381801
2.2425,0.0955681605,0.536666492
2.245,0.000684549894,-0.549635524
2.2475,-0.36996815,-1.42143457
2.25,-0.807417803,-0.994309324
2.2525,-0.0255960149,-0.481352186
2.255,0.660902902,0.569035119
2.2575,1.06062753,1.39429556
2.26,0.375982099,0.00216621478
2.2625,-0.201607893,-0.115716678
2.265,-1.08516226,0.127960098
2.2675,-0.942050696,0.859274284
2.27,-0.195925724,-0.0719024019
2.2725,0.146993146,0.566530635
2.275,0.643632041,-0.286449254
2.2775,0.558733611,-1.31294523
2.28,0.336335705,-0.698110472
2.2825,0.0464457319,1.14806093
2.285,-0.295874021,1.54598518
2.2875,-0.689705725,0.319153453
2.29,-0.471238046,-0.635856343
2.2925,-0.664030226,-1.26444195
2.295,-0.482403269,-1.33028453
2.2975,0.776842094,0.00470514363
2.3,1.45623841,0.401196443
2.3025,1.10023048,0.627434508
2.305,-0.445497866,0.645112882
2.3075,-1.5614493,-0.132220359
2.31,-2.02217741,0.641245821
2.3125,-0.672558972,0.0284140302
2.315,0.876342988,-1.07302512
2.3175,2.05863383,-0.705219121
2.32,1.91727228,-0.525323489
2.3225,-0.11675586,-0.543235057
2.325,-1.12380427,0.600910812
2.3275,-1.90927002,1.69871143
2.33,-0.994379456,1.50840408
2.3325,0.144340866,-0.928937423
2.335,0.619097658,-1.29975241
2.3375,1.19687663,-1.39354685
2.34,0.817866109,-0.314353541
2.3425,0.333798267,1.25276727
2.345,-0.3227276,2.01390669
2.3475,-0.895670181,1.31124595
2.35,-1.47340883,-0.797510689
2.3525,-1.01781378,-1.29442825
2.355,0.332096943,-1.76639887
2.3575,1.46519844,-0.734316776
2.36,1.8611859,0.0815127037
2.3625,0.772503739,1.17497875
2.365,-0.71072562,1.33718663
2.3675,-2.13857047,0.41232117
2.37,-1.46667455,0.236876228
2.3725,-0.377991507,-0.557521587
2.375,0.907716622,-1.13630136
2.3775,1.72401805,-1.62592284
2.38,0.484775531,-0.87996208
2.3825,-0.329248567,-0.62838786
2.385,-0.993238,1.24282192
2.3875,-0.902349045,2.04284671
2.39,-0.0904257679,0.894984086
2.3925,-0.0270518846,-1.01314105
2.395,0.0345470877,-1.59406365
2.3975,0.154939011,-1.47122773
2.4,0.36536332,0.102283466
2.4025,0.473434733,0.934642881
2.405,0.539324996,2.11428472
2.4075,0.0269589007,0.251775674
2.41,-0.836049214,-0.199312906
2.4125,-0.887683589,-1.01973415
2.415,-0.290196801,-0.740592847
2.4175,0.249680244,-0.645328895
2.42,0.660312864,0.614205192
2.4225,0.294281017,0.48806597
2.425,-0.377228557,0.0395921564
2.4275,-0.278207827,0.675251406
2.43,-0.14932944,0.755214117
2.4325,0.169563581,0.600947523
2.435,-0.352575464,-0.245982048
2.4375,-0.645233314,-0.523861311
2.44,-0.66834113,-0.941198948
2.4425,0.558294714,-0.166193697
2.445,1.00549218,-0.166041209
2.4475,1.10237924,0.622762091
2.45,0.164172433,0.306748545
2.4525,-0.865253371,-0.494100856
2.455,-1.51919214,-0.220522568
2.4575,-1.15688622,0.423794326
2.46,0.170536633,0.547664581
2.4625,1.39525713,-0.308644094
2.465,1.12848671,-0.655209325
2.4675,0.498363153,-0.346505842
2.47,-0.59219212,0.717001101
2.4725,-1.05643739,0.635570847
2.475,-1.12869081,1.18031203
2.4775,-0.53779244,0.0582072503
2.48,-0.033099552,-0.847441637
2.4825,0.29652643,-1.82440523
2.485,1.25220871,-1.56053901
2.4875,1.64104054,0.625312521
2.49,0.381069679,0.958190906
2.4925,-0.880854624,1.73107483
2.495,-1.77210247,0.142971674
2.4975,-1.8138483,-0.723094238
""",
"""Time,Input,Output
0,-0.0801341796,2.26581969
0.0025,1.57609777,-0.597803964
0.005,1.20669605,-1.08608542
0.0075,-0.33232322,-0.0258728047
0.01,-1.19526918,-0.329914959
0.0125,-0.236115387,2.16230602
0.015,1.31848853,0.584563331
0.0175,1.95217309,-1.40509088
0.02,0.801425529,-1.79698731
0.0225,-0.348768517,-0.488568672
0.025,-0.232821899,0.812310179
0.0275,0.943650586,1.07197356
0.03,1.06212278,-1.07193677
0.0325,0.727079877,-1.53398804
0.035,0.0765092698,-0.0866216505
0.0375,-0.120072722,1.54602497
0.04,0.486201585,1.64188042
0.0425,0.230778377,-0.607620289
0.045,-0.488169531,-1.60316757
0.0475,-1.06408842,-0.347091885
0.05,0.237920478,1.24469085
0.0525,0.534299763,2.50398422
0.055,0.0730395043,0.482241063
0.0575,-1.01370587,-1.01390578
0.06,-1.46916743,-0.102588513
0.0625,-0.955032802,0.683284541
0.065,0.835017387,1.46485627
0.0675,0.684862091,0.611541185
0.07,0.277820723,0.234960869
0.0725,-1.94539884,-0.13626873
0.075,-1.70203248,0.209724852
0.0775,0.197887612,0.310352443
0.08,1.61983218,-0.837002838
0.0825,1.39807189,-1.26839998
0.085,-0.162363917,0.277868991
0.0875,-1.11590762,0.57843102
0.09,-0.0398376842,-0.0633820383
0.0925,1.20824887,-0.731587445
0.095,1.93066079,-1.23005269
0.0975,0.409789937,-0.518410803
0.1,-0.547200652,0.922728989
0.1025,-0.0721283455,0.930877775
0.105,0.571810171,0.893534548
0.1075,0.818290035,-1.87731685
0.11,-0.199497324,-2.07847498
0.1125,-0.524836679,0.290529559
0.115,0.0835609421,1.69542945
0.1175,-0.0227076375,1.23740188
0.12,-0.276044757,0.107788837
0.1225,-1.01113236,-1.09519916
0.125,-1.19868151,0.0944642231
0.1275,-0.281955656,1.08880556
0.13,0.308484177,1.62750084
0.1325,0.1650113,-0.104627603
0.135,-1.66829217,-0.832982772
0.1375,-1.29211614,-0.0779530942
0.14,-0.483613702,0.574387055
0.1425,1.56824347,0.53186118
0.145,0.928461675,0.19017403
0.1475,-0.476438826,-0.365448143
0.15,-1.25528452,0.299592699
0.1525,-0.604768011,0.246162293
0.155,1.56180953,-0.270594371
0.1575,1.94832097,-0.678867338
0.16,0.504313683,-0.993321725
0.1625,-0.54083935,-0.0516908058
0.165,-0.779494551,0.235633581
0.1675,0.499796177,-0.43258271
0.17,1.60630166,-1.4273617
0.1725,1.08047924,-1.45104041
0.175,-0.141607795,-0.398210792
0.1775,-0.91436995,1.61772908
0.18,-0.0695556185,1.25136832
0.1825,0.505047087,-0.170171303
0.185,0.265879246,-0.664409976
0.1875,-0.734375901,-0.617274738
0.19,-0.449639864,1.98810733
0.1925,-0.318363548,1.40174128
0.195,-0.107496406,0.263286855
0.1975,-0.200237787,-0.338304319
0.2,-0.467058186,-1.11487156
0.2025,-1.0020042,0.429337667
0.205,0.556518464,2.19728155
0.2075,1.04987996,0.897735042
0.21,0.577081692,0.204056719
0.2125,-1.00709515,-0.864327942
0.215,-1.16518258,-0.0813053141
0.2175,0.968902093,0.71700509
0.22,1.7828822,-0.190839758
0.2225,1.36553799,-0.784406666
0.225,-0.0960517251,-0.972933013
0.2275,-1.14278245,-0.436458269
0.23,-0.0928300976,0.0447161589
0.2325,1.57148081,0.224096148
0.235,1.66782888,-0.364183821
0.2375,-0.00842209292,-1.11250826
0.24,-2.18436797,0.356375819
0.2425,-0.96803704,1.11760136
0.245,0.185199144,0.563076596
0.2475,0.997462345,-1.70489554
0.25,0.259043417,-1.30070546
0.2525,-1.10481085,0.926450875
0.255,-1.54036835,1.77189432
0.2575,-0.00966130704,1.30748024
0.26,0.182959915,-0.593350819
0.2625,0.32409927,-1.01962038
0.265,-0.410993268,-0.136066138
0.2675,-0.253076344,1.45057246
0.27,0.288735808,1.68856475
0.2725,0.826489985,0.126744546
0.275,0.527639946,-2.27742126
0.2775,0.0271567361,-0.850691391
0.28,0.0960018395,0.923899631
0.2825,1.24508548,0.800511679
0.285,1.39486665,0.0421595548
0.2875,0.0837146117,-0.843824182
0.29,-1.00792429,-1.68872325
0.2925,-1.00454053,-0.0213004396
0.295,0.164383467,0.254144714
0.2975,1.17748958,0.371112552
0.3,0.153215899,-0.578443084
0.3025,-1.72090133,-0.243255215
0.305,-1.8745726,0.099109757
0.3075,-0.615892429,0.871894355
0.31,1.10041834,0.998673039
0.3125,1.29468655,0.208638705
0.315,-0.223988382,0.268474892
0.3175,-1.80900146,1.26711487
0.32,-0.409626168,1.53099966
0.3225,0.257101265,0.456747777
0.325,1.90527357,-1.08544032
0.3275,0.752973763,-1.07019973
0.33,0.118164015,0.450297639
0.3325,-0.315343966,1.36030698
0.335,0.865400218,-0.103392173
0.3375,1.19268271,-1.35507527
0.34,0.440835856,-2.03821761
0.3425,-0.486683799,-0.80135048
0.345,-0.270921495,1.82089882
0.3475,-0.792992857,1.14225699
0.35,-0.349987445,0.0733881101
0.3525,-0.615850313,-2.1855217
0.355,-1.26720756,0.188759535
0.3575,-1.06583328,0.106133733
0.36,0.530656343,2.17228867
0.3625,1.11970339,1.33833263
0.365,-0.260580475,0.501314061
0.3675,-1.27630289,-0.360168747
0.37,-0.610362492,0.804020066
0.3725,1.05675501,1.16052114
0.375,1.47128253,1.04809318
0.3775,0.797481191,-1.18064568
0.38,-0.716423185,-0.0782809263
0.3825,-0.520846868,-0.98575428
0.385,0.58487766,-1.17318349
0.3875,1.90083285,-0.63877461
0.39,0.691175928,-0.964680175
0.3925,-1.29371873,-1.22387583
0.395,-1.93866162,0.529533576
0.3975,-1.22878921,1.60502466
0.4,-0.0176616222,-0.238516548
0.4025,0.641477831,-1.49758742
0.405,-0.251959176,-0.496097204
0.4075,-1.18818652,1.16546904
0.41,-0.37192976,1.20773767
0.4125,0.065504291,0.867263409
0.415,0.623150775,-1.35763452
0.4175,0.364270036,-0.844258242
0.42,-0.320605585,0.367826548
0.4225,0.573518277,1.54351107
0.425,1.02593955,0.578935466
0.4275,0.977782972,-1.25935757
0.43,0.0690321701,-1.95426129
0.4325,-0.539275793,-0.731178492
0.435,0.62161765,0.330946691
0.4375,0.856871791,1.18011131
0.44,0.210878342,0.26546154
0.4425,-1.00612992,-1.38215069
0.445,-1.97902838,-0.56437422
0.4475,-1.12508191,0.121134003
0.45,0.554197755,1.57242113
0.4525,0.960893675,0.21280119
0.455,-0.462013469,-0.144917044
0.4575,-1.70704926,0.533125943
0.46,-1.31727675,1.11968896
0.4625,0.89174565,0.633793942
0.465,2.12858637,0.205688276
0.4675,1.1716727,-0.536012812
0.47,-0.229351858,0.519874649
0.4725,-1.55050193,1.42727802
0.475,0.300834713,0.091491259
0.4775,1.62335808,-1.10995199
0.48,0.958753947,-2.08498644
0.4825,-0.413316366,-1.23993864
0.485,-1.53405471,0.928548202
0.4875,-1.14761747,0.920724752
0.49,-0.241472608,0.0562171839
0.4925,-0.245036781,-1.92761906
0.495,-0.778035683,-0.837274195
0.4975,-0.664296213,0.991496738
0.5,0.306203198,1.79702672
0.5025,0.603132079,0.998956213
0.505,0.293171919,-0.170033973
0.5075,0.046631969,-1.54029029
0.51,-0.0239007481,-0.0586438671
0.5125,0.933645861,1.70644762
0.515,1.21554747,0.0812219144
0.5175,0.375730947,-0.654283212
0.52,-1.2442492,-1.88960312
0.5225,-1.4869094,-1.10692046
0.525,0.0381052142,-0.0191620959
0.5275,1.36389489,0.158880596
0.53,0.855969817,-1.40957322
0.5325,-1.08376992,-0.00355252663
0.535,-2.11681958,-0.0698133217
0.5375,-1.00523506,0.483967546
0.54,1.08597071,0.149776447
0.5425,1.50675691,-0.0377395095
0.545,0.577804817,0.441684002
0.5475,-0.613657995,0.880959019
0.55,-0.478019306,1.59132197
0.5525,0.694326265,0.283367535
0.555,1.88904659,-2.03758
0.5575,1.24231565,-1.21036869
0.56,-0.468674993,0.147782444
0.5625,-1.37208362,1.22889658
0.565,-0.560779536,0.707888661
0.5675,-0.0644636862,-1.27959817
0.57,-0.0735708842,-2.29740957
0.5725,-0.739976996,-1.42711844
0.575,-0.701910751,1.10072771
0.5775,-0.426097016,1.51214884
0.58,0.425100513,0.623020476
0.5825,-0.0607369338,-0.697265478
0.585,-0.307682696,-0.547843766
0.5875,0.279960328,0.352714228
0.59,0.91569963,1.41773283
0.5925,1.49531167,0.730040704
0.595,0.0334008675,-0.177568056
0.5975,-0.631396884,-1.58254528
0.6,-0.834272298,-0.933239118
0.6025,0.636093774,-0.207990004
0.605,0.9461663,-0.354091669
0.6075,0.392651458,-0.887014687
0.61,-1.62197112,-0.735875464
0.6125,-2.36280054,-0.205266142
0.615,-0.689045164,0.518313323
0.6175,0.974756151,-0.186440512
0.62,1.70482227,-0.163617764
0.6225,-0.10935501,0.418223844
0.625,-0.802409232,0.842430747
0.6275,-0.522967952,2.11888402
0.63,1.35855429,-0.0293833047
0.6325,1.5475625,-0.777857131
0.635,0.711705798,-0.646193965
0.6375,-1.06219109,0.676004618
0.64,-1.132586,1.35460836
0.6425,-0.457842795,0.599348898
0.645,0.330326852,-1.44914841
0.6475,-0.339768253,-2.40959735
0.65,-0.813547225,-0.288355688
0.6525,-0.444261227,1.26128252
0.655,0.146058565,1.61858752
0.6575,0.278908531,-0.310297424
0.66,0.431726081,-1.14918605
0.6625,-0.22927978,-0.439533725
0.665,0.780040253,1.00643549
0.6675,1.42474448,1.78686146
0.67,0.753715853,0.898526719
0.6725,-0.296450362,-1.26403081
0.675,-1.61778059,-0.77683168
0.6775,-1.13406875,-0.377755666
0.68,0.190677034,-0.150928645
0.6825,1.56591494,-0.00143116051
0.685,0.0875781676,-0.360322387
0.6875,-1.32935701,-0.638418591
0.69,-1.15189007,0.127056177
0.6925,0.293003654,0.749212204
0.695,1.70973666,0.455738967
0.6975,2.06365742,-0.803917762
0.7,0.4424405,0.501608925
0.7025,-1.13886513,2.14357962
0.705,-0.51808729,0.61298153
0.7075,0.920707494,-0.0449615139
0.71,0.674115365,-1.73182714
0.7125,-0.363787727,-0.946277726
0.715,-1.46139084,0.386697427
0.7175,-1.37826113,1.4341691
0.72,-0.312560114,-0.00223848174
0.7225,0.716079207,-1.1569346
0.725,0.223723886,-1.36869634
0.7275,0.303752249,0.177468575
0.73,0.492756822,1.4382454
0.7325,0.838200928,2.29452311
0.735,1.01544122,0.353870828
0.7375,-0.0582815843,-0.6102254
0.74,-0.58477487,-1.01001964
0.7425,0.0172486899,1.11227162
0.745,0.571202924,0.0332774315
0.7475,0.182461543,-0.505455369
0.75,-0.839396675,-1.34802757
0.7525,-1.75167343,-1.54228178
0.755,-0.798005815,0.0308440486
0.7575,0.811638443,-0.00582871774
0.76,1.5474251,0.533688065
0.7625,0.559434128,0.0459260023
0.765,-1.21858312,1.04920128
0.7675,-0.690970916,1.22655096
0.77,0.897233138,0.915826025
0.7725,1.71325828,-0.445042787
0.775,0.853248754,-0.563517858
0.7775,-1.17545477,-0.414777139
0.78,-2.40975078,0.879172484
0.7825,-0.64279541,0.717086362
0.785,0.654294261,-0.480977967
0.7875,0.882504979,-1.80209958
0.79,-0.288616899,-0.548990945
0.7925,-0.792679193,0.0535827597
0.795,-0.014525594,2.23057568
0.7975,0.896866384,0.666417385
0.8,1.62186082,-1.75065677
0.8025,0.819323214,-1.11647312
0.805,-0.170558874,1.05502902
0.8075,-0.00360852088,1.73560205
0.81,0.243057853,1.22504018
0.8125,-0.379303111,-0.836378384
0.815,-1.01685117,-2.68765635
0.8175,-0.785235839,-0.731243717
0.82,-0.377202761,0.0670943511
0.8225,0.926705565,0.619541279
0.825,0.673234819,-0.273156251
0.8275,-0.275754177,-0.698861688
0.83,-0.214062651,0.221471617
0.8325,0.0275476665,1.15359634
0.835,1.94293868,1.89859881
0.8375,1.12938994,0.533032768
0.84,-0.456252966,-0.383793657
0.8425,-1.68885795,-0.0568457121
0.845,-1.40557464,0.299195842
0.8475,0.24201776,-0.414663757
0.85,0.916316846,-0.906396132
0.8525,0.496435942,-0.68350363
0.855,-0.85199818,-0.401894604
0.8575,-1.05246939,0.871451637
0.86,0.841893052,0.75810184
0.8625,1.9126974,-0.498988799
0.865,1.26702754,0.25583575
0.8675,-0.465968554,-0.0440512874
0.87,-0.564289913,1.72299791
0.8725,-0.609140865,0.562822315
0.875,-0.235314689,-0.868270263
0.8775,-0.675915372,-1.3927869
0.88,-0.513375293,-1.50678427
0.8825,-0.192469493,-0.200813702
0.885,-0.00447047233,0.584479138
0.8875,0.671535223,0.384800976
0.89,0.577083955,-1.04005269
0.8925,-0.286617743,-1.92325692
0.895,0.00536285995,0.568535874
0.8975,0.985735682,2.60623959
0.9,1.13316329,0.661530444
0.9025,-0.159895094,-0.391452233
0.905,-1.6082063,-0.912435465
0.9075,-1.93442911,-0.495437022
0.91,-0.137987115,0.163782294
0.9125,1.58230903,-0.801364605
0.915,0.905272967,-0.41992473
0.9175,-0.336435185,0.113165857
0.92,-0.851042307,0.542289184
0.9225,0.190693639,0.862597555
0.925,1.72826748,0.656581454
0.9275,1.7205535,-0.414205415
0.93,0.0735067564,0.148514655
0.9325,-2.1535632,1.16386606
0.935,-1.42231488,0.962384309
0.9375,-0.0619940125,-0.17774514
0.94,0.444170788,-1.0878479
0.9425,0.23374253,-1.91675437
0.945,-0.632448134,-0.0839149362
0.9475,-0.847530759,1.61107157
0.95,1.16349695,0.718946311
0.9525,0.988997007,-0.375432163
0.955,0.751937164,-1.12165267
0.9575,-0.181544673,0.624682216
0.96,-0.383301028,1.5149254
0.9625,-0.238225606,1.27285247
0.965,0.198244982,-0.194210265
0.9675,-0.875458567,-3.1206402
0.97,-1.18810064,-1.81740076
0.9725,-0.263762768,-0.211650002
0.975,1.03128818,0.507516676
0.9775,1.68582957,0.134497634
0.98,0.205489581,-0.408980814
0.9825,-0.917842676,-0.392987886
0.985,-0.564402119,1.26519305
0.9875,0.231414384,1.43869703
0.99,1.45585891,1.39900618
0.9925,0.091547517,0.245799472
0.995,-1.54052739,-0.621847834
0.9975,-1.84681612,-0.401255614
1,-0.350185141,0.556615499
1.0025,1.57477306,-0.701029208
1.005,1.76913348,-1.10689215
1.0075,0.281064767,0.0466364385
1.01,-0.80207186,0.572862759
1.0125,-0.813041265,1.34326424
1.015,0.300310943,0.279203815
1.0175,1.04331721,-0.30218
1.02,-0.467656282,-1.0108153
1.0225,-1.51024924,0.181149866
1.025,-0.999213555,1.50877943
1.0275,-0.0160541506,0.246047979
1.03,0.34894259,-1.68123036
1.0325,0.389480996,-1.99867715
1.035,-0.0677853112,0.108995948
1.0375,0.657274754,1.77045365
1.04,0.355712925,1.63457447
1.0425,0.165762427,0.672419554
1.045,-0.541109816,-0.977082836
1.0475,-1.06354856,-0.252178008
1.05,-0.471838333,0.136727838
1.0525,0.311682379,1.25048261
1.055,0.602068127,-0.0581486025
1.0575,-0.362150657,-0.730073549
1.06,-0.355231188,-0.706329753
1.0625,-0.100835611,-0.0984329709
1.065,1.59567177,0.77876934
1.0675,1.15608897,0.275817072
1.07,-0.528455846,-0.046780554
1.0725,-2.06116584,1.23570643
1.075,-1.86213682,0.770504037
1.0775,0.127948374,-0.0673674977
1.08,1.35183497,-1.1560634
1.0825,1.16731653,-0.719092704
1.085,-0.262445315,-0.987172365
1.0875,-0.81198545,0.874934993
1.09,-0.216829563,0.275105407
1.0925,1.35270902,-0.823043439
1.095,0.687492046,-0.990639467
1.0975,-0.568509374,0.0240870809
1.1,-1.19706297,2.11486594
1.1025,-1.19246561,1.68166682
1.105,0.011957753,-0.609288135
1.1075,0.737327349,-2.37632333
1.11,0.386927779,-1.87670732
1.1125,0.000486810923,0.155173105
1.115,0.476567876,1.64443899
1.1175,1.12167079,0.591660057
1.12,0.112889887,0.00282938861
1.1225,-0.851886165,-0.264929854
1.125,-1.19661893,-0.351367642
1.1275,-0.420528034,1.49440923
1.13,0.855014307,0.7902694
1.1325,0.00494859026,-0.741843756
1.135,-0.3215075,-1.24991521
1.1375,-1.18363408,-1.21800872
1.14,0.619137885,0.27057612
1.1425,1.68850893,-0.00243934257
1.145,1.34174854,0.54378793
1.1475,-0.90389317,0.0275100513
1.15,-1.9763385,0.291517063
1.1525,-1.31510433,0.885494567
1.155,0.243500069,-0.100866731
1.1575,1.52953132,-0.71726562
1.16,0.597033857,-1.88445307
1.1625,-0.648921677,-0.50254607
1.165,-1.37061129,1.67001255
1.1675,0.734860568,0.331754932
1.17,1.39369483,-0.511291492
1.1725,0.599020944,-1.13038543
1.175,-0.927233611,0.0850433902
1.1775,-1.42983609,2.319428
1.18,-0.859222822,1.33191582
1.1825,0.491882118,-0.904240635
1.185,1.01516787,-1.96092923
1.1875,0.417621701,-1.40102593
1.19,-0.266786339,-0.0060451277
1.1925,0.259823995,1.61978671
1.195,0.302946816,1.25785316
1.1975,-0.684051632,-1.00655985
1.2,-1.48373274,-1.47650074
1.2025,-0.828177398,1.35625774
1.205,0.444789754,1.58100574
1.2075,0.790862677,0.299243888
1.21,0.499149562,-0.672630069
1.2125,-0.499442907,-1.04561005
1.215,-0.515982172,-0.579067101
1.2175,1.05005,-0.292695566
1.22,1.65520619,0.907129622
1.2225,0.282060585,0.845423496
1.225,-1.0874543,-0.234147661
1.2275,-2.17281512,0.171809547
1.23,-0.785918461,0.703197456
1.2325,1.35429668,-0.695941627
1.235,1.86818366,-1.78188621
1.2375,0.228705239,-0.601264657
1.24,-1.16391619,0.703888057
1.2425,-0.469537796,0.855874399
1.245,0.281894601,0.334262136
1.2475,1.02952479,-0.0876526279
1.25,-0.16155702,0.0306210585
1.2525,-1.0075101,1.26270004
1.255,-1.19622482,1.42202959
1.2575,0.384493776,0.210139027
1.26,1.30701609,-0.861973815
1.2625,0.905022035,-1.57721443
1.265,-0.194412569,-0.831482181
1.2675,-0.54451217,1.27763489
1.27,0.104389558,2.50946984
1.2725,-0.19329849,0.15296067
1.275,-0.0500834031,-1.34802066
1.2775,-0.798265331,-0.548393071
1.28,-0.354485648,-0.0552107082
1.2825,1.14995823,0.879297222
1.285,1.44256254,-0.119777374
1.2875,0.641113836,-0.796543286
1.29,-1.2403724,-1.03735124
1.2925,-1.33392924,0.397534805
1.295,0.109692994,0.959904327
1.2975,0.98459499,0.700247334
1.3,-0.0142584665,-0.168883695
1.3025,-1.12008816,-0.0995837646
1.305,-1.35497271,-0.0487292644
1.3075,0.17315421,-0.752953679
1.31,1.78004669,-0.317714174
1.3125,1.96640119,-1.19069472
1.315,-0.613385673,-0.287942114
1.3175,-1.75807627,0.916122316
1.32,-1.46177488,1.39233065
1.3225,-0.0915045033,0.53661614
1.325,1.29361385,-1.34127442
1.3275,0.485013869,-1.62023261
1.33,0.214883655,-0.20281683
1.3325,0.100472842,1.01886568
1.335,0.163404633,0.00862017844
1.3375,0.421304583,-1.30826748
1.34,-0.270722702,-1.34006267
1.3425,-1.3639205,0.332060413
1.345,-0.783071303,2.08917961
1.3475,0.101232237,1.8574955
1.35,0.655479302,-1.70740787
1.3525,0.131528937,-1.58230893
1.355,0.0391043313,-1.30522518
1.3575,0.0297669147,0.115964882
1.36,0.677824818,1.30883926
1.3625,0.123207197,0.659212672
1.365,-1.47884434,0.444036506
1.3675,-1.62930617,0.447459209
1.37,-0.602298619,0.0977828877
1.3725,1.00313048,0.454758873
1.375,1.89775902,-0.00652209311
1.3775,0.358667017,-1.68567668
1.38,-1.01226444,-1.12005061
1.3825,-1.20376785,-0.306017232
1.385,-0.222168033,0.724322942
1.3875,0.649294391,0.518093668
1.39,0.273733357,0.15790478
1.3925,-0.597440203,0.371621066
1.395,-1.28484523,1.44403369
1.3975,0.09486757,-0.112777185
1.4,1.88762095,-0.850360758
1.4025,1.47455506,-1.36315981
1.405,0.0497872774,-0.222085101
1.4075,-1.32996019,0.616765421
1.41,-0.793490431,2.18471875
1.4125,-0.0569540573,0.590085793
1.415,0.1169687,-1.28143902
1.4175,0.2330902,-1.12308571
1.42,0.354444387,-0.0226311505
1.4225,0.62084822,0.914832113
1.425,0.304991416,0.186967525
1.4275,-0.202195951,-0.739380607
1.43,-1.08584043,-2.27470517
1.4325,-1.1885913,0.174041746
1.435,-0.464544475,1.87111024
1.4375,0.927130777,0.659644354
1.44,0.604439954,-0.158508852
1.4425,-0.141886336,-1.58220411
1.445,-0.900678264,-1.21966071
1.4475,-0.656848798,0.118848138
1.45,0.901265571,-0.204862445
1.4525,0.701518652,-0.164785276
1.455,-0.957152352,0.504077918
1.4575,-1.71126746,0.492991821
1.46,-0.495631591,0.4435079
1.4625,1.17927961,-0.196495776
1.465,1.82246573,-1.54385127
1.4675,1.19196878,-1.0453961
1.47,-0.911854296,-0.258808911
1.4725,-1.30007777,0.866240616
1.475,-0.517271164,0.83651138
1.4775,1.4859642,0.0403519618
1.48,0.824824219,-1.07112549
1.4825,-0.0823757136,-0.303198336
1.485,-0.324599005,0.71512645
1.4875,-0.473755653,0.657333092
1.49,0.380126484,-1.15503679
1.4925,0.392907488,-1.72057178
1.495,-0.375819178,-0.360411745
1.4975,-1.29721506,0.603207531
1.5,0.0444422941,1.86815071
1.5025,0.857795187,1.25617887
1.505,0.51600901,-1.37988575
1.5075,-0.422760808,-1.56732438
1.51,-0.625763728,-0.705272887
1.5125,-0.0624877554,1.64463219
1.515,-0.0511303156,1.09690471
1.5175,-0.449491678,-0.0691159279
1.52,-0.971368861,-0.454049226
1.5225,-0.778346279,-0.498132538
1.525,0.377886005,0.481001593
1.5275,1.79604852,0.21760038
1.53,1.13034814,-0.518133668
1.5325,-0.862558606,-1.2078165
1.535,-2.79992261,0.309502017
1.5375,-1.51789127,0.709001919
1.54,0.789403271,1.00114039
1.5425,1.98246429,-0.833602818
1.545,0.649697111,-0.505754526
1.5475,-0.640606284,-0.0924901513
1.55,-0.96498849,-0.115936382
1.5525,0.0722780285,-0.508091948
1.555,0.753507715,-0.954535824
1.5575,-0.15334229,-0.667953814
1.56,-0.877808844,0.558680053
1.5625,-0.820824911,1.59152364
1.565,0.429663501,1.44050711
1.5675,1.19263908,-1.32503529
1.57,1.08835729,-2.61225661
1.5725,-0.259598648,-1.32057003
1.575,-0.568270475,0.884236313
1.5775,-0.597061814,1.74523816
1.58,0.193803469,0.534510035
1.5825,-0.11391751,-0.907450595
1.585,-0.303146821,-1.00411075
1.5875,0.320269531,0.304610855
1.59,0.773587303,0.68020067
1.5925,1.23975363,-0.385532057
1.595,-0.112228132,-1.34331681
1.5975,-1.51091739,-0.343780689
1.6,-0.783023629,0.481044012
1.6025,0.759370209,1.35694568
1.605,2.01702831,1.00560391
1.6075,1.14132991,-0.817558239
1.61,-0.697726,-0.897623202
1.6125,-1.92010096,0.105697477
1.615,-0.185498179,0.278013872
1.6175,0.426958563,0.0998148186
1.62,1.61292631,-0.288681299
1.6225,-0.13202701,0.0394213001
1.625,-0.662868953,0.834871561
1.6275,-0.0928728524,1.282848
1.63,0.91518949,0.0589475013
1.6325,1.06580577,-1.82039003
1.635,-0.315549367,-0.439439271
1.6375,-1.23972128,0.930283839
1.64,-0.90581247,2.10546455
1.6425,0.374779032,0.815945545
1.645,1.14335117,-0.00463388051
1.6475,0.480069556,-2.06686921
1.65,-0.0384352255,0.21341284
1.6525,-0.518282835,0.260167617
1.655,-0.495133139,1.56456461
1.6575,-0.469650877,-0.284375809
1.66,-0.625520008,-0.847184313
1.6625,-0.564445077,-0.422012853
1.665,0.169066362,1.09093683
1.6675,1.25514581,0.534817348
1.67,0.514853413,-0.104789771
1.6725,-0.668412045,-1.2430928
1.675,-1.61392246,-0.985879991
1.6775,-1.39320749,0.428193705
1.68,1.02605336,1.00891
1.6825,1.97585356,0.354298624
1.685,0.993772864,-0.0666370072
1.6875,-0.966734001,-0.35821724
1.69,-1.66805654,-0.683170613
1.6925,-0.490489702,-0.516274838
1.695,0.944396891,-0.658440098
1.6975,0.823989273,-0.420478134
1.7,-0.581176178,0.334465827
1.7025,-0.710899744,1.40320192
1.705,-0.228806502,0.0500786828
1.7075,0.461154724,-0.580794529
1.71,1.12273999,-1.57478216
1.7125,-0.22118468,-1.64069407
1.715,-1.51262946,1.29246033
1.7175,-0.774213225,2.04502106
1.72,0.756218218,1.11450428
1.7225,1.44167603,-1.31735968
1.725,0.389228521,-1.36542147
1.7275,-0.656129719,-0.0674249765
1.73,-0.29096213,1.40057518
1.7325,-0.358798575,0.792747133
1.735,0.155801775,-0.127156345
1.7375,-0.482222975,-0.721036644
1.74,-0.20499682,0.319152397
1.7425,0.490004016,0.474665775
1.745,0.761528029,0.863332053
1.7475,0.37345589,-0.469644322
1.75,-0.872669437,-1.32322653
1.7525,-1.76388146,-1.28493076
1.755,-0.278428732,0.1505031
1.7575,1.77653359,1.67572488
1.76,2.08442575,0.37886656
1.7625,0.375698653,-0.794291765
1.765,-1.49263736,-0.401492448
1.7675,-1.73241474,-0.370570159
1.77,0.0504943823,0.209329265
1.7725,1.26682583,-0.659670533
1.775,1.56590484,-0.175987146
1.7775,-0.377720492,0.508637079
1.78,-0.992361459,0.427995758
1.7825,-0.775432188,-0.257407488
1.785,0.406862965,-0.606254953
1.7875,0.580568476,-1.471479
1.79,-0.285037196,-0.54106527
1.7925,-0.892035535,2.0915172
1.795,-0.0246887032,1.78293288
1.7975,0.94451959,0.354701532
1.8,0.532596382,-1.36899655
1.8025,-0.240271866,-1.36569751
1.805,-0.848551202,0.0400992643
1.8075,-0.670485745,1.12823872
1.81,0.276170922,1.5701068
1.8125,0.715756337,-0.324773214
1.815,0.069224648,-0.457021543
1.8175,0.0106885528,-1.37645932
1.82,0.399844192,0.494532731
1.8225,0.580660833,0.666298082
1.825,0.0271527703,-0.430979443
1.8275,-0.936302586,-0.683075352
1.83,-0.918698381,-0.141367486
1.8325,0.933073671,0.593442723
1.835,1.53297365,0.278164641
1.8375,0.93653456,-0.347253322
1.84,-1.25795505,-0.566315043
1.8425,-1.49463139,-0.555690087
1.845,-0.732542609,-0.155292673
1.8475,1.65029899,0.798648098
1.85,2.15950712,0.0819136922
1.8525,0.337613295,-0.474098808
1.855,-1.46325216,0.248243802
1.8575,-1.50579147,0.744223212
1.86,-0.648874312,0.642624538
1.8625,0.843229141,-0.909417631
1.865,1.04660595,-0.851999509
1.8675,-0.553489898,0.679414323
1.87,-0.352333495,1.2109631
1.8725,-0.403844046,1.0736893
1.875,0.188759101,-1.11789707
1.8775,-0.13153439,-1.39403865
1.88,-0.106952644,-0.65663267
1.8825,0.281067975,1.71197815
1.885,0.795851471,1.87724541
1.8875,0.559425848,0.497472999
1.89,0.349114273,-1.11000792
1.8925,-0.703839842,-1.66751102
1.895,-0.851169672,-0.923407115
1.8975,0.230244057,0.15241868
1.9,1.40649128,0.930176069
1.9025,0.456534565,-0.211142709
1.905,-0.312337257,-0.0327530344
1.9075,-1.19277129,0.0902448578
1.91,-0.249374333,-0.0737624042
1.9125,0.918880833,-0.121807511
1.915,0.579074262,-0.208970109
1.9175,-0.571834094,0.131689202
1.92,-0.892942023,1.21768374
1.9225,-0.0304941526,0.362508159
1.925,0.944692253,0.542456619
1.9275,0.645354637,-0.452085052
1.93,-0.137701752,-1.192248
1.9325,-1.7208287,-0.123854173
1.935,-0.809740359,1.86022402
1.9375,0.873337845,0.651158294
1.94,1.67268339,-0.510713204
1.9425,0.0880082154,-1.46172223
1.945,-0.983928192,-0.0959481556
1.9475,-1.336234,1.31613889
1.95,0.183126853,0.93005753
1.9525,1.04989856,-0.964082116
1.955,1.08598025,-0.919302395
1.9575,-0.680530487,-0.250406475
1.96,-0.668494611,1.02336348
1.9625,-0.194714672,0.906689901
1.965,0.157348056,0.0953376684
1.9675,-0.0673279293,-1.06431408
1.97,-0.296182299,-0.402274057
1.9725,-0.0642515696,0.878793084
1.975,0.981255446,1.482209
1.9775,0.263760982,0.331833909
1.98,-0.516459368,-0.824990323
1.9825,-1.16591071,-1.41179571
1.985,-0.701271459,0.10091777
1.9875,1.04320148,1.41590433
1.99,1.66000404,0.948521636
1.9925,0.422206563,-0.617019134
1.995,-1.9709836,-0.332033584
1.9975,-1.88988812,0.246706643
2,0.402004678,-0.0125558134
2.0025,1.94324468,-0.18190825
2.005,1.38503303,-0.460490125
2.0075,-0.346833762,-0.0967659902
2.01,-1.78654161,1.28058333
2.0125,-1.34185135,0.374439456
2.015,0.265641191,-0.802503073
2.0175,0.896497869,-1.22214472
2.02,0.807149954,-0.415959833
2.0225,-0.608146298,0.803107711
2.025,-1.00250163,1.89909669
2.0275,-0.00899226439,0.840301689
2.03,0.35484092,-1.79786952
2.0325,0.0240328927,-2.12066147
2.035,-0.29874438,0.514858348
2.0375,0.282356519,2.25722684
2.04,0.912336826,1.53508875
2.0425,0.312477928,-0.183510625
2.045,-1.30770178,-1.4755674
2.0475,-1.25698221,-1.8395333
2.05,0.366558774,-0.110834882
2.0525,0.923356354,1.12718375
2.055,1.50746974,0.360597994
2.0575,-0.490206615,-0.630791394
2.06,-1.44233344,-1.358015
2.0625,-0.890876782,-0.29669802
2.065,0.736971224,0.480647103
2.0675,1.83345706,0.176801579
2.07,0.65191169,-0.210219926
2.0725,-1.33541825,0.270285377
2.075,-1.78421658,1.58200277
2.0775,0.072904037,0.0801109173
2.08,1.50301351,-1.66544282
2.0825,1.11959873,-1.00020755
2.085,0.154644716,1.07039618
2.0875,-1.2375695,0.877676932
2.09,0.0958254481,1.31537599
2.0925,0.432456448,-0.34373373
2.095,0.884648421,-1.30237614
2.0975,-0.144351066,-1.108348
2.1,-0.652973781,0.355401422
2.1025,-0.191798842,2.12342064
2.105,0.685732752,0.543660727
2.1075,0.461138841,-1.02835435
2.11,-0.374045895,-1.26411803
2.1125,-0.819833191,0.21872073
2.115,0.399050031,2.08912229
2.1175,1.03341521,1.82399779
2.12,0.503516616,-0.101065466
2.1225,-0.410533976,-1.43649721
2.125,-0.828729102,0.194365464
2.1275,-0.181674732,0.468134657
2.13,0.764114273,0.825540667
2.1325,1.09237887,0.172605438
2.135,-0.405128589,-0.176460438
2.1375,-1.04073368,-0.0854609014
2.14,-0.0270658807,0.130945822
2.1425,0.873013693,0.641648671
2.145,1.02910931,-0.288944615
2.1475,0.419467184,-1.2208938
2.15,-0.951622121,0.450703595
2.1525,-0.732365026,0.914692189
2.155,0.448423325,0.222884052
2.1575,1.15521747,-0.563640755
2.16,-0.12112093,-0.500904717
2.1625,-0.911797503,0.100761532
2.165,-0.791351854,0.547476861
2.1675,-0.367176643,1.07652129
2.17,0.71726489,-0.54560058
2.1725,0.560497777,-0.592447265
2.175,-0.0564271293,0.573111135
2.1775,-0.891180969,0.397556906
2.18,-0.0834693902,0.787226741
2.1825,0.607740459,0.6324692
2.185,0.151504963,-0.874829611
2.1875,-0.14034048,-0.620217701
2.19,-1.41442194,0.222305192
2.1925,-0.0795286514,1.06453012
2.195,1.13692312,-0.0997921205
2.1975,0.632819588,-0.906745042
2.2,-0.55503771,-1.38580749
2.2025,-0.921892176,-0.071729377
2.205,0.0569617465,1.3634785
2.2075,0.76329608,0.224770083
2.21,0.755136845,-0.331202952
2.2125,-0.286147057,-0.720749454
2.215,-1.10116725,0.0663133596
2.2175,0.132836341,0.223256709
2.22,0.498274477,-0.212398881
2.2225,0.942707334,0.394689214
2.225,-0.250743413,-0.967195572
2.2275,-1.0648628,0.34321166
2.23,-0.615732388,1.47203992
2.2325,0.756097126,0.974777082
2.235,0.900817155,-0.463944128
2.2375,-0.331619472,-0.964417966
2.24,-1.46236837,0.325228815
2.2425,-0.390703033,0.820054578
2.245,0.47496152,1.2473342
2.2475,0.910509128,0.199460252
2.25,0.404671875,-1.5364046
2.2525,-0.769225431,0.078494571
2.255,-0.432829451,0.340182444
2.2575,0.466296462,0.450885565
2.26,1.09251134,-0.550937577
2.2625,0.226073802,-1.13903724
2.265,-0.972398624,-0.458585984
2.2675,-0.468950458,0.986711782
2.27,0.103612487,1.30500523
2.2725,1.02557383,-0.114516183
2.275,0.494805342,-1.15476166
2.2775,-1.04538446,-0.29543875
2.28,-0.684961355,0.49629198
2.2825,0.734404844,0.830832577
2.285,1.17273613,0.378964262
2.2875,0.753859314,-1.20702422
2.29,-0.649369588,-0.369531581
2.2925,-1.05159515,0.218623464
2.295,0.143194295,0.906407951
2.2975,1.25473603,0.288485603
2.3,0.725648301,-0.423734539
2.3025,-0.536370584,-0.970268799
2.305,-1.40515502,-0.262470899
2.3075,-0.332214746,1.22702757
2.31,0.686004748,-0.0370516084
2.3125,0.575590849,-1.113565
2.315,-0.391892909,-1.02517979
2.3175,-1.05861142,0.235829591
2.32,-0.572941443,1.63966454
2.3225,0.435166394,0.917377493
2.325,0.894460086,-0.733797379
2.3275,0.283759554,-0.925954647
2.33,-0.749550396,-0.00113884218
2.3325,-0.341010842,0.528593129
2.335,0.162588612,1.1095202
2.3375,0.0233989096,-0.508191492
2.34,-0.158181036,-1.17037059
2.3425,-0.781331086,-0.529644573
2.345,0.632171871,0.108493261
2.3475,1.07867748,0.180373231
2.35,0.335210027,-0.0950031592
2.3525,-0.530369887,-0.80331514
2.355,-1.26304778,-0.304700988
2.3575,0.246908368,0.764453377
2.36,1.47792056,0.547418951
2.3625,1.22015611,0.153763611
2.365,-0.515078884,-0.459867771
2.3675,-1.40725303,-0.25256225
2.37,-0.837076439,0.219568857
2.3725,0.794588524,-0.0721988206
2.375,2.3670116,0.124291133
2.3775,0.441289665,-0.532085611
2.38,-1.96044332,1.17887147
2.3825,-1.67634763,0.909573036
2.385,-0.462597906,0.25511124
2.3875,1.94065899,-0.324647666
2.39,1.55022983,-1.16327208
2.3925,-0.301048938,0.867476762
2.395,-1.74228028,1.54867754
2.3975,-1.04860042,0.550376822
2.4,0.830628873,-0.592566388
2.4025,1.07149325,-1.28000214
2.405,0.673821529,-0.674792633
2.4075,-1.33290036,1.39697902
2.41,-1.14184354,2.20571774
2.4125,-0.403963207,-0.0191348746
2.415,1.02308192,-2.04342563
2.4175,0.125356823,-1.40156968
2.42,-0.338255037,-0.533356459
2.4225,0.235266048,2.08570046
2.425,-0.16939356,1.31099693
2.4275,0.480085482,-0.911444931
2.43,-0.172755243,-2.09655118
2.4325,-0.363139472,-1.28220967
2.435,0.597423462,0.894507471
2.4375,1.35311448,0.812536722
2.44,0.0507705573,0.114830596
2.4425,-0.782453145,-1.75138832
2.445,-0.933868654,-0.846979371
2.4475,0.13058729,-0.0623092492
2.45,1.78948925,1.35254004
2.4525,1.01442929,0.865635964
2.455,-1.06392104,0.0332370665
2.4575,-1.64171914,0.397545341
2.46,-0.743687995,0.244640113
2.4625,1.41352877,0.653669176
2.465,2.08094344,-0.585463441
2.4675,-0.156513217,-0.107948814
2.47,-1.19474065,0.82720786
2.4725,-0.77588692,0.724757171
2.475,0.391340695,0.176824977
2.4775,1.71964072,-0.227897975
2.48,0.645884616,-0.980981768
2.4825,-1.24370265,0.499045727
2.485,-1.52910031,1.6608431
2.4875,0.00520619214,0.76027466
2.49,0.987451356,-1.39808438
2.4925,0.745521572,-2.00001638
2.495,-0.796678414,-0.696402231
2.4975,-1.33278464,-0.0477561122
"""]
if __name__ == "__main__":
    main()
