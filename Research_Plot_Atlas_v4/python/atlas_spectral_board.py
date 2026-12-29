"""波形、频谱与时频联图  /  Waveform and spectrogram   ·   spectral_board
关联原始波形、短时频谱与整段频谱
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_spectral_board.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   tide   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   wash   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   balance   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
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
        "palette": "tide",
        "rows": 1000,
        "cols": 3,
        "seed": 561111697,
    },
    {
        "name": "中频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "wash",
        "rows": 1000,
        "cols": 3,
        "seed": 947434283,
    },
    {
        "name": "高频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "balance",
        "rows": 1000,
        "cols": 3,
        "seed": 1333756861,
    },
]
KEY = "spectral_board"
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
0,0.109983236,-1.12133521
0.0025,0.529097271,-1.10961042
0.005,0.961507158,-0.527307038
0.0075,1.22457617,-0.535886615
0.01,1.35503411,-1.01006182
0.0125,1.11317604,-1.18732896
0.015,1.02310351,-0.752932371
0.0175,0.891215854,-0.163522256
0.02,0.441168474,1.06826064
0.0225,0.21458308,1.04376436
0.025,-0.27925044,0.87058062
0.0275,-0.401768457,1.30524989
0.03,-0.499528081,1.21803806
0.0325,-0.522801105,0.81065408
0.035,-0.263356852,0.808107485
0.0375,0.0547973059,0.471558488
0.04,0.264860836,0.544300691
0.0425,0.491818646,-0.623288603
0.045,0.8007869,-0.751320236
0.0475,0.627552431,-0.521946894
0.05,0.491242179,-0.571704696
0.0525,0.242480687,-0.389953765
0.055,-0.095522593,-0.273538353
0.0575,-0.451081732,0.30075635
0.06,-0.784123406,0.427019963
0.0625,-1.21344544,0.896149402
0.065,-1.38802908,0.344621395
0.0675,-1.33014889,1.39892466
0.07,-1.20858619,0.574702694
0.0725,-0.998250193,-0.18787676
0.075,-0.455119942,-0.231199819
0.0775,0.183950681,-0.901592284
0.08,0.561562091,-1.55858674
0.0825,1.00118143,-1.22275125
0.085,1.41566459,-1.39550272
0.0875,1.41926806,-1.21212717
0.09,1.31169056,-1.95535355
0.0925,1.0335907,-0.631506585
0.095,0.610473873,0.0745457813
0.0975,0.291941287,0.0688831725
0.1,-0.178172108,1.13990561
0.1025,-0.39694443,1.62686226
0.105,-0.662099076,1.12857638
0.1075,-0.776081258,0.963934572
0.11,-0.637099665,1.03786003
0.1125,-0.507343711,0.114758208
0.115,-0.159347021,0.479899998
0.1175,0.0488737204,-0.730261678
0.12,0.284158613,-0.744133108
0.1225,0.536153906,-1.15802666
0.125,0.501171302,-0.363185794
0.1275,0.408202578,-0.521147581
0.13,0.152194158,-0.486010873
0.1325,-0.0344725699,0.368189262
0.135,-0.644326915,0.501968765
0.1375,-0.794545146,0.771418806
0.14,-0.985243942,0.557155613
0.1425,-1.03410608,0.0802393188
0.145,-1.0742848,0.704074683
0.1475,-0.706714674,1.02790206
0.15,-0.39103904,0.210291471
0.1525,0.133686851,-0.834949462
0.155,0.844038058,-0.799701867
0.1575,0.864978927,-0.969098917
0.16,1.2909773,-1.16334907
0.1625,1.58930444,-1.12323637
0.165,1.41959446,-0.247207729
0.1675,1.3194472,0.130137252
0.17,1.02665135,0.0691299923
0.1725,0.322575405,0.398481661
0.175,-0.252782845,1.36518505
0.1775,-0.527227204,1.40298047
0.18,-0.988709262,1.44396406
0.1825,-1.26117633,1.59215729
0.185,-1.38913205,1.21335489
0.1875,-1.29537768,1.1908783
0.19,-0.915100078,0.441078792
0.1925,-0.454763914,-0.322665173
0.195,-0.132817137,-0.45403937
0.1975,0.199188711,-1.40307678
0.2,0.530986206,-1.54442921
0.2025,0.731254693,-0.98256867
0.205,0.600584005,-0.709778742
0.2075,0.691503102,-1.30467451
0.21,0.475333252,-0.399940122
0.2125,0.156215579,-0.38733679
0.215,-0.068158373,0.26766782
0.2175,-0.285186043,0.229065307
0.22,-0.504769099,0.892385307
0.2225,-0.474797202,0.497165438
0.225,-0.233350594,0.234943123
0.2275,0.0847190561,0.763680203
0.23,0.0567133754,0.513948415
0.2325,0.658281653,-0.898963387
0.235,0.585291588,0.0370147543
0.2375,0.788202973,-0.51386689
0.24,0.754142314,-0.876585596
0.2425,0.551295401,-0.20020515
0.245,0.24636852,-0.117846302
0.2475,-0.27696497,-0.0691338748
0.25,-0.601411592,0.6966632
0.2525,-0.845168445,0.335448527
0.255,-1.22636035,0.808065892
0.2575,-1.25294824,1.17419582
0.26,-1.1804217,0.35998918
0.2625,-0.940419509,0.200608547
0.265,-0.824020627,-0.152943048
0.2675,0.0205056542,-0.352924827
0.27,0.534319824,-0.80445538
0.2725,1.11267774,-0.868537326
0.275,1.32796263,-0.822925496
0.2775,1.48828077,-1.22899997
0.28,1.56651892,-0.860586211
0.2825,1.30967942,-0.412741313
0.285,0.84017593,-0.0265314061
0.2875,0.291616294,-0.00765010232
0.29,-0.00941544045,1.66658301
0.2925,-0.605011261,1.3260534
0.295,-1.10310399,1.40154944
0.2975,-1.53818703,1.85224915
0.3,-1.40519377,1.74802253
0.3025,-1.34722107,0.65140363
0.305,-0.970789262,0.416341041
0.3075,-0.678169076,-0.238759349
0.31,0.0929858011,-0.546016235
0.3125,0.444577116,-1.27290396
0.315,0.905145369,-1.19504399
0.3175,1.00343421,-0.948651042
0.32,1.02967425,-1.34785507
0.3225,0.952452518,-0.828364987
0.325,0.829828229,-0.45042582
0.3275,0.307896364,-0.114014332
0.33,0.0919183401,0.255532823
0.3325,-0.208022411,1.37550402
0.335,-0.441280116,0.632213808
0.3375,-0.717923629,0.809309952
0.34,-0.715560611,0.5847248
0.3425,-0.64325025,1.08926315
0.345,-0.482683434,0.95673075
0.3475,-0.252079815,0.259715601
0.35,0.162259095,-0.326584495
0.3525,0.216739527,-1.01248633
0.355,0.347043178,-0.699893229
0.3575,0.466987106,-0.370375803
0.36,0.419326636,-0.880362785
0.3625,0.174287339,-0.0179337436
0.365,-0.00374149749,-0.101964208
0.3675,-0.0461891019,-0.0500866927
0.37,-0.382588764,0.90783785
0.3725,-0.431225256,0.00591907388
0.375,-0.558090484,0.0828820158
0.3775,-0.275499461,0.003439651
0.38,-0.137714402,0.898896208
0.3825,0.205158482,-0.1102539
0.385,0.343923493,0.199317874
0.3875,0.59965535,-0.721756705
0.39,0.670623204,-0.260076313
0.3925,0.844327005,-0.364833913
0.395,0.632818512,-0.0598123373
0.3975,0.400661011,0.0754167008
0.4,0.106066047,-0.0482256644
0.4025,-0.268056029,0.408254226
0.405,-0.573705626,1.0477956
0.4075,-0.864133453,0.478615766
0.41,-1.13287809,1.05423731
0.4125,-0.901039161,0.611418402
0.415,-0.706951744,0.400963528
0.4175,-0.608064219,0.333296293
0.42,-0.154766203,-0.776577221
0.4225,0.387600216,-0.812037649
0.425,0.939972868,-0.65909672
0.4275,1.22548567,-1.3918598
0.43,1.34459151,-0.755709427
0.4325,1.17010671,-0.828302155
0.435,1.04559438,-0.439868302
0.4375,0.497613803,-0.742820423
0.44,0.100180737,0.502722942
0.4425,-0.494602148,1.26661591
0.445,-1.08629465,0.649635572
0.4475,-1.11261377,1.62238737
0.45,-1.39054405,1.54237948
0.4525,-1.48013975,1.30255523
0.455,-1.1333759,-0.05617882
0.4575,-0.688514018,-0.175525749
0.46,-0.0146498118,-0.642083453
0.4625,0.581281146,-0.90465676
0.465,1.06118452,-1.22723174
0.4675,1.38594157,-1.22786865
0.47,1.61973423,-1.90412599
0.4725,1.4911199,-1.35461288
0.475,1.19375905,-0.946438051
0.4775,0.524501486,0.129070079
0.48,-0.0958944357,0.230702888
0.4825,-0.517329256,1.42475187
0.485,-0.859049262,0.941820517
0.4875,-1.34558777,1.71630422
0.49,-1.37798207,1.90767702
0.4925,-1.41100872,1.26749284
0.495,-1.1813558,0.618587435
0.4975,-0.60634757,-0.804180315
0.5,-0.0109584563,-0.283063588
0.5025,0.536570059,-1.09389926
0.505,0.9772067,-1.44671536
0.5075,1.34861839,-1.49681129
0.51,1.49612751,-1.13642865
0.5125,1.31418027,-1.37645025
0.515,1.12841138,-0.297397121
0.5175,0.555150062,-0.0311221534
0.52,-0.0280633593,0.259999235
0.5225,-0.763398832,0.836341085
0.525,-1.12015561,1.38521118
0.5275,-1.55033856,1.28344775
0.53,-1.64363253,0.960376247
0.5325,-1.2667391,0.806664882
0.535,-0.933559714,0.97968805
0.5375,-0.347366027,-0.240348866
0.54,0.144124177,-1.58730533
0.5425,0.780507344,-1.3093832
0.545,1.15781675,-1.64113059
0.5475,1.52094148,-1.53760928
0.55,1.49046494,-1.10010106
0.5525,1.21713922,-0.791673523
0.555,0.963520383,-0.622715557
0.5575,0.390846675,0.0555565336
0.56,-0.206871698,-0.16213813
0.5625,-1.06956503,1.07222868
0.565,-1.38253321,1.72313509
0.5675,-1.42858344,1.67430157
0.57,-1.38689516,0.845587882
0.5725,-1.13274526,1.32701241
0.575,-0.707675943,-0.181373582
0.5775,-0.154194185,-0.462499969
0.58,0.496795334,-1.12937498
0.5825,0.951416507,-1.52168973
0.585,1.31716077,-1.52490069
0.5875,1.56111295,-1.1758449
0.59,1.26680858,-1.614307
0.5925,0.905832456,-0.434854101
0.595,0.59704147,-0.427072064
0.5975,0.0065201813,0.964068235
0.6,-0.561146719,0.602279803
0.6025,-1.29168864,1.00984323
0.605,-1.35414466,2.1518851
0.6075,-1.51218227,1.412383
0.61,-1.29149148,0.988969745
0.6125,-0.975767377,1.01616308
0.615,-0.308359069,-0.217793247
0.6175,0.119916204,-0.778512301
0.62,0.848697873,-1.06046434
0.6225,1.26722319,-1.33513115
0.625,1.59622962,-1.69971934
0.6275,1.55884947,-1.72437172
0.63,1.15275319,-1.03830519
0.6325,0.776939334,0.135326206
0.635,0.0659050872,0.421583567
0.6375,-0.502873699,0.91144651
0.64,-0.983824991,1.13459759
0.6425,-1.32980269,1.26358132
0.645,-1.47966749,1.70917922
0.6475,-1.42108672,1.60988594
0.65,-1.09934316,1.14926922
0.6525,-0.460771991,-0.237899922
0.655,0.326268948,-0.607304588
0.6575,0.807028387,-0.58383259
0.66,1.35535018,-1.84251667
0.6625,1.59063806,-2.02028992
0.665,1.5489898,-1.51690102
0.6675,1.29533635,-0.87548356
0.67,0.809501795,-1.24042566
0.6725,0.12337874,0.616897304
0.675,-0.454359036,0.476570588
0.6775,-1.01609863,1.6230473
0.68,-1.32460221,1.66381899
0.6825,-1.50650774,1.77535371
0.685,-1.36986215,1.52728816
0.6875,-1.07502177,0.812070721
0.69,-0.355849727,-0.16006771
0.6925,0.429420155,0.220592553
0.695,0.939186406,-1.07849563
0.6975,1.24116287,-1.5480366
0.7,1.79037316,-1.52797028
0.7025,1.26683765,-1.19036631
0.705,1.15657152,-0.882206181
0.7075,0.705141736,-0.336376809
0.71,-0.193140167,0.184338541
0.7125,-0.532740816,1.0382904
0.715,-1.07262302,1.19683567
0.7175,-1.39355988,1.91662365
0.72,-1.44069141,0.776943155
0.7225,-1.13855517,0.947922175
0.725,-0.795742527,0.592189869
0.7275,-0.285860599,-0.775988424
0.73,0.263534433,-0.29977025
0.7325,0.771031632,-0.82594761
0.735,1.07292798,-1.71076714
0.7375,1.22913052,-1.21821236
0.74,1.18944574,-1.42461964
0.7425,0.871266848,-0.186275931
0.745,0.386466739,-0.677371009
0.7475,-0.0694191517,0.348357053
0.75,-0.388644343,1.10620549
0.7525,-0.753630815,1.27407633
0.755,-1.19223006,1.36456108
0.7575,-0.986316391,0.80060649
0.76,-0.838273408,0.751799202
0.7625,-0.372973393,0.276577103
0.765,-0.224522589,-0.662516504
0.7675,0.277131344,-0.886833914
0.77,0.538548671,-0.754733653
0.7725,0.765465514,-0.930163106
0.775,0.793975839,-0.633047795
0.7775,0.804363301,-1.22473635
0.78,0.525235786,-0.707799676
0.7825,0.189403517,0.0123199642
0.785,0.0702177859,0.0520698135
0.7875,-0.136312433,0.67466537
0.79,-0.316456558,1.21753459
0.7925,-0.529155963,0.708068467
0.795,-0.377940269,0.151785411
0.7975,-0.673052789,-0.0326263551
0.8,-0.370442198,-0.0294355042
0.8025,-0.397842244,-0.33831134
0.805,-0.195517133,0.450775192
0.8075,-0.0646342859,-0.00343381073
0.81,0.0946619827,-1.15656618
0.8125,0.243683089,-0.0155296096
0.815,0.459142488,-1.0036742
0.8175,0.463874616,-0.828265541
0.82,0.747428386,-0.883723376
0.8225,0.682855329,-0.0473070705
0.825,0.491209522,0.00329700292
0.8275,0.291684201,0.0568992465
0.83,0.157135783,-0.0584991934
0.8325,-0.350229111,0.296526531
0.835,-0.663502832,-0.172571369
0.8375,-0.869471359,1.29207164
0.84,-0.909152158,0.728061096
0.8425,-0.920299199,0.230392511
0.845,-0.695751248,0.764225067
0.8475,-0.262715598,-0.376319047
0.85,0.258741748,-0.110821952
0.8525,0.841027287,-0.41455243
0.855,1.07365914,-0.783320688
0.8575,1.21284512,-1.04323215
0.86,1.32795005,-1.06509951
0.8625,1.07485526,-0.9412497
0.865,0.533442944,0.113558704
0.8675,-0.145297094,0.0165346942
0.87,-0.763393663,0.946700172
0.8725,-1.31150614,1.50551509
0.875,-1.41708082,1.11658549
0.8775,-1.3955253,1.36598115
0.88,-1.09790395,1.53735517
0.8825,-0.635612959,0.664867133
0.885,0.188548219,-0.136191809
0.8875,0.790783118,-0.908685518
0.89,1.34310595,-1.14429417
0.8925,1.49854828,-1.99842052
0.895,1.38754737,-1.57272687
0.8975,1.11024233,-1.18196198
0.9,0.432766133,-0.54755598
0.9025,0.00604809809,0.309131043
0.905,-0.764194219,0.593539888
0.9075,-1.155414,1.00855703
0.91,-1.27901518,1.54312165
0.9125,-1.07434994,1.32563689
0.915,-0.679395956,1.41669582
0.9175,-0.422757531,0.147545123
0.92,-0.0676981684,-0.117386936
0.9225,0.532488325,-0.982361788
0.925,0.63020186,-1.25878645
0.9275,0.792093245,-0.949396976
0.93,0.788798766,-0.883383926
0.9325,0.487062056,-0.329163799
0.935,0.469801789,-0.621416727
0.9375,0.0883766846,0.586944661
0.94,0.125939356,0.911218537
0.9425,-0.284191801,0.670293572
0.945,-0.352565742,0.797060671
0.9475,-0.369975373,1.22175149
0.95,-0.22455113,0.754523263
0.9525,-0.607234161,0.520857437
0.955,-0.634413159,0.330887606
0.9575,-0.596019679,0.0882074064
0.96,-0.454069394,-0.26528024
0.9625,-0.288060674,-0.541504926
0.965,0.0622189427,-0.585959897
0.9675,0.34574599,-0.138428174
0.97,0.854704057,-0.780070881
0.9725,0.914319986,-0.651158173
0.975,1.03229816,-0.478706328
0.9775,0.984676673,0.0659322367
0.98,0.666502826,-0.2177822
0.9825,0.291327406,-0.343624288
0.985,-0.484171683,0.0511354799
0.9875,-1.05353741,0.811227713
0.99,-1.23234116,0.775993845
0.9925,-1.53782537,0.456482339
0.995,-1.31500619,0.497203294
0.9975,-0.658037645,1.1355829
1,-0.000488347911,0.203812916
1.0025,0.559822843,-0.384602598
1.005,1.18807018,-0.815431683
1.0075,1.41753687,-1.32488532
1.01,1.30351578,-1.77015295
1.0125,1.2266854,-1.63263444
1.015,0.522410629,-0.25695304
1.0175,-0.0161067516,0.212959595
1.02,-0.561252761,1.25622044
1.0225,-1.03748527,1.04224181
1.025,-0.954849878,1.20512123
1.0275,-0.93492699,2.13268128
1.03,-0.594366062,0.833852069
1.0325,-0.296841196,0.191032288
1.035,-0.0459946163,0.0658996534
1.0375,0.230482844,-0.69764711
1.04,0.430484571,-1.40443143
1.0425,0.371804358,-0.819914568
1.045,0.381666727,-0.590086513
1.0475,0.555328407,-0.418835658
1.05,0.383220697,-0.931487873
1.0525,0.342610976,-0.130921662
1.055,0.414894498,0.246477449
1.0575,0.427377823,0.506872459
1.06,0.113662541,0.928883559
1.0625,-0.363377963,0.306835135
1.065,-0.537064175,0.590995953
1.0675,-0.953994272,-0.242401686
1.07,-0.968956862,-0.0549384298
1.0725,-1.1375061,0.810014066
1.075,-0.970491645,0.782947386
1.0775,-0.207939726,0.0955631441
1.08,0.364007278,0.372043384
1.0825,0.862460568,-0.514829148
1.085,1.43029765,-1.35563378
1.0875,1.48685885,-1.10390433
1.09,1.26217145,-1.46167779
1.0925,0.622568957,-0.733824371
1.095,0.103735,-0.344989428
1.0975,-0.594688512,0.619519112
1.1,-1.00806951,1.26628425
1.1025,-1.4270128,1.52791628
1.105,-1.28879987,1.4646477
1.1075,-0.983566152,1.47690923
1.11,-0.642725495,0.794211066
1.1125,0.172000339,0.310873774
1.115,0.398884546,-0.224843059
1.1175,0.678982285,-1.2751858
1.12,0.833993393,-1.6658898
1.1225,0.528617944,-1.65022195
1.125,0.412970231,-0.518272835
1.1275,0.430311421,-0.675259493
1.13,0.222760347,0.367364605
1.1325,0.279693767,0.556141028
1.135,0.177581725,0.79499533
1.1375,0.189093908,1.23478767
1.14,-0.284573472,0.442678329
1.1425,-0.554554246,0.0894406125
1.145,-0.865293433,0.339087438
1.1475,-1.19195812,0.464871685
1.15,-0.926463719,0.0805868845
1.1525,-0.806982287,0.398572765
1.155,-0.182999822,-0.28210462
1.1575,0.419211527,-0.533464126
1.16,1.08946209,-0.286158165
1.1625,1.39900903,-1.2289428
1.165,1.67915242,-1.03221617
1.1675,1.18491701,-0.5524883
1.17,0.699465347,-0.764301287
1.1725,-0.139661506,-0.360496975
1.175,-0.669414645,0.763763406
1.1775,-1.28876597,1.19465588
1.18,-1.28001626,1.09683825
1.1825,-1.14254047,1.89275818
1.185,-0.80746649,0.983507372
1.1875,-0.341437539,0.764806371
1.19,0.299802038,-0.840295739
1.1925,0.468584228,-0.560079133
1.195,0.468648039,-1.30474802
1.1975,0.530282968,-1.11082033
1.2,0.42016597,-1.44953761
1.2025,0.349866539,-0.96656885
1.205,0.387560909,-0.480089224
1.2075,0.54757995,0.44849765
1.21,0.485602231,0.617175249
1.2125,0.421255375,-0.046977297
1.215,-0.0933558229,1.16511995
1.2175,-0.500215122,0.312032225
1.22,-0.927463513,0.5202175
1.2225,-1.22569636,0.532806706
1.225,-1.29397761,0.283481596
1.2275,-1.02174965,1.35574081
1.23,-0.435424361,0.54129454
1.2325,0.403932774,-0.0244695292
1.235,0.921174136,-0.548568293
1.2375,1.50772583,-1.39050355
1.24,1.561959,-1.30268579
1.2425,1.09493283,-0.946622764
1.245,0.570913718,-1.14133833
1.2475,-0.162398788,-0.863805531
1.25,-0.665222379,-0.320008943
1.2525,-0.85457752,0.327404474
1.255,-0.730093743,1.94920555
1.2575,-0.752110754,1.80950768
1.26,-0.573577546,0.749698002
1.2625,-0.289102685,0.0984690704
1.265,-0.356941226,-0.248311642
1.2675,-0.250157637,-0.947723183
1.27,-0.107227422,-1.00420186
1.2725,-0.0510295494,0.0876947144
1.275,0.197087462,-0.930050532
1.2775,0.789603265,-1.00033212
1.28,0.975321182,-0.0325877148
1.2825,1.00939396,-0.23530317
1.285,0.982295501,-0.341973248
1.2875,0.76963209,-0.26904109
1.29,-0.106206046,-0.1847827
1.2925,-0.875929796,0.161378219
1.295,-1.360016,0.629826567
1.2975,-1.55378337,0.455715348
1.3,-1.32682297,0.792692627
1.3025,-0.819273649,1.29186416
1.305,-0.265055345,0.507410803
1.3075,0.482718493,0.34490912
1.31,0.68542855,-0.358757147
1.3125,1.09998578,-1.47172373
1.315,0.762745245,-1.27305479
1.3175,0.660226505,-1.38615097
1.32,0.403455894,-0.969356708
1.3225,0.248319147,0.15406964
1.325,0.106321954,0.694235151
1.3275,0.0821391119,0.163047136
1.33,0.155911026,0.933329196
1.3325,-0.217652103,1.56159387
1.335,-0.596295771,0.777462517
1.3375,-1.11002604,0.339965303
1.34,-1.17170563,0.403162638
1.3425,-1.12194096,0.220740759
1.345,-0.676213093,0.487063874
1.3475,0.0947735923,-0.0352161378
1.35,0.786738214,0.132229626
1.3525,1.34641338,-0.828510098
1.355,1.52122756,-1.31565475
1.3575,1.36073996,-0.97033293
1.36,0.584472655,-1.39935544
1.3625,0.106372852,-0.867365397
1.365,-0.582851305,-0.00291928821
1.3675,-0.803869071,0.513422947
1.37,-0.839315237,1.55573604
1.3725,-0.60497412,1.93653836
1.375,-0.582398286,1.27766946
1.3775,-0.482444075,0.529337814
1.38,-0.424423196,-0.627476531
1.3825,-0.411680926,-0.0568722351
1.385,-0.321316436,-0.392469343
1.3875,-0.130510444,-0.795539318
1.39,0.390692967,-1.16976174
1.3925,0.860816548,-0.253752592
1.395,1.33382288,-0.766958178
1.3975,1.15414656,-0.358243515
1.4,0.92110289,-0.465936933
1.4025,0.450604463,-0.602044439
1.405,-0.299464477,0.0241090623
1.4075,-1.03397156,0.629742995
1.41,-1.31009012,0.464357391
1.4125,-1.36950183,1.2076967
1.415,-0.974408788,1.33811561
1.4175,-0.324947764,0.669858163
1.42,-0.116570438,0.849375041
1.4225,0.229639542,0.0287944592
1.425,0.551908156,-0.968854527
1.4275,0.286445038,-1.04089213
1.43,0.429453049,-1.31324789
1.4325,0.374138384,-0.966894895
1.435,0.628427454,-0.153885737
1.4375,0.957191644,-0.48721368
1.44,0.790974478,0.375369859
1.4425,0.439969015,-0.114187508
1.445,0.0462867684,0.383200916
1.4475,-0.73907909,0.618392796
1.45,-1.46044805,0.317567443
1.4525,-1.67788848,0.679286527
1.455,-1.38853767,1.11658548
1.4575,-0.491568246,0.652325537
1.46,0.108554423,0.158235892
1.4625,0.80906769,-0.205445827
1.465,1.10875362,-1.35636851
1.4675,1.04160389,-1.52108312
1.47,0.767431662,-1.5740494
1.4725,0.386717003,-0.435128862
1.475,0.172514755,-0.307226405
1.4775,0.267159696,0.230981635
1.48,0.19173107,0.948487549
1.4825,0.23458199,1.46727389
1.485,-0.110814902,1.28063706
1.4875,-0.615971056,1.46500522
1.49,-1.24742993,0.166913499
1.4925,-1.34091091,0.502717094
1.495,-1.41929403,0.479970496
1.4975,-0.735496997,0.373935984
1.5,-0.0252829112,-0.00587719232
1.5025,0.674042527,0.121067743
1.505,1.3040879,-0.912151039
1.5075,1.39888477,-0.852348794
1.51,1.13337292,-1.40642892
1.5125,0.512678808,-1.30973299
1.515,0.0977711455,-0.87434266
1.5175,-0.0764112553,-0.0464845641
1.52,-0.279606857,0.795902412
1.5225,-0.221158696,1.34676241
1.525,-0.113552996,0.734481629
1.5275,-0.495475738,1.16402151
1.53,-0.708754483,0.514535834
1.5325,-1.11290846,-0.123173416
1.535,-0.791171785,-0.354184911
1.5375,-0.658333895,-0.458680887
1.54,-0.0963379156,-0.253331753
1.5425,0.74005367,0.0933398633
1.545,1.35811048,-0.442694345
1.5475,1.46546113,-0.994520083
1.55,1.13596337,-0.339857667
1.5525,0.5131532,-1.03195349
1.555,-0.108287358,-0.48267485
1.5575,-0.464093536,-0.107953143
1.56,-0.606060513,0.776194892
1.5625,-0.378129339,1.36123922
1.565,-0.445660656,1.11821816
1.5675,-0.598096154,1.30850808
1.57,-0.499733216,0.06562925
1.5725,-0.806467336,-0.225973089
1.575,-0.983182324,-0.721301659
1.5775,-0.317782209,-0.376447704
1.58,0.264848567,-0.564888148
1.5825,0.820293642,0.0140080027
1.585,1.49170895,-0.387587212
1.5875,1.6638884,-0.314608877
1.59,1.00952625,-0.920905682
1.5925,0.360470692,-0.784771167
1.595,-0.383345496,-0.356831267
1.5975,-0.680991069,0.133724262
1.6,-0.905147555,0.501052925
1.6025,-0.723751759,1.82037105
1.605,-0.589196218,2.18348838
1.6075,-0.352020272,1.74504877
1.61,-0.510930155,0.47907394
1.6125,-0.50919775,-0.488038397
1.615,-0.414961729,-1.01889165
1.6175,-0.174787839,-0.792516536
1.62,0.669292618,-0.952544469
1.6225,1.13976873,-0.134854269
1.625,1.50521113,-0.00576317062
1.6275,1.2402677,-0.502594947
1.63,0.997458763,-0.933184033
1.6325,0.194621907,-0.395473345
1.635,-0.80329972,0.149736898
1.6375,-0.868773116,1.36146087
1.64,-0.851217833,1.47843314
1.6425,-0.624168852,1.10376146
1.645,-0.542492716,1.98947431
1.6475,-0.376549385,1.33753181
1.65,-0.231549602,0.458751973
1.6525,-0.530986849,-0.817101722
1.655,-0.418445363,-1.64122386
1.6575,0.187866292,-0.57830052
1.66,0.858936174,-0.516478977
1.6625,1.28441899,-0.52402712
1.665,1.59021646,-0.316445187
1.6675,1.29326189,-0.0801867522
1.67,0.449814773,-0.640727175
1.6725,-0.367718254,-0.527389106
1.675,-0.943767384,0.0625271736
1.6775,-0.989428414,0.740495454
1.68,-0.695703681,1.35096888
1.6825,-0.336460088,2.28637646
1.685,-0.381860608,1.28148878
1.6875,-0.525927727,0.0343644671
1.69,-0.531941681,-0.776347685
1.6925,-0.538720768,-1.10147885
1.695,-0.110143716,-1.10125241
1.6975,0.713080161,-0.926309271
1.7,1.24052349,-0.286096403
1.7025,1.65931285,-0.197351144
1.705,1.36654271,-0.339547432
1.7075,0.792676942,-0.933444885
1.71,0.0479165204,-0.244111693
1.7125,-0.684749777,-0.036755664
1.715,-0.837582656,0.911794471
1.7175,-0.689287947,1.10403261
1.72,-0.519858496,1.47174093
1.7225,-0.190784728,1.77343425
1.725,-0.574791261,0.49955907
1.7275,-0.613460514,0.648321821
1.73,-0.595255274,-0.75377724
1.7325,-0.148842749,-0.706413833
1.735,0.508802027,-0.513418955
1.7375,1.07369878,-0.174240387
1.74,1.52740429,-0.0275465011
1.7425,1.50516735,-0.398283332
1.745,0.857406839,-0.636791281
1.7475,0.0817141734,-0.522188329
1.75,-0.626489064,-0.375011604
1.7525,-0.900446446,0.554687235
1.755,-0.751380669,0.435859304
1.7575,-0.496910306,1.54581266
1.76,-0.403873904,1.24446232
1.7625,-0.759756524,0.631942376
1.765,-0.776470133,0.27368747
1.7675,-0.853528064,-0.569879577
1.77,-0.320040899,-0.976282793
1.7725,0.38195093,-0.964919525
1.775,1.20859744,-0.169091579
1.7775,1.51198922,-0.687207405
1.78,1.26804908,-1.02570016
1.7825,0.77702926,-0.613868169
1.785,0.108712407,-0.365162581
1.7875,-0.370919815,-0.372903407
1.79,-0.691926573,0.378174726
1.7925,-0.344869749,1.05153671
1.795,-0.366471068,1.19733446
1.7975,-0.505234591,0.928817619
1.8,-0.882158725,0.802320372
1.8025,-1.11489069,0.266272627
1.805,-0.897123342,-0.0754929822
1.8075,-0.379635316,-0.628270312
1.81,0.456405896,-0.658760627
1.8125,1.24127049,-0.549620216
1.815,1.42279007,-0.331134616
1.8175,1.15768287,-0.751220533
1.82,0.590325629,-1.2936638
1.8225,0.0386081372,-0.689820457
1.825,-0.193666132,-0.345338168
1.8275,0.0123909055,0.138205765
1.83,0.0155794373,1.21205159
1.8325,-0.213389665,1.51060237
1.835,-0.640971397,1.24563034
1.8375,-1.13762192,0.784851477
1.84,-1.34787303,-0.236610628
1.8425,-0.862788578,-0.00151381376
1.845,-0.193441926,-0.354308475
1.8475,0.605906126,0.257695312
1.85,1.19440402,-0.733612025
1.8525,1.11860454,-0.549629535
1.855,0.649530046,-1.34597798
1.8575,0.448916934,-1.01822247
1.86,0.359740154,-1.28805171
1.8625,0.293136575,-0.103617037
1.865,0.455443085,0.908639554
1.8675,0.126530669,1.77182286
1.87,-0.420637548,0.984139766
1.8725,-1.06304836,1.09701468
1.875,-1.59179834,0.561711301
1.8775,-1.34302118,0.609307434
1.88,-0.669983114,0.794372426
1.8825,-0.0482080377,0.832460498
1.885,0.56313947,0.415758277
1.8875,0.799564107,-0.128862634
1.89,0.555763162,-0.357694162
1.8925,0.394330846,-1.38156816
1.895,0.435087935,-1.66515231
1.8975,0.677949712,-0.559891116
1.9,0.884062298,-0.0473911209
1.9025,0.753809732,0.453998277
1.905,0.135903763,0.466119085
1.9075,-0.812930204,0.24861084
1.91,-1.3648835,0.227449897
1.9125,-1.44511152,0.228508981
1.915,-0.969675793,0.376761134
1.9175,-0.439555871,1.41769218
1.92,-0.163091419,0.290897383
1.9225,0.093578692,-0.116322696
1.925,0.228931475,-1.42704157
1.9275,0.245827669,-1.34227435
1.93,0.45486751,-1.79020825
1.9325,1.17203951,-0.512774197
1.935,1.30439059,-0.479669637
1.9375,1.34435305,0.231152911
1.94,0.604380973,-0.434063276
1.9425,-0.358181289,0.68340156
1.945,-0.879561771,0.627525667
1.9475,-0.936586785,0.920286789
1.95,-0.97896759,1.60283336
1.9525,-0.50162788,1.34557316
1.955,-0.524299241,1.27813041
1.9575,-0.401327844,0.434213456
1.96,-0.602848018,-0.296763707
1.9625,-0.212182231,-1.35027349
1.965,0.323916408,-0.469229179
1.9675,0.880974296,-0.750066181
1.97,1.54958233,-1.32572439
1.9725,1.39469466,-1.17376658
1.975,0.87115239,0.383729575
1.9775,-0.00517603736,-0.914375667
1.98,-0.26715754,-0.481286268
1.9825,-0.290391802,0.196000709
1.985,-0.282327119,1.40820589
1.9875,-0.251571057,1.73696114
1.99,-0.669276119,1.31860221
1.9925,-1.22345338,1.31618783
1.995,-1.35179912,0.0313393145
1.9975,-0.980860067,-0.75353637
2,0.0967539989,-0.606611903
2.0025,0.772612511,-0.561056758
2.005,1.17549877,-0.352072702
2.0075,1.09497768,-0.754405951
2.01,0.650238781,-1.00232309
2.0125,0.213024416,-1.04888777
2.015,0.29042798,-1.07251602
2.0175,0.511136508,0.135006992
2.02,0.388001336,1.00595469
2.0225,-0.265537736,1.24053211
2.025,-0.848057309,1.19763159
2.0275,-1.30050362,0.68009531
2.03,-1.50890882,0.139227054
2.0325,-0.828100928,0.107817123
2.035,-0.224444922,0.700374614
2.0375,0.39974697,0.555866495
2.04,0.533898831,-0.838487343
2.0425,0.4277644,-1.05495756
2.045,0.301771366,-1.28878192
2.0475,0.537630592,-1.61930114
2.05,1.06376572,-1.31526229
2.0525,1.18388277,-0.713364578
2.055,0.779095933,0.197528432
2.0575,0.0064718312,1.20217371
2.06,-0.721736961,-0.143239104
2.0625,-1.20288486,0.627091085
2.065,-1.03216082,0.732824525
2.0675,-0.887602156,1.4042746
2.07,-0.232072637,1.1348814
2.0725,-0.207344258,0.995680308
2.075,-0.503471322,-0.222792395
2.0775,-0.420140858,-0.997953538
2.08,0.199769874,-1.10815021
2.0825,0.686687449,-1.26011729
2.085,1.53351399,-1.06610379
2.0875,1.49992029,-0.761953435
2.09,0.932115716,0.105892639
2.0925,-0.00345321667,-0.47781401
2.095,-0.381607235,-0.190125064
2.0975,-0.416068604,0.0983909202
2.1,-0.162332513,1.08186843
2.1025,-0.177329988,1.36728222
2.105,-0.902500118,2.10270864
2.1075,-1.16321465,0.562444275
2.11,-1.38056766,-0.0127582848
2.1125,-0.797083308,-0.451595586
2.115,0.339403715,-0.396948236
2.1175,0.765970222,0.209098499
2.12,1.10727803,-0.275345304
2.1225,0.901797256,-0.477069655
2.125,0.3616304,-1.18844421
2.1275,0.515041267,-2.05510501
2.13,0.701584724,-0.420348617
2.1325,0.762527155,-0.154944685
2.135,0.562313855,0.627620578
2.1375,-0.372167932,0.774410457
2.14,-1.16603924,1.37299935
2.1425,-1.49555608,0.456761394
2.145,-1.31166457,0.411955919
2.1475,-0.629747894,0.508663178
2.15,-0.074069752,0.225105018
2.1525,0.00955055378,0.371101041
2.155,-0.079963437,-0.340079097
2.1575,0.0165540786,-1.55053795
2.16,0.431342071,-1.3781018
2.1625,1.14741884,-1.25429462
2.165,1.54286689,-0.683284269
2.1675,1.27609101,0.347043864
2.17,0.363837214,0.591067333
2.1725,-0.428658728,-0.41327515
2.175,-0.653936916,0.475341111
2.1775,-0.639092625,0.900612932
2.18,-0.243766564,0.747506473
2.1825,-0.637256653,1.30828951
2.185,-0.990168102,1.18755266
2.1875,-1.16260554,0.582116647
2.19,-0.838677561,-0.307397456
2.1925,0.0783147814,-1.05899757
2.195,0.917794189,-0.64284852
2.1975,1.22804247,-0.319729073
2.2,0.979113302,-0.71253672
2.2025,0.715682605,-0.646737354
2.205,0.426503461,-0.827887028
2.2075,0.413889075,-0.862286129
2.21,0.661670628,0.0876808656
2.2125,0.310114316,-0.0103635984
2.215,-0.400238282,1.10644453
2.2175,-1.27259997,1.02076142
2.22,-1.57838035,0.19268306
2.2225,-1.16526013,0.728528049
2.225,-0.40244727,0.471702649
2.2275,0.0890025447,0.576918586
2.23,0.11049166,0.134445916
2.2325,-0.122035958,0.375348792
2.235,0.00800380156,-1.01668324
2.2375,0.719944252,-1.50862649
2.24,1.40089579,-0.90052951
2.2425,1.27525777,-0.293743479
2.245,0.976240162,0.143046099
2.2475,0.0457765637,0.314987502
2.25,-0.407983187,-0.701856713
2.2525,-0.840506265,-0.272059261
2.255,-0.50635507,0.854785606
2.2575,-0.435340383,1.30361376
2.26,-0.734754872,0.849238877
2.2625,-1.14160766,1.31332713
2.265,-1.41815921,-0.0723607043
2.2675,-0.570307748,0.00514913593
2.27,0.382355575,-1.30967572
2.2725,0.990830442,-0.11318971
2.275,1.08019812,-0.131730424
2.2775,0.85465506,-0.575721775
2.28,0.379156236,-1.08230727
2.2825,0.544793709,-1.47308569
2.285,0.807099904,-0.459413222
2.2875,0.629923675,0.264870695
2.29,0.127734827,0.698254912
2.2925,-0.87355435,1.31402676
2.295,-1.29653192,0.774143355
2.2975,-1.38335444,0.113402935
2.3,-0.741670175,1.02340317
2.3025,-0.0402190134,0.575731281
2.305,-0.04870855,1.00306454
2.3075,-0.282957746,0.585566619
2.31,-0.187733666,-0.568069041
2.3125,0.601652972,-1.81416569
2.315,1.20507762,-1.66792864
2.3175,1.582069,-1.02440869
2.32,1.22315512,0.82348433
2.3225,0.344196211,-0.206675135
2.325,-0.0972810493,-0.0187977544
2.3275,-0.278628932,-0.0268169882
2.33,-0.0875237123,0.590306734
2.3325,-0.312955491,1.65107797
2.335,-0.711335255,1.35517709
2.3375,-1.36509496,1.39754495
2.34,-1.15597644,0.0987389756
2.3425,-0.832997565,-0.151689303
2.345,0.205366905,-0.352192587
2.3475,0.71061403,-0.581392805
2.35,0.674731491,-0.364452547
2.3525,0.459346198,-0.908935478
2.355,0.378035043,-1.09627636
2.3575,0.929819973,-0.754592596
2.36,1.15709478,-0.985156931
2.3625,0.975327504,0.425253166
2.365,0.174580763,1.3893544
2.3675,-0.833631937,1.38499511
2.37,-1.19868494,0.511737562
2.3725,-0.979714709,0.39288031
2.375,-0.54900939,0.888476921
2.3775,-0.399683331,1.15371496
2.38,-0.789281182,0.266185169
2.3825,-0.714638686,-0.379411764
2.385,-0.320690633,-0.82942147
2.3875,0.524595874,-1.23059677
2.39,1.23239293,-0.567389153
2.3925,1.20223061,-0.923850159
2.395,0.611687025,-0.16947305
2.3975,0.375648957,-0.509205591
2.4,0.293263324,-0.86303649
2.4025,0.338103684,-0.803910457
2.405,0.400294326,0.763935169
2.4075,-0.330776836,1.54061955
2.41,-1.29062807,1.36924949
2.4125,-1.58176545,0.587978449
2.415,-1.0314372,0.710042279
2.4175,-0.494222869,0.630082246
2.42,0.100401455,0.802420178
2.4225,-0.174340099,0.489924831
2.425,-0.131705736,-0.00225043085
2.4275,0.258062278,-1.24905014
2.43,0.983961889,-1.22875175
2.4325,1.45099361,-1.70601879
2.435,1.32291036,0.160905842
2.4375,0.487753752,0.0800561459
2.44,-0.0610615111,-0.398153665
2.4425,-0.268969057,-0.284078282
2.445,-0.280921839,0.377092127
2.4475,-0.0381686451,0.877881674
2.45,-0.689534741,1.54194602
2.4525,-1.35962582,1.22162026
2.455,-1.36066393,0.331730034
2.4575,-0.814232058,-0.571981146
2.46,0.058469213,-0.237673718
2.4625,0.613461641,-0.291449579
2.465,0.413080432,0.472049972
2.4675,0.428900925,-0.822609702
2.47,0.575755088,-1.33616453
2.4725,0.919498421,-1.77188302
2.475,1.42047262,-0.614688015
2.4775,1.00504038,-0.387190736
2.48,-0.0842234192,0.73587661
2.4825,-0.768293426,0.135264779
2.485,-0.875426408,0.185150473
2.4875,-0.393549373,0.0524518639
2.49,-0.475856988,0.626163297
2.4925,-0.777742911,1.48321727
2.495,-1.2233286,0.931442021
2.4975,-0.90229518,-0.00260525695
""",
"""Time,Input,Output
0,-0.0748066735,-0.827633152
0.0025,0.990190403,-0.513674713
0.005,1.32519345,-0.311419258
0.0075,0.852325878,-0.568320697
0.01,0.283220135,-0.0144961237
0.0125,0.0140139845,0.977354307
0.015,-0.739299685,0.598737249
0.0175,-0.401006735,0.160170254
0.02,0.292566998,-0.576786798
0.0225,1.54680182,-1.0585745
0.025,1.26848646,-1.91138422
0.0275,1.23530037,-0.433907829
0.03,0.712241285,1.24004323
0.0325,-0.121256974,1.53436337
0.035,-0.279171395,0.948455322
0.0375,-0.719486078,0.0629812703
0.04,-0.57427987,-0.354510275
0.0425,0.157888118,-1.13246384
0.045,0.588780597,-0.507377503
0.0475,0.695246723,0.322759151
0.05,0.0955636805,1.22340801
0.0525,-0.416576354,1.25134276
0.055,-1.55480915,1.1673016
0.0575,-1.46967043,-0.011630328
0.06,-1.10145114,-0.394842162
0.0625,-0.613918959,-0.192968785
0.065,0.149014681,-1.07438845
0.0675,0.122484295,-0.569788648
0.07,0.421622382,0.290206103
0.0725,-0.118507523,0.520279065
0.075,-0.634486894,0.575901196
0.0775,-0.73498513,-0.323887779
0.08,-0.3905787,-0.437881001
0.0825,-0.0611105675,-1.23891808
0.085,0.998652497,-1.23291614
0.0875,1.54477662,-1.11077375
0.09,1.44758837,-0.434849236
0.0925,1.08744916,0.0509020871
0.095,0.387490563,-0.00651350438
0.0975,-0.524211499,0.141638722
0.1,-0.527631616,0.00928096582
0.1025,-0.106459302,-0.915287375
0.105,0.720019158,-0.970249661
0.1075,1.02957189,0.0168452066
0.11,1.13139115,-0.00470021109
0.1125,0.875190092,1.74531296
0.115,-0.265163485,1.30686166
0.1175,-0.85091457,2.00180745
0.12,-1.24658096,1.16562557
0.1225,-1.33250947,0.652421876
0.125,-0.556141363,-0.465297744
0.1275,-0.0593036342,-0.899932655
0.13,0.403550776,-0.30082683
0.1325,0.294447221,0.974584154
0.135,-0.569807746,0.80781045
0.1375,-0.986755353,1.2972313
0.14,-1.41575373,0.756132845
0.1425,-1.12486891,0.0473079108
0.145,-0.394883041,-0.247571072
0.1475,0.623828824,-2.01007014
0.15,1.43275985,-0.819748592
0.1525,1.35807409,-0.434127472
0.155,0.600095715,-0.0187093527
0.1575,0.287718172,0.515075559
0.16,-0.293214923,0.375560816
0.1625,-0.63721594,-0.471824713
0.165,-0.259987908,-1.03513802
0.1675,0.434541142,-1.8967756
0.17,1.2923754,-1.44168875
0.1725,1.30379601,-0.42398507
0.175,0.916630776,0.629252679
0.1775,0.00067366766,1.81503914
0.18,-0.70789926,1.47892506
0.1825,-1.35026176,0.949214887
0.185,-1.13054045,-0.159795186
0.1875,-0.413844681,-0.387533976
0.19,0.139321493,-0.818305584
0.1925,0.358691495,-0.127422582
0.195,0.104066647,0.201155785
0.1975,-0.433532121,1.50846867
0.2,-0.980966663,0.904839597
0.2025,-1.39372105,0.733954675
0.205,-1.43685967,0.439164456
0.2075,-0.297046776,-0.254691692
0.21,0.270510485,-1.82173932
0.2125,1.59170937,-1.39824913
0.215,1.39270489,-0.830477437
0.2175,1.23074856,0.259522821
0.22,0.420280466,-0.243355177
0.2225,-0.427715124,0.0965704083
0.225,-0.810880723,-0.455513563
0.2275,-0.390226397,-0.839158531
0.23,0.732360368,-1.19505813
0.2325,0.979986229,-1.95743495
0.235,1.10294321,-0.103728686
0.2375,0.344991855,0.963797199
0.24,-0.296080422,1.52322003
0.2425,-1.14404028,1.65502345
0.245,-1.47611973,1.52114979
0.2475,-0.975568294,0.749051945
0.25,-0.584792578,-0.412099344
0.2525,0.50811435,-1.2004507
0.255,0.546289903,-0.705264093
0.2575,0.48806946,0.595039036
0.26,-0.316368393,1.7410543
0.2625,-0.679121309,1.70965686
0.265,-0.895173182,0.458240778
0.2675,-0.451620938,-0.329542346
0.27,0.556311919,-1.49109325
0.2725,0.630566916,-0.619673293
0.275,1.59416716,-0.885936258
0.2775,1.51389063,-0.753971528
0.28,1.30799208,0.770263434
0.2825,0.171235975,0.619528533
0.285,-0.753901423,0.183900351
0.2875,-0.636015151,-0.0988691887
0.29,-0.425540683,-0.442655298
0.2925,0.0933697747,-0.624099401
0.295,0.308199671,-0.0902337818
0.2975,0.758039227,0.636587001
0.3,0.170634892,0.172137275
0.3025,-0.647707052,1.49526971
0.305,-1.38987618,1.12169521
0.3075,-1.44507401,1.18602089
0.31,-0.919485332,0.493571955
0.3125,-0.245063017,-0.832021961
0.315,0.474610327,-0.360629191
0.3175,1.23036458,-0.904462097
0.32,0.833459311,-0.0536776802
0.3225,0.325128255,0.582472738
0.325,-0.0995062852,0.617124272
0.3275,-0.179657527,0.63642842
0.33,-0.448580802,-0.609260607
0.3325,-0.0724357188,-0.980164131
0.335,1.07913556,-1.33576698
0.3375,1.44648799,-0.664036043
0.34,0.913651109,-0.0589089976
0.3425,-0.0745745641,0.147646421
0.345,-0.716264278,1.09696954
0.3475,-1.15464372,0.767827365
0.35,-1.87126037,0.279284001
0.3525,-1.40355443,0.00789662287
0.355,-0.0348545086,0.245130193
0.3575,0.277668819,-0.325493051
0.36,0.862516666,0.125218079
0.3625,0.193209972,0.703083935
0.365,-0.175803777,2.02146212
0.3675,-0.496842656,0.960044921
0.37,-0.450975126,0.597404537
0.3725,-0.507620248,-0.172982014
0.375,0.611065872,-1.02923283
0.3775,1.15413112,-2.16694879
0.38,1.47595492,-1.62259587
0.3825,1.41541375,-0.301526643
0.385,0.528544238,0.298113783
0.3875,-0.331541278,1.3893549
0.39,-1.04485204,0.554106454
0.3925,-1.08819394,-0.532109287
0.395,-0.323374519,-0.71364097
0.3975,0.00516545535,-0.393963016
0.4,0.54694082,-0.597930432
0.4025,0.0693263307,0.767524154
0.405,-0.178537425,0.825909756
0.4075,-0.550506729,1.57457749
0.41,-1.11612924,1.6410883
0.4125,-0.81125056,0.659368815
0.415,-0.268992827,-0.594800789
0.4175,0.50130769,-0.662350758
0.42,1.36040272,-1.01506653
0.4225,1.57296524,-0.549216534
0.425,1.35717344,0.582944327
0.4275,0.795754953,0.325902393
0.43,-0.403369672,-0.13216387
0.4325,-0.817739605,-0.0252419431
0.435,-0.817604644,-0.363031211
0.4375,-0.341310125,-1.23533814
0.44,0.20916161,-0.77460625
0.4425,0.622234939,-0.299306071
0.445,0.185688773,0.556841237
0.4475,-0.394023362,1.36232409
0.45,-1.12104339,1.17692006
0.4525,-1.15857818,0.894499669
0.455,-0.798746077,1.31935018
0.4575,-0.0315142055,-0.81814117
0.46,0.623866954,-0.836119495
0.4625,1.02291477,-0.758788981
0.465,1.65604892,-0.193801521
0.4675,0.872562577,0.050233967
0.47,0.138767901,-0.0688185899
0.4725,-0.547891965,-0.176901797
0.475,-0.544877882,-0.969401377
0.4775,-0.414490062,-1.76804108
0.48,0.411281075,-1.34139144
0.4825,0.748993858,-0.856601872
0.485,0.830452968,-0.448965936
0.4875,0.0915566881,0.528249125
0.49,-0.781505601,0.262636788
0.4925,-1.18134859,1.68269203
0.495,-1.27813776,0.700198388
0.4975,-0.989455277,0.855520456
0.5,-0.185511715,-0.368328359
0.5025,1.26588784,-1.24897462
0.505,1.60276704,-0.329234675
0.5075,1.21790809,0.724788148
0.51,1.05024762,0.687802539
0.5125,-0.0631000852,0.531424791
0.515,-0.765318516,0.330433618
0.5175,-0.628467212,-1.08475409
0.52,-0.390939176,-1.15518904
0.5225,0.320080023,-1.55749832
0.525,0.83612256,-0.931234098
0.5275,0.569028791,-0.333938972
0.53,-0.275796065,1.18307475
0.5325,-0.986514266,2.0287807
0.535,-1.02766097,1.34746471
0.5375,-0.991104605,1.10172479
0.54,-0.598673921,0.600632994
0.5425,0.473631135,-0.579863994
0.545,1.32543906,-0.205269502
0.5475,1.79739929,-0.51881171
0.55,1.18127485,0.332150005
0.5525,0.218972627,1.2338942
0.555,-0.265680243,0.780752558
0.5575,-0.637431372,-0.189893903
0.56,-0.729825562,-1.32743106
0.5625,-0.257102633,-0.89027709
0.565,0.58038822,-0.736989998
0.5675,0.707491178,-0.721690422
0.57,-0.0617378482,0.875720795
0.5725,-0.273083694,1.12304692
0.575,-1.00968794,2.00683852
0.5775,-1.06996804,1.20279796
0.58,-0.766655731,0.430356619
0.5825,0.365199873,-0.313015348
0.585,0.936787565,-0.891296636
0.5875,1.2274316,-0.610798765
0.59,1.42743249,-0.176724644
0.5925,0.891183874,0.328175104
0.595,0.114244462,0.759262491
0.5975,-0.935730022,-0.184925766
0.6,-0.960254666,-0.464819752
0.6025,-0.974466594,-1.27341732
0.605,-0.378743878,-1.46429247
0.6075,0.456032498,-0.88380919
0.61,0.307705712,0.630290078
0.6125,0.0508617386,1.06544488
0.615,-0.257869161,1.42427356
0.6175,-0.810840342,0.981025529
0.62,-0.986161185,0.447279099
0.6225,-0.378791265,-0.388349559
0.625,0.832887069,-0.785941036
0.6275,1.1553778,-0.488232545
0.63,1.59900415,-0.287511421
0.6325,0.995809463,-0.702766203
0.635,0.334197677,0.520086493
0.6375,-0.702326584,0.625639259
0.64,-1.43624684,-0.0132076656
0.6425,-1.16720615,-0.385831722
0.645,-0.854585727,-1.4663223
0.6475,-0.0799888932,-0.921031752
0.65,0.867188169,-0.436656038
0.6525,0.90160028,0.853403219
0.655,0.475837774,0.896927649
0.6575,0.0517592744,1.61788568
0.66,-0.464721716,1.44748535
0.6625,-0.429279644,0.296365648
0.665,0.0324317987,-0.424943259
0.6675,0.639001688,-1.33738836
0.67,0.920378782,-0.73551375
0.6725,1.20601865,-0.418076985
0.675,0.542987501,-0.156850187
0.6775,-0.676610657,1.44742594
0.68,-1.04029177,1.03183657
0.6825,-1.73255848,0.580235228
0.685,-1.30869928,0.349692711
0.6875,-0.283568472,-0.787033545
0.69,0.758393234,-0.113177848
0.6925,1.26403891,0.26193421
0.695,1.24584617,0.61774711
0.6975,0.372174063,0.872470342
0.7,-0.169186723,0.966596984
0.7025,-0.837138399,1.12250682
0.705,-0.586822867,-0.394444335
0.7075,-0.32959289,-0.955718565
0.71,0.219443498,-1.90675612
0.7125,0.532378732,-0.914238486
0.715,0.474825536,-0.106969411
0.7175,-0.276485932,0.516423803
0.72,-0.932728549,0.938517484
0.7225,-1.01192619,1.06373098
0.725,-0.899845239,0.438592284
0.7275,0.0852839749,-0.286032772
0.73,0.768368405,-0.308928476
0.7325,1.09468006,-0.613408236
0.735,1.37629985,-0.44367944
0.7375,0.629208779,0.341062071
0.74,0.168637764,0.97913309
0.7425,-0.767631419,0.89182068
0.745,-1.2673543,-0.272861178
0.7475,-1.12302437,-1.09785091
0.75,-0.362586917,-0.589114272
0.7525,0.222674257,-0.72072056
0.755,0.517517643,-0.152774945
0.7575,0.918465398,0.905061602
0.76,0.427486773,0.740879865
0.7625,-0.227149785,1.93686946
0.765,-0.235583221,0.452311894
0.7675,-0.478563247,0.0375389579
0.77,0.133484644,-0.559438229
0.7725,0.461071532,-1.09027663
0.775,0.681502393,-0.922782231
0.7775,0.583224266,-0.257667755
0.78,-0.0262903249,0.470265428
0.7825,-0.93741635,0.224895667
0.785,-1.40051466,-0.0629474516
0.7875,-1.50966402,1.05003386
0.79,-0.919127834,-0.296497267
0.7925,0.394651279,0.0476175135
0.795,1.23497593,-0.246984067
0.7975,1.75037988,-0.166454486
0.8,1.20145324,0.192652441
0.8025,0.0633276221,0.323540678
0.805,-0.573042835,0.548423807
0.8075,-1.45362875,0.274815403
0.81,-1.12012749,-1.23128292
0.8125,-0.769431449,-1.08703637
0.815,0.30109748,-2.00810127
0.8175,0.492062633,-1.17550808
0.82,0.590264386,-0.0646087381
0.8225,0.48265105,1.47386342
0.825,-0.328175421,1.09669306
0.8275,-0.512484737,1.20053725
0.83,-0.342865221,0.0720681831
0.8325,0.284475017,-0.403800565
0.835,0.750099701,-1.61377503
0.8375,0.846431456,-0.910083287
0.84,0.702976085,-0.785606293
0.8425,-0.15695373,0.101956932
0.845,-1.04812747,0.539718235
0.8475,-1.65240551,0.762420348
0.85,-1.38334544,0.749042387
0.8525,-0.854347607,-0.0829094053
0.855,0.396121543,-0.573619492
0.8575,1.37098726,-0.965738506
0.86,1.54975675,0.521401801
0.8625,1.13570044,0.808567416
0.865,0.400212869,0.356777165
0.8675,-0.614133077,0.173425462
0.87,-1.24384654,-0.288632318
0.8725,-1.02287691,-0.76246416
0.875,-0.871396219,-1.32702175
0.8775,-0.148115564,-1.70174138
0.88,0.579794792,-1.21607532
0.8825,0.588943224,-0.158116732
0.885,0.239549454,1.23941652
0.8875,0.0228459037,1.38834706
0.89,-0.463422985,1.67650891
0.8925,-0.321371275,0.24542008
0.895,0.131803862,-1.10488097
0.8975,0.806254923,-1.2567064
0.9,0.959859823,-0.953858193
0.9025,0.674591559,-1.37757363
0.905,-0.120239416,-0.475334674
0.9075,-0.798651443,0.789783226
0.91,-1.54743885,0.65701734
0.9125,-0.920753787,0.473807911
0.915,-0.397629268,0.0123785956
0.9175,0.800769359,0.239332126
0.92,1.22621681,-0.733511698
0.9225,1.42234683,0.425329094
0.925,0.879343516,0.72440411
0.9275,-0.075685151,0.919603504
0.93,-0.957901729,0.725966092
0.9325,-1.62304296,-0.178771526
0.935,-0.811065772,-1.17663249
0.9375,-0.387214563,-1.42385121
0.94,0.245004239,-0.31947568
0.9425,1.01149137,-0.830817519
0.945,0.790452227,0.393263958
0.9475,0.688967323,1.04075951
0.95,0.0858864935,0.980958799
0.9525,-0.444799278,1.08667233
0.955,-0.430641511,-0.187412272
0.9575,0.0197768883,-1.13055673
0.96,0.342722383,-1.58026851
0.9625,0.517999469,-0.776481993
0.965,0.207814793,-0.724939435
0.9675,-0.289526928,-0.0387342115
0.97,-0.630645724,1.24959521
0.9725,-1.01711362,0.762808461
0.975,-0.855858059,0.178399178
0.9775,-0.110362721,0.324200619
0.98,1.11691996,-0.223314684
0.9825,1.29282639,-0.0187305403
0.985,0.968279327,0.0530318592
0.9875,0.470323204,0.402070196
0.99,-0.138555246,1.09436033
0.9925,-1.21136742,-0.119939063
0.995,-1.47680277,-0.936148836
0.9975,-1.28383082,-0.252719772
1,-0.144900335,-0.947022448
1.0025,0.945815444,-1.00271168
1.005,1.20560418,0.358773396
1.0075,1.72369972,1.29570302
1.01,0.424836879,1.25574551
1.0125,-0.545644742,1.2748103
1.015,-1.07205905,0.580473557
1.0175,-1.43215839,-0.425553844
1.02,-0.882518837,-1.66350071
1.0225,-0.118967505,-1.6858925
1.025,0.835384801,-1.83357471
1.0275,0.978248086,0.00645881279
1.03,0.690077065,0.865355371
1.0325,0.0279990508,1.24294068
1.035,-0.190442344,1.42738503
1.0375,-0.301024854,0.626787559
1.04,-0.660439176,-0.835664948
1.0425,-0.0546115478,-1.19085115
1.045,0.499367336,-1.21311542
1.0475,0.246273549,-0.54961382
1.05,0.192658267,0.0699560345
1.0525,-0.152139427,0.947314743
1.055,-0.672750676,0.952251054
1.0575,-0.739828336,0.845626675
1.06,-0.446613256,0.512394779
1.0625,0.496826702,0.311151731
1.065,0.968465398,-0.410843938
1.0675,0.961654748,-0.102843609
1.07,0.590859341,-0.548862609
1.0725,-0.338204957,0.66636479
1.075,-1.08089016,-0.0182184411
1.0775,-1.31080064,0.420586009
1.08,-0.896294261,-0.351395786
1.0825,-0.148770011,-0.628498424
1.085,0.776855431,-0.533498366
1.0875,1.45673233,-0.994901308
1.09,1.57853957,0.0808883654
1.0925,0.546690285,0.611811639
1.095,-0.667975476,1.07893721
1.0975,-1.74293491,0.685808105
1.1,-1.63272878,-0.203156384
1.1025,-0.915543501,-0.85582232
1.105,-0.0572126904,-0.924685603
1.1075,0.908336858,-0.445526855
1.11,1.35819665,-0.0300463275
1.1125,0.990471272,0.307174183
1.115,0.397050006,1.69480086
1.1175,-0.377379434,1.06294806
1.12,-0.786003695,0.671001587
1.1225,-0.866225954,-0.833002482
1.125,-0.541850421,-1.47128531
1.1275,0.413482439,-1.55668718
1.13,0.869589225,-1.12826217
1.1325,0.558468439,0.104537393
1.135,0.391983495,0.946590582
1.1375,0.0803670504,1.1236082
1.14,-0.682393121,0.933609662
1.1425,-0.3658607,-0.0912721873
1.145,-0.133687363,-0.963317037
1.1475,0.151032967,-0.974077635
1.15,0.745785675,-0.382252313
1.1525,0.177107641,-0.590000952
1.155,-0.161390832,1.28730053
1.1575,-0.620965203,1.49765345
1.16,-0.815920481,0.838535701
1.1625,-0.808617516,-0.00963344879
1.165,0.043436012,0.154383582
1.1675,0.822116332,-0.681231232
1.17,0.945363646,-0.636300679
1.1725,0.824092627,-0.061247178
1.175,0.0413304166,0.464525098
1.1775,-0.559402599,0.916760168
1.18,-1.35656451,0.21796384
1.1825,-1.1190071,-0.109824265
1.185,-0.541221174,-0.669613839
1.1875,0.552273415,-1.27074477
1.19,1.33477753,-0.790839847
1.1925,1.49719519,-0.492312353
1.195,0.825204287,0.80420771
1.1975,-0.0560757397,0.654472059
1.2,-0.871467424,0.64979537
1.2025,-1.76712044,-0.23132701
1.205,-1.46204319,-0.715117442
1.2075,-0.16977212,-1.33374953
1.21,0.850616721,-1.58186754
1.2125,1.78327642,-0.339760616
1.215,1.77906551,0.738943422
1.2175,0.825154068,1.81416085
1.22,-0.446772756,2.039238
1.2225,-0.93003974,0.49001525
1.225,-1.56547436,0.201082284
1.2275,-0.892089797,-1.08512378
1.23,-0.184773613,-1.4503227
1.2325,0.81012645,-1.59392974
1.235,1.68833509,-0.401705252
1.2375,1.1145451,1.24917439
1.24,0.331251935,1.66883717
1.2425,-0.486480947,1.0540537
1.245,-1.25508724,0.528852376
1.2475,-1.13664465,-0.595802113
1.25,-0.600486181,-1.13952415
1.2525,0.292189037,-1.51206587
1.255,0.855654363,-1.031433
1.2575,1.06485847,0.0205480196
1.26,0.77633175,0.853639286
1.2625,0.0764419482,1.52165377
1.265,-0.584522467,0.768352289
1.2675,-0.573603529,-0.429060567
1.27,-0.616919552,-0.348348966
1.2725,-0.206609504,-1.05965935
1.275,0.853017889,-0.989835918
1.2775,0.6569466,-0.936856944
1.28,0.588938562,0.638800741
1.2825,0.269947159,0.835165457
1.285,-0.547669614,0.653018522
1.2875,-0.853939812,0.68286027
1.29,-0.302330137,0.101587397
1.2925,0.350024795,-0.799432335
1.295,0.62008958,-0.788372856
1.2975,0.778732084,-0.758136852
1.3,0.43839559,0.357500572
1.3025,-0.141055943,1.14100194
1.305,-0.585201574,0.850049373
1.3075,-0.303975744,0.365460186
1.31,-0.0224630234,0.438834514
1.3125,0.290703153,-1.12183956
1.315,0.534694037,-0.76681253
1.3175,0.383519792,-0.338785004
1.32,0.120376168,0.169568376
1.3225,-0.427646666,0.629442219
1.325,-0.865394536,0.650246613
1.3275,-0.645581762,0.328017029
1.33,-0.323465403,-0.250049754
1.3325,0.541017618,-0.779254466
1.335,0.830628796,-0.71036596
1.3375,0.540377396,-0.39423074
1.34,0.278166376,0.0703964573
1.3425,0.0693435503,0.33094717
1.345,-0.852664775,-0.0973753991
1.3475,-1.13883356,0.521374362
1.35,-0.519505483,-0.580401001
1.3525,0.121390034,-0.827170021
1.355,0.775005345,-0.396264261
1.3575,0.960291648,-0.44986255
1.36,1.17739386,1.12384311
1.3625,0.167100866,1.26127318
1.365,-0.205356643,0.329402195
1.3675,-1.57101574,0.958978912
1.37,-0.990586438,0.0319721702
1.3725,-0.539548253,-1.0123891
1.375,0.553385902,-0.833491939
1.3775,1.34737394,-0.418384466
1.38,1.01592775,0.265489218
1.3825,0.480213348,1.18919063
1.385,-0.376207004,0.885227718
1.3875,-1.25642819,1.47104328
1.39,-1.47280793,0.881206232
1.3925,-0.988368148,0.196918253
1.395,0.370902954,-1.81645916
1.3975,1.06991013,-0.881535189
1.4,1.47650956,0.274867273
1.4025,1.25870544,0.533104444
1.405,0.412735815,1.5304974
1.4075,-0.791622115,1.08377791
1.41,-1.46184319,0.144007593
1.4125,-1.17110463,-0.143966975
1.415,-0.441172048,-1.29453813
1.4175,0.718687433,-1.19421975
1.42,1.52250777,-0.664434325
1.4225,1.18479404,0.24935496
1.425,0.571400207,1.06183612
1.4275,-0.640975563,1.39943809
1.43,-1.3817256,1.02580831
1.4325,-1.264286,0.503685754
1.435,-0.835568868,-1.08864747
1.4375,0.271048775,-1.18031662
1.44,1.30225201,-1.2772452
1.4425,1.39332113,-0.698757122
1.445,0.944886764,0.853059008
1.4475,0.0680100809,1.64599028
1.45,-0.977691672,1.32681094
1.4525,-1.67001939,0.661543418
1.455,-1.40748475,-0.435700929
1.4575,-0.151613926,-1.60617013
1.46,1.05624611,-1.07525617
1.4625,1.67273474,-1.22036801
1.465,1.3173608,0.427715819
1.4675,0.523693546,1.27274721
1.47,-0.349974232,1.69600353
1.4725,-1.26741294,1.6016998
1.475,-1.74400089,-0.119992771
1.4775,-0.608214793,-1.51257408
1.48,0.350877772,-1.68092378
1.4825,1.50689427,-1.16996229
1.485,1.28668949,-0.0626471524
1.4875,1.19249711,1.58661742
1.49,0.0611322349,1.57894018
1.4925,-0.936375194,0.899437541
1.495,-1.54435546,0.0620289122
1.4975,-0.98543708,-0.553431064
1.5,-0.146881386,-1.40013509
1.5025,0.937836429,-1.92593727
1.505,1.69440241,-0.22393761
1.5075,1.16372419,0.428094154
1.51,0.0808627176,1.12974681
1.5125,-0.777111188,1.46137562
1.515,-1.71226815,0.979877546
1.5175,-1.44371061,-0.204882846
1.52,-0.259560527,-1.15372467
1.5225,0.970365648,-1.63305825
1.525,1.05345519,-0.564832003
1.5275,1.4592795,0.22375668
1.53,0.687190512,0.916998388
1.5325,-0.555143587,1.76845474
1.535,-1.38310834,0.919087768
1.5375,-1.29387404,0.380705303
1.54,-0.815976432,-1.07335233
1.5425,0.411422962,-1.69337493
1.545,1.41609356,-1.38968882
1.5475,1.47180374,0.135770286
1.55,0.997052464,1.10589922
1.5525,-0.677111414,1.46545608
1.555,-1.48338402,1.47801406
1.5575,-1.47772019,0.128606454
1.56,-0.656988491,-0.553327769
1.5625,0.204940867,-1.25847884
1.565,1.25929589,-1.14715064
1.5675,1.82127282,-0.901876548
1.57,1.22256057,0.266655745
1.5725,-0.131514366,1.45590884
1.575,-1.07498894,1.58936162
1.5775,-1.2704133,1.0689285
1.58,-0.961534086,-0.797218622
1.5825,-0.101021019,-1.56983136
1.585,1.03681777,-1.35726976
1.5875,1.37188978,-0.674574055
1.59,1.40954098,-0.0628643605
1.5925,-0.0171099134,2.26929151
1.595,-0.497548164,1.80382454
1.5975,-1.69058884,1.21887925
1.6,-1.10407651,-0.144687328
1.6025,-0.549135515,-0.760283449
1.605,0.853643923,-1.83120886
1.6075,1.37600384,-0.735477833
1.61,1.05501371,-0.120426478
1.6125,0.96649848,0.952119254
1.615,-0.949167479,1.23745037
1.6175,-1.15801862,1.85583937
1.62,-1.20937946,-0.218556299
1.6225,-0.547197875,-0.923815581
1.625,0.962084948,-1.95282027
1.6275,1.23999719,-1.25977031
1.63,1.08141104,-0.338138454
1.6325,0.510069611,0.729909047
1.635,-0.682720237,1.31057509
1.6375,-0.84566737,1.06419799
1.64,-1.29021827,1.55200745
1.6425,-0.560071741,-1.23351306
1.645,0.151561054,-0.667770187
1.6475,0.844131353,-1.15547653
1.65,1.10025591,-0.430380277
1.6525,0.775515962,0.571037027
1.655,0.0714056107,1.23496762
1.6575,-0.910556568,1.45801871
1.66,-1.19924835,0.259608642
1.6625,-0.505281296,-0.414548704
1.665,0.0600427747,-0.605928026
1.6675,0.706973223,-0.945622274
1.67,0.734601963,-0.377627982
1.6725,0.80383753,-0.181193213
1.675,0.116759585,0.258529555
1.6775,-0.395889611,1.02485785
1.68,-0.643047986,0.545554923
1.6825,-0.496301816,-0.0599861784
1.685,-0.289066881,-1.19116713
1.6875,0.182995287,-1.03886297
1.69,0.399996948,-1.15073646
1.6925,0.394781112,-0.266876245
1.695,0.339175879,0.552175964
1.6975,-0.231417595,0.672594462
1.7,-0.332027059,0.454062471
1.7025,-0.265186031,0.353905308
1.705,-0.517932077,0.0463734427
1.7075,-0.281258235,-1.06676076
1.71,0.41877329,-0.735162865
1.7125,0.235435682,-0.798381688
1.715,0.605948677,0.31386189
1.7175,0.604981494,0.913879414
1.72,-0.0154244179,0.292337825
1.7225,-0.755050108,0.0102535211
1.725,-0.306015623,0.0317089938
1.7275,-0.814347083,-0.0328941482
1.73,-0.243099381,0.36750152
1.7325,0.697323428,-0.857209201
1.735,0.758204554,-0.265335268
1.7375,0.937293998,0.389913415
1.74,0.468326539,0.213107638
1.7425,-0.377909105,0.805480347
1.745,-1.17603805,0.959452059
1.7475,-1.2329034,0.58283774
1.75,-0.826196909,-0.900487521
1.7525,0.291303597,-0.187298439
1.755,1.43494303,-0.872258197
1.7575,0.883209637,0.13395501
1.76,0.829938568,0.621507482
1.7625,-0.550912937,0.631199066
1.765,-1.19691392,0.853669147
1.7675,-1.32041263,0.454433862
1.77,-0.683836215,-0.564634421
1.7725,0.438445756,-0.827072772
1.775,1.15331173,-1.36286872
1.7775,1.75733537,-0.377828801
1.78,0.921319745,0.345562255
1.7825,-0.267335918,1.43222958
1.785,-1.39816345,0.783190637
1.7875,-1.17401389,0.72565361
1.79,-0.695935868,-0.393672589
1.7925,0.819728926,-1.16014285
1.795,1.23126096,-1.34021798
1.7975,1.67457114,-0.981042254
1.8,0.331392373,0.198900416
1.8025,-0.429975733,0.925912127
1.805,-1.00286501,1.82224132
1.8075,-1.38015881,1.4667109
1.81,-0.775562287,-0.461671859
1.8125,0.321026916,-1.51976891
1.815,1.33198129,-0.965111581
1.8175,1.51262656,-0.760088849
1.82,0.52981496,-0.0741802471
1.8225,-0.572336185,1.10901507
1.825,-1.08490743,1.85279222
1.8275,-0.85133264,0.366468954
1.83,-0.369317165,-0.455225609
1.8325,0.329446771,-1.04649048
1.835,0.579117664,-1.05346053
1.8375,0.700527925,-1.16086101
1.84,0.524227546,0.119251387
1.8425,-0.0622625355,1.33449867
1.845,-0.573643108,1.32432497
1.8475,-0.568243097,1.00613946
1.85,-0.339115668,-0.589442424
1.8525,-0.082871228,-1.06730963
1.855,-0.0894533279,-1.23035483
1.8575,0.539032894,-0.308288645
1.86,0.727259884,0.798223359
1.8625,0.610544711,0.61023071
1.865,0.216732126,0.264018161
1.8675,-0.144043021,0.182394294
1.87,-0.441415818,-0.16504311
1.8725,-0.543543337,-0.804302819
1.875,-0.514667521,-0.146765112
1.8775,0.0659930485,-0.74557305
1.88,0.512882142,-0.141323115
1.8825,1.55780035,-0.00543902702
1.885,0.524552638,0.8037546
1.8875,-0.422826551,0.899617343
1.89,-1.03970221,0.711329726
1.8925,-1.1173426,0.264392736
1.895,-0.122057837,-0.499937275
1.8975,0.7469382,-0.310154524
1.9,1.28924154,-0.318246503
1.9025,1.57313072,-0.677944591
1.905,0.79129073,-0.256317536
1.9075,-0.563666718,0.778246197
1.91,-1.4484452,1.74597478
1.9125,-1.58345216,0.400544593
1.915,-0.414983381,-0.730908729
1.9175,0.756329156,-0.954639264
1.92,1.78086071,-0.925871874
1.9225,1.64596574,-0.643011515
1.925,0.555974523,0.88373878
1.9275,-0.531829585,0.817255393
1.93,-1.20136578,1.28081296
1.9325,-1.24809108,0.756017287
1.935,-0.357536236,-0.551885671
1.9375,0.514871222,-1.64441056
1.94,1.02701892,-1.94376039
1.9425,0.707125524,-0.511399761
1.945,0.438367043,0.489941047
1.9475,-0.287752487,1.90454744
1.95,-0.637317017,1.72943709
1.9525,-0.289244347,0.804924809
1.955,-0.301786896,-0.35872126
1.9575,-0.0430476587,-1.38801895
1.96,0.188114082,-1.19174875
1.9625,0.0503703284,-0.153260657
1.965,0.672713486,0.387264066
1.9675,0.363039711,1.56710092
1.97,0.261910467,0.692225245
1.9725,-0.655069519,0.653506292
1.975,-1.18299507,-0.434962104
1.9775,-1.16148626,-0.494088314
1.98,-0.0747508157,0.126618084
1.9825,0.501533937,-0.376863386
1.985,1.4746995,-0.41550748
1.9875,1.05008417,0.235615877
1.99,0.24487254,-0.58044644
1.9925,-1.25207749,0.230440807
1.995,-1.6887389,0.340386222
1.9975,-1.40821159,1.05925479
2,0.255695954,-0.923165901
2.0025,1.06846854,-1.69066651
2.005,1.82995249,-1.35682937
2.0075,1.30251494,-0.439425836
2.01,-0.347110708,0.20074613
2.0125,-1.19755198,1.61010523
2.015,-1.48213347,0.579624526
2.0175,-0.641479333,0.0736512584
2.02,0.400499433,-1.14045639
2.0225,0.787804044,-1.29845653
2.025,0.944907137,-1.47205159
2.0275,0.408456886,0.392530419
2.03,-0.200343148,0.763077025
2.0325,-0.280495788,1.48542814
2.035,-0.339462284,0.990311165
2.0375,-0.400302925,-1.11423031
2.04,0.00851501373,-0.989007931
2.0425,-0.0113553638,-1.39377922
2.045,0.361142561,-0.347318463
2.0475,0.586377093,0.326114761
2.05,0.761672487,0.466590044
2.0525,0.58332265,1.24535029
2.055,-0.135089603,0.272492331
2.0575,-1.05890182,-0.399202197
2.06,-1.10786815,-0.256859536
2.0625,-0.48865305,-0.131789433
2.065,0.642741856,-0.213491754
2.0675,1.52492892,0.206155402
2.07,1.1424926,0.199747054
2.0725,0.684368492,0.188612651
2.075,-0.679838217,0.689310702
2.0775,-1.58850897,0.12922281
2.08,-0.926572834,0.857365484
2.0825,-0.316814457,-0.530560393
2.085,1.14228772,-0.895793112
2.0875,1.65797747,-1.49679244
2.09,0.822166555,-1.24276607
2.0925,-0.181746536,0.530356231
2.095,-0.532113662,1.01894556
2.0975,-0.879002296,1.35066558
2.1,-0.614214889,0.497509769
2.1025,0.24730524,-0.261426882
2.105,0.603026324,-1.45748189
2.1075,0.740026006,-1.08826921
2.11,0.301454085,-0.0766947871
2.1125,0.509506343,1.71601194
2.115,0.00141272475,2.01688961
2.1175,-0.153217243,0.665664537
2.12,-0.514502057,-0.128393639
2.1225,-0.604645422,-0.595358153
2.125,-0.645314899,-0.704113203
2.1275,0.273872499,-0.43083922
2.13,0.836473552,-0.0202788164
2.1325,1.07517702,0.587213218
2.135,0.820230394,1.22927517
2.1375,-0.138354715,-0.139052424
2.14,-1.2962407,1.0720138
2.1425,-1.50360622,0.143812987
2.145,-0.508812532,0.0747606151
2.1475,1.00452706,-1.05104452
2.15,1.8106049,-0.591388464
2.1525,0.831132839,-0.75500064
2.155,0.0590899039,0.418456763
2.1575,-0.724991609,0.763506825
2.16,-1.24202684,1.29482708
2.1625,-0.66498907,0.878561372
2.165,0.0415619826,-0.468578782
2.1675,0.488521093,-0.942103925
2.17,0.721502654,-1.29439064
2.1725,0.941804316,-0.631290132
2.175,-0.0806905127,1.29319106
2.1775,-0.0109121082,1.96195786
2.18,-0.29775246,0.866870895
2.1825,-0.478891788,-0.303457055
2.185,-0.594947347,-0.239219679
2.1875,-0.490000302,-1.0722555
2.19,0.00278527124,-1.13761073
2.1925,1.12674687,-0.41032845
2.195,1.36730481,0.519902984
2.1975,0.552992933,0.693991218
2.2,-0.242275954,1.10078946
2.2025,-1.36592391,-0.0173722508
2.205,-1.07413311,0.0792991909
2.2075,-0.377221524,-0.266804775
2.21,0.988836761,-0.265719763
2.2125,1.47302633,-0.0948765657
2.215,1.02691263,-0.0714402751
2.2175,-0.245752119,0.539546151
2.22,-1.12930605,1.3751513
2.2225,-1.35857493,1.19690655
2.225,-0.939380019,0.333170316
2.2275,-0.0215728394,-0.117112846
2.23,0.485489708,-1.12018254
2.2325,0.501703264,-0.651605169
2.235,0.660802702,-0.300524839
2.2375,0.269325828,0.521632501
2.24,0.374075902,1.37627887
2.2425,-0.18368504,1.7073449
2.245,-0.624603387,-0.687385696
2.2475,-0.999463932,-1.40989022
2.25,-0.320854623,-1.31099271
2.2525,0.416841327,-1.71790245
2.255,1.01285458,-0.113222033
2.2575,1.34562607,0.101274137
2.26,0.543288106,0.624043649
2.2625,-0.784651568,0.762089611
2.265,-1.37695427,0.0172067076
2.2675,-1.01001243,0.514496966
2.27,0.0421075639,-0.305486826
2.2725,0.894863204,-0.680567697
2.275,1.51999035,-0.979387248
2.2775,0.505926609,-0.597661566
2.28,-0.327591011,0.876700138
2.2825,-0.334212766,1.35427009
2.285,-0.564672003,1.44184111
2.2875,-0.557277624,0.0754233816
2.29,-0.204615897,-0.781864569
2.2925,-0.0165776369,-1.56909944
2.295,0.4771797,-1.19077771
2.2975,0.534017434,0.167244174
2.3,0.758008257,0.545539642
2.3025,0.323308651,1.29213954
2.305,-0.366877784,0.456456748
2.3075,-1.19559615,-0.232112588
2.31,-1.13814099,-0.20341827
2.3125,-0.298600538,-1.0954813
2.315,0.981662325,-0.880127015
2.3175,1.74771345,0.155746716
2.32,0.62397202,-0.0674782724
2.3225,-0.278490287,0.386209606
2.325,-0.688392497,0.527710096
2.3275,-0.949508053,1.03744375
2.33,-0.679592894,0.0542900239
2.3325,0.639830928,0.0796552239
2.335,0.882838196,-1.04918748
2.3375,0.503979992,-0.769841781
2.34,0.169607969,0.0442898329
2.3425,0.306060918,0.581270025
2.345,-0.107452874,1.671393
2.3475,-0.445717858,0.163821177
2.35,-0.80083735,-0.235938537
2.3525,-1.11837209,-0.717969942
2.355,-0.163681104,-0.994863692
2.3575,0.914544586,-0.394206387
2.36,1.30081604,0.364504348
2.3625,0.945157385,1.12083133
2.365,-0.214549304,0.457636798
2.3675,-1.28422212,0.517190678
2.37,-1.472555,0.240298467
2.3725,-0.593176157,0.0569625127
2.375,0.536172871,-0.669425574
2.3775,1.15507626,-0.689254165
2.38,1.44431429,-1.07475407
2.3825,0.158841898,0.0267014721
2.385,-0.395531394,0.924200087
2.3875,-0.358302706,1.54356252
2.39,-0.554709575,0.869261712
2.3925,-0.466140274,-0.164989944
2.395,-0.22699371,-1.38531856
2.3975,-0.166114279,-1.44600974
2.4,0.546155366,-0.621673679
2.4025,1.21591466,0.0569664317
2.405,1.27083637,0.876453795
2.4075,-0.517312019,1.07079799
2.41,-1.11767244,-0.0764786369
2.4125,-1.37027138,-0.431625598
2.415,-0.678418165,-0.629757636
2.4175,0.529092462,-0.640321199
2.42,1.57274893,-0.849658403
2.4225,0.825454837,-0.425447469
2.425,-0.0944738549,-0.300603543
2.4275,-0.534163779,0.721619744
2.43,-0.847133326,1.48160308
2.4325,-0.774714494,1.11525288
2.435,-0.491319958,-0.419658822
2.4375,-0.296430548,-1.10846531
2.44,-0.148821356,-2.01327442
2.4425,0.52844506,-0.780410696
2.445,0.923026837,0.439421148
2.4475,0.682068068,1.69243046
2.45,-0.381033204,0.519484622
2.4525,-1.48777484,0.135832437
2.455,-1.11368248,0.152184655
2.4575,-0.597066566,-0.969258255
2.46,1.19858364,-0.761413733
2.4625,1.77676441,-0.185557737
2.465,0.905941982,0.284963867
2.4675,-0.244268523,-0.501831809
2.47,-0.711263225,0.140827752
2.4725,-0.629269641,0.793460279
2.475,-0.242141561,0.0654300239
2.4775,-0.16651201,-0.638483389
2.48,-0.330530778,-1.65885489
2.4825,0.234090325,-0.807265683
2.485,0.841159036,-0.888312585
2.4875,0.755540517,1.01427459
2.49,0.251365829,2.08727534
2.4925,-0.714069728,0.861648685
2.495,-1.57598954,-0.149823634
2.4975,-1.64452124,-0.730556915
""",
"""Time,Input,Output
0,-0.366661301,0.460316067
0.0025,1.24449349,-0.164691893
0.005,0.91489343,-1.49480411
0.0075,0.0731848764,-0.849860883
0.01,0.00581957724,1.13003713
0.0125,0.217211733,1.6867641
0.015,1.55631585,-0.649360207
0.0175,1.32380251,-1.6925356
0.02,0.221830455,-1.3143014
0.0225,-0.814953701,-0.500771271
0.025,-0.234419888,1.84258384
0.0275,1.3701673,0.431469273
0.03,1.0814955,-0.827108271
0.0325,0.294054559,-1.06209252
0.035,-0.526250472,0.118796417
0.0375,-0.416168062,0.767807494
0.04,0.486804145,1.13522022
0.0425,0.690179783,0.0130681233
0.045,-0.23180864,-0.321787856
0.0475,-1.11419317,0.324030126
0.05,-1.47098816,1.3110897
0.0525,-0.0870258371,1.31165777
0.055,0.122855861,-0.116100666
0.0575,-0.407793462,-1.16099938
0.06,-1.76614252,-0.120462962
0.0625,-1.28622177,1.45204829
0.065,0.3323706,1.61043377
0.0675,0.942959818,-0.00827763501
0.07,-0.177687782,-0.581182094
0.0725,-1.38920922,-0.56068345
0.075,-1.12677099,0.005091508
0.0775,0.229979014,0.372137198
0.08,1.08358073,-0.41594917
0.0825,0.482415988,-1.33815205
0.085,-0.216609631,-0.85045544
0.0875,-0.310524431,-0.319855256
0.09,0.476328388,0.319102348
0.0925,1.33455381,-1.01065278
0.095,1.22270984,-1.87344633
0.0975,-0.335258647,-0.815385016
0.1,-0.511283611,0.662401653
0.1025,0.701212226,0.731043477
0.105,1.33737087,-0.244963778
0.1075,1.24666023,-1.88825278
0.11,0.0767182409,-1.18077624
0.1125,-0.977998129,0.214837243
0.115,-0.355595437,1.50926887
0.1175,0.694461688,0.142375971
0.12,0.509752604,0.154067267
0.1225,-0.693269586,-0.0585875875
0.125,-1.20027175,0.0927738293
0.1275,-0.770758137,0.895148758
0.13,0.489989585,1.2979638
0.1325,0.516220612,-0.286335006
0.135,-0.804645176,-0.337423429
0.1375,-1.33481312,0.70809636
0.14,-0.863242365,1.09321208
0.1425,0.524860173,1.25164461
0.145,0.860570354,-0.166327831
0.1475,0.199947209,-0.774886159
0.15,-0.890680784,-0.583539103
0.1525,-0.269546023,0.638318841
0.155,0.925372621,0.578800927
0.1575,1.3074845,-1.40491687
0.16,1.02563488,-1.52671783
0.1625,-0.607714162,-1.03687675
0.165,-0.30662107,1.34699067
0.1675,0.964495789,0.74409749
0.17,1.05660506,-0.690137061
0.1725,0.487504239,-1.51553785
0.175,-0.514158198,-1.28756938
0.1775,-0.779371315,1.23597812
0.18,-0.0188130433,0.60555156
0.1825,1.27833737,0.402031919
0.185,0.571110802,-1.06253061
0.1875,-1.19783472,-0.339591702
0.19,-1.68945633,0.814169132
0.1925,-0.595283138,1.18674236
0.195,0.496712264,1.24007061
0.1975,0.055681201,-1.09389497
0.2,-1.18240382,-0.349405287
0.2025,-1.1911944,0.33707123
0.205,-0.190593893,0.978081864
0.2075,0.734592966,0.555198203
0.21,0.449055678,-0.539303493
0.2125,-0.0203047994,-0.921312443
0.215,-0.147942345,-0.0300973204
0.2175,0.146056952,0.638274053
0.22,1.0841421,0.929141887
0.2225,0.936217671,-0.781594209
0.225,0.219773742,-1.46431627
0.2275,-0.746745421,-0.0949039888
0.23,0.121192936,0.397603746
0.2325,1.32752501,0.491944183
0.235,0.625329248,-1.42138469
0.2375,-0.170131421,-1.00606894
0.24,-1.19624755,0.143244196
0.2425,-0.905404848,1.06994043
0.245,-0.0359435282,0.0250474845
0.2475,0.689696782,-0.371231384
0.25,-0.502924199,0.193834706
0.2525,-1.65999221,-0.114857949
0.255,-1.23018868,1.52275951
0.2575,0.0120320523,1.18775601
0.26,0.769085014,0.223208149
0.2625,0.0381748612,-0.831928501
0.265,-0.581479631,0.0792335692
0.2675,-0.682935577,2.12220601
0.27,0.774631171,0.287505039
0.2725,1.44877687,-0.251524321
0.275,0.980723866,-0.945526906
0.2775,-0.225713557,-1.28814641
0.28,-0.0739567226,-0.123479233
0.2825,0.755709002,0.643136307
0.285,1.45825424,-0.483626977
0.2875,0.211994835,-1.59819618
0.29,-0.560321388,-1.36365823
0.2925,-1.14972815,0.249509808
0.295,0.00993694277,0.865441671
0.2975,0.227464361,-0.0509599194
0.3,-0.237303647,-1.13267385
0.3025,-1.36237256,-0.564496655
0.305,-1.31835238,0.401037952
0.3075,-0.65515606,1.31379
0.31,0.41853574,0.607735179
0.3125,0.690618821,0.054278515
0.315,-0.570305445,-0.24907641
0.3175,-0.49295849,0.876413062
0.32,-0.374464948,1.46310696
0.3225,1.41168771,0.336717822
0.325,1.31528907,-0.765609273
0.3275,0.157995917,-1.10032712
0.33,-0.338440878,-0.246062745
0.3325,0.0530068953,-0.194519535
0.335,0.787143418,-0.0112674009
0.3375,1.1373539,-1.58989589
0.34,0.287253005,-0.876605214
0.3425,-0.904380235,-0.662401968
0.345,-0.715687957,0.799589372
0.3475,0.121319938,1.04514873
0.35,0.610801575,-0.693251627
0.3525,-0.36103807,-0.666005332
0.355,-1.32133459,-0.389250755
0.3575,-1.25064011,1.13418619
0.36,-0.442304589,1.921174
0.3625,0.746811893,0.433140809
0.365,-0.0351351279,-0.302287437
0.3675,-1.01305866,0.426339333
0.37,-0.470518678,1.2618237
0.3725,0.772326577,1.33618834
0.375,1.34544217,0.480870887
0.3775,1.39196197,-0.625084607
0.38,-0.243208581,-1.00341924
0.3825,-0.138527174,0.20512957
0.385,0.377029272,0.253435557
0.3875,1.48935374,-0.531248018
0.39,0.624538803,-1.18030892
0.3925,-0.503987136,-1.21827375
0.395,-1.12752934,-0.110113759
0.3975,-0.988889005,1.0203299
0.4,0.349691328,-0.190801107
0.4025,-0.0151223481,-1.03860502
0.405,-1.30649864,-0.106699073
0.4075,-0.81906446,0.398924913
0.41,-0.385724847,1.28825575
0.4125,0.975425463,2.10810025
0.415,0.954307893,0.0480801967
0.4175,-0.0243097282,0.436882316
0.42,-0.0478002028,0.183473877
0.4225,-0.112515113,1.3255392
0.425,1.4571391,0.821110779
0.4275,1.09228741,0.00220302885
0.43,0.211744204,-1.17562754
0.4325,-0.599271407,-1.23332315
0.435,-0.237051944,0.470922549
0.4375,0.526033642,0.225852267
0.44,0.696977987,-1.43579466
0.4425,-1.26562281,-1.03448201
0.445,-1.49942053,-0.649590389
0.4475,-1.10987332,0.947787448
0.45,-0.277310161,0.777974892
0.4525,0.0861148966,0.430929527
0.455,-0.593865913,0.00599442855
0.4575,-0.641583969,0.212816216
0.46,-0.570598893,0.866363352
0.4625,0.688157027,1.02622846
0.465,1.54529415,0.0986604646
0.4675,0.786935856,-0.91099381
0.47,-0.0727674779,-0.526516733
0.4725,-0.525578009,0.587862088
0.475,0.39391553,0.239068075
0.4775,1.321,-1.57150209
0.48,0.314215728,-1.31328949
0.4825,-0.969015526,-1.1030801
0.485,-1.14615623,-0.630217196
0.4875,-0.271290539,0.0551385441
0.49,0.659908511,-0.221718511
0.4925,0.213061732,-0.860351655
0.495,-1.33601826,-0.17295929
0.4975,-1.54017689,0.590568967
0.5,0.157318499,2.44069792
0.5025,1.21393946,0.890333703
0.505,1.07886244,0.673045604
0.5075,0.312237106,-0.288902569
0.51,-0.592680101,0.584303479
0.5125,0.882305366,2.06859671
0.515,0.866476151,-0.0946763927
0.5175,0.55755584,-0.836360385
0.52,-0.327127778,-1.35235785
0.5225,-0.873193396,-0.68038035
0.525,-0.65271474,0.678230243
0.5275,0.190441335,0.343315612
0.53,0.25344937,-1.29542714
0.5325,-0.749049586,-1.91558916
0.535,-1.25656339,-0.0645524369
0.5375,-1.12436507,1.48907531
0.54,0.570499285,0.838575734
0.5425,1.34540315,0.557365562
0.545,0.37466286,-1.07553614
0.5475,-0.425087727,0.961438445
0.55,0.00244908444,0.648256672
0.5525,0.660252414,0.297189215
0.555,1.16885603,-0.141532123
0.5575,0.541119171,-0.561997399
0.56,-0.929173954,-0.778919059
0.5625,-1.10309787,0.0234886388
0.565,0.127865986,0.539045839
0.5675,0.371089648,-0.711231232
0.57,-0.407300194,-0.931570689
0.5725,-1.73084897,-0.809867055
0.575,-1.11522115,0.458770657
0.5775,-0.217191331,1.38362339
0.58,1.12872624,0.216770871
0.5825,1.00881614,-0.378685656
0.585,-0.333302571,-0.135818921
0.5875,-0.771316898,0.366983818
0.59,0.409228933,1.41707818
0.5925,1.75414703,0.268461264
0.595,0.819800301,-0.49661927
0.5975,-0.584201354,-1.07683351
0.6,-1.31327352,-0.110716556
0.6025,-0.58847176,0.363561209
0.605,0.762048383,-0.361883551
0.6075,-0.0151216125,-1.57237341
0.61,-0.684005369,-0.72855004
0.6125,-1.51625525,0.388091382
0.615,-0.540476791,1.19125576
0.6175,0.908795179,1.19424647
0.62,1.21579179,-0.268067612
0.6225,-0.252846216,-1.0616674
0.625,-0.420677506,0.629698423
0.6275,0.630988376,2.05079569
0.63,1.59317907,0.563014354
0.6325,1.27328067,-0.607230252
0.635,-0.229855476,-1.25099724
0.6375,-0.9626122,-0.679102202
0.64,-0.917375949,0.979792282
0.6425,-0.0185865589,0.223794082
0.645,0.348748275,-0.689081101
0.6475,-0.535035824,-1.56077952
0.65,-1.50202613,-0.607557765
0.6525,-0.989408836,1.03544051
0.655,0.304805958,1.24360455
0.6575,1.08394635,-0.0344763183
0.66,0.749976723,-0.148229523
0.6625,0.120902401,0.840198943
0.665,0.0485984174,1.4837081
0.6675,0.926094903,1.37674264
0.67,1.22517963,0.384257999
0.6725,0.438657591,-1.24019033
0.675,-1.29869223,-0.284651694
0.6775,-1.5914686,0.913025145
0.68,0.0494804927,0.48162823
0.6825,0.391364045,-0.527031933
0.685,-0.239277725,-1.57000261
0.6875,-1.29619078,-1.13333776
0.69,-1.1248915,0.12297728
0.6925,0.26616699,1.04900816
0.695,1.12813899,0.989958011
0.6975,1.14112632,-0.00149659807
0.7,-0.0546220274,0.0939515469
0.7025,-0.515849707,0.8603378
0.705,0.384106842,1.15082137
0.7075,0.71819061,0.3846052
0.71,0.515447116,-1.2682011
0.7125,-0.770235324,-2.03298145
0.715,-1.59385422,-0.12198453
0.7175,-0.742144009,0.724560931
0.72,0.629311217,0.1776118
0.7225,0.471485953,-1.62189697
0.725,-0.185779548,-1.45943922
0.7275,-0.57341513,0.444414402
0.73,-0.523954349,1.48987353
0.7325,1.29240577,0.963662369
0.735,1.27550394,-0.218781554
0.7375,0.376817557,-0.619689596
0.74,-1.43223213,0.307736027
0.7425,-0.490033564,0.782444985
0.745,0.612028628,0.71659779
0.7475,0.501712895,-0.709408727
0.75,-0.519931844,-2.0232152
0.7525,-1.82013595,-1.74258344
0.755,-1.12464981,0.519903773
0.7575,0.0524010926,0.644541088
0.76,1.04505228,-0.607713925
0.7625,0.250061616,-0.404428566
0.765,-0.422317557,-0.607294795
0.7675,-0.19450056,0.818150591
0.77,0.790483255,1.24330805
0.7725,1.07843037,0.753403569
0.775,0.0631978413,-1.13156154
0.7775,-0.915614877,-1.10965743
0.78,-0.988435508,0.276809901
0.7825,0.000823378592,0.23767112
0.785,0.240383965,-0.297145089
0.7875,-0.218337527,-1.64247072
0.79,-0.472732949,-1.07577476
0.7925,-0.238021525,0.171150849
0.795,0.676994251,0.968772351
0.7975,1.49650031,0.0150113619
0.8,0.81114502,-0.436684395
0.8025,-0.05874869,-0.0895564942
0.805,-0.455332313,0.46256931
0.8075,-0.0883717228,1.02887617
0.81,0.523172447,0.0954002055
0.8125,-0.0863906279,-1.31263603
0.815,-1.05400714,-0.585827181
0.8175,-1.31281638,-0.179268125
0.82,-0.619441011,0.233260301
0.8225,0.818504949,-0.0806160912
0.825,1.01064984,-0.838585834
0.8275,-0.0450798493,-0.403878377
0.83,-0.32921802,0.307977175
0.8325,0.299347758,1.08179834
0.835,1.25983113,0.867968024
0.8375,0.979210195,0.220385342
0.84,-0.389945861,-0.250089716
0.8425,-1.20185007,-0.48015603
0.845,-1.48369482,1.25867455
0.8475,0.29862886,-0.745506443
0.85,0.477573085,-0.40259299
0.8525,-0.0962250433,-1.42005486
0.855,-0.86479656,-0.908247251
0.8575,0.125142104,0.995389463
0.86,1.07825811,0.582014634
0.8625,1.40492146,0.167776115
0.865,0.593920879,-0.502735043
0.8675,-0.408391792,0.24417215
0.87,-1.00117455,0.648246466
0.8725,0.0519545515,0.706524964
0.875,0.793629887,0.00960280747
0.8775,0.00882590636,-0.795355738
0.88,-0.782625337,-1.58985233
0.8825,-1.09544745,0.240222063
0.885,0.479358041,0.485603815
0.8875,1.38940185,-0.0925909322
0.89,1.00633544,-0.586519567
0.8925,-0.053706102,0.546051354
0.895,-0.527476798,1.19203965
0.8975,0.340596891,1.02164276
0.9,1.09576124,0.280156334
0.9025,0.354207934,-0.540362493
0.905,-1.20712012,-1.62349206
0.9075,-1.13099508,-0.700745215
0.91,-0.600356547,0.779944563
0.9125,0.541288204,0.128573812
0.915,0.406152791,-0.901910097
0.9175,-0.322479457,-1.4471123
0.92,-0.357123657,-0.319962951
0.9225,0.15094964,1.19283916
0.925,1.32216095,1.42271372
0.9275,1.45366847,-0.16585494
0.93,-0.327111306,-0.822174362
0.9325,-1.74441922,0.406583767
0.935,-1.08814049,0.9934513
0.9375,0.00430795857,0.184388769
0.94,1.05129343,-1.10547188
0.9425,-0.499633178,-1.59164045
0.945,-0.83939052,-1.30326101
0.9475,-0.0436385726,0.591995733
0.95,1.03136527,0.333777256
0.9525,1.52553259,-0.30328847
0.955,0.419424746,-0.300305678
0.9575,-0.672067196,0.54686416
0.96,-1.16125271,1.38964583
0.9625,0.352154854,0.989853355
0.965,0.506859375,-0.198514872
0.9675,-0.580359265,-2.30155195
0.97,-1.02727751,-0.72002432
0.9725,-0.872337453,-0.296507013
0.975,0.736749719,1.26594395
0.9775,1.2755753,-0.46547698
0.98,0.539346499,-1.13666968
0.9825,-0.537290394,-0.0887095387
0.985,-0.820378671,1.19175364
0.9875,-0.056384592,1.10571313
0.99,0.822513398,0.41863893
0.9925,-0.531409706,-0.989297579
0.995,-1.19704697,-1.02139445
0.9975,-0.986120921,0.938741528
1,0.451527278,0.542356804
1.0025,0.826143196,-1.048338
1.005,0.91980791,-0.812838074
1.0075,-0.500722954,-0.715228015
1.01,-0.323808114,0.868088687
1.0125,-0.0490236482,1.23742774
1.015,1.20294987,0.462662331
1.0175,0.351758332,-0.372234032
1.02,-0.727903906,-0.827880973
1.0225,-1.58505918,-0.864893313
1.025,-0.63573066,1.28555883
1.0275,0.855424503,-0.56256353
1.03,1.21287797,-1.16608804
1.0325,0.178463895,-1.29570005
1.035,-0.683863731,0.336329906
1.0375,0.148323557,0.568364034
1.04,0.775332084,1.14725046
1.0425,0.785467597,-0.344649462
1.045,-0.237582963,-0.0492392215
1.0475,-1.71676444,-0.287874396
1.05,-1.29306814,1.69206677
1.0525,0.141481175,0.141515101
1.055,0.84362105,-0.686231505
1.0575,0.367834451,-1.47579785
1.06,-0.392604638,-0.750670417
1.0625,-0.280821336,0.41920528
1.065,0.947371931,0.81206464
1.0675,1.01259055,-0.0470413537
1.07,0.00897978159,-0.81808129
1.0725,-0.94941295,0.406765852
1.075,-1.44332467,0.450768086
1.0775,-0.0740965077,0.943645349
1.08,0.399265112,0.134122261
1.0825,0.392056223,-1.6705976
1.085,-0.448766651,-1.48374606
1.0875,-0.686318391,-0.464369205
1.09,0.453790027,0.44189557
1.0925,1.23477376,0.70342551
1.095,0.610171584,-0.85706271
1.0975,-1.4213717,-0.147244774
1.1,-1.62807258,1.03299636
1.1025,-0.235525981,1.33803264
1.105,0.793691063,-0.225346617
1.1075,0.669194389,-0.600771503
1.11,0.173359892,-1.78473777
1.1125,-0.658265336,0.0699131924
1.115,0.371201773,0.713538429
1.1175,1.44105301,0.907959718
1.12,1.15570998,-0.517339652
1.1225,-0.730355674,-0.566552157
1.125,-1.39415287,0.937235534
1.1275,-1.27264573,1.48864864
1.13,0.516096289,0.655039902
1.1325,0.98418213,-1.42509182
1.135,0.264188921,-1.63773696
1.1375,-0.0561827239,0.220432505
1.14,0.177692911,1.52027322
1.1425,0.720506475,0.949418861
1.145,0.853719619,-0.00114213339
1.1475,-0.167408127,-0.681314221
1.15,-1.61533975,0.207456522
1.1525,-1.29893679,1.52502163
1.155,0.107995652,0.98920787
1.1575,1.12538097,-1.22083293
1.16,0.639434899,-0.99344163
1.1625,-0.49270704,-1.1717618
1.165,-0.404073471,0.298382436
1.1675,1.20705686,1.26588803
1.17,1.25734492,0.471613426
1.1725,0.418802659,-0.37810213
1.175,-1.06658249,0.463870921
1.1775,-1.15540185,0.768748416
1.18,0.30068444,1.0657308
1.1825,0.600005575,-0.258752456
1.185,0.555392413,-1.68546791
1.1875,-0.452893525,-1.21328293
1.19,-0.446777727,-0.0894184658
1.1925,0.740427484,1.19861658
1.195,1.16463564,0.157507452
1.1975,0.145190827,-0.708677997
1.2,-0.565210495,-0.544713951
1.2025,-1.76221372,1.61860822
1.205,0.0788121661,1.39588741
1.2075,0.815529936,0.0926687527
1.21,0.707978956,-1.14630244
1.2125,0.0277099962,-0.69927292
1.215,-0.737613741,0.217972675
1.2175,0.223903475,0.93690881
1.22,0.740805169,0.737295753
1.2225,0.597920898,-0.28977198
1.225,-0.861846512,-0.164342872
1.2275,-1.36078127,0.130689816
1.23,-0.597619088,1.36489392
1.2325,0.728721679,0.61166378
1.235,1.11575859,-0.206350171
1.2375,0.27290984,-2.30825212
1.24,0.000345462733,-0.627342406
1.2425,-0.683490612,0.569415739
1.245,1.05321368,0.329238048
1.2475,0.0748841607,-0.0797822209
1.25,-0.665970895,-0.46489754
1.2525,-1.31843176,-0.0203722554
1.255,-0.655384016,0.945222432
1.2575,0.942316583,0.896255178
1.26,1.77577104,-0.977616021
1.2625,0.646886657,-1.39308933
1.265,-0.313455099,-0.565528869
1.2675,-0.982669068,1.15905448
1.27,0.075048928,0.731986609
1.2725,0.202341544,0.290729651
1.275,-0.203436985,0.129069876
1.2775,-1.22547899,-1.05922831
1.28,-0.700487932,1.06667113
1.2825,0.560702587,0.129094308
1.285,1.18792656,-0.771200772
1.2875,0.933645486,-0.952574406
1.29,-0.351766433,-0.681580651
1.2925,-0.90688686,0.73971519
1.295,-0.51294369,2.11167578
1.2975,0.636818946,1.0190675
1.3,0.0791967593,0.129616824
1.3025,-0.376158613,-0.773999406
1.305,-0.672452705,0.0132242896
1.3075,0.1033467,0.377165465
1.31,1.24278859,-0.242737916
1.3125,0.902413284,-1.16433754
1.315,-0.908502713,-0.561730176
1.3175,-1.46555518,0.794728384
1.32,-0.658231011,1.48957434
1.3225,0.491479757,1.08618184
1.325,0.469523563,0.0859855282
1.3275,-0.394512178,-1.2869933
1.33,-0.344737168,-0.171566135
1.3325,0.36717666,-0.117266682
1.335,0.83268608,-0.626433444
1.3375,0.894985789,-0.457069914
1.34,-1.04952072,-0.516726273
1.3425,-1.79093399,-0.15158066
1.345,-0.778756263,1.07321047
1.3475,0.199077072,1.42965763
1.35,1.52772468,-0.792883729
1.3525,0.322009918,-1.45362633
1.355,-0.301242617,-0.284588791
1.3575,-0.356980633,0.758068699
1.36,0.272459555,0.649671502
1.3625,0.69587609,-0.186297992
1.365,-0.401418696,-0.211868049
1.3675,-1.19524273,0.429971429
1.37,-0.807677528,0.891331866
1.3725,1.01667341,0.370675265
1.375,1.72785466,-1.34481336
1.3775,0.850403327,-1.52877227
1.38,-0.927019404,-0.661544866
1.3825,-0.903801549,-0.36821307
1.385,-0.138168285,2.12135262
1.3875,0.386407751,0.19584349
1.39,0.266740746,0.111048134
1.3925,-0.369456246,-0.794194311
1.395,-0.520148442,-0.049149883
1.3975,0.189152552,0.699671936
1.4,1.46361177,-0.267416264
1.4025,0.875620227,-1.56009373
1.405,-0.783682708,-0.598888336
1.4075,-1.24733768,0.454465166
1.41,-0.599142634,1.91629728
1.4125,0.407733297,0.961558321
1.415,0.802012654,-1.01578287
1.4175,0.0793881934,-0.0231898223
1.42,-0.445345095,-0.318024257
1.4225,0.514847421,0.642241776
1.425,1.07305824,0.574014031
1.4275,0.567175136,-0.594722282
1.43,-1.05507207,-0.198767058
1.4325,-1.46005423,0.464928005
1.435,-0.617383821,1.05214419
1.4375,1.21307877,0.979900603
1.44,1.33402673,-0.521718723
1.4425,0.147087706,-1.3171222
1.445,-0.662450338,-0.97731841
1.4475,-0.453504814,0.15706503
1.45,0.1523746,1.23270918
1.4525,0.778341279,-0.526353119
1.455,-0.300108017,-0.186394568
1.4575,-0.679910745,0.871457935
1.46,-0.553908525,0.849378035
1.4625,1.22087971,1.58564774
1.465,1.29096216,-1.08650109
1.4675,0.137376064,-1.43822386
1.47,-0.474333569,-0.670499927
1.4725,-1.25220334,1.54793386
1.475,-0.602178912,1.96164924
1.4775,0.729770188,0.748282519
1.48,0.309103224,-1.35260564
1.4825,-0.0979504277,-0.354124028
1.485,-0.641021249,0.0670203584
1.4875,0.424309371,0.75748134
1.49,1.03822743,-0.299567991
1.4925,0.134553463,-0.207279434
1.495,-1.2817215,-0.26043184
1.4975,-1.51025373,1.21135615
1.5,-0.118326278,1.04403301
1.5025,1.2290453,0.307045186
1.505,1.0762695,-0.123835047
1.5075,-0.0456729341,-1.53051371
1.51,-0.524470758,-0.765263997
1.5125,-0.352931978,1.08498104
1.515,0.233158864,0.22874975
1.5175,0.466112431,0.124721594
1.52,-0.0860491793,-0.326471834
1.5225,-0.695808198,0.695112689
1.525,0.691708796,1.02597467
1.5275,1.57115812,0.274579483
1.53,1.03221965,-1.28330221
1.5325,-0.795564212,-1.7724148
1.535,-1.77021764,-0.00921154914
1.5375,-0.720576847,1.84221687
1.54,0.337419255,1.13512005
1.5425,0.789303497,0.06269364
1.545,0.595939574,-0.482140748
1.5475,-0.968629174,-0.361808961
1.55,-0.771753208,-0.221089039
1.5525,0.00823395638,0.720361098
1.555,0.51763357,-0.0944629824
1.5575,-0.491492538,-1.01321839
1.56,-1.45236612,0.870247218
1.5625,-0.701636418,1.41244334
1.565,0.516318811,0.851092124
1.5675,1.25337175,-1.21747384
1.57,0.724388678,-1.8036871
1.5725,-0.780577251,-1.24558081
1.575,-1.19448927,0.720046504
1.5775,-0.249074491,0.890841644
1.58,0.77504143,0.735723947
1.5825,0.377889002,-0.621667509
1.585,-0.340687974,-1.63737616
1.5875,-0.0289817562,0.559147797
1.59,0.0452595368,0.360543132
1.5925,1.04851826,-0.412614825
1.595,0.053023863,-1.1356686
1.5975,-1.32356389,-0.465732717
1.6,-1.4721593,0.444043316
1.6025,0.0109429405,1.35694127
1.605,1.40867784,0.827129113
1.6075,1.31111457,-0.838432572
1.61,0.248503427,-1.29370636
1.6125,-0.636784629,-0.166057341
1.615,-0.522768814,0.0965460857
1.6175,0.0834743519,0.966463281
1.62,0.30485828,0.191624668
1.6225,0.138888043,-0.61274146
1.625,-0.413459994,0.0216963147
1.6275,-0.0715017376,1.07470855
1.63,0.6468235,0.0959098698
1.6325,0.188727838,-1.68272636
1.635,-1.37782056,-0.782823573
1.6375,-1.41240719,-0.0157301327
1.64,-0.618362254,1.23375133
1.6425,0.880513956,1.62582753
1.645,1.43450085,0.124575517
1.6475,0.758405107,-0.842663291
1.65,-0.893928732,-0.478069331
1.6525,-0.937029552,-0.206465164
1.655,0.190498155,0.285253411
1.6575,0.234109708,0.213380484
1.66,-0.276245027,-0.561018104
1.6625,-0.0903616939,0.548548326
1.665,-0.356353082,0.98782366
1.6675,0.682681049,0.46452556
1.67,1.02980886,-1.12141649
1.6725,-0.111623177,-1.31746597
1.675,-1.57873597,-0.367255834
1.6775,-0.923461934,1.31277487
1.68,0.299921655,1.45199405
1.6825,1.22593218,0.481970835
1.685,0.64836602,-1.15742588
1.6875,-0.350461598,-1.00392657
1.69,-0.670121182,0.417522828
1.6925,-0.535891809,0.163353108
1.695,0.6945576,0.0641783281
1.6975,0.337055881,-0.100721474
1.7,0.00321764906,-0.494758874
1.7025,-0.453223945,0.721353211
1.705,0.255803379,1.1184274
1.7075,0.527489441,-0.30698567
1.71,0.607066565,-1.78407775
1.7125,-1.04074305,-0.482490399
1.715,-1.64471713,0.470860691
1.7175,-0.0604382405,1.32008828
1.72,1.01169028,1.31550155
1.7225,0.737472468,-0.77503293
1.725,-0.198023935,-0.851389046
1.7275,-1.45756937,-0.207261262
1.73,-1.17514793,0.872864469
1.7325,0.491414531,-0.0564067847
1.735,0.81862646,0.714779562
1.7375,-0.239379352,-0.366813701
1.74,-0.682166814,0.0138432066
1.7425,-0.377331791,0.29409025
1.745,0.586985133,0.970792535
1.7475,0.812842567,-1.18331956
1.75,0.0234097399,-1.55714314
1.7525,-1.10579939,-0.576781903
1.755,-0.346707505,0.891262614
1.7575,1.12319884,1.27758412
1.76,1.63201499,0.00172049414
1.7625,0.894168519,-1.68635865
1.765,-1.22455979,-1.16122305
1.7675,-1.60711168,0.467581882
1.77,-0.595352606,0.230612064
1.7725,0.70040475,-0.404319068
1.775,1.06946458,-0.637661835
1.7775,-0.0642932144,-0.465055981
1.78,-0.299663068,0.498661595
1.7825,0.433413426,1.34845594
1.785,0.17991925,-0.0726108384
1.7875,-0.0614212002,-0.901440983
1.79,-1.00896945,-0.460673105
1.7925,-0.152466843,1.38428128
1.795,0.691411138,1.28019006
1.7975,1.45963177,1.01984292
1.8,0.774099172,-1.30563102
1.8025,-1.17103389,-2.08850726
1.805,-1.24362379,-0.675820871
1.8075,-0.302626817,0.536097284
1.81,1.06580725,1.06259932
1.8125,1.30909141,-0.524178808
1.815,0.00683333286,-0.107886948
1.8175,-1.05082296,0.642313804
1.82,-0.731838822,0.479821163
1.8225,0.134425574,-0.520180627
1.825,0.282311578,-0.551374044
1.8275,-0.244100934,-0.220178412
1.83,-0.955957914,0.904447836
1.8325,0.189906794,1.53276994
1.835,0.654718153,0.524753058
1.8375,0.80829033,-0.885224713
1.84,-0.665309605,-1.1796869
1.8425,-1.36192169,-0.997257007
1.845,-0.357636513,1.13365071
1.8475,1.33134768,1.16630137
1.85,1.8691078,-0.111268194
1.8525,0.539978294,-0.724403364
1.855,-1.097121,-1.07156707
1.8575,-0.900325095,0.67042437
1.86,-0.390952963,0.0903367757
1.8625,0.939850728,0.342932389
1.865,0.689698056,-0.377671925
1.8675,-0.754104371,0.320324663
1.87,-0.739135035,0.48061152
1.8725,0.0972051587,0.766094408
1.875,0.469334078,-0.284139067
1.8775,0.104071902,-1.85779096
1.88,-0.713540769,-0.554909763
1.8825,-0.412942855,1.09269386
1.885,0.767110702,2.05210994
1.8875,1.09467836,0.901905478
1.89,0.239752788,-0.888209443
1.8925,-0.847067181,-1.02797334
1.895,-1.79943792,-0.207652388
1.8975,0.298159425,1.23962365
1.9,1.39937372,0.236479536
1.9025,1.16660806,-0.453920002
1.905,-0.18678004,-1.33744295
1.9075,-1.5189352,0.07944073
1.91,-0.805646174,0.70879819
1.9125,0.656603468,0.500470721
1.915,0.295253518,-1.25312942
1.9175,0.0921799671,-0.498281187
1.92,-0.507070425,0.507753253
1.9225,-0.152368442,1.41459261
1.925,0.55535691,0.453623221
1.9275,0.676597122,-1.10370956
1.93,-0.754094136,-2.16507815
1.9325,-1.28695332,0.162062584
1.935,-0.110915642,1.79579391
1.9375,1.44319825,0.817964187
1.94,0.840449573,-0.77269162
1.9425,-0.571076616,-1.63327942
1.945,-1.55897794,-0.706908705
1.9475,-1.13761922,0.455403056
1.95,0.734836247,-0.203014905
1.9525,1.20461051,-0.131424052
1.955,0.36012675,-0.817917195
1.9575,-0.811082574,0.0137919789
1.96,-0.977102183,0.795791852
1.9625,0.254586664,0.411544326
1.965,0.600439737,-0.761195754
1.9675,0.669685657,-1.29133392
1.97,0.0307685528,-0.414208169
1.9725,-0.122782633,1.13316412
1.975,0.131853074,0.480723885
1.9775,0.269611634,-1.05124957
1.98,-0.263246035,-1.29606845
1.9825,-0.777288219,-1.04084293
1.985,-0.484148758,0.348165632
1.9875,1.15578035,1.88275674
1.99,1.28188811,-0.144506739
1.9925,0.378969552,-0.742762957
1.995,-1.17773851,-1.33323988
1.9975,-1.62113495,-0.0579620368
2,0.0276298265,0.550721546
2.0025,1.32637895,0.300846748
2.005,0.968484622,0.514068425
2.0075,-0.111850786,-0.0743388519
2.01,-1.53071927,0.328435711
2.0125,-0.800461482,0.0545456696
2.015,0.980120675,-0.267165918
2.0175,0.990663018,-0.736023869
2.02,-0.00527209803,-0.49825153
2.0225,-0.491775503,1.22340258
2.025,-0.276215551,1.17286479
2.0275,0.62315689,0.151116707
2.03,0.231057784,-1.29578511
2.0325,-0.142884547,-1.62124364
2.035,-1.36182721,0.0604245548
2.0375,-0.207326323,0.853254481
2.04,1.34406436,0.759960972
2.0425,0.735907833,-0.466541592
2.045,-0.981051175,-1.68613739
2.0475,-1.23862037,-0.625589356
2.05,-0.342102824,0.519658726
2.0525,1.09477636,0.828853138
2.055,1.33881603,0.0508911716
2.0575,0.474221185,-0.493657029
2.06,-1.37889562,-0.973877163
2.0625,-1.10826175,0.526557917
2.065,-0.223596911,0.485872663
2.0675,1.74927474,-0.331136578
2.07,1.23430213,-1.02398158
2.0725,-0.422716092,0.271917105
2.075,-1.28590849,1.18547583
2.0775,-0.145038839,0.501758483
2.08,0.57046434,-0.721657758
2.0825,0.34492362,-1.01813908
2.085,0.00160124429,-0.215507303
2.0875,-0.944106422,0.889366819
2.09,0.200982654,0.837093182
2.0925,0.469293941,0.675198599
2.095,-0.0776979359,-1.64189237
2.0975,-0.798120764,-0.847680519
2.1,-0.130981633,-0.551571335
2.1025,0.578192586,1.62828282
2.105,1.07144313,1.08307567
2.1075,0.339750446,-0.065494371
2.11,-1.03707856,-1.55426227
2.1125,-1.48801133,0.155107309
2.115,-0.185566132,0.300688111
2.1175,1.43140809,0.848427117
2.12,1.26904857,0.270212756
2.1225,-0.146344068,-0.575118438
2.125,-1.0713949,-0.211070179
2.1275,-0.926921792,1.01729277
2.13,0.908508494,-0.318593893
2.1325,1.08560852,-1.29916284
2.135,0.363812414,-0.0719089491
2.1375,-0.792682563,0.856055985
2.14,-0.870904707,0.851341303
2.1425,0.125201687,0.311721138
2.145,0.642049996,-1.28402187
2.1475,0.456587161,-2.17533317
2.15,-0.589482687,-0.263809072
2.1525,-0.276016847,1.72354838
2.155,0.578630963,1.04145929
2.1575,-0.0427421634,0.121383434
2.16,-0.260698554,-1.36545484
2.1625,-1.00633766,-1.14789234
2.165,0.0896085151,1.3656443
2.1675,1.01190266,0.72775043
2.17,0.645395099,0.993445275
2.1725,-0.0114687525,-0.684700744
2.175,-1.35533349,-1.27976125
2.1775,-0.93800963,-0.0559242766
2.18,0.887887603,0.95327622
2.1825,1.29448007,-0.145497133
2.185,0.696336968,-0.360126535
2.1875,-1.38005058,-0.220268125
2.19,-1.3264472,1.02191493
2.1925,0.0654090798,0.0550710574
2.195,1.58451383,-0.186021626
2.1975,1.37787749,-1.0902611
2.2,-1.06300146,-0.0317264022
2.2025,-1.66277113,1.30617067
2.205,-0.802839176,0.789346345
2.2075,0.602474346,-0.299541064
2.21,1.33384624,-1.16697012
2.2125,-0.340341551,-1.0375177
2.215,-1.07807894,0.852334018
2.2175,-0.286684353,1.81241521
2.22,0.7170029,0.357605635
2.2225,0.74011266,-1.2396311
2.225,-0.159642802,-0.990876681
2.2275,-0.885074891,0.287762754
2.23,-0.401304205,1.60524208
2.2325,0.492970127,1.19734389
2.235,0.469066579,-1.02889558
2.2375,-0.0577151946,-1.52914902
2.24,-0.66519174,-0.592128615
2.2425,-0.195454366,0.808273052
2.245,1.21116877,1.26257521
2.2475,0.297281443,-0.488705499
2.25,-0.102366699,-1.43041433
2.2525,-1.08505925,-0.114818041
2.255,-0.447303793,0.487510801
2.2575,1.03211871,0.682535626
2.26,1.5349467,0.277336159
2.2625,-0.509745163,-0.82936973
2.265,-1.72629191,-0.217545654
2.2675,-1.25528683,0.360670186
2.27,0.702422874,0.542901262
2.2725,1.29583964,0.0119453952
2.275,0.620413284,-0.6656615
2.2775,-0.648255289,0.185345272
2.28,-1.35806927,1.16225264
2.2825,-0.0264286281,0.0657332205
2.285,0.934631984,-0.00541862291
2.2875,0.997294908,-1.08771672
2.29,-0.415817697,-0.562370292
2.2925,-0.7707398,1.21190838
2.295,-0.484613507,1.58582155
2.2975,0.916590614,-0.705279756
2.3,1.05204358,-1.98774126
2.3025,0.17202276,-0.908429259
2.305,-0.914033282,0.47684838
2.3075,-0.568600366,1.08831606
2.31,-0.109150814,0.807712576
2.3125,0.482361348,-0.6595377
2.315,0.423031951,-1.18559314
2.3175,-0.0814933535,-0.335292985
2.32,-0.32948093,1.09532148
2.3225,0.331118641,1.07873389
2.325,0.149087686,0.0169566798
2.3275,-0.291741324,-0.761526801
2.33,-0.732945595,-0.609948387
2.3325,0.0059218223,0.929562096
2.335,1.12551945,1.20607059
2.3375,0.297610267,-0.0119035053
2.34,-0.525772487,-0.958259403
2.3425,-1.4314911,-0.318147657
2.345,0.0995682552,-0.380445857
2.3475,0.738517476,0.43869071
2.35,1.30239166,0.280289256
2.3525,-0.357509712,-0.0387139401
2.355,-1.59022307,-0.279666948
2.3575,-0.505538783,0.233954152
2.36,0.616371914,-0.022643947
2.3625,1.65015403,-0.0202124964
2.365,0.169260229,-0.841888679
2.3675,-1.49822213,-0.4309951
2.37,-1.13007554,1.58778932
2.3725,0.507995066,-0.025928722
2.375,1.93445134,-0.168675416
2.3775,0.681724444,-1.33953568
2.38,-0.376954253,-0.257981709
2.3825,-1.09665458,0.706070973
2.385,-0.330702361,1.56282535
2.3875,1.19362539,-0.334228625
2.39,1.00823316,-1.4288404
2.3925,-0.135626581,-0.502728076
2.395,-0.795960654,0.319634646
2.3975,-0.201458733,1.60590462
2.4,0.376346582,0.216835555
2.4025,0.843338533,-0.625676477
2.405,0.0712847893,-1.25841582
2.4075,-0.89354105,0.399002188
2.41,-0.410688797,2.11004083
2.4125,0.575661138,0.539276069
2.415,0.493196885,-0.596930461
2.4175,0.153311488,-1.25653774
2.42,-0.348617425,-0.515629283
2.4225,-0.529919013,1.46510603
2.425,0.447112192,1.39249309
2.4275,0.279380763,-0.411540438
2.43,-0.265979604,-0.929365256
2.4325,-0.600321711,-0.254054421
2.435,-0.230341322,0.0356645192
2.4375,0.302728863,1.27784952
2.44,0.536618105,-0.113728656
2.4425,-0.140953182,-0.597622375
2.445,-0.40681674,-0.405947646
2.4475,0.440660505,0.425104678
2.45,1.34048862,0.926774274
2.4525,0.828869888,0.0367939791
2.455,-0.757430827,-0.500857936
2.4575,-1.07423505,-0.496828913
2.46,-0.191990516,0.290661758
2.4625,0.953083437,1.12234103
2.465,0.546624732,-0.278605723
2.4675,-0.236848982,-1.10217368
2.47,-1.53649327,-0.813044281
2.4725,-0.95414205,0.251970503
2.475,1.07683766,0.845089159
2.4775,1.65337804,0.160827602
2.48,-0.319816842,-0.787390767
2.4825,-1.3701514,0.0833840258
2.485,-1.06766033,1.82740467
2.4875,-0.0251338639,0.635076058
2.49,1.28209878,-0.495716138
2.4925,0.304696034,-1.07056686
2.495,-0.965123084,-0.50467776
2.4975,-1.53062254,1.51301397
"""]
if __name__ == "__main__":
    main()
