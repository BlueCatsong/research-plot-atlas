"""短时傅里叶时频图  /  STFT spectrogram   ·   stft
瞬时频率变化
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_stft.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   tide   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   wash   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   balance   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
参考入口  https://docs.scipy.org/doc/scipy/reference/signal.html  ·  https://matplotlib.org/stable/gallery/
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
        "seed": 1610264114,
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
        "seed": 1190395784,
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
        "seed": 838127390,
    },
]
KEY = "stft"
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
0,-0.0157602762,-1.10755724
0.0025,0.496708051,-0.890283243
0.005,1.01264149,-0.268976509
0.0075,1.35124854,-0.152866107
0.01,1.53827313,-0.30486652
0.0125,1.29233052,-1.05034956
0.015,1.13829317,-0.799772828
0.0175,0.86098296,0.297857555
0.02,0.382712551,0.441125011
0.0225,-0.0951673901,0.960046791
0.025,-0.234844046,1.45030625
0.0275,-0.507292623,1.52631709
0.03,-0.592239832,1.15748698
0.0325,-0.528847507,1.08330215
0.035,-0.333994842,0.98225738
0.0375,-0.000318370655,0.910879276
0.04,0.439425707,-0.35973757
0.0425,0.365737508,0.241210067
0.045,0.799095856,-0.48895829
0.0475,0.66371165,-0.682339647
0.05,0.559538421,-0.567407016
0.0525,0.376075137,-0.58768858
0.055,-0.292674653,0.065472794
0.0575,-0.405080839,0.237046351
0.06,-0.839254487,0.553485334
0.0625,-1.2354396,0.76045387
0.065,-1.42917837,0.370514385
0.0675,-1.41541074,0.330473729
0.07,-1.36729287,0.342221153
0.0725,-0.808899446,-0.0210530816
0.075,-0.374016719,-0.176550014
0.0775,0.0124464683,-0.909080311
0.08,0.342644991,-1.40865486
0.0825,0.884103645,-1.13808091
0.085,1.32990707,-1.56202824
0.0875,1.36897408,-1.79739673
0.09,1.4296655,-0.780266098
0.0925,1.10716107,-0.88379317
0.095,0.672875052,-0.0830623199
0.0975,0.376818948,0.521963317
0.1,-0.122196223,1.10924892
0.1025,-0.542822356,1.33992385
0.105,-0.71470724,1.74866331
0.1075,-0.801864821,1.53059207
0.11,-0.572498262,1.40478952
0.1125,-0.533585268,1.06241988
0.115,-0.132753841,0.453289083
0.1175,0.147664668,0.255021371
0.12,0.574703985,-0.524563392
0.1225,0.515371172,-0.815116846
0.125,0.442670831,-0.785207632
0.1275,0.517648735,-0.927359773
0.13,0.0954231635,-0.348746459
0.1325,0.0575013446,-0.41816732
0.135,-0.499101174,-0.0711665543
0.1375,-0.790678893,0.747141089
0.14,-0.965360946,0.130400094
0.1425,-1.10761023,0.177719621
0.145,-0.948152998,1.08637011
0.1475,-0.671123219,0.282528803
0.15,-0.481550366,0.740428328
0.1525,0.155638422,-1.02187804
0.155,0.750903144,-0.779171781
0.1575,1.15805506,-0.655326787
0.16,1.46964155,-1.17002158
0.1625,1.48790538,-0.974979789
0.165,1.22393671,-0.413120205
0.1675,1.1226483,-0.232528451
0.17,0.880407245,0.659064853
0.1725,0.358232877,0.703183001
0.175,-0.34079408,1.07531645
0.1775,-0.738362271,1.87576219
0.18,-0.957576275,2.00653698
0.1825,-1.33003872,1.13699917
0.185,-1.48701339,1.85527909
0.1875,-1.21057771,0.993883852
0.19,-0.903853459,0.135161839
0.1925,-0.45775549,-0.798601605
0.195,-0.0252707529,-0.506920375
0.1975,0.257301483,-0.974142322
0.2,0.604819113,-1.31101978
0.2025,0.873827893,-1.82151255
0.205,0.657788322,-1.11372145
0.2075,0.564795377,-0.850643735
0.21,0.304097089,-0.607255163
0.2125,0.282827703,0.225242736
0.215,-0.180783785,0.237736234
0.2175,-0.390409219,0.565154084
0.22,-0.508608858,0.0340313056
0.2225,-0.52298852,0.341406624
0.225,-0.506669562,0.389218821
0.2275,-0.141337781,-0.151028564
0.23,0.189490422,0.410467842
0.2325,0.520672272,0.00653283804
0.235,0.551421223,-0.551796547
0.2375,0.792769624,0.192883322
0.24,0.839258184,-0.56454082
0.2425,0.522699342,-0.535277362
0.245,0.210126743,-0.635041017
0.2475,-0.104588201,0.463866334
0.25,-0.618610416,0.459032891
0.2525,-0.791746651,0.729727056
0.255,-1.22799447,0.801662184
0.2575,-1.33735796,0.851833907
0.26,-1.10517724,0.67069094
0.2625,-0.966088574,-0.25600044
0.265,-0.630846849,-0.498191875
0.2675,-0.118198241,-0.163514293
0.27,0.569368039,-1.2342518
0.2725,0.993509568,-1.03677975
0.275,1.35725562,-0.980112691
0.2775,1.53146169,-1.0720455
0.28,1.64014525,-0.965216885
0.2825,1.300996,-0.467885321
0.285,0.878977997,0.0727457451
0.2875,0.160589528,0.819324742
0.29,-0.0776985363,0.864535359
0.2925,-0.783220794,1.31283636
0.295,-1.17197484,1.21418045
0.2975,-1.19750725,1.67677498
0.3,-1.22611873,1.15928925
0.3025,-1.27363729,0.842728727
0.305,-1.06535213,0.133694917
0.3075,-0.593085108,-0.00232490161
0.31,-0.101544225,-0.987583921
0.3125,0.540118473,-1.13812523
0.315,0.929697608,-1.59932438
0.3175,1.03620373,-1.65664657
0.32,1.20474957,-1.1626698
0.3225,1.08386595,-1.0469625
0.325,0.807257857,-0.68570145
0.3275,0.622227097,0.34946358
0.33,-0.0429016352,0.244130482
0.3325,-0.25346701,0.892348111
0.335,-0.612031085,0.526833767
0.3375,-0.714929136,1.17235922
0.34,-0.724574941,0.660941568
0.3425,-0.622544073,0.867340215
0.345,-0.456213612,0.825141636
0.3475,-0.186106878,-0.543101871
0.35,0.175088253,-0.268614376
0.3525,0.169932604,-0.978252532
0.355,0.359366442,-1.48263135
0.3575,0.555027528,-0.395389907
0.36,0.330006897,-0.516076948
0.3625,0.33749156,-0.365545181
0.365,-0.0910115919,-0.150570546
0.3675,-0.298364283,-0.0360536109
0.37,-0.445793862,0.354010944
0.3725,-0.710584708,0.376203228
0.375,-0.496100669,0.307743388
0.3775,-0.415262049,0.352868071
0.38,-0.26609133,0.771426224
0.3825,0.18694926,0.0330500822
0.385,0.262481091,-0.352758996
0.3875,0.66812255,-0.387381249
0.39,0.658690204,-0.854843012
0.3925,0.68408268,-0.163650904
0.395,0.385506183,-0.322176194
0.3975,0.379814053,-0.18653261
0.4,-0.0839014831,0.313533628
0.4025,-0.151632391,0.0747096883
0.405,-0.68917635,-0.117775743
0.4075,-0.871933499,0.719420952
0.41,-1.01348564,0.860789756
0.4125,-0.914456156,0.0806718824
0.415,-0.8483213,0.472994598
0.4175,-0.389095961,0.187686832
0.42,0.0405315643,-0.277116842
0.4225,0.474854561,-0.342088198
0.425,0.858028765,-0.866865476
0.4275,1.02049759,-0.848995559
0.43,1.371228,-1.46061091
0.4325,1.31156086,-1.17367049
0.435,0.910765689,-0.467441879
0.4375,0.583429037,0.36322798
0.44,0.152644938,-0.15683955
0.4425,-0.594195202,1.06898997
0.445,-1.01357575,0.328281892
0.4475,-1.29973738,1.33124212
0.45,-1.48676884,1.28427645
0.4525,-1.38215233,0.823039094
0.455,-1.09789075,0.672165578
0.4575,-0.678959228,0.456158966
0.46,0.0712770502,-0.588691154
0.4625,0.521627563,-0.680664333
0.465,1.17333448,-1.24694217
0.4675,1.31402228,-1.51233566
0.47,1.45580083,-1.31495096
0.4725,1.39908729,-1.26328529
0.475,1.00261856,-0.372090417
0.4775,0.661925647,0.0359949841
0.48,-0.0046343378,0.551200591
0.4825,-0.545645437,1.17070008
0.485,-1.07537295,1.33297883
0.4875,-1.42278388,0.878524985
0.49,-1.64195375,1.25550823
0.4925,-1.36548907,1.10185497
0.495,-1.04085643,0.513165592
0.4975,-0.635759693,-0.327146432
0.5,-0.139378817,-0.82811328
0.5025,0.525875997,-1.3158701
0.505,0.953826815,-1.84410073
0.5075,1.44165889,-1.90729967
0.51,1.53136136,-1.82610946
0.5125,1.46217054,-1.57325703
0.515,1.22794015,-0.54912767
0.5175,0.421299262,-0.672635064
0.52,0.140983041,0.359860277
0.5225,-0.623756251,0.469064489
0.525,-1.05546074,1.78060772
0.5275,-1.55383826,2.27824885
0.53,-1.46484709,1.17684706
0.5325,-1.49119634,0.859829415
0.535,-0.879856978,0.459957604
0.5375,-0.288879875,0.450536345
0.54,0.224367589,-0.599556114
0.5425,0.636756072,-1.08710231
0.545,1.32067803,-1.70095982
0.5475,1.4405509,-1.52574476
0.55,1.44764756,-1.4620993
0.5525,1.14095477,-0.821086932
0.555,0.97428296,-0.0833019716
0.5575,0.364032272,0.090381495
0.56,-0.203630994,0.101314492
0.5625,-0.799862952,1.68441072
0.565,-1.41436384,1.52651793
0.5675,-1.54408794,1.5659854
0.57,-1.42673843,0.507064215
0.5725,-1.3138601,1.15963078
0.575,-0.594655391,0.236011949
0.5775,-0.15483498,-0.461858058
0.58,0.38724383,-0.723378672
0.5825,0.971093306,-1.07182783
0.585,1.33676327,-1.3185526
0.5875,1.44780583,-1.38009991
0.59,1.25471757,-1.46108891
0.5925,0.964181634,-0.789654905
0.595,0.583669284,0.15660003
0.5975,0.050845076,0.39918938
0.6,-0.689709968,0.601728576
0.6025,-1.14658634,1.26697231
0.605,-1.64787994,1.59455221
0.6075,-1.52653759,1.5405293
0.61,-1.37005743,0.738738715
0.6125,-0.884001903,0.566115439
0.615,-0.44814713,-0.195772406
0.6175,0.36183681,-0.444204756
0.62,0.78885196,-0.973069704
0.6225,1.29097757,-1.49425361
0.625,1.61097783,-1.42050724
0.6275,1.50221721,-1.47900761
0.63,1.18154339,-0.691876144
0.6325,0.629093729,-0.160597691
0.635,0.180217429,0.41566841
0.6375,-0.42436147,1.16177036
0.64,-1.12805162,1.13019889
0.6425,-1.41030561,1.81741471
0.645,-1.49001753,1.53074624
0.6475,-1.60528409,2.36108964
0.65,-1.0515721,0.831224956
0.6525,-0.339470293,0.223607766
0.655,0.263357349,-0.209593628
0.6575,0.638977847,-1.29496704
0.66,1.47320385,-1.71617643
0.6625,1.53774984,-1.73355266
0.665,1.37143532,-1.08401288
0.6675,1.1371304,-1.18525066
0.67,0.762904217,-0.0191865598
0.6725,0.290058535,0.571289023
0.675,-0.66820345,0.0478464394
0.6775,-1.30222605,1.03248129
0.68,-1.52816142,1.78472819
0.6825,-1.38883436,1.87425459
0.685,-1.42447542,1.49192823
0.6875,-0.919921497,0.980833416
0.69,-0.400234643,0.416810598
0.6925,0.308359788,-0.845432399
0.695,0.849835636,-1.13163119
0.6975,1.39945971,-1.43572526
0.7,1.47783808,-1.45951306
0.7025,1.46178999,-0.910678617
0.705,1.11246175,-0.983653366
0.7075,0.607516943,-0.184711494
0.71,0.0806523411,0.530747507
0.7125,-0.538560014,1.21306307
0.715,-1.13529382,1.13978676
0.7175,-1.50504291,1.1504768
0.72,-1.35545519,1.39515659
0.7225,-1.32647208,1.1615669
0.725,-0.723914245,0.824108667
0.7275,-0.281297399,0.319937668
0.73,0.502804019,-0.630419206
0.7325,0.716499465,-1.36716751
0.735,1.07034966,-1.61377401
0.7375,1.33522369,-1.21215233
0.74,1.2449298,-1.20545937
0.7425,0.887114487,-0.816068368
0.745,0.448060631,0.194407371
0.7475,-0.0832663485,0.629018302
0.75,-0.509672687,0.696547982
0.7525,-0.89425701,0.857496798
0.755,-1.07092748,0.649265136
0.7575,-0.990743769,0.411367484
0.76,-0.751901556,1.2252447
0.7625,-0.332744523,0.548251682
0.765,-0.113095636,0.191629274
0.7675,0.15271675,-0.286535912
0.77,0.442739884,-0.41050157
0.7725,0.608927691,-1.14606273
0.775,0.735788237,-1.19773895
0.7775,0.776967013,-0.393117597
0.78,0.309624027,-0.259071905
0.7825,0.426194261,-0.416350692
0.785,0.103934604,0.49509104
0.7875,-0.164206388,0.272276013
0.79,-0.30673716,0.803172484
0.7925,-0.482973993,1.21989071
0.795,-0.371878535,1.05243343
0.7975,-0.474608208,-0.0213380752
0.8,-0.390842159,0.478596631
0.8025,-0.354194933,0.443704532
0.805,-0.0443271591,0.0626752097
0.8075,0.0322544598,0.0323070669
0.81,-0.0906685852,0.0412595849
0.8125,0.197961593,-0.121297665
0.815,0.397235236,-0.412374502
0.8175,0.444265983,-0.134417741
0.82,0.544691872,-1.00770943
0.8225,0.591190835,0.0769645023
0.825,0.389933467,-0.470901531
0.8275,0.340854767,0.421942993
0.83,-0.0602253554,0.290923679
0.8325,-0.382583016,0.196813272
0.835,-0.795070058,0.576931868
0.8375,-0.913584636,0.790447071
0.84,-1.17557282,0.852965553
0.8425,-0.838269305,0.410118077
0.845,-0.805486083,0.0554737494
0.8475,-0.277564811,-0.110441253
0.85,0.178969106,-0.687805516
0.8525,0.504243725,-0.532250213
0.855,1.18516915,-1.18015477
0.8575,1.25594169,-1.24139908
0.86,1.19513612,-0.637834147
0.8625,0.989217402,-0.543165165
0.865,0.495142473,0.00906289959
0.8675,-0.286307346,0.0602873198
0.87,-0.814746452,0.695113473
0.8725,-1.24471419,1.25923445
0.875,-1.3883589,1.2361322
0.8775,-1.47561901,1.12899877
0.88,-1.20890183,0.331949735
0.8825,-0.527873615,0.499947222
0.885,0.223475046,-0.131049119
0.8875,1.002255,-0.696289969
0.89,1.32795256,-1.35841377
0.8925,1.50784517,-1.18859507
0.895,1.68810805,-1.41179333
0.8975,1.12117166,-1.16052781
0.9,0.538644928,-1.1876864
0.9025,-0.101093586,0.0129181594
0.905,-0.559961976,1.96513099
0.9075,-1.00180404,0.716543577
0.91,-1.32166918,1.37684511
0.9125,-1.16509714,1.59193894
0.915,-0.882268168,1.47835304
0.9175,-0.492473387,0.641608751
0.92,0.138140724,-0.441800213
0.9225,0.413593583,-0.338388875
0.925,0.760617279,-0.890318491
0.9275,0.957170465,-0.952925526
0.93,0.827598258,-1.08825305
0.9325,0.630657885,-0.178212662
0.935,0.315444046,-1.1268134
0.9375,0.0961336929,-0.00225928813
0.94,0.0326898528,0.865023197
0.9425,-0.119102993,1.47401068
0.945,-0.346176624,0.68320932
0.9475,-0.295464986,0.608339219
0.95,-0.339274326,1.50180579
0.9525,-0.566586351,0.215569712
0.955,-0.51442154,-0.0244187449
0.9575,-0.597755222,0.601672191
0.96,-0.461952367,0.0757014221
0.9625,-0.26337635,-0.379481967
0.965,0.223153581,-0.44380929
0.9675,0.546403475,-0.621731787
0.97,0.91983922,-0.997000142
0.9725,1.15952796,0.0902566869
0.975,1.33869016,-0.205933492
0.9775,1.01325056,-0.632480189
0.98,0.618011242,-0.238148171
0.9825,0.199727647,0.461067968
0.985,-0.55942084,0.359969639
0.9875,-1.16764135,0.281644725
0.99,-1.61090036,1.00633106
0.9925,-1.6232819,1.73500715
0.995,-1.09456601,1.3794803
0.9975,-0.746006859,0.738856176
1,0.0109805968,0.294585497
1.0025,0.794100673,-0.359467159
1.005,1.19849753,-0.746936955
1.0075,1.57099678,-1.78249787
1.01,1.55411462,-1.05324093
1.0125,0.904418863,-1.21912491
1.015,0.569258668,-0.779901636
1.0175,-0.160206585,-0.472825108
1.02,-0.698347911,1.08735403
1.0225,-0.960084227,1.66555125
1.025,-1.09905927,1.32152527
1.0275,-1.1095777,1.84079909
1.03,-0.706417341,0.741351668
1.0325,-0.274980566,1.235619
1.035,0.148610252,-0.0494801577
1.0375,0.24328436,-0.677722916
1.04,0.467776054,-1.04914228
1.0425,0.574141428,-1.1708297
1.045,0.378901097,-0.466287102
1.0475,0.559868794,-0.736794251
1.05,0.478032344,-0.319668474
1.0525,0.343416805,-0.279002127
1.055,0.385069079,0.510280327
1.0575,0.434498507,0.657590569
1.06,0.117983569,0.427506286
1.0625,-0.215614032,0.37709484
1.065,-0.739305696,0.983268062
1.0675,-0.870359151,0.492983298
1.07,-0.944019366,-0.0123605975
1.0725,-1.12978108,0.448546006
1.075,-0.877154908,0.105860101
1.0775,-0.220533436,0.417791072
1.08,0.425886853,0.118275647
1.0825,1.05573767,-0.727004173
1.085,1.41776365,-1.43468459
1.0875,1.65254121,-0.913858558
1.09,0.996890912,-0.873574684
1.0925,0.770975767,-0.888492826
1.095,0.226230458,0.130336818
1.0975,-0.636278211,0.290029562
1.1,-1.22594785,1.0925617
1.1025,-1.22875548,1.19590849
1.105,-1.41538655,1.6766417
1.1075,-0.988361998,1.21526181
1.11,-0.454474983,0.515625202
1.1125,-0.00632183421,-0.211453256
1.115,0.332486341,-1.10761225
1.1175,0.565503631,-1.66749364
1.12,0.858599066,-1.16348179
1.1225,0.642607207,-1.23768521
1.125,0.60445365,-1.07397762
1.1275,0.291643008,-0.460134285
1.13,0.372894971,0.154400124
1.1325,0.326202626,0.936710427
1.135,0.178091956,1.3167313
1.1375,-0.15029282,0.590648542
1.14,-0.354794677,0.525954553
1.1425,-0.482881429,0.813165581
1.145,-0.969842425,0.426424133
1.1475,-1.14026736,0.187037596
1.15,-0.939782818,0.168566763
1.1525,-0.745205482,0.286796463
1.155,-0.195389113,-0.090846803
1.1575,0.387527881,-0.318815114
1.16,1.03076921,-0.390505429
1.1625,1.48018999,-1.17580562
1.165,1.59656676,-1.4337729
1.1675,1.25173043,-1.32974247
1.17,0.549256419,-0.638287324
1.1725,-0.0313832526,0.355286463
1.175,-0.624241259,0.0946085035
1.1775,-1.26180325,1.5770913
1.18,-1.34242121,1.71348567
1.1825,-1.03572447,1.11535643
1.185,-1.00917844,1.55749747
1.1875,-0.167812017,0.456398301
1.19,0.275739823,-0.408818077
1.1925,0.203944997,-0.676200987
1.195,0.488826949,-1.31463481
1.1975,0.544589873,-1.78266406
1.2,0.483759525,-0.815918148
1.2025,0.55165077,-0.76624124
1.205,0.425379347,-0.693786661
1.2075,0.375381098,0.39551589
1.21,0.426775602,0.0909802481
1.2125,0.291809967,0.317633465
1.215,0.063183178,0.876209637
1.2175,-0.408796267,-0.25287488
1.22,-0.889751276,0.858924252
1.2225,-1.22852442,-0.111875419
1.225,-1.31889639,0.946158329
1.2275,-1.1005521,0.476610896
1.23,-0.430954933,1.16266205
1.2325,0.382568244,-0.343061101
1.235,1.06940445,-0.483995076
1.2375,1.29284916,-0.682133015
1.24,1.50699993,-1.59147742
1.2425,1.12987415,-0.908783084
1.245,0.651854546,-0.813525441
1.2475,0.172819835,-0.0796291677
1.25,-0.504345978,0.529958869
1.2525,-0.736753452,0.994504499
1.255,-0.894393348,1.66097694
1.2575,-0.775774979,1.36916578
1.26,-0.548294283,1.3855829
1.2625,-0.264387705,1.25025463
1.265,-0.303763564,-0.257079349
1.2675,-0.2197056,0.468499521
1.27,-0.215532774,-0.736037998
1.2725,-0.151692362,-0.744616186
1.275,0.392401501,-0.834206818
1.2775,0.753774519,0.11794352
1.28,1.00620426,-0.666103818
1.2825,1.20935743,-0.137031878
1.285,1.22337393,-0.518866234
1.2875,0.452078854,0.328242881
1.29,-0.138857728,-0.643405402
1.2925,-0.812625962,0.730418913
1.295,-1.38146748,0.587056541
1.2975,-1.52504529,1.40667972
1.3,-1.34472665,1.89705801
1.3025,-0.819062422,1.07039598
1.305,-0.226981356,0.360417645
1.3075,0.492206148,-0.11230759
1.31,0.99352053,-0.934319271
1.3125,1.03456191,-1.34036963
1.315,0.72730924,-1.64747755
1.3175,0.519180401,-1.73290598
1.32,0.361742798,-1.36226028
1.3225,0.29428154,-0.528224657
1.325,0.130299472,0.681349337
1.3275,0.0906879353,0.463253579
1.33,-0.066112021,0.360774411
1.3325,-0.288928517,1.10406213
1.335,-0.597266308,0.337741796
1.3375,-1.00952199,0.501572259
1.34,-1.15446488,0.397390747
1.3425,-1.10154289,0.363115796
1.345,-0.753624518,0.318802501
1.3475,-0.0356164022,-0.108355284
1.35,0.849850474,-0.461507718
1.3525,1.2884363,-0.592385913
1.355,1.35626441,-0.772337695
1.3575,1.20221341,-1.40094355
1.36,0.796786108,-1.38831504
1.3625,0.0620458267,-0.849466054
1.365,-0.284051666,-0.169990058
1.3675,-0.82269896,0.888966733
1.37,-0.868309813,1.42951601
1.3725,-0.730145091,1.27730929
1.375,-0.63165777,0.949571748
1.3775,-0.489580186,0.638560039
1.38,-0.455163351,0.21890935
1.3825,-0.2729782,0.355911131
1.385,-0.386531754,-0.178824212
1.3875,-0.149107085,-1.40386558
1.39,0.376698893,-0.592980502
1.3925,0.995638909,-0.143822084
1.395,1.2611329,-0.634754532
1.3975,1.35612915,-0.827217625
1.4,0.992470292,-0.0263190843
1.4025,0.422851739,-0.549807793
1.405,-0.33919632,-0.396084289
1.4075,-0.945927296,0.648195735
1.41,-1.60566868,1.30601894
1.4125,-1.2061684,1.2440766
1.415,-0.779537958,1.33145739
1.4175,-0.358658039,1.26632155
1.42,-0.0262087703,0.7529539
1.4225,0.363677757,-0.592133031
1.425,0.401213219,-1.24609601
1.4275,0.334517233,-1.71436945
1.43,0.421374712,-1.03775146
1.4325,0.638304715,-0.65088877
1.435,0.817781698,-0.640282411
1.4375,0.789113875,-0.0195343611
1.44,0.891577678,0.520677673
1.4425,0.459037176,0.673185592
1.445,-0.125525764,0.115415049
1.4475,-0.73131361,0.303560973
1.45,-1.47963141,0.584651433
1.4525,-1.52575094,0.591713494
1.455,-1.35357807,1.13220927
1.4575,-0.905353918,0.699486815
1.46,0.0408248997,0.190492274
1.4625,0.775925459,-0.401686353
1.465,0.978011002,-0.68619889
1.4675,0.82451791,-1.41608404
1.47,0.742575646,-1.55882399
1.4725,0.486180512,-1.83636211
1.475,0.252372466,-0.652674344
1.4775,0.283970927,0.569460984
1.48,0.188392313,1.30481673
1.4825,0.0159412404,0.862876093
1.485,-0.0604355123,0.377699037
1.4875,-0.439117187,0.807506875
1.49,-0.93247066,0.599265308
1.4925,-1.43062443,0.583130531
1.495,-1.37722933,1.05515761
1.4975,-0.504758157,0.0268504661
1.5,-0.0482091928,-0.0831198103
1.5025,0.795026404,0.00598477326
1.505,1.32735345,-0.858205658
1.5075,1.35873098,-1.12800143
1.51,1.11229578,-1.23752147
1.5125,0.382452756,-0.946014505
1.515,0.0408324119,-0.43737091
1.5175,-0.198305302,0.741480428
1.52,-0.303301783,0.422744749
1.5225,-0.196318308,1.40648708
1.525,-0.0865187498,1.25551217
1.5275,-0.525078248,0.835132885
1.53,-0.87396543,0.581461504
1.5325,-1.09671301,0.300556074
1.535,-1.12733397,-0.0936636246
1.5375,-0.684513192,-0.172989975
1.54,0.0374396189,0.00814047751
1.5425,0.751217939,0.61865753
1.545,1.29272353,-0.846787155
1.5475,1.44957088,-0.788229777
1.55,1.24595416,-1.35337577
1.5525,0.415572666,-1.18937703
1.555,-0.0505102919,-0.622003528
1.5575,-0.580964442,-0.0187997488
1.56,-0.568123087,0.926200263
1.5625,-0.534310386,1.40265195
1.565,-0.521084264,1.57608781
1.5675,-0.582728561,1.5890867
1.57,-0.587233968,0.315345202
1.5725,-0.714054081,0.211766562
1.575,-0.799374894,-0.483383253
1.5775,-0.49721508,0.00811623332
1.58,0.270375859,-0.435841686
1.5825,0.875879841,-0.858188799
1.585,1.51586954,-1.20955508
1.5875,1.54533485,-0.900999215
1.59,1.05998553,-0.0983706984
1.5925,0.317009093,-0.66530475
1.595,-0.127370019,-1.1774194
1.5975,-0.686007584,0.66132035
1.6,-0.863388566,0.88893165
1.6025,-0.648996561,1.85084384
1.605,-0.520233871,1.87205998
1.6075,-0.42500954,1.3250013
1.61,-0.414806195,0.924498487
1.6125,-0.720885765,-0.299294353
1.615,-0.675646388,-0.980093842
1.6175,-0.0567574199,-0.66970978
1.62,0.40478313,-0.806351035
1.6225,1.15987478,-0.170651886
1.625,1.48297325,-0.291240156
1.6275,1.41655887,-0.744841851
1.63,1.0389235,-0.774985616
1.6325,0.184535466,-0.322034966
1.635,-0.437556239,-0.0393788177
1.6375,-0.936552669,0.340019496
1.64,-0.99934417,1.19134535
1.6425,-0.697186437,1.60732045
1.645,-0.415854529,1.34108811
1.6475,-0.277155402,1.39653695
1.65,-0.460666721,0.106958955
1.6525,-0.43401424,-0.251069393
1.655,-0.462779758,-1.06438843
1.6575,0.200307674,-1.1621776
1.66,0.863594981,-0.733205057
1.6625,1.4825369,-0.712325826
1.665,1.44764341,-0.0589156893
1.6675,1.15461438,-0.311910158
1.67,0.484800693,-0.55105861
1.6725,-0.32322885,-0.711559068
1.675,-0.926170704,0.111419868
1.6775,-0.900473311,0.897908953
1.68,-0.936747135,0.600600152
1.6825,-0.695820776,1.59889011
1.685,-0.344892338,1.17849922
1.6875,-0.310430978,0.162105145
1.69,-0.470608445,-0.368731553
1.6925,-0.511260909,-1.31431618
1.695,-0.0794584981,-1.40415943
1.6975,0.561110902,-0.620011418
1.7,1.20029328,-0.59759207
1.7025,1.69639223,-0.309110754
1.705,1.25852879,-0.0938324386
1.7075,0.650689032,-1.03995329
1.71,-0.0304980845,-0.37725509
1.7125,-0.720454887,-0.390205127
1.715,-0.890223373,0.740663393
1.7175,-0.63809428,1.1470876
1.72,-0.46859216,1.70620881
1.7225,-0.487983125,1.96779322
1.725,-0.63599839,0.539839105
1.7275,-0.653109497,0.0824921581
1.73,-0.591702874,-0.106703981
1.7325,-0.33179974,-1.3789408
1.735,0.448955097,-0.688428825
1.7375,1.25865208,-0.246230465
1.74,1.53155266,-0.500286133
1.7425,1.34052601,-0.541222798
1.745,0.870881331,-1.3194293
1.7475,0.000868294032,-0.754669138
1.75,-0.513304983,-0.0911596068
1.7525,-0.782140403,0.889848023
1.755,-0.682203457,1.33685602
1.7575,-0.425736427,1.46093433
1.76,-0.441674526,1.47188577
1.7625,-0.736765098,0.84579563
1.765,-0.849596565,-0.042514944
1.7675,-0.729824013,-0.832895792
1.77,-0.376031758,-0.784358029
1.7725,0.301313369,-0.431012079
1.775,1.20627084,-0.39107267
1.7775,1.6002626,-0.043582234
1.78,1.38335163,-0.970328251
1.7825,0.775448083,-0.679205434
1.785,0.0972713779,-1.01329252
1.7875,-0.286857249,-0.55402479
1.79,-0.542274869,0.71399934
1.7925,-0.285978713,1.21112162
1.795,-0.426634937,1.4347606
1.7975,-0.489357004,1.37863094
1.8,-0.820296554,0.665023955
1.8025,-1.17402947,-0.0719737611
1.805,-0.857222326,-0.29441323
1.8075,-0.279650471,-0.638687686
1.81,0.41763036,-0.73022589
1.8125,1.18603621,-0.585457714
1.815,1.31157679,-0.741501056
1.8175,1.16180596,-0.759217685
1.82,0.779837525,-1.23349657
1.8225,0.0021742887,-0.297855465
1.825,-0.254643727,-0.0717981596
1.8275,-0.0060122318,0.371932085
1.83,-0.0379933258,0.759725096
1.8325,-0.187715845,1.3500249
1.835,-0.571740852,1.87714114
1.8375,-1.28805528,0.764797085
1.84,-1.25134817,-0.0363830378
1.8425,-1.18359679,-0.487892461
1.845,-0.0622946088,-0.165422002
1.8475,0.568360416,0.216410249
1.85,1.11531369,-0.219857345
1.8525,1.03871826,-0.632921377
1.855,0.881156294,-1.25430037
1.8575,0.329428213,-1.5309708
1.86,0.171844379,-1.38487768
1.8625,0.297885999,-0.044406807
1.865,0.483514895,0.747219669
1.8675,0.309348734,1.19156936
1.87,-0.375031039,0.610930323
1.8725,-1.10111546,0.782266303
1.875,-1.71411087,0.916112334
1.8775,-1.4648109,0.253189657
1.88,-0.695510198,0.378494617
1.8825,0.0206987385,0.590062448
1.885,0.310257248,0.0314190861
1.8875,0.651113028,-0.5147641
1.89,0.59950333,-1.03071866
1.8925,0.612967611,-2.33332227
1.895,0.514471025,-1.51570437
1.8975,0.759114492,-0.622977529
1.9,1.02508836,0.163796627
1.9025,0.617715431,0.0859485471
1.905,0.180103145,0.958355975
1.9075,-0.687454883,0.334590871
1.91,-1.45567393,0.774519379
1.9125,-1.52462125,0.169652357
1.915,-1.10070044,0.975964176
1.9175,-0.169090319,1.1144462
1.92,0.0409143897,0.808615434
1.9225,0.0886807226,0.975587692
1.925,0.0724588813,-0.765240474
1.9275,-0.0149384426,-1.85152778
1.93,0.477911503,-1.95805736
1.9325,1.11870621,-1.18474265
1.935,1.30378036,0.452297899
1.9375,1.25027829,0.18597051
1.94,0.672392935,-0.0850451323
1.9425,-0.329947959,0.364480875
1.945,-0.70473227,-0.080036175
1.9475,-1.23730481,0.331963456
1.95,-0.807041723,1.56770053
1.9525,-0.401159244,1.36259782
1.955,-0.488461593,1.73611848
1.9575,-0.615235896,0.601156226
1.96,-0.756994466,-0.339708688
1.9625,-0.374524245,-0.269951787
1.965,0.498521038,-0.907810131
1.9675,1.02833531,-1.01622083
1.97,1.54082069,-0.448654429
1.9725,1.40979828,-1.08230867
1.975,0.739940822,-0.657114191
1.9775,0.0663575938,-0.501202996
1.98,-0.253187444,-0.956483888
1.9825,-0.41385597,1.16918772
1.985,-0.242026953,0.579357525
1.9875,-0.298921539,1.18633598
1.99,-0.625422397,1.22354584
1.9925,-1.24671287,0.743675463
1.995,-1.13703464,0.654763171
1.9975,-0.73354902,-0.594996475
2,-0.0397948118,-0.44732291
2.0025,0.907163123,-0.618107395
2.005,1.20659164,-0.189368668
2.0075,0.924696611,-0.596557487
2.01,0.67216928,-1.33034093
2.0125,0.354817815,-0.982801013
2.015,0.367567577,-0.738078947
2.0175,0.449537218,0.0614662476
2.02,0.489884112,0.85141085
2.0225,-0.13421103,1.39474019
2.025,-0.764635823,0.188779932
2.0275,-1.39549855,0.960539397
2.03,-1.32983327,1.01185923
2.0325,-0.967250263,-0.0572009655
2.035,-0.234746867,0.585427981
2.0375,0.439732049,0.126526895
2.04,0.562201198,-0.105639931
2.0425,0.432992919,-0.873038783
2.045,0.185033119,-1.79987245
2.0475,0.514610714,-1.02076156
2.05,1.11758694,-0.562669761
2.0525,1.37010483,-0.325070637
2.055,0.871049982,0.767525889
2.0575,0.0374311183,0.898033029
2.06,-0.837789243,1.06948784
2.0625,-1.17103403,0.406889342
2.065,-1.18199683,0.633012636
2.0675,-0.67659074,0.624306891
2.07,-0.493602899,1.81596479
2.0725,-0.485547324,0.590225486
2.075,-0.492225874,0.335756841
2.0775,-0.441876822,-0.707762781
2.08,0.121538493,-1.31185848
2.0825,0.833287302,-1.06663538
2.085,1.51813723,-0.098562041
2.0875,1.46540937,-1.20737425
2.09,0.786191546,0.273746539
2.0925,0.121748625,-0.662291325
2.095,-0.43947189,-0.0506541182
2.0975,-0.470876831,0.0257610107
2.1,-0.267422111,0.618010244
2.1025,-0.170066498,2.03625308
2.105,-0.849949328,1.30789633
2.1075,-1.25708216,0.594247787
2.11,-1.24714081,0.188894126
2.1125,-1.01260313,-0.289181671
2.115,0.275700603,-0.265103786
2.1175,0.824416117,-0.240509661
2.12,1.06290282,-0.426771505
2.1225,0.67833743,-0.888265309
2.125,0.530818005,-0.771364227
2.1275,0.381254108,-1.31342183
2.13,0.487092976,-0.992930726
2.1325,0.836533935,0.289043161
2.135,0.425078024,1.09665957
2.1375,-0.422464697,1.3575984
2.14,-1.14172153,0.453197933
2.1425,-1.31533922,0.415805911
2.145,-1.20094783,0.527037758
2.1475,-0.694893842,0.542359462
2.15,0.0853726237,0.4527921
2.1525,-0.0446849675,0.184716228
2.155,-0.351560134,-0.759153049
2.1575,0.0624026477,-1.45023505
2.16,0.51448893,-1.19215834
2.1625,1.15867934,-1.26298559
2.165,1.46794879,-1.45598443
2.1675,1.04489956,-0.329464803
2.17,0.329790049,-0.190333263
2.1725,-0.278063088,0.247172178
2.175,-0.736073724,-0.344557678
2.1775,-0.484812013,1.01368044
2.18,-0.411128384,0.483992058
2.1825,-0.366216519,1.40692358
2.185,-0.788783345,1.35843198
2.1875,-1.15571539,0.718346449
2.19,-0.853501766,0.0300699707
2.1925,-0.180534611,-0.524279551
2.195,0.643658519,-1.47388477
2.1975,1.19573086,0.372226335
2.2,1.12248716,-0.241873029
2.2025,0.468443008,-1.03239671
2.205,0.398734171,-0.69699454
2.2075,0.530668041,-0.701275168
2.21,0.651220093,-0.59685358
2.2125,0.545140466,0.689952699
2.215,-0.403408542,0.863687276
2.2175,-1.21468689,0.871231143
2.22,-1.51891539,1.00206278
2.2225,-1.12210085,0.219181275
2.225,-0.346089572,0.58906632
2.2275,0.00808087312,0.596428852
2.23,0.113473813,0.318530828
2.2325,-0.0994375853,-0.767399648
2.235,0.192221126,-1.45755945
2.2375,0.406713651,-1.21464742
2.24,1.46167547,-0.704859354
2.2425,1.5713788,-0.40493884
2.245,0.975207839,-0.26455767
2.2475,0.111794099,-0.0220649687
2.25,-0.520736812,0.0184081971
2.2525,-0.663492416,-0.48460429
2.255,-0.524582399,0.5555916
2.2575,-0.330541481,1.1957747
2.26,-0.680940212,1.51248845
2.2625,-1.09360531,1.42858098
2.265,-1.22866078,0.29851013
2.2675,-0.578915019,-0.70473035
2.27,0.214163762,-0.841794525
2.2725,1.23276398,-0.273806011
2.275,1.06735031,-0.679551772
2.2775,0.64449598,-0.530890875
2.28,0.568585225,-0.950646004
2.2825,0.444174677,-1.06829789
2.285,0.863763915,-0.645153606
2.2875,0.926552629,-0.440414738
2.29,0.148355028,1.39732217
2.2925,-0.952544904,1.09056451
2.295,-1.54918878,0.625372098
2.2975,-1.27681528,0.595863296
2.3,-0.737260542,0.315546049
2.3025,-0.211011217,0.862548178
2.305,-0.153732132,0.660840806
2.3075,-0.236378025,-0.650956784
2.31,-0.247453089,-1.30361741
2.3125,0.507727171,-1.73044456
2.315,1.16452008,-0.970555597
2.3175,1.53220774,-0.583299059
2.32,1.06991322,-0.238657357
2.3225,0.369047569,0.175528342
2.325,-0.33557859,-0.083630322
2.3275,-0.309658479,-0.0851512742
2.33,-0.0747751407,0.467583865
2.3325,-0.182171584,1.69239376
2.335,-0.892401738,1.61139971
2.3375,-1.39421912,0.678938332
2.34,-1.57472576,0.81458417
2.3425,-0.654641755,-0.469607057
2.345,0.0716299348,-0.380874792
2.3475,0.733802089,-0.187461204
2.35,0.759099245,-0.144070751
2.3525,0.477824282,-0.800963545
2.355,0.401048543,-1.81091085
2.3575,0.82977779,-1.47574672
2.36,1.26832567,-0.368218767
2.3625,0.90576674,-0.10238612
2.365,-0.1444397,0.309463778
2.3675,-0.700758452,0.599957454
2.37,-1.19035014,0.0768136673
2.3725,-0.942410309,0.30175586
2.375,-0.426504348,0.836515823
2.3775,-0.512883775,1.42951833
2.38,-1.058477,1.11536043
2.3825,-0.876560027,-0.175898956
2.385,-0.305175453,-0.781120337
2.3875,0.547517221,-1.2016479
2.39,1.30199905,-0.755011687
2.3925,1.23139963,-0.479429282
2.395,0.716082286,-0.264930131
2.3975,0.225683042,-0.562077591
2.4,0.207843816,-0.712694571
2.4025,0.459081293,-0.0746199792
2.405,0.322868427,0.309067183
2.4075,-0.429007682,1.13663601
2.41,-1.12906619,1.14872982
2.4125,-1.4682604,0.541035754
2.415,-0.997366887,0.139582512
2.4175,-0.339310411,1.00051239
2.42,0.0261222895,-0.4329873
2.4225,0.0775769774,0.146502523
2.425,-0.0100529793,-0.713117039
2.4275,0.151270391,-0.574525671
2.43,1.21739678,-1.4053071
2.4325,1.61789978,-0.939234592
2.435,1.33334993,-0.321369937
2.4375,0.658875345,0.218083634
2.44,-0.270033911,0.300881922
2.4425,-0.444575306,0.0873538074
2.445,-0.179712802,-0.0165128962
2.4475,-0.195444023,1.24158754
2.45,-0.815490824,1.82689528
2.4525,-1.39532105,1.47260249
2.455,-1.49774684,0.947073863
2.4575,-0.822564391,-0.097518795
2.46,0.161750078,-0.525651421
2.4625,0.674305696,-0.518413504
2.465,0.602491319,-0.0175680253
2.4675,0.553997361,-0.351833599
2.47,0.598012851,-1.42129805
2.4725,0.949814598,-1.62974412
2.475,1.29316561,-0.264747428
2.4775,0.897657293,0.0755808504
2.48,-0.114139285,0.0404643362
2.4825,-0.932244884,0.313776278
2.485,-0.827712592,0.267920743
2.4875,-0.4511846,-0.146044667
2.49,-0.533296428,0.871264727
2.4925,-0.821493017,1.47012958
2.495,-1.01130633,0.649139333
2.4975,-0.901328061,0.0763416925
""",
"""Time,Input,Output
0,-0.332450474,-0.743939723
0.0025,0.762058766,-0.233191505
0.005,1.01692773,0.179381816
0.0075,0.944944553,-0.19516598
0.01,0.199938483,0.433967906
0.0125,0.0749864166,-0.0188192304
0.015,-0.393980382,1.03867163
0.0175,-0.583418215,0.274467123
0.02,0.351494082,-0.621549545
0.0225,0.862478577,-1.78039172
0.025,1.28084008,-1.04689511
0.0275,1.38884104,-0.397550896
0.03,0.626905226,0.368487714
0.0325,0.0941121862,1.25120004
0.035,-0.841400812,0.832334375
0.0375,-0.74371867,0.135167024
0.04,-0.546780721,-0.00432199487
0.0425,0.209356517,-0.392680697
0.045,0.419879858,-1.1169728
0.0475,0.68159178,0.215219278
0.05,0.430154666,0.438686746
0.0525,-0.5687392,1.11221845
0.055,-1.29923706,1.57643286
0.0575,-1.28981231,0.56864867
0.06,-1.33495173,0.474026831
0.0625,-0.463204323,-0.768681975
0.065,0.32101497,-1.15240645
0.0675,0.892352718,-0.277308797
0.07,0.504364692,0.131876245
0.0725,-0.15722111,0.503831355
0.075,-0.878484741,0.163926918
0.0775,-1.08858663,0.450991252
0.08,-0.965441567,-0.24228726
0.0825,0.170308712,-1.22734565
0.085,1.05227697,-1.23691088
0.0875,1.67591627,-1.3313791
0.09,1.2906195,-0.116060486
0.0925,0.579877775,0.10812352
0.095,0.333327054,1.39851126
0.0975,-0.193174508,0.281586439
0.1,-0.306311823,-0.367321264
0.1025,-0.0600117495,-0.430794732
0.105,0.718039022,-1.0979799
0.1075,0.987446711,-0.819046834
0.11,1.18107793,0.00168743026
0.1125,0.65732661,0.811992056
0.115,-0.279827377,1.6786031
0.1175,-0.992676629,1.28703945
0.12,-1.28734113,0.933786877
0.1225,-1.18000289,0.503994536
0.125,-0.339720844,0.121662925
0.1275,-0.0122610982,-0.189158556
0.13,0.310523051,-0.360249489
0.1325,0.648771942,0.518674155
0.135,-0.32695876,1.01482241
0.1375,-0.951578024,1.73359193
0.14,-1.12715974,0.480905979
0.1425,-1.17338691,-0.728857268
0.145,-0.331030315,-0.474382123
0.1475,0.7324829,-0.939812364
0.15,0.985284111,-1.07263417
0.1525,1.17131136,-0.367687438
0.155,1.1614257,-0.220030765
0.1575,0.0437351552,0.0137297398
0.16,-0.166851491,1.01821857
0.1625,-0.349334927,0.208224651
0.165,0.0751892177,-0.742119694
0.1675,0.845234839,-0.644829708
0.17,1.30992431,-0.939933242
0.1725,1.30465381,-0.316380875
0.175,0.803488171,1.09599515
0.1775,-0.38048503,0.484184472
0.18,-1.15362938,1.40348815
0.1825,-1.74800844,1.47226228
0.185,-1.17806084,-0.126379458
0.1875,-0.559065729,-0.534891742
0.19,0.224389866,-0.121335673
0.1925,0.0918129011,-0.15782295
0.195,0.129932665,0.830705336
0.1975,-0.33384019,1.27851857
0.2,-0.958162585,1.5301937
0.2025,-1.09707343,0.938810091
0.205,-0.817660336,-0.179946662
0.2075,-0.263251135,-1.22605484
0.21,0.66663046,-1.36285091
0.2125,1.15461228,-1.7499242
0.215,1.31015526,-0.35299096
0.2175,0.826580847,0.334399163
0.22,0.207315826,0.440128254
0.2225,-0.523441838,-0.207463361
0.225,-0.530845541,-0.369164615
0.2275,0.472709355,-0.916189508
0.23,0.668811723,-0.673032545
0.2325,0.84647224,-0.451664521
0.235,1.10514644,-0.0169478913
0.2375,0.305257308,0.65685245
0.24,-0.240889133,0.982758869
0.2425,-0.994320031,1.35504317
0.245,-1.36574688,0.560609798
0.2475,-1.18698652,0.12042517
0.25,-0.373063414,-0.533976911
0.2525,0.17237382,-1.25613015
0.255,0.615235182,0.716969742
0.2575,0.219412646,0.348123258
0.26,0.135485956,0.641710406
0.2625,-0.562072144,0.915634076
0.265,-0.528379637,0.62413623
0.2675,-0.632285512,-0.653206623
0.27,0.210367572,-0.747709092
0.2725,1.05360769,-1.51531439
0.275,1.55239423,-0.953243692
0.2775,1.32259794,-0.300212448
0.28,0.745044676,0.0996217501
0.2825,0.177857235,0.716185748
0.285,-0.399960897,0.592044846
0.2875,-0.640522547,0.239905085
0.29,-0.229964462,-0.118178209
0.2925,0.241692087,-0.723018137
0.295,0.670934086,-0.554800004
0.2975,0.589929786,0.0497518814
0.3,0.257913289,0.501181706
0.3025,-0.78441122,1.70644622
0.305,-1.29330554,0.885711027
0.3075,-1.56119961,1.29925288
0.31,-0.947176164,0.228554853
0.3125,-0.348365771,-0.448949971
0.315,0.50834936,-0.528796711
0.3175,1.08151867,-0.0667767428
0.32,0.61202069,0.134753279
0.3225,0.253407695,0.644476867
0.325,-0.0909919805,0.51183649
0.3275,-0.455468758,0.760534214
0.33,-0.401034309,-0.943308871
0.3325,-0.0386884034,-1.58770293
0.335,1.05558146,-1.44686438
0.3375,1.26566622,-0.805486245
0.34,1.26047907,-0.215082477
0.3425,0.174991735,0.315182571
0.345,-0.459837043,0.926411016
0.3475,-1.60358957,0.571664621
0.35,-1.56070147,0.416994551
0.3525,-1.13758893,-0.0107986215
0.355,-0.496385763,-0.625382237
0.3575,0.241551354,-0.462453491
0.36,0.872787517,-0.0428533129
0.3625,0.347550373,0.538503239
0.365,-0.0645660212,1.46380208
0.3675,-0.486035245,1.53203578
0.37,-0.736789979,-0.18025199
0.3725,-0.455805973,-0.121291296
0.375,0.19498454,-1.63349053
0.3775,1.04599023,-1.4626684
0.38,1.59466727,-1.17921298
0.3825,0.983432214,-0.715947857
0.385,0.729918537,0.849134404
0.3875,-0.364157796,1.4077389
0.39,-1.25136681,0.094919693
0.3925,-1.04691395,-0.255203072
0.395,-0.859421211,-0.78832645
0.3975,-0.195189663,-0.653884514
0.4,0.565015865,-0.101973744
0.4025,0.313933735,0.408043704
0.405,-0.0592042115,1.15145955
0.4075,-0.657476,1.49761816
0.41,-1.07705825,1.25898804
0.4125,-1.22907824,0.87062281
0.415,-0.24661082,-0.37671436
0.4175,0.328357284,-1.25600339
0.42,1.32872564,-0.98233238
0.4225,1.6432124,-0.912034413
0.425,1.03256417,-0.252429464
0.4275,0.439546946,0.884828585
0.43,-0.494127773,0.506957961
0.4325,-0.782668909,0.125983645
0.435,-0.477280855,-0.518064704
0.4375,-0.0967971615,-0.735815247
0.44,0.388947098,-1.50746753
0.4425,0.572840284,-0.460099046
0.445,0.461365685,0.256446556
0.4475,-0.367662211,1.71992613
0.45,-0.838566131,1.49790575
0.4525,-0.995781202,0.818907923
0.455,-1.26227296,0.446147162
0.4575,-0.0507619209,-0.212888047
0.46,0.323385535,-0.667856689
0.4625,1.20871536,-0.257005022
0.465,1.12199662,-0.242105178
0.4675,0.84167008,0.43819215
0.47,0.208837915,0.746106646
0.4725,-0.51758252,0.489751383
0.475,-0.91550041,-0.728177794
0.4775,-0.38600028,-0.696479724
0.48,0.525731731,-0.976652514
0.4825,0.819033577,-1.43004151
0.485,0.731726614,-0.149199141
0.4875,0.157619465,0.567906525
0.49,-0.59820578,1.53176218
0.4925,-1.44971037,1.67596072
0.495,-1.47813827,0.769436951
0.4975,-0.899319731,-0.0697293053
0.5,-0.0826111659,-0.783393094
0.5025,0.497220971,-0.788795441
0.505,1.37959832,-0.280073663
0.5075,0.906148282,0.679703894
0.51,0.904169758,0.827044986
0.5125,0.0670838522,0.511202333
0.515,-0.33678322,0.346556693
0.5175,-0.390606103,-0.610460445
0.52,-0.314739913,-1.76739752
0.5225,0.436812664,-1.70390276
0.525,0.835548886,-1.17376973
0.5275,0.476458951,-0.102228233
0.53,-0.468288698,0.115218661
0.5325,-0.620147236,0.978916893
0.535,-1.25171348,0.765176947
0.5375,-1.09457898,1.03598356
0.54,-0.692225611,1.00502843
0.5425,-0.0412880232,-0.0896045325
0.545,1.30923492,-0.545104612
0.5475,1.49804375,0.0545611871
0.55,1.25904035,0.612830061
0.5525,0.299418853,0.449225926
0.555,0.0808983835,0.618584969
0.5575,-0.790516789,-0.732898273
0.56,-0.749119408,-0.610789534
0.5625,-0.601173871,-1.00458344
0.565,0.157487105,-1.14100542
0.5675,0.0456436769,-0.679798986
0.57,0.4627918,0.115926049
0.5725,-0.0612050734,1.44987224
0.575,-0.808593067,1.71511793
0.5775,-1.2082842,1.32480742
0.58,-0.785155211,0.637975768
0.5825,-0.209954106,0.0461514767
0.585,1.2093784,-0.925505884
0.5875,1.64770596,-0.405201435
0.59,1.76514637,-0.439398129
0.5925,0.775944717,0.515366377
0.595,-0.202236466,0.177560774
0.5975,-0.901516212,0.110411994
0.6,-0.949242327,0.433038054
0.6025,-0.618218028,-0.67711947
0.605,0.117774389,-1.17010279
0.6075,0.489588509,-0.711189612
0.61,0.198855864,-0.365931059
0.6125,0.113078191,1.27938221
0.615,-0.586044918,1.46173959
0.6175,-0.701755339,1.35819276
0.62,-0.560934741,0.990811593
0.6225,-0.356903976,-0.0294704599
0.625,0.360009053,-1.01035358
0.6275,1.42164325,-1.01241931
0.63,1.51647193,-0.317798434
0.6325,1.08546156,-0.288204247
0.635,0.324998795,0.421862629
0.6375,-0.663735354,0.343694353
0.64,-0.972462514,0.598269253
0.6425,-1.26073012,-0.747504739
0.645,-0.80348581,-1.33581052
0.6475,-0.0981743945,-1.32414087
0.65,0.511318349,-0.170261181
0.6525,0.334917397,0.835236147
0.655,0.530541575,1.1165368
0.6575,-0.227821352,1.57700895
0.66,-0.3367056,1.28296518
0.6625,-0.322954384,-0.185715244
0.665,0.124053205,0.154985043
0.6675,0.976893192,-1.71287111
0.67,1.19070089,-0.798909183
0.6725,1.22572604,-0.713205695
0.675,0.266286245,0.315622941
0.6775,-0.679332648,0.600912201
0.68,-1.29080556,0.281590104
0.6825,-1.34554534,0.892314411
0.685,-1.45466,-0.293858035
0.6875,-0.334313198,-0.360571883
0.69,0.479068807,0.502995493
0.6925,1.17167848,-0.00514463808
0.695,1.36571513,1.19525125
0.6975,0.542527117,0.913119298
0.7,-0.0373735376,0.991483652
0.7025,-0.517096236,0.442086254
0.705,-0.664822421,-0.832450869
0.7075,-0.512188064,-1.66561723
0.71,0.365195287,-1.45897645
0.7125,0.448481967,-1.629902
0.715,0.252344944,0.151841877
0.7175,-0.165252774,0.757068651
0.72,-0.845403754,1.11787251
0.7225,-1.24026065,1.45048323
0.725,-1.0162967,0.862440353
0.7275,0.15610333,-0.0619126055
0.73,0.890830625,-0.469580864
0.7325,1.54052535,-0.584275204
0.735,1.47228017,-0.427554154
0.7375,0.604565591,0.655279746
0.74,0.249050208,0.895486648
0.7425,-1.07075797,0.221495444
0.745,-1.01463554,-0.774194244
0.7475,-1.28988101,-0.945887082
0.75,-0.647933543,-1.74180227
0.7525,0.27719749,-0.882041536
0.755,0.887167276,0.00727759828
0.7575,0.572144533,0.772666624
0.76,0.146041987,1.48607533
0.7625,-0.195690316,1.64273924
0.765,-0.36828204,0.896373623
0.7675,-0.136445049,0.853688632
0.77,0.520090363,-0.997149126
0.7725,0.836592927,-1.00566453
0.775,0.842177566,-0.810709463
0.7775,0.568772782,-0.550907075
0.78,-0.0310437304,0.195103335
0.7825,-0.574190463,0.705167342
0.785,-1.39200423,0.656491774
0.7875,-1.38555911,0.236562859
0.79,-0.619255213,0.33402551
0.7925,0.328364225,-0.37138795
0.795,1.20122724,0.277047365
0.7975,1.71383508,0.175082112
0.8,1.33414704,0.504557972
0.8025,0.383565704,1.06505917
0.805,-0.327554114,0.599303315
0.8075,-0.92259014,0.160891494
0.81,-1.19603884,-0.0915978213
0.8125,-0.251676777,-1.66336197
0.815,0.0575068524,-1.18191906
0.8175,0.420829364,-0.751594688
0.82,0.376622878,0.121085726
0.8225,0.213776262,0.9478024
0.825,-0.372500169,1.50919008
0.8275,-0.638062839,1.65601309
0.83,-0.476015804,0.352001991
0.8325,0.521749281,-0.094481868
0.835,0.825106313,-1.12771088
0.8375,0.99775745,-0.934175441
0.84,0.746867923,-0.0259172014
0.8425,-0.205075153,0.0253158641
0.845,-0.880132275,-0.0121956086
0.8475,-1.66972436,-0.199467589
0.85,-1.26537924,0.464051779
0.8525,-0.863357862,-0.377745915
0.855,0.472317121,-0.0942826935
0.8575,1.5885826,-0.141687408
0.86,1.31485665,0.617391956
0.8625,1.16280776,1.24289333
0.865,0.285191179,1.12638798
0.8675,-0.38960591,0.696097145
0.87,-1.14284969,-0.596221636
0.8725,-1.16891129,-0.931116289
0.875,-0.519941869,-1.93405902
0.8775,0.20318998,-1.33321427
0.88,0.317495312,-0.511778714
0.8825,0.318629895,0.348710736
0.885,0.363077253,1.34128668
0.8875,-0.40409874,1.31351571
0.89,-0.557097688,1.39904106
0.8925,-0.307779403,0.542870148
0.895,0.160873732,-0.277957285
0.8975,0.777840424,-1.06681143
0.9,1.14396472,-0.906744858
0.9025,0.475221795,-0.501825525
0.905,-0.0460680271,-0.237832783
0.9075,-0.95445451,0.504170853
0.91,-1.31294638,0.210649633
0.9125,-1.06001975,0.586136756
0.915,-0.70108287,-0.379395082
0.9175,0.614448442,-0.489792255
0.92,1.28061448,-0.546756063
0.9225,1.61837024,0.476986615
0.925,0.973087993,0.797411012
0.9275,-0.0886423822,1.13663571
0.93,-0.88968415,0.64503417
0.9325,-1.29438962,-0.0520401941
0.935,-1.52868276,-0.765595913
0.9375,-0.501341635,-1.14013646
0.94,0.207449158,-0.988101259
0.9425,0.972445956,-0.941536784
0.945,1.37837093,0.672493822
0.9475,0.493460243,1.45737408
0.95,0.211987215,1.81626042
0.9525,-0.483995999,1.1660705
0.955,-0.54178076,-0.238143431
0.9575,-0.532353134,-1.01099523
0.96,0.370383994,-1.35536759
0.9625,0.498970217,-0.890479102
0.965,0.320202239,-0.412897681
0.9675,-0.12479966,0.357197068
0.97,-0.822069624,1.64728677
0.9725,-0.738659142,1.04204163
0.975,-1.01526756,0.0125468835
0.9775,-0.0583488085,0.865269991
0.98,1.04693121,-0.494897118
0.9825,1.20349757,-0.0639197557
0.985,1.07668386,-0.205970232
0.9875,0.618349892,0.319920996
0.99,-0.476226499,0.517807435
0.9925,-1.37738696,-0.0883492098
0.995,-1.83910453,-0.00401193969
0.9975,-0.868041045,-0.743624436
1,-0.22751327,-0.718648367
1.0025,0.989179877,-1.43830076
1.005,1.77309136,0.165603218
1.0075,1.27932755,0.950507396
1.01,0.664520181,0.823901914
1.0125,-0.306753652,1.1069358
1.015,-1.23569327,0.07963996
1.0175,-1.29296928,-0.581000167
1.02,-0.760165609,-1.02288488
1.0225,-0.0273243352,-2.77001399
1.025,0.35176282,-0.562065776
1.0275,0.487523319,-0.162822872
1.03,0.830021848,1.553959
1.0325,0.363258603,1.73309738
1.035,-0.465472289,1.66739172
1.0375,-0.747298864,0.187272208
1.04,-0.369430744,-0.291174221
1.0425,0.149981794,-1.18679954
1.045,0.407304014,-1.38154427
1.0475,0.400551361,-0.625551625
1.05,-0.0371220134,-0.315090679
1.0525,-0.710100089,0.298969221
1.055,-0.64984128,0.125653652
1.0575,-0.702059212,0.926844378
1.06,0.185546057,0.123752432
1.0625,0.204161137,0.125965586
1.065,1.15157119,-0.784607905
1.0675,0.791947881,-0.678955531
1.07,0.355503674,-0.248087446
1.0725,-0.451030389,0.717184362
1.075,-1.14437834,0.0970807364
1.0775,-1.59958218,-0.279700774
1.08,-1.04676267,-0.149620533
1.0825,-0.255291964,-0.523113329
1.085,0.827300204,-0.597585917
1.0875,1.75848141,0.30617917
1.09,1.57250274,0.441124702
1.0925,0.401528935,1.26640653
1.095,-0.65803271,1.07838692
1.0975,-1.26900394,-0.0478257657
1.1,-1.56945756,-0.155090982
1.1025,-0.846385644,-1.36790897
1.105,0.0950994278,-1.56418452
1.1075,0.666956464,-0.661427686
1.11,0.969501424,0.0973750044
1.1125,0.721244965,0.241903199
1.115,0.366541194,1.7503508
1.1175,-0.478761023,1.67800055
1.12,-1.08002556,-0.11403794
1.1225,-0.937126441,-0.627471796
1.125,-0.593995048,-1.56352421
1.1275,0.130548262,-1.49661885
1.13,0.774829023,-1.60010132
1.1325,0.998977041,-0.0936290869
1.135,0.305881078,0.788412841
1.1375,0.0136600265,1.22146115
1.14,-0.171338928,0.711813275
1.1425,-0.595951441,-0.071764595
1.145,-0.000242527525,-0.799196624
1.1475,0.158417125,-0.782602827
1.15,0.131795535,-0.643556012
1.1525,0.0939240438,-0.281968234
1.155,-0.13348403,0.101506926
1.1575,-0.382081563,0.847341284
1.16,-0.965148523,0.881213709
1.1625,-0.601430728,-0.139314131
1.165,0.341763506,-0.118819809
1.1675,0.56057798,-0.553392692
1.17,1.22229217,-0.816582395
1.1725,0.580648043,0.0714484196
1.175,0.0240238355,0.450369915
1.1775,-1.01425157,-0.00262825607
1.18,-1.13731609,-0.00506738323
1.1825,-1.18961724,1.05242116
1.185,-0.277707995,-0.589607663
1.1875,0.607021714,-1.29911632
1.19,1.44855737,-0.54166362
1.1925,1.54826341,0.536228079
1.195,0.566182915,0.70807444
1.1975,-0.279676447,1.41425168
1.2,-1.36132422,0.859935811
1.2025,-1.56378937,0.0496727446
1.205,-1.09940136,-0.592349744
1.2075,-0.29394866,-0.928527774
1.21,0.699377562,-1.11709679
1.2125,1.31567764,-0.165087971
1.215,1.57416181,0.984604587
1.2175,0.181736185,1.5708821
1.22,-0.353852886,1.38466534
1.2225,-1.2359582,0.341811199
1.225,-1.23513579,-0.00939927314
1.2275,-0.816622808,-1.21464693
1.23,-0.201232457,-2.09518627
1.2325,1.01498768,-1.34452648
1.235,1.39851245,0.236607858
1.2375,1.2305619,0.827922523
1.24,0.371880412,0.916792401
1.2425,-0.631251169,1.56363735
1.245,-1.34138272,0.278530442
1.2475,-1.09575795,0.0765773475
1.25,-0.774350103,-0.933944049
1.2525,0.469483984,-0.912176879
1.255,0.818873896,-0.531253861
1.2575,1.06688101,0.00348362735
1.26,0.520539356,1.17219117
1.2625,-0.105633189,1.93030559
1.265,-0.6173935,1.67118944
1.2675,-0.708429239,0.178141128
1.27,-0.745702742,-0.568559422
1.2725,0.373439007,-1.04617996
1.275,0.187469277,-0.875838002
1.2775,0.560988411,-0.411471002
1.28,0.335187618,0.400055419
1.2825,-0.00474774076,0.697521759
1.285,-0.24366941,0.742270179
1.2875,-0.439668926,1.0313408
1.29,-0.375402258,-0.364096307
1.2925,-0.000121559996,-0.924696716
1.295,0.248322662,-0.368240476
1.2975,0.64548473,-0.138099722
1.3,0.194937526,0.340821741
1.3025,-0.288499764,0.166149138
1.305,-0.419881447,0.509714302
1.3075,-0.0500887916,0.293355278
1.31,-0.176662083,-0.232743648
1.3125,0.495201452,-0.0702968333
1.315,0.430619343,-0.541013474
1.3175,0.543746608,-0.000567377334
1.32,0.353890924,0.618912271
1.3225,-0.311556521,-0.0859396338
1.325,-0.568543478,0.278971824
1.3275,-0.553821734,0.263248853
1.33,-0.23605623,-0.10728011
1.3325,0.309744183,-0.376311478
1.335,0.932385792,0.247336622
1.3375,1.08098155,0.222664351
1.34,0.727916308,0.468784412
1.3425,-0.333652618,0.482560073
1.345,-1.06413912,0.279305104
1.3475,-0.915949945,0.805285006
1.35,-0.641951261,-0.691177834
1.3525,0.256849431,-0.61872096
1.355,0.866186379,-0.878678015
1.3575,1.16064413,-0.466473503
1.36,1.14030478,-0.258188712
1.3625,0.342011,0.414555916
1.365,-0.736805544,1.06449407
1.3675,-1.44198992,0.788616438
1.37,-0.987865215,-0.618015043
1.3725,-0.291186404,-1.19021516
1.375,0.675227324,-1.32833827
1.3775,1.01014915,-0.709390795
1.38,1.49674585,0.0824054177
1.3825,0.504389047,1.14665664
1.385,-0.632865961,1.13817423
1.3875,-1.23994132,1.14186352
1.39,-1.33994299,-0.110741922
1.3925,-1.04811622,-1.05791726
1.395,-0.0974925433,-1.56587413
1.3975,0.8344891,-1.41976619
1.4,1.25283159,-0.688193201
1.4025,1.41671356,0.542488739
1.405,0.186191497,0.734753539
1.4075,-1.01657072,1.77139121
1.41,-1.25443527,0.755764373
1.4125,-0.978334603,-1.07664583
1.415,-0.638384642,-1.97689818
1.4175,0.885060386,-1.22886002
1.42,1.47806311,-0.4387461
1.4225,1.15528504,0.164587255
1.425,0.838615511,0.559372351
1.4275,-0.243465679,0.787818547
1.43,-1.54567498,1.21885699
1.4325,-1.39755065,-0.245338153
1.435,-1.03348735,-1.25958831
1.4375,0.3149651,-1.33863547
1.44,1.20788543,-1.79896908
1.4425,1.44382679,-0.886562463
1.445,1.03835744,1.21111551
1.4475,-0.354275965,1.36191847
1.45,-0.849647703,1.05115837
1.4525,-1.42731078,0.869357681
1.455,-1.10893119,-0.660594714
1.4575,-0.548339872,-1.4363959
1.46,0.857640171,-1.84738979
1.4625,1.39163277,-0.530362917
1.465,1.05236249,-0.220527856
1.4675,0.400485669,1.4928405
1.47,-0.61564856,1.29869065
1.4725,-1.72749796,0.978418911
1.475,-1.12239583,-0.399429411
1.4775,-0.723245114,-0.722939852
1.48,0.459967343,-1.79338403
1.4825,0.919142086,-1.13173423
1.485,1.68059595,-0.730539217
1.4875,1.00603808,0.78272394
1.49,-0.186389339,1.12434236
1.4925,-1.02832124,1.32893978
1.495,-1.3902618,0.306162257
1.4975,-1.14644013,-0.461130378
1.5,-0.0887703512,-1.70596456
1.5025,1.22299036,-1.21745416
1.505,1.5999644,-0.795589168
1.5075,1.26708128,0.602369384
1.51,0.079197831,0.756501341
1.5125,-0.848903109,1.49316796
1.515,-1.29081006,1.02579638
1.5175,-0.856324605,0.515634429
1.52,-0.319535038,-0.576802213
1.5225,1.0174264,-1.52392882
1.525,1.95352386,-1.37198403
1.5275,1.42478149,-0.0918163618
1.53,0.44328734,1.59837589
1.5325,-0.513281014,2.17919853
1.535,-1.50449452,0.871660149
1.5375,-1.27461243,0.503251201
1.54,-0.616340915,-0.675146139
1.5425,0.468494977,-0.514049668
1.545,1.59203221,-1.11634869
1.5475,1.41475496,-0.655728798
1.55,0.569884646,1.24037174
1.5525,-0.294827354,1.84561471
1.555,-1.32784014,1.60928995
1.5575,-1.6332711,0.195554254
1.56,-0.739642874,0.296668924
1.5625,0.305385481,-1.84244406
1.565,1.20392815,-1.06100981
1.5675,1.55817546,-0.517136187
1.57,1.14779695,0.528891597
1.5725,-0.216134419,1.5878643
1.575,-0.945878493,1.27306472
1.5775,-1.51475938,-0.277324984
1.58,-0.86296148,-0.347223761
1.5825,-0.0923340723,-0.932125959
1.585,0.843632517,-1.26127727
1.5875,1.57408227,-1.01693361
1.59,1.4198888,0.392238837
1.5925,0.539830367,1.12370754
1.595,-1.04976847,1.78177116
1.5975,-1.73776056,0.83433848
1.6,-1.1329238,0.312942837
1.6025,-0.357779691,-0.828422184
1.605,0.612264428,-2.10651125
1.6075,1.15009268,-1.16661552
1.61,1.11277455,-0.174494367
1.6125,0.562643593,1.36394934
1.615,-0.672919489,1.50365342
1.6175,-1.01713453,1.32085447
1.62,-1.24405321,0.576919817
1.6225,-0.375154365,-0.958705883
1.625,0.463386478,-1.99456124
1.6275,1.09587497,-1.35500004
1.63,1.24086938,-0.676069863
1.6325,0.707468714,0.89435677
1.635,-0.230221401,1.03458751
1.6375,-1.15890864,1.05894624
1.64,-1.25546707,0.545738385
1.6425,-0.54653335,-0.30606821
1.645,0.277684371,-1.96353009
1.6475,1.06144176,-1.25053628
1.65,1.15407093,-0.185583363
1.6525,0.545346774,0.522014617
1.655,-0.0717526505,1.10020519
1.6575,-0.758634552,1.87217464
1.66,-0.647518118,1.30238283
1.6625,-0.705461669,-0.233538194
1.665,-0.0946408548,-1.00067275
1.6675,0.52359695,-0.7628651
1.67,0.73817522,-1.05372126
1.6725,0.62853714,-0.0302135506
1.675,-0.116760461,1.15377794
1.6775,-0.289788265,1.24116361
1.68,-0.872763856,0.498600579
1.6825,-0.880317748,0.0787332668
1.685,0.0519332218,-0.890011208
1.6875,0.225621589,-0.251145002
1.69,0.498719759,-0.610448155
1.6925,0.247688094,0.0703656562
1.695,0.156616978,0.601171659
1.6975,-0.112632749,0.48957976
1.7,-0.341283343,1.49244607
1.7025,-0.535461659,-0.460986056
1.705,-0.6640766,-0.47361287
1.7075,-0.0371296471,-0.695136835
1.71,-0.156338439,-0.0752588832
1.7125,0.575336306,0.036084806
1.715,0.393438857,0.688097917
1.7175,0.604029033,0.342397303
1.72,0.161077377,0.045371213
1.7225,-0.0466767298,-0.0901584222
1.725,-0.672156475,-0.181286649
1.7275,-0.678826129,-1.3113785
1.73,-0.237424776,-0.246727552
1.7325,0.588636381,-0.907133712
1.735,0.69299445,-0.399772971
1.7375,0.697039506,0.0360200879
1.74,0.338562923,0.746635954
1.7425,-0.520378201,0.350599914
1.745,-1.12696409,0.415230238
1.7475,-1.16165375,0.065962445
1.75,-0.494224107,-0.199586085
1.7525,0.365012216,-0.594873383
1.755,1.30595142,-0.542645824
1.7575,1.19667151,-0.389140149
1.76,0.508014514,0.561523234
1.7625,-0.24494081,0.694164797
1.765,-0.918378537,0.308891933
1.7675,-1.32209879,0.303512972
1.77,-0.634437702,-0.682178003
1.7725,0.387667259,-1.38255245
1.775,1.33255507,-1.30589818
1.7775,1.34289903,-0.294299115
1.78,0.70292273,0.311315984
1.7825,-0.451294794,1.35941103
1.785,-1.61485281,0.815140008
1.7875,-1.49586951,0.339632875
1.79,-0.814004936,-0.141896045
1.7925,0.436132616,-1.15807046
1.795,1.56818721,-1.01636783
1.7975,1.41481797,-0.17230796
1.8,0.58926306,-0.247656022
1.8025,-0.772903787,1.22438958
1.805,-1.4716822,1.78526088
1.8075,-1.16468188,1.13611225
1.81,-0.510071594,0.0780240094
1.8125,0.641966694,-2.0406379
1.815,1.49800911,-1.20191244
1.8175,1.04434864,-0.774818793
1.82,0.802632705,0.408758252
1.8225,-0.521122607,1.66411438
1.825,-1.06634431,1.97291305
1.8275,-0.878037088,0.673540003
1.83,-0.895880402,-0.803215198
1.8325,0.268218817,-1.44706301
1.835,1.08319266,-1.18565452
1.8375,0.665706345,-0.847190859
1.84,0.526495005,0.644529298
1.8425,-0.0835846599,1.38501512
1.845,-0.310661624,1.15603155
1.8475,-0.316221365,0.24315616
1.85,-0.285960851,0.030345125
1.8525,-0.380574004,-1.50384134
1.855,-0.212785892,-0.954848142
1.8575,0.374666741,-0.591948872
1.86,0.594124868,0.476312234
1.8625,0.577064677,1.30733709
1.865,0.0942906723,0.611873781
1.8675,-0.279330385,0.602356526
1.87,-0.686621669,0.0355227843
1.8725,-0.820535828,-0.380966938
1.875,-0.70914198,-0.412229493
1.8775,-0.084794937,-0.238101853
1.88,0.787694607,-0.608656608
1.8825,0.975736496,0.101152389
1.885,0.610234296,0.894237662
1.8875,-0.561547612,0.551025794
1.89,-1.10050068,0.639399704
1.8925,-1.29119205,-0.267537249
1.895,-0.627223687,-0.305743111
1.8975,0.48367317,-0.962347879
1.9,1.51363173,-0.519671261
1.9025,1.38924891,-0.864174855
1.905,0.348656533,-0.320401433
1.9075,-0.413334604,0.812463597
1.91,-1.56821999,1.00403315
1.9125,-1.33389439,0.604427959
1.915,-0.46308464,-0.64603635
1.9175,0.768562831,-1.60621989
1.92,1.49988213,-1.28839081
1.9225,1.39759026,-0.546600044
1.925,0.531466058,0.461089634
1.9275,-0.583155757,1.39624583
1.93,-1.61280257,1.84882388
1.9325,-1.26882861,0.462127215
1.935,-0.0380650886,-0.382301741
1.9375,0.611217143,-1.37594688
1.94,0.928342179,-1.44010458
1.9425,0.567740823,-0.54268193
1.945,0.166532939,0.899979033
1.9475,-0.1529774,1.44028921
1.95,-0.595920743,1.10144096
1.9525,-0.25452113,0.346145233
1.955,-0.0228139355,-0.696217155
1.9575,0.082062285,-1.73335265
1.96,0.257700859,-1.13967012
1.9625,0.0487589507,0.193755276
1.965,0.574149464,0.916420033
1.9675,0.46068975,0.771167434
1.97,0.425855731,0.310445671
1.9725,-0.518971461,0.0521501054
1.975,-0.778719168,0.231879792
1.9775,-1.20398902,-0.51646125
1.98,-0.509957598,-0.400801305
1.9825,0.731051408,0.331642416
1.985,1.09673875,-0.012953547
1.9875,0.935282199,0.223046837
1.99,0.116963792,-0.175846478
1.9925,-0.723324384,0.918819856
1.995,-1.68675235,0.734098695
1.9975,-1.19487409,0.138868079
2,-0.216656242,-0.610306589
2.0025,0.824968622,-1.10721335
2.005,1.68397195,-1.22288323
2.0075,0.739599787,-0.41648593
2.01,-0.378938566,1.07303672
2.0125,-1.21342119,1.32722539
2.015,-1.18600216,1.07838353
2.0175,-0.674919927,-0.0758097155
2.02,0.0697146132,-0.765733019
2.0225,1.03761882,-1.02470392
2.025,0.996675575,-0.601253064
2.0275,0.546001997,0.248160605
2.03,-0.0756875062,1.06541767
2.0325,-0.649538478,2.14381447
2.035,-0.778704656,0.798764049
2.0375,0.0386853523,-0.925261267
2.04,-0.194995552,-0.66391133
2.0425,0.138712766,-1.36598358
2.045,0.291029048,-0.0900496931
2.0475,0.322145646,0.521734478
2.05,0.532998314,0.831590481
2.0525,0.382115756,1.03405166
2.055,-0.211679007,0.766912902
2.0575,-1.11559473,-0.308811308
2.06,-0.926128859,-0.667053998
2.0625,-0.562463528,-0.537951675
2.065,0.381492034,0.129758529
2.0675,1.32961353,-0.360635544
2.07,1.1712434,-0.329883984
2.0725,0.342423235,-0.0433125187
2.075,-0.985878623,-0.271092568
2.0775,-1.52319033,0.638543767
2.08,-1.17335206,1.10511501
2.0825,0.00323814332,-0.0636407881
2.085,0.745227556,-1.30719491
2.0875,1.61613009,-1.2155115
2.09,0.690251292,-0.723528365
2.0925,-0.118390341,0.0016626548
2.095,-0.58900077,1.37877891
2.0975,-1.08345604,1.28812061
2.1,-0.872408402,0.287260641
2.1025,0.0970363445,-0.812968518
2.105,0.237654784,-1.14151387
2.1075,0.596684695,-1.36677563
2.11,0.458721019,-0.0803687139
2.1125,0.239779,0.762670317
2.115,0.371804382,1.59541991
2.1175,-0.396171203,1.37939883
2.12,-0.449604741,-0.0828115192
2.1225,-0.942796084,-0.380776673
2.125,-0.380965295,-1.17206365
2.1275,0.21633262,-0.763551728
2.13,0.939988232,0.148580775
2.1325,1.14556969,0.202719288
2.135,0.767171485,0.825831447
2.1375,-0.677749625,0.459425189
2.14,-1.31077696,0.222375621
2.1425,-1.45176501,0.580954326
2.145,-0.804793901,-0.481570742
2.1475,1.04413458,-0.335158623
2.15,1.40925997,-1.07064014
2.1525,1.3313227,-0.327143285
2.155,0.222555447,-0.0770270844
2.1575,-0.825309398,0.780497435
2.16,-1.37683322,1.29912299
2.1625,-0.487328295,0.635649645
2.165,0.396376887,-0.633639973
2.1675,0.815601678,-1.90697636
2.17,0.878457548,-1.03738991
2.1725,0.666835279,-0.580383654
2.175,0.452215971,1.25897964
2.1775,-0.0625659716,1.4958921
2.18,-0.362277181,1.22906943
2.1825,-0.446120653,0.446642296
2.185,-0.919552673,-0.484023097
2.1875,-0.495546177,-1.47358011
2.19,0.0863330363,-0.35171327
2.1925,0.887232645,0.348657647
2.195,1.04290378,-0.0826400419
2.1975,0.54029618,0.810409557
2.2,-0.710009555,0.210307473
2.2025,-1.34049454,0.138846819
2.205,-1.28293622,-0.375635832
2.2075,-0.369906537,-0.052152411
2.21,0.938657176,-0.0274822756
2.2125,1.51552149,-1.51516894
2.215,0.933019921,-0.390898271
2.2175,0.389730555,-0.197979449
2.22,-0.969390433,0.946862345
2.2225,-1.03589011,1.27379811
2.225,-0.468074579,0.461404449
2.2275,-0.0544344508,-0.884680337
2.23,0.616551295,-1.79893069
2.2325,0.793508543,-0.780852776
2.235,0.443774085,-0.157800136
2.2375,0.369585628,0.958935005
2.24,0.231061627,2.22534076
2.2425,-0.0367462984,0.711141747
2.245,-0.800989411,0.552529614
2.2475,-0.869693912,-0.785026333
2.25,-0.589052478,-0.938258154
2.2525,0.20733944,-0.577951136
2.255,1.24876889,0.0351786928
2.2575,1.28368374,0.885667774
2.26,0.532319293,0.601381846
2.2625,-0.745529483,-0.13366614
2.265,-1.46688385,0.485760536
2.2675,-1.19487314,-0.281534856
2.27,0.107600671,-0.703497205
2.2725,0.783732921,-0.564810022
2.275,1.07323127,-0.864717276
2.2775,0.672544953,-0.0439915659
2.28,-0.220692562,0.47778061
2.2825,-0.39505527,1.77145467
2.285,-0.490643597,1.57136773
2.2875,-0.206103178,0.489866211
2.29,-0.279665815,-0.784721227
2.2925,0.031494714,-0.975201021
2.295,0.53186302,-1.05401786
2.2975,0.989076922,0.057827832
2.3,1.14874769,0.717983322
2.3025,0.228871508,1.05425561
2.305,-0.482772981,0.338737864
2.3075,-0.931214036,-0.467183178
2.31,-1.36490846,-0.0582262096
2.3125,-0.284085676,-0.380343998
2.315,1.00213887,-0.435307095
2.3175,1.54267992,-0.856685917
2.32,0.852086326,-0.280283587
2.3225,-0.274267681,0.724357751
2.325,-1.24142194,1.07761802
2.3275,-0.73123938,1.21807245
2.33,-0.232297486,0.538316946
2.3325,0.119892983,-0.679785802
2.335,0.692969282,-0.667989719
2.3375,0.520161922,-0.77183753
2.34,0.27769346,0.129912985
2.3425,0.0914651213,0.95549492
2.345,0.0459758963,1.5136869
2.3475,-0.112825893,0.608820103
2.35,-0.8366347,0.0142494102
2.3525,-0.672454857,-1.0138808
2.355,-0.391170431,-0.152934887
2.3575,0.755077667,-0.0651038605
2.36,1.19285076,0.15756637
2.3625,0.946829807,0.0976146158
2.365,-0.030703679,0.968781815
2.3675,-1.0088038,0.40551189
2.37,-1.51806448,0.199678113
2.3725,-0.732039475,0.646121878
2.375,0.639741381,-0.386586229
2.3775,1.46641745,-1.36241934
2.38,0.632304471,-0.307592405
2.3825,0.448002285,-0.484778724
2.385,-0.255173513,0.941155076
2.3875,-0.117285075,1.49752302
2.39,-0.299718694,0.661743358
2.3925,-0.461861118,-0.132286041
2.395,-0.265822948,-0.829578915
2.3975,-0.18930745,-1.90911383
2.4,0.450355121,-0.103810298
2.4025,1.28863186,0.838608379
2.405,1.01274245,1.68274028
2.4075,-0.237627541,0.46106115
2.41,-1.12204276,0.47843003
2.4125,-1.26367638,-0.542244133
2.415,-0.664361658,-0.565938512
2.4175,0.669275517,-0.155865807
2.42,1.49600803,-0.683481289
2.4225,1.09934937,-0.14440226
2.425,-0.0156000025,-0.529934964
2.4275,-0.328303112,0.553358256
2.43,-0.88098198,1.31661588
2.4325,-0.642398049,0.377010435
2.435,-0.292247669,-0.212195641
2.4375,-0.288087746,-0.953640856
2.44,-0.155820408,-1.34142659
2.4425,0.99267109,-0.453149643
2.445,1.19872875,1.0689907
2.4475,0.869874246,1.49941249
2.45,-0.443784329,0.919221777
2.4525,-1.55704729,0.315108912
2.455,-1.41363359,-0.378831581
2.4575,-0.121971165,-0.665307039
2.46,1.18837586,-0.360064707
2.4625,1.41271188,-0.717157802
2.465,0.902455958,-0.499487543
2.4675,-0.305210959,0.221666724
2.47,-0.789349379,1.65633913
2.4725,-0.790224986,1.19691483
2.475,-0.383576327,0.588225087
2.4775,-0.146853925,-0.565196139
2.48,-0.290884935,-1.76866872
2.4825,0.383808312,-1.80678308
2.485,0.504504241,-0.0192769072
2.4875,1.14399921,1.14071626
2.49,0.309964116,1.51370632
2.4925,-0.537123822,1.26855087
2.495,-1.52815188,-0.683057975
2.4975,-1.13095773,-0.593416355
""",
"""Time,Input,Output
0,-0.194916632,1.03738882
0.0025,1.4447995,-0.111119934
0.005,1.13206859,-1.90084727
0.0075,-0.481897176,0.0656804712
0.01,-0.490340868,0.78260735
0.0125,0.590371107,1.29154807
0.015,1.05941815,0.464794291
0.0175,1.19122361,-1.49618836
0.02,0.400404983,-1.47660644
0.0225,-0.690793072,1.43635215
0.025,0.351752099,0.903416824
0.0275,0.701598133,0.904633802
0.03,1.46528481,-1.511298
0.0325,0.00689966756,-2.03343876
0.035,-0.235128395,-0.32439398
0.0375,-0.236571356,1.19905623
0.04,0.85175239,0.806026718
0.0425,0.51370125,-0.601378071
0.045,0.0401978637,-0.424728094
0.0475,-1.47349896,0.550508025
0.05,-1.25753243,0.995871659
0.0525,0.260185428,1.49020056
0.055,0.225377872,0.501116207
0.0575,-0.381718318,-0.586009545
0.06,-1.30462956,-0.201668387
0.0625,-1.44806398,0.818300454
0.065,-0.0609602599,2.30535549
0.0675,0.673334075,-0.410988531
0.07,-0.0155282444,-0.198346332
0.0725,-0.929279848,-0.259127381
0.075,-0.706072851,0.726441113
0.0775,-0.109205189,0.385798122
0.08,0.766452422,0.128350034
0.0825,1.10007006,-1.27636543
0.085,-0.615128072,-1.2088155
0.0875,-0.371051271,0.51396237
0.09,0.519579728,0.512126313
0.0925,0.998686694,-0.126435555
0.095,0.750439189,-1.59392154
0.0975,0.138716227,-1.92854644
0.1,-0.243797355,0.0991360745
0.1025,0.462658472,0.103293614
0.105,1.2518551,-0.336818931
0.1075,1.12318234,-1.37941649
0.11,-0.140763325,-0.278992305
0.1125,-1.08771831,-0.242260022
0.115,-0.0283179227,0.775469116
0.1175,0.572711197,1.07307285
0.12,0.855710584,-0.379824334
0.1225,-0.989018494,-0.615004075
0.125,-1.50248643,0.631531387
0.1275,-0.479284617,0.888242062
0.13,0.447122067,0.604346108
0.1325,0.25232749,0.429490748
0.135,-0.421446534,-0.167089354
0.1375,-1.12565626,0.263935143
0.14,-0.962104326,1.16075585
0.1425,1.04144884,0.881506036
0.145,0.860000744,0.000930761158
0.1475,-0.191784914,-1.14258645
0.15,-0.318157503,-0.35442971
0.1525,-0.0687077714,0.327839335
0.155,0.523289793,0.958554645
0.1575,1.80685974,-1.35312333
0.16,0.682675919,-1.152818
0.1625,-0.50767189,-0.373411486
0.165,-0.214079825,0.454423871
0.1675,1.10997254,0.222046331
0.17,1.97551969,-0.507691544
0.1725,0.561795725,-0.97708202
0.175,-0.514413192,-0.880299104
0.1775,-1.13367276,1.16714757
0.18,-0.103086984,0.905900165
0.1825,0.665848465,-0.55972713
0.185,-0.12678443,-0.860362286
0.1875,-0.60719246,-0.0359820698
0.19,-1.49176156,0.792402205
0.1925,-0.708588195,1.59272601
0.195,0.651451726,0.0992620465
0.1975,0.123680656,-0.335206942
0.2,-0.920198542,-0.413906409
0.2025,-1.24348701,1.42536914
0.205,-0.583757683,1.85710044
0.2075,0.739445488,0.932472183
0.21,1.00854878,-0.890524084
0.2125,-0.441091121,-1.13024438
0.215,-0.424479954,-0.154951476
0.2175,-0.160678359,0.715549948
0.22,1.55930581,-0.186826303
0.2225,1.07625479,-0.63857701
0.225,-0.08054437,-1.17834137
0.2275,-0.786243029,-0.40884182
0.23,-0.263088129,0.269604061
0.2325,0.929213272,-0.317590705
0.235,1.26064535,-0.266848393
0.2375,0.158396093,-1.09939917
0.24,-1.17458206,-0.682474602
0.2425,-1.24304938,0.194458942
0.245,0.770702344,0.811559968
0.2475,0.415335454,-0.809434627
0.25,-0.445930695,-0.386784177
0.2525,-1.72304218,-0.47549456
0.255,-0.99115278,1.67411104
0.2575,0.130572764,0.595461092
0.26,0.622536361,-0.0976676253
0.2625,-0.0951171499,-0.591875394
0.265,-1.00503495,0.018297531
0.2675,-0.636253523,1.29504769
0.27,0.811027844,1.37658323
0.2725,1.55458611,-0.426653115
0.275,1.10327891,-0.961195067
0.2775,0.0109403836,-1.43433307
0.28,-0.371301903,0.434890665
0.2825,0.688785715,0.695843453
0.285,1.05007729,-0.716302087
0.2875,0.460521387,-1.49952641
0.29,-0.342775987,-0.512719014
0.2925,-1.02536966,0.150416075
0.295,0.223469731,0.388135282
0.2975,0.118666411,0.0203981407
0.3,0.297466207,-0.621189326
0.3025,-0.917955677,-0.411259657
0.305,-1.70344542,1.08899289
0.3075,-0.603265022,1.40627562
0.31,0.408375261,0.917720297
0.3125,0.682359007,0.0473079326
0.315,-0.522426101,-0.779014202
0.3175,-0.911711687,0.557478274
0.32,-0.0278294301,0.651222168
0.3225,1.11539268,0.0428470722
0.325,1.57835668,-0.327921866
0.3275,0.598691189,-0.964469932
0.33,-0.562009348,-0.373075475
0.3325,0.133791186,0.172825303
0.335,1.29731928,-0.00766550978
0.3375,1.37123471,-1.11865362
0.34,0.039449003,-1.65822555
0.3425,-1.02610869,-0.69599916
0.345,-0.243807436,0.607308924
0.3475,0.0340316564,0.868215722
0.35,0.608286797,-0.66299025
0.3525,-0.505888354,-0.935058088
0.355,-1.49397668,0.285921505
0.3575,-1.1205422,0.974045916
0.36,0.585070986,2.10601345
0.3625,0.541877896,0.508804888
0.365,-0.111457181,-0.77048682
0.3675,-0.712537318,0.375165474
0.37,-0.273628241,0.954244424
0.3725,0.588799881,0.797944614
0.375,1.53290419,0.196955612
0.3775,0.836408281,-1.01173486
0.38,-0.29102276,-0.239428486
0.3825,-0.436613941,0.279066674
0.385,0.619071978,0.701874877
0.3875,1.26708093,-0.333443005
0.39,0.18752911,-1.34176819
0.3925,-0.75928279,-0.991636824
0.395,-1.07373852,0.860397617
0.3975,-0.517043463,0.681889978
0.4,0.705608691,-0.516259511
0.4025,0.118933683,-0.902528387
0.405,-0.815434699,-0.0454754386
0.4075,-1.55028139,0.417450245
0.41,0.170619413,1.45284157
0.4125,0.610499986,0.511347744
0.415,1.0692828,-0.0441430183
0.4175,0.060208662,0.203778518
0.42,-0.463738644,0.429535373
0.4225,0.380329549,0.92430238
0.425,1.65706382,-0.249491907
0.4275,1.46290326,-0.804155005
0.43,0.150084168,-0.913502075
0.4325,-0.826710926,-0.679837881
0.435,-0.414640259,0.0916963295
0.4375,0.415377499,-0.164057369
0.44,0.208846273,-0.605655884
0.4425,-0.325243428,-1.5155512
0.445,-1.70288178,0.162895046
0.4475,-1.53897991,-0.0314985303
0.45,0.110454545,1.44896106
0.4525,0.933353606,0.0526597302
0.455,0.0904586822,-0.869388796
0.4575,-1.36642972,0.583412453
0.46,-0.44864517,1.53648244
0.4625,1.10735101,1.29391248
0.465,1.30245012,0.00887777016
0.4675,0.205467316,-0.362100781
0.47,-0.243921476,-0.276299476
0.4725,-0.864733214,0.269431354
0.475,0.612397908,0.172761901
0.4775,1.18142918,-0.454937454
0.48,0.487285141,-1.4165079
0.4825,-1.16076683,-1.74538723
0.485,-1.59030084,0.208324596
0.4875,-0.554246793,0.966368856
0.49,0.497943945,0.590903996
0.4925,0.217039473,-1.05152978
0.495,-1.07482458,0.540835906
0.4975,-1.11026371,1.17778272
0.5,0.242933969,1.28831793
0.5025,0.920731839,0.516881975
0.505,1.2204665,0.522500879
0.5075,-0.111236241,-0.355927269
0.51,-0.520222745,1.32975399
0.5125,0.376803544,1.18635159
0.515,1.72453003,0.832889509
0.5175,1.05188539,-0.908079563
0.52,-0.189189637,-2.11456975
0.5225,-1.21314075,-0.495751006
0.525,-0.659557437,0.806109335
0.5275,0.10874862,0.224174149
0.53,0.750367158,-1.00900449
0.5325,-0.80862342,-0.836031618
0.535,-1.06370155,-0.371440696
0.5375,-0.494465843,0.475576506
0.54,0.91020138,1.05020096
0.5425,1.35046509,0.258617013
0.545,-0.189044485,-0.615646587
0.5475,-0.537582337,0.566863053
0.55,-0.146910847,1.8637599
0.5525,1.03211031,0.949183423
0.555,1.69148551,-0.130172101
0.5575,0.0288316974,-1.10122643
0.56,-0.889979072,-0.522528981
0.5625,-1.22082502,0.17054032
0.565,0.395713425,0.600968783
0.5675,0.974072758,-0.9213396
0.57,-0.504257832,-1.09743607
0.5725,-1.30439939,-0.391767915
0.575,-0.839652963,0.803756748
0.5775,-0.19348544,1.89747392
0.58,1.01761389,-0.241645042
0.5825,0.683065691,-0.583146949
0.585,-0.700460229,0.0753017641
0.5875,-0.634790859,0.725407797
0.59,0.903716945,2.21828733
0.5925,1.34975378,0.134303485
0.595,1.38669325,-0.945605568
0.5975,-0.179959331,-1.6999124
0.6,-1.02296121,0.646045637
0.6025,-0.493351715,1.44890995
0.605,0.617177562,-0.818423107
0.6075,0.493397051,-1.60521444
0.61,-1.04050608,-0.746417833
0.6125,-1.60823769,-0.171763285
0.615,-0.969121704,1.40138895
0.6175,0.760074277,0.489718458
0.62,1.14798401,-0.174328143
0.6225,-0.183522788,-0.828431134
0.625,-0.475716734,0.593251723
0.6275,-0.00585526656,0.856331174
0.63,1.24209318,1.05822218
0.6325,1.37895751,-0.272530856
0.635,-0.566719174,-1.15092834
0.6375,-0.718400662,-0.546883101
0.64,-1.13029216,0.494851901
0.6425,-0.21046438,0.536298386
0.645,0.216642529,-1.13378288
0.6475,-0.578091158,-1.40269868
0.65,-1.49297041,-1.16828207
0.6525,-1.01353798,0.937609903
0.655,0.71164373,1.25747624
0.6575,1.17735431,-0.660120604
0.66,0.4783614,-0.529988587
0.6625,-0.496628738,0.602753731
0.665,-0.145583334,1.60076132
0.6675,1.01405887,1.34094307
0.67,1.33466233,-0.670705553
0.6725,0.0071224274,-0.792504407
0.675,-1.63024352,-1.26224114
0.6775,-0.934483951,0.0999651041
0.68,-0.0702805439,0.255003882
0.6825,0.418416514,-0.670518967
0.685,-0.153366112,-1.77931154
0.6875,-1.09206313,-1.38834484
0.69,-0.784898271,0.345927432
0.6925,-0.0884623374,1.35639028
0.695,1.3249145,1.10683173
0.6975,1.31795778,-0.677746022
0.7,0.0172251028,0.0852824404
0.7025,-0.963621977,1.05172517
0.705,0.796360635,1.15871127
0.7075,0.798554007,-0.0299829536
0.71,0.461498916,-1.57062924
0.7125,-0.903017373,-1.33465126
0.715,-1.23377184,0.313442446
0.7175,-0.569585604,0.921867738
0.72,-0.0562641773,-0.705142316
0.7225,0.449024435,-1.04212336
0.725,-0.304711424,-0.429272732
0.7275,-0.617405384,-0.212889723
0.73,0.31550341,1.54412436
0.7325,1.20178933,1.75848957
0.735,1.6417037,0.121727536
0.7375,0.43662895,-0.676050366
0.74,-0.601247641,0.949233178
0.7425,-0.784718379,1.33560001
0.745,0.499084372,0.46626072
0.7475,0.196001111,-0.599542722
0.75,-0.744030108,-1.07908702
0.7525,-1.72458871,0.0633590109
0.755,-0.981011357,-0.0495221637
0.7575,0.0705195078,0.0459789478
0.76,1.22799019,0.136395465
0.7625,0.558464537,-0.307999094
0.765,-0.220992712,0.528292358
0.7675,-0.133566788,1.19658172
0.77,0.719581603,1.53126623
0.7725,1.01529913,0.514641748
0.775,0.43576052,-0.676121424
0.7775,-1.14005537,-1.19016267
0.78,-1.53678714,1.20109135
0.7825,-0.846314629,0.215406476
0.785,0.269870832,-0.752444821
0.7875,-0.139259761,-1.54086742
0.79,-1.04377887,-0.522251924
0.7925,-0.685283125,0.169122638
0.795,0.514477046,0.717326156
0.7975,1.3457999,0.541528063
0.8,1.07869362,-0.270203209
0.8025,-0.275555277,-0.0202835097
0.805,-0.551209249,0.331419847
0.8075,-0.234796531,0.99907708
0.81,0.616696357,-0.124797746
0.8125,0.304331745,-1.04213071
0.815,-0.940146111,-1.13417341
0.8175,-1.67489379,-0.817766043
0.82,-0.213442724,0.259152646
0.8225,0.827975642,0.370902782
0.825,0.920680492,-0.754674287
0.8275,0.074614916,-0.574352184
0.83,-0.44239691,0.470909009
0.8325,0.126847167,1.43094048
0.835,1.08046955,0.556403376
0.8375,0.878899457,-0.53206953
0.84,-0.387475102,-0.27942381
0.8425,-1.43235314,-0.224231467
0.845,-1.47841093,0.468902963
0.8475,-0.182345063,0.686517562
0.85,0.684746261,-0.557627579
0.8525,-0.175361572,-1.58758944
0.855,-0.187381159,-0.593279162
0.8575,-0.283542294,0.965872495
0.86,1.32811153,0.963583009
0.8625,1.86305978,-0.016330704
0.865,0.882601798,-0.720884713
0.8675,-0.773874702,0.204642082
0.87,-0.957614613,0.702683554
0.8725,-0.536695216,0.786112145
0.875,0.442319753,-0.324052978
0.8775,-0.104252229,-1.50428226
0.88,-1.30933091,-1.37020538
0.8825,-1.43833044,0.313459988
0.885,0.0565946597,0.679329026
0.8875,1.36350902,0.18673126
0.89,1.18624432,-0.411777708
0.8925,-0.000141621392,-0.047317592
0.895,-0.356114043,1.14964037
0.8975,0.317895731,1.53964104
0.9,0.943236629,0.797418036
0.9025,0.235995717,-0.811000435
0.905,-1.20056018,-0.864520149
0.9075,-1.77765436,-0.303447956
0.91,-0.446855155,-0.225786964
0.9125,0.747950111,-0.201383549
0.915,1.31045895,-1.55032591
0.9175,0.206453698,-1.42981588
0.92,0.0900624451,0.534091852
0.9225,0.0868485192,1.62372693
0.925,1.03621409,0.998480949
0.9275,0.64617198,0.453691007
0.93,-0.555371491,-0.572603396
0.9325,-1.22586198,0.175138384
0.935,-0.90543414,0.630835606
0.9375,0.17113543,0.509860347
0.94,0.33291173,-1.21656282
0.9425,-0.384326356,-1.77669144
0.945,-0.440855185,-0.750478612
0.9475,-0.0287610325,0.541230086
0.95,0.95677108,0.982533858
0.9525,1.47793391,0.303301318
0.955,0.411039534,0.525552199
0.9575,-1.44232084,0.0996714909
0.96,-0.501695161,1.04796409
0.9625,0.203048599,0.858941227
0.965,0.00227353344,-0.891790751
0.9675,-0.446145021,-1.06611881
0.97,-1.42093075,-0.496391623
0.9725,-0.648908313,-0.0291591021
0.975,0.704415618,0.656496563
0.9775,1.53181716,-0.1819884
0.98,0.752278922,0.0233839473
0.9825,-0.574026781,-0.231597268
0.985,-0.881792469,0.8937204
0.9875,-0.115027451,1.09545213
0.99,0.580935678,0.915418632
0.9925,-0.268517029,-1.43386174
0.995,-1.28383288,-0.78004479
0.9975,-1.38655952,0.411421636
1,0.28176121,0.219433151
1.0025,0.975347893,-0.232640609
1.005,1.65233494,-0.785408893
1.0075,-0.390185674,-0.654301128
1.01,-0.891536187,0.773705221
1.0125,0.0468971641,1.69537117
1.015,0.965938277,0.696189251
1.0175,0.230627766,-0.462302177
1.02,-0.926207971,-0.816713698
1.0225,-1.55982285,-0.0220888758
1.025,-0.665792022,0.689233888
1.0275,0.558516028,-0.173806649
1.03,1.03769151,-0.804706193
1.0325,0.236270454,-1.03685976
1.035,-0.74839602,-0.125528478
1.0375,0.229674808,0.908041885
1.04,0.827181812,1.61892917
1.0425,0.571624999,-0.234522085
1.045,-0.572743376,-0.219636671
1.0475,-1.48431688,0.324891319
1.05,-0.813967816,1.35604067
1.0525,0.203885071,0.363874612
1.055,1.01571655,-0.941219837
1.0575,0.688673501,-1.04951447
1.06,-0.511612871,-1.04145261
1.0625,-0.320204204,1.03452582
1.065,0.945805146,0.970647298
1.0675,0.839921036,0.155237577
1.07,0.15813045,-0.827751984
1.0725,-1.51061161,0.658173429
1.075,-1.4800238,0.425444293
1.0775,0.0496085779,0.492945865
1.08,1.21804267,-1.20750854
1.0825,0.623336211,-1.30238788
1.085,-0.516991832,-0.841289482
1.0875,-0.313164554,-0.248859773
1.09,0.820543446,0.907248055
1.0925,1.11030265,0.271210523
1.095,0.0156481782,-0.556848381
1.0975,-0.777771278,-0.1184485
1.1,-1.47976868,1.01409026
1.1025,-0.595564807,1.06170632
1.105,0.686932281,0.220820111
1.1075,0.790375211,-1.79911688
1.11,0.13790772,-1.55778787
1.1125,-0.104043908,0.150002011
1.115,0.771846324,1.33031898
1.1175,1.37722857,0.416910214
1.12,0.804723844,-1.01166712
1.1225,-1.14456868,-0.534089311
1.125,-1.87745908,0.88679387
1.1275,-1.14577259,1.13651536
1.13,0.254447021,-0.0256622598
1.1325,1.30290854,-0.966429036
1.135,0.077639474,-1.02734885
1.1375,-0.621437889,-1.11130261
1.14,0.0990095423,0.880746933
1.1425,0.959962547,0.543689328
1.145,0.88656784,0.462075465
1.1475,-0.301328738,-0.0140166006
1.15,-1.5676033,1.18215815
1.1525,-1.27605285,1.53077092
1.155,0.085959844,0.989240656
1.1575,0.750076634,-1.2372135
1.16,0.313115353,-1.63491702
1.1625,-0.323910904,-1.31085858
1.165,-0.36861248,-0.246616745
1.1675,0.450248815,1.60740138
1.17,1.17293191,-0.394796152
1.1725,0.230670144,-0.777558531
1.175,-1.22816751,-0.0391140461
1.1775,-1.13668651,0.124251611
1.18,0.243476233,1.79790795
1.1825,1.13241259,-0.383709609
1.185,0.800332832,-1.86616861
1.1875,-0.594319505,-0.965973033
1.19,0.0426363124,0.100011051
1.1925,0.417719437,1.01929473
1.195,0.92572643,0.207545704
1.1975,0.688842407,0.300557365
1.2,-1.19749506,-0.191660614
1.2025,-1.42091793,1.03702295
1.205,-0.551003017,1.04015624
1.2075,0.974188614,0.622482665
1.21,1.22080984,-1.03160141
1.2125,-0.426238441,-0.923465603
1.215,-0.358035335,0.760193891
1.2175,0.0570654826,1.32597436
1.22,0.995879289,1.45085956
1.2225,0.734121951,-0.717723361
1.225,-1.22729246,0.790802368
1.2275,-1.1610994,0.729043628
1.23,-0.470337575,0.924559905
1.2325,0.734366137,0.717114594
1.235,1.07081719,-1.33184521
1.2375,0.613867979,-1.2128762
1.24,-0.360189052,-0.390517342
1.2425,-0.486131865,1.6216739
1.245,0.424785806,1.25242689
1.2475,1.0262637,-0.378124398
1.25,-0.631623065,-0.607513104
1.2525,-1.7556607,-0.471740014
1.255,-0.735887,1.2392563
1.2575,0.548646738,0.816020278
1.26,1.87818915,-1.52752462
1.2625,1.11627321,-1.20258208
1.265,-0.45813477,-0.420707185
1.2675,-1.18419581,0.541712603
1.27,-0.213362284,1.20897223
1.2725,0.899056425,0.59068106
1.275,-0.426548915,0.0925872094
1.2775,-1.07833196,-0.553738177
1.28,-0.684969324,-0.0760978893
1.2825,0.728995977,0.93744235
1.285,1.68136455,-0.847559767
1.2875,0.892849247,-2.29105824
1.29,-0.727646269,-0.864530752
1.2925,-1.10469408,0.650163638
1.295,-0.400853938,1.89940992
1.2975,0.21073374,0.692819573
1.3,0.37181855,-0.565387343
1.3025,-0.408505977,-0.906849526
1.305,-1.10195915,-0.00904153154
1.3075,0.458953941,1.04282764
1.31,1.34708432,-0.125105139
1.3125,0.300362256,-0.797304024
1.315,-0.753332388,-0.222866103
1.3175,-1.23832811,0.845829665
1.32,-0.680504357,1.78900436
1.3225,0.229253066,0.737917199
1.325,1.20458698,-0.444000089
1.3275,-0.137956058,-1.49432317
1.33,-0.123326958,-1.21525648
1.3325,0.118640484,0.347147244
1.335,1.19015796,0.243571977
1.3375,1.04625481,-0.277038985
1.34,-0.543938605,-1.57499036
1.3425,-2.03827759,0.156225524
1.345,-1.45732028,0.529773159
1.3475,0.728573904,0.601759122
1.35,1.07748326,-0.955087959
1.3525,0.455978995,-1.16729403
1.355,-0.506781473,-0.264801542
1.3575,-0.304960173,0.22312469
1.36,0.556282584,0.960593471
1.3625,0.332704054,-0.433393186
1.365,-0.324417412,0.169833401
1.3675,-1.20671098,0.139693163
1.37,-0.935102311,1.08184187
1.3725,0.592668424,0.918256689
1.375,1.58771422,-0.679506388
1.3775,0.795463609,-2.06962297
1.38,-0.719116715,-1.77080438
1.3825,-0.914401091,0.748052877
1.385,-0.478489904,1.05775722
1.3875,0.514718565,0.829850238
1.39,-0.00534245774,-0.416927258
1.3925,-0.675391548,-0.727405986
1.395,-0.428814801,1.03403957
1.3975,0.362555765,0.1015783
1.4,1.37738067,-0.671116946
1.4025,0.673038709,-1.16737183
1.405,-0.872879098,-1.03372028
1.4075,-1.62406485,0.366583028
1.41,-0.696384971,1.8430182
1.4125,0.289249279,1.36046301
1.415,0.933088816,-0.500145647
1.4175,0.0928405205,-1.11661873
1.42,-0.574566464,-0.750405641
1.4225,0.524841147,0.319992433
1.425,0.876348751,-0.226176751
1.4275,0.289626569,0.0231039463
1.43,-0.835094937,0.0392410302
1.4325,-1.66445036,0.234869656
1.435,-0.400603349,1.1367703
1.4375,0.565010687,0.469155955
1.44,1.06858707,-1.30484453
1.4425,0.345790384,-1.77119787
1.445,-0.516027507,-0.894721209
1.4475,-0.260679872,0.791096545
1.45,0.117031874,1.06194937
1.4525,0.646423715,0.298494875
1.455,-0.678282183,-0.454396326
1.4575,-0.800395629,0.561046161
1.46,-0.596605509,1.16440381
1.4625,0.495975584,0.277155911
1.465,1.11205347,-0.814756566
1.4675,0.0953744838,-1.7563209
1.47,-0.597560576,0.0529515228
1.4725,-1.0577774,0.410989552
1.475,-0.410795991,1.03784547
1.4775,0.777084019,0.287151303
1.48,0.353024553,-0.316714391
1.4825,-0.525088089,-0.297527423
1.485,-0.350319761,-0.084724055
1.4875,0.790678626,0.0787275783
1.49,1.27689334,-0.511186246
1.4925,-0.140563969,-0.621416809
1.495,-0.82154839,-1.33972602
1.4975,-1.05244533,0.667978167
1.5,-0.13134602,1.12309797
1.5025,1.01503846,0.338390335
1.505,0.946353583,-0.609179385
1.5075,0.032026639,-0.675102896
1.51,-0.52280418,-0.170003996
1.5125,-0.416799354,0.999598929
1.515,0.463024467,0.612696946
1.5175,0.0367892158,-0.545509323
1.52,-0.644714525,-0.215902397
1.5225,-0.932200109,0.654167694
1.525,-0.127680274,1.7365163
1.5275,1.0866896,0.0217776916
1.53,1.20076798,-0.222577457
1.5325,-0.607978622,-1.11316529
1.535,-1.30880673,-0.706841602
1.5375,-0.692757127,0.679266889
1.54,0.460720336,0.879976347
1.5425,1.23898794,-0.239701448
1.545,0.250437016,-0.47067985
1.5475,-0.919205269,-0.476785638
1.55,-0.125679738,0.645855951
1.5525,0.381051165,0.288645292
1.555,0.171643828,-0.402677741
1.5575,-0.463227029,-0.737049145
1.56,-1.16528708,0.0433390222
1.5625,-0.588357957,1.0452646
1.565,1.35832372,1.4634693
1.5675,1.30120465,-0.90549799
1.57,0.823756742,-1.47314876
1.5725,-0.900667746,-1.01788521
1.575,-1.12355815,0.432322623
1.5775,-0.0593774502,1.3909674
1.58,0.201184463,0.773894137
1.5825,0.49523276,-1.00770391
1.585,-0.395816244,-0.294904153
1.5875,-0.0825305764,0.707688501
1.59,0.124793472,0.548537409
1.5925,1.07252365,-0.282402453
1.595,0.0337509991,-1.4610114
1.5975,-1.15285091,0.121884873
1.6,-1.48443302,1.09675988
1.6025,0.111008114,1.69379661
1.605,1.35038534,0.654701195
1.6075,1.63286569,-1.35568304
1.61,0.072058527,-1.31552864
1.6125,-0.959389037,0.635316337
1.615,-0.558578793,0.370101413
1.6175,0.441750615,0.609587868
1.62,0.595436432,-0.758809237
1.6225,-0.426427981,-0.0614008357
1.625,-0.245087144,0.150052483
1.6275,0.654255572,1.07920305
1.63,0.552049018,0.38918507
1.6325,0.181287995,-1.02978357
1.635,-0.891816624,-1.51255356
1.6375,-1.49612549,-0.229409973
1.64,-0.3468215,0.92271646
1.6425,1.16857162,1.29911442
1.645,1.58327505,0.257080849
1.6475,0.567091216,-0.484650211
1.65,-0.845951825,-0.86955
1.6525,-0.942427461,0.208287079
1.655,0.326446036,0.723131567
1.6575,0.82206206,-0.289823795
1.66,0.0980736489,0.229114871
1.6625,-0.701623541,1.01984009
1.665,-0.224213478,0.710105832
1.6675,0.940239019,0.361777598
1.67,1.0905851,-0.720863652
1.6725,-0.596399289,-1.28903354
1.675,-1.37415141,-0.045637761
1.6775,-1.41605342,1.36306078
1.68,0.450394244,1.55124962
1.6825,1.87370793,0.769755286
1.685,0.877948146,-0.647735325
1.6875,-0.132802582,-1.07205848
1.69,-0.666584124,-0.0595046321
1.6925,-0.261238992,1.35869003
1.695,0.634909397,0.209708561
1.6975,0.532644069,-1.02587453
1.7,-0.554293469,-0.156457032
1.7025,-0.847472363,0.498839552
1.705,-0.124808108,0.18641826
1.7075,0.500511823,-0.786097164
1.71,0.620722505,-1.63616386
1.7125,-1.60851773,-1.21499145
1.715,-1.53342033,0.252934928
1.7175,-0.0932530282,1.75120828
1.72,1.29588134,0.806369578
1.7225,0.858250129,-0.231702567
1.725,-0.389406147,-0.422683785
1.7275,-0.87555146,-0.82794635
1.73,-0.630524111,0.928154588
1.7325,0.323329014,-0.122398029
1.735,0.81247894,-0.465107791
1.7375,0.246777557,-0.709776405
1.74,-0.533106575,0.11537867
1.7425,-0.117128475,0.420691381
1.745,1.09581739,0.672381657
1.7475,0.715239413,-1.26648725
1.75,-0.590432032,-1.77214772
1.7525,-1.06286659,0.219814934
1.755,-1.0651278,0.865302644
1.7575,0.735780158,0.504787042
1.76,1.62666733,-0.778843806
1.7625,0.223785042,-0.54046765
1.765,-1.31347642,-0.772896313
1.7675,-1.21621393,1.09744066
1.77,-0.100658898,0.650901014
1.7725,0.82047138,0.139716561
1.775,0.959131676,-0.0529529302
1.7775,0.157363767,-0.3610248
1.78,-0.0414443911,0.767945808
1.7825,0.246055027,0.86095801
1.785,0.662026482,-0.877221462
1.7875,0.309304485,-1.39717358
1.79,-0.486054016,-1.04057502
1.7925,-0.802825561,0.78273005
1.795,0.543215666,1.81302625
1.7975,1.37570529,-0.161076496
1.8,1.01052024,-1.20670853
1.8025,-0.7771915,-1.31979302
1.805,-1.39646174,-0.00864483035
1.8075,-0.244445518,0.844673687
1.81,0.743155257,1.19791822
1.8125,1.19366286,-0.119969909
1.815,0.010889246,0.308765493
1.8175,-0.448943448,0.174368239
1.82,-0.295145162,0.325867333
1.8225,0.367388864,0.423633699
1.825,0.192768181,-0.210319123
1.8275,-0.536937635,-0.727173964
1.83,-0.544579912,1.08354276
1.8325,-0.385129049,1.88369297
1.835,0.884890001,0.516302711
1.8375,0.611513499,-1.24811089
1.84,-0.869645223,-1.66969446
1.8425,-1.4545493,-0.101663294
1.845,-0.871496516,0.542210218
1.8475,0.798541239,0.634331124
1.85,1.50688605,-0.299493957
1.8525,0.253505577,-0.673124372
1.855,-1.11985832,0.104520106
1.8575,-1.19916846,-0.122145035
1.86,-0.427207437,-0.416947207
1.8625,1.00503841,-0.808507335
1.865,0.928264298,-0.40704957
1.8675,-0.445286599,-0.476879064
1.87,-0.705081382,0.845715554
1.8725,0.0227790718,0.772661934
1.875,0.166664009,-1.24703855
1.8775,-0.241014681,-1.8104899
1.88,-0.886004035,-0.942544195
1.8825,-0.726639668,1.36634356
1.885,0.482141299,1.33462234
1.8875,1.52534309,0.0858120259
1.89,0.558539083,-1.30586068
1.8925,-1.73814635,-1.03952279
1.895,-1.29664965,-0.2524216
1.8975,-0.13432804,0.703765891
1.9,1.28765595,0.692368508
1.9025,0.875518654,-0.016669773
1.905,-0.17192251,-0.976664383
1.9075,-1.35766098,0.156025901
1.91,-0.547283302,-0.132546712
1.9125,0.512454744,0.00765101328
1.915,0.888092974,-0.760961486
1.9175,0.129097349,-0.25797328
1.92,-0.512080162,0.864280022
1.9225,-0.0615235222,1.12693598
1.925,0.655864479,0.468492551
1.9275,0.190705129,-1.59820084
1.93,-0.458726388,-1.63556453
1.9325,-0.629282067,-0.282842418
1.935,0.573775,1.34698788
1.9375,0.898936357,0.656677697
1.94,1.07979339,-0.406128533
1.9425,-0.151442652,-1.11567185
1.945,-1.23172668,-0.547070564
1.9475,-0.775128132,0.729423149
1.95,0.367588525,0.802108301
1.9525,1.50996369,0.525340891
1.955,0.548402997,-0.249329722
1.9575,-0.955904424,0.243330918
1.96,-0.805074402,0.799488528
1.9625,-0.487475488,0.0706666688
1.965,0.653176611,-0.718448074
1.9675,0.615350234,-0.500533558
1.97,-0.247762524,1.0246083
1.9725,-0.0949888617,0.743135119
1.975,0.405494697,0.812511184
1.9775,0.729317012,-1.17491642
1.98,-0.286631827,-1.03373923
1.9825,-0.89095965,-1.15512522
1.985,-0.205754256,0.548578497
1.9875,0.592680253,1.24788173
1.99,1.34804245,0.560460809
1.9925,0.312406545,-1.08500111
1.995,-1.03876967,-0.448271468
1.9975,-1.24909922,-1.12280785
2,-0.286871338,1.1899661
2.0025,1.37082628,0.931012882
2.005,1.18873841,-0.166509811
2.0075,-0.16628572,0.36382136
2.01,-1.13632537,0.0544351174
2.0125,-0.597364155,0.754250303
2.015,0.547245761,-0.1933447
2.0175,0.737627382,-0.553855753
2.02,-0.18069777,-0.384426362
2.0225,-0.380185109,1.00185333
2.025,-0.612672354,1.2716272
2.0275,0.0990483218,0.188199692
2.03,0.625857224,-1.32320809
2.0325,-0.325671878,-1.25080038
2.035,-0.9192299,-0.545003747
2.0375,0.157479709,1.68182493
2.04,0.952884476,1.65705538
2.0425,0.365970385,0.247716285
2.045,-0.811725287,-0.818282689
2.0475,-1.07680372,-0.649128293
2.05,-0.248789764,0.646390706
2.0525,1.20098727,1.14496033
2.055,1.26353934,-0.526764107
2.0575,-0.0624621256,-0.389246926
2.06,-1.43412828,-0.365269161
2.0625,-1.37515759,0.342830504
2.065,0.562543734,0.484649889
2.0675,1.08498439,-0.718221742
2.07,0.585239479,-0.705511231
2.0725,-0.650855983,-0.014221188
2.075,-0.740898836,1.16535701
2.0775,-0.616522191,-0.0562232264
2.08,0.484497412,-0.570557681
2.0825,0.520121017,-0.877587617
2.085,0.47591514,0.449389358
2.0875,-0.13922294,1.07515011
2.09,0.218741946,1.53887318
2.0925,0.189121554,-0.340067217
2.095,0.36766949,-0.889286963
2.0975,-1.28960596,-1.10141812
2.1,-0.908870196,0.831741308
2.1025,0.928854155,1.39279678
2.105,1.20276755,0.657780186
2.1075,0.424777665,-0.582684618
2.11,-0.953340359,-0.275111796
2.1125,-1.30741746,-0.991106862
2.115,-0.224346947,1.23249262
2.1175,1.27946476,0.283097361
2.12,1.11603133,1.116778
2.1225,-0.508918168,-0.493205203
2.125,-1.78889795,0.27073463
2.1275,-0.684316567,0.086336733
2.13,0.89341101,0.26498801
2.1325,1.46174887,-2.04733546
2.135,0.539962556,-1.10673661
2.1375,-1.34866166,0.607354485
2.14,-0.662722678,0.857957127
2.1425,0.736278969,0.0699916361
2.145,0.767226371,-1.14641381
2.1475,0.105670316,-1.17133022
2.15,-0.137279803,0.0147020576
2.1525,-0.451060404,1.15989273
2.155,0.595846044,0.997282591
2.1575,0.264703827,-0.0420511992
2.16,0.0622841783,-2.06146062
2.1625,-0.523891279,-0.147770512
2.165,0.0565072099,0.461207378
2.1675,0.388432957,1.1954198
2.17,0.739114115,0.443716054
2.1725,-0.444259009,-1.00679246
2.175,-1.2711925,-0.725225326
2.1775,-0.428331812,0.582938368
2.18,0.529539133,1.21393149
2.1825,1.46661832,0.56960778
2.185,0.629173229,0.395858336
2.1875,-1.12974742,-0.437322795
2.19,-1.32383378,1.12334576
2.1925,0.112812337,0.0735047182
2.195,1.37071119,0.141008096
2.1975,1.30831324,-0.457371457
2.2,-0.719038664,0.195373003
2.2025,-1.41342002,0.253574812
2.205,-0.602523874,0.076782457
2.2075,1.01276949,-0.462661978
2.21,1.2664213,-1.38476351
2.2125,0.350120517,-0.544269401
2.215,-0.938038132,0.629520105
2.2175,-0.424408872,1.53506555
2.22,0.253798255,0.316144657
2.2225,0.485295537,-1.60177409
2.225,-0.232568334,-0.853375085
2.2275,-0.59862053,0.221686008
2.23,-0.106277738,1.44242594
2.2325,0.0521815649,1.3816756
2.235,0.498302264,-0.585291997
2.2375,-0.3166941,-1.33175272
2.24,-0.539381593,-1.27104091
2.2425,-0.253947149,0.43455947
2.245,0.769696225,0.887744605
2.2475,0.713498951,0.347611343
2.25,-0.594315332,-1.72015509
2.2525,-1.1344565,-0.329195702
2.255,-0.206890777,0.509800449
2.2575,0.77217544,0.611338178
2.26,1.16888813,0.51154578
2.2625,-0.170808386,-0.454374862
2.265,-1.40373662,0.370583478
2.2675,-0.79335585,0.115897229
2.27,0.581070658,0.285844921
2.2725,1.47671769,-0.374182282
2.275,0.43437667,-0.295724797
2.2775,-1.14235195,-0.0105404349
2.28,-1.75955109,0.294471643
2.2825,-0.165487972,0.487660433
2.285,1.03450186,-0.456784843
2.2875,0.994370427,-1.30526265
2.29,-0.635109508,-0.294954924
2.2925,-1.05540356,1.41167869
2.295,-0.412872009,0.804573874
2.2975,0.304377571,0.347935345
2.3,0.733120954,-1.86792311
2.3025,-0.113000039,-0.573443908
2.305,-1.29873959,0.137352864
2.3075,-0.511931595,1.65882909
2.31,0.399968133,-0.0521298237
2.3125,0.552126701,-1.21900689
2.315,0.0234082912,-1.86050615
2.3175,-0.502660949,-0.710304742
2.32,-0.0253379134,0.884160698
2.3225,0.139080491,1.06139853
2.325,0.6806265,-0.287256606
2.3275,-0.373711219,-1.07860414
2.33,-0.664388785,-0.668169422
2.3325,-0.331436577,0.535227532
2.335,0.836132953,0.558801333
2.3375,0.994554208,-0.115519699
2.34,-0.940722388,-1.14564961
2.3425,-1.11865137,-0.901890354
2.345,-0.437846082,0.600350298
2.3475,0.746722657,0.865726482
2.35,0.67366075,-0.10504819
2.3525,-0.755975766,0.0605010844
2.355,-1.23191088,0.116221747
2.3575,-0.696952168,0.338721043
2.36,0.916042183,0.651413174
2.3625,1.26393453,-0.375578799
2.365,-0.0681088065,-0.651118982
2.3675,-1.45546885,-0.463009988
2.37,-1.3175544,0.582498168
2.3725,0.693311774,1.16003671
2.375,1.31772654,-0.551081635
2.3775,0.965704341,-1.00686496
2.38,-0.954029219,-0.322396122
2.3825,-1.63754934,0.725555561
2.385,-0.174312788,0.658267683
2.3875,1.6492158,-0.765735657
2.39,1.05535113,-1.34564022
2.3925,-0.193011906,-0.515028936
2.395,-1.14008035,1.07211264
2.3975,-0.491125739,1.5002324
2.4,1.12830928,-0.212542064
2.4025,0.73126186,-1.19229378
2.405,0.290228782,-1.09149725
2.4075,-0.565309279,0.695508174
2.41,-0.6590208,0.938343118
2.4125,0.596222353,0.636290068
2.415,1.02808096,-1.24763857
2.4175,0.0741342523,-1.83371104
2.42,-0.540582763,-0.423538539
2.4225,-0.537538903,1.995556
2.425,0.287701299,1.39100878
2.4275,0.366654766,-0.0436145004
2.43,-0.0131264852,-0.433212688
2.4325,-0.274954924,-0.899721437
2.435,-0.124717446,0.950109898
2.4375,0.651251863,1.30216547
2.44,0.376356631,0.289734011
2.4425,-0.0412366522,-1.16905708
2.445,-0.36834251,-0.692627244
2.4475,-0.14026867,0.131533637
2.45,0.787020659,0.976172862
2.4525,0.519216205,0.20531778
2.455,-0.595276548,-0.820164499
2.4575,-1.13970209,-0.213488828
2.46,-0.192795488,0.707638804
2.4625,0.971142858,1.07940558
2.465,1.03315471,-0.0141411261
2.4675,-0.179574939,-0.0303419864
2.47,-1.54798897,0.00926937752
2.4725,-0.197581538,0.81940299
2.475,0.874940019,0.629810825
2.4775,1.44726209,0.0362535049
2.48,0.253524964,-0.346120229
2.4825,-1.35498402,0.668217935
2.485,-1.05671644,1.47379282
2.4875,1.04569843,0.723809398
2.49,0.979291626,-0.713929318
2.4925,0.535572887,-0.488019782
2.495,-1.34986545,0.161114554
2.4975,-1.54678878,0.586881259
"""]
if __name__ == "__main__":
    main()
