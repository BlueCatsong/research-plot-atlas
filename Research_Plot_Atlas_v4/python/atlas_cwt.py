"""连续小波时频图  /  Morlet scalogram   ·   cwt
瞬态时频特征
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_cwt.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   wash   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   balance   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   coral   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
参考入口  https://docs.scipy.org/doc/scipy/reference/signal.html  ·  https://www.mathworks.com/help/matlab/creating_plots/types-of-matlab-plots.html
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
        "palette": "wash",
        "rows": 1000,
        "cols": 3,
        "seed": 1056685216,
    },
    {
        "name": "中频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "balance",
        "rows": 1000,
        "cols": 3,
        "seed": 670231834,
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
        "seed": 1358290316,
    },
]
KEY = "cwt"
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
0,0.183693645,-0.7575788
0.0025,0.529184668,-0.700892558
0.005,1.0620933,-0.677911586
0.0075,1.18307092,-0.433355311
0.01,1.30697699,-0.420811426
0.0125,1.40687878,-1.12393425
0.015,1.09880258,-0.807321692
0.0175,0.731852731,0.234973762
0.02,0.369683246,0.389942147
0.0225,0.0432216749,1.12225346
0.025,-0.341231517,0.727574443
0.0275,-0.480442916,1.29874704
0.03,-0.497181487,1.50934345
0.0325,-0.488667256,1.58334243
0.035,-0.441737407,0.440785957
0.0375,0.0294590848,0.306311823
0.04,0.182353301,0.371067096
0.0425,0.573184274,-0.372342329
0.045,0.603272285,-0.181491623
0.0475,0.473715167,-0.454799536
0.05,0.439945768,-0.452056244
0.0525,0.281696732,-0.440494457
0.055,-0.1339287,-0.374847844
0.0575,-0.458134708,0.292325053
0.06,-0.768968838,0.674502675
0.0625,-1.27157942,1.10057035
0.065,-1.39379436,0.777017354
0.0675,-1.41202863,0.412138168
0.07,-1.25907713,0.146980957
0.0725,-0.768991807,0.0493877335
0.075,-0.313863211,0.106763851
0.0775,0.0413622905,-0.609562183
0.08,0.713146795,-1.60585439
0.0825,1.06553679,-1.72369333
0.085,1.34657792,-1.10339463
0.0875,1.1832028,-0.938284547
0.09,1.3055022,-0.643182025
0.0925,1.1799021,-0.306254193
0.095,0.775235098,-0.119987279
0.0975,0.355776573,0.408840746
0.1,-0.112775933,1.51442031
0.1025,-0.442483171,1.42176159
0.105,-0.77198376,1.34007702
0.1075,-0.607506583,1.31862747
0.11,-0.604965168,1.00928897
0.1125,-0.324462532,0.69788368
0.115,-0.137928698,0.273840804
0.1175,0.105891427,-0.287977311
0.12,0.426453404,-0.192236299
0.1225,0.429173858,-0.997853465
0.125,0.507415683,-0.433240857
0.1275,0.455474925,-0.475335601
0.13,0.0694123514,-0.552435077
0.1325,-0.174513064,0.248041126
0.135,-0.474348346,-0.0202016963
0.1375,-0.805957972,-0.144663972
0.14,-0.895124736,0.226216977
0.1425,-1.14836932,0.225176768
0.145,-1.05648045,-0.158725261
0.1475,-0.687049691,-0.0144203274
0.15,-0.371187385,-0.353943482
0.1525,0.120208178,-0.295557629
0.155,0.525288445,-0.899163027
0.1575,0.969543058,-0.664268566
0.16,1.36517811,-1.38050507
0.1625,1.5945671,-1.2114708
0.165,1.5638205,-0.454321441
0.1675,1.2513792,-0.30303065
0.17,0.925112289,-0.216869621
0.1725,0.325054543,0.652728136
0.175,-0.292106252,1.43011276
0.1775,-0.692771325,1.17726727
0.18,-1.03456913,1.60260082
0.1825,-1.15983103,1.69227485
0.185,-1.36717812,1.97892341
0.1875,-1.26381261,1.42302579
0.19,-0.726624627,0.700211463
0.1925,-0.478045518,-0.109319618
0.195,-0.0410878791,-0.661293994
0.1975,0.307282971,-0.569417752
0.2,0.763840507,-1.80961249
0.2025,0.730418927,-1.22313022
0.205,0.71935306,-1.40734736
0.2075,0.498264411,-1.03508096
0.21,0.40828197,-0.812593276
0.2125,0.107016983,-0.413935975
0.215,-0.138397747,0.138385147
0.2175,-0.355394225,0.746796036
0.22,-0.430461528,0.619997005
0.2225,-0.348333309,0.686656058
0.225,-0.389810499,0.681972259
0.2275,-0.0893229928,0.410579767
0.23,0.214422758,-0.287826502
0.2325,0.553491612,0.163666559
0.235,0.767920292,-0.204546421
0.2375,0.66350543,-0.512695713
0.24,0.682748636,-0.357347391
0.2425,0.517019097,-0.906418395
0.245,0.175314069,-0.0353456829
0.2475,-0.0447715964,0.278004746
0.25,-0.44869774,0.284772792
0.2525,-0.946409468,0.939254644
0.255,-1.27479031,0.264440891
0.2575,-1.41403008,1.14566978
0.26,-1.22096643,0.397074472
0.2625,-0.951628997,0.136673015
0.265,-0.624131638,-0.217029554
0.2675,-0.0158681491,-0.45671953
0.27,0.513632129,-0.261639155
0.2725,1.04358689,-1.0336546
0.275,1.106658,-1.64616143
0.2775,1.7803298,-1.34408666
0.28,1.35383475,-1.34979084
0.2825,1.37051728,-0.972074901
0.285,0.886686424,-0.25144376
0.2875,0.225542678,0.21543412
0.29,-0.0587186251,0.815009036
0.2925,-0.680729381,1.22858059
0.295,-1.12850775,2.15255786
0.2975,-1.51239187,0.212378301
0.3,-1.42501592,1.08374183
0.3025,-1.29469658,1.25344135
0.305,-0.949887368,0.320457958
0.3075,-0.748908665,-0.139456122
0.31,-0.0589152111,-0.866784624
0.3125,0.409792895,-1.05134085
0.315,0.679959896,-0.978751591
0.3175,1.07334393,-1.55303071
0.32,1.02976914,-1.41114224
0.3225,0.990946792,-0.580046175
0.325,0.686234429,-0.879339841
0.3275,0.417056578,-0.643204166
0.33,0.175351873,0.325028967
0.3325,-0.240571988,0.916538027
0.335,-0.522692155,1.04640702
0.3375,-0.766676224,1.1553476
0.34,-0.633666548,1.36555443
0.3425,-0.498051934,1.22270131
0.345,-0.535914842,0.804207043
0.3475,-0.252154308,-0.0539684733
0.35,-0.0526586453,0.231580867
0.3525,0.306907378,-0.298725143
0.355,0.532660766,-1.16789779
0.3575,0.311442295,-0.180385986
0.36,0.311356406,-1.12505047
0.3625,0.265112206,-0.695186941
0.365,-0.271422327,-0.415910087
0.3675,-0.284187797,-0.151228595
0.37,-0.392052275,-0.240817643
0.3725,-0.532265627,-0.0582168473
0.375,-0.5869898,0.57870625
0.3775,-0.487893049,0.472698573
0.38,-0.083750897,0.218762625
0.3825,-0.0452944002,0.189437489
0.385,0.473350547,-0.364380479
0.3875,0.545237995,-0.644765272
0.39,0.791687025,-0.388917837
0.3925,0.597546838,-0.351706907
0.395,0.593249809,-0.604041506
0.3975,0.301570503,-0.330835952
0.4,-0.0549176254,-0.10209355
0.4025,-0.286936995,0.10900053
0.405,-0.676707345,1.05532417
0.4075,-1.14059333,0.758081186
0.41,-1.01787276,0.331598543
0.4125,-1.02916005,0.250614708
0.415,-0.824467223,0.812065058
0.4175,-0.294042008,-0.0405048246
0.42,0.025663234,-0.313541921
0.4225,0.477956601,-0.393425761
0.425,0.884861625,-1.56415723
0.4275,1.029333,-0.526151199
0.43,1.27384187,-0.95312354
0.4325,1.13652721,-1.13798703
0.435,0.909269015,0.21963303
0.4375,0.624223093,0.200394722
0.44,0.0700548933,0.415170925
0.4425,-0.557125707,0.127185323
0.445,-0.801633826,1.09994671
0.4475,-1.21856319,1.29604607
0.45,-1.35706776,1.29240584
0.4525,-1.46347466,1.81729743
0.455,-1.07965705,0.525293668
0.4575,-0.564449091,-0.403899436
0.46,-0.13569202,0.0646651512
0.4625,0.471185947,-1.20487658
0.465,0.842302959,-1.59408745
0.4675,1.35186916,-1.906794
0.47,1.5443518,-1.38875849
0.4725,1.2883077,-0.900251903
0.475,1.04275719,-0.214462723
0.4775,0.718131524,-0.370087132
0.48,0.0443489263,0.33047471
0.4825,-0.49550415,1.26640909
0.485,-1.2072063,1.52358537
0.4875,-1.28275261,1.66529501
0.49,-1.62896675,1.43691848
0.4925,-1.54536393,0.815397822
0.495,-1.1790918,0.502203784
0.4975,-0.584334154,0.120202149
0.5,-0.00918948556,-0.253103757
0.5025,0.400634444,-1.38911167
0.505,0.98496139,-1.66465449
0.5075,1.5673492,-1.62337503
0.51,1.71882335,-1.32511127
0.5125,1.34248425,-0.969244338
0.515,1.13274672,-0.56764927
0.5175,0.475255478,-0.128814097
0.52,-0.0789979101,0.665701419
0.5225,-0.58743159,1.40886373
0.525,-1.3066829,1.26724851
0.5275,-1.34969162,1.91824716
0.53,-1.65087149,0.988057692
0.5325,-1.45186358,1.60999361
0.535,-0.953044806,1.05407507
0.5375,-0.386109136,-0.120156018
0.54,0.111961117,-1.13734836
0.5425,0.822788763,-1.12829938
0.545,1.19102308,-1.78040741
0.5475,1.45237023,-1.52846698
0.55,1.6233297,-1.48589758
0.5525,1.32631335,-1.27395183
0.555,0.791954133,-1.23909557
0.5575,0.278598519,-0.292086563
0.56,-0.278373159,0.356642974
0.5625,-0.902927588,1.05827505
0.565,-1.16590305,1.36386381
0.5675,-1.37659217,1.25486782
0.57,-1.41545532,1.89926115
0.5725,-1.26438977,1.18019087
0.575,-0.673725917,-0.16706508
0.5775,-0.216728371,-0.0605083807
0.58,0.478105375,-0.453177528
0.5825,0.863288066,-1.83215614
0.585,1.38732039,-1.77214895
0.5875,1.62211684,-1.35656765
0.59,1.36469658,-1.16577457
0.5925,1.05591279,-0.541631274
0.595,0.472831069,-0.573183646
0.5975,0.0215508977,0.164599846
0.6,-0.744809362,0.969219411
0.6025,-1.33395241,1.44673847
0.605,-1.37625126,1.74962317
0.6075,-1.53382189,1.68705635
0.61,-1.18544165,0.747727163
0.6125,-0.795215141,0.328139899
0.615,-0.358417321,1.01239949
0.6175,0.136483289,-0.876657145
0.62,0.761111414,-1.48203952
0.6225,1.34974113,-1.47464533
0.625,1.64719725,-1.19413942
0.6275,1.56596412,-1.22895098
0.63,1.05081153,-0.970710828
0.6325,0.498905394,-1.32367596
0.635,0.0966497635,0.182715295
0.6375,-0.5933748,0.795195092
0.64,-0.977761732,1.0292277
0.6425,-1.53052028,1.91357188
0.645,-1.60563285,0.835952678
0.6475,-1.41168315,0.916853498
0.65,-0.969273497,0.564485638
0.6525,-0.399156977,0.288397054
0.655,0.37538917,-0.373483497
0.6575,0.733543107,-0.939386805
0.66,1.23261404,-1.84836258
0.6625,1.26045694,-1.21291764
0.665,1.57015025,-1.91256262
0.6675,1.1831102,-0.663061401
0.67,0.64164392,-0.603616909
0.6725,0.223617395,0.387943191
0.675,-0.538866266,0.637744357
0.6775,-0.964268166,0.806091311
0.68,-1.49196239,0.875985391
0.6825,-1.62811325,1.67812121
0.685,-1.38641379,1.21747021
0.6875,-1.08279409,0.90311523
0.69,-0.414142744,0.450011615
0.6925,0.290266366,-0.654584347
0.695,0.880825754,-0.812802724
0.6975,1.21488029,-1.05163167
0.7,1.45415775,-1.26378731
0.7025,1.56531788,-2.04078916
0.705,0.94743201,-0.775914561
0.7075,0.660720909,-0.849564057
0.71,0.0542525449,-0.134280603
0.7125,-0.517809885,0.535569593
0.715,-1.18380531,1.42243224
0.7175,-1.22403659,1.10217978
0.72,-1.49068926,1.93707858
0.7225,-1.16365451,1.00643926
0.725,-0.70059781,0.649775853
0.7275,-0.157467801,0.212107166
0.73,0.284101618,-0.470312951
0.7325,0.840761893,-0.992308436
0.735,1.16026014,-1.92041638
0.7375,1.16645393,-1.1328072
0.74,1.17716449,-0.956861964
0.7425,0.874896379,-0.643339736
0.745,0.587135177,-0.771921073
0.7475,-0.0803270177,0.524673877
0.75,-0.656344824,1.12482403
0.7525,-0.757286758,1.34146125
0.755,-1.04473398,0.606013605
0.7575,-1.25723057,1.392904
0.76,-0.857889854,0.924780983
0.7625,-0.449364256,0.513438475
0.765,0.063260226,-0.409741013
0.7675,0.271367506,-0.540025061
0.77,0.436048158,-0.683997178
0.7725,0.770717382,-1.68643874
0.775,0.844549963,-1.03649837
0.7775,0.68820192,-0.754652165
0.78,0.515348764,-0.4006403
0.7825,0.360607645,-0.157364992
0.785,0.0190432412,0.732265214
0.7875,-0.0570068111,0.977939504
0.79,-0.356334913,1.26926974
0.7925,-0.461837622,1.56005081
0.795,-0.376958965,0.614964232
0.7975,-0.603654802,0.499842977
0.8,-0.521757603,1.06705841
0.8025,-0.331723058,-0.321328668
0.805,-0.0503113784,0.0925898821
0.8075,-0.0948301844,-0.690707068
0.81,0.0714641618,-0.238053609
0.8125,0.236532335,-0.369519893
0.815,0.342122806,-1.04733852
0.8175,0.533542795,-0.24753996
0.82,0.511237785,0.0219856995
0.8225,0.628597173,0.457026046
0.825,0.31193858,-0.293478012
0.8275,0.444210261,-0.00496632065
0.83,0.30869181,-0.325614969
0.8325,-0.238639947,-0.0788526504
0.835,-0.661660887,0.357403476
0.8375,-0.937579436,0.727169956
0.84,-1.03977201,0.817869663
0.8425,-1.15574259,0.94113587
0.845,-0.918301269,0.351186703
0.8475,-0.31059897,-0.173140697
0.85,0.260068041,0.246132876
0.8525,0.791632807,-0.933774376
0.855,1.30062445,-0.871836081
0.8575,1.4240127,-1.36440553
0.86,1.25462134,-1.12521608
0.8625,0.893106346,-1.32949406
0.865,0.576710242,-0.141542397
0.8675,-0.0628202781,0.280525676
0.87,-0.833756906,0.936053513
0.8725,-1.11352201,0.971233664
0.875,-1.45939121,1.57642572
0.8775,-1.52182146,0.929931095
0.88,-1.20855438,0.636847711
0.8825,-0.6426637,-0.38067488
0.885,0.156502451,-0.287520846
0.8875,0.860743819,-0.383244763
0.89,1.2742347,-2.01398906
0.8925,1.50525293,-1.37677952
0.895,1.29189106,-1.5040658
0.8975,1.10381983,-0.851511308
0.9,0.537279143,-0.856894537
0.9025,-0.141417573,-0.0795300668
0.905,-0.575082698,0.96089915
0.9075,-1.14705753,1.61908382
0.91,-1.34353342,1.95323599
0.9125,-1.11901873,1.59133666
0.915,-0.894768168,0.960133587
0.9175,-0.388801793,0.711437088
0.92,0.120866028,-0.202268771
0.9225,0.469940981,-0.575343441
0.925,0.629761285,-1.46295675
0.9275,0.85449311,-1.70196777
0.93,0.692204176,-1.64393015
0.9325,0.547222578,-1.04333389
0.935,0.277893799,-0.726879274
0.9375,0.137027873,-0.288116168
0.94,0.035405722,0.150526785
0.9425,-0.0480032308,0.379345272
0.945,-0.281876055,1.01986238
0.9475,-0.413110061,0.717368784
0.95,-0.407899011,0.214338768
0.9525,-0.42612155,0.125785323
0.955,-0.427166848,0.27568351
0.9575,-0.615333253,-0.151548748
0.96,-0.612979402,-0.31113035
0.9625,-0.130896193,0.234626196
0.965,0.0131796177,-0.268002734
0.9675,0.486743805,-0.837881693
0.97,0.639213642,-0.5210055
0.9725,1.11439457,-0.767798642
0.975,1.22082725,-0.792034679
0.9775,0.875499026,-0.65842705
0.98,0.793471919,-0.270957893
0.9825,0.0615604462,-0.127893109
0.985,-0.456923447,0.744114134
0.9875,-1.18504821,0.637416273
0.99,-1.46364302,0.829257746
0.9925,-1.43207105,0.471705768
0.995,-1.21891066,0.581387471
0.9975,-0.829285698,0.935470267
1,0.206536173,-0.346223518
1.0025,0.646128644,-0.430251288
1.005,1.10315505,-1.3611762
1.0075,1.49722359,-1.05903064
1.01,1.5089432,-1.46815921
1.0125,1.08940226,-1.04042558
1.015,0.407813321,-1.14170102
1.0175,-0.153012371,0.0791240914
1.02,-0.687638176,0.167766299
1.0225,-1.06422046,0.90040577
1.025,-0.939528478,1.77802461
1.0275,-1.0224809,1.64353595
1.03,-0.734267539,1.36842076
1.0325,-0.357641396,-0.112776617
1.035,-0.0174605945,-0.329753908
1.0375,0.120739665,-0.39518775
1.04,0.475708332,-1.20376381
1.0425,0.524725411,-0.247950894
1.045,0.545197629,-1.1771431
1.0475,0.365594438,-0.818092445
1.05,0.520443002,-0.00507583435
1.0525,0.549269343,0.281152599
1.055,0.370170944,0.198387229
1.0575,0.416132871,0.816128729
1.06,0.0772807498,1.01563509
1.0625,-0.129536741,0.368962732
1.065,-0.534765507,0.458341589
1.0675,-1.09303,0.612593744
1.07,-1.240089,0.677640063
1.0725,-1.08562278,0.691901724
1.075,-0.906133608,0.783875477
1.0775,-0.339780866,-0.518686062
1.08,0.264596357,-0.366505924
1.0825,0.923985469,-0.540369614
1.085,1.31839909,-0.893011543
1.0875,1.64664863,-0.992503304
1.09,1.3379891,-0.974394138
1.0925,0.7267278,-0.995029926
1.095,0.0829475824,0.0808582324
1.0975,-0.441463901,0.113239959
1.1,-1.19959497,0.91225809
1.1025,-1.56993806,1.47574487
1.105,-1.38194094,1.48325198
1.1075,-0.904083397,1.60058526
1.11,-0.34290423,0.703040271
1.1125,0.0923191596,0.224070158
1.115,0.348585277,-0.364168729
1.1175,0.61880708,-0.811400911
1.12,0.588403989,-1.53279345
1.1225,0.512253985,-1.08175052
1.125,0.47919268,-1.48672385
1.1275,0.455248221,-0.397940316
1.13,0.333052316,-0.309461891
1.1325,0.330356217,0.488795793
1.135,0.284471604,0.643152449
1.1375,-0.0565521218,0.534778146
1.14,-0.138788484,0.57706782
1.1425,-0.438391636,0.861097669
1.145,-0.917595637,0.454200583
1.1475,-1.22473392,0.093802517
1.15,-1.23162615,0.0823184812
1.1525,-0.800045857,0.155382375
1.155,-0.0322627743,-0.121250536
1.1575,0.529025441,-0.263272057
1.16,1.10633994,-0.185101848
1.1625,1.34580267,-1.06773652
1.165,1.48008795,-1.2910821
1.1675,1.16232663,-1.08308121
1.17,0.682977383,-0.516314181
1.1725,-0.094434542,0.152609654
1.175,-0.757359366,0.411587995
1.1775,-1.29149879,1.05312456
1.18,-1.15337576,1.88991024
1.1825,-1.06415587,1.61236997
1.185,-0.681510765,1.50771247
1.1875,-0.185433373,0.42895558
1.19,0.167298594,0.689381471
1.1925,0.451435882,-0.712095773
1.195,0.356635203,-0.980253467
1.1975,0.490656329,-1.09283625
1.2,0.512505805,-1.16797565
1.2025,0.400628379,-0.931640638
1.205,0.581129683,-0.564122189
1.2075,0.390677841,-0.00950214101
1.21,0.535562706,0.0788222908
1.2125,0.323891732,-0.372378627
1.215,-0.00501950083,0.451653972
1.2175,-0.431017345,0.181719546
1.22,-1.03735882,0.580926367
1.2225,-1.3894418,1.39278639
1.225,-1.26020435,0.332897629
1.2275,-1.03424625,0.978300979
1.23,-0.376921898,0.284250897
1.2325,0.351801298,0.0556082902
1.235,1.07464086,-0.653923991
1.2375,1.57199756,-1.3238778
1.24,1.49906992,-1.42846045
1.2425,1.12498503,-1.45392403
1.245,0.584905681,-0.839895707
1.2475,0.177607184,-0.216317578
1.25,-0.43879043,0.0198925967
1.2525,-0.74384624,1.16822318
1.255,-0.876677032,1.91816444
1.2575,-0.680351019,1.47160072
1.26,-0.505558824,1.30891404
1.2625,-0.511551344,0.0629817449
1.265,-0.330719235,0.0656640988
1.2675,-0.310540297,-0.0667280607
1.27,-0.153243514,-0.593110618
1.2725,-0.122197564,-1.1137103
1.275,0.300349712,-0.449868476
1.2775,0.615610411,-0.316144447
1.28,1.08597796,-0.67625024
1.2825,1.31735403,0.18636558
1.285,1.14678519,-0.245415388
1.2875,0.722923224,0.248912486
1.29,-0.113738108,-0.983244242
1.2925,-0.82385247,0.195001284
1.295,-1.3034629,0.156888691
1.2975,-1.35576795,1.02267883
1.3,-1.23785341,1.26181245
1.3025,-0.805623901,1.22794211
1.305,0.0365226843,1.02971536
1.3075,0.618003059,-0.367137619
1.31,1.01801826,-0.920661197
1.3125,0.957413472,-1.57038408
1.315,0.78931438,-1.70105206
1.3175,0.598407684,-1.01145417
1.32,0.31832786,-0.360463081
1.3225,0.199973655,-0.345211414
1.325,0.348436596,0.182921847
1.3275,0.139883311,0.914693095
1.33,0.061516899,1.04558068
1.3325,-0.157608019,0.998291059
1.335,-0.60357418,0.584647011
1.3375,-1.08061515,-0.0359000403
1.34,-1.31091311,0.545021926
1.3425,-1.15278585,0.494146285
1.345,-0.582686419,0.485157371
1.3475,0.186290103,0.430413276
1.35,0.896930303,-0.124357099
1.3525,1.55606291,-0.156605371
1.355,1.58076488,-1.52165947
1.3575,1.24879945,-1.27148829
1.36,0.719950569,-1.255793
1.3625,-0.0484537857,-0.60176683
1.365,-0.558943457,0.155401369
1.3675,-0.80545374,1.18892258
1.37,-0.810263528,1.75074301
1.3725,-0.630704434,1.08797808
1.375,-0.587124118,1.39080436
1.3775,-0.388878566,0.974285718
1.38,-0.374090369,0.0695896519
1.3825,-0.304771694,-0.329401237
1.385,-0.319914431,-1.06359166
1.3875,-0.0316603621,-0.50647573
1.39,0.372907432,-0.521377886
1.3925,0.800478512,-0.679666873
1.395,1.42869497,-0.805160489
1.3975,1.32465445,-0.0054262897
1.4,1.09350845,-0.0647789061
1.4025,0.591475573,-0.131618786
1.405,-0.484600718,-0.212548327
1.4075,-0.95524695,0.197044057
1.41,-1.49630786,0.949618473
1.4125,-1.20955195,1.47820435
1.415,-0.891798551,1.28441324
1.4175,-0.4236661,0.974450709
1.42,0.0859891451,0.655329405
1.4225,0.271891973,0.00294101143
1.425,0.370699786,-1.25677629
1.4275,0.299016689,-1.7309787
1.43,0.297663284,-0.714695535
1.4325,0.51040216,-0.667912459
1.435,0.697823477,-0.554597968
1.4375,0.913044188,0.363750448
1.44,0.914523042,0.28428017
1.4425,0.338011943,0.781124968
1.445,-0.0166974629,0.181698873
1.4475,-0.921302527,0.920908039
1.45,-1.50283042,0.643337036
1.4525,-1.54049383,1.16845531
1.455,-1.29001619,0.729248593
1.4575,-0.750442455,0.843727202
1.46,0.16797514,0.654561397
1.4625,0.673729989,-0.290203641
1.465,1.02865729,-0.67659403
1.4675,1.00769326,-1.18767785
1.47,0.709583992,-2.03048415
1.4725,0.443302032,-1.52262157
1.475,0.140735677,-0.837546884
1.4775,0.163588383,-0.0407833948
1.48,0.365852254,0.670750979
1.4825,0.238199735,0.43424683
1.485,0.034743177,1.19811861
1.4875,-0.55177197,0.895611961
1.49,-0.91866129,0.359618454
1.4925,-1.24056299,0.396454865
1.495,-1.27172321,0.388346247
1.4975,-0.822517349,0.998362121
1.5,0.0980944692,0.538864576
1.5025,0.811564981,0.202202486
1.505,1.05788027,-0.643511772
1.5075,1.33542461,-1.33922222
1.51,1.17736972,-1.42584834
1.5125,0.528954478,-1.33366418
1.515,0.211054862,-0.732812065
1.5175,-0.172473998,-0.0536727584
1.52,-0.242456535,0.506050539
1.5225,-0.218006046,0.835786161
1.525,-0.36085314,1.06100165
1.5275,-0.459096598,0.84720519
1.53,-0.923775345,1.23045204
1.5325,-1.14817334,-0.0372800509
1.535,-0.918136571,-0.0488672698
1.5375,-0.516221796,-0.21893362
1.54,-0.124098751,0.146699589
1.5425,0.780006643,0.256693718
1.545,1.30184671,-0.340134442
1.5475,1.43605845,-0.392693741
1.55,1.20274846,-0.853524805
1.5525,0.610198388,-0.383539031
1.555,0.000999395397,-0.294724728
1.5575,-0.354962541,0.147846058
1.56,-0.586357028,0.417412782
1.5625,-0.587461212,1.53811096
1.565,-0.290863239,1.76376729
1.5675,-0.678013661,1.43846806
1.57,-0.678644341,0.577367273
1.5725,-0.756099162,-0.40774336
1.575,-0.888659418,0.199889615
1.5775,-0.316422236,-0.403339934
1.58,0.233520978,-1.01644992
1.5825,1.03174176,0.123416096
1.585,1.51357114,-0.979815859
1.5875,1.34852168,-0.788983416
1.59,1.13944344,-0.998952798
1.5925,0.358741997,-0.716429192
1.595,-0.140763002,-0.542970884
1.5975,-0.821122202,0.0607581028
1.6,-0.697179446,1.54536094
1.6025,-0.691593844,1.5345722
1.605,-0.386115967,1.35125686
1.6075,-0.407395512,0.502145399
1.61,-0.543690595,0.0507242189
1.6125,-0.521107933,-0.450286473
1.615,-0.717859649,-1.02867733
1.6175,-0.10621343,-0.345932062
1.62,0.560797754,-0.84410754
1.6225,1.25270892,-0.523689061
1.625,1.50876238,-0.548483889
1.6275,1.40582003,-0.925437204
1.63,0.828746458,-0.575376886
1.6325,0.190268309,-0.608093677
1.635,-0.654136676,0.120206963
1.6375,-0.818881418,0.745443995
1.64,-0.771569432,1.54283406
1.6425,-0.681568457,1.3269521
1.645,-0.447390928,0.771736961
1.6475,-0.521335141,0.745299601
1.65,-0.663332556,-0.0034703349
1.6525,-0.544278062,-0.721549002
1.655,-0.356623097,-0.725998138
1.6575,0.164884792,-0.559372689
1.66,0.78376869,-0.579068177
1.6625,1.24891022,-0.471897611
1.665,1.28962477,-1.16950612
1.6675,1.21409358,-0.189112912
1.67,0.574356261,-0.35044136
1.6725,-0.320615967,-0.159907357
1.675,-0.809778514,0.0388402409
1.6775,-1.08240286,0.400302863
1.68,-0.735755682,1.09451345
1.6825,-0.508209037,1.20777593
1.685,-0.492233945,1.25726015
1.6875,-0.392467282,1.02858938
1.69,-0.420897159,-0.718087865
1.6925,-0.367918954,-1.07412534
1.695,-0.114093785,-1.2137783
1.6975,0.520010397,-1.00449451
1.7,1.30808371,-0.448051115
1.7025,1.54036667,-0.169619064
1.705,1.30650812,-0.110455927
1.7075,0.634337477,-0.604953577
1.71,-0.0825111667,-0.300252371
1.7125,-0.77656244,-0.203762864
1.715,-0.933270822,0.0251609213
1.7175,-0.887599997,1.34026567
1.72,-0.492689394,1.32000985
1.7225,-0.474101735,1.90576746
1.725,-0.506510161,0.767153086
1.7275,-0.700088359,0.0287075509
1.73,-0.605305166,-0.587681724
1.7325,-0.193053989,-1.29013011
1.735,0.424105716,-0.9166343
1.7375,1.09137184,-0.646813619
1.74,1.47569444,-0.585988006
1.7425,1.43267732,-0.471744362
1.745,0.827560023,-0.423474926
1.7475,0.0287249451,-0.394243393
1.75,-0.626538786,-0.280708305
1.7525,-0.887146932,0.358924439
1.755,-0.622581041,1.18131112
1.7575,-0.468291177,1.53894858
1.76,-0.490753464,1.61610422
1.7625,-0.456633299,0.82797954
1.765,-0.73593229,-0.0714478694
1.7675,-0.947402681,-0.826151237
1.77,-0.527032157,-1.00138413
1.7725,0.521674544,-0.453796307
1.775,1.11693092,-0.0863005271
1.7775,1.47775217,-0.888159356
1.78,1.32835352,-0.187638114
1.7825,0.680252564,-0.320336092
1.785,0.173646535,-0.579457694
1.7875,-0.477280075,-0.953568624
1.79,-0.481518358,0.927924806
1.7925,-0.5319282,1.60498124
1.795,-0.345800924,1.65524182
1.7975,-0.41011717,1.13743543
1.8,-0.822225747,0.575139435
1.8025,-1.04207391,0.114802109
1.805,-0.925752718,-0.623438836
1.8075,-0.515462553,-0.159279395
1.81,0.478523986,-0.597127935
1.8125,1.21887686,-0.306882336
1.815,1.49841872,-0.137081054
1.8175,1.23199613,-0.566772491
1.82,0.589027684,-0.726091504
1.8225,0.00500876007,-1.19258385
1.825,-0.110024293,-0.781215347
1.8275,-0.0887654478,0.371485677
1.83,0.066761915,1.26150517
1.8325,-0.299082636,1.34260399
1.835,-0.727601681,0.677824668
1.8375,-1.27482442,0.695756662
1.84,-1.46045717,0.327743501
1.8425,-1.12499588,0.781439929
1.845,-0.214724492,-0.081177302
1.8475,0.694105672,0.219526369
1.85,1.2210915,-0.592804686
1.8525,1.15152018,-0.971035829
1.855,0.776539077,-1.52532948
1.8575,0.580551845,-1.50754638
1.86,0.314566689,-1.0280774
1.8625,0.440812917,-0.321146352
1.865,0.425264155,0.957262423
1.8675,0.233948547,0.990212753
1.87,-0.280679962,1.37407422
1.8725,-1.07824465,0.551023762
1.875,-1.61090666,0.87467968
1.8775,-1.44840717,0.78326214
1.88,-0.70346634,0.216448942
1.8825,-0.0604025941,0.638486984
1.885,0.648282296,-0.0835219623
1.8875,0.867403563,-0.233875364
1.89,0.703177208,-1.16630667
1.8925,0.222160985,-1.2176206
1.895,0.477066658,-1.72121404
1.8975,0.661855323,-0.412006679
1.9,0.996215736,-0.194633518
1.9025,0.687801102,0.448457742
1.905,0.0703482879,1.138771
1.9075,-0.644318738,1.30140323
1.91,-1.23407998,0.482282772
1.9125,-1.51928865,0.249679619
1.915,-1.02288478,1.20915273
1.9175,-0.378474613,1.15520273
1.92,-0.0553810952,0.626433288
1.9225,0.167868544,-0.0494781227
1.925,0.0666695689,-0.186280762
1.9275,0.0894628162,-1.11838698
1.93,0.51291448,-1.55916163
1.9325,0.896575371,-0.758931501
1.935,1.36302807,-0.300995141
1.9375,1.25424258,-0.216006366
1.94,0.727797311,0.173580807
1.9425,-0.306603856,0.0219623108
1.945,-0.945369306,-0.0371384047
1.9475,-1.03619838,0.240805724
1.95,-1.00073821,1.03897953
1.9525,-0.735401097,1.53817729
1.955,-0.25443746,0.641966445
1.9575,-0.704557446,0.617913205
1.96,-0.774215945,-0.255097627
1.9625,-0.227278043,-0.780025802
1.965,0.230658474,-0.871006634
1.9675,0.966415519,-1.22638946
1.97,1.51731077,-0.429874581
1.9725,1.3401833,0.264297033
1.975,0.641458845,-0.580650128
1.9775,-0.0081138258,-0.837968791
1.98,-0.408085622,-0.303818153
1.9825,-0.443866999,0.139074235
1.985,-0.178446272,1.09461468
1.9875,-0.57352898,1.03530287
1.99,-0.738783313,1.22179281
1.9925,-1.15588005,0.40310793
1.995,-1.27520383,-0.025834827
1.9975,-0.881525731,-0.713448237
2,0.144354443,-0.579570609
2.0025,0.862556181,0.181894162
2.005,1.2924256,-0.158313894
2.0075,1.15597542,-1.05773302
2.01,0.901444702,-1.34466404
2.0125,0.35369307,-0.987717881
2.015,0.372768368,-0.948698919
2.0175,0.502546078,0.2165755
2.02,0.508025315,0.451516088
2.0225,-0.044663736,1.36851132
2.025,-0.747796232,1.11005572
2.0275,-1.41535085,0.861728818
2.03,-1.54275363,0.127581462
2.0325,-1.12443082,0.496107027
2.035,-0.099648917,0.725611585
2.0375,0.389427492,0.738601555
2.04,0.584667938,0.321902177
2.0425,0.291415198,-0.524429991
2.045,0.448554786,-1.29865067
2.0475,0.776058802,-1.66307417
2.05,1.22095834,-0.472192106
2.0525,1.14973406,-0.460869374
2.055,1.01328739,0.092264559
2.0575,0.128145542,0.580948405
2.06,-0.916159459,-0.207022847
2.0625,-1.266679,0.752918463
2.065,-1.15201495,0.904734529
2.0675,-0.677116803,0.881828872
2.07,-0.23299968,0.848624564
2.0725,-0.415500537,0.924154854
2.075,-0.493552139,-0.212941022
2.0775,-0.397405492,-1.02145674
2.08,0.150540831,-1.63435951
2.0825,0.934966768,-1.19894845
2.085,1.33144678,-0.462634009
2.0875,1.4813923,0.18245332
2.09,1.08039771,-0.254389928
2.0925,0.10251325,-0.446456343
2.095,-0.33144776,-0.0676852066
2.0975,-0.474255294,0.170207798
2.1,-0.213508507,1.40934297
2.1025,-0.238436669,1.99949145
2.105,-0.87495607,1.63874815
2.1075,-1.2990954,0.471554673
2.11,-1.34842673,0.346390637
2.1125,-0.73293251,-0.356558911
2.115,0.110570388,-0.524829792
2.1175,0.954416667,0.577119898
2.12,1.03937206,-0.327740066
2.1225,0.67467992,-1.24259909
2.125,0.551045236,-1.89224664
2.1275,0.424534643,-1.34789857
2.13,0.712535965,-0.808397651
2.1325,0.572828526,0.217018467
2.135,0.489965456,0.727828333
2.1375,-0.509850408,1.07220311
2.14,-1.14726343,0.412497999
2.1425,-1.56284647,0.377043264
2.145,-1.07558453,0.274583062
2.1475,-0.589506207,0.391699138
2.15,-0.154122071,0.4038896
2.1525,0.0579038008,0.721584154
2.155,-0.0238780365,-0.903873749
2.1575,-0.0392852395,-1.65560458
2.16,0.645584864,-1.98056598
2.1625,1.08340341,-1.34234242
2.165,1.58512587,-0.155417138
2.1675,1.1001021,-0.454370768
2.17,0.274446497,0.00815281981
2.1725,-0.638646263,-0.413738887
2.175,-0.717792902,-0.171694182
2.1775,-0.49734762,0.719869085
2.18,-0.233535362,0.67341961
2.1825,-0.509885117,1.8010019
2.185,-0.853756087,1.0229046
2.1875,-1.27269294,0.293472526
2.19,-0.826579133,-1.50006296
2.1925,-0.182866847,-0.910117764
2.195,0.862881727,-0.204141828
2.1975,1.2068593,-0.370498934
2.2,0.955519676,-0.203909792
2.2025,0.71650157,-0.800731062
2.205,0.371425178,-1.3229188
2.2075,0.599733009,-1.06225934
2.21,0.727327673,-0.200980518
2.2125,0.46371367,0.973842577
2.215,-0.403392782,1.12479852
2.2175,-1.11474319,0.429926015
2.22,-1.4011955,0.835020513
2.2225,-1.2302312,0.182119046
2.225,-0.427632471,0.47473986
2.2275,0.141936941,0.499754802
2.23,0.132080479,1.18429846
2.2325,0.0161090114,-0.48133787
2.235,0.234209727,-1.59339229
2.2375,0.610956398,-1.17494626
2.24,1.27121282,-1.8603892
2.2425,1.58440502,-0.691208892
2.245,1.08622128,0.0778451239
2.2475,0.113236397,-0.246053149
2.25,-0.493836454,0.259845364
2.2525,-0.603219315,0.447327847
2.255,-0.481103199,0.675515415
2.2575,-0.268375951,1.71695965
2.26,-0.621147039,1.79858141
2.2625,-1.2350567,1.29532296
2.265,-1.22489303,-0.248123361
2.2675,-0.575425423,0.0601087145
2.27,0.585614965,0.0157034974
2.2725,1.0202864,-0.467171417
2.275,1.01756953,-0.0257509
2.2775,0.72443692,-0.577624849
2.28,0.200259327,-1.3769949
2.2825,0.603089685,-1.3553415
2.285,0.829410954,-0.882491298
2.2875,0.564596966,0.350242998
2.29,0.0723189453,1.17251833
2.2925,-0.823482358,0.457585377
2.295,-1.41776814,1.26146036
2.2975,-1.34039244,-0.0060847487
2.3,-0.761005838,0.73381055
2.3025,-0.288314884,1.42015487
2.305,-0.0668763649,0.800020504
2.3075,-0.316275814,0.26545436
2.31,-0.132980288,-0.290947659
2.3125,0.493500924,-0.917097359
2.315,1.19178372,-1.65673009
2.3175,1.47094154,-0.725042354
2.32,1.23368316,0.319818507
2.3225,0.301404248,0.285346404
2.325,-0.242079247,-0.480981999
2.3275,-0.526473311,-0.737312254
2.33,-0.186960507,1.05634117
2.3325,-0.0260224143,0.753652258
2.335,-0.799687172,1.42888232
2.3375,-1.50120147,1.24750241
2.34,-1.35716775,0.327856522
2.3425,-0.798146128,-0.0246379487
2.345,0.190886389,-0.925534788
2.3475,0.790878864,0.0472504168
2.35,0.873093891,0.32035847
2.3525,0.532312994,-0.584968435
2.355,0.477197947,-1.1442647
2.3575,0.732279906,-1.76325406
2.36,1.42742168,-1.06709747
2.3625,1.0891828,1.03557672
2.365,0.13521989,0.108443096
2.3675,-0.812351599,0.634874385
2.37,-1.13585589,0.615516085
2.3725,-0.957747411,0.52613028
2.375,-0.375989643,0.765922895
2.3775,-0.52327931,1.28436757
2.38,-0.821980705,1.51775618
2.3825,-0.750375307,0.340380289
2.385,-0.39106519,-0.894113706
2.3875,0.619643253,-0.721243975
2.39,1.37770417,-0.987809647
2.3925,1.27450568,-0.676741948
2.395,0.838197893,-0.84227518
2.3975,0.446596476,-0.994980207
2.4,0.26267738,-0.524734205
2.4025,0.509597461,-0.64252987
2.405,0.426808746,0.365709985
2.4075,-0.506853084,1.25187239
2.41,-1.16313158,1.30104103
2.4125,-1.56976878,0.792523187
2.415,-1.0636665,0.559114943
2.4175,-0.409272216,0.548428738
2.42,0.153884607,0.863140328
2.4225,0.0602958248,0.221723865
2.425,-0.116511299,-0.300596635
2.4275,0.26219688,-0.478493541
2.43,1.09249048,-1.51678242
2.4325,1.46386332,-1.14834354
2.435,1.08003448,-0.10699778
2.4375,0.354606916,0.127656877
2.44,-0.253990871,0.160158044
2.4425,-0.463634416,0.106179442
2.445,-0.145921521,0.442867004
2.4475,-0.0857777906,1.24857029
2.45,-0.75767826,1.46404652
2.4525,-1.2902048,0.307986139
2.455,-1.5096471,-0.260832569
2.4575,-0.758548139,-0.0961194487
2.46,-0.0544540573,-0.637046932
2.4625,0.544468806,-0.00342851705
2.465,0.623133469,0.374617998
2.4675,0.200522074,-0.958427479
2.47,0.408752284,-1.65689234
2.4725,1.18815058,-1.1431492
2.475,1.47397152,-0.671819593
2.4775,0.91179804,0.812623129
2.48,-0.0922858773,0.340830768
2.4825,-1.03552391,0.372954704
2.485,-0.854234113,-0.183696425
2.4875,-0.457818183,0.436105213
2.49,-0.417702686,1.45073035
2.4925,-0.740238505,1.15203415
2.495,-0.938845855,1.18242465
2.4975,-1.06915736,0.265447822
""",
"""Time,Input,Output
0,-0.00240458394,-0.834945112
0.0025,0.997826171,0.192228648
0.005,1.20837848,-0.596885499
0.0075,1.20088407,0.470104655
0.01,0.562842438,0.537532707
0.0125,-0.282091456,0.716241635
0.015,-0.37955745,1.10147277
0.0175,-0.405886922,1.1488463
0.02,0.36666473,-0.902545517
0.0225,0.934492699,-1.81891847
0.025,1.29603105,-1.37249193
0.0275,1.2706125,0.0568189731
0.03,0.508287082,1.67994838
0.0325,-0.0933399941,1.43233902
0.035,-0.604372194,1.27026145
0.0375,-1.15038505,0.158729745
0.04,-0.606452112,-0.471997298
0.0425,0.333225453,-0.123990596
0.045,0.802902279,-0.107804297
0.0475,0.705600421,0.296112173
0.05,0.00174816915,0.990723526
0.0525,-0.738671035,1.37348957
0.055,-1.02872474,1.40456682
0.0575,-1.72201522,0.413922822
0.06,-1.15125285,0.0805850998
0.0625,-0.827346659,-0.733292885
0.065,0.106770625,-0.888586356
0.0675,0.903268206,-0.626995683
0.07,0.481878108,0.572579658
0.0725,0.0448981614,1.0472493
0.075,-0.547315776,0.860148419
0.0775,-1.05761601,0.123680493
0.08,-0.50940104,-0.916975829
0.0825,0.143564791,-1.45884895
0.085,0.763292315,-1.48497999
0.0875,1.43549564,-1.34172387
0.09,1.16535512,-0.724066901
0.0925,0.976839066,0.0227935774
0.095,0.430337055,0.803301254
0.0975,-0.728147993,0.49218097
0.1,-0.481607185,0.0345697631
0.1025,-0.313084695,-0.858656201
0.105,0.575452257,-0.905320664
0.1075,1.09708946,-0.551781871
0.11,0.954052898,0.334228963
0.1125,0.470147983,1.17736665
0.115,-0.130397289,1.69190234
0.1175,-0.909405013,0.714501161
0.12,-1.49753326,1.0177729
0.1225,-1.45685278,0.147355699
0.125,-0.428581142,-0.549207604
0.1275,0.429333151,-0.619786059
0.13,0.529122598,-0.578289446
0.1325,0.298204787,0.516135367
0.135,-0.235325292,0.975204388
0.1375,-0.848422687,0.966695575
0.14,-0.958636745,0.261357824
0.1425,-1.11263817,-0.1662313
0.145,-0.501112734,-0.379733014
0.1475,0.393489984,-1.59460326
0.15,1.09072119,-1.62393545
0.1525,1.46432707,0.0327435122
0.155,0.57133625,0.10177868
0.1575,0.0318607075,0.174630173
0.16,-0.385070337,0.129673892
0.1625,-0.340093234,-0.159532425
0.165,0.130531963,-0.773141706
0.1675,0.996214804,-1.1896657
0.17,1.02454715,-1.3534632
0.1725,1.16983161,-1.1113544
0.175,0.957436551,0.551590618
0.1775,-0.0719074599,1.55934903
0.18,-0.803981522,1.28926268
0.1825,-1.60699559,0.898245764
0.185,-1.30428631,0.122604947
0.1875,-0.284038018,-0.456753227
0.19,0.123745462,-0.161912528
0.1925,0.393912511,0.14544117
0.195,0.152220494,1.23083932
0.1975,-0.0672605911,1.23214866
0.2,-1.17893237,1.39528738
0.2025,-1.16054748,1.32252802
0.205,-0.95783337,-0.204588551
0.2075,-0.312095314,-0.665359929
0.21,0.498863628,-1.43374219
0.2125,1.26268233,-1.5045688
0.215,1.38758937,-0.502005151
0.2175,1.19638038,-0.339940077
0.22,0.462545031,0.517730484
0.2225,-0.565051256,-0.259057178
0.225,-0.407400893,-0.0246413411
0.2275,0.200342346,-1.66480895
0.23,0.40382223,-0.771909858
0.2325,0.989584657,-1.23154131
0.235,1.54909014,-0.839461128
0.2375,0.205505163,0.518469786
0.24,-0.608585854,1.21692073
0.2425,-1.04154419,1.20123198
0.245,-1.34596503,1.01466501
0.2475,-1.17821722,0.427601178
0.25,-0.500711243,-0.291689802
0.2525,0.29087898,-1.14866417
0.255,0.559805856,-0.212207889
0.2575,0.312432327,0.238705686
0.26,0.245575673,1.10272645
0.2625,-0.763430582,1.39772866
0.265,-0.858927414,0.14176412
0.2675,-0.35690685,-0.350302993
0.27,-0.0707749301,-0.603717478
0.2725,1.1587206,-1.0761313
0.275,1.3298835,-1.4336401
0.2775,1.2604631,-0.270519813
0.28,1.33832457,-0.225271143
0.2825,-0.0151404071,0.0675531341
0.285,-0.748441907,0.288953379
0.2875,-0.49338555,-0.171764098
0.29,-0.455554127,-0.679388364
0.2925,-0.0845445108,-1.25480104
0.295,0.548119484,0.129450963
0.2975,0.614811082,0.0633974049
0.3,0.177383698,1.1807076
0.3025,-0.463802349,1.46419318
0.305,-1.18366696,0.881257795
0.3075,-1.61183728,1.88886837
0.31,-1.30860222,0.225413752
0.3125,-0.17784776,-0.385261388
0.315,0.885771903,-0.730130908
0.3175,1.09135904,-0.35349377
0.32,0.851272763,0.237206594
0.3225,0.411898802,0.00528330592
0.325,0.166837227,0.612604702
0.3275,-0.17780394,0.563873694
0.33,-0.191171063,-0.694239216
0.3325,-0.0607312069,-0.881740724
0.335,0.981623399,-1.5025228
0.3375,1.26379477,-0.736434301
0.34,1.05960841,-0.198448087
0.3425,0.221492206,0.625431895
0.345,-0.608143762,1.33058301
0.3475,-1.5823155,1.08181517
0.35,-1.49778818,0.309968349
0.3525,-0.913436659,0.51416422
0.355,-0.157748222,-0.253404564
0.3575,0.143380311,0.147114827
0.36,1.12585092,0.286546854
0.3625,0.523838576,0.81271915
0.365,-0.322670823,1.09465088
0.3675,-0.565787721,1.31801418
0.37,-0.784447283,0.0641592709
0.3725,-0.250589207,-0.691493801
0.375,0.630133584,-1.36021852
0.3775,0.994537231,-1.51644534
0.38,1.45463496,-0.739179391
0.3825,1.11910303,-0.121761443
0.385,0.530362384,-0.279799083
0.3875,-0.234914975,0.873129069
0.39,-1.21789319,0.40927048
0.3925,-0.998892098,-0.136599887
0.395,-0.507467457,-0.730365939
0.3975,0.0690366224,-0.901552404
0.4,0.200319341,-0.206120063
0.4025,0.413776418,1.12465209
0.405,-0.164876243,0.71993152
0.4075,-0.521162081,1.10837896
0.41,-1.13131987,1.14565792
0.4125,-1.01043117,0.812878814
0.415,-0.142552162,0.0130274022
0.4175,0.41673235,-1.35821915
0.42,1.34006087,-0.530860019
0.4225,1.68602956,-0.750867568
0.425,0.763793439,0.238193993
0.4275,0.413169743,0.0856115271
0.43,-0.368282557,0.0611482303
0.4325,-0.659017351,-0.0271148469
0.435,-0.723935433,-0.217021451
0.4375,-0.233884093,-1.17827577
0.44,0.488145327,-1.21399189
0.4425,0.636443182,-0.182844293
0.445,0.206501971,0.0181744694
0.4475,-0.471567745,1.76517286
0.45,-1.11527135,1.02398594
0.4525,-1.42717382,0.17016774
0.455,-1.18346407,0.488330094
0.4575,-0.511162958,-0.193217256
0.46,0.690833028,-0.682713782
0.4625,1.09166671,-0.402380352
0.465,1.18943323,-0.110775642
0.4675,1.06016296,0.205368303
0.47,0.450658832,0.49493413
0.4725,-0.563160941,0.186610487
0.475,-0.432553011,-0.331998873
0.4775,-0.319641578,-0.892358891
0.48,0.316971188,-1.31673515
0.4825,0.746767529,-0.866545958
0.485,0.517424105,-0.420987802
0.4875,-0.211241427,0.861691817
0.49,-0.503620494,0.8785459
0.4925,-1.21502201,1.25101941
0.495,-1.31635938,1.70969411
0.4975,-0.812897423,0.190929919
0.5,-0.0668043514,-0.338782103
0.5025,0.7058625,-0.0905048195
0.505,1.44284335,-0.729062615
0.5075,1.18823974,0.790347784
0.51,0.734704045,1.25280294
0.5125,-0.345454507,0.157828659
0.515,-0.759689011,-0.0903251269
0.5175,-0.634395749,-0.552883503
0.52,-0.0892369037,-1.23982315
0.5225,0.335563086,-1.24736158
0.525,0.399083797,-0.818935892
0.5275,0.572183484,0.103734385
0.53,-0.164264698,0.854486482
0.5325,-0.908833413,1.40814331
0.535,-1.23435737,0.993815344
0.5375,-1.01811462,0.771497086
0.54,-0.451346798,-0.897905609
0.5425,0.138173044,-1.00612948
0.545,1.35509934,-0.962965817
0.5475,1.67975269,0.125010171
0.55,1.12193689,0.62792623
0.5525,0.255320685,-0.0105653216
0.555,-0.135483566,0.660773254
0.5575,-0.645550316,-0.343124033
0.56,-0.926641384,-1.21304735
0.5625,-0.0918006996,-1.23497699
0.565,0.513576959,-0.819276974
0.5675,0.330854682,-0.516331449
0.57,-0.12366911,-0.0768978456
0.5725,-0.565282368,1.34286918
0.575,-1.12388641,1.74900463
0.5775,-1.18620948,1.42833554
0.58,-0.896734086,0.568079813
0.5825,-0.0697608174,-0.159638781
0.585,0.649363136,-0.585356273
0.5875,1.20488204,-0.342236646
0.59,1.46523535,-0.553270121
0.5925,0.638213559,0.470543245
0.595,-0.169941901,0.9821551
0.5975,-0.816906653,-0.518552987
0.6,-0.943814853,-0.727652454
0.6025,-0.890859233,-1.16685554
0.605,-0.206360436,-1.61590715
0.6075,0.461038031,-0.689451513
0.61,0.79751247,0.0552136591
0.6125,0.0967109684,0.26766921
0.615,-0.735399475,0.926829114
0.6175,-0.790779955,1.56521479
0.62,-0.91734352,1.06199739
0.6225,-0.136764272,0.457401612
0.625,0.392209016,-1.18499501
0.6275,1.49119652,-0.96234194
0.63,1.39847312,-0.943293055
0.6325,1.35205814,0.115957961
0.635,0.488800602,0.340679232
0.6375,-0.704597776,1.08682818
0.64,-1.39748967,-0.23805988
0.6425,-1.29035051,-0.432976757
0.645,-1.046224,-0.951728779
0.6475,-0.0853882331,-1.21879025
0.65,0.620558364,-0.310210002
0.6525,0.491758478,0.739543062
0.655,0.183873282,1.0900463
0.6575,0.0720994804,1.57701706
0.66,-0.440972199,1.27633992
0.6625,-0.225201578,0.321498099
0.665,-0.0847816865,-0.748180614
0.6675,0.469356494,-1.34806196
0.67,1.3732767,-1.07976353
0.6725,0.918882891,-0.692631242
0.675,0.607749455,0.298844049
0.6775,-0.609157576,0.815798523
0.68,-1.41452589,0.171853274
0.6825,-1.59628185,0.0781419758
0.685,-1.25650177,0.296589366
0.6875,-0.271494025,-0.190724182
0.69,0.802166289,-0.914402755
0.6925,1.47526463,-0.440840495
0.695,1.29930447,0.37642201
0.6975,0.806354284,1.43664966
0.7,-0.138888354,0.231533104
0.7025,-0.351271578,0.656219712
0.705,-0.390762732,-0.938470716
0.7075,-0.145321766,-1.65956738
0.71,0.0862456627,-1.25955404
0.7125,0.454642872,-1.19654736
0.715,0.46126817,-0.525416954
0.7175,-0.0260847233,1.14484054
0.72,-0.55403112,1.39372636
0.7225,-0.883077679,1.27570325
0.725,-0.994936746,0.921946253
0.7275,-0.172162217,0.35316176
0.73,0.795033762,-0.451536061
0.7325,1.41984793,-1.17888006
0.735,1.55541041,-0.242676401
0.7375,0.88583575,0.234616427
0.74,0.236020015,1.13984237
0.7425,-1.04509384,0.311751606
0.745,-1.34683765,-0.554033489
0.7475,-1.42364638,-0.495556406
0.75,-0.277719175,-1.12933296
0.7525,0.37753281,-1.1054644
0.755,0.688075552,0.224119762
0.7575,0.670713274,0.845582932
0.76,0.226157146,1.50227242
0.7625,-0.0178733454,1.33382381
0.765,-0.918804288,1.0733632
0.7675,-0.363594953,-0.0625918932
0.77,0.148168957,-0.366886665
0.7725,0.621600636,-1.21007319
0.775,0.890345346,-1.62754006
0.7775,0.840326027,-0.324745307
0.78,0.0942325891,0.692890008
0.7825,-0.747665674,1.16818755
0.785,-1.52415891,0.958927367
0.7875,-1.44556155,0.187635187
0.79,-0.606380609,0.347260512
0.7925,0.27597345,-0.680649262
0.795,1.18081578,-0.193007879
0.7975,1.54467881,0.433447386
0.8,1.35945873,1.11763141
0.8025,0.396271837,1.02839799
0.805,-0.612131505,0.680136159
0.8075,-1.08099988,0.0627401277
0.81,-0.667907751,-0.671404143
0.8125,-0.539734623,-2.1951482
0.815,0.276195089,-1.66752567
0.8175,0.602537483,-0.442710344
0.82,0.0809107397,0.893946957
0.8225,-0.0889273042,0.914915886
0.825,-0.332584524,1.65712716
0.8275,-0.737743442,0.878032873
0.83,-0.197547699,0.367204263
0.8325,0.375173566,-0.481648229
0.835,0.87205496,-0.599749268
0.8375,0.690847452,-0.714890766
0.84,0.802741122,-0.403473841
0.8425,-0.0500308237,0.267408249
0.845,-0.842638799,0.322864259
0.8475,-1.61198586,-0.125258541
0.85,-1.72627995,0.0125367839
0.8525,-0.842226051,-0.281825316
0.855,0.186651327,-0.559554437
0.8575,1.17446259,-0.676194609
0.86,1.41758281,0.455003822
0.8625,1.54461388,1.02527382
0.865,0.364888976,0.498955755
0.8675,-0.524502204,0.863330911
0.87,-0.908802889,0.0612892834
0.8725,-1.16798265,-0.425428096
0.875,-0.38532614,-1.14464668
0.8775,-0.322300736,-1.43843881
0.88,0.684312178,-0.657591762
0.8825,0.552535141,0.95250886
0.885,0.34518158,1.21538092
0.8875,-0.531890385,1.63698535
0.89,-0.413398629,1.55865537
0.8925,-0.226892898,0.522468679
0.895,0.148793895,-0.652397493
0.8975,0.856933377,-0.245196135
0.9,0.629213011,-1.32585736
0.9025,0.548868336,-0.0916094498
0.905,-0.00841003387,-0.426656435
0.9075,-0.53408832,1.0031651
0.91,-1.18944757,0.745662318
0.9125,-1.30936177,0.852177437
0.915,-0.639915153,-0.280683268
0.9175,0.978772961,-0.488329194
0.92,1.4274355,-0.697594291
0.9225,1.58473346,-0.688461721
0.925,0.853773271,1.42891489
0.9275,0.080836927,0.339416514
0.93,-0.863758819,0.403167095
0.9325,-1.45082457,-0.0852968648
0.935,-1.17207923,-0.582258665
0.9375,-0.863544158,-1.2796801
0.94,0.249530811,-1.32028839
0.9425,0.926942647,-0.37806189
0.945,0.848068918,0.744757305
0.9475,0.529225996,1.10492109
0.95,-0.21800877,1.41325215
0.9525,-0.157655024,1.48885187
0.955,-0.311547109,-0.379052451
0.9575,-0.353630984,-0.110294899
0.96,0.00964803333,-0.693592924
0.9625,0.23748425,-0.854463794
0.965,0.295881967,-1.02743688
0.9675,-0.180616169,-0.0854917316
0.97,-0.779110449,0.997561747
0.9725,-0.802521741,0.805663142
0.975,-0.756064706,-0.00997089947
0.9775,0.195013534,0.367133633
0.98,0.60482236,-0.161713033
0.9825,1.354714,-0.0720956454
0.985,1.09647177,0.186666465
0.9875,0.497309442,-0.302185708
0.99,-0.613716193,0.261933565
0.9925,-1.10619261,0.22806713
0.995,-1.29891903,0.406953373
0.9975,-1.39088456,-1.01478883
1,-0.385287954,-0.844531872
1.0025,0.892018578,-1.09412164
1.005,1.66080075,0.0119030033
1.0075,1.58537755,0.419494699
1.01,0.308910887,1.63044111
1.0125,-0.326456186,0.625551071
1.015,-0.89514974,0.141114764
1.0175,-1.33453355,-0.720296041
1.02,-0.571811494,-0.728701624
1.0225,-0.116096749,-1.70065147
1.025,0.845719178,-1.24318531
1.0275,0.999473188,-0.321685364
1.03,0.646263319,0.721585222
1.0325,-0.126120108,1.04142668
1.035,-0.445634217,1.57474549
1.0375,-0.669629004,0.0994467372
1.04,-0.334166967,-0.0289215911
1.0425,-0.0881468263,-1.02854248
1.045,0.460486976,-0.860380926
1.0475,0.712431533,-0.227101317
1.05,0.0870641611,-0.0795157552
1.0525,-0.210463926,0.824942669
1.055,-0.586034316,0.661567037
1.0575,-0.672508412,-0.123259666
1.06,-0.238523148,-0.165383087
1.0625,0.395660867,-0.706056171
1.065,1.14049832,-0.928866594
1.0675,0.790424328,-0.51785386
1.07,0.573302607,-0.107412936
1.0725,-0.332079764,0.41773035
1.075,-1.10569455,0.512486324
1.0775,-1.29236357,0.569997408
1.08,-1.10624586,0.355735806
1.0825,-0.0314828878,-0.238190519
1.085,0.935681913,-0.444278224
1.0875,1.2483846,-0.698059658
1.09,0.948187039,-0.0380466668
1.0925,0.624337481,0.902104398
1.095,-0.542653711,0.478168741
1.0975,-1.26007989,0.867972425
1.1,-1.4466877,-0.573201613
1.1025,-1.26040099,-1.4239645
1.105,0.126039514,-1.12054765
1.1075,0.362122978,-1.19145022
1.11,1.3772355,0.466480671
1.1125,1.12643285,0.621114996
1.115,0.560253514,0.975577761
1.1175,-0.579533873,1.30193701
1.12,-1.03483942,0.51741279
1.1225,-1.0024399,-0.26650776
1.125,-0.633234332,-0.981572242
1.1275,0.295741697,-1.35183586
1.13,0.772711955,-0.924206332
1.1325,0.50585694,0.622914743
1.135,0.0568864509,0.599332754
1.1375,-0.204374491,1.70794985
1.14,-0.313948665,0.880520873
1.1425,-0.407063592,0.710353159
1.145,-0.00172914077,-0.789161308
1.1475,0.160848237,-0.770096627
1.15,0.416011177,-0.75641392
1.1525,0.279224406,-0.408036668
1.155,0.118081001,0.369494876
1.1575,-0.403796126,1.23884023
1.16,-0.468924364,0.26947095
1.1625,-0.549137899,-0.102054664
1.165,-0.168372763,-0.303046963
1.1675,0.925316578,0.156076956
1.17,0.852824354,-0.212972858
1.1725,0.711696315,-0.202042966
1.175,-0.0487691084,0.0766583205
1.1775,-0.515643973,0.372363204
1.18,-1.17134734,0.382374291
1.1825,-1.07791262,-0.114132968
1.185,-0.382881207,-0.776551214
1.1875,0.793082113,-0.631105068
1.19,1.08467043,-0.436515507
1.1925,1.28766527,-0.104567996
1.195,1.03942395,0.698449563
1.1975,-0.0724695395,0.556688242
1.2,-0.974383513,0.674761411
1.2025,-1.12731882,0.0843751424
1.205,-1.11859687,-0.0818773073
1.2075,-0.39622618,-1.28065684
1.21,1.1873101,-1.25803748
1.2125,1.50190576,-0.103134764
1.215,1.23076562,1.13655095
1.2175,0.721035989,1.26335653
1.22,-0.342155965,1.54177582
1.2225,-1.14068535,1.35816989
1.225,-1.56395194,-0.509296154
1.2275,-1.15032013,-0.931244686
1.23,0.0690674486,-0.719907027
1.2325,0.995903906,-1.03206022
1.235,1.71648648,-0.639390002
1.2375,1.13367758,1.22740398
1.24,0.406840673,1.09895076
1.2425,-0.412578779,1.52963374
1.245,-0.981071449,0.393359214
1.2475,-1.01865086,-0.263887103
1.25,-0.650172714,-1.31974567
1.2525,0.289504817,-1.94540018
1.255,1.01577434,-1.35211956
1.2575,0.686532797,0.910265815
1.26,0.711718914,0.866447403
1.2625,0.209312932,1.83482251
1.265,-0.975001896,1.15154239
1.2675,-1.12167344,1.18217532
1.27,-0.707698273,-0.7468294
1.2725,-0.201841928,-1.31855342
1.275,0.465339521,-1.23119665
1.2775,0.658062672,-1.01835979
1.28,0.435183812,0.313857221
1.2825,-0.051618258,1.17937996
1.285,-0.340640595,0.439585479
1.2875,-0.233632007,0.660450729
1.29,-0.684302105,0.459654484
1.2925,0.0562809082,-1.2551458
1.295,0.358703245,-1.4216951
1.2975,0.437358447,-1.13718196
1.3,-0.0263125321,-0.200937496
1.3025,-0.367441232,-0.0351062058
1.305,-0.811615591,0.312820975
1.3075,-0.227982885,0.00747493053
1.31,-0.302125992,-0.24454498
1.3125,0.133144277,-0.74350284
1.315,0.725034951,-0.336446665
1.3175,0.636547827,-0.610319145
1.32,0.210844285,-0.237616587
1.3225,-0.331703003,0.20769434
1.325,-0.778018311,-0.133063657
1.3275,-0.659465718,0.118103747
1.33,-0.287162831,-0.23689502
1.3325,0.206374962,-0.336172586
1.335,0.857704271,-0.271334283
1.3375,0.621137206,-0.650778092
1.34,0.41932568,0.233752744
1.3425,-0.503756791,0.381723293
1.345,-1.02952994,0.752563556
1.3475,-1.18555739,0.409886195
1.35,-1.02189446,-0.112795804
1.3525,0.261159806,-0.511309492
1.355,0.799099095,-0.244185797
1.3575,1.18508255,-0.0886854699
1.36,1.06930164,0.0836370245
1.3625,0.0528785502,1.24200063
1.365,-0.610929539,0.671953042
1.3675,-1.09185781,0.930869061
1.37,-1.29056853,-0.228770801
1.3725,-0.331112821,-1.1831645
1.375,0.665838636,-0.936172358
1.3775,1.21237613,-0.652851991
1.38,1.22354184,0.103618246
1.3825,0.58684255,0.969041674
1.385,-0.333376024,1.30330193
1.3875,-0.975798025,0.96520285
1.39,-1.41493586,0.0292514335
1.3925,-1.02139886,-0.203532957
1.395,0.0535741918,-1.73819559
1.3975,1.16465749,-0.908367
1.4,1.21209477,-0.459568451
1.4025,0.761758809,1.01212575
1.405,0.155825726,1.01752196
1.4075,-0.900814055,1.02906428
1.41,-1.57531351,0.130006138
1.4125,-1.34643792,-0.0362981255
1.415,-0.643169561,-0.801509147
1.4175,0.900917885,-1.39957488
1.42,1.39631639,-0.677671306
1.4225,1.60099303,0.0551178383
1.425,0.730996281,1.3519133
1.4275,-0.511655106,0.864496389
1.43,-1.41593057,0.866753687
1.4325,-1.44691431,0.950647037
1.435,-1.05286487,-0.84424241
1.4375,0.28554721,-1.40382858
1.44,1.55407948,-1.39142225
1.4425,1.71948736,-1.09953481
1.445,0.929456217,0.80450694
1.4475,0.424018331,1.09515283
1.45,-1.03146719,2.19760119
1.4525,-1.79291419,0.549814923
1.455,-1.21497457,-0.272644783
1.4575,-0.304790859,-1.35446024
1.46,0.707970753,-0.981173857
1.4625,1.7950931,-1.53005429
1.465,1.40159618,0.0680413506
1.4675,0.431098149,1.76099579
1.47,-0.615075259,1.87425495
1.4725,-1.28585642,0.926779022
1.475,-1.18549371,0.0343589027
1.4775,-0.55325151,-1.22135322
1.48,0.192815749,-2.1871744
1.4825,1.53390203,-1.03106614
1.485,1.39472156,-0.121228815
1.4875,0.861826753,0.585430405
1.49,-0.497925748,1.46811058
1.4925,-1.08246206,1.25849878
1.495,-1.72210461,0.673323047
1.4975,-0.946885008,-0.323159408
1.5,0.00329060637,-1.1383991
1.5025,1.19809641,-1.31554407
1.505,1.23259882,-0.311714866
1.5075,1.16545108,0.197429795
1.51,0.189508805,1.19958265
1.5125,-1.03968334,0.76165657
1.515,-1.58245619,1.25666274
1.5175,-1.37143291,-0.405449881
1.52,-0.365539814,-1.14447182
1.5225,0.824978356,-1.84204035
1.525,1.35246838,-1.3008595
1.5275,1.24229382,0.170177972
1.53,0.413504234,1.23913262
1.5325,-0.706661354,1.20645069
1.535,-1.62955991,0.789199019
1.5375,-0.995924903,0.490719732
1.54,-0.457953209,-1.05852295
1.5425,0.470838413,-1.48390682
1.545,1.52633841,-1.43567491
1.5475,1.71071167,-0.488235289
1.55,0.925989582,0.986412003
1.5525,-0.357793997,0.947581806
1.555,-1.20463255,1.54964364
1.5575,-1.61172957,0.20827517
1.56,-1.0685067,-0.795420663
1.5625,-0.17443412,-1.82383636
1.565,1.17834651,-0.953806889
1.5675,1.44554177,-0.297835282
1.57,0.746571666,0.617033311
1.5725,-0.0200185236,1.2083675
1.575,-0.739661933,2.05450303
1.5775,-1.55309111,0.7461584
1.58,-0.533128958,-0.606913248
1.5825,-0.103354856,-1.21695159
1.585,0.998301199,-1.25883613
1.5875,1.28880864,-0.934709018
1.59,1.23291711,0.344956117
1.5925,0.142742338,1.27353278
1.595,-0.918844064,0.904472405
1.5975,-1.28160483,0.827483923
1.6,-1.47559672,-0.454217302
1.6025,-0.285225873,-0.68260747
1.605,0.538901445,-1.80075692
1.6075,1.35564699,-0.195819133
1.61,1.5139728,0.352770552
1.6125,0.57233549,0.792081364
1.615,-0.872302286,1.44324918
1.6175,-1.39948161,0.745742667
1.62,-1.05678543,0.368310145
1.6225,-0.424646646,-0.90608068
1.625,0.810936024,-1.74181698
1.6275,1.31260935,-1.2572865
1.63,1.06337997,-0.467207344
1.6325,0.390387197,0.598447403
1.635,-0.456302055,0.939430806
1.6375,-0.772173864,1.60041934
1.64,-1.15675442,0.618997396
1.6425,-0.534869118,-0.590268644
1.645,0.448811326,-1.27689843
1.6475,1.00903075,-0.699062169
1.65,0.856476625,-0.49543971
1.6525,1.04119661,0.918685333
1.655,-0.363031599,1.18993137
1.6575,-0.94415073,0.734374099
1.66,-1.02061659,0.308033939
1.6625,-1.01467471,-0.276771897
1.665,0.00497841857,-0.78101592
1.6675,0.663096896,-1.81499923
1.67,0.846281805,-0.458888601
1.6725,0.314316766,0.554726493
1.675,0.23972819,0.72360795
1.6775,-0.75868622,0.831329054
1.68,-0.666916181,1.03866811
1.6825,-0.60558502,-0.321637132
1.685,-0.381804096,-1.31045915
1.6875,0.169601546,-1.10172322
1.69,0.447579143,-1.03775156
1.6925,0.352816078,-0.600860127
1.695,0.403095971,1.00095691
1.6975,-0.228358446,0.865850362
1.7,-0.0244004798,0.138692517
1.7025,-0.345375966,-0.0492109395
1.705,-0.409061252,-0.788080144
1.7075,-0.0580594873,-0.928836239
1.71,0.236192446,-0.721021442
1.7125,0.487861677,-0.830096418
1.715,0.568778467,0.420020445
1.7175,0.129785856,0.631077394
1.72,0.239147028,0.619801176
1.7225,-0.246402741,-0.0328446744
1.725,-0.769111872,-0.119238393
1.7275,-0.448287538,0.0406952862
1.73,-0.0248861487,-0.218620419
1.7325,0.3002873,-0.242293683
1.735,0.616574714,-0.409390787
1.7375,0.741919325,-0.367912745
1.74,0.371718521,0.790454145
1.7425,-0.462244084,0.606832783
1.745,-1.36097442,0.08814423
1.7475,-0.952390479,0.227438928
1.75,-0.643533817,0.407816052
1.7525,0.286621692,-0.719161587
1.755,1.19660976,-0.611182067
1.7575,1.05256991,0.0973353944
1.76,0.682239776,0.427135401
1.7625,-0.312417154,0.682994625
1.765,-0.967592302,0.711890725
1.7675,-1.22657044,0.197609655
1.77,-0.706635724,-0.510098972
1.7725,0.00446107841,-1.19284368
1.775,1.12587659,-1.08533375
1.7775,1.35463173,-0.854340849
1.78,0.831496412,0.046570985
1.7825,-0.345818865,1.25204212
1.785,-1.56034127,1.19753104
1.7875,-1.42237907,1.22991775
1.79,-0.758534716,-0.252697613
1.7925,0.563170622,-1.17175154
1.795,0.90511404,-1.2002765
1.7975,1.47104143,-0.556852188
1.8,0.725928356,0.314038174
1.8025,-0.547118686,0.746620285
1.805,-1.39524234,1.55496714
1.8075,-1.16711541,1.11645005
1.81,-0.645962881,0.452419583
1.8125,0.377356019,-1.97153639
1.815,1.27116466,-1.16503678
1.8175,0.957418089,-0.961596837
1.82,0.674207143,0.558022191
1.8225,-0.278499204,1.19252583
1.825,-1.06348839,1.43311379
1.8275,-1.16239046,0.266330752
1.83,-0.696535551,-0.578131599
1.8325,0.443748636,-0.938716534
1.835,0.668515977,-0.920507447
1.8375,0.918116877,-1.21269525
1.84,0.457621594,-0.093120444
1.8425,0.236881857,1.13254835
1.845,-0.351805684,0.968061531
1.8475,-0.791231515,0.948459686
1.85,-0.191067426,-0.199488996
1.8525,-0.223900641,-1.23088903
1.855,-0.187211342,-1.43209589
1.8575,0.490119953,-0.41469553
1.86,0.638692126,0.524317268
1.8625,0.394635064,0.668034607
1.865,-0.0133804021,0.951219483
1.8675,-0.271810771,0.99505291
1.87,-0.59843362,0.0343403312
1.8725,-0.806404751,-0.537341621
1.875,-0.388665223,-0.614707416
1.8775,0.359230596,0.202416149
1.88,0.877631927,0.0452606072
1.8825,1.05793803,-0.708950193
1.885,0.726864239,0.661220643
1.8875,0.0386193173,0.654457957
1.89,-1.05765111,0.748456525
1.8925,-1.17756375,-0.416125439
1.895,-0.772636335,0.156540725
1.8975,0.57838657,-1.0378394
1.9,1.04348582,-0.895122415
1.9025,1.23755931,-0.79985888
1.905,0.598298878,0.694059647
1.9075,-0.412457931,0.959424903
1.91,-1.34646432,0.762255376
1.9125,-1.18578047,1.02537146
1.915,-0.213510701,0.539844889
1.9175,0.791690941,-1.5801465
1.92,1.47161865,-0.586807652
1.9225,1.23800738,-0.524299642
1.925,0.322839185,0.403143127
1.9275,-0.567898032,0.808056975
1.93,-0.94159371,1.86445821
1.9325,-1.13425748,0.260587412
1.935,-0.343115853,0.00715510971
1.9375,0.694359078,-2.16546588
1.94,0.943371271,-1.30368361
1.9425,0.756616802,0.283391089
1.945,0.36147361,0.922820814
1.9475,-0.261154711,1.21661475
1.95,-0.575615543,1.52742764
1.9525,-0.539611919,0.895371791
1.955,-0.230038447,-1.03238058
1.9575,-0.090227425,-1.07900237
1.96,-0.0463154966,-1.29283886
1.9625,0.48846883,-0.0208650771
1.965,0.64033273,1.01432694
1.9675,0.426260869,1.21483115
1.97,0.102535562,1.13392962
1.9725,0.0356587835,0.565695118
1.975,-1.20850745,-0.656316731
1.9775,-1.14973851,-0.70397496
1.98,0.00430791713,-0.774130017
1.9825,0.664591763,-0.361538876
1.985,1.09889259,0.0549500563
1.9875,1.32020494,0.2726105
1.99,0.280561307,1.04677903
1.9925,-0.913618022,0.387997748
1.995,-1.78594048,0.775378636
1.9975,-1.01739056,0.173479146
2,0.151322155,-0.346370312
2.0025,1.25002517,-1.28526434
2.005,1.54202925,-1.32845809
2.0075,0.785726535,-0.0497394813
2.01,-0.411170443,0.730014564
2.0125,-1.24243321,0.72300316
2.015,-1.37712042,1.596781
2.0175,-0.67599101,0.426281949
2.02,0.389017792,-1.48663655
2.0225,1.01406067,-1.73850814
2.025,1.07770596,-1.0090162
2.0275,0.71764896,0.715641508
2.03,-0.324758101,1.20797647
2.0325,-0.608766796,1.11184249
2.035,-0.581363475,0.894138334
2.0375,-0.487935297,-0.371767863
2.04,0.257530776,-1.43584521
2.0425,0.158800839,-1.42486276
2.045,0.347541754,-0.994739938
2.0475,0.625059065,0.725238486
2.05,0.824695229,1.30369822
2.0525,0.146714546,0.783443319
2.055,-0.269013378,0.369115882
2.0575,-0.975147063,-0.534170215
2.06,-1.11328251,-0.30031061
2.0625,-0.454885236,-1.0638785
2.065,0.718912817,-0.336167607
2.0675,1.08136901,0.0959152078
2.07,1.29522232,0.17448755
2.0725,0.263901538,0.24016187
2.075,-0.644103378,0.674726704
2.0775,-1.36138808,0.492978162
2.08,-1.13281683,-0.0231253687
2.0825,-0.0717600215,-0.576364127
2.085,1.25665064,-1.14984017
2.0875,1.53933782,-1.24303892
2.09,0.732932159,-0.252497543
2.0925,-0.122876055,0.799951306
2.095,-0.84570861,0.991914671
2.0975,-0.948310092,1.31866876
2.1,-0.606830296,0.385634349
2.1025,0.145849016,-0.237696579
2.105,0.612239136,-1.53693461
2.1075,0.681539617,-1.17451099
2.11,0.369595905,0.118938133
2.1125,0.104240076,1.62675438
2.115,0.0519531296,1.75472902
2.1175,-0.0225167383,0.492222483
2.12,-0.535272119,0.0262792292
2.1225,-0.822969948,-0.846371924
2.125,-0.161667923,-0.731625607
2.1275,0.0438806296,-0.439145083
2.13,1.01474853,-0.179728448
2.1325,0.890214663,0.373962437
2.135,0.810057417,0.693927998
2.1375,-0.315732996,0.530527748
2.14,-1.36115386,0.439985111
2.1425,-1.54686938,0.346382
2.145,-0.666079546,-0.21171574
2.1475,0.725886871,-0.386746629
2.15,1.42443002,-0.141765564
2.1525,1.23381463,-0.175988444
2.155,0.152069416,-0.283340552
2.1575,-1.10732231,0.742443202
2.16,-1.20013586,0.620482186
2.1625,-0.643242269,0.232708232
2.165,0.118516402,-1.03228194
2.1675,0.448393155,-1.34155751
2.17,0.418714835,-1.7604874
2.1725,0.233553097,-0.369679507
2.175,0.448582634,0.923540282
2.1775,0.0267590117,1.6250172
2.18,-0.384638919,1.88255643
2.1825,-0.423254067,-0.659523942
2.185,-0.746399317,-0.96533613
2.1875,-0.507836402,-1.61108748
2.19,0.344870733,-0.395816307
2.1925,1.2433657,0.316684591
2.195,1.53636243,0.354731379
2.1975,0.628945242,0.531416878
2.2,-0.327054497,0.187211624
2.2025,-1.47238363,0.0994129006
2.205,-1.20052739,0.159673749
2.2075,-0.394188376,-0.0928445969
2.21,0.807653297,0.0362432387
2.2125,1.38309454,-0.729635861
2.215,1.12764101,-0.176438596
2.2175,0.0925348555,0.573031103
2.22,-1.09673752,1.20839806
2.2225,-1.16157436,1.28208333
2.225,-0.508702192,0.560161364
2.2275,0.23596124,-0.698319337
2.23,0.499105383,-1.15680912
2.2325,0.25122522,-0.516789948
2.235,0.379983401,-0.286711309
2.2375,0.452146741,0.470497526
2.24,0.0108364283,1.51980741
2.2425,-0.370865514,1.18984844
2.245,-0.645903404,-0.103268442
2.2475,-0.91880419,-1.42325112
2.25,-0.526877721,-0.944381436
2.2525,0.286711832,-0.381086812
2.255,1.32441939,0.411226168
2.2575,1.31870803,0.442781268
2.26,0.199158488,0.357095755
2.2625,-1.14096042,-0.111061898
2.265,-1.63189395,0.745119357
2.2675,-1.16331856,0.401516804
2.27,0.039417459,-0.413774214
2.2725,0.586479079,-0.88273345
2.275,1.30474489,-0.666040256
2.2775,0.736786268,-0.0814468643
2.28,-0.288002587,-0.193674132
2.2825,-0.850107142,0.910451002
2.285,-0.654449208,1.56426468
2.2875,-0.38557156,0.310596201
2.29,-0.226585832,-0.892747609
2.2925,0.0388359678,-1.85058599
2.295,0.0524073327,-1.00953495
2.2975,0.608508739,-0.0634008791
2.3,0.801729031,0.442625122
2.3025,0.7310924,1.497093
2.305,-0.830599954,1.07315838
2.3075,-1.34683021,-0.831883147
2.31,-1.33879446,-0.593668121
2.3125,-0.377411834,-0.256083942
2.315,0.902583805,-0.435009671
2.3175,1.41594594,-0.0608814839
2.32,0.887753472,-0.278296944
2.3225,-0.100992646,0.624451464
2.325,-1.25822237,0.534384421
2.3275,-1.29022062,0.483657103
2.33,-0.533789308,0.532649852
2.3325,0.311921179,-0.581660015
2.335,0.585510835,-1.08609405
2.3375,0.681158504,-1.23328232
2.34,0.325203524,-0.334803036
2.3425,0.330543003,0.918146829
2.345,0.138796142,1.82669838
2.3475,-0.538151593,0.66120579
2.35,-0.83138379,0.223580995
2.3525,-0.853081351,-1.73127054
2.355,-0.206931865,-1.62096277
2.3575,0.857395277,-0.816760293
2.36,1.38087547,0.609478892
2.3625,1.24672701,0.606192413
2.365,0.0275095138,0.942064141
2.3675,-1.45264848,0.268113561
2.37,-1.46924615,0.0794169344
2.3725,-0.690967767,0.442592325
2.375,0.393236321,-0.515106182
2.3775,0.795522759,-0.615919187
2.38,0.89426877,-1.0143896
2.3825,0.348526554,-0.457944019
2.385,-0.326994767,1.2299238
2.3875,-0.42561562,1.73613345
2.39,-0.285571334,1.23071302
2.3925,-0.615258373,-0.0100642615
2.395,-0.436969925,-1.59492601
2.3975,0.209690724,-1.44236184
2.4,0.800130136,-0.864851739
2.4025,1.21366341,0.190449002
2.405,0.887860863,0.750817816
2.4075,-0.435658148,0.95490064
2.41,-1.30400332,0.284257093
2.4125,-1.68202392,0.291712946
2.415,-0.714296017,-0.298307408
2.4175,0.711055153,-0.0936433906
2.42,1.26187761,-0.576901305
2.4225,0.912284602,-0.175576074
2.425,0.290434122,0.470237345
2.4275,-0.891966163,1.1780402
2.43,-0.478559387,0.851733931
2.4325,-0.476009911,0.486329274
2.435,-0.335313211,-0.433993557
2.4375,-0.22193746,-1.50165104
2.44,0.140833423,-1.55986269
2.4425,0.722381303,-0.621688653
2.445,0.634176302,0.179572465
2.4475,0.985420903,1.40285403
2.45,-0.442274069,0.861397546
2.4525,-1.52333164,0.569744653
2.455,-1.38438579,-0.593009106
2.4575,-0.385846306,-0.684525686
2.46,0.915500025,-0.559531072
2.4625,1.47370588,-0.493802627
2.465,0.805849428,-0.041959293
2.4675,0.152062513,0.0146264763
2.47,-0.678168482,1.18894753
2.4725,-0.880510047,0.94809129
2.475,-0.445643345,1.04108825
2.4775,-0.483766736,-0.419078213
2.48,0.214036987,-1.68784905
2.4825,0.276164573,-1.07434279
2.485,0.828913029,-0.591490994
2.4875,1.00563665,1.25396878
2.49,0.664749271,1.34254815
2.4925,-0.529559131,1.21060352
2.495,-1.47676949,-0.201752825
2.4975,-1.09573154,-0.909698065
""",
"""Time,Input,Output
0,0.0642156388,0.895055445
0.0025,0.950668681,-0.221160771
0.005,1.1724137,-1.34557705
0.0075,-0.30776142,-0.150473832
0.01,-0.730103419,0.865257564
0.0125,0.323013647,1.08395053
0.015,1.35241262,-0.468287652
0.0175,1.12451894,-1.32197283
0.02,0.257327778,-1.17458093
0.0225,-0.522739275,0.340924027
0.025,-0.178164968,1.14855631
0.0275,1.79501099,0.730084495
0.03,1.03616454,-0.467193488
0.0325,-0.384237784,-1.50361682
0.035,-0.655272868,0.421203797
0.0375,-0.270927598,0.29676667
0.04,0.503749427,0.977738647
0.0425,0.838123989,0.342680781
0.045,-0.634481109,-0.483131805
0.0475,-1.69328853,0.987485435
0.05,-0.415994166,1.4318451
0.0525,-0.207878687,0.962945727
0.055,0.206951564,0.0997297598
0.0575,-0.28793169,-0.533145929
0.06,-1.69825342,-0.00131772081
0.0625,-1.53390948,1.49918779
0.065,0.11672162,0.865903219
0.0675,1.01994753,-0.218169217
0.07,0.246310149,-0.694515807
0.0725,-1.33601797,-0.0648012708
0.075,-0.713542026,0.655539588
0.0775,-0.0274290998,1.12734486
0.08,1.0117671,-0.578603891
0.0825,0.633808253,-1.72814957
0.085,-0.591876686,-0.0966521826
0.0875,-0.560103127,0.227965925
0.09,0.646463836,0.822418357
0.0925,1.34632123,-0.555047292
0.095,1.55572595,-2.20636594
0.0975,0.0142354919,-1.74006765
0.1,-0.403415281,0.213056854
0.1025,0.404039179,1.18519555
0.105,1.49959208,0.536478079
0.1075,1.02526002,-1.27625625
0.11,-0.232446253,-0.697462148
0.1125,-0.93983176,0.0559465977
0.115,-0.571808071,1.16102409
0.1175,0.450890212,0.676101748
0.12,0.876903127,-0.173740208
0.1225,-0.528191596,-0.673524012
0.125,-1.19222389,0.873864907
0.1275,-0.631969859,1.47106668
0.13,0.0701301367,1.3552553
0.1325,0.0630658823,0.354774679
0.135,-0.660583507,-0.516024965
0.1375,-1.14875216,0.469202219
0.14,-0.674557387,1.13720464
0.1425,0.520091669,0.916420919
0.145,0.85969033,-0.374888227
0.1475,0.232709714,-0.953168403
0.15,-0.933545022,-0.183085648
0.1525,-0.0375267068,0.323198554
0.155,1.03124822,1.21110689
0.1575,1.4566686,-0.663939238
0.16,0.424397532,-1.36870933
0.1625,-0.25814677,-1.28179303
0.165,0.0436939853,0.456982115
0.1675,0.796507929,0.29453717
0.17,1.44394199,-0.654239184
0.1725,0.144560703,-1.51998323
0.175,-0.746469355,-0.214763748
0.1775,-0.834366227,0.540303274
0.18,-0.297999278,1.14564139
0.1825,1.09769588,0.535328605
0.185,0.279180416,-0.802921606
0.1875,-1.01513785,-0.115551075
0.19,-1.44555084,1.2024295
0.1925,-0.157339984,1.38996665
0.195,0.319600576,0.463554987
0.1975,-0.152767654,-1.05142324
0.2,-0.836757413,0.096348975
0.2025,-1.56519139,0.617094838
0.205,-0.504157184,1.54092696
0.2075,0.975855071,0.27828367
0.21,0.442347853,-0.820200338
0.2125,0.00311979257,-1.17778996
0.215,-0.41203964,-0.232702613
0.2175,0.129027476,1.16041217
0.22,1.27501165,0.576493016
0.2225,1.00255366,-1.09053265
0.225,0.356200569,-1.32177088
0.2275,-0.192729001,-0.521549594
0.23,0.146313171,-0.363803593
0.2325,1.33886317,-0.271422347
0.235,0.934907729,-1.49092085
0.2375,-0.551542038,-1.3414812
0.24,-1.28930417,-0.32515566
0.2425,-1.13404081,0.556359184
0.245,0.133262589,0.555809652
0.2475,0.62816697,-0.0934075806
0.25,-0.683834596,-0.314739647
0.2525,-1.42049602,0.0012966154
0.255,-1.14545067,1.064927
0.2575,0.506298176,1.06533636
0.26,0.706003087,0.520291526
0.2625,0.141094372,-0.0541219538
0.265,-0.861613826,0.0674798447
0.2675,0.124221239,1.24061036
0.27,1.02100478,0.629574455
0.2725,1.78198122,-0.637462303
0.275,0.629210853,-1.44855818
0.2775,-0.261310019,-0.83452987
0.28,-0.45675274,0.195188455
0.2825,0.764971752,0.47991372
0.285,1.1120941,-0.801022117
0.2875,0.645931121,-1.23460145
0.29,-0.78741117,-0.984617167
0.2925,-1.30198495,0.933572974
0.295,-0.231884008,0.583401172
0.2975,0.461063007,0.00636103992
0.3,0.0361993354,-0.554775295
0.3025,-1.22411755,0.353936163
0.305,-1.50092943,1.2575278
0.3075,-0.271267972,1.75544955
0.31,0.635869309,0.658712954
0.3125,0.289521321,0.286793817
0.315,-0.51925604,-0.394953431
0.3175,-0.711608211,0.570511578
0.32,-0.0843586986,1.1309917
0.3225,1.07416614,1.04442997
0.325,1.17798923,-0.730494616
0.3275,0.112186301,-1.22597477
0.33,-0.176508864,-0.46738431
0.3325,0.167622645,0.538984154
0.335,1.19708339,0.218424463
0.3375,1.24125742,-1.07021897
0.34,0.152165144,-1.28670703
0.3425,-1.25775107,0.493505804
0.345,-0.92040995,0.574940092
0.3475,0.568766648,0.380293151
0.35,0.24745262,-0.646795232
0.3525,-0.421009448,-1.17500361
0.355,-1.44378443,0.185698698
0.3575,-1.25816749,0.936488969
0.36,-0.120198052,0.624735819
0.3625,1.22038929,0.32092982
0.365,0.0889066725,-0.455690309
0.3675,-0.709522983,0.201388614
0.37,-0.197141474,1.31796614
0.3725,0.370052137,0.479192139
0.375,1.81339018,-0.188860983
0.3775,0.842173344,-1.08085238
0.38,-0.377343962,-0.479661888
0.3825,-0.317329241,0.876219775
0.385,0.577946703,-0.0863877063
0.3875,0.645829256,-0.579887484
0.39,0.81413456,-1.25073686
0.3925,-0.949079281,-1.14056752
0.395,-1.34935828,-0.0445249049
0.3975,-0.382174746,1.47044377
0.4,0.847759063,0.248631067
0.4025,-0.162435485,-0.668604155
0.405,-1.43251545,-0.460420532
0.4075,-1.87403509,-0.0257143727
0.41,-0.484574864,1.58707511
0.4125,0.865636832,0.678455466
0.415,0.878914785,-0.96246425
0.4175,0.04632433,-0.645529439
0.42,-0.129327433,0.359318027
0.4225,0.532114868,0.573482336
0.425,1.3261874,0.825390906
0.4275,1.17562856,-1.16044926
0.43,0.193561169,-1.65383952
0.4325,-0.814578249,-0.597636869
0.435,-0.585078057,1.03676359
0.4375,0.293520757,0.218447152
0.44,0.857295118,-1.1421203
0.4425,-0.98186103,-2.18253687
0.445,-1.31362385,0.107242139
0.4475,-0.94474523,0.558674949
0.45,0.363589872,1.27740127
0.4525,0.671824011,0.0348505124
0.455,0.0543308824,0.538057071
0.4575,-0.674754295,0.327925501
0.46,-0.374615941,1.60445209
0.4625,1.15176272,0.727492667
0.465,1.59590885,0.126058351
0.4675,0.344147745,-0.910264109
0.47,-0.265451498,-0.385449392
0.4725,-0.483810901,-0.0844467674
0.475,0.721564461,1.31274548
0.4775,1.4092193,-0.961534456
0.48,-0.185898166,-1.59123575
0.4825,-0.808147021,-1.11653945
0.485,-0.689266258,0.508519833
0.4875,-0.344425618,0.845208527
0.49,0.0499133955,0.161390556
0.4925,0.170915606,-0.656092666
0.495,-1.46507751,-0.544375224
0.4975,-1.2712448,1.51393228
0.5,-0.0922262647,1.53574329
0.5025,1.06240568,0.766328338
0.505,0.886052989,-0.302456854
0.5075,0.159888301,-0.560597119
0.51,-0.235626507,0.733736902
0.5125,0.000480190927,1.4101413
0.515,1.39205093,-0.211526593
0.5175,0.864576215,-0.778817799
0.52,-0.564778471,-1.07863035
0.5225,-1.08092358,-0.732641337
0.525,-0.96967076,0.285767609
0.5275,0.0997139512,-0.214245995
0.53,0.0992842752,-1.63864359
0.5325,-0.756205782,-1.25843055
0.535,-1.45089955,-0.658180662
0.5375,-0.908568611,1.02020302
0.54,0.599243429,0.711049496
0.5425,0.910429754,-0.0333937384
0.545,0.19682705,-0.637104875
0.5475,-0.578511944,-0.434639743
0.55,-0.145306075,1.27962533
0.5525,0.857146716,0.149620898
0.555,1.2647887,-0.227646422
0.5575,0.546266335,-0.870419047
0.56,-0.646051508,-1.1299522
0.5625,-0.54017051,0.268851493
0.565,0.213646093,0.16354583
0.5675,0.112824015,-1.10771344
0.57,-0.150167521,-2.25971961
0.5725,-1.20310947,-1.16234218
0.575,-1.20615165,0.57665195
0.5775,0.0140134533,1.16995884
0.58,1.10457278,0.361262147
0.5825,0.844144816,-0.183063787
0.585,-0.394608063,-0.245057996
0.5875,-0.301073502,1.19596957
0.59,0.322970244,1.42764443
0.5925,1.7533324,0.972689709
0.595,0.881264673,-1.03507038
0.5975,-0.564671386,-0.498343084
0.6,-0.964330114,0.537140894
0.6025,-0.641754347,-0.03528346
0.605,0.456612073,-0.174579325
0.6075,-0.00096664921,-1.0009623
0.61,-0.644913865,-1.45165243
0.6125,-1.57094268,0.0575664734
0.615,-0.41090179,1.30678394
0.6175,1.07330034,1.37547867
0.62,1.1158511,-0.530433637
0.6225,-0.349542256,-0.206212836
0.625,-0.174812635,-0.171659236
0.6275,0.225990737,1.77982829
0.63,1.29165593,0.709728081
0.6325,1.42554222,-0.634438998
0.635,0.300766295,-1.03407481
0.6375,-1.35479388,-1.09625499
0.64,-0.755848372,0.253297749
0.6425,0.127189012,0.221143644
0.645,0.261865103,-0.332438501
0.6475,-0.390564186,-2.04612773
0.65,-1.07967,-0.666400216
0.6525,-0.739946905,0.922030914
0.655,0.318184237,1.13910457
0.6575,0.999378754,-0.645160237
0.66,0.565930715,0.609446024
0.6625,-0.201516476,0.163846404
0.665,-0.339689583,1.82956664
0.6675,1.18272478,1.04699456
0.67,1.21449542,0.581013567
0.6725,0.250820649,-0.813435069
0.675,-1.0295982,-0.70152614
0.6775,-0.83529461,-0.313186899
0.68,-0.562364141,0.0985456647
0.6825,0.824192939,-0.17147607
0.685,-0.534138342,-0.865516259
0.6875,-0.79181479,-0.115959203
0.69,-0.444869192,0.338187087
0.6925,0.0576266432,0.95787499
0.695,1.67087764,0.757209465
0.6975,1.12102013,0.128130544
0.7,0.212571422,-0.434125079
0.7025,-0.759134373,0.9401321
0.705,0.399625626,0.999012628
0.7075,0.871898261,0.143365803
0.71,0.121628845,-1.45993724
0.7125,-0.617155984,-0.537878771
0.715,-1.87557764,-0.808258936
0.7175,-1.27368175,1.04883978
0.72,0.208837853,-0.196074247
0.7225,0.619045092,-0.489559565
0.725,-0.0581932247,-0.174304932
0.7275,-0.979786102,0.220218128
0.73,0.16320427,1.22524967
0.7325,1.28836553,0.808021343
0.735,1.39925185,-0.0715068476
0.7375,0.560408874,-0.752159845
0.74,-1.35555804,0.456851089
0.7425,-0.269623786,0.486077397
0.745,0.0664427482,-0.0597796887
0.7475,0.179579452,-0.537091908
0.75,-0.400055519,-1.50323527
0.7525,-1.20057114,-1.84271379
0.755,-0.700889473,-0.211632634
0.7575,0.55647661,0.832359346
0.76,0.531898565,-0.181254431
0.7625,0.322593016,-0.946354485
0.765,-0.0961825526,0.341804812
0.7675,-0.153029929,0.689048297
0.77,0.871864817,1.90464101
0.7725,1.4191105,0.30059393
0.775,0.457637399,-1.51463314
0.7775,-1.15492215,-0.208986652
0.78,-1.80620457,0.00897545957
0.7825,-0.116253952,-0.050065581
0.785,0.590459123,-0.573958806
0.7875,0.232971722,-1.74979375
0.79,-0.759817198,-0.540172931
0.7925,-0.502891699,0.369440162
0.795,0.69518863,0.100897695
0.7975,1.11660641,0.412624599
0.8,1.38425288,-0.343855677
0.8025,-0.573268245,-0.122967307
0.805,-0.631673211,0.764578082
0.8075,-0.00136054081,1.72268299
0.81,0.500216014,1.2008909
0.8125,-0.220474713,-0.849901248
0.815,-1.10686302,-1.86911031
0.8175,-1.75659179,-0.131288216
0.82,-0.366082351,0.459076446
0.8225,0.948088092,0.245581823
0.825,0.997225061,-0.733624898
0.8275,0.173845181,-0.605474644
0.83,-0.669651798,0.954614448
0.8325,0.0509342648,1.29439283
0.835,1.52863682,1.52756972
0.8375,1.09088993,-0.225642307
0.84,-0.369882797,0.00525498789
0.8425,-0.985519995,-0.148814562
0.845,-0.898704585,0.0814834727
0.8475,0.246210144,0.0589211888
0.85,0.773087919,-1.53325925
0.8525,-0.361469154,-2.30888056
0.855,-0.733574869,-0.121350116
0.8575,-0.277310039,1.30545138
0.86,1.1911568,1.10575357
0.8625,0.914769677,0.24323195
0.865,0.558502714,-1.68514069
0.8675,-0.53518498,-0.69539362
0.87,-1.03422854,1.20031208
0.8725,-0.0549622626,1.17744126
0.875,0.627833199,-0.0408675744
0.8775,-0.465181469,-1.21263239
0.88,-1.30024932,-1.10719489
0.8825,-1.03422929,0.490622266
0.885,0.183334204,1.2010617
0.8875,1.42283808,0.0371048517
0.89,1.08212832,-0.218465556
0.8925,0.193108457,-0.0772876441
0.895,-0.820561851,1.43661396
0.8975,0.341918986,1.19551816
0.9,0.578245683,0.509358247
0.9025,-0.0489958318,-0.278219935
0.905,-1.01218187,-1.06403626
0.9075,-1.43224385,-0.701739788
0.91,-0.598674946,0.763736395
0.9125,0.67471491,-0.386091091
0.915,0.189752496,-1.16316102
0.9175,0.106578314,-1.0864458
0.92,-0.558008001,-0.0347704525
0.9225,0.683397411,1.31791093
0.925,1.41152014,1.1948783
0.9275,0.951361123,-0.546295031
0.93,-0.112765188,-0.883149998
0.9325,-1.38893705,0.808009404
0.935,-1.17202549,0.540531693
0.9375,-0.0687193053,-0.117098336
0.94,0.312241119,-1.47541024
0.9425,-0.307135019,-1.58069629
0.945,-0.67486606,-0.70707617
0.9475,-0.214369123,0.795243224
0.95,1.44615335,-0.590583936
0.9525,1.92486116,-0.309889748
0.955,0.529216658,-0.991068998
0.9575,-0.996960302,1.04090943
0.96,-1.20874599,1.91988643
0.9625,0.431193864,-0.176758688
0.965,0.45789309,-0.218960778
0.9675,-0.234592094,-1.53836532
0.97,-1.32123709,-0.794684236
0.9725,-0.728919455,-0.13962055
0.975,0.620246766,0.0993320984
0.9775,1.53330012,-0.0900406996
0.98,1.03975605,-0.377717398
0.9825,-0.285545403,0.421192655
0.985,-1.18896835,2.0003826
0.9875,0.141584891,2.05344718
0.99,0.143379158,0.828106884
0.9925,-0.386162435,-0.671288463
0.995,-0.776004485,-1.28040409
0.9975,-1.08319243,0.528350043
1,-0.267462064,1.20592459
1.0025,1.62363481,-0.0629988834
1.005,1.247806,-1.62849375
1.0075,-0.0971255917,-0.725085015
1.01,-0.676948697,0.640037073
1.0125,-0.147406307,1.47354381
1.015,0.897420172,1.4155846
1.0175,0.897624141,-0.0831415724
1.02,-1.31192442,-1.61454132
1.0225,-1.80461679,0.299578077
1.025,-0.849721432,0.859067095
1.0275,1.13539592,-0.0626622614
1.03,1.14708406,-0.809157847
1.0325,0.250392562,-0.659802561
1.035,-0.435062162,-0.552509303
1.0375,-0.0827626816,1.3189075
1.04,0.965270606,1.05315854
1.0425,0.704712929,0.19047933
1.045,-0.573190769,-0.795713171
1.0475,-1.66846195,-0.438028163
1.05,-1.08600839,1.21196371
1.0525,0.313679642,0.634952992
1.055,1.10540005,-1.19814784
1.0575,0.482787015,-1.46565109
1.06,-0.596932469,-0.755811047
1.0625,-0.231146218,0.865775091
1.065,0.979617844,0.803548874
1.0675,1.00812548,0.262589802
1.07,-0.195347988,-0.288228292
1.0725,-1.39052846,0.0438560222
1.075,-1.40875062,1.43268547
1.0775,-0.133454518,0.787372695
1.08,1.13099912,-0.595873632
1.0825,0.629269104,-1.53837394
1.085,-0.471761089,-1.17613854
1.0875,0.172433041,0.68289141
1.09,0.933730052,0.821786086
1.0925,0.965039847,0.0421330485
1.095,0.704023904,-0.433840337
1.0975,-0.698066124,-0.400203127
1.1,-1.73680167,0.319754329
1.1025,-0.420442577,0.902379797
1.105,0.856586595,0.0727681406
1.1075,0.554730065,-1.7376861
1.11,-0.248020485,-1.75770028
1.1125,-0.823339742,0.192107625
1.115,0.191673744,1.01931417
1.1175,1.15324979,0.557036946
1.12,1.01677897,-0.769330625
1.1225,-0.833874317,-0.23122138
1.125,-1.74858355,0.65708319
1.1275,-0.787444655,1.41682922
1.13,0.46776033,1.15668998
1.1325,0.523343001,-0.718840592
1.135,0.152236298,-1.38088334
1.1375,-0.0766154111,-0.25061577
1.14,0.205391739,0.82123899
1.1425,0.928368025,0.372298888
1.145,0.824654876,-0.469561862
1.1475,-0.417716962,-1.26762042
1.15,-1.57019403,0.202281579
1.1525,-0.822464127,1.12894753
1.155,-0.0727389383,1.35944289
1.1575,1.16192044,-0.760455631
1.16,0.286621965,-1.16898933
1.1625,-0.117588336,-0.867191509
1.165,0.103189096,0.713202143
1.1675,0.992408594,0.376262217
1.17,1.05326218,-0.193046514
1.1725,-0.000220037983,-0.358268538
1.175,-1.53484194,0.344463265
1.1775,-1.13979961,1.23030036
1.18,-0.212335406,0.998882558
1.1825,0.862918181,-0.258273168
1.185,0.702990176,-1.67540579
1.1875,-0.091744749,-0.867764184
1.19,-0.260638063,-0.0721704457
1.1925,0.583999692,0.94122353
1.195,1.19409183,-0.341469529
1.1975,0.109691294,-0.0960687582
1.2,-1.3454328,0.177665048
1.2025,-1.45165762,0.462366578
1.205,-0.644626909,1.39086465
1.2075,0.809972102,0.395117032
1.21,1.02762591,-1.17266579
1.2125,-0.00566983504,-0.916464665
1.215,-0.519295741,-0.174023896
1.2175,0.403890563,1.00979993
1.22,1.33864662,0.500373989
1.2225,0.535443419,-0.0541360884
1.225,-0.913397468,0.166619147
1.2275,-1.5048986,0.686040847
1.23,-0.368651588,1.05214594
1.2325,0.922718297,0.117481259
1.235,1.38041949,-1.20953181
1.2375,0.510961842,-1.39659715
1.24,-0.19631069,-0.753890744
1.2425,-0.19529827,0.957361037
1.245,0.368896763,0.751212666
1.2475,0.398977373,-0.631732755
1.25,-1.07089178,-1.07863001
1.2525,-1.66859006,0.202120371
1.255,-0.790344101,1.1926128
1.2575,0.782269219,0.410750152
1.26,1.71925068,-0.883289426
1.2625,0.80822883,-1.94599154
1.265,-0.300691802,-0.794470427
1.2675,-0.940372377,1.49584312
1.27,0.299195032,1.29768898
1.2725,0.543611804,0.381512489
1.275,-0.0857729958,-0.319879193
1.2775,-0.753941929,0.334729751
1.28,-0.934471954,0.316384967
1.2825,0.988596917,0.611261806
1.285,1.48247709,-1.53558011
1.2875,1.31061155,-1.69022903
1.29,-0.44929694,-0.824742104
1.2925,-1.21636436,0.525679876
1.295,-0.539942199,1.70441366
1.2975,0.529077279,0.874099263
1.3,0.420342816,-0.682912708
1.3025,-0.883958824,-0.858500632
1.305,-0.598507077,0.627680043
1.3075,0.354231449,0.874099158
1.31,1.18434239,-0.13936514
1.3125,1.03864269,-0.974128342
1.315,-0.616282569,-0.978819887
1.3175,-1.24150954,0.836376473
1.32,-1.22614767,1.23255225
1.3225,0.789606232,1.43130228
1.325,0.890392881,-0.177097366
1.3275,0.303674691,-1.16840106
1.33,-0.479626214,-0.606093031
1.3325,0.306720559,0.589845805
1.335,0.855367261,0.434551541
1.3375,1.13595696,-0.205024295
1.34,-0.562871254,-0.226948799
1.3425,-1.46044665,0.07138308
1.345,-1.46051659,0.51787936
1.3475,-0.113097766,0.768528223
1.35,1.31006914,-0.20344609
1.3525,0.535721422,-1.1134251
1.355,-0.385745305,-1.1853769
1.3575,-0.290426463,0.51481769
1.36,0.431601906,0.585179274
1.3625,0.835154219,0.960496676
1.365,-0.433568466,-0.297494065
1.3675,-1.55146306,0.546433988
1.37,-0.773655964,0.641481666
1.3725,0.103170761,1.33648047
1.375,1.25256003,-0.405014558
1.3775,1.1462439,-1.90801001
1.38,-0.814768792,-1.07493834
1.3825,-0.607364196,-0.448204804
1.385,-0.0705655614,1.3467083
1.3875,0.614791829,0.503634717
1.39,0.141197719,-0.258903033
1.3925,-0.964401768,-0.00454533064
1.395,-0.294963359,0.410890382
1.3975,0.565144177,1.03058142
1.4,1.26735395,-0.589801406
1.4025,0.539263268,-1.9449519
1.405,-0.613465899,-0.963017318
1.4075,-1.44124408,0.643587035
1.41,-1.07542657,1.22914712
1.4125,0.353996076,0.787606778
1.415,0.33225869,-1.00730192
1.4175,0.0673921884,-0.444693712
1.42,-0.549828067,0.667092674
1.4225,0.146747117,0.380119197
1.425,1.10748151,0.456617469
1.4275,0.603077774,-0.852968657
1.43,-0.687759152,-0.127716184
1.4325,-1.69077524,0.139321923
1.435,-0.498752066,0.794843703
1.4375,0.892330029,0.489163699
1.44,1.36142275,-0.95489252
1.4425,0.899262441,-1.52825419
1.445,-0.583889836,-0.629658348
1.4475,-0.940290386,-0.114746923
1.45,0.257311168,0.314388623
1.4525,0.179214838,-0.106741508
1.455,-0.132586445,-0.756750879
1.4575,-0.975270327,0.564087086
1.46,-0.332541331,0.925015931
1.4625,0.77679177,0.725238471
1.465,1.62850811,-0.561102626
1.4675,0.493371259,-1.64593638
1.47,-1.01322914,-0.291133926
1.4725,-1.24316252,0.752930678
1.475,-0.179735977,1.20438855
1.4775,0.909094722,1.10203046
1.48,0.635482836,-0.864891711
1.4825,-0.409573542,-0.789372979
1.485,-0.0518983322,-0.178432617
1.4875,0.409207873,0.115402228
1.49,0.731698667,-0.0437917139
1.4925,0.40384496,-0.898487009
1.495,-0.786052578,0.141240059
1.4975,-1.35185306,1.03639064
1.5,-0.069651629,1.93505136
1.5025,1.59386297,0.723346268
1.505,1.20149601,-1.01082155
1.5075,0.425837569,-1.38335216
1.51,-0.784026114,0.0621828542
1.5125,-0.424110787,1.24863444
1.515,0.211711886,0.274183103
1.5175,0.300776625,-0.708731999
1.52,-0.534489948,-0.0369732767
1.5225,-1.04755004,0.22629646
1.525,0.327937335,0.470504434
1.5275,1.26422496,0.761498712
1.53,1.01409998,-1.28252361
1.5325,-0.33469988,-1.66161921
1.535,-1.35913092,-0.588459826
1.5375,-0.71406599,1.34262836
1.54,0.507991293,1.50720135
1.5425,0.915542909,0.359043383
1.545,0.554596083,-0.853589942
1.5475,0.342041294,-0.696015738
1.55,-0.586759433,0.471972419
1.5525,0.157708049,0.623274279
1.555,0.697937031,-0.425286128
1.5575,-0.466524636,-0.808300362
1.56,-1.11889436,0.563980133
1.5625,-0.543787997,1.64019472
1.565,1.03240083,0.959423516
1.5675,1.5547262,-0.0894845841
1.57,0.722827113,-1.35689391
1.5725,-0.96588674,-0.881430237
1.575,-1.00410579,0.663524591
1.5775,-0.192354897,0.927526886
1.58,0.633957566,-0.0460100174
1.5825,0.522358099,0.258808558
1.585,-0.46482695,-0.226316142
1.5875,-0.550789723,0.276847285
1.59,0.498862742,0.891134384
1.5925,0.638088149,-0.669283718
1.595,0.0106271998,-0.991094676
1.5975,-1.03166739,-0.227769835
1.6,-1.11630702,1.14183311
1.6025,-0.0785629248,1.15262052
1.605,1.80102976,0.123409789
1.6075,0.896295746,-0.797333645
1.61,-0.149815831,-0.994995706
1.6125,-1.24998228,-0.353913473
1.615,-0.800851556,0.779021482
1.6175,0.430136938,1.00087733
1.62,0.60392865,-0.471401985
1.6225,-0.119078163,-0.59730433
1.625,-0.236799758,0.498524565
1.6275,-0.0421066157,0.851323481
1.63,0.957406853,-0.509654884
1.6325,0.775489773,-1.30350385
1.635,-0.670694696,-0.967287369
1.6375,-1.01748569,-0.154758872
1.64,-0.469269659,1.53396374
1.6425,0.776310376,0.725250688
1.645,1.33266542,-0.580457769
1.6475,0.559491903,-1.26989836
1.65,-0.825837454,-0.601574188
1.6525,-0.779367979,0.746701151
1.655,0.0298690344,0.655322053
1.6575,0.76602137,-0.0311949644
1.66,0.136569786,-0.270625021
1.6625,-0.658800971,-0.0754227487
1.665,-0.216444765,1.20715407
1.6675,0.540206694,0.618584262
1.67,0.692262821,-1.14721641
1.6725,-0.00422623732,-0.867368751
1.675,-1.53958058,-0.909347416
1.6775,-1.30954217,1.27547312
1.68,0.487631875,1.35726229
1.6825,1.83764736,1.06023356
1.685,1.69687927,-1.08818082
1.6875,-0.418311068,-0.175794019
1.69,-1.52136431,0.356282908
1.6925,-0.447489962,0.92146897
1.695,0.43020549,0.442655593
1.6975,0.293297324,-0.450062558
1.7,-0.257839877,-0.366848888
1.7025,-0.630796436,0.211945898
1.705,0.473892205,0.326728493
1.7075,0.775902874,-0.470780079
1.71,0.242361566,-1.63419941
1.7125,-1.01989635,-0.992315308
1.715,-1.40753677,0.772894247
1.7175,-0.510109279,1.6752301
1.72,1.24006189,1.5727031
1.7225,1.40438533,0.133489535
1.725,-0.113866432,-1.5711205
1.7275,-1.39168201,-0.172766427
1.73,-0.858600327,0.589588815
1.7325,-0.012860828,0.499278199
1.735,0.847954446,-0.0766392105
1.7375,0.613997358,-0.765024294
1.74,-0.373019352,0.362642878
1.7425,0.0203970662,0.693004416
1.745,0.802646621,-0.568688262
1.7475,0.806340365,-0.852854644
1.75,-0.163722261,-1.45909215
1.7525,-1.26141151,-0.614141964
1.755,-0.871970216,1.01816395
1.7575,0.90261632,1.21786941
1.76,1.3690572,0.028000775
1.7625,0.405073082,-1.42106231
1.765,-1.21884898,-0.795683269
1.7675,-1.20002552,-0.0319254852
1.77,-0.327618246,0.998266425
1.7725,1.06529608,0.810259085
1.775,0.801746762,0.0118237051
1.7775,-0.46709409,0.223446043
1.78,-0.517633545,0.972103177
1.7825,-0.0690486668,0.715900244
1.785,0.389457779,-0.512674665
1.7875,0.334577992,-1.09275234
1.79,-0.646293493,-0.851583239
1.7925,-0.955831714,0.433334378
1.795,0.369757657,1.17518314
1.7975,1.54266599,0.0741557376
1.8,1.1986516,-1.76477406
1.8025,-1.13681561,-0.608307926
1.805,-1.1209291,-0.2228698
1.8075,-0.115071778,1.13915486
1.81,0.386076552,1.44591072
1.8125,1.30116963,-1.08092597
1.815,-0.285525535,-0.533047175
1.8175,-1.45747378,0.311522081
1.82,-0.63969027,0.436016393
1.8225,-0.0945096795,0.568131519
1.825,0.10326019,-0.608716842
1.8275,-0.156425656,-1.08673567
1.83,-0.852497991,0.430759631
1.8325,0.486446108,1.46219477
1.835,1.14888795,0.818667831
1.8375,0.862992152,-1.66033237
1.84,-0.693460534,-1.21270632
1.8425,-1.48841635,0.141489886
1.845,-0.8673536,0.156353963
1.8475,1.00515903,1.25182221
1.85,1.58946485,-0.802277444
1.8525,0.185434257,-1.3803331
1.855,-1.02439785,-0.429755462
1.8575,-1.32462776,-0.630104444
1.86,-0.354044069,0.0216837248
1.8625,0.579763623,0.0338307287
1.865,0.861898464,-0.543829922
1.8675,-0.292536782,0.5677266
1.87,-0.429799067,1.44929202
1.8725,0.0489943299,0.381613943
1.875,0.605903048,-0.868148918
1.8775,-0.205545727,-1.37936046
1.88,-0.714486536,-1.08416732
1.8825,-0.416804299,0.726510855
1.885,0.59681983,1.94805581
1.8875,1.3148829,0.308001243
1.89,0.691953323,-0.912097462
1.8925,-0.915424362,-1.46276661
1.895,-1.65367432,-0.424511009
1.8975,-0.224029132,0.537788146
1.9,1.56410683,0.470084813
1.9025,0.99971863,-0.693119766
1.905,-0.272160513,-0.304506787
1.9075,-1.82145606,-0.14482258
1.91,-0.546152524,0.075964676
1.9125,0.03846158,-0.143374667
1.915,0.858867131,-0.640294423
1.9175,-0.195461999,-0.572567377
1.92,-0.517575971,0.697413824
1.9225,-0.0223317256,1.22655166
1.925,1.00663633,0.665021164
1.9275,0.385171253,-0.750995322
1.93,-0.727239832,-1.97703829
1.9325,-1.19776112,0.14024718
1.935,0.573668095,1.85575062
1.9375,1.50040252,0.878720764
1.94,1.07019525,-0.137062822
1.9425,-0.674931681,-1.53102729
1.945,-1.40060846,-0.807049392
1.9475,-0.704631134,0.321947697
1.95,0.598814514,0.633997995
1.9525,1.36247627,-0.115159303
1.955,0.605727199,-0.614544516
1.9575,-0.679495806,-0.0728259496
1.96,-0.834046745,1.00317894
1.9625,0.124391401,0.91879668
1.965,0.881007804,-1.05675376
1.9675,0.273771346,-1.07788549
1.97,-0.387379703,0.600699477
1.9725,-0.137112162,1.79867967
1.975,0.239552531,0.668721869
1.9775,0.302704553,-0.677577852
1.98,-0.609899303,-1.95123804
1.9825,-1.15047177,-0.810905938
1.985,-0.571838225,0.632024973
1.9875,0.596950939,1.86448199
1.99,1.44805807,0.270637237
1.9925,0.421701911,-1.42011691
1.995,-0.889169476,-0.391869976
1.9975,-1.36381428,0.109787024
2,0.127166321,1.0768917
2.0025,1.08188527,0.261737581
2.005,1.22873805,-0.68249429
2.0075,-0.0835492318,0.388107977
2.01,-1.17394632,0.10684203
2.0125,-0.660451282,-0.0863833901
2.015,0.963336834,-1.24175994
2.0175,0.768950625,-1.46520629
2.02,-0.203073147,-0.378800833
2.0225,-0.447539324,0.602750968
2.025,-0.0005129656,1.45392814
2.0275,0.455396024,0.359417969
2.03,0.537723432,-1.2402943
2.0325,-0.466645,-1.18488092
2.035,-0.685730383,0.150330495
2.0375,-0.199078241,1.23508779
2.04,1.36756598,1.2100326
2.0425,0.397853416,-0.237927803
2.045,-0.6547693,-1.56252221
2.0475,-1.20540499,-0.00860603845
2.05,-0.430819834,1.34375866
2.0525,1.24556799,1.57794529
2.055,1.58592073,0.0498234168
2.0575,-0.122201272,-1.07273935
2.06,-1.6105506,-0.115549233
2.0625,-1.29861867,0.611367797
2.065,0.142389414,-0.00627286264
2.0675,1.2059448,-0.15134625
2.07,1.05465182,-0.799633776
2.0725,-0.714242254,-0.470398633
2.075,-1.37473199,1.76128703
2.0775,-0.635550344,-0.125240285
2.08,0.612965903,-0.571655348
2.0825,0.761499355,-1.33218751
2.085,-0.176986288,-0.461690915
2.0875,-0.357290599,1.04264066
2.09,-0.137612639,1.63355649
2.0925,0.155531697,-0.277972814
2.095,0.12293255,-1.4908964
2.0975,-0.697830421,-0.981619456
2.1,-0.765910679,0.606158163
2.1025,0.331941261,1.21867829
2.105,0.916099635,0.471969494
2.1075,0.240671917,-0.237817985
2.11,-0.961939935,-1.87438847
2.1125,-1.50096949,-0.381025779
2.115,-0.31133752,0.896149796
2.1175,1.24465559,0.526191924
2.12,0.952185014,-0.170783266
2.1225,-0.406988817,0.273570198
2.125,-1.4348323,-0.265352631
2.1275,-0.602531742,0.0956433564
2.13,0.590082662,0.0200984035
2.1325,1.04760159,-0.359760927
2.135,0.195746253,-0.630859222
2.1375,-0.879681988,1.09110691
2.14,-0.770196338,1.35086737
2.1425,0.0305473773,0.502158253
2.145,0.433848745,-0.668426077
2.1475,0.539702846,-1.43648257
2.15,-0.257262877,-0.186453428
2.1525,-0.801204169,1.1085236
2.155,0.326764872,0.988925042
2.1575,0.194498868,-0.392199047
2.16,-0.0587469663,-1.24069283
2.1625,-0.882801961,-0.858567866
2.165,-0.100084141,0.356934307
2.1675,0.585478523,1.33772151
2.17,0.57102653,0.238892854
2.1725,-0.404441596,-1.24320616
2.175,-1.4209972,-0.605709819
2.1775,-0.392598652,0.00241615611
2.18,0.463034371,0.337060165
2.1825,1.22144762,0.488916368
2.185,0.44967959,-0.460020357
2.1875,-0.791240133,-0.928052744
2.19,-1.91651003,-0.381036383
2.1925,0.233564081,0.068907184
2.195,1.2118254,-0.396781736
2.1975,0.89228996,-1.08843305
2.2,-0.644618401,-0.256633581
2.2025,-1.54256103,0.69269907
2.205,-0.532668566,0.214315808
2.2075,1.02794271,-0.199571643
2.21,1.23996992,-1.81613194
2.2125,-0.083728387,-0.612847747
2.215,-0.683188262,0.103661861
2.2175,-1.03930016,0.925178274
2.22,0.227590727,0.735326227
2.2225,0.263075996,-0.74016688
2.225,0.231281709,-2.33065793
2.2275,0.368758448,0.763081371
2.23,0.143204997,1.6155147
2.2325,0.642653032,0.992726396
2.235,0.78030019,-0.533880482
2.2375,0.0146341066,-1.92237878
2.24,-0.314848756,-0.322214912
2.2425,0.107567543,1.1395044
2.245,0.970223831,1.43874879
2.2475,0.761569226,-0.377609662
2.25,-0.501539449,-0.962600436
2.2525,-1.21053171,-0.878542393
2.255,0.268300139,0.307446896
2.2575,0.996535032,0.199961085
2.26,0.84113553,0.0262186185
2.2625,-0.144722901,0.773479943
2.265,-1.34968331,-0.457888936
2.2675,-0.701733792,1.18644122
2.27,0.647548288,0.625843912
2.2725,1.25407879,-0.284830911
2.275,0.583789897,-0.115942004
2.2775,-1.04216554,0.0338363919
2.28,-1.45344659,1.20310606
2.2825,-0.0308316524,0.48566693
2.285,1.33566698,0.266938691
2.2875,1.05268873,-1.64894565
2.29,-0.369247691,-0.409767306
2.2925,-1.27545885,1.32804102
2.295,-0.736011548,1.35984311
2.2975,0.376819699,0.288995345
2.3,0.626905725,-1.23453172
2.3025,-0.219198712,-0.848671865
2.305,-0.594210092,1.00512247
2.3075,-0.739586648,0.936098916
2.31,0.696033928,0.713033102
2.3125,0.418761903,-1.46697466
2.315,-0.0629848213,-1.38407457
2.3175,-0.705267006,0.13389508
2.32,-0.325570441,1.91379754
2.3225,0.250574819,1.08590946
2.325,0.268289929,0.0496251155
2.3275,-0.742489947,-1.01687115
2.33,-0.745553909,-0.285931634
2.3325,0.404377714,0.208245446
2.335,1.27164537,0.814692961
2.3375,0.483253633,-0.345756427
2.34,-0.726045675,0.0304385302
2.3425,-1.43605137,-0.725819213
2.345,-0.587067942,1.17738739
2.3475,0.818153037,0.334931023
2.35,1.08388522,-0.402384813
2.3525,-0.525802505,-0.759678636
2.355,-1.70826637,-0.270020551
2.3575,-0.582231795,-0.158509755
2.36,0.869161989,0.87610099
2.3625,1.31762655,-0.647582253
2.365,0.513767453,-0.939746224
2.3675,-0.815487312,0.689904538
2.37,-1.41476312,0.982052382
2.3725,0.53474725,0.227004444
2.375,1.77193056,-0.375409044
2.3775,0.869320926,-1.04762137
2.38,-0.993658364,-0.136642527
2.3825,-1.21583194,1.0174388
2.385,-0.11655516,0.953380213
2.3875,0.760943434,-0.882542073
2.39,1.02652195,-1.6411478
2.3925,-0.572221312,-0.780928738
2.395,-1.11779876,0.487026559
2.3975,-0.518974483,1.26453143
2.4,0.830129962,0.630184681
2.4025,1.22261026,-0.782423155
2.405,-0.0229921902,-1.80735257
2.4075,-0.739504116,0.622993751
2.41,-0.0124323485,1.60779179
2.4125,0.641901532,1.21798674
2.415,0.156277579,-1.23405401
2.4175,0.0654335864,-1.46949902
2.42,-0.613083566,0.135092918
2.4225,-0.0822750449,0.708118452
2.425,0.518464187,1.396469
2.4275,0.464405176,-0.0828243073
2.43,0.235611153,-0.963559382
2.4325,-0.643558676,-0.284985482
2.435,0.25721938,0.836591275
2.4375,0.548459108,0.952762874
2.44,0.232379005,1.08157459
2.4425,-0.554308044,-0.747669974
2.445,-0.901272756,0.207178358
2.4475,0.0511658543,0.457399274
2.45,1.03422141,0.580535041
2.4525,1.01818309,-0.234728976
2.455,-0.545400069,-0.60404318
2.4575,-1.05584836,-0.192670267
2.46,-0.107162907,0.33765347
2.4625,0.815169851,0.854909627
2.465,1.07432337,0.280688168
2.4675,-0.281729241,-0.650167803
2.47,-1.39892883,0.208213911
2.4725,-0.719266031,0.746826421
2.475,0.7977612,0.225599062
2.4775,0.890060889,-0.583497129
2.48,-0.302253261,-0.89542422
2.4825,-1.14147172,0.406543807
2.485,-0.80686281,0.846272576
2.4875,0.340325605,1.19175117
2.49,1.56276787,-0.503261747
2.4925,0.775723376,-1.06700808
2.495,-0.975466819,-0.660892873
2.4975,-1.45048877,0.804100609
"""]
if __name__ == "__main__":
    main()
