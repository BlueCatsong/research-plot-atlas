"""时频脊线追踪图  /  Spectrogram ridge   ·   spectrogram_ridge
提取各时间窗的最大能量频点，叠加在短时频谱上
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_spectrogram_ridge.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  上扫频   /   mist   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  下扫频   /   tide   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  非线性扫频   /   wash   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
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
        "name": "上扫频",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "mist",
        "rows": 1000,
        "cols": 3,
        "seed": 723875952,
    },
    {
        "name": "下扫频",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "tide",
        "rows": 1000,
        "cols": 3,
        "seed": 841755082,
    },
    {
        "name": "非线性扫频",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "wash",
        "rows": 1000,
        "cols": 3,
        "seed": 1160452444,
    },
]
KEY = "spectrogram_ridge"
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
0,-0.0407852307,0.769355548
0.0025,0.354896164,-0.761126937
0.005,0.312499334,-0.996367493
0.0075,0.698151493,-0.480006999
0.01,1.20432405,1.24872669
0.0125,1.29024292,0.443177141
0.015,0.965672989,-0.4005681
0.0175,0.969090317,-0.061679154
0.02,0.844347191,0.517227521
0.0225,0.442017313,0.195091279
0.025,0.504844739,0.480817099
0.0275,0.239255688,1.78158888
0.03,0.136679838,1.50543195
0.0325,-0.115215322,1.75084648
0.035,-0.549579717,0.6760144
0.0375,-0.722151657,0.727324595
0.04,-1.12127213,1.08154312
0.0425,-1.23410451,0.553505473
0.045,-0.786563218,0.445157842
0.0475,-1.35846184,0.397419409
0.05,-0.859233276,-0.213920765
0.0525,-0.416311136,-1.00631314
0.055,-0.442523825,-0.42081492
0.0575,0.011349452,-1.63790775
0.06,0.290406096,-1.4589803
0.0625,0.231376632,-0.797278496
0.065,0.420925325,-1.333813
0.0675,0.893391295,-0.848566649
0.07,1.03427779,-1.10081503
0.0725,0.864769343,-0.505197755
0.075,1.12185018,-0.272659003
0.0775,0.969191616,0.498809081
0.08,1.07905933,0.402186332
0.0825,0.491546858,0.535773578
0.085,-0.0139677235,1.17579395
0.0875,-0.266635089,0.9286048
0.09,-0.127325523,0.888733966
0.0925,-0.829859917,0.79991282
0.095,-0.927382842,1.21092355
0.0975,-0.780133933,1.37768783
0.1,-1.02544382,0.492781417
0.1025,-0.860365535,-0.145984361
0.105,-0.638403711,0.0578240177
0.1075,-0.405016608,-0.0425559847
0.11,-0.0332637115,-0.561990721
0.1125,-0.132071839,-1.12652379
0.115,0.228492473,-0.751958279
0.1175,0.644825015,-0.921755738
0.12,0.897182041,-0.639045786
0.1225,0.858032741,-0.380086594
0.125,1.02031767,-0.115825175
0.1275,0.917876335,0.179072606
0.13,0.886089281,-0.216773155
0.1325,0.787438367,0.233566118
0.135,0.235685012,0.998167875
0.1375,-0.0322022333,0.738799567
0.14,-0.220492765,0.761705248
0.1425,-0.919674481,1.00175603
0.145,-0.884524478,0.375286653
0.1475,-0.880722454,1.11199135
0.15,-1.02192495,0.660338832
0.1525,-0.829538217,-0.263688873
0.155,-0.665987752,0.194175697
0.1575,-0.377124954,-0.205969975
0.16,-0.16873646,-0.602364674
0.1625,0.132175857,-1.17902196
0.165,0.535146476,-1.30513081
0.1675,0.694834801,-0.706898286
0.17,1.14760609,-0.533494489
0.1725,0.99313371,-0.51892774
0.175,1.02082564,-0.40084737
0.1775,0.869813057,-0.0767087096
0.18,0.481163525,0.472604425
0.1825,0.506947482,0.566473427
0.185,0.290384202,1.0577618
0.1875,-0.247329834,1.0934962
0.19,-0.603822451,1.20688905
0.1925,-0.861678183,0.947394687
0.195,-0.872276803,0.375476107
0.1975,-0.830156351,0.16021264
0.2,-0.472195656,0.18319046
0.2025,-0.72134263,0.678012784
0.205,-0.213979668,-0.635587638
0.2075,0.0792292962,-0.902071507
0.21,0.285946236,-1.20052849
0.2125,0.763702816,-1.04314099
0.215,0.572140343,-1.3120444
0.2175,1.05127385,-0.252726607
0.22,0.616545441,-0.722618631
0.2225,0.74411867,-0.556089243
0.225,0.928647991,-0.343790865
0.2275,0.21904867,0.136069244
0.23,-0.197540922,0.670003509
0.2325,-0.764931426,-0.00282333559
0.235,-0.727888771,1.02576605
0.2375,-1.07630221,0.631728625
0.24,-1.07749227,1.18584203
0.2425,-0.73220359,1.16945987
0.245,-0.477616626,0.866610914
0.2475,-0.304649609,-0.26080975
0.25,-0.11556003,-0.398832755
0.2525,0.418138215,-0.401842696
0.255,0.495864306,-1.10729983
0.2575,0.860577466,-1.38604763
0.26,1.13276093,-1.08722998
0.2625,1.30296146,-0.635087882
0.265,0.520106911,-0.249988287
0.2675,0.745054621,-0.513579005
0.27,0.254529776,-0.194349581
0.2725,-0.461643172,0.588450138
0.275,-1.00761304,0.50245536
0.2775,-0.916648249,1.35863351
0.28,-0.982173912,1.44818397
0.2825,-1.1856457,0.22148281
0.285,-1.0415075,0.782015625
0.2875,-0.297974109,-0.268504969
0.29,-0.0166780302,-0.434160442
0.2925,0.311866066,-0.836731051
0.295,0.711061552,-0.92138469
0.2975,0.774382581,-1.33776571
0.3,1.20564143,-1.64974468
0.3025,1.00813615,-1.20070702
0.305,0.511036316,0.0627024155
0.3075,0.604559706,0.206945579
0.31,-0.0760618626,0.155657753
0.3125,-0.433826909,0.628213247
0.315,-0.961326678,0.948048162
0.3175,-1.01150689,1.11010435
0.32,-1.27984686,0.818768463
0.3225,-0.839594219,0.309679342
0.325,-0.635338977,0.588654309
0.3275,-0.0515641241,-0.155220411
0.33,-0.0937216764,-0.437076869
0.3325,0.849835799,-1.38239742
0.335,0.778158475,-0.826174052
0.3375,1.11584145,-1.48719674
0.34,0.836807962,-1.15698023
0.3425,0.816328427,0.19077879
0.345,0.0959170595,-0.035707745
0.3475,-0.215969674,-0.17239156
0.35,-0.397296013,0.442166598
0.3525,-0.437444555,0.906220237
0.355,-1.05122492,1.41385058
0.3575,-1.12267593,0.77800076
0.36,-0.823665498,0.933816984
0.3625,-0.53361192,-0.218185375
0.365,-0.110516844,-0.0315145905
0.3675,0.313663747,-0.656355799
0.37,0.463235013,-0.869297492
0.3725,0.983757696,-1.36658126
0.375,1.00376394,-1.48866917
0.3775,0.7507901,-0.880748186
0.38,0.482157881,-0.502819101
0.3825,0.170335657,-0.267136946
0.385,-0.00576570502,0.0892243562
0.3875,-0.590812769,0.69093002
0.39,-0.594318826,1.53386013
0.3925,-0.952411489,1.35762097
0.395,-0.86211868,0.74324621
0.3975,-0.615341147,-0.0806809402
0.4,-0.380228046,-0.219673135
0.4025,0.0668181416,0.24167811
0.405,0.630294852,-0.453365539
0.4075,0.812167904,-0.705530503
0.41,1.04932204,-0.4283416
0.4125,0.906646369,-0.860400258
0.415,0.368833597,-1.01366286
0.4175,0.271594286,-0.466973125
0.42,-0.299849753,-0.102940824
0.4225,-0.495081855,0.316626988
0.425,-0.855127238,0.485087614
0.4275,-0.746589565,1.45211791
0.43,-0.634994925,0.3925794
0.4325,-0.578895545,-0.19418327
0.435,-0.0443007168,0.409703608
0.4375,0.275643337,-0.859759271
0.44,0.779132807,-0.588726012
0.4425,0.891391765,-1.0514864
0.445,1.07903299,-0.599951737
0.4475,0.57725597,-1.03531343
0.45,0.568887718,-0.543006921
0.4525,-0.164080709,0.31359962
0.455,-0.946568708,-0.173059602
0.4575,-0.96471957,1.09462503
0.46,-0.732707325,0.593442404
0.4625,-0.53260581,0.891553166
0.465,-0.325369713,0.0557810583
0.4675,-0.164154083,0.678846766
0.47,0.425452261,-0.556771629
0.4725,0.776090788,-1.43914866
0.475,0.941209523,-1.22988306
0.4775,1.11949782,-0.753645011
0.48,0.515666968,-0.760976777
0.4825,0.514268588,-0.368947858
0.485,-0.1941801,-0.3440216
0.4875,-0.366017282,0.17532505
0.49,-1.02195658,0.451697229
0.4925,-1.26280376,1.02217699
0.495,-0.894771559,1.39919552
0.4975,-0.563383133,0.691487659
0.5,-0.0639900439,-0.0839407578
0.5025,0.427535888,-0.0966236724
0.505,0.890856843,-0.429761578
0.5075,1.12461955,-1.0934552
0.51,1.12830706,-1.26820997
0.5125,0.503533437,-1.34441079
0.515,0.162140738,0.224769347
0.5175,-0.499264354,0.235610164
0.52,-0.770731005,0.179491949
0.5225,-0.755296511,1.03594768
0.525,-0.868253284,1.12087629
0.5275,-0.749729845,0.988043616
0.53,0.270271204,0.434646127
0.5325,0.158363226,0.443116994
0.535,0.586167621,-0.43831039
0.5375,0.958159395,-0.584347824
0.54,1.06831957,-0.0760063669
0.5425,0.664910051,-0.522947892
0.545,-0.0279581477,-1.15907583
0.5475,-0.095793197,-0.0889378766
0.55,-0.781117953,0.161946974
0.5525,-0.867386599,1.10724508
0.555,-0.772794056,0.544662236
0.5575,-0.387138866,0.599696896
0.56,-0.0730057681,0.863350651
0.5625,0.0450793951,0.554991652
0.565,0.818734871,-0.11679768
0.5675,0.828719116,-0.939723692
0.57,0.827627411,-1.42692228
0.5725,0.766222838,-0.462526084
0.575,-0.136175972,-0.205357155
0.5775,-0.477633711,-0.126620532
0.58,-0.738402264,0.234837247
0.5825,-1.34267505,1.02179568
0.585,-0.790657324,1.15466553
0.5875,-0.282631693,0.833245064
0.59,0.290660647,0.443331717
0.5925,0.577821539,-0.260366769
0.595,0.959494493,-0.6382548
0.5975,0.819196934,-0.694297324
0.6,0.756784429,-1.22780824
0.6025,0.0854709387,-1.02849958
0.605,-0.487675102,0.460249325
0.6075,-0.966493519,0.186275267
0.61,-1.09743881,0.499586873
0.6125,-1.05824683,0.834081
0.615,-0.722446763,0.497458546
0.6175,-0.490271802,0.606090046
0.62,0.339868737,0.526028849
0.6225,0.878392979,-0.378914813
0.625,0.994171147,-0.757759824
0.6275,0.849747656,-0.707756826
0.63,0.238784164,-1.13317798
0.6325,-0.176022795,-0.501458619
0.635,-0.760880126,-0.896271536
0.6375,-1.09609105,0.232138472
0.64,-0.688958059,0.944420513
0.6425,-0.542438161,1.51597706
0.645,0.055516498,1.21833166
0.6475,0.346883929,0.218312887
0.65,0.943090217,-0.113327999
0.6525,0.638149648,-0.327512243
0.655,0.632860445,-1.0943204
0.6575,0.505895885,0.0681314236
0.66,-0.0518521382,-0.548784581
0.6625,-0.899649605,-0.202073487
0.665,-0.948054631,0.608869358
0.6675,-0.586153936,0.686589887
0.67,-0.205429342,0.68771962
0.6725,-0.0971880748,0.613748662
0.675,0.58194831,0.466711506
0.6775,1.32247436,0.0950161946
0.68,1.42847344,-0.965770989
0.6825,0.994623311,-0.854668745
0.685,0.478128744,-0.824047131
0.6875,-0.376551765,-0.548614443
0.69,-0.677262098,0.310893796
0.6925,-1.06048564,0.571566684
0.695,-0.708022543,0.526259984
0.6975,-0.410854169,2.04629602
0.7,0.288780319,0.840726939
0.7025,0.670970326,0.665996084
0.705,0.885290011,-0.633660878
0.7075,0.821014475,-1.45627754
0.71,0.680326628,-0.886030641
0.7125,-0.181206919,-0.651738528
0.715,-0.813786393,0.212473823
0.7175,-0.877948178,0.691006536
0.72,-1.13876367,0.66564673
0.7225,-0.852042062,1.4251832
0.725,-0.113570045,0.975627666
0.7275,0.19273982,0.507663612
0.73,0.940342361,-0.320048049
0.7325,1.05572352,-1.17883831
0.735,0.448258183,-1.05407397
0.7375,0.0465015785,-0.947572413
0.74,-0.539272117,-0.665753856
0.7425,-1.06552584,0.173907195
0.745,-1.12995622,0.689532374
0.7475,-0.351174978,1.16094302
0.75,0.0299694475,0.759212962
0.7525,0.534929373,-0.0196085232
0.755,0.522422375,-0.330770548
0.7575,1.21990619,-0.465445009
0.76,0.603377585,-1.0481224
0.7625,-0.179242935,-1.01035088
0.765,-0.404215544,-0.279222738
0.7675,-0.904649836,0.132413815
0.77,-1.03118448,0.940279939
0.7725,-0.622588298,0.401408501
0.775,0.041143092,0.997677575
0.7775,0.343516827,1.1011333
0.78,0.94417635,-0.211032744
0.7825,1.15109293,-0.351488894
0.785,0.469730347,-1.25413308
0.7875,0.0507161242,-0.699307539
0.79,-0.776077379,-0.918744552
0.7925,-0.73417433,0.464000275
0.795,-0.752084401,0.0744649037
0.7975,-0.299388129,0.9861212
0.8,0.0628445317,1.4410295
0.8025,0.695969235,0.354163582
0.805,0.871582884,-0.178291951
0.8075,0.910788267,-0.994366561
0.81,-0.160427819,-0.843847553
0.8125,-0.647599458,-0.988959443
0.815,-0.919021089,-0.0984479208
0.8175,-0.897466389,-0.0581093985
0.82,-0.618116854,0.991143099
0.8225,-0.32338552,0.387905051
0.825,0.509534575,0.976309341
0.8275,1.16968654,-0.438690608
0.83,0.516753892,-0.625092471
0.8325,0.364286497,-0.923356734
0.835,-0.427558276,-1.09600127
0.8375,-0.464585839,-1.05004792
0.84,-1.1781396,-0.704233582
0.8425,-1.0132845,0.453517629
0.845,-0.706107323,1.33333584
0.8475,0.0873742298,0.323888846
0.85,0.970417049,0.492865919
0.8525,1.07180003,0.225673073
0.855,0.744931239,-0.431777064
0.8575,0.121060467,-1.1006476
0.86,-0.604500564,-1.62984447
0.8625,-1.29301652,-1.17890843
0.865,-0.815319574,-0.0711719136
0.8675,-0.547667434,0.391051616
0.87,0.322008222,0.800889424
0.8725,0.602592111,1.32342437
0.875,0.935174831,0.296087228
0.8775,1.04432416,0.0268541049
0.88,0.150542494,-0.778483851
0.8825,-0.358090231,-0.834508812
0.885,-1.07424457,-0.976830066
0.8875,-1.18537749,-0.134722191
0.89,-0.386147199,0.652485514
0.8925,0.18586031,1.09393331
0.895,1.17739547,1.22251683
0.8975,0.739730935,-0.450758172
0.9,0.825116589,-0.252236338
0.9025,0.226387286,-1.47316593
0.905,-0.0857179573,-0.996466728
0.9075,-0.947564994,-0.372782265
0.91,-1.17699751,-0.105994934
0.9125,-0.395259738,1.33433453
0.915,0.136787691,0.807975999
0.9175,0.553417045,0.827290343
0.92,0.925526885,0.14699799
0.9225,0.575019794,0.0826631044
0.925,0.170332988,-1.11955065
0.9275,-0.560639004,-0.700157831
0.93,-0.873195775,-0.376635196
0.9325,-0.977578782,0.799664727
0.935,-0.636972938,0.231584358
0.9375,0.419199218,1.01790198
0.94,0.943315436,0.674701337
0.9425,0.997877093,0.432770288
0.945,0.354775219,-0.851835308
0.9475,-0.193399733,-1.36708842
0.95,-0.535938817,-0.834091318
0.9525,-0.931869131,-0.911700782
0.955,-0.755237041,0.0132960423
0.9575,-0.0827886505,0.803500437
0.96,0.418791868,1.42121881
0.9625,1.12743642,0.0715797613
0.965,0.587258259,-0.38202478
0.9675,0.341191352,-0.537550989
0.97,-0.311344699,-0.697218031
0.9725,-0.737205754,-0.396864413
0.975,-0.698042279,0.283002562
0.9775,-0.366890533,0.561734863
0.98,0.270511681,1.11785211
0.9825,0.745852557,0.495453767
0.985,1.02646705,0.882735101
0.9875,0.470003814,-0.397094151
0.99,-0.243105531,-0.345302391
0.9925,-0.715788444,-0.458177846
0.995,-0.699993067,0.239606284
0.9975,-0.743311528,0.786315119
1,0.0352217808,0.937242334
1.0025,0.605808791,1.20311811
1.005,0.920409221,0.744091604
1.0075,0.972118576,-0.437713347
1.01,-0.242754953,-0.20129029
1.0125,-0.286604831,-0.798173956
1.015,-0.694010736,-1.01178619
1.0175,-0.925091016,0.295672696
1.02,-0.0344079453,1.15162407
1.0225,0.501451388,1.05156145
1.025,0.861660192,0.922918245
1.0275,0.848140963,0.0102611434
1.03,0.124204283,-0.166745276
1.0325,-0.68600018,-0.472641741
1.035,-1.10716192,-1.14516529
1.0375,-0.886584302,0.17333675
1.04,-0.242160404,0.58287311
1.0425,0.459986157,0.310761998
1.045,0.553186359,0.181797214
1.0475,0.859598391,-0.687872003
1.05,0.0969594953,-0.264969755
1.0525,-0.372745322,-0.344710775
1.055,-0.821477859,-0.441112499
1.0575,-1.00372793,0.0253362976
1.06,-0.529829873,0.427185806
1.0625,0.244919045,0.0799893742
1.065,0.943229485,0.995811112
1.0675,0.722724926,0.476031766
1.07,0.611372482,-0.471863103
1.0725,-0.237079125,-0.945381143
1.075,-1.06834394,-1.35032445
1.0775,-0.919665704,-0.714574306
1.08,-0.135987649,-0.12901189
1.0825,0.444240613,1.35827179
1.085,1.19480084,0.47618583
1.0875,0.813260401,0.398847949
1.09,0.59291387,-0.651221406
1.0925,-0.289083822,-1.00352616
1.095,-0.666066296,-1.61855645
1.0975,-0.860147185,-0.707880241
1.1,-0.118805731,0.192062729
1.1025,0.43863056,1.11495899
1.105,0.617426096,1.44697008
1.1075,0.799517142,0.967460261
1.11,0.392264011,-0.0341434137
1.1125,-0.545432226,-0.508976512
1.115,-0.866462875,-0.784979887
1.1175,-0.861084604,-0.146789008
1.12,0.0284929977,0.563249379
1.1225,0.765929217,0.952228245
1.125,1.13875242,0.84053536
1.1275,0.797566959,0.503565311
1.13,-0.323681569,-0.679562361
1.1325,-0.716894457,-0.731367783
1.135,-0.789972873,-0.721875646
1.1375,-0.76284921,-0.0626841969
1.14,0.102221543,0.619348519
1.1425,0.745193896,1.18268183
1.145,1.16892753,0.951539757
1.1475,0.44070717,-0.207234387
1.15,-0.286780792,-0.361871381
1.1525,-0.987292581,-0.929680141
1.155,-1.07968154,-0.800075221
1.1575,-0.470261205,-0.0360036068
1.16,0.559195487,1.6824284
1.1625,0.989434382,1.22368095
1.165,0.9531848,0.39573564
1.1675,0.1686516,-0.450176278
1.17,-0.538712872,-1.1934759
1.1725,-1.17995928,-0.699245778
1.175,-0.564937786,-0.326281931
1.1775,0.256601604,0.684006086
1.18,0.754345742,1.08859994
1.1825,0.954260458,0.699565165
1.185,0.6793533,0.0740459706
1.1875,-0.342140778,-0.894024031
1.19,-1.12007499,-1.22966018
1.1925,-0.700615806,-0.82980685
1.195,-0.0820067761,-0.0112376295
1.1975,0.741942173,0.400034177
1.2,1.34249608,0.830921062
1.2025,0.930725733,0.65932948
1.205,-0.0177757075,-0.229777111
1.2075,-0.928929899,-0.997330563
1.21,-0.891035544,-0.575944093
1.2125,-0.329253863,-0.0967327195
1.215,0.43562058,0.552429302
1.2175,1.06114216,1.31335268
1.22,0.667375762,0.896325173
1.2225,0.280019641,0.34175748
1.225,-0.240175103,-0.751768667
1.2275,-1.02317549,-1.1657045
1.23,-0.67283397,-0.284586918
1.2325,-0.0497215086,0.600786509
1.235,0.894395325,1.03588929
1.2375,1.10058908,0.55099061
1.24,0.235541157,0.778094428
1.2425,-0.483610093,-0.249369219
1.245,-1.00962204,-0.758361655
1.2475,-0.874016379,-0.879503841
1.25,-0.135586522,-0.478979279
1.2525,0.730522254,1.10744668
1.255,0.921066774,0.510618221
1.2575,0.439165447,-0.0712416959
1.26,-0.355991761,-0.178962422
1.2625,-1.3283628,-0.975604365
1.265,-0.812049801,-0.739817313
1.2675,0.0186762578,-0.221975182
1.27,0.947666319,1.02364194
1.2725,1.00410308,1.08842034
1.275,0.317913157,0.676919306
1.2775,-0.380588333,-0.561485756
1.28,-1.22906507,-1.61382823
1.2825,-0.973152791,-1.21467494
1.285,-0.00750696549,0.00435586278
1.2875,0.924880339,0.975238476
1.29,1.28882743,0.900463906
1.2925,0.241098291,-0.269210039
1.295,-0.233885385,-0.354509626
1.2975,-0.767585296,-1.80872426
1.3,-0.882955048,-1.14270801
1.3025,-0.100398115,-0.42396561
1.305,0.745634668,1.3135852
1.3075,0.675100013,1.26861079
1.31,0.117911287,0.59578019
1.3125,-0.128754644,0.213163609
1.315,-0.783433246,-1.41213828
1.3175,-0.55162155,-0.834295716
1.32,0.130359272,-0.39687546
1.3225,1.04103643,1.34658519
1.325,0.937282869,0.747929225
1.3275,0.54774615,-0.762132159
1.33,-0.274100956,0.0786057155
1.3325,-1.09800651,-1.15504838
1.335,-0.361685619,-1.11152253
1.3375,0.0417925827,0.606395066
1.34,0.792210466,1.30211949
1.3425,0.765728658,0.43431883
1.345,0.156677568,0.794949923
1.3475,-0.737426642,-0.484984547
1.35,-0.920957216,-1.00943988
1.3525,-0.443299972,-0.614834757
1.355,0.599099326,0.522460822
1.3575,0.991492771,0.788853256
1.36,0.836504501,0.622973082
1.3625,-0.0871552922,-0.778634216
1.365,-1.02462565,-0.805341027
1.3675,-1.31958669,-0.684110397
1.37,-0.346521302,-1.00432104
1.3725,0.623999682,0.700485141
1.375,1.22386387,1.29711659
1.3775,0.555854828,1.10571057
1.38,-0.162621609,-0.565275616
1.3825,-0.886190854,-0.691145193
1.385,-0.883975754,-1.70797959
1.3875,-0.130614131,-1.00914166
1.39,0.781871688,0.997492077
1.3925,0.885178868,1.00619905
1.395,0.275169737,0.0374558091
1.3975,-0.481847037,-0.49674355
1.4,-1.04769442,-0.939454888
1.4025,-0.479962315,-1.0099914
1.405,0.676258441,0.0281656927
1.4075,0.961166257,1.01632533
1.41,1.01747478,0.885064689
1.4125,-0.226742964,0.0328528745
1.415,-0.957528285,-0.569735629
1.4175,-0.772395258,-1.11406321
1.42,-0.169277923,-0.872054815
1.4225,0.946886925,0.84067336
1.425,0.720217167,1.06415171
1.4275,0.380022497,1.18777013
1.43,-0.478767909,-0.760271696
1.4325,-0.865849712,-1.40043885
1.435,-0.310553364,-0.908076379
1.4375,0.442013108,-0.453255369
1.44,1.17203168,0.875397719
1.4425,0.587504582,1.05746286
1.445,-0.155635234,0.544952898
1.4475,-0.922902011,-0.752095943
1.45,-0.918196677,-0.699278854
1.4525,-0.0742077667,-0.025320892
1.455,0.59987726,0.684725606
1.4575,1.13187857,1.07546785
1.46,0.439175908,0.75520878
1.4625,-0.922159102,-0.638617692
1.465,-1.04641179,-0.757259389
1.4675,-0.690973843,-0.865010683
1.47,0.314624421,-0.319212626
1.4725,0.882045541,0.535504483
1.475,0.513864559,1.17940693
1.4775,-0.553510542,0.370511448
1.48,-1.02618586,-0.679415378
1.4825,-0.908762291,-1.03719865
1.485,0.354145575,-0.463480411
1.4875,0.962254204,0.642296527
1.49,0.697781595,0.699387973
1.4925,-0.165797386,0.194547927
1.495,-0.981145153,-0.235936673
1.4975,-0.740546198,-0.903933745
1.5,-0.00182747845,-0.9016055
1.5025,1.05178611,0.722264296
1.505,0.771751589,1.20936134
1.5075,0.0558915334,0.748943994
1.51,-0.519903663,-0.703102872
1.5125,-0.57365705,-1.01257108
1.515,0.0643835763,-0.913453841
1.5175,0.532858325,0.278753425
1.52,0.876492484,1.10989246
1.5225,0.409858939,0.33792943
1.525,-0.44567881,0.393335331
1.5275,-0.999473394,-0.806699789
1.53,-0.121817728,-0.571330781
1.5325,0.437647769,-0.520761793
1.535,0.885112159,0.956157646
1.5375,0.410008669,0.819458062
1.54,-0.597253056,0.298110795
1.5425,-0.875492959,-0.893162837
1.545,-0.829264583,-0.528064842
1.5475,0.417269345,-0.658257596
1.55,1.02765839,0.520951449
1.5525,0.623824191,0.834721646
1.555,-0.292886732,0.480205333
1.5575,-1.12925637,-0.975860548
1.56,-0.493204046,-0.650025767
1.5625,0.227035521,-1.13476604
1.565,1.26027975,0.442908436
1.5675,0.812335396,0.99327657
1.57,-0.221312808,1.09047162
1.5725,-1.1875992,-0.710186673
1.575,-0.543291323,-1.27989597
1.5775,0.500868622,-0.271938687
1.58,1.1554521,0.457266079
1.5825,0.743374771,1.46330019
1.585,-0.342374828,0.750158746
1.5875,-0.958003581,-0.440433907
1.59,-0.997772178,-1.13346781
1.5925,0.273501553,-0.10588843
1.595,0.985117868,0.619837382
1.5975,0.893161798,1.50822914
1.6,-0.267700382,0.552843192
1.6025,-1.22137133,-0.62267493
1.605,-0.560826447,-0.749435601
1.6075,0.703063848,-1.04480126
1.61,1.06178593,-0.148383888
1.6125,0.612484217,1.26800849
1.615,-0.526215303,1.17481294
1.6175,-0.794846246,-0.0512285226
1.62,-0.700338292,-1.00151807
1.6225,0.493456855,-0.440024898
1.625,0.935173852,0.321396241
1.6275,0.465619792,0.966240778
1.63,-1.04975915,1.00718925
1.6325,-1.08995698,-0.658406692
1.635,-0.474875089,-0.376200641
1.6375,0.648155113,-1.1273603
1.64,0.999479291,0.391136821
1.6425,0.226195974,0.911601179
1.645,-0.708579246,0.575924818
1.6475,-1.01864558,-0.927607648
1.65,-0.0808231889,-1.92646837
1.6525,0.416408447,-0.131817971
1.655,0.731511151,0.359335712
1.6575,0.00838006823,1.4096464
1.66,-0.76892437,0.333857767
1.6625,-1.00156022,-0.195577111
1.665,-0.259598233,-0.855777212
1.6675,0.615938468,-0.686255444
1.67,0.814789115,0.0343163401
1.6725,-0.0493173988,0.918633246
1.675,-1.13270531,-0.515694706
1.6775,-0.65469796,-0.702422009
1.68,0.563547367,-1.60324318
1.6825,0.845903128,-0.449968469
1.685,0.630123186,0.904070434
1.6875,-0.694300913,0.347324632
1.69,-1.11393676,0.41502332
1.6925,-0.616911284,-1.28584217
1.695,0.816206989,-0.603829896
1.6975,1.07625197,0.626007012
1.7,0.392244633,1.0874744
1.7025,-0.792764793,1.11894836
1.705,-0.799594533,-0.203122211
1.7075,-0.193707312,-0.969777384
1.71,0.572996333,-0.690337873
1.7125,1.2963356,1.07506663
1.715,-0.0634250052,1.14460379
1.7175,-0.734192007,0.131591975
1.72,-0.847919503,-0.359323166
1.7225,0.148929248,-0.381041813
1.725,1.0436668,-0.490007402
1.7275,0.418462895,0.473512948
1.73,-0.280907075,1.04118937
1.7325,-1.0275407,-0.365567712
1.735,-0.835075398,-0.975073968
1.7375,0.639358885,-0.380293615
1.74,0.955948271,-0.124545804
1.7425,0.384782583,0.646214283
1.745,-1.13064477,0.147629677
1.7475,-0.633635467,0.303624669
1.75,0.0193588506,-0.267680781
1.7525,1.17267743,-1.12953868
1.755,0.796863043,0.253725517
1.7575,-0.162105929,1.39117395
1.76,-0.97670697,0.466112132
1.7625,-0.85822706,-1.29560831
1.765,0.617080996,-0.637323663
1.7675,0.708580682,-0.0897778705
1.77,0.437057541,1.57899465
1.7725,-0.969319448,0.949820671
1.775,-0.985551612,-0.334225059
1.7775,-0.0856083263,-0.464991613
1.78,1.18122199,-0.935157522
1.7825,0.560749313,0.253989761
1.785,-0.323146103,0.547387053
1.7875,-0.896401075,0.11000704
1.79,-0.428175057,-0.564528358
1.7925,0.286225297,-1.28755204
1.795,0.613723507,-0.229039794
1.7975,0.182192965,1.35596486
1.8,-0.789836476,0.783810954
1.8025,-0.867384586,-0.365416243
1.805,0.111541443,-0.453872325
1.8075,1.1435526,-0.239140595
1.81,0.818827814,0.208963378
1.8125,-0.603112537,0.436285869
1.815,-0.931078804,0.544716941
1.8175,-0.458548733,-0.880678075
1.82,0.756499776,-0.553732375
1.8225,0.944931129,-0.36687693
1.825,-0.0910011538,1.4619144
1.8275,-0.924664454,0.644855563
1.83,-0.560729107,-0.228578709
1.8325,0.249069807,-1.04021352
1.835,0.932237438,-0.722003877
1.8375,0.765438567,0.490356369
1.84,-0.583612936,1.28935594
1.8425,-0.9096855,-0.431305923
1.845,-0.0511097608,-0.903403012
1.8475,0.94820527,-0.442063962
1.85,0.424198411,0.206461211
1.8525,-0.284657179,0.852273272
1.855,-0.902835231,0.181978672
1.8575,-0.890506522,-0.374944428
1.86,0.656953971,-0.558726648
1.8625,1.27047671,-0.0413132918
1.865,-0.0210142507,0.548095291
1.8675,-1.09468919,0.316790433
1.87,-0.495306285,-0.214301727
1.8725,0.292995494,-0.808305403
1.875,0.928896501,-0.820591002
1.8775,0.0817221361,0.546991644
1.88,-0.66217204,1.3559806
1.8825,-0.892292682,-0.0839834751
1.885,0.0831601925,-1.05677979
1.8875,1.045199,-0.947971489
1.89,0.643117821,0.298320838
1.8925,-0.584620373,0.598203041
1.895,-1.14322423,-0.0860470229
1.8975,-0.288517738,-0.289936085
1.9,0.846348393,-0.991188335
1.9025,0.582730854,0.301447611
1.905,-0.107437765,0.861661925
1.9075,-0.749446616,0.288823472
1.91,-0.549411557,-1.07045945
1.9125,0.515577158,-0.981936906
1.915,0.840396014,-0.265083376
1.9175,0.0346791947,0.898373487
1.92,-0.78001422,1.06216564
1.9225,-0.838225132,-0.125648454
1.925,0.177405677,-0.662327089
1.9275,1.16103949,-0.585578237
1.93,0.321797308,0.44353654
1.9325,-1.26445288,0.152715817
1.935,-0.412638794,-0.107252411
1.9375,0.347182462,-0.959805527
1.94,0.855213171,-0.703919406
1.9425,0.216933687,0.508298961
1.945,-0.526529865,0.267096444
1.9475,-1.12641346,0.328806154
1.95,0.252916803,-1.49589888
1.9525,1.34495696,-0.368596012
1.955,0.338504809,0.231325924
1.9575,-0.379381314,0.35354836
1.96,-0.541133826,0.219711976
1.9625,-0.287541934,-0.294363337
1.965,0.762279973,-1.42959575
1.9675,0.511269643,0.128803582
1.97,-0.513780314,1.31271343
1.9725,-0.472061509,0.300754422
1.975,0.15620424,-1.11844138
1.9775,1.08316061,-0.574001121
1.98,0.390305607,-0.268893086
1.9825,-0.381291892,0.308275971
1.985,-0.89718247,0.507973746
1.9875,0.129597166,-0.510049884
1.99,0.769755062,-0.0773879815
1.9925,0.274999697,0.223003057
1.995,-0.552298175,0.457545404
1.9975,-0.969990003,0.529889799
2,-0.0668958317,-0.803385296
2.0025,0.843165509,-0.633385848
2.005,0.562007195,0.321604365
2.0075,-0.418255146,0.490965561
2.01,-1.13502178,0.476423429
2.0125,-0.293111196,-0.948036277
2.015,0.863404444,-0.872145493
2.0175,0.476809317,0.145344578
2.02,-0.849578759,0.787749692
2.0225,-1.16604914,0.774960843
2.025,0.383743111,-0.742345775
2.0275,1.04681274,-0.830141535
2.03,0.195305994,0.254316957
2.0325,-0.55438533,0.405094725
2.035,-1.10363152,0.620022663
2.0375,0.126371012,-1.07046119
2.04,0.800199373,-1.39260306
2.0425,0.293317071,0.154052021
2.045,-0.498063669,0.784364052
2.0475,-0.892037686,-0.294548683
2.05,0.51206802,-0.387527475
2.0525,1.17203834,-1.53975795
2.055,0.0156275173,-0.143594802
2.0575,-0.804421427,0.770526313
2.06,-0.663882516,0.217763783
2.0625,0.505078692,-0.927604692
2.065,0.816085952,-1.04611407
2.0675,0.0176309516,0.592968501
2.07,-0.609658259,0.848577261
2.0725,-0.589265592,0.23858407
2.075,0.848557476,-1.14907149
2.0775,1.23824314,-0.797818384
2.08,-0.131822034,0.511753124
2.0825,-0.957284878,1.32801871
2.085,-0.65411538,-0.600320154
2.0875,0.714532002,-0.174247599
2.09,1.08290754,-0.59798663
2.0925,-0.597548866,0.950321255
2.095,-0.92160301,0.601124381
2.0975,0.0386419212,-0.503047122
2.1,0.741680404,-0.96514153
2.1025,0.834351972,-1.388412
2.105,-0.237731377,0.992813015
2.1075,-0.849261468,1.11831233
2.11,-0.143343701,-0.957586739
2.1125,0.86097904,-0.903539605
2.115,0.570186433,-0.0562636291
2.1175,-0.895580959,0.698175678
2.12,-0.72527249,1.45292621
2.1225,0.295899402,-0.769554227
2.125,1.07971519,-1.17042986
2.1275,0.4130279,-0.39939692
2.13,-0.929229427,0.785246683
2.1325,-0.228292909,0.975092378
2.135,0.70901253,-1.24353822
2.1375,0.841362061,-0.831806496
2.14,-0.217111571,0.2367383
2.1425,-1.05597178,1.30272369
2.145,-0.0861264649,0.684404775
2.1475,1.10678116,-0.898457598
2.15,0.512273015,-0.119602606
2.1525,-0.68104384,1.39076227
2.155,-0.769591969,0.427819771
2.1575,0.0662549997,0.0402756968
2.16,0.82080841,-0.771607732
2.1625,0.235800741,-0.546286926
2.165,-1.06137324,1.33688013
2.1675,-0.639084251,0.702572767
2.17,0.604278574,-0.807811261
2.1725,0.692554483,-0.0228699739
2.175,0.0341558906,0.573554955
2.1775,-0.800531451,0.752459005
2.18,-0.347208092,0.779556152
2.1825,0.665396774,-1.31590424
2.185,0.927715136,-0.440539315
2.1875,-0.262286983,0.53028352
2.19,-1.11007775,-0.210682645
2.1925,0.407570348,0.0805573651
2.195,0.89017736,-1.09413373
2.1975,0.568480337,-0.478673798
2.2,-0.812301108,0.420401397
2.2025,-0.807290559,0.341169177
2.205,0.571612237,-0.237679368
2.2075,1.02051824,-1.08788892
2.21,-0.336604112,0.465043792
2.2125,-0.993533289,0.226283281
2.215,-0.445941209,0.943050679
2.2175,1.11270842,-0.87592
2.22,0.790785538,-0.680293824
2.2225,-0.711736816,0.415594363
2.225,-0.756172859,0.478865617
2.2275,0.244820555,-0.450347265
2.23,0.8274255,-1.12539444
2.2325,-0.357417233,-0.119107916
2.235,-0.855892086,0.652909776
2.2375,-0.552763274,0.304609054
2.24,0.602616455,-0.417074503
2.2425,0.875493519,-0.264194791
2.245,-0.712290737,-0.120859815
2.2475,-0.795008166,1.03997415
2.25,-0.101379554,-0.278675368
2.2525,0.950036085,-0.413618991
2.255,0.0603250999,-0.552953737
2.2575,-0.737227275,0.950172216
2.26,-0.593047303,0.792842854
2.2625,0.841343823,-0.710808256
2.265,1.04862559,-0.162719246
2.2675,-0.419867958,-0.43257923
2.27,-1.09046895,0.658030823
2.2725,-0.0516425308,0.151991882
2.275,0.900331129,-0.762226147
2.2775,0.225881967,-0.384130975
2.28,-0.405315399,0.392085769
2.2825,-0.620576521,1.74073723
2.285,0.464091085,-0.0378169136
2.2875,0.941694586,-1.09106089
2.29,-0.16402752,-0.167342748
2.2925,-1.11037229,0.947661125
2.295,-0.323729509,-0.00228857457
2.2975,0.405841708,-1.00221444
2.3,0.618459728,-0.439227711
2.3025,-1.02539925,0.437952769
2.305,-0.699926665,1.25852151
2.3075,0.303491754,-0.213607743
2.31,0.625839354,-0.56807798
2.3125,-0.128201848,-0.504169338
2.315,-1.14232183,0.648242458
2.3175,0.165045039,0.756331552
2.32,0.845883844,-0.619681917
2.3225,0.364587962,-0.304106467
2.325,-0.705830606,0.425983264
2.3275,-0.496555721,0.86855406
2.33,0.757585094,0.11937951
2.3325,0.452555386,-0.83033616
2.335,-0.528100021,0.513200075
2.3375,-0.902413115,0.961393752
2.34,0.181951833,0.482887751
2.3425,0.729493672,-0.955797104
2.345,0.124601279,-0.636183439
2.3475,-1.38307158,0.819172514
2.35,0.0913161821,0.515394479
2.3525,0.81512744,-0.947335029
2.355,0.235611956,-0.437186204
2.3575,-0.730216847,0.229030216
2.36,-0.706569056,1.01240394
2.3625,0.627030216,0.48067345
2.365,0.827090749,-1.20737749
2.3675,-0.496083685,-0.450240392
2.37,-1.21284179,0.888022985
2.3725,0.350876441,0.372603875
2.375,0.941957537,-0.646516008
2.3775,0.348613834,-0.703763942
2.38,-0.597138347,0.653863635
2.3825,-0.0955122527,0.800935154
2.385,0.78501477,-1.15951726
2.3875,0.40678823,-1.86115523
2.39,-0.834842686,0.502915075
2.3925,-1.00741747,0.744816519
2.395,0.795078545,0.250715748
2.3975,0.966308984,-0.350900233
2.4,-0.431451806,0.234022922
2.4025,-1.18081382,0.810389436
2.405,0.109075245,-0.0953703053
2.4075,1.25740893,-0.962020312
2.41,-0.0447340317,-0.924474378
2.4125,-1.10066714,0.914694188
2.415,-0.0276664948,1.32676012
2.4175,0.785035206,0.000688058754
2.42,0.109952173,-0.82417816
2.4225,-0.392239036,-0.0551291095
2.425,-0.661619128,1.11641053
2.4275,0.788795812,-0.147022361
2.43,0.927167566,-1.12217906
2.4325,-0.411562479,0.405567317
2.435,-0.583601931,0.746603602
2.4375,0.408447303,-0.196231623
2.44,0.699142546,0.18802164
2.4425,0.105391471,-1.39591504
2.445,-0.725715596,0.53270354
2.4475,-0.363195222,0.973580905
2.45,0.830959302,0.0247602645
2.4525,0.081061269,-0.386996478
2.455,-0.578137015,1.02807119
2.4575,-0.319261784,0.618902201
2.46,0.810614187,0.119877906
2.4625,0.680307535,-0.895725822
2.465,-0.903651523,-0.604796198
2.4675,-0.531651272,0.880965967
2.47,0.821148184,0.463889855
2.4725,0.913857646,-0.285003591
2.475,-0.723080224,-0.182413952
2.4775,-0.739296762,0.46857468
2.48,0.253786413,0.659389774
2.4825,1.09136365,-0.79901242
2.485,-0.584498884,-0.637115184
2.4875,-0.799883559,0.492530573
2.49,0.385288214,0.577662708
2.4925,1.1676516,-0.439967412
2.495,0.0634434294,-0.807731067
2.4975,-0.769392427,-0.0137216892
""",
"""Time,Input,Output
0,-0.0900021261,0.767656
0.0025,1.1205607,1.09533022
0.005,-0.367042019,0.380845639
0.0075,-0.911880109,-0.833892223
0.01,0.0888266901,-1.2455702
0.0125,0.967090331,-0.524790346
0.015,-0.273932333,-0.582012202
0.0175,-0.758624246,0.438929888
0.02,0.604069352,0.609063651
0.0225,0.978895757,0.642128216
0.025,-0.960308399,0.399845148
0.0275,-0.997658726,0.03322555
0.03,0.790098527,1.21036687
0.0325,0.570395142,-0.0369153558
0.035,-1.01022614,-1.12437392
0.0375,-0.0606360648,-0.224546335
0.04,0.642378913,0.866659244
0.0425,0.426026226,0.315032936
0.045,-1.31335993,-0.67380488
0.0475,-0.253443052,0.5248233
0.05,0.69448626,0.603850429
0.0525,0.0498849587,-1.82464545
0.055,-0.994833014,-0.677156175
0.0575,0.144633742,0.834873933
0.06,0.825581263,0.960595521
0.0625,-0.338084713,-1.34854554
0.065,-0.952694636,0.122293587
0.0675,-0.135320669,0.658699074
0.07,0.64483807,0.759412959
0.0725,-0.0873042333,-1.67195735
0.075,-0.859063758,0.1756512
0.0775,0.405161652,1.04835784
0.08,0.774994052,-0.361188168
0.0825,-0.550918923,-0.4604346
0.085,-1.10680005,0.160944576
0.0875,0.225965307,0.380921977
0.09,1.08649727,-0.798544578
0.0925,-0.739625333,-0.540625344
0.095,-0.853882999,-0.287048195
0.0975,0.758353668,0.611858976
0.1,0.399495051,0.319164749
0.1025,-0.753573285,-1.12872545
0.105,-0.708227504,0.721779868
0.1075,1.02737819,0.387543217
0.11,0.717627409,-0.709382669
0.1125,-0.767092938,-1.00580872
0.115,-0.528846122,0.107249343
0.1175,0.971710356,1.22189567
0.12,0.547296533,-0.405528063
0.1225,-1.2252016,-1.10722776
0.125,-0.410100034,0.87153617
0.1275,1.12723113,0.356375799
0.13,0.208336571,-0.864346193
0.1325,-1.17180046,-1.10919094
0.135,0.00856943079,1.35704662
0.1375,0.984231996,0.365268375
0.14,0.128649818,-0.270687557
0.1425,-0.855444578,-0.356467728
0.145,-0.275825634,0.910794342
0.1475,0.849785932,-0.0209339633
0.15,0.208878144,-1.37519787
0.1525,-1.24042398,-0.610679194
0.155,0.207398084,1.27769664
0.1575,1.16072742,0.0395618363
0.16,-0.242098255,-0.866362938
0.1625,-1.13838791,0.448885772
0.165,-0.0235330501,1.44858838
0.1675,0.756180675,0.139028375
0.17,-0.0201090503,-0.572607276
0.1725,-0.879724191,-0.224333855
0.175,0.0637005193,1.26744355
0.1775,1.22228988,0.255883558
0.18,-0.264904951,-1.69871676
0.1825,-1.34708171,0.175972903
0.185,-0.0585589022,1.30807291
0.1875,0.773237845,0.296232805
0.19,-0.0685140797,-1.27596879
0.1925,-1.25138341,0.109778203
0.195,0.443913877,0.337176977
0.1975,0.769822001,0.0838399923
0.2,-0.186184953,-1.35718069
0.2025,-1.04160945,0.165483832
0.205,0.111729701,0.487202394
0.2075,0.923138882,0.0604840267
0.21,0.0676065731,-1.3015596
0.2125,-0.802356646,-0.169734342
0.215,0.128465691,0.790896282
0.2175,1.00988817,-0.304951661
0.22,-0.18836393,-1.28930542
0.2225,-1.14555106,0.704143634
0.225,-0.324691736,0.0905869104
0.2275,0.998290629,-0.235684307
0.23,-0.20589482,-1.43046702
0.2325,-0.867637577,0.816215494
0.235,0.107209522,0.947459092
0.2375,0.986014961,0.167466646
0.24,0.0901884179,-0.71246134
0.2425,-1.07962949,0.51550028
0.245,0.122002201,0.867475329
0.2475,1.10789814,-0.206382608
0.25,0.180829718,-1.11720924
0.2525,-1.10845424,-0.00718793068
0.255,0.073318468,0.816226262
0.2575,1.26220293,-0.461883022
0.26,-0.0307281125,-0.944785388
0.2625,-0.92194895,0.213438345
0.265,-0.118546161,0.419549039
0.2675,0.833487222,0.535943413
0.27,0.30106243,-1.37364573
0.2725,-0.943926167,-0.192242056
0.275,-0.113109323,1.27552465
0.2775,0.993653216,-0.256481645
0.28,0.367514721,-1.62150808
0.2825,-0.937398651,-0.0591225663
0.285,-0.191739716,0.827895071
0.2875,0.762533123,-0.311574554
0.29,0.00843599102,-0.818239635
0.2925,-0.822749514,-0.279453686
0.295,-0.455209769,0.823283927
0.2975,0.77375103,0.0464623588
0.3,0.370548139,-0.898834464
0.3025,-0.897419567,0.377042346
0.305,-0.612783639,0.474950334
0.3075,0.808561227,0.500284276
0.31,0.0504358277,-0.757044251
0.3125,-0.862616956,0.0392739737
0.315,-0.880102652,1.08589222
0.3175,0.77953585,0.159467612
0.32,0.666801949,-0.369361517
0.3225,-0.818589386,0.0490618417
0.325,-0.812360828,0.981661893
0.3275,0.40302729,0.643160999
0.33,1.21143546,-1.04463109
0.3325,-0.632075326,-0.935870857
0.335,-0.905778273,0.654971524
0.3375,0.515640695,0.616817396
0.34,0.784072311,-0.642825359
0.3425,-0.646446662,-0.71409009
0.345,-0.862024686,0.624964376
0.3475,-0.101229556,0.574067591
0.35,0.789769838,-0.507012903
0.3525,-0.0469367836,-1.03208055
0.355,-0.959407442,0.832591694
0.3575,-0.00940341374,1.39606401
0.36,1.22890562,-0.816601196
0.3625,-0.148521759,-0.527762984
0.365,-0.904762512,0.313984675
0.3675,-0.353280813,0.777067931
0.37,1.0080829,-0.909037609
0.3725,0.367663338,-0.902329387
0.375,-1.06617764,-0.540591274
0.3775,-0.456400103,0.931771674
0.38,0.862583522,-0.190780952
0.3825,0.39072334,-0.713172349
0.385,-0.592364512,-0.178148921
0.3875,-0.981649265,0.896619959
0.39,0.480612539,-0.394470967
0.3925,0.395183248,-1.05469647
0.395,-0.494640743,-0.420346257
0.3975,-0.697679541,1.02339647
0.4,0.772891422,1.50740058
0.4025,0.879826547,-1.12225266
0.405,-0.106767262,-0.590448514
0.4075,-0.972058665,0.408423116
0.41,0.109595192,0.877154531
0.4125,1.33298612,-0.914953223
0.415,-0.234913921,-1.1431592
0.4175,-0.738812224,0.699867663
0.42,-0.208699202,0.511101919
0.4225,1.16143031,-0.195737731
0.425,0.124303419,-0.399412192
0.4275,-0.8074159,0.805485704
0.43,-0.404975521,0.445270745
0.4325,0.823956436,0.241248954
0.435,0.537202059,-0.884559637
0.4375,-0.443052938,0.172678959
0.44,-0.791482027,1.72661322
0.4425,0.898525425,-0.383026692
0.445,0.583876636,-0.572343242
0.4475,-0.440107139,-0.284526318
0.45,-0.508973018,1.08003324
0.4525,0.393281825,-0.135389347
0.455,1.12056735,-0.809450127
0.4575,-0.0359540179,-0.635641739
0.46,-0.994217542,1.05238994
0.4625,-0.524949391,0.0750864886
0.465,0.749321758,-0.0681750856
0.4675,0.185719282,-0.32855526
0.47,-0.713662811,0.755033416
0.4725,-0.771118477,0.548304154
0.475,1.16901538,-0.489823713
0.4775,0.504394629,-0.944712844
0.48,-0.959339397,0.208878535
0.4825,-0.631422914,0.906535979
0.485,0.605994629,-0.0790900319
0.4875,1.12099797,-1.18896317
0.49,-0.471591505,-1.02502439
0.4925,-0.867523113,0.833272844
0.495,0.196662416,0.0841841094
0.4975,0.952895546,-0.4423941
0.5,-0.101823173,-1.32785639
0.5025,-1.2542842,1.10614696
0.505,-0.373718166,0.629378628
0.5075,0.90581461,-1.19563094
0.51,0.374066007,-0.637003994
0.5125,-0.768615503,0.324367692
0.515,-0.665076746,0.537437444
0.5175,0.326833745,-0.568622876
0.52,0.880604372,-0.966757246
0.5225,-0.239066175,0.564195017
0.525,-0.846993999,1.518861
0.5275,0.309684251,-0.190427541
0.53,0.979268435,-1.02331034
0.5325,-0.0687862044,-0.0163740458
0.535,-0.88148341,0.587406361
0.5375,-0.286181788,0.14804259
0.54,0.991670764,-1.19047946
0.5425,0.72604616,-0.509533358
0.545,-0.657864508,0.388622696
0.5475,-0.66412248,0.580657741
0.55,0.731945368,-0.248445436
0.5525,0.669992986,-1.32184023
0.555,-0.536562916,0.324787429
0.5575,-0.668408519,0.968417038
0.56,0.16592352,-0.0984005896
0.5625,0.925276392,-1.10260702
0.565,0.111643293,-0.0840012933
0.5675,-1.18163148,1.17004592
0.57,-0.336858366,-0.123801017
0.5725,0.731562507,-0.494542087
0.575,0.494844501,0.0210337716
0.5775,-0.870931897,0.66158004
0.58,-0.796534147,0.693808589
0.5825,0.639325877,-0.931550126
0.585,0.801351131,-0.910040484
0.5875,-0.208100096,-0.038140572
0.59,-0.847688379,0.768216633
0.5925,-0.0864067955,0.529813653
0.595,1.02665399,-1.49250451
0.5975,0.487477358,-0.21243308
0.6,-0.690065299,1.01016997
0.6025,-0.346241589,0.096021729
0.605,0.861985452,-0.510024194
0.6075,0.816607175,-0.838930619
0.61,-0.528478862,0.493606541
0.6125,-1.17895324,0.709433773
0.615,0.495924164,-0.135816837
0.6175,1.07856171,-0.608057985
0.62,0.141625233,0.297570054
0.6225,-0.908129531,1.80361986
0.625,-0.445611503,1.01001916
0.6275,1.09092442,-0.650255711
0.63,0.598581306,0.0848407655
0.6325,-0.371959795,1.42683608
0.635,-1.05796286,1.24191383
0.6375,0.33853686,-0.494060479
0.64,1.04680557,-1.09951145
0.6425,0.0215051737,0.532847311
0.645,-1.16708649,1.07610698
0.6475,-0.297570815,-0.0271062581
0.65,1.03016229,-1.02965082
0.6525,0.714735707,-0.917698941
0.655,-0.711115628,0.920873763
0.6575,-0.994094781,0.172653567
0.66,0.189033851,-0.568308842
0.6625,0.807308325,-1.00845236
0.665,-0.385968731,0.171091526
0.6675,-0.89522918,1.10581926
0.67,-0.20252073,-0.558168887
0.6725,0.968388009,-1.41799033
0.675,0.478285475,-0.428351352
0.6775,-0.672333747,1.3709774
0.68,-0.714921942,0.306965135
0.6825,0.443193605,-0.696632053
0.685,0.643135481,-1.13897794
0.6875,-0.378160304,0.383355635
0.69,-0.904695871,0.715387569
0.6925,-0.323007104,0.265670986
0.695,0.674550377,-1.04058666
0.6975,0.832954482,-0.227835326
0.7,-0.588971519,0.777780197
0.7025,-1.0052149,0.337646239
0.705,0.256450338,-0.94826094
0.7075,0.805276391,-0.382826307
0.71,0.288037597,0.348156534
0.7125,-0.869642549,0.534891488
0.715,-0.564320653,-0.384597026
0.7175,0.951696616,-0.118700791
0.72,0.558461696,-0.924863495
0.7225,-0.389187781,0.236885322
0.725,-0.736151272,0.257854146
0.7275,0.0593007375,-0.710034893
0.73,1.07155956,-1.41968643
0.7325,0.343316911,0.174657933
0.735,-1.00661289,1.06808443
0.7375,-0.363462292,0.23490324
0.74,0.552754793,-1.13750922
0.7425,0.947848363,-0.459438848
0.745,-0.441106575,0.677088442
0.7475,-0.978633637,0.632145983
0.75,0.172354982,-0.117905843
0.7525,1.19634658,-0.776794127
0.755,0.352231498,0.379800634
0.7575,-0.805101481,1.04039339
0.76,-0.751442658,0.366203361
0.7625,0.394940197,-0.923347043
0.765,0.871325387,-0.266373239
0.7675,-0.069049049,0.725110227
0.77,-1.15773717,0.716393591
0.7725,0.243818933,-0.347637282
0.775,1.15114938,-1.15807217
0.7775,0.847677466,0.326476864
0.78,-0.336157823,1.19209221
0.7825,-0.743481035,0.566932905
0.785,0.106087174,-0.942052485
0.7875,0.953912528,-1.26971236
0.79,0.15902088,0.166088779
0.7925,-0.791467569,0.787723577
0.795,-0.929372714,0.119351633
0.7975,0.533887473,-0.721016986
0.8,0.866331409,0.352523049
0.8025,-0.0847316772,0.990143563
0.805,-0.914626349,0.50413068
0.8075,-0.165069134,-0.214239742
0.81,1.10048874,-0.767871505
0.8125,0.551681098,-0.318855884
0.815,-0.606692384,1.39138334
0.8175,-1.07877365,-0.579809653
0.82,-0.000979799582,-0.923118396
0.8225,0.903684997,-0.392241699
0.825,0.341046514,0.760702695
0.8275,-1.26651987,0.545156684
0.83,-0.4999013,-1.27228346
0.8325,0.814867068,-0.672673347
0.835,1.09814114,-0.173178581
0.8375,0.16964938,0.566290762
0.84,-0.959576953,0.0449121783
0.8425,-0.35150242,-0.312320102
0.845,0.909745214,-1.89134309
0.8475,1.23411387,0.793511928
0.85,-0.40266057,1.4678073
0.8525,-1.08450533,0.0481284363
0.855,0.293372064,-0.911970502
0.8575,0.834647966,-0.208214333
0.86,0.77835711,0.762474843
0.8625,-0.900548154,1.14258959
0.865,-1.17212601,0.459858672
0.8675,0.254609954,-0.633160697
0.87,0.898014179,-0.414081544
0.8725,0.16216612,0.654896709
0.875,-0.740045095,1.33139337
0.8775,-0.577269395,-0.680485778
0.88,0.626110717,-0.841077406
0.8825,0.799208693,-0.102697416
0.885,-0.203426797,0.459041199
0.8875,-0.894891837,0.787810889
0.89,-0.405173289,-1.26918852
0.8925,0.776479366,-1.43415753
0.895,0.704134035,-0.00568374505
0.8975,-0.441850628,0.440896961
0.9,-0.988456544,0.214694807
0.9025,-0.30453857,-0.48807816
0.905,0.73049774,-0.0274777341
0.9075,1.11084903,0.55424426
0.91,-0.692140369,0.60816156
0.9125,-0.910445085,-0.232696077
0.915,-0.0134585897,-1.45826914
0.9175,1.06470634,-0.25015347
0.92,0.398095818,0.181147557
0.9225,-0.559480751,0.123231897
0.925,-0.589262868,-0.796990506
0.9275,0.608835907,-1.13762668
0.93,1.09483973,-0.661290389
0.9325,0.116596885,0.677326401
0.935,-1.41769814,1.37449931
0.9375,-0.281378055,-0.421159983
0.94,0.441516998,-1.0930734
0.9425,1.28902468,0.0607340631
0.945,-0.00105357291,0.971435107
0.9475,-0.87332372,0.369832797
0.95,-0.644591549,-0.670487459
0.9525,0.942526799,-0.976243927
0.955,1.09037532,0.95866961
0.9575,-0.353298483,0.560238082
0.96,-1.02757208,0.339639004
0.9625,-0.284669168,-0.915906357
0.965,0.874867017,-0.168227965
0.9675,0.920486999,0.386207751
0.97,-0.566356872,1.62595106
0.9725,-1.21076366,-0.555217893
0.975,-0.00313034117,-0.780537983
0.9775,1.04318601,-0.590252994
0.98,0.752838015,0.945635534
0.9825,-0.372840036,0.987941752
0.985,-1.0987565,-0.389750125
0.9875,-0.189667636,-1.13148405
0.99,0.552908201,0.0802407447
0.9925,0.486070735,1.12495242
0.995,-0.540409287,1.08960362
0.9975,-0.824182516,-0.427655007
1,-0.0572159521,-1.06061436
1.0025,1.17036238,0.27129784
1.005,0.845033175,0.952073609
1.0075,-0.567785255,1.25623829
1.01,-0.966347933,-0.0574351936
1.0125,0.0196605714,-1.28132976
1.015,0.985012731,-0.217427165
1.0175,0.233929874,0.901796181
1.02,-0.372739025,0.260813625
1.0225,-1.08446921,-0.402647515
1.025,0.103422609,-0.624423345
1.0275,1.15943677,-0.0289601722
1.03,0.275726536,1.25910259
1.0325,-1.04159504,0.965203324
1.035,-0.953340372,-0.957746718
1.0375,0.412965228,-0.899503389
1.04,0.787632695,0.553069048
1.0425,0.703525857,1.08498311
1.045,-0.644231442,0.142653131
1.0475,-0.737364375,-0.00438195368
1.05,0.300515047,-1.38243336
1.0525,0.688675588,0.0617212911
1.055,0.497096216,1.44308866
1.0575,-0.58667155,0.430512921
1.06,-0.837405339,-1.37484203
1.0625,0.219127278,-0.892747993
1.065,1.12536747,0.642862024
1.0675,0.625435269,0.606325277
1.07,-0.395230201,0.907127553
1.0725,-0.81082032,-0.327603225
1.075,-0.0559998664,-0.943008949
1.0775,1.05143163,0.600248202
1.08,0.567667914,0.645183785
1.0825,-0.699470736,0.177497764
1.085,-1.01124159,-0.559924422
1.0875,-0.446398019,-0.817281312
1.09,1.17880115,0.0639722467
1.0925,0.405316436,1.44502453
1.095,-0.45334981,0.746266525
1.0975,-1.05887775,-0.906860166
1.1,-0.14325907,-1.2750131
1.1025,1.09921218,-0.337092306
1.105,0.947132579,1.00009546
1.1075,-0.489470877,0.0200297152
1.11,-1.24396671,-0.606019533
1.1125,-0.46194633,-0.939410232
1.115,0.884457393,-0.974178483
1.1175,0.834295265,0.922486511
1.12,-0.392754183,0.487469157
1.1225,-0.863140343,-0.42412434
1.125,-0.29649468,-1.143729
1.1275,0.639720103,-0.272444379
1.13,0.897595479,0.581579811
1.1325,-0.038512224,0.869998056
1.135,-1.03397828,-0.0234197729
1.1375,-0.15522437,-0.892272066
1.14,0.640074726,-0.620557907
1.1425,1.12449516,1.3689467
1.145,-0.184396976,0.416801391
1.1475,-0.950268323,-0.270982817
1.15,-0.595834717,-0.659756336
1.1525,0.862783118,-0.17633644
1.155,1.28085739,0.999665558
1.1575,0.407795824,1.27977566
1.16,-0.870791196,0.167092228
1.1625,-0.880243397,-1.77746808
1.165,0.258888431,-0.652957633
1.1675,0.862475554,0.905791402
1.17,0.15881544,1.90750826
1.1725,-0.74190445,-0.418374729
1.175,-1.00982206,-0.748917564
1.1775,-0.142072234,-0.457231828
1.18,1.02238032,0.767597696
1.1825,0.931574283,1.60560199
1.185,-0.739728255,0.409249596
1.1875,-0.634238996,-0.695581346
1.19,-0.32584386,-0.743031736
1.1925,0.881631123,0.346624561
1.195,0.810025535,0.676284604
1.1975,-0.355913477,0.744728245
1.2,-0.968788956,-0.597114726
1.2025,-0.650228341,-0.785430566
1.205,0.50342615,-0.169540945
1.2075,0.371676727,0.818976973
1.21,0.357910511,1.14788158
1.2125,-0.742598339,-0.767904003
1.215,-0.692640081,-0.330661056
1.2175,0.175053542,-0.634552171
1.22,0.568181354,1.05123887
1.2225,0.402430453,0.457287199
1.225,-0.858103032,-0.385237018
1.2275,-1.07361373,-1.19053829
1.23,-0.238504662,-0.504480691
1.2325,0.903768518,0.367580609
1.235,0.658114797,0.154023933
1.2375,-0.550716172,-0.168333665
1.24,-0.829432528,-0.738150044
1.2425,-0.155620236,-1.33702945
1.245,0.535540785,0.243979804
1.2475,1.28253025,0.189389408
1.25,0.160638081,-0.0664167203
1.2525,-0.858263803,-0.804508596
1.255,-0.868006797,-1.1281871
1.2575,0.377337026,-0.182623067
1.26,1.03373496,0.887180326
1.2625,0.860758816,0.189170136
1.265,-0.638164368,-0.566904397
1.2675,-0.910871511,-0.903996044
1.27,0.213013843,0.313157635
1.2725,1.33943978,0.745283108
1.275,0.592642724,0.820133821
1.2775,-0.435706142,0.428095339
1.28,-1.03740151,-0.921963772
1.2825,-0.307355937,-0.550698462
1.285,0.765223769,0.800467365
1.2875,1.18046163,0.984123248
1.29,0.0714896536,0.914152804
1.2925,-1.14142244,-0.227750653
1.295,-1.00897576,-1.0285965
1.2975,0.278270381,0.787906289
1.3,1.21651867,1.66493405
1.3025,0.660724239,0.776216246
1.305,-0.246701925,-0.240581225
1.3075,-1.16997998,-0.848677885
1.31,-0.294890008,-0.102530472
1.3125,0.646677359,0.737844434
1.315,1.2004919,1.48835513
1.3175,0.233998716,0.0430523523
1.32,-0.962279191,-0.798344361
1.3225,-0.734516944,-1.46337473
1.325,0.116376334,0.0698814285
1.3275,1.22513123,1.12771807
1.33,0.354486803,0.836314464
1.3325,-0.705837756,-0.19114469
1.335,-1.08271751,-0.606146694
1.3375,-0.356626515,0.266781016
1.34,0.562372192,0.577498379
1.3425,0.745390134,0.882384917
1.345,-0.325043254,0.522999422
1.3475,-1.01067751,-0.891481509
1.35,-0.768862813,-0.732649288
1.3525,0.301377482,0.22905443
1.355,0.77107,1.00089236
1.3575,0.85275133,0.592397608
1.36,-0.762739866,-1.01474196
1.3625,-0.85583505,-1.0881629
1.365,-0.232296981,-0.595386279
1.3675,0.807113418,0.407965444
1.37,1.25087207,1.01115753
1.3725,-0.0528739292,-0.392601826
1.375,-0.773616465,-1.16647684
1.3775,-0.698591878,-0.853489575
1.38,0.217458363,0.662083476
1.3825,0.653855572,0.888560417
1.385,0.613329752,0.942112005
1.3875,-0.777197693,-0.747833261
1.39,-1.01352418,-1.24926332
1.3925,-0.523200929,-0.732267952
1.395,0.727004617,1.40274056
1.3975,0.839944186,1.27877702
1.4,0.534932156,0.146153206
1.4025,-0.639516146,-1.02387548
1.405,-1.01529854,-0.0674617805
1.4075,0.2490921,0.391745821
1.41,0.808636151,0.940018453
1.4125,0.658034394,0.23571911
1.415,-0.411777942,-0.973763392
1.4175,-1.09162213,-0.652377328
1.42,-0.316218901,-0.161582945
1.4225,0.368773144,0.924164976
1.425,0.794824355,0.812678962
1.4275,0.265463667,0.237184936
1.43,-0.585877331,0.1604454
1.4325,-0.880703268,-1.31317094
1.435,-0.289866905,0.317419827
1.4375,0.956262983,0.977544966
1.44,0.898491369,0.661016706
1.4425,-0.323488183,-0.466358565
1.445,-0.84850809,-1.30660087
1.4475,-1.03508635,-0.442153293
1.45,0.076383485,0.812789376
1.4525,1.13698613,0.515769145
1.455,0.304780262,0.191777294
1.4575,-0.670459489,-0.436776644
1.46,-0.950664933,-1.52844881
1.4625,-0.540989263,-0.159057535
1.465,0.149444532,1.18062603
1.4675,0.876280561,0.790291489
1.47,0.541207038,0.0823140965
1.4725,-0.794932097,-0.273006447
1.475,-0.637791813,-1.54053148
1.4775,-0.266122692,0.0431709138
1.48,0.547753123,0.918262632
1.4825,0.881005582,0.556757122
1.485,0.242532961,-0.594214824
1.4875,-0.765153096,-0.740976428
1.49,-0.714595378,-0.237786207
1.4925,-0.17429185,0.0720838981
1.495,1.14293801,1.18213119
1.4975,0.82706128,0.564920301
1.5,0.244748095,-0.880160966
1.5025,-1.20057791,-0.273321505
1.505,-0.897211717,0.0271837007
1.5075,-0.0837022954,0.167607337
1.51,0.909999818,0.265539963
1.5125,0.699740969,0.111186966
1.515,-0.191749377,-0.833504045
1.5175,-0.56033497,-0.901344066
1.52,-0.460436607,0.159390007
1.5225,0.407243254,1.25581898
1.525,0.722743098,0.94537282
1.5275,0.60473179,0.233325281
1.53,-0.598528051,-1.51329357
1.5325,-0.952130413,-0.935069763
1.535,-0.602886462,0.113538664
1.5375,0.778777545,0.74484755
1.54,0.725680068,0.711623578
1.5425,0.407717927,0.381799674
1.545,-0.299201802,-0.588261798
1.5475,-0.774028376,-0.785243869
1.55,-0.689936749,0.0262304651
1.5525,0.683953148,0.218336247
1.555,0.663076377,0.801646224
1.5575,0.563846909,-0.546960126
1.56,-0.470664756,-0.520758956
1.5625,-0.458437676,-0.651552654
1.565,-0.372465034,0.526003383
1.5675,0.400690583,0.685877851
1.57,1.08353016,0.685148742
1.5725,0.444002704,-0.304823067
1.575,-0.542499261,-0.773706924
1.5775,-1.12085403,-0.66220086
1.58,-0.492624953,1.35309622
1.5825,0.641835902,0.512182267
1.585,1.07230665,0.760381969
1.5875,0.121017405,-0.253917625
1.59,-0.821767806,-0.0613168514
1.5925,-0.85191396,-0.31320158
1.595,-0.399438097,0.440498102
1.5975,0.72277047,1.5681659
1.6,1.01136947,0.573549363
1.6025,0.471738233,-0.840525977
1.605,-0.688560682,-1.18590657
1.6075,-0.846476359,-0.518571348
1.61,-0.340346135,1.35849165
1.6125,0.932495283,0.895713717
1.615,0.832716653,0.0719463886
1.6175,0.525597679,-1.48236132
1.62,-0.781641469,-0.975402482
1.6225,-0.994251163,-0.451094666
1.625,-0.490008989,0.488588862
1.6275,0.345181935,0.493989079
1.63,1.28290076,0.34921148
1.6325,0.369531601,-0.879560336
1.635,-0.730613149,-0.56212155
1.6375,-0.958914232,-0.139681171
1.64,-0.385673826,1.40262289
1.6425,0.42117846,0.893134151
1.645,1.03900015,0.240828764
1.6475,0.638808558,-0.887351247
1.65,-0.384781721,-1.6362547
1.6525,-1.12832783,-0.400169289
1.655,-0.414568565,0.37012725
1.6575,0.469042074,1.66249084
1.66,1.44771281,0.647900483
1.6625,0.0927581843,-0.639245952
1.665,-0.53750659,-0.967981378
1.6675,-1.07312429,-0.471009956
1.67,-0.231459111,-0.114683635
1.6725,0.168325429,0.817611738
1.675,0.930631573,0.580914704
1.6775,1.06196689,-0.336927734
1.68,-0.268229141,-1.26802907
1.6825,-0.734136575,-0.504961928
1.685,-0.77790897,0.826177401
1.6875,0.0863979873,1.44841822
1.69,1.14892414,-0.198219252
1.6925,0.872963924,-0.438802418
1.695,0.140572498,-0.690468499
1.6975,-0.962256939,0.368854426
1.7,-0.954272386,0.379540708
1.7025,-0.0846577665,1.14272987
1.705,0.783220122,0.887817572
1.7075,0.873710817,-0.856704451
1.71,0.163019741,-0.575416975
1.7125,-0.327632212,-0.474790892
1.715,-0.875509915,0.053286598
1.7175,-0.116563642,0.586011836
1.72,0.815378971,1.55946261
1.7225,1.01393469,0.618601851
1.725,0.760686118,-0.637030749
1.7275,-0.561255646,-1.17611961
1.73,-0.90565019,-0.715176439
1.7325,-0.607212288,1.2318399
1.735,0.630846617,0.898920315
1.7375,1.05986183,0.231901799
1.74,0.661085791,-0.477148914
1.7425,-0.290232202,-0.415508388
1.745,-0.922217559,-0.293106194
1.7475,-0.710446926,0.611919029
1.75,-0.133617739,0.499872359
1.7525,1.03036095,0.882379102
1.755,0.861019735,-0.640579365
1.7575,0.173471926,-1.41352698
1.76,-0.823436096,-0.546371072
1.7625,-0.911744529,0.47480345
1.765,-0.582342616,1.01191991
1.7675,0.922213675,0.596197153
1.77,0.781188314,-0.0480199701
1.7725,0.819132603,-1.09226205
1.775,-0.369641527,-0.684592846
1.7775,-0.989835826,-0.52454348
1.78,-0.178963655,1.55276258
1.7825,0.463599238,1.23776239
1.785,0.859077234,0.0760495543
1.7875,0.671357326,-0.730514139
1.79,-0.395952916,-0.780957835
1.7925,-0.773853999,-0.637008528
1.795,-0.631231636,1.00708557
1.7975,-0.287551674,0.651074721
1.8,0.415666635,0.796695554
1.8025,0.969399314,-0.470405271
1.805,0.729590275,-1.29370918
1.8075,-0.39619929,0.448086614
1.81,-0.756264512,0.509286445
1.8125,-0.461281599,0.798316193
1.815,0.236637436,0.887564116
1.8175,0.850415792,-0.36671915
1.82,0.696890309,-0.46742594
1.8225,-0.0560410309,-0.968665065
1.825,-1.2346534,-0.375915887
1.8275,-1.00593896,0.378432492
1.83,-0.304449732,0.701466685
1.8325,0.801982948,0.812252651
1.835,1.00352796,-0.501027268
1.8375,0.664287663,-1.24848716
1.84,-0.471451945,-0.400324288
1.8425,-1.29474386,0.177466806
1.845,-0.875226798,0.616077902
1.8475,0.030913593,0.657328582
1.85,1.24960451,-0.0416839276
1.8525,0.915172478,-0.880404785
1.855,0.262383711,-1.17105049
1.8575,-0.440586332,-0.608093144
1.86,-0.909868388,0.601855344
1.8625,-0.220598169,1.17704612
1.865,0.442288972,0.468461092
1.8675,0.950386554,-0.31519647
1.87,0.779832921,-1.41194992
1.8725,-0.00851286345,-1.1057065
1.875,-0.95633526,0.325365758
1.8775,-0.782224345,1.05395052
1.88,-0.378894758,1.35182892
1.8825,0.700268651,-0.0315412529
1.885,0.661763161,-0.626002822
1.8875,0.310719198,-0.681754765
1.89,-0.574229699,-0.255434511
1.8925,-0.849506056,0.13357319
1.895,-0.801435174,0.952107712
1.8975,0.265641104,0.943205902
1.9,1.24152604,0.18106869
1.9025,0.991078883,-0.772834038
1.905,0.0881388168,-0.779704193
1.9075,-0.885722606,-0.593970639
1.91,-0.970990306,0.965809024
1.9125,-0.535866747,0.456381426
1.915,0.209977855,0.785046097
1.9175,0.912964526,-0.907832437
1.92,0.763151082,-0.938913882
1.9225,0.249002544,-0.856360315
1.925,-0.913517144,0.556790408
1.9275,-1.20481876,1.11049181
1.93,-0.376461743,0.945198973
1.9325,0.691664719,0.0350076968
1.935,0.974013768,-0.867036571
1.9375,0.947940868,-1.12429552
1.94,0.328309526,-0.391771851
1.9425,-0.987299022,-0.286798533
1.945,-0.776838748,0.680258676
1.9475,-0.0724387481,0.487557798
1.95,0.632522803,-0.00247837066
1.9525,1.13244857,-0.895434818
1.955,0.373602042,-1.39572667
1.9575,-0.403334693,-0.206857897
1.96,-0.969433011,0.889235571
1.9625,-0.707219402,0.605719236
1.965,-0.283697484,1.21525606
1.9675,0.399202024,0.307183447
1.97,0.864944529,-0.614856226
1.9725,0.366558598,-0.777458489
1.975,-0.360705142,0.266053833
1.9775,-0.955482136,0.486083587
1.98,-0.68591075,1.51220871
1.9825,0.0136268319,0.450637411
1.985,0.690392978,-0.573959434
1.9875,0.677126423,-0.853602061
1.99,0.502720581,-0.552043991
1.9925,-0.374360991,-0.668716292
1.995,-1.31640868,0.0492889796
1.9975,-0.612406784,0.966109007
2,-0.0662390607,1.12175721
2.0025,0.981087849,0.188043435
2.005,0.913165894,-0.922040546
2.0075,0.370941684,-0.984761576
2.01,-0.148088264,-0.123521932
2.0125,-0.855392705,0.439024974
2.015,-1.05312638,0.415820758
2.0175,-0.171966303,0.534873657
2.02,0.50984836,-0.630150922
2.0225,0.607608926,-1.17982675
2.025,0.519288005,-0.779373856
2.0275,-0.398197015,0.575426339
2.03,-1.15091794,0.839045382
2.0325,-0.620828807,0.396402786
2.035,-0.179046588,0.38688262
2.0375,0.676696469,-0.241566914
2.04,0.813443095,-0.690403198
2.0425,0.602806423,-0.68973152
2.045,-0.274542362,-0.0585922699
2.0475,-1.19807695,0.481669299
2.05,-1.10090573,0.987798143
2.0525,-0.320026677,0.778754867
2.055,0.392158,-0.7724771
2.0575,1.20311843,-0.876556101
2.06,0.347915105,-0.761491074
2.0625,0.00730629084,-0.744485861
2.065,-1.11186228,0.532996275
2.0675,-1.05080601,0.587391528
2.07,-0.78584328,0.986721944
2.0725,0.463021096,-0.292164158
2.075,1.32051788,-0.866073416
2.0775,0.895334045,-1.02122301
2.08,0.0732859048,-0.206947284
2.0825,-0.277707442,0.0814794047
2.085,-0.625755275,1.10387992
2.0875,-0.595497547,0.288927891
2.09,0.0976928065,-0.61101864
2.0925,0.520667826,-1.19704294
2.095,1.15734685,-1.18139382
2.0975,0.294893605,-0.526524699
2.1,-0.283634347,0.634462877
2.1025,-0.841418079,1.7215924
2.105,-1.03975115,0.999158307
2.1075,-0.13024376,0.294312763
2.11,0.557151756,-0.23495614
2.1125,1.07913251,-0.917447018
2.115,0.716604845,-0.700642133
2.1175,0.149332701,0.074400904
2.12,-0.980898301,0.572033469
2.1225,-0.906438283,0.984752939
2.125,-0.14215659,0.130358731
2.1275,0.476434173,-0.344939863
2.13,1.26886343,-0.395847997
2.1325,0.806382201,-0.791546674
2.135,-0.00456743409,-0.107496894
2.1375,-0.70930086,0.314347894
2.14,-1.07445845,1.31131759
2.1425,-0.864756171,0.793700933
2.145,0.252096468,0.466932651
2.1475,0.838882095,-1.22637884
2.15,0.912444134,-0.97221214
2.1525,0.483840474,-0.00777326374
2.155,-0.319506841,0.65846728
2.1575,-0.916860983,1.44350569
2.16,-0.83444971,1.05432638
2.1625,-0.81590039,0.0542792405
2.165,0.51291251,-1.38343142
2.1675,0.748503803,-1.12026388
2.17,1.03334251,-1.02939498
2.1725,-0.228091522,0.680378601
2.175,-0.652846025,1.51338123
2.1775,-0.898981944,0.368462374
2.18,-0.607294788,0.0667225255
2.1825,0.0259151265,-0.355238895
2.185,0.642039254,-1.05632336
2.1875,0.683430893,-0.538892071
2.19,0.854585681,-0.850138357
2.1925,-0.280741671,0.733648022
2.195,-0.888674868,0.824395737
2.1975,-0.786580169,0.344563955
2.2,-0.199819735,-0.477561339
2.2025,0.468617042,-0.506020069
2.205,0.742530925,-1.22409092
2.2075,0.740949886,-0.678892916
2.21,0.353993242,-0.243012839
2.2125,-0.416509032,0.846851823
2.215,-0.961168358,1.27878991
2.2175,-0.488453354,1.67203558
2.22,-0.277519138,-0.45255465
2.2225,0.822351535,-1.07871958
2.225,0.857939665,-0.748363405
2.2275,0.755663091,-0.247381607
2.23,0.215292364,-0.102860943
2.2325,-0.535954008,0.924152432
2.235,-1.10833429,0.494803725
2.2375,-1.22351091,0.28628889
2.24,-0.40005168,-0.211471995
2.2425,0.68668862,-0.891519294
2.245,0.803912059,-0.0229581395
2.2475,0.517495179,-0.05174185
2.25,0.0955276348,0.398382516
2.2525,-0.875687645,1.51309381
2.255,-0.84344847,0.854344551
2.2575,-0.752951821,-0.0415674384
2.26,0.351243674,0.0800490853
2.2625,0.808243302,-0.852095971
2.265,1.0827384,-1.03170152
2.2675,0.87343967,-0.517310395
2.27,0.0558201375,1.00238604
2.2725,-0.76732902,0.0909750414
2.275,-0.901111046,0.629906895
2.2775,-0.527000785,0.536670493
2.28,-0.118686105,-1.2462171
2.2825,0.667247958,-0.522343966
2.285,0.998321084,-0.577965548
2.2875,0.449683848,-0.217785301
2.29,-0.305387026,1.5609423
2.2925,-0.266017453,1.14835395
2.295,-0.697775283,0.592978479
2.2975,-0.851390209,0.281121332
2.3,0.104312829,-1.20312464
2.3025,0.571878982,-1.03690326
2.305,1.13402773,-0.744578709
2.3075,0.70894071,-0.0766645095
2.31,0.108993597,-0.117736379
2.3125,-0.782402234,1.23453375
2.315,-0.770048238,0.290469247
2.3175,-0.803537121,-0.363933199
2.32,-0.0174607124,-0.61028215
2.3225,0.788816369,-0.747868166
2.325,1.12136862,-0.884659229
2.3275,0.690589713,0.206760522
2.33,-0.0487097732,0.358466676
2.3325,-1.0393924,0.725505543
2.335,-1.069459,0.697739987
2.3375,-0.950395432,0.233939235
2.34,-0.116454094,-0.19415507
2.3425,0.766526972,-0.959078878
2.345,1.04365433,-0.737246514
2.3475,0.658237797,0.452572558
2.35,0.257384543,0.760009705
2.3525,-0.701628235,0.904862638
2.355,-1.13690766,0.816514399
2.3575,-0.814468789,-0.710139322
2.36,-0.212555183,-0.969319258
2.3625,0.74771879,-1.01977877
2.365,0.722116716,-1.10946427
2.3675,0.514120218,0.373461056
2.37,0.374597614,0.684574851
2.3725,-0.426701284,0.481709098
2.375,-1.16925486,0.618691605
2.3775,-0.677218874,0.346744005
2.38,-0.48727782,-0.544612605
2.3825,0.364727178,-1.03314845
2.385,0.541595217,-1.06973171
2.3875,1.21019093,-0.429616192
2.39,0.539779347,1.420136
2.3925,-0.412648898,0.76546112
2.395,-0.562699152,0.671832995
2.3975,-0.909461238,0.539085088
2.4,-0.521499183,-0.653263529
2.4025,-0.281255604,-0.4693331
2.405,0.819309365,-0.825886583
2.4075,1.13886043,-0.988174999
2.41,0.825625978,-0.0320920188
2.4125,0.277053339,0.53500744
2.415,-0.407752156,1.36720855
2.4175,-1.0523446,0.490421753
2.42,-0.807197102,-0.772189239
2.4225,-0.459306113,-0.335826104
2.425,0.574123182,-0.67966697
2.4275,0.684136339,-0.512342567
2.43,1.15433938,-0.154212359
2.4325,0.53916709,1.17743657
2.435,0.131413995,1.47545968
2.4375,-0.729180389,0.462072913
2.44,-1.03655571,0.111763839
2.4425,-0.527654528,-0.0706897037
2.445,0.101378612,-0.632117412
2.4475,0.554160681,-0.899491342
2.45,0.873899109,0.146366433
2.4525,1.05015521,0.55469825
2.455,0.429501422,0.206533665
2.4575,-0.431842119,1.05735076
2.46,-0.660202216,0.436398799
2.4625,-1.14744189,1.46241276
2.465,-0.57543831,-1.10230076
2.4675,0.273004662,-1.04906657
2.47,0.486231766,-0.468152599
2.4725,0.893740729,0.00746702622
2.475,0.581160507,0.243125316
2.4775,0.0997903391,0.906469088
2.48,-0.491746781,0.958019448
2.4825,-1.04254187,0.463748047
2.485,-0.867330026,-0.59210116
2.4875,-0.584963853,-0.661249564
2.49,0.717741476,-1.50896989
2.4925,0.944285193,0.0476241801
2.495,0.899116662,0.519097631
2.4975,0.786140559,1.09892564
""",
"""Time,Input,Output
0,-0.0264807569,0.968203535
0.0025,0.634260295,-0.603042583
0.005,0.856640973,-0.371383316
0.0075,0.792078261,0.732066707
0.01,1.0355055,0.456658961
0.0125,1.2312962,-0.865806958
0.015,0.505178021,0.108550162
0.0175,-0.131353349,0.551404276
0.02,-0.460873809,0.746801813
0.0225,-0.894593028,-0.715169901
0.025,-0.705626234,0.186425918
0.0275,-0.908134851,0.867896281
0.03,-0.881858435,-0.609281008
0.0325,-0.50418202,-0.527939325
0.035,0.0397574954,0.361179802
0.0375,0.420525461,0.841747583
0.04,0.854809514,0.93638076
0.0425,1.15425593,0.651125834
0.045,0.909704365,1.14153775
0.0475,1.05486822,1.2872396
0.05,0.843610431,0.382177149
0.0525,0.304414229,0.033789274
0.055,-0.570260898,-0.672126832
0.0575,-0.762356241,-0.330315445
0.06,-0.960670341,-0.616908699
0.0625,-0.921592971,-1.10005172
0.065,-0.939038864,-1.40435572
0.0675,-0.621505181,0.176615862
0.07,-0.159078209,-0.310441888
0.0725,0.228336587,0.48378011
0.075,0.705785195,0.46227811
0.0775,1.12833832,1.88564742
0.08,0.821129341,0.242673597
0.0825,0.634808162,1.35329508
0.085,0.717009074,0.998450963
0.0875,-0.215636615,0.184865187
0.09,-0.469586672,-0.242602701
0.0925,-0.834031035,-0.793091042
0.095,-0.979625672,-1.23316871
0.0975,-0.739608427,-1.3173721
0.1,-0.865073966,-0.334520196
0.1025,-0.110630398,-0.437042145
0.105,-0.0617343364,-0.670635586
0.1075,0.61385473,0.0632304645
0.11,0.850301734,0.897026679
0.1125,1.30785135,0.969445604
0.115,1.10014587,0.937664118
0.1175,1.05043703,-0.20475737
0.12,0.296280475,0.543533936
0.1225,-0.0589478084,-0.703914443
0.125,-0.335906897,-0.097548059
0.1275,-0.625976708,-0.602223677
0.13,-0.871052837,-1.00222207
0.1325,-1.01714393,-0.993351598
0.135,-0.657572343,-0.182410976
0.1375,-0.349719099,-0.675095587
0.14,0.0338324459,-0.040993013
0.1425,0.504913801,0.719847673
0.145,0.860688266,1.12408062
0.1475,1.4481625,1.81967942
0.15,0.839893034,1.58515894
0.1525,0.766058059,1.03973039
0.155,-0.0403958765,0.885752793
0.1575,-0.279236233,0.177793861
0.16,-0.677632809,0.238262137
0.1625,-1.0097954,-0.60004224
0.165,-1.00629783,-1.2890298
0.1675,-0.973136834,-1.47681828
0.17,-0.360259176,-0.77066494
0.1725,-0.513377829,-0.49485297
0.175,0.503469154,-0.346870414
0.1775,0.991145791,0.201741174
0.18,0.776779695,0.925601159
0.1825,1.00068666,1.68944971
0.185,0.542526651,0.975756623
0.1875,0.629249694,0.890571974
0.19,-0.207631656,0.242252899
0.1925,-0.658120537,0.189892014
0.195,-0.67870901,-0.98041206
0.1975,-1.32715696,-1.41540569
0.2,-1.18601832,-1.10097633
0.2025,-0.3709605,-1.87177496
0.205,-0.233898706,0.0376973413
0.2075,0.26300172,-0.399249985
0.21,0.826270485,0.583147867
0.2125,0.901473679,0.72114779
0.215,1.00254555,1.01463214
0.2175,0.551637856,0.935128997
0.22,0.572129629,0.64542212
0.2225,-0.118530328,0.499711727
0.225,-0.351669836,-0.543963768
0.2275,-0.923977839,-1.24367631
0.23,-1.01620785,-0.742885768
0.2325,-0.783481298,-1.54755345
0.235,-0.610825488,-1.45126441
0.2375,-0.255794395,-0.37725472
0.24,0.697999661,-0.127264671
0.2425,0.98498966,1.1073705
0.245,0.963293501,0.577935093
0.2475,0.987929724,1.00969042
0.25,0.582676469,1.23125153
0.2525,0.789696298,0.259178415
0.255,0.135288124,-0.229594969
0.2575,-0.653663913,-0.179179663
0.26,-0.654297515,-0.309953866
0.2625,-0.907178285,-0.996116081
0.265,-0.927413883,-0.838204005
0.2675,-0.509079178,-0.914222877
0.27,-0.167190034,-0.544760069
0.2725,0.316809721,-0.163709211
0.275,0.971576338,0.891862817
0.2775,0.881191952,1.08041841
0.28,0.851381333,0.295794484
0.2825,0.937394678,0.643158478
0.285,0.410167078,0.406277932
0.2875,-0.431514805,1.21101746
0.29,-0.339195974,0.201834728
0.2925,-0.757926647,-0.601056025
0.295,-0.902539387,-0.297460113
0.2975,-0.83292929,-0.738882568
0.3,-0.666765802,-1.30238266
0.3025,0.286182227,-0.453733554
0.305,0.371204611,-0.130169996
0.3075,0.814499884,0.609563782
0.31,0.949150038,1.1776068
0.3125,0.786066365,0.950227293
0.315,0.430762193,0.839834709
0.3175,0.196681778,0.76580746
0.32,0.0667474897,0.326836673
0.3225,-1.05457102,0.0901893176
0.325,-0.915661494,0.132751319
0.3275,-0.995512852,-0.462930496
0.33,-0.698661678,-1.25206802
0.3325,-0.130265543,-1.28998158
0.335,0.554557063,-0.814671635
0.3375,0.709298162,0.195772227
0.34,1.2605866,0.311108741
0.3425,1.19760808,0.745976862
0.345,0.638145491,1.33787609
0.3475,0.287843161,0.487044295
0.35,-0.110168563,0.375548603
0.3525,-0.942915075,0.122389826
0.355,-1.02279272,-0.261106122
0.3575,-0.947796605,-1.1821881
0.36,-0.929627324,-0.843445864
0.3625,-0.319656407,-0.671420853
0.365,0.27113535,-1.15943462
0.3675,0.760313815,-0.0720741827
0.37,1.16638853,0.817408548
0.3725,0.877559613,0.611960355
0.375,0.876725167,1.88335534
0.3775,0.149537045,0.870586925
0.38,0.122188791,1.07947913
0.3825,-0.69059102,0.78542802
0.385,-1.02167039,-0.361757407
0.3875,-0.923770744,-1.0094102
0.39,-0.793065701,-0.892028634
0.3925,-0.299553598,-1.00093809
0.395,0.0557126895,-0.994998341
0.3975,0.434633284,0.297675434
0.4,1.28886043,0.0424724617
0.4025,1.00270429,1.02495199
0.405,0.682155239,1.22416005
0.4075,0.600034,0.973182345
0.41,-0.0748931644,1.21621859
0.4125,-0.538214677,0.458275299
0.415,-0.74216445,0.29667736
0.4175,-0.773531469,-0.525177071
0.42,-0.876327259,-0.486144058
0.4225,0.225213957,-1.62028925
0.425,0.107530285,-0.824090038
0.4275,0.46652083,-0.0952591073
0.43,1.03585137,-0.199081093
0.4325,1.03610289,0.193187583
0.435,0.42996266,0.686194249
0.4375,0.389773404,0.858494624
0.44,-0.334006316,1.06922198
0.4425,-0.535584459,0.529459227
0.445,-1.00976018,-0.338617995
0.4475,-1.21696004,-0.388668216
0.45,-0.980955873,-0.653150885
0.4525,-0.17706497,-0.874481918
0.455,0.377321095,-0.912889244
0.4575,0.812923061,-0.0022983757
0.46,1.06045855,-0.0615343874
0.4625,1.02587357,0.901491615
0.465,0.571794149,1.03144447
0.4675,0.193725253,1.33225358
0.47,-0.609035054,0.179568175
0.4725,-0.925994193,0.530273488
0.475,-1.01792659,-0.113322706
0.4775,-0.941600583,-1.07890992
0.48,-0.253872289,-0.715424872
0.4825,0.0403441741,-1.27873652
0.485,0.731380062,-0.51146415
0.4875,0.746635261,-0.259544912
0.49,1.06416807,0.406973385
0.4925,0.924266107,0.713446052
0.495,0.0375462094,1.08359112
0.4975,-0.107758394,0.619728934
0.5,-0.876951995,0.674209371
0.5025,-1.07361802,0.382450227
0.505,-0.8699615,-0.491304074
0.5075,-0.645369673,-0.999290999
0.51,-0.306365251,-0.714365685
0.5125,0.384400201,-0.794084615
0.515,0.776455002,-0.0287351937
0.5175,1.05785007,-0.358564631
0.52,0.759825463,0.606681115
0.5225,0.243503036,0.869994606
0.525,-0.190758107,1.26718397
0.5275,-0.624951324,1.25670905
0.53,-1.08877641,0.291639193
0.5325,-0.636733606,-0.116299623
0.535,-0.605898304,-0.895891003
0.5375,-0.352563992,-0.55663522
0.54,0.236870659,-0.983924472
0.5425,0.636601663,-0.84762859
0.545,0.924983792,-0.680845475
0.5475,0.991219977,0.714479887
0.55,0.619484933,0.919189257
0.5525,-0.17554892,0.804098146
0.555,-0.202068439,0.921977905
0.5575,-1.19340218,0.528440927
0.56,-0.682541226,0.212477392
0.5625,-0.71023036,-0.448684095
0.565,-0.645443655,-1.33172542
0.5675,0.62230304,-0.910808427
0.57,0.749288844,-0.826422445
0.5725,0.964139526,-0.254986341
0.575,1.09644735,-0.353612104
0.5775,0.614326181,0.700014072
0.58,0.136382983,1.14266728
0.5825,-0.515511269,0.840455425
0.585,-0.905466232,0.470258928
0.5875,-0.913171783,-0.586707548
0.59,-0.66910741,-0.338558094
0.5925,-0.269207409,-1.1799303
0.595,0.00760310117,-0.710939873
0.5975,0.805900424,-0.956824849
0.6,1.07004434,-0.598431385
0.6025,0.669921195,0.324407684
0.605,0.466378982,1.01213139
0.6075,-0.348154779,1.19413566
0.61,-0.507625148,0.970153503
0.6125,-0.937821556,0.577796288
0.615,-0.935710115,0.332751215
0.6175,-0.473634455,-0.444733487
0.62,0.00447147033,-1.09017254
0.6225,0.425656174,-1.21011609
0.625,0.931563753,-1.06848329
0.6275,1.03199695,-0.0508513483
0.63,0.770957893,-0.0251946923
0.6325,0.0935861195,0.577821185
0.635,-0.2538632,1.25818025
0.6375,-1.07148899,0.934743017
0.64,-0.887548712,0.870801566
0.6425,-1.02198207,-1.32526396
0.645,-0.224456027,-0.355389363
0.6475,0.39979436,-0.531374518
0.65,0.763457645,-0.99341159
0.6525,0.974586598,-0.415578841
0.655,1.04550608,-0.074989075
0.6575,0.302564859,-0.189354597
0.66,-0.293682844,1.36680034
0.6625,-0.756165418,0.268706521
0.665,-0.974705069,0.743233683
0.6675,-0.847968191,-0.0641034668
0.67,-0.565021806,0.273327751
0.6725,0.204881978,-1.50050691
0.675,0.47624153,-1.59977719
0.6775,0.788775899,-1.15798515
0.68,0.878993683,-0.0329618336
0.6825,0.508041599,0.519677793
0.685,0.321752275,0.873778528
0.6875,-0.889029664,-0.228886391
0.69,-1.03204682,0.892967693
0.6925,-0.790668615,0.0680823094
0.695,-0.65685697,-0.375176354
0.6975,-0.291867937,-0.64855084
0.7,0.797134625,-1.23735412
0.7025,0.693160552,-0.988628205
0.705,1.16871516,-0.716734355
0.7075,0.82857056,0.0673122687
0.71,0.0787035006,-0.590471102
0.7125,-0.470067828,0.617154287
0.715,-1.11236303,0.810608541
0.7175,-1.1207712,0.127252849
0.72,-0.724816984,0.215539757
0.7225,-0.221067451,-0.99996517
0.725,0.581131121,-0.896816671
0.7275,0.784241304,-1.086897
0.73,0.962770154,-1.00626519
0.7325,0.594071776,-0.764985935
0.735,0.448497906,0.535139069
0.7375,-0.492315304,0.646906766
0.74,-0.68257496,1.72135551
0.7425,-0.891330166,1.10626642
0.745,-0.558857634,0.203950053
0.7475,-0.298292628,-0.702764147
0.75,0.396826521,-0.63228113
0.7525,1.00382309,-1.52458505
0.755,1.27618094,-0.888514378
0.7575,0.655713377,0.529215215
0.76,-0.179451364,0.297845632
0.7625,-0.350355168,0.630317582
0.765,-0.60172082,0.290930906
0.7675,-0.974808427,0.247160411
0.77,-0.78759169,0.304241749
0.7725,-0.170685357,-0.866790695
0.775,0.436664898,-0.456469449
0.7775,1.0792356,-0.993749831
0.78,0.909638048,-0.922344752
0.7825,0.486776878,-0.266290537
0.785,0.188856493,0.877243423
0.7875,-0.692316197,0.957417287
0.79,-1.40001645,1.30993121
0.7925,-1.11675851,0.758162161
0.795,-0.275832723,-0.137968824
0.7975,0.141144656,-0.627161099
0.8,0.814647483,-1.03974477
0.8025,1.19428424,-1.26338901
0.805,0.719593512,-0.883728407
0.8075,0.0680013208,0.159349005
0.81,-0.0139358551,0.775603023
0.8125,-0.479066607,1.13737615
0.815,-1.05234671,0.866506366
0.8175,-0.947892198,0.453506878
0.82,-0.129634936,-0.131255341
0.8225,0.791128073,-0.75604951
0.825,0.694123522,-1.15304188
0.8275,1.16026602,-1.11199099
0.83,0.720104207,0.0410404649
0.8325,0.0401895962,-0.0801175462
0.835,-0.726013658,0.520949954
0.8375,-1.09549698,1.20639001
0.84,-0.902197256,0.796287071
0.8425,-0.932596281,-0.253637447
0.845,0.439800294,-0.325733828
0.8475,0.946936042,-0.118933143
0.85,1.27428184,-1.1092367
0.8525,1.02107183,-0.477072711
0.855,0.53438963,-0.442877309
0.8575,-0.597101229,0.424848468
0.86,-0.728362834,0.715046112
0.8625,-0.726523077,1.36883335
0.865,-0.611263324,0.325828101
0.8675,-0.105621331,-0.153196122
0.87,0.310771754,-0.903312933
0.8725,0.982870889,-1.58822632
0.875,0.758395646,-1.4869405
0.8775,0.490082389,-0.16302327
0.88,-0.455443384,0.664393841
0.8825,-0.282188374,0.238196974
0.885,-0.966118349,1.54332055
0.8875,-0.469298922,1.365184
0.89,-0.230190648,0.670824371
0.8925,0.648373411,-0.880563677
0.895,0.910245834,-1.20485125
0.8975,1.0398041,-0.724521014
0.9,0.683116008,-1.08320042
0.9025,-0.374565977,0.00860275247
0.905,-0.834978222,0.510105368
0.9075,-0.922447197,1.03076668
0.91,-0.782256417,1.14121135
0.9125,-0.108636053,0.801926046
0.915,0.389066053,-0.477156203
0.9175,1.04543518,-0.505671959
0.92,1.12043075,-1.05407471
0.9225,0.195075857,-0.541892183
0.925,-0.341589552,-0.0875163486
0.9275,-1.25813455,1.08852889
0.93,-0.841180112,0.526557233
0.9325,-0.667594799,0.815679739
0.935,0.120867341,0.663572681
0.9375,0.656515024,-1.21972191
0.94,1.31726952,-1.19694102
0.9425,0.720814307,-0.430553089
0.945,0.405052608,-0.442642218
0.9475,-0.630069552,-0.52551626
0.95,-0.890730739,0.184777279
0.9525,-0.772818837,1.20153786
0.955,-0.211172482,1.32693842
0.9575,0.226963536,-0.0861548586
0.96,0.986033867,-0.858191105
0.9625,0.923742446,-1.4852119
0.965,0.983662792,-1.05101134
0.9675,0.115975238,-0.671060842
0.97,-0.72986984,0.0544399391
0.9725,-0.873858671,0.667713931
0.975,-1.00186025,1.55948335
0.9775,0.066590033,0.753350367
0.98,0.219350275,0.573999573
0.9825,0.89447257,-0.50727325
0.985,1.01623136,-0.537349363
0.9875,0.270941406,-1.03906359
0.99,-0.256599076,0.112822438
0.9925,-1.01632031,0.456585635
0.995,-1.04694427,0.98094473
0.9975,-0.739920495,0.766960355
1,-0.0642171148,1.04938107
1.0025,0.517255734,0.37226888
1.005,1.05586015,-0.657427613
1.0075,0.798247065,-1.35294274
1.01,0.327611422,-1.28520148
1.0125,-0.415784236,0.214723326
1.015,-0.979888573,0.130132135
1.0175,-0.957336208,0.915991985
1.02,-0.450191436,0.878301758
1.0225,0.600923751,0.277973134
1.025,0.777967352,0.0761696159
1.0275,1.1719002,-0.948092638
1.03,0.480309637,-1.22497643
1.0325,-0.271442374,-0.5776562
1.035,-0.979396499,0.0156098946
1.0375,-0.918881883,0.304733315
1.04,-0.735687253,1.49083817
1.0425,-0.408668876,0.857848536
1.045,0.609082874,0.342701016
1.0475,0.887941441,-0.466252135
1.05,0.579479754,-1.07603555
1.0525,-0.140957682,-0.750390014
1.055,-0.645560736,-0.364425496
1.0575,-0.824814151,0.810458028
1.06,-0.934422069,0.702744111
1.0625,-0.345881533,0.515461889
1.065,1.0164367,0.361169321
1.0675,0.750959536,-0.542027417
1.07,0.571357036,-0.810364383
1.0725,-0.0683112209,-0.944878773
1.075,-0.50608915,-0.566631537
1.0775,-1.18881153,-0.551213016
1.08,-0.723178994,0.751353766
1.0825,-0.524312723,0.590262479
1.085,0.490392679,0.944980931
1.0875,1.13312677,-0.501249765
1.09,0.866179421,-0.724331465
1.0925,-0.0664135846,-0.599077516
1.095,-0.396912911,-0.541866112
1.0975,-0.961377729,-0.436046428
1.1,-0.928356524,0.872952345
1.1025,-0.0587129212,0.851397729
1.105,0.525033692,0.344704846
1.1075,0.707471215,0.0313197673
1.11,0.619623291,-0.625130643
1.1125,0.46009842,-1.62762235
1.115,-0.6304115,-1.07730043
1.1175,-1.08478796,-0.167258623
1.12,-0.926186975,-0.0168222142
1.1225,-0.0614273535,0.92468593
1.125,0.430784485,0.111767304
1.1275,0.737282547,0.0288720655
1.13,0.748534656,0.0205715537
1.1325,0.539891542,-1.39107372
1.135,-0.298066185,-0.6194625
1.1375,-0.887982024,-0.281222689
1.14,-0.916252803,0.949592946
1.1425,-0.00434148967,0.813714805
1.145,0.673585056,0.430855281
1.1475,0.998251799,0.3416427
1.15,0.657022938,-0.19619645
1.1525,-0.0682478143,-1.66950532
1.155,-0.73380003,-1.29814588
1.1575,-1.22694092,0.226548237
1.16,-0.628567238,0.155447243
1.1625,0.00574985281,1.07716435
1.165,0.732522318,0.746400065
1.1675,1.07873136,0.572947588
1.17,0.45197995,0.00829808954
1.1725,-0.405717685,-1.07138266
1.175,-1.105252,-1.02949394
1.1775,-0.89414173,-0.00379430491
1.18,-0.661024319,0.88088086
1.1825,0.197980253,1.04586297
1.185,1.03670538,0.651850077
1.1875,1.21696052,0.256520308
1.19,0.412766169,-0.728807236
1.1925,-0.567063781,-1.43145888
1.195,-1.10622213,-0.37228625
1.1975,-0.845706652,0.649720684
1.2,-0.0484849591,0.769058806
1.2025,0.732044093,1.41150214
1.205,1.07825381,0.343688522
1.2075,0.879729579,-0.643187594
1.21,-0.334763215,-0.976717338
1.2125,-0.480896514,-0.847809827
1.215,-1.46748806,-0.547140846
1.2175,-0.56326016,0.785116936
1.22,0.0266536088,1.0169315
1.2225,0.838190277,0.817104162
1.225,0.999200282,0.819702773
1.2275,0.145286506,-0.543778756
1.23,-0.574109641,-1.04186024
1.2325,-0.932389363,-0.666104825
1.235,-0.977717074,-0.854536134
1.2375,0.182913723,0.721060941
1.24,1.08730251,1.26362443
1.2425,0.846699743,0.779064249
1.245,0.523499639,-0.465195507
1.2475,-0.350406907,-0.517230793
1.25,-1.02811927,-1.88101383
1.2525,-0.821830965,-0.510065924
1.255,-0.494474169,-0.165838094
1.2575,0.283516003,0.774249828
1.26,1.12044581,1.3113924
1.2625,0.854472275,0.326968834
1.265,-0.134783247,0.0737003434
1.2675,-1.22769524,-0.520050732
1.27,-0.993263845,-0.982105878
1.2725,-0.60714842,-0.218606309
1.275,0.318857922,1.45134516
1.2775,0.914752179,0.315543831
1.28,0.98232658,0.532553704
1.2825,0.282505691,-0.482343095
1.285,-0.3410297,-1.07921203
1.2875,-1.15952124,-1.580381
1.29,-1.0004514,0.018297148
1.2925,0.28571632,-0.235581009
1.295,0.837042356,0.981615984
1.2975,0.816382961,0.685073547
1.3,0.294638652,0.49382622
1.3025,-0.615797264,-1.70070408
1.305,-1.12734889,-1.08694426
1.3075,-0.937711069,-0.497095552
1.31,-0.0624915926,0.346966109
1.3125,0.700177314,0.997763042
1.315,1.14325254,1.68607592
1.3175,0.45010008,0.531051646
1.32,-0.455312724,-0.721288363
1.3225,-0.821365351,-1.74112157
1.325,-1.15912037,-1.26487968
1.3275,-0.0172167452,0.406194339
1.33,0.917826214,0.95835249
1.3325,1.07919512,0.75623446
1.335,0.460733926,0.49177329
1.3375,-0.740902644,-0.507444515
1.34,-0.96370258,-0.850475192
1.3425,-0.716825872,-1.5218585
1.345,0.35207496,-0.221303152
1.3475,0.720278989,0.75128203
1.35,0.984713177,1.28658385
1.3525,0.428939935,0.813958737
1.355,-0.637461381,-0.592163665
1.3575,-0.88230963,-0.977076741
1.36,-0.548776964,-0.784269223
1.3625,-0.101353972,0.295207939
1.365,0.806697142,0.740861101
1.3675,0.905675598,1.21798295
1.37,0.136380826,1.01697445
1.3725,-0.751343071,-0.965885976
1.375,-0.989538054,-0.621244807
1.3775,-0.683197698,-1.1124299
1.38,0.340897093,0.682848523
1.3825,0.976753311,0.642199546
1.385,0.857152279,0.808784234
1.3875,0.0445373422,0.614423371
1.39,-0.718100879,-0.475710153
1.3925,-0.823956399,-0.59793926
1.395,-0.508316196,-0.506826301
1.3975,0.501190689,0.0332983536
1.4,0.852925369,0.92017552
1.4025,0.964666516,0.639986434
1.405,-0.0688373404,0.14627064
1.4075,-1.11744084,-0.727022023
1.41,-1.18965426,-0.585180896
1.4125,-0.335012543,-0.167437493
1.415,0.807283903,0.291673015
1.4175,0.919502287,1.09290949
1.42,0.302419264,0.961588551
1.4225,-0.227187356,-0.158241615
1.425,-0.9973327,-0.162047184
1.4275,-0.387079823,-0.844203885
1.43,0.269837498,-0.138076604
1.4325,0.904033044,0.615431281
1.435,0.828331866,0.166855006
1.4375,0.11526355,1.06593847
1.44,-1.17832882,0.186882058
1.4425,-1.19476959,-0.970023774
1.445,-0.112524008,-0.774339459
1.4475,0.479706947,-0.0443724839
1.45,1.03701613,0.357572202
1.4525,0.264597108,0.470066387
1.455,-0.172746739,0.384870418
1.4575,-0.809770885,-0.75964499
1.46,-0.615294595,-0.779087002
1.4625,0.262535952,0.0984348491
1.465,0.857793858,0.697947873
1.4675,1.07833736,1.22678139
1.47,-0.0223951881,0.241108719
1.4725,-0.553240779,0.749933994
1.475,-1.03091287,-1.19749034
1.4775,-0.386292525,-0.926257308
1.48,0.728262027,-0.101851146
1.4825,1.16475768,0.100561655
1.485,0.524137505,0.855927532
1.4875,-0.685031577,0.521266253
1.49,-1.40643829,-0.210678628
1.4925,-0.480254714,-0.759608953
1.495,0.534965368,-0.636121469
1.4975,1.12300645,0.502080217
1.5,0.924524004,1.16325145
1.5025,0.0147584907,1.00181508
1.505,-0.864707766,-0.43526581
1.5075,-0.626018079,0.0894502517
1.51,0.139848378,-0.64958175
1.5125,0.665933138,-0.456267479
1.515,1.10113104,0.669333051
1.5175,-0.31001051,0.892766884
1.52,-0.823371992,0.367065212
1.5225,-1.18962677,-0.745275704
1.525,-0.0725148096,-1.33728583
1.5275,0.656536878,-0.139714431
1.53,0.936368809,0.162310664
1.5325,0.490932374,0.845272121
1.535,-0.779176582,1.30667366
1.5375,-0.902863961,0.251801866
1.54,-0.277667636,-1.31730815
1.5425,0.639783674,-0.891621585
1.545,1.15428064,0.039798633
1.5475,0.526416863,0.640897246
1.55,-0.502503423,0.98353198
1.5525,-0.873093002,-0.63186588
1.555,-0.161630213,-0.896858546
1.5575,0.115099418,-1.28554105
1.56,1.02867631,-0.254637993
1.5625,0.672005991,0.622057551
1.565,-0.503618616,1.38270411
1.5675,-0.765234318,0.730522782
1.57,-0.546543917,-0.527683532
1.5725,0.226775683,-0.587517211
1.575,1.14536832,-0.490949643
1.5775,0.775606026,0.229766096
1.58,-0.655010471,0.6530918
1.5825,-0.793625814,0.273956171
1.585,-0.216672065,-0.875191382
1.5875,0.0613853997,-0.607422831
1.59,0.908464692,-0.740759031
1.5925,0.527795443,-0.0881145397
1.595,-0.422273473,0.921564422
1.5975,-1.3955114,1.11539512
1.6,-0.921166707,-0.376300116
1.6025,0.496238075,-1.11063571
1.605,1.19131057,-0.50411093
1.6075,0.860536993,-0.416344279
1.61,-0.00782468736,1.44937742
1.6125,-0.9662445,1.31804431
1.615,-0.519667951,-0.858522516
1.6175,0.644239265,-0.846336103
1.62,1.16469198,0.252900403
1.6225,0.821537741,0.246774136
1.625,-0.89086094,1.21135514
1.6275,-1.04963818,0.148691638
1.63,-0.578405206,-0.643858149
1.6325,0.430643495,-1.06128071
1.635,1.15596519,-0.876857586
1.6375,0.515730727,0.0704240664
1.64,-0.532366229,1.61758459
1.6425,-0.630825412,0.566793619
1.645,-0.746348116,0.189386878
1.6475,0.518894883,-0.575722037
1.65,0.829608949,-1.09143084
1.6525,0.31622698,1.31164178
1.655,-0.645998399,1.50681291
1.6575,-1.06659244,1.23375915
1.66,-0.31425947,-0.869073199
1.6625,0.731632099,-1.67706563
1.665,0.585242819,-0.745930442
1.6675,-0.137777059,0.00514539884
1.67,-1.02878835,1.12176767
1.6725,-0.855782315,0.218723987
1.675,0.392289225,-0.254581015
1.6775,0.877798463,-1.04692392
1.68,0.634221182,-0.526899315
1.6825,-0.299449428,0.0948203917
1.685,-0.81834671,0.880396567
1.6875,-1.01326417,0.221147962
1.69,0.588093636,-0.764883017
1.6925,0.704482026,-1.24601727
1.695,0.143569304,-0.0708505246
1.6975,-0.371673179,1.33816364
1.7,-1.02921665,0.297535029
1.7025,-0.222561752,-0.393223425
1.705,0.635459468,-0.910051402
1.7075,0.953217324,-1.23819825
1.71,-0.0197846531,0.498928333
1.7125,-0.628444306,1.19445471
1.715,-0.724914839,0.578836993
1.7175,0.00633533842,-0.20048061
1.72,1.32417971,-1.07810494
1.7225,0.438602007,-1.15134534
1.725,-0.465801573,1.30797568
1.7275,-1.1327921,0.949094053
1.73,-0.744155167,0.546781218
1.7325,0.664656278,-1.03098462
1.735,1.01711958,-0.582452183
1.7375,0.119246595,0.272019277
1.74,-1.0557187,0.847587897
1.7425,-0.787181507,0.72248997
1.745,0.182739386,-0.375644391
1.7475,0.660021578,0.118341766
1.75,0.318615844,-0.938260489
1.7525,-0.308438985,-0.107805836
1.755,-1.19524474,1.72809399
1.7575,-0.444249974,0.431344597
1.76,0.65998037,-0.258790849
1.7625,1.08711399,-1.89020866
1.765,0.0240998096,-0.616341203
1.7675,-0.845196638,0.427272152
1.77,-1.25689151,0.85222614
1.7725,0.0600359381,0.0309556471
1.775,1.10987985,-1.06676782
1.7775,0.535795548,-1.29469163
1.78,-0.788629521,0.162207574
1.7825,-1.21254684,0.399047735
1.785,0.0955408048,-0.0127996948
1.7875,0.989395407,-0.298999026
1.79,0.969321493,-0.882852099
1.7925,-0.241076975,-0.136088733
1.795,-0.877289032,0.969544
1.7975,-0.796373062,0.783999329
1.8,0.874316799,0.192652084
1.8025,0.774374662,-0.887165532
1.805,0.263266958,-0.728355989
1.8075,-0.786919741,0.0935627439
1.81,-0.572777424,0.833528779
1.8125,0.0826318006,0.709464783
1.815,1.11233182,-0.882165135
1.8175,0.549061681,-1.27401062
1.82,-0.419102367,-0.259964304
1.8225,-0.571903401,0.857591903
1.825,-0.21913361,0.685258682
1.8275,0.984359717,0.057511996
1.83,0.45162207,-0.997265686
1.8325,-0.451576117,-0.736547543
1.835,-1.35069971,1.04150062
1.8375,-0.533752915,0.697523647
1.84,0.77608165,0.77859239
1.8425,1.26124032,-1.31080365
1.845,-0.0284180792,-0.497717678
1.8475,-0.839455051,-0.0426189471
1.85,-0.768646247,1.21013843
1.8525,0.878307921,1.00258472
1.855,0.763465956,-0.0288642282
1.8575,-0.0685504457,-0.507350449
1.86,-0.883108789,-0.169058911
1.8625,-0.776546315,1.04338258
1.865,0.464737337,0.0633610111
1.8675,1.32020235,-0.388863419
1.87,0.416347506,-1.24284592
1.8725,-0.952383361,-0.74984381
1.875,-0.69589262,0.697718981
1.8775,0.345237397,0.693361813
1.88,0.820516449,-0.124969351
1.8825,0.153203373,-0.36981153
1.885,-0.801301051,-0.384985376
1.8875,-0.836515513,0.85648997
1.89,0.13005915,0.357072583
1.8925,1.02540193,-0.0389834173
1.895,0.317444815,-1.31454112
1.8975,-0.806156692,-0.822070403
1.9,-1.01184562,0.0100817064
1.9025,0.383580217,1.55756516
1.905,0.997803821,-0.307526883
1.9075,0.599684277,-0.889526765
1.91,-0.912508823,-0.927899836
1.9125,-0.432052705,0.460239228
1.915,-0.0229778523,0.908971101
1.9175,1.11071233,0.152488667
1.92,0.194388976,-0.548321311
1.9225,-0.830737925,-1.16012266
1.925,-0.865157958,0.050938403
1.9275,0.0101146324,1.58381675
1.93,0.916923662,0.0907650701
1.9325,0.195719345,-0.715761639
1.935,-0.677239373,-1.00396602
1.9375,-0.874912466,0.218119454
1.94,0.291949433,1.01488382
1.9425,1.10864671,-0.131045778
1.945,0.265949621,-1.10764059
1.9475,-0.819642671,-0.0083024086
1.95,-1.03892138,-0.533009555
1.9525,0.410685592,1.46391837
1.955,1.00518643,0.401458412
1.9575,0.109044182,-0.763636416
1.96,-1.00464933,-0.987374346
1.9625,-0.290987445,0.115296559
1.965,0.600611244,0.974051248
1.9675,1.04242672,0.74457521
1.97,-0.151586996,-1.01704389
1.9725,-0.909114224,-0.700887443
1.975,-0.42089755,0.0113273912
1.9775,0.197820238,2.11733677
1.98,0.961648436,0.259671562
1.9825,-0.428788662,-0.715837409
1.985,-1.16125849,-1.17366736
1.9875,-0.000308920014,0.281427975
1.99,1.08998128,0.960331115
1.9925,0.908585219,0.358294067
1.995,-0.6858546,-0.285398464
1.9975,-0.848238712,-0.226946069
2,-0.143567805,0.279551258
2.0025,1.1061109,1.3069841
2.005,0.630090338,-0.331475649
2.0075,-0.607379399,-0.758505644
2.01,-0.79791762,-0.277054996
2.0125,0.601606043,-0.0245854335
2.015,0.84398712,1.46659784
2.0175,0.117383525,-0.526330284
2.02,-0.792467609,-1.64809901
2.0225,-0.655651454,-0.217227327
2.025,0.29945981,1.05153255
2.0275,0.917538228,1.29669553
2.03,-0.457474778,-0.853754383
2.0325,-0.670920701,-1.12851471
2.035,0.209089639,-0.536864488
2.0375,1.10732253,0.92047953
2.04,0.815699254,0.815293151
2.0425,-0.763971149,-0.741593534
2.045,-0.755714529,-1.35414714
2.0475,-0.0966134946,0.25030078
2.05,1.05989605,0.976845646
2.0525,0.263766032,0.0235538272
2.055,-0.920950651,-1.26052471
2.0575,-0.252813924,-0.706938287
2.06,0.859516344,-0.114063703
2.0625,0.45331977,0.763011703
2.065,-0.446100452,-0.629852734
2.0675,-0.622672312,-0.986857712
2.07,-0.268455362,0.438471601
2.0725,0.942219229,1.23194688
2.075,0.340335102,0.801216923
2.0775,-0.860156886,-0.837137179
2.08,-0.310830081,-0.862204417
2.0825,0.404199479,-0.202572045
2.085,0.729777543,0.907115217
2.0875,-0.307337715,0.73752516
2.09,-1.13063641,-0.365157344
2.0925,-0.250166989,-0.451400217
2.095,0.962489295,1.00939557
2.0975,0.427605925,0.358405089
2.1,-0.750255072,-0.219926346
2.1025,-0.973701517,-0.333594032
2.105,0.521304325,-0.537288209
2.1075,0.808234991,0.985163322
2.11,0.0130213805,0.799701417
2.1125,-1.35343125,-1.14327574
2.115,-0.279274822,-0.528521039
2.1175,0.966990314,0.42712542
2.12,0.483768466,0.432452602
2.1225,-0.800638249,-0.69432715
2.125,-0.843358057,-0.866975069
2.1275,0.804111548,-0.414265464
2.13,1.20157253,0.955644587
2.1325,-0.552706532,0.115636878
2.135,-0.87846433,0.161152221
2.1375,0.137115878,-1.61335772
2.14,0.999611625,0.414487148
2.1425,0.58239044,0.647695874
2.145,-1.07874749,-0.0397294313
2.1475,-0.559442188,-1.81515222
2.15,0.451931165,-0.475538592
2.1525,0.942980986,0.980826169
2.155,-0.135783855,0.350957354
2.1575,-0.907391629,-1.25432075
2.16,0.450501487,-0.635924181
2.1625,1.08315559,0.619751902
2.165,0.158031608,1.30434217
2.1675,-0.689405039,-0.210769961
2.17,-0.280347931,-0.80395997
2.1725,1.18188111,0.596130369
2.175,0.494040955,0.755016847
2.1775,-0.705625751,0.387444982
2.18,-0.724495192,-0.831729668
2.1825,0.401943325,-0.228550751
2.185,0.801262845,0.113152566
2.1875,-0.260685461,0.78206551
2.19,-0.897731589,0.25091681
2.1925,0.192062314,-1.36363292
2.195,0.628769939,0.722092796
2.1975,0.29217248,1.18339368
2.2,-1.02703375,0.207114037
2.2025,-0.153595525,-0.564123848
2.205,0.904347737,-0.657913829
2.2075,0.0976670938,1.09461798
2.21,-1.05106242,0.299879345
2.2125,-0.522980588,-0.35063272
2.215,0.803842509,-0.110687843
2.2175,0.763847629,0.381644796
2.22,-0.713341613,0.639786232
2.2225,-0.615762901,0.17738112
2.225,0.489215643,-1.06824565
2.2275,0.77359172,0.275132645
2.23,-0.369768248,0.656298909
2.2325,-0.665740805,0.263379214
2.235,0.429982037,-1.60843814
2.2375,0.684216078,-0.149445958
2.24,-0.133661237,0.464801591
2.2425,-1.20496218,0.111720028
2.245,-0.0547693323,-0.771098774
2.2475,0.968811747,0.264760473
2.25,0.123976838,0.900743706
2.2525,-0.973225615,1.08447532
2.255,-0.0602122002,-0.725329543
2.2575,0.975929337,-0.418859085
2.26,0.434521809,0.51368547
2.2625,-0.906366294,0.796701992
2.265,-0.737206793,-0.944623067
2.2675,1.13739727,-0.741761973
2.27,0.746139043,-0.071219064
2.2725,-0.880844946,0.216435064
2.275,-0.202996932,-0.0678850847
2.2775,1.18315424,-1.3267134
2.28,0.771152963,-0.149804102
2.2825,-0.851491647,1.05449153
2.285,-0.402984254,0.650389242
2.2875,0.61359111,-0.857385947
2.29,0.745496496,-0.156276079
2.2925,-0.550254944,0.976581472
2.295,-0.553261517,0.138805093
2.2975,0.420188973,-0.482042671
2.3,0.833496518,-1.07213085
2.3025,-0.723382714,0.925195343
2.305,-1.04436237,0.854469689
2.3075,0.417671861,-1.12948167
2.31,0.901147025,-0.115991998
2.3125,-0.392710594,1.75493596
2.315,-0.818347799,0.789436923
2.3175,0.619182125,-0.640610205
2.32,0.793988377,-1.01350762
2.3225,-0.494614055,0.600359469
2.325,-0.686508919,0.62164335
2.3275,0.582107285,-0.586547313
2.33,0.884230322,-0.595869788
2.3325,-0.402488961,0.82593405
2.335,-0.968273946,0.902902907
2.3375,0.628398996,-0.524680602
2.34,0.805866895,-1.09992091
2.3425,-0.550818336,0.794353862
2.345,-1.01418591,1.41589367
2.3475,0.325765778,-0.159355116
2.35,0.678989341,-0.507519218
2.3525,-0.718229758,0.586363266
2.355,-0.979718079,0.790320063
2.3575,0.711933074,-0.138498505
2.36,0.729199342,-0.986593074
2.3625,-1.06379657,0.570785075
2.365,-0.787855501,1.68970733
2.3675,0.677498227,-0.95792551
2.37,0.788373759,-1.03958766
2.3725,-0.507058063,0.879927474
2.375,-0.731705548,0.611841112
2.3775,0.888318295,-0.308112415
2.38,0.445097415,-1.2463905
2.3825,-0.821528121,0.301156731
2.385,-0.756460718,0.587638723
2.3875,0.779876151,-1.1476593
2.39,0.571634395,-1.18700757
2.3925,-1.13225176,0.869519195
2.395,-0.483971579,0.933927487
2.3975,0.962439387,-0.747056437
2.4,0.314749863,0.0706890357
2.4025,-1.08786616,0.425366871
2.405,-0.212252919,1.02487634
2.4075,0.800641859,-0.770992112
2.41,0.0319258629,-0.964024798
2.4125,-1.08130598,0.755710242
2.415,-0.00168651851,0.280037815
2.4175,1.01120745,-1.07379977
2.42,-0.27718268,-1.0964878
2.4225,-0.958173946,0.557924666
2.425,0.683171593,0.367388057
2.4275,0.807440259,-1.21993327
2.43,-0.602324719,-0.0148779063
2.4325,-0.672892197,1.10652677
2.435,0.626495822,0.520524155
2.4375,0.823878881,-1.32034818
2.44,-0.7772405,-0.071981866
2.4425,-0.209418825,1.04628441
2.445,0.941702333,0.474787288
2.4475,0.209070021,-0.808509725
2.45,-1.08135306,-0.286173229
2.4525,-0.127676101,0.786903841
2.455,0.9626767,-0.692103184
2.4575,-0.104696854,-0.669973459
2.46,-1.06323776,0.590753801
2.4625,0.631409386,0.985006367
2.465,0.727133786,-0.333228394
2.4675,-0.558074702,-0.764411136
2.47,-0.753259203,1.04368227
2.4725,0.775689969,1.50304228
2.475,0.582819927,-0.413597913
2.4775,-0.85473964,-0.0453820142
2.48,-0.155041052,1.16106682
2.4825,0.875651588,-0.0755392829
2.485,0.21418408,-0.523195448
2.4875,-1.02378996,0.520466443
2.49,0.0375008162,0.552966506
2.4925,0.93347646,-0.121633057
2.495,-0.354431049,-0.932153807
2.4975,-0.864416434,0.89315702
"""]
if __name__ == "__main__":
    main()
