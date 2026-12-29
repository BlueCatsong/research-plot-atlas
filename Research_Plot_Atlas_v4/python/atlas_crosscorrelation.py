"""互相关延迟图  /  Cross-correlation   ·   crosscorrelation
信号时延
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_crosscorrelation.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   spectrum   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   prism   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   ember   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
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
        "palette": "spectrum",
        "rows": 1000,
        "cols": 3,
        "seed": 1972782960,
    },
    {
        "name": "中频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "prism",
        "rows": 1000,
        "cols": 3,
        "seed": 1822365386,
    },
    {
        "name": "高频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "ember",
        "rows": 1000,
        "cols": 3,
        "seed": 462956124,
    },
]
KEY = "crosscorrelation"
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
0,-0.0295686858,-1.2340383
0.0025,0.415401946,-0.591425035
0.005,1.07141236,-0.61970202
0.0075,1.3471514,-0.0693935122
0.01,1.51398892,-0.898181238
0.0125,1.3620031,-1.12516062
0.015,1.04666644,-1.15915367
0.0175,0.89487026,0.0619453316
0.02,0.35895585,0.256952221
0.0225,0.115067211,1.08881836
0.025,-0.309176019,1.26413061
0.0275,-0.502487892,1.4643297
0.03,-0.651878251,1.35162311
0.0325,-0.585296749,1.02169724
0.035,-0.202984932,1.03885255
0.0375,0.0310926608,0.200903923
0.04,0.151144473,-0.0757054351
0.0425,0.465551335,0.472033417
0.045,0.608699553,-0.4365001
0.0475,0.668695063,-0.852854265
0.05,0.738704197,-0.714840364
0.0525,0.326227686,-0.154692542
0.055,0.0947914307,0.483534404
0.0575,-0.647582651,-0.313406512
0.06,-0.924511561,0.434596836
0.0625,-1.18967121,0.538372305
0.065,-1.34976902,0.793990257
0.0675,-1.35007809,1.35447416
0.07,-1.15246761,0.257538496
0.0725,-0.849942565,0.309403291
0.075,-0.503947055,-0.492324832
0.0775,0.0399558116,-1.03882406
0.08,0.670538615,-1.38714363
0.0825,0.928264449,-1.45719014
0.085,1.38721981,-1.44670276
0.0875,1.30478064,-1.3217813
0.09,1.28889348,-1.3070022
0.0925,1.12841979,-0.747538533
0.095,0.716573935,0.545549637
0.0975,0.366244446,0.739845887
0.1,-0.00122860908,0.875709507
0.1025,-0.490016106,1.15843202
0.105,-0.705914264,1.39169569
0.1075,-0.665103037,1.32911271
0.11,-0.546788691,1.25151238
0.1125,-0.506324634,0.875611079
0.115,-0.0867831504,0.351125614
0.1175,0.114776388,-0.168428123
0.12,0.178125775,-0.849396269
0.1225,0.390305316,-0.503419469
0.125,0.414438625,-0.314819692
0.1275,0.409860829,-1.06471219
0.13,0.0882518663,-0.370611066
0.1325,-0.212065593,-0.234567976
0.135,-0.525952398,0.734003255
0.1375,-0.974889571,0.449975171
0.14,-1.15582089,-0.0738610113
0.1425,-1.01840008,0.0798529879
0.145,-1.23200806,0.378467531
0.1475,-0.722196956,-0.199577212
0.15,-0.323490187,0.302157226
0.1525,0.195705238,-0.690932571
0.155,0.611818615,-0.81253103
0.1575,0.999581009,-1.14998136
0.16,1.3632074,-1.00057217
0.1625,1.53082382,-0.927076219
0.165,1.45427429,-0.272111206
0.1675,1.26757473,-0.296100618
0.17,0.778551328,0.0237082616
0.1725,0.296991473,0.598564682
0.175,-0.239162731,0.933848791
0.1775,-0.800011832,0.872027278
0.18,-1.27230926,1.60901157
0.1825,-1.17453862,1.29960357
0.185,-1.27351135,0.279495356
0.1875,-1.08421634,0.599725845
0.19,-0.927197781,0.784786193
0.1925,-0.590401429,-0.277057995
0.195,-0.190058377,-0.519923082
0.1975,0.328819551,-1.30852561
0.2,0.428224367,-1.07530541
0.2025,0.876215589,-1.07862759
0.205,0.973542493,-0.791835226
0.2075,0.611173646,-0.850260121
0.21,0.424001411,-0.890866887
0.2125,-0.0143686439,0.190984738
0.215,-0.0112243132,0.130234411
0.2175,-0.339375616,-0.237986597
0.22,-0.593184792,0.831355466
0.2225,-0.332392182,0.578694496
0.225,-0.332532494,0.70918279
0.2275,-0.172851297,0.383179065
0.23,0.0812388425,0.0827526257
0.2325,0.529852722,-0.275484532
0.235,0.717456606,-0.397008758
0.2375,0.717915519,-0.343450669
0.24,0.846537866,-0.136478644
0.2425,0.614115601,0.203514456
0.245,0.310386934,-0.449437114
0.2475,-0.131018518,0.428808423
0.25,-0.558038866,0.289585257
0.2525,-1.05950752,0.344785172
0.255,-1.27092012,0.504183239
0.2575,-1.46688682,0.431006107
0.26,-1.10885268,0.19993636
0.2625,-0.757368356,0.785036154
0.265,-0.421042008,-0.576923724
0.2675,-0.0880722506,-0.728035982
0.27,0.503156538,-1.44582743
0.2725,1.00985016,-0.974135446
0.275,1.30589705,-1.98492549
0.2775,1.64302822,-1.55660088
0.28,1.41783769,-0.799451806
0.2825,1.28802011,-0.525068265
0.285,0.984351182,-0.266373167
0.2875,0.445199667,0.714217056
0.29,-0.124400312,0.701411045
0.2925,-0.599496684,1.57187153
0.295,-1.12098148,1.49593212
0.2975,-1.40372998,1.03921207
0.3,-1.43828145,1.5983001
0.3025,-1.3471924,1.30101457
0.305,-0.870041635,0.900433553
0.3075,-0.594575547,-0.770578637
0.31,0.172011803,-1.11031624
0.3125,0.356369012,-1.56153628
0.315,0.912448619,-1.08964969
0.3175,1.07807845,-1.12687456
0.32,1.07383439,-1.22647412
0.3225,0.911261359,-0.950740433
0.325,0.780756247,-0.565268371
0.3275,0.383461717,0.601064923
0.33,0.0854033938,-0.12923324
0.3325,-0.134395947,1.3775209
0.335,-0.562833229,1.31365717
0.3375,-0.662666685,1.00527465
0.34,-0.492237567,0.744186153
0.3425,-0.640864011,0.786974797
0.345,-0.348545788,0.572207131
0.3475,-0.261037941,0.219737949
0.35,0.155215705,-0.0891935846
0.3525,0.439273846,-0.602689281
0.355,0.264512221,-0.468050028
0.3575,0.52506577,-0.632420704
0.36,0.501480888,-0.596125903
0.3625,0.0956546367,-0.74480217
0.365,0.0361398421,-0.687368528
0.3675,-0.213901705,0.046563476
0.37,-0.43809728,0.120274569
0.3725,-0.638759324,0.428063565
0.375,-0.59087285,0.23941524
0.3775,-0.167857153,0.614851672
0.38,-0.16637389,-0.473817402
0.3825,0.0911721626,0.211434812
0.385,0.464017271,-0.197318584
0.3875,0.540605296,-0.544825354
0.39,0.658332478,-0.635744889
0.3925,0.765855882,-0.515997267
0.395,0.667096543,-0.0373097679
0.3975,0.390502024,0.27596857
0.4,-0.0249284753,0.0515870027
0.4025,-0.351662079,0.523531811
0.405,-0.717440951,0.321407945
0.4075,-0.938791695,0.665324094
0.41,-0.999671459,1.52397981
0.4125,-1.16339111,-0.0763728692
0.415,-0.763629351,0.28770791
0.4175,-0.447158147,-0.324701142
0.42,-0.0924092037,0.199349273
0.4225,0.367710051,-0.678430081
0.425,0.759809936,-0.947341706
0.4275,1.04249327,-1.22950677
0.43,1.24584891,-1.13540654
0.4325,1.17209232,-0.776109863
0.435,0.998485421,0.0716244045
0.4375,0.614137548,0.139729236
0.44,0.0339370129,0.466333182
0.4425,-0.517929729,0.950776678
0.445,-0.971006918,0.884886246
0.4475,-1.37779117,2.30993551
0.45,-1.29679066,0.969792847
0.4525,-1.332465,0.652973466
0.455,-1.03867959,0.746152489
0.4575,-0.733869378,0.570256049
0.46,0.0334859459,-0.901251315
0.4625,0.366284201,-1.38602311
0.465,1.05141982,-1.07263977
0.4675,1.30129212,-1.17330287
0.47,1.36890429,-1.94694871
0.4725,1.3969908,-0.814187724
0.475,1.07507287,-0.378323703
0.4775,0.591880284,0.591654747
0.48,0.100863237,0.474019995
0.4825,-0.693629243,1.12997331
0.485,-1.10877499,0.700748612
0.4875,-1.55704799,1.33650135
0.49,-1.46529808,0.877106077
0.4925,-1.40180073,0.796540959
0.495,-0.979553632,0.683912857
0.4975,-0.578548933,0.378649124
0.5,0.0607602378,-0.334668126
0.5025,0.530281777,-1.26021454
0.505,0.949168208,-1.41918576
0.5075,1.45999889,-1.48817013
0.51,1.57312453,-1.66560877
0.5125,1.59333851,-0.767724802
0.515,1.29524979,-0.415152633
0.5175,0.64055504,0.131080799
0.52,0.0477882523,0.0829524773
0.5225,-0.53881062,1.26912165
0.525,-1.21582863,1.51254054
0.5275,-1.54131971,0.90522636
0.53,-1.520207,1.88659876
0.5325,-1.43120923,2.14281305
0.535,-0.9821409,0.513109527
0.5375,-0.497369901,0.191638593
0.54,0.259993258,-0.281330633
0.5425,0.772870611,-1.32515695
0.545,1.02707814,-1.73868235
0.5475,1.48499878,-1.38952887
0.55,1.50333395,-1.89230782
0.5525,1.1564794,-0.944158688
0.555,0.904110841,-0.391898303
0.5575,0.302321578,0.0463989604
0.56,-0.333761895,0.596620898
0.5625,-0.855619905,1.48861846
0.565,-1.33519887,0.975856859
0.5675,-1.64484856,2.39685258
0.57,-1.38830259,1.71230596
0.5725,-1.2410838,0.997484685
0.575,-0.683946167,0.84697135
0.5775,-0.0762603198,-0.433860723
0.58,0.637887589,-0.867694536
0.5825,0.944730405,-1.49070212
0.585,1.30362893,-2.26853127
0.5875,1.65939704,-1.88393693
0.59,1.52807706,-0.839260464
0.5925,1.01982398,-0.244773448
0.595,0.589703948,0.256958608
0.5975,0.104886158,-0.0882525501
0.6,-0.729158006,1.25777238
0.6025,-1.2515481,1.64330917
0.605,-1.54185391,1.58089229
0.6075,-1.46120348,1.3579903
0.61,-1.05895925,1.12483004
0.6125,-0.795376593,0.326053851
0.615,-0.282313988,-0.103018919
0.6175,0.271112372,-0.264799834
0.62,0.898715084,-0.715275423
0.6225,1.35562097,-1.32898159
0.625,1.49897438,-1.66364788
0.6275,1.52388823,-1.04870502
0.63,1.12358846,-0.387047437
0.6325,0.553544323,-0.0222443179
0.635,0.14003478,0.0474658908
0.6375,-0.656302795,1.29548584
0.64,-1.0849452,1.15687893
0.6425,-1.44206973,1.34290407
0.645,-1.52321361,1.51527591
0.6475,-1.27632425,1.01364742
0.65,-1.02054729,0.500656626
0.6525,-0.438634639,0.513299046
0.655,0.398338574,-0.563000299
0.6575,0.704385887,-1.05700965
0.66,1.23737734,-1.33324293
0.6625,1.3065324,-1.63553016
0.665,1.45721793,-0.61028174
0.6675,1.40318889,-1.25037375
0.67,0.700961575,-0.637048189
0.6725,0.14911295,0.511809498
0.675,-0.445680056,0.793442957
0.6775,-1.14043477,0.729534517
0.68,-1.38636651,1.39156753
0.6825,-1.53261216,1.50459382
0.685,-1.47698564,1.1430849
0.6875,-0.957756797,0.717062502
0.69,-0.504150521,0.230980658
0.6925,0.167911835,-0.714638148
0.695,0.78414522,-0.896493624
0.6975,1.24571582,-1.18235857
0.7,1.4458959,-1.75590767
0.7025,1.64639348,-1.82221962
0.705,1.17981482,-1.02447554
0.7075,0.581703359,-0.223506803
0.71,0.0718330416,0.16495704
0.7125,-0.558216422,0.743530667
0.715,-1.06816052,1.32868043
0.7175,-1.44721835,0.920325683
0.72,-1.4193861,1.9248539
0.7225,-1.21514486,1.162415
0.725,-0.940582546,0.614951633
0.7275,-0.261274458,-0.478417546
0.73,0.445922349,-0.650209301
0.7325,0.683310148,-1.22722682
0.735,1.27403508,-1.57000949
0.7375,1.42368026,-1.51809635
0.74,1.17136324,-1.42679213
0.7425,0.760828794,-0.923033507
0.745,0.545548133,-0.267623867
0.7475,-0.128558596,0.612794424
0.75,-0.541944201,0.865185881
0.7525,-0.950183258,1.18533553
0.755,-1.08474516,1.51663317
0.7575,-0.920655494,1.37839421
0.76,-0.776886378,1.29187901
0.7625,-0.603504462,0.68566398
0.765,-0.245473036,-0.0833754755
0.7675,0.31825734,-0.424212887
0.77,0.568786193,-0.99073074
0.7725,0.652687793,-0.986023211
0.775,0.778387628,-0.864430652
0.7775,0.628826476,-0.839776475
0.78,0.41727929,-0.785023492
0.7825,0.42157192,0.0731406091
0.785,-0.0182911733,0.461027077
0.7875,-0.32588902,0.13495501
0.79,-0.407340167,0.505209265
0.7925,-0.553621459,0.345559148
0.795,-0.421727625,-0.106038288
0.7975,-0.483746301,0.629930849
0.8,-0.370743925,0.43716459
0.8025,-0.481327957,0.580327301
0.805,-0.26075005,-0.571610405
0.8075,-0.0702122035,-0.45461104
0.81,0.112254597,-0.547591436
0.8125,0.140126192,-0.213181556
0.815,0.39289175,-0.0802291319
0.8175,0.594572511,-0.256291031
0.82,0.546786425,-0.356914842
0.8225,0.768606316,-0.607485708
0.825,0.534056848,-0.285018937
0.8275,0.308340566,0.117332201
0.83,0.0863822835,-0.276196
0.8325,-0.275784534,0.227719749
0.835,-0.514531558,0.882458105
0.8375,-0.87040679,0.716372419
0.84,-0.960385559,0.300724642
0.8425,-0.922316175,0.291692149
0.845,-0.623003403,0.721838802
0.8475,-0.322267291,-0.177116847
0.85,0.339407259,-0.123530762
0.8525,0.463634255,-0.601869133
0.855,0.962116611,-0.841770186
0.8575,1.32687285,-0.909338398
0.86,1.34544492,-1.0423973
0.8625,0.968275868,-0.548597117
0.865,0.381276958,0.0286795818
0.8675,-0.174698776,0.305742046
0.87,-0.898254551,0.249159762
0.8725,-1.38399285,0.66470687
0.875,-1.38460304,0.915788245
0.8775,-1.40929418,1.20922257
0.88,-1.16438222,0.760656241
0.8825,-0.648328404,0.606960786
0.885,0.0826353913,-0.245050717
0.8875,0.899391135,-1.38171207
0.89,1.27298644,-1.57353239
0.8925,1.53474596,-1.08521761
0.895,1.32851744,-0.675847524
0.8975,0.899703794,-0.495764976
0.9,0.484881666,-0.755994141
0.9025,-0.201729402,-0.285034376
0.905,-0.482796444,0.8939739
0.9075,-1.13459908,1.21586515
0.91,-1.19523209,1.38576672
0.9125,-1.06163982,1.47975459
0.915,-0.904931494,1.24429438
0.9175,-0.35831802,1.023093
0.92,-0.0877535276,-0.139718035
0.9225,0.359231391,-0.703022484
0.925,0.706439865,-1.22152755
0.9275,0.660887689,-1.07294884
0.93,0.794702508,-0.725440989
0.9325,0.434314696,-1.27438237
0.935,0.409733782,-0.504275171
0.9375,0.171255246,-0.0364789271
0.94,0.132554229,0.0551217326
0.9425,-0.0323666885,0.966283498
0.945,-0.166125655,1.17454538
0.9475,-0.294648975,1.09472593
0.95,-0.322290909,0.325117353
0.9525,-0.408454208,0.271063667
0.955,-0.429222981,0.512120218
0.9575,-0.681234555,0.35529402
0.96,-0.576293499,0.302934796
0.9625,-0.351996341,-0.0871754274
0.965,0.100670083,-0.368203342
0.9675,0.240207563,-0.596779353
0.97,0.683731908,-1.01532057
0.9725,1.02794456,-0.608821277
0.975,1.1290538,-0.176173156
0.9775,1.10022714,-0.304816568
0.98,0.682112324,-0.684367759
0.9825,-0.0314325798,-0.261887818
0.985,-0.418586433,0.474508964
0.9875,-1.11852551,0.593620508
0.99,-1.51561492,0.974541817
0.9925,-1.53050236,0.684991799
0.995,-1.13844588,1.13336377
0.9975,-0.599612299,0.610898385
1,0.0304487898,0.478624963
1.0025,0.862785466,-0.552632663
1.005,1.28262917,-0.417129847
1.0075,1.57805664,-1.15803592
1.01,1.61587546,-0.976511808
1.0125,1.04431722,-1.1037706
1.015,0.397079121,-1.06879002
1.0175,-0.0664287878,-0.440634001
1.02,-0.690104687,0.965890533
1.0225,-1.06458681,1.22512151
1.025,-1.28859752,1.37682475
1.0275,-0.904225147,1.6528332
1.03,-0.699452676,0.904378662
1.0325,-0.19230702,0.234086044
1.035,-0.0891753365,-0.20802685
1.0375,0.425305662,-1.16670276
1.04,0.343496665,-1.61586193
1.0425,0.511114946,-1.43421326
1.045,0.352442098,-0.475662984
1.0475,0.40025817,-0.383886893
1.05,0.621585386,-0.467840276
1.0525,0.677105607,-0.0884450787
1.055,0.569429282,0.661462125
1.0575,0.439682889,0.481004544
1.06,0.0813360777,0.687220345
1.0625,-0.248489687,0.274312316
1.065,-0.599137787,0.459974458
1.0675,-0.914146584,0.185524607
1.07,-1.00662066,0.758878763
1.0725,-1.15516571,0.255845045
1.075,-0.784925195,0.423757985
1.0775,-0.227294316,0.305893446
1.08,0.306166774,-0.0356825571
1.0825,0.908959744,-1.04634624
1.085,1.34448925,-1.04785986
1.0875,1.51866677,-1.13367828
1.09,1.29725406,-0.720041937
1.0925,0.871751108,-1.08613304
1.095,0.158258658,-0.274799163
1.0975,-0.792893645,-0.0861899117
1.1,-1.14899958,1.14864617
1.1025,-1.48567128,1.3556299
1.105,-1.19041876,1.44678839
1.1075,-1.01841436,1.11936647
1.11,-0.532147616,0.860740146
1.1125,0.0363993279,0.183422425
1.115,0.41412428,-0.748307081
1.1175,0.562787561,-0.759782377
1.12,0.799810431,-1.23871713
1.1225,0.686376677,-0.734102731
1.125,0.568029739,-1.04267636
1.1275,0.339906465,-0.557897567
1.13,0.415609047,-0.0229509779
1.1325,0.147943998,0.341076805
1.135,0.0215541042,0.535799081
1.1375,0.0436055034,0.723612831
1.14,-0.152989845,0.706181961
1.1425,-0.544035097,0.807318655
1.145,-0.943060034,0.0952404193
1.1475,-1.13259866,0.00892249593
1.15,-1.06256024,0.375784145
1.1525,-0.933648745,-0.330216309
1.155,-0.22279051,0.199281398
1.1575,0.740076266,-0.157996549
1.16,1.09193301,-0.263569296
1.1625,1.43696181,-0.799840408
1.165,1.47160194,-1.78498165
1.1675,1.14849457,-1.37890913
1.17,0.634247417,-0.359964187
1.1725,-0.133978288,0.0963480748
1.175,-0.882531062,0.897790948
1.1775,-1.18077695,1.4909247
1.18,-1.18492274,1.87148309
1.1825,-1.12632851,1.16052573
1.185,-0.608788705,0.62461452
1.1875,-0.112200603,1.20430943
1.19,0.232556997,-0.0770977279
1.1925,0.379418802,-0.644741866
1.195,0.619627226,-0.885446213
1.1975,0.621499385,-1.60660715
1.2,0.272720784,-0.728602418
1.2025,0.417647298,-0.580088133
1.205,0.46677178,-0.0864167442
1.2075,0.55625266,0.00556734142
1.21,0.659540932,0.873963883
1.2125,0.290155546,1.05175052
1.215,0.038793094,0.227777871
1.2175,-0.416210481,0.0312113352
1.22,-0.956361663,0.070863526
1.2225,-1.32389,0.698834611
1.225,-1.30342983,0.204143655
1.2275,-0.873186369,0.261320382
1.23,-0.379321941,0.712346668
1.2325,0.360298315,0.298077278
1.235,1.04114654,-0.833290494
1.2375,1.54678245,-1.04387405
1.24,1.50374456,-1.05251199
1.2425,1.02998774,-1.14480393
1.245,0.553198034,-0.729005579
1.2475,-0.0708353466,0.303888103
1.25,-0.601447868,0.0627787528
1.2525,-0.911890503,1.00644115
1.255,-0.914870067,1.58287706
1.2575,-0.787030208,1.30612614
1.26,-0.616034136,0.712425142
1.2625,-0.282885228,0.193832664
1.265,-0.374397094,-0.264387213
1.2675,-0.279295015,-0.823673851
1.27,0.00944550195,-0.726181847
1.2725,0.0280867091,-1.18212993
1.275,0.190552584,-0.899014446
1.2775,0.604873507,-0.742128156
1.28,1.03015043,-0.807243132
1.2825,1.11657042,-0.291603604
1.285,1.26241615,-0.500382964
1.2875,0.596361007,-0.119388778
1.29,-0.128632314,-0.0475008134
1.2925,-0.804342211,0.697271283
1.295,-1.24603609,0.648132733
1.2975,-1.61090967,1.50308158
1.3,-1.25200755,1.15143523
1.3025,-0.726107485,1.29766793
1.305,-0.18995727,0.88542715
1.3075,0.505826284,-0.568161788
1.31,1.01765523,-0.682299291
1.3125,0.984052048,-1.45590186
1.315,0.811445016,-1.43500616
1.3175,0.448299493,-1.59192988
1.32,0.271148827,-0.628735166
1.3225,0.173088485,-0.349762927
1.325,0.331248808,0.944357854
1.3275,0.169144849,1.20701963
1.33,0.0207820068,1.1167136
1.3325,-0.325809684,0.976832865
1.335,-0.683907135,0.488621938
1.3375,-1.07311598,0.387865557
1.34,-1.26399918,0.0885319385
1.3425,-1.11819201,0.43438215
1.345,-0.695757257,-0.176445155
1.3475,-0.0561115987,-0.207627619
1.35,0.801598402,-0.45821617
1.3525,1.37167928,-0.664980926
1.355,1.55667157,-0.923898454
1.3575,1.21708379,-0.502517392
1.36,0.856762392,-1.48207133
1.3625,0.0692636211,-1.1529924
1.365,-0.545074819,-0.179527527
1.3675,-0.875740076,0.931984627
1.37,-0.837516352,1.22491575
1.3725,-0.680822368,1.59081744
1.375,-0.721249544,1.43316242
1.3775,-0.517547452,0.607713477
1.38,-0.227196798,0.0692117875
1.3825,-0.327292821,-0.843653952
1.385,-0.233537075,-0.568272069
1.3875,0.0794854418,-0.544622548
1.39,0.445091868,-0.4989064
1.3925,0.901121189,-1.0306145
1.395,1.32629981,-0.14905734
1.3975,1.44285459,-0.0811426185
1.4,1.01306598,-0.0623960435
1.4025,0.583903089,-0.392357117
1.405,-0.331284615,-0.256454715
1.4075,-1.01734071,0.698901232
1.41,-1.38845715,0.797291593
1.4125,-1.35142152,1.38378923
1.415,-1.08985834,1.80683698
1.4175,-0.371662671,1.19130322
1.42,0.111945792,0.333793079
1.4225,0.235167918,-0.0822509248
1.425,0.294950519,-0.955284697
1.4275,0.496548846,-1.58948716
1.43,0.30609245,-1.47053238
1.4325,0.467017624,-1.31491207
1.435,0.535771014,-0.176918878
1.4375,1.04872189,-0.430592662
1.44,0.743612812,0.732428449
1.4425,0.483755913,0.207229618
1.445,-0.0478875098,0.301432737
1.4475,-0.687268056,-0.118413201
1.45,-1.35104366,0.38012604
1.4525,-1.4418984,0.950280147
1.455,-1.30560053,1.60187238
1.4575,-0.85580174,0.874580129
1.46,0.035484488,0.641765781
1.4625,0.50386245,-0.166703064
1.465,0.959076381,-1.31111507
1.4675,0.950204329,-1.54318181
1.47,0.838083923,-1.22621771
1.4725,0.488966682,-1.49918977
1.475,0.287369352,-0.904100785
1.4775,0.337747949,-0.651172151
1.48,0.224995334,0.0142552856
1.4825,0.0786863855,1.05252001
1.485,-0.17649108,1.22740303
1.4875,-0.491721561,1.08223857
1.49,-1.02673057,-0.213176375
1.4925,-1.23079334,-0.0846639252
1.495,-1.20685073,0.242841061
1.4975,-0.886210073,0.179686973
1.5,-0.0778534032,-0.150865113
1.5025,0.818956176,-0.109780917
1.505,1.10830302,0.246107631
1.5075,1.32757935,-1.41389195
1.51,1.11854195,-1.50948513
1.5125,0.707513476,-0.806973455
1.515,0.161893418,-0.866326317
1.5175,-0.14194766,-0.457228389
1.52,-0.194487602,0.864434687
1.5225,-0.275994939,1.07061455
1.525,-0.145360753,1.15540486
1.5275,-0.697021341,1.25704092
1.53,-0.830461192,0.780866486
1.5325,-1.10788072,0.331764877
1.535,-1.0444839,-0.293562153
1.5375,-0.679372688,-0.136470605
1.54,0.0281010641,-0.150018485
1.5425,0.823358355,0.246436956
1.545,1.52044179,-0.930047262
1.5475,1.40982161,-0.3692662
1.55,1.16434536,-1.35818234
1.5525,0.587084532,-1.33553899
1.555,-0.203016363,-0.34413954
1.5575,-0.432420922,0.208403234
1.56,-0.688003735,1.27719223
1.5625,-0.352153156,1.52988595
1.565,-0.395666601,1.26750803
1.5675,-0.439066465,1.13699901
1.57,-0.645818061,0.461813914
1.5725,-0.75765068,-0.40827468
1.575,-0.789905733,-0.704170872
1.5775,-0.497623039,-0.434770017
1.58,0.133558356,-0.174123586
1.5825,0.917430734,-0.220209773
1.585,1.31012741,-0.288134328
1.5875,1.70598754,-0.990155224
1.59,1.10309906,-0.302841207
1.5925,0.294779933,-0.822223095
1.595,-0.10426029,-1.1179647
1.5975,-0.617584708,-0.449305729
1.6,-0.718726448,1.20350431
1.6025,-0.782107298,1.80188002
1.605,-0.504095724,1.6244908
1.6075,-0.408244348,1.16705303
1.61,-0.442691967,0.192975973
1.6125,-0.695597209,-0.532745595
1.615,-0.581548526,-0.601646105
1.6175,-0.183600747,-1.01927247
1.62,0.4322258,-0.793048182
1.6225,1.16089136,-0.756586709
1.625,1.46767588,0.14399321
1.6275,1.57295391,-0.526847676
1.63,0.880232239,-0.711337381
1.6325,0.0124808402,-0.41674455
1.635,-0.619931229,-0.791855748
1.6375,-0.989511187,0.0295990838
1.64,-0.857663262,1.13246919
1.6425,-0.906121531,1.95732218
1.645,-0.294062245,1.47335
1.6475,-0.509017929,1.36226743
1.65,-0.58452068,0.113207631
1.6525,-0.560044695,-0.711079968
1.655,-0.432887446,-1.16680079
1.6575,0.207612885,-0.728673152
1.66,0.705890351,-0.562279691
1.6625,1.3110843,-0.601183485
1.665,1.5998128,-0.509887485
1.6675,1.03389799,0.114460975
1.67,0.544745367,-0.493068758
1.6725,-0.41622654,-0.547550485
1.675,-0.982755012,0.154344482
1.6775,-0.855527751,0.957959357
1.68,-0.826442746,1.03463941
1.6825,-0.503259721,1.17007721
1.685,-0.247109455,1.31756443
1.6875,-0.377485251,0.58754073
1.69,-0.546893705,-0.84702357
1.6925,-0.523980679,-0.739138413
1.695,-0.061663337,-0.88836854
1.6975,0.545345536,-0.259513334
1.7,1.2303288,-0.712748129
1.7025,1.63851962,-0.617634423
1.705,1.47099577,-0.192577143
1.7075,0.728899482,-0.731605878
1.71,-0.245428812,-1.22336697
1.7125,-0.864279288,0.645206817
1.715,-0.947318297,0.77083777
1.7175,-0.856554564,1.44622758
1.72,-0.487861694,1.71171819
1.7225,-0.530399178,1.90763513
1.725,-0.502240766,0.81444066
1.7275,-0.540050098,-0.205582099
1.73,-0.574395514,-0.806146425
1.7325,-0.120760851,-1.20279821
1.735,0.461985369,-1.05058249
1.7375,1.25519429,-0.284920381
1.74,1.39808364,-0.529202146
1.7425,1.25827082,-0.746927993
1.745,0.787115537,-0.120071801
1.7475,0.115052056,-0.772535732
1.75,-0.598949724,0.558503672
1.7525,-0.876040643,0.778361395
1.755,-0.556868608,1.21515927
1.7575,-0.445744461,1.53983807
1.76,-0.359228652,1.42864272
1.7625,-0.573400834,0.436845198
1.765,-0.771657261,0.267796767
1.7675,-0.831881331,-0.674604603
1.77,-0.495797762,-1.23225303
1.7725,0.258247101,-1.08907488
1.775,1.13112139,-0.270047928
1.7775,1.63350725,0.0587700158
1.78,1.28086819,-1.24077591
1.7825,0.641080972,-0.806420864
1.785,-0.0286761602,-0.444531124
1.7875,-0.3457538,-0.677268796
1.79,-0.408079009,-0.104007183
1.7925,-0.307989214,0.576696174
1.795,-0.346531778,1.65987613
1.7975,-0.476732562,1.03680946
1.8,-0.899861486,0.762689864
1.8025,-1.0675279,0.518663802
1.805,-1.10693773,-0.760284308
1.8075,-0.273508827,-0.63529577
1.81,0.531662999,-0.618873887
1.8125,1.14546813,-0.47156844
1.815,1.4820808,-0.317848585
1.8175,1.06225746,-0.650797068
1.82,0.671561137,-1.04244529
1.8225,0.170994876,-0.680173883
1.825,-0.0538187906,-0.284119572
1.8275,-0.221708904,0.34430643
1.83,-0.0854229771,1.21401457
1.8325,-0.274958094,1.02827598
1.835,-0.780034226,1.00431077
1.8375,-1.14354066,0.854794261
1.84,-1.45216615,0.135330985
1.8425,-0.962386796,-0.0297349101
1.845,-0.228598086,0.0828308084
1.8475,0.727399553,0.335346503
1.85,1.12727882,-0.89199547
1.8525,1.22970702,-1.23599689
1.855,0.701629737,-1.60293371
1.8575,0.522642024,-1.28701042
1.86,0.384458555,-0.736537857
1.8625,0.334932227,-0.0785351426
1.865,0.5361525,0.498250731
1.8675,0.293495448,0.952287043
1.87,-0.374626291,1.35520451
1.8725,-0.940560025,0.870898439
1.875,-1.56318413,0.334933904
1.8775,-1.24013096,0.0230691017
1.88,-0.855696459,0.0661136266
1.8825,-0.14751573,0.0687616602
1.885,0.520420616,0.627574466
1.8875,0.919302862,0.039722828
1.89,0.751185006,-0.922542682
1.8925,0.410472347,-1.69870904
1.895,0.499488932,-1.24382372
1.8975,0.619983434,-0.980332701
1.9,1.06965976,-0.487497629
1.9025,0.767614406,-0.126262337
1.905,0.0553019351,0.976548432
1.9075,-0.815778952,0.762611319
1.91,-1.48216092,0.684366123
1.9125,-1.3931416,0.585256782
1.915,-0.975998653,0.579590609
1.9175,-0.341805201,0.728033564
1.92,0.233206052,0.510895645
1.9225,0.165411616,0.178661986
1.925,0.0843399247,-0.971682046
1.9275,0.197597722,-1.39449485
1.93,0.396830062,-1.69108658
1.9325,1.02665264,-0.0916397724
1.935,1.33741235,-0.484327742
1.9375,1.32759895,0.304895538
1.94,0.381576035,0.165155119
1.9425,-0.463558697,-0.0579335905
1.945,-0.953797541,1.04264541
1.9475,-1.15198902,0.560511367
1.95,-0.730219022,0.986584698
1.9525,-0.605025399,0.651955975
1.955,-0.34368993,1.37818609
1.9575,-0.429794598,0.444509793
1.96,-0.642130953,-0.685044831
1.9625,-0.321988817,-1.32017025
1.965,0.237606405,-1.36854325
1.9675,1.14982486,-0.194334579
1.97,1.5435264,-0.572757086
1.9725,1.47454858,-0.538608207
1.975,0.742057895,-0.176115175
1.9775,0.0984219293,-0.590339079
1.98,-0.252846149,-0.169733425
1.9825,-0.405351163,0.237499786
1.985,-0.290062783,0.970273275
1.9875,-0.354762788,1.0245495
1.99,-0.700932088,1.99673707
1.9925,-1.15847501,0.41589439
1.995,-1.09871179,-0.0750918174
1.9975,-0.913261399,-0.478610379
2,-0.0541011678,-1.066042
2.0025,0.96300258,-0.239490581
2.005,1.25638245,-0.254858408
2.0075,1.14412684,-0.482040595
2.01,0.611471513,-1.19152865
2.0125,0.338918212,-1.01676853
2.015,0.158764323,-1.02086846
2.0175,0.351885365,0.267875412
2.02,0.387568632,0.74987442
2.0225,-0.177846992,1.44468673
2.025,-0.805224487,0.90263724
2.0275,-1.11328411,0.10707515
2.03,-1.61377082,-0.0650637267
2.0325,-0.890285591,0.494840972
2.035,-0.0430216536,0.533791328
2.0375,0.346456813,0.500306818
2.04,0.621566995,-0.0286413048
2.0425,0.372210586,-0.31379032
2.045,0.429808609,-1.20130107
2.0475,0.533163671,-1.62167228
2.05,1.10590403,-1.4319486
2.0525,1.18334405,0.00817028574
2.055,0.841566821,-0.00530164131
2.0575,-0.0367488492,0.0155942562
2.06,-0.853184631,0.314466877
2.0625,-1.24442734,0.832483185
2.065,-1.09710907,0.673316743
2.0675,-0.829042653,0.988977591
2.07,-0.126946,1.43449465
2.0725,-0.399225113,0.55660322
2.075,-0.46335593,0.299099258
2.0775,-0.594889292,-1.05240793
2.08,0.0933928373,-1.4397636
2.0825,0.867561671,-0.988919682
2.085,1.47408479,-0.574037348
2.0875,1.33119401,-0.011672312
2.09,0.735607758,-0.34065014
2.0925,-0.0518513922,-0.508025716
2.095,-0.336200911,-0.399095649
2.0975,-0.159077299,0.233979522
2.1,-0.209914342,1.04191098
2.1025,-0.225823444,1.91081202
2.105,-0.784640058,1.54424299
2.1075,-1.39697928,0.98157799
2.11,-1.3387238,0.432686034
2.1125,-0.67029115,-0.413396703
2.115,0.0993747742,-0.325859139
2.1175,0.992243754,0.137384617
2.12,1.05261671,-0.469818755
2.1225,0.799752153,-1.18298026
2.125,0.426849497,-1.87832246
2.1275,0.428315817,-1.15810423
2.13,0.569450468,-0.681419741
2.1325,0.703696848,-1.16912706
2.135,0.333883104,0.785700148
2.1375,-0.491689968,0.932777032
2.14,-1.17250002,1.23609968
2.1425,-1.45159031,-0.0389120011
2.145,-1.09025412,0.868564264
2.1475,-0.642986115,0.850830888
2.15,-0.106437306,0.419255555
2.1525,0.0358441936,0.55221988
2.155,0.0411538466,0.0536779941
2.1575,0.0899900998,-0.891205742
2.16,0.78871412,-1.27224244
2.1625,1.0996849,-0.868585408
2.165,1.51214674,-0.498015919
2.1675,1.07222112,-0.352731032
2.17,0.286173956,-0.525738551
2.1725,-0.374529054,0.186400398
2.175,-0.733153325,-0.351253764
2.1775,-0.613606815,1.32791091
2.18,-0.50093717,1.50978659
2.1825,-0.605998219,1.15530368
2.185,-0.925782041,1.41719393
2.1875,-1.06342232,0.187794193
2.19,-0.828744121,-0.336951565
2.1925,0.0107333029,-1.10066564
2.195,0.914533245,-1.26748099
2.1975,1.16282212,-0.61222918
2.2,0.97960929,-0.411660851
2.2025,0.433614668,-0.92831093
2.205,0.318213445,-1.29729285
2.2075,0.568531932,-0.489271281
2.21,0.664143782,0.00730979033
2.2125,0.305643665,1.07510279
2.215,-0.433054949,0.857385916
2.2175,-1.1981526,1.08765131
2.22,-1.47642271,0.514726829
2.2225,-1.1699466,0.475877642
2.225,-0.573899863,0.689497401
2.2275,-0.188692351,0.468733968
2.23,0.0736486446,0.56879201
2.2325,-0.126995257,-0.729031148
2.235,0.117701794,-1.12533853
2.2375,0.790181778,-2.17309896
2.24,1.31250897,-1.39942007
2.2425,1.4697455,-0.25686975
2.245,0.995570094,-0.22334624
2.2475,0.0178118861,0.202304363
2.25,-0.663750409,-0.269203892
2.2525,-0.724729776,0.342136635
2.255,-0.434882861,0.664635834
2.2575,-0.389322654,1.25901573
2.26,-0.767642679,0.816750636
2.2625,-1.0747372,0.627725301
2.265,-1.2221358,0.157615917
2.2675,-0.548172511,-0.811305653
2.27,0.312153279,-1.04527031
2.2725,0.950892694,-0.308235239
2.275,1.19550389,-0.268865453
2.2775,0.765139053,-0.679520891
2.28,0.533406377,-1.35522078
2.2825,0.674142721,-1.6902665
2.285,0.731841819,-0.154313942
2.2875,0.532779647,0.836821711
2.29,0.1176791,1.08544977
2.2925,-0.900703666,1.88922162
2.295,-1.40641264,0.669664059
2.2975,-1.27991482,0.508306792
2.3,-0.681802394,0.48891942
2.3025,-0.137284978,0.80104133
2.305,-0.166178777,1.23120489
2.3075,-0.275339113,-0.0150789088
2.31,-0.097903144,-0.995371572
2.3125,0.407143651,-1.3955224
2.315,1.21540374,-1.28588889
2.3175,1.4633255,-0.713730158
2.32,0.977319887,-0.24755341
2.3225,0.445769859,0.192877476
2.325,-0.168723072,0.118160077
2.3275,-0.343120005,0.387893928
2.33,-0.129617141,1.04255058
2.3325,-0.218543907,1.34474303
2.335,-0.788940802,1.44481973
2.3375,-1.44539227,1.09962661
2.34,-1.39007567,0.793846356
2.3425,-0.594651263,-0.466828762
2.345,0.0720891323,-0.189384054
2.3475,0.783215387,-0.174538349
2.35,0.501127452,-0.119440637
2.3525,0.399987629,-0.672348054
2.355,0.574345844,-1.87456086
2.3575,0.780343465,-1.32447667
2.36,1.25231778,-0.729418006
2.3625,1.04755307,0.193885684
2.365,0.0114524748,0.35759318
2.3675,-0.842138284,0.261899535
2.37,-1.20904823,0.326810524
2.3725,-0.749625383,0.329138764
2.375,-0.532105363,1.11897045
2.3775,-0.551985045,0.945521157
2.38,-0.79582139,0.905997023
2.3825,-0.916516237,-0.778853832
2.385,-0.496168154,-0.780262152
2.3875,0.748198862,-1.00226407
2.39,1.31845616,-0.924677169
2.3925,1.26542815,-0.511060162
2.395,0.691467689,0.153847002
2.3975,0.325633947,-0.221615235
2.4,0.36377205,-1.00914442
2.4025,0.516903913,-0.91938593
2.405,0.356805576,0.680266811
2.4075,-0.43544402,1.38197656
2.41,-1.14856488,1.67890129
2.4125,-1.48163366,1.06895016
2.415,-1.3263842,0.36653677
2.4175,-0.534036873,-0.211344722
2.42,-0.043359578,0.690279337
2.4225,-0.228180726,0.796433606
2.425,-0.343053492,-0.658066693
2.4275,0.235860012,-1.2380326
2.43,0.983200944,-1.61518597
2.4325,1.5274767,-1.95528986
2.435,1.2196293,-0.59564969
2.4375,0.612104928,-0.209307522
2.44,-0.110928169,-0.714602581
2.4425,-0.464892229,-0.333031425
2.445,-0.144469086,-0.118738742
2.4475,-0.245660861,0.663150997
2.45,-0.700978896,1.53466322
2.4525,-1.36831974,1.22563573
2.455,-1.35569092,0.895455431
2.4575,-0.821693439,0.248944996
2.46,0.289417227,-0.414988873
2.4625,0.630329847,0.488271821
2.465,0.644073544,0.174410535
2.4675,0.370310483,-0.658793699
2.47,0.573885897,-0.821758704
2.4725,1.16870678,-0.967027402
2.475,1.21884528,-1.2246737
2.4775,0.903005796,0.336624947
2.48,-0.0532380456,0.590579774
2.4825,-0.976685371,0.823720143
2.485,-0.905977862,0.265900972
2.4875,-0.506747609,0.67920934
2.49,-0.433254596,1.27945867
2.4925,-0.784371583,1.14970436
2.495,-1.0440392,0.881437659
2.4975,-1.04024044,0.0291187657
""",
"""Time,Input,Output
0,0.225047503,-1.00341912
0.0025,0.563445207,0.346577849
0.005,1.51977546,-0.211410179
0.0075,1.21097418,0.467884395
0.01,0.392500579,0.181904049
0.0125,-0.104770226,0.645478876
0.015,-0.478469768,0.928802344
0.0175,-0.503618971,0.0921511507
0.02,0.376385045,-0.133294341
0.0225,0.955104596,-1.16379448
0.025,1.41646784,-1.47159151
0.0275,1.49974441,0.478760578
0.03,0.587647573,1.15446
0.0325,0.05871509,1.52772321
0.035,-0.517549109,0.724896556
0.0375,-0.918621929,0.968160578
0.04,-0.200446362,-0.691117399
0.0425,0.514609215,-0.417224242
0.045,0.710009382,0.00258345951
0.0475,0.511641969,-0.325023443
0.05,0.0664325193,0.773298103
0.0525,-0.66711651,1.74850243
0.055,-1.43430377,1.61243552
0.0575,-1.78023775,0.304572664
0.06,-1.21839875,0.6040018
0.0625,-0.412470676,-0.679612348
0.065,0.307762532,-1.20723434
0.0675,0.812052356,-0.192021977
0.07,0.756402559,1.04384852
0.0725,-0.267024136,0.114707354
0.075,-0.67383846,0.728799742
0.0775,-1.05758785,-0.0269246839
0.08,-0.386523243,-0.641298287
0.0825,0.262944085,-2.1188119
0.085,1.04942806,-1.90696882
0.0875,1.34966245,-1.60384972
0.09,1.14743883,-0.218404771
0.0925,0.817000695,0.316689155
0.095,0.13391935,0.742590343
0.0975,-0.228343549,0.368396241
0.1,-0.100967117,-0.294684147
0.1025,0.165288785,-0.469385928
0.105,0.716386644,-1.49561201
0.1075,1.24931911,0.0579104371
0.11,1.11198114,0.105699107
0.1125,0.341641444,1.32906853
0.115,-0.622805986,1.11041113
0.1175,-0.864308767,1.42605907
0.12,-1.6395024,0.793290297
0.1225,-1.28696005,-0.144888432
0.125,-0.372292653,-0.56957414
0.1275,-0.159427776,-0.309661908
0.13,0.109299396,0.280491792
0.1325,0.152586238,0.184185246
0.135,-0.463810779,1.46200023
0.1375,-1.16544131,1.22027826
0.14,-1.2635239,0.835563598
0.1425,-1.13490225,-0.674173419
0.145,-0.625499091,-0.703930768
0.1475,0.667706251,-1.52550279
0.15,1.17928764,-1.09909927
0.1525,1.22264115,-0.455034228
0.155,0.818058217,0.103707632
0.1575,0.0271888927,0.460812494
0.16,-0.324893979,0.263123762
0.1625,-0.227739382,-0.346977097
0.165,-0.205607572,-1.07087476
0.1675,0.852946209,-1.3340844
0.17,1.05164832,-1.34214706
0.1725,1.33517665,-0.88083916
0.175,0.858964247,0.621591994
0.1775,0.136548139,1.43629402
0.18,-1.09110455,1.13617853
0.1825,-1.6559051,0.891405154
0.185,-1.57243205,-0.57758436
0.1875,-0.507932215,-0.632049314
0.19,0.327397445,-0.0534897516
0.1925,0.54199262,-0.44852117
0.195,0.65618862,0.939192187
0.1975,-0.659078243,0.912173948
0.2,-0.666757495,1.49493944
0.2025,-1.46255419,0.724918205
0.205,-0.905082112,0.105988374
0.2075,-0.0933158212,-0.597569102
0.21,0.635096314,-1.36328487
0.2125,1.18250353,-2.1936858
0.215,1.25417762,-0.659688786
0.2175,0.905789612,0.102650481
0.22,-0.139386883,1.02716199
0.2225,-0.188798104,0.872380137
0.225,-0.463107422,-1.01130829
0.2275,0.132524634,-0.778940386
0.23,0.449281753,-1.71541554
0.2325,1.01802126,-0.812090039
0.235,0.725878902,-0.780769644
0.2375,0.385856844,0.271106559
0.24,-0.366195688,1.01206112
0.2425,-1.33551015,1.06725755
0.245,-1.57854875,0.854539541
0.2475,-1.26240925,-0.926589027
0.25,-0.792801166,-0.427824477
0.2525,0.0926563598,-0.528513683
0.255,0.517222836,0.915378166
0.2575,0.275751499,0.553915072
0.26,-0.281840672,1.21656023
0.2625,-0.539955058,0.910226161
0.265,-0.697105375,-0.109590844
0.2675,-0.387545641,0.0556014246
0.27,-0.0797294425,-0.694422721
0.2725,1.00253531,-1.45305607
0.275,1.50467177,-1.16931178
0.2775,1.31923342,-1.07772898
0.28,0.857503362,0.379120422
0.2825,0.235476121,0.491802701
0.285,-0.685534509,0.171194858
0.2875,-0.97037567,-1.30529477
0.29,-0.117073159,-0.431868093
0.2925,0.0240673258,-1.23983112
0.295,0.89483665,-0.119732214
0.2975,0.676372773,0.0679581822
0.3,-0.216463456,0.665366896
0.3025,-0.702182299,0.732792064
0.305,-1.02124879,1.18698443
0.3075,-1.47678861,0.821842363
0.31,-1.18107047,0.113958316
0.3125,0.0830324441,-0.722119352
0.315,0.338853498,-0.392767479
0.3175,1.1713326,-0.27992472
0.32,1.17569559,-0.297555868
0.3225,0.35942919,1.15614632
0.325,-0.0391477274,0.385102411
0.3275,-0.19285208,-0.502364619
0.33,-0.116142217,-1.03777089
0.3325,0.284892552,-1.09381513
0.335,0.508225255,-1.39831362
0.3375,0.932222028,-1.0898113
0.34,0.895223369,0.0506301166
0.3425,0.0369707705,-0.0112139924
0.345,-0.440869579,1.08046006
0.3475,-1.44909806,0.857453501
0.35,-1.31390561,0.274461465
0.3525,-0.695030329,-0.385138957
0.355,-0.286607066,-0.542009607
0.3575,0.324030412,-0.209778942
0.36,1.06168519,0.548164648
0.3625,0.186314554,-0.0518969476
0.365,0.185364848,0.861159237
0.3675,-0.588024631,0.140096856
0.37,-0.817774386,0.215711957
0.3725,-0.438318483,-0.341481898
0.375,0.469895562,-1.55255969
0.3775,1.40451475,-1.34510211
0.38,1.62327309,-0.379293061
0.3825,0.939572541,-0.599552448
0.385,0.187152499,-0.0478879124
0.3875,-0.452363952,1.29133323
0.39,-0.57319915,-0.148754347
0.3925,-1.15720065,0.652616126
0.395,-0.669081606,-0.270868646
0.3975,-0.0513193221,-0.990013554
0.4,0.878782142,-0.271867615
0.4025,0.256435106,0.807404083
0.405,-0.252587533,1.38201267
0.4075,-0.830889108,1.34048433
0.41,-0.838513041,0.590910903
0.4125,-1.03691109,0.301333957
0.415,-0.338425878,-0.57397922
0.4175,0.54530758,-0.200697215
0.42,1.45129257,-1.0814146
0.4225,1.37783227,-0.642145276
0.425,1.03636535,-0.44326054
0.4275,0.291270778,1.44848829
0.43,-0.233476263,0.17105216
0.4325,-0.682227873,-0.15394301
0.435,-0.673343265,-1.27392032
0.4375,-0.215455832,-0.792087976
0.44,0.198068087,-1.10240882
0.4425,0.180516023,-0.521507004
0.445,0.136560763,0.69524797
0.4475,-0.45425508,1.20100322
0.45,-0.991628258,0.846665629
0.4525,-1.3159186,1.22433117
0.455,-0.901641899,0.479587452
0.4575,-0.41318383,-0.987760129
0.46,0.684299113,-0.583466841
0.4625,1.31039233,-0.473462573
0.465,1.27837855,-0.0516574205
0.4675,0.890181163,0.487485087
0.47,-0.00794891835,-0.140482005
0.4725,-0.446293218,0.0842317706
0.475,-0.910280945,-0.260453631
0.4775,-0.419652295,-0.779851635
0.48,-0.0834187309,-1.19888249
0.4825,0.543937267,-1.18657492
0.485,0.788359609,-0.567527879
0.4875,0.224801646,0.844828947
0.49,-0.600856813,1.69552388
0.4925,-1.56556453,1.90419902
0.495,-0.991701127,1.12409144
0.4975,-0.851537393,-0.157919597
0.5,0.120687848,0.380581493
0.5025,0.65280621,-0.990837342
0.505,1.46630893,-0.476461147
0.5075,1.26494324,-0.190049143
0.51,0.765180101,-0.0911311185
0.5125,0.0676003851,0.868793478
0.515,-0.472854017,0.0511664462
0.5175,-0.378598631,-0.825098327
0.52,-0.317700296,-1.98511146
0.5225,0.579131059,-1.31399943
0.525,0.706044071,-0.60993985
0.5275,0.349635263,0.892848212
0.53,-0.429973898,0.420845098
0.5325,-0.833128036,1.78377329
0.535,-1.19171586,1.60373348
0.5375,-1.33825391,0.418186037
0.54,-0.556964282,0.405582391
0.5425,0.467293108,-0.353808482
0.545,1.21836139,-0.661805519
0.5475,1.22306041,-0.632462019
0.55,1.05095253,-0.102352196
0.5525,0.566621327,0.767444724
0.555,-0.261929696,0.517482918
0.5575,-0.720513302,-0.0352374987
0.56,-0.583238681,-0.830501528
0.5625,-0.14418653,-1.00462275
0.565,0.525198181,-2.04860903
0.5675,0.444790431,-0.51266104
0.57,0.343415285,0.224184196
0.5725,-0.622552813,1.21749948
0.575,-0.864646187,1.13985848
0.5775,-0.959265794,1.00755183
0.58,-0.930407969,0.46996057
0.5825,0.189063686,-0.0481906441
0.585,1.05220447,-0.596025048
0.5875,1.10238456,-0.722457176
0.59,1.58262974,-0.127746929
0.5925,0.694139985,1.1195099
0.595,0.165863786,-0.107398389
0.5975,-0.514844086,0.129181426
0.6,-1.23556717,-0.28846946
0.6025,-0.647703688,-0.528890943
0.605,-0.202034207,-1.384266
0.6075,0.435175545,-1.70633593
0.61,0.32429199,0.22030099
0.6125,0.362423294,0.582694005
0.615,-0.73897019,1.04878646
0.6175,-0.878436644,1.39827324
0.62,-0.909484548,0.422307072
0.6225,-0.0770334397,-0.174765466
0.625,0.562613535,-0.255779824
0.6275,0.974987433,-1.20156161
0.63,1.38821346,-0.383059477
0.6325,0.985945466,-0.303392407
0.635,0.532894254,0.713477763
0.6375,-0.774952545,0.559108449
0.64,-1.1398048,0.169189125
0.6425,-1.17154654,-0.481760049
0.645,-0.719826813,-0.352349138
0.6475,0.0308974026,-1.09215271
0.65,0.579932948,0.150600797
0.6525,0.83186513,0.592105458
0.655,0.103207158,0.960211638
0.6575,-0.0509987912,1.4355748
0.66,-0.642524037,0.863762886
0.6625,-0.413169618,0.6274831
0.665,-0.0340048303,-0.660964523
0.6675,0.440218259,-0.482762483
0.67,1.09996837,-1.49585347
0.6725,0.83771386,-0.65420396
0.675,0.444469775,0.334460339
0.6775,-0.500226833,0.545856821
0.68,-1.22046748,1.21614743
0.6825,-1.41257082,-0.396577552
0.685,-0.924112268,-0.0172863561
0.6875,-0.100096799,-0.317841775
0.69,0.59738215,-0.357896121
0.6925,1.29942225,0.289117936
0.695,0.954090111,1.04071375
0.6975,0.649515092,0.703194471
0.7,-0.129381972,1.29363404
0.7025,-0.158115763,0.128674025
0.705,-0.516105422,-0.298607338
0.7075,-0.147221228,-0.852074115
0.71,0.0821840973,-1.93063635
0.7125,0.388450987,-0.859660873
0.715,0.625284643,0.477693366
0.7175,-0.352195724,0.837433359
0.72,-0.870009237,1.41538225
0.7225,-1.15726782,1.12412187
0.725,-0.815040678,0.53161849
0.7275,-0.0554804494,-0.221077025
0.73,0.732657441,-0.581121254
0.7325,1.42813634,-0.609078325
0.735,1.2547191,-0.112738026
0.7375,1.0725928,-0.31557054
0.74,0.00640158767,0.278792535
0.7425,-1.06147902,1.05022582
0.745,-1.15541348,-0.0355455501
0.7475,-1.08453815,-0.647570133
0.75,-0.340808597,-0.57685979
0.7525,0.365475869,-0.123429896
0.755,0.556151532,-0.438748894
0.7575,0.759300957,0.445993285
0.76,0.322085131,1.92381401
0.7625,-0.270822822,1.93727507
0.765,-0.571311787,0.973018736
0.7675,-0.042353178,-0.430456792
0.77,0.399235995,-1.27581748
0.7725,0.920591011,-1.07954301
0.775,1.10000758,-0.814471627
0.7775,0.667107423,-0.217677609
0.78,-0.0282148119,0.739396058
0.7825,-0.991797641,0.273675687
0.785,-1.42878622,0.748148983
0.7875,-1.42440139,0.958564412
0.79,-0.559657506,0.0580893768
0.7925,0.311788337,-0.629837833
0.795,1.21273985,-0.426615598
0.7975,1.33153781,0.081941084
0.8,1.08647659,0.366935399
0.8025,0.252911318,1.02884127
0.805,-0.445146945,0.314487345
0.8075,-0.920995399,-0.15707086
0.81,-1.04318859,-0.725150568
0.8125,-0.49442263,-1.11686022
0.815,0.125188387,-1.60749513
0.8175,0.392994086,-0.964160859
0.82,0.315619281,0.836911702
0.8225,-0.244320106,0.689284284
0.825,-0.373006014,0.563610943
0.8275,-0.649803136,1.81049033
0.83,-0.248754926,0.267010229
0.8325,0.330460829,-0.375243852
0.835,0.903426021,-0.989929211
0.8375,1.21435984,-0.743209397
0.84,1.06351913,-0.58839968
0.8425,-0.247373021,0.0736647274
0.845,-0.751346982,0.360101913
0.8475,-1.69923839,0.38391912
0.85,-1.40982807,-0.133392301
0.8525,-0.378682758,-0.93337534
0.855,0.322062352,-0.746848213
0.8575,1.04426139,-0.746563598
0.86,1.59854302,0.646018472
0.8625,0.804439318,0.802833673
0.865,0.340859351,1.35949679
0.8675,-0.475849168,1.37847289
0.87,-0.872688847,-0.0136833518
0.8725,-0.90928556,-1.17886849
0.875,-0.442012731,-2.05188825
0.8775,0.083530193,-1.59970114
0.88,0.330631193,0.368542828
0.8825,0.602883895,0.263013736
0.885,0.212429755,0.911676639
0.8875,-0.399677177,2.10720043
0.89,-0.248998596,1.08502668
0.8925,-0.204869327,0.274475984
0.895,0.361643778,-0.474646192
0.8975,0.767502233,-1.43481259
0.9,0.783864804,-1.32445261
0.9025,0.322355225,-0.5668626
0.905,0.0168473968,0.457120663
0.9075,-0.998733475,0.365384855
0.91,-1.41634323,0.507638931
0.9125,-1.07383053,-0.589729511
0.915,-0.376677916,-0.121054231
0.9175,0.329454908,-0.101473939
0.92,1.62847875,-0.783152147
0.9225,1.31831809,-0.183191119
0.925,0.544982537,1.10850474
0.9275,0.123135988,1.04399445
0.93,-1.05215708,0.280157477
0.9325,-1.17883571,0.0127847395
0.935,-1.30163598,-0.996682193
0.9375,-0.508792467,-0.814781494
0.94,0.226590944,-0.398209012
0.9425,0.765174091,-0.72759549
0.945,0.822128875,0.123458554
0.9475,0.571074631,1.66615373
0.95,-0.241185958,1.56226265
0.9525,-0.41547755,0.646184737
0.955,-0.814287601,0.824370817
0.9575,-0.336105604,-0.933898894
0.96,-0.0402379837,-1.19079001
0.9625,0.617859724,-0.710451246
0.965,0.617577354,-0.817665762
0.9675,0.136278889,0.24293197
0.97,-0.446117638,0.960360923
0.9725,-0.783092294,0.892481218
0.975,-0.902064555,0.595704759
0.9775,0.268448904,-0.339952347
0.98,0.929294757,-0.814997708
0.9825,1.38738804,-0.55514063
0.985,1.26009705,-0.787313142
0.9875,0.865539106,-0.270272437
0.99,-0.307969035,0.200170879
0.9925,-1.46929111,0.273688234
0.995,-1.37059252,0.391736747
0.9975,-0.932672854,-0.537301058
1,0.0239848411,-0.818819564
1.0025,1.00874247,-0.526218858
1.005,1.48466932,0.0454132304
1.0075,1.27181417,0.921960825
1.01,0.263227649,1.15474995
1.0125,-0.686171167,1.97929835
1.015,-1.13152071,0.838054327
1.0175,-1.29387541,-0.2404023
1.02,-0.78248843,-1.33483985
1.0225,-0.107003262,-1.11488013
1.025,0.63028539,-0.942198383
1.0275,1.03787723,0.0574037753
1.03,0.764393404,0.605610235
1.0325,-0.0304728971,1.24408352
1.035,-0.4188779,0.714030988
1.0375,-0.610082827,-0.147283623
1.04,-0.137421753,-0.682968672
1.0425,0.010491217,-1.1488377
1.045,0.237512845,-0.847300975
1.0475,0.650936422,-0.237199773
1.05,0.020826971,-0.251707182
1.0525,-0.390899089,0.711432137
1.055,-0.826766709,1.13742595
1.0575,-0.666990318,0.462976296
1.06,0.183896062,0.338956982
1.0625,0.618605121,-0.585215681
1.065,1.30834371,-0.804594907
1.0675,1.26717773,0.0567385837
1.07,0.645716393,0.401896669
1.0725,-0.223533806,0.217522777
1.075,-1.06696554,0.801304291
1.0775,-1.47820999,0.0260165516
1.08,-0.822517562,-0.443948534
1.0825,-0.0647210158,-0.713623818
1.085,1.2619562,-1.2446663
1.0875,1.62735252,-0.090870492
1.09,1.06769352,0.570142012
1.0925,0.479779007,1.52098275
1.095,-0.676265827,0.895406148
1.0975,-1.34290821,0.694951149
1.1,-1.53650755,0.183363325
1.1025,-1.00755037,-1.39341795
1.105,-0.0559297076,-1.51817233
1.1075,0.876471086,-0.744933954
1.11,1.06031828,0.0533520227
1.1125,1.06726494,2.64076937
1.115,0.593603412,1.95310859
1.1175,-0.482633294,1.64535181
1.12,-1.04639767,0.662481948
1.1225,-1.06631308,-0.382997223
1.125,-0.523190139,-1.51421053
1.1275,0.172784473,-1.60291315
1.13,0.616208349,-1.31370805
1.1325,0.770773496,0.163794125
1.135,0.146580051,0.899254061
1.1375,-0.0291697187,1.39003932
1.14,-0.166120135,1.06644782
1.1425,-0.45529972,0.536411715
1.145,-0.0750912038,-0.723793108
1.1475,0.181001903,-0.855051096
1.15,0.642998368,-1.44094095
1.1525,-0.0244703803,-0.356644631
1.155,-0.418269074,0.100863208
1.1575,-0.571794237,0.0469217749
1.16,-0.48651959,0.935314295
1.1625,-0.629480516,-0.0318693787
1.165,-0.252532587,-0.253899804
1.1675,0.997311275,-0.0625284746
1.17,1.02345858,-0.576416009
1.1725,0.901750349,-0.14021557
1.175,0.198454686,0.475308551
1.1775,-0.827252648,0.495536697
1.18,-1.21787346,0.179635482
1.1825,-0.855873541,0.164776409
1.185,-0.446270809,-0.620297783
1.1875,0.66533271,-0.823790084
1.19,1.02641833,-0.683103459
1.1925,1.42658173,-0.410315298
1.195,1.11438763,1.03114981
1.1975,0.0504720124,0.64317862
1.2,-1.04872398,0.854878637
1.2025,-1.4633758,-0.078700907
1.205,-1.28372201,-0.961157305
1.2075,-0.180647875,-1.06618892
1.21,0.7396968,-0.307638506
1.2125,1.58142388,-0.0741573126
1.215,1.65459851,0.432396027
1.2175,0.693350736,1.01911856
1.22,-0.489728244,1.36756286
1.2225,-1.17777461,1.3630205
1.225,-1.62699786,0.267274095
1.2275,-0.786252656,-0.841192094
1.23,0.0471505825,-2.00176258
1.2325,0.963116587,-1.15871999
1.235,1.58388859,0.539108147
1.2375,1.36637144,0.622735442
1.24,0.155518649,1.7683694
1.2425,-0.3818355,1.29206295
1.245,-1.27838208,0.73112742
1.2475,-1.41613528,-0.580156002
1.25,-0.597408336,-1.15145737
1.2525,0.104737507,-2.02967914
1.255,0.860414097,-1.21946434
1.2575,0.876943951,0.0773395579
1.26,0.501766217,0.836024217
1.2625,0.120670149,1.54751951
1.265,-0.40978002,1.07756432
1.2675,-0.963953204,0.0449606615
1.27,-0.67965935,-0.138156902
1.2725,-0.0829002065,-1.44335967
1.275,0.507792948,-1.77100067
1.2775,0.851269482,-0.507136076
1.28,0.407442061,-0.0885064916
1.2825,0.240722566,0.978508207
1.285,-0.408673752,0.160896398
1.2875,-0.475171731,0.721919495
1.29,-0.34358467,-0.377592648
1.2925,-0.0770189162,-0.468892639
1.295,0.285123407,-0.839444033
1.2975,0.412859994,-0.678852044
1.3,0.264008327,-0.0947437135
1.3025,-0.390556716,0.300975726
1.305,-0.271178794,1.12119101
1.3075,-0.546485952,0.570462543
1.31,-0.298206385,0.144578363
1.3125,0.211027997,-0.318026211
1.315,0.743033667,-0.597433103
1.3175,0.617804473,-0.207012772
1.32,0.236346135,-0.231415019
1.3225,-0.453678056,0.381061548
1.325,-0.811240629,-0.337251158
1.3275,-0.631671797,0.436683634
1.33,-0.344819311,-0.793360831
1.3325,0.218084179,-0.778084171
1.335,0.618933025,-0.65840698
1.3375,0.874886056,-0.137490601
1.34,0.494904657,-0.0452904057
1.3425,-0.316537464,0.635380662
1.345,-1.2240813,0.515859428
1.3475,-0.859487075,0.478709912
1.35,-0.690696996,-0.485012473
1.3525,0.150392687,-1.02650332
1.355,0.912258764,-0.821645229
1.3575,1.37279971,-0.550814416
1.36,1.11077464,-0.186982418
1.3625,0.166101951,0.717590743
1.365,-0.706454618,0.486256373
1.3675,-1.15159378,0.373037842
1.37,-1.24249366,-0.557406687
1.3725,-0.418624275,-1.16333501
1.375,0.448278686,-0.561179106
1.3775,1.12097667,-0.18980962
1.38,1.44119287,-0.046121538
1.3825,1.02860061,1.0976221
1.385,-0.439486558,1.23689825
1.3875,-1.31508558,0.54397856
1.39,-1.41602704,0.189608837
1.3925,-1.12850305,-0.834712858
1.395,-0.123392881,-1.03137346
1.3975,1.14877446,-0.538028099
1.4,1.81035359,-0.536982231
1.4025,0.951107305,-0.156340157
1.405,0.0804400421,1.32907913
1.4075,-1.01262101,1.89973534
1.41,-1.48725334,1.51370128
1.4125,-1.109752,-1.10755937
1.415,-0.436236162,-1.40751447
1.4175,0.801560699,-1.55563198
1.42,1.21623084,-1.60448116
1.4225,1.36681233,0.0558108393
1.425,0.679880615,1.41117473
1.4275,-0.315836116,1.81692354
1.43,-1.31288105,0.827059161
1.4325,-1.29997541,0.0849596563
1.435,-1.00234261,-1.10398455
1.4375,0.037562728,-1.70205196
1.44,1.22330594,-1.58942117
1.4425,1.45730007,-0.715713521
1.445,1.0769275,0.91175254
1.4475,0.293135738,1.43360338
1.45,-1.20339844,1.34961911
1.4525,-1.4262069,1.09404127
1.455,-1.31724783,-0.388799327
1.4575,0.0146884191,-1.49682458
1.46,1.07302826,-1.32177437
1.4625,1.7139695,-1.4005703
1.465,1.28417808,0.27373042
1.4675,0.54800668,1.0127924
1.47,-0.490421621,1.13987895
1.4725,-1.29395727,1.01998739
1.475,-1.61634698,0.135371391
1.4775,-0.858968664,-1.4489309
1.48,0.337647921,-2.00340017
1.4825,1.61839702,-1.36944912
1.485,1.5311057,-0.0941178356
1.4875,0.94828138,1.25092622
1.49,-0.235885583,1.90711053
1.4925,-1.12864813,1.31622568
1.495,-1.76099781,0.37835748
1.4975,-0.951311462,-0.729869541
1.5,-0.330757315,-2.27839749
1.5025,0.880974784,-1.68844045
1.505,1.34971458,-0.992153704
1.5075,0.902704904,0.297017761
1.51,0.327425779,1.57100622
1.5125,-0.705004802,1.79569622
1.515,-1.30679753,0.829986381
1.5175,-1.33560324,-0.181252498
1.52,-0.455190546,-1.25415768
1.5225,1.03661122,-2.14978839
1.525,1.65070517,-0.807668483
1.5275,1.37531443,-0.62089366
1.53,0.533859202,0.812058961
1.5325,-0.542472528,1.79884802
1.535,-1.46358576,0.657774655
1.5375,-1.33651086,0.526115962
1.54,-0.562547747,-0.875261818
1.5425,0.0522141604,-0.570011422
1.545,1.41485685,-1.08443316
1.5475,1.28202097,-0.464492047
1.55,0.975650895,1.22646573
1.5525,-0.148181348,2.04138121
1.555,-1.29843823,1.58181032
1.5575,-1.63868673,0.0175931531
1.56,-0.846615986,-0.92842343
1.5625,0.188936511,-1.62004419
1.565,1.26085263,-0.9211273
1.5675,1.46323502,-0.814613346
1.57,1.34803858,0.055674274
1.5725,0.0625749192,1.34179992
1.575,-0.789916638,0.863017002
1.5775,-1.20549716,1.15267271
1.58,-0.884123876,0.00126355914
1.5825,0.0250657194,-1.49461028
1.585,1.18150997,-1.52051227
1.5875,1.65129936,-0.583065412
1.59,1.40853821,-0.0540765172
1.5925,0.284511709,1.49999321
1.595,-0.886408154,1.93858704
1.5975,-1.55512763,1.23373097
1.6,-1.32944107,-0.00812045078
1.6025,-0.260216388,-0.816804394
1.605,0.654141157,-1.62329143
1.6075,1.3173851,-1.30139834
1.61,1.07571493,-0.0193916129
1.6125,0.322952801,0.794669671
1.615,-0.717799623,1.55887521
1.6175,-1.20020923,1.55792193
1.62,-1.20793979,0.514882719
1.6225,-0.487502713,-0.689526923
1.625,0.357139921,-1.71606953
1.6275,1.12133464,-1.83615315
1.63,1.18381011,-0.171063455
1.6325,0.470285075,1.02372614
1.635,-0.461424246,1.26064677
1.6375,-0.789815856,1.18687287
1.64,-1.23617559,0.325780992
1.6425,-0.529882586,-0.676399694
1.645,0.345045963,-1.17416306
1.6475,1.03555894,-1.28408595
1.65,0.910884393,-1.26891073
1.6525,0.716094089,0.313164582
1.655,-0.470017062,0.834743679
1.6575,-0.525227996,1.14449394
1.66,-0.825313212,0.754430694
1.6625,-0.757254628,-0.409796816
1.665,-0.12720855,-0.753073351
1.6675,0.386309152,-0.668039871
1.67,0.842581333,-0.215017491
1.6725,0.595731769,-0.13853519
1.675,0.0530019008,0.674212888
1.6775,-0.338953792,1.14426468
1.68,-0.633830453,0.811562588
1.6825,-0.350180987,-0.267993485
1.685,-0.365164283,-0.533926271
1.6875,0.252836345,-0.696256098
1.69,0.721854892,-0.374204091
1.6925,0.525219052,-0.16870152
1.695,0.385658968,-0.0504467881
1.6975,-0.0882420634,1.43245293
1.7,-0.586165256,0.707702984
1.7025,-0.562314461,0.116665322
1.705,-0.416451901,-0.635269543
1.7075,-0.199485915,-0.201072979
1.71,-0.0964990628,-0.43556082
1.7125,0.634591287,-0.514807069
1.715,0.61118476,-0.134411999
1.7175,0.391315579,0.693472653
1.72,0.328123236,0.286025957
1.7225,-0.431961575,0.359558869
1.725,-0.650118002,0.00440918807
1.7275,-0.777128252,-1.30229673
1.73,0.0175308678,-0.6856078
1.7325,0.304311697,-0.62487315
1.735,0.48393846,0.247954958
1.7375,0.710344051,0.384545689
1.74,0.17185753,0.548877194
1.7425,-0.644402167,-0.163272863
1.745,-0.993340353,0.25325964
1.7475,-0.894338825,0.363051082
1.75,-0.569892671,-0.158147323
1.7525,0.191824527,-0.67891054
1.755,1.03094266,-0.474198993
1.7575,1.65180497,-0.246233189
1.76,0.909052976,0.698559553
1.7625,-0.0665816016,0.55085205
1.765,-1.23512247,1.15135822
1.7675,-1.5028427,0.0862731786
1.77,-0.964540813,-0.99123908
1.7725,0.527917071,-0.946703532
1.775,1.15330845,-1.30817075
1.7775,1.32278849,-0.148116417
1.78,0.502714372,0.303665882
1.7825,-0.393317387,1.61269831
1.785,-1.11004381,1.78324312
1.7875,-1.4230986,0.987423322
1.79,-0.818070168,-0.00198816846
1.7925,0.581107601,-1.50913829
1.795,1.14755298,-1.37227328
1.7975,1.26083897,-0.716456666
1.8,0.931923788,0.253739538
1.8025,-0.331575929,1.08819938
1.805,-1.47068916,1.25876237
1.8075,-1.13013084,0.196557383
1.81,-0.593972999,-0.239261296
1.8125,0.23823125,-1.03572327
1.815,1.05184387,-1.73026697
1.8175,1.43072564,-1.50691841
1.82,0.267082794,1.12183044
1.8225,-0.540980936,0.978070139
1.825,-1.2670148,1.17673481
1.8275,-0.906109977,0.917378725
1.83,-0.261129955,-0.349336813
1.8325,0.322796808,-1.17382349
1.835,0.653783853,-1.13362759
1.8375,0.640219765,-0.564939765
1.84,0.121312054,0.258129776
1.8425,0.0329080683,1.3540589
1.845,-0.446707498,1.16870804
1.8475,-0.477686295,-0.261372266
1.85,-0.305486043,-0.744277097
1.8525,-0.0928192173,-1.39386814
1.855,0.246249917,-0.697893995
1.8575,0.455090949,0.325450963
1.86,0.470568818,0.168430354
1.8625,0.573479914,0.955452726
1.865,0.0132860525,0.608483585
1.8675,-0.420602239,0.551358818
1.87,-0.426979667,-0.31503105
1.8725,-0.783195829,-0.642617768
1.875,-0.50281749,-0.298326448
1.8775,0.491883113,0.251699408
1.88,0.994436358,0.275535482
1.8825,1.0542076,0.329779038
1.885,0.544759798,0.154804123
1.8875,0.0370956841,0.219040373
1.89,-1.29286458,0.328371799
1.8925,-1.53160887,-0.208258499
1.895,-0.620035867,-0.0790660807
1.8975,0.50126503,0.0636681303
1.9,1.75645656,-0.354088375
1.9025,1.66399271,-0.668734739
1.905,0.768062513,0.984860355
1.9075,-0.40291605,0.607766373
1.91,-1.65361149,1.02978373
1.9125,-1.43048838,0.729586024
1.915,-0.361557647,-0.298366788
1.9175,0.944651055,-1.44227006
1.92,1.19305841,-1.67830016
1.9225,1.46217947,-0.481271337
1.925,0.316452453,0.263642984
1.9275,-0.640501317,1.70171076
1.93,-1.38872946,1.32551441
1.9325,-0.960652747,0.927288762
1.935,-0.294889641,-0.345597518
1.9375,0.305263117,-1.94376622
1.94,0.812359795,-1.56139138
1.9425,0.562425588,0.00199735751
1.945,0.0488343944,1.22270657
1.9475,-0.290261906,1.6077326
1.95,-0.964490531,0.992700664
1.9525,-0.268652445,0.660387201
1.955,-0.440079985,-0.887565677
1.9575,0.0224303954,-2.14469423
1.96,0.149456109,-1.06391844
1.9625,0.272871128,-0.409134989
1.965,0.769385627,-0.0426558381
1.9675,0.352505591,0.932592669
1.97,-0.0146050544,0.652952556
1.9725,-0.563421102,0.18286414
1.975,-1.28376392,-0.33501701
1.9775,-0.995572937,-1.01974588
1.98,-0.155645738,-0.45214179
1.9825,0.989327909,-0.801225414
1.985,1.47604097,0.257147563
1.9875,1.08544291,-0.206509822
1.99,0.183235951,0.609913224
1.9925,-0.73441214,0.295349618
1.995,-1.59966897,0.7589525
1.9975,-1.28886894,-0.29200629
2,0.119343776,-0.703438388
2.0025,0.964841299,-0.963177052
2.005,1.53845624,-0.950789839
2.0075,0.89389047,0.214831464
2.01,-0.117654786,0.94630434
2.0125,-1.34387725,1.72520431
2.015,-1.27922732,0.876853264
2.0175,-0.868052615,-0.135274082
2.02,0.208368075,-1.08795681
2.0225,0.700631149,-1.44649985
2.025,1.1659635,-1.36034974
2.0275,0.534852463,-0.115923804
2.03,0.176043925,0.835319589
2.0325,-0.663164575,1.18928312
2.035,-0.328704759,1.22371168
2.0375,-0.425711014,-0.0579213795
2.04,-0.164167117,-1.31226119
2.0425,-0.147053042,-1.50376433
2.045,0.115046828,-0.896533908
2.0475,0.804964436,0.271285005
2.05,0.686215517,0.831002721
2.0525,0.283698594,1.0314334
2.055,-0.395132541,0.361620079
2.0575,-1.35421885,-0.37474579
2.06,-1.39391455,-0.620961145
2.0625,-0.33828036,0.247794152
2.065,0.39352327,-0.421915883
2.0675,1.59827079,-0.481124141
2.07,1.39379139,-0.0138822554
2.0725,0.689459337,-0.00840466434
2.075,-0.949326971,0.475960638
2.0775,-1.55451445,0.265263266
2.08,-1.29456432,0.447139932
2.0825,0.211650642,-0.811802471
2.085,0.866090218,-1.80179679
2.0875,1.32935916,-1.57213734
2.09,0.847663949,-0.292287527
2.0925,0.0655220207,0.400659251
2.095,-1.14163202,1.48418808
2.0975,-0.74182035,1.20421339
2.1,-0.588591528,1.29792994
2.1025,0.0693595025,-0.772736425
2.105,0.55777136,-1.8306071
2.1075,0.777646534,-1.27187604
2.11,0.436414624,0.0815677351
2.1125,0.288215509,1.23915656
2.115,-0.0204253499,1.61182846
2.1175,-0.276139117,0.637647605
2.12,-0.798109868,-0.148738001
2.1225,-0.660912508,-1.25305234
2.125,-0.762023929,-0.542654377
2.1275,-0.0126226127,-0.988567815
2.13,1.18360846,0.45921696
2.1325,1.01553642,0.937145271
2.135,0.393832374,0.758583098
2.1375,-0.102959824,0.1058798
2.14,-1.35391792,0.561268793
2.1425,-1.32726075,-0.246406267
2.145,-0.517786319,-0.488344513
2.1475,0.590478089,-0.223122703
2.15,1.31523287,-0.451934643
2.1525,1.20157191,-0.693903777
2.155,0.146184279,-0.208063974
2.1575,-0.692409862,0.961989262
2.16,-1.32674937,0.130791375
2.1625,-0.909277579,-0.039025338
2.165,0.131739891,-0.378130357
2.1675,0.273196573,-1.27906169
2.17,0.738882753,-1.23634946
2.1725,0.66622168,-0.731792676
2.175,0.347136809,0.704235507
2.1775,0.387751603,1.39363191
2.18,-0.428755169,1.17223876
2.1825,-0.487463435,0.225475121
2.185,-0.90691479,-0.855120969
2.1875,-0.598720607,-1.29253877
2.19,0.442280849,-0.944284806
2.1925,1.10334806,0.623396976
2.195,1.2639696,0.440082667
2.1975,0.672220173,0.634842406
2.2,-0.552717822,0.622091608
2.2025,-1.41440281,0.152266993
2.205,-1.34199456,0.300625659
2.2075,-0.471541295,-0.383063203
2.21,0.805452956,-0.463854943
2.2125,1.55032152,-1.3566281
2.215,0.988254066,-0.827598104
2.2175,0.0460937606,0.288734986
2.22,-1.03185248,0.938533745
2.2225,-1.23565658,1.25524003
2.225,-0.786164372,0.0315910457
2.2275,0.000578896541,-0.939872508
2.23,0.689778391,-1.34734669
2.2325,0.53330624,-1.77902636
2.235,0.375763528,-0.321239485
2.2375,0.197950689,0.656236959
2.24,0.311761832,1.23535604
2.2425,-0.0432915197,0.649355433
2.245,-0.864405095,0.272552515
2.2475,-1.24211313,-1.02342788
2.25,-0.802164142,-0.924160391
2.2525,0.506790879,-0.476840277
2.255,1.1090369,-0.174302422
2.2575,1.08260863,0.637317873
2.26,0.422904737,0.408779519
2.2625,-0.678363987,0.765292286
2.265,-1.35310548,-0.0960578425
2.2675,-0.97826361,0.375968337
2.27,-0.33960712,-0.0229835299
2.2725,1.25833897,-1.00791282
2.275,0.874702996,-0.836240515
2.2775,0.708843064,-0.721195609
2.28,0.31045006,0.58465637
2.2825,-0.885027295,0.967550369
2.285,-0.813743644,0.976373045
2.2875,-0.607412968,0.93231207
2.29,0.0377504654,-0.741826396
2.2925,-0.0835790095,-1.14684753
2.295,0.535117743,-1.14677012
2.2975,0.581278752,-0.413731797
2.3,0.496569807,0.570731766
2.3025,0.175491244,1.07295361
2.305,-0.522229596,0.632272627
2.3075,-1.12453067,-0.297054782
2.31,-1.15609926,-1.037112
2.3125,0.00927426413,-0.657991163
2.315,0.872054535,-0.386906962
2.3175,1.636954,-0.164453998
2.32,1.08105587,0.177532574
2.3225,-0.302755653,0.158526733
2.325,-1.20789872,0.683356276
2.3275,-1.32761775,0.73647605
2.33,-0.442668846,-0.0108003464
2.3325,0.181906432,-0.337196891
2.335,0.546243551,-0.75032686
2.3375,0.671586723,-0.622744526
2.34,0.390675631,0.670337953
2.3425,0.219150652,0.710748952
2.345,0.245000888,1.59742525
2.3475,-0.317076991,1.43225141
2.35,-0.744413543,-0.307510867
2.3525,-0.979187527,-1.36489581
2.355,-0.35361112,-1.58999669
2.3575,0.810860139,-0.539075344
2.36,1.27374183,0.192275723
2.3625,1.49435856,0.68073977
2.365,-0.348531513,0.414321023
2.3675,-1.49193671,0.59088141
2.37,-1.3897256,0.0210443609
2.3725,-0.580501776,0.154362169
2.375,0.505543692,-0.0970041055
2.3775,1.07306714,-1.18884881
2.38,0.727357045,-1.14840105
2.3825,0.184377431,-0.667798201
2.385,-0.262607459,0.9438689
2.3875,-0.397191894,1.45496089
2.39,-0.563717392,1.63287165
2.3925,-0.410223192,-0.229612901
2.395,-0.621906001,-1.63632038
2.3975,-0.0583001977,-1.47620245
2.4,0.538427388,-0.0849661548
2.4025,1.11603472,0.812780593
2.405,0.951544976,1.23316359
2.4075,-0.21634601,0.696731817
2.41,-1.25023213,0.181679396
2.4125,-1.54842645,-0.414784877
2.415,-0.527365812,-0.426744104
2.4175,1.05253172,-0.205640943
2.42,1.32610157,-0.736579129
2.4225,1.2630873,-0.772664414
2.425,0.336285445,-0.236454702
2.4275,-0.781442392,0.240152532
2.43,-0.877432138,1.12624235
2.4325,-0.235816153,0.902778254
2.435,-0.114074088,-0.109779291
2.4375,-0.0870672021,-0.966014081
2.44,-0.00282337085,-1.33015475
2.4425,0.629751155,-1.07422497
2.445,1.43653342,0.553357255
2.4475,0.339690721,1.48274379
2.45,-0.332368184,1.57540772
2.4525,-1.2821647,-0.0994143588
2.455,-1.26144286,-0.831957767
2.4575,-0.243925799,-1.5859463
2.46,0.676664395,-0.47218113
2.4625,1.27266004,0.266171313
2.465,0.827541368,-0.117339686
2.4675,0.0924192381,0.0161859689
2.47,-0.769798017,0.907524128
2.4725,-0.713043409,1.58189176
2.475,-0.414872095,0.402679128
2.4775,-0.268087164,-0.346678205
2.48,0.232313571,-1.19489115
2.4825,0.365916626,-1.39528457
2.485,0.677705211,-0.589658381
2.4875,0.97309328,0.727453493
2.49,0.384815965,1.69966785
2.4925,-0.646178321,1.46062875
2.495,-1.60926062,-0.0978486924
2.4975,-1.33464213,-0.890182539
""",
"""Time,Input,Output
0,0.619453404,1.37578368
0.0025,1.43144353,-0.441987929
0.005,0.561911732,-1.69429488
0.0075,-0.0420663965,0.0731933823
0.01,-1.02295078,0.210389056
0.0125,0.2295185,0.690701755
0.015,1.2773433,0.436515549
0.0175,0.860558546,-1.41544571
0.02,0.0158900819,-1.78261881
0.0225,-0.512626377,0.128692914
0.025,0.285422209,0.889116484
0.0275,1.39572818,0.396346018
0.03,1.01083368,-0.954454923
0.0325,0.478293233,-1.50806962
0.035,-0.645428957,1.10710249
0.0375,-0.682150623,1.89932669
0.04,1.21747088,0.460674937
0.0425,0.796504914,-0.977665222
0.045,-0.777410772,-0.738290997
0.0475,-1.14586987,-0.0252798199
0.05,-1.30302301,1.00223844
0.0525,0.326906178,0.996725542
0.055,0.344803667,0.768062989
0.0575,-0.574306373,-0.337166691
0.06,-1.96195818,0.423156943
0.0625,-0.949326291,1.14799305
0.065,0.216156841,0.945243677
0.0675,0.896305493,0.0212238466
0.07,-0.0915362274,-0.11496847
0.0725,-1.38675192,-0.987856996
0.075,-1.05305279,1.26148652
0.0775,0.204951634,0.600418435
0.08,0.906409974,-0.83134504
0.0825,0.760502609,-1.07157485
0.085,-0.0377285916,-0.70532545
0.0875,-0.533881062,0.450593716
0.09,0.583706949,0.330178199
0.0925,1.39005101,-0.669704167
0.095,1.28437236,-1.8432888
0.0975,-0.14110683,-0.564423301
0.1,-0.292394841,-0.23570109
0.1025,0.535582122,0.857044978
0.105,1.38128839,0.122928221
0.1075,0.759016461,-2.31939954
0.11,-0.233513068,-0.997102111
0.1125,-0.786050148,0.0274221801
0.115,-0.349544175,1.34844914
0.1175,0.500964441,0.406683277
0.12,0.187065141,0.76121661
0.1225,-1.12077976,-0.911575707
0.125,-1.94714647,1.17940301
0.1275,-0.918841226,1.46449051
0.13,0.103726886,0.941090398
0.1325,0.294453541,0.503956169
0.135,-0.692487527,-0.249799815
0.1375,-1.59810371,0.439153161
0.14,-0.653633872,1.22627616
0.1425,0.714384056,1.29190239
0.145,0.988348622,0.0485493833
0.1475,-0.0998355439,-0.908598452
0.15,-0.571150572,-0.779091925
0.1525,-0.0763381924,0.932495563
0.155,0.761033088,0.321388328
0.1575,1.0710158,-1.36811993
0.16,0.863998598,-2.19272529
0.1625,-0.135345489,-1.0845217
0.165,-0.224683646,0.0107687382
0.1675,1.13344947,0.0831124685
0.17,1.34102711,-0.449456184
0.1725,0.984727679,-1.70213091
0.175,-0.693832433,-0.490212302
0.1775,-0.5554474,1.16287029
0.18,0.0585554826,1.33747275
0.1825,0.88829811,0.259110387
0.185,0.338211959,-0.294868637
0.1875,-1.39327595,-0.157914295
0.19,-1.06731615,0.897530659
0.1925,0.0636585899,0.455090827
0.195,0.15625717,0.583820772
0.1975,0.348868851,-0.238252432
0.2,-0.716340356,-0.454885835
0.2025,-0.884075667,1.07709873
0.205,-0.289621723,0.7851873
0.2075,1.05453688,0.744019201
0.21,0.639500914,-0.916771193
0.2125,-0.513651454,-0.538134971
0.215,-0.835925817,0.0662876304
0.2175,0.333558079,0.899150699
0.22,1.20611267,0.715891573
0.2225,1.14730974,-1.15224687
0.225,0.288946772,-1.22391241
0.2275,-0.779901812,0.272478118
0.23,-0.331637837,0.126929793
0.2325,1.07636444,0.00144077216
0.235,0.843583287,-0.347065958
0.2375,-0.479866549,-0.320850609
0.24,-1.18231158,-0.174038164
0.2425,-0.42900712,0.840354599
0.245,0.0420820561,0.266539455
0.2475,0.335861109,-0.391753667
0.25,-0.279670504,-1.30302343
0.2525,-1.73095564,0.271543607
0.255,-1.159771,1.19957838
0.2575,0.200948166,0.52205261
0.26,1.00472415,-0.176581299
0.2625,0.0579555417,-0.583966267
0.265,-1.10857728,0.0183435862
0.2675,-0.414204546,0.849304478
0.27,0.411498708,1.37163052
0.2725,1.32473058,-0.428599408
0.275,0.885889141,-1.39608397
0.2775,0.230958643,-0.844241376
0.28,-0.315741268,-0.196212557
0.2825,0.981124065,0.405766872
0.285,1.39515461,0.0321775018
0.2875,0.632138064,-1.5389837
0.29,-0.770175397,-0.728631983
0.2925,-0.997583963,-0.0695468418
0.295,0.454359963,0.624498618
0.2975,0.832068401,0.0463467909
0.3,0.293945676,-1.09752305
0.3025,-1.25387178,-0.148221005
0.305,-1.49569048,0.0334607234
0.3075,-0.763294432,1.52080655
0.31,0.810704636,1.03588572
0.3125,0.274946016,0.171747772
0.315,-0.436211842,-0.517129786
0.3175,-1.14427354,0.763999728
0.32,0.115974842,0.962950676
0.3225,0.912027396,0.393085405
0.325,1.35827505,-0.732294478
0.3275,0.429830821,-0.972953838
0.33,-0.723343368,0.436861626
0.3325,-0.0497485493,1.19598012
0.335,1.53223784,0.294405267
0.3375,1.16615006,-0.855657092
0.34,0.475761859,-1.17973162
0.3425,-1.23009286,-0.269314857
0.345,-0.769743365,0.832162103
0.3475,0.479683416,0.40846336
0.35,0.38266782,-0.722419287
0.3525,-0.754798597,-1.38691745
0.355,-1.40007864,0.181408046
0.3575,-0.57475095,0.682251268
0.36,-0.412700679,1.18189848
0.3625,0.801400721,0.980301911
0.365,-0.00723498358,-0.417055081
0.3675,-0.795465709,-0.232684212
0.37,-0.499683312,1.33032504
0.3725,0.617930729,0.918563411
0.375,1.21950775,0.306132992
0.3775,0.47013529,-1.27418404
0.38,-0.491570194,-1.06959402
0.3825,-0.691289407,0.433332475
0.385,0.651838931,0.283590197
0.3875,1.17273683,-0.94999783
0.39,0.0848432285,-1.5124844
0.3925,-0.701198614,0.0410361777
0.395,-1.7035356,0.0820476849
0.3975,-0.243965577,0.992749715
0.4,0.450893777,-0.212104884
0.4025,0.158382117,-0.883014196
0.405,-0.884632745,-0.602512809
0.4075,-1.07422861,1.06535006
0.41,-0.597399078,0.809726706
0.4125,0.416794711,0.225542937
0.415,0.865263678,-0.597136405
0.4175,-0.024059654,-0.511339982
0.42,-0.779372417,0.326805475
0.4225,-0.295358338,1.28318615
0.425,1.53717888,0.328518958
0.4275,1.61047556,-0.754566057
0.43,0.289544939,-2.10537382
0.4325,-1.11918392,-0.0463918435
0.435,-0.423380026,0.483706974
0.4375,0.57996975,0.77785098
0.44,0.98316974,-0.668248492
0.4425,-0.556154215,-1.4498958
0.445,-1.58450427,-0.554605681
0.4475,-1.54902801,0.106354089
0.45,0.200665378,0.691656986
0.4525,0.642271447,0.13969711
0.455,-0.116223394,-0.942528084
0.4575,-0.587655485,-0.848740571
0.46,-0.661743444,1.35499216
0.4625,0.943140334,1.04748485
0.465,1.0205265,0.408228907
0.4675,0.705724414,-0.91003429
0.47,-0.110132496,-0.62258125
0.4725,-0.709934675,0.413235653
0.475,0.554305189,0.594208322
0.4775,1.47550668,-0.707012606
0.48,0.282333739,-1.14735748
0.4825,-1.05457971,-1.34282184
0.485,-0.777081099,0.238519617
0.4875,-0.369531839,0.102645579
0.49,0.596020128,0.342763073
0.4925,0.324434376,-0.361692
0.495,-1.21193115,-0.874093824
0.4975,-0.743962815,0.719368299
0.5,0.265089898,0.518939918
0.5025,0.885507971,0.582459263
0.505,1.33813096,-0.829505641
0.5075,-0.216183556,-0.68863154
0.51,-0.303894815,0.060841706
0.5125,0.849696585,1.65503249
0.515,1.36802987,0.467245444
0.5175,0.878975947,-0.902791991
0.52,-0.22865373,-0.717978033
0.5225,-1.1924679,-0.149348421
0.525,-0.399189627,0.26222839
0.5275,-0.14213948,-0.229826867
0.53,-0.162481422,-0.927489476
0.5325,-0.234931012,-0.825594281
0.535,-1.1952712,0.268207311
0.5375,-0.791811881,0.78797477
0.54,0.587178558,1.42082771
0.5425,0.985249077,0.104996875
0.545,0.344412745,-0.341004062
0.5475,-0.500730392,1.18346508
0.55,0.0690357308,1.51836405
0.5525,0.894834169,1.51017848
0.555,1.35361214,0.333975422
0.5575,0.2100999,-1.61061285
0.56,-0.277144799,-0.430193114
0.5625,-0.771945877,-0.291702772
0.565,-0.0794021155,0.34435463
0.5675,0.464737218,-0.301952185
0.57,-0.0191164981,-1.10665252
0.5725,-1.74508648,-1.01491151
0.575,-1.1303542,0.495013487
0.5775,0.0320508029,0.471383357
0.58,0.88140002,0.539677204
0.5825,0.557461474,0.144395258
0.585,-0.324236588,-0.079048235
0.5875,-0.25557994,0.337635529
0.59,0.696102304,0.915612533
0.5925,1.45528127,-0.0727901958
0.595,1.3758757,-0.45062633
0.5975,-0.813512294,-0.646581389
0.6,-0.58888788,-0.349986394
0.6025,-0.17477813,0.266317444
0.605,0.532554983,0.268104942
0.6075,0.243889019,-1.89105366
0.61,-1.10470451,-1.30882006
0.6125,-1.50065076,-0.0702294924
0.615,-0.700327302,0.852868161
0.6175,0.180817229,0.853817729
0.62,0.593985323,-0.516346627
0.6225,0.0632556205,-0.542865582
0.625,-0.508951728,0.723764224
0.6275,0.208055854,1.7284755
0.63,1.13751555,1.86719693
0.6325,1.20977514,-0.308137399
0.635,0.0111230707,-0.86322285
0.6375,-1.27088699,-0.0700574261
0.64,-1.08042332,-0.155498244
0.6425,0.160247376,-0.0594089226
0.645,0.448722218,-1.14974032
0.6475,-0.37078032,-1.47102923
0.65,-1.1986178,-0.658250231
0.6525,-0.949236287,0.354764798
0.655,0.59358126,0.839964159
0.6575,0.819588933,0.268756858
0.66,0.613034317,-0.676249948
0.6625,-0.577668403,0.0535802219
0.665,-0.489755297,1.10817289
0.6675,0.803179826,1.25024111
0.67,1.41970692,-0.0674092716
0.6725,0.308002646,-1.38010016
0.675,-1.15414388,-1.30676551
0.6775,-1.31974308,0.374058829
0.68,-0.310145034,0.939283447
0.6825,0.195874879,-0.0323339023
0.685,0.330991312,-1.06448684
0.6875,-0.57949485,-0.738265963
0.69,-0.630080308,0.441219331
0.6925,0.448429019,0.915437399
0.695,1.25947285,0.169379395
0.6975,0.90263412,-0.487293148
0.7,0.106334948,-1.01068337
0.7025,-0.540457409,0.658864689
0.705,0.14810455,1.27082169
0.7075,0.661615771,0.210874773
0.71,0.182916668,-1.17160852
0.7125,-1.28535135,-1.42620598
0.715,-1.45629729,-1.04025076
0.7175,-0.854896282,0.226586672
0.72,0.813933533,0.177069927
0.7225,0.345463101,-0.121346906
0.725,-0.772947963,-0.866235935
0.7275,-1.10174448,0.0126628697
0.73,0.161065099,1.19392126
0.7325,1.27381025,0.888394555
0.735,1.12402689,0.0172728235
0.7375,0.0916655311,-0.420426392
0.74,-0.968521079,0.163324758
0.7425,-0.421688883,0.607183862
0.745,0.25307934,0.214330523
0.7475,0.409698715,-1.05844634
0.75,-0.617237457,-1.50958122
0.7525,-1.5317643,-0.936314214
0.755,-0.741086083,0.758383268
0.7575,0.497726392,-0.169196787
0.76,1.50424751,-0.906038336
0.7625,0.32495612,-0.718856749
0.765,-0.23606565,0.51494891
0.7675,-0.355710639,0.848741302
0.77,0.342848093,0.714049129
0.7725,1.21336857,0.0548567722
0.775,-0.163349338,-1.21826607
0.7775,-1.21408498,-0.269671695
0.78,-1.32735582,0.266646163
0.7825,-0.503413853,0.640113424
0.785,0.998546636,-1.00872376
0.7875,0.865283048,-1.55242839
0.79,-1.1203725,-0.320963183
0.7925,-0.891626604,0.0584659148
0.795,0.333591315,1.84951853
0.7975,0.882699311,0.734619169
0.8,1.13920808,-0.317947529
0.8025,0.15812072,-0.00503259037
0.805,-0.817253476,0.603135724
0.8075,-0.226700875,1.11304458
0.81,0.725270007,-0.338944803
0.8125,0.382003194,-1.35043284
0.815,-1.08402983,-0.989887421
0.8175,-1.65867169,-0.849164606
0.82,-0.385875026,0.798913218
0.8225,0.366089328,0.995768346
0.825,1.09217053,-1.39736814
0.8275,0.00528338016,-0.928169235
0.83,-0.694945722,0.210644054
0.8325,-0.0778220593,1.15347894
0.835,1.53167476,1.24390536
0.8375,1.22036068,0.57940719
0.84,-0.307202301,-0.992203858
0.8425,-1.22928116,-0.64922934
0.845,-1.21433806,1.05822677
0.8475,-0.0442569364,0.758013979
0.85,0.526248215,-0.407896008
0.8525,-0.694845249,-1.49723484
0.855,-0.498927371,-0.534493408
0.8575,-0.36393319,-0.0518149837
0.86,0.775032464,1.5284092
0.8625,1.00052671,0.105598128
0.865,0.535833877,-0.465325625
0.8675,-0.801135607,-0.253097027
0.87,-0.503704535,0.89170437
0.8725,0.343165163,1.42871383
0.875,0.72729651,-0.537431965
0.8775,-0.62931861,-1.39754661
0.88,-1.39696935,-1.12107476
0.8825,-0.813109138,0.128568456
0.885,0.665542919,0.473054851
0.8875,1.20916635,-1.19403098
0.89,1.16622598,-0.566232661
0.8925,-0.50184977,0.288962339
0.895,-0.401956143,0.862909275
0.8975,0.175313861,0.74012966
0.9,1.19312686,0.965027455
0.9025,0.636223161,-1.02362551
0.905,-1.04823126,-0.32153238
0.9075,-1.46614985,0.695573988
0.91,-0.448189723,0.687309467
0.9125,1.071116,-0.793235507
0.915,1.19066113,-0.990905547
0.9175,0.516705924,-0.736263465
0.92,-0.49204039,0.79333753
0.9225,-0.0629801478,0.965386031
0.925,0.744663564,1.63794805
0.9275,1.16397363,-0.795025881
0.93,-0.288655108,-0.0419138768
0.9325,-1.45370306,0.723216954
0.935,-1.18587542,0.941354437
0.9375,0.148809527,0.555147102
0.94,0.407416765,-0.810422919
0.9425,-0.0573279857,-1.04134815
0.945,-0.799199208,-1.10408739
0.9475,-0.634089936,1.32116665
0.95,1.19835198,0.956038311
0.9525,1.55678075,0.357485845
0.955,0.488718367,-0.348484364
0.9575,-0.77527595,0.810174298
0.96,-0.94108896,0.199340687
0.9625,0.0138277179,1.21724008
0.965,0.269090739,-0.321567735
0.9675,-0.250186029,-1.14897472
0.97,-1.12210943,-1.40200093
0.9725,-0.455794814,0.564655858
0.975,0.81892704,0.786722712
0.9775,1.39144124,0.0482261025
0.98,0.788738513,-1.15457591
0.9825,-0.236667504,-0.456397175
0.985,-0.784717548,1.1487442
0.9875,-0.120667109,1.49278828
0.99,0.469198015,0.762173458
0.9925,0.0243115311,-1.10168267
0.995,-0.983458714,-0.987448835
0.9975,-0.962928773,0.346173447
1,-0.114084862,0.179625006
1.0025,0.925478075,-0.529128659
1.005,1.46950858,-0.762761283
1.0075,0.029500837,-0.80275839
1.01,-0.355581373,1.41512718
1.0125,-0.120120751,1.6795121
1.015,0.685441563,1.11754195
1.0175,0.842263954,-0.286312663
1.02,-0.674817676,-0.823940362
1.0225,-1.53511052,-0.48755662
1.025,-0.260057266,0.505747256
1.0275,1.16491068,0.609563012
1.03,1.0601666,-1.19190512
1.0325,0.420239912,-1.18613406
1.035,-0.572583683,0.614944545
1.0375,0.0502672026,0.977136367
1.04,1.03444992,1.85195011
1.0425,0.679911317,-0.491796864
1.045,-0.56838161,-0.356270076
1.0475,-1.68372402,-0.0665317925
1.05,-1.29059905,0.693877605
1.0525,0.0289805137,1.43824713
1.055,0.863090371,-0.911795524
1.0575,0.152635602,-1.36430357
1.06,-0.77989622,-0.284309596
1.0625,-0.255570617,1.60709866
1.065,0.423483329,0.891076747
1.0675,1.53123968,0.859669274
1.07,0.130577311,-0.504110665
1.0725,-1.66089633,0.0173542706
1.075,-1.0790384,0.840197903
1.0775,-0.56626116,0.695485379
1.08,0.818233541,-0.467089887
1.0825,0.459134916,-1.82332926
1.085,-0.568498246,-1.7374748
1.0875,-0.501893199,0.616152011
1.09,0.86742542,1.02153175
1.0925,1.07042564,-0.209749856
1.095,0.356677798,-0.749692211
1.0975,-1.51719404,-0.106792704
1.1,-1.68355272,0.259517884
1.1025,-0.455779205,1.39286707
1.105,0.463442344,0.467626558
1.1075,0.751870914,-1.81715593
1.11,-0.12480701,-1.10806171
1.1125,-0.49827597,-0.440747701
1.115,0.491059776,0.768949556
1.1175,1.13720942,0.247309313
1.12,0.969217004,0.121301026
1.1225,-0.69396108,-0.3718703
1.125,-1.32319688,1.13162188
1.1275,-0.78286738,1.13535799
1.13,0.746216229,-0.178728
1.1325,0.592867669,-1.28322743
1.135,-0.0284598257,-1.88002463
1.1375,-0.721378457,-0.353617943
1.14,-0.554105078,0.791881783
1.1425,1.27662055,0.949230222
1.145,1.05885792,-0.208119942
1.1475,-0.631999933,-0.555739607
1.15,-0.720778365,0.055692103
1.1525,-1.18485624,1.37233511
1.155,-0.0503342302,1.16943587
1.1575,0.939524837,-0.516110363
1.16,0.272672939,-1.01290823
1.1625,-0.486298596,-0.237491181
1.165,0.0552656938,0.702846625
1.1675,1.11200228,0.494384898
1.17,1.77160707,0.502240133
1.1725,-0.0607681088,-0.781532941
1.175,-1.134813,-0.741674895
1.1775,-1.73804649,1.8029495
1.18,-0.683376337,0.738347682
1.1825,0.251624503,-0.459206079
1.185,0.803927998,-0.353309955
1.1875,0.268057553,-0.70951115
1.19,-0.347532548,0.185926988
1.1925,0.538411909,1.64477305
1.195,1.08306364,0.376721176
1.1975,-0.00880221394,-0.505199252
1.2,-1.2277013,0.703253336
1.2025,-1.64895765,1.14812587
1.205,-0.840553344,1.64907406
1.2075,1.18712025,0.42793802
1.21,1.09472014,-1.46929561
1.2125,-0.0658528522,-1.57689276
1.215,-0.499821499,-0.700003453
1.2175,0.541215748,0.169630028
1.22,0.708631244,1.10023331
1.2225,0.779791723,0.186122162
1.225,-0.838933575,-0.518211104
1.2275,-1.07460794,0.209403787
1.23,-0.58354756,0.768735295
1.2325,1.08743193,0.260266991
1.235,1.42540899,-1.58042148
1.2375,-0.174011879,-1.55866832
1.24,-0.0401008225,-0.830400533
1.2425,-0.265287947,1.37496656
1.245,0.499267288,1.45722695
1.2475,0.416513501,0.619043735
1.25,-1.03506861,-0.713423082
1.2525,-1.25187083,0.277163851
1.255,-1.08244707,0.653900753
1.2575,0.733025603,0.950850063
1.26,1.08442649,-1.35639189
1.2625,1.14830338,-0.78221972
1.265,-0.390969846,-0.464473038
1.2675,-0.393336825,1.85529558
1.27,-0.708756928,1.69587836
1.2725,0.744744515,0.159056218
1.275,0.176594873,0.816698327
1.2775,-1.05223497,-0.180286931
1.28,-0.959427717,0.80014429
1.2825,0.620712819,0.143479775
1.285,1.43291718,-1.44285872
1.2875,0.88353435,-0.938354177
1.29,-0.564042321,-1.10937359
1.2925,-1.3100006,0.591355089
1.295,-0.00155894063,0.922512929
1.2975,0.884114066,1.24813338
1.3,0.134530969,-0.537611232
1.3025,-0.742626499,-0.120214188
1.305,-0.494509289,-1.02339227
1.3075,0.825776184,0.284252934
1.31,0.95097964,0.632125936
1.3125,1.2729929,-0.96261792
1.315,-0.563709444,-0.527738375
1.3175,-1.62652072,0.232007917
1.32,-0.793724142,1.0565721
1.3225,0.614847245,0.358254048
1.325,1.05945814,-0.776642911
1.3275,0.172928795,-1.27259584
1.33,-0.292075457,0.263645292
1.3325,0.140469582,0.900449112
1.335,1.03548782,0.635545369
1.3375,1.05694007,-0.822805171
1.34,-0.626370054,-0.298476911
1.3425,-1.58422997,0.857722365
1.345,-1.00453231,0.798459853
1.3475,0.157743823,1.4379981
1.35,1.26663354,-1.15748536
1.3525,0.393007151,-1.80856887
1.355,-0.737855978,-0.932677214
1.3575,-0.525717718,0.988162355
1.36,0.77453732,0.762634153
1.3625,0.866174923,0.041966088
1.365,-0.666985026,0.204922513
1.3675,-1.05232328,0.627778312
1.37,-1.30793375,1.26040423
1.3725,0.0808646698,1.44795494
1.375,1.31901964,-0.521271202
1.3775,0.926017007,-2.06838838
1.38,-0.803636161,-0.998987227
1.3825,-1.16211017,0.101879937
1.385,0.0988835583,1.34426596
1.3875,0.488038943,0.389291361
1.39,-0.0221743936,-1.7856624
1.3925,-1.27620985,-0.478128918
1.395,-1.00791174,0.886566829
1.3975,0.602940988,0.603203067
1.4,1.55711908,-0.614133251
1.4025,0.895814532,-1.01675091
1.405,-0.840793412,-0.923347242
1.4075,-1.7785178,0.474697587
1.41,-0.516765104,1.42279148
1.4125,0.423905397,0.78433634
1.415,0.432108528,-1.30144094
1.4175,-0.342936327,-1.13011788
1.42,-0.533057586,0.415499703
1.4225,-0.381914835,0.22487709
1.425,0.691602148,0.158406013
1.4275,0.594239966,-1.3716539
1.43,-1.09209816,-0.960790962
1.4325,-1.26927353,0.309311695
1.435,-0.383316459,1.661756
1.4375,0.829863563,1.07940922
1.44,1.28468258,-0.634490639
1.4425,0.170621169,-1.51150106
1.445,-0.70669083,-1.39566271
1.4475,-0.74456557,0.572088962
1.45,0.144990303,0.330981022
1.4525,0.559512709,-0.214147679
1.455,-0.313525158,-0.270839738
1.4575,-0.881792582,-0.208437107
1.46,-0.247600375,0.866801983
1.4625,1.06480024,1.02262076
1.465,1.284589,-0.716545999
1.4675,0.0368836596,-1.36498563
1.47,-0.860813433,-0.0294254339
1.4725,-1.50939323,0.692901231
1.475,-0.514405654,1.57850808
1.4775,0.678118742,-0.0113752753
1.48,0.534290019,-0.915665449
1.4825,-0.269741181,-0.670418331
1.485,-0.462135116,0.830393366
1.4875,0.325569476,0.510058423
1.49,0.994301194,-0.209055031
1.4925,0.0798745483,-0.895794408
1.495,-1.69832328,-0.97114678
1.4975,-1.39436428,1.4704641
1.5,0.287251519,1.23297293
1.5025,1.73405565,-0.316319305
1.505,1.08393897,-0.880120764
1.5075,0.274060733,-1.58687219
1.51,-0.323318099,-0.547312963
1.5125,-0.47893144,0.196152266
1.515,0.40882845,0.655161178
1.5175,0.624675497,0.0420505797
1.52,-0.890999348,-0.394988645
1.5225,-0.428552881,0.12675177
1.525,0.563463845,0.734727355
1.5275,1.14386991,-0.376960347
1.53,1.24434769,-1.87093185
1.5325,-0.251280517,-1.43595247
1.535,-1.46016221,0.280210685
1.5375,-1.22453649,1.63055063
1.54,0.791335194,1.30642407
1.5425,1.02589136,1.09528623
1.545,0.577986925,-0.27520469
1.5475,-0.398391112,-0.689340384
1.55,-0.124993275,0.77889078
1.5525,0.657514634,0.487273913
1.555,-0.0838704984,-0.628919447
1.5575,-0.460205075,-0.531694665
1.56,-0.975426182,0.284621305
1.5625,-0.538886308,1.38839018
1.565,0.627941754,1.56444073
1.5675,1.5613433,-0.492614826
1.57,0.784251759,-1.47721631
1.5725,-1.13441135,-1.41721992
1.575,-1.60328827,0.709620248
1.5775,-0.411184816,1.16107854
1.58,0.34529091,0.35691504
1.5825,0.387128028,-0.388515608
1.585,-0.632725792,-0.302196289
1.5875,-0.154040122,0.456479875
1.59,0.177677852,0.207194495
1.5925,0.745696825,-0.581587688
1.595,0.120478641,-1.25554659
1.5975,-1.3484844,-0.518655194
1.6,-0.838293808,0.929765089
1.6025,0.621015733,1.34584746
1.605,1.2474307,0.579458162
1.6075,1.39639057,-1.20541049
1.61,-0.0500169743,-1.37250005
1.6125,-0.67860968,-0.765857983
1.615,-0.799994726,0.103316354
1.6175,0.349364197,0.26339773
1.62,0.525559101,-0.765678667
1.6225,-0.404190871,-0.236176995
1.625,-0.798663968,0.0363158723
1.6275,-0.0358325498,1.10154592
1.63,1.11171109,-0.198624487
1.6325,1.10429242,-1.21236754
1.635,-0.807643797,-1.30203069
1.6375,-1.56313519,1.06576207
1.64,-0.330886663,0.846814138
1.6425,1.24967127,1.54808524
1.645,1.76493664,0.526099978
1.6475,0.608892397,-0.192169259
1.65,-1.0819669,-0.962919783
1.6525,-0.906094513,-0.0749768172
1.655,-0.108738448,0.556730139
1.6575,0.712523347,-0.310020774
1.66,0.430571198,-0.758373697
1.6625,-0.29661764,-0.449387413
1.665,-0.349362488,1.0531188
1.6675,0.801619215,0.690774537
1.67,1.14408963,-0.588723861
1.6725,-0.232273819,-1.39988916
1.675,-1.20571734,-0.570515694
1.6775,-1.25245851,1.2375933
1.68,0.484451033,1.66345205
1.6825,1.30913975,0.550486122
1.685,1.0797218,-1.27652535
1.6875,-0.0559105653,-1.06054513
1.69,-1.05582411,-0.4187096
1.6925,0.281490181,0.311597134
1.695,0.432703885,0.999695299
1.6975,0.646840079,-0.0530744126
1.7,-0.429036511,-0.644243043
1.7025,0.0441947048,0.664527666
1.705,0.453912703,0.985656694
1.7075,0.647223726,-0.607579202
1.71,-0.0939938411,-1.4882038
1.7125,-1.13577599,-0.813454934
1.715,-1.59294608,0.59955506
1.7175,-0.497417528,1.42449193
1.72,1.00361239,1.1996339
1.7225,1.76382063,-0.332739796
1.725,0.442599167,-0.997877489
1.7275,-1.07114023,0.505398779
1.73,-0.589500452,0.241588237
1.7325,0.136172444,0.7001658
1.735,0.0752996509,-0.126078202
1.7375,0.150127578,0.085738504
1.74,-0.522076972,-0.00209420658
1.7425,-0.0411928341,0.488025332
1.745,0.570412682,-0.341040306
1.7475,0.346541631,-1.00483353
1.75,-0.429618703,-2.07319254
1.7525,-1.11039761,-0.201164233
1.755,-0.776299904,1.42244158
1.7575,1.2475217,2.04795966
1.76,1.43067537,0.145354948
1.7625,0.749583646,-0.92233271
1.765,-1.09959572,-0.476651816
1.7675,-1.29432794,-0.138409683
1.77,0.040963759,0.112445282
1.7725,0.805313535,0.109371812
1.775,0.559591248,-0.978981436
1.7775,0.10778861,0.0428067613
1.78,-0.595245153,0.779523229
1.7825,0.300546339,0.511353231
1.785,0.814356795,-0.439748141
1.7875,0.0491095347,-1.35031305
1.79,-0.957832326,-0.738461787
1.7925,-0.299308739,1.70249558
1.795,0.596540426,1.60959707
1.7975,1.34693309,1.37754876
1.8,0.673866035,-1.137875
1.8025,-0.920205663,-1.7863798
1.805,-1.72479701,-0.0185285048
1.8075,-0.180733953,0.763133382
1.81,0.985644483,0.29898737
1.8125,1.57850002,0.315837095
1.815,0.447773992,-1.02711984
1.8175,-0.587762886,0.702335661
1.82,-0.454663607,0.891464973
1.8225,0.580166327,0.167766982
1.825,0.447063803,-0.87247148
1.8275,-0.340815781,-0.857440362
1.83,-0.841497753,0.61467424
1.8325,0.272451278,1.01409043
1.835,0.875685057,0.926816651
1.8375,0.646296295,-0.8719846
1.84,-0.72336525,-1.63689136
1.8425,-1.25801894,-0.121510934
1.845,-0.583686526,1.14693984
1.8475,0.984040663,1.4936694
1.85,1.12114987,0.00106683149
1.8525,0.391923809,-1.34159574
1.855,-1.01528365,-0.514580195
1.8575,-1.07832017,0.951477753
1.86,0.166522463,0.349110777
1.8625,0.947287805,-0.211408681
1.865,0.253693251,-1.11860404
1.8675,0.174274328,-0.190439126
1.87,-0.11789049,0.987676195
1.8725,0.279240258,0.412911884
1.875,0.612441496,-0.999670533
1.8775,0.126139885,-1.27614843
1.88,-0.808725336,-0.758318023
1.8825,-0.639748716,0.488655446
1.885,0.680795486,1.2112786
1.8875,1.18796895,0.428236288
1.89,0.431186874,-0.633585075
1.8925,-1.25515491,-1.26589543
1.895,-1.50025482,0.681138598
1.8975,-0.0228181656,1.26268803
1.9,1.1470586,0.451670355
1.9025,1.27727032,0.081798015
1.905,0.0324154772,-0.421637561
1.9075,-0.945350587,0.0826480434
1.91,-0.472910859,0.75026519
1.9125,0.265099591,-0.206006629
1.915,0.842698366,-1.07786695
1.9175,0.0844852065,-0.326310795
1.92,-0.920041633,0.00418540488
1.9225,0.0767644769,0.791079289
1.925,0.747459049,0.433606093
1.9275,0.0319946752,-1.49475619
1.93,-0.620089563,-1.66945515
1.9325,-1.20468626,-0.274820149
1.935,0.609668336,0.817997845
1.9375,1.18672042,1.39151027
1.94,1.57989352,-0.289577185
1.9425,-0.188031198,-0.711240364
1.945,-1.48271388,-0.773113198
1.9475,-1.08042924,0.08138617
1.95,0.380151882,1.16760546
1.9525,1.77342673,-0.0621760864
1.955,0.552980144,-1.03445978
1.9575,-0.866142231,0.138887724
1.96,-0.759242636,0.486624511
1.9625,-0.288423195,-0.0162739794
1.965,0.508526705,-1.03974238
1.9675,0.626401948,-1.05338096
1.97,-0.175320514,0.519245086
1.9725,-0.399212496,0.836382513
1.975,1.08477952,0.821794139
1.9775,0.759231289,-0.27665656
1.98,-0.261302905,-1.56992098
1.9825,-1.32921927,-0.911444614
1.985,-0.661527509,0.194002473
1.9875,0.640770866,1.0775681
1.99,1.31802209,0.93332253
1.9925,0.153493836,-1.46680265
1.995,-0.984819972,-0.724491644
1.9975,-0.955533606,-0.550689435
2,-0.0981121841,0.362485768
2.0025,1.34478154,0.402396696
2.005,1.19738851,0.00298284191
2.0075,-0.720666586,-0.0609915703
2.01,-1.12974718,0.946670901
2.0125,-0.865789857,0.855998172
2.015,0.70468232,-0.113246638
2.0175,1.01615264,-2.08031361
2.02,0.225341863,-0.773469442
2.0225,-0.714751956,0.52100745
2.025,-0.52347236,1.07534471
2.0275,0.340220932,-0.143027332
2.03,0.827994788,-1.43398517
2.0325,-0.457939496,-0.790909091
2.035,-0.695492426,-0.464154971
2.0375,-0.133729786,1.17533457
2.04,0.945407156,1.51619965
2.0425,1.46336837,-0.520003654
2.045,-0.716451511,-0.75860954
2.0475,-1.40371312,-1.39862697
2.05,-0.700300321,0.591111893
2.0525,1.15525544,0.852026345
2.055,1.22387825,0.0379382117
2.0575,0.286443422,-0.4618808
2.06,-1.01238411,-0.0940860569
2.0625,-0.77291975,0.4043675
2.065,0.736135735,0.97019901
2.0675,1.5994007,-0.576203067
2.07,0.935556789,-0.820408707
2.0725,-0.548853797,-0.0138670104
2.075,-1.08993866,0.940742303
2.0775,-0.223272898,1.59142257
2.08,0.722443012,-0.460432146
2.0825,0.574198086,-1.32179205
2.085,-0.197246021,-1.08957241
2.0875,0.0435386551,1.05235929
2.09,0.0831104661,1.56953814
2.0925,0.777705598,-0.0239836688
2.095,-0.555610649,-1.48206842
2.0975,-0.858928134,-0.981650729
2.1,-0.613982743,0.524576748
2.1025,0.369243953,1.22148633
2.105,0.943481217,0.608639562
2.1075,0.179919232,-0.611918108
2.11,-0.735811259,-1.1946124
2.1125,-1.39127212,-0.00497042685
2.115,0.432055127,1.01346665
2.1175,0.993341722,1.05647577
2.12,1.37882129,0.293600941
2.1225,-0.826683343,0.421473843
2.125,-1.48669892,0.331177258
2.1275,-0.992466588,1.49899398
2.13,0.481747014,-1.15067883
2.1325,1.3171924,-0.581600353
2.135,-0.267586721,-0.577196416
2.1375,-0.89604999,0.623502819
2.14,-1.20613511,1.18299815
2.1425,-0.208158364,0.371754896
2.145,0.906135162,-0.971460935
2.1475,0.268845148,-1.95621249
2.15,-0.486442277,0.347074749
2.1525,-0.179396864,0.831523151
2.155,0.360504115,1.09950303
2.1575,0.355377946,-1.09037197
2.16,-0.286422918,-1.78439293
2.1625,-0.616425641,-1.54399808
2.165,-0.446885215,0.999587378
2.1675,0.880025786,0.59809743
2.17,0.523485933,-0.476461313
2.1725,-0.0636986182,-0.930090621
2.175,-1.23923712,-1.35721135
2.1775,-1.04661002,-0.237587888
2.18,0.779990667,0.689479212
2.1825,1.55027376,0.574584438
2.185,0.416087112,0.00338264157
2.1875,-1.14824421,-0.164052129
2.19,-1.28531853,0.449148966
2.1925,0.130961064,0.554462375
2.195,1.31989948,-0.195400454
2.1975,0.596722324,-1.16473814
2.2,-0.693240066,-0.218982714
2.2025,-1.21926289,0.533103762
2.205,-0.614933756,0.171423593
2.2075,0.476333811,-0.158441379
2.21,0.964517988,-1.41529502
2.2125,-0.0240897433,-1.30998999
2.215,-0.521375457,0.559043198
2.2175,-1.27467669,1.58372418
2.22,0.663885922,0.621265356
2.2225,0.919888958,-0.650882101
2.225,-0.399761849,-1.75540364
2.2275,-0.13132626,-0.0940581706
2.23,0.0911806379,1.22329546
2.2325,0.140736753,0.376341132
2.235,-0.011455876,-0.748548701
2.2375,-0.457742769,-1.30930266
2.24,-0.520208411,-0.169072585
2.2425,0.11225276,0.977205284
2.245,0.886131604,1.41851765
2.2475,0.511826795,0.183650076
2.25,-0.933728817,-0.675881993
2.2525,-1.17032029,-1.11915445
2.255,-0.0519461802,0.55893695
2.2575,1.14288363,0.667574602
2.26,0.956130898,-0.481954867
2.2625,-0.04169178,-0.0102977173
2.265,-1.50841824,0.447630258
2.2675,-1.12818369,-0.205968932
2.27,0.554547479,-0.661305442
2.2725,1.33573242,-0.598492684
2.275,0.27011299,-0.197043337
2.2775,-0.984376791,0.896205251
2.28,-1.36272334,0.419343335
2.2825,-0.189829141,0.572768877
2.285,1.08743443,-0.165884374
2.2875,0.657194261,-1.33615547
2.29,-0.158004938,-0.610909062
2.2925,-1.53435295,1.05823676
2.295,-0.626011331,1.35789654
2.2975,0.603690449,-0.119404699
2.3,0.869477879,-1.10396166
2.3025,-0.413307053,-1.55111831
2.305,-0.660222608,0.556669209
2.3075,-0.361315382,0.889323603
2.31,0.590861299,0.153926885
2.3125,0.300935842,-0.611270065
2.315,-0.151450173,-0.915198212
2.3175,-0.0712354384,-0.142914905
2.32,-0.0481435844,0.993087125
2.3225,0.950612599,1.185163
2.325,-0.0965741586,-0.240715173
2.3275,-0.299384609,-1.97768088
2.33,-0.748263954,-1.28449114
2.3325,-0.0851715859,0.979926245
2.335,0.936458646,1.41996501
2.3375,0.467698,-0.23256175
2.34,-0.411655355,-0.751366526
2.3425,-1.26929366,-0.055964243
2.345,0.173137494,0.856342777
2.3475,1.24153497,-0.242378654
2.35,1.37376859,-0.391430552
2.3525,-0.639879674,0.449247764
2.355,-1.61560692,-0.212565384
2.3575,-0.587126049,0.627365529
2.36,1.00683156,0.163224339
2.3625,1.73377456,0.171892978
2.365,0.289433692,-0.7817556
2.3675,-1.73034999,0.398284416
2.37,-1.898168,0.933011657
2.3725,0.295082411,0.344161608
2.375,1.58747736,-1.10324989
2.3775,1.05432272,-0.749116112
2.38,-1.02132999,0.843499357
2.3825,-1.8142847,0.988694285
2.385,0.148581482,1.39572454
2.3875,1.3759012,-0.564705569
2.39,0.609873266,-1.78126668
2.3925,-0.717129849,-0.460504105
2.395,-1.22018413,1.6782271
2.3975,-0.674914436,1.53043933
2.4,0.620776542,0.62668999
2.4025,0.746283994,-1.84269296
2.405,-0.157514226,-2.07978604
2.4075,-0.787654786,0.487303401
2.41,-0.103286057,1.93861175
2.4125,0.47905291,1.3889295
2.415,0.772839121,-1.4118376
2.4175,0.221247927,-2.17597296
2.42,-0.464081467,0.4520925
2.4225,-0.314691755,1.65780635
2.425,0.56774694,0.988659441
2.4275,0.380262247,-1.38978014
2.43,0.235198679,-1.52827884
2.4325,-0.587110066,-1.01678091
2.435,-0.388406224,0.574729489
2.4375,0.899846849,0.389119376
2.44,0.796434027,-0.00909510665
2.4425,-0.339943545,-0.449146616
2.445,-0.104785466,0.00262880635
2.4475,-0.229008054,0.585197567
2.45,0.995578335,0.651739373
2.4525,0.60685534,0.289050657
2.455,-0.406406969,-0.211276309
2.4575,-1.18642781,-0.448662073
2.46,-0.322818551,0.307915893
2.4625,0.947428877,0.24567629
2.465,1.2054632,0.779026226
2.4675,-0.442369995,-0.975181764
2.47,-1.54613359,-0.27025751
2.4725,-0.305491351,0.82110404
2.475,0.549326683,0.553430031
2.4775,1.1354221,-0.43966641
2.48,0.109054713,0.15759395
2.4825,-1.19322043,-0.0353337517
2.485,-1.1687028,0.174138578
2.4875,0.0465906214,0.52657723
2.49,1.24568816,0.298257257
2.4925,0.436740483,-0.726241109
2.495,-1.01216529,-0.503434965
2.4975,-1.60436608,0.535958337
"""]
if __name__ == "__main__":
    main()
