"""频域相干图  /  Coherence spectrum   ·   coherence
传感器间频率相关性
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_coherence.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   fusion   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   bloom   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   coral   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
参考入口  https://docs.scipy.org/doc/scipy/reference/signal.html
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
        "seed": 1799287656,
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
        "seed": 1916248786,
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
        "seed": 87069252,
    },
]
KEY = "coherence"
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
0,0.122092637,-0.746027832
0.0025,0.388450705,-0.684550421
0.005,0.989853945,-0.650108287
0.0075,1.1507429,-0.854341017
0.01,1.44051553,-0.482680797
0.0125,1.35472239,-1.36638554
0.015,1.02730784,-0.667056964
0.0175,0.843343278,0.199954531
0.02,0.475814095,0.736716601
0.0225,0.0570416576,1.20470917
0.025,-0.351994124,1.27587384
0.0275,-0.655840729,1.39622707
0.03,-0.652610786,1.40312561
0.0325,-0.515183911,1.67468198
0.035,-0.29086326,1.10753175
0.0375,-0.026593428,0.683084021
0.04,0.282568518,0.21185766
0.0425,0.622336225,0.136453977
0.045,0.792039677,-1.04308773
0.0475,0.765436595,-1.40225522
0.05,0.51888531,-0.480656554
0.0525,0.272114872,0.34338533
0.055,-0.24224053,0.0278753301
0.0575,-0.586827896,0.467926426
0.06,-0.972413981,0.590465665
0.0625,-1.2785201,0.900777834
0.065,-1.35040986,0.476382297
0.0675,-1.35337346,0.136338836
0.07,-1.17901807,0.142293934
0.0725,-0.824363295,0.219496543
0.075,-0.430513609,-0.381462007
0.0775,0.194993451,-1.52857334
0.08,0.551396048,-1.11509527
0.0825,1.08360182,-1.16464125
0.085,1.48080887,-1.63793922
0.0875,1.49193957,-1.58753745
0.09,1.23121609,-0.717097797
0.0925,1.16647686,-0.220139648
0.095,0.919538671,0.0247530817
0.0975,0.370159722,0.725108847
0.1,-0.0945010373,0.558552181
0.1025,-0.556345954,1.08914418
0.105,-0.621112721,1.67823717
0.1075,-0.669795372,1.75286796
0.11,-0.498517665,0.845868168
0.1125,-0.459126982,1.07804917
0.115,-0.248493803,0.225746305
0.1175,0.109234274,-0.105737184
0.12,0.339570717,-0.514079436
0.1225,0.506789428,-0.79336079
0.125,0.499876663,-0.73607741
0.1275,0.481079659,0.104386315
0.13,0.106154745,-0.343814141
0.1325,0.0259393314,-0.273544084
0.135,-0.460841997,0.295307466
0.1375,-0.766336015,0.602567366
0.14,-1.04645838,1.20111629
0.1425,-1.17531555,0.829485853
0.145,-1.13270497,0.620992711
0.1475,-0.835685158,0.254895997
0.15,-0.319344418,-0.176402603
0.1525,-0.0799250722,-0.568451106
0.155,0.587036822,-0.80223908
0.1575,0.991902426,-0.925819735
0.16,1.38020353,-1.14506781
0.1625,1.45168491,-0.96984338
0.165,1.48028402,-0.82709876
0.1675,1.11130914,-0.398519018
0.17,0.821071389,-0.0470871681
0.1725,0.230028924,1.28445049
0.175,-0.262857772,0.818972981
0.1775,-0.761249251,0.940295289
0.18,-1.12873243,1.33840609
0.1825,-1.34379213,1.16178693
0.185,-1.3149491,1.46701417
0.1875,-1.20012157,0.853732082
0.19,-0.768820158,0.35672887
0.1925,-0.368584596,0.238640973
0.195,-0.0318840078,-0.739168744
0.1975,0.410776651,-1.20891586
0.2,0.787164929,-1.85141543
0.2025,0.811422931,-0.656415133
0.205,0.700278201,-1.12076885
0.2075,0.713172605,-0.52250089
0.21,0.385512882,-0.688511522
0.2125,0.213534069,0.102481533
0.215,-0.213403449,0.509276645
0.2175,-0.347769346,0.815148987
0.22,-0.471207023,0.665680449
0.2225,-0.425975437,0.646307315
0.225,-0.421588233,0.871183347
0.2275,0.067783736,0.400978956
0.23,0.101670948,0.287638487
0.2325,0.433852654,-0.120313866
0.235,0.737662517,-1.23615477
0.2375,0.772647442,0.122487547
0.24,0.669614922,-0.377429828
0.2425,0.518123886,-0.434748353
0.245,0.328690797,0.25688862
0.2475,-0.025733064,-0.0538565981
0.25,-0.501659454,-0.00391675347
0.2525,-0.804790143,1.61967417
0.255,-1.27797365,0.603779813
0.2575,-1.3290625,0.531413615
0.26,-1.21572285,-0.176666567
0.2625,-0.895590639,0.258753993
0.265,-0.577098082,0.168463283
0.2675,-0.0365274234,-0.696355632
0.27,0.465244417,-0.393831697
0.2725,0.923211871,-1.0085907
0.275,1.35503324,-1.01247444
0.2775,1.53863246,-0.939991986
0.28,1.49736316,-1.17263503
0.2825,1.33414442,-0.416347939
0.285,0.82446392,0.278126963
0.2875,0.501593297,0.311954554
0.29,-0.0980571587,1.11815765
0.2925,-0.814736422,1.18700568
0.295,-1.12960963,1.57327045
0.2975,-1.32421077,2.15543903
0.3,-1.4535618,1.06736508
0.3025,-1.33740941,0.639971116
0.305,-0.912383888,1.19120419
0.3075,-0.610748795,-0.288562834
0.31,-0.1207579,-0.822334931
0.3125,0.520732865,-0.454559943
0.315,0.874529608,-1.86955566
0.3175,1.14302725,-1.00821836
0.32,1.26523401,-1.95118948
0.3225,1.09454089,-0.614593829
0.325,0.656222756,-0.45812309
0.3275,0.608862801,-0.37864994
0.33,0.228455109,0.84504004
0.3325,-0.145818837,0.182980695
0.335,-0.454167381,0.887291528
0.3375,-0.823935055,0.953584055
0.34,-0.77425054,1.01351354
0.3425,-0.638155405,0.805974942
0.345,-0.488323392,0.442640796
0.3475,-0.280017567,0.487995953
0.35,0.389542377,-0.176728338
0.3525,0.268171133,-0.654333184
0.355,0.510833174,-0.899833584
0.3575,0.592344724,-0.729105772
0.36,0.286065446,-1.30241523
0.3625,0.126416508,-0.913518204
0.365,0.0338431361,0.297542025
0.3675,-0.161152905,0.410081896
0.37,-0.433671867,0.256259673
0.3725,-0.396097801,0.887075669
0.375,-0.373619661,1.05203219
0.3775,-0.445533591,0.0670785807
0.38,-0.235460852,0.475875237
0.3825,0.122048364,0.475535719
0.385,0.404277323,-0.117305357
0.3875,0.582090997,-0.5475382
0.39,0.829813358,-0.510423013
0.3925,0.695679182,-0.223118579
0.395,0.76635115,-0.427748322
0.3975,0.354765699,-0.0200495256
0.4,-0.0425742996,0.176194353
0.4025,-0.385213431,0.125323959
0.405,-0.670582123,0.472088051
0.4075,-0.976076432,0.746527249
0.41,-1.26786402,0.44487927
0.4125,-1.07975593,0.826126773
0.415,-0.880430764,0.0934846435
0.4175,-0.594285726,0.540208482
0.42,-0.130543726,-0.235670475
0.4225,0.556683709,-0.410867304
0.425,0.776773327,-1.52282161
0.4275,1.04960041,-0.89090932
0.43,1.29738503,-1.39122708
0.4325,1.22878558,-1.44131601
0.435,0.930612159,-0.494700806
0.4375,0.604523735,-0.197581692
0.44,-0.00350226792,0.350955599
0.4425,-0.490544791,1.32317347
0.445,-0.952407229,1.17414601
0.4475,-1.29979037,0.985931245
0.45,-1.27039566,1.34486429
0.4525,-1.38585667,0.449057228
0.455,-1.03810881,0.455455286
0.4575,-0.497620498,0.190228272
0.46,-0.174609754,-0.290908808
0.4625,0.461509748,-0.562666353
0.465,1.10868133,-0.966224865
0.4675,1.28558435,-1.38572466
0.47,1.48857125,-1.35909266
0.4725,1.57961437,-0.769773367
0.475,1.17884738,-0.526589251
0.4775,0.706812678,0.0826442432
0.48,0.147975601,-0.0163249997
0.4825,-0.536176428,1.46209224
0.485,-1.07371528,1.71473401
0.4875,-1.44635346,1.48662048
0.49,-1.64258567,1.54950256
0.4925,-1.48050729,1.62079623
0.495,-1.05910974,0.398832092
0.4975,-0.596341354,0.524560364
0.5,-0.0787362129,-0.862281496
0.5025,0.728852979,-1.15352238
0.505,1.02997002,-1.51170494
0.5075,1.41055586,-1.6688049
0.51,1.60923758,-1.54458028
0.5125,1.52517605,-1.14075588
0.515,0.955873334,-0.11637968
0.5175,0.376532852,-0.219313272
0.52,0.0302471709,-0.00444409445
0.5225,-0.782516928,1.29150843
0.525,-1.18395134,1.66223434
0.5275,-1.32348502,1.27030325
0.53,-1.48118228,1.75228251
0.5325,-1.27632374,0.637348822
0.535,-0.829629308,0.211014492
0.5375,-0.268192601,0.191857295
0.54,0.330405747,-0.729099717
0.5425,0.719720235,-0.883386556
0.545,1.35406627,-1.33876816
0.5475,1.41736301,-1.24892237
0.55,1.47028593,-1.23209924
0.5525,1.3263519,-0.692701321
0.555,0.889284386,-0.413460739
0.5575,0.416609009,0.0392265519
0.56,-0.271056736,0.556785831
0.5625,-0.867595943,1.37526279
0.565,-1.15962282,1.56331921
0.5675,-1.62536761,1.32718087
0.57,-1.55177523,1.00487146
0.5725,-1.25374464,0.673901201
0.575,-0.767683213,0.55342455
0.5775,0.0356619763,-0.228104862
0.58,0.439834791,-0.407141272
0.5825,0.987149336,-1.56710054
0.585,1.45543766,-1.51484986
0.5875,1.41563615,-1.41656572
0.59,1.36119828,-1.1391294
0.5925,1.22337953,-0.381689788
0.595,0.543770892,-0.203610679
0.5975,-0.0515131709,0.603407215
0.6,-0.623663668,0.996769547
0.6025,-1.03898128,0.924016132
0.605,-1.46880878,1.18963364
0.6075,-1.35954355,1.30229158
0.61,-1.40600388,0.951422137
0.6125,-0.958526279,1.11276406
0.615,-0.422527576,0.0984553851
0.6175,0.322759323,-0.565538327
0.62,0.679981003,-1.04665057
0.6225,1.17088877,-1.35406691
0.625,1.50226308,-1.22705834
0.6275,1.39952828,-1.69413815
0.63,1.20477743,-0.85201819
0.6325,0.792114489,-0.351710823
0.635,0.0748413176,0.143560347
0.6375,-0.711011696,1.06115217
0.64,-1.11886583,0.99893167
0.6425,-1.53476436,1.68907559
0.645,-1.4890895,1.69101068
0.6475,-1.43841156,1.56120589
0.65,-0.828805727,1.01696564
0.6525,-0.48994252,0.1883526
0.655,0.302238821,-0.550309261
0.6575,0.821601156,-0.859307791
0.66,1.37005959,-1.91788901
0.6625,1.49317685,-1.28689278
0.665,1.52644656,-0.77944242
0.6675,1.27494038,-0.108446444
0.67,0.556176541,-0.842377063
0.6725,0.0341609776,0.573523718
0.675,-0.65193459,1.22387171
0.6775,-1.16084893,1.65842877
0.68,-1.32248299,2.12687405
0.6825,-1.47898824,0.719245363
0.685,-1.30667358,1.20796986
0.6875,-0.836924843,0.97171733
0.69,-0.437581259,0.29173279
0.6925,0.240880081,-1.00204037
0.695,0.925303314,-1.64463984
0.6975,1.35975023,-1.64597533
0.7,1.65592476,-1.76349793
0.7025,1.43867602,-1.39271252
0.705,1.18154607,-0.817864352
0.7075,0.621814227,-0.443717651
0.71,0.0541658612,0.492669163
0.7125,-0.481378357,1.38196079
0.715,-1.0399545,1.14464065
0.7175,-1.23025614,1.14971362
0.72,-1.22336493,1.6423428
0.7225,-1.16181785,1.15535402
0.725,-0.869401751,0.659201696
0.7275,-0.187636657,0.484115964
0.73,0.503312167,-0.468088924
0.7325,0.803621521,-1.21679194
0.735,1.0471322,-0.833776849
0.7375,1.35263315,-0.957766126
0.74,1.07672172,-1.28844407
0.7425,0.981252791,-1.0130088
0.745,0.387615074,0.352354733
0.7475,-0.0311393872,0.947970758
0.75,-0.375575171,0.387608219
0.7525,-0.800708793,1.11836175
0.755,-1.13386172,1.43466621
0.7575,-0.941933828,1.45015984
0.76,-0.921924163,0.762515681
0.7625,-0.601659868,0.578499337
0.765,-0.110133841,0.282918048
0.7675,0.0469422456,-0.449149499
0.77,0.597594833,-0.877907228
0.7725,0.585353888,-0.850304029
0.775,0.716210732,-0.587501969
0.7775,0.703372239,-0.616985516
0.78,0.493328317,-1.30751716
0.7825,0.257098779,-0.494465288
0.785,-0.0343844497,-0.0598890808
0.7875,-0.154575982,0.204753883
0.79,-0.343450226,0.922915427
0.7925,-0.504406799,0.702096308
0.795,-0.488430662,0.611293917
0.7975,-0.485716432,0.400978581
0.8,-0.484167831,-0.302564445
0.8025,-0.365490964,0.573009688
0.805,-0.257024185,-0.598635154
0.8075,-0.0910875767,-0.309631116
0.81,0.0570055465,-0.411601683
0.8125,0.284207016,-0.834147296
0.815,0.407417644,-0.578716623
0.8175,0.598707208,-0.312840293
0.82,0.677894013,-0.503522361
0.8225,0.735476075,-0.509943009
0.825,0.543779828,-0.0600659088
0.8275,0.336044792,-0.13695372
0.83,0.233404357,0.381771023
0.8325,-0.240605647,0.0101301894
0.835,-0.76291644,0.465331542
0.8375,-0.961754803,1.01006112
0.84,-1.00550848,0.299455107
0.8425,-0.872991048,0.11222082
0.845,-0.649286178,0.229525766
0.8475,-0.347184463,0.493631949
0.85,0.202225007,0.0120246201
0.8525,0.681089059,-0.758178916
0.855,1.11625908,-0.742846234
0.8575,1.14830175,-1.31894269
0.86,1.27108467,-0.85025793
0.8625,0.972034166,-0.28327727
0.865,0.477911929,-0.890134798
0.8675,-0.23466248,0.194139153
0.87,-0.821341916,0.230207912
0.8725,-1.37291869,1.17432781
0.875,-1.55023905,1.37883756
0.8775,-1.45362561,1.33569495
0.88,-1.23606299,0.597450397
0.8825,-0.38359424,0.52825029
0.885,0.059290079,-0.518954373
0.8875,0.838633362,-0.995874556
0.89,1.29709439,-1.32639324
0.8925,1.62848246,-1.44474452
0.895,1.66232813,-1.66785546
0.8975,1.08624314,-1.0312955
0.9,0.62822786,-0.0674389614
0.9025,-0.161692982,0.00760296976
0.905,-0.757311937,0.659972401
0.9075,-1.38417956,1.28047123
0.91,-1.29643675,1.58106973
0.9125,-1.22504481,1.3609966
0.915,-0.849926495,1.0066359
0.9175,-0.45140684,0.521296181
0.92,0.106780407,0.345982423
0.9225,0.498646458,-0.841137233
0.925,0.753171215,-1.40754569
0.9275,0.946884743,-2.00211954
0.93,0.743160137,-1.25860314
0.9325,0.390689832,-1.03935551
0.935,0.399465005,-0.432672015
0.9375,0.0438244359,0.243053103
0.94,-0.150245758,-0.0932245809
0.9425,-0.164433066,0.692773104
0.945,-0.180112434,1.1028851
0.9475,-0.210362431,0.903680805
0.95,-0.450325178,0.0348540442
0.9525,-0.515802651,0.746942684
0.955,-0.628235215,0.461197767
0.9575,-0.562368199,-0.147289632
0.96,-0.565658655,-0.450489441
0.9625,-0.279823857,0.0156943431
0.965,0.0183465841,0.0863574687
0.9675,0.280177829,-0.390259401
0.97,0.734209886,-0.516519132
0.9725,1.05374639,-0.669218699
0.975,1.16403184,-0.489578335
0.9775,1.04652135,-0.354669951
0.98,0.741464583,-0.393368506
0.9825,-0.00811683374,-0.380390089
0.985,-0.463159166,0.0545544459
0.9875,-1.11990722,1.10646997
0.99,-1.30066369,0.75315675
0.9925,-1.45514306,1.50081119
0.995,-1.40420239,0.558552017
0.9975,-0.875493171,0.151266293
1,0.082295589,0.385866409
1.0025,0.710696809,-0.863485301
1.005,1.3224978,-1.37999612
1.0075,1.62628045,-1.25462101
1.01,1.43076173,-1.59851294
1.0125,1.13420898,-1.26408992
1.015,0.461896695,-0.772004088
1.0175,-0.0661610668,-0.0660608648
1.02,-0.458113405,1.01912876
1.0225,-0.851259592,1.44129831
1.025,-1.17673834,1.77909653
1.0275,-1.02254503,1.48640435
1.03,-0.935752621,1.03835101
1.0325,-0.379960664,0.882827628
1.035,0.150887106,0.0010494077
1.0375,0.306606718,-0.227897765
1.04,0.542907279,-0.514547156
1.0425,0.488194438,-1.47252569
1.045,0.395080168,-0.817975421
1.0475,0.577498375,-0.900047355
1.05,0.488176875,-0.805851271
1.0525,0.588359543,-0.132851449
1.055,0.287850489,0.517934839
1.0575,0.643693055,0.0455071873
1.06,0.080126586,0.429573524
1.0625,-0.326128066,0.218810792
1.065,-0.513075542,0.164759438
1.0675,-0.965314673,0.512759514
1.07,-1.06147794,0.199102014
1.0725,-1.05557667,0.248743101
1.075,-0.705673227,0.625214421
1.0775,-0.36105604,0.243952259
1.08,0.320266441,0.0765050719
1.0825,0.934405914,-0.314727807
1.085,1.35464454,-0.842343481
1.0875,1.71422034,-1.08410283
1.09,1.26031254,-0.881456965
1.0925,0.76833528,-0.699242431
1.095,0.0765414884,-0.506169093
1.0975,-0.671951426,0.428016134
1.1,-1.09919418,1.41204934
1.1025,-1.34194746,1.24473015
1.105,-1.24517375,2.09425067
1.1075,-0.957195314,1.14260209
1.11,-0.520538394,0.731186066
1.1125,0.242800281,0.228896364
1.115,0.456645275,-0.43385758
1.1175,0.746295233,-1.4714816
1.12,0.575024216,-1.038891
1.1225,0.536473521,-1.55911182
1.125,0.581191438,-1.02190829
1.1275,0.377341486,-0.894925056
1.13,0.333314028,-0.264892268
1.1325,0.371065198,0.330889665
1.135,0.0821587709,1.08523433
1.1375,-0.0113395307,0.390890655
1.14,-0.207669928,0.222257252
1.1425,-0.428441809,0.312605654
1.145,-0.992202213,0.61736044
1.1475,-1.08560917,0.457178072
1.15,-1.13563206,0.710010664
1.1525,-0.713040077,0.0274841029
1.155,-0.309191948,-0.819987484
1.1575,0.364401815,0.113145375
1.16,1.00002012,-0.487582949
1.1625,1.61014125,-1.11977885
1.165,1.52438388,-1.27120981
1.1675,1.21303948,-1.50204497
1.17,0.586538265,-0.768086619
1.1725,-0.164543208,-0.263640221
1.175,-0.903378258,0.929269015
1.1775,-1.25978726,0.479390658
1.18,-1.38501536,1.75067466
1.1825,-1.05324144,1.03337211
1.185,-0.818000591,1.63438318
1.1875,-0.220132935,0.405814766
1.19,0.210238282,-0.108986806
1.1925,0.423164018,0.0338048763
1.195,0.544125774,-0.856133979
1.1975,0.461645088,-1.40127363
1.2,0.405652162,-1.63524711
1.2025,0.409002758,-0.793821976
1.205,0.527135221,-0.38785884
1.2075,0.438270283,-0.241942147
1.21,0.640468776,-0.320918962
1.2125,0.271265322,0.591969327
1.215,0.203176903,0.0539896569
1.2175,-0.577356109,0.608923577
1.22,-0.966289786,0.614134469
1.2225,-1.26296506,0.55166512
1.225,-1.21234139,0.18354465
1.2275,-1.00058159,0.301236228
1.23,-0.387305903,0.405604975
1.2325,0.301793355,0.132411186
1.235,0.88941482,-1.00707346
1.2375,1.39440233,-1.28212009
1.24,1.40746668,-0.942755968
1.2425,1.16974882,-0.573776819
1.245,0.538659962,-0.997165828
1.2475,0.0482548563,-0.543515495
1.25,-0.568202923,0.623548192
1.2525,-0.91190064,1.29195564
1.255,-0.812242509,1.89985221
1.2575,-0.689593405,1.08942264
1.26,-0.341932655,0.860927481
1.2625,-0.341679749,-0.0739253182
1.265,-0.211129911,0.100365832
1.2675,-0.137225549,-0.37254597
1.27,-0.138134789,-1.01738742
1.2725,0.0137046523,-0.540622032
1.275,0.378089617,-1.37345548
1.2775,0.619884562,-0.657844288
1.28,1.13032706,-0.36099689
1.2825,1.30491872,0.101475748
1.285,1.14434771,0.0964328194
1.2875,0.601346497,0.0336746938
1.29,0.130305941,0.0925315258
1.2925,-0.702144975,0.279234175
1.295,-1.32665486,1.01285904
1.2975,-1.4402571,1.37928138
1.3,-1.51345034,0.689168653
1.3025,-0.916258711,1.17867074
1.305,0.0777242425,0.706924463
1.3075,0.353505977,0.0020549634
1.31,0.866791363,-0.893522349
1.3125,0.978127813,-0.938568987
1.315,0.734784433,-2.09147649
1.3175,0.545443704,-1.17171337
1.32,0.297843808,-1.18417057
1.3225,0.214279397,0.0681888802
1.325,0.317866849,0.792334681
1.3275,0.0843838327,1.03227129
1.33,0.0878779704,0.714377283
1.3325,-0.326875462,1.06866934
1.335,-0.713187372,0.735438555
1.3375,-0.905592144,0.0714882207
1.34,-1.0891945,0.441124268
1.3425,-1.11104246,0.756420944
1.345,-0.791512606,-0.302456061
1.3475,0.0883331095,0.542955603
1.35,0.839878218,-0.414668112
1.3525,1.21573835,-0.812752086
1.355,1.41924955,-0.5069302
1.3575,1.36513978,-1.42835541
1.36,0.677585999,-0.839106417
1.3625,0.134755587,-0.776254232
1.365,-0.674901709,-0.125511243
1.3675,-0.629999387,0.670043413
1.37,-0.876179681,1.57098602
1.3725,-0.698944793,2.02605561
1.375,-0.620976314,1.60867531
1.3775,-0.352618438,0.615560943
1.38,-0.605253631,-0.0472528513
1.3825,-0.279854911,-0.38534248
1.385,-0.359610065,-0.650704343
1.3875,-0.144041316,-1.32362206
1.39,0.434231454,-0.667536829
1.3925,0.895412493,-0.880024251
1.395,1.23341943,-0.390208453
1.3975,1.39316762,-0.4973096
1.4,1.16623176,-0.779390082
1.4025,0.472630347,-0.248622804
1.405,-0.36362363,-0.564072231
1.4075,-0.986740568,0.639468811
1.41,-1.41219056,0.952770467
1.4125,-1.38273845,1.64071395
1.415,-0.992179511,1.42750731
1.4175,-0.449652918,0.829837473
1.42,0.100195537,0.540386814
1.4225,0.404332642,-1.03459545
1.425,0.509019431,-0.873415058
1.4275,0.4574394,-1.52582295
1.43,0.221354786,-1.34444754
1.4325,0.462571754,-1.00613278
1.435,0.748677141,-0.35879549
1.4375,0.726073417,-0.117920016
1.44,0.84706206,0.0649919954
1.4425,0.610363176,0.291867903
1.445,0.0379820189,-0.443639042
1.4475,-0.732673345,0.520446981
1.45,-1.37142075,0.778899657
1.4525,-1.44411068,0.844526523
1.455,-1.35124,0.0703469775
1.4575,-0.555854414,1.23009811
1.46,0.147043317,0.398335689
1.4625,0.695144863,0.6639743
1.465,0.959221068,-0.927283394
1.4675,1.21559712,-1.58304885
1.47,0.918963724,-1.65159288
1.4725,0.420304148,-1.12437605
1.475,0.48275959,-0.557709383
1.4775,0.16895239,-0.520524855
1.48,0.231026262,1.15860024
1.4825,0.14635608,0.377897135
1.485,-0.13263984,1.19333682
1.4875,-0.596769454,0.635127862
1.49,-1.10553993,0.669888276
1.4925,-1.23346177,0.321627815
1.495,-1.27173924,-0.115313207
1.4975,-0.80648418,0.563118955
1.5,-0.118840769,0.249863189
1.5025,0.835915989,-0.535382014
1.505,1.15165504,-0.638521441
1.5075,1.42064425,-1.89177965
1.51,1.2225845,-1.39282166
1.5125,0.706273011,-1.60666196
1.515,0.131534634,-0.94621393
1.5175,-0.137183967,0.344316375
1.52,-0.286954935,0.538466835
1.5225,-0.141419878,0.856843352
1.525,-0.277792774,1.17590849
1.5275,-0.495915706,0.751774281
1.53,-0.855443888,0.365547838
1.5325,-1.00632502,0.167822343
1.535,-1.04078257,-0.2407284
1.5375,-0.63204238,-0.883348304
1.54,0.0117631141,0.126828887
1.5425,0.765023019,-0.772701303
1.545,1.43204426,-0.304629725
1.5475,1.50515095,-1.12144159
1.55,1.05849753,-0.80704513
1.5525,0.56486921,-1.16961742
1.555,-0.027387522,-0.469642954
1.5575,-0.350352192,0.520353626
1.56,-0.667642411,0.40884219
1.5625,-0.590210448,1.14487307
1.565,-0.435049314,1.03732926
1.5675,-0.499928567,0.980510914
1.57,-0.641366194,0.653292287
1.5725,-0.818402634,0.381641565
1.575,-0.790572421,-0.309960261
1.5775,-0.405665316,-0.408439827
1.58,0.173723754,0.185072487
1.5825,1.00741585,0.0254492189
1.585,1.44910415,0.0668525291
1.5875,1.62196872,-0.494994966
1.59,1.09422413,-0.618585275
1.5925,0.429385833,-0.68254409
1.595,-0.0884194602,-0.218089602
1.5975,-0.833269502,0.295919697
1.6,-0.983884756,0.491940366
1.6025,-0.71387333,1.39739213
1.605,-0.575772096,1.53449548
1.6075,-0.361910868,1.22602433
1.61,-0.539408782,0.310359133
1.6125,-0.589081483,-0.0783223071
1.615,-0.537163764,-0.613157144
1.6175,-0.243332022,-0.65791931
1.62,0.640653214,-0.520898593
1.6225,1.08140246,-1.14527501
1.625,1.45841751,-0.282917952
1.6275,1.47125162,-0.691669931
1.63,0.911188944,-0.716540956
1.6325,0.050655958,0.0081351999
1.635,-0.745680019,-0.377300612
1.6375,-1.02036588,1.10733664
1.64,-0.929596313,0.819583137
1.6425,-0.730178134,1.05327003
1.645,-0.45039399,1.48640679
1.6475,-0.534034075,0.912371197
1.65,-0.479979591,-0.271460601
1.6525,-0.384642956,-0.310281138
1.655,-0.248079845,-0.869647727
1.6575,0.102454959,-0.690676847
1.66,0.837408862,-0.836870903
1.6625,1.33551327,-0.615464015
1.665,1.48191896,-0.480505373
1.6675,1.24974724,-0.442762001
1.67,0.370205525,0.301623929
1.6725,-0.422704072,0.0339001357
1.675,-1.03615702,-0.127651095
1.6775,-0.900166547,1.75721408
1.68,-0.846498217,1.32297769
1.6825,-0.565336833,1.41884496
1.685,-0.308855494,1.37613514
1.6875,-0.490557033,0.603164177
1.69,-0.425877332,-0.75735504
1.6925,-0.530215955,-1.10800858
1.695,-0.167108228,-1.18131978
1.6975,0.500825868,-1.02183156
1.7,1.09192403,-0.45749779
1.7025,1.41836457,-0.165211332
1.705,1.22481235,-0.674353198
1.7075,0.69044743,-0.69429709
1.71,-0.123855632,-0.757939802
1.7125,-0.786337536,-0.155899276
1.715,-0.951429954,0.996105195
1.7175,-0.715762076,1.28943828
1.72,-0.506403339,1.80749017
1.7225,-0.37520137,1.10858099
1.725,-0.571057595,0.974560109
1.7275,-0.647194432,0.0745096402
1.73,-0.533943789,-0.397973911
1.7325,-0.341041649,-0.858355448
1.735,0.340769976,-0.447344796
1.7375,1.09896312,-0.687231418
1.74,1.48427059,-0.420428651
1.7425,1.33670576,-0.452125423
1.745,0.693557163,-1.7566037
1.7475,-0.0163323462,-0.861004847
1.75,-0.519208553,0.09125308
1.7525,-0.824444659,0.63115878
1.755,-0.646863284,0.947169211
1.7575,-0.470072257,1.17055221
1.76,-0.380961374,0.887017084
1.7625,-0.6862063,0.845383798
1.765,-0.809772821,0.14959654
1.7675,-0.92461988,-0.47941361
1.77,-0.426288858,-1.28043582
1.7725,0.420204766,-0.501304494
1.775,1.08374766,-0.829358681
1.7775,1.64749081,-0.639462953
1.78,1.5475279,-0.392770457
1.7825,0.804593046,-1.0173144
1.785,0.273996737,-0.841411922
1.7875,-0.394016595,-0.014947599
1.79,-0.681626761,0.589992278
1.7925,-0.275597801,1.17770895
1.795,-0.303582017,1.34623143
1.7975,-0.455483085,1.41015802
1.8,-0.879121252,0.00827295929
1.8025,-1.28330947,0.56035088
1.805,-1.05677662,-0.159799319
1.8075,-0.509911941,-0.733896046
1.81,0.516638545,-0.450681763
1.8125,1.06371195,-0.212334008
1.815,1.4076578,-1.18956139
1.8175,1.12526704,-0.421722512
1.82,0.652775824,-0.738442557
1.8225,0.119001859,-1.20845059
1.825,-0.0943278848,-0.94005869
1.8275,-0.157595957,0.121705103
1.83,-0.0448099003,1.45783783
1.8325,-0.337889305,0.945978105
1.835,-0.8301688,0.405007709
1.8375,-1.30741493,0.628269366
1.84,-1.35796967,0.254585964
1.8425,-0.990533587,-0.324184745
1.845,-0.236929818,-0.0983417118
1.8475,0.702122828,-0.556008327
1.85,0.97266602,-0.174047973
1.8525,1.13616101,-0.669707444
1.855,0.695474759,-1.19834687
1.8575,0.514596777,-0.398550007
1.86,0.448633586,-0.738106836
1.8625,0.314371931,-0.152114665
1.865,0.532349411,0.292171708
1.8675,0.21584099,1.33915938
1.87,-0.416448102,1.09566299
1.8725,-1.11308566,0.629710511
1.875,-1.4689492,0.318838276
1.8775,-1.3311806,0.222204353
1.88,-0.79381669,0.332789028
1.8825,0.0219587973,1.02479868
1.885,0.724690631,0.830187749
1.8875,0.928939169,-0.373228897
1.89,0.763111778,-0.892846829
1.8925,0.26401849,-1.41748102
1.895,0.609688016,-1.81335081
1.8975,0.623544353,-1.05917059
1.9,0.983228764,-0.213822208
1.9025,0.725571943,0.678933548
1.905,0.0907890913,1.05217335
1.9075,-0.71035608,0.903720067
1.91,-1.34885965,0.37164091
1.9125,-1.3233567,0.773139293
1.915,-0.938167761,0.832952261
1.9175,-0.402583972,0.639859667
1.92,0.114138355,0.653264588
1.9225,0.156982019,0.105776787
1.925,-0.0538404345,-0.871650844
1.9275,0.0139237795,-1.37268934
1.93,0.711186593,-1.35209504
1.9325,1.01954089,-1.00448366
1.935,1.46053031,-0.243491797
1.9375,1.22211168,0.670231759
1.94,0.607113382,0.0770478576
1.9425,-0.326839052,-0.0293129084
1.945,-1.06166215,-0.431458528
1.9475,-1.1975825,0.330088505
1.95,-1.0119233,1.09282061
1.9525,-0.559351934,2.22198109
1.955,-0.393436193,0.826933287
1.9575,-0.426341107,0.482252475
1.96,-0.694561574,-0.913597179
1.9625,-0.404087865,-1.19308454
1.965,0.331851878,-1.32136207
1.9675,1.08799893,-0.900164672
1.97,1.58454159,-0.228567518
1.9725,1.38268901,-0.0149207953
1.975,0.686669808,-0.414797881
1.9775,0.0434520318,-0.343290893
1.98,-0.265771024,-0.527677907
1.9825,-0.462951792,0.207225997
1.985,-0.510533688,0.871348776
1.9875,-0.320073628,2.10559469
1.99,-0.552394665,0.727549313
1.9925,-1.09199649,0.649671773
1.995,-1.24945396,-0.0831139364
1.9975,-0.83850853,-0.0365095646
2,-0.00255410326,-0.439719731
2.0025,0.945770146,-0.652467344
2.005,1.21998934,0.151363765
2.0075,1.12756686,-0.165767592
2.01,0.57006648,-1.12970439
2.0125,0.361785535,-1.35674131
2.015,0.298625006,-0.662215226
2.0175,0.457041677,0.244225819
2.02,0.491895487,1.06284514
2.0225,-0.0401933815,1.3005135
2.025,-1.04445255,1.64443205
2.0275,-1.41089671,0.330184071
2.03,-1.58036697,0.384409645
2.0325,-0.838030213,0.446035028
2.035,-0.0910239289,0.195978705
2.0375,0.407069686,0.275947584
2.04,0.506405114,0.318683531
2.0425,0.242994739,-0.614742651
2.045,0.227127659,-1.26367379
2.0475,0.72869112,-2.03771761
2.05,1.06972874,-1.30226129
2.0525,1.30541402,0.116809464
2.055,0.892609179,0.182011419
2.0575,0.0677366386,0.439767682
2.06,-0.675268756,0.0666141872
2.0625,-1.2400461,-0.0030435376
2.065,-1.09388063,0.722541164
2.0675,-0.735698768,1.18423689
2.07,-0.607970184,0.898173657
2.0725,-0.409682335,0.734434713
2.075,-0.455498379,0.585758762
2.0775,-0.480752294,-0.552278355
2.08,0.234410341,-1.38517902
2.0825,0.837808144,-1.74918896
2.085,1.43625524,-0.623491492
2.0875,1.31739059,-0.0841324861
2.09,0.900373465,-0.52322529
2.0925,0.111905151,-0.47444331
2.095,-0.309891252,-0.398328412
2.0975,-0.350069101,0.224708239
2.1,-0.144858881,0.563614165
2.1025,-0.285108716,1.18644915
2.105,-0.701801014,1.54479671
2.1075,-1.34547262,1.05122985
2.11,-1.47815145,0.0993564623
2.1125,-0.913460076,0.370039022
2.115,0.074342176,0.0620016206
2.1175,0.834058964,-0.0849139243
2.12,1.07471725,-0.474324937
2.1225,0.695845913,-1.08455609
2.125,0.384646013,-1.1969771
2.1275,0.272160511,-1.70072527
2.13,0.677943235,-0.560216228
2.1325,0.711216397,0.135692189
2.135,0.419382423,0.0872939625
2.1375,-0.312064307,1.20441849
2.14,-1.19734324,0.443058851
2.1425,-1.46603917,0.546695771
2.145,-0.98132806,0.0905149568
2.1475,-0.542583155,0.773636204
2.15,0.138816439,0.0565224471
2.1525,0.0172389269,0.544407884
2.155,-0.134129118,0.266360765
2.1575,0.0374995555,-1.03148093
2.16,0.471542542,-1.73913874
2.1625,1.39213575,-1.41063424
2.165,1.54541873,-0.19331844
2.1675,1.2212759,-0.0343523293
2.17,0.249203338,-0.367103901
2.1725,-0.524263317,-0.259884268
2.175,-0.874598599,0.408529295
2.1775,-0.643796178,0.530835995
2.18,-0.427272703,1.57188175
2.1825,-0.637217379,1.90362105
2.185,-1.05947211,1.26999746
2.1875,-1.11280788,0.373357911
2.19,-0.849816456,-0.299214853
2.1925,0.00260944645,-0.860723652
2.195,0.940593739,-0.946039408
2.1975,1.28157899,-0.548398069
2.2,1.18775997,0.125438346
2.2025,0.682753484,-1.21066025
2.205,0.270828966,-0.75087286
2.2075,0.545110684,-1.10569796
2.21,0.782502134,0.255609574
2.2125,0.54083069,0.640288492
2.215,-0.450449958,0.904935537
2.2175,-1.20559902,0.850538362
2.22,-1.54033371,0.59843397
2.2225,-1.29375723,0.290582626
2.225,-0.47174717,0.906605967
2.2275,0.138144272,1.11127699
2.23,-0.0309992111,0.789061644
2.2325,-0.0252387351,-0.793157559
2.235,0.036972731,-1.04646799
2.2375,0.544965593,-1.1191384
2.24,1.37430778,-0.646473341
2.2425,1.63348308,0.0613475209
2.245,0.930668409,0.397973448
2.2475,0.0929863953,-0.0860326059
2.25,-0.518622289,-0.269867247
2.2525,-0.58367731,0.0502516868
2.255,-0.396049367,0.861714807
2.2575,-0.209574562,1.55919091
2.26,-0.580660982,1.82431226
2.2625,-1.11489091,1.14046916
2.265,-1.07551216,0.423798938
2.2675,-0.594010917,-0.533675101
2.27,0.404782776,-0.453523202
2.2725,1.06126192,-0.192889674
2.275,1.19553424,-0.243501393
2.2775,0.704789133,-0.209902777
2.28,0.433375981,-0.859562529
2.2825,0.561721231,-1.02257468
2.285,0.718321234,-0.636011923
2.2875,0.800557528,0.913683017
2.29,0.126012718,1.01390004
2.2925,-0.699295828,1.63189254
2.295,-1.59440094,1.14539742
2.2975,-1.5106069,0.614485941
2.3,-0.806026201,0.605364696
2.3025,-0.338365354,0.561799805
2.305,0.0431755213,0.606516694
2.3075,-0.244393527,0.887271598
2.31,-0.185218368,-0.492385176
2.3125,0.384071262,-1.57883409
2.315,1.21797703,-1.24707527
2.3175,1.46956434,-0.557325029
2.32,1.05790235,-1.04931364
2.3225,0.480813131,-0.190832064
2.325,-0.168129343,-0.519584751
2.3275,-0.28779095,-0.0677849135
2.33,-0.254061531,0.64905595
2.3325,-0.350579561,1.03717571
2.335,-0.850348224,1.89547164
2.3375,-1.36241186,0.548447472
2.34,-1.33022772,0.807741424
2.3425,-0.756667266,0.156816604
2.345,0.312267486,-0.289933517
2.3475,0.700506146,-0.351947544
2.35,0.867921163,-1.08478177
2.3525,0.440353606,-0.615245495
2.355,0.525472419,-1.71650433
2.3575,0.868064179,-0.939263359
2.36,1.23021472,-0.646038045
2.3625,1.07547868,0.391469424
2.365,0.166459739,0.42715767
2.3675,-0.92171846,0.912556182
2.37,-1.33872681,0.880508802
2.3725,-0.97689879,0.570197147
2.375,-0.36360046,0.772981157
2.3775,-0.544973922,1.24707938
2.38,-0.779601027,0.993578638
2.3825,-0.992626005,-0.0307984064
2.385,-0.275699348,-0.80291791
2.3875,0.525272499,-1.51488573
2.39,1.31249028,-0.41356176
2.3925,1.20390178,-0.591256428
2.395,0.781249379,-0.57204799
2.3975,0.341907832,-1.11974735
2.4,0.375423415,-1.31777766
2.4025,0.447750894,-0.0191102734
2.405,0.317336503,0.510157268
2.4075,-0.409392435,1.31276041
2.41,-1.13865113,1.15955702
2.4125,-1.43995863,0.627332063
2.415,-1.16001369,0.391663051
2.4175,-0.306543618,-0.137627989
2.42,-0.047324454,-0.0741106274
2.4225,-0.146625763,0.128564985
2.425,-0.304602542,-0.38883103
2.4275,0.051439263,-1.89500839
2.43,0.93436422,-1.2357624
2.4325,1.52072025,-1.81789075
2.435,1.25760891,-0.306479771
2.4375,0.479475398,0.426495565
2.44,-0.122495449,-0.481329355
2.4425,-0.497808778,0.143143507
2.445,-0.0996279579,-0.675788226
2.4475,-0.197766565,0.618340166
2.45,-0.660590119,1.46404137
2.4525,-1.39007118,0.774598072
2.455,-1.59991135,0.547378449
2.4575,-0.813316894,0.0829998137
2.46,0.235945578,-0.224015818
2.4625,0.869808784,-0.237996387
2.465,0.545440998,-0.0238894116
2.4675,0.413050697,-0.548053868
2.47,0.818902355,-0.825840669
2.4725,1.23170792,-1.36788508
2.475,1.30429289,-0.443989542
2.4775,0.779764856,-0.248200594
2.48,-0.135440606,1.53518417
2.4825,-0.907325175,0.0611054333
2.485,-1.01163506,0.359101119
2.4875,-0.53405919,0.417775915
2.49,-0.436308068,0.685483139
2.4925,-0.70932418,1.66333212
2.495,-1.09338003,0.766468473
2.4975,-0.7742267,-0.105853573
""",
"""Time,Input,Output
0,-0.123937534,-1.09952597
0.0025,0.798859616,-0.668885142
0.005,1.25095536,-0.234071113
0.0075,1.0839912,0.839049181
0.01,0.323603166,0.985528186
0.0125,-0.399977271,0.748099713
0.015,-0.195935497,1.54520555
0.0175,-0.352849762,0.181825362
0.02,0.155565749,-0.6655322
0.0225,1.08386085,-1.2791389
0.025,1.32153616,-1.5672476
0.0275,1.44113221,-0.439369203
0.03,0.332757863,0.46948248
0.0325,-0.172607702,1.38312412
0.035,-0.769697688,1.11493968
0.0375,-0.774884594,0.620498541
0.04,-0.446854378,-0.440237733
0.0425,0.252485014,-0.235692729
0.045,0.68357238,-0.642936655
0.0475,0.812126961,-0.0392897687
0.05,0.0973562903,1.40013214
0.0525,-0.257202018,1.0040539
0.055,-1.28998256,1.37553907
0.0575,-1.53104406,-0.14981475
0.06,-1.16878194,0.219222557
0.0625,-0.385040202,-1.1862906
0.065,0.137919485,-1.51672718
0.0675,0.388697937,-0.37768095
0.07,0.413378721,0.447106738
0.0725,0.0398888977,0.750230495
0.075,-0.511496893,0.836559362
0.0775,-1.0499493,-0.022605383
0.08,-0.791819165,-0.8030055
0.0825,0.260818272,-1.49590578
0.085,0.885573028,-1.02633144
0.0875,1.66953398,-1.3680171
0.09,1.30238918,-0.715260941
0.0925,0.911447985,0.212481138
0.095,0.0805449522,1.00848689
0.0975,-0.261435536,0.768156039
0.1,-0.48027495,-0.119749601
0.1025,-0.428874377,-0.410205894
0.105,0.33921886,-1.46425238
0.1075,1.08764777,-0.741094674
0.11,1.4543341,0.284516294
0.1125,0.377109563,0.789501702
0.115,-0.0554958165,1.9968555
0.1175,-0.99388713,1.09932364
0.12,-1.18375495,0.469940907
0.1225,-0.9372642,-0.268674395
0.125,-0.219872539,-0.635640097
0.1275,0.197066703,-0.55074831
0.13,0.247271923,-0.0843880591
0.1325,0.204554983,0.444675336
0.135,-0.289086668,0.917987448
0.1375,-1.09678417,1.36038334
0.14,-1.61928977,0.993271687
0.1425,-1.1734009,-0.0290424302
0.145,-0.41281764,-0.563856913
0.1475,0.479474725,-1.47109747
0.15,1.286207,-1.48433302
0.1525,1.47418648,-0.451425222
0.155,0.784577042,0.427250576
0.1575,0.310208938,0.321403193
0.16,-0.405556371,-0.193814635
0.1625,-0.402719444,-0.460433241
0.165,-0.0224835755,-1.00735829
0.1675,0.776087797,-0.904651187
0.17,1.07478614,-0.987732583
0.1725,0.965731017,-0.463051514
0.175,1.02687063,1.04544792
0.1775,-0.164631107,1.02494959
0.18,-1.10833844,1.81005552
0.1825,-1.08893447,0.971759906
0.185,-1.20668614,0.715205588
0.1875,-0.340575326,-0.694518224
0.19,0.300222114,-1.21478677
0.1925,0.396620503,-0.201030516
0.195,0.215929283,0.913424136
0.1975,-0.311801222,1.08195467
0.2,-1.00883858,0.988080334
0.2025,-1.03010198,1.53305826
0.205,-0.573387792,-0.179947421
0.2075,-0.228804776,-0.710236869
0.21,0.455727552,-1.08486926
0.2125,1.50835741,-1.31274796
0.215,1.4362991,-0.336705441
0.2175,1.08658798,0.245777034
0.22,-0.317514959,0.858479441
0.2225,-0.138713412,0.144159156
0.225,-0.456115234,-0.392795611
0.2275,0.00875258101,-1.4851871
0.23,0.543775395,-1.25570656
0.2325,1.12791741,-0.413707446
0.235,1.05128435,-0.250969458
0.2375,0.539585172,0.87086726
0.24,-0.308712821,1.51623006
0.2425,-1.17012911,1.66869838
0.245,-1.31111776,1.44833359
0.2475,-1.01066335,0.0748696404
0.25,-0.505900837,0.37464777
0.2525,0.439886083,-0.527466054
0.255,0.123146834,-0.186640216
0.2575,0.193333426,0.540836515
0.26,-0.201953951,1.11907344
0.2625,-0.702720379,0.988852246
0.265,-0.963751567,0.322598631
0.2675,-0.603694111,-0.691741247
0.27,-0.0308240617,-1.55430958
0.2725,0.916871887,-1.59904848
0.275,1.45403834,-0.916423378
0.2775,1.36361931,-0.378842176
0.28,1.21332056,0.477404934
0.2825,0.0926900114,0.350219414
0.285,-0.401554016,0.249318003
0.2875,-0.99265529,-0.490483686
0.29,-0.465348764,-0.192768988
0.2925,0.355994992,-1.11290861
0.295,0.900764814,-1.17089712
0.2975,0.43811405,0.133417374
0.3,-0.0643578651,1.02489772
0.3025,-0.346830273,1.34841529
0.305,-1.35006371,1.40291152
0.3075,-1.72968997,1.27013198
0.31,-0.61008738,-0.198392616
0.3125,-0.266230633,-0.215274298
0.315,0.653407373,-1.05046473
0.3175,0.878117274,0.00696474678
0.32,1.10253164,0.278658935
0.3225,0.864263072,0.596019048
0.325,-0.453052633,0.485326696
0.3275,-0.303304342,0.179992949
0.33,-0.155260929,-0.079654189
0.3325,0.127185676,-1.19594762
0.335,0.950745411,-1.43143902
0.3375,0.98721596,-0.364377618
0.34,0.877913606,-0.0029861081
0.3425,0.168045296,0.812819037
0.345,-0.635383634,0.521795316
0.3475,-1.09501561,0.980033093
0.35,-1.54375922,0.0557083961
0.3525,-1.26881975,-0.89125702
0.355,-0.233736136,0.0336295822
0.3575,0.384507794,0.0228701374
0.36,0.705624908,0.32367704
0.3625,0.206885001,0.393895209
0.365,-0.182514833,1.2639004
0.3675,-1.15968615,0.544329051
0.37,-0.731108934,0.149950387
0.3725,-0.343248982,-1.28572411
0.375,0.721709257,-1.24590115
0.3775,1.31540965,-1.56866119
0.38,1.41972855,-1.59078918
0.3825,0.944156438,0.132479188
0.385,0.520216455,0.574800668
0.3875,-0.409021063,0.814292236
0.39,-0.653917172,-0.211610276
0.3925,-0.841334979,-0.214330235
0.395,-0.463523558,-0.662832523
0.3975,-0.100055146,-1.03731726
0.4,0.549076554,-1.24305777
0.4025,0.358357059,0.573498637
0.405,-0.260934906,1.40120692
0.4075,-0.907906517,0.959074689
0.41,-1.02465488,1.17763802
0.4125,-0.653598702,0.164830309
0.415,-0.222847169,-0.0207796251
0.4175,0.388091223,-0.931334865
0.42,1.35906479,-1.38145256
0.4225,1.40232657,-0.285306083
0.425,1.35037051,-0.198413572
0.4275,0.464747846,0.625347044
0.43,-0.566924726,0.0704366274
0.4325,-0.438515616,-0.37157466
0.435,-0.638331147,-0.724132508
0.4375,0.00785345404,-1.05086042
0.44,0.340199878,-0.825265366
0.4425,0.574425888,-0.104670707
0.445,0.170151353,0.235831734
0.4475,-0.4898585,0.990674791
0.45,-1.12212296,1.28868654
0.4525,-1.36012148,1.64518413
0.455,-1.02471425,0.409895886
0.4575,-0.290779885,-0.840297859
0.46,0.743261969,-0.325019797
0.4625,1.05139276,-0.885544394
0.465,1.28970013,-0.0339777382
0.4675,1.07651525,0.471747263
0.47,-0.192532668,0.516157227
0.4725,-0.719492932,-0.260703447
0.475,-0.399002948,-0.483066065
0.4775,-0.196305136,-1.02666361
0.48,0.148467231,-1.93682692
0.4825,0.741108364,-1.29562519
0.485,0.613244413,-0.332616867
0.4875,0.389632205,0.87110521
0.49,-0.755479702,0.330577186
0.4925,-1.24760352,2.0368473
0.495,-1.41199715,0.855048699
0.4975,-0.879541757,-0.362242225
0.5,-0.111757047,-0.447191548
0.5025,0.848969191,0.284906129
0.505,1.34011494,0.110265381
0.5075,1.42469525,-0.246645932
0.51,0.996722545,0.593437052
0.5125,-0.424364173,0.450284868
0.515,-0.304390403,0.757431835
0.5175,-0.5204122,-0.530157786
0.52,-0.200633739,-0.599315806
0.5225,0.26287952,-1.20535222
0.525,0.378472562,-1.12691427
0.5275,0.168939517,-0.196611241
0.53,-0.21783547,0.316890323
0.5325,-1.09265062,1.66293118
0.535,-1.31265452,1.65104351
0.5375,-1.50562532,0.723313814
0.54,-0.648286097,-0.159952213
0.5425,0.495110838,-0.664534372
0.545,1.36047155,-0.246291647
0.5475,1.76111249,-0.469248084
0.55,1.19029957,-0.117396407
0.5525,0.613779956,0.0158355442
0.555,0.0543442287,-0.00296501818
0.5575,-0.790907719,-0.565583658
0.56,-0.588140897,-1.82399622
0.5625,-0.0612615308,-1.14353476
0.565,0.639802609,-1.13450697
0.5675,0.783885746,-1.04898047
0.57,0.187184022,0.591037448
0.5725,-0.212900756,1.46392302
0.575,-1.25893692,1.86207618
0.5775,-1.27005785,1.32455056
0.58,-0.680417572,0.54401149
0.5825,0.316099341,0.504111696
0.585,0.921881135,-0.794992712
0.5875,1.58921034,-0.341207912
0.59,1.64706517,-0.410579114
0.5925,0.745070264,0.557246263
0.595,0.0458915382,0.73380779
0.5975,-0.711833184,0.0842577385
0.6,-1.1048211,-0.531082718
0.6025,-0.816841985,-0.463336902
0.605,-0.114373834,-1.42229266
0.6075,0.372776029,-0.932326114
0.61,0.649061659,0.032898498
0.6125,0.369525622,1.11465435
0.615,-0.435165703,1.66941605
0.6175,-0.734397411,0.990395383
0.62,-0.652834295,0.967983936
0.6225,-0.111863691,0.282739286
0.625,0.625109593,-1.19637939
0.6275,1.44363688,-0.942196351
0.63,1.65508817,-0.835847021
0.6325,1.02224727,0.259703805
0.635,0.0444823691,0.466281434
0.6375,-0.704657486,0.701425631
0.64,-1.13437247,0.204836534
0.6425,-1.19539968,-0.11141961
0.645,-0.849399694,-0.700827369
0.6475,0.106802593,-0.659611607
0.65,0.419198945,0.402515052
0.6525,0.6913129,0.838394215
0.655,0.167823521,1.58726728
0.6575,0.0929309641,1.25334219
0.66,-0.523142805,1.46697811
0.6625,-0.214280297,-0.248774013
0.665,-0.0976125826,-1.02512883
0.6675,0.481803755,-0.879567927
0.67,1.17162151,-1.00045578
0.6725,0.996516847,-1.06548289
0.675,0.315566007,-0.436552969
0.6775,-0.415153834,0.713798011
0.68,-1.10999937,1.07388175
0.6825,-1.40784225,0.825869251
0.685,-1.10377879,0.131301824
0.6875,-0.405974518,-0.457116979
0.69,1.00063395,0.363049738
0.6925,1.26267216,0.624122136
0.695,1.19849156,0.408024879
0.6975,0.706692265,0.979035607
0.7,0.0520631263,0.810081266
0.7025,-0.682926433,0.323590844
0.705,-0.435491753,-0.366789116
0.7075,-0.280235264,-1.07086825
0.71,0.24520652,-1.42257529
0.7125,0.618958824,-1.22786821
0.715,0.518906638,-0.802749687
0.7175,-0.158061918,0.760422329
0.72,-0.904689348,1.3440295
0.7225,-1.06102616,0.759348311
0.725,-0.90148885,0.950604243
0.7275,-0.234870844,0.648084946
0.73,0.692876788,-0.611689868
0.7325,1.7118437,-0.385666827
0.735,1.50526512,-0.352657468
0.7375,1.06210844,-0.406150949
0.74,-0.152795869,0.416939388
0.7425,-0.79731891,0.548074884
0.745,-1.22481093,-0.161400257
0.7475,-1.11758392,-1.55466224
0.75,-0.225742214,-0.84839069
0.7525,0.498830585,-1.12501595
0.755,0.882224878,0.0630567049
0.7575,0.432139495,0.867207773
0.76,0.304177579,1.4350527
0.7625,-0.504143469,1.78094076
0.765,-0.453364944,1.52302695
0.7675,-0.320654332,-0.342499792
0.77,0.342463196,-0.295049969
0.7725,0.614498716,-1.24142049
0.775,0.953415593,-1.30016086
0.7775,0.519982864,-0.250199696
0.78,0.0710201922,-0.063924005
0.7825,-1.07269331,0.786549864
0.785,-1.26363969,0.31437899
0.7875,-1.41733869,0.10498601
0.79,-0.637954978,-0.615041147
0.7925,0.436158197,-0.465271308
0.795,1.25049882,-0.22286466
0.7975,1.53640638,0.352919059
0.8,1.15755366,0.837177182
0.8025,0.360181411,0.782528167
0.805,-0.749062308,0.660712965
0.8075,-0.917242256,-0.228688695
0.81,-0.537946341,-1.42466453
0.8125,-0.587989955,-0.814590568
0.815,-0.0437607982,-2.14427423
0.8175,0.530876133,0.00964895431
0.82,0.650398552,0.354136624
0.8225,-0.109491317,1.85000778
0.825,-0.356753024,1.67853915
0.8275,-0.362086471,1.27149982
0.83,-0.24646072,-0.31264824
0.8325,0.642126726,-0.577219311
0.835,0.745539905,-0.596082852
0.8375,1.13528737,-0.614282245
0.84,0.798802099,-0.0620233373
0.8425,-0.178443921,-0.0414589472
0.845,-1.39419218,0.643409911
0.8475,-1.11191814,0.716862685
0.85,-1.27286551,0.2930122
0.8525,-0.398116035,-0.473895707
0.855,0.550129765,-0.148298554
0.8575,1.48963356,-0.632492726
0.86,1.62261028,0.360228774
0.8625,1.12959133,-0.063553885
0.865,0.055923063,0.847209396
0.8675,-0.348313774,0.370239551
0.87,-0.721998911,-0.227827691
0.8725,-0.941827446,-1.47245974
0.875,-0.629687564,-0.550344142
0.8775,0.376864324,-1.42782211
0.88,0.430859822,0.331954315
0.8825,0.269248348,0.83432056
0.885,0.378840202,1.26852639
0.8875,0.0897925217,1.46297954
0.89,-0.269080929,1.6027979
0.8925,-0.310030014,-0.330880672
0.895,0.406287241,-0.713863371
0.8975,0.877739782,-0.525519626
0.9,0.642966923,-1.21516151
0.9025,0.434264932,-0.881628727
0.905,0.130038206,-0.0998139547
0.9075,-0.699780992,0.790520183
0.91,-1.12665607,-0.0021992587
0.9125,-1.23129541,-0.0254623771
0.915,-0.433385768,0.223607983
0.9175,0.624135542,-0.432243497
0.92,1.36541285,-0.52625305
0.9225,1.24651117,0.990703952
0.925,1.07244069,1.44902162
0.9275,0.259166262,0.0658375777
0.93,-0.84590897,0.247673621
0.9325,-1.17290648,0.0832257111
0.935,-1.16272184,-1.69836277
0.9375,-0.664713901,-0.868720759
0.94,0.56489895,-1.04896554
0.9425,1.1144579,-1.15412184
0.945,0.631178956,0.922680747
0.9475,0.351363895,1.7426002
0.95,0.14867444,1.03241616
0.9525,-0.763134043,1.7521207
0.955,-0.314152081,0.188212774
0.9575,-0.290563787,-0.854430239
0.96,0.212640667,-0.939512965
0.9625,0.632792112,-1.30455578
0.965,0.395415108,-0.951249017
0.9675,-0.204085509,0.659601781
0.97,-0.12393901,1.8430203
0.9725,-0.99592014,0.315507264
0.975,-0.561640494,0.811721671
0.9775,0.058352764,0.231811
0.98,0.864569796,-0.894253401
0.9825,1.49481862,-0.7189459
0.985,1.15577356,-0.207964868
0.9875,0.504142257,0.140687474
0.99,-0.586900713,0.342400715
0.9925,-1.19841452,0.216798439
0.995,-1.29270976,-0.372539689
0.9975,-1.04130856,-0.0530270322
1,0.0634647346,-0.80761382
1.0025,1.01740018,-0.494133902
1.005,1.40027889,0.409868379
1.0075,1.38406661,0.794075738
1.01,0.682402033,1.79986997
1.0125,-0.574519846,0.999344796
1.015,-1.27066711,0.609900827
1.0175,-1.41772031,-0.134982263
1.02,-0.561686156,-1.6364271
1.0225,-0.0397730881,-1.45791163
1.025,0.760821383,-0.797028874
1.0275,1.13403723,0.154724353
1.03,0.632553611,0.86059816
1.0325,-0.0616319819,1.05384263
1.035,-0.359756508,1.02976368
1.0375,-0.270155987,0.944181162
1.04,-0.121857555,-0.647362651
1.0425,0.144650817,-1.11764865
1.045,0.299222683,-1.37256453
1.0475,0.488053408,-0.917477579
1.05,-0.0735045439,-0.126863915
1.0525,-0.101518596,0.190740121
1.055,-0.621188364,1.32969832
1.0575,-0.586856125,1.06184815
1.06,-0.406746177,0.122284496
1.0625,0.397790466,-0.917537193
1.065,1.36206467,-0.399597658
1.0675,1.45563618,-0.348680196
1.07,0.705183053,0.107811902
1.0725,-0.340120557,0.487864453
1.075,-1.17272979,0.290104151
1.0775,-1.30021954,-0.189384583
1.08,-1.1350622,-0.102608829
1.0825,0.0829511326,-0.415583785
1.085,0.92435233,-0.3584338
1.0875,1.25106965,-0.274977945
1.09,1.26872934,0.744307608
1.0925,0.73073325,1.78265679
1.095,-0.681383587,1.31831935
1.0975,-1.1429981,0.978298996
1.1,-1.49548643,-0.474806732
1.1025,-0.88834669,-1.0324354
1.105,-0.158787498,-1.5885259
1.1075,0.857264331,-1.28129116
1.11,1.11891305,-0.585234966
1.1125,0.897106016,0.736602362
1.115,0.26960497,0.769854327
1.1175,-0.56299703,1.39052006
1.12,-0.924544051,0.616007145
1.1225,-0.84572987,-0.662822305
1.125,-0.618983206,-0.970362497
1.1275,0.361655969,-1.12587208
1.13,0.751814407,-1.04574274
1.1325,0.967610482,0.00878354315
1.135,0.295498858,0.3086244
1.1375,-0.127361728,1.23973771
1.14,-0.448602975,0.722702323
1.1425,-0.589657563,0.677297611
1.145,-0.0226395911,0.0202394047
1.1475,-0.117609253,-0.716943952
1.15,0.314065867,-1.01858924
1.1525,0.21228544,-0.896772161
1.155,-0.189976217,0.151782751
1.1575,-0.508413747,0.76738937
1.16,-0.723973921,1.41303816
1.1625,-0.22780992,0.10629033
1.165,0.0771506517,0.301308749
1.1675,0.502697723,-0.656695016
1.17,0.816775647,-0.697218191
1.1725,0.79645625,0.0768316996
1.175,-0.0502723692,-0.661037863
1.1775,-0.907496797,0.358162078
1.18,-1.01340144,0.110606783
1.1825,-1.26156521,-0.168588371
1.185,-0.185442758,-0.349240172
1.1875,0.397625201,-0.851172169
1.19,1.19119269,-0.428831362
1.1925,1.15381019,0.398745215
1.195,0.71569828,0.439725272
1.1975,0.0632193483,0.702096788
1.2,-1.26213932,0.953423891
1.2025,-1.31696849,0.104756193
1.205,-1.38025397,-1.80749435
1.2075,-0.240690091,-0.963919865
1.21,1.08557533,-1.41606068
1.2125,1.4592066,0.291150632
1.215,1.67554017,0.0662089479
1.2175,0.992422237,1.06090267
1.22,-0.533144208,1.24982725
1.2225,-0.865533498,0.982585771
1.225,-1.7943941,0.212143024
1.2275,-1.03828617,-1.02183444
1.23,-0.0830025899,-1.38990253
1.2325,0.754868373,-1.11926685
1.235,1.66791141,-0.270129131
1.2375,1.23470133,0.808004698
1.24,0.420986557,1.4979932
1.2425,-0.632139081,2.14728874
1.245,-0.986079001,0.610546347
1.2475,-1.00424167,-0.482419949
1.25,-0.585980535,-0.887995074
1.2525,0.262257692,-1.5655084
1.255,0.660187848,-0.98881287
1.2575,0.838777506,-0.761886276
1.26,0.454423119,0.772418789
1.2625,-0.106491743,1.61855043
1.265,-0.759334461,1.29060302
1.2675,-0.970322747,0.547646115
1.27,-0.373313257,-0.842214153
1.2725,-0.141986476,-0.656675742
1.275,0.562240664,-1.06638684
1.2775,0.866845134,-0.454618473
1.28,0.520002091,0.40028498
1.2825,-0.0564201544,0.518546341
1.285,-0.270152007,1.06020839
1.2875,-0.525848897,0.108296269
1.29,-0.391502489,-0.376954988
1.2925,0.0992557366,-1.11106135
1.295,0.570130253,-0.801431214
1.2975,0.134315623,-0.303229023
1.3,0.404879205,0.177392597
1.3025,-0.139230264,1.2013493
1.305,-0.653056349,0.783007059
1.3075,-0.478467997,0.292239309
1.31,-0.0431058357,-0.358855505
1.3125,0.30465879,-0.131469796
1.315,0.696691518,-0.410819236
1.3175,0.600570863,-0.411318042
1.32,0.305929832,-0.187817038
1.3225,-0.317841869,1.04149715
1.325,-0.776124434,0.0287111167
1.3275,-1.01746403,0.553212007
1.33,-0.219507366,-0.2296428
1.3325,0.318671197,-0.475075829
1.335,0.794499871,-0.171919045
1.3375,0.918612466,0.0903938841
1.34,0.644083912,0.839209036
1.3425,-0.271099617,0.954504807
1.345,-0.799295728,-0.258838413
1.3475,-1.01929051,0.700186646
1.35,-0.204505863,0.140423644
1.3525,-0.136924091,-0.846311371
1.355,0.580093152,-1.31205853
1.3575,1.27358889,0.010514249
1.36,1.18589356,0.5650338
1.3625,0.566789085,0.782804114
1.365,-0.456075402,0.999652113
1.3675,-1.10006902,0.578640671
1.37,-1.27323547,0.0269622669
1.3725,-0.554387585,-0.588475763
1.375,0.455119851,-1.00168463
1.3775,1.17265513,-0.836297199
1.38,1.21225236,-0.452238378
1.3825,0.577251195,0.203797461
1.385,-0.265845441,1.90973655
1.3875,-1.03404022,1.08847196
1.39,-1.06704218,0.425113504
1.3925,-0.872102241,-0.633416482
1.395,-0.101227002,-1.47194719
1.3975,0.776266905,-1.5784082
1.4,1.62953281,-1.46815735
1.4025,0.823870386,0.714791064
1.405,0.12112332,0.81654205
1.4075,-0.791646144,1.97717646
1.41,-1.15640032,0.977066381
1.4125,-1.4317267,0.51067477
1.415,-0.558985614,-1.27423872
1.4175,0.414330909,-1.36920532
1.42,1.30627087,-0.915454727
1.4225,1.12707219,-0.144864417
1.425,0.497291635,0.956601723
1.4275,-0.535674376,2.1809912
1.43,-1.41400735,0.649138447
1.4325,-1.40657417,0.556632534
1.435,-1.09596814,-1.11155334
1.4375,0.197125787,-1.19701132
1.44,1.01507564,-1.44959417
1.4425,1.38073673,-0.89581375
1.445,1.1573634,0.561823588
1.4475,0.11299688,1.45394924
1.45,-0.916889973,1.2140392
1.4525,-1.52173339,0.454117026
1.455,-1.62063099,-0.569172321
1.4575,-0.226190222,-0.764429041
1.46,0.86196698,-0.932767158
1.4625,1.52322621,-0.801638215
1.465,1.27409687,0.172443671
1.4675,0.431311492,0.812130225
1.47,-0.499633529,1.26000933
1.4725,-1.47425289,1.20461762
1.475,-1.52862969,0.653821532
1.4775,-0.515589142,-1.01985808
1.48,0.215674337,-1.21029153
1.4825,1.15873743,-1.30414974
1.485,1.20048822,-0.694977794
1.4875,0.920096575,0.748867486
1.49,-0.412120284,1.24780444
1.4925,-1.55277844,1.41986333
1.495,-1.66312606,0.593192165
1.4975,-0.91433217,-1.44716097
1.5,-0.249722118,-1.35855847
1.5025,0.712805688,-1.89735264
1.505,1.49042377,-0.691605846
1.5075,1.16051872,0.0405224585
1.51,0.0832901376,1.05040178
1.5125,-0.977558738,1.70411003
1.515,-1.22627158,0.892401433
1.5175,-1.33395524,-0.370911004
1.52,-0.34600712,-2.47613377
1.5225,0.925026195,-2.26361177
1.525,1.43710355,-0.965640605
1.5275,1.31506564,-0.215133058
1.53,0.538035575,0.827128072
1.5325,-0.830021963,1.17988737
1.535,-1.52926015,1.38773736
1.5375,-1.55468929,0.104632814
1.54,-0.66337646,-1.4914503
1.5425,0.479406679,-1.04440653
1.545,1.46516893,-1.78522111
1.5475,1.1061412,0.153400617
1.55,0.867310029,0.70394738
1.5525,-0.394045196,0.899984558
1.555,-1.4992149,1.07656971
1.5575,-1.62575115,0.503932124
1.56,-1.01349924,-1.55236251
1.5625,0.0711317216,-1.48252697
1.565,1.2554471,-1.56287557
1.5675,1.60274009,-0.826023247
1.57,1.31309451,0.565464288
1.5725,-0.399355414,1.35155027
1.575,-1.10877642,1.45563012
1.5775,-1.83606906,0.639035622
1.58,-0.986793485,0.341170198
1.5825,-0.0504087918,-1.37728216
1.585,0.904509731,-1.71506969
1.5875,1.52707293,-1.43045702
1.59,1.10174265,0.439509124
1.5925,0.289275171,1.28546669
1.595,-0.939537142,1.18754297
1.5975,-1.42476968,1.26695839
1.6,-1.19671537,-0.806495925
1.6025,-0.34778066,-1.08572741
1.605,0.905503346,-2.46719829
1.6075,1.27695668,-1.18201299
1.61,1.28552783,-0.418042736
1.6125,0.679839713,1.84427216
1.615,-0.580997574,1.35892244
1.6175,-1.37301597,1.18630003
1.62,-1.20551708,0.341673578
1.6225,-0.721063746,-0.786282045
1.625,0.302196049,-1.39728285
1.6275,1.37681879,-0.959695444
1.63,1.07340699,-0.313580057
1.6325,0.503779395,0.882812014
1.635,-0.4581629,1.30232643
1.6375,-0.64553992,1.03508121
1.64,-0.948444394,1.06623525
1.6425,-0.771179006,-0.847503341
1.645,0.403280465,-1.6035962
1.6475,1.02418546,-1.22228342
1.65,1.19258681,-0.836438687
1.6525,0.628453125,0.699998314
1.655,-0.185495865,1.87206265
1.6575,-1.07516006,1.44128313
1.66,-0.717724316,0.0842881397
1.6625,-0.518719658,-0.429740442
1.665,-0.279098986,-0.421558898
1.6675,0.533150562,-0.647675053
1.67,0.635187999,-0.844655332
1.6725,0.528921544,0.225974237
1.675,0.248934982,1.23800028
1.6775,-0.64426317,1.20696773
1.68,-0.806899823,0.805668506
1.6825,-0.752973478,-0.0986939513
1.685,-0.288042591,-0.89186926
1.6875,0.251896157,-0.803431641
1.69,0.574490218,-0.656115109
1.6925,0.280631149,-0.163963608
1.695,0.0941441301,0.326389379
1.6975,0.0416505093,0.46630869
1.7,-0.201336213,0.622831529
1.7025,-0.689851003,0.55598174
1.705,-0.376966222,-0.654763115
1.7075,-0.00534743488,-1.20538056
1.71,0.000768708169,-0.931013757
1.7125,0.336572146,0.0570317742
1.715,0.425929199,0.311151875
1.7175,0.208957169,0.588873517
1.72,-0.264831195,0.50935555
1.7225,-0.62331068,0.163676552
1.725,-0.838074401,0.129610963
1.7275,-0.500962125,-0.318464339
1.73,-0.289288841,-0.729357589
1.7325,-0.0171702686,-0.1634009
1.735,0.623834333,0.428397225
1.7375,0.992856096,-0.116386832
1.74,0.634574039,0.852627992
1.7425,-0.137584964,0.421604051
1.745,-0.94418545,0.0473401942
1.7475,-1.28240041,0.0827353388
1.75,-0.438402073,-0.940616209
1.7525,0.467903165,-0.413128613
1.755,1.18022367,-0.824041583
1.7575,1.03516032,-0.61777685
1.76,0.20085342,-0.188613231
1.7625,-0.434580825,-0.0290671842
1.765,-1.27541628,0.955403321
1.7675,-1.19378833,0.705456989
1.77,-0.713874373,-0.59268478
1.7725,0.381719803,-0.56543086
1.775,1.44790435,-1.75015617
1.7775,1.3247519,-0.800720564
1.78,0.850007005,0.272598106
1.7825,-0.343184869,1.1338548
1.785,-1.41905488,1.16138334
1.7875,-1.30477567,-0.121406811
1.79,-0.690210166,-0.637716421
1.7925,0.502493105,-1.04864063
1.795,1.49347408,-1.40987045
1.7975,1.27679568,-0.600090757
1.8,0.588847312,0.337014872
1.8025,-0.619985436,1.13253472
1.805,-1.2997383,1.51356563
1.8075,-1.36963655,0.903139938
1.81,-0.239053536,-0.305249109
1.8125,0.695342063,-1.4172069
1.815,1.28524051,-1.65601647
1.8175,1.26475501,-1.19707926
1.82,0.278514039,0.472456545
1.8225,-0.693757761,1.85505046
1.825,-0.872701508,1.08328295
1.8275,-1.04723453,0.623057517
1.83,-0.311400038,-0.752755446
1.8325,0.13685027,-1.07497201
1.835,0.599721407,-1.65077985
1.8375,0.788073308,0.213056269
1.84,0.608482568,0.88690306
1.8425,-0.190562817,1.48305472
1.845,-0.320902032,1.17150955
1.8475,-0.0287842751,0.338091103
1.85,-0.545682547,-0.592303515
1.8525,-0.121021324,-0.739261716
1.855,0.036595868,-1.04527072
1.8575,0.62969769,-0.750281654
1.86,0.574313722,0.57556278
1.8625,0.776046547,0.438272455
1.865,0.0959148334,0.105443172
1.8675,-0.506724701,0.307939278
1.87,-0.444327489,-0.182237916
1.8725,-0.932557956,-0.392419731
1.875,-0.414957698,-0.52808377
1.8775,0.223015279,-0.411105693
1.88,0.933028259,-0.182754536
1.8825,1.40780073,0.0769377135
1.885,1.05531237,0.545794047
1.8875,0.08193753,-0.151117899
1.89,-0.92780061,1.05462205
1.8925,-1.02435553,0.566315654
1.895,-0.958563987,-0.697324753
1.8975,0.218643432,-0.886280052
1.9,1.38039399,-1.51645312
1.9025,1.24573251,-0.104564003
1.905,0.81317496,0.25390783
1.9075,-0.241780842,0.89221843
1.91,-1.36434685,1.65910775
1.9125,-1.31189934,1.09887962
1.915,-0.91098312,0.0966759747
1.9175,0.656173544,-0.794170079
1.92,1.3388911,-0.871788748
1.9225,1.28856148,-0.807828596
1.925,0.212058367,0.749557226
1.9275,-0.390789023,1.8525173
1.93,-1.20483199,1.26254776
1.9325,-1.0394367,0.675762699
1.935,-0.395247229,-0.556224512
1.9375,0.490883609,-1.23441227
1.94,1.04838015,-1.53330741
1.9425,0.665293235,-0.809963035
1.945,0.47748837,0.328453588
1.9475,0.0154540181,1.35094564
1.95,-0.22361579,1.27279606
1.9525,-0.703880649,0.261047718
1.955,-0.161834665,-0.309901454
1.9575,0.124006378,-1.00425081
1.96,0.270186776,-0.962518559
1.9625,0.309802264,-0.478911684
1.965,0.580206264,0.466730498
1.9675,0.672304991,1.47765443
1.97,0.0227173949,0.368395705
1.9725,-0.395044984,0.175226435
1.975,-1.05059985,0.655787185
1.9775,-0.970985836,-0.239978478
1.98,-0.232970642,-0.198693864
1.9825,0.719257446,0.302275443
1.985,1.07145354,0.101445857
1.9875,1.24736361,0.781899361
1.99,-0.152578354,0.581990175
1.9925,-1.21079014,0.2674811
1.995,-1.3955132,0.00515098292
1.9975,-1.29203463,-0.209165238
2,0.0682040094,-0.618736831
2.0025,1.29439609,-1.18074322
2.005,1.58940702,-0.937174675
2.0075,0.90696949,0.0739802647
2.01,0.00189873339,0.743721082
2.0125,-1.00944905,0.810928364
2.015,-1.21091323,1.72051293
2.0175,-0.828312266,-0.213906633
2.02,0.139425875,-0.959031924
2.0225,1.00049398,-1.16160736
2.025,1.02189205,-1.96314694
2.0275,0.483649516,-0.0920262938
2.03,-0.145011489,1.29357519
2.0325,-0.659323428,1.95561182
2.035,-0.510973176,1.39298056
2.0375,-0.559474638,0.675009657
2.04,-0.201617848,-0.40211622
2.0425,0.037261398,-0.91546406
2.045,0.375676282,-0.611959533
2.0475,0.610677174,-0.061458192
2.05,0.592135998,0.632107187
2.0525,0.0842211849,0.514827208
2.055,-0.141924618,0.58792646
2.0575,-1.24777714,-0.382871457
2.06,-1.29606756,-0.873252464
2.0625,-0.673281037,-0.650270379
2.065,0.605575833,-0.652998827
2.0675,1.33999642,-0.265784091
2.07,1.37671372,0.0993583743
2.0725,0.131725048,0.695737507
2.075,-0.697410709,0.678030342
2.0775,-1.46336845,-0.031302511
2.08,-1.15466193,0.598909239
2.0825,-0.277769702,0.104728493
2.085,0.965810241,-1.45431681
2.0875,1.36927975,-1.36022268
2.09,1.07144732,-0.426865252
2.0925,-0.0754932395,0.753079844
2.095,-1.21471839,1.59928365
2.0975,-1.16072112,1.6044726
2.1,-0.420164704,-0.309433889
2.1025,0.178427552,-0.396677275
2.105,0.628078477,-1.19894097
2.1075,0.623421835,-1.10327454
2.11,-0.0775475508,-0.104016795
2.1125,0.198855008,1.04082644
2.115,0.152777749,1.6131463
2.1175,0.0575375851,0.904693737
2.12,-0.0951931319,0.0791902962
2.1225,-0.595531294,-1.65852662
2.125,-0.798920889,-1.36206104
2.1275,0.0579776499,-0.501438183
2.13,0.923773594,0.10614223
2.1325,1.01727418,0.613920922
2.135,0.66837506,0.564807232
2.1375,-0.47068887,-0.419009597
2.14,-1.31458613,0.0818410254
2.1425,-1.49428556,0.246435246
2.145,-0.484677798,0.0202850557
2.1475,0.74326154,-0.154220632
2.15,1.52972898,-0.0701698806
2.1525,1.11217307,-0.367365206
2.155,0.491919557,0.0193145008
2.1575,-0.805142141,0.678487342
2.16,-1.2586778,1.02915583
2.1625,-0.994487661,1.30576026
2.165,-0.0962557066,-0.684615697
2.1675,0.716136337,-1.12446041
2.17,0.524484425,-1.41337745
2.1725,0.385521486,-0.362633725
2.175,0.0368092988,1.09356648
2.1775,0.19148774,1.54640597
2.18,0.0904770595,0.713347889
2.1825,-0.742942103,1.23625376
2.185,-0.505175843,-0.820012704
2.1875,-0.433847664,-1.54434358
2.19,0.0941442524,-0.555975654
2.1925,0.50075313,0.344169979
2.195,1.20400218,0.697023688
2.1975,0.737609163,0.369472925
2.2,-0.42782901,0.262839345
2.2025,-1.11674164,-0.545676717
2.205,-1.27493243,-0.0430437994
2.2075,-0.203174283,-0.246555766
2.21,1.11077877,-1.0396579
2.2125,1.34765525,-0.521941941
2.215,0.949757586,0.00232415191
2.2175,-0.266391246,0.0238653294
2.22,-0.788612273,0.393303166
2.2225,-1.28570026,1.19931864
2.225,-0.514622808,0.638370463
2.2275,0.0601602952,0.0026128827
2.23,0.31356592,-1.0620917
2.2325,0.395833217,-0.847305334
2.235,0.200760562,0.355083559
2.2375,0.332327821,1.02866117
2.24,0.188985119,1.52485819
2.2425,-0.40320094,1.28510196
2.245,-0.750774448,0.420088991
2.2475,-1.09753714,-1.12351032
2.25,-0.326590959,-1.04054914
2.2525,0.11504014,-0.138565363
2.255,1.29935839,0.40665601
2.2575,1.34890981,0.080875019
2.26,0.528229924,0.363111394
2.2625,-0.955338963,0.405271608
2.265,-1.59473955,0.223331076
2.2675,-1.28142027,-0.0491814923
2.27,0.0131336378,-0.0916870109
2.2725,0.675740308,-1.15354724
2.275,1.43152788,-0.890853007
2.2775,0.717363117,-0.0218832453
2.28,-0.33045297,0.312965362
2.2825,-0.419113728,0.662373572
2.285,-0.85656879,1.60667082
2.2875,-0.407714703,0.644478649
2.29,-0.234055466,-1.06971226
2.2925,-0.0273268348,-1.59886479
2.295,0.371473531,-1.49999158
2.2975,0.709786081,0.0904800125
2.3,0.684419038,0.0209764645
2.3025,0.426077084,1.38931484
2.305,-0.777024003,0.458260234
2.3075,-0.977154672,-0.366735901
2.31,-1.52567743,-0.148356973
2.3125,-0.348994111,-1.00891788
2.315,0.938531363,-0.302870268
2.3175,1.46144614,-0.700999155
2.32,0.769628609,-0.143943593
2.3225,-0.314795345,0.595515528
2.325,-1.17319762,0.505920532
2.3275,-1.15136159,0.726249794
2.33,-0.296170396,0.117164072
2.3325,0.28129243,-0.337688299
2.335,0.590556558,-0.610287305
2.3375,0.381586812,-1.36084651
2.34,0.430051737,-0.800871196
2.3425,0.304373731,0.697672341
2.345,0.0852938607,1.46672067
2.3475,-0.59212641,0.464649637
2.35,-0.658334796,-0.480468135
2.3525,-0.890236737,-1.11009039
2.355,-0.0460569079,-1.76638581
2.3575,0.641807498,-0.232583355
2.36,1.42888163,0.250823186
2.3625,1.27153342,0.581367391
2.365,0.00162614438,0.365457172
2.3675,-1.37970607,0.54796662
2.37,-0.879388194,0.220634901
2.3725,-0.447719236,0.216114661
2.375,0.653253195,-0.726401228
2.3775,1.17773899,-0.378984652
2.38,0.785157277,-0.411043458
2.3825,0.464159401,0.499937759
2.385,-0.292538326,0.429335856
2.3875,-0.177868241,1.4289424
2.39,-0.331771568,0.980982031
2.3925,-0.569893254,0.109942192
2.395,-0.704281936,-1.2051514
2.3975,-0.0500556717,-0.65158621
2.4,0.809892821,-0.291385164
2.4025,1.519959,0.860117017
2.405,0.80127302,1.16715539
2.4075,-0.00505447514,0.962833851
2.41,-1.35854094,0.626397899
2.4125,-1.48787472,0.192054835
2.415,-0.612716179,-0.853269355
2.4175,0.421400785,-0.684170846
2.42,1.28619101,-0.570051518
2.4225,0.798025777,-0.807755751
2.425,0.288349481,0.310983696
2.4275,-0.562269343,0.974498848
2.43,-0.799827244,1.49517433
2.4325,-0.415388534,1.09565385
2.435,-0.341937302,0.476381632
2.4375,-0.219905443,-1.86128352
2.44,-0.0152800669,-1.37931308
2.4425,0.776976592,-0.257836574
2.445,1.15900913,-0.108185116
2.4475,0.575925547,1.42767424
2.45,-0.447693658,0.952692892
2.4525,-1.31067557,0.758186029
2.455,-1.35601577,-0.656868106
2.4575,-0.469264466,-0.61592396
2.46,0.798642151,-0.450644102
2.4625,1.31509628,0.131102132
2.465,0.810714732,-0.802092026
2.4675,-0.0271188622,0.602335633
2.47,-0.774119746,0.521345644
2.4725,-1.009245,1.5081869
2.475,-0.431016585,0.471500393
2.4775,-0.22265395,-0.19915991
2.48,0.221744477,-0.680433396
2.4825,0.315851381,-1.87672856
2.485,0.667848152,-0.692721288
2.4875,1.51062186,0.514303807
2.49,0.583674174,1.4430678
2.4925,-0.800739962,0.959621226
2.495,-1.47442825,-0.28411273
2.4975,-0.907928135,-0.987904512
""",
"""Time,Input,Output
0,0.576732216,1.43258483
0.0025,1.00153124,-0.282833085
0.005,1.32860186,-1.44020139
0.0075,-0.0912170391,-0.581372402
0.01,-0.504489866,1.60692585
0.0125,0.262937183,0.93626237
0.015,0.965147525,0.653368091
0.0175,1.32431779,-1.67693852
0.02,0.270967626,-1.24258863
0.0225,-0.0582621321,1.12676506
0.025,-0.288973251,1.41904594
0.0275,1.37464368,0.52662958
0.03,1.24814051,-1.01978737
0.0325,0.117438086,-1.54039711
0.035,-0.866559918,0.270146818
0.0375,-0.42004421,0.864335477
0.04,0.326915544,1.16604198
0.0425,0.909129253,0.190452342
0.045,0.16072832,-0.524170233
0.0475,-0.920737399,-0.550881627
0.05,-0.896654784,1.12818723
0.0525,0.240914068,1.0165933
0.055,0.658967492,0.179512217
0.0575,-0.433729917,-0.162170419
0.06,-1.37490865,-0.770380358
0.0625,-0.996808976,1.21269458
0.065,-0.459311971,1.14565046
0.0675,-0.309430649,-0.0755844646
0.07,-0.140360641,-1.16484261
0.0725,-1.27231368,-0.233301409
0.075,-0.912228039,0.547174389
0.0775,0.500730747,0.786617582
0.08,0.701861299,0.0711566379
0.0825,0.918759063,-1.0431326
0.085,-0.554577495,-0.809990753
0.0875,-0.0708521498,0.496211672
0.09,0.744858725,0.714870887
0.0925,1.25590932,-0.788159333
0.095,1.07651596,-1.46462908
0.0975,-0.136226782,-0.871680508
0.1,-0.480566083,-1.13748778
0.1025,0.45715578,-0.123435469
0.105,1.37045926,-0.217867386
0.1075,0.605930721,-1.56882056
0.11,-0.18865445,-0.47965551
0.1125,-1.06937365,-0.127467714
0.115,-0.032950878,0.578320447
0.1175,0.678133984,0.776881852
0.12,0.310758357,-0.397088555
0.1225,-0.501888439,-0.320667065
0.125,-1.89767807,0.804472725
0.1275,-0.6541436,1.04459543
0.13,0.117344051,1.0894806
0.1325,0.554408951,0.0885471742
0.135,-0.919297921,-0.525283457
0.1375,-1.17563693,0.622631643
0.14,-0.463298871,0.984068957
0.1425,0.859004145,0.248908591
0.145,0.886347816,0.379588886
0.1475,0.211277936,-0.364178719
0.15,-0.670131988,-0.372577464
0.1525,-0.184185757,0.943444751
0.155,1.18950795,0.0822091088
0.1575,1.51648007,-0.807106778
0.16,0.465985054,-1.82474199
0.1625,-0.165095171,-0.71365923
0.165,-0.340469828,0.645790419
0.1675,0.479986704,0.344067158
0.17,1.41181006,-0.670118874
0.1725,0.495932531,-0.895374295
0.175,-0.683313821,-1.09543033
0.1775,-0.880926428,1.26682852
0.18,-0.0387166626,0.825173808
0.1825,0.480825128,0.223654281
0.185,-0.22967226,-1.18496091
0.1875,-1.58351007,-0.665016581
0.19,-1.78788275,1.25657583
0.1925,-0.565184395,1.70732528
0.195,0.548326945,0.608079229
0.1975,-0.388170484,-0.0764019684
0.2,-0.970209461,0.0603528914
0.2025,-1.45630853,1.01927304
0.205,-0.633789061,1.48881034
0.2075,1.03740131,0.688923305
0.21,0.987764436,-0.893014734
0.2125,-0.129647296,-0.179554693
0.215,-0.339095268,0.391037559
0.2175,0.575455791,0.151639044
0.22,1.35888675,-0.0366850821
0.2225,1.3725509,-1.34449164
0.225,0.277443868,-1.74085723
0.2275,-0.343285816,-0.00613002784
0.23,0.144534255,0.467337301
0.2325,0.801062153,-0.518280176
0.235,0.731947654,-1.47554353
0.2375,-0.00706609982,-1.27262721
0.24,-0.980913409,-0.874569417
0.2425,-1.02043371,1.29569764
0.245,0.2933413,1.05910874
0.2475,0.0194063521,-0.55872113
0.25,-0.426594079,0.0414799035
0.2525,-1.76403282,1.11700001
0.255,-0.944229168,1.29014319
0.2575,0.128956229,1.07917523
0.26,0.757680785,-0.510796173
0.2625,0.441895755,-0.526569694
0.265,-0.855929613,-0.29610923
0.2675,-0.75129402,1.28322422
0.27,0.814341338,0.925286559
0.2725,1.49719537,-0.0966295436
0.275,0.877282601,-0.810691807
0.2775,-0.340657027,-0.771510531
0.28,0.0206021764,0.510003904
0.2825,0.924588911,-0.441151846
0.285,1.22563661,-0.439337711
0.2875,0.916166643,-1.4654081
0.29,-0.505542394,-0.744562486
0.2925,-1.22312008,-0.130210603
0.295,-0.641547028,1.22816504
0.2975,0.392265197,0.746000664
0.3,0.235878198,-0.69533287
0.3025,-0.776923603,-0.998002608
0.305,-1.86037257,0.608638881
0.3075,-0.685613795,1.47772434
0.31,0.368997022,0.798006863
0.3125,0.71763768,-0.2926499
0.315,-0.311390715,0.421232171
0.3175,-1.34147484,0.728025309
0.32,0.0916971759,0.617768192
0.3225,0.749235001,1.26399406
0.325,1.20598865,0.300550367
0.3275,0.247355521,-1.88396525
0.33,-0.678025386,-0.489387278
0.3325,0.507728794,-0.196152496
0.335,0.786463051,0.769715315
0.3375,1.27242995,-0.156076445
0.34,-0.11349246,-2.29031154
0.3425,-1.02659302,-0.799845432
0.345,-0.868000556,0.294311431
0.3475,0.146412197,0.792243553
0.35,0.567968228,-0.731806255
0.3525,-0.651947412,-0.863396278
0.355,-2.12258885,0.18439408
0.3575,-0.84231527,1.03973029
0.36,0.195731687,1.21005832
0.3625,1.23553331,0.283192828
0.365,0.130702462,-0.906189718
0.3675,-1.14047254,-0.0968178579
0.37,-0.613968883,0.743170542
0.3725,0.879416956,1.62003171
0.375,1.4663165,-0.0663927395
0.3775,0.754973338,-0.75739406
0.38,-0.054600142,-0.705359611
0.3825,-0.519386241,0.405912107
0.385,0.451605311,0.797025881
0.3875,1.51021338,-0.297844683
0.39,0.471393166,-2.16284275
0.3925,-0.852862518,-0.773435062
0.395,-1.50565328,0.594313336
0.3975,-0.881063374,0.932562961
0.4,0.69830184,0.865820263
0.4025,0.257116684,-0.758247341
0.405,-1.38003134,-0.477580144
0.4075,-1.10904889,0.849865415
0.41,-0.113433521,1.98998454
0.4125,1.0826598,0.868247644
0.415,0.893702934,-0.13063366
0.4175,0.387897048,-0.231895242
0.42,-0.533559152,0.277523716
0.4225,0.664923318,1.24644742
0.425,0.977813307,0.533353379
0.4275,1.25014357,-1.20846987
0.43,0.344451212,-1.35026699
0.4325,-0.667220483,-0.570267785
0.435,0.0190853034,0.332361712
0.4375,0.550817095,0.516522149
0.44,0.614155615,-1.37195904
0.4425,-0.542951925,-1.31834525
0.445,-1.73726456,0.348432215
0.4475,-1.03787586,0.504406732
0.45,0.0185408315,0.756194772
0.4525,0.211080193,1.04875292
0.455,0.119968944,-0.452072432
0.4575,-0.635836214,0.357489773
0.46,-0.492789473,0.709926882
0.4625,1.36813225,1.69911165
0.465,1.40411007,0.612623175
0.4675,0.798087945,-0.488461794
0.47,-0.350218086,-0.47330094
0.4725,-0.498903942,0.781247951
0.475,0.663515261,0.434216765
0.4775,1.27146427,-0.341783095
0.48,0.498187479,-1.44786672
0.4825,-0.836292881,-0.352101807
0.485,-0.98797971,0.36800162
0.4875,-0.454478012,0.540702658
0.49,0.429716652,-0.165634488
0.4925,-0.279151409,-0.366714963
0.495,-1.01185251,-0.529140683
0.4975,-1.22945545,1.47287793
0.5,0.192623773,1.20652143
0.5025,1.06826349,0.470664657
0.505,1.11931699,-0.0672675786
0.5075,-0.3029554,-0.522695468
0.51,-0.536218302,0.566293946
0.5125,0.330045126,1.55679908
0.515,1.03739463,0.439220428
0.5175,1.10827005,-0.543758914
0.52,-0.274822632,-1.044635
0.5225,-1.34643046,0.177851966
0.525,-0.489318318,0.251135492
0.5275,-0.312506249,-0.798403392
0.53,0.382556241,-1.00761385
0.5325,-0.858154594,-0.912686289
0.535,-1.63002546,-0.187473399
0.5375,-0.773955893,0.727858472
0.54,0.824582832,0.543690251
0.5425,0.920625838,-0.868248986
0.545,0.192308798,-0.334231974
0.5475,-0.920000952,0.578388025
0.55,0.0310264453,0.697727454
0.5525,0.998309731,1.08191157
0.555,1.54590697,-0.747714356
0.5575,0.775857341,-1.29056813
0.56,-1.25048825,-0.116211654
0.5625,-0.654163611,0.0728409304
0.565,0.106428186,0.123289877
0.5675,0.201526856,-0.760577922
0.57,-0.579219897,-1.49063662
0.5725,-1.97784686,-1.3561263
0.575,-1.20462512,0.557019007
0.5775,0.118120843,0.856831255
0.58,1.29504708,0.352986528
0.5825,0.654089212,-0.421234058
0.585,-0.288737383,0.298484102
0.5875,-0.271222726,1.17810793
0.59,0.48646791,1.84021467
0.5925,1.56980347,1.13135356
0.595,0.912172969,-0.902838376
0.5975,-0.551913228,-0.824235551
0.6,-0.846609531,-0.00344996473
0.6025,-0.254435495,0.219026171
0.605,0.489155942,-0.26948966
0.6075,-0.0357956841,-2.72849911
0.61,-1.01568727,-0.908564105
0.6125,-1.51030976,0.586997137
0.615,-0.683838278,1.69594668
0.6175,1.05310259,0.774279957
0.62,1.24414098,-0.190784608
0.6225,0.424943874,-0.218725537
0.625,-0.72114394,0.150902716
0.6275,0.110410524,1.90566585
0.63,1.46057033,0.857389708
0.6325,0.916702242,-0.406447983
0.635,-0.343279729,-0.77009489
0.6375,-1.35057083,-0.00337551897
0.64,-0.916163559,0.118733542
0.6425,0.0535817109,-0.03020095
0.645,0.146145661,-1.03912917
0.6475,-0.197275143,-1.79628671
0.65,-1.23300334,-1.01532969
0.6525,-0.808778222,0.661620386
0.655,0.390780699,1.07829665
0.6575,1.5442308,0.565168147
0.66,0.516002309,-0.933887553
0.6625,-0.598462987,-0.235039387
0.665,-0.584343756,1.34645476
0.6675,0.410613339,0.832535016
0.67,1.67065611,-0.391244124
0.6725,0.0974199244,-1.22958707
0.675,-0.828040528,-1.28010121
0.6775,-1.1745876,-0.206419554
0.68,-0.349345977,0.161714746
0.6825,0.866966839,0.188926871
0.685,0.178692841,-0.877380901
0.6875,-1.07471698,-0.794930028
0.69,-0.760089546,0.584634397
0.6925,0.0957908784,1.50373427
0.695,1.55979912,0.551329156
0.6975,1.00843083,-1.10990771
0.7,0.181770252,-0.64909943
0.7025,-0.725757965,1.03991676
0.705,-0.151573576,1.67421485
0.7075,0.841813011,0.265894001
0.71,0.829836539,-0.717442711
0.7125,-0.781070748,-1.3183038
0.715,-1.31669796,-0.185191787
0.7175,-0.44520376,0.537186544
0.72,0.0484588057,0.206967609
0.7225,0.95394521,-1.2143375
0.725,-0.0589788504,-1.03783068
0.7275,-0.401629436,0.212531344
0.73,0.0933111088,1.35796274
0.7325,1.74692499,1.24041097
0.735,1.23790484,0.762751606
0.7375,0.103076473,-0.679766283
0.74,-0.892948861,0.385785082
0.7425,-0.377029562,0.423049564
0.745,0.559072564,1.22504899
0.7475,0.49157733,-0.373402544
0.75,-0.444299775,-1.05670171
0.7525,-1.37157175,-0.896554302
0.755,-0.791838961,-0.00360535621
0.7575,0.242118652,0.840706213
0.76,1.563518,-0.0844076825
0.7625,0.566109797,-0.915101117
0.765,-0.425803526,0.114549712
0.7675,-0.296582877,1.81687806
0.77,0.957241141,1.22212815
0.7725,1.20048772,-0.330257024
0.775,0.0793693379,-0.539657795
0.7775,-0.810138338,-0.381652755
0.78,-1.48957349,0.677226939
0.7825,-0.215879353,0.466468902
0.785,0.409407882,-0.149636676
0.7875,0.0140136478,-1.4223096
0.79,-0.954870998,-0.959409324
0.7925,-0.750672827,0.616793576
0.795,0.0757160432,1.44063634
0.7975,1.62453124,0.881871465
0.8,1.58204102,-0.313307514
0.8025,-0.039323673,-0.898966765
0.805,-0.488354341,1.06881416
0.8075,-0.288699879,1.43427177
0.81,0.851606791,0.372635022
0.8125,0.390867232,-0.967641805
0.815,-0.917390508,-1.29337084
0.8175,-1.99517286,-0.0275493146
0.82,-0.775593455,0.85946902
0.8225,0.195944566,0.206817802
0.825,1.31062417,-1.30294854
0.8275,-0.189281531,-0.737616311
0.83,-0.367842011,0.248251203
0.8325,-0.0218059064,1.38218908
0.835,1.21652098,2.1925814
0.8375,1.05814522,0.149543925
0.84,-0.527002853,-1.01571124
0.8425,-1.28147883,-0.368705171
0.845,-1.4399489,1.00755962
0.8475,-0.15639975,0.886832371
0.85,0.866166059,-1.44330697
0.8525,-0.0335382757,-2.25546302
0.855,-0.861619854,-0.935405846
0.8575,-0.703338408,-0.124777745
0.86,0.924883254,1.37407521
0.8625,0.968138937,-0.49367502
0.865,0.360347888,-0.571299527
0.8675,-0.625936944,0.0182847833
0.87,-1.08365722,1.15995338
0.8725,0.0947120582,1.60666957
0.875,0.175195773,-0.721322744
0.8775,-0.0230710585,-1.24855867
0.88,-1.07651991,-1.19773322
0.8825,-1.38495352,-0.851960682
0.885,0.580837778,0.616054931
0.8875,1.23116298,-0.088224797
0.89,1.04059788,-1.2023905
0.8925,0.124885777,-0.561730573
0.895,-0.145939685,1.10965242
0.8975,-0.40583069,1.04562801
0.9,1.07356992,0.731271251
0.9025,0.395464271,-0.35924509
0.905,-0.978275617,-1.46208656
0.9075,-1.81456456,0.0977530295
0.91,-0.50574101,0.000776135727
0.9125,0.385167221,-0.408924521
0.915,1.20184029,-0.853948005
0.9175,0.225200283,-1.47140704
0.92,-0.609087906,1.00425278
0.9225,0.143931005,1.08315887
0.925,1.39624002,1.32225743
0.9275,1.1134309,0.177344345
0.93,-0.654464849,0.342958696
0.9325,-1.28158711,-0.811606476
0.935,-0.805290865,0.926339981
0.9375,0.35323906,0.382929126
0.94,0.172399019,-0.976903302
0.9425,-0.0177567131,-2.4937347
0.945,-0.810523501,-0.328851744
0.9475,-0.565402789,0.411399281
0.95,1.3549708,1.0106844
0.9525,1.52535867,0.408729803
0.955,1.01914486,-1.04561358
0.9575,-0.950375253,-0.52964936
0.96,-0.953153565,1.93496672
0.9625,-0.0784929093,0.950979904
0.965,0.598752422,-1.04787094
0.9675,-0.356723355,-1.43387927
0.97,-0.683797435,-1.06512407
0.9725,-0.765651999,0.966248
0.975,0.502903073,0.0425087358
0.9775,1.11556631,-0.0300739429
0.98,0.594727814,-0.976149812
0.9825,-0.357024627,0.0631370318
0.985,-1.06618782,1.15514114
0.9875,-0.188929475,1.83984454
0.99,0.749711545,1.47621962
0.9925,-0.190603467,-1.09128313
0.995,-1.11824951,-0.701207802
0.9975,-1.45192968,-0.0842943724
1,0.41229118,0.814303798
1.0025,1.51603665,-0.810211995
1.005,1.14773335,-0.672994307
1.0075,-0.188791407,-0.631343694
1.01,-0.499020891,0.754308481
1.0125,-0.30321081,1.63852074
1.015,0.564177243,1.27815725
1.0175,0.858729854,-1.0232988
1.02,-1.03038026,-0.69703981
1.0225,-1.92930222,-0.309399255
1.025,-0.696053325,0.755474064
1.0275,0.881677261,0.293186344
1.03,0.74710097,-0.715200252
1.0325,0.223261504,-1.43415454
1.035,-0.323753696,0.635523096
1.0375,0.131385469,1.03559777
1.04,0.673496123,1.21215763
1.0425,0.92012463,-0.515870412
1.045,-0.584208269,-0.617932011
1.0475,-1.47536393,-0.48962264
1.05,-1.00124027,0.538411783
1.0525,0.188052426,0.608307617
1.055,1.45552212,-1.29766673
1.0575,0.251618131,-1.79574714
1.06,-0.1672255,-0.917137115
1.0625,-0.295615365,0.389585061
1.065,0.596036689,0.824093617
1.0675,0.636865303,0.450129262
1.07,0.167737081,-1.10887297
1.0725,-1.39961294,-0.0618593473
1.075,-1.40926033,0.620266848
1.0775,-0.463790325,1.45017218
1.08,0.54826907,-0.843711873
1.0825,0.624849131,-1.40229661
1.085,-0.269548383,-1.20778098
1.0875,-0.655302892,0.00422790271
1.09,0.555933244,1.87509603
1.0925,1.00910982,0.990229227
1.095,0.44080269,-0.471371843
1.0975,-0.991100919,-0.138627759
1.1,-1.96565615,0.586821052
1.1025,-0.166013345,0.862162135
1.105,0.747625338,-0.185199364
1.1075,0.387663917,-1.32969334
1.11,-0.225956441,-1.304857
1.1125,-0.893632771,-0.106800639
1.115,0.151469561,0.749015017
1.1175,1.36461719,1.12510844
1.12,0.909929445,-0.528444391
1.1225,-0.537103695,-0.837112726
1.125,-1.34371996,0.634942917
1.1275,-0.76633627,1.09393543
1.13,0.523779362,0.413495985
1.1325,0.927324604,-1.16584171
1.135,0.134077817,-1.63073849
1.1375,-0.69528216,-0.211938475
1.14,0.132233362,0.906369214
1.1425,1.16942891,0.649440691
1.145,0.871874749,0.0202276913
1.1475,-0.504109935,-1.25454021
1.15,-0.696611563,-0.0385607619
1.1525,-0.790982408,1.67568206
1.155,0.1143873,0.798427678
1.1575,0.887762596,-0.288810862
1.16,0.389836385,-1.49487116
1.1625,-0.846513254,-0.799309768
1.165,-0.221645701,-0.0266927601
1.1675,0.950242147,1.01989606
1.17,1.18559139,-0.122988455
1.1725,0.0673556317,-0.961385323
1.175,-1.15907063,0.203671982
1.1775,-1.59858529,1.37071549
1.18,0.0545504647,0.739668574
1.1825,0.619609832,-0.698344173
1.185,0.739282508,-0.386695815
1.1875,-0.097218764,-0.594229098
1.19,-0.435081197,0.14210298
1.1925,0.41695987,1.19869158
1.195,1.31583095,0.688557513
1.1975,0.258609147,-0.859258744
1.2,-1.31021928,-0.113072245
1.2025,-1.46343337,0.987493742
1.205,-0.00570807569,1.38505029
1.2075,0.679342796,0.298646298
1.21,0.805641377,-1.38008992
1.2125,0.124321636,-1.4256724
1.215,-0.489753789,0.166990772
1.2175,0.134912847,0.701434747
1.22,0.513684726,0.589379092
1.2225,0.193192754,-0.229647551
1.225,-0.484481346,-0.577305371
1.2275,-1.79433896,0.449685599
1.23,-0.344153828,1.42992828
1.2325,0.761801871,0.64665633
1.235,1.09033651,-1.75740042
1.2375,0.333670969,-1.2920038
1.24,-0.36715662,-0.0346590754
1.2425,-0.123266108,0.697720784
1.245,0.165188498,0.960741633
1.2475,0.36498156,0.156450596
1.25,-0.605095137,-0.121858111
1.2525,-1.52858924,-0.32780114
1.255,-0.738670667,0.520325748
1.2575,0.843911896,0.375649418
1.26,1.25249349,-0.242633463
1.2625,0.366050162,-1.94166554
1.265,-0.386146209,-0.709818461
1.2675,-0.843829438,0.519886896
1.27,0.110067257,0.620296909
1.2725,0.116231248,0.249348032
1.275,-0.470211076,-0.787230809
1.2775,-0.760213299,-0.210310107
1.28,-1.05805727,-0.485427657
1.2825,0.950655029,0.478755176
1.285,1.11810237,-0.326093445
1.2875,1.36685422,-1.15292814
1.29,-0.494289241,-1.09335888
1.2925,-1.33720536,0.527058406
1.295,-0.229687506,1.20554762
1.2975,0.0614959324,-0.093796999
1.3,0.416817021,-0.454211561
1.3025,-0.503107465,-0.982427502
1.305,-0.654563162,0.203838293
1.3075,0.665591087,-0.120729561
1.31,1.01387969,-0.052916775
1.3125,0.985705091,-0.58939396
1.315,-0.845768813,-1.00187036
1.3175,-1.5810671,0.693617986
1.32,-0.745480146,1.09762681
1.3225,0.385399397,1.41777151
1.325,0.702095659,-0.0601450488
1.3275,-0.0094462717,-1.8050295
1.33,-0.375767874,-0.520625084
1.3325,-0.0277013001,-0.365024769
1.335,0.935416156,0.49411181
1.3375,0.76507125,-0.783573673
1.34,-1.05612311,-0.228017528
1.3425,-1.4779729,0.838795664
1.345,-0.891438213,0.283092921
1.3475,0.0924100247,0.88985125
1.35,0.710681857,-0.683103389
1.3525,0.670881047,-1.55410516
1.355,-0.609905997,-1.25680806
1.3575,-0.307379015,0.743573023
1.36,0.567041415,0.493050069
1.3625,0.206226916,-0.838138193
1.365,-0.495123111,0.0963517813
1.3675,-1.22434346,0.00582899423
1.37,-1.11273713,0.402382101
1.3725,0.346679233,0.660144329
1.375,1.42653808,-1.05303775
1.3775,0.709700554,-1.54340158
1.38,-0.674870306,-0.923114043
1.3825,-0.810797731,-0.066739028
1.385,-0.512718843,0.546834029
1.3875,0.215784077,0.802807997
1.39,0.141952352,-0.787676866
1.3925,-1.03385126,0.131846275
1.395,-0.455766108,0.952658162
1.3975,0.867488896,0.250930714
1.4,1.43893888,-0.368409692
1.4025,0.879120568,-1.43224048
1.405,-0.672942747,-1.0637149
1.4075,-1.51867346,0.256996547
1.41,-0.322119912,1.32062676
1.4125,0.26586448,0.95513766
1.415,0.759552448,-0.506705836
1.4175,0.112026554,-1.38392275
1.42,-0.126528161,-0.75652615
1.4225,0.0572164127,0.564306593
1.425,1.19026567,0.832043684
1.4275,0.85063539,-1.33858161
1.43,-0.84623287,-0.783746286
1.4325,-1.46269647,1.36188849
1.435,-0.811962452,1.68449188
1.4375,0.90398951,0.832527709
1.44,1.36843374,-0.50237182
1.4425,0.847242458,-1.11615003
1.445,-0.360419237,-0.344720171
1.4475,-0.874895451,-0.213499499
1.45,0.241309044,0.136137034
1.4525,0.160572933,-0.627089335
1.455,-0.318351332,-0.25859784
1.4575,-1.0267867,0.274793357
1.46,-0.310156261,0.795871064
1.4625,1.1526165,0.611329204
1.465,1.90002102,-1.18349706
1.4675,0.7635872,-1.69417376
1.47,-1.11190846,-1.41963611
1.4725,-1.28316195,0.962604545
1.475,0.127642684,1.61097186
1.4775,0.60432201,1.14329403
1.48,0.504120296,-0.716011728
1.4825,-0.308276501,-0.559752986
1.485,-0.286431711,0.345504857
1.4875,0.20461065,0.37789047
1.49,0.67613145,-0.181737043
1.4925,-0.0159016911,-1.0928261
1.495,-1.31514123,-0.764064726
1.4975,-0.921662477,1.2772883
1.5,-0.416615335,1.59189256
1.5025,0.736307395,0.289873012
1.505,1.1162297,-0.594083906
1.5075,-0.211072586,-1.13974716
1.51,-0.650033999,0.0611184145
1.5125,-0.803080503,0.522385277
1.515,0.313900039,0.614553078
1.5175,0.165205878,-0.674128832
1.52,-0.796378541,-0.355948119
1.5225,-0.493195819,0.442732485
1.525,0.474000405,0.492969854
1.5275,0.877711107,-0.261779583
1.53,1.52619606,-1.86589414
1.5325,-0.557067004,-1.48385168
1.535,-1.61492408,0.220223713
1.5375,-0.516633094,1.14186722
1.54,0.490617377,1.25262841
1.5425,0.910273042,0.140681057
1.545,0.295429638,-1.09055007
1.5475,-0.498096773,-1.17607411
1.55,-0.76810002,0.465176522
1.5525,0.570983069,0.551835636
1.555,0.0713942153,-1.3246663
1.5575,0.00277633857,-0.51159736
1.56,-1.03260433,0.658773994
1.5625,-0.551901579,1.19025833
1.565,1.35979762,1.58488321
1.5675,1.31769417,-0.673686098
1.57,0.650152144,-1.82513317
1.5725,-0.804901471,-0.223143527
1.575,-0.801245243,0.506339436
1.5775,-0.587935753,0.845262169
1.58,0.730185541,0.693969592
1.5825,0.50264048,-0.37722084
1.585,-0.115260506,0.0976700752
1.5875,-0.376814316,1.16423777
1.59,0.303828535,-0.0927571446
1.5925,1.26679234,0.195210783
1.595,0.0166139776,-1.6573136
1.5975,-1.02896732,-1.22798338
1.6,-1.06607314,1.2652039
1.6025,-0.0982254213,1.18986331
1.605,1.6477112,0.734146937
1.6075,1.24632905,-0.769428974
1.61,-0.204993721,-1.07854688
1.6125,-1.33782804,-0.795611405
1.615,-0.620047078,1.1787169
1.6175,0.301637539,0.450363852
1.62,0.52566177,-0.118380498
1.6225,-0.439637326,-0.673629852
1.625,-0.505875609,0.295691258
1.6275,0.504310328,1.41353556
1.63,0.578957291,0.0106189384
1.6325,0.753658353,-0.908433592
1.635,-0.810768754,-1.11180634
1.6375,-0.980270378,-0.808175999
1.64,-1.00488997,2.23146832
1.6425,0.809095615,1.05381772
1.645,1.62227491,0.0821864617
1.6475,0.226063915,-0.875258045
1.65,-0.29884034,0.430657085
1.6525,-1.20294396,0.403448125
1.655,0.0703362785,0.30774205
1.6575,0.430486949,-0.779723456
1.66,-0.027977752,-0.50792311
1.6625,-0.241840732,0.693490742
1.665,-0.439597528,0.329549353
1.6675,0.516595485,0.409402307
1.67,0.816339354,-1.18237663
1.6725,-0.168707993,-1.22123184
1.675,-0.832314679,-0.673479161
1.6775,-0.795962639,0.91124518
1.68,0.46614258,1.46971924
1.6825,1.82141848,0.396028503
1.685,0.928986389,-0.189070485
1.6875,-0.632736038,-1.59545256
1.69,-1.02051516,0.427609607
1.6925,-0.237351119,0.699784369
1.695,0.692344569,-0.13864229
1.6975,-0.0617225443,-0.23151654
1.7,-0.296982554,-0.430533671
1.7025,-0.412892141,0.119955309
1.705,0.373843736,0.699406383
1.7075,0.715583898,0.145902389
1.71,0.691402283,-0.573016698
1.7125,-0.814830517,-0.79061486
1.715,-1.47995475,0.337593528
1.7175,-0.561228989,2.24342291
1.72,1.73451113,1.01414913
1.7225,1.10237576,-0.59361199
1.725,0.0146246606,-0.979048863
1.7275,-0.735277451,-0.470688295
1.73,-1.07993762,0.74516182
1.7325,-0.287441281,-0.59350744
1.735,0.808260268,0.247660553
1.7375,0.253277612,-0.47877733
1.74,-0.40281688,1.18144896
1.7425,0.185010171,0.988801758
1.745,0.454822336,0.839166624
1.7475,0.965955996,-1.10693121
1.75,-0.271901784,-1.37752944
1.7525,-1.36635059,-0.81353111
1.755,-0.0136964696,1.89628199
1.7575,0.879140869,0.69939745
1.76,1.85611285,0.323654146
1.7625,0.797378544,-0.252369828
1.765,-1.28593233,-1.12722862
1.7675,-1.39132806,-0.0100922885
1.77,0.22687959,0.746928011
1.7725,0.815841961,0.464585997
1.775,0.805428015,-0.279580037
1.7775,-0.352695176,0.114010008
1.78,-0.610604526,0.1311593
1.7825,-0.215433288,1.10411233
1.785,0.445466733,-0.479154239
1.7875,-0.316156335,-1.22905568
1.79,-1.12714713,-0.684004274
1.7925,-0.793316533,1.25278412
1.795,0.669297722,2.32997368
1.7975,1.61314053,0.60849006
1.8,0.809588473,-1.37930826
1.8025,-1.33578523,-1.64377454
1.805,-1.88382863,0.219124563
1.8075,-0.228915982,0.293216307
1.81,0.899156455,0.72189852
1.8125,0.865046191,-0.108414176
1.815,0.608056158,-0.974951653
1.8175,-1.07818853,-0.313601466
1.82,-0.953284753,-0.21760727
1.8225,0.120392416,-0.21347309
1.825,0.69894639,-0.746072319
1.8275,0.142491256,-0.761746441
1.83,-0.714295814,0.294672113
1.8325,0.227602168,1.30409736
1.835,1.17906089,0.913850119
1.8375,0.726258654,-1.4473184
1.84,-0.564512065,-2.04687333
1.8425,-1.34318579,0.0130490788
1.845,-0.561872975,1.12310046
1.8475,0.907309484,1.14708499
1.85,1.39768353,0.512062478
1.8525,0.279427887,-0.840393283
1.855,-1.48109279,-0.741251921
1.8575,-1.07504061,-0.541432656
1.86,-0.0102355101,0.982335753
1.8625,0.597424644,0.273478386
1.865,0.582906381,-0.822597296
1.8675,-0.138311018,-0.110045105
1.87,-0.369520808,0.667020297
1.8725,-0.0422988561,0.86584736
1.875,1.08204015,-0.643444474
1.8775,-0.450880856,-1.14005034
1.88,-1.1147115,-0.614568856
1.8825,-0.408462449,0.779988729
1.885,1.07286636,1.51278
1.8875,1.65088872,-0.00946153058
1.89,0.0736038086,-1.85353087
1.8925,-1.18625486,-0.917571012
1.895,-1.33004074,-0.0365554417
1.8975,-0.232088122,1.00363158
1.9,1.53834489,0.473918702
1.9025,1.34283902,0.297434705
1.905,0.058774314,-0.068608456
1.9075,-1.36470313,0.154455208
1.91,-0.250035261,1.62588917
1.9125,0.330393322,-0.554088853
1.915,0.743444116,-1.40737794
1.9175,0.153660501,-0.428975933
1.92,-0.635896536,1.18410271
1.9225,0.260097778,1.33136516
1.925,0.441970084,0.113333981
1.9275,0.00312599606,-1.11133665
1.93,-0.404447944,-1.25941364
1.9325,-1.14109838,-0.0495461052
1.935,0.0356496105,1.24174265
1.9375,1.38617709,1.23915987
1.94,1.22273327,0.464792583
1.9425,-0.546810087,-1.46267486
1.945,-1.46938337,-0.354761426
1.9475,-0.933426091,0.152622956
1.95,0.55829939,1.09968178
1.9525,1.38218099,-0.367020198
1.955,0.522875055,-0.979042892
1.9575,-0.661304595,0.561700137
1.96,-0.996941514,-0.00864518218
1.9625,0.238855593,0.208999374
1.965,1.03715135,0.0425298379
1.9675,0.661527277,-1.17633942
1.97,-0.443308683,-0.45738249
1.9725,-0.169734846,1.40322306
1.975,0.2626529,1.62410796
1.9775,0.260818427,-0.652639703
1.98,-0.215275823,-1.07401129
1.9825,-1.01345048,-1.09302986
1.985,-0.770010339,0.682797179
1.9875,0.687202359,1.73115698
1.99,1.22279242,0.623514858
1.9925,0.0942951457,-0.409093734
1.995,-1.29257839,-1.46706082
1.9975,-1.21087733,0.471708993
2,-0.0382068389,0.932557644
2.0025,0.852113435,0.870042957
2.005,1.31081565,-0.269646703
2.0075,-0.22173785,-0.309133205
2.01,-1.21139832,0.487503287
2.0125,-0.995434624,0.0325893867
2.015,0.744321584,-0.242193628
2.0175,0.985775357,-0.702234437
2.02,-0.170979537,-1.12399349
2.0225,-0.4147178,0.567732533
2.025,-0.164598439,1.05546548
2.0275,0.50619526,0.0131870686
2.03,0.216413062,-1.38418869
2.0325,-0.422516929,-1.03306254
2.035,-1.10122875,-0.133440888
2.0375,0.187694804,0.816562978
2.04,1.40971568,1.19750011
2.0425,0.697468789,-0.0581996104
2.045,-0.590727719,-1.3230381
2.0475,-1.03908561,-0.9494695
2.05,-0.655016866,0.508805837
2.0525,0.958868791,1.14494735
2.055,1.64834696,-0.550818953
2.0575,0.265794041,-0.195893832
2.06,-1.42673311,-0.231622555
2.0625,-1.23806694,0.499941388
2.065,-0.201782188,0.0347654748
2.0675,1.12322608,-0.229490421
2.07,0.755041896,-1.37185975
2.0725,-0.494814597,0.64743116
2.075,-0.807865166,1.01294119
2.0775,-0.000337927017,0.86272998
2.08,0.67162256,-1.22720932
2.0825,0.601808227,-0.583478664
2.085,-0.589965383,-0.730428788
2.0875,-0.413919031,0.818949031
2.09,0.0838650178,1.20399049
2.0925,0.587345845,-0.464814651
2.095,-0.419688284,-1.3113972
2.0975,-0.518609344,-1.20642927
2.1,-0.394771941,-0.316890617
2.1025,1.02039523,1.31981289
2.105,1.34595813,0.973151262
2.1075,0.173045942,-0.123436406
2.11,-0.937743512,-1.00666869
2.1125,-1.38858716,0.255438145
2.115,-0.0685860869,0.0951892118
2.1175,1.01290019,1.07755809
2.12,1.24347004,-0.570091602
2.1225,-0.729430923,-0.373272728
2.125,-1.37387717,-0.167589843
2.1275,-0.683702784,-0.374258066
2.13,1.09334004,-0.136927203
2.1325,1.52754744,-0.35303038
2.135,0.19844485,-1.1575026
2.1375,-0.897156673,0.913072791
2.14,-1.1458146,1.6404241
2.1425,0.494032014,0.801279161
2.145,1.50425347,-1.12694304
2.1475,0.156301143,-1.62403803
2.15,-0.359975388,-0.0282129874
2.1525,-0.41166693,0.667369006
2.155,-0.0158719041,0.785485933
2.1575,0.216158063,-0.99067103
2.16,-0.364044211,-1.28863661
2.1625,0.0504847013,-0.718060922
2.165,0.306416418,1.25730235
2.1675,0.593648908,1.0302082
2.17,0.795983075,0.782458644
2.1725,-0.226169799,-0.687532708
2.175,-1.1114139,-1.25443403
2.1775,-0.958456365,0.900309532
2.18,0.48036309,1.57463796
2.1825,1.16659992,0.120462388
2.185,0.916193701,-0.910984437
2.1875,-1.60378111,-0.301835482
2.19,-1.25164152,-0.242322407
2.1925,0.222379165,0.136359797
2.195,1.65814107,-0.531988271
2.1975,1.27939419,-0.406558973
2.2,-0.23139215,0.223557969
2.2025,-1.2110879,0.0952632704
2.205,-0.706857701,0.829880602
2.2075,0.837479841,-0.351099884
2.21,1.10847021,-0.921988394
2.2125,0.148303568,-1.055921
2.215,-0.604618491,0.863707346
2.2175,-0.409365093,0.539679528
2.22,0.0881393616,0.93004539
2.2225,0.318126735,-1.44110499
2.225,0.363842422,-1.13441337
2.2275,-0.192038164,0.596209466
2.23,-0.428126402,1.99835315
2.2325,0.09442563,1.25493524
2.235,0.492958666,-0.187005973
2.2375,-0.981453501,-1.05213033
2.24,-0.736945035,-0.823452182
2.2425,0.197977576,1.17667744
2.245,0.694955102,1.03301285
2.2475,0.136101249,-0.00427095489
2.25,-0.255935712,-0.838341377
2.2525,-1.16321532,0.194446907
2.255,-0.281373517,-0.398460304
2.2575,1.14172344,-0.433862521
2.26,1.42093376,0.723796571
2.2625,0.20040048,-0.374053881
2.265,-1.22400359,-0.388629533
2.2675,-1.47264497,-0.0686507026
2.27,0.588081515,0.931071819
2.2725,1.56515594,-0.742406449
2.275,0.526306827,-0.533057101
2.2775,-0.925152464,0.274405297
2.28,-1.24028796,0.491733031
2.2825,-0.0649112201,0.171185023
2.285,1.03477824,0.431993547
2.2875,0.59298434,-1.14465914
2.29,-0.225914313,-0.225457419
2.2925,-1.11179335,0.631733543
2.295,-0.725412982,1.30745519
2.2975,0.993877982,0.34347536
2.3,0.793407295,-0.763369629
2.3025,0.157175046,-1.54589034
2.305,-0.602802141,0.698155761
2.3075,-0.764726199,1.76219449
2.31,0.652562758,0.392527662
2.3125,-0.0479627911,-0.327635521
2.315,-0.272025483,-1.03536773
2.3175,-0.218256581,0.0678229866
2.32,0.202713817,0.679626777
2.3225,0.800429749,0.571533201
2.325,0.394227951,-0.831554526
2.3275,-0.261443957,-1.59194717
2.33,-0.637392328,-1.04127789
2.3325,0.663891955,0.995607547
2.335,0.756928609,0.2825528
2.3375,0.73569022,0.414122823
2.34,-0.792678854,-0.452726306
2.3425,-1.05315531,-0.33337908
2.345,-0.272278,0.316015415
2.3475,1.66101173,-0.19421648
2.35,1.30360157,0.0315084133
2.3525,-0.736080512,-0.372722944
2.355,-1.60423517,0.114984143
2.3575,-0.870650108,0.719785955
2.36,0.521410841,-0.449463545
2.3625,1.38222178,-0.351495373
2.365,0.3525632,-0.382345599
2.3675,-1.61064616,0.238776308
2.37,-1.07761097,0.916498892
2.3725,0.390949442,0.819347307
2.375,1.61255927,-0.452754857
2.3775,0.442381151,-1.00217037
2.38,-0.855329042,-0.151014281
2.3825,-1.10254585,1.34257979
2.385,-0.209086232,1.39094931
2.3875,1.04625403,-0.306623865
2.39,1.17288679,-1.49374703
2.3925,-0.461743776,-0.749175068
2.395,-1.35796578,0.466306019
2.3975,-0.51342925,1.45267915
2.4,0.73969508,0.303322249
2.4025,0.923123757,-1.78773484
2.405,-0.15114847,-1.74412172
2.4075,-0.488635453,0.270391304
2.41,-0.771706616,2.01635205
2.4125,0.515071186,0.661637146
2.415,0.386818301,-0.761983466
2.4175,0.090323655,-0.837773583
2.42,-0.527737641,-0.180340756
2.4225,0.0328860153,1.33016862
2.425,0.289841137,1.47653983
2.4275,0.264914764,-0.139895801
2.43,-0.503836717,-1.46684946
2.4325,-0.330684493,-0.396928644
2.435,-0.0109539726,0.457679326
2.4375,0.530068577,1.29174637
2.44,0.671539013,-0.705475422
2.4425,-0.66391966,-0.508393766
2.445,-0.920617295,-0.529196119
2.4475,0.241156424,0.525985572
2.45,1.23122734,0.159746431
2.4525,0.435683855,0.275365311
2.455,-0.985155444,-0.376839758
2.4575,-0.832158203,-0.648340281
2.46,-0.481837145,0.643183166
2.4625,1.23217587,0.385234057
2.465,1.08837797,-0.581543352
2.4675,-0.284466419,-0.106932899
2.47,-1.58870636,-0.286022596
2.4725,-0.811967226,0.980767833
2.475,0.918710728,0.999596374
2.4775,1.27095901,-0.434032088
2.48,0.336410377,-0.658153695
2.4825,-1.60925284,0.280450929
2.485,-1.37829308,1.41118602
2.4875,0.829627885,0.409801059
2.49,1.82932286,-1.83198542
2.4925,0.646792095,-0.837724132
2.495,-1.0440002,-0.67764732
2.4975,-1.42705543,0.309564548
"""]
if __name__ == "__main__":
    main()
