"""时域与频域组合图  /  Time–frequency panels   ·   spectrum_time_combo
信号响应和频谱联动
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_spectrum_time_combo.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
  01  低频主峰   /   mineral   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  02  中频主峰   /   thermal   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
  03  高频主峰   /   fusion   ·   首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。
参考入口  https://docs.scipy.org/doc/scipy/reference/signal.html  ·  https://github.com/rougier/scientific-visualization-book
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
        "palette": "mineral",
        "rows": 1000,
        "cols": 3,
        "seed": 592291949,
    },
    {
        "name": "中频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "thermal",
        "rows": 1000,
        "cols": 3,
        "seed": 977598935,
    },
    {
        "name": "高频主峰",
        "x": "Time (s)",
        "y": "Signal (a.u.)",
        "h": ["Time", "Input", "Output"],
        "note": "首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。",
        "palette": "fusion",
        "rows": 1000,
        "cols": 3,
        "seed": 1296288065,
    },
]
KEY = "spectrum_time_combo"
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
0,-0.0347663514,-1.31887613
0.0025,0.483909537,-1.04464404
0.005,0.809294308,-0.913398321
0.0075,1.09436198,-0.421232879
0.01,1.36246651,-1.3526928
0.0125,1.43168903,-1.43809196
0.015,1.12189868,-0.900876603
0.0175,0.927755815,0.236585843
0.02,0.337297834,0.432259071
0.0225,-0.0745245921,1.01358338
0.025,-0.240417652,1.06832337
0.0275,-0.612049778,2.03661055
0.03,-0.498366158,1.4262185
0.0325,-0.482670462,1.23614405
0.035,-0.440292949,0.919651515
0.0375,-0.0835087347,0.6211632
0.04,0.189901734,-0.0179903962
0.0425,0.434241867,-0.560159268
0.045,0.657984127,-0.612739913
0.0475,0.631710904,-0.274920641
0.05,0.570011082,-0.173832322
0.0525,0.245471192,-0.0553164665
0.055,-0.114281991,0.119957775
0.0575,-0.421619808,-0.381015721
0.06,-0.891478813,0.0882884309
0.0625,-1.20476536,0.44837914
0.065,-1.55587403,0.840373673
0.0675,-1.3285423,0.76797947
0.07,-1.27628765,0.487027438
0.0725,-0.798943538,-0.908173215
0.075,-0.407533486,-0.470849426
0.0775,0.0504852781,-1.21449951
0.08,0.42558645,-0.893930782
0.0825,1.02101051,-1.72583267
0.085,1.36373859,-1.20253391
0.0875,1.41999301,-0.738926083
0.09,1.38844921,-0.947924237
0.0925,1.08658502,-0.0744041094
0.095,0.692829099,0.608007084
0.0975,0.337960185,0.690127958
0.1,-0.157292182,1.18120541
0.1025,-0.449091946,1.42795538
0.105,-0.670996477,1.50837177
0.1075,-0.75436683,1.63663916
0.11,-0.668392254,0.90556888
0.1125,-0.536288661,0.377758195
0.115,-0.145683566,0.180515352
0.1175,-0.0220177098,0.017612091
0.12,0.288922181,-0.634219267
0.1225,0.379172318,-0.260378777
0.125,0.415125607,-0.615249281
0.1275,0.520001828,-0.761929208
0.13,0.152818377,-0.0448766387
0.1325,-0.150334478,0.439065099
0.135,-0.474814907,-0.3481609
0.1375,-0.805403895,0.258536414
0.14,-0.889398266,0.265784874
0.1425,-1.09800781,0.224585282
0.145,-1.06388526,0.468874051
0.1475,-0.810713336,-0.03931107
0.15,-0.480165828,0.105949632
0.1525,0.0346467144,-0.0276228375
0.155,0.656324019,-0.868548535
0.1575,1.03068184,-0.610132925
0.16,1.42471516,-1.46755165
0.1625,1.57777461,-0.540700294
0.165,1.44499502,-1.17725431
0.1675,1.34938681,-0.596492487
0.17,0.858441591,0.165010577
0.1725,0.225183138,0.507932935
0.175,-0.351132794,1.18456325
0.1775,-0.624333285,0.994560623
0.18,-1.21017085,2.15503351
0.1825,-1.3048726,1.62726951
0.185,-1.38214024,1.33974348
0.1875,-1.1751216,1.1994221
0.19,-0.920774533,0.339244904
0.1925,-0.442352422,-0.213980854
0.195,-0.0822816498,-0.237075354
0.1975,0.240211556,-1.13084258
0.2,0.725857558,-1.10522451
0.2025,0.883844011,-0.70256941
0.205,0.734463219,-1.01914196
0.2075,0.647137768,-1.61516501
0.21,0.297014072,0.200158647
0.2125,0.149198602,-0.0444295153
0.215,-0.146275808,0.29620898
0.2175,-0.29930618,1.0730329
0.22,-0.32063408,1.05976937
0.2225,-0.563219484,0.625370589
0.225,-0.421780122,0.861719106
0.2275,-0.13950996,0.697624157
0.23,0.177761077,-0.193235845
0.2325,0.399184065,0.0217023486
0.235,0.857717081,-0.060635202
0.2375,0.788401586,-0.79436509
0.24,0.72518373,-1.10073086
0.2425,0.326046005,-0.11371389
0.245,0.264979383,-0.293434541
0.2475,-0.134593601,-0.128205198
0.25,-0.54403565,0.369387737
0.2525,-0.830656219,0.821292014
0.255,-1.22622811,0.591140754
0.2575,-1.33166541,0.54790595
0.26,-1.40180237,0.315868704
0.2625,-0.928641096,0.366725382
0.265,-0.456559999,-0.449760984
0.2675,-0.0569019957,-0.847424136
0.27,0.357510552,-1.0881935
0.2725,0.858661221,-1.67368805
0.275,1.30196156,-1.47235137
0.2775,1.50362152,-0.670542968
0.28,1.43581862,-1.27374264
0.2825,1.22595539,-0.583370747
0.285,0.950568485,-0.163140087
0.2875,0.515564345,0.183163951
0.29,-0.191325935,1.07466694
0.2925,-0.745097414,1.04392617
0.295,-1.07073335,1.94595499
0.2975,-1.48923722,1.47208798
0.3,-1.31501539,1.60278082
0.3025,-1.35558426,0.542210099
0.305,-0.864855381,0.702523292
0.3075,-0.458199392,0.374233082
0.31,-0.00862645075,-0.71639693
0.3125,0.360683795,-0.981668214
0.315,0.895726389,-1.36048168
0.3175,1.04606115,-1.83276271
0.32,1.10762043,-1.21383413
0.3225,0.964185773,-0.611474686
0.325,0.827463008,-0.299114534
0.3275,0.420672993,0.0593183666
0.33,0.175700714,0.396076474
0.3325,0.00775124848,1.15568244
0.335,-0.704303579,0.793946526
0.3375,-0.681294715,1.29770608
0.34,-0.759551242,1.58725857
0.3425,-0.716156315,0.992816352
0.345,-0.466738443,0.596231057
0.3475,-0.27577039,-0.451095274
0.35,0.130390816,-0.0880610142
0.3525,0.298327615,-0.756779103
0.355,0.502280257,-1.10094819
0.3575,0.438414689,-0.293685986
0.36,0.296115097,-0.997500592
0.3625,0.109381513,-0.479462462
0.365,0.0743974205,-0.360992758
0.3675,-0.0956830267,-0.033569518
0.37,-0.474141844,0.121476877
0.3725,-0.510841092,0.589472641
0.375,-0.481760799,0.617196012
0.3775,-0.311583004,0.639876863
0.38,-0.111648845,0.822721076
0.3825,0.0690479311,0.463741333
0.385,0.409554668,-0.13484284
0.3875,0.638992829,-0.606361189
0.39,0.842684455,-0.487302464
0.3925,0.655917942,-0.106035686
0.395,0.555828788,-0.301965943
0.3975,0.324569899,-0.17061232
0.4,0.0546574667,0.054985742
0.4025,-0.2613925,-0.00764852492
0.405,-0.610913567,0.546954043
0.4075,-0.968882611,1.01378557
0.41,-1.0620811,1.14529963
0.4125,-0.981185722,0.427068929
0.415,-0.933012652,0.755864527
0.4175,-0.371430483,0.565653244
0.42,-0.0540798056,0.0808702024
0.4225,0.478541061,-0.515537336
0.425,1.07299719,-1.0884551
0.4275,1.15440632,-1.14915925
0.43,1.10838354,-1.10577184
0.4325,1.23462085,-0.902133659
0.435,0.943522232,-0.40720374
0.4375,0.589659487,0.106094311
0.44,-0.00108709183,0.344335805
0.4425,-0.397511602,1.41250943
0.445,-0.922373628,1.06265535
0.4475,-1.23533807,1.22738615
0.45,-1.42865699,1.43551627
0.4525,-1.40765779,0.819367284
0.455,-1.17827778,0.656936146
0.4575,-0.618398022,-0.196034211
0.46,0.0253805959,-0.674837069
0.4625,0.493025897,-0.871555254
0.465,0.971566697,-1.10570275
0.4675,1.57730392,-1.55979365
0.47,1.58126071,-1.24410987
0.4725,1.52801399,-1.20660909
0.475,1.23694972,-0.374953701
0.4775,0.667792407,0.0418504678
0.48,0.0401057284,0.483141775
0.4825,-0.724563916,0.772487542
0.485,-1.05634563,1.91711488
0.4875,-1.4868555,1.99505726
0.49,-1.57779213,1.91422773
0.4925,-1.4615938,1.37379132
0.495,-1.06497833,1.04530673
0.4975,-0.782957164,0.465063321
0.5,-0.06400096,-0.813451566
0.5025,0.687521284,-1.70909787
0.505,1.15977031,-0.999528527
0.5075,1.48442037,-1.99297258
0.51,1.58462791,-1.11842543
0.5125,1.37885662,-1.38890105
0.515,1.14372438,-1.08529544
0.5175,0.470514529,-0.160167203
0.52,-0.182029714,0.720310509
0.5225,-0.635145531,1.44786817
0.525,-1.23499995,1.33586508
0.5275,-1.15510173,2.23978918
0.53,-1.48022868,1.5800199
0.5325,-1.42608754,1.09261874
0.535,-0.955443891,0.371531005
0.5375,-0.479883282,-0.213850379
0.54,0.216851752,-0.686504002
0.5425,0.774849126,-1.43877664
0.545,1.08605121,-1.44592364
0.5475,1.43883973,-1.74283594
0.55,1.52770369,-1.19097307
0.5525,1.21867537,-1.08201113
0.555,0.790028109,-0.176624243
0.5575,0.382481099,0.0657102066
0.56,-0.33364815,1.37505315
0.5625,-0.840384891,1.53924906
0.565,-1.0026915,1.64489337
0.5675,-1.64022871,1.84826083
0.57,-1.54258086,1.02685236
0.5725,-1.17816485,0.876841748
0.575,-0.613919235,-0.250678767
0.5775,-0.229713145,-0.138772551
0.58,0.539580913,-0.574471948
0.5825,0.923210136,-0.796488328
0.585,1.38816512,-1.42484006
0.5875,1.58491228,-1.47950387
0.59,1.37752255,-1.00895506
0.5925,1.168785,-0.290494436
0.595,0.685395022,-0.282562349
0.5975,0.10663837,0.847516718
0.6,-0.511547408,0.433315878
0.6025,-1.16773083,1.23591792
0.605,-1.51578654,1.63387917
0.6075,-1.38720175,0.999188769
0.61,-1.1872583,0.987611031
0.6125,-1.01164989,-0.0157429895
0.615,-0.108056249,-0.0144633744
0.6175,0.172843026,-0.274857727
0.62,0.776788585,-1.52879861
0.6225,1.33551329,-1.69957415
0.625,1.4745124,-1.35770892
0.6275,1.27614832,-0.661016832
0.63,1.24218967,-0.824654312
0.6325,0.785208501,0.207256641
0.635,0.216303061,0.577606791
0.6375,-0.419872625,1.11794276
0.64,-1.07976425,1.18887935
0.6425,-1.54886951,1.43322419
0.645,-1.62007522,1.91982373
0.6475,-1.25200532,1.51404993
0.65,-1.04673955,0.88829387
0.6525,-0.502730849,0.0550103046
0.655,0.289096074,0.151145118
0.6575,0.897773625,-1.46660711
0.66,1.25642719,-1.75385089
0.6625,1.53163279,-1.82093383
0.665,1.54552293,-1.55066441
0.6675,1.07647962,-0.955019802
0.67,0.756672937,-0.589352597
0.6725,0.00612909832,0.166083085
0.675,-0.557930856,1.08359687
0.6775,-0.948851833,1.10137792
0.68,-1.30762077,1.76912314
0.6825,-1.45602747,1.57104106
0.685,-1.34040446,1.60409691
0.6875,-0.873382887,0.969753532
0.69,-0.260100847,0.178259543
0.6925,0.206590964,-0.68723389
0.695,0.783741797,-1.57729553
0.6975,1.33236064,-1.7678159
0.7,1.46492828,-1.09928074
0.7025,1.44059573,-1.08571931
0.705,1.13586459,-0.926019152
0.7075,0.749629396,-0.454636632
0.71,-0.0464763981,0.264221201
0.7125,-0.638589412,1.00355171
0.715,-1.15398602,0.760883381
0.7175,-1.45628398,1.83366236
0.72,-1.40659553,0.726598191
0.7225,-1.05672745,0.953651019
0.725,-0.905043077,0.767515793
0.7275,-0.260358923,0.220832018
0.73,0.328120852,-0.941845543
0.7325,0.858174347,-0.997631587
0.735,1.29318319,-1.88567884
0.7375,1.1472759,-1.58066702
0.74,1.05677616,-0.867393564
0.7425,0.759457253,-1.28219803
0.745,0.458234897,-0.0461174597
0.7475,-0.0154203631,0.222687398
0.75,-0.592568359,1.25542799
0.7525,-1.01034204,1.03701015
0.755,-1.13392685,1.11954909
0.7575,-1.04899423,1.21469883
0.76,-0.857617634,0.712869641
0.7625,-0.303340647,0.58470464
0.765,-0.0320097172,0.203534403
0.7675,0.2769402,-0.512341486
0.77,0.650642366,-0.42015488
0.7725,0.751534354,-0.938451663
0.775,0.782080578,-1.36019657
0.7775,0.779009746,-1.01467833
0.78,0.464178547,-0.0394971512
0.7825,0.350145586,-0.234721511
0.785,0.17497822,0.40586805
0.7875,-0.241036808,0.874647115
0.79,-0.334013923,1.10249113
0.7925,-0.554557879,0.525180822
0.795,-0.590348831,0.726707926
0.7975,-0.465199737,0.459316458
0.8,-0.373072649,0.0663772074
0.8025,-0.390996931,0.107382151
0.805,-0.155320082,0.0868738711
0.8075,-0.124730195,-0.66562294
0.81,0.0733263193,-0.511498149
0.8125,0.236850622,-1.16296232
0.815,0.450704474,-0.89250202
0.8175,0.631386786,-0.575159941
0.82,0.610239258,-0.778721278
0.8225,0.602384446,-0.330408214
0.825,0.514793839,0.507805044
0.8275,0.314945807,0.113933831
0.83,0.0712596231,-0.047390171
0.8325,-0.30323178,0.378669315
0.835,-0.445849252,1.04189878
0.8375,-0.816366668,0.79437252
0.84,-1.14600381,1.41394664
0.8425,-1.03207436,0.834772771
0.845,-0.745721168,0.420679453
0.8475,-0.296660046,0.397378766
0.85,0.204998131,-0.552952257
0.8525,0.693240876,-0.233464004
0.855,1.12960728,-1.09083274
0.8575,1.30599583,-1.37528387
0.86,1.23357509,-0.627157722
0.8625,1.1631927,-0.980537275
0.865,0.49468711,-0.349558601
0.8675,-0.252323744,0.106516136
0.87,-0.684944983,0.642317175
0.8725,-1.4280495,1.19112728
0.875,-1.42874275,0.928570328
0.8775,-1.3738349,1.39185501
0.88,-1.12474448,0.604611165
0.8825,-0.560604999,0.247103499
0.885,0.125079918,-0.510930997
0.8875,0.719774091,-0.621205711
0.89,1.20676254,-1.30689954
0.8925,1.5627739,-1.46271627
0.895,1.55336984,-1.51125516
0.8975,1.06372184,-1.03245902
0.9,0.472346896,-0.314959114
0.9025,-0.213464942,-0.121016472
0.905,-0.746053715,0.711625398
0.9075,-1.01473418,1.46405881
0.91,-1.20427967,1.67908228
0.9125,-1.12743394,1.70834193
0.915,-0.88280052,0.881358596
0.9175,-0.316593369,0.704609453
0.92,0.182330089,-0.438261094
0.9225,0.274166337,-0.63781595
0.925,0.483161054,-0.880077926
0.9275,0.82660636,-1.34295965
0.93,0.744617179,-1.40858308
0.9325,0.737250949,-0.642296186
0.935,0.315162139,-0.558395244
0.9375,0.169123246,-0.461037026
0.94,0.220063602,0.43880105
0.9425,-0.224175834,0.294580351
0.945,-0.194904524,1.46642014
0.9475,-0.462646792,0.519633113
0.95,-0.352110252,0.326172005
0.9525,-0.555183839,-0.2288885
0.955,-0.679417092,-0.133262332
0.9575,-0.575241104,0.0945253704
0.96,-0.440175695,-0.06839385
0.9625,-0.35419181,0.00980915962
0.965,0.0234159185,-0.798647509
0.9675,0.262659779,-0.649744305
0.97,0.737513292,-0.596427647
0.9725,1.1080642,-0.740473013
0.975,1.18508061,-0.559879917
0.9775,1.01142555,-0.321331722
0.98,0.573654209,-0.454607697
0.9825,0.116150039,0.0648801787
0.985,-0.546737581,0.394521615
0.9875,-1.13875107,0.623837605
0.99,-1.33062652,0.596416301
0.9925,-1.59374811,1.38108269
0.995,-1.23979222,0.823235594
0.9975,-0.716219051,0.649825126
1,0.113368205,0.335678504
1.0025,0.683384233,-0.416186664
1.005,1.32525408,-1.1795548
1.0075,1.53900939,-1.20253909
1.01,1.53948374,-1.68323572
1.0125,1.14789054,-1.22904496
1.015,0.60704603,-0.69152532
1.0175,-0.0775233384,0.0393363258
1.02,-0.654029072,0.436358363
1.0225,-1.0574596,0.895166368
1.025,-1.1636222,2.00656016
1.0275,-0.949921353,1.78592943
1.03,-0.730744251,0.455568133
1.0325,-0.299395098,0.740481541
1.035,0.0827692838,0.504676365
1.0375,0.314502039,-0.451111779
1.04,0.217952592,-1.08339071
1.0425,0.557583026,-1.07459601
1.045,0.536976834,-1.05699202
1.0475,0.425995824,-0.458967419
1.05,0.273479063,0.398214098
1.0525,0.607641026,0.258112014
1.055,0.484716366,0.827612556
1.0575,0.339722703,0.918973081
1.06,0.283894056,0.800845237
1.0625,-0.170532564,0.538131084
1.065,-0.69125714,0.315711106
1.0675,-0.953431881,-0.324797727
1.07,-1.10816238,0.526585016
1.0725,-1.17167825,0.346491524
1.075,-0.838943636,-0.298321857
1.0775,-0.289143763,0.387900283
1.08,0.314300724,0.0097768449
1.0825,1.14855248,-0.441263513
1.085,1.4358366,-0.596666142
1.0875,1.63244374,-0.989911409
1.09,1.33599419,-1.10748405
1.0925,0.835517473,-0.630287139
1.095,0.116570483,-0.291493275
1.0975,-0.702467978,-0.315425329
1.1,-1.20815429,1.17373938
1.1025,-1.44249473,0.730105669
1.105,-1.10898567,1.38482344
1.1075,-0.890254346,1.34890442
1.11,-0.461811315,1.44129505
1.1125,0.180573291,0.469883643
1.115,0.429924991,-0.534292218
1.1175,0.554951426,-1.0133972
1.12,0.633873545,-0.870700527
1.1225,0.732240693,-1.25693878
1.125,0.708135365,-0.835582178
1.1275,0.358493399,-1.03161239
1.13,0.222866809,0.581490333
1.1325,0.196881023,0.436877246
1.135,0.225100326,0.391634568
1.1375,0.0370417627,0.663631125
1.14,-0.284004554,0.813623414
1.1425,-0.519758855,0.547451128
1.145,-0.941758445,1.0247823
1.1475,-0.975235065,0.59463205
1.15,-1.02348423,0.114939173
1.1525,-0.680432797,0.0704731116
1.155,-0.144475494,-0.491730634
1.1575,0.345012938,-0.37408197
1.16,1.02619175,-0.556403701
1.1625,1.50668705,-1.29898651
1.165,1.51433974,-1.31747605
1.1675,1.24823838,-0.552704678
1.17,0.634462585,-0.723873615
1.1725,-0.0975729335,-0.141232854
1.175,-0.926466043,-0.122133703
1.1775,-1.25177169,1.2300882
1.18,-1.2022226,1.08974117
1.1825,-1.16869187,1.08914964
1.185,-0.733468004,1.2109416
1.1875,-0.161811817,0.0434957821
1.19,0.0811274566,0.37090644
1.1925,0.288586785,-0.524999749
1.195,0.699720494,-1.60608786
1.1975,0.425491641,-1.32467076
1.2,0.447989383,-1.0590709
1.2025,0.371775222,-1.07332211
1.205,0.617405795,-0.63445971
1.2075,0.580256716,-0.0462375728
1.21,0.512632397,0.885283813
1.2125,0.341616246,0.346582902
1.215,0.068427191,0.494639463
1.2175,-0.501549067,0.642386044
1.22,-0.934677194,0.113296499
1.2225,-1.47431708,0.970744657
1.225,-1.42591417,0.616441183
1.2275,-1.12721856,0.42901335
1.23,-0.359313574,0.166125073
1.2325,0.489026294,0.0291633319
1.235,1.08953379,-0.703317082
1.2375,1.41002904,-1.02406348
1.24,1.57152711,-1.24309136
1.2425,1.14326044,-0.977622144
1.245,0.569670303,-1.31746624
1.2475,0.0890977853,-0.337431331
1.25,-0.660391905,0.779529976
1.2525,-0.798972971,0.682882841
1.255,-0.762672405,1.4111543
1.2575,-0.722711191,1.82487994
1.26,-0.4939538,1.21527352
1.2625,-0.21559522,0.364616267
1.265,-0.197417791,0.286690727
1.2675,-0.335256489,-0.261200427
1.27,-0.111091705,-0.997417963
1.2725,0.0396374199,-0.719324856
1.275,0.270058828,-1.46267191
1.2775,0.654199719,-0.584427331
1.28,0.970638907,-0.266123859
1.2825,1.13443946,0.512572963
1.285,1.00731969,-0.173739943
1.2875,0.58546792,-0.00874315048
1.29,-0.305082328,0.108944297
1.2925,-1.01897786,0.149766417
1.295,-1.30482834,0.230757882
1.2975,-1.57967504,1.36891331
1.3,-1.36045157,1.52867039
1.3025,-0.816973161,0.902775401
1.305,-0.162535214,0.874781569
1.3075,0.570827359,-0.199795854
1.31,0.834749185,-0.665301482
1.3125,0.897037317,-1.0800155
1.315,0.739635916,-1.41553472
1.3175,0.477283673,-1.44336391
1.32,0.42775454,-0.185588952
1.3225,0.388198796,-0.324826417
1.325,0.187617207,0.560436836
1.3275,0.151658649,1.20058433
1.33,0.208437843,0.400112743
1.3325,-0.29351476,0.291340097
1.335,-0.52935161,0.272195369
1.3375,-1.15295498,0.818189877
1.34,-1.35042477,0.552962015
1.3425,-1.06924047,0.482903298
1.345,-0.47864855,0.378719269
1.3475,-0.134752544,-0.423063192
1.35,0.89704899,-0.358096037
1.3525,1.3099335,-0.587899555
1.355,1.46170834,-0.954439932
1.3575,1.22871697,-1.31199566
1.36,0.72006068,-1.88058392
1.3625,0.277626654,-0.577225659
1.365,-0.506919755,-0.128105367
1.3675,-0.818042627,0.667869384
1.37,-0.758064979,1.07775252
1.3725,-0.698516439,1.34481951
1.375,-0.336859558,1.36575525
1.3775,-0.452969525,0.719348032
1.38,-0.261765706,-0.0722095768
1.3825,-0.483145551,-0.251920176
1.385,-0.379001818,-0.783714093
1.3875,-0.206775771,0.140691238
1.39,0.479983711,-0.646767646
1.3925,0.775580179,-0.366008139
1.395,1.36239864,-0.0413935518
1.3975,1.44388012,-0.84728999
1.4,1.0406702,-0.86199474
1.4025,0.390930992,-0.394220869
1.405,-0.271487202,-0.32196944
1.4075,-0.993312488,0.129848272
1.41,-1.45645448,1.23779943
1.4125,-1.20307065,1.41674071
1.415,-0.933739816,1.49490669
1.4175,-0.501772823,0.494063146
1.42,0.113721502,0.0590992646
1.4225,0.278749367,0.108796832
1.425,0.524168419,-0.946947257
1.4275,0.552973955,-1.04365956
1.43,0.423160612,-1.22879555
1.4325,0.52975837,-0.686256933
1.435,0.488777378,0.0358727237
1.4375,0.898049776,0.173918347
1.44,0.972429975,0.643747799
1.4425,0.583512459,0.423818196
1.445,-0.18181421,0.934116631
1.4475,-0.968008578,0.343998036
1.45,-1.36513546,0.570616132
1.4525,-1.37211075,0.476479831
1.455,-1.3082721,0.9032533
1.4575,-0.634197924,0.82695952
1.46,0.134240526,0.271765792
1.4625,0.616646016,0.00569482886
1.465,0.969022099,-0.794825702
1.4675,0.9299731,-0.78156263
1.47,0.86172127,-1.28599516
1.4725,0.436812813,-1.20261307
1.475,0.261375973,-0.922132993
1.4775,0.196070555,0.22069014
1.48,0.244807018,0.661247828
1.4825,0.258095997,1.13124062
1.485,-0.0139510389,0.671448082
1.4875,-0.537924118,0.846661124
1.49,-1.04665211,0.467630114
1.4925,-1.39281281,0.715401179
1.495,-1.16854599,0.0103324152
1.4975,-0.846061382,0.181300437
1.5,0.0125047306,-0.0689234335
1.5025,0.732440465,0.367052608
1.505,1.39791018,-0.369455593
1.5075,1.36383073,-0.685794787
1.51,1.03853837,-1.06062325
1.5125,0.597120757,-1.10440698
1.515,0.130491091,-0.806909613
1.5175,-0.297760928,-0.427335323
1.52,-0.264408441,0.157453478
1.5225,-0.191266349,1.52947033
1.525,-0.115288625,1.27917855
1.5275,-0.357926998,1.11633243
1.53,-0.917797416,0.472146759
1.5325,-1.11922284,0.235716231
1.535,-1.15467279,0.0112709072
1.5375,-0.824975088,-0.304170773
1.54,-0.0814309653,0.104548446
1.5425,0.69416224,-0.538128471
1.545,1.37718694,-0.40500486
1.5475,1.59078505,-0.523083725
1.55,1.40700554,-1.36398759
1.5525,0.420890725,-1.12923
1.555,-0.00724869005,-0.662283389
1.5575,-0.390619207,-0.497108185
1.56,-0.629131608,1.02522477
1.5625,-0.494539171,0.891809417
1.565,-0.424429763,1.74876808
1.5675,-0.623599225,1.5225357
1.57,-0.659746542,0.544077437
1.5725,-0.755432494,-0.356288537
1.575,-0.761276199,-0.470821334
1.5775,-0.548365448,-0.754018276
1.58,0.196976891,-0.91962014
1.5825,0.89468123,-0.222716552
1.585,1.56919474,-0.361795086
1.5875,1.32722123,-0.241730492
1.59,1.16463574,-0.907021007
1.5925,0.360798118,-1.23249931
1.595,-0.429825846,-0.6724171
1.5975,-0.620275993,-0.24269418
1.6,-0.821227751,0.993238316
1.6025,-0.751911124,1.30423503
1.605,-0.45182621,1.39881559
1.6075,-0.442648918,1.7428732
1.61,-0.455159103,0.246606175
1.6125,-0.566046906,-0.233174853
1.615,-0.49450276,-1.02886899
1.6175,-0.0557688971,-0.223828025
1.62,0.448288998,-0.637882628
1.6225,1.08404062,-0.40537489
1.625,1.28419539,-0.696820747
1.6275,1.49079833,-0.550248691
1.63,0.891780543,-0.420437992
1.6325,0.0821670536,-0.636400765
1.635,-0.532024867,0.159565616
1.6375,-0.966904787,0.618848652
1.64,-0.874188554,1.07442464
1.6425,-0.601794888,1.447227
1.645,-0.358565384,1.76620317
1.6475,-0.529194134,0.639591975
1.65,-0.484106209,0.0400403232
1.6525,-0.468469584,-0.858394284
1.655,-0.281472843,-0.339644276
1.6575,0.343729182,-1.02904236
1.66,0.84821547,-0.748640068
1.6625,1.5157303,-0.175722423
1.665,1.57309879,-0.342976396
1.6675,1.21683212,-0.215792129
1.67,0.493211736,-0.6392777
1.6725,-0.438493422,-0.598382184
1.675,-0.885692342,0.192318209
1.6775,-1.00585522,1.13216331
1.68,-0.84567826,1.3466818
1.6825,-0.572027339,1.881223
1.685,-0.452549343,1.2083413
1.6875,-0.468045507,0.427983282
1.69,-0.619124575,-0.713528687
1.6925,-0.538850129,-0.0206804027
1.695,-0.1653964,-1.02411802
1.6975,0.416676619,-0.97805375
1.7,1.18660832,-0.261469613
1.7025,1.50368606,-0.778675768
1.705,1.35610862,-0.643631368
1.7075,0.69887074,-1.12194401
1.71,-0.0858652788,-0.657441859
1.7125,-0.846611014,0.186541749
1.715,-0.964829734,0.729417793
1.7175,-0.889518871,1.20219415
1.72,-0.630358115,2.39893047
1.7225,-0.399072845,1.07046602
1.725,-0.513502489,0.892308869
1.7275,-0.649876197,0.064211558
1.73,-0.525266275,-1.02945985
1.7325,-0.118174046,-0.564115833
1.735,0.578614926,-0.432788648
1.7375,1.08919167,-0.532218957
1.74,1.51071485,-0.679514393
1.7425,1.28209412,0.0148554933
1.745,0.747472055,-0.882005363
1.7475,0.0707590566,-0.732594017
1.75,-0.608352571,-0.523130339
1.7525,-0.791445434,0.536052184
1.755,-0.81269818,1.35389598
1.7575,-0.364185098,1.67475948
1.76,-0.580004623,1.29570729
1.7625,-0.77034909,0.707295366
1.765,-0.80313791,0.43332921
1.7675,-0.897787852,-0.373345855
1.77,-0.334270631,-1.0038612
1.7725,0.346867614,-0.880913226
1.775,1.0245463,-0.40387262
1.7775,1.51754418,-0.678645504
1.78,1.30076728,-1.10662185
1.7825,0.938272849,-0.688497925
1.785,0.190465919,-0.699939115
1.7875,-0.34323488,-0.552236394
1.79,-0.674668216,0.0824048132
1.7925,-0.37452739,1.10748696
1.795,-0.435204301,1.33151774
1.7975,-0.54868064,1.11134319
1.8,-0.924871675,0.966675346
1.8025,-1.0407304,-0.0695152533
1.805,-0.951737548,0.0405790053
1.8075,-0.396088517,-0.599804968
1.81,0.536863086,-0.642354085
1.8125,1.21902325,0.0420346263
1.815,1.53908693,-0.648736526
1.8175,1.29637883,-1.18909383
1.82,0.572479906,-0.724167736
1.8225,0.00265931433,-0.278007149
1.825,-0.0707076194,-0.361751
1.8275,-0.101888979,0.705696775
1.83,-0.0806496259,1.07800184
1.8325,-0.29329119,1.93380943
1.835,-0.698125954,1.71699731
1.8375,-1.27764643,0.737777189
1.84,-1.49988773,0.192400337
1.8425,-1.02668785,-0.183110882
1.845,-0.228080505,0.34431023
1.8475,0.556950667,0.144343307
1.85,1.30497824,-0.0487652073
1.8525,1.28455235,-0.930936052
1.855,0.740550105,-0.994688218
1.8575,0.466967314,-1.49432602
1.86,0.22940394,-0.866797691
1.8625,0.277915664,-0.295392152
1.865,0.318209349,0.568476737
1.8675,0.112699019,1.30380784
1.87,-0.361234971,1.32825636
1.8725,-1.11724033,0.558851522
1.875,-1.52378333,0.763277418
1.8775,-1.41735762,0.509366393
1.88,-0.792684727,0.689523626
1.8825,0.0453281068,0.371713868
1.885,0.563761438,0.12933856
1.8875,0.775709984,-0.458397037
1.89,0.550586195,-1.46505874
1.8925,0.569684032,-0.698869488
1.895,0.577638773,-1.30555611
1.8975,0.678510471,-1.01289288
1.9,1.13827128,-0.197555024
1.9025,0.584795722,0.88884081
1.905,0.205844688,0.804850596
1.9075,-0.686607387,0.103259112
1.91,-1.42018753,1.06384102
1.9125,-1.41490947,0.284523834
1.915,-1.0121342,0.833747443
1.9175,-0.372921496,1.120693
1.92,-0.0132352213,0.23182199
1.9225,0.221357347,0.485708916
1.925,-0.0286193376,-0.714190726
1.9275,0.144164015,-1.08757567
1.93,0.499234671,-1.71860889
1.9325,1.15992035,-0.713780933
1.935,1.46990398,-0.0885670797
1.9375,1.27785423,0.152336206
1.94,0.579867217,0.462605943
1.9425,-0.256463097,-0.386781828
1.945,-1.08474064,-0.0160337634
1.9475,-1.14827996,0.559178775
1.95,-0.915027516,1.05963842
1.9525,-0.517768067,1.35984848
1.955,-0.398915411,1.47911213
1.9575,-0.503783482,0.374776608
1.96,-0.745424985,0.101368999
1.9625,-0.376501741,-0.980085459
1.965,0.345935995,-1.55511282
1.9675,0.983413845,-0.573503809
1.97,1.36766969,-0.189653694
1.9725,1.51189067,-0.681211425
1.975,0.845423696,-0.292749858
1.9775,0.0551555484,-0.732413788
1.98,-0.508681596,-0.146587598
1.9825,-0.415106131,0.229530345
1.985,-0.457793436,1.01487102
1.9875,-0.305076353,1.3095191
1.99,-0.673018986,1.3375461
1.9925,-1.16379944,1.01028503
1.995,-1.11279847,-0.243032404
1.9975,-0.804914186,-0.40105202
2,-0.107729539,-0.554426796
2.0025,0.843644623,0.00804477695
2.005,1.01299693,-0.632736478
2.0075,1.02050341,-0.772109048
2.01,0.712227364,-1.2109788
2.0125,0.34585839,-1.17968785
2.015,0.293288279,-1.49867094
2.0175,0.465769587,-0.463244744
2.02,0.517416163,0.99921077
2.0225,-0.0793799498,0.569202723
2.025,-0.836017799,1.45439472
2.0275,-1.37083423,1.09642701
2.03,-1.46705333,0.369704502
2.0325,-0.922222537,0.489354508
2.035,-0.270488218,0.359650254
2.0375,0.321478977,0.533328437
2.04,0.424537531,0.621624831
2.0425,0.233351381,-1.00364162
2.045,0.47098573,-1.48219894
2.0475,0.607791594,-1.98877
2.05,1.06163197,-0.92688959
2.0525,1.24819899,-0.301034596
2.055,0.753256055,1.07926891
2.0575,0.111412944,0.275897904
2.06,-0.63339527,0.288941738
2.0625,-1.31541794,0.448300954
2.065,-1.17229246,1.03270875
2.0675,-0.653170876,0.87078203
2.07,-0.253802781,1.66763712
2.0725,-0.222776556,0.70267454
2.075,-0.633005283,-0.1397465
2.0775,-0.453283588,-1.01428862
2.08,0.107345454,-1.00718346
2.0825,0.920556339,-0.66941397
2.085,1.37332732,-1.03840833
2.0875,1.53690775,-0.198153537
2.09,0.872169681,-0.355035424
2.0925,-0.0774655118,-0.64107276
2.095,-0.272535369,-0.481818114
2.0975,-0.229896204,0.0975890805
2.1,-0.302905808,1.05741943
2.1025,-0.322584702,1.13635265
2.105,-0.686387341,1.66935822
2.1075,-1.19021594,0.612860763
2.11,-1.236459,-0.434950369
2.1125,-0.722341409,-0.115515922
2.115,0.197576311,-0.172112239
2.1175,0.805482561,-0.635204408
2.12,1.04943257,-0.357327209
2.1225,0.754218371,-0.544143549
2.125,0.51822456,-1.33046039
2.1275,0.553623114,-1.0197738
2.13,0.680578735,-0.552426742
2.1325,0.647287677,-0.0504438697
2.135,0.538298006,0.636814525
2.1375,-0.378941845,1.30483238
2.14,-1.2000436,0.8524768
2.1425,-1.42182531,0.322548478
2.145,-1.24402519,0.43837742
2.1475,-0.534529692,0.190810226
2.15,-0.0173471361,0.745962405
2.1525,-0.0211257336,0.428400597
2.155,-0.0471085829,0.166300795
2.1575,0.084962958,-1.36557483
2.16,0.531904385,-1.63204441
2.1625,1.27123725,-1.66827385
2.165,1.39030153,-0.447564692
2.1675,1.2354617,-0.328038156
2.17,0.176725269,-0.711199536
2.1725,-0.650996771,-0.322775867
2.175,-0.853157527,-0.402335343
2.1775,-0.564445414,0.424488305
2.18,-0.364375439,1.21921083
2.1825,-0.519121788,1.64328869
2.185,-0.848906003,1.11935924
2.1875,-1.24521361,0.472381766
2.19,-0.866248862,-0.688391852
2.1925,-0.00202268153,-0.818054821
2.195,0.808900184,-0.543422017
2.1975,1.24708831,-0.225489626
2.2,1.06393064,-1.12761232
2.2025,0.556009305,-0.929431605
2.205,0.501971851,-1.36952175
2.2075,0.480739236,-1.0566687
2.21,0.709609419,-0.189987339
2.2125,0.242270735,0.777395752
2.215,-0.347023049,0.353952562
2.2175,-1.25087578,0.946130112
2.22,-1.51869342,0.205927615
2.2225,-1.13495713,1.07615763
2.225,-0.430689241,0.350940404
2.2275,-0.134289476,0.816648096
2.23,0.0100835782,0.136480679
2.2325,-0.118167355,-0.479004794
2.235,0.102653448,-0.562619238
2.2375,0.554589897,-1.28316736
2.24,1.29256372,-1.73996973
2.2425,1.59673954,-0.869420101
2.245,0.928396686,-0.239855751
2.2475,0.201811306,0.0213929629
2.25,-0.545172278,-0.0588826539
2.2525,-0.702907387,0.632391108
2.255,-0.527446149,0.574606948
2.2575,-0.289972295,1.02603189
2.26,-0.703424479,1.36952578
2.2625,-0.935727083,0.823814269
2.265,-1.12447596,0.597529666
2.2675,-0.541724505,-0.229971743
2.27,0.343737528,-0.69979316
2.2725,1.0517234,-0.57752445
2.275,1.01287191,-0.183441505
2.2775,0.599075637,-0.879341043
2.28,0.419225129,-0.248379804
2.2825,0.544057484,-1.14297639
2.285,0.809329985,-0.514066001
2.2875,0.857340495,0.317691999
2.29,-0.00104008937,1.33121557
2.2925,-0.748147675,0.844023611
2.295,-1.33676088,0.765682689
2.2975,-1.04254945,0.457734644
2.3,-0.683645145,0.020195384
2.3025,-0.0722794311,0.816358215
2.305,-0.0798421473,0.746421435
2.3075,-0.223627638,0.266449264
2.31,-0.232313207,-0.73328849
2.3125,0.488617515,-1.34863046
2.315,1.14513351,-0.427848545
2.3175,1.32857671,-0.754611506
2.32,1.1182548,-0.251354018
2.3225,0.27837832,-0.175489289
2.325,-0.243969109,-1.04608103
2.3275,-0.238854547,-0.291875713
2.33,-0.196336565,0.365163142
2.3325,-0.259800776,0.912701659
2.335,-0.912834423,1.64142229
2.3375,-1.31161642,1.18600159
2.34,-1.34820578,0.362842862
2.3425,-0.6803797,-0.747490947
2.345,0.32101113,0.272285312
2.3475,0.731555936,-0.595019101
2.35,0.559682353,0.0656661144
2.3525,0.397573439,-0.853249211
2.355,0.371051311,-1.33701854
2.3575,0.904475124,-0.904811069
2.36,1.12186371,-0.738972674
2.3625,1.02350425,0.825500726
2.365,0.165950226,0.0353696215
2.3675,-0.761816512,0.188496315
2.37,-1.18220869,0.051807222
2.3725,-0.870122553,0.36746227
2.375,-0.586846463,0.620673189
2.3775,-0.577392739,1.11268242
2.38,-0.84033451,1.06771731
2.3825,-0.847728135,0.841735084
2.385,-0.347126683,-0.399900346
2.3875,0.664407322,-0.755664852
2.39,1.20024255,-0.563376958
2.3925,1.24341057,-0.543099744
2.395,0.808921156,-0.366786996
2.3975,0.331939671,-0.707258454
2.4,0.155663061,-0.736831479
2.4025,0.542305601,-0.273056943
2.405,0.310382009,-0.061255391
2.4075,-0.271124954,1.39737872
2.41,-1.12511873,0.429932985
2.4125,-1.42630741,0.868440891
2.415,-1.26645625,-0.0133841828
2.4175,-0.317117204,-0.0668404805
2.42,0.0931387258,0.722790502
2.4225,-0.0574514468,0.217845381
2.425,-0.294640597,-0.690751059
2.4275,0.236037283,-1.3962884
2.43,0.840247373,-1.38405082
2.4325,1.65293163,-1.25111038
2.435,1.44373809,-0.498543816
2.4375,0.673422412,-0.0705571486
2.44,-0.0485730009,-0.537315657
2.4425,-0.240311774,-0.472462178
2.445,-0.107507661,0.351441445
2.4475,-0.350549437,0.923396439
2.45,-0.628613545,1.89117725
2.4525,-1.46361918,1.04653457
2.455,-1.35635789,1.11482122
2.4575,-0.629535433,-0.167368662
2.46,0.283975235,0.116495593
2.4625,0.594808036,-0.276076491
2.465,0.875565895,-0.524605788
2.4675,0.360948611,-0.68635425
2.47,0.445789403,-1.34371328
2.4725,1.03467828,-1.15416148
2.475,1.26892648,-0.55853737
2.4775,0.837833386,0.109168221
2.48,-0.118077026,1.12901965
2.4825,-0.832318994,1.17728776
2.485,-0.951639857,0.169996864
2.4875,-0.627438083,0.457953039
2.49,-0.63297147,0.736425526
2.4925,-0.95094005,0.994862437
2.495,-1.13179224,0.716342506
2.4975,-0.939717455,0.254905112
""",
"""Time,Input,Output
0,-0.0140323573,-0.372105124
0.0025,0.999768772,-0.276736132
0.005,1.21746355,-0.684667084
0.0075,1.1681855,0.114311826
0.01,0.533280977,0.0799395221
0.0125,0.0898857815,0.1962932
0.015,-0.573483372,1.61069049
0.0175,-0.440774563,0.570683141
0.02,0.449037581,-0.139368593
0.0225,0.951255525,-1.70977879
0.025,1.05774927,-1.48219709
0.0275,1.45688411,0.753985479
0.03,0.869132753,0.807723193
0.0325,-0.0236943297,0.655075133
0.035,-0.640507317,0.944412285
0.0375,-1.09664086,1.14093678
0.04,-0.434305815,-0.341371501
0.0425,0.275884393,-0.726630954
0.045,0.695364179,-0.395503707
0.0475,0.442078262,0.139649273
0.05,0.30319437,0.850141674
0.0525,-0.595461566,0.991392709
0.055,-1.35926973,1.02899877
0.0575,-1.5688989,1.29659721
0.06,-1.62689791,0.0625256822
0.0625,-0.461237933,-0.723443521
0.065,0.0141154687,-1.80178239
0.0675,0.540390047,-0.223234054
0.07,0.388417652,0.755982684
0.0725,-0.12204063,0.671510613
0.075,-0.916752123,0.939591987
0.0775,-0.692289343,0.48824127
0.08,-0.778622821,-0.468791718
0.0825,-0.140880282,-1.76264141
0.085,0.803375529,-1.76969706
0.0875,1.50832258,-1.67985309
0.09,1.35292083,-0.678171298
0.0925,1.11151994,-0.385063938
0.095,0.134953884,0.548031934
0.0975,-0.138742922,0.015165185
0.1,-0.60321498,-0.255465378
0.1025,-0.132628948,-1.43747797
0.105,0.762606576,-0.599644741
0.1075,0.802869955,-0.590415781
0.11,1.11230278,-0.430904874
0.1125,0.532406782,1.19807068
0.115,-0.201591795,0.803395466
0.1175,-1.13312336,1.2247718
0.12,-1.42216543,1.16238344
0.1225,-1.21398427,0.247609313
0.125,-0.884621166,-0.425465287
0.1275,0.101890963,-0.359645534
0.13,0.419449716,0.296878702
0.1325,0.275516342,0.583691114
0.135,-0.358955442,1.29767947
0.1375,-1.2133734,0.582775136
0.14,-1.06252786,0.12877853
0.1425,-0.816695186,-0.0279837532
0.145,-0.580111956,-0.702842167
0.1475,0.400034169,-1.7231803
0.15,1.37724361,-1.31829769
0.1525,1.52784613,-0.759108977
0.155,0.68585051,0.28880103
0.1575,0.124157963,-0.148810503
0.16,-0.339096098,0.593300449
0.1625,-0.327501058,-0.406394276
0.165,0.012245596,-0.979256433
0.1675,0.503003607,-1.09035793
0.17,1.40514462,-0.944001349
0.1725,1.06714827,-0.428883492
0.175,0.425681269,0.817859759
0.1775,-0.415586115,1.53294522
0.18,-0.748496611,1.36346489
0.1825,-1.21990091,0.368892166
0.185,-1.06903784,-0.231804078
0.1875,-0.411570846,-0.702971463
0.19,0.145769943,-0.156611799
0.1925,0.608548505,0.0970868526
0.195,0.317141308,0.455404707
0.1975,-0.261841147,1.87632239
0.2,-0.945720454,1.10136068
0.2025,-1.37716911,0.313436198
0.205,-0.985783444,-0.14220633
0.2075,-0.190750853,-0.798557218
0.21,0.766435347,-0.703877079
0.2125,1.18420486,-1.08802398
0.215,1.04083142,-0.538282765
0.2175,1.23100371,0.32233431
0.22,0.0796943322,0.678969196
0.2225,-0.563461066,0.169081953
0.225,-0.490716774,-0.0345815065
0.2275,0.0244199844,-0.554486374
0.23,0.837955434,-1.1486105
0.2325,1.34343006,-0.833758095
0.235,0.992087741,-0.343700012
0.2375,0.483574537,0.289279708
0.24,-0.346974012,0.840106794
0.2425,-1.074768,0.725107561
0.245,-1.39029594,1.25485544
0.2475,-0.956551693,-0.122512434
0.25,-0.767172511,-0.29120475
0.2525,0.188549788,-0.459724907
0.255,0.540668182,0.0715796512
0.2575,0.465607188,0.286853129
0.26,-0.0186172409,1.64340247
0.2625,-0.721593439,1.11226497
0.265,-0.734041639,1.17881584
0.2675,-0.815227152,-0.645041593
0.27,0.287369008,-1.34601193
0.2725,0.768696228,-1.24158201
0.275,1.25535415,-0.785653283
0.2775,1.39715144,-0.760891989
0.28,0.683258717,0.322424295
0.2825,0.143644899,0.842346897
0.285,-0.256967446,0.518377487
0.2875,-1.05825024,-0.0209206026
0.29,-0.263222277,-0.542939338
0.2925,-0.0382597932,-0.29897246
0.295,0.609889962,-1.04103808
0.2975,0.454795249,0.71665166
0.3,0.0266318023,1.14497397
0.3025,-1.05371558,1.70168566
0.305,-1.20164712,1.12888093
0.3075,-1.44271845,0.469818983
0.31,-0.886655489,-0.156460639
0.3125,-0.130062422,0.205481243
0.315,0.493200711,-1.02867372
0.3175,1.36186822,-0.674986467
0.32,0.805903749,-0.163730365
0.3225,0.581788894,0.644508801
0.325,0.05369974,0.315909181
0.3275,-0.349807799,0.0965788507
0.33,-0.373009303,-1.17461258
0.3325,0.0672176716,-1.15002255
0.335,0.745078838,-1.62099319
0.3375,1.30074625,-0.640797396
0.34,1.14187718,-0.669454369
0.3425,0.246329481,0.236709109
0.345,-0.398217813,1.32419202
0.3475,-1.32781871,0.793781281
0.35,-1.5011595,0.627286274
0.3525,-0.620685505,0.0479147346
0.355,-0.244193272,-0.294205502
0.3575,0.560759955,-0.0116958431
0.36,0.784175398,-0.229052362
0.3625,0.289654077,0.58125975
0.365,-0.190448568,1.72162717
0.3675,-0.453034316,1.38866748
0.37,-0.333499285,0.106574026
0.3725,-0.0571807631,-0.356949403
0.375,0.482436914,-1.77765047
0.3775,1.41626373,-1.22601358
0.38,1.54969805,-0.257371321
0.3825,1.38435405,-0.593643749
0.385,0.356211018,0.531667376
0.3875,-0.495913657,1.0634691
0.39,-0.891763983,0.461699896
0.3925,-0.749198246,-0.17012774
0.395,-0.422213666,-0.265824173
0.3975,-0.0832406805,-0.578477762
0.4,0.0968687712,0.338843058
0.4025,0.43808193,-0.0427618582
0.405,-0.012037063,1.40091306
0.4075,-0.968038106,2.02670202
0.41,-1.16838822,1.12186031
0.4125,-1.00498103,0.647833679
0.415,-0.455285642,-0.207544
0.4175,0.619824418,-0.198067191
0.42,1.71188294,-1.08908654
0.4225,1.71836764,-0.171259451
0.425,1.50679238,0.568269467
0.4275,0.428597934,-0.254156274
0.43,-0.338780032,0.412437563
0.4325,-0.780369561,0.176442563
0.435,-0.680305531,-0.279841502
0.4375,-0.026131352,-0.739784596
0.44,0.0396707092,-0.934826701
0.4425,0.763323232,-0.132824914
0.445,0.20714181,0.462073765
0.4475,-0.211564002,1.86834864
0.45,-1.03343679,2.11544984
0.4525,-1.29124326,1.95574322
0.455,-1.14761408,0.384129291
0.4575,0.0604168971,-0.383188039
0.46,0.515704428,-0.643961168
0.4625,1.20110321,-0.666810541
0.465,1.4210148,-0.392301859
0.4675,0.815913044,-0.269585437
0.47,0.252024569,0.850416514
0.4725,-0.433484229,0.950476715
0.475,-0.482172986,-0.471637117
0.4775,-0.11271378,-1.10220509
0.48,0.357192955,-1.14457524
0.4825,0.476621616,-1.0738942
0.485,0.523105932,0.141999278
0.4875,0.0902935425,0.809454932
0.49,-0.445834047,1.00020011
0.4925,-1.59672624,1.84387512
0.495,-1.05825134,0.645802464
0.4975,-0.863817892,0.338112733
0.5,-0.076213992,-0.183929223
0.5025,0.605843449,-0.0411950588
0.505,1.36718485,0.0966906731
0.5075,1.29945508,0.716232561
0.51,0.694575047,0.481902565
0.5125,0.212740798,-0.0954523227
0.515,-0.323939173,-0.04389112
0.5175,-0.418677404,-0.710817489
0.52,-0.344975732,-1.46301411
0.5225,0.341589526,-1.49729253
0.525,0.483325655,-0.534974988
0.5275,0.155372586,-0.000702826453
0.53,-0.0845522805,0.993253971
0.5325,-0.800588002,1.48591158
0.535,-1.6563828,1.40584756
0.5375,-1.21131703,0.764416555
0.54,-0.551077987,0.645424715
0.5425,0.478364975,0.211615894
0.545,1.15832184,-0.699862416
0.5475,1.60993789,0.101858157
0.55,1.08350173,0.38929802
0.5525,0.369333849,0.820778228
0.555,0.000472894537,-0.237414407
0.5575,-0.707873833,-0.0984310863
0.56,-0.507653304,-1.21540319
0.5625,-0.443789726,-0.86932168
0.565,0.335894299,-1.39001556
0.5675,0.552196926,-0.0713140511
0.57,0.0612076084,-0.0232569968
0.5725,-0.395298058,1.64472371
0.575,-1.07473087,1.87645894
0.5775,-1.26076988,1.10174237
0.58,-0.919383317,0.0292509157
0.5825,-0.0622702217,0.21280625
0.585,0.802809719,-0.305477915
0.5875,1.45997998,-0.223445684
0.59,1.33227612,-0.48061931
0.5925,1.09324425,0.633613622
0.595,-0.113131532,0.92478404
0.5975,-0.799741555,-0.0351930633
0.6,-0.859185822,-0.958772419
0.6025,-0.68813834,-0.947019662
0.605,-0.0983708256,-0.672398141
0.6075,0.313354076,-1.04427701
0.61,0.883950395,-0.0678648969
0.6125,-0.343725063,1.06437825
0.615,-0.26522962,1.96280944
0.6175,-0.758810061,1.07774219
0.62,-0.83042437,1.06382031
0.6225,-0.386101486,0.065728765
0.625,0.752106867,-0.854718889
0.6275,1.18535685,-1.00566004
0.63,1.2265549,-0.648936253
0.6325,1.01325993,-0.391624971
0.635,0.087560138,0.0817328584
0.6375,-0.897808728,0.861294099
0.64,-1.23556318,0.241497476
0.6425,-1.16012968,-0.614039483
0.645,-1.12234146,-1.23332671
0.6475,0.00977687986,-0.771457927
0.65,0.76872525,-0.769415932
0.6525,0.798152423,0.891476677
0.655,0.476638036,0.785352456
0.6575,-0.139709082,1.77294101
0.66,-0.470899971,0.867491349
0.6625,-0.450744429,0.149585785
0.665,0.21969261,-0.98874294
0.6675,0.757349805,-1.35985793
0.67,1.12027198,-0.887155194
0.6725,1.03535099,-1.56675266
0.675,0.583642989,0.745078745
0.6775,-0.636653304,0.907425117
0.68,-1.47654312,0.23550756
0.6825,-1.59995397,0.646795722
0.685,-0.999344193,-0.492402066
0.6875,0.0268633246,-0.924806199
0.69,0.460213021,-0.619570944
0.6925,1.36273933,-0.14693243
0.695,1.47925941,0.546923321
0.6975,0.4645051,0.935413785
0.7,0.00457176541,1.31810661
0.7025,-0.176810184,0.889691829
0.705,-0.70152191,-0.776509611
0.7075,-0.330966708,-1.3050508
0.71,0.189614693,-1.19962055
0.7125,0.63268507,-0.549668463
0.715,0.370615699,0.08242005
0.7175,-0.403516048,0.4605723
0.72,-0.701621827,0.891147227
0.7225,-0.985615732,1.62208716
0.725,-0.8887684,-0.158006561
0.7275,-0.22690635,-0.242191816
0.73,0.581445238,-0.208875384
0.7325,1.41668453,-0.382941571
0.735,1.63019736,-0.0890319059
0.7375,0.794714425,0.127697022
0.74,0.118709523,0.504465404
0.7425,-0.735270928,0.12406658
0.745,-1.37937153,0.0260213212
0.7475,-0.976110276,-0.103218842
0.75,-0.47951651,-0.910181356
0.7525,0.332683933,-0.776053651
0.755,0.935558897,-0.32207472
0.7575,0.702199837,0.589437278
0.76,0.546123833,1.36165572
0.7625,0.0370926753,1.74003323
0.765,-0.540632262,0.64471761
0.7675,-0.517333847,0.178380154
0.77,0.0379681224,-0.820522014
0.7725,0.832714553,-1.24782975
0.775,0.887149384,-0.63124094
0.7775,0.786993569,-0.727694293
0.78,-0.171963555,0.640735487
0.7825,-0.816469814,1.23832002
0.785,-1.32520889,0.763431193
0.7875,-1.09355014,0.398062233
0.79,-0.767222704,0.792943115
0.7925,0.41330934,-0.334818099
0.795,1.56546205,-0.320277139
0.7975,1.3754211,-0.0737718319
0.8,1.02372105,1.45833386
0.8025,0.20877296,1.09691428
0.805,-0.540640315,1.60263163
0.8075,-1.37407663,-0.0490325393
0.81,-0.700615221,-1.11326409
0.8125,-0.368324972,-1.70426812
0.815,-0.119380066,-0.320546114
0.8175,0.613892646,-0.742363053
0.82,0.588536622,0.52388248
0.8225,0.185251738,1.75463267
0.825,-0.485621139,1.46303977
0.8275,-0.873689084,1.24216635
0.83,-0.293716409,-0.0547485046
0.8325,0.22604044,-0.252313607
0.835,0.536591863,-1.30791216
0.8375,1.0518344,-0.73661541
0.84,0.661227774,-1.08528382
0.8425,-0.127542413,-0.0678232001
0.845,-1.17333108,0.797146398
0.8475,-1.44399988,0.280822392
0.85,-1.45973229,0.0967983162
0.8525,-0.577673599,-0.271253651
0.855,0.504183604,-0.825472372
0.8575,1.40402367,0.000680313422
0.86,1.40944782,0.587359776
0.8625,1.01672135,1.39313387
0.865,0.150095715,0.887879473
0.8675,-0.699842337,0.62802966
0.87,-0.982356819,0.0823967005
0.8725,-0.979245107,-1.76889369
0.875,-0.740905149,-1.06712282
0.8775,0.235736192,-1.03670411
0.88,0.316529747,-0.905428772
0.8825,0.368083968,0.597839939
0.885,0.151528886,1.2123175
0.8875,-0.319391177,1.73777129
0.89,-0.706517756,1.51905742
0.8925,-0.323995504,0.268457939
0.895,0.32916861,-0.684335811
0.8975,0.609899763,-1.48410949
0.9,1.05195313,-0.63281166
0.9025,0.783719202,-0.816472128
0.905,-0.230594512,-0.0829214268
0.9075,-0.672369709,0.521404354
0.91,-1.58752351,0.154513782
0.9125,-0.930454408,-0.0696401757
0.915,-0.0993918252,-0.770556618
0.9175,0.41134767,-0.801612819
0.92,1.42309271,-0.366673465
0.9225,1.38187664,0.555126874
0.925,1.18035405,0.517137533
0.9275,-0.053914808,1.56102666
0.93,-0.975376305,1.14964622
0.9325,-1.5426925,-0.300919143
0.935,-1.1905582,-0.117462181
0.9375,-0.545021671,-1.96941201
0.94,0.324289377,-0.714508301
0.9425,0.871714343,0.808911527
0.945,0.927727967,0.400058859
0.9475,0.554649214,1.22946856
0.95,-0.230368141,0.842069488
0.9525,-0.379824515,0.967739683
0.955,-0.457014265,0.0657247738
0.9575,-0.503156184,-0.918449238
0.96,0.362324154,-0.731748881
0.9625,0.463992871,-1.23985983
0.965,0.36860686,-0.430137131
0.9675,-0.236450349,0.461328533
0.97,-0.660439316,1.00620321
0.9725,-0.816016688,1.3388247
0.975,-0.883033809,0.521031324
0.9775,0.167913836,-0.475190072
0.98,0.591293271,-0.427483434
0.9825,0.759689774,-0.549334515
0.985,1.2630336,-0.62487317
0.9875,0.434029648,0.150825472
0.99,-0.26450521,0.565988278
0.9925,-1.10037861,0.850634444
0.995,-1.4585412,-0.222995313
0.9975,-1.15579244,-0.828650964
1,0.138993543,-1.06037484
1.0025,0.844145903,-0.86921021
1.005,1.3914713,0.404747057
1.0075,1.33896476,0.747207103
1.01,0.590744415,0.712067122
1.0125,-0.354755149,1.02514304
1.015,-1.20956067,0.24111547
1.0175,-1.22592459,0.122976742
1.02,-0.661070139,-1.10005662
1.0225,0.21570167,-1.57387072
1.025,0.678262137,-1.08806885
1.0275,0.886184162,0.0288146586
1.03,0.36447542,1.43769579
1.0325,0.305666656,1.45226462
1.035,-0.561590963,1.74409958
1.0375,-0.604021912,0.698854284
1.04,-0.27873236,-0.259547487
1.0425,0.0107870379,-1.46684876
1.045,0.482097052,-1.26212825
1.0475,0.208332892,-0.666286158
1.05,0.215607134,0.125697899
1.0525,-0.214053831,0.476821053
1.055,-0.415197459,0.814161753
1.0575,-0.50637887,0.216975062
1.06,-0.393136184,0.00177713318
1.0625,0.676029693,-0.624884971
1.065,0.914095534,-0.337303668
1.0675,1.2600367,0.285159281
1.07,0.743362337,0.249592939
1.0725,-0.255974124,0.285760102
1.075,-1.04988813,-0.0444190231
1.0775,-1.40018995,0.562247026
1.08,-1.05335838,-0.659488533
1.0825,-0.114167839,-0.421557446
1.085,0.862198122,-0.0911840176
1.0875,1.37100273,-0.220612888
1.09,1.3570847,0.82331613
1.0925,0.287058773,0.655733816
1.095,-0.652871801,0.920787323
1.0975,-1.32243784,1.13722167
1.1,-1.25541984,0.376023103
1.1025,-0.719619226,-1.18429964
1.105,-0.284291594,-1.31808997
1.1075,0.95810219,-1.01652976
1.11,1.52760324,0.0405646787
1.1125,1.12642067,1.36321563
1.115,0.612976867,0.67246407
1.1175,-0.700291485,1.28896366
1.12,-0.784852861,0.405310819
1.1225,-1.12323098,-0.40335627
1.125,-0.570919269,-1.27856833
1.1275,0.0534739032,-1.09454974
1.13,0.753386463,-0.447848605
1.1325,0.549376134,-0.580522703
1.135,0.317436187,0.598877425
1.1375,-0.340418225,1.49725353
1.14,-0.899310472,0.764305712
1.1425,-0.415575964,0.353061453
1.145,-0.0256996067,-0.940885341
1.1475,0.295648482,-0.711915258
1.15,0.40355082,-1.41074836
1.1525,0.293678079,-0.716642674
1.155,0.138962649,-0.143791289
1.1575,-0.359981221,0.761190289
1.16,-0.494423061,0.972819589
1.1625,-0.396625842,0.185810577
1.165,-0.150701557,-0.717437789
1.1675,0.721049769,-0.778873193
1.17,0.909668607,-0.282061242
1.1725,0.863640295,-0.184251097
1.175,0.350057042,-0.640647311
1.1775,-0.510070577,0.0445834083
1.18,-1.2278166,0.683103808
1.1825,-1.06461461,-0.44256522
1.185,-0.614496783,-0.34252242
1.1875,0.594482821,-0.479260918
1.19,1.26486127,-0.140978764
1.1925,1.37904889,-0.362022677
1.195,0.874598687,0.329237667
1.1975,0.0401377005,1.15503834
1.2,-1.12676068,1.16358436
1.2025,-1.79754135,0.449699872
1.205,-1.11416568,-0.669323552
1.2075,-0.291490859,-1.63212868
1.21,0.956392349,-0.849428867
1.2125,1.39154551,-0.478401181
1.215,1.77970199,1.20402702
1.2175,0.842610845,1.0321704
1.22,-0.401322721,1.35815842
1.2225,-1.25186998,1.14352052
1.225,-1.6153549,0.158127371
1.2275,-0.954831786,-1.77021863
1.23,0.0287164224,-1.89729122
1.2325,0.50822034,-1.13405675
1.235,1.44500627,-0.162208029
1.2375,1.11692463,1.83013289
1.24,0.686105297,1.31828178
1.2425,-0.553805092,1.32900015
1.245,-1.14987325,0.978797699
1.2475,-0.964961359,0.22837039
1.25,-0.242394998,-1.1395292
1.2525,-0.209805578,-1.85073041
1.255,0.648066381,-0.419528614
1.2575,0.948375384,-0.412724971
1.26,0.531863448,0.526810475
1.2625,0.161254163,1.65281859
1.265,-0.662404507,1.6371563
1.2675,-1.04237624,0.997663851
1.27,-0.563858593,-0.591287865
1.2725,-0.271208243,-1.84778418
1.275,0.398627131,-0.876609406
1.2775,0.483504011,-0.460862468
1.28,0.0660127717,-0.128174598
1.2825,-0.0848718282,0.735973534
1.285,-0.144100759,0.8027851
1.2875,-0.509347746,0.582025222
1.29,-0.654606569,0.338789953
1.2925,-0.236354084,-0.549273653
1.295,0.101841557,-0.867606084
1.2975,0.431927386,-0.632686052
1.3,-0.0442641052,0.242637298
1.3025,-0.192472518,0.592675102
1.305,-0.215384499,-0.144801037
1.3075,-0.373061528,0.487308861
1.31,-0.359089003,-0.162264774
1.3125,0.372596882,-0.545481507
1.315,0.485954871,-0.725501959
1.3175,0.562768604,-0.404671893
1.32,0.412589629,-0.765743321
1.3225,-0.460962526,0.290579909
1.325,-0.433785825,0.321205616
1.3275,-0.543696207,-0.345892861
1.33,-0.503260427,-0.0611457644
1.3325,0.23254622,0.170793269
1.335,0.875057088,-0.884753359
1.3375,1.0271277,0.130658385
1.34,0.357641178,0.781675519
1.3425,-0.358580369,0.466848013
1.345,-0.790745362,0.331099073
1.3475,-1.00882918,0.417786986
1.35,-0.856356611,0.218866064
1.3525,-0.114481344,-0.108705317
1.355,0.850145493,-0.509526127
1.3575,1.32665104,-0.507305711
1.36,0.692109257,0.260382822
1.3625,0.366195426,0.937319297
1.365,-0.768615298,0.801381672
1.3675,-1.24886194,0.595105927
1.37,-1.0775666,-0.618382385
1.3725,-0.591787842,-1.05600297
1.375,0.57363778,-1.44001896
1.3775,1.02991572,-0.799649844
1.38,1.26308909,0.316419625
1.3825,0.541314203,1.01843281
1.385,-0.35617974,1.4730865
1.3875,-0.78667199,0.85219078
1.39,-1.39084168,0.411831801
1.3925,-0.929932401,-1.40604677
1.395,-0.0469308897,-0.774699179
1.3975,1.01879349,-1.54679947
1.4,1.35953906,-0.869955415
1.4025,1.05602845,0.303323034
1.405,0.10991865,0.78139997
1.4075,-0.880306208,1.08958107
1.41,-1.44607376,0.559436103
1.4125,-1.30609895,-0.623657931
1.415,-0.210235446,-1.61621087
1.4175,0.427541668,-1.14880583
1.42,1.38327497,-1.05041834
1.4225,1.58496815,0.484474922
1.425,0.940491856,1.27391435
1.4275,-0.169675313,1.32778092
1.43,-1.64175232,0.981119001
1.4325,-1.49686351,0.338354531
1.435,-1.03536575,-1.18321716
1.4375,0.473674064,-1.3825713
1.44,0.845488301,-1.69261433
1.4425,1.62529484,-0.112170839
1.445,1.13901073,0.400254428
1.4475,-0.151274077,1.57093901
1.45,-1.08896624,0.719354254
1.4525,-1.50517459,0.79423075
1.455,-1.28681631,0.449286865
1.4575,-0.341594351,-1.54129697
1.46,1.02674307,-0.520778457
1.4625,1.34489711,-1.35985003
1.465,1.14541829,0.879423286
1.4675,0.474472692,1.00167384
1.47,-0.430665758,1.78204461
1.4725,-1.61867355,1.36423826
1.475,-1.09381959,-0.545913121
1.4775,-0.727517809,-0.616539941
1.48,0.0564770691,-1.67416591
1.4825,1.20774896,-0.852791055
1.485,1.52152234,-0.598307415
1.4875,0.814987281,1.30234742
1.49,-0.271533172,1.20297873
1.4925,-1.0545327,1.19527416
1.495,-1.33054754,0.167472444
1.4975,-0.787647668,-0.0753645
1.5,0.0380758824,-1.2364248
1.5025,1.22864813,-1.42359494
1.505,1.24696822,-0.926312526
1.5075,1.40478231,-0.458062991
1.51,0.15196376,0.687200886
1.5125,-0.607971526,2.00631653
1.515,-1.36157167,1.04589825
1.5175,-1.28495147,-0.0928713184
1.52,-0.403864696,-0.763838729
1.5225,0.935264676,-0.663417622
1.525,1.52574052,-0.337593888
1.5275,1.34753582,-0.359319762
1.53,0.545524736,1.2263099
1.5325,-0.367047446,0.759949507
1.535,-1.51912245,1.3251068
1.5375,-1.38508388,0.306845904
1.54,-0.584812496,-0.412162955
1.5425,0.428561909,-1.44197299
1.545,1.1938554,-1.44357593
1.5475,1.62077371,-0.227990617
1.55,0.575287829,0.74980633
1.5525,-0.370083384,1.6375115
1.555,-1.15521271,1.1925481
1.5575,-1.66996639,0.730446654
1.56,-0.871740991,0.230508023
1.5625,0.328118385,-1.42239505
1.565,1.13758605,-1.11335026
1.5675,1.52905784,-1.16601068
1.57,1.12640894,0.167576349
1.5725,-0.149279341,1.27986867
1.575,-1.46246235,1.81598732
1.5775,-1.5054886,0.651614366
1.58,-0.928887818,-0.109769584
1.5825,0.0566214248,-1.84633477
1.585,1.08714934,-1.54264632
1.5875,1.24974202,-0.749565284
1.59,1.32239198,0.346432703
1.5925,0.0712202435,0.213721947
1.595,-0.700766711,1.66579071
1.5975,-1.29753423,0.758757476
1.6,-1.44217099,-0.37885655
1.6025,-0.105589729,-1.40157692
1.605,0.406614553,-1.35402801
1.6075,1.4663226,-0.551627231
1.61,1.48937689,-0.137039383
1.6125,0.335649844,0.861305971
1.615,-0.308538279,1.49153964
1.6175,-1.3833431,1.22031847
1.62,-0.946146277,-0.321789458
1.6225,-0.484740536,-0.516563954
1.625,0.725645277,-1.08477238
1.6275,1.22818547,-1.44346768
1.63,1.03517063,-0.226408297
1.6325,0.442699813,0.709290127
1.635,-0.167375984,1.45104083
1.6375,-1.01980478,1.51124225
1.64,-1.13758435,0.715163787
1.6425,-0.445493937,-0.402476418
1.645,0.630468727,-1.13625175
1.6475,0.987174245,-1.12315176
1.65,1.34959136,-0.551323961
1.6525,0.340679117,0.899508217
1.655,-0.129749598,1.29965492
1.6575,-0.85778741,1.41461675
1.66,-1.02258028,0.45285188
1.6625,-0.566976981,-0.0193871617
1.665,-0.206743652,-1.11336869
1.6675,0.31041893,-1.21575781
1.67,0.796604179,-1.09330694
1.6725,0.494712933,0.495627114
1.675,-0.353959092,1.29420388
1.6775,-0.230708199,1.04844922
1.68,-0.667191462,0.174074374
1.6825,-0.33591827,-0.179838007
1.685,-0.0590711551,-0.926961498
1.6875,0.261429621,-0.9772642
1.69,0.425477919,-0.909053897
1.6925,0.458835392,-0.234416213
1.695,0.479844616,0.800968075
1.6975,-0.267439419,1.10143404
1.7,-0.152524685,0.292668264
1.7025,-0.481760275,-0.443057093
1.705,-0.661096207,-0.0845232535
1.7075,-0.316991938,-0.235067889
1.71,-0.0047871778,-0.406437037
1.7125,0.208211082,-0.0428878412
1.715,0.536710919,0.381345683
1.7175,0.596146892,0.176773984
1.72,0.242648396,0.866462605
1.7225,-0.531950069,0.580677904
1.725,-0.563246273,-0.366378173
1.7275,-0.780748074,-0.0844132182
1.73,-0.214884196,-0.246993177
1.7325,0.514006159,-0.492783228
1.735,0.614594408,-0.462855589
1.7375,0.687822854,-0.0367944696
1.74,0.268618738,-0.0505528717
1.7425,-0.231141743,0.617400743
1.745,-0.901829367,0.266116037
1.7475,-1.28853929,0.371539228
1.75,-0.154305523,-0.625905062
1.7525,0.184554535,-0.600067028
1.755,1.07447816,-0.894776552
1.7575,1.16994556,0.080266894
1.76,0.847100154,0.00397384215
1.7625,-0.648427521,0.853173767
1.765,-1.10247739,0.37124515
1.7675,-1.38019931,0.273229445
1.77,-0.754661965,-0.407378023
1.7725,0.285194105,-1.22626406
1.775,1.24155684,-1.27733487
1.7775,1.32611203,0.0921768715
1.78,0.796017728,0.540199346
1.7825,-0.561000801,1.11537302
1.785,-1.57057645,1.19589957
1.7875,-1.53287474,0.703441899
1.79,-0.676374873,-0.504608483
1.7925,0.439400764,-1.65195181
1.795,1.69707367,-1.96369784
1.7975,1.50290686,-1.24515788
1.8,0.522952878,0.00733718213
1.8025,-0.490298747,1.08790898
1.805,-1.32995813,1.91735723
1.8075,-1.11414843,1.10134606
1.81,-0.409543925,-0.670062744
1.8125,0.728744754,-1.87864571
1.815,1.03455926,-1.84212834
1.8175,1.17395266,0.0547137702
1.82,0.371969221,0.18697823
1.8225,-0.749694582,2.05789689
1.825,-0.720664409,1.35957176
1.8275,-0.85343422,0.831393702
1.83,-0.778840449,-0.416631617
1.8325,0.4081072,-1.06111444
1.835,0.696799441,-0.888307799
1.8375,0.818253742,-0.129597046
1.84,0.409309345,0.690135281
1.8425,0.052376885,1.20555938
1.845,-0.463472832,1.35555167
1.8475,-0.601634537,-0.441997473
1.85,-0.72640562,-1.00148909
1.8525,-0.562476946,-0.65075133
1.855,0.0140442987,-0.552062646
1.8575,0.418280585,-0.131526775
1.86,0.576142848,0.436582932
1.8625,0.484805558,1.00466701
1.865,0.338240088,0.631520057
1.8675,-0.42162457,0.418618608
1.87,-0.672627184,-0.104524781
1.8725,-0.506951115,-0.680583634
1.875,-0.617403065,-0.691141938
1.8775,0.111457854,-0.813479353
1.88,1.00061901,-0.563173046
1.8825,0.853896735,-0.162759757
1.885,0.654693051,0.153664161
1.8875,-0.420448364,0.613979776
1.89,-1.42297034,1.16515349
1.8925,-1.42790857,0.313235491
1.895,-0.723015996,-0.402854087
1.8975,0.364450136,-0.38405402
1.9,1.16046298,-0.410117122
1.9025,1.44169856,-0.628040006
1.905,0.87495568,-0.410529038
1.9075,-0.495531521,1.02430498
1.91,-1.30046573,0.587185566
1.9125,-1.73519481,1.22224776
1.915,-0.768624582,-0.82250524
1.9175,0.784612423,-0.912419059
1.92,1.16097656,-0.814666491
1.9225,1.07304843,0.129107023
1.925,0.388936258,0.525062303
1.9275,-0.707105329,0.97076313
1.93,-0.952018358,1.15107486
1.9325,-1.11442012,0.816949681
1.935,-0.405220465,-0.747473982
1.9375,0.294732116,-1.04547576
1.94,0.662158266,-1.65515452
1.9425,0.367857508,-1.10719784
1.945,-0.00451234492,0.875391674
1.9475,-0.307337438,0.820638325
1.95,-0.726140036,1.21226381
1.9525,-0.347811494,1.19432891
1.955,-0.262798569,-0.803014873
1.9575,-0.392306075,-1.07534484
1.96,-0.0615845426,-1.1003591
1.9625,0.410700566,-0.350682902
1.965,0.665522328,0.0769644903
1.9675,0.613597964,0.924080724
1.97,0.204897919,0.512205191
1.9725,-0.671189023,-0.516884617
1.975,-0.878375326,0.0928718438
1.9775,-0.934175307,-0.506139094
1.98,-0.345094816,-0.615202576
1.9825,0.524949378,-0.480178408
1.985,1.32704371,0.00254407442
1.9875,1.15519607,-0.283972521
1.99,0.404543216,0.649555388
1.9925,-0.905445596,0.878110387
1.995,-1.30824495,-0.109403501
1.9975,-1.15895035,0.0256188942
2,-0.0727644671,-0.390192473
2.0025,1.19547076,-1.01943975
2.005,1.41222534,-0.199043562
2.0075,1.10903549,-0.036051511
2.01,-0.393861696,0.438215286
2.0125,-0.921897855,1.42354867
2.015,-1.25182144,0.672630086
2.0175,-0.576169402,0.331766855
2.02,0.245626786,-1.07759941
2.0225,1.04092731,-1.13169828
2.025,0.917017571,-1.0519366
2.0275,0.759280824,0.329089263
2.03,0.00239030737,0.902938169
2.0325,-0.418769906,1.3933513
2.035,-0.384321717,1.32982897
2.0375,-0.246467121,-0.508417112
2.04,-0.0244113016,-1.17733894
2.0425,0.172020661,-1.17642505
2.045,0.286291857,-0.693463563
2.0475,0.73983814,0.258371787
2.05,0.58248721,0.976562504
2.0525,0.755283011,0.54259844
2.055,-0.324521946,0.855133185
2.0575,-0.857962309,-0.300181872
2.06,-1.07174641,-0.739616746
2.0625,-0.592333643,-0.316959128
2.065,0.754964333,0.191353574
2.0675,1.2656553,-0.0422474337
2.07,1.26644269,-0.244811052
2.0725,0.41292017,0.690986584
2.075,-0.890534451,0.980713512
2.0775,-1.30581729,0.586697658
2.08,-1.05230006,1.24472635
2.0825,-0.185323588,-0.40048588
2.085,1.04919128,-0.852380384
2.0875,1.46084291,-0.833994153
2.09,0.819225592,-0.570590033
2.0925,-0.169584595,0.403277619
2.095,-0.995676449,1.17489418
2.0975,-1.04075429,0.98204407
2.1,-0.739720394,0.349823507
2.1025,-0.160002866,-0.446105822
2.105,0.420906321,-1.36468484
2.1075,0.197394868,-1.36458422
2.11,0.470972072,0.0272904238
2.1125,0.368948652,1.18080783
2.115,-0.0305175389,0.972707378
2.1175,-0.253327616,0.602635048
2.12,-0.662191849,-0.179930297
2.1225,-0.708686883,-0.943250359
2.125,-0.511920149,-1.03720771
2.1275,0.310255956,-0.475713677
2.13,1.21896581,-0.413074654
2.1325,1.32826172,0.374389924
2.135,0.445377977,0.58515823
2.1375,-0.636999395,-0.270728
2.14,-1.30871035,0.469239349
2.1425,-1.60599384,-0.389140386
2.145,-0.19645519,0.0470639964
2.1475,0.606699802,-0.441246102
2.15,1.47325602,-1.20967062
2.1525,1.11870007,-0.911844257
2.155,-0.00243481527,0.690288497
2.1575,-0.990207069,1.01790523
2.16,-1.06369635,1.12999481
2.1625,-0.81180261,0.922369285
2.165,0.0337614825,-0.926499398
2.1675,1.00907971,-0.61946946
2.17,0.677428197,-1.20835817
2.1725,0.402695746,-0.0189325965
2.175,0.445215109,0.537396249
2.1775,0.0977289868,1.65915509
2.18,-0.164517979,1.48210206
2.1825,-0.729106561,0.139162578
2.185,-0.483133453,-0.950696913
2.1875,-0.470097025,-0.9957089
2.19,-0.117323416,-1.34866191
2.1925,1.05348792,-0.252081917
2.195,1.30910187,1.14851028
2.1975,0.733431862,1.18457975
2.2,-0.713317791,-0.140441357
2.2025,-1.57404732,0.0890581374
2.205,-0.901014537,-0.275428178
2.2075,-0.207956412,-0.14784963
2.21,1.11875028,-0.82316399
2.2125,1.36693969,-0.815610803
2.215,0.935489643,-0.12100349
2.2175,-0.246461508,-0.412517073
2.22,-0.686644096,1.0531713
2.2225,-1.38997369,1.44030263
2.225,-0.311586274,0.66332081
2.2275,0.131422991,-0.607252714
2.23,0.0972718641,-1.77565013
2.2325,0.514441452,-0.634107835
2.235,0.331971955,-0.0496908884
2.2375,0.273297223,1.89707659
2.24,0.316604266,1.27669646
2.2425,-0.249900603,1.18772095
2.245,-0.944030805,-0.639057727
2.2475,-1.09724608,-1.19178904
2.25,-0.727860464,-1.53007476
2.2525,0.563507386,0.115397792
2.255,0.972508746,0.499512262
2.2575,1.38193849,-0.0519155056
2.26,0.545139544,0.775190125
2.2625,-1.09698848,0.135144381
2.265,-1.5603075,-0.0849310797
2.2675,-0.852212837,0.225131398
2.27,-0.102317609,0.0873247393
2.2725,1.00355403,-1.35774308
2.275,1.13969539,-1.1402311
2.2775,0.628298476,-0.76348324
2.28,-0.309259523,0.416483058
2.2825,-0.689759196,0.74041603
2.285,-1.01790775,0.920252413
2.2875,-0.0746976944,0.301674684
2.29,-0.051407085,-1.3621342
2.2925,-0.113648703,-1.26813246
2.295,0.148123012,-0.883035017
2.2975,1.09397875,-0.0491152657
2.3,0.642412017,0.81487434
2.3025,0.480876423,0.925611738
2.305,-0.584200396,0.803457971
2.3075,-1.24787228,-0.27790752
2.31,-1.29342555,0.0676535006
2.3125,-0.131995164,-0.484697642
2.315,1.17481758,0.530214125
2.3175,1.60443704,-0.0777409673
2.32,0.920089019,0.146750998
2.3225,-0.237118734,0.126577795
2.325,-1.12060632,0.87372338
2.3275,-0.842681791,0.706051526
2.33,-0.413153481,0.0951386189
2.3325,0.287453614,-0.904875208
2.335,0.474239157,-1.27533982
2.3375,0.745240483,-1.60481183
2.34,0.697275781,-0.316910904
2.3425,0.221907797,0.85961723
2.345,-0.151436091,1.64075236
2.3475,-0.0939038404,0.695508326
2.35,-0.956624512,0.27277079
2.3525,-0.958514759,-0.903980061
2.355,-0.219297436,-0.872982801
2.3575,0.681683322,-0.580810052
2.36,2.06256792,0.265561979
2.3625,0.726416495,0.781242684
2.365,-0.326611779,1.10756209
2.3675,-1.16556909,0.884227316
2.37,-1.49424522,0.042966689
2.3725,-0.496767311,-0.178264442
2.375,0.309088867,-0.358221036
2.3775,0.747460164,-0.735987589
2.38,1.11276832,-0.674466408
2.3825,0.42653831,-0.72762931
2.385,-0.748720676,0.717842817
2.3875,-0.446797896,2.37970871
2.39,-0.212472708,0.896235896
2.3925,-0.509003694,-0.410518707
2.395,-0.624512011,-0.780825611
2.3975,-0.097060059,-1.34833803
2.4,0.864982988,-0.453619442
2.4025,0.890220745,0.412313404
2.405,0.911784401,0.411235166
2.4075,-0.1980893,1.32966107
2.41,-1.14236891,0.347748286
2.4125,-1.3193546,-0.354875115
2.415,-0.542647668,-0.192445877
2.4175,0.550859187,-0.170428744
2.42,1.33339589,-0.32718185
2.4225,0.883208395,-0.337326878
2.425,0.185142945,0.290587617
2.4275,-0.565904488,0.895566203
2.43,-0.84459706,1.3254785
2.4325,-0.472153149,0.98413065
2.435,-0.168368848,-0.368835032
2.4375,-0.449528497,-1.01507476
2.44,0.0548015673,-0.958039085
2.4425,0.837599192,-0.199398405
2.445,1.04763594,0.0546179372
2.4475,0.446923807,1.14839033
2.45,-0.246214702,0.918112174
2.4525,-1.27671779,-0.452185042
2.455,-1.1181913,-0.58840917
2.4575,-0.554635356,-0.583983106
2.46,1.15946566,-0.75860811
2.4625,1.4763485,-0.16704118
2.465,1.10522459,-0.143858573
2.4675,-0.216920845,-0.0496187646
2.47,-0.628664972,0.745590533
2.4725,-0.621818304,0.984617702
2.475,-0.300490273,0.368158728
2.4775,-0.366569843,-0.293261023
2.48,-0.0362250683,-1.40880898
2.4825,0.460244387,-1.17597186
2.485,0.73442129,-0.48105532
2.4875,1.21684997,0.69917269
2.49,0.37839638,1.61297455
2.4925,-0.370793123,0.953475494
2.495,-1.43898162,-0.363544925
2.4975,-1.34529255,-0.462667803
""",
"""Time,Input,Output
0,0.138386064,0.909793385
0.0025,1.33969887,0.614585381
0.005,0.960474363,-0.711529256
0.0075,0.507047787,-0.755763619
0.01,-0.745396783,0.682157888
0.0125,0.0243631092,1.59289635
0.015,1.27580462,0.646103719
0.0175,1.23550011,-0.559684137
0.02,0.268082109,-0.114693778
0.0225,-0.569866882,-0.296234382
0.025,0.233253915,1.49545272
0.0275,1.29154166,1.04127182
0.03,1.48115909,-0.936097959
0.0325,0.1313094,-1.8253697
0.035,-0.644597931,-0.256728649
0.0375,-0.232593833,1.62806874
0.04,0.459484114,0.964395262
0.0425,0.476168172,0.591405546
0.045,-0.434116868,-1.35139387
0.0475,-1.10342571,-0.123691161
0.05,-1.00398571,1.43346986
0.0525,-0.0657325571,1.17437709
0.055,0.721130382,0.330770165
0.0575,-0.0383529147,-0.171823271
0.06,-1.2389036,0.297309352
0.0625,-1.42789333,1.19660676
0.065,-0.0464337525,1.3061611
0.0675,0.986811031,0.0459584239
0.07,-0.0991248342,-0.194040509
0.0725,-1.09017624,0.109367621
0.075,-0.454667957,0.646598557
0.0775,0.685275237,0.632842068
0.08,1.15580084,-0.597197003
0.0825,0.870510309,-1.60963901
0.085,-0.546724138,-1.00761773
0.0875,-0.328146108,-0.058442222
0.09,0.810216556,1.14047298
0.0925,1.51349871,0.124222034
0.095,1.48535776,-1.0107715
0.0975,-0.384263015,-2.09660754
0.1,0.0182868267,-0.414762676
0.1025,0.838093173,-0.108731612
0.105,1.30397665,-0.438749684
0.1075,1.04608146,-1.12015565
0.11,-0.292357995,-0.511849768
0.1125,-1.05828154,0.60241618
0.115,-0.318215764,1.50436933
0.1175,0.581350589,1.17329642
0.12,0.587389497,-0.105547547
0.1225,-0.893857248,0.357738518
0.125,-1.58861463,0.967654351
0.1275,-0.190581579,1.42726936
0.13,0.191912583,1.71960435
0.1325,0.345936554,-0.298666357
0.135,-0.588781156,0.245437824
0.1375,-1.48462449,1.31820177
0.14,-0.66011436,1.79164418
0.1425,0.15760018,1.23240663
0.145,1.04262391,-0.581470623
0.1475,-0.232736762,-0.950911594
0.15,-0.813813289,0.039197139
0.1525,-0.530346073,1.15053552
0.155,1.1987559,0.710163558
0.1575,1.82718072,-0.776848132
0.16,0.652967809,-1.44565251
0.1625,-0.563382951,-0.311652889
0.165,-0.159839113,-0.319385963
0.1675,0.815117569,0.33764687
0.17,1.12977943,-1.06964903
0.1725,0.522182075,-1.66302234
0.175,-0.649866116,-0.637666769
0.1775,-1.13144249,0.0583866322
0.18,-0.0631686288,0.884545416
0.1825,0.426863657,0.178236989
0.185,0.338726452,-0.76648836
0.1875,-1.34809678,-0.75234011
0.19,-1.10861669,1.22378576
0.1925,-0.370970285,2.06329066
0.195,0.496027481,0.966677249
0.1975,0.0629005246,-0.719991794
0.2,-0.818479655,-0.312290336
0.2025,-1.09815458,1.02049108
0.205,0.081484863,1.17565375
0.2075,1.48555756,0.533502781
0.21,1.28968717,-0.442319855
0.2125,-0.185315339,-0.842656023
0.215,-0.854830986,-0.0834810078
0.2175,0.178321436,0.128887813
0.22,1.74690933,0.314957293
0.2225,1.54339947,-1.45699678
0.225,0.234072605,-1.32432342
0.2275,-0.437613045,-0.307587477
0.23,0.0787479149,0.781357658
0.2325,0.691659574,-0.235811812
0.235,0.6473287,-0.476638396
0.2375,-0.274806786,-1.2370178
0.24,-1.68345532,0.345757928
0.2425,-0.657622918,1.8253338
0.245,0.116605504,2.34049224
0.2475,-0.0482393969,0.250355501
0.25,-0.93606583,-1.09512743
0.2525,-1.4371183,0.125229764
0.255,-1.06933945,1.9713896
0.2575,0.0571505919,1.21383122
0.26,0.523074178,-0.193561574
0.2625,-0.107145319,-0.435475673
0.265,-0.973066697,-0.107969359
0.2675,-0.603045371,0.730012307
0.27,0.957970699,0.457873738
0.2725,1.27430598,-0.0718640729
0.275,0.559863049,-1.24588479
0.2775,0.14380786,-0.813614373
0.28,-0.070016236,0.169249947
0.2825,0.854377362,0.00851103664
0.285,1.03410544,-0.674299587
0.2875,0.594650692,-1.41203706
0.29,-0.51435253,-0.701412271
0.2925,-1.56890369,-0.124054854
0.295,-0.136935223,0.672349385
0.2975,0.889424073,-0.339282493
0.3,0.167771717,-0.888111512
0.3025,-0.947003301,-0.869323751
0.305,-1.58633594,0.658311585
0.3075,-0.694901717,1.38252259
0.31,0.219394554,0.205942616
0.3125,0.59343844,0.111256489
0.315,-0.818721335,0.444819724
0.3175,-0.987452789,0.534434216
0.32,-0.478962394,1.33251122
0.3225,1.12521226,0.420865896
0.325,1.55358495,-0.99639506
0.3275,0.410814752,-2.15943951
0.33,-0.0960364922,-0.21703555
0.3325,0.518026041,0.737127747
0.335,0.891779559,0.428831399
0.3375,1.57745424,-0.612207762
0.34,0.169015255,-1.60106038
0.3425,-0.746713928,-0.782029154
0.345,-0.849095438,0.729185774
0.3475,0.69277758,0.918924143
0.35,-0.12438851,-0.302141336
0.3525,-0.25282573,-0.913029518
0.355,-1.55194469,-1.01075962
0.3575,-0.953370221,0.939391834
0.36,0.0362792239,1.67729901
0.3625,0.671499107,0.322410506
0.365,-0.3411044,-0.371406966
0.3675,-0.999684615,0.696573853
0.37,-0.439525959,0.785887378
0.3725,0.573527409,1.61272757
0.375,1.63264198,0.401387727
0.3775,0.915219865,-0.471222757
0.38,-0.187530211,-0.747177059
0.3825,-0.60015537,0.420621687
0.385,0.242546145,0.0917371065
0.3875,0.773148559,-0.501856188
0.39,0.524280209,-1.13745636
0.3925,-0.941774418,-0.966256606
0.395,-1.35052764,-0.102315471
0.3975,-0.258954629,0.825564716
0.4,1.00087853,-0.527997046
0.4025,0.154468029,-0.859117641
0.405,-0.809035643,-0.0154581941
0.4075,-1.15023367,0.596593779
0.41,-0.608735762,1.95649991
0.4125,0.575797609,1.11662186
0.415,0.856013813,-0.522326227
0.4175,-0.217056853,-0.739109368
0.42,-0.327914634,0.562923716
0.4225,0.013852459,0.958986565
0.425,1.21781738,0.351519229
0.4275,1.05519702,-1.1040921
0.43,0.066912507,-1.3721371
0.4325,-0.951501465,0.215551943
0.435,-0.552134768,1.2171385
0.4375,0.196435657,-0.0390040241
0.44,0.854178886,-0.77349842
0.4425,-0.577318273,-1.24641673
0.445,-1.22259908,-0.690181291
0.4475,-0.973692593,0.865578106
0.45,-0.324746991,0.763304522
0.4525,0.366975713,-0.0527529649
0.455,-0.132349404,-0.361246721
0.4575,-1.01819536,-0.25082289
0.46,-0.379930428,1.42834568
0.4625,0.731230889,1.6250753
0.465,1.57692065,-0.058318661
0.4675,0.941860991,-0.581315047
0.47,-0.934044409,-1.04644868
0.4725,-0.504880464,0.655294793
0.475,0.297253722,1.43454929
0.4775,0.6435287,-0.626684314
0.48,0.374593555,-0.817750302
0.4825,-1.05163334,-0.685558386
0.485,-0.95628637,-0.05980968
0.4875,-0.85913017,0.0367366536
0.49,-0.0277561154,-0.107034288
0.4925,-0.178712327,-1.5711624
0.495,-0.73318567,0.0270908706
0.4975,-1.41684248,0.780801936
0.5,-0.453054269,1.07629441
0.5025,1.15257691,0.743985567
0.505,1.48292485,-0.322813482
0.5075,0.0590175372,-0.701502651
0.51,-0.787847213,0.166841443
0.5125,0.593429724,1.00299781
0.515,1.05427961,0.369669975
0.5175,1.06190607,-0.632621127
0.52,-0.299064288,-0.362007823
0.5225,-1.17568383,-1.19445983
0.525,-0.565998121,0.107662072
0.5275,0.594782079,-0.0842606006
0.53,0.523118448,-0.287436585
0.5325,-0.919925573,-1.14105597
0.535,-1.8336214,-0.257701075
0.5375,-0.635386078,1.36872952
0.54,0.606503592,1.1998367
0.5425,0.975735335,-0.204750046
0.545,0.0536714388,-0.817765253
0.5475,-0.0562616054,0.828067056
0.55,0.142900637,0.946177883
0.5525,1.25092124,1.06927845
0.555,1.23965806,-0.101277809
0.5575,0.455634817,-1.29249944
0.56,-0.792482573,-0.642310544
0.5625,-1.0778094,0.286468381
0.565,0.21921937,0.697581376
0.5675,0.589661734,-0.932786503
0.57,0.0824095095,-1.82881558
0.5725,-1.60515809,-0.457724921
0.575,-1.25172504,1.8181057
0.5775,-0.190886987,0.96845239
0.58,0.489048789,0.333017566
0.5825,0.525314103,0.196379623
0.585,-0.587479831,-0.00977613622
0.5875,-0.653248361,1.68324126
0.59,0.935253732,0.862684347
0.5925,1.46678402,0.936964347
0.595,0.559205185,-0.649319933
0.5975,-1.08371905,-0.859997411
0.6,-1.16387097,0.211569606
0.6025,-0.326609182,0.667179531
0.605,5.46686791e-05,-0.0664211806
0.6075,0.0192310577,-1.50720986
0.61,-0.916231373,-1.02088235
0.6125,-1.37803052,-0.697238019
0.615,-0.21868352,0.271048123
0.6175,0.689166083,0.462004705
0.62,0.533114638,-0.759224887
0.6225,0.126366534,-0.737282185
0.625,-0.281640082,0.641965537
0.6275,-0.210741893,0.961212496
0.63,1.52393294,0.506979133
0.6325,1.36119464,-1.15936371
0.635,-0.082445789,-0.93701631
0.6375,-1.01709849,-0.272444301
0.64,-1.17048601,-0.229977923
0.6425,-0.239663032,0.491521456
0.645,0.274741101,-0.752989179
0.6475,-0.954092717,-1.69075979
0.65,-1.03182453,-0.487920073
0.6525,-1.01102249,0.146269159
0.655,0.956590246,0.503543486
0.6575,1.01048346,0.10168704
0.66,0.543367611,-0.218266975
0.6625,-0.671153931,-0.186969078
0.665,-0.19974289,1.56618911
0.6675,0.748411969,1.13494271
0.67,1.30984992,-0.00425003614
0.6725,0.642843472,-0.942723397
0.675,-1.21998255,-0.93450255
0.6775,-1.02352072,-0.737677831
0.68,-0.215540312,-0.0561349195
0.6825,0.599874192,-1.03322
0.685,-0.229231807,-0.897379378
0.6875,-0.700341067,-0.834339296
0.69,-0.594239952,0.320256466
0.6925,0.899002988,0.964897664
0.695,1.37698793,0.18513338
0.6975,1.13491965,-0.857384416
0.7,0.214535998,0.0204946618
0.7025,-0.865367702,1.6759937
0.705,0.650559855,1.65750941
0.7075,1.09644642,0.670335506
0.71,0.521919139,-1.17462511
0.7125,-0.767798098,-1.23020725
0.715,-1.43284533,-0.22085438
0.7175,-0.711059446,-0.0631572406
0.72,0.411873914,-0.0250946322
0.7225,0.278863981,-1.37285359
0.725,-0.153039097,-0.771502729
0.7275,-0.289459098,0.671139276
0.73,0.270143093,1.10309887
0.7325,1.56450033,1.14828636
0.735,1.03577006,-0.107830973
0.7375,0.210066343,-0.436610558
0.74,-0.951300507,0.833528595
0.7425,-0.805051585,1.04332602
0.745,0.0243525081,0.848538397
0.7475,0.583190218,-1.26665782
0.75,-0.809802255,-1.17913248
0.7525,-1.64303235,-0.358290317
0.755,-1.0824315,0.710039331
0.7575,0.613940043,0.438974391
0.76,1.12107224,-0.490866132
0.7625,0.634181021,0.0568434063
0.765,-0.52194604,0.0887275151
0.7675,-0.210460225,1.58853237
0.77,0.798415246,0.826211348
0.7725,1.30717749,-0.00373469233
0.775,0.0742835295,-0.118712881
0.7775,-0.779113171,-0.567266507
0.78,-1.28377252,0.131158329
0.7825,-0.535281287,0.496503232
0.785,0.848858803,-0.763394891
0.7875,0.120184824,-1.83693735
0.79,-0.873775391,-0.57884737
0.7925,-0.521956583,1.30668179
0.795,1.103312,1.48870383
0.7975,1.54220896,0.48672999
0.8,0.755829844,-0.763387069
0.8025,0.2088858,-0.143733296
0.805,-0.913885525,1.25003107
0.8075,-0.134574125,1.27246241
0.81,0.5440045,-0.0504358171
0.8125,0.393462523,-0.414060234
0.815,-0.691798211,-1.49885929
0.8175,-1.91599359,-0.812776866
0.82,-0.844348808,1.50750223
0.8225,0.717612769,-0.0744055911
0.825,0.971256133,-0.863112363
0.8275,0.0684571666,-0.410390445
0.83,-0.486943803,0.840706882
0.8325,-0.407086314,1.65559968
0.835,1.01510765,0.498841639
0.8375,1.17294579,0.188353238
0.84,0.120275068,-1.05999178
0.8425,-1.32520213,0.0727050257
0.845,-0.570606227,0.716498896
0.8475,0.153751747,1.01642038
0.85,0.618875183,-0.709045478
0.8525,-0.0510548852,-2.27627362
0.855,-0.577676893,-0.566048863
0.8575,-0.431399682,0.917867302
0.86,1.02726092,0.990133486
0.8625,1.42775581,0.0925948807
0.865,0.934845745,-0.445683978
0.8675,-0.74507003,-0.410939813
0.87,-0.823510146,0.792406306
0.8725,0.455775931,1.05524218
0.875,0.592312785,0.158162054
0.8775,-0.257556567,-1.30209223
0.88,-0.581257805,-0.729652792
0.8825,-1.31564928,0.433031624
0.885,0.648685541,0.693830577
0.8875,1.24277281,0.227734562
0.89,0.437995706,-0.351557666
0.8925,0.0529368831,-0.521607983
0.895,-0.556024507,1.12965987
0.8975,-0.0553502581,1.50764323
0.9,0.854859387,0.99924543
0.9025,0.233773241,-0.802516353
0.905,-1.08054013,-1.55470332
0.9075,-1.10564579,0.775155465
0.91,-0.494260932,0.934454007
0.9125,0.849557597,-0.113520668
0.915,0.762446489,-0.908697066
0.9175,-0.22819869,-1.04878122
0.92,-0.479552526,0.647942583
0.9225,0.168116871,1.79765344
0.925,1.06412179,0.518682502
0.9275,1.25067145,-0.226117156
0.93,-0.593213653,-0.490528303
0.9325,-1.19853505,0.216490638
0.935,-1.10610356,0.614093041
0.9375,0.0687894239,0.0495742809
0.94,0.673344248,-1.04847244
0.9425,-0.220657526,-1.238531
0.945,-0.780170253,-0.832982597
0.9475,0.000850144465,0.361149604
0.95,0.783497,0.587388128
0.9525,1.3451407,-0.678011483
0.955,0.459828023,-0.0543794981
0.9575,-0.551812812,-0.558284794
0.96,-0.848904509,1.08730167
0.9625,0.0812420205,1.33819248
0.965,0.283511699,-0.818380847
0.9675,0.0598637617,-1.54621404
0.97,-1.43247847,-0.83683298
0.9725,-0.569228279,-0.165608629
0.975,0.464680941,1.32234455
0.9775,1.90919401,-0.741633708
0.98,0.966482353,-0.9738634
0.9825,-0.731994761,0.0576435763
0.985,-0.370350426,1.22186052
0.9875,-0.271987417,1.21124374
0.99,1.23537808,0.666528159
0.9925,0.32430913,-0.922887775
0.995,-0.932854955,-0.625837015
0.9975,-0.935911483,0.100178513
1,-0.103737991,0.316637172
1.0025,1.17231015,-0.229971162
1.005,1.10659048,-1.2808327
1.0075,-0.134864325,-0.827395417
1.01,-0.283741833,0.373849389
1.0125,-0.108057759,1.79708781
1.015,0.566382181,0.81680801
1.0175,0.311911236,-0.478632316
1.02,-0.912847265,-0.543249132
1.0225,-1.35546133,-0.0553125302
1.025,-0.162928361,0.727458624
1.0275,0.845637149,0.304059084
1.03,0.848508897,-0.741730218
1.0325,0.149962581,-0.925915483
1.035,-0.646335082,-0.497892213
1.0375,-0.15519508,1.76486707
1.04,0.827429311,0.914496732
1.0425,0.948654917,-0.181394793
1.045,-0.433526571,-0.142644868
1.0475,-1.75241611,-0.340027503
1.05,-0.757910908,0.0247403161
1.0525,0.40383523,-0.290660259
1.055,0.736208432,-0.499781443
1.0575,0.756009697,-1.43873129
1.06,-0.186436036,0.0230662541
1.0625,-0.0354870834,0.671560218
1.065,0.388087166,0.85371536
1.0675,1.21665589,0.186002108
1.07,-0.0740685994,-0.79153127
1.0725,-1.01103414,-0.277165208
1.075,-1.18518871,0.408486611
1.0775,-0.494108217,0.959108953
1.08,0.936679968,-0.32695017
1.0825,0.873989949,-1.89346068
1.085,-0.31487729,-0.656834543
1.0875,-0.472626341,0.580887569
1.09,0.37152726,0.95009125
1.0925,1.35003949,0.766298395
1.095,0.319921806,-0.148248463
1.0975,-0.862649074,-0.175876269
1.1,-1.12402344,-0.130463618
1.1025,-0.645852928,1.29354905
1.105,0.466476776,-0.0918248026
1.1075,0.691020341,-1.24599823
1.11,-0.23132871,-1.65301456
1.1125,-0.097792609,-0.418482138
1.115,0.63615978,1.05684325
1.1175,1.12949777,0.586593051
1.12,0.641477859,-0.481620993
1.1225,-0.689467071,-0.706009322
1.125,-1.71479143,0.174686624
1.1275,-1.52951038,1.79668563
1.13,0.537949292,-0.205671619
1.1325,0.882506882,-1.08663548
1.135,0.185775712,-1.60455352
1.1375,-0.499834632,-0.663649175
1.14,-0.0456930318,0.517119936
1.1425,1.31747892,0.664314976
1.145,1.03703246,-0.295713503
1.1475,-0.227099804,-0.246832119
1.15,-1.71550089,0.523446341
1.1525,-1.12522158,0.73933239
1.155,0.139071553,0.635113935
1.1575,0.755906197,-0.636227307
1.16,0.137193797,-1.67637557
1.1625,-0.674272456,-1.07485898
1.165,-0.190151411,0.452507024
1.1675,0.921976105,1.50970879
1.17,0.631345684,0.122610154
1.1725,0.0536404866,-0.43987699
1.175,-1.56067512,-0.477869632
1.1775,-1.23628145,0.4488948
1.18,-0.198025992,0.909822326
1.1825,0.937493433,0.556811968
1.185,0.629735385,-1.84347686
1.1875,-0.186519678,-1.24147675
1.19,-0.185081318,0.527621276
1.1925,0.338318265,0.721457419
1.195,1.05906717,0.589586733
1.1975,0.173077218,-1.11709491
1.2,-1.05944126,-0.623647269
1.2025,-1.3532491,0.692481026
1.205,-0.651221445,0.766372808
1.2075,0.923466529,0.061271021
1.21,1.46154829,-1.83333489
1.2125,-0.242106492,-1.29640408
1.215,-0.519826086,0.396695732
1.2175,0.370215859,0.544366512
1.22,0.675163963,0.514980002
1.2225,0.286444907,0.0186508923
1.225,-0.829120011,-0.372406114
1.2275,-1.70824957,0.582040906
1.23,-0.397169375,1.13583178
1.2325,0.830927408,-0.180643652
1.235,1.3169827,-1.11174043
1.2375,0.476076688,-1.10743651
1.24,-0.397144718,-1.09449209
1.2425,-0.172753886,0.760823679
1.245,0.540715855,1.34490481
1.2475,0.393315539,0.224103447
1.25,-0.607286645,0.0385225078
1.2525,-1.53713641,0.775992016
1.255,-0.909463487,0.773930869
1.2575,0.761449384,0.13735681
1.26,1.09980573,-1.30625538
1.2625,0.98229707,-2.15452363
1.265,-0.992373084,-0.158961508
1.2675,-0.505959404,0.855295658
1.27,0.0668411647,1.07375431
1.2725,-0.0526370617,-0.173175292
1.275,0.135412112,-0.562632371
1.2775,-1.09871284,-0.108684752
1.28,-1.04239638,0.786522027
1.2825,0.39467169,-0.0998098214
1.285,1.69074542,-0.765505367
1.2875,0.90284501,-1.69542863
1.29,-0.668363171,-0.750023671
1.2925,-0.950740377,0.492296405
1.295,-0.411206333,1.86566494
1.2975,0.326428953,1.24503278
1.3,-0.00898644991,-0.846105193
1.3025,-0.658205553,-1.05388101
1.305,-0.848989162,0.0369177568
1.3075,0.3913396,-0.471864216
1.31,1.74120547,0.171637669
1.3125,1.20192028,-1.3040114
1.315,-0.43652595,-1.17914492
1.3175,-2.03658786,0.345593662
1.32,-0.380799408,1.8085318
1.3225,0.534079963,0.423380685
1.325,0.994436834,-0.677181495
1.3275,0.0235710353,-1.53870408
1.33,-0.688765198,-0.422772703
1.3325,0.0888253227,-0.0723813949
1.335,0.905371839,0.05569057
1.3375,1.00952888,-0.556966658
1.34,-0.468602732,-0.569167656
1.3425,-1.21532542,-0.0531685472
1.345,-0.905062617,1.59137867
1.3475,0.727758459,1.27796798
1.35,1.60611208,-0.167418878
1.3525,0.903708751,-2.05969813
1.355,-0.769304977,-0.438886919
1.3575,-0.136633932,0.820176662
1.36,0.338349505,1.26367569
1.3625,0.927301666,0.184388505
1.365,-0.364096135,-0.68385913
1.3675,-1.28933007,-0.22247795
1.37,-0.729859079,0.807211702
1.3725,0.489248829,0.678076541
1.375,1.763581,-0.0966778716
1.3775,0.804198008,-1.42194312
1.38,-1.09548605,-1.21199738
1.3825,-1.2526194,0.618657803
1.385,0.19357628,1.35080419
1.3875,-0.188614616,0.670255863
1.39,0.346470774,-0.902634312
1.3925,-0.55370429,-0.350206267
1.395,-0.645577166,0.578957964
1.3975,0.466132285,0.500551403
1.4,1.78289641,0.13127645
1.4025,1.02136151,-1.60504242
1.405,-0.953648336,-0.651138917
1.4075,-1.00688171,0.205843397
1.41,-0.735161239,1.46201298
1.4125,0.802713432,1.07076333
1.415,0.203736176,-0.9277203
1.4175,0.0359245856,-1.32953736
1.42,-0.837434802,-0.00423390487
1.4225,0.501530977,-0.2776881
1.425,0.914074454,0.248460584
1.4275,0.759621974,-0.893120424
1.43,-0.788356918,-0.409605641
1.4325,-1.83664671,0.202043513
1.435,-0.702525014,1.51210173
1.4375,0.84496658,0.963059556
1.44,1.4422546,-0.847615768
1.4425,0.241513795,-0.76272793
1.445,-0.858070523,-0.948435502
1.4475,-0.670969351,0.644764364
1.45,0.130746676,-0.411137938
1.4525,0.0874502149,-0.0899643287
1.455,-0.456200689,-1.27031843
1.4575,-0.893501542,0.62448079
1.46,-0.217258481,1.05120689
1.4625,0.877785055,0.657367325
1.465,1.44527952,-1.33145457
1.4675,0.372657056,-1.85921093
1.47,-0.9441463,-1.16796597
1.4725,-1.27512132,1.14637356
1.475,-0.259523207,1.48129493
1.4775,0.880036376,0.545055095
1.48,0.846128937,-1.07272639
1.4825,-0.291419501,-0.148280493
1.485,-0.378434223,0.0647940637
1.4875,0.267762234,-0.09643974
1.49,0.864604533,-0.608393031
1.4925,-0.0294831579,-1.18918993
1.495,-1.06119893,0.122570777
1.4975,-1.5128656,1.10362606
1.5,0.0987210944,1.17101122
1.5025,0.997310231,0.352777051
1.505,1.16511655,-0.935348209
1.5075,-0.0272016929,-1.62629677
1.51,-0.85979992,-0.422621777
1.5125,-0.450857883,1.12282768
1.515,0.0471646959,0.731268103
1.5175,-0.240423712,-0.509263404
1.52,-0.836169355,-0.423085061
1.5225,-0.515026414,0.416582591
1.525,-0.224492346,0.661175618
1.5275,1.0903938,0.158774308
1.53,1.16936791,-0.289833546
1.5325,-0.238298864,-1.29644786
1.535,-1.68546563,0.21981193
1.5375,-1.06151881,1.12056581
1.54,0.492092597,1.2080862
1.5425,0.976154086,0.0221439163
1.545,0.460612461,-0.715679736
1.5475,-0.224671111,-0.739803631
1.55,-0.000910086151,0.0906159083
1.5525,0.322974961,-0.591038584
1.555,0.371299625,-0.945589328
1.5575,-0.497078075,-0.685845347
1.56,-1.6683317,-0.117144954
1.5625,-0.366897617,1.08984322
1.565,1.33502369,0.999610426
1.5675,1.11474072,-0.504209402
1.57,0.824958139,-1.89904153
1.5725,-0.888259453,-0.63488498
1.575,-1.30251203,0.903908548
1.5775,-0.1005494,1.16648565
1.58,0.637193919,0.620350977
1.5825,0.508773758,-0.57313302
1.585,-0.224926153,-0.143560459
1.5875,-0.494087935,0.522033974
1.59,0.312558674,-0.142074196
1.5925,0.697544992,-0.097584657
1.595,0.316741087,-1.25530892
1.5975,-1.44277843,-0.121664409
1.6,-0.989167573,1.56727982
1.6025,0.0937572825,0.925737144
1.605,1.36406291,0.784324681
1.6075,1.28268483,-1.73951715
1.61,-0.217602083,-1.31997736
1.6125,-1.53795391,-0.184094658
1.615,-0.356828245,0.572903278
1.6175,0.574548456,0.379960047
1.62,0.555908233,-0.25592583
1.6225,0.110522933,-0.884054267
1.625,-0.434160573,0.548311539
1.6275,0.276882613,0.610252832
1.63,1.27434437,0.60812923
1.6325,0.648538506,-1.79885465
1.635,-0.845498952,-0.837301374
1.6375,-1.49998492,0.233047798
1.64,-0.616977145,1.42399244
1.6425,1.37284256,1.45687869
1.645,1.77703988,-0.740247614
1.6475,0.634264949,-1.06966766
1.65,-1.17191204,-0.0615972313
1.6525,-1.03507752,0.530030505
1.655,0.0581892876,0.874418367
1.6575,0.387376396,0.370066065
1.66,0.0368309571,-0.420322657
1.6625,-0.537185851,0.301968856
1.665,-0.550172326,1.19597117
1.6675,0.957406349,0.691040103
1.67,0.581567701,-0.780080287
1.6725,-0.287203703,-1.19505728
1.675,-1.38037164,-0.615743928
1.6775,-0.89774426,1.63403549
1.68,0.0570849093,1.76114563
1.6825,1.85939514,0.807238336
1.685,1.10310011,-1.43771278
1.6875,-0.289988134,-0.904829742
1.69,-1.03736496,0.147648547
1.6925,-0.0994834562,0.315510797
1.695,0.627295649,0.545707365
1.6975,-1.31137061e-05,-0.218651251
1.7,-0.556973075,-0.232940851
1.7025,-0.228784533,1.63336683
1.705,0.504328844,0.311159159
1.7075,0.845768534,-0.190170687
1.71,0.100629046,-0.908243566
1.7125,-0.997848639,-1.04009819
1.715,-1.15745871,-0.359309015
1.7175,-0.0933541056,2.40240951
1.72,1.10910709,1.15528161
1.7225,0.984055769,-0.461698245
1.725,-0.0245704611,-0.919065652
1.7275,-0.964515174,0.032832223
1.73,-0.852391698,0.639907983
1.7325,0.549277368,0.0660477526
1.735,0.407658388,-0.508754802
1.7375,0.162102869,-0.15892519
1.74,-0.486113901,0.495099578
1.7425,0.0501119179,0.316063096
1.745,0.555734281,0.512735636
1.7475,0.385684853,-0.533647854
1.75,-0.353721995,-1.35069152
1.7525,-0.84724599,0.193526739
1.755,-0.438788745,1.03490239
1.7575,1.00498673,0.897824301
1.76,1.50905318,0.0301068322
1.7625,0.528547015,-0.91234017
1.765,-1.04846207,-0.464609828
1.7675,-1.18877091,0.694798771
1.77,-0.112373595,0.368978307
1.7725,0.93102666,0.340623711
1.775,0.688672624,-0.659361021
1.7775,-0.468684153,0.527171751
1.78,-0.561856254,0.514074524
1.7825,0.408288899,0.169164343
1.785,0.3346329,-0.606779293
1.7875,0.0176575639,-1.35349029
1.79,-1.02948901,-0.370972165
1.7925,-0.432258601,1.17271681
1.795,0.628660014,1.69548675
1.7975,1.4573735,0.832687601
1.8,0.572620754,-1.58265019
1.8025,-0.633682476,-0.938035155
1.805,-1.14359813,-0.0982038758
1.8075,-0.419920989,1.05694003
1.81,0.805946192,1.09703194
1.8125,1.39809556,-0.503747554
1.815,0.253275972,-0.714803966
1.8175,-0.561231462,0.43901881
1.82,-0.641037598,0.362324851
1.8225,0.221567306,-0.171893678
1.825,-0.0806483793,-1.40548137
1.8275,0.311078706,-0.375555106
1.83,-0.180546713,0.424134364
1.8325,0.619412597,1.43739568
1.835,1.09450959,0.409416519
1.8375,0.851241526,-0.860175648
1.84,-0.836900604,-1.61621377
1.8425,-1.47553085,-0.841781796
1.845,-0.65450779,0.728586419
1.8475,1.17129198,1.41945931
1.85,1.83161927,0.132397996
1.8525,0.590281994,-0.806035214
1.855,-1.01247829,-0.40965675
1.8575,-1.17173785,0.291131872
1.86,0.0277563909,0.50093513
1.8625,0.579635798,0.269031234
1.865,0.502782004,-0.583965818
1.8675,-0.572650411,0.61290007
1.87,-0.511011724,1.03785455
1.8725,0.0972599602,0.796007951
1.875,0.844826654,-0.597684003
1.8775,0.243950492,-1.62374733
1.88,-0.865641717,-0.611079192
1.8825,-0.895959379,0.646725499
1.885,0.619985288,2.22514509
1.8875,1.21819146,0.784813861
1.89,0.330521715,-1.07107036
1.8925,-0.958973215,-1.62389221
1.895,-1.49309375,0.296976671
1.8975,-0.156974878,0.896460439
1.9,1.47057278,0.564446374
1.9025,1.08574368,-0.841993048
1.905,-0.116319994,-0.721834848
1.9075,-1.07506955,0.241158692
1.91,-0.918017095,0.849374094
1.9125,0.180281998,0.313284024
1.915,0.77814776,-0.696859105
1.9175,-0.056005027,-1.11443254
1.92,-0.483510285,0.268084621
1.9225,-0.0182196717,0.492051306
1.925,0.482504163,-0.404357292
1.9275,0.639368193,-0.956872665
1.93,-0.263779047,-1.75403918
1.9325,-0.89230472,-0.308953146
1.935,0.279468553,0.898684087
1.9375,1.19541762,1.19535338
1.94,0.595651941,-0.23432402
1.9425,-0.334970302,-1.36665197
1.945,-1.32906429,-0.644068246
1.9475,-1.03062456,0.29888682
1.95,0.868506267,1.20988966
1.9525,1.34128578,0.235328774
1.955,0.601964709,-0.612463034
1.9575,-0.425457984,-0.163445957
1.96,-0.961715936,0.546756551
1.9625,-0.271208007,0.699293794
1.965,0.74085942,-0.0360925145
1.9675,0.504698971,-1.00528791
1.97,-0.0156393105,0.327082029
1.9725,-0.0625845154,1.28159692
1.975,0.375049289,0.852626726
1.9775,0.677199321,-0.156666639
1.98,-0.304844319,-1.12619595
1.9825,-1.19121358,-1.142133
1.985,-0.391757498,0.707369885
1.9875,0.647791026,1.5545391
1.99,1.55209279,0.609166811
1.9925,0.423325776,-0.101147847
1.995,-0.947985873,-1.10730956
1.9975,-1.3116899,-0.188893274
2,-0.15848987,0.516324478
2.0025,1.37736023,0.437759814
2.005,1.40958602,0.149069133
2.0075,-0.780575067,0.272992979
2.01,-1.42032124,0.546410748
2.0125,-1.10190149,0.0449020041
2.015,0.390000134,-0.305410621
2.0175,0.981139111,-1.01539757
2.02,0.325454999,-0.0932320298
2.0225,-0.635124193,0.443627041
2.025,-0.956079907,1.13428415
2.0275,0.727930086,0.885562299
2.03,0.258821342,-0.982958929
2.0325,-0.593322633,-0.927724417
2.035,-0.689353198,-0.177238454
2.0375,0.113173383,1.56951916
2.04,1.17371772,2.04644536
2.0425,0.827052933,-0.52958923
2.045,-1.00752544,-0.823883114
2.0475,-1.05772259,-1.37408916
2.05,-0.18608544,0.261904578
2.0525,0.689645191,0.726558071
2.055,1.60217809,0.0586298067
2.0575,0.545428901,-0.499715798
2.06,-1.27762478,-1.39608305
2.0625,-1.18812198,0.565313723
2.065,0.204292717,0.245771118
2.0675,1.23954026,-0.584958544
2.07,0.834330892,-0.583145985
2.0725,-0.729940397,0.888626907
2.075,-0.946741949,1.1697869
2.0775,0.0520162753,1.13603863
2.08,0.953611887,-1.20211799
2.0825,0.431569191,-1.13909638
2.085,-0.236857099,-0.599345173
2.0875,-0.504585287,0.907281003
2.09,0.316729418,1.43585922
2.0925,0.369594101,0.0664080717
2.095,0.190707534,-0.701034332
2.0975,-0.949743164,-1.55536795
2.1,-0.968087728,0.0263482587
2.1025,0.422654839,1.09206996
2.105,1.59170077,0.604022265
2.1075,0.234002945,-0.524790029
2.11,-0.93509134,-0.592765892
2.1125,-1.48287232,-0.00755717634
2.115,-0.0558553079,0.0832055601
2.1175,1.87410964,0.77883869
2.12,0.847760599,-0.034626977
2.1225,-0.60393463,-0.729779406
2.125,-0.895375903,0.486131327
2.1275,-0.704167192,0.566033126
2.13,0.907857638,-0.161789255
2.1325,1.22218922,-0.621779441
2.135,0.129487351,-1.7379734
2.1375,-0.527538281,0.684846965
2.14,-0.873291953,1.25022896
2.1425,0.725482381,0.156307173
2.145,1.30698258,-0.606390756
2.1475,0.554517165,-1.74804522
2.15,-0.298882473,0.348588728
2.1525,-0.314880989,1.18372953
2.155,0.368762608,1.29595118
2.1575,0.640051643,-0.86266069
2.16,-0.359639458,-0.806084357
2.1625,-0.827176002,-0.908292357
2.165,0.0467969534,0.627044695
2.1675,0.553469838,1.29687681
2.17,0.966938651,0.0919899444
2.1725,0.375835002,-0.485924328
2.175,-0.989084463,-0.657176338
2.1775,-0.990503942,0.688040546
2.18,0.866880329,1.56568884
2.1825,1.18771939,0.479625796
2.185,0.668604594,-0.285934588
2.1875,-0.967904599,-0.0863428381
2.19,-1.47064691,0.0566691104
2.1925,0.293453314,1.36718717
2.195,1.33065174,-0.302219004
2.1975,1.25996378,-1.03640433
2.2,-0.874010377,0.0552310557
2.2025,-1.4307815,0.231673662
2.205,-0.42744822,1.00276338
2.2075,0.424198516,0.403277831
2.21,1.06695364,-1.08986617
2.2125,-0.053867272,-0.970734019
2.215,-1.10482176,1.18992564
2.2175,-0.428703593,0.759878031
2.22,0.23054771,0.515175502
2.2225,0.81304605,-1.27996791
2.225,0.0698075201,-1.58421156
2.2275,-0.458214812,0.869249736
2.23,-0.280908473,1.17435308
2.2325,0.0752769545,2.06029471
2.235,0.08998341,-0.905754918
2.2375,-0.558496918,-1.77214687
2.24,-1.2006314,-0.633801084
2.2425,0.109067069,0.162192908
2.245,0.943575436,0.846426048
2.2475,0.927968763,-0.184318325
2.25,-0.504887009,-1.05180528
2.2525,-1.12222424,-0.13553428
2.255,-0.454608905,0.253908996
2.2575,0.864062977,0.961093948
2.26,1.05926102,0.196626802
2.2625,-0.382099628,-0.43235926
2.265,-1.21344093,-0.1065231
2.2675,-0.992930324,-0.34161558
2.27,1.12464573,-0.0211985325
2.2725,1.80764953,-0.787182131
2.275,0.664470024,-1.28483825
2.2775,-0.757651507,0.108293398
2.28,-1.3399098,0.61341128
2.2825,0.148005837,1.29324274
2.285,1.33921883,-0.455157712
2.2875,1.28713897,-1.52526352
2.29,0.159530219,-1.02820741
2.2925,-0.873678632,1.05481336
2.295,-0.347863985,1.05270142
2.2975,0.44781417,-0.356511031
2.3,1.13534752,-0.934337972
2.3025,0.19432717,-0.87527875
2.305,-0.539894821,1.11289536
2.3075,-0.136396831,2.0638109
2.31,0.343232681,1.41121608
2.3125,0.40175601,-1.0687408
2.315,-0.417939796,-1.94583221
2.3175,-0.553615305,0.297686428
2.32,-0.336160579,1.53594887
2.3225,0.939554993,0.948993331
2.325,0.395086889,-0.0874882625
2.3275,-0.62701445,-1.00872565
2.33,-0.555970425,0.216615572
2.3325,0.249099333,0.462093403
2.335,1.00702865,0.748202722
2.3375,-0.00979422461,-0.0400074174
2.34,-0.364610243,-0.89111896
2.3425,-1.32013263,0.564302539
2.345,-0.660258682,0.541635937
2.3475,1.18050655,0.345033596
2.35,1.00934095,-0.136695766
2.3525,-0.93218322,-0.938809747
2.355,-1.74018259,-0.638582223
2.3575,-1.11372935,1.05388948
2.36,0.977500175,-0.0702451339
2.3625,1.38993185,-0.65598942
2.365,0.363365228,-0.45948911
2.3675,-0.873052474,-0.258101811
2.37,-1.13154321,0.863418253
2.3725,0.412655456,0.551735891
2.375,1.66370408,-0.928771601
2.3775,1.1007082,-1.21991622
2.38,-1.13292864,-0.897711684
2.3825,-1.50726088,1.121721
2.385,0.0488422405,0.880508979
2.3875,1.12874322,-1.03558227
2.39,0.811711407,-1.74792473
2.3925,-0.137609338,-0.800040999
2.395,-1.28937764,0.994750569
2.3975,-0.538718165,1.24935729
2.4,0.449581628,0.178038413
2.4025,1.3188367,-0.708004635
2.405,0.494946606,-0.684960444
2.4075,-1.21979024,-0.171282971
2.41,-0.648976555,1.56235242
2.4125,0.133075545,1.15158562
2.415,0.167833607,-1.22524711
2.4175,-0.0493449872,-2.04854075
2.42,-0.394741196,-0.171241018
2.4225,-0.469288264,1.17011239
2.425,0.2218983,0.886322998
2.4275,0.538291005,-0.0508676069
2.43,-0.215435507,-1.20435639
2.4325,-0.62302637,0.0883888806
2.435,0.257824108,0.744009099
2.4375,0.587714756,1.16239266
2.44,0.908466704,0.508485002
2.4425,-0.721449963,-0.686202658
2.445,-0.365115847,-0.617452111
2.4475,0.0147560481,0.257557794
2.45,0.625605616,0.413220679
2.4525,0.622285545,-0.157115303
2.455,-0.786198212,-1.01272483
2.4575,-0.966635333,-0.487856174
2.46,-0.325414585,0.00792345701
2.4625,0.888959951,0.686759755
2.465,1.00013539,0.150493252
2.4675,-0.160968929,-0.615676208
2.47,-1.083042,0.560222566
2.4725,-0.807462792,0.678546721
2.475,0.915261432,1.4209495
2.4775,1.38556311,-0.756085468
2.48,0.13918802,-1.08900171
2.4825,-1.16448046,0.0154956491
2.485,-0.658713907,1.22590088
2.4875,0.197517733,0.622450598
2.49,1.51417006,-0.663546545
2.4925,1.24281146,-1.23522881
2.495,-0.996274953,-0.274934072
2.4975,-1.39288124,0.541395015
"""]
if __name__ == "__main__":
    main()
