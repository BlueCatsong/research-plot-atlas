"""按数据密度自动使用 I01 双窗或 I05 多源折线。直接运行即可看到示例。
python examples/plot_my_lines.py --data my.csv --out results --xlabel "Time (s)" --ylabel "Force (N)"
"""
from pathlib import Path
from tempfile import mkdtemp
import runpy
import argparse
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data/zoom_dual/02.csv")
    parser.add_argument("--out", type=Path, help="输出目录，省略时创建一个临时目录")
    parser.add_argument("--xlabel", default="Time (s)")
    parser.add_argument("--ylabel", default="Load (N)")
    parser.add_argument("--palette", default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    out = args.out or Path(mkdtemp(prefix="plot_atlas_"))
    files = [out / ("response." + ext) for ext in ("svg", "pdf", "png")]
    if any(p.exists() for p in files):
        raise FileExistsError("已有同名结果。请使用新目录。")
    data = np.loadtxt(args.data, skiprows=1, delimiter=",", ndmin=2)
    if not (2 <= data.shape[1] <= 13 and len(data) >= 2 and np.isfinite(data).all()
            and np.all(np.diff(data[:, 0]) > 0)):
        raise ValueError("请使用递增的首列和 1 至 12 路有限值。缺测数据请用 I10 或折线工作台。")
    x = data[:, 0]
    pal = args.palette or ("duo" if data.shape[1] > 9 else "balance")
    intervals = x[0] + np.ptp(x) * np.array([[.245, .395], [.66, .801]])
    # 也可改成数据单位，例如 intervals = [[2.6, 3.4], [6.6, 7.6]]
    key = "zoom_dual" if all(np.count_nonzero((x >= a) & (x <= b)) >= 2
                             for a, b in intervals) else "multi_style"
    chart = runpy.run_path(str(root / "python" / f"atlas_{key}.py"))
    f = chart["render"](2, pal, args.data, width=1.65, size=5.4, marks=10,
                        styles=["-", "--", "-.", ":"], markers="os^Dv<>phX*+",
                        fill=False, ordered=False, zoom=intervals[0], zoom2=intervals[1])
    f.axes[0].set(xlabel=args.xlabel, ylabel=args.ylabel)
    for file in files:
        chart["save"](f, file, 450)
    print(f"{key}  |  {out.resolve()}")
    if args.show:
        plt.show()
    plt.close(f)


if __name__ == "__main__":
    main()
