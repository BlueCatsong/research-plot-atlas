"""Use 'python run_chart.py --list 放大' or 'python run_chart.py I01 --case 2 -o plot.pdf'."""
import sys
import csv
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent

def main(args):
    with (ROOT / "Scientific_Plot_Catalog_v4.csv").open(encoding="utf-8-sig", newline="") as f:
        charts = list(csv.DictReader(f))
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        print("Use --list [search], or an ID followed by --case N --palette NAME --ordered --font Arial --data input.csv -o output.pdf --dpi 450 --show")
        return 0
    if args[0] == "--list":
        terms = " ".join(args[1:]).casefold().split()
        for r in charts:
            desc = " ".join(r[k] for k in ("index", "category_cn", "chart_id", "chart_cn", "chart_en", "application", "tags", "examples"))
            if all(t in desc.casefold() for t in terms):
                print(f"{r['index']}  {r['chart_id']:<24}  {r['example_count']}  {r['chart_cn']}  {r['application']}")
        return 0
    key = args[0].strip().casefold()
    row = next((r for r in charts if key in (r["index"].casefold(), r["chart_id"])), None)
    if row is None or not re.fullmatch("[a-z][a-z0-9_]*", row["chart_id"]):
        print("未找到图形 ID，请用 python run_chart.py --list 查阅目录。", file=sys.stderr)
        return 2
    target = ROOT / "python" / ("atlas_" + row["chart_id"] + ".py")
    return subprocess.run([sys.executable, str(target), *args[1:]], check=False).returncode

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
