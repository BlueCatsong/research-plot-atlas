"""Run 'python examples/plot_comparisons.py' from the unpacked atlas. Synthetic data only."""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import atlas_dumbbell, atlas_radar, atlas_diverging_bar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output folder. Existing folders are protected.")
    out = parser.parse_args().out or Path("comparison_DEMO_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(exist_ok=False, parents=True)
    # The two rows follow the order in groups. Accuracy is in percent.
    examples = [
        ("A07", atlas_dumbbell, 4, "mineral", "dumbbell/04.csv", dict(groups=["Before", "After"])),
        # All radar columns are oriented scores in [0, 1]. A larger score is better.
        ("D12", atlas_radar, 6, "fusion", "radar/06.csv", dict(names=["Baseline", "Model A", "Model B"])),
        # 85 is a target in percentage units for the demo only.
        ("A09", atlas_diverging_bar, 4, "balance", "diverging_bar/04.csv", dict(reference=85)),
    ]
    for chart, module, case, palette, path, options in examples:
        fig = module.render(case, palette, source=ROOT / "data" / path, **options)
        module.save(fig, out / f"DEMO_{chart}.pdf")
        module.save(fig, out / f"DEMO_{chart}.png", dpi=450)
        plt.close(fig)
    print("DEMO", out.resolve())


if __name__ == "__main__":
    main()
