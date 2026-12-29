"""Compile the paired plotting recipes into a new folder without touching the atlas."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from .v4 import edition


def compile_scripts(choices: list[str], output: Path) -> None:
    from .build import generate

    charts = edition.CHARTS
    keys = {item["id"].casefold(): key for key, item in charts.items()}
    keys.update({key.casefold(): key for key in charts})
    unknown = [item for item in choices if item.casefold() not in keys]
    if unknown:
        raise SystemExit(f"Unknown chart(s): {', '.join(unknown)}")
    selected = list(dict.fromkeys(keys[item.casefold()] for item in choices)) or list(charts)
    output.mkdir(parents=True, exist_ok=False)
    # The previous edition's recipes remain the source of the unchanged charts.
    for updated in (False, True):
        subset = [k for k in selected if (k in edition.SIZES) == updated]
        if not subset:
            continue
        spec = SimpleNamespace(
            OUT=edition.OUT,
            CHARTS=charts,
            HERE=edition.HERE,
            SIZES=edition.SIZES,
            prepare=edition.prepare if updated else lambda py, mt: (py, mt),
        )
        generate(subset, spec, output=output, updated=updated)

    mismatches = []
    for key in selected:
        for lang, ext in [("python", "py"), ("matlab", "m")]:
            path = Path(lang, f"atlas_{key}.{ext}")
            if (edition.OUT / path).read_bytes() != (output / path).read_bytes():
                mismatches.append(path.name)
    print(f"{len(selected) * 2} scripts generated in {output.resolve()}")
    if mismatches:
        print(f"{len(mismatches)} changed from version control:", ", ".join(mismatches))
    else:
        print("All generated scripts match the checked-in files byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("charts", nargs="*", help="IDs or slugs. Omit to rebuild all charts.")
    parser.add_argument("--out", type=Path, default=Path("build/scripts"), help="New directory only")
    args = parser.parse_args()
    compile_scripts(args.charts, args.out)
