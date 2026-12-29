"""Install a local Codex entry pointing at this checkout. Never replace an existing entry."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def install(directory: Path, dry_run: bool = False, name: str = "paper-plot") -> None:
    if name not in ("paper-plot", "plot-atlas"):
        raise ValueError("Choose paper-plot or plot-atlas.")
    folder = directory.expanduser().resolve() / name
    entry = ROOT / "paper-plot" / "scripts" / "paper_plot.py"
    interface = ROOT / "paper-plot" if name == "paper-plot" else ROOT / ".agents" / "skills" / name
    required = [entry, entry.with_name("recommend.py"), entry.with_name("goals.json"),
                ROOT / "Research_Plot_Atlas_v4" / "data_dictionary.json",
                interface / "agents" / "openai.yaml", ROOT / "LICENSE"]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Keep this installer with the entire Research Plot Atlas checkout.")
    if any(c in str(ROOT) for c in ("\n", "\r", "`")):
        raise ValueError("The checkout path contains unsupported Markdown characters.")
    text = (ROOT / "paper-plot" / "SKILL.md").read_text(encoding="utf-8")
    text = text.replace("name: paper-plot\n", f"name: {name}\n", 1)
    old = "$pp = 'paper-plot/scripts/paper_plot.py'"
    if text.count(old) != 1:
        raise ValueError("Unknown entry template")
    target = entry.as_posix().replace("'", "''")
    text = text.replace(old, f"$pp = '{target}'")
    text = text.replace("仓库根目录（安装后以本文件所示绝对路径为准）", f"`{ROOT.as_posix()}`")
    print(f"Entry: {folder}\nPlotting script: {entry}")
    if dry_run:
        print("Preview only. Existing entry will be preserved." if folder.exists() else "Preview only.")
        return
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f"Existing entry preserved: {folder}. No changes made.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        staged = Path(scratch) / "entry"
        (staged / "agents").mkdir(parents=True)
        (staged / "SKILL.md").write_text(text, encoding="utf-8", newline="\n")
        shutil.copyfile(interface / "agents" / "openai.yaml", staged / "agents" / "openai.yaml")
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(f"Existing entry preserved: {folder}")
        staged.rename(folder)
    print(f"Installed {name}. Keep this checkout in place and start a new Codex session.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=["paper-plot", "plot-atlas"], default="paper-plot",
                        help="Use plot-atlas for the repository shortcut. paper-plot remains available.")
    parser.add_argument("--skills-dir", type=Path, default=HOME / "skills", help="Parent skills directory")
    parser.add_argument("--dry-run", action="store_true", help="Show the paths without creating files")
    args = parser.parse_args()
    try:
        install(args.skills_dir, args.dry_run, args.name)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
