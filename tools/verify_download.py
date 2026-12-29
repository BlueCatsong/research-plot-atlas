"""Verify downloaded v4 ZIPs with SHA-256, optionally reading every archive member."""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {
    "Research_Plot_Template_Library_v4.0.0.zip": 5782,
    "Research_Plot_MATLAB_v4.0.0.zip": 3418,
}


def verify(path: Path, deep: bool = False) -> None:
    lines = (ROOT / "docs/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    hashes = {name: digest for digest, name in (line.split() for line in lines if line)}
    if path.name not in hashes or path.name not in COUNTS:
        raise ValueError("Unknown file name. Supply one of " + ", ".join(COUNTS))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != hashes[path.name]:
        raise ValueError(f"SHA-256 mismatch: {path.name}. Do not extract this file.")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != COUNTS[path.name] or len(names) != len(set(names)):
            raise ValueError(f"Unexpected archive directory: {path.name}")
        for name in names:
            parts = PurePosixPath(name).parts
            if not parts or parts[0] != "Research_Plot_Atlas_v4" or ".." in parts or "\\" in name:
                raise ValueError("Unexpected path in archive")
        if deep:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"CRC mismatch for {corrupt}")
    print(f"PASS  {digest}  {path.name}  ({len(names)} files)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--deep", action="store_true", help="Also read every file and verify CRCs")
    args = parser.parse_args()
    try:
        for archive in args.archives:
            verify(archive, args.deep)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
