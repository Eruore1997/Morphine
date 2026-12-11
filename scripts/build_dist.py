#!/usr/bin/env python3
"""Build the distributable Morphcast zip (owner machine only).

Packages the repo into morphcast-v<version>.zip with a single `morphcast/`
root folder, EXCLUDING everything that must never leave this machine:

  - issuer/private-key.json   (the Ed25519 issuer key — lose it and anyone
                               can sign licenses; leak it and anyone can)
  - issuer/ledger.json        (who bought what)
  - *.audit.json              (usage trails)
  - .venv, __pycache__, .git, frames/, *.pyc, /tmp junk

morphcast/hf_mirror.json IS included on purpose: it is the distributed
mirror config that points buyers' installers at the owner's Hugging Face
account (official repos stay the fallback).

Usage:  python3 scripts/build_dist.py [output-dir]
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_NAMES = {"__pycache__", ".venv", ".git", ".pytest_cache", "frames"}
EXCLUDE_FILES = {
    "issuer/private-key.json",
    "issuer/ledger.json",
}
EXCLUDE_SUFFIXES = (".pyc", ".audit.json", ".log")


def excluded(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDE_NAMES for p in parts):
        return True
    if rel.as_posix() in EXCLUDE_FILES:
        return True
    return rel.name.endswith(EXCLUDE_SUFFIXES)


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "download"
    out_dir.mkdir(parents=True, exist_ok=True)

    version = "unknown"
    init = ROOT / "morphcast" / "__init__.py"
    for line in init.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            version = line.split("=", 1)[1].strip().strip('"').strip("'")
            break

    out_path = out_dir / f"morphcast-v{version}.zip"
    files: list[Path] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if excluded(rel):
            continue
        files.append(p)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            rel = p.relative_to(ROOT)
            z.write(p, f"morphcast/{rel.as_posix()}")

    # verify the archive: right layout, no secrets, everything loads
    with zipfile.ZipFile(out_path) as z:
        names = z.namelist()
        bad = [n for n in names
               if "private-key" in n or "ledger" in n or n.endswith(".audit.json")]
        assert not bad, f"SECRETS IN ZIP: {bad}"
        assert "morphcast/morphcast/__init__.py" in names, "wrong layout"
        assert "morphcast/setup.bat" in names, "setup.bat missing"
        size_mb = out_path.stat().st_size / 1e6
        print(f"built {out_path}  ({len(names)} files, {size_mb:.1f} MB, v{version})")
        print("secrets check: clean (no private key, no ledger, no audit files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
