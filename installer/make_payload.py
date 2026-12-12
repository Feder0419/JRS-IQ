"""Pack the app into build/installer/payload.zip for JRS-IQ-Setup.exe.

Takes what git would give a teammate (tracked files plus new, not-ignored ones),
leaves out full-size scanned page images and the stray Extraction/segmentation
copy, and adds the built JRS-IQ.exe launcher and the processed-PDF registry.
Run by build_installer.bat.
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "installer"
STORE = "segmentation/segmentation/program/store"

SKIP_PARTS = ("/full/",)                           # full-size scanned page images (rendered from PDFs instead)
SKIP_PREFIX = ("Extraction/segmentation/", "build/", "logs/", "installer/", ".claude/")
SKIP_NAMES = ("front_clusters.before_",)            # local backups
EXTRA = ["JRS-IQ.exe", f"{STORE}/processed_pdfs.json"]   # gitignored but wanted


def files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
    keep = [f for f in out
            if not any(p in f for p in SKIP_PARTS) and not f.startswith(SKIP_PREFIX)
            and not any(n in Path(f).name for n in SKIP_NAMES) and (ROOT / f).is_file()]
    return sorted(set(keep + [e for e in EXTRA if (ROOT / e).is_file()]))


def main() -> None:
    if not (ROOT / "JRS-IQ.exe").is_file():
        sys.exit("JRS-IQ.exe is missing - run build_app.bat --no-shortcut first")
    OUT.mkdir(parents=True, exist_ok=True)
    names = files()
    version = datetime.now().strftime("%Y.%m.%d.%H%M")
    target = OUT / "payload.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in names:
            z.write(ROOT / name, name)
        z.writestr("installer_version.json", json.dumps({"version": version, "files": len(names)}))
    print(f"{len(names)} files -> {target} ({target.stat().st_size / 1e6:.0f} MB), version {version}")


if __name__ == "__main__":
    main()
