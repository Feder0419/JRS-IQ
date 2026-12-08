"""Shared helpers for the three entry scripts (stage1.py, stage2.py,
final_report.py): run the step scripts in order and stop at the first
failure, and check the review csv is not locked by Excel before writing."""
import os
import subprocess
import sys
import time
from pathlib import Path

import store

HERE = Path(__file__).resolve().parent


def run(script, *args, title=""):
    """Run one step script with this Python; exit if it fails."""
    cmd = [sys.executable, "-W", "ignore", str(HERE / script), *map(str, args)]
    print(f"\n{'=' * 70}\n>> {title or script}\n   {script} {' '.join(map(str, args))}\n{'=' * 70}",
          flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # Chinese Windows consoles default to GBK
    rc = subprocess.call(cmd, cwd=HERE, env=env)
    if rc != 0:
        sys.exit(f"\n!! {script} failed (exit code {rc}) - fix the problem above and run again.")
    print(f"-- {script} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def require_unlocked(*paths):
    """Excel locks a csv it has open; writing it then fails half way through."""
    for p in paths:
        if not p.exists():
            continue
        try:
            with open(p, "r+b"):
                pass
        except PermissionError:
            sys.exit(f"!! {p.name} is open in another program (Excel?) - close it and run again.")


def banner(lines):
    print("\n" + "#" * 70)
    for line in lines:
        print(f"# {line}")
    print("#" * 70)


REVIEW_FILES = (store.FRONT_CSV, store.LABELS_CSV, store.ROLES_CSV)
