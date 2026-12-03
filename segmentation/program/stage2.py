"""Stage 2: from the filled-in review to split PDFs and a spot-check page.

Runs, in order:
  1. apply_cluster_labels.py  confirmed clusters -> per-page labels
  2. classify_roles.py        redo roles (picks up clusters marked
                              continuation / ignore; harmless otherwise)
  3. segment_records.py       one PDF per record -> ../../segmented_form/v2/
  4. make_spotcheck.py        stratified sample -> ../../segmented_form/spotcheck/index.html

Then a person answers every record on the spot-check page, presses
"Export CSV", and runs final_report.py.

Usage:
    python stage2.py
    python stage2.py --include-outliers   # also label clusters' far-off members
    python stage2.py --no-spotcheck       # only split the PDFs
    python stage2.py --n 150              # spot-check sample size (default 100)
"""
import argparse
import json
from pathlib import Path

import store
from pipeline import REVIEW_FILES, banner, require_unlocked, run

SEG = store.HERE.parents[1] / "segmented_form"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-outliers", action="store_true", help="passed to apply_cluster_labels.py")
    ap.add_argument("--no-spotcheck", action="store_true")
    ap.add_argument("--n", type=int, default=100, help="spot-check sample size")
    args = ap.parse_args()

    if not store.FRONT_CSV.exists():
        raise SystemExit("!! no store/front_clusters.csv yet - run stage1.py first.")
    require_unlocked(*REVIEW_FILES)
    steps = 3 if args.no_spotcheck else 4

    run("apply_cluster_labels.py", *(["--include-outliers"] if args.include_outliers else []),
        title=f"1/{steps} write confirmed clusters onto pages")
    run("classify_roles.py", title=f"2/{steps} page roles and rotation")
    run("segment_records.py", title=f"3/{steps} split into one PDF per record")
    if not args.no_spotcheck:
        run("make_spotcheck.py", "--n", args.n, title=f"4/{steps} spot-check sample")

    lines = ["Stage 2 finished.", f"  split PDFs   {SEG / 'v2'}  (manifest.csv, summary.json)"]
    summary = SEG / "v2" / "summary.json"
    if summary.exists():
        lines.append("  summary      " + json.dumps(json.loads(summary.read_text(encoding="utf-8")),
                                                    ensure_ascii=False)[:300])
    if args.no_spotcheck:
        lines.append("  (spot check skipped)")
    else:
        lines += [f"  spot check   open {SEG / 'spotcheck' / 'index.html'}",
                  "               answer every record, press Export CSV, then:",
                  "  then         python final_report.py   (finds spotcheck_results.csv in Downloads)"]
    banner(lines)


if __name__ == "__main__":
    main()
