"""Final report: accuracy figures from the answered spot check.

Runs spotcheck_report.py on the CSV exported from the spot-check page.
Without a path it takes the newest spotcheck_results*.csv from the
spot-check folder or your Downloads folder (browsers save there, and add
" (1)", " (2)" to repeated downloads - the newest one wins).

Writes ../../segmented_form/spotcheck/spotcheck_report.md and .json, then
adds the records answered wrong - and records like them - to the suspect
queue (make_suspects.py) for review.

Usage:
    python final_report.py
    python final_report.py path\\to\\spotcheck_results.csv
"""
import argparse
from pathlib import Path

import store
from pipeline import banner, run

SPOT = store.HERE.parents[1] / "segmented_form" / "spotcheck"


def find_results():
    found = []
    for d in (SPOT, Path.home() / "Downloads"):
        if d.exists():
            found += d.glob("spotcheck_results*.csv")
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", help="exported spotcheck_results.csv (default: newest found)")
    args = ap.parse_args()

    if not (SPOT / "sample.json").exists():
        raise SystemExit("!! no spot-check sample yet - run stage2.py first.")
    results = Path(args.results) if args.results else find_results()
    if results is None or not results.exists():
        raise SystemExit("!! no spotcheck_results.csv found - answer the spot-check page, press "
                         "Export CSV, and pass the file's path if it is not in Downloads.")
    print(f"using {results}")
    run("spotcheck_report.py", results, title="accuracy report")
    run("make_suspects.py", "--spotcheck", results, title="add spot-check errors and similar records to the suspect queue")
    banner(["Report written:", f"  {SPOT / 'spotcheck_report.md'}", f"  {SPOT / 'spotcheck_report.json'}"])


if __name__ == "__main__":
    main()
