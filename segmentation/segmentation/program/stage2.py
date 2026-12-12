"""Stage 2: from the filled-in review to split PDFs and a spot-check page.

Runs, in order:
  1. apply_cluster_labels.py  confirmed clusters (and the page review) -> per-page labels
     make_page_review.py      if clusters were marked mixed: a page-by-page
                              review of their pages. Stage 2 stops here until
                              every page is filled in (store/page_review.csv),
                              then rerun it - or pass --skip-page-review
  2. classify_roles.py        redo roles (picks up clusters marked
                              continuation / ignore; harmless otherwise)
  3. segment_records.py       one PDF per record -> ../../segmented_form/v2/
     make_suspects.py         suspect queue (store/suspects.csv): flagged records
                              and every left-out page, for review in the app
  4. make_spotcheck.py        stratified sample -> ../../segmented_form/spotcheck/index.html

Then a person answers every record on the spot-check page, presses
"Export CSV", and runs final_report.py.

Usage:
    python stage2.py
    python stage2.py --include-outliers   # also label clusters' far-off members
    python stage2.py --no-spotcheck       # only split the PDFs
    python stage2.py --n 150              # spot-check sample size (default 100)
    python stage2.py --skip-page-review   # go on although mixed-cluster pages are not reviewed
"""
import argparse
import json
from pathlib import Path

import store
from apply_cluster_labels import PAGE_REVIEW_CSV, YES, is_mixed
from pipeline import REVIEW_FILES, banner, require_unlocked, run

SEG = store.HERE.parents[1] / "segmented_form"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-outliers", action="store_true", help="passed to apply_cluster_labels.py")
    ap.add_argument("--no-spotcheck", action="store_true")
    ap.add_argument("--n", type=int, default=100, help="spot-check sample size")
    ap.add_argument("--skip-page-review", action="store_true",
                    help="continue even if pages of mixed clusters are not reviewed (they go to _needs_review)")
    args = ap.parse_args()

    if not store.FRONT_CSV.exists():
        raise SystemExit("!! no store/front_clusters.csv yet - run stage1.py first.")
    require_unlocked(*REVIEW_FILES, PAGE_REVIEW_CSV)
    steps = 3 if args.no_spotcheck else 4

    run("apply_cluster_labels.py", *(["--include-outliers"] if args.include_outliers else []),
        title=f"1/{steps} write confirmed clusters onto pages")
    if any(is_mixed(r) for r in store.read_csv(store.FRONT_CSV)):
        run("make_page_review.py", title="page-by-page review of mixed clusters")
        todo = sum(1 for r in store.read_csv(PAGE_REVIEW_CSV)
                   if (r.get("confirmed") or "").strip().lower() not in YES)
        if todo and not args.skip_page_review:
            banner([f"Stage 2 paused: {todo} pages of mixed clusters still need a decision.",
                    f"  open   {store.STORE / 'page_review' / 'index.html'}",
                    f"  fill   {PAGE_REVIEW_CSV}",
                    "         confirmed=yes accepts the guess; form_code to change it (U-1, other, ...)",
                    "  then   close Excel and run python stage2.py again",
                    "  (or    python stage2.py --skip-page-review to go on without them)"])
            return
        if todo:
            print(f"!! going on with {todo} unreviewed pages (--skip-page-review)")
    run("classify_roles.py", title=f"2/{steps} page roles and rotation")
    run("segment_records.py", title=f"3/{steps} split into one PDF per record")
    run("make_suspects.py", title="suspect queue for review")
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
