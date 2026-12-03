"""Stage 1: from PDFs to the cluster review.

Runs, in order:
  1. ingest.py            fingerprint + OCR every new page (incremental)
  2. bootstrap_labels.py  old cluster tags -> per-page labels, automatic fixes
  3. classify_roles.py    front / continuation / ignore + rotation per page
  4. cluster_fronts.py    cluster the fronts, OCR health check, form editions

Then a person reviews store/front_clusters/index.html and fills in
store/front_clusters.csv (variants rows first, then clusters), and runs
stage2.py. Rerunning stage 1 keeps everything already filled in: confirmed
labels live per page, and the review entries are carried over to the new
table (or, if they cannot be, the new table is written as
front_clusters.NEW.csv - see --force).

Usage:
    python stage1.py              # normal run (new PDFs in pdf/ are picked up)
    python stage1.py --recode     # only re-read titles after editing forms.py (no OCR)
    python stage1.py --force      # overwrite front_clusters.csv even if entries can't be carried
"""
import argparse

import store
from pipeline import REVIEW_FILES, banner, require_unlocked, run

DEFAULT_K = 68  # fixed so cluster numbers and review entries stay stable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recode", action="store_true",
                    help="skip OCR, only recompute title codes from the cached OCR text")
    ap.add_argument("--k", default=str(DEFAULT_K), help=f"number of front clusters (default {DEFAULT_K}, or auto)")
    ap.add_argument("--force", action="store_true", help="passed to cluster_fronts.py")
    ap.add_argument("--workers", type=int, help="OCR worker processes for ingest.py")
    args = ap.parse_args()

    require_unlocked(*REVIEW_FILES)
    new_csv = store.FRONT_CSV.with_name("front_clusters.NEW.csv")
    before = new_csv.stat().st_mtime if new_csv.exists() else None

    if args.recode:
        run("ingest.py", "--recode", title="1/4 re-read form titles from cached OCR")
    else:
        run("ingest.py", *(["--workers", args.workers] if args.workers else []),
            title="1/4 fingerprint + OCR new pages")
    run("bootstrap_labels.py", title="2/4 page labels")
    run("classify_roles.py", title="3/4 page roles and rotation")
    run("cluster_fronts.py", "--k", args.k, *(["--force"] if args.force else []),
        title="4/4 cluster front pages, form editions")

    lines = ["Stage 1 finished. Next - the review:",
             f"  open   {store.FRONT_DIR / 'index.html'}",
             f"  fill   {store.FRONT_CSV}",
             "         step 1: variants:<code> rows - yes/no, optional names (A=1,B=1,C=2)",
             "         step 2: clusters - confirmed=yes; form_code only if the suggestion is wrong",
             "  then   python stage2.py"]
    if new_csv.exists() and new_csv.stat().st_mtime != before:
        lines[1:1] = [f"!! Some earlier entries could not be carried over: the new table is {new_csv.name}.",
                      "!! Compare it with front_clusters.csv, or rerun with --force to replace it."]
    banner(lines)


if __name__ == "__main__":
    main()
