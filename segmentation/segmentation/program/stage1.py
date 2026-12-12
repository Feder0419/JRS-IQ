"""Stage 1: from PDFs to the cluster review.

Works on the PDFs selected in the app (store/pdf_sources.json; else pdf/).
A selected PDF already processed - same name, size and modified time as
recorded in store/processed_pdfs.json - is skipped. The rest are processed
in one of two ways, chosen automatically:

Full run - no history yet (no fingerprints / page labels / reviewed clusters),
or --full:
  1. ingest.py            fingerprint + OCR every new page (incremental)
  2. bootstrap_labels.py  old cluster tags -> per-page labels, automatic fixes
  3. classify_roles.py    front / continuation / ignore + rotation per page
  4. cluster_fronts.py    cluster all fronts, OCR health check, form editions

Batch run - history found: the reviewed clusters stay as they are and the
new PDFs are added to them:
  1. ingest.py            fingerprint + OCR the new pages
  2. label_new_pages.py   the new pages start without a label
  3. classify_roles.py    their role and rotation from the labelled history
                          (nearest pages) and title OCR
  4. assign_fronts.py     new fronts join the existing cluster they match,
                          the rest form new clusters to review
A PDF whose size or date changed since it was processed is forgotten and
processed again.

Then a person reviews in the app (Form editions, Cluster review) or fills
store/front_clusters.csv, and runs stage2.py.

Usage:
    python stage1.py              # skip processed PDFs, batch or full run as needed
    python stage1.py --full       # re-cluster everything from scratch
    python stage1.py --recode     # only re-read titles after editing forms.py (no OCR)
    python stage1.py --force      # full run: overwrite front_clusters.csv even if entries can't be carried
"""
import argparse

import store
from pipeline import REVIEW_FILES, banner, require_unlocked, run

DEFAULT_K = 68  # fixed so cluster numbers and review entries stay stable


def full_run(args):
    if args.recode:
        run("ingest.py", "--recode", title="1/4 re-read form titles from cached OCR")
    else:
        run("ingest.py", *(["--workers", args.workers] if args.workers else []),
            title="1/4 fingerprint + OCR new pages")
    run("bootstrap_labels.py", title="2/4 page labels")
    run("classify_roles.py", title="3/4 page roles and rotation")
    run("cluster_fronts.py", "--k", args.k, *(["--force"] if args.force else []),
        title="4/4 cluster front pages, form editions")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recode", action="store_true",
                    help="skip OCR, only recompute title codes from the cached OCR text")
    ap.add_argument("--k", default=str(DEFAULT_K), help=f"number of front clusters (default {DEFAULT_K}, or auto)")
    ap.add_argument("--force", action="store_true", help="passed to cluster_fronts.py")
    ap.add_argument("--workers", type=int, help="OCR worker processes for ingest.py")
    ap.add_argument("--full", action="store_true", help="re-cluster everything instead of adding a batch")
    args = ap.parse_args()

    require_unlocked(*REVIEW_FILES)
    new_csv = store.FRONT_CSV.with_name("front_clusters.NEW.csv")
    before = new_csv.stat().st_mtime if new_csv.exists() else None
    sources = store.pdf_sources()
    if not sources:
        raise SystemExit("no PDFs selected - choose them in the app (Choose PDFs to process) or put them in pdf/")
    adopted = store.adopt_history()
    if adopted:
        print(f"recorded the {len(adopted)} PDF(s) already in the history as processed: {', '.join(adopted)}")
    plan = store.plan_batch(sources)
    history = store.has_history()
    print(f"selected {len(sources)} PDF(s): {len(plan['done'])} already processed (skipped), "
          f"{len(plan['new'])} new, {len(plan['changed'])} changed since processed")
    for name in plan["done"]:
        print(f"  skip     {name}")
    for name in plan["changed"]:
        print(f"  changed  {name} - its earlier pages are dropped and it is processed again")
    for name in plan["new"]:
        print(f"  new      {name}")

    if args.full or args.recode or not history:
        print("\nfull run: " + ("--full" if args.full else "--recode" if args.recode
                                else "no history yet (fingerprints, labels and reviewed clusters)"))
        full_run(args)
        store.mark_processed(list(sources), "full")
    else:
        todo = plan["new"] + plan["changed"]
        if not todo:
            banner([f"Nothing new: all {len(sources)} selected PDF(s) were processed before.",
                    "Pick other PDFs, or run stage1.py --full to redo everything."])
            return
        print(f"\nbatch run: adding {len(todo)} PDF(s) to the history")
        if plan["changed"]:
            store.forget_files(plan["changed"])
        run("ingest.py", *(["--workers", args.workers] if args.workers else []),
            title="1/4 fingerprint + OCR the new pages")
        run("label_new_pages.py", *todo, title="2/4 open labels for the new pages")
        run("classify_roles.py", title="3/4 page roles and rotation from the history")
        run("assign_fronts.py", *todo, title="4/4 file the new fronts: existing or new clusters")
        store.mark_processed(todo, "batch")

    lines = ["Stage 1 finished. Next - the review:",
             "  in the app: Form editions, then Cluster review (new clusters are under 'To do')",
             f"  or open {store.FRONT_DIR / 'index.html'}",
             f"  and fill {store.FRONT_CSV}",
             "         step 1: variants:<code> rows - yes/no, optional names (A=1,B=1,C=2)",
             "         step 2: clusters - confirmed=yes; form_code only if the suggestion is wrong",
             "  then   python stage2.py"]
    if new_csv.exists() and new_csv.stat().st_mtime != before:
        lines[1:1] = [f"!! Some earlier entries could not be carried over: the new table is {new_csv.name}.",
                      "!! Compare it with front_clusters.csv, or rerun with --force to replace it."]
    banner(lines)


if __name__ == "__main__":
    main()
