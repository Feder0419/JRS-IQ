"""Batch mode, step 2: open page labels for the PDFs of a new batch.

Every page of these PDFs gets a page_labels.csv row with no role, so the next
step (classify_roles.py) decides front / continuation / ignore and rotation
from the labelled history (nearest pages) and title OCR. A label a person
already gave (source human / cluster_confirmed) is kept.

The full run labels pages from the old discovery clusters instead
(bootstrap_labels.py); new PDFs are not in those clusters.

Usage:
    python label_new_pages.py FILE.pdf [FILE.pdf ...]
"""
import argparse
from collections import Counter

import store
from bootstrap_labels import FIELDS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    files = set(args.files)

    labels = {(r["file"], int(r["page"])): r for r in store.read_csv(store.LABELS_CSV)}
    pages = [(r["file"], int(r["page"])) for r in store.read_csv(store.PAGES_CSV) if r["file"] in files]
    kept, opened = Counter(), Counter()
    for key in pages:
        old = labels.get(key)
        if old and old.get("source") in store.PROTECTED_SOURCES:
            kept[key[0]] += 1
            continue
        labels[key] = dict(file=key[0], page=key[1], role="", rotation="", form_code="", source="new",
                           tag_role="", tag_rotation="", tag_cluster="", tag_code="", note="new batch")
        opened[key[0]] += 1
    missing = files - {f for f, _ in pages}
    rows = sorted(labels.values(), key=lambda r: (r["file"], int(r["page"])))
    store.write_csv(store.LABELS_CSV, rows, FIELDS)
    print(f"{sum(opened.values())} pages of {len(opened)} PDF(s) left for classify_roles.py to decide"
          + (f"; kept {sum(kept.values())} labels a person gave" if kept else ""))
    if missing:
        print(f"not ingested (no pages in pages.csv): {', '.join(sorted(missing))}")


if __name__ == "__main__":
    main()
