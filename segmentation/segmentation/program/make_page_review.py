"""Page-by-page review of the clusters marked mixed.

A cluster confirmed as "mixed" (or as a list of different forms, e.g.
"154-A, U-1A, U-1") cannot be labelled as a whole. This lists every page of
those clusters in store/page_review.csv, with a guess from the page's own
evidence (override / title OCR / an earlier decision), and renders each page
large in store/page_review/index.html.

For each row: confirmed = yes accepts the guess; write form_code to change it
(any code, e.g. U-1, or "other" for a form outside the known ones;
"continuation" / "ignore" if it is not a front page at all). A page shown upside down: change its rotation
(0 <-> 180). Rerunning keeps
what was filled in, adds pages of newly mixed clusters and drops pages of
clusters no longer mixed. apply_cluster_labels.py writes the confirmed rows
onto pages with source "human".

Usage:
    python make_page_review.py [--zoom 1.6]
"""
import argparse
import html
import shutil

import store
from apply_cluster_labels import PAGE_REVIEW_CSV, is_mixed
from PIL import Image

import lib
from stage1_discover import DocCache

FIELDS = ["file", "page", "rotation", "cluster", "guess", "guess_source", "form_code", "confirmed", "notes",
          "image"]
USER_FIELDS = ("rotation", "form_code", "confirmed", "notes")
OUT = store.STORE / "page_review"


def guess(m, lab, page):
    if lab and lab["source"] in store.TRUSTED_SOURCES and lab["form_code"]:
        return lab["form_code"], lab["source"]
    if m["known_code"]:
        return m["known_code"], m["known_source"] or "title OCR"
    code = page and page.get(f"title_code{m['rotation']}")
    return (code, "title OCR") if code else ("", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zoom", type=float, default=1.6)
    args = ap.parse_args()

    mixed = {r["cluster_id"]: r for r in store.read_csv(store.FRONT_CSV) if is_mixed(r)}
    old = {(r["file"], r["page"]): r for r in store.read_csv(PAGE_REVIEW_CSV)} if PAGE_REVIEW_CSV.exists() else {}
    labels = {(r["file"], int(r["page"])): r for r in store.read_csv(store.LABELS_CSV)}
    pages = {(r["file"], int(r["page"])): r for r in store.read_csv(store.PAGES_CSV)}
    members = sorted((m for m in store.read_csv(store.FRONT_PAGES_CSV) if m["cluster"] in mixed),
                     key=lambda m: (int(m["cluster"]), m["file"], int(m["page"])))

    rows = []
    for i, m in enumerate(members, 1):
        key = (m["file"], int(m["page"]))
        lab = labels.get(key)
        g, src = guess(m, lab, pages.get(key))
        stem = m["file"].rsplit(".", 1)[0][:40]
        row = dict(file=m["file"], page=m["page"], rotation=m["rotation"], cluster=m["cluster"], guess=g,
                   guess_source=src, form_code="", confirmed="", notes="")
        prev = old.get((m["file"], m["page"]))
        if prev:
            row.update({f: prev.get(f, "") for f in USER_FIELDS})
        elif lab and lab["source"] == "human" and lab["note"].startswith("page review"):
            # decided in an earlier review whose csv is gone - show it, don't lose it
            row.update(form_code=lab["form_code"] or lab["role"], confirmed="yes")
        # named as save_full_images names it, in the (possibly corrected) rotation
        row["image"] = f"page_review/{i:02d}_{stem}_p{int(m['page']):05d}_rot{row['rotation']}_d0.00.png"
        rows.append(row)
    store.write_csv(PAGE_REVIEW_CSV, rows, FIELDS)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    docs = DocCache(None)
    avail = set(store.known_pdfs())
    try:
        for r in rows:
            if r["file"] not in avail:  # outside the GUI's PDF selection - no image
                continue
            img = Image.fromarray(lib.render_gray(docs.get(r["file"]), int(r["page"]) - 1, zoom=args.zoom))
            if int(r["rotation"]):
                img = img.rotate(int(r["rotation"]), expand=True)
            img.save(store.STORE / r["image"])
    finally:
        docs.close_all()

    esc = html.escape
    parts = []
    last = None
    for i, r in enumerate(rows, 1):
        if r["cluster"] != last:
            last = r["cluster"]
            c = mixed[last]
            parts.append(f"<h2>cluster {esc(last)} - you wrote: {esc(c.get('form_code') or 'mixed')}</h2>")
        done = (r["confirmed"] or "").strip()
        state = (f"<span class='done'>done: {esc(r['form_code'] or r['guess'])}</span>" if done
                 else "<span class='todo'>to do</span>")
        img = r["image"].split("/", 1)[1]
        parts.append(f"<section><h3>row {i + 1} in the csv &middot; {esc(r['file'])} p{esc(r['page'])} "
                     f"&middot; guess: <b>{esc(r['guess'] or '-')}</b> <small>({esc(r['guess_source'] or 'no evidence')})"
                     f"</small> &middot; {state}</h3><a href='{esc(img)}'><img src='{esc(img)}' loading='lazy'></a>"
                     f"</section>")
    page = ("<!doctype html><meta charset='utf-8'><title>Page review</title><style>"
            "body{font:14px system-ui,sans-serif;margin:16px;max-width:1100px;background:#fff;color:#222}"
            "h2{margin-top:32px;border-bottom:2px solid #999}section{margin:18px 0}"
            "h3{font-size:15px;font-weight:normal}img{max-width:100%;border:1px solid #ccc}"
            ".todo{color:#b00;font-weight:bold}.done{color:#070}</style>"
            f"<h1>Page-by-page review - {len(rows)} pages of {len(mixed)} mixed clusters</h1>"
            "<p>Fill <b>store/page_review.csv</b> (row numbers below match Excel's): <b>confirmed = yes</b> "
            "accepts the guess; write <b>form_code</b> to change it - any code (U-1, 154-A, H-3, ...), "
            "<b>other</b> for a form outside the known ones, or <b>continuation</b> / <b>ignore</b> if it is "
            "not a front page. A page shown upside down: change its <b>rotation</b> (0 &harr; 180). "
            "Click a page for full size.</p>" + "".join(parts))
    (OUT / "index.html").write_text(page, encoding="utf-8")

    todo = sum(1 for r in rows if not (r["confirmed"] or "").strip())
    print(f"{len(rows)} pages of mixed clusters {sorted(mixed, key=int)}: {todo} still to review")
    print(f"open {OUT / 'index.html'}, fill {PAGE_REVIEW_CSV}")


if __name__ == "__main__":
    main()
