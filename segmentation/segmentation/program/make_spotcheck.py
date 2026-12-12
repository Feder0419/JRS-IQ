"""Build a local spot-check page for measuring real accuracy.

Draws a stratified random sample of records from segment_records.py's
manifest, renders each record's pages as they were written out (rotation
applied) plus the page just before and just after it (to judge where the
record starts and ends), and writes a self-contained review page:

    <out>/index.html      open in a browser, answer, press "Export CSV"
    <out>/sample.json     the sample and each stratum's population, for
                          spotcheck_report.py
    <out>/img/            page images

Strata: each identified form type (records filed under form_<code>/), the
records sent to _needs_review/, and pages left in _unclassified/. Every
stratum gets at least --min-per-stratum records (or all of them if fewer),
the rest of --n is shared out in proportion to stratum size. Results are
reweighted by stratum size in spotcheck_report.py, so oversampling the
small forms does not bias the overall figure.

Answers are kept in the browser (localStorage) as you go, so the page can
be closed and reopened; export the CSV when done.

Usage:
    python make_spotcheck.py [--n 100] [--seed 0]
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import fitz

import store

FOLDER_TIERS = ("confirmed", "ocr", "auto")
IMG_ZOOM = 1.1


def stratum_of(m):
    if m["tier"] == "unclassified":
        return "_unclassified"
    if m["tier"] in FOLDER_TIERS:
        return m["form_type"]
    return "_needs_review"


def allocate(sizes, n, min_each):
    alloc = {s: min(min_each, k) for s, k in sizes.items()}
    rest = n - sum(alloc.values())
    if rest > 0:
        spare = {s: k - alloc[s] for s, k in sizes.items() if k > alloc[s]}
        total = sum(spare.values())
        shares = {s: rest * v / total for s, v in spare.items()} if total else {}
        for s, v in shares.items():
            alloc[s] += int(v)
        left = n - sum(alloc.values())
        for s, _ in sorted(shares.items(), key=lambda kv: -(kv[1] - int(kv[1]))):
            if left <= 0:
                break
            if alloc[s] < sizes[s]:
                alloc[s] += 1
                left -= 1
    return alloc


def render(doc, pidx, rot, path):
    pix = doc[pidx].get_pixmap(matrix=fitz.Matrix(IMG_ZOOM, IMG_ZOOM).prerotate(rot))
    pix.save(path, jpg_quality=70) if hasattr(pix, "save") else pix.pil_save(path)


def main():
    seg = store.HERE.parents[1] / "segmented_form"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(seg / "v2" / "manifest.csv"))
    ap.add_argument("--out", default=str(seg / "spotcheck"))
    ap.add_argument("--pdf-dir", default=None,
                    help="folder of PDFs (default: the GUI's PDF selection, else ../../pdf)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-per-stratum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    manifest = store.read_csv(args.manifest)
    roles = {(r["file"], int(r["page"]) - 1): int(r["rotation"]) for r in store.read_csv(store.ROLES_CSV)}
    by_stratum = defaultdict(list)
    for m in manifest:
        by_stratum[stratum_of(m)].append(m)
    sizes = {s: len(v) for s, v in by_stratum.items()}
    alloc = allocate(sizes, args.n, args.min_per_stratum)
    rng = random.Random(args.seed)
    sample = []
    for s in sorted(by_stratum):
        for m in rng.sample(by_stratum[s], alloc[s]):
            sample.append((s, m))
    rng.shuffle(sample)

    out = Path(args.out)
    if out.exists():
        if not (out / "sample.json").exists():
            raise SystemExit(f"{out} exists but has no sample.json - not overwriting an unknown folder")
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)

    docs, items = {}, []
    sources = store.pdf_sources(args.pdf_dir)
    v2_rel = Path("..") / Path(args.manifest).parent.name
    for i, (s, m) in enumerate(sample, 1):
        f = m["source_file"]
        if f not in docs:
            docs[f] = fitz.open(sources[f])
        doc = docs[f]
        first, last = int(m["first_page"]) - 1, int(m["last_page"]) - 1
        rots = [int(r) for r in m["rotations"].split(",")]
        pages = []
        for p, rot in zip(range(first, last + 1), rots):
            name = f"img/r{i:03d}_p{p + 1}.jpg"
            render(doc, p, rot, out / name)
            pages.append(dict(page=p + 1, img=name, ctx=""))
        for p, where in ((first - 1, "before"), (last + 1, "after")):
            if 0 <= p < len(doc):
                name = f"img/r{i:03d}_p{p + 1}_{where}.jpg"
                render(doc, p, roles.get((f, p), 0), out / name)
                pages.insert(0 if where == "before" else len(pages), dict(page=p + 1, img=name, ctx=where))
        items.append(dict(n=i, key=f"{f}|{m['first_page']}", stratum=s, file=f,
                          first_page=int(m["first_page"]), last_page=int(m["last_page"]),
                          form_type=m["form_type"], tier=m["tier"], pdf=str(v2_rel / m["output_path"]).replace("\\", "/"),
                          pages=pages))
        print(f"  rendered {i}/{len(sample)}", end="\r")
    for d in docs.values():
        d.close()

    meta = dict(seed=args.seed, n=len(items), strata={s: dict(population=sizes[s], sampled=alloc[s]) for s in sizes},
                items=[{k: v for k, v in it.items() if k != "pages"} for it in items])
    (out / "sample.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    page = (Path(__file__).with_name("spotcheck_template.html").read_text(encoding="utf-8")
            .replace("/*DATA*/null", json.dumps(dict(seed=args.seed, items=items))))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"\nsampled {len(items)} records: " + ", ".join(f"{s} {alloc[s]}/{sizes[s]}" for s in sorted(sizes)))
    print(f"open {out / 'index.html'} in a browser")


if __name__ == "__main__":
    main()
