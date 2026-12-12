"""Step 6: write one PDF per record from the new pipeline's results.

Roles and rotations come from store/roles.csv. Walking each file in page
order, a front page opens a record and the continuation pages after it
join it; ignore pages and continuations with no open record go to
_unclassified/.

Each record's form code is the best evidence available for its front page,
and that evidence decides its confidence tier:

  confirmed   page label from a person (human / override / cluster_confirmed)
  ocr         the front page's own title OCR names the form
  auto        the page's cluster passed the OCR health check (status ready)
  suggested   the cluster's kNN suggestion, not yet backed by enough OCR
  unknown     nothing to go on

Forms whose edition split is confirmed (variants:<code> row of
front_clusters.csv) are filed as <code>_<edition>: the edition a person or a
cluster suggestion gave, otherwise the front page's nearest edition centre
(variant_margin in the manifest says how clear-cut, near 0 = borderline).
Unconfirmed splits are filed under the base code.

confirmed / ocr / auto records go to form_<code>/; suggested and unknown
ones go to _needs_review/ (file name carries the suggestion), so the form
folders only hold records the evidence supports. manifest.csv lists every
record with its tier; summary.json has the totals for reporting.

Usage:
    python segment_records.py [--out ../../segmented_form/v2]
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import fitz

import store
from forms import canon_code, safe_label

FOLDER_TIERS = ("confirmed", "ocr", "auto")
MANIFEST_FIELDS = ["record_id", "source_file", "first_page", "last_page", "n_pages", "form_type",
                   "tier", "code_source", "front_cluster", "variant_margin", "rotations", "output_path"]


def front_code(key, labels, fronts, clusters):
    """-> (code, tier, source, cluster id) for one front page"""
    lab = labels.get(key)
    if lab and lab["source"] in store.TRUSTED_SOURCES and lab["form_code"]:
        return canon_code(lab["form_code"]), "confirmed", lab["source"], ""
    fp = fronts.get(key)
    if fp is None:
        return "", "unknown", "not clustered (role changed after clustering)", ""
    cid = fp["cluster"]
    if fp["known_code"]:
        return fp["known_code"], "ocr", f"title OCR ({fp['known_source']})", cid
    c = clusters.get(cid, {})
    if fp["status"] in ("pending", "outlier"):
        return c.get("suggested_code", ""), "unknown", f"cluster {cid} {fp['status']}", cid
    if c.get("status") == "ready":
        return c["suggested_code"], "auto", f"cluster {cid} ready", cid
    if c.get("suggested_code"):
        return c["suggested_code"], "suggested", f"cluster {cid} suggestion", cid
    return "", "unknown", f"cluster {cid} unlabelled", cid


def build_records(roles, labels, fronts, clusters):
    records, cur, last_file = [], None, None
    for (f, p), r in sorted(roles.items()):
        if f != last_file:
            if cur:
                records.append(cur)
            cur, last_file = None, f
        if r["role"] == "front":
            if cur:
                records.append(cur)
            code, tier, src, cid = front_code((f, p), labels, fronts, clusters)
            cur = dict(file=f, pages=[(p, r["rotation"])], code=code, tier=tier, source=src, cluster=cid)
        elif r["role"] == "continuation" and cur:
            cur["pages"].append((p, r["rotation"]))
        else:
            if cur:
                records.append(cur)
            cur = None
            records.append(dict(file=f, pages=[(p, r["rotation"])], code="_unclassified", tier="unclassified",
                                source="orphan continuation" if r["role"] == "continuation" else "ignore page",
                                cluster=""))
    if cur:
        records.append(cur)
    return records


def folder_for(rec):
    if rec["tier"] == "unclassified":
        return "_unclassified"
    if rec["tier"] in FOLDER_TIERS:
        return safe_label(rec["code"])
    return "_needs_review"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(store.HERE.parents[1] / "segmented_form" / "v2"))
    ap.add_argument("--pdf-dir", default=None,
                    help="folder of PDFs (default: the GUI's PDF selection, else ../../pdf)")
    args = ap.parse_args()

    roles = {(r["file"], int(r["page"]) - 1): dict(role=r["role"], rotation=int(r["rotation"]))
             for r in store.read_csv(store.ROLES_CSV)}
    labels = {(r["file"], int(r["page"]) - 1): r for r in store.read_csv(store.LABELS_CSV)}
    fronts = {(r["file"], int(r["page"]) - 1): r for r in store.read_csv(store.FRONT_PAGES_CSV)}
    clusters = {r["cluster_id"]: r for r in store.read_csv(store.FRONT_CSV)}
    records = build_records(roles, labels, fronts, clusters)
    sources = store.pdf_sources(args.pdf_dir)
    absent = sorted({r["file"] for r in records} - set(sources))
    if absent:  # e.g. not in the GUI's PDF selection
        print(f"not splitting {len(absent)} PDF(s) that are not selected / not found: {', '.join(absent)}")
        records = [r for r in records if r["file"] in sources]
    if not records:
        raise SystemExit("no records to write - are the selected PDFs ingested (stage1.py)?")

    from find_variants import VariantModel  # imports this module, so not at top level
    variants = VariantModel()
    for rec in records:
        rec["variant_margin"] = ""
        if rec["code"] and rec["code"] != "_unclassified":
            p, rot = rec["pages"][0]
            rec["code"], margin = variants.resolve(rec["code"], rec["file"], p, rot)
            if margin is not None:
                rec["variant_margin"] = round(margin, 3)

    out = Path(args.out)
    if out.exists():
        if not (out / "manifest.csv").exists():
            raise SystemExit(f"{out} exists but has no manifest.csv - not overwriting an unknown folder")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    manifest, docs = [], {}
    for n, rec in enumerate(records, 1):
        f = rec["file"]
        if f not in docs:
            docs[f] = fitz.open(sources[f])
        first, last = rec["pages"][0][0] + 1, rec["pages"][-1][0] + 1
        folder = out / folder_for(rec)
        folder.mkdir(exist_ok=True)
        hint = f"_{rec['code']}" if folder.name == "_needs_review" and rec["code"] else ""
        path = folder / f"{Path(f).stem}_p{first:05d}{hint}.pdf"
        new = fitz.open()
        for p, rot in rec["pages"]:
            new.insert_pdf(docs[f], from_page=p, to_page=p)
            new[-1].set_rotation(rot)
        new.save(path)
        new.close()
        manifest.append(dict(record_id=n, source_file=f, first_page=first, last_page=last,
                             n_pages=len(rec["pages"]), form_type=rec["code"] or "unknown",
                             tier=rec["tier"], code_source=rec["source"], front_cluster=rec["cluster"],
                             variant_margin=rec.get("variant_margin", ""),
                             rotations=",".join(str(r) for _, r in rec["pages"]),
                             output_path=str(path.relative_to(out))))
    for d in docs.values():
        d.close()
    store.write_csv(out / "manifest.csv", manifest, MANIFEST_FIELDS)

    forms = [m for m in manifest if m["tier"] != "unclassified"]
    total_pages = sum(m["n_pages"] for m in manifest)
    summary = dict(
        total_pages=total_pages,
        records=len(forms),
        pages_in_records=sum(m["n_pages"] for m in forms),
        unclassified_pages=sum(m["n_pages"] for m in manifest if m["tier"] == "unclassified"),
        records_by_tier=dict(Counter(m["tier"] for m in forms)),
        records_by_form=dict(Counter(m["form_type"] for m in forms if m["tier"] in FOLDER_TIERS)),
        pages_per_record=dict(sorted(Counter(m["n_pages"] for m in forms).items())),
        pages_rotated=sum(m["rotations"].split(",").count("180") for m in manifest),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    identified = sum(n for t, n in summary["records_by_tier"].items() if t in FOLDER_TIERS)
    print(f"wrote {len(manifest)} PDFs to {out}")
    print(f"records: {len(forms)} ({summary['pages_in_records']}/{total_pages} pages), "
          f"form type identified for {identified} ({identified / max(len(forms), 1):.1%})")
    print(f"  by tier: {summary['records_by_tier']}")
    print(f"  by form: {summary['records_by_form']}")
    print(f"  unclassified pages: {summary['unclassified_pages']}, pages rotated 180: {summary['pages_rotated']}")


if __name__ == "__main__":
    main()
