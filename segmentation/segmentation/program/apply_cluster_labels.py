"""Step 5: write the confirmed rows of store/front_clusters.csv onto pages.

For every cluster row with confirmed = yes, each member front page (from
store/front_pages.csv) gets a page_labels.csv row with source
"cluster_confirmed". form_code may be left blank to accept suggested_code,
or be:

  a form code        H-3, P-3, 154-A, U-1A, P-2, or a new code - the usual
                     case: each page's edition is then decided page by page
                     (find_variants) when segmenting
  code + edition     H-3_C - forces every page of the cluster into that
                     edition; only for overruling the per-page decision, and
                     kept only if that form's variants:<code> row is yes
  a list             "H-3_A, H-3_B" - editions of one form: same as H-3;
                     "154-A, U-1A, U-1" - several forms: same as mixed
  mixed              several forms - nothing is written; the pages go to the
                     page-by-page review (make_page_review.py)
  continuation       the cluster is not front pages - role changed
  ignore             likewise

Pages are skipped (and listed) where:
  - their label is already "human" (a person decided page by page)
  - they are outliers of the cluster (far from its centre) - pass
    --include-outliers to label them too
  - their own title OCR / override names a different code - the page-level
    evidence wins and the disagreement is printed for a look

Then the filled rows of store/page_review.csv (the page-by-page review of
mixed clusters) are written with source "human": form_code, or the guess
when form_code is blank, for every row with confirmed = yes.

Last, the reviewed rows of store/suspects.csv (make_suspects.py: suspect
records, spot-check errors and left-out pages) are written the same way, with
their role, form code and rotation.

Because the result is stored per page, re-clustering later keeps it.
Afterwards run classify_roles.py (if any roles changed) and segment_records.py.

Usage:
    python apply_cluster_labels.py [--include-outliers]
"""
import argparse
import re
from collections import Counter

import store
from bootstrap_labels import FIELDS
from find_variants import variant_decisions
from forms import base_code, canon_code

YES = {"yes", "y", "1", "true", "x", "ok", "是", "对"}
NOT_FRONT = {"continuation", "ignore"}
PAGE_REVIEW_CSV = store.STORE / "page_review.csv"
SUSPECTS_CSV = store.STORE / "suspects.csv"  # written by make_suspects.py


def cluster_value(c):
    """What a confirmed cluster row asks for: a code, "mixed", "continuation",
    "ignore" or "" (nothing usable). A list of codes is one form if they are
    all editions of it ("H-3_A, H-3_B" -> "H-3"), otherwise mixed."""
    typed = (c.get("form_code") or "").strip()
    # an accepted suggestion names the type only; editions are per page
    value = typed or (base_code(c["suggested_code"]) if c.get("suggested_code") else "")
    parts = [x.strip() for x in re.split(r"[,;/]+", value) if x.strip()]
    if len(parts) > 1:
        bases = {base_code(x) for x in parts}
        return bases.pop() if len(bases) == 1 else "mixed"
    return value


def is_mixed(c):
    return (c.get("row_type", "cluster") == "cluster" and (c.get("confirmed") or "").strip().lower() in YES
            and cluster_value(c).lower() == "mixed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-outliers", action="store_true")
    args = ap.parse_args()

    clusters = [r for r in store.read_csv(store.FRONT_CSV)
                if r.get("row_type", "cluster") == "cluster"
                and (r.get("confirmed") or "").strip().lower() in YES]
    decisions = variant_decisions()
    pending_split = set()
    members = {}
    for r in store.read_csv(store.FRONT_PAGES_CSV):
        members.setdefault(r["cluster"], []).append(r)
    labels = {(r["file"], int(r["page"])): r for r in store.read_csv(store.LABELS_CSV)}
    roles = {(r["file"], int(r["page"])): r for r in store.read_csv(store.ROLES_CSV)}

    done, skipped, conflicts, role_changes = Counter(), Counter(), [], 0
    for c in clusters:
        value = cluster_value(c)
        cid = c["cluster_id"]
        if not value:
            print(f"cluster {cid}: confirmed but no form_code and no suggested_code - skipped")
            continue
        if value.lower() == "mixed":
            skipped["mixed cluster"] += len(members.get(cid, []))
            continue
        for m in members.get(cid, []):
            key = (m["file"], int(m["page"]))
            lab = labels[key]
            if lab["source"] == "human":
                skipped["already human-labelled"] += 1
                continue
            if m["status"] == "outlier" and not args.include_outliers:
                skipped["outlier of its cluster"] += 1
                continue
            note = f"cluster {cid} confirmed"
            if value.lower() in NOT_FRONT:
                role = value.lower()
                lab.update(role=role, form_code="", source="cluster_confirmed", note=note,
                           rotation=roles[key]["knn_rot"] if key in roles else lab["rotation"])
                role_changes += 1
                done[role] += 1
                continue
            code = canon_code(value)
            if "_" in code and decisions.get(base_code(code), ("", {}))[0] != "yes":
                # editions kept only once the variants:<code> row says yes
                if decisions.get(base_code(code), ("", {}))[0] == "":
                    pending_split.add(base_code(code))
                code = base_code(code)
            # page OCR only knows the base code, so "H-3" agrees with "H-3_B"
            if m["known_code"] and base_code(m["known_code"]) != base_code(code):
                conflicts.append((m["file"], m["page"], cid, code, m["known_code"], m["known_source"]))
                skipped["page's own OCR/override says otherwise"] += 1
                continue
            lab.update(role="front", form_code=code, source="cluster_confirmed", note=note)
            done[code] += 1

    # page-by-page review of mixed clusters: a person looked at each page
    page_done, page_open = Counter(), 0
    for r in store.read_csv(PAGE_REVIEW_CSV) if PAGE_REVIEW_CSV.exists() else []:
        if (r.get("confirmed") or "").strip().lower() not in YES:
            page_open += 1
            continue
        value = (r.get("form_code") or "").strip() or (r.get("guess") or "").strip()
        key = (r["file"], int(r["page"]))
        if not value or key not in labels:
            page_open += 1
            continue
        lab = labels[key]
        note = "page review" + (f": {r['notes'].strip()}" if (r.get("notes") or "").strip() else "")
        if value.lower() in NOT_FRONT:
            lab.update(role=value.lower(), form_code="", source="human", note=note)
            role_changes += 1
        else:
            code = canon_code(value)
            if "_" in code and decisions.get(base_code(code), ("", {}))[0] != "yes":
                code = base_code(code)
            lab.update(role="front", form_code=code, source="human", note=note,
                       rotation=r.get("rotation") or lab["rotation"])
        page_done[value if value.lower() in NOT_FRONT else canon_code(value)] += 1

    # suspect queue (make_suspects.py): reviewed pages, any role
    sus_done = Counter()
    for r in store.read_csv(SUSPECTS_CSV) if SUSPECTS_CSV.exists() else []:
        if (r.get("reviewed") or "").strip().lower() not in YES:
            continue
        key = (r["file"], int(r["page"]))
        if key not in labels:
            continue
        role = (r.get("role") or "").strip().lower() or "front"
        if role not in ("front", "continuation", "ignore"):
            print(f"suspects: {r['file']} p{r['page']}: unknown role {r['role']!r} - skipped")
            continue
        code = ""
        if role == "front":
            code = canon_code(r["form_code"]) if (r.get("form_code") or "").strip() else ""
            if "_" in code and decisions.get(base_code(code), ("", {}))[0] != "yes":
                code = base_code(code)
        lab = labels[key]
        if role != lab["role"]:
            role_changes += 1
        note = "suspect review" + (f": {r['notes'].strip()}" if (r.get("notes") or "").strip() else "")
        lab.update(role=role, form_code=code, source="human", note=note,
                   rotation=(r.get("rotation") or "").strip() or lab["rotation"])
        sus_done[role if role != "front" else (code or "front, no code")] += 1

    rows = sorted(labels.values(), key=lambda r: (r["file"], int(r["page"])))
    store.write_csv(store.LABELS_CSV, rows, FIELDS)
    if sus_done:
        print(f"suspect review: {sum(sus_done.values())} pages applied {dict(sus_done)}")
    print(f"{len(clusters)} confirmed clusters applied to {sum(done.values())} pages: {dict(done)}")
    if page_done or page_open:
        print(f"page review: {sum(page_done.values())} pages applied {dict(page_done)}, "
              f"{page_open} not confirmed yet")
    if skipped:
        print(f"skipped: {dict(skipped)}")
    for f, p, cid, code, own, src in conflicts[:30]:
        print(f"  {f} p{p}: cluster {cid} confirmed as {code}, but the page's {src} says {own} (kept {own})")
    if len(conflicts) > 30:
        print(f"  ... {len(conflicts) - 30} more")
    if pending_split:
        print(f"NOTE: edition split of {', '.join(sorted(pending_split))} not decided yet (variants: row) - "
              "labelled with the base code for now; rerun this after deciding")
    nxt = "classify_roles.py, then segment_records.py" if role_changes else "segment_records.py"
    print(f"\nnext: run {nxt}")


if __name__ == "__main__":
    main()
