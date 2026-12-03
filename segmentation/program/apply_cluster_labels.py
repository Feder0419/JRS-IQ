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
  mixed              several forms - nothing is written, pages stay pending
  continuation       the cluster is not front pages - role changed
  ignore             likewise

Pages are skipped (and listed) where:
  - their label is already "human" (a person decided page by page)
  - they are outliers of the cluster (far from its centre) - pass
    --include-outliers to label them too
  - their own title OCR / override names a different code - the page-level
    evidence wins and the disagreement is printed for a look

Because the result is stored per page, re-clustering later keeps it.
Afterwards run classify_roles.py (if any roles changed) and segment_records.py.

Usage:
    python apply_cluster_labels.py [--include-outliers]
"""
import argparse
from collections import Counter

import store
from bootstrap_labels import FIELDS
from find_variants import variant_decisions
from forms import base_code, canon_code

YES = {"yes", "y", "1", "true", "x", "ok", "是", "对"}
NOT_FRONT = {"continuation", "ignore"}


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
        typed = (c.get("form_code") or "").strip()
        # an accepted suggestion names the type only; editions are per page
        value = typed or (base_code(c["suggested_code"]) if c["suggested_code"] else "")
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

    rows = sorted(labels.values(), key=lambda r: (r["file"], int(r["page"])))
    store.write_csv(store.LABELS_CSV, rows, FIELDS)
    print(f"{len(clusters)} confirmed clusters applied to {sum(done.values())} pages: {dict(done)}")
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
