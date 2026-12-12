"""Suspect queue: records and pages a person should look at, one row per page.

Collected after segment_records.py (stage2.py runs this) and again after the
spot check (final_report.py passes the exported answers):

  priority 0  spot check   a sampled record answered wrong (boundary, form,
                           orientation, or an _unclassified page that belongs
                           to a form)
  priority 1  similar      records like a spot-check error: for a wrong form,
                           the fronts most alike in layout filed under the same
                           form; for a wrong boundary, the records either side
  priority 2  signal       records the data itself flags: a page whose role or
                           rotation the nearest-neighbour check disputes, a form
                           not settled (cluster outlier), a title OCR naming
                           another form, a very dark front, an unusual length
  priority 3  left out     every page in _unclassified (ignore pages - mostly
                           very dark scans - and continuations with no front),
                           consecutive pages grouped into one item

Writes store/suspects.csv. Each row carries the page's current decision
(role / form_code / rotation) and the same fields for the reviewer to change;
reviewed = yes marks it done. apply_cluster_labels.py writes reviewed rows
onto page_labels.csv with source "human", so stage2.py then rebuilds the
records. A rerun keeps every reviewed row and what was typed.

Usage:
    python make_suspects.py                          # after stage 2
    python make_suspects.py --spotcheck results.csv  # also feed back the spot check
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import store
from forms import base_code

SUSPECTS_CSV = store.STORE / "suspects.csv"
FIELDS = ["item", "priority", "kind", "file", "page", "item_pages", "filed_as", "reasons",
          "cur_role", "cur_rotation", "cur_code", "suggestion",
          "role", "form_code", "rotation", "reviewed", "notes"]
USER_FIELDS = ("role", "form_code", "rotation", "reviewed", "notes")
KIND = {0: "spot check", 1: "similar", 2: "signal", 3: "left out"}
DARK_INK = 0.45
RARE_LENGTH = 0.02
SIMILAR_K = 15


def record_pages(r):
    return range(int(r["first_page"]), int(r["last_page"]) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(store.HERE.parents[1] / "segmented_form" / "v2" / "manifest.csv"))
    ap.add_argument("--spotcheck", help="spotcheck_results.csv exported from the spot-check page")
    args = ap.parse_args()

    man = store.read_csv(args.manifest)
    if not man:
        raise SystemExit(f"no {args.manifest} - run segment_records.py (stage2.py) first")
    roles = {(r["file"], int(r["page"])): r for r in store.read_csv(store.ROLES_CSV)}
    pages = {(r["file"], int(r["page"])): r for r in store.read_csv(store.PAGES_CSV)}
    old = {(r["file"], int(r["page"])): r for r in store.read_csv(SUSPECTS_CSV)}

    by_start = {(r["source_file"], int(r["first_page"])): r for r in man}
    recs = [r for r in man if r["form_type"] != "_unclassified"]
    order = sorted(recs, key=lambda r: (r["source_file"], int(r["first_page"])))
    pos = {id(r): i for i, r in enumerate(order)}
    lengths = defaultdict(Counter)
    for r in recs:
        lengths[base_code(r["form_type"])][int(r["n_pages"])] += 1

    flagged = {}  # (file, first page) -> [priority, set(reasons), manifest row]

    def flag(r, prio, reason):
        k = (r["source_file"], int(r["first_page"]))
        if k not in flagged:
            flagged[k] = [prio, set(), r]
        flagged[k][0] = min(flagged[k][0], prio)
        flagged[k][1].add(reason)

    # priority 2: what the data itself says
    for r in recs:
        f, first = r["source_file"], int(r["first_page"])
        code = base_code(r["form_type"])
        if r["tier"] in ("unknown", "suggested"):
            flag(r, 2, f"form not settled ({r['code_source']})")
        rot = roles[(f, first)]["rotation"]
        title = pages[(f, first)].get(f"title_code{rot}", "")
        if title and base_code(title) != code:
            flag(r, 2, f"title OCR reads {title}")
        if float(pages[(f, first)]["ink"]) > DARK_INK:
            flag(r, 2, "very dark front page")
        c = lengths[code]
        if c[int(r["n_pages"])] / sum(c.values()) < RARE_LENGTH:
            flag(r, 2, f"{r['n_pages']} pages is rare for {code}")
        for p in record_pages(r):
            st = roles[(f, p)]["status"]
            if st == "role_conflict":
                flag(r, 2, f"p{p}: neighbours say {roles[(f, p)]['knn_role']}")
            elif st == "rotation_conflict":
                flag(r, 2, f"p{p}: rotation disputed")

    # priority 0/1: spot-check feedback
    n_spot = 0
    if args.spotcheck:
        answers = store.read_csv(args.spotcheck)
        wrong_form = []
        for a in answers:
            r = by_start.get((a["file"], int(a["first_page"])))
            if r is None:
                continue
            what = []
            if a.get("boundary") not in ("", "correct", None):
                what.append(f"boundary {a['boundary']}")
            if a.get("form") == "wrong":
                what.append("form wrong" + (f" (is {a['actual_form']})" if a.get("actual_form") else ""))
                wrong_form.append((r, a.get("actual_form", "")))
            if a.get("orientation") == "bad":
                what.append("page upside down")
            if a.get("excluded_ok") == "no":
                what.append("belongs to a form")
            if not what:
                continue
            n_spot += 1
            flag(r, 0, f"spot check #{a['n']}: " + ", ".join(what))
            if any(w.startswith("boundary") for w in what) and id(r) in pos:
                for j in (pos[id(r)] - 1, pos[id(r)] + 1):
                    if 0 <= j < len(order) and order[j]["source_file"] == r["source_file"]:
                        flag(order[j], 1, f"next to spot-check #{a['n']} (boundary)")
        if wrong_form:
            add_similar(wrong_form, recs, roles, flag)

    # priority 3: everything left out, consecutive pages grouped
    uncl = sorted((r["source_file"], int(r["first_page"]), r) for r in man if r["form_type"] == "_unclassified")
    groups = []
    for f, p, r in uncl:
        if groups and groups[-1][0] == f and groups[-1][2] == p - 1:
            groups[-1][2] = p
            groups[-1][3].append(r)
        else:
            groups.append([f, p, p, [r]])

    rows, item = [], 0
    for (f, first), (prio, reasons, r) in sorted(flagged.items(), key=lambda kv: (kv[1][0], kv[0])):
        item += 1
        for p in record_pages(r):
            rows.append(page_row(item, prio, f, p, f"{r['first_page']}-{r['last_page']}", r["form_type"],
                                 "; ".join(sorted(reasons)), roles, pages, r["form_type"]))
    for f, a, b, members in groups:
        item += 1
        reasons = sorted({m["code_source"] for m in members})
        for p in range(a, b + 1):
            rows.append(page_row(item, 3, f, p, f"{a}-{b}", "_unclassified", "; ".join(reasons), roles, pages, ""))

    # keep what was decided / typed before
    seen = set()
    for row in rows:
        k = (row["file"], int(row["page"]))
        seen.add(k)
        if k in old and (old[k].get("reviewed") or "").strip():
            row.update({f: old[k].get(f, "") for f in USER_FIELDS})
    kept = [o for k, o in old.items() if k not in seen and (o.get("reviewed") or "").strip()]
    rows += kept  # reviewed earlier, no longer flagged - stays as a record of the decision
    store.write_csv(SUSPECTS_CSV, rows, FIELDS)

    items = Counter((r["item"], r["priority"]) for r in rows)
    by_prio = Counter(int(p) for _, p in items)
    todo = len({r["item"] for r in rows if not (r["reviewed"] or "").strip()})
    print(f"suspect queue: {len(items)} items, {len(rows)} pages -> {SUSPECTS_CSV}")
    for p in sorted(by_prio):
        print(f"  {KIND[p]:>10}: {by_prio[p]} items")
    if args.spotcheck:
        print(f"  ({n_spot} spot-check answers were wrong)")
    print(f"{todo} items still to review - in the app (Suspects) or by filling reviewed=yes in the csv, "
          "then run stage2.py again")


def page_row(item, prio, f, p, item_pages, filed_as, reasons, roles, pages, code):
    r = roles[(f, p)]
    suggestion = []
    if r["status"] != "ok" or r["role"] == "ignore":
        suggestion.append(f"neighbours: {r['knn_role']} {r['knn_rot']}")
    rot = r["rotation"]
    t = pages[(f, p)].get(f"title_code{rot}") or pages[(f, p)].get(f"title_code{180 - int(rot)}")
    if t:
        suggestion.append(f"title OCR: {t}")
    cur_code = code if r["role"] == "front" else ""
    return dict(item=item, priority=prio, kind=KIND[prio], file=f, page=p, item_pages=item_pages,
                filed_as=filed_as, reasons=reasons, cur_role=r["role"], cur_rotation=rot, cur_code=cur_code,
                suggestion="; ".join(suggestion), role=r["role"], form_code=cur_code, rotation=rot,
                reviewed="", notes="")


def add_similar(wrong_form, recs, roles, flag):
    """For each spot-check record filed under the wrong form, flag the records
    of the same filed form whose front page looks most alike."""
    from cluster_fronts import HDR_WEIGHT
    keys, arrays = store.load_fingerprints()
    kidx = {k: i for i, k in enumerate(keys)}

    def vec(f, p):
        i = kidx[store.key(f, p - 1)]
        rot = roles[(f, p)]["rotation"]
        v = np.hstack([arrays[f"full{rot}"][i], HDR_WEIGHT * arrays[f"hdr{rot}"][i]])
        return v / (np.linalg.norm(v) + 1e-9)

    for r, actual in wrong_form:
        code = r["form_type"]
        pool = [x for x in recs if x["form_type"] == code and x is not r]
        if not pool:
            continue
        target = vec(r["source_file"], int(r["first_page"]))
        sims = np.array([vec(x["source_file"], int(x["first_page"])) @ target for x in pool])
        for j in np.argsort(-sims)[:SIMILAR_K]:
            flag(pool[j], 1, f"looks like spot-check error {r['source_file']} p{r['first_page']}"
                             + (f" (that one is {actual})" if actual else ""))


if __name__ == "__main__":
    main()
