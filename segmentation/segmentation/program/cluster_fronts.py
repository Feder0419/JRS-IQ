"""Step 4: cluster the front pages only, then health-check each cluster by OCR.

Only fronts are clustered (continuations just follow their front), each
front once, the right way up. Feature per page: PCA of the whole-page +
title-band fingerprint, plus an LDA projection learned from the pages
whose form code is already known (title OCR, overrides, human labels) -
LDA stretches exactly the directions that separate one form type from
another, which is what the raw fingerprint is too blunt to do. To keep
the purity check honest, each known page's LDA coordinates come from a
model fitted without it (5-fold cross-fitting).

k is picked as the smallest value whose clusters are >= TARGET_PURITY pure
on the known-code pages. Each cluster then gets a status:

Every member also gets a kNN-predicted code (nearest known-code pages in the
LDA-enhanced space), so clusters with no OCR hits still get a suggestion.

  ready         >= PRED_SHARE of members predicted the same code AND the
                known codes agree (>= READY_SHARE of >= MIN_CODED pages) ->
                suggested_code filled in, waiting for a human to confirm
  needs_review  members agree on a predicted code but too few known-code
                pages back it up - suggested_code is the kNN guess
  split         mixed; separated by predicted code into new clusters, accepted
                only if kNN gets >= SPLIT_ACCURACY of the known pages right
  pending       mixed and not cleanly separable -> every member goes to
                the pending pool

Members far from their cluster centre (beyond median + OUTLIER_MADS * MAD)
are also sent to the pending pool. Centres, thresholds and projections are
saved to store/front_model.pkl so later imports can be assigned directly.

Editions: every form code's pages are then checked for distinct layouts
(find_variants.detect) and a "variants:<code>" row asks a person to confirm
the split. Editions are decided page by page (OCR words + nearest pages),
so a cluster only needs its form type confirmed; variant_share shows how its
pages divide between editions. Clusters still without a suggestion get one
from layout alone when their centre sits inside a known code/edition group
(the base code is suggested). The "uncertain" column says why a
needs_review row needs a look.

Writes store/front_clusters.csv (variants rows first, then one row per
cluster, with form_code / confirmed / notes to fill in - the todo column
says what each row needs), store/front_pages.csv (one row per front), and
store/front_clusters/ (index.html review page, edition and cluster sample
images). Entries already typed into front_clusters.csv are carried over to
rows whose cluster kept the same pages. Apply with apply_cluster_labels.py.

form_code values: a form code, with edition where the form has several
(H-3_A, H-3_B, U-1A_A, P-3, 154-A, P-2, or a new one), "mixed" (several
forms - pages go to the pending pool), or "continuation" / "ignore" (the
cluster is not front pages at all).

Usage:
    python cluster_fronts.py [--k auto] [--lda-weight 0.5]
"""
import json
import argparse
import html
import pickle
import shutil
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

import store
import find_variants as fv
from forms import base_code
from stage1_discover import DocCache, make_montage, save_full_images

HDR_WEIGHT = 2.0
N_COMPONENTS = 64
MIN_CLASS = 5
TARGET_PURITY = 0.99
READY_SHARE = 0.95
PRED_SHARE = 0.9
SUGGEST_SHARE = 0.5
MIN_CODED = 3
SPLIT_ACCURACY = 0.95
SPLIT_K = 7
NN_DIST_SLACK = 1.2
OUTLIER_MADS = 4.0
K_RANGE = range(4, 81, 2)
FULL_ZOOM = 2.0

CLUSTER_FIELDS = ["row_type", "cluster_id", "todo", "suggested_code", "uncertain", "form_code",
                  "confirmed", "notes", "status", "n_members", "ocr_codes", "n_coded", "purity",
                  "variant_share", "evidence", "split_from", "n_outliers", "files", "montage_file"]
USER_FIELDS = ("form_code", "confirmed", "notes")
CARRY_OVERLAP = 0.9
PROTOTYPE_PCT = 95


def todo_text(info):
    """What the human should do with this row of front_clusters.csv."""
    if not info["members"]:
        return "nothing - split into the clusters listed with this split_from"
    code = info["suggested_code"]
    if info["status"] == "ready":
        return f"confirm: if every page is {code}, put yes in confirmed"
    if info["status"] == "pending":
        return "mixed: form_code=mixed, or the code if the pages are in fact all one form"
    if code:
        return (f"check {info['uncertain'] or 'evidence'}: probably {code} - confirmed=yes "
                f"(fill form_code only if it is not {code})")
    return ("label: fill form_code with the form type (e.g. H-3) and put yes in confirmed - "
            "editions are assigned page by page")


def variant_todo(code, letters):
    names = "/".join(f"{code}_{x}" for x in letters)
    example = ",".join(f"{x}={'old' if i < len(letters) - 1 else 'new'}" for i, x in enumerate(letters))
    return (f"check the {code} edition samples at the top of index.html: yes if {names} are different "
            f"layouts (filed separately), no if all one form; optional names in form_code - editions given "
            f"the same name are merged, e.g. {example}")
PAGE_FIELDS = ["file", "page", "rotation", "cluster", "dist", "status", "known_code",
               "known_source", "suggested_code"]


def known_codes(fronts, labels, pages):
    out = []
    for f, p, rot in fronts:
        lab = labels.get((f, p))
        if lab and lab["source"] in store.TRUSTED_SOURCES and lab["form_code"]:
            # editions are handled separately (editions()), types are learnt on base codes
            out.append((base_code(lab["form_code"]), lab["source"]))
            continue
        pg = pages.get((f, p))
        code = pg and pg.get(f"title_code{rot}")
        out.append((code, "ocr") if code else (None, ""))
    return out


def lda_features(Z, codes):
    """-> (LDA coords for every row, fitted LDA, scale) with cross-fitted
    coordinates for the rows whose code is known."""
    counts = Counter(c for c in codes if c)
    classes = {c for c, n in counts.items() if n >= MIN_CLASS}
    known = np.array([c in classes for c in codes])
    if len(classes) < 2:
        return np.zeros((len(Z), 0)), None, None
    y = np.array([c if c in classes else "" for c in codes])
    lda = LinearDiscriminantAnalysis().fit(Z[known], y[known])
    L = lda.transform(Z)
    idx = np.where(known)[0]
    n_splits = min(5, min(counts[c] for c in classes))
    if n_splits >= 2:
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(idx, y[idx]):
            fold = LinearDiscriminantAnalysis().fit(Z[idx[tr]], y[idx[tr]])
            L[idx[te]] = fold.transform(Z[idx[te]])
    scale = L[~known].std(0) + 1e-9 if (~known).any() else L.std(0) + 1e-9
    return L / scale, lda, scale


def purity(labels_, codes):
    wrong = total = 0
    for c in set(labels_):
        cc = [codes[i] for i in np.where(labels_ == c)[0] if codes[i]]
        if cc:
            wrong += len(cc) - Counter(cc).most_common(1)[0][1]
            total += len(cc)
    return 1 - wrong / max(total, 1)


def choose_k(X, codes, k_arg):
    if k_arg != "auto":
        k = int(k_arg)
        return k, KMeans(k, n_init=10, random_state=0).fit(X)
    best = None
    print("   k  purity(known-code pages)")
    for k in K_RANGE:
        if k >= len(X):
            break
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        pur = purity(km.labels_, codes)
        print(f"  {k:3d}  {pur:.4f}")
        if best is None or pur > best[1] + 1e-9:
            best = (k, pur, km)
        if pur >= TARGET_PURITY:
            return k, km
    print(f"  no k reached {TARGET_PURITY:.0%}; using the purest (k={best[0]})")
    return best[0], best[2]


def robust_threshold(d):
    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med)) + 1e-9
    return med + OUTLIER_MADS * mad


class CodeVoter:
    """kNN vote over the known-code pages. Refuses to answer (None) for a page
    further from its neighbours than known pages usually are from theirs -
    faded scans unlike any legible page would otherwise just inherit the
    least-far known code."""

    def __init__(self, X, codes):
        self.X, self.codes = X, codes
        self.ref = np.array([i for i, c in enumerate(codes) if c])
        self.ref_codes = np.array([codes[i] for i in self.ref])
        loo = [self._neighbours(i)[1] for i in self.ref]
        self.max_dist = float(np.percentile(loo, 95)) * NN_DIST_SLACK

    def _neighbours(self, m):
        d = np.linalg.norm(self.X[self.ref] - self.X[m], axis=1)
        d[self.ref == m] = np.inf
        nn = np.argsort(d)[:SPLIT_K]
        return nn, float(d[nn].mean())

    def vote(self, m):
        nn, dist = self._neighbours(m)
        if dist > self.max_dist:
            return None
        return str(Counter(self.ref_codes[nn]).most_common(1)[0][0])


def try_split(members, voter, codes):
    """-> ({member: code or None}, accuracy on the members' known codes or None)"""
    pred, hits, n = {}, 0, 0
    for m in members:
        vote = voter.vote(m)
        pred[m] = codes[m] or vote
        if codes[m]:
            n += 1
            hits += vote == codes[m]
    return pred, (hits / n if n else None)


def editions(clusters, assign, Z, raw, fronts, codes, page_status, texts):
    """Find editions of every form code, name clusters nothing else could name
    from layout alone, and put edition suggestions + review reasons on every
    cluster. -> ({code: variant info}, {code: best silhouette} for codes
    checked and found to have a single layout)"""
    n = len(fronts)
    file_rank = {f: i for i, f in enumerate(sorted({f for f, _, _ in fronts}))}
    pos = np.array([file_rank[f] * 1e5 + p for f, p, _ in fronts])
    page_base = []
    for m in range(n):
        c = codes[m]
        if not c and page_status.get(m, "ok") == "ok":
            c = clusters[int(assign[m])].get("suggested_code") or None
        page_base.append(c)

    variants, single, prototypes = {}, {}, []
    for code in sorted({c for c in page_base if c}):
        idx = np.array([m for m in range(n) if page_base[m] == code])
        model, sil = fv.detect(raw[idx], pos[idx], [texts[i] for i in idx])
        if model is None:
            single[code] = sil
            groups = {code: idx}
        else:
            lab = np.array(model["labels"])
            variants[code] = dict(model=model, idx=idx, labels=lab)
            groups = {f"{code}_{L}": idx[lab == L] for L in model["letters"]}
        for name, g in groups.items():
            c = Z[g].mean(0)
            prototypes.append((name, c, np.percentile(np.linalg.norm(Z[g] - c, axis=1), PROTOTYPE_PCT)))

    # clusters neither OCR nor kNN could name: nearest layout group, measured
    # on the plain fingerprint (Z, no LDA - LDA learnt from 20 P-2 pages pulls
    # unseen layouts towards P-2) and by plain distance (dividing by spread
    # lets a small scattered group swallow everything); kept only if the
    # cluster centre sits inside that group's spread
    for cid, info in clusters.items():
        info.setdefault("evidence", "")
        if info["members"] and not info["suggested_code"] and info["status"] == "needs_review":
            centre = Z[info["members"]].mean(0)
            dist, name, radius = min((np.linalg.norm(centre - c), name, r) for name, c, r in prototypes)
            ratio = dist / radius
            if ratio <= 1.0:
                info.update(suggested_code=name, inferred=True)
                info["evidence"] += f"; type inferred from layout: inside the {name} group ({ratio:.2f} of its spread)"

    for cid, info in clusters.items():
        info.setdefault("uncertain", "")
        info.setdefault("variant_share", "")
        ms = info["members"]
        if not ms or not info["suggested_code"]:
            continue
        base = base_code(info["suggested_code"])
        reasons = ["form type"] if info["status"] != "ready" or info.get("inferred") else []
        if base in variants:
            letters, _ = fv.assign(variants[base]["model"], raw[ms], [texts[i] for i in ms])
            cnt = Counter(letters)
            info["variant_share"] = ";".join(f"{base}_{x}:{c}" for x, c in cnt.most_common())
        # editions are filed per page, so the cluster only names the form type
        info["suggested_code"] = base
        info["uncertain"] = " + ".join(reasons)
    return variants, single


def marker_text(m):
    """How the editions were checked beyond layout: pages moved by the
    OCR-word + nearest-page re-assignment, and a few words per edition."""
    if not m.get("n_moved") and not any(m.get("markers", {}).values()):
        return ""
    words = "; ".join(f"{g} not {h}: {' '.join(w[:6])}" for (g, h), w in sorted(m["markers"].items()) if w)
    return (f"; {m['n_moved']} pages re-assigned after the layout split using OCR words and nearest pages"
            + (f"; telltale words - {words}" if words else ""))


def variant_rows(variants, fronts):
    rows = []
    for code, v in sorted(variants.items()):
        m, idx, lab = v["model"], v["idx"], v["labels"]
        parts = []
        for x in sorted(m["letters"]):
            g = idx[lab == x]
            files = Counter(fronts[i][0] for i in g)
            mid = sorted(g, key=lambda i: (fronts[i][0], fronts[i][1]))[len(g) // 2]
            parts.append(f"{code}_{x}: {len(g)} pages, files {dict(files)}, "
                         f"median {fronts[mid][0]} p{fronts[mid][1] + 1}")
        rows.append(dict(row_type="variant", cluster_id=f"variants:{code}", members=list(idx),
                         todo=variant_todo(code, sorted(m["letters"])),
                         suggested_code=" | ".join(f"{code}_{x} ({int((lab == x).sum())})" for x in sorted(m["letters"])),
                         uncertain="variant split", status="variant_candidate", n_members=len(idx),
                         evidence="silhouette by number of editions " + ", ".join(
                             f"{k}: {s:.2f}" for k, s in sorted(m.get("silhouettes", {}).items()))
                                  + "; " + "; ".join(parts) + marker_text(m),
                         files=";".join(sorted({fronts[i][0] for i in idx}))[:150],
                         montage_file=f"front_clusters/variants_{code}/"))
    return rows


def carry_over(new_rows, old_rows, old_members, new_members):
    """Copy what a person typed into the old csv onto the matching rows of the
    new one: the variants row of the same code with the same editions, or the
    cluster sharing >= CARRY_OVERLAP of its pages (Jaccard) with the old one -
    re-clustering shifts a few pages between clusters and renumbers them.
    -> list of old rows whose input could not be carried over."""
    filled = [o for o in old_rows if any((o.get(f) or "").strip() for f in USER_FIELDS)]
    used = set()
    for o in filled:
        oid = o["cluster_id"]
        if oid.startswith("variants:"):
            match = next((r for r in new_rows if r["cluster_id"] == oid
                          and r["suggested_code"].count("|") == (o.get("suggested_code") or "").count("|")), None)
        else:
            om = old_members.get(oid, set())
            best = max(((len(om & new_members.get(str(r["cluster_id"]), set()))
                         / max(len(om | new_members.get(str(r["cluster_id"]), set())), 1), id(r), r)
                        for r in new_rows if r.get("row_type") == "cluster"), default=(0, 0, None))
            match = best[2] if best[0] >= CARRY_OVERLAP else None
        if match is not None and id(match) not in used:
            used.add(id(match))
            for f in USER_FIELDS:
                match[f] = o.get(f, "")
            o["_carried"] = True
    return [o for o in filled if not o.get("_carried")]


def write_index(cluster_rows, variant_rows_, single):
    """front_clusters/index.html: step 1 the editions found per form, step 2
    every cluster (needing a decision first) with its suggestion and what is
    uncertain about it. Decisions still go into front_clusters.csv."""
    esc = html.escape
    parts = ["<h2 class='step'>Step 1 - form editions</h2>"]
    if variant_rows_:
        parts.append("<p>These forms look like they were printed in more than one layout. Compare the "
                     "editions side by side; on the matching <b>variants:&lt;code&gt;</b> row of "
                     "front_clusters.csv put <b>yes</b> if they really are different layouts (records are "
                     "then filed per edition) or <b>no</b> if it is one form. Do this first - the cluster "
                     "suggestions below already name an edition.</p>")
    for v in variant_rows_:
        code = v["cluster_id"].split(":", 1)[1]
        imgs = "".join(
            f"<figure><figcaption><b>{esc(code)}_{x}</b></figcaption><a href='variants_{esc(code)}/variant_{x}/full/'>"
            f"<img src='variants_{esc(code)}/variant_{x}/thumbnail.png' loading='lazy'></a></figure>"
            for x in sorted(p.split(" ")[0].split("_")[-1] for p in v["suggested_code"].split(" | ")))
        parts.append(f"<section><h3>{esc(code)}: {v['suggested_code'].count('|') + 1} editions - "
                     f"{esc(v['suggested_code'])}</h3><p class='ev'>{esc(v['evidence'])}</p>"
                     f"<div class='row'>{imgs}</div></section>")
    if single:
        parts.append("<p class='ev'>Checked and found to be a single layout: " + ", ".join(
            f"{esc(c)} ({'too few pages' if s is None else f'silhouette {s:.2f}'})" for c, s in sorted(single.items())) + "</p>")

    parts.append("<h2 class='step'>Step 2 - clusters</h2><p>Suggestions include the edition where a form has "
                 "several, but only the form type is confirmed here: each page's edition is decided on its own "
                 "(<b>editions</b> shows how the cluster's pages divide). Leave form_code blank to accept "
                 "the suggestion; write e.g. H-3_C only to force the whole cluster into one edition.</p>")
    order = {"needs_review": 0, "pending": 1, "ready": 2}
    rows = sorted((r for r in cluster_rows if r["members"]),
                  key=lambda r: (order.get(r["status"], 3), -r["n_members"]))
    for r in rows:
        cid = r["cluster_id"]
        unc = f" - <span class='unc'>uncertain: {esc(r['uncertain'])}</span>" if r["uncertain"] else ""
        parts.append(
            f'<section><h3>cluster {cid} <span class="{r["status"]}">{r["status"]}</span> '
            f'{r["n_members"]} pages, suggested: {esc(r["suggested_code"] or "-")}{unc}</h3>'
            f'<p>{esc(r["todo"])}</p><p class="ev">OCR codes: {esc(r["ocr_codes"] or "none")}'
            f' | editions: {esc(r["variant_share"] or "-")} | {esc(r["evidence"])}</p>'
            f'<a href="cluster_{cid:03d}/full/"><img src="cluster_{cid:03d}/thumbnail.png" loading="lazy"></a>'
            f'</section>')
    page = ("<!doctype html><meta charset='utf-8'><title>Front clusters</title><style>"
            "body{font:14px sans-serif;margin:16px;background:#fff;color:#111}"
            "section{border-top:1px solid #ccc;padding:8px 0}h3{font-size:15px;margin:4px 0}"
            "h2.step{margin-top:28px;border-bottom:3px solid #333}img{max-width:100%}"
            ".row{display:flex;gap:12px;flex-wrap:wrap}.row figure{margin:0;flex:1;min-width:280px}"
            ".ev{color:#666;font-size:12px}.unc{color:#b35900}"
            ".ready{color:#1a7f37}.needs_review{color:#b35900}.pending{color:#c00}</style>"
            "<h1>Front-page review</h1><p>Decisions go into <b>front_clusters.csv</b> "
            "(form_code / confirmed / notes); click a thumbnail for the full-size pages.</p>" + "".join(parts))
    (store.FRONT_DIR / "index.html").write_text(page, encoding="utf-8")


def write_samples(folder, sample):
    """samples.json: the sampled pages (1-based), so the review app can render
    them from the PDFs - the full/ images are not kept in git."""
    rows = [dict(file=s["file"], page=int(s["page"]) + 1, rotation=int(s["rot"]),
                 dist=round(float(s["dist"]), 3)) for s in sample]
    (folder / "samples.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", default="auto")
    ap.add_argument("--lda-weight", type=float, default=0.5)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="overwrite front_clusters.csv even if it has confirmed rows")
    args = ap.parse_args()

    old_rows = store.read_csv(store.FRONT_CSV)
    old_members = {}
    for r in store.read_csv(store.FRONT_PAGES_CSV):
        old_members.setdefault(r["cluster"], set()).add((r["file"], int(r["page"])))
    legacy_variants = store.STORE / "variants.csv"

    keys, arrays = store.load_fingerprints()
    kidx = {k: i for i, k in enumerate(keys)}
    roles = store.load_roles()
    labels = store.load_labels()
    pages = store.load_pages()

    fronts = sorted((f, p, r["rotation"]) for (f, p), r in roles.items() if r["role"] == "front")
    rows = np.array([kidx[store.key(f, p)] for f, p, _ in fronts])
    rots = np.array([rot for _, _, rot in fronts])
    up = lambda kind: np.where((rots == 0)[:, None], arrays[f"{kind}0"][rows], arrays[f"{kind}180"][rows])
    raw = np.hstack([up("full"), HDR_WEIGHT * up("hdr")])
    pca = PCA(n_components=N_COMPONENTS, random_state=0).fit(raw)
    Z = pca.transform(raw)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9

    kc = known_codes(fronts, labels, pages)
    codes = [c for c, _ in kc]
    print(f"{len(fronts)} front pages, {sum(1 for c in codes if c)} with a known code: "
          f"{dict(Counter(c for c in codes if c))}")
    L, lda, lda_scale = lda_features(Z, codes)
    X = np.hstack([Z, args.lda_weight * L])

    k, km = choose_k(X, codes, args.k)
    assign = km.labels_.copy()
    centers = {int(c): km.cluster_centers_[c] for c in range(k)}
    print(f"\nk = {k}, purity on known-code pages {purity(assign, codes):.4f}")

    voter = CodeVoter(X, codes)
    clusters, page_status, page_code = {}, {}, {}
    next_id = k
    for cid in range(k):
        members = list(np.where(assign == cid)[0])
        cc = Counter(codes[m] for m in members if codes[m])
        n_coded = sum(cc.values())
        pred, acc = try_split(members, voter, codes)
        groups = Counter(c for c in pred.values() if c)
        n_unknown = sum(1 for c in pred.values() if c is None)
        top_code, top_n = groups.most_common(1)[0] if groups else (None, 0)
        pred_share = top_n / len(members)
        coded_share = cc.most_common(1)[0][1] / n_coded if n_coded else 0.0
        info = dict(cluster_id=cid, ocr_codes=";".join(f"{c}:{n}" for c, n in cc.most_common()),
                    n_coded=n_coded, purity=round(coded_share, 3) if n_coded else "",
                    split_from="", suggested_code="",
                    evidence=f"kNN: {dict(groups.most_common())}, too far to call: {n_unknown}")
        conflicting = len(groups) > 1 and groups.most_common(2)[1][1] >= max(2, 0.05 * len(members))
        if not conflicting and top_code and (n_coded == 0 or cc.most_common(1)[0][0] == top_code):
            agrees = (n_coded >= MIN_CODED and coded_share >= READY_SHARE
                      and pred_share >= PRED_SHARE)
            info.update(status="ready" if agrees else "needs_review",
                        suggested_code=top_code if pred_share >= SUGGEST_SHARE else "")
        elif not groups:
            info["status"] = "needs_review"
        else:
            if acc is not None and acc >= SPLIT_ACCURACY and len(groups) > 1:
                info.update(status="split", evidence=f"split by code, kNN accuracy {acc:.0%}")
                for code, _ in groups.most_common():
                    sub = [m for m in members if pred[m] == code]
                    sc = Counter(codes[m] for m in sub if codes[m])
                    nc = sum(sc.values())
                    clusters[next_id] = dict(
                        cluster_id=next_id, members=sub, suggested_code=code,
                        status="ready" if sc[code] >= MIN_CODED else "needs_review",
                        ocr_codes=";".join(f"{c}:{n}" for c, n in sc.most_common()), n_coded=nc,
                        purity=round(sc[code] / nc, 3) if nc else "", split_from=cid)
                    centers[next_id] = X[sub].mean(0)
                    assign[sub] = next_id
                    next_id += 1
                # members too far from any known page stay behind, pending
                members = [m for m in members if pred[m] is None]
                for m in members:
                    page_status[m] = "pending"
            else:
                acc_txt = "no known pages to verify a split" if acc is None else f"split kNN accuracy only {acc:.0%}"
                info.update(status="pending", evidence=f"mixed ({dict(groups.most_common())}), {acc_txt}")
                for m in members:
                    page_status[m] = "pending"
        info["members"] = members
        clusters[cid] = info

    thresholds = {}
    for cid, info in clusters.items():
        ms = info["members"]
        info["n_members"] = len(ms)
        if not ms:
            continue
        d = np.linalg.norm(X[ms] - centers[cid], axis=1)
        thresholds[cid] = float(robust_threshold(d)) if len(ms) >= 5 else float(d.max() * 1.5 + 1e-6)
        info["n_outliers"] = 0
        for m, dm in zip(ms, d):
            page_code[m] = info["suggested_code"]
            if info["status"] == "pending":
                continue
            if dm > thresholds[cid]:
                page_status[m] = "outlier"
                info["n_outliers"] += 1
            else:
                page_status.setdefault(m, "ok")

    ocr_text = store.load_ocr_text()
    texts = []
    for f, p, rot in fronts:
        o = ocr_text.get((f, p, rot), {})
        texts.append(o.get("title", "") + "\n" + o.get("text", ""))
    variants, single = editions(clusters, assign, Z, raw, fronts, codes, page_status, texts)
    for v in variants.values():  # filing reuses these instead of re-deciding
        v["model"]["pages"] = {store.key(*fronts[i][:2]): (x, float(mg)) for i, x, mg in
                                 zip(v["idx"], v["labels"], v["model"]["margins"])}
    fv.save_models({code: v["model"] for code, v in variants.items()})
    for info in clusters.values():
        for m in info["members"]:
            page_code[m] = info["suggested_code"]
    for code, v in variants.items():
        print(f"editions of {code}: " + ", ".join(f"{code}_{x} {int((v['labels'] == x).sum())} pages"
                                                for x in v["model"]["letters"])
              + f" (silhouette {v['model']['silhouette']:.2f})")
    print("single layout: " + ", ".join(f"{c} ({'-' if s is None else f'{s:.2f}'})" for c, s in sorted(single.items())))

    # ---- outputs -------------------------------------------------------
    front_rows = []
    for m, (f, p, rot) in enumerate(fronts):
        cid = int(assign[m])
        front_rows.append(dict(file=f, page=p + 1, rotation=rot, cluster=cid,
                               dist=round(float(np.linalg.norm(X[m] - centers[cid])), 4),
                               status=page_status.get(m, "ok"), known_code=codes[m] or "",
                               known_source=kc[m][1], suggested_code=page_code.get(m, "")))
    store.write_csv(store.FRONT_PAGES_CSV, front_rows, PAGE_FIELDS)

    cluster_rows = []
    for cid in sorted(clusters):
        info = clusters[cid]
        ms = info["members"]
        info["row_type"] = "cluster"
        info["files"] = ";".join(sorted({fronts[m][0] for m in ms}))[:150]
        info["montage_file"] = f"front_clusters/cluster_{cid:03d}/thumbnail.png" if ms else ""
        info.setdefault("n_outliers", 0)
        info.setdefault("evidence", "")
        info["todo"] = todo_text(info)
        for f in USER_FIELDS:
            info[f] = ""
        cluster_rows.append(info)
    vrows = variant_rows(variants, fronts)
    for v in vrows:
        for f in USER_FIELDS:
            v[f] = ""
    new_members = {str(cid): {(fronts[m][0], fronts[m][1] + 1) for m in info["members"]}
                   for cid, info in clusters.items()}
    lost = carry_over(vrows + cluster_rows, old_rows, old_members, new_members)
    # labels already written onto pages (apply_cluster_labels / human) survive
    # any re-clustering: a cluster made almost entirely of such pages, all of
    # one form, comes pre-confirmed
    for r in cluster_rows:
        ms = r["members"]
        if not ms or r["confirmed"]:
            continue
        done = [labels.get((fronts[m][0], fronts[m][1])) for m in ms]
        done = [base_code(d["form_code"]) for d in done
                if d and d["source"] in store.PROTECTED_SOURCES and d["form_code"]]
        top = Counter(done).most_common(1)
        if top and top[0][1] >= CARRY_OVERLAP * len(ms) and base_code(r["suggested_code"] or top[0][0]) == top[0][0]:
            r["confirmed"] = "yes"
            r["notes"] = f"carried from earlier review: {top[0][1]}/{len(ms)} pages already confirmed {top[0][0]}"
            if not r["suggested_code"]:
                r["suggested_code"] = top[0][0]
    out_csv = store.FRONT_CSV
    if lost and not args.force:
        out_csv = store.FRONT_CSV.with_name("front_clusters.NEW.csv")
        print(f"WARNING: {len(lost)} filled-in rows of {store.FRONT_CSV.name} belong to clusters that "
              f"changed ({', '.join(r['cluster_id'] for r in lost[:10])}) - writing {out_csv.name} instead; "
              "merge by hand or rerun with --force")
    store.write_csv(out_csv, vrows + cluster_rows, CLUSTER_FIELDS)
    carried = sum(1 for r in vrows + cluster_rows if any(r[f] for f in USER_FIELDS))
    if carried:
        print(f"kept your entries on {carried} rows")
    if out_csv == store.FRONT_CSV and legacy_variants.exists():
        # the old stand-alone edition review; editions now live in this csv
        legacy_variants.unlink()
        shutil.rmtree(store.STORE / "variants", ignore_errors=True)

    with open(store.FRONT_MODEL, "wb") as fh:
        pickle.dump(dict(pca=pca, lda=lda, lda_scale=lda_scale, lda_weight=args.lda_weight,
                         hdr_weight=HDR_WEIGHT, centers=centers, thresholds=thresholds,
                         status={cid: c["status"] for cid, c in clusters.items()},
                         suggested={cid: c["suggested_code"] for cid, c in clusters.items()}), fh)

    if not args.no_images:
        if store.FRONT_DIR.exists():
            shutil.rmtree(store.FRONT_DIR)
        docs = DocCache(None)
        # pages of PDFs that cannot be found on this machine are left out of the montages
        avail = set(store.known_pdfs())
        try:
            for cid, info in clusters.items():
                ms = info["members"]
                if not ms:
                    continue
                d = np.linalg.norm(X[ms] - centers[cid], axis=1)
                order = [ms[i] for i in np.argsort(d)]
                pick = order[:6] + order[6:][-3:]
                if info["status"] == "pending":  # show every code present
                    for code in {codes[m] for m in ms if codes[m]}:
                        pick += [m for m in order if codes[m] == code][:2]
                    pick = list(dict.fromkeys(pick))[:12]
                sample = [dict(file=fronts[m][0], page=fronts[m][1], rot=fronts[m][2],
                               dist=float(np.linalg.norm(X[m] - centers[cid]))) for m in pick]
                cdir = store.FRONT_DIR / f"cluster_{cid:03d}"
                cdir.mkdir(parents=True, exist_ok=True)
                sample = [s for s in sample if s["file"] in avail]
                if not sample:
                    continue
                make_montage(docs, sample, cdir / "thumbnail.png")
                save_full_images(docs, sample, cdir / "full", zoom=FULL_ZOOM)
                write_samples(cdir, sample)
            for code, v in variants.items():
                model, idx, lab = v["model"], v["idx"], v["labels"]
                Zv = fv.embed(model["pca"], raw[idx])
                for g, x in enumerate(model["letters"]):
                    sel = np.where(lab == x)[0]
                    if not len(sel):
                        continue
                    d = np.linalg.norm(Zv[sel] - model["centroids"][g], axis=1)
                    near = sel[np.argsort(d)]
                    pick = list(near[:8]) + list(near[8:][-4:])
                    sample = [dict(file=fronts[idx[j]][0], page=fronts[idx[j]][1], rot=fronts[idx[j]][2],
                                   dist=float(np.linalg.norm(Zv[j] - model["centroids"][g]))) for j in pick]
                    vdir = store.FRONT_DIR / f"variants_{code}" / f"variant_{x}"
                    vdir.mkdir(parents=True, exist_ok=True)
                    sample = [s for s in sample if s["file"] in avail]
                    if not sample:
                        continue
                    make_montage(docs, sample, vdir / "thumbnail.png")
                    save_full_images(docs, sample, vdir / "full", zoom=FULL_ZOOM)
                    write_samples(vdir, sample)
        finally:
            docs.close_all()
        write_index(cluster_rows, vrows, single)

    st = Counter(c["status"] for c in clusters.values() if c["members"])
    print(f"\nclusters with members: {sum(st.values())} -> {dict(st)}")
    print(f"front pages: {dict(Counter(r['status'] for r in front_rows))}")
    print(f"wrote {out_csv}, {store.FRONT_PAGES_CSV}, {store.FRONT_MODEL}")


if __name__ == "__main__":
    main()
