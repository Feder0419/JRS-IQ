"""Batch mode, step 4: file the front pages of a new batch of PDFs.

The history - the clusters already reviewed in front_clusters.csv and the
model cluster_fronts.py saved with them (front_model.pkl) - stays as it is:

  1. each new front page is projected the way the history was; if it sits
     within a cluster's usual distance of that cluster's centre (the cluster's
     own outlier threshold) and its title OCR does not name another form, it
     joins that cluster - and so takes over the cluster's confirmed form type
     when stage2.py applies the review;
  2. the remaining pages are clustered among themselves (average linkage, cut
     at the history's typical cluster spread) into new clusters numbered after
     the existing ones; each gets a suggested form type from its pages' title
     OCR and from the nearest known pages of the history, and a status
     (ready / needs_review) like cluster_fronts.py gives;
  3. a new cluster suggested as a form that has editions, but unlike all of
     them, is marked "maybe a new edition" for the Form editions comparison.

New clusters are appended to front_clusters.csv (to review in the app), their
pages to front_pages.csv, and their centres to front_model.pkl so the next
batch can join them. Rerunning with the same PDFs replaces what an earlier
run of this script added for them, unless a person already confirmed it.

Usage:
    python assign_fronts.py FILE.pdf [FILE.pdf ...]
"""
import argparse
import pickle
from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering

import find_variants as fv
import store
from cluster_fronts import (CLUSTER_FIELDS, MIN_CODED, PAGE_FIELDS, PRED_SHARE, READY_SHARE, SUGGEST_SHARE,
                            CodeVoter, robust_threshold, todo_text, write_samples)
from apply_cluster_labels import cluster_value
from forms import base_code
from stage1_discover import DocCache, make_montage, save_full_images

FULL_ZOOM = 2.0
CUT = 1.5          # new clusters: average-linkage cut, x the history's median cluster threshold
NEW_EDITION = 1.0  # x the edition's own 95th-percentile neighbour distance
BATCH_TAG = "new batch"
YES = {"yes", "y", "1", "true", "x", "ok", "是", "对"}


def embed(model, arrays, rows, rots):
    up = lambda kind: np.where((rots == 0)[:, None], arrays[f"{kind}0"][rows], arrays[f"{kind}180"][rows])
    raw = np.hstack([up("full"), model["hdr_weight"] * up("hdr")])
    Z = model["pca"].transform(raw)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    if model["lda"] is not None:
        L = model["lda"].transform(Z) / model["lda_scale"]
        return np.hstack([Z, model["lda_weight"] * L]), raw
    return Z, raw


def cluster_code(r):
    """The form a cluster stands for (as apply_cluster_labels.py reads the
    review): a base code, "mixed", or "" when unknown / not fronts."""
    if (r.get("confirmed") or "").strip().lower() in YES:
        v = cluster_value(r)
    else:
        v = r.get("suggested_code") or ""
    if v.lower() == "mixed" or r.get("status") == "pending":
        return "mixed"
    return "" if not v or v.lower() in ("continuation", "ignore") else base_code(v)


def new_edition_check(code, raw_members, models):
    """-> text if these pages look unlike every edition of <code>."""
    m = models.get(code)
    if not m or "train_Z" not in m:
        return ""
    T = m["train_Z"]
    Z = fv.embed(m["pca"], raw_members)
    d = np.sqrt(((Z[:, None, :] - T[None, :, :]) ** 2).sum(-1)).min(1)
    # the history's own spread: each training page to its nearest other page
    sample = T[:: max(1, len(T) // 400)]
    dd = np.sqrt(((sample[:, None, :] - T[None, :, :]) ** 2).sum(-1))
    dd[dd < 1e-9] = np.inf
    ref = float(np.percentile(dd.min(1), 95))
    if np.median(d) > NEW_EDITION * ref:
        return f"maybe a new edition of {code} (unlike {'/'.join(code + '_' + x for x in m['letters'])})"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    batch = set(args.files)

    with open(store.FRONT_MODEL, "rb") as f:
        model = pickle.load(f)
    keys, arrays = store.load_fingerprints()
    kidx = {k: i for i, k in enumerate(keys)}
    roles = store.load_roles()
    labels = store.load_labels()
    pages = store.load_pages()

    # ---- history, minus whatever an earlier run of this script added for the batch
    cl_rows = store.read_csv(store.FRONT_CSV)
    hist_pages = [r for r in store.read_csv(store.FRONT_PAGES_CSV) if r["file"] not in batch]
    live = Counter(r["cluster"] for r in hist_pages)
    dropped = [r["cluster_id"] for r in cl_rows if r.get("row_type", "cluster") == "cluster"
               and BATCH_TAG in (r.get("evidence") or "") and not live[r["cluster_id"]]
               and not (r.get("confirmed") or "").strip()]
    cl_rows = [r for r in cl_rows if r.get("cluster_id") not in dropped]
    for cid in dropped:
        for d in ("centers", "thresholds", "status", "suggested"):
            model[d].pop(int(cid), None)
    by_id = {r["cluster_id"]: r for r in cl_rows if r.get("row_type", "cluster") == "cluster"}
    cids = sorted(c for c in model["centers"] if str(c) in by_id)
    C = np.stack([model["centers"][c] for c in cids])
    thr = np.array([model["thresholds"].get(c, 0.0) for c in cids])
    ccode = {c: cluster_code(by_id[str(c)]) for c in cids}

    # ---- the batch's front pages
    fronts = sorted((f, p, r["rotation"]) for (f, p), r in roles.items() if r["role"] == "front" and f in batch)
    if not fronts:
        print("no front pages in these PDFs - nothing to file")
        return
    rows = np.array([kidx[store.key(f, p)] for f, p, _ in fronts])
    rots = np.array([rot for _, _, rot in fronts])
    X, raw = embed(model, arrays, rows, rots)

    def known(f, p, rot):
        lab = labels.get((f, p))
        if lab and lab["source"] in store.TRUSTED_SOURCES and lab["form_code"]:
            return base_code(lab["form_code"]), lab["source"]
        code = (pages.get((f, p)) or {}).get(f"title_code{rot}")
        return (code, "ocr") if code else ("", "")
    kc = [known(*fp) for fp in fronts]

    d = np.sqrt(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    near = d.argmin(1)
    joined, pool, refused = {}, [], 0
    for m in range(len(fronts)):
        j = near[m]
        if d[m, j] <= thr[j]:
            if kc[m][0] and ccode[cids[j]] and base_code(kc[m][0]) != ccode[cids[j]]:
                # its title names another form (or the cluster is a mix of forms)
                refused += 1  # its title names another form
                pool.append(m)
            else:
                joined[m] = cids[j]
        else:
            pool.append(m)
    print(f"{len(fronts)} new front pages: {len(joined)} join existing clusters, {len(pool)} are new layouts"
          + (f" ({refused} close to a cluster of another form by title)" if refused else ""))
    if joined:
        jc = Counter(joined.values())
        print("  joined: " + ", ".join(f"cluster {c} ({ccode[c] or '?'}) +{n}" for c, n in jc.most_common(12))
              + (" ..." if len(jc) > 12 else ""))

    # ---- new clusters from the rest
    new = {}
    if pool:
        P = X[pool]
        cut = CUT * float(np.median([t for t in model["thresholds"].values() if t > 0]))
        if len(pool) == 1:
            lab = np.zeros(1, int)
        else:
            lab = AgglomerativeClustering(n_clusters=None, distance_threshold=cut, linkage="average").fit(P).labels_
        # history pages with a known code vote for the new clusters' form
        hp = [(r["file"], int(r["page"]) - 1, int(r["rotation"])) for r in hist_pages]
        hrows = np.array([kidx[store.key(f, p)] for f, p, _ in hp])
        hX, _ = embed(model, arrays, hrows, np.array([rot for _, _, rot in hp]))
        hcodes = []
        for r in hist_pages:
            lab_ = labels.get((r["file"], int(r["page"]) - 1))
            if lab_ and lab_["source"] in store.TRUSTED_SOURCES and lab_["form_code"]:
                hcodes.append(base_code(lab_["form_code"]))
            else:
                hcodes.append(r.get("known_code") or None)
        voter = CodeVoter(np.vstack([hX, P]), hcodes + [kc[m][0] or None for m in pool])
        next_id = max(int(c) for c in by_id) + 1
        for g in sorted(set(lab), key=lambda g: -(lab == g).sum()):
            idx = np.where(lab == g)[0]
            ms = [pool[i] for i in idx]
            cc = Counter(kc[m][0] for m in ms if kc[m][0])
            votes = Counter(v for v in (voter.vote(len(hX) + i) for i in idx) if v)
            n_coded = sum(cc.values())
            top = (cc or votes).most_common(1)[0][0] if (cc or votes) else ""
            pred_share = sum(1 for i, m in zip(idx, ms) if (kc[m][0] or voter.vote(len(hX) + i)) == top) / len(ms)
            coded_share = cc[top] / n_coded if n_coded else 0.0
            ready = bool(top) and n_coded >= MIN_CODED and coded_share >= READY_SHARE and pred_share >= PRED_SHARE
            centre = P[idx].mean(0)
            dist = np.linalg.norm(P[idx] - centre, axis=1)
            info = dict(row_type="cluster", cluster_id=next_id, members=ms,
                        status="ready" if ready else "needs_review",
                        suggested_code=top if top and (pred_share >= SUGGEST_SHARE or ready) else "",
                        ocr_codes=";".join(f"{c}:{n}" for c, n in cc.most_common()), n_coded=n_coded,
                        purity=round(coded_share, 3) if n_coded else "",
                        evidence=f"{BATCH_TAG}: {len(ms)} pages unlike every earlier cluster; "
                                 f"title OCR {dict(cc.most_common())}, nearest known pages {dict(votes.most_common())}",
                        split_from="", uncertain="" if ready else "form type", variant_share="")
            if len(cc) > 1 and cc.most_common(2)[1][1] >= max(2, 0.05 * len(ms)):
                info["uncertain"] = "titles name several forms"
                info["status"] = "needs_review"
            if info["suggested_code"]:
                flag = new_edition_check(info["suggested_code"], raw[ms], fv_models())
                if flag:
                    info["uncertain"] = (info["uncertain"] + " + " if info["uncertain"] else "") + flag
            thr_new = float(robust_threshold(dist)) if len(ms) >= 5 else float(dist.max() * 1.5 + 1e-6)
            info["n_outliers"] = int((dist > thr_new).sum()) if len(ms) >= 5 else 0
            info["_dist"], info["_thr"], info["_centre"] = dist, thr_new, centre
            new[next_id] = info
            next_id += 1
        print(f"  {len(new)} new cluster(s): " + ", ".join(
            f"{c} ({i['suggested_code'] or '?'}, {len(i['members'])} p, {i['status']})" for c, i in list(new.items())[:15])
              + (" ..." if len(new) > 15 else ""))

    # ---- second look: a page that joined an old cluster but sits closer to,
    # and within the spread of, one of the new clusters moves there (the new
    # layouts did not exist yet when it was placed)
    moved = 0
    if new and joined:
        nids = list(new)
        NC = np.stack([new[c]["_centre"] for c in nids])
        nthr = np.array([new[c]["_thr"] for c in nids])
        for m in list(joined):
            dn = np.linalg.norm(NC - X[m], axis=1)
            k = int(dn.argmin())
            if dn[k] <= nthr[k] and dn[k] < d[m, cids.index(joined[m])]:
                info = new[nids[k]]
                info["members"].append(m)
                info["_dist"] = np.append(info["_dist"], dn[k])
                del joined[m]
                moved += 1
        if moved:
            print(f"  {moved} of the joined pages are closer to a new cluster - moved there")

    # ---- outputs
    page_rows = list(hist_pages)
    for m, cid in joined.items():
        f, p, rot = fronts[m]
        page_rows.append(dict(file=f, page=p + 1, rotation=rot, cluster=cid,
                              dist=round(float(d[m, cids.index(cid)]), 4), status="ok",
                              known_code=kc[m][0], known_source=kc[m][1], suggested_code=ccode[cid]))
    for cid, info in new.items():
        for m, dm in zip(info["members"], info["_dist"]):
            f, p, rot = fronts[m]
            page_rows.append(dict(file=f, page=p + 1, rotation=rot, cluster=cid, dist=round(float(dm), 4),
                                  status="outlier" if len(info["members"]) >= 5 and dm > info["_thr"] else "ok",
                                  known_code=kc[m][0], known_source=kc[m][1], suggested_code=info["suggested_code"]))
    page_rows.sort(key=lambda r: (r["file"], int(r["page"])))
    store.write_csv(store.FRONT_PAGES_CSV, page_rows, PAGE_FIELDS)

    members = Counter(str(r["cluster"]) for r in page_rows)
    files = {}
    for r in page_rows:
        files.setdefault(str(r["cluster"]), set()).add(r["file"])
    added = Counter(str(c) for c in joined.values())
    for r in cl_rows:
        if r.get("row_type", "cluster") != "cluster":
            continue
        cid = r["cluster_id"]
        r["n_members"] = members.get(cid, 0)
        r["files"] = ";".join(sorted(files.get(cid, ())))[:150]
        if added[cid]:
            r["evidence"] = (r.get("evidence") or "") + f"; +{added[cid]} pages from {BATCH_TAG} {sorted({fronts[m][0] for m, c in joined.items() if str(c) == cid})[0]}..."
    for cid, info in new.items():
        row = {k: info.get(k, "") for k in CLUSTER_FIELDS}
        row.update(n_members=len(info["members"]), todo=todo_text(info),
                   files=";".join(sorted({fronts[m][0] for m in info["members"]}))[:150],
                   montage_file=f"front_clusters/cluster_{cid:03d}/thumbnail.png",
                   form_code="", confirmed="", notes="")
        cl_rows.append(row)
        model["centers"][cid] = info["_centre"]
        model["thresholds"][cid] = info["_thr"]
        model["status"][cid] = info["status"]
        model["suggested"][cid] = info["suggested_code"]
    store.write_csv(store.FRONT_CSV, cl_rows, CLUSTER_FIELDS)
    with open(store.FRONT_MODEL, "wb") as fh:
        pickle.dump(model, fh)

    if new and not args.no_images:
        docs = DocCache(None)
        avail = set(store.known_pdfs())
        try:
            for cid, info in new.items():
                order = [info["members"][i] for i in np.argsort(info["_dist"])]
                pick = order[:6] + order[6:][-3:]
                sample = [dict(file=fronts[m][0], page=fronts[m][1], rot=fronts[m][2],
                               dist=float(info["_dist"][info["members"].index(m)])) for m in pick
                          if fronts[m][0] in avail]
                if not sample:
                    continue
                cdir = store.FRONT_DIR / f"cluster_{cid:03d}"
                cdir.mkdir(parents=True, exist_ok=True)
                make_montage(docs, sample, cdir / "thumbnail.png")
                save_full_images(docs, sample, cdir / "full", zoom=FULL_ZOOM)
                write_samples(cdir, sample)
        finally:
            docs.close_all()
    todo = sum(1 for i in new.values())
    print(f"wrote {store.FRONT_CSV.name} ({todo} new cluster(s) to review), {store.FRONT_PAGES_CSV.name}, "
          f"{store.FRONT_MODEL.name}")


_FV = None


def fv_models():
    global _FV
    if _FV is None:
        _FV = fv.VariantModel().models
    return _FV


if __name__ == "__main__":
    main()
