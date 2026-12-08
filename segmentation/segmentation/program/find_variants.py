"""Form editions (layout variants): detection and assignment.

Some forms were printed in clearly different layouts over the years - H-3
switched to a denser layout with the certificates moved to page 2, U-1A
looks different in 1969 and 1981. cluster_fronts.py calls detect() for every
form code: the code's front pages are sub-clustered (k = 2..MAX_K, best
silhouette) and kept as a variant *candidate* when the groups separate well
(silhouette >= MIN_SILHOUETTE) and each group is a real share of the pages
(>= MIN_GROUP pages and >= MIN_GROUP_SHARE). Groups are lettered A, B, ...
in order of where they occur in the source files (A = earliest).

KMeans alone splits on whatever varies most, which for H-3 included scan
darkness: ~200 dark old-layout pages sat nearest the new-layout centre.
refine() therefore re-assigns every page: words that set one edition apart
from another are learnt from each group's typical pages, a page's OCR text
rules editions out, and among the rest its nearest clearly-assigned pages
vote. The per-page result is saved with the model and reused when filing.

Thresholds were set on this corpus: H-3 (0.35) and U-1A (0.38) are real
editions; P-3 (0.23) splits only on scan noise; 154-A and P-2 split off a
handful of odd scans that fail the group-size rule. A candidate is only a
proposal - a person confirms it on the "variants:<code>" row of
front_clusters.csv, and only confirmed variants are used when filing.
Editions that are really the same form are merged by giving them the same
name in that row's form_code (e.g. "A=old,B=old,C=new").
"""
import pickle
import re
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier

import store
from forms import base_code

VARIANTS_MODEL = store.STORE / "variants_model.pkl"
MAX_K = 3
K_TOLERANCE = 0.05
MIN_PAGES = 20
MIN_SILHOUETTE = 0.3
MIN_GROUP = 10
MIN_GROUP_SHARE = 0.1
N_COMPONENTS = 32
# refine(): OCR marker words + kNN re-assignment
WORD = re.compile(r"[A-Z]{5,}")
CORE_QUANTILE = 0.5   # pages nearer their centre than the group median are "typical"
MARKER_IN = 0.3
MARKER_OUT = 0.05
MIN_HITS = 2
KNN = 5
YES = {"yes", "y", "1", "true", "x", "ok", "是", "对"}
NO = {"no", "n", "0", "false", "否", "不是"}


def embed_model(raw):
    pca = PCA(n_components=min(N_COMPONENTS, len(raw) - 1), random_state=0).fit(raw)
    return pca


def embed(pca, raw):
    Z = pca.transform(raw)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def detect(raw, positions, texts=None, seed=0):
    """raw: upright fingerprints of one code's front pages; positions: sort key
    per page (file rank, page); texts: their OCR text (enables refine()).
    -> candidate dict or None, plus the best silhouette seen (for reporting
    even when rejected)."""
    n = len(raw)
    if n < MIN_PAGES:
        return None, None
    pca = embed_model(raw)
    Z = embed(pca, raw)
    fits = []
    for k in range(2, MAX_K + 1):
        if n < k * MIN_GROUP:
            break
        km = KMeans(k, n_init=20, random_state=seed).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        if sizes.min() < max(MIN_GROUP, MIN_GROUP_SHARE * n):
            continue
        fits.append((float(silhouette_score(Z, km.labels_)), km))
    if not fits:
        return None, None
    # fewest editions that score nearly as well as the best: H-3 scores 0.35
    # with 2 and 0.36 with 3, the third group being scan noise
    top = max(s for s, _ in fits)
    sil, km = next((s, km) for s, km in fits if s >= top - K_TOLERANCE)
    silhouettes = {km_.n_clusters: round(s, 3) for s, km_ in fits}
    if sil < MIN_SILHOUETTE:
        return None, sil
    k = km.n_clusters
    med = [np.median([positions[i] for i in np.where(km.labels_ == g)[0]]) for g in range(k)]
    letters = [None] * k
    for rank, g in enumerate(sorted(range(k), key=lambda g: med[g])):
        letters[g] = chr(ord("A") + rank)
    centroids = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    model = dict(pca=pca, centroids=centroids, letters=letters, silhouette=sil, silhouettes=silhouettes,
                 labels=[letters[g] for g in km.labels_])
    if texts is None:
        model.update(markers={(g, h): [] for g in letters for h in letters if g != h},
                     train_Z=Z.astype(np.float32), train_lab=np.array(model["labels"]),
                     margins=np.ones(n), n_moved=0, kmeans_labels=model["labels"])
        return model, sil
    model["_raw"] = raw
    return refine(model, Z, texts), sil


def nearest(model, raw):
    """-> (letters, margins) by nearest edition centre only. Kept for display
    (montage order); filing uses assign(), which is far more reliable."""
    Z = embed(model["pca"], raw)
    d = np.stack([np.linalg.norm(Z - c, axis=1) for c in model["centroids"]], 1)
    order = np.argsort(d, axis=1)
    rows = np.arange(len(d))
    margin = (d[rows, order[:, 1]] - d[rows, order[:, 0]]) / (d[rows, order[:, 1]] + 1e-9)
    return [model["letters"][g] for g in order[:, 0]], margin


def words(text):
    return set(WORD.findall((text or "").upper()))


def find_markers(W, labels, core, letters):
    """Words that tell edition g apart from edition h: printed on >= MARKER_IN
    of g's typical pages and on <= MARKER_OUT of h's. Learnt from the data,
    so nothing form-specific is hard-coded."""
    markers = {}
    for g in letters:
        for h in letters:
            if g == h:
                continue
            cg = [W[i] for i in range(len(W)) if core[i] and labels[i] == g]
            ch = [W[i] for i in range(len(W)) if core[i] and labels[i] == h]
            fg, fh = Counter(w for s in cg for w in s), Counter(w for s in ch for w in s)
            markers[(g, h)] = sorted(w for w, c in fg.items()
                                     if c / max(len(cg), 1) >= MARKER_IN and fh[w] / max(len(ch), 1) <= MARKER_OUT)
    return markers


def allowed(markers, letters, ws):
    """Editions this page's OCR text does not rule out: g is ruled out when the
    page shows >= MIN_HITS words that set some h apart from g and none that
    set g apart from h."""
    keep = set(letters)
    for g in letters:
        for h in letters:
            if g != h and len(ws & set(markers[(h, g)])) >= MIN_HITS and not ws & set(markers[(g, h)]):
                keep.discard(g)
    return keep or set(letters)


def assign(model, raw, texts):
    """-> (letters, margins). OCR words rule editions out; among the rest the
    fingerprint's nearest pages vote. margin: 1 = only one edition possible
    (OCR) or unanimous neighbours, 0 = tie."""
    Z = embed(model["pca"], raw)
    letters = model["letters"]
    knn = KNeighborsClassifier(min(KNN, len(model["train_lab"]))).fit(model["train_Z"], model["train_lab"])
    proba = knn.predict_proba(Z)
    cls = list(knn.classes_)
    out, margins = [], []
    for i, t in enumerate(texts):
        ok = allowed(model["markers"], letters, words(t))
        if len(ok) == 1:
            out.append(next(iter(ok))); margins.append(1.0)
            continue
        p = sorted(((proba[i][cls.index(x)] if x in cls else 0.0, x) for x in ok), reverse=True)
        out.append(p[0][1]); margins.append(float(p[0][0] - (p[1][0] if len(p) > 1 else 0.0)))
    return out, np.array(margins)


def refine(model, Z, texts):
    """KMeans proposes the editions but splits by whatever varies most - for
    H-3 that included scan darkness, so ~200 dark old-layout pages landed with
    the new layout. Re-assign every page: train a kNN on pages whose edition is
    clear (OCR leaves one edition, or a typical page OCR does not contradict)
    and let it decide the rest."""
    letters, lab = sorted(set(model["labels"])), np.array(model["labels"])
    d = np.stack([np.linalg.norm(Z - c, axis=1) for c in model["centroids"]], 1).min(1)
    core = np.zeros(len(Z), bool)
    for x in letters:
        g = lab == x
        core[g] = d[g] <= np.quantile(d[g], CORE_QUANTILE)
    W = [words(t) for t in texts]
    model["markers"] = find_markers(W, lab, core, letters)
    ok = [allowed(model["markers"], letters, w) for w in W]
    train, train_lab = [], []
    for i in range(len(Z)):
        if len(ok[i]) == 1:
            train.append(i); train_lab.append(next(iter(ok[i])))
        elif core[i] and lab[i] in ok[i]:
            train.append(i); train_lab.append(lab[i])
    model["train_Z"], model["train_lab"] = Z[train].astype(np.float32), np.array(train_lab)
    model["kmeans_labels"] = model["labels"]
    model["labels"], model["margins"] = assign(model, model.pop("_raw"), texts)
    model["n_moved"] = int(sum(a != b for a, b in zip(model["labels"], model["kmeans_labels"])))
    return model


def save_models(models):
    with open(VARIANTS_MODEL, "wb") as f:
        pickle.dump(models, f)


def variant_decisions():
    """From the variants:<code> rows of front_clusters.csv ->
    {code: (decision 'yes'/'no'/'', {letter: name})}"""
    out = {}
    for r in store.read_csv(store.FRONT_CSV):
        if r.get("row_type") != "variant":
            continue
        code = r["cluster_id"].split(":", 1)[1]
        c = (r.get("confirmed") or "").strip().lower()
        decision = "yes" if c in YES else "no" if c in NO else ""
        names = {}
        for part in (r.get("form_code") or "").replace(";", ",").split(","):
            if "=" in part:
                letter, name = (s.strip() for s in part.split("=", 1))
                if letter and name:
                    names[letter.upper()] = name
        out[code] = (decision, names)
    return out


class VariantModel:
    """Files a front page under the confirmed edition of its form."""

    def __init__(self):
        self.models = {}
        if VARIANTS_MODEL.exists():
            with open(VARIANTS_MODEL, "rb") as f:
                self.models = pickle.load(f)
        self.decisions = variant_decisions()
        self._fp = None

    def accepted(self, code):
        return self.decisions.get(code, ("", {}))[0] == "yes" and code in self.models

    def name(self, code, letter):
        return self.decisions.get(code, ("", {}))[1].get(letter, letter)

    def resolve(self, code, file, page, rotation):
        """-> (code to file under, margin or None). Keeps an explicit edition
        only if that form's split is confirmed; otherwise, when confirmed,
        uses the edition decided for the page in cluster_fronts.py (or
        assign() for a page added since), else drops to the base code."""
        if not code:
            return code, None
        base = base_code(code)
        if not self.accepted(base):
            return base, None
        if "_" in code:
            letter = code.split("_", 1)[1]
            return f"{base}_{self.name(base, letter)}", None
        model = self.models[base]
        known = model.get("pages", {}).get(store.key(file, page))
        if known:  # decided when the editions were built
            return f"{base}_{self.name(base, known[0])}", known[1]
        if self._fp is None:
            keys, arrays = store.load_fingerprints()
            self._fp = ({k: i for i, k in enumerate(keys)}, arrays, store.load_ocr_text())
        kidx, arrays, ocr = self._fp
        from cluster_fronts import HDR_WEIGHT
        i = kidx[store.key(file, page)]
        raw = np.hstack([arrays[f"full{rotation}"][i], HDR_WEIGHT * arrays[f"hdr{rotation}"][i]])[None]
        o = ocr.get((file, page, rotation), {})
        letters, margin = assign(model, raw, [o.get("title", "") + "\n" + o.get("text", "")])
        return f"{base}_{self.name(base, letters[0])}", float(margin[0])
