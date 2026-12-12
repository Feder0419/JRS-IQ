"""Paths and I/O for the persistent page store (segmentation/program/store/).

Every page ever ingested keeps its fingerprints and OCR here, so later steps
(and pages imported later) never need to re-render old PDFs. Pages are
0-based in code and 1-based in every CSV a human reads.
"""
import csv
from collections import Counter
import json
import os
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STORE = HERE / "store"
# the PDFs live next to the segmentation folder; JRS_PDF_DIR points elsewhere
PDF_DIR = Path(os.environ.get("JRS_PDF_DIR") or HERE.parents[1] / "pdf")

TESSERACT_DEFAULTS = [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                      os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
                      "/usr/bin/tesseract", "/usr/local/bin/tesseract", "/opt/homebrew/bin/tesseract"]


def find_tesseract():
    """TESSERACT_CMD if set, else tesseract on PATH, else the usual install folders."""
    for c in [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"), *TESSERACT_DEFAULTS]:
        if c and Path(c).is_file():
            return c
    raise SystemExit("Tesseract OCR not found - install it (see segmentation/README.md, Setup) "
                     "or set TESSERACT_CMD to the full path of tesseract.exe")

PAGES_CSV = STORE / "pages.csv"            # per-page OCR summary
OCR_JSONL = STORE / "ocr.jsonl"            # per-page, per-orientation OCR text
FP_NPZ = STORE / "fingerprints.npz"        # per-page fingerprints, both orientations
LABELS_CSV = STORE / "page_labels.csv"     # page-level label library (truth)
LABEL_FIXES_CSV = STORE / "label_fixes.csv"
ROLES_CSV = STORE / "roles.csv"            # role + rotation decided for every page
ROLE_REVIEW_CSV = STORE / "role_review.csv"
FRONT_DIR = STORE / "front_clusters"
FRONT_CSV = STORE / "front_clusters.csv"
FRONT_PAGES_CSV = STORE / "front_pages.csv"
FRONT_MODEL = STORE / "front_model.pkl"
# optional list of PDFs to process, anywhere on disk (written by the GUI);
# machine-specific, so not in git
PDF_SOURCES_JSON = STORE / "pdf_sources.json"
# every PDF this machine has worked on, name -> path: pages of PDFs outside the
# current selection can still be shown (review screens, sample images)
PDF_LOCATIONS_JSON = STORE / "pdf_locations.json"
# PDFs already taken through stage 1: name -> size, modified time, pages. A
# selected PDF matching all three is skipped; anything else is processed.
PROCESSED_JSON = STORE / "processed_pdfs.json"

FP_KINDS = ("full0", "full180", "hdr0", "hdr180")

# page_labels.csv sources a person stands behind; never overwritten by
# bootstrap_labels.py and used as known form codes when clustering
PROTECTED_SOURCES = ("human", "cluster_confirmed")
TRUSTED_SOURCES = ("override",) + PROTECTED_SOURCES


def key(file, page):
    return f"{file}|{page}"


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_fingerprints():
    """-> (keys list, {kind: float32 array aligned with keys})"""
    if not FP_NPZ.exists():
        return [], {}
    with np.load(FP_NPZ, allow_pickle=False) as z:
        keys = list(z["keys"])
        arrays = {k: z[k].astype(np.float32) for k in FP_KINDS}
    return keys, arrays


def save_fingerprints(keys, arrays):
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = FP_NPZ.with_name("fingerprints.tmp.npz")
    np.savez_compressed(tmp, keys=np.array(keys), **{k: arrays[k].astype(np.float16) for k in FP_KINDS})
    tmp.replace(FP_NPZ)


def load_pages():
    """(file, 0-based page) -> pages.csv row with numeric fields parsed"""
    out = {}
    for r in read_csv(PAGES_CSV):
        r["page0"] = int(r["page"]) - 1
        for k in ("ink", "ocr_score0", "ocr_score180", "ocr_margin"):
            r[k] = float(r[k])
        r["ocr_rot"] = int(r["ocr_rot"])
        out[(r["file"], r["page0"])] = r
    return out


def load_ocr_text():
    """(file, 0-based page, rotation) -> {"title": str, "text": str}"""
    out = {}
    if OCR_JSONL.exists():
        with open(OCR_JSONL, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out[(d["file"], d["page"] - 1, d["rot"])] = d
    return out


def load_labels():
    """(file, 0-based page) -> page_labels.csv row"""
    out = {}
    for r in read_csv(LABELS_CSV):
        r["rotation"] = int(r["rotation"]) if r["rotation"] else None
        out[(r["file"], int(r["page"]) - 1)] = r
    return out


def load_roles():
    out = {}
    for r in read_csv(ROLES_CSV):
        r["rotation"] = int(r["rotation"])
        out[(r["file"], int(r["page"]) - 1)] = r
    return out


def read_pdf_sources():
    """The PDF list chosen in the GUI (store/pdf_sources.json): [absolute
    paths], or None when no list is set."""
    if not PDF_SOURCES_JSON.exists():
        return None
    data = json.loads(PDF_SOURCES_JSON.read_text(encoding="utf-8"))
    return [str(p) for p in data.get("files", [])]


def write_pdf_sources(paths):
    """Save the PDF list (None or [] removes it: back to PDF_DIR). File names
    must be unique - labels are keyed by file name."""
    if not paths:
        PDF_SOURCES_JSON.unlink(missing_ok=True)
        return
    paths = [str(Path(p).resolve()) for p in paths]
    names = [Path(p).name for p in paths]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"two selected PDFs share a file name: {', '.join(dup)}")
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = PDF_SOURCES_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps({"files": paths}, indent=2), encoding="utf-8")
    tmp.replace(PDF_SOURCES_JSON)
    remember_pdfs(paths)


def remember_pdfs(paths):
    """Add PDFs to store/pdf_locations.json (a later path for a name wins)."""
    known = {}
    if PDF_LOCATIONS_JSON.exists():
        known = json.loads(PDF_LOCATIONS_JSON.read_text(encoding="utf-8"))
    known.update({Path(p).name: str(Path(p).resolve()) for p in paths})
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = PDF_LOCATIONS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(known.items())), indent=2), encoding="utf-8")
    tmp.replace(PDF_LOCATIONS_JSON)


def known_pdfs():
    """name -> path of every PDF that can be opened: the remembered ones,
    those in PDF_DIR and the current selection (which wins)."""
    found = {p.name: p for p in PDF_DIR.glob("*.pdf")}
    if PDF_LOCATIONS_JSON.exists():
        for name, p in json.loads(PDF_LOCATIONS_JSON.read_text(encoding="utf-8")).items():
            if Path(p).is_file():
                found[name] = Path(p)
    found.update(pdf_sources())
    return dict(sorted(found.items()))


def pdf_sources(pdf_dir=None):
    """file name -> path of every PDF to work on. An explicit pdf_dir wins;
    otherwise the list chosen in the GUI (store/pdf_sources.json), which may
    point anywhere on disk; otherwise every PDF in PDF_DIR. Listed files that
    no longer exist are left out."""
    chosen = read_pdf_sources() if pdf_dir is None else None
    if chosen is not None:
        found = {Path(p).name: Path(p) for p in chosen if Path(p).is_file()}
    else:
        found = {p.name: p for p in Path(pdf_dir or PDF_DIR).glob("*.pdf")}
    return dict(sorted(found.items()))


def pdf_path(name):
    """Where to open a PDF by its file name (the name labels are keyed by)."""
    return pdf_sources().get(name) or known_pdfs().get(name, PDF_DIR / name)


def pdf_page_counts(pdf_dir=None):
    import fitz
    counts = {}
    for name, p in pdf_sources(pdf_dir).items():
        with fitz.open(p) as doc:
            counts[name] = len(doc)
    return counts


# ---------------------------------------------------------------- batches of PDFs

def pdf_stamp(path):
    st = Path(path).stat()
    return dict(size=st.st_size, mtime=int(st.st_mtime))


def read_processed():
    if not PROCESSED_JSON.exists():
        return {}
    return json.loads(PROCESSED_JSON.read_text(encoding="utf-8"))


def write_processed(reg):
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = PROCESSED_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(reg.items())), indent=2), encoding="utf-8")
    tmp.replace(PROCESSED_JSON)


def mark_processed(names, mode):
    """Record PDFs as taken through stage 1 (name, size, modified time)."""
    import time
    reg = read_processed()
    counts = Counter(r["file"] for r in read_csv(PAGES_CSV))
    for name in names:
        p = pdf_path(name)
        if p.exists():
            reg[name] = dict(pdf_stamp(p), pages=counts.get(name, 0), mode=mode,
                             processed=time.strftime("%Y-%m-%d %H:%M"))
    write_processed(reg)


def has_history():
    """True when earlier work exists to build on: fingerprints, page labels,
    a reviewed front-cluster table and its saved model."""
    if not (FP_NPZ.exists() and LABELS_CSV.exists() and FRONT_CSV.exists() and FRONT_MODEL.exists()):
        return False
    return any((r.get("confirmed") or "").strip() for r in read_csv(FRONT_CSV))


def history_files():
    """PDFs the history covers: those with front pages in the clusters."""
    return sorted({r["file"] for r in read_csv(FRONT_PAGES_CSV)})


def pdf_status(name, path, reg=None):
    """'done' (same name, size and modified time as when processed),
    'changed' (same name, different file) or 'new'."""
    reg = read_processed() if reg is None else reg
    old = reg.get(name)
    if not old:
        return "new"
    return "done" if pdf_stamp(path) == dict(size=old["size"], mtime=old["mtime"]) else "changed"


def plan_batch(sources=None):
    """-> {'done': [...], 'changed': [...], 'new': [...]} for the selected PDFs."""
    sources = pdf_sources() if sources is None else sources
    reg = read_processed()
    out = {"done": [], "changed": [], "new": []}
    for name, path in sources.items():
        out[pdf_status(name, path, reg)].append(name)
    return out


def adopt_history():
    """First run with this registry on an existing store: the PDFs the history
    covers count as processed (as they are on disk now)."""
    if PROCESSED_JSON.exists() or not has_history():
        return []
    names = [n for n in history_files() if pdf_path(n).exists()]
    mark_processed(names, "history")
    return names


def forget_files(names):
    """Drop every stored trace of these PDFs (a changed file is redone)."""
    names = set(names)
    if not names:
        return
    keys, arrays = load_fingerprints()
    keep = [i for i, k in enumerate(keys) if k.rsplit("|", 1)[0] not in names]
    if len(keep) != len(keys):
        save_fingerprints([keys[i] for i in keep], {k: v[keep] for k, v in arrays.items()})
    if OCR_JSONL.exists():
        with open(OCR_JSONL, encoding="utf-8") as f:
            lines = [ln for ln in f if json.loads(ln)["file"] not in names]
        tmp = OCR_JSONL.with_suffix(".tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        tmp.replace(OCR_JSONL)
    for path in (PAGES_CSV, LABELS_CSV, ROLES_CSV, FRONT_PAGES_CSV):
        if path.exists():
            with open(path, encoding="utf-8-sig") as f:
                fields = next(csv.reader(f))
            write_csv(path, [r for r in read_csv(path) if r["file"] not in names], fields)
    reg = read_processed()
    for n in names:
        reg.pop(n, None)
    write_processed(reg)
