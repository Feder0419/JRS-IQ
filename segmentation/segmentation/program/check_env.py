"""Check that this machine can run the pipeline, and say what is missing.

Checks the Python version, the packages in requirements.txt, Tesseract OCR,
the PDFs (names and page counts as the stored labels expect), the cached
data in store/ and the folder (OneDrive locks files while syncing).
Read-only - changes nothing.

Usage:
    python check_env.py
"""
import importlib.metadata as md
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQ = HERE.parent / "requirements.txt"
IMPORT_NAME = {"scikit-learn": "sklearn", "pymupdf": "fitz", "opencv-python": "cv2", "pillow": "PIL"}
CACHES = {  # file -> what needs it
    "fingerprints.npz": "classify_roles, cluster_fronts, edition of new pages",
    "ocr.jsonl": "cluster_fronts (edition words), ingest --recode",
    "variants_model.pkl": "segment_records (filing by edition)",
    "front_model.pkl": "assigning newly imported pages to clusters",
    "pages.csv": "every step", "page_labels.csv": "every step", "roles.csv": "stage 2",
    "front_clusters.csv": "stage 2 (the review)", "front_pages.csv": "stage 2",
}

problems, warnings = [], []


def ok(msg):
    print(f"  [ok]   {msg}")


def bad(msg, fix):
    print(f"  [FAIL] {msg}\n         -> {fix}")
    problems.append(msg)


def warn(msg, fix):
    print(f"  [warn] {msg}\n         -> {fix}")
    warnings.append(msg)


def main():
    print("Python")
    v = sys.version_info
    if v[:2] == (3, 13):
        ok(f"Python {sys.version.split()[0]} ({'64' if sys.maxsize > 2**32 else '32'}-bit)")
    else:
        bad(f"Python {v.major}.{v.minor} - the pinned packages are for 3.13",
            "install Python 3.13 (64-bit) from python.org, then rerun setup.bat")
    if sys.prefix == sys.base_prefix:
        warn("not running inside a virtual environment", "run setup.bat, then .venv\\Scripts\\activate")

    print("\nPackages (requirements.txt)")
    for line in REQ.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line.strip())
        if not m:
            continue
        name, want = m.groups()
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            bad(f"{name} not installed", "pip install -r requirements.txt")
            continue
        if have != want:
            warn(f"{name} {have} (expected {want})", "pip install -r requirements.txt")
        else:
            ok(f"{name} {have}")
        if name in IMPORT_NAME:
            try:
                __import__(IMPORT_NAME[name])
            except Exception as e:  # installed but broken (e.g. missing VC++ runtime)
                bad(f"{name} is installed but does not import: {e}", "reinstall it; on Windows install the "
                    "Microsoft Visual C++ Redistributable (x64)")

    sys.path.insert(0, str(HERE))
    import store

    print("\nTesseract OCR")
    try:
        exe = store.find_tesseract()
        import subprocess
        out = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.splitlines()
        ok(f"{exe} ({out[0] if out else 'version unknown'})")
        if out and not out[0].startswith("tesseract v5"):
            warn("not Tesseract 5 - OCR results will differ from the stored ones",
                 "install Tesseract 5 (UB Mannheim build)")
    except SystemExit as e:
        bad(str(e), "install Tesseract 5 to C:\\Program Files\\Tesseract-OCR, or set TESSERACT_CMD")

    chosen = store.read_pdf_sources()
    print(f"\nPDFs ({'selected list: ' + str(store.PDF_SOURCES_JSON) if chosen is not None else store.PDF_DIR})")
    expected = {}
    if store.PAGES_CSV.exists():
        for r in store.read_csv(store.PAGES_CSV):
            expected[r["file"]] = max(expected.get(r["file"], 0), int(r["page"]))
    if chosen is None and not store.PDF_DIR.is_dir():
        bad(f"folder {store.PDF_DIR} does not exist",
            "choose the PDFs in the GUI, create the folder and copy the PDFs in, or set JRS_PDF_DIR")
    else:
        for p in chosen or []:
            if not Path(p).is_file():
                bad(f"selected PDF not found: {p}", "reselect it in the GUI (moved or renamed?)")
        try:
            counts = store.pdf_page_counts()
        except Exception as e:
            counts = {}
            bad(f"cannot open the PDFs: {e}", "check the files are complete copies")
        for f, n in sorted(expected.items()):
            if f not in counts:
                if chosen is not None:
                    print(f"  [--]   {f} (in the store, not selected - skipped)")
                else:
                    bad(f"missing: {f}", "choose it in the GUI (Choose PDFs to process), or copy it into the pdf folder with exactly this name")
            elif counts[f] != n:
                bad(f"{f}: {counts[f]} pages, the labels expect {n}", "it is a different or incomplete copy")
            else:
                ok(f"{f} ({n} pages) - {store.pdf_path(f)}")
        for f in sorted(set(counts) - set(expected)):
            warn(f"new PDF not yet in the store: {f}", "stage1.py will ingest it (OCR takes a while)")

    print(f"\nCached data ({store.STORE})")
    for name, used in CACHES.items():
        p = store.STORE / name
        if p.exists():
            ok(f"{name} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            bad(f"{name} missing - needed by {used}", "git pull (it is in the repository)")

    print("\nFolder")
    if "onedrive" in str(HERE).lower():
        warn(f"the project is inside OneDrive ({HERE})",
             "move it outside OneDrive (e.g. C:\\JRS-IQ): syncing locks files and stops writes")
    else:
        ok(str(HERE.parents[1]))

    print("\n" + ("All good - run python stage1.py / stage2.py." if not problems else
                  f"{len(problems)} problem(s) to fix first.")
          + (f" {len(warnings)} warning(s)." if warnings else ""))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
