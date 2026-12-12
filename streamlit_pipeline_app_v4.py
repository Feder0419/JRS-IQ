from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
SEG_ROOT = ROOT / "Segmentation"
SEG_CODE = SEG_ROOT / "segmentation"
SEG_PROGRAM = SEG_CODE / "program"
SEG_PDF = SEG_ROOT / "pdf"
SEG_OUTPUT = SEG_ROOT / "segmented_form"
STORE = SEG_PROGRAM / "store"
DISCOVERY = SEG_PROGRAM / "discovery_full"
EXT_ROOT = ROOT / "Extraction"
EXT_OCR = EXT_ROOT / "OCR"
EXT_INPUT = EXT_OCR / "pdfs_to_process"
EXT_OUTPUT = EXT_OCR / "output"
sys.path.insert(0, str(EXT_ROOT / "db"))
import db_view # noqa: E402
sys.path.insert(0, str(SEG_PROGRAM))
import store as seg_store  # noqa: E402  - the segmentation pipeline's paths and PDF selection
sys.path.insert(0, str(ROOT))
import review_ui  # noqa: E402  - the review screens (clusters, editions, mixed pages, suspects)
import extraction_ui  # noqa: E402  - extraction run, progress and field review
import app_settings  # noqa: E402  - API keys and MongoDB connection (Setup page)
import setup_ui  # noqa: E402

PAGES: dict = {}  # st.Page objects by name, filled in main() for st.page_link

# Field extraction needs PaddleOCR, whose numpy/opencv versions clash with the
# pinned segmentation ones, so it runs in its own environment when present.
EXT_PYTHON = ROOT / ".venv-ocr" / "Scripts" / "python.exe"

# File/folder dialogs run in a child process: tkinter must own its main thread,
# which Streamlit's script thread is not.
PICKER = r"""
import json, sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
if sys.argv[1] == "files":
    got = list(filedialog.askopenfilenames(title="Choose PDFs to process",
                                           filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]))
else:
    d = filedialog.askdirectory(title="Choose a folder of PDFs")
    got = [d] if d else []
print(json.dumps(got))
"""


def ensure_dirs() -> None:
    for path in (SEG_PDF, EXT_INPUT):
        path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_script(label: str, script: Path, cwd: Path, args: list[str] | None = None,
               python: Path | None = None) -> None:
    args = args or []
    # Run Python unbuffered so progress appears as the script prints it.
    command = [str(python or sys.executable), "-u", str(script), *args]
    # the scripts print non-ASCII text; a pipe on a Chinese/other-locale Windows
    # would otherwise default to the ANSI code page and crash on it
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    st.code(" ".join(f'"{x}"' if " " in x else x for x in command), language="powershell")
    started = time.perf_counter()
    log = st.empty()
    output_lines: list[str] = []
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.append(line)
            # A placeholder is replaced on each update; avoid recreating a
            # keyed widget for every line, which triggers duplicate-key errors.
            log.code("".join(output_lines))
        returncode = process.wait()
    except Exception as exc:
        st.error(f"Could not run {label}: {exc}")
        return
    elapsed = time.perf_counter() - started
    if not output_lines:
        log.code("(no output)")
    if returncode == 0:
        st.success(f"{label} completed in {elapsed:.1f}s")
    else:
        st.error(f"{label} failed with exit code {returncode} after {elapsed:.1f}s")


def csv_editor(title: str, path: Path, required: list[str] | None = None,
               mark_human: bool = False, height: int = 360) -> None:
    st.subheader(title)
    st.caption(rel(path))
    if not path.exists():
        st.info("File does not exist yet.")
        return
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return
    if required:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            return
    edited = st.data_editor(frame, num_rows="dynamic", width="stretch", height=height,
                            key=f"editor_{path.as_posix()}")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save changes", key=f"save_{path.as_posix()}"):
            out = edited.copy()
            if mark_human and "source" in out.columns:
                original = frame.reindex(out.index)
                changed = (out.fillna("") != original.fillna("")).any(axis=1)
                out.loc[changed, "source"] = "human"
            tmp = path.with_suffix(path.suffix + ".tmp")
            try:
                out.to_csv(tmp, index=False, encoding="utf-8-sig")
                tmp.replace(path)
                st.success("Saved.")
                st.rerun()
            except Exception as exc:
                if tmp.exists():
                    tmp.unlink()
                st.error(f"Could not save: {exc}")
    with col2:
        st.write(f"Rows: {len(edited)}")


def json_editor(title: str, path: Path) -> None:
    st.subheader(title)
    st.caption(rel(path))
    if not path.exists():
        st.info("File does not exist yet.")
        return
    raw = path.read_text(encoding="utf-8")
    edited = st.text_area("JSON", raw, height=500, key=f"json_{path.as_posix()}")
    if st.button("Validate and save JSON", key=f"save_json_{path.as_posix()}"):
        try:
            parsed = json.loads(edited)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(path)
            st.success("Valid JSON saved.")
            st.rerun()
        except Exception as exc:
            st.error(f"JSON was not saved: {exc}")


def show_images(folder: Path, title: str, limit: int = 30) -> None:
    st.subheader(title)
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if folder.exists() else []
    if not images:
        st.info("No images found yet.")
        return
    selected = st.selectbox("Image", images[:limit], format_func=rel, key=f"img_{folder}")
    st.image(str(selected), caption=rel(selected), use_container_width=True)


def show_html(path: Path, height: int = 700, show_title: bool = True,
              show_open_button: bool = True) -> None:
    if show_title:
        st.subheader(path.name)
    if not path.exists():
        st.info("File does not exist yet.")
        return
    if show_open_button and st.button("Open in browser", key=f"open_html_{path.as_posix()}"):
        try:
            if webbrowser.open(path.resolve().as_uri(), new=2):
                st.success("Opened in the default browser on the machine running Streamlit.")
            else:
                st.error("Could not open a browser. Open this file directly: " + str(path.resolve()))
        except Exception as exc:
            st.error(f"Could not open the file in a browser: {exc}")
    html = path.read_text(encoding="utf-8", errors="replace")
    components.html(html, height=height, scrolling=True)


def pick_paths(kind: str) -> list[str]:
    """Open a native file ('files') or folder ('folder') dialog on this computer."""
    try:
        done = subprocess.run([sys.executable, "-c", PICKER, kind], capture_output=True, text=True,
                              timeout=900)
        return json.loads(done.stdout.strip() or "[]")
    except Exception as exc:
        st.error(f"Could not open the file dialog ({exc}). Paste the paths below instead.")
        return []


@st.cache_data(show_spinner=False)
def pdf_info(path: str, mtime: float) -> tuple[int | None, float]:
    """(pages, size MB) of a PDF; cached per file version."""
    import fitz
    try:
        with fitz.open(path) as doc:
            pages = len(doc)
    except Exception:
        pages = None
    return pages, round(Path(path).stat().st_size / 1048576, 1)


def add_to_selection(paths: list[str], recursive: bool = False) -> None:
    current = st.session_state.pdf_selection
    for raw in paths:
        p = Path(raw.strip().strip('"')).expanduser()
        if not raw.strip():
            continue
        if p.is_dir():
            found = sorted(p.rglob("*.pdf") if recursive else p.glob("*.pdf"))
            if not found:
                st.warning(f"No PDFs in {p}")
            current += [str(f.resolve()) for f in found]
        elif p.is_file() and p.suffix.lower() == ".pdf":
            current.append(str(p.resolve()))
        else:
            st.warning(f"Not a PDF or folder: {raw}")
    st.session_state.pdf_selection = list(dict.fromkeys(current))


def pdf_selection() -> None:
    """Choose which PDFs the pipeline works on, wherever they are on disk.
    Nothing is copied: the list is saved to store/pdf_sources.json and every
    segmentation script opens the files in place."""
    st.subheader("Choose PDFs to process")
    saved = seg_store.read_pdf_sources()
    if "pdf_selection" not in st.session_state:
        st.session_state.pdf_selection = list(saved or [])

    if saved is None:
        st.info(f"Now processing: every PDF in the default folder {rel(seg_store.PDF_DIR)}. "
                "Pick files below to work on PDFs anywhere on this computer instead - nothing is copied.")
    else:
        st.success(f"Now processing: {len(saved)} selected PDF(s), read in place "
                   f"(saved in {rel(seg_store.PDF_SOURCES_JSON)}).")

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("Add PDF files...", key="pick_pdf_files"):
            add_to_selection(pick_paths("files"))
    with c2:
        if st.button("Add a folder...", key="pick_pdf_folder"):
            add_to_selection(pick_paths("folder"), st.session_state.get("pick_recursive", False))
    with c3:
        st.checkbox("Include subfolders when adding a folder", key="pick_recursive")
    with st.expander("Or paste paths (files or folders, one per line)"):
        pasted = st.text_area("Paths", key="pdf_paste", height=100, label_visibility="collapsed")
        if st.button("Add pasted paths", key="add_pasted"):
            add_to_selection(pasted.splitlines(), st.session_state.get("pick_recursive", False))

    reg = seg_store.read_processed()
    history = seg_store.has_history()
    rows = []
    for p in st.session_state.pdf_selection:
        path = Path(p)
        exists = path.is_file()
        pages, size = pdf_info(p, path.stat().st_mtime) if exists else (None, None)
        rows.append({"process": True, "file": path.name, "pages": pages, "size_mb": size,
                     "status": ("missing" if not exists else "unreadable" if pages is None else {
                         "done": "already processed - skipped",
                         "changed": "changed since processed - redone",
                         "new": "new - will be processed"}[seg_store.pdf_status(path.name, path, reg)]),
                     "folder": str(path.parent)})
    if not rows:
        st.caption("No PDFs picked yet.")
    else:
        table = st.data_editor(pd.DataFrame(rows), width="stretch", hide_index=True, key="pdf_selection_table",
                               disabled=["file", "pages", "size_mb", "status", "folder"],
                               column_config={"process": st.column_config.CheckboxColumn("process")})
        keep = [p for p, use in zip(st.session_state.pdf_selection, table["process"]) if use]
        names = [Path(p).name for p in keep]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            st.error("Two selected PDFs have the same file name (labels are kept per file name): "
                     + ", ".join(dup) + ". Untick one of them.")
        missing = [p for p in keep if not Path(p).is_file()]
        if missing:
            st.error("Not found: " + ", ".join(missing))
        todo = sum(1 for r, use in zip(rows, table["process"]) if use and not r["status"].startswith("already"))
        st.caption(f"{len(keep)} PDF(s) ticked, {sum((r['pages'] or 0) for r, use in zip(rows, table['process']) if use)} pages; "
                   + (f"{todo} to process" if todo else "nothing new to process")
                   + (" - added to the reviewed history (only their new clusters need a review)" if history and todo
                      else " - first run: everything is clustered from scratch" if todo else "")
                   + ". Already processed = same name, size and date as last time.")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Use these PDFs", type="primary", disabled=bool(dup or missing or not keep),
                         key="save_pdf_selection"):
                seg_store.write_pdf_sources(keep)
                st.session_state.pdf_selection = keep
                st.rerun()
        with b2:
            if st.button("Clear list", key="clear_pdf_list"):
                st.session_state.pdf_selection = []
                st.rerun()
    if saved is not None and st.button(f"Stop using a list - process every PDF in {rel(seg_store.PDF_DIR)}",
                                       key="reset_pdf_sources"):
        seg_store.write_pdf_sources(None)
        st.session_state.pdf_selection = []
        st.rerun()


def pdf_uploader() -> None:
    st.subheader("Copy PDFs into the default folder")
    source_text = st.text_input(
        "Path to folder containing PDFs",
        str(SEG_PDF),
        key="seg_pdf_source_folder",
        help="Enter a folder path on this computer. PDFs directly inside it will be copied into the project's Segmentation/pdf folder.",
    ).strip()
    if not source_text:
        st.error("Enter a folder path.")
        return
    source = Path(source_text).expanduser()
    if not source.is_absolute():
        source = ROOT / source
    try:
        source = source.resolve(strict=True)
    except OSError as exc:
        st.error(f"Input folder not found: {exc}")
        return
    if not source.is_dir():
        st.error("The input path must be a folder.")
        return

    st.caption(f"Source folder: {source}")
    st.caption(f"PDFs are copied into the folder used by the Segmentation scripts: {rel(SEG_PDF)}. Only PDFs directly inside the source folder are included.")
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    st.write(f"PDFs found: {len(files)}")
    same_folder = source == SEG_PDF.resolve()
    replace = st.checkbox("Replace same-named PDFs in Segmentation/pdf", key="replace_uploads")
    if st.button(
        "Copy PDFs into Segmentation/pdf",
        disabled=not files or same_folder,
        key="copy_segmentation_folder_pdfs",
    ):
        SEG_PDF.mkdir(parents=True, exist_ok=True)
        copied, skipped = 0, []
        for item in files:
            target = SEG_PDF / item.name
            if target.exists() and not replace:
                skipped.append(item.name)
                continue
            shutil.copy2(item, target)
            copied += 1
        st.success(f"Copied {copied} PDF(s) into {rel(SEG_PDF)}.")
        if skipped:
            st.warning("Skipped existing files: " + ", ".join(skipped))
    elif same_folder:
        st.info("This is already the Segmentation input folder; its PDFs are ready to process.")

    existing = sorted(p for p in SEG_PDF.iterdir() if p.is_file() and p.suffix.lower() == ".pdf") if SEG_PDF.exists() else []
    st.write(f"PDFs in the active Segmentation input folder: {len(existing)}")
    if existing:
        st.dataframe(pd.DataFrame({"file": [p.name for p in existing], "size_mb": [round(p.stat().st_size / 1048576, 2) for p in existing]}), width="stretch")

def copy_to_extraction() -> None:
    st.subheader("Copy segmented PDFs to Extraction")
    st.caption(f"Destination: {rel(EXT_INPUT)}")
    candidates = sorted(SEG_OUTPUT.rglob("*.pdf")) if SEG_OUTPUT.exists() else []
    if not candidates:
        st.info("No segmented PDFs found yet.")
        return
    chosen = st.multiselect("Select PDFs", candidates, format_func=rel, key="segmented_selection")
    replace = st.checkbox("Replace same-named extraction inputs", key="replace_extract_inputs")
    if st.button("Copy selected PDFs", disabled=not chosen, key="copy_extract"):
        EXT_INPUT.mkdir(parents=True, exist_ok=True)
        copied, skipped = 0, []
        for source in chosen:
            target = EXT_INPUT / source.name
            if target.exists() and not replace:
                skipped.append(source.name)
                continue
            shutil.copy2(source, target)
            copied += 1
        st.success(f"Copied {copied} PDF(s).")
        if skipped:
            st.warning("Skipped existing files: " + ", ".join(skipped))


def link(name: str, label: str) -> None:
    if name in PAGES:
        st.page_link(PAGES[name], label=label, icon=":material/arrow_forward:")


def segmentation_tab() -> None:
    st.header("Segmentation")
    st.markdown(
        "**Order of work**\n"
        "1. Choose the PDFs below\n"
        "2. Run **stage1.py**, then check **Form editions** first and **Cluster review** after it\n"
        "3. Run **stage2.py** - if it stops for mixed clusters, finish **Mixed pages** and run it again\n"
        "4. Check the **Suspects** list, then run stage2.py once more to apply it\n"
        "5. Answer the spot check, run **final_report.py**, and check the new Suspects it adds")
    pdf_selection()
    with st.expander("Other option: copy PDFs into the default folder"):
        pdf_uploader()
    st.divider()
    st.subheader("Quick start")
    st.caption("Run these three entry scripts in order. Complete the review panels between stage1.py and stage2.py, then answer the generated spot-check page before final_report.py.")
    full = st.checkbox("Redo everything from scratch (--full)", key="stage1_full",
                       help="Re-clusters all pages instead of adding new PDFs to the reviewed clusters. "
                            "Reviewed answers are carried over where the clusters stay the same.")
    if st.button("Run stage1.py", key="quickstart_stage1"):
        run_script("Quick start: stage1.py", SEG_PROGRAM / "stage1.py", SEG_PROGRAM, ["--full"] if full else [])

    link("variants", "1) Compare the form editions")
    link("clusters", "2) Review the clusters")
    with st.expander("Advanced: edit front_clusters.csv directly / old overview page"):
        csv_editor("Quick-start review: front_clusters.csv", STORE / "front_clusters.csv",
                   ["row_type", "form_code", "confirmed", "notes"])
        show_html(STORE / "front_clusters" / "index.html")

    include_outliers = st.checkbox(
        "Include outliers",
        key="quickstart_stage2_include_outliers",
        help="Pass --include-outliers to stage2.py so outlier pages are labeled too.",
    )
    skip_page_review = st.checkbox(
        "Skip page review",
        key="quickstart_stage2_skip_page_review",
        help="Pass --skip-page-review to stage2.py and continue without reviewing mixed-cluster pages.",
    )
    if st.button("Run stage2.py", key="quickstart_stage2"):
        stage2_args = []
        if include_outliers:
            stage2_args.append("--include-outliers")
        if skip_page_review:
            stage2_args.append("--skip-page-review")
        run_script("Quick start: stage2.py", SEG_PROGRAM / "stage2.py", SEG_PROGRAM, stage2_args)
    link("mixed", "Mixed pages (when stage2.py asks for them)")
    link("suspects", "Suspects - records to check by hand")

    st.subheader("Quick-start spot check")
    spotcheck_page = SEG_OUTPUT / "spotcheck" / "index.html"
    if st.button("Open spot check in browser", disabled=not spotcheck_page.exists(),
                 key="open_spotcheck_browser"):
        try:
            if webbrowser.open(spotcheck_page.resolve().as_uri(), new=2):
                st.success("Opened the spot-check page in your default browser.")
            else:
                st.error("Could not open a browser. Open this file directly: " + str(spotcheck_page.resolve()))
        except Exception as exc:
            st.error(f"Could not open the spot-check page: {exc}")
    show_html(spotcheck_page, show_title=False, show_open_button=False)
    spot_csv = st.file_uploader("Upload exported spotcheck_results.csv", type=["csv"], key="quickstart_spot_csv")
    if st.button("Run final_report.py", key="quickstart_final_report"):
        args = []
        if spot_csv is not None:
            temp = ROOT / ".streamlit_quickstart_spotcheck_results.csv"
            temp.write_bytes(spot_csv.getbuffer())
            args = [str(temp)]
        run_script("Quick start: final_report.py", SEG_PROGRAM / "final_report.py", SEG_PROGRAM, args)
        link("suspects", "Check the records the spot check flagged")

    st.divider()
    st.subheader("Ordered processing steps")
    st.warning("The initial cluster labels and the review files must be checked before trusting segmentation output.")
    steps = [
        ("1. Discover page clusters", SEG_PROGRAM / "stage1_discover.py", SEG_CODE, []),
        ("2. Ingest pages and OCR", SEG_PROGRAM / "ingest.py", SEG_PROGRAM, []),
        ("3. Bootstrap page labels", SEG_PROGRAM / "bootstrap_labels.py", SEG_PROGRAM, []),
        ("4. Classify roles and rotations", SEG_PROGRAM / "classify_roles.py", SEG_PROGRAM, []),
        ("5. Cluster front pages", SEG_PROGRAM / "cluster_fronts.py", SEG_PROGRAM, []),
        ("6. Apply confirmed cluster labels", SEG_PROGRAM / "apply_cluster_labels.py", SEG_PROGRAM, []),
        ("7. Segment records", SEG_PROGRAM / "segment_records.py", SEG_PROGRAM, []),
        ("8. Build spot-check", SEG_PROGRAM / "make_spotcheck.py", SEG_PROGRAM, []),
    ]
    for label, script, cwd, args in steps:
        with st.expander(label, expanded=False):
            st.write(f"Script: `{rel(script)}`")
            if not script.exists():
                st.error("Script not found.")
            elif st.button(f"Run {label}", key=f"run_{script.name}"):
                run_script(label, script, cwd, args)

    st.divider()
    st.subheader("Segmentation review files")
    csv_editor("Page-specific overrides", DISCOVERY / "page_overrides.csv",
               ["source_file", "first_page", "last_page", "role", "form_code", "rotation", "pages_per_record", "notes"])
    csv_editor("Automatic label fixes (read and inspect)", STORE / "label_fixes.csv")
    csv_editor("Page labels", STORE / "page_labels.csv", ["file", "page", "role", "rotation", "form_code", "source"], mark_human=True)
    csv_editor("Role review queue", STORE / "role_review.csv")


def extraction_tab() -> None:
    extraction_ui.extraction_page(run_script, copy_fn=copy_to_extraction, advanced_fn=extraction_files, link_fn=link)


def extraction_files() -> None:
    """The raw result files (the old Extraction tab, kept for reference)."""
    csv_editor("Field index", EXT_OUTPUT / "field_index.csv")
    json_editor("Field index JSON", EXT_OUTPUT / "field_index.json")
    show_images(EXT_OUTPUT / "field_crops", "Field crops")
    show_images(EXT_OUTPUT / "pdf_pages", "Rendered PDF pages")


def database_tab() -> None:
    db_view.render()


def suspects_screen() -> None:
    review_ui.suspects_page(run_script, SEG_PROGRAM)


def todo_counts() -> dict[str, int]:
    """Open review items, shown in the sidebar titles."""
    yes = review_ui.is_yes
    out = {}
    rows = seg_store.read_csv(STORE / "front_clusters.csv")
    out["clusters"] = sum(1 for r in rows if r.get("row_type", "cluster") == "cluster"
                          and int(r.get("n_members") or 0) > 0 and not yes(r.get("confirmed")))
    out["variants"] = sum(1 for r in rows if r.get("row_type") == "variant" and not (r.get("confirmed") or "").strip())
    out["mixed"] = sum(1 for r in seg_store.read_csv(review_ui.PAGE_REVIEW_CSV) if not yes(r.get("confirmed")))
    items = {}
    for r in seg_store.read_csv(review_ui.SUSPECTS_CSV):
        items[r["item"]] = items.get(r["item"], True) and yes(r.get("reviewed"))
    out["suspects"] = sum(1 for v in items.values() if not v)
    out["field_review"] = extraction_ui.open_count() or 0
    return out


def main() -> None:
    st.set_page_config(page_title="JRS-IQ Pipeline", layout="wide", page_icon=":material/description:")
    ensure_dirs()
    app_settings.apply()  # keys and database settings -> os.environ, for every script started
    first_run = not app_settings.setup_done()
    n = todo_counts()

    def t(name, title):
        return f"{title} ({n[name]})" if n.get(name) else title

    PAGES.update(
        run=st.Page(segmentation_tab, title="Run pipeline", icon=":material/play_circle:", url_path="run", default=not first_run),
        clusters=st.Page(review_ui.clusters_page, title=t("clusters", "Cluster review"), icon=":material/category:", url_path="clusters"),
        variants=st.Page(review_ui.variants_page, title=t("variants", "Form editions"), icon=":material/compare:", url_path="editions"),
        mixed=st.Page(review_ui.mixed_page, title=t("mixed", "Mixed pages"), icon=":material/splitscreen:", url_path="mixed"),
        suspects=st.Page(suspects_screen, title=t("suspects", "Suspects"), icon=":material/flag:", url_path="suspects"),
        extraction=st.Page(extraction_tab, title="Extraction", icon=":material/text_snippet:", url_path="extraction"),
        field_review=st.Page(extraction_ui.field_review_page, title=t("field_review", "Field review"),
                             icon=":material/fact_check:", url_path="field-review"),
        database=st.Page(database_tab, title="Database", icon=":material/database:", url_path="database"),
        setup=st.Page(setup_ui.setup_page, title="Setup", icon=":material/settings:", url_path="setup",
                      default=first_run),
    )
    nav = st.navigation({
        "Segmentation": [PAGES["run"]],
        "Review": [PAGES[k] for k in ("variants", "clusters", "mixed", "suspects")],
        "Fields": [PAGES[k] for k in ("extraction", "field_review", "database")],
        "Settings": [PAGES["setup"]],
    })
    st.sidebar.caption("JRS-IQ PDF Pipeline")
    nav.run()


if __name__ == "__main__":
    main()





