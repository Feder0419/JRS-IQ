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


def ensure_dirs() -> None:
    for path in (SEG_PDF, EXT_INPUT):
        path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_script(label: str, script: Path, cwd: Path, args: list[str] | None = None) -> None:
    args = args or []
    # Run Python unbuffered so progress appears as the script prints it.
    command = [sys.executable, "-u", str(script), *args]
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


def pdf_uploader() -> None:
    st.subheader("Choose PDFs for Segmentation")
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


def segmentation_tab() -> None:
    st.header("Segmentation")
    pdf_uploader()
    st.divider()
    st.subheader("Quick start")
    st.caption("Run these three entry scripts in order. Complete the review panels between stage1.py and stage2.py, then answer the generated spot-check page before final_report.py.")
    if st.button("Run stage1.py", key="quickstart_stage1"):
        run_script("Quick start: stage1.py", SEG_PROGRAM / "stage1.py", SEG_PROGRAM, [])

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
    st.header("Extraction")
    copy_to_extraction()
    st.divider()
    st.subheader("Run extraction")
    st.caption(f"Default input: {rel(EXT_INPUT)}")
    input_path = st.text_input("Input folder or PDF", str(EXT_INPUT), key="extract_input")
    output_path = st.text_input("Output directory", str(EXT_OUTPUT), key="extract_output")
    denoise = st.checkbox("--denoise", key="extract_denoise")
    invert = st.checkbox("--invert", key="extract_invert")
    if not os.environ.get("GEMINI_API_KEY"):
        st.warning("GEMINI_API_KEY is not set; the current field_extraction.py will fail when submitting Gemini work.")
    if st.button("Run field_extraction.py", key="run_field_extraction"):
        args = [input_path, "--output-dir", output_path]
        if denoise:
            args.append("--denoise")
        if invert:
            args.append("--invert")
        run_script("Field extraction", EXT_OCR / "field_extraction.py", EXT_OCR, args)
    st.divider()
    st.subheader("Extraction review")
    csv_editor("Field index", EXT_OUTPUT / "field_index.csv")
    json_editor("Field index JSON", EXT_OUTPUT / "field_index.json")
    show_images(EXT_OUTPUT / "field_crops", "Field crops")
    show_images(EXT_OUTPUT / "pdf_pages", "Rendered PDF pages")


def database_tab() -> None:
    db_view.render()


def main() -> None:
    st.set_page_config(page_title="JRS-IQ Pipeline", layout="wide")
    ensure_dirs()
    st.title("JRS-IQ PDF Pipeline")
    tabs = st.tabs(["Segmentation", "Extraction", "Database"])
    with tabs[0]:
        segmentation_tab()
    with tabs[1]:
        extraction_tab()
    with tabs[2]:
        database_tab()


if __name__ == "__main__":
    main()





