"""
A read-only view of the filings database, plus a button that loads extraction results into it.

On its own:                 python -m streamlit run db/db_view.py
Inside the pipeline app:    import db_view   ...   db_view.render()

Nothing here edits a record; to correct a value use `python filings_db.py resolve`.
The server, database and collection come from the same environment variables as filings_db.py.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

DB_DIR = Path(__file__).resolve().parent
if str(DB_DIR) not in sys.path:
    sys.path.insert(0, str(DB_DIR))
import filings_db as db  # noqa: E402

MAX_PAGES_SHOWN = 10
# leave the stored images out of the list: they are large and the table does not show them
LIST_PROJECTION = {"attachment.data": 0, **{f"fields.{n}.snippet": 0 for n in db.FIELD_NAMES}}


def label(name: str) -> str:
    return name.replace("_no", " no.").replace("_", " ").capitalize()


def text(value) -> str:
    return "" if value is None else str(value)


def review_state(record: dict) -> str:
    if "needs_review" not in record:
        return "Not recorded"          # loaded by an older version of the loader
    return "Yes" if record["needs_review"] else "No"


def table_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        fields = record.get("fields") or {}
        row = {"File": record["_id"], "Needs review": review_state(record),
               "Fields to review": ", ".join(label(n) for n in record.get("review_fields", []))}
        row.update({label(n): text((fields.get(n) or {}).get("value")) for n in db.FIELD_NAMES})
        rows.append(row)
    return rows


def matches(record: dict, search: str) -> bool:
    fields = record.get("fields") or {}
    haystack = [record["_id"]] + [text((fields.get(n) or {}).get("value")) for n in db.FIELD_NAMES]
    return any(search.lower() in str(item).lower() for item in haystack)


def field_state(record: dict, name: str, field: dict) -> str:
    if field.get("needs_review"):
        return "NEEDS REVIEW"
    if field.get("reviewed"):
        return "Checked by a person"
    if name in record.get("low_priority_fields", []):
        return "Low-priority note"
    return "Not flagged" if "needs_review" in field else "Not recorded"


def full_path(entered: str) -> Path:
    """Relative paths are read from the OCR folder, which is where extraction runs."""
    path = Path(entered.strip().strip('"'))
    return path if path.is_absolute() else db.OCR_DIR / path


def default_folders() -> tuple[str, str]:
    """(results file, folder of originals), following what was chosen on the Extraction tab."""
    output = st.session_state.get("extract_output")
    source = st.session_state.get("extract_input")
    index = full_path(output) / "field_index.json" if output else db.DEFAULT_INDEX
    pdfs = full_path(source) if source else db.DEFAULT_PDFS
    if pdfs.suffix.lower() in (".pdf", ".png"):
        pdfs = pdfs.parent
    return str(index), str(pdfs)


def run_load(index: Path, pdfs: Path) -> None:
    if not index.is_file():
        st.error(f"No results file at {index}. Run extraction first, or correct the path.")
        return
    if not pdfs.is_dir():
        st.error(f"No folder at {pdfs}. It should hold the original PDFs.")
        return
    command = [sys.executable, "-u", str(DB_DIR / "filings_db.py"), "load", str(index), "--pdfs", str(pdfs)]
    with st.spinner("Loading into the database..."):
        done = subprocess.run(command, cwd=str(DB_DIR), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if done.returncode == 0:
        st.success("Results loaded.")
    else:
        st.error("Loading failed.")
    st.code((done.stdout + done.stderr).strip() or "(no output)")


def load_panel() -> str:
    st.subheader("Load extraction results")
    # Streamlit keeps a keyed box's old text, so refill both when the Extraction tab's choice changes
    defaults = default_folders()
    if st.session_state.get("dbv_defaults") != defaults or "dbv_index" not in st.session_state:
        st.session_state["dbv_index"], st.session_state["dbv_pdfs"] = defaults
        st.session_state["dbv_defaults"] = defaults
    index = st.text_input("Results file (field_index.json)", key="dbv_index")
    pdfs = st.text_input("Folder with the original PDFs", key="dbv_pdfs")
    st.caption("Loading again is safe: records are matched by file name, and values a person has checked are kept.")
    if st.button("Load results into database", key="dbv_load", type="primary"):
        run_load(full_path(index), full_path(pdfs))
    return pdfs


def show_document(record: dict, pdf_dir: Path) -> None:
    attachment = record.get("attachment")
    source = pdf_dir / Path(record["_id"]).name
    if attachment:
        data, kind = bytes(attachment["data"]), attachment.get("type", "application/pdf")
        st.caption("Stored with this record.")
    elif source.is_file():
        data, kind = source.read_bytes(), "application/pdf" if source.suffix.lower() == ".pdf" else "image/png"
        st.caption(f"Read from {source} (not stored in the database).")
    else:
        st.info("No document is stored with this record, and the original was not found in the PDF folder above.")
        return
    st.download_button("Download document", data, file_name=Path(record["_id"]).name, mime=kind, key="dbv_download")
    if kind != "application/pdf":
        st.image(data)
        return
    try:
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            for number, page in enumerate(pdf, 1):
                if number > MAX_PAGES_SHOWN:
                    st.caption(f"Only the first {MAX_PAGES_SHOWN} of {len(pdf)} pages are shown; download for the rest.")
                    break
                st.image(page.get_pixmap(dpi=110).tobytes("png"), caption=f"Page {number}")
    except Exception as exc:  # an unreadable file must not break the page
        st.error(f"Could not display the document: {type(exc).__name__}: {exc}")


def show_record(record: dict, pdf_dir: Path) -> None:
    fields = record.get("fields") or {}
    if record.get("needs_review"):
        st.warning("This record needs review: " + ", ".join(label(n) for n in record.get("review_fields", [])))
    elif "needs_review" not in record:
        st.info("This record was loaded by an older version and has no review marks. Load it again to add them.")
    for issue in record.get("document_issues", []):
        st.error(issue)

    st.dataframe(pd.DataFrame([{
        "Field": label(n),
        "Value": text((fields.get(n) or {}).get("value")),
        "Status": field_state(record, n, fields.get(n) or {}),
        "Why": "; ".join((fields.get(n) or {}).get("review_reasons", [])),
    } for n in db.FIELD_NAMES]), hide_index=True, width="stretch")

    flagged = record.get("review_fields", [])
    left, right = st.columns(2)
    with left:
        st.markdown("**Fields to check**")
        if not flagged:
            st.caption("None.")
        for name in flagged:
            field = fields.get(name) or {}
            st.markdown(f"**{label(name)}**")
            st.text(f"Value: {text(field.get('value')) or '(nothing read)'}")
            readings = field.get("readings")
            if readings:
                st.text(f"Gemini: {text((readings.get('gemini') or {}).get('value')) or '-'}    "
                        f"PaddleOCR: {text((readings.get('paddleocr') or {}).get('value')) or '-'}")
            if field.get("snippet"):
                st.image(bytes(field["snippet"]))
            else:
                st.caption("No snippet for this field; check the document.")
    with right:
        st.markdown("**Document**")
        show_document(record, pdf_dir)


def render() -> None:
    st.header("Database")
    pdfs = load_panel()
    st.divider()

    server_db = os.environ.get("MONGODB_DB", "jrs_iq")
    collection = os.environ.get("MONGODB_COLLECTION", "filings")
    st.subheader("Records")
    st.caption(f"Database {server_db}, collection {collection}")
    st.button("Refresh", key="dbv_refresh")      # any click reruns the page, which reads the database again
    try:
        from pymongo.errors import PyMongoError
        coll = db.get_collection(timeout_ms=2000)
    except ImportError:
        st.error("pymongo is not installed: python -m pip install pymongo")
        return
    except db.DatabaseError as exc:
        st.error(str(exc))
        return

    try:
        records = list(coll.find({}, LIST_PROJECTION).sort("_id", 1))
        if not records:
            st.info("The database has no records yet. Load some results above.")
            return
        total, waiting = st.columns(2)
        total.metric("Records", len(records))
        waiting.metric("Need review", sum(bool(r.get("needs_review")) for r in records))

        only_review = st.checkbox("Show only records needing review", key="dbv_only_review")
        search = st.text_input("Search file name or any value", key="dbv_search").strip()
        shown = [r for r in records
                 if (not only_review or r.get("needs_review")) and (not search or matches(r, search))]
        if not shown:
            st.info("No records match.")
            return
        st.dataframe(pd.DataFrame(table_rows(shown)), hide_index=True, width="stretch")

        marks = {r["_id"]: "  (needs review)" if r.get("needs_review") else "" for r in shown}
        chosen = st.selectbox("Open a record", list(marks), index=None, format_func=lambda i: f"{i}{marks[i]}",
                              placeholder="Choose a file", key="dbv_record")
        if chosen is not None:
            record = coll.find_one({"_id": chosen})
            if record:
                show_record(record, full_path(pdfs))
    except PyMongoError as exc:
        st.error(f"The database stopped responding: {type(exc).__name__}")
    finally:
        coll.database.client.close()


if __name__ == "__main__":
    st.set_page_config(page_title="JRS-IQ Database", layout="wide")
    render()
