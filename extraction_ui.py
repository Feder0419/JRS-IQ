"""Extraction screens of the pipeline app, in the style of review_ui.py.

  Extraction     check the setup, choose the PDFs, run field_extraction.py,
                 follow its saved Gemini batch progress, load the results into MongoDB
  Field review   one flagged field at a time: why it was flagged, the snippet,
                 Gemini's and PaddleOCR's readings, the page itself, and a value to confirm.
                 Confirm writes through filings_db.resolve(), exactly like
                 `python filings_db.py resolve <file> <field> <value>`.

API keys are only ever checked for presence; their values are never shown.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import fitz  # PyMuPDF
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
EXT_ROOT = ROOT / "Extraction"
EXT_OCR = EXT_ROOT / "OCR"
EXT_INPUT = EXT_OCR / "pdfs_to_process"
EXT_OUTPUT = EXT_OCR / "output"
EXT_PYTHON = ROOT / ".venv-ocr" / "Scripts" / "python.exe"
if str(EXT_ROOT / "db") not in sys.path:
    sys.path.insert(0, str(EXT_ROOT / "db"))
import db_view  # noqa: E402
import filings_db as db  # noqa: E402

from review_ui import pager, view_settings  # noqa: E402

LIST_PROJECTION = db_view.LIST_PROJECTION
label = db_view.label
FILTERS = {"To check": "high", "Low-priority notes": "low", "Already checked": "done"}


def text(value) -> str:
    return "" if value is None else str(value)


# ================================================================= connections and setup checks

@st.cache_resource(ttl=30, show_spinner=False)
def _connect(uri: str, name: str, collection: str):
    """(collection, None) or (None, reason). A failure is remembered for 30 s so pages stay fast."""
    try:
        return db.get_collection(timeout_ms=1500), None
    except ImportError:
        return None, "pymongo is not installed in this environment (python -m pip install pymongo)."
    except db.DatabaseError as exc:
        return None, str(exc)


def connect():
    return _connect(os.environ.get("MONGODB_URI", "mongodb://localhost:27017"),
                    os.environ.get("MONGODB_DB", "jrs_iq"), os.environ.get("MONGODB_COLLECTION", "filings"))


def reconnect() -> None:
    _connect.clear()
    _open_counts.clear()


@st.cache_data(ttl=600, show_spinner=False)
def ocr_modules(python: str) -> dict[str, bool]:
    """Which extraction libraries the OCR environment has (checked in that environment)."""
    names = ["google.genai", "paddleocr", "fitz", "cv2", "anthropic"]
    code = ("import importlib.util as u, json; "
            f"print(json.dumps({{n: u.find_spec(n.split('.')[0]) is not None and "
            f"(n.count('.') == 0 or u.find_spec(n) is not None) for n in {names!r}}}))")
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return {}


def input_pdfs(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder]
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".pdf", ".png"))


def setup_rows(input_dir: Path) -> list[dict]:
    """What extraction and the database need, and whether it is there."""
    rows = []

    def add(item, ok, detail, needed=True):
        rows.append({"": "✅" if ok else ("❌" if needed else "➖"), "What": item,
                     "Needed for": needed if isinstance(needed, str) else ("required" if needed else "optional"),
                     "State": detail})

    has_env = EXT_PYTHON.exists()
    mods = ocr_modules(str(EXT_PYTHON)) if has_env else {}
    add("OCR environment (.venv-ocr)", has_env,
        "found" if has_env else "missing - run setup_ocr.bat (or setup_gui.bat)", "extraction")
    if has_env:
        missing = [m for m in ("google.genai", "paddleocr", "fitz", "cv2") if not mods.get(m)]
        add("Gemini / PaddleOCR libraries", not missing,
            "installed" if not missing else "missing: " + ", ".join(missing), "extraction")
    add("GEMINI_API_KEY", bool(os.environ.get("GEMINI_API_KEY")),
        "set" if os.environ.get("GEMINI_API_KEY") else
        "not set - enter it on the Setup page", "extraction")
    model = os.environ.get("GEMINI_MODEL")
    add("GEMINI_MODEL", True, model or "not set - uses gemini-3.6-flash", False)
    n = len(input_pdfs(input_dir))
    add("PDFs to read", n > 0, f"{n} in {db_view.full_path(str(input_dir))}" if n else
        "none yet - copy segmented PDFs below", "extraction")
    coll, why = connect()
    add("MongoDB", coll is not None, "connected" if coll is not None else why, "database + field review")
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    detail = "not set - a second check of doubtful fields is skipped"
    if has_anthropic:
        detail = "set" if mods.get("anthropic") else "set, but the anthropic package is missing in .venv-ocr"
    add("ANTHROPIC_API_KEY", has_anthropic and mods.get("anthropic", False), detail, False)
    return rows


def setup_panel(input_dir: Path) -> bool:
    """Status table; True when extraction can run."""
    st.subheader("Before you start")
    rows = setup_rows(input_dir)
    st.dataframe(rows, hide_index=True, width="stretch")
    c1, c2 = st.columns([1, 6])
    if c1.button("Check again", key="fx_recheck", icon=":material/refresh:"):
        reconnect()
        ocr_modules.clear()
        st.rerun()
    c2.caption("Keys and the database are set on the **Setup** page.")
    return all(r[""] == "✅" for r in rows if r["Needed for"] == "extraction")


# ================================================================= saved run progress

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def saved_run(output_dir: Path) -> dict | None:
    """What field_extraction.py has saved in output_dir (it resumes from this on the next run)."""
    work = output_dir / "gemini_batches"
    manifest = read_json(work / "jobs.json")
    if not manifest:
        return None
    inputs = (manifest.get("identity") or {}).get("inputs") or {}
    results = read_json(work / "results.json") or {}
    failed = read_json(work / "failed_documents.json") or {}
    merged = (read_json(output_dir / "field_index_progress.json") or {}).get("documents") or {}
    return {"inputs": inputs, "model": (manifest.get("identity") or {}).get("model"),
            "jobs": manifest.get("jobs") or {}, "read": [k for k in results if k in inputs],
            "failed": failed, "merged": list(merged), "index": (output_dir / "field_index.json").is_file()}


def same_inputs(run: dict, files: list[Path]) -> bool:
    return sorted(run["inputs"]) == sorted(p.name for p in files) and all(
        run["inputs"][p.name].get("size") == p.stat().st_size for p in files)


def progress_panel(run: dict | None) -> None:
    if run is None:
        st.caption("No saved run in this output folder yet.")
        return
    n = len(run["inputs"])
    c = st.columns(5)
    c[0].metric("PDFs in the run", n)
    c[1].metric("Gemini batches", len(run["jobs"]))
    c[2].metric("Read by Gemini", len(run["read"]))
    c[3].metric("Gemini failed", len(run["failed"]))
    c[4].metric("Finished", len(run["merged"]))
    st.progress(len(run["merged"]) / n if n else 0.0,
                text="Results file written" if run["index"] else "Not finished - press Run again to continue")
    if run["failed"]:
        with st.expander(f"{len(run['failed'])} PDF(s) Gemini could not read (PaddleOCR is used for them)"):
            st.dataframe([{"PDF": k, "Problem": text(v)} for k, v in run["failed"].items()],
                         hide_index=True, width="stretch")


# ================================================================= Extraction page

def extraction_page(run_script, copy_fn=None, advanced_fn=None, link_fn=None) -> None:
    st.header("Extraction")
    st.markdown("**Order of work**  \n"
                "1. Check the setup below.  2. Copy the segmented PDFs in.  3. Run extraction.  "
                "4. Load the results into the database.  5. Check the flagged fields on **Field review**.")
    input_path = st.text_input("Folder with the PDFs to read", str(EXT_INPUT), key="extract_input")
    output_path = st.text_input("Output folder", str(EXT_OUTPUT), key="extract_output")
    input_dir, output_dir = db_view.full_path(input_path), db_view.full_path(output_path)
    ready = setup_panel(input_dir)

    st.divider()
    st.subheader("1. PDFs to read")
    if copy_fn:
        with st.expander("Copy segmented PDFs here", expanded=not input_pdfs(input_dir)):
            copy_fn()
    files = input_pdfs(input_dir)
    st.caption(f"{len(files)} PDF(s) in {input_dir}")
    if files:
        with st.expander("List"):
            st.dataframe([{"file": p.name, "MB": round(p.stat().st_size / 1048576, 2)} for p in files],
                         hide_index=True, width="stretch")

    st.divider()
    st.subheader("2. Run extraction")
    run = saved_run(output_dir)
    clash = run is not None and files and not same_inputs(run, files)
    if clash:
        st.warning("This output folder holds a run of **different PDFs**; field_extraction.py refuses to mix "
                   "them. Choose a new output folder (e.g. `output_2`) or restore the original PDFs.")
    c1, c2 = st.columns(2)
    denoise = c1.checkbox("Light denoise (--denoise)", key="extract_denoise")
    invert = c2.checkbox("Invert pages (--invert)", key="extract_invert")
    st.caption("Gemini batches can take minutes to hours. The run saves its state: if it stops, "
               "press Run again and it continues where it was.")
    if st.button("Run extraction", type="primary", key="fx_run", icon=":material/play_arrow:",
                 disabled=not ready or not files or bool(clash)):
        args = [str(input_dir), "--output-dir", str(output_dir)]
        args += ["--denoise"] * denoise + ["--invert"] * invert
        run_script("Field extraction", EXT_OCR / "field_extraction.py", EXT_OCR, args,
                   python=EXT_PYTHON if EXT_PYTHON.exists() else None)
        run = saved_run(output_dir)
    if not ready:
        st.caption("Run is disabled until every 'extraction' line above is ✅.")
    st.markdown("**Progress of the saved run**")
    progress_panel(run)

    st.divider()
    st.subheader("3. Load into the database")
    if connect()[0] is None:
        st.info("MongoDB is not reachable, so results cannot be loaded yet (see 'Before you start').")
    db_view.load_panel()
    if st.session_state.get("dbv_load"):   # just loaded: recount the badge
        _open_counts.clear()
    if link_fn:
        link_fn("field_review", "Next: check the flagged fields on Field review")

    if advanced_fn:
        with st.expander("Advanced: raw result files"):
            advanced_fn()


# ================================================================= Field review page

@st.cache_data(ttl=30, show_spinner=False)
def _open_counts(_coll, uri: str) -> int:
    return sum(len(r.get("review_fields") or []) for r in _coll.find({"needs_review": True}, {"review_fields": 1}))


def open_count() -> int | None:
    """High-priority fields still to check (sidebar badge); None when there is no database."""
    coll, _ = connect()
    if coll is None:
        return None
    try:
        return _open_counts(coll, os.environ.get("MONGODB_URI", ""))
    except Exception:
        return None


def review_items(records: list[dict], kind: str) -> list[tuple[str, str]]:
    out = []
    for r in records:
        fields = r.get("fields") or {}
        if kind == "high":
            names = r.get("review_fields") or []
        elif kind == "low":
            names = r.get("low_priority_fields") or []
        else:
            names = [n for n in db.FIELD_NAMES if (fields.get(n) or {}).get("source") == "review"]
        out += [(r["_id"], n) for n in names]
    return out


@st.cache_resource(max_entries=6, show_spinner=False)
def _pdf_from(key: str, _data: bytes):
    return fitz.open(stream=_data, filetype="pdf")


@st.cache_data(max_entries=200, show_spinner=False)
def _render(key: str, _data: bytes, page: int, zoom: float, brighten: bool) -> bytes:
    pdf = _pdf_from(key, _data)
    pix = pdf[page - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if brighten:
        img = ImageOps.equalize(ImageOps.autocontrast(img, cutoff=2))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def document_bytes(record: dict, pdf_dir: Path) -> tuple[bytes | None, str, str]:
    """(data, mime, where from) of the record's original document."""
    att = record.get("attachment")
    if att and att.get("data"):
        return bytes(att["data"]), att.get("type", "application/pdf"), "stored with the record"
    src = pdf_dir / Path(record["_id"]).name
    if src.is_file():
        return src.read_bytes(), "application/pdf" if src.suffix.lower() == ".pdf" else "image/png", str(src)
    return None, "", ""


@st.dialog("Page", width="large")
def enlarge(key: str, data: bytes, page: int) -> None:
    st.image(_render(key, data, page, 2.5, st.session_state.get("rv_brighten", False)), width="stretch")


def show_document(record: dict, pdf_dir: Path, key: str) -> None:
    data, mime, where = document_bytes(record, pdf_dir)
    if data is None:
        st.info(f"The document is not stored with this record and was not found in {pdf_dir}.")
        return
    if mime != "application/pdf":
        st.image(data, caption=where, width="stretch")
        return
    dkey = f"{record['_id']}:{len(data)}"
    n = _pdf_from(dkey, data).page_count
    page = 1
    if 1 < n <= 12:
        page = st.segmented_control("Page", list(range(1, n + 1)), default=1, key=f"fx_pg_{key}") or 1
    elif n > 12:
        page = st.number_input("Page", 1, n, 1, key=f"fx_pg_{key}")
    zoom = st.session_state.get("rv_zoom", 1.6)
    st.image(_render(dkey, data, int(page), zoom, st.session_state.get("rv_brighten", False)),
             caption=f"{record['_id']}  p{page}/{n}  ({where})", width="stretch")
    if st.button("Enlarge", key=f"fx_enl_{key}", type="tertiary", icon=":material/zoom_in:"):
        enlarge(dkey, data, int(page))


def readings_table(field: dict) -> list[dict]:
    rows = [{"Reading": "Current value", "Value": text(field.get("value")) or "(nothing)",
             "Confidence": field.get("confidence"), "Source": text(field.get("source"))}]
    for name, title in (("gemini", "Gemini"), ("paddleocr", "PaddleOCR")):
        r = (field.get("readings") or {}).get(name)
        if r is None:
            continue
        ran = r.get("ran")
        value = text(r.get("value")) or ("(did not run)" if ran is False else "(nothing)")
        rows.append({"Reading": title, "Value": value, "Confidence": r.get("confidence"), "Source": ""})
    return rows


def _set_value(key: str, value: str) -> None:
    st.session_state[key] = value


def confirm(coll, doc_id: str, name: str, typed: str, current) -> None:
    """Write through filings_db.resolve; remember the record before, for Undo."""
    before = coll.find_one({"_id": doc_id})
    value = None if typed.strip() == text(current).strip() else typed.strip()
    try:
        db.resolve(coll, doc_id, name, value)
    except SystemExit as exc:  # resolve() exits on bad input, as a command-line tool would
        st.error(str(exc))
        return
    st.session_state["fx_undo"] = before
    st.session_state["fx_msg"] = f"{doc_id}: {label(name)} = {text(value if value is not None else current) or '(empty)'}"
    _open_counts.clear()


def undo(coll) -> None:
    before = st.session_state.pop("fx_undo", None)
    if before:
        coll.replace_one({"_id": before["_id"]}, before)
        st.session_state["fx_msg"] = f"Undone: {before['_id']} is back as it was."
        _open_counts.clear()


def field_review_page() -> None:
    view_settings()
    st.header("Field review")
    coll, why = connect()
    if coll is None:
        st.error(why)
        st.info("Field review reads and writes the MongoDB database. See 'Before you start' on the Extraction page.")
        if st.button("Try again", key="fx_retry"):
            reconnect()
            st.rerun()
        return
    try:
        records = list(coll.find({}, LIST_PROJECTION))
    except Exception as exc:
        st.error(f"The database stopped responding: {type(exc).__name__}")
        reconnect()
        return
    if not records:
        st.info("The database has no records yet. Run extraction and load the results (Extraction page).")
        return
    records.sort(key=lambda r: r["_id"])

    open_high = len(review_items(records, "high"))
    done = len(review_items(records, "done"))
    total = open_high + done
    st.progress(done / total if total else 1.0, text=f"{done} of {total} flagged fields checked")
    c = st.columns(4)
    c[0].metric("Records", len(records))
    c[1].metric("Fields to check", open_high)
    c[2].metric("Low-priority notes", len(review_items(records, "low")))
    c[3].metric("Checked by a person", done)

    if msg := st.session_state.pop("fx_msg", None):
        st.success(msg)
    choice = st.segmented_control("Show", list(FILTERS), default="To check", key="fx_filter") or "To check"
    only = st.multiselect("Only these fields", db.FIELD_NAMES, format_func=label, key="fx_fields",
                          placeholder="All fields")
    items = [it for it in review_items(records, FILTERS[choice]) if not only or it[1] in only]
    if st.session_state.get("fx_undo") and st.button("Undo last confirm", key="fx_undo_btn",
                                                      icon=":material/undo:"):
        undo(coll)
        st.rerun()
    if not items:
        st.success("Nothing left here." if choice == "To check" else "Nothing to show.")
        return

    i = pager("fx_pos", len(items), [f"{d}  ·  {label(n)}" for d, n in items])
    doc_id, name = items[i]
    record = coll.find_one({"_id": doc_id})
    field = record["fields"][name]
    key = re.sub(r"\W", "_", f"{doc_id}_{name}")
    pdf_dir = db_view.full_path(db_view.default_folders()[1])

    st.subheader(f"{label(name)}  —  {doc_id}")
    for issue in record.get("document_issues", []):
        st.warning(f"Whole record: {issue}")
    left, right = st.columns([2, 3])
    with left:
        reasons = field.get("review_reasons") or []
        if reasons:
            st.markdown("**Why it was flagged**\n" + "\n".join(f"- {r}" for r in reasons))
        elif field.get("reviewed"):
            st.caption(f"Checked by a person{' on ' + str(field['reviewed_at'])[:16] if field.get('reviewed_at') else ''}.")
        if field.get("note"):
            st.caption(f"Note: {field['note']}")
        if field.get("snippet"):
            st.image(bytes(field["snippet"]), caption="Where it was read", width="stretch")
        else:
            st.caption("No snippet for this field - look at the page on the right.")
        st.dataframe(readings_table(field), hide_index=True, width="stretch")

        vkey = f"fx_val_{key}"
        if vkey not in st.session_state:
            st.session_state[vkey] = text(field.get("value"))
        readings = field.get("readings") or {}
        options = [(t, text((readings.get(n) or {}).get("value"))) for n, t in
                   (("gemini", "Gemini"), ("paddleocr", "PaddleOCR"))]
        options = [(t, v) for t, v in options if v]
        if options:
            cols = st.columns(len(options))
            for col, (t, v) in zip(cols, options):
                col.button(f"Use {t}: {v}", key=f"fx_use_{t}_{key}", on_click=_set_value, args=(vkey, v),
                           width="stretch")
        st.text_input("Correct value", key=vkey,
                      help="What the form says. Leave it empty if the form really has no value here.")
        b1, b2 = st.columns(2)
        if b1.button("Confirm", type="primary", key=f"fx_ok_{key}", icon=":material/check:", width="stretch"):
            confirm(coll, doc_id, name, st.session_state[vkey], field.get("value"))
            st.session_state.pop(vkey, None)
            if FILTERS[choice] == "done":   # the item stays in this list, so move on
                st.session_state["fx_pos"] = min(i + 1, len(items) - 1)
            st.rerun()
        if b2.button("Skip for now", key=f"fx_skip_{key}", width="stretch", disabled=i >= len(items) - 1):
            st.session_state["fx_pos"] = i + 1
            st.rerun()
        st.caption("Confirm stores the value as checked by a person; loading the results again keeps it.")
    with right:
        show_document(record, pdf_dir, key)
