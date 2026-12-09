"""
A very simple MongoDB store for the OCR pipeline's results.

One document per scanned PDF (its _id is the PDF's file name), holding the nine fields that
were read, with Gemini's and PaddleOCR's separate readings where the pipeline gives them.
A record needs review only for problems with the high-priority fields (board, boiler and
serial numbers, customer, report date); problems with other fields are noted as low priority. Every field carries a `needs_review` flag and the reasons for it, so people can see
what still has to be checked. The document itself has `needs_review` (true if any field does)
and `review_fields` (which ones).

    python filings_db.py load [index.json] [--dry-run]   # put the read data into MongoDB
    python filings_db.py review                          # list every field that needs review
    python filings_db.py snippets [FOLDER]               # save the flagged fields' images to look at
    python filings_db.py resolve DOC FIELD [VALUE]       # a person checked it: set VALUE, or
                                                         # confirm the stored value if none is given

Settings (environment variables; the defaults suit a local server):
    MONGODB_URI           mongodb://localhost:27017
    MONGODB_DB            jrs_iq
    MONGODB_COLLECTION    filings
    MONGODB_TLS_CA_FILE   only if the server uses TLS: the CA certificate that signed its certificate

Re-running `load` is safe: documents are replaced by file name (never duplicated), and a field
a person has resolved here is not overwritten by fresh OCR output.

Every record needing review has the whole original document attached to it, and each flagged
field of a known form also gets its snippet image (cut with the form templates).

db_view.py shows the records in a web page (and in the pipeline app).

A flag means "the pipeline had doubt about this value", not "this value is wrong", and an
unflagged value is not guaranteed right: the pipeline can be confidently wrong.
"""
import argparse
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

FIELD_NAMES = [
    "form_number", "report_date", "year_built", "boiler_no", "serial_no",
    "national_board_no", "manufactured_by", "manufactured_for", "material_spec",
]
LOW_CONFIDENCE = 0.75   # same threshold the OCR pipeline uses

# Only problems with these put a record in the review queue. Problems with other fields are
# still recorded on the field, marked low priority.
# (OCR/field_dictionary.py HIGH_PRIORITY_FIELDS must list the same fields; the tests check that.)
HIGH_PRIORITY = ("national_board_no", "boiler_no", "serial_no", "manufactured_for", "report_date")

# Shapes a value must have. The first entry applies to every report; add stricter entries for
# a manufacturer's form only after looking at its real numbers (board numbers elsewhere can be
# five digits, so a rule from one manufacturer must not be applied to all).
FORMATS = [
    {"name": "any report", "form": "", "maker": "",
     "national_board_no": r"#?\s*\d{1,6}", "serial_no": r".*\d.*"},
    {"name": "Rite H-3", "form": "h3", "maker": "rite",
     "national_board_no": r"#?\s*\d{1,4}", "serial_no": r"\d\d[- ]?\d{5}|\d{4,5}-[A-Z]-?\w+"},
]
OCR_DIR = Path(__file__).resolve().parent.parent / "OCR"
DEFAULT_INDEX = OCR_DIR / "output" / "field_index.json"
DEFAULT_PDFS = OCR_DIR / "pdfs_to_process"
MAX_SNIPPET_WIDTH = 1600          # px; keeps each stored image small
MAX_ATTACHMENT_BYTES = 12_000_000  # a MongoDB record cannot exceed 16 MB


class DatabaseError(Exception):
    """MongoDB cannot be used (the message says why)."""


# ---------------------------------------------------------------- building documents

def blank(value) -> bool:
    return value is None or str(value).strip() == ""


def human_checked(entry: dict) -> bool:
    """A person already looked at this field and was happy with it."""
    return (entry.get("source") == "review"
            and entry.get("review_status") in ("confirmed", "corrected")
            and not entry.get("uncertain"))


def review_reasons(name: str, entry: dict, escalation_reasons: list[str]) -> list[str]:
    """Why this field needs a person to look at it (empty = no flag)."""
    if human_checked(entry):
        return []
    reasons = []
    value = entry.get("value")
    selection = entry.get("selection") or {}          # present in the Gemini pipeline's output
    chosen = selection.get("source")
    if blank(value):
        reasons.append("no value read")
    elif selection.get("status") == "review_required":
        # Gemini reads far better than PaddleOCR, so it wins a disagreement unless it is unsure.
        gemini_conf = (entry.get("gemini") or {}).get("confidence")
        if chosen == "paddleocr":
            reasons.append("only PaddleOCR read it (Gemini gave no value)")
        elif gemini_conf is not None and gemini_conf < LOW_CONFIDENCE:
            reasons.append("Gemini and PaddleOCR disagree and Gemini is unsure")
    if entry.get("review_status") == "needs human":
        reasons.append("reviewer marked: needs human")
    if entry.get("uncertain"):
        reasons.append("reviewer was unsure")
    conf = entry.get("confidence")
    if conf is not None and conf < LOW_CONFIDENCE:
        reasons.append(f"low confidence ({conf:.2f})")
    # In the Gemini output `source` is left over from the PaddleOCR pass, so it only says
    # something about the stored value when PaddleOCR's reading is the one that was chosen.
    if entry.get("source") == "pattern_fallback" and (not selection or chosen == "paddleocr"):
        reasons.append("found by pattern only (label not found)")
    # the pipeline's own reasons for this field, e.g. "serial_no: serial_no equals year built"
    for text in escalation_reasons:
        field, _, why = text.partition(":")
        why = why.strip()
        if field.strip() != name or not why:
            continue
        if why in ("uncertain", "not found") or why.startswith("label not found") or why in reasons:
            continue                       # already covered above
        if why in ("model disagreement or PaddleOCR fallback", "required field not found"):
            continue                       # said more precisely above
        reasons.append(why)
    return reasons


def build_field(name: str, entry: dict | None, escalation_reasons: list[str]) -> dict:
    entry = entry or {}
    reasons = review_reasons(name, entry, escalation_reasons)
    field = {
        "value": entry.get("value"),
        "ocr_value": entry.get("ocr_value", entry.get("value")),   # what OCR read, kept next to the value
        "confidence": entry.get("confidence"),
        "source": entry.get("source"),
        "needs_review": bool(reasons),
        "review_reasons": reasons,
        "reviewed": human_checked(entry),
        "note": entry.get("note"),
    }
    selection = entry.get("selection")
    if selection:
        gemini, paddle = entry.get("gemini") or {}, entry.get("paddleocr") or {}
        field.update(
            source=selection.get("source"),           # which reading `value` is: gemini | paddleocr | both | none
            pipeline_status=selection.get("status"),  # agreed | gemini_only | review_required | not_found
            ocr_value=paddle.get("value"),            # what PaddleOCR read (None if it did not run or found nothing)
            readings={
                "gemini": {"value": gemini.get("value"), "confidence": gemini.get("confidence")},
                "paddleocr": {"value": paddle.get("value"), "confidence": paddle.get("confidence"),
                              "ran": paddle.get("ran")},
            },
        )
    if entry.get("crop_file"):
        field["crop_file"] = entry["crop_file"]       # path of the snippet image, to help the reviewer
    return field


def squash(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def set_priority(name: str, field: dict) -> None:
    priority = ("high" if name in HIGH_PRIORITY else "low") if field["review_reasons"] else None
    field["review_priority"] = priority
    field["needs_review"] = priority == "high"


def fill_boiler_from_serial(fields: dict) -> None:
    """
    On these forms the boiler number IS the manufacturer's serial number printed beside it.
    So when Gemini gives no boiler number, use its serial number; when it gives both and
    they differ, one of them is misread. (Gemini output only; reviewed fields are left alone.)
    """
    boiler, serial = fields["boiler_no"], fields["serial_no"]
    if "readings" not in boiler or "readings" not in serial or boiler["reviewed"]:
        return
    from_boiler = boiler["readings"]["gemini"]["value"]
    from_serial = serial["readings"]["gemini"]["value"]
    if blank(from_serial):
        return
    if blank(from_boiler):
        boiler.update(value=from_serial, source="gemini", filled_from="serial_no",
                      confidence=serial["readings"]["gemini"]["confidence"],
                      review_reasons=list(serial["review_reasons"]))
    elif squash(from_boiler) != squash(from_serial) and not serial["reviewed"]:
        for field in (boiler, serial):
            field["review_reasons"].append("boiler number and serial number differ")


def check_formats(fields: dict) -> None:
    """Flag values that cannot be right, whatever the models' confidence."""
    form = squash(fields["form_number"]["value"])
    maker = squash(fields["manufactured_by"]["value"])
    for rule in FORMATS:
        if rule["form"] not in form or rule["maker"] not in maker:
            continue
        for name, shape in (("national_board_no", rule["national_board_no"]),
                            ("serial_no", rule["serial_no"]), ("boiler_no", rule["serial_no"])):
            field = fields[name]
            value = field["value"]
            if field["reviewed"] or blank(value) or re.fullmatch(shape, str(value).strip()):
                continue
            reason = "does not look like this kind of number"
            if reason not in field["review_reasons"]:
                field["review_reasons"].append(reason)


def set_doc_flags(doc: dict) -> dict:
    doc["review_fields"] = [n for n in FIELD_NAMES if doc["fields"][n]["needs_review"]]
    doc["low_priority_fields"] = [n for n in FIELD_NAMES if doc["fields"][n].get("review_priority") == "low"]
    doc["needs_review"] = bool(doc["review_fields"])
    return doc


def follow_reviewed_serial(doc: dict) -> None:
    """A boiler number that was copied from the serial number follows a person's correction of it."""
    boiler, serial = doc["fields"]["boiler_no"], doc["fields"]["serial_no"]
    if boiler.get("filled_from") == "serial_no" and not boiler["reviewed"] and serial["reviewed"]:
        boiler.update(value=serial["value"], review_reasons=[])
        set_priority("boiler_no", boiler)


def build_document(entry: dict, source_file: Path) -> dict:
    """One entry of field_index.json -> the document stored in MongoDB."""
    reasons = entry.get("escalation_reasons", [])
    fields = {n: build_field(n, (entry.get("fields") or {}).get(n), reasons) for n in FIELD_NAMES}
    fill_boiler_from_serial(fields)
    check_formats(fields)
    for name in FIELD_NAMES:
        set_priority(name, fields[name])
    issues = [r for r in reasons if r.partition(":")[0].strip() not in FIELD_NAMES]
    doc = {"_id": entry["document"], "fields": fields, "pages": entry.get("pages", []),
           "document_issues": issues,
           "meta": {"loaded_at": datetime.now(timezone.utc), "source_file": str(source_file)}}
    return set_doc_flags(doc)


def keep_resolved(new: dict, existing: dict | None) -> list[str]:
    """Copy fields people resolved in the database into `new`, unless the incoming one is itself reviewed."""
    kept = []
    for name in FIELD_NAMES:
        old = (existing or {}).get("fields", {}).get(name)
        if old and old.get("reviewed") and not new["fields"][name]["reviewed"]:
            new["fields"][name] = old
            kept.append(name)
    if kept:
        follow_reviewed_serial(new)
        set_doc_flags(new)
    return kept


# ---------------------------------------------------------------- snippet images

def png_bytes(image) -> bytes:
    if image.width > MAX_SNIPPET_WIDTH:
        image = image.resize((MAX_SNIPPET_WIDTH, round(image.height * MAX_SNIPPET_WIDTH / image.width)))
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def template_snippets(source: Path, wanted: set[str]) -> dict[str, bytes]:
    """Cut the wanted fields from the original document using the form templates (no OCR, no model)."""
    if str(OCR_DIR) not in sys.path:
        sys.path.insert(0, str(OCR_DIR))
    import pymupdf
    from PIL import Image
    from form_templates import match_page

    def pages():
        if source.suffix.lower() == ".pdf":
            with pymupdf.open(source) as pdf:
                for page in pdf:
                    pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
                    yield Image.frombytes("L", (pix.width, pix.height), pix.samples)
        else:
            yield Image.open(source).convert("L")

    found = {}
    for image in pages():
        for field, entry in match_page(image)["fields"].items():
            if field in wanted and field not in found:
                found[field] = png_bytes(image.crop(tuple(entry["box"])))
    return found


def attach_snippets(doc: dict, entry: dict, output_dir: Path, pdf_dir: Path) -> None:
    """
    Attach the whole document to a record needing review, and give each flagged field a
    template snippet where one exists. Keyword-placed crops are never used: they too often
    show the wrong place.
    """
    wanted = set(doc["review_fields"])
    if not wanted:
        return
    cut, source = {}, pdf_dir / doc["_id"]
    if source.is_file():
        try:
            cut = template_snippets(source, wanted)
        except Exception as exc:  # a missing library or unreadable file must not stop the load
            print(f"{doc['_id']}: could not cut template snippets ({type(exc).__name__}: {exc})")
    for name in wanted:
        data = cut.get(name)
        if data is None:  # fall back to a template crop the pipeline already made
            original = (entry.get("fields") or {}).get(name) or {}
            if str(original.get("crop_kind") or "").startswith("template:") and original.get("crop_file"):
                crop = output_dir / original["crop_file"]
                if crop.is_file():
                    data = crop.read_bytes()
        if data is not None:
            doc["fields"][name]["snippet"] = data
    attach_document(doc, source)   # always, so a reviewer can check a snippet against the page


def attach_document(doc: dict, source: Path) -> None:
    """Store the original PDF/image with the record."""
    if not source.is_file():
        print(f"{doc['_id']}: original document not found in {source.parent}; nothing attached (see --pdfs)")
    elif source.stat().st_size > MAX_ATTACHMENT_BYTES:
        print(f"{doc['_id']}: too large to attach ({source.stat().st_size / 1e6:.0f} MB); open {source}")
    else:
        kind = "application/pdf" if source.suffix.lower() == ".pdf" else "image/png"
        doc["attachment"] = {"filename": source.name, "type": kind, "data": source.read_bytes()}


def export_snippets(docs, folder: Path) -> int:
    """Write the snippets of flagged fields, and any attached documents, to files."""
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    for doc in docs:
        for name in doc.get("review_fields", []):
            data = doc["fields"][name].get("snippet")
            if data:
                path = folder / f"{doc['_id']}__{name}.png"
                path.write_bytes(bytes(data))
                print(path)
                written += 1
        if doc.get("attachment"):
            path = folder / Path(doc["attachment"]["filename"]).name
            path.write_bytes(bytes(doc["attachment"]["data"]))
            print(f"{path}   (whole document)")
            written += 1
    return written


# ---------------------------------------------------------------- database

def get_collection(timeout_ms: int = 5000):
    """The filings collection; raises DatabaseError if the server cannot be reached."""
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError
    options = {"serverSelectionTimeoutMS": timeout_ms}
    ca = os.environ.get("MONGODB_TLS_CA_FILE")
    if ca:
        options.update(tls=True, tlsCAFile=ca)
    uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
    shown = re.sub(r"//[^/@]*@", "//***@", uri)     # never show a password
    try:
        client = MongoClient(uri, **options)
        client.admin.command("ping")
        coll = client[os.environ.get("MONGODB_DB", "jrs_iq")][os.environ.get("MONGODB_COLLECTION", "filings")]
        coll.create_index("needs_review")
        coll.create_index("fields.serial_no.value")
    except (PyMongoError, OSError, ValueError) as exc:
        raise DatabaseError(f"Could not reach MongoDB at {shown}. Is mongod running? (see README.md)") from exc
    return coll


def load(coll, docs: list[dict]) -> tuple[int, int]:
    inserted = updated = 0
    for d in docs:
        existing = coll.find_one({"_id": d["_id"]})
        # loading from a folder without the originals must not throw away a stored document
        if d.get("needs_review") and "attachment" not in d and existing and "attachment" in existing:
            d["attachment"] = existing["attachment"]
        kept = keep_resolved(d, existing)
        if kept:
            print(f"{d['_id']}: kept values already resolved here for {', '.join(kept)}")
        result = coll.replace_one({"_id": d["_id"]}, d, upsert=True)
        if result.upserted_id is not None:
            inserted += 1
        else:
            updated += 1
    return inserted, updated


def resolve(coll, document: str, field: str, value: str | None) -> dict:
    """A person checked a field: store their value (or confirm the current one) and clear its flag."""
    if field not in FIELD_NAMES:
        sys.exit(f"unknown field '{field}'; choose from: {', '.join(FIELD_NAMES)}")
    doc = coll.find_one({"_id": document})
    if doc is None:
        sys.exit(f"no document named '{document}'")
    f = doc["fields"][field]
    if value is not None:
        f["value"] = value
    f.update(needs_review=False, review_priority=None, review_reasons=[], reviewed=True, source="review",
             reviewed_at=datetime.now(timezone.utc))
    follow_reviewed_serial(doc)
    set_doc_flags(doc)
    coll.replace_one({"_id": document}, doc)
    return f


def describe(f: dict, attached: bool = False) -> str:
    """One line about a flagged field, with both readings when the two differ."""
    text = f"value={f['value']!r}  <- {'; '.join(f['review_reasons'])}"
    readings = f.get("readings")
    if readings:
        g, p = readings["gemini"]["value"], readings["paddleocr"]["value"]
        if p is not None and g != p:
            text += f"  [gemini={g!r} | paddleocr={p!r}]"
    if f.get("note"):
        text += f"  [note: {f['note']}]"
    if f.get("snippet"):
        text += "  [snippet]"
    else:
        text += "  [see attached document]" if attached else "  [no image]"
    return text


def flagged_fields(docs, include_low: bool = False) -> list[tuple[str, str, dict]]:
    return [(d["_id"], n, d["fields"][n]) for d in docs
            for n in d.get("review_fields", []) + (d.get("low_priority_fields", []) if include_low else [])]


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load", help="load field_index.json into MongoDB")
    p.add_argument("index", nargs="?", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--dry-run", action="store_true", help="show what would be stored; no server needed")
    p.add_argument("--pdfs", type=Path, default=DEFAULT_PDFS,
                   help="folder with the original documents (default: OCR/pdfs_to_process)")
    p.add_argument("--no-snippets", action="store_true", help="store no images and attach no documents")
    p = sub.add_parser("snippets", help="save the snippets and attached documents of flagged records to a folder")
    p.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent / "review_snippets")
    p = sub.add_parser("review", help="list the fields that need review (high priority)")
    p.add_argument("--all", action="store_true", help="also list low-priority problems")
    p = sub.add_parser("resolve", help="mark a field as checked by a person")
    p.add_argument("document"); p.add_argument("field"); p.add_argument("value", nargs="?")
    args = ap.parse_args()

    if args.cmd == "load":
        entries = json.loads(args.index.read_text(encoding="utf-8"))
        docs = [build_document(e, args.index) for e in entries]
        if not args.no_snippets:
            for doc, entry in zip(docs, entries):
                attach_snippets(doc, entry, args.index.resolve().parent, args.pdfs)
        if args.dry_run:
            for d in docs:
                print(f"{d['_id']}: {len(d['review_fields'])} field(s) need review")
                for issue in d["document_issues"]:
                    print(f"    ! {issue}")
                for n in d["review_fields"]:
                    print(f"    {n:18} {describe(d['fields'][n], 'attachment' in d)}")
            total = sum(len(d["review_fields"]) for d in docs)
            low = sum(len(d["low_priority_fields"]) for d in docs)
            print(f"\nDry run: {len(docs)} documents, {total} field(s) need review, "
                  f"{low} low-priority note(s), nothing written.")
            return
        inserted, updated = load(get_collection(), docs)
        flagged = sum(len(d["review_fields"]) for d in docs)
        low = sum(len(d["low_priority_fields"]) for d in docs)
        print(f"\nLoaded {inserted} new and {updated} updated documents; {flagged} field(s) need review, "
              f"{low} low-priority note(s).")
    elif args.cmd == "review":
        coll = get_collection()
        # leave the attached files out: only whether there is one matters here
        query = {"needs_review": True}
        if args.all:
            query = {"$or": [query, {"low_priority_fields.0": {"$exists": True}}]}
        found = list(coll.find(query, {"attachment.data": 0}).sort("_id", 1))
        attached = {d["_id"] for d in found if "attachment" in d}
        items = flagged_fields(found, args.all)
        if not items:
            print("Nothing needs review.")
            return
        print(f"{len(items)} field(s) {'with problems' if args.all else 'need review'}:\n")
        last = None
        for doc_id, name, f in items:
            if doc_id != last:
                print(doc_id); last = doc_id
            low = "(low) " if f.get("review_priority") == "low" else ""
            print(f"  {name:18} {low}{describe(f, doc_id in attached)}")
    elif args.cmd == "snippets":
        coll = get_collection()
        written = export_snippets(coll.find({"needs_review": True}).sort("_id", 1), args.folder)
        print(f"\n{written} file(s) written to {args.folder}")
    elif args.cmd == "resolve":
        f = resolve(get_collection(), args.document, args.field, args.value)
        print(f"{args.document} / {args.field}: marked reviewed, value = {f['value']!r}")


if __name__ == "__main__":
    try:
        main()
    except DatabaseError as exc:
        sys.exit(str(exc))
