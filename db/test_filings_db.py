"""
Checks the flagging and load logic without a MongoDB server (a fake collection stands in).
    python test_filings_db.py
"""
import copy
import sys
from pathlib import Path

import filings_db as db


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


class FakeCollection:
    """Just enough of a pymongo collection for load() and resolve()."""
    def __init__(self):
        self.docs = {}

    def find_one(self, q):
        return copy.deepcopy(self.docs.get(q["_id"]))

    def replace_one(self, q, doc, upsert=False):
        new = q["_id"] not in self.docs
        self.docs[q["_id"]] = copy.deepcopy(doc)

        class R:
            upserted_id = q["_id"] if new and upsert else None
        return R()


def fresh_entry():
    """What the pipeline writes for a freshly read PDF."""
    ok = {"value": "123", "confidence": 0.95, "source": "label"}
    fields = {n: dict(ok) for n in db.FIELD_NAMES}
    fields["serial_no"] = {"value": "4", "confidence": 0.60, "source": "label"}                  # low confidence
    fields["year_built"] = {"value": "1832", "confidence": 0.5, "source": "pattern_fallback"}    # guessed
    fields["report_date"] = {"value": None, "confidence": None, "source": None}                   # nothing read
    fields["national_board_no"] = {"value": "9015", "confidence": 0.9, "source": "label"}         # flagged by a sanity check
    return {"document": "A.pdf", "fields": fields, "escalate": True, "pages": ["A_p001.png"],
            "escalation_reasons": ["serial_no: low confidence (0.60)", "national_board_no: same value as serial_no (should be a different number)",
                                   "report_date: not found"]}


def main():
    doc = db.build_document(fresh_entry(), Path("x.json"))
    f = doc["fields"]
    check(not f["form_number"]["needs_review"], "a confident labelled value is not flagged")
    check(f["serial_no"]["needs_review"] and f["serial_no"]["review_reasons"] == ["low confidence (0.60)"],
          "low confidence is flagged once, not twice")
    check(f["year_built"]["review_reasons"] == ["low confidence (0.50)", "found by pattern only (label not found)"],
          "a pattern-only guess is flagged, with both of its reasons")
    check(f["report_date"]["review_reasons"] == ["no value read"], "a missing value is flagged ('not found' not repeated)")
    check("same value as serial_no" in f["national_board_no"]["review_reasons"][0], "the pipeline's own reason is carried over")
    check(doc["review_fields"] == ["report_date", "serial_no", "national_board_no"], "only high-priority problems go in the review list")
    check(doc["low_priority_fields"] == ["year_built"], "other problems are listed as low priority")
    check(f["year_built"]["review_priority"] == "low" and not f["year_built"]["needs_review"], "a low-priority field does not ask for review")
    check(doc["needs_review"] is True, "document is flagged when a high-priority field is")

    # a hand-reviewed file: confirmed/corrected are clear, needs human / unsure are flagged
    rev = {"document": "B.pdf", "escalate": True, "escalation_reasons": ["national_board_no: uncertain"], "fields": {
        n: {"value": "123", "ocr_value": "o", "review_status": "corrected", "uncertain": False, "source": "review", "note": None}
        for n in db.FIELD_NAMES}}
    rev["fields"]["national_board_no"].update(uncertain=True, review_status="confirmed", note="handwritten, hard to read")
    rev["fields"]["serial_no"]["review_status"] = "needs human"
    b = db.build_document(rev, Path("x.json"))
    check(not b["fields"]["boiler_no"]["needs_review"] and b["fields"]["boiler_no"]["reviewed"], "a reviewed field is not flagged")
    check(b["fields"]["national_board_no"]["review_reasons"] == ["reviewer was unsure"], "an unsure field is flagged once")
    check(b["fields"]["national_board_no"]["note"] == "handwritten, hard to read", "the reviewer's note is kept")
    check(b["fields"]["serial_no"]["review_reasons"] == ["reviewer marked: needs human"], "'needs human' is flagged")
    check(b["fields"]["boiler_no"]["ocr_value"] == "o", "the original OCR reading is kept next to the value")

    # a missing field entry in the input is stored as a flagged blank, not dropped
    gap = {"document": "C.pdf", "fields": {}, "escalation_reasons": []}
    g = db.build_document(gap, Path("x.json"))
    check(len(g["fields"]) == 9 and sorted(g["review_fields"] + g["low_priority_fields"]) == sorted(db.FIELD_NAMES)
          and set(g["review_fields"]) == set(db.HIGH_PRIORITY), "missing fields are stored, split by priority")

    # the Gemini pipeline's output
    def gem(value, conf, g, p, chosen, status, **extra):
        return {"value": value, "confidence": conf, "gemini": {"value": g, "confidence": conf},
                "paddleocr": {"value": p, "confidence": 0.5, "ran": True},
                "selection": {"value": value, "source": chosen, "status": status}, **extra}

    def one(v, conf=0.99):
        return gem(v, conf, v, None, "gemini", "gemini_only")

    def report(form="FORM H-3", maker="RITE ENGR. & MFG. CORP.", **overrides):
        fields = {n: one("x") for n in db.FIELD_NAMES}
        fields.update(form_number=one(form), manufactured_by=one(maker), serial_no=one("76-16502"),
                      boiler_no=one("76-16502"), national_board_no=one("2276"), manufactured_for=one("Acme, Utah"))
        fields.update(overrides)
        return db.build_document({"document": "G.pdf", "fields": fields, "escalation_reasons": []}, Path("x"))

    d = report()
    check(not d["needs_review"] and not d["low_priority_fields"], "a clean report needs nothing")

    d = report(serial_no=gem("76-16502", 0.99, "76-16502", "4", "gemini", "review_required"))
    f = d["fields"]["serial_no"]
    check(not f["needs_review"] and f["value"] == "76-16502" and f["ocr_value"] == "4",
          "a disagreement goes to Gemini without a flag, and PaddleOCR's reading is kept")
    d = report(serial_no=gem("76-16502", 0.6, "76-16502", "4", "gemini", "review_required"))
    check("Gemini and PaddleOCR disagree and Gemini is unsure" in d["fields"]["serial_no"]["review_reasons"],
          "a disagreement is flagged when Gemini is unsure")

    d = report(boiler_no=gem("4", None, None, "4", "paddleocr", "review_required", source="pattern_fallback"))
    b = d["fields"]["boiler_no"]
    check(b["value"] == "76-16502" and b["filled_from"] == "serial_no" and not b["needs_review"],
          "a missing boiler number comes from the serial number, not PaddleOCR's guess")
    d = report(boiler_no=one("42 S"))
    check({"boiler_no", "serial_no"} <= set(d["review_fields"]), "boiler and serial that differ are both flagged")

    d = report(national_board_no=one("21506"))
    check(d["fields"]["national_board_no"]["review_reasons"] == ["does not look like this kind of number"],
          "a five-digit board number on this manufacturer's H-3 is flagged")
    d = report(form="FORM P-2", maker="Cleaver-Brooks", national_board_no=one("25502"),
               serial_no=one("47508"), boiler_no=one("47508"))
    check(not d["needs_review"], "five-digit board numbers on other manufacturers are fine")
    d = report(form="P-2", maker="Cleaver-Brooks", national_board_no=one("19-96"))
    check("national_board_no" in d["review_fields"], "a board number that is not a number is flagged on any form")
    d = report(serial_no=one("76-C6547"), boiler_no=one("76-C6547"))
    check({"serial_no", "boiler_no"} <= set(d["review_fields"]), "a malformed serial number is flagged")
    d = report(serial_no=one("11804-R-1"), boiler_no=one("11804-R-1"), national_board_no=one("230"))
    check(not d["needs_review"], "the older serial style (11804-R-1) is accepted")

    d = report(material_spec=gem(None, None, None, None, "none", "not_found"), year_built=one("1972", 0.4))
    check(not d["needs_review"] and set(d["low_priority_fields"]) == {"material_spec", "year_built"},
          "missing or unsure low-priority fields do not send the report to review")

    d = report(report_date=gem(None, None, None, None, "none", "not_found"))
    check(d["review_fields"] == ["report_date"], "a missing report date is high priority")
    d = report(report_date=one("5-31", 0.4))
    check(d["review_fields"] == ["report_date"], "an unsure report date is high priority")

    # the OCR code and this loader must agree on which fields are high priority
    ocr_dir = str(db.OCR_DIR)
    if ocr_dir not in sys.path:
        sys.path.insert(0, ocr_dir)
    import field_dictionary as fd
    check(set(fd.HIGH_PRIORITY_FIELDS) == set(db.HIGH_PRIORITY), "OCR and database use the same high-priority fields")
    backup = fd.backup_fields
    check(backup(["material_spec", "year_built", "manufactured_by", "form_number"]) == [],
          "missing low-priority fields do not run the backup reader")
    check(backup(["serial_no"]) == ["serial_no"] and backup(["national_board_no"]) == ["national_board_no"]
          and backup(["manufactured_for"]) == ["manufactured_for"] and backup(["report_date"]) == ["report_date"],
          "each other high-priority field runs the backup reader")
    check(backup(["boiler_no"]) == [], "a missing boiler number alone does not (the serial number is copied)")
    check(backup(["boiler_no", "serial_no"]) == ["boiler_no", "serial_no"], "a missing boiler and serial number both do")
    check(backup(["material_spec", "boiler_no", "report_date"]) == ["report_date"],
          "low-priority and copyable fields are left out of what triggers it")
    check(backup([]) == [], "nothing missing, no backup reader")

    d = report(manufactured_for=gem(None, None, None, None, "none", "not_found"))
    check(d["review_fields"] == ["manufactured_for"], "a missing customer is high priority")

    # a person's correction of the serial number carries to the copied boiler number
    coll = FakeCollection()
    entry_doc = report(serial_no=one("77-15501"), boiler_no=gem(None, None, None, None, "none", "not_found"))
    db.load(coll, [entry_doc])
    db.resolve(coll, "G.pdf", "serial_no", "77-16601")
    check(coll.docs["G.pdf"]["fields"]["boiler_no"]["value"] == "77-16601", "the copied boiler number follows the correction")

    # template snippets for flagged fields; otherwise the whole document
    import io
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "field_crops").mkdir()
        Image.new("L", (300, 80), 255).save(tmp / "field_crops" / "crop.png")
        (tmp / "A.pdf").write_bytes(b"not a real pdf")                     # unreadable: no template snippets
        entry = fresh_entry()
        entry["fields"]["serial_no"].update(crop_file="field_crops/crop.png", crop_kind="label")           # keyword crop
        entry["fields"]["national_board_no"].update(crop_file="field_crops/crop.png", crop_kind="template:x")  # template crop
        d = db.build_document(entry, tmp / "field_index.json")
        db.attach_snippets(d, entry, tmp, tmp)
        check("snippet" not in d["fields"]["serial_no"], "a keyword-placed crop is never stored")
        check("snippet" in d["fields"]["national_board_no"], "a template crop from the pipeline is used")
        check(d["attachment"]["data"] == b"not a real pdf" and d["attachment"]["type"] == "application/pdf",
              "the whole document is attached to a record needing review")
        check("[see attached document]" in db.describe(d["fields"]["serial_no"], True), "review points to the attachment")
        check(db.export_snippets([d], tmp / "out") == 2, "snippet and document can be written back to files")
        # every flagged field has a snippet: the document is attached all the same
        only = fresh_entry()
        for n in db.HIGH_PRIORITY:
            only["fields"][n] = {"value": "123", "confidence": 0.5, "source": "label",
                                 "crop_file": "field_crops/crop.png", "crop_kind": "template:x"}
        o = db.build_document(only, tmp / "field_index.json")
        db.attach_snippets(o, only, tmp, tmp)
        check(all("snippet" in o["fields"][n] for n in o["review_fields"]) and "attachment" in o,
              "the document is attached even when every flagged field has a snippet")
        # a reload without the originals keeps the stored document
        store = FakeCollection()
        db.load(store, [o])
        again = db.build_document(only, tmp / "field_index.json")
        db.load(store, [again])
        check(store.docs["A.pdf"]["attachment"]["data"] == b"not a real pdf",
              "a reload without the original keeps the stored document")
        clean = {"document": "A.pdf", "fields": {n: {"value": "123", "confidence": 0.99} for n in db.FIELD_NAMES}}
        c = db.build_document(clean, Path("x"))
        db.attach_snippets(c, clean, tmp, tmp)
        check("attachment" not in c, "nothing is attached to a record with nothing to review")
    old = db.OCR_DIR / "old_pdfs"
    sample = old / "CLEAVER_BROOKS_REPORTS_1971_page_33.pdf"
    if sample.exists():
        d = db.build_document({"document": sample.name, "fields": {}, "escalation_reasons": []}, Path("x"))
        db.attach_snippets(d, {}, Path("."), old)
        got = sum(1 for n in db.HIGH_PRIORITY if "snippet" in d["fields"][n])
        check(got == len(db.HIGH_PRIORITY) and "attachment" in d,
              f"a known form gets its high-priority snippets and the document ({got}/{len(db.HIGH_PRIORITY)})")
    with tempfile.TemporaryDirectory() as tmp:
        import pymupdf
        unknown = Path(tmp) / "unknown_form.pdf"          # a blank page matches no template
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.save(unknown)
        d = db.build_document({"document": unknown.name, "fields": {}, "escalation_reasons": []}, Path("x"))
        db.attach_snippets(d, {}, Path("."), unknown.parent)
        check(not any("snippet" in d["fields"][n] for n in db.FIELD_NAMES) and "attachment" in d,
              "a form without a template gets the whole document and no snippets")

    # load + resolve + reload
    coll = FakeCollection()
    check(db.load(coll, [db.build_document(fresh_entry(), Path("x"))]) == (1, 0), "first load inserts")
    check(db.load(coll, [db.build_document(fresh_entry(), Path("x"))]) == (0, 1), "second load updates, no duplicate")
    db.resolve(coll, "A.pdf", "serial_no", "47508")
    s = coll.docs["A.pdf"]
    check(s["fields"]["serial_no"]["value"] == "47508" and not s["fields"]["serial_no"]["needs_review"], "resolve sets the value and clears the flag")
    check("serial_no" not in s["review_fields"] and s["needs_review"], "resolve updates the document's list, other flags stay")
    check(s["fields"]["serial_no"]["ocr_value"] == "4", "resolve keeps what OCR originally read")
    db.load(coll, [db.build_document(fresh_entry(), Path("x"))])
    check(coll.docs["A.pdf"]["fields"]["serial_no"]["value"] == "47508", "re-loading raw OCR does not overwrite a resolved field")
    db.resolve(coll, "A.pdf", "year_built", None)
    check(coll.docs["A.pdf"]["fields"]["year_built"]["value"] == "1832" and coll.docs["A.pdf"]["fields"]["year_built"]["reviewed"],
          "resolve with no value confirms the stored one")
    # a server that cannot be reached raises an error the app can show, without the password
    import os
    saved = os.environ.get("MONGODB_URI")
    os.environ["MONGODB_URI"] = "mongodb://user:secret@127.0.0.1:1"
    try:
        db.get_collection(timeout_ms=200)
        message = ""
    except db.DatabaseError as exc:
        message = str(exc)
    finally:
        os.environ.pop("MONGODB_URI")
        if saved is not None:
            os.environ["MONGODB_URI"] = saved
    check("Could not reach MongoDB" in message and "secret" not in message,
          "an unreachable server raises DatabaseError and hides the password")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
