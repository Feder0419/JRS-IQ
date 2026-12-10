# Filings database (MongoDB, very simple)

Stores what the pipeline (Gemini, with PaddleOCR as backup) read from each scanned PDF, and
marks every field that needs a person to check it. One document per PDF. Files are stored only
for records needing review: the whole document, plus snippets of the flagged fields.

## Setup

```
pip install -r requirements.txt
```

Run MongoDB Community Server locally and leave it running in a terminal. The simplest way is
without TLS (nothing leaves your machine):

```
mongod --dbpath C:\mongodb\data --bind_ip 127.0.0.1
```

If you start the server the way it was first set up (with `--tlsMode requireTLS`), tell the
client where the CA certificate is: `set MONGODB_TLS_CA_FILE=C:\mongodb\certs\ca.pem`.

## Use

```
python filings_db.py load --dry-run      # show what would be stored and what is flagged; no server needed
python filings_db.py load                # load OCR/output/field_index.json (or pass another file)
python filings_db.py review              # fields that need review (add --all for low-priority too)
python filings_db.py snippets            # save snippets / attached documents to db/review_snippets/
python filings_db.py load --pdfs FOLDER  # where the original documents are (default ../OCR/pdfs_to_process)
python filings_db.py resolve DOC FIELD 47508   # a person checked it: store 47508 and clear the flag
python filings_db.py resolve DOC FIELD         # ...or just confirm the stored value
python test_filings_db.py                # checks the logic without a server
```

`DOC` is the PDF's file name, for example `COASTAL_IRON_WKS_REPORTS_1981_page_13.pdf`.

## Viewing the records

```
python -m streamlit run db/db_view.py      # from the repository root
```

The page lists the records, marks those needing review, and shows a record's values, reasons,
snippets and document. Its **Load results** button runs `load`. It does not edit records.
It reads the database named by `MONGODB_DB` (default `jrs_iq`).

### In the pipeline app (`GUI` branch)

The app keeps this folder at `Extraction/db`. It needs two changes to
`streamlit_pipeline_app_v4.py`. After the line `EXT_OUTPUT = EXT_OCR / "output"`:

```python
sys.path.insert(0, str(EXT_ROOT / "db"))
import db_view  # noqa: E402
```

and replace the whole `database_tab` function with:

```python
def database_tab() -> None:
    db_view.render()
```

The load button's paths follow the folders chosen on the Extraction tab. MongoDB must already
be running on the computer that runs the app.

## What is stored

Database `jrs_iq`, collection `filings`, `_id` = the PDF's file name:

```
_id            "COASTAL_IRON_WKS_REPORTS_1981_page_13.pdf"
needs_review   true if any field needs review
review_fields  ["national_board_no", ...]
fields:
  <one entry for each of the nine fields: form_number, report_date, year_built, boiler_no,
   serial_no, national_board_no, manufactured_by, manufactured_for, material_spec>
    value          what we currently believe (a person's value once resolved)
    ocr_value      what PaddleOCR read (null if it did not run); for older files, the first reading
    confidence     0-1, absent for hand-entered values
    source         which reading `value` is: gemini | paddleocr | both | review
                   (older files: label | pattern_fallback | review)
    pipeline_status  agreed | gemini_only | review_required | not_found
    readings       gemini {value, confidence} and paddleocr {value, confidence, ran},
                   kept side by side so a reviewer can compare them
    needs_review   true if a person should check this field
    review_reasons why, e.g. ["low confidence (0.53)"], ["no value read"], ["reviewer was unsure"]
    reviewed       true once a person has checked it
    note           a reviewer's note, if any
    crop_file      path of the snippet image for this field, if the pipeline made one
    snippet        the image itself (PNG): flagged fields of forms that have a template
document_issues  problems with the whole document, e.g. "Gemini batch failed: ..."
attachment     {filename, type, data}: the whole document, on every record needing review
pages, meta    page images read, when and from which file it was loaded
```

## When human review is needed

**Priority.** Only problems with `national_board_no`, `boiler_no`, `serial_no`,
`manufactured_for` (customer name and address) and `report_date` put a record in the review queue
(`needs_review`, `review_fields`). Problems with the other fields are still recorded on the field
(`review_priority: "low"`, `low_priority_fields`) and listed by `review --all`.

A field has a problem if:

- no value was read, or only PaddleOCR could read it
- confidence is below 0.75
- Gemini and PaddleOCR disagree **and** Gemini is unsure (otherwise Gemini's value is taken)
- the value does not have the right shape (`FORMATS` in `filings_db.py`): a board number must be a
  number everywhere; stricter shapes apply only to Rite Engineering H-3 reports
- boiler and serial numbers differ (on these forms they are the same number)
- in a hand-reviewed file, the reviewer marked it "needs human" or "unsure"

When Gemini gives no boiler number, its serial number is used (`filled_from: "serial_no"`).

Fields a person has confirmed or corrected are not flagged. Loading again is safe: records are
replaced by file name (no duplicates), and resolved fields are not overwritten by fresh output.

## Snippets and attached documents

Only records needing review (a high-priority problem) hold files.

- **Whole document:** attached to every such record, up to 12 MB.
- **Snippets:** each flagged field of a form with a template (H-3, P-3, 154-A, P-2, U-1, U-1A,
  Columbia Boiler) also gets its own image.

Keyword-placed crops are not used. The loader needs the original documents (`--pdfs`); a reload
that cannot find an original keeps the document already stored.

## Know this

- A flag means "the pipeline had doubt", not "this is wrong", and **an unflagged value is not
  guaranteed right**: the pipeline can be confidently wrong, especially on serial and board
  numbers. Spot-check unflagged values too.
- There is no login and no TLS by default: fine on one machine, not for sharing. A fuller version
  (TLS, schema validation) is parked outside the repo.
- The current `OCR/output/field_index.json` is the hand-reviewed file and has no form number, so
  `form_number` shows as "no value read" for those documents.
- Tested against a local MongoDB 8.0 server without TLS. TLS and hosted databases are untested.
