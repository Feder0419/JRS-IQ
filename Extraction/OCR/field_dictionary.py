"""
Keyword dictionary describing which fields matter for filing/lookup purposes
(not full-page transcription) and how to recognize them in noisy OCR output.

Each field has:
  aliases  - label text that appears on the form, pointing at the value
             (matched fuzzily, case-insensitive, against OCR'd row text)
  pattern  - regex the *value* should roughly match, used both to pull the
             value out of the row and as a fallback full-document scan for
             fields whose value is distinctive even without its label
             (e.g. material spec numbers) surviving OCR better than labels do
  reject_words  - (optional) words that match the pattern but are really form
             labels/headings, never a value (e.g. "FORM", "NAME")
  require_digit - (optional) value must contain at least one digit
  look_below - (optional, default True) if False, only read the value from the
             label's own row, never the cell below it
  min_alpha_ratio - (optional) letters must make up at least this share of the
             non-space characters (rejects "6 5 UNIT L-53075 47508" as a name)
  require_capital - (optional) value must contain a capitalized word (rejects
             lowercase body text read as a name)
  skip_row_words - (optional) ignore any row containing one of these words
             (e.g. "expires", so the certificate expiry date isn't the report date)
  vocabulary - (optional) correct near-miss spellings of KNOWN_WORDS in the value
  fallback - (optional, default True) if False, never guess the value from a
             document-wide pattern scan when its label isn't found

Where the field crop goes (see field_crops.py; units of "h" are one line of text):
  crop_layout - "right" (default): the aliases are labels with the value to their
             right ("Year Built 1971"); "above": the aliases are captions printed
             under the value ("(Mfrs. Serial No.)" under the serial number)
  caption_aliases - (optional) extra captions printed under the value, searched
             in addition to the aliases (e.g. "(Name and address of purchaser)")
  crop_label_aliases - (optional) extra labels printed left of the value, for
             cropping only (e.g. "Tube Sheet", beside the spec on the Cleaver-Brooks
             forms, where the caption under it is often garbled)
  crop_right - (optional, default 12) how far right of a label the crop reaches, in h
  crop_down  - (optional, default 2.2) how far below a label the crop reaches, in h
             (taller for a table whose header sits above the value row)
  crop_left  - (optional, default 0.5) how far left of a label the crop reaches, in h
             (a table header such as "Tube sheets" is centred over its columns)
  full_line  - (optional) the value runs across the whole line, so the crop spans it
  crop_hint  - (optional) looser regex than `pattern` for "does this zone hold a
             value?", for values OCR tends to garble (a date read as "24.1971")
  required - if True and never found, the document should be escalated
             even if no single field had a low confidence score
"""

# Form label words that the loose ID patterns below would otherwise accept as
# a serial / board / boiler number. Compared case-insensitively.
LABEL_WORDS = {
    "form", "name", "nat", "natl", "national", "board", "no", "number", "serial",
    "boiler", "vessel", "same", "date", "type", "by", "for", "of", "and", "the",
    "mfr", "mfrs", "manufacturer", "manufactured", "state", "back", "report",
}

# Words that free-text fields (manufacturer, customer) are spell-corrected
# against when "vocabulary" is set: a word that is almost, but not exactly, one
# of these is replaced (e.g. "Aqud-Chem" -> "Aqua-Chem"). Add company names as
# they show up in the reports.
US_STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
]
COMPANY_WORDS = ["Aqua-Chem", "Cleaver-Brooks", "Chemi-Trol", "Division", "Corporation", "Company"]
KNOWN_WORDS = sorted({w for name in US_STATES + COMPANY_WORDS for w in name.split()})

FIELDS = {
    "form_number": {
        "aliases": ["form"],
        "pattern": r"\bP-?\d{1,3}\b|\bFORM\s*[A-Z]?-?\d{1,3}\b",
        "crop_right": 20,
        "required": False,
    },
    "report_date": {
        "aliases": ["date"],
        "pattern": (
            r"(Jan(uary)?|Feb(ruary)?|Mar(ch)?|Apr(il)?|May|Jun(e)?|Jul(y)?|"
            r"Aug(ust)?|Sep(t)?(ember)?|Oct(ober)?|Nov(ember)?|Dec(ember)?)"
            r"\.?\s+\d{1,2},?\s*(19|20)?\d{2}"
            r"|\d{1,2}[/-]\d{1,2}[/-](19|20)?\d{2}"
        ),
        "skip_row_words": ["expires", "expiration", "expiry"],
        "crop_right": 26,  # handwriting on the date line often runs past what OCR boxed
        "crop_hint": (  # a month name, or a numeric date: enough to say "a date is here"
            r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*\d"
            r"|\d{1,2}[/-]\d{1,2}[/-]\d{2}"
        ),
        "required": False,
    },
    "year_built": {
        "aliases": ["year built"],
        "crop_right": 8,
        "pattern": r"(18|19|20)\d{2}",
        "required": False,
    },
    "boiler_no": {
        "aliases": ["boiler no", "boiler number", "vessel no"],
        "crop_right": 8,
        # On these forms the number is the same as the serial number printed above "(Mfrs. Serial No.)",
        # which survives OCR when the "Boiler No." label does not.
        "caption_aliases": ["mfrs serial", "serial no"],
        "pattern": r"[A-Za-z0-9\-]{1,15}",
        "reject_words": LABEL_WORDS,
        "require_digit": True,
        "fallback": False,
        "required": False,
    },
    "serial_no": {
        "aliases": ["serial no", "mfrs serial", "mfr's serial", "manufacturer's serial"],
        "crop_layout": "above",  # these are the captions printed under the number
        "pattern": r"[A-Za-z0-9\-]{1,20}",
        "reject_words": LABEL_WORDS,
        "require_digit": True,
        "fallback": False,
        "required": True,
    },
    "national_board_no": {
        "aliases": ["national board", "natl board", "nat. board", "state and state no"],
        "crop_layout": "above",
        "caption_aliases": ["brd no"],  # "(Nat'l Brd No.)"; crop only, as it also fuzzy-matches "Beard No."
        "pattern": r"[A-Za-z0-9\-]{1,15}",
        "reject_words": LABEL_WORDS,
        "require_digit": True,
        "fallback": False,
        "required": True,
    },
    "manufactured_by": {
        "aliases": ["manufactured by"],
        "caption_aliases": ["address of manufacturer", "manufacturer"],
        "full_line": True,
        "pattern": r".{3,120}",
        "look_below": False,
        "fallback": False,  # the pattern matches any row, so a guess is just noise
        "min_alpha_ratio": 0.6,
        "require_capital": True,
        "vocabulary": True,
        "required": True,
    },
    "manufactured_for": {
        "aliases": ["manufactured for"],
        "caption_aliases": ["address of purchaser"],
        "full_line": True,
        "pattern": r".{3,120}", #. includes all chars except newlines
        "look_below": False,
        "fallback": False,
        "min_alpha_ratio": 0.6,
        "require_capital": True,
        "vocabulary": True,
        "required": False,
    },
    "material_spec": {
        # Distinctive enough (SA###) that it's worth a full-document regex
        #fallback even when the "Material spec. no." label is unreadable.
        "aliases": ["material spec", "spec no", "material spec. no"],
        "crop_layout": "above",  # printed under the value: "(Brand, Mat. Spec. No.; Thickness)"
        "crop_label_aliases": ["tube sheet", "shell material"],
        "crop_left": 3,
        "crop_down": 4,
        # S(A/B), optional separator, 2-4 digits and a trailing letter, then an optional grade
        # such as "-70", " GR C" or "-C".
        "pattern": r"S[AB][\s_-]?\d{2,4}[A-Z]?(?:[\s_-]+(?:GR\.?\s*[A-Z0-9]{1,2}|\d{2}|[A-C]))?\b",
        "required": False,
    },
}

# Confidence below this -> escalate that field to a human even if it was found.
FIELD_CONFIDENCE_THRESHOLD = 0.75

# The fields that matter most. Only a problem with one of these puts a record in the review queue
# (db/filings_db.py HIGH_PRIORITY must list the same fields; its tests check that), and only a
# missing one of these makes the slow PaddleOCR backup run.
HIGH_PRIORITY_FIELDS = ("national_board_no", "boiler_no", "serial_no", "manufactured_for", "report_date")


def backup_fields(missing: list[str]) -> list[str]:
    """
    Which of the fields Gemini left empty (or unsure of) justify running PaddleOCR on the document.
    Low-priority fields never do. A missing boiler number does not either when the serial number was
    found, because on these forms the boiler number is the serial number and the loader copies it.
    """
    needed = [name for name in HIGH_PRIORITY_FIELDS if name in missing]
    if "boiler_no" in needed and "serial_no" not in missing:
        needed.remove("boiler_no")
    return needed

# Fuzzy-match tolerance for alias matching against noisy OCR text
# (0 = exact substring only, higher = more forgiving of misreads).
#Allows for strings like "manufactored" to be read as "manufactured"
ALIAS_FUZZ_RATIO = 0.75
