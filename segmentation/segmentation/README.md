# segmentation

Scripts that split scanned PDF forms into one record per file, sorted by
form type, with flipped pages rotated back to right-side-up.

## Where to put the PDFs

Create a folder named `pdf` **next to** (outside of) this `segmentation`
folder, and drop the PDF files to process straight into it:

```
JRS-IQ/              <- repo root
├── pdf/              <- create this folder, put PDFs directly here (not in git)
│   ├── xxx.pdf
│   └── yyy.pdf
└── segmentation/      <- this repo's code
    └── program/
```

The scripts default to looking for `pdf/` two levels up from
`segmentation/program/`, so no code changes or extra arguments are needed.

## Setup

What a machine needs:

| | Version | Where |
|---|---|---|
| Windows 10/11, 64-bit | | tested on Windows 11 |
| Python | **3.13**, 64-bit | python.org - tick "Add python.exe to PATH" |
| Tesseract OCR | **5.x** (UB Mannheim build) | default `C:\Program Files\Tesseract-OCR\`; elsewhere: set `TESSERACT_CMD` to the full path of tesseract.exe |
| Python packages | pinned in `requirements.txt` | installed into `segmentation\.venv` by `setup.bat` |
| The PDFs | exact file names | `JRS-IQ\pdf\` (next to `segmentation\`), or set `JRS_PDF_DIR` - not in git (3.5 GB) |
| Cached data | in git | `program\store\` - fingerprints, OCR text, models, review CSVs |

Keep the project **outside OneDrive** (e.g. `C:\JRS-IQ`): syncing locks files
and the scripts then fail to write. Tesseract is only needed when OCR runs
(new PDFs, `ingest.py`); stage 2 on the stored data runs without it.

Then, once:

```
segmentation\setup.bat                  # creates .venv, installs packages, runs check_env.py
```

`python program\check_env.py` checks everything above at any time and says
what to fix. To set it up by hand instead:

```
cd segmentation
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Offline bundle (deliverable)

```
python program\make_bundle.py           # -> JRS-IQ\dist\JRS-IQ-segmentation-<date>.zip (~250 MB)
python program\make_bundle.py --with-pdfs
```

The zip holds the code, the stored data and every package as a wheel, so
`setup.bat` on the receiving machine installs without internet. Put the
Tesseract and Python installers in `segmentation\installers\` first to ship
them in the zip too.

## How to run

```
cd segmentation\program
python stage1_discover.py          # step 1: scan all PDFs, produce discovery_full/ for manual labeling
```

Once it finishes, open each cluster's folder under `discovery_full/clusters/`
(`thumbnail.png` for a quick look, `full/` for full-resolution pages you can
actually read) and fill in `discovery_full/labels_template.csv` directly
(one row per cluster: role / form code / rotation - see the comment block at
the top of stage1_discover.py for the column meanings), then run:

```
python ocr_titles.py               # step 2a: OCR the title of every front page (cached, incremental)
python stage2_segment.py           # step 2b: split, rotate, and write the results
```

Clusters group pages by layout only, so two refinements sit on top of the
cluster labels:

- `discovery_full/page_overrides.csv` - per-file / per-page-range rules
  (role, form code, rotation, pages per record) that win over the cluster
  labels. Used for the three small files, whose pages get merged into mixed
  clusters by the big files.
- `discovery_full/front_ocr.csv` - title OCR written by `ocr_titles.py`;
  stage 2 reads form codes from its title keywords (e.g. P-3's
  "SUPERHEATERS, WATERWALLS, AND ECONOMIZERS"), which separates forms that
  share a layout such as H-3 and P-3. Rerun `ocr_titles.py` after changing
  labels or overrides.

Form code priority: override > OCR > cluster label. Results land in
`../../segmented_form/form_<code>/`, along with a `manifest.csv` whose
`label_source` / `cluster_code` / `ocr_code` columns show where each
record's form code came from.

See the comment block at the top of each script for more detail on the
fields.

## New pipeline (page-level labels, fronts-only clustering) - in progress

Replaces the stage1/stage2 flow above step by step. Everything persistent
lives in `program/store/`; labels are kept per page, so re-clustering or
importing new PDFs never invalidates earlier tagging work.

Quick start - three entry scripts run the steps below in order and stop at
the first failure:

```
python stage1.py            # steps 1-4 -> review page store/front_clusters/index.html
# review: fill store/front_clusters.csv (variants rows, then clusters); close Excel
python stage2.py            # steps 5-6 + spot-check page -> ../../segmented_form/
# answer the spot-check page, press "Export CSV"
python final_report.py      # accuracy report (finds spotcheck_results.csv in Downloads)
```

Clusters holding several forms are confirmed as `mixed` (or as a list such
as `154-A, U-1A, U-1`). `stage2.py` then pauses with a page-by-page review
(`store/page_review/index.html` + `store/page_review.csv`; any code, `other`,
`continuation` or `ignore`) and continues once every page is filled in. A
list of editions of one form (`H-3_A, H-3_B`) simply means that form.

`stage1.py --recode` skips OCR after editing the title rules in forms.py;
`--help` on each lists the other options. The individual steps:

```
python ingest.py            # 1. fingerprint + OCR every new page (incremental, both orientations)
python bootstrap_labels.py  # 2. old cluster tags -> store/page_labels.csv, with automatic fixes
python classify_roles.py    # 3. front / continuation / ignore + rotation for every page
python cluster_fronts.py    # 4. cluster fronts only, OCR health check, split mixed clusters
# label: open store/front_clusters/index.html, fill form_code / confirmed in store/front_clusters.csv
python apply_cluster_labels.py  # 5. write confirmed cluster labels onto pages (page_labels.csv)
python segment_records.py   # 6. one PDF per record -> ../../segmented_form/v2/ + manifest.csv, summary.json
```

Form editions: some forms were printed in clearly different layouts (H-3:
older layout with certificates on the front vs. a denser one with certificates
on page 2; U-1A: 1969 vs. 1981). `cluster_fronts.py` looks for them in every
form code and puts them at the top of the same review:

- `index.html` step 1 shows each candidate edition side by side; the matching
  `variants:<code>` row in `front_clusters.csv` takes yes (different layouts,
  filed separately) or no (one form). Editions given the same name in that
  row's form_code are merged, e.g. `A=old,B=old,C=new`.
- Editions are proposed from the layout, then every page is re-assigned
  using OCR words learnt per edition plus its nearest pages, so dark or
  blurry scans are not filed by darkness (the row's `evidence` lists the
  words and how many pages moved).
- Clusters only need their form type confirmed (`H-3`); each page's
  edition is decided on its own, and `variant_share` shows how a cluster's
  pages divide. Writing `H-3_C` in form_code forces the whole cluster into
  that edition.
- `segment_records.py` files records of confirmed forms as `<code>_<edition>`
  (`variant_margin` in the manifest shows how clear-cut the edition was).

After changing the title rules in `forms.py`, `python ingest.py --recode`
recomputes the title codes from the cached OCR text without re-running OCR.

Measuring real accuracy (after labeling and segmenting):

```
python make_spotcheck.py    # stratified sample of 100 records -> ../../segmented_form/spotcheck/index.html
# answer every record in the browser, press "Export CSV"
python spotcheck_report.py path\to\spotcheck_results.csv   # per-form + weighted accuracy with 95% CIs
```

`segment_records.py` sorts records into `form_<code>/` only when the form
code is confirmed, read from the page's own title, or comes from a cluster
that passed the health check; everything else goes to `_needs_review/`.

Files to review by hand:

- `store/label_fixes.csv` - every label the bootstrap changed automatically
  (ignore pages sitting between two fronts -> continuation; pages whose title
  OCR reads a form title -> front; front rotations corrected by OCR).
  To overrule one, edit its row in `store/page_labels.csv` and set
  `source` to `human`; human rows are never overwritten.
- `store/role_review.csv` - pages whose label the nearest-neighbour check
  disagrees with, and new pages it is not confident about (pending pool).
- `store/front_clusters.csv` + `store/front_clusters/cluster_XXX/` - one row
  per front-page cluster with an OCR health-check `status`
  (`ready` / `needs_review` / `split` / `pending`) and a `suggested_code`;
  fill in `form_code` / `confirmed`.
