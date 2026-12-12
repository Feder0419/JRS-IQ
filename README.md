# JRS-IQ Streamlit Pipeline

This README covers setting up the Streamlit operator app on Windows from a
single project checkout containing the app, Segmentation, and Extraction code.

## Project layout

Open PowerShell in the project root. The expected layout is:

```text
CapstoneFinal/
├── streamlit_pipeline_app_v4.py
├── Segmentation/
│   ├── pdf/                       # segmentation input PDFs
│   └── segmentation/program/      # segmentation scripts
└── Extraction/
    └── OCR/
        ├── pdfs_to_process/       # extraction input PDFs
        └── output/                # extraction results
```

Segmentation PDFs do not have to be in `Segmentation/pdf/`: in the app,
**Choose PDFs to process** picks files or folders anywhere on this computer
(file dialog, or paste paths) and the pipeline reads them in place - nothing
is copied. The choice is saved in
`Segmentation/segmentation/program/store/pdf_sources.json` (local to this
machine, not in git); **Stop using a list** goes back to every PDF in
`Segmentation/pdf/`. File names must be unique - page labels are keyed by
file name. PDFs that were not picked keep their labels; stage 2 only splits
the picked ones. The extraction script still reads a flat input folder and
does not search subfolders.

## Install with JRS-IQ-Setup.exe (easiest)

Download **`JRS-IQ-Setup.exe`** from the repository's
[Releases](https://github.com/Feder0419/JRS-IQ/releases) page (too large for git
itself), run it and follow the wizard. It installs the app for your
Windows user (default `%LOCALAPPDATA%\Programs\JRS-IQ`, no admin rights), offers
to install what is missing with winget (Python 3.13, Tesseract 5, MongoDB),
asks for the Gemini API key and the database (optional - the app's
**Settings > Setup** page does the same later), creates the Python environments
and Start-menu/desktop shortcuts, and adds an uninstall entry under
Windows Settings > Apps. Running a newer installer over an existing
installation updates the program and keeps the review data.

Windows SmartScreen may warn about an unknown publisher (the exe is not
signed): **More info > Run anyway**.

Build the installer with `build_installer.bat` (needs `.venv`); it writes
`dist\JRS-IQ-Setup.exe`. It contains the segmentation history (OCR text and
fingerprints of the scanned pages), so share it privately only.

## Set up from the source folder (developers)

Needs 64-bit **Python 3.13** (python.org, tick "Add python.exe to PATH") and
Tesseract OCR 5 (below). Then double-click **`setup_gui.bat`**, or from
PowerShell in the project root:

```powershell
.\setup_gui.bat
```

It creates two environments, checks the machine and builds `JRS-IQ.exe`:

| Environment | Requirements | Used for |
|---|---|---|
| `.venv` | `requirements-gui.txt` (includes the pinned segmentation requirements) | the app and all segmentation scripts |
| `.venv-ocr` | `requirements-ocr.txt` (PaddlePaddle CPU, PaddleOCR, google-genai) | `field_extraction.py` only - the app runs it with this interpreter |

PaddleOCR needs older numpy/opencv versions than the segmentation pipeline,
whose fingerprints and saved models depend on its pinned versions, so the two
are kept apart. If `.venv-ocr` is missing, the app runs extraction with `.venv`.

## Install Tesseract OCR

Install Tesseract 5 for Windows (UB Mannheim build). The pipeline finds it at
`C:\Program Files\Tesseract-OCR\tesseract.exe`, on PATH, or wherever the
`TESSERACT_CMD` environment variable points. It is only used when new pages
are OCRed (stage 1 on PDFs not yet ingested).

## Set the Gemini API key and the database

In the app: **Settings > Setup**. Keys and the MongoDB address are stored
encrypted (Windows DPAPI) for your Windows user in `%APPDATA%\JRS-IQ\settings.json`,
never in the project folder; the page can test the key and the connection,
and install or start MongoDB on this computer.

Alternatively, set the key as a Windows
user environment variable from PowerShell:

```powershell
[Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "paste-your-key-here", "User")
```

Close and reopen PowerShell after setting it. The value is stored in your user
environment; do not commit it to the repositories or share it in screenshots.
Check that it is available without printing the key:

```powershell
if ($env:GEMINI_API_KEY) { "GEMINI_API_KEY is set" } else { "GEMINI_API_KEY is missing" }
```

## Start the app

Double-click **`JRS-IQ.exe`** in the project folder (or the **JRS-IQ** shortcut
on the desktop). Both are made by `setup_gui.bat` (`build_app.bat` rebuilds
them, e.g. after moving the folder). The app opens in its own window; closing
the window stops it. Its log is `logs/app.log`. The window uses Microsoft Edge
WebView2, which Windows 10/11 already have; without it the app opens in the
browser instead.

## Review screens

The sidebar has one screen per review, each writing the same csv the scripts read,
so nothing has to be typed into a csv by hand:

| Screen | What you decide | Saved to |
|---|---|---|
| Cluster review | the form type of each cluster (or mixed / continuation / ignore / other) | `store/front_clusters.csv` |
| Form editions | whether H-3_A/B/C... are different layouts, and their names, with one page of each side by side | `variants:` rows of `front_clusters.csv` |
| Mixed pages | the form of each page of a mixed cluster | `store/page_review.csv` |
| Suspects | role, form and rotation of each page of a flagged record or left-out page | `store/suspects.csv` |
| Field review | the correct value of each flagged field (number, date, maker...), with the snippet, Gemini's and PaddleOCR's readings and the page | MongoDB, via `filings_db.resolve` |

The **Extraction** screen first shows what extraction needs and whether it is there:
the `.venv-ocr` environment, `GEMINI_API_KEY` (set it yourself with
`setx GEMINI_API_KEY "<key>"` and restart the app; never type a key into the app),
the PDFs to read, and a running MongoDB (`MONGODB_URI`, default `mongodb://localhost:27017`).
It then runs `field_extraction.py`, shows the progress of its saved Gemini batches
(press Run again to continue a stopped run) and loads the results into the database.

Picking a form that has editions opens a window comparing one page of each
edition with the page under review. The Suspects list is made by `stage2.py`
(records the system is unsure about, plus every page filed nowhere) and grows
after `final_report.py` (records the spot check found wrong, and records like
them). Run `stage2.py` again to apply what was checked.

## Start in the browser instead

Double-click **`run_gui.bat`**, or from the project root:

```powershell
& .\.venv\Scripts\python.exe -m streamlit run .\streamlit_pipeline_app_v4.py
```

Streamlit opens `http://localhost:8501` in the browser. Leave the window open
while using the app; close it (or press **Ctrl+C**) to stop.
