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

The app creates the Segmentation and Extraction input folders if they are
missing. Put PDFs directly in the selected input folder; the extraction script
does not search subfolders.

## Create the Python environment

Use 64-bit Python 3.12. From the project root, create a virtual environment
and install the segmentation requirements plus the app and extraction
dependencies:

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r .\Segmentation\segmentation\requirements.txt
& $python -m pip install streamlit google-genai pymongo
```

Install the CPU version of PaddlePaddle, then PaddleOCR:

```powershell
& $python -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
& $python -m pip install paddleocr
```

The app uses the same Python environment for its scripts. Use the `$python`
executable above for both installation and launch so Streamlit does not use a
different interpreter.

## Install Tesseract OCR

The Segmentation OCR code requires the Tesseract executable. Install Tesseract
for Windows and make sure it is located at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

That is the path configured in
`Segmentation/segmentation/program/features.py`. If Tesseract is installed in a
different location, update the `TESSERACT` setting in that file.

## Set the Gemini API key

Gemini is required by the Extraction workflow. Set the key once as a Windows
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

From the project root, run:

```powershell
& .\.venv\Scripts\python.exe -m streamlit run .\streamlit_pipeline_app_v4.py
```

Streamlit prints a local URL in PowerShell, usually `http://localhost:8501`,
and may open it automatically. Leave the PowerShell window open while using
the app. Press **Ctrl+C** in that window to stop it.
