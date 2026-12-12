@echo off
rem One-time setup of the GUI on Windows. Creates two environments:
rem   .venv      the GUI + segmentation pipeline (requirements-gui.txt)
rem   .venv-ocr  PaddleOCR for field extraction (requirements-ocr.txt) - kept
rem              apart because its numpy/opencv versions clash with segmentation
rem Then checks the machine (check_env.py) and builds JRS-IQ.exe. Rerunning is safe.
setlocal
cd /d "%~dp0"

set "PY="
py -3.13 --version >nul 2>&1 && set "PY=py -3.13"
if not defined PY (
    python --version 2>nul | findstr /b /c:"Python 3.13" >nul && set "PY=python"
)
if not defined PY (
    echo Python 3.13 64-bit was not found. Install it from https://www.python.org/downloads/
    echo ^(tick "Add python.exe to PATH"^), then run setup_gui.bat again.
    exit /b 1
)

echo === 1/2  GUI + segmentation environment (.venv)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || exit /b 1
.venv\Scripts\python.exe -m pip install --upgrade pip -q
.venv\Scripts\python.exe -m pip install -r requirements-gui.txt || exit /b 1

echo.
echo === 2/2  OCR environment for field extraction (.venv-ocr) - large download
if not exist .venv-ocr\Scripts\python.exe %PY% -m venv .venv-ocr || exit /b 1
.venv-ocr\Scripts\python.exe -m pip install --upgrade pip -q
.venv-ocr\Scripts\python.exe -m pip install -r requirements-ocr.txt -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ --extra-index-url https://pypi.org/simple || (
    echo The OCR environment failed to install. The GUI and segmentation still work;
    echo only field extraction's PaddleOCR fallback needs it.
)

echo.
.venv\Scripts\python.exe segmentation\segmentation\program\check_env.py
echo.
echo === App window: JRS-IQ.exe and a desktop shortcut
call "%~dp0build_app.bat" || echo Building JRS-IQ.exe failed - start the app with run_gui.bat instead.
echo.
echo Start the app with JRS-IQ.exe (or the JRS-IQ shortcut on the desktop).
echo run_gui.bat opens the same app in the browser instead.
endlocal
