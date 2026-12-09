@echo off
rem One-time setup on Windows: creates segmentation\.venv with the pinned
rem packages, then checks the machine (check_env.py).
rem Offline: if a "wheels" folder sits next to this file (made by
rem program\make_bundle.py), the packages are installed from it - no internet.
setlocal
cd /d "%~dp0"

set "PY="
py -3.13 --version >nul 2>&1 && set "PY=py -3.13"
if not defined PY (
    python --version 2>nul | findstr /b /c:"Python 3.13" >nul && set "PY=python"
)
if not defined PY (
    echo Python 3.13 64-bit was not found. Install it from https://www.python.org/downloads/
    echo ^(tick "Add python.exe to PATH"^), then run setup.bat again.
    exit /b 1
)

if not exist .venv\Scripts\python.exe (
    echo Creating .venv with %PY% ...
    %PY% -m venv .venv || exit /b 1
)

if exist wheels\ (
    echo Installing packages from the local wheels folder ^(offline^) ...
    .venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r requirements.txt || exit /b 1
) else (
    echo Installing packages from the internet ...
    .venv\Scripts\python.exe -m pip install --upgrade pip >nul
    .venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
)

echo.
.venv\Scripts\python.exe program\check_env.py
echo.
echo To use it: open a terminal here and run
echo     .venv\Scripts\activate
echo     cd program
echo     python stage2.py
endlocal
