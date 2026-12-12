@echo off
rem Builds dist\JRS-IQ-Setup.exe: one file to give a teammate. It installs the app
rem for their Windows user, the Python environments, shortcuts, and asks for the
rem API key and database (all optional; the app's Setup page does the same).
rem Needs .venv (setup_gui.bat). The installer holds derived data of the scanned
rem PDFs (OCR text, fingerprints): share it privately only, never publicly.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run setup_gui.bat first.
    exit /b 1
)
echo === 1/3  Launcher JRS-IQ.exe
call "%~dp0build_app.bat" --no-shortcut || exit /b 1
echo === 2/3  Packing the app
.venv\Scripts\python.exe installer\make_payload.py || exit /b 1
echo === 3/3  Installer
.venv\Scripts\python.exe -m PyInstaller --noconfirm --onefile --noconsole --name JRS-IQ-Setup ^
    --icon "%CD%\launcher\jrs-iq.ico" --distpath "%CD%\dist" --workpath "%CD%\build\pyi-setup" --specpath "%CD%\build\pyi-setup" ^
    --add-data "%CD%\build\installer\payload.zip;." --add-data "%CD%\launcher\jrs-iq.ico;." ^
    --paths "%CD%" --hidden-import app_settings --log-level WARN installer\setup_app.py || exit /b 1
echo.
echo Built %CD%\dist\JRS-IQ-Setup.exe
endlocal
