@echo off
rem Builds JRS-IQ.exe (starts the app in its own window) and puts a shortcut
rem on the desktop. Run by setup_gui.bat; rerun on its own after moving the folder.
rem   build_app.bat --no-shortcut   only build the exe
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run setup_gui.bat first.
    exit /b 1
)
.venv\Scripts\python.exe -m PyInstaller --noconfirm --onefile --noconsole --name JRS-IQ ^
    --icon "%CD%\launcher\jrs-iq.ico" --distpath "%CD%" --workpath "%CD%\build\pyi" --specpath "%CD%\build\pyi" ^
    --log-level WARN launcher\launcher.py || exit /b 1
echo Built %CD%\JRS-IQ.exe
if /i "%~1"=="--no-shortcut" goto :done
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'JRS-IQ.lnk'));" ^
    "$s.TargetPath='%CD%\JRS-IQ.exe'; $s.WorkingDirectory='%CD%'; $s.IconLocation='%CD%\launcher\jrs-iq.ico'; $s.Description='JRS-IQ PDF Pipeline'; $s.Save(); 'Desktop shortcut: ' + $s.FullName"
:done
endlocal
