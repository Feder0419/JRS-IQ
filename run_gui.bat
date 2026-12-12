@echo off
rem Starts the JRS-IQ GUI in your browser (http://localhost:8501).
rem Close this window to stop it. Run setup_gui.bat once first.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo The environment is not set up yet - run setup_gui.bat first.
    pause
    exit /b 1
)
set PYTHONUTF8=1
rem skip Streamlit's one-time e-mail prompt, which would wait for input
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
.venv\Scripts\python.exe -m streamlit run streamlit_pipeline_app_v4.py
