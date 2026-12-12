"""JRS-IQ.exe: starts desktop.py with the project's own Python (.venv).

Built by setup_gui.bat with PyInstaller. Kept to the standard library so the
exe stays small; everything else lives in .venv next to it.
"""
import ctypes
import subprocess
import sys
from pathlib import Path

root = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
if not (root / "desktop.py").exists():  # run from launcher/ while developing
    root = root.parent
pythonw = root / ".venv" / "Scripts" / "pythonw.exe"
if not pythonw.exists():
    ctypes.windll.user32.MessageBoxW(
        None, f"The app is not set up yet.\n\nRun setup_gui.bat in\n{root}\nonce, then start JRS-IQ again.",
        "JRS-IQ PDF Pipeline", 0x10)
    sys.exit(1)
subprocess.Popen([str(pythonw), str(root / "desktop.py")], cwd=str(root),
                 creationflags=0x00000008 | 0x00000200)  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
