"""JRS-IQ as a desktop app: starts the Streamlit app in the background and
shows it in its own window (Edge WebView2). Closing the window stops it.

Started by JRS-IQ.exe (built by setup_gui.bat) or by hand:
    .venv\\Scripts\\pythonw.exe desktop.py
If the app window cannot open, the app is shown in the default browser
instead; then it keeps running until this process is ended.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "streamlit_pipeline_app_v4.py"
LOG = ROOT / "logs" / "app.log"
TITLE = "JRS-IQ PDF Pipeline"

LOADING = """<html><body style="font-family:Segoe UI,sans-serif;display:flex;align-items:center;
justify-content:center;height:95vh;color:#444"><div style="text-align:center">
<h2>JRS-IQ PDF Pipeline</h2><p id="m">Starting...</p></div></body></html>"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def streamlit_credentials() -> None:
    """Skip Streamlit's one-time e-mail prompt, which would wait for input."""
    f = Path.home() / ".streamlit" / "credentials.toml"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('[general]\nemail = ""\n', encoding="utf-8")


def start_server(port: int) -> subprocess.Popen:
    LOG.parent.mkdir(exist_ok=True)
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":  # the server needs a normal interpreter
        python = python.with_name("python.exe")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [str(python), "-m", "streamlit", "run", str(APP),
           "--server.headless=true", f"--server.port={port}", "--server.address=127.0.0.1",
           "--browser.gatherUsageStats=false", "--server.fileWatcherType=none"]
    log = open(LOG, "w", encoding="utf-8")
    return subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 120) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.4)
    return False


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        # the server may have started helpers (scripts run from the app): end the tree
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def fail(msg: str) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, msg, TITLE, 0x10)
    except Exception:
        print(msg, file=sys.stderr)


def main() -> None:
    streamlit_credentials()
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = start_server(port)
    try:
        try:
            import webview
        except ImportError:
            webview = None
        if webview is None:
            if not wait_ready(port, proc):
                fail(f"The app did not start. See {LOG}")
                return
            webbrowser.open(url)
            proc.wait()
            return

        webview.settings["ALLOW_DOWNLOADS"] = True  # csv / pdf download buttons
        window = webview.create_window(TITLE, html=LOADING, width=1500, height=950, min_size=(900, 600),
                                       maximized=True, text_select=True, zoomable=True)

        def load():
            if wait_ready(port, proc):
                window.load_url(url)
            else:
                window.evaluate_js("document.getElementById('m').innerText="
                                   f"{('The app did not start - see ' + str(LOG)).__repr__()}")

        threading.Thread(target=load, daemon=True).start()
        try:
            webview.start(private_mode=False, storage_path=str(ROOT / "logs" / "webview"))
        except Exception as exc:  # no WebView2 runtime: use the browser
            if not wait_ready(port, proc):
                fail(f"The app did not start. See {LOG}")
                return
            print(f"app window failed ({exc}); opening the browser", file=sys.stderr)
            webbrowser.open(url)
            proc.wait()
    finally:
        stop(proc)


if __name__ == "__main__":
    main()
