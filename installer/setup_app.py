"""JRS-IQ-Setup.exe: installs the JRS-IQ PDF Pipeline for the current Windows user.

  1. Where to install, and which parts.
  2. What the computer still needs (Python 3.13, Tesseract, MongoDB), installed with winget if wanted.
  3. API key and database (optional here; the app's Setup page does the same later).
  4. Unpack, create the Python environments, shortcuts, an entry in Apps & features.

Installing again over an existing folder updates the program and keeps the review
data (store/, discovery_full/, extraction output). No admin rights are needed,
except for what winget installs system-wide (Windows asks).
Built by build_installer.bat; standard library only.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import winreg
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PAYLOAD = HERE / "payload.zip"
if not PAYLOAD.exists():                      # running from source
    PAYLOAD = Path(__file__).resolve().parent.parent / "build" / "installer" / "payload.zip"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app_settings as cfg  # noqa: E402

APP = "JRS-IQ PDF Pipeline"
DEFAULT_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Programs" / "JRS-IQ"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\JRS-IQ"
NO_WINDOW = 0x08000000
KEEP = ("segmentation/segmentation/program/store/", "segmentation/segmentation/program/discovery_full/",
        "Extraction/OCR/output/", "Extraction/OCR/pdfs_to_process/")
WINGET = {"python": "Python.Python.3.13", "tesseract": "UB-Mannheim.TesseractOCR", "mongo": "MongoDB.Server"}
PADDLE_INDEX = ["-i", "https://www.paddlepaddle.org.cn/packages/stable/cpu/",
                "--extra-index-url", "https://pypi.org/simple"]


# ---------------------------------------------------------------- what the computer has

def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def find_python() -> str | None:
    """A 64-bit Python 3.13."""
    probe = "import sys,struct;print(sys.executable if sys.version_info[:2]==(3,13) and struct.calcsize('P')==8 else '')"
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python313" / "python.exe"
    for cmd in (["py", "-3.13"], [str(local)], [r"C:\Program Files\Python313\python.exe"], ["python"]):
        found = _out(cmd + ["-c", probe]).splitlines()
        if found and found[-1] and Path(found[-1]).exists():
            return found[-1]
    return None


def find_tesseract() -> str | None:
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", os.environ.get("TESSERACT_CMD") or ""):
        if p and Path(p).is_file():
            return p
    return shutil.which("tesseract")


def has_winget() -> bool:
    return bool(shutil.which("winget"))


# ---------------------------------------------------------------- install steps

class Installer:
    def __init__(self, target: Path, opts: dict, log):
        self.target, self.opts, self.log = target, opts, log

    def run(self, cmd: list[str], cwd: Path | None = None) -> int:
        self.log("> " + " ".join(c if " " not in c else f'"{c}"' for c in cmd))
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        p = subprocess.Popen(cmd, cwd=str(cwd or self.target), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW, env=env)
        for line in p.stdout:
            if line.strip():
                self.log("  " + line.rstrip())
        return p.wait()

    def winget(self, what: str, user_scope: bool = False) -> None:
        self.log(f"\n=== Installing {what} with winget (Windows may ask for permission)")
        cmd = ["winget", "install", "-e", "--id", WINGET[what], "--silent",
               "--accept-package-agreements", "--accept-source-agreements"]
        if user_scope:
            cmd += ["--scope", "user"]
        if self.run(cmd, cwd=Path.home()) != 0:
            self.log(f"winget could not install {what} (it may already be installed).")

    def unpack(self) -> None:
        self.log(f"\n=== Unpacking into {self.target}")
        self.target.mkdir(parents=True, exist_ok=True)
        has_data = (self.target / KEEP[0] / "front_clusters.csv").exists()
        kept = written = 0
        with zipfile.ZipFile(PAYLOAD) as z:
            for info in z.infolist():
                name = info.filename
                if has_data and name.startswith(KEEP) and (self.target / name).exists():
                    kept += 1
                    continue
                dest = self.target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with z.open(info) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
                except PermissionError:
                    raise RuntimeError(f"{dest} is in use. Close JRS-IQ and run the installer again.")
                written += 1
        (self.target / "segmentation" / "pdf").mkdir(parents=True, exist_ok=True)   # default PDF folder
        self.log(f"{written} files written" + (f", {kept} of your existing data files kept" if kept else ""))

    def venv(self, python: str, name: str, req: str, extra: list[str] | None = None) -> bool:
        folder = self.target / name
        py = folder / "Scripts" / "python.exe"
        if not py.exists() and self.run([python, "-m", "venv", str(folder)]) != 0:
            return False
        self.run([str(py), "-m", "pip", "install", "--upgrade", "pip", "-q"])
        return self.run([str(py), "-m", "pip", "install", "-r", req, *(extra or [])]) == 0

    def shortcuts(self) -> None:
        exe, icon = self.target / "JRS-IQ.exe", self.target / "launcher" / "jrs-iq.ico"
        places = [Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs"]
        if self.opts["desktop"]:
            places.append(Path(_out(["powershell", "-NoProfile", "-Command",
                                     "[Environment]::GetFolderPath('Desktop')"]) or Path.home() / "Desktop"))
        for place in places:
            lnk = place / "JRS-IQ.lnk"
            ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');$s.TargetPath='{exe}';"
                  f"$s.WorkingDirectory='{self.target}';$s.IconLocation='{icon}';$s.Description='{APP}';$s.Save()")
            if subprocess.run(["powershell", "-NoProfile", "-Command", ps], creationflags=NO_WINDOW).returncode == 0:
                self.log(f"Shortcut: {lnk}")

    def register(self, version: str) -> None:
        """Entry in Settings > Apps, pointing at uninstall.bat."""
        t = self.target
        desktop = _out(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"])
        start = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "JRS-IQ.lnk"
        (t / "uninstall.bat").write_text(
            "@echo off\r\n"
            f"echo This removes {APP} from\r\necho   {t}\r\n"
            "echo including the review work stored there (store\\ and discovery_full\\).\r\n"
            "echo Your PDFs elsewhere and the saved keys (%APPDATA%\\JRS-IQ) are not touched.\r\n"
            "choice /m \"Remove it\"\r\nif errorlevel 2 exit /b 1\r\n"
            f"del \"{start}\" 2>nul\r\ndel \"{desktop}\\JRS-IQ.lnk\" 2>nul\r\n"
            f"reg delete \"HKCU\\{UNINSTALL_KEY}\" /f >nul 2>nul\r\n"
            f"cd /d \"%TEMP%\"\r\nstart \"\" /b cmd /c \"timeout /t 2 >nul & rd /s /q \"{t}\"\"\r\n",
            encoding="utf-8")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as k:
            for name, value in (("DisplayName", APP), ("DisplayVersion", version), ("Publisher", "JRS-IQ team"),
                                ("InstallLocation", str(t)), ("DisplayIcon", str(t / "launcher" / "jrs-iq.ico")),
                                ("UninstallString", f'cmd /c "{t / "uninstall.bat"}"')):
                winreg.SetValueEx(k, name, 0, winreg.REG_SZ, value)
            winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)

    def all(self) -> bool:
        o = self.opts
        if o["python"]:
            self.winget("python", user_scope=True)
        if o["tesseract"]:
            self.winget("tesseract")
        if o["mongo"]:
            self.winget("mongo")
        python = find_python()
        if not python:
            self.log("\nPython 3.13 (64-bit) was not found. Install it from python.org and run this installer again.")
            return False
        self.log(f"Python: {python}")
        self.unpack()
        self.log("\n=== App environment (.venv) - a few minutes")
        if not self.venv(python, ".venv", "requirements-gui.txt"):
            self.log("Installing the app packages failed (see above). Check the internet connection and run again.")
            return False
        if o["ocr"]:
            self.log("\n=== Extraction environment (.venv-ocr) - large download, can take 10+ minutes")
            if not self.venv(python, ".venv-ocr", "requirements-ocr.txt", PADDLE_INDEX):
                self.log("The extraction environment failed; the app and segmentation still work. "
                         "Run the installer again later to retry.")
        self.log("\n=== Shortcuts")
        self.shortcuts()
        version = json.loads(zipfile.ZipFile(PAYLOAD).read("installer_version.json"))["version"]
        self.register(version)
        self.log("\n=== Checking the installation")
        self.run([str(self.target / ".venv" / "Scripts" / "python.exe"),
                  str(self.target / "segmentation" / "segmentation" / "program" / "check_env.py")])
        return True


# ---------------------------------------------------------------- wizard

class Wizard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Install {APP}")
        self.geometry("720x560")
        self.minsize(640, 500)
        try:
            self.iconbitmap(str(HERE / "jrs-iq.ico"))
        except tk.TclError:
            pass
        ttk.Style(self).theme_use("vista" if "vista" in ttk.Style(self).theme_names() else "clam")
        self.target = tk.StringVar(value=str(DEFAULT_DIR))
        self.v = {k: tk.BooleanVar(value=d) for k, d in
                  (("ocr", True), ("desktop", True), ("python", False), ("tesseract", False), ("mongo", False),
                   ("start", True))}
        saved_uri = cfg.load().get("MONGODB_URI", "")
        remote = bool(saved_uri) and not saved_uri.startswith(("mongodb://localhost", "mongodb://127.0.0.1"))
        self.gemini, self.mongo_uri = tk.StringVar(), tk.StringVar()
        self.mongo_where = tk.StringVar(value="remote" if remote else "local")
        self.q: queue.Queue = queue.Queue()
        self.body = ttk.Frame(self, padding=20)
        self.body.pack(fill="both", expand=True)
        bar = ttk.Frame(self, padding=(20, 0, 20, 16))
        bar.pack(fill="x")
        self.cancel = ttk.Button(bar, text="Cancel", command=self.destroy)
        self.cancel.pack(side="right")
        self.next = ttk.Button(bar, text="Next >", command=self.forward)
        self.next.pack(side="right", padx=6)
        self.back = ttk.Button(bar, text="< Back", command=self.backward)
        self.back.pack(side="right")
        self.pages = [self.page_where, self.page_needs, self.page_settings, self.page_install, self.page_done]
        self.i = 0
        self.show()

    # ---- helpers
    def clear(self, title: str, text: str = "") -> ttk.Frame:
        for w in self.body.winfo_children():
            w.destroy()
        ttk.Label(self.body, text=title, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        if text:
            ttk.Label(self.body, text=text, wraplength=660, justify="left").pack(anchor="w", pady=(6, 12))
        f = ttk.Frame(self.body)
        f.pack(fill="both", expand=True)
        return f

    def show(self) -> None:
        self.back.configure(state="normal" if 0 < self.i < 3 else "disabled")
        self.next.configure(text="Install" if self.i == 2 else ("Finish" if self.i == 4 else "Next >"),
                            state="normal")
        self.pages[self.i]()

    def forward(self) -> None:
        if self.i == 0 and not self.check_target():
            return
        if self.i == 2 and not self.save_settings():
            return
        if self.i == 4:
            self.finish()
            return
        self.i += 1
        self.show()

    def backward(self) -> None:
        self.i -= 1
        self.show()

    # ---- pages
    def page_where(self) -> None:
        f = self.clear(f"Welcome to {APP}",
                       "This installs the app for your Windows user. It splits scanned ASME form PDFs into "
                       "records, sorts them by form, and reads their fields.\n\nIf JRS-IQ is open, close it first.")
        ttk.Label(f, text="Install folder").pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(2, 4))
        ttk.Entry(row, textvariable=self.target).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=lambda: self.target.set(
            filedialog.askdirectory(initialdir=self.target.get()) or self.target.get())).pack(side="left", padx=6)
        self.update_note = ttk.Label(f, foreground="#0a6")
        self.update_note.pack(anchor="w")
        self.target.trace_add("write", lambda *_: self.note_update())
        self.note_update()
        ttk.Checkbutton(f, text="Field extraction (PaddleOCR + Gemini; about 1.5 GB download)",
                        variable=self.v["ocr"]).pack(anchor="w", pady=(16, 2))
        ttk.Checkbutton(f, text="Shortcut on the desktop", variable=self.v["desktop"]).pack(anchor="w")
        ttk.Label(f, text=f"Needs an internet connection. Payload: {PAYLOAD.stat().st_size / 1e6:.0f} MB.",
                  foreground="#666").pack(anchor="w", pady=(16, 0))

    def note_update(self) -> None:
        t = Path(self.target.get())
        old = (t / KEEP[0] / "front_clusters.csv").exists()
        self.update_note.configure(text="An installation is here already: it will be updated and your review "
                                        "data kept." if old else "")

    def check_target(self) -> bool:
        t = Path(self.target.get().strip())
        if not t.is_absolute():
            messagebox.showerror(APP, "Choose a full folder path.")
            return False
        if t.exists() and any(t.iterdir()) and not (t / "streamlit_pipeline_app_v4.py").exists():
            return messagebox.askyesno(APP, f"{t} is not empty and is not a JRS-IQ installation.\nInstall there anyway?")
        return True

    def page_needs(self) -> None:
        f = self.clear("What this computer needs",
                       "Ticked items are installed with winget (Windows Package Manager). Windows may ask for "
                       "permission for each.")
        py, tess, mongo, wg = find_python(), find_tesseract(), cfg.mongo_service(), has_winget()
        rows = [("python", "Python 3.13 (64-bit)", "required", py, f"found: {py}" if py else "not found"),
                ("tesseract", "Tesseract OCR 5", "for new PDFs in segmentation", tess,
                 f"found: {tess}" if tess else "not found"),
                ("mongo", "MongoDB Server", "for extraction results (or use a server / Atlas)",
                 mongo != "missing", {"running": "installed, running", "stopped": "installed, not running"}
                 .get(mongo, "not installed"))]
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        for r, (key, name, why, ok, state) in enumerate(rows):
            ttk.Label(grid, text="✔" if ok else "✖", foreground="#0a6" if ok else "#c33",
                      font=("Segoe UI", 12)).grid(row=r, column=0, sticky="w", pady=4)
            ttk.Label(grid, text=name, font=("Segoe UI", 10, "bold")).grid(row=r, column=1, sticky="w", padx=8)
            ttk.Label(grid, text=f"{state}  ({why})", foreground="#444").grid(row=r, column=2, sticky="w")
            if not ok:
                self.v[key].set(key != "mongo" and wg)
                ttk.Checkbutton(grid, text="install", variable=self.v[key],
                                state="normal" if wg else "disabled").grid(row=r, column=3, padx=8)
            else:
                self.v[key].set(False)
        if not wg:
            ttk.Label(f, text="winget is not available: install the missing items by hand "
                              "(python.org, UB Mannheim Tesseract, MongoDB Community Server).",
                      foreground="#c33", wraplength=660).pack(anchor="w", pady=10)
        ttk.Label(f, text="MongoDB is only needed for the extraction database. You can also install it later "
                          "from the app's Setup page, or use MongoDB Atlas instead.",
                  foreground="#666", wraplength=660).pack(anchor="w", pady=(14, 0))

    def page_settings(self) -> None:
        f = self.clear("API key and database (optional)",
                       "You can leave these empty and set them later in the app (Settings > Setup). "
                       "They are stored encrypted for your Windows user, never in the program folder.")
        has_key = bool(cfg.current("GEMINI_API_KEY"))
        ttk.Label(f, text="Gemini API key" + ("  (one is saved already; leave empty to keep it)" if has_key else ""),
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(2, 2))
        ttk.Entry(row, textvariable=self.gemini, show="•").pack(side="left", fill="x", expand=True)
        self.key_note = ttk.Label(f, text="From https://aistudio.google.com/apikey", foreground="#666")
        ttk.Button(row, text="Test", command=self.test_key).pack(side="left", padx=6)
        self.key_note.pack(anchor="w")
        ttk.Label(f, text="Database", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(18, 2))
        ttk.Radiobutton(f, text="MongoDB on this computer (mongodb://localhost:27017)",
                        variable=self.mongo_where, value="local").pack(anchor="w")
        ttk.Radiobutton(f, text="A MongoDB server or MongoDB Atlas - connection string:",
                        variable=self.mongo_where, value="remote").pack(anchor="w")
        ttk.Entry(f, textvariable=self.mongo_uri, show="•").pack(fill="x", padx=(22, 0), pady=2)

    def test_key(self) -> None:
        key = self.gemini.get().strip() or cfg.current("GEMINI_API_KEY")
        if not key:
            self.key_note.configure(text="Paste a key first.", foreground="#c33")
            return
        self.key_note.configure(text="Testing...", foreground="#666")
        self.update_idletasks()
        ok, msg = cfg.test_gemini(key)
        self.key_note.configure(text=msg, foreground="#0a6" if ok else "#c33")

    def save_settings(self) -> bool:
        updates = {}
        if self.gemini.get().strip():
            updates["GEMINI_API_KEY"] = self.gemini.get()
        if self.mongo_where.get() == "remote":
            if not self.mongo_uri.get().strip() and not cfg.load().get("MONGODB_URI"):
                messagebox.showerror(APP, "Paste the connection string, or choose 'on this computer'.")
                return False
            if self.mongo_uri.get().strip():
                updates["MONGODB_URI"] = self.mongo_uri.get()
        else:
            updates["MONGODB_URI"] = None
        try:
            cfg.save(updates, mark_done=bool(updates.get("GEMINI_API_KEY") or cfg.current("GEMINI_API_KEY")))
        except OSError as exc:
            messagebox.showerror(APP, f"Could not save the settings: {exc}")
            return False
        self.gemini.set("")
        self.mongo_uri.set("")
        return True

    def page_install(self) -> None:
        f = self.clear("Installing", "This takes a few minutes (longer with field extraction).")
        self.next.configure(state="disabled")
        self.back.configure(state="disabled")
        self.cancel.configure(state="disabled")
        self.bar = ttk.Progressbar(f, mode="indeterminate")
        self.bar.pack(fill="x")
        self.bar.start(12)
        box = ttk.Frame(f)
        box.pack(fill="both", expand=True, pady=8)
        self.text = tk.Text(box, height=18, font=("Consolas", 9), wrap="none")
        sb = ttk.Scrollbar(box, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)
        opts = {k: v.get() for k, v in self.v.items()}
        job = Installer(Path(self.target.get().strip()), opts, self.q.put)

        def work():
            try:
                self.q.put(("done", job.all()))
            except Exception as exc:  # report, never crash silently
                self.q.put(f"\nERROR: {exc}")
                self.q.put(("done", False))
        threading.Thread(target=work, daemon=True).start()
        self.poll()

    def poll(self) -> None:
        while True:
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple):
                self.ok = item[1]
                self.bar.stop()
                self.cancel.configure(state="normal")
                self.next.configure(state="normal", text="Next >")
                if not self.ok:
                    self.text.insert("end", "\nInstallation did not finish. Fix the problem above and run the "
                                            "installer again (it continues where it was).\n")
                    self.next.configure(state="disabled")
                self.text.see("end")
                return
            self.text.insert("end", item + "\n")
            self.text.see("end")
        self.after(150, self.poll)

    def page_done(self) -> None:
        f = self.clear("JRS-IQ is installed",
                       f"Start it from the JRS-IQ shortcut (Start menu{' and desktop' if self.v['desktop'].get() else ''}).\n\n"
                       "API keys and the database can be changed any time in the app under Settings > Setup. "
                       "To remove the app: Windows Settings > Apps > JRS-IQ PDF Pipeline.")
        ttk.Checkbutton(f, text="Start JRS-IQ now", variable=self.v["start"]).pack(anchor="w")
        self.back.configure(state="disabled")
        self.cancel.configure(state="disabled")

    def finish(self) -> None:
        if self.v["start"].get():
            exe = Path(self.target.get().strip()) / "JRS-IQ.exe"
            if exe.exists():
                os.startfile(exe)  # noqa: S606
        self.destroy()


if __name__ == "__main__":
    if not PAYLOAD.exists():
        messagebox.showerror(APP, "This installer is incomplete (payload.zip is missing).")
        sys.exit(1)
    Wizard().mainloop()
