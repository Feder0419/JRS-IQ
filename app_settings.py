"""Settings of the JRS-IQ app: API keys and the MongoDB connection.

Stored per Windows user in %APPDATA%\\JRS-IQ\\settings.json, outside the program
folder (so reinstalling keeps them and they never end up in git). Keys and the
MongoDB address are encrypted with Windows DPAPI: only the same Windows user on
the same computer can read them back. Standard library only, so the installer
can use this file too.

A value saved here wins over the same environment variable set in Windows
(setx); clearing it here falls back to the Windows one again.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import subprocess
import urllib.error
import urllib.request
from ctypes import wintypes
from pathlib import Path

FOLDER = Path(os.environ.get("APPDATA", Path.home())) / "JRS-IQ"
FILE = FOLDER / "settings.json"

SECRET = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "MONGODB_URI")   # a URI can hold a password
PLAIN = ("GEMINI_MODEL", "MONGODB_DB", "MONGODB_COLLECTION", "MONGODB_TLS_CA_FILE")
DEFAULTS = {"GEMINI_MODEL": "gemini-3.6-flash", "MONGODB_URI": "mongodb://localhost:27017",
            "MONGODB_DB": "jrs_iq", "MONGODB_COLLECTION": "filings"}
INHERITED = {k: os.environ.get(k) for k in SECRET + PLAIN}   # what Windows gave this process

MONGO_SERVICE = "MongoDB"
WINGET_MONGO = "winget install -e --id MongoDB.Server --accept-package-agreements --accept-source-agreements"


# ---------------------------------------------------------------- DPAPI

class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _crypt(data: bytes, protect: bool) -> bytes:
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    buf = ctypes.create_string_buffer(data, len(data))
    src, out = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), _Blob()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if protect:
        ok = fn(ctypes.byref(src), "JRS-IQ", None, None, None, 0x1, ctypes.byref(out))
    else:
        ok = fn(ctypes.byref(src), None, None, None, None, 0x1, ctypes.byref(out))
    if not ok:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


# ---------------------------------------------------------------- read / write

def _raw() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load() -> dict[str, str]:
    """Saved values, decrypted. A value that cannot be decrypted (other user/PC) is left out."""
    out = {}
    for name, value in _raw().get("values", {}).items():
        if name in SECRET:
            try:
                value = _crypt(base64.b64decode(value), protect=False).decode("utf-8")
            except (OSError, ValueError):
                continue
        if value:
            out[name] = value
    return out


def save(updates: dict[str, str | None], mark_done: bool = True) -> None:
    """Store the given values; None or '' removes one."""
    raw = _raw()
    values = raw.setdefault("values", {})
    for name, value in updates.items():
        if name not in SECRET + PLAIN:
            raise KeyError(name)
        value = (value or "").strip()
        if not value:
            values.pop(name, None)
        elif name in SECRET:
            values[name] = base64.b64encode(_crypt(value.encode("utf-8"), protect=True)).decode("ascii")
        else:
            values[name] = value
    if mark_done:
        raw["setup_done"] = True
    FOLDER.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    os.replace(tmp, FILE)
    apply()


def setup_done() -> bool:
    return bool(_raw().get("setup_done"))


def apply() -> dict[str, str]:
    """Put the settings into os.environ, so this process and every script it starts sees them."""
    saved = load()
    for name in SECRET + PLAIN:
        value = saved.get(name) or INHERITED.get(name)
        if value:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)
    return saved


def source(name: str) -> str:
    """Where the value in use comes from: 'app', 'windows' or ''."""
    if name in load():
        return "app"
    return "windows" if INHERITED.get(name) else ""


def current(name: str) -> str:
    return load().get(name) or INHERITED.get(name) or ""


# ---------------------------------------------------------------- checks

def test_gemini(key: str, timeout: float = 15) -> tuple[bool, str]:
    """Ask Google whether the key works (lists one model). The key is sent only to Google."""
    req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
                                 headers={"x-goog-api-key": key.strip()})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True, "The key works."
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401, 403):
            return False, f"Google refused the key (HTTP {exc.code}). Check that it was copied whole."
        return False, f"Google answered HTTP {exc.code}; try again later."
    except (urllib.error.URLError, OSError) as exc:
        return False, f"Could not reach Google ({getattr(exc, 'reason', exc)}). Check the internet connection."


def test_mongo(uri: str, db: str, collection: str, ca_file: str = "", timeout_ms: int = 3000) -> tuple[bool, str]:
    try:
        from pymongo import MongoClient
    except ImportError:
        return False, "pymongo is not installed in the app environment."
    options = {"serverSelectionTimeoutMS": timeout_ms}
    if ca_file:
        options.update(tls=True, tlsCAFile=ca_file)
    try:
        client = MongoClient(uri or DEFAULTS["MONGODB_URI"], **options)
        try:
            client.admin.command("ping")
            n = client[db or DEFAULTS["MONGODB_DB"]][collection or DEFAULTS["MONGODB_COLLECTION"]].estimated_document_count()
        finally:
            client.close()
        return True, f"Connected. The collection holds {n} record(s)."
    except Exception as exc:  # pymongo raises many kinds; show only the kind, never the URI
        return False, f"Could not connect ({type(exc).__name__}). Is the server running and the address right?"


def mongo_service() -> str:
    """State of the local MongoDB Windows service: 'running', 'stopped', 'missing'."""
    try:
        out = subprocess.run(["sc", "query", MONGO_SERVICE], capture_output=True, text=True, timeout=10,
                             creationflags=0x08000000).stdout
    except OSError:
        return "missing"
    if "RUNNING" in out:
        return "running"
    if "STATE" in out:
        return "stopped"
    return "missing"


def install_mongo() -> None:
    """Install MongoDB Server with winget in a visible console (Windows asks for admin rights)."""
    subprocess.Popen(["cmd", "/c", "start", "Install MongoDB", "cmd", "/k",
                      WINGET_MONGO + " && echo. && echo Done - close this window and press 'Check again' in JRS-IQ."])


def start_mongo() -> None:
    """Start the MongoDB service (Windows asks for admin rights)."""
    subprocess.Popen(["powershell", "-NoProfile", "-Command",
                      f"Start-Process sc.exe -ArgumentList 'start','{MONGO_SERVICE}' -Verb RunAs -WindowStyle Hidden"],
                     creationflags=0x08000000)
