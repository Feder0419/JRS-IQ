"""Setup screen: API keys and the MongoDB connection (stored by app_settings.py)."""
from __future__ import annotations

import streamlit as st

import app_settings as cfg

WHERE = {"app": "saved in this app (encrypted)", "windows": "set in Windows (setx)", "": "not set"}


def _state(name: str) -> str:
    return WHERE[cfg.source(name)]


def key_box(name: str, title: str, help_text: str, test=None) -> None:
    """Password box for one key. The saved key is never shown, only whether there is one."""
    st.markdown(f"**{title}** — {_state(name)}")
    new = st.text_input(title, type="password", key=f"su_{name}", label_visibility="collapsed",
                        placeholder="Paste a new key to replace it" if cfg.current(name) else "Paste the key here",
                        help=help_text)
    c = st.columns([1, 1, 1, 3])
    if c[0].button("Save", key=f"su_save_{name}", type="primary", disabled=not new.strip()):
        cfg.save({name: new})
        st.session_state.pop(f"su_{name}", None)
        st.session_state["su_msg"] = f"{title} saved."
        st.rerun()
    if test and c[1].button("Test", key=f"su_test_{name}", disabled=not (new.strip() or cfg.current(name))):
        with st.spinner("Asking the service..."):
            ok, msg = test(new.strip() or cfg.current(name))
        (st.success if ok else st.error)(msg)
    if cfg.source(name) == "app" and c[2].button("Remove", key=f"su_del_{name}"):
        cfg.save({name: None})
        st.session_state["su_msg"] = f"{title} removed from the app."
        st.rerun()


def mongo_section() -> None:
    st.subheader("Database (MongoDB)")
    st.caption("Extraction results and the field corrections are stored in MongoDB. "
               "Segmentation and its review screens do not need it.")
    uri_now = cfg.current("MONGODB_URI") or cfg.DEFAULTS["MONGODB_URI"]
    local = uri_now.startswith("mongodb://localhost") or uri_now.startswith("mongodb://127.0.0.1")
    where = st.radio("Where is the database?", ["On this computer", "On a server or MongoDB Atlas"],
                     index=0 if local else 1, horizontal=True, key="su_mongo_where")
    if where == "On this computer":
        state = cfg.mongo_service()
        if state == "running":
            st.success("MongoDB is installed and running on this computer.")
        elif state == "stopped":
            st.warning("MongoDB is installed but not running.")
            if st.button("Start MongoDB", key="su_mongo_start", icon=":material/play_arrow:"):
                cfg.start_mongo()
                st.info("Windows asks for permission; then press 'Check again'.")
        else:
            st.warning("MongoDB is not installed on this computer.")
            st.caption("Installs the free MongoDB Community Server with winget (about 700 MB; Windows asks "
                       "for admin rights). It then runs in the background as a Windows service.")
            if st.button("Install MongoDB", key="su_mongo_install", type="primary", icon=":material/download:"):
                cfg.install_mongo()
                st.info("A console window opened for the installation. When it says Done, press 'Check again'.")
        if st.button("Check again", key="su_mongo_recheck", icon=":material/refresh:"):
            _reconnect()
        uri, ca = "mongodb://localhost:27017", ""
        if not local and st.button("Use this computer's database", key="su_mongo_local"):
            cfg.save({"MONGODB_URI": None, "MONGODB_TLS_CA_FILE": None})
            st.rerun()
    else:
        st.markdown(f"**Connection string** — {_state('MONGODB_URI')}")
        uri = st.text_input("Connection string", type="password", key="su_uri", label_visibility="collapsed",
                            placeholder="mongodb+srv://user:password@cluster.example.mongodb.net/",
                            help="From MongoDB Atlas: Connect > Drivers. Stored encrypted; never shown again.")
        ca = st.text_input("TLS certificate file (only if your server needs one)",
                           cfg.current("MONGODB_TLS_CA_FILE"), key="su_ca")
    c1, c2 = st.columns(2)
    db = c1.text_input("Database name", cfg.current("MONGODB_DB") or cfg.DEFAULTS["MONGODB_DB"], key="su_db")
    coll = c2.text_input("Collection", cfg.current("MONGODB_COLLECTION") or cfg.DEFAULTS["MONGODB_COLLECTION"],
                         key="su_coll")
    test_uri = uri.strip() or (uri_now if where != "On this computer" else "mongodb://localhost:27017")
    b = st.columns([1, 1, 4])
    if b[0].button("Test connection", key="su_mongo_test"):
        with st.spinner("Connecting..."):
            ok, msg = cfg.test_mongo(test_uri, db, coll, ca)
        (st.success if ok else st.error)(msg)
    if b[1].button("Save", key="su_mongo_save", type="primary"):
        updates = {"MONGODB_DB": None if db == cfg.DEFAULTS["MONGODB_DB"] else db,
                   "MONGODB_COLLECTION": None if coll == cfg.DEFAULTS["MONGODB_COLLECTION"] else coll}
        if where == "On this computer":
            updates.update(MONGODB_URI=None, MONGODB_TLS_CA_FILE=None)
        else:
            updates["MONGODB_TLS_CA_FILE"] = ca
            if uri.strip():
                updates["MONGODB_URI"] = uri
        cfg.save(updates)
        st.session_state.pop("su_uri", None)
        st.session_state["su_msg"] = "Database settings saved."
        _reconnect()
        st.rerun()


def _reconnect() -> None:
    try:
        import extraction_ui
        extraction_ui.reconnect()
    except Exception:
        pass


def setup_page() -> None:
    cfg.apply()
    st.header("Setup")
    st.caption(f"Stored for your Windows user in {cfg.FILE}. Keys and the database address are encrypted "
               "(Windows DPAPI) and are never shown again after saving.")
    if msg := st.session_state.pop("su_msg", None):
        st.success(msg)

    st.subheader("API keys")
    key_box("GEMINI_API_KEY", "Gemini API key",
            "Needed to read the fields of the PDFs. Get one at https://aistudio.google.com/apikey",
            test=cfg.test_gemini)
    st.caption("Get a key at [Google AI Studio](https://aistudio.google.com/apikey). Batch jobs are billed "
               "to the Google account the key belongs to.")
    model = st.text_input("Gemini model", cfg.current("GEMINI_MODEL") or cfg.DEFAULTS["GEMINI_MODEL"], key="su_model")
    if model.strip() != (cfg.current("GEMINI_MODEL") or cfg.DEFAULTS["GEMINI_MODEL"]) and \
            st.button("Save model", key="su_model_save"):
        cfg.save({"GEMINI_MODEL": None if model.strip() == cfg.DEFAULTS["GEMINI_MODEL"] else model})
        st.rerun()
    with st.expander("Optional: Anthropic API key (a second check of doubtful fields)"):
        key_box("ANTHROPIC_API_KEY", "Anthropic API key",
                "Optional. Without it the second check is skipped.")
        st.caption("Also needs the `anthropic` package in the OCR environment: "
                   "`.venv-ocr\\Scripts\\python -m pip install anthropic`")

    st.divider()
    mongo_section()

    st.divider()
    st.subheader("Everything at a glance")
    try:
        import extraction_ui
        st.dataframe(extraction_ui.setup_rows(extraction_ui.EXT_INPUT), hide_index=True, width="stretch")
    except Exception as exc:
        st.caption(f"(status table unavailable: {type(exc).__name__})")
