"""Review screens of the segmentation pipeline, used by streamlit_pipeline_app_v4.py.

Every screen reads and writes the same csv files the pipeline uses, so a
decision made here is exactly what typing it into the csv would have done:

  Clusters     store/front_clusters.csv   cluster rows: form_code, confirmed, notes
  Variants     store/front_clusters.csv   variants:<form> rows: names, confirmed
  Mixed pages  store/page_review.csv      form_code, rotation, confirmed, notes
  Suspects     store/suspects.csv         role, form_code, rotation, reviewed, notes

Pages are rendered straight from the PDFs (store.pdf_path), so the review
works on a fresh clone without the full-size sample images.
"""
from __future__ import annotations

import io
import json
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path

import fitz  # PyMuPDF
import streamlit as st
from PIL import Image, ImageOps

import store
from forms import FORM_DISPLAY, base_code, canon_code

YES = {"yes", "y", "1", "true", "x", "ok", "是", "对"}
NO = {"no", "n", "0", "false", "否", "不"}
FRONT_DIR = store.STORE / "front_clusters"
PAGE_REVIEW_CSV = store.STORE / "page_review.csv"
SUSPECTS_CSV = store.STORE / "suspects.csv"

MIXED = "mixed - several forms, review page by page"
CONT = "continuation - not a first page"
IGNORE = "ignore - not a form page"
OTHER = "other (type it in)"
SPECIAL = {MIXED: "mixed", CONT: "continuation", IGNORE: "ignore"}
AUTO = "auto"  # edition chosen page by page
ROTATIONS = [0, 180, 90, 270]
ROLES = ["front", "continuation", "ignore"]
ROLE_HELP = {"front": "front - first page of a record", "continuation": "continuation - later page of a record",
             "ignore": "ignore - blank, cover or not a form"}


def is_yes(v) -> bool:
    return (v or "").strip().lower() in YES


# ---------------------------------------------------------------- rendering

_lock = threading.Lock()


@st.cache_resource(show_spinner=False)
def _open_pdf(path: str):
    return fitz.open(path)


@st.cache_data(show_spinner=False, max_entries=400)
def _render(path: str, page: int, rotation: int, zoom: float, brighten: bool) -> bytes | None:
    with _lock:
        doc = _open_pdf(path)
        if not 1 <= page <= doc.page_count:
            return None
        pix = doc[page - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if rotation:
        img = img.rotate(rotation, expand=True)
    if brighten:
        img = ImageOps.autocontrast(img, cutoff=2)
        img = ImageOps.equalize(img)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return buf.getvalue()


def page_png(file: str, page: int, rotation: int = 0, zoom: float | None = None) -> bytes | None:
    path = store.pdf_path(file)
    if not path.exists():
        return None
    return _render(str(path), int(page), int(rotation or 0) % 360,
                   zoom or st.session_state.get("rv_zoom", 1.6), st.session_state.get("rv_brighten", False))


def show_page(file: str, page: int, rotation: int = 0, caption: str | None = None,
              key: str | None = None, fallback: Path | None = None) -> None:
    """One page image; a button under it opens it large."""
    png = page_png(file, page, rotation)
    cap = caption if caption is not None else f"{file}  p{page}" + (f"  rot {rotation}" if rotation else "")
    if png is None:
        if fallback and fallback.exists():
            st.image(str(fallback), caption=cap + "  (saved image)", width="stretch")
        else:
            st.warning(f"{file} p{page}: this PDF is not found on this computer - add it once under "
                       "'Choose PDFs to process' (Run pipeline screen).")
        return
    st.image(png, caption=cap, width="stretch")
    if key and st.button("Enlarge", key=f"enl_{key}", type="tertiary", icon=":material/zoom_in:"):
        enlarge(file, page, rotation, cap)


@st.dialog("Page", width="large")
def enlarge(file: str, page: int, rotation: int, caption: str) -> None:
    png = page_png(file, page, rotation, zoom=2.5)
    if png:
        st.image(png, caption=caption, width="stretch")


def view_settings() -> None:
    """Sidebar controls shared by the review screens."""
    with st.sidebar:
        st.markdown("**Page images**")
        st.slider("Sharpness", 1.0, 2.5, 1.6, 0.1, key="rv_zoom",
                  help="Render zoom. Higher is sharper but slower.")
        st.toggle("Brighten dark scans", key="rv_brighten",
                  help="Stretches the contrast. Only changes what you see, not the PDFs.")


def samples(folder: Path) -> list[dict]:
    """Pages sampled for a cluster or edition (samples.json written by cluster_fronts.py)."""
    f = folder / "samples.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    out = []  # older runs: read the full-size image names
    for p in sorted((folder / "full").glob("*.png")):
        m = re.match(r"\d+_(.+)_p(\d+)_rot(\d+)_d([\d.]+)\.png$", p.name)
        if m:
            name = next((n for n in store.pdf_sources() if Path(n).stem[:40] == m[1]), m[1] + ".pdf")
            out.append(dict(file=name, page=int(m[2]), rotation=int(m[3]), dist=float(m[4]), image=str(p)))
    return out


def show_sample(s: dict, key: str, caption: str | None = None) -> None:
    show_page(s["file"], s["page"], s.get("rotation", 0), caption=caption, key=key,
              fallback=Path(s["image"]) if s.get("image") else None)


# ---------------------------------------------------------------- csv helpers

NEW_CSV = store.FRONT_CSV.with_name("front_clusters.NEW.csv")


def new_clusters_banner() -> bool:
    """stage1.py writes front_clusters.NEW.csv instead of front_clusters.csv
    when the clusters changed so much that some answers could not be carried
    over. Offers to switch; returns True while the switch is pending."""
    if not NEW_CSV.exists() or (store.FRONT_CSV.exists()
                                and NEW_CSV.stat().st_mtime < store.FRONT_CSV.stat().st_mtime):
        return False
    old = [r for r in store.read_csv(store.FRONT_CSV) if r.get("row_type", "cluster") == "cluster"]
    new = [r for r in store.read_csv(NEW_CSV) if r.get("row_type", "cluster") == "cluster"]
    n_old = sum(is_yes(r.get("confirmed")) for r in old)
    n_new = sum(is_yes(r.get("confirmed")) for r in new)
    live = [r for r in new if int(r.get("n_members") or 0) > 0]
    st.warning(
        f"**stage1.py made new clusters** (front_clusters.NEW.csv). Your answers were carried over to "
        f"{n_new} of them; {n_old - n_new if n_old > n_new else 0} earlier answer(s) could not be matched, and "
        f"{sum(not is_yes(r.get('confirmed')) for r in live)} cluster(s) need a decision. "
        "The pictures and page lists already belong to the new clusters, so switch before reviewing.",
        icon=":material/warning:")
    if st.button("Use the new clusters", type="primary", key="use_new_clusters",
                 help="Keeps the old file as front_clusters.before_<date-time>.csv"):
        import time
        backup = store.FRONT_CSV.with_name(f"front_clusters.before_{time.strftime('%Y%m%d-%H%M%S')}.csv")
        try:
            store.FRONT_CSV.replace(backup)
            NEW_CSV.replace(store.FRONT_CSV)
        except PermissionError:
            st.error("A csv is open in another program (Excel?). Close it and press the button again.")
            return True
        st.toast(f"Switched. Old answers kept in {backup.name}", icon="✅")
        st.rerun()
    return True


def load(path: Path) -> tuple[list[dict], list[str]]:
    rows = store.read_csv(path)
    if not path.exists():
        return [], []
    with open(path, encoding="utf-8-sig") as f:
        fields = f.readline().strip().split(",")
    fields = [x.strip('"') for x in fields]
    return rows, fields


def save(path: Path, rows: list[dict], fields: list[str]) -> bool:
    try:
        store.write_csv(path, rows, fields)
        return True
    except PermissionError:
        st.error(f"Could not save {path.name} - it is open in another program (Excel?). Close it and press the button again.")
        return False


# ---------------------------------------------------------------- form types and editions

@st.cache_data(show_spinner=False)
def _label_codes(mtime: float) -> Counter:
    return Counter(base_code(r["form_code"]) for r in store.read_csv(store.LABELS_CSV)
                   if r.get("form_code") and r.get("role") == "front")


def form_types() -> list[str]:
    """Form types the system knows, most common first."""
    counts = Counter()
    if store.LABELS_CSV.exists():
        counts.update(_label_codes(store.LABELS_CSV.stat().st_mtime))
    for r in store.read_csv(store.FRONT_CSV):
        if r.get("row_type", "cluster") == "cluster":
            for x in re.split(r"[,;/|]+", r.get("suggested_code") or ""):
                if x.strip():
                    counts[base_code(x.strip())] += 0
    for c in FORM_DISPLAY.values():
        counts[c] += 0
    return [c for c, _ in counts.most_common() if c]


def editions() -> dict[str, dict]:
    """{form: {letters, counts, decision, names, samples}} from the variants:<form> rows."""
    out = {}
    for r in store.read_csv(store.FRONT_CSV):
        if r.get("row_type") != "variant":
            continue
        code = r["cluster_id"].split(":", 1)[1]
        counts = {m[1]: int(m[2]) for m in re.finditer(r"_([A-Z])\s*\((\d+)\)", r.get("suggested_code") or "")}
        letters = sorted(counts) or sorted(p.name.split("_", 1)[1] for p in (FRONT_DIR / f"variants_{code}").glob("variant_*"))
        c = (r.get("confirmed") or "").strip().lower()
        names = {}
        for part in (r.get("form_code") or "").replace(";", ",").split(","):
            if "=" in part:
                a, b = (s.strip() for s in part.split("=", 1))
                if a and b:
                    names[a.upper()] = b
        out[code] = dict(letters=letters, counts=counts, names=names,
                         decision="yes" if c in YES else "no" if c in NO else "",
                         samples={x: samples(FRONT_DIR / f"variants_{code}" / f"variant_{x}") for x in letters},
                         row=r)
    return out


def edition_label(code: str, letter: str, ed: dict) -> str:
    name = ed["names"].get(letter)
    filed = f"{code}_{name}" if name else f"{code}_{letter}"
    n = ed["counts"].get(letter)
    return f"{code}_{letter}" + (f" -> filed as {filed}" if name else "") + (f"  ({n} pages)" if n else "")


def code_picker(key: str, current: str, suggestion: str = "", extra: list[str] | None = None,
                label: str = "Form type") -> str:
    """Selectbox of known form types + extra choices + other; returns the typed value."""
    types = form_types()
    first = [base_code(suggestion)] if suggestion and base_code(suggestion) in types else []
    opts = list(dict.fromkeys(first + types)) + (extra or []) + [OTHER]
    cur = current.strip()
    if cur.lower() in SPECIAL.values():
        idx = opts.index(next(k for k, v in SPECIAL.items() if v == cur.lower()))
    elif cur and base_code(cur) in opts:
        idx = opts.index(base_code(cur))
    elif cur:
        idx = opts.index(OTHER)
    else:
        idx = 0
    choice = st.selectbox(label, opts, index=idx, key=f"{key}_sel",
                          format_func=lambda o: f"{o}  (suggested)" if first and o == first[0] else o)
    if choice == OTHER:
        typed = st.text_input("Type the form", value=cur if idx == opts.index(OTHER) else "",
                              key=f"{key}_other", placeholder="e.g. U-1, P-4, A-1 ...")
        return typed.strip()
    return SPECIAL.get(choice, choice)


# ---------------------------------------------------------------- edition dialog

@st.dialog("Which edition is this?", width="large")
def edition_dialog(code: str, target_key: str, current: list[dict], title: str) -> None:
    eds = editions()
    ed = eds[code]
    if ed["decision"] != "yes":
        st.warning(f"The editions of {code} are not confirmed yet (Variants screen). Until they are, "
                   f"a chosen edition is filed as plain {code}.")
    left, right = st.columns([1, max(1, len(ed["letters"]))], gap="large")
    with left:
        st.markdown(f"**{title}**")
        if current:
            n = len(current)
            i = st.number_input("sample", 1, n, 1, key=f"{target_key}_dlg_i") - 1 if n > 1 else 0
            show_sample(current[i], key=None, caption=f"{current[i]['file']} p{current[i]['page']}")
        else:
            st.info("No sample page for this one.")
    with right:
        st.markdown(f"**Editions of {code} found so far**")
        cols = st.columns(len(ed["letters"]))
        for col, x in zip(cols, ed["letters"]):
            with col:
                st.markdown(f"**{edition_label(code, x, ed)}**")
                sm = ed["samples"].get(x) or []
                if sm:
                    show_sample(sm[0], key=None, caption=f"{sm[0]['file']} p{sm[0]['page']}")
    opts = [AUTO] + ed["letters"] + [OTHER]
    fmt = {AUTO: f"Let the system pick per page (recommended if unsure)", OTHER: "None of these - type it in"}
    cur = st.session_state.get(target_key, AUTO)
    idx = opts.index(cur) if cur in opts else (opts.index(OTHER) if cur else 0)
    choice = st.radio("Edition", opts, index=idx, key=f"{target_key}_dlg",
                      format_func=lambda o: fmt.get(o) or f"All pages are {edition_label(code, o, ed)}")
    typed = ""
    if choice == OTHER:
        typed = st.text_input("Edition / form", value=cur if cur not in opts else "", key=f"{target_key}_dlg_t",
                              placeholder=f"e.g. {code}_D or a new form code").strip()
    if st.button("Use this edition", type="primary", key=f"{target_key}_dlg_ok"):
        st.session_state[target_key] = typed if choice == OTHER else choice
        st.rerun()


def initial_edition(cur: str) -> str:
    """Edition letter saved in a form_code ("H-3_C" -> "C"); a filed name
    such as "H-3_1" or none means the system picks per page."""
    code, _, suffix = (cur or "").strip().partition("_")
    ed = editions().get(base_code(code)) if code else None
    return suffix.upper() if ed and suffix.upper() in ed["letters"] else AUTO


def edition_value(code: str, key: str) -> str:
    """form_code to write for <code> with the edition held in session_state[key]."""
    e = st.session_state.get(key, AUTO)
    if not e or e == AUTO:
        return code
    if len(e) == 1:
        return f"{code}_{e}"
    return e


def with_edition(value: str, key: str, current: list[dict], title: str) -> str:
    """For a form with editions: shows the chosen edition and opens the
    comparison dialog when that form has just been picked. Returns the
    form_code to write (value itself for anything else)."""
    first = f"{key}_for" not in st.session_state
    last = st.session_state.get(f"{key}_for")
    st.session_state[f"{key}_for"] = value
    eds = editions()
    if not value or value.lower() in SPECIAL.values() or value != base_code(value) or value not in eds:
        return value
    if not first and last != value:  # just picked this form -> ask for the edition
        edition_dialog(value, key, current, title)
    e = st.session_state.get(key, AUTO)
    shown = "picked per page by the system" if e == AUTO else (
        edition_label(value, e, eds[value]) if len(e) == 1 else e)
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.info(f"{value} has editions - edition: **{shown}**")
    if c2.button("Compare editions", key=f"{key}_open", icon=":material/compare:"):
        edition_dialog(value, key, current, title)
    return edition_value(value, key)


# ---------------------------------------------------------------- navigation helper

def pager(key: str, n: int, labels: list[str]) -> int:
    """Prev / select / next over n items; returns the index."""
    if n == 0:
        return 0
    i = min(st.session_state.get(key, 0), n - 1)
    c1, c2, c3 = st.columns([1, 8, 1], vertical_alignment="bottom")
    if c1.button("◀ Prev", key=f"{key}_prev", disabled=i == 0):
        i -= 1
    if c3.button("Next ▶", key=f"{key}_next", disabled=i >= n - 1):
        i += 1
    st.session_state[key] = i
    sel = c2.selectbox("Go to", range(n), index=i, format_func=lambda j: labels[j], key=f"{key}_box_{i}")
    if sel != i:
        st.session_state[key] = sel
        st.rerun()
    return i


def advance(key: str, n: int) -> None:
    st.session_state[key] = min(st.session_state.get(key, 0) + 1, max(n - 1, 0))


# ================================================================= Clusters

def clusters_page() -> None:
    view_settings()
    st.header("Cluster review")
    new_clusters_banner()
    rows, fields = load(store.FRONT_CSV)
    if not rows:
        st.info("No clusters yet - run stage1.py on the Run pipeline screen first.")
        return
    clusters = [r for r in rows if r.get("row_type", "cluster") == "cluster" and int(r.get("n_members") or 0) > 0]
    done = sum(is_yes(r.get("confirmed")) for r in clusters)
    st.progress(done / max(len(clusters), 1), text=f"{done} of {len(clusters)} clusters confirmed")
    st.caption("Each cluster is a group of first pages that look alike. Check the pages, pick the form type "
               "and press Confirm. Editions (H-3_A, H-3_B...) are picked page by page by the system unless you choose one.")

    flt = st.segmented_control("Show", ["To do", "Needs a look", "All"], default="To do", key="cl_filter")
    if flt == "To do":
        items = [r for r in clusters if not is_yes(r.get("confirmed"))]
    elif flt == "Needs a look":
        items = [r for r in clusters if r.get("status") != "ready" or r.get("uncertain")]
    else:
        items = clusters
    items.sort(key=lambda r: (is_yes(r.get("confirmed")), r.get("status") == "ready", int(r["cluster_id"])))
    if not items:
        st.success("Nothing left here. Next: Variants, then run stage2.py.")
        return

    def lab(r):
        mark = "✅" if is_yes(r.get("confirmed")) else "⬜"
        sug = r.get("form_code") or r.get("suggested_code") or "?"
        return f"{mark} Cluster {r['cluster_id']} - {sug} - {r['n_members']} pages - {r.get('status')}"

    i = pager("cl_i", len(items), [lab(r) for r in items])
    c = items[i]
    cid = c["cluster_id"]
    folder = FRONT_DIR / f"cluster_{int(cid):03d}"
    sm = samples(folder)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pages", c.get("n_members"))
    m2.metric("System suggests", c.get("suggested_code") or "-")
    m3.metric("Title OCR read", c.get("ocr_codes") or "-")
    m4.metric("Status", c.get("status") or "-")
    if c.get("uncertain"):
        st.warning(f"Uncertain: {c['uncertain']}")
    with st.expander("Details"):
        st.write({k: c.get(k) for k in ("todo", "purity", "variant_share", "evidence", "n_outliers", "files", "notes")})

    if sm:
        st.markdown("**Typical pages** (closest to the cluster centre)")
        near = sm[:min(3, len(sm))]
        for col, s, j in zip(st.columns(len(near)), near, range(len(near))):
            with col:
                show_sample(s, key=f"cl{cid}_{j}", caption=f"{s['file']} p{s['page']}")
        rest = sm[len(near):]
        if rest:
            with st.expander(f"{len(rest)} more samples - the last ones are the least typical"):
                for k in range(0, len(rest), 4):
                    for col, s, j in zip(st.columns(4), rest[k:k + 4], range(k, k + 4)):
                        with col:
                            show_sample(s, key=f"cl{cid}_r{j}", caption=f"{s['file']} p{s['page']}  d{s['dist']:.2f}")
    elif (folder / "thumbnail.png").exists():
        st.image(str(folder / "thumbnail.png"), width="stretch")
    browse_members(cid)

    st.divider()
    st.markdown("### Decision")
    cur = c.get("form_code") or ""
    cur_base = cur if cur.lower() in SPECIAL.values() else (base_code(cur) if cur else "")
    ekey = f"cl_ed_{cid}"
    if ekey not in st.session_state:  # start from the saved edition
        st.session_state[ekey] = initial_edition(cur)
    value = code_picker(f"cl_{cid}", cur_base, c.get("suggested_code") or "", extra=[MIXED, CONT, IGNORE])
    value = with_edition(value, ekey, sm, f"Cluster {cid}")
    if value == "mixed":
        st.info("Mixed: after stage2.py starts, each page of this cluster is listed on the Mixed pages screen.")
    notes = st.text_input("Notes (optional)", value=c.get("notes") or "", key=f"cl_{cid}_notes")

    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Confirm", type="primary", key=f"cl_{cid}_ok", disabled=not value, icon=":material/check:"):
        c.update(form_code=value, confirmed="yes", notes=notes)
        if save(store.FRONT_CSV, rows, fields):
            st.toast(f"Cluster {cid}: {value}", icon="✅")
            if flt != "To do":
                advance("cl_i", len(items))
            st.rerun()
    if is_yes(c.get("confirmed")) and b2.button("Undo confirm", key=f"cl_{cid}_undo"):
        c.update(confirmed="")
        if save(store.FRONT_CSV, rows, fields):
            st.rerun()
    if is_yes(c.get("confirmed")):
        st.success(f"Confirmed as {c.get('form_code') or c.get('suggested_code')}")


def browse_members(cid: str) -> None:
    with st.expander("Browse every page of this cluster"):
        ms = [r for r in store.read_csv(store.FRONT_PAGES_CSV) if r.get("cluster") == cid]
        if not ms:
            st.caption("No member list (front_pages.csv).")
            return
        ms.sort(key=lambda r: float(r.get("dist") or 0))
        j = st.slider("Page (sorted from most to least typical)", 1, len(ms), 1, key=f"cl_{cid}_mem") - 1 if len(ms) > 1 else 0
        r = ms[j]
        cap = f"{r['file']} p{r['page']}  - {r.get('status')}" + (f", OCR {r['known_code']}" if r.get("known_code") else "")
        show_page(r["file"], int(r["page"]), int(r.get("rotation") or 0), caption=cap, key=f"cl_{cid}_memimg")


# ================================================================= Variants

def variants_page() -> None:
    view_settings()
    st.header("Form editions")
    st.caption("Some forms were printed in more than one layout. The system split them into editions "
               "(A, B, C...). Compare them side by side, then say whether they are really different "
               "and how to name them. Editions given the same name are filed together.")
    new_clusters_banner()
    rows, fields = load(store.FRONT_CSV)
    eds = editions()
    if not eds:
        st.info("No form with more than one edition was found.")
        return
    code = st.radio("Form", list(eds), horizontal=True, key="var_code",
                    format_func=lambda c: ("✅ " if eds[c]["decision"] else "⬜ ") + c)
    ed = eds[code]
    letters = ed["letters"]
    most = max((len(v) for v in ed["samples"].values()), default=1)
    nshow = st.slider("Sample to show", 1, most, 1, key=f"var_{code}_k",
                      help="1 is the most typical page of each edition") - 1 if most > 1 else 0
    cols = st.columns(len(letters), gap="medium")
    for col, x in zip(cols, letters):
        with col:
            st.markdown(f"#### {code}_{x}")
            st.caption(f"{ed['counts'].get(x, '?')} pages")
            sm = ed["samples"].get(x) or []
            if sm:
                s = sm[min(nshow, len(sm) - 1)]
                show_sample(s, key=f"var_{code}_{x}", caption=f"{s['file']} p{s['page']}")
    ev = ed["row"].get("evidence") or ""
    if "telltale" in ev:
        with st.expander("Words that tell the editions apart (from OCR)"):
            st.write(ev.split("telltale words - ", 1)[-1].replace("; ", "\n\n"))

    st.divider()
    st.markdown("### Decision")
    dec = st.radio("Are these different layouts?",
                   ["yes", "no"], index=0 if ed["decision"] != "no" else 1, horizontal=True, key=f"var_{code}_dec",
                   format_func=lambda v: {"yes": "Yes - file them separately", "no": "No - all one form"}[v])
    names = {}
    if dec == "yes":
        st.caption("Name each edition. Same name = same edition (e.g. A=1, B=1, C=2 files A and B together). "
                   "Leave the letters to keep A, B, C.")
        ncols = st.columns(len(letters))
        for col, x in zip(ncols, letters):
            names[x] = col.text_input(f"{code}_{x} is edition", value=ed["names"].get(x, x), key=f"var_{code}_n_{x}").strip()
        groups = defaultdict(list)
        for x in letters:
            groups[names[x] or x].append(x)
        st.write("Files: " + ";  ".join(f"**{code}_{n}** = {', '.join(code + '_' + x for x in xs)}" for n, xs in groups.items()))
    if st.button("Confirm", type="primary", key=f"var_{code}_ok", icon=":material/check:"):
        row = next(r for r in rows if r.get("row_type") == "variant" and r["cluster_id"] == f"variants:{code}")
        row["confirmed"] = dec
        row["form_code"] = ", ".join(f"{x}={names[x]}" for x in letters if names.get(x) and names[x] != x) if dec == "yes" else ""
        if save(store.FRONT_CSV, rows, fields):
            st.toast(f"{code}: saved", icon="✅")
            st.rerun()
    if ed["decision"]:
        st.success(f"Saved: {ed['decision']}" + (f"  ({ed['row'].get('form_code')})" if ed['row'].get('form_code') else ""))


# ================================================================= Mixed pages

def mixed_page() -> None:
    view_settings()
    st.header("Mixed clusters - page by page")
    rows, fields = load(PAGE_REVIEW_CSV)
    if not rows:
        st.info("No page list yet. Mark clusters as 'mixed' on the Cluster review screen, then run stage2.py - "
                "it builds this list and stops so you can review it.")
        return
    done = sum(is_yes(r.get("confirmed")) for r in rows)
    st.progress(done / len(rows), text=f"{done} of {len(rows)} pages confirmed")
    flt = st.segmented_control("Show", ["To do", "All"], default="To do", key="mx_filter")
    items = [r for r in rows if flt == "All" or not is_yes(r.get("confirmed"))]
    if not items:
        st.success("All pages confirmed. Run stage2.py again to continue.")
        return
    i = pager("mx_i", len(items), [("✅ " if is_yes(r.get("confirmed")) else "⬜ ") +
                                    f"{r['file']} p{r['page']} - cluster {r['cluster']} - guess {r.get('guess') or '?'}" for r in items])
    r = items[i]
    k = f"mx_{r['file']}_{r['page']}"
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown(f"**{r['file']}  page {r['page']}**  \ncluster {r['cluster']}, system guess "
                    f"**{r.get('guess') or '-'}** ({r.get('guess_source') or '-'})")
        cur = r.get("form_code") or r.get("guess") or ""
        value = code_picker(k, cur if cur.lower() in SPECIAL.values() else (base_code(cur) if cur else ""),
                            r.get("guess") or "", extra=[CONT, IGNORE])
        ekey = f"{k}_ed"
        if ekey not in st.session_state:
            st.session_state[ekey] = initial_edition(cur)
        rot0 = int(r.get("rotation") or 0)
        rot = st.radio("Rotation (turn the page upright)", ROTATIONS, index=ROTATIONS.index(rot0) if rot0 in ROTATIONS else 0,
                       horizontal=True, key=f"{k}_rot", format_func=lambda d: f"{d}°")
        value = with_edition(value, ekey, [dict(file=r["file"], page=int(r["page"]), rotation=rot)],
                             f"{r['file']} p{r['page']}")
        notes = st.text_input("Notes (optional)", value=r.get("notes") or "", key=f"{k}_notes")
        if st.button("Confirm", type="primary", key=f"{k}_ok", disabled=not value, icon=":material/check:"):
            r.update(form_code=value, rotation=str(rot), confirmed="yes", notes=notes)
            if save(PAGE_REVIEW_CSV, rows, fields):
                st.toast(f"p{r['page']}: {value}", icon="✅")
                if flt == "All":
                    advance("mx_i", len(items))
                st.rerun()
    with left:
        img = store.STORE / r["image"] if r.get("image") else None
        show_page(r["file"], int(r["page"]), rot, key=k, fallback=img)


# ================================================================= Suspects

KIND_HELP = {
    "spot check": "answered wrong in the spot check",
    "similar": "looks like a record the spot check found wrong",
    "signal": "the system is unsure about this record",
    "left out": "pages not filed anywhere (_unclassified)",
}


def suspects_page(run_script=None, program_dir: Path | None = None) -> None:
    view_settings()
    st.header("Suspects - records to check by hand")
    rows, fields = load(SUSPECTS_CSV)
    if run_script and program_dir and st.button("Rebuild the list (make_suspects.py)", icon=":material/refresh:"):
        run_script("make_suspects.py", program_dir / "make_suspects.py", program_dir, [])
        rows, fields = load(SUSPECTS_CSV)
    if not rows:
        st.info("No suspect list yet - it is made by stage2.py (and extended by final_report.py after the spot check).")
        return
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    items = sorted(by_item.values(), key=lambda g: (int(g[0]["priority"]), int(g[0]["item"])))
    done = [g for g in items if all(is_yes(r.get("reviewed")) for r in g)]
    st.progress(len(done) / len(items), text=f"{len(done)} of {len(items)} items checked "
                f"({sum(len(g) for g in items)} pages)")
    st.caption("When you are done (or want to see the effect), run stage2.py again - it applies every checked item.")
    kinds = Counter(g[0]["kind"] for g in items if g not in done)
    c1, c2 = st.columns([3, 1])
    kind = c1.segmented_control("Kind", ["all"] + list(KIND_HELP), default="all", key="su_kind",
                                format_func=lambda k: f"{k} ({kinds.get(k, 0) if k != 'all' else sum(kinds.values())})")
    show_done = c2.toggle("Show checked", key="su_done")
    sel = [g for g in items if (kind in (None, "all") or g[0]["kind"] == kind) and (show_done or g not in done)]
    if not sel:
        st.success("Nothing left in this list.")
        return

    def lab(g):
        r = g[0]
        mark = "✅" if g in done else "⬜"
        pages = r["item_pages"] or r["page"]
        return f"{mark} #{r['item']} {r['kind']} - {r['file']} p{pages} - {r['filed_as'] or 'not filed'}"

    i = pager("su_i", len(sel), [lab(g) for g in sel])
    g = sorted(sel[i], key=lambda r: int(r["page"]))
    head = g[0]
    st.markdown(f"**#{head['item']} - {head['kind']}** ({KIND_HELP.get(head['kind'], '')})  \n"
                f"{head['file']}, pages {head['item_pages'] or head['page']}, filed as **{head['filed_as'] or '-'}**")
    st.warning(head["reasons"] or "-")
    if head.get("suggestion"):
        st.info(f"Suggestion: {head['suggestion']}")

    k = f"su_{head['item']}"
    if len(g) > 1:
        with st.expander("Set all pages at once", expanded=len(g) > 6):
            a1, a2, a3 = st.columns([2, 2, 1], vertical_alignment="bottom")
            bulk_role = a1.selectbox("Role", ROLES, key=f"{k}_brole", format_func=ROLE_HELP.get)
            bulk_rot = a2.selectbox("Rotation", ROTATIONS, key=f"{k}_brot", format_func=lambda d: f"{d}°")
            if a3.button("Apply to all", key=f"{k}_bulk"):
                for r in g:
                    st.session_state[f"{k}_{r['page']}_role"] = bulk_role
                    st.session_state[f"{k}_{r['page']}_rot"] = bulk_rot
                st.rerun()

    per_row = 3 if len(g) <= 6 else 4
    decisions = {}
    for start in range(0, len(g), per_row):
        for col, r in zip(st.columns(per_row, gap="medium"), g[start:start + per_row]):
            with col:
                pk = f"{k}_{r['page']}"
                rk, tk = f"{pk}_role", f"{pk}_rot"
                if rk not in st.session_state:
                    st.session_state[rk] = r.get("role") if r.get("role") in ROLES else (r.get("cur_role") or "front")
                if tk not in st.session_state:
                    v = int(r.get("rotation") or r.get("cur_rotation") or 0)
                    st.session_state[tk] = v if v in ROTATIONS else 0
                show_page(r["file"], int(r["page"]), st.session_state[tk], key=pk,
                          caption=f"p{r['page']} - now {r.get('cur_role') or '?'} {r.get('cur_code') or ''}")
                role = st.selectbox("Role", ROLES, key=rk, format_func=ROLE_HELP.get)
                rot = st.selectbox("Rotation", ROTATIONS, key=tk, format_func=lambda d: f"{d}°")
                code = ""
                if role == "front":
                    cur = r.get("form_code") or r.get("cur_code") or ""
                    code = code_picker(pk, base_code(cur) if cur else "", r.get("suggestion") or head.get("filed_as") or "")
                    ekey = f"{pk}_ed"
                    if ekey not in st.session_state:
                        st.session_state[ekey] = initial_edition(cur)
                    code = with_edition(code, ekey, [dict(file=r["file"], page=int(r["page"]), rotation=rot)],
                                        f"{r['file']} p{r['page']}")
                decisions[r["page"]] = (role, code, rot)
    notes = st.text_input("Notes (optional)", value=head.get("notes") or "", key=f"{k}_notes")
    missing = [p for p, (role, code, _) in decisions.items() if role == "front" and not code]
    if missing:
        st.caption(f"Front page(s) {', '.join(missing)} have no form type - they will be filed as 'needs review'.")
    if st.button("Confirm this item", type="primary", key=f"{k}_ok", icon=":material/check:"):
        for r in g:
            role, code, rot = decisions[r["page"]]
            r.update(role=role, form_code=code, rotation=str(rot), reviewed="yes", notes=notes)
        if save(SUSPECTS_CSV, rows, fields):
            st.toast(f"#{head['item']} checked", icon="✅")
            if show_done:
                advance("su_i", len(sel))
            st.rerun()
