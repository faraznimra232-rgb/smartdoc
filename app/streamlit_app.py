"""SmartDoc UI: single-document review and batch -> Excel.

Run:  streamlit run app/streamlit_app.py            (open  http://localhost:8501/?mode=batch  to start in batch mode)
"""
import html
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.batch import build_tables, run_batch, to_excel_bytes  # noqa: E402
from src.pipeline import SmartDocPipeline  # noqa: E402

st.set_page_config(page_title="SmartDoc", page_icon="🧾", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px;}
#MainMenu, footer {visibility: hidden;}
.hero {
  background: linear-gradient(120deg, #0F766E 0%, #1D4ED8 100%); color: #fff; border-radius: 16px;
  padding: 18px 26px; margin-bottom: 14px; box-shadow: 0 6px 18px rgba(15, 118, 110, .22);
}
.hero h1 {margin: 0; font-size: 1.7rem; color: #fff; letter-spacing: -0.4px;}
.hero p {margin: 4px 0 10px 0; opacity: .92; font-size: .98rem;}
.chip {
  display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  border-radius: 999px; padding: 2px 11px; margin: 0 5px 4px 0; font-size: .78rem; color: #fff;
}
.frow {display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;}
.fname {font-weight: 650; font-size: .95rem; color: #0F172A;}
.badge {border-radius: 999px; padding: 2px 10px; font-size: .75rem; font-weight: 650;}
.badge-ok {background: #DCFCE7; color: #166534;}
.badge-needs_review {background: #FEF3C7; color: #92400E;}
.badge-missing {background: #E2E8F0; color: #475569;}
.bar {height: 6px; border-radius: 6px; background: #E2E8F0; overflow: hidden; margin-bottom: 8px;}
.bar > span {display: block; height: 100%; border-radius: 6px;}
.legend {font-size: .82rem; color: #475569; margin-top: 6px;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 4px 0 10px;}
.empty {
  border: 2px dashed #CBD5E1; border-radius: 16px; padding: 28px; text-align: center;
  color: #475569; background: #FFFFFF; margin-top: 8px;
}
.empty h3 {margin: 0 0 6px 0; color: #0F172A;}
.steps {display: flex; gap: 12px; margin: 10px 0 4px 0; flex-wrap: wrap;}
.step {flex: 1 1 200px; background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 12px 14px; font-size: .9rem; color: #334155;}
.step b {display: block; color: #0F172A; margin-bottom: 2px;}
.pwrap {margin: 10px 0 6px 0;}
.pbar {height: 14px; background: #E2E8F0; border-radius: 999px; overflow: hidden;}
.pbar > span {display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0F766E, #1D4ED8); transition: width .3s;}
.ptext {margin-top: 6px; font-size: .9rem; color: #334155;}
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 10px 14px;}
/* long upload lists scroll instead of stretching the page */
section[data-testid="stFileUploaderDropzone"] + div, div[data-testid="stFileUploaderFileList"] {max-height: 190px; overflow-y: auto;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    """
<div class="hero">
  <h1>🧾 SmartDoc</h1>
  <p>Turn receipts, utility bills and ID specimens into clean, reviewed data. One document or hundreds.</p>
  <span class="chip">OpenCV</span><span class="chip">PaddleOCR / Tesseract</span><span class="chip">Regex + LLM</span>
  <span class="chip">Confidence checks</span><span class="chip">Duplicate detection</span><span class="chip">Excel export</span>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner=False)
def get_pipeline(engine: str, pre: bool, extractor: str, doc_type: str, threshold: float, width: int = 1100) -> SmartDocPipeline:
    return SmartDocPipeline(
        engine=engine, use_preprocess=pre, extractor=extractor, doc_type=doc_type, conf_threshold=threshold,
        target_width=width,
    )


def conf_color(c: float) -> str:
    return "#16A34A" if c >= 0.85 else "#F59E0B" if c >= 0.6 else "#DC2626"


def badge(status: str) -> str:
    text = {"ok": "OK", "needs_review": "Needs review", "missing": "Missing"}.get(status, status)
    return f'<span class="badge badge-{status}">{text}</span>'


def conf_bar(conf: float) -> str:
    pct = max(0, min(100, int(round(conf * 100))))
    return f'<div class="bar"><span style="width:{pct}%; background:{conf_color(conf)}"></span></div>'


def draw_boxes(img, boxes):
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b["bbox"])
        c = b["conf"]
        color = (74, 163, 22) if c >= 0.85 else (11, 158, 245) if c >= 0.6 else (38, 38, 220)  # BGR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def fmt_dur(seconds: float) -> str:
    seconds = int(max(0, round(seconds)))
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def progress_html(done: int, total: int, label: str) -> str:
    pct = int(100 * done / total) if total else 100
    return f'<div class="pwrap"><div class="pbar"><span style="width:{pct}%"></span></div><div class="ptext">{label}</div></div>'


def brief_row(rec: dict) -> dict:
    """One compact line for the live table while a batch runs."""
    res = rec["result"]
    if res is None:
        return {"File": rec["file"], "Type": "-", "Main detail": (rec["error"] or "")[:60], "Total": None, "Status": "❌ Error"}
    f = res.fields
    ex = f.get("extra", {})
    main = f.get("vendor") or ex.get("name") or ex.get("customer_name")
    return {"File": rec["file"], "Type": res.validation.get("doc_type", "receipt"), "Main detail": main,
            "Total": f.get("total"), "Status": "⚠️ Review" if res.validation["needs_review"] else "✅ OK"}


SAMPLES = sorted(
    p for p in (ROOT / "data" / "raw").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    speed = st.selectbox(
        "Speed vs accuracy", ["Balanced", "Fast", "Accurate"],
        help="Fast: smaller images, roughly twice as quick, fine for clear photos. "
             "Accurate: best for small or blurry text, slower.",
    )
    width = {"Fast": 800, "Balanced": 1100, "Accurate": 1600}[speed]
    with st.expander("Advanced"):
        engine = st.selectbox("OCR engine", ["paddle", "tesseract", "easyocr"],
                              help="paddle = most accurate. tesseract = much faster, needs its own install.")
        pre = st.toggle("OpenCV preprocessing", value=True, help="Resize, denoise, contrast and straighten before OCR.")
        extractor = st.selectbox("Extractor", ["regex", "hybrid", "llm"],
                                 help="regex needs no LLM. hybrid/llm need Ollama or an API key (see README).")
        doc_type = st.selectbox("Document type", ["auto", "receipt", "bill", "cnic", "eob", "superbill"], help="auto = detect from the text")
        threshold = st.slider("Review threshold", 0.50, 0.95, 0.75, 0.05,
                              help="Fields below this confidence are marked 'needs review'.")
    st.divider()
    st.markdown("**Good to know**")
    st.caption("• The first document is slower while the OCR models load.\n"
               "• Batch: press **Stop** (top right) any time. Finished documents are kept.\n"
               "• CNIC support is for **fake specimens** only. Never upload real personal documents.")


# ================================================================== single document
def render_single():
    st.markdown("#### 1 · Choose a document")
    mode = st.radio("Input", ["Upload a file", "Try a sample"], horizontal=True, label_visibility="collapsed", key="single_src")
    path, shown_name, tmp_path = None, None, None
    c1, c2 = st.columns([3, 2])
    with c1:
        if mode == "Upload a file":
            up = st.file_uploader("Receipt / bill / ID specimen", type=["png", "jpg", "jpeg", "pdf"], key="single_file")
            if up is not None:
                shown_name = up.name
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
                    tmp.write(up.getbuffer())
                path = tmp_path = tmp.name
        else:
            if SAMPLES:
                choice = st.selectbox("Sample", [p.name for p in SAMPLES])
                path = str(next(p for p in SAMPLES if p.name == choice))
                shown_name = choice
            else:
                st.info("No samples found. Run: python scripts/make_synthetic.py")
    with c2:
        if path and not path.lower().endswith(".pdf"):
            st.image(path, caption=shown_name, width=260)

    run = st.button("✨ Extract data", type="primary", disabled=path is None, key="single_run")

    if run and path:
        try:
            with st.spinner("Reading the document... (the first run loads the OCR models)"):
                result = get_pipeline(engine, pre, extractor, doc_type, threshold, width).run(path)
            st.session_state["result"] = result
            st.session_state["name"] = shown_name
            st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
        except Exception as e:  # missing engine, unreadable file ...
            st.error(f"Could not process this document: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    res = st.session_state.get("result")
    if res is None:
        st.markdown(
            '<div class="empty"><h3>No document yet</h3>Pick a file or a sample above and press '
            "<b>Extract data</b>. Results appear here.</div>",
            unsafe_allow_html=True,
        )
        return

    fields, validation = res.fields, res.validation
    val = validation["fields"]
    dtype = validation.get("doc_type", "receipt")
    run_id = st.session_state.get("run_id", 0)
    n_review = len(validation["needs_review"])

    st.markdown(f"#### 2 · Review: `{st.session_state.get('name', '')}`")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Document type", dtype.upper())
    k2.metric("OCR confidence", f"{validation['ocr_confidence'] * 100:.0f}%")
    k3.metric("Fields to review", n_review, delta="all good" if n_review == 0 else None, delta_color="off")
    k4.metric("Processing time", f"{res.timings['total_s']:.1f} s")

    if res.error:
        st.warning(f"LLM unavailable, regex was used instead: {res.error[:160]}")

    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown("**Document with OCR boxes**")
        show_boxes = st.toggle("Show boxes", value=True)
        img = draw_boxes(res.image, res.boxes) if show_boxes else cv2.cvtColor(res.image, cv2.COLOR_BGR2RGB)
        st.image(img, width="stretch")
        st.markdown(
            '<div class="legend">Box confidence:'
            '<span class="dot" style="background:#16A34A"></span>≥ 0.85'
            '<span class="dot" style="background:#F59E0B"></span>≥ 0.60'
            '<span class="dot" style="background:#DC2626"></span>below</div>',
            unsafe_allow_html=True,
        )

    edited: dict = {"doc_type": dtype}
    extra: dict = {}
    with right:
        st.markdown("**Extracted fields** (edit anything that looks wrong)")
        for name, info in val.items():
            with st.container(border=True):
                st.markdown(
                    f'<div class="frow"><span class="fname">{pretty(name)}</span>{badge(info["status"])}</div>'
                    + conf_bar(info["confidence"]),
                    unsafe_allow_html=True,
                )
                raw = st.text_input(
                    pretty(name), "" if info["value"] is None else str(info["value"]),
                    key=f"{run_id}-{name}", label_visibility="collapsed",
                )
                if info["issues"]:
                    st.caption("⚠️ " + ", ".join(i.replace("_", " ") for i in info["issues"]))
            value = raw.strip() or None
            if value is not None and isinstance(info["value"], (int, float)):
                try:
                    value = float(value.replace(",", ""))
                except ValueError:
                    st.error(f"{pretty(name)} must be a number")
            (edited if name in ("vendor", "date", "total", "currency") else extra)[name] = value
        if extra:
            edited["extra"] = extra

        items_df = None
        if dtype == "receipt":
            st.markdown("**Line items**")
            df = pd.DataFrame(fields.get("items", []), columns=["name", "qty", "price"])
            items_df = st.data_editor(
                df, num_rows="dynamic", width="stretch", key=f"{run_id}-items",
                column_config={
                    "name": st.column_config.TextColumn("Item"),
                    "qty": st.column_config.NumberColumn("Qty", min_value=0, step=1),
                    "price": st.column_config.NumberColumn("Unit price", min_value=0, format="%.2f"),
                },
            )
            edited["items"] = json.loads(items_df.to_json(orient="records"))
            priced = items_df.dropna(subset=["price"])
            if len(priced) and isinstance(edited.get("total"), (int, float)):
                line_sum = float((priced["price"] * priced["qty"].fillna(1)).sum())
                ok = abs(line_sum - edited["total"]) <= 0.05 * max(edited["total"], 1)
                st.caption(f"{'✅' if ok else '⚠️'} Items sum to {line_sum:,.2f} · total is {edited['total']:,.2f}")

    if dtype in ("eob", "superbill"):
        st.markdown("**Service lines** (one row per procedure)")
        line_issues = {x["row"]: ", ".join(x["issues"]) for x in validation.get("lines", [])}
        ldf = pd.DataFrame(fields.get("lines", []))
        if len(ldf):
            ldf.insert(0, "issues", [line_issues.get(i, "") for i in range(1, len(ldf) + 1)])
        lines_df = st.data_editor(ldf, num_rows="dynamic", width="stretch", key=f"{run_id}-lines")
        edited["lines"] = json.loads(lines_df.to_json(orient="records"))
        st.caption("Synthetic / de-identified documents only: SmartDoc is not HIPAA-certified.")

    t_json, t_text, t_time = st.tabs(["📦 Final JSON", "📝 OCR text", "⏱ Timings"])
    with t_json:
        st.json(edited)
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("⬇️ Download JSON", json.dumps(edited, indent=2), file_name="extracted.json",
                           mime="application/json", width="stretch")
        if items_df is not None and len(items_df):
            d2.download_button("⬇️ Items CSV", items_df.to_csv(index=False), file_name="items.csv",
                               mime="text/csv", width="stretch")
    with t_text:
        st.code(res.text or "(no text found)", language=None)
    with t_time:
        t = res.timings
        st.dataframe(
            pd.DataFrame({"stage": ["Preprocess", "OCR", "Extract", "Total"],
                          "seconds": [t["preprocess_s"], t["ocr_s"], t["extract_s"], t["total_s"]]}),
            hide_index=True, width="stretch",
        )


# ================================================================== batch -> Excel
def render_batch():
    st.markdown("#### 1 · Add your documents")
    files = st.file_uploader(
        "Drop all your receipts here, or click Browse and press Ctrl+A to select them all (PNG, JPG, PDF)",
        type=["png", "jpg", "jpeg", "pdf"], accept_multiple_files=True, key="batch_files",
    ) or []
    use_samples = st.checkbox(f"Use the {len(SAMPLES)} built-in sample documents (demo)", key="batch_samples") if SAMPLES else False
    n = len(SAMPLES) if use_samples else len(files)

    if files and not use_samples:
        mb = sum(getattr(f, "size", 0) for f in files) / 1e6
        st.caption(f"✅ {n} file(s) ready · {mb:.1f} MB")
        with st.expander("Preview the files"):
            imgs = [f for f in files if not f.name.lower().endswith(".pdf")][:24]
            cols = st.columns(6)
            for i, f in enumerate(imgs):
                cols[i % 6].image(bytes(f.getbuffer()), width=110, caption=f.name[:16])
            if len(files) > len(imgs):
                st.caption(f"Showing {len(imgs)} of {len(files)} files.")
    elif use_samples:
        st.caption(f"✅ {n} sample documents selected")

    run = st.button(f"✨ Process {n} document{'s' if n != 1 else ''}", type="primary", disabled=n == 0, key="batch_run")
    if n:
        st.caption("The time depends on your computer. An estimate appears after the first document. "
                   "Tip: set **Speed = Fast** in the sidebar for big batches.")

    if run and n:
        pipe = get_pipeline(engine, pre, extractor, doc_type, threshold, width)
        ui_prog, ui_live = st.empty(), st.empty()
        tmp_paths, jobs, rows = [], [], []
        t0 = time.perf_counter()
        st.session_state["batch_partial"] = []
        st.session_state.pop("batch_tables", None)
        st.session_state.pop("batch_meta", None)

        def eta_text(done: int, total: int) -> str:
            if done == 0:
                return "the first document is slower while the OCR models load"
            el = time.perf_counter() - t0
            return f"{fmt_dur(el)} elapsed · about {fmt_dur(el / done * (total - done))} left"

        def on_start(i, total, name):
            if i < total:
                ui_prog.markdown(progress_html(i, total, f"Reading <b>{html.escape(name)}</b> ({i + 1} of {total}) · {eta_text(i, total)}"),
                                 unsafe_allow_html=True)

        def on_record(rec, done, total):
            st.session_state["batch_partial"].append(rec)  # survives the Stop button
            rows.append(brief_row(rec))
            ui_prog.markdown(progress_html(done, total, f"{done} of {total} done · {eta_text(done, total)}"), unsafe_allow_html=True)
            ui_live.dataframe(pd.DataFrame(rows).tail(8), hide_index=True, width="stretch")

        try:
            if use_samples:
                jobs = [(p.name, str(p)) for p in SAMPLES]
            else:
                for up in files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
                        tmp.write(up.getbuffer())
                    tmp_paths.append(tmp.name)
                    jobs.append((up.name, tmp.name))
            on_start(0, len(jobs), jobs[0][0])
            records = run_batch(jobs, pipe, progress=on_start, on_record=on_record)
        finally:
            for t in tmp_paths:
                if os.path.exists(t):
                    os.remove(t)
        secs = time.perf_counter() - t0
        st.session_state["batch_tables"] = build_tables(records)
        st.session_state["batch_meta"] = {"n": len(records), "secs": secs}
        st.session_state["batch_id"] = st.session_state.get("batch_id", 0) + 1
        st.session_state.pop("batch_partial", None)
        ui_prog.empty()
        ui_live.empty()
        st.toast(f"Done: {len(records)} documents in {fmt_dur(secs)}", icon="✅")

    tables, partial = st.session_state.get("batch_tables"), False
    if tables is None and st.session_state.get("batch_partial"):
        tables, partial = build_tables(st.session_state["batch_partial"]), True
    if not tables:
        st.markdown(
            '<div class="empty"><h3>No results yet</h3>Add your files above and press <b>Process</b>.'
            '<div class="steps"><div class="step"><b>1 · Upload</b>Select all receipts at once.</div>'
            '<div class="step"><b>2 · Wait</b>Live progress and a running table.</div>'
            '<div class="step"><b>3 · Download</b>One Excel sheet, one row per document, duplicates flagged.</div></div></div>',
            unsafe_allow_html=True,
        )
        return

    df = tables["Documents"].copy()
    n_dup = int((df["Duplicate"] == "DUPLICATE").sum()) if "Duplicate" in df else 0
    n_rev, n_err = int((df["Status"] == "Review").sum()), int((df["Status"] == "Error").sum())

    st.markdown("#### 2 · Results")
    meta = st.session_state.get("batch_meta")
    if partial:
        st.warning(f"The run was stopped early. Showing the {len(df)} documents that were finished. You can still download them.")
    elif meta:
        st.success(f"Processed {meta['n']} documents in {fmt_dur(meta['secs'])} (about {meta['secs'] / max(meta['n'], 1):.0f} s each).")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Documents", len(df))
    k2.metric("OK", int((df["Status"] == "OK").sum()))
    k3.metric("Need review", n_rev)
    k4.metric("Duplicates", n_dup)
    k5.metric("Failed", n_err)

    attention = df[(df["Status"] != "OK") | (df.get("Duplicate") == "DUPLICATE")] if "Duplicate" in df else df[df["Status"] != "OK"]
    if len(attention):
        with st.expander(f"⚠️ {len(attention)} document(s) need your attention", expanded=bool(n_dup or n_err)):
            cols = [c for c in ("File", "Status", "Needs review", "Duplicate of", "Duplicate reason", "Error") if c in attention]
            st.dataframe(attention[cols], hide_index=True, width="stretch")

    dl = st.container()  # download buttons appear above the table but use the edited table
    st.markdown("**All documents** (you can fix any cell before downloading)")
    flags = []
    for r in df.to_dict("records"):
        flags.append("🔴" if r.get("Status") == "Error" else "🟠" if r.get("Duplicate") == "DUPLICATE"
                     else "🟡" if r.get("Status") == "Review" else "🟢")
    disp = df.copy()
    disp.insert(0, "●", flags)
    edited = st.data_editor(disp, hide_index=True, width="stretch", num_rows="fixed", disabled=["●"],
                            key=f"batch-{st.session_state.get('batch_id', 0)}-{len(df)}")
    st.caption("🟢 OK · 🟡 needs a look · 🟠 duplicate · 🔴 failed")

    with dl:
        extras = st.checkbox("Also add an Items sheet (one row per line item) and a Needs-review sheet", key="batch_extras")
        out = {**tables, "Documents": edited.drop(columns=["●"], errors="ignore")}
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        try:
            xlsx = to_excel_bytes(out, sheets=tuple(out) if extras else None)
        except ImportError:
            xlsx = None
            st.error("Excel export needs openpyxl. In PowerShell run: pip install openpyxl")
        b1, b2, b3 = st.columns([1.4, 1, 1])
        if xlsx is not None:
            b1.download_button("⬇️ Download Excel", xlsx, file_name=f"smartdoc_results_{stamp}.xlsx", type="primary",
                               width="stretch", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        b2.download_button("⬇️ Download CSV", out["Documents"].to_csv(index=False), file_name=f"smartdoc_results_{stamp}.csv",
                           mime="text/csv", width="stretch")
        if b3.button("🗑 Clear results", width="stretch", key="batch_clear"):
            for k in ("batch_tables", "batch_partial", "batch_meta"):
                st.session_state.pop(k, None)
            st.rerun()


# ------------------------------------------------------------------ mode switch
MODES = ["📄 Single document", "🗂️ Batch → Excel"]
start = MODES[1] if st.query_params.get("mode") == "batch" else MODES[0]
seg = getattr(st, "segmented_control", None)
if seg is not None:
    mode = seg("Mode", MODES, default=start, label_visibility="collapsed") or start
else:
    mode = st.radio("Mode", MODES, index=MODES.index(start), horizontal=True, label_visibility="collapsed")

if mode == MODES[1]:
    render_batch()
else:
    render_single()
