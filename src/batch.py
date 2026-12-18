"""Batch processing: many documents -> tidy tables -> one Excel workbook (separate sheets per kind).

Used by the Streamlit 'Batch' mode and by scripts/batch_extract.py.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

SUPPORTED = {".png", ".jpg", ".jpeg", ".pdf"}
DATE_COLS = {"Date", "Due date", "Date of birth", "Date of issue", "Date of expiry", "Patient DOB", "DOS", "Date of service"}


def run_batch(jobs: list[tuple[str, str]], pipeline, progress: Optional[Callable[[int, int, str], None]] = None,
              on_record: Optional[Callable[[dict, int, int], None]] = None) -> list[dict]:
    """jobs = [(display_name, path)]. One bad file never stops the batch.
    on_record(record, done, total) is called after every document (used for live tables / partial saves)."""
    records = []
    for i, (name, path) in enumerate(jobs):
        if progress:
            progress(i, len(jobs), name)
        sha = None
        try:
            sha = hashlib.sha1(Path(path).read_bytes()).hexdigest()
            records.append({"file": name, "sha1": sha, "result": pipeline.run(path), "error": None})
        except Exception as e:  # unreadable file, OCR engine problem ...
            records.append({"file": name, "sha1": sha, "result": None, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if on_record:
            on_record(records[-1], i + 1, len(jobs))
    if progress:
        progress(len(jobs), len(jobs), "done")
    return records


def _items_text(items: list[dict]) -> str:
    """All line items of one receipt in a single cell, one per line: 'Milk 1L | qty 3 | 290.00'."""
    out = []
    for it in items:
        price = it.get("price")
        out.append(f"{it.get('name') or '?'} | qty {it.get('qty') if it.get('qty') is not None else '-'} | "
                   f"{'-' if price is None else f'{price:,.2f}'}")
    return "\n".join(out)


_WORKER: dict = {}


def _init_worker(cfg: dict, threads: int):
    os.environ["SMARTDOC_CPU_THREADS"] = str(threads)  # split the CPU between workers
    from .pipeline import SmartDocPipeline

    _WORKER["pipe"] = SmartDocPipeline(**cfg)


def _work(args):
    i, name, path = args
    sha = None
    try:
        sha = hashlib.sha1(Path(path).read_bytes()).hexdigest()
        res = _WORKER["pipe"].run(path)
        res.image = None  # keep the result small when it travels back to the main process
        return i, {"file": name, "sha1": sha, "result": res, "error": None}
    except Exception as e:
        return i, {"file": name, "sha1": sha, "result": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def run_batch_parallel(jobs: list[tuple[str, str]], cfg: dict, workers: int = 2,
                       on_record: Optional[Callable[[dict, int, int], None]] = None) -> list[dict]:
    """Like run_batch, but several worker processes read documents at the same time.
    cfg = SmartDocPipeline keyword arguments. Results come back in the original order."""
    import concurrent.futures as cf

    threads = max(1, (os.cpu_count() or 4) // max(workers, 1))
    done: dict = {}
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg, threads)) as ex:
        futs = [ex.submit(_work, (i, n, p)) for i, (n, p) in enumerate(jobs)]
        for k, f in enumerate(cf.as_completed(futs), 1):
            i, rec = f.result()
            done[i] = rec
            if on_record:
                on_record(rec, k, len(jobs))
    return [done[i] for i in range(len(jobs))]


def _n(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x or "").lower())


def _dup_key(dtype: str, f: dict, ex: dict):
    """(identity, reason) of a document, or (None, '') when we cannot tell -> no duplicate check."""
    if dtype == "bill" and ex.get("reference_no"):
        return ("bill", _n(ex["reference_no"]), _n(ex.get("billing_month"))), "same reference no + billing month"
    if dtype == "cnic" and ex.get("cnic_number"):
        return ("cnic", _n(ex["cnic_number"])), "same CNIC number"
    if dtype == "receipt" and f.get("vendor") and f.get("date") and f.get("total") is not None:
        return ("receipt", _n(f["vendor"]), f["date"], round(float(f["total"]), 2)), "same vendor + date + total"
    if dtype == "eob" and ex.get("claim_number"):
        return ("eob", _n(ex["claim_number"]), _n(ex.get("check_number"))), "same claim no + check no"
    if dtype == "superbill" and ex.get("patient_name") and f.get("date"):
        return ("superbill", _n(ex["patient_name"]), f["date"], _n(ex.get("provider_npi"))), "same patient + date of service + NPI"
    return None, ""


# column order of the main sheet (columns that are empty for the whole batch are dropped)
DOC_COLUMNS = [
    "File", "Type", "Status", "Duplicate", "Duplicate of", "Duplicate reason", "Needs review", "OCR confidence %", "Vendor", "Date", "Due date", "Total", "Currency",
    "Customer name", "Reference no", "Billing month", "Units",
    "Patient name", "Patient DOB", "Claim number", "Member ID", "Insurance ID", "Check number", "Provider NPI",
    "Total billed", "Total allowed", "Patient responsibility", "Diagnosis codes", "CPT codes", "Service lines",
    "Name", "Father name", "Gender", "CNIC number", "Date of birth", "Date of issue", "Date of expiry",
    "Items count", "Items", "Time (s)", "Error",
]


def build_tables(records: list[dict]) -> dict[str, pd.DataFrame]:
    """Main table 'Documents': ONE ROW PER DOCUMENT with every detail in its own column.
    Optional extras: 'Items' (one row per line item) and 'Needs review' (one row per doubtful field)."""
    docs, items, review, lines_rows = [], [], [], []
    seen_sha: dict = {}
    seen_key: dict = {}
    for rec in records:
        name, res, sha = rec["file"], rec["result"], rec.get("sha1")
        dup_of = reason = None
        if sha:
            if sha in seen_sha:
                dup_of, reason = seen_sha[sha], "same file"
            else:
                seen_sha[sha] = name
        if res is None:
            row = {"File": name, "Status": "Error", "Error": rec["error"]}
            if dup_of:
                row.update({"Duplicate": "DUPLICATE", "Duplicate of": dup_of, "Duplicate reason": reason})
            docs.append(row)
            continue
        f, v = res.fields, res.validation
        dtype, ex = v.get("doc_type", f.get("doc_type", "receipt")), f.get("extra", {})
        flagged = v["needs_review"]
        key, why = _dup_key(dtype, f, ex)
        if key is not None and dup_of is None:
            if key in seen_key:
                dup_of, reason = seen_key[key], why
            else:
                seen_key[key] = name
        row = {
            "File": name, "Type": dtype, "Status": "Review" if flagged else "OK", "Needs review": ", ".join(flagged),
            "OCR confidence %": round(v["ocr_confidence"] * 100, 1), "Vendor": f.get("vendor"), "Date": f.get("date"),
            "Due date": ex.get("due_date"), "Total": f.get("total"), "Currency": f.get("currency"),
            "Customer name": ex.get("customer_name"), "Reference no": ex.get("reference_no"),
            "Billing month": ex.get("billing_month"), "Units": ex.get("units"),
            "Name": ex.get("name"), "Father name": ex.get("father_name"), "Gender": ex.get("gender"),
            "CNIC number": ex.get("cnic_number"), "Date of birth": ex.get("date_of_birth"),
            "Date of issue": ex.get("date_of_issue"), "Date of expiry": ex.get("date_of_expiry"),
            "Time (s)": res.timings["total_s"],
        }
        if dtype in ("eob", "superbill"):
            svc = f.get("lines", [])
            row.update({
                "Patient name": ex.get("patient_name"), "Patient DOB": ex.get("patient_dob"), "Claim number": ex.get("claim_number"),
                "Member ID": ex.get("member_id"), "Insurance ID": ex.get("insurance_id"), "Check number": ex.get("check_number"),
                "Provider NPI": ex.get("provider_npi"), "Total billed": ex.get("total_billed"),
                "Total allowed": ex.get("total_allowed"), "Patient responsibility": ex.get("total_patient_resp"),
                "Diagnosis codes": ex.get("diagnosis_codes"), "Service lines": len(svc),
                "CPT codes": ", ".join(dict.fromkeys(str(l.get("cpt")) for l in svc if l.get("cpt"))),
            })
            issues_by_row = {x["row"]: x["issues"] for x in v.get("lines", [])}
            for i, l in enumerate(svc, 1):  # one row per service line, document header repeated on each
                lines_rows.append({
                    "File": name, "Type": dtype, "Vendor": f.get("vendor"), "Patient name": ex.get("patient_name"),
                    "Claim number": ex.get("claim_number"), "Provider NPI": ex.get("provider_npi"), "Line": i,
                    "DOS": l.get("dos"), "CPT": l.get("cpt"), "Modifier": l.get("modifier"), "Dx pointer": l.get("dx_pointer"),
                    "Units": l.get("units"), "Charge": l.get("charge"), "Billed": l.get("billed"), "Allowed": l.get("allowed"),
                    "Paid": l.get("paid"), "Patient resp": l.get("patient_resp"), "Reason codes": l.get("reason"),
                    "Line issues": ", ".join(issues_by_row.get(i, [])),
                })
        if dup_of:
            row.update({"Duplicate": "DUPLICATE", "Duplicate of": dup_of, "Duplicate reason": reason})
        if dtype == "receipt":
            row["Items count"] = len(f.get("items", []))
            row["Items"] = _items_text(f.get("items", []))
            for it in f.get("items", []):
                q, p = it.get("qty"), it.get("price")
                items.append({"File": name, "Vendor": f.get("vendor"), "Date": f.get("date"), "Item": it.get("name"),
                              "Qty": q, "Unit price": p, "Line total": (q or 1) * p if p is not None else None})
        docs.append(row)
        for fld, info in v["fields"].items():
            if info["status"] != "ok":
                review.append({"File": name, "Type": dtype, "Field": fld, "Value": info["value"],
                               "Confidence": info["confidence"], "Issues": ", ".join(info["issues"])})
    df = pd.DataFrame(docs).reindex(columns=DOC_COLUMNS)
    keep = [c for c in df.columns if c in ("File", "Type", "Status", "Duplicate", "Duplicate of", "Duplicate reason") or df[c].notna().any() and (df[c] != "").any()]
    tables = {"Documents": df[keep]}
    if lines_rows:
        ld = pd.DataFrame(lines_rows)
        tables["Service lines"] = ld.loc[:, [c for c in ld.columns if c in ("File", "Type", "Line") or ld[c].notna().any() and (ld[c] != "").any()]]
    if items:
        tables["Items"] = pd.DataFrame(items)
    if review:
        tables["Needs review"] = pd.DataFrame(review)
    return tables


def to_excel_bytes(tables: dict[str, pd.DataFrame], sheets: Optional[tuple] = None) -> bytes:
    """Excel workbook. Default = a single 'Documents' sheet (one row per document, all details in columns).
    Medical batches also get 'Service lines' (one row per procedure line). Pass sheets=(...) to choose sheets explicitly."""
    if sheets is None:
        sheets = ("Documents", "Service lines")
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name in [n for n in sheets if n in tables]:
            df = tables[name].copy()
            for c in df.columns:
                if c in DATE_COLS:
                    df[c] = pd.to_datetime(df[c], errors="coerce")
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            head, warn, bad = (PatternFill("solid", fgColor=c) for c in ("0F766E", "FEF3C7", "FECACA"))
            for cell in ws[1]:
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), head
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            for i, col in enumerate(df.columns, start=1):
                width = max([len(str(col))] + [max((len(x) for x in str(v).split("\n")), default=0) for v in df[col].head(200)]) + 2
                ws.column_dimensions[get_column_letter(i)].width = min(max(width, 10), 52)
                for (cell,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                    if col in DATE_COLS:
                        cell.number_format = "yyyy-mm-dd"
                    if col == "Items":
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            dup_col = next((i for i, c in enumerate(df.columns, 1) if c == "Duplicate"), None)
            status_col = next((i for i, c in enumerate(df.columns, 1) if c == "Status"), None)
            if status_col:  # amber = needs a human look, red = failed
                for row in ws.iter_rows(min_row=2):
                    fill = {"Review": warn, "Error": bad}.get(row[status_col - 1].value)
                    if dup_col and row[dup_col - 1].value == "DUPLICATE":
                        fill = PatternFill("solid", fgColor="FED7AA")  # orange = repeated document
                    if fill:
                        for cell in row:
                            cell.fill = fill
    return buf.getvalue()


def list_documents(folder: str) -> list[tuple[str, str]]:
    return [(p.name, str(p)) for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in SUPPORTED]
