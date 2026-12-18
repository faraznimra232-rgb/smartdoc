"""Validation + per-field confidence (OCR confidence x rule checks)."""
from __future__ import annotations

import re
from datetime import datetime
from statistics import mean

from .medical import ICD10_RE, line_sums, npi_ok, validate_lines
from .schema import Receipt

FIELDS = ("vendor", "date", "total", "currency")  # receipt (default)
CORE_BY_TYPE = {
    "receipt": ("vendor", "date", "total", "currency"),
    "bill": ("vendor", "date", "total", "currency"),
    "cnic": (),
    "eob": ("vendor", "date", "total", "currency"),  # payer, payment date, total paid
    "superbill": ("vendor", "date", "total", "currency"),  # provider, date of service, total charges
}
EXTRA_BY_TYPE = {
    "receipt": (),
    "bill": ("customer_name", "reference_no", "billing_month", "units", "due_date"),
    "cnic": ("name", "father_name", "gender", "cnic_number", "date_of_birth", "date_of_issue", "date_of_expiry"),
    "eob": ("patient_name", "claim_number", "member_id", "check_number", "total_billed", "total_allowed",
            "total_patient_resp"),
    "superbill": ("provider_npi", "patient_name", "patient_dob", "insurance_id", "diagnosis_codes"),
}
_SUM_KEY = {"total_billed": "billed", "total_allowed": "allowed", "total_patient_resp": "patient_resp"}
_DATE_EXTRAS = {"due_date", "date_of_birth", "date_of_issue", "date_of_expiry", "patient_dob"}
_CNIC_RE = re.compile(r"^\d{5}-\d{7}-\d$")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def check_date(s: str, min_year: int = 2000, max_future_years: int = 1) -> bool:
    try:
        d = datetime.strptime(s, "%Y-%m-%d")
    except (ValueError, TypeError):
        return False
    return min_year <= d.year <= datetime.now().year + max_future_years


def items_match_total(receipt: Receipt, tol: float = 0.05) -> bool | None:
    """True/False if we can compare, None if there are no usable items."""
    priced = [i for i in receipt.items if i.price is not None]
    if not priced or not receipt.total:
        return None
    sum_unit = sum(i.price for i in priced)
    sum_qty = sum(i.price * (i.qty or 1) for i in priced)  # prices may be unit or line totals
    return any(abs(s - receipt.total) / receipt.total <= tol for s in (sum_unit, sum_qty))


def _text_conf(value: str, boxes: list[dict], fallback: float) -> float:
    v = _norm(value)
    hits = []
    for b in boxes:
        bn = _norm(b["text"])
        if len(bn) >= 3 and (bn in v or v in bn):
            hits.append(b["conf"])
    return mean(hits) if hits else fallback


def _date_conf(value: str, boxes: list[dict], fallback: float) -> float:
    year = value[:4]
    hits = [b["conf"] for b in boxes if year in b["text"]]
    return mean(hits) if hits else fallback


def _total_conf(total: float, boxes: list[dict], fallback: float) -> float:
    cands = {f"{total:.2f}", f"{total:,.2f}"}
    if float(total).is_integer():
        cands.add(str(int(total)))
    hits = [b["conf"] for b in boxes if any(c in b["text"].replace(",", "") or c in b["text"] for c in cands)]
    return mean(hits) if hits else fallback


def validate(receipt: Receipt, boxes: list[dict], threshold: float = 0.75) -> dict:
    overall = mean(b["conf"] for b in boxes) if boxes else 0.0
    fallback = overall * 0.7  # value not found among the OCR boxes -> penalise
    out: dict = {}
    dtype = getattr(receipt, "doc_type", "receipt")
    names = list(CORE_BY_TYPE.get(dtype, FIELDS)) + list(EXTRA_BY_TYPE.get(dtype, ()))

    for name in names:
        value = getattr(receipt, name) if hasattr(receipt, name) else receipt.extra.get(name)
        issues: list[str] = []
        if value is None:
            out[name] = {"value": None, "confidence": 0.0, "status": "missing", "issues": []}
            continue

        if name == "date":
            conf = _date_conf(value, boxes, fallback)
            if not check_date(value):
                issues.append("invalid_date")
        elif name == "total":
            conf = _total_conf(value, boxes, fallback)
            if value <= 0:
                issues.append("non_positive_total")
            if items_match_total(receipt) is False:
                issues.append("total_differs_from_items_sum")
            ref = line_sums(receipt).get("paid" if dtype == "eob" else "charge") if dtype in ("eob", "superbill") else None
            if ref and abs(ref - value) > 0.02:
                issues.append("total_differs_from_lines")
        elif name == "currency":
            conf = overall  # derived from a symbol/word like Rs, PKR, $ - it never appears as the exact value
        elif name in _DATE_EXTRAS:
            conf = _date_conf(str(value), boxes, fallback)
            lo, hi = (1900, 0) if name in ("date_of_birth", "patient_dob") else (2000, 1) if name != "date_of_expiry" else (2000, 30)
            if not check_date(str(value), lo, hi):
                issues.append("invalid_date")
        elif name == "cnic_number":
            conf = _text_conf(str(value), boxes, fallback)
            if not _CNIC_RE.match(str(value)):
                issues.append("bad_cnic_format")
            from .documents import cnic_gender_ok

            if cnic_gender_ok(str(value), receipt.extra.get("gender")) is False:
                issues.append("gender_digit_mismatch")
        elif name == "provider_npi":
            conf = _text_conf(str(value), boxes, fallback)
            if not npi_ok(str(value)):
                issues.append("bad_npi")
        elif name == "diagnosis_codes":
            conf = _text_conf(str(value), boxes, fallback)
            if not all(ICD10_RE.match(t) for t in re.split(r"[,\s]+", str(value)) if t):
                issues.append("bad_icd10_format")
        elif isinstance(value, (int, float)):
            conf = _total_conf(float(value), boxes, fallback)
            key = _SUM_KEY.get(name)
            if key and receipt.lines and abs(line_sums(receipt).get(key, 0) - float(value)) > 0.02:
                issues.append("differs_from_lines")
        else:
            conf = _text_conf(str(value), boxes, fallback)

        if issues:
            conf *= 0.5
        out[name] = {
            "value": value,
            "confidence": round(conf, 3),
            "status": "ok" if conf >= threshold else "needs_review",
            "issues": issues,
        }

    lines_out, line_flags = [], []
    if dtype in ("eob", "superbill"):
        per_line = validate_lines(dtype, receipt.lines)
        lines_out = [{"row": i + 1, "issues": iss} for i, iss in enumerate(per_line)]
        line_flags = [f"line {i + 1}" for i, iss in enumerate(per_line) if iss]
        if not receipt.lines:
            line_flags.append("service_lines")

    return {
        "doc_type": dtype,
        "fields": out,
        "lines": lines_out,
        "ocr_confidence": round(overall, 3),
        "needs_review": [k for k, v in out.items() if v["status"] != "ok"] + line_flags,
    }
