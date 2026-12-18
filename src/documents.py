"""Regex extractors for non-receipt documents: utility bills and CNIC (synthetic specimens only!)."""
from __future__ import annotations

import re
from typing import Optional

from .doctype import CNIC_NUM
from .schema import Receipt, to_number

_DATE_ANY = r"(\d{1,2}[-/. ](?:\d{1,2}|[A-Za-z]{3,9})[-/. ]\d{2,4}|\d{4}-\d{2}-\d{2})"


def _after(label: str, text: str, pattern: str = r"[^\n]+") -> Optional[str]:
    """Value following 'Label:' on the same line."""
    m = re.search(rf"(?:{label})\s*(?:\([^)\n]*\))?\s*[:\-]?\s*({pattern})", text, re.I | re.M)
    return m.group(1).strip() if m else None


def _date_after(label: str, text: str) -> Optional[str]:
    from .extract import normalize_date

    raw = _after(label, text, _DATE_ANY)
    return normalize_date(raw) if raw else None


# ------------------------------------------------------------------ utility bill
def extract_bill(text: str) -> Receipt:
    from .extract import find_currency, find_date, find_vendor

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    amount = _after(r"(?:amount\s*payable|payable\s*amount|total\s*due|amount\s*due)", text, r"[\d,]+(?:\.\d+)?")
    units = _after(r"units\s*consumed", text, r"[\d,]+(?:\.\d+)?")
    return Receipt(
        doc_type="bill",
        vendor=find_vendor(text),
        date=_date_after(r"(?:issue|bill)\s*date", text) or find_date(text),
        total=to_number(amount),
        currency=find_currency(text) or ("PKR" if re.search(r"\bRs\b", text) else None),
        extra={
            "customer_name": _after(r"consumer\s*name|customer\s*name", text),
            "reference_no": _after(r"reference\s*(?:no|number)\.?", text, r"[\d\- ]{8,}"),
            "billing_month": _after(r"billing\s*month", text),
            "units": to_number(units),
            "due_date": _date_after(r"due\s*date", text),
        },
    )


# ------------------------------------------------------------------------ CNIC
def cnic_gender_ok(number: str, gender: Optional[str]) -> Optional[bool]:
    """Pakistani CNIC rule: last digit odd = male, even = female. None if we cannot tell."""
    if not number or not gender:
        return None
    last = int(number[-1])
    g = gender.strip().upper()[:1]
    if g not in ("M", "F"):
        return None
    return (last % 2 == 1) == (g == "M")


def extract_cnic_doc(text: str) -> Receipt:
    m = CNIC_NUM.search(text)
    gender = _after(r"gender", text, r"[MFmf]\b")
    return Receipt(
        doc_type="cnic",
        date=None,
        extra={
            "name": _after(r"^\s*name", text),
            "father_name": _after(r"father'?s?\s*name", text),
            "gender": gender.upper() if gender else None,
            "cnic_number": m.group() if m else None,
            "date_of_birth": _date_after(r"date\s*of\s*birth", text),
            "date_of_issue": _date_after(r"date\s*of\s*issue", text),
            "date_of_expiry": _date_after(r"date\s*of\s*expiry", text),
        },
    )
