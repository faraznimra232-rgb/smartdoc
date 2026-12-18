"""Rule-based document type detection from OCR text: 'cnic' | 'eob' | 'superbill' | 'bill' | 'receipt'."""
from __future__ import annotations

import re

CNIC_NUM = re.compile(r"\b\d{5}-\d{7}-\d\b")

_CNIC_KW = re.compile(r"identity\s*card|national\s*identity|identity\s*number|father'?s?\s*name|country\s*of\s*stay", re.I)
_BILL_KW = re.compile(
    r"electricity|gas\s*bill|water\s*bill|utility|consumer\s*(?:name|no)|reference\s*(?:no|number)|"
    r"units\s*consumed|billing\s*month|due\s*date|amount\s*payable|meter", re.I)


_EOB_KW = re.compile(
    r"explanation\s*of\s*benefits|\bEOB\b|claim\s*(?:no|number|#)|allowed|patient\s*resp|payer|check\s*/?\s*eft|"
    r"remark|member\s*id|payment\s*date", re.I)
_SUPERBILL_KW = re.compile(
    r"super\s*bill|encounter\s*form|\bNPI\b|ICD-?10|diagnos|modifier|provider|date\s*of\s*service|total\s*charges?|"
    r"insurance\s*id", re.I)


def detect_doc_type(text: str) -> str:
    cnic_score = 2 * len(_CNIC_KW.findall(text)) + (2 if CNIC_NUM.search(text) else 0)
    bill_score = len(_BILL_KW.findall(text))
    eob_score = len(_EOB_KW.findall(text)) + (3 if re.search(r"explanation\s*of\s*benefits", text, re.I) else 0)
    sb_score = len(_SUPERBILL_KW.findall(text)) + (3 if re.search(r"super\s*bill|encounter\s*form", text, re.I) else 0)
    if cnic_score >= 3:
        return "cnic"
    if max(eob_score, sb_score) >= 4:
        return "eob" if eob_score > sb_score else "superbill"
    if bill_score >= 3:
        return "bill"
    return "receipt"
