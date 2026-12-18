"""Medical billing documents (US style): EOB (Explanation of Benefits) and Superbill.

Rule-based extraction + validation helpers (CPT, ICD-10, NPI check digit, amount arithmetic).
Designed for the standard table layouts of the synthetic samples. Real payers use many different layouts, so
real-world use needs per-payer templates or an LLM extractor. Use SYNTHETIC / de-identified documents only.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from .schema import Receipt, to_number

AMT = r"\d[\d,]*\.\d{2}"
AMT_S = r"\$?\d[\d,]*\.\d{2}"
DATE = r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}"

CPT_RE = re.compile(r"^(?:\d{5}|[A-V]\d{4})$")  # CPT (5 digits) or HCPCS Level II (letter + 4 digits)
ICD10_RE = re.compile(r"^[A-TV-Z]\d[0-9A-Z](?:\.[0-9A-Z]{1,4})?$")


def us_date(raw: Optional[str]) -> Optional[str]:
    """US documents are month-first: 03/14/2025 -> 2025-03-14."""
    if not raw:
        return None
    raw = raw.strip()
    for fmt in ("%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%m-%d-%y", "%Y-%m-%d", "%b %d, %Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _kv(label: str, text: str, pattern: str = r"[^\n]+") -> Optional[str]:
    """Value after 'Label:' (the colon or dash is required) on the same line."""
    m = re.search(rf"(?:{label})\s*(?:\([^)\n]*\))?\s*[:\-]\s*({pattern})", text, re.I | re.M)
    return m.group(1).strip() if m else None


def _luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def npi_ok(npi: Optional[str]) -> bool:
    """NPI = 10 digits whose check digit passes Luhn with the 80840 prefix (the official rule)."""
    return bool(npi) and bool(re.fullmatch(r"\d{10}", npi)) and _luhn_ok("80840" + npi)


# ------------------------------------------------------------------ OCR repair helpers
_D = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "@": "0"})
_AMT_FULL = re.compile(r"^\d[\d,]*\.\d{2}$")


def fix_id(s: Optional[str]) -> Optional[str]:
    """MBRO37964366 -> MBR037964366: letters that must be digits (O, I, l ...) after a short letter prefix."""
    if not s:
        return s
    m = re.fullmatch(r"([A-Za-z]{0,4}?)([0-9OoIl|@]+)", s)
    return m[1] + m[2].translate(_D) if m else s


def fix_digits(s: Optional[str]) -> Optional[str]:
    return s.translate(_D) if s and re.fullmatch(r"[0-9OoIl|@]{8,12}", s) else s


def fix_icd(tok: str) -> str:
    """The 2nd character of an ICD-10 code is always a digit: RO5.9 -> R05.9."""
    if len(tok) >= 3 and tok[1] in "OoIl|@":
        tok = tok[0].upper() + tok[1].translate(_D) + tok[2:]
    return tok


def _amount(tok: str) -> Optional[float]:
    t = tok.lstrip("$").translate(_D)
    return to_number(t) if _AMT_FULL.match(t) else None


def _derive(vals: dict, total_key: str, parts: tuple) -> list:
    """If exactly one of the three amounts is unreadable, rebuild it from allowed = paid + patient_resp."""
    unknown = [k for k in (total_key, *parts) if vals.get(k) is None]
    if len(unknown) != 1:
        return []
    k = unknown[0]
    if k == total_key:
        vals[k] = round(sum(vals[p] for p in parts), 2)
    else:
        other = [p for p in parts if p != k][0]
        v = round(vals[total_key] - vals[other], 2)
        if v < 0:
            return []
        vals[k] = v
    return [k]


# ============================================================================ EOB
_EOB_CAND = re.compile(r"^\s*(?P<dos>\S{8,10})\s+(?P<cpt>[A-V]?\d{4,5})\s+(?P<rest>\S.*)$")
_DATEISH = re.compile(r"[\d@Oo]{1,2}[/-][\d@Oo]{1,2}[/-]\d{2,4}")
_REASON_TOK = re.compile(r"^[A-Z]{2}-?\d{1,3},?$")


def _parse_eob_line(ln: str) -> Optional[dict]:
    m = _EOB_CAND.match(ln)
    if not m or not _DATEISH.search(m["dos"]):
        return None
    toks = m["rest"].split()
    reason = []
    while toks and _REASON_TOK.match(toks[-1]):
        reason.insert(0, toks.pop())
    if len(toks) < 3:
        return None
    vals = dict(zip(("billed", "allowed", "paid", "patient_resp"), [_amount(t) for t in toks[:4]] + [None] * (4 - len(toks[:4]))))
    repaired = _derive(vals, "allowed", ("paid", "patient_resp"))
    return {"dos": us_date(m["dos"].translate(_D)), "cpt": m["cpt"], **vals,
            "reason": " ".join(reason) or None, **({"repaired": repaired} if repaired else {})}


def extract_eob(text: str) -> Receipt:
    lines = [l for l in (_parse_eob_line(ln) for ln in text.splitlines()) if l]
    # a date that OCR damaged (@5/15/2026) can be taken from the other lines of the same claim
    good = next((l["dos"] for l in lines if l["dos"]), None)
    for l in lines:
        if l["dos"] is None and good:
            l["dos"] = good
    tot = {}
    tm = re.search(r"totals?\s*[:\-]?\s*(?P<rest>.+)", text, re.I)
    if tm:
        ts = tm["rest"].split()[:4]
        tot = dict(zip(("billed", "allowed", "paid", "patient_resp"), [_amount(t) for t in ts] + [None] * (4 - len(ts))))
        _derive(tot, "allowed", ("paid", "patient_resp"))
    total_paid = tot.get("paid")
    if total_paid is None and lines and all(l["paid"] is not None for l in lines):
        total_paid = round(sum(l["paid"] for l in lines), 2)
    return Receipt(
        doc_type="eob",
        vendor=_kv(r"payer(?:\s*name)?", text),
        date=us_date(_kv(r"payment\s*date", text, DATE)),
        total=total_paid,
        currency="USD" if "$" in text or lines else None,
        extra={
            "patient_name": _kv(r"patient(?:\s*name)?", text),
            "claim_number": _kv(r"claim\s*(?:no\.?|number|#)", text, r"[A-Z0-9\-]{5,}"),
            "member_id": fix_id(_kv(r"member\s*id", text, r"[A-Z0-9\-]{6,}")),
            "check_number": fix_id(_kv(r"(?:check\s*/?\s*eft|check|eft)\s*(?:no\.?|number|#)", text, r"[A-Z0-9\-]{4,}")),
            "total_billed": tot.get("billed"),
            "total_allowed": tot.get("allowed"),
            "total_patient_resp": tot.get("patient_resp"),
        },
        lines=lines,
    )


# ====================================================================== Superbill
_SB_CAND = re.compile(r"^\s*(?P<cpt>[A-V]?\d{4,5})\s+(?P<rest>\S.*)$")
_DX_PTR = re.compile(r"^[A-L](?:,[A-L]){0,3}$")


def _parse_sb_line(ln: str, dos: Optional[str]) -> Optional[dict]:
    m = _SB_CAND.match(ln)
    if not m:
        return None
    toks = m["rest"].split()
    if len(toks) < 2 or not re.search(r"\d\.\d{2}", toks[-1].translate(_D)):
        return None
    charge = _amount(toks.pop())
    units_tok = toks.pop().translate(_D)
    units = float(units_tok) if units_tok.isdigit() else None  # unreadable -> None, flagged later
    dx = toks.pop() if toks and _DX_PTR.match(toks[-1]) else None
    mod = toks[0] if toks and re.fullmatch(r"\d{2}|[A-Z]{2}", toks[0]) else None
    if charge is None:
        return None
    return {"dos": dos, "cpt": m["cpt"], "modifier": mod, "dx_pointer": dx, "units": units, "charge": charge}


def extract_superbill(text: str) -> Receipt:
    dos = us_date(_kv(r"date\s*of\s*service|DOS", text, DATE))
    lines = [l for l in (_parse_sb_line(ln, dos) for ln in text.splitlines()) if l]
    total = to_number(_kv(r"total\s*charges?", text, AMT_S))
    if total is None and lines:
        total = round(sum(l["charge"] for l in lines), 2)
    dx_raw = _kv(r"diagnos\w*", text)
    dx = [fix_icd(t) for t in re.findall(r"[A-Za-z0-9.]+", dx_raw or "") if len(t) >= 3 and any(c.isdigit() for c in t)]
    return Receipt(
        doc_type="superbill",
        vendor=_kv(r"provider(?:\s*name)?|clinic|practice\s*name", text),
        date=dos,
        total=total,
        currency="USD" if "$" in text or lines else None,
        extra={
            "provider_npi": fix_digits(_kv(r"(?:provider\s*)?NPI(?:\s*(?:no\.?|number|#))?", text, r"[A-Z0-9]{8,12}")),
            "patient_name": _kv(r"patient(?:\s*name)?", text),
            "patient_dob": us_date(_kv(r"(?:patient\s*)?(?:DOB|date\s*of\s*birth)", text, DATE)),
            "insurance_id": fix_id(_kv(r"(?:insurance|member|policy)\s*(?:id|no\.?|number)", text, r"[A-Z0-9\-]{6,}")),
            "diagnosis_codes": ", ".join(dx) or None,
        },
        lines=lines,
    )


# ==================================================================== validation
def _iso_ok(s) -> bool:
    try:
        d = datetime.strptime(str(s), "%Y-%m-%d")
    except ValueError:
        return False
    return 2000 <= d.year <= datetime.now().year + 1


def validate_lines(doc_type: str, lines: list[dict]) -> list[list[str]]:
    """Per service line: list of issue codes (empty list = line looks fine)."""
    out = []
    for l in lines:
        issues = []
        if not CPT_RE.match(str(l.get("cpt") or "")):
            issues.append("cpt_format")
        if l.get("dos") is not None and not _iso_ok(l["dos"]):
            issues.append("invalid_date")
        if l.get("repaired"):
            issues.append("amount_repaired_check")
        if doc_type == "eob":
            b, a, p, r = (l.get(k) for k in ("billed", "allowed", "paid", "patient_resp"))
            if None in (b, a, p, r):
                issues.append("missing_amount")
            else:
                if abs(a - (p + r)) > 0.05:
                    issues.append("allowed_ne_paid_plus_patient")
                if a > b + 0.01:
                    issues.append("allowed_gt_billed")
        else:
            if not l.get("charge") or l["charge"] <= 0:
                issues.append("bad_charge")
            if not l.get("units") or l["units"] <= 0:
                issues.append("bad_units")
        out.append(issues)
    return out


def line_sums(receipt: Receipt) -> dict:
    """Sums over service lines, to compare with the totals printed on the document."""
    L = receipt.lines
    s = lambda k: round(sum((l.get(k) or 0) for l in L), 2)  # noqa: E731
    return {"billed": s("billed"), "allowed": s("allowed"), "paid": s("paid"), "patient_resp": s("patient_resp"),
            "charge": s("charge")} if L else {}
