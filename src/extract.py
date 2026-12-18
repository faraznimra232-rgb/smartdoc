"""Field extraction: LLM (strict schema + retry) and regex rules (CNIC, dates, amounts)."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Optional

import requests

from .schema import Receipt, to_number

# ======================================================================= LLM
SYSTEM = "You are a precise information-extraction engine. Return ONLY valid JSON, no prose."

USER_TMPL = """Extract these fields from the receipt text. Return ONLY valid JSON.
Fields: vendor, date (YYYY-MM-DD), total (number), currency, items[] (each item: name, qty, price).
If a field is missing, use null. Do not guess.

Receipt text:
\"\"\"
{text}
\"\"\"
"""


def _call_llm(system: str, user: str) -> str:
    """Provider is chosen by env vars so the same code works locally and on HF Spaces.

    LLM_PROVIDER=ollama  (default) -> local Ollama, e.g. llama3
    LLM_PROVIDER=openai             -> any OpenAI-compatible API (OpenAI, Groq, Together, ...)
    """
    provider = os.getenv("LLM_PROVIDER", "ollama")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
        r = requests.post(
            url,
            json={
                "model": os.getenv("LLM_MODEL", "llama3"),
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
            },
            timeout=180,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    r = requests.post(
        base + "/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', '')}"},
        json={
            "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
            "messages": messages,
            "temperature": 0,
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _parse_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in model output")
    return json.loads(raw[start : end + 1])


def extract_llm(text: str, retries: int = 1) -> tuple[Receipt, Optional[str]]:
    """Returns (receipt, error). On total failure returns an empty Receipt + error message."""
    user = USER_TMPL.format(text=text)
    last_err: Optional[str] = None
    for _ in range(retries + 1):
        prompt = user
        if last_err:
            prompt += f"\nYour previous answer was invalid ({last_err}). Return ONLY the JSON object."
        try:
            data = _parse_json(_call_llm(SYSTEM, prompt))
            receipt = Receipt.model_validate(data)  # schema validation
            if receipt.date:
                receipt.date = normalize_date(receipt.date) or receipt.date
            return receipt, None
        except Exception as e:  # network, JSON or schema errors -> retry once
            last_err = str(e)[:200]
    return Receipt(), last_err


# ====================================================================== REGEX
CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")

_DATE_FORMATS = [
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d/%m/%y", "%d-%m-%y", "%d %b %Y", "%d-%b-%Y", "%d %B %Y",
    "%b %d, %Y", "%B %d, %Y",
]
_DATE_PATTERNS = [
    re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"),
    re.compile(
        r"\b\d{1,2}[ -](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[ -]\d{4}\b", re.I
    ),
]
_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def normalize_date(s: str) -> Optional[str]:
    s = s.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def find_date(text: str) -> Optional[str]:
    for pat in _DATE_PATTERNS:
        for m in pat.finditer(text):
            d = normalize_date(m.group())
            if d:
                return d
    return None


def _numbers(line: str) -> list[float]:
    return [n for n in (to_number(x) for x in _NUM_RE.findall(line)) if n is not None]


def find_total(text: str) -> Optional[float]:
    kw = re.compile(
        r"(grand\s*total|total\s*amount|amount\s*due|net\s*(?:amount|payable)|payable|total)", re.I
    )
    bad = re.compile(r"sub\s*total|item|qty|quantity", re.I)
    lines = [l for l in text.splitlines() if l.strip()]
    for line in reversed(lines):
        if kw.search(line) and not bad.search(line):
            nums = _numbers(line)
            if nums:
                return nums[-1]
    all_nums = [n for l in lines for n in _numbers(l)]
    return max(all_nums) if all_nums else None


def find_vendor(text: str) -> Optional[str]:
    for line in [l.strip() for l in text.splitlines() if l.strip()][:5]:
        letters = sum(c.isalpha() for c in line)
        if letters >= 3 and letters / len(line) > 0.5 and not find_date(line):
            return line
    return None


def find_currency(text: str) -> Optional[str]:
    if re.search(r"\bPKR\b|\bRs\.?\b|rupee", text, re.I):
        return "PKR"
    if re.search(r"\bRM\b", text):
        return "MYR"
    if re.search(r"\bCHF\b|\bFr\.", text):
        return "CHF"
    if re.search(r"\bEUR\b|€", text):
        return "EUR"
    if re.search(r"\bGBP\b|£", text):
        return "GBP"
    if re.search(r"\bAED\b|\bSAR\b", text):
        return re.search(r"\bAED\b|\bSAR\b", text).group()
    if re.search(r"\bUSD\b|\$", text):
        return "USD"
    return None


def extract_cnic(text: str) -> list[str]:
    """CNIC pattern: 12345-1234567-1. Only run this on synthetic data in the repo!"""
    return CNIC_RE.findall(text)


# ------------------------------------------------------------ line items (no LLM)
_OCR_DIGITS = str.maketrans({"i": "1", "I": "1", "l": "1", "L": "1", "|": "1", "o": "0", "O": "0"})
_NUM = r"\d[\d,]*(?:\.\d{1,2})?"
_ITEM_4 = re.compile(rf"^(?P<name>.*?[A-Za-z].*?)\s+(?P<qty>[\dilIL|oO,.]{{1,3}})\s+(?P<price>{_NUM})\s+(?P<amount>{_NUM})\s*$")
_ITEM_2 = re.compile(rf"^(?P<name>.*?[A-Za-z].*?)\s+(?P<amount>{_NUM})\s*$")
_SKIP = re.compile(
    r"total|tel|phone|invoice|date|thank|address|cash|change|tax|gst|vat|discount|^item\b|description|qty|price|amount|www|@",
    re.I,
)


def _qty(tok: str) -> Optional[float]:
    t = tok.translate(_OCR_DIGITS).strip(",. ")
    return float(t) if t.isdigit() else None


def find_items(text: str) -> list[dict]:
    """Parse table rows like 'Milk 1L  3  290  870' (name, qty, unit price, amount).

    Uses arithmetic (qty x price = amount) to repair OCR slips such as 'i' for 1.
    Rows that do not fit the pattern are ignored, so this is safe on any text."""
    items: list[dict] = []
    for line in (l.strip() for l in text.splitlines()):
        if not line or _SKIP.search(line):
            continue
        m = _ITEM_4.match(line)
        if m:
            price, amount = to_number(m["price"]), to_number(m["amount"])
            qty = _qty(m["qty"])
            if price and amount:
                if qty is None or abs(qty * price - amount) > 0.01 * max(amount, 1):
                    inferred = amount / price  # repair a garbled quantity
                    if abs(inferred - round(inferred)) < 0.01 and 0 < round(inferred) < 1000:
                        qty = float(round(inferred))
                if qty is not None:
                    items.append({"name": m["name"].strip(" .-:"), "qty": qty, "price": price})
                    continue
    return items


def extract_regex(text: str) -> Receipt:
    return Receipt(
        vendor=find_vendor(text),
        date=find_date(text),
        total=find_total(text),
        currency=find_currency(text),
        items=find_items(text),
    )


# ====================================================================== MODES
def extract(text: str, mode: str = "hybrid", doc_type: str = "receipt") -> tuple[Receipt, Optional[str]]:
    """mode: 'llm' | 'regex' | 'hybrid' (LLM first, regex fills the gaps).

    Bills, CNICs and medical documents always use the rule-based extractors (fields differ per type);
    the LLM prompt is receipt-specific."""
    if doc_type == "bill":
        from .documents import extract_bill

        return extract_bill(text), None
    if doc_type == "cnic":
        from .documents import extract_cnic_doc

        return extract_cnic_doc(text), None
    if doc_type in ("eob", "superbill"):
        from .medical import extract_eob, extract_superbill

        return (extract_eob if doc_type == "eob" else extract_superbill)(text), None

    if mode == "regex":
        return extract_regex(text), None
    llm, err = extract_llm(text)
    if mode == "llm":
        return llm, err
    rx = extract_regex(text)
    for f in ("vendor", "date", "total", "currency"):
        if getattr(llm, f) is None:
            setattr(llm, f, getattr(rx, f))
    if not llm.items:
        llm.items = rx.items
    return llm, err
