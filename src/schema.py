"""Pydantic schema for extracted receipt/invoice fields."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


def to_number(x):
    """Convert '1,250.00', 'Rs. 1250', 1250 -> float. Returns None if impossible."""
    if x is None or isinstance(x, (int, float)):
        return x
    s = re.sub(r"[^\d.,-]", "", str(x))
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        # "1,250" -> thousands separator, "12,50" -> decimal comma
        s = s.replace(",", "") if re.search(r",\d{3}$", s) else s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


class LineItem(BaseModel):
    name: Optional[str] = None
    qty: Optional[float] = 1
    price: Optional[float] = None

    @field_validator("qty", "price", mode="before")
    @classmethod
    def _num(cls, v):
        return to_number(v)


class Receipt(BaseModel):
    """One extracted document. Name kept for backward compatibility; doc_type says what it is
    ('receipt' | 'bill' | 'cnic' | 'eob' | 'superbill'). Type-specific fields (customer_name, cnic_number ...) go in `extra`."""

    doc_type: str = "receipt"
    extra: Dict[str, Any] = Field(default_factory=dict)
    vendor: Optional[str] = None
    date: Optional[str] = None  # YYYY-MM-DD
    total: Optional[float] = None
    currency: Optional[str] = None
    items: List[LineItem] = Field(default_factory=list)
    lines: List[Dict[str, Any]] = Field(default_factory=list)  # medical service lines (CPT code, amounts ...)

    @field_validator("total", mode="before")
    @classmethod
    def _total(cls, v):
        return to_number(v)

    @field_validator("lines", mode="before")
    @classmethod
    def _lines(cls, v):
        return v or []

    @field_validator("items", mode="before")
    @classmethod
    def _items(cls, v):
        return v or []
