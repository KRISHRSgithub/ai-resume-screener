"""PII / protected-attribute redaction applied BEFORE indexing or any LLM call.

The candidate's name stays only in registry metadata for display; scoring never sees it.
"""
from __future__ import annotations

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.|linkedin\.com/|github\.com/)\S+", re.I)
_PHONE_CAND = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")
DEMOGRAPHIC_LINE = re.compile(
    r"^.*\b(date of birth|dob|gender|sex|marital status|nationality|religion|age|photo|father'?s name)\b\s*[:\-].*$",
    re.I | re.M,
)


def _phone_sub(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group())
    return "[PHONE]" if 10 <= len(digits) <= 13 else m.group()  # keeps '2019 - 2022' intact


def redact_pii(text: str, name: str = "") -> str:
    t = DEMOGRAPHIC_LINE.sub("[REDACTED]", text)
    t = EMAIL.sub("[EMAIL]", t)
    t = URL.sub("[LINK]", t)
    t = _PHONE_CAND.sub(_phone_sub, t)
    for part in name.split():
        if len(part.strip(".")) >= 3:
            t = re.sub(rf"\b{re.escape(part.strip('.'))}\b", "[CANDIDATE]", t, flags=re.I)
    return t
