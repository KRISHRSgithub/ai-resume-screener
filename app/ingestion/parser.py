"""Resume bytes -> ResumeDoc (structured, redacted) ready for chunking."""
from __future__ import annotations

import hashlib
from pathlib import Path

from app.skills import extract_skills

from .loader import extract_text
from .models import ResumeDoc
from .redact import redact_pii
from .sections import extract_name, split_sections, years_of_experience


def parse_resume(filename: str, data: bytes) -> ResumeDoc:
    raw = extract_text(filename, data)
    raw_sections = split_sections(raw)
    name = extract_name(raw_sections.get("header", ""), Path(filename).stem.replace("_", " ").title())

    # Experience is computed on RAW text (redaction must never alter dates); education dates are excluded.
    exp_text = raw_sections.get("experience") or "\n".join(v for k, v in raw_sections.items() if k not in {"education", "header"})
    years = years_of_experience(exp_text)

    red = redact_pii(raw, name)
    red_sections = split_sections(red)
    return ResumeDoc(
        candidate_id=hashlib.sha1(data).hexdigest()[:10],   # content hash => re-uploads are idempotent
        name=name,
        source=Path(filename).name,
        text=red,
        sections=red_sections,
        skills=extract_skills(red),
        years_experience=years,
    )
