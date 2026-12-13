"""File -> clean text for PDF, DOCX and TXT."""
from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Use PDF, DOCX or TXT.")
    if ext == ".pdf":
        raw = _pdf(data)
    elif ext == ".docx":
        raw = _docx(data)
    else:
        raw = data.decode("utf-8", errors="ignore")
    text = clean_text(raw)
    if len(text) < 50:
        raise ValueError(f"'{filename}' has almost no extractable text (scanned PDF? OCR is not included).")
    return text


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _docx(data: bytes) -> str:
    import docx

    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


def clean_text(raw: str) -> str:
    t = unicodedata.normalize("NFKC", raw).replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[•●▪◦■►]", "- ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()
