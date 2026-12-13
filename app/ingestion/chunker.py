"""Structure-aware chunking: one role / project per chunk, never split mid-entry.

Long entries are split at bullet boundaries and the role header is repeated in each piece.
"""
from __future__ import annotations

import re

from app.skills import extract_skills

from .models import Chunk
from .sections import DATE_RANGE

BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
ENTRY_SECTIONS = {"experience", "projects"}


def split_entries(text: str) -> list[str]:
    """Group lines into role/project entries: a new entry starts on a non-bullet line that has a
    date range, or that follows a blank line once the current entry already has bullets."""
    entries, cur, has_bullet, prev_blank = [], [], False, False
    for line in text.splitlines():
        s = line.strip()
        if not s:
            prev_blank = True
            continue
        is_bullet = bool(BULLET.match(s))
        if cur and has_bullet and not is_bullet and (prev_blank or DATE_RANGE.search(s)):
            entries.append("\n".join(cur))
            cur, has_bullet = [], False
        cur.append(s)
        has_bullet = has_bullet or is_bullet
        prev_blank = False
    if cur:
        entries.append("\n".join(cur))
    return entries


def split_long_entry(entry: str, max_chars: int) -> list[str]:
    lines = entry.splitlines()
    idx = next((i for i, l in enumerate(lines) if BULLET.match(l)), len(lines))
    header, body = "\n".join(lines[:idx]), lines[idx:]
    if not body:  # no bullets: hard wrap on lines
        body, header = lines, ""
    out, cur, size = [], [], len(header)
    for l in body:
        if cur and size + len(l) + 1 > max_chars:
            out.append((header + "\n" + "\n".join(cur)).strip())
            cur, size = [], len(header)
        cur.append(l)
        size += len(l) + 1
    if cur:
        out.append((header + "\n" + "\n".join(cur)).strip())
    return out


def pack_lines(text: str, max_chars: int) -> list[str]:
    out, cur, size = [], [], 0
    for l in (x for x in text.splitlines() if x.strip()):
        if cur and size + len(l) + 1 > max_chars:
            out.append("\n".join(cur))
            cur, size = [], 0
        cur.append(l)
        size += len(l) + 1
    if cur:
        out.append("\n".join(cur))
    return out


def chunk_resume(candidate_id: str, sections: dict[str, str], max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, text in sections.items():
        if section == "header":  # name/contact only: never indexed
            continue
        if section in ENTRY_SECTIONS:
            pieces: list[str] = []
            for entry in split_entries(text):
                pieces.extend(split_long_entry(entry, max_chars) if len(entry) > max_chars else [entry])
        else:
            pieces = pack_lines(text, max_chars)
        for i, p in enumerate(pieces):
            chunks.append(Chunk(f"{candidate_id}:{section}:{i}", candidate_id, section, p, extract_skills(p)))
    return chunks
