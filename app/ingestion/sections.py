"""Section detection, name and experience extraction."""
from __future__ import annotations

import re
from datetime import date

HEADINGS = {
    "summary": r"(professional )?(summary|profile|objective|about( me)?)",
    "experience": r"((relevant |professional |work )?experience|employment( history)?|work history|career history)",
    "projects": r"((key |selected |personal |academic )?projects?)",
    "skills": r"((technical |core )?skills( (&|and) tools)?|technologies|tech stack|competencies)",
    "education": r"(education( (&|and) training)?|academic (background|qualifications)|qualifications)",
    "certifications": r"(certifications?( (&|and) courses)?|licenses|courses|training)",
    "other": r"(awards|achievements|publications|interests|languages)",
}
_HEAD_RE = {k: re.compile(f"^{v}$", re.I) for k, v in HEADINGS.items()}


def heading_of(line: str) -> str | None:
    s = line.strip().lstrip("#").strip()
    if not s or len(s) > 40 or re.search(r"\d", s):
        return None
    s = re.sub(r"[^A-Za-z &/]", "", s).strip()
    for key, rx in _HEAD_RE.items():
        if rx.match(s):
            return key
    return None


def split_sections(text: str) -> dict[str, str]:
    """Ordered {section: text}. Anything before the first heading is 'header'."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        h = heading_of(line)
        if h:
            current = h
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


_NOT_NAME = {"engineer", "developer", "scientist", "manager", "analyst", "resume", "curriculum", "vitae", "cv", "intern", "architect", "consultant"}


def extract_name(header: str, fallback: str) -> str:
    for line in header.splitlines()[:5]:
        cand = re.sub(r"[^A-Za-z.' -]", "", line).strip()
        words = cand.split()
        if "@" in line or not (2 <= len(words) <= 4):
            continue
        if any(w.lower().strip(".") in _NOT_NAME for w in words):
            continue
        if all(w[0].isupper() for w in words):
            return " ".join(w.capitalize() if w.isupper() else w for w in words)
    return fallback


MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
DATE_RANGE = re.compile(
    r"(?:(?P<m1>[A-Za-z]{3,9})\.?\s+)?(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?P<m2>[A-Za-z]{3,9})\.?\s+)?(?P<y2>(?:19|20)\d{2}|present|current|now|till date)",
    re.I,
)


def years_of_experience(text: str, today: date | None = None) -> float:
    """Union of date ranges (so overlapping jobs are not double counted); falls back to 'N years'."""
    today = today or date.today()
    spans: list[tuple[int, int]] = []
    for m in DATE_RANGE.finditer(text):
        y1, mo1 = int(m["y1"]), MONTHS.get((m["m1"] or "")[:3].lower(), 1)
        y2r = m["y2"].lower()
        if y2r.isdigit():
            y2, mo2 = int(y2r), MONTHS.get((m["m2"] or "")[:3].lower(), 12)
        else:
            y2, mo2 = today.year, today.month
        s, e = y1 * 12 + mo1 - 1, y2 * 12 + mo2 - 1
        if 0 <= e - s <= 12 * 40:
            spans.append((s, e + 1))
    spans.sort()
    total, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    if total:
        return round(total / 12, 1)
    explicit = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text, re.I)]
    return max(explicit) if explicit else 0.0
