"""Job Description Builder / Analyzer: raw JD -> JobSpec (must-have, nice-to-have, min years, weights).

Always runs a deterministic parser; if an LLM is configured it refines the result and the two are merged.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from app.schemas import JobSpec, Weights
from app.skills import extract_skills, normalize_skill

from .llm import structured_call

PREF_RX = re.compile(r"nice[- ]to[- ]have|preferred|bonus|a plus|good to have|desirable|optional", re.I)
RESP_RX = re.compile(r"responsibilit|what you.?ll do|you will|the role", re.I)
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def heuristic_parse(text: str, title: str | None = None) -> JobSpec:
    must, nice, resp = [], [], []
    in_pref = in_resp = False
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines:
        if len(l) < 60 and l.endswith(":"):
            in_pref, in_resp = bool(PREF_RX.search(l)), bool(RESP_RX.search(l))
        skills = extract_skills(l)
        (nice if (in_pref or PREF_RX.search(l)) else must).extend(skills)
        if in_resp and BULLET.match(l) and len(resp) < 8:
            resp.append(BULLET.sub("", l))
    nice_set = list(dict.fromkeys(nice))
    must_set = [s for s in dict.fromkeys(must) if s not in nice_set]
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:-\s*\d+\s*)?(?:years|yrs)", text, re.I)
    return JobSpec(
        title=title or (lines[0] if lines and len(lines[0]) < 80 else "Untitled role"),
        summary=" ".join(lines[1:3])[:300] if len(lines) > 1 else "",
        must_have=must_set, nice_to_have=nice_set,
        min_years=float(m.group(1)) if m else 0.0,
        responsibilities=resp, weights=Weights(),
    )


class _JDParse(BaseModel):
    title: str
    summary: str = ""
    must_have_skills: list[str]
    nice_to_have_skills: list[str] = []
    min_years_experience: float = 0
    responsibilities: list[str] = []


SYSTEM = (
    "You extract structured hiring requirements from a job description. Only use information stated in the "
    "text. must_have_skills are explicit requirements; nice_to_have_skills are 'preferred/bonus' items. "
    "Use short canonical tool/skill names (e.g. 'PyTorch', 'Kubernetes', 'FAISS'). Do not infer demographic "
    "preferences. responsibilities: up to 6 short lines."
)


def analyze_jd(text: str, title: str | None = None, weights: Weights | None = None) -> JobSpec:
    base = heuristic_parse(text, title)
    llm = structured_call(_JDParse, SYSTEM, text[:8000])
    if llm:
        nice = list(dict.fromkeys(normalize_skill(s) for s in llm.nice_to_have_skills))
        must = list(dict.fromkeys(normalize_skill(s) for s in llm.must_have_skills))
        must += [s for s in base.must_have if s not in must and s not in nice]
        base = base.model_copy(update={
            "title": title or llm.title or base.title,
            "summary": llm.summary or base.summary,
            "must_have": [s for s in must if s not in nice],
            "nice_to_have": nice,
            "min_years": llm.min_years_experience or base.min_years,
            "responsibilities": llm.responsibilities or base.responsibilities,
        })
    if weights:
        base = base.model_copy(update={"weights": weights})
    return base
