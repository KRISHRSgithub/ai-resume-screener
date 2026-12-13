"""Bias & fairness guardrails (auditability, not magic).

Layers: (1) PII/protected-attribute redaction before indexing (app.ingestion.redact),
(2) rubric restricted to job-relevant criteria with published weights,
(3) every score carries cited evidence, (4) this module: blind views + protected-term audit.
"""
from __future__ import annotations

import re

from app.schemas import CandidateEvaluation

PROTECTED = re.compile(
    r"\b(gender|male|female|married|marital|single (?:mother|father|parent|mom|dad)|pregnan\w*|"
    r"maternity|paternity|born in|date of birth|aged? \d{2}|\d{2} years old|religio\w*|"
    r"nationality|ethnic\w*|racial|disabilit\w*)\b",
    re.I,)

def blind_view(ev: CandidateEvaluation) -> CandidateEvaluation:
    return ev.model_copy(update={"name": f"Candidate {ev.candidate_id[:6]}", "source": "(hidden)"})


def audit(evals: list[CandidateEvaluation]) -> list[dict]:
    """Flag any rationale/evidence text that touches protected-attribute vocabulary."""
    flags = []
    for ev in evals:
        for cs in ev.criteria:
            texts = [cs.rationale] + [e.quote for e in cs.evidence]
            hit = [m.group(0) for t in texts for m in PROTECTED.finditer(t)]
            if hit:
                flags.append({"candidate_id": ev.candidate_id, "criterion": cs.criterion, "terms": sorted(set(hit))})
    return flags


def breakdown_rows(ev: CandidateEvaluation) -> list[dict]:
    return [{"criterion": c.criterion, "score": c.score, "weight_%": round(c.weight * 100), "points": round(c.score * c.weight, 1)}
            for c in ev.criteria]
