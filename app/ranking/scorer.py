"""Grounded multi-criteria scoring.

Per candidate:
  1. Retrieve evidence: exact skill hits (authoritative) + hybrid semantic hits for responsibilities.
  2. Compute a deterministic baseline score for every criterion.
  3. If an LLM is configured, ask it to score using ONLY numbered snippets; each cited quote is
     verified as a verbatim substring of the snippet, uncited scores are capped, and the technical
     score is blended with deterministic skill coverage so the LLM cannot inflate it.
  4. Weighted sum -> Match Score (0-100) with a full per-criterion audit trail.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel

from app.ingestion.models import ResumeDoc
from app.retrieval.store import CandidateStore
from app.schemas import (CRITERIA, CRITERIA_DESC, CandidateEvaluation, CriterionScore, Evidence, JobSpec)
from app.skills import skill_in_text
from app.textutil import content_tokens, norm_ws

from .llm import structured_call

BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
APPLIED = {"experience", "projects", "summary"}
SECTION_PREF = ["experience", "projects", "summary", "certifications", "skills", "education", "other"]
NO_EVIDENCE_CAP = 25.0


@dataclass
class Snippet:
    sid: str
    chunk_id: str
    section: str
    text: str


# ---------------------------------------------------------------- evidence retrieval
def best_line(text: str, skill: str) -> str:
    for line in text.splitlines():
        if skill_in_text(skill, line):
            return BULLET.sub("", line).strip()
    return text.strip()[:200]


def gather_evidence(store: CandidateStore, doc: ResumeDoc, job: JobSpec, max_snips: int = 14):
    """Returns (snippets, skill_info) where skill_info[skill] = (chunk, credit) with credit 1.0 if applied
    in experience/projects, 0.5 if merely listed."""
    cid = doc.candidate_id
    all_chunks = store.candidate_chunks(cid)
    snips: dict[str, Snippet] = {}

    def add(h, force=False):
        if h.chunk_id not in snips and (force or len(snips) < max_snips):
            snips[h.chunk_id] = Snippet(f"S{len(snips) + 1}", h.chunk_id, h.section, h.text)

    skill_info: dict[str, tuple] = {}
    for skill in job.must_have + job.nice_to_have:
        found = [c for c in all_chunks if skill_in_text(skill, c.text)]
        if found:
            found.sort(key=lambda c: SECTION_PREF.index(c.section) if c.section in SECTION_PREF else 99)
            skill_info[skill] = (found[0], 1.0 if found[0].section in APPLIED else 0.5)
            add(found[0])
    for resp in job.responsibilities[:5]:
        for h in store.hybrid_search(resp, k=2, candidate_ids=[cid], sections=["experience", "projects"]):
            add(h)
    for h in store.hybrid_search(f"{job.title} {job.summary}", k=2, candidate_ids=[cid], sections=["experience"]):
        add(h)
    for h in all_chunks:
        if h.section in {"education", "certifications"}:
            add(h, force=True)
    return list(snips.values()), skill_info


# ---------------------------------------------------------------- deterministic baseline
def _coverage(job: JobSpec, skill_info) -> tuple[float, float, float]:
    cred = lambda s: skill_info[s][1] if s in skill_info else 0.0
    must = sum(cred(s) for s in job.must_have) / len(job.must_have) if job.must_have else 1.0
    nice = sum(cred(s) for s in job.nice_to_have) / len(job.nice_to_have) if job.nice_to_have else must
    return must, nice, 0.8 * must + 0.2 * nice


def _degree_level(text: str) -> int:
    t = text.lower()
    for lvl, rx in [(4, r"ph\.?d|doctorate"), (3, r"master|m\.?tech|m\.?sc|mba|\bms\b"), (2, r"bachelor|b\.?tech|b\.?e\b|b\.?sc|bca|\bb\.?a\b"), (1, r"diploma")]:
        if re.search(rx, t):
            return lvl
    return 0


def deterministic_scores(doc: ResumeDoc, job: JobSpec, snips: list[Snippet], skill_info) -> dict[str, tuple[float, str, list[Evidence]]]:
    out: dict[str, tuple[float, str, list[Evidence]]] = {}
    must, nice, cov = _coverage(job, skill_info)
    ev = [Evidence(quote=best_line(c.text, s), section=c.section, chunk_id=c.chunk_id)
          for s, (c, _) in list(skill_info.items())[:6]]
    out["technical_skills"] = (100 * cov, f"{round(must * 100)}% of must-have and {round(nice * 100)}% of nice-to-have skills shown (listed-only skills count half).", ev)

    y, need = doc.years_experience, job.min_years
    exp_score = min(100.0, 100 * y / need) if need else min(100.0, y * 20)
    exp_ev = [Evidence(quote=s.text.splitlines()[0][:200], section=s.section, chunk_id=s.chunk_id) for s in snips if s.section == "experience"][:3]
    out["experience_depth"] = (exp_score, f"{y} years parsed from dated roles" + (f" vs {need:g} required." if need else "."), exp_ev)

    jd_tok = content_tokens(" ".join([job.title, job.summary, *job.responsibilities, *job.must_have]))
    cand_txt = "\n".join(s.text for s in snips if s.section in {"experience", "projects"})
    overlap = len(jd_tok & content_tokens(cand_txt)) / max(len(jd_tok), 1)
    dom_ev = [Evidence(quote=s.text.splitlines()[0][:200], section=s.section, chunk_id=s.chunk_id) for s in snips if s.section in {"experience", "projects"}][:3]
    out["domain_alignment"] = (min(100.0, overlap * 180), f"{round(overlap * 100)}% of job-description vocabulary appears in relevant roles/projects.", dom_ev)

    edu = [s for s in snips if s.section in {"education", "certifications"}]
    lvl = max((_degree_level(s.text) for s in edu), default=0)
    certs = any(s.section == "certifications" for s in edu)
    edu_score = min(100.0, {0: 30, 1: 50, 2: 70, 3: 85, 4: 100}[lvl] + (10 if certs else 0))
    out["education"] = (edu_score, ["No degree found", "Diploma", "Bachelor-level", "Master-level", "Doctorate"][lvl] + (" plus certifications." if certs else "."),
                        [Evidence(quote=s.text.splitlines()[0][:200], section=s.section, chunk_id=s.chunk_id) for s in edu[:2]])
    return out


# ---------------------------------------------------------------- LLM grounded evaluation
class LLMEvidence(BaseModel):
    snippet_id: str
    quote: str = ""


class LLMCriterion(BaseModel):
    score: int
    rationale: str
    evidence: list[LLMEvidence] = []


class LLMEvaluation(BaseModel):
    technical_skills: LLMCriterion
    experience_depth: LLMCriterion
    domain_alignment: LLMCriterion
    education: LLMCriterion
    strengths: list[str] = []
    gaps: list[str] = []
    interview_questions: list[str] = []


SYSTEM = """You are a rigorous, fair technical recruiter. Evaluate ONE candidate against a job using ONLY the numbered
evidence snippets provided. Rules:
1. Never use outside knowledge about the candidate. If a skill or fact is not in a snippet, it is not evidenced.
2. For every criterion give an integer score 0-100, a one-sentence rationale, and 1-3 evidence items
   {snippet_id, quote}. quote must be copied VERBATIM (max 25 words) from that snippet.
3. A criterion with no supporting snippet must score 25 or below.
4. Judge only job-relevant evidence. Ignore and never mention name, gender, age, nationality, religion, family
   status, photo, school prestige, or employment gaps.
5. strengths and gaps: short, specific, evidence-based phrases. interview_questions: exactly 5 questions that probe
   the gaps and verify the strongest claims."""


def _prompt(doc: ResumeDoc, job: JobSpec, snips: list[Snippet]) -> str:
    w = job.weights.normalized()
    rubric = "\n".join(f"- {c} ({round(w[c] * 100)}%): {CRITERIA_DESC[c]}" for c in CRITERIA)
    body = "\n\n".join(f"[{s.sid}] ({s.section})\n{s.text}" for s in snips)
    return (
        f"JOB: {job.title}\n{job.summary}\nMUST-HAVE: {', '.join(job.must_have) or '-'}\n"
        f"NICE-TO-HAVE: {', '.join(job.nice_to_have) or '-'}\nMIN YEARS: {job.min_years:g}\n"
        f"RESPONSIBILITIES:\n" + "\n".join(f"- {r}" for r in job.responsibilities)
        + f"\n\nPARSED FACTS: years_experience={doc.years_experience}\n\nRUBRIC:\n{rubric}\n\nEVIDENCE SNIPPETS:\n{body}"
    )


def _resolve(items: list[LLMEvidence], by_id: dict[str, Snippet]) -> list[Evidence]:
    out = []
    for e in items:
        sn = by_id.get(e.snippet_id.strip("[] ").upper())
        if not sn:
            continue  # hallucinated snippet id
        q = e.quote.strip()
        ok = bool(q) and norm_ws(q) in norm_ws(sn.text)
        out.append(Evidence(quote=q if ok else sn.text.strip()[:240], section=sn.section, chunk_id=sn.chunk_id, verified=ok))
    return out


# ---------------------------------------------------------------- orchestration
def evaluate_candidate(store: CandidateStore, doc: ResumeDoc, job: JobSpec) -> CandidateEvaluation:
    snips, skill_info = gather_evidence(store, doc, job)
    det = deterministic_scores(doc, job, snips, skill_info)
    must_cov, nice_cov, tech_cov = _coverage(job, skill_info)
    matched_must = [s for s in job.must_have if s in skill_info]
    missing_must = [s for s in job.must_have if s not in skill_info]
    matched_nice = [s for s in job.nice_to_have if s in skill_info]

    llm = structured_call(LLMEvaluation, SYSTEM, _prompt(doc, job, snips)) if snips else None
    weights = job.weights.normalized()
    by_id = {s.sid: s for s in snips}
    criteria: list[CriterionScore] = []

    for c in CRITERIA:
        d_score, d_why, d_ev = det[c]
        if llm:
            lc: LLMCriterion = getattr(llm, c)
            ev = _resolve(lc.evidence, by_id)
            score, why = float(max(0, min(100, lc.score))), lc.rationale
            if not ev:
                score, why, ev = min(score, NO_EVIDENCE_CAP), why + " (No evidence cited; score capped.)", d_ev
            if c == "technical_skills":
                score = 0.6 * score + 0.4 * (100 * tech_cov)     # LLM cannot inflate beyond verified skill coverage
            if c == "experience_depth" and job.min_years and doc.years_experience < job.min_years:
                score = min(score, 40 + 60 * doc.years_experience / job.min_years)
        else:
            score, why, ev = d_score, d_why, d_ev
        criteria.append(CriterionScore(criterion=c, score=round(score, 1), weight=round(weights[c], 3), rationale=why, evidence=ev))

    match = round(sum(cs.score * cs.weight for cs in criteria), 1)

    gaps = [f"Missing must-have: {s}" for s in missing_must]
    if job.min_years and doc.years_experience < job.min_years:
        gaps.append(f"{doc.years_experience:g} yrs experience vs {job.min_years:g} required")
    gaps += [g for g in (llm.gaps if llm else []) if g not in gaps]
    gaps += [f"Nice-to-have not shown: {s}" for s in job.nice_to_have if s not in skill_info][:3] if not llm else []

    if llm:
        strengths, questions = llm.strengths, llm.interview_questions
    else:
        strengths = [f"Applies {s} in a role or project" for s, (_, cr) in skill_info.items() if cr == 1.0][:4]
        if job.min_years and doc.years_experience >= job.min_years:
            strengths.append(f"Meets experience bar ({doc.years_experience:g} yrs)")
        questions = [f"Describe a production project where you used {s}. What broke and how did you fix it?" for s in matched_must[:2]]
        questions += [f"You have limited visible exposure to {s}. How would you ramp up on it?" for s in missing_must[:3]]

    return CandidateEvaluation(
        candidate_id=doc.candidate_id, name=doc.name, source=doc.source, match_score=match,
        years_experience=doc.years_experience, criteria=criteria, matched_must_have=matched_must,
        missing_must_have=missing_must, matched_nice_to_have=matched_nice, strengths=strengths[:6],
        gaps=gaps[:8], interview_questions=questions[:5], mode="llm" if llm else "deterministic",
    )
