"""Pydantic models shared by the pipeline, API and UI."""
from __future__ import annotations

from pydantic import BaseModel, Field

CRITERIA = ["technical_skills", "experience_depth", "domain_alignment", "education"]
CRITERIA_DESC = {
    "technical_skills": "Demonstrated hands-on use of the job's must-have and nice-to-have skills and tools",
    "experience_depth": "Years, seniority, ownership and scale of relevant professional work",
    "domain_alignment": "How closely past projects/roles match the job's responsibilities and domain",
    "education": "Degrees, certifications and training relevant to the role",
}


class Weights(BaseModel):
    technical_skills: float = 40
    experience_depth: float = 30
    domain_alignment: float = 20
    education: float = 10

    def normalized(self) -> dict[str, float]:
        d = self.model_dump()
        total = sum(max(v, 0) for v in d.values()) or 1.0
        return {k: max(v, 0) / total for k, v in d.items()}


class JobSpec(BaseModel):
    title: str = "Untitled role"
    summary: str = ""
    must_have: list[str] = []
    nice_to_have: list[str] = []
    min_years: float = 0
    responsibilities: list[str] = []
    weights: Weights = Field(default_factory=Weights)


class Evidence(BaseModel):
    quote: str
    section: str
    chunk_id: str
    verified: bool = True   # True = quote is a verbatim substring of the cited resume chunk


class CriterionScore(BaseModel):
    criterion: str
    score: float
    weight: float
    rationale: str
    evidence: list[Evidence] = []


class CandidateEvaluation(BaseModel):
    candidate_id: str
    name: str
    source: str
    match_score: float
    years_experience: float
    criteria: list[CriterionScore]
    matched_must_have: list[str]
    missing_must_have: list[str]
    matched_nice_to_have: list[str] = []
    strengths: list[str] = []
    gaps: list[str] = []
    interview_questions: list[str] = []
    mode: str = "llm"   # "llm" or "deterministic"
