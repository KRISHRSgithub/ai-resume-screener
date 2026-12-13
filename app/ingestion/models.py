"""Plain dataclasses for ingestion output (no third-party deps)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    candidate_id: str
    section: str
    text: str
    skills: list[str] = field(default_factory=list)


@dataclass
class ResumeDoc:
    candidate_id: str
    name: str
    source: str
    text: str                      # PII-redacted full text (what gets indexed / sent to the LLM)
    sections: dict[str, str]       # PII-redacted, keyed by section name
    skills: list[str]
    years_experience: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ResumeDoc":
        return cls(**d)
