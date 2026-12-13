"""ScreeningPipeline: ingest -> index -> analyze JD -> retrieve -> score -> rank -> export."""
from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import settings
from app.ingestion.chunker import chunk_resume
from app.ingestion.models import ResumeDoc
from app.ingestion.parser import parse_resume
from app.ranking.chat import ask_pool
from app.ranking.jd_analyzer import analyze_jd
from app.ranking.scorer import evaluate_candidate
from app.retrieval.store import CandidateStore
from app.schemas import CRITERIA, CandidateEvaluation, JobSpec, Weights


class ScreeningPipeline:
    def __init__(self, store: CandidateStore | None = None, persist_dir: str | None = None):
        self.store = store or CandidateStore(persist_dir)
        base = Path(persist_dir or settings.chroma_dir)
        self._registry_path = None if persist_dir == ":memory:" else base / "registry.json"
        self.registry: dict[str, ResumeDoc] = {}
        if self._registry_path and self._registry_path.exists():
            raw = json.loads(self._registry_path.read_text())
            self.registry = {k: ResumeDoc.from_dict(v) for k, v in raw.items()}

    def _save(self) -> None:
        if self._registry_path:
            self._registry_path.parent.mkdir(parents=True, exist_ok=True)
            self._registry_path.write_text(json.dumps({k: v.to_dict() for k, v in self.registry.items()}))

    # ---- ingestion
    def ingest_file(self, filename: str, data: bytes) -> ResumeDoc:
        doc = parse_resume(filename, data)
        self.store.add_resume(doc, chunk_resume(doc.candidate_id, doc.sections, settings.max_chunk_chars))
        self.registry[doc.candidate_id] = doc
        self._save()
        return doc

    def ingest_dir(self, folder: str | Path) -> list[ResumeDoc]:
        return [self.ingest_file(p.name, p.read_bytes()) for p in sorted(Path(folder).iterdir())
                if p.suffix.lower() in {".pdf", ".docx", ".txt"}]

    def delete(self, candidate_id: str) -> None:
        self.store.delete_candidate(candidate_id)
        self.registry.pop(candidate_id, None)
        self._save()

    def candidates(self) -> list[ResumeDoc]:
        return list(self.registry.values())

    # ---- job + ranking
    def analyze_job(self, text: str, title: str | None = None, weights: Weights | None = None) -> JobSpec:
        return analyze_jd(text, title, weights)

    def rank(self, job: JobSpec, candidate_ids: list[str] | None = None, min_score: float = 0,
             require_skills: list[str] | None = None) -> list[CandidateEvaluation]:
        docs = [d for d in self.registry.values() if not candidate_ids or d.candidate_id in candidate_ids]
        with ThreadPoolExecutor(max_workers=max(1, settings.rank_workers)) as ex:
            evals = list(ex.map(lambda d: evaluate_candidate(self.store, d, job), docs))
        need = [s.lower() for s in (require_skills or [])]
        keep = []
        for ev in evals:
            have = {s.lower() for s in ev.matched_must_have + ev.matched_nice_to_have} | {s.lower() for s in self.registry[ev.candidate_id].skills}
            if ev.match_score >= min_score and all(s in have for s in need):
                keep.append(ev)
        return sorted(keep, key=lambda e: e.match_score, reverse=True)

    def chat(self, question: str, candidate_ids: list[str] | None = None, k: int = 8) -> dict:
        return ask_pool(self.store, question, candidate_ids, k)


# ---- export
def to_json(evals: list[CandidateEvaluation]) -> str:
    return json.dumps([e.model_dump() for e in evals], indent=2)


def to_csv(evals: list[CandidateEvaluation], blind: bool = False) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["rank", "candidate_id", "name", "source", "match_score", "years_experience", *CRITERIA,
                "matched_must_have", "missing_must_have", "strengths", "gaps", "mode"])
    for i, e in enumerate(evals, 1):
        sc = {c.criterion: c.score for c in e.criteria}
        w.writerow([i, e.candidate_id, f"Candidate {e.candidate_id[:6]}" if blind else e.name, "" if blind else e.source,
                    e.match_score, e.years_experience, *[sc.get(c, "") for c in CRITERIA],
                    "; ".join(e.matched_must_have), "; ".join(e.missing_must_have), " | ".join(e.strengths), " | ".join(e.gaps), e.mode])
    return buf.getvalue()
