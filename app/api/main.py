"""FastAPI service.  Run:  uvicorn app.api.main:app --reload"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.pipeline import ScreeningPipeline, to_csv, to_json
from app.ranking.fairness import audit
from app.schemas import CandidateEvaluation, JobSpec

app = FastAPI(title="AI Resume Screening & Ranking", version="0.1.0")


@lru_cache(maxsize=1)
def pipe() -> ScreeningPipeline:
    return ScreeningPipeline()


class AnalyzeReq(BaseModel):
    text: str
    title: str | None = None


class RankReq(BaseModel):
    job: JobSpec
    candidate_ids: list[str] | None = None
    min_score: float = 0
    require_skills: list[str] = []


class ChatReq(BaseModel):
    question: str
    candidate_ids: list[str] | None = None


class ExportReq(BaseModel):
    evaluations: list[CandidateEvaluation]
    blind: bool = False


@app.get("/health")
def health():
    return {"ok": True, "candidates": len(pipe().candidates())}


@app.post("/resumes")
async def upload(files: list[UploadFile] = File(...)):
    done, errors = [], []
    for f in files:
        try:
            d = pipe().ingest_file(f.filename or "resume.txt", await f.read())
            done.append({"candidate_id": d.candidate_id, "name": d.name, "years": d.years_experience, "skills": d.skills})
        except Exception as e:
            errors.append({"file": f.filename, "error": str(e)})
    return {"ingested": done, "errors": errors}


@app.get("/candidates")
def candidates():
    return [{"candidate_id": d.candidate_id, "name": d.name, "source": d.source, "years": d.years_experience, "skills": d.skills}
            for d in pipe().candidates()]


@app.delete("/candidates/{candidate_id}")
def delete(candidate_id: str):
    pipe().delete(candidate_id)
    return {"deleted": candidate_id}


@app.post("/jobs/analyze", response_model=JobSpec)
def analyze(req: AnalyzeReq):
    return pipe().analyze_job(req.text, req.title)


@app.post("/rank", response_model=list[CandidateEvaluation])
def rank(req: RankReq):
    if not pipe().candidates():
        raise HTTPException(400, "No resumes ingested yet.")
    return pipe().rank(req.job, req.candidate_ids, req.min_score, req.require_skills)


@app.post("/chat")
def chat(req: ChatReq):
    return pipe().chat(req.question, req.candidate_ids)


@app.post("/audit")
def fairness_audit(evals: list[CandidateEvaluation]):
    return {"flags": audit(evals)}


@app.post("/export/csv", response_class=PlainTextResponse)
def export_csv(req: ExportReq):
    return to_csv(req.evaluations, req.blind)


@app.post("/export/json", response_class=PlainTextResponse)
def export_json(req: ExportReq):
    return to_json(req.evaluations)
