"""Needs: pydantic, chromadb, rank-bm25.  Runs fully offline (hash embeddings, LLM disabled)."""
import os
import uuid
from pathlib import Path

import pytest

os.environ["LLM_PROVIDER"] = "none"
os.environ["EMBEDDING_PROVIDER"] = "hash"
pytest.importorskip("chromadb")
pytest.importorskip("rank_bm25")
pytest.importorskip("pydantic")

from app.pipeline import ScreeningPipeline, to_csv  # noqa: E402
from app.retrieval.store import CandidateStore  # noqa: E402
from app.retrieval.embeddings import HashEmbeddings  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture()
def pipe():
    store = CandidateStore(":memory:", HashEmbeddings(), collection=f"t{uuid.uuid4().hex}")
    p = ScreeningPipeline(store=store, persist_dir=":memory:")
    p.ingest_dir(DATA / "sample_resumes")
    return p


def test_ranking_orders_ml_candidate_first(pipe):
    job = pipe.analyze_job((DATA / "sample_jds" / "senior_ml_engineer.txt").read_text())
    ranked = pipe.rank(job)
    assert ranked[0].name == "Ananya Iyer"
    assert ranked[0].match_score - ranked[-1].match_score > 30
    assert ranked[0].mode == "deterministic" and all(c.evidence is not None for c in ranked[0].criteria)
    assert "faiss" in ranked[0].matched_must_have or "vector databases" in ranked[0].matched_must_have


def test_filters_and_hybrid_exact_match(pipe):
    job = pipe.analyze_job((DATA / "sample_jds" / "senior_ml_engineer.txt").read_text())
    assert all(e.match_score >= 50 for e in pipe.rank(job, min_score=50))
    hits = pipe.store.hybrid_search("FAISS", k=5, skills=["faiss"])
    assert hits and all("FAISS" in h.text.upper() for h in hits)          # native metadata filter + BM25
    assert "match_score" in to_csv(pipe.rank(job))


def test_chat_returns_sources(pipe):
    res = pipe.chat("Who has led distributed training pipelines?")
    assert res["sources"] and res["answer"]
