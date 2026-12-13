"""ChromaDB-backed hybrid store: dense vectors + BM25 fused with Reciprocal Rank Fusion (RRF).

Metadata filtering (candidate / section / skill) is applied natively by Chroma for the dense side
and applied to the same filtered corpus for BM25, so both rankers see identical candidate sets.
Swap in Qdrant by re-implementing this class's public methods.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

from app.config import settings
from app.ingestion.models import Chunk, ResumeDoc
from app.skills import skill_slug
from app.textutil import tokenize

from .embeddings import get_embeddings


@dataclass
class Hit:
    chunk_id: str
    candidate_id: str
    name: str
    section: str
    text: str
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


def rrf_fuse(dense_ids: list[str], bm25_ids: list[str], dense_weight: float = 0.5, k: int = 60) -> dict[str, float]:
    """Weighted Reciprocal Rank Fusion: score = sum(w / (k + rank))."""
    fused: dict[str, float] = defaultdict(float)
    for rank, cid in enumerate(dense_ids, 1):
        fused[cid] += dense_weight / (k + rank)
    for rank, cid in enumerate(bm25_ids, 1):
        fused[cid] += (1 - dense_weight) / (k + rank)
    return dict(fused)


class CandidateStore:
    def __init__(self, persist_dir: str | None = None, embeddings=None, collection: str = "resumes"):
        import chromadb

        if persist_dir == ":memory:":
            self.client = chromadb.EphemeralClient()
        else:
            self.client = chromadb.PersistentClient(path=persist_dir or settings.chroma_dir)
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.emb = embeddings or get_embeddings()
        self._version = 0
        self._bm25_cache: dict[tuple, object] = {}

    # ---------- write ----------
    def add_resume(self, doc: ResumeDoc, chunks: list[Chunk]) -> None:
        self.delete_candidate(doc.candidate_id)
        if not chunks:
            return
        texts = [f"{c.section.title()}: {c.text}" for c in chunks]  # section context is embedded too
        metas = []
        for c in chunks:
            m = {"candidate_id": doc.candidate_id, "name": doc.name, "source": doc.source,
                 "section": c.section, "years": float(doc.years_experience)}
            m.update({f"has_{skill_slug(s)}": True for s in c.skills})
            metas.append(m)
        self.col.add(ids=[c.chunk_id for c in chunks], embeddings=self.emb.embed_documents(texts),
                     documents=[c.text for c in chunks], metadatas=metas)
        self._version += 1

    def delete_candidate(self, candidate_id: str) -> None:
        self.col.delete(where={"candidate_id": candidate_id})
        self._version += 1

    # ---------- read ----------
    @staticmethod
    def build_where(candidate_ids=None, sections=None, skills=None) -> dict | None:
        conds: list[dict] = []
        if candidate_ids:
            conds.append({"candidate_id": {"$in": list(candidate_ids)}})
        if sections:
            conds.append({"section": {"$in": list(sections)}})
        conds += [{f"has_{skill_slug(s)}": True} for s in (skills or [])]
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def candidate_chunks(self, candidate_id: str, sections=None) -> list[Hit]:
        where = self.build_where([candidate_id], sections)
        got = self.col.get(where=where, include=["documents", "metadatas"])
        hits = [Hit(i, m["candidate_id"], m["name"], m["section"], d, 0.0)
                for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
        return sorted(hits, key=lambda h: h.chunk_id)

    def _bm25(self, where, ids, docs):
        from rank_bm25 import BM25Okapi

        key = (self._version, json.dumps(where, sort_keys=True, default=str))
        if key not in self._bm25_cache:
            tokenized = [tokenize(d) or ["_"] for d in docs]
            self._bm25_cache[key] = BM25Okapi(tokenized)
        return self._bm25_cache[key]

    def hybrid_search(self, query: str, k: int = 5, *, candidate_ids=None, sections=None, skills=None,
                      dense_weight: float | None = None) -> list[Hit]:
        where = self.build_where(candidate_ids, sections, skills)
        kw = {"include": ["documents", "metadatas"]}
        if where:
            kw["where"] = where
        corpus = self.col.get(**kw)
        ids, docs, metas = corpus["ids"], corpus["documents"], corpus["metadatas"]
        if not ids:
            return []
        pool = max(k * 4, 20)

        qkw = {"query_embeddings": [self.emb.embed_query(query)], "n_results": min(pool, len(ids)), "include": ["distances"]}
        if where:
            qkw["where"] = where
        dense_ids = self.col.query(**qkw)["ids"][0]

        scores = self._bm25(where, ids, docs).get_scores(tokenize(query))
        order = sorted(range(len(ids)), key=lambda i: -scores[i])
        bm25_ids = [ids[i] for i in order[:pool] if scores[i] > 0]

        fused = rrf_fuse(dense_ids, bm25_ids, settings.dense_weight if dense_weight is None else dense_weight)
        index = {i: (d, m) for i, d, m in zip(ids, docs, metas)}
        d_rank = {c: r for r, c in enumerate(dense_ids, 1)}
        b_rank = {c: r for r, c in enumerate(bm25_ids, 1)}
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(c, index[c][1]["candidate_id"], index[c][1]["name"], index[c][1]["section"], index[c][0],
                    fused[c], d_rank.get(c), b_rank.get(c)) for c in top]

    def reset(self) -> None:
        self.client.delete_collection(self.col.name)
        self.col = self.client.get_or_create_collection(self.col.name, metadata={"hnsw:space": "cosine"})
        self._version += 1
