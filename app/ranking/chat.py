"""'Chat with the candidate pool': retrieval-grounded Q&A with citations."""
from __future__ import annotations

from app.retrieval.store import CandidateStore

from .llm import text_call

SYSTEM = (
    "You answer recruiter questions about a pool of candidates using ONLY the numbered context passages. "
    "Cite passages like [C2]. Name candidates by their ID label. If the passages do not contain the answer, "
    "say so plainly. Do not guess, and do not consider or mention protected attributes."
)


def ask_pool(store: CandidateStore, question: str, candidate_ids=None, k: int = 8, require_skills=None) -> dict:
    hits = store.hybrid_search(question, k=k, candidate_ids=candidate_ids, skills=require_skills)
    if not hits:
        return {"answer": "No matching resume content was found.", "sources": []}
    sources = [{"ref": f"C{i}", "candidate_id": h.candidate_id, "name": h.name, "section": h.section, "text": h.text}
               for i, h in enumerate(hits, 1)]
    ctx = "\n\n".join(f"[{s['ref']}] candidate {s['candidate_id']} ({s['section']}):\n{s['text']}" for s in sources)
    answer = text_call(SYSTEM, f"QUESTION: {question}\n\nCONTEXT:\n{ctx}")
    if answer is None:  # LLM disabled/unavailable: return the retrieved evidence, grouped by candidate
        by: dict[str, list[str]] = {}
        for s in sources:
            by.setdefault(s["candidate_id"], []).append(f"[{s['ref']}] {s['text'].splitlines()[0][:160]}")
        answer = "LLM is disabled, so here are the most relevant passages:\n" + "\n".join(
            f"- {cid}: " + " | ".join(v) for cid, v in by.items())
    return {"answer": answer, "sources": sources}
