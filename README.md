# AI Resume Screening & Ranking (RAG + hybrid retrieval)

Screen PDF/DOCX/TXT resumes against a job description, rank candidates with a **transparent, evidence-grounded
Match Score (0-100)**, inspect the cited snippets, compare candidates, chat with the pool, and export CSV/JSON.

## Architecture

```
 resumes (PDF/DOCX/TXT)                       job description
        |                                            |
  app/ingestion                                app/ranking/jd_analyzer
  loader -> sections -> redact(PII) -> chunker       |  JobSpec: must-have, nice-to-have,
        |   (role/project-aware, no mid-role cuts)   |  min years, responsibilities, weights
        v                                            |
  app/retrieval  CandidateStore (ChromaDB)           |
   dense embeddings (Ollama/OpenAI) + metadata       |
   BM25 exact keywords  --RRF fusion--> Hits         |
        \____________________  ______________________/
                             v
                 app/ranking/scorer  (per candidate)
   1 retrieve evidence  2 deterministic baseline  3 LLM scores using ONLY numbered snippets
   4 verify quotes verbatim, cap uncited scores, blend technical score with exact skill coverage
   5 weighted sum -> Match Score + strengths, gaps, interview questions, evidence trail
                             v
        app/pipeline  ->  app/api (FastAPI)   |   ui/streamlit_app.py
                              CSV / JSON export, chat, fairness audit
```

### How hallucination is controlled
- The LLM only sees numbered snippets retrieved from that candidate's own resume and must cite `snippet_id` + a verbatim quote.
- Quotes are checked as substrings of the cited chunk (`verified` flag). Hallucinated snippet ids are dropped.
- A criterion with no valid evidence is capped at 25.
- Must-have skills are matched **exactly** (taxonomy + aliases, word-boundary), so "FAISS" is never confused with a similar tool.
  Skills only *listed* in a Skills section earn half credit versus skills *applied* in a role or project.
- Technical score = 60% LLM + 40% verified skill coverage, so the LLM cannot inflate it.
- `LLM_PROVIDER=none` runs the whole pipeline deterministically (no LLM), also used as the automatic fallback if an LLM call fails.

### Bias & fairness guardrails
Name, email, phone, links and demographic lines (gender, DOB, marital status, nationality...) are redacted **before**
indexing or any LLM call; the name lives only in registry metadata for display (UI has a Blind mode). The rubric uses
only job-relevant criteria with visible weights, every score has cited evidence, and `fairness.audit()` flags any
rationale or evidence that touches protected-attribute vocabulary. These reduce bias risk; they do not eliminate it
(proxies such as school names or employment gaps can still correlate with protected groups). Keep a human in the loop
and audit outcomes by group before real use; hiring tools are regulated in several jurisdictions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r requirements.txt
cp .env.example .env

# Local models (default config)
ollama pull llama3.1:8b
ollama pull nomic-embed-text

streamlit run ui/streamlit_app.py                     # recruiter UI
uvicorn app.api.main:app --reload                     # optional REST API (docs at /docs)
pytest                                                # unit tests; integration tests run offline too
```

Click **Load sample resumes + JD** in the sidebar to try it immediately (`data/sample_resumes`, `data/sample_jds`).

No Ollama? Set `LLM_PROVIDER=openai|anthropic` (and install `langchain-openai` / `langchain-anthropic`), or use
`LLM_PROVIDER=none EMBEDDING_PROVIDER=hash` for a fully offline demo (lower quality).

## API
`POST /resumes` (multipart files) | `GET /candidates` | `POST /jobs/analyze` | `POST /rank` | `POST /chat` |
`POST /audit` | `POST /export/csv` | `POST /export/json` | `DELETE /candidates/{id}`.
The UI uses the pipeline in-process; run the API as a separate service against a different `CHROMA_DIR`
(Chroma's local store should not be written by two processes at once).

## Layout
```
app/config.py  schemas.py  skills.py  textutil.py  pipeline.py
app/ingestion/  loader, sections, redact, chunker, parser, models
app/retrieval/  embeddings, store (Chroma + BM25 + RRF)
app/ranking/    llm, jd_analyzer, scorer, fairness, chat
app/api/main.py   ui/streamlit_app.py   data/   tests/
```

## Known limitations / next steps
- Scanned (image) PDFs need OCR (e.g. `pytesseract`); not included.
- Section detection is heading-based; unusual layouts fall into "other"/"header".
- Skill taxonomy is a starter list in `app/skills.py`; extend it for your domain.
- Deterministic mode over-weights years of experience because it cannot judge relevance; the LLM mode handles that.
- Scoring calls the LLM once per candidate; for hundreds of resumes raise `RANK_WORKERS` (hosted APIs) or add a
  retrieval pre-filter and only LLM-score the top N.
- To use Qdrant, re-implement the public methods of `CandidateStore` (`add_resume`, `hybrid_search`,
  `candidate_chunks`, `delete_candidate`).

# The Screenshots are available in data folder.
