"""Recruiter UI.  Run:  streamlit run ui/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.config import settings
from app.pipeline import ScreeningPipeline, to_csv, to_json
from app.ranking.fairness import audit, blind_view, breakdown_rows
from app.schemas import CRITERIA, JobSpec, Weights

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")


@st.cache_resource
def get_pipeline() -> ScreeningPipeline:
    return ScreeningPipeline()


pipe = get_pipeline()
ss = st.session_state
ss.setdefault("job", None)
ss.setdefault("results", [])
ss.setdefault("seen", set())
ss.setdefault("chat", [])

# ------------------------------------------------------------------ sidebar: ingestion
with st.sidebar:
    st.header("1 · Resumes")
    files = st.file_uploader("Drag & drop PDF / DOCX / TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Ingest uploaded files", disabled=not files):
        for f in files:
            key = (f.name, f.size)
            if key in ss.seen:
                continue
            try:
                d = pipe.ingest_file(f.name, f.getvalue())
                ss.seen.add(key)
                st.success(f"{d.name}: {d.years_experience:g} yrs, {len(d.skills)} skills")
            except Exception as e:
                st.error(f"{f.name}: {e}")
    if st.button("Load sample resumes + JD"):
        pipe.ingest_dir(ROOT / "data" / "sample_resumes")
        ss.sample_jd = (ROOT / "data" / "sample_jds" / "senior_ml_engineer.txt").read_text()
        st.rerun()
    st.caption(f"{len(pipe.candidates())} candidates indexed · LLM: {settings.llm_provider}:{settings.llm_model}")
    blind = st.toggle("Blind mode (hide names)", value=True)

    st.header("2 · Weights")
    w = Weights(**{c: st.slider(c.replace("_", " ").title(), 0, 100, int(getattr(Weights(), c))) for c in CRITERIA})

# ------------------------------------------------------------------ job builder
st.title("AI Resume Screening & Ranking")
with st.expander("Job description builder", expanded=ss.job is None):
    jd_text = st.text_area("Paste the job description", value=ss.get("sample_jd", ""), height=220)
    if st.button("Analyze JD", disabled=not jd_text.strip()):
        ss.job = pipe.analyze_job(jd_text)
    if ss.job:
        j: JobSpec = ss.job
        c1, c2 = st.columns(2)
        title = c1.text_input("Title", j.title)
        min_years = c2.number_input("Minimum years", 0.0, 40.0, float(j.min_years), 0.5)
        must = st.text_input("Must-have skills (comma separated)", ", ".join(j.must_have))
        nice = st.text_input("Nice-to-have skills", ", ".join(j.nice_to_have))
        split = lambda s: [x.strip().lower() for x in s.split(",") if x.strip()]
        ss.job = j.model_copy(update={"title": title, "min_years": min_years, "must_have": split(must), "nice_to_have": split(nice)})

job: JobSpec | None = ss.job.model_copy(update={"weights": w}) if ss.job else None
if st.button("Run screening", type="primary", disabled=not (job and pipe.candidates())):
    with st.spinner("Retrieving evidence and scoring candidates…"):
        ss.results = pipe.rank(job)

tab_lb, tab_cmp, tab_chat, tab_exp = st.tabs(["Leaderboard", "Compare", "Ask the pool", "Export"])
label = lambda e: blind_view(e).name if blind else e.name

# ------------------------------------------------------------------ leaderboard
with tab_lb:
    if not ss.results:
        st.info("Ingest resumes, analyze a JD and click **Run screening**.")
    else:
        f1, f2 = st.columns(2)
        min_score = f1.slider("Minimum match score", 0, 100, 0)
        req = f2.multiselect("Require skills", sorted({s for e in ss.results for s in e.matched_must_have + e.matched_nice_to_have}))
        shown = [e for e in ss.results if e.match_score >= min_score and all(s in e.matched_must_have + e.matched_nice_to_have for s in req)]
        for i, e in enumerate(shown, 1):
            with st.container(border=True):
                a, b = st.columns([3, 1])
                a.subheader(f"#{i} · {label(e)}")
                a.caption(f"{e.years_experience:g} yrs · mode: {e.mode}")
                b.metric("Match score", f"{e.match_score:.0f}/100")
                st.progress(min(int(e.match_score), 100))
                st.markdown("**Matched:** " + (", ".join(e.matched_must_have) or "—") + "  \n**Missing:** " + (", ".join(e.missing_must_have) or "none"))
                with st.expander("Evidence inspector"):
                    st.dataframe(pd.DataFrame(breakdown_rows(e)), hide_index=True, use_container_width=True)
                    for cs in e.criteria:
                        st.markdown(f"**{cs.criterion.replace('_', ' ').title()}** — {cs.score:.0f} ({cs.weight:.0%}): {cs.rationale}")
                        for ev in cs.evidence:
                            st.markdown(f"> {ev.quote}  \n> <sub>{ev.section} · {'verbatim ✓' if ev.verified else 'excerpt (quote not verbatim)'}</sub>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns(3)
                    c1.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in e.strengths))
                    c2.markdown("**Skill gaps**\n" + "\n".join(f"- {g}" for g in e.gaps))
                    c3.markdown("**Interview questions**\n" + "\n".join(f"{n}. {q}" for n, q in enumerate(e.interview_questions, 1)))
        flags = audit(ss.results)
        if flags:
            st.warning(f"Fairness audit: {len(flags)} rationale/evidence items mention protected-attribute vocabulary. Review them.")
            st.json(flags)

# ------------------------------------------------------------------ compare
with tab_cmp:
    if ss.results:
        names = {label(e): e for e in ss.results}
        pick = st.multiselect("Pick up to 3 candidates", list(names), default=list(names)[:2], max_selections=3)
        cols = st.columns(len(pick) or 1)
        for col, n in zip(cols, pick):
            e = names[n]
            col.subheader(n)
            col.metric("Match score", f"{e.match_score:.0f}")
            col.dataframe(pd.DataFrame(breakdown_rows(e)), hide_index=True)
            col.markdown("**Missing must-haves:** " + (", ".join(e.missing_must_have) or "none"))

# ------------------------------------------------------------------ chat
with tab_chat:
    st.caption("Answers are grounded in retrieved resume passages. Example: Who has led distributed training and used vector databases?")
    for role, msg in ss.chat:
        st.chat_message(role).write(msg)
    if q := st.chat_input("Ask about the candidate pool"):
        ss.chat.append(("user", q))
        res = pipe.chat(q)
        ss.chat.append(("assistant", res["answer"]))
        st.rerun()

# ------------------------------------------------------------------ export
with tab_exp:
    if ss.results:
        st.download_button("Download CSV", to_csv(ss.results, blind), "ranking.csv", "text/csv")
        st.download_button("Download JSON (full evidence)", to_json(ss.results), "evaluations.json", "application/json")
