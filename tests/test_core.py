"""Dependency-light unit tests (no Chroma / LangChain / pydantic needed)."""
from datetime import date
from pathlib import Path

from app.ingestion.chunker import chunk_resume, split_entries
from app.ingestion.parser import parse_resume
from app.ingestion.redact import redact_pii
from app.ingestion.sections import extract_name, split_sections, years_of_experience
from app.retrieval.embeddings import HashEmbeddings
from app.retrieval.store import rrf_fuse
from app.skills import extract_skills, normalize_skill, skill_in_text, skill_slug

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_resumes"


def test_skill_extraction_exact_tools():
    s = extract_skills("Built FAISS indexes, ran k8s, wrote C++ and JavaScript; no jvm here.")
    assert {"faiss", "kubernetes", "c++", "javascript"} <= set(s)
    assert "java" not in s                      # 'javascript' must not match 'java'
    assert "node.js" not in extract_skills("a 300-node cluster")
    assert normalize_skill("PyTorch") == "pytorch" and skill_slug("C++") == "cplusplus"
    assert skill_in_text("vector databases", "we used Qdrant") and not skill_in_text("faiss", "no such tool")


def test_sections_and_name():
    secs = split_sections("Jane Roe\njane@x.com\n\nEXPERIENCE\nDev at X 2020 - 2022\n\nSkills:\nPython")
    assert list(secs) == ["header", "experience", "skills"]
    assert extract_name(secs["header"], "fallback") == "Jane Roe"
    assert extract_name("Senior Engineer\nx@y.z", "fallback") == "fallback"


def test_years_union_not_double_counted():
    today = date(2026, 1, 1)
    two_overlapping = "A 2018 - 2020\nB 2019 - 2021"
    assert years_of_experience(two_overlapping, today) == 4.0   # 2018-2021 inclusive months, overlap merged
    assert years_of_experience("Jan 2020 - Present", today) == 6.1   # month-inclusive
    assert years_of_experience("over 7+ years of experience", today) == 7.0


def test_redaction_keeps_dates_removes_pii():
    t = redact_pii("Jane Roe | jane@x.com | +91 98765 43210\nGender: F\nDev 2019 - 2022 at Roe Labs", "Jane Roe")
    assert "jane@x.com" not in t and "98765" not in t and "Gender" not in t
    assert "2019 - 2022" in t and "Jane" not in t


def test_chunker_never_splits_mid_role():
    exp = ("Senior Dev, A  2020 - 2023\n- did x\n- did y\n\nDev, B  2017 - 2020\n- did z")
    assert len(split_entries(exp)) == 2
    big = "Role, C 2010 - 2015\n" + "\n".join(f"- bullet number {i} " + "word " * 20 for i in range(30))
    chunks = chunk_resume("cid", {"experience": big}, max_chars=500)
    assert len(chunks) > 1 and all(c.text.startswith("Role, C") for c in chunks)   # header repeated
    assert all(len(c.text) < 700 for c in chunks)


def test_parse_sample_resume_end_to_end():
    p = SAMPLES / "ananya_iyer.txt"
    d = parse_resume(p.name, p.read_bytes())
    assert d.name == "Ananya Iyer" and d.years_experience > 7
    assert "faiss" in d.skills and "distributed training" in d.skills
    assert "ananya.iyer@example.com" not in d.text and "Female" not in d.text
    chunks = chunk_resume(d.candidate_id, d.sections)
    assert chunks and all(c.section != "header" for c in chunks)
    assert parse_resume("copy.txt", p.read_bytes()).candidate_id == d.candidate_id   # content-hash id


def test_hash_embeddings_and_rrf():
    e = HashEmbeddings()
    a, b = e.embed_query("faiss vector search"), e.embed_query("faiss vector search")
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-9
    fused = rrf_fuse(["x", "y"], ["y", "z"], 0.5)
    assert max(fused, key=fused.get) == "y"          # appears in both rankers
