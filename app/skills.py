"""Skill taxonomy with aliases: exact-match skill extraction for resumes and JDs.

Exact matching matters for tool names (FAISS, Kubernetes, PyTorch) where embeddings
tend to blur similar-sounding technologies together.
"""
from __future__ import annotations

import re
from functools import lru_cache

TAXONOMY: dict[str, list[str]] = {
    "python": ["python", "python3"],
    "java": ["java"],
    "javascript": ["javascript", "js", "es6"],
    "typescript": ["typescript"],
    "go": ["golang"],
    "rust": ["rust"],
    "c++": ["c++"],
    "c#": ["c#"],
    "sql": ["sql"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "kafka": ["kafka"],
    "spark": ["spark", "pyspark"],
    "airflow": ["airflow"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow"],
    "keras": ["keras"],
    "hugging face": ["hugging face", "huggingface", "transformers"],
    "langchain": ["langchain"],
    "llamaindex": ["llamaindex", "llama-index", "llama index"],
    "llm": ["llm", "llms", "large language model", "large language models"],
    "rag": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "mlflow": ["mlflow"],
    "ray": ["ray"],
    "cuda": ["cuda"],
    "deepspeed": ["deepspeed"],
    "distributed training": ["distributed training", "ddp", "fsdp", "multi-gpu", "data parallel", "model parallel"],
    "triton": ["triton", "triton inference server"],
    "faiss": ["faiss"],
    "vector databases": [
        "vector database", "vector databases", "vector db", "vector store", "vector search",
        "qdrant", "chromadb", "pinecone", "weaviate", "milvus", "pgvector",
    ],
    "elasticsearch": ["elasticsearch", "opensearch"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "aws": ["aws", "amazon web services", "sagemaker"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins", "gitlab ci"],
    "git": ["git", "github", "gitlab"],
    "linux": ["linux"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "react": ["react", "reactjs", "react.js"],
    "node.js": ["node.js", "nodejs"],
    "rest api": ["rest api", "rest apis", "restful", "rest"],
    "graphql": ["graphql"],
    "microservices": ["microservices", "microservice"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "agile": ["agile", "scrum"],
    "statistics": ["statistics", "statistical"],
    "a/b testing": ["a/b testing", "a/b tests", "ab testing"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
}

_ALIAS_TO_CANON = {a: c for c, al in TAXONOMY.items() for a in al}
_ALIAS_TO_CANON.update({c: c for c in TAXONOMY})
_B = r"(?<![A-Za-z0-9+#])", r"(?![A-Za-z0-9+#])"


def _rx(terms: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(f"{_B[0]}(?:{alts}){_B[1]}", re.I)


_PATTERNS = {canon: _rx(sorted({canon, *aliases})) for canon, aliases in TAXONOMY.items()}


def normalize_skill(s: str) -> str:
    s = s.strip().lower()
    return _ALIAS_TO_CANON.get(s, s)


def skill_slug(s: str) -> str:
    """Metadata-key-safe slug: c++ -> cplusplus, c# -> csharp."""
    s = s.lower().replace("+", "plus").replace("#", "sharp")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


@lru_cache(maxsize=2048)
def _custom_pattern(skill: str) -> re.Pattern:
    return _rx([skill])


def skill_in_text(skill: str, text: str) -> bool:
    """Exact (word-boundary) presence of a skill, taxonomy-aware."""
    skill = normalize_skill(skill)
    pat = _PATTERNS.get(skill) or _custom_pattern(skill)
    return bool(pat.search(text))


def extract_skills(text: str) -> list[str]:
    """Canonical skills found in text, ordered by first appearance."""
    found: list[tuple[int, str]] = []
    for canon, pat in _PATTERNS.items():
        m = pat.search(text)
        if m:
            found.append((m.start(), canon))
    return [c for _, c in sorted(found)]
