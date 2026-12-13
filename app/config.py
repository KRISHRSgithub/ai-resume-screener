"""Central configuration, read once from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at import time
    pass


def _f(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = _f("LLM_PROVIDER", "ollama")
    llm_model: str = _f("LLM_MODEL", "llama3.1:8b")
    embedding_provider: str = _f("EMBEDDING_PROVIDER", "ollama")
    embedding_model: str = _f("EMBEDDING_MODEL", "nomic-embed-text")
    ollama_base_url: str = _f("OLLAMA_BASE_URL", "http://localhost:11434")
    openai_api_key: str = _f("OPENAI_API_KEY", "")
    chroma_dir: str = _f("CHROMA_DIR", "./.chroma")
    max_chunk_chars: int = int(_f("MAX_CHUNK_CHARS", "900"))
    dense_weight: float = float(_f("DENSE_WEIGHT", "0.5"))
    rank_workers: int = int(_f("RANK_WORKERS", "2"))


settings = Settings()
