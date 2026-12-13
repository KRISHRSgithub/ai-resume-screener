"""Embedding factory (LangChain Embeddings interface) + an offline hashing fallback."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache

from app.config import settings
from app.textutil import tokenize


class HashEmbeddings:
    """Deterministic feature-hashing embeddings: no model, no network.

    Implements the LangChain Embeddings protocol (embed_documents / embed_query). Good enough for
    tests and demos; use a real model (Ollama/OpenAI) for production relevance.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokenize(text)
        for t in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@lru_cache(maxsize=1)
def get_embeddings():
    p = settings.embedding_provider.lower()
    if p == "hash":
        return HashEmbeddings()
    if p == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key or None)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER '{p}'")
