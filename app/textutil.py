"""Tiny dependency-free text helpers shared across modules."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in into is it its of on or our that the their this to "
    "was were will with you your we they than then them these those over under using use used work "
    "working experience years year team teams build building strong ability including etc".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep tool-name punctuation (c++, node.js, ci/cd -> ci, cd)."""
    return [t.rstrip(".-") for t in _TOKEN.findall(text.lower()) if t.rstrip(".-")]


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()
