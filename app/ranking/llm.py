"""LLM factory + resilient structured-output helper. LLM_PROVIDER=none disables every LLM call."""
from __future__ import annotations

import logging
from functools import lru_cache

from app.config import settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_chat_model():
    p = settings.llm_provider.lower()
    if p == "none":
        return None
    if p == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0)
    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key or None, temperature=0)
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=settings.llm_model, temperature=0)
    raise ValueError(f"Unknown LLM_PROVIDER '{p}'")


def llm_enabled() -> bool:
    return settings.llm_provider.lower() != "none"


def structured_call(schema, system: str, human: str, retries: int = 2):
    """Invoke the LLM with a Pydantic schema; returns a validated instance or None on failure."""
    if not llm_enabled():
        return None
    from langchain_core.messages import HumanMessage, SystemMessage

    runnable = get_chat_model().with_structured_output(schema)
    for attempt in range(retries + 1):
        try:
            out = runnable.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            return out if isinstance(out, schema) else schema.model_validate(out)
        except Exception as e:  # network, parse or validation errors
            log.warning("structured_call attempt %d failed: %s", attempt + 1, e)
    return None


def text_call(system: str, human: str) -> str | None:
    if not llm_enabled():
        return None
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        return get_chat_model().invoke([SystemMessage(content=system), HumanMessage(content=human)]).content
    except Exception as e:
        log.warning("text_call failed: %s", e)
        return None
