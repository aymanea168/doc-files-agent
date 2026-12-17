"""LLM factory: an open-source model served locally by Ollama (no data leaves the machine)."""
from functools import lru_cache

from langchain_ollama import ChatOllama

from .config import settings


@lru_cache
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
    )
