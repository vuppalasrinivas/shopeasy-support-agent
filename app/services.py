"""Builds the real service objects from settings. Kept separate so tests can build fakes."""

from functools import lru_cache

from app.agent.loop import Agent
from app.config import Settings, get_settings
from app.db import connect
from app.llm import LLM, AnthropicLLM, OllamaLLM
from app.metrics import MeteredLLM
from app.rag.answer import RagService
from app.rag.embeddings import make_embedder  # noqa: F401  (re-exported for callers)
from app.tools.mcp_client import McpTools
from app.tools.registry import DirectTools


def make_llm(s: Settings) -> LLM:
    if s.llm_provider == "anthropic":
        return AnthropicLLM(s)
    return OllamaLLM(s)


def make_small_llm(s: Settings) -> LLM:
    # Haiku has no server-side refusal fallback, so don't ask for one.
    return make_llm(s.model_copy(update={"ollama_model": s.ollama_small_model,
                                         "anthropic_model": s.anthropic_small_model,
                                         "use_refusal_fallback": False}))


def make_judge_llm(s: Settings) -> LLM:
    provider = s.judge_provider or s.llm_provider
    update = {"llm_provider": provider}
    if s.judge_model:
        update["anthropic_model" if provider == "anthropic" else "ollama_model"] = s.judge_model
    return make_llm(s.model_copy(update=update))


def make_rag_service(s: Settings) -> RagService:
    return RagService(s, make_embedder(s), make_llm(s), lambda: connect(s.database_url))


@lru_cache
def get_rag_service() -> RagService:
    return make_rag_service(get_settings())


def make_agent(s: Settings) -> Agent:
    return Agent(s, make_embedder(s), MeteredLLM(make_llm(s), "large", s.model_prices),
                 lambda: connect(s.database_url),
                 small_llm=MeteredLLM(make_small_llm(s), "small", s.model_prices),
                 tools=McpTools(s) if s.agent_tools == "mcp" else DirectTools())


@lru_cache
def get_agent() -> Agent:
    return make_agent(get_settings())
