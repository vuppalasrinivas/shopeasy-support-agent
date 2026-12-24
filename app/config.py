"""All tunable settings in one place. Values come from environment variables or .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # Which backends to use. Ollama runs locally for free; Anthropic/Voyage need API keys.
    llm_provider: Literal["ollama", "anthropic"] = "ollama"
    embedding_provider: Literal["ollama", "voyage"] = "ollama"

    database_url: str = "postgresql://shopeasy:shopeasy@localhost:5433/shopeasy"

    # --- Ollama (local) ---
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"  # large tier: the agent's default model
    ollama_small_model: str = "llama3.2:1b"  # small tier: classifier and easy questions
    # Only sent when set. Use false for thinking models (e.g. qwen3.5) to keep replies fast;
    # leave unset for models without a thinking mode (e.g. llama3.2).
    ollama_think: bool | None = None
    ollama_num_ctx: int = 8192  # Ollama's default context is small; 4 chunks + rules need more
    ollama_timeout_s: float = 300  # CPU-only machines are slow
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_embedding_dim: int = 768
    # nomic-embed-text was trained with these task prefixes; other models may need different ones.
    ollama_query_prefix: str = "search_query: "
    ollama_document_prefix: str = "search_document: "

    # --- Anthropic ---
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_small_model: str = "claude-haiku-5-5"
    anthropic_effort: str = "low"  # Opus 5.5 can't disable thinking; effort controls depth
    anthropic_max_tokens: int = 16000  # a ceiling, not a target; thinking counts toward it
    use_refusal_fallback: bool = True  # server-side fallback if a safety classifier declines

    # --- Eval judge (Phase 2). Unset = same provider/model as the answering LLM. ---
    # A judge from a different (stronger) model family is less biased toward its own answers.
    judge_provider: Literal["ollama", "anthropic"] | None = None
    judge_model: str | None = None

    # --- Voyage AI ---
    voyage_api_key: str | None = None
    voyage_url: str = "https://ai.mongodb.com/v1/embeddings"
    voyage_model: str = "voyage-4"
    voyage_embedding_dim: int = 1024

    @property
    def embedding_dim(self) -> int:
        """Vector size of the active embedding model; the DB column must match it."""
        if self.embedding_provider == "voyage":
            return self.voyage_embedding_dim
        return self.ollama_embedding_dim

    # --- Retrieval ---
    policies_dir: Path = PROJECT_ROOT / "data" / "policies"
    top_k: int = 4
    # Below this cosine similarity we answer "I don't know" without calling the LLM.
    # Scores are not comparable across embedding models: recalibrate after switching.
    # Uncalibrated guess for now; Phase 2 evals will tune it.
    min_similarity: float = 0.25
    # Phase 8. vector = embeddings only; hybrid = vector + Postgres full-text search, fused
    # with Reciprocal Rank Fusion; hybrid_rerank = hybrid, then a local cross-encoder
    # reorders the candidates (needs `pip install -e ".[rerank]"`).
    retrieval_mode: Literal["vector", "hybrid", "hybrid_rerank"] = "vector"
    retrieval_candidates: int = 20  # how many each search returns before fusing / reranking
    rrf_k: int = 60  # the usual RRF constant: higher = top ranks matter less
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # fastembed, 80 MB, Apache-2.0

    # --- Agent (Phase 4) ---
    agent_max_steps: int = 5  # max LLM calls per customer message
    agent_memory_turns: int = 10  # how many previous user turns are sent back to the model

    # --- Production (Phase 5) ---
    # Easy questions go to the small model (see app/agent/router.py).
    routing_enabled: bool = True
    # A question counts as easy only if its best policy match is at least this similar.
    # Uncalibrated guess; check it against the similarities `app.cli ask` prints.
    route_min_similarity: float = 0.6
    # USD per million tokens (input, output), from anthropic.com/pricing in December 2026.
    # Check before trusting cost numbers. Ollama models are local and cost 0. A model that
    # is in neither gets no cost (shown as unknown, never guessed).
    model_prices: dict[str, tuple[float, float]] = {
        "claude-opus-5-5": (4.00, 20.00),
        "claude-sonnet-5-5": (2.00, 10.00),
        "claude-haiku-5-5": (0.10, 0.50),  # up to 100K-token prompts; more costs 5x
    }

    # --- Logins (Phase 6) ---
    # Demo accounts, created by `app.cli setup` / `seed` (app/auth.py). Local demo defaults:
    # set your own in .env before showing this to anyone.
    demo_admin_password: str = "demo-admin"
    demo_customer_password: str = "demo-customer"
    session_ttl_hours: int = 8
    evals_results_dir: Path = PROJECT_ROOT / "evals" / "results"  # read by the admin Evals page

    # --- MCP (Phase 7) ---
    # How the agent runs its tools: in-process, or through the MCP server over stdio
    # (one server process per customer, started on first use).
    agent_tools: Literal["direct", "mcp"] = "direct"
    # The customer an MCP server process acts for. Set in its launch config (e.g. .mcp.json),
    # never by the model.
    mcp_customer_id: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
