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
    ollama_model: str = "llama3.2:1b"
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

    # --- Agent (Phase 4) ---
    agent_max_steps: int = 5  # max LLM calls per customer message
    agent_memory_turns: int = 10  # how many previous user turns are sent back to the model


@lru_cache
def get_settings() -> Settings:
    return Settings()
