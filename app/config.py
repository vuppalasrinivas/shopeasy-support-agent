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
    ollama_model: str = "qwen3.5:4b"
    ollama_num_ctx: int = 8192  # Ollama's default context is small; 4 chunks + rules need more
    ollama_timeout_s: float = 300  # CPU-only machines are slow
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    # Qwen3-Embedding expects an instruction on queries only (documents are embedded as-is).
    ollama_query_instruction: str = (
        "Instruct: Given a customer question, retrieve ShopEasy policy passages that answer it\n"
        "Query: "
    )

    # --- Anthropic ---
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "low"  # Opus 5.5 can't disable thinking; effort controls depth
    anthropic_max_tokens: int = 16000  # a ceiling, not a target; thinking counts toward it
    use_refusal_fallback: bool = True  # server-side fallback if a safety classifier declines

    # --- Voyage AI ---
    voyage_api_key: str | None = None
    voyage_url: str = "https://ai.mongodb.com/v1/embeddings"
    voyage_model: str = "voyage-4"

    # Must match the embedding model's output size. Both defaults produce 1024.
    embedding_dim: int = 1024

    # --- Retrieval ---
    policies_dir: Path = PROJECT_ROOT / "data" / "policies"
    top_k: int = 4
    # Below this cosine similarity we answer "I don't know" without calling the LLM.
    # Scores are not comparable across embedding models: recalibrate after switching.
    # Uncalibrated guess for now; Phase 2 evals will tune it.
    min_similarity: float = 0.25


@lru_cache
def get_settings() -> Settings:
    return Settings()
