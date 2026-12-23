"""End-to-end tests against real models.

    pytest -m ollama   # local Ollama server with the configured models pulled (free)
    pytest -m live     # Anthropic + Voyage APIs, needs keys in .env (costs a few cents)

Both ingest the real policy documents into the test database, then ask real questions.
"""

import httpx
import pytest

from app.config import PROJECT_ROOT, get_settings
from app.db import init_schema
from app.rag.answer import IDK_MESSAGE, RagService
from app.rag.ingest import ingest
from app.services import make_rag_service
from tests.conftest import TEST_DATABASE_URL

POLICIES = PROJECT_ROOT / "data" / "policies"


def build_service(db_conn, **providers) -> RagService:
    s = get_settings().model_copy(update={"database_url": TEST_DATABASE_URL, **providers})
    init_schema(db_conn, s.embedding_dim, rebuild=True)
    service = make_rag_service(s)
    ingest(db_conn, service.embedder, POLICIES)
    return service


def check_answers(service: RagService) -> None:
    answerable = service.ask("How many days do I have to return headphones?")
    assert answerable.outcome == "answered", answerable
    assert "15" in answerable.text
    assert any(c.chunk_id.startswith("refunds#") for c in answerable.citations)

    unanswerable = service.ask("Do you offer a student discount?")
    assert unanswerable.text == IDK_MESSAGE, unanswerable


def ollama_skip_reason() -> str | None:
    s = get_settings()
    try:
        tags = httpx.get(f"{s.ollama_url}/api/tags", timeout=5).json()
    except httpx.HTTPError as e:
        return f"Ollama not reachable at {s.ollama_url}: {e}"
    pulled = {m["name"] for m in tags.get("models", [])}
    missing = [n for n in (s.ollama_model, s.ollama_embedding_model)
               if n not in pulled and f"{n}:latest" not in pulled]
    return f"run `ollama pull` for: {', '.join(missing)}" if missing else None


@pytest.mark.ollama
def test_ollama_end_to_end(db_conn):
    if reason := ollama_skip_reason():
        pytest.skip(reason)
    check_answers(build_service(db_conn, llm_provider="ollama", embedding_provider="ollama"))


@pytest.mark.live
def test_anthropic_voyage_end_to_end(db_conn):
    s = get_settings()
    if not (s.anthropic_api_key and s.voyage_api_key):
        pytest.skip("ANTHROPIC_API_KEY and VOYAGE_API_KEY must be set in .env")
    check_answers(build_service(db_conn, llm_provider="anthropic", embedding_provider="voyage"))
