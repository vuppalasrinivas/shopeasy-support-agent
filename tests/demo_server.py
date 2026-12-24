"""Run the real API with the scripted model, for trying the web UI without Ollama and for
the README screenshots. Uses your dev database (DATABASE_URL) and resets its demo data.

    python -m tests.demo_server          # http://127.0.0.1:8000, then start the frontend

Everything is the real app (logins, permissions, agent loop, tools, memory, metrics)
except the model, which is tests/scripted.py, and retrieval, which matches words in the
policy files (data/policies) instead of embeddings. Replies are therefore canned: don't judge answer quality from it.
"""

import uvicorn

from app.agent.loop import Agent
from app.api import app
from app.auth import seed_users
from app.config import get_settings
from app.db import connect, init_store_schema
from app.metrics import MeteredLLM
from app.services import get_agent
from app.store.seed import seed
from app.rag.chunking import load_chunks
from tests.scripted import RuleBasedLLM, keyword_retriever


class PassThroughEmbedder:
    """No embedding model here: keyword_retriever matches the question text instead."""

    model = "keyword-match"

    def embed_query(self, text: str) -> str:
        return text


def main() -> None:
    s = get_settings()
    with connect(s.database_url) as conn:
        init_store_schema(conn)
        seed(conn)
        seed_users(conn, s)
    agent = Agent(s, PassThroughEmbedder(), MeteredLLM(RuleBasedLLM("scripted-large"), "large", s.model_prices),
                  lambda: connect(s.database_url),
                  small_llm=MeteredLLM(RuleBasedLLM("scripted-small"), "small", s.model_prices))
    agent.retrieve = keyword_retriever(load_chunks(s.policies_dir))
    app.dependency_overrides[get_agent] = lambda: agent
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
