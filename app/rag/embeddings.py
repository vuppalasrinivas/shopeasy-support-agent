"""Embedding backends behind a small interface, so tests can swap in a fake.

Both backends embed queries and documents differently (an asymmetric setup), which
improves retrieval: a short question and a policy paragraph are different kinds of text.
"""

from typing import Protocol

import httpx

from app.config import Settings


class Embedder(Protocol):
    model: str  # stored with each vector, so a model change triggers re-embedding

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def check_dims(vectors: list[list[float]], dim: int, model: str) -> list[list[float]]:
    for v in vectors:
        if len(v) != dim:
            raise ValueError(f"{model} returned {len(v)} dimensions, config expects {dim}")
    return vectors


class OllamaEmbedder:
    """Calls Ollama's /api/embed endpoint. Queries and documents get different prefixes."""

    BATCH_SIZE = 32

    def __init__(self, model: str, dim: int, query_prefix: str, document_prefix: str,
                 http: httpx.Client):
        self.model = model
        self.dim = dim
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.http = http

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            response = self.http.post(
                "/api/embed", json={"model": self.model, "input": texts[i : i + self.BATCH_SIZE]}
            )
            response.raise_for_status()
            vectors.extend(response.json()["embeddings"])
        return check_dims(vectors, self.dim, self.model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


class VoyageEmbedder:
    """Calls the Voyage AI embeddings HTTP API directly (no SDK, to keep dependencies small)."""

    BATCH_SIZE = 128  # the API accepts up to 1,000 texts per request

    def __init__(self, model: str, dim: int, api_key: str | None, url: str, http: httpx.Client):
        self.model = model
        self.dim = dim
        self.api_key = api_key
        self.url = url
        self.http = http

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        vectors = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            response = self.http.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "input": texts[i : i + self.BATCH_SIZE],
                    "model": self.model,
                    "input_type": input_type,  # "query" and "document" get different prompts
                    "output_dimension": self.dim,
                },
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        return check_dims(vectors, self.dim, self.model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def make_embedder(s: Settings) -> Embedder:
    """The configured backend. Lives here, not in app/services.py, so the MCP server can
    build one without importing the LLM clients (which would slow its start-up)."""
    if s.embedding_provider == "voyage":
        return VoyageEmbedder(s.voyage_model, s.embedding_dim, s.voyage_api_key, s.voyage_url,
                              httpx.Client(timeout=60))
    return OllamaEmbedder(s.ollama_embedding_model, s.embedding_dim,
                          s.ollama_query_prefix, s.ollama_document_prefix,
                          httpx.Client(base_url=s.ollama_url, timeout=s.ollama_timeout_s))
