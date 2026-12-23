import os
import re
import zlib
from datetime import datetime, timezone

import numpy as np
import psycopg
import pytest

from app.config import Settings
from app.db import connect, init_schema, init_store_schema
from app.llm import LLMResult
from app.store.seed import seed

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://shopeasy:shopeasy@localhost:5433/shopeasy_test"
)
DIM = 1024
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)  # fixed clock for store data


class FakeEmbedder:
    """Deterministic bag-of-words embedding (hashing trick). No API calls.

    Texts that share words get similar vectors, which is enough to test the
    retrieval plumbing. It says nothing about real embedding quality.
    """

    def __init__(self, model: str = "fake-embed"):
        self.model = model
        self.documents_embedded = 0

    def _vector(self, text: str) -> list[float]:
        v = np.zeros(DIM)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                v[zlib.crc32(word.encode()) % DIM] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()

    def embed_documents(self, texts):
        self.documents_embedded += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """Returns a canned LLMResult and records what it was called with."""

    model = "fake-llm"

    def __init__(self, result: LLMResult):
        self.result = result
        self.calls = []

    def complete(self, system, user, schema=None):
        self.calls.append({"system": system, "user": user, "schema": schema})
        return self.result


@pytest.fixture
def settings():
    return Settings(_env_file=None, database_url=TEST_DATABASE_URL, ollama_embedding_dim=DIM)


@pytest.fixture
def db_conn():
    try:
        conn = connect(TEST_DATABASE_URL)
    except psycopg.OperationalError as e:
        pytest.skip(f"test database not reachable (run `docker compose up -d`): {e}")
    conn.execute("DROP TABLE IF EXISTS chunks")
    init_schema(conn, DIM)
    yield conn
    conn.close()


@pytest.fixture
def store(db_conn):
    """Store tables with the deterministic seed data, relative to NOW."""
    init_store_schema(db_conn)
    seed(db_conn, now=NOW)
    return db_conn
