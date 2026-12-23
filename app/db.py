"""Postgres connection helpers."""

import psycopg
from pgvector.psycopg import register_vector

from app.config import PROJECT_ROOT

SCHEMA_PATH = PROJECT_ROOT / "db" / "schema.sql"
STORE_SCHEMA_PATH = PROJECT_ROOT / "db" / "store_schema.sql"


class SchemaMismatch(RuntimeError):
    pass


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, autocommit=True)
    # The vector type must exist before psycopg can register an adapter for it.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, embedding_dim: int, rebuild: bool = False) -> None:
    if rebuild:
        conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(SCHEMA_PATH.read_text().format(dim=embedding_dim))

    # CREATE TABLE IF NOT EXISTS keeps an old table as it is, so check its vector size.
    # For a vector column, atttypmod holds the dimension.
    existing_dim = conn.execute(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]
    if existing_dim != embedding_dim:
        raise SchemaMismatch(
            f"chunks.embedding has {existing_dim} dimensions but the embedding model "
            f"produces {embedding_dim}. Run: python -m app.cli ingest --rebuild"
        )


def init_store_schema(conn: psycopg.Connection) -> None:
    conn.execute(STORE_SCHEMA_PATH.read_text())
