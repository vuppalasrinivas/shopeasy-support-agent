"""Chunk -> embed -> store. Safe to run repeatedly.

A chunk is re-embedded only when its text or the embedding model changed, and chunks
whose section was removed from the documents are deleted, so the table always mirrors
data/policies/.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from app.rag.chunking import load_chunks
from app.rag.embeddings import Embedder


@dataclass
class IngestReport:
    total: int
    embedded: int
    unchanged: int
    deleted: int


def ingest(conn: psycopg.Connection, embedder: Embedder, policies_dir: Path) -> IngestReport:
    chunks = load_chunks(policies_dir)
    existing = {
        row[0]: (row[1], row[2])
        for row in conn.execute("SELECT id, content_hash, embedding_model FROM chunks")
    }

    to_embed = [c for c in chunks if existing.get(c.id) != (c.content_hash, embedder.model)]
    vectors = embedder.embed_documents([c.content for c in to_embed]) if to_embed else []
    stale_ids = set(existing) - {c.id for c in chunks}

    with conn.transaction():
        for chunk, vector in zip(to_embed, vectors, strict=True):
            conn.execute(
                """
                INSERT INTO chunks (id, doc_id, doc_title, section, content, content_hash,
                                    embedding_model, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id, doc_title = EXCLUDED.doc_title,
                    section = EXCLUDED.section, content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    embedding_model = EXCLUDED.embedding_model, embedding = EXCLUDED.embedding
                """,
                (chunk.id, chunk.doc_id, chunk.doc_title, chunk.section, chunk.content,
                 chunk.content_hash, embedder.model, np.array(vector)),
            )
        if stale_ids:
            conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (list(stale_ids),))

    return IngestReport(
        total=len(chunks),
        embedded=len(to_embed),
        unchanged=len(chunks) - len(to_embed),
        deleted=len(stale_ids),
    )
