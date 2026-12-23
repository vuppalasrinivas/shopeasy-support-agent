"""Nearest-neighbour search with pgvector.

`<=>` is pgvector's cosine distance, so similarity = 1 - distance. With ~40 rows an exact
scan is fast and always correct; an approximate index (HNSW) only pays off at much larger
sizes.
"""

from dataclasses import dataclass

import numpy as np
import psycopg


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    doc_title: str
    section: str
    content: str
    similarity: float

    @property
    def title(self) -> str:
        return f"{self.doc_title} - {self.section}"


def retrieve(conn: psycopg.Connection, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
    vec = np.array(query_vector)
    rows = conn.execute(
        """
        SELECT id, doc_title, section, content, 1 - (embedding <=> %s) AS similarity
        FROM chunks
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (vec, vec, top_k),
    ).fetchall()
    return [RetrievedChunk(*row[:4], similarity=float(row[4])) for row in rows]
