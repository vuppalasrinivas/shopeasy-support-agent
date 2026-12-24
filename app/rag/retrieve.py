"""Policy search: vector, hybrid (vector + full-text), and hybrid + reranking.

`<=>` is pgvector's cosine distance, so similarity = 1 - distance. With ~40 rows an exact
scan is fast and always correct; an approximate index (HNSW) only pays off at much larger
sizes.

Phase 8 adds Postgres full-text search, fuses the two rankings with Reciprocal Rank Fusion
(no score tuning needed), and can rerank the fused candidates with a cross-encoder.
RETRIEVAL_MODE picks one. Every chunk keeps its cosine similarity, so the "I don't know"
threshold means the same thing in every mode.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import psycopg

from app.config import Settings
from app.rag.rerank import Reranker, load_reranker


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


def keyword_search(conn: psycopg.Connection, query: str, query_vector: list[float],
                   top_k: int) -> list[RetrievedChunk]:
    """Full-text search. Any query word may match (OR), ranked by ts_rank_cd, because
    customers ask in sentences and requiring every word (AND) would match almost nothing."""
    vec = np.array(query_vector)
    rows = conn.execute(
        """
        WITH q AS (SELECT replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery AS tsq)
        SELECT id, doc_title, section, content, 1 - (embedding <=> %s) AS similarity
        FROM chunks, q
        WHERE search_tsv @@ q.tsq
        ORDER BY ts_rank_cd(search_tsv, q.tsq) DESC, id
        LIMIT %s
        """,
        (query, vec, top_k),
    ).fetchall()
    return [RetrievedChunk(*row[:4], similarity=float(row[4])) for row in rows]


def rrf(rankings: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the rankings."""
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (k + rank)
            chunks[chunk.id] = chunk
    return [chunks[i] for i in sorted(scores, key=lambda i: (-scores[i], i))]


# (conn, question text, question vector, top_k) -> best chunks first
Retrieve = Callable[[psycopg.Connection, str, list[float], int], list[RetrievedChunk]]


def make_retriever(s: Settings, reranker: Reranker | None = None) -> Retrieve:
    def search(conn: psycopg.Connection, query: str, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        if s.retrieval_mode == "vector":
            return retrieve(conn, query_vector, top_k)
        n = max(top_k, s.retrieval_candidates)
        fused = rrf([retrieve(conn, query_vector, n), keyword_search(conn, query, query_vector, n)], s.rrf_k)
        if s.retrieval_mode == "hybrid" or not fused:
            return fused[:top_k]
        scores = (reranker or load_reranker(s.reranker_model)).rerank(query, [c.content for c in fused])
        order = sorted(range(len(fused)), key=lambda i: -scores[i])
        return [fused[i] for i in order[:top_k]]
    return search
