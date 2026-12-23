"""Ingestion and retrieval against a real Postgres + pgvector, with a fake embedder."""

import shutil

import pytest

from app.config import PROJECT_ROOT
from app.db import SchemaMismatch, init_schema
from app.rag.chunking import load_chunks
from app.rag.ingest import ingest
from app.rag.retrieve import retrieve
from tests.conftest import FakeEmbedder

POLICIES = PROJECT_ROOT / "data" / "policies"


def count(conn):
    return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]


def test_ingest_stores_every_chunk(db_conn):
    embedder = FakeEmbedder()
    report = ingest(db_conn, embedder, POLICIES)

    expected = len(load_chunks(POLICIES))
    assert report.total == report.embedded == expected
    assert count(db_conn) == expected


def test_reingest_is_idempotent_and_skips_unchanged(db_conn):
    ingest(db_conn, FakeEmbedder(), POLICIES)
    embedder = FakeEmbedder()
    report = ingest(db_conn, embedder, POLICIES)

    assert report.embedded == 0
    assert embedder.documents_embedded == 0  # no paid API calls for unchanged text
    assert count(db_conn) == report.total


def test_edited_and_removed_sections_are_synced(db_conn, tmp_path):
    for name in ("refunds.md", "shipping.md"):
        shutil.copy(POLICIES / name, tmp_path / name)
    ingest(db_conn, FakeEmbedder(), tmp_path)

    refunds = tmp_path / "refunds.md"
    text = refunds.read_text().replace("30 days", "45 days")
    text = text[: text.index("## Partial refunds")]  # remove the last section
    refunds.write_text(text)
    report = ingest(db_conn, FakeEmbedder(), tmp_path)

    assert report.embedded == 1  # only "Eligibility" changed
    assert report.deleted == 1
    ids = {r[0] for r in db_conn.execute("SELECT id FROM chunks")}
    assert "refunds#partial-refunds" not in ids
    content = db_conn.execute("SELECT content FROM chunks WHERE id = 'refunds#eligibility'").fetchone()[0]
    assert "45 days" in content


def test_changing_embedding_model_reembeds_everything(db_conn):
    ingest(db_conn, FakeEmbedder("model-a"), POLICIES)
    report = ingest(db_conn, FakeEmbedder("model-b"), POLICIES)

    assert report.embedded == report.total
    models = {r[0] for r in db_conn.execute("SELECT DISTINCT embedding_model FROM chunks")}
    assert models == {"model-b"}


def test_dimension_mismatch_needs_rebuild(db_conn):
    # db_conn created the table with 1024 dimensions
    with pytest.raises(SchemaMismatch, match="--rebuild"):
        init_schema(db_conn, 768)

    init_schema(db_conn, 768, rebuild=True)
    dim = db_conn.execute(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]
    assert dim == 768


def test_retrieve_ranks_relevant_chunk_first(db_conn):
    embedder = FakeEmbedder()
    ingest(db_conn, embedder, POLICIES)

    results = retrieve(db_conn, embedder.embed_query("ShopEasy Pay in 4 interest-free payments"), top_k=4)

    assert len(results) == 4
    assert results[0].id == "payments#shopeasy-pay-in-4"
    sims = [r.similarity for r in results]
    assert sims == sorted(sims, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in sims)
