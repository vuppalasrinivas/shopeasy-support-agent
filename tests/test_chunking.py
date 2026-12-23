import pytest

from app.config import PROJECT_ROOT
from app.rag.chunking import chunk_markdown, load_chunks

POLICIES = PROJECT_ROOT / "data" / "policies"

DOC = """# Refund Policy

Intro text before any section.

## Eligibility
Items can be refunded within 30 days.

## Exceptions
Electronics: 15 days.

## Empty Section
"""


def test_one_chunk_per_section_with_title_prefix():
    chunks = chunk_markdown("refunds", DOC)

    assert [c.section for c in chunks] == ["Overview", "Eligibility", "Exceptions"]
    assert [c.id for c in chunks] == ["refunds#overview", "refunds#eligibility", "refunds#exceptions"]
    assert chunks[2].content == "Refund Policy - Exceptions\n\nElectronics: 15 days."
    assert all(c.doc_title == "Refund Policy" for c in chunks)


def test_empty_sections_are_dropped():
    assert "refunds#empty-section" not in {c.id for c in chunk_markdown("refunds", DOC)}


def test_hash_changes_only_when_content_changes():
    a = chunk_markdown("refunds", DOC)[1]
    b = chunk_markdown("refunds", DOC)[1]
    c = chunk_markdown("refunds", DOC.replace("30 days", "45 days"))[1]
    assert a.content_hash == b.content_hash
    assert a.content_hash != c.content_hash


def test_missing_title_raises():
    with pytest.raises(ValueError, match="missing"):
        chunk_markdown("bad", "## Section\nbody")


def test_duplicate_section_names_raise():
    with pytest.raises(ValueError, match="same chunk id"):
        chunk_markdown("dup", "# T\n## A\nx\n## A\ny")


def test_real_policy_documents():
    chunks = load_chunks(POLICIES)
    doc_ids = {c.doc_id for c in chunks}

    assert len(doc_ids) == 10
    assert len({c.id for c in chunks}) == len(chunks)  # ids unique across all docs
    for doc_id in doc_ids:
        assert sum(c.doc_id == doc_id for c in chunks) >= 3
    assert all(len(c.content) < 2000 for c in chunks)  # each chunk stays small
