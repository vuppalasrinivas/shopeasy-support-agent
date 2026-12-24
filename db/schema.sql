CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,       -- stable id, e.g. "refunds#exceptions"
    doc_id          TEXT NOT NULL,          -- file name without .md
    doc_title       TEXT NOT NULL,
    section         TEXT NOT NULL,
    content         TEXT NOT NULL,          -- text that was embedded and is shown to the LLM
    content_hash    TEXT NOT NULL,          -- sha256 of content; skip re-embedding when unchanged
    embedding_model TEXT NOT NULL,          -- re-embed when the model changes
    embedding       vector({dim}) NOT NULL
);

-- Phase 8: full-text search for hybrid retrieval. The content already starts with the
-- document and section title, so it is the only column searched.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS search_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
CREATE INDEX IF NOT EXISTS chunks_search_tsv ON chunks USING GIN (search_tsv);
