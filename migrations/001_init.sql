-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Papers table: one row per arXiv paper
CREATE TABLE IF NOT EXISTS papers (
    id            TEXT        PRIMARY KEY,             -- e.g. "2501.12345v1"
    title         TEXT        NOT NULL,
    authors       TEXT[]      NOT NULL,
    abstract      TEXT        NOT NULL,
    categories    TEXT[]      NOT NULL,                 -- e.g. {"cs.LG", "cs.AI"}
    published_at  TIMESTAMPTZ NOT NULL,
    url           TEXT        NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_papers_published  ON papers (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_papers_categories ON papers USING GIN (categories);

-- Chunks table: one row per embedded text chunk
-- NOTE: vector(384) must match EMBEDDING_DIM in .env (all-MiniLM-L6-v2 => 384)
CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL  PRIMARY KEY,
    paper_id      TEXT       NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index   INT        NOT NULL,
    content       TEXT       NOT NULL,
    embedding     vector(384) NOT NULL,
    token_count   INT        NOT NULL,
    UNIQUE (paper_id, chunk_index)
);

-- HNSW index for fast approximate-nearest-neighbor cosine search.
-- m = graph connectivity, ef_construction = build-time accuracy.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks (paper_id);
