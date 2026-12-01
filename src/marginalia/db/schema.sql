CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    doc_type TEXT NOT NULL CHECK (doc_type IN ('markdown', 'html', 'pdf')),
    title TEXT NOT NULL,
    heading_path TEXT[] NOT NULL,
    text TEXT NOT NULL,
    ordinal INT NOT NULL,
    page INT,
    embedding VECTOR(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
ON chunks
USING hnsw (embedding vector_cosine_ops) 
WITH (m=16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS chunks_doc_type
ON chunks (doc_type);

CREATE INDEX IF NOT EXISTS chunks_source_prefix
ON chunks (source text_pattern_ops);
CREATE TABLE IF NOT EXISTS runs (
    id BIGSERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    engine TEXT NOT NULL DEFAULT 'graph',
    status TEXT NOT NULL,
    input_tokens INT NOT NULL,
    output_tokens INT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS run_steps (
    run_id BIGINT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    ordinal INT NOT NULL,
    name TEXT NOT NULL,
    input JSONB NOT NULL,
    output JSONB NOT NULL,
    input_tokens INT NOT NULL,
    output_tokens INT NOT NULL,
    duration_ms INT NOT NULL,
    error TEXT,
    PRIMARY KEY (run_id, ordinal)
);
