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