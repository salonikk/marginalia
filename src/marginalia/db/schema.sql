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