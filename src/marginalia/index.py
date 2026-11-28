import logging
from pathlib import Path

import psycopg

from marginalia.embed import Embedder
from marginalia.ingest.folder import ingest_folder
from marginalia.models import Chunk

log = logging.getLogger(__name__)

INSERT = """
INSERT INTO chunks (id, source, doc_type, title, heading_path, text, ordinal, page, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def index_folder(conn: psycopg.Connection, root: Path, embedder: Embedder) -> list[Chunk]:
    """Replace the index with every chunk under root. An empty folder leaves it unchanged."""
    chunks = ingest_folder(root)
    if not chunks:
        return []
    for c in chunks:
        tokens = embedder.count_tokens(c.text)
        if tokens > embedder.max_tokens:
            log.warning(
                "%s has %d tokens. The embedder reads only the first %d.",
                c.id,
                tokens,
                embedder.max_tokens,
            )
    # Embed before the transaction so a model failure never touches the stored index.
    vectors = embedder.embed_documents([c.text for c in chunks])
    rows = [
        (c.id, c.source, c.doc_type, c.title, list(c.heading_path), c.text, c.ordinal, c.page, v)
        for c, v in zip(chunks, vectors, strict=True)
    ]
    with conn.transaction():
        conn.execute("DELETE FROM chunks")
        with conn.cursor() as cur:
            cur.executemany(INSERT, rows)
    return chunks
