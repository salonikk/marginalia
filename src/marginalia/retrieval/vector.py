import psycopg

from marginalia.models import Chunk
from marginalia.retrieval.filters import SearchFilters

# Placeholders: {where} is the filter condition, %(query)s the query vector, %(k)s the limit.
# Columns: id, source, doc_type, title, heading_path, text, ordinal, page, distance.
SEARCH_SQL = """
WITH nearest AS MATERIALIZED (
    SELECT id, source, doc_type, title, heading_path, text, ordinal, page,
           embedding <=> %(query)s AS distance
    FROM chunks
    WHERE {where}
    ORDER BY distance
    LIMIT %(k)s
)
SELECT * FROM nearest ORDER BY distance
"""


def vector_search(
    conn: psycopg.Connection, query_vec, filters: SearchFilters, k: int
) -> list[tuple[Chunk, float]]:
    """The k chunks closest in meaning to query_vec, best first, with cosine similarity."""
    where, params = filters.to_sql()
    # SET LOCAL lasts only until the transaction ends.
    with conn.transaction():
        conn.execute("SET LOCAL hnsw.ef_search = 40")
        # Keep scanning the index until k rows pass the filters.
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(
            SEARCH_SQL.format(where=where), {**params, "query": query_vec, "k": k}
        ).fetchall()
    return [
        (
            Chunk(
                id=id,
                source=source,
                doc_type=doc_type,
                title=title,
                heading_path=heading_path,
                text=text,
                ordinal=ordinal,
                page=page,
            ),
            1 - distance,
        )
        for id, source, doc_type, title, heading_path, text, ordinal, page, distance in rows
    ]
