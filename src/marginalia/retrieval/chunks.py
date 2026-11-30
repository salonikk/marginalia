import psycopg

from marginalia.models import Chunk
from marginalia.retrieval.filters import SearchFilters

COLUMNS = "id, source, doc_type, title, heading_path, text, ordinal, page"


def load_chunks(conn: psycopg.Connection, filters: SearchFilters) -> list[Chunk]:
    """Every chunk that passes the filters, ordered by id."""
    where, params = filters.to_sql()
    rows = conn.execute(f"SELECT {COLUMNS} FROM chunks WHERE {where} ORDER BY id", params)
    return [Chunk(**dict(zip(COLUMNS.split(", "), row, strict=True))) for row in rows]
