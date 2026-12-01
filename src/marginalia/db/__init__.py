from importlib.resources import files

import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict

# Must match vector(384) in schema.sql.
SCHEMA_DIM = 384


class DatabaseError(Exception):
    """A database problem with a message the user can act on."""


def _where(url: str) -> str:
    parts = conninfo_to_dict(url)
    return f"{parts.get('host', 'localhost')}:{parts.get('port', 5432)}/{parts.get('dbname', '')}"


def connect(url: str) -> psycopg.Connection:
    """Open an autocommit connection, so `with conn.transaction()` is a real transaction."""
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as e:
        raise DatabaseError(_connect_error(url, str(e))) from e
    try:
        if _vector_installed(conn):
            register_vector(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _connect_error(url: str, error: str) -> str:
    if "FATAL:" not in error:
        return f"Postgres is not reachable at {_where(url)}. Run `docker compose up -d`."
    reason = error.split("FATAL:", 1)[1].strip()
    message = f"Postgres at {_where(url)} rejected the connection: {reason}."
    if "does not exist" in reason:
        message += " Recreate the databases with `docker compose down -v && docker compose up -d`."
    return message


def _vector_installed(conn: psycopg.Connection) -> bool:
    row = conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()
    return row is not None


def embedding_dim(conn: psycopg.Connection) -> int | None:
    """The dimension of chunks.embedding, or None if the table doesn't exist."""
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute"
        " WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
    ).fetchone()
    return row[0] if row else None


def _require_dim(conn: psycopg.Connection, dim: int) -> None:
    if dim != SCHEMA_DIM:
        raise DatabaseError(
            f"The embedding model gives {dim} dimensions but schema.sql stores"
            f" vector({SCHEMA_DIM}). Use a {SCHEMA_DIM}-dimension model."
        )
    stored = embedding_dim(conn)
    if stored != dim:
        raise DatabaseError(
            f"chunks.embedding is vector({stored}) but the embedding model gives {dim}"
            " dimensions. Run `docker compose down -v`, then `marginalia db init` and re-index."
        )


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    """Create the extension and tables if missing, then check the vector dimension."""
    conn.execute(files("marginalia.db").joinpath("schema.sql").read_text())
    register_vector(conn)
    _require_dim(conn, dim)


def check_schema(conn: psycopg.Connection, dim: int) -> None:
    """Fail with instructions unless `db init` has run with a model of this dimension."""
    if embedding_dim(conn) is None:
        raise DatabaseError("No chunks table. Run `marginalia db init` first.")
    _require_dim(conn, dim)


def require_runs(conn: psycopg.Connection) -> None:
    """Fail with instructions if the agent's run tables are missing, as in a database from M3."""
    if conn.execute("SELECT to_regclass('runs')").fetchone()[0] is None:
        raise DatabaseError("No runs table. Run `marginalia db init` to add it.")


def require_chunks(conn: psycopg.Connection) -> None:
    """Fail with instructions if nothing has been indexed yet."""
    if not conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0]:
        raise DatabaseError("No chunks indexed. Run `marginalia index <folder>`.")
