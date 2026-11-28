import psycopg
import pytest

from db_helpers import TEST_DATABASE_URL
from marginalia.db import DatabaseError, check_schema, connect, embedding_dim, init_schema


def test_connect_to_unreachable_database_says_how_to_start_it():
    with pytest.raises(DatabaseError, match="docker compose up -d"):
        connect("postgresql://nobody:secret@localhost:1/nothing")


def test_connect_error_hides_the_password():
    with pytest.raises(DatabaseError) as exc:
        connect("postgresql://nobody:secret@localhost:1/nothing")
    assert "secret" not in str(exc.value)


def test_init_schema_creates_embedding_column_with_dimension(empty_db):
    init_schema(empty_db, 384)
    assert embedding_dim(empty_db) == 384


def test_init_schema_twice_is_harmless(empty_db):
    init_schema(empty_db, 384)
    init_schema(empty_db, 384)
    assert embedding_dim(empty_db) == 384


def test_init_schema_rejects_a_different_dimension(db):
    with pytest.raises(DatabaseError, match="vector\\(384\\)"):
        init_schema(db, 768)


def test_embedding_dim_is_none_before_init(empty_db):
    assert embedding_dim(empty_db) is None


def test_check_schema_before_init_says_to_run_db_init(empty_db):
    with pytest.raises(DatabaseError, match="marginalia db init"):
        check_schema(empty_db, 384)


def test_check_schema_rejects_a_different_dimension(db):
    with pytest.raises(DatabaseError, match="vector\\(384\\)"):
        check_schema(db, 768)


def test_check_schema_rejects_a_stale_table_and_says_how_to_rebuild(empty_db):
    empty_db.execute("CREATE TABLE chunks (embedding vector(3))")
    with pytest.raises(DatabaseError, match="docker compose down -v"):
        check_schema(empty_db, 384)


def test_connect_to_missing_database_names_it(empty_db):
    with pytest.raises(DatabaseError, match='"nope" does not exist'):
        connect(TEST_DATABASE_URL.rsplit("/", 1)[0] + "/nope")


def _insert(conn, doc_type="markdown", page=None):
    conn.execute(
        "INSERT INTO chunks (id, source, doc_type, title, heading_path, text, ordinal, page,"
        " embedding) VALUES ('a.md#0', 'a.md', %s, 'A', %s, 'Text.', 0, %s, %s)",
        (doc_type, ["A", "B"], page, [0.0] * 384),
    )


def test_chunks_table_round_trips_a_row(db):
    _insert(db, page=3)
    row = db.execute(
        "SELECT source, doc_type, title, heading_path, text, ordinal, page FROM chunks"
    )
    assert row.fetchone() == ("a.md", "markdown", "A", ["A", "B"], "Text.", 0, 3)


def test_chunks_table_rejects_unknown_doc_type(db):
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert(db, doc_type="docx")


def test_chunks_table_rejects_duplicate_ids(db):
    _insert(db)
    with pytest.raises(psycopg.errors.UniqueViolation):
        _insert(db)


@pytest.mark.parametrize(
    "column", ["source", "doc_type", "title", "heading_path", "text", "ordinal", "embedding"]
)
def test_chunks_table_requires_column(db, column):
    _insert(db)
    with pytest.raises(psycopg.errors.NotNullViolation):
        db.execute(f"UPDATE chunks SET {column} = NULL")
