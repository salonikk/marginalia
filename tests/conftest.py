import os

import pytest

from db_helpers import TEST_DATABASE_URL
from marginalia.db import DatabaseError, connect, init_schema


@pytest.fixture
def empty_db():
    """A connection to the test database with no chunks table."""
    try:
        conn = connect(TEST_DATABASE_URL)
    except DatabaseError as e:
        if os.environ.get("MARGINALIA_REQUIRE_DB"):
            raise
        pytest.skip(str(e))
    conn.execute("DROP TABLE IF EXISTS chunks")
    yield conn
    conn.close()


@pytest.fixture
def db(empty_db):
    """A connection to the test database with an empty chunks table."""
    init_schema(empty_db, 384)
    return empty_db
