import logging

import numpy as np
import psycopg
import pytest

from fakes import FakeEmbedder
from marginalia.index import index_folder
from marginalia.ingest.folder import ingest_folder


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## B\n\nTwo.\n")
    (tmp_path / "b.html").write_text("<title>Bee</title><p>Three.</p>")
    return tmp_path


def _rows(conn):
    return conn.execute(
        "SELECT id, source, doc_type, title, heading_path, text, ordinal, page"
        " FROM chunks ORDER BY id"
    ).fetchall()


def test_index_stores_every_chunk_with_its_metadata(db, notes):
    indexed = index_folder(db, notes, FakeEmbedder())

    expected = [
        (c.id, c.source, c.doc_type, c.title, list(c.heading_path), c.text, c.ordinal, c.page)
        for c in sorted(ingest_folder(notes), key=lambda c: c.id)
    ]
    assert _rows(db) == expected
    assert len(indexed) == 3


def test_index_stores_each_chunks_embedding(db, notes):
    embedder = FakeEmbedder()
    index_folder(db, notes, embedder)

    text, embedding = db.execute(
        "SELECT text, embedding FROM chunks WHERE id = 'a.md#1'"
    ).fetchone()
    assert np.allclose(embedding.to_numpy(), embedder.vector(text))


def test_reindex_replaces_the_previous_index(db, notes):
    index_folder(db, notes, FakeEmbedder())
    (notes / "b.html").unlink()

    index_folder(db, notes, FakeEmbedder())

    assert {row[1] for row in _rows(db)} == {"a.md"}


class FailingEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise RuntimeError("model crashed")


def test_failed_embedding_leaves_the_previous_index(db, notes):
    index_folder(db, notes, FakeEmbedder())
    before = _rows(db)
    (notes / "c.md").write_text("# C\n\nFour.\n")

    with pytest.raises(RuntimeError):
        index_folder(db, notes, FailingEmbedder())

    assert _rows(db) == before


def test_failed_insert_leaves_the_previous_index(db, notes):
    index_folder(db, notes, FakeEmbedder())
    before = _rows(db)

    with pytest.raises(psycopg.errors.DataException):
        index_folder(db, notes, FakeEmbedder(dim=3))

    assert _rows(db) == before


def test_empty_folder_leaves_the_index_unchanged(db, notes, tmp_path_factory):
    index_folder(db, notes, FakeEmbedder())
    before = _rows(db)

    indexed = index_folder(db, tmp_path_factory.mktemp("empty"), FakeEmbedder())

    assert indexed == []
    assert _rows(db) == before


def test_chunk_over_token_limit_logs_a_warning(db, notes, caplog):
    with caplog.at_level(logging.WARNING):
        index_folder(db, notes, FakeEmbedder(max_tokens=0))

    assert "a.md#0" in caplog.text
    assert "tokens" in caplog.text
