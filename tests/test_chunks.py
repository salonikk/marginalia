from fakes import FakeEmbedder
from marginalia.index import index_folder
from marginalia.retrieval.chunks import load_chunks
from marginalia.retrieval.filters import SearchFilters


def test_loads_every_chunk_as_stored(db, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## B\n\nTwo.\n")
    indexed = index_folder(db, tmp_path, FakeEmbedder())

    assert load_chunks(db, SearchFilters()) == sorted(indexed, key=lambda c: c.id)


def test_applies_filters(db, tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("# A\n\nOne.\n")
    (tmp_path / "b.html").write_text("<p>Two.</p>")
    index_folder(db, tmp_path, FakeEmbedder())

    assert [c.source for c in load_chunks(db, SearchFilters(doc_types=("html",)))] == ["b.html"]
    assert [c.source for c in load_chunks(db, SearchFilters(source_prefix="notes"))] == [
        "notes/a.md"
    ]
