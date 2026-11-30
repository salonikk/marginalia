from pathlib import Path

import numpy as np
import pytest

from marginalia.index import index_folder
from marginalia.retrieval.filters import SearchFilters
from marginalia.retrieval.vector import vector_search

DIM = 384
NO_FILTERS = SearchFilters()
SAMPLES = Path(__file__).parent.parent / "samples"


def unit(*weights: float) -> np.ndarray:
    """A unit vector whose first dimensions are the given weights."""
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(weights)] = weights
    return v / np.linalg.norm(v)


def add(conn, source: str, vector: np.ndarray, doc_type: str = "markdown") -> None:
    conn.execute(
        "INSERT INTO chunks (id, source, doc_type, title, heading_path, text, ordinal, page,"
        " embedding) VALUES (%s, %s, %s, 'T', %s, 'Text.', 0, NULL, %s)",
        (f"{source}#0", source, doc_type, ["T"], vector),
    )


def sources(hits) -> list[str]:
    return [chunk.source for chunk, _ in hits]


def test_nearest_chunk_comes_first_with_cosine_similarity(db):
    add(db, "same.md", unit(1, 0))
    add(db, "halfway.md", unit(1, 1))
    add(db, "unrelated.md", unit(0, 1))

    hits = vector_search(db, unit(1, 0), NO_FILTERS, k=3)

    assert sources(hits) == ["same.md", "halfway.md", "unrelated.md"]
    assert [round(score, 3) for _, score in hits] == [1.0, 0.707, 0.0]


def test_returns_full_chunks(db):
    add(db, "a.md", unit(1, 0))

    [(chunk, _)] = vector_search(db, unit(1, 0), NO_FILTERS, k=1)

    assert (chunk.id, chunk.doc_type, chunk.heading_path, chunk.page) == (
        "a.md#0",
        "markdown",
        ("T",),
        None,
    )


def test_returns_at_most_k(db):
    for i in range(5):
        add(db, f"{i}.md", unit(1, i))

    assert len(vector_search(db, unit(1, 0), NO_FILTERS, k=2)) == 2


def test_empty_index_returns_nothing(db):
    assert vector_search(db, unit(1, 0), NO_FILTERS, k=5) == []


def test_doc_type_filter_excludes_other_types(db):
    add(db, "close.md", unit(1, 0))
    add(db, "far.pdf", unit(0, 1), doc_type="pdf")
    add(db, "farther.html", unit(-1, 0), doc_type="html")

    hits = vector_search(db, unit(1, 0), SearchFilters(doc_types=("pdf", "html")), k=5)

    assert sources(hits) == ["far.pdf", "farther.html"]


def test_prefix_filter_keeps_only_that_folder(db):
    add(db, "notes/training/a.md", unit(1, 0))
    add(db, "notes/training-old/b.md", unit(1, 0))
    add(db, "notes/health/c.md", unit(1, 0))

    hits = vector_search(db, unit(1, 0), SearchFilters(source_prefix="notes/training/"), k=5)

    assert sources(hits) == ["notes/training/a.md"]


def test_prefix_without_slash_does_not_match_sibling_folders(db):
    add(db, "notes/training/a.md", unit(1, 0))
    add(db, "notes/training-old/b.md", unit(1, 0))

    hits = vector_search(db, unit(1, 0), SearchFilters(source_prefix="notes/training"), k=5)

    assert sources(hits) == ["notes/training/a.md"]


def test_like_wildcards_in_prefix_match_literally(db):
    add(db, "notes/100%_done/a.md", unit(1, 0))
    add(db, "notes/1000_done/b.md", unit(1, 0))
    add(db, "notes/100 percent-done/c.md", unit(1, 0))

    hits = vector_search(db, unit(1, 0), SearchFilters(source_prefix="notes/100%_done/"), k=5)

    assert sources(hits) == ["notes/100%_done/a.md"]


def test_quote_in_prefix_is_matched_as_text(db):
    add(db, "notes/o'brien/a.md", unit(1, 0))
    add(db, "notes/other/b.md", unit(1, 0))

    hits = vector_search(db, unit(1, 0), SearchFilters(source_prefix="notes/o'brien/"), k=5)

    assert sources(hits) == ["notes/o'brien/a.md"]


def test_selective_filter_through_hnsw_still_returns_k(db):
    # 1,000 chunks with 1% PDFs: without iterative scan, ef_search = 40 finds about 0.4 PDFs.
    rng = np.random.default_rng(0)
    with db.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (id, source, doc_type, title, heading_path, text, ordinal,"
            " embedding) VALUES (%s, %s, %s, 'T', '{}', 'Text.', 0, %s)",
            [
                (
                    f"{i}#0",
                    str(i),
                    "pdf" if i % 100 == 0 else "markdown",
                    unit(*rng.normal(size=DIM)),
                )
                for i in range(1000)
            ],
        )
    # Leave HNSW as the only usable path, so the test exercises filtered approximate search.
    for (name,) in db.execute(
        "SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"
        " AND indexdef NOT LIKE '%%hnsw%%' AND indexname <> 'chunks_pkey'"
    ).fetchall():
        db.execute(f"DROP INDEX {name}")
    db.execute("SET enable_seqscan = off")

    hits = vector_search(db, unit(*rng.normal(size=DIM)), SearchFilters(doc_types=("pdf",)), k=5)

    assert len(hits) == 5
    assert {chunk.doc_type for chunk, _ in hits} == {"pdf"}


def test_init_creates_the_search_indexes(db):
    definitions = [
        row[0] for row in db.execute("SELECT indexdef FROM pg_indexes WHERE tablename = 'chunks'")
    ]
    assert any("hnsw" in d and "vector_cosine_ops" in d for d in definitions)
    assert any("(doc_type)" in d for d in definitions)
    assert any("text_pattern_ops" in d for d in definitions)


def test_unfiltered_search_uses_the_hnsw_index(db):
    plan = db.execute(
        "EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 5", (unit(1, 0),)
    ).fetchall()
    assert "chunks_embedding_hnsw" in "\n".join(row[0] for row in plan)


@pytest.fixture(scope="module")
def real_embedder():
    from marginalia.embed import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder()


def test_finds_a_note_that_shares_no_words_with_the_query(db, real_embedder):
    index_folder(db, SAMPLES, real_embedder)
    query = "puppy tugs hard during strolls"

    hits = vector_search(db, real_embedder.embed_query(query), NO_FILTERS, k=1)

    assert sources(hits) == ["notes/training/leash-walking.md"]
