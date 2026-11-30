import numpy as np
import pytest

from marginalia.retrieval import hybrid
from marginalia.retrieval.filters import SearchFilters
from marginalia.retrieval.hybrid import hybrid_search

DIM = 384
NO_FILTERS = SearchFilters()


def unit(*weights: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(weights)] = weights
    return v / np.linalg.norm(v)


class QueryEmbedder:
    """Embeds every query as the same fixed vector."""

    dim = DIM

    def __init__(self, vector: np.ndarray):
        self.vector = vector

    def embed_query(self, text: str) -> np.ndarray:
        return self.vector


def add(conn, source: str, text: str, vector: np.ndarray, doc_type: str = "markdown") -> None:
    conn.execute(
        "INSERT INTO chunks (id, source, doc_type, title, heading_path, text, ordinal, page,"
        " embedding) VALUES (%s, %s, %s, 'T', %s, %s, 0, NULL, %s)",
        (f"{source}#0", source, doc_type, [], text, vector),
    )


@pytest.fixture
def notes(db):
    # BM25 for "rabies": keyword.md #1 (0.5785), both.md #2 (0.5296), meaning.md no match.
    # Vector for unit(1, 0): both.md #1, meaning.md #2, keyword.md #3.
    add(db, "both.md", "rabies shot", unit(1, 0))
    add(db, "keyword.md", "rabies rabies booster note", unit(0, 1))
    add(db, "meaning.md", "vaccine appointment", unit(1, 0.2))
    return db


def summary(hits) -> list[tuple[str, int | None, int | None, float]]:
    return [(h.chunk.source, h.bm25_rank, h.vector_rank, round(h.score, 5)) for h in hits]


def test_merges_both_rankings_with_rrf(notes):
    hits = hybrid_search(notes, QueryEmbedder(unit(1, 0)), "rabies", NO_FILTERS, k=5)

    # both: 1/62 + 1/61, keyword: 1/61 + 1/63, meaning: 1/62
    assert summary(hits) == [
        ("both.md", 2, 1, 0.03252),
        ("keyword.md", 1, 3, 0.03227),
        ("meaning.md", None, 2, 0.01613),
    ]


def test_result_found_by_only_one_method_still_appears(notes, monkeypatch):
    # With 2 candidates each, keyword.md is BM25-only: vector search returns both and meaning.
    monkeypatch.setattr(hybrid, "CANDIDATES", 2)

    hits = hybrid_search(notes, QueryEmbedder(unit(1, 0)), "rabies", NO_FILTERS, k=2)

    assert [(h.chunk.source, h.bm25_rank, h.vector_rank) for h in hits] == [
        ("both.md", 2, 1),
        ("keyword.md", 1, None),
    ]


def test_filters_apply_to_both_methods(notes):
    # Best match for both methods, but the wrong type.
    add(notes, "rabies.pdf", "rabies", unit(1, 0), doc_type="pdf")

    hits = hybrid_search(
        notes, QueryEmbedder(unit(1, 0)), "rabies", SearchFilters(doc_types=("markdown",)), k=5
    )

    assert "rabies.pdf" not in [h.chunk.source for h in hits]
    assert len(hits) == 3


def test_fuses_all_candidates_before_keeping_k(db):
    # #2 in both lists beats #1 in only one, so k=1 must still fuse the full candidate lists.
    # BM25 for "rabies": keyword.md #1, both.md #2. Vector: meaning.md #1, both.md #2,
    # fillers #3-#5, keyword.md #6. both: 2/62 = 0.0323, keyword: 1/61 + 1/66 = 0.0315.
    add(db, "keyword.md", "rabies rabies rabies", unit(0, 1))
    add(db, "meaning.md", "vaccine appointment", unit(1, 0))
    add(db, "both.md", "rabies shot today", unit(1, 0.3))
    for name in ("f1.md", "f2.md", "f3.md"):
        add(db, name, "walk", unit(0.5, 1))

    [hit] = hybrid_search(db, QueryEmbedder(unit(1, 0)), "rabies", NO_FILTERS, k=1)

    assert (hit.chunk.source, hit.bm25_rank, hit.vector_rank) == ("both.md", 2, 2)


def test_k_above_the_candidate_count_still_fills_k(notes, monkeypatch):
    # BM25 finds nothing for "???", so vector search alone must supply all k.
    monkeypatch.setattr(hybrid, "CANDIDATES", 2)

    hits = hybrid_search(notes, QueryEmbedder(unit(1, 0)), "???", NO_FILTERS, k=3)

    assert len(hits) == 3


def test_returns_at_most_k(notes):
    hits = hybrid_search(notes, QueryEmbedder(unit(1, 0)), "rabies", NO_FILTERS, k=2)
    assert [h.chunk.source for h in hits] == ["both.md", "keyword.md"]


def test_query_with_no_keywords_falls_back_to_vector_results(notes):
    hits = hybrid_search(notes, QueryEmbedder(unit(1, 0)), "???", NO_FILTERS, k=5)

    assert [(h.chunk.source, h.bm25_rank, h.vector_rank) for h in hits] == [
        ("both.md", None, 1),
        ("meaning.md", None, 2),
        ("keyword.md", None, 3),
    ]


def test_empty_index_returns_nothing(db):
    assert hybrid_search(db, QueryEmbedder(unit(1, 0)), "rabies", NO_FILTERS, k=5) == []
