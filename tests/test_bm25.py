from pathlib import Path

import pytest

from marginalia.ingest.folder import ingest_folder
from marginalia.models import Chunk
from marginalia.retrieval.bm25 import BM25Index

SAMPLES = Path(__file__).parent.parent / "samples"


def chunks(**texts: str) -> list[Chunk]:
    """One chunk per keyword argument: the name is the chunk id, the value its text."""
    return [
        Chunk(
            id=id,
            source=f"{id}.md",
            doc_type="markdown",
            title=id,
            heading_path=(),
            text=text,
            ordinal=0,
        )
        for id, text in texts.items()
    ]


def scores(hits) -> list[tuple[str, float]]:
    return [(chunk.id, round(score, 4)) for chunk, score in hits]


# Every chunk is 2 tokens long, so the length factor is 1 and only IDF varies.
ANIMALS = chunks(a="dhpp dog", b="dog cat", c="dog bird", d="dog fish")


def test_rare_term_scores_its_idf():
    # IDF = ln((4 - 1 + 0.5) / (1 + 0.5) + 1) = ln(3.333) = 1.2040
    assert scores(BM25Index(ANIMALS).search("dhpp", k=5)) == [("a", 1.204)]


def test_term_in_every_chunk_scores_low_and_ties_break_by_id():
    # IDF = ln((4 - 4 + 0.5) / (4 + 0.5) + 1) = ln(1.111) = 0.1054
    # Built in reverse id order so a stable sort alone can't pass.
    assert scores(BM25Index(ANIMALS[::-1]).search("dog", k=5)) == [
        ("a", 0.1054),
        ("b", 0.1054),
        ("c", 0.1054),
        ("d", 0.1054),
    ]


def test_scores_add_up_across_query_terms():
    hits = scores(BM25Index(ANIMALS).search("DHPP dog", k=2))
    assert hits == [("a", 1.3093), ("b", 0.1054)]


def test_repeated_query_term_counts_each_time():
    # Each query token adds its term again, as in Lucene and rank_bm25: 2 * 1.2040
    assert scores(BM25Index(ANIMALS).search("dhpp dhpp", k=5)) == [("a", 2.4079)]


def test_term_frequency_saturates():
    # IDF("leash") = ln((3 - 2 + 0.5) / (2 + 0.5) + 1) = 0.4700
    # f = 2: 0.4700 * 2 * 2.5 / (2 + 1.5) = 0.6714, not double the f = 1 score
    index = BM25Index(chunks(a="leash leash", b="leash cat", c="cat cat"))
    assert scores(index.search("leash", k=5)) == [("a", 0.6714), ("b", 0.47)]


def test_shorter_chunk_scores_higher_for_the_same_count():
    # avgdl = 5/3. L(a) = 0.25 + 0.75 * 1 / (5/3) = 0.7, L(b) = 0.25 + 0.75 * 3 / (5/3) = 1.6
    index = BM25Index(chunks(a="leash", b="leash x x", c="y"))
    assert scores(index.search("leash", k=5)) == [("a", 0.5732), ("b", 0.3456)]


def test_b_zero_turns_off_length_normalization():
    index = BM25Index(chunks(a="leash", b="leash x x", c="y"), b=0)
    assert scores(index.search("leash", k=5)) == [("a", 0.47), ("b", 0.47)]


def test_k1_changes_how_fast_frequency_saturates():
    # k1 = 0 ignores frequency: f = 2 scores the same as f = 1.
    index = BM25Index(chunks(a="leash leash", b="leash cat", c="cat cat"), k1=0)
    assert scores(index.search("leash", k=5)) == [("a", 0.47), ("b", 0.47)]


def test_returns_at_most_k():
    assert len(BM25Index(ANIMALS).search("dog", k=2)) == 2


@pytest.mark.parametrize("query", ["???", "", "unicorn"])
def test_query_with_no_matching_tokens_returns_nothing(query):
    assert BM25Index(ANIMALS).search(query, k=5) == []


def test_empty_corpus_returns_nothing():
    assert BM25Index([]).search("dog", k=5) == []


def test_chunks_with_no_tokens_return_nothing():
    assert BM25Index(chunks(a="", b="??")).search("dog", k=5) == []


def test_returns_the_original_chunks():
    [(chunk, _)] = BM25Index(ANIMALS).search("dhpp", k=1)
    assert chunk is ANIMALS[0]


def test_rare_exact_term_ranks_the_right_sample_note_first():
    [(chunk, _)] = BM25Index(ingest_folder(SAMPLES)).search("DHPP", k=1)
    assert (chunk.source, chunk.heading_path[-1]) == ("notes/health/vet-visits.md", "Vaccines")
