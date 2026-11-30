import pytest

from marginalia.retrieval.fusion import rrf


def rounded(fused) -> list[tuple[str, float]]:
    return [(id, round(score, 5)) for id, score in fused]


def test_chunks_found_by_both_lists_rank_first():
    # A: 1/61 + 1/63, B: 1/62 + 1/61, C: 1/63, D: 1/62
    fused = rrf([["A", "B", "C"], ["B", "D", "A"]])
    assert rounded(fused) == [("B", 0.03252), ("A", 0.03227), ("D", 0.01613), ("C", 0.01587)]


def test_one_list_keeps_its_order():
    assert rounded(rrf([["x", "y"]])) == [("x", 0.01639), ("y", 0.01613)]


def test_k_controls_how_much_top_ranks_dominate():
    assert rrf([["a", "b"]], k=0) == [("a", 1.0), ("b", 0.5)]


def test_ties_break_by_id():
    # Both are rank 1 in one list: 1/61 each.
    assert [id for id, _ in rrf([["b"], ["a"]])] == ["a", "b"]


def test_works_for_more_than_two_lists():
    fused = rrf([["a", "b"], ["b"], ["b", "a"]])
    # a: 1/61 + 1/62, b: 1/62 + 1/61 + 1/61
    assert rounded(fused) == [("b", 0.04892), ("a", 0.03252)]


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_no_results_fuse_to_nothing(rankings):
    assert rrf(rankings) == []
