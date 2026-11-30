from collections import defaultdict


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion of ranked chunk id lists, best first, ties broken by id.

    Each id scores the sum of 1 / (k + rank) over the lists it appears in, with rank 1-based.
    """
    rrf_scores = defaultdict(float)
    for retriever_list in rankings:
        for rank, id in enumerate(retriever_list, start=1):
            rrf_scores[id] += 1 / (k + rank)
    sorted_rrfs = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
    return sorted_rrfs
