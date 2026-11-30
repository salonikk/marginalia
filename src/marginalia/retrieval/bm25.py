import math
from collections import Counter, defaultdict

from marginalia.models import Chunk
from marginalia.retrieval.tokenize import tokenize


class BM25Index:
    """Keyword search over chunk text with BM25 scoring."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.N = len(chunks)
        self.chunks = chunks
        self.inverted_index = {}
        self.b = b
        self.k1 = k1
        self.avg_chunk_length = 0
        self.chunk_lengths = [0] * self.N
        if self.N == 0:
            return
        for c in range(self.N):
            tokens = tokenize(chunks[c].text)
            chunk_length = len(tokens)
            self.chunk_lengths[c] = chunk_length
            self.avg_chunk_length += chunk_length
            # token -> {chunk position: count}
            token_counts = Counter(tokens)
            for t, count in token_counts.items():
                self.inverted_index.setdefault(t, {})[c] = count
        self.avg_chunk_length = self.avg_chunk_length / self.N

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The top k chunks by BM25 score, best first, ties broken by chunk id. Only chunks
        containing a query term are returned."""
        tokens = tokenize(query)
        scores = defaultdict(float)
        for token in tokens:
            if token in self.inverted_index:
                # idf = ln((N-n+0.5)/(n+0.5)+1)
                # N is number of chunks
                # n is number of chunks that contain the token
                token_dict = self.inverted_index[token]
                n = len(token_dict)
                idf = math.log((self.N - n + 0.5) / (n + 0.5) + 1)
                for c in token_dict:
                    L = 1 - self.b + (self.b * self.chunk_lengths[c] / self.avg_chunk_length)
                    # f is how often the token appears in chunk c
                    f = token_dict[c]
                    scores[c] += idf * f * (self.k1 + 1) / (f + self.k1 * L)
        top_k = sorted(scores.items(), key=lambda item: (-item[1], self.chunks[item[0]].id))[:k]
        return [(self.chunks[c], score) for c, score in top_k]
