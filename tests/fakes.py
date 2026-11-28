import hashlib

import numpy as np


class FakeEmbedder:
    """Deterministic unit vectors derived from a hash of the text. Counts words as tokens."""

    def __init__(self, dim: int = 384, max_tokens: int = 512):
        self.dim = dim
        self.max_tokens = max_tokens

    def vector(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self.vector(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())
