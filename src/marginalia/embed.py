from typing import Protocol

import numpy as np

from marginalia import config

# bge models expect this prefix on queries but not on documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbedderError(Exception):
    """The embedding model could not be loaded."""


class Embedder(Protocol):
    dim: int
    max_tokens: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def count_tokens(self, text: str) -> int: ...


class SentenceTransformerEmbedder:
    """A local sentence-transformers model that returns unit-length vectors."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # slow import, so only when used

        try:
            self._model = SentenceTransformer(model_name)
        except OSError as e:
            raise EmbedderError(
                f"Could not load embedding model {model_name}. The first run downloads it,"
                " so it needs internet access."
            ) from e
        self.dim = self._model.get_embedding_dimension()
        self.max_tokens = self._model.max_seq_length

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return list(self._model.encode(texts, normalize_embeddings=True))

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(QUERY_PREFIX + text, normalize_embeddings=True)

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text)["input_ids"])
