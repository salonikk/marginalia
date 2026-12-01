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


class FakeLLM:
    """Returns scripted replies in order and records every call. An exception reply is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages, schema=None, max_tokens=2000, tools=None):
        from marginalia.llm import LLMResponse

        # Copy the list: the caller keeps appending to it after the call.
        self.calls.append(
            {"system": system, "messages": list(messages), "schema": schema, "tools": tools}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(
            text=reply, model="fake", input_tokens=100, output_tokens=20, stop_reason="end_turn"
        )
