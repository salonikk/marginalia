import numpy as np
import pytest

from marginalia.embed import SentenceTransformerEmbedder

VACCINES = "Core vaccines for dogs are rabies and DHPP."
LEASH = "When the leash goes tight, stop walking and wait."


@pytest.fixture(scope="module")
def embedder():
    return SentenceTransformerEmbedder()


def test_real_model_dimensions_and_token_limit(embedder):
    assert embedder.dim == 384
    assert embedder.max_tokens == 512


def test_vectors_are_normalized(embedder):
    vectors = embedder.embed_documents([VACCINES, LEASH]) + [embedder.embed_query("dogs")]
    for v in vectors:
        assert len(v) == 384
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


def test_query_finds_the_passage_with_the_same_meaning(embedder):
    vaccines, leash = embedder.embed_documents([VACCINES, LEASH])
    query = embedder.embed_query("what shots does my dog need")
    assert query @ vaccines > query @ leash


def test_query_uses_the_instruction_prefix(embedder):
    assert not np.allclose(embedder.embed_query(VACCINES), embedder.embed_documents([VACCINES])[0])


def test_count_tokens_includes_special_tokens(embedder):
    assert embedder.count_tokens("dog") == 3  # [CLS] dog [SEP]
