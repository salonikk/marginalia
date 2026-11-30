"""M2 end to end with the real embedding model on the sample corpus."""

from pathlib import Path

import pytest

from marginalia import cli

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture(scope="module")
def real_embedder():
    from marginalia.embed import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder()


@pytest.fixture
def real_search(cli_db, real_embedder, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_embedder", lambda: real_embedder)
    cli.main(["db", "init"])
    cli.main(["index", str(SAMPLES)])

    def run(*args: str) -> list[str]:
        capsys.readouterr()
        assert cli.main(["search", *args]) == 0
        return capsys.readouterr().out.splitlines()[::2]

    return run


def test_real_model_hybrid_and_meaning_search(real_search):
    [dhpp] = real_search("DHPP", "-k", "1")
    assert dhpp.endswith("notes/health/vet-visits.md > Vet Visits > Vaccines  [bm25 #1, vec #1]")

    [stroll] = real_search("puppy tugs hard during strolls", "--mode", "vector", "-k", "1")
    assert stroll.split("  ")[2].split(" > ")[0] == "notes/training/leash-walking.md"
