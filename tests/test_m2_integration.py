"""M2 end to end: db init, index samples, then search through the CLI in every mode."""

import os
from pathlib import Path

import pytest

from db_helpers import TEST_DATABASE_URL
from fakes import FakeEmbedder
from marginalia import cli, config
from marginalia.db import DatabaseError, connect

SAMPLES = Path(__file__).parent.parent / "samples"
CHUNKS = 29
MODES = ["hybrid", "bm25", "vector"]


@pytest.fixture(scope="module")
def samples_db():
    """The sample corpus indexed once with the fake embedder, shared by the module's tests."""
    try:
        connect(TEST_DATABASE_URL).close()
    except DatabaseError as e:
        if os.environ.get("MARGINALIA_REQUIRE_DB"):
            raise
        pytest.skip(str(e))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DATABASE_URL", TEST_DATABASE_URL)
        mp.setattr(cli, "make_embedder", FakeEmbedder)
        with connect(TEST_DATABASE_URL) as conn:
            conn.execute("DROP TABLE IF EXISTS chunks")
        assert cli.main(["db", "init"]) == 0
        assert cli.main(["index", str(SAMPLES)]) == 0
        yield


@pytest.fixture
def search(samples_db, capsys):
    """Runs a search and returns its result header lines."""

    def run(*args: str) -> list[str]:
        capsys.readouterr()
        assert cli.main(["search", *args]) == 0
        return capsys.readouterr().out.splitlines()[::2]

    return run


def location(line: str) -> str:
    """The source and heading path of a result header line."""
    return line.split("  ")[2]


def source(line: str) -> str:
    return location(line).split(" > ")[0]


def test_hybrid_shows_the_keyword_match_with_its_bm25_rank(search):
    lines = search("DHPP")

    assert any(
        location(line) == "notes/health/vet-visits.md > Vet Visits > Vaccines"
        and "[bm25 #1, " in line
        for line in lines
    )


def test_bm25_finds_a_number_that_appears_in_one_note(search):
    [line] = search("2027", "--mode", "bm25")
    assert source(line) == "notes/health/vet-visits.md"


@pytest.mark.parametrize("mode", MODES)
def test_type_filter_applies_in_every_mode(search, mode):
    lines = search("dogs walk", "--mode", mode, "--type", "pdf", "-k", "30")

    assert lines
    assert {source(line) for line in lines} == {"papers/dog-cognition.pdf"}


@pytest.mark.parametrize("mode", MODES)
def test_prefix_filter_applies_in_every_mode(search, mode):
    lines = search("dogs walk", "--mode", mode, "--prefix", "notes/training/", "-k", "30")

    assert lines
    assert all(source(line).startswith("notes/training/") for line in lines)


@pytest.mark.parametrize("mode", MODES)
def test_type_and_prefix_filters_combine(search, mode):
    lines = search(
        "dogs", "--mode", mode, "--type", "markdown", "--type", "pdf", "--prefix", "papers/"
    )
    assert {source(line) for line in lines} == {"papers/dog-cognition.pdf"}


@pytest.mark.parametrize("mode", MODES)
def test_type_and_prefix_that_match_different_files_give_no_results(search, mode):
    # The only HTML file is outside notes/.
    lines = search("puppy", "--mode", mode, "--type", "html", "--prefix", "notes/")
    assert lines == ["No results"]


@pytest.mark.parametrize(("mode", "k"), [(m, k) for m in ["hybrid", "vector"] for k in (3, 25)])
def test_k_is_honored_including_above_the_candidate_count(search, mode, k):
    assert len(search("dogs", "--mode", mode, "-k", str(k))) == k


@pytest.mark.parametrize("k", [3, 25])
def test_bm25_k_is_honored(search, k):
    # 27 of the 29 chunks contain one of these words.
    assert len(search("the a and", "--mode", "bm25", "-k", str(k))) == k


@pytest.mark.parametrize("mode", MODES)
def test_k_above_the_chunk_count_returns_every_match_once(search, mode):
    lines = search("dogs ???", "--mode", mode, "-k", "40")

    assert len(lines) == len(set(lines))
    if mode != "bm25":
        assert len(lines) == CHUNKS


def test_hybrid_query_without_letters_returns_vector_results_only(search):
    lines = search("???", "-k", "10")

    assert len(lines) == 10
    assert all(line.endswith(f"[bm25 -, vec #{rank}]") for rank, line in enumerate(lines, 1))


@pytest.mark.parametrize("mode", MODES)
def test_reindexing_gives_identical_results(search, capsys, mode):
    before = search("leash walking", "--mode", mode, "-k", "40")

    assert cli.main(["index", str(SAMPLES)]) == 0
    assert f"Indexed {CHUNKS} chunks from 8 files" in capsys.readouterr().out

    assert search("leash walking", "--mode", mode, "-k", "40") == before
