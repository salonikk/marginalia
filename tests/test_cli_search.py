import pytest

from marginalia import cli
from marginalia.models import Chunk
from marginalia.retrieval.hybrid import SearchHit


def no_model():
    raise AssertionError("model loaded")


@pytest.fixture
def indexed(cli_db, tmp_path, capsys):
    (tmp_path / "walks.md").write_text("# Walks\n\n## Leash\n\nStop when the leash goes tight.\n")
    (tmp_path / "vet.html").write_text("<title>Vet</title><p>Rabies shot booked.</p>")
    cli.main(["db", "init"])
    cli.main(["index", str(tmp_path)])
    capsys.readouterr()
    return cli_db


def test_vector_mode_prints_ranked_hits_with_location_and_preview(indexed, capsys):
    # The fake embedder gives identical text an identical vector.
    assert (
        cli.main(["search", "Stop when the leash goes tight.", "--mode", "vector", "-k", "1"]) == 0
    )

    assert capsys.readouterr().out.splitlines() == [
        "1  1.00  walks.md > Walks > Leash",
        "   Stop when the leash goes tight.",
    ]


def test_hybrid_is_the_default_and_shows_both_ranks(indexed, capsys):
    # walks.md is first for both methods: 1/61 + 1/61. vet.html matches no keyword: 1/62.
    assert cli.main(["search", "Stop when the leash goes tight."]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "1  0.0328  walks.md > Walks > Leash  [bm25 #1, vec #1]",
        "   Stop when the leash goes tight.",
        "2  0.0161  vet.html  [bm25 -, vec #2]",
        "   Rabies shot booked.",
    ]


@pytest.mark.parametrize(
    ("bm25_rank", "vector_rank", "shown"),
    [
        (1, None, "  [bm25 #1, vec -]"),
        (None, 3, "  [bm25 -, vec #3]"),
        (2, 1, "  [bm25 #2, vec #1]"),
    ],
)
def test_hybrid_ranks_show_a_dash_for_the_method_that_missed(bm25_rank, vector_rank, shown):
    chunk = Chunk(
        id="a#0",
        source="a.md",
        doc_type="markdown",
        title="A",
        heading_path=(),
        text="x",
        ordinal=0,
    )
    hit = SearchHit(chunk=chunk, score=0.01, bm25_rank=bm25_rank, vector_rank=vector_rank)
    assert cli._ranks(hit) == shown


def test_search_type_filter_shows_only_that_type(indexed, capsys):
    assert cli.main(["search", "Stop when the leash goes tight.", "--type", "html"]) == 0

    out = capsys.readouterr().out
    assert "vet.html" in out
    assert "walks.md" not in out


def test_search_prefix_filter_with_no_match_says_no_results(indexed, capsys):
    assert cli.main(["search", "leash", "--prefix", "papers/"]) == 0
    assert capsys.readouterr().out.strip() == "No results"


def test_search_prefix_outside_notes_folder_is_a_usage_error(indexed, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "leash", "--prefix", "../secrets/"])
    assert exc.value.code == 2
    assert "inside the notes folder" in capsys.readouterr().err


def test_search_k_must_be_positive(indexed, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "leash", "-k", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_search_before_init_exits_with_instructions(cli_db, capsys, mode, monkeypatch):
    monkeypatch.setattr(cli, "make_embedder", no_model)
    assert cli.main(["search", "leash", "--mode", mode]) == 1
    assert "marginalia db init" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_search_before_indexing_exits_with_instructions(cli_db, capsys, mode, monkeypatch):
    cli.main(["db", "init"])
    capsys.readouterr()
    monkeypatch.setattr(cli, "make_embedder", no_model)

    assert cli.main(["search", "leash", "--mode", mode]) == 1
    assert "marginalia index" in capsys.readouterr().err


def test_bm25_mode_ranks_the_exact_keyword_first(indexed, capsys):
    assert cli.main(["search", "rabies", "--mode", "bm25"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("1  ")
    assert lines[0].endswith("vet.html")
    assert len(lines) == 2


def test_bm25_mode_applies_filters(indexed, capsys):
    assert cli.main(["search", "rabies", "--mode", "bm25", "--type", "markdown"]) == 0
    assert capsys.readouterr().out.strip() == "No results"


def test_bm25_mode_with_no_letters_says_no_results(indexed, capsys):
    assert cli.main(["search", "???", "--mode", "bm25"]) == 0
    assert capsys.readouterr().out.strip() == "No results"


def test_bm25_mode_does_not_load_the_embedding_model(indexed, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_embedder", no_model)

    assert cli.main(["search", "rabies", "--mode", "bm25"]) == 0
