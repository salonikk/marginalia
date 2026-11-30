import pytest

from marginalia import cli


@pytest.fixture
def indexed(cli_db, tmp_path, capsys):
    (tmp_path / "walks.md").write_text("# Walks\n\n## Leash\n\nStop when the leash goes tight.\n")
    (tmp_path / "vet.html").write_text("<title>Vet</title><p>Rabies shot booked.</p>")
    cli.main(["db", "init"])
    cli.main(["index", str(tmp_path)])
    capsys.readouterr()
    return cli_db


def test_search_prints_ranked_hits_with_location_and_preview(indexed, capsys):
    # The fake embedder gives identical text an identical vector.
    assert cli.main(["search", "Stop when the leash goes tight.", "-k", "1"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "1  1.00  walks.md > Walks > Leash",
        "   Stop when the leash goes tight.",
    ]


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


def test_search_before_init_exits_with_instructions(cli_db, capsys):
    assert cli.main(["search", "leash"]) == 1
    assert "marginalia db init" in capsys.readouterr().err


def test_search_before_indexing_exits_with_instructions(cli_db, capsys):
    cli.main(["db", "init"])
    capsys.readouterr()

    assert cli.main(["search", "leash"]) == 1
    assert "marginalia index" in capsys.readouterr().err
