import pytest

from db_helpers import TEST_DATABASE_URL
from fakes import FakeEmbedder
from marginalia import cli, config
from marginalia.embed import EmbedderError


@pytest.fixture
def cli_db(empty_db, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(cli, "make_embedder", FakeEmbedder)
    return empty_db


def test_db_init_reports_ready(cli_db, capsys):
    assert cli.main(["db", "init"]) == 0
    assert capsys.readouterr().out.strip() == "Database ready: chunks.embedding is vector(384)"


def test_index_prints_chunk_and_file_counts(cli_db, tmp_path, capsys):
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## B\n\nTwo.\n")
    (tmp_path / "b.html").write_text("<p>Three.</p>")
    cli.main(["db", "init"])
    capsys.readouterr()

    assert cli.main(["index", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "Indexed 3 chunks from 2 files"


def test_index_empty_folder_says_index_unchanged(cli_db, tmp_path, capsys):
    cli.main(["db", "init"])
    capsys.readouterr()

    assert cli.main(["index", str(tmp_path)]) == 0
    assert "index unchanged" in capsys.readouterr().out


def test_index_before_init_exits_with_instructions(cli_db, tmp_path, capsys):
    assert cli.main(["index", str(tmp_path)]) == 1
    assert "marginalia db init" in capsys.readouterr().err


def test_index_missing_folder_exits_with_usage_error(cli_db, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["index", str(tmp_path / "nope")])
    assert exc.value.code == 2
    assert "not a folder" in capsys.readouterr().err


def test_unreachable_database_exits_with_instructions(monkeypatch, capsys):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://nobody@localhost:1/nothing")
    monkeypatch.setattr(cli, "make_embedder", FakeEmbedder)

    assert cli.main(["db", "init"]) == 1
    assert "docker compose up -d" in capsys.readouterr().err


def test_index_with_a_different_model_dimension_exits_with_instructions(
    cli_db, tmp_path, monkeypatch, capsys
):
    cli.main(["db", "init"])
    monkeypatch.setattr(cli, "make_embedder", lambda: FakeEmbedder(dim=768))

    assert cli.main(["index", str(tmp_path)]) == 1
    assert "384-dimension model" in capsys.readouterr().err


def test_model_that_cannot_load_exits_with_instructions(cli_db, tmp_path, monkeypatch, capsys):
    def no_model():
        raise EmbedderError("Could not load embedding model x.")

    monkeypatch.setattr(cli, "make_embedder", no_model)

    assert cli.main(["db", "init"]) == 1
    assert "Could not load embedding model" in capsys.readouterr().err
