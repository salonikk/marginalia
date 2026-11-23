import pytest

from marginalia.cli import main


def test_ingest_prints_chunk_count_per_file_and_total(tmp_path, capsys):
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## B\n\nTwo.\n")
    (tmp_path / "b.html").write_text("<p>Three.</p>")

    exit_code = main(["ingest", str(tmp_path)])

    lines = capsys.readouterr().out.splitlines()
    assert exit_code == 0
    assert lines == ["2  a.md", "1  b.html", "3 chunks from 2 files"]


def test_ingest_empty_folder(tmp_path, capsys):
    assert main(["ingest", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == ["0 chunks from 0 files"]


def test_ingest_missing_folder_exits_with_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["ingest", str(tmp_path / "nope")])

    assert exc.value.code == 2
    assert "not a folder" in capsys.readouterr().err


def test_command_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])

    assert exc.value.code == 2
