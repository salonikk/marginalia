import logging
from pathlib import Path

from pdf_helpers import make_pdf

from marginalia.ingest.folder import ingest_folder


def write(root: Path, rel: str, content: str | bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def test_ingests_each_supported_type_with_relative_sources(tmp_path):
    write(tmp_path, "journal/day.md", "# Day\n\nWrote notes.\n")
    write(tmp_path, "articles/post.html", "<article><h1>Post</h1><p>Read this.</p></article>")
    write(tmp_path, "papers/paper.pdf", make_pdf([["A finding."]]))

    chunks = ingest_folder(tmp_path)

    assert [(c.source, c.doc_type, c.text) for c in chunks] == [
        ("articles/post.html", "html", "Read this."),
        ("journal/day.md", "markdown", "Wrote notes."),
        ("papers/paper.pdf", "pdf", "A finding."),
    ]


def test_extensions_are_case_insensitive_and_aliases_work(tmp_path):
    write(tmp_path, "a.MD", "Upper.")
    write(tmp_path, "b.markdown", "Long name.")
    write(tmp_path, "c.htm", "<p>Short name.</p>")

    chunks = ingest_folder(tmp_path)

    assert [c.doc_type for c in chunks] == ["markdown", "markdown", "html"]


def test_unsupported_and_hidden_files_are_skipped(tmp_path):
    write(tmp_path, "keep.md", "Kept.")
    write(tmp_path, "image.png", b"\x89PNG")
    write(tmp_path, ".hidden.md", "Hidden file.")
    write(tmp_path, ".obsidian/config.md", "Hidden folder.")

    chunks = ingest_folder(tmp_path)

    assert [c.source for c in chunks] == ["keep.md"]


def test_unreadable_file_is_skipped_with_warning(tmp_path, caplog):
    write(tmp_path, "broken.pdf", b"not a pdf")
    write(tmp_path, "good.md", "Fine.")

    with caplog.at_level(logging.WARNING):
        chunks = ingest_folder(tmp_path)

    assert [c.source for c in chunks] == ["good.md"]
    assert "broken.pdf" in caplog.text


def test_invalid_utf8_is_replaced_not_fatal(tmp_path):
    write(tmp_path, "latin.md", "caf\xe9".encode("latin-1"))

    chunks = ingest_folder(tmp_path)

    assert chunks[0].text == "caf�"


def test_max_chars_is_passed_to_loaders(tmp_path):
    write(tmp_path, "a.md", "x" * 10 + "\n\n" + "y" * 10)

    chunks = ingest_folder(tmp_path, max_chars=15)

    assert len(chunks) == 2


def test_samples_folder_ingests_every_file():
    samples = Path(__file__).parent.parent / "samples"

    chunks = ingest_folder(samples)

    assert len({c.source for c in chunks}) == 8
    assert {c.doc_type for c in chunks} == {"markdown", "html", "pdf"}


def test_any_loader_error_is_skipped_with_warning(tmp_path, caplog, monkeypatch):
    def broken(*args):
        raise ValueError("Non-Ascii85 digit found")

    monkeypatch.setattr("marginalia.ingest.folder.chunk_pdf", broken)
    write(tmp_path, "bad.pdf", b"%PDF")
    write(tmp_path, "good.md", "Fine.")

    with caplog.at_level(logging.WARNING):
        chunks = ingest_folder(tmp_path)

    assert [c.source for c in chunks] == ["good.md"]
    assert "bad.pdf" in caplog.text


def test_unreadable_subfolder_is_skipped_with_warning(tmp_path, caplog):
    write(tmp_path, "locked/secret.md", "Hidden.")
    write(tmp_path, "open.md", "Visible.")
    (tmp_path / "locked").chmod(0)

    try:
        with caplog.at_level(logging.WARNING):
            chunks = ingest_folder(tmp_path)
    finally:
        (tmp_path / "locked").chmod(0o755)

    assert [c.source for c in chunks] == ["open.md"]
    assert "locked" in caplog.text


def test_root_inside_hidden_folder_is_ingested(tmp_path):
    root = tmp_path / ".vault" / "notes"
    write(root, "a.md", "Inside.")

    assert [c.source for c in ingest_folder(root)] == ["a.md"]
