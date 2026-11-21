import io

from reportlab.pdfgen import canvas

from marginalia.ingest.pdf import chunk_pdf


def make_pdf(pages: list[list[str]], title: str = "") -> bytes:
    """Build a PDF in memory. Each page is a list of lines."""
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.setTitle(title)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(72, 720 - i * 20, line)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def test_one_chunk_per_short_page_with_page_numbers():
    data = make_pdf([["Page one."], ["Page two."]])

    chunks = chunk_pdf(data, source="papers/a.pdf")

    assert [c.text for c in chunks] == ["Page one.", "Page two."]
    assert [c.page for c in chunks] == [1, 2]
    assert all(c.heading_path == () for c in chunks)


def test_line_breaks_are_collapsed_to_spaces():
    data = make_pdf([["Deep work is rare.", "It is valuable."]])

    chunks = chunk_pdf(data, source="a.pdf")

    assert chunks[0].text == "Deep work is rare. It is valuable."


def test_metadata_fields():
    data = make_pdf([["One."], ["Two."]])

    chunks = chunk_pdf(data, source="papers/a.pdf")

    assert [c.id for c in chunks] == ["papers/a.pdf#0", "papers/a.pdf#1"]
    assert all(c.doc_type == "pdf" for c in chunks)


def test_title_from_metadata_then_file_name():
    titled = chunk_pdf(make_pdf([["Body."]], title="My Paper"), source="a.pdf")
    untitled = chunk_pdf(make_pdf([["Body."]]), source="papers/attention.pdf")

    assert titled[0].title == "My Paper"
    assert untitled[0].title == "attention"


def test_blank_page_makes_no_chunk():
    data = make_pdf([["One."], [], ["Three."]])

    chunks = chunk_pdf(data, source="a.pdf")

    assert [c.page for c in chunks] == [1, 3]
    assert [c.ordinal for c in chunks] == [0, 1]


def test_long_page_splits_without_crossing_pages():
    words = [" ".join(f"word{i}" for i in range(j, j + 5)) for j in range(0, 20, 5)]
    data = make_pdf([words, ["Short."]])

    chunks = chunk_pdf(data, source="a.pdf", max_chars=40)

    assert all(len(c.text) <= 40 for c in chunks)
    assert {c.page for c in chunks[:-1]} == {1}
    assert chunks[-1].page == 2
    assert chunks[-1].text == "Short."


def test_page_without_text_layer_makes_no_chunk(monkeypatch):
    from pypdf import PageObject

    monkeypatch.setattr(PageObject, "extract_text", lambda self: None)

    assert chunk_pdf(make_pdf([["Hidden."]]), source="a.pdf") == []
