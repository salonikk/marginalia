from marginalia.ingest.html import chunk_html

ARTICLE = """
<html>
<head><title>Deep Work | Some Blog</title><style>p { color: red; }</style></head>
<body>
<nav><a href="/">Home</a></nav>
<article>
  <h1>Deep Work</h1>
  <p>Intro   paragraph
     with a <a href="#">link</a> inside.</p>
  <h2>Rules</h2>
  <p>Work deeply.</p>
  <h3>Rule 1</h3>
  <p>Embrace boredom.</p>
  <h2>Notes</h2>
  <ul><li><p>First note.</p></li><li>Second note.</li></ul>
  <script>trackReader();</script>
</article>
<footer>Copyright 2026</footer>
</body>
</html>
"""


def test_heading_path_follows_nesting():
    chunks = chunk_html(ARTICLE, source="articles/deep-work.html")

    assert [c.heading_path for c in chunks] == [
        ("Deep Work",),
        ("Deep Work", "Rules"),
        ("Deep Work", "Rules", "Rule 1"),
        ("Deep Work", "Notes"),
    ]


def test_inline_tags_and_whitespace_are_collapsed():
    chunks = chunk_html(ARTICLE, source="a.html")

    assert chunks[0].text == "Intro paragraph with a link inside."


def test_list_items_are_separate_paragraphs_without_duplicates():
    chunks = chunk_html(ARTICLE, source="a.html")

    assert chunks[3].text == "First note.\n\nSecond note."


def test_scripts_styles_nav_and_footer_are_dropped():
    text = "\n".join(c.text for c in chunk_html(ARTICLE, source="a.html"))

    for unwanted in ["trackReader", "color: red", "Home", "Copyright"]:
        assert unwanted not in text


def test_only_article_content_is_used_when_present():
    html = "<body><div><p>Sidebar.</p></div><article><p>Body.</p></article></body>"

    chunks = chunk_html(html, source="a.html")

    assert [c.text for c in chunks] == ["Body."]


def test_metadata_fields():
    chunks = chunk_html(ARTICLE, source="articles/deep-work.html")

    assert [c.id for c in chunks] == [f"articles/deep-work.html#{i}" for i in range(4)]
    assert all(c.doc_type == "html" for c in chunks)
    assert all(c.title == "Deep Work" for c in chunks)


def test_title_falls_back_to_title_tag_then_file_name():
    with_tag = chunk_html("<title>Saved Page</title><p>Body.</p>", source="a.html")
    without = chunk_html("<p>Body.</p>", source="saved/page-1.html")

    assert with_tag[0].title == "Saved Page"
    assert without[0].title == "page-1"


def test_long_section_is_split():
    html = "<h1>A</h1>" + "".join(f"<p>{'x' * 10}</p>" for _ in range(3))

    chunks = chunk_html(html, source="a.html", max_chars=25)

    assert len(chunks) == 2
