from marginalia.ingest.markdown import chunk_markdown

NESTED = """# Deep Work

Intro paragraph.

## Rules

Work deeply.

### Rule 1

Embrace boredom.

## Notes

Some notes.
"""


def test_heading_path_follows_nesting():
    chunks = chunk_markdown(NESTED, source="reading/deep-work.md")

    assert [c.heading_path for c in chunks] == [
        ("Deep Work",),
        ("Deep Work", "Rules"),
        ("Deep Work", "Rules", "Rule 1"),
        ("Deep Work", "Notes"),
    ]
    assert [c.text for c in chunks] == [
        "Intro paragraph.",
        "Work deeply.",
        "Embrace boredom.",
        "Some notes.",
    ]


def test_metadata_fields():
    chunks = chunk_markdown(NESTED, source="reading/deep-work.md")

    assert [c.id for c in chunks] == [f"reading/deep-work.md#{i}" for i in range(4)]
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3]
    assert all(c.source == "reading/deep-work.md" for c in chunks)
    assert all(c.doc_type == "markdown" for c in chunks)
    assert all(c.page is None for c in chunks)


def test_title_is_first_h1():
    chunks = chunk_markdown(NESTED, source="reading/deep-work.md")

    assert all(c.title == "Deep Work" for c in chunks)


def test_title_falls_back_to_file_name_without_extension():
    chunks = chunk_markdown("## Section\n\nBody.\n", source="journal/2026-11-01.md")

    assert chunks[0].title == "2026-11-01"


def test_heading_without_body_makes_no_chunk():
    chunks = chunk_markdown("# Title\n\n## Empty\n\n## Full\n\nBody.\n", source="a.md")

    assert [c.heading_path for c in chunks] == [("Title", "Full")]


def test_text_before_first_heading_has_empty_heading_path():
    chunks = chunk_markdown("Loose thought.\n\n# Later\n\nMore.\n", source="a.md")

    assert chunks[0].heading_path == ()
    assert chunks[0].text == "Loose thought."


def test_hash_inside_code_block_is_not_a_heading():
    text = "# Setup\n\n```bash\n# install deps\npip install x\n```\n"

    chunks = chunk_markdown(text, source="a.md")

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Setup",)
    assert "# install deps" in chunks[0].text


def test_short_section_stays_one_chunk():
    chunks = chunk_markdown("# A\n\nOne.\n\nTwo.\n", source="a.md", max_chars=100)

    assert [c.text for c in chunks] == ["One.\n\nTwo."]


def test_long_section_packs_paragraphs_up_to_limit():
    para = "x" * 10
    text = f"# A\n\n{para}\n\n{para}\n\n{para}\n"

    chunks = chunk_markdown(text, source="a.md", max_chars=25)

    assert [c.text for c in chunks] == [f"{para}\n\n{para}", para]
    assert all(c.heading_path == ("A",) for c in chunks)


def test_oversized_paragraph_splits_between_words():
    words = " ".join(f"word{i}" for i in range(20))

    chunks = chunk_markdown(f"# A\n\n{words}\n", source="a.md", max_chars=30)

    assert len(chunks) > 1
    assert all(len(c.text) <= 30 for c in chunks)
    assert " ".join(c.text for c in chunks) == words


def test_ordinals_continue_across_split_pieces():
    para = "x" * 10
    text = f"# A\n\n{para}\n\n{para}\n\n## B\n\nEnd.\n"

    chunks = chunk_markdown(text, source="a.md", max_chars=15)

    assert [c.ordinal for c in chunks] == [0, 1, 2]
    assert [c.id for c in chunks] == ["a.md#0", "a.md#1", "a.md#2"]
    assert chunks[2].heading_path == ("A", "B")


def test_bom_closing_hashes_and_tilde_fences():
    text = "\ufeff# Title ##\n\n~~~\n# not a heading\n~~~\n"

    chunks = chunk_markdown(text, source="a.md")

    assert chunks[0].title == "Title"
    assert chunks[0].heading_path == ("Title",)
    assert "# not a heading" in chunks[0].text


def test_hashtags_and_seven_hashes_are_body_text():
    chunks = chunk_markdown("# T\n\n#idea\n####### seven\n", source="a.md")

    assert chunks[0].text == "#idea\n####### seven"


def test_other_fence_marker_inside_code_block_does_not_close_it():
    text = "# T\n\n```\n~~~\n# not a heading\n```\nafter\n"

    chunks = chunk_markdown(text, source="a.md")

    assert [c.heading_path for c in chunks] == [("T",)]


def test_skipped_heading_levels_nest_by_level():
    text = "## A\n\nx\n\n## B\n\ny\n\n#### Deep\n\nz\n\n### Mid\n\nw\n"

    chunks = chunk_markdown(text, source="a.md")

    assert [c.heading_path for c in chunks] == [("A",), ("B",), ("B", "Deep"), ("B", "Mid")]
