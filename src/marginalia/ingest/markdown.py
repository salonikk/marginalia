import re
from pathlib import Path

from marginalia.ingest.chunking import (
    MAX_CHARS,
    Headings,
    Section,
    build_chunks,
    heading_path,
    push_heading,
)
from marginalia.models import Chunk

# Optional closing hashes, as in "## Setup ##", are not part of the heading.
HEADING = re.compile(r"(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
FENCES = ("```", "~~~")


def _parse(lines: list[str]) -> tuple[str | None, list[Section]]:
    """Return the first level-1 heading and the sections under each heading."""
    title: str | None = None
    sections: list[Section] = []
    headings: Headings = []
    body: list[str] = []
    fence: str | None = None  # the marker that opened the current code block
    for line in lines:
        if fence is None and line.startswith(FENCES):
            fence = line[:3]
        elif fence is not None and line.startswith(fence):
            fence = None
        m = None if fence else HEADING.match(line)
        if m:
            sections.append(Section(heading_path(headings), "\n".join(body)))
            body = []
            level, name = len(m.group(1)), m.group(2)
            if level == 1 and title is None:
                title = name
            headings = push_heading(headings, level, name)
        else:
            body.append(line)
    sections.append(Section(heading_path(headings), "\n".join(body)))
    return title, sections


def chunk_markdown(text: str, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    title, sections = _parse(text.removeprefix("\ufeff").splitlines())
    return build_chunks(sections, source, "markdown", title or Path(source).stem, max_chars)
