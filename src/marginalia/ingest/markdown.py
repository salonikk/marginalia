import re
from pathlib import Path

from marginalia.ingest.chunking import MAX_CHARS, Section, build_chunks
from marginalia.models import Chunk

HEADING = re.compile(r"(#{1,6})\s+(.*)")
FENCE = "```"


def _find_title(lines: list[str], source: str) -> str:
    in_code = False
    for line in lines:
        if line.startswith(FENCE):
            in_code = not in_code
            continue
        m = HEADING.match(line)
        if not in_code and m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return Path(source).stem


def _sections(lines: list[str]) -> list[Section]:
    sections: list[Section] = []
    headings: list[str] = []
    body: list[str] = []
    in_code = False
    for line in lines:
        if line.startswith(FENCE):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if m:
            sections.append(Section(tuple(headings), "\n".join(body)))
            body = []
            level = len(m.group(1))
            headings = headings[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    sections.append(Section(tuple(headings), "\n".join(body)))
    return sections


def chunk_markdown(text: str, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    lines = text.splitlines()
    title = _find_title(lines, source)
    return build_chunks(_sections(lines), source, "markdown", title, max_chars)
