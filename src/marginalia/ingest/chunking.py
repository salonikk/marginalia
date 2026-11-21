import re
from typing import NamedTuple

from marginalia.models import Chunk, DocType

PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
# ~300-400 tokens. Switch to the embedding model's tokenizer in milestone 2.
MAX_CHARS = 1500


class Section(NamedTuple):
    heading_path: tuple[str, ...]
    text: str
    page: int | None = None


Headings = list[tuple[int, str]]  # (level, name), levels strictly increasing


def push_heading(headings: Headings, level: int, name: str) -> Headings:
    """Close headings at this level or deeper, then open the new one."""
    return [h for h in headings if h[0] < level] + [(level, name)]


def heading_path(headings: Headings) -> tuple[str, ...]:
    return tuple(name for _, name in headings)


def _pack(parts: list[str], sep: str, max_chars: int) -> list[str]:
    """Greedily join parts with sep into pieces of at most max_chars."""
    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            pieces.append(current)
            current = part
    if current:
        pieces.append(current)
    return pieces


def _split(text: str, max_chars: int) -> list[str]:
    """Split text at paragraph breaks, then at spaces for oversized paragraphs."""
    paragraphs: list[str] = []
    for para in PARAGRAPH_BREAK.split(text):
        if len(para) <= max_chars:
            paragraphs.append(para)
        else:
            paragraphs.extend(_pack(para.split(" "), " ", max_chars))
    return _pack(paragraphs, "\n\n", max_chars)


def build_chunks(
    sections: list[Section],
    source: str,
    doc_type: DocType,
    title: str,
    max_chars: int = MAX_CHARS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        text = section.text.strip()
        if not text:
            continue
        for piece in _split(text, max_chars):
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{source}#{ordinal}",
                    source=source,
                    doc_type=doc_type,
                    title=title,
                    heading_path=section.heading_path,
                    text=piece,
                    ordinal=ordinal,
                    page=section.page,
                )
            )
    return chunks
