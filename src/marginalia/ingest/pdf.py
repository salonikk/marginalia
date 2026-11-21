import io
from pathlib import Path

from pypdf import PdfReader

from marginalia.ingest.chunking import MAX_CHARS, Section, build_chunks
from marginalia.models import Chunk


def chunk_pdf(data: bytes, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    reader = PdfReader(io.BytesIO(data))
    title = (reader.metadata and reader.metadata.title) or Path(source).stem
    # PDF text has hard line wraps and no reliable paragraph breaks, so collapse all whitespace.
    sections = [
        Section((), " ".join((page.extract_text() or "").split()), page=number)
        for number, page in enumerate(reader.pages, start=1)
    ]
    return build_chunks(sections, source, "pdf", title, max_chars)
