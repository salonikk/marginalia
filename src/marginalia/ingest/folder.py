import logging
import os
from pathlib import Path

from marginalia.ingest.chunking import MAX_CHARS
from marginalia.ingest.html import chunk_html
from marginalia.ingest.markdown import chunk_markdown
from marginalia.ingest.pdf import chunk_pdf
from marginalia.models import Chunk

log = logging.getLogger(__name__)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _markdown(path: Path, source: str, max_chars: int) -> list[Chunk]:
    return chunk_markdown(_read_text(path), source, max_chars)


def _html(path: Path, source: str, max_chars: int) -> list[Chunk]:
    return chunk_html(_read_text(path), source, max_chars)


def _pdf(path: Path, source: str, max_chars: int) -> list[Chunk]:
    return chunk_pdf(path.read_bytes(), source, max_chars)


LOADERS = {".md": _markdown, ".markdown": _markdown, ".html": _html, ".htm": _html, ".pdf": _pdf}


def _visible_files(root: Path) -> list[Path]:
    """Files under root, skipping hidden files and folders. Doesn't follow symlinked folders."""

    def warn(err: OSError) -> None:
        log.warning("Skipping %s: %s", err.filename, err.strerror)

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=warn):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]  # don't descend
        files += [Path(dirpath, f) for f in filenames if not f.startswith(".")]
    return sorted(files)


def ingest_folder(root: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Chunk every supported file under root, sorted by path. Skips unreadable files."""
    chunks: list[Chunk] = []
    for path in _visible_files(root):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        source = path.relative_to(root).as_posix()
        try:
            chunks.extend(loader(path, source, max_chars))
        except Exception as e:  # one bad file must not stop the whole run
            log.warning("Skipping %s: %s", source, e)
    return chunks
