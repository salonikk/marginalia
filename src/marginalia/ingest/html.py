from pathlib import Path

from bs4 import BeautifulSoup, Tag

from marginalia.ingest.chunking import MAX_CHARS, Section, build_chunks
from marginalia.models import Chunk

HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
BLOCKS = ["p", "li", "pre", "blockquote"]
NOISE = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]


def _text(el: Tag) -> str:
    if el.name == "pre":
        return el.get_text().strip("\n")
    return " ".join(el.get_text().split())


def _find_title(soup: BeautifulSoup, root: Tag, source: str) -> str:
    h1 = root.find("h1")
    if h1:
        return _text(h1)
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return Path(source).stem


def _sections(root: Tag) -> list[Section]:
    sections: list[Section] = []
    headings: list[str] = []
    body: list[str] = []
    for el in root.find_all(HEADINGS + BLOCKS):
        # Skip blocks nested in another block, such as <p> inside <li>.
        if el.find_parent(BLOCKS):
            continue
        if el.name in HEADINGS:
            sections.append(Section(tuple(headings), "\n\n".join(body)))
            body = []
            level = int(el.name[1])
            headings = headings[: level - 1] + [_text(el)]
        else:
            body.append(_text(el))
    sections.append(Section(tuple(headings), "\n\n".join(body)))
    return sections


def chunk_html(html: str, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.find_all(NOISE):
        el.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    title = _find_title(soup, root, source)
    return build_chunks(_sections(root), source, "html", title, max_chars)
