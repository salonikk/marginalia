from pathlib import Path

from bs4 import BeautifulSoup, Tag

from marginalia.ingest.chunking import (
    MAX_CHARS,
    Headings,
    Section,
    build_chunks,
    heading_path,
    push_heading,
)
from marginalia.models import Chunk

HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
BLOCKS = ["p", "li", "pre", "blockquote"]
NOISE = ["script", "style", "noscript", "nav", "aside", "form"]
# Site-wide page parts. Removed only when they sit outside the chosen content root.
PAGE_CHROME = ["header", "footer"]


def _text(el: Tag) -> str:
    if el.name == "pre":
        return el.get_text().strip("\n")
    return " ".join(el.get_text().split())


def _find_root(soup: BeautifulSoup) -> Tag:
    root = soup.find("article") or soup.find("main")
    if root:
        return root
    for el in soup.find_all(PAGE_CHROME):
        el.decompose()
    return soup.body or soup


def _find_title(soup: BeautifulSoup, root: Tag, source: str) -> str:
    h1 = root.find("h1")
    if h1:
        return _text(h1)
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return Path(source).stem


def _sections(root: Tag) -> list[Section]:
    sections: list[Section] = []
    headings: Headings = []
    body: list[str] = []
    for el in root.find_all(HEADINGS + BLOCKS):
        if el.name in HEADINGS:
            sections.append(Section(heading_path(headings), "\n\n".join(body)))
            body = []
            level = int(el.name[1])
            headings = push_heading(headings, level, _text(el))
        # Skip blocks nested in another block, such as <p> inside <li>.
        elif not el.find_parent(BLOCKS):
            body.append(_text(el))
    sections.append(Section(heading_path(headings), "\n\n".join(body)))
    return sections


def chunk_html(html: str, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.find_all(NOISE):
        el.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    root = _find_root(soup)
    # A heading inside a block, such as <li><h2>, starts a section, so drop the block tag.
    for block in root.find_all(BLOCKS):
        if block.find(HEADINGS):
            block.unwrap()
    title = _find_title(soup, root, source)
    return build_chunks(_sections(root), source, "html", title, max_chars)
