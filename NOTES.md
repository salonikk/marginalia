# Design notes

## Chunk size is measured in characters

Chunks are capped at 1,500 characters (about 300 to 400 tokens). Token counts only matter when they match the tokenizer of the model reading the text, and the embedding model is not chosen yet. In milestone 2, chunk size will switch to the embedding model's tokenizer and its maximum input length.

## Long sections split at paragraph breaks

A section over the limit is split at blank lines, and paragraphs are packed greedily up to the limit. A paragraph over the limit is split between words. Every piece keeps the section's heading path. Known limitation: a fenced code block that contains blank lines can be split across chunks.

## HTML extraction uses simple rules

The HTML loader takes text from `<article>`, then `<main>`, then `<body>`, and drops scripts, styles, navigation, headers, footers, asides and forms. A content-scoring library such as readability handles messy pages better but adds a dependency and is harder to explain. The simple rules are enough for saved articles, and a library can replace them if retrieval quality suffers.

## PDFs are chunked page by page

Each PDF page is its own section, so a chunk never spans two pages and citations can name an exact page. Extracted PDF text has hard line wraps and no reliable paragraph breaks, so all whitespace is collapsed to single spaces. Scanned PDFs have no text layer and produce no chunks. OCR is out of scope.

## Known ingestion limitations

- HTML is parsed with Python's built-in `html.parser`, which handles unclosed tags such as `<p>one<p>two` differently from browsers. Pages saved from a browser are well-formed, so `lxml` is not added for now.
- HTML text is collected from `p`, `li`, `pre` and `blockquote`. Text placed directly in a `div`, `td` or `figcaption` is skipped.
- A single word longer than the chunk limit stays whole, so that chunk exceeds the limit.
- Folder ingestion does not follow symlinked folders. Symlinked files are read.
