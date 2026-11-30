# Marginalia

A command-line tool that searches your notes, saved articles and PDFs by meaning, and is growing into an agent that answers questions about them with verified citations.

## Working now

- **Ingestion.** Markdown, HTML and PDF files are split into chunks that keep their heading path, or their page number for PDFs.
- **Embeddings.** Each chunk is embedded locally with `BAAI/bge-small-en-v1.5` (384 dimensions, normalized). Queries get the model's search prefix.
- **Vector storage.** Chunks and embeddings are stored in Postgres with pgvector. Re-indexing replaces the whole index in one transaction, so a failed run never leaves a half-built index.
- **Search by meaning.** An HNSW index answers nearest-neighbor queries. Results can be filtered by document type and folder in SQL, and pgvector's iterative scan keeps selective filters from returning fewer results than asked for.
- **Safe filters.** Filter values are always bound parameters. `LIKE` wildcards are escaped, and absolute paths and `..` segments are rejected.
- **Tests and CI.** pytest covers ingestion, storage, search and the CLI against a real pgvector database. CI runs the same tests plus `ruff`. Locally, the database tests are skipped unless `docker compose up -d` is running.

## Quick start

Requires Python 3.11 or later and Docker.

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d
marginalia db init
marginalia index samples
marginalia search "how do dogs read people" --type pdf
marginalia search "vaccines" --prefix notes/health/
```

The first run downloads the embedding model, about 130 MB. Postgres listens on port 5433, so it doesn't collide with a local Postgres on 5432.

Run the tests with `pytest`, and lint with `ruff check . && ruff format --check .`.

## How it works

```
notes folder
  -> ingest: split Markdown, HTML and PDF into chunks with heading paths and page numbers
  -> embed: bge-small-en-v1.5, 384-dimension unit vectors
  -> Postgres + pgvector: one chunks table, HNSW index on the embedding
  -> search: embed the query, nearest neighbors by cosine distance, SQL filters
```

Design decisions and their tradeoffs are in [NOTES.md](NOTES.md).

## Roadmap

1. **Hybrid search.** BM25 keyword search written from scratch, merged with vector results by Reciprocal Rank Fusion.
2. **Grounded answers.** `marginalia ask` sends the top chunks to Claude and validates the reply with Pydantic. Every citation must quote a retrieved chunk word for word. Invalid replies get up to two repair attempts, then a sources-only fallback.
3. **Retrieval evals.** A larger corpus, token-based chunking, and a golden question set scored with recall@k and MRR.
4. **Agent harness.** A custom loop that can rewrite the query, search again, answer or refuse, with a step limit, a token budget and a trace of every step.
5. **Answer evals.** Reference answers scored by an LLM judge.
6. **LangGraph port.** The same agent in LangGraph, compared with the custom harness on the same evals.
7. **Local models.** An Ollama client compared with Claude on the evals.
8. **Guardrails.** Prompt-injection defenses for retrieved text and a hash-chained audit log.

## Stack

Python 3.11, Postgres 17 with pgvector, psycopg 3, sentence-transformers, Pydantic, pytest, ruff, GitHub Actions.
