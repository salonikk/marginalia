# Marginalia

A command-line tool that searches your notes, saved articles and PDFs by meaning, and is growing into an agent that answers questions about them with verified citations.

## Working now

- **Ingestion.** Markdown, HTML and PDF files are split into chunks that keep their heading path, or their page number for PDFs.
- **Embeddings.** Each chunk is embedded locally with `BAAI/bge-small-en-v1.5` (384 dimensions, normalized). Queries get the model's search prefix.
- **Vector storage.** Chunks and embeddings are stored in Postgres with pgvector. Re-indexing replaces the whole index in one transaction, so a failed run never leaves a half-built index.
- **Search by meaning.** An HNSW index answers nearest-neighbor queries. Results can be filtered by document type and folder in SQL, and pgvector's iterative scan keeps selective filters from returning fewer results than asked for.
- **Keyword search.** BM25 is written from scratch (k1 = 1.5, b = 0.75) over a tokenizer that keeps letters and digits, so exact terms like `DHPP` and `2027` are found.
- **Hybrid search.** The default mode merges keyword and meaning results with Reciprocal Rank Fusion. Each result shows its rank from both methods, such as `[bm25 #1, vec #3]`, so you can see why it surfaced. `--mode bm25` and `--mode vector` run one method alone.
- **Grounded answers.** `marginalia ask` answers from the top hybrid search results with Claude Haiku. Structured outputs constrain the reply to a Pydantic schema, and validators check that every citation names a retrieved chunk and quotes it word for word. A reply that fails validation goes back to the model with the errors for up to two repairs, then a sources-only fallback, so unverified text is never shown. A repair that gives up by switching to "not found" also falls back. `--verbose` shows each attempt's errors and tokens. A question with no matching notes is answered "not found" without calling the model.
- **Agent.** `marginalia agent` is a custom harness built as an explicit graph: it searches, asks a router whether to answer, rewrite the query and search again, or refuse, and then answers through the same citation checks. A run is capped at 3 searches, 8 steps, and 20,000 input tokens, failing steps are recorded instead of crashing the run, and every run and step is saved to Postgres. `--trace` shows each step's decision, reason, tokens, and time. `--engine tools` runs the same agent as a tool-use loop instead, where Claude calls `search`, `answer`, and `refuse` itself, with the same limits and citation checks.
- **Safe filters.** Filter values are always bound parameters. `LIKE` wildcards are escaped, and absolute paths and `..` segments are rejected.
- **Tests and CI.** pytest covers ingestion, storage, search and the CLI against a real pgvector database, plus end-to-end tests that index the sample notes, search them in every mode, and run `ask` with a scripted model through repair and fallback. Tests never call the real API. CI runs the same tests plus `ruff`. Locally, the database tests are skipped unless `docker compose up -d` is running.

## Quick start

Requires Python 3.11 or later and Docker.

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d
marginalia db init
marginalia index samples
marginalia search DHPP
marginalia search "how do dogs read people" --type pdf
marginalia search "vaccines" --prefix notes/health/ --mode vector
export ANTHROPIC_API_KEY=...
marginalia ask "When is Biscuit's next rabies booster due?" --verbose
marginalia agent "Is Biscuit a healthy weight for his breed?" --trace
marginalia agent "Is Biscuit a healthy weight for his breed?" --engine tools --trace
```

The first run downloads the embedding model, about 130 MB. Postgres listens on port 5433, so it doesn't collide with a local Postgres on 5432.

Run the tests with `pytest`, and lint with `ruff check . && ruff format --check .`.

## How it works

```
notes folder
  -> ingest: split Markdown, HTML and PDF into chunks with heading paths and page numbers
  -> embed: bge-small-en-v1.5, 384-dimension unit vectors
  -> Postgres + pgvector: one chunks table, HNSW index on the embedding
  -> search: BM25 over the filtered chunks + nearest neighbors by cosine distance,
     merged by Reciprocal Rank Fusion, with the same SQL filters on both
  -> ask: top chunks in <chunk> tags -> Claude with the Answer JSON schema
     -> Pydantic validates citations against the retrieved chunks
     -> invalid: errors sent back for up to 2 repairs -> answer or fallback
  -> agent: search -> router (answer | rewrite | refuse) -> search again or answer
     -> limits on searches, steps, and tokens -> every step saved to runs and run_steps
```

Design decisions and their tradeoffs are in [NOTES.md](NOTES.md).

## Roadmap

1. **Retrieval evals.** A larger corpus, token-based chunking, and a golden question set scored with recall@k and MRR, comparing `ask` with the agent.
2. **Answer evals.** Reference answers scored by an LLM judge.
3. **LangGraph port.** The same agent in LangGraph, compared with the custom harness on the same evals.
4. **Local models.** An Ollama client compared with Claude on the evals.
6. **Guardrails.** Prompt-injection defenses for retrieved text and a hash-chained audit log.

## Stack

Python 3.11, Postgres 17 with pgvector, psycopg 3, sentence-transformers, the Anthropic SDK, Pydantic, pytest, ruff, GitHub Actions.
