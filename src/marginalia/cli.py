import argparse
import logging
import os
import sys
import typing
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from pydantic import ValidationError

from marginalia import config
from marginalia.agent.harness import run_agent
from marginalia.agent.state import AgentResult
from marginalia.agent.tools import run_tool_agent
from marginalia.agent.trace import save_run
from marginalia.answer.generate import AskResult, answer_question
from marginalia.db import (
    SCHEMA_DIM,
    DatabaseError,
    check_schema,
    connect,
    init_schema,
    require_chunks,
    require_runs,
)
from marginalia.embed import EmbedderError, SentenceTransformerEmbedder
from marginalia.index import index_folder
from marginalia.ingest.folder import ingest_folder
from marginalia.llm import LLMError
from marginalia.llm.anthropic_client import AnthropicClient
from marginalia.models import Chunk, DocType
from marginalia.retrieval.bm25 import BM25Index
from marginalia.retrieval.chunks import load_chunks
from marginalia.retrieval.filters import SearchFilters
from marginalia.retrieval.hybrid import SearchHit, hybrid_search
from marginalia.retrieval.vector import vector_search

make_embedder = SentenceTransformerEmbedder
make_llm = AnthropicClient


def _ingest(folder: Path) -> int:
    chunks = ingest_folder(folder)
    counts = Counter(c.source for c in chunks)
    for source, count in counts.items():
        print(f"{count}  {source}")
    print(f"{len(chunks)} chunks from {len(counts)} files")
    return 0


def _db_init() -> int:
    with connect(config.DATABASE_URL) as conn:
        embedder = make_embedder()
        init_schema(conn, embedder.dim)
    print(f"Database ready: chunks.embedding is vector({embedder.dim})")
    return 0


def _index(folder: Path) -> int:
    with connect(config.DATABASE_URL) as conn:
        embedder = make_embedder()
        check_schema(conn, embedder.dim)
        chunks = index_folder(conn, folder, embedder)
    if not chunks:
        print(f"No supported files in {folder}, index unchanged")
    else:
        print(f"Indexed {len(chunks)} chunks from {len({c.source for c in chunks})} files")
    return 0


def _location(chunk: Chunk) -> str:
    return " > ".join([chunk.source, *chunk.heading_path])


def _show_hit(rank: int, chunk: Chunk, score: str, ranks: str = "") -> None:
    preview = " ".join(chunk.text.split())[:120]
    print(f"{rank}  {score}  {_location(chunk)}{ranks}")
    print(f"   {preview}")


def _ranks(hit: SearchHit) -> str:
    bm25 = f"#{hit.bm25_rank}" if hit.bm25_rank else "-"
    vector = f"#{hit.vector_rank}" if hit.vector_rank else "-"
    return f"  [bm25 {bm25}, vec {vector}]"


def _search(query: str, mode: str, filters: SearchFilters, k: int) -> int:
    with connect(config.DATABASE_URL) as conn:
        # Check the database before the slow model load.
        check_schema(conn, SCHEMA_DIM)
        require_chunks(conn)
        if mode == "bm25":
            hits = BM25Index(load_chunks(conn, filters)).search(query, k)
            lines = [(chunk, f"{score:.2f}", "") for chunk, score in hits]
        else:
            embedder = make_embedder()
            check_schema(conn, embedder.dim)
            if mode == "vector":
                hits = vector_search(conn, embedder.embed_query(query), filters, k)
                lines = [(chunk, f"{score:.2f}", "") for chunk, score in hits]
            else:
                fused = hybrid_search(conn, embedder, query, filters, k)
                lines = [(hit.chunk, f"{hit.score:.4f}", _ranks(hit)) for hit in fused]
    if not lines:
        print("No results")
    for rank, line in enumerate(lines, start=1):
        _show_hit(rank, *line)
    return 0


def _show_answer(result: AskResult, verbose: bool) -> None:
    if result.answer is None:
        print("I couldn't produce a verified answer. These sources may help:")
        for chunk in result.fallback_sources:
            print(f"- {_location(chunk)}")
    else:
        print(result.answer.answer)
        if result.answer.citations:
            chunks = {chunk.id: chunk for chunk in result.chunks}
            print("\nSources:")
            for n, citation in enumerate(result.answer.citations, start=1):
                print(f"[{n}] {_location(chunks[citation.chunk_id])}")
                print(f'    "{citation.quote}"')
    if verbose:
        print()
        for n, attempt in enumerate(result.attempts, start=1):
            status = "" if attempt.errors else ", valid"
            print(f"attempt {n}: {attempt.input_tokens} in / {attempt.output_tokens} out{status}")
            for error in attempt.errors:
                print(f"  {error}")
        print(
            f"total: {len(result.attempts)} calls, {result.input_tokens} in"
            f" / {result.output_tokens} out"
        )


def _ask(question: str, filters: SearchFilters, k: int, verbose: bool) -> int:
    with connect(config.DATABASE_URL) as conn:
        check_schema(conn, SCHEMA_DIM)
        require_chunks(conn)
        embedder = make_embedder()
        check_schema(conn, embedder.dim)
        chunks = [hit.chunk for hit in hybrid_search(conn, embedder, question, filters, k)]
    # The client is made only when there is something to ask, so "not found" needs no key.
    result = answer_question(make_llm() if chunks else None, question, chunks)
    _show_answer(result, verbose)
    return 0


STOPPED = {
    "step_limit": "The agent stopped at its step limit.",
    "budget": "The agent stopped at its token budget.",
    "error": "The agent stopped after an error.",
}


def _show_trace(result: AgentResult) -> None:
    print()
    for n, step in enumerate(result.steps, start=1):
        cost = f"{step.input_tokens} in / {step.output_tokens} out, {step.duration_ms} ms"
        print(f"{n}. {step.name}: {step.output['summary']}  [{cost}]")
        if step.error:
            print(f"   error: {step.error}")
    print(
        f"total: {len(result.steps)} steps, {result.input_tokens} in / {result.output_tokens} out"
    )


def _agent(question: str, filters: SearchFilters, trace: bool, engine: str) -> int:
    with connect(config.DATABASE_URL) as conn:
        check_schema(conn, SCHEMA_DIM)
        require_chunks(conn)
        require_runs(conn)
        embedder = make_embedder()
        check_schema(conn, embedder.dim)
        llm = make_llm()
        started_at = datetime.now(UTC)
        run = run_tool_agent if engine == "tools" else run_agent
        result = run(conn, embedder, llm, question, filters)
        try:
            result.run_id = save_run(conn, result, started_at, datetime.now(UTC), engine)
        except psycopg.Error as e:
            print(f"warning: the run was not saved: {e}", file=sys.stderr)
    if result.ask is not None:
        _show_answer(result.ask, verbose=False)
    elif result.status == "refused":
        print("Your notes don't cover this question.")
    else:
        print(f"{STOPPED[result.status]} These sources may help:")
        for chunk in result.fallback_sources:
            print(f"- {_location(chunk)}")
    if trace:
        _show_trace(result)
    if result.run_id is not None:
        print(f"\nrun {result.run_id}")
    return 0


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    # Our own warning already names each skipped file.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    # The model is public, so the Hub's advice to log in is noise.
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    parser = argparse.ArgumentParser(prog="marginalia")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="chunk every note in a folder")
    ingest.add_argument("folder", type=Path)
    db = commands.add_parser("db", help="manage the database")
    db.add_subparsers(dest="db_command", required=True).add_parser("init", help="create tables")
    index = commands.add_parser("index", help="embed every note in a folder into the database")
    index.add_argument("folder", type=Path)
    search = commands.add_parser("search", help="find the notes that best match a query")
    search.add_argument("query")
    search.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    search.add_argument(
        "--type",
        dest="doc_types",
        action="append",
        choices=typing.get_args(DocType),
        default=[],
        help="only this document type; repeat for several",
    )
    search.add_argument("--prefix", help="only notes under this folder, like notes/training/")
    search.add_argument("-k", type=_positive, default=5, help="number of results")
    ask = commands.add_parser("ask", help="answer a question from your notes with citations")
    ask.add_argument("question")
    ask.add_argument(
        "--type",
        dest="doc_types",
        action="append",
        choices=typing.get_args(DocType),
        default=[],
        help="only this document type; repeat for several",
    )
    ask.add_argument("--prefix", help="only notes under this folder, like notes/training/")
    ask.add_argument("-k", type=_positive, default=5, help="number of chunks to answer from")
    ask.add_argument("--verbose", action="store_true", help="show attempts, tokens and errors")
    agent = commands.add_parser("agent", help="answer a question, searching again if needed")
    agent.add_argument("question")
    agent.add_argument(
        "--type",
        dest="doc_types",
        action="append",
        choices=typing.get_args(DocType),
        default=[],
        help="only this document type; repeat for several",
    )
    agent.add_argument("--prefix", help="only notes under this folder, like notes/training/")
    agent.add_argument("--trace", action="store_true", help="show every step of the run")
    agent.add_argument(
        "--engine",
        choices=["graph", "tools"],
        default="graph",
        help="graph: code decides the steps; tools: the model calls search, answer, refuse",
    )

    args = parser.parse_args(argv)
    if args.command in ("ingest", "index") and not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    if args.command in ("search", "ask", "agent"):
        try:
            filters = SearchFilters(doc_types=args.doc_types, source_prefix=args.prefix)
        except ValidationError as e:
            parser.error(f"--prefix {e.errors()[0]['msg'].removeprefix('Value error, ')}")
    try:
        if args.command == "ingest":
            return _ingest(args.folder)
        if args.command == "db":
            return _db_init()
        if args.command == "search":
            return _search(args.query, args.mode, filters, args.k)
        if args.command == "ask":
            return _ask(args.question, filters, args.k, args.verbose)
        if args.command == "agent":
            return _agent(args.question, filters, args.trace, args.engine)
        return _index(args.folder)
    except (DatabaseError, EmbedderError, LLMError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
