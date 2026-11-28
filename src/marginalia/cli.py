import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from marginalia import config
from marginalia.db import DatabaseError, check_schema, connect, init_schema
from marginalia.embed import EmbedderError, SentenceTransformerEmbedder
from marginalia.index import index_folder
from marginalia.ingest.folder import ingest_folder

make_embedder = SentenceTransformerEmbedder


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


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    # Our own warning already names each skipped file.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(prog="marginalia")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="chunk every note in a folder")
    ingest.add_argument("folder", type=Path)
    db = commands.add_parser("db", help="manage the database")
    db.add_subparsers(dest="db_command", required=True).add_parser("init", help="create tables")
    index = commands.add_parser("index", help="embed every note in a folder into the database")
    index.add_argument("folder", type=Path)

    args = parser.parse_args(argv)
    if args.command in ("ingest", "index") and not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    try:
        if args.command == "ingest":
            return _ingest(args.folder)
        if args.command == "db":
            return _db_init()
        return _index(args.folder)
    except (DatabaseError, EmbedderError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
