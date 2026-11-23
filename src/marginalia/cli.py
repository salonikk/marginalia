import argparse
import logging
from collections import Counter
from pathlib import Path

from marginalia.ingest.folder import ingest_folder


def _ingest(folder: Path) -> int:
    chunks = ingest_folder(folder)
    counts = Counter(c.source for c in chunks)
    for source, count in counts.items():
        print(f"{count}  {source}")
    print(f"{len(chunks)} chunks from {len(counts)} files")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    # Our own warning already names each skipped file.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(prog="marginalia")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="chunk every note in a folder")
    ingest.add_argument("folder", type=Path)

    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    return _ingest(args.folder)
