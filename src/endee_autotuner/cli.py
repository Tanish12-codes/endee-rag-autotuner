"""Command line entry point."""

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import requests
from endee import EndeeException

from endee_autotuner.collect import CollectionStopped, PageFetcher, collect
from endee_autotuner.config import ConfigError, load_settings
from endee_autotuner.documents import load_documents, save_documents
from endee_autotuner.embedding import DenseEncoder
from endee_autotuner.ingest import IngestError, chunk_corpus, collection_name, ingest
from endee_autotuner.questions import (
    SPLITS,
    QuestionError,
    load_questions,
    review_progress,
)
from endee_autotuner.smoke import run_smoke
from endee_autotuner.sparse import Bm25Encoder
from endee_autotuner.store import EndeeStore

CORPUS = Path("data/corpus.jsonl")
QUESTIONS = Path("data/questions.csv")
PAGE_CACHE = Path(".cache/rbi")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="endee-autotune", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="check the Endee connection with a temporary collection")
    download = commands.add_parser("collect", help="download a sample of RBI circulars")
    download.add_argument("--first-id", type=int, default=12100)
    download.add_argument("--last-id", type=int, default=13805)
    download.add_argument("--target", type=int, default=80, help="circulars to keep")
    download.add_argument("--max-requests", type=int, default=160)
    commands.add_parser("ingest", help="embed the circulars and store them in Endee")
    commands.add_parser("questions", help="check the question file and show review progress")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        if args.command == "collect":
            return _collect(args)
        if args.command == "ingest":
            return _ingest()
        if args.command == "questions":
            return _questions()
        return _smoke()
    except (
        CollectionStopped,
        ConfigError,
        EndeeException,
        IngestError,
        QuestionError,
        requests.RequestException,
    ) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


def _smoke() -> int:
    report = run_smoke(EndeeStore(load_settings()))
    if report.bm25_rejection:
        print(f"endee_bm25 rejected ({report.bm25_rejection})")
    print(f"sparse mode: {report.sparse_mode.value}")
    for name, ok, detail in report.checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return 0 if report.passed else 1


def _collect(args: argparse.Namespace) -> int:
    documents = collect(
        PageFetcher(PAGE_CACHE),
        first_id=args.first_id,
        last_id=args.last_id,
        target=args.target,
        max_requests=args.max_requests,
    )
    save_documents(CORPUS, documents)
    print(f"saved {len(documents)} circulars to {CORPUS}")
    print("departments:", dict(Counter(d.department for d in documents).most_common()))
    print("years:", dict(sorted(Counter(d.date[:4] for d in documents).items())))
    return 0


def _ingest() -> int:
    store = EndeeStore(load_settings())
    documents = load_documents(CORPUS)
    chunks = chunk_corpus(documents)
    ingest(store, chunks, DenseEncoder(), Bm25Encoder())
    name = collection_name(chunks)
    print(f"{len(chunks)} chunks from {len(documents)} circulars are stored in {name}")
    return 0


def _questions() -> int:
    questions = load_questions(QUESTIONS, load_documents(CORPUS), require_review=False)
    reviewed, total = review_progress(QUESTIONS)
    print(f"every label matches the corpus; {reviewed} of {total} rows reviewed")
    for split in SPLITS:
        types = Counter(q.type for q in questions if q.split == split)
        print(f"{split}: {types.total()} questions {dict(sorted(types.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
