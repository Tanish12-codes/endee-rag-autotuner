"""Command line entry point."""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import requests
from endee import EndeeException

from endee_autotuner.collect import CollectionStopped, PageFetcher, collect
from endee_autotuner.config import ConfigError, load_settings
from endee_autotuner.documents import load_documents, save_documents
from endee_autotuner.embedding import DenseEncoder
from endee_autotuner.final import (
    Choice,
    final_plan,
    final_results,
    latency_cost,
    measure_latency,
    render,
)
from endee_autotuner.ingest import IngestError, chunk_corpus, collection_name, ingest
from endee_autotuner.questions import (
    SPLITS,
    QuestionError,
    load_questions,
    review_progress,
)
from endee_autotuner.runs import Budget, BudgetExceeded, QueryVectors, RunStore
from endee_autotuner.smoke import run_smoke
from endee_autotuner.sparse import Bm25Encoder
from endee_autotuner.store import EndeeStore, HybridCollection
from endee_autotuner.tuner import Config, ExactBm25, Labels, sweep, sweep_plan

CORPUS = Path("data/corpus.jsonl")
QUESTIONS = Path("data/questions.csv")
PAGE_CACHE = Path(".cache/rbi")
RESULTS = Path("results")
RUNS = RESULTS / "runs"


class ResultsError(Exception):
    """The saved results do not allow this step."""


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
    for name, text in (
        ("tune", "compare configurations on the dev questions and choose one"),
        ("evaluate", "score the chosen configuration on the test questions"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--max-queries", type=int, default=1000, help="Endee query budget")
        command.add_argument("--dry-run", action="store_true", help="only print the query count")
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
        if args.command == "tune":
            return _tune(args)
        if args.command == "evaluate":
            return _evaluate(args)
        return _smoke()
    except (
        BudgetExceeded,
        CollectionStopped,
        ConfigError,
        EndeeException,
        IngestError,
        QuestionError,
        ResultsError,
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


class _Workspace:
    """The labelled questions of one split, with the stored runs they are scored from."""

    def __init__(self, split: str) -> None:
        documents = load_documents(CORPUS)
        self.chunks = chunk_corpus(documents)
        self.collection_name = collection_name(self.chunks)
        self.questions = [
            q for q in load_questions(QUESTIONS, documents) if q.split == split and q.evidence
        ]
        self.labels = Labels(self.questions, self.chunks)
        self.runs = RunStore(RUNS / split, self.collection_name)
        self.exact = ExactBm25(self.chunks)

    def open_collection(self) -> HybridCollection:
        store = EndeeStore(load_settings())
        if not store.exists(self.collection_name):
            raise IngestError("the corpus is not in Endee yet, run `endee-autotune ingest` first")
        return store.open(self.collection_name)


def _query_encoder() -> Any:
    dense, sparse = DenseEncoder(), Bm25Encoder()
    return cache(lambda text: QueryVectors(dense.query(text), sparse.query(text)))


def _tune(args: argparse.Namespace) -> int:
    work = _Workspace("dev")
    plan = sweep_plan(work.questions)
    cost = work.runs.cost(plan)
    print(f"{cost} Endee queries needed, budget {args.max_queries}")
    if args.dry_run:
        return 0
    if cost:
        budget = Budget(args.max_queries)
        budget.require(cost)
        work.runs.collect(plan, work.open_collection(), _query_encoder(), budget)
        print(f"{budget.used} queries used")
    report = sweep(work.questions, work.labels, work.runs, work.exact)
    _save(RESULTS / "dev_sweep.json", report)
    rows = {k: report[k] for k in ("top_score", "recommended")}
    for name, row in {**report["defaults"], **rows}.items():
        print(f"{name:11} {row['scores']}  {row['config']}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    dev = _load(RESULTS / "dev_sweep.json")
    choice = Choice(
        recommended=Config(**dev["recommended"]["config"]),
        top_score=Config(**dev["top_score"]["config"]),
        reference=Config(**dev["exact_bm25_reference"]["hybrid"]["config"]),
    )
    results, latency_file = RESULTS / "test_results.json", RESULTS / "latency.json"
    configs = (
        {n: Config(**c) for n, c in _load(results)["configs"].items()} if results.exists() else {}
    )
    if results.exists() and configs != choice.compared:
        raise ResultsError(
            "the test questions were already used for other configurations. Choosing again after "
            f"seeing them would make the result unreliable. Delete {results} to accept that."
        )
    work = _Workspace("test")
    plan = final_plan(choice, work.questions)
    timed = latency_file.exists()
    cost = work.runs.cost(plan) + (0 if timed else latency_cost(choice, work.questions))
    print(f"{cost} Endee queries needed, budget {args.max_queries}")
    if args.dry_run:
        return 0
    if cost:
        budget = Budget(args.max_queries)
        budget.require(cost)
        collection, encode = work.open_collection(), _query_encoder()
        work.runs.collect(plan, collection, encode, budget)
        if not timed:
            timings = measure_latency(choice, work.questions, collection, encode, budget)
            _save(latency_file, timings)
        print(f"{budget.used} queries used")
    test = final_results(choice, work.questions, work.labels, work.runs, work.exact)
    _save(results, test)
    report = render(dev, test, _load(latency_file))
    (RESULTS / "README.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


def _load(path: Path) -> Any:
    if not path.exists():
        raise ResultsError(f"{path} is missing, run `endee-autotune tune` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
