"""What the demo app shows: the same question searched with two configurations."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from endee_autotuner.chunking import Chunk
from endee_autotuner.documents import Document, load_documents
from endee_autotuner.ingest import IngestError, chunk_corpus, collection_name
from endee_autotuner.questions import Question, is_relevant, load_questions
from endee_autotuner.runs import Encode, RunStore, search
from endee_autotuner.store import EndeeStore
from endee_autotuner.tuner import DEFAULTS, Config


@dataclass(frozen=True)
class SideResult:
    passages: list[Chunk]
    ms: float
    top_score: float | None = None


class Searcher(Protocol):
    def search(self, config: Config, question: Question) -> SideResult: ...


class DemoData:
    """The corpus, the sample questions and the saved results. Needs no network."""

    def __init__(self, root: Path) -> None:
        self.documents: list[Document] = load_documents(root / "data/corpus.jsonl")
        chunks = chunk_corpus(self.documents)
        self.chunks = {c.id: c for c in chunks}
        self.collection_name = collection_name(chunks)
        # Every answerable test question, so the samples are not hand-picked.
        self.samples = [
            q
            for q in load_questions(root / "data/questions.csv", self.documents)
            if q.split == "test" and q.evidence
        ]
        self.runs = RunStore(root / "results/runs/test", self.collection_name)
        self.test_results = json.loads((root / "results/test_results.json").read_text("utf-8"))
        not_found = json.loads((root / "results/not_found.json").read_text("utf-8"))
        self.weak_match_below = float(not_found["threshold"])
        self.before = DEFAULTS["hybrid"]
        recommended = self.test_results["recommended"]
        self.after = Config(**self.test_results["configs"][recommended])

    def tally(self) -> tuple[int, int, int]:
        """On how many test questions the recommendation did better, the same and worse."""
        recommended = self.test_results["recommended"]
        gains = [
            s[recommended] - s["hybrid"] for s in self.test_results["per_question_ndcg@10"].values()
        ]
        better, worse = sum(g > 0 for g in gains), sum(g < 0 for g in gains)
        return better, len(gains) - better - worse, worse

    def answers(self, question: Question, chunk: Chunk) -> bool:
        """Whether a reviewed label says this passage answers the question."""
        return any(is_relevant(chunk, e) for e in question.evidence)


class SavedSearcher:
    """Replays the saved test results, for people without an Endee token."""

    def __init__(self, data: DemoData) -> None:
        self._data = data

    def search(self, config: Config, question: Question) -> SideResult:
        saved = self._data.runs.ranking(config.settings, question)
        ranked = config.rank(saved.dense, saved.sparse)
        return SideResult([self._data.chunks[i] for i in ranked], saved.ms)


class LiveSearcher:
    def __init__(self, data: DemoData, store: EndeeStore, encode: Encode) -> None:
        if not store.exists(data.collection_name):
            raise IngestError("the corpus is not in Endee yet, run `endee-autotune ingest` first")
        self._data = data
        self._collection = store.open(data.collection_name)
        self._encode = encode
        # The first request opens the connection, which would be counted against one side.
        self._collection.search(dense=encode("warm up").dense, limit=1)

    def search(self, config: Config, question: Question) -> SideResult:
        vectors = self._encode(question.text)
        started = time.perf_counter()
        results = search(self._collection, vectors, question, config.settings)
        ranked = config.rank([h.id for h in results.dense], [h.id for h in results.sparse])
        elapsed = (time.perf_counter() - started) * 1000
        top_score = results.dense[0].score if results.dense else None
        return SideResult([self._data.chunks[i] for i in ranked], elapsed, top_score)
