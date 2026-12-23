"""What the demo app shows: the same question searched with two configurations."""

import json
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
    top_score: float | None = None


def movement(rank: int, other: int | None, *, is_after: bool) -> str:
    """How far a passage moved between the two lists, as seen from one of them."""
    if other is None:
        return "New in the top 10" if is_after else "Dropped from the top 10"
    if other == rank:
        return "Same rank"
    if not is_after:
        return f"Moves to {other}"
    return f"Up from {other}" if other > rank else f"Down from {other}"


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

    def outcome(self, question: Question) -> str:
        """Whether the recommendation ranked this test question better, the same or worse."""
        scores = self.test_results["per_question_ndcg@10"][question.id]
        gain = scores[self.test_results["recommended"]] - scores["hybrid"]
        return "Better" if gain > 0 else "Worse" if gain < 0 else "Same"

    def by_outcome(self) -> dict[str, list[Question]]:
        groups: dict[str, list[Question]] = {"Better": [], "Same": [], "Worse": []}
        for question in self.samples:
            groups[self.outcome(question)].append(question)
        return groups

    def ranked_first(self, config: Config) -> int:
        """How many test questions have a right passage in first place, from the saved results."""
        searcher = SavedSearcher(self)
        firsts = ((q, searcher.search(config, q).passages[:1]) for q in self.samples)
        return sum(self.answers(q, chunk) for q, first in firsts for chunk in first)

    def highlight(self, question: Question, chunk: Chunk) -> tuple[str, str, str]:
        """The passage split into before, inside and after the words that hold the answer."""
        for e in question.evidence:
            if is_relevant(chunk, e):
                start = max(e.start - chunk.start, 0)
                end = min(e.end - chunk.start, len(chunk.text))
                return chunk.text[:start], chunk.text[start:end], chunk.text[end:]
        return chunk.text, "", ""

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
        return SideResult([self._data.chunks[i] for i in ranked])


class LiveSearcher:
    def __init__(self, data: DemoData, store: EndeeStore, encode: Encode) -> None:
        if not store.exists(data.collection_name):
            raise IngestError("the corpus is not in Endee yet, run `endee-autotune ingest` first")
        self._data = data
        self._collection = store.open(data.collection_name)
        self._encode = encode

    def search(self, config: Config, question: Question) -> SideResult:
        vectors = self._encode(question.text)
        results = search(self._collection, vectors, question, config.settings)
        ranked = config.rank([h.id for h in results.dense], [h.id for h in results.sparse])
        top_score = results.dense[0].score if results.dense else None
        return SideResult([self._data.chunks[i] for i in ranked], top_score)
