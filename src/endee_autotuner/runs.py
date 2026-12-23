"""Runs searches on Endee once and keeps the raw ranked lists on disk.

Fusion settings can then be compared offline, without spending more queries.
"""

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from endee_autotuner.questions import Question
from endee_autotuner.sparse import SparseVector
from endee_autotuner.store import FieldResults, HybridCollection


class BudgetExceeded(Exception):
    """The planned searches would go past the query budget."""


@dataclass
class Budget:
    """Counts one query per searched field, so a hybrid search counts as two.

    How Endee bills a hybrid search is not known here, so this is the cautious reading.
    """

    limit: int
    used: int = 0

    def require(self, queries: int) -> None:
        if self.used + queries > self.limit:
            raise BudgetExceeded(
                f"{queries} more queries are needed, but only {self.limit - self.used} of the "
                f"{self.limit} query budget are left"
            )

    def spend(self, queries: int) -> None:
        self.require(queries)
        self.used += queries


@dataclass(frozen=True)
class SearchSettings:
    """Everything that changes what Endee returns, before any fusion."""

    dense: bool = False
    sparse: bool = False
    limit: int = 10
    ef_search: int = 128
    use_filter: bool = True
    prefilter_threshold: int | None = None

    @property
    def cost(self) -> int:
        return self.dense + self.sparse

    @property
    def name(self) -> str:
        parts = [*(["dense"] if self.dense else []), *(["bm25"] if self.sparse else [])]
        parts.append(f"limit{self.limit}")
        if self.dense:
            parts.append(f"ef{self.ef_search}")
        if not self.use_filter:
            parts.append("nofilter")
        if self.prefilter_threshold:
            parts.append(f"prefilter{self.prefilter_threshold}")
        return "_".join(parts)


@dataclass(frozen=True)
class Ranking:
    dense: list[str]
    sparse: list[str]
    ms: float


@dataclass(frozen=True)
class QueryVectors:
    dense: list[float]
    sparse: SparseVector


Encode = Callable[[str], QueryVectors]


def search(
    collection: HybridCollection, vectors: QueryVectors, question: Question, s: SearchSettings
) -> FieldResults:
    return collection.search(
        dense=vectors.dense if s.dense else None,
        sparse=vectors.sparse if s.sparse else None,
        limit=s.limit,
        ef_search=s.ef_search,
        filter=question.filter if s.use_filter else None,
        prefilter_threshold=s.prefilter_threshold if question.filter else None,
    )


class RunStore:
    """One JSON file per search setting, holding the ranked ids for each question."""

    def __init__(self, directory: Path, collection_name: str) -> None:
        self._directory = directory
        self._collection_name = collection_name
        self._loaded: dict[SearchSettings, dict[str, Any]] = {}

    def missing(self, settings: SearchSettings, questions: Iterable[Question]) -> list[Question]:
        stored = self._load(settings)
        return [q for q in questions if stored.get(q.id, {}).get("key") != self._key(q)]

    def cost(self, plan: Sequence[tuple[SearchSettings, Sequence[Question]]]) -> int:
        return sum(s.cost * len(self.missing(s, questions)) for s, questions in plan)

    def collect(
        self,
        plan: Sequence[tuple[SearchSettings, Sequence[Question]]],
        collection: HybridCollection,
        encode: Encode,
        budget: Budget,
    ) -> None:
        """Search for whatever is not stored yet. Stops before starting if it cannot afford it."""
        budget.require(self.cost(plan))
        for settings, questions in plan:
            stored = self._load(settings)
            try:
                for question in self.missing(settings, questions):
                    vectors = encode(question.text)
                    budget.spend(settings.cost)
                    started = time.perf_counter()
                    results = search(collection, vectors, question, settings)
                    elapsed = (time.perf_counter() - started) * 1000
                    stored[question.id] = {
                        "key": self._key(question),
                        "ms": round(elapsed, 1),
                        "dense": [h.id for h in results.dense],
                        "sparse": [h.id for h in results.sparse],
                    }
            finally:
                self._save(settings)

    def ranking(self, settings: SearchSettings, question: Question) -> Ranking:
        entry = self._load(settings)[question.id]
        return Ranking(entry["dense"], entry["sparse"], entry["ms"])

    def _key(self, question: Question) -> str:
        content = json.dumps([self._collection_name, question.text, question.filter])
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    def _path(self, settings: SearchSettings) -> Path:
        return self._directory / f"{settings.name}.json"

    def _load(self, settings: SearchSettings) -> dict[str, Any]:
        if settings not in self._loaded:
            path = self._path(settings)
            self._loaded[settings] = (
                json.loads(path.read_text(encoding="utf-8"))["questions"] if path.exists() else {}
            )
        return self._loaded[settings]

    def _save(self, settings: SearchSettings) -> None:
        if not (stored := self._loaded[settings]):
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        lines = ",\n".join(f"{json.dumps(k)}: {json.dumps(stored[k])}" for k in sorted(stored))
        self._path(settings).write_text(
            f'{{"settings": {json.dumps(asdict(settings))},\n"questions": {{\n{lines}\n}}}}\n',
            encoding="utf-8",
            newline="\n",
        )
