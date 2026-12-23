"""Compares dense, BM25 and hybrid configurations and picks one."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import product
from typing import Any, Literal

import numpy as np

from endee_autotuner.chunking import Chunk
from endee_autotuner.ingest import sparse_text
from endee_autotuner.metrics import confidence_interval, latency_summary, mean_scores, score
from endee_autotuner.questions import Question, is_relevant
from endee_autotuner.runs import RunStore, SearchSettings
from endee_autotuner.sparse import Bm25Encoder, apply_idf, compute_idf
from endee_autotuner.store import FieldResults, Hit, fuse

LIMITS = (10, 30, 100)  # the plan allows at most 128 per field
EF_SEARCH = (16, 64, 128, 512)
DENSE_WEIGHTS = tuple(round(0.1 * n, 1) for n in range(1, 10))
RRF_K = (5, 10, 20, 40, 60, 100)
PREFILTER_THRESHOLDS = (1_000, 1_000_000)  # the lowest and highest values Endee accepts
SELECTION_METRIC = "ndcg@10"

Scores = list[dict[str, float]]
SparseRanker = Callable[[Question, int], list[str]]


@dataclass(frozen=True)
class Config:
    method: Literal["dense", "bm25", "hybrid"]
    limit: int = 10
    ef_search: int | None = None
    dense_weight: float | None = None
    rrf_k: int | None = None

    @property
    def settings(self) -> SearchSettings:
        """The single request that serves this configuration."""
        return SearchSettings(
            dense=self.method != "bm25",
            sparse=self.method != "dense",
            limit=self.limit,
            ef_search=self.ef_search or 128,
        )

    @property
    def simplicity(self) -> tuple[float, ...]:
        """Sorts cheaper configurations, and those closer to Endee's defaults, first."""
        return (
            self.settings.cost,
            self.limit,
            self.ef_search or 0,
            abs((self.dense_weight or 0.5) - 0.5),
            abs((self.rrf_k or 60) - 60),
        )

    def rank(self, dense: Sequence[str], sparse: Sequence[str]) -> list[str]:
        if self.method == "dense":
            return list(dense[:10])
        if self.method == "bm25":
            return list(sparse[:10])
        assert self.dense_weight is not None and self.rrf_k is not None
        fused = fuse(
            FieldResults(_hits(dense), _hits(sparse)),
            dense_weight=self.dense_weight,
            rrf_k=self.rrf_k,
        )
        return [h.id for h in fused]


# What a user gets from Endee without changing any setting.
DEFAULTS = {
    "dense": Config("dense", ef_search=128),
    "bm25": Config("bm25"),
    "hybrid": Config("hybrid", ef_search=128, dense_weight=0.5, rrf_k=60),
}


def all_configs() -> list[Config]:
    return [
        *(Config("dense", limit, ef) for limit, ef in product(LIMITS, EF_SEARCH)),
        *(Config("bm25", limit) for limit in LIMITS),
        *(Config("hybrid", *c) for c in product(LIMITS, EF_SEARCH, DENSE_WEIGHTS, RRF_K)),
    ]


def dense_run(limit: int, ef_search: int) -> SearchSettings:
    return SearchSettings(dense=True, limit=limit, ef_search=ef_search)


def sparse_run(limit: int) -> SearchSettings:
    return SearchSettings(sparse=True, limit=limit)


def filter_variants() -> dict[str, dict[str, Any]]:
    return {
        "no filter": {"use_filter": False},
        "filter, default threshold": {},
        **{f"filter, threshold {t:,}": {"prefilter_threshold": t} for t in PREFILTER_THRESHOLDS},
    }


def sweep_plan(questions: Sequence[Question]) -> list[tuple[SearchSettings, Sequence[Question]]]:
    """The searches a sweep needs. Every fusion setting is worked out from these."""
    filtered = [q for q in questions if q.filter]
    return [
        *((dense_run(limit, ef), questions) for limit, ef in product(LIMITS, EF_SEARCH)),
        *((sparse_run(limit), questions) for limit in LIMITS),
        *(
            (SearchSettings(dense=field == "dense", sparse=field == "bm25", **variant), filtered)
            for field in ("dense", "bm25")
            for variant in filter_variants().values()
            if variant  # the default is already in the runs above
        ),
    ]


class Labels:
    """The ids of the chunks that answer each question, for the current chunking."""

    def __init__(self, questions: Sequence[Question], chunks: Sequence[Chunk]) -> None:
        self._relevant = {
            q.id: {c.id for c in chunks if any(is_relevant(c, e) for e in q.evidence)}
            for q in questions
        }

    def score(self, question: Question, ranked: Sequence[str]) -> dict[str, float]:
        return score(ranked, self._relevant[question.id])


class ExactBm25:
    """BM25 worked out locally over every chunk, as a reference for Endee's sparse search."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = chunks
        self._encoder = Bm25Encoder()
        self._ranked: dict[str, list[str]] = {}

    def __call__(self, question: Question, limit: int) -> list[str]:
        if question.id not in self._ranked:
            self._ranked[question.id] = self._rank(question)
        return self._ranked[question.id][:limit]

    @cached_property
    def _index(self) -> tuple[list[dict[int, float]], dict[int, float]]:
        vectors = self._encoder.documents([sparse_text(c) for c in self._chunks])
        weights = [dict(zip(v.indices, v.values, strict=True)) for v in vectors]
        return weights, compute_idf(vectors)

    def _rank(self, question: Question) -> list[str]:
        weights, idf = self._index
        query = apply_idf(self._encoder.query(question.text), idf)
        scores = np.array(
            [
                sum(w.get(t, 0.0) * v for t, v in zip(query.indices, query.values, strict=True))
                if _passes_filter(chunk, question)
                else 0.0
                for chunk, w in zip(self._chunks, weights, strict=True)
            ]
        )
        order = np.argsort(-scores, kind="stable")[: max(LIMITS)]
        return [self._chunks[i].id for i in order if scores[i] > 0]


def evaluate(
    config: Config,
    questions: Sequence[Question],
    labels: Labels,
    runs: RunStore,
    sparse_ranker: SparseRanker | None = None,
) -> Scores:
    """Per-question metrics, from stored results only."""
    sparse_ranker = sparse_ranker or _stored_sparse(runs)
    scores = []
    for q in questions:
        dense = (
            runs.ranking(dense_run(config.limit, config.ef_search), q).dense
            if config.ef_search
            else []
        )
        sparse = sparse_ranker(q, config.limit) if config.method != "dense" else []
        scores.append(labels.score(q, config.rank(dense, sparse)))
    return scores


def sweep(
    questions: Sequence[Question], labels: Labels, runs: RunStore, exact: SparseRanker
) -> dict[str, Any]:
    """Score every configuration on the tuning questions and choose the best."""
    results = {c: evaluate(c, questions, labels, runs) for c in all_configs()}
    reference = {
        c: evaluate(c, questions, labels, runs, exact) for c in results if c.method != "dense"
    }
    top = pick_best(results)
    recommended = recommend(results)
    top_reference = pick_best(reference)
    filtered = [q for q in questions if q.filter]
    overlap = [
        len(set(_stored_sparse(runs)(q, 10)) & set(exact(q, 10))) / len(exact(q, 10))
        for q in questions
    ]
    return {
        "questions": len(questions),
        "configurations": len(results),
        "selection_metric": SELECTION_METRIC,
        "recommended": _row(recommended, results[recommended]),
        "recommended_minus_default": {
            name: difference(results[recommended], results[c]) for name, c in DEFAULTS.items()
        },
        "top_score": _row(top, results[top]),
        "top_score_minus_recommended": difference(results[top], results[recommended]),
        "defaults": {name: _row(c, results[c]) for name, c in DEFAULTS.items()},
        "best_per_method": {
            m: _row(c, results[c])
            for m in DEFAULTS
            for c in [pick_best({k: v for k, v in results.items() if k.method == m})]
        },
        "by_question_type": {
            name: by_type(questions, results[c])
            for name, c in {**DEFAULTS, "top_score": top}.items()
        },
        "exact_bm25_reference": {
            "note": "BM25 computed locally. Not available from Endee, so never recommended.",
            "endee_top10_overlap": round(sum(overlap) / len(overlap), 4),
            "best_minus_recommended": difference(reference[top_reference], results[recommended]),
            **{
                m: _row(c, reference[c])
                for m in ("bm25", "hybrid")
                for c in [pick_best({k: v for k, v in reference.items() if k.method == m})]
            },
        },
        "filter_settings": _filter_results(filtered, labels, runs),
        "single_field_latency": {
            s.name: latency_summary([runs.ranking(s, q).ms for q in questions])
            for s in [*(dense_run(10, ef) for ef in EF_SEARCH), *map(sparse_run, LIMITS)]
        },
        "all": [_row(c, s) for c, s in sorted(results.items(), key=lambda r: _order(*r))],
    }


def pick_best(results: Mapping[Config, Scores]) -> Config:
    """The highest score wins. Ties go to the cheaper, more default configuration."""
    return min(results.items(), key=lambda r: _order(*r))[0]


def recommend(results: Mapping[Config, Scores]) -> Config:
    """The top score, unless a search over fewer fields is as good within the noise.

    With many configurations and few questions, the top score is partly luck. A hybrid search
    costs two queries, so it has to beat the best single-field search by more than chance.
    """
    top = pick_best(results)
    for cost in range(1, top.settings.cost):
        cheaper = pick_best({c: s for c, s in results.items() if c.settings.cost == cost})
        low, _ = difference(results[top], results[cheaper])[SELECTION_METRIC]["ci95"]
        if low <= 0:
            return cheaper
    return top


def difference(scores: Scores, baseline: Scores) -> dict[str, Any]:
    """Mean paired difference per metric with a 95% interval. An interval across 0 is a tie."""
    result = {}
    for metric in scores[0]:
        deltas = [a[metric] - b[metric] for a, b in zip(scores, baseline, strict=True)]
        result[metric] = {
            "mean": round(sum(deltas) / len(deltas), 4),
            "ci95": confidence_interval(deltas),
        }
    return result


def by_type(questions: Sequence[Question], scores: Scores) -> dict[str, dict[str, float]]:
    types = sorted({q.type for q in questions})
    return {
        t: mean_scores([s for q, s in zip(questions, scores, strict=True) if q.type == t])
        for t in types
    }


def _filter_results(
    questions: Sequence[Question], labels: Labels, runs: RunStore
) -> dict[str, dict[str, dict[str, float]]]:
    def scores(field: str, variant: dict[str, Any]) -> dict[str, float]:
        settings = SearchSettings(dense=field == "dense", sparse=field == "bm25", **variant)
        rankings = [runs.ranking(settings, q) for q in questions]
        return mean_scores(
            [labels.score(q, r.dense or r.sparse) for q, r in zip(questions, rankings, strict=True)]
        )

    return {
        field: {name: scores(field, variant) for name, variant in filter_variants().items()}
        for field in ("dense", "bm25")
    }


def _order(config: Config, scores: Scores) -> tuple[float, ...]:
    return (-mean_scores(scores)[SELECTION_METRIC], *config.simplicity)


def _row(config: Config, scores: Scores) -> dict[str, Any]:
    chosen = {k: v for k, v in asdict(config).items() if v is not None}
    return {"config": chosen, "scores": mean_scores(scores)}


def _stored_sparse(runs: RunStore) -> SparseRanker:
    return lambda question, limit: runs.ranking(sparse_run(limit), question).sparse


def _passes_filter(chunk: Chunk, question: Question) -> bool:
    document = chunk.document
    return (question.department in (None, document.department)) and (
        question.year in (None, int(document.date[:4]))
    )


def _hits(ids: Sequence[str]) -> list[Hit]:
    return [Hit(i, 0.0, {}, {}) for i in ids]
