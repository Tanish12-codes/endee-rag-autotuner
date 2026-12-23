import math
from pathlib import Path

import pytest
from fake_server import fake_endee

from endee_autotuner.chunking import Chunk
from endee_autotuner.config import Settings
from endee_autotuner.documents import Document
from endee_autotuner.ingest import chunk_corpus, sparse_text
from endee_autotuner.metrics import confidence_interval, score
from endee_autotuner.questions import Evidence, Question
from endee_autotuner.runs import Budget, BudgetExceeded, QueryVectors, RunStore, SearchSettings
from endee_autotuner.sparse import Bm25Encoder, SparseMode
from endee_autotuner.store import EndeeStore, Record
from endee_autotuner.tuner import (
    Config,
    ExactBm25,
    Labels,
    all_configs,
    pick_best,
    recommend,
    sweep,
    sweep_plan,
)


def test_metrics_match_hand_worked_values() -> None:
    result = score(["x", "a", "y", "z", "w", "b"], {"a", "b"})
    assert result["recall@5"] == 0.5
    assert result["recall@10"] == 1.0
    assert result["mrr@10"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert result["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(7)) / ideal)
    assert score(["x"] * 10 + ["a"], {"a"})["mrr@10"] == 0  # rank 11 does not count


def test_confidence_interval_covers_zero_only_when_the_difference_is_unclear() -> None:
    low, high = confidence_interval([1.0, -1.0] * 20)
    assert low < 0 < high
    low, _ = confidence_interval([0.4, 0.6] * 20)
    assert low > 0


def make_document(id: str, year: int, words: str) -> Document:
    return Document(id, words, id, f"{year}-01-01", "Payments", "u", f"{words} " * 30)


DOCUMENTS = [
    make_document("d1", 2024, "wallet limit"),
    make_document("d2", 2025, "wallet limit"),
    make_document("d3", 2025, "gold loan"),
]
CHUNKS = chunk_corpus(DOCUMENTS)
QUESTIONS = [
    Question("q1", "dev", "lookup", "gold loan", evidence=[Evidence("d3", 0, 200)]),
    Question("q2", "dev", "filtered", "wallet limit", None, 2025, [Evidence("d2", 0, 200)]),
]


BM25 = Bm25Encoder()


def dense_vector(text: str) -> list[float]:
    return [float("wallet" in text), float("gold" in text), 0.1]


def encode(text: str) -> QueryVectors:
    return QueryVectors(dense_vector(text), BM25.query(text))


def stored_collection(url: str, chunks: list[Chunk]) -> tuple[EndeeStore, str]:
    store = EndeeStore(Settings("t", url))
    collection = store.create("c", dimension=3, sparse_mode=SparseMode.CLIENT_IDF)
    vectors = BM25.documents([sparse_text(c) for c in chunks])
    collection.upsert(
        [
            Record(c.id, dense_vector(c.text), v, {}, {"year": int(c.document.date[:4])})
            for c, v in zip(chunks, vectors, strict=True)
        ]
    )
    return store, "c"


def test_sweep_uses_the_estimated_queries_then_runs_offline(tmp_path: Path) -> None:
    plan = sweep_plan(QUESTIONS)
    with fake_endee() as server:
        store, name = stored_collection(server.base_url, CHUNKS)
        runs = RunStore(tmp_path, name)
        budget = Budget(100)
        cost = runs.cost(plan)
        runs.collect(plan, store.open(name), encode, budget)
        assert budget.used == cost == server.search_requests

    again = RunStore(tmp_path, name)
    assert again.cost(plan) == 0
    report = sweep(QUESTIONS, Labels(QUESTIONS, CHUNKS), again, ExactBm25(CHUNKS))
    assert report["recommended"]["scores"]["ndcg@10"] == 1
    assert report["recommended"]["config"]["method"] != "hybrid"  # a tie goes to the cheaper search
    assert report["exact_bm25_reference"]["endee_top10_overlap"] == 1
    assert report["filter_settings"]["dense"]["no filter"]["mrr@10"] == 0.5


def test_budget_stops_the_run_before_the_first_query(tmp_path: Path) -> None:
    with fake_endee() as server:
        store, name = stored_collection(server.base_url, CHUNKS)
        runs = RunStore(tmp_path, name)
        with pytest.raises(BudgetExceeded):
            runs.collect(sweep_plan(QUESTIONS), store.open(name), encode, Budget(5))
        assert server.search_requests == 0


def test_a_changed_question_or_corpus_is_searched_again(tmp_path: Path) -> None:
    settings = SearchSettings(dense=True)
    question = QUESTIONS[0]
    with fake_endee() as server:
        store, name = stored_collection(server.base_url, CHUNKS)
        runs = RunStore(tmp_path, name)
        runs.collect([(settings, [question])], store.open(name), encode, Budget(10))
    reworded = Question("q1", "dev", "lookup", "a gold loan", evidence=question.evidence)
    assert runs.missing(settings, [question]) == []
    assert runs.missing(settings, [reworded]) == [reworded]
    assert RunStore(tmp_path, "other").missing(settings, [question]) == [question]


def test_a_better_score_beats_a_simpler_configuration() -> None:
    def scores(value: float) -> list[dict[str, float]]:
        return [dict.fromkeys(("recall@5", "recall@10", "mrr@10", "ndcg@10"), value)]

    simple, tuned = Config("dense", 10, 128), Config("hybrid", 30, 128, 0.7, 10)
    assert pick_best({simple: scores(0.5), tuned: scores(0.6)}) == tuned
    assert pick_best({simple: scores(0.6), tuned: scores(0.6)}) == simple


def test_hybrid_is_recommended_only_when_its_gain_is_clear() -> None:
    def scores(values: list[float]) -> list[dict[str, float]]:
        return [dict.fromkeys(("recall@5", "recall@10", "mrr@10", "ndcg@10"), v) for v in values]

    dense, hybrid = Config("dense", 10, 128), Config("hybrid", 10, 128, 0.7, 10)
    base = scores([0.5] * 40)
    assert recommend({dense: base, hybrid: scores([1.0] + [0.5] * 39)}) == dense
    assert recommend({dense: base, hybrid: scores([0.7, 0.6] * 20)}) == hybrid


def test_every_configuration_stays_within_the_plan_limit() -> None:
    assert max(c.limit for c in all_configs()) <= 128
    assert len(set(all_configs())) == len(all_configs())
