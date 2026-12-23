"""Retrieval metrics with binary relevance, and bootstrap confidence intervals."""

import math
from collections.abc import Collection, Sequence

import numpy as np

METRICS = ("recall@5", "recall@10", "mrr@10", "ndcg@10")


def score(ranked: Sequence[str], relevant: Collection[str]) -> dict[str, float]:
    """Metrics for one question, from the ranked chunk ids and the ids that answer it."""
    if not relevant:
        raise ValueError("a question without relevant chunks cannot be scored")
    found = [chunk_id in relevant for chunk_id in ranked[:10]]
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(10, len(relevant))))
    return {
        "recall@5": sum(found[:5]) / len(relevant),
        "recall@10": sum(found) / len(relevant),
        "mrr@10": next((1 / (rank + 1) for rank, hit in enumerate(found) if hit), 0.0),
        "ndcg@10": sum(hit / math.log2(rank + 2) for rank, hit in enumerate(found)) / ideal,
    }


def mean_scores(scores: Sequence[dict[str, float]]) -> dict[str, float]:
    return {m: round(sum(s[m] for s in scores) / len(scores), 4) for m in METRICS}


def confidence_interval(
    values: Sequence[float], *, samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval for the mean. Pass per-question differences to compare configs."""
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(data), size=(samples, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def latency_summary(milliseconds: Sequence[float]) -> dict[str, float]:
    p50, p95 = np.percentile(milliseconds, [50, 95])
    return {
        "p50_ms": round(float(p50), 1),
        "p95_ms": round(float(p95), 1),
        "requests": len(milliseconds),
    }
