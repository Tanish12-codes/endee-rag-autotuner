"""Decides when the circulars probably do not answer a question.

The score of the best passage from dense search is compared with a threshold chosen on the
tuning questions.
"""

from collections.abc import Sequence
from itertools import pairwise
from typing import Any


def choose_threshold(answerable: Sequence[float], unanswerable: Sequence[float]) -> float:
    """The cut-off with the best balance of answering and refusing, midway between two scores."""
    scores = sorted({*answerable, *unanswerable})
    cuts = [scores[0] - 0.01, *((a + b) / 2 for a, b in pairwise(scores))]
    best = max(cuts, key=lambda cut: _balance(answerable, unanswerable, cut))
    return round(best, 4)


def rates(
    answerable: Sequence[float], unanswerable: Sequence[float], threshold: float
) -> dict[str, Any]:
    answered = sum(s >= threshold for s in answerable)
    refused = sum(s < threshold for s in unanswerable)
    return {
        "answerable_kept": f"{answered}/{len(answerable)}",
        "unanswerable_refused": f"{refused}/{len(unanswerable)}",
    }


def _balance(answerable: Sequence[float], unanswerable: Sequence[float], cut: float) -> float:
    kept = sum(s >= cut for s in answerable) / len(answerable)
    return kept + sum(s < cut for s in unanswerable) / len(unanswerable)
