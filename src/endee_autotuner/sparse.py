"""BM25 sparse vectors, with IDF applied by the server or by this client.

Endee's ``endee_bm25`` mode keeps IDF weights on the server. Where that mode is not
available, the ``default`` mode scores a plain dot product, so the same ranking model
can be built by multiplying each query term by its IDF before searching.
"""

import contextlib
import io
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from endee_model import SparseModel


class SparseMode(StrEnum):
    SERVER_IDF = "endee_bm25"
    CLIENT_IDF = "default"


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]

    def as_field(self) -> dict[str, list[int] | list[float]]:
        return {"indices": self.indices, "values": self.values}


def compute_idf(documents: Iterable[SparseVector]) -> dict[int, float]:
    """BM25 inverse document frequency (the non-negative Lucene form) for each term id."""
    total = 0
    frequency: dict[int, int] = {}
    for document in documents:
        total += 1
        for term in document.indices:
            frequency[term] = frequency.get(term, 0) + 1
    return {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}


def apply_idf(query: SparseVector, idf: Mapping[int, float]) -> SparseVector:
    """Weight query terms by IDF. Terms absent from the corpus cannot match, so drop them."""
    known = [(t, v * idf[t]) for t, v in zip(query.indices, query.values, strict=True) if t in idf]
    return SparseVector([t for t, _ in known], [v for _, v in known])


class Bm25Encoder:
    """Term-frequency vectors from Endee's own BM25 model."""

    def __init__(self) -> None:
        # The model prints NLTK download messages to stderr each time it is created.
        with contextlib.redirect_stderr(io.StringIO()):
            self._model = SparseModel(model_name="endee/bm25")

    def documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [
            SparseVector(e.indices.tolist(), e.values.tolist())
            for e in self._model.embed(list(texts))
        ]

    def query(self, text: str) -> SparseVector:
        embedding = next(iter(self._model.query_embed(text)))
        return SparseVector(embedding.indices.tolist(), embedding.values.tolist())
