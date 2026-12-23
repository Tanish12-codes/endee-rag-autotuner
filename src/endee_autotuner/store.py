"""A thin, typed layer over the Endee SDK for collections with a dense and a BM25 field."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from endee import Endee, NotFoundException, rerank

from endee_autotuner.config import Settings
from endee_autotuner.sparse import SparseMode, SparseVector

DENSE_FIELD = "embedding"
SPARSE_FIELD = "keywords"

Filter = list[dict[str, Any]]


@dataclass(frozen=True)
class Record:
    id: str
    dense: list[float]
    sparse: SparseVector
    meta: dict[str, Any] = field(default_factory=dict)
    filter: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    meta: dict[str, Any]
    filter: dict[str, Any]


@dataclass(frozen=True)
class FieldResults:
    """One ranked list per searched field, before any fusion."""

    dense: list[Hit]
    sparse: list[Hit]


class HybridCollection:
    def __init__(self, collection: Any, client: Endee) -> None:
        self._collection = collection
        # When the client is freed it closes the connections its collections still use.
        self._client = client

    def upsert(self, records: Sequence[Record]) -> None:
        self._collection.upsert(
            [
                {
                    "id": r.id,
                    "meta": r.meta,
                    "filter": r.filter,
                    "fields": {DENSE_FIELD: r.dense, SPARSE_FIELD: r.sparse.as_field()},
                }
                for r in records
            ]
        )

    def stored_ids(self, ids: Sequence[str]) -> set[str]:
        """Which of these ids the collection holds."""
        return {o["id"] for o in self._collection.get_objects(list(ids))}

    def search(
        self,
        *,
        dense: list[float] | None = None,
        sparse: SparseVector | None = None,
        limit: int = 10,
        ef_search: int = 128,
        filter: Filter | None = None,
        prefilter_threshold: int | None = None,
    ) -> FieldResults:
        """Search one or both fields in a single request."""
        fields: dict[str, dict[str, Any]] = {}
        if dense is not None:
            fields[DENSE_FIELD] = {"query": dense, "limit": limit, "ef_search": ef_search}
        if sparse is not None:
            fields[SPARSE_FIELD] = {"query": sparse.as_field(), "limit": limit}
        results = self._collection.search(
            fields=fields, filter=filter, prefilter_cardinality_threshold=prefilter_threshold
        )["results"]
        return FieldResults(
            _hits(results.get(DENSE_FIELD, [])), _hits(results.get(SPARSE_FIELD, []))
        )


class EndeeStore:
    """Creates, opens and deletes collections."""

    def __init__(self, settings: Settings) -> None:
        self._client = Endee(token=settings.endee_token)
        if settings.endee_base_url:
            self._client.set_base_url(settings.endee_base_url)

    def create(self, name: str, *, dimension: int, sparse_mode: SparseMode) -> HybridCollection:
        self._client.create_collection(
            name,
            fields=[
                {
                    "name": DENSE_FIELD,
                    "type": "vector",
                    "params": {
                        "dimension": dimension,
                        "space_type": "cosine",
                        "precision": "int8",
                    },
                },
                {"name": SPARSE_FIELD, "type": "sparse", "sparse_model": sparse_mode.value},
            ],
        )
        return self.open(name)

    def open(self, name: str) -> HybridCollection:
        return HybridCollection(self._client.get_collection(name), self._client)

    def exists(self, name: str) -> bool:
        try:
            self._client.get_collection(name)
        except NotFoundException:
            return False
        return True

    def delete(self, name: str) -> None:
        self._client.delete_collection(name)


def fuse(
    results: FieldResults, *, limit: int = 10, dense_weight: float = 0.5, rrf_k: int = 60
) -> list[Hit]:
    """Merge the two ranked lists with Endee's client-side reciprocal rank fusion."""
    fused = rerank(
        {
            "results": {
                DENSE_FIELD: [_raw(h) for h in results.dense],
                SPARSE_FIELD: [_raw(h) for h in results.sparse],
            }
        },
        limit=limit,
        field_weights={DENSE_FIELD: dense_weight, SPARSE_FIELD: 1 - dense_weight},
        rrf_k=rrf_k,
    )
    return _hits(fused["results"])


def _hits(raw: list[dict[str, Any]]) -> list[Hit]:
    return [Hit(h["id"], h["similarity"], h["meta"], h["filter"]) for h in raw]


def _raw(hit: Hit) -> dict[str, Any]:
    return {"id": hit.id, "similarity": hit.score, "meta": hit.meta, "filter": hit.filter}
