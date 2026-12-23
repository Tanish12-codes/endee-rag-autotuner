"""End-to-end check of the Endee features this project relies on.

Creates a temporary five-object collection, searches, fuses, filters and deletes it.
"""

import time
import uuid
from dataclasses import dataclass, field

from endee import APIException, ForbiddenException, SubscriptionException

from endee_autotuner.sparse import Bm25Encoder, SparseMode, apply_idf, compute_idf
from endee_autotuner.store import EndeeStore, HybridCollection, Record, fuse

# Hand-made vectors: axis 0 is KYC, 1 is lending, 2 is payments, 3 is currency.
DOCUMENTS = [
    ("kyc", [1.0, 0.1, 0.0, 0.0], "Banks shall verify customer identity before opening accounts."),
    ("loan", [0.1, 1.0, 0.0, 0.0], "Lenders must disclose the annual percentage rate of a loan."),
    ("upi", [0.0, 0.1, 1.0, 0.0], "The UPI Lite wallet limit applies to offline payments."),
    ("card", [0.0, 0.4, 0.9, 0.0], "Card tokenisation protects customer payment data."),
    ("note", [0.0, 0.0, 0.1, 1.0], "Soiled banknotes can be exchanged at any bank branch."),
]
CATEGORIES = {"kyc": "kyc", "loan": "credit", "upi": "payments", "card": "payments", "note": "cash"}
DENSE_QUERY = [0.0, 0.0, 0.1, 1.0]  # points at "note"
TEXT_QUERY = "UPI Lite wallet limit"  # shares its words with "upi"
PAYMENTS_FILTER = [{"category": {"$eq": "payments"}}]


@dataclass
class SmokeReport:
    sparse_mode: SparseMode
    bm25_rejection: str | None = None
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(ok for _, ok, _ in self.checks)

    def check(self, name: str, ok: bool, detail: object) -> None:
        self.checks.append((name, ok, str(detail)))


def run_smoke(store: EndeeStore, *, timeout: float = 30.0) -> SmokeReport:
    name = f"smoke_{uuid.uuid4().hex[:12]}"
    try:
        collection, report = _create(store, name)
        _check_search(collection, report, timeout)
    finally:
        # Also covers a create call that failed after the server had made the collection.
        if store.exists(name):
            store.delete(name)
    report.check("delete", not store.exists(name), "collection removed")
    return report


def _create(store: EndeeStore, name: str) -> tuple[HybridCollection, SmokeReport]:
    """Prefer server-side BM25, falling back when the plan or server rejects it."""
    dimension = len(DENSE_QUERY)
    try:
        collection = store.create(name, dimension=dimension, sparse_mode=SparseMode.SERVER_IDF)
        return collection, SmokeReport(SparseMode.SERVER_IDF)
    except (APIException, ForbiddenException, SubscriptionException) as error:
        report = SmokeReport(
            SparseMode.CLIENT_IDF, bm25_rejection=f"{type(error).__name__}: {error}"
        )
    collection = store.create(name, dimension=dimension, sparse_mode=SparseMode.CLIENT_IDF)
    return collection, report


def _check_search(collection: HybridCollection, report: SmokeReport, timeout: float) -> None:
    encoder = Bm25Encoder()
    sparse_documents = encoder.documents([text for _, _, text in DOCUMENTS])
    collection.upsert(
        [
            Record(doc_id, dense, sparse, {"text": text}, {"category": CATEGORIES[doc_id]})
            for (doc_id, dense, text), sparse in zip(DOCUMENTS, sparse_documents, strict=True)
        ]
    )
    waited = _wait_until_searchable(collection, timeout)
    if waited is None:
        report.check("upsert", False, f"objects still missing from search after {timeout:.0f}s")
    else:
        report.check("upsert", True, f"5 objects searchable after {waited:.1f}s")

    query = encoder.query(TEXT_QUERY)
    if report.sparse_mode is SparseMode.CLIENT_IDF:
        query = apply_idf(query, compute_idf(sparse_documents))

    results = collection.search(dense=DENSE_QUERY, sparse=query)
    dense_ids = [h.id for h in results.dense]
    sparse_ids = [h.id for h in results.sparse]
    report.check("dense search", dense_ids[:1] == ["note"], dense_ids)
    report.check("BM25 search", sparse_ids[:1] == ["upi"], sparse_ids)
    report.check(
        "metadata", all(h.meta.get("text") for h in results.dense), "text returned with each hit"
    )

    fused_ids = [h.id for h in fuse(results)]
    report.check("RRF fusion", set(fused_ids[:2]) == {"note", "upi"}, fused_ids)

    filtered = collection.search(dense=DENSE_QUERY, sparse=query, filter=PAYMENTS_FILTER)
    filtered_ids = sorted({h.id for h in filtered.dense + filtered.sparse})
    report.check("filter", filtered_ids == ["card", "upi"], filtered_ids)


def _wait_until_searchable(collection: HybridCollection, timeout: float) -> float | None:
    """Seconds until every object is returned, or None if that never happens."""
    start = time.monotonic()
    while True:
        found = len(collection.search(dense=DENSE_QUERY, limit=len(DOCUMENTS)).dense)
        elapsed = time.monotonic() - start
        if found == len(DOCUMENTS):
            return elapsed
        if elapsed >= timeout:
            return None
        time.sleep(1)
