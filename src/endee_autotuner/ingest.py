"""Embeds the corpus and stores it in Endee."""

import hashlib
import json
from collections.abc import Sequence
from typing import Protocol, TypeVar

from endee_autotuner import embedding
from endee_autotuner.chunking import Chunk, chunk_document
from endee_autotuner.documents import Document
from endee_autotuner.sparse import SparseMode, SparseVector
from endee_autotuner.store import EndeeStore, HybridCollection, Record

BATCH_SIZE = 200

Vector = TypeVar("Vector")


class DocumentEncoder(Protocol[Vector]):
    def documents(self, texts: Sequence[str]) -> list[Vector]: ...


class IngestError(Exception):
    """Endee did not return every object that was stored."""


def chunk_corpus(documents: Sequence[Document]) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document)]


def collection_name(chunks: Sequence[Chunk]) -> str:
    """A name derived from the content, so a changed corpus never mixes with an old one."""
    content = [[embedding.MODEL], *([c.id, _dense_text(c), _sparse_text(c)] for c in chunks)]
    return "rbi_" + hashlib.sha256(json.dumps(content).encode()).hexdigest()[:12]


def ingest(
    store: EndeeStore,
    chunks: Sequence[Chunk],
    dense: DocumentEncoder[list[float]],
    sparse: DocumentEncoder[SparseVector],
    *,
    dimension: int = embedding.DIMENSION,
) -> HybridCollection:
    """Store every chunk. Ids are deterministic, so running this again changes nothing."""
    name = collection_name(chunks)
    if store.exists(name):
        collection = store.open(name)
    else:
        collection = store.create(name, dimension=dimension, sparse_mode=SparseMode.SERVER_IDF)
    for i in range(0, len(chunks), BATCH_SIZE):
        ids = [c.id for c in chunks[i : i + BATCH_SIZE]]
        # The name depends on the content, so a chunk that is already stored is up to date.
        stored = collection.stored_ids(ids)
        batch = [c for c in chunks[i : i + BATCH_SIZE] if c.id not in stored]
        if not batch:
            continue
        dense_vectors = dense.documents([_dense_text(c) for c in batch])
        sparse_vectors = sparse.documents([_sparse_text(c) for c in batch])
        collection.upsert(
            [
                Record(c.id, d, s, _meta(c), _filter(c))
                for c, d, s in zip(batch, dense_vectors, sparse_vectors, strict=True)
            ]
        )
        if missing := set(ids) - collection.stored_ids(ids):
            raise IngestError(f"{len(missing)} objects missing after upsert, e.g. {min(missing)}")
    return collection


def _dense_text(chunk: Chunk) -> str:
    return f"{chunk.document.title}\n{chunk.text}"


def _sparse_text(chunk: Chunk) -> str:
    return f"{chunk.document.title}\n{chunk.document.circular_number}\n{chunk.text}"


def _meta(chunk: Chunk) -> dict[str, object]:
    document = chunk.document
    return {
        "document_id": document.id,
        "title": document.title,
        "circular_number": document.circular_number,
        "date": document.date,
        "department": document.department,
        "url": document.url,
        "clause": chunk.clause,
        "start": chunk.start,
        "end": chunk.end,
        "text": chunk.text,
    }


def _filter(chunk: Chunk) -> dict[str, object]:
    date = chunk.document.date
    return {
        "department": chunk.document.department,
        "year": int(date[:4]),
        "date": int(date.replace("-", "")),
    }
