from collections.abc import Sequence
from dataclasses import replace

from fake_server import fake_endee

from endee_autotuner.config import Settings
from endee_autotuner.documents import Document
from endee_autotuner.ingest import chunk_corpus, collection_name, ingest
from endee_autotuner.sparse import Bm25Encoder
from endee_autotuner.store import EndeeStore

DOCUMENT = Document(
    id="rbi-1",
    title="Wallet limits",
    circular_number="RBI/2025-26/10 CO.DPSS.No.S1/02/2025-26",
    date="2025-05-09",
    department="Payments",
    url="https://example.test/1",
    text="\n".join(f"{n}. " + f"word{n} " * 60 for n in range(1, 4)),
)


class FakeDense:
    def documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, float(len(t))] for t in texts]


def test_ingesting_twice_stores_each_chunk_once() -> None:
    chunks = chunk_corpus([DOCUMENT])
    with fake_endee() as server:
        store = EndeeStore(Settings("t", server.base_url))
        for _ in range(2):
            collection = ingest(store, chunks, FakeDense(), Bm25Encoder(), dimension=2)
        assert [len(c["objects"]) for c in server.collections.values()] == [3]

        (hit, *_) = collection.search(
            sparse=Bm25Encoder().query("word2"),
            filter=[{"year": {"$eq": 2025}}, {"department": {"$eq": "Payments"}}],
        ).sparse
        assert hit.meta["clause"] == "2"
        assert DOCUMENT.text[hit.meta["start"] : hit.meta["end"]] == hit.meta["text"]


def test_changed_content_gets_a_new_collection() -> None:
    changed = replace(DOCUMENT, text=DOCUMENT.text + " more")
    assert collection_name(chunk_corpus([DOCUMENT])) != collection_name(chunk_corpus([changed]))
