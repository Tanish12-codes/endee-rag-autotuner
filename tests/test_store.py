import gc

import pytest
from endee import Endee

from endee_autotuner.config import Settings
from endee_autotuner.store import EndeeStore, FieldResults, Hit, fuse


def hits(*ids: str) -> list[Hit]:
    return [Hit(i, 1.0, {}, {}) for i in ids]


def test_fusion_scores_follow_weighted_rrf() -> None:
    results = FieldResults(dense=hits("a", "b"), sparse=hits("b", "c"))
    fused = fuse(results, dense_weight=0.6, rrf_k=10)
    assert [h.id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(0.6 / 12 + 0.4 / 11)


def test_fusion_respects_the_limit() -> None:
    assert len(fuse(FieldResults(hits("a", "b"), hits("c")), limit=2)) == 2


def test_an_open_collection_keeps_its_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = []
    monkeypatch.setattr(Endee, "get_collection", lambda self, name: object())
    monkeypatch.setattr(Endee, "close_session", lambda self: closed.append(self.token))
    collection = EndeeStore(Settings(endee_token="this-test")).open("any")
    gc.collect()
    assert "this-test" not in closed
    del collection
    gc.collect()
    assert "this-test" in closed
