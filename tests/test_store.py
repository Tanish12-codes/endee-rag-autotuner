import pytest

from endee_autotuner.store import FieldResults, Hit, fuse


def hits(*ids: str) -> list[Hit]:
    return [Hit(i, 1.0, {}, {}) for i in ids]


def test_fusion_scores_follow_weighted_rrf() -> None:
    results = FieldResults(dense=hits("a", "b"), sparse=hits("b", "c"))
    fused = fuse(results, dense_weight=0.6, rrf_k=10)
    assert [h.id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(0.6 / 12 + 0.4 / 11)


def test_fusion_respects_the_limit() -> None:
    assert len(fuse(FieldResults(hits("a", "b"), hits("c")), limit=2)) == 2
