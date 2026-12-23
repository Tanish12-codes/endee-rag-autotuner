import math

import pytest

from endee_autotuner.sparse import Bm25Encoder, SparseVector, apply_idf, compute_idf


def test_idf_matches_the_formula_and_favours_rare_terms() -> None:
    documents = [SparseVector([1, 2], [1.0, 1.0]), SparseVector([1], [1.0])]
    idf = compute_idf(documents)
    assert idf[1] == pytest.approx(math.log(1 + 0.5 / 2.5))
    assert idf[2] == pytest.approx(math.log(2))


def test_apply_idf_weights_known_terms_and_drops_unknown_ones() -> None:
    weighted = apply_idf(SparseVector([1, 9], [1.0, 1.0]), {1: 0.5})
    assert weighted == SparseVector([1], [0.5])


def test_encoder_gives_queries_and_documents_the_same_term_ids() -> None:
    encoder = Bm25Encoder()
    (document,) = encoder.documents(["Banks shall verify customers"])
    assert set(encoder.query("verifying a customer").indices) <= set(document.indices)
