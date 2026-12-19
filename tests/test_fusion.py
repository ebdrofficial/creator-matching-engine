import pytest

from creator_match.retrieval.fusion import reciprocal_rank_fusion


def test_doc_in_both_lists_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert [d for d, _ in fused][:2] == ["a", "c"]


def test_scores_match_formula():
    fused = dict(reciprocal_rank_fusion([["x"], ["y", "x"]], k=1))
    assert fused["x"] == pytest.approx(1 / 2 + 1 / 3)
    assert fused["y"] == pytest.approx(1 / 2)


def test_weights_change_order():
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"


def test_bad_weights():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 1.0])
