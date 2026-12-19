import pytest

from creator_match.eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

QRELS = {"a": 3, "b": 2, "c": 0, "d": 1}


def test_perfect_ndcg():
    assert ndcg_at_k(["a", "b", "d", "c"], QRELS, k=10) == pytest.approx(1.0)


def test_worse_ranking_lower_ndcg():
    assert ndcg_at_k(["c", "d", "b", "a"], QRELS) < ndcg_at_k(["a", "b", "d", "c"], QRELS)


def test_ndcg_no_relevant():
    assert ndcg_at_k(["a"], {"a": 0}) == 0.0


def test_mrr():
    assert reciprocal_rank(["c", "x", "b"], QRELS) == pytest.approx(1 / 3)
    assert reciprocal_rank(["c"], QRELS) == 0.0


def test_recall():
    assert recall_at_k(["a", "c"], QRELS, k=2) == pytest.approx(1 / 3)
