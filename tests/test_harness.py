import numpy as np
import pytest

from creator_match.eval import harness

BRIEFS = [harness.Brief("b1", "x"), harness.Brief("b2", "y")]
QRELS = {"b1": {"a": 3, "b": 1}, "b2": {"c": 2}}


def test_pool_unions_systems_and_dedupes():
    rows = harness.pool(BRIEFS[:1], {"s1": lambda t: ["a", "b"], "s2": lambda t: ["b", "c"]})
    assert {(r["channel_id"], r["found_by"]) for r in rows} == {
        ("a", "s1"), ("b", "s1+s2"), ("c", "s2")}


def test_per_brief_scores_and_report():
    perfect = {"x": ["a", "b"], "y": ["c"]}
    bad = {"x": ["z", "b", "a"], "y": ["z"]}
    res = {
        "bad": harness.per_brief_scores(BRIEFS, QRELS, lambda t: bad[t]),
        "perfect": harness.per_brief_scores(BRIEFS, QRELS, lambda t: perfect[t]),
    }
    assert res["perfect"]["NDCG@10"].tolist() == pytest.approx([1.0, 1.0])
    assert res["bad"]["MRR"].tolist() == pytest.approx([0.5, 0.0])
    table = harness.report(res, baseline="bad")
    assert "| perfect | 1.000" in table


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(1).normal(0.5, 0.1, 50)
    lo, hi = harness.bootstrap_ci(x)
    assert lo < x.mean() < hi


def test_paired_bootstrap():
    a = np.full(30, 0.4)
    assert harness.paired_bootstrap_p(a, a + 0.1) == 0.0
    assert harness.paired_bootstrap_p(a, a - 0.1) == 1.0


def test_load_qrels_skips_blank(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("brief_id,channel_id,found_by,grade\nb1,a,s,3\nb1,b,s,\n")
    assert harness.load_qrels(p) == {"b1": {"a": 3.0}}


def test_briefs_without_relevant_items_are_excluded():
    scores = harness.per_brief_scores(
        BRIEFS, {"b1": {"a": 3}, "b2": {"c": 0}}, lambda t: ["a"])
    assert len(scores["MRR"]) == 1


def test_condensed_drops_unjudged():
    q = {"b1": {"a": 3, "b": 0}}
    std = harness.per_brief_scores(BRIEFS[:1], q, lambda t: ["new", "a"])
    cond = harness.per_brief_scores(BRIEFS[:1], q, lambda t: ["new", "a"], condensed=True)
    assert std["MRR"][0] == 0.5 and cond["MRR"][0] == 1.0
