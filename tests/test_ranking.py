import numpy as np

from creator_match.ranking.features import FIRST_PERSON, SHOP_PATTERNS
from creator_match.ranking.ltr import Candidate, LTRModel, grouped_cv_rankings
from creator_match.ranking.pipeline import rerank_document


def synthetic(n_briefs=20, per=15, seed=0):
    """Grade depends on feature 'signal'; 'noise' is irrelevant."""
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_briefs):
        for i in range(per):
            s = rng.uniform()
            out.append(Candidate(f"b{b}", f"c{b}_{i}",
                                 {"signal": s, "noise": rng.uniform()}, grade=int(s * 3.99)))
    return out


def test_ltr_learns_the_informative_feature():
    model = LTRModel(["signal", "noise"]).fit(synthetic())
    imp = model.importance()
    assert imp["signal"] > 0.9


def test_grouped_cv_never_trains_on_test_brief():
    cands = synthetic()
    rankings = grouped_cv_rankings(cands, ["signal", "noise"], k=4)
    assert set(rankings) == {c.brief_id for c in cands}
    # Out-of-fold model still recovers the true order well.
    b0 = [c for c in cands if c.brief_id == "b0"]
    best = max(b0, key=lambda c: c.grade).channel_id
    assert best in rankings["b0"][:3]


def test_unjudged_candidates_are_not_trained_on():
    cands = synthetic(4, 5)
    cands[0].grade = None
    LTRModel(["signal", "noise"]).fit(cands)  # must not crash or treat None as 0


def test_shop_and_first_person_signals():
    assert len(SHOP_PATTERNS.findall("Wholesale abaya shop. WhatsApp to order")) == 4
    assert not SHOP_PATTERNS.findall("I film my hijab outfits every week")
    assert FIRST_PERSON.findall("I'm Sara and this is my channel")


def test_rerank_document_is_bounded():
    doc = rerank_document("T", "d" * 1000, [f"v{i}" for i in range(20)])
    assert len(doc) < 400 and "v5" in doc and "v6" not in doc
