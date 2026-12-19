"""Stage-2 re-ranking: LambdaMART over query-dependent and creator features.

LambdaMART = gradient-boosted trees trained with LambdaRank gradients: for every pair of
candidates in the wrong order, the gradient is weighted by how much swapping them would
change NDCG. So it directly optimises the metric we report, not a proxy like accuracy.

Evaluation uses grouped k-fold by brief: a brief is never in both train and test, so the
model can't memorise which creators suit a particular brief.
"""

from dataclasses import dataclass, field

import numpy as np

QUERY_FEATURES = ["rrf", "bm25_rr", "dense_rr", "dense_cos", "ce"]


@dataclass
class Candidate:
    brief_id: str
    channel_id: str
    feats: dict[str, float]
    grade: float | None = None  # None = unjudged


@dataclass
class LTRModel:
    feature_names: list[str]
    params: dict = field(default_factory=lambda: {
        "objective": "lambdarank", "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
        "min_child_samples": 5, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "label_gain": [0, 1, 3, 7], "verbose": -1, "random_state": 0,
    })

    def _xy(self, cands: list[Candidate]):
        X = np.array([[c.feats[n] for n in self.feature_names] for c in cands], np.float32)
        y = np.array([int(c.grade or 0) for c in cands])
        return X, y

    def fit(self, cands: list[Candidate]) -> "LTRModel":
        import lightgbm as lgb

        cands = sorted([c for c in cands if c.grade is not None], key=lambda c: c.brief_id)
        X, y = self._xy(cands)
        _, sizes = np.unique([c.brief_id for c in cands], return_counts=True)
        self.model = lgb.LGBMRanker(**self.params).fit(X, y, group=sizes)
        return self

    def predict(self, cands: list[Candidate]) -> np.ndarray:
        X, _ = self._xy(cands)
        return self.model.predict(X)

    def importance(self) -> dict[str, float]:
        gain = self.model.booster_.feature_importance("gain")
        return dict(sorted(zip(self.feature_names, gain / gain.sum()), key=lambda kv: -kv[1]))


def grouped_cv_rankings(
    cands: list[Candidate], feature_names: list[str], k: int = 5, seed: int = 0
) -> dict[str, list[str]]:
    """Out-of-fold rankings: each brief is ranked by a model that never saw it."""
    briefs = sorted({c.brief_id for c in cands})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(briefs))
    folds = [set(np.array(briefs)[order[i::k]]) for i in range(k)]
    rankings: dict[str, list[str]] = {}
    for test in folds:
        train = [c for c in cands if c.brief_id not in test]
        model = LTRModel(feature_names).fit(train)
        for b in test:
            bc = [c for c in cands if c.brief_id == b]
            scores = model.predict(bc)
            rankings[b] = [bc[i].channel_id for i in np.argsort(-scores, kind="stable")]
    return rankings
