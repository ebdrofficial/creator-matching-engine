"""Glue: hybrid candidates -> cross-encoder scores + features -> LTR candidates."""

from creator_match.eval.harness import Brief
from creator_match.ranking.cross_encoder import PairScorer
from creator_match.ranking.features import FEATURE_NAMES, CreatorFeatures
from creator_match.ranking.ltr import Candidate
from creator_match.retrieval.hybrid import HybridSearcher


def rerank_document(title: str, description: str, recent_titles: list[str]) -> str:
    """Short text the cross-encoder reads for a creator (it has a 512-token window)."""
    return f"{title}. {description[:300]} Recent videos: " + "; ".join(recent_titles[:6])


def build_candidates(
    searcher: HybridSearcher,
    briefs: list[Brief],
    creator_feats: dict[str, CreatorFeatures],
    docs: dict[str, str],
    scorer: PairScorer | None,
    qrels: dict[str, dict[str, float]] | None = None,
    depth: int = 50,
) -> list[Candidate]:
    out: list[Candidate] = []
    for b in briefs:
        hits = searcher.search(b.text, k=depth, mode="hybrid")
        ce = scorer.score(b.text, [docs[h.channel_id] for h in hits]) if scorer else [0.0] * len(hits)
        for h, s in zip(hits, ce):
            feats = {
                "rrf": h.score,
                "bm25_rr": 1 / h.bm25_rank if h.bm25_rank else 0.0,
                "dense_rr": 1 / h.dense_rank if h.dense_rank else 0.0,
                "dense_cos": h.dense_score or 0.0,
                "ce": s,
            }
            feats.update(creator_feats[h.channel_id].values)
            grade = (qrels or {}).get(b.id, {}).get(h.channel_id)
            out.append(Candidate(b.id, h.channel_id, feats, grade))
    return out


ALL_FEATURES = ["rrf", "bm25_rr", "dense_rr", "dense_cos", "ce", *FEATURE_NAMES]
