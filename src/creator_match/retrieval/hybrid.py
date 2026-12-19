"""Hybrid retrieval: BM25 and dense search fused with Reciprocal Rank Fusion."""

from dataclasses import dataclass

from creator_match.features.embedder import Embedder
from creator_match.retrieval.bm25 import BM25Index
from creator_match.retrieval.dense import DenseIndex
from creator_match.retrieval.fusion import reciprocal_rank_fusion


@dataclass
class Hit:
    channel_id: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    dense_score: float | None


class HybridSearcher:
    def __init__(
        self, bm25: BM25Index, dense: DenseIndex, embedder: Embedder,
        rrf_k: int = 60, weights: tuple[float, float] = (1.0, 1.0), candidates: int = 100,
    ):
        self.bm25, self.dense, self.embedder = bm25, dense, embedder
        self.rrf_k, self.weights, self.candidates = rrf_k, weights, candidates

    def search(self, query: str, k: int = 20, mode: str = "hybrid") -> list[Hit]:
        sparse = self.bm25.search(query, self.candidates) if mode in ("hybrid", "bm25") else []
        dense = (
            self.dense.search(self.embedder.embed_query(query), self.candidates)
            if mode in ("hybrid", "dense") else []
        )
        s_rank = {d: i for i, (d, _) in enumerate(sparse, 1)}
        d_rank = {d: i for i, (d, _) in enumerate(dense, 1)}
        d_score = dict(dense)
        fused = reciprocal_rank_fusion(
            [[d for d, _ in sparse], [d for d, _ in dense]], k=self.rrf_k, weights=self.weights
        )
        return [
            Hit(str(d), s, s_rank.get(d), d_rank.get(d), d_score.get(d)) for d, s in fused[:k]
        ]
