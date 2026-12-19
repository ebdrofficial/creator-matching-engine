"""Stage-1 re-ranking with a cross-encoder.

A bi-encoder (used for retrieval) embeds the brief and the creator separately, so it
can't model interactions between their words. A cross-encoder reads the pair together
through full attention and outputs one relevance score. That's far more accurate but
~100x slower, so it only re-scores the top-K retrieved candidates.
"""

from typing import Protocol


class PairScorer(Protocol):
    def score(self, query: str, docs: list[str]) -> list[float]: ...


class CrossEncoder:
    def __init__(self, model: str = "BAAI/bge-reranker-base", batch_size: int = 32):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        self._model = TextCrossEncoder(model)
        self.batch_size = batch_size

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        return [float(s) for s in self._model.rerank(query, docs, batch_size=self.batch_size)]
