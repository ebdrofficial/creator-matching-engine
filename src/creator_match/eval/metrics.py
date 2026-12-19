"""Information-retrieval metrics for graded relevance judgements."""

import math
from collections.abc import Hashable, Mapping, Sequence


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranking: Sequence[Hashable], qrels: Mapping[Hashable, float], k: int = 10) -> float:
    """NDCG@k with exponential gain. qrels maps id -> graded relevance (0 = not relevant)."""
    ideal = dcg_at_k(sorted(qrels.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k([qrels.get(d, 0.0) for d in ranking], k) / ideal


def reciprocal_rank(ranking: Sequence[Hashable], qrels: Mapping[Hashable, float]) -> float:
    for i, d in enumerate(ranking, start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def recall_at_k(ranking: Sequence[Hashable], qrels: Mapping[Hashable, float], k: int = 50) -> float:
    relevant = {d for d, g in qrels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)
