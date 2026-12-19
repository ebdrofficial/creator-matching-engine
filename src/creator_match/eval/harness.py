"""Offline evaluation: TREC-style pooling, graded judgements, metrics with bootstrap CIs.

Pooling: for each brief, take the union of the top-N results from every system we want
to compare. Only that pool gets labelled, so all systems are judged on the same items
and unlabelled results count as non-relevant (the standard TREC assumption).
"""

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from creator_match.eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

Ranker = Callable[[str], list[str]]  # brief text -> ranked channel ids

METRICS: dict[str, Callable] = {
    "NDCG@10": lambda r, q: ndcg_at_k(r, q, 10),
    "MRR": reciprocal_rank,
    "Recall@50": lambda r, q: recall_at_k(r, q, 50),
}


@dataclass
class Brief:
    id: str
    text: str


def load_briefs(path: Path) -> list[Brief]:
    return [Brief(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    """CSV with columns brief_id, channel_id, grade (0-3). Blank grades are skipped."""
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row.get("grade", "").strip():
                qrels[row["brief_id"]][row["channel_id"]] = float(row["grade"])
    return dict(qrels)


def pool(briefs: Sequence[Brief], systems: dict[str, Ranker], depth: int = 20) -> list[dict]:
    rows = []
    for b in briefs:
        seen: dict[str, list[str]] = {}
        for name, rank in systems.items():
            for cid in rank(b.text)[:depth]:
                seen.setdefault(cid, []).append(name)
        rows += [{"brief_id": b.id, "channel_id": c, "found_by": "+".join(s), "grade": ""}
                 for c, s in seen.items()]
    return rows


def per_brief_scores(
    briefs: Sequence[Brief], qrels: dict[str, dict[str, float]], ranker: Ranker,
    condensed: bool = False,
) -> dict[str, np.ndarray]:
    """Per-brief metrics. With condensed=True, unjudged items are dropped from each ranking
    before scoring (Sakai, SIGIR 2007). This is needed when a system (e.g. a re-ranker)
    can surface candidates outside the labelled pool, which would otherwise count as
    non-relevant and unfairly penalise it."""
    # Briefs with no relevant candidate at all carry no signal (every system scores 0),
    # so they are excluded, as in standard TREC practice.
    judged = [b for b in briefs if any(g > 0 for g in qrels.get(b.id, {}).values())]
    out: dict[str, list[float]] = {m: [] for m in METRICS}
    for b in judged:
        ranking = ranker(b.text)
        if condensed:
            ranking = [d for d in ranking if d in qrels[b.id]]
        for m, fn in METRICS.items():
            out[m].append(fn(ranking, qrels[b.id]))
    return {m: np.array(v) for m, v in out.items()}


def bootstrap_ci(x: np.ndarray, n: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean, resampling briefs with replacement."""
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> float:
    """One-sided p-value that system b is not better than a (paired over briefs)."""
    d = b - a
    if len(d) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float((boot <= 0).mean())


def report(results: dict[str, dict[str, np.ndarray]], baseline: str | None = None) -> str:
    """Markdown table: mean [95% CI] per metric, plus p-value vs baseline on NDCG@10."""
    head = "| System | " + " | ".join(METRICS) + (" | p vs " + baseline if baseline else "") + " |"
    lines = [head, "|" + "---|" * (len(METRICS) + 1 + bool(baseline))]
    for name, scores in results.items():
        cells = []
        for m in METRICS:
            lo, hi = bootstrap_ci(scores[m])
            cells.append(f"{scores[m].mean():.3f} [{lo:.2f}, {hi:.2f}]")
        if baseline:
            if name == baseline:
                cells.append("–")
            else:
                p = paired_bootstrap_p(results[baseline]["NDCG@10"], scores["NDCG@10"])
                cells.append(f"{p:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
