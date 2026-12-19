"""Turning a creator's videos into one searchable representation."""

from datetime import datetime

import numpy as np

from creator_match.ingest.models import Creator, Video


def video_text(v: Video, max_desc: int = 600) -> str:
    """What we embed per video. Descriptions are trimmed because the tail is usually links."""
    parts = [v.title, v.description[:max_desc], " ".join(v.tags)]
    if v.transcript:
        parts.append(v.transcript[:2000])
    return "\n".join(p for p in parts if p)


def creator_document(c: Creator, videos: list[Video]) -> str:
    """Concatenated text used for keyword (BM25) search."""
    return "\n".join([c.title, c.description] + [f"{v.title} {' '.join(v.tags)}" for v in videos])


def recency_weights(published: list[datetime], now: datetime, half_life_days: float) -> np.ndarray:
    """w = 0.5 ** (age / half_life): a video one half-life old counts half as much as a new one."""
    ages = np.array([max((now - p).total_seconds() / 86400, 0.0) for p in published])
    return 0.5 ** (ages / half_life_days)


def pool_profile(
    video_vecs: np.ndarray, published: list[datetime], now: datetime, half_life_days: float = 180
) -> np.ndarray:
    """Recency-weighted mean of unit video vectors, re-normalised to unit length.

    Creators drift (e.g. a gaming channel that pivots to modest fashion), so recent
    uploads should dominate the profile.
    """
    if len(video_vecs) == 0:
        raise ValueError("creator has no videos")
    w = recency_weights(published, now, half_life_days)
    v = (w[:, None] * video_vecs).sum(axis=0) / w.sum()
    n = np.linalg.norm(v)
    return (v / n if n else v).astype(np.float32)
