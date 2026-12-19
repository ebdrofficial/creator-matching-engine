"""Creator-level features for the learning-to-rank model.

Everything here is computed from the crawl alone, with no extra API calls.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from creator_match import storage

# Signals that a channel is a shop or brand rather than a creator. Brands rank well on
# keywords for product briefs but are useless (or competitors) for influencer campaigns.
SHOP_PATTERNS = re.compile(
    r"\b(shop|store|order|orders|wholesale|retail|showroom|manufactur\w*|ltd|llc|official"
    r"|brand|collection|whatsapp|dm for|contact for|free ship\w*|discount code|our products"
    r"|we are a|we offer|customers?)\b",
    re.IGNORECASE,
)
FIRST_PERSON = re.compile(r"\b(i|i'm|i am|my|me)\b", re.IGNORECASE)

FEATURE_NAMES = [
    "log_subscribers", "log_median_views", "engagement_rate", "views_per_sub",
    "shorts_frac", "uploads_90d", "shop_score", "first_person", "is_gb",
]


@dataclass
class CreatorFeatures:
    values: dict[str, float]

    def vector(self) -> list[float]:
        return [self.values[n] for n in FEATURE_NAMES]


def _latest_subscribers(engine: Engine) -> dict[str, int]:
    cs = storage.creator_stats
    latest = (select(cs.c.channel_id, func.max(cs.c.observed_at).label("t"))
              .group_by(cs.c.channel_id).subquery())
    q = select(cs.c.channel_id, cs.c.subscriber_count).join(
        latest, (cs.c.channel_id == latest.c.channel_id) & (cs.c.observed_at == latest.c.t))
    with engine.connect() as conn:
        return {r[0]: r[1] or 0 for r in conn.execute(q)}


def compute_creator_features(engine: Engine, now=None) -> dict[str, CreatorFeatures]:
    from datetime import UTC, datetime

    from creator_match.features.build import load_corpus

    now = now or datetime.now(UTC)
    creators, videos = load_corpus(engine)
    subs = _latest_subscribers(engine)
    vs = storage.video_stats
    with engine.connect() as conn:
        stats = {r[0]: (r[1] or 0, r[2] or 0) for r in conn.execute(
            select(vs.c.video_id, vs.c.view_count, vs.c.like_count))}
    out = {}
    for c in creators:
        vids = videos.get(c.channel_id, [])
        views = np.array([stats.get(v.video_id, (0, 0))[0] for v in vids] or [0])
        likes = np.array([stats.get(v.video_id, (0, 0))[1] for v in vids] or [0])
        s = subs.get(c.channel_id, 0)
        text = f"{c.title}\n{c.description}"
        med = float(np.median(views))
        out[c.channel_id] = CreatorFeatures({
            "log_subscribers": math.log1p(s),
            "log_median_views": math.log1p(med),
            "engagement_rate": float(likes.sum() / views.sum()) if views.sum() else 0.0,
            "views_per_sub": med / s if s else 0.0,
            "shorts_frac": float(np.mean(["#short" in (v.title + v.description).lower()
                                          for v in vids])) if vids else 0.0,
            "uploads_90d": float(sum((now - v.published_at).days <= 90 for v in vids)),
            "shop_score": float(len(SHOP_PATTERNS.findall(text))),
            "first_person": float(len(FIRST_PERSON.findall(c.description[:500]))),
            "is_gb": float(c.country == "GB"),
        })
    return out
