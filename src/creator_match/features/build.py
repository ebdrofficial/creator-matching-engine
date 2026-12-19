"""Builds search indexes from what the crawler stored."""

import logging
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.engine import Engine

from creator_match import storage
from creator_match.features.embedder import Embedder
from creator_match.features.profiles import creator_document, pool_profile, video_text
from creator_match.ingest.models import Creator, Video
from creator_match.retrieval.bm25 import BM25Index
from creator_match.retrieval.dense import DenseIndex, ExactIndex
from creator_match.retrieval.hybrid import HybridSearcher

log = logging.getLogger(__name__)


def load_corpus(engine: Engine) -> tuple[list[Creator], dict[str, list[Video]]]:
    with engine.connect() as conn:
        creators = [Creator(**r._mapping) for r in conn.execute(
            select(storage.creator.c.channel_id, storage.creator.c.title,
                   storage.creator.c.description, storage.creator.c.country,
                   storage.creator.c.uploads_playlist).order_by(storage.creator.c.channel_id)
        )]
        videos: dict[str, list[Video]] = defaultdict(list)
        for r in conn.execute(select(storage.video)):
            m = dict(r._mapping)
            if m["published_at"] and m["published_at"].tzinfo is None:  # SQLite drops tz
                m["published_at"] = m["published_at"].replace(tzinfo=UTC)
            videos[m["channel_id"]].append(Video(**m))
    return creators, videos


def build_searcher(
    engine: Engine, embedder: Embedder, dense: DenseIndex | None = None,
    half_life_days: float = 180, now: datetime | None = None,
) -> HybridSearcher:
    now = now or datetime.now(UTC)
    creators, videos = load_corpus(engine)
    creators = [c for c in creators if videos.get(c.channel_id)]
    ids, profiles, docs = [], [], []
    for c in creators:
        vids = videos[c.channel_id]
        vecs = embedder.embed_documents([video_text(v) for v in vids])
        profiles.append(pool_profile(vecs, [v.published_at for v in vids], now, half_life_days))
        ids.append(c.channel_id)
        docs.append(creator_document(c, vids))
    dense = dense or ExactIndex(embedder.dim)
    if ids:
        dense.upsert(ids, np.stack(profiles))
    log.info("indexed %d creators", len(ids))
    return HybridSearcher(BM25Index(ids, docs), dense, embedder)
