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


def cached_video_embeddings(
    engine: Engine, embedder: Embedder, videos: list[Video], batch: int = 256
) -> dict[str, np.ndarray]:
    """Embeds only videos not seen before for this model; the rest come from the cache."""
    t = storage.video_embedding
    with engine.connect() as conn:
        cache = {
            r.video_id: np.frombuffer(r.vector, np.float32)
            for r in conn.execute(select(t.c.video_id, t.c.vector).where(t.c.model == embedder.name))
        }
    todo = [v for v in videos if v.video_id not in cache]
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        vecs = embedder.embed_documents([video_text(v) for v in chunk])
        with engine.begin() as conn:
            conn.execute(t.insert(), [
                {"video_id": v.video_id, "model": embedder.name, "vector": vec.tobytes()}
                for v, vec in zip(chunk, vecs)
            ])
        cache.update({v.video_id: vec for v, vec in zip(chunk, vecs)})
        log.info("embedded %d/%d new videos", min(i + batch, len(todo)), len(todo))
    return cache


def build_searcher(
    engine: Engine, embedder: Embedder, dense: DenseIndex | None = None,
    half_life_days: float = 180, now: datetime | None = None,
) -> HybridSearcher:
    now = now or datetime.now(UTC)
    creators, videos = load_corpus(engine)
    creators = [c for c in creators if videos.get(c.channel_id)]
    all_videos = [v for c in creators for v in videos[c.channel_id]]
    cache = cached_video_embeddings(engine, embedder, all_videos)
    ids, profiles, docs = [], [], []
    for c in creators:
        vids = videos[c.channel_id]
        vecs = np.stack([cache[v.video_id] for v in vids])
        profiles.append(pool_profile(vecs, [v.published_at for v in vids], now, half_life_days))
        ids.append(c.channel_id)
        docs.append(creator_document(c, vids))
    dense = dense or ExactIndex(embedder.dim)
    if ids:
        dense.upsert(ids, np.stack(profiles))
    log.info("indexed %d creators", len(ids))
    return HybridSearcher(BM25Index(ids, docs), dense, embedder)
