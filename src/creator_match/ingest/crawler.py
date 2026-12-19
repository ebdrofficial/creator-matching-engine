"""Crawl orchestration: seeds -> channel details -> recent uploads -> video details.

Expansion uses keyword channel search (100 units each), so we cap the number of
searches per run to keep the whole crawl inside the free daily quota.
"""

import asyncio
import logging
import re
from dataclasses import dataclass

import httpx
from sqlalchemy.engine import Engine

from creator_match import storage
from creator_match.ingest.ratelimit import QuotaExceeded
from creator_match.ingest.youtube import YouTubeClient

log = logging.getLogger(__name__)

CHANNEL_ID_RE = re.compile(r"(UC[\w-]{22})")
HANDLE_RE = re.compile(r"youtube\.com/(@[\w.\-]+)|^(@[\w.\-]+)$")


@dataclass
class CrawlReport:
    creators: int = 0
    videos: int = 0
    quota_used: int = 0
    stopped_on_quota: bool = False


async def resolve_seeds(client: YouTubeClient, seeds: list[str]) -> list[str]:
    """Accepts channel ids, /channel/UC... URLs, @handles or youtube.com/@handle URLs."""
    ids: list[str] = []
    for s in (s.strip() for s in seeds if s.strip()):
        if m := CHANNEL_ID_RE.search(s):
            ids.append(m.group(1))
        elif m := HANDLE_RE.search(s):
            cid = await client.resolve_handle(m.group(1) or m.group(2))
            if cid:
                ids.append(cid)
            else:
                log.warning("could not resolve %s", s)
        else:
            log.warning("unrecognised seed %r", s)
    return list(dict.fromkeys(ids))


async def crawl(
    client: YouTubeClient,
    engine: Engine,
    seeds: list[str],
    expansion_queries: list[str] = (),
    videos_per_creator: int = 30,
    concurrency: int = 4,
) -> CrawlReport:
    report = CrawlReport()
    try:
        ids = await resolve_seeds(client, seeds)
        for q in expansion_queries:
            ids.extend(await client.search_channels(q))
        ids = [i for i in dict.fromkeys(ids)]

        creators = await client.channels(ids)
        storage.save_creators(engine, creators)
        report.creators = len(creators)

        sem = asyncio.Semaphore(concurrency)

        async def one(c):
            async with sem:
                if not c.uploads_playlist:
                    return 0
                try:
                    vids = [v async for v in client.upload_ids(c.uploads_playlist,
                                                               videos_per_creator)]
                except httpx.HTTPStatusError as e:
                    if e.response.status_code != 404:  # 404 = channel has no public uploads
                        raise
                    log.info("skipping %s: no uploads playlist", c.channel_id)
                    return 0
                videos = await client.videos(vids)
                storage.save_videos(engine, videos)
                return len(videos)

        report.videos = sum(await asyncio.gather(*(one(c) for c in creators)))
    except QuotaExceeded as e:
        log.warning("stopping early: %s", e)
        report.stopped_on_quota = True
    report.quota_used = client.budget.used
    return report
