"""Async client for the official YouTube Data API v3."""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import datetime

import httpx

from creator_match.ingest.models import Creator, Video
from creator_match.ingest.ratelimit import QuotaBudget, TokenBucket

log = logging.getLogger(__name__)
API = "https://www.googleapis.com/youtube/v3"
RETRYABLE = {429, 500, 502, 503, 504}


class YouTubeClient:
    def __init__(
        self,
        api_key: str,
        budget: QuotaBudget,
        bucket: TokenBucket | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 4,
        backoff_base: float = 0.5,
    ):
        # The key goes in the X-goog-api-key header rather than the URL, so it never
        # appears in logged URLs. In the cloud sandbox the proxy injects the real key
        # into this header, so a placeholder is enough there.
        self.api_key = api_key or "injected-by-proxy"
        self.budget = budget
        self.bucket = bucket or TokenBucket(rate=5, capacity=10)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.http = httpx.AsyncClient(
            base_url=API, transport=transport, timeout=20,
            headers={"X-goog-api-key": self.api_key},
        )

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _get(self, method: str, **params) -> dict:
        self.budget.charge(method)  # quota is spent even if the call errors
        path = "/" + method.split(".")[0]
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(self.max_retries + 1):
            await self.bucket.acquire()
            resp = await self.http.get(path, params=params)
            if resp.status_code not in RETRYABLE or attempt == self.max_retries:
                resp.raise_for_status()
                return resp.json()
            delay = self.backoff_base * 2**attempt
            log.warning("%s -> %s, retrying in %.1fs", method, resp.status_code, delay)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def channels(self, ids: list[str]) -> list[Creator]:
        """Fetch up to 50 channels per call (1 unit per call)."""
        out: list[Creator] = []
        for i in range(0, len(ids), 50):
            data = await self._get(
                "channels.list",
                part="snippet,statistics,contentDetails",
                id=",".join(ids[i : i + 50]),
                maxResults=50,
            )
            for item in data.get("items", []):
                sn, st = item["snippet"], item.get("statistics", {})
                out.append(
                    Creator(
                        channel_id=item["id"],
                        title=sn["title"],
                        description=sn.get("description", ""),
                        country=sn.get("country"),
                        subscriber_count=_int(st.get("subscriberCount")),
                        video_count=_int(st.get("videoCount")),
                        uploads_playlist=item["contentDetails"]["relatedPlaylists"]["uploads"],
                    )
                )
        return out

    async def resolve_handle(self, handle: str) -> str | None:
        """@handle -> channel id (1 unit)."""
        data = await self._get("channels.list", part="id", forHandle=handle.lstrip("@"))
        items = data.get("items", [])
        return items[0]["id"] if items else None

    async def upload_ids(self, playlist_id: str, limit: int = 50) -> AsyncIterator[str]:
        """Most recent video ids from a channel's uploads playlist (1 unit per 50)."""
        token, seen = None, 0
        while seen < limit:
            data = await self._get(
                "playlistItems.list",
                part="contentDetails",
                playlistId=playlist_id,
                maxResults=min(50, limit - seen),
                pageToken=token,
            )
            for item in data.get("items", []):
                seen += 1
                yield item["contentDetails"]["videoId"]
            token = data.get("nextPageToken")
            if not token:
                return

    async def videos(self, ids: list[str]) -> list[Video]:
        out: list[Video] = []
        for i in range(0, len(ids), 50):
            data = await self._get(
                "videos.list", part="snippet,statistics", id=",".join(ids[i : i + 50])
            )
            for item in data.get("items", []):
                sn, st = item["snippet"], item.get("statistics", {})
                thumbs = sn.get("thumbnails", {})
                best = next((thumbs[k] for k in ("high", "medium", "default") if k in thumbs), {})
                out.append(
                    Video(
                        video_id=item["id"],
                        channel_id=sn["channelId"],
                        title=sn["title"],
                        description=sn.get("description", ""),
                        tags=sn.get("tags", []),
                        published_at=datetime.fromisoformat(sn["publishedAt"]),
                        thumbnail_url=best.get("url"),
                        view_count=_int(st.get("viewCount")),
                        like_count=_int(st.get("likeCount")),
                        comment_count=_int(st.get("commentCount")),
                    )
                )
        return out

    async def search_channels(self, query: str, region: str = "GB", n: int = 50) -> list[str]:
        """Keyword channel search. Expensive (100 units), so used sparingly for expansion."""
        data = await self._get(
            "search.list", part="snippet", q=query, type="channel", regionCode=region,
            maxResults=min(n, 50),
        )
        return [it["snippet"]["channelId"] for it in data.get("items", [])]


def _int(v) -> int | None:
    return int(v) if v is not None else None
