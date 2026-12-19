import httpx
import pytest
from fake_youtube import CHANNELS, handler
from sqlalchemy import func, select

from creator_match import storage
from creator_match.ingest.crawler import crawl, resolve_seeds
from creator_match.ingest.ratelimit import QuotaBudget, QuotaExceeded, TokenBucket
from creator_match.ingest.youtube import YouTubeClient

IDS = list(CHANNELS)


def make_client(quota=10_000, transport=None):
    return YouTubeClient(
        "test-key", QuotaBudget(quota), TokenBucket(rate=1000, capacity=1000),
        transport=transport or httpx.MockTransport(handler), backoff_base=0,
    )


def test_quota_budget():
    b = QuotaBudget(101)
    b.charge("search.list")
    b.charge("videos.list")
    assert b.remaining == 0
    with pytest.raises(QuotaExceeded):
        b.charge("videos.list")


async def test_token_bucket_limits_rate():
    t = [0.0]
    bucket = TokenBucket(rate=2, capacity=1, clock=lambda: t[0])
    await bucket.acquire()
    assert bucket.tokens == 0
    t[0] = 0.5
    await bucket.acquire()  # refilled exactly one token
    assert bucket.tokens == pytest.approx(0)


async def test_retries_on_503():
    attempts = []

    def flaky(req):
        attempts.append(1)
        return httpx.Response(503) if len(attempts) < 3 else handler(req)

    c = make_client(transport=httpx.MockTransport(flaky))
    assert len(await c.channels([IDS[0]])) == 1
    assert len(attempts) == 3


async def test_resolve_seed_formats():
    c = make_client()
    seeds = [IDS[0], f"https://www.youtube.com/channel/{IDS[1]}", "https://youtube.com/@creator2",
             "@creator2", "nonsense"]
    assert await resolve_seeds(c, seeds) == IDS


async def test_crawl_end_to_end(tmp_path):
    engine = storage.get_engine(f"sqlite:///{tmp_path}/t.db")
    c = make_client()
    report = await crawl(c, engine, [IDS[0], "@creator1"], expansion_queries=["modest fashion"],
                         videos_per_creator=3)
    assert report.creators == 3 and report.videos == 9
    assert report.quota_used == 1 + 1 + 100 + 3 * (1 + 1)  # handle, channels, search, per-creator
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(storage.video)).scalar() == 9

    # A second crawl adds a new stats snapshot but does not duplicate videos.
    await crawl(make_client(), engine, IDS, videos_per_creator=3)
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(storage.video)).scalar() == 9
        assert conn.execute(select(func.count()).select_from(storage.creator_stats)).scalar() == 6


async def test_crawl_stops_cleanly_on_quota(tmp_path):
    engine = storage.get_engine(f"sqlite:///{tmp_path}/t.db")
    report = await crawl(make_client(quota=3), engine, IDS, videos_per_creator=5)
    assert report.stopped_on_quota


async def test_key_sent_in_header_not_url():
    seen = []

    def spy(req):
        seen.append(req)
        return handler(req)

    c = YouTubeClient("secret", QuotaBudget(10), transport=httpx.MockTransport(spy))
    await c.channels([IDS[0]])
    assert seen[0].headers["X-goog-api-key"] == "secret"
    assert "secret" not in str(seen[0].url)


async def test_channel_without_uploads_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setitem(CHANNELS[IDS[1]], "videos", [])
    engine = storage.get_engine(f"sqlite:///{tmp_path}/t.db")
    report = await crawl(make_client(), engine, IDS, videos_per_creator=5)
    assert report.creators == 3 and report.videos == 10
