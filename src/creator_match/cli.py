"""Command line entry point: `cme crawl --seeds seeds.txt`."""

import argparse
import asyncio
import logging
from pathlib import Path

from creator_match.config import settings
from creator_match.ingest.crawler import crawl
from creator_match.ingest.ratelimit import QuotaBudget
from creator_match.ingest.youtube import YouTubeClient
from creator_match.storage import get_engine


def main() -> None:
    p = argparse.ArgumentParser(prog="cme")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl", help="crawl creators from a seed file")
    c.add_argument("--seeds", type=Path, required=True)
    c.add_argument("--query", action="append", default=[], help="expansion search (100 units)")
    c.add_argument("--videos", type=int, default=30)
    c.add_argument("--quota", type=int, default=settings.youtube_daily_quota)
    c.add_argument("--db", default=settings.database_url)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    async def run():
        client = YouTubeClient(settings.youtube_api_key, QuotaBudget(args.quota))
        try:
            report = await crawl(client, get_engine(args.db), args.seeds.read_text().splitlines(),
                                 args.query, args.videos)
        finally:
            await client.aclose()
        print(report)

    asyncio.run(run())


if __name__ == "__main__":
    main()
