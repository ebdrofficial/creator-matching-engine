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
    s = sub.add_parser("search", help="search creators for a brief")
    s.add_argument("brief")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    s.add_argument("--db", default=settings.database_url)
    for name, help_ in [("pool", "write a CSV of candidates to label"),
                        ("eval", "score every mode against labelled judgements")]:
        e = sub.add_parser(name, help=help_)
        e.add_argument("--briefs", type=Path, default=Path("evalset/briefs.jsonl"))
        e.add_argument("--qrels", type=Path, default=Path("evalset/judgements.csv"))
        e.add_argument("--depth", type=int, default=20)
        e.add_argument("--db", default=settings.database_url)
    args = p.parse_args()
    if args.cmd == "search":
        return _search(args)
    if args.cmd in ("pool", "eval"):
        return _eval(args)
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


def _build(db: str):
    from creator_match.features.build import build_searcher
    from creator_match.features.embedder import FastEmbedder
    from creator_match.retrieval.dense import PgVectorIndex

    engine = get_engine(db)
    emb = FastEmbedder(settings.text_model)
    dense = PgVectorIndex(engine, emb.dim, emb.name) if db.startswith("postgres") else None
    return engine, build_searcher(engine, emb, dense, settings.half_life_days)


def _eval(args) -> None:
    import csv

    from creator_match.eval import harness

    _, searcher = _build(args.db)
    briefs = harness.load_briefs(args.briefs)
    systems = {
        mode: (lambda t, m=mode: [h.channel_id for h in searcher.search(t, 100, m)])
        for mode in ("bm25", "dense", "hybrid")
    }
    if args.cmd == "pool":
        rows = harness.pool(briefs, systems, args.depth)
        with args.qrels.open("w", newline="") as f:
            w = csv.DictWriter(f, ["brief_id", "channel_id", "found_by", "grade"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} candidates to {args.qrels}")
        return
    qrels = harness.load_qrels(args.qrels)
    results = {m: harness.per_brief_scores(briefs, qrels, r) for m, r in systems.items()}
    n = len(next(iter(results.values()))["MRR"])
    print(f"{n} briefs with at least one relevant creator")
    print(harness.report(results, baseline="bm25"))


def _search(args) -> None:
    from sqlalchemy import select

    from creator_match import storage

    engine, searcher = _build(args.db)
    with engine.connect() as conn:
        titles = {r[0]: r[1] for r in conn.execute(
            select(storage.creator.c.channel_id, storage.creator.c.title))}
    for i, h in enumerate(searcher.search(args.brief, args.k, args.mode), 1):
        print(f"{i:>2}. {titles.get(h.channel_id, h.channel_id):<40} rrf={h.score:.4f} "
              f"bm25#{h.bm25_rank} dense#{h.dense_rank}")


if __name__ == "__main__":
    main()
