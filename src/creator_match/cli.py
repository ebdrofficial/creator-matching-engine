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
    r = sub.add_parser("rerank-eval", help="evaluate cross-encoder and LambdaMART re-ranking")
    r.add_argument("--briefs", type=Path, default=Path("evalset/briefs.jsonl"))
    r.add_argument("--qrels", type=Path, default=Path("evalset/judgements.csv"))
    r.add_argument("--ce-model", default="BAAI/bge-reranker-base")
    r.add_argument("--depth", type=int, default=50)
    r.add_argument("--db", default=settings.database_url)
    args = p.parse_args()
    if args.cmd == "rerank-eval":
        return _rerank_eval(args)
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


def _rerank_eval(args) -> None:
    from collections import defaultdict

    from sqlalchemy import select

    from creator_match import storage
    from creator_match.eval import harness
    from creator_match.ranking.cross_encoder import CrossEncoder
    from creator_match.ranking.features import FEATURE_NAMES, compute_creator_features
    from creator_match.ranking.ltr import LTRModel, grouped_cv_rankings
    from creator_match.ranking.pipeline import ALL_FEATURES, build_candidates, rerank_document

    engine, searcher = _build(args.db)
    briefs = harness.load_briefs(args.briefs)
    qrels = harness.load_qrels(args.qrels)
    feats = compute_creator_features(engine)
    v = storage.video
    titles = defaultdict(list)
    with engine.connect() as conn:
        for cid, t in conn.execute(select(v.c.channel_id, v.c.title)
                                   .order_by(v.c.published_at.desc())):
            titles[cid].append(t)
        docs = {cid: rerank_document(t, d, titles[cid]) for cid, t, d in conn.execute(
            select(storage.creator.c.channel_id, storage.creator.c.title,
                   storage.creator.c.description))}
    cands = build_candidates(searcher, briefs, feats, docs, CrossEncoder(args.ce_model),
                             qrels, args.depth)

    def by_feature(name):
        out = defaultdict(list)
        for c in cands:
            out[c.brief_id].append(c)
        return {b: [c.channel_id for c in sorted(cs, key=lambda c: -c.feats[name])]
                for b, cs in out.items()}

    systems = {
        "hybrid": by_feature("rrf"),
        "hybrid + cross-encoder": by_feature("ce"),
        "LambdaMART (no CE)": grouped_cv_rankings(
            cands, [f for f in ALL_FEATURES if f != "ce"]),
        "LambdaMART (full)": grouped_cv_rankings(cands, ALL_FEATURES),
        "LambdaMART (query feats only)": grouped_cv_rankings(
            cands, [f for f in ALL_FEATURES if f not in FEATURE_NAMES]),
    }
    text_by_id = {b.id: b.text for b in briefs}
    for condensed in (False, True):
        results = {}
        for name, ranking in systems.items():
            by_text = {text_by_id[b]: r for b, r in ranking.items()}
            results[name] = harness.per_brief_scores(
                briefs, qrels, lambda t, m=by_text: m[t], condensed=condensed)
        print("\n### " + ("Condensed (judged only)" if condensed else "Standard (unjudged = 0)"))
        print(harness.report(results, baseline="hybrid"))
    full = LTRModel(ALL_FEATURES).fit(cands)
    print("\nFeature importance (gain share, model trained on all briefs):")
    for f, g in full.importance().items():
        print(f"  {f:<18} {g:.3f}")
    judged = sum(c.grade is not None for c in cands)
    print(f"\n{len(cands)} candidates, {judged} judged ({judged / len(cands):.0%})")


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
