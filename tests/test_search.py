import os
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from creator_match import storage
from creator_match.api import app as api
from creator_match.features.build import build_searcher
from creator_match.features.embedder import HashingEmbedder
from creator_match.features.profiles import pool_profile, recency_weights
from creator_match.ingest.models import Creator, Video
from creator_match.retrieval.bm25 import BM25Index, tokenize
from creator_match.retrieval.dense import ExactIndex

NOW = datetime(2026, 12, 1, tzinfo=UTC)

CORPUS = {
    "UCfashion": ("Hijab Diaries", ["modest fashion haul", "hijab styling tutorial", "abaya try on"]),
    "UCfood": ("Halal Eats London", ["halal burger review", "best halal food london", "street food"]),
    "UCtech": ("Deen Dev", ["coding vlog", "python tutorial", "building a quran app"]),
}


def seed(engine):
    creators = [Creator(channel_id=c, title=t) for c, (t, _) in CORPUS.items()]
    videos = [
        Video(video_id=f"{c}{i}", channel_id=c, title=title, published_at=NOW - timedelta(days=i))
        for c, (_, titles) in CORPUS.items() for i, title in enumerate(titles)
    ]
    storage.save_creators(engine, creators)
    storage.save_videos(engine, videos)


@pytest.fixture
def searcher(tmp_path):
    engine = storage.get_engine(f"sqlite:///{tmp_path}/s.db")
    seed(engine)
    return build_searcher(engine, HashingEmbedder(), now=NOW)


def test_recency_half_life():
    w = recency_weights([NOW, NOW - timedelta(days=30)], NOW, half_life_days=30)
    assert w == pytest.approx([1.0, 0.5])


def test_pool_profile_unit_norm_and_recency():
    old, new = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p = pool_profile(np.stack([old, new]), [NOW - timedelta(days=365), NOW], NOW, 30)
    assert np.linalg.norm(p) == pytest.approx(1.0)
    assert p[1] > 0.99  # the recent video dominates


def test_tokenize_drops_stopwords():
    assert tokenize("The Best of HALAL food!") == ["best", "halal", "food"]


def test_bm25_ranks_keyword_match_first():
    idx = BM25Index(["a", "b"], ["halal food review", "hijab fashion"])
    assert idx.search("halal restaurant")[0][0] == "a"
    assert idx.search("nothing matches") == []


def test_exact_index_upsert_and_order():
    idx = ExactIndex(2)
    idx.upsert(["x", "y"], np.array([[1, 0], [0, 1]], np.float32))
    idx.upsert(["x"], np.array([[0.6, 0.8]], np.float32))
    assert [d for d, _ in idx.search(np.array([0, 1], np.float32))] == ["y", "x"]


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_search_modes(searcher, mode):
    assert searcher.search("modest hijab fashion", k=3, mode=mode)[0].channel_id == "UCfashion"
    assert searcher.search("halal food in london", k=3, mode=mode)[0].channel_id == "UCfood"


def test_api_search(searcher):
    api.app.dependency_overrides[api.get_searcher] = lambda: searcher
    try:
        r = TestClient(api.app).post("/search", json={"text": "python coding", "top_k": 2})
        assert r.status_code == 200
        assert r.json()[0]["channel_id"] == "UCtech"
    finally:
        api.app.dependency_overrides.clear()


@pytest.mark.skipif(not os.getenv("CME_TEST_PG"), reason="set CME_TEST_PG to a Postgres URL")
def test_pgvector_matches_exact():
    from creator_match.retrieval.dense import PgVectorIndex

    engine = storage.get_engine(os.environ["CME_TEST_PG"])
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(200, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(200)]
    pg = PgVectorIndex(engine, 32, "test-model", ef_search=200)
    pg.upsert(ids, vecs)
    exact = ExactIndex(32)
    exact.upsert(ids, vecs)
    q = vecs[7]
    got = [d for d, _ in pg.search(q, 10)]
    want = [d for d, _ in exact.search(q, 10)]
    assert got[0] == "c7"
    assert len(set(got) & set(want)) >= 9  # HNSW is approximate; recall@10 >= 0.9


@pytest.mark.slow
def test_real_model_semantics():
    from creator_match.features.embedder import FastEmbedder

    e = FastEmbedder()
    docs = e.embed_documents(["hijab styling and abaya outfits", "halal burger restaurant review"])
    q = e.embed_query("modest fashion creator")
    assert docs[0] @ q > docs[1] @ q


def test_bm25_matches_hand_computed_score():
    import math

    idx = BM25Index(["a", "b"], ["halal halal food", "fashion"], k1=1.2, b=0.75)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    avgdl = 2.0
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl)
    want = idf * 2 * 2.2 / (2 + norm)
    assert idx.search("halal")[0][1] == pytest.approx(want)


def test_bm25_term_saturation():
    idx = BM25Index(["one", "many"], ["halal x x x x", "halal halal halal halal halal"])
    s = dict(idx.search("halal"))
    assert s["many"] > s["one"]
    assert s["many"] < 5 * s["one"]  # saturates; not linear in term frequency


def test_video_embeddings_are_cached(tmp_path):

    class Counting(HashingEmbedder):
        calls = 0

        def embed_documents(self, texts):
            Counting.calls += len(texts)
            return super().embed_documents(texts)

    engine = storage.get_engine(f"sqlite:///{tmp_path}/c.db")
    seed(engine)
    build_searcher(engine, Counting(), now=NOW)
    build_searcher(engine, Counting(), now=NOW)
    assert Counting.calls == 9  # second build embedded nothing new
