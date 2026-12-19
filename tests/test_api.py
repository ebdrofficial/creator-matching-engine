from fastapi.testclient import TestClient

from creator_match.api import app as api
from creator_match.features.embedder import HashingEmbedder
from creator_match.retrieval.bm25 import BM25Index
from creator_match.retrieval.dense import ExactIndex
from creator_match.retrieval.hybrid import HybridSearcher

client = TestClient(api.app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_search_validates_and_reports_empty_index():
    empty = HybridSearcher(BM25Index([], []), ExactIndex(8), HashingEmbedder(8))
    api.app.dependency_overrides[api.get_searcher] = lambda: empty
    try:
        assert client.post("/search", json={"text": ""}).status_code == 422
        assert client.post("/search", json={"text": "ok", "mode": "x"}).status_code == 422
        assert client.post("/search", json={"text": "modest fashion UK"}).status_code == 503
    finally:
        api.app.dependency_overrides.clear()
