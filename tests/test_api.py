from fastapi.testclient import TestClient

from creator_match.api.app import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_search_validates():
    assert client.post("/search", json={"text": ""}).status_code == 422
    assert client.post("/search", json={"text": "modest fashion UK"}).status_code == 200
