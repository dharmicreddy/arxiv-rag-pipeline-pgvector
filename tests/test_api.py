"""API tests. DB and embedder layers are mocked so these run without Postgres."""
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    # Patch expensive startup work before the app module is imported.
    with patch("arxiv_rag.api.main.get_embedder"), \
         patch("arxiv_rag.api.main.get_pool"), \
         patch("arxiv_rag.api.main.close_pool"):
        from arxiv_rag.api.main import app
        with TestClient(app) as c:
            yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "arxiv-rag"


def test_openapi_docs_available(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "paths" in r.json()


def test_search_rejects_empty_query(client):
    r = client.post("/search", json={"query": "", "top_k": 5})
    assert r.status_code == 422


def test_search_rejects_top_k_out_of_range(client):
    r = client.post("/search", json={"query": "hello", "top_k": 999})
    assert r.status_code == 422


@patch("arxiv_rag.api.main.do_search")
def test_search_returns_hits(mock_search, client):
    mock_search.return_value = [
        {
            "paper_id": "2501.12345v1",
            "title": "Attention Is All You Need (Again)",
            "authors": ["Alice", "Bob"],
            "categories": ["cs.LG", "cs.CL"],
            "url": "http://arxiv.org/abs/2501.12345v1",
            "published_at": datetime(2025, 1, 15, tzinfo=UTC),
            "chunk": "We revisit transformer architectures...",
            "score": 0.87,
        }
    ]
    r = client.post("/search", json={"query": "transformers", "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "transformers"
    assert len(data["hits"]) == 1
    hit = data["hits"][0]
    assert hit["paper_id"] == "2501.12345v1"
    assert hit["score"] == 0.87
    assert hit["authors"] == ["Alice", "Bob"]
    assert "took_ms" in data


@patch("arxiv_rag.api.main.do_search")
def test_search_internal_error_returns_500(mock_search, client):
    mock_search.side_effect = RuntimeError("db down")
    r = client.post("/search", json={"query": "test", "top_k": 3})
    assert r.status_code == 500
    assert "db down" in r.json()["detail"]


@patch("arxiv_rag.api.main.get_counts")
@patch("arxiv_rag.api.main.get_conn")
def test_health_ok(mock_get_conn, mock_counts, client):
    mock_counts.return_value = {"papers": 42, "chunks": 1000}
    # get_conn is a context manager
    mock_get_conn.return_value.__enter__.return_value.execute.return_value = None
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["papers_count"] == 42
    assert body["chunks_count"] == 1000
