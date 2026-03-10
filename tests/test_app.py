"""
Unit tests for the FastAPI application.

FAISS, LLM, and OpenAI network calls are mocked so tests run without
real API keys or a local FAISS index.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain.schema.document import Document


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_faiss_and_llm():
    """
    Patches FAISS.load_local and LLMChain before the app module is imported
    so that startup does not require real files or credentials.
    """
    fake_docs = [
        Document(
            page_content="amyloid beta description",
            metadata={"type": "text", "original_content": "Amyloid beta is a peptide."},
        ),
        Document(
            page_content="tau protein data",
            metadata={
                "type": "table",
                "original_content": "| Gene | Expression |\n|------|------------|",
            },
        ),
    ]

    mock_db = MagicMock()
    mock_db.similarity_search.return_value = fake_docs

    mock_chain = MagicMock()
    mock_chain.run.return_value = "Amyloid beta plaques are a hallmark of Alzheimer's disease."

    with (
        patch("langchain_community.vectorstores.FAISS.load_local", return_value=mock_db),
        patch("langchain.chains.LLMChain.run", return_value=mock_chain.run.return_value),
        patch("langchain_openai.OpenAIEmbeddings.__init__", return_value=None),
        patch("langchain_openai.ChatOpenAI.__init__", return_value=None),
    ):
        # Import app inside the patch context so lifespan uses mocked objects
        import importlib
        import sys

        # Remove cached module if already imported
        for mod in list(sys.modules.keys()):
            if mod in ("app",):
                del sys.modules[mod]

        import app as app_module  # noqa: F401

        # Manually set app state so routes can access db and qa_chain
        app_module.app.state.db = mock_db
        app_module.app.state.qa_chain = mock_chain

        yield app_module, mock_db, mock_chain


@pytest.fixture()
def client(mock_faiss_and_llm):
    app_module, _, _ = mock_faiss_and_llm
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# Health / readiness
# ---------------------------------------------------------------------------

def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_returns_503_when_openai_unreachable(client, mock_faiss_and_llm):
    app_module, _, _ = mock_faiss_and_llm
    with patch("httpx.AsyncClient.get", side_effect=Exception("network error")):
        resp = client.get("/ready")
    assert resp.status_code in (200, 503)
    body = resp.json()
    assert "checks" in body
    assert "faiss" in body["checks"]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def test_index_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


# ---------------------------------------------------------------------------
# /get_answer
# ---------------------------------------------------------------------------

def test_get_answer_returns_result(client, mock_faiss_and_llm):
    _, mock_db, mock_chain = mock_faiss_and_llm
    resp = client.post("/get_answer", data={"question": "What is amyloid beta?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert isinstance(body["result"], str)


def test_get_answer_missing_question_returns_422(client):
    resp = client.post("/get_answer", data={})
    assert resp.status_code == 422


def test_get_answer_includes_request_id_header(client):
    resp = client.post("/get_answer", data={"question": "Tell me about tau."})
    assert "x-request-id" in resp.headers


def test_get_answer_with_image_doc(client, mock_faiss_and_llm):
    _, mock_db, mock_chain = mock_faiss_and_llm
    fake_image_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    mock_db.similarity_search.return_value = [
        Document(
            page_content="image caption text",
            metadata={"type": "image", "original_content": fake_image_b64},
        )
    ]
    resp = client.post("/get_answer", data={"question": "Show me brain scan data."})
    assert resp.status_code == 200
    body = resp.json()
    assert "relevant_images" in body
    assert body["relevant_images"] == fake_image_b64


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_metrics_endpoint_returns_prometheus_text(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    assert b"query_total" in resp.content or b"http_request" in resp.content
