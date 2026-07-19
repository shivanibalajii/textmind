"""
tests/test_api.py
------------------
Basic integration tests for the TextMind API using FastAPI's TestClient.

Note: these tests load real transformer models on first run, so the first
test in the session will be slow (model download + load). Subsequent runs
use the Hugging Face cache and are much faster.

Run with:
    pytest tests/test_api.py -v
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert "models_loaded" in body


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "docs" in response.json()


def test_analyze_positive_sentiment():
    response = client.post("/analyze", json={"text": "I absolutely love this product, it's fantastic!"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["sentiment"]["label"] in ("POSITIVE", "NEGATIVE", "NEUTRAL")
    assert 0.0 <= body["sentiment"]["score"] <= 1.0


def test_analyze_negative_sentiment():
    response = client.post("/analyze", json={"text": "This is the worst experience I have ever had, terrible service."})
    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"]["label"] == "NEGATIVE"


def test_analyze_extracts_entities():
    response = client.post(
        "/analyze",
        json={"text": "Tim Cook announced the new iPhone at an Apple event in Cupertino."},
    )
    assert response.status_code == 200
    entities = response.json()["entities"]
    assert isinstance(entities, list)
    assert len(entities) > 0


def test_analyze_rejects_empty_text():
    response = client.post("/analyze", json={"text": ""})
    assert response.status_code == 400
    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "TEXT_TOO_SHORT"


def test_analyze_rejects_too_long_text():
    long_text = "word " * 2000  # ~10,000 chars, over the 5000 limit
    response = client.post("/analyze", json={"text": long_text})
    assert response.status_code == 400
    assert response.json()["error_code"] == "TEXT_TOO_LONG"


def test_analyze_missing_text_field():
    response = client.post("/analyze", json={})
    # TextMind normalizes FastAPI's default 422 validation shape into its
    # own error schema (Section 5.2.2 of the spec) — 400 + MISSING_REQUIRED_FIELD.
    assert response.status_code == 400
    body = response.json()
    assert body["status"] == "error"
    assert body["error_code"] == "MISSING_REQUIRED_FIELD"


def test_analyze_summarizes_long_text():
    long_text = (
        "Online marketplaces today are flooded with customer feedback, and one "
        "online marketplace in particular has been struggling to keep up. " * 12
    )
    response = client.post("/analyze", json={"text": long_text, "include_summary": True})
    assert response.status_code == 200
    body = response.json()
    assert body["summary"] is not None
    assert len(body["summary"]) < len(long_text)


def test_analyze_skips_summary_for_short_text():
    response = client.post("/analyze", json={"text": "Short text example.", "include_summary": True})
    assert response.status_code == 200
    assert response.json()["summary"] is None


def test_batch_analyze():
    response = client.post(
        "/analyze/batch",
        json={"texts": ["I love this!", "I hate this."]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["results"]) == 2


def test_batch_analyze_rejects_empty_list():
    response = client.post("/analyze/batch", json={"texts": []})
    assert response.status_code == 400
