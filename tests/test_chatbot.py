"""Tests for NLP preprocessing, cosine similarity matching, and Flask endpoints."""

from pathlib import Path

import pytest

from app import create_app
from nlp_engine import FAQChatbotEngine

FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"


@pytest.fixture()
def engine():
    return FAQChatbotEngine.from_json(FAQ_PATH)


@pytest.fixture()
def client():
    app = create_app(FAQ_PATH)
    app.config["TESTING"] = True
    return app.test_client()


def test_preprocess_cleans_punctuation_and_stopwords(engine):
    tokens = engine.preprocess_text("How do I reset my forgotten password?!")
    assert "reset" in tokens
    assert "password" in tokens
    assert "?" not in tokens


def test_matching_paraphrased_question(engine):
    resp = engine.ask("How many tasks are required to get my certificate?")
    assert not resp.is_fallback
    assert "two or three" in resp.answer.lower()
    assert resp.confidence > 0.2


def test_matching_github_repo_question(engine):
    resp = engine.ask("What name should I use for my GitHub repository?")
    assert not resp.is_fallback
    assert "CodeAlpha_ProjectName" in resp.answer


def test_unrelated_query_triggers_fallback(engine):
    resp = engine.ask("quantum entanglement photon polarization equation")
    assert resp.is_fallback
    assert len(resp.suggestions) > 0


def test_greeting_response(engine):
    resp = engine.ask("Hello!")
    assert not resp.is_fallback
    assert resp.category == "Greeting"


def test_api_chat_endpoint(client):
    res = client.post("/api/chat", json={"message": "How do I contact support?"})
    assert res.status_code == 200
    data = res.get_json()
    assert "codealpha" in data["answer"].lower()
    assert data["confidence"] > 0.15
