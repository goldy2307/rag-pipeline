import pytest
from fastapi.testclient import TestClient

import api as api_module
from rag.service import Config, RagService


@pytest.fixture
def client(tmp_path, docs_dir, monkeypatch):
    monkeypatch.setenv("RAG_DOCS", docs_dir)
    monkeypatch.setenv("RAG_DB", str(tmp_path / "chroma"))
    with TestClient(api_module.app) as c:      # runs lifespan -> builds default index
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_documents_lists_all_five(client):
    assert len(client.get("/documents").json()) == 5


def test_ask_returns_answer_with_verifiable_span(client, docs_dir):
    r = client.post("/ask", json={"question": "What is the daily meal allowance when travelling?"})
    assert r.status_code == 200
    body = r.json()
    assert "70 dollars" in body["answer"] and not body["abstained"]
    text = open(f"{docs_dir}/expense_policy.md", encoding="utf-8").read()
    for s in body["sources"]:
        assert text[s["start"]:s["end"]] == s["quote"]


def test_ask_abstains_when_out_of_scope(client):
    body = client.post("/ask", json={"question": "What is the capital of France?"}).json()
    assert body["abstained"] and body["sources"] == []


def test_alternate_config_builds_its_own_index(client):
    r = client.post("/ask", json={"question": "How long is the probation period?",
                                  "embedder": "hash-word", "strategy": "sentence", "size": 300})
    assert r.status_code == 200 and "six months" in r.json()["answer"]


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "x" * 501},
    {"question": "hi", "k": 0},
    {"question": "hi", "size": 100, "overlap": 100},
    {"question": "hi", "embedder": "st:evil/model"},
    {"question": "hi", "strategy": "magic"},
])
def test_invalid_requests_rejected(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_service_rejects_blank_question(tmp_path, docs_dir):
    with pytest.raises(ValueError):
        RagService(docs_dir, str(tmp_path / "db")).ask("   ", Config())
