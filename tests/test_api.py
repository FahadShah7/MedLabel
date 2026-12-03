import pytest
from fastapi.testclient import TestClient

from src.app import app, state


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the "with" runs startup, so the model loads
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["corpus_size"] > 0


def test_root_serves_console(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert 'href="/docs"' in r.text


def test_model_loaded_with_expected_classes(client):
    assert list(state["model"].classes_) == ["maybe", "no", "yes"]


def test_predict_returns_valid_label(client):
    r = client.post("/predict", json={"question": "Does aspirin reduce the risk of heart attack?"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"yes", "no", "maybe"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["context_source"] == "retrieved"
    assert "probabilities" in body
    assert set(body["probabilities"].keys()) == {"yes", "no", "maybe"}
    assert round(sum(body["probabilities"].values()), 2) == 1.0
    assert body["needs_review"] is (body["confidence"] < 0.55)


def test_predict_uses_provided_context(client):
    r = client.post(
        "/predict",
        json={
            "question": "Does exercise help depression?",
            "context": "Exercise reduced symptoms.",
        },
    )
    assert r.status_code == 200
    assert r.json()["context_source"] == "provided"


def test_predict_rejects_short_question(client):
    assert client.post("/predict", json={"question": "hi"}).status_code == 422


def test_predict_rejects_missing_question(client):
    assert client.post("/predict", json={}).status_code == 422


def test_predict_rejects_whitespace_question(client):
    assert client.post("/predict", json={"question": "     "}).status_code == 422


def test_explain_returns_three_passages(client):
    r = client.post("/explain", json={"question": "Does smoking cause lung cancer?"})
    assert r.status_code == 200
    passages = r.json()["passages"]
    assert len(passages) == 3
    for p in passages:
        assert isinstance(p["pubid"], int)
        assert isinstance(p["score"], float)
        assert len(p["passage"].strip()) > 0


def test_predict_with_unseen_vocabulary(client):
    r = client.post(
        "/predict",
        json={"question": "Does zzzquantumnanobio therapy prevent pseudopseudohypoparathyroidism?"},
    )
    assert r.status_code == 200
    assert r.json()["label"] in {"yes", "no", "maybe"}


def test_metrics_counts_requests(client):
    before = client.get("/metrics").json()["request_count"]
    r = client.get("/health")
    assert "x-response-time-ms" in r.headers
    metrics_data = client.get("/metrics").json()
    assert metrics_data["request_count"] > before
    assert metrics_data["avg_latency_ms"] >= 0.0


def test_stats_tracks_requests_per_endpoint(client):
    before = client.get("/stats").json()
    client.post("/predict", json={"question": "Does aspirin reduce the risk of heart attack?"})
    after = client.get("/stats").json()
    assert after["request_count"] >= before["request_count"] + 2
    assert after["by_endpoint"]["/predict"]["count"] >= 1
    assert after["avg_latency_ms"] > 0
    assert sum(after["predicted_labels"].values()) > sum(before["predicted_labels"].values())


def test_stats_counts_errors(client):
    before = client.get("/stats").json()["error_count"]
    client.post("/predict", json={"question": "hi"})
    assert client.get("/stats").json()["error_count"] == before + 1
