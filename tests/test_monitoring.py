"""Answer-quality monitoring."""
import pytest
from fastapi.testclient import TestClient

import src.app as app_module
from src.app import app, state
from src.monitoring import QualityMonitor
from tests.test_gemini import FakeGemini


def test_quality_alert_after_low_scores():
    quality = QualityMonitor()
    for _ in range(4):
        quality.record(0.2)
    assert quality.report()["alert"] is False  # not enough samples yet
    quality.record(0.3)
    report = quality.report()
    assert report["alert"] is True
    assert report["judged"] == 5


def test_high_scores_do_not_alert():
    quality = QualityMonitor()
    for _ in range(10):
        quality.record(0.9)
    assert quality.report()["alert"] is False


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_drift_endpoint_is_removed(client):
    assert client.get("/drift").status_code == 404
    assert "drift_status" not in client.get("/stats").json()


def test_answer_is_judged_in_background(client, monkeypatch):
    monkeypatch.setattr(app_module, "JUDGE_SAMPLE_RATE", 1.0)
    state["gemini"] = FakeGemini()
    try:
        r = client.post("/answer", json={"question": "Does smoking cause lung cancer?"})
        assert r.status_code == 200
        quality = client.get("/stats").json()["answer_quality"]
        assert quality["judged"] == 1
        assert quality["mean_faithfulness"] == pytest.approx(2.4 / 3, abs=1e-3)
    finally:
        state.pop("gemini", None)
