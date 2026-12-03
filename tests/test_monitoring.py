"""Drift and answer-quality monitoring."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.app as app_module
from src.app import app, state
from src.monitoring import MIN_SAMPLES, DriftMonitor, QualityMonitor, psi
from tests.test_gemini import FakeGemini

TRAIN_QUESTIONS = [
    "Does aspirin reduce the risk of heart attack in older adults?",
    "Is vitamin D deficiency associated with depression?",
    "Do statins lower mortality after stroke?",
    "Is smoking a risk factor for lung cancer in women?",
    "Does exercise improve outcomes after cardiac surgery?",
] * 10


@pytest.fixture()
def monitor():
    vocab = {w: i for i, w in enumerate(
        " ".join(TRAIN_QUESTIONS).lower().replace("?", "").split()
    )}
    labels = ["yes", "no", "maybe", "yes", "no"] * 10
    return DriftMonitor(TRAIN_QUESTIONS, labels, vocab, ["maybe", "no", "yes"])


def test_psi_is_zero_for_identical_and_large_for_shifted():
    assert psi([10, 20, 30], [1, 2, 3]) == pytest.approx(0.0, abs=1e-9)
    assert psi([10, 20, 30], [30, 20, 1]) > 0.25


def test_needs_minimum_samples(monitor):
    for q in TRAIN_QUESTIONS[: MIN_SAMPLES - 1]:
        monitor.observe(q, "yes")
    assert monitor.report()["status"] == "insufficient_data"


def test_in_distribution_traffic_is_ok(monitor):
    labels = ["yes", "no", "maybe", "yes", "no"] * 10
    for q, lbl in zip(TRAIN_QUESTIONS, labels):
        monitor.observe(q, lbl)
    report = monitor.report()
    assert report["status"] == "ok"
    assert report["checks"]["out_of_vocabulary_rate"]["value"] == pytest.approx(0.0)


def test_unfamiliar_long_questions_and_label_shift_raise_drift(monitor):
    odd = "quantum blockchain cryptocurrency portfolio volatility hedging strategy " * 4
    for _ in range(MIN_SAMPLES):
        monitor.observe(odd, "maybe")
    checks = monitor.report()["checks"]
    assert monitor.report()["status"] == "drift"
    assert checks["out_of_vocabulary_rate"]["status"] == "drift"
    assert checks["question_length_psi"]["status"] == "drift"
    assert checks["predicted_label_psi"]["status"] == "drift"


def test_quality_alert_after_low_scores():
    quality = QualityMonitor()
    for _ in range(4):
        quality.record(0.2)
    assert quality.report()["alert"] is False  # not enough samples yet
    quality.record(0.3)
    report = quality.report()
    assert report["alert"] is True
    assert report["judged"] == 5


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_drift_endpoint_reports_after_predictions(client):
    assert client.get("/drift").json()["status"] == "insufficient_data"
    sample = pd.read_csv("data/sample.csv")["question"].tolist()
    for q in (sample * 2)[:MIN_SAMPLES]:
        assert client.post("/predict", json={"question": q}).status_code == 200
    report = client.get("/drift").json()
    assert report["window_size"] == MIN_SAMPLES
    assert report["status"] in {"ok", "warning", "drift"}
    assert set(report["checks"]) == {
        "question_length_psi",
        "out_of_vocabulary_rate",
        "predicted_label_psi",
    }
    assert client.get("/stats").json()["drift_status"] == report["status"]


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
