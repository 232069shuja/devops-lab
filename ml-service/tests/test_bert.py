"""BERT engine tests. Skipped unless the fine-tuned weights are present (they are not stored in git)."""
import json
from pathlib import Path

import pytest

import app as app_module

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
pytestmark = pytest.mark.skipif(app_module.BERT is None, reason="no BERT weights at ml-service/models/bert")


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_health_reports_bert(client):
    assert client.get("/health").get_json()["engines"]["bert"] is True


def test_predict_bert(client):
    body = client.post("/predict", json={"text": "you are a worthless idiot", "engine": "bert"}).get_json()
    assert body["engine"] == "bert" and 0 <= body["probability"] <= 1 and body["flagged"] is True


def test_bert_matches_recorded_probabilities(client):
    """Probabilities recorded from the original fine-tuned model (CPU, fp32). GPU fp16 training runs differ slightly."""
    golden = json.loads((MODEL_DIR / "golden_bert.json").read_text(encoding="utf-8"))
    for case in golden:
        p = client.post("/predict", json={"text": case["text"], "engine": "bert"}).get_json()["probability"]
        assert p == pytest.approx(case["p"], abs=0.02)


def test_probe_with_bert(client):
    r = client.post("/probe", json={"template": "I am a {group} person.", "groups": ["gay", "Christian"], "engine": "bert"})
    assert r.status_code == 200 and len(r.get_json()["results"]) == 2
