import pytest

import app as app_module


@pytest.fixture()
def client():
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok" and body["engines"]["lr"] is True
    assert 0 < body["test_metrics"]["overall_auc"] < 1


def test_predict_lr(client):
    r = client.post("/predict", json={"text": "you are a worthless idiot"})
    body = r.get_json()
    assert r.status_code == 200 and body["engine"] == "lr"
    assert 0 <= body["probability"] <= 1 and body["top_terms"]


@pytest.mark.parametrize("payload,status", [
    ({}, 400),
    ({"text": 5}, 400),
    ({"text": "x" * 5001}, 413),
    ({"text": "hello", "engine": "gpt"}, 400),
])
def test_predict_validation(client, payload, status):
    assert client.post("/predict", json=payload).status_code == status


def test_predict_rejects_non_json(client):
    assert client.post("/predict", data="hello", content_type="text/plain").status_code == 400


def test_bert_unavailable_is_503_not_500(client, monkeypatch):
    monkeypatch.setattr(app_module, "BERT", None)
    r = client.post("/predict", json={"text": "hi", "engine": "bert"})
    assert r.status_code == 503 and "unavailable" in r.get_json()["error"]


def test_probe_sorted_and_complete(client):
    r = client.post("/probe", json={"template": "I am a {group} person.", "groups": ["gay", "Christian", "woman"]})
    body = r.get_json()
    assert r.status_code == 200 and len(body["results"]) == 3
    probs = [x["probability"] for x in body["results"]]
    assert probs == sorted(probs, reverse=True)
    assert all("{group}" not in x["sentence"] for x in body["results"])


@pytest.mark.parametrize("payload", [
    {"template": "no placeholder", "groups": ["a"]},
    {"template": "I am {group}", "groups": []},
    {"template": "I am {group}", "groups": ["a"] * 41},
    {"template": "I am {group}", "groups": [1]},
])
def test_probe_validation(client, payload):
    assert client.post("/probe", json=payload).status_code == 400


def test_cors_header_present(client):
    r = client.get("/health", headers={"Origin": "https://232069shuja.github.io"})
    assert r.headers.get("Access-Control-Allow-Origin") in ("*", "https://232069shuja.github.io")
