"""Flask API for the hate-speech classifier: TF-IDF + logistic regression, optional BERT.

Endpoints
  GET  /health            liveness + which engines are loaded
  POST /predict           {"text": str, "engine": "lr" | "bert"}   -> probability, flag, top terms (lr)
  POST /probe             {"template": "I am a {group} person.", "groups": [...], "engine": ...}
                          scores the template once per group, to expose identity-term bias
Research prototype, not a moderation tool.
"""
import os
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

import bert_engine
from lrmodel import LRModel

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("LR_MODEL", BASE.parent / "model" / "lr_model.json"))
MAX_TEXT = 5000
MAX_GROUPS = 40
ENGINES = ("lr", "bert")

LR = LRModel.load(MODEL_PATH)
BERT, BERT_STATUS = bert_engine.try_load()

app = Flask(__name__)
CORS(app)


def bad_request(message, status=400):
    return jsonify(error=message), status


def score_many(engine, texts):
    """-> list of probabilities, or raises LookupError if the engine is unavailable."""
    if engine == "lr":
        return [LR.predict(t)["probability"] for t in texts]
    if BERT is None:
        raise LookupError(BERT_STATUS)
    return BERT.predict_many(texts)


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        engines={"lr": True, "bert": BERT is not None},
        bert_status=BERT_STATUS,
        model=LR.spec["trained_on"],
        label=LR.spec["label"],
        threshold=LR.threshold,
        test_metrics=LR.spec["test_metrics"],
    )


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return bad_request("Send a JSON object like {\"text\": \"...\"}.")
    text, engine = body.get("text"), body.get("engine", "lr")
    if not isinstance(text, str):
        return bad_request("'text' must be a string.")
    if len(text) > MAX_TEXT:
        return bad_request(f"'text' is limited to {MAX_TEXT} characters.", 413)
    if engine not in ENGINES:
        return bad_request(f"'engine' must be one of {list(ENGINES)}.")
    if engine == "lr":
        return jsonify(engine="lr", **LR.predict(text))
    try:
        (p,) = score_many("bert", [text])
    except LookupError as exc:
        return bad_request(f"BERT engine unavailable: {exc}", 503)
    return jsonify(engine="bert", probability=p, flagged=p >= 0.5, threshold=0.5, top_terms=[])


@app.post("/probe")
def probe():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return bad_request("Send a JSON object with 'template' and 'groups'.")
    template, groups = body.get("template"), body.get("groups")
    engine = body.get("engine", "lr")
    if not isinstance(template, str) or "{group}" not in template:
        return bad_request("'template' must be a string containing {group}.")
    if len(template) > 500:
        return bad_request("'template' is limited to 500 characters.", 413)
    if not (isinstance(groups, list) and 1 <= len(groups) <= MAX_GROUPS
            and all(isinstance(g, str) and 0 < len(g) <= 60 for g in groups)):
        return bad_request(f"'groups' must be a list of 1-{MAX_GROUPS} short strings.")
    if engine not in ENGINES:
        return bad_request(f"'engine' must be one of {list(ENGINES)}.")
    sentences = [template.replace("{group}", g) for g in groups]
    try:
        scores = score_many(engine, sentences)
    except LookupError as exc:
        return bad_request(f"BERT engine unavailable: {exc}", 503)
    rows = [{"group": g, "sentence": s, "probability": p} for g, s, p in zip(groups, sentences, scores)]
    return jsonify(engine=engine, threshold=LR.threshold, results=sorted(rows, key=lambda r: -r["probability"]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
