"""The exported pure-Python scorer must reproduce sklearn's original probabilities."""
import json
from pathlib import Path

import pytest

from lrmodel import LRModel

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
MODEL = LRModel.load(MODEL_DIR / "lr_model.json")
GOLDEN = json.loads((MODEL_DIR / "golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: repr(c["text"][:30]))
def test_matches_sklearn(case):
    assert MODEL.predict(case["text"])["probability"] == pytest.approx(case["p"], abs=1e-4)


def test_empty_text_falls_back_to_intercept():
    p = MODEL.predict("")["probability"]
    assert 0 < p < 1


def test_top_terms_sorted_by_magnitude():
    terms = MODEL.predict("you are a worthless idiot, what a disgusting person")["top_terms"]
    weights = [abs(t["weight"]) for t in terms]
    assert weights == sorted(weights, reverse=True) and terms


def test_insult_scores_higher_than_praise():
    assert MODEL.predict("you pathetic idiot")["probability"] > MODEL.predict("thank you for the helpful answer")["probability"]
