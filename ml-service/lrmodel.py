"""Pure-Python scorer for the exported TF-IDF + logistic regression model.

Mirrors scikit-learn's TfidfVectorizer(lowercase, stop_words='english', ngram_range=(1, 2),
sublinear_tf=True, norm='l2') followed by LogisticRegression. Verified against sklearn's own
probabilities in tests/test_lrmodel.py (model/golden.json).
"""
import json
import math
import re
from pathlib import Path

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


class LRModel:
    def __init__(self, spec: dict):
        self.spec = spec
        self.threshold = spec["threshold"]
        self.intercept = spec["intercept"]
        self.stop = frozenset(spec["stop_words"])
        self.index = {t: i for i, t in enumerate(spec["terms"])}
        self.idf = spec["idf"]
        self.coef = spec["coef"]

    @classmethod
    def load(cls, path) -> "LRModel":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _terms(self, text: str):
        """Unigrams, then bigrams over the stop-word-filtered token list (as sklearn does)."""
        toks = [t for t in _TOKEN.findall(text.lower()) if t not in self.stop]
        yield from toks
        for a, b in zip(toks, toks[1:]):
            yield f"{a} {b}"

    def contributions(self, text: str) -> dict:
        """Per-term contribution to the logit: coef * (normalised tf-idf)."""
        counts = {}
        for t in self._terms(text):
            i = self.index.get(t)
            if i is not None:
                counts[i] = counts.get(i, 0) + 1
        x = {i: (1.0 + math.log(c)) * self.idf[i] for i, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in x.values()))
        if norm == 0:
            return {}
        terms = self.spec["terms"]
        return {terms[i]: self.coef[i] * v / norm for i, v in x.items()}

    def predict(self, text: str) -> dict:
        contrib = self.contributions(text)
        logit = self.intercept + sum(contrib.values())
        p = 1.0 / (1.0 + math.exp(-logit)) if logit > -700 else 0.0
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:8]
        return {
            "probability": p,
            "flagged": p >= self.threshold,
            "threshold": self.threshold,
            "top_terms": [{"term": t, "weight": round(w, 4)} for t, w in top],
        }
