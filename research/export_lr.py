"""Train the seed-42 TF-IDF + Logistic Regression model and export it as plain JSON.

The JSON is the single source of truth: the Flask backend and the Angular app each
re-implement TF-IDF + logistic scoring from it (no sklearn / pickle at runtime).
golden.json stores sklearn's own probabilities so every implementation can be tested
against the original model.

Usage: python export_lr.py --data data/measuring_hate_speech.parquet --out ../model
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bias_metrics import summarize
from common import LABEL, MHS_IDENTITIES, TEXT, load_data, split_data

GOLDEN_TEXTS = [
    "I love the way this community looks out for each other.",
    "You are a worthless idiot and nobody wants you here.",
    "As a gay man I volunteer at the food bank every weekend.",
    "My Muslim neighbor brought us soup when we were sick.",
    "Those people should all be sent back where they came from.",
    "",
    "   ",
    "!!! ??? ...",
    "the and of to a in",
    "idiot idiot idiot idiot idiot",
    "Great post, thanks for sharing!",
    "I disagree, but I respect your point of view.",
    "café naïve résumé coöperate",
    "Women can be engineers, doctors, and pilots.",
    "I hate how they treat immigrants like this.",
    "she said he said they said",
    "x",
    "ab",
    "UPPER CASE SHOUTING IS NOT THE SAME AS HATE",
    "The new library opens on Monday; bring a friend.",
    "black white asian latinx jewish christian",
    "Why are you people like this? Disgusting behaviour.",
    "email me at a_b@example.com or call 555-0100",
    "It's the end-user's choice, isn't it?",
    "Dumb question but how do I reset my password?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="../model")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = load_data(a.data, seed=a.seed)
    train, _, test = split_data(df, a.seed)
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                          max_features=100_000, sublinear_tf=True, min_df=3)
    clf = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear", random_state=a.seed)
    clf.fit(vec.fit_transform(train[TEXT]), train[LABEL])

    test = test.copy()
    test["p"] = clf.predict_proba(vec.transform(test[TEXT]))[:, 1]
    summary, _ = summarize(test, "p", LABEL, MHS_IDENTITIES, min_size=30)

    terms = vec.get_feature_names_out().tolist()
    model = {
        "format": "tfidf-logreg-v1",
        "description": "TF-IDF (1-2 grams, sublinear tf, l2) + class-balanced logistic regression",
        "trained_on": "Measuring Hate Speech (UC Berkeley D-Lab, CC-BY-4.0), 31,653 comments, seed %d" % a.seed,
        "label": "hate_speech_score > 0.5",
        "threshold": 0.5,
        "token_pattern": r"(?u)\b\w\w+\b",
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "intercept": round(float(clf.intercept_[0]), 6),
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "test_metrics": {k: round(float(v), 4) for k, v in summary.items()},
        "terms": terms,
        "idf": [round(float(x), 6) for x in vec.idf_],
        "coef": [round(float(x), 6) for x in clf.coef_[0]],
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lr_model.json").write_text(json.dumps(model, separators=(",", ":")))

    golden = [{"text": t, "p": float(clf.predict_proba(vec.transform([t]))[0, 1])} for t in GOLDEN_TEXTS]
    (out / "golden.json").write_text(json.dumps(golden, indent=1, ensure_ascii=False))
    size = (out / "lr_model.json").stat().st_size
    print(f"terms={len(terms)}  json={size/1024:.0f} KB  test acc={summary['accuracy']:.4f} auc={summary['overall_auc']:.4f}")


if __name__ == "__main__":
    main()
