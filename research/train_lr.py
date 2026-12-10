"""TF-IDF + Logistic Regression baseline (the paper's classical model)."""
import argparse, time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import TEXT, LABEL, load_data, split_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="mhs", choices=["mhs", "jigsaw"])
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--max-features", type=int, default=100_000)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_data(a.data, a.max_rows, a.seed, a.dataset)
    train, val, test = split_data(df, a.seed)
    print(f"train={len(train)} val={len(val)} test={len(test)} toxic_rate={train[LABEL].mean():.3f}")

    t0 = time.time()
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                          max_features=a.max_features, sublinear_tf=True, min_df=3)
    Xtr = vec.fit_transform(train[TEXT])
    clf = LogisticRegression(class_weight="balanced", C=a.C, solver="liblinear", random_state=a.seed)
    clf.fit(Xtr, train[LABEL])
    print(f"fit in {time.time()-t0:.0f}s")

    for name, part in (("val", val), ("test", test)):
        p = clf.predict_proba(vec.transform(part[TEXT]))[:, 1]
        pd.DataFrame({"id": part["id"], "prob": p}).to_csv(out / f"lr_{name}_preds.csv", index=False)
    joblib.dump({"vectorizer": vec, "model": clf}, out / "lr_model.joblib")
    print("saved predictions to", out)


if __name__ == "__main__":
    main()
