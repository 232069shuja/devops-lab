"""Compare models: classification + bias metrics on the shared test split.
Usage: python evaluate.py --data train.csv --preds lr=outputs/lr_test_preds.csv bert=outputs/bert_test_preds.csv"""
import argparse
from pathlib import Path
import pandas as pd
from bias_metrics import summarize
from common import LABEL, identities_for, load_data, split_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="mhs", choices=["mhs", "jigsaw"])
    ap.add_argument("--preds", nargs="+", required=True, help="name=path/to/test_preds.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-identities", action="store_true")
    ap.add_argument("--min-size", type=int, default=50)
    a = ap.parse_args()

    df = load_data(a.data, a.max_rows, a.seed, a.dataset)
    _, _, test = split_data(df, a.seed)
    idents = identities_for(a.dataset, df, a.all_identities)
    summaries, details = {}, []
    for item in a.preds:
        name, path = item.split("=", 1)
        p = pd.read_csv(path).rename(columns={"prob": name})
        d = test.merge(p, on="id", how="inner")  # BERT may use a capped test subset
        s, per = summarize(d, name, LABEL, idents, min_size=a.min_size)
        s["n_test"] = len(d)
        summaries[name] = s
        per.insert(0, "model", name)
        details.append(per)

    summ = pd.DataFrame(summaries).T
    per = pd.concat(details)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "summary_metrics.csv"); per.to_csv(out / "per_identity_metrics.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== Overall ===\n", summ.round(4))
    print("\n=== Subgroup AUC by identity ===\n",
          per.pivot(index="identity", columns="model", values="subgroup_auc").round(4))
    print("\n=== BPSN AUC (false-positive bias; higher is better) ===\n",
          per.pivot(index="identity", columns="model", values="bpsn_auc").round(4))
    print("\n=== FPR by identity (benign comments flagged toxic) ===\n",
          per.pivot(index="identity", columns="model", values="fpr").round(4))


if __name__ == "__main__":
    main()
