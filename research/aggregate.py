"""Aggregate multi-seed runs: mean +/- 95% CI per model, and paired BERT-minus-LR differences.

Expects outputs/seed<N>/{lr,bert}_test_preds.csv. Seed N is used for both the data split and
training, so each seed has its own test set; CIs are across seeds (t-interval).
Usage: python aggregate.py --data data/measuring_hate_speech.parquet --seeds 42 43 44 45 46
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from bias_metrics import summarize
from common import LABEL, identities_for, load_data, split_data


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="mhs")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args()

    df = load_data(a.data, dataset=a.dataset)
    idents = identities_for(a.dataset, df)
    summ_rows, per_rows = [], []
    for seed in a.seeds:
        _, _, test = split_data(df, seed)
        for model in ("lr", "bert"):
            p = pd.read_csv(Path(a.outputs) / f"seed{seed}" / f"{model}_test_preds.csv").rename(columns={"prob": model})
            d = test.merge(p, on="id")
            s, per = summarize(d, model, LABEL, idents)
            summ_rows.append({"seed": seed, "model": model, **s})
            per_rows.append(per.assign(seed=seed, model=model))
    summ = pd.DataFrame(summ_rows)
    per = pd.concat(per_rows)

    metrics = [c for c in summ.columns if c not in ("seed", "model")]
    lines = [f"# Multi-seed results ({len(a.seeds)} seeds: {a.seeds}); mean +/- 95% CI (t, across seeds)\n",
             "## Overall", "| metric | LR | BERT | BERT - LR (paired) |", "|---|---|---|---|"]
    wide = summ.pivot(index="seed", columns="model")
    for m in metrics:
        lr, bt = wide[m]["lr"], wide[m]["bert"]
        cells = [f"{ci95(v)[0]:.4f} +/- {ci95(v)[1]:.4f}" for v in (lr, bt, bt - lr)]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines += ["", "## Per identity: FPR and BPSN AUC, BERT minus LR (paired across seeds)",
              "Positive FPR diff = BERT flags MORE benign comments than LR. Bold = 95% CI excludes 0.",
              "| identity | FPR LR | FPR BERT | dFPR (BERT-LR) | BPSN LR | BPSN BERT | dBPSN | seeds BERT FPR>LR |", "|---|---|---|---|---|---|---|---|"]
    for ident in idents:
        sub = per[per.identity == ident]
        if sub.empty:
            continue
        w = sub.pivot(index="seed", columns="model")
        row = [ident]
        for key in ("fpr", "bpsn_auc"):
            lr, bt = w[key]["lr"], w[key]["bert"]
            d = bt - lr
            mean_d, h = ci95(d)
            sig = not np.isnan(h) and abs(mean_d) > h
            fmt = lambda v: f"{ci95(v)[0]:.3f}"
            dtxt = f"{mean_d:+.3f} +/- {h:.3f}"
            row += [fmt(lr), fmt(bt), f"**{dtxt}**" if sig else dtxt]
        row.append(f"{int((w['fpr']['bert'] > w['fpr']['lr']).sum())}/{len(w)}")
        lines.append("| " + " | ".join(row) + " |")

    out = "\n".join(lines)
    print(out)
    Path(a.outputs).mkdir(exist_ok=True)
    (Path(a.outputs) / "multiseed_summary.md").write_text(out + "\n")
    summ.to_csv(Path(a.outputs) / "multiseed_overall.csv", index=False)
    per.to_csv(Path(a.outputs) / "multiseed_per_identity.csv", index=False)


if __name__ == "__main__":
    main()
