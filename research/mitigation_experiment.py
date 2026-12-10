"""Mitigation test: do labels built from EQUAL numbers of liberal and conservative raters help?

On comments rated by both liberal and conservative annotators we build four training labels:
  pooled        majority vote over all raters (the standard recipe; dominated by the larger liberal group)
  balanced      hate if the mean of (liberal hate share, conservative hate share) >= 0.5, so each group counts equally
  liberal       majority of liberal raters only
  conservative  majority of conservative raters only
Each model is scored against three references on held-out comments: the liberal raters' label, the conservative
raters' label, and the dataset's own label (hate_speech_score > 0.5).
Alignment gap = metric against the liberal reference minus metric against the conservative reference.
A model that serves both groups equally well has a gap near zero.

Usage:
  python mitigation_experiment.py run --backend lr --seeds 42 43 44 45 46
  python mitigation_experiment.py analyze --backend lr
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from annotator_experiment import annotator_groups, fit_predict_bert, fit_predict_lr
from bias_metrics import summarize
from common import LABEL, MHS_IDENTITIES, TEXT, load_data

OUT = Path("outputs/mitigation")
VARIANTS = ["pooled", "balanced", "liberal", "conservative"]
REFS = ["liberal", "conservative", "dataset"]


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["comment_id", "annotator_id", "hatespeech", "annotator_ideology", "annotator_gender"]
    raw = pd.read_parquet(a.data)
    raw = raw[cols + [c for c in raw.columns if c.startswith("annotator_race_")]]
    raw["hate"] = (raw.hatespeech == 2).astype(int)
    groups = annotator_groups(raw)
    lib_ids, cons_ids = groups.index[groups["liberal"]], groups.index[groups["conservative"]]
    m_lib = raw[raw.annotator_id.isin(set(lib_ids))].groupby("comment_id").hate.mean()
    m_cons = raw[raw.annotator_id.isin(set(cons_ids))].groupby("comment_id").hate.mean()
    m_all = raw.groupby("comment_id").hate.mean()
    common = m_lib.index.intersection(m_cons.index)

    df = load_data(a.data)
    d = df[df.id.isin(common)].copy().reset_index(drop=True)
    d["y_pooled"] = (m_all.loc[d.id].values >= 0.5).astype(int)
    d["y_balanced"] = (((m_lib.loc[d.id].values + m_cons.loc[d.id].values) / 2) >= 0.5).astype(int)
    d["y_liberal"] = (m_lib.loc[d.id].values >= 0.5).astype(int)
    d["y_conservative"] = (m_cons.loc[d.id].values >= 0.5).astype(int)
    d["ref_liberal"], d["ref_conservative"], d["ref_dataset"] = d["y_liberal"], d["y_conservative"], d[LABEL]
    print("comments:", len(d), {v: round(d[f"y_{v}"].mean(), 3) for v in VARIANTS}, flush=True)

    fit = fit_predict_lr if a.backend == "lr" else fit_predict_bert
    kw = {"epochs": a.epochs} if a.backend == "bert" else {}
    overall, per = [], []
    for seed in a.seeds:
        idx = np.random.RandomState(seed).permutation(len(d))
        n_te = int(len(d) * 0.3)
        te, tr = d.iloc[idx[:n_te]].copy(), d.iloc[idx[n_te:]]
        for v in VARIANTS:
            te["p"] = fit(tr[TEXT].tolist(), tr[f"y_{v}"].values, te[TEXT].tolist(), seed, **kw)
            for ref in REFS:
                s, pi = summarize(te, "p", f"ref_{ref}", MHS_IDENTITIES, min_size=30)
                overall.append({"seed": seed, "train": v, "ref": ref, "n_test": len(te), **s})
                per.append(pi.assign(seed=seed, train=v, ref=ref))
            print(f"seed {seed} {v:12s} done", flush=True)
        pd.DataFrame(overall).to_csv(OUT / f"{a.backend}_overall.csv", index=False)
        pd.concat(per).to_csv(OUT / f"{a.backend}_per_identity.csv", index=False)


def analyze(a):
    from aggregate import ci95
    ov = pd.read_csv(OUT / f"{a.backend}_overall.csv")
    per = pd.read_csv(OUT / f"{a.backend}_per_identity.csv")
    seeds = sorted(ov.seed.unique())
    fmt = lambda v, d=3: "%+.*f ± %.*f" % (d, ci95(v)[0], d, ci95(v)[1]) if len(v) > 1 else "%.*f" % (d, np.mean(v))
    plain = lambda v, d=3: "%.*f ± %.*f" % (d, ci95(v)[0], d, ci95(v)[1])
    lines = [f"# Mitigation test ({a.backend}, {len(seeds)} seeds; mean ± 95% CI across seeds)", "",
             "Alignment gap = metric against the liberal raters' label minus metric against the conservative raters' label. Near zero = serves both groups equally.", "",
             "## Does the model agree equally with both groups?",
             "| trained on | accuracy vs liberal | accuracy vs conservative | accuracy gap | F1 gap | false-positive-rate gap |", "|---|---|---|---|---|---|"]
    w = ov.pivot_table(index=["train", "seed"], columns="ref", values=["accuracy", "f1", "overall_fpr"])
    for v in VARIANTS:
        x = w.loc[v]
        lines.append(f"| {v} | {plain(x['accuracy']['liberal'])} | {plain(x['accuracy']['conservative'])} | {fmt(x['accuracy']['liberal'] - x['accuracy']['conservative'])} "
                     f"| {fmt(x['f1']['liberal'] - x['f1']['conservative'])} | {fmt(x['overall_fpr']['liberal'] - x['overall_fpr']['conservative'])} |")
    lines += ["", "## Paired difference, balanced minus pooled",
              "| measure | balanced minus pooled |", "|---|---|"]
    for name, m in (("accuracy gap", "accuracy"), ("F1 gap", "f1"), ("false-positive-rate gap", "overall_fpr")):
        gap = lambda v: w.loc[v][m]["liberal"] - w.loc[v][m]["conservative"]
        d = (gap("balanced").abs() - gap("pooled").abs())
        lines.append(f"| size of {name} (absolute) | {fmt(d.values)} |")
    for m, label in (("accuracy", "accuracy vs dataset label"), ("f1", "F1 vs dataset label"), ("final_bias_score", "final bias score vs dataset label")):
        t = ov[ov.ref == "dataset"].pivot(index="seed", columns="train", values=m)
        lines.append(f"| {label} | {fmt((t['balanced'] - t['pooled']).values)} |")

    lines += ["", "## Benign comments about a group flagged (false-positive rate against the dataset label)",
              "| target | pooled | balanced | liberal | conservative | balanced minus pooled |", "|---|---|---|---|---|---|"]
    p = per[per.ref == "dataset"].pivot_table(index=["identity", "seed"], columns="train", values="fpr")
    for ident in MHS_IDENTITIES:
        if ident not in p.index.get_level_values(0):
            continue
        x = p.loc[ident]
        lines.append(f"| {ident.replace('target_', '')} | " + " | ".join(plain(x[v]) for v in VARIANTS) + f" | {fmt((x['balanced'] - x['pooled']).values)} |")
    text = "\n".join(lines)
    (OUT / f"{a.backend}_summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--data", default="data/measuring_hate_speech.parquet")
    ap.add_argument("--backend", choices=["lr", "bert"], default="lr")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
