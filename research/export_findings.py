"""Turn the 5-seed LR-vs-BERT results into the JSON the Findings page reads.
Usage: python export_findings.py  (reads outputs/multiseed_*.csv, writes ../frontend/public/data/findings.json)"""
import json
from pathlib import Path

import pandas as pd

from aggregate import ci95

OUT = Path("../frontend/public/data/findings.json")
HIDDEN = {"target_sexuality_gay", "target_sexuality_lesbian"}  # not itemised on the public site
LABELS = {
    "accuracy": "Accuracy", "f1": "F1", "overall_auc": "Overall AUC",
    "pm_bpsn_auc": "Bias AUC (benign about a group vs hateful elsewhere)", "final_bias_score": "Final bias score",
    "overall_fpr": "Benign comments flagged",
}


def pair(lr, bert):
    return {"lr": ci95(lr), "bert": ci95(bert), "diff": ci95(bert.values - lr.values)}


def annotator_section():
    """Liberal-labelled minus conservative-labelled model, per target group: real groups vs random-split control."""
    out = {}
    for backend in ("lr", "bert"):
        per = pd.read_csv(f"outputs/annotator/{backend}_per_identity.csv")
        per = per[per.contrast == "ideology"]
        w = per.pivot_table(index=["kind", "seed", "identity"], columns="side", values="fpr")
        w["d"] = w["X"] - w["Y"]
        rows = {}
        for ident in sorted(set(per.identity) - HIDDEN):
            rows[ident.replace("target_", "").replace("_", " ")] = {
                "main": ci95(w.loc[("main",)].xs(ident, level="identity")["d"]),
                "control": ci95(w.loc[("control",)].xs(ident, level="identity")["d"]),
            }
        out[backend] = rows
    return out


def mitigation_section():
    """Logistic regression only: false-positive rate by training-label recipe (benign comments about each group)."""
    per = pd.read_csv("outputs/mitigation/lr_per_identity.csv")
    per = per[per.ref == "dataset"]
    p = per.pivot_table(index=["identity", "seed"], columns="train", values="fpr")
    out = {}
    for ident in sorted(set(per.identity) - HIDDEN):
        x = p.loc[ident]
        out[ident.replace("target_", "").replace("_", " ")] = {v: ci95(x[v]) for v in ("pooled", "balanced", "liberal", "conservative")}
    return out


def main():
    ov = pd.read_csv("outputs/multiseed_overall.csv")
    per = pd.read_csv("outputs/multiseed_per_identity.csv")
    seeds = sorted(ov.seed.unique())
    overall = []
    for col, label in LABELS.items():
        w = ov.pivot(index="seed", columns="model", values=col)
        overall.append({"metric": label, **pair(w["lr"], w["bert"])})
    groups = []
    for ident, sub in per.groupby("identity"):
        if ident in HIDDEN:
            continue
        f = sub.pivot(index="seed", columns="model", values="fpr")
        b = sub.pivot(index="seed", columns="model", values="bpsn_auc")
        groups.append({
            "group": ident.replace("target_", "").replace("_", " "),
            "fpr": pair(f["lr"], f["bert"]),
            "bpsn": pair(b["lr"], b["bert"]),
            "seeds_bert_higher_fpr": int((f["bert"] > f["lr"]).sum()),
        })
    data = {"seeds": [int(s) for s in seeds], "overall": overall, "groups": groups, "annotators": annotator_section(), "mitigation": mitigation_section()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))
    print("wrote", OUT, len(groups), "groups")


if __name__ == "__main__":
    main()
