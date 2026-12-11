"""Build every table, figure and headline number of the paper from the result files in ../research/outputs.
Nothing in the paper's results is typed by hand. Run from this folder:  python make_assets.py

HIDE: groups omitted from all tables and figures. Empty here (the paper reports all 13 groups); the public website
hides two of them, see research/export_findings.py.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "../research")
from aggregate import ci95  # noqa: E402
from common import MHS_IDENTITIES, load_mhs  # noqa: E402

R = Path("../research/outputs")
GEN, FIG = Path("generated"), Path("figures")
HIDE: set[str] = set()
IDENTS = [i for i in MHS_IDENTITIES if i not in HIDE]
nice = lambda i: i.replace("target_", "").replace("_", " ")
N: dict[str, str] = {}

plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})


def pm(v, d=3, sign=False):
    m, h = ci95(v)
    return (f"{m:+.{d}f}" if sign else f"{m:.{d}f}") + f" ± {h:.{d}f}"


def sig(v):
    m, h = ci95(v)
    return abs(m) > h


def bold(text, on):
    return f"**{text}**" if on else text


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


# ---------------------------------------------------------------- dataset counts and rating-level evidence
raw = pd.read_parquet("../research/data/measuring_hate_speech.parquet")
N["ratings"] = f"{len(raw):,}"
N["comments"] = f"{raw.comment_id.nunique():,}"
N["annotators"] = f"{raw.annotator_id.nunique():,}"
mhs = load_mhs("../research/data/measuring_hate_speech.parquet")
N["hate_rate"] = f"{mhs.toxic.mean() * 100:.1f}"
ideo = raw.annotator_ideology.fillna("").astype(str).map(lambda x: "lib" if "liberal" in x else ("con" if "conservative" in x else "other"))
rr = raw[["comment_id"]].assign(g=ideo.values, hate=(raw.hatespeech == 2).astype(int).values).merge(mhs[["id"] + MHS_IDENTITIES], left_on="comment_id", right_on="id")
for ident in ("target_race_white", "target_religion_christian"):
    s = rr[rr[ident] == 1]
    lib, con = s[s.g == "lib"].hate, s[s.g == "con"].hate
    p = stats.chi2_contingency([[lib.sum(), len(lib) - lib.sum()], [con.sum(), len(con) - con.sum()]])[1]
    k = ident.replace("target_", "")
    N[f"{k}_lib"], N[f"{k}_con"] = f"{lib.mean() * 100:.1f}", f"{con.mean() * 100:.1f}"
    N[f"{k}_p"] = "< 0.001" if p < 0.001 else f"= {p:.3f}"
ann_ids = raw.drop_duplicates("annotator_id")
a_ideo = ann_ids.annotator_ideology.fillna("").astype(str)
N["n_lib"], N["n_con"] = f"{a_ideo.str.contains('liberal').sum():,}", f"{a_ideo.str.contains('conservative').sum():,}"

# ---------------------------------------------------------------- Table 1 / Figure 1: LR vs BERT
ov = pd.read_csv(R / "multiseed_overall.csv")
per = pd.read_csv(R / "multiseed_per_identity.csv")
have = set(per.identity)
for f in list((R / "annotator").glob("*_per_identity.csv")) + list((R / "mitigation").glob("*_per_identity.csv")):
    have &= set(pd.read_csv(f).identity)  # a group must be scored in every experiment to be reported
IDENTS = [i for i in IDENTS if i in have]
N["n_groups"] = str(len(IDENTS))
seeds = sorted(ov.seed.unique())
N["n_seeds"] = str(len(seeds))
wide = ov.pivot(index="seed", columns="model")
names = {"accuracy": "Accuracy", "f1": "F1", "overall_auc": "ROC AUC", "pm_subgroup_auc": "Subgroup AUC (power mean)",
         "pm_bpsn_auc": "BPSN AUC (power mean)", "pm_bnsp_auc": "BNSP AUC (power mean)", "final_bias_score": "Final bias score",
         "overall_fpr": "False-positive rate", "max_identity_fpr": "Highest group false-positive rate"}
rows = []
for k, label in names.items():
    lr, bt = wide[k]["lr"], wide[k]["bert"]
    d = bt - lr
    rows.append([label, pm(lr), pm(bt), bold(pm(d.values, sign=True), sig(d.values))])
    for tag, v in (("lr", lr), ("bert", bt), ("diff", d)):
        N[f"{k}_{tag}"] = pm(v.values, sign=(tag == "diff"))
(GEN / "table_models.md").write_text(table(["Metric", "Logistic regression", "BERT", "BERT minus LR"], rows))

g_rows, fpr_data = [], {}
for ident in IDENTS:
    sub = per[per.identity == ident]
    f = sub.pivot(index="seed", columns="model", values="fpr")
    b = sub.pivot(index="seed", columns="model", values="bpsn_auc")
    df_, db_ = (f["bert"] - f["lr"]).values, (b["bert"] - b["lr"]).values
    fpr_data[ident] = (f["lr"].values, f["bert"].values)
    g_rows.append([nice(ident), pm(f["lr"]), pm(f["bert"]), bold(pm(df_, sign=True), sig(df_)), bold(pm(db_, sign=True), sig(db_)), f"{int((f['bert'] > f['lr']).sum())} / {len(seeds)}"])
(GEN / "table_groups.md").write_text(table(["Target group", "FPR, LR", "FPR, BERT", "FPR: BERT minus LR", "BPSN AUC: BERT minus LR", "Runs where BERT flags more"], g_rows))

order = sorted(IDENTS, key=lambda i: -fpr_data[i][0].mean())
fig, ax = plt.subplots(figsize=(3.45, 2.7))
for y, ident in enumerate(order):
    lr, bt = fpr_data[ident]
    ax.plot([lr.mean(), bt.mean()], [y, y], color="0.6", lw=1.5, zorder=1)
    ax.errorbar(lr.mean(), y - 0.12, xerr=ci95(lr)[1], fmt="s", color="black", ms=3.5, capsize=1.5, lw=0.8)
    ax.errorbar(bt.mean(), y + 0.12, xerr=ci95(bt)[1], fmt="o", mfc="white", color="black", ms=3.5, capsize=1.5, lw=0.8)
ax.set_yticks(range(len(order)), [nice(i) for i in order])
ax.invert_yaxis()
ax.set_xlabel("Non-hateful comments flagged (share)")
ax.plot([], [], "s", color="black", label="Logistic regression", ms=3.5)
ax.plot([], [], "o", mfc="white", color="black", label="BERT", ms=3.5)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6)
fig.tight_layout()
fig.savefig(FIG / "fig1_models.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Table 2 / Figure 2: annotator ideology
_ao = pd.read_csv(R / "annotator" / "lr_overall.csv")
_ao = _ao[(_ao.contrast == "ideology") & (_ao.kind == "main")].iloc[0]
N["ann_n_train"], N["ann_n_test"] = f"{int(_ao.n_train):,}", f"{int(_ao.n_test):,}"
N["ann_n_total"] = f"{int(_ao.n_train + _ao.n_test):,}"
ann = {}
for backend in ("lr", "bert"):
    p = pd.read_csv(R / "annotator" / f"{backend}_per_identity.csv")
    p = p[p.contrast == "ideology"]
    w = p.pivot_table(index=["kind", "seed", "identity"], columns="side", values="fpr")
    w["d"] = w["X"] - w["Y"]
    ann[backend] = {i: {k: w.loc[(k,)].xs(i, level="identity")["d"].values for k in ("main", "control")} for i in IDENTS}
a_rows = []
for i in sorted(IDENTS, key=lambda i: ci95(ann["bert"][i]["main"])[0]):
    cells = []
    for backend in ("lr", "bert"):
        for kind in ("main", "control"):
            v = ann[backend][i][kind]
            cells.append(bold(pm(v, sign=True), kind == "main" and sig(v)))
    a_rows.append([nice(i)] + cells)
(GEN / "table_annotators.md").write_text(table(["Target group", "LR: liberal minus conservative", "LR: random-split control", "BERT: liberal minus conservative", "BERT: random-split control"], a_rows))
for i, key in (("target_race_white", "white"), ("target_religion_christian", "christian")):
    for backend in ("lr", "bert"):
        N[f"ann_{key}_{backend}"] = pm(ann[backend][i]["main"], sign=True)
        N[f"ann_{key}_{backend}_ctrl"] = pm(ann[backend][i]["control"], sign=True)

order = sorted(IDENTS, key=lambda i: ci95(ann["bert"][i]["main"])[0])
fig, ax = plt.subplots(figsize=(3.45, 2.8))
ax.axvline(0, color="black", lw=0.8)
for y, i in enumerate(order):
    for dy, backend, mk, mfc in ((-0.15, "lr", "s", "black"), (0.15, "bert", "o", "white")):
        v = ann[backend][i]["main"]
        ax.errorbar(ci95(v)[0], y + dy, xerr=ci95(v)[1], fmt=mk, mfc=mfc, color="black", ms=3.5, capsize=1.5, lw=0.8)
        c = ann[backend][i]["control"]
        ax.errorbar(ci95(c)[0], y + dy, xerr=ci95(c)[1], fmt=".", color="tab:gray", ms=4, capsize=0, lw=0.8, alpha=0.7)
ax.set_yticks(range(len(order)), [nice(i) for i in order])
ax.invert_yaxis()
ax.set_xlabel("FPR: liberal-label minus conservative-label model")
ax.plot([], [], "s", color="black", label="LR", ms=3.5)
ax.plot([], [], "o", mfc="white", color="black", label="BERT", ms=3.5)
ax.plot([], [], ".", color="tab:gray", label="random-split control", ms=4)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6)
fig.tight_layout()
fig.savefig(FIG / "fig2_annotators.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Table 3 / Figure 3: mitigation
VARS = ["pooled", "balanced", "liberal", "conservative"]
mit, mit_per = {}, {}
for backend in ("lr", "bert"):
    f, g = R / "mitigation" / f"{backend}_overall.csv", R / "mitigation" / f"{backend}_per_identity.csv"
    if f.exists():
        o = pd.read_csv(f)
        if o.seed.nunique() >= 3:
            mit[backend], mit_per[backend] = o, pd.read_csv(g)
N["mitigation_backends"] = ", ".join(mit) if mit else "none"
for _b, _o in mit.items():
    N[f"mit_{_b}_seeds"] = str(_o.seed.nunique())
for backend, o in mit.items():
    w = o.pivot_table(index=["train", "seed"], columns="ref", values=["accuracy", "f1", "overall_fpr"])
    rows = []
    for v in VARS:
        x = w.loc[v]
        gap = lambda m: (x[m]["liberal"] - x[m]["conservative"]).values
        rows.append([v, pm(x["accuracy"]["liberal"]), pm(x["accuracy"]["conservative"]), pm(gap("accuracy"), sign=True), pm(gap("f1"), sign=True)])
    (GEN / f"table_mitigation_gap_{backend}.md").write_text(table(["Trained on", "Accuracy vs liberal raters", "Accuracy vs conservative raters", "Accuracy gap", "F1 gap"], rows))
    gp = lambda v, m: (w.loc[v][m]["liberal"] - w.loc[v][m]["conservative"]).abs().values
    N[f"mit_{backend}_gapdiff"] = pm(gp("balanced", "accuracy") - gp("pooled", "accuracy"), sign=True)
    p = mit_per[backend]
    p = p[p.ref == "dataset"].pivot_table(index=["identity", "seed"], columns="train", values="fpr")
    rows = []
    for i in IDENTS:
        x = p.loc[i]
        d = (x["balanced"] - x["pooled"]).values
        rows.append([nice(i)] + [pm(x[v]) for v in VARS] + [bold(pm(d, sign=True), sig(d))])
    (GEN / f"table_mitigation_fpr_{backend}.md").write_text(table(["Target group", "pooled", "balanced", "liberal", "conservative", "balanced minus pooled"], rows))
    for k, i in (("white", "target_race_white"), ("christian", "target_religion_christian"), ("muslim", "target_religion_muslim")):
        x = p.loc[i]
        N[f"mit_{backend}_{k}"] = {v: pm(x[v]) for v in VARS}
        N[f"mit_{backend}_{k}_d"] = pm((x["balanced"] - x["pooled"]).values, sign=True)
        for v in VARS:
            N[f"mit_{backend}_{k}_{v}"] = pm(x[v])
    t = o[o.ref == "dataset"].pivot(index="seed", columns="train", values="f1")
    N[f"mit_{backend}_f1d"] = pm((t["balanced"] - t["pooled"]).values, sign=True)
    N[f"mit_{backend}_rate"] = ""
if mit:
    show = [("target_race_white", "white"), ("target_religion_christian", "Christian"), ("target_religion_muslim", "Muslim"), ("target_gender_men", "men")]
    fig, axes = plt.subplots(len(mit), 1, figsize=(3.45, 1.75 * len(mit) + 0.5), sharex=True, squeeze=False)
    for ax, (backend, p0) in zip(axes[:, 0], mit_per.items()):
        p = p0[p0.ref == "dataset"].pivot_table(index=["identity", "seed"], columns="train", values="fpr")
        for y, (i, lab) in enumerate(show):
            for dy, v, mk in ((-0.27, "liberal", "v"), (-0.09, "pooled", "o"), (0.09, "balanced", "D"), (0.27, "conservative", "^")):
                x = p.loc[i][v].values
                ax.errorbar(x.mean(), y + dy, xerr=ci95(x)[1], fmt=mk, color="black", mfc="black" if v in ("pooled", "balanced") else "white", ms=3, capsize=1, lw=0.7)
        ax.set_yticks(range(len(show)), [s for _, s in show])
        ax.invert_yaxis()
        ax.set_title({"lr": "Logistic regression", "bert": "BERT"}[backend], fontsize=7)
    axes[-1, 0].set_xlabel("False-positive rate")
    for v, mk, f in (("liberal", "v", "white"), ("pooled", "o", "black"), ("balanced", "D", "black"), ("conservative", "^", "white")):
        axes[-1, 0].plot([], [], mk, color="black", mfc=f, label=v, ms=3)
    axes[-1, 0].legend(frameon=False, fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.38), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_mitigation.png", bbox_inches="tight")
    plt.close(fig)

(GEN / "numbers.json").write_text(json.dumps(N, indent=1))
print("assets written:", sorted(p.name for p in list(GEN.iterdir()) + list(FIG.iterdir())))
