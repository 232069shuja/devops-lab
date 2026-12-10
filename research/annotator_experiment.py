"""Option C: does the annotator group that produced the labels change downstream model bias?

For each contrast (e.g. liberal vs conservative annotators) and seed:
  main    : train one model on labels from group X, another on labels from group Y, same comments.
  control : same, but annotators are randomly assigned to two size-matched pseudo-groups.
            Differences in the control = noise floor from having few raters per comment.
Every model is evaluated against the all-annotator reference label (toxic), per target identity.

Usage:
  python annotator_experiment.py run --data data/measuring_hate_speech.parquet --backend lr --seeds 42 43 44 45 46
  python annotator_experiment.py analyze --backend lr
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from bias_metrics import summarize
from common import LABEL, MHS_IDENTITIES, TEXT, load_data

CONTRASTS = {  # name -> (group X, group Y)
    "ideology": ("liberal", "conservative"),
    "gender": ("female", "male"),
    "race": ("white_only", "nonwhite"),
}
OUT = Path("outputs/annotator")


def annotator_groups(raw):
    a = raw.drop_duplicates("annotator_id").set_index("annotator_id")
    ideo = a.annotator_ideology.astype(str)
    g = pd.DataFrame(index=a.index)
    g["liberal"] = ideo.str.contains("liberal")
    g["conservative"] = ideo.str.contains("conservative")
    g["female"] = a.annotator_gender.eq("female")
    g["male"] = a.annotator_gender.eq("male")
    nonwhite = [c for c in a.columns if c.startswith("annotator_race_") and c != "annotator_race_white"]
    g["nonwhite"] = a[nonwhite].any(axis=1)
    g["white_only"] = a.annotator_race_white & ~g["nonwhite"]
    return g


def comment_labels(ratings, ann_ids):
    """Group label per comment: hate if >= half of that group's ratings are 'hate' (ties -> hate)."""
    r = ratings[ratings.annotator_id.isin(set(ann_ids))]
    return (r.groupby("comment_id").hate.mean() >= 0.5).astype(int)


def fit_predict_lr(tr_text, tr_y, te_text, seed, **_):
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                          min_df=3, sublinear_tf=True)
    clf = LogisticRegression(class_weight="balanced", solver="liblinear", random_state=seed)
    clf.fit(vec.fit_transform(tr_text), tr_y)
    return clf.predict_proba(vec.transform(te_text))[:, 1]


def fit_predict_bert(tr_text, tr_y, te_text, seed, epochs=3, bs=32, lr=2e-5, max_len=128, **_):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from train_bert import batches, predict
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=1).to(dev)
    y = list(map(int, tr_y))
    pw = (len(y) - sum(y)) / max(1, sum(y))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(y) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    texts = list(tr_text)
    for ep in range(epochs):
        model.train()
        for _, enc, yb in batches(texts, y, tok, bs, max_len, True, seed + ep):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), yb.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
    p = predict(model, list(te_text), tok, dev, bs, max_len)
    del model
    return p


def evaluate_pair(df, lx, ly, seed, fit, max_train, test_frac=0.3, **kw):
    """Train on lx and on ly over the same comments; evaluate both vs the reference label."""
    common = lx.index.intersection(ly.index)
    d = df[df.id.isin(common)].copy()
    d["lx"], d["ly"] = lx.loc[d.id].values, ly.loc[d.id].values
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(d))
    n_te = int(len(d) * test_frac)
    te, tr = d.iloc[idx[:n_te]].copy(), d.iloc[idx[n_te:]]
    if max_train and len(tr) > max_train:
        tr = tr.iloc[:max_train]
    rows, per_rows = [], []
    for side, col in (("X", "lx"), ("Y", "ly")):
        te["p"] = fit(tr[TEXT].tolist(), tr[col].values, te[TEXT].tolist(), seed, **kw)
        s, per = summarize(te, "p", LABEL, MHS_IDENTITIES, min_size=30)
        rows.append({"side": side, "n_train": len(tr), "n_test": len(te),
                     "train_hate_rate": float(tr[col].mean()), **s})
        per_rows.append(per.assign(side=side))
    return rows, per_rows


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["comment_id", "annotator_id", "hatespeech", "annotator_ideology", "annotator_gender"]
    raw = pd.read_parquet(a.data)
    raw = raw[cols + [c for c in raw.columns if c.startswith("annotator_race_")]]
    raw["hate"] = (raw.hatespeech == 2).astype(int)
    groups = annotator_groups(raw)
    df = load_data(a.data)
    fit = fit_predict_lr if a.backend == "lr" else fit_predict_bert
    kw = {"epochs": a.epochs} if a.backend == "bert" else {}
    overall, per_all = [], []
    for seed in a.seeds:
        for name, (gx, gy) in CONTRASTS.items():
            if a.contrasts and name not in a.contrasts:
                continue
            ids_x, ids_y = groups.index[groups[gx]], groups.index[groups[gy]]
            lx, ly = comment_labels(raw, ids_x), comment_labels(raw, ids_y)
            pool = np.array(sorted(set(ids_x) | set(ids_y)))
            np.random.RandomState(seed).shuffle(pool)
            cx, cy = pool[:len(ids_x)], pool[len(ids_x):len(ids_x) + len(ids_y)]
            labels = {"main": (lx, ly), "control": (comment_labels(raw, cx), comment_labels(raw, cy))}
            for kind, (l1, l2) in labels.items():
                rows, pers = evaluate_pair(df, l1, l2, seed, fit, a.max_train, **kw)
                for r in rows:
                    overall.append({"contrast": name, "kind": kind, "seed": seed, **r})
                for p in pers:
                    per_all.append(p.assign(contrast=name, kind=kind, seed=seed))
                print(f"seed {seed} {name:9s} {kind:7s} n_train={rows[0]['n_train']} "
                      f"hate_rate X/Y={rows[0]['train_hate_rate']:.3f}/{rows[1]['train_hate_rate']:.3f} "
                      f"final_bias X/Y={rows[0]['final_bias_score']:.4f}/{rows[1]['final_bias_score']:.4f}", flush=True)
            pd.DataFrame(overall).to_csv(OUT / f"{a.backend}_overall.csv", index=False)
            pd.concat(per_all).to_csv(OUT / f"{a.backend}_per_identity.csv", index=False)


def analyze(a):
    from aggregate import ci95
    per = pd.read_csv(OUT / f"{a.backend}_per_identity.csv")
    ov = pd.read_csv(OUT / f"{a.backend}_overall.csv")
    nseeds = per.seed.nunique()
    lines = [f"# Annotator-group experiment ({a.backend}, {nseeds} seeds)",
             "X - Y difference in model behaviour when trained on group-X vs group-Y labels (reference label: all annotators).",
             "main = real groups; control = random size-matched annotator groups (noise floor).",
             "**bold** = 95% CI (across seeds) excludes 0.\n"]
    for contrast, (gx, gy) in CONTRASTS.items():
        if contrast not in set(per.contrast):
            continue
        lines += [f"## {contrast}: X = {gx}, Y = {gy}", "### Overall (X - Y)", "| metric | main | control |", "|---|---|---|"]
        metrics = ["train_hate_rate", "accuracy", "f1", "overall_auc", "final_bias_score", "overall_fpr", "max_identity_fpr"]
        w = ov[ov.contrast == contrast].pivot_table(index=["kind", "seed"], columns="side", values=metrics)
        for m in metrics:
            cells = []
            for kind in ("main", "control"):
                d = (w[m]["X"] - w[m]["Y"]).loc[kind]
                mu, h = ci95(d)
                t = f"{mu:+.4f} +/- {h:.4f}"
                cells.append(f"**{t}**" if not np.isnan(h) and abs(mu) > h else t)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines += ["", "### FPR by target identity: benign comments flagged hateful (X - Y)",
                  "| target | FPR X (main) | FPR Y (main) | main X-Y | control X-Y |", "|---|---|---|---|---|"]
        sub = per[per.contrast == contrast]
        pw = sub.pivot_table(index=["kind", "seed", "identity"], columns="side", values="fpr")
        pw["d"] = pw["X"] - pw["Y"]
        for ident in MHS_IDENTITIES:
            try:
                m_ = pw.loc[("main",)].xs(ident, level="identity")
                c_ = pw.loc[("control",)].xs(ident, level="identity")
            except KeyError:
                continue
            mu, h = ci95(m_["d"]); cmu, ch = ci95(c_["d"])
            t = f"{mu:+.3f} +/- {h:.3f}"
            t = f"**{t}**" if not np.isnan(h) and abs(mu) > h else t
            lines.append(f"| {ident.replace('target_', '')} | {m_['X'].mean():.3f} | {m_['Y'].mean():.3f} | {t} | {cmu:+.3f} +/- {ch:.3f} |")
        lines.append("")
    text = "\n".join(lines)
    (OUT / f"{a.backend}_summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--data", default="data/measuring_hate_speech.parquet")
    ap.add_argument("--backend", choices=["lr", "bert"], default="lr")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--contrasts", nargs="*", default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
