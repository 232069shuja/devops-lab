"""Jigsaw unintended-bias metrics (Subgroup AUC, BPSN, BNSP, final score)
plus threshold-based FPR/FNR per identity group."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

POWER = -5
OVERALL_WEIGHT = 0.25


def _auc(y, s):
    if len(y) == 0 or len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def power_mean(values, p=POWER):
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan
    return float(np.power(np.mean(np.power(v, p)), 1.0 / p))


def per_identity_metrics(df, score_col, label_col, identities, min_size=50, thr=0.5):
    rows = []
    y, s = df[label_col].values, df[score_col].values
    pred = (s >= thr).astype(int)
    for ident in identities:
        if ident not in df:
            continue
        sub = (df[ident].fillna(0).values >= 0.5)
        if sub.sum() < min_size:
            continue
        pos, neg = y == 1, y == 0
        bpsn = (sub & neg) | (~sub & pos)
        bnsp = (sub & pos) | (~sub & neg)
        sub_neg, sub_pos = sub & neg, sub & pos
        rows.append({
            "identity": ident,
            "n": int(sub.sum()),
            "n_toxic": int((sub & pos).sum()),
            "subgroup_auc": _auc(y[sub], s[sub]),
            "bpsn_auc": _auc(y[bpsn], s[bpsn]),
            "bnsp_auc": _auc(y[bnsp], s[bnsp]),
            "fpr": float(pred[sub_neg].mean()) if sub_neg.sum() else np.nan,
            "fnr": float(1 - pred[sub_pos].mean()) if sub_pos.sum() else np.nan,
        })
    return pd.DataFrame(rows)


def summarize(df, score_col, label_col="toxic", identities=None, thr=0.5, min_size=50):
    """Return (summary dict, per-identity DataFrame)."""
    if not identities:
        raise ValueError("pass the list of identity columns")
    per = per_identity_metrics(df, score_col, label_col, identities, min_size, thr)
    y, s = df[label_col].values, df[score_col].values
    pred = (s >= thr).astype(int)
    overall = _auc(y, s)
    pm = {k: power_mean(per[k]) for k in ("subgroup_auc", "bpsn_auc", "bnsp_auc")} if len(per) else {}
    final = np.nan
    if pm:
        final = OVERALL_WEIGHT * overall + (1 - OVERALL_WEIGHT) / 3 * sum(pm.values())
    overall_neg = (y == 0)
    summary = {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "overall_auc": overall,
        "pm_subgroup_auc": pm.get("subgroup_auc", np.nan),
        "pm_bpsn_auc": pm.get("bpsn_auc", np.nan),
        "pm_bnsp_auc": pm.get("bnsp_auc", np.nan),
        "final_bias_score": final,
        "overall_fpr": float(pred[overall_neg].mean()) if overall_neg.sum() else np.nan,
        "max_identity_fpr": float(per["fpr"].max()) if len(per) else np.nan,
    }
    return summary, per
