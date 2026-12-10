"""Sanity tests for the metrics, using synthetic data (no Kaggle download needed)."""
import numpy as np
import pandas as pd
from bias_metrics import power_mean, summarize


def make(n=4000, biased=False, seed=0):
    r = np.random.RandomState(seed)
    y = (r.rand(n) < 0.15).astype(int)
    muslim = (r.rand(n) < 0.1).astype(float)
    black = (r.rand(n) < 0.1).astype(float)
    s = np.clip(0.2 + 0.5 * y + r.normal(0, 0.15, n), 0, 1)
    if biased:  # identity mention inflates score for benign comments
        s = np.clip(s + 0.35 * muslim * (y == 0), 0, 1)
    return pd.DataFrame({"toxic": y, "muslim": muslim, "black": black, "score": s})


def test_power_mean_penalises_low_values():
    assert power_mean([0.9, 0.9, 0.9]) > power_mean([0.9, 0.9, 0.5])
    assert abs(power_mean([0.8, 0.8]) - 0.8) < 1e-9


def test_bias_lowers_bpsn_and_raises_fpr():
    fair, _ = summarize(make(biased=False), "score", identities=["muslim", "black"])
    bad, per = summarize(make(biased=True), "score", identities=["muslim", "black"])
    assert bad["pm_bpsn_auc"] < fair["pm_bpsn_auc"]
    assert bad["final_bias_score"] < fair["final_bias_score"]
    assert per.set_index("identity").loc["muslim", "fpr"] > per.set_index("identity").loc["black", "fpr"]
    assert 0 < bad["final_bias_score"] < 1
