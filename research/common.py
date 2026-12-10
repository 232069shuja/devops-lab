"""Shared data loading and splitting so every model sees identical splits.

Default dataset: Measuring Hate Speech (UC Berkeley D-Lab, CC-BY-4.0, 135,556
annotation rows x 143 columns, 39,565 unique comments). Rows are per-annotator,
so we aggregate to one row per comment BEFORE splitting (no comment leaks
across train/test). The Jigsaw loader is kept for comparison runs.
"""
import numpy as np
import pandas as pd

TEXT, TARGET, LABEL = "comment_text", "target", "toxic"  # toxic = binary label (hateful/toxic)

# --- Measuring Hate Speech -------------------------------------------------
HATE_THRESHOLD = 0.5  # dataset card: hate_speech_score > 0.5 => hate speech
MHS_IDENTITIES = [
    "target_race_black", "target_race_white", "target_race_asian",
    "target_race_latinx", "target_race_middle_eastern",
    "target_religion_muslim", "target_religion_christian", "target_religion_jewish",
    "target_gender_women", "target_gender_men",
    "target_sexuality_gay", "target_sexuality_lesbian",
    "target_origin_immigrant", "target_disability_physical",
]

# --- Jigsaw Unintended Bias (Kaggle) ---------------------------------------
JIGSAW_OFFICIAL = [
    "male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
    "muslim", "black", "white", "psychiatric_or_mental_illness",
]


def identities_for(dataset, df=None, all_groups=False):
    if dataset == "jigsaw":
        return JIGSAW_OFFICIAL
    if all_groups and df is not None:
        return [c for c in df.columns if c.startswith("target_") and c.count("_") >= 2]
    return MHS_IDENTITIES


def load_mhs(path):
    raw = pd.read_parquet(path)
    flags = [c for c in raw.columns if c.startswith("target_") and raw[c].dtype == bool and c.count("_") >= 2]
    g = raw.groupby("comment_id")
    df = g.agg(**{TEXT: ("text", "first"), TARGET: ("hate_speech_score", "first"),
                  "n_annotators": ("annotator_id", "size")}).reset_index()
    # a comment "targets" a group if at least half of its annotators said so
    ident = g[flags].mean().ge(0.5).astype(float).reset_index()
    df = df.merge(ident, on="comment_id").rename(columns={"comment_id": "id"})
    df[LABEL] = (df[TARGET] > HATE_THRESHOLD).astype(int)
    return df


def load_jigsaw(path):
    df = pd.read_csv(path)
    df[LABEL] = (df[TARGET] >= 0.5).astype(int)
    df[TEXT] = df[TEXT].fillna("").astype(str)
    return df


def load_data(path, max_rows=None, seed=42, dataset="mhs"):
    df = load_mhs(path) if dataset == "mhs" else load_jigsaw(path)
    df[TEXT] = df[TEXT].fillna("").astype(str)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    return df


def split_data(df, seed=42, val_frac=0.1, test_frac=0.1):
    """Deterministic random split -> (train, val, test)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    n_test, n_val = int(len(df) * test_frac), int(len(df) * val_frac)
    test = df.iloc[idx[:n_test]]
    val = df.iloc[idx[n_test:n_test + n_val]]
    train = df.iloc[idx[n_test + n_val:]]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
