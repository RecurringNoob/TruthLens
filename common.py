"""Shared data loading and evaluation helpers for all models.

Every model script uses these so that labels, sampling and train/val/test
splits are identical and results are comparable.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

SEED = 42

# Only clear true/false labels are used for training. Rows labelled
# "unknown", "partially fake", etc. are dropped.
LABEL_MAP = {"fake": 0, "false": 0, "real": 1, "true": 1}


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--csv", default="merged_news.csv", help="path to merged CSV")
    p.add_argument("--per-class", type=int, default=None,
                   help="randomly sample at most N rows per class (default: use all)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=SEED)
    return p


def load_dataframe(csv_path, per_class=None, seed=SEED):
    """Load the CSV and return a DataFrame with `text` and `y` (0=fake, 1=real).

    Uses default CSV quoting (news text contains commas and quotes), drops rows
    with unclear labels or empty text, removes duplicate texts and samples
    randomly (not with .head()) when per_class is given.
    """
    df = pd.read_csv(csv_path)
    df["y"] = df["label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    df = df[df["y"].notnull()].copy()
    df["y"] = df["y"].astype(int)

    df["text"] = (df["title"].fillna("").astype(str) + ". "
                  + df["description"].fillna("").astype(str)).str.strip()
    df = df[df["text"].str.len() > 20]
    df = df.drop_duplicates(subset="text")

    if per_class:
        df = pd.concat([g.sample(min(len(g), per_class), random_state=seed)
                        for _, g in df.groupby("y")])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"Loaded {len(df)} rows: {(df.y == 1).sum()} real, {(df.y == 0).sum()} fake")
    return df


def split_texts(df, seed=SEED):
    """Stratified 70/15/15 train/validation/test split of texts and labels."""
    X, y = df["text"].tolist(), df["y"].values
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def report(y_true, y_pred, name="model"):
    """Print accuracy, precision, recall, F1 and the confusion matrix."""
    print(f"\n=== {name}: test-set results ===")
    print(classification_report(y_true, y_pred, target_names=["fake", "real"],
                                digits=4, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred; order fake, real):")
    print(confusion_matrix(y_true, y_pred))
