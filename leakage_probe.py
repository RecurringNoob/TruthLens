"""Check how well *trivial* features predict the label.

If length, punctuation or the word "Reuters" alone separates fake from real, the
dataset has source/style leakage and model accuracy on it is not meaningful.

    python leakage_probe.py --csv merged_news.csv
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from common import SEED, load_dataframe


def cue_features(df):
    raw, title = df["raw_text"], df["title"]
    f = pd.DataFrame(index=df.index)
    f["char_length"] = raw.str.len()
    f["word_count"] = raw.str.split().str.len()
    f["title_length"] = title.str.len()
    f["exclamation_marks"] = raw.str.count("!")
    f["question_marks"] = raw.str.count(r"\?")
    f["uppercase_ratio"] = raw.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    f["title_uppercase_ratio"] = title.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    f["mentions_reuters"] = raw.str.contains("reuters", case=False).astype(int)
    f["has_url"] = raw.str.contains(r"https?://|www\.", case=False).astype(int)
    f["has_twitter_handle"] = raw.str.contains(r"(?<!\w)@\w+|pic\.twitter", case=False).astype(int)
    f["image_credit"] = raw.str.contains(r"\b(image|photo)\s+(via|by)\b", case=False).astype(int)
    f["quote_chars"] = raw.str.count(r"[\"\u201c\u201d]")
    f["avg_word_length"] = raw.map(lambda s: np.mean([len(w) for w in s.split()] or [0]))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="merged_news.csv")
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=False)
    y = df["y"].values
    feats = cue_features(df)
    majority = max(y.mean(), 1 - y.mean())

    rows = []
    for col in feats:
        tree = DecisionTreeClassifier(max_depth=3, random_state=args.seed)
        acc = cross_val_score(tree, feats[[col]], y, cv=5, scoring="accuracy").mean()
        rows.append((col, acc))
    both = cross_val_score(DecisionTreeClassifier(max_depth=6, random_state=args.seed),
                           feats, y, cv=5, scoring="accuracy").mean()
    res = pd.DataFrame(rows, columns=["single cue", "accuracy"]).sort_values(
        "accuracy", ascending=False)

    print(f"\nMajority-class baseline: {majority:.3f}")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nAll cues together (small decision tree): {both:.3f}")
    if res["accuracy"].iloc[0] > majority + 0.15 or both > majority + 0.25:
        print("\nWARNING: trivial cues predict the label well above the baseline. "
              "Accuracy of text models on this data likely reflects source/style leakage.")


if __name__ == "__main__":
    main()
