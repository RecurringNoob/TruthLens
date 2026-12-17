"""Compare baselines under several leakage-aware settings and write results.md.

    python evaluate.py                                   # in-distribution only
    python evaluate.py --external label_sheet.csv        # + independent test set

Settings reported for each model:
  * full text / title only / description only (random 70/15/15 split, test part)
  * external: train on all of merged_news.csv, test on a hand-labelled set from a
    different source (this is the number that says whether the model generalises).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from common import SEED, LABEL_MAP, load_dataframe, scrub_text, split_indices


def models():
    return {
        "Naive Bayes": lambda: make_pipeline(
            TfidfVectorizer(stop_words="english", max_df=0.7, min_df=2), MultinomialNB()),
        "TF-IDF + LogReg": lambda: make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.7, sublinear_tf=True,
                            max_features=300000),
            LogisticRegression(max_iter=1000, C=4.0)),
    }


def load_external(path, scrub=True):
    ext = pd.read_csv(path)
    col = "human_label" if "human_label" in ext else "label"
    ext["y"] = ext[col].astype(str).str.strip().str.lower().map(LABEL_MAP)
    ext = ext[ext["y"].notnull()].copy()
    ext["y"] = ext["y"].astype(int)
    ext["title"] = ext["title"].fillna("").astype(str)
    ext["description"] = ext["description"].fillna("").astype(str)
    ext["text"] = (ext["title"] + ". " + ext["description"]).str.strip()
    if scrub:
        ext["text"] = ext["text"].map(scrub_text)
    return ext


def metrics(y_true, y_pred):
    return {"acc": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "fake_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            "real_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="merged_news.csv")
    ap.add_argument("--external", help="hand-labelled CSV (human_label or label column)")
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="results.md")
    ap.add_argument("--no-scrub", action="store_true")
    args = ap.parse_args()

    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    tr, va, te = split_indices(df["y"].values, args.seed)
    train_idx = np.concatenate([tr, va])
    y = df["y"].values

    rows = []
    for name, make in models().items():
        for variant, series in [("full text", df["text"]),
                                ("title only", df["title"].map(scrub_text)),
                                ("description only", df["description"].map(scrub_text))]:
            X = series.tolist()
            m = make().fit([X[i] for i in train_idx], y[train_idx])
            r = metrics(y[te], m.predict([X[i] for i in te]))
            rows.append({"model": name, "setting": f"random split, {variant}", **r})

        if args.external:
            ext = load_external(args.external, scrub=not args.no_scrub)
            seen = set(ext["text"])
            keep = np.array([t not in seen for t in df["text"]])  # no train/test overlap
            m = make().fit(df.loc[keep, "text"].tolist(), y[keep])
            r = metrics(ext["y"].values, m.predict(ext["text"].tolist()))
            rows.append({"model": name,
                         "setting": f"EXTERNAL ({len(ext)} hand-labelled articles)", **r})

    res = pd.DataFrame(rows)
    table = res.to_markdown(index=False, floatfmt=".3f") if _has_tabulate() else res.to_string(index=False)
    note = ("\nNotes: `random split` rows can be inflated by source cues in the Kaggle data. "
            "The EXTERNAL row is the trustworthy generalisation number; a large drop from the "
            "random-split rows means the model is learning the source, not the truthfulness.\n")
    print(table + note)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# Results\n\n" + table + "\n" + note)
    print("Wrote", args.out)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
