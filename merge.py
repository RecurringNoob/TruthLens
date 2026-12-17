"""Merge the scraped articles with the Kaggle Fake/True dataset.

Usage:
    python merge.py                        # scraped labels are NOT trusted
    python merge.py --trust-scraped-labels # keep fact-check based labels
    python merge.py --human-labels label_sheet.csv  # add hand-checked labels

Output columns include `label` (fake / real / unknown) and `label_source`
(kaggle / scraped_factcheck / none) so noisy labels can be filtered later.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# Kaggle "True.csv" articles start with e.g. "WASHINGTON (Reuters) - ", which
# lets a model identify the class from the source alone. Strip it.
DATELINE = re.compile(r"^\s*(?:[A-Z][A-Za-z.,'/ -]{0,60}?)?\(Reuters\)\s*[-\u2013\u2014]\s*")


def find_dir(name):
    """Find a directory ignoring letter case (Kaggle_dataset vs kaggle_dataset)."""
    for p in Path(".").iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    raise SystemExit(f"Directory '{name}' not found (case-insensitive) in {Path('.').resolve()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scraped", default="news_articles_labeled.csv")
    ap.add_argument("--kaggle-dir", default="Kaggle_dataset")
    ap.add_argument("--out", default="merged_news.csv")
    ap.add_argument("--trust-scraped-labels", action="store_true",
                    help="keep fake/real labels from the fact-check matching step")
    ap.add_argument("--human-labels",
                    help="CSV from make_label_sheet.py with a filled `human_label` column")
    args = ap.parse_args()

    now = pd.Timestamp.now(tz="UTC")
    kdir = find_dir(args.kaggle_dir)

    # --- scraped data ---
    scraped = pd.read_csv(args.scraped).rename(columns={"url": "link", "content": "description"})
    for col, default in [("source", "Scraped News"), ("subject", "unknown"),
                         ("scraped_at", now.isoformat())]:
        if col not in scraped:
            scraped[col] = default
    scraped["published"] = scraped["published"].fillna(now.strftime("%a, %d %b %Y %H:%M:%S GMT"))
    scraped["label"] = scraped["label"].fillna("unknown").astype(str).str.lower()
    scraped["label"] = scraped["label"].replace({"true": "real"})
    if args.trust_scraped_labels:
        scraped["label_source"] = scraped["label"].map(
            lambda x: "none" if x == "unknown" else "scraped_factcheck")
    else:
        scraped["label"] = "unknown"
        scraped["label_source"] = "none"

    if args.human_labels:  # hand-checked labels override everything else
        h = pd.read_csv(args.human_labels)
        h["human_label"] = h["human_label"].astype(str).str.strip().str.lower().replace({"true": "real"})
        h = h[h["human_label"].isin(["fake", "real"]) & h["link"].notna() & (h["link"] != "")]
        mapping = h.drop_duplicates("link", keep="last").set_index("link")["human_label"].to_dict()
        hit = scraped["link"].isin(mapping)
        scraped.loc[hit, "label"] = scraped.loc[hit, "link"].map(mapping)
        scraped.loc[hit, "label_source"] = "human"
        print(f"Applied {int(hit.sum())} human labels")

    # --- Kaggle data ---
    fake = pd.read_csv(kdir / "Fake.csv")
    real = pd.read_csv(kdir / "True.csv")
    real["text"] = real["text"].astype(str).str.replace(DATELINE, "", regex=True)
    for df, label in [(fake, "fake"), (real, "real")]:
        df.rename(columns={"text": "description", "date": "published"}, inplace=True)
        df["label"] = label
        df["label_source"] = "kaggle"
        df["source"] = "Kaggle News"
        df["source_type"] = "unknown"
        df["scraped_at"] = now.isoformat()
        df["fact_check_link"] = ""
        df["fact_check_verdict"] = ""

    merged = pd.concat([scraped, fake, real], ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["title", "description"]).reset_index(drop=True)
    merged.to_csv(args.out, index=False)

    print(f"Wrote {args.out}: {len(merged)} rows ({before - len(merged)} duplicates removed)")
    print(merged["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
