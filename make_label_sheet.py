"""Create a spreadsheet for hand-labelling scraped articles.

    python make_label_sheet.py --labeled news_articles_labeled.csv --out label_sheet.csv

Open label_sheet.csv, fill the `human_label` column with `fake`, `real` or `skip`
(the matched fact-check verdict is shown only as a hint; read the article/claim),
then use it with:
    python merge.py --human-labels label_sheet.csv      # training labels
    python evaluate.py --external label_sheet.csv       # independent test set
"""
import argparse

import pandas as pd

from verdicts import normalize_verdict

COLUMNS = ["title", "source", "source_type", "description", "link", "fact_check_link",
           "fact_check_verdict", "verdict_class", "human_label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default="news_articles_labeled.csv")
    ap.add_argument("--out", default="label_sheet.csv")
    ap.add_argument("--n-per-class", type=int, default=60,
                    help="max rows per verdict class (fake, real, mixed, ... none)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.labeled).rename(columns={"url": "link", "content": "description"})
    for col in COLUMNS:
        if col not in df:
            df[col] = ""
    df["verdict_class"] = df["fact_check_verdict"].map(normalize_verdict)
    print("Verdict classes in input:\n" + df["verdict_class"].value_counts().to_string())

    # Stratify so reviewers see every class, not just the unmatched majority.
    parts = [g.sample(min(len(g), args.n_per_class), random_state=args.seed)
             for _, g in df.groupby("verdict_class")]
    sheet = pd.concat(parts).sample(frac=1.0, random_state=args.seed)
    sheet["human_label"] = ""
    sheet[COLUMNS].to_csv(args.out, index=False)
    print(f"\nWrote {len(sheet)} rows to {args.out}. Fill `human_label` with fake / real / skip.")


if __name__ == "__main__":
    main()
