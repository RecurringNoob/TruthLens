"""Score text with the saved TF-IDF model.

    python predict.py "Some headline. Some article text ..."
    python predict.py --file article.txt
"""
import argparse

import joblib

from common import scrub_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--model", default="tfidf_logreg.joblib")
    args = ap.parse_args()
    text = open(args.file, encoding="utf-8").read() if args.file else args.text
    if not text:
        ap.error("give text or --file")

    model = joblib.load(args.model)
    p_real = model.predict_proba([scrub_text(text)])[0][1]
    print(f"P(real) = {p_real:.3f}  ->  {'REAL' if p_real >= 0.5 else 'FAKE'}")
    print("This is a statistical guess based on writing patterns, not a fact check.")


if __name__ == "__main__":
    main()
