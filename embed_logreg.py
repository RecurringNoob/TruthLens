"""Sentence-embedding model: frozen sentence-transformer + logistic regression.

Captures meaning rather than word overlap, and is much cheaper than fine-tuning
BERT. Run: python embed_logreg.py --per-class 10000
"""
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from common import base_parser, load_dataframe, report, split_texts

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    args = base_parser("Sentence embeddings + logistic regression").parse_args()
    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    encoder = SentenceTransformer(MODEL_NAME)
    emb = lambda texts: encoder.encode(texts, batch_size=64, show_progress_bar=True,
                                       normalize_embeddings=True)
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(emb(X_train), y_train)
    print("Validation accuracy:", clf.score(emb(X_val), y_val))
    report(y_test, clf.predict(emb(X_test)), "MiniLM embeddings + LogReg")


if __name__ == "__main__":
    main()
