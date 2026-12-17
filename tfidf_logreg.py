"""Strong classical baseline: word+bigram TF-IDF with logistic regression.

Run: python tfidf_logreg.py [--save tfidf_logreg.joblib]
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import base_parser, load_dataframe, report, split_texts


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.7,
                        sublinear_tf=True, max_features=300000),
        LogisticRegression(max_iter=1000, C=4.0))


def main():
    p = base_parser("TF-IDF + logistic regression")
    p.add_argument("--save", default="tfidf_logreg.joblib")
    args = p.parse_args()
    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    model = build_model().fit(X_train, y_train)
    print("Validation accuracy:", model.score(X_val, y_val))
    report(y_test, model.predict(X_test), "TF-IDF + LogReg")
    joblib.dump(model, args.save)
    print("Saved", args.save)


if __name__ == "__main__":
    main()
