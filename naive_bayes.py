"""Naive Bayes baseline (TF-IDF + MultinomialNB). Run: python naive_bayes.py"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from common import base_parser, load_dataframe, report, split_texts


def main():
    args = base_parser("Naive Bayes fake-news baseline").parse_args()
    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    # Fit the vectorizer on training data only.
    vec = TfidfVectorizer(stop_words="english", max_df=0.7, min_df=2)
    clf = MultinomialNB()
    clf.fit(vec.fit_transform(X_train), y_train)

    print("Validation accuracy:", clf.score(vec.transform(X_val), y_val))
    report(y_test, clf.predict(vec.transform(X_test)), "Naive Bayes")


if __name__ == "__main__":
    main()
