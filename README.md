# TruthLens: Fake News Detection

Classical ML and deep learning models (Naive Bayes, RNN, LSTM, BERT) plus a
semantic/tone feature extractor for detecting fake news articles.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md   # only for semantictoneanalyser.py
```

## Build the dataset

1. Download `True.csv` and `Fake.csv` from the Kaggle "Fake and Real News" dataset into `Kaggle_dataset/`.
2. Optionally run `python webscraper.py` to collect fresh articles into `scraped_articles.csv`.
3. Run `python merge.py` to create `merged_news.csv`.
   Fact-check based labels on scraped articles are noisy, so they are treated as
   `unknown` unless you pass `--trust-scraped-labels`.

## Train and evaluate

All models share `common.py` (clear fake/real labels only, de-duplication, random
sampling, stratified 70/15/15 train/validation/test split) and print precision,
recall, F1 and a confusion matrix on the held-out test set.

```bash
python naive_bayes.py
python rnn.py
python lstm_1.py
python lstm_2.py --train-fraction 0.5   # lightweight LSTM, optional data reduction
python bert.py --per-class 10000
```

Common flags: `--csv`, `--per-class N`, `--epochs`, `--seed`.

## Stronger models

```bash
python tfidf_logreg.py          # word+bigram TF-IDF + logistic regression; saves tfidf_logreg.joblib
python embed_logreg.py          # frozen MiniLM sentence embeddings + logistic regression
python predict.py "Headline. Article text ..."   # score text with the saved TF-IDF model
```

## Is the accuracy real? Leakage-aware evaluation

```bash
python leakage_probe.py         # how well trivial cues (length, "!", Reuters, URLs ...) predict the label
python evaluate.py              # NB and TF-IDF+LogReg: full text / title only / description only
python evaluate.py --external label_sheet.csv   # + test on hand-labelled articles from another source
```

`evaluate.py` writes `results.md`. Text is scrubbed of obvious source cues by
default (`--no-scrub` to disable). If the random-split score is near 100% but the
EXTERNAL score is far lower, the model is recognising the source, not truthfulness.

## Better labels

Fact-check verdicts describe a *claim*, not the article they were matched to, so
they are only hints.

```bash
python make_label_sheet.py --labeled news_articles_labeled.csv   # -> label_sheet.csv
# fill the human_label column with fake / real / skip (aim for a few hundred rows)
python merge.py --human-labels label_sheet.csv                   # use as training labels
python evaluate.py --external label_sheet.csv                    # or as an independent test set
```

`verdicts.py` normalises verdict text (including several languages) into
fake / real / mixed / satire / unclear so the sheet can be reviewed quickly.

## Caveat

The Kaggle dataset has strong source cues (real articles carry a Reuters
dateline, which `merge.py` strips), so high accuracy on it does not prove a model
detects falsehood. Check results on independently collected, hand-verified
articles.
