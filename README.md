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

## Caveat

The Kaggle dataset has strong source cues (real articles carry a Reuters
dateline, which `merge.py` strips), so high accuracy on it does not prove a model
detects falsehood. Check results on independently collected, hand-verified
articles.
