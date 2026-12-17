"""Deeper (stacked) LSTM classifier. Run: python lstm_1.py"""
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from common import base_parser, load_dataframe, report, split_texts

VOCAB_SIZE, MAX_LEN = 20000, 128


def main():
    args = base_parser("Stacked LSTM fake-news classifier").parse_args()
    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    # Fit the tokenizer on training data only (no leakage from val/test).
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(X_train)
    enc = lambda t: pad_sequences(tok.texts_to_sequences(t), maxlen=MAX_LEN,
                                  padding="post", truncating="post")

    model = Sequential([
        Embedding(VOCAB_SIZE, 128),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(32, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(enc(X_train), y_train, epochs=args.epochs, batch_size=64,
              validation_data=(enc(X_val), y_val),
              callbacks=[EarlyStopping(patience=2, restore_best_weights=True)])

    y_pred = (model.predict(enc(X_test)).ravel() > 0.5).astype(int)
    report(y_test, y_pred, "Stacked LSTM")


if __name__ == "__main__":
    main()
