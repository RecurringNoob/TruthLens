"""Lightweight LSTM variant (smaller model, optional reduced training set).

Run: python lstm_2.py [--train-fraction 0.5]
The previous version always halved the training data. That is now an explicit
option (default 1.0 = use all training data).
"""
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from common import base_parser, load_dataframe, report, split_texts

VOCAB_SIZE, MAX_LEN = 20000, 128


def main():
    p = base_parser("Lightweight LSTM fake-news classifier")
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="fraction of the training split to use (for ablations)")
    p.add_argument("--save", default="lstm_light_model.keras")
    args = p.parse_args()

    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    if args.train_fraction < 1.0:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(X_train), int(len(X_train) * args.train_fraction), replace=False)
        X_train, y_train = [X_train[i] for i in idx], y_train[idx]
        print(f"Using {len(X_train)} training samples")

    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(X_train)
    enc = lambda t: pad_sequences(tok.texts_to_sequences(t), maxlen=MAX_LEN,
                                  padding="post", truncating="post")

    model = Sequential([
        Embedding(VOCAB_SIZE, 64),
        LSTM(32, return_sequences=True),
        Dropout(0.5),
        LSTM(16),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    history = model.fit(enc(X_train), y_train, epochs=args.epochs, batch_size=32,
                        validation_data=(enc(X_val), y_val),
                        callbacks=[EarlyStopping(patience=2, restore_best_weights=True)])

    y_pred = (model.predict(enc(X_test)).ravel() > 0.5).astype(int)
    report(y_test, y_pred, "Lightweight LSTM")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, key in zip(ax, ["accuracy", "loss"]):
        a.plot(history.history[key], label=f"train {key}")
        a.plot(history.history[f"val_{key}"], label=f"val {key}")
        a.set_xlabel("Epoch"); a.legend()
    plt.tight_layout(); plt.savefig("training_history.png")

    model.save(args.save)
    print("Model saved to", args.save)


if __name__ == "__main__":
    main()
