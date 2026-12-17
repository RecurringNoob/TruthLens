"""BERT fine-tuning. Run: python bert.py --per-class 10000

Uses dynamic padding via tf.data (no padding everything to 512 tokens) and a
shorter max length, since inputs are headlines plus short descriptions.
"""
import tensorflow as tf
from transformers import BertTokenizerFast, TFBertForSequenceClassification

from common import base_parser, load_dataframe, report, split_texts

MODEL_NAME = "bert-base-uncased"
MAX_LEN, BATCH = 192, 16


def make_dataset(tokenizer, texts, labels, shuffle=False):
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
    ds = tf.data.Dataset.from_generator(
        lambda: ((dict(input_ids=enc["input_ids"][i],
                       attention_mask=enc["attention_mask"][i]), int(labels[i]))
                 for i in range(len(texts))),
        output_signature=(
            {"input_ids": tf.TensorSpec([None], tf.int32),
             "attention_mask": tf.TensorSpec([None], tf.int32)},
            tf.TensorSpec([], tf.int32)))
    if shuffle:
        ds = ds.shuffle(2048, seed=42)
    # Pad each batch only to its own longest sequence.
    return ds.padded_batch(BATCH, padded_shapes=({"input_ids": [None],
                                                  "attention_mask": [None]}, [])
                           ).prefetch(tf.data.AUTOTUNE)


def main():
    p = base_parser("BERT fake-news classifier")
    p.set_defaults(epochs=3, per_class=10000)
    args = p.parse_args()

    df = load_dataframe(args.csv, args.per_class, args.seed, scrub=not args.no_scrub)
    X_train, X_val, X_test, y_train, y_val, y_test = split_texts(df, args.seed)

    tok = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model = TFBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"])

    model.fit(make_dataset(tok, X_train, y_train, shuffle=True),
              validation_data=make_dataset(tok, X_val, y_val),
              epochs=args.epochs)

    logits = model.predict(make_dataset(tok, X_test, y_test)).logits
    report(y_test, logits.argmax(axis=-1), "BERT")


if __name__ == "__main__":
    main()
