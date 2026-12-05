"""Train on the training split, select by validation loss, evaluate once on test."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from data import load, split, SIZE, LABELS


def build():
    L = keras.layers
    inputs = keras.Input((SIZE, SIZE, 3))
    x = L.Rescaling(1/255)(inputs)
    x = L.RandomFlip("horizontal", seed=42)(x)
    for width in (16, 32, 48):
        x = L.Conv2D(width, 3, padding="same", activation="relu")(x)
        x = L.MaxPooling2D()(x)
    x = L.Conv2D(64, 3, padding="same", activation="relu", name="features")(x)
    x = L.GlobalAveragePooling2D()(x)
    logits = L.Dense(2, name="logits")(x)
    model = keras.Model(inputs, logits)
    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def metrics(y, pred):
    return dict(report=classification_report(y, pred, labels=[0, 1], target_names=LABELS,
                output_dict=True, zero_division=0), confusion=confusion_matrix(y, pred, labels=[0,1]).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="dataset.zip")
    p.add_argument("--output", default="results")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(42)
    x, y, ids, info = load(args.archive)
    parts = split(y)
    a, b, c = parts.values()
    info["counts"] = {k: np.bincount(y[idx]).tolist() for k, idx in parts.items()}
    print(info, flush=True)
    # Store only fingerprints, never the faces or names.
    (out/"split.csv").write_text("sha256,split,label\n"+"".join(
        f"{ids[i]},{k},{LABELS[y[i]]}\n" for k, idx in parts.items() for i in idx))
    model = build()
    best = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    hist = model.fit(x[a], y[a], validation_data=(x[b], y[b]), epochs=18, batch_size=64,
                     callbacks=[best], verbose=2).history
    model.save(out/"model.keras")
    # A simple baseline that sees only six global colour statistics.
    stats = np.c_[x.mean((1,2)), x.std((1,2))]/255
    base = LogisticRegression(max_iter=500).fit(stats[a], y[a])
    scores = tf.nn.softmax(model.predict(x[c], verbose=0), axis=1).numpy()
    pred = scores.argmax(1)
    info.update(labels=LABELS, history=hist, best_epoch=int(np.argmin(hist["val_loss"]))+1,
                cnn=metrics(y[c], pred), baseline=metrics(y[c], base.predict(stats[c])))
    (out/"metrics.json").write_text(json.dumps(info, indent=2))
    print(info["cnn"])
    from figures import plots
    plots(info, out, model, x[c], y[c], scores)


if __name__ == "__main__":
    main()
