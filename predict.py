"""Classify one cropped face and explain the predicted class."""
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image
from matplotlib import colormaps
from data import pixels, LABELS


def gradcam(model, image, cls):
    probe = tf.keras.Model(model.inputs[0], [model.get_layer("features").output, model.output])
    with tf.GradientTape() as tape:
        maps, logits = probe(image[None], training=False)
        score = logits[0, cls]
    weights = tf.reduce_mean(tape.gradient(score, maps), axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(maps[0] * weights, axis=-1))
    return tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Path to one cropped face")
    p.add_argument("--model", default="results/model.keras")
    p.add_argument("--overlay", default="overlay.png")
    args = p.parse_args()
    model = tf.keras.models.load_model(args.model, compile=False)
    x = pixels(args.image)
    scores = tf.nn.softmax(model(x[None], training=False)[0]).numpy()
    cls = int(scores.argmax())
    print(f"{LABELS[cls]} | score softmax = {scores[cls]:.3f}")
    heat = gradcam(model, x, cls)
    size = (384, 384)
    mask = np.asarray(Image.fromarray(heat).resize(size, Image.Resampling.BILINEAR))
    rgb = colormaps["inferno"](mask, bytes=True)[..., :3]
    Image.blend(Image.fromarray(x).resize(size), Image.fromarray(rgb), .42).save(args.overlay)
    print("Grad-CAM:", args.overlay)


if __name__ == "__main__":
    main()
