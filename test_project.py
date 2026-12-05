import csv
import json
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from data import pixels, split
from predict import gradcam


class ProjectTests(unittest.TestCase):
    def test_splits(self):
        y = np.tile([0, 1], 100)
        parts = split(y)
        all_ids = np.concatenate(list(parts.values()))
        np.testing.assert_array_equal(np.sort(all_ids), np.arange(len(y)))
        for key, ids in parts.items():
            np.testing.assert_array_equal(ids, split(y)[key])
            self.assertEqual(len(np.unique(y[ids])), 2)

    def test_image(self):
        import io
        buf = io.BytesIO()
        Image.new("L", (32, 45), 128).save(buf, "PNG")
        self.assertEqual(pixels(buf).shape, (64,64,3))

    def test_artifacts(self):
        info = json.loads(Path("results/metrics.json").read_text())
        with open("results/split.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(set(r["sha256"] for r in rows)), len(rows))
        cm = np.array(info["cnn"]["confusion"])
        np.testing.assert_array_equal(cm.sum(1), info["counts"]["test"])
        self.assertAlmostEqual(cm.trace()/cm.sum(), info["cnn"]["report"]["accuracy"])

    def test_saved_model_and_heatmap(self):
        m = tf.keras.models.load_model("results/model.keras", compile=False)
        x = np.full((64,64,3), 128, dtype=np.uint8)
        self.assertEqual(tuple(m(x[None]).shape), (1,2))
        for cls in (0,1):
            heat = gradcam(m,x,cls)
            self.assertEqual(heat.shape,(8,8))
            self.assertTrue(np.isfinite(heat).all() and heat.min()>=0 and heat.max()<=1)


if __name__ == "__main__":
    unittest.main()
