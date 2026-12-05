"""Read the public archive in memory without extracting executable files."""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

REV = "7e500749401bad4bb338790fbdb89b58e41ef2d9"
URL = f"https://codeload.github.com/chandrikadeb7/Face-Mask-Detection/zip/{REV}"
LABELS = ["without_mask", "with_mask"]
SIZE = 64


def pixels(source):
    with Image.open(source) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def load(path):
    path = Path(path)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    unique, conflicts = {}, set()
    skipped = total = 0
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if len(parts) != 4 or parts[1] != "dataset" or parts[2] not in LABELS or not parts[3]:
                continue
            label = LABELS.index(parts[2])
            try:
                x = pixels(io.BytesIO(z.read(name)))
            except (OSError, ValueError):
                skipped += 1
                continue
            total += 1
            key = hashlib.sha256(x.tobytes()).hexdigest()
            if key in unique and unique[key][1] != label:
                conflicts.add(key)
            unique[key] = (x, label)
    for key in conflicts:
        del unique[key]
    ids = sorted(unique)
    x, y = zip(*(unique[k] for k in ids))
    return np.stack(x), np.array(y), np.array(ids), dict(decoded=total, skipped=skipped,
        conflicting_groups=len(conflicts), retained=len(ids))


def split(y):
    train, other = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=42)
    val, test = train_test_split(other, test_size=.5, stratify=y[other], random_state=42)
    return dict(train=train, validation=val, test=test)
