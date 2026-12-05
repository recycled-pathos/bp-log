"""Real training data: unzip the app's "training data" exports anywhere under training/data/.

Each export contains labels.csv (file, taken_at, sys, dia, pulse) and the cropped display images.
"""
import csv

import numpy as np
from PIL import Image

from common import DATA_DIR, digits_for_value, load_layout, normalize, sample_slot, to_gray


def find_samples():
    """[(image_path, {field: value})] from every labels.csv under DATA_DIR, de-duplicated by file name."""
    seen, out = set(), []
    for labels in sorted(DATA_DIR.rglob("labels.csv")):
        with labels.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = labels.parent / row["file"]
                if path.name in seen or not path.exists():
                    continue
                seen.add(path.name)
                out.append((path, {k: int(row[k]) for k in ("sys", "dia", "pulse")}))
    return out


def _jitter(rect, rng, strength):
    x, y, w, h = rect
    s = 1 + rng.uniform(-0.08, 0.08) * strength
    cx = x + w / 2 + rng.uniform(-0.07, 0.07) * w * strength
    cy = y + h / 2 + rng.uniform(-0.05, 0.05) * h * strength
    w, h = w * s, h * s * (1 + rng.uniform(-0.04, 0.04) * strength)
    return (cx - w / 2, cy - h / 2, w, h)


def slots_from_image(gray, values, layout, rng=None, strength=0.0):
    sw, sh = layout["slot_size"]
    xs, ys = [], []
    for field, d in layout["fields"].items():
        classes = digits_for_value(values[field], len(d["slots"]))
        for rect, c in zip(d["slots"], classes):
            r = _jitter(rect, rng, strength) if rng is not None and strength > 0 else rect
            img = sample_slot(gray, r, sw, sh)
            if rng is not None and strength > 0:
                img = img + rng.normal(0, rng.uniform(0, 0.02), img.shape)
            xs.append(normalize(img))
            ys.append(c)
    return xs, ys


def load_real(augment=0, samples=None, seed=0):
    """Returns x (N,48,32), y (N,), groups (N,) image index. augment = extra jittered copies per image."""
    layout = load_layout()
    rng = np.random.default_rng(seed)
    samples = find_samples() if samples is None else samples
    xs, ys, gs = [], [], []
    for gi, (path, values) in enumerate(samples):
        gray = to_gray(np.asarray(Image.open(path).convert("RGB")))
        for k in range(1 + augment):
            x, y = slots_from_image(gray, values, layout, rng, strength=0.0 if k == 0 else 1.0)
            xs += x
            ys += y
            gs += [gi] * len(y)
    if not xs:
        return np.zeros((0, 48, 32), np.float32), np.zeros(0, int), np.zeros(0, int)
    return np.stack(xs), np.array(ys), np.array(gs)
