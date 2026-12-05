"""Real training data: anything with a labels.csv under training/data/.

labels.csv columns:
  file      image path relative to the csv
  corners   optional "x0 y0 x1 y1 x2 y2 x3 y3" (TL TR BR BL of the LCD panel in the EXIF-rotated photo).
            Empty = the image is already a display crop (what the app exports).
  sys, dia, pulse, prior_sys, ...   any layout field; empty = unknown (those slots are skipped).
"""
import csv

import cv2
import numpy as np
from PIL import Image

from common import DATA_DIR, digits_for_value, load_layout, normalize, sample_slot, to_gray
from rectify import load_rgb


def find_samples():
    """[{path, corners|None, values{field: int}}] from every labels.csv under DATA_DIR, de-duplicated by file name."""
    layout = load_layout()
    seen, out = set(), []
    for labels in sorted(DATA_DIR.rglob("labels.csv")):
        with labels.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = (labels.parent / row["file"]).resolve()
                if path.name in seen or not path.exists():
                    continue
                seen.add(path.name)
                corners = row.get("corners", "").split()
                values = {k: int(row[k]) for k in layout["fields"] if row.get(k, "").strip()}
                out.append({"path": path,
                            "corners": np.array(corners, float).reshape(4, 2) if corners else None,
                            "values": values})
    return out


class Photo:
    """A labelled image that can produce (optionally jittered) display crops plus a validity mask."""

    def __init__(self, sample, out_w, out_h):
        self.out_w, self.out_h = out_w, out_h
        self.values = sample["values"]
        if sample["corners"] is None:
            rgb = np.asarray(Image.open(sample["path"]).convert("RGB"))
            self.rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            self.corners = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
        else:
            rgb = load_rgb(sample["path"])
            c = sample["corners"].astype(np.float32)
            f = min(1.0, 2 * out_w / np.linalg.norm(c[1] - c[0]))
            self.rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else rgb
            self.corners = c * f

    def crop(self, rng=None, jitter=0.0):
        c = self.corners.copy()
        if rng is not None and jitter > 0:
            size = np.linalg.norm(c[1] - c[0])
            c += rng.normal(0, jitter * size, c.shape).astype(np.float32)
        dst = np.float32([[0, 0], [self.out_w, 0], [self.out_w, self.out_h], [0, self.out_h]])
        M = cv2.getPerspectiveTransform(c, dst)
        img = cv2.warpPerspective(self.rgb, M, (self.out_w, self.out_h), flags=cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_REPLICATE)
        ones = np.ones(self.rgb.shape[:2], np.uint8)
        valid = cv2.warpPerspective(ones, M, (self.out_w, self.out_h), flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return img, valid


def _jitter_rect(rect, rng, strength):
    x, y, w, h = rect
    s = 1 + rng.uniform(-0.08, 0.08) * strength
    cx = x + w / 2 + rng.uniform(-0.07, 0.07) * w * strength
    cy = y + h / 2 + rng.uniform(-0.05, 0.05) * h * strength
    w, h = w * s, h * s * (1 + rng.uniform(-0.04, 0.04) * strength)
    return (cx - w / 2, cy - h / 2, w, h)


def slots_from_crop(rgb, valid, values, layout, rng=None, strength=0.0):
    """Digit-slot inputs + classes for every labelled field whose slots are fully inside the photo."""
    gray = to_gray(rgb)
    H, W = gray.shape
    sw, sh = layout["slot_size"]
    xs, ys, names = [], [], []
    for field, d in layout["fields"].items():
        if field not in values:
            continue
        classes = digits_for_value(values[field], len(d["slots"]))
        for i, (rect, c) in enumerate(zip(d["slots"], classes)):
            x, y, w, h = rect
            if valid[int(y * H):int((y + h) * H) + 1, int(x * W):int((x + w) * W) + 1].min() == 0:
                continue
            r = _jitter_rect(rect, rng, strength) if rng is not None and strength > 0 else rect
            img = sample_slot(gray, r, sw, sh)
            if rng is not None and strength > 0:
                img = img + rng.normal(0, rng.uniform(0, 0.02), img.shape)
            xs.append(normalize(img))
            ys.append(c)
            names.append(f"{field}[{i}]")
    return xs, ys, names


def load_real(augment=0, samples=None, seed=0):
    """x (N,48,32), y (N,), groups (N,) photo index, names (N,) slot names.
    augment = extra copies per photo with jittered framing (simulates imperfect alignment in the app)."""
    layout = load_layout()
    W = layout["display"]["width"]
    H = round(W / layout["display"]["aspect"])
    rng = np.random.default_rng(seed)
    samples = find_samples() if samples is None else samples
    xs, ys, gs, ns = [], [], [], []
    for gi, s in enumerate(samples):
        photo = Photo(s, W, H)
        for k in range(1 + augment):
            rgb, valid = photo.crop(rng, jitter=0.012) if k else photo.crop()
            x, y, n = slots_from_crop(rgb, valid, s["values"], layout, rng, strength=0.6 if k else 0.0)
            xs += x
            ys += y
            ns += n
            gs += [gi] * len(y)
    if not xs:
        return np.zeros((0, 48, 32), np.float32), np.zeros(0, int), np.zeros(0, int), []
    return np.stack(xs), np.array(ys), np.array(gs), ns
