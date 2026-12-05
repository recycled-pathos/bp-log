"""Shared constants and preprocessing. Must stay numerically identical to app/js/preprocess.js."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAYOUT_PATH = ROOT / "app" / "layout.json"
WEIGHTS_PATH = ROOT / "app" / "model" / "weights.json"
DATA_DIR = ROOT / "training" / "data"
CACHE_DIR = ROOT / "training" / ".cache"

CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank"]
BLANK = 10
SS = 2


def load_layout():
    return json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> HxW float64 in [0,1]."""
    rgb = rgb.astype(np.float64)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255


def _bilinear(gray, x, y):
    H, W = gray.shape
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = x - x0
    fy = y - y0
    a, b = gray[y0, x0], gray[y0, x1]
    c, d = gray[y1, x0], gray[y1, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def sample_slot(gray, rect, out_w, out_h):
    """Sample rect (fractions of the image) to out_h x out_w float64, same math as JS."""
    H, W = gray.shape
    nx, ny, nw, nh = rect
    x0, y0, sw, sh = nx * W, ny * H, nw * W, nh * H
    ox = np.arange(out_w)[None, :, None, None]
    oy = np.arange(out_h)[:, None, None, None]
    sx = np.arange(SS)[None, None, None, :]
    sy = np.arange(SS)[None, None, :, None]
    px = x0 + (ox + (sx + 0.5) / SS) * sw / out_w - 0.5
    py = y0 + (oy + (sy + 0.5) / SS) * sh / out_h - 0.5
    px, py = np.broadcast_arrays(px, py)
    acc = _bilinear(gray, px, py)
    # Sum in the same order as JS (sy outer, sx inner) to keep float results identical.
    total = np.zeros((out_h, out_w))
    for j in range(SS):
        for i in range(SS):
            total = total + acc[:, :, j, i]
    return total / (SS * SS)


def normalize(v: np.ndarray) -> np.ndarray:
    flat = v.ravel()
    s = np.sort(flat)
    n = s.size
    lo = s[int(np.floor(0.02 * (n - 1)))]
    hi = s[int(np.floor(0.98 * (n - 1)))]
    rng = max(hi - lo, 0.15)
    return np.clip((hi - v) / rng, 0, 1).astype(np.float32)


def slot_rects(layout):
    """[(field, index, rect)] in the same order as the app."""
    out = []
    for field, d in layout["fields"].items():
        for i, rect in enumerate(d["slots"]):
            out.append((field, i, rect))
    return out


def digits_for_value(value: int, n_slots: int):
    """Right-aligned digit classes with leading blanks, e.g. 84 in 3 slots -> [blank, 8, 4]."""
    s = str(int(value))
    if len(s) > n_slots:
        raise ValueError(f"{value} does not fit in {n_slots} slots")
    return [BLANK] * (n_slots - len(s)) + [int(c) for c in s]
