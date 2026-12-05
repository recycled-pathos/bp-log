"""Training samples for the screen finder, plus the two-pass inference procedure the app mirrors (app/js/finder.js)."""
import cv2
import numpy as np

from data import find_samples
from finder import IN
from rectify import load_rgb

SRC_MAX = 1000  # photos are kept at this size for augmentation


def load_photos(samples=None):
    """[(rgb ~1000px, corners scaled)] for samples that have corners."""
    out = []
    for s in samples if samples is not None else find_samples():
        if s["corners"] is None:
            continue
        rgb = load_rgb(s["path"])
        f = SRC_MAX / max(rgb.shape[:2])
        out.append((cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), s["corners"] * f, s["path"].name))
    return out


def warp(rgb, src_quad, dst_quad, size, border=(128, 128, 128)):
    """Warp so src_quad (in rgb) lands on dst_quad (in a size x size canvas). Pre-shrinks to limit aliasing."""
    src_quad = np.float32(src_quad)
    dst_quad = np.float32(dst_quad)
    src_w = np.linalg.norm(src_quad[1] - src_quad[0])
    dst_w = np.linalg.norm(dst_quad[1] - dst_quad[0])
    f = min(1.0, 1.5 * dst_w / src_w)
    if f < 1:
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        src_quad = src_quad * f
    M = cv2.getPerspectiveTransform(src_quad, dst_quad)
    return cv2.warpPerspective(rgb, M, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def random_target_quad(rng, size=IN, aspect=1.7):
    """A plausible on-canvas position for the LCD: any scale, rotation, perspective; corners kept inside."""
    for _ in range(100):
        w = size * rng.uniform(0.28, 0.95)
        h = w / aspect * rng.uniform(0.85, 1.15)
        theta = np.deg2rad(rng.normal(0, 12))
        base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        q = base @ R.T + rng.normal(0, 0.06 * w, (4, 2))
        q += np.array([rng.uniform(0, size), rng.uniform(0, size)]) - q.mean(0)
        if q.min() >= 1 and q.max() <= size - 2:
            return q.astype(np.float32)
    return np.float32([[20, 40], [108, 40], [108, 92], [20, 92]])


def photometric(img, rng):
    x = img.astype(np.float32) / 255
    x = x * rng.uniform(0.85, 1.15, 3)  # white balance
    x = x * rng.uniform(0.55, 1.35) + rng.uniform(-0.1, 0.1)
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]] / x.shape[0]
    x = x * (1 + rng.uniform(-0.3, 0.3) * (xx - 0.5) + rng.uniform(-0.3, 0.3) * (yy - 0.5))[..., None]
    for _ in range(rng.poisson(0.6)):  # glare
        cx, cy, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.03, 0.15)
        x = x + (np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2) * rng.uniform(0.3, 1.0))[..., None]
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.3))
    x = x + rng.normal(0, rng.uniform(0, 0.03), x.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def sample(photos, rng):
    rgb, corners, _ = photos[rng.integers(len(photos))]
    q = random_target_quad(rng)
    border = tuple(int(v) for v in rng.integers(0, 256, 3))
    img = warp(rgb, corners, q, IN, border)
    return photometric(img, rng), q


# ---------- two-pass inference (mirrors app/js/finder.js) ----------
def letterbox(rgb, size=IN):
    """Fit the whole photo in a size x size canvas. Returns canvas and the canvas->photo scale/offset."""
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 128, np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return canvas, s, ox, oy


REFINE_QUAD = np.float32([[18, 37], [110, 37], [110, 91], [18, 91]])  # upright LCD, ~72% of the canvas


def find_corners(rgb, predict):
    """predict: (128x128x3 uint8) -> (4,2) corners in canvas coords. Returns corners in rgb coords."""
    canvas, s, ox, oy = letterbox(rgb)
    c1 = (predict(canvas) - [ox, oy]) / s
    zoom = warp(rgb, c1, REFINE_QUAD, IN)
    c2 = predict(zoom)
    M = cv2.getPerspectiveTransform(np.float32(c1), REFINE_QUAD)
    back = cv2.perspectiveTransform(np.float32(c2).reshape(-1, 1, 2), np.linalg.inv(M)).reshape(4, 2)
    return c1, back
