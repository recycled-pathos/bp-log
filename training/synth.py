"""Synthetic 7-segment LCD digit slots, rendered then passed through the same sampling as real photos."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import BLANK, normalize, sample_slot

SEGMENTS = {
    0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc",
    5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg",
}
# Some LCD fonts draw these differently.
VARIANTS = {6: ["fgedc"], 7: ["abcf"], 9: ["abcfg"]}

R = 3                 # render scale relative to the 32x48 output
SW, SH = 32 * R, 48 * R  # slot canvas
SUPER = 2             # extra antialiasing when drawing


def _seg_poly(p, q, t, gap):
    """Hexagonal segment from point p to q (pixels), thickness t."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.linalg.norm(d)
    u = d / L
    n = np.array([-u[1], u[0]])
    p, q = p + u * gap, q - u * gap
    h = t / 2
    return [tuple(p), tuple(p + u * h + n * h), tuple(q - u * h + n * h),
            tuple(q), tuple(q - u * h - n * h), tuple(p + u * h - n * h)]


def _digit_polys(segs, x, y, w, h, t, gap, slant):
    l, r = x + t / 2, x + w - t / 2
    top, mid, bot = y + t / 2, y + h / 2, y + h - t / 2
    pts = {
        "a": ((l, top), (r, top)), "b": ((r, top), (r, mid)), "c": ((r, mid), (r, bot)),
        "d": ((l, bot), (r, bot)), "e": ((l, mid), (l, bot)), "f": ((l, top), (l, mid)),
        "g": ((l, mid), (r, mid)),
    }
    polys = []
    for s in segs:
        poly = _seg_poly(*pts[s], t, gap)
        polys.append([(px + slant * (y + h - py), py) for px, py in poly])
    return polys


def _segs_for(d, rng):
    if d == 7:  # Omron draws 7 with the top-left segment
        return "abcf" if rng.random() < 0.8 else "abc"
    if d in VARIANTS and rng.random() < 0.25:
        return rng.choice(VARIANTS[d])
    return SEGMENTS[d]


def render_slot(cls, rng):
    """Return a 48x32 normalized float32 array for class cls (0-9 or BLANK)."""
    S = SUPER
    W, H = SW * S, SH * S
    lit = Image.new("L", (W, H), 0)
    ghost = Image.new("L", (W, H), 0)
    dl, dg = ImageDraw.Draw(lit), ImageDraw.Draw(ghost)

    # Digit geometry: misalignment of the slot box is simulated by offset/scale jitter.
    h = H * rng.uniform(0.62, 0.95)
    w = h * rng.uniform(0.42, 0.62)
    t = h * rng.uniform(0.07, 0.14)
    gap = t * rng.uniform(0.05, 0.35)
    slant = rng.uniform(0.0, 0.12)
    cx = W / 2 + rng.uniform(-0.12, 0.12) * W
    cy = H / 2 + rng.uniform(-0.08, 0.08) * H
    x, y = cx - w / 2, cy - h / 2
    pitch = w * rng.uniform(1.15, 1.45)

    def draw_digit(d, xx):
        segs = _segs_for(d, rng) if d is not None else ""
        for poly in _digit_polys("abcdefg", xx, y, w, h, t, gap, slant):
            dg.polygon(poly, fill=255)
        for poly in _digit_polys(segs, xx, y, w, h, t, gap, slant):
            dl.polygon(poly, fill=255)

    draw_digit(None if cls == BLANK else int(cls), x)
    # Neighbour digits bleeding in from adjacent slots.
    for side in (-1, 1):
        if rng.random() < 0.6:
            nd = None if rng.random() < 0.3 else int(rng.integers(0, 10))
            draw_digit(nd, x + side * pitch)
    # Round icons ("OK" badge, heart) next to the leftmost pulse digit: rings that may be cut by the slot edge.
    if rng.random() < (0.45 if cls == BLANK else 0.15):
        r = rng.uniform(0.18, 0.45) * W
        cx_ = rng.choice([rng.uniform(-0.3, 0.35), rng.uniform(0.65, 1.3)]) * W if cls != BLANK else rng.uniform(-0.2, 1.0) * W
        cy_ = rng.uniform(0.45, 0.95) * H
        lw = max(2, int(r * rng.uniform(0.08, 0.16)))
        dl.ellipse([cx_ - r, cy_ - r, cx_ + r, cy_ + r], outline=255, width=lw)
        if rng.random() < 0.6:
            r2 = r * rng.uniform(0.7, 0.85)
            dl.ellipse([cx_ - r2, cy_ - r2, cx_ + r2, cy_ + r2], outline=255, width=max(2, lw // 2))
        if rng.random() < 0.5:  # "OK" letters
            dl.text((cx_ - r * 0.5, cy_ - r * 0.35), "OK", fill=255, font_size=int(r * 0.7))
    # Stray icons / unit labels.
    if rng.random() < 0.25:
        for _ in range(int(rng.integers(1, 3))):
            bx, by = rng.uniform(0, W), rng.choice([rng.uniform(0, H * 0.15), rng.uniform(H * 0.85, H)])
            bw, bh = rng.uniform(0.05, 0.3) * W, rng.uniform(0.03, 0.08) * H
            dl.rectangle([bx, by, bx + bw, by + bh], fill=255)

    lit = np.asarray(lit.resize((SW, SH), Image.BOX), dtype=np.float64) / 255
    ghost = np.asarray(ghost.resize((SW, SH), Image.BOX), dtype=np.float64) / 255

    bg = rng.uniform(0.45, 0.95)
    contrast = rng.uniform(0.18, 0.75) * bg
    ghost_c = rng.uniform(0.0, 0.05) * bg
    img = bg - ghost * ghost_c
    img = img * (1 - lit) + (bg - contrast) * lit

    # Uneven lighting, glare, blur, noise.
    yy, xx = np.mgrid[0:SH, 0:SW] / np.array([SH, SW])[:, None, None]
    img = img * (1 + rng.uniform(-0.25, 0.25) * (xx - 0.5) + rng.uniform(-0.25, 0.25) * (yy - 0.5))
    if rng.random() < 0.3:
        gx, gy, gr = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.15, 0.6)
        glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (gr ** 2)))
        img = img + glare * rng.uniform(0.1, 0.5)
    pil = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))
    pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2.2)))
    img = np.asarray(pil, dtype=np.float64) / 255
    img = img + rng.normal(0, rng.uniform(0, 0.04), img.shape)

    return normalize(sample_slot(img, (0, 0, 1, 1), 32, 48))


def make_dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 11, n)
    x = np.stack([render_slot(int(c), rng) for c in y])
    return x, y
