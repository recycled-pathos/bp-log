"""Draws a fake LCD display with given readings at the layout's slot positions (for end-to-end tests).
Usage: python make_fake_display.py 132 84 67 out.png"""
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import digits_for_value, load_layout, BLANK
from synth import SEGMENTS, _digit_polys


def draw(values, path, seed=0):
    rng = np.random.default_rng(seed)
    layout = load_layout()
    W = layout["display"]["width"]
    H = round(W / layout["display"]["aspect"])
    S = 3
    im = Image.new("RGB", (W * S, H * S), (178, 190, 172))
    d = ImageDraw.Draw(im)
    for field, val in zip(("sys", "dia", "pulse"), values):
        slots = layout["fields"][field]["slots"]
        for (x, y, w, h), c in zip(slots, digits_for_value(val, len(slots))):
            dh = h * H * S * 0.82
            dw = dh * 0.52
            px = (x + w / 2) * W * S - dw / 2 + rng.uniform(-2, 2) * S
            py = (y + h / 2) * H * S - dh / 2 + rng.uniform(-2, 2) * S
            for poly in _digit_polys("abcdefg", px, py, dw, dh, dh * 0.1, dh * 0.02, 0.06):
                d.polygon(poly, fill=(170, 182, 164))
            if c != BLANK:
                for poly in _digit_polys(SEGMENTS[c], px, py, dw, dh, dh * 0.1, dh * 0.02, 0.06):
                    d.polygon(poly, fill=(40, 46, 42))
    im = im.resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.8))
    im.save(path)


if __name__ == "__main__":
    draw([int(v) for v in sys.argv[1:4]], sys.argv[4])
