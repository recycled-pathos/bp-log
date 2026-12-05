"""Contact sheet of model inputs, for eyeballing. Usage: python preview.py [synth|real] [out.png]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import CLASSES


def sheet(x, y, cols=16, scale=2):
    rows = int(np.ceil(len(x) / cols))
    cw, ch = 32 * scale, 48 * scale + 12
    im = Image.new("L", (cols * cw, rows * ch), 128)
    d = ImageDraw.Draw(im)
    for i, (a, c) in enumerate(zip(x, y)):
        tile = Image.fromarray((a * 255).astype(np.uint8)).resize((32 * scale, 48 * scale), Image.NEAREST)
        px, py = (i % cols) * cw, (i // cols) * ch
        im.paste(tile, (px, py + 12))
        d.text((px + 2, py), CLASSES[int(c)], fill=255)
    return im


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "synth"
    out = sys.argv[2] if len(sys.argv) > 2 else f"preview_{kind}.png"
    if kind == "synth":
        from synth import make_dataset
        x, y = make_dataset(96, seed=int(np.random.default_rng().integers(1e6)))
    else:
        from data import load_real
        x, y, _, _ = load_real(augment=0)
        x, y = x[:160], y[:160]
    sheet(x, y).save(out)
    print("wrote", out, len(x), "samples")
