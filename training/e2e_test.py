"""Renders fake displays and writes them as raw RGBA for e2e_test.mjs. Usage: python e2e_test.py out.json"""
import base64
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from make_fake_display import draw

CASES = [(132, 84, 67), (118, 76, 58), (99, 61, 102), (145, 92, 71), (107, 70, 88), (160, 100, 45)]

out = []
with tempfile.TemporaryDirectory() as d:
    for i, vals in enumerate(CASES):
        p = Path(d) / f"{i}.png"
        draw(vals, p, seed=i)
        rgba = np.asarray(Image.open(p).convert("RGBA"))
        out.append({"expected": list(vals), "W": rgba.shape[1], "H": rgba.shape[0],
                    "rgba": base64.b64encode(rgba.tobytes()).decode()})
Path(sys.argv[1]).write_text(json.dumps(out))
print("wrote", len(out), "cases")
