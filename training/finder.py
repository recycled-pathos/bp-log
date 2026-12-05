"""Screen finder: a small fully-convolutional net that predicts heatmaps for the LCD panel's 4 corners.

Input 128x128 RGB, output 4 x 64x64 heatmaps (stride 2). Used twice in the app:
  pass 1 on the whole photo (letterboxed), pass 2 on a straightened, zoomed view around the pass-1 result.
"""
import base64
import json

import numpy as np
import torch
from torch import nn

IN = 128
OUT = 64
STRIDE = IN // OUT

# (op, args...). "conv": in, out, dilation. Convs are 3x3 + BN + ReLU; "head" is a 1x1 conv.
SPEC = [
    ("conv", 3, 12, 1), ("pool",),
    ("conv", 12, 24, 1), ("save", "e2"), ("pool",),
    ("conv", 24, 48, 1), ("conv", 48, 48, 1), ("save", "e3"), ("pool",),
    ("conv", 48, 64, 1), ("conv", 64, 64, 2), ("conv", 64, 64, 4),
    ("up",), ("concat", "e3"), ("conv", 112, 32, 1),
    ("up",), ("concat", "e2"), ("conv", 56, 16, 1),
    ("head", 16, 4),
]


class FinderNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for s in SPEC:
            if s[0] == "conv":
                _, i, o, d = s
                self.layers.append(nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
                                                 nn.BatchNorm2d(o), nn.ReLU()))
            elif s[0] == "head":
                self.layers.append(nn.Conv2d(s[1], s[2], 1))
            else:
                self.layers.append(nn.Identity())

    def forward(self, x):
        saved = {}
        for s, layer in zip(SPEC, self.layers):
            if s[0] in ("conv", "head"):
                x = layer(x)
            elif s[0] == "pool":
                x = nn.functional.max_pool2d(x, 2)
            elif s[0] == "up":
                x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            elif s[0] == "save":
                saved[s[1]] = x
            elif s[0] == "concat":
                x = torch.cat([x, saved[s[1]]], 1)
        return x  # (N, 4, 64, 64) logits


def soft_argmax(logits):
    """(N,4,H,W) logits -> (N,4,2) corner coords in input pixels (pixel centres at integers), and the probabilities."""
    n, k, h, w = logits.shape
    p = torch.softmax(logits.reshape(n, k, -1), -1).reshape(n, k, h, w)
    ys = torch.arange(h, dtype=p.dtype) * STRIDE + (STRIDE - 1) / 2
    xs = torch.arange(w, dtype=p.dtype) * STRIDE + (STRIDE - 1) / 2
    x = (p.sum(2) * xs).sum(-1)
    y = (p.sum(3) * ys).sum(-1)
    return torch.stack([x, y], -1), p


def to_input(rgb_u8):
    """HxWx3 uint8 -> 3xHxW float32 in [-0.5, 0.5]."""
    return (rgb_u8.astype(np.float32) / 255 - 0.5).transpose(2, 0, 1)


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def export_json(model, path, meta=None):
    model = model.eval()
    ops = []
    for s, layer in zip(SPEC, model.layers):
        if s[0] == "conv":
            conv, bn = layer[0], layer[1]
            scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
            w = (conv.weight.detach() * scale[:, None, None, None]).numpy()
            b = (bn.bias.detach() - bn.running_mean * scale).numpy()
            ops.append({"op": "conv", "in": s[1], "out": s[2], "k": 3, "d": s[3], "relu": True, "w": _b64(w), "b": _b64(b)})
        elif s[0] == "head":
            ops.append({"op": "conv", "in": s[1], "out": s[2], "k": 1, "d": 1, "relu": False,
                        "w": _b64(layer.weight.detach().numpy()), "b": _b64(layer.bias.detach().numpy())})
        elif s[0] in ("save", "concat"):
            ops.append({"op": s[0], "name": s[1]})
        else:
            ops.append({"op": s[0]})
    doc = {"arch": "finder-v1", "input": IN, "output": OUT, "stride": STRIDE, "ops": ops, "meta": meta or {}}
    path.write_text(json.dumps(doc), encoding="utf-8")
