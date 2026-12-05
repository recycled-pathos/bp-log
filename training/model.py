"""Tiny CNN digit classifier (0-9 + blank) and its export to the app's JSON weight format."""
import base64
import json

import numpy as np
import torch
from torch import nn

from common import CLASSES


class DigitNet(nn.Module):
    """Input 1x48x32. 3 x [conv3x3 -> BN -> ReLU -> pool2] -> 64x6x4 -> linear(1536 -> 11)."""

    def __init__(self, widths=(16, 32, 64), n_classes=len(CLASSES)):
        super().__init__()
        layers, c = [], 1
        for i, w in enumerate(widths):
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU()]
            layers.append(nn.AvgPool2d(2) if i == len(widths) - 1 else nn.MaxPool2d(2))
            c = w
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(widths[-1] * 6 * 4, n_classes)

    def forward(self, x):
        return self.fc(self.dropout(self.features(x).flatten(1)))


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def export_json(model: DigitNet, path, meta=None):
    """Fold BatchNorm into the convs and write weights.json for app/js/cnn.js."""
    model = model.eval()
    convs = []
    mods = list(model.features)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Conv2d):
            bn = mods[i + 1]
            scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
            w = (m.weight.detach() * scale[:, None, None, None]).numpy()
            b = (bn.bias.detach() - bn.running_mean * scale).numpy()
            convs.append({"in": m.in_channels, "out": m.out_channels, "w": _b64(w), "b": _b64(b)})
    fc = {"in": model.fc.in_features, "out": model.fc.out_features,
          "w": _b64(model.fc.weight.detach().numpy()), "b": _b64(model.fc.bias.detach().numpy())}
    doc = {"arch": "digitnet-v1", "input": [32, 48], "classes": CLASSES,
           "convs": convs, "fc": fc, "meta": meta or {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
