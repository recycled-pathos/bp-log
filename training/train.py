"""Train the digit classifier on synthetic digits + your real exports, then write app/model/weights.json.

Usage: python train.py [--epochs 15] [--synth 40000] [--no-real]
"""
import argparse
import base64
import json
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn

from common import CACHE_DIR, CLASSES, WEIGHTS_PATH, load_layout, sample_slot
from data import find_samples, load_real
from model import DigitNet, export_json
from synth import make_dataset

SYNTH_VERSION = 3


def synth_cached(n, seed):
    path = CACHE_DIR / f"synth_v{SYNTH_VERSION}_{n}_{seed}.npz"
    if path.exists():
        d = np.load(path)
        return d["x"].astype(np.float32) / 255, d["y"]
    t = time.time()
    x, y = make_dataset(n, seed)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=(x * 255).round().astype(np.uint8), y=y)
    print(f"generated {n} synthetic digits in {time.time() - t:.0f}s")
    return x, y


def accuracy(model, x, y):
    if len(x) == 0:
        return float("nan"), np.zeros(0, int)
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x[:, None])).argmax(1).numpy()
    return float((pred == y).mean()), pred


MAIN_FIELDS = ("sys", "dia", "pulse")


def report_real(model, x, y, g, names, samples):
    """Per-digit accuracy, and how many photos had the main reading (sys/dia/pulse) fully right."""
    acc, pred = accuracy(model, x, y)
    names = np.array(names)
    main = np.array([n.split("[")[0] in MAIN_FIELDS for n in names])
    hist = ~main
    photos_ok = [bool((pred[(g == k) & main] == y[(g == k) & main]).all()) for k in np.unique(g)]
    print(f"  digits: {acc:.4f} overall | main display {np.mean(pred[main] == y[main]):.4f} ({main.sum()}) | "
          f"history display {np.mean(pred[hist] == y[hist]) if hist.any() else float('nan'):.4f} ({hist.sum()})")
    print(f"  main reading fully correct: {sum(photos_ok)}/{len(photos_ok)} photos")
    for i in np.flatnonzero(pred != y)[:25]:
        print(f"    {samples[g[i]]['path'].name} {names[i]}: expected {CLASSES[y[i]]}, got {CLASSES[pred[i]]}")
    return {"real_val_digit_acc": round(acc, 4), "real_val_reading_acc": round(float(np.mean(photos_ok)), 4)}


def write_parity_fixture(model):
    """Inputs + expected outputs so parity_test.mjs can check the JS code against Python."""
    rng = np.random.default_rng(123)
    W, H = 57, 41
    rgb = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    from common import normalize, to_gray
    gray = to_gray(rgb)
    rect = [0.13, 0.21, 0.5, 0.62]
    pre = normalize(sample_slot(gray, rect, 32, 48))
    xs, _ = make_dataset(6, seed=99)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(xs[:, None])).numpy()
    rgba = np.concatenate([rgb, np.full((H, W, 1), 255, np.uint8)], axis=2)
    fixture = {
        "preprocess": {"W": W, "H": H, "rect": rect, "rgba": base64.b64encode(rgba.tobytes()).decode(),
                       "expected": pre.ravel().tolist()},
        "model": {"inputs": [x.ravel().tolist() for x in xs], "logits": logits.tolist()},
    }
    (CACHE_DIR / "parity.json").write_text(json.dumps(fixture))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--synth", type=int, default=40000)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="only evaluate the last trained model on all real photos")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    load_layout()  # fail early if the layout is broken

    if args.eval:
        model = DigitNet()
        model.load_state_dict(torch.load(CACHE_DIR / "digitnet.pt"))
        samples = find_samples()
        x, y, g, names = load_real(samples=samples)
        report_real(model, x, y, g, names, samples)
        return

    xs, ys = synth_cached(args.synth, args.seed)
    nval = len(xs) // 10
    xs_val, ys_val, xs_tr, ys_tr = xs[:nval], ys[:nval], xs[nval:], ys[nval:]

    samples = [] if args.no_real else find_samples()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(samples))
    n_val_img = len(samples) // 5 if len(samples) >= 5 else 0
    val_s = [samples[i] for i in order[:n_val_img]]
    tr_s = [samples[i] for i in order[n_val_img:]]
    xr_tr, yr_tr, _, _ = load_real(augment=15, samples=tr_s, seed=args.seed) if tr_s else load_real(samples=[])
    xr_val, yr_val, gr_val, nr_val = load_real(augment=0, samples=val_s) if val_s else load_real(samples=[])
    print(f"synthetic: {len(xs_tr)} train / {len(xs_val)} val | real photos: {len(tr_s)} train / {len(val_s)} val "
          f"({len(xr_tr)} / {len(xr_val)} digit crops)")

    # Real crops are oversampled to ~40% of each epoch once there are any.
    x_all = np.concatenate([xs_tr, xr_tr]) if len(xr_tr) else xs_tr
    y_all = np.concatenate([ys_tr, yr_tr]) if len(xr_tr) else ys_tr
    w = np.ones(len(x_all))
    if len(xr_tr):
        w[len(xs_tr):] = (0.4 / 0.6) * len(xs_tr) / len(xr_tr)
    w /= w.sum()

    model = DigitNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    steps_per_epoch = len(xs_tr) // 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    X, Y = torch.from_numpy(x_all[:, None]), torch.from_numpy(y_all).long()

    for epoch in range(args.epochs):
        model.train()
        t, total = time.time(), 0.0
        idx = torch.from_numpy(rng.choice(len(x_all), steps_per_epoch * 256, p=w))
        for b in idx.split(256):
            xb = X[b]
            # cheap extra augmentation: random 0-2px shifts
            dx, dy = (int(v) for v in rng.integers(-2, 3, 2))
            xb = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
            loss = loss_fn(model(xb), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        acc_s, _ = accuracy(model, xs_val, ys_val)
        acc_r, _ = accuracy(model, xr_val, yr_val)
        real = f" | real val digits {acc_r:.4f}" if len(xr_val) else ""
        print(f"epoch {epoch + 1:2d}  loss {total / steps_per_epoch:.4f}  synth val {acc_s:.4f}{real}  ({time.time() - t:.0f}s)")

    meta = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "real_photos": len(samples), "synth_val_acc": round(accuracy(model, xs_val, ys_val)[0], 4)}
    if len(xr_val):
        print("held-out real photos:")
        meta.update(report_real(model, xr_val, yr_val, gr_val, nr_val, val_s))
    export_json(model, WEIGHTS_PATH, meta)
    torch.save(model.state_dict(), CACHE_DIR / "digitnet.pt")
    write_parity_fixture(model)
    print("wrote", WEIGHTS_PATH, meta)


if __name__ == "__main__":
    main()
