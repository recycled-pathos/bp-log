"""Train the screen finder and evaluate the full photo -> corners -> digits pipeline on held-out photos.

Usage: python train_finder.py [--steps 4000] [--eval]
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch

from common import CACHE_DIR, ROOT, load_layout
from data import Photo, find_samples, slots_from_crop
from finder import FinderNet, IN, OUT, STRIDE, export_json, soft_argmax, to_input
from finder_data import find_corners, load_photos, sample
from model import DigitNet

FINDER_PATH = ROOT / "app" / "model" / "finder.json"


def gaussian_targets(q, sigma=1.2):
    ys, xs = np.mgrid[0:OUT, 0:OUT] * STRIDE + (STRIDE - 1) / 2
    t = np.exp(-((xs[None] - q[:, 0, None, None]) ** 2 + (ys[None] - q[:, 1, None, None]) ** 2) / (2 * (sigma * STRIDE) ** 2))
    return t / t.sum((1, 2), keepdims=True)


def make_predict(model):
    model.eval()

    def predict(img):
        with torch.no_grad():
            c, _ = soft_argmax(model(torch.from_numpy(to_input(img))[None]))
        return c[0].numpy()
    return predict


def evaluate(model, samples, label):
    """Corner error and end-to-end main-reading accuracy using the digit model."""
    layout = load_layout()
    W = layout["display"]["width"]
    H = round(W / layout["display"]["aspect"])
    digit = DigitNet()
    digit.load_state_dict(torch.load(CACHE_DIR / "digitnet.pt"))
    digit.eval()
    predict = make_predict(model)
    errs1, errs2, reads = [], [], []
    for s in samples:
        photo = Photo(s, W, H)  # photo.rgb is the (possibly shrunk) image, photo.corners the truth in it
        rgb, truth = photo.rgb, photo.corners
        c1, c2 = find_corners(rgb, predict)
        width = np.linalg.norm(truth[1] - truth[0])
        e1 = np.abs(c1 - truth).max() / width * 100
        e2 = np.abs(c2 - truth).max() / width * 100
        errs1.append(e1)
        errs2.append(e2)
        # read digits from the found corners
        found = Photo({"path": s["path"], "corners": None, "values": s["values"]}, W, H)
        found.rgb, found.corners = rgb, np.float32(c2)
        crop, valid = found.crop()
        x, y, names = slots_from_crop(crop, valid, {k: v for k, v in s["values"].items() if not k.startswith("prior")}, layout)
        with torch.no_grad():
            pred = digit(torch.from_numpy(np.stack(x)[:, None])).argmax(1).numpy()
        ok = bool((pred == np.array(y)).all())
        reads.append(ok)
        print(f"  {s['path'].name}: corner error pass1 {e1:4.1f}%  pass2 {e2:4.1f}%  main reading {'ok' if ok else 'WRONG'}")
    print(f"{label}: median corner error {np.median(errs1):.1f}% -> {np.median(errs2):.1f}% (max {np.max(errs2):.1f}%), "
          f"main reading correct {sum(reads)}/{len(reads)}")
    return {"median_corner_err_pct": round(float(np.median(errs2)), 2), "reading_acc": round(float(np.mean(reads)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true", help="train on every photo (no hold-out)")
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    samples = [s for s in find_samples() if s["corners"] is not None]
    order = np.random.default_rng(1).permutation(len(samples))
    n_val = 0 if args.all else max(1, len(samples) // 5)
    val = [samples[i] for i in order[:n_val]]
    train = [samples[i] for i in order[n_val:]]

    model = FinderNet()
    if args.eval:
        model.load_state_dict(torch.load(CACHE_DIR / "finder.pt"))
        evaluate(model, val or samples, "held-out" if val else "all")
        return

    photos = load_photos(train)
    print(f"finder: {len(photos)} training photos, {len(val)} held out")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps)
    t = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        batch = [sample(photos, rng) for _ in range(args.batch)]
        x = torch.from_numpy(np.stack([to_input(b[0]) for b in batch]))
        q = np.stack([b[1] for b in batch])
        target = torch.from_numpy(np.stack([gaussian_targets(qq) for qq in q])).float()
        logits = model(x)
        coords, p = soft_argmax(logits)
        loss_xy = (coords - torch.from_numpy(q)).abs().mean() / STRIDE
        logp = torch.log_softmax(logits.flatten(2), -1)
        loss_ce = -(target.flatten(2) * logp).sum(-1).mean()
        loss = loss_xy + 0.2 * loss_ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            print(f"step {step}  loss {loss.item():.3f}  mean corner err {loss_xy.item() * STRIDE:.2f}px  ({time.time() - t:.0f}s)", flush=True)
    torch.save(model.state_dict(), CACHE_DIR / "finder.pt")
    meta = {"trained_photos": len(photos)}
    if val:
        meta.update(evaluate(model, val, "held-out"))
    export_json(model, FINDER_PATH, meta)

    # parity fixture for the JS port
    rng2 = np.random.default_rng(7)
    img, _ = sample(photos, rng2)
    with torch.no_grad():
        logits = model(torch.from_numpy(to_input(img))[None])
        c, _ = soft_argmax(logits)
    (CACHE_DIR / "finder_parity.json").write_text(json.dumps({
        "img": img.flatten().tolist(), "corners": c[0].numpy().tolist(),
        "logits_sample": logits[0, :, ::16, ::16].flatten().tolist()}))
    print("wrote", FINDER_PATH, meta)


if __name__ == "__main__":
    main()
