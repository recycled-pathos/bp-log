"""Prototype: can we find the screen using only its never-changing parts, with browser-available detectors?

Compares detected corners with the reference corners in .cache/corners.json (from full-content SIFT matching).
"""
import json
import sys
import time

import cv2
import numpy as np
from PIL import Image

from rectify import load_rgb

REF = ".cache/reference.png"  # 1020x600 straightened LCD
# Regions of the reference that change between readings / modes (x0, y0, x1, y1) in reference pixels.
VARIABLE = [
    (470, 85, 805, 585),    # main digits incl. OK icon
    (170, 160, 335, 390),   # history digits incl. heart icon
    (800, 85, 1015, 165),   # date/time + LATEST, top right
    (170, 95, 330, 160),    # history date/time
    (10, 95, 120, 140),     # PRIOR label
    (0, 0, 140, 70),        # memo icon area, top left
]


def static_mask(shape, enabled):
    m = np.full(shape, 255, np.uint8)
    if enabled:
        for x0, y0, x1, y1 in VARIABLE:
            m[y0:y1, x0:x1] = 0
    return m


def make(name):
    if name == "orb":
        return cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=10, fastThreshold=10), cv2.NORM_HAMMING
    if name == "akaze":
        return cv2.AKAZE_create(threshold=0.0005), cv2.NORM_HAMMING
    if name == "sift":
        return cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2
    if name == "brisk":
        return cv2.BRISK_create(thresh=20), cv2.NORM_HAMMING


def run(det_name, masked, work=1200):
    det, norm = make(det_name)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    ref = cv2.cvtColor(np.asarray(Image.open(REF).convert("RGB")), cv2.COLOR_RGB2GRAY)
    ref_s = cv2.resize(ref, (510, 300), interpolation=cv2.INTER_AREA)  # closer to the LCD's size in a phone photo
    kr, dr = det.detectAndCompute(clahe.apply(ref_s), static_mask(ref_s.shape, masked) if not masked else
                                  cv2.resize(static_mask(ref.shape, True), (510, 300), interpolation=cv2.INTER_NEAREST))
    truth = json.load(open(".cache/corners.json"))
    bm = cv2.BFMatcher(norm)
    rc = np.float32([[0, 0], [510, 0], [510, 300], [0, 300]]).reshape(-1, 1, 2)
    errs, ok, t_total = [], 0, 0
    for p, tr in truth.items():
        rgb = load_rgb(p)
        f = work / max(rgb.shape[:2])
        g = clahe.apply(cv2.cvtColor(cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
        t = time.time()
        kp, dp = det.detectAndCompute(g, None)
        corners = None
        if dp is not None and len(kp) > 10:
            good = [m[0] for m in bm.knnMatch(dr, dp, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(good) >= 10:
                src = np.float32([kr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                if H is not None and mask.sum() >= 12:
                    corners = cv2.perspectiveTransform(rc, H).reshape(4, 2) / f
        t_total += time.time() - t
        name = p.split("/")[-1]
        if tr["corners"] is None:
            status = "found" if corners is not None else "-"
            print(f"  {name}: no reference corners; {status}")
            continue
        if corners is None:
            print(f"  {name}: NOT FOUND")
            continue
        T = np.array(tr["corners"])
        err = np.abs(corners - T).max() / np.linalg.norm(T[1] - T[0]) * 100
        errs.append(err)
        ok += err < 2.5
        print(f"  {name}: corner error {err:.1f}% of screen width")
    n = sum(1 for v in truth.values() if v["corners"])
    print(f"{det_name} masked={masked}: {ok}/{n} within 2.5%, median err {np.median(errs) if errs else float('nan'):.1f}%, "
          f"{t_total / len(truth) * 1000:.0f} ms/photo (python, {work}px)")


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        d, m = spec.split(":")
        run(d, m == "masked")
