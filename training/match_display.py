"""Locate the LCD in photos by feature-matching against a straightened reference crop.

Usage: python match_display.py <reference_crop.png> <photo>... --out corners.json [--sheet sheet.jpg]
Writes {photo: {"corners": [[x,y] x4 TL TR BR BL] | null, "inliers": n}}.
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image

from rectify import load_rgb, rectify

WORK = 1600  # longest side used for matching


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet")
    args = ap.parse_args()

    ref = cv2.cvtColor(np.asarray(Image.open(args.reference).convert("RGB")), cv2.COLOR_RGB2GRAY)
    rh, rw = ref.shape
    sift = cv2.SIFT_create(nfeatures=4000)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kr, dr = sift.detectAndCompute(clahe.apply(ref), None)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ref_corners = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2)

    results, thumbs = {}, []
    for p in args.photos:
        rgb = load_rgb(p)
        f = WORK / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        kp, dp = sift.detectAndCompute(clahe.apply(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)), None)
        corners, inliers = None, 0
        if dp is not None and len(kp) > 10:
            good = [m for m, n in matcher.knnMatch(dr, dp, k=2) if m.distance < 0.75 * n.distance]
            if len(good) >= 12:
                src = np.float32([kr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if H is not None:
                    inliers = int(mask.sum())
                    corners = (cv2.perspectiveTransform(ref_corners, H).reshape(4, 2) / f).round(1).tolist()
        results[p] = {"corners": corners if inliers >= 15 else None, "inliers": inliers}
        print(f"{p}: {inliers} inliers{'' if inliers >= 15 else '  (no match)'}")
        if args.sheet:
            t = Image.fromarray(rectify(rgb, corners, 340, 200)) if results[p]["corners"] else Image.new("RGB", (340, 200), "red")
            thumbs.append(t)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    if args.sheet:
        cols = 4
        sheet = Image.new("RGB", (cols * 345, -(-len(thumbs) // cols) * 205), "white")
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols) * 345, (i // cols) * 205))
        sheet.save(args.sheet)


if __name__ == "__main__":
    main()
