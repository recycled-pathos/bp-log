"""Finds the LCD panel's four corners in full photos (best effort), for turning raw photos into training crops.

Usage: python find_display.py <photo>... --sheet out.jpg
Prints JSON {file: [[x,y] x4 in EXIF-rotated full-res pixels, TL TR BR BL] or null}.
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageOps

TARGET_ASPECT = 1.70


def load_rgb(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def order_corners(pts):
    pts = np.asarray(pts, float).reshape(4, 2)
    s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]])


def quad_aspect(q):
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return w / max(h, 1)


def find(rgb):
    H, W = rgb.shape[:2]
    scale = 1000 / max(H, W)
    small = cv2.resize(rgb, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    area_img = gray.shape[0] * gray.shape[1]
    best, best_score = None, 0
    for lo, hi in ((30, 90), (20, 60), (50, 150)):
        edges = cv2.dilate(cv2.Canny(gray, lo, hi), np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            hull = cv2.convexHull(c)
            a = cv2.contourArea(hull)
            if a < 0.03 * area_img or a > 0.9 * area_img:
                continue
            for eps in (0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
                if len(approx) == 4:
                    break
            else:
                continue
            q = order_corners(approx)
            asp = quad_aspect(q)
            if not 1.35 < asp < 2.1:
                continue
            # The LCD is darker than its bezel: prefer dark-inside quads, then larger ones.
            mask = np.zeros_like(gray)
            cv2.fillConvexPoly(mask, q.astype(np.int32), 255)
            inside = gray[mask > 0].mean()
            score = a * (1 - abs(asp - TARGET_ASPECT) / TARGET_ASPECT) * (255 - inside) / 255
            if score > best_score:
                best, best_score = q, score
    return None if best is None else best / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--sheet")
    args = ap.parse_args()
    out, thumbs = {}, []
    for p in args.photos:
        rgb = load_rgb(p)
        q = find(rgb)
        out[p] = None if q is None else q.round(1).tolist()
        if args.sheet:
            vis = rgb.copy()
            if q is not None:
                cv2.polylines(vis, [q.astype(np.int32)], True, (255, 0, 0), 25)
            t = Image.fromarray(vis)
            t.thumbnail((300, 300))
            thumbs.append(t)
    if args.sheet:
        cols = 6
        sheet = Image.new("RGB", (cols * 300, -(-len(thumbs) // cols) * 300), "white")
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols) * 300, (i // cols) * 300))
        sheet.save(args.sheet)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
