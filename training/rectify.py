"""Perspective-correct the LCD panel of a full photo into a display crop (same framing as the app's guide frame)."""
import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def rectify(rgb, corners, out_w, out_h):
    """corners: TL, TR, BR, BL in pixel coords of rgb. Downscales first so the warp doesn't alias."""
    corners = np.asarray(corners, np.float32)
    w_src = max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
    f = min(1.0, 2 * out_w / w_src)
    if f < 1:
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        corners = corners * f
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(rgb, M, (out_w, out_h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
