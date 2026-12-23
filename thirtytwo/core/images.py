"""Reading X-rays, resizing them for the detectors, and thumbnails for finding copies."""

from pathlib import Path

import numpy as np

IMG_EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def read_gray(path):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im


def resize_long(path, dst, long_side=1280, quality=95):
    """Save a grayscale JPEG copy with the long side capped at long_side. Returns (W, H, scale)."""
    import cv2
    im = read_gray(path)
    h, w = im.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        im = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return w, h, s


def thumb_of(im):
    """64x32 grey thumbnail used to find copies of the same X-ray"""
    import cv2
    return cv2.resize(im, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def thumb_file(path):
    return thumb_of(read_gray(path))
