"""Finding copies of the same X-ray: thumbnail distances and ORB keypoint matches."""

from pathlib import Path

import numpy as np

from .images import read_gray


def _standardize(x):
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)


def rms_nearest(a, b=None):
    """RMS difference between standardised thumbnails (zero mean, unit variance, so a copy saved with other
    brightness or contrast still counts) from each one in a to its nearest one in b (to the nearest EARLIER one in a
    when b is None). sqrt(2 - 2 * correlation): ~0.05 for the same X-ray saved twice. Returns (distance, index)."""
    A = _standardize(a)
    B = A if b is None else _standardize(b)
    D = A.shape[1]
    if len(A) == 0 or len(B) == 0:
        return np.full(len(A), np.inf), np.full(len(A), -1)
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    d2 = np.maximum(d2, 0) / D
    if b is None:
        d2[np.triu_indices(len(A))] = np.inf     # only earlier images count
    j = d2.argmin(1)
    return np.sqrt(d2[np.arange(len(A)), j]), j


def thumb_distances(a, b):
    """The same difference as rms_nearest, between every thumbnail of a and every one of b"""
    A, B = _standardize(a), _standardize(b)
    return np.sqrt(np.maximum(2 - 2 * (A @ B.T) / A.shape[1], 0)).astype(np.float32)


def orb_inliers(task):
    """(path_a, path_b) -> number of ORB keypoint matches between two X-rays (1024 px, CLAHE) that one RANSAC
    homography explains. The same X-ray gives hundreds; two X-rays of the same patient (the same teeth, fillings and
    crowns) usually many; different patients few. -1 if an image cannot be read."""
    import cv2
    pa, pb = task

    def load(p):
        im = read_gray(p)
        s = 1024 / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, (int(round(im.shape[1] * s)), int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
    try:
        a, b = load(pa), load(pb)
        orb = cv2.ORB_create(nfeatures=1500)
        ka, da = orb.detectAndCompute(a, None)
        kb, db = orb.detectAndCompute(b, None)
        if da is None or db is None or len(ka) < 10 or len(kb) < 10:
            return 0
        good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 8:
            return 0
        src = np.float32([ka[g.queryIdx].pt for g in good])
        dst = np.float32([kb[g.trainIdx].pt for g in good])
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 10.0)
        return int(mask.sum()) if mask is not None else 0
    except Exception:
        return -1


def pair_montage(pairs, out_path, h=200):
    """[(path_a, path_b, label)] -> one JPEG with each pair side by side and its label (to check near copies by eye)"""
    import cv2
    rows = []
    for pa, pb, label in pairs:
        ims = []
        for p in (pa, pb):
            try:
                im = read_gray(p)
                im = cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)
            except Exception:
                im = np.zeros((h, 2 * h), np.uint8)
            ims.append(im)
        wmax = 2 * h * 2
        canvas = np.full((h + 28, wmax + 10), 255, np.uint8)
        x = 0
        for im in ims:
            w = min(im.shape[1], wmax // 2)
            canvas[28:28 + h, x:x + w] = im[:, :w]
            x += wmax // 2 + 10
        cv2.putText(canvas, str(label)[:120], (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
        rows.append(canvas)
    if not rows:
        return None
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(out_path)
