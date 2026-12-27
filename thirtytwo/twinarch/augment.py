"""Training augmentation, test-time views, and the box offsets that move with them."""

import cv2
import numpy as np


def sample_photo(rng):
    """exposure settings drawn ONCE per X-ray and shared by all its teeth. Exposure belongs to the image,
    and drawing it per tooth would fake left-right density differences that TwinArch then learns to ignore."""
    use_cb = rng.random() < 0.8
    return dict(contrast=rng.uniform(0.8, 1.25) if use_cb else 1.0,
                bright=rng.uniform(-0.08, 0.08) if use_cb else 0.0,
                gamma=rng.uniform(0.75, 1.35) if rng.random() < 0.3 else None,
                blur=rng.uniform(0.3, 1.0) if rng.random() < 0.2 else None,
                noise=0.02 if rng.random() < 0.2 else 0.0)


def augment(a, rng, photo):
    """returns (augmented crop, 2x3 affine used or None)"""
    H, W = a.shape
    M = None
    if rng.random() < 0.9:     # small geometric jitter stays per tooth, like box noise from the tooth detector
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-7, 7), rng.uniform(0.9, 1.1))
        M[:, 2] += (rng.uniform(-0.05, 0.05) * W, rng.uniform(-0.05, 0.05) * H)
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if photo['contrast'] != 1.0 or photo['bright'] != 0.0:
        a = np.clip((a - 0.5) * photo['contrast'] + 0.5 + photo['bright'], 0, 1)
    if photo['gamma'] is not None:
        a = np.clip(a, 0, 1) ** photo['gamma']
    if photo['blur'] is not None:
        a = cv2.GaussianBlur(a, (3, 3), photo['blur'])
    if photo['noise'] > 0:     # sensor noise is independent per pixel anyway
        a = np.clip(a + rng.normal(0, photo['noise'], a.shape).astype(np.float32), 0, 1)
    return a.astype(np.float32), M


TTA_VIEWS = [None, (0.0, 1.06), (0.0, 0.94), (3.0, 1.0), (-3.0, 1.0)]   # (rotation deg, scale), inside training jitter


def tta_matrix(view, H, W):
    return None if view is None else cv2.getRotationMatrix2D((W / 2, H / 2), view[0], view[1])


def tooth_frame(w, h, upper, H, W, mx=0.15, my_crown=0.08, my_apex=0.20):
    """where the found tooth box sits inside its letterboxed crop (same geometry as core.teeth.crop_tooth)"""
    top, bot = (my_apex, my_crown) if upper else (my_crown, my_apex)
    RW, RH = w * (1 + 2 * mx), h * (1 + top + bot)
    s = min(H / RH, W / RW)
    ox, oy = (W - RW * s) / 2, (H - RH * s) / 2
    fx1, fy1 = ox + mx * w * s, oy + top * h * s
    return fx1, fy1, fx1 + w * s, fy1 + h * s


def flip_offsets(o):
    """edge offsets [dx1, dy1, dx2, dy2] under a left-right mirror of the crop (its own inverse)"""
    return np.stack([-o[..., 2], o[..., 1], -o[..., 0], o[..., 3]], -1)


def warp_offsets(o, frame, M):
    """move the annotated box with the same affine as the crop, measured against the fixed tooth frame"""
    fx1, fy1, fx2, fy2 = frame
    FW, FH = max(fx2 - fx1, 1e-3), max(fy2 - fy1, 1e-3)
    x1, y1, x2, y2 = fx1 + o[0] * FW, fy1 + o[1] * FH, fx2 + o[2] * FW, fy2 + o[3] * FH
    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float64) @ np.asarray(M, np.float64).T
    nx1, ny1 = pts[:, 0].min(), pts[:, 1].min()
    nx2, ny2 = pts[:, 0].max(), pts[:, 1].max()
    return np.array([(nx1 - fx1) / FW, (ny1 - fy1) / FH, (nx2 - fx2) / FW, (ny2 - fy2) / FH], np.float32)
