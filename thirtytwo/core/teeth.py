"""Detected teeth: one box per FDI number, matching boxes to teeth, and tooth crops with their twins."""

import math
from pathlib import Path

import numpy as np

from .geometry import iou_matrix, xywh_to_xyxy
from .images import read_gray
from .labels import LABEL_COLS, cls_to_fdi, twin_of


def teeth_from_yolo(xyxy, cls, conf):
    """Keep the most confident box per FDI number. xyxy in original pixels."""
    best = {}
    for b, c, s in zip(np.asarray(xyxy), np.asarray(cls).astype(int), np.asarray(conf)):
        if c not in best or s > best[c][1]:
            best[c] = (b, float(s))
    out = []
    for c, (b, s) in best.items():
        q, n = cls_to_fdi(c)
        out.append(dict(q=q, n=n, fdi=10 * q + n, box=[float(v) for v in b], conf=s))
    return out


def assign_tooth(box, teeth, min_iou=0.3):
    """Best matching tooth for a box (IoU, else nearest centre)."""
    if not teeth:
        return None, 0.0
    ious = iou_matrix([box], [t['box'] for t in teeth])[0]
    j = int(np.argmax(ious))
    if ious[j] >= min_iou:
        return teeth[j], float(ious[j])
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    d = [((t['box'][0] + t['box'][2]) / 2 - cx) ** 2 + ((t['box'][1] + t['box'][3]) / 2 - cy) ** 2 for t in teeth]
    j = int(np.argmin(d))
    return teeth[j], float(ious[j])


def assign_by_containment(boxes, tooth_boxes, min_cont=None):
    """index of the tooth each box belongs to: the tooth box holding the largest part of it. A box outside every
    tooth box goes to the tooth with the nearest centre, or, with min_cont, every box with less than that fraction
    inside its best tooth box gets -1 (also -1 when there are no teeth)"""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    T = np.asarray(tooth_boxes, float).reshape(-1, 4)
    if len(T) == 0:
        return np.full(len(boxes), -1)
    if len(boxes) == 0:
        return np.zeros(0, int)
    x1 = np.maximum(boxes[:, None, 0], T[None, :, 0]); y1 = np.maximum(boxes[:, None, 1], T[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], T[None, :, 2]); y2 = np.minimum(boxes[:, None, 3], T[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    cont = inter / area[:, None]
    j = cont.argmax(1)
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    tc = (T[:, :2] + T[:, 2:]) / 2
    near = ((c[:, None, :] - tc[None]) ** 2).sum(-1).argmin(1)
    if min_cont is not None:
        return np.where(cont.max(1) >= min_cont, j, -1)
    return np.where(cont.max(1) > 0, j, near)


def tooth_ious(gt_teeth, pred_teeth):
    """per annotated tooth (dicts with q, n and an xyxy box): IoU with the predicted tooth of the same FDI number,
    0 when the prediction has no such tooth"""
    pred = {(int(t['q']), int(t['n'])): t['box'] for t in pred_teeth}
    out = []
    for t in gt_teeth:
        b = pred.get((int(t['q']), int(t['n'])))
        out.append(float(iou_matrix([t['box']], [b])[0, 0]) if b is not None else 0.0)
    return out


def crop_tooth(img, box, q, H, W, mx=0.15, my_crown=0.08, my_apex=0.20):
    """Letterboxed crop with extra margin on the root-apex side (up for upper jaw, down for lower)."""
    import cv2
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 2), max(y2 - y1, 2)
    upper = int(q) in (1, 2)
    top = my_apex if upper else my_crown
    bot = my_crown if upper else my_apex
    X1 = int(max(0, math.floor(x1 - mx * w)))
    X2 = int(min(img.shape[1], math.ceil(x2 + mx * w)))
    Y1 = int(max(0, math.floor(y1 - top * h)))
    Y2 = int(min(img.shape[0], math.ceil(y2 + bot * h)))
    c = img[Y1:Y2, X1:X2]
    if c.size == 0:
        return np.zeros((H, W), np.uint8)
    ch, cw = c.shape[:2]
    s = min(H / ch, W / cw)
    nh, nw = max(1, int(round(ch * s))), max(1, int(round(cw * s)))
    c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((H, W), np.uint8)
    oy, ox = (H - nh) // 2, (W - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = c
    return out


def build_crops(records, teeth_by_key, out_dir, split, H, W, add_gt_only, start_id=0, min_iou=0.3):
    """One crop per detected tooth (plus GT-only teeth if add_gt_only). Returns (rows, next_id).
    Each row carries multi-hot disease labels from overlapping GT boxes and the crop id of its
    contralateral twin (same tooth number, mirrored quadrant) or -1."""
    import cv2
    out_dir = Path(out_dir) / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, cid = [], start_id
    for r in records:
        teeth = [dict(t) for t in teeth_by_key.get(r['key'], [])]
        for t in teeth:
            t['labels'] = [0, 0, 0, 0]
            t['gt_only'] = 0
        gts = [a for a in r['anns'] if 'd' in a]
        extra = []
        if gts:
            gboxes = [xywh_to_xyxy(a['box']) for a in gts]
            ious = iou_matrix(gboxes, [t['box'] for t in teeth]) if teeth else np.zeros((len(gts), 0))
            for gi, a in enumerate(gts):
                j = -1
                if teeth:
                    same = [k for k, t in enumerate(teeth)
                            if 'q' in a and 'n' in a and t['q'] == a['q'] and t['n'] == a['n']]
                    if same and ious[gi, same].max() >= 0.1:
                        j = same[int(np.argmax(ious[gi, same]))]
                    elif ious[gi].max() >= min_iou:
                        j = int(np.argmax(ious[gi]))
                if j >= 0:
                    teeth[j]['labels'][a['d']] = 1
                elif add_gt_only and 'q' in a and 'n' in a:
                    lab = [0, 0, 0, 0]
                    lab[a['d']] = 1
                    # merge with an existing GT-only tooth that covers the same tooth
                    merged = False
                    for e in extra:
                        if e['q'] == a['q'] and e['n'] == a['n'] and \
                                iou_matrix([e['box']], [gboxes[gi]])[0, 0] > 0.5:
                            e['labels'][a['d']] = 1
                            merged = True
                    if not merged:
                        extra.append(dict(q=a['q'], n=a['n'], fdi=10 * a['q'] + a['n'], box=gboxes[gi],
                                          conf=1.0, labels=lab, gt_only=1))
        allt = teeth + extra
        if not allt:
            continue
        img = read_gray(r['path'])
        safe = r['key'].replace('/', '__')
        ids_by_fdi = {}
        for t in allt:
            t['crop_id'] = cid
            cid += 1
            crop = crop_tooth(img, t['box'], t['q'], H, W)
            p = out_dir / f'{safe}_{t["fdi"]}_{t["crop_id"]}.png'
            cv2.imwrite(str(p), crop)
            t['crop_path'] = str(p)
            if not t['gt_only']:
                ids_by_fdi[t['fdi']] = t['crop_id']
        for t in allt:
            tq, tn = twin_of(t['q'], t['n'])
            twin = ids_by_fdi.get(10 * tq + tn, -1)
            x1, y1, x2, y2 = t['box']
            rows.append(dict(crop_id=t['crop_id'], image_key=r['key'], split=split, q=t['q'], n=t['n'],
                             fdi=t['fdi'], x1=x1, y1=y1, x2=x2, y2=y2, det_conf=t['conf'],
                             gt_only=t['gt_only'], **{c: t['labels'][i] for i, c in enumerate(LABEL_COLS)},
                             crop_path=t['crop_path'], twin_crop_id=twin))
    return rows, cid


def build_crops_chunk(task):
    """build_crops for one chunk of X-rays (a picklable task for pmap); returns the rows"""
    return build_crops(*task)[0]
