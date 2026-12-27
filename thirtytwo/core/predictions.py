"""Model outputs as one common list of findings, and classifier findings moved onto detector boxes."""

import numpy as np

from .boxes import adapt_box, refined_box
from .geometry import iou_matrix
from .teeth import assign_by_containment, assign_tooth


def preds_from_teeth(tooth_rows, probs_by_crop, conf_pow=0.5, adapter=None, oracle=None, refine=None):
    """Every detected tooth becomes 4 candidate boxes (one per disease). refine = learned per-disease box offsets
    from the classifier; adapter = median offsets; oracle (analysis only) swaps in the matched annotated box."""
    out = []
    for r in tooth_rows:
        if r['gt_only']:
            continue
        p = probs_by_crop.get(r['crop_id'])
        if p is None:
            continue
        w = max(r['det_conf'], 1e-6) ** conf_pow
        base = [r['x1'], r['y1'], r['x2'], r['y2']]
        off = refine.get(r['crop_id']) if refine is not None else None
        for d in range(4):
            box = refined_box(r, off[d]) if off is not None else adapt_box(base, d, r['q'], adapter)
            if oracle is not None:
                box = oracle.get((r['image_key'], int(r['fdi']), d), box)
            out.append(dict(image_key=r['image_key'], box=box, q=r['q'], n=r['n'], d=d,
                            score=float(p[d]) * w, src='tooth', cid=int(r['crop_id'])))
    return out


def _iou_pairs(A, B):
    """IoU of A[i] with B[i] (two aligned (n, 4) arrays of x1, y1, x2, y2)"""
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    iw = np.clip(np.minimum(A[:, 2], B[:, 2]) - np.maximum(A[:, 0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, 3], B[:, 3]) - np.maximum(A[:, 1], B[:, 1]), 0, None)
    inter = iw * ih
    ua = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def transplant_boxes(cls_preds, donors, rows_by_key, min_cont=0.5, min_iou=0.5):
    """Our tooth-level predictions moved onto the detectors' box for the same tooth: the detectors place the box,
    our classifier scores it (detector boxes + classifier scores, as in DCR, Cheng et al. 2018). The DENTEX disease
    boxes are boxes around the diseased tooth, so a detector box on a tooth is a good box for any disease of it.
    For a prediction (tooth t, disease d) the donor is the highest-scoring detector box of disease d lying mostly inside
    t (containment >= min_cont), else the highest-scoring detector box of any disease on t. It is used only if it
    overlaps our own box with IoU >= min_iou; otherwise our own box stays. Scores never change.
    cls_preds: from preds_from_teeth (they carry the crop id 'cid'); donors: fused detector boxes."""
    best = {}   # (crop id, disease or -1 for any) -> (score, box)
    by_img = {}
    for p in donors:
        by_img.setdefault(p['image_key'], []).append(p)
    for key, ps in by_img.items():
        rows = [r for r in rows_by_key.get(key, []) if not r.get('gt_only', 0)]
        if not rows or not ps:
            continue
        idx = assign_by_containment([p['box'] for p in ps], [[r['x1'], r['y1'], r['x2'], r['y2']] for r in rows],
                                    min_cont)
        for p, j in zip(ps, idx):
            if j < 0:
                continue
            cid, s = int(rows[j]['crop_id']), float(p['score'])
            for k in (int(p['d']), -1):
                cur = best.get((cid, k))
                if cur is None or s > cur[0]:
                    best[(cid, k)] = (s, p['box'])
    cand = []
    for p in cls_preds:
        c = p.get('cid')
        b = None if c is None else (best.get((int(c), int(p['d']))) or best.get((int(c), -1)))
        cand.append(None if b is None else b[1])
    hit = [i for i, b in enumerate(cand) if b is not None]
    ok = np.zeros(len(cls_preds), bool)
    if hit:
        iou = _iou_pairs([cand[i] for i in hit], [cls_preds[i]['box'] for i in hit])
        ok[np.asarray(hit)[iou >= min_iou]] = True
    out = []
    for i, p in enumerate(cls_preds):
        if ok[i]:
            q = dict(p)
            q['box'] = [float(v) for v in cand[i]]
            q['src'] = 'tooth, detector box'
            out.append(q)
        else:
            out.append(p)
    return out


def preds_from_disdet(dis_by_key, teeth_by_key, probs_by_key_fdi=None, mix=0.0, min_iou=0.3):
    """Plain detector boxes, FDI taken from the matched tooth. If probs are given the score is
    det_conf^(1-mix) * p_class^mix (symmetry-aware rescoring)."""
    out = []
    for key, boxes in dis_by_key.items():
        teeth = teeth_by_key.get(key, [])
        for b in boxes:
            t, _ = assign_tooth(b['box'], teeth, min_iou)
            q, n = (t['q'], t['n']) if t else (1, 1)
            s = b['conf']
            if probs_by_key_fdi is not None and mix > 0 and t is not None:
                p = probs_by_key_fdi.get((key, t['fdi']))
                if p is not None:
                    s = (max(b['conf'], 1e-6) ** (1 - mix)) * (max(float(p[b['cls']]), 1e-6) ** mix)
            out.append(dict(image_key=key, box=list(b['box']), q=q, n=n, d=int(b['cls']), score=float(s),
                            src='det'))
    return out


def nms_merge(preds, iou_thr=0.6):
    """Class-wise NMS per image on a list of predictions."""
    out = []
    groups = {}
    for p in preds:
        groups.setdefault((p['image_key'], p['d']), []).append(p)
    for _, ps in groups.items():
        ps = sorted(ps, key=lambda z: -z['score'])
        boxes = np.array([p['box'] for p in ps])
        keep = []
        alive = np.ones(len(ps), bool)
        for i in range(len(ps)):
            if not alive[i]:
                continue
            keep.append(ps[i])
            if i + 1 < len(ps):
                ious = iou_matrix(boxes[i:i + 1], boxes[i + 1:])[0]
                alive[i + 1:] &= ious < iou_thr
        out.extend(keep)
    return out


def top_k_per_image(preds, k=100):
    by = {}
    for p in preds:
        by.setdefault(p['image_key'], []).append(p)
    out = []
    for v in by.values():
        out.extend(sorted(v, key=lambda z: -z['score'])[:k])
    return out


def tooth_scores(preds, rows_by_key, min_cont=0.3):
    """{crop_id: [4 scores]}: per tooth and disease, the best score of the predicted boxes that belong to that tooth
    (assign_by_containment; a box with less than min_cont of its area inside any tooth box is ignored, e.g. an impacted
    tooth the tooth detector missed). preds: dict(image_key, box, d, score) as made by preds_from_disdet."""
    out = {}
    by = {}
    for p in preds:
        by.setdefault(p['image_key'], []).append(p)
    for key, rows in rows_by_key.items():
        rows = [r for r in rows if not r.get('gt_only', 0)]
        for r in rows:
            out[int(r['crop_id'])] = np.zeros(4)
        ps = by.get(key, [])
        if not ps or not rows:
            continue
        idx = assign_by_containment([p['box'] for p in ps], [[r['x1'], r['y1'], r['x2'], r['y2']] for r in rows],
                                    min_cont)
        for p, j in zip(ps, idx):
            if j < 0:
                continue
            v = out[int(rows[j]['crop_id'])]
            v[p['d']] = max(v[p['d']], float(p['score']))
    return out
