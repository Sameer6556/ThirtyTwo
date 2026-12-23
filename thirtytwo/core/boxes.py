"""From a tooth box to a disease box: the median adapter, learned offsets and their checks."""

import numpy as np
import pandas as pd

from .geometry import iou_matrix, xywh_to_xyxy


def match_gt_to_teeth(record, teeth, min_iou=0.3):
    """(gt index, disease, gt box xyxy, tooth index) for every GT disease box whose tooth was found:
    same tooth number first (as when labelling the crops), IoU >= min_iou so wrong-tooth pairs are dropped"""
    out = []
    if not teeth:
        return out
    for gi, a in enumerate(record['anns']):
        if 'd' not in a or 'q' not in a or 'n' not in a:
            continue
        g = xywh_to_xyxy(a['box'])
        same = [j for j, t in enumerate(teeth) if t['q'] == a['q'] and t['n'] == a['n']]
        if not same:
            continue
        ious = iou_matrix([g], [teeth[j]['box'] for j in same])[0]
        k = int(np.argmax(ious))
        if ious[k] >= min_iou:
            out.append((gi, int(a['d']), g, same[k]))
    return out


def fit_box_adapter(records, teeth_by_key, keys, min_count=20):
    """Box adapter, learned on TRAINING images only. The tooth finder learned the box style of the
    enumeration set, while the disease boxes were drawn separately. For each (disease, upper/lower jaw)
    we take the median offset of every box edge from the found tooth box to the annotated disease box,
    in units of tooth width/height. Returns ({(d, upper): [dx1, dy1, dx2, dy2]}, counts)."""
    keys = set(keys)
    offs = {}
    for r in records:
        if r['key'] not in keys:
            continue
        teeth = teeth_by_key.get(r['key'], [])
        for _, d, g, j in match_gt_to_teeth(r, teeth):
            t = teeth[j]['box']
            w, h = max(t[2] - t[0], 1.0), max(t[3] - t[1], 1.0)
            offs.setdefault((d, int(teeth[j]['q']) in (1, 2)), []).append(
                [(g[0] - t[0]) / w, (g[1] - t[1]) / h, (g[2] - t[2]) / w, (g[3] - t[3]) / h])
    adapter = {k: np.median(np.array(v), 0).tolist() for k, v in offs.items() if len(v) >= min_count}
    return adapter, {k: len(v) for k, v in offs.items()}


def adapt_box(box, d, q, adapter):
    if not adapter:
        return list(box)
    m = adapter.get((int(d), int(q) in (1, 2)))
    if m is None:
        return list(box)
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return [x1 + m[0] * w, y1 + m[1] * h, x2 + m[2] * w, y2 + m[3] * h]


def box_iou_stats(records, teeth_by_key, keys, adapter=None):
    """IoU between found tooth boxes and the annotated disease boxes they match (raw or adapted)"""
    keys = set(keys)
    vals = []
    for r in records:
        if r['key'] not in keys:
            continue
        teeth = teeth_by_key.get(r['key'], [])
        for _, d, g, j in match_gt_to_teeth(r, teeth, min_iou=0.1):
            b = adapt_box(teeth[j]['box'], d, teeth[j]['q'], adapter)
            vals.append(float(iou_matrix([g], [b])[0, 0]))
    v = np.array(vals) if vals else np.zeros(1)
    return dict(pairs=len(vals), median_iou=round(float(np.median(v)), 3),
                below_050=round(float((v < 0.5).mean()), 3), below_075=round(float((v < 0.75).mean()), 3))


def oracle_boxes(records, teeth_by_key, keys):
    """ANALYSIS ONLY: for each found tooth and disease, the annotated box it matches (uses test labels)"""
    keys = set(keys)
    out = {}
    for r in records:
        if r['key'] not in keys:
            continue
        teeth = teeth_by_key.get(r['key'], [])
        for _, d, g, j in match_gt_to_teeth(r, teeth, min_iou=0.1):
            out[(r['key'], int(teeth[j]['fdi']), d)] = list(g)
    return out


def _rows_as_teeth(rows):
    return [dict(q=int(r['q']), n=int(r['n']), box=[r['x1'], r['y1'], r['x2'], r['y2']], crop_id=int(r['crop_id']))
            for r in rows]


def box_targets(records, man, min_iou=0.3):
    """Training targets for the learned box head: for every found tooth and every disease it has, the offset of
    each edge of the annotated disease box from the tooth box, in tooth widths/heights (original image frame)."""
    rows_by_key = {}
    for r in man[man.gt_only == 0].to_dict('records'):
        rows_by_key.setdefault(r['image_key'], []).append(r)
    out = {}
    for rec in records:
        teeth = _rows_as_teeth(rows_by_key.get(rec['key'], []))
        for _, d, g, j in match_gt_to_teeth(rec, teeth, min_iou):
            t = teeth[j]['box']
            w, h = max(t[2] - t[0], 1.0), max(t[3] - t[1], 1.0)
            row = out.setdefault(teeth[j]['crop_id'], {'crop_id': teeth[j]['crop_id']})
            iou = float(iou_matrix([g], [t])[0, 0])
            if row.get(f'iou{d}', -1) >= iou:   # two boxes of one disease on one tooth: keep the better match
                continue
            row.update({f'iou{d}': iou, f'm{d}': 1.0, f't{d}_x1': (g[0] - t[0]) / w, f't{d}_y1': (g[1] - t[1]) / h,
                        f't{d}_x2': (g[2] - t[2]) / w, f't{d}_y2': (g[3] - t[3]) / h})
    cols = ['crop_id'] + [f'm{d}' for d in range(4)] + [f't{d}_{k}' for d in range(4) for k in ('x1', 'y1', 'x2', 'y2')]
    df = pd.DataFrame(list(out.values()))
    for c in cols:
        if c not in df:
            df[c] = 0.0
    return df[cols].fillna(0.0)


def refined_box(r, off):
    w, h = r['x2'] - r['x1'], r['y2'] - r['y1']
    return [r['x1'] + off[0] * w, r['y1'] + off[1] * h, r['x2'] + off[2] * w, r['y2'] + off[3] * h]


def refined_iou_stats(records, rows_by_key, keys, refine):
    """IoU between the learned per-disease boxes and the annotated disease boxes they match"""
    keys = set(keys)
    vals = []
    for rec in records:
        if rec['key'] not in keys:
            continue
        rows = rows_by_key.get(rec['key'], [])
        teeth = _rows_as_teeth(rows)
        for _, d, g, j in match_gt_to_teeth(rec, teeth, min_iou=0.1):
            off = refine.get(teeth[j]['crop_id'])
            b = refined_box(rows[j], off[d]) if off is not None else teeth[j]['box']
            vals.append(float(iou_matrix([g], [b])[0, 0]))
    v = np.array(vals) if vals else np.zeros(1)
    return dict(pairs=len(vals), median_iou=round(float(np.median(v)), 3),
                below_050=round(float((v < 0.5).mean()), 3), below_075=round(float((v < 0.75).mean()), 3))
