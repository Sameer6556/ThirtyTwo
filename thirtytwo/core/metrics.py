"""DENTEX / COCO average precision, and the best-F1 score threshold."""

import numpy as np

from .geometry import iou_matrix, xywh_to_xyxy
from .labels import DIS


def coco_eval(gt_items, pred_items, cat_ids, image_keys, verbose=False):
    """gt_items: dict(image_key, box xyxy, cat). pred_items: dict(image_key, box xyxy, cat, score).
    Returns AP, AP50, AP75, AR (COCO AR@100, averaged over IoU 0.5:0.95), per-class AP and
    best F1 per class at IoU 0.5."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    kid = {k: i + 1 for i, k in enumerate(sorted(set(image_keys)))}
    anns = []
    for i, g in enumerate(gt_items):
        x1, y1, x2, y2 = g['box']
        anns.append(dict(id=i + 1, image_id=kid[g['image_key']], category_id=int(g['cat']),
                         bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
    ds = dict(images=[dict(id=v) for v in kid.values()], annotations=anns,
              categories=[dict(id=int(c)) for c in cat_ids])
    res = []
    for p in pred_items:
        if p['image_key'] not in kid:
            continue
        x1, y1, x2, y2 = p['box']
        res.append(dict(image_id=kid[p['image_key']], category_id=int(p['cat']),
                        bbox=[x1, y1, x2 - x1, y2 - y1], score=float(p['score'])))
    out = dict(AP=0.0, AP50=0.0, AP75=0.0, AR=0.0, per_class_AP={}, best_F1_50={})
    if not res or not anns:
        return out
    ctx = contextlib.redirect_stdout(io.StringIO()) if not verbose else contextlib.nullcontext()
    with ctx:
        gt = COCO()
        gt.dataset = ds
        gt.createIndex()
        dt = gt.loadRes(res)
        E = COCOeval(gt, dt, 'bbox')
        E.params.maxDets = [1, 10, 100]
        E.evaluate()
        E.accumulate()
        E.summarize()
    st = E.stats
    out.update(AP=100 * max(st[0], 0), AP50=100 * max(st[1], 0), AP75=100 * max(st[2], 0),
               AR=max(st[8], 0))
    prec = E.eval['precision']            # [T, R, K, A, M]
    rec_thr = np.asarray(E.params.recThrs)
    for k, c in enumerate(E.params.catIds):
        p_all = prec[:, :, k, 0, -1]
        v = p_all[p_all > -1]
        out['per_class_AP'][int(c)] = 100 * float(v.mean()) if v.size else float('nan')
        p50 = prec[0, :, k, 0, -1]
        ok = p50 > -1
        if ok.any():
            pp, rr = p50[ok], rec_thr[ok]
            f1 = np.where(pp + rr > 0, 2 * pp * rr / np.maximum(pp + rr, 1e-9), 0)
            out['best_F1_50'][int(c)] = float(f1.max())
    return out


def dentex_eval(gt_records, preds, image_keys=None):
    """DENTEX-style: the same predicted boxes are scored three times, once with quadrant labels,
    once with enumeration labels and once with diagnosis labels (COCO AP, AP50, AP75, AR)."""
    keys = image_keys or [r['key'] for r in gt_records]
    keyset = set(keys)
    gts = []
    for r in gt_records:
        if r['key'] not in keyset:
            continue
        for a in r['anns']:
            if 'd' in a:
                gts.append(dict(image_key=r['key'], box=xywh_to_xyxy(a['box']),
                                q=a.get('q', 1), n=a.get('n', 1), d=a['d']))
    res = {}
    for task, field, cats in (('quadrant', 'q', [1, 2, 3, 4]), ('enumeration', 'n', list(range(1, 9))),
                              ('diagnosis', 'd', [1, 2, 3, 4])):
        off = 1 if field == 'd' else 0
        g = [dict(image_key=x['image_key'], box=x['box'], cat=x[field] + off) for x in gts]
        p = [dict(image_key=x['image_key'], box=x['box'], cat=x[field] + off, score=x['score']) for x in preds]
        res[task] = coco_eval(g, p, cats, keys)
    return res


def fast_ap(gt_items, pred_items, cat_ids, image_keys):
    """COCO AP and AP50 only (all areas, 100 detections): same numbers as coco_eval, ~4x faster (for bootstraps)"""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    kid = {k: i + 1 for i, k in enumerate(sorted(set(image_keys)))}
    anns = [dict(id=i + 1, image_id=kid[g['image_key']], category_id=int(g['cat']),
                 bbox=[g['box'][0], g['box'][1], g['box'][2] - g['box'][0], g['box'][3] - g['box'][1]],
                 area=(g['box'][2] - g['box'][0]) * (g['box'][3] - g['box'][1]), iscrowd=0) for i, g in enumerate(gt_items)]
    res = [dict(image_id=kid[x['image_key']], category_id=int(x['cat']), score=float(x['score']),
                bbox=[x['box'][0], x['box'][1], x['box'][2] - x['box'][0], x['box'][3] - x['box'][1]])
           for x in pred_items if x['image_key'] in kid]
    if not res or not anns:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(images=[dict(id=v) for v in kid.values()], annotations=anns,
                          categories=[dict(id=int(c)) for c in cat_ids])
        gt.createIndex()
        E = COCOeval(gt, gt.loadRes(res), 'bbox')
        E.params.areaRng, E.params.areaRngLbl, E.params.maxDets = [[0, 1e10]], ['all'], [100]
        E.evaluate()
        E.accumulate()
    p = E.eval['precision'][:, :, :, 0, 0]
    ap = p[p > -1].mean() if (p > -1).any() else 0.0
    p50 = p[0]
    ap50 = p50[p50 > -1].mean() if (p50 > -1).any() else 0.0
    return 100 * float(ap), 100 * float(ap50)


def diag_eval_fast(gt_records, preds, image_keys):
    """diagnosis AP (0.5:0.95), AP50 and AP per disease {1..4: AP}: the same numbers as
    dentex_eval(...)['diagnosis'] (pycocotools, area 'all', best 100 per X-ray and disease), about 4x faster"""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    keys = set(image_keys)
    kid = {k: i + 1 for i, k in enumerate(sorted(keys))}
    anns = []
    for r in gt_records:
        if r['key'] not in keys:
            continue
        for a in r['anns']:
            if 'd' in a:
                x, y, w, h = a['box']
                anns.append(dict(id=len(anns) + 1, image_id=kid[r['key']], category_id=int(a['d']) + 1,
                                 bbox=[x, y, w, h], area=w * h, iscrowd=0))
    res = [dict(image_id=kid[p['image_key']], category_id=int(p['d']) + 1, score=float(p['score']),
                bbox=[p['box'][0], p['box'][1], p['box'][2] - p['box'][0], p['box'][3] - p['box'][1]])
           for p in preds if p['image_key'] in kid]
    out = dict(AP=0.0, AP50=0.0, per_class_AP={})
    if not res or not anns:
        return out
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(images=[dict(id=v) for v in kid.values()], annotations=anns,
                          categories=[dict(id=c) for c in (1, 2, 3, 4)])
        gt.createIndex()
        E = COCOeval(gt, gt.loadRes(res), 'bbox')
        E.params.areaRng, E.params.areaRngLbl, E.params.maxDets = [[0, 1e10]], ['all'], [100]
        E.evaluate()
        E.accumulate()
    p = E.eval['precision'][:, :, :, 0, 0]
    v = p[p > -1]
    out['AP'] = 100 * float(v.mean()) if v.size else 0.0
    p50 = p[0][p[0] > -1]
    out['AP50'] = 100 * float(p50.mean()) if p50.size else 0.0
    for k, c in enumerate(E.params.catIds):
        pk = p[:, :, k]
        pk = pk[pk > -1]
        out['per_class_AP'][int(c)] = 100 * float(pk.mean()) if pk.size else float('nan')
    return out


def summarize(res, name=''):
    d = res['diagnosis']
    pc = {DIS[c - 1]: round(v, 1) for c, v in d['per_class_AP'].items()}
    f1 = {DIS[c - 1]: round(v, 3) for c, v in d['best_F1_50'].items()}
    return dict(model=name,
                diag_AP=round(d['AP'], 2), diag_AP50=round(d['AP50'], 2), diag_AP75=round(d['AP75'], 2),
                diag_AR=round(d['AR'], 4),
                enum_AP=round(res['enumeration']['AP'], 2), enum_AP50=round(res['enumeration']['AP50'], 2),
                quad_AP=round(res['quadrant']['AP'], 2), quad_AP50=round(res['quadrant']['AP50'], 2),
                per_class_AP=pc, best_F1_iou50=f1)


def f1_threshold(gt_records, preds, keys, d=None, iou=0.5):
    """score threshold with the best F1 at IoU >= iou (each annotated box matched once, highest scores first, per
    X-ray and disease). d = one disease, None = all four pooled. Returns dict(thr, f1, p, r, n_gt)."""
    keys = set(keys)
    gts = {}
    for r in gt_records:
        if r['key'] not in keys:
            continue
        for a in r['anns']:
            if 'd' in a and (d is None or a['d'] == d):
                gts.setdefault((r['key'], a['d']), []).append(xywh_to_xyxy(a['box']))
    n_gt = sum(len(v) for v in gts.values())
    cand = sorted([p for p in preds if p['image_key'] in keys and (d is None or p['d'] == d)], key=lambda z: -z['score'])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(cand))
    for i, p in enumerate(cand):
        g = gts.get((p['image_key'], p['d']))
        if not g:
            continue
        ious = iou_matrix([p['box']], g)[0]
        ious[used[(p['image_key'], p['d'])]] = -1
        j = int(np.argmax(ious))
        if ious[j] >= iou:
            used[(p['image_key'], p['d'])][j] = True
            tp[i] = 1
    if not len(cand) or n_gt == 0:
        return dict(thr=1.0, f1=0.0, p=0.0, r=0.0, n_gt=n_gt)
    ctp = np.cumsum(tp)
    prec, rec = ctp / np.arange(1, len(cand) + 1), ctp / n_gt
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
    k = int(np.argmax(f1))
    return dict(thr=float(cand[k]['score']), f1=float(f1[k]), p=float(prec[k]), r=float(rec[k]), n_gt=n_gt)
