"""Weighted boxes fusion with weights, IoU and box source picked on validation X-rays."""


from ..core.fusion import wbf
from ..core.metrics import diag_eval_fast
from ..core.predictions import transplant_boxes
from .scoring import coco, score_row, val_ap

# WBF settings tried on validation. Two or three models in the order (ours, YOLO[, YOLO]) or (YOLO, YOLO).
FUSION_GRID = {2: [(w, thr) for w in ((1, 1), (2, 1), (1, 2), (1, 3)) for thr in (0.5, 0.6)],
               3: [(w, thr) for w in ((1, 1, 1), (2, 1, 1), (0.5, 1, 1), (0.25, 1, 1)) for thr in (0.5, 0.6)]}


def kinds_grid(kinds):
    """WBF settings for any mix of members, by kind: 'c' = our classifier, 'd' = a detector, 's' = a self-trained
    student, '?' = may be left out (weight 0). A classifier gets 0.25, 0.5 or 1 x a detector's weight, students 1 or
    2 x their kind's."""
    out = []
    students = any('s' in k for k in kinds)
    optional = [i for i, k in enumerate(kinds) if '?' in k]
    for wc in ((0.25, 0.5, 1.0) if any(k[0] == 'c' for k in kinds) else (1.0,)):
        for ws in ((1.0, 2.0) if students else (1.0,)):
            w = [(wc if k[0] == 'c' else 1.0) * (ws if 's' in k else 1.0) for k in kinds]
            for drop in ((False, True) if optional else (False,)):
                wd = tuple(0.0 if (drop and i in optional) else x for i, x in enumerate(w))
                out += [(wd, thr) for thr in (0.5, 0.6)]
    return out


def detector_box_grid(kinds, transplant=True):
    """As kinds_grid, plus: our classifiers may sit on the DETECTORS' boxes for their tooth
    (transplant_boxes: the detectors place the box, the classifier scores it). Then a classifier no longer blurs
    the fused box, so it may also count more (up to 2 x a detector). Entries are (weights, iou, detector boxes)."""
    has_c, has_d = any(k[0] == 'c' for k in kinds), any(k[0] == 'd' for k in kinds)
    students = any('s' in k for k in kinds)
    optional = [i for i, k in enumerate(kinds) if '?' in k]
    out = []
    for tp in ((False, True) if (transplant and has_c and has_d) else (False,)):
        for wc in (((0.25, 0.5, 1.0, 2.0) if tp else (0.25, 0.5, 1.0)) if has_c else (1.0,)):
            for ws in ((1.0, 2.0) if students else (1.0,)):
                w = [(wc if k[0] == 'c' else 1.0) * (ws if 's' in k else 1.0) for k in kinds]
                for drop in ((False, True) if optional else (False,)):
                    wd = tuple(0.0 if (drop and i in optional) else x for i, x in enumerate(w))
                    out += [(wd, thr, tp) for thr in (0.5, 0.6)]
    return out


def wbf_members(models, w, thr, part):
    """WBF of the members with a weight above 0 (a weight of 0 = that member is left out)"""
    keep = [i for i, x in enumerate(w) if x > 0]
    return wbf([models[i][part] for i in keep], weights=[w[i] for i in keep], iou_thr=thr)


DONOR_IOU = 0.55   # the detectors' boxes that classifiers borrow: their plain WBF (equal weights, this IoU)


def with_detector_boxes(run, models, kinds, parts=('val', 'test'), rows_by_key=None):
    """the same members, with every classifier member ('c...' kind) moved onto the boxes of the detector members
    of this fusion (transplant_boxes); detectors are unchanged"""
    rbk = rows_by_key if rows_by_key is not None else run.rows_by_key
    dets = [m for m, k in zip(models, kinds) if k[0] == 'd']
    out = [dict(m) for m in models]
    for part in parts:
        donors = wbf([m[part] for m in dets], iou_thr=DONOR_IOU)
        for m, k in zip(out, kinds):
            if k[0] == 'c':
                m[part] = transplant_boxes(m[part], donors, rbk)
    return out


def fusion_row(run, models, gt_val, gt_test, val_keys, test_keys, name, kinds=None, per_class=False, grid=None):
    """weighted boxes fusion of several models' predictions (each {val, test}; ours first when it takes part).
    The weights and the IoU threshold are picked on VALIDATION X-rays: one setting for all diseases, or with
    per_class=True one setting per disease (each disease's own validation AP decides).
    grid: (weights, iou[, detector boxes]) settings to try; the default never moves a classifier onto detector
    boxes, detector_box_grid may."""
    grid = grid or (kinds_grid(kinds) if kinds else FUSION_GRID[len(models)])
    grid = [g if len(g) == 3 else (g[0], g[1], False) for g in grid]
    variants = {False: models}
    if any(g[2] for g in grid):
        variants[True] = with_detector_boxes(run, models, kinds)
    vals, best, best_d = {}, None, {}
    for w, thr, tp in grid:
        fv = wbf_members(variants[tp], w, thr, 'val')
        ev = diag_eval_fast(gt_val, coco(run, fv), val_keys)
        vals[(w, thr, tp)] = fv
        if best is None or ev['AP'] > best[0]:
            best = (ev['AP'], w, thr, tp)
        for d in range(4):
            ap = ev['per_class_AP'].get(d + 1, float('nan'))
            if ap == ap and (d not in best_d or ap > best_d[d][0]):
                best_d[d] = (ap, (w, thr, tp))
    desc = lambda w, thr, tp: f"{':'.join(f'{x:g}' for x in w)} iou {thr}" + (', detector boxes' if tp else '')
    if not per_class:
        ft = wbf_members(variants[best[3]], best[1], best[2], 'test')
        s = score_row(run, gt_test, ft, test_keys, name)
        s.update(chosen='WBF ' + desc(*best[1:]), val_diag_AP=round(best[0], 2), boxes='fused')
        return s, dict(val=vals[best[1:]], test=ft, cfg=dict(w=best[1], thr=best[2], tp=best[3]))
    cfg_d = {d: best_d[d][1] if d in best_d else best[1:] for d in range(4)}
    tests = {c: wbf_members(variants[c[2]], c[0], c[1], 'test') for c in set(cfg_d.values())}
    fv = [p for d in range(4) for p in vals[cfg_d[d]] if p['d'] == d]
    ft = [p for d in range(4) for p in tests[cfg_d[d]] if p['d'] == d]
    s = score_row(run, gt_test, ft, test_keys, name)
    s.update(chosen='per disease: ' + ', '.join(desc(*cfg_d[d]).replace(' iou ', '/') for d in range(4)),
             val_diag_AP=round(val_ap(run, gt_val, fv, val_keys), 2), boxes='fused')
    return s, dict(val=fv, test=ft, cfg=dict(per_class=cfg_d))
