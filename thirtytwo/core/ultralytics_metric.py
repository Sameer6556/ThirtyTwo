"""AP the way ultralytics' validator computes it, which is what the YOLO papers report."""

import numpy as np

from .geometry import iou_matrix, xywh_to_xyxy
from .labels import DIS

# The YOLO-based DENTEX papers report the numbers printed by ultralytics' validator, which differ from COCO:
# predictions are matched to boxes in order of IoU (COCO: in order of confidence), all of them count
# (COCO: best 100 per image) and AP is the area under a linearly interpolated precision envelope.
UL_IOUV = np.linspace(0.5, 0.95, 10).astype(np.float32).astype(float)   # torch.linspace in float32, as ultralytics


def ul_match(pred_cls, true_cls, iou):
    """ultralytics BaseValidator.match_predictions (default, non-scipy). iou: labels x predictions."""
    correct = np.zeros((len(pred_cls), len(UL_IOUV)), bool)
    iou = iou * (np.asarray(true_cls)[:, None] == np.asarray(pred_cls)[None, :])
    for i, thr in enumerate(UL_IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def ul_compute_ap(recall, precision, new_formula=True):
    """ultralytics compute_ap. new_formula: version >= 8.4.37 (precision drops to 0 after the last recall).
    Old formula (YOLOv5 ... ultralytics 8.4.36, what the 2024-2026 papers used): a straight line from the last
    point to (recall 1, precision 0), which adds area whenever recall stays below 1."""
    if new_formula:
        mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    else:
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trap = getattr(np, 'trapezoid', None) or np.trapz
    return float(trap(np.interp(x, mrec, mpre), x))


def ul_ap_per_class(tp, conf, pred_cls, target_cls, new_formula=True, eps=1e-16):
    """AP per class (classes present in the labels) x 10 IoU thresholds, as ultralytics ap_per_class"""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    classes, nt = np.unique(target_cls, return_counts=True)
    ap = np.zeros((len(classes), tp.shape[1]))
    for ci, c in enumerate(classes):
        k = pred_cls == c
        if k.sum() == 0 or nt[ci] == 0:
            continue
        fpc = (1 - tp[k]).cumsum(0)
        tpc = tp[k].cumsum(0)
        recall = tpc / (nt[ci] + eps)
        precision = tpc / (tpc + fpc)
        for j in range(tp.shape[1]):
            ap[ci, j] = ul_compute_ap(recall[:, j], precision[:, j], new_formula)
    return classes, ap


def ul_eval(gt_records, preds, image_keys):
    """Diagnosis mAP50-95 / mAP50 computed the way ultralytics' validator does, on the given X-rays.
    Keys without suffix: current ultralytics (>= 8.4.37, what model.val() prints on Kaggle now);
    '_old': the AP formula of YOLOv5 ... ultralytics 8.4.36, i.e. how the peer papers' numbers were made."""
    keys = sorted(set(image_keys))
    keyset = set(keys)
    gt_by = {r['key']: [(xywh_to_xyxy(a['box']), int(a['d'])) for a in r['anns'] if 'd' in a]
             for r in gt_records if r['key'] in keyset}
    p_by = {}
    for p in preds:
        if p['image_key'] in keyset:
            p_by.setdefault(p['image_key'], []).append(p)
    tps, confs, pcls, tcls = [], [], [], []
    for k in keys:
        g = gt_by.get(k, [])
        gc = np.array([c for _, c in g], int)
        tcls.append(gc)
        P = p_by.get(k, [])
        if not P:
            continue
        pc = np.array([int(p['d']) for p in P], int)
        if len(g):
            tp = ul_match(pc, gc, iou_matrix(np.array([b for b, _ in g], float), np.array([p['box'] for p in P], float)))
        else:
            tp = np.zeros((len(P), len(UL_IOUV)), bool)
        tps.append(tp); confs.append(np.array([float(p['score']) for p in P])); pcls.append(pc)
    tc = np.concatenate(tcls) if tcls else np.zeros(0, int)
    out = {}
    if not tps or not len(tc):
        for tag in ('', '_old'):
            out.update({'mAP' + tag: 0.0, 'mAP50' + tag: 0.0, 'per_class_AP50' + tag: {}})
        return out
    tp, cf, pc = np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls)
    for tag, new in (('', True), ('_old', False)):
        classes, ap = ul_ap_per_class(tp, cf, pc, tc, new)
        out['mAP' + tag] = 100 * float(ap.mean())
        out['mAP50' + tag] = 100 * float(ap[:, 0].mean())
        out['per_class_AP50' + tag] = {DIS[c]: round(100 * float(ap[i, 0]), 1) for i, c in enumerate(classes)}
    return out
