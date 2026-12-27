"""Teachers: a fused system labels the pool, with score thresholds picked on validation X-rays."""

import pickle

import numpy as np
import pandas as pd

from ..core.fusion import wbf
from ..core.labels import DIS, LABEL_COLS
from ..core.metrics import f1_threshold
from ..core.predictions import preds_from_disdet, preds_from_teeth, tooth_scores
from .classifiers import BOX_COLS, cls_done, cls_predict, load_boxes, load_probs, pool_cls_dir
from .crops import write_keys
from .detectors import disease_boxes
from .fusion_search import detector_box_grid, kinds_grid, wbf_members, with_detector_boxes
from .names import ST2_TAG, ST3_TAG
from .pool import ensure_pool, pool_keys, pool_manifest, pool_teeth
from .scoring import val_ap
from .session import show


def det_preds(boxes, keys, teeth):
    """plain-detector boxes as predictions (FDI from the matched tooth) for X-rays outside ROWS (the pool)"""
    return preds_from_disdet({k: boxes.get(k, []) for k in keys}, teeth)


def cls_preds_on(run, rows, out, name, cfg, adapter):
    """our predictions on other X-rays made exactly like the ones picked on validation (same box source, conf_pow)"""
    pre = BOX_COLS.get(cfg['boxes'])
    return preds_from_teeth(rows, load_probs(run, out, name), conf_pow=cfg['conf_pow'],
                              adapter=adapter if cfg['boxes'] == 'median adapter' else None,
                              refine=load_boxes(out, name, pre) if pre else None)


def pool_boxes(run, weights, cache, tta, imgsz=None):
    """a YOLO's boxes on the pool (validator settings, score >= ST_MIN_CONF)"""
    if not (run.work / f'{cache}_validator.pkl').exists():
        ensure_pool(run)
    b, _ = disease_boxes(run, weights, {'pool': pool_keys(run)}, cache, augment=tta, meta=run.pool_meta, root=run.pool_root,
                         conf=run.cfg.st_min_conf, imgsz=imgsz)
    return b


def pseudo_report(run, thr, boxes, soft, gt, tr):
    """the pseudo labels next to the annotated ones: boxes per X-ray and tooth rates per disease"""
    n_pool = len(pool_keys(run))
    trs = set(tr)
    lab = [a_['d'] for r in gt if r['key'] in trs for a_ in r['anns'] if 'd' in a_]
    cnt_lab = np.bincount(lab, minlength=4) / max(1, len(tr))
    cnt_pool = np.bincount([b[0] for v in boxes.values() for b in v], minlength=4) / max(1, n_pool)
    S = np.array(list(soft.values())) if soft else np.zeros((0, 4))
    lab_rate = run.man[run.man.image_key.isin(trs) & (run.man.gt_only == 0)][LABEL_COLS].values.mean(0)
    return pd.DataFrame(dict(
        threshold=[round(thr[d]['thr'], 3) for d in range(4)],
        threshold_from=['all diseases pooled' if thr[d].get('fallback') else 'this disease' for d in range(4)],
        val_boxes=[thr[d].get('n_gt_disease', thr[d]['n_gt']) for d in range(4)],
        val_F1=[round(thr[d]['f1'], 3) for d in range(4)], val_precision=[round(thr[d]['p'], 3) for d in range(4)],
        val_recall=[round(thr[d]['r'], 3) for d in range(4)],
        pseudo_boxes_per_xray=np.round(cnt_pool, 2), annotated_per_train_xray=np.round(cnt_lab, 2),
        mean_soft_label=np.round(S.mean(0), 3) if len(S) else np.nan,
        annotated_tooth_rate=np.round(lab_rate, 3)), index=DIS)


def disease_thresholds(run, gt, preds, keys):
    """{disease: the score with the best F1 on these X-rays}; a rare disease uses the threshold of all four together"""
    pooled = f1_threshold(gt, preds, keys)
    thr = {}
    for d in range(4):
        t = f1_threshold(gt, preds, keys, d)
        thr[d] = t if t['n_gt'] >= run.cfg.st_min_gt else dict(pooled, fallback=True, n_gt_disease=t['n_gt'])
    return thr


def pseudo_labels(run, tag, C_T, Y_T, cls_out, yolos, gt, tr, va, adapter, tta):
    """the teacher's labels for the pool, cached in work/pseudo_<tag>_<ST_TAG>.pkl:
       boxes = {pool key: [(d, x1, y1, x2, y2, score)]} above the per-disease thresholds (for the student YOLO)
       soft  = {pool crop id: 4 scores} (for the student classifier)
    C_T / Y_T: the teacher's classifier / YOLOs on validation ({val, test, cfg}); yolos: [(weights, cache, imgsz)].
    The teacher's make-up (number of models, TTA) is part of every file name made from its labels."""
    sig = f't{1 + len(Y_T)}' + ('tta' if tta else '')
    P = run.work / f'pseudo_{tag}_{run.cfg.st_tag}_{sig}.pkl'
    if P.exists():
        return pickle.loads(P.read_bytes())
    mc = run.cfg.st_min_conf
    keep = lambda L: [p for p in L if p['score'] >= mc]
    # 1) the teacher on this split's validation X-rays: fusion settings, then the score threshold per disease
    parts_val = [keep(C_T['val'])] + [keep(y['val']) for y in Y_T]
    best = None
    for w, thr in kinds_grid(['c'] + ['d'] * len(Y_T)):
        fv = wbf(parts_val, weights=w, iou_thr=thr)
        ap = val_ap(run, gt, fv, va)
        if best is None or ap > best[0]:
            best = (ap, w, thr, fv)
    ap_t, w_t, iou_t, fv = best
    thr = disease_thresholds(run, gt, fv, va)
    # 2) the teacher on the pool
    V = run.cfg.cls_tta if tta else 1
    kp = {'pool': write_keys(run, 'pool', pool_keys(run))}
    cdir = pool_cls_dir(run, cls_out, V)
    man = pool_manifest(run, make_crops=not cls_done(cdir, kp))     # crops only if the classifier must still score them
    rows = man.to_dict('records')
    rows_by_key = {}
    for r in rows:
        rows_by_key.setdefault(r['image_key'], []).append(r)
    cdir = cls_predict(run, cls_out, 'single', kp, cdir, V, manifest=run.pool_crops / 'manifest.csv')
    c_pool = keep(cls_preds_on(run, rows, cdir, 'pool', C_T['cfg'], adapter))
    teeth = pool_teeth(run)
    y_pool = [det_preds(pool_boxes(run, wy, f'{cache}_pool{"_tta" if tta else ""}', tta, sz), pool_keys(run), teeth)
              for wy, cache, sz in yolos]
    fused = wbf([c_pool] + y_pool, weights=w_t, iou_thr=iou_t)
    boxes = {}
    for p in fused:
        if p['score'] >= thr[p['d']]['thr']:
            boxes.setdefault(p['image_key'], []).append((p['d'], *p['box'], p['score']))
    # 3) soft labels per tooth: the teacher classifier's probability and the YOLOs' best box on that tooth
    p_cls = load_probs(run, cdir, 'pool')
    ys = [tooth_scores(yp, rows_by_key) for yp in y_pool]
    a = run.cfg.st_soft_cls
    soft = {c: a * p + (1 - a) * np.mean([y.get(c, np.zeros(4)) for y in ys], 0) for c, p in p_cls.items()}
    rep = pseudo_report(run, thr, boxes, soft, gt, tr)
    print(f'\nTeacher for {tag}: our classifier + {len(Y_T)} YOLOs{" with TTA" if tta else ""}, fused WBF '
          f'{":".join(f"{x:g}" for x in w_t)} iou {iou_t} (validation AP {ap_t:.2f}). '
          f'Pseudo labels on {len(pool_keys(run))} X-rays without diagnosis labels:')
    show(rep)
    out = dict(boxes=boxes, soft=soft, thr=thr, fusion=dict(w=w_t, thr=iou_t, val_AP=ap_t), tta=tta, report=rep,
               sig=sig)
    P.write_bytes(pickle.dumps(out))
    return out


def pseudo_labels_r2(run, tag, names, kinds, src, picked, gt, tr, va, adapter, tta, rnd=2):
    """round 2 (or 3): the teacher is the previous round's fusion of our classifiers and the YOLOs (detector boxes
    allowed), re-picked on validation with the pool's score floor (ST_MIN_CONF), then run on the pool. Thresholds
    and soft labels are made as in round 1. Cached in work/pseudo_<tag>_<file tag>_<sig>.pkl.
    src: {member: dict(kind='cls', out=classifier folder) or dict(kind='det', w=weights, cache=name, imgsz=size)}"""
    sig = f'r{rnd}t{len(names)}' + ('tta' if tta else '')
    P = run.work / f'pseudo_{tag}_{ST2_TAG if rnd == 2 else ST3_TAG}_{sig}.pkl'
    if P.exists():
        return pickle.loads(P.read_bytes())
    mc = run.cfg.st_min_conf
    keep = lambda L: [p for p in L if p['score'] >= mc]
    members = [dict(val=keep(picked[n]['val'])) for n in names]
    grid = detector_box_grid(kinds)
    variants = {False: members}
    if any(g[2] for g in grid):
        variants[True] = with_detector_boxes(run, members, kinds, parts=('val',))
    best = None
    for w, thr_, tp in grid:
        fv = wbf_members(variants[tp], w, thr_, 'val')
        ap = val_ap(run, gt, fv, va)
        if best is None or ap > best[0]:
            best = (ap, w, thr_, tp, fv)
    ap_t, w_t, iou_t, tp_t, fv = best
    thr = disease_thresholds(run, gt, fv, va)
    # the teacher on the pool
    V = run.cfg.cls_tta if tta else 1
    kp = {'pool': write_keys(run, 'pool', pool_keys(run))}
    cls_names = [n for n, k in zip(names, kinds) if k[0] == 'c']
    man = pool_manifest(run, make_crops=not all(cls_done(pool_cls_dir(run, src[n]['out'], V), kp) for n in cls_names))
    rows = man.to_dict('records')
    rows_by_key = {}
    for r in rows:
        rows_by_key.setdefault(r['image_key'], []).append(r)
    teeth = pool_teeth(run)
    parts, probs = [], []
    for n, k in zip(names, kinds):
        sr = src[n]
        if k[0] == 'c':
            cdir = cls_predict(run, sr['out'], 'single', kp, pool_cls_dir(run, sr['out'], V), V,
                               manifest=run.pool_crops / 'manifest.csv')
            parts.append(keep(cls_preds_on(run, rows, cdir, 'pool', picked[n]['cfg'], adapter)))
            probs.append(load_probs(run, cdir, 'pool'))
        else:
            parts.append(det_preds(pool_boxes(run, sr['w'], f"{sr['cache']}_pool{'_tta' if tta else ''}", tta, sr['imgsz']),
                                   pool_keys(run), teeth))
    pm = [dict(pool=x) for x in parts]
    if tp_t:
        pm = with_detector_boxes(run, pm, kinds, parts=('pool',), rows_by_key=rows_by_key)
    fused = wbf_members(pm, w_t, iou_t, 'pool')
    boxes = {}
    for p in fused:
        if p['score'] >= thr[p['d']]['thr']:
            boxes.setdefault(p['image_key'], []).append((p['d'], *p['box'], p['score']))
    # soft labels per tooth: the classifiers' mean probability and the YOLOs' mean best box on that tooth
    ys = [tooth_scores(x, rows_by_key) for x, k in zip(parts, kinds) if k[0] == 'd']
    a = run.cfg.st_soft_cls
    soft = {c: a * np.mean([pr[c] for pr in probs if c in pr], 0)
               + (1 - a) * np.mean([y.get(c, np.zeros(4)) for y in ys], 0) for c in probs[0]}
    rep = pseudo_report(run, thr, boxes, soft, gt, tr)
    print(f'\nRound-{rnd} teacher for {tag}: [{"; ".join(names)}], fused WBF {":".join(f"{x:g}" for x in w_t)} iou {iou_t}'
          f'{", detector boxes" if tp_t else ""} (validation AP {ap_t:.2f} on boxes >= {mc}). Pseudo labels on '
          f'{len(pool_keys(run))} X-rays without diagnosis labels:')
    show(rep)
    out = dict(boxes=boxes, soft=soft, thr=thr, fusion=dict(w=w_t, thr=iou_t, tp=tp_t, val_AP=ap_t), tta=tta,
               report=rep, sig=sig, members=names)
    P.write_bytes(pickle.dumps(out))
    return out
