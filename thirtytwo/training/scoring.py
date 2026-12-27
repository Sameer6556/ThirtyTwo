"""From predictions to table rows. Every setting is picked on validation X-rays only."""

import numpy as np
import pandas as pd

from ..core.bootstrap import paired_bootstrap
from ..core.metrics import dentex_eval, diag_eval_fast, summarize
from ..core.predictions import preds_from_disdet, preds_from_teeth, top_k_per_image
from ..core.ultralytics_metric import ul_eval
from .classifiers import BOX_COLS, load_boxes, load_probs
from .names import (
    C_TRIO,
    DET_ALL,
    DET_FINAL,
    FUSED_BOTH,
    NAMES,
    OURS_ALL,
    OURS_ALL_DB,
    OURS_ALL_PC,
    OURS_BEST,
    OURS_FINAL,
    R1_DET,
    R1_OURS,
    R2_DET,
    R2_OURS,
    ST2_CLS,
    ST2_FT,
    ST2_Y26,
    ST2_Y26L,
    ST2_YOLO,
    ST3_YOLO,
    ST_CLS,
    ST_FT,
    ST_YOLO,
    TTA_SFX,
    YOLO_HI,
    YOLO_PAIR,
    YOLO_TRIO,
)
from .session import show


def make_preds(run, mode, keys, probs, disbox=None, conf_pow=0.5, adapter=None, oracle=None, mix=0.0, refine=None, topk=None):
    """mode 'tooth' : our method (tooth boxes x classifier probabilities), boxes learned, adapted or raw.
       mode 'det'   : plain YOLO disease detector baseline, FDI taken from the matched tooth.
       mode 'fusion': ANALYSIS, detector boxes with the score mixed with the tooth classifier's probability.
       topk: keep only the best topk boxes per X-ray (None = all; the scorers apply their own limits)."""
    keys = set(keys)
    if mode in ('det', 'fusion'):
        pf = probs_by_fdi(run, probs) if mode == 'fusion' else None
        P = preds_from_disdet({k: v for k, v in disbox.items() if k in keys}, run.teeth, pf, mix=mix)
    else:
        rows = [r for k in keys for r in run.rows_by_key.get(k, [])]
        P = preds_from_teeth(rows, probs, conf_pow, adapter, oracle, refine)
    return top_k_per_image(P, topk) if topk else P


def probs_by_fdi(run, probs):
    return {(r['image_key'], int(r['fdi'])): probs[r['crop_id']] for r in run.rows if r['crop_id'] in probs}


def coco(run, P):
    """the boxes the COCO / DENTEX scorer gets: all of them (pycocotools itself keeps the best 100 per X-ray and
    class), or the best COCO_TOPK per X-ray if that is set"""
    k = run.cfg.coco_topk
    return top_k_per_image(P, k) if k else P


def val_ap(run, gt, P, keys):
    """diagnosis AP on validation X-rays (the same number dentex_eval gives, computed for the diagnosis only)"""
    return diag_eval_fast(gt, coco(run, P), keys)['AP']


def score_row(run, gt, P, keys, name):
    """one table row: DENTEX/COCO scores, plus the diagnosis mAP the way ultralytics' validator computes it
    (all boxes) with its current and its old AP formula"""
    s = summarize(dentex_eval(gt, coco(run, P), keys), name)
    ul = ul_eval(gt, P, keys)
    s.update(ul_AP=round(ul['mAP'], 2), ul_AP50=round(ul['mAP50'], 2), ul_old_AP=round(ul['mAP_old'], 2),
             ul_old_AP50=round(ul['mAP50_old'], 2), ul_old_per_class_AP50=ul['per_class_AP50_old'])
    return s


def select_and_test(run, probs_val, probs_test, gt_val, gt_test, val_keys, test_keys, name, adapter=None,
                    refine_val=None, refine_test=None):
    """Only one knob (how much the tooth-detector confidence counts) is chosen, on validation images.
    Returns the test row and the predictions {val, test} of the chosen setting."""
    best = None
    for cp in (0.0, 0.5, 1.0):
        pv = make_preds(run, 'tooth', val_keys, probs_val, conf_pow=cp, adapter=adapter, refine=refine_val, topk=None)
        ap = val_ap(run, gt_val, pv, val_keys)
        if best is None or ap > best[0]:
            best = (ap, cp, pv)
    pt = make_preds(run, 'tooth', test_keys, probs_test, conf_pow=best[1], adapter=adapter, refine=refine_test, topk=None)
    s = score_row(run, gt_test, pt, test_keys, name)
    s.update(chosen=f'conf_pow={best[1]}', val_diag_AP=round(best[0], 2))
    return s, dict(val=best[2], test=pt, cfg=dict(conf_pow=best[1]))


def model_rows(run, out, gt_val, gt_test, val_keys, test_keys, name, adapter):
    """One row per box source for the same scores: learned boxes (token / map head), median adapter, raw tooth
    boxes. The box source is a setting like any other, so it is picked on VALIDATION: that row gets
    picked=True. Returns (rows, {val, test} predictions of the picked row)."""
    pv, pt = load_probs(run, out, 'val', val_keys), load_probs(run, out, 'test', test_keys)
    rows, preds = [], []
    for label, pre in BOX_COLS.items():
        bv, bt = load_boxes(out, 'val', pre), load_boxes(out, 'test', pre)
        if bv is not None and bt is not None:
            s, p = select_and_test(run, pv, pt, gt_val, gt_test, val_keys, test_keys, f'{name}, {label}',
                                   refine_val=bv, refine_test=bt)
            s['boxes'] = label; rows.append(s); preds.append(p)
    if adapter:
        s, p = select_and_test(run, pv, pt, gt_val, gt_test, val_keys, test_keys, name + ', median box adapter', adapter=adapter)
        s['boxes'] = 'median adapter'; rows.append(s); preds.append(p)
    s, p = select_and_test(run, pv, pt, gt_val, gt_test, val_keys, test_keys, name + ', raw tooth boxes')
    s['boxes'] = 'tooth'; rows.append(s); preds.append(p)
    k = int(np.argmax([r['val_diag_AP'] for r in rows]))
    for i, r in enumerate(rows):
        r['picked'] = i == k
    preds[k]['cfg']['boxes'] = rows[k]['boxes']   # how to make the same predictions on other X-rays (the pool)
    return rows, preds[k]


def det_row(run, disbox, gt_val, gt_test, val_keys, test_keys, name):
    """plain detector baseline row; its validation predictions are kept for the fusion"""
    pv = make_preds(run, 'det', val_keys, {}, disbox, topk=None)
    pt = make_preds(run, 'det', test_keys, {}, disbox, topk=None)
    s = score_row(run, gt_test, pt, test_keys, name)
    s.update(chosen='-', variant='plain YOLO', boxes='detector', picked=True, val_diag_AP=round(val_ap(run, gt_val, pv, val_keys), 2))
    return s, dict(val=pv, test=pt)


def metric_check(run, printed, splits):
    """the same detector on the same X-rays, scored four ways.
    printed: {split: what ultralytics' validator printed}; splits: [(label, split, gt_records, keys, predictions)]"""
    cols = {}
    for label, name, gt, keys, P in splits:
        ul = ul_eval(gt, P, keys)
        co = dentex_eval(gt, coco(run, P), keys)['diagnosis']
        pr = printed.get(name, {})
        cols[(label, 'AP')] = [pr.get('mAP'), round(ul['mAP'], 2), round(ul['mAP_old'], 2), round(co['AP'], 2)]
        cols[(label, 'AP50')] = [pr.get('mAP50'), round(ul['mAP50'], 2), round(ul['mAP50_old'], 2), round(co['AP50'], 2)]
    idx = ['ultralytics model.val() itself', 'our copy of it (same formula, same boxes)',
           'our copy, old AP formula (ultralytics <= 8.4.36, the papers)', 'COCO / DENTEX (our main metric)']
    return pd.DataFrame(cols, index=idx)


def bootstrap_table(run, gt_records, preds_by_name, keys, ref, n_boot=500):
    """paired image-level bootstrap: every model and the reference are scored on the same resampled image sets"""
    bs = paired_bootstrap(gt_records, {k: coco(run, v) for k, v in preds_by_name.items()}, keys, ref=ref, n_boot=n_boot)
    return pd.DataFrame([dict(model=k, **v) for k, v in bs.items()])


def show_boot(df):
    show(df.drop(columns=[c for c in ('dAP_lo', 'dAP_hi') if c in df]))


def matched_pairs(run):
    """(model, the control it has to beat): ours vs the same detectors without our classifiers, students vs the same
    model trained without the pool, and TTA vs no TTA. Bootstrapped on the same test X-rays."""
    C = NAMES['single']
    pairs = [(C + FUSED_BOTH, YOLO_PAIR), (C_TRIO, YOLO_TRIO), (OURS_ALL, DET_ALL), (OURS_ALL_PC, DET_ALL),
             (ST_YOLO, YOLO_HI), (ST_CLS, C)]
    if run.cfg.later_rounds:   # each new piece against the same thing without it
        pairs += [(OURS_ALL_DB, OURS_ALL), (ST_FT, ST_YOLO), (R1_OURS, R1_DET), (ST2_YOLO, ST_YOLO),
                  (ST2_FT, ST2_YOLO), (ST2_Y26, ST2_YOLO), (ST2_Y26L, ST2_Y26), (ST2_CLS, ST_CLS), (R2_OURS, R2_DET),
                  (ST3_YOLO, ST2_Y26), (OURS_FINAL, DET_FINAL), (OURS_FINAL, R2_OURS), (OURS_FINAL, OURS_ALL)]
    extra = [('plain YOLO' + TTA_SFX, 'plain YOLO'), (C + TTA_SFX, C), (OURS_ALL + TTA_SFX, OURS_ALL)]
    if run.cfg.later_rounds:
        extra += [(OURS_FINAL + TTA_SFX, OURS_FINAL), (OURS_BEST, OURS_ALL)]
    return pairs + [(a + TTA_SFX, b + TTA_SFX) for a, b in pairs] + extra


def matched_bootstrap(run, gt, picked, keys, n_boot, **extra):
    """paired bootstrap of every matched pair present in `picked`; one row per pair"""
    out = []
    for ref in dict.fromkeys(b for _, b in matched_pairs(run)):
        mods = [a for a, b in matched_pairs(run) if b == ref and a in picked]
        if ref not in picked or not mods:
            continue
        bs = paired_bootstrap(gt, {k: coco(run, picked[k]['test']) for k in [ref] + mods}, keys, ref=ref, n_boot=n_boot)
        out += [dict(extra, model=k, control=ref, **bs[k]) for k in mods]
    return out
