"""Printed summaries of a run, and the published numbers they are compared with."""

import numpy as np
import pandas as pd

from ..core.labels import DIS
from .names import (
    C_TRIO,
    DET_ALL,
    DET_FINAL,
    FUSED,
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
    ST2_Y26_FT,
    ST2_Y26L,
    ST2_YOLO,
    ST3_YOLO,
    ST_CLS,
    ST_FT,
    ST_PAIR,
    ST_YOLO,
    TTA_SFX,
    YOLO_HI,
    YOLO_PAIR,
    YOLO_S1,
    YOLO_TRIO,
)
from .session import show

LEADERBOARD = pd.DataFrame([   # DENTEX 2023 official test set (Hamamci et al., arXiv 2305.19112 v2)
    dict(model='HierarchicalDet (DENTEX baseline)', diag_AP=37.6, diag_AP50=60.2, diag_AP75=44.0, diag_AR=0.691, enum_AP=30.5, quad_AP=43.2),
    dict(model='He et al. (challenge winner)', diag_AP=37.06, diag_AP50=54.31, diag_AP75=44.77, diag_AR=0.5921, enum_AP=35.35, quad_AP=47.45),
    dict(model='Mei et al. YOLOrtho', diag_AP=37.44, diag_AP50=56.72, diag_AP75=45.49, diag_AR=0.5972, enum_AP=33.47, quad_AP=46.59),
    dict(model='Choi et al. DETDet', diag_AP=36.48, diag_AP50=57.30, diag_AP75=42.84, diag_AR=0.7585, enum_AP=30.77, quad_AP=43.29),
])

PEERS_B = pd.DataFrame([   # as reported in each paper (their own random splits of the 705 labelled X-rays)
    dict(model='Hoang et al. 2026, Odovtos (hierarchical YOLOv8, 80:20)', diag_AP=48.0, diag_AP50=68.7,
         scored_with='ultralytics validator', F1='Impacted .904, Caries .885, Periapical .568, Deep caries .585'),
    dict(model='Sadr et al. 2026, Oral Radiology (YOLOv11-TAM, 80:20, val split also used for early stopping)', diag_AP=44.7, diag_AP50=65.4,
         scored_with='ultralytics validator', F1='AP50 per class: Caries .584, Deep caries .678, Impacted .661, Periapical .687'),
    dict(model='Nassiri & Akhloufi 2025, Neural Comput Appl (YOLOv9e, 80:10:10)', diag_AP=44.7, diag_AP50=61.0,
         scored_with='ultralytics validator', F1=''),
    dict(model='DinoDental 2026, arXiv (DINOv3-L LoRA + Mask R-CNN, 80:20)', diag_AP=35.4, diag_AP50=55.7,
         scored_with='COCO-style (to check)', F1=''),
    dict(model='SSAD 2024, arXiv (Faster R-CNN ViTDet-B + SSAD, 80:20)', diag_AP=31.04, diag_AP50=48.01,
         scored_with='COCO-style (to check)', F1=''),
])


def adapter_table(adapter, counts):
    rows = [dict(disease=DIS[d], jaw='upper' if up else 'lower', pairs=counts.get((d, up), 0),
                 **dict(zip(['dx1', 'dy1', 'dx2', 'dy2'], np.round(m, 3)))) for (d, up), m in sorted(adapter.items())]
    return pd.DataFrame(rows)


def per_class(T, col, digits=1):
    return pd.DataFrame({v: pd.DataFrame(list(s)).mean() for v, s in T.groupby('model', sort=False)[col]}).T.round(digits)


def extra_tables(run, MAIN, diffM, where):
    """Every model against its control, and AP without / with TTA side by side"""
    if diffM:
        D = pd.DataFrame(diffM)
        D.to_csv(run.work / f'bootstrap_{where}_matched_{run.cfg.run_tag}.csv', index=False)
        print('\nEach model against the control it has to beat, on the same test X-rays (ours vs the same detectors '
              'without our classifiers; a self-trained model vs the same model trained without the pool; TTA vs no TTA):')
        show(D[[c for c in ('seed', 'model', 'control', 'AP', 'dAP', 'dAP_ci', 'AP50', 'dAP50', 'dAP50_ci', 'p_better')
                if c in D]])
        if 'seed' in D and D.seed.nunique() > 1:
            g = D.groupby(['model', 'control'], sort=False)
            print('\nOver all splits:')
            show(pd.DataFrame({'splits': g.size(), 'AP minus control, mean': g.dAP.mean().round(2),
                               'lowest': g.dAP.min(), 'highest': g.dAP.max(), 'significant better / worse':
                               [f'{(x.dAP_lo > 0).sum()} / {(x.dAP_hi < 0).sum()}' for _, x in g]}))
    C = NAMES['single']
    order = ['plain YOLO', YOLO_S1, YOLO_HI, YOLO_PAIR, YOLO_TRIO, C, NAMES['full'], C + FUSED, C + FUSED_BOTH, C_TRIO,
             ST_YOLO, ST_CLS, ST_PAIR, DET_ALL, OURS_ALL, OURS_ALL_PC]
    if run.cfg.later_rounds:
        order += [OURS_ALL_DB, ST_FT, R1_DET, R1_OURS, ST2_YOLO, ST2_FT, ST2_Y26, ST2_Y26_FT, ST2_Y26L, ST2_CLS, R2_DET,
                  R2_OURS, ST3_YOLO, DET_FINAL, OURS_FINAL]
    multi = where == 'Protocol B' and MAIN.seed.nunique() > 1
    if where == 'Protocol A':   # protocol A has 3 classifier seeds; the self-training rows use seed 0, so compare like with like
        MAIN = MAIN[(MAIN.kind != 'ours') | (MAIN.seed.astype(str) == '0')]
    g = MAIN.groupby('variant')[['diag_AP', 'diag_AP50', 'val_diag_AP']].mean()
    tab = []
    for v in order:
        r = dict(model=v)
        for sfx, lab in (('', 'no TTA'), (TTA_SFX, 'TTA')):
            if v + sfx in g.index:
                r[f'{lab} AP'], r[f'{lab} AP50'], r[f'{lab} val AP'] = g.loc[v + sfx].round(2).tolist()
        if len(r) > 1:
            tab.append(r)
    if tab:
        print(f'\n{where}: test AP / AP50 without and with test-time augmentation' +
              (', mean over the splits done' if multi else '') +
              f'. The teacher is "{C_TRIO}" with TTA, the self-trained models are its students' +
              (f' (round 2: "{R1_OURS}" with TTA teaches the round-2 students; round 3: "{R2_OURS}" with TTA '
               'teaches the round-3 student)' if run.cfg.later_rounds else '') +
              '; "(control)" rows have no classifier of ours:')
        show(pd.DataFrame(tab))
    if run.cfg.later_rounds and (MAIN.variant == OURS_BEST).any():
        cols = [c for c in ('diag_AP', 'diag_AP50', 'diag_AP75', 'ul_old_AP', 'ul_old_AP50', 'val_diag_AP') if c in MAIN]
        sel = ['plain YOLO', OURS_ALL, DET_FINAL, OURS_FINAL, OURS_FINAL + TTA_SFX, OURS_BEST]
        groups = [('', MAIN)]
        if 'split_group' in MAIN and MAIN.split_group.nunique() > 1:  # the fresh splits on their own
            groups = [(f' ({g} splits {sorted(M_.seed.unique().tolist())})', M_)
                      for g, M_ in MAIN.groupby('split_group', sort=False)] + [(' (all splits)', MAIN)]
        for gl, M_ in groups:
            mg = where == 'Protocol B' and M_.seed.nunique() > 1
            H = M_[M_.variant.isin(sel)].groupby('variant', sort=False)[cols]
            H = (H.agg(['mean', 'std']) if mg else H.mean()).round(2)
            H = H.reindex([v for v in sel if v in H.index])
            print(f'\n{where}, HEADLINE{gl}: the last row is the method (round 1, 2 or 3, with or without TTA, picked '
                  'on each split\'s validation X-rays); above it the plain YOLO, round 1, and fixed choices for reference '
                  '(the final fusion with and without TTA, and its detector-only control)'
                  + (', mean and std over the splits' if mg else '') + '. ul_old = scored the way the YOLO papers score:')
            show(H)
