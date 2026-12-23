"""Protocol B: random 80:20 splits of the 705 annotated X-rays, as most papers report."""

import random
import time

import numpy as np
import pandas as pd

from ..core.bootstrap import paired_bootstrap
from ..core.boxes import fit_box_adapter
from .audit import drop_copies
from .classifiers import cls_done, evalc, run_cls
from .crops import train_manifest, write_keys
from .detectors import disease_boxes, train_disease_yolo
from .fusion_search import fusion_row
from .names import FUSED, FUSED_BOTH, FUSED_S1, NAMES, ST2_TAG, TTA_SFX, UL_COLS, YOLO_PAIR, YOLO_S1
from .scoring import coco, det_row, matched_bootstrap, metric_check, model_rows, show_boot
from .self_training import split_extra_rows
from .session import show
from .tables import PEERS_B, extra_tables, per_class


def split_need_h(run, tag, seed=0, variants=()):
    """hours one split still needs on 2x T4: what is cached in work costs nothing"""
    W = run.work / 'weights'
    w = lambda n: (W / f'{n}.pt').exists()
    h = 0.15                                                     # rows and bootstraps
    if run.cfg.run_yolo_baseline_b or tag == 'A':
        h += 0.5 * (not w(f'dis{tag}')) + 0.5 * (run.cfg.ensemble_control and not w(f'dis{tag}_s1'))
    h += 0.25 * sum(not cls_done(run.work / 'cls' / f'{run.cfg.cls_tag}_{tag}_{v}', ['val', 'test']) for v in variants)
    h += 0.8 * (run.cfg.sharp_yolo and not w(f'dis{tag}_r1280'))   # 1280 YOLO, 80 epochs
    h += 0.1 * run.cfg.tta
    if run.cfg.self_train:
        st = [q.stem for q in W.glob(f'dis{tag}_st*.pt')]
        has = lambda r2, y26, ft: any(('_r2t' in n) == r2 and ('_y26' in n) == y26 and n.endswith('_ft') == ft for n in st)
        h += 2.0 * (not has(False, False, False))    # round 1: pool + teacher (~0.6 h), YOLO student (~1 h), classifier (~0.4 h)
        if run.cfg.later_rounds:
            ft = run.cfg.finetune_students
            h += 0.2 * (ft and not has(False, False, True))                       # fine-tune of the round-1 student
            h += 0.3 * (not any(run.work.glob(f'pseudo_{tag}_{ST2_TAG}_*.pkl')))      # round-2 teacher on the pool
            h += 0.7 * (run.cfg.st2_yolo11 and not has(True, False, False)) \
                 + 0.2 * (ft and not has(True, False, True))                       # round-2 YOLO11m
            if run.cfg.st2_yolo26:
                y26 = [n for n in st if n.endswith('_y26') or n.endswith('_y26_ft')]
                h += 0.8 * (not any(n.endswith('_y26') for n in y26)) + 0.2 * (ft and not any(n.endswith('_y26_ft') for n in y26))
            if run.cfg.st2_yolo26l:
                h += 1.0 * (not any(n.endswith('_y26l') for n in st))            # round-2 YOLO26l
            if run.cfg.st3:                                                    # round 3: teacher on the pool + student
                h += 1.4 * (not any(n.endswith('_hi') for n in st))
            h += 0.4 * (run.cfg.st2_cls and not any((run.work / 'cls').glob(f'{ST2_TAG}_{tag}_single_st_r2t*/log.json')))
            h += 0.2                                                              # the bigger fusions
    if run.cfg.clean_eval:  # every classifier scores the clean crops, about 1 min each
        h += 0.2 * (not (run.work / 'cls' / f'{run.cfg.cls_tag}_{tag}_single_E').exists())
    fresh = not w(f'dis{tag}')        # nothing of this split exists yet: allow for a slower session
    return h * (run.cfg.split_safety if fresh else 1.0) * (1.0 if not run.cfg.quick else 0.5)


def run_protocol_b(run):
    resB, diffB, diffB2, diffM, MCHECK_B = [], [], [], [], None
    all_train = sorted(run.keys['dis_train'])
    gt = run.sets['dis_train']['images']
    split_h = 0.0
    for seed in run.cfg.seeds_b:
        # hours this split needs (what is cached costs nothing); the measured time of the previous split if longer
        need = max(split_h, split_need_h(run, f'B{seed}', seed, run.cfg.variants_b))
        if run.hours_used() + need > run.cfg.time_budget_h:
            run.b_stopped = seed
            print(f'\n!! {run.hours_used():.1f} h of this session used and a split needs about {need:.1f} h: protocol B '
                  f'stops before split {seed} so the 12 h limit cannot cut the run and Kaggle saves everything. '
                  'Run again with the same settings and this version\'s output attached: finished parts are reused.')
            break
        t_split = time.time()
        kk = all_train[:]; random.Random(1000 + seed).shuffle(kk)
        n_te = round(0.2 * len(kk)); te = kk[:n_te]; rest = kk[n_te:]
        n_va = round(0.1 * len(rest)); va = rest[:n_va]; tr = rest[n_va:]
        va, te, dropped = drop_copies(run, tr, va, te)  # X-rays whose copy this split trains on are not scored
        if dropped:
            print(f'split {seed}: {len(dropped)} validation / test X-rays have a copy among its training X-rays and are '
                  f'not scored: {dropped}')
        trk, vak, tek = write_keys(run, f'B{seed}_train', tr), write_keys(run, f'B{seed}_val', va), write_keys(run, f'B{seed}_test', te)
        man_tr = train_manifest(run, f'B{seed}', tr, va + te)
        AD_B = fit_box_adapter(gt, run.teeth, tr)[0] if run.cfg.box_adapter else {}   # training X-rays of this split only
        with run.stage(f'protocol_B_seed{seed}_{run.cfg.run_tag}'):
            picked, cls_dirs, w, w2 = {}, {}, None, None
            if run.cfg.run_yolo_baseline_b:
                w = train_disease_yolo(run, f'disB{seed}', tr, va, run.cfg.dis_epochs)
                boxes, printed = disease_boxes(run, w, {'val': va, 'test': te}, f'disbox_B{seed}')
                s, picked['plain YOLO'] = det_row(run, boxes, gt, gt, va, te, f"plain {run.cfg.dis_model.replace('.pt', '')}, seed {seed}")
                s.update(seed=seed, kind='baseline'); resB.append(s)
                if seed == run.cfg.seeds_b[0]:
                    MCHECK_B = metric_check(run, printed, [
                        ('val split (picked its checkpoint)', 'val', gt, va, picked['plain YOLO']['val']),
                        ('test split', 'test', gt, te, picked['plain YOLO']['test'])])
                if run.cfg.ensemble_control:   # the same detector with another seed, fused with the first
                    w2 = train_disease_yolo(run, f'disB{seed}_s1', tr, va, run.cfg.dis_epochs, seed=1)
                    boxes2, _ = disease_boxes(run, w2, {'val': va, 'test': te}, f'disbox_B{seed}_s1')
                    s, picked[YOLO_S1] = det_row(run, boxes2, gt, gt, va, te, YOLO_S1)
                    s.update(seed=seed, variant=YOLO_S1, kind='control'); resB.append(s)
                    s, picked[YOLO_PAIR] = fusion_row(run, [picked['plain YOLO'], picked[YOLO_S1]], gt, gt, va, te, YOLO_PAIR)
                    s.update(seed=seed, variant=YOLO_PAIR, picked=True, kind='control'); resB.append(s)
            for v in run.cfg.variants_b:
                out = run_cls(run, v, trk, vak, {'val': vak, 'test': tek}, run.work / 'cls' / f'{run.cfg.cls_tag}_B{seed}_{v}', seed=seed,
                              manifest=man_tr)
                if out is None:
                    continue
                cls_dirs[v] = out
                nm = NAMES.get(v, v)
                rows, picked[nm] = model_rows(run, evalc(run, out, v, {'val': vak, 'test': tek}), gt, gt, va, te,
                                              f'{nm}, seed {seed}', AD_B)
                for r in rows:
                    r.update(seed=seed, variant=nm, kind='ours')
                resB += rows
                if run.cfg.fusion and 'plain YOLO' in picked:
                    s, picked[nm + FUSED] = fusion_row(run, [picked[nm], picked['plain YOLO']], gt, gt, va, te, f'{nm}{FUSED}, seed {seed}')
                    s.update(seed=seed, variant=nm + FUSED, picked=True, kind='ours')
                    resB.append(s)
                    if v == 'single' and YOLO_S1 in picked:   # is our classifier more than "a second detector"?
                        for suffix, others in ((FUSED_S1, [picked[YOLO_S1]]),
                                               (FUSED_BOTH, [picked['plain YOLO'], picked[YOLO_S1]])):
                            s, picked[nm + suffix] = fusion_row(run, [picked[nm]] + others, gt, gt, va, te, f'{nm}{suffix}, seed {seed}')
                            s.update(seed=seed, variant=nm + suffix, picked=True, kind='ours')
                            resB.append(s)
            if (run.cfg.tta or run.cfg.self_train or run.cfg.sharp_yolo) and w is not None and 'single' in cls_dirs:
                try:  # the 1280 YOLO, test-time augmentation and self-training
                    resB += split_extra_rows(run, f'B{seed}', seed, tr, va, te, vak, tek, gt, gt, AD_B, picked, cls_dirs,
                                             w, w2 if run.cfg.ensemble_control else None)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    run.st_failed.append(f'B{seed}')
                    print(f'!! TTA / self-training on split {seed} failed ({str(e)[:300]}). The rest of the run goes '
                          'on.')
            nb = 1000 if run.cfg.final and not (run.cfg.self_train and run.cfg.st_trial) else 300
            if 'plain YOLO' in picked and len(picked) > 1:   # paired differences on this split's test X-rays
                bs = paired_bootstrap(gt, {k: coco(run, p['test']) for k, p in picked.items()}, te, ref='plain YOLO', n_boot=nb)
                diffB += [dict(seed=seed, model=k, **v) for k, v in bs.items()]
            ours_fused = {r['variant'] for r in resB if r.get('seed') == seed and r.get('kind') == 'ours'
                          and r.get('boxes') == 'fused'}
            vs_pair = {k: p for k, p in picked.items() if k == YOLO_PAIR or (k in ours_fused and not k.endswith(TTA_SFX))}
            if YOLO_PAIR in vs_pair and len(vs_pair) > 1:
                bs = paired_bootstrap(gt, {k: coco(run, p['test']) for k, p in vs_pair.items()}, te, ref=YOLO_PAIR, n_boot=nb)
                diffB2 += [dict(seed=seed, model=k, **v) for k, v in bs.items()]
            diffM += matched_bootstrap(run, gt, picked, te, nb, seed=seed)   # each model vs its own control
        split_h = max(split_h, (time.time() - t_split) / 3600)
    if not resB:
        print('Protocol B: no split finished in this session.')
        return
    TAB_B = pd.DataFrame(resB)
    TAB_B['split_group'] = np.where(TAB_B.seed.isin(run.cfg.confirm_seeds), 'confirmation', 'development')
    TAB_B.to_csv(run.work / f'results_protocol_B_{run.cfg.run_tag}.csv', index=False)
    MAIN_B = TAB_B[TAB_B.picked].copy().reset_index(drop=True)
    MAIN_B['model'] = MAIN_B['variant']
    print('Protocol B (random 80:20 splits of the 705). DENTEX / COCO scores; box source and fusion picked on '
          'each split\'s validation X-rays:')
    show(MAIN_B[['model', 'seed', 'boxes', 'diag_AP', 'diag_AP50', 'diag_AP75', 'diag_AR', 'val_diag_AP', 'chosen']])
    print('\nThe same predictions scored the way ultralytics\' validator does. Compare the papers with ul_old '
          '(their software\'s AP formula):')
    show(MAIN_B[UL_COLS])
    K_AGG = ['diag_AP', 'diag_AP50', 'diag_AP75', 'diag_AR', 'ul_old_AP', 'ul_old_AP50']
    agg = MAIN_B.groupby('variant', sort=False)[K_AGG].agg(['mean', 'std']).round(2)
    print('\nProtocol B: mean and std over seeds', sorted(MAIN_B.seed.unique().tolist())); show(agg)
    if MAIN_B.split_group.nunique() > 1:  # the splits made after the method was frozen, on their own
        cf = MAIN_B[MAIN_B.split_group == 'confirmation']
        print('\nProtocol B, only the fresh confirmation splits', sorted(cf.seed.unique().tolist()),
              '(method frozen before they were made):')
        show(cf.groupby('variant', sort=False)[K_AGG].agg(['mean', 'std']).round(2))
    print('\nper-class AP, mean over seeds:'); show(per_class(MAIN_B, 'per_class_AP'))
    print('\nbest F1 per class (IoU 0.5), mean over seeds:'); show(per_class(MAIN_B, 'best_F1_iou50', 3))
    print('\nper-class AP50 the ultralytics way, old formula (compare with Sadr et al.\'s per-class AP50):')
    show(per_class(MAIN_B, 'ul_old_per_class_AP50'))
    def over_splits(D, ref):
        """one line per model: the difference to `ref` on every split and on how many splits it is significant"""
        g = D.groupby('model', sort=False)
        return pd.DataFrame({'splits': g.size(), f'AP minus {ref}, mean': g.dAP.mean().round(2),
                             'lowest': g.dAP.min(), 'highest': g.dAP.max(),
                             'significant better / worse': [f'{(x.dAP_lo > 0).sum()} / {(x.dAP_hi < 0).sum()}' for _, x in g]})
    if diffB:
        DIFF_B = pd.DataFrame(diffB)
        DIFF_B.to_csv(run.work / f'bootstrap_B_{run.cfg.run_tag}.csv', index=False)
        print('\nDifference to plain YOLO trained on the SAME split (DENTEX / COCO AP, 95% paired bootstrap interval per split):')
        show_boot(DIFF_B)
        print('\nOver all splits:'); show(over_splits(DIFF_B, 'YOLO'))
    if diffB2:
        DIFF_B2 = pd.DataFrame(diffB2)
        DIFF_B2.to_csv(run.work / f'bootstrap_B_vs_pair_{run.cfg.run_tag}.csv', index=False)
        print('\nDifference to the two-YOLO control on the same split (two detectors fused the same way). Positive = our '
              'classifier adds more than a second YOLO does:')
        show_boot(DIFF_B2)
        print('\nOver all splits:'); show(over_splits(DIFF_B2, 'YOLO pair'))
    extra_tables(run, MAIN_B, diffM, 'Protocol B')
    if run.st_failed:
        print('!! TTA / self-training failed on', run.st_failed, '(scroll up for the error)')
    if MCHECK_B is not None:
        print(f"\nPlain YOLO of seed {run.cfg.seeds_b[0]}, one set of boxes, four ways of scoring it (diagnosis mAP50-95 and mAP50):")
        show(MCHECK_B)
    ours = TAB_B[(TAB_B.kind == 'ours') & (TAB_B.boxes != 'fused')]
    if len(ours):
        print('\nBox ablation, every box source. Validation AP (this decides) | test AP:')
        pv = ours.pivot_table(index=['variant', 'seed'], columns='boxes', values='val_diag_AP', sort=False)
        pt = ours.pivot_table(index=['variant', 'seed'], columns='boxes', values='diag_AP', sort=False)
        show(pd.concat({'val AP': pv, 'test AP': pt}, axis=1).round(2))
    print('\nPeers (as reported on their own splits; compare the ultralytics ones with our ul_old columns). Hoang et al. '
          'and DinoDental report on the split their checkpoint was picked on (no separate test split):'); show(PEERS_B)
