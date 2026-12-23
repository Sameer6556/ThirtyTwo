"""Protocol A: train on 635 X-rays, pick settings on 70, report on the 50 official DENTEX validation X-rays."""

import json
from pathlib import Path

import pandas as pd

from ..core.boxes import box_iou_stats, fit_box_adapter, oracle_boxes, refined_iou_stats
from ..core.metrics import dentex_eval
from .classifiers import BOX_COLS, evalc, load_boxes, load_probs, out_dir, run_cls
from .crops import train_manifest, write_keys
from .efficiency import efficiency, yolo_cost
from .fusion_search import fusion_row
from .names import FUSED, FUSED_BOTH, FUSED_S1, MAIN_COLS, NAMES, OURS_ALL, OURS_FINAL, UL_COLS, YOLO_PAIR, YOLO_S1
from .scoring import bootstrap_table, det_row, make_preds, matched_bootstrap, metric_check, model_rows, show_boot
from .self_training import split_extra_rows
from .session import show
from .tables import LEADERBOARD, adapter_table, extra_tables, per_class


def run_protocol_a(run):
    gt_split = {'val': run.sets['dis_val']['images'] if run.has_test else run.sets['dis_train']['images'],
                'test': run.sets['dis_test']['images'] if run.has_test else run.sets['dis_val']['images']}
    trk, vak, tek = write_keys(run, 'A_train', run.a_train), write_keys(run, 'A_val', run.a_val), write_keys(run, 'A_test', run.a_test)
    ADAPTER_A, counts_A = ({}, {})
    if run.cfg.box_adapter:
        ADAPTER_A, counts_A = fit_box_adapter(run.sets['dis_train']['images'], run.teeth, run.a_train)
        print('Box adapter, learned on the training X-rays only (edge offsets in tooth widths/heights):')
        show(adapter_table(ADAPTER_A, counts_A))
    with run.stage(f'classifiers_A_{run.cfg.cls_tag}'):
        man_A = train_manifest(run, 'A', run.a_train, run.a_val + run.a_test)
        outs = {(v, sd): run_cls(run, v, trk, vak, {'val': vak, 'test': tek}, out_dir(run, run.cfg.cls_tag, 'A', v, sd), seed=sd,
                                 manifest=man_A)
                for sd in run.cfg.seeds_a for v in run.cfg.variants_a}
        outs = {k: o for k, o in outs.items() if o is not None}
    with run.stage('clean_preds_A'):  # every classifier scores the clean crops
        outs_e = {k: evalc(run, o, k[0], {'val': vak, 'test': tek}) for k, o in outs.items()}
    with run.stage('eval_A'):
        resA, PICKED_A = [], {}
        teeth_tag = f"[{Path(run.cfg.tooth_model).stem} teeth]"
        BASE_NAME = f"plain {run.cfg.dis_model.replace('.pt', '')} detector (baseline)"
        if run.disbox_a is not None:
            s, PICKED_A[BASE_NAME] = det_row(run, run.disbox_a, gt_split['val'], gt_split['test'], run.a_val, run.a_test, BASE_NAME)
            s.update(seed='-', kind='baseline')
            resA.append(s)
        if run.disbox_a2 is not None and BASE_NAME in PICKED_A:   # control: two plain detectors fused the same way
            s, PICKED_A[YOLO_S1] = det_row(run, run.disbox_a2, gt_split['val'], gt_split['test'], run.a_val, run.a_test, YOLO_S1)
            s.update(seed=1, variant=YOLO_S1, kind='control'); resA.append(s)
            s, PICKED_A[YOLO_PAIR] = fusion_row(run, [PICKED_A[BASE_NAME], PICKED_A[YOLO_S1]], gt_split['val'],
                                                gt_split['test'], run.a_val, run.a_test, YOLO_PAIR)
            s.update(seed='0+1', variant=YOLO_PAIR, picked=True, kind='control'); resA.append(s)
        for (v, sd), out in outs_e.items():
            nm = NAMES.get(v, v)
            rows, PICKED_A[(v, sd)] = model_rows(run, out, gt_split['val'], gt_split['test'], run.a_val, run.a_test, f'{nm} {teeth_tag}', ADAPTER_A)
            for r in rows:
                r.update(seed=sd, variant=nm, kind='ours')
            resA += rows
            if run.cfg.fusion and BASE_NAME in PICKED_A:
                s, PICKED_A[(v + FUSED, sd)] = fusion_row(run, [PICKED_A[(v, sd)], PICKED_A[BASE_NAME]], gt_split['val'],
                                                          gt_split['test'], run.a_val, run.a_test, nm + FUSED)
                s.update(seed=sd, variant=nm + FUSED, picked=True, kind='ours')
                resA.append(s)
                if v == 'single' and YOLO_S1 in PICKED_A:   # is our classifier more than "a second detector"?
                    for suffix, others in ((FUSED_S1, [PICKED_A[YOLO_S1]]),
                                           (FUSED_BOTH, [PICKED_A[BASE_NAME], PICKED_A[YOLO_S1]])):
                        s, PICKED_A[(v + suffix, sd)] = fusion_row(run, [PICKED_A[(v, sd)]] + others, gt_split['val'],
                                                                   gt_split['test'], run.a_val, run.a_test, nm + suffix)
                        s.update(seed=sd, variant=nm + suffix, picked=True, kind='ours')
                        resA.append(s)
    # the 1280 YOLO, TTA and self-training, with the seed-0 classifiers and both YOLOs
    PK_A, diffM_A = {}, []
    if (run.cfg.tta or run.cfg.self_train or run.cfg.sharp_yolo) and BASE_NAME in PICKED_A and ('single', 0) in outs:
        PK_A = {'plain YOLO': PICKED_A[BASE_NAME]}
        PK_A.update({n: PICKED_A[n] for n in (YOLO_S1, YOLO_PAIR) if n in PICKED_A})
        for v in ('single', 'full'):
            for suffix in ('', FUSED, FUSED_S1, FUSED_BOTH):
                if (v + suffix, 0) in PICKED_A:
                    PK_A[NAMES[v] + suffix] = PICKED_A[(v + suffix, 0)]
        first = set(PK_A)
        try:
            with run.stage(f'extra_A_{run.cfg.run_tag}'):
                resA += split_extra_rows(run, 'A', 0, run.a_train, run.a_val, run.a_test, vak, tek, gt_split['val'], gt_split['test'],
                                         ADAPTER_A, PK_A, {v: outs[(v, 0)] for v in ('single', 'full') if (v, 0) in outs},
                                         run.dis_weights_a, run.dis_weights_a2)
        except Exception as e:
            import traceback
            traceback.print_exc()
            run.st_failed.append('A')
            print(f'!! TTA / self-training on protocol A failed ({str(e)[:300]}). The rest of the run goes on.')
        NEW_A = [k for k in PK_A if k not in first]  # the models added here, for the bootstraps
    with run.stage('eval_A_tables'):
        TAB_A = pd.DataFrame(resA)
        TAB_A.to_csv(run.work / f'results_protocol_A_{run.cfg.run_tag}.csv', index=False)
        (run.work / f'results_protocol_A_{run.cfg.run_tag}.json').write_text(json.dumps(resA, indent=1, default=str))
        MAIN_A = TAB_A[TAB_A.picked].copy().reset_index(drop=True)
        MAIN_A['model'] = [m if v == 'plain YOLO' else v for m, v in zip(MAIN_A.model, MAIN_A.variant)]

    if not run.cfg.final:
        print(f'DEVELOPMENT run {run.cfg.run_tag}: judge changes on val_diag_AP. Test numbers are for reference only.')
    print('\nProtocol A: ' + ('official DENTEX test set' if run.has_test else 'official 50-image DENTEX validation set'))
    print('DENTEX / COCO scores (pycocotools). Every setting, incl. the box source and the fusion, '
          'is picked on VALIDATION; the test set never picks anything:')
    show(MAIN_A[MAIN_COLS])
    print('\nThe same predictions scored the way ultralytics\' validator does (what the YOLO papers report). '
          'ul_old = the AP formula of ultralytics <= 8.4.36, which the 2024-2026 papers used:')
    show(MAIN_A[UL_COLS])
    if len(run.cfg.seeds_a) > 1:
        m = MAIN_A[MAIN_A.kind == 'ours'].groupby('model', sort=False)[
            ['diag_AP', 'diag_AP50', 'diag_AP75', 'diag_AR', 'enum_AP', 'quad_AP', 'ul_old_AP', 'ul_old_AP50']].agg(['mean', 'std']).round(2)
        print(f"\nMean and std over seeds {run.cfg.seeds_a}:"); show(m)
    ours = TAB_A[(TAB_A.kind == 'ours') & (TAB_A.boxes != 'fused')]
    if len(ours):
        print('\nBox ablation, every box source. Validation AP (this decides) | test AP:')
        pv = ours.pivot_table(index=['variant', 'seed'], columns='boxes', values='val_diag_AP', sort=False)
        pt = ours.pivot_table(index=['variant', 'seed'], columns='boxes', values='diag_AP', sort=False)
        show(pd.concat({'val AP': pv, 'test AP': pt}, axis=1).round(2))
    print(f"\nPer-class AP (mean over seeds {run.cfg.seeds_a}):"); show(per_class(MAIN_A, 'per_class_AP'))
    print('Per-class best F1 at IoU 0.5 (mean over seeds):'); show(per_class(MAIN_A, 'best_F1_iou50', 3))
    print('Per-class AP50 the ultralytics way, old formula (as in the papers\' per-class tables):')
    show(per_class(MAIN_A, 'ul_old_per_class_AP50'))
    print('\nContext only, NOT comparable (hidden 2023 challenge test set whose 4-class labels were never released):')
    show(LEADERBOARD)

    # paired bootstrap over the test X-rays: is a model really better than the plain detector?
    if run.disbox_a is not None and outs:
        with run.stage('bootstrap_A'):
            sd0 = run.cfg.seeds_a[0]
            cmp = {BASE_NAME: PICKED_A[BASE_NAME]['test']}
            cmp.update({n: PICKED_A[n]['test'] for n in (YOLO_S1, YOLO_PAIR) if n in PICKED_A})
            for v in run.cfg.variants_a:
                for suffix in ('', FUSED, FUSED_S1, FUSED_BOTH):
                    if (v + suffix if suffix else v, sd0) in PICKED_A:
                        cmp[NAMES.get(v, v) + suffix] = PICKED_A[(v + suffix if suffix else v, sd0)]['test']
            nb = 1000 if run.cfg.final else 300
            if PK_A:
                cmp.update({k: PK_A[k]['test'] for k in NEW_A})
                diffM_A = matched_bootstrap(run, gt_split['test'], PK_A, run.a_test, nb)
            BOOT_A = bootstrap_table(run, gt_split['test'], cmp, run.a_test, ref=BASE_NAME, n_boot=nb)
            BOOT_A.to_csv(run.work / f'bootstrap_A_{run.cfg.run_tag}.csv', index=False)
            vs_pair = {k: v for k, v in cmp.items() if k == YOLO_PAIR or k.endswith((FUSED, FUSED_S1, FUSED_BOTH))}
            BOOT_A2 = (bootstrap_table(run, gt_split['test'], vs_pair, run.a_test, ref=YOLO_PAIR, n_boot=nb)
                       if YOLO_PAIR in vs_pair and len(vs_pair) > 1 else None)
            if BOOT_A2 is not None:
                BOOT_A2.to_csv(run.work / f'bootstrap_A_vs_pair_{run.cfg.run_tag}.csv', index=False)
        print(f'\nDifference to the plain detector, seed {sd0}, 95% paired bootstrap interval over the test X-rays '
              '(p_better = share of resamples where the model wins):')
        show_boot(BOOT_A)
        if BOOT_A2 is not None:
            print('\nDifference to the two-YOLO control (two detectors fused the same way). Positive = our classifier '
                  'adds more than a second YOLO does:')
            show_boot(BOOT_A2)
    if PK_A:
        extra_tables(run, MAIN_A, diffM_A, 'Protocol A')

    # the same detector scored four ways: shows how much of the gap to the papers is the metric
    if BASE_NAME in PICKED_A:
        MCHECK_A = metric_check(run, run.printed_a, [
            ('held-out 70 (picked its checkpoint)', 'val', gt_split['val'], run.a_val, PICKED_A[BASE_NAME]['val']),
            ('official 50 (test)', 'test', gt_split['test'], run.a_test, PICKED_A[BASE_NAME]['test'])])
        print('\nThe plain detector, one set of boxes, four ways of scoring it (diagnosis mAP50-95 and mAP50):')
        show(MCHECK_A)

    # where the AP goes, measured on the VALIDATION X-rays (never the test set)
    if outs:
        val_recs = gt_split['val']
        first = outs_e.get(('single', run.cfg.seeds_a[0]), list(outs_e.values())[0])
        pv0 = load_probs(run, first, 'val')
        learned = {lab: load_boxes(first, 'val', pre) for lab, pre in BOX_COLS.items()}
        learned = {k: v for k, v in learned.items() if v is not None}
        st = [dict(boxes='tooth boxes', **box_iou_stats(val_recs, run.teeth, run.a_val))]
        if ADAPTER_A:
            st.append(dict(boxes='median adapter', **box_iou_stats(val_recs, run.teeth, run.a_val, ADAPTER_A)))
        for lab, bv in learned.items():
            st.append(dict(boxes=lab, **refined_iou_stats(val_recs, run.rows_by_key, run.a_val, bv)))
        print(f'\nIoU between our boxes and the disease boxes they match (validation X-rays, {first.name}):'); show(pd.DataFrame(st))
        orc = oracle_boxes(val_recs, run.teeth, run.a_val)
        choices = [('tooth boxes', {}), ('median adapter', dict(adapter=ADAPTER_A))]
        choices += [(lab, dict(refine=bv)) for lab, bv in learned.items()]
        choices.append(('annotated boxes (oracle)', dict(oracle=orc)))
        an = []
        for lab, kw in choices:
            r = dentex_eval(val_recs, make_preds(run, 'tooth', run.a_val, pv0, conf_pow=0.5, **kw), run.a_val)['diagnosis']
            an.append(dict(boxes=lab, AP=round(r['AP'], 2), AP50=round(r['AP50'], 2), AP75=round(r['AP75'], 2)))
        print('Same scores, different boxes (validation; the oracle row is analysis only):'); show(pd.DataFrame(an))

    # efficiency per X-ray: our pipeline = tooth detector + classifier on ~28 teeth, vs the plain detector
    with run.stage('efficiency_A'):
        tooth_cost = yolo_cost(run, run.tooth_weights, run.cfg.tooth_model)
        dis_cost = yolo_cost(run, run.dis_weights_a)
        sd0 = run.cfg.seeds_a[0]
        effs = {v: efficiency(outs[(v, sd0)]) for v in run.cfg.variants_a if (v, sd0) in outs}
        add = lambda *xs: sum(xs) if all(x is not None for x in xs) else None
        K = ('params_M', 'GFLOPs', 'ms_per_xray')
        rows = [dict(component=f"tooth detector {run.cfg.tooth_model}", **{k: tooth_cost.get(k) for k in K})]
        for v, e in effs.items():
            c = dict(params_M=e.get('params_M'), GFLOPs=e.get('GFLOPs_per_xray'), ms_per_xray=e.get('ms_per_xray'))
            rows.append(dict(component=f'{NAMES.get(v, v)} classifier ({e.get("teeth", 28)} teeth)', **c))
            rows.append(dict(component=f'  = whole pipeline with {NAMES.get(v, v)}', **{k: add(tooth_cost.get(k), c[k]) for k in K}))
            if run.cfg.fusion and dis_cost:
                rows.append(dict(component=f'  = {NAMES.get(v, v)}{FUSED}',
                                 **{k: add(tooth_cost.get(k), c[k], dis_cost.get(k)) for k in K}))
                if v == 'single' and run.disbox_a2 is not None:
                    rows.append(dict(component=f'  = {NAMES.get(v, v)}{FUSED_BOTH}',
                                     **{k: add(tooth_cost.get(k), c[k], dis_cost.get(k), dis_cost.get(k)) for k in K}))
        rows.append(dict(component=f"baseline {run.cfg.dis_model} disease detector", **{k: dis_cost.get(k) for k in K}))
        if run.disbox_a2 is not None and dis_cost:
            rows.append(dict(component='  = two of them fused (control)', **{k: add(dis_cost.get(k), dis_cost.get(k)) for k in K}))
        w_hi = run.work / 'weights' / 'disA_r1280.pt'
        hi_cost = yolo_cost(run, w_hi, shape=(640, 1280)) if w_hi.exists() else {}
        if hi_cost:
            rows.append(dict(component=f"{run.cfg.dis_model} at 1280x640 (the sharper YOLO, also the student's size)",
                             **{k: hi_cost.get(k) for k in K}))
            cs = effs.get('single', {})
            cs = dict(params_M=cs.get('params_M'), GFLOPs=cs.get('GFLOPs_per_xray'), ms_per_xray=cs.get('ms_per_xray'))
            if dis_cost and cs['params_M'] is not None:
                rows.append(dict(component=f'  = {OURS_ALL} (no TTA)', **{k: add(
                    tooth_cost.get(k), *[cs[k]] * 3, *[dis_cost.get(k)] * 2, *[hi_cost.get(k)] * 2) for k in K}))
                extra = []     # the round-2 students of other architectures (YOLO26m, YOLO26l)
                for suffix, model in (('_y26', run.cfg.st2_yolo26), ('_y26l', run.cfg.st2_yolo26l)):
                    ws_ = sorted((run.work / 'weights').glob(f'disA_st*_r2t*{suffix}.pt'))
                    c_ = yolo_cost(run, ws_[0], shape=(640, 1280)) if ws_ else {}
                    if c_:
                        rows.append(dict(component=f"{model} at 1280x640 (a round-2 student)",
                                         **{k: c_.get(k) for k in K}))
                        extra.append(c_)
                ws_ = sorted((run.work / 'weights').glob('disA_st*_r3t*_hi.pt'))
                c_ = yolo_cost(run, ws_[0], shape=(768, run.cfg.det_imgsz_xhi)) if ws_ else {}
                if c_:
                    rows.append(dict(component=f"{run.cfg.st3_model} at {run.cfg.det_imgsz_xhi}x768 (the round-3 student)",
                                     **{k: c_.get(k) for k in K}))
                    extra.append(c_)
                if extra:     # upper bound: every member kept (2 classifiers, 3 plain YOLOs, all the students)
                    rows.append(dict(component=f'  = {OURS_FINAL} (no TTA, all members)', **{k: add(
                        tooth_cost.get(k), *[cs[k]] * 2, *[dis_cost.get(k)] * 2, *[hi_cost.get(k)] * 3,
                        *[c_.get(k) for c_ in extra]) for k in K}))
        EFF = pd.DataFrame(rows).round(2)
        EFF.to_csv(run.work / 'efficiency_A.csv', index=False)
    print('\nEfficiency per X-ray on one T4 (fp16, batch 1, detectors at 1024x512 unless marked, model time only; '
          'cropping the teeth adds a few ms on CPU; TTA costs about 2.1x for a YOLO and 5x for a classifier):')
    show(EFF)
    errs = {n: c['error'] for n, c in (('tooth detector', tooth_cost), ('disease detector', dis_cost)) if c.get('error')}
    if errs:
        print('cost measurement problems:', errs)
