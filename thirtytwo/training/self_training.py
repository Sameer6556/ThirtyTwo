"""Everything beyond the basic models on one split: the 1280 YOLO, test-time augmentation and self-training.

The teacher is our crop classifier fused with the split's YOLOs, every fusion setting picked on validation X-rays. It
labels the DENTEX X-rays that come without diagnosis labels: boxes above a per-disease threshold for a student YOLO, and
a soft score per tooth and disease for a student classifier. The students start again from COCO / ImageNet weights and
learn from the split's annotated X-rays plus the pseudo-labelled ones (Noisy Student, Xie et al. 2020). The fusion of
teacher and students is the teacher of the next round. Validation and test X-rays are never pseudo-labelled.

Every fusion comes with a control made of the same detectors without our classifiers. Every step is cached in the work
folder and skipped when it is done.
"""

from pathlib import Path

from .classifiers import cls_done, evalc
from .detectors import disease_boxes, ensure_dis_images_hi, train_disease_yolo
from .fusion_search import detector_box_grid, fusion_row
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
    ST2_TAG,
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
from .pseudo_labels import pseudo_labels, pseudo_labels_r2
from .scoring import det_row, model_rows, score_row, val_ap
from .students import finetune_yolo, student_cls, student_yolo


def split_extra_rows(run, tag, seed, tr, va, te, vak, tek, gt_val, gt_test, adapter, picked, cls_dirs, w_y0, w_y1):
    """the 1280 YOLO, TTA rows and the self-training round for one split. picked = this split's {name: {val, test,
    cfg}} with at least 'plain YOLO' and 'crop only'; every new model is added to it. Returns the new table rows."""
    rows = []
    tta, V, T = run.cfg.tta, run.cfg.cls_tta, TTA_SFX
    C, TW, HI = NAMES['single'], NAMES['full'], run.cfg.det_imgsz_hi

    def det(boxes, variant, kind):
        s, picked[variant] = det_row(run, boxes, gt_val, gt_test, va, te, f'{variant}, seed {seed}')
        s.update(seed=seed, variant=variant, kind=kind)
        rows.append(s)

    def cls(out, variant):
        rs, picked[variant] = model_rows(run, out, gt_val, gt_test, va, te, f'{variant}, seed {seed}', adapter)
        for r in rs:
            r.update(seed=seed, variant=variant, kind='ours')
        rows.extend(rs)

    def fuse(names, variant, kind='ours', kinds=None, per_class=False, grid=None):
        """grid: None = classifiers keep their own boxes; detector_box_grid = they may take the detectors' boxes"""
        if kinds is not None:      # members that are missing (no control YOLO, no TwinArch) are left out
            names, kinds = [n for n in names if n in picked], [k for n, k in zip(names, kinds) if n in picked]
        if len(names) >= 2 and all(n in picked for n in names):
            g = grid(kinds) if callable(grid) else grid
            s, picked[variant] = fusion_row(run, [picked[n] for n in names], gt_val, gt_test, va, te,
                                            f'{variant}, seed {seed}', kinds=kinds, per_class=per_class, grid=g)
            s.update(seed=seed, variant=variant, picked=True, kind=kind)
            rows.append(s)

    w_hi = None
    if run.cfg.sharp_yolo:
        try:
            w_hi = train_disease_yolo(run, f'dis{tag}_r1280', tr, va, run.cfg.dis_epochs, imgsz=HI, batch=run.cfg.det_batch_hi)
        except Exception as e:     # the rest (TTA, self-training) goes on with the 1024 YOLOs
            run.st_failed.append(f'{tag} 1280 YOLO')
            print(f'!! the 1280 YOLO of {tag} did not train ({str(e)[:200]}); going on without it.')
    if w_hi is not None:
        det(disease_boxes(run, w_hi, {'val': va, 'test': te}, f'disbox_{tag}_r1280', imgsz=HI)[0], YOLO_HI, 'control')
        fuse(['plain YOLO', YOLO_S1, YOLO_HI], YOLO_TRIO, 'control', kinds=['d', 'd', 'd'])
        fuse([C, 'plain YOLO', YOLO_S1, YOLO_HI], C_TRIO, kinds=['c', 'd', 'd', 'd'])
    if tta:
        det(disease_boxes(run, w_y0, {'val': va, 'test': te}, f'disbox_{tag}_tta', augment=True)[0], 'plain YOLO' + T, 'baseline')
        if w_y1 is not None:
            det(disease_boxes(run, w_y1, {'val': va, 'test': te}, f'disbox_{tag}_s1_tta', augment=True)[0], YOLO_S1 + T, 'control')
            fuse(['plain YOLO' + T, YOLO_S1 + T], YOLO_PAIR + T, 'control')
        if w_hi is not None:
            det(disease_boxes(run, w_hi, {'val': va, 'test': te}, f'disbox_{tag}_r1280_tta', augment=True, imgsz=HI)[0],
                YOLO_HI + T, 'control')
            fuse(['plain YOLO' + T, YOLO_S1 + T, YOLO_HI + T], YOLO_TRIO + T, 'control', kinds=['d', 'd', 'd'])
        cls(evalc(run, cls_dirs['single'], 'single', {'val': vak, 'test': tek}, V), C + T)
        if 'full' in cls_dirs:
            cls(evalc(run, cls_dirs['full'], 'full', {'val': vak, 'test': tek}, V), TW + T)
        fuse([C + T, 'plain YOLO' + T], C + FUSED + T)
        fuse([C + T, 'plain YOLO' + T, YOLO_S1 + T], C + FUSED_BOTH + T)
        fuse([C + T, 'plain YOLO' + T, YOLO_S1 + T, YOLO_HI + T], C_TRIO + T, kinds=['c', 'd', 'd', 'd'])
    if run.cfg.self_train:
        try:
            yolos = [(w, cache, sz, nm) for w, cache, sz, nm in (
                (w_y0, f'disbox_{tag}', None, 'plain YOLO'), (w_y1, f'disbox_{tag}_s1', None, YOLO_S1),
                (w_hi, f'disbox_{tag}_r1280', HI, YOLO_HI)) if w is not None]
            r1 = self_train_rows(run, tag, seed, tr, va, te, vak, tek, gt_val, adapter, picked, cls_dirs, yolos, det, cls, fuse)
        except Exception as e:      # keep the TTA rows and everything else of this split
            import traceback
            traceback.print_exc()
            run.st_failed.append(tag)
            r1 = None
            print(f'!! self-training on {tag} failed ({str(e)[:300]}). The rest of the run goes on.')
        if r1 is not None and run.cfg.later_rounds:
            try:
                rows.extend(later_rounds(run, tag, seed, tr, va, te, vak, tek, gt_val, gt_test, adapter, picked, cls_dirs,
                                     yolos, r1, det, cls, fuse))
            except Exception as e:  # keep the round-1 rows of this split
                import traceback
                traceback.print_exc()
                run.st_failed.append(f'{tag} rounds 2 and 3')
                print(f'!! rounds 2 and 3 of {tag} failed ({str(e)[:300]}). The rest of the run goes on.')
    return rows


def self_train_rows(run, tag, seed, tr, va, te, vak, tek, gt_val, adapter, picked, cls_dirs, yolos, det, cls, fuse):
    """teacher -> pseudo labels -> student YOLO and student classifier for one split, plus the fused rows"""
    tta, V, C, TW, T = run.cfg.tta, run.cfg.cls_tta, NAMES['single'], NAMES['full'], TTA_SFX
    S = T if tta else ''
    sz = run.cfg.det_imgsz_hi if any(s == run.cfg.det_imgsz_hi for _, _, s, _ in yolos) else run.cfg.det_imgsz
    pseudo = pseudo_labels(run, tag, picked[C + S], [picked[nm + S] for *_, nm in yolos], cls_dirs['single'],
                           [(w, cache, s) for w, cache, s, _ in yolos], gt_val, tr, va, adapter, tta)
    w_sy = student_yolo(run, tag, tr, va, pseudo, sz)
    det(disease_boxes(run, w_sy, {'val': va, 'test': te}, f'disbox_{Path(w_sy).stem}', imgsz=sz)[0], ST_YOLO, 'ours')
    sc = student_cls(run, tag, seed, tr, vak, tek, pseudo)
    if sc is not None:
        cls(evalc(run, sc, 'single', {'val': vak, 'test': tek}), ST_CLS)
    if tta:
        det(disease_boxes(run, w_sy, {'val': va, 'test': te}, f'disbox_{Path(w_sy).stem}_tta', augment=True, imgsz=sz)[0],
            ST_YOLO + T, 'ours')
        if sc is not None:
            cls(evalc(run, sc, 'single', {'val': vak, 'test': tek}, V), ST_CLS + T)
    for x in ([''] + ([T] if tta else [])):
        fuse([ST_CLS + x, ST_YOLO + x], ST_PAIR + x)
        fuse(['plain YOLO' + x, YOLO_S1 + x, YOLO_HI + x, ST_YOLO + x], DET_ALL + x, 'control',
             kinds=['d', 'd', 'd', 'ds'])
        members = [C + x, TW + x, ST_CLS + x, 'plain YOLO' + x, YOLO_S1 + x, YOLO_HI + x, ST_YOLO + x]
        kinds = ['c', 'c?', 'cs', 'd', 'd', 'd', 'ds']     # TwinArch may be left out (validation decides)
        fuse(members, OURS_ALL + x, kinds=kinds)
        fuse(members, OURS_ALL_PC + x, kinds=kinds, per_class=True)
    return dict(pseudo=pseudo, w_sy=w_sy, sc=sc, sz=sz)


def later_rounds(run, tag, seed, tr, va, te, vak, tek, gt_val, gt_test, adapter, picked, cls_dirs, yolos, r1, det, cls, fuse):
    """Rounds 2 and 3 on one split:
     1. fusions in which our classifiers may sit on the detectors' boxes (detector_box_grid): with every round-1 member,
        and with the selected ones (this one, with TTA, is the round-2 teacher), each next to its detector-only control
     2. round 2: the teacher labels the pool again and YOLO students learn from it (YOLO11m and YOLO26m at 1280); their
        fusion with our classifiers is the round-3 teacher
     3. round 3: that teacher labels the pool again and a YOLO26m student learns at a higher resolution (1536, from a
        second, sharper export of the X-rays)
     4. the final fusion of our classifiers and all the YOLOs (the plain ones only if validation wants them), next to the
        same YOLOs fused without our classifiers
    Two more ideas were tried on split 0 and are off: fine-tuning the students on the annotated X-rays (-0.6 to -1.8 AP)
    and a round-2 classifier student (-2.0 AP). Where they exist they are still reported, but never enter a fusion.
    Returns the headline row: of the round-1, round-2 and final fusions, with and without TTA, the one with the best
    validation AP."""
    tta, V, T = run.cfg.tta, run.cfg.cls_tta, TTA_SFX
    C, TW = NAMES['single'], NAMES['full']
    sz, szx = r1['sz'], run.cfg.det_imgsz_xhi
    modes = [''] + ([T] if tta else [])
    xt = T if tta else ''
    FT = bool(run.cfg.finetune_students)

    def det_both(w, name, imgsz, hires=False):
        stem = Path(w).stem
        for x, aug in (('', False), (T, True)) if tta else (('', False),):
            cache = f'disbox_{stem}' + ('_tta' if aug else '')
            kw = {}
            if hires and not (run.work / f'{cache}_validator.pkl').exists():
                kw = dict(meta=ensure_dis_images_hi(run), root=run.dis_root_hi)
            det(disease_boxes(run, w, {'val': va, 'test': te}, cache, augment=aug, imgsz=imgsz, **kw)[0], name + x, 'ours')

    def ft_rows(w, name):
        """the student fine-tuned on the annotated X-rays: trained only with FINETUNE_STUDENTS, otherwise reported
        where an earlier version made it (cached boxes, no GPU work)"""
        wf = run.work / 'weights' / f'{Path(w).stem}_ft.pt'
        if FT:
            wf = finetune_yolo(run, w, tr, va, sz)
        if Path(wf).exists():
            det_both(wf, name, sz)
        return wf

    def better(a, b):
        """of a fine-tuned student (a) and the student itself (b): the one with the better validation AP, or always
        the student itself when fine-tunes are off"""
        if not FT or a not in picked or b not in picked:
            return b if (b in picked or not FT) else a
        return a if val_ap(run, gt_val, picked[a]['val'], va) > val_ap(run, gt_val, picked[b]['val'], va) else b

    def students_on(names, kinds, x):
        """the members of a fusion that exist on this split, with their kinds"""
        keep = [(n, k) for n, k in zip(names, kinds) if n in picked]
        return [n for n, _ in keep], [k for _, k in keep]

    w_ft = ft_rows(r1['w_sy'], ST_FT)
    st1 = {x: better(ST_FT + x, ST_YOLO + x) for x in modes}
    # where each member's scores on the pool come from (for the round-2 and round-3 teachers)
    src = {}
    def add_src(name, **kw):
        for x in modes:
            src[name + x] = kw
    add_src(C, kind='cls', out=cls_dirs['single'])
    add_src(ST_CLS, kind='cls', out=r1['sc'])
    for w, cache, s_, nm in yolos:
        add_src(nm, kind='det', w=w, cache=cache, imgsz=s_)
    add_src(ST_YOLO, kind='det', w=r1['w_sy'], cache=f"disbox_{Path(r1['w_sy']).stem}", imgsz=sz)
    add_src(ST_FT, kind='det', w=w_ft, cache=f'disbox_{Path(w_ft).stem}', imgsz=sz)
    # 1. fusions with detector boxes allowed
    yn = [nm for *_, nm in yolos]          # this split's plain YOLOs (seed 0, seed 1, 1280)
    for x in modes:
        fuse([C + x, TW + x, ST_CLS + x] + [n + x for n in yn] + [ST_YOLO + x], OURS_ALL_DB + x,
             kinds=['c', 'c?', 'cs'] + ['d'] * len(yn) + ['ds'], grid=detector_box_grid)
        r1m, r1k = [C + x, ST_CLS + x] + [n + x for n in yn] + [st1[x]], ['c', 'cs'] + ['d'] * len(yn) + ['ds']
        fuse(r1m, R1_OURS + x, kinds=r1k, grid=detector_box_grid)
        fuse(r1m[2:], R1_DET + x, 'control', kinds=r1k[2:], grid=detector_box_grid)
    # 2. round 2, taught by the round-1 fusion (with TTA when TTA is on)
    names, kinds = students_on([C + xt, ST_CLS + xt] + [n + xt for n in yn] + [st1[xt]],
                               ['c', 'cs'] + ['d'] * len(yn) + ['ds'], xt)
    pseudo2 = pseudo_labels_r2(run, tag, names, kinds, src, picked, gt_val, tr, va, adapter, tta, rnd=2)
    r2 = []                                 # (name, weights) of the round-2 YOLO students
    if run.cfg.st2_yolo11:
        w2 = student_yolo(run, tag, tr, va, pseudo2, sz)
        det_both(w2, ST2_YOLO, sz)
        ft_rows(w2, ST2_FT)
        r2.append((ST2_YOLO, w2))           # fine-tuned students never enter a fusion (see above)
    for model, suffix, name, ftname in ((run.cfg.st2_yolo26, '_y26', ST2_Y26, ST2_Y26_FT),
                                        (run.cfg.st2_yolo26l, '_y26l', ST2_Y26L, None)):
        if not model:
            continue
        try:
            w_ = student_yolo(run, tag, tr, va, pseudo2, sz, model=model, suffix=suffix)
            det_both(w_, name, sz)
            if ftname:
                ft_rows(w_, ftname)
            r2.append((name, w_))
        except Exception as e:
            import traceback
            traceback.print_exc()
            run.st_failed.append(f'{tag} {model}')
            print(f'!! the {model} student of {tag} failed ({str(e)[:200]}); going on without it.')
    for name, w_ in r2:
        add_src(name, kind='det', w=w_, cache=f'disbox_{Path(w_).stem}', imgsz=sz)
    # the round-2 classifier student: trained only with ST2_CLS, otherwise reported where it exists
    out2 = run.work / 'cls' / f'{ST2_TAG}_{tag}_single_st_{pseudo2["sig"]}'
    sc2 = (student_cls(run, tag, seed, tr, vak, tek, pseudo2, stag=ST2_TAG)
           if run.cfg.st2_cls or cls_done(out2, {'val': vak, 'test': tek}) else None)
    if sc2 is not None:
        cls(evalc(run, sc2, 'single', {'val': vak, 'test': tek}), ST2_CLS)
        if tta:
            cls(evalc(run, sc2, 'single', {'val': vak, 'test': tek}, V), ST2_CLS + T)
    c2 = [ST2_CLS] if run.cfg.st2_cls else []
    # the round-2 fusion (the round-3 teacher) and its control. The plain YOLOs are optional: the self-trained ones
    # are 4-9 AP stronger and may only dilute the fusion (on split 0 the six-YOLO fusion with TTA was below its best
    # member); validation decides
    def fusion_members(x, extra=()):
        studs = [st1[x]] + [n + x for n, _ in r2] + [n + x for n in extra]
        fm = [C + x, ST_CLS + x] + [c + x for c in c2] + [n + x for n in yn] + studs
        fk = ['c', 'cs'] + ['cs'] * len(c2) + ['d?'] * len(yn) + ['ds'] * len(studs)
        return fm, fk, 2 + len(c2)
    for x in modes:
        fm, fk, k = fusion_members(x)
        fuse(fm, R2_OURS + x, kinds=fk, grid=detector_box_grid)
        fuse(fm[k:], R2_DET + x, 'control', kinds=fk[k:], grid=detector_box_grid)
    # 3. round 3: a YOLO26m student at a higher resolution, taught by the round-2 fusion (with TTA)
    r3 = []
    if run.cfg.st3 and R2_OURS + xt in picked:
        try:
            fm, fk, _ = fusion_members(xt)
            names, kinds = students_on(fm, fk, xt)
            pseudo3 = pseudo_labels_r2(run, tag, names, kinds, src, picked, gt_val, tr, va, adapter, tta, rnd=3)
            w3 = student_yolo(run, tag, tr, va, pseudo3, szx, model=run.cfg.st3_model, suffix='_hi', hires=True)
            det_both(w3, ST3_YOLO, szx, hires=True)
            r3.append(ST3_YOLO)
        except Exception as e:
            import traceback
            traceback.print_exc()
            run.st_failed.append(f'{tag} round 3')
            print(f'!! round 3 of {tag} failed ({str(e)[:200]}); going on without it.')
    # 4. the final fusion and its detector-only control
    if r3:
        for x in modes:
            fm, fk, k = fusion_members(x, r3)
            fuse(fm, OURS_FINAL + x, kinds=fk, grid=detector_box_grid)
            fuse(fm[k:], DET_FINAL + x, 'control', kinds=fk[k:], grid=detector_box_grid)
    cand = list(dict.fromkeys(n for b in (OURS_FINAL, R2_OURS, R1_OURS) for n in (b, b + xt) if n in picked))
    if not cand:
        return []
    vap = {n: val_ap(run, gt_val, picked[n]['val'], va) for n in cand}
    ch = max(cand, key=lambda n: vap[n])
    picked[OURS_BEST] = picked[ch]
    s = score_row(run, gt_test, picked[ch]['test'], te, f'{OURS_BEST}, seed {seed}')
    rnd = 'round 3' if ch.startswith(OURS_FINAL) else 'round 2' if ch.startswith(R2_OURS) else 'round 1'
    s.update(seed=seed, variant=OURS_BEST, picked=True, kind='ours', boxes='fused', val_diag_AP=round(vap[ch], 2),
             chosen=rnd + (', with TTA' if ch.endswith(T) else ', no TTA'))
    return [s]
