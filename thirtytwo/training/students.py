"""Students: models trained on the annotated X-rays plus the pseudo-labelled pool."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.labels import LABEL_COLS
from ..core.yolo_data import yolo_label_lines
from .classifiers import cls_done, run_cls
from .crops import train_frame, write_keys
from .detectors import ensure_dis_images, ensure_dis_images_hi, train_disease_yolo
from .pool import ensure_pool, ensure_pool_hi, pool_keys, pool_manifest
from .session import link


def student_yolo(run, tag, tr, va, pseudo, imgsz, model=None, suffix='', hires=False):
    """YOLO trained from COCO weights on the annotated X-rays of the split (listed ST_LAB_REPEAT times) and the
    pseudo-labelled pool. model / suffix: another architecture (YOLO26m) and its file-name suffix.
    hires: the X-rays come from the higher-resolution export (labels are relative, so they are the same)."""
    name = f'dis{tag}_st{imgsz}_{pseudo["sig"]}{suffix}'
    if (run.work / 'weights' / f'{name}.pt').exists():
        return run.work / 'weights' / f'{name}.pt'
    dm = ensure_dis_images_hi(run) if hires else ensure_dis_images(run)
    ensure_pool(run)
    pm = ensure_pool_hi(run) if hires else run.pool_meta
    root = run.scratch / ('yolo_st_hi' if hires else 'yolo_st') / tag
    shutil.rmtree(root, ignore_errors=True)
    (root / 'images').mkdir(parents=True)
    (root / 'labels').mkdir()
    lines = []
    for rep_i in range(run.cfg.st_lab_repeat):
        for k in tr:
            safe = k.replace('/', '__')
            img = root / 'images' / f'L{rep_i}__{safe}.jpg'
            link(dm[k][3], img)
            shutil.copy(run.dis_root / 'labels' / 'all' / f'{safe}.txt', root / 'labels' / f'L{rep_i}__{safe}.txt')
            lines.append(str(img))
    n_box = 0
    for k in pool_keys(run):
        if k not in pm:
            continue
        safe = k.replace('/', '__')
        img = root / 'images' / f'P__{safe}.jpg'
        link(pm[k][3], img)
        W, H = pm[k][:2]
        ll = yolo_label_lines([b[:5] for b in pseudo['boxes'].get(k, [])], W, H)
        (root / 'labels' / f'P__{safe}.txt').write_text('\n'.join(ll))
        n_box += len(ll)
        lines.append(str(img))
    (root / 'train.txt').write_text('\n'.join(lines) + '\n')
    print(f'student YOLO data: {len(tr)} annotated X-rays x{run.cfg.st_lab_repeat} + {len(pool_keys(run))} '
          f'pseudo-labelled ({n_box} boxes), {imgsz} px')
    # the baseline turns mosaic off for its last 10 of 80 epochs and warms up for ~100 steps; an epoch here is ~8x
    # longer, so 1 warm-up epoch and mosaic off for the last 1/8 of the epochs
    cm = max(1, round(run.cfg.st_yolo_epochs / 8))
    b = (run.cfg.det_batch_xhi if imgsz > run.cfg.det_imgsz_hi else
         run.cfg.det_batch_hi if imgsz > run.cfg.det_imgsz else run.cfg.det_batch)
    return train_disease_yolo(run, name, None, va, run.cfg.st_yolo_epochs, seed=0, train_txt=root / 'train.txt',
                              extra=dict(close_mosaic=cm, warmup_epochs=1), imgsz=imgsz, model=model, batch=b,
                              hires=hires)


def finetune_yolo(run, w, tr, va, imgsz):
    """a trained student YOLO, trained a little more on the annotated X-rays only, at a low learning rate (the last
    step of a self-training round in ASTOD, Vandeghen et al. 2022, and in the SIIM-COVID-19 1st-place solution).
    The checkpoint with the best validation fitness is kept, as for every YOLO here."""
    return train_disease_yolo(run, f'{Path(w).stem}_ft', tr, va, run.cfg.ft_epochs, seed=0, model=w, imgsz=imgsz,
                              batch=run.cfg.det_batch_hi if imgsz > run.cfg.det_imgsz else run.cfg.det_batch,
                              extra=dict(optimizer='AdamW', lr0=run.cfg.ft_lr, warmup_epochs=0,
                                         close_mosaic=run.cfg.ft_close_mosaic))


def student_cls(run, tag, seed, tr, vak, tek, pseudo, stag=None):
    """crop classifier trained from ImageNet weights on the annotated teeth of the split (weight 1) and the pool's
    teeth with the teacher's soft labels (weight ST_PSEUDO_W)"""
    out = run.work / 'cls' / f'{stag or run.cfg.st_tag}_{tag}_single_st_{pseudo["sig"]}'
    preds = {'val': vak, 'test': tek}
    if cls_done(out, preds):
        return out
    pool = pool_manifest(run).copy()
    S = np.array([pseudo['soft'].get(int(c), np.zeros(4)) for c in pool.crop_id])
    for i, c in enumerate(LABEL_COLS):
        pool[c] = S[:, i]
    pool['w'] = run.cfg.st_pseudo_w
    ev = [k for f in (vak, tek) for k in Path(f).read_text().split()]
    lab = train_frame(run, tr, ev)
    lab['w'] = 1.0
    mp = run.scratch / 'st' / f'{tag}_manifest.csv'
    mp.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([lab, pool], ignore_index=True).to_csv(mp, index=False)
    trk_st = write_keys(run, f'{tag}_train_st', list(tr) + pool_keys(run))
    return run_cls(run, 'single', trk_st, vak, preds, out, seed=seed, extra=['--pool-ratio', run.cfg.st_pool_ratio],
                   manifest=mp)
