"""The self-training pool: DENTEX X-rays without diagnosis labels, minus copies of annotated ones."""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.dentex import safe_extract
from ..core.images import thumb_file
from ..core.parallel import pmap
from ..core.pool import POOL_EXPECTED, POOL_TAGS, export_pool_image, find_pool, pool_tag
from ..core.similarity import rms_nearest
from ..core.teeth import build_crops_chunk, teeth_from_yolo
from .data import hf_get
from .detectors import ensure_dis_images, yolo_boxes


def pool_sources(run):
    """{subset: image paths}: from the DENTEX folders this session already has, the rest from training_data.zip
    (an attached copy, else Hugging Face; ~11 GB, about a minute on Kaggle)"""
    (run.raw / 'pool').mkdir(parents=True, exist_ok=True)
    roots = [Path(run.raw_x), run.raw / 'pool']
    found = find_pool(roots)
    missing = [t for t in POOL_TAGS if not found.get(t)]
    if missing:
        with run.stage('pool_download'):
            zips = [q for q in run.find_inputs('training_data.zip') if os.path.isfile(q)]
            z = zips[0] if zips else hf_get(run, 'DENTEX/training_data.zip')
            n = safe_extract(z, run.raw / 'pool', skip=(), keep=lambda name: pool_tag(name) in missing)
            print(f'extracted {n} files of {missing} from {z}')
            if not zips:
                os.remove(z)
        found = find_pool(roots)
    for t in POOL_TAGS:
        n = len(found.get(t, []))
        print(f'   pool {t}: {n} X-rays' + ('' if n == POOL_EXPECTED[t] else f' (DENTEX has {POOL_EXPECTED[t]})'))
    return found


def ensure_pool(run):
    """the pool X-rays of this session as resized jpgs (made like the annotated ones). The first time, copies of
    annotated X-rays (any split) and repeats inside the pool are removed, and the list is saved."""
    if run.pool_meta is not None:
        return run.pool
    if run.pool is not None and all(Path(r['src']).exists() for r in run.pool):
        cand = run.pool
    else:
        found = pool_sources(run)
        cand = [dict(key=f'pool_{t}/{Path(p).stem}', tag=t, src=p) for t in POOL_TAGS for p in found.get(t, [])]
        if run.pool is not None:    # new session: same pool as before, files found again
            where = {c['key']: c['src'] for c in cand}
            lost = [r['key'] for r in run.pool if r['key'] not in where]
            assert not lost, f'{len(lost)} pool X-rays of the earlier run are missing now, e.g. {lost[:3]}'
            for r in run.pool:
                r['src'] = where[r['key']]
            cand = run.pool
    with run.stage('pool_images'):
        tasks = [(r['src'], str(run.pool_root / 'images' / 'all' / (r['key'].replace('/', '__') + '.jpg')),
                  run.cfg.long_side) for r in cand]
        res = pmap(export_pool_image, tasks, workers=run.nproc)
        bad = [r['src'] for r, x in zip(cand, res) if x is None]
        if bad:
            print(f'!! {len(bad)} pool files are not readable images and are skipped, e.g. {bad[:3]}')
        ok = [i for i, x in enumerate(res) if x is not None]
        assert ok, 'no readable pool X-rays found'
        cand, tasks, res = [cand[i] for i in ok], [tasks[i] for i in ok], [res[i] for i in ok]
        for r, t, (w, h, s, _) in zip(cand, tasks, res):
            r.update(w=int(w), h=int(h), scale=float(s), jpg=t[1])
        if run.pool is None:
            dm = ensure_dis_images(run)
            lab = sorted(dm)
            th_lab = pmap(thumb_file, [dm[k][3] for k in lab], workers=run.nproc)
            th_pool = [x[3] for x in res]
            d_lab, j_lab = rms_nearest(th_pool, th_lab)
            d_in, j_in = rms_nearest(th_pool)
            # 0.17 = thumbnail correlation above 0.985 = the same X-ray (saved twice ~0.05, other X-rays > 0.3)
            same = run.cfg.dup_hard
            copy_lab, copy_in = d_lab < same, (d_in < same) & ~(d_lab < same)
            print(f'pool: {len(cand)} X-rays, {int(copy_lab.sum())} are copies of annotated X-rays and '
                  f'{int(copy_in.sum())} repeat another pool X-ray: both removed')
            for i in np.flatnonzero(copy_lab)[:10]:
                print(f'   {cand[i]["key"]} = {lab[j_lab[i]]} (difference {d_lab[i]:.3f})')
            q = np.percentile(d_lab, [0, 1, 5, 50]) if len(d_lab) else [np.nan] * 4
            print('   difference to the closest annotated X-ray (copies < %.2f): min %.3f, 1%% %.3f, 5%% %.3f, median %.3f'
                  % ((same,) + tuple(q)))
            run.pool = [r for r, a, b in zip(cand, copy_lab, copy_in) if not (a or b)]
            run.pool_path.write_bytes(pickle.dumps(run.pool))
        (run.pool_root / 'labels' / 'all').mkdir(parents=True, exist_ok=True)
        for r in run.pool:
            (run.pool_root / 'labels' / 'all' / (r['key'].replace('/', '__') + '.txt')).touch()
        run.pool_meta = {r['key']: (r['w'], r['h'], r['scale'], r['jpg']) for r in run.pool}
        # how close does any pool X-ray come to an annotated one? (copies were removed above)
        if run.audit is not None and len(run.audit.get('th_ann', [])):
            at = {c['key']: x[3] for c, x in zip(cand, res)}
            thp = np.stack([at[r['key']] for r in run.pool if r['key'] in at])
            dmin, jmin = rms_nearest(thp, run.audit['th_ann'])
            soft = [(r['key'], run.ann_keys[j], d) for r, d, j in zip([r for r in run.pool if r['key'] in at], dmin, jmin)
                    if d < run.cfg.dup_soft]
            print(f'pool check: the pool X-ray closest to a diagnosis X-ray is at {dmin.min():.3f} '
                  f'(copies < {run.cfg.dup_hard}); {len(soft)} pool X-rays are closer than {run.cfg.dup_soft}'
                  + ''.join(f'\n   {a} ~ {b} ({d:.3f})' for a, b, d in sorted(soft, key=lambda t: t[2])[:10]))
    print('pool X-rays:', len(run.pool), {t: sum(r['tag'] == t for r in run.pool) for t in POOL_TAGS})
    return run.pool


def ensure_pool_hi(run):
    """the pool X-rays exported a second time with the long side at DET_IMGSZ_XHI (high-resolution student)"""
    if run.pool_meta_hi is not None:
        return run.pool_meta_hi
    ensure_pool(run)
    with run.stage('pool_images_hi'):
        tasks = [(r['src'], str(run.pool_root_hi / 'images' / 'all' / (r['key'].replace('/', '__') + '.jpg')),
                  run.cfg.det_imgsz_xhi) for r in run.pool]
        res = pmap(export_pool_image, tasks, workers=run.nproc)
        run.pool_meta_hi = {r['key']: (x[0], x[1], x[2], t[1]) for r, t, x in zip(run.pool, tasks, res) if x is not None}
        (run.pool_root_hi / 'labels' / 'all').mkdir(parents=True, exist_ok=True)
        for k in run.pool_meta_hi:
            (run.pool_root_hi / 'labels' / 'all' / (k.replace('/', '__') + '.txt')).touch()
    return run.pool_meta_hi


def pool_keys(run):
    return [r['key'] for r in (run.pool if run.pool is not None else ensure_pool(run))]


def pool_teeth(run):
    """tooth detector boxes on the pool (same settings as on the annotated X-rays)"""
    if run.pool_teeth_path.exists():
        return pickle.loads(run.pool_teeth_path.read_bytes())
    ensure_pool(run)
    with run.stage('pool_tooth_inference'):
        keys = pool_keys(run)
        raw = yolo_boxes(run, run.tooth_weights, keys, conf=0.10, iou=0.5, agnostic=True, max_det=64, arch_name=run.cfg.tooth_model,
                         meta=run.pool_meta)
        teeth = {k: teeth_from_yolo(*raw[k]) for k in keys}
        run.pool_teeth_path.write_bytes(pickle.dumps(teeth))
    nt = [len(v) for v in teeth.values()]
    print(f'pool teeth per X-ray: mean {np.mean(nt):.1f}, min {min(nt)}, max {max(nt)}')
    return teeth


def pool_manifest(run, make_crops=True):
    """tooth crops of the pool (from the full-resolution X-rays, like the annotated ones). Crop ids do not depend on
    how the work is split, so predictions saved in an earlier session still match."""
    man_scr = run.pool_crops / 'manifest.csv'
    if man_scr.exists():
        return pd.read_csv(man_scr)
    if not make_crops and run.pool_manifest_path.exists():
        return pd.read_csv(run.pool_manifest_path)
    teeth = pool_teeth(run)
    ensure_pool(run)
    with run.stage('pool_crops'):
        recs = [dict(key=r['key'], path=r['src'], anns=[]) for r in run.pool]
        CH = 100   # X-rays per task; at most 32 teeth each, so 10000 ids per task are enough
        tasks = [(recs[i:i + CH], {r['key']: teeth.get(r['key'], []) for r in recs[i:i + CH]}, str(run.pool_crops), 'pool',
                  run.cfg.crop_h, run.cfg.crop_w, False, 10_000_000 + (i // CH) * 10_000) for i in range(0, len(recs), CH)]
        rows = [x for part in pmap(build_crops_chunk, tasks, workers=run.nproc, chunksize=1) for x in part]
        man = pd.DataFrame(rows)
        if run.pool_manifest_path.exists():
            old = pd.read_csv(run.pool_manifest_path)
            assert old.crop_id.tolist() == man.crop_id.tolist() and old.image_key.tolist() == man.image_key.tolist(), \
                'pool crops differ from the earlier run'
        else:
            man.to_csv(run.pool_manifest_path, index=False)
        man.to_csv(man_scr, index=False)
    print(f'pool crops: {len(man)} teeth of {man.image_key.nunique()} X-rays')
    return man
