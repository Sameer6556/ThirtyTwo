"""Tooth crops for training and for clean evaluation, and the lists of X-rays each model may see."""

import shutil

import pandas as pd

from ..core.boxes import box_targets
from ..core.labels import LABEL_COLS
from ..core.parallel import pmap
from ..core.teeth import build_crops, build_crops_chunk


def write_keys(run, name, keys):
    p = run.key_dir / f'{name}.txt'
    p.write_text('\n'.join(keys) + '\n')
    return str(p)


def train_frame(run, train_keys, eval_keys):
    """the crops a classifier of one split learns from: the first detector's crops of its training X-rays, the clean
    ones of its validation (early stopping) and test X-rays"""
    trs, evs = set(train_keys), set(eval_keys) - set(train_keys)
    return pd.concat([run.man[run.man.image_key.isin(trs)], run.man_eval[run.man_eval.image_key.isin(evs)]], ignore_index=True)


def train_manifest(run, tag, train_keys, eval_keys):
    if not run.cfg.clean_eval:
        return run.manifest
    p = run.scratch / 'manifests' / f'{tag}.csv'
    p.parent.mkdir(parents=True, exist_ok=True)
    train_frame(run, train_keys, eval_keys).to_csv(p, index=False)
    return p


def _use_rows(run, man):
    """The detected teeth that get scored, as a list and by X-ray."""
    run.rows = man[man.gt_only == 0].to_dict('records')
    run.rows_by_key = {}
    for r in run.rows:
        run.rows_by_key.setdefault(r['image_key'], []).append(r)


def make_crops(run):
    """Tooth crops for training: the first detector's teeth, plus the annotated teeth it missed. Also the offsets from
    each tooth to its annotated disease boxes, which the learned-box heads train on."""
    if not run.manifest.exists():
        with run.stage('crops'):
            rows, next_id = [], 0
            for split in run.keys:
                made, next_id = build_crops(run.sets[split]['images'], run.teeth_train, run.scratch / 'crops', split,
                                            run.cfg.crop_h, run.cfg.crop_w, add_gt_only=split == 'dis_train',
                                            start_id=next_id)
                rows += made
            pd.DataFrame(rows).to_csv(run.manifest, index=False)
    if not (run.work / 'crops.zip').exists():
        with run.stage('zip_crops'):  # one file instead of 30,000
            shutil.make_archive(str(run.work / 'crops'), 'zip', root_dir=str(run.scratch), base_dir='crops')
    run.man = run.man_eval = pd.read_csv(run.manifest)
    if not run.box_targets_path.exists():
        box_targets(run.sets['dis_train']['images'], run.man).to_csv(run.box_targets_path, index=False)
    print(f'crops: {len(run.man)}, with a twin on the other side {(run.man.twin_crop_id >= 0).mean():.1%}, missed by the '
          f'detector {int(run.man.gt_only.sum())}, per disease {run.man[LABEL_COLS].sum().astype(int).tolist()}')
    _use_rows(run, run.man)


def make_clean_crops(run):
    """The same X-rays cropped at the clean tooth detector's boxes. Everything that is scored uses these."""
    if not run.cfg.clean_eval:
        return
    run.manifest_eval = run.scratch / 'crops_e' / 'manifest.csv'
    if not run.manifest_eval.exists():
        with run.stage('crops_clean'):
            # 50 X-rays per task and at most 32 teeth each: 2,000 ids per task, so an id never depends on the others
            tasks = []
            for split in run.keys:
                recs = run.sets[split]['images']
                for i in range(0, len(recs), 50):
                    part = recs[i:i + 50]
                    tasks.append((part, {r['key']: run.teeth.get(r['key'], []) for r in part},
                                  str(run.scratch / 'crops_e'), split, run.cfg.crop_h, run.cfg.crop_w, False,
                                  run.cfg.eval_crop_id0 + len(tasks) * 2_000))
            done = pmap(build_crops_chunk, tasks, workers=run.nproc, chunksize=1)
            pd.DataFrame([row for part in done for row in part]).to_csv(run.manifest_eval, index=False)
    run.man_eval = pd.read_csv(run.manifest_eval)
    _use_rows(run, run.man_eval)
    print(f'clean crops: {len(run.man_eval)} teeth of {run.man_eval.image_key.nunique()} X-rays')
