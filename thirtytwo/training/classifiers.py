"""Training the tooth classifiers in their own processes, and reading their scores and learned boxes."""

import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .crops import write_keys


def cls_done(out, preds):
    out = Path(out)
    return (out / 'log.json').exists() and all((out / f'pred_{n}.csv').exists() for n in preds)


def launcher(run):
    """the command that starts the training script: one process, or one per GPU"""
    ddp = ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={run.ngpu}'] if run.ngpu > 1 else []
    return [sys.executable, *ddp, '-m', 'thirtytwo.twinarch.train']


def model_args(run, variant):
    """the arguments training and prediction share"""
    c = run.cfg
    return ['--variant', variant, '--backbone', c.cls_backbone, '--img-bs', c.cls_img_bs, '--crop-h', c.crop_h,
            '--crop-w', c.crop_w, '--box-src', c.box_src, '--workers', 2, *shlex.split(c.cls_extra)]


def run_cls(run, variant, train_k, val_k, preds, out, seed=0, epochs=None, extra=(), retries=1, manifest=None):
    """train one classifier; returns its folder, or None if it failed twice (the rest of the run goes on)"""
    out = Path(out)
    done = lambda: cls_done(out, preds)
    if done():
        print('already trained:', out)
        return out
    cmd = [*launcher(run), *model_args(run, variant), '--manifest', manifest or run.manifest, '--train-keys', train_k,
           '--val-keys', val_k, '--pred-keys', *(f'{n}={p}' for n, p in preds.items()),
           '--epochs', epochs or run.cfg.cls_epochs, '--seed', seed, '--out', out,
           '--box-targets', run.box_targets_path, *extra]
    for attempt in range(1 + retries):
        run.sh(cmd)
        if done():
            return out
        print(f'!! {out.name} did not finish (attempt {attempt + 1}), scroll up for the error'
              + ('. Retrying once.' if attempt < retries else '. Skipping it, the rest of the run goes on.'))
    run.failed.append(out.name)
    return None


def cls_predict(run, src, variant, keysets, dest, tta, manifest=None):
    """scores of an already trained classifier (src/best.pt) on {name: key file}, averaged over `tta` fixed views"""
    dest = Path(dest)
    if cls_done(dest, keysets):
        return dest
    if not (Path(src) / 'best.pt').exists():
        raise RuntimeError(f'{Path(src) / "best.pt"} is missing: resume from a run that has the trained classifiers')
    run.sh([*launcher(run), *model_args(run, variant), '--predict-only', '--weights', Path(src) / 'best.pt',
            '--manifest', manifest or run.manifest, '--pred-keys', *(f'{n}={p}' for n, p in keysets.items()),
            '--out', dest, '--tta', tta])
    if not cls_done(dest, keysets):
        raise RuntimeError(f'{dest.name}: classifier predictions failed, scroll up for the error')
    return dest


def evalc(run, out, variant, keysets, V=1):
    """a trained classifier's scores on the CLEAN crops of the validation and test X-rays (cropped by the tooth
    detector that never saw a diagnosis X-ray), cached next to its own folder. V = number of TTA views."""
    if out is None:
        return None
    if not run.cfg.clean_eval:
        return out if V == 1 else cls_predict(run, out, variant, keysets, run.work / 'cls' / f'{Path(out).name}_tta{V}', V)
    dest = run.work / 'cls' / (f'{Path(out).name}_E' + (f'_tta{V}' if V > 1 else ''))
    return cls_predict(run, out, variant, keysets, dest, V, manifest=run.manifest_eval)


def pool_cls_dir(run, out, V):
    """where a classifier's scores on the pool are kept"""
    return run.work / 'cls' / f'{Path(out).name}_pool_tta{V}'


def out_dir(run, tag, prot, v, seed):
    return run.work / 'cls' / (f'{tag}_{prot}_{v}' if seed == 0 else f'{tag}_{prot}{seed}_{v}')


BOX_COLS = {'learned, token head': 'b', 'learned, map head': 's'}   # column prefixes in pred_*.csv


def load_boxes(out, name, prefix='b'):
    """learned per-disease box offsets written by twinarch/train.py (None if that head was not trained)"""
    d = pd.read_csv(Path(out) / f'pred_{name}.csv')
    cols = [f'{prefix}{k}_{e}' for k in range(4) for e in ('x1', 'y1', 'x2', 'y2')]
    if not all(c in d for c in cols):
        return None
    return {int(c): v.reshape(4, 4) for c, v in zip(d.crop_id, d[cols].values.astype(float))}


def load_probs(run, out, name, keys=None):
    d = pd.read_csv(Path(out) / f'pred_{name}.csv')
    if keys is not None:   # a reused classifier must have scored exactly the teeth of today's crops
        want = {r['crop_id'] for k in keys for r in run.rows_by_key.get(k, [])}
        got = set(d.crop_id.astype(int))
        if want != got:
            raise RuntimeError(f'{Path(out).name}/pred_{name}.csv does not match the current crops '
                               f'({len(got)} vs {len(want)} teeth). Bump CLS_TAG to retrain it.')
    return {int(c): np.array(v, float) for c, v in zip(d.crop_id, d[['p_caries', 'p_deep', 'p_peri', 'p_impacted']].values)}


def smoke_test(run):
    """One epoch on 40 X-rays, so that a broken setup stops the run now and not hours later."""
    out = run.work / 'cls' / f'smoke_{run.cfg.cls_tag}'
    if not run.cfg.smoke_test or (out / 'pred_val.csv').exists():
        return
    with run.stage('smoke_test'):
        train, val = write_keys(run, 'smoke_train', run.a_train[:40]), write_keys(run, 'smoke_val', run.a_val[:10])
        if run_cls(run, 'full', train, val, {'val': val}, out, epochs=1, extra=['--max-images', 40], retries=0) is None:
            raise RuntimeError('the tooth classifier does not train here, see the error above')
