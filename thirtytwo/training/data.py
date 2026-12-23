"""DENTEX: find it or download it, parse it, and split it for protocol A."""

import os
import pickle
import random
import shutil

import numpy as np

from ..core.dentex import discover, safe_extract
from ..core.labels import DIS
from .audit import drop_copies

REPO = 'ibrahimhamamci/DENTEX'
FILES = [
    'DENTEX/training_data.zip',
    'DENTEX/validation_data.zip',
    'DENTEX/test_data.zip',
    'DENTEX/validation_triple.json',
]
POOL_ONLY = ('unlabel', '/quadrant/')  # X-rays that only self-training uses


def hf_get(run, name):
    """One file of the DENTEX dataset from Hugging Face. HF_TOKEN is used if it is set."""
    from huggingface_hub import hf_hub_download

    run.raw.mkdir(parents=True, exist_ok=True)
    print(f'downloading {name}, free disk {shutil.disk_usage(run.raw).free / 1e9:.0f} GB', flush=True)
    token = os.environ.get('HF_TOKEN')
    return hf_hub_download(REPO, name, repo_type='dataset', local_dir=str(run.raw / 'dl'), token=token)


def find_dentex(run):
    """Use the folder given with --data, else zips in the input folders, else download DENTEX (about 11 GB)."""
    if run.data_given or (run.raw / '.done').exists():
        return
    skip = () if run.cfg.self_train else POOL_ONLY
    zips = [z for f in FILES if f.endswith('.zip') for z in run.find_inputs(f.split('/')[-1])[:1]]
    zips = zips or run.find_inputs('dentex_needed.zip')[:1]
    run.raw_x.mkdir(parents=True, exist_ok=True)
    with run.stage('get_dentex'):
        if zips:
            for z in zips:
                print(f'{safe_extract(z, run.raw_x, skip=skip)} files from {z}', flush=True)
            for js in run.find_inputs('validation_triple.json')[:1]:
                shutil.copy(js, run.raw_x)
        else:
            for name in FILES:
                path = hf_get(run, name)
                if path.endswith('.zip'):
                    print(f'{safe_extract(path, run.raw_x, skip=skip)} files from {name}', flush=True)
                    os.remove(path)
                else:
                    shutil.copy(path, run.raw_x)
        (run.raw / '.done').touch()


def _labels(sets):
    return {k: [(r['key'], r['anns']) for r in v['images']] for k, v in sets.items() if k != 'dis_test'}


def load_records(run):
    """Parse the annotations. A resumed run has to see the same X-rays and labels as the run it continues, otherwise
    the saved scores would belong to other teeth."""
    sets = discover(run.raw_x)
    for name in ('dis_train', 'dis_val'):
        if name not in sets:
            raise FileNotFoundError(f'DENTEX {name} not found in {run.raw_x}')
    if 'enum' not in sets:
        print('!! the enumeration X-rays are missing: no tooth detector can be trained')
        run.cfg.clean_eval = run.cfg.clean_eval and run.tooth_clean_weights.exists()
    # The 250 released test labels use another, treatment-style label set without deep caries. The organisers never
    # published a mapping (their GitHub issue #8), so these labels are kept out of every number.
    if 'labelme' in sets.get('dis_test', {}).get('cats', {}).get('c3', {}):
        sets.pop('dis_test')
    if run.records_path.exists():
        if _labels(pickle.loads(run.records_path.read_bytes())) != _labels(sets):
            raise RuntimeError(f'the labels in {run.raw_x} differ from the ones {run.records_path} was made from')
    else:
        run.records_path.write_bytes(pickle.dumps(sets))
    run.sets, run.has_test = sets, 'dis_test' in sets
    run.keys = {k: [r['key'] for r in sets[k]['images']] for k in ('dis_train', 'dis_val', 'dis_test') if k in sets}
    for name, s in sets.items():
        boxes = [a for r in s['images'] for a in r['anns']]
        line = f'{name:10s} {len(s["images"]):4d} X-rays, {len(boxes):6d} boxes'
        if name in run.keys:
            count = np.bincount([a['d'] for a in boxes if 'd' in a], minlength=4)
            line += '  ' + ', '.join(f'{d} {n}' for d, n in zip(DIS, count))
        print(line)
    for path, name in ((run.dis_meta_path, 'dis_meta'), (run.dis_meta_hi_path, 'dis_meta_hi'), (run.pool_path, 'pool')):
        if path.exists():
            setattr(run, name, pickle.loads(path.read_bytes()))


def split_a(run):
    """Protocol A: 635 X-rays to train on, 70 held out to pick every setting, the 50 official validation X-rays to
    report on. (With 4-class labels for the official test set it would be 705 / 50 / 250.)"""
    if run.has_test:
        train, val, test = run.keys['dis_train'], run.keys['dis_val'], run.keys['dis_test']
    else:
        keys = sorted(run.keys['dis_train'])
        random.Random(123).shuffle(keys)
        n = run.cfg.val_a
        train, val, test = keys[n:], keys[:n], run.keys['dis_val']
    run.a_train = train
    run.a_val, run.a_test, dropped = drop_copies(run, train, val, test)
    if dropped:
        print(f'protocol A: {len(dropped)} X-rays are copies of training X-rays and are not scored: {dropped}')
