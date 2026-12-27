"""One training run: its folders, timers and shared state, and saving everything so a later session can go on."""

import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]


def show(obj):
    """Print tables in full as plain text."""
    with pd.option_context('display.max_columns', None, 'display.width', 250, 'display.max_colwidth', 80):
        if isinstance(obj, pd.DataFrame):
            print(obj.to_string(index=not isinstance(obj.index, pd.RangeIndex)), flush=True)
        elif isinstance(obj, pd.Series):
            print(obj.to_string(), flush=True)
        else:
            print(obj, flush=True)


def link(src, dst):
    """A symbolic link, or a copy where the system does not allow links (Windows without developer mode)."""
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


class Run:
    """work: everything worth keeping (weights, scores, results). scratch: images and training runs that can be made
    again. A stage whose result is already in work is skipped, so an interrupted run continues where it stopped."""

    def __init__(self, cfg, work='work', scratch='scratch', data=None, inputs=()):
        self.cfg = cfg
        self.work, self.scratch = Path(work).resolve(), Path(scratch).resolve()
        for d in (self.work, self.work / 'weights', self.scratch):
            d.mkdir(parents=True, exist_ok=True)
        self.raw = self.scratch / 'dentex_raw'
        self.raw_x = Path(data).resolve() if data else self.raw / 'x'
        self.data_given = data is not None
        self.inputs = [Path(p) for p in inputs]
        self.t0 = time.time()
        self.times_path = self.work / 'timing.json'
        self.times = json.loads(self.times_path.read_text()) if self.times_path.exists() else {}
        self.nproc = max(1, min(4, os.cpu_count() or 1))
        self.ngpu = torch.cuda.device_count()
        self.device = 0 if self.ngpu else 'cpu'
        self.device_str = ','.join(str(i) for i in range(self.ngpu)) or 'cpu'
        # files
        w, s = self.work, self.scratch
        self.records_path = w / 'records.pkl'
        self.key_dir = w / 'keys'
        self.key_dir.mkdir(exist_ok=True)
        self.tooth_root, self.dis_root, self.dis_root_hi = s / 'yolo_tooth', s / 'yolo_dis', s / 'yolo_dis_hi'
        self.tooth_weights = w / 'weights' / 'tooth.pt'
        self.tooth_clean_weights = w / 'weights' / 'tooth_clean.pt'
        self.dis_meta_path, self.dis_meta_hi_path = w / 'dis_meta.pkl', w / 'dis_meta_hi.pkl'
        self.manifest = self.manifest_eval = s / 'crops' / 'manifest.csv'
        self.box_targets_path = s / 'crops' / 'box_targets.csv'
        self.pool_root, self.pool_root_hi = s / 'yolo_pool', s / 'yolo_pool_hi'
        self.pool_path, self.pool_teeth_path = w / 'pool.pkl', w / 'teeth_pool.pkl'
        self.pool_manifest_path, self.pool_crops = w / 'pool_manifest.csv', s / 'pool_crops'
        # state handed from stage to stage
        self.sets, self.keys, self.has_test = {}, {}, False
        self.audit, self.ann_keys, self.dup_of, self.enum_clean, self.enum_copy = None, [], {}, [], {}
        self.a_train, self.a_val, self.a_test = [], [], []
        self.dis_meta = self.dis_meta_hi = None
        self.teeth_train, self.teeth = {}, {}  # from the first and from the clean tooth detector
        self.man, self.man_eval, self.rows, self.rows_by_key = None, None, [], {}
        self.pool = self.pool_meta = self.pool_meta_hi = None
        self.dis_weights_a = self.dis_weights_a2 = self.disbox_a = self.disbox_a2 = None
        self.printed_a = {}
        self.failed, self.st_failed, self.b_stopped = [], [], None

    # ------------------------------------------------------------------ helpers
    def hours_used(self):
        return (time.time() - self.t0) / 3600

    @contextmanager
    def stage(self, name):
        """Time a stage and add it to work/timing.json."""
        t = time.time()
        print(f'\n===== {name} =====', flush=True)
        ended = 'FAILED after'
        try:
            yield self
            ended = 'done in'
        finally:
            dt = time.time() - t
            self.times[name] = self.times.get(name, 0) + dt
            self.times_path.write_text(json.dumps(self.times, indent=1))
            print(f'===== {name} {ended} {dt / 60:.1f} min =====', flush=True)

    def free_gpu(self):
        """Hand back cached GPU memory before a training process starts."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def sh(self, cmd):
        """Run a command (a list of arguments) and show its output. Callers check the files it should have made."""
        cmd = [str(c) for c in cmd]
        print(' '.join(cmd), flush=True)
        self.free_gpu()
        path = os.pathsep.join(p for p in (str(ROOT), os.environ.get('PYTHONPATH')) if p)
        return subprocess.run(cmd, check=False, env=dict(os.environ, PYTHONPATH=path)).returncode

    def yolo_train(self, name, **args):
        """`yolo detect train` in its own process, so its GPU memory is free again afterwards. The run is written to
        scratch/runs/<name>."""
        args = dict(device=self.device_str, workers=self.cfg.det_workers, project=self.scratch / 'runs', name=name,
                    exist_ok=True, cos_lr=True, patience=30, plots=self.cfg.det_plots, **args)
        code = 'from ultralytics.cfg import entrypoint; entrypoint()'
        return self.sh([sys.executable, '-c', code, 'detect', 'train', *(f'{k}={v}' for k, v in args.items())])

    def find_inputs(self, name):
        """Every file or folder called `name` below the input folders (Kaggle datasets, earlier outputs)."""
        hits = {p for root in self.inputs for p in glob.glob(f'{root}/{name}') + glob.glob(f'{root}/**/{name}', recursive=True)}
        return sorted(hits, key=lambda p: (p.count(os.sep), p))

    # ------------------------------------------------------------------ resume and save
    def resume(self, folders=()):
        """Go on from what is in work, or start from the work folders of earlier runs. Several can be given: the most
        complete one is copied last, so its files win."""

        def skip(_, names):
            return [n for n in names if n == 'crops' or Path(n).suffix.lower() in ('.png', '.jpg', '.jpeg')]

        def n_files(folder):
            packed = Path(folder) / 'state.zip'
            n = len(zipfile.ZipFile(packed).namelist()) if packed.is_file() else 0
            return n + sum(1 for f in Path(folder).rglob('*') if f.is_file())

        if folders and not self.records_path.exists() and not (self.work / 'state.zip').exists():
            for folder in sorted(folders, key=n_files):
                print('resuming from', folder)
                shutil.copytree(folder, self.work, dirs_exist_ok=True, ignore=skip)
        self.unpack_state()
        if self.times_path.exists():
            self.times = json.loads(self.times_path.read_text())
        if (self.work / 'crops.zip').exists() and not self.manifest.exists():
            with self.stage('unpack_crops'):
                shutil.unpack_archive(str(self.work / 'crops.zip'), str(self.scratch))

    def unpack_state(self):
        """state.zip (made by pack_state) back into work."""
        z = self.work / 'state.zip'
        if z.is_file():
            shutil.unpack_archive(str(z), str(self.work), format='zip')
            z.unlink()

    def pack_state(self):
        """Everything a later session needs in one file, state.zip; tables and pictures stay next to it, readable."""
        def loose(q):
            readable = q.suffix in ('.csv', '.jpg') and not q.name.endswith('_manifest.csv')
            return q.parent == self.work and (readable or q.name in ('timing.json', 'crops.zip'))

        self.unpack_state()
        files = [q for q in self.work.rglob('*') if q.is_file() and q.name != 'state.zip' and not loose(q)]
        if not files:
            return 0
        with zipfile.ZipFile(self.work / 'state.zip', 'w', zipfile.ZIP_STORED, allowZip64=True) as zf:
            for q in files:
                zf.write(q, str(q.relative_to(self.work)))
        for q in files:
            q.unlink()
        for d in sorted((q for q in self.work.rglob('*') if q.is_dir()), key=lambda q: -len(q.parts)):
            if not any(d.iterdir()):
                d.rmdir()
        return len(files)

    def summary(self):
        print('\nHours per stage:')
        for name, sec in self.times.items():
            print(f'  {name:28s} {sec / 3600:5.2f}')
        print(f'  {"total":28s} {sum(self.times.values()) / 3600:5.2f}')
        if self.failed:
            print('!! classifier runs that failed twice and were skipped:', self.failed)
        if self.st_failed:
            print('!! TTA or self-training failed on:', self.st_failed)
        if self.b_stopped is not None:
            print(f'!! protocol B stopped before split {self.b_stopped} to stay inside the time budget. Run again with '
                  '--resume pointing at this work folder: finished parts are reused.')
