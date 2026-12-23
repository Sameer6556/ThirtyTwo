"""The whole study from the command line, from the raw DENTEX files to the result tables.

    python -m thirtytwo.training --work runs/v15 --scratch scratch

Protocol A trains the released models (official split, about 14 hours on two T4 GPUs), protocol B repeats the method on
five random 80:20 splits (about 7 hours each). Every finished step is kept in the work folder and skipped next time, so
an interrupted run goes on where it stopped: start it again with the same folders, or point --resume at a copy.
"""

import argparse
import ast

from .audit import audit
from .classifiers import smoke_test
from .config import make_config
from .crops import make_clean_crops, make_crops
from .data import find_dentex, load_records, split_a
from .detectors import find_teeth, train_baselines_a, train_tooth_detectors
from .protocol_a import run_protocol_a
from .protocol_b import run_protocol_b
from .session import Run


def prepare(run):
    """Everything both protocols need: parsed data, the leak audit, the detectors, teeth and tooth crops."""
    find_dentex(run)
    load_records(run)
    audit(run)
    split_a(run)
    train_tooth_detectors(run)
    find_teeth(run)
    train_baselines_a(run)
    make_crops(run)
    make_clean_crops(run)
    smoke_test(run)


def _setting(text):
    """'dis_epochs=40' -> ('dis_epochs', 40); a value that is not a Python literal stays text"""
    name, sep, value = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError(f'expected NAME=VALUE, got {text!r}')
    try:
        value = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    return name.strip().lower(), value


def get_args(argv=None):
    p = argparse.ArgumentParser(prog='python -m thirtytwo.training', description=__doc__.split('\n')[0])
    p.add_argument('--work', default='work', help='results, weights and everything needed to continue (default: work)')
    p.add_argument('--scratch', default='scratch', help='images and training runs that can be made again')
    p.add_argument('--data', help='folder with the unpacked DENTEX files; without it they are found or downloaded')
    p.add_argument('--inputs', nargs='*', default=[], help='folders to search for DENTEX zips, e.g. /kaggle/input')
    p.add_argument('--resume', nargs='*', default=[], help='work folders of earlier runs to continue from')
    p.add_argument('--protocols', nargs='+', choices=['A', 'B'], default=['A', 'B'])
    p.add_argument('--splits', nargs='+', type=int, help='protocol B splits to run (default: 0 1 2 3 4)')
    p.add_argument('--quick', action='store_true', help='short schedules, to try the pipeline out')
    p.add_argument('--dev', action='store_true', help='one seed and only the crop classifier')
    p.add_argument('--no-self-training', action='store_true', help='stop after the basic models and their fusions')
    p.add_argument('--set', nargs='+', type=_setting, default=[], metavar='NAME=VALUE',
                   help='change any setting of training/config.py, e.g. --set dis_epochs=40 det_batch=8')
    p.add_argument('--pack', action='store_true', help='pack the work folder into state.zip at the end (Kaggle keeps 500 files)')
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    settings = dict(args.set, run_protocol_a='A' in args.protocols, run_protocol_b='B' in args.protocols)
    if args.no_self_training:
        settings['self_train'] = False
    if args.splits:
        settings['seeds_b'] = args.splits
    cfg = make_config(quick=args.quick, final=not args.dev, **settings)
    run = Run(cfg, args.work, args.scratch, data=args.data, inputs=args.inputs)
    run.resume(args.resume)
    prepare(run)
    if cfg.run_protocol_a:
        run_protocol_a(run)
    if cfg.run_protocol_b:
        run_protocol_b(run)
    run.summary()
    if args.pack:
        print(f'{run.pack_state()} files packed into {run.work / "state.zip"}')
    return run
