"""The whole study in miniature: made-up X-rays, tiny networks trained from nothing for one epoch each. It checks that
every stage hands over what the next one needs, not that anything is learned."""
import pandas as pd
import pytest

from mini_dentex import make_dentex, true_teeth
from thirtytwo.training import detectors, pool
from thirtytwo.training.config import make_config
from thirtytwo.training.names import OURS_BEST, OURS_FINAL, ST_CLS, ST_YOLO
from thirtytwo.training.pipeline import get_args, main

SMALL = ['tooth_model=yolo11n.yaml', 'dis_model=yolo11n.yaml', 'st2_yolo26=yolo26n.yaml', 'st3_model=yolo26n.yaml',
         'tooth_epochs=1', 'dis_epochs=1', 'st_yolo_epochs=1', 'cls_epochs=1', 'det_workers=0', 'long_side=320',
         'det_imgsz=96', 'det_imgsz_hi=128', 'det_imgsz_xhi=160', 'crop_h=64', 'crop_w=64',
         'cls_backbone=convnext_atto.d2_in1k', 'cls_extra=--no-pretrained --workers 0',
         'val_a=8', 'det_plots=False', 'dup_hard=0.0', 'dup_soft=0.0', 'audit_max_pairs=5']      # the made-up X-rays all look alike


def test_command_line():
    args = get_args(['--protocols', 'A', '--set', 'dis_epochs=40', 'dis_model=yolo11s.pt', 'seeds_a=[0, 1]'])
    cfg = make_config(quick=args.quick, final=not args.dev, **dict(args.set))
    assert (cfg.dis_epochs, cfg.dis_model, cfg.seeds_a) == (40, 'yolo11s.pt', [0, 1]) and args.protocols == ['A']
    with pytest.raises(ValueError, match='unknown setting'):
        make_config(dis_epoch=40)
    assert not make_config(self_train=False).later_rounds


@pytest.mark.training
def test_protocol_a_from_raw_data_to_tables(tmp_path, monkeypatch):
    data = make_dentex(tmp_path / 'made-up dentex', train=28, val=6, enum=40, pool=5)
    teeth = true_teeth(['x'])['x']                                  # an untrained detector finds nothing to crop
    for module in (detectors, pool):
        monkeypatch.setattr(module, 'teeth_from_yolo', lambda *_: [dict(t) for t in teeth])
    where = ['--work', str(tmp_path / 'my work'), '--scratch', str(tmp_path / 'scratch'), '--data', str(data)]
    run = main([*where, '--dev', '--protocols', 'A', '--set', *SMALL])
    assert not run.failed and not run.st_failed
    table = pd.read_csv(run.work / 'results_protocol_A_v15.csv')
    assert {ST_YOLO, ST_CLS, OURS_FINAL, OURS_BEST} <= set(table.variant)
    assert len(list((run.work / 'weights').glob('dis*.pt'))) == 7 and len(list((run.work / 'weights').glob('tooth*.pt'))) == 2

    files = {p: p.stat().st_mtime_ns for p in (run.work / 'weights').glob('*.pt')}
    main([*where, '--dev', '--protocols', 'A', '--set', *SMALL, '--pack'])                 # everything is reused
    assert (run.work / 'state.zip').exists() and not any(p.exists() for p in files)
    again = pd.read_csv(run.work / 'results_protocol_A_v15.csv')
    pd.testing.assert_frame_equal(table, again)
