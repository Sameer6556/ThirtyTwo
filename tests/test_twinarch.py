"""The tooth classifier: every variant runs, and training writes what prediction can read back."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from mini_dentex import make_dentex, true_teeth
from thirtytwo.core.boxes import box_targets
from thirtytwo.core.dentex import discover
from thirtytwo.core.teeth import build_crops
from thirtytwo.twinarch import train
from thirtytwo.twinarch.dataset import relations, twin_index
from thirtytwo.twinarch.model import TwinArch

BACKBONE = 'convnext_atto.d2_in1k'


def test_twins_and_relations():
    qs, ns = np.array([1, 2, 1, 4]), np.array([6, 6, 7, 6])             # teeth 16, 26, 17, 46
    twin = twin_index(qs, ns, np.zeros(4))
    assert twin[0] == 1 and twin[1] == 0 and twin[2] == -1 and twin[3] == -1
    rel = relations(qs, ns)
    assert rel.shape == (4, 4) and rel[0, 1] == rel[1, 0] and len({rel[0, 0], rel[0, 1], rel[0, 2], rel[0, 3]}) == 4


@pytest.mark.parametrize('variant', ['single', 'twin', 'arch', 'full'])
def test_every_variant_runs(variant):
    model = TwinArch(BACKBONE, variant, pretrained=False, dim=32, layers=1, heads=2).eval()
    fdi = torch.zeros(1, 3, dtype=torch.long)
    with torch.no_grad():
        logits, boxes = model(torch.zeros(1, 3, 1, 64, 64), fdi, torch.tensor([[1, 0, -1]]),
                              torch.zeros(1, 3, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool))
    assert logits.shape == (1, 3, 4) and all(b.shape == (1, 3, 4, 4) for b in boxes.values())


def test_train_then_predict(tmp_path):
    sets = discover(make_dentex(tmp_path / 'x', train=8, val=2, enum=2, pool=0), verbose=False)
    recs = sets['dis_train']['images']
    keys = [r['key'] for r in recs]
    rows, _ = build_crops(recs, true_teeth(keys), tmp_path / 'crops', 'dis_train', 64, 64, add_gt_only=True)
    man = pd.DataFrame(rows)
    man.to_csv(tmp_path / 'manifest.csv', index=False)
    box_targets(recs, man).to_csv(tmp_path / 'boxes.csv', index=False)
    (tmp_path / 'train.txt').write_text('\n'.join(keys[:6]))
    (tmp_path / 'val.txt').write_text('\n'.join(keys[6:]))
    shared = ['--manifest', str(tmp_path / 'manifest.csv'), '--pred-keys', f'val={tmp_path / "val.txt"}', '--backbone',
              BACKBONE, '--variant', 'full', '--crop-h', '64', '--crop-w', '64', '--dim', '32', '--layers', '1',
              '--heads', '2', '--workers', '0']
    train.main([*shared, '--train-keys', str(tmp_path / 'train.txt'), '--val-keys', str(tmp_path / 'val.txt'), '--epochs',
                '2', '--no-pretrained', '--box-targets', str(tmp_path / 'boxes.csv'), '--out', str(tmp_path / 'a')])
    log = json.loads((tmp_path / 'a' / 'log.json').read_text())
    assert len(log['log']) == 2 and all(np.isfinite(e['loss']) for e in log['log'])
    train.main([*shared, '--predict-only', '--weights', str(tmp_path / 'a' / 'best.pt'), '--out', str(tmp_path / 'b')])
    a, b = (pd.read_csv(tmp_path / d / 'pred_val.csv') for d in 'ab')
    assert len(a) == 2 * 32 and a.crop_id.tolist() == b.crop_id.tolist()
    cols = ['p_caries', 'p_deep', 'p_peri', 'p_impacted']
    assert np.allclose(a[cols], b[cols], atol=1e-5) and a[cols].to_numpy().min() >= 0 and a[cols].to_numpy().max() <= 1
