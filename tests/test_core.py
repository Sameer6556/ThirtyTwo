"""The shared building blocks, on small made-up inputs."""
import zipfile

import numpy as np
import pytest

from mini_dentex import make_dentex
from thirtytwo.core import fusion
from thirtytwo.core.dentex import discover, safe_extract
from thirtytwo.core.geometry import iou_matrix, xywh_to_xyxy
from thirtytwo.core.labels import DIS, cls_to_fdi, fdi_to_cls, norm_dis, twin_of
from thirtytwo.core.metrics import dentex_eval, diag_eval_fast, f1_threshold
from thirtytwo.core.predictions import top_k_per_image, transplant_boxes
from thirtytwo.core.teeth import teeth_from_yolo


def finding(box, d=0, score=0.5, key='a', q=1, n=1):
    return dict(image_key=key, box=[float(v) for v in box], d=d, q=q, n=n, score=score)


def random_findings(rng, count, keys=('a', 'b')):
    out = []
    for _ in range(count):
        x, y = rng.uniform(0, 200, 2)
        out.append(finding([x, y, x + rng.uniform(10, 40), y + rng.uniform(10, 40)], int(rng.integers(4)),
                           float(rng.uniform(0.05, 1)), str(rng.choice(keys)), int(rng.integers(1, 5)),
                           int(rng.integers(1, 9))))
    return out


def test_tooth_numbers():
    assert [fdi_to_cls(*cls_to_fdi(c)) for c in range(32)] == list(range(32))
    assert twin_of(1, 6) == (2, 6) and twin_of(4, 8) == (3, 8)          # 16 and 26, 48 and 38


@pytest.mark.parametrize('name, disease', [('Impacted', 'Impacted'), ('Deep Caries', 'Deep Caries'), ('Caries', 'Caries'),
                                           ('derin çürük', 'Deep Caries'), ('gömülü', 'Impacted'), ('crown', None)])
def test_disease_names(name, disease):
    assert norm_dis(name) == disease and (disease is None or disease in DIS)


def test_iou():
    assert xywh_to_xyxy([1, 2, 3, 4]) == [1, 2, 4, 6]
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou, [[1, 1 / 3, 0]])


def test_teeth_keep_the_best_box_per_number():
    teeth = teeth_from_yolo([[0, 0, 5, 5], [1, 1, 6, 6], [9, 9, 12, 12]], [3, 3, 20], [0.4, 0.8, 0.6])
    assert {(t['fdi'], t['conf']) for t in teeth} == {(14, 0.8), (35, 0.6)}


def test_fusion_of_agreeing_models():
    fused = fusion.wbf([[finding([0, 0, 10, 10], score=0.8)], [finding([0, 0, 12, 10], score=0.4)]], iou_thr=0.5)
    assert len(fused) == 1
    assert np.allclose(fused[0]['box'], [0, 0, (0.8 * 10 + 0.4 * 12) / 1.2, 10])      # weighted by the scores
    one = fusion.wbf([[finding([0, 0, 10, 10], score=0.8)], []], iou_thr=0.5)
    assert one[0]['score'] < fused[0]['score']                                        # found by one model only


@pytest.mark.skipif(fusion._wbf_group_nb is None, reason='numba is not installed')
def test_fusion_with_and_without_numba(monkeypatch):
    rng = np.random.default_rng(0)
    models = [random_findings(rng, 60) for _ in range(3)]
    fast = fusion.wbf(models, weights=[1, 0.5, 2], iou_thr=0.5)
    monkeypatch.setattr(fusion, '_wbf_group_nb', None)
    slow = fusion.wbf(models, weights=[1, 0.5, 2], iou_thr=0.5)
    assert len(fast) == len(slow) > 0
    assert np.allclose([f['box'] + [f['score']] for f in fast], [f['box'] + [f['score']] for f in slow])


def test_classifier_takes_the_detector_box_of_its_tooth():
    rows = {'a': [dict(crop_id=7, q=1, n=6, fdi=16, x1=0, y1=0, x2=20, y2=40)]}
    ours = dict(finding([0, 0, 20, 40], q=1, n=6), cid=7)
    moved = transplant_boxes([ours], [finding([1, 2, 19, 38], q=1, n=6, score=0.9)], rows)
    assert moved[0]['box'] == [1, 2, 19, 38] and moved[0]['score'] == 0.5


def test_scores():
    truth = [dict(key=k, anns=[dict(box=[10 * i, 5, 8, 9], q=1, n=i + 1, d=i) for i in range(4)]) for k in 'ab']
    right = [finding(xywh_to_xyxy(a['box']), a['d'], 0.9, r['key'], a['q'], a['n']) for r in truth for a in r['anns']]
    assert dentex_eval(truth, right, ['a', 'b'])['diagnosis']['AP'] == pytest.approx(100)
    assert dentex_eval(truth, right[:4], ['a', 'b'])['diagnosis']['AP'] < 60             # nothing found on X-ray b
    rng = np.random.default_rng(1)
    mixed = right[:6] + random_findings(rng, 40)
    assert diag_eval_fast(truth, mixed, ['a', 'b'])['AP'] == pytest.approx(
        dentex_eval(truth, mixed, ['a', 'b'])['diagnosis']['AP'], abs=1e-6)              # same as pycocotools
    best = f1_threshold(truth, right + [finding([200, 200, 210, 210], score=0.2)], ['a', 'b'])
    assert best['thr'] == 0.9 and best['f1'] == 1
    assert len(top_k_per_image(mixed, 3)) == 6


def test_split_does_not_depend_on_where_the_data_lies(tmp_path):
    sets = discover(make_dentex(tmp_path / 'my test folder', train=4, val=2, enum=2, pool=1), verbose=False)
    assert {k: len(v['images']) for k, v in sets.items()} == {'dis_train': 4, 'dis_val': 2, 'enum': 2}
    assert all(v['hit'] == 1 for v in sets.values())


def test_extract_stays_inside_the_folder(tmp_path):
    with zipfile.ZipFile(tmp_path / 'x.zip', 'w') as z:
        z.writestr('data/ok.txt', 'ok')
        z.writestr('data/unlabelled/skip.txt', 'no')
        z.writestr('../outside.txt', 'no')
    assert safe_extract(tmp_path / 'x.zip', tmp_path / 'out') == 1
    assert not (tmp_path / 'outside.txt').exists() and (tmp_path / 'out' / 'data' / 'ok.txt').read_text() == 'ok'
