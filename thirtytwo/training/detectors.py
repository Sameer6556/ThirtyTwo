"""The YOLO detectors: exporting X-rays for them, training them, and reading back their boxes."""

import json
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
from ultralytics import RTDETR, YOLO

from ..core.labels import DIS, TOOTH_NAMES, disease_cls, tooth_cls
from ..core.teeth import teeth_from_yolo
from ..core.yolo_data import export_yolo, write_list, write_yolo_yaml
from .audit import compare_tooth_detectors


def finish_run(run, name, dest):
    """copy best.pt (+ results.csv) of an ultralytics run from scratch into work/weights"""
    run_dir = run.scratch / 'runs' / name
    assert (run_dir / 'weights' / 'best.pt').exists(), f'{name} did not finish, scroll up for the error'
    shutil.copy(run_dir / 'weights' / 'best.pt', dest)
    if (run_dir / 'results.csv').exists():
        shutil.copy(run_dir / 'results.csv', run.work / 'weights' / f'{name}_results.csv')
    return dest


def train_tooth_detector(run, name, recs, dest):
    """YOLO tooth finder (32 FDI classes) on enumeration X-rays, 10% of them held out to pick the checkpoint"""
    tmeta = export_yolo([dict(r) for r in recs], run.tooth_root, tooth_cls, run.cfg.long_side)
    keys = sorted(tmeta)
    random.Random(0).shuffle(keys)
    nval = max(30, len(keys) // 10)
    tr_txt = write_list(run.tooth_root, f'{name}_train', keys[nval:], tmeta)
    va_txt = write_list(run.tooth_root, f'{name}_val', keys[:nval], tmeta)
    yaml_p = write_yolo_yaml(run.tooth_root, TOOTH_NAMES, tr_txt, va_txt, yaml_name=f'{name}.yaml')
    # fliplr=0: a horizontal flip would turn tooth 36 into a "46" without changing the label.
    # mosaic=0: tooth numbers depend on where a tooth sits in the whole arch.
    run.yolo_train(name, model=run.cfg.tooth_model, data=yaml_p, imgsz=run.cfg.det_imgsz, epochs=run.cfg.tooth_epochs,
                   batch=8 if 'rtdetr' in run.cfg.tooth_model else run.cfg.det_batch, seed=0, fliplr=0.0, mosaic=0.0,
                   mixup=0.0, degrees=3, translate=0.05, scale=0.2, hsv_h=0, hsv_s=0, hsv_v=0.3)
    return finish_run(run, name, dest)


def ensure_dis_images(run):
    """(re)build the resized disease-set jpgs in scratch; only called when a detector must train or predict"""
    if run.dis_meta is not None and all(Path(v[3]).exists() and str(v[3]).startswith(str(run.dis_root))
                                 for v in list(run.dis_meta.values())[:25]):
        return run.dis_meta
    with run.stage('export_disease_images'):
        recs = [r for k in ['dis_train', 'dis_val', 'dis_test'] if k in run.sets for r in run.sets[k]['images']]
        run.dis_meta = export_yolo(recs, run.dis_root, disease_cls, run.cfg.long_side)
        run.dis_meta_path.write_bytes(pickle.dumps(run.dis_meta))
        run.records_path.write_bytes(pickle.dumps(run.sets))     # now also stores image sizes/scales
    return run.dis_meta


def ensure_dis_images_hi(run):
    """the annotated X-rays exported a second time with the long side at DET_IMGSZ_XHI (for the high-resolution
    student); the labels are the same (YOLO labels are relative to the image size)"""
    if run.dis_meta_hi is not None and all(Path(v[3]).exists() and str(v[3]).startswith(str(run.dis_root_hi))
                                    for v in list(run.dis_meta_hi.values())[:25]):
        return run.dis_meta_hi
    with run.stage('export_disease_images_hi'):
        recs = [dict(r) for k in ['dis_train', 'dis_val', 'dis_test'] if k in run.sets for r in run.sets[k]['images']]
        run.dis_meta_hi = export_yolo(recs, run.dis_root_hi, disease_cls, run.cfg.det_imgsz_xhi)
        run.dis_meta_hi_path.write_bytes(pickle.dumps(run.dis_meta_hi))
    longs = np.array([max(v[0], v[1]) for v in run.dis_meta_hi.values()])
    print(f'annotated X-rays, long side: min {longs.min()}, median {np.median(longs):.0f}, max {longs.max()} px; '
          f'{(longs > run.cfg.det_imgsz_xhi).mean():.0%} are larger than {run.cfg.det_imgsz_xhi} px (the 1280 jpgs keep '
          f'{np.median(np.minimum(1, 1280 / longs)):.0%} of the median width, these {np.median(np.minimum(1, run.cfg.det_imgsz_xhi / longs)):.0%})')
    return run.dis_meta_hi


def train_disease_yolo(run, name, train_keys, val_keys, epochs, seed=0, train_txt=None, extra=None, imgsz=None, batch=None,
                       model=None, hires=False):
    """train_txt: a ready list of training images (the student's annotated + pseudo-labelled X-rays).
    imgsz / batch: another input size than DET_IMGSZ (the 1280 YOLO) and its batch.
    model: start from these weights instead of DIS_MODEL (another architecture, or a fine-tune of a trained YOLO).
    hires: use the higher-resolution export (ensure_dis_images_hi) for the training and validation lists.
    extra: more ultralytics training settings."""
    w = run.work / 'weights' / f'{name}.pt'
    if w.exists():
        return w
    dm, root = (ensure_dis_images_hi(run), run.dis_root_hi) if hires else (ensure_dis_images(run), run.dis_root)
    tr_txt = str(train_txt) if train_txt else write_list(root, f'{name}_train', train_keys, dm)
    va_txt = write_list(root, f'{name}_val', val_keys, dm)
    yaml_p = write_yolo_yaml(root, DIS, tr_txt, va_txt, yaml_name=f'{name}.yaml')
    # disease labels do not depend on the side, so the usual flips/mosaic are fine here
    b = batch or run.cfg.det_batch
    for attempt in range(2):   # out of GPU memory at the start: once more with half the batch
        shutil.rmtree(run.scratch / 'runs' / name, ignore_errors=True)
        run.yolo_train(name, model=model or run.cfg.dis_model, data=yaml_p, imgsz=imgsz or run.cfg.det_imgsz,
                       epochs=epochs, batch=b, seed=seed, **(extra or {}))
        if (run.scratch / 'runs' / name / 'weights' / 'best.pt').exists() or attempt or b <= 4:
            break
        b //= 2
        print(f'!! {name} did not train, trying once more with batch {b}')
    return finish_run(run, name, w)


def load_detector(weights, arch_name):
    return RTDETR(str(weights)) if 'rtdetr' in str(arch_name).lower() else YOLO(str(weights))


def yolo_boxes(run, weights, keys, conf, iou, agnostic, max_det, arch_name='yolo', meta=None, augment=False, imgsz=None):
    """Run a detector on the cached jpgs and return boxes in ORIGINAL pixel coordinates.
    meta: {key: (W, H, scale, jpg)} of other X-rays than the annotated ones (the self-training pool)."""
    dm = meta if meta is not None else ensure_dis_images(run)
    model = load_detector(weights, arch_name)
    keys = list(keys)
    out = {k: (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)) for k in keys}
    # newer ultralytics turns a list of paths into ONE batch (all ~750 X-rays at once -> CUDA OOM),
    # so feed small chunks; results come back in the same order as the paths
    CH = 16
    for i in range(0, len(keys), CH):
        chunk = keys[i:i + CH]
        res = model.predict(source=[dm[k][3] for k in chunk], imgsz=imgsz or run.cfg.det_imgsz, conf=conf, iou=iou,
                            agnostic_nms=agnostic, max_det=max_det, device=run.device, batch=CH, verbose=False,
                            augment=augment)
        for k, r in zip(chunk, res):
            s = dm[k][2]
            b = r.boxes
            out[k] = (b.xyxy.cpu().numpy() / s, b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy())
    return out


DET_EVAL = dict(conf=0.001, iou=0.7, max_det=300)   # ultralytics' own validation settings


def validator_boxes(run, weights, keys, tag, augment=False, meta=None, root=None, conf=None, imgsz=None):
    """The plain detector's boxes exactly as its own validator makes them when it computes mAP: multi-label NMS
    (model.predict keeps one class per box, the validator up to all four), conf 0.001, iou 0.7, up to 300 per X-ray,
    letterboxed batches. Read back from the validator's predictions.json, in original pixels. Also returns the
    diagnosis mAP50-95 / mAP50 the validator printed for these X-rays.
    augment: ultralytics' test-time augmentation (the X-ray at 3 scales, one of them mirrored).
    meta / root: other X-rays than the annotated ones (the self-training pool) and their YOLO folder.
    conf: a higher score floor than the validator's 0.001 (for the pool, where only confident boxes matter).
    imgsz: the detector's own input size (the 1280 YOLO), smaller batches above 1024."""
    dm = meta if meta is not None else ensure_dis_images(run)
    root = root or run.dis_root
    keys = list(keys)
    txt = write_list(root, f'{tag}_list', keys, dm)
    yaml_p = write_yolo_yaml(root, DIS, txt, txt, yaml_name=f'{tag}.yaml')
    run_dir = run.scratch / 'runs' / f'{tag}_val'
    shutil.rmtree(run_dir, ignore_errors=True)
    ev = dict(DET_EVAL, conf=conf) if conf else DET_EVAL
    sz = imgsz or run.cfg.det_imgsz
    m = load_detector(weights, 'yolo').val(data=str(yaml_p), split='val', imgsz=sz, batch=16 if sz <= 1024 else 8,
                                           device=run.device, plots=False, save_json=True, verbose=False, augment=augment,
                                           project=str(run.scratch / 'runs'), name=f'{tag}_val', exist_ok=True, **ev)
    pj = Path(getattr(m, 'save_dir', run_dir)) / 'predictions.json'
    stem2key = {Path(dm[k][3]).stem: k for k in keys}
    out = {k: [] for k in keys}
    for p in json.loads(pj.read_text()):
        k = stem2key.get(Path(str(p.get('file_name', ''))).stem) or stem2key.get(str(p['image_id']))
        if k is None:
            continue
        s = dm[k][2]
        x, y, w, h = p['bbox']
        out[k].append(dict(box=[x / s, y / s, (x + w) / s, (y + h) / s], cls=int(p['category_id']) - 1,
                           conf=float(p['score'])))
    return out, dict(mAP=round(100 * float(m.box.map), 2), mAP50=round(100 * float(m.box.map50), 2))


def disease_boxes(run, weights, splits, cache_name, augment=False, meta=None, root=None, conf=None, imgsz=None):
    """plain-detector boxes for the X-rays of {split name: keys}, one validator run per split.
    Returns (boxes by X-ray, {split: mAP50-95 / mAP50 that ultralytics printed})."""
    p = run.work / f'{cache_name}_validator.pkl'
    if p.exists():
        return pickle.loads(p.read_bytes())
    boxes, printed, ok = {}, {}, True
    for name, keys in splits.items():
        try:
            b, printed[name] = validator_boxes(run, weights, keys, f'{cache_name}_{name}', augment=augment, meta=meta,
                                               root=root, conf=conf, imgsz=imgsz)
        except Exception as e:
            ok = False
            print(f'!! ultralytics validator failed for {cache_name} {name} ({str(e)[:200]}). Using model.predict '
                  'boxes instead: one class per box, a slightly weaker baseline.')
            ev = dict(DET_EVAL, conf=conf) if conf else DET_EVAL
            raw = yolo_boxes(run, weights, keys, agnostic=False, meta=meta, augment=augment, imgsz=imgsz, **ev)
            b = {k: [dict(box=list(map(float, bb)), cls=int(c), conf=float(s)) for bb, c, s in zip(*raw[k])] for k in keys}
            printed[name] = dict(mAP=None, mAP50=None)
        boxes.update(b)
    if ok:
        p.write_bytes(pickle.dumps((boxes, printed)))
    return boxes, printed


def train_tooth_detectors(run):
    """Two tooth detectors. The first learns from every X-ray with tooth labels and crops the training X-rays. The clean
    one learns only from X-rays that are not copies of annotated ones, and crops everything that is scored."""
    if not run.tooth_weights.exists():
        with run.stage('tooth_detector'):
            train_tooth_detector(run, 'tooth', run.sets['enum']['images'], run.tooth_weights)
    if run.cfg.clean_eval and not run.tooth_clean_weights.exists():
        with run.stage('tooth_detector_clean'):
            train_tooth_detector(run, 'tooth_clean', run.enum_clean, run.tooth_clean_weights)


def find_teeth(run):
    """The teeth of every annotated X-ray, from both tooth detectors."""

    def detect(weights, path, name):
        if path.exists():
            return pickle.loads(path.read_bytes())
        with run.stage(name):
            keys = [k for v in run.keys.values() for k in v]
            raw = yolo_boxes(run, weights, keys, conf=0.10, iou=0.5, agnostic=True, max_det=64,
                             arch_name=run.cfg.tooth_model)
            teeth = {k: teeth_from_yolo(*raw[k]) for k in keys}
            path.write_bytes(pickle.dumps(teeth))
        return teeth

    run.teeth_train = run.teeth = detect(run.tooth_weights, run.work / 'teeth.pkl', 'tooth_inference')
    if run.cfg.clean_eval:
        run.teeth = detect(run.tooth_clean_weights, run.work / 'teeth_clean.pkl', 'tooth_inference_clean')
        compare_tooth_detectors(run, run.teeth_train, run.teeth)
    n = [len(v) for v in run.teeth.values()]
    print(f'teeth per X-ray: mean {np.mean(n):.1f}, min {min(n)}, max {max(n)}')


def train_baselines_a(run):
    """The plain YOLO of protocol A, and the same detector with another seed: a fusion with our classifier has to beat
    two fused YOLOs, not just one. Then their boxes on the validation and test X-rays."""
    if not (run.cfg.run_protocol_a and run.cfg.run_yolo_baseline_a):
        return
    with run.stage('disease_detector_A'):
        run.dis_weights_a = train_disease_yolo(run, 'disA', run.a_train, run.a_val, run.cfg.dis_epochs)
    if run.cfg.ensemble_control:
        with run.stage('disease_detector_A_seed1'):
            run.dis_weights_a2 = train_disease_yolo(run, 'disA_s1', run.a_train, run.a_val, run.cfg.dis_epochs, seed=1)
    splits = {'val': run.a_val, 'test': run.a_test}
    with run.stage('disease_inference_A'):
        run.disbox_a, run.printed_a = disease_boxes(run, run.dis_weights_a, splits, 'disbox_A')
        if run.dis_weights_a2 is not None:
            run.disbox_a2, _ = disease_boxes(run, run.dis_weights_a2, splits, 'disbox_A_s1')
