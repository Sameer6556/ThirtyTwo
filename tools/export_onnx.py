"""Convert the two models of Quick mode to ONNX, for the website that runs them in the browser (tools/build_site.py):

    python tools/export_onnx.py folder

The .pt files store their weights as 16-bit numbers, and so do these files. The runtime turns them into 32-bit numbers
when it loads them, like the app does, so both give the same results. The release has the two files ready-made.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from thirtytwo import config as C  # noqa: E402
from thirtytwo.assets import ensure_assets  # noqa: E402

QUICK = next(d for d in C.DETECTORS if d['name'] == C.QUICK_DETECTOR)
MODELS = {   # file: (weights, height and width to trace with, whether the size can change)
    'quick_tooth_detector.onnx': (C.TOOTH['weights'], (C.TOOTH['imgsz'], C.TOOTH['imgsz']), False),
    'quick_disease_detector.onnx': (QUICK['weights'], (640, QUICK['imgsz'] + 32), True),
}


def store_16_bit(model):
    """the weights as float16 with a Cast to float32 behind them, where that changes nothing"""
    casts = []
    for t in model.graph.initializer:
        if t.data_type != TensorProto.FLOAT:
            continue
        full = numpy_helper.to_array(t)
        half = full.astype(np.float16)
        if full.size < 16 or not np.array_equal(half.astype(np.float32), full):
            continue                                  # a constant of the graph, not a weight
        name = t.name
        t.CopyFrom(numpy_helper.from_array(half, f'{name}.half'))
        casts.append(helper.make_node('Cast', [f'{name}.half'], [name], to=TensorProto.FLOAT))
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model


def export(weights, size, any_size, path):
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect
    net = YOLO(str(weights)).model.float().eval()     # not fused: fusing would round the weights a second time
    head = next(m for m in net.modules() if isinstance(m, Detect))
    head.export, head.format, head.dynamic = True, 'onnx', any_size
    axes = {'image': {2: 'height', 3: 'width'}, 'boxes': {2: 'candidates'}} if any_size else None
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter('ignore')
        torch.onnx.export(net, torch.zeros(1, 3, *size), str(path), dynamo=False, opset_version=17,
                          training=torch.onnx.TrainingMode.PRESERVE, do_constant_folding=False,
                          input_names=['image'], output_names=['boxes'], dynamic_axes=axes)
    onnx.save(store_16_bit(onnx.load(path)), path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('folder', type=Path)
    args = p.parse_args(argv)
    assets = ensure_assets()
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, (weights, size, any_size) in MODELS.items():
        export(assets / weights, size, any_size, args.folder / name)
        print(f'{args.folder / name}: {(args.folder / name).stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
