"""Parameters, GFLOPs and milliseconds per X-ray of every component."""

import copy
import json
import time
from pathlib import Path

import torch

from .detectors import load_detector


def efficiency(out):
    try:
        return json.loads((Path(out) / 'log.json').read_text()).get('efficiency', {})
    except Exception:
        return {}


def yolo_cost(run, weights, arch_name='yolo', shape=(512, 1024), n=30):
    """params (M), GFLOPs and model ms per X-ray (fp16, batch 1) at one fixed letterboxed panoramic size,
    timed after warm-up with cuda synchronize (a varying input size re-tunes the GPU kernels every image)"""
    if weights is None:
        return {}
    out = {}
    try:
        det = load_detector(weights, arch_name)
        out['params_M'] = sum(p.numel() for p in det.model.parameters()) / 1e6
        try:
            from ultralytics.utils.torch_utils import get_flops
            out['GFLOPs'] = float(get_flops(det.model, list(shape))) or None
        except Exception as e:
            out['flop_error'] = str(e)[:80]
        if torch.cuda.is_available():
            m = copy.deepcopy(det.model)
            try:
                m = m.fuse()
            except Exception:
                pass
            m = m.cuda().half().eval()
            x = torch.zeros(1, 3, *shape, device='cuda', dtype=torch.half)
            with torch.no_grad():
                for _ in range(10):
                    m(x)
                torch.cuda.synchronize(); t0 = time.time()
                for _ in range(n):
                    m(x)
                torch.cuda.synchronize()
            out['ms_per_xray'] = (time.time() - t0) / n * 1000
            del m, x
            run.free_gpu()
    except Exception as e:
        out['error'] = str(e)[:100]
    return out
