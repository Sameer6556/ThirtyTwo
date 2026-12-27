"""Training utilities: distributed setup, weight averaging, mixed precision and model cost."""

import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from .constants import REL_OTHER


def setup_ddp():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        local = int(os.environ.get('LOCAL_RANK', 0))
        try:
            if torch.cuda.is_available():
                dist.init_process_group(backend=backend, device_id=torch.device(f'cuda:{local}'))
            else:
                dist.init_process_group(backend=backend)
        except TypeError:          # older torch without device_id
            dist.init_process_group(backend=backend)
        rank, local = dist.get_rank(), int(os.environ.get('LOCAL_RANK', 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def barrier(world):
    if world > 1:
        dist.barrier()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class WeightEMA:
    """running average of the weights; validation, checkpoint and predictions use the averaged copy"""
    def __init__(self, model, decay):
        import copy
        self.decay, self.n = decay, 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))   # short warm-up so early weights are not frozen in
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1 - d)
            else:
                v.copy_(src[k])


def amp_ctx(enabled):
    if enabled:
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    import contextlib
    return contextlib.nullcontext()


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def macro_ap(y, p):
    from sklearn.metrics import average_precision_score
    aps = [average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if y[:, k].sum() > 0]
    return (float(np.mean(aps)) if aps else 0.0), aps


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def profile(core, args, device, use_amp, n_teeth=28):
    """params, GFLOPs and latency for the classifier part on one X-ray with n_teeth teeth"""
    core.eval()
    pad_was, core.pad_to = core.pad_to, 1
    T = n_teeth
    x = torch.randn(1, T, 1, args.crop_h, args.crop_w, device=device)
    fdi = torch.arange(T, device=device).clamp(max=31).unsqueeze(0)
    twin = torch.full((1, T), -1, dtype=torch.long, device=device)
    rel = torch.full((1, T, T), REL_OTHER, dtype=torch.long, device=device)
    mask = torch.ones(1, T, dtype=torch.bool, device=device)
    out = dict(params_M=sum(p.numel() for p in core.parameters()) / 1e6, teeth=T)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            core(x, fdi, twin, rel, mask)
        out['GFLOPs_per_xray'] = fc.get_total_flops() / 1e9
    except Exception as e:
        out['GFLOPs_per_xray'] = None
        out['flop_error'] = str(e)[:200]
    if device.type == 'cuda':
        for _ in range(3):
            with amp_ctx(use_amp):
                core(x, fdi, twin, rel, mask)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            with amp_ctx(use_amp):
                core(x, fdi, twin, rel, mask)
        torch.cuda.synchronize()
        out['ms_per_xray'] = (time.time() - t0) / 20 * 1000
    core.pad_to = pad_was
    return out
