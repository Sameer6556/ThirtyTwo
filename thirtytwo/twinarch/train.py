"""Train the tooth classifier.

2 GPUs:  torchrun --standalone --nproc_per_node=2 -m thirtytwo.twinarch.train ...
1 GPU :  python -m thirtytwo.twinarch.train ...
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..core.labels import LABEL_COLS as LABELS
from .augment import TTA_VIEWS
from .dataset import ArchDS, MixSampler, collate, preload
from .engine import WeightEMA, amp_ctx, barrier, macro_ap, make_scaler, profile, seed_all, setup_ddp, to_dev
from .model import TwinArch
from .predict import pred_frame, pred_keys_of, predict, read_keys, run_predict_only


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--train-keys', default='', help='image keys to train on (required unless --predict-only)')
    ap.add_argument('--val-keys', default='', help='image keys for checkpoint selection (required unless --predict-only)')
    ap.add_argument('--pred-keys', nargs='*', default=[], help='name=path pairs')
    ap.add_argument('--variant', default='full', choices=['single', 'twin', 'arch', 'full'])
    ap.add_argument('--backbone', default='convnext_nano.in12k_ft_in1k')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--img-bs', type=int, default=2, help='X-rays per GPU per step')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--head-lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--max-teeth', type=int, default=48)
    ap.add_argument('--crop-h', type=int, default=384)
    ap.add_argument('--crop-w', type=int, default=224)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--max-images', type=int, default=0, help='smoke test: cap X-rays per split')
    ap.add_argument('--no-cache', action='store_true', help='read crops from disk every time')
    ap.add_argument('--drop-path', type=float, default=0.1, help='stochastic depth in the encoder')
    ap.add_argument('--ema', type=float, default=0.997, help='weight averaging decay, 0 = off')
    ap.add_argument('--box-targets', default='', help='csv with the annotated-box offsets per tooth (core.boxes.box_targets)')
    ap.add_argument('--box-w', type=float, default=4.0, help='weight of the learned-box loss')
    ap.add_argument('--box-src', default='both', choices=['token', 'map', 'both'],
                    help='learned boxes from the pooled tooth token, from the spatial feature map, or both '
                         '(two detached heads trained side by side; pred files get b* and s* columns)')
    ap.add_argument('--predict-only', action='store_true', help='no training: load --weights and write predictions')
    ap.add_argument('--weights', default='', help='state dict for --predict-only (a best.pt of an earlier run)')
    ap.add_argument('--tta', type=int, default=1, help='test-time augmentation: average over this many fixed views '
                                                        '(1 = off, up to 5: identity, zoom in/out, rotate +/-3 deg)')
    ap.add_argument('--pool-ratio', type=float, default=1.0,
                    help='self-training: pseudo-labelled X-rays (manifest rows with w < 1) drawn per annotated X-ray in '
                         'each epoch; 0 = the whole pool every epoch')
    a = ap.parse_args(argv)
    if not a.predict_only and not (a.train_keys and a.val_keys):
        ap.error('--train-keys and --val-keys are required for training')
    if a.predict_only and not a.weights:
        ap.error('--predict-only needs --weights')
    a.tta = max(1, min(int(a.tta), len(TTA_VIEWS)))
    return a


def main(argv=None):
    args = get_args(argv)
    rank, world, local = setup_ddp()
    cuda = torch.cuda.is_available()
    device = torch.device(f'cuda:{local}' if cuda else 'cpu')
    use_amp = cuda
    torch.backends.cudnn.benchmark = False   # batch shapes change every step (teeth per X-ray)
    seed_all(args.seed + rank)
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    barrier(world)

    df = pd.read_csv(args.manifest)
    if 'w' in df:      # per-tooth loss weight: 1 = annotated, < 1 = the teacher's soft labels (self-training)
        df['w'] = df['w'].fillna(1.0)
    if not os.path.exists(df['crop_path'].iloc[0]):   # crops unpacked somewhere else: <manifest dir>/<split>/<file>
        base = Path(args.manifest).parent
        df['crop_path'] = [str(base / Path(p).parent.name / Path(p).name) for p in df['crop_path']]
    missing = [p for p in df['crop_path'].iloc[::max(1, len(df) // 200)] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'{len(missing)} sampled crops are missing, e.g. {missing[0]}')
    kw = dict(pretrained=not (args.no_pretrained or args.predict_only), dim=args.dim, layers=args.layers,
              heads=args.heads, drop_path=args.drop_path, box_src=args.box_src)
    if args.predict_only:
        core = TwinArch(args.backbone, args.variant, **kw).to(device)
        run_predict_only(core, df, args, device, use_amp, rank, world, out)
        barrier(world)
        if world > 1:
            dist.destroy_process_group()
        return

    tr_keys, va_keys = read_keys(args.train_keys), read_keys(args.val_keys)
    if args.max_images:
        tr_keys = set(sorted(tr_keys)[:args.max_images])
        va_keys = set(sorted(va_keys)[:args.max_images])
    tr = df[df['image_key'].isin(tr_keys)]
    va = df[df['image_key'].isin(va_keys) & (df['gt_only'] == 0)]   # GT-only crops are for training only
    weighted = 'w' in tr and bool((tr['w'] < 1).any())
    lab = tr[tr['w'] >= 1] if weighted else tr       # class balance from the annotated teeth only
    pos = lab[LABELS].values.sum(0)
    pw = np.clip(np.sqrt((len(lab) - pos) / np.maximum(pos, 1)), 1.0, 10.0)
    if rank == 0:
        print(f'[twinarch] variant={args.variant} backbone={args.backbone} world={world} '
              f'train_xrays={lab.image_key.nunique()} teeth={len(lab)} val_xrays={va.image_key.nunique()} '
              f'pos={np.round(pos, 1).tolist()} pos_weight={np.round(pw, 2).tolist()}', flush=True)
        if weighted:
            pl = tr[tr['w'] < 1]
            print(f'[twinarch] + {pl.image_key.nunique()} pseudo-labelled X-rays ({len(pl)} teeth, weight '
                  f'{pl.w.mean():.2f}, mean soft label {np.round(pl[LABELS].values.mean(0), 3).tolist()}), '
                  f'{args.pool_ratio:g} per annotated X-ray each epoch', flush=True)
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)

    if rank == 0:
        model = TwinArch(args.backbone, args.variant, **kw)
    barrier(world)
    if rank != 0:
        model = TwinArch(args.backbone, args.variant, **kw)
    model = model.to(device)
    core = model
    if world > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None)
        core = model.module

    cache = None
    if not args.no_cache:
        t_c = time.time()
        keys_all = set(tr_keys) | set(va_keys)
        for spec in args.pred_keys:
            keys_all |= read_keys(spec.split('=', 1)[1])
        cdf = df[df['image_key'].isin(keys_all)]
        if 'w' in cdf:      # pseudo-labelled X-rays are too many for RAM: they are read from disk
            cdf = cdf[cdf['w'] >= 1]
        cache = preload(cdf['crop_path'].unique(), args.crop_h, args.crop_w)
        if rank == 0:
            print(f'[twinarch] cached {len(cache)} crops in RAM in {time.time() - t_c:.0f}s', flush=True)
    boxes = None
    if args.box_targets and os.path.exists(args.box_targets):
        bt_df = pd.read_csv(args.box_targets)
        tcols = [f't{d}_{k}' for d in range(4) for k in ('x1', 'y1', 'x2', 'y2')]
        mcols = [f'm{d}' for d in range(4)]
        boxes = {int(c): (t.reshape(4, 4).astype(np.float32), mk.astype(np.float32))
                 for c, t, mk in zip(bt_df['crop_id'], bt_df[tcols].values, bt_df[mcols].values)}
        if rank == 0:
            print(f'[twinarch] box targets for {len(boxes)} teeth', flush=True)
    ds_tr = ArchDS(tr, args.crop_h, args.crop_w, True, args.max_teeth, seed=args.seed + 100 * rank, cache=cache,
                   boxes=boxes)
    if any(ds_tr.is_pool):
        sampler = MixSampler(ds_tr.is_pool, args.pool_ratio, world, rank, args.seed)
        if rank == 0:
            print(f'[twinarch] each epoch: {len(sampler.lab)} annotated + {sampler.n_pool} pseudo-labelled X-rays',
                  flush=True)
    else:
        sampler = DistributedSampler(ds_tr, num_replicas=world, rank=rank, shuffle=True, seed=args.seed,
                                     drop_last=True) if world > 1 else None
    dl_tr = DataLoader(ds_tr, batch_size=args.img_bs, sampler=sampler, shuffle=sampler is None,
                       num_workers=args.workers, pin_memory=cuda, drop_last=True, collate_fn=collate,
                       persistent_workers=args.workers > 0)
    enc_ids = {id(p) for p in core.enc.parameters()}
    # box heads are clipped on their own: a large box gradient must not shrink the diagnosis update
    box_ids = {id(p) for nm in ('box_head', 'box_reduce', 'box_map') if getattr(core, nm, None) is not None
               for p in getattr(core, nm).parameters()}
    main_params = [p for p in core.parameters() if id(p) not in box_ids]
    box_params = [p for p in core.parameters() if id(p) in box_ids]
    opt = torch.optim.AdamW([{'params': list(core.enc.parameters()), 'lr': args.lr},
                             {'params': [p for p in core.parameters() if id(p) not in enc_ids], 'lr': args.head_lr}],
                            weight_decay=args.wd)
    steps, warm = max(1, args.epochs * len(dl_tr)), max(1, len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = make_scaler(use_amp)
    ema = WeightEMA(core, args.ema) if (args.ema > 0 and rank == 0) else None   # ranks hold identical weights

    best, log = -1.0, []
    for ep in range(args.epochs):
        t0 = time.time()
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        tot, nb = 0.0, 0
        for b in dl_tr:
            b = to_dev(b, device)
            with amp_ctx(use_amp):
                logits, boxes = model(b['x'], b['fdi'], b['twin'], b['rel'], b['mask'])
            m = b['mask']
            x, y = logits.float()[m], b['y'][m]
            if weighted:
                # annotated teeth: class-balanced BCE as before. Pseudo-labelled teeth: plain BCE on the teacher's
                # soft label (it is already class-balanced) times their weight w
                wm = b['w'][m]
                is_lab = (wm >= 1).float()[:, None]
                pwm = is_lab * pos_weight[None, :] + (1 - is_lab)
                bce = pwm * y * F.softplus(-x) + (1 - y) * F.softplus(x)
                loss = (bce.mean(-1) * wm).sum() / wm.sum().clamp(min=1e-6)
            else:
                loss = F.binary_cross_entropy_with_logits(x, y, pos_weight=pos_weight)
            bmk = b['bm'] * m.unsqueeze(-1).float()                     # only real teeth that have that disease
            for box in boxes.values():                                  # detached heads: no effect on diagnosis
                l1 = F.smooth_l1_loss(box.float(), b['bt'], beta=0.02, reduction='none').sum(-1)
                loss = loss + args.box_w * (l1 * bmk).sum() / bmk.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(main_params, 1.0)
            if box_params:
                torch.nn.utils.clip_grad_norm_(box_params, 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:   # a skipped step lowers the scale; keep the schedule in sync
                sched.step()
            if ema is not None:
                ema.update(core)
            tot += float(loss.detach())
            nb += 1
        if rank == 0:
            evm = ema.module if ema is not None else core
            ids, probs, ys, _ = predict(evm, va, args, device, use_amp, cache)
            mAP, per = macro_ap(ys, probs) if len(ids) else (0.0, [])
            if mAP > best:
                best = mAP
                torch.save(evm.state_dict(), out / 'best.pt')
            rec = dict(epoch=ep, loss=round(tot / max(nb, 1), 4), val_macro_ap=round(mAP, 4),
                       per_class=[round(v, 4) for v in per], sec=round(time.time() - t0, 1))
            log.append(rec)
            print(json.dumps(rec), flush=True)
        barrier(world)

    if rank == 0:
        if not (out / 'best.pt').exists():
            torch.save(core.state_dict(), out / 'best.pt')
        core.load_state_dict(torch.load(out / 'best.pt', map_location=device))
        prof = profile(core, args, device, use_amp)
        print('[twinarch] efficiency', json.dumps(prof), flush=True)
        for spec in args.pred_keys:
            name, keys = pred_keys_of(spec, args)
            dfp = df[df['image_key'].isin(set(keys)) & (df['gt_only'] == 0)]
            ids, probs, _, bxs = predict(core, dfp, args, device, use_amp, cache, tta=args.tta)
            pred_frame(ids, probs, bxs).to_csv(out / f'pred_{name}.csv', index=False)
            print(f'[twinarch] wrote {out / f"pred_{name}.csv"} rows={len(ids)}', flush=True)
        (out / 'log.json').write_text(json.dumps(dict(args=vars(args), best_val_macro_ap=best, efficiency=prof,
                                                      log=log), indent=1))
    barrier(world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
