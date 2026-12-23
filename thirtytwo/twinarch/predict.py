"""Scores and learned boxes of a trained classifier, with optional test-time augmentation."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .augment import TTA_VIEWS, flip_offsets
from .dataset import ArchDS, collate
from .engine import amp_ctx, barrier, to_dev


def read_keys(p):
    return set(x.strip() for x in Path(p).read_text().splitlines() if x.strip())


@torch.no_grad()
def predict(core, df, args, device, use_amp, cache=None, tta=1):
    """probabilities per tooth; with tta > 1 they are averaged over that many fixed views (boxes: identity view)"""
    out = predict_view(core, df, args, device, use_amp, cache, None)
    if tta > 1 and len(out[0]):
        ps = [out[1]]
        for view in TTA_VIEWS[1:tta]:
            o = predict_view(core, df, args, device, use_amp, cache, view)
            assert np.array_equal(o[0], out[0])
            ps.append(o[1])
        out = (out[0], np.mean(ps, 0), out[2], out[3])
    return out


@torch.no_grad()
def predict_view(core, df, args, device, use_amp, cache=None, view=None):
    ds = ArchDS(df, args.crop_h, args.crop_w, False, args.max_teeth, cache=cache, view=view)
    dl = DataLoader(ds, batch_size=args.img_bs * 2, shuffle=False, num_workers=args.workers, collate_fn=collate)
    core.eval()
    ids, probs, ys, boxes = [], [], [], {}
    for b in dl:
        b = to_dev(b, device)
        with amp_ctx(use_amp):
            logit, bxs = core(b['x'], b['fdi'], b['twin'], b['rel'], b['mask'])
        p = torch.sigmoid(logit.float())
        keep = b['mask'] & (b['gt_only'] == 0)
        q = (b['fdi'][keep].cpu().numpy() // 8) + 1
        flip = np.isin(q, (2, 3))
        for src, box in bxs.items():
            bx = box.float()[keep].cpu().numpy()                     # canonical frame
            bx[flip] = flip_offsets(bx[flip])                        # back to the original image frame
            boxes.setdefault(src, []).append(bx)
        ids.append(b['ids'][keep].cpu().numpy())
        probs.append(p[keep].cpu().numpy())
        ys.append(b['y'][keep].cpu().numpy())
    if not ids:
        return np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros((0, 4)), {}
    return (np.concatenate(ids), np.concatenate(probs), np.concatenate(ys),
            {k: np.concatenate(v) for k, v in boxes.items()})


def pred_frame(ids, probs, bxs):
    """one row per tooth: probabilities, and the learned box offsets (b* = token head, s* = spatial map head)"""
    cols = dict(crop_id=ids, p_caries=probs[:, 0], p_deep=probs[:, 1], p_peri=probs[:, 2], p_impacted=probs[:, 3])
    for src, pre in (('token', 'b'), ('map', 's')):
        if src in bxs:
            for d in range(4):
                for k, e in enumerate(('x1', 'y1', 'x2', 'y2')):
                    cols[f'{pre}{d}_{e}'] = bxs[src][:, d, k]
    return pd.DataFrame(cols)


def pred_keys_of(spec, args):
    name, kp = spec.split('=', 1)
    keys = sorted(read_keys(kp))
    return name, (keys[:args.max_images] if args.max_images else keys)


def run_predict_only(core, df, args, device, use_amp, rank, world, out):
    """score every --pred-keys set with the weights in --weights; each GPU takes every world-th X-ray"""
    core.load_state_dict(torch.load(args.weights, map_location=device))
    for spec in args.pred_keys:
        name, keys = pred_keys_of(spec, args)
        mine = set(keys[rank::world])
        dfp = df[df['image_key'].isin(mine) & (df['gt_only'] == 0)]
        t0 = time.time()
        ids, probs, _, bxs = predict(core, dfp, args, device, use_amp, None, tta=args.tta)
        part = out / (f'pred_{name}.part{rank}.csv' if world > 1 else f'pred_{name}.csv')
        pred_frame(ids, probs, bxs).to_csv(part, index=False)
        print(f'[twinarch] rank {rank}: {name} {len(ids)} teeth of {len(mine)} X-rays, {args.tta} view(s), '
              f'{time.time() - t0:.0f}s', flush=True)
    barrier(world)
    if rank == 0:
        for spec in args.pred_keys:
            name = spec.split('=', 1)[0]
            if world > 1:
                parts = [out / f'pred_{name}.part{r}.csv' for r in range(world)]
                pd.concat([pd.read_csv(q) for q in parts], ignore_index=True).to_csv(out / f'pred_{name}.csv', index=False)
                for q in parts:
                    q.unlink()
            print(f'[twinarch] wrote {out / f"pred_{name}.csv"}', flush=True)
        (out / 'log.json').write_text(json.dumps(dict(args=vars(args), predict_only=True), indent=1))
