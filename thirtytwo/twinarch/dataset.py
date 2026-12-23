"""One X-ray = one set of tooth crops with their labels, twins and relations."""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..core.labels import LABEL_COLS as LABELS
from ..core.labels import TWIN_Q
from .augment import augment, flip_offsets, sample_photo, tooth_frame, tta_matrix, warp_offsets
from .constants import ANTAG_Q, MEAN, REL_ANTAG, REL_NEIGH, REL_OTHER, REL_QUAD, REL_SELF, REL_TWIN, STD


def load_crop(path, H, W):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return np.zeros((H, W), np.float32)
    if im.shape != (H, W):
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32) / 255.0


def preload(paths, H, W):
    """read every crop once into RAM as uint8; DataLoader workers share it after fork"""
    cache = {}
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            im = np.zeros((H, W), np.uint8)
        elif im.shape != (H, W):
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        cache[str(p)] = im
    return cache


def twin_index(qs, ns, gt_only):
    """index of the contralateral twin inside the same X-ray (prefer detected teeth), else -1"""
    T = len(qs)
    out = np.full(T, -1, np.int64)
    for i in range(T):
        cand = [j for j in range(T) if j != i and qs[j] == TWIN_Q[int(qs[i])] and ns[j] == ns[i]]
        if cand:
            cand.sort(key=lambda j: gt_only[j])
            out[i] = cand[0]
    return out


def relations(qs, ns):
    qs = np.asarray(qs, np.int64)
    ns = np.asarray(ns, np.int64)
    qi, qj = qs[:, None], qs[None, :]
    ni, nj = ns[:, None], ns[None, :]
    twin_q = np.vectorize(TWIN_Q.get)(qs)[:, None] if len(qs) else qs[:, None]
    antag_q = np.vectorize(ANTAG_Q.get)(qs)[:, None] if len(qs) else qs[:, None]
    R = np.full((len(qs), len(qs)), REL_OTHER, np.int64)
    R[qi == qj] = REL_QUAD
    R[(qj == antag_q) & (nj == ni)] = REL_ANTAG
    R[(qi == qj) & (np.abs(ni - nj) == 1)] = REL_NEIGH
    R[(qj == twin_q) & (nj == ni)] = REL_TWIN
    np.fill_diagonal(R, REL_SELF)
    return R


class ArchDS(Dataset):
    """One item = one X-ray with all its tooth crops. df has one row per crop:
    image_key (the X-ray), crop_id, crop_path, q and n (quadrant 1-4 and tooth 1-8), x1 y1 x2 y2 (the tooth in the
    X-ray), det_conf, gt_only (1 = annotated, but missed by the tooth detector), the labels y_caries, y_deep, y_peri and
    y_impacted, and optionally w (loss weight, below 1 for pseudo-labelled X-rays)."""
    def __init__(self, df, H, W, train, max_teeth=48, seed=0, cache=None, boxes=None, view=None):
        self.groups = [g.reset_index(drop=True) for _, g in df.groupby('image_key', sort=True)]
        self.H, self.W, self.train, self.max_teeth, self.seed = H, W, train, max_teeth, seed
        self.cache = cache
        self.boxes = boxes    # {crop_id: (offsets [4 diseases, 4 edges], mask [4])} in the original image frame
        self.view = tta_matrix(view, H, W) if not train else None   # fixed test-time view
        # X-rays whose teeth carry the teacher's soft labels (weight w < 1) instead of annotations
        self.is_pool = [bool('w' in g and (g['w'] < 1).any()) for g in self.groups]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        g = self.groups[i]
        if len(g) > self.max_teeth:
            g = g.sort_values(['gt_only', 'det_conf'], ascending=[False, False]).head(self.max_teeth)
            g = g.reset_index(drop=True)
        rng = np.random.default_rng() if self.train else None
        photo = sample_photo(rng) if self.train else None
        qs, ns = g['q'].values.astype(int), g['n'].values.astype(int)
        crops = []
        T = len(g)
        bt, bm = np.zeros((T, 4, 4), np.float32), np.zeros((T, 4), np.float32)
        ws, hs = (g['x2'] - g['x1']).values, (g['y2'] - g['y1']).values
        for i_t, (p, q, cid) in enumerate(zip(g['crop_path'], qs, g['crop_id'].values)):
            if self.cache is not None and p in self.cache:
                a = self.cache[p].astype(np.float32) / 255.0
            else:
                a = load_crop(p, self.H, self.W)
            tb = self.boxes.get(int(cid)) if self.boxes is not None else None
            if tb is not None:
                bt[i_t], bm[i_t] = tb
            if q in (2, 3):                 # canonical orientation: mirror the image-right side
                a = np.ascontiguousarray(a[:, ::-1])
                bt[i_t] = flip_offsets(bt[i_t])
            if self.train:
                a, M = augment(a, rng, photo)
                if M is not None and bm[i_t].any():
                    fr = tooth_frame(max(ws[i_t], 1.0), max(hs[i_t], 1.0), q in (1, 2), self.H, self.W)
                    for d in np.flatnonzero(bm[i_t]):
                        bt[i_t, d] = warp_offsets(bt[i_t, d], fr, M)
            elif self.view is not None:
                a = cv2.warpAffine(a, self.view, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            crops.append((a - MEAN) / STD)
        return dict(x=np.stack(crops)[:, None].astype(np.float32), fdi=((qs - 1) * 8 + (ns - 1)).astype(np.int64),
                    twin=twin_index(qs, ns, g['gt_only'].values), rel=relations(qs, ns),
                    y=g[LABELS].values.astype(np.float32), ids=g['crop_id'].values.astype(np.int64),
                    gt_only=g['gt_only'].values.astype(np.int64), bt=bt, bm=bm * (1 - g['gt_only'].values[:, None]),
                    w=(g['w'].values if 'w' in g else np.ones(T)).astype(np.float32))


def collate(batch):
    B = len(batch)
    T = max(len(b['fdi']) for b in batch)
    H, W = batch[0]['x'].shape[-2:]
    x = np.zeros((B, T, 1, H, W), np.float32)
    fdi = np.zeros((B, T), np.int64)
    twin = np.full((B, T), -1, np.int64)
    rel = np.full((B, T, T), REL_OTHER, np.int64)
    y = np.zeros((B, T, 4), np.float32)
    ids = np.full((B, T), -1, np.int64)
    gto = np.ones((B, T), np.int64)
    mask = np.zeros((B, T), bool)
    bt, bm = np.zeros((B, T, 4, 4), np.float32), np.zeros((B, T, 4), np.float32)
    w = np.zeros((B, T), np.float32)
    for i, b in enumerate(batch):
        t = len(b['fdi'])
        x[i, :t], fdi[i, :t], twin[i, :t], rel[i, :t, :t] = b['x'], b['fdi'], b['twin'], b['rel']
        y[i, :t], ids[i, :t], gto[i, :t], mask[i, :t] = b['y'], b['ids'], b['gt_only'], True
        bt[i, :t], bm[i, :t], w[i, :t] = b['bt'], b['bm'], b['w']
    return {k: torch.from_numpy(v) for k, v in
            dict(x=x, fdi=fdi, twin=twin, rel=rel, y=y, ids=ids, gt_only=gto, mask=mask, bt=bt, bm=bm, w=w).items()}


class MixSampler(torch.utils.data.Sampler):
    """Self-training epochs: every annotated X-ray once plus `ratio` times as many pseudo-labelled ones, shuffled
    together and split evenly over the GPUs. The pseudo-labelled X-rays are taken in order from one random permutation
    of the pool after another, so all of them are used before any repeats."""
    def __init__(self, is_pool, ratio, world, rank, seed):
        is_pool = np.asarray(is_pool, bool)
        self.lab, self.pool = np.flatnonzero(~is_pool), np.flatnonzero(is_pool)
        n = len(self.pool) if ratio <= 0 else int(round(ratio * len(self.lab)))
        self.n_pool = min(len(self.pool), n)
        self.world, self.rank, self.seed, self.epoch = world, rank, seed, 0
        self.total = (len(self.lab) + self.n_pool) // world * world   # same number of X-rays on every GPU

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total // self.world

    def pool_part(self):
        out, start = [], self.epoch * self.n_pool
        while len(out) < self.n_pool:
            k, off = divmod(start + len(out), len(self.pool))
            perm = np.random.default_rng(self.seed + 7919 * (k + 1)).permutation(self.pool)
            out.extend(perm[off: off + self.n_pool - len(out)].tolist())
        return np.asarray(out, np.int64)

    def __iter__(self):
        idx = np.concatenate([self.lab, self.pool_part()]) if self.n_pool else self.lab.copy()
        np.random.default_rng(self.seed + 1000 * (self.epoch + 1)).shuffle(idx)   # identical on every rank
        return iter(idx[:self.total][self.rank::self.world].tolist())
