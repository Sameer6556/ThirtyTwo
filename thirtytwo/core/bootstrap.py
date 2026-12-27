"""Paired bootstrap over X-rays: is one model really better than another?"""

import numpy as np

from .geometry import xywh_to_xyxy

COCO_IOUS = np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)   # as pycocotools

COCO_RECS = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)


def coco_iou(d, g):
    """pycocotools bbIou for xywh boxes without crowd, with its exact float operations. D x G."""
    dx, dy, dw, dh = (d[:, i:i + 1] for i in range(4))
    gx, gy, gw, gh = (g[None, :, i] for i in range(4))
    w = np.minimum(dw + dx, gw + gx) - np.maximum(dx, gx)
    h = np.minimum(dh + dy, gh + gy) - np.maximum(dy, gy)
    i = w * h
    with np.errstate(divide='ignore', invalid='ignore'):
        o = i / (dw * dh + gw * gh - i)
    return np.where((w > 0) & (h > 0), o, 0.0)


class CocoBoot:
    """Diagnosis AP / AP50 exactly as fast_ap (pycocotools, area 'all', best 100 per X-ray and class), but fast
    for bootstraps: every X-ray is matched once (matching only looks inside one X-ray), and a resample of X-rays
    only concatenates the cached matches, in the order pycocotools would see them."""

    def __init__(self, gt_records, preds, keys, cats=(1, 2, 3, 4), max_det=100):
        self.keys, self.cats = list(keys), tuple(cats)
        ks = set(self.keys)
        gt_by = {r['key']: r for r in gt_records if r['key'] in ks}
        P = {}
        for x in preds:
            if x['image_key'] in ks:
                P.setdefault((x['image_key'], int(x['d']) + 1), []).append(x)
        self.cache = {}
        for k in ks:
            anns = [a for a in gt_by[k]['anns'] if 'd' in a] if k in gt_by else []
            for c in self.cats:
                gb = [xywh_to_xyxy(a['box']) for a in anns if a['d'] + 1 == c]   # same round trip as fast_ap
                g = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in gb], float).reshape(-1, 4)
                ps = P.get((k, c), [])
                d = np.array([[p['box'][0], p['box'][1], p['box'][2] - p['box'][0], p['box'][3] - p['box'][1]]
                              for p in ps], float).reshape(-1, 4)
                s = np.array([float(p['score']) for p in ps], float)
                self.cache[(k, c)] = self._match(g, d, s, max_det)

    @staticmethod
    def _match(g, d, s, max_det):
        """pycocotools evaluateImg: detections by score (stable), best max_det, then per IoU threshold each
        detection takes the unmatched box with the highest IoU >= threshold (the last one on ties)"""
        order = np.argsort(-s, kind='mergesort')[:max_det]
        s, d = s[order], d[order]
        m = np.zeros((len(COCO_IOUS), len(s)), bool)
        if len(s) and len(g):
            ious = coco_iou(d, g)
            for t, thr in enumerate(COCO_IOUS):
                thr = min(thr, 1 - 1e-10)
                free = np.ones(len(g), bool)
                for j in range(len(s)):
                    ok = free & (ious[j] >= thr)
                    if ok.any():
                        cand = np.flatnonzero(ok)
                        v = ious[j, cand]
                        free[cand[np.flatnonzero(v == v.max())[-1]]] = False
                        m[t, j] = True
        return s, m, len(g)

    def ap(self, sample=None):
        """(AP, AP50) in % over the X-rays sample (indices into keys, repeats allowed; None = all of them)"""
        idx = range(len(self.keys)) if sample is None else sample
        named = sorted((f'{self.keys[j]}#{i}', self.keys[j]) for i, j in enumerate(idx))   # pycocotools image order
        ks = [k for _, k in named]
        per_cat = []
        for c in self.cats:
            parts = [self.cache[(k, c)] for k in ks]
            ngt = sum(p[2] for p in parts)
            if ngt == 0:
                continue                      # no box of this class in the resample: left out, as pycocotools
            S = np.concatenate([p[0] for p in parts])
            q = np.zeros((len(COCO_IOUS), len(COCO_RECS)))
            if len(S):
                M = np.concatenate([p[1] for p in parts], axis=1)[:, np.argsort(-S, kind='mergesort')]
                tp = np.cumsum(M, axis=1).astype(float)
                fp = np.cumsum(~M, axis=1).astype(float)
                rc = tp / ngt
                pr = tp / (fp + tp + np.spacing(1))
                pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                nd = pr.shape[1]
                for t in range(len(COCO_IOUS)):
                    ii = np.searchsorted(rc[t], COCO_RECS, side='left')
                    ok = ii < nd
                    q[t, ok] = pr[t, ii[ok]]
            per_cat.append(q)
        if not per_cat:
            return 0.0, 0.0
        P = np.stack(per_cat)
        return 100 * float(P.mean()), 100 * float(P[:, 0].mean())


def paired_bootstrap(gt_records, preds_by_name, keys, ref, n_boot=500, seed=0):
    """Image-level paired bootstrap of the diagnosis AP: every resample draws len(keys) X-rays with replacement
    and scores ALL models on that same set, so model differences are paired. Returns, per model, the observed
    AP/AP50 difference to `ref` and its 95% interval. Same resamples for the same keys and seed."""
    keys = list(keys)
    boots = {n: CocoBoot(gt_records, P, keys) for n, P in preds_by_name.items()}
    obs = {n: b.ap() for n, b in boots.items()}
    rng = np.random.default_rng(seed)
    diffs = {n: [] for n in preds_by_name if n != ref}
    for _ in range(n_boot):
        sample = rng.integers(0, len(keys), len(keys))
        r0 = boots[ref].ap(sample)
        for n in diffs:
            a = boots[n].ap(sample)
            diffs[n].append((a[0] - r0[0], a[1] - r0[1]))
    out = {}
    for n, v in diffs.items():
        v = np.array(v)
        out[n] = dict(AP=round(float(obs[n][0]), 2), dAP=round(float(obs[n][0] - obs[ref][0]), 2),
                      dAP_ci=f'[{np.percentile(v[:, 0], 2.5):+.1f}, {np.percentile(v[:, 0], 97.5):+.1f}]',
                      dAP_lo=round(float(np.percentile(v[:, 0], 2.5)), 2), dAP_hi=round(float(np.percentile(v[:, 0], 97.5)), 2),
                      AP50=round(float(obs[n][1]), 2), dAP50=round(float(obs[n][1] - obs[ref][1]), 2),
                      dAP50_ci=f'[{np.percentile(v[:, 1], 2.5):+.1f}, {np.percentile(v[:, 1], 97.5):+.1f}]',
                      p_better=round(float((v[:, 0] > 0).mean()), 3))
    return out
