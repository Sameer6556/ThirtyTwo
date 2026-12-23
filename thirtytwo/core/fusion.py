"""Weighted boxes fusion (WBF) of several models' findings."""

import numpy as np

try:   # numba is in the Kaggle image; without it the same algorithm runs in numpy (~6x slower, same result)
    from numba import njit as _njit
except Exception:
    _njit = None


def _wbf_group_np(S, B, thr):
    """one X-ray and disease: boxes B (sorted by weighted score S, highest first) -> clusters as running sums"""
    n = len(S)
    fused, acc = np.empty((n, 4)), np.empty((n, 4))
    ssum, cnt, area, top = np.empty(n), np.zeros(n, np.int64), np.empty(n), np.empty(n, np.int64)
    k = 0
    for i in range(n):
        b = B[i]
        j = -1
        ab = (b[2] - b[0]) * (b[3] - b[1])
        if k:
            f = fused[:k]
            iw = np.minimum(f[:, 2], b[2]) - np.maximum(f[:, 0], b[0])
            ih = np.minimum(f[:, 3], b[3]) - np.maximum(f[:, 1], b[1])
            inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
            iou = inter / np.maximum(area[:k] + ab - inter, 1e-9)
            j = int(np.argmax(iou))
            if iou[j] <= thr:
                j = -1
        s = S[i]
        if j >= 0:
            acc[j] += s * b
            ssum[j] += s
            cnt[j] += 1
            fb = acc[j] / max(ssum[j], 1e-12)
            fused[j] = fb
            area[j] = (fb[2] - fb[0]) * (fb[3] - fb[1])
        else:
            fused[k], acc[k], ssum[k], cnt[k], area[k], top[k] = b, s * b, s, 1, ab, i
            k += 1
    return fused[:k], ssum[:k], cnt[:k], top[:k]


if _njit is not None:
    @_njit(cache=False)
    def _wbf_group_nb(S, B, thr):
        n = S.shape[0]
        fused = np.empty((n, 4))
        acc = np.empty((n, 4))
        ssum = np.empty(n)
        cnt = np.zeros(n, np.int64)
        area = np.empty(n)
        top = np.empty(n, np.int64)
        k = 0
        for i in range(n):
            bx1, by1, bx2, by2 = B[i, 0], B[i, 1], B[i, 2], B[i, 3]
            ab = (bx2 - bx1) * (by2 - by1)
            best = -1.0
            j = -1
            for c in range(k):
                iw = min(fused[c, 2], bx2) - max(fused[c, 0], bx1)
                ih = min(fused[c, 3], by2) - max(fused[c, 1], by1)
                inter = max(iw, 0.0) * max(ih, 0.0)
                den = area[c] + ab - inter
                if den < 1e-9:
                    den = 1e-9
                iou = inter / den
                if iou > best:
                    best = iou
                    j = c
            if j >= 0 and best <= thr:
                j = -1
            s = S[i]
            if j >= 0:
                for q in range(4):
                    acc[j, q] += s * B[i, q]
                ssum[j] += s
                cnt[j] += 1
                den = ssum[j] if ssum[j] > 1e-12 else 1e-12
                for q in range(4):
                    fused[j, q] = acc[j, q] / den
                area[j] = (fused[j, 2] - fused[j, 0]) * (fused[j, 3] - fused[j, 1])
            else:
                for q in range(4):
                    fused[k, q] = B[i, q]
                    acc[k, q] = s * B[i, q]
                ssum[k] = s
                cnt[k] = 1
                area[k] = ab
                top[k] = i
                k += 1
        return fused[:k].copy(), ssum[:k].copy(), cnt[:k].copy(), top[:k].copy()
else:
    _wbf_group_nb = None


def wbf(pred_lists, weights=None, iou_thr=0.55):
    """Weighted boxes fusion (Solovyev et al. 2021; same result as ensemble_boxes 1.0.9 with conf_type='avg'),
    per X-ray and disease. Boxes of the models are clustered (IoU > iou_thr with the running fused box), the fused
    box is the score-weighted mean of its cluster and the score is the mean weighted score times
    min(#models, #boxes) / sum(weights), so a box that only one model found keeps a lower score.
    The FDI labels come from the best box of the cluster."""
    w = np.ones(len(pred_lists)) if weights is None else np.asarray(weights, float)
    groups = {}
    for t, P in enumerate(pred_lists):
        wt = w[t]
        for p in P:
            groups.setdefault((p['image_key'], int(p['d'])), []).append((float(p['score']) * wt, p))
    global _wbf_group_nb
    fn = _wbf_group_nb if _wbf_group_nb is not None else _wbf_group_np
    out = []
    n_models, wsum = len(w), float(w.sum())
    for (key, d), items in groups.items():
        items.sort(key=lambda z: -z[0])
        n = len(items)
        S = np.fromiter((x[0] for x in items), float, n)
        B = np.array([x[1]['box'] for x in items], float).reshape(n, 4)
        try:
            fused, ssum, cnt, top = fn(S, B, float(iou_thr))
        except Exception:
            if fn is _wbf_group_np:
                raise
            print('   numba WBF failed, using the numpy version (same result, slower)')
            _wbf_group_nb, fn = None, _wbf_group_np
            fused, ssum, cnt, top = fn(S, B, float(iou_thr))
        for j in range(len(ssum)):
            t = items[top[j]][1]
            out.append(dict(image_key=key, box=[float(v) for v in fused[j]], q=t.get('q', 1), n=t.get('n', 1),
                            d=d, score=float(ssum[j] / cnt[j] * min(n_models, cnt[j]) / wsum), src='wbf'))
    return out
