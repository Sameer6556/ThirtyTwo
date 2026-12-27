"""Leak audit: is an X-ray we score a copy of one we trained on?

DENTEX's subsets were cut from one archive of X-rays, so the same X-ray can sit in two of them. Three questions, all
answered from the pixels:

1. Are two annotated X-rays copies of each other? A validation or test X-ray with a copy in the training set of its
   split is not scored (drop_copies).
2. Which X-rays of the tooth detector's training set are copies of annotated ones? The detector that crops the
   validation and test X-rays learns only from the others (run.enum_clean).
3. Could two different annotated X-rays be of the same patient? DENTEX has no patient ids, so the most similar pairs are
   compared by keypoints (ORB + RANSAC) and shown in a picture. This one is only a check.
"""

import pickle

import numpy as np
import pandas as pd

from ..core.images import thumb_file
from ..core.parallel import pmap
from ..core.similarity import orb_inliers, pair_montage, thumb_distances
from ..core.teeth import tooth_ious
from .session import show

ORB_BELOW = 0.45  # tooth-detector X-rays up to this distance from an annotated one are also compared by keypoints
N_CONTROL = 15  # known copies that show how many keypoints the same X-ray gives


def _measure(run, ann, enum):
    """Thumbnail distances between the X-rays and keypoint matches of the most similar pairs. About 3 minutes."""
    cfg = run.cfg
    th_a = np.stack(pmap(thumb_file, [r['path'] for r in ann], workers=run.nproc)).astype(np.float32)
    d_aa = thumb_distances(th_a, th_a)
    np.fill_diagonal(d_aa, np.inf)
    if enum:
        th_e = np.stack(pmap(thumb_file, [r['path'] for r in enum], workers=run.nproc)).astype(np.float32)
        d_ea = thumb_distances(th_e, th_a)
        e_min, e_arg = d_ea.min(1), d_ea.argmin(1)
    else:
        e_min, e_arg = np.zeros(0), np.zeros(0, int)
    # the most similar annotated X-ray of every annotated one, closest pairs first
    pairs = {(int(min(i, j)), int(max(i, j))) for i, j in enumerate(d_aa.argmin(1))}
    pairs = sorted(pairs, key=lambda p: d_aa[p])[: cfg.audit_max_pairs]
    control = [(i, int(j)) for i, (d, j) in enumerate(zip(e_min, e_arg)) if d < cfg.dup_hard][:N_CONTROL]
    near = [(i, int(j)) for i, (d, j) in enumerate(zip(e_min, e_arg)) if cfg.dup_soft <= d < ORB_BELOW]
    tasks = [(ann[i]['path'], ann[j]['path']) for i, j in pairs]
    tasks += [(enum[i]['path'], ann[j]['path']) for i, j in control + near]
    inliers = pmap(orb_inliers, tasks, workers=run.nproc, chunksize=8) if cfg.audit_orb else [-1] * len(tasks)
    a, b = len(pairs), len(pairs) + len(control)
    return dict(
        ann_keys=[r['key'] for r in ann],
        enum_keys=[r['key'] for r in enum],
        th_ann=th_a,
        d_aa=d_aa,
        e_min=e_min,
        e_arg=e_arg,
        orb_pairs=[(i, j, float(d_aa[i, j]), int(n)) for (i, j), n in zip(pairs, inliers[:a])],
        orb_ctrl=[(i, j, int(n)) for (i, j), n in zip(control, inliers[a:b])],
        orb_enum=[(i, j, int(n)) for (i, j), n in zip(near, inliers[b:])],
    )


def _copy_groups(keys, close, limit):
    """{key: the other copies of the same X-ray}"""
    parent = {k: k for k in keys}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b, d in close:
        if d < limit:
            parent[root(a)] = root(b)
    groups = {}
    for k in keys:
        groups.setdefault(root(k), set()).add(k)
    return {k: g - {k} for g in groups.values() if len(g) > 1 for k in g}


def audit(run):
    """Measure once (saved in work), then set run.dup_of, run.enum_clean and run.enum_copy and print the findings."""
    ann = [r for s in ('dis_train', 'dis_val', 'dis_test') if s in run.sets for r in run.sets[s]['images']]
    enum = run.sets['enum']['images'] if 'enum' in run.sets else []
    keys = run.ann_keys = [r['key'] for r in ann]
    path = run.work / f'audit_{run.cfg.run_tag}.pkl'
    found = pickle.loads(path.read_bytes()) if path.exists() else None
    if found is None or found['ann_keys'] != keys or found['enum_keys'] != [r['key'] for r in enum]:
        with run.stage(f'audit_{run.cfg.run_tag}'):
            found = _measure(run, ann, enum)
        path.write_bytes(pickle.dumps(found))
    run.audit = found
    hard, soft = run.cfg.dup_hard, run.cfg.dup_soft

    d_aa = found['d_aa']
    close = [(keys[i], keys[j], float(d_aa[i, j])) for i, j in zip(*np.where(np.triu(d_aa < soft, 1)))]
    close.sort(key=lambda t: t[2])
    run.dup_of = _copy_groups(keys, close, hard)

    # known copies give this many keypoint inliers; a quarter of it (at least 40) flags a pair as the same X-ray
    control = [n for _, _, n in found['orb_ctrl'] if n >= 0]
    same = float(np.median(control)) if control else float('nan')
    flag = max(40.0, 0.25 * same) if control else 40.0
    e_min, e_arg = np.asarray(found['e_min']), np.asarray(found['e_arg']).astype(int)
    by_orb = {i for i, _, n in found['orb_enum'] if n >= flag}
    run.enum_clean = [r for i, (r, d) in enumerate(zip(enum, e_min)) if d >= soft and i not in by_orb]
    run.enum_copy = {}  # annotated key -> its closest copy among the tooth detector's X-rays
    for r, d, j in sorted(zip(enum, e_min, e_arg), key=lambda t: -t[1]):
        if d < hard:
            run.enum_copy[keys[j]] = r
    _report(run, ann, enum, close, same, flag, by_orb)


def _report(run, ann, enum, close, same, flag, by_orb):
    found, keys = run.audit, run.ann_keys
    hard, soft = run.cfg.dup_hard, run.cfg.dup_soft
    copies, near = [t for t in close if t[2] < hard], [t for t in close if t[2] >= hard]
    e_min = np.asarray(found['e_min'])
    print(f'\nLeak audit: {len(ann)} annotated X-rays, {len(enum)} X-rays for the tooth detector')
    print(f'1. copies among the annotated X-rays: {len(copies)} pairs, near copies: {len(near)}')
    for a, b, d in (copies + near)[:20]:
        print(f'     {a} {"=" if d < hard else "~"} {b} (distance {d:.3f})')
    quant = np.percentile(found['d_aa'].min(1), [0, 1, 5, 50])
    print('   distance to the most similar other X-ray: min %.3f, 1%% %.3f, 5%% %.3f, median %.3f' % tuple(quant))
    print(f'2. X-rays of the tooth detector that are copies of annotated ones: {int((e_min < hard).sum())}, near copies '
          f'{int(((e_min >= hard) & (e_min < soft)).sum())}, found by keypoints {len(by_orb)}. The clean tooth detector '
          f'learns from the other {len(run.enum_clean)}.')
    orb = [t for t in found['orb_pairs'] if t[3] >= 0]
    if orb:
        n = np.array([t[3] for t in orb])
        hits = sorted((t for t in orb if t[3] >= flag and t[2] >= hard), key=lambda t: -t[3])
        print(f'3. keypoint matches of the {len(orb)} most similar pairs: median {np.median(n):.0f}, max {n.max()}; the '
              f'same X-ray gives {same:.0f}. Pairs with {flag:.0f} or more (possibly the same patient): {len(hits)}')
        for i, j, d, m in hits[:15]:
            print(f'     {keys[i]} ~ {keys[j]} (distance {d:.3f}, {m} matches)')
    rows = [dict(kind='copy' if d < hard else 'near copy', key_a=a, key_b=b, distance=round(d, 4)) for a, b, d in close]
    rows += [dict(kind='most similar pair, ORB', key_a=keys[i], key_b=keys[j], distance=round(d, 4), orb_inliers=m)
             for i, j, d, m in found['orb_pairs']]
    pd.DataFrame(rows).to_csv(run.work / f'audit_{run.cfg.run_tag}_pairs.csv', index=False)
    picture = run.work / f'audit_{run.cfg.run_tag}_pairs.jpg'
    if not picture.exists():
        path = {r['key']: r['path'] for r in ann}
        rows = [(path[a], path[b], f'{a} | {b} | distance {d:.3f}') for a, b, d in copies[:4] + near[:6]]
        most = sorted((t for t in orb if t[2] >= hard), key=lambda t: -t[3])[:8]
        rows += [(ann[i]['path'], ann[j]['path'], f'most matches: {keys[i]} | {keys[j]} | {d:.3f} | ORB {m}')
                 for i, j, d, m in most]
        rows += [(enum[i]['path'], ann[j]['path'], f'known copy of {keys[j]} | ORB {m}')
                 for i, j, m in found['orb_ctrl'][:2]]
        pair_montage(rows, picture)
    print(f'   all pairs: {picture.with_suffix(".csv").name}, the closest ones as pictures: {picture.name}')


def drop_copies(run, train_keys, val_keys, test_keys):
    """Leave out validation X-rays with a copy in the training set, and test X-rays with a copy in the training or
    validation set. Returns (validation keys, test keys, left out)."""
    if not run.dup_of:
        return list(val_keys), list(test_keys), []
    train = set(train_keys)
    seen = train | set(val_keys)
    val = [k for k in val_keys if not run.dup_of.get(k, set()) & train]
    test = [k for k in test_keys if not run.dup_of.get(k, set()) & seen]
    return val, test, sorted((set(val_keys) - set(val)) | (set(test_keys) - set(test)))


def compare_tooth_detectors(run, first, clean):
    """What the first tooth detector gains from having seen an X-ray: on annotated X-rays whose copy has tooth labels,
    those labels say where every tooth really is."""
    if not run.enum_copy:
        return
    size = {r['key']: r for s in run.keys for r in run.sets[s]['images']}
    rows = []
    for label, teeth in (('first (may have seen these X-rays)', first), ('clean (never saw them)', clean)):
        ious = []
        for key, copy in run.enum_copy.items():
            a = size[key]
            sx = a['w'] / copy['w'] if a.get('w') and copy.get('w') else 1.0
            sy = a['h'] / copy['h'] if a.get('h') and copy.get('h') else 1.0
            truth = []
            for t in copy['anns']:
                if 'q' in t and 'n' in t:
                    x, y, w, h = t['box']
                    truth.append(dict(q=t['q'], n=t['n'], box=[x * sx, y * sy, (x + w) * sx, (y + h) * sy]))
            ious += tooth_ious(truth, teeth.get(key, []))
        ious = np.asarray(ious) if ious else np.zeros(1)
        hit = ious[ious > 0]
        rows.append(dict(tooth_detector=label, xrays=len(run.enum_copy), teeth=len(ious),
                         **{f'found_iou{int(100 * t)}': round(float((ious >= t).mean()), 3) for t in (0.5, 0.75, 0.9)},
                         median_iou=round(float(np.median(hit)) if len(hit) else 0.0, 3)))
    print('Teeth found with the right number, checked on X-rays that also have tooth labels:')
    show(pd.DataFrame(rows))
