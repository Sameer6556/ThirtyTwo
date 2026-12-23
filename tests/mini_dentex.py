"""A tiny made-up dataset in DENTEX's folder layout: grey pictures with 32 bright "teeth", some of them "diseased".
It lets the data and training code run in the tests without the real X-rays."""
import json

import cv2
import numpy as np

W, H = 320, 160
QUADRANTS = [dict(id=i, name=str(i + 1)) for i in range(4)]
TEETH = [dict(id=i, name=str(i + 1)) for i in range(8)]
DISEASES = [dict(id=i, name=n) for i, n in enumerate(['Impacted', 'Caries', 'Periapical Lesion', 'Deep Caries'])]


def tooth_box(q, n):
    """x, y, w, h of tooth n of quadrant q: 1 and 4 on the left of the picture, 1 and 2 in the upper jaw"""
    x = W / 2 - n * 18 if q in (1, 4) else W / 2 + (n - 1) * 18
    return [x + 2, 25 if q in (1, 2) else 85, 14, 45]


def picture(rng):
    img = np.full((H, W), 60, np.float32) + rng.normal(0, 6, (H, W))
    for q in range(1, 5):
        for n in range(1, 9):
            x, y, w, h = (int(v) for v in tooth_box(q, n))
            img[y:y + h, x:x + w] += rng.uniform(60, 120)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_set(folder, json_path, prefix, count, rng, diseases):
    folder.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i in range(count):
        img = picture(rng)
        for q in range(1, 5):
            for n in range(1, 9):
                x, y, w, h = tooth_box(q, n)
                ann = dict(image_id=i + 1, bbox=[x, y, w, h], category_id_1=q - 1, category_id_2=n - 1)
                if not diseases:
                    anns.append(ann)
                elif rng.random() < 0.3:       # a dark spot whose place tells the disease
                    d = int(rng.integers(4))
                    img[int(y) + 4 + 9 * d:int(y) + 12 + 9 * d, int(x) + 2:int(x) + 12] = 10
                    anns.append(dict(ann, category_id_3=d))
        cv2.imwrite(str(folder / f'{prefix}_{i}.png'), img)
        images.append(dict(id=i + 1, file_name=f'{prefix}_{i}.png', width=W, height=H))
    doc = dict(images=images, annotations=anns, categories_1=QUADRANTS, categories_2=TEETH)
    if diseases:
        doc['categories_3'] = DISEASES
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(doc))


def make_dentex(root, train=90, val=6, enum=8, pool=6, seed=0):
    rng = np.random.default_rng(seed)
    t = root / 'training_data'
    write_set(t / 'quadrant-enumeration-disease' / 'xrays',
              t / 'quadrant-enumeration-disease' / 'train_quadrant_enumeration_disease.json', 'train', train, rng, True)
    write_set(t / 'quadrant_enumeration' / 'xrays', t / 'quadrant_enumeration' / 'train_quadrant_enumeration.json',
              'train', enum, rng, False)
    write_set(root / 'validation_data' / 'quadrant_enumeration_disease' / 'xrays', root / 'validation_triple.json',
              'val', val, rng, True)
    for name in ('quadrant', 'unlabelled'):
        (t / name / 'xrays').mkdir(parents=True)
        for i in range(pool):
            cv2.imwrite(str(t / name / 'xrays' / f'{name}_{i}.png'), picture(rng))
    return root


def true_teeth(keys):
    """what a perfect tooth detector would find"""
    out = {}
    for k in keys:
        out[k] = []
        for q in range(1, 5):
            for n in range(1, 9):
                x, y, w, h = tooth_box(q, n)
                out[k].append(dict(q=q, n=n, fdi=10 * q + n, box=[x, y, x + w, y + h], conf=0.9))
    return out
