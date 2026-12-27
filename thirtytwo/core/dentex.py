"""Finding and parsing the DENTEX dataset, whatever its folder layout."""

import json
import zipfile
from pathlib import Path

from .images import IMG_EXT
from .labels import DEFAULT_DIS_IDS, DIS, norm_dis


def safe_extract(zpath, dest, skip=('unlabel',), keep=None):
    """Extract a zip but skip members whose path contains any of `skip` (case-insensitive), and, if `keep` is
    given, members for which keep(name) is False."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            name = m.filename
            if any(s in name.lower() for s in skip) or (keep is not None and not keep(name)):
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(root):
                continue  # path traversal guard
            z.extract(m, dest)
            n += 1
    return n


def index_image_dirs(root):
    dirs = {}
    for p in Path(root).rglob('*'):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            dirs.setdefault(p.parent, set()).add(p.name)
    return dirs


def _common_prefix_len(a, b):
    a, b = Path(a).resolve().parts, Path(b).resolve().parts
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def resolve_image_dir(json_path, file_names, img_dirs):
    """Pick the image folder that contains most of the json's file names; ties go to the folder
    closest to the json file. Returns (dir, hit_rate)."""
    names = {Path(f).name for f in file_names}
    best, best_score = None, (-1.0, -1)
    for d, s in img_dirs.items():
        hit = len(names & s) / max(1, len(names))
        score = (round(hit, 4), _common_prefix_len(d, json_path))
        if score > best_score:
            best, best_score = d, score
    return best, best_score[0]


def classify_json(js):
    if not isinstance(js, dict) or 'images' not in js or 'annotations' not in js:
        return None
    anns = js.get('annotations') or []
    keys = set()
    for a in anns[:200]:
        keys |= set(a.keys())
    if 'category_id_3' in keys:
        return 'disease'
    if 'category_id_2' in keys:
        return 'enum'
    if 'category_id_1' in keys or 'category_id' in keys:
        return 'quad'
    return None


def _cat_map(js, key):
    return {int(c['id']): c.get('name', c['id']) for c in (js.get(key) or [])}


def _as_int(v, default):
    try:
        return int(str(v).strip())
    except Exception:
        return default


def parse_json(json_path, img_dirs, tag):
    js = json.loads(Path(json_path).read_text(encoding='utf-8'))
    kind = classify_json(js)
    if kind is None:
        return None
    imgs = js['images']
    d, hit = resolve_image_dir(json_path, [im['file_name'] for im in imgs], img_dirs)
    c1, c2, c3 = _cat_map(js, 'categories_1'), _cat_map(js, 'categories_2'), _cat_map(js, 'categories_3')
    warn = []
    if kind == 'disease' and not c3:
        warn.append('categories_3 missing, using default disease id order ' + str(DEFAULT_DIS_IDS))
        c3 = DEFAULT_DIS_IDS
    by_id = {}
    for im in imgs:
        stem = Path(im['file_name']).stem
        by_id[im['id']] = dict(key=f'{tag}/{stem}', file=im['file_name'],
                               path=str(Path(d) / Path(im['file_name']).name) if d else None,
                               w=int(im.get('width', 0)), h=int(im.get('height', 0)), anns=[])
    for a in js['annotations']:
        rec = by_id.get(a['image_id'])
        if rec is None:
            continue
        x, y, w, h = [float(v) for v in a['bbox']]
        if w <= 1 or h <= 1:
            continue
        ann = dict(box=[x, y, w, h])
        if 'category_id_1' in a:
            cid = int(a['category_id_1'])
            ann['q'] = _as_int(c1.get(cid, cid + 1), cid + 1)
        elif 'category_id' in a:
            cid = int(a['category_id'])
            ann['q'] = _as_int(c1.get(cid, cid + 1), cid + 1)
        if 'category_id_2' in a:
            cid = int(a['category_id_2'])
            ann['n'] = _as_int(c2.get(cid, cid + 1), cid + 1)
        if 'category_id_3' in a:
            cid = int(a['category_id_3'])
            nm = norm_dis(c3.get(cid, ''))
            if nm is None:
                warn.append(f'unknown disease category id {cid}')
                continue
            ann['d'] = DIS.index(nm)
        rec['anns'].append(ann)
    return dict(kind=kind, json=str(json_path), image_dir=str(d), hit=hit, images=list(by_id.values()),
                cats=dict(c1=c1, c2=c2, c3=c3), warn=warn)


def parse_labelme_label(label):
    """'1-çürük-33' -> ('çürük', 33); also accepts 'çürük-33'."""
    parts = [p.strip() for p in str(label).split('-')]
    fdi = int(parts[-1])
    name = '-'.join(parts[1:-1]) if len(parts) >= 3 else parts[0]
    return name, fdi


def parse_labelme_dir(label_dir, files, img_dirs, tag):
    """Official DENTEX test labels: one LabelMe json per X-ray, shape label '<n>-<diagnosis in Turkish>-<FDI>'."""
    import base64
    items, unknown, names_seen = [], {}, {}
    for jp in sorted(files):
        js = json.loads(Path(jp).read_text(encoding='utf-8'))
        fname = Path(js.get('imagePath') or (Path(jp).stem + '.png')).name
        anns = []
        for sh in js.get('shapes', []):
            try:
                name, fdi = parse_labelme_label(sh['label'])
            except Exception:
                unknown[str(sh.get('label'))] = unknown.get(str(sh.get('label')), 0) + 1
                continue
            names_seen[name] = names_seen.get(name, 0) + 1
            nm = norm_dis(name)
            q, n = fdi // 10, fdi % 10
            if nm is None or not (1 <= q <= 4 and 1 <= n <= 8):
                unknown[str(sh['label'])] = unknown.get(str(sh['label']), 0) + 1
                continue
            xs = [float(p[0]) for p in sh['points']]
            ys = [float(p[1]) for p in sh['points']]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                continue
            anns.append(dict(box=[x1, y1, x2 - x1, y2 - y1], q=q, n=n, d=DIS.index(nm)))
        items.append(dict(fname=fname, w=int(js.get('imageWidth') or 0), h=int(js.get('imageHeight') or 0),
                          anns=anns, data=js.get('imageData'), json=str(jp)))
    d, hit = resolve_image_dir(label_dir, [it['fname'] for it in items], img_dirs)
    if hit < 0.5:   # images only embedded in the json files: decode them once
        d = Path(label_dir).parent / '_decoded_images'
        d.mkdir(exist_ok=True)
        for it in items:
            if it['data'] and not (d / it['fname']).exists():
                (d / it['fname']).write_bytes(base64.b64decode(it['data']))
        hit = 1.0
    images = [dict(key=f'{tag}/{Path(it["fname"]).stem}', file=it['fname'], path=str(Path(d) / it['fname']),
                   w=it['w'], h=it['h'], anns=it['anns']) for it in items]
    warn = [f'label names found: {names_seen}']
    if unknown:
        warn.append(f'labels that were not recognised and are skipped: {unknown}')
    return dict(kind='disease', json=str(label_dir), image_dir=str(d), hit=hit, images=images,
                cats=dict(c1={}, c2={}, c3={'labelme': 'Turkish names mapped by norm_dis'}), warn=warn)


def _disease_split(rel_path, n_images):
    """train, validation or test, from the path inside the dataset folder (never from where that folder lies)"""
    p = str(rel_path).lower()
    if 'valid' in p:
        return 'dis_val'
    if 'test' in p:
        return 'dis_test'
    if 'train' in p:
        return 'dis_train'
    sizes = {'dis_train': 705, 'dis_val': 50, 'dis_test': 250}
    return min(sizes, key=lambda k: abs(sizes[k] - n_images))


def discover(raw_dir, verbose=True):
    """Find every DENTEX json under raw_dir and return {'quad','enum','dis_train','dis_val','dis_test'}."""
    raw_dir = Path(raw_dir)
    img_dirs = index_image_dirs(raw_dir)
    out, seen, labelme = {}, set(), {}
    for jp in sorted(raw_dir.rglob('*.json')):
        try:
            js = json.loads(jp.read_text(encoding='utf-8'))
        except Exception:
            continue
        kind = classify_json(js)
        if kind is None:
            if isinstance(js, dict) and 'shapes' in js:
                labelme.setdefault(jp.parent, []).append(jp)
            continue
        sig = (kind, len(js['images']), len(js['annotations']))
        if sig in seen:          # same file copied twice
            continue
        seen.add(sig)
        if kind == 'disease':
            split = _disease_split(jp.relative_to(raw_dir), len(js['images']))
        else:
            split = kind
        rec = parse_json(jp, img_dirs, tag=split)
        if rec is None:
            continue
        if split in out:          # keep the bigger one if two candidates map to the same split
            if len(rec['images']) <= len(out[split]['images']):
                continue
        out[split] = rec
        if verbose:
            n_ann = sum(len(i['anns']) for i in rec['images'])
            print(f'[{split}] {jp}  images={len(rec["images"])} anns={n_ann} '
                  f'image_dir={rec["image_dir"]} hit={rec["hit"]:.2f}')
            for w in rec['warn'][:5]:
                print('   WARN', w)
    for d, files in labelme.items():   # official test labels come as one LabelMe file per X-ray
        if len(files) < 10:
            continue
        rel = d.relative_to(raw_dir)
        split = 'dis_test' if 'test' in str(rel).lower() else _disease_split(rel, len(files))
        if split in out and len(out[split]['images']) >= len(files):
            continue
        rec = parse_labelme_dir(d, files, img_dirs, tag=split)
        out[split] = rec
        if verbose:
            n_ann = sum(len(i['anns']) for i in rec['images'])
            print(f'[{split}] LabelMe {d}  images={len(rec["images"])} anns={n_ann} '
                  f'image_dir={rec["image_dir"]} hit={rec["hit"]:.2f}')
            for w in rec['warn']:
                print('   ', w)
    return out
