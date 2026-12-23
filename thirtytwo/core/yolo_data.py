"""X-rays and labels in the layout ultralytics trains on."""

from pathlib import Path

from .images import resize_long


def export_yolo(records, root, cls_fn, long_side=1280):
    """Write every record once as root/images/all/<key>.jpg (long side <= long_side) and
    root/labels/all/<key>.txt. Splits are plain text lists of image paths (see write_list), so
    the 80/20 seeds of protocol B reuse the same files. Returns {key: (W, H, scale, jpg_path)}."""
    root = Path(root)
    (root / 'images' / 'all').mkdir(parents=True, exist_ok=True)
    (root / 'labels' / 'all').mkdir(parents=True, exist_ok=True)
    meta = {}
    for r in records:
        safe = r['key'].replace('/', '__')
        jpg = root / 'images' / 'all' / f'{safe}.jpg'
        if jpg.exists() and r.get('w') and r.get('h'):
            w, h = r['w'], r['h']
            s = min(1.0, long_side / max(w, h))
        else:
            w, h, s = resize_long(r['path'], jpg, long_side)
        r['w'], r['h'], r['scale'] = w, h, s
        meta[r['key']] = (w, h, s, str(jpg))
        lines = []
        for a in r['anns']:
            c = cls_fn(a)
            if c is None:
                continue
            x, y, bw, bh = a['box']
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f'{c} {min(max(cx, 0), 1):.6f} {min(max(cy, 0), 1):.6f} '
                         f'{min(bw / w, 1):.6f} {min(bh / h, 1):.6f}')
        (root / 'labels' / 'all' / f'{safe}.txt').write_text('\n'.join(lines))
    return meta


def write_list(root, name, keys, meta):
    p = Path(root) / f'{name}.txt'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('\n'.join(meta[k][3] for k in keys) + '\n')
    return str(p)


def write_yolo_yaml(root, names, train_txt, val_txt, yaml_name='data.yaml'):
    root = Path(root)
    lines = [f'path: {root}', f'train: {train_txt}', f'val: {val_txt}', 'names:']
    for i, n in enumerate(names):
        lines.append(f'  {i}: "{n}"')
    p = root / yaml_name
    p.write_text('\n'.join(lines) + '\n')
    return str(p)


def yolo_label_lines(boxes, W, H):
    """YOLO label lines 'cls cx cy w h' (normalised) for (d, x1, y1, x2, y2) boxes in original pixels"""
    out = []
    for d, x1, y1, x2, y2 in boxes:
        x1, x2 = min(max(x1, 0), W), min(max(x2, 0), W)
        y1, y2 = min(max(y1, 0), H), min(max(y2, 0), H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append(f'{int(d)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}')
    return out
