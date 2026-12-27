"""The DENTEX X-rays without diagnosis labels, used for self-training."""

from pathlib import Path

from .images import IMG_EXT, read_gray, thumb_of

POOL_TAGS = ('enum', 'quad', 'unl')

POOL_EXPECTED = {'enum': 634, 'quad': 693, 'unl': 1571}   # DENTEX X-rays without diagnosis labels


def pool_tag(rel):
    """which DENTEX subset an image belongs to, from its path inside the data folder: the X-rays without diagnosis
    labels are the enumeration set, the quadrant-only set and the unlabelled set (None = anything else)"""
    s = '/' + str(rel).lower().replace('\\', '/')
    if any(t in s for t in ('valid', '/test', 'disease', '_decoded', '__macosx', '/._')):
        return None
    if 'unlabel' in s:
        return 'unl'
    if 'enumeration' in s:
        return 'enum'
    if 'quadrant' in s:
        return 'quad'
    return None


def find_pool(roots):
    """{tag: sorted image paths} of the X-rays without diagnosis labels; each subset is taken from the first
    folder in `roots` that has it, so a subset found twice is not used twice"""
    out = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        here = {}
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                t = pool_tag(p.relative_to(root))
                if t:
                    here.setdefault(t, set()).add(str(p))
        for t, v in here.items():
            out.setdefault(t, sorted(v))
    return out


def export_pool_image(task):
    """(source, jpg, long_side) -> (W, H, scale, thumbnail), or None if the file is not a readable image.
    The jpg is made exactly like resize_long's."""
    import cv2
    src, dst, long_side = task
    try:
        im = read_gray(src)
    except Exception:
        return None
    h, w = im.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if not Path(dst).exists():
        small = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else im
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return w, h, s, thumb_of(im)
