"""Cut the close-ups on the front page out of the two sample X-rays, using their saved Quick results:

    python tools/make_pins.py

Writes thirtytwo/static/pins/. Run it again when a sample or its result changes.
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / 'thirtytwo' / 'static'
PINS = STATIC / 'pins'
SAMPLES = ('val_28', 'val_14')
SHAPES = (1.25, 0.8, 1.0, 1.45, 0.9, 1.15)     # height for each unit of width, so the board looks varied
WIDTH = 480


def best_findings(result):
    """the strongest finding of every kind on every tooth, strongest first"""
    best = {}
    for f in sorted(result['findings'], key=lambda f: -f['score']):
        if f['score'] >= result['thresholds'][f['class']] and f['tooth'] is not None:
            best.setdefault((f['tooth'], f['class']), f)
    return list(best.values())


def crop(image, box, shape):
    """an area around the box with the wanted shape, kept inside the image"""
    x1, y1, x2, y2 = box
    width = max((x2 - x1) * 1.7, (y2 - y1) * 1.5 / shape)
    width = min(width, image.width, image.height / shape)
    height = width * shape
    left = min(max((x1 + x2 - width) / 2, 0), image.width - width)
    top = min(max((y1 + y2 - height) / 2, 0), image.height - height)
    return left, top, width, height


def main():
    PINS.mkdir(exist_ok=True)
    for old in PINS.glob('*.jpg'):
        old.unlink()
    lists = []
    for name in SAMPLES:
        image = Image.open(STATIC / 'samples' / f'{name}.png').convert('L')
        result = json.loads((ROOT / 'browser' / 'samples' / f'{name}.json').read_text(encoding='utf-8'))
        lists.append([(name, image, f) for f in best_findings(result)])
    # take turns between the X-rays, so close-ups of one are not all together
    order = [item for turn in range(max(map(len, lists))) for one in lists for item in one[turn:turn + 1]]
    pins = []
    for i, (name, image, f) in enumerate(order):
        left, top, width, height = crop(image, f['box'], SHAPES[i % len(SHAPES)])
        file = f'{name}-{f["tooth"]}-{f["code"].lower()}.jpg'
        size = WIDTH, round(WIDTH * height / width)
        image.resize(size, Image.LANCZOS, (left, top, left + width, top + height)).save(PINS / file, quality=82)
        x1, y1, x2, y2 = f['box']
        pins.append(dict(
            file=file, width=size[0], height=size[1], sample=name, id=f['id'], tooth=f['tooth'], **{'class': f['class']},
            box=[round(100 * v, 1) for v in ((x1 - left) / width, (y1 - top) / height, (x2 - x1) / width, (y2 - y1) / height)]))
    (PINS / 'pins.json').write_text(json.dumps(pins, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(len(pins), 'close-ups,', sum(p.stat().st_size for p in PINS.iterdir()) // 1024, 'KB')


if __name__ == '__main__':
    main()
