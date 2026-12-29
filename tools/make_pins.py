"""Cut the close-ups out of the two sample X-rays, using their saved Quick results, and make small copies of both:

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
SIZE = 420                     # pixels, for the square close-ups
SMALL = 640                    # width of the small copies


def best_findings(result):
    """the strongest finding of every kind on every tooth, strongest first"""
    best = {}
    for f in sorted(result['findings'], key=lambda f: -f['score']):
        if f['score'] >= result['thresholds'][f['class']] and f['tooth'] is not None:
            best.setdefault((f['tooth'], f['class']), f)
    return list(best.values())


def crop(image, box):
    """a square around the box, kept inside the image"""
    x1, y1, x2, y2 = box
    side = min(max((x2 - x1) * 1.7, (y2 - y1) * 1.5), image.width, image.height)
    left = min(max((x1 + x2 - side) / 2, 0), image.width - side)
    top = min(max((y1 + y2 - side) / 2, 0), image.height - side)
    return left, top, side


def main():
    PINS.mkdir(exist_ok=True)
    for old in PINS.glob('*.jpg'):
        old.unlink()
    lists = []
    for name in SAMPLES:
        image = Image.open(STATIC / 'samples' / f'{name}.png').convert('L')
        result = json.loads((ROOT / 'browser' / 'samples' / f'{name}.json').read_text(encoding='utf-8'))
        lists.append([(name, image, f) for f in best_findings(result)])
        small = image.resize((SMALL, round(SMALL * image.height / image.width)), Image.LANCZOS)
        small.save(PINS / f'{name}.jpg', quality=82)
    # take turns between the X-rays, so close-ups of one are not all together
    order = [item for turn in range(max(map(len, lists))) for one in lists for item in one[turn:turn + 1]]
    pins = []
    for name, image, f in order:
        left, top, side = crop(image, f['box'])
        file = f'{name}-{f["tooth"]}-{f["code"].lower()}.jpg'
        image.resize((SIZE, SIZE), Image.LANCZOS, (left, top, left + side, top + side)).save(PINS / file, quality=82)
        x1, y1, x2, y2 = f['box']
        pins.append(dict(
            file=file, width=SIZE, height=SIZE, sample=name, id=f['id'], tooth=f['tooth'], **{'class': f['class']},
            box=[round(100 * v / side, 1) for v in (x1 - left, y1 - top, x2 - x1, y2 - y1)]))
    (PINS / 'pins.json').write_text(json.dumps(pins, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(len(pins), 'close-ups and', len(SAMPLES), 'small copies,', sum(p.stat().st_size for p in PINS.iterdir()) // 1024, 'KB')


if __name__ == '__main__':
    main()
