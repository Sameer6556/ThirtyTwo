"""Build the website that runs Quick mode in the visitor's browser, without a server:

    python tools/build_site.py site
    python -m http.server --directory site

It is website/ with the front page, the app's own pages, browser/, the runtime (onnxruntime-web) and the two Quick
models from the GitHub release. The app's first page, where an X-ray is checked, is check.html there.
.github/workflows/pages.yml publishes it on GitHub Pages. --models takes the models from a folder instead, for example
after `python tools/export_onnx.py folder`.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from thirtytwo import config as C  # noqa: E402

RUNTIME = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
RELEASE = 'https://github.com/Sameer6556/ThirtyTwo/releases/download/assets-v15/'
FILES = {   # name: (where from, SHA-256)
    'ort.wasm.min.mjs': (
        RUNTIME, 'c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234'),
    'ort-wasm-simd-threaded.mjs': (
        RUNTIME, '30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3'),
    'ort-wasm-simd-threaded.wasm': (
        RUNTIME, '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d'),
    'quick_tooth_detector.onnx': (
        RELEASE, 'f6bb142abab75775acfdbc6a8702ec5c19313a3173e0e414cc4af5e3ca3d7f0c'),
    'quick_disease_detector.onnx': (
        RELEASE, '4caef6bc5db4f9f8dc2a84c71fc724648ea2cf3273e1983cf327dcd5d848ff28'),
}
MODELS = {'tooth': 'quick_tooth_detector.onnx', 'disease': 'quick_disease_detector.onnx'}

POLICY = ("default-src 'self'; img-src 'self' blob: data:; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; "
          "connect-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'")
VIEWPORT = '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
STYLE = '<link rel="stylesheet" href="app.css">\n'
SUMMARY = '<p class="summary" id="summary" aria-live="polite"></p>\n'
SOURCE = ('        <p class="hint"><span id="source-text"></span> '
          '<button type="button" class="link" id="run-now" hidden>Run it live</button></p>\n')
PAGES = {   # what the pages say about the server, and what is true here
    'check.html': [
        ('<script src="app.js" defer></script>\n',
         '<script src="app.js" defer></script>\n<script src="browser/page.js" type="module"></script>\n'),
        ('JPEG, PNG or DICOM, up to 20 MB.',
         'JPEG or PNG, up to 20 MB. The first X-ray also downloads the models, about 65 MB.'),
        ('Your X-ray is processed in memory and never stored.',
         'The models run in your browser. Your X-ray never leaves this device.'),
        ('accept="image/jpeg,image/png,.dcm,.dicom,application/dicom"', 'accept="image/jpeg,image/png"'),
        (SUMMARY, SUMMARY + SOURCE),
        ('<fieldset class="block">\n          <legend>Mode</legend>',              # Full mode does not run here
         '<fieldset class="block" hidden>\n          <legend>Mode</legend>'),
    ],
    'about.html': [
        ('Your X-ray is processed in memory and never stored. Nothing about it is written to disk or to the logs, and\n'
         '      the page loads nothing from other websites.',
         'This website has no server that could see your X-ray. The models are downloaded to your browser and run\n'
         '      there, so the X-ray never leaves your device. The page loads nothing from other websites.'),
        ('<a href="./">Try it on an X-ray</a>', '<a href="check.html">Try it on an X-ray</a>'),
    ],
    'how-it-works.html': [
        ('Typical times on this server, the same ones the tool shows. The tool starts in Quick mode; switch\n'
         '      to Full in the findings panel.',
         'Typical times of the app on a computer. This website runs Quick mode in your browser. For Full\n'
         '      mode, run the app from <a href="https://github.com/Sameer6556/ThirtyTwo" rel="noreferrer">GitHub</a>.'),
        ('<script src="times.js" defer></script>\n', ''),
    ],
    'accuracy.html': [],
}


def quick_settings():
    """the numbers of thirtytwo/config.py that Quick mode needs"""
    detector = next(d for d in C.DETECTORS if d['name'] == C.QUICK_DETECTOR)
    return dict(
        long_side=C.LONG_SIDE, jpeg_quality=C.JPEG_QUALITY,
        tooth={k: C.TOOTH[k] for k in ('imgsz', 'conf', 'iou', 'max_det')},
        disease=dict(imgsz=detector['imgsz'], **C.DET_EVAL),
        diseases=C.DISEASES, thresholds=C.load_thresholds()['quick'],
        min_teeth=C.MIN_TEETH, aspect_range=C.ASPECT_RANGE)


def fetch(name, folder):
    """one file of FILES, checked against its SHA-256"""
    base, expected = FILES[name]
    with urllib.request.urlopen(base + name, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f'{base}{name} is not the expected file')
    (folder / name).write_bytes(data)


def part(text, start, end):
    """the piece of a page from start to end, both included"""
    i = text.index(start)
    return text[i:text.index(end, i) + len(end)]


def swap(name, text, changes):
    for old, new in changes:
        if text.count(old) != 1:
            raise SystemExit(f'{name} should contain this exactly once: {old}')
        text = text.replace(old, new)
    return text


def pages(site):
    """the website's own pages, and the app's with their header and footer and the sentences that differ here"""
    shutil.copytree(C.SETTINGS.parent / 'static', site, ignore=shutil.ignore_patterns('times.js'))
    (site / 'index.html').rename(site / 'check.html')
    shutil.copytree(ROOT / 'website', site, dirs_exist_ok=True)
    front = (site / 'index.html').read_text(encoding='utf-8')
    header, footer = part(front, '<header class="bar">', '</header>'), part(front, '<footer', '</footer>')
    for page in site.glob('*.html'):
        name, text = page.name, page.read_text(encoding='utf-8')
        # the 404 page appears at any address, so it needs its <base>
        policy = POLICY.replace("base-uri 'none'", "base-uri 'self'") if name == '404.html' else POLICY
        changes = [(VIEWPORT, f'{VIEWPORT}<meta http-equiv="Content-Security-Policy" content="{policy}">\n')]
        if name in PAGES:                                       # one of the app's
            here = header.replace(f'href="{name}"', f'href="{name}" aria-current="page"')
            changes += [(STYLE, f'{STYLE}<link rel="stylesheet" href="home.css">\n<script src="menu.js"></script>\n'),
                        (part(text, '<header class="bar">', '</header>'), here),
                        (part(text, '<footer', '</footer>'), footer)] + PAGES[name]
        text = swap(name, text, changes)
        for other in PAGES:                                    # the app's server knows /about, other hosts only about.html
            text = text.replace(f'href="{Path(other).stem}"', f'href="{other}"')
        page.write_text(text, encoding='utf-8', newline='\n')
    (site / 'api').mkdir()
    (site / 'api' / 'health').write_text('{"default_mode": "quick"}\n')       # app.js asks for it
    (site / '.nojekyll').touch()


def scripts(site, models=None):
    """browser/ with its settings, the runtime and the models"""
    browser, runtime = site / 'browser', site / 'browser' / 'runtime'
    shutil.copytree(ROOT / 'browser', browser)
    (browser / 'sw.js').rename(site / 'sw.js')        # it only sees the pages below its own folder
    runtime.mkdir()
    for name in FILES:
        if name in MODELS.values() and models:
            shutil.copy(Path(models) / name, runtime)
        else:
            fetch(name, runtime)

    def sized(name):
        return dict(path=f'runtime/{name}', bytes=(runtime / name).stat().st_size)

    settings = quick_settings() | dict(
        models={k: sized(v) for k, v in MODELS.items()}, runtime=sized('ort-wasm-simd-threaded.wasm'))
    (browser / 'settings.json').write_text(json.dumps(settings, indent=1), encoding='utf-8', newline='\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('folder', type=Path, help='a new folder for the website')
    p.add_argument('--models', type=Path, help='take the two .onnx files from this folder')
    args = p.parse_args(argv)
    if args.folder.exists():
        raise SystemExit(f'{args.folder} exists already')
    pages(args.folder)
    scripts(args.folder, args.models)
    size = sum(f.stat().st_size for f in args.folder.rglob('*') if f.is_file())
    print(f'{args.folder}: {size / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
