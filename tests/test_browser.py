"""The website that runs Quick mode in the browser: its pages, its image steps against OpenCV, and its findings against
the app's."""
import json
import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

import build_site
from conftest import ROOT, SAMPLES, needs_assets
from thirtytwo.images import read_gray
from thirtytwo.pipeline import to_json

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='Node.js is not installed')


def node(script, folder):
    subprocess.run(['node', str(ROOT / 'tests' / script), folder.as_posix()], check=True, timeout=600)


def test_pages(tmp_path):
    site = tmp_path / 'site'
    build_site.pages(site)
    pages = {p.name: p.read_text(encoding='utf-8') for p in site.glob('*.html')}
    assert set(pages) == {'index.html', 'check.html', 'examples.html', 'privacy.html', 'terms.html', 'credits.html', '404.html'}
    for name, text in pages.items():
        assert 'server' not in text and 'Content-Security-Policy' in text
        assert ' style="' not in text and '<script>' not in text                   # the policy would block both
        assert text.count('<header class="bar">') == text.count('<footer class="foot">') == text.count('id="nav"') == 1
        for picture in re.findall(r'property="og:image" content="https://sameer6556.github.io/ThirtyTwo/([^"]+)"', text):
            assert (site / picture).exists(), f'{name} shows {picture} when it is shared'
        for link in re.findall(r'(?:href|src|data-sample)="([^"]+)"', text):
            if link.startswith(('https://', 'browser/')):
                continue
            file, _, anchor = link.partition('#')
            assert (site / ('index.html' if file == './' else file)).exists(), f'{name} links to {link}'
            assert not anchor or link.startswith('check.html#val_'), f'{link} only jumps, every link should open a page'
    assert (site / 'api' / 'health').is_file()


def shown(sample):
    """the findings that the page shows for one of the two examples, by id"""
    result = json.loads((ROOT / 'browser' / 'samples' / f'{sample}.json').read_text(encoding='utf-8'))
    return {f['id']: f for f in result['findings'] if f['score'] >= result['thresholds'][f['class']]}


def test_pages_show_the_saved_results():
    front, examples = ((ROOT / 'website' / name).read_text(encoding='utf-8') for name in ('index.html', 'examples.html'))
    found = {sample: shown(sample) for sample in ('val_28', 'val_14')}
    outlines = {int(i): label for i, label in re.findall(r'href="check.html#val_28-(\d+)" aria-label="([^"]+)"', front)}
    assert outlines == {i: f"{f['tooth']} {f['name']}" for i, f in found['val_28'].items()}
    for sample, findings in found.items():
        box = examples.split(f'href="check.html#{sample}">')[1].split('</a>')[0]
        assert f"{len(findings)} findings on {len({f['tooth'] for f in findings.values()})} teeth" in box
        assert box.count('<rect') == len(findings)
    pins = json.loads((ROOT / 'thirtytwo' / 'static' / 'pins' / 'pins.json').read_text(encoding='utf-8'))
    for p in pins:
        f = found[p['sample']][p['id']]
        pin = examples.split(f'href="check.html#{p["sample"]}-{p["id"]}">')[1].split('</a>')[0]
        assert p['file'] in pin and f"</span>{f['name']}<" in pin and f"Tooth {f['tooth']}<" in pin
    assert examples.count('class="pin"') == len(pins)


@needs_node
def test_image_steps_match_opencv(tmp_path):
    xray = read_gray((SAMPLES / 'val_28.png').read_bytes())
    noise = np.random.default_rng(0).integers(0, 256, (333, 701), np.uint8)
    steps, expected = [], []

    def add(step, image, result, to=None):
        name = str(len(steps))
        image.tofile(tmp_path / f'{name}.in')
        steps.append(dict(name=name, step=step, width=image.shape[1], height=image.shape[0], to=to))
        expected.append(result)

    for size in ((1280, 587), (1001, 459), (xray.shape[1] // 2, xray.shape[0] // 2)):
        add('area', xray, cv2.resize(xray, size, interpolation=cv2.INTER_AREA), size)
    even = xray[:xray.shape[0] // 6 * 6, :xray.shape[1] // 6 * 6]
    for k in (2, 3):
        size = (even.shape[1] // k, even.shape[0] // k)
        add('area', even, cv2.resize(even, size, interpolation=cv2.INTER_AREA), size)
    for image, size in ((xray, (1024, 469)), (noise, (1024, 486)), (noise, (1280, 609)), (noise, (560, 266))):
        add('linear', image, cv2.resize(image, size, interpolation=cv2.INTER_LINEAR), size)
    colour = np.random.default_rng(1).integers(0, 256, (300, 600, 4), np.uint8)
    colour[..., 3] = 255
    png = cv2.imencode('.png', cv2.cvtColor(colour, cv2.COLOR_RGBA2BGR))[1].tobytes()
    add('gray', colour, read_gray(png))
    for image in (xray, noise):
        jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        add('jpeg', image, cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE))
    (tmp_path / 'steps.json').write_text(json.dumps(steps))
    node('browser_image.mjs', tmp_path)
    for step, result in zip(steps, expected):
        ours = np.fromfile(tmp_path / f'{step["name"]}.out', np.uint8).reshape(result.shape)
        assert np.array_equal(ours, result), f'{step["step"]} {step["width"]}x{step["height"]} to {step["to"]}'


def assert_same(ours, app):
    """two results of one X-ray: everything equal, up to rounding"""
    ours, app = dict(ours, time_s=None), dict(app, time_s=None)
    for key in ('findings', 'teeth'):
        a, b = ours.pop(key), app.pop(key)
        assert len(a) == len(b) > 10
        for x, y in zip(a, b):
            assert x['box'] == pytest.approx(y['box'], abs=0.2) and x['score'] == pytest.approx(y['score'], abs=1e-3)
            assert {k: v for k, v in x.items() if k not in ('box', 'score')} == {
                k: v for k, v in y.items() if k not in ('box', 'score')}
    assert ours == app


@needs_node
@needs_assets
def test_same_findings_as_the_app(model, tmp_path):
    import export_onnx
    export_onnx.main([str(tmp_path)])
    for name in build_site.FILES:
        if name not in build_site.MODELS.values():
            build_site.fetch(name, tmp_path)
    (tmp_path / 'settings.json').write_text(json.dumps(build_site.quick_settings()))
    pictures, app = [], {}
    for path in SAMPLES.glob('*.png'):
        gray = read_gray(path.read_bytes())
        gray.tofile(tmp_path / f'{path.stem}.in')
        pictures.append(dict(name=path.stem, width=gray.shape[1], height=gray.shape[0]))
        app[path.stem] = to_json(model.predict(gray, 'quick'))
    (tmp_path / 'pictures.json').write_text(json.dumps(pictures))
    node('browser_quick.mjs', tmp_path)
    for name, result in app.items():
        assert_same(json.loads((tmp_path / f'{name}.json').read_text()), result)
        # the page shows these first. To renew them: python -m thirtytwo.predict <the sample> --mode quick
        assert_same(json.loads((ROOT / 'browser' / 'samples' / f'{name}.json').read_text()), result)
