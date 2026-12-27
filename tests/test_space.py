"""The files of a Hugging Face Space, and the free Space's app with the real models"""
import base64
import os
import socket
import subprocess
import sys
import time

import httpx
import pytest

import deploy_space
from conftest import SAMPLES, needs_assets
from thirtytwo import config as C

# what ZeroGPU does with a Full mode call: a copy (fork) of the running server answers it, in a thread
FORKED = '''
import multiprocessing
import sys
from concurrent.futures import ThreadPoolExecutor

import app
from thirtytwo import server
from thirtytwo.images import decode_upload


def call(gray):
    with ThreadPoolExecutor(1) as threads:
        return threads.submit(app.on_gpu, gray).result()


server._load()                                  # runs Quick mode once
assert server.S.warm == {'quick'}
gray = decode_upload(open(sys.argv[1], 'rb').read())
with multiprocessing.get_context('fork').Pool(1) as pool:
    r = pool.apply_async(call, (gray,)).get(timeout=400)
assert r['mode'] == 'full' and len(r['teeth']) >= 25 and r['findings'] and app.model is None
'''


def test_free_files(tmp_path):
    deploy_space.collect(tmp_path)
    card = (tmp_path / 'README.md').read_text(encoding='utf-8')
    assert 'sdk: gradio\n' in card and 'app_file: app.py\n' in card and '{' not in card
    page = (tmp_path / 'thirtytwo' / 'static' / 'index.html').read_text(encoding='utf-8')
    assert page.index('src="app.js"') < page.index('src="space.js"')
    for name in ('app.py', 'packages.txt', 'LICENSE', 'thirtytwo/static/space.js'):
        assert (tmp_path / name).is_file()
    cv = [line.split()[0].split('==') for line in (tmp_path / 'requirements.txt').read_text(encoding='utf-8').splitlines()
          if line.startswith('opencv')]
    assert sorted(n for n, _ in cv) == ['opencv-python', 'opencv-python-headless'] and len({v for _, v in cv}) == 1
    assert not (tmp_path / 'Dockerfile').exists() and not (tmp_path / 'thirtytwo' / 'training').exists()


def test_docker_files(tmp_path):
    deploy_space.collect(tmp_path, 'docker')
    assert 'sdk: docker\n' in (tmp_path / 'README.md').read_text(encoding='utf-8')
    assert (tmp_path / 'Dockerfile').is_file() and not (tmp_path / 'app.py').exists()
    assert 'space.js' not in (tmp_path / 'thirtytwo' / 'static' / 'index.html').read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def space(tmp_path_factory):
    """the Space's app in its own process, as Hugging Face starts it"""
    pytest.importorskip('gradio')
    pytest.importorskip('spaces')
    folder = tmp_path_factory.mktemp('space')
    deploy_space.collect(folder)
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = dict(os.environ, THIRTYTWO_ASSETS=str(C.ASSETS), GRADIO_SERVER_PORT=str(port), PYTHONUNBUFFERED='1')
    log = open(folder / 'log.txt', 'w+', encoding='utf-8')
    p = subprocess.Popen([sys.executable, 'app.py'], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f'http://127.0.0.1:{port}'
    try:
        t0 = time.time()
        while True:
            try:
                if httpx.get(f'{url}/api/health').json()['status'] == 'ok':
                    break
            except httpx.TransportError:
                pass
            if p.poll() is not None or time.time() - t0 > 300:
                log.seek(0)
                pytest.fail(f'the Space did not start:\n{log.read()[-3000:]}')
            time.sleep(1)
        yield url
    finally:
        p.kill()
        p.wait()
        log.close()


@needs_assets
def test_free_app(space, sample_bytes):
    from gradio_client import Client
    for path in ('/', '/about', '/app.js', '/space.js'):
        r = httpx.get(space + path)
        assert r.status_code == 200 and "default-src 'self'" in r.headers['content-security-policy']
    assert 'id="drop"' in httpx.get(space).text                 # this app's page and not Gradio's
    assert httpx.get(f'{space}/config').json()['run_history'] is False      # nothing is kept in the browser
    r = httpx.post(f'{space}/api/predict', files={'image': sample_bytes}, data={'mode': 'quick'}, timeout=120)
    assert r.status_code == 200 and r.json()['mode'] == 'quick' and r.json()['findings']
    client = Client(space, verbose=False)
    full = client.predict(base64.b64encode(sample_bytes).decode(), api_name='/full')
    assert full['mode'] == 'full' and full['findings'] and set(full) == set(r.json())
    with pytest.raises(Exception, match='Use a JPEG, PNG or DICOM file'):
        client.predict(base64.b64encode(b'not an image').decode(), api_name='/full')


@needs_assets
@pytest.mark.skipif(sys.platform != 'linux', reason='Hugging Face runs Linux')
def test_full_in_a_forked_process(tmp_path):
    pytest.importorskip('gradio')
    pytest.importorskip('spaces')
    deploy_space.collect(tmp_path)
    r = subprocess.run([sys.executable, '-c', FORKED, str(SAMPLES / 'val_14.png')], cwd=tmp_path, timeout=600,
                       env=dict(os.environ, THIRTYTWO_ASSETS=str(C.ASSETS)), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
