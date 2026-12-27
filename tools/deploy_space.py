"""Put the app on a Hugging Face Space. Log in first with `hf auth login`, then:

    python tools/deploy_space.py your-name/thirty-two

This makes a free Space: Quick mode runs on its CPU, Full mode borrows a GPU (ZeroGPU). With --docker the Space builds
the Dockerfile instead, which needs a paid plan. Running it again updates the Space. Only the app is uploaded; it
downloads its weights from the GitHub release.
"""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREE = ROOT / 'tools' / 'space'                      # the files only a free Space needs
CLIENT = 'https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js'
CLIENT_SHA256 = 'e86d42735d752e13a33268039506e277bbb6a172e33fab6ae798db7205f93188'
SDK = {'free': 'sdk: gradio\nsdk_version: 6.34.0\npython_version: 3.12.12\napp_file: app.py',
       'docker': 'sdk: docker\napp_port: 7860'}
CARD = """---
title: Thirty Two
{sdk}
pinned: false
license: agpl-3.0
short_description: Caries, deep caries, periapical lesions, impacted teeth
---

# Thirty Two

Finds caries, deep caries, periapical lesions and impacted teeth on a panoramic dental X-ray.

Research prototype, not a medical device. Code, training and results: https://github.com/Sameer6556/ThirtyTwo

The weights and the sample X-rays come from the DENTEX dataset (Hamamci et al., 2023) and are licensed under
CC BY-NC-SA 4.0, for non-commercial use only. The code is licensed under AGPL-3.0.
"""


def collect(dest, kind='free'):
    """the files of the Space, copied to dest"""
    shutil.copytree(ROOT / 'thirtytwo', dest / 'thirtytwo', ignore=shutil.ignore_patterns('__pycache__', 'training'))
    for name in ('LICENSE', 'requirements.txt'):
        shutil.copy(ROOT / name, dest)
    if kind == 'docker':
        shutil.copy(ROOT / 'Dockerfile', dest)
    else:
        shutil.copy(FREE / 'app.py', dest)
        shutil.copy(FREE / 'packages.txt', dest)
        with open(dest / 'requirements.txt', 'a', encoding='utf-8', newline='\n') as f:
            f.write('opencv-python==5.0.0.93  # ultralytics installs it too, so both have to be the same version\n')
        static = dest / 'thirtytwo' / 'static'
        shutil.copy(FREE / 'space.js', static)
        page = (static / 'index.html').read_text(encoding='utf-8')
        script = '<script src="app.js" defer></script>\n'
        if page.count(script) != 1:
            raise SystemExit('index.html does not load app.js the way this script expects')
        page = page.replace(script, script + '<script src="space.js" type="module"></script>\n')
        (static / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    (dest / 'README.md').write_text(CARD.format(sdk=SDK[kind]), encoding='utf-8', newline='\n')


def add_client(dest):
    """Gradio's JavaScript client, served by the Space itself so that the page loads nothing from other sites"""
    with urllib.request.urlopen(CLIENT, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != CLIENT_SHA256:
        raise SystemExit(f'{CLIENT} is not the expected file')
    (dest / 'thirtytwo' / 'static' / 'gradio-client.js').write_bytes(data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('space', help='your-name/space-name')
    p.add_argument('--docker', action='store_true', help='a Docker Space (paid plans only)')
    p.add_argument('--private', action='store_true', help='make a new Space private')
    p.add_argument('--dry-run', metavar='FOLDER', help='write the files to this new folder and upload nothing')
    args = p.parse_args(argv)
    kind = 'docker' if args.docker else 'free'
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(args.dry_run or tmp)
        folder.mkdir(parents=True, exist_ok=not args.dry_run)
        collect(folder, kind)
        if kind == 'free':
            add_client(folder)
        if args.dry_run:
            print(f'The files are in {folder}')
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.space, repo_type='space', private=args.private, exist_ok=True,
                        space_sdk='docker' if args.docker else 'gradio',
                        space_hardware=None if args.docker else 'zero-a10g')
        api.upload_folder(repo_id=args.space, repo_type='space', folder_path=folder, delete_patterns='*',
                          commit_message='update app')
    print(f'https://huggingface.co/spaces/{args.space}')


if __name__ == '__main__':
    main()
