"""Put the app on a Hugging Face Space (Docker). Log in first with `hf auth login`, then:

    python tools/deploy_space.py your-name/thirty-two

Running it again updates the Space. Only the app is uploaded; it downloads its weights from the GitHub release.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_FILES = ('Dockerfile', 'LICENSE', 'requirements.txt', 'thirtytwo')
CARD = """---
title: Thirty Two
sdk: docker
app_port: 7860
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


def collect(dest):
    """the files of the Space, copied to dest"""
    for name in APP_FILES:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=shutil.ignore_patterns('__pycache__'))
        else:
            shutil.copy(src, dest / name)
    (dest / 'README.md').write_text(CARD, encoding='utf-8', newline='\n')
    return sorted(p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('space', help='your-name/space-name')
    p.add_argument('--private', action='store_true', help='make a new Space private')
    p.add_argument('--dry-run', action='store_true', help='only list the files')
    args = p.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        files = collect(Path(tmp))
        if args.dry_run:
            print('\n'.join(files))
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.space, repo_type='space', space_sdk='docker', private=args.private, exist_ok=True)
        api.upload_folder(repo_id=args.space, repo_type='space', folder_path=tmp, delete_patterns='*',
                          commit_message='update app')
    print(f'https://huggingface.co/spaces/{args.space}')


if __name__ == '__main__':
    main()
