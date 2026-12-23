"""Download DENTEX from Hugging Face for the accuracy check. The X-rays that only self-training uses (unlabelled and
quadrant-only) are skipped. Needs about 17 GB free while it runs, keeps about 6 GB in data/dentex_raw/x.

    python tools/get_dentex.py
"""
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault('HF_XET_CHUNK_CACHE_SIZE_BYTES', '0')     # no second copy of the 11 GB zip in a cache

from common import ROOT  # noqa: E402
from thirtytwo.core.dentex import safe_extract  # noqa: E402
from thirtytwo.training.data import FILES, POOL_ONLY, REPO  # noqa: E402

RAW = ROOT / 'data' / 'dentex_raw'


def main():
    from huggingface_hub import hf_hub_download
    (RAW / 'x').mkdir(parents=True, exist_ok=True)
    if (RAW / '.done').exists():
        print('DENTEX is already in', RAW / 'x')
        return
    for f in FILES:
        t0 = time.time()
        p = hf_hub_download(REPO, f, repo_type='dataset', local_dir=str(RAW / 'dl'), token=os.environ.get('HF_TOKEN'))
        print(f'downloaded {f}: {os.path.getsize(p) / 1e9:.2f} GB in {time.time() - t0:.0f}s', flush=True)
        if p.endswith('.zip'):
            print(f'  extracted {safe_extract(p, RAW / "x", skip=POOL_ONLY)} files', flush=True)
            os.remove(p)
        else:
            shutil.copy(p, RAW / 'x' / Path(p).name)
    (RAW / '.done').touch()


if __name__ == '__main__':
    main()
