# Thirty Two

[![CI](https://github.com/Sameer6556/ThirtyTwo/actions/workflows/ci.yml/badge.svg)](https://github.com/Sameer6556/ThirtyTwo/actions/workflows/ci.yml)

Thirty Two finds four problems on a panoramic dental X-ray: caries, deep caries, periapical lesions and impacted
teeth. Each finding is a box on the image with its tooth number. It is named after the 32 adult teeth.

This repository has the web app, the trained weights and all the code that trained them.

**[Try it in your browser](https://sameer6556.github.io/ThirtyTwo/)**. The website runs Quick mode on your own device, so
an X-ray never leaves it.

[![The website: a panoramic X-ray with ten findings, each with its tooth number](docs/images/app.png)](https://sameer6556.github.io/ThirtyTwo/)

**This is a research prototype, not a medical device. Don't use it to diagnose or treat anyone.** The dataset is
licensed for non-commercial use only, and so are the weights.

## Results

The main test is the official DENTEX validation set: 50 X-rays that never trained anything or picked any setting.
Scores are COCO AP (IoU 0.50 to 0.95) and AP50 over the four diseases.

| Model | AP | AP50 |
|---|---|---|
| YOLO11m, the usual baseline | 38.0 | 55.7 |
| Tooth classifier alone | 32.2 | 52.4 |
| YOLO11m after one round of self-training (Quick mode) | 48.1 | 69.5 |
| The detectors fused, without the classifiers | 48.6 | 69.1 |
| **Full system** | **48.8** | **69.4** |

Most of the gain comes from self-training on DENTEX X-rays that have no diagnosis labels. On this test set the
classifiers add little on top of the fused detectors (+0.1 AP, 95% interval -1.0 to +2.6).

The same method trained again on five random 80:20 splits of the 705 annotated X-rays, mean and standard deviation.
On each split, held-out training X-rays decide which models are fused:

| Model | AP | AP50 |
|---|---|---|
| YOLO11m, the usual baseline | 39.7 ± 2.0 | 59.0 ± 4.3 |
| The detectors fused, without the classifiers | 47.1 ± 2.2 | 67.2 ± 3.2 |
| **Full system** | **47.8 ± 2.5** | **68.0 ± 3.6** |

Two of those splits were made only after the method was final. On these two the full system scores 47.0 AP and the
baseline 40.0. The app gives the same scores as the training code: see [docs/accuracy-check.md](docs/accuracy-check.md).

## How it works

1. A YOLO11s finds every tooth and gives it its FDI number.
2. Each tooth is cropped, with extra room at the root, and two ConvNeXt-nano classifiers look at it up close.
3. Seven YOLO detectors look for the diseases on the whole X-ray: three plain ones and four self-trained ones.
4. The nine models vote by weighted boxes fusion. Boxes that several models agree on score higher.

Self-training works in rounds. The best fusion so far labels the X-rays that have no diagnosis labels, a new model
learns from these and the annotated ones, and joins the fusion for the next round.

## Run the app

You need Python 3.12 or 3.13. On Windows (PowerShell):

```powershell
git clone https://github.com/Sameer6556/ThirtyTwo.git
cd ThirtyTwo
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn thirtytwo.server:app --port 7860
```

On Linux and macOS, `make run` does all of this after cloning. With Docker: `make docker`.

Then open http://127.0.0.1:7860. The first start downloads the weights (433 MB) from the
[release](https://github.com/Sameer6556/ThirtyTwo/releases/tag/assets-v15) and checks them. Quick mode takes about
a second per X-ray on a 4-core CPU, the full system about ten.

From the command line or from Python:

```bash
python -m thirtytwo.predict xray.png --mode quick
```

```python
from thirtytwo.pipeline import ThirtyTwo

model = ThirtyTwo()                        # loads every model once, on a GPU if there is one
result = model.predict('xray.png', 'full')
for f in result['findings']:
    print(f['name'], f['tooth'], f['score'], f['box'])
```

The web API, all settings, the website and hosting on Hugging Face are described in
[docs/deployment.md](docs/deployment.md).

## Train it yourself

```bash
pip install -r requirements.txt -r requirements-training.txt
python -m thirtytwo.training --work runs/v15 --scratch scratch
```

This downloads DENTEX (about 11 GB), trains every model, and writes the result tables. It needs a GPU: the full study
took about 50 hours on two T4s. Finished steps are kept, so a stopped run goes on when you start it again. To train
only the released models, to try a short run, or to use Kaggle, see [docs/training.md](docs/training.md).

## Model weights

The app downloads `cusp_assets.zip`, which holds everything. The
[release](https://github.com/Sameer6556/ThirtyTwo/releases/tag/assets-v15) also has each model as its own file:

| File | Model | Input | AP | AP50 |
|---|---|---|---|---|
| `tooth_detector_yolo11s.pt` | YOLO11s, 32 tooth numbers | 1024 | | |
| `tooth_classifier_convnext_nano.pt` | ConvNeXt-nano on tooth crops | 384 x 224 | 32.2 | 52.4 |
| `tooth_classifier_convnext_nano_selftrained.pt` | the same, self-trained | 384 x 224 | 34.9 | 56.6 |
| `disease_yolo11m_1024.pt` | YOLO11m | 1024 | 38.0 | 55.7 |
| `disease_yolo11m_1024_seed1.pt` | YOLO11m, second seed | 1024 | 40.5 | 60.0 |
| `disease_yolo11m_1280.pt` | YOLO11m | 1280 | 39.9 | 58.5 |
| `disease_yolo11m_1280_selftrained_r1.pt` | YOLO11m, self-training round 1 | 1280 | 48.1 | 69.5 |
| `disease_yolo11m_1280_selftrained_r2.pt` | YOLO11m, round 2 | 1280 | 46.6 | 67.7 |
| `disease_yolo26m_1280_selftrained_r2.pt` | YOLO26m, round 2 | 1280 | 46.7 | 66.7 |
| `disease_yolo26m_1536_selftrained_r3.pt` | YOLO26m, round 3 | 1536 | 48.0 | 67.0 |

The YOLO files work with ultralytics directly, for example `YOLO('disease_yolo11m_1280_selftrained_r1.pt')`. The two
`quick_*.onnx` files are the tooth detector and the round 1 model for the website, with the same weights.

## What is where

```
thirtytwo/            the app: pipeline, server, web pages, settings
  core/               DENTEX parsing, tooth crops, box fusion, metrics
  twinarch/           the tooth classifier: network, dataset, training, prediction
  training/           the study: detectors, self-training, both protocols, result tables
browser/              Quick mode in JavaScript, for the website
website/              the website's front page and pictures
tools/                DENTEX download, accuracy check, website, Hugging Face upload
tests/                unit tests, a miniature training run, app and website tests with the real weights
notebooks/            the Kaggle notebook the reported runs were made with
docs/                 training, deployment, accuracy check, project notes
```

## Tests

```bash
pip install -r requirements-training.txt -r requirements-dev.txt
pytest
```

Tests that need the weights, DENTEX or Node.js are skipped when those are missing. `python -m thirtytwo.assets` downloads the
weights and `python tools/get_dentex.py` the dataset.

## License and credit

* Code: [AGPL-3.0](LICENSE), the license of ultralytics, which the detectors are built on.
* Weights: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license of DENTEX, because
  they were trained on it.
* The two sample X-rays and the one in the screenshot are from the DENTEX validation set, also CC BY-NC-SA 4.0.

DENTEX is by Hamamci et al. (2023), https://huggingface.co/datasets/ibrahimhamamci/DENTEX:

```
@article{hamamci2023dentex,
  title={DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays},
  author={Hamamci, Ibrahim Ethem and Er, Sezgin and Simsar, Enis and Yuksel, Atif Emre and Gultekin, Sadullah and
          Ozdemir, Serife Damla and Yang, Kaiyuan and Li, Hongwei Bran and Pati, Sarthak and Stadlinger, Bernd and others},
  journal={arXiv preprint arXiv:2305.19112},
  year={2023}
}
```

Built by Sameer Singh (B.Tech CSE, IIIT Manipur) as a major project, supervised by Dr. Khoirom Motilal Singh.
