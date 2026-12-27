# Training

`python -m thirtytwo.training` runs the whole study, from the raw DENTEX files to the result tables. It is the code of
the Kaggle notebook in `notebooks/`, split into modules.

## What it does

| Step | Module | Hours on 2x T4 |
|---|---|---|
| Find or download DENTEX, read the labels, look for copies of the same X-ray | `data`, `audit` | 0.3 |
| Two tooth detectors, plain YOLO11m with two seeds | `detectors` | 1.4 |
| Tooth crops | `crops` | 0.5 |
| Tooth classifiers: four variants, three seeds each | `classifiers`, `twinarch/` | 3.2 |
| YOLO11m at 1280 px and self-training rounds 1 to 3 | `pool`, `pseudo_labels`, `students`, `self_training` | 7.0 |
| Fusion, tables, bootstrap intervals, speed | `fusion_search`, `scoring`, `tables`, `efficiency` | 1.4 |
| Protocol B, per split | `protocol_b` | 7 |

**Protocol A** makes the released models. It trains on 635 X-rays, picks every setting on 70 others, and reports on the
50 official validation X-rays. **Protocol B** repeats the method on five random 80:20 splits of the 705 annotated
X-rays, the way most papers report on DENTEX.

Three things keep the scores honest:

* Settings are only ever picked on validation X-rays, never on test X-rays.
* DENTEX holds some X-rays more than once. Copies of annotated X-rays are removed from the self-training pool, and a
  test X-ray with a copy among the training X-rays is not scored.
* Everything that is scored is cropped by a second tooth detector, which never saw any of the annotated X-rays.

The released models were trained before that second tooth detector was added. A fresh run uses it from the start, so its
pseudo labels come out slightly different: 11,707 boxes instead of 11,192 in round 1. Add `--set clean_eval=False` to
make the labels the way they were made for the released models.

## Commands

Everything, about 50 hours on two T4s:

```bash
python -m thirtytwo.training --work runs/v15 --scratch scratch
```

Only the released models, about 11 hours:

```bash
python -m thirtytwo.training --protocols A --set "variants_a=['single']" "seeds_a=[0]"
```

A short run to try everything out, with fewer epochs and one classifier:

```bash
python -m thirtytwo.training --protocols A --quick --dev
```

`--work` holds what is worth keeping: weights, scores and tables. `--scratch` holds images and training runs, which can
be made again. `--data` points to an unpacked copy of DENTEX if you already have one. `python -m thirtytwo.training
--help` lists the other options.

## Settings

All settings are in [`thirtytwo/training/config.py`](../thirtytwo/training/config.py), and `--set` changes any of them:

```bash
python -m thirtytwo.training --set dis_model=yolo11s.pt det_batch=8 dis_epochs=40
```

The defaults were chosen for two GPUs with 16 GB each. With one GPU, or less memory, lower `det_batch`,
`det_batch_hi` and `det_batch_xhi`.

## Stopping and going on

Every finished step is saved in the work folder and skipped the next time, so the same command goes on where the last
run stopped. To continue from a copy of an earlier work folder, use `--resume path/to/work`.

## On Kaggle

Turn on the GPU T4 x2 accelerator and the internet, then run this in a notebook cell:

```
!git clone https://github.com/Sameer6556/ThirtyTwo.git /kaggle/tmp/ThirtyTwo
%cd /kaggle/tmp/ThirtyTwo
!pip install -q ultralytics==8.4.174 timm==1.0.30 -r requirements-training.txt
!python -m thirtytwo.training --protocols A --work /kaggle/working --scratch /kaggle/tmp/scratch --pack
```

A Kaggle session ends after 12 hours. Add `--no-self-training` to stop after the basic models, then attach that
notebook's output to a second one and go on from it with `--resume /kaggle/input/<name of the first notebook>`.
`--pack` puts the work folder into one file, because Kaggle keeps at most about 500.

## Only the classifier

The tooth classifier can be trained alone, on any table of tooth crops:

```bash
python -m thirtytwo.twinarch.train --manifest crops.csv --train-keys train.txt --val-keys val.txt --variant single --out runs/single
```

The columns of the table are described in [`thirtytwo/twinarch/dataset.py`](../thirtytwo/twinarch/dataset.py). There are
four variants: `single` sees one tooth, `twin` also its counterpart on the other side, `arch` all teeth of the X-ray,
and `full` both.
