# Running and hosting the app

The app is a FastAPI server with plain HTML, CSS and JavaScript pages. It runs on an ordinary CPU and needs 2 to 3 GB
of memory with all models loaded.

## Docker

```bash
docker build -t thirtytwo .
docker run --rm -p 7860:7860 -v thirtytwo-weights:/home/user/assets thirtytwo
```

The volume keeps the downloaded weights between runs.

## Hugging Face Spaces

`tools/deploy_space.py` puts the app on a Docker Space, which needs a paid Hugging Face plan. Log in once with a token
that has write access, then run it:

```bash
hf auth login
python tools/deploy_space.py your-name/thirty-two
```

Run it again after a change to update the Space. `--dry-run` lists the files it would upload. The Space builds the
Dockerfile, downloads the weights from the GitHub release at its first start, and then answers.

## Settings

Environment variables, all optional:

| Variable | Default | |
|---|---|---|
| `THIRTYTWO_ASSETS` | `assets/` | folder with the weights |
| `THIRTYTWO_ASSETS_URL` | the GitHub release | another place to download `cusp_assets.zip` from |
| `THIRTYTWO_ASSETS_HF_REPO` | empty | a Hugging Face model repo that holds `cusp_assets.zip`, used instead of the URL |
| `THIRTYTWO_ASSETS_SHA256` | the hash of the released zip | set it if you replace the zip; empty skips the check |
| `THIRTYTWO_DEFAULT_MODE` | `quick` | the mode the page starts in |

## API

`POST /api/predict` takes a form with `image` (JPEG, PNG or DICOM, up to 20 MB) and `mode` (`quick` or `full`):

```bash
curl -F image=@xray.png -F mode=quick http://127.0.0.1:7860/api/predict
```

The answer is JSON with the image size, the findings (`name`, `score`, `box` in pixels, `tooth` as an FDI number or
null), the detected teeth, the score thresholds the page uses, and the time taken.

`GET /api/health` tells whether the models are loaded and how long each mode takes.

Uploads are read in memory and never written to disk or to the logs. One prediction runs at a time and a few more wait
in line. After that the server answers 503.
