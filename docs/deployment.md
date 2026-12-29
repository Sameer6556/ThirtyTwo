# Running and hosting the app

The app is a FastAPI server with plain HTML, CSS and JavaScript pages. It runs on an ordinary CPU and needs 2 to 3 GB
of memory with all models loaded.

## Docker

```bash
docker build -t thirtytwo .
docker run --rm -p 7860:7860 -v thirtytwo-weights:/home/user/assets thirtytwo
```

The volume keeps the downloaded weights between runs.

## The website on GitHub Pages

https://sameer6556.github.io/ThirtyTwo/ has no server. `website/` holds its pages. The one that checks an X-ray is the
app's own, with Quick mode rewritten in JavaScript (`browser/`), so the two models run on the visitor's device.
`tools/build_site.py` puts it together:

```bash
python tools/build_site.py site
python -m http.server --directory site
```

It downloads the runtime (onnxruntime-web) and the two models from the release and checks their SHA-256. The workflow
`.github/workflows/pages.yml` does the same and publishes the result whenever something it depends on changes on `main`.

The image steps in `browser/image.js` give the same pixels as OpenCV and libjpeg, and the `.onnx` files hold the same
weights as the `.pt` files. On the 50 official X-rays the website therefore has the findings of the app's Quick mode:
all 1,889 of them, with the same tooth numbers, boxes within 0.1 pixels and scores within 0.00001, so the same 48.15 AP.
`tests/test_browser.py` checks this on the two samples.

* The first X-ray downloads about 65 MB. After that an analysis takes 3 to 7 s on a laptop, or 10 to 25 s in browsers
  that allow only one thread. It was tested in Edge, Firefox and WebKit, the engine of Safari.
* The two samples show their saved results from `browser/samples/` until the visitor asks for a live run.
* It reads JPEG and PNG. DICOM files and Full mode need the app. For a JPEG in colour, weak findings can differ a
  little from the app, because browsers do not hand out the brightness such a file stores.
* `tools/export_onnx.py` makes the `.onnx` files. After a change to the models, upload them to the release, put their
  SHA-256 into `tools/build_site.py` and renew the saved results.

## Hugging Face Spaces

`tools/deploy_space.py` puts the app on a Space. Log in once with a token that has write access, then run it:

```bash
hf auth login
python tools/deploy_space.py your-name/thirty-two
```

This makes a free Space. Free Spaces run on Gradio's server and lend a GPU only for the seconds it is needed
([ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)). So Quick mode uses the Space's CPU, and Full mode borrows
the GPU. Hugging Face gives every visitor some GPU time per day, and more if they are logged in. Your account needs a
verified email address and has to be older than 30 days.

With `--docker` the Space builds the Dockerfile instead, which needs a paid plan. Both kinds download the weights from
the GitHub release when they start. Run the script again after a change to update the Space. `--dry-run some-folder`
writes the files to a new folder and uploads nothing.

## Settings

Environment variables, all optional:

| Variable | Default | |
|---|---|---|
| `THIRTYTWO_ASSETS` | `assets/` | folder with the weights |
| `THIRTYTWO_ASSETS_URL` | the GitHub release | another place to download `cusp_assets.zip` from |
| `THIRTYTWO_ASSETS_HF_REPO` | empty | a Hugging Face model repo that holds `cusp_assets.zip`, used instead of the URL |
| `THIRTYTWO_ASSETS_SHA256` | the hash of the released zip | set it if you replace the zip; empty skips the check |
| `THIRTYTWO_DEFAULT_MODE` | `quick` | the mode the page starts in |
| `THIRTYTWO_DEVICE` | a GPU if there is one | `cpu` or `cuda:0` |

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
