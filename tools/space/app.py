"""The app on a free Hugging Face Space. tools/deploy_space.py uploads this file as the Space's app.py.

Free Spaces lend a GPU for some seconds at a time (ZeroGPU), and only to apps on Gradio's server. So Gradio's server
runs here, with the app of thirtytwo/server.py behind it. Quick mode uses the CPU as everywhere else. Full mode is a
Gradio endpoint that borrows the GPU, and space.js calls it.
"""
import base64
import multiprocessing
import os
from contextlib import asynccontextmanager

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['THIRTYTWO_DEVICE'] = 'cpu'        # for Quick mode: outside a GPU call the GPU is only simulated

import spaces  # noqa: E402, I001  (has to come before torch)
import gradio as gr  # noqa: E402
import torch  # noqa: E402

from thirtytwo import server  # noqa: E402
from thirtytwo.images import ImageError, decode_upload  # noqa: E402

model = None


@spaces.GPU(duration=60)
def on_gpu(gray):
    """Full mode for one X-ray. A GPU process can answer several calls, so it keeps its models."""
    global model
    if model is None:
        from thirtytwo.pipeline import ThirtyTwo
        if multiprocessing.parent_process():
            torch.set_num_threads(1)          # a forked process cannot use the thread pool of its parent
        model = ThirtyTwo(device='cuda:0' if torch.cuda.is_available() else 'cpu')
    return model.predict(gray, 'full')


def full(image: str) -> dict:
    """image: the file in base64, so that it stays in memory (Gradio writes uploaded files to disk)"""
    data = base64.b64decode(image)
    refused = server.refusal(data)
    if refused:
        raise gr.Error(refused[1], print_exception=False)
    try:
        gray = decode_upload(data)
    except ImageError as e:
        raise gr.Error(f'Could not read the image: {e}.', print_exception=False) from None
    return server.answer(data, on_gpu(gray))


@asynccontextmanager
async def lifespan(app):
    app.mount('/', server.app)                # everything that is not Gradio's
    async with server.lifespan(app):
        yield


def launch(**options):
    space = gr.Server(title='Thirty Two', docs_url=None, redoc_url=None, openapi_url=None)
    space.add_route('/', server.app)          # in front of Gradio's own page
    space.api(full, name='full')
    return space.launch(app_kwargs={'lifespan': lifespan}, run_history=False, enable_monitoring=False, mcp_server=False,
                        ssr_mode=False, **options)


if __name__ == '__main__':
    launch()
