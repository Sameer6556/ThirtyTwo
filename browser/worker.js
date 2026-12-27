// Runs Quick mode in the background, so that the page stays responsive. A message with the pixels of an X-ray asks for its
// findings; an empty one only gets the models ready. Everything is loaded from this website and nothing is sent anywhere.
import { panoramicWarning } from './findings.js';
import { toGray } from './image.js';
import { analyse } from './quick.js';

const threads = Number(new URL(import.meta.url).searchParams.get('threads'));
const settings = fetch(new URL('settings.json', import.meta.url)).then((r) => r.json());
const tell = (stage, share) => self.postMessage({ stage, share });
let networks = null;                                 // a promise for both networks

async function download(files) {                      // every file as a Uint8Array, with progress messages
  const total = files.reduce((sum, f) => sum + f.bytes, 0);
  let loaded = 0;
  return Promise.all(files.map(async (f) => {
    const response = await fetch(new URL(f.path, import.meta.url));
    if (!response.ok) throw new Error(`${response.status} for ${f.path}`);
    const data = new Uint8Array(f.bytes);
    let at = 0;
    for (const reader = response.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      data.set(value, at);
      at += value.length;
      loaded += value.length;
      tell('download', loaded / total);
    }
    if (at !== f.bytes) throw new Error(`${f.path} is not complete`);
    return data;
  }));
}

async function start() {
  const { runtime, models } = await settings;
  const [wasm, tooth, disease] = await download([runtime, models.tooth, models.disease]).catch(() => {
    throw Object.assign(new Error('The models could not be downloaded.'), { reason: 'download' });
  });
  tell('open');
  try {
    const ort = await import('./runtime/ort.wasm.min.mjs');
    ort.env.wasm.wasmBinary = wasm.buffer;
    ort.env.wasm.numThreads = threads;
    const open = async (bytes) => {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], logSeverityLevel: 3 });
      return async (input, shape) => (await session.run({ image: new ort.Tensor('float32', input, shape) })).boxes;
    };
    return { tooth: await open(tooth), disease: await open(disease) };
  } catch (e) {
    throw Object.assign(e, { reason: 'engine' });    // the page tries again with a single thread
  }
}

function load() {
  networks ??= start();
  networks.catch(() => { networks = null; });        // so that the next X-ray tries again
  return networks;
}

async function findings({ rgba, width, height, png }) {
  const picture = toGray(rgba, width, height, png);
  const s = await settings;
  const wrongShape = panoramicWarning(width, height, null, s);
  const models = wrongShape ? null : await load();   // the shape alone needs no model
  tell('look');
  return analyse(picture, models, s);
}

self.onmessage = async ({ data: xray }) => {
  try {
    if (xray) self.postMessage({ result: await findings(xray) });
    else await load();
  } catch (e) {
    if (xray || e.reason === 'engine') self.postMessage({ error: e.reason || 'analysis' });
  }
};
