// Runs Quick mode in the background, so that the page stays responsive. A message with a file asks for its findings; one
// without a file only gets the models ready. Everything comes from this website, and the X-ray is only ever read here.
import { panoramicWarning } from './findings.js';
import { toGray } from './image.js';
import { analyse } from './quick.js';

const threads = Number(new URL(import.meta.url).searchParams.get('threads'));
const settings = fetch(new URL('settings.json', import.meta.url)).then((r) => r.json());
const tell = (stage, share) => self.postMessage({ stage, share });
let networks = null;                                 // a promise for both networks

async function download(files) {
  const total = files.reduce((sum, f) => sum + f.bytes, 0);
  let loaded = 0;
  return Promise.all(files.map(async (f) => {
    const response = await fetch(new URL(f.path, import.meta.url));
    if (!response.ok) throw new Error('The models could not be downloaded. Try again in a moment.');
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
    if (at !== f.bytes) throw new Error('The download stopped early. Try again in a moment.');
    return data;
  }));
}

async function start() {
  const { runtime, models } = await settings;
  const [wasm, tooth, disease] = await download([runtime, models.tooth, models.disease]);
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
    e.engine = true;                                 // the page tries again with a single thread
    throw e;
  }
}

function load() {
  networks ??= start();
  networks.catch(() => { networks = null; });        // so that the next X-ray tries again
  return networks;
}

async function decode(file) {
  const [a, b, c, d] = new Uint8Array(await file.slice(0, 4).arrayBuffer());
  const jpeg = a === 0xff && b === 0xd8 && c === 0xff;
  const png = a === 0x89 && b === 0x50 && c === 0x4e && d === 0x47;
  if (!jpeg && !png) throw new Error('Use a JPEG or PNG file.');
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  } catch {
    throw new Error('Could not read the image.');
  }
  const { width, height } = bitmap;
  if (Math.min(width, height) < 32) throw new Error('Could not read the image: the image is too small.');
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return toGray(context.getImageData(0, 0, width, height).data, width, height);
}

async function findings(file) {
  const picture = await decode(file);
  const s = await settings;
  const wrongShape = panoramicWarning(picture.width, picture.height, null, s);
  const models = wrongShape ? null : await load();   // the shape alone needs no model
  tell('look');
  return analyse(picture, models, s);
}

self.onmessage = async ({ data: file }) => {
  try {
    if (file) self.postMessage({ result: await findings(file) });
    else await load();
  } catch (e) {
    if (file || e.engine) self.postMessage({ error: e.message, engine: !!e.engine });
  }
};
