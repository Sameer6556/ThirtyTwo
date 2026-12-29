// The page without a server. app.js hands every X-ray to window.send; here a worker in this browser answers it. The two
// samples show their saved results first, because the models have to be downloaded before they can run.
import { take } from './handover.js';

const $ = (id) => document.getElementById(id);
const SAVED = { 'DENTEX val_14.png': 'val_14.json', 'DENTEX val_28.png': 'val_28.json' };
let threads = window.crossOriginIsolated ? Math.min(6, Math.ceil((navigator.hardwareConcurrency || 2) / 2)) : 1;
let usual = threads > 1 ? 5 : 20;                    // seconds an analysis takes; a guess until one has run
let worker = null;
let stage = null;                                    // the last one the worker reported
let waiting = null;                                  // the X-ray the page is waiting for: { xray, resolve, reject }
let live = false;                                    // run the models even if there is a saved result

const STAGES = {   // what to say, where the bar goes, and how many seconds that takes
  download: (share) => [`Downloading the models: ${Math.round(100 * share)}%. This is only needed once.`, 60 * share, 0],
  open: () => ['Getting the models ready.', 70, 3],
  look: () => ['Looking for findings.', 97, usual],
};

const PROBLEMS = {
  download: 'The models could not be downloaded. Try again in a moment.',
  engine: 'This browser cannot run the models. A current Chrome, Edge, Firefox or Safari can.',
  analysis: 'Something went wrong while reading this X-ray.',
};

// the pixels of a JPEG or PNG file
async function read(file) {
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
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return { rgba: context.getImageData(0, 0, width, height).data, width, height, png };
}

function progress() {
  if (!waiting || !stage) return;
  const [text, percent, seconds] = STAGES[stage.stage](stage.share);
  $('progress-text').textContent = text;
  $('progress-fill').style.transition = seconds ? `width ${seconds}s ease-out` : 'none';
  $('progress-fill').style.width = `${percent}%`;
}

function connect() {
  worker = new Worker(new URL(`worker.js?threads=${threads}`, import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.stage) {
      stage = data;
      progress();
    } else if (data.error === 'engine' && threads > 1) {
      worker.terminate();                            // several threads do not work here
      threads = 1;
      usual = 20;
      connect();
      worker.postMessage(waiting && waiting.xray);
    } else if (data.result) {
      waiting?.resolve(data.result);
    } else {
      waiting?.reject(new Error(PROBLEMS[data.error]));
    }
  };
  worker.onerror = (e) => {
    e.preventDefault();
    waiting?.reject(new Error(PROBLEMS.engine));
  };
}

function source(text, saved) {
  $('source-text').textContent = text;
  $('run-now').hidden = !saved;
}

window.send = async (file, name) => {
  const saved = !live && SAVED[name];
  live = false;
  if (saved) {
    const response = await fetch(new URL(`samples/${saved}`, import.meta.url));
    source('Saved result for this sample.', true);
    return response.json();
  }
  $('progress-text').textContent = 'Getting ready.';
  const xray = await read(file);
  try {
    const result = await new Promise((resolve, reject) => {
      waiting = { xray, resolve, reject };
      progress();
      worker.postMessage(xray);
    });
    usual = Math.max(1, result.time_s);
    source(`Analysed on your device in ${result.time_s.toFixed(1)} s.`, false);
    return result;
  } finally {
    waiting = null;
  }
};

$('run-now').addEventListener('click', () => {
  live = true;
  useFile(S.file, S.name);                           // from app.js
});
const prepare = () => worker.postMessage(null);      // while the visitor is still looking for the file
$('choose').addEventListener('click', prepare, { once: true });
$('drop').addEventListener('dragenter', prepare, { once: true });
connect();
take((file) => useFile(file, file.name)).catch(() => {});     // chosen on the front page

// Several threads need two headers that GitHub Pages does not send. sw.js adds them, but only to pages that are loaded
// through it, so the first visit loads the page a second time, unless the visitor was quicker.
if (!window.crossOriginIsolated && navigator.serviceWorker && !navigator.serviceWorker.controller) {
  navigator.serviceWorker.addEventListener('controllerchange', () => { if (!S.file && !waiting) window.location.reload(); });
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
