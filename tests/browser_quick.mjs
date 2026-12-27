// Quick mode of browser/quick.js on the pictures in a folder, for test_browser.py
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { analyse } from '../browser/quick.js';

const folder = process.argv[2];
const read = (name) => new Uint8Array(fs.readFileSync(`${folder}/${name}`));
const ort = await import(pathToFileURL(`${folder}/ort.wasm.min.mjs`).href);
ort.env.logLevel = 'error';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = read('ort-wasm-simd-threaded.wasm').buffer;
ort.env.wasm.wasmPaths = { mjs: pathToFileURL(`${folder}/ort-wasm-simd-threaded.mjs`).href };

async function network(file) {
  const session = await ort.InferenceSession.create(read(file), { executionProviders: ['wasm'] });
  return async (input, shape) => {
    const { boxes } = await session.run({ image: new ort.Tensor('float32', input, shape) });
    return boxes;
  };
}

const models = { tooth: await network('quick_tooth_detector.onnx'), disease: await network('quick_disease_detector.onnx') };
const settings = JSON.parse(fs.readFileSync(`${folder}/settings.json`));
for (const { name, width, height } of JSON.parse(fs.readFileSync(`${folder}/pictures.json`))) {
  const result = await analyse({ data: read(`${name}.in`), width, height }, models, settings);
  fs.writeFileSync(`${folder}/${name}.json`, JSON.stringify(result));
}
