// The image steps of browser/image.js on the pictures in a folder, for test_browser.py
import fs from 'node:fs';
import { jpegRoundTrip, resizeArea, resizeLinear, toGray } from '../browser/image.js';

const folder = process.argv[2];
for (const { name, step, width, height, to } of JSON.parse(fs.readFileSync(`${folder}/steps.json`))) {
  const picture = { data: new Uint8Array(fs.readFileSync(`${folder}/${name}.in`)), width, height };
  const steps = {
    gray: () => toGray(picture.data, width, height, true),
    jpeg: () => jpegRoundTrip(picture, 95),
    area: () => resizeArea(picture, ...to),
    linear: () => resizeLinear(picture, ...to),
  };
  const result = steps[step]();
  fs.writeFileSync(`${folder}/${name}.out`, result.data);
}
